"""E-S emulated scale-out as a testbed stage: each run hosts its whole nested topology on ONE of the four VMs (a split
row on two, below), so four runs proceed at once, one queue per VM, driven from vm1 under one ``~/5GTN-LOCK`` on all
four.

Per run, on its VM (``run_one``): set aside a stale run directory, generate the deploy directory with
``scripts.scaleout.gen_topology`` in the platform image on the control core, ``docker compose up`` the brokers,
workers and sampled-sleep servers (every container on the VM's cores 1..n-1), wait until every broker answers,
start one generator per edge on an epoch boundary, wait for them, read the emulation cores' busy share and every
node's inference-server accounts, tear down, and gate the run in the platform image on core 0 of the same VM.

Host budget (from the generated compose, one bench for every node on every host, ``BENCH``): per node one broker,
N_w workers and one sampled-sleep server, plus one generator per edge, B (N_w + 2) + E containers for B = K (M + 1)
brokers and E = K M edges. Service is a sampled sleep, so CPU goes to control work only: per edge about
``CORE_PER_EDGE`` cores at the pilot's per-edge offered rate (the testbed's measured core-0 share of an edge VM plus
the cloud's share per edge it serves), the full-mesh Exports, B (B - 1) per epoch, and a little per node. A shape
goes on a VM only if that estimate stays within ``CORE_HEADROOM`` of its emulation cores and its containers fit its
RAM; the measured busy share of those cores is a per-run gate (``STARVED``), which is what decides.

Load: each shape at its nominal rho. Per edge lambda*_shape = min(edge bound, cloud bound / M), the fluid bounds of
``scripts.testbed_sequence.predict_lambda`` generalised to K clouds of M edges (one bench for every node), and a
row offers rho x lambda*_shape per edge. The bounds need numpy, which vm1's host python lacks, so they are computed
on the laptop into ``LAMBDA_FILE`` (committed; a test checks it against the model) and the build reads it.

Two-host split (``needs_split``): at each epoch boundary every broker pushes an Export to each peer, B (B - 1)
pushes at ``CORE_S_PER_EXPORT`` each (sender and receiver). On one 8-core VM that burst must end within the push
timeout Delta / 4; at 16 brokers and Delta 1 it does not (240 x 8.5 ms on 7 cores, 0.29 s > 0.25 s), so those rows
run on two VMs (``SPLIT_PAIR``, venue ``vm2+vm3``), every other row exactly as before.

- Placement (``split_parts``): each cloud with its M edges, their workers, sampled-sleep servers and generators on one
  host, the first ceil(K/2) clouds on the first: 8 brokers per host at K2M7 and K4M3, so each host carries half the
  boundary's push CPU (120 x 8.5 ms on 7 cores, 0.15 s). An edge and its parent cloud share a host, so a pipeline's
  data plane crosses hosts only where its route leaves its origin's subtree; every such hop is a shaped WAN hop on
  one host too. Half the Exports (2 x 8 x 8 of 240) cross hosts.
- Addressing: one deploy directory, generated identically on both hosts (``gen_topology --split-rtt-ms``); each host
  starts its own half by service name. Both hosts' emulation bridges carry 10.77.0.0/16 with the single-host fixed
  addresses and are joined by one layer-2 link: a tap port ``SPLIT_TAP`` on each bridge, its Ethernet frames over one
  TCP connection between the VMs (``scripts.scaleout.l2tcp``, container ``SPLIT_LINK``; the first VM listens on
  ``SPLIT_PORT``, accepting only the second), since the VMs' firewalls pass only TCP 8080-8092 between them. The link
  carries whole frames, so tap, bridge and containers share Docker's default MTU ``SPLIT_MTU``. Containers keep their
  addresses and their per-container netem rules. A gateway per host (10.77.0.1, 10.77.0.2) keeps the segment free of
  duplicate addresses.
- Shaping: within a host, unchanged. Toward the other host's /24s a container delays r_v - b/2 instead of r_v, with
  b the tunnel's base RTT: the median TCP round trip between two probe containers on the joined segment
  (``PROBE_IPS``, no netem), measured once the link is up, after which the deploy directory is generated again with
  it (the first generation, at the VMs' ``ping -c 10`` mean, only creates the network). A cross-host round trip is
  then (r_u - b/2) + (r_v - b/2) + b = r_u + r_v, the wan.yaml value deadlines read; a b that would make r_v - b/2
  negative fails the run. Both b and the ping mean are in the manifest. The testbed's own pairs carry their
  0.53-1.06 ms base RTT on top of rtt_ms (deploy/wan.yaml); here it is given back.
- Clocks: both halves get the same EPOCH_T0 and generator T0 from the driver and tick on their NTP-synced clocks,
  as the testbed's VMs do; tick lines, Export tags and the traffic gate's lateness compare clocks across hosts the
  way they compare them across testbed VMs.
- Collection and gate: brokers and generators write one file per node (epochs-, traffic-, stages-, gen-), so after
  teardown the second host's run files are packed and unpacked into the first host's run directory, where a name
  already present fails the run (``tar -k``); cpu.json holds both hosts' readings, gated on the busier
  (``cpu_merge``), and inference-metrics.json every node's; the gate then runs once, on the first host.
- Teardown: on both hosts, the link and probe containers and the tap (``_UNLINK``, also run before the start), the
  compose project and the chown, whatever happened. A link that went down during the run fails it.
- Queues: the pair's queue starts when vm2's and vm3's own queues end; vm1 and vm4 run theirs meanwhile.

    python3 -m scripts.scaleout.stage lambdas --tokens-per-demand 3615        # writes deploy/scaleout_lambda.yaml
    python3 -m scripts.experiment_matrix_v2 --stage scaleout --tuned deploy/tuned.yaml \\
        --kappa-file deploy/kappa.yaml --out results/stages/scaleout.csv    # also scaleout.order.yaml
    python3 -m scripts.testbed_sequence run --stage scaleout --matrix results/stages/scaleout.csv \\
        --tokens-per-demand 3615 [--resume] [--dry-run]
"""

from __future__ import annotations

import json
import math
import random
import shlex
import threading
import time
from pathlib import Path

from scripts import multi_vm_runner as m

ROOT = Path(__file__).resolve().parents[2]
#: One bench for every emulated node on every host, so a run's capacity does not depend on the VM it lands on.
BENCH = "deploy/capacity/vm1.json"
LAMBDA_FILE = "deploy/scaleout_lambda.yaml"
SUBDIR = "scaleout"
IMAGE = "neural-pubsub:latest"
PROJECT = "nps-emu"  # gen_topology's compose project name
#: The four VMs (S-1 probe): cores and RAM in GB. Core 0 is the control core; the run gets cores 1..n-1.
HOSTS = {"vm1": (4, 7.0), "vm2": (8, 15.0), "vm3": (8, 15.0), "vm4": (8, 15.0)}
GB_PER_CONTAINER = 0.045   # about 5.4 GB for the 120 containers of a 32-broker local compose (N_w 1)
GB_RESERVED = 2.0          # host OS, Docker and the gate container
#: Pilot core-0 busy shares at W0 rho 1.3 (DEP, EXA): edge VM 0.17-0.27, cloud 0.19 + 0.06 over two edges, so about
#: 0.34 cores per edge at its offered rate of 1.3 x 6.98 / 2 pipelines/s.
CORE_PER_EDGE, REF_EDGE_RATE = 0.34, 4.54
CORE_S_PER_EXPORT = 0.0085  # measured: one Export push, sender and receiver, 8-9 ms at 16 brokers on one VM
CORE_PER_NODE = 0.03        # assumed: the sampled-sleep server's HTTP and the per-container netem
CORE_HEADROOM = 0.8         # the estimate must stay within 80% of the emulation cores
STARVED = 0.8               # measured busy share of the emulation cores above this fails the run
FED_TIMEOUT_S = 180
#: Two-host split: the hosts' emulation bridges, joined by one layer-2 link over TCP, form one segment 10.77.0.0/16.
#: 8091 is in the band the VMs' firewalls pass; no E-S run listens on a host port (no published ports, no tc agent).
SPLIT_BRIDGE, SPLIT_TAP, SPLIT_MTU, SPLIT_PORT, SPLIT_LINK = "nps-emu0", "nps-tap0", 1500, 8091, "nps-l2tcp"
#: The tunnel's base-RTT probe: an echo on the second host and timed round trips from the first, on 10.77.0.0/24 (no
#: node's /24, past both gateways).
PROBE, PROBE_IPS, PROBE_PORT, PROBE_N = "nps-probe", ("10.77.0.11", "10.77.0.12"), 9000, 20
L2TCP = "/w/scripts/scaleout/l2tcp.py"  # the delivered code dir, mounted read-only
#: The hosts of every split row (``needs_split``); vm4 keeps its own queue meanwhile, vm1's 3 cores cannot hold half.
SPLIT_PAIR = ("vm2", "vm3")
PUSH_TIMEOUT_SHARE = 0.25  # an Export push times out after Delta / 4 (``DomainBroker._push_export``)
#: One line of compact JSON from a container's own endpoint (no published ports on the emulation network).
_METRICS = "import json,urllib.request as u;print(json.dumps(json.loads(u.urlopen('http://{ip}:{p}{path}',timeout=10).read())))"

#: Which per-run gate applies to an emulated run (``scripts.testbed_sequence.gate_run``).
GATE_SCOPE = {
    "V-1": "applies: DEP and EXA epochs replayed on the run's own nested topology",
    "V-2": "applies: laminar and TU leaf family on every E-S epoch (15 section 3.4)",
    "V-6": "applies: no over-commitment under the export",
    "G-a": "applies: sampled-sleep servers keep the real pool's per-epoch accounts",
    "G-b": "applies: realised service against the recipe (the sampler's fidelity)",
    "G-c": "applies: export accounting on every broker's ledger",
    "G-d": "applies: no idle thread while calls queue",
    "traffic": "applies: control-plane traffic records",
    "recipe_fit": "applies: on the run's own topology",
    "R-5": "applies: EXA rows",
    "V-3": "applies: EXA rows",
    "inference": "applies: concurrency within P* and busy within capacity on every node",
    "generators": "applies: one generator record per edge (K M)",
    "non-vacuity": "applies: admitted, measured epochs (measurement_s / Delta), arm counters on the edges",
    "cpu": "applies: emulation cores busy at most 80% (cpu.json; a split run's busier host), else CPU-starved",
    "core-0": "n/a: the run's containers are off core 0; the cpu gate replaces it",
    "E1 saturation": "n/a: a pilot check on the testbed's E1",
    "faults": "n/a: no fault rows in E-S",
    "WAN read-back": "n/a: netem inside each container, set by its own entrypoint, no tc agent",
    "V-9": "n/a per run: the offered-sequence hash across arms is a cross-run analysis",
    "G-e": "n/a per run: cross-arm, in the analysis",
}


# ---------------------------------------------------------------------------- budgets


def bench_n_w(bench: str = BENCH) -> int:
    return int(json.loads((ROOT / bench).read_text())["n_w"])


def containers(k: int, mm: int, n_w: int) -> int:
    return k * (mm + 1) * (n_w + 2) + k * mm


def memory_gb(k: int, mm: int, n_w: int) -> float:
    return containers(k, mm, n_w) * GB_PER_CONTAINER


def cores_needed(k: int, mm: int, delta: float, edge_rate: float) -> float:
    """Estimated busy cores of one run: per-edge control work at *edge_rate* pipelines/s, the Export mesh, nodes."""
    b, e = k * (mm + 1), k * mm
    return CORE_PER_EDGE * e * edge_rate / REF_EDGE_RATE + CORE_S_PER_EXPORT * b * (b - 1) / delta + CORE_PER_NODE * b


def members(venue: str) -> list[str]:
    """The VMs of a row's venue: one, or the two of a split row (``"vm2+vm3"``)."""
    return venue.split("+")


def emulation_cores(host: str) -> int:
    return min(HOSTS[h][0] for h in members(host)) - 1


def cpuset(host: str) -> str:
    return f"1-{emulation_cores(host)}"


def fits(k: int, mm: int, delta: float, edge_rate: float, host: str, n_w: int | None = None) -> bool:
    """A split venue's hosts each carry half the run (``split_parts``: equal subtrees)."""
    n_w = bench_n_w() if n_w is None else n_w
    n = len(members(host))
    return (cores_needed(k, mm, delta, edge_rate) / n <= CORE_HEADROOM * emulation_cores(host)
            and memory_gb(k, mm, n_w) / n <= min(HOSTS[h][1] for h in members(host)) - GB_RESERVED)


def export_burst_s(brokers: int, cores: int, parts: int = 1) -> float:
    """Seconds the full-mesh Export pushes of one epoch boundary keep *cores* busy on one host (of *parts*)."""
    return CORE_S_PER_EXPORT * brokers * (brokers - 1) / parts / cores


def needs_split(k: int, mm: int, delta: float) -> bool:
    """One 8-core host cannot push every Export of a boundary within the push timeout: split the run over two."""
    return export_burst_s(k * (mm + 1), emulation_cores(SPLIT_PAIR[0])) > PUSH_TIMEOUT_SHARE * delta


def split_shape(k: int, mm: int) -> bool:
    """A shape runs split at every Delta of the grid if it needs two hosts at any: EXA's hosting (and every arm's) is
    then matched across the Delta grid, so the shared-CPU factor enters each Delta of the shape alike."""
    from scripts.experiment_matrix_v2 import SCALE_OUT_DELTAS

    return any(needs_split(k, mm, d) for d in SCALE_OUT_DELTAS)


def split_parts(k: int, mm: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The emulated VMs of each host of a split run: the first ceil(K/2) clouds with their edges, then the rest
    (``gen_topology.nested_topology``'s numbering: cloud c on vm c, cloud c's edges on vm K + (c-1) M + 1..M)."""
    def subtree(c: int) -> list[str]:
        return [f"vm{c}"] + [f"vm{k + (c - 1) * mm + j}" for j in range(1, mm + 1)]

    half = -(-k // 2)
    return (tuple(v for c in range(1, half + 1) for v in subtree(c)),
            tuple(v for c in range(half + 1, k + 1) for v in subtree(c)))


# ---------------------------------------------------------------------------- per-shape load


def shape_bounds(k: int, mm: int, tpd: float) -> dict:
    """Fluid bounds, pipelines/s per edge, of the nested shape under the default mix: an edge's threads over its
    edge model seconds per pipeline; a cloud's threads over its seconds per cloud-bound pipeline, divided by the
    cloud-bound share (as ``predict_lambda``), shared by its M edges. ``lam_star`` is the smaller. Needs numpy."""
    import tempfile

    from scripts.scaleout import gen_topology as gt
    from scripts.testbed_sequence import _service
    from src.market.export import stage_key
    from src.market.routes import TEMPLATES, is_cloud_bound, stage_class, tier_segments
    from src.workload.schedules import DEFAULT_MIX

    with tempfile.TemporaryDirectory() as d:
        gt.generate(d, clouds=k, edges_per_cloud=mm, bench=ROOT / BENCH, models=ROOT / "deploy" / "models.yaml")
        topo, caps, table = _service(tpd, d)

    def seconds(dag, tier, vm):
        return sum(table[vm][stage_key(dag.get_stage(s), tpd)] for s in tier_segments(dag)[tier]
                   if stage_class(dag.get_stage(s)) == "model")

    dags = {t: f() for t, f in TEMPLATES.items()}
    f_cb = sum(DEFAULT_MIX[t] for t, g in dags.items() if is_cloud_bound(g))
    edge = min(caps[e.vm]["p_star"] / sum(DEFAULT_MIX[t] * seconds(g, "edge", e.vm) for t, g in dags.items())
               for e in topo.edges.values())
    per_cloud = {c: sum(caps[v]["p_star"] / (sum(DEFAULT_MIX[t] * seconds(g, "cloud", v) for t, g in dags.items()
                                                  if is_cloud_bound(g)) / f_cb) for v in cl.vms) / f_cb
                 for c, cl in topo.clouds.items()}
    children = {c: sum(e.parent == c for e in topo.edges.values()) for c in topo.clouds}
    cloud = min(per_cloud.values())
    return {"edge": edge, "cloud": cloud, "lam_star": min(edge, min(per_cloud[c] / children[c] for c in per_cloud))}


def write_lambdas(tpd: float, path=None) -> dict:
    from scripts.experiment_matrix_v2 import SCALE_OUT_SHAPES
    import yaml

    doc = {"tokens_per_demand": tpd, "bench": BENCH,
           "lam_star_per_edge": {f"K{k}M{mm}": round(shape_bounds(k, mm, tpd)["lam_star"], 6)
                                 for k, mm in SCALE_OUT_SHAPES}}
    Path(path or ROOT / LAMBDA_FILE).write_text(
        "# E-S per-edge load bound per shape (python3 -m scripts.scaleout.stage lambdas): min(edge bound, cloud bound\n"
        "# / M), pipelines/s per edge; a row offers rho x this per edge. Generated; do not edit.\n"
        + yaml.safe_dump(doc, sort_keys=False))
    return doc


def _lambdas() -> dict:
    import yaml

    return yaml.safe_load((ROOT / LAMBDA_FILE).read_text())


def lam_star(k: int, mm: int) -> float:
    return float(_lambdas()["lam_star_per_edge"][f"K{k}M{mm}"])


def check_tokens_per_demand(tpd: float) -> None:
    want = float(_lambdas()["tokens_per_demand"])
    if abs(want - float(tpd)) > 1e-9:
        raise SystemExit(f"{LAMBDA_FILE} is at tokens per demand {want:g}, the driver at {tpd:g}: rerun "
                         f"'python3 -m scripts.scaleout.stage lambdas --tokens-per-demand {tpd:g}' and rebuild the rows")


# ---------------------------------------------------------------------------- rows, hosts, order


def _shape(r) -> tuple[int, int]:
    return r["clouds"], r["edges_per_cloud"]


def _worst(rs) -> float:
    return max(cores_needed(*_shape(r), r["delta"], r["rho"] * r["lam_star"]) for r in rs)


def _fits_all(rs, host, n_w) -> bool:
    return all(fits(*_shape(r), r["delta"], r["rho"] * r["lam_star"], host, n_w) for r in rs)


def assign(rows, hosts=HOSTS) -> list[dict]:
    """Each row's host in ``venue``. A VM with fewer cores takes whole shapes, cheapest first, while every row of
    the shape fits it and its queue stays within an equal share of the stage; every other row is dealt in turn over
    the largest VMs (identical), so their queues differ by at most one run."""
    n_w = bench_n_w()
    big = max(c for c, _ in hosts.values())
    small = [h for h, (c, _) in hosts.items() if c < big]
    large = [h for h, (c, _) in hosts.items() if c == big]
    share = sum(r["minutes"] for r in rows) / len(hosts)
    by: dict[tuple, list] = {}
    for r in rows:
        by.setdefault(_shape(r), []).append(r)
    load, place = dict.fromkeys(small, 0.0), {}
    for sh in sorted(by, key=lambda s: _worst(by[s])):
        mins = sum(r["minutes"] for r in by[sh])
        h = next((h for h in small if load[h] + mins <= share + 1e-9
                  and _fits_all(by[sh], h, n_w)), None)
        if h:
            place[sh], load[h] = h, load[h] + mins
    out, i = [], 0
    for r in rows:
        h = place.get(_shape(r))
        if h is None:
            h, i = large[i % len(large)], i + 1
        out.append({**r, "venue": h})
    return out


def order(rows, order_seed: int) -> list[dict]:
    """Per host, seed blocks ascending, each shuffled by one generator seeded with *order_seed* (as the campaign)."""
    rng, out = random.Random(order_seed), []
    for h in sorted({r["venue"] for r in rows}):
        for s in sorted({r["seed"] for r in rows if r["venue"] == h}):
            block = [r for r in rows if r["venue"] == h and r["seed"] == s]
            rng.shuffle(block)
            out += block
    return out


def split(rows) -> list[dict]:
    """Rows of a ``split_shape`` move to the pair's venue, after every other row, seed blocks ascending in their
    order; every other row keeps its host and its place, so their queues are those of the single-host plan."""
    def two(r) -> bool:
        return split_shape(r["clouds"], r["edges_per_cloud"])

    pair = "+".join(SPLIT_PAIR)
    return [r for r in rows if not two(r)] + sorted(({**r, "venue": pair} for r in rows if two(r)),
                                                     key=lambda r: r["seed"])


def development_twins(rows, arms, shapes, workloads, seeds=None) -> list[dict]:
    """A development screen beside the evaluation stage (e.g. DEPR against DEPF): every DEP row of
    *rows* (built evaluation rows) in *shapes* ((clouds, edges per cloud)) and *workloads*, on the i-th evaluation
    seed, becomes one row per arm on the i-th development seed, its host and place kept, so split rows stay last."""
    from scripts import experiment_matrix_v2 as mx

    seeds = mx.DEVELOPMENT_SEEDS if seeds is None else seeds
    to = dict(zip(mx.EVALUATION_SEEDS, seeds))
    out = []
    for r in rows:
        if r["arm"] != "DEP" or r["seed"] not in to or r["workload"] not in workloads \
                or (r["clouds"], r["edges_per_cloud"]) not in shapes:
            continue
        head, _, _ = r["run_id"].rpartition("_seed-")
        for a in arms:
            out.append({**r, "arm": a, "seed": to[r["seed"]], "seed_role": "development",
                        "run_id": f"E-S_{a}_{head.split('_', 2)[2]}_seed-{to[r['seed']]}",
                        "hypothesis": "development screen: DEPR (random overflow edge, loven2022stormy) against DEPF"})
    return split(out)


def build_rows() -> list[dict]:
    """The E-S rows of the right-sized matrix (evaluation seeds only), each with its shape's lambda*_shape."""
    from scripts import experiment_matrix_v2 as mx

    lam = _lambdas()["lam_star_per_edge"]
    rows = [{**r, "lam_star": float(lam[f"K{r['clouds']}M{r['edges_per_cloud']}"])}
            for r in mx.build("right-sized") if r["experiment"] == "E-S"]
    mx.check_campaign_seeds(rows)
    return rows


def build(order_seed: int | None = None) -> list[dict]:
    """``build_rows`` on their hosts, in the seeded run order."""
    from scripts import experiment_matrix_v2 as mx

    return split(order(assign(build_rows()), mx.CAMPAIGN_ORDER_SEED if order_seed is None else order_seed))


#: EXA's candidate clearing intervals for the development screen (each kept where it is below Delta and divides it;
#: EXA-epoch, I = Delta, is always screened): I = 1 s included.
EXA_SCREEN_INTERVALS = (0.25, 0.5, 1.0)


def exa_screen(rows, intervals=EXA_SCREEN_INTERVALS, seeds=None) -> list[dict]:
    """EXA's variant per cell, chosen on development seeds only (``scripts.analysis.scaleout_reference``): every
    EXA row of *rows* (built evaluation rows) on the i-th evaluation seed becomes, on the i-th development seed, one
    row per candidate interval and one EXA-epoch row, its cell's host kept (split rows last)."""
    from scripts import experiment_matrix_v2 as mx

    seeds = mx.DEVELOPMENT_SEEDS if seeds is None else seeds
    to = dict(zip(mx.EVALUATION_SEEDS, seeds))
    out = []
    for r in rows:
        if r["arm"] != "EXA" or r["seed"] not in to:
            continue
        d = r["delta"]
        for i in [x for x in intervals if x < d and math.isclose(round(d / x) * x, d)] + [None]:
            row = mx._row("E-S", "EXA", to[r["seed"]], workload=r["workload"], rho=r["rho"], clouds=r["clouds"],
                          edges_per_cloud=r["edges_per_cloud"], delta=d, exa_interval=i, seed_role="development",
                          venue=r["venue"], short=True, ledger="",
                          hypothesis="development screen: EXA's clearing interval per cell (EXA-I or EXA-epoch)")
            out.append({**r, **{k: row[k] for k in ("run_id", "seed", "seed_role", "exa_interval", "hypothesis",
                                                    "ledger_rows")}})
    return split(out)


def queue_hours(rows) -> dict[str, float]:
    out = {}
    for r in rows:
        out[r["venue"]] = out.get(r["venue"], 0.0) + r["minutes"] / 60
    return out


def chain(left: dict) -> float:
    """The stage's remaining time from each venue's remaining queue: single-host queues run in parallel, a pair's
    queue after both its hosts' own."""
    return max((t + (max(left.get(h, 0.0) for h in members(v)) if "+" in v else 0.0) for v, t in left.items()),
               default=0.0)


def wall_clock_hours(rows) -> float:
    return chain(queue_hours(rows))


def plan(rows, order_seed: int) -> dict:
    """The stage's order record: per host its runs, hours, cpuset and shapes, and the shapes whose core estimate
    exceeds the headroom on their host (the attended start measures those first)."""
    n_w, hours = bench_n_w(), queue_hours(rows)
    hosts = {}
    for h in sorted(hours):
        rs = [r for r in rows if r["venue"] == h]
        shapes = sorted({_shape(r) for r in rs})
        hosts[h] = {"runs": len(rs), "hours": round(hours[h], 2), "cpuset": cpuset(h),
                    "shapes": [f"K{k}M{mm}" for k, mm in shapes],
                    "at_risk": [f"K{k}M{mm}: {_worst([r for r in rs if _shape(r) == (k, mm)]):.1f} "
                                f"cores estimated, {CORE_HEADROOM * emulation_cores(h):.1f} budget"
                                for k, mm in shapes if not _fits_all([r for r in rs if _shape(r) == (k, mm)], h, n_w)]}
    lam = _lambdas()
    return {"order_seed": order_seed, "tokens_per_demand": lam["tokens_per_demand"],
            "lam_star_per_edge": lam["lam_star_per_edge"], "bench": BENCH, "n_w": n_w, "rows": len(rows),
            "wall_clock_hours": round(wall_clock_hours(rows), 2), "hosts": hosts}


# ---------------------------------------------------------------------------- one run on one VM


def _vm(name: str) -> m.VMConfig:
    return next(v for v in m.VMS if v.name == name)


def cpu_busy(before: str, after: str, cores: str) -> dict:
    """Mean busy share of *cores* ("1-7") between two reads of ``/proc/stat``'s per-core lines."""
    lo, hi = (int(x) for x in cores.split("-"))
    lines = [{ln.split()[0]: ln for ln in s.splitlines() if ln.startswith("cpu")} for s in (before, after)]
    per = {f"cpu{c}": m.core0_busy(lines[0].get(f"cpu{c}", ""), lines[1].get(f"cpu{c}", "")) for c in range(lo, hi + 1)}
    xs = [x for x in per.values() if x is not None]
    return {"cpuset": cores, "busy": sum(xs) / len(xs) if xs and len(xs) == len(per) else None, "per_core": per}


def cpu_merge(docs: dict) -> dict:
    """A split run's cpu.json: per host its reading; ``busy`` is the busiest host's (every host is gated)."""
    busy = [d.get("busy") for d in docs.values()]
    return {"cpuset": next(iter(docs.values()))["cpuset"], "busy": None if None in busy else max(busy), "hosts": docs}


def ping_mean_ms(text: str) -> float:
    """The mean round trip of ``ping -q``'s summary line."""
    import re

    hit = re.search(r"= [0-9.]+/([0-9.]+)/", text)
    if not hit:
        raise RuntimeError(f"no ping summary: {text.strip()[-200:]!r}")
    return float(hit.group(1))


def _get(port: int, path: str, ip: str = "127.0.0.1") -> str:
    return _METRICS.format(ip=ip, p=port, path=path)


def _link(own_ip: str, peer_ip: str, listen: bool) -> str:
    """This host's end of the layer-2 link: the tap on its emulation bridge, frames over TCP to the peer VM."""
    end = f"--listen {own_ip}:{SPLIT_PORT} --peer {peer_ip}" if listen else f"--connect {peer_ip}:{SPLIT_PORT}"
    return (f"docker run -d --name {SPLIT_LINK} --privileged --network host --cpuset-cpus {m.CONTROL_CPUSET} "
            f"-v $PWD:/w:ro --entrypoint python3 {IMAGE} {L2TCP} link --tap {SPLIT_TAP} --bridge {SPLIT_BRIDGE} "
            f"--mtu {SPLIT_MTU} {end}")


def _probe(serve: bool) -> str:
    """One end of the base-RTT probe on the joined segment: the echo (detached, one connection) or the timer."""
    run, tail = (f"-d --name {PROBE}", f"echo --port {PROBE_PORT}") if serve else \
        ("", f"rtt --to {PROBE_IPS[1]}:{PROBE_PORT} -n {PROBE_N}")
    return (f"docker run {run}{' ' if run else ''}--rm --network {PROJECT}_emu --ip {PROBE_IPS[serve]} "
            f"--cpuset-cpus {m.CONTROL_CPUSET} -v $PWD:/w:ro --entrypoint python3 {IMAGE} {L2TCP} {tail}")


#: The link's teardown on one host, exit 0 when nothing exists, nonzero while the tap remains; nps-vx0 is a stale
#: VXLAN port of an earlier split.
_UNLINK = (f"docker rm -f {SPLIT_LINK} {PROBE} >/dev/null 2>&1; docker run --rm --privileged --network host "
           f"--entrypoint sh {IMAGE} -c 'ip link del {SPLIT_TAP} 2>/dev/null; ip link del nps-vx0 2>/dev/null; "
           f"! ip link show {SPLIT_TAP} >/dev/null 2>&1'")


def cpu_failures(doc) -> list[str]:
    if not doc or doc.get("busy") is None:
        return ["no cpu.json reading of the emulation cores"]
    if doc["busy"] > STARVED:
        return [f"cpu-starved: cores {doc['cpuset']} busy {100 * doc['busy']:.0f}% > {100 * STARVED:.0f}%"]
    return []


def run_one(r: dict, *, session: str, tokens_per_demand: float, kappa=None,
            dry_run: bool = False) -> dict:
    """One E-S row on its VM (``r['venue']``), or on its two VMs (a split row: ``split_parts``, one half each, the
    bridges joined by a layer-2 link over TCP, both halves' files collected on the first VM and gated there); returns its status and
    gate record."""
    from src.market.ablation import Flags
    from src.market.defaults import DEFAULT_MAX_ROUNDS
    from scripts.scaleout import gen_topology as gt
    from src.measurement.epoch_log import record_run_inference

    hosts = members(r["venue"])
    home, split = hosts[0], len(hosts) > 1
    vms, rid, code = {h: _vm(h) for h in hosts}, r["run_id"], m.REMOTE_PROJECT_DIR
    rd = f"results/{SUBDIR}/{rid}"
    k, mm, delta = r["clouds"], r["edges_per_cloud"], float(r["delta"])
    kappa = r["kappa"] if r.get("kappa") is not None else kappa
    if kappa is None or r.get("cap") is None or r.get("lam_star") is None:
        raise ValueError(f"{rid}: no kappa, tuned values or lambda*_shape (build with --stage scaleout)")
    lam_per_edge = float(r["lam_star"])
    commit = m._git_commit() if dry_run else m.run_commit()  # refused before any remote step

    def x(cmd: str, timeout: int = 120, check: bool = True, input: str | None = None, host: str = home) -> str:
        return m._exec(vms[host], f"cd {code} && {cmd}", dry_run=dry_run, timeout=timeout, check=check,
                       input=input) or ""

    def put(name: str, doc: dict) -> None:  # on stdin: a 16-node metrics record is past exec's 128 kB per argument
        if not dry_run:
            x(f"mkdir -p {rd} && cat > {rd}/{name}", input=json.dumps(doc, indent=1, default=str))

    nodes = [(f"c{i}", f"vm{i}") for i in range(1, k + 1)] + [(f"e{i}", f"vm{k + i}") for i in range(1, k * mm + 1)]
    parts = split_parts(k, mm) if split else (tuple(v for _, v in nodes),)
    on = {h: [(n, v) for n, v in nodes if v in parts[i]] for i, h in enumerate(hosts)}
    brokers = {h: [n for n, _ in on[h]] for h in hosts}
    gens = {h: [f"g-{n}" for n in brokers[h] if n.startswith("e")] for h in hosts}
    n_w = bench_n_w() if split else 0
    services = {h: [s for n, v in on[h] for s in (f"inf-{v}", f"b-{n}", *(f"w-{v}-{j}" for j in range(n_w)))]
                for h in hosts}
    epoch_t0 = int(time.time())
    flags = Flags.from_env(m.ARMS[r["arm"]]).record()
    exa_i = r.get("exa_interval")  # EXA-I: the brokers' clearing interval inside Delta (empty = Delta); older CSVs lack the key
    env = {"RUN_ID": rid, "EPOCH_T0": str(epoch_t0), "EPOCH_S": f"{delta:g}",
           "WORKER_INFERENCE_TOKENS_PER_DEMAND": f"{tokens_per_demand:g}", "SEED": str(r["seed"]),
           "WORKLOAD": r["workload"], "LAM_STAR": f"{lam_per_edge * k * mm:g}", "RHO": f"{r['rho']:g}",
           "KAPPA": f"{kappa:g}", "DEADLINE": r["deadline"], "WARMUP_S": str(r["warmup_s"]),
           "DURATION_S": str(r["measurement_s"]), "MISREPORT": r["misreport"], **flags,
           "HBA_SEED": str(r["seed"]), "CBBA_PARALLELISM": f"{r['parallelism']:g}",
           "CBBA_MAX_ROUNDS": str(DEFAULT_MAX_ROUNDS), "POSTED_CAP": f"{r['cap']:g}", "POSTED_ONSET": f"{r['onset']:g}",
           "EXA_INTERVAL_S": "" if exa_i is None else f"{exa_i:g}"}
    envs = " ".join(f"{a}={shlex.quote(v)}" for a, v in env.items())
    henv = {h: envs + (f" NPS_GW={i + 1}" if split else "") for i, h in enumerate(hosts)}  # one gateway per host
    dc = f"docker compose -p {PROJECT} -f {rd}/deploy/docker-compose.yaml"
    manifest = {"run_id": rid, "config": r["arm"], "arm": r["arm"], "seed": r["seed"], "venue": "emulated",
                "host": r["venue"], "clouds": k, "edges_per_cloud": mm, "brokers": k * (mm + 1),
                "warmup_s": r["warmup_s"], "measurement_s": r["measurement_s"], "commit": commit,
                "epoch_t0": float(epoch_t0), "epoch_s": delta, "exa_interval_s": exa_i, "lam_star_shape": lam_per_edge,
                "lam_star": lam_per_edge * k * mm, "session": session, "diag": r.get("diag") == "1", "status": "started", "t_start": time.time()}
    record_run_inference(manifest, tokens_per_demand=tokens_per_demand, service_curves={"emulated": ROOT / BENCH})
    manifest["image_digest"] = m.image_digests([vms[h] for h in hosts], dry_run=dry_run)
    m.record_clocks(manifest, "start", [vms[h] for h in hosts], dry_run=dry_run)

    m.set_aside_stale_run_dirs(SUBDIR, rid, dry_run=dry_run, vms=list(vms.values()))
    gen = (f"mkdir -p {rd} && docker run --rm --network none --cpuset-cpus {m.CONTROL_CPUSET} --user $(id -u):$(id -g) "
           f"-v $PWD:$PWD -w $PWD --entrypoint python3 {IMAGE} -m scripts.scaleout.gen_topology --clouds {k} "
           f"--edges-per-cloud {mm} --bench {BENCH} --models deploy/models.yaml --cpuset {cpuset(r['venue'])} "
           f"--out {rd}/deploy" + (" --diag" if r.get("diag") == "1" else ""))  # src.broker.diag
    first = gen
    if split:  # the VMs' ping mean, until the tunnel's base RTT is measured (below)
        ping = x(f"ping -c 10 -q {vms[hosts[1]].ip}", timeout=60)
        host_rtt = 0.0 if dry_run else ping_mean_ms(ping)
        manifest["split"] = {"hosts": hosts, "link": "tap-tcp", "port": SPLIT_PORT, "host_rtt_ms": host_rtt,
                             "base_rtt_ms": None, "parts": [list(p) for p in parts]}
        first += f" --split-rtt-ms {host_rtt:.3f}"
    for h in hosts:  # the same deploy directory on every host
        x(first, host=h)
    flag_doc = {**flags, "arm": r["arm"], "seed": r["seed"], "emulated": True, "host": r["venue"],
                "failure_injection": False, "deadline": r["deadline"], "wan_emulation": "netem per container",
                **{a: env[a] for a in ("HBA_SEED", "CBBA_PARALLELISM", "CBBA_MAX_ROUNDS", "POSTED_CAP",
                                       "POSTED_ONSET")}, **({"split": manifest["split"]} if split else {})}
    put("manifest.json", manifest)
    put("flags.json", flag_doc)
    status = "aborted"
    try:
        if split:  # networks first, joined, the tunnel's base RTT without netem, the deploy dir again, then start
            for h in hosts:
                x(_UNLINK, host=h)  # a stale link of an earlier run
                x(f"env {henv[h]} {dc} up --no-start {' '.join(services[h])}", timeout=600, host=h)
            for h in hosts:
                x(_link(vms[h].ip, vms[next(o for o in hosts if o != h)].ip, listen=h == home), host=h)
            x(_probe(serve=True), host=hosts[1])
            base = 0.0 if dry_run else float(x(_probe(serve=False), timeout=180).split()[-1])
            manifest["split"]["base_rtt_ms"] = base  # flag_doc's too
            floor = min(gt.EDGE_DELAY_MS, gt.CLOUD_DELAY_MS)
            if base / 2 > floor:
                status = "failed"
                raise RuntimeError(f"{rid}: tunnel base RTT {base:.3f} ms: r - b/2 toward the other host would be "
                                   f"negative for a {floor:g} ms one-way delay")
            for h in hosts:
                x(f"{gen} --split-rtt-ms {base:.3f}", host=h)
            put("manifest.json", manifest)
            put("flags.json", flag_doc)
            for h in hosts:  # recreates the containers created above at the measured delays
                x(f"env {henv[h]} {dc} up -d {' '.join(services[h])}", timeout=600, host=h)
        else:
            x(f"env {envs} {dc} up -d", timeout=600)
        if not dry_run:
            for h in hosts:
                health = "; ".join(f"docker exec {PROJECT}-b-{b}-1 python3 -c \"{_get(8080, '/health')}\" "
                                   f">/dev/null 2>&1 && echo ok" for b in brokers[h])
                end = time.time() + FED_TIMEOUT_S
                while x(health, check=False, host=h).count("ok") < len(brokers[h]):
                    if time.time() > end:
                        status = "failed"
                        raise RuntimeError(f"{rid}: not every broker answered within {FED_TIMEOUT_S} s")
                    time.sleep(5)
            for h in hosts if split else ():  # each half's first broker reaches every broker of the other half
                o = next(o for o in hosts if o != h)
                probe = "; ".join(f"docker exec {PROJECT}-b-{brokers[h][0]}-1 python3 -c "
                                  f"\"{_get(8080, '/health', f'10.77.{v[2:]}.2')}\" >/dev/null 2>&1 && echo ok"
                                  for _, v in on[o])
                if x(probe, check=False, host=h).count("ok") < len(on[o]):
                    status = "failed"
                    raise RuntimeError(f"{rid}: cross-host: {h}'s brokers do not reach every broker on {o}")
        t0 = epoch_t0 + delta * math.ceil((time.time() + m.GEN_LEAD_S - epoch_t0) / delta)
        manifest["generator_t0"] = t0
        stat = "grep -E '^cpu[0-9]+ ' /proc/stat"
        before = {h: x(stat, host=h) for h in hosts}
        for h in hosts:
            x(f"env T0={t0:.3f} {henv[h]} {dc} --profile gen up -d --no-deps {' '.join(gens[h])}", timeout=600, host=h)
        wait_s = int(t0 - time.time() + r["warmup_s"] + r["measurement_s"] + 180)
        codes = [c for h in hosts for c in x(f"docker wait {' '.join(f'{PROJECT}-{g}-1' for g in gens[h])}",
                                             timeout=max(wait_s, 60), host=h).split()]
        n_gen = sum(map(len, gens.values()))
        if not dry_run and (len(codes) != n_gen or any(c != "0" for c in codes)):
            status = "failed"
            raise RuntimeError(f"{rid}: generator exit codes {codes}")
        for h in hosts if split and not dry_run else ():
            if x(f"docker inspect -f '{{{{.State.Running}}}}' {SPLIT_LINK}", check=False, host=h).strip() != "true":
                status = "failed"
                raise RuntimeError(f"{rid}: the layer-2 link on {h} went down during the run")
        cpu = {h: cpu_busy(before[h], x(stat, host=h), cpuset(h)) for h in hosts}
        put("cpu.json", cpu_merge(cpu) if split else cpu[home])
        metrics = {}
        for h in hosts:
            raw = x("; ".join(f"printf '%s %s\\n' {v} \"$(docker exec {PROJECT}-inf-{v}-1 python3 -c "
                              f"\"{_get(18080, '/metrics')}\" 2>/dev/null)\"" for _, v in on[h]), check=False, host=h)
            for line in raw.splitlines():
                v, _, doc = line.partition(" ")
                try:
                    metrics[v] = json.loads(doc)
                except ValueError:
                    pass
        put("inference-metrics.json", metrics)
        status = "completed"
    finally:  # teardown whatever happened; a teardown error must not hide the run's own
        for h in hosts:
            for cmd in ([_UNLINK] if split else []) + [
                    f"{dc} --profile gen down --remove-orphans -t 10",
                    f"docker run --rm --cpuset-cpus {m.CONTROL_CPUSET} -v $PWD/{rd}:/r --entrypoint chown {IMAGE} "
                    f"-R $(id -u):$(id -g) /r"]:
                try:
                    x(cmd, timeout=300, check=cmd == _UNLINK, host=h)  # a tap left behind is logged
                except Exception as e:  # noqa: BLE001
                    m.logger.error("%s: teardown step failed on %s: %r (run multi_vm_runner --stop by hand)", rid, h, e)
        if split and not dry_run:  # every node's files into the first host's run directory, a shared name fails
            for o in hosts[1:]:
                try:
                    pack = x(f"cd {rd} && find . -maxdepth 1 -type f -print0 | tar -czf - --null -T - | base64 -w0",
                             timeout=600, host=o)
                    x(f"cd {rd} && base64 -d | tar -xzkf -", timeout=600, input=pack)
                except Exception as e:  # noqa: BLE001
                    status = "failed"
                    manifest["collection"] = f"{o}: {e!r}"
                    m.logger.error("%s: collecting %s's files failed: %r", rid, o, e)
        manifest.update(status=status, t_end=time.time())
        m.record_clocks(manifest, "end", [vms[h] for h in hosts], dry_run=dry_run)
        put("manifest.json", manifest)
    gate = (f"docker run --rm --network none --cpuset-cpus {m.CONTROL_CPUSET} --user $(id -u):$(id -g) "
            f"-v $PWD:/w:ro -v $PWD/{rd}:/run -w /w --entrypoint python3 {IMAGE} -m scripts.testbed_sequence gate /run")
    x(gate, timeout=3600, check=False)
    if dry_run:
        return {"status": "dry-run", "gate": None}
    try:
        g = json.loads(m._exec(vms[home], f"cat {code}/{rd}/gates.json", timeout=60) or "")
    except ValueError:
        g = {"ok": False, "failures": ["gate wrote no gates.json"]}
    return {"status": status, "gate": g}


# ---------------------------------------------------------------------------- the stage driver (vm1)


def _done(r: dict) -> bool:
    """A run its VM holds as completed with no failing gate (``--resume``)."""
    d = f"{m.REMOTE_PROJECT_DIR}/results/{SUBDIR}/{r['run_id']}"
    raw = m._exec(_vm(members(r["venue"])[0]), f"cat {d}/manifest.json; echo; echo ---; cat {d}/gates.json", timeout=60) or ""
    man, _, gat = raw.partition("\n---\n")
    try:
        return json.loads(man).get("status") == "completed" and not json.loads(gat).get("failures")
    except ValueError:
        return False


def run_stage(rows, *, tokens_per_demand: float, kappa=None, opslog, progress=print,
              resume: bool = False, dry_run: bool = False, run_one=run_one) -> None:
    """One queue per VM in the CSV's order, all four in parallel under one lock session; the lock's end is the
    longest queue's minutes at 1.5 x the plan, then at the measured pace + 10%, rewritten after every run. A failed
    run or gate stops its queue at once and the others after their current run; the stage then raises."""
    from scripts.testbed_sequence import StageStopped, _stamp

    check_tokens_per_demand(tokens_per_demand)
    if any(r.get("lam_star") is None for r in rows):
        raise SystemExit("scaleout rows without lambda*_shape: rebuild them with --stage scaleout")
    session = f"NPS-scaleout-{int(time.time())}"
    guard, stop, failures = threading.RLock(), threading.Event(), []

    def log(text: str) -> None:
        line = f"- {_stamp()} NPS scaleout: {text}"
        if dry_run:
            progress(f"[dry-run] opslog: {line}")
            return
        p = Path(str(opslog)).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        with guard, p.open("a") as f:
            f.write(line + "\n")

    for vm in m.VMS:
        m.assert_cluster_idle(vm, session, dry_run=dry_run)
    venues = [h for h in HOSTS if any(r["venue"] == h for r in rows)] + sorted({r["venue"] for r in rows} - set(HOSTS))
    queues = {h: [r for r in rows if r["venue"] == h and not (resume and not dry_run and _done(r))] for h in venues}
    left = {h: sum(r["minutes"] for r in q) for h, q in queues.items()}
    t_lock, state = time.time(), {"pace": 1.5, "spent": 0.0, "planned": 0.0}

    def lock_until() -> float:
        return time.time() + 60 * (state["pace"] * chain(left) + 15)

    def write_locks(strict: bool = False) -> float:
        end = lock_until()
        for vm in m.VMS:
            try:
                m.write_lock(vm, session, end, dry_run=dry_run, start=t_lock)
            except Exception as e:  # noqa: BLE001 - a refresh that misses (an SSH timeout) leaves the older lock; the next refresh rewrites it
                if strict:
                    raise
                log(f"lock refresh failed on {vm.name}, kept the previous lock: {e!r}")
        return end

    write_locks(strict=True)
    n = sum(map(len, queues.values()))
    log(f"scaleout start: {n} runs ({len(rows) - n} done before) on {', '.join(f'{h} {len(q)}' for h, q in queues.items())}, "
        f"session {session}, rho x lambda*_shape per edge, tokens/demand {tokens_per_demand:g}, "
        f"commit {m._git_commit()[:12]}")

    def queue(h: str) -> None:
        for i, r in enumerate(queues[h], 1):
            if stop.is_set():
                return
            progress(f"{_stamp()} [scaleout {h}] {i}/{len(queues[h])} start {r['run_id']} ({left[h]:.0f} min left)")
            t = time.time()
            try:
                res = run_one(r, session=session, tokens_per_demand=tokens_per_demand,
                              kappa=kappa, dry_run=dry_run)
            except Exception as e:  # noqa: BLE001 - run_one tore its compose down; stop the stage
                res = {"status": "aborted", "gate": {"failures": [f"run raised {e!r}"]}}
            with guard:
                left[h] -= r["minutes"]
            if dry_run:
                continue
            fails = (res.get("gate") or {}).get("failures", ["no gate record"])
            took = (time.time() - t) / 60
            with guard:
                state["spent"] += took
                state["planned"] += r["minutes"]
                state["pace"] = 1.1 * state["spent"] / state["planned"]
                end = lock_until() if stop.is_set() else write_locks()
                hours = state["spent"] / state["planned"] * chain(left) / 60
            line = (f"{h} {i}/{len(queues[h])} {r['run_id']} {res.get('status')} in {took:.1f} min, gates "
                    + ("PASS" if not fails else f"FAIL: {'; '.join(fails[:3])}")
                    + f"; {hours:.1f} h left, lock to {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(end))}")
            progress(f"{_stamp()} [scaleout {h}] {line}")
            log(line)
            if res.get("status") != "completed" or fails:
                failures.append(line)
                stop.set()
                return

    try:
        threads = {}

        def after(h: str, first: list) -> None:  # a pair's queue waits for its hosts' own queues
            for th in first:
                th.join()
            try:
                queue(h)
            except BaseException as e:  # an error outside run_one stops the stage, not just this queue
                with guard:
                    failures.append(f"{h} queue raised {e!r}")
                stop.set()

        for h in queues:
            first = [threads[x] for x in members(h) if x in threads] if "+" in h else []
            threads[h] = threading.Thread(target=after, args=(h, first), name=f"scaleout-{h}")
            threads[h].start()
        for th in threads.values():
            th.join()
        if failures:
            raise StageStopped(failures[0])
        log(f"scaleout done: {n} runs, every gate passed")
    except BaseException as e:
        log(f"scaleout STOPPED: {e!r}")
        raise
    finally:
        for vm in m.VMS:
            m.remove_lock(vm, session, dry_run=dry_run)


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="E-S stage helpers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("lambdas", help=f"write {LAMBDA_FILE} (needs numpy: the laptop)")
    w.add_argument("--tokens-per-demand", type=float, required=True)
    a = ap.parse_args(argv)
    doc = write_lambdas(a.tokens_per_demand)
    for key, lam in doc["lam_star_per_edge"].items():
        print(f"{key}: {lam:.3f} pipelines/s per edge")


if __name__ == "__main__":
    main()
