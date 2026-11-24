"""Emulated scale-out deploy directory (O1; F-9): a nested topology of K clouds with M edge sites each.

Writes, into ``--out``:

- ``topology.yaml``: clouds C1..CK, edges E1..E(K*M), each edge feeding exactly one parent cloud (F-9 T1); every
  node on its own emulated VM vm1..vm(K*(M+1)), between 3 (the testbed's own shape, the E-S anchor) and 32
  brokers. Each node lists ``counts``: one export count per termination level of the routes through it, derived
  from the template set (F-9 T3; two at an edge, cloud-bound and edge-only, with today's templates). Routes are
  upward paths (T2) by construction of ``routes.admissible_routes``; WAN is delay only and each node is one pool
  (T5), so V-2 on the leaf family certifies laminarity.
- ``wan.yaml``: the round trip of every domain pair, r_u + r_v, with r the node's one-way egress delay
  (``--edge-delay-ms``, ``--cloud-delay-ms``); deadlines read it, as on the testbed.
- ``capacity/<vm>.json``: the bench file (``--bench``) per emulated VM, labelled ``emulated``; brokers, workers
  and the sampled-sleep servers (``scripts.scaleout.sampler``) all read it.
- ``models.yaml``: the model map and pins of ``--models`` (the servers sleep instead of loading the files).
- ``docker-compose.yaml``: per VM its broker (the DomainBroker CLI), N_w workers on the endpoint backend and one
  sampled-sleep server; one generator per edge (profile ``gen``). One bridge network 10.77.0.0/16, VM i's
  containers in 10.77.i.0/24; each container's egress to another domain's subnet goes through
  ``netem delay r_v`` (NET_ADMIN, iproute2 in the platform image), traffic inside a domain is not delayed.
  The worktree's ``src`` and ``scripts`` are mounted read-only, so no image rebuild is needed.

With ``--split-rtt-ms b`` the same deploy directory serves two hosts (``scripts.scaleout.stage``, two-host split):
each service is labelled ``nps.part`` (``stage.split_parts``: a cloud and its edges on one host) and each host
starts its own part. The network keeps its subnet and every fixed address; its bridge gets a fixed name, so the
stage can join the two hosts' bridges into one layer-2 segment (a tap port each, frames over TCP), and the link's MTU.
The gateway is ``10.77.0.${NPS_GW}``, one per host, outside every node's /24. Toward a /24 on the other host a
container delays by r_v - b/2 instead of r_v (its own band, 1:2), so with the measured base RTT b of the wire the
round trip stays r_u + r_v, the value wan.yaml records; every other rule is the single-host one.

The generators' ``LAM_STAR`` is the total offered rate; scale it with the number of edges to hold per-edge load.

    python -m scripts.scaleout.gen_topology --clouds 2 --edges-per-cloud 3 --bench deploy/local/capacity/vm1.json \
        --models deploy/local/models.yaml --out /tmp/emu-K2M3
    RUN_ID=emu EPOCH_T0=$(date +%s) docker compose -f /tmp/emu-K2M3/docker-compose.yaml up -d
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import yaml

from src.market.routes import TEMPLATES, Cloud, EdgeSite, Topology, leaf_family

MIN_BROKERS, MAX_BROKERS = 3, 32
REPO = Path(__file__).resolve().parents[2]
EDGE_DELAY_MS, CLOUD_DELAY_MS = 15.0, 5.0  # one-way egress delays r of an edge and of a cloud
PASS_ENV = ("ALLOCATOR", "FEDERATION", "RESERVATION_LEDGER", "GOVERNANCE", "PRICES", "ARM", "HBA_SEED",
            "CBBA_PARALLELISM", "CBBA_MAX_ROUNDS", "OFFERED_TEMPLATES", "POSTED_CAP", "POSTED_ONSET", "EXA_INTERVAL_S")


def nested_topology(clouds: int, edges_per_cloud: int) -> Topology:
    """C1..CK on vm1..vmK, then each cloud's M edges on the next VMs."""
    b = clouds * (edges_per_cloud + 1)
    if not MIN_BROKERS <= b <= MAX_BROKERS:
        raise ValueError(f"K (M + 1) = {b} brokers, outside [{MIN_BROKERS}, {MAX_BROKERS}]")
    cl = {f"C{k}": Cloud(vms=(f"vm{k}",), broker_vm=f"vm{k}") for k in range(1, clouds + 1)}
    edges = {}
    for k in range(clouds):
        for m in range(edges_per_cloud):
            i = k * edges_per_cloud + m + 1
            edges[f"E{i}"] = EdgeSite(vm=f"vm{clouds + i}", parent=f"C{k + 1}")
    return Topology(edges=edges, clouds=cl)


def export_counts(topo: Topology, templates=tuple(TEMPLATES)) -> dict[str, tuple[str, ...]]:
    """Node -> its exported counts, one per termination level of the routes through it (the leaf family's blocks)."""
    fam = leaf_family(topo, templates)
    return {n: tuple(sorted(kind for d, kind in fam if d == n)) for n in [*topo.edges, *topo.clouds]}


def _vm_index(vm: str) -> int:
    return int(vm[2:])


def _netem(i: int, delay_ms: float, cross: tuple[float, list[int]] | None = None) -> str:
    """prio root, own /24 to the undelayed band 1:1, the rest of 10.77/16 to ``netem delay`` in band 1:3; with
    *cross* (delay, other host's node indices), those /24s to ``netem delay`` in band 1:2."""
    dev = "eth0"
    s = (f"tc qdisc add dev {dev} root handle 1: prio bands 3 priomap {' '.join(['0'] * 16)} && "
         f"tc qdisc add dev {dev} parent 1:3 handle 30: netem delay {delay_ms:g}ms && "
         f"tc filter add dev {dev} parent 1: protocol ip prio 1 u32 match ip dst 10.77.{i}.0/24 flowid 1:1 && "
         f"tc filter add dev {dev} parent 1: protocol ip prio 2 u32 match ip dst 10.77.0.0/16 flowid 1:3")
    if cross:
        s += f" && tc qdisc add dev {dev} parent 1:2 handle 20: netem delay {cross[0]:g}ms" + "".join(
            f" && tc filter add dev {dev} parent 1: protocol ip prio 1 u32 match ip dst 10.77.{j}.0/24 flowid 1:2"
            for j in cross[1])
    return s


def _service(role: str, vm: str, host: int, delay_ms: float, cmd: list[str], env: dict, depends=(), cpuset=None,
             split=None) -> dict:
    i = _vm_index(vm)
    labels = {"nps.role": role, "nps.vm": vm}
    cross = None
    if split:  # (base RTT b, [part of each VM's nodes]): toward the other host, r_v - b/2
        base, parts = split
        p = next(n for n, vms in enumerate(parts) if vm in vms)
        labels["nps.part"] = str(p)
        cross = (round(delay_ms - base / 2, 6), [_vm_index(v) for q, vms in enumerate(parts) if q != p for v in vms])
    s = {"image": "neural-pubsub:latest", "labels": labels, "cap_add": ["NET_ADMIN"],
         "volumes": [f"{REPO / 'src'}:/app/src:ro", f"{REPO / 'scripts'}:/app/scripts:ro", "./:/app/deploy:ro",
                     f"{REPO / 'results'}:/results"],
         "networks": {"emu": {"ipv4_address": f"10.77.{i}.{host}"}},
         "entrypoint": ["sh", "-c", f"{_netem(i, delay_ms, cross)} && exec python3 " + " ".join(cmd)],
         "environment": {"PYTHONUNBUFFERED": "1", "EPOCH_S": "${EPOCH_S:-2.0}", "EPOCH_T0": "${EPOCH_T0:-0.0}",
                         "WORKER_INFERENCE_TOKENS_PER_DEMAND": "${WORKER_INFERENCE_TOKENS_PER_DEMAND:-256.0}",
                         "WORKER_LIGHT_MS_PER_DEMAND": "${WORKER_LIGHT_MS_PER_DEMAND:-100.0}", **env}}
    if depends:
        s["depends_on"] = list(depends)
    if cpuset:  # every emulated container off the host's control core (the stage's ``--cpuset``)
        s["cpuset"] = cpuset
    if role == "generator":
        s["profiles"] = ["gen"]
    return s


def compose(topo: Topology, delay_ms: dict[str, float], n_w: int, p_star: int, cpuset: str | None = None,
            split_rtt_ms: float | None = None, diag: bool = False) -> dict:
    node_vm = {n: e.vm for n, e in topo.edges.items()} | {n: c.broker_vm for n, c in topo.clouds.items()}
    split, net = None, {"ipam": {"config": [{"subnet": "10.77.0.0/16"}]}}
    if split_rtt_ms is not None:
        from scripts.scaleout.stage import SPLIT_BRIDGE, SPLIT_MTU, split_parts

        if split_rtt_ms / 2 > min(delay_ms.values()):
            raise ValueError(f"base RTT {split_rtt_ms:g} ms: half of it exceeds the smallest one-way delay")
        split = (split_rtt_ms, split_parts(len(topo.clouds), len(topo.edges) // len(topo.clouds)))
        net = {"driver_opts": {"com.docker.network.bridge.name": SPLIT_BRIDGE,
                               "com.docker.network.driver.mtu": str(SPLIT_MTU)},
               "ipam": {"config": [{"subnet": "10.77.0.0/16", "gateway": "10.77.0.${NPS_GW:-1}"}]}}
    broker = {n: f"b-{n.lower()}" for n in node_vm}
    # every URL names a container's fixed address: under 16 brokers Docker's embedded DNS fails lookups mid-run
    ip = lambda vm, host: f"10.77.{_vm_index(vm)}.{host}"
    address = [f"{vm}={ip(vm, 2)}" for vm in node_vm.values()]
    run_dir = "/results/scaleout/${RUN_ID:-emu}"
    arm_env = {k: f"${{{k}:-}}" for k in PASS_ENV}
    broker_env = {**arm_env, "NPS_DIAG": "1"} if diag else arm_env  # only a diagnostic run's compose names it
    svcs = {}
    for n, vm in node_vm.items():
        d = delay_ms[n]
        svcs[f"inf-{vm}"] = _service("inference", vm, 3, d, [
            "-m", "scripts.scaleout.sampler", f"--bench=deploy/capacity/{vm}.json", "--models=deploy/models.yaml",
            f"--p={p_star}", "--host=0.0.0.0", "--port=18080"], {}, cpuset=cpuset, split=split)
        svcs[broker[n]] = _service("broker", vm, 2, d, [
            "-m", "src.broker.domain_broker", f"--vm={vm}", "--port=8080", "--address", *address,
            "--topology=deploy/topology.yaml", "--capacity-dir=deploy/capacity", "--models=deploy/models.yaml",
            f"--run-dir={run_dir}", "--run-id=${RUN_ID:-emu}"], broker_env, cpuset=cpuset, split=split)
        for j in range(n_w):
            w = f"w-{vm}-{j}"
            svcs[w] = _service("worker", vm, 10 + j, d, [
                "-m", "src.worker", f"--node-id={w}", f"--domain=d{_vm_index(vm)}", "--slice=URLLC",
                f"--broker-url=http://{ip(vm, 2)}:8080", "--port=8081", f"--callback-url=http://{ip(vm, 10 + j)}:8081"], {
                "WORKER_COMPUTE_BACKEND": "endpoint", "WORKER_INFERENCE_API": "decide",
                "WORKER_INFERENCE_ENDPOINT": f"http://{ip(vm, 3)}:18080",
                "WORKER_INFERENCE_MODEL_MAP": "deploy/models.yaml",
                "WORKER_INFERENCE_SERVICE_CURVE": f"deploy/capacity/{vm}.json", **arm_env},
                depends=(broker[n], f"inf-{vm}"), cpuset=cpuset, split=split)
    for n, e in topo.edges.items():
        svcs[f"g-{n.lower()}"] = _service("generator", e.vm, 5, delay_ms[n], [
            "-m", "src.workload.edge_generator", f"--origin={n}", f"--broker-url=http://{ip(e.vm, 2)}:8080",
            "--seed=${SEED:-1}", "--workload=${WORKLOAD:-W0}", "--lam-star=${LAM_STAR:-}", "--rho=${RHO:-1.0}",
            "--kappa=${KAPPA:-}", "--deadline=${DEADLINE:-tight}", "--warmup=${WARMUP_S:-0}",
            "--duration=${DURATION_S:-}", "--t0=${T0:-}", "--epoch-t0=${EPOCH_T0:-}", "--epoch-s=${EPOCH_S:-2.0}",
            "--tokens-per-demand=${WORKER_INFERENCE_TOKENS_PER_DEMAND:-256.0}",
            "--misreport=${MISREPORT:-none}", "--misreport-fraction=${MISREPORT_FRACTION:-0.2}",
            "--deploy-dir=/app/deploy", f"--out-dir={run_dir}"], {}, depends=(broker[n],), cpuset=cpuset, split=split)
    return {"name": "nps-emu", "services": svcs, "networks": {"emu": net}}


def generate(out, *, clouds: int, edges_per_cloud: int, bench, models, edge_delay_ms: float = EDGE_DELAY_MS,
             cloud_delay_ms: float = CLOUD_DELAY_MS, templates=tuple(TEMPLATES), cpuset: str | None = None, split_rtt_ms: float | None = None,
             diag: bool = False) -> Topology:
    out = Path(out)
    topo = nested_topology(clouds, edges_per_cloud)
    counts = export_counts(topo, templates)
    (out / "capacity").mkdir(parents=True, exist_ok=True)
    doc = {"edges": {n: {"vm": e.vm, "parent": e.parent, "counts": list(counts[n])} for n, e in topo.edges.items()},
           "clouds": {n: {"vms": list(c.vms), "broker_vm": c.broker_vm, "counts": list(counts[n])}
                      for n, c in topo.clouds.items()}}
    head = f"# Emulated scale-out (O1): K={clouds} clouds x M={edges_per_cloud} edges, generated; do not edit.\n"
    (out / "topology.yaml").write_text(head + yaml.safe_dump(doc, sort_keys=False))
    delay = {**{n: edge_delay_ms for n in topo.edges}, **{n: cloud_delay_ms for n in topo.clouds}}
    pairs = {f"{a}-{b}": {"rtt_ms": delay[a] + delay[b]} for a, b in combinations(delay, 2)}
    (out / "wan.yaml").write_text(head + yaml.safe_dump({"jitter_ms": 0, "pairs": pairs}, sort_keys=False))
    bench_doc = json.loads(Path(bench).read_text())
    bench_doc["emulated"] = f"sampled sleeps fitted to {Path(bench).name} (scripts.scaleout.sampler)"
    bench_doc.pop("local_fixture", None)
    for vm in [*(e.vm for e in topo.edges.values()), *(c.broker_vm for c in topo.clouds.values())]:
        (out / "capacity" / f"{vm}.json").write_text(json.dumps({**bench_doc, "vm": vm}, indent=2, sort_keys=True))
    m = yaml.safe_load(Path(models).read_text())
    m["emulated"] = "pins only: the sampled-sleep servers load no model file"
    (out / "models.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    c = compose(topo, delay, int(bench_doc.get("n_w", 1)), int(bench_doc["p_star"]), cpuset, split_rtt_ms, diag)
    (out / "docker-compose.yaml").write_text(head + yaml.safe_dump(c, sort_keys=False))
    return topo


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clouds", type=int, required=True, help="K")
    ap.add_argument("--edges-per-cloud", type=int, required=True, help="M")
    ap.add_argument("--bench", required=True, help="bench file the sampler is fitted to")
    ap.add_argument("--models", default="deploy/models.yaml")
    ap.add_argument("--edge-delay-ms", type=float, default=EDGE_DELAY_MS)
    ap.add_argument("--cloud-delay-ms", type=float, default=CLOUD_DELAY_MS)
    ap.add_argument("--cpuset", default=None, help="pin every container to these cores (a testbed VM: 1-<n-1>)")
    ap.add_argument("--split-rtt-ms", type=float, default=None,
                    help="two hosts (stage.split_parts) with this measured base RTT between them")
    ap.add_argument("--diag", action="store_true", help="the brokers time their control loop (src.broker.diag)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        topo = generate(a.out, clouds=a.clouds, edges_per_cloud=a.edges_per_cloud, bench=a.bench, models=a.models,
                        edge_delay_ms=a.edge_delay_ms, cloud_delay_ms=a.cloud_delay_ms, cpuset=a.cpuset,
                        split_rtt_ms=a.split_rtt_ms, diag=a.diag)
    except ValueError as e:
        ap.error(str(e))
    print(f"{len(topo.clouds) + len(topo.edges)} brokers -> {a.out}")


if __name__ == "__main__":
    main()
