"""Run-level validity gates beside the replay's per-epoch V-1, V-2 and V-6 (15 section 3.4).

V-5: zero exposure loss (W*(F) - W*(P)) on every epoch whose arrivals are one template with no fragment and
whose blocks carry one recipe each; vacuous otherwise. V-7 (per stage class): every DU stage reports ``device``,
every ``data_collect`` stage ``light``, every model stage ``endpoint`` with the sha256 that models.yaml pins
for its stage type. The image digest and the in-image preflight parts of V-7 are deployment checks, not here.

R-1 (planning/16 section 2 item 5), replacing V-8, one check per assumption,
per epoch and VM, on the inference servers' ``/metrics`` (``inference-metrics.json``) and the logs:

- G-a (A0): busy thread-seconds at most P*_v Delta, concurrency at most P*_v, and the pool sized to C_v / Delta.
- G-b (A2): realised mean service time per (VM, stage type) at most 1.1 x the recipe's (V-8's drift rule);
  below it the export is conservative (exposure), reported, not gated; and the same for each VM pooled over its
  stage types. A mean fails only past its sampling error (G_B_ALPHA per run, over all the means judged).
- G-c (A4): the host's O_v at each tick equals O_v recomputed from its logged ledger events, whose commits
  match the decisions' stage VMs and the tick's recipe seconds and whose completions match stage-log rows;
  and O_v(k) plus the work committed in epoch k is at most C_v.
- G-d (A1): thread-seconds idle while a call waited for a thread (min(idle, waiting) integrated) at most 1% of P*_v Delta
  per epoch on all but 1% of the measured epochs (the rest are reported stalls), and at most 1% over the run.
- ``recipe_fit``: every recipe at most P*_v Delta and every model stage at most Delta on each VM of its block
  (``test_every_admissible_recipe_fits_one_epoch``; a failure replaces 11b's bench stop condition).

R-5 (11b row 5; 12-PLAN V15 ruling 4): the share of a run's EXA clearings (one per epoch without EXA-I's interval
I) with at least one over-bid block (more bids whose menu holds the block than its count) and the cell-validity
flag at a 10% floor (``r5_cell`` pools a cell's runs); V-3, the misreport certificate (largest gain from scaling an
agent's reported values, all at once or one request at a time, under VCG, zero within tolerance), on seeded EXA
clearings (each on its own arrivals and counts: truthfulness within a clearing) and on the replay's solves over
DEP snapshots, which carry no batching wait.

``exa_clearings``: an EXA run's exa lines per tag, its sub clearings' timing and its epoch_skew share.

``python -m scripts.replay.gates RUN_DIR`` prints the per-run report (``report``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from src.inference.server import load_models_yaml
from src.market import exact
from src.market.export import recipe_seconds, stage_key
from src.market.routes import TEMPLATES, stage_class
from src.measurement.epoch_log import read_manifest, read_run

TOL = 1e-6


def v5(run_dir, results) -> dict:
    """``results``: the replay's EpochResults of the run. V-5 applies to an epoch whose arrivals are one template
    with no fragment and whose every logged block has one recipe (15 section 3.4); single-template epochs whose
    blocks carry more recipes (the export packs every template's recipes) are reported, not gated."""
    arrivals: dict[int, list] = {}
    one_recipe: dict[int, bool] = {}
    for r in read_run(run_dir):
        arrivals.setdefault(r.epoch, []).extend(r.arrivals)
        if r.domain != "exa":
            one_recipe[r.epoch] = one_recipe.get(r.epoch, True) and all(len(v) == 1 for v in r.recipes.values())
    n, fail, other = 0, [], {"epochs": 0, "exposure": 0.0}
    for res in results:
        arr = arrivals.get(res.epoch, [])
        templates = {a.template for a in arr}
        if len(templates) != 1 or any(a.stages is not None for a in arr) or res.exposure is None:
            continue
        if not one_recipe.get(res.epoch, False):
            other["epochs"] += 1
            other["exposure"] += res.exposure
            continue
        n += 1
        if res.exposure > TOL:
            fail.append(f"V-5 epoch {res.epoch} exposure {res.exposure:.6g} > 0 (single template {templates.pop()})")
    return {"epochs": n, "failures": fail, "single_template_other_recipes": other}


def _stages(run_dir) -> dict:
    """(pipeline, stage id) -> Stage, from the logged arrivals (a fragment's own stage list, else its template)."""
    out = {}
    for r in read_run(run_dir):
        for a in r.arrivals:
            stages = a.stages if a.stages is not None else TEMPLATES[a.template]().stages.values()
            out.update({(a.req_id, s.id): s for s in stages})
    return out


#: Backends of a model stage an inference server served: the real server ("endpoint") and the scale-out's sampled-sleep
#: server ("sampled"). G-b, G-e and the wait measure read both; V-7 (real inference) passes "endpoint" only.
SERVED = ("endpoint", "sampled")


def v7(run_dir, models_yaml) -> dict:
    models = load_models_yaml(models_yaml)
    stages, rows, fail = _stages(run_dir), Counter(), []
    for path in sorted(Path(run_dir).glob("stages-*.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                key = f"{row['pipeline']}/{row['stage']}"
                s = stages.get((row["pipeline"], row["stage"]))
                if s is None:
                    fail.append(f"V-7 {key} not among the logged arrivals' stages")
                    continue
                cls = stage_class(s)
                rows[cls] += 1
                want = {"device": "device", "light": "light", "model": "endpoint"}[cls]
                if row["backend"] != want:
                    fail.append(f"V-7 {key} ({cls}) backend {row['backend']!r} != {want!r}")
                elif cls == "model" and row["model_sha256"] != models.sha256_for(s.stage_type):
                    fail.append(f"V-7 {key} ({s.stage_type}) sha256 {row['model_sha256'][:12]} != pinned")
    return {"failures": fail, "rows": dict(rows)}


# ---------------------------------------------------------------- R-1: G-a .. G-d

DRIFT = 0.10  # G-b: V-8's drift rule
G_B_ALPHA = 0.01  # G-b: a row's ratio has sd ~0.09, so the top of a run's ~64 thin means crosses 1.1 x by chance
IDLE_SHARE = 0.01  # G-d
STALL_SHARE = 0.01  # G-d: stall epochs a VM may have, as a share of its measured epochs


def _stage_rows(run_dir) -> list[dict]:
    out = []
    for path in sorted(Path(run_dir).glob("stages-*.csv")):
        with path.open() as f:
            out.extend(csv.DictReader(f))
    return out


def g_a(metrics, capacity_s=None, k0: int | None = None) -> dict:
    """``metrics``: server name (its VM) -> ``/metrics``; ``capacity_s``: the logged C_v per VM, if known."""
    fail, n, share = [], 0, 0.0
    for name, m in sorted(metrics.items()):
        p, d = m["p"], m["epoch_s"]
        if m["max_concurrency"] > p:
            fail.append(f"G-a {name} concurrency {m['max_concurrency']} > P* {p}")
        c = (capacity_s or {}).get(name)
        if c is not None and abs(p * d - c) > 1e-6 * max(1.0, c):
            fail.append(f"G-a {name} pool P* x Delta {p * d:g} != C_v {c:g}")
        for e in m["epochs"]:
            if k0 is not None and e["k"] < k0:
                continue
            n += 1
            share = max(share, e["busy_s"] / (p * d))
            if e["busy_s"] > p * d * (1 + 1e-6):
                fail.append(f"G-a {name} epoch {e['k']} busy {e['busy_s']:.4g} s > P* x Delta {p * d:.4g} s")
    return {"epochs": n, "failures": fail, "max_busy_share": share}


def g_d(metrics, k0: int | None = None) -> dict:
    """Work conservation per VM: an epoch idle while queued over 1% of P* x Delta is a stall (a lone scheduling
    hiccup: a warning); the VM fails when over STALL_SHARE of its measured epochs stall or its run total is over 1%
    of its run capacity."""
    fail, warn, n, worst = [], [], 0, 0.0
    for name, m in sorted(metrics.items()):
        cap = m["p"] * m["epoch_s"]
        eps = [e for e in m["epochs"] if k0 is None or e["k"] >= k0]
        n += len(eps)
        stalls = []
        for e in eps:
            idle = e.get("idle_queued_s", 0.0)
            worst = max(worst, idle / cap)
            if idle > IDLE_SHARE * cap + 1e-12:
                stalls.append(f"G-d {name} epoch {e['k']} idle while queued {idle:g} s > 1% of P* x Delta "
                              f"({IDLE_SHARE * cap:g} s)")
        (fail if len(stalls) > STALL_SHARE * len(eps) else warn).extend(stalls)
        total = sum(e.get("idle_queued_s", 0.0) for e in eps)
        if total > IDLE_SHARE * cap * len(eps) + 1e-9:
            fail.append(f"G-d {name} idle while queued {total:.4g} s over the run > 1% of its P* x Delta "
                        f"({IDLE_SHARE * cap * len(eps):.4g} s)")
    return {"epochs": n, "failures": fail, "warnings": warn, "max_idle_queued_share": worst}


def _tables(run_dir) -> dict:
    """domain -> sorted [(epoch, service table)] of its tick lines."""
    out = defaultdict(list)
    for r in read_run(run_dir):
        if r.domain != "exa" and r.service_s:
            out[r.domain].append((r.epoch, r.service_s))
    return out


def _table_at(tables, domain: str, epoch: int):
    """The service table of the domain's latest tick at or before ``epoch`` (its first if none)."""
    ts = tables.get(domain) or []
    best = [t for k, t in ts if k <= epoch]
    return best[-1] if best else (ts[0][1] if ts else {})


def g_b(run_dir, tpd: float) -> dict:
    stages, tables = _stages(run_dir), _tables(run_dir)
    real, want, n, rows = Counter(), Counter(), Counter(), []
    for row in _stage_rows(run_dir):
        s = stages.get((row["pipeline"], row["stage"]))
        if row.get("backend") not in SERVED or s is None or str(row.get("success")) != "True":
            continue
        t = _table_at(tables, row["domain"], int(row["epoch"])).get(row["vm"], {})
        k = stage_key(s, tpd)
        if k not in t:
            continue
        g = f"{row['vm']}/{s.stage_type}"
        real[g] += float(row["service_ms"]) / 1000
        want[g] += t[k]
        n[g] += 1
        rows.append(float(row["service_ms"]) / 1000 / t[k])
    ratio = {g: real[g] / want[g] for g in want if want[g] > 0}
    vms = {g.split("/")[0] for g in ratio}
    pooled = {vm: sum(real[g] for g in ratio if g.split("/")[0] == vm) / sum(want[g] for g in ratio
                                                                              if g.split("/")[0] == vm) for vm in vms}
    pooled_n = {vm: sum(n[g] for g in ratio if g.split("/")[0] == vm) for vm in vms}
    sd = statistics.stdev(rows) if len(rows) > 1 else 0.0  # the run's spread of a row's ratio to its recipe
    z = statistics.NormalDist().inv_cdf(1 - G_B_ALPHA / max(1, len(ratio) + len(pooled)))  # one-sided, Bonferroni

    def over(r, k):  # the mean of k rows is over the drift past its sampling error
        return r - z * sd / k ** 0.5 > 1 + DRIFT + 1e-9

    fail = [f"G-b {g} realised mean {real[g] / n[g]:.4g} s > {1 + DRIFT:g} x recipe {want[g] / n[g]:.4g} s "
            f"(ratio {r:.3f}, {n[g]} rows, row sd {sd:.3f})" for g, r in sorted(ratio.items()) if over(r, n[g])]
    fail += [f"G-b {vm} pooled over its stage types realised {r:.3g} x recipe (ratio {r:.3f}, {pooled_n[vm]} rows, "
             f"row sd {sd:.3f})" for vm, r in sorted(pooled.items()) if over(r, pooled_n[vm])]
    return {"ratio": ratio, "rows": dict(n), "pooled": pooled, "failures": fail}


def g_c(run_dir, tpd: float) -> dict:
    """The ledger against the tick lines. Capacity: O_v at a tick plus the epoch's commits <= C_v; under
    capacity_semantics "continuous" (B1-continuous admits on the live C_v - O_v) O_v <= C_v after every commit.
    LED0 (RESERVATION_LEDGER off) over-commits by design: there the per-epoch overflows are counted (over_commit),
    the bookkeeping checks still fail. A segment writes its stage rows when it ends, so a completion with no stage
    row is cut by the teardown, not lost, when its segment is still open at the host's last tick and the pipeline's
    offered deadline had not passed by then, or the pipeline had an event at the host in that last epoch (late under
    load, still progressing) (``in_flight_at_end``); a segment open past its deadline with no event in the host's last
    epoch is stranded and fails."""
    fpath = Path(run_dir) / "flags.json"
    flags = json.loads(fpath.read_text()) if fpath.exists() else {}
    continuous = flags.get("capacity_semantics") == "continuous"
    led0 = flags.get("RESERVATION_LEDGER") == "off"
    over = 0
    recs = read_run(run_dir)
    stages = _stages(run_dir)
    done = {(r["domain"], r["pipeline"], r["stage"]) for r in _stage_rows(run_dir) if str(r.get("success")) == "True"}
    vms_of, due = {}, {}
    for r in recs:
        for a in r.arrivals:
            if a.t_arrival is not None:
                offered = a.deadline_ms if a.deadline_orig_ms is None else a.deadline_orig_ms  # batched: left at clearing
                due[a.req_id] = max(due.get(a.req_id, 0.0), a.t_arrival + offered / 1000)
        for d in r.decisions:
            if d.route_id is not None:
                vms_of.setdefault(d.req_id, {}).update(d.stage_vms)
    fail, checks, in_flight = [], 0, 0
    by_dom = defaultdict(list)
    for r in recs:
        if r.domain != "exa":  # centralised arms log their placer's ledger per domain too
            by_dom[r.domain].append(r)
    for dom, lines in sorted(by_dom.items()):
        open_: dict[tuple, tuple] = {}
        prev, no_row = None, defaultdict(list)
        for line in lines:  # a line's events happened after the previous tick and before this one
            admitted = Counter()
            live = Counter(prev.outstanding_s) if prev is not None else None   # O_v as the events change it

            def drop(key):
                vm_sec = open_.pop(key, None)
                if vm_sec is not None and live is not None:
                    live[vm_sec[0]] -= vm_sec[1]
            for e in line.ledger:
                rid = e["req_id"]
                if e["op"] in ("commit", "uncommit"):
                    sign = 1 if e["op"] == "commit" else -1
                    for sid, (vm, sec) in e["stages"].items():
                        admitted[vm] += sign * sec
                        if sign < 0:
                            drop((rid, sid))
                            continue
                        open_[(rid, sid)] = (vm, sec)
                        if continuous and live is not None:
                            live[vm] += sec
                            c = prev.capacity_s.get(vm)
                            if c is not None and live[vm] > c + 1e-6:
                                fail.append(f"G-c {dom} epoch {prev.epoch} {vm} live O_v {live[vm]:.6g} > C_v {c:.6g}")
                        dv = vms_of.get(rid, {}).get(sid)
                        if dv is not None and dv != vm:
                            fail.append(f"G-c {dom} {rid}/{sid} committed at {vm}, its decision says {dv}")
                        st = stages.get((rid, sid))
                        want = (prev.service_s.get(vm, {}).get(stage_key(st, tpd)) if prev is not None and st
                                else None)
                        if want is not None and abs(want - sec) > 1e-9:
                            fail.append(f"G-c {dom} {rid}/{sid} committed {sec:.6g} s != recipe {want:.6g} s at {vm}")
                elif e["op"] in ("complete", "revoke"):
                    drop((rid, e["stage_id"]))
                    if e["op"] == "complete" and (dom, rid, e["stage_id"]) not in done:
                        no_row[rid].append(f"G-c {dom} {rid}/{e['stage_id']} completed with no stage row")
                elif e["op"] == "release":
                    for key in [x for x in open_ if x[0] == rid]:
                        drop(key)
            if prev is not None and not continuous:  # the work committed in epoch prev.epoch on top of O_v at its tick
                for v, c in prev.capacity_s.items():
                    x = prev.outstanding_s.get(v, 0.0) + admitted[v]
                    if x > c + 1e-6 and led0:
                        over += 1
                    elif x > c + 1e-6:
                        fail.append(f"G-c {dom} epoch {prev.epoch} {v} O_v plus admitted {x:.6g} > C_v {c:.6g}")
            for v, logged in line.outstanding_s.items():
                checks += 1
                got = sum(sec for vm, sec in open_.values() if vm == v)
                if abs(got - logged) > 1e-6:
                    fail.append(f"G-c {dom} epoch {line.epoch} {v} O_v {logged:.6g} != recomputed {got:.6g}")
            prev = line
        end = prev.t_tick if prev is not None else None
        busy = {e["req_id"] for e in prev.ledger} if prev is not None else set()  # progressed in the last epoch
        for rid, msgs in no_row.items():
            if end is not None and any(k[0] == rid for k in open_) and (due.get(rid, -1.0) > end or rid in busy):
                in_flight += 1
            else:
                fail.extend(msgs)
    return {"checks": checks, "failures": fail, "over_commit": over, "in_flight_at_end": in_flight}


def fault_window(run_dir, topology, epoch_t0: float, epoch_s: float):
    """The run's partition from ``faults.json`` (the runner's injector record): the cut domain pairs and the epochs
    [cut epoch, heal epoch + 1] with their wall-clock span; None if the run recorded no cut."""
    import math

    p = Path(run_dir) / "faults.json"
    if not p.exists():
        return None
    ev = json.loads(p.read_text()).get("events") or []
    cuts = [e for e in ev if e.get("peer_vms")]
    if not cuts:
        return None
    dom = {e.vm: d for d, e in topology.edges.items()} | {v: d for d, c in topology.clouds.items() for v in c.vms}
    heals = [e["t"] for e in ev if e.get("heal")]
    t_cut, t_heal = min(e["t"] for e in cuts), max(heals, default=math.inf)
    k = (math.floor((t_cut - epoch_t0) / epoch_s), math.floor((t_heal - epoch_t0) / epoch_s) + 1
         if heals else 10 ** 9)
    return {"pairs": {frozenset({dom[e["vm"]], dom[v]}) for e in cuts for v in e["peer_vms"]}, "epochs": k,
            "t": (epoch_t0 + k[0] * epoch_s, epoch_t0 + (k[1] + 1) * epoch_s)}


def in_window(window, domain: str, epoch: int | None = None, t: float | None = None) -> bool:
    """Is ``domain`` on a cut pair of ``window`` at ``epoch`` (or wall time ``t``)?"""
    if window is None or not any(domain in p for p in window["pairs"]):
        return False
    return (window["epochs"][0] <= epoch <= window["epochs"][1] if epoch is not None
            else window["t"][0] <= t < window["t"][1])


def g_traffic(run_dir, window=None) -> dict:
    """The traffic log (``src.measurement.traffic``) against the epoch log, on the DomainBroker arms: every tick line
    of domain d at epoch k has one Export row per peer sent by d tagged k (a failed push has no row, and fails
    this), and every CBBA line's logged consensus ``messages`` equals the round messages (keys ``p<i>/r<j>``) of
    its clearing on the wire (epoch k - 1's bids, cleared at tick k). Only epochs every domain ticked are checked,
    the first and last of them excluded: brokers start and stop one after another, so the run's first common tick
    can push to a peer not yet up (start-up) and its last common tick, or any tick after it, can find a peer gone
    (teardown). With a manifest, only the offered window is checked too, epochs starting from the generators' t0 to
    their end (t0 + warmup + measurement): an Export serves its epoch's arrivals, none arrive outside it, and the
    runner launches and stops containers then (a 16-broker compose takes seconds, several epochs). Central arms push no Exports: n/a. ``window`` (``fault_window``): inside it a
    push across a cut pair may fail; every other push of the window still needs its row. A push to a receiver whose
    tick came over Delta/4 after the epoch's first (the push timeout, ``DomainBroker._push_export``) may time out
    unlogged: a stall, warned as in G-d, failed when a receiver stalls on over STALL_SHARE of the checked epochs. A
    push sent whole whose reply came past the timeout (a request row, no reply row) is a stall of its sender, warned
    and capped the same way, as is a push with no row from a sender whose loop stalled: most of its peers' Exports
    to it that epoch unreplied within the timeout, or it is EXA's clearer and that epoch's clearing, in its process,
    took over the timeout (a push timing out before it went out whole leaves no row)."""
    import re

    from src.broker.b1_v2 import MODES

    run_dir = Path(run_dir)
    paths = sorted(run_dir.glob("traffic-*.csv"))
    recs = [r for r in read_run(run_dir) if r.domain != "exa"]
    if not paths or any(r.control.get("arm") in MODES for r in recs):
        return "n/a (no traffic log, or a centralised arm)"
    exports, rounds, to, replied = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
    clearer = None  # EXA: the broker that clears, in whose process the clearing runs
    for p in paths:
        with p.open(newline="") as f:
            for x in csv.DictReader(f):
                if x["kind"] == "/v2/bids" and x["dir"] == "req":
                    clearer = x["receiver"]
                if x["kind"] == "/v2/export" and x["dir"] == "resp" and x["tag"] != "":
                    replied[(x["receiver"], int(x["tag"]))][x["sender"]] += 1
                if x["dir"] != "req" or x["tag"] == "":
                    continue
                if x["kind"] == "/v2/export":
                    exports[(x["sender"], int(x["tag"]))] += 1
                    to[(x["sender"], int(x["tag"]))][x["receiver"]] += 1
                elif x["kind"] == "/cbba/round" and re.fullmatch(r"p\d+/r\d+", x["key"]):
                    rounds[int(x["tag"])] += 1
    took = {r.epoch: r.t_clear - r.t_tick for r in read_run(run_dir)  # a start-up clearing before the clearer's first
            if r.domain == "exa" and r.t_clear is not None and r.t_tick is not None  # tick has no t_tick to time from;
            and not r.sub}  # EXA-I: the tick clearing (sub 0) only; sub clearings are timed in ``exa_clearings``
    ticked = defaultdict(set)
    for r in recs:
        ticked[r.domain].add(r.epoch)
    common = set.intersection(*ticked.values()) if ticked else set()
    common.discard(max(common, default=None))
    common.discard(min(common, default=None))  # start-up: a peer may begin ticking after the others' pushes
    man = read_manifest(run_dir)
    if all(man.get(x) is not None for x in ("generator_t0", "warmup_s", "measurement_s", "epoch_t0", "epoch_s")):
        g0, g1 = man["generator_t0"], man["generator_t0"] + man["warmup_s"] + man["measurement_s"]
        common = {k for k in common if g0 - 1e-6 <= man["epoch_t0"] + k * man["epoch_s"] <= g1 + 1e-6}
    peers = len(ticked) - 1
    first = defaultdict(lambda: float("inf"))
    for r in recs:
        first[r.epoch] = min(first[r.epoch], r.t_tick)
    late = {(r.domain, r.epoch): r.t_tick - first[r.epoch] for r in recs}
    checks, fail, warn, stalled = 0, [], [], Counter()
    for r in (r for r in recs if r.epoch in common):
        checks += 1
        if in_window(window, r.domain, r.epoch):
            cut = {d for p in window["pairs"] if r.domain in p for d in p} - {r.domain}
            for d in sorted(set(ticked) - {r.domain} - cut):
                if to[(r.domain, r.epoch)][d] != 1:
                    fail.append(f"{r.domain} epoch {r.epoch}: {to[(r.domain, r.epoch)][d]} Export rows to {d} "
                                f"(cut pairs exempt)")
        elif exports[(r.domain, r.epoch)] != peers or replied[(r.domain, r.epoch)] != to[(r.domain, r.epoch)]:
            missing = [d for d in sorted(set(ticked) - {r.domain}) if to[(r.domain, r.epoch)][d] == 0]
            unreplied = [d for d in sorted(to[(r.domain, r.epoch)])
                         if replied[(r.domain, r.epoch)][d] < to[(r.domain, r.epoch)][d]]
            timeout = r.epoch_s / 4
            # the sender's own loop stalled: most of its peers pushed to it this epoch and got no reply in time
            deaf = sum(replied[(p, r.epoch)][r.domain] < to[(p, r.epoch)][r.domain] for p in set(ticked) - {r.domain})
            # or, for the clearer, its own line: t_clear - t_tick spans its waits for the bids and for the peers'
            # Exports, so a clearing that took past the timeout means Exports reached it late (not computing time)
            busy = took.get(r.epoch, 0) if r.domain == clearer else 0
            if exports[(r.domain, r.epoch)] + len(missing) == peers and all(
                    late.get((d, r.epoch), 0) > timeout or 2 * deaf > peers or busy > timeout for d in missing):
                for d in missing:
                    if late.get((d, r.epoch), 0) > timeout:
                        stalled[(d, r.epoch)] = late[(d, r.epoch)]
                        warn.append(f"{r.domain} epoch {r.epoch}: no Export row to {d}, which ticked "
                                    f"{late[(d, r.epoch)]:.3f} s late (push timeout {timeout:g} s)")
                    elif busy > timeout:
                        stalled[(r.domain, r.epoch)] = timeout
                        warn.append(f"{r.domain} epoch {r.epoch}: no Export row to {d}, its clearing took "
                                    f"{busy:.3f} s (push timeout {timeout:g} s)")
                    else:
                        stalled[(r.domain, r.epoch)] = timeout
                        warn.append(f"{r.domain} epoch {r.epoch}: no Export row to {d}, its own loop stalled ({deaf} "
                                    f"of {peers} peers' Exports to it unreplied within the push timeout {timeout:g} s)")
                for d in unreplied:  # sent whole, the reply past the timeout: a stalled loop at one end, the end
                    # that left more of its pushes unanswered this epoch (the receiver its inbound, the sender its
                    # own); a tie stays the sender's
                    left = sum(replied[(p, r.epoch)][d] < to[(p, r.epoch)][d] for p in set(ticked) - {d})
                    own = d if left > len(unreplied) else r.domain
                    stalled[(own, r.epoch)] = timeout
                    warn.append(f"{r.domain} epoch {r.epoch}: Export to {d} sent, no reply within the push "
                                f"timeout {timeout:g} s" + (f"; {d} left {left} of its {peers} peers unanswered, "
                                                            f"its stall" if own == d else ""))
            else:
                fail.append(f"{r.domain} epoch {r.epoch}: {exports[(r.domain, r.epoch)]} Export rows, {peers} peers")
        if r.control.get("arm") == "cbba" and "messages" in r.control:
            checks += 1
            if rounds[r.epoch - 1] != r.control["messages"]:
                fail.append(f"{r.domain} epoch {r.epoch}: CBBA logged {r.control['messages']} messages, "
                            f"{rounds[r.epoch - 1]} on the wire")
    per_receiver = Counter(d for d, _ in stalled)
    if any(n > STALL_SHARE * len(common) for n in per_receiver.values()):
        fail, warn = fail + warn, []
    return {"checks": checks, "failures": fail, "warnings": warn}


def recipe_fit(topology, capacity_s, table, recipes, delta: float) -> list[str]:
    """Every recipe at most C_v = P*_v Delta and every model stage at most Delta on each VM of its block."""
    fail = []
    for block, recs in sorted(recipes.items()):
        d = block[0]
        vms = (topology.edges[d].vm,) if d in topology.edges else tuple(topology.clouds[d].vms)
        for rec in recs:
            for v in vms:
                a = recipe_seconds(rec, table[v])
                if a > capacity_s[v] + 1e-9:
                    fail.append(f"R-1 fit {d}/{block[1]} recipe {a:.4g} s exceeds C_v {capacity_s[v]:.4g} s at {v}")
                for k in rec:
                    if table[v][k] > delta + 1e-9:
                        fail.append(f"R-1 fit {d}/{block[1]} stage {k[0]}:{k[1]} {table[v][k]:.4g} s > "
                                    f"Delta {delta:g} at {v}")
    return sorted(set(fail))


def report(run_dir, tpd: float | None = None, k0: int | None = None, topology=None, window=None) -> dict:
    """The run's R-1 gates (G-a, G-d need ``inference-metrics.json``; n/a without it) and ``recipe_fit`` on its
    first tick line per domain."""
    from src.market.routes import load_topology

    run_dir = Path(run_dir)
    tpd = tpd if tpd is not None else read_manifest(run_dir).get("tokens_per_demand")
    if tpd is None:
        raise ValueError(f"{run_dir}: no tokens_per_demand in the run manifest and none given")
    recs = [r for r in read_run(run_dir) if r.domain != "exa"]
    cap = {v: c for r in recs for v, c in r.capacity_s.items()}
    mpath = run_dir / "inference-metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() else None
    out = {"G-b": g_b(run_dir, tpd), "G-c": g_c(run_dir, tpd), "traffic": g_traffic(run_dir, window)}
    if metrics:
        out["G-a"] = g_a(metrics, capacity_s=cap if set(metrics) <= set(cap) else None, k0=k0)
        out["G-d"] = g_d(metrics, k0=k0)
    else:
        out["G-a"] = out["G-d"] = "n/a (no inference-metrics.json)"
    topology = topology or load_topology(Path(__file__).resolve().parents[2] / "deploy" / "topology.yaml")
    first = {}
    for r in recs:
        first.setdefault(r.domain, r)
    fit = [f for r in first.values() if r.recipes
           for f in recipe_fit(topology, r.capacity_s, r.service_s, r.recipes, r.epoch_s)]
    out["recipe_fit"] = {"failures": fit}
    rows = _stage_rows(run_dir)  # measurement beside the gate: admission wait against service time per tier
    by = defaultdict(lambda: [0.0, 0.0, 0])
    for x in rows:
        if x.get("backend") in SERVED:
            b = by[x["domain"]]
            b[0] += float(x["queue_ms"])
            b[1] += float(x["service_ms"])
            b[2] += 1
    out["wait_vs_service_ms"] = {d: {"queue_ms_mean": q / n, "service_ms_mean": s / n, "rows": n}
                                 for d, (q, s, n) in sorted(by.items())}
    out["failures"] = sum(len(v["failures"]) for v in out.values() if isinstance(v, dict) and "failures" in v)
    return out


# ---------------------------------------------------------------- R-5 and V-3

R5_FLOOR = 0.10
MISREPORT_FACTORS = (0.0, 0.25, 0.5, 0.9, 1.1, 1.5, 2.0, 4.0)
GAIN_TOL = 1e-6


def misreport_gain(bids, counts, pay=None, factors=MISREPORT_FACTORS) -> float:
    """Largest utility gain (true values) any agent gets by scaling its reported values, all requests at once or
    one at a time. ``pay(bids, counts, alloc) -> {agent: payment}``; default VCG (Clarke pivot, as EXA)."""
    true = {b.req_id: b.value for b in bids}
    best = 0.0
    for agent in dict.fromkeys(b.agent_id for b in bids):
        own = [i for i, b in enumerate(bids) if b.agent_id == agent]
        w_minus = exact.solve_welfare([b for b in bids if b.agent_id != agent], counts).welfare if pay is None else 0

        def utility(reported):
            alloc = exact.solve_welfare(reported, counts)
            won = [b for b in reported if b.agent_id == agent and alloc.routes[b.req_id] is not None]
            if pay is None:
                payment = w_minus - (alloc.welfare - sum(b.value for b in won))
            else:
                payment = pay(reported, counts, alloc).get(agent, 0.0)
            return sum(true[b.req_id] for b in won) - payment

        u0 = utility(bids)
        groups = [own] + ([[i] for i in own] if len(own) > 1 else [])
        for idx in groups:
            for f in factors:
                rep = [exact.Bid(b.req_id, b.agent_id, b.value * f, b.routes) if i in idx else b
                       for i, b in enumerate(bids)]
                best = max(best, utility(rep) - u0)
    return best


def _over_bid(arrivals, counts) -> bool:
    demand = Counter(b for a in arrivals for b in {b for m in a.menu for b in m.blocks})
    return any(n > counts.get(b, 0) for b, n in demand.items())


def r5(run_dir, seed: int = 0, n_epochs: int = 20) -> dict:
    """R-5 and V-3 per EXA clearing (EXA-I: several per tag, each on its own arrivals and counts; ``exa_epochs``
    counts clearings) and per DEP snapshot."""
    from scripts.replay import replay

    eps = replay.load_epochs(run_dir)
    exa = [(ep.epoch, c.sub, arr, counts) for ep in eps for c, arr, counts in replay.clearing_instances(ep)]
    over = sum(_over_bid(arr, counts) for *_, arr, counts in exa)
    dep = [(ep.epoch, None, *replay.bids_and_counts(ep)) for ep in eps
           if ep.exa is None and not replay.is_sl2(ep) and not replay.is_central(ep)]
    rng, v3 = random.Random(seed), {}
    for name, group in (("exa", exa), ("dep_snapshots", dep)):
        gains, fail = [], []
        for k, sub, arrivals, counts in sorted(rng.sample(group, min(n_epochs, len(group))),
                                               key=lambda x: (x[0], x[1] or 0)):
            g = misreport_gain(replay._bids(arrivals), counts)
            gains.append(g)
            if g > GAIN_TOL:
                fail.append(f"V-3 {name} epoch {k}" + (f" sub {sub}" if sub else "") + f" misreport gain {g:.6g} > 0")
        v3[name] = {"epochs": len(gains), "max_gain": max(gains, default=0.0), "failures": fail}
    return {**r5_cell([{"exa_epochs": len(exa), "over_bid_epochs": over}]), "v3": v3,
            "failures": v3["exa"]["failures"] + v3["dep_snapshots"]["failures"]}


def r5_cell(runs) -> dict:
    """Pool a cell's runs: valid iff at least 10% of its EXA clearings (epochs without I) have an over-bid block."""
    n = sum(r["exa_epochs"] for r in runs)
    o = sum(r["over_bid_epochs"] for r in runs)
    share = o / n if n else 0.0
    return {"exa_epochs": n, "over_bid_epochs": o, "share": share, "valid": bool(n) and share >= R5_FLOOR - 1e-12}


# ---------------------------------------------------------------- EXA-I clearings

SKEW_WARN, SKEW_FAIL = 0.005, 0.02  # epoch_skew decisions as a share of the offered requests
EXA_TAG_EXAMPLES = 5


def exa_clearings(run_dir, *, k0: int, t_measure: float) -> dict:
    """An EXA run's clearings. Lines per tag: every measured tag has 1 + len(exa_subs(Delta, I)) exa lines, I from the
    manifest's ``exa_interval_s`` (absent or null = Delta: one line per tag), so a run whose interval never reached
    the clearer fails. Sub timing (measured tags, as the line count): a sub clearing taking over exa_wait_s(I) + EXA_SUB_MARGIN_S from its own t_tick is
    warned; one clearing at or after start(tag + 1), where its Reserves could only meet epoch_skew, fails. epoch_skew:
    the offered requests (measurement window) decided epoch_skew, warned above 0.5% and failed above 2%. Measured
    tags: k0 to the last epoch ending by the generators' end (generator_t0 + warmup_s + measurement_s in the
    manifest; without them, every tag logged but the last, cut by the teardown)."""
    from src.broker.admission import EXA_SUB_MARGIN_S, exa_subs, exa_wait_s

    run_dir = Path(run_dir)
    man = read_manifest(run_dir)
    t0, delta, interval = man["epoch_t0"], man["epoch_s"], man.get("exa_interval_s")
    want = 1 + len(exa_subs(delta, interval))
    lines = [r for r in read_run(run_dir) if r.domain == "exa"]
    per_tag = Counter(r.epoch for r in lines)
    if all(man.get(x) is not None for x in ("generator_t0", "warmup_s", "measurement_s")):
        k1 = math.floor((man["generator_t0"] + man["warmup_s"] + man["measurement_s"] - t0) / delta + 1e-9) - 1
    else:
        k1 = max(per_tag, default=k0) - 1
    tags = range(k0, k1 + 1)
    fail, warn = [], []
    bad = [(k, per_tag[k]) for k in tags if per_tag[k] != want]
    if bad:
        fail.append(f"EXA-I {len(bad)} of {len(tags)} measured tags without {want} exa lines (I "
                    f"{interval if interval is not None else delta:g} s, Delta {delta:g} s), e.g. "
                    + ", ".join(f"tag {k}: {n}" for k, n in bad[:EXA_TAG_EXAMPLES]))
    cap = exa_wait_s(interval or delta) + EXA_SUB_MARGIN_S
    subs = [r for r in lines if r.sub and r.t_clear is not None and r.epoch in tags]  # measured tags only, as the line count
    def past(r):  # seconds past start(tag + 1)
        return r.t_clear - t0 - (r.epoch + 1) * delta

    late = [r for r in subs if past(r) >= 0]
    slow = [r for r in subs if past(r) < 0 and r.t_tick is not None and r.t_clear - r.t_tick > cap]
    if late:
        fail.append(f"EXA-I {len(late)} sub clearings at or after the end of their epoch, e.g. "
                    + ", ".join(f"tag {r.epoch} sub {r.sub} at start(tag + 1) + {past(r):.3f} s"
                                for r in late[:EXA_TAG_EXAMPLES]))
    if slow:
        worst = max(slow, key=lambda r: r.t_clear - r.t_tick)
        warn.append(f"EXA-I {len(slow)} sub clearings took over {cap:g} s from their t_tick (worst tag {worst.epoch} "
                    f"sub {worst.sub}: {worst.t_clear - worst.t_tick:.3f} s)")
    reqs = [r for p in sorted(run_dir.glob("gen-*.jsonl")) for r in map(json.loads, p.read_text().splitlines())
            if r.get("kind") == "request" and r["t_offered"] >= t_measure]
    skew = sum(r.get("reject_reason") == "epoch_skew" for r in reqs)
    share = skew / len(reqs) if reqs else 0.0
    msg = f"EXA epoch_skew {skew} of {len(reqs)} offered ({share:.2%})"
    if share > SKEW_FAIL + 1e-12:
        fail.append(f"{msg} > {SKEW_FAIL:.0%}")
    elif share > SKEW_WARN + 1e-12:
        warn.append(f"{msg} > {SKEW_WARN:.1%}")
    return {"exa_interval_s": interval, "lines_per_tag": want, "tags": len(tags), "sub_clearings": len(subs),
            "epoch_skew": skew, "offered": len(reqs), "epoch_skew_share": share, "failures": fail, "warnings": warn}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R-1 gates G-a..G-d and recipe fit for one run directory")
    ap.add_argument("run_dir")
    ap.add_argument("--tokens-per-demand", type=float, default=None)
    ap.add_argument("--k0", type=int, default=None, help="first measured epoch (warm-up excluded from G-a, G-d)")
    a = ap.parse_args(argv)
    rep = report(a.run_dir, a.tokens_per_demand, a.k0)
    print(json.dumps(rep, indent=1, default=str))
    return 1 if rep["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
