"""R-1 acceptance (planning/16 section 2 items 4-5; 11b row 9).

Capacity is thread-seconds: C_v = P*_v x Delta per VM, the ledger O_v carries committed, unserved model-stage work
(upstream stages included), and the inference server runs at most P*_v calls. Three tests replace 11b row 9's pair:

- ``test_committed_work_within_epoch_thread_seconds``: a fuzz over the workload's model-stage mix, arrival orders,
  completions, revocations, appends and releases across epochs; at every tick O_v <= C_v, after every admission
  O_v(tick) plus the epoch's committed work <= C_v on every VM, and gate G-c closes the ledger from the logs.
- ``test_server_concurrency_never_exceeds_p_star``: a pool of P* threads, calls of the workload's stage mix beyond
  it queue, the counter read back through ``/metrics`` passes G-a.
- ``test_every_admissible_recipe_fits_one_epoch``: every recipe at most P*_v Delta, every model stage at most Delta.

The gate checks G-a..G-d (scripts/replay/gates.py) are tested on synthetic inputs below.
"""

from __future__ import annotations

import asyncio
import csv
import dataclasses
import json
import random
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from scripts.replay import gates
from src.broker import admission as adm
from src.broker.domain_broker import STAGE_COLUMNS
from src.inference import server as srv
from src.market import export, routes
from src.measurement.epoch_log import Arrival, EpochLog, EpochRecord, read_run
from tests.test_dynamic_dag import route_of_decision, w5
from tests.test_export import TPD, _table
from tests.test_route_admission import RTT, TOPO, Clock, offered

ROOT = Path(__file__).resolve().parents[1]
CAP = {"vm1": 1.5, "vm2": 1.5, "vm3": 0.4, "vm4": 0.4}  # every domain binds (as test_dynamic_dag.dynamic_run)


def _epoch_commits(host) -> Counter:
    """Thread-seconds committed at each of the host's VMs since its last tick (its ledger events, not yet logged)."""
    out = Counter()
    for e in host._ledger:
        sign = {"commit": 1, "uncommit": -1}.get(e["op"])
        if sign:
            for vm, s in e["stages"].values():
                out[vm] += sign * s
    return out


def _write_stage_rows(run_dir, rows) -> None:
    for d, xs in rows.items():
        with (Path(run_dir) / f"stages-{d}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=STAGE_COLUMNS)
            w.writeheader()
            w.writerows(xs)


def fuzz_run(run_dir, seed: int, *, epochs: int = 10, per_epoch: int = 10, p_complete: float = 0.15) -> dict:
    """A DEP run in process under W5 (f = 1) with random arrival order, stage completions and pipeline releases;
    every in-process check of the R-1 invariant is asserted on the way. Returns event counts."""
    rng, clock, table = random.Random(seed), Clock(), _table()
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    hosts = {d: adm.DomainHost(d, TOPO, CAP, table, rec, tokens_per_demand=TPD, now=clock, run_id="t")
             for d in ("E1", "E2", "C")}
    for h in hosts.values():
        h.tick(-1)
    reqs = w5(adm.epoch_view(hosts, TOPO, table, RTT, TPD), seed=seed, n=2 * epochs * per_epoch)
    rng.shuffle(reqs)
    logs = {d: EpochLog(run_dir, d) for d in hosts}
    rows: dict[str, list] = defaultdict(list)
    pending, live, stats = [], [], Counter()
    for k in range(epochs + 1):
        clock.t = 1000.0 + 2.0 * k
        due = [f for f in pending if f.epoch == k]
        recs = {d: h.tick(k, fragments=due) for d, h in hosts.items()}
        for h in hosts.values():  # at every tick: committed work within one epoch of service
            for v in h.vms:
                assert h.work.outstanding(v) <= h.capacity[v] + 1e-9, (k, v)
        if k == epochs:
            for d, log in logs.items():
                log.write(recs[d])
            break
        view = adm.epoch_view(hosts, TOPO, table, RTT, TPD)
        lines = {d: ([], []) for d in hosts}
        batch = due + [reqs.pop() for _ in range(per_epoch) if reqs]
        rng.shuffle(batch)
        for item in batch:
            clock.t += 0.05
            req = item.request if isinstance(item, adm.Fragment) else item
            a, d = hosts[req.origin].admit(item, view, hosts)
            lines[req.origin][0].append(a)
            lines[req.origin][1].append(d)
            for h in hosts.values():  # after every hold: O_v at the tick plus the epoch's commits within C_v
                got = _epoch_commits(h)
                for v in h.vms:
                    assert recs[h.domain].outstanding_s[v] + got[v] <= h.capacity[v] + 1e-9, (k, req.req_id, v)
            if d.route_id is not None:
                stats["admitted"] += 1
                live.append(req.req_id)
                ev = getattr(req, "event", None)
                if ev is not None and ev.kind == "revoke":
                    stats["revoke"] += adm.revoke_stage(hosts, req.req_id, ev.stage_id)
                elif ev is not None and not isinstance(item, adm.Fragment):
                    pending.append(adm.append_fragment(ev, route_of_decision(req, d), k, TOPO))
                    stats["append"] += 1
            for h in hosts.values():  # stages complete in any order; each completion writes its stage row
                for rid, st in list(h.work._open.items()):
                    for sid, (vm, s) in list(st.items()):
                        if rng.random() < p_complete:
                            h.complete_stage(rid, sid)
                            stats["complete"] += 1
                            rows[h.domain].append({"pipeline": rid, "stage": sid, "domain": h.domain, "vm": vm,
                                                   "backend": "endpoint", "model_sha256": "", "service_ms": 1000 * s,
                                                   "queue_ms": 0.0, "epoch": k, "success": True})
            if live and rng.random() < 0.2:  # a pipeline ends (completion or failure): released everywhere
                rid = live.pop(rng.randrange(len(live)))
                for h in hosts.values():
                    h.release(rid)
                stats["release"] += 1
        for d, log in logs.items():
            log.write(dataclasses.replace(recs[d], arrivals=lines[d][0], decisions=lines[d][1]))
    _write_stage_rows(run_dir, rows)
    return stats


@pytest.mark.parametrize("seed,per_epoch,p_complete", [(s, 10, 0.15) for s in range(4)] +
                         [(s, 24, 0.6) for s in range(4, 8)])  # the second set completes most work within the epoch
def test_committed_work_within_epoch_thread_seconds(tmp_path, seed, per_epoch, p_complete):
    stats = fuzz_run(tmp_path, seed, per_epoch=per_epoch, p_complete=p_complete)
    assert min(stats[x] for x in ("admitted", "revoke", "append", "complete", "release")) > 0, stats
    got = gates.g_c(tmp_path, TPD)
    assert got["failures"] == [] and got["checks"] >= 3 * 10, got


def test_g_c_flags_a_ledger_that_does_not_close(tmp_path):
    fuzz_run(tmp_path, 0)
    path = tmp_path / "epochs-C.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    lines[4]["outstanding_s"]["vm3"] += 0.05  # the logged O_v drifts from the event and stage-log recomputation
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    (stages := tmp_path / "stages-E1.csv").write_text(stages.read_text().splitlines()[0] + "\n")  # no E1 rows
    f = gates.g_c(tmp_path, TPD)["failures"]
    assert any(x.startswith("G-c C epoch 4 vm3 O_v") for x in f)
    assert any(x.startswith("G-c E1 ") and "no stage row" in x for x in f)


def test_g_c_flags_committed_work_above_capacity(tmp_path):
    from src.pipeline.dag import Stage

    st = Stage("s1", "predict", 1.0, 0.0, metadata={"domain": "C"})
    arr = Arrival("r1", "r1", "cqi_chain", "E1", 1.0, 1e6, False, [], stages=(st,))
    key = export.stage_key(st, TPD)
    base = dict(run_id="t", domain="C", capacity_s={"vm3": 1.0}, service_s={"vm3": {key: 0.8}})
    EpochLog(tmp_path, "C").write(EpochRecord(epoch=0, t_tick=0.0, outstanding_s={"vm3": 0.5}, **base))
    EpochLog(tmp_path, "C").write(EpochRecord(
        epoch=1, t_tick=2.0, outstanding_s={"vm3": 1.3}, arrivals=[arr], **base,
        ledger=[{"op": "commit", "req_id": "r1", "t": 1.0, "stages": {"s1": ["vm3", 0.8]}}]))
    f = gates.g_c(tmp_path, TPD)["failures"]
    # epoch 0 logged O_v 0.5 that no event explains, and 0.5 + 0.8 > 1.0
    assert any("epoch 0 vm3 O_v plus admitted" in x for x in f), f


@pytest.mark.parametrize("deadline_ms,orig_ms,quiet_tail,fails", [
    (3000.0, None, False, False),  # within its deadline at the host's last tick: cut by the teardown
    (1000.0, None, True, True),    # past its deadline and no event at the host for an epoch: stranded
    (1000.0, None, False, False),  # past its deadline but its stages completing in the last epoch: late, cut
    (500.0, 3000.0, True, False),  # a batched arm logs the deadline left at clearing; the offered one counts
])
def test_g_c_segment_open_at_teardown(tmp_path, deadline_ms, orig_ms, quiet_tail, fails):
    """A segment writes its stage rows when it ends: one still running at the host's last tick was cut by the
    teardown (E-S r002152, admitted 3.5 s before the end) while within its offered deadline, or while still
    progressing (E-S EXA K1M2 Delta 2 seed-101: r002149, 0.74 s past its 2.15 s deadline after a 1.1 s batching wait,
    four stages completed in the last epoch, its last one queued on vm2 with 3 calls in flight at teardown). A
    segment past its deadline with no event in the host's last epoch is stranded (the pre-dc8c337 dead-worker class)
    and still fails. EXA logs deadline_ms as the deadline left at its clearing (deadline_orig_ms the offered one)."""
    from src.pipeline.dag import Stage

    st = [Stage(s, "predict", 1.0, 0.0, metadata={"domain": "C"}) for s in ("s1", "s2")]
    arr = Arrival("r1", "r1", "cqi_chain", "E1", 1.0, deadline_ms, False, [], deadline_orig_ms=orig_ms,
                  t_arrival=0.5, stages=tuple(st))
    key = export.stage_key(st[0], TPD)
    base = dict(run_id="t", domain="C", capacity_s={"vm3": 10.0}, service_s={"vm3": {key: 0.5}})
    log = EpochLog(tmp_path, "C")
    log.write(EpochRecord(epoch=0, t_tick=0.0, outstanding_s={"vm3": 0.0}, **base))
    log.write(EpochRecord(epoch=1, t_tick=1.0, outstanding_s={"vm3": 1.0}, arrivals=[arr], **base, ledger=[
        {"op": "commit", "req_id": "r1", "t": 0.6, "stages": {"s1": ["vm3", 0.5], "s2": ["vm3", 0.5]}}]))
    log.write(EpochRecord(epoch=2, t_tick=2.0, outstanding_s={"vm3": 0.5}, **base, ledger=[
        {"op": "complete", "req_id": "r1", "stage_id": "s1", "t": 1.5}]))
    if quiet_tail:
        log.write(EpochRecord(epoch=3, t_tick=3.0, outstanding_s={"vm3": 0.5}, **base))
    f = [x for x in gates.g_c(tmp_path, TPD)["failures"] if "no stage row" in x]
    assert bool(f) == fails, f


# ------------------------------------------------------------------ the server


class _MixModel:
    """Service time grows with n_tokens, as the endpoint's passes do."""

    sha256, max_length, vocab_size = "f" * 64, 512, 100

    def __init__(self):
        self.live = self.peak = 0
        self._lock = threading.Lock()

    def decide(self, n_tokens, seed):
        with self._lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
        time.sleep(0.002 + n_tokens * 2e-5)
        with self._lock:
            self.live -= 1
        return {"label": 0, "probs": [1.0], "n_tokens": n_tokens, "model_sha256": self.sha256, "service_ms": 1.0}


def test_server_concurrency_never_exceeds_p_star():
    from httpx import ASGITransport, AsyncClient

    keys = sorted({export.stage_key(s, TPD) for f in routes.TEMPLATES.values() for s in f().stages.values()
                   if routes.stage_class(s) == "model"})
    model, p_star = _MixModel(), 3
    server = srv.InferenceServer({"m": model}, p=p_star, epoch_s=0.05, epoch_t0=0.0)

    async def main():
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://t") as c:
            calls = [c.post("/v1/decide", json={"model": "m", "n_tokens": n, "seed": i})
                     for i, (_, n) in enumerate(random.Random(1).choices(keys, k=60))]
            assert all(r.status_code == 200 for r in await asyncio.gather(*calls))
            return (await c.get("/metrics")).json()

    m = asyncio.run(main())
    assert model.peak == m["max_concurrency"] == p_star and m["calls"] == 60  # calls beyond P* queued
    assert all("idle_queued_s" in e for e in m["epochs"])
    got = gates.g_a({"vm1": m}, capacity_s={"vm1": p_star * 0.05})
    assert got["failures"] == [] and got["epochs"] == len(m["epochs"]) > 1


def test_server_books_idle_threads_while_calls_wait():
    s = srv.InferenceServer({}, p=3, epoch_s=2.0, epoch_t0=0.0)
    s._running(+1, 9.0)  # one of three threads busy
    s._queued(+1, 9.5)  # a call waits while two threads idle (a dispatch gap)
    s._queued(-1, 10.5)
    s._running(-1, 11.0)
    by_k = {e["k"]: e["idle_queued_s"] for e in s.metrics()["epochs"]}
    assert by_k[4] == pytest.approx(0.5) and by_k[5] == pytest.approx(0.5)  # one waiting call can use one thread


def test_idle_while_queued_counts_only_threads_a_waiting_call_could_take():
    """G-d (5GTN knee, KNEE_DEP_rate5_seed-1 vm2 epoch 106): one call waited ~21 ms for a thread on an idle P* = 7
    pool. Only one thread could have taken it, so it wasted ~21 ms thread-time, not 7 x 21 ms (0.15 s, over G-d's
    0.14 s). Idle while queued is min(idle threads, waiting calls) integrated, as G-e's dispatch lag already is."""
    s = srv.InferenceServer({}, p=7, epoch_s=2.0, epoch_t0=0.0)
    s._queued(+1, 1.000)
    s._change(1.021, running=+1, queued=-1)  # the lone call starts 21 ms later
    s._running(-1, 1.5)
    s._running(+1, 3.0)  # six of seven threads busy, two calls wait 0.1 s: one thread idle, one call could run
    for _ in range(5):
        s._running(+1, 3.0)
    s._queued(+2, 3.0)
    s._change(3.1, running=+1, queued=-1)
    by_k = {e["k"]: e["idle_queued_s"] for e in s.metrics()["epochs"]}
    assert by_k[0] == pytest.approx(0.021) and by_k[1] == pytest.approx(0.1)
    assert gates.g_d({"vm2": s.metrics()})["failures"] == []


def test_g_a_and_g_d_on_server_metrics():
    ep = lambda k, busy, idle: {"k": k, "capacity_thread_s": 4.0, "busy_s": busy, "idle_queued_s": idle}  # noqa: E731
    ok = {"p": 2, "epoch_s": 2.0, "max_concurrency": 2, "epochs": [ep(0, 3.9, 0.0), ep(1, 4.0, 0.04)]}
    assert gates.g_a({"vm1": ok}, capacity_s={"vm1": 4.0})["failures"] == []
    assert gates.g_d({"vm1": ok})["failures"] == []
    bad = {**ok, "max_concurrency": 3, "epochs": [ep(0, 4.2, 0.05), ep(1, 1.0, 0.0)]}
    fa = gates.g_a({"vm1": bad}, capacity_s={"vm1": 3.0})["failures"]
    assert len(fa) == 3  # concurrency above P*, busy above P* Delta, pool not sized to C_v / Delta
    fd = gates.g_d({"vm1": bad})
    assert fd["failures"] == ["G-d vm1 epoch 0 idle while queued 0.05 s > 1% of P* x Delta (0.04 s)"]
    assert gates.g_d({"vm1": bad}, k0=1)["failures"] == []  # warm-up epochs excluded


# ------------------------------------------------------------------ recipes and service times


def test_every_admissible_recipe_fits_one_epoch():
    from scripts.local_smoke_v2 import TOKENS_PER_DEMAND, capacity
    from src.broker.b1_v2 import service_table_from_curves
    from src.inference.server import load_models_yaml

    vms = ("vm1", "vm2", "vm3", "vm4")
    paths = {vm: ROOT / "deploy" / "local" / "capacity" / f"{vm}.json" for vm in vms}
    table = service_table_from_curves(paths, load_models_yaml(ROOT / "deploy" / "local" / "models.yaml").stage_types,
                                      TOKENS_PER_DEMAND)
    delta = 0.25  # the laptop's Delta (scripts.local_smoke_v2.EPOCH_S)
    cap = {vm: capacity(vm)["p_star"] * delta for vm in vms}
    recipes = export.block_recipes(TOPO, routes.TEMPLATES, TOKENS_PER_DEMAND)
    assert gates.recipe_fit(TOPO, cap, table, recipes, delta) == []  # the laptop fixtures pass
    slow = {v: {k: 10 * s for k, s in t.items()} for v, t in table.items()}
    f = gates.recipe_fit(TOPO, cap, slow, recipes, delta)
    assert f and all(x.startswith("R-1 fit ") for x in f)
    tiny = {v: c / 1e3 for v, c in cap.items()}
    assert any("exceeds C_v" in x for x in gates.recipe_fit(TOPO, tiny, table, recipes, delta))


def test_g_b_realised_mean_service_time_within_ten_percent(tmp_path):
    dag = routes.TEMPLATES["cqi_chain"]()
    model = [s for s in dag.stages.values() if routes.stage_class(s) == "model"]  # (a "C" domain filter matched none)
    assert len({s.stage_type for s in model}) == 5
    keys = {s.id: export.stage_key(s, TPD) for s in model}
    table = {"vm3": {k: 0.1 for k in keys.values()}}
    arr = Arrival("r1", "r1", "cqi_chain", "E1", 1.0, 1e6, False, [])
    EpochLog(tmp_path, "C").write(EpochRecord("t", "C", 0, 0.0, service_s=table, arrivals=[arr]))
    EpochLog(tmp_path, "E1").write(EpochRecord("t", "E1", 0, 0.0, arrivals=[arr]))

    def rows(ms, n=5, slow=None, only=None):  # n rows per model stage cycling through *ms*; *slow*: that stage once
        ms = ms if isinstance(ms, list) else [ms]  # at 1.3 x; *only* (stage id, n, ms): that stage's rows instead
        _write_stage_rows(tmp_path, {"C": [{"pipeline": "r1", "stage": s.id, "domain": "C", "vm": "vm3",
                                            "backend": "endpoint", "model_sha256": "", "service_ms": x,
                                            "queue_ms": 0.0, "epoch": 0, "success": True}
                                           for s in model for x in (
                                               [130.0] if s.id == slow else
                                               [only[2]] * only[1] if only and s.id == only[0] else
                                               [ms[i % len(ms)] for i in range(n)])]})

    rows(109.0)
    got = gates.g_b(tmp_path, TPD)
    assert got["failures"] == [] and set(got["ratio"]) == {f"vm3/{s.stage_type}" for s in model}
    rows(111.0)  # no spread: every stage type and the VM's pool are over the drift
    assert len(gates.g_b(tmp_path, TPD)["failures"]) == len({s.stage_type for s in model}) + 1
    rows(50.0)  # faster than the recipe: conservative (exposure), reported, not gated
    assert gates.g_b(tmp_path, TPD)["failures"] == []
    # A row's ratio has sd ~0.09 on the testbed (HBA and DEPF alike), so a (VM, stage type) mean of a few rows is
    # over 1.1 x by chance in some of a run's ~64 groups: E-S HBA W4 K2M7 seed 101 (vm12/fuse, 1 row at 1.12) and
    # K4M3 seed 104 (vm15/feature_extract, 6 rows at 1.102). A mean fails only past its sampling error.
    noisy = [91.0, 109.0]
    rows(noisy, n=12, slow=model[-1].id)
    got = gates.g_b(tmp_path, TPD)
    assert got["failures"] == [] and got["ratio"][f"vm3/{model[-1].stage_type}"] == pytest.approx(1.3)
    rows(noisy, n=12, only=(model[0].id, 6, 110.2))
    assert gates.g_b(tmp_path, TPD)["failures"] == []
    rows([111.0, 129.0], n=40)  # a drift of the whole VM, 1.2 x over 40 rows a stage: its stage types and pool fail
    f = gates.g_b(tmp_path, TPD)["failures"]
    assert len(f) == len({s.stage_type for s in model}) + 1
    assert f[-1].startswith("G-b vm3 pooled over its stage types realised 1.2 x recipe (ratio 1.200, "
                         f"{40 * len(model)} rows")


def test_freed_work_does_not_return_to_a_vm_within_the_epoch():
    """F-1 per VM: a cloud stage that completes mid-epoch frees its VM only at the next export; the epoch's commits
    are placed on the tick residuals minus what the epoch already committed, so O_v(k) plus them stays within C_v."""
    clock, table = Clock(), _table()
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    dag = routes.TEMPLATES["cqi_chain"]()
    cloud = [dag.get_stage(s) for s in routes.tier_segments(dag)["cloud"]]
    a = sum(table["vm3"][export.stage_key(s, TPD)] for s in cloud if routes.stage_class(s) == "model")
    h = adm.DomainHost("C", TOPO, {"vm3": 2 * a, "vm4": 2 * a}, table, rec, tokens_per_demand=TPD, now=clock)
    h.tick(0)
    first = h.commit(h.reserve(("C", "all"), "p0", 0)[0], cloud)
    h.tick(1)
    o_tick = {v: h.work.outstanding(v) for v in h.vms}
    for sid in first:  # p0's stages finish early in epoch 1
        h.complete_stage("p0", sid)
    i = 1
    while (hid := h.reserve(("C", "all"), f"p{i}", 1)[0]) is not None:
        h.commit(hid, cloud)
        i += 1
    got = _epoch_commits(h)
    assert i > 1 and all(o_tick[v] + got[v] <= h.capacity[v] + 1e-9 for v in h.vms), (o_tick, got, h.capacity)


def test_server_is_work_conserving():
    """A1 / G-d: one FIFO queue in front of exactly P* threads; a thread that finishes a call takes the next queued
    one itself, so threads idle while calls wait only for the in-thread hand-off (microseconds), not an event-loop
    round trip per call."""
    from httpx import ASGITransport, AsyncClient

    class Fixed(_MixModel):
        def decide(self, n_tokens, seed):
            time.sleep(0.01)
            return {"label": 0, "probs": [1.0], "n_tokens": n_tokens, "model_sha256": self.sha256, "service_ms": 10.0}

    server = srv.InferenceServer({"m": Fixed()}, p=1, epoch_s=1000.0, epoch_t0=0.0)

    async def main():
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://t") as c:
            rs = await asyncio.gather(*(c.post("/v1/decide", json={"model": "m", "n_tokens": 8, "seed": i})
                                        for i in range(40)))
            assert all(r.status_code == 200 for r in rs)
            return (await c.get("/metrics")).json()

    m = asyncio.run(main())
    busy = sum(e["busy_s"] for e in m["epochs"])
    idle = sum(e["idle_queued_s"] for e in m["epochs"])
    assert m["max_concurrency"] == 1 and busy >= 0.4
    assert idle <= 0.02 * busy, (idle, busy)


def test_a_hold_carried_over_a_tick_is_in_that_ticks_export():
    """G-c (v2-smoke-4, DEP at E1): an eo hold taken under tag k and committed after tick k + 1 takes a unit of
    epoch k + 1's budget, but the F2 split at k + 1 gave every unit of the residual to cb, so the epoch committed
    more than C_v - O_v(k + 1). The tick now splits the residual left after its carried holds' recipe work."""
    clock, table = Clock(), _table()
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    seg = {t: routes.tier_segments(routes.TEMPLATES[t]())["edge"] for t in ("cqi_chain", "ran_entangled")}
    stages = {t: [routes.TEMPLATES[t]().get_stage(s) for s in ids] for t, ids in seg.items()}
    a = {t: sum(table["vm1"][export.stage_key(s, TPD)] for s in ss if routes.stage_class(s) == "model")
         for t, ss in stages.items()}
    cap = {"vm1": a["ran_entangled"] + 2.5 * a["cqi_chain"]}
    h = adm.DomainHost("E1", TOPO, cap, table, rec, tokens_per_demand=TPD, now=clock)
    h.tick(0)
    held, why = h.reserve(("E1", "eo"), "x", 0)
    assert held is not None, why
    h.tick(1, weights=(1.0, 0.0))  # this epoch's offered mix was all cloud-bound
    o_tick = h.work.outstanding("vm1")
    assert h.commit(held, stages["ran_entangled"]) is not None  # the carried hold commits in epoch 1
    i = 0
    while (hid := h.reserve(("E1", "cb"), f"p{i}", 1)[0]) is not None:
        h.commit(hid, stages["cqi_chain"])
        i += 1
    assert i >= 1 and o_tick + _epoch_commits(h)["vm1"] <= cap["vm1"] + 1e-9, (i, o_tick, _epoch_commits(h), cap)


def _carried_cloud_holds(run_dir=None):
    """Seven E1/C route holds taken at tick 0; the cloud's service times triple before tick 1, so its export drops
    to two. Each route then tries to Commit all, oldest first. Returns (hosts, recs, results)."""
    import copy

    clock, table = Clock(), copy.deepcopy(_table())
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    cap = {"vm1": 10.0, "vm2": 10.0, "vm3": 0.3, "vm4": 0.3}
    hosts = {d: adm.DomainHost(d, TOPO, cap, table, rec, tokens_per_demand=TPD, now=clock, run_id="t")
             for d in ("E1", "C")}
    recs = [{d: h.tick(0) for d, h in hosts.items()}]
    items = []
    for i in range(7):
        req = offered(f"r{i}")
        route = next(r for r in routes.admissible_routes(req, TOPO) if r.edge == "E1")
        held = [(hosts[b[0]], hosts[b[0]].reserve(b, req.req_id, 0)[0], b[0]) for b in route.blocks]
        assert all(x is not None for _, x, _ in held)
        items.append((req.req_id, held, adm._route_stages(route, req, None)))
    for v in ("vm3", "vm4"):
        for k in table[v]:
            table[v][k] *= 3.0
    clock.t += 0.1  # the tick falls within the holds' TTL
    recs.append({d: h.tick(1) for d, h in hosts.items()})
    assert recs[1]["C"].export[("C", "all")] == 2
    out = [(rid, *adm._commit_all(held, stages, rid)) for rid, held, stages in items]
    clock.t += 2.0
    recs.append({d: h.tick(2) for d, h in hosts.items()})
    if run_dir is not None:
        for d in hosts:
            for r in recs:
                EpochLog(run_dir, d).write(r[d])
    return hosts, recs, out


def test_carried_holds_beyond_the_new_export_are_aborted():
    """A cloud hold carried over a tick takes a unit of the new export; when the new count is below the carried
    holds, the oldest are kept and every surplus hold is aborted at the tick (reason capacity, logged), and its
    route's edge hold is aborted at Commit all: no partial commit, the route fully released."""
    hosts, recs, out = _carried_cloud_holds()
    assert [why for _, _, why in out] == [None, None] + ["capacity"] * 5
    aborted = [e for e in recs[1]["C"].ledger if e["op"] == "abort"]
    assert [e["req_id"] for e in aborted] == [f"r{i}" for i in range(2, 7)]
    assert all(e["reason"] == "capacity" for e in aborted)
    e1, c = hosts["E1"], hosts["C"]
    assert set(c.work._open) == set(e1.work._open) == {"r0", "r1"}
    assert e1.live[("E1", "cb")] == c.live[("C", "all")] == {"r0", "r1"}
    assert not e1._holds and not c._holds
    assert c.budget[("C", "all")] == 0  # the export at tick 1 is exactly the two kept holds


def test_g_c_holds_when_carried_holds_exceed_the_new_export(tmp_path):
    _carried_cloud_holds(tmp_path)
    got = gates.g_c(tmp_path, TPD)
    assert got["failures"] == [] and got["checks"] > 0, got


def test_g_d_reports_isolated_stall_epochs_and_fails_systematic_idling():
    """A lone epoch over 1% is a stall (the campaign's vm2: 0.0100 and 0.0121 of P* x Delta, every other epoch of
    the run at most 0.0025): reported, not failing. A VM fails when over 1% of its measured epochs stall, or its
    run total idle while queued is over 1% of its run capacity."""
    ep = lambda k, idle: {"k": k, "capacity_thread_s": 10.5, "busy_s": 5.0, "idle_queued_s": idle}  # noqa: E731
    run = lambda idles: {"vm2": {"p": 7, "epoch_s": 1.5, "max_concurrency": 7,  # noqa: E731
                                 "epochs": [ep(k, x) for k, x in enumerate(idles)]}}
    lone = gates.g_d(run([0.127] + [0.003] * 399))
    assert lone["failures"] == [] and lone["warnings"] == [
        "G-d vm2 epoch 0 idle while queued 0.127 s > 1% of P* x Delta (0.105 s)"]
    assert len(gates.g_d(run([0.127] * 5 + [0.003] * 395))["failures"]) == 5   # 5 of 400 epochs stall
    assert gates.g_d(run([0.1] * 400))["failures"] == []                   # 0.95% everywhere: under the bound
    total = gates.g_d(run([0.5] * 2 + [0.104] * 398))                      # 2 stalls, run total 1.009%
    assert total["failures"] == ["G-d vm2 idle while queued 42.39 s over the run > 1% of its P* x Delta (42 s)"]
