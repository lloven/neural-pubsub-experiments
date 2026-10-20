"""Centralised arms on the v2 offered sequence (12-PLAN BINDING ruling 1; 15 section 3.4 gate V-9; 11 G-5).

B1-v2 and rr-global (oracle mode, vm1's v1 broker) take the same offered sequence as the v2 arms: both v2 edge
generators, with the same seeded substreams and ``offered_sequence_hash``, post every request and W5 event to vm1's
broker (``POST /v2/submit``, origin, value, deadline and tag carried), and the broker writes per-decision records
in the v2 epoch-log schema, one line per topology domain per epoch, which the replay reads for W*(F).
"""

from __future__ import annotations

import dataclasses
import math
import shlex

import pytest

from scripts import multi_vm_runner as m
from src.broker.domain_broker import enc_request
from src.market.routes import TEMPLATES, stage_class, tier_segments
from src.measurement.epoch_clock import EpochClock
from src.measurement.epoch_log import read_run
from src.workload import edge_generator as eg
from src.workload import schedules as ws
from tests.b1_fixture import P_STAR, TOPO, TPD, placer
from tests.test_b1_v2 import _broker

W = {"LAM_STAR": "6", "KAPPA": "1.0"}


def _generators(monkeypatch, *, oracle_mode: bool) -> dict:
    """origin -> (generator VM, parsed edge-generator args) of one run's two generators."""
    calls = []
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: calls.append((vm.name, cmd)) or "")
    monkeypatch.setattr(m.time, "time", lambda: 1000.0)
    m._run_edge_generators("r", "v2", 101, 0, 4, W, {"EPOCH_T0": "990"}, {}, True, oracle_mode=oracle_mode)
    out = {}
    for vm, cmd in calls:
        args = eg._parse_args(shlex.split(cmd.split("-m src.workload.edge_generator ", 1)[1]))
        out[args.origin] = (vm, args)
    return out


def test_same_offered_hash_as_v2_arms(monkeypatch, tmp_path):
    from scripts.local_smoke_v2 import generator_argv

    dep, b1 = _generators(monkeypatch, oracle_mode=False), _generators(monkeypatch, oracle_mode=True)
    assert set(dep) == set(b1) == {"E1", "E2"}
    vm1 = next(v for v in m.VMS if v.name == "vm1")
    for o in ("E1", "E2"):
        (vm_d, a_d), (vm_b, a_b) = dep[o], b1[o]
        assert vm_d == vm_b  # each edge's generator runs on its own VM in every arm
        assert {**vars(a_d), "broker_url": None} == {**vars(a_b), "broker_url": None}  # one sequence, one clock
    assert b1["E2"][1].broker_url == f"http://{vm1.ip}:8080"  # the centralised arm's ingress is vm1's broker
    assert dep["E2"][1].broker_url == "http://localhost:8080"

    # The hash itself: one value over both edges and both arms (deploy dir: the local fixtures).
    local = eg._parse_args(generator_argv("E1", run_dir=str(tmp_path), seed=101, lam_star=6, warmup_s=0,
                                          duration_s=4, t0=0, epoch_t0=0, epoch_s=2)[3:])
    hashes = {ws.offered_sequence_hash(eg.offered_from_deploy(argparse_ns(a, local.deploy_dir)))
              for arm in (dep, b1) for _, a in arm.values()}
    assert len(hashes) == 1


def argparse_ns(args, deploy_dir):
    import argparse
    return argparse.Namespace(**{**vars(args), "deploy_dir": deploy_dir})


# ------------------------------------------------------------------ the broker side


def _offered(i, template="cqi_chain", origin="E1", sovereign=False, deadline_ms=10_000.0, value=3.0, event=None):
    rid = f"r{i:06d}"
    return ws.OfferedRequest(rid, rid, float(i), template, origin, sovereign, 1.5, value, deadline_ms, event)


def _central(tmp_path, mode="b1_v2"):
    from src.broker.b1_v2 import CentralEpochLog
    from src.market.ablation import Flags

    b, c = _broker(placer(mode))
    b.central_log = CentralEpochLog(b.central, tmp_path, mode, EpochClock(0.0, 3600.0), Flags().record())
    return b, c


def _submit(c, req):
    r = c.post("/v2/submit", json={"request": enc_request(req), "wait": True})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global"])
def test_decision_records_follow_v2_schema(tmp_path, mode):
    from scripts.replay import replay

    b, c = _central(tmp_path, mode)
    ok = _submit(c, _offered(1, origin="E1", value=3.0))
    no = _submit(c, _offered(2, origin="E2", deadline_ms=1.0, value=5.0))
    assert ok["status"] == no["status"] == "decided"
    assert ok["t_admit"] is not None and ok["decision"]["route_id"] and ok["decision"]["reject_reason"] is None
    assert no["t_admit"] is None and no["decision"]["route_id"] is None and no["decision"]["reject_reason"] == "deadline"
    b.central_log.flush()

    recs = {r.domain: r for r in read_run(tmp_path)}
    assert set(recs) == {"E1", "E2", "C"} and len({r.epoch for r in recs.values()}) == 1
    assert set(recs["C"].capacity_s) == {"vm3", "vm4"} and set(recs["E1"].capacity_s) == {"vm1"}
    for r in recs.values():  # the tick snapshot the replay rebuilds W*(F) on
        assert all(r.residuals_s[v] == pytest.approx(r.capacity_s[v] - r.outstanding_s[v]) for v in r.capacity_s)
        assert all(r.service_s[v] for v in r.capacity_s) and r.rtt_min_ms and r.control["arm"] == mode
    (a1,), (d1,) = recs["E1"].arrivals, recs["E1"].decisions
    (a2,), (d2,) = recs["E2"].arrivals, recs["E2"].decisions
    assert (a1.req_id, a1.origin, a1.value, a1.deadline_ms, a1.sovereign) == ("r000001", "E1", 3.0, 10_000.0, False)
    assert a1.t_arrival is not None and a1.menu and a2.origin == "E2"
    # A plan whose edge stages sit on one edge is that menu route; stage-level placement may split them (rr-global).
    assert d1.route_id in {e.route_id for e in a1.menu} | {"cqi_chain/E1/split/cb"} and d1.t_admit >= a1.t_arrival
    assert set(d1.stage_vms) == set(TEMPLATES["cqi_chain"]().stages) and set(d1.stage_vms.values()) <= set(P_STAR)
    assert d1.price_age_ms == 0.0 and d2.price_age_ms == 0.0  # the placer reads its own ledger, no snapshot prices
    assert (d2.route_id, d2.reject_reason, d2.t_admit) == (None, "deadline", None)

    # The replay's route-free path reads them: W*(F) on the logged snapshot, W_dep = the admitted value.
    (ep,) = replay.load_epochs(tmp_path)
    res = replay.replay_sl2_epoch(ep, TPD, TOPO)
    assert res.w_dep == 3.0 and res.w_f >= res.w_dep


def _revocable(dag):
    seg = tier_segments(dag)
    return [s for t in ("edge", "cloud") for s in seg[t]
            if stage_class(dag.get_stage(s)) == "model" and dag.predecessors(s) and dag.successors(s)][0]


def _append_event(parent):
    dag = TEMPLATES[parent.template]()
    seg = tier_segments(dag)
    last = dag.get_stage([s for s in seg["cloud"] if stage_class(dag.get_stage(s)) == "model"][-1])
    new = dataclasses.replace(last, id=f"{last.id}_app", metadata=dict(last.metadata))
    frag = dataclasses.replace(parent, req_id=f"{parent.req_id}.a", t=None, value=1.0, deadline_ms=10_000.0,
                               parent_id=parent.req_id)
    return ws.DynamicEvent("append", 0.1, stages=(new,), after=(last.id,), fragment=frag)


def test_events_reach_centralised_broker(tmp_path):
    b, c = _central(tmp_path)
    dag = TEMPLATES["cqi_chain"]()

    # revoke: a committed, not yet dispatched model stage is skipped and leaves O_v at once
    r1 = _offered(1)
    _submit(c, r1)
    ps = next(iter(b._active_pipelines.values()))
    sid = _revocable(dag)
    before = sum(b.central.outstanding(v) for v in P_STAR)
    rv = c.post("/v2/submit", json={"req_id": r1.req_id, "event": eg.enc_event(ws.DynamicEvent("revoke", 0.1, stage_id=sid))})
    assert rv.json() == {"status": "applied", "revoked": True}
    assert sid not in ps.dag.stages and sid not in ps.all_stages and sid not in ps.placement
    assert sum(b.central.outstanding(v) for v in P_STAR) < before

    # append: the fragment is offered as a request of its own, logged with its stages and parent
    r2 = _offered(2)
    _submit(c, r2)
    ev = _append_event(r2)
    ap = c.post("/v2/submit", json={"req_id": r2.req_id, "event": eg.enc_event(ev)}).json()
    assert ap["status"] == "applied" and ap["fragment"] == "r000002.a" and ap["decision"]["route_id"]
    ps2 = [p for p in b._active_pipelines.values() if p is not ps][0]
    new = ev.stages[0].id
    assert new in ps2.dag.stages and new in ps2.all_stages and new in ps2.placement
    assert ps2.dag.predecessors(new) == [ev.after[0]]

    # an event for a request that is not running is answered and logged, never applied
    nr = c.post("/v2/submit", json={"req_id": "r999999", "event": eg.enc_event(ev)}).json()
    assert nr["status"] == "not_running"

    b.central_log.flush()
    arrivals = [a for r in read_run(tmp_path) for a in r.arrivals]
    frag = next(a for a in arrivals if a.req_id == "r000002.a")
    assert frag.parent_id == "r000002" and [s.id for s in frag.stages] == [new] and frag.t_arrival is not None
    assert [e.route_id.split("/")[-1] for e in frag.menu] == ["frag"]
    # the fragment's work is released with its parent
    b._drop_pipeline(ps2.pipeline_id)
    b._drop_pipeline(ps.pipeline_id)
    assert all(b.central.outstanding(v) == 0 for v in P_STAR)


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global", "b1_continuous"])
def test_decision_logged_on_the_epoch_whose_snapshot_it_drew_on(tmp_path, mode):
    """Placement and its record are one step (F-1): an epoch tick that fires while the admission awaits its dispatch
    leaves the arrival and decision on the epoch whose residual snapshot the placement drew on."""
    b, c = _central(tmp_path, mode)
    log = b.central_log
    sent = b._dispatch_ready_stages

    async def dispatch_late(ps):     # the tick loop runs while the source stages are being dispatched
        log.tick(log.k + 1)
        await sent(ps)
    b._dispatch_ready_stages = dispatch_late
    assert _submit(c, _offered(1))["decision"]["route_id"]
    log.flush()
    recs = sorted(read_run(tmp_path), key=lambda r: r.epoch)
    placed = [r for r in recs if r.decisions]
    assert len({r.epoch for r in recs}) == 2 and len(placed) == 1
    assert placed[0].epoch == recs[0].epoch and placed[0].arrivals[0].req_id == "r000001"
