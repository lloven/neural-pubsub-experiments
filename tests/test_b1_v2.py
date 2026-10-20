"""B1-v2 (07b V11; 15 row V11 and section 3.3; 11b row 16; 11 G-5).

The centralised capacity-aware comparator owned by NPS: one broker holds every
worker of the four VMs (oracle-mode registration); each stage's cost on a VM is
the bench's measured service time there (the service table read from the
curve files), never the declared ``processing_speed``; placement is restricted
to the stage's tier VMs, sovereignty caps block, capacities C_v = P* x Delta
bound the committed work, and the deadline rule is the market menu's
(zero-queue critical path plus RTT minima). The origin of a request posted to
vm1's broker from another edge is carried in ``__origin_domain``.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tests.b1_fixture import EPOCH_S, P_STAR, TOPO, TPD, placer, request
from src.broker.b1_v2 import plan_route
from src.market.routes import TEMPLATES, tier_segments

VM_OF_DOMAIN = {"d1": "vm1", "d2": "vm2", "d3": "vm3", "d4": "vm4"}


def _broker(central, speeds=None):
    from src.broker.models import WorkerInfo
    from src.broker.neural_broker import BrokerConfig, NeuralBroker

    b = NeuralBroker(BrokerConfig(domain_id="E1", broker_id="b-vm1", placement_mode=central.mode))
    b.central = central
    for d, vm in VM_OF_DOMAIN.items():
        for i in range(2):
            nid = f"{vm}-worker-{i}"
            b._workers[nid] = WorkerInfo(node_id=nid, domain_id=d, slice_id="URLLC", capacity=1.0,
                                         url=f"http://{nid}:8081",
                                         processing_speed=(speeds or {}).get(vm, 1.0))
    b._rebuild_topology()
    b._send_to_worker = AsyncMock()
    return b, TestClient(b.build_app())


def _vm(node_id):
    return node_id.split("-")[0]


def test_uses_measured_service_times_not_speed():
    # vm3 declares itself fast (0.5) and vm4 slow (2.0); the bench measured the opposite.
    b, c = _broker(placer(scale={"vm3": 3.0}), speeds={"vm3": 0.5, "vm4": 2.0})
    r = c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}})
    assert r.status_code == 200, r.text
    dag = TEMPLATES["cqi_chain"]()
    cloud = tier_segments(dag)["cloud"]
    assert cloud and all(_vm(r.json()["placement"][s]) == "vm4" for s in cloud)
    # Flip the measurement, keep the declarations: the choice follows the measurement.
    b, c = _broker(placer(scale={"vm4": 3.0}), speeds={"vm3": 0.5, "vm4": 2.0})
    r = c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}})
    assert all(_vm(r.json()["placement"][s]) == "vm3" for s in cloud)


def test_respects_caps_and_deadlines():
    p = placer()
    dag = TEMPLATES["cqi_chain"]()
    edge = tier_segments(dag)["edge"]
    # Sovereign E2 request: its edge stages stay on vm2, even though vm1 is idle.
    plan, why = p.place("s1", dag, request(origin="E2", sovereign=True))
    assert why is None and {plan[s] for s in edge} == {"vm2"}
    # Deadline below the zero-queue critical path plus RTT: refused, nothing committed.
    before = {vm: p.outstanding(vm) for vm in P_STAR}
    plan, why = p.place("d1", dag, request(deadline_ms=1.0))
    assert plan is None and why == "deadline"
    assert {vm: p.outstanding(vm) for vm in P_STAR} == before
    # Capacity: keep admitting; committed work never exceeds C_v = P* x Delta, then "capacity".
    reasons = []
    for i in range(500):
        plan, why = p.place(f"c{i}", dag, request(origin=("E1", "E2")[i % 2]))
        assert all(p.outstanding(vm) <= P_STAR[vm] * EPOCH_S + 1e-9 for vm in P_STAR)
        if why:
            reasons.append(why)
    assert reasons and set(reasons) == {"capacity"}
    # Completed stages leave the ledger, so admission resumes at the next epoch's snapshot (F-1).
    p.release("c0")
    p.release("c1")
    p.tick()
    assert p.place("again", dag, request())[1] is None


def test_origin_kept_under_multi_ingress():
    from scripts import multi_vm_runner as m

    # Runner: in oracle mode every edge's generator posts to vm1's broker with its own origin.
    plan = m.ingress_plan(oracle_mode=True)
    vm1 = next(v for v in m.VMS if v.name == "vm1")
    assert [(vm.name, origin) for vm, _, origin in plan] == [("vm1", "E1"), ("vm2", "E2")]
    assert all(url == f"http://{vm1.ip}:8080" for vm, url, _ in plan if vm.name != "vm1")
    cmd = m._build_workload_cmd(run_id="r", results_subdir="x", seed=1, warmup_s=0, measurement_s=1,
                                workload_env={"ARRIVAL_RATE": "1"}, broker_url=plan[1][1], origin_domain="E2")
    assert f"--broker-url http://{vm1.ip}:8080" in cmd and "--origin-domain E2" in cmd
    # Market arms: each generator posts to its own edge's broker.
    assert all(url == "http://localhost:8080" for _, url, _ in m.ingress_plan(oracle_mode=False))

    # Broker: vm1's broker keeps the posted origin (DU stages on vm2's device, cap at E2).
    b, c = _broker(placer())
    r = c.post("/publish", json={"pipeline_type": "cqi_chain",
                                 "config": {"__origin_domain": "E2", "__sovereign": True}})
    assert r.status_code == 200, r.text
    dag = TEMPLATES["cqi_chain"]()
    seg = tier_segments(dag)
    pl = r.json()["placement"]
    assert {_vm(pl[s]) for s in seg["local"] + seg["edge"]} == {"vm2"}
    ps = next(iter(b._active_pipelines.values()))
    assert ps.origin == "E2"


def test_generator_carries_its_origin():
    from src.workload.generator import WorkloadConfig, WorkloadGenerator, PipelineRequest
    import asyncio

    gen = WorkloadGenerator(WorkloadConfig(arrival_rate=1.0, duration_s=1.0, pipeline_mix={"cqi_chain": 1.0},
                                           broker_url="http://b:8080", metadata={"origin_domain": "E2"}))
    client = AsyncMock()
    req = PipelineRequest(request_id="r1", pipeline_type="cqi_chain", dag=TEMPLATES["cqi_chain"](),
                          created_at=0.0, metadata={})
    asyncio.run(gen._publish(client, req))
    assert client.post.call_args.kwargs["json"]["config"] == {"__origin_domain": "E2"}


def test_stage_results_leave_the_ledger():
    b, c = _broker(placer())
    r = c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}})
    pid, pl = r.json()["pipeline_id"], r.json()["placement"]
    assert sum(b.central.outstanding(vm) for vm in P_STAR) > 0
    for sid, nid in pl.items():
        c.post("/result", json={"pipeline_id": pid, "stage_id": sid, "node_id": nid,
                                "start_time": 0.0, "end_time": 0.1, "processing_time_ms": 100.0})
    assert all(b.central.outstanding(vm) == 0 for vm in P_STAR)


def test_refusal_is_a_409_with_its_reason():
    b, c = _broker(placer())
    r = c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {"__deadline_ms": 1.0}})
    assert r.status_code == 409 and "deadline" in r.text
    assert not b._active_pipelines


def test_dispatch_carries_the_tier():
    """The endpoint backend picks device/light/endpoint from metadata["tier"] (backends.backend_for)."""
    b, c = _broker(placer())
    c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}})
    tiers = {call.args[1]["metadata"]["tier"] for call in b._send_to_worker.call_args_list}
    assert tiers == {"DU"}, "only the source stages are dispatched first, and they are DU stages"


def test_runner_config_deploys_b1_v2_and_rr_global_in_oracle_mode():
    from scripts import multi_vm_runner as m
    assert m.CONFIG_MAP["B1-v2"] == {"placement": "b1_v2", "governance": "all", "oracle_mode": True}
    assert m.CONFIG_MAP["rr-global"] == {"placement": "rr_global", "governance": "all", "oracle_mode": True}


def test_loader_reads_the_curve_files(tmp_path):
    """The broker's table is the bench curve at each model stage's own size, per VM."""
    import json
    from src.broker.b1_v2 import service_table_from_curves
    from src.market.export import stage_key

    for vm, ms in (("vm1", 10.0), ("vm2", 20.0)):
        (tmp_path / f"{vm}.json").write_text(json.dumps({
            "schema": "nps.service-curve/1", "vm": vm, "p_star": 2, "n_w": 2, "cpuset": "1",
            "curve": [{"model": "tiny", "n_tokens": 1, "mean_ms": ms}]}))
    stage_models = {t: "tiny" for t in ("aggregate", "detect", "feature_extract", "fuse", "predict",
                                        "preprocess", "report")}
    t = service_table_from_curves({vm: tmp_path / f"{vm}.json" for vm in ("vm1", "vm2")}, stage_models, 64.0)
    s = TEMPLATES["cqi_chain"]().get_stage(tier_segments(TEMPLATES["cqi_chain"]())["edge"][0])
    k = stage_key(s, 64.0)
    assert t["vm2"][k] == pytest.approx(2 * t["vm1"][k]) and t["vm1"][k] == pytest.approx(0.01 * k[1])


def test_broker_without_its_measured_inputs_fails_at_startup(tmp_path, monkeypatch):
    """No curve files: the centralised broker exits at start, not with a 500 on every publish."""
    from src.broker.neural_broker import BrokerConfig, NeuralBroker
    monkeypatch.setenv("CAPACITY_DIR", str(tmp_path))
    b = NeuralBroker(BrokerConfig(domain_id="E1", broker_id="b", placement_mode="b1_v2"))
    with pytest.raises(FileNotFoundError):
        with TestClient(b.build_app()):
            pass


def test_placer_from_the_deploy_files(tmp_path):
    """topology.yaml, the four curve files, a model map, wan.yaml and the env knobs, end to end."""
    import json
    from src.broker.b1_v2 import placer_from_env
    for vm in ("vm1", "vm2", "vm3", "vm4"):
        (tmp_path / f"{vm}.json").write_text(json.dumps({
            "schema": "nps.service-curve/1", "vm": vm, "p_star": 3, "n_w": 3, "cpuset": "1",
            "curve": [{"model": "tiny", "n_tokens": 16, "mean_ms": 5.0}, {"model": "tiny", "n_tokens": 64, "mean_ms": 15.0}]}))
    p = placer_from_env("b1_v2", {"CAPACITY_DIR": str(tmp_path), "WORKER_INFERENCE_MODEL_MAP": "deploy/local/models.yaml",
                                  "WORKER_INFERENCE_TOKENS_PER_DEMAND": "64", "EPOCH_S": "2.0", "GOVERNANCE": "off"})
    assert p.gov0 and p.capacity == {"vm1": 6.0, "vm2": 6.0, "vm3": 6.0, "vm4": 6.0}
    assert p.rtt[frozenset({"E1", "C"})] == pytest.approx(0.020)
    plan, why = p.place("x", TEMPLATES["cqi_chain"](), request(origin="E2"))
    assert why is None and plan


@pytest.mark.parametrize("template", list(TEMPLATES))
def test_source_stages_pay_the_hand_off_from_the_origin(template):
    """A request starts at its origin: on an idle, uniform fleet no edge stage leaves the origin edge."""
    p = placer()
    dag = TEMPLATES[template]()
    plan, why = p.place("x", dag, request(template, "E2"))
    assert why is None and {plan[s] for s in tier_segments(dag)["edge"]} == {"vm2"}


# -- the market arms' restrictions (12-PLAN BINDING rulings 1-2 on stream B's smoke; 15 section 3.3) ------------


def _fill(p, origin="E1", n=500):
    """Admit until the first refusal; returns the admitted pipeline ids."""
    dag, ids = TEMPLATES["cqi_chain"](), []
    for i in range(n):
        plan, why = p.place(f"f{origin}{i}", dag, request(origin=origin))
        if why:
            return ids
        ids.append(f"f{origin}{i}")
    raise AssertionError("never refused")


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global", "b1_continuous"])
def test_one_route_from_menu_no_edge_split(mode):
    """Every admitted plan is ONE route of the market arms' menu (admissible_routes): its edge stages all on one
    edge VM, that edge on the menu (a tagged request: its origin only), its cloud stages in that edge's parent."""
    from src.broker.b1_v2 import Route, plan_route
    from src.market.routes import admissible_routes
    p = placer(mode)
    admitted = 0
    for i in range(400):
        for template in TEMPLATES:
            dag, req = TEMPLATES[template](), request(template, ("E1", "E2")[i % 2], sovereign=i % 3 == 0)
            plan, why = p.place(f"{template}{i}", dag, req)
            if why:
                continue
            admitted += 1
            seg = tier_segments(dag)
            assert len({plan[s] for s in seg["edge"]}) <= 1, (mode, plan)
            route = plan_route(plan, dag, req, TOPO)
            assert isinstance(route, Route) and route in admissible_routes(req, TOPO), (mode, route)
            assert {plan[s] for s in seg["cloud"]} <= set(TOPO.clouds["C"].vms)
    assert admitted > 10


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global"])
def test_freed_capacity_returns_next_epoch(mode, tmp_path):
    """F-1: work freed by finishing stages re-enters only at the next tick, from the tick snapshot's residuals."""
    from src.broker.b1_v2 import CentralEpochLog
    from src.market.ablation import Flags
    from src.measurement.epoch_clock import EpochClock
    p = placer(mode)
    ids = _fill(p)
    for pid in ids[:3]:
        p.release(pid)                              # finished pipelines leave O_v at once ...
    assert p.place("again", TEMPLATES["cqi_chain"](), request())[1] == "capacity"   # ... but not this epoch
    log = CentralEpochLog(p, None, "r", EpochClock(0.0, EPOCH_S), Flags().record(), now=lambda: 0.0)
    log.tick(1)                                     # the epoch tick snapshots C_v - O_v
    line = log.lines["E1"]
    assert line.residuals_s == {"vm1": pytest.approx(p.capacity["vm1"] - p.outstanding("vm1"))}
    assert p.place("again", TEMPLATES["cqi_chain"](), request())[1] is None


def test_b1_continuous_reuses_within_epoch(tmp_path):
    """B1-continuous = B1-v2 with within-epoch reuse: freed work is reusable at once, no tick needed; labelled."""
    from src.broker.b1_v2 import MODES, CentralEpochLog
    from src.market.ablation import Flags
    from src.measurement.epoch_clock import EpochClock
    assert "b1_continuous" in MODES
    p = placer("b1_continuous")
    ids = _fill(p)
    p.release(ids[0])
    assert p.place("again", TEMPLATES["cqi_chain"](), request())[1] is None
    log = CentralEpochLog(p, None, "r", EpochClock(0.0, EPOCH_S), Flags().record(), now=lambda: 0.0)
    log.tick(0)
    assert log.lines["E1"].control["arm"] == "b1_continuous"
    # Same choice as B1-v2 on a fresh fleet (only the capacity semantics differ).
    dag = TEMPLATES["ran_entangled"]()
    assert placer("b1_continuous").place("x", dag, request("ran_entangled", "E2"))[0] == \
        placer("b1_v2").place("x", dag, request("ran_entangled", "E2"))[0]


def test_v1_publish_path_ticks_the_snapshot_too():
    """/publish (no epoch log directory) also places on the current epoch's snapshot: freed work returns at the next
    epoch, not never."""
    from src.broker.b1_v2 import CentralEpochLog
    from src.market.ablation import Flags
    from src.measurement.epoch_clock import EpochClock
    b, c = _broker(placer())
    b.central_log = CentralEpochLog(b.central, None, "r", EpochClock(0.0, 3600.0), Flags().record())
    pids = []
    while (r := c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}})).status_code == 200:
        pids.append(r.json()["pipeline_id"])
    assert "capacity" in r.text and pids
    b._drop_pipeline(pids[0])
    assert c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}}).status_code == 409
    b.central_log.clock = EpochClock(-3600.0, 3600.0)       # the next epoch
    assert c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}}).status_code == 200


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global"])
@pytest.mark.parametrize("ptype", ["cqi_prediction", "anomaly_detection", "sensor_fusion", "map", "funnel"])
def test_templates_outside_the_route_menu_are_a_422_not_a_500(mode, ptype):
    """The centralised arms place the 8-stage O-RAN templates only (routes.TEMPLATES); the v1 generator's default
    3-stage mix (cqi_prediction/anomaly_detection/sensor_fusion) used to KeyError in admissible_routes: HTTP 500."""
    b, c = _broker(placer(mode))
    r = c.post("/publish", json={"pipeline_type": ptype, "config": {}})
    assert r.status_code == 422 and "cqi_chain" in r.text, r.text
    assert not b._active_pipelines


# -- the v2 measurement records on the centralised arms (R-1 gates V-7, G-b, G-c on every arm) -----------------


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global", "b1_continuous"])
def test_stage_rows_follow_v2_schema(tmp_path, mode):
    """Every stage result is a ``stages-<domain>.csv`` row in the DomainBroker's columns, the domain that of the
    stage's VM, the pipeline the arrival's req_id; V-7 and G-b then read the arm as they read a v2 arm."""
    import csv

    from scripts.replay import gates
    from src.broker.b1_v2 import DISPATCH_COLUMNS
    from src.broker.domain_broker import STAGE_COLUMNS
    from src.inference.server import load_models_yaml
    from src.market.routes import stage_class
    from tests.test_centralised_offered_sequence import _central, _offered, _submit

    models = "deploy/local/models.yaml"
    sha = load_models_yaml(models).sha256_for
    b, c = _central(tmp_path, mode)
    got = _submit(c, _offered(1, origin="E2"))
    vms = got["decision"]["stage_vms"]
    pid, _ = b._v2_runs["r000001"]
    dag = b._active_pipelines[pid].dag
    backend = {"device": "device", "light": "light", "model": "endpoint"}
    for sid in dag.topological_sort():
        s = dag.get_stage(sid)
        cls = stage_class(s)
        r = c.post("/result", json={
            "pipeline_id": pid, "stage_id": sid, "node_id": b._active_pipelines[pid].placement[sid],
            "start_time": 0.0, "end_time": 0.1, "processing_time_ms": 60.0, "compute_backend": backend[cls],
            "model_sha256": sha(s.stage_type) if cls == "model" else "",
            "server_ms": 50.0 if cls == "model" else None})
        assert r.status_code == 200, r.text
    b.central_log.flush()
    dom = {"vm1": "E1", "vm2": "E2", "vm3": "C", "vm4": "C"}
    rows = []
    for path in sorted(tmp_path.glob("stages-*.csv")):
        with path.open() as f:
            rd = csv.DictReader(f)
            assert tuple(rd.fieldnames) == (*STAGE_COLUMNS, *DISPATCH_COLUMNS)
            got_rows = list(rd)
        assert {r["domain"] for r in got_rows} == {path.stem.split("-", 1)[1]}
        rows += got_rows
    assert sorted(r["stage"] for r in rows) == sorted(dag.stages)
    for r in rows:
        assert r["pipeline"] == "r000001" and r["vm"] == vms[r["stage"]] and r["domain"] == dom[r["vm"]]
        assert r["epoch"] == str(b.central_log.k) and r["success"] == "True"
        if r["backend"] == "endpoint":   # service = the server's own time, queue = the rest of the call
            assert (float(r["service_ms"]), float(r["queue_ms"])) == (50.0, 10.0)
    assert gates.v7(tmp_path, models)["failures"] == []
    gb = gates.g_b(tmp_path, TPD)
    assert gb["failures"] == [] and sum(gb["rows"].values()) == sum(r["backend"] == "endpoint" for r in rows) > 0


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global", "b1_continuous"])
def test_ledger_changes_logged_on_tick_line(tmp_path, mode):
    """Every O_v change (commit, complete, revoke, release) goes on the next tick line of the domain whose VM it
    touches, in the DomainBroker's event schema, under the arrival's req_id; G-c recomputes O_v from them."""
    from scripts.replay import gates
    from src.broker.b1_v2 import CentralEpochLog
    from src.market.ablation import Flags
    from src.market.routes import stage_class
    from src.measurement.epoch_clock import EpochClock
    from src.measurement.epoch_log import read_run
    from tests.test_centralised_offered_sequence import _offered

    p = placer(mode)
    log = CentralEpochLog(p, tmp_path, "r", EpochClock(0.0, EPOCH_S), Flags().record(), now=lambda: 0.0)
    dag = TEMPLATES["cqi_chain"]()
    log.tick(0)
    plans = {}
    for i, rid in enumerate(("r1", "r2")):
        plan, why = p.place(f"pid{i}", dag, request(origin="E1"), name=rid)
        assert why is None
        plans[rid] = plan
        log.record(_offered(i, origin="E1"), 0.1, plan, None, 0.1, plan_route(plan, dag, request(), TOPO))
    model = [s for s in dag.topological_sort() if stage_class(dag.get_stage(s)) == "model"]
    plan = plans["r1"]
    log.tick(1)
    done = model[0]
    p.done("pid0", done)
    log.stage_result("pid0", done, {"vm": plan[done], "backend": "endpoint", "ms": 50.0, "server_ms": 50.0,
                                    "success": True, "t_dispatch": 2.5}, req_id="r1")
    p.done("pid1", model[1], op="revoke")
    p.release("pid0")
    log.tick(2)
    log.flush()

    lines = {(r.domain, r.epoch): r for r in read_run(tmp_path)}
    assert all(not r.ledger for (d, k), r in lines.items() if k == 0)
    dom = {"vm1": "E1", "vm2": "E2", "vm3": "C", "vm4": "C"}
    committed = {}   # the two commits, split by the domain of each stage's VM
    for d in ("E1", "E2", "C"):
        ev = lines[(d, 1)].ledger
        assert {e["op"] for e in ev} <= {"commit"} and all("t" in e for e in ev)
        assert all(dom[vm] == d for e in ev for vm, _ in e["stages"].values())
        for e in ev:
            committed.setdefault(e["req_id"], {}).update({sid: vm for sid, (vm, _) in e["stages"].items()})
    assert committed == {rid: {s: pl[s] for s in model} for rid, pl in plans.items()}
    ops = {d: [(e["op"], e["req_id"]) for e in lines[(d, 2)].ledger] for d in ("E1", "E2", "C")}
    first, second = dom[plan[model[0]]], dom[plans["r2"][model[1]]]
    assert ("complete", "r1") in ops[first] and ("revoke", "r2") in ops[second]
    assert {d for d, o in ops.items() if ("release", "r1") in o} == {dom[plan[s]] for s in model}
    assert not any(rid == "r2" and op != "revoke" for o in ops.values() for op, rid in o)
    gc = gates.g_c(tmp_path, TPD)
    assert gc["failures"] == [] and gc["checks"] == 3 * 4  # G-c runs on the centralised arms (no skip)


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global"])
def test_stage_rows_carry_dispatch_timestamps(tmp_path, mode):
    """G-e's inputs on the v1 path: t_ready (admitted, every predecessor's result received), t_send (the POST to
    the worker) and the server's busy interval [server_t0, server_t1] as the worker reports it."""
    import csv
    import time

    from tests.test_centralised_offered_sequence import _central, _offered, _submit

    b, c = _central(tmp_path, mode)
    sent = {}
    b._send_to_worker = AsyncMock(side_effect=lambda url, payload, **kw: sent.setdefault(
        payload["stage_id"], time.time()))
    t_before = time.time()
    _submit(c, _offered(1, origin="E1"))
    pid, _ = b._v2_runs["r000001"]
    ps = b._active_pipelines[pid]
    dag = ps.dag
    posted = {}
    for i, sid in enumerate(dag.topological_sort()):
        posted[sid] = time.time()
        r = c.post("/result", json={
            "pipeline_id": pid, "stage_id": sid, "node_id": ps.placement[sid], "start_time": 0.0, "end_time": 0.1,
            "processing_time_ms": 60.0, "compute_backend": "endpoint", "server_ms": 50.0,
            "server_t0": 1000.0 + i, "server_t1": 1000.05 + i})
        assert r.status_code == 200, r.text
    b.central_log.flush()
    rows = {}
    for path in tmp_path.glob("stages-*.csv"):
        with path.open() as f:
            rows.update({r["stage"]: r for r in csv.DictReader(f)})
    assert set(rows) == set(dag.stages)
    for i, sid in enumerate(dag.topological_sort()):
        r = rows[sid]
        ready, send = float(r["t_ready"]), float(r["t_send"])
        preds = dag.predecessors(sid)
        assert ready >= max([t_before] + [posted[p] for p in preds])
        assert ready <= send <= sent[sid] < send + 0.5
        assert (float(r["server_t0"]), float(r["server_t1"])) == (1000.0 + i, 1000.05 + i)
