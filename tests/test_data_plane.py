"""Control/data-plane split (12-PLAN section 13, approved package 1).

Brokers price, admit and reserve once per epoch (control plane). Under ``DATA_PLANE=direct`` (the default) the
origin sends the committed route plan (stage list, reserved VM and worker address per stage, the route's segments)
to the first stage's worker; each worker forwards its stage's output straight to the next reserved worker and
reports the stage to its own domain's broker, which keeps the ledger, the stage CSV, fragments, revocations and the
failure release. ``DATA_PLANE=broker`` is the earlier path: every stage dispatched by its host broker, segments
handed broker to broker.
"""

import asyncio
import csv
import dataclasses
import json

import httpx
import pytest

from src.market import routes
from src.market.ablation import Flags
from src.measurement.epoch_log import read_run
from src.workload.schedules import DynamicEvent
from tests.federation_http import TPD, URL, VM_OF_WORKER, Fed, drive, offered

DIRECT, BROKER = Flags(), Flags(data_plane="broker")
BROKER_HOSTS = {u[len("http://"):] for u in URL.values()}


@pytest.fixture(autouse=True)
def _current_loop_after():
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


def _tap(fed, server=None):
    """Every request through the router as (sender, host, path, body); a worker's requests carry its node id.
    ``server``: a booked server interval (t0, t1) put on every result, as an endpoint worker reports it."""
    for w in fed.workers:
        w._http_client = httpx.AsyncClient(transport=fed.router, headers={"x-src": w.config.node_id}, timeout=30.0)
    seen, handle = [], fed.router.handle_async_request

    async def rec(request):
        body = json.loads(request.content) if request.content else None
        if server and request.url.path == "/result":
            body.update(server_t0=server[0], server_t1=server[1])
            request = httpx.Request(request.method, request.url, json=body, headers=request.headers)
        seen.append((request.headers.get("x-src"), request.url.host, request.url.path, body))
        return await handle(request)

    fed.router.handle_async_request = rec
    return seen


def _execs(seen, pid):
    return {b["stage_id"]: (src, host, b) for src, host, p, b in seen if p == "/execute" and b["pipeline_id"] == pid}


def _preds(template):
    dag = routes.TEMPLATES[template]()
    return {s: {e.source_id for e in dag.edges if e.target_id == s} for s in dag.stages}


async def _one(fed, *reqs):
    await fed.start()
    await fed.tick(0)
    out = [await fed.submit(r) for r in reqs]
    await fed.drain()
    return out


def test_stage_output_goes_worker_to_worker(tmp_path):
    fed = Fed(tmp_path, flags=DIRECT)
    seen = _tap(fed)
    (a,) = asyncio.run(_one(fed, offered("r1")))
    assert a["decision"]["route_id"] == "cqi_chain/E1/E1/cb"
    assert fed.brokers["E1"].completed["r1"]["success"] is True
    ex = _execs(seen, "r1")
    preds = _preds("cqi_chain")
    market = [s for s in routes.TEMPLATES["cqi_chain"]().stages if routes.stage_class(
        routes.TEMPLATES["cqi_chain"]().get_stage(s)) != "device"]
    assert sorted(ex) == sorted(market)
    plan = ex["cu_normalize"][2]["route_plan"]
    assert set(plan["stages"]) == set(market)
    for sid, (src, host, body) in ex.items():
        assert host == plan["stages"][sid]["node"]  # the reserved worker of the plan
        assert body["route_plan"]["stages"] == plan["stages"]  # the whole plan travels with the data
        market_preds = preds[sid] & set(market)
        if not market_preds:  # the root market stage: the origin broker sends the plan
            assert src is None
        else:  # every other stage: straight from the worker that ran its predecessor
            (p,) = market_preds
            assert src == ex[p][1], sid
    # the edge-to-cloud hop is worker to worker, no broker-to-broker segment hand-off
    assert VM_OF_WORKER[ex["nrt_aggregate"][0]] == "vm1" and VM_OF_WORKER[ex["nrt_aggregate"][1]] in ("vm3", "vm4")
    assert not [b for _, _, p, b in seen if p == "/v2/segment"]
    # the model stages run on the VM their commit reserved
    for sid, vm in a["decision"]["stage_vms"].items():
        assert VM_OF_WORKER[ex[sid][1]] == vm
    assert plan["stages"]["nrt_aggregate"]["vm"] == a["decision"]["stage_vms"]["nrt_aggregate"]


def test_completion_reported_to_broker_for_ledger(tmp_path):
    fed = Fed(tmp_path, flags=DIRECT)
    seen = _tap(fed, server=(7.0, 8.5))

    async def go():
        await _one(fed, offered("r1"), offered("r2", template="anomaly_sp", origin="E2"))
        await fed.tick(1)
        await fed.close()

    asyncio.run(go())
    host_of = {"E1": "e1", "E2": "e2", "C": "c"}
    # once per stage, a join included; a peer host's first report of a pipeline is resent once with the plan
    # (``need_plan``), the only report that carries it
    first = [b for _, _, p, b in seen if p == "/result" and not b.get("route_plan")]
    results = {(b["pipeline_id"], b["stage_id"]): (src, host) for src, host, p, b in seen if p == "/result"}
    assert len(results) == len(first)
    assert len([1 for _, _, p, b in seen if p == "/execute" and b["stage_id"] == "ric_fuse"]) == 2  # its 2 inputs
    for _, _, p, b in seen:  # the broker dispatched none of them: the worker reports its own G-e timestamps
        if p == "/result":
            assert b["t_ready"] is not None and b["t_send"] is not None and b["direct"], b["stage_id"]
    for pid, origin, template in (("r1", "E1", "cqi_chain"), ("r2", "E2", "anomaly_sp")):
        assert fed.brokers[origin].completed[pid]["success"] is True
        dag = routes.TEMPLATES[template]()
        route = fed.brokers[origin].pipelines[pid].route
        for dom, ids in routes_segments(dag, route):
            for sid in ids:
                if dom == "local":
                    continue
                src, host = results[(pid, sid)]
                assert host == host_of[dom] and src in VM_OF_WORKER, (pid, sid)  # the worker reports to its broker
    recs = read_run(tmp_path)
    completes = {(r.domain, x["req_id"], x["stage_id"]) for r in recs for x in r.ledger if x["op"] == "complete"}
    commits = {(r.domain, x["req_id"], s) for r in recs for x in r.ledger if x["op"] == "commit" for s in x["stages"]}
    assert commits and completes == commits  # every committed model stage completed in its host's ledger
    for b in fed.brokers.values():
        assert not b.segs and not b.domain_host._holds and not any(b.domain_host.work._open.values())
    rows = {}
    for d in ("E1", "E2", "C"):
        with open(tmp_path / f"stages-{d}.csv") as f:
            rows.update({(x["pipeline"], x["stage"]): x for x in csv.DictReader(f) if x["backend"] != "device"})
    assert {k for k in results} == set(rows)
    clock = fed.brokers["E1"].config.clock
    for x in rows.values():  # G-e inputs: the worker-side ready and send times, the server's booked interval
        assert float(x["t_ready"]) <= float(x["t_send"]) and x["success"] == "True"
        assert (float(x["server_t0"]), float(x["server_t1"])) == (7.0, 8.5)
        assert x["epoch"] == str(clock.index(float(x["t_send"])))  # the dispatch epoch


def routes_segments(dag, route):
    from src.broker.route_dispatch import segments

    return segments(dag, route)


def test_next_hop_failure_triggers_release(tmp_path):
    fed = Fed(tmp_path, flags=DIRECT)
    seen = _tap(fed)

    async def go():
        await fed.start()
        await fed.tick(0)
        fed.router.down |= {"w3a", "w4a"}  # C's workers: the edge's last stage cannot reach the next hop
        assert (await fed.submit(offered("r1")))["decision"]["route_id"] == "cqi_chain/E1/E1/cb"
        await fed.drain()

    asyncio.run(go())
    e1 = fed.brokers["E1"]
    assert e1.completed["r1"]["success"] is False
    (rep,) = [b for src, host, p, b in seen if p == "/result" and b["stage_id"] == "ric_validate"]
    assert rep["success"] is True and "nrt_aggregate" in rep["next_hop_error"]
    assert [b for _, host, p, b in seen if p == "/v2/release" and host == "c"] == [{"req_id": "r1"}]
    for b in fed.brokers.values():  # the existing release path ran at every host on the route
        assert not b.segs and not b.domain_host.work._open.get("r1") and not b.domain_host._holds
        assert all("r1" not in s for s in b.domain_host.live.values())


def test_fragment_waits_for_parent_stage_on_direct_path(tmp_path):
    fed = Fed(tmp_path, flags=DIRECT, device_s=0.02, speed=0.02)  # the parent runs ~1 s: the fragment is early
    seen = _tap(fed)
    dag = routes.TEMPLATES["cqi_chain"]()
    last = dag.get_stage("smo_report")
    new = dataclasses.replace(last, id="smo_report_app", metadata=dict(last.metadata))
    frag = dataclasses.replace(offered("r1.a", value=50.0, agent="r1"), t=None, parent_id="r1")
    ev = DynamicEvent("append", 0.0, stages=(new,), after=("smo_report",), fragment=frag)

    async def go():
        await fed.start()
        await fed.tick(0)
        await fed.submit(offered("r1"))
        r = await fed.client.post(f"{URL['E1']}/v2/submit", json={"req_id": "r1", "event": dataclasses.asdict(ev)})
        assert r.json()["status"] == "applied"
        await fed.tick(1)
        assert "r1.a" in fed.brokers["E1"].pipelines and "r1" not in fed.brokers["E1"].completed
        await fed.drain()

    asyncio.run(go())
    assert fed.brokers["E1"].completed["r1.a"]["success"] is True
    idx = {(p, b["pipeline_id"], b["stage_id"]): i for i, (_, _, p, b) in enumerate(seen)
           if p in ("/execute", "/result")}
    sent = idx[("/execute", "r1.a", "smo_report_app")]
    assert sent > idx[("/result", "r1", "smo_report")]  # precedence unchanged: after the parent's stage reported
    src, host, body = next((s, h, b) for s, h, p, b in seen if p == "/execute" and b["pipeline_id"] == "r1.a")
    assert src is None and body["route_plan"]["stages"].keys() == {"smo_report_app"}  # the leaf host's gate sends it
    assert VM_OF_WORKER[host] in ("vm3", "vm4")
    # the parent itself ran on the data plane
    assert _execs(seen, "r1")["nrt_aggregate"][0] in VM_OF_WORKER


def test_flag_broker_reproduces_old_path(tmp_path):
    assert Flags().data_plane == "direct" and Flags().record()["DATA_PLANE"] == "direct"
    assert Flags.from_env({"DATA_PLANE": "broker"}) == BROKER
    with pytest.raises(ValueError):
        Flags(data_plane="p2p")
    fed = Fed(tmp_path, flags=BROKER)
    seen = _tap(fed)

    async def go():
        out = await _one(fed, offered("r1"))
        await fed.close()
        return out

    (a,) = asyncio.run(go())
    assert a["decision"]["route_id"] and fed.brokers["E1"].completed["r1"]["success"] is True
    ex = _execs(seen, "r1")
    assert ex and all(src is None and "route_plan" not in b for src, _, b in ex.values())  # every stage from a broker
    assert [b["req_id"] for _, host, p, b in seen if p == "/v2/segment" and host == "c"] == ["r1"]
    assert fed.brokers["E1"].config.resolved()["flags"]["DATA_PLANE"] == "broker"
    tick = next(r for r in read_run(tmp_path) if r.domain == "E1")
    assert tick.flags["DATA_PLANE"] == "broker"


@pytest.mark.parametrize("arm", ["DEP", "EXA"])
def test_replay_identities_hold_on_direct(tmp_path, arm):
    from scripts.replay import replay

    flags = DIRECT if arm == "DEP" else Flags(allocator="exact")
    fed = Fed(tmp_path, flags=flags)
    seen = _tap(fed)
    asyncio.run(drive(fed, epochs=12, per_epoch=8, seed=3, drain_each=False))
    assert any(src in VM_OF_WORKER for src, _, p, _ in seen if p == "/execute")  # it ran on the data plane
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    for r in results:
        assert r.failures == [], (r.epoch, r.failures)  # V-1, V-2, V-6
        assert r.exposure + r.rule + r.staleness == pytest.approx(r.w_f - r.w_dep)
    assert totals["epochs_failed"] == 0 and totals["w_dep"] > 0


async def _strand(fed, vm, rid="r1"):
    """r1 (cqi_chain at E1) admitted with every stage on ``vm``'s workers held unrun: what a SIGKILLed worker leaves
    (accepted, never run, never reported). Returns the plan's node for the first held stage, now down."""
    import src.worker.worker as wk

    held = {w.config.node_id for w in fed.workers if VM_OF_WORKER[w.config.node_id] == vm}
    run = wk.Worker._run_direct

    async def gated(self, a, st):
        if self.config.node_id in held:
            await asyncio.Event().wait()
        await run(self, a, st)

    wk.Worker._run_direct = gated
    try:
        await fed.start()
        await fed.tick(0)
        await fed.submit(offered(rid))
        for _ in range(50):
            await asyncio.sleep(0.01)
    finally:
        wk.Worker._run_direct = run
    plan = fed.brokers["E1"].pipelines[rid].plan
    victim = next(s["node"] for s in plan["stages"].values() if s["node"] in held)
    fed.router.down.add(victim)
    return victim


@pytest.mark.parametrize("vm,host", [("vm1", "E1"), ("vm3", "C")])
def test_a_dead_worker_is_evicted_and_its_stranded_pipeline_fails(tmp_path, vm, host):
    """E-F: a SIGKILLed worker never deregisters and never reports the stage it accepted. With no
    worker liveness the DEP brokers kept planning onto it (completion after kill_half: 0 of 1,113) and its stage stayed
    in O_v to the run's end. The domain broker sweeps its workers as the centralised broker does
    (health_check_max_failures consecutive failed /health probes): a dead worker leaves this domain's plans, and the
    broker that placed a pipeline's stage on it at Commit fails the pipeline at its origin, which releases it on every
    host. ``host``: the dead worker's domain (the origin itself, or a peer that placed the stage)."""
    fed = Fed(tmp_path, flags=DIRECT)

    async def go():
        victim = await _strand(fed, vm)
        b, origin = fed.brokers[host], fed.brokers["E1"]
        for _ in range(b.config.health_check_max_failures - 1):
            await b.check_workers()
        assert victim in b.workers                                  # consecutive failures, not one blip
        await b.check_workers()
        assert victim not in b.workers
        # the owning broker fails what it placed on the dead worker; no peer ever held its worker list
        assert origin.completed["r1"]["success"] is False
        assert all(not hasattr(p, "workers") for x in fed.brokers.values() for p in x.peers.values())
        for x in fed.brokers.values():                              # released on every host
            assert not x.host.work._open.get("r1")
        await fed.submit(offered("r2"))                             # new plans avoid it
        await fed.drain()
        assert origin.completed["r2"]["success"] is True
        await fed.close()

    asyncio.run(go())


# ------------------------------------------------------------------ worker choice at the owner (no inventory crosses)


def test_export_carries_no_worker_inventory(tmp_path):
    """No worker list crosses a domain boundary: an Export carries prices and counts only, and a peer's state at
    another broker holds no worker list."""
    fed = Fed(tmp_path, flags=DIRECT)

    async def go():
        await fed.start()
        await fed.tick(0)
        await fed.close()

    asyncio.run(go())
    exports = fed.router.calls(path="/v2/export")
    assert exports and all("workers" not in m for m in exports)
    assert all(not hasattr(p, "workers") for b in fed.brokers.values() for p in b.peers.values())


def _commit_replies(fed):
    """(receiver host, request body, reply json) of every /v2/commit through the router."""
    seen, handle = [], fed.router.handle_async_request

    async def rec(request):
        r = await handle(request)
        if request.url.path == "/v2/commit":
            await r.aread()
            seen.append((request.url.host, json.loads(request.content), r.json()))
        return r

    fed.router.handle_async_request = rec
    return seen


def _peer_route(tmp_path):
    """anomaly_sp at E2 with E2's own VM full: its edge stages (two of them light) run at E1, its cloud stages at C."""
    fed = Fed(tmp_path, flags=DIRECT, cap={"vm1": 1.5, "vm2": 0.01, "vm3": 0.25, "vm4": 0.25})
    replies = _commit_replies(fed)

    async def go():
        await fed.start()
        await fed.tick(0)
        d = (await fed.submit(offered("r1", template="anomaly_sp", origin="E2")))["decision"]
        await fed.drain()
        await fed.close()
        return d

    d = asyncio.run(go())
    assert d["route_id"] == "anomaly_sp/E2/E1/cb"
    assert fed.brokers["E2"].completed["r1"]["success"] is True
    return fed, d, replies


def test_route_plan_uses_the_endpoints_the_peer_commit_returned(tmp_path):
    """The ingress builds the plan from the workers each peer chose at Commit, never from a peer worker list; the
    Commit replies' endpoints are counted by the cross-domain information metric like any other field."""
    from scripts.analyze_v2 import traffic_summary
    from src.measurement.traffic import count_fields

    fed, d, replies = _peer_route(tmp_path)
    plan = fed.brokers["E2"].pipelines["r1"].plan
    host_of = {"e1": "E1", "c": "C"}
    got = {}
    for host, body, reply in replies:
        dom = host_of[host]
        assert set(reply["endpoints"]) == {s["id"] for s in body["stages"]}  # every stage it runs, light included
        for sid, (node, vm, url) in reply["endpoints"].items():
            assert VM_OF_WORKER[node] == vm and url == f"http://{node}"
            assert any(w.node_id == node for w in fed.brokers[dom].workers.values())  # one of its own workers
            got[sid] = (dom, node, vm, url)
    assert {h for h, _, _ in replies} == {"e1", "c"}
    assert {s: (x["domain"], x["node"], x["vm"], x["url"]) for s, x in plan["stages"].items()} == got
    for sid, vm in d["stage_vms"].items():  # a model stage's worker sits on the VM its commit assigned
        assert got[sid][2] == vm
    assert all(not hasattr(p, "workers") for p in fed.brokers["E2"].peers.values())
    # the endpoints are on the wire and in the metric
    with open(tmp_path / "traffic-E2.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] == "/v2/commit" and r["dir"] == "resp"]
    assert sorted(int(r["fields_leaf"]) for r in rows) == sorted(count_fields(x)[1] for _, _, x in replies)
    (summ,) = traffic_summary(tmp_path, k0=0)["arms"].values()
    assert summ["by_kind"]["control /v2/commit"]["bytes"] > 0


def test_light_stage_on_a_peer_gets_the_owners_vm_and_worker(tmp_path):
    """A light stage has no VM from the commit: its owner chooses the VM and the worker, and the plan carries that."""
    fed, d, replies = _peer_route(tmp_path)
    dag = routes.TEMPLATES["anomaly_sp"]()
    light = {s for s in dag.stages if routes.stage_class(dag.get_stage(s)) == "light"}
    assert light and not light & set(d["stage_vms"])
    (eps,) = [r["endpoints"] for h, _, r in replies if h == "e1"]
    plan = fed.brokers["E2"].pipelines["r1"].plan
    for sid in light:
        node, vm, url = eps[sid]
        assert vm == "vm1" and VM_OF_WORKER[node] == "vm1"
        x = plan["stages"][sid]
        assert (x["domain"], x["node"], x["vm"], x["url"]) == ("E1", node, vm, url)
