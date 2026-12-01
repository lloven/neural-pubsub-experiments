"""The v2 domain broker service (07b V4, V4b): v1 worker wire protocol, Export push, staleness, /rtt.

C-S5 (07b:203; V13 ruling 4): the broker serves its RttTable read-only on ``GET /rtt``;
stream B's run-time WAN check reads min_k (what admission uses), the EWMA and the
probe count per peer, and compares them with the shaped delay table.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

from src.broker.domain_broker import DomainBroker, DomainConfig
from src.market import routes
from src.market.ablation import Flags
from src.measurement.epoch_log import read_epochs
from src.measurement.rtt import RttTable
from tests.federation_http import CAP, DELTA, T0, TPD, URL, Fed, offered
from tests.test_export import _table
from tests.test_route_admission import TOPO


@pytest.fixture(autouse=True)
def _current_loop_after():
    """asyncio.run leaves the main thread without a current loop; later tests that call get_event_loop need one."""
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


def _cfg(domain):
    return DomainConfig(domain=domain, topology=TOPO, capacity_s=CAP, table=_table(), tokens_per_demand=TPD)


def test_rtt_endpoint_serves_min_ewma_and_probe_count():
    rtt = RttTable(k=2, alpha=0.5)
    for ms in (30.0, 10.0, 20.0):
        rtt.observe("C", ms)
    rtt.observe("E2", 4.0)
    client = TestClient(DomainBroker(_cfg("E1"), rtt=rtt).build_app())
    r = client.get("/rtt")
    assert r.status_code == 200
    assert r.json() == {
        "domain": "E1", "k": 2, "alpha": 0.5,
        "peers": {"C": {"min_k_ms": 10.0, "ewma_ms": 0.25 * 30 + 0.25 * 10 + 0.5 * 20, "probes": 3},
                  "E2": {"min_k_ms": 4.0, "ewma_ms": 4.0, "probes": 1}},
    }
    # Unprobed: an empty peer map, no inf in the JSON.
    assert TestClient(DomainBroker(_cfg("C")).build_app()).get("/rtt").json()["peers"] == {}


def test_rtt_endpoint_is_read_only():
    rtt = RttTable()
    rtt.observe("C", 5.0)
    client = TestClient(DomainBroker(_cfg("E1"), rtt=rtt).build_app())
    for method in ("post", "put", "delete"):
        assert getattr(client, method)("/rtt").status_code == 405
    assert rtt.snapshot() == ({"C": 5.0}, {"C": 5.0}) and rtt.probes("C") == 1


def test_speaks_v1_worker_wire_protocol():
    async def go():
        # the v1 wire protocol is the broker data plane's (direct: tests/test_data_plane.py)
        fed = Fed(workers=[("w1a", "d1", "E1")], flags=Flags(data_plane="broker"))
        await fed.start()
        (reg,) = fed.router.calls("e1", "/register")
        assert set(reg) >= {"node_id", "domain_id", "slice_id", "capacity", "url"}  # v1 RegisterRequest
        health = (await fed.client.get("http://e1/health")).json()
        assert health["workers"] == 1 and health["status"] == "ok" and health["domain_id"] == "E1"
        await fed.tick(0)
        out = await fed.submit(offered("r1", template="ran_entangled"))
        assert out["decision"]["route_id"] == "ran_entangled/E1/E1/eo"
        await fed.drain()
        edge = routes.tier_segments(routes.TEMPLATES["ran_entangled"]())["edge"]
        execs = fed.router.calls("w1a", "/execute")
        assert sorted(e["stage_id"] for e in execs) == sorted(edge)  # DU stages ran on the device executor
        for e in execs:  # the v1 StageAssignment, result to the dispatching host
            assert set(e) >= {"pipeline_id", "stage_id", "stage_type", "computational_demand", "input_data",
                              "metadata", "result_url"}
            assert e["pipeline_id"] == "r1" and e["result_url"] == "http://e1"
        results = fed.router.calls("e1", "/result")
        assert len(results) == len(edge) and all(r["success"] and r["node_id"] == "w1a" for r in results)
        assert fed.brokers["E1"].completed["r1"]["success"] is True
        # Worker labels map to topology domains: vm4's d4 belongs to C, d1 does not.
        body = {"node_id": "x", "slice_id": "s", "capacity": 1.0, "url": "http://x"}
        assert (await fed.client.post("http://c/register", json={**body, "domain_id": "d1"})).status_code == 409
        assert (await fed.client.post("http://c/register", json={**body, "domain_id": "d4"})).status_code == 200
        assert fed.brokers["C"].workers["x"].vm == "vm4"
        await fed.close()

    asyncio.run(go())


def test_export_pushed_every_epoch():
    async def go():
        fed = Fed(workers=())
        await fed.start()
        for k in range(5):
            await fed.tick(k)
        for d in URL:
            for p, url in URL.items():
                if p == d:
                    continue
                got = [m["epoch"] for m in fed.router.calls(url[7:], "/v2/export") if m["domain_id"] == d]
                assert got == list(range(5)), (d, p, got)  # one Export per peer per epoch, tagged
                assert fed.brokers[p].peers[d].epoch == 4
        msg = fed.router.calls("c", "/v2/export")[-1]
        assert set(msg) >= {"domain_id", "epoch", "t_sent", "blocks", "rtt_min_ms", "rtt_ewma_ms"}
        assert all({"count", "full", "price", "reserve"} <= set(b) for b in msg["blocks"].values())
        await fed.close()

    asyncio.run(go())


def test_peer_export_staleness_recorded(tmp_path):
    async def go():
        fed = Fed(tmp_path, workers=())
        await fed.start()
        await fed.tick(0)
        fed.clock.t += 0.3
        d0 = (await fed.submit(offered("a")))["decision"]
        assert d0["peer_export_age_ms"] == pytest.approx({"C": 300.0, "E2": 300.0})
        assert d0["price_age_ms"] == pytest.approx(300.0)
        # Epoch 1: C's Export is late (C has not ticked): E1 decides on C's epoch-0 Export.
        fed.clock.t = 1002.0
        await asyncio.gather(fed.brokers["E1"].epoch_tick(1), fed.brokers["E2"].epoch_tick(1))
        fed.clock.t = 1002.1
        d1 = (await fed.submit(offered("b")))["decision"]
        assert d1["peer_export_age_ms"]["C"] == pytest.approx(2100.0)
        assert d1["peer_export_age_ms"]["E2"] == pytest.approx(100.0)
        assert d1["route_id"] is None and d1["reject_reason"] == "epoch_skew"  # C refuses tag 1
        await fed.close()
        recs = {r.epoch: r for r in read_epochs(tmp_path / "epochs-E1.jsonl")}
        assert recs[0].peer_export_age_ms == pytest.approx({"C": 300.0, "E2": 300.0})
        assert recs[1].peer_export_age_ms["C"] == pytest.approx(2100.0)
        assert [d.peer_export_age_ms["C"] for d in recs[1].decisions] == pytest.approx([2100.0])

    asyncio.run(go())


def test_two_phase_reservation_over_http_aborts_on_refusal():
    async def go():
        cap = {"vm1": 1.5, "vm2": 0.01, "vm3": 0.25, "vm4": 0.25}  # E2 exports no slot: its ingress buys E1's
        fed = Fed(cap=cap, workers=())
        await fed.start()
        await fed.tick(0)
        e1, c = fed.brokers["E1"].domain_host, fed.brokers["C"].domain_host
        before = e1.budget[("E1", "cb")]
        assert before > 0 and fed.brokers["E2"].peers["C"].counts[("C", "all")] > 0
        c.budget[("C", "all")] = 0  # C's authoritative count is gone; its Export still shows room
        n = len(fed.router.log)
        d = (await fed.submit(offered("r1", origin="E2")))["decision"]
        assert d["route_id"] is None and d["reject_reason"] == "capacity"
        calls = [(h, p) for h, _, p, _ in fed.router.log[n:]]
        # E2 coordinates: Reserve at E1 (held), Reserve at C refused, Abort of the E1 hold; no Commit anywhere.
        assert calls == [("e2", "/v2/submit"), ("e1", "/v2/reserve"), ("c", "/v2/reserve"), ("e1", "/v2/abort")]
        assert e1.budget[("E1", "cb")] == before and not e1._holds and not c._holds
        # With C's slot back, the same route commits on both hosts, edge block first.
        c.budget[("C", "all")] = 1
        n = len(fed.router.log)
        d = (await fed.submit(offered("r2", origin="E2")))["decision"]
        assert d["route_id"] == "cqi_chain/E2/E1/cb" and d["reject_reason"] is None
        calls = [(h, p) for h, _, p, _ in fed.router.log[n:] if p != "/v2/segment"]
        assert calls[:7] == [("e2", "/v2/submit"), ("e1", "/v2/reserve"), ("c", "/v2/reserve"), ("e1", "/v2/alive"),
                             ("c", "/v2/alive"), ("e1", "/v2/commit"), ("c", "/v2/commit")]
        cloud = routes.tier_segments(routes.TEMPLATES["cqi_chain"]())["cloud"]
        assert {s for s, vm in d["stage_vms"].items() if vm in ("vm3", "vm4")} >= {
            s for s in cloud if routes.stage_class(routes.TEMPLATES["cqi_chain"]().get_stage(s)) == "model"}
        assert e1.budget[("E1", "cb")] == before - 1 and c.budget[("C", "all")] == 0
        assert not e1._holds and not c._holds
        await fed.drain()  # no workers anywhere: the segment fails and every host on the route releases r2
        assert fed.brokers["E2"].completed["r2"]["success"] is False
        assert "r2" not in e1.live[("E1", "cb")] and "r2" not in c.live[("C", "all")]
        await fed.close()

    asyncio.run(go())


def test_drain_waits_for_the_failure_release_fan_out():
    """drain() returns only after the origin's /v2/release reached every host on the route: a slow release at
    C (the last domain released) used to let drain return with C still holding the failed pipeline live."""
    async def go():
        fed = Fed(cap={"vm1": 1.5, "vm2": 0.01, "vm3": 0.25, "vm4": 0.25}, workers=())  # E2 ingress buys E1's slot
        handle = fed.router.handle_async_request

        async def slow_release_at_c(request):
            if request.url.host == "c" and request.url.path == "/v2/release":
                await asyncio.sleep(0.05)
            return await handle(request)

        fed.router.handle_async_request = slow_release_at_c
        await fed.start()
        await fed.tick(0)
        d = (await fed.submit(offered("r1", origin="E2")))["decision"]
        assert d["route_id"] == "cqi_chain/E2/E1/cb"
        await fed.drain()  # no workers: the segment fails, the origin releases r1 at E1 then C
        assert fed.brokers["E2"].completed["r1"]["success"] is False
        e1, c = fed.brokers["E1"].domain_host, fed.brokers["C"].domain_host
        assert "r1" not in e1.live[("E1", "cb")] and "r1" not in c.live[("C", "all")]
        await fed.close()

    asyncio.run(go())


# ------------------------------------------------------------------ in-process federation over HTTP

from src.broker.domain_broker import domain_of_vm, route_of  # noqa: E402
from src.broker.route_dispatch import segments  # noqa: E402
from src.market.allocators import REJECT_REASONS  # noqa: E402
from src.measurement.epoch_log import read_run  # noqa: E402
from tests.federation_http import ARMS, VM_OF_WORKER, drive  # noqa: E402


def _decisions(recs, arm):
    lines = [r for r in recs if (r.domain == "exa") == (arm == "EXA")]
    return [d for r in lines for d in r.decisions], [a for r in lines for a in r.arrivals]


@pytest.mark.parametrize("arm", list(ARMS))
def test_submit_to_dispatch_end_to_end_in_process(tmp_path, arm):
    fed = Fed(tmp_path, flags=ARMS[arm])
    offered_ = asyncio.run(drive(fed, epochs=30, per_epoch=6, seed=7))
    recs = read_run(tmp_path)
    for d in URL:  # one line per epoch per broker, Exports pushed at every tick
        assert [r.epoch for r in recs if r.domain == d] == list(range(31)), d
    decisions, arrivals = _decisions(recs, arm)
    assert sorted(d.req_id for d in decisions) == sorted(r.req_id for r in offered_)  # each decided once
    assert sorted(a.req_id for a in arrivals) == sorted(r.req_id for r in offered_)
    admitted = [d for d in decisions if d.route_id]
    assert 0 < len(admitted) < len(decisions)  # binding, not vacuous
    assert all(d.reject_reason in REJECT_REASONS for d in decisions if not d.route_id)
    origin = {r.req_id: r.origin for r in offered_}
    template = {r.req_id: r.template for r in offered_}
    ran = {(e["pipeline_id"], e["stage_id"]): w for w in VM_OF_WORKER
           for e in fed.router.calls(w, "/execute")}
    for d in admitted:
        assert fed.brokers[origin[d.req_id]].completed[d.req_id]["success"] is True, d.req_id
        route = route_of(d.route_id, TOPO)
        for dom, ids in segments(routes.TEMPLATES[template[d.req_id]](), route):
            for sid in ids:
                if dom == "local":  # DU: the origin's device executor, never a worker
                    assert (d.req_id, sid) not in ran
                    continue
                vm = VM_OF_WORKER[ran[(d.req_id, sid)]]
                assert domain_of_vm(TOPO, vm) == dom, (d.req_id, sid)
                if sid in d.stage_vms:  # model stages on the VM their commit assigned
                    assert vm == d.stage_vms[sid]
    assert {r.req_id for r in offered_} - {d.req_id for d in admitted} == {
        d.req_id for d in decisions if not d.route_id}
    assert not any(b.segs or b.domain_host._holds for b in fed.brokers.values())
    if arm == "EXA":
        assert any(r.vcg_payments for r in recs if r.domain == "exa")
        assert len(fed.router.calls("c", "/v2/bids")) == 2 * 30  # each edge, every epoch
    if arm == "CBBA":  # consensus messages over HTTP: tasks, rounds and outcomes, both directions
        keys = {m["key"] for m in fed.router.calls("e1", "/cbba/round") if m["agent"] == "E2"}
        assert "tasks" in keys and any(x.endswith("/r2") for x in keys) and any("outcome" in x for x in keys)
    else:
        assert not fed.router.calls(path="/cbba/round")
    if arm == "HBA":  # pool rows and hormone diffusion over HTTP, both directions; replicas agree
        for a, b in (("e1", "E2"), ("e2", "E1")):
            keys = {m["key"] for m in fed.router.calls(a, "/hba/round") if m["agent"] == b}
            assert {"r0", "h"} <= keys
        e1, e2 = (fed.brokers[d]._hba for d in ("E1", "E2"))
        assert e1.H == pytest.approx(e2.H) and e1.r == pytest.approx(e2.r) and e1.H.sum() > 0
    else:
        assert not fed.router.calls(path="/hba/round")
    if arm in ("CBBA", "HBA"):  # the control plane's cost per epoch on the edge lines
        ctl = [r.control for r in recs if r.domain in ("E1", "E2") and r.control]
        assert len(ctl) >= 2 * 29 and all(c["control_ms"] >= 0 and c["messages"] > 0 for c in ctl)
        if arm == "CBBA":  # CBBA's own objective: the summed winning bid scores of the epoch's committed awards
            assert all(c["bid_score"] >= 0 for c in ctl) and any(c["bid_score"] > 0 for c in ctl)


@pytest.mark.parametrize("arm", list(ARMS))
def test_epoch_log_replays_with_identities(tmp_path, arm):
    from scripts.replay import replay

    asyncio.run(drive(Fed(tmp_path, flags=ARMS[arm]), epochs=12, per_epoch=8, seed=3, drain_each=False))
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    for r in results:
        assert r.failures == [], (r.epoch, r.failures)  # V-1, V-2, V-6
        assert r.exposure + r.rule + r.staleness == pytest.approx(r.w_f - r.w_dep)
    assert totals["epochs_failed"] == 0 and totals["w_dep"] > 0 and totals["w_f"] > totals["w_dep"]
    if arm == "EXA":
        assert {r.arm for r in results if r.epoch > 0} == {"EXA"}


# ------------------------------------------------------------------ V4c item 3: F2 split weights


@pytest.mark.parametrize("arm", ["DEP", "EXA"])
def test_split_weights_are_the_previous_epochs_offered_shares(tmp_path, arm):
    from src.market.export import recipe_seconds, residuals, split_export

    async def go():
        fed = Fed(tmp_path, flags=ARMS[arm], workers=())
        await fed.start()
        await fed.tick(0)
        for i, t in enumerate(["cqi_chain", "anomaly_sp", "cqi_chain", "ran_entangled"]):
            await fed.submit(offered(f"r{i}", template=t, value=1e-9))  # offered, then priced out or held
        await fed.tick(1)
        await fed.tick(2)
        await fed.close()

    asyncio.run(go())
    e1 = {r.epoch: r for r in read_epochs(tmp_path / "epochs-E1.jsonl")}
    e2 = {r.epoch: r for r in read_epochs(tmp_path / "epochs-E2.jsonl")}
    assert e1[0].weights == (1.0, 1.0)  # no previous epoch
    assert e1[1].weights == (3.0, 1.0)  # epoch 0 at E1: three cloud-bound, one edge-only arrival
    assert e1[2].weights == (1.0, 1.0) and e2[1].weights == (1.0, 1.0)  # nothing offered: the even split
    r = e1[1]
    cb = [recipe_seconds(x, r.service_s["vm1"]) for x in r.recipes[("E1", "cb")]]
    eo = [recipe_seconds(x, r.service_s["vm1"]) for x in r.recipes[("E1", "eo")]]
    want = split_export(r.residuals_s["vm1"], cb, eo, (3.0, 1.0))
    assert (r.export[("E1", "cb")], r.export[("E1", "eo")]) == want != split_export(r.residuals_s["vm1"], cb, eo)


# ------------------------------------------------------------------ V4c item 4: stage CSV (v2 path)

STAGE_COLUMNS = ["pipeline", "stage", "domain", "vm", "backend", "model_sha256", "service_ms", "queue_ms", "epoch",
                 "success", "t_ready", "t_send", "server_t0", "server_t1"]  # G-e's columns after the V4c ones


def test_stage_csv_rows_per_host(tmp_path):
    import csv

    async def go():  # broker data plane: epochs on the brokers' test clock (direct: tests/test_data_plane.py)
        fed = Fed(tmp_path, flags=Flags(data_plane="broker"))
        await fed.start()
        await fed.tick(0)
        assert (await fed.submit(offered("r1")))["decision"]["route_id"] == "cqi_chain/E1/E1/cb"
        await fed.drain()
        await fed.tick(1)
        await fed.submit(offered("r2", template="ran_entangled", origin="E2"))
        await fed.drain()
        await fed.close()
        return fed

    fed = asyncio.run(go())
    rows = {}
    for d in ("E1", "E2", "C"):
        with open(tmp_path / f"stages-{d}.csv") as f:
            r = csv.DictReader(f)
            assert r.fieldnames == STAGE_COLUMNS
            rows[d] = [x for x in r if x["backend"] != "device"]  # DU rows: test_du_device_stages_write_stage_rows
    seg = {t: routes.tier_segments(routes.TEMPLATES[t]()) for t in ("cqi_chain", "ran_entangled")}
    assert sorted(x["stage"] for x in rows["E1"]) == sorted(seg["cqi_chain"]["edge"])
    assert sorted(x["stage"] for x in rows["C"]) == sorted(seg["cqi_chain"]["cloud"])
    assert sorted(x["stage"] for x in rows["E2"]) == sorted(seg["ran_entangled"]["edge"])
    ran = {(e["pipeline_id"], e["stage_id"]): VM_OF_WORKER[w] for w in VM_OF_WORKER
           for e in fed.router.calls(w, "/execute")}
    for d, xs in rows.items():
        for x in xs:
            assert x["domain"] == d and x["vm"] == ran[(x["pipeline"], x["stage"])]
            assert x["backend"] == "sleep" and x["model_sha256"] == "" and x["success"] == "True"
            assert float(x["service_ms"]) > 0 and float(x["queue_ms"]) == 0.0  # no server: the sleep is the service
            assert x["epoch"] == ("0" if x["pipeline"] == "r1" else "1")


def test_stage_row_splits_server_service_from_queue():
    from src.broker.domain_broker import stage_row

    row = {"node": "w", "vm": "vm3", "t_dispatch": 1001.0, "ms": 40.0, "backend": "endpoint", "model_sha256": "a",
           "server_ms": 15.0, "success": True}
    got = stage_row("r1", "nrt_aggregate", "C", row, epoch=0)
    assert got == {"pipeline": "r1", "stage": "nrt_aggregate", "domain": "C", "vm": "vm3", "backend": "endpoint",
                   "model_sha256": "a", "service_ms": 15.0, "queue_ms": 25.0, "epoch": 0, "success": True,
                   "t_ready": None, "t_send": None, "server_t0": None, "server_t1": None}


# ------------------------------------------------------------------ V4c item 5: the real-time run() loop


@pytest.mark.slow  # real time: a loaded machine can make any broker skip (12-PLAN ruling 2, after 52d8e76)
def test_run_loop_ticks_on_the_shared_epoch_clock(tmp_path):
    """Three served loops on one EPOCH_T0 (real time, Delta = 0.2 s, ~1.4 s wall): every tick line's epoch is the
    shared clock's index at its tick time. A tick that overruns skips the epochs it missed instead of ticking
    them late (a loaded machine may make any broker skip, so only E1's forced skip is asserted), and an RTT probe that hangs (E2's /health) blocks neither the ticks nor the probes of other peers."""
    import time

    from src.measurement.epoch_clock import EpochClock

    delta = 0.2
    clock = EpochClock(time.time() + 0.05, delta)
    fed = Fed(tmp_path, workers=(), now=time.time, epoch_clock=clock, http_timeout_s=5.0)
    fed.router.hang_health.add("e2")
    e1 = fed.brokers["E1"]
    plain, slow = e1.epoch_tick, {}

    async def overrun(k):
        rec = await plain(k)
        if not slow:  # E1's first tick overruns by 2.5 epochs
            slow[k] = True
            await asyncio.sleep(2.5 * delta)
        return rec

    e1.epoch_tick = overrun

    async def go():
        tasks = [asyncio.create_task(b.run()) for b in fed.brokers.values()]
        await asyncio.sleep(7 * delta)
        for b in fed.brokers.values():
            b._stopped = True
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await fed.close()

    asyncio.run(asyncio.wait_for(go(), 10))
    for d in URL:
        recs = read_epochs(tmp_path / f"epochs-{d}.jsonl")
        ks = [r.epoch for r in recs]
        assert len(ks) >= 3 and ks == sorted(set(ks)), (d, ks)
        # the label is the clock's index at the tick (20 ms allowed for the hand-off to the tick thread)
        assert all(r.epoch in (clock.index(r.t_tick), clock.index(r.t_tick - 0.02)) for r in recs), \
            (d, [(r.epoch, r.t_tick) for r in recs])
    (k1,) = slow
    ks = [r.epoch for r in read_epochs(tmp_path / "epochs-E1.jsonl")]
    assert ks[ks.index(k1) + 1] >= k1 + 2  # it ends inside epoch k1 + 2: epoch k1 + 1 is skipped, not ticked late
    assert e1.rtt.probes("C") >= 3 and e1.rtt.probes("E2") == 0


# ------------------------------------------------------------------ V4c binding addition: real admission time


def test_posted_reply_carries_the_admission_time():
    async def go():
        fed = Fed(workers=())
        await fed.start()
        await fed.tick(0)
        fed.clock.t += 0.25
        ok = await fed.submit(offered("r1"))
        no = await fed.submit(offered("r2", value=1e-9))
        await fed.close()
        return ok, no

    ok, no = asyncio.run(go())
    assert ok["decision"]["route_id"] and ok["t_admit"] == pytest.approx(1000.25)
    assert no["decision"]["route_id"] is None and no["t_admit"] is None


@pytest.mark.parametrize("arm", ["EXA", "CBBA", "HBA"])
def test_batched_reply_waits_for_the_decision_and_its_admission_time(arm):
    """``"wait": true``: the reply comes when the request is decided at tick k + 1, with the time it was admitted
    (the W5 timer's anchor); without it the reply is "held" at once, as before."""
    from tests.federation_http import _enc

    async def go():
        fed = Fed(flags=ARMS[arm], workers=())
        await fed.start()
        await fed.tick(0)
        held = await fed.submit(offered("r0"))
        waiting = asyncio.create_task(fed.client.post("http://e1/v2/submit", json={"request": _enc(offered("r1")),
                                                                                      "wait": True}))
        await asyncio.sleep(0.05)
        assert not waiting.done()
        await fed.tick(1)
        reply = (await asyncio.wait_for(waiting, 5)).json()
        await fed.close()
        return held, reply

    held, reply = asyncio.run(go())
    assert held["status"] == "held"
    assert reply["status"] == "decided" and reply["decision"]["req_id"] == "r1"
    assert reply["decision"]["route_id"] and reply["t_admit"] == pytest.approx(1002.0)  # tick 1 of the fake clock


def test_decision_spanning_a_tick_is_logged_in_its_tag_epoch(tmp_path):
    """The origin ticks while one of its admissions is in flight (C commits after both ticked): the decision is
    written to the line of the epoch whose tag it reserved under, which the replay checks it against."""
    async def go():
        fed = Fed(tmp_path, workers=())
        await fed.start()
        await fed.tick(0)
        loop = asyncio.get_running_loop()
        e1, c = fed.brokers["E1"], fed.brokers["C"]
        plain = c.domain_host.commit

        def commit_late(hid, stages):  # runs in C's market thread
            fed.clock.t = 1000.3  # inside the holds' 0.5 s ttl (the hosts take the epoch index from the tick)
            c.domain_host.tick(1)
            asyncio.run_coroutine_threadsafe(e1.epoch_tick(1), loop).result(5)
            return plain(hid, stages)

        c.domain_host.commit = commit_late
        d = (await fed.submit(offered("r1")))["decision"]
        assert d["route_id"] == "cqi_chain/E1/E1/cb"
        await fed.tick(2)
        await fed.close()

    asyncio.run(go())
    lines = {r.epoch: r for r in read_epochs(tmp_path / "epochs-E1.jsonl")}
    assert [x.req_id for x in lines[0].decisions] == ["r1"] and not lines[1].decisions
    assert [a.req_id for a in lines[0].arrivals] == ["r1"]


# ------------------------------------------------------------------ 12-PLAN ruling 1: overrun ticks skip epochs


def _wait_submit(fed, req):
    from tests.federation_http import _enc

    return asyncio.create_task(fed.client.post(f"http://{req.origin.lower()}/v2/submit",
                                               json={"request": _enc(req), "wait": True}))


@pytest.mark.parametrize("arm", ["EXA", "CBBA", "HBA"])
def test_held_arrivals_of_skipped_epochs_all_get_a_reply(tmp_path, arm):
    """Tick 0, then the brokers overrun to tick 3 (epochs 1 and 2 skipped): every held arrival of epochs 0 and 1
    is decided by the arm at tick 3 if it can still be cleared within its deadline, else rejected with reason
    ``epoch_skipped``; no ``"wait"`` reply hangs, and the skipped epochs are on each broker's tick-3 line."""
    async def go():
        fed = Fed(tmp_path, flags=ARMS[arm], workers=())
        await fed.start()
        await fed.tick(0)
        ok0 = _wait_submit(fed, offered("r0"))  # epoch 0: its tick 1 is skipped
        late = _wait_submit(fed, offered("r-late", deadline_ms=1500.0))  # lapses before tick 3
        await asyncio.sleep(0.05)
        fed.clock.t = 1002.5  # epoch 1, skipped too
        ok1 = _wait_submit(fed, offered("r1", origin="E2"))
        await asyncio.sleep(0.05)
        await fed.tick(3)
        replies = [(await asyncio.wait_for(t, 5)).json() for t in (ok0, late, ok1)]
        await fed.tick(4)
        await fed.close()
        return replies

    r0, late, r1 = asyncio.run(go())
    assert all(r["status"] == "decided" for r in (r0, late, r1))
    assert r0["decision"]["route_id"] and r1["decision"]["route_id"]
    assert late["decision"]["route_id"] is None and late["decision"]["reject_reason"] == "epoch_skipped"
    recs = read_run(tmp_path)
    for d in URL:
        lines = {r.epoch: r for r in recs if r.domain == d}
        assert lines[3].skipped_epochs == [1, 2] and lines[0].skipped_epochs == [] == lines[4].skipped_epochs, d
    assert sorted(x.req_id for r in recs for x in r.decisions) == ["r-late", "r0", "r1"]  # each decided once


def test_wait_reply_never_outlives_its_deadline_plus_one_epoch():
    """A held arrival whose decision tick never comes (the broker is stuck past it): the ``"wait"`` reply comes
    by its deadline plus one epoch, rejected ``epoch_skipped``, and the arrival is withdrawn (no later tick
    decides it)."""
    import time

    from src.measurement.epoch_clock import EpochClock
    from tests.federation_http import T0

    async def go():
        fed = Fed(flags=ARMS["CBBA"], workers=(), epoch_clock=EpochClock(T0, 0.1))
        await fed.start()
        await fed.tick(0)
        t = time.monotonic()
        reply = (await asyncio.wait_for(_wait_submit(fed, offered("r0", deadline_ms=100.0)), 5)).json()
        waited = time.monotonic() - t
        held = list(fed.brokers["E1"].ingress._held)
        await fed.close()
        return reply, waited, held

    reply, waited, held = asyncio.run(go())
    assert reply["decision"]["reject_reason"] == "epoch_skipped" and reply["decision"]["route_id"] is None
    assert 0.15 <= waited < 1.0 and held == []


# ------------------------------------------------------------------ V15: host-side calls never wait on admissions


def test_host_side_calls_do_not_share_the_admission_threads():
    """An admission blocks its thread on its peers' Reserve/Commit; a host serving those calls must not need a
    thread from the same pool, or two edges buying each other's blocks under burst load deadlock until the HTTP
    timeout (found by V15's 200-reservation acceptance run). One admission thread, one in-process federation:
    the decision still comes at once."""
    import concurrent.futures

    async def go():
        asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
        fed = Fed(workers=(), http_timeout_s=3.0)
        await fed.start()
        await fed.tick(0)
        d = (await asyncio.wait_for(fed.submit(offered("r1")), 2.0))["decision"]
        await fed.close()
        return d

    assert asyncio.run(go())["route_id"] == "cqi_chain/E1/E1/cb"


@pytest.mark.parametrize("arm", ["CBBA", "HBA"])
def test_consensus_wait_ends_at_the_next_tick_when_a_peer_skipped_the_epoch(arm):
    """An edge that skipped tick k + 1 never sends its epoch-k consensus messages; the other edge stops waiting
    when epoch k + 1 ends (the next tick), not at the HTTP timeout, so one skipped tick cannot cascade into tens
    of skipped epochs (V15 compose smoke: 10 s waits at Delta = 0.25 s, 157 epochs skipped)."""
    import time

    async def go():
        fed = Fed(flags=ARMS[arm], workers=(), http_timeout_s=30.0)
        await fed.start()
        await fed.tick(0)
        reply = _wait_submit(fed, offered("r0"))
        await asyncio.sleep(0.05)
        fed.clock.t = T0 + DELTA + 0.5  # E1's tick 1, half a second late; E2 skips it
        t = time.monotonic()
        await fed.brokers["E1"].epoch_tick(1)
        waited = time.monotonic() - t
        r = (await asyncio.wait_for(reply, 5)).json()
        await fed.close()
        return waited, r

    waited, r = asyncio.run(go())
    # the export wait (min(Delta / 4, 0.5 s)) plus the 1.5 s left of epoch 1, never the 30 s HTTP timeout
    assert waited < 0.5 + 1.5 + 0.3 and r["status"] == "decided"


@pytest.mark.parametrize("arm", ["DEP", "MKT0"])
def test_decision_arriving_during_a_tick_is_logged_once_in_its_tag_epoch(tmp_path, arm):
    """V15 compose MKT0 smoke: an arrival whose admission begins while the broker is inside its tick (the closed
    line written, the new one not yet open) was dropped from the epoch log (its pipeline ran with no arrival
    logged) or written to a line other than the epoch whose tag it reserved under (a false V-6). Every decision
    is logged exactly once, in the line of its tag."""
    import threading

    from src.market.ablation import Flags

    flags = {"DEP": Flags(), "MKT0": Flags(allocator="capacity_first_fit")}[arm]

    async def go():
        fed = Fed(tmp_path, flags=flags, workers=())
        await fed.start()
        await fed.tick(0)
        e1 = fed.brokers["E1"]
        raw, entered = e1.domain_host.tick, threading.Event()

        def slow_tick(*a, **kw):
            entered.set()
            time.sleep(0.3)
            return raw(*a, **kw)

        e1.domain_host.tick = slow_tick
        fed.clock.t = T0 + DELTA
        ticking = asyncio.gather(*(b.epoch_tick(1) for b in fed.brokers.values()))
        await asyncio.to_thread(entered.wait, 5)
        replies = await asyncio.gather(*(fed.submit(offered(f"r{i}")) for i in range(3)))
        await ticking
        e1.domain_host.tick = raw
        await fed.tick(2)
        await fed.close()
        return replies

    import time

    replies = asyncio.run(go())
    lines = {r.epoch: r for r in read_run(tmp_path) if r.domain == "E1"}
    logged = [(k, d.req_id) for k, r in lines.items() for d in r.decisions]
    assert sorted(x for _, x in logged) == ["r0", "r1", "r2"], logged  # each exactly once, none lost
    for k, r in lines.items():
        assert [a.req_id for a in r.arrivals] == [d.req_id for d in r.decisions]
        for d in r.decisions:
            assert d.reject_reason != "epoch_skew" or k == 0, (k, d)
    assert {x["decision"]["req_id"] for x in replies} == {"r0", "r1", "r2"}
    from scripts.replay import replay
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert totals["epochs_failed"] == 0, [(r.epoch, r.failures) for r in results if r.failures]


# ------------------------------------------------------------------ V-5: recipes of the offered templates only


def test_recipe_sets_are_the_templates_the_run_offers(tmp_path):
    """12-PLAN V15 ruling 1: a block's recipe set is the run's offered templates (plus pending fragments), so a
    cqi-only run exports single-recipe blocks; the default offers every template."""
    async def go(run_dir, **kw):
        fed = Fed(run_dir, workers=(), **kw)
        await fed.start()
        await fed.tick(0)
        await fed.close()

    asyncio.run(go(tmp_path / "cqi", templates=("cqi_chain",)))
    asyncio.run(go(tmp_path / "all"))
    cqi = {r.domain: r for r in read_run(tmp_path / "cqi")}
    everything = {r.domain: r for r in read_run(tmp_path / "all")}
    for d, r in cqi.items():
        assert all(len(rs) == 1 for rs in r.recipes.values()), (d, r.recipes)
        assert {b for b, rs in r.recipes.items() if rs} == {b for b in r.recipes if b[1] in ("cb", "all")}
        assert all(n == 0 for b, n in r.export.items() if b[1] == "eo")  # no edge-only template offered
    assert len(everything["E1"].recipes[("E1", "cb")]) > 1  # every template's recipe at the block


def test_v5_holds_on_a_cqi_only_run(tmp_path):
    from scripts.replay import gates, replay

    async def go():
        fed = Fed(tmp_path, templates=("cqi_chain",))
        await fed.start()
        for k in range(8):
            await fed.tick(k)
            for j in range(6):
                fed.clock.t += 0.05
                await fed.submit(offered(f"r{k}-{j}", origin=("E1", "E2")[j % 2], value=0.1 + 0.2 * j))
        await fed.tick(8)
        await fed.drain()
        await fed.close()

    asyncio.run(go())
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert totals["epochs_failed"] == 0
    v5 = gates.v5(tmp_path, results)
    assert v5["epochs"] >= 8 and v5["failures"] == [] and v5["single_template_other_recipes"]["epochs"] == 0


def test_du_device_stages_write_stage_rows(tmp_path):
    """12-PLAN V15 ruling 3: the origin's DU stages (device executor, off-market) write stage rows like every stage,
    so V-7's device clause is checkable from the logs."""
    import csv

    from scripts.replay import gates

    async def go():
        fed = Fed(tmp_path)
        await fed.start()
        await fed.tick(0)
        assert (await fed.submit(offered("r1", template="anomaly_sp", origin="E2")))["decision"]["route_id"]
        await fed.drain()
        await fed.close()

    asyncio.run(go())
    dag = routes.TEMPLATES["anomaly_sp"]()
    du = sorted(s.id for s in dag.stages.values() if routes.stage_class(s) == "device")
    assert du
    with open(tmp_path / "stages-E2.csv") as f:
        rows = [x for x in csv.DictReader(f) if x["stage"] in du]
    assert sorted(x["stage"] for x in rows) == du
    for x in rows:
        assert (x["pipeline"], x["domain"], x["vm"], x["backend"], x["model_sha256"], x["success"]) == (
            "r1", "E2", "vm2", "device", "", "True")
        assert float(x["service_ms"]) >= 0 and float(x["queue_ms"]) == 0.0 and x["epoch"] == "0"
    got = gates.v7(tmp_path, ROOT_MODELS)
    assert got["rows"]["device"] == len(du) and not [f for f in got["failures"] if "(device)" in f]


ROOT_MODELS = __import__("pathlib").Path(__file__).resolve().parents[1] / "deploy" / "local" / "models.yaml"


def test_stage_rows_carry_the_dispatch_columns(tmp_path):
    """12-PLAN G-e: every v2 stage row carries t_ready (admission, or the last predecessor's done time, wherever on
    the route that predecessor ran), t_send (just before POST /execute) and the server's booked interval from the
    worker's result, after STAGE_COLUMNS (b1_v2.DISPATCH_COLUMNS)."""
    import csv
    import json

    import httpx

    from src.broker.b1_v2 import DISPATCH_COLUMNS
    from src.broker.domain_broker import STAGE_COLUMNS as COLS

    class Step:  # every read advances the clock, so causally ordered events get distinct times
        def __init__(self, t):
            self.t = t

        def __call__(self):
            self.t += 1e-3
            return self.t

    step = Step(T0)
    fed = Fed(tmp_path, now=step, flags=Flags(data_plane="broker"))  # direct: tests/test_data_plane.py
    fed.clock = step
    seg_start = {}
    start = fed.brokers["C"].start_segment

    async def start_c(msg):
        seg_start.setdefault(msg["req_id"], step.t)
        await start(msg)

    fed.brokers["C"].start_segment = start_c
    handle = fed.router.handle_async_request

    async def inject(request):  # a booked server interval on every result, as an endpoint worker reports it
        if request.url.path == "/result":
            body = json.loads(request.content)
            body.update(server_t0=7.0, server_t1=8.5)
            request = httpx.Request(request.method, request.url, json=body)
        return await handle(request)

    fed.router.handle_async_request = inject

    async def go():
        await fed.start()
        await fed.tick(0)
        a = await fed.submit(offered("r1"))
        b = await fed.submit(offered("r2", template="anomaly_sp", origin="E2"))
        await fed.drain()
        await fed.close()
        return {"r1": a["t_admit"], "r2": b["t_admit"]}

    t_admit = asyncio.run(go())
    rows = {}
    for d in ("E1", "E2", "C"):
        with open(tmp_path / f"stages-{d}.csv") as f:
            r = csv.DictReader(f)
            assert tuple(r.fieldnames) == (*COLS, *DISPATCH_COLUMNS)
            rows.update({(x["pipeline"], x["stage"]): x for x in r if x["backend"] != "device"})
    assert {p for p, _ in rows} == {"r1", "r2"}
    preds = {t: {s: {a for a, b in [(e.source_id, e.target_id) for e in routes.TEMPLATES[t]().edges] if b == s}
                 for s in routes.TEMPLATES[t]().stages} for t in ("cqi_chain", "anomaly_sp")}
    for (p, s), x in rows.items():
        ready, send = float(x["t_ready"]), float(x["t_send"])
        assert t_admit[p] <= ready < send and (float(x["server_t0"]), float(x["server_t1"])) == (7.0, 8.5)
        pre = preds["cqi_chain" if p == "r1" else "anomaly_sp"][s]
        if not pre:
            assert ready == t_admit[p]  # a root stage is ready at admission
        for q in pre:
            if (p, q) in rows:  # done after it was sent
                assert ready > float(rows[(p, q)]["t_send"])
    # the first cloud stage is ready when its edge predecessor finished, before the segment reached C
    assert float(rows[("r1", "nrt_aggregate")]["t_ready"]) < seg_start["r1"]
    assert float(rows[("r1", "nrt_aggregate")]["t_ready"]) > float(rows[("r1", "ric_validate")]["t_send"])


# ------------------------------------------------------------ a real partition (first 5GTN smoke)


def test_tick_does_not_wait_on_an_export_push_to_a_cut_peer():
    """C's tick awaited its Export push to the cut E1 for the HTTP timeout (10 s): C ticked every fifth epoch for the
    whole cut (ticks 195, 200, ..., 245, four skipped each), starving E2 too. The push is bounded by Delta / 4."""
    import time

    async def go():
        fed = Fed(workers=(), http_timeout_s=30.0)
        await fed.start()
        await fed.tick(0)
        fed.router.cut.add("e1")
        fed.clock.t = T0 + DELTA
        t = time.monotonic()
        await asyncio.wait_for(fed.brokers["C"].epoch_tick(1), 10)
        waited = time.monotonic() - t
        e2 = [m["epoch"] for m in fed.router.calls("e2", "/v2/export") if m["domain_id"] == "C"]
        await fed.close()
        return waited, e2

    waited, e2 = asyncio.run(go())
    assert waited < DELTA / 4 + 0.3 and e2 == [0, 1]


def test_tick_does_not_queue_behind_admissions_blocked_on_a_cut_peer():
    """E1's admissions to the cut C held the shared admission threads for the HTTP timeout each; E1's tick waited
    for a thread (tick 212 ran 17.5 s after its epoch began; 53 epochs skipped). The tick has its own thread."""
    import concurrent.futures
    import time

    async def go():
        asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
        fed = Fed(workers=(), http_timeout_s=30.0)
        await fed.start()
        await fed.tick(0)
        fed.router.cut.add("c")
        blocked = asyncio.get_running_loop().create_task(fed.submit(offered("r1")))  # cqi_chain: Reserve at C
        await asyncio.sleep(0.2)
        fed.clock.t = T0 + DELTA
        t = time.monotonic()
        await asyncio.wait_for(fed.brokers["E1"].epoch_tick(1), 10)
        waited = time.monotonic() - t
        blocked.cancel()
        await fed.close()
        return waited

    assert asyncio.run(go()) < DELTA


def test_hba_agents_cap_their_cbra_rounds_per_epoch():
    """The broker's HBA allocator caps one epoch's CBRA rounds (DEVIATION 9 in src.market.hba): 16 rounds of about
    55 ms each on 5GTN fit a 2 s epoch with its Reserves and the hormone round."""
    cfg = DomainConfig(domain="E1", topology=TOPO, capacity_s=CAP, table=_table(), tokens_per_demand=TPD,
                       flags=Flags(allocator="hormone"))
    assert cfg.hba_epoch_steps == 16
    assert DomainBroker(cfg)._hba_allocator().params.epoch_cbra_steps == 16


STALE_ARMS = {**ARMS, "SL2": Flags(arm="SL2")}


@pytest.mark.parametrize("arm", sorted(STALE_ARMS))
def test_no_route_through_a_peer_whose_export_is_older_than_two_epochs(tmp_path, arm):
    """The stale-peer rule, every arm: a peer whose last Export is older than ``stale_peer_epochs`` x Delta (2) is
    on no menu, so an admission never sends it a Reserve and never blocks on it (the cut C of the 5GTN smoke held
    each E1 admission 10 s; EXA's edges sent their bids to the cut clearer). Each tick line lists the peers
    excluded at its tick or by a decision of its epoch (``stale_peers``): the detection delay."""
    import time

    async def go():
        fed = Fed(tmp_path, flags=STALE_ARMS[arm], workers=(), http_timeout_s=3.0)  # > the 2.5 s bound below
        await fed.start()
        await fed.tick(0)
        fed.router.cut.add("c")  # C neither ticks nor answers from here on

        async def edges(k):
            fed.clock.t = T0 + k * DELTA
            await asyncio.gather(fed.brokers["E1"].epoch_tick(k), fed.brokers["E2"].epoch_tick(k))

        for k in (1, 2):
            await edges(k)
        fed.clock.t += 0.1  # C's epoch-0 Export is 2 Delta + 0.1 s old
        t = time.monotonic()
        reply = _wait_submit(fed, offered("r1"))  # cqi_chain: cloud-bound only
        await asyncio.sleep(0.05)
        await edges(3)  # the batched arms decide epoch 2's arrivals at tick 3
        r = (await asyncio.wait_for(reply, 5)).json()
        waited = time.monotonic() - t
        reserves = fed.router.calls("c", "/v2/reserve")
        await fed.close()
        lines = {x.epoch: x for x in read_epochs(tmp_path / "epochs-E1.jsonl")}
        return r, waited, reserves, lines

    r, waited, reserves, lines = asyncio.run(go())
    assert r["decision"]["route_id"] is None and reserves == []
    assert waited < 2.5  # the export push to the cut C is the only wait (Delta / 4 per tick)
    assert lines[1].stale_peers == [] and lines[3].stale_peers == ["C"]  # at tick 3 C is 3 Delta silent


def test_stale_peer_epochs_is_a_config_knob_recorded_by_resolved():
    cfg = _cfg("E1")
    assert cfg.stale_peer_epochs == 2 and cfg.resolved()["stale_peer_epochs"] == 2


def test_exa_has_one_clearer_for_every_edge_when_there_are_several_clouds(tmp_path):
    """EXA is one clearing per epoch over every edge's bids, so a nested shape with K clouds has one clearer, the
    first cloud, for all edges (E-S K2M7: each edge sent its bids to its own parent, both clouds cleared half the
    bids after the full wait and wrote two exa lines per epoch). Only the clearer writes the exa log."""
    topo = routes.Topology(edges={"E1": routes.EdgeSite("vm1", "C1"), "E2": routes.EdgeSite("vm2", "C2")},
                           clouds={"C1": routes.Cloud(("vm3",), "vm3"), "C2": routes.Cloud(("vm4",), "vm4")})
    cfg = {d: DomainConfig(domain=d, topology=topo, capacity_s=CAP, table=_table(), tokens_per_demand=TPD,
                           run_dir=str(tmp_path)) for d in ("E1", "E2", "C1", "C2")}
    assert {d: c.clearer for d, c in cfg.items()} == dict.fromkeys(cfg, "C1")
    assert DomainBroker(cfg["C1"])._exa_log is not None and DomainBroker(cfg["C2"])._exa_log is None
    r = TestClient(DomainBroker(cfg["C2"]).build_app()).post("/v2/bids", json={"epoch": 0, "domain": "E2", "held": []})
    assert r.status_code == 409


def test_exa_clearer_reserves_its_awards_concurrently(monkeypatch):
    """The clearer's hosts are thread-safe (the locked local host, HTTP peers), so it reserves every award at once
    (tests/test_exact_arm.py: the serial loop ran past the next tick at 14 edges)."""
    from src.broker import admission as adm

    async def fake(*a, **kw):
        return kw

    monkeypatch.setattr(adm, "exact_clear", fake)
    assert DomainBroker(_cfg("C"))._exact_clear_sync(0, [])["concurrent_reserve"] is True


def test_cbba_agent_reserves_its_awards_concurrently(monkeypatch):
    """As the EXA clearer: the agent's hosts are thread-safe, so it reserves a pass's awards at once
    (tests/test_cbba.py: the outcome is the serial one while the cloud has room)."""
    from src.market import cbba

    seen = {}

    def fake(self, view, hosts, **kw):
        seen.update(kw)
        return cbba.CbbaClearing([], 0, 0, 0, True, 0.0, 0)

    monkeypatch.setattr(cbba.CbbaAllocator, "clear", fake)
    b = DomainBroker(_cfg("E1"))
    monkeypatch.setattr(b, "_cbba_exchange", lambda k, key, msg: {"E1": msg})
    b._cbba_sync(0, [])
    assert seen["concurrent_reserve"] is True


def test_edge_agents_send_a_round_to_every_other_agent_at_once():
    """CBBA and HBA rounds (``_exchange``) are all-to-all: an agent sends its message to every other edge at once,
    not one after another. At 14 edges the serial sends took 13 x ~37 ms per round; HBA's two rounds per epoch
    (r0, h) then took 1-1.5 s of a 2 s epoch, one late agent held every other at the barrier past the next tick,
    and E-S HBA K2M7 Delta 2 admitted 0 of 7593 (8720 'capacity' after timed-out rounds, 272 skipped ticks)."""
    import time

    edges = [f"E{i}" for i in range(1, 7)]
    topo = routes.Topology(edges={e: routes.EdgeSite(f"vm{i}", "C") for i, e in enumerate(edges, 1)},
                           clouds={"C": routes.Cloud(("vm9",), "vm9")})
    cfg = DomainConfig(domain="E1", topology=topo, capacity_s={**CAP, **{f"vm{i}": 1.0 for i in range(1, 10)}},
                       table=_table(), tokens_per_demand=TPD, peers={d: f"http://{d.lower()}" for d in edges[1:] + ["C"]},
                       flags=Flags(allocator="hormone"))
    b = DomainBroker(cfg)
    sent = []

    async def post(url, path, body, timeout=None):
        await asyncio.sleep(0.1)  # one round trip
        sent.append(url)
        return {}

    b._post = post
    k = b.config.clock.index(time.time())
    for d in edges[1:]:
        b._cbba_in[("/hba/round", k, "h", d)] = d

    async def go():
        b._bind()
        t0 = time.monotonic()
        out = await asyncio.to_thread(b._exchange, "/hba/round", k, "h", "E1")
        return out, time.monotonic() - t0

    out, took = asyncio.run(go())
    assert sorted(sent) == sorted(f"http://{d.lower()}" for d in edges[1:])  # edges only, never C
    assert out == {d: d for d in edges}
    assert took < 0.3  # 5 sends: 0.5 s one after another


@pytest.mark.parametrize("allocator,arm,key", [("hormone", "hormone", "h"), ("cbba", "cbba", "p1/outcome")])
def test_a_timed_out_round_is_logged_as_an_overrun(allocator, arm, key):
    """PI ruling (E-S HBA K2M7 Delta 2): a round that misses its epoch bound is HBA's (or CBBA's) measured scaling
    limit, so the tick line records it (which round, who was missing, the pods it rejected); control {} stays
    'never attempted'."""

    from src.broker import domain_broker as db

    b = DomainBroker(DomainConfig(domain="E1", topology=TOPO, capacity_s=CAP, table=_table(), tokens_per_demand=TPD,
                                  flags=Flags(allocator=allocator)))

    def late(path, k, key_, msg):
        if key_ == key or arm == "cbba":
            raise db.RoundTimeout(path, k, key, ["E2"])
        return {"E1": msg, "E2": msg}

    b._exchange = late
    b._rec = b.domain_host.tick(4)
    asyncio.run(getattr(b, "_hba_epoch" if arm == "hormone" else "_cbba_epoch")(3))
    assert b._rec.control == {"arm": arm, "overrun": True, "round": key, "missing": ["E2"], "rejected": 0}


def _late_bid_broker(monkeypatch, gate=None):
    from types import SimpleNamespace

    b, calls = DomainBroker(_cfg("C")), []

    def clear(k, held, sub=0):
        calls.append((k, sub, len(held)))
        if gate is not None:
            gate.wait(5)
        return SimpleNamespace(decisions=[])

    monkeypatch.setattr(b, "_exact_clear_sync", clear)
    return b, calls


def _bids(domain, *rids, epoch=0, sub=0):
    from src.broker.domain_broker import enc_item
    from tests.test_route_admission import offered as req
    body = {"epoch": epoch, "domain": domain,
            "held": [{**enc_item(req(r, origin=domain)), "t_arrival": 0.0} for r in rids]}
    return {**body, "sub": sub} if sub else body


REJECTED = {"decisions": [{"req_id": "r1", "route_id": None, "reject_reason": "capacity"}]}


def test_exa_bids_after_the_clearing_are_rejected_not_cleared_again(monkeypatch):
    """N-3 is one clearing per epoch: bids that reach the clearer after it are rejected as lost bids are (E-S EXA
    K2M7 Delta 2: a late batch got a clearing of its own, a second exa line for the epoch, and the replay stopped)."""
    b, calls = _late_bid_broker(monkeypatch)

    async def go():
        await asyncio.gather(*(b.clear_bids(_bids(d)) for d in ("E1", "E2")))
        return await b.clear_bids(_bids("E2", "r1"))

    assert asyncio.run(go()) == REJECTED and calls == [(0, 0, 0)]


def test_exa_bids_during_the_clearing_are_rejected_not_left_unanswered(monkeypatch):
    """Bids arriving after the clearer took the epoch's bids, before it answered, waited on a clearing without them
    and got no decision: their requests were never resolved."""
    import threading

    gate = threading.Event()
    b, calls = _late_bid_broker(monkeypatch, gate)

    async def go():
        on_time = [asyncio.ensure_future(b.clear_bids(_bids(d))) for d in ("E1", "E2")]
        while not calls:
            await asyncio.sleep(0.001)
        late = await asyncio.wait_for(b.clear_bids(_bids("E2", "r1")), 2)
        gate.set()
        await asyncio.gather(*on_time)
        return late

    assert asyncio.run(go()) == REJECTED and calls == [(0, 0, 0)]


def test_exa_clearer_keeps_no_clearing_once_it_answered(monkeypatch):
    """The clearer kept every epoch's clearing (its future and result) for the run: its heap grew, the full collections
    grew from about 50 to 250 ms over an E-S 16-broker Delta 1 run and stalled it past the peers' push timeout."""
    import gc, weakref

    class Clearing:
        decisions = []

    made = []
    b, _ = _late_bid_broker(monkeypatch)
    monkeypatch.setattr(b, "_exact_clear_sync", lambda k, held, sub=0: made.append(Clearing()) or made[-1])

    async def go():
        await asyncio.gather(*(b.clear_bids(_bids(d)) for d in ("E1", "E2")))
        return await b.clear_bids(_bids("E2", "r1"))

    assert asyncio.run(go()) == REJECTED  # a late bid is still a lost bid
    ref = weakref.ref(made.pop())
    gc.collect()
    assert ref() is None


def test_a_market_thread_that_raises_stop_iteration_does_not_hang_its_await():
    """asyncio cannot set StopIteration on a future: a to_thread call raising it logs a TypeError in a loop callback
    and its await never returns (E-C CBBA W0 rho 0.8 tight seed-110: E1's tick hung in the epoch-520 clearing and
    never ticked again). Every executor call of the broker surfaces it as a RuntimeError."""
    b = DomainBroker(_cfg("E1"))

    def stop():
        raise StopIteration

    async def go():
        for call in (b._thread, b._host_call):
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(call(stop), 2)

    asyncio.run(go())


@pytest.mark.parametrize("allocator", ["cbba", "hormone"])
def test_a_clearing_that_raises_rejects_its_tasks_and_the_tick_goes_on(allocator):
    """A clearing that fails with an unexpected error rejects the epoch's held tasks as an HTTP error does (control
    stays {}, a failure, not an overrun); before, the error left the tick and ended the broker's run loop."""
    b = DomainBroker(DomainConfig(domain="E1", topology=TOPO, capacity_s=CAP, table=_table(), tokens_per_demand=TPD,
                                  flags=Flags(allocator=allocator)))

    def broken(path, k, key, msg):
        raise RuntimeError("bug in the clearing")

    b._exchange = broken
    b._rec = b.domain_host.tick(4)
    asyncio.run(getattr(b, "_hba_epoch" if allocator == "hormone" else "_cbba_epoch")(3))
    assert b._rec.control == {}


# ------------------------------------------------------------------ EXA-I: clearing interval I inside the window Delta


def _cfg_i(domain, interval=1.0, **kw):
    from src.measurement.epoch_clock import EpochClock

    kw = {"clock": EpochClock(0.0, 2.0), **kw}  # Delta 2, explicit: the intervals below are chosen against it
    return DomainConfig(domain=domain, topology=TOPO, capacity_s=CAP, table=_table(), tokens_per_demand=TPD,
                        flags=Flags(allocator="exact"), exa_interval_s=interval, **kw)


def test_exa_interval_is_a_validated_config_knob():
    assert _cfg("E1").exa_interval_s is None and DomainBroker(_cfg("E1"))._exa_subs == ()
    cfg = _cfg_i("E1", 0.5)  # Delta 2
    assert cfg.resolved()["exa_interval_s"] == 0.5 and DomainBroker(cfg)._exa_subs == pytest.approx((0.5, 1.0, 1.5))
    for bad in (0.7, 0.0, 4.0):
        with pytest.raises(ValueError):
            _cfg_i("E1", bad)


def test_exa_interval_from_the_env_and_the_cli(tmp_path):
    from src.broker import domain_broker as db
    from tests.test_domain_broker_cli import ENV, _argv, _deploy

    d = _deploy(tmp_path)  # EPOCH_S 1.5
    assert db.config_from_args(_argv(d), ENV)[0].exa_interval_s is None
    assert db.config_from_args(_argv(d), {**ENV, "EXA_INTERVAL_S": ""})[0].exa_interval_s is None
    assert db.config_from_args(_argv(d), {**ENV, "EXA_INTERVAL_S": "0.5"})[0].exa_interval_s == 0.5
    assert db.config_from_args(_argv(d, exa_interval="0.75"), ENV)[0].exa_interval_s == 0.75
    with pytest.raises(SystemExit):
        db.config_from_args(_argv(d), {**ENV, "EXA_INTERVAL_S": "0.7"})


def test_local_compose_passes_exa_interval_to_every_broker():
    from pathlib import Path

    import yaml

    spec = yaml.safe_load((Path(__file__).resolve().parents[1] / "deploy" / "docker-compose.local-v2.yaml").read_text())
    brokers = {k: v for k, v in spec["services"].items() if k.startswith("broker-")}
    assert len(brokers) == 3
    for v in brokers.values():
        assert "EXA_INTERVAL_S=${EXA_INTERVAL_S:-}" in v["environment"]


def test_exa_edge_posts_each_sub_at_its_offset():
    """Sub j of epoch k leaves the edge at start(k) + j x I (exa_subs: Delta 1, I 0.25 gives subs 1 and 2 only)."""
    import time

    from src.measurement.epoch_clock import EpochClock

    t0 = time.time() + 0.05
    b = DomainBroker(_cfg_i("E1", 0.25, clock=EpochClock(t0, 1.0)))
    fired = []

    async def sub(k, j, t):
        fired.append((k, j, t, time.time()))

    b._exa_sub = sub

    async def go():
        await b._exa_sub_ticks(0)
        await asyncio.sleep(0.01)

    asyncio.run(go())
    assert [(k, j) for k, j, _, _ in fired] == [(0, 1), (0, 2)]
    assert [t for _, _, t, _ in fired] == pytest.approx([t0 + 0.25, t0 + 0.5])
    assert all(0 <= at - t < 0.05 for _, _, t, at in fired)


@pytest.mark.parametrize("interval", [None, 0.25])
def test_exa_run_loop_schedules_subs_only_with_an_interval(interval):
    import time

    from src.measurement.epoch_clock import EpochClock

    b = DomainBroker(_cfg_i("E1", interval, clock=EpochClock(time.time() - 0.95, 1.0)))
    scheduled = []

    async def subs(k):
        scheduled.append(k)

    async def tick(k):
        b._stopped = True

    b._exa_sub_ticks, b.epoch_tick = subs, tick

    async def go():
        await asyncio.wait_for(b.run(), 2)
        await asyncio.sleep(0.01)

    asyncio.run(go())
    assert scheduled == ([] if interval is None else [1])


def test_exa_sub_follows_the_stale_peer_rule():
    """No bids to a stale clearer at a sub either: the held arrivals before the instant are rejected, none posted."""
    from tests.test_route_admission import offered as req

    b = DomainBroker(_cfg_i("E1"))
    posted = []

    async def post(*a, **kw):
        posted.append(a)
        return {"decisions": []}

    b._post, b.stale_peers = post, lambda: frozenset({"C"})

    async def go():
        b.ingress.hold(req("r1"), 0.1)
        b.ingress.hold(req("r2"), 0.9)
        fut = b._waiters["r1"] = asyncio.get_running_loop().create_future()
        await b._exa_sub(0, 1, 0.5)
        return await fut

    out = asyncio.run(go())
    assert out["decision"]["reject_reason"] == "capacity" and posted == []
    assert [h.request.req_id for h in b.ingress._held] == ["r2"]  # after the instant: still held for the tick


def test_exa_clearer_keys_bids_by_epoch_and_sub(monkeypatch):
    """N-3 per (epoch, sub): the tick clearing of epoch 0 and sub 1 of epoch 0 are two clearings; late bids for a
    sub already cleared are lost bids; neither clearing outlives its answer (f33b3d9)."""
    import gc
    import weakref

    class Clearing:
        decisions = []

    b, calls, made = DomainBroker(_cfg_i("C")), [], []

    def clear(k, held, sub=0):
        calls.append((k, sub, len(held)))
        made.append(Clearing())
        return made[-1]

    monkeypatch.setattr(b, "_exact_clear_sync", clear)

    async def go():
        await asyncio.gather(*(b.clear_bids(_bids(d, epoch=0, sub=1)) for d in ("E1", "E2")))
        await asyncio.gather(*(b.clear_bids(_bids(d)) for d in ("E1", "E2")))
        return await b.clear_bids(_bids("E2", "r1", epoch=0, sub=1))

    assert asyncio.run(go()) == REJECTED and calls == [(0, 1, 0), (0, 0, 0)]
    refs = [weakref.ref(x) for x in made]
    made.clear()
    gc.collect()
    assert all(r() is None for r in refs)


def test_exa_clearings_of_one_tag_run_one_after_another(monkeypatch):
    """Tag 1 is cleared by the tick clearing of epoch 0, then by sub 1 of epoch 1: the sub waits for the tick
    clearing to finish; a clearing of another tag (sub 1 of epoch 0, tag 0) does not."""
    import threading
    from types import SimpleNamespace

    b, gate, log = DomainBroker(_cfg_i("C")), threading.Event(), []

    def clear(k, held, sub=0):
        log.append(("start", k, sub))
        if (k, sub) == (0, 0):
            gate.wait(5)
        log.append(("end", k, sub))
        return SimpleNamespace(decisions=[])

    monkeypatch.setattr(b, "_exact_clear_sync", clear)

    async def go():
        tick = [asyncio.ensure_future(b.clear_bids(_bids(d))) for d in ("E1", "E2")]
        while not log:
            await asyncio.sleep(0.001)
        later = [asyncio.ensure_future(b.clear_bids(_bids(d, epoch=e, sub=1))) for e in (1, 0) for d in ("E1", "E2")]
        await asyncio.sleep(0.1)
        blocked = list(log)
        gate.set()
        await asyncio.gather(*tick, *later)
        return blocked

    blocked = asyncio.run(go())
    assert ("end", 0, 1) in blocked and ("start", 1, 1) not in blocked
    assert log.index(("start", 1, 1)) > log.index(("end", 0, 0))


def test_exa_clearer_ledger_is_per_tag(monkeypatch):
    """Every clearing of one tag gets the same remaining-units ledger; the tick clearing keeps the Delta wait cap,
    a sub waits exa_wait_s(I)."""
    from src.broker import admission as adm

    seen = []

    async def fake(epoch, held, *a, **kw):
        seen.append((epoch, kw["tag"], kw["sub"], kw["used"], kw["wait_s"]))

    monkeypatch.setattr(adm, "exact_clear", fake)
    b = DomainBroker(_cfg_i("C", 0.5))
    for k, sub in ((0, 0), (1, 1), (1, 2), (1, 0)):
        b._exact_clear_sync(k, [], sub)
    assert [(e, t, s) for e, t, s, _, _ in seen] == [(0, 1, 0), (1, 1, 1), (1, 1, 2), (1, 2, 0)]
    used = [u for *_, u, _ in seen]
    assert used[0] is used[1] is used[2] and used[3] is not used[0]
    assert [w for *_, w in seen] == [None, adm.exa_wait_s(0.5), adm.exa_wait_s(0.5), None]


def _exa_lines(tmp_path):
    return read_epochs(tmp_path / "epochs-exa.jsonl")


def test_exa_i_clears_every_interval_against_the_remaining_window(tmp_path):
    """End to end over HTTP, Delta 2 and I 1: sub 1 of epoch k clears the arrivals before start(k) + 1 under tag k
    against the tag's export less what the earlier clearings of the tag awarded; the rest clear at tick k + 1."""
    async def go():
        fed = Fed(tmp_path, flags=ARMS["EXA"], workers=(), exa_interval_s=1.0)
        await fed.start()
        await fed.tick(0)
        fed.clock.t = T0 + 0.3
        await fed.submit(offered("a"))
        fed.clock.t = T0 + 1.2
        await fed.submit(offered("b"))
        edges = ("E1", "E2")
        await asyncio.gather(*(fed.brokers[e]._exa_sub(0, 1, T0 + 1.0) for e in edges))  # fired late: b waits
        await fed.tick(1)
        fed.clock.t = T0 + DELTA + 0.3
        await fed.submit(offered("c"))
        fed.clock.t = T0 + DELTA + 1.0
        await asyncio.gather(*(fed.brokers[e]._exa_sub(1, 1, T0 + DELTA + 1.0) for e in edges))
        await fed.tick(2)
        bids = fed.router.calls("c", "/v2/bids")
        await fed.close()
        return bids

    bids = asyncio.run(go())
    lines = _exa_lines(tmp_path)
    assert [(x.epoch, x.sub) for x in lines] == [(0, 1), (1, 0), (1, 1), (2, 0)]
    assert [[a.req_id for a in x.arrivals] for x in lines] == [["a"], ["b"], ["c"], []]
    assert lines[0].t_tick == pytest.approx(T0 + 1.0) and lines[2].t_tick == pytest.approx(T0 + DELTA + 1.0)
    hosts = {}
    for d in URL:
        for r in read_epochs(tmp_path / f"epochs-{d}.jsonl"):
            hosts.setdefault(r.epoch, {}).update(r.export)
    assert lines[0].export == hosts[0] and lines[1].export == hosts[1]  # the first clearing of a tag: its export
    (b,) = lines[1].decisions
    taken = set(route_of(b.route_id, TOPO).blocks)  # b was admitted: the ledger has units to take
    assert lines[2].export == {k: max(0, n - (k in taken)) for k, n in hosts[1].items()}  # the ledger
    assert sorted(x.get("sub", 0) for x in bids) == [0, 0, 0, 0, 1, 1, 1, 1]  # ticks 1 and 2, two subs, two edges
    assert all("sub" not in x for x in bids if not x.get("sub"))


def test_exa_without_an_interval_clears_once_per_epoch_as_before(tmp_path):
    async def go():
        fed = Fed(tmp_path, flags=ARMS["EXA"], workers=())
        await fed.start()
        await fed.tick(0)
        await fed.submit(offered("a"))
        await fed.tick(1)
        bids = fed.router.calls("c", "/v2/bids")
        await fed.close()
        return bids

    bids = asyncio.run(go())
    (line,) = _exa_lines(tmp_path)
    hosts = {k: n for d in URL for r in read_epochs(tmp_path / f"epochs-{d}.jsonl") if r.epoch == 1
             for k, n in r.export.items()}
    assert (line.epoch, line.sub, line.export) == (1, 0, hosts)
    assert len(bids) == 2 and all(set(x) == {"epoch", "domain", "held"} for x in bids)


def test_a_reserve_lost_in_transport_is_transport_not_capacity():
    """A Reserve whose HTTP call fails never reached the host's budget: the reject is ``transport``."""
    import httpx

    from src.broker.domain_broker import PeerHost
    from src.market.ablation import Flags

    def call(url, path, body):
        raise httpx.ConnectError("down")

    peer = PeerHost("C", "http://c", TOPO, Flags(), call)
    assert peer.reserve(("C", "all"), "r1", 0) == (None, "transport")
    assert "transport" in REJECT_REASONS
