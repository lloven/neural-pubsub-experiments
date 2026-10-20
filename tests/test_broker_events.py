"""V4b: W5 events through the broker service (F-3; V9 semantics over HTTP).

A revocation reaches the host that holds the stage (``/v2/revoke``): the stage leaves
O_v, is never dispatched, and its successor takes its predecessor's output. An append
becomes a request bid in the next epoch (EXA: cleared one tick later) on the one-route
menu of the parent's nested family; its recipe enters the leaf host's tick.
"""

import asyncio
import dataclasses

import pytest

from src.market import routes
from src.market.ablation import Flags
from src.measurement.epoch_log import read_run
from src.workload.schedules import DynamicEvent
from tests.federation_http import URL, VM_OF_WORKER, Fed, offered


async def _event(fed, origin, req_id, ev):
    r = await fed.client.post(f"{URL[origin]}/v2/submit", json={"req_id": req_id, "event": dataclasses.asdict(ev)})
    r.raise_for_status()
    return r.json()


@pytest.fixture(autouse=True)
def _current_loop_after():
    """asyncio.run leaves the main thread without a current loop; later tests that call get_event_loop need one."""
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


def test_revocation_skips_the_stage_at_its_host(tmp_path):
    async def go():
        fed = Fed(tmp_path, device_s=0.05)  # the DU segment takes ~0.1 s: the event lands before the edge segment
        await fed.start()
        await fed.tick(0)
        d = (await fed.submit(offered("r1")))["decision"]
        assert d["route_id"] == "cqi_chain/E1/E1/cb"
        out = await _event(fed, "E1", "r1", DynamicEvent("revoke", 0.0, stage_id="ric_validate"))
        assert out == {"status": "applied", "revoked": True}
        assert "ric_validate" not in fed.brokers["E1"].domain_host.work._open["r1"]  # left O_v at once
        await fed.drain()
        ran = {e["stage_id"] for w in VM_OF_WORKER for e in fed.router.calls(w, "/execute") if e["pipeline_id"] == "r1"}
        assert "ric_validate" not in ran and {"ric_predict", "nrt_aggregate", "smo_report"} <= ran
        assert fed.brokers["E1"].completed["r1"]["success"] is True
        # A second revocation of a stage that already ran is refused.
        await fed.tick(1)
        assert (await _event(fed, "E1", "r1", DynamicEvent("revoke", 0.0, stage_id="ric_predict")))["status"] \
            == "not_running"
        await fed.close()
        rec = next(r for r in read_run(tmp_path) if r.domain == "E1" and r.epoch == 1)
        assert [x["stage_id"] for x in rec.releases if x["kind"] == "revoke"] == ["ric_validate"]

    asyncio.run(go())


@pytest.mark.parametrize("arm", ["DEP", "EXA", "CBBA", "HBA"])
def test_append_bids_next_epoch_on_one_route_menu(tmp_path, arm):
    async def go():
        flags = {"DEP": Flags(), "EXA": Flags(allocator="exact"), "CBBA": Flags(allocator="cbba"),
                 "HBA": Flags(allocator="hormone")}[arm]
        fed = Fed(tmp_path, flags=flags, device_s=0.05)
        await fed.start()
        await fed.tick(0)
        await fed.submit(offered("r1"))
        if arm != "DEP":
            await fed.tick(1)  # r1 is cleared at tick 1 and admitted under tag 1
        k = 0 if arm == "DEP" else 1
        assert "r1" in fed.brokers["E1"].pipelines
        edge = fed.brokers["E1"].pipelines["r1"].route.edge  # HBA's start agent is a draw: either edge
        dag = routes.TEMPLATES["cqi_chain"]()
        last = dag.get_stage("smo_report")
        new = dataclasses.replace(last, id="smo_report_app", metadata=dict(last.metadata))
        frag = dataclasses.replace(offered("r1.a", value=50.0, agent="r1"), t=None, parent_id="r1")
        out = await _event(fed, "E1", "r1", DynamicEvent("append", 0.0, stages=(new,), after=("smo_report",),
                                                         fragment=frag))
        assert out == {"status": "applied", "fragment": "r1.a", "epoch": k + 1}
        for j in range(k + 1, k + 3):
            await fed.tick(j)
        await fed.drain()
        assert fed.brokers["E1"].completed["r1.a"]["success"] is True
        ran = [w for w in VM_OF_WORKER for e in fed.router.calls(w, "/execute") if e["pipeline_id"] == "r1.a"]
        assert [e for e in ran] and all(VM_OF_WORKER[w] in ("vm3", "vm4") for w in ran)  # the C-only leaf
        await fed.close()
        recs = read_run(tmp_path)
        line = "exa" if arm == "EXA" else "E1"
        bid = next(r for r in recs if r.domain == line and any(a.req_id == "r1.a" for a in r.arrivals))
        assert bid.epoch == (k + 1 if arm == "DEP" else k + 2)  # EXA, CBBA and HBA clear epoch-(k+1) bids at tick k + 2
        a = next(a for a in bid.arrivals if a.req_id == "r1.a")
        assert a.parent_id == "r1" and [s.id for s in a.stages] == ["smo_report_app"]
        assert [m.route_id for m in a.menu] == [f"cqi_chain/E1/{edge}/frag"] and a.menu[0].blocks == (("C", "all"),)
        c = next(r for r in recs if r.domain == "C" and r.epoch == bid.epoch)
        assert len(c.recipes[("C", "all")]) == 2  # the fragment recipe joined C's block at that tick

    asyncio.run(go())


def _append(req_id, origin="E1"):
    dag = routes.TEMPLATES["cqi_chain"]()
    last = dag.get_stage("smo_report")
    new = dataclasses.replace(last, id="smo_report_app", metadata=dict(last.metadata))
    frag = dataclasses.replace(offered(f"{req_id}.a", value=50.0, agent=req_id, origin=origin), t=None,
                               parent_id=req_id)
    return DynamicEvent("append", 0.0, stages=(new,), after=("smo_report",), fragment=frag)


def _index(fed, host, path, pid, sid):
    return next(i for i, (h, _, p, b) in enumerate(fed.router.log)
                if h == host and p == path and b["pipeline_id"] == pid and b["stage_id"] == sid)


def test_append_dispatched_only_after_the_parents_preceding_stage(tmp_path):
    """V4b ruling 3 (R-1 condition 4): the fragment's stage follows the parent's ``after`` stage."""
    async def go():
        fed = Fed(tmp_path, device_s=0.02, speed=0.02)  # the parent runs ~1 s; the fragment is admitted at once
        await fed.start()
        await fed.tick(0)
        assert (await fed.submit(offered("r1")))["decision"]["route_id"] == "cqi_chain/E1/E1/cb"
        assert (await _event(fed, "E1", "r1", _append("r1")))["status"] == "applied"
        await fed.tick(1)  # r1.a admitted on the C-only leaf while r1 is still at the edge
        assert "r1.a" in fed.brokers["E1"].pipelines and "r1" not in fed.brokers["E1"].completed
        await fed.drain()
        assert fed.brokers["E1"].completed["r1.a"]["success"] is True
        done = _index(fed, "c", "/result", "r1", "smo_report")
        (w,) = {w for w in VM_OF_WORKER for e in fed.router.calls(w, "/execute") if e["pipeline_id"] == "r1.a"}
        assert _index(fed, w, "/execute", "r1.a", "smo_report_app") > done
        await fed.close()

    asyncio.run(go())


@pytest.mark.parametrize("parked", [True, False])
def test_append_of_a_failed_parent_fails_without_dispatch(tmp_path, parked):
    """The parent's edge segment fails (no E1 worker reachable): the fragment ends unsuccessfully, never dispatched,
    whether it reached the leaf before the parent failed (parked) or after."""
    async def go():
        fed = Fed(tmp_path, device_s=0.05)
        await fed.start()
        await fed.tick(0)
        await fed.submit(offered("r1"))
        assert (await _event(fed, "E1", "r1", _append("r1")))["status"] == "applied"
        fed.router.down |= {"w1a", "w1b"}
        if parked:
            await fed.tick(1)  # admitted and parked at C while r1's DU segment still runs
            assert "r1" not in fed.brokers["E1"].completed
            await fed.drain()
        else:
            await fed.drain()
            assert fed.brokers["E1"].completed["r1"]["success"] is False
            await fed.tick(1)
            await fed.drain()
        e1 = fed.brokers["E1"]
        if "r1.a" in e1.pipelines:  # admitted (C had room): it fails without running
            assert e1.completed["r1.a"]["success"] is False
        assert not [e for w in VM_OF_WORKER for e in fed.router.calls(w, "/execute") if e["pipeline_id"] == "r1.a"]
        assert not fed.brokers["C"].segs and not fed.brokers["C"]._waiting
        await fed.close()

    asyncio.run(go())
