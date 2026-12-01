"""SL on the v2 DomainBroker (V10s ruling 3; 15 section 3.3; 13 I-4): the ablation of the route-item factor.

SL differs from DEP only in item granularity: each model stage is an item, priced at its host domain's posted
price for its stage type (unit cost x g(u), u = committed / capacity thread-seconds at the tick), exported with
the domain's residual thread-seconds and RTT minima in the same per-epoch Export (so staleness is DEP's). The
origin buys every stage of a pipeline atomically (two-phase, as DEP's route), each stage at the tier domain
minimising posted price plus hand-off RTT; the value test is DEP's (value covers the summed stage prices); the
deadline test is the zero-queue critical path at the tick estimates plus the hand-off RTT minima. Stages of one
pipeline may run at both edges (a crossing placement), which is why SL is outside the proved region: every record
says ``outside_proved_region: true`` and no record carries a clearing-price field.
"""

import asyncio
import csv
import dataclasses

import pytest

from src.broker import admission as adm
from src.market import routes
from src.market import stage_level as sl
from src.market.ablation import Flags
from src.market.export import residuals, stage_key
from src.market.pricing import block_price
from src.measurement.epoch_log import read_run
from tests.federation_http import URL, VM_OF_WORKER, Fed, drive, offered
from tests.test_export import TPD, _table
from tests.test_route_admission import CAP, RTT, TOPO, Clock

SL = Flags(arm="SL2")  # ARM=SL2: the v2 stage-level arm; ARM=SL is the development-only v1 path


def test_arm_names():
    assert SL.sl and Flags.from_env({"ARM": "SL2"}).sl
    with pytest.raises(ValueError):
        Flags(arm="SL")  # the v1-path SL is not a v2 switch: refused, never run as DEP


@pytest.fixture(autouse=True)
def _current_loop_after():
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


def _no_clearing(obj):
    if isinstance(obj, dict):
        return all("clearing" not in str(k) and _no_clearing(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_no_clearing(v) for v in obj)
    return True


def _model_stages(tier):
    return [s for f in routes.TEMPLATES.values() for sid in routes.tier_segments(f())[tier]
            if routes.stage_class(s := f().get_stage(sid)) == "model"]


def _hosts(cap=None, table=None):
    table = table or _table()
    hosts = {d: adm.DomainHost(d, TOPO, dict(cap or CAP), table, {}, tokens_per_demand=TPD, now=Clock(), flags=SL)
             for d in ("E1", "E2", "C")}
    for h in hosts.values():
        h.tick(0)
    return hosts, table


# ------------------------------------------------------------------ prices


def test_stage_type_prices_per_domain():
    table = _table()
    for d, tier in (("E1", "edge"), ("C", "cloud")):
        vms = (TOPO.edges[d].vm,) if d in TOPO.edges else TOPO.clouds[d].vms
        p0 = sl.stage_type_prices(d, TOPO, table, TPD, used_s=0.0, full_s=1.0)
        types = {s.stage_type for s in _model_stages(tier)}
        assert set(p0) == types  # one posted price per model stage type of the domain's tier
        for t in types:
            keys = {stage_key(s, TPD) for s in _model_stages(tier) if s.stage_type == t}
            unit = max(sum(table[v][k] for k in keys) / len(keys) for v in vms)  # mean size, slowest VM
            assert p0[t] == pytest.approx(unit)
        p = sl.stage_type_prices(d, TOPO, table, TPD, used_s=0.5, full_s=1.0, onset=0.0)
        assert p == pytest.approx({t: block_price(x, 0.5, 1.0) for t, x in p0.items()})  # g(u) = 2 at u = 1/2


def test_host_tick_posts_stage_prices_and_no_block_export():
    hosts, table = _hosts()
    rec = hosts["E1"].tick(1)
    assert rec.outside_proved_region is True and rec.export == {} and rec.prices == {}
    assert rec.stage_type_posted_price == pytest.approx(sl.stage_type_prices("E1", TOPO, table, TPD, 0.0, CAP["vm1"]))
    assert rec.residuals_s == {"vm1": CAP["vm1"]} and hosts["E1"].budget_s == {"vm1": CAP["vm1"]}
    assert _no_clearing({k: v for k, v in dataclasses.asdict(rec).items()})


# ------------------------------------------------------------------ host: stage items, two phase


def test_reserve_stages_holds_thread_seconds_and_commits_its_placement():
    hosts, table = _hosts()
    c = hosts["C"]
    dag = routes.TEMPLATES["cqi_chain"]()
    cloud = [dag.get_stage(s) for s in routes.tier_segments(dag)["cloud"]]
    need = {v: sum(table[v][stage_key(s, TPD)] for s in cloud if routes.stage_class(s) == "model") for v in c.vms}
    assert c.reserve_stages(cloud, "r1", 7)[1] == "epoch_skew"
    hid, why = c.reserve_stages(cloud, "r1", 0)
    assert why is None and need["vm3"] == need["vm4"]  # one table for both cloud VMs
    assert sum(c.budget_s.values()) == pytest.approx(CAP["vm3"] + CAP["vm4"] - need["vm3"])
    c.abort(hid)
    assert c.budget_s == {"vm3": CAP["vm3"], "vm4": CAP["vm4"]}  # abort restores the held seconds
    hid, _ = c.reserve_stages(cloud, "r1", 0)
    vms = c.commit(hid, cloud)
    assert set(vms) == {s.id for s in cloud if routes.stage_class(s) == "model"}
    assert sum(c.work.outstanding(v) for v in c.vms) == pytest.approx(
        sum(table[vms[s.id]][stage_key(s, TPD)] for s in cloud if s.id in vms))
    # A stage set that fits no VM's budget is refused and holds nothing.
    big = [dataclasses.replace(cloud[-1], id=f"x{i}") for i in range(200)]
    before = dict(c.budget_s)
    assert c.reserve_stages(big, "r2", 0) == (None, "capacity") and c.budget_s == before
    # The residency cap is re-checked at an edge host: a sovereign E2 request's stages are refused at E1.
    e1 = hosts["E1"]
    edge = [dag.get_stage(s) for s in routes.tier_segments(dag)["edge"]]
    assert e1.reserve_stages(edge, "r3", 0, request=offered("r3", origin="E2", sovereign=True))[1] == "sovereignty"


# ------------------------------------------------------------------ the origin's plan


def _view(hosts, table):
    return adm.epoch_view(hosts, TOPO, table, RTT, TPD)


def _plan(req, hosts, table, gov0=False):
    prices = {d: h.stage_prices for d, h in hosts.items()}
    budget = {v: s for h in hosts.values() for v, s in h.residual_at_tick.items()}
    return sl.plan(req, _view(hosts, table), prices, budget, table, TOPO, gov0=gov0)


def test_plan_buys_each_stage_where_its_type_is_cheap():
    table = _table(speed={"vm1": 1.0, "vm2": 1.0})
    # predict is three times slower on vm1: E2's posted predict price is lower by more than the hand-off.
    for k in table["vm1"]:
        if k[0] == "predict":
            table["vm1"][k] *= 3
    hosts, _ = _hosts(cap={"vm1": 5.0, "vm2": 5.0, "vm3": 5.0, "vm4": 5.0}, table=table)
    req = offered("x", origin="E1", value=100.0)
    p = _plan(req, hosts, table)
    assert p.reason is None
    dag = routes.TEMPLATES["cqi_chain"]()
    doms = {dag.get_stage(s).stage_type: p.stage_domain[s] for s in routes.tier_segments(dag)["edge"]
            if routes.stage_class(dag.get_stage(s)) == "model"}
    assert doms["predict"] == "E2" and "E1" in doms.values()  # a crossing placement: both edges
    assert all(p.stage_domain[s] == "C" for s in routes.tier_segments(dag)["cloud"])
    assert all(p.stage_domain[s] == "local" for s in routes.tier_segments(dag)["local"])
    model = [s for s in dag.stages if routes.stage_class(dag.get_stage(s)) == "model"]
    assert p.price == pytest.approx(sum(hosts[p.stage_domain[s]].stage_prices[dag.get_stage(s).stage_type]
                                        for s in model))
    assert p.route_id.startswith("sl/cqi_chain/E1/")
    # A sovereign request keeps its edge stages at its origin; GOV0 lifts the cap.
    tagged = _plan(dataclasses.replace(req, sovereign=True), hosts, table)
    assert {tagged.stage_domain[s] for s in routes.tier_segments(dag)["edge"]} == {"E1"}
    assert "E2" in _plan(dataclasses.replace(req, sovereign=True), hosts, table, gov0=True).stage_domain.values()


def test_plan_value_deadline_and_capacity_tests():
    hosts, table = _hosts(cap={"vm1": 5.0, "vm2": 5.0, "vm3": 5.0, "vm4": 5.0})
    ok = _plan(offered("a", value=100.0), hosts, table)
    assert ok.reason is None
    assert _plan(offered("b", value=0.99 * ok.price), hosts, table).reason == "priced_out"  # a_tau covers the sum
    assert _plan(offered("c", deadline_ms=1.0), hosts, table).reason == "deadline"
    tiny, _ = _hosts(cap={"vm1": 0.001, "vm2": 0.001, "vm3": 5.0, "vm4": 5.0})
    assert _plan(offered("d"), tiny, table).reason == "capacity"
    # E2 has room, E1 none: a sovereign E1 request is capped out of the only room.
    capped, _ = _hosts(cap={"vm1": 0.001, "vm2": 5.0, "vm3": 5.0, "vm4": 5.0})
    assert _plan(offered("e", sovereign=True), capped, table).reason == "sovereignty"
    assert _plan(offered("f"), capped, table).reason is None


def test_depr_sl_buys_stage_items_in_deprs_origin_first_order():
    """DEPR-SL (ARM=SL2 with ALLOCATOR=posted_random_fit): DEPR's placement with stage items, so DEPR minus DEPR-SL
    varies only the item: every edge stage at the origin edge while it has room, never moved for a lower price;
    a stage the origin has no room for goes to an edge drawn among the others with room; DEP's value test."""
    from tests.test_ablation_switches import DEPR

    table = _table(speed={"vm1": 1.0, "vm2": 1.0})
    for k in table["vm1"]:
        if k[0] == "predict":
            table["vm1"][k] *= 3  # SL2 moves predict to E2 for its price (test above)
    hosts, _ = _hosts(cap={"vm1": 5.0, "vm2": 5.0, "vm3": 5.0, "vm4": 5.0}, table=table)
    req = offered("x", origin="E1", value=100.0)
    prices = {d: h.stage_prices for d, h in hosts.items()}
    budget = {v: s for h in hosts.values() for v, s in h.residual_at_tick.items()}
    view = _view(hosts, table)
    dag = routes.TEMPLATES["cqi_chain"]()
    edge = routes.tier_segments(dag)["edge"]
    p = sl.plan(req, view, prices, budget, table, TOPO, depr=True)
    assert p.reason is None and {p.stage_domain[s] for s in edge} == {"E1"}
    assert "E2" in {_plan(req, hosts, table).stage_domain[s] for s in edge}  # SL2 crosses here
    full = {**budget, "vm1": 0.0}  # the origin has no room: the only other edge with room
    q = sl.plan(req, view, prices, full, table, TOPO, depr=True)
    assert q.reason is None and {q.stage_domain[s] for s in edge if routes.stage_class(dag.get_stage(s)) == "model"} == {"E2"}
    assert sl.plan(dataclasses.replace(req, value=0.5 * p.price), view, prices, budget, table, TOPO,
                   depr=True).reason == "priced_out"
    from scripts import multi_vm_runner as m
    f = Flags.from_env(m.ARMS["DEPR-SL"])
    assert f.sl and f.depr and Flags.from_env(m.ARMS["DEPR-SPLIT0"]).split0 and DEPR.depr
    assert m.MATRIX_CONFIG["DEPR-SL"] == "DEPR-SL" and m.MATRIX_CONFIG["DEPR-SPLIT0"] == "DEPR-SPLIT0"


# ------------------------------------------------------------------ in process over HTTP


def test_sl_end_to_end_on_the_three_broker_harness(tmp_path):
    fed = Fed(tmp_path, flags=SL)
    offered_ = asyncio.run(drive(fed, epochs=12, per_epoch=6, seed=11))
    recs = read_run(tmp_path)
    for d in URL:
        lines = [r for r in recs if r.domain == d]
        assert [r.epoch for r in lines] == list(range(13))
        assert all(r.outside_proved_region is True and r.stage_type_posted_price for r in lines)
        assert all(r.export == {} and r.prices == {} for r in lines)
        assert all(_no_clearing(dataclasses.asdict(r)) for r in lines)
    decisions = [x for r in recs for x in r.decisions]
    assert sorted(x.req_id for x in decisions) == sorted(r.req_id for r in offered_)  # each decided once
    admitted = [x for x in decisions if x.route_id]
    assert 0 < len(admitted) < len(decisions)
    value = {r.req_id: r.value for r in offered_}
    origin = {r.req_id: r.origin for r in offered_}
    assert all(x.price_paid is not None and x.price_paid <= value[x.req_id] for x in admitted)
    assert all(x.peer_export_age_ms for x in decisions)  # staleness as DEP: decided on peers' Exports
    assert all(x.reject_reason in ("priced_out", "deadline", "capacity", "sovereignty", "epoch_skew")
               for x in decisions if not x.route_id)
    ran = {(e["pipeline_id"], e["stage_id"]): VM_OF_WORKER[w] for w in VM_OF_WORKER
           for e in fed.router.calls(w, "/execute")}
    for x in admitted:
        assert fed.brokers[origin[x.req_id]].completed[x.req_id]["success"] is True
        for sid, vm in x.stage_vms.items():
            assert ran[(x.req_id, sid)] == vm  # each model stage ran on the VM its host committed
    assert fed.brokers["E1"].peers["C"].stage_prices  # Exports carry the stage-type prices
    assert not any(b.segs or b.domain_host._holds for b in fed.brokers.values())
    with open(tmp_path / "stages-C.csv") as f:
        assert all(r["outside_proved_region"] == "True" for r in csv.DictReader(f))
