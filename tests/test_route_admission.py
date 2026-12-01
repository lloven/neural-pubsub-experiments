"""V5: priced route admission, one atomic two-phase Reserve/Commit across every domain on the route.

F-1: an epoch's budget per block is the tick-k count, decremented by every hold,
restored only when an uncommitted hold aborts, never raised by a completion.
N-2: menus and prices are fixed at the epoch snapshot. Each committed cloud
stage gets its VM when it enters O_v.
"""

from collections import defaultdict
from pathlib import Path

import dataclasses
import pytest

from src.broker import admission as adm
from src.market import export, pricing, routes
from src.workload.schedules import OfferedRequest
from tests.test_export import TPD, _table

TOPO = routes.load_topology(Path(__file__).resolve().parents[1] / "deploy" / "topology.yaml")
RTT = {frozenset({"E1", "C"}): 0.010, frozenset({"E2", "C"}): 0.020, frozenset({"E1", "E2"}): 0.004}
# vm1 = 0.7 thread-s: one cloud-bound (max recipe 0.284 s) and one edge-only (0.412 s) slot at E1.
CAP = {"vm1": 0.7, "vm2": 0.7, "vm3": 1.0, "vm4": 1.0}


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def offered(rid, template="cqi_chain", origin="E1", value=100.0, deadline_ms=1e6, sovereign=False):
    return OfferedRequest(rid, rid, 0.0, template, origin, sovereign, 1.5, value, deadline_ms)


def federation(cap=None, epoch=0, clock=None, rtt=None):
    cap = dict(CAP if cap is None else cap)
    table = _table()
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    clock = clock or Clock()
    hosts = {d: adm.DomainHost(d, TOPO, cap, table, rec, tokens_per_demand=TPD, now=clock, run_id="t")
             for d in ("E1", "E2", "C")}
    for h in hosts.values():
        h.tick(epoch)
    rtt = dict(RTT if rtt is None else rtt)
    return hosts, adm.epoch_view(hosts, TOPO, table, rtt, TPD), (table, rtt, clock)


def test_route_bought_as_one_item():
    hosts, view, _ = federation()
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    assert d.route_id == "cqi_chain/E1/E1/cb" and d.reject_reason is None
    assert hosts["E1"].budget[("E1", "cb")] == 0
    assert hosts["C"].budget[("C", "all")] == view.counts[("C", "all")] - 1
    assert not hosts["E1"]._holds and not hosts["C"]._holds  # every hold committed


def test_one_admission_covers_every_domain():
    hosts, view, _ = federation()
    c0, e2 = hosts["C"].budget[("C", "all")], dict(hosts["E2"].budget)
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    # One decision, one route, both domains committed: edge model stages at vm1, cloud stages in C.
    assert hosts["E1"].work.outstanding("vm1") == pytest.approx(0.284)
    assert hosts["C"].work.outstanding("vm3") + hosts["C"].work.outstanding("vm4") == pytest.approx(0.078)
    assert "r1" in hosts["E1"].live[("E1", "cb")] and "r1" in hosts["C"].live[("C", "all")]
    assert hosts["C"].budget[("C", "all")] == c0 - 1 and hosts["E2"].budget == e2
    # Refusal at C aborts the edge hold: no domain holds a slot of a rejected request.
    for i in range(hosts["C"].budget[("C", "all")]):
        assert hosts["C"].reserve(("C", "all"), f"x{i}", 0)[0] is not None
    _, d2 = hosts["E2"].admit(offered("r2", origin="E2", sovereign=True), view, hosts)
    assert d2.reject_reason == "capacity" and d2.route_id is None
    assert hosts["E2"].budget == e2 and "r2" not in hosts["E2"].live[("E2", "cb")]
    # An edge-only route never touches C.
    before = hosts["C"].budget[("C", "all")]
    _, d3 = hosts["E2"].admit(offered("r3", template="ran_entangled", origin="E2"), view, hosts)
    assert d3.route_id.endswith("/eo") and hosts["C"].budget[("C", "all")] == before


def test_route_price_is_sum_of_block_prices():
    hosts, view, _ = federation()
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    route = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), TOPO)[0]
    assert d.price_paid == pytest.approx(view.prices[("E1", "cb")] + view.prices[("C", "all")])
    assert d.price_paid == pytest.approx(pricing.route_price(route, view.prices))


def test_cheapest_admissible_route_chosen():
    hosts, view, _ = federation()
    view.prices[("E1", "cb")] = 50.0  # E2's route is cheaper now
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    assert d.route_id == "cqi_chain/E1/E2/cb"


def test_completion_does_not_raise_current_epoch_budget():
    hosts, view, _ = federation(cap={**CAP, "vm2": 0.0})  # E2 exports nothing: E1 is the only route
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    assert d.route_id is not None and hosts["E1"].budget[("E1", "cb")] == 0
    for h in (hosts["E1"], hosts["C"]):
        h.release("r1")  # the pipeline completed inside the epoch
    assert hosts["E1"].work.outstanding("vm1") == 0.0  # O_v freed at once for the next export
    assert hosts["E1"].budget[("E1", "cb")] == 0       # ... but the epoch budget stays spent
    _, d2 = hosts["E1"].admit(offered("r2"), view, hosts)
    assert d2.reject_reason == "capacity"
    for h in hosts.values():
        h.tick(1)
    _, d3 = hosts["E1"].admit(offered("r3"), adm.epoch_view(hosts, TOPO, _table(), RTT, TPD), hosts)
    assert d3.route_id == "cqi_chain/E1/E1/cb"


def test_uncommit_after_the_tick_does_not_raise_the_new_budget():
    """E-S HBA K2M7 Delta 2 seed-101: an HBA round that timed out at start(k + 2) unwound its tag-(k + 1) commits
    after the hosts had ticked k + 2; uncommit put the units back into the epoch-(k + 2) budget, whose export had
    already excluded that work, so the epoch admitted above its exported count (52 of 53 V-6 blocks). An unwind
    after the tick frees O_v for the next export only, as a release (F-1); within its own epoch it restores."""
    hosts, view, _ = federation(cap={v: 2 * c for v, c in CAP.items()})
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    assert d.route_id == "cqi_chain/E1/E1/cb"
    for h in hosts.values():
        h.tick(1)
    budget = {n: dict(h.budget) for n, h in hosts.items()}
    left = {n: dict(h._left) for n, h in hosts.items()}
    assert budget == {n: h.counts for n, h in hosts.items()}
    for h in hosts.values():
        h.uncommit("r1")
    assert {n: dict(h.budget) for n, h in hosts.items()} == budget  # the epoch-1 export stands
    assert {n: dict(h._left) for n, h in hosts.items()} == left
    assert all("r1" not in s for h in hosts.values() for s in h.live.values())  # O_v freed (next export)
    _, d3 = hosts["E1"].admit(offered("r3"), view := adm.epoch_view(hosts, TOPO, _table(), RTT, TPD), hosts)
    for h in hosts.values():  # within its own epoch an unwind still restores the units
        h.uncommit("r3")
    assert d3.route_id is not None and {n: dict(h.budget) for n, h in hosts.items()} == budget


def test_abort_of_uncommitted_hold_restores_budget():
    clock = Clock()
    hosts, view, _ = federation(clock=clock)
    e1 = hosts["E1"]
    hid, why = e1.reserve(("E1", "cb"), "h1", 0)
    assert why is None and e1.budget[("E1", "cb")] == 0
    e1.abort(hid)
    assert e1.budget[("E1", "cb")] == 1
    # A lapsed hold (lost coordinator) restores the budget after ttl.
    hid, _ = e1.reserve(("E1", "cb"), "h2", 0)
    clock.t += e1.ttl_s + 0.001
    assert e1.budget_of(("E1", "cb")) == 1 and e1.commit(hid, []) is None
    # A committed hold is not restored by an abort.
    hid, _ = e1.reserve(("E1", "cb"), "h3", 0)
    e1.commit(hid, [])
    e1.abort(hid)
    assert e1.budget_of(("E1", "cb")) == 0


def test_menu_fixed_at_epoch_snapshot():
    hosts, view, (table, rtt, _) = federation()
    req = offered("r1", deadline_ms=2000.0)
    arrival, d = hosts["E1"].admit(req, view, hosts)
    assert d.route_id is not None
    menu0 = [m.route_id for m in arrival.menu]
    assert menu0 == ["cqi_chain/E1/E1/cb", "cqi_chain/E1/E2/cb"]
    prices0 = dict(view.prices)
    # Live estimates move after the tick: s-hat x 100, an RTT spike, a host admission.
    for v in table:
        for k in table[v]:
            table[v][k] *= 100
    for k in rtt:
        rtt[k] = 5.0
    arrival2, d2 = hosts["E1"].admit(offered("r2", deadline_ms=2000.0), view, hosts)
    assert [m.route_id for m in arrival2.menu] == menu0 and view.prices == prices0
    assert d2.route_id is not None or d2.reject_reason == "capacity"
    # The next snapshot reads the new estimates: no route meets the deadline any more.
    for h in hosts.values():
        h.tick(1)
    view1 = adm.epoch_view(hosts, TOPO, table, rtt, TPD)
    arrival3, d3 = hosts["E1"].admit(offered("r3", deadline_ms=2000.0), view1, hosts)
    assert arrival3.menu == [] and d3.reject_reason == "deadline"


def test_reject_reasons_recorded():
    hosts, view, _ = federation(cap={**CAP, "vm2": 0.0})
    reasons = {}
    reasons["priced_out"] = hosts["E1"].admit(offered("p", value=0.0), view, hosts)[1]
    reasons["deadline"] = hosts["E1"].admit(offered("d", deadline_ms=1.0), view, hosts)[1]
    # Sovereign from E2: its own edge has no room, E1 has; the cap removed the only feasible route.
    reasons["residency"] = hosts["E2"].admit(offered("s", origin="E2", sovereign=True), view, hosts)[1]
    # Every route of E1's cloud-bound request crosses C; C silent past the stale-peer rule empties the menu.
    stale = dataclasses.replace(view, excluded=frozenset({"C"}))
    reasons["stale_peer"] = hosts["E1"].admit(offered("x"), stale, hosts)[1]
    for h in hosts.values():
        h.tick(1)  # the hosts moved on; the ingress still reserves under tag 0
    reasons["epoch_skew"] = hosts["E1"].admit(offered("k"), view, hosts)[1]
    zero, zview, _ = federation(cap={v: 0.0 for v in CAP})
    reasons["capacity"] = zero["E1"].admit(offered("c"), zview, zero)[1]
    for want, d in reasons.items():
        assert d.reject_reason == want and d.route_id is None and d.price_paid is None
    assert set(reasons) <= set(adm.REJECT_REASONS)
    # The taxonomy the paper states: also a Reserve lost in transport, an arrival of a skipped epoch, and an EXA
    # bid the clearing did not award (tests: test_domain_broker, test_exact_arm).
    assert set(adm.REJECT_REASONS) == set(reasons) | {"transport", "epoch_skipped", "not_awarded"}
    assert "sovereignty" not in adm.REJECT_REASONS
    # Nothing leaked: no live pipeline, no O_v, no hold anywhere.
    for h in list(hosts.values()) + list(zero.values()):
        assert not h._holds and not any(h.live.values())
        assert all(h.work.outstanding(v) == 0.0 for v in CAP)


def test_cloud_vm_assigned_at_commit():
    hosts, view, _ = federation(cap={**CAP, "vm3": 1.0, "vm4": 0.06})
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    dag = routes.TEMPLATES["cqi_chain"]()
    seg = routes.tier_segments(dag)
    # Every model stage on the route has a VM; DU (device) stages have none.
    assert set(d.stage_vms) == set(seg["edge"]) | set(seg["cloud"])
    assert {d.stage_vms[s] for s in seg["edge"]} == {"vm1"}
    assert {d.stage_vms[s] for s in seg["cloud"]} <= {"vm3", "vm4"}
    # The ledger agrees with the assignment, stage by stage.
    by_vm = defaultdict(float)
    for s in seg["cloud"]:
        by_vm[d.stage_vms[s]] += _table()[d.stage_vms[s]][export.stage_key(dag.get_stage(s), TPD)]
    for v in ("vm3", "vm4"):
        assert hosts["C"].work.outstanding(v) == pytest.approx(by_vm[v])
    # Worst fit: the VM with the larger residual takes the larger stage.
    assert d.stage_vms["nrt_aggregate"] == "vm3"


def test_tick_logs_cloud_count_budget_and_exact_flag():
    hosts, _, _ = federation()
    assert adm.CLOUD_COUNT_BUDGET_S == 0.15 and hosts["C"].count_budget_s == 0.15
    rec = hosts["C"].tick(1)
    assert rec.epoch == 1 and rec.export_exact == {("C", "all"): True}
    assert hosts["E1"].tick(1).export_exact == {("E1", "cb"): True, ("E1", "eo"): True}
    slow = adm.DomainHost("C", TOPO, CAP, _table(), export.block_recipes(TOPO, routes.TEMPLATES, TPD),
                          tokens_per_demand=TPD, count_budget_s=0.0)
    rec = slow.tick(0)
    assert rec.export_exact == {("C", "all"): False}
    assert rec.export[("C", "all")] == export.anyfit_floor(
        rec.residuals_s, export.block_recipes(TOPO, routes.TEMPLATES, TPD)[("C", "all")], _table())


def test_every_decision_logs_price_age():
    # Ruling after V8 (6): the age of the snapshot prices a decision used, so staleness splits by price age.
    clock = Clock()
    hosts, view, _ = federation(clock=clock)
    clock.t += 0.3
    _, ok = hosts["E1"].admit(offered("r1"), view, hosts)
    clock.t += 0.2
    _, late = hosts["E1"].admit(offered("r2", deadline_ms=1.0), view, hosts)
    assert ok.route_id is not None and ok.price_age_ms == pytest.approx(300.0)
    assert late.reject_reason == "deadline" and late.price_age_ms == pytest.approx(500.0)


def _off_origin(sovereign=True):
    """A request from E2 and the E1 route: off its origin edge, a cap violation if sovereign."""
    req = offered("s", origin="E2", sovereign=sovereign)
    route = routes.admissible_routes(req, TOPO, gov0=True)[0]
    assert route.edge == "E1"
    return req, route


def test_host_refuses_sovereignty_violation():
    # 15 gate item 4 (defence in depth): each host re-checks the caps on the route it is asked to hold.
    hosts, _, _ = federation()
    req, route = _off_origin()
    for b in route.blocks:
        h = hosts[b[0]]
        before = dict(h.budget)
        assert h.reserve(b, req.req_id, 0, request=req, route=route) == (None, "residency")
        assert h.budget == before and not h._holds
    assert adm.reserve_route(route, req.req_id, 0, hosts, {}, request=req) == (None, "residency")
    assert all(not h._holds and not any(h.live.values()) for h in hosts.values())
    # A non-sovereign request on the same route, and a sovereign one on its own edge, pass.
    ok, ok_route = _off_origin(sovereign=False)
    assert adm.reserve_route(ok_route, ok.req_id, 0, hosts, {}, request=ok)[1] is None
    own = routes.admissible_routes(req, TOPO)[0]
    assert own.edge == "E2" and adm.reserve_route(own, "s2", 0, hosts, {}, request=req)[1] is None


def test_gov0_disables_host_recheck():
    from src.market.ablation import Flags

    hosts, _, _ = federation()
    for h in hosts.values():
        h.flags = Flags(governance="off")
    req, route = _off_origin()
    vms, why = adm.reserve_route(route, req.req_id, 0, hosts, {}, request=req)
    assert why is None and req.req_id in hosts["E1"].live[("E1", "cb")]


# ------------------------------------------------------------ V4c binding addition: atomic across a tick


def test_tick_between_reserve_and_commit_keeps_the_hold():
    """A host that ticks between /v2/reserve and /v2/commit keeps the hold (it carries its epoch tag and the new
    epoch's budget is taken by it), so the route commits on every host."""
    hosts, view, _ = federation()
    c = hosts["C"]
    plain = c.commit

    def commit_after_tick(hid, stages):
        c.tick(1)
        return plain(hid, stages)

    c.commit = commit_after_tick
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    assert d.route_id == "cqi_chain/E1/E1/cb" and d.reject_reason is None
    assert "r1" in c.live[("C", "all")] and sum(c.work.outstanding(v) for v in c.vms) > 0
    assert c.budget[("C", "all")] == c.counts[("C", "all")] - 1  # the carried hold took a slot of epoch 1
    assert "r1" in hosts["E1"].live[("E1", "cb")] and not c._holds and not hosts["E1"]._holds


def test_carried_hold_aborted_restores_the_new_budget():
    hosts, _, _ = federation()
    c = hosts["C"]
    hid, _ = c.reserve(("C", "all"), "r1", 0)
    c.tick(1)
    assert c.alive(hid) and c._holds[hid].tag == 0 and c.budget[("C", "all")] == c.counts[("C", "all")] - 1
    c.abort(hid)
    assert c.budget[("C", "all")] == c.counts[("C", "all")]


@pytest.mark.parametrize("fail", ["none", "raise", "lost_reply"])
def test_failed_commit_unwinds_every_host(fail):
    """Commit is never partial: a host whose commit fails (lapsed hold, lost call) makes every host that already
    committed unwind it, with no residual O_v, live slot or hold anywhere, and a reason."""
    hosts, view, _ = federation()
    e1, c = hosts["E1"], hosts["C"]
    before = {d: dict(h.budget) for d, h in hosts.items()}

    plain = c.commit

    def broken(hid, stages):
        if fail == "lost_reply":  # the Commit takes effect at the host; its reply never comes back
            plain(hid, stages)
            raise RuntimeError("reply lost")
        if fail == "raise":
            raise RuntimeError("commit lost")
        return None

    c.commit = broken
    _, d = e1.admit(offered("r1"), view, hosts)
    assert d.route_id is None and d.reject_reason == "capacity"
    for h in hosts.values():
        assert all(h.work.outstanding(v) == 0 for v in h.vms) and not any("r1" in s for s in h.live.values())
    assert not e1._holds and e1.budget == before["E1"]
    assert not c._holds and c.budget == before["C"] and "r1" not in c._committed_in


def test_lapsed_hold_is_refused_at_commit_without_an_alive_check():
    """Commit refuses a lapsed hold itself, so the coordinator sends no separate Alive before committing."""
    hosts, view, _ = federation()
    for h in hosts.values():
        h.alive = lambda hid: pytest.fail("Alive round trip")
    hosts["C"].ttl_s = -1.0  # every C hold has lapsed by its Commit
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    assert d.route_id is None and d.reject_reason == "capacity"
    assert all(not any("r1" in s for s in h.live.values()) for h in hosts.values())


@pytest.mark.parametrize("allocator", ["DEPR", "DEPF"])
def test_posted_rule_decides_on_the_live_budget_and_overflows(allocator):
    """Model: the origin edge's route if its blocks still have budget, else one route at another edge with budget. The
    ingress reads its own blocks' live budget (not the tick count), so a request arriving after the origin block filled
    within the epoch overflows instead of being refused."""
    from src.market.allocators import PostedFirstFitAllocator, PostedRandomFitAllocator
    rule = PostedRandomFitAllocator() if allocator == "DEPR" else PostedFirstFitAllocator()
    hosts, view, _ = federation()
    assert view.counts[("E1", "cb")] == 1
    _, d1 = hosts["E1"].admit(offered("r1"), view, hosts, allocator=rule)
    assert d1.route_id == "cqi_chain/E1/E1/cb"
    _, d2 = hosts["E1"].admit(offered("r2"), view, hosts, allocator=rule)  # same tick view: E1 cb now spent
    assert d2.route_id == "cqi_chain/E1/E2/cb" and d2.reject_reason is None


def test_posted_rule_retries_after_a_peer_refusal():
    """A peer block the ingress believed open but another ingress has spent refuses the Reserve; the ingress drops that
    block from its view and chooses again among the remaining routes (here none: a capacity rejection, no hold left)."""
    from src.market.allocators import PostedRandomFitAllocator
    hosts, view, _ = federation()
    hosts["E1"].admit(offered("r1"), view, hosts, allocator=PostedRandomFitAllocator())  # E1 cb spent
    for i in range(hosts["E2"].budget[("E2", "cb")]):  # E2's own ingress spends E2 cb, unseen by E1's view
        assert hosts["E2"].reserve(("E2", "cb"), f"x{i}", 0)[0] is not None
    _, d = hosts["E1"].admit(offered("r2"), view, hosts, allocator=PostedRandomFitAllocator())
    assert d.route_id is None and d.reject_reason == "capacity"
    assert not any(x.req_id == "r2" for h in hosts.values() for x in h._holds.values())


def test_a_menu_emptied_by_a_stale_peer_is_stale_peer_not_deadline():
    """The stale-peer rule removes every route crossing a silent peer from the menu: the reject is ``stale_peer``;
    a menu no route of which meets the deadline stays ``deadline``."""
    from src.market.allocators import empty_menu_reason

    hosts, view, _ = federation()
    stale = dataclasses.replace(view, excluded=frozenset({"C"}))
    rs = routes.admissible_routes(offered("x"), TOPO)
    assert stale.menu(offered("x"), rs) == [] and empty_menu_reason(stale, offered("x"), rs) == "stale_peer"
    assert empty_menu_reason(stale, offered("d", deadline_ms=1.0), rs) == "deadline"
    assert hosts["E1"].admit(offered("x"), stale, hosts)[1].reject_reason == "stale_peer"
    assert hosts["E1"].admit(offered("d", deadline_ms=1.0), stale, hosts)[1].reject_reason == "deadline"
