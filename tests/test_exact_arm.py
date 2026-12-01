"""V6: the exact arm (EXA). Welfare LP over the exposed region (integral by TU, 05b Q2 (a)),
agent-level VCG by Clarke re-solve, clearing prices from the LP duals (G-3), and the
clearer timing of N-3 and F-12: epoch-k bids clear at tick k+1 after at most
min(Delta / 4, 500 ms), awards reserve under tag k+1, menus count the batching wait.
"""

import asyncio
import functools
import itertools
import random

import pytest

from src.broker import admission as adm
from src.market import exact
from src.market.routes import Route
from tests.test_route_admission import CAP, TOPO, Clock, federation, offered

BLOCKS = [("E1", "cb"), ("E1", "eo"), ("E2", "cb"), ("E2", "eo"), ("C", "all")]


def _route(edge, kind, origin="E1"):
    blocks = ((edge, "cb"), ("C", "all")) if kind == "cb" else ((edge, "eo"),)
    return Route("t" + kind, origin, edge, kind, blocks)


def random_instance(rng, n, max_count=3, agents=None):
    """A random epoch over the V2 nested family: cloud-bound or edge-only, free or pinned to one edge."""
    counts = {b: rng.randint(0, max_count) for b in BLOCKS}
    bids = []
    for i in range(n):
        kind = rng.choice(["cb", "eo"])
        edges = rng.choice([["E1"], ["E2"], ["E1", "E2"]])
        agent = f"a{rng.randrange(agents)}" if agents else f"a{i}"
        bids.append(exact.Bid(f"r{i}", agent, float(rng.randint(1, 8)) / 2, tuple(_route(e, kind) for e in edges)))
    return bids, counts


def bruteforce(bids, counts):
    """Exact enumeration of one route or none per request (memoised on remaining counts)."""
    order = list(BLOCKS)

    @functools.lru_cache(maxsize=None)
    def best(i, left):
        if i == len(bids):
            return 0.0
        out = best(i + 1, left)
        for r in bids[i].routes:
            idx = [order.index(b) for b in r.blocks]
            if all(left[j] > 0 for j in idx):
                nl = tuple(c - (j in idx) for j, c in enumerate(left))
                out = max(out, bids[i].value + best(i + 1, nl))
        return out

    return best(0, tuple(counts[b] for b in order))


def utility(agent, true_values, bids, alloc, pay):
    return sum(true_values[b.req_id] for b in bids if b.agent_id == agent and alloc.routes[b.req_id]) - pay.get(agent, 0.0)


# --------------------------------------------------------------- solver


def test_lp_solution_integral_on_tu_instance():
    rng = random.Random(1)
    for _ in range(300):
        bids, counts = random_instance(rng, rng.randint(1, 12))
        a = exact.solve_welfare(bids, counts)
        assert a.integral and a.solver == "linprog"  # TU: HiGHS returns an integral vertex, no fallback
        used = {b: 0 for b in BLOCKS}
        for r in a.routes.values():
            for b in (r.blocks if r else ()):
                used[b] += 1
        assert all(used[b] <= counts[b] for b in BLOCKS)


def test_milp_fallback_on_fractional_instance():
    # A crossing (non-laminar) odd cycle is not TU: the LP gives 1.5 at x = 1/2, milp gives 1.
    bl = lambda *bs: Route("x", "E1", "E1", "cb", tuple((b, "all") for b in bs))
    bids = [exact.Bid("p", "p", 1.0, (bl("A", "B"),)), exact.Bid("q", "q", 1.0, (bl("B", "C"),)),
            exact.Bid("s", "s", 1.0, (bl("A", "C"),))]
    a = exact.solve_welfare(bids, {("A", "all"): 1, ("B", "all"): 1, ("C", "all"): 1})
    assert not a.integral and a.solver == "milp" and a.welfare == pytest.approx(1.0)


def test_matches_bruteforce_on_small_epochs():
    rng = random.Random(2)
    for _ in range(200):
        bids, counts = random_instance(rng, rng.randint(0, 12))
        assert exact.solve_welfare(bids, counts).welfare == pytest.approx(bruteforce(bids, counts))


def test_05b_counterexample_under_route_independent_values():
    # 05b Q2 (b) with K-3 values: b free over both edges worth 3, a pinned to E1 worth 2.5, edges 1 and 1, C 2:
    # the optimum serves both (5.5, b on E2), where origin-first host choice would block a.
    bids = [exact.Bid("b", "b", 3.0, (_route("E1", "cb"), _route("E2", "cb"))), exact.Bid("a", "a", 2.5, (_route("E1", "cb"),))]
    a = exact.solve_welfare(bids, {("E1", "cb"): 1, ("E2", "cb"): 1, ("C", "all"): 2, ("E1", "eo"): 0, ("E2", "eo"): 0})
    assert a.welfare == pytest.approx(5.5) and a.routes["b"].edge == "E2"


def test_05b_instance():
    # 05b Q2 concrete instance: LP = IP = 6; b on E2, a on E1, c edge-only on E2, d unserved; VCG b 1.5, a 1.5, c 0, d 0.
    counts = {("E1", "cb"): 1, ("E1", "eo"): 1, ("E2", "cb"): 1, ("E2", "eo"): 1, ("C", "all"): 2}
    bids = [exact.Bid("b", "b", 3.0, (_route("E1", "cb"), _route("E2", "cb"))),
            exact.Bid("a", "a", 2.0, (_route("E1", "cb"),)),
            exact.Bid("d", "d", 1.5, (_route("E2", "cb", "E2"),)),
            exact.Bid("c", "c", 1.0, (_route("E2", "eo", "E2"),))]
    a = exact.solve_welfare(bids, counts)
    assert a.welfare == pytest.approx(6.0)
    assert a.routes["b"].edge == "E2" and a.routes["a"].edge == "E1" and a.routes["c"].kind == "eo"
    assert a.routes["d"] is None
    pay = exact.vcg_payments(bids, counts, a)
    assert pay == pytest.approx({"b": 1.5, "a": 1.5, "c": 0.0, "d": 0.0})


# ----------------------------------------------------------- mechanism


def test_vcg_payments_nonnegative_and_ir():
    rng = random.Random(3)
    for _ in range(200):
        bids, counts = random_instance(rng, rng.randint(1, 10), agents=rng.choice([None, 4]))
        a = exact.solve_welfare(bids, counts)
        pay = exact.vcg_payments(bids, counts, a)
        values = {b.req_id: b.value for b in bids}
        for agent in {b.agent_id for b in bids}:
            assert pay[agent] >= -1e-9  # Clarke pivot: never pays the agent
            assert utility(agent, values, bids, a, pay) >= -1e-9  # IR at the truthful report
            if not any(a.routes[b.req_id] for b in bids if b.agent_id == agent):
                assert pay[agent] == pytest.approx(0.0)
        # weak budget balance: payments never exceed the winners' values
        assert sum(pay.values()) <= a.welfare + 1e-9


def test_dual_prices_clear():
    rng = random.Random(4)
    for _ in range(200):
        bids, counts = random_instance(rng, rng.randint(1, 12))
        a = exact.solve_welfare(bids, counts)
        p = exact.clearing_prices(bids, counts, a)
        price = lambda r: sum(p[b] for b in r.blocks)
        assert all(v >= -1e-9 for v in p.values())
        for bid in bids:
            surplus = {r: bid.value - price(r) for r in bid.routes}
            best = max([0.0, *surplus.values()])
            won = a.routes[bid.req_id]
            if won is not None:  # the winner's route is in its demand set at the reported prices
                assert surplus[won] == pytest.approx(best, abs=1e-7)
            else:  # a loser demands nothing at these prices
                assert best == pytest.approx(0.0, abs=1e-7)
        sold = {b: sum(1 for r in a.routes.values() if r and b in r.blocks) for b in BLOCKS}
        for b in BLOCKS:
            if sold[b] < counts[b]:
                assert p[b] == pytest.approx(exact.RESERVE, abs=1e-9)  # every unsold slot is at reserve


def test_truthful_report_is_best_on_small_instances():
    rng = random.Random(5)
    grid = [x / 2 for x in range(0, 11)]
    for _ in range(40):
        bids, counts = random_instance(rng, rng.randint(1, 6))
        truth = {b.req_id: b.value for b in bids}
        a = exact.solve_welfare(bids, counts)
        pay = exact.vcg_payments(bids, counts, a)
        for i, bid in enumerate(bids):
            honest = utility(bid.agent_id, truth, bids, a, pay)
            for v in grid:
                lie = [*bids[:i], exact.Bid(bid.req_id, bid.agent_id, v, bid.routes), *bids[i + 1:]]
                a2 = exact.solve_welfare(lie, counts)
                gain = utility(bid.agent_id, truth, lie, a2, exact.vcg_payments(lie, counts, a2)) - honest
                assert gain <= 1e-7, (bid, v, gain)
            for menu in itertools.combinations(bid.routes, 1) if len(bid.routes) > 1 else ():  # hide a route
                lie = [*bids[:i], exact.Bid(bid.req_id, bid.agent_id, bid.value, menu), *bids[i + 1:]]
                a2 = exact.solve_welfare(lie, counts)
                assert utility(bid.agent_id, truth, lie, a2, exact.vcg_payments(lie, counts, a2)) <= honest + 1e-7


# ------------------------------------------------------------ clearer timing


def test_wait_cap():
    assert adm.exa_wait_s(2.0) == 0.5 and adm.exa_wait_s(1.0) == 0.25 and adm.exa_wait_s(8.0) == 0.5


def _clear(held, hosts, clock, epoch, **kw):
    table, rtt = kw.pop("table"), kw.pop("rtt")
    return asyncio.run(adm.exact_clear(epoch, held, hosts, TOPO, table, rtt, tokens_per_demand=256.0,
                                       delta_s=2.0, now=clock, poll_s=0.001, **kw))


def test_awards_reserve_under_next_epoch_tag():
    hosts, _, (table, rtt, clock) = federation(epoch=4)
    ingress = adm.ExactIngress(lambda t: 4 if t < 1002.0 else 5)
    ingress.hold(offered("r1"), clock.t)
    ingress.hold(offered("r2", template="ran_entangled", origin="E2"), clock.t)
    held = ingress.take(4)
    assert [h.request.req_id for h in held] == ["r1", "r2"] and ingress.take(4) == []
    for h in hosts.values():
        h.tick(5)
    budget = {b: n for h in hosts.values() for b, n in h.budget.items()}
    out = _clear(held, hosts, clock, 4, table=table, rtt=rtt)
    assert out.epoch == 5 and out.ready == {"E1", "E2", "C"}
    d = {x.req_id: x for x in out.decisions}
    assert d["r1"].route_id is not None and d["r2"].route_id is not None
    assert d["r1"].vcg_payment is None and out.payments == pytest.approx({"r1": 0.0, "r2": 0.0})  # no competition
    # The awards consumed the epoch-(k+1) budgets: hosts stay authoritative under tag k + 1.
    after = {b: n for h in hosts.values() for b, n in h.budget.items()}
    taken = {b: budget[b] - after[b] for b in budget}
    assert sum(taken.values()) == 3  # r1 holds an E-cb slot and the C slot, r2 one E2-eo slot
    assert all(not h._holds for h in hosts.values())
    # A host still at epoch k refuses the k + 1 tag: the award is refused, never placed on a stale budget.
    hosts2, _, (table2, rtt2, clock2) = federation(epoch=4)
    for d_ in ("E1", "E2"):
        hosts2[d_].tick(5)
    out2 = _clear([adm.HeldArrival(offered("r3"), clock2.t, 4)], hosts2, clock2, 4, table=table2, rtt=rtt2,
                  wait_s=0.01)
    assert out2.ready == {"E1", "E2"}
    assert out2.decisions[0].route_id is None and hosts2["C"].budget == hosts2["C"].counts


def test_exa_waits_at_most_the_cap_for_late_exports():
    hosts, _, (table, rtt, clock) = federation(epoch=0)

    async def run():
        hosts["E1"].tick(1)
        hosts["E2"].tick(1)

        async def late():  # C ticks well inside the cap
            await asyncio.sleep(0.02)
            hosts["C"].tick(1)

        t = asyncio.create_task(late())
        ready = await adm.await_tick(hosts, 1, wait_s=0.5, poll_s=0.001)
        await t
        return ready

    assert asyncio.run(run()) == {"E1", "E2", "C"}
    import time

    t0 = time.monotonic()
    assert asyncio.run(adm.await_tick(hosts, 2, wait_s=0.05, poll_s=0.001)) == set()
    assert time.monotonic() - t0 < 0.3


def test_exa_menu_counts_batching_wait():
    hosts, view, (table, rtt, clock) = federation(epoch=0)
    req = offered("r1")
    lat = min(view.latency_ms(r, req) for r in view.menu(req, adm.admissible_routes(req, TOPO)))
    tight = offered("r1", deadline_ms=lat + 300.0)  # meets its deadline at arrival, not after 0.4 s of batching
    loose = offered("r2", deadline_ms=lat + 1000.0)
    held = [adm.HeldArrival(tight, clock.t, 0), adm.HeldArrival(loose, clock.t, 0)]
    clock.t += 0.4  # the clearer runs 0.4 s after the arrivals
    for h in hosts.values():
        h.tick(1)
    out = _clear(held, hosts, clock, 0, table=table, rtt=rtt)
    d = {x.req_id: x for x in out.decisions}
    a = {x.req_id: x for x in out.arrivals}
    assert d["r1"].route_id is None and d["r1"].reject_reason == "deadline" and a["r1"].menu == []
    assert a["r1"].deadline_ms == pytest.approx(lat - 100.0)  # remaining deadline, wait counted
    assert d["r2"].route_id is not None and a["r2"].deadline_ms == pytest.approx(lat + 600.0)


def test_exa_prices_and_record():
    hosts, _, (table, rtt, clock) = federation(epoch=0)
    held = [adm.HeldArrival(offered(f"r{i}", value=1.0 + i), clock.t, 0) for i in range(4)]
    for h in hosts.values():
        h.tick(1)
    out = _clear(held, hosts, clock, 0, table=table, rtt=rtt)
    won = [x for x in out.decisions if x.route_id]
    assert won and out.integral and out.solver == "linprog"
    assert set(out.prices) == {b for h in hosts.values() for b in h.counts}
    # VCG is per agent (ruling V6 (1)): the per-request fields stay empty, the record carries agent payments.
    assert all(x.price_paid is None and x.vcg_payment is None for x in out.decisions)
    assert set(out.payments) == {x.req_id for x in won}  # offered() sets agent_id = req_id
    rec = out.record("t", clock.t)
    assert rec.domain == "exa" and rec.epoch == 1 and rec.prices == out.prices and len(rec.decisions) == 4
    assert rec.vcg_payments == out.payments
    # Schema ruling V6 (3): solver, integrality, ready domains and the clearing time on the exa line.
    assert rec.integral is True and rec.solver == "linprog" and rec.ready == ["C", "E1", "E2"]
    assert rec.t_clear == out.t_clear


def test_exa_vcg_logged_once_per_multi_request_agent():
    hosts, _, (table, rtt, clock) = federation(epoch=0)
    reqs = [adm.dataclasses.replace(offered(f"r{i}", value=v), agent_id="A" if i < 2 else f"b{i}")
            for i, v in enumerate((10.0, 9.0, 2.0, 1.0))]
    held = [adm.HeldArrival(r, clock.t, 0) for r in reqs]
    for h in hosts.values():
        h.tick(1)
    out = _clear(held, hosts, clock, 0, table=table, rtt=rtt)
    won = {x.req_id for x in out.decisions if x.route_id}
    assert won == {"r0", "r1"}  # two binding slots, both to agent A
    assert out.payments == pytest.approx({"A": 3.0})  # Clarke at agent level: A displaces 2 + 1, paid once
    assert all(x.vcg_payment is None for x in out.decisions)


def test_exa_arrival_logs_original_and_remaining_deadline():
    hosts, _, (table, rtt, clock) = federation(epoch=0)
    req = offered("r1", deadline_ms=5000.0)
    held = [adm.HeldArrival(req, clock.t, 0)]
    clock.t += 0.4
    for h in hosts.values():
        h.tick(1)
    out = _clear(held, hosts, clock, 0, table=table, rtt=rtt)
    (a,) = out.arrivals
    assert a.deadline_orig_ms == pytest.approx(5000.0) and a.deadline_ms == pytest.approx(4600.0)


def test_exa_decisions_log_price_age():
    hosts, _, (table, rtt, clock) = federation(epoch=0)
    held = [adm.HeldArrival(offered("r1"), clock.t, 0), adm.HeldArrival(offered("r2", deadline_ms=1.0), clock.t, 0)]
    for h in hosts.values():
        h.tick(1)
    clock.t += 0.25  # the clearer solves 250 ms after the tick-(k+1) snapshot
    out = _clear(held, hosts, clock, 0, table=table, rtt=rtt)
    assert [d.price_age_ms for d in out.decisions] == pytest.approx([250.0, 250.0])


def test_exa_reserves_its_awards_concurrently():
    """The clearer reserves its awards at once, not one after another: each Reserve is an HTTP round trip
    (about 95 ms on the E-S host), so at 14 edges the serial loop over 20-38 awards ran 2-3.6 s, past the next tick
    (Reserves refused epoch_skew: V-1 W_EXA < W*(P) on 13 of 115 epochs at Delta 4, 141 of 230 at Delta 2), and
    every edge launched its awards only when the loop ended (no completion within the offered deadline)."""
    import threading
    import time

    hosts, _, (table, rtt, clock) = federation(epoch=0)

    class Slow:  # a peer over HTTP: one round trip per Reserve, served one at a time
        def __init__(self, h):
            self.h, self.lock = h, threading.Lock()

        def __getattr__(self, name):
            f = getattr(self.h, name)
            if not callable(f):
                return f

            def call(*a, **kw):
                if name == "reserve":
                    time.sleep(0.1)
                with self.lock:
                    return f(*a, **kw)
            return call

    held = [adm.HeldArrival(offered(f"r{e}{t}", template=t, origin=e), clock.t, 0)
            for e in ("E1", "E2") for t in ("cqi_chain", "ran_entangled")]
    for h in hosts.values():
        h.tick(1)
    t0 = time.monotonic()
    out = _clear(held, {d: Slow(h) for d, h in hosts.items()}, clock, 0, table=table, rtt=rtt,
                 concurrent_reserve=True)
    took = time.monotonic() - t0
    assert all(d.route_id is not None for d in out.decisions)  # 6 Reserves: 0.6 s one after another
    assert took < 0.4
    assert sum(h.work.outstanding(v) > 0 for h in hosts.values() for v in h.vms) >= 3  # every award committed


@pytest.mark.parametrize("concurrent", [False, True])
def test_a_reserve_that_raises_unwinds_the_awards_committed_beside_it(concurrent):
    """A lost peer's Reserve raises mid-clearing: the clearing fails and every award it had committed is unwound
    at every host on its route (as CBBA and HBA: fa175e1, 61cd4bd), never left committed and unlaunched."""
    hosts, _, (table, rtt, clock) = federation(epoch=0, cap={"vm1": 3.0, "vm2": 3.0, "vm3": 10.0, "vm4": 10.0})

    class Lost:
        def __init__(self, h):
            self.h = h

        def __getattr__(self, name):
            if name == "reserve":
                def boom(*a, **kw):
                    raise TimeoutError("C reserve lost")
                return boom
            return getattr(self.h, name)

    held = [adm.HeldArrival(offered("b", template="ran_entangled", origin="E2"), clock.t, 0),  # edge-only, E1/eo
            adm.HeldArrival(offered("a", origin="E1"), clock.t, 0)]  # E1/cb + C: C's Reserve is lost
    for h in hosts.values():
        h.tick(1)
    wrapped = {d: Lost(h) if d == "C" else h for d, h in hosts.items()}
    with pytest.raises(TimeoutError):
        _clear(held, wrapped, clock, 0, table=table, rtt=rtt, concurrent_reserve=concurrent)
    assert not any(s for h in hosts.values() for s in h.live.values())
    assert all(h.work.outstanding(v) == 0 for h in hosts.values() for v in h.vms)
    clock.t += hosts["E1"].ttl_s + 0.001  # a's E1 hold, taken before C's Reserve raised, lapses at its ttl
    assert all(h.budget_of(b) == h.counts[b] for h in hosts.values() for b in h.blocks)  # every unit back


# ------------------------------------------------------------ EXA-I: clearing interval I inside the window Delta


def test_exa_subs_are_the_sub_offsets_inside_the_epoch():
    """Sub j of epoch k clears at start(k) + j x I, j = 1..n-1, if its bid wait and the margin end inside the epoch."""
    assert adm.exa_subs(2.0, 0.5) == pytest.approx((0.5, 1.0, 1.5))
    assert adm.exa_subs(4.0, 1.0) == pytest.approx((1.0, 2.0, 3.0))
    assert adm.exa_subs(2.0, 1.0) == pytest.approx((1.0,))
    # the end-of-epoch guard: 0.75 + exa_wait_s(0.25) + 0.25 > 1, so sub 3 never runs
    assert adm.exa_subs(1.0, 0.25) == pytest.approx((0.25, 0.5))
    assert adm.exa_subs(2.0, 2.0) == () and adm.exa_subs(2.0, None) == ()  # I = Delta (or unset): the tick only
    for bad in (0.7, 0.0, -1.0, 3.0):  # not Delta / n for an integer n >= 1, or not positive
        with pytest.raises(ValueError):
            adm.exa_subs(2.0, bad)


def test_take_before_takes_the_epochs_plain_arrivals_before_the_instant():
    ingress = adm.ExactIngress(lambda t: 0 if t < 1002.0 else 1)
    frag = adm.Fragment(offered("f1"), None, None, (), 0)
    ingress.hold(offered("r1"), 1000.1)
    ingress.hold(offered("r2"), 1000.6)
    ingress.hold(offered("r3"), 1002.1)
    ingress._held.append(adm.HeldArrival(frag, 1000.1, 0))  # an append held for the tick, as _run_arm does
    assert [h.request.req_id for h in ingress.take_before(0, 1000.5)] == ["r1"]
    assert ingress.take_before(0, 1000.5) == []
    assert ingress.take_before(1, 1003.0)[0].request.req_id == "r3"
    assert [h.request.req_id for h in ingress.take(0)] == ["r2", "f1"]  # the fragment clears at the tick only


def test_exact_clear_sub_clears_the_remaining_units_under_its_own_tag():
    """A sub clearing of epoch k reserves under tag k against export - used; every attempted award is counted."""
    from collections import Counter

    hosts, _, (table, rtt, clock) = federation(epoch=3)
    export = {b: n for h in hosts.values() for b, n in h.counts.items()}
    used = Counter({("C", "all"): export[("C", "all")] + 5, ("E1", "eo"): 1})
    before = Counter(used)
    remaining = {b: max(0, n - used[b]) for b, n in export.items()}
    held = [adm.HeldArrival(offered("a"), clock.t, 3),  # cloud-bound: C has no units left
            adm.HeldArrival(offered("b", template="ran_entangled"), clock.t, 3)]  # edge-only on E1/eo
    out = _clear(held, hosts, clock, 3, table=table, rtt=rtt, tag=3, sub=2, used=used)
    assert out.epoch == 3 and out.sub == 2 and out.export == remaining and out.export[("C", "all")] == 0
    d = {x.req_id: x for x in out.decisions}
    assert d["a"].route_id is None and d["a"].reject_reason == "capacity"
    assert d["b"].route_id is not None
    assert used == before + Counter(route_of_id(d["b"].route_id))  # the award's units, on top of the ledger
    rec = out.record("t", 1234.5)
    assert (rec.epoch, rec.sub, rec.t_tick, rec.export) == (3, 2, 1234.5, remaining)


def route_of_id(route_id):
    from src.broker.domain_broker import route_of
    return route_of(route_id, TOPO).blocks


def test_exact_clear_without_tag_or_ledger_is_todays_tick_clearing():
    hosts, _, (table, rtt, clock) = federation(epoch=0)
    for h in hosts.values():
        h.tick(1)
    out = _clear([adm.HeldArrival(offered("r1"), clock.t, 0)], hosts, clock, 0, table=table, rtt=rtt)
    rec = out.record("t", clock.t)
    assert out.epoch == rec.epoch == 1 and rec.sub == 0
    assert rec.export == {b: n for h in hosts.values() for b, n in h.counts.items()}  # the tick export it cleared


def test_exa_logs_an_unawarded_bid_with_room_not_awarded_and_a_stale_menu_stale_peer():
    """An EXA bid whose menu had room but which the welfare solve did not award was not priced out by a posted
    price (EXA posts none): it is ``not_awarded``. A bid whose every route crosses a stale peer is ``stale_peer``."""
    hosts, _, (table, rtt, clock) = federation(cap={**CAP, "vm3": 0.1, "vm4": 0.0}, epoch=4)
    for h in hosts.values():
        h.tick(5)
    assert hosts["C"].counts[("C", "all")] == 1  # one cloud slot for two cloud-bound bids
    held = [adm.HeldArrival(offered("hi", value=100.0), clock.t, 4), adm.HeldArrival(offered("lo", value=1.0), clock.t, 4)]
    d = {x.req_id: x for x in _clear(held, hosts, clock, 4, table=table, rtt=rtt).decisions}
    assert d["hi"].route_id is not None and d["lo"].route_id is None and d["lo"].reject_reason == "not_awarded"
    hosts, _, (table, rtt, clock) = federation(epoch=4)
    for h in hosts.values():
        h.tick(5)
    out = _clear([adm.HeldArrival(offered("s"), clock.t, 4)], hosts, clock, 4, table=table, rtt=rtt,
                 excluded=frozenset({"C"}))
    assert out.decisions[0].reject_reason == "stale_peer"
