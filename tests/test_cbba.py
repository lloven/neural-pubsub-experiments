"""V12: the CBBA baseline (07b V12; 15 section 3.3). Renau, Ullah and Hart (IEEE NCA 2025,
doi 10.1109/NCA67271.2025.00020) adapt CBBA (Choi, Brunet and How, IEEE T-RO 25(4), 2009,
doi 10.1109/TRO.2009.2022423) to resource selection: providers bid on independent tasks, all-to-all
consensus. Here the agents are the edge brokers, the tasks the epoch's requests (each one route slice),
the score v_i (1 - l_e(bundle + i) / d_i) under the same caps, menus and counts as the posted arm.
"""

import itertools
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.market import cbba as cb
from src.market import routes
from tests.test_route_admission import TOPO, federation, offered

REF = Path(__file__).resolve().parent / "fixtures" / "renau2025_cbba"
BIG = {"vm1": 3.0, "vm2": 3.0, "vm3": 10.0, "vm4": 10.0}


def batch(view, reqs):
    return type(view)(**{**view.__dict__, "bids": tuple(reqs)})


def random_requests(rng, n):
    out = []
    for i in range(n):
        out.append(offered(f"r{i}", template=rng.choice(list(routes.TEMPLATES)), origin=rng.choice(["E1", "E2"]),
                           value=float(rng.randint(1, 10)), deadline_ms=rng.choice([600.0, 1500.0, 1e6]),
                           sovereign=rng.random() < 0.3))
    return out


def assert_conflict_free(res):
    owned = [t for b in res.bundles.values() for t in b]
    assert len(owned) == len(set(owned))  # no task in two bundles
    for t, a in res.winners.items():
        assert (a is None) == all(t not in b for b in res.bundles.values())
        assert a is None or t in res.bundles[a]


# ----------------------------------------------------------------- engine


def test_matches_known_small_instance():
    # Hand-run (two agents, bundles of two, scores fall by a per-agent step with bundle size):
    # round 1 A takes t1 (10) and t2 (6), B t1 (9) and t2 (6); consensus gives t1 and the t2 tie to A
    # (lower index); B loses its first item and releases its bundle. Round 2 B outbids A on t2 (7 > 6)
    # and adds t3 (5); A releases t2. Round 3 changes nothing.
    base = {"A": {"t1": 10, "t2": 8, "t3": 3}, "B": {"t1": 9, "t2": 7, "t3": 6}}
    step = {"A": 2, "B": 1}

    def score(a, bundle, t):
        return None if len(bundle) >= 2 else base[a][t] - step[a] * len(bundle)

    res = cb.cbba(["A", "B"], ["t1", "t2", "t3"], score, max_rounds=10)
    assert res.winners == {"t1": "A", "t2": "B", "t3": "B"}
    assert res.bids == {"t1": 10, "t2": 7, "t3": 5}
    assert res.converged and res.rounds == 3
    assert_conflict_free(res)
    # Release rule: A bids t1 (10) then t2 (8 - 3 = 5); B takes t1 (12). A's t2 bid assumed t1, so A
    # releases t2 with t1 and rebids it from an empty bundle at 8 (keeping it would leave the stale 5).
    tab = {("A", "t1"): 10, ("A", "t2"): 8, ("B", "t1"): 12}
    res = cb.cbba(["A", "B"], ["t1", "t2"],
                  lambda a, b, t: None if (a, t) not in tab or len(b) >= 2 else tab[a, t] - 3 * len(b))
    assert res.winners == {"t1": "B", "t2": "A"} and res.bids == {"t1": 12, "t2": 8} and res.rounds == 3


def _reference(instances, tmp_path):
    """The authors' cbba() (Zenodo 10.5281/zenodo.16681840, verbatim) on fixed bid tables, under python -I
    in a fresh directory; one interpreter for all instances (their module imports pandas)."""
    run = tmp_path / "ref"
    run.mkdir()
    shutil.copy(REF / "sw_cbba.py", run)
    (run / "sw_utilities.py").write_text("def is_available(requirement, ressource):\n"
                                         "    return ressource['cpu'] >= requirement[0]\n")
    script = tmp_path / "drive.py"
    script.write_text(
        "import json, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import sw_cbba\n"
        "out = []\n"
        "for bids, cap in json.loads(sys.argv[2]):\n"
        "    sw_cbba.Agent.compute_bid = lambda self, t, bids=bids: bids[self.id][t]\n"
        "    tasks = [dict(cpu=1, ram=0, storage=0, Location='None') for _ in bids[0]]\n"
        "    agents = [sw_cbba.Agent(i, dict(cpu=cap, ram=0, storage=0, Discount=0.0), tasks)\n"
        "              for i in range(len(bids))]\n"
        "    out.append(sw_cbba.cbba(agents))\n"
        "print(json.dumps(out))\n")
    res = subprocess.run([sys.executable, "-I", str(script), str(run), json.dumps(instances)],
                         cwd=run, capture_output=True, text=True, check=True)
    return [{int(k): (None if v == -1 else v) for k, v in w.items()} for w in json.loads(res.stdout)]


def test_matches_reference_on_small_instances(tmp_path):
    """Oracle: the authors' code, offline. It applies only where its rules and standard CBBA coincide:
    bundle-independent bids (theirs) and capacity that does not bind (their rebuild re-consumes the
    resources of retained tasks every round). Bids are distinct, so no tie-break is exercised."""
    rng = random.Random(12)
    instances = []
    for _ in range(25):
        n_a, n_t = rng.randint(2, 4), rng.randint(1, 6)
        vals = rng.sample(range(1, 100), n_a * n_t)
        instances.append(([vals[a * n_t:(a + 1) * n_t] for a in range(n_a)], n_t))
    for (bids, _), ref in zip(instances, _reference(instances, tmp_path)):
        res = cb.cbba(list(range(len(bids))), list(range(len(bids[0]))), lambda a, b, t: float(bids[a][t]),
                      max_rounds=20)
        assert res.converged and res.winners == ref


def test_converges_within_round_cap():
    hosts, view, _ = federation(cap=BIG)
    rng = random.Random(3)
    for _ in range(20):
        res = cb.CbbaAllocator(TOPO, max_rounds=8).run(batch(view, random_requests(rng, rng.randint(1, 14))))
        assert res.converged and res.rounds <= 8
        assert_conflict_free(res)
    # Truncated at one round: not converged, still one winner per task inside its winner's bundle.
    contested = [offered(f"r{i}", template="ran_entangled", origin=f"E{1 + i % 2}", value=10.0 - i) for i in range(4)]
    res = cb.CbbaAllocator(TOPO, max_rounds=1).run(batch(view, contested))
    assert res.rounds == 1 and not res.converged
    assert_conflict_free(res)


def test_converges_to_conflict_free_assignment():
    hosts, view, _ = federation(cap=BIG)
    rng = random.Random(4)
    for _ in range(30):
        reqs = random_requests(rng, rng.randint(0, 16))
        alloc = cb.CbbaAllocator(TOPO)
        out = alloc.allocate(batch(view, reqs))
        res = alloc.last
        assert res.converged
        assert_conflict_free(res)
        assert set(out) == {r.req_id for r in reqs}
        for r in reqs:
            route = out[r.req_id]
            assert (route is None) == (res.winners[r.req_id] is None)
            assert route is None or route.edge == res.winners[r.req_id]


# ------------------------------------------------------------------ score


def test_score_function_diminishing_marginal_gain():
    """Choi et al.'s DMG condition (c_ij(b) >= c_ij(b + b')), on which convergence and the 50% bound rest."""
    hosts, view, _ = federation(cap=BIG)
    alloc = cb.CbbaAllocator(TOPO)
    rng = random.Random(5)
    neg = lambda c: -float("inf") if c is None else c
    for _ in range(300):
        reqs = random_requests(rng, 7)
        i, rest = reqs[0], reqs[1:]
        small = tuple(rng.sample(rest, rng.randint(0, 3)))
        large = small + tuple(r for r in rest if r not in small and rng.random() < 0.5)
        for e in TOPO.edges:
            assert neg(alloc.score(view, e, small, i)) >= neg(alloc.score(view, e, large, i))
    # Strict where the bundle loads the agent's VM: one more pipeline ahead lowers the bid.
    r = offered("x", deadline_ms=2000.0)
    assert alloc.score(view, "E1", (offered("y"),), r) < alloc.score(view, "E1", (), r)


test_score_has_diminishing_marginal_gains = test_score_function_diminishing_marginal_gain  # 07b:197 name


def test_respects_sovereignty_caps_and_capacity():
    hosts, view, _ = federation()  # one cb and one eo slot per edge
    reqs = ([offered(f"s{i}", origin="E1", sovereign=True, value=50.0 + i) for i in range(3)]
            + [offered(f"f{i}", template="ran_entangled", origin="E2", value=10.0 + i) for i in range(3)]
            + [offered("late", template="ran_entangled", origin="E1", value=99.0, deadline_ms=100.0)])
    alloc = cb.CbbaAllocator(TOPO)
    out = alloc.allocate(batch(view, reqs))
    assert all(out[f"s{i}"] is None or out[f"s{i}"].edge == "E1" for i in range(3))  # residency cap
    assert out["s2"] is not None and out["s2"].edge == "E1"  # the highest sovereign bid wins E1's cb slot
    assert out["late"] is None  # no route meets 100 ms
    used = {}
    for route in out.values():
        if route is not None:
            used[route.blocks[0]] = used.get(route.blocks[0], 0) + 1
    assert all(n <= view.counts[b] for b, n in used.items())
    assert used == {("E1", "cb"): 1, ("E1", "eo"): 1, ("E2", "eo"): 1}
    # GOV0 lifts the cap: E2's cb slot then goes to a sovereign request from E1.
    out0 = cb.CbbaAllocator(TOPO, gov0=True).allocate(batch(view, reqs))
    assert any(out0[f"s{i}"] is not None and out0[f"s{i}"].edge == "E2" for i in range(3))


# ------------------------------------------------------------ reservation


def test_runs_through_reserve_route():
    hosts, view, _ = federation()
    reqs = [offered("a", value=5.0), offered("b", template="ran_entangled", origin="E2", value=3.0)]
    clr = cb.CbbaAllocator(TOPO).clear(batch(view, reqs), hosts)
    by = {d.req_id: d for d in clr.decisions}
    assert by["a"].route_id == "cqi_chain/E1/E1/cb" and by["b"].route_id == "ran_entangled/E2/E2/eo"
    assert by["a"].stage_vms and by["a"].price_paid is None  # no payments in CBBA
    assert "a" in hosts["E1"].live[("E1", "cb")] and "a" in hosts["C"].live[("C", "all")]
    assert hosts["E1"].budget[("E1", "cb")] == 0 and hosts["E2"].budget[("E2", "eo")] == 0
    assert not any(h._holds for h in hosts.values())
    assert clr.refusals == 0 and clr.converged and clr.control_ms >= 0 and clr.messages > 0


def test_cloud_refusal_returns_task_to_consensus():
    hosts, view, _ = federation()
    hosts["C"].budget[("C", "all")] = 1  # C has one slot left; CBBA does not see it (no shared constraint)
    reqs = [offered("a", value=9.0), offered("b", origin="E2", value=8.0)]
    clr = cb.CbbaAllocator(TOPO).clear(batch(view, reqs), hosts)
    by = {d.req_id: d for d in clr.decisions}
    assert by["a"].route_id == "cqi_chain/E1/E1/cb"
    # b won E2 in the first consensus, C refused it, the next consensus re-offered it with E2's route
    # excluded; E1's cb slot is taken, so it ends unassigned.
    assert clr.refusals == 1 and clr.passes == 2
    assert by["b"].route_id is None and by["b"].reject_reason == "capacity"
    assert hosts["E2"].budget[("E2", "cb")] == 1  # the edge hold was aborted
    assert not any(h._holds for h in hosts.values())


def test_clearing_reports_the_bid_score_of_its_committed_awards():
    """CBBA's native objective (Choi et al.: the summed scores of the assignment): the winning bids of the awards
    that reserved; a refused award's bid is not in it."""
    passes = []

    class Spy(cb.CbbaAllocator):
        def run(self, *a, **kw):
            passes.append(super().run(*a, **kw))
            return passes[-1]

    hosts, view, _ = federation()
    reqs = [offered("a", value=5.0), offered("b", template="ran_entangled", origin="E2", value=3.0)]
    clr = Spy(TOPO).clear(batch(view, reqs), hosts)
    assert len(passes) == 1 and clr.bid_score == pytest.approx(sum(passes[0].bids.values())) and clr.bid_score > 0
    passes.clear()
    hosts, view, _ = federation()
    hosts["C"].budget[("C", "all")] = 1  # b's award is refused (as test_cloud_refusal_returns_task_to_consensus)
    reqs = [offered("a", value=9.0), offered("b", origin="E2", value=8.0)]
    clr = Spy(TOPO).clear(batch(view, reqs), hosts)
    assert clr.refusals == 1 and clr.bid_score == pytest.approx(passes[0].bids["a"])


# ------------------------------------------------------------ distributed rounds (V4b: POST /cbba/round)


def test_distributed_consensus_equals_central():
    """One thread per agent, only its own bundle phase local, (y, z, bundle) exchanged all-to-all per round."""
    import threading

    rng = random.Random(5)
    agents, tasks = ["E1", "E2", "E3"], [f"t{i}" for i in range(9)]
    base = {(a, t): rng.uniform(1, 10) for a in agents for t in tasks}

    def score(a, bundle, t):  # diminishing marginal gains
        return base[(a, t)] / (1 + len(bundle)) if len(bundle) < 4 else None

    central = cb.cbba(agents, tasks, score)
    box, barrier, got = {}, threading.Barrier(len(agents)), {}

    def exchange_for(a):
        def exchange(r, msg):
            box[(r, a)] = msg
            barrier.wait()
            out = {b: box[(r, b)] for b in agents}
            barrier.wait()
            return out
        return exchange

    threads = [threading.Thread(target=lambda a=a: got.__setitem__(
        a, cb.cbba(agents, tasks, score, me=a, exchange=exchange_for(a)))) for a in agents]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert central.rounds > 1  # the instance needs consensus, not one bundle phase
    for a in agents:
        r = got[a]
        assert (r.winners, r.bundles, r.rounds, r.converged) == (central.winners, central.bundles, central.rounds,
                                                                  central.converged), a


# ------------------------------------------------------------ appends (V12 ruling 4: one-route fragment menus)


def test_fragment_task_bids_on_its_one_route_menu():
    import dataclasses

    from src.broker import admission as adm
    from src.workload.schedules import DynamicEvent

    hosts, view, _ = federation()
    dag = routes.TEMPLATES["cqi_chain"]()
    last = dag.get_stage("smo_report")
    new = dataclasses.replace(last, id="smo_report_app", metadata=dict(last.metadata))
    fr = dataclasses.replace(offered("p.a", value=5.0), parent_id="p")
    parent = next(r for r in routes.admissible_routes(offered("p"), TOPO) if r.edge == "E1")
    frag = adm.append_fragment(DynamicEvent("append", 0.0, stages=(new,), after=("smo_report",), fragment=fr),
                               parent, -1, TOPO)  # bid in epoch 0
    alloc = cb.CbbaAllocator(TOPO)
    assert alloc.menu(view, frag) == [frag.route]
    c0 = hosts["C"].budget[("C", "all")]
    clr = alloc.clear(batch(view, [frag, offered("b", template="ran_entangled", origin="E2", value=3.0)]), hosts)
    by = {d.req_id: d for d in clr.decisions}
    assert by["p.a"].route_id == "cqi_chain/E1/E1/frag" and set(by["p.a"].stage_vms) == {"smo_report_app"}
    assert alloc.last.winners["p.a"] == "E1"  # only the parent's edge agent holds the fragment's route
    assert hosts["C"].budget[("C", "all")] == c0 - 1 and "p.a" in hosts["C"].live[("C", "all")]
    assert by["b"].route_id == "ran_entangled/E2/E2/eo"


def test_a_failed_round_unwinds_the_awards_it_committed():
    """An agent reserves its awards before sharing the outcomes; when a later round times out the broker rejects the
    epoch's tasks, so the commits must be unwound (as HBA: tests/test_hba.py)."""
    hosts, view, _ = federation()

    def share(p, outcome):
        raise TimeoutError("/cbba/round p1/outcome: no message from ['E2']")

    alloc = cb.CbbaAllocator(TOPO)
    with pytest.raises(TimeoutError):
        alloc.clear(batch(view, [offered("a", sovereign=True)]), hosts, me="E1",
                    exchange=lambda p, r, m: {"E1": m, "E2": m}, share=share)
    assert not any("a" in s for h in hosts.values() for s in h.live.values())
    assert all(h.work.outstanding(v) == 0 for h in hosts.values() for v in h.vms)
    assert hosts["E1"].budget[("E1", "cb")] == 1


class _Slow:
    """A peer over HTTP: each Reserve costs a round trip; calls are served one at a time (thread-safe)."""

    def __init__(self, h, rtt_s=0.1):
        import threading

        self.h, self.rtt_s, self.lock = h, rtt_s, threading.Lock()

    def __getattr__(self, name):
        import time

        f = getattr(self.h, name)
        if not callable(f):
            return f

        def call(*a, **kw):
            if name == "reserve":
                time.sleep(self.rtt_s)
            with self.lock:
                return f(*a, **kw)
        return call


def test_awards_are_reserved_concurrently_with_the_serial_outcome():
    """The broker's hosts are thread-safe, so an agent reserves its awards at once (as EXA, 6dadc6c): one after
    another, every Reserve is an HTTP round trip and the loop grows with the awards. The consensus assignment is
    conflict-free within the edges' counts, so with room at the cloud the outcome is the serial one."""
    import time

    reqs = [offered(f"r{e}{t}", template=t, origin=e, value=5.0) for e in ("E1", "E2")
            for t in ("cqi_chain", "ran_entangled")]
    out = {}
    for conc in (False, True):
        hosts, view, _ = federation(cap=BIG)
        t0 = time.monotonic()
        clr = cb.CbbaAllocator(TOPO).clear(batch(view, reqs), {d: _Slow(h) for d, h in hosts.items()},
                                           concurrent_reserve=conc)
        out[conc] = (time.monotonic() - t0, [(d.req_id, d.route_id, d.reject_reason) for d in clr.decisions],
                     {d: {b: sorted(s) for b, s in h.live.items()} for d, h in hosts.items()})
        assert not any(h._holds for h in hosts.values())
    assert out[True][1:] == out[False][1:] and all(r is not None for _, r, _ in out[True][1])
    assert out[False][0] > 0.6 and out[True][0] < 0.4  # 4 awards x 2 Reserves at 0.1 s each, one after another


def test_a_concurrent_award_that_raises_leaves_no_commit():
    """A Reserve that raises (a lost peer) fails the clearing; the awards committed beside it are unwound."""
    hosts, view, _ = federation(cap=BIG)

    class Lost(_Slow):
        def __getattr__(self, name):
            if name == "reserve":
                def boom(*a, **kw):
                    raise TimeoutError("E2 reserve lost")
                return boom
            return super().__getattr__(name)

    wrapped = {d: (Lost(h, 0) if d == "E2" else _Slow(h, 0.05)) for d, h in hosts.items()}
    reqs = [offered("a", value=5.0), offered("b", template="ran_entangled", origin="E2", value=3.0)]
    with pytest.raises(TimeoutError):
        cb.CbbaAllocator(TOPO).clear(batch(view, reqs), wrapped, concurrent_reserve=True)
    assert not any(s for h in hosts.values() for s in h.live.values())
    assert all(h.work.outstanding(v) == 0 for h in hosts.values() for v in h.vms)


@pytest.mark.parametrize("b_ok", [True, False])
def test_an_award_off_this_agents_menu_neither_raises_nor_is_reserved(b_ok):
    """Each agent filters menus on its own snapshot (its own RTT estimates, its own stale peers), so another agent can
    win a task through a route this agent's menu lacks. E-C CBBA W0 rho 0.8 tight seed-110: E1's _route raised
    StopIteration on such an award after pass 1's consensus, asyncio cannot set StopIteration on the to_thread
    future, the await never returned and E1 never ticked again. Here E1's view excludes E2 (as a stale peer): E2
    claims b (its own) and c (E1's); E1 reserves only a, rejects c (its menu has no E2 route) and applies E2's
    outcome for b, an admission or a refusal."""
    import dataclasses

    hosts, view, _ = federation()
    reqs = [offered("a", value=5.0), offered("b", origin="E2", sovereign=True), offered("c", value=5.0)]
    view = dataclasses.replace(batch(view, reqs), excluded=frozenset({"E2"}))

    def e2(m):  # E2 claims b and c among the pass's tasks
        ts = [t for t in ("b", "c") if t in m[0]]
        return {t: 100.0 * (t in ts) for t in m[0]}, {t: "E2" if t in ts else None for t in m[0]}, ts

    clr = cb.CbbaAllocator(TOPO).clear(view, hosts, me="E1", exchange=lambda p, r, m: {"E1": m, "E2": e2(m)},
                                       share=lambda p, out: {**out, "b": ("E2", b_ok, None if b_ok else "capacity", {})})
    by = {d.req_id: d for d in clr.decisions}
    assert by["a"].route_id == "cqi_chain/E1/E1/cb"
    assert by["c"].route_id is None and by["c"].reject_reason == "capacity"
    assert not any(r in s for h in hosts.values() for s in h.live.values() for r in ("b", "c"))
