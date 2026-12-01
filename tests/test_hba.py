"""O2: the CBRA plus hormone-based scheduler baseline (Wu and Schranz, IEEE TCC 14(1):76-91, 2026,
doi 10.1109/TCC.2026.3656609). Edge brokers are the paper's edge resource agents: they run the
consensus protocol with the continuous compensator (54)-(55) on their resource pools, release
hormone (70)-(74), and each request (one whole route, a "pod") starts at an edge drawn by (75) and
moves by (76) until an edge on its menu has room, under the same caps, menus and counts as every arm.
"""

import math

import numpy as np
import pytest

from src.market import hba
from tests.test_route_admission import CAP, TOPO, federation, offered


def batch(view, reqs):
    return type(view)(**{**view.__dict__, "bids": tuple(reqs)})


# ---------------------------------------------------------------- equations


def test_hormone_update_matches_paper_equation():
    """Hand-worked (70)-(74) on a line A - B - C with chi_AB = 1, chi_BC = 0.5 and two resources.

    (70) dHg = 0.6 (AR_cpu / r_cpu + AR_mem / r_mem) = [0.45, 0.30, 0.60]
    (71) dHd- = 0.1 dHg = [0.045, 0.030, 0.060]
    (72) A gets 1 / (1 + 0.5) of B's 0.030 = 0.020; B gets all of A's 0.045 and all of C's 0.060 = 0.105;
         C gets 0.5 / 1.5 of B's 0.030 = 0.010 (diffusion conserves hormone: 0.135 out, 0.135 in)
    (74) H = 0.8 H0 + dHg + dHd+ - dHd- with H0 = [1, 0.5, 0] -> [1.225, 0.775, 0.550]
    """
    chi = np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]], float)
    ar = np.array([[2, 1], [1, 1], [4, 0]], float)
    r = np.full((3, 2), 4.0)
    p = hba.HbaParams()
    h = hba.hormone_update(np.array([1.0, 0.5, 0.0]), ar, r, chi, p)
    assert h == pytest.approx([1.225, 0.775, 0.550])
    # (75) start probability proportional to H; (76) move probability proportional to chi^ac H^aH.
    assert hba.start_probs(h) == pytest.approx(h / h.sum())
    q = hba.move_probs(h, chi, 1, [0, 2], hba.HbaParams(alpha_c=2.0, alpha_h=1.0))
    w = np.array([1.0 ** 2 * 1.225, 0.5 ** 2 * 0.550])
    assert q == pytest.approx(w / w.sum())


def test_consensus_converges():
    p = hba.HbaParams()
    adj = np.array([[0, 1], [1, 0]], float)
    # One step of (2) with (31), (54), (55), d = 0: C_1 = -6, F_1 = -12 / 6.01, u_1 = 0.2 C_1 + 0.4 F_1.
    r1 = hba.cbra_step(np.array([[10.0], [4.0]]), adj, p, np.zeros((2, 1)))
    u1 = 0.2 * -6 + 0.4 * (2 * -6 / (6 + 0.01))
    assert r1[0, 0] == pytest.approx(10 + 0.01 * u1) and r1[1, 0] == pytest.approx(4 - 0.01 * u1)
    # Section V-A: five agents on a ring, r_i(0) as in the paper, kappa = 0.1, D = 5, eps = 0.01,
    # T = 0.01, disturbances bounded by d* = 2 (Theorem 3: the error enters a bounded set).
    ring = np.zeros((5, 5))
    for i in range(5):
        ring[i, (i + 1) % 5] = ring[(i + 1) % 5, i] = 1
    r0 = np.array([[16, 32], [20, 16], [32, 24], [24, 20], [28, 28]], float)
    pv = hba.HbaParams(kappa=0.1, D=5.0, d_star=2.0, max_cbra_steps=20000)
    r, steps = hba.cbra(r0, ring, pv, np.random.default_rng(1))
    spread0 = np.abs(r0 - r0.mean(0)).max()
    assert np.abs(r - r.mean(0)).max() < 0.05 * spread0
    # (55) is nonlinear, so sum_i F_i != 0 on a ring and the pool total drifts (here about 1.5 of 120 CPU
    # units); with D = 5 the compensator chatters at about 0.16 > eps_bar, so the step cap ends the loop.
    assert steps == pv.max_cbra_steps
    # With the Section V-B1 gains and no disturbance the loop stops when the average ||C_i|| reaches eps_bar.
    r, steps = hba.cbra(r0, ring, hba.HbaParams(d_star=0.0), np.random.default_rng(1))
    assert steps < hba.HbaParams().max_cbra_steps
    assert hba.avg_consensus_error(r, ring) <= hba.HbaParams().eps_bar
    # In the allocator: edge pools start at the VMs' capacities and reach consensus in the first epoch.
    hosts, view, _ = federation(cap={**CAP, "vm2": 1.3})
    alloc = hba.HbaAllocator(TOPO, {**CAP, "vm2": 1.3})
    alloc.allocate(batch(view, []))
    assert alloc.r[:, 0] == pytest.approx([1.0, 1.0], abs=0.02)
    assert alloc.last.cbra_steps > 0 and alloc.last.messages > 0


# ------------------------------------------------------------ restrictions


def test_respects_caps_capacity_and_deadlines():
    hosts, view, _ = federation()  # one cb and one eo slot per edge
    reqs = ([offered(f"s{i}", origin="E1", sovereign=True, value=50.0 + i) for i in range(3)]
            + [offered(f"f{i}", template="ran_entangled", origin="E2", value=10.0 + i) for i in range(3)]
            + [offered("late", template="ran_entangled", origin="E1", value=99.0, deadline_ms=100.0)])
    for seed in range(20):
        alloc = hba.HbaAllocator(TOPO, CAP, seed=seed)
        out = alloc.allocate(batch(view, reqs))
        assert set(out) == {r.req_id for r in reqs}
        assert all(out[f"s{i}"] is None or out[f"s{i}"].edge == "E1" for i in range(3))  # residency cap
        assert out["s0"] is not None  # the first sovereign request finds E1's cb slot free
        assert out["late"] is None and alloc.last.reasons["late"] == "deadline"
        used = {}
        for route in out.values():
            if route is not None:
                for b in route.blocks:
                    used[b] = used.get(b, 0) + 1
        assert all(n <= view.counts[b] for b, n in used.items())  # counts carry the per-VM capacity
        assert used[("E1", "eo")] + used[("E2", "eo")] == 2  # both eo slots go to the f requests
        assert alloc.last.reasons["s1"] == "sovereignty"  # E2's cb slot would have served it
    # GOV0 lifts the cap: some seed sends a sovereign request through E2.
    assert any(r is not None and r.edge == "E2" for seed in range(20)
               for k, r in hba.HbaAllocator(TOPO, CAP, seed=seed, gov0=True).allocate(batch(view, reqs)).items()
               if k.startswith("s"))


def test_pods_follow_hormone_and_move_to_neighbour():
    """(75): with E2's VM busy E1 releases more hormone, so more pods start there; a full start moves on."""
    cap = {**CAP, "vm1": 3.0, "vm2": 3.0}
    hosts, view, _ = federation(cap=cap)
    alloc = hba.HbaAllocator(TOPO, cap, seed=0)
    alloc.allocate(batch(view, []), residual_s={"vm1": 3.0, "vm2": 0.3})  # one epoch's hormone update
    assert alloc.H[0] > alloc.H[1] > 0
    starts = [0, 0]
    for seed in range(200):
        a = hba.HbaAllocator(TOPO, cap, seed=seed)
        a.H = alloc.H.copy()
        a.allocate(batch(view, [offered("x", template="ran_entangled")]))
        starts[TOPO_EDGES.index(a.last.paths["x"][0])] += 1
    share = alloc.H[0] / alloc.H.sum()
    assert abs(starts[0] / 200 - share) < 0.1
    # Movement: E1 has no eo slot left, so a pod starting at E1 moves to E2 and pays the E1-E2 link cost.
    view.counts[("E1", "eo")] = 0
    a = hba.HbaAllocator(TOPO, cap, seed=0)
    a.H = np.array([1.0, 0.0])
    out = a.allocate(batch(view, [offered("y", template="ran_entangled")]))
    assert out["y"].edge == "E2" and a.last.paths["y"] == ["E1", "E2"]
    assert a.last.cc == pytest.approx(0.004)


TOPO_EDGES = list(TOPO.edges)


# ------------------------------------------------------------ reservation


def test_runs_through_reserve_route():
    hosts, view, _ = federation()
    reqs = [offered("a", value=5.0, sovereign=True), offered("b", template="ran_entangled", origin="E2", value=3.0,
                                                               sovereign=True)]
    clr = hba.HbaAllocator(TOPO, CAP).clear(batch(view, reqs), hosts)
    by = {d.req_id: d for d in clr.decisions}
    assert by["a"].route_id == "cqi_chain/E1/E1/cb" and by["b"].route_id == "ran_entangled/E2/E2/eo"
    assert by["a"].stage_vms and by["a"].price_paid is None  # no prices in HBA
    assert "a" in hosts["E1"].live[("E1", "cb")] and "a" in hosts["C"].live[("C", "all")]
    assert hosts["E1"].budget[("E1", "cb")] == 0 and hosts["E2"].budget[("E2", "eo")] == 0
    assert not any(h._holds for h in hosts.values())
    assert clr.control_ms >= 0 and clr.messages > 0
    # C refuses (its count is spent): the pod's recheck fails at every edge and nothing leaks.
    hosts, view, _ = federation()
    hosts["C"].budget[("C", "all")] = 0
    clr = hba.HbaAllocator(TOPO, CAP).clear(batch(view, [offered("c")]), hosts)
    assert clr.decisions[0].route_id is None and clr.decisions[0].reject_reason == "capacity"
    assert clr.refusals == 2 and not any(h._holds for h in hosts.values())
    assert hosts["E1"].budget[("E1", "cb")] == 1 and hosts["E2"].budget[("E2", "cb")] == 1
    # The hormone update reads the hosts' residuals (committed work lowers the releasing VM's hormone).
    hosts, view, _ = federation(cap={**CAP, "vm1": 3.0, "vm2": 3.0})
    alloc = hba.HbaAllocator(TOPO, {**CAP, "vm1": 3.0, "vm2": 3.0})
    alloc.clear(batch(view, [offered(f"e{i}", origin="E1", sovereign=True) for i in range(3)]), hosts)
    assert alloc.H[0] < alloc.H[1]


def test_parameters_default_to_paper_values():
    p = hba.HbaParams()
    # Section V-B1: k_g = 0.6, k_d = 0.1, k_rho = 0.2; d* = 0.1, T = 0.01, kappa = 0.2, D = 0.4.
    assert (p.k_g, p.k_d, p.k_rho) == (0.6, 0.1, 0.2)
    assert (p.d_star, p.T, p.kappa, p.D) == (0.1, 0.01, 0.2, 0.4)
    assert p.eps == 0.01  # Section V-A2, threshold of (55)
    # Theorem conditions for NPS's two-edge graph (lambda_2 = lambda_Qe = 2): (5) kappa = gamma / lambda_Qe
    # with gamma in (0, 1), and (34) D >= sqrt(Qe) d*.
    assert 0 < p.kappa * 2 < 1 and p.D >= math.sqrt(2) * p.d_star
    assert hba.HbaAllocator(TOPO, CAP).params == p


def test_move_exponents_default_to_precursor_values():
    # Wu, Varzonova, Schranz, ICAART 2026 (doi 10.5220/0014318900004052), eq. (15): lambda = 2, gamma = 7.
    p = hba.HbaParams()
    assert (p.alpha_c, p.alpha_h) == (2.0, 7.0)


# ------------------------------------------------------------ distributed rounds (V4c: POST /hba/round)


def _threads(agents, run):
    import threading

    box, barrier, got = {}, threading.Barrier(len(agents)), {}

    def exchange_for(a):
        def exchange(key, msg):
            box[(key, a)] = msg
            barrier.wait()
            out = {b: box[(key, b)] for b in agents}
            barrier.wait()
            return out
        return exchange

    ts = [threading.Thread(target=lambda a=a: got.__setitem__(a, run(a, exchange_for(a)))) for a in agents]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    return got


def test_distributed_cbra_equals_central():
    """Each agent owns its pool row and exchanges it every step; with the shared consensus seed every agent ends
    with the central run's pools and step count."""
    p = hba.HbaParams()
    adj = np.ones((3, 3)) - np.eye(3)
    r0 = np.array([[3.0], [1.0], [2.2]])
    central, steps = hba.cbra(r0, adj, p, np.random.default_rng(4))
    assert steps > 1

    def run(i, exchange):
        return hba.cbra(r0, adj, p, np.random.default_rng(4), me=i,
                        exchange=lambda step, row: exchange(f"r{step}", row))

    got = _threads([0, 1, 2], run)
    for i in range(3):
        assert got[i][1] == steps and got[i][0] == pytest.approx(central)


def test_distributed_hormone_equals_central():
    """(70)-(74) from one message per agent (its release, diffusion shares and H) equal the central update."""
    chi = np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]], float)
    ar = np.array([[2.0], [1.0], [4.0]])
    r = np.full((3, 1), 4.0)
    h0 = np.array([1.0, 0.5, 0.0])
    p = hba.HbaParams()
    msgs = [hba.hormone_message(i, h0, ar[i], r[i], chi, p) for i in range(3)]
    assert hba.hormone_from_messages(msgs, p) == pytest.approx(hba.hormone_update(h0, ar, r, chi, p))


# ------------------------------------------------------------ per-epoch round cap (first 5GTN smoke)


def test_testbed_pools_need_more_rounds_than_one_epoch_holds():
    """The 5GTN pools (C_v = P* x Delta: vm1 6, vm2 14 thread-s) need about 277 CBRA steps to reach consensus. A
    distributed step is one synchronous E1-E2 round (24 rounds in 1.41 s in the smoke's traffic-E1.csv, tag 4), so the
    uncapped loop overran its epoch and timed out every epoch: HBA admitted 0 of 275."""
    adj = np.ones((2, 2)) - np.eye(2)
    _, steps = hba.cbra(np.array([[6.0], [14.0]]), adj, hba.HbaParams(), np.random.default_rng(1))
    assert steps > 200


def test_epoch_round_cap_carries_the_pools_over_to_consensus():
    """``epoch_cbra_steps`` bounds one epoch's CBRA rounds; the pools persist, so consensus arrives over epochs
    (then 0 rounds per epoch) and every epoch schedules its pods."""
    cap = {**CAP, "vm1": 6.0, "vm2": 14.0}
    hosts, view, _ = federation(cap=cap)
    alloc = hba.HbaAllocator(TOPO, cap, params=hba.HbaParams(epoch_cbra_steps=16))
    steps = []
    for _ in range(40):
        alloc.allocate(batch(view, [offered("a", template="ran_entangled", origin="E1")]))
        steps.append(alloc.last.cbra_steps)
    assert max(steps) == 16 and steps[-1] == 0
    assert alloc.r[:, 0] == pytest.approx([10.0, 10.0], abs=0.1)


def test_distributed_capped_rounds_keep_the_agents_in_lockstep():
    """With the cap both agents stop at the same step (the stop rule reads the shared rows), so no agent waits
    for a round its peer never sends."""
    p = hba.HbaParams(epoch_cbra_steps=7)
    adj = np.ones((2, 2)) - np.eye(2)
    r0 = np.array([[6.0], [14.0]])
    sent = {0: [], 1: []}

    def run(i, exchange):
        def ex(step, row):
            sent[i].append(step)
            return exchange(f"r{step}", row)
        return hba.cbra(r0, adj, p, np.random.default_rng(4), me=i, exchange=ex)

    got = _threads([0, 1], run)
    assert got[0][1] == got[1][1] == 7 and sent[0] == sent[1] == list(range(8))
    assert got[0][0] == pytest.approx(got[1][0])


def test_testbed_pools_reach_consensus_inside_the_full_runs_warm_up():
    """Full runs warm up 120 s = 60 epochs at Delta 2 s; at 16 rounds per epoch the 5GTN pools (P* 3 and 7) reach
    consensus in about 18 epochs (then 0 rounds per epoch)."""
    cap = {**CAP, "vm1": 3 * 2.0, "vm2": 7 * 2.0}
    _, view, _ = federation(cap=cap)
    alloc = hba.HbaAllocator(TOPO, cap, params=hba.HbaParams(epoch_cbra_steps=16))
    for k in range(60):
        alloc.allocate(batch(view, []))
        if alloc.last.cbra_steps == 0:
            break
    assert alloc.last.cbra_steps == 0 and k <= 25, k


def test_a_failed_round_unwinds_the_pods_it_committed():
    """A pod is committed before the epoch's hormone round ("h"); when that round times out the broker rejects the
    epoch's pods, so their commits must be unwound. They were not: E-S HBA K2M7 Delta 2 committed 15 C1 and 15 C2
    slots and 2-4 slots per edge in the first timed-out rounds, never launched or released them, every export was 0
    from then on and the run admitted 0 of 7593."""
    hosts, view, _ = federation()

    def exchange(key, msg):
        if key == "h":
            raise TimeoutError("/hba/round h: no message from ['E2']")
        return {"E1": msg, "E2": msg}

    alloc = hba.HbaAllocator(TOPO, CAP, consensus_seed=0)
    with pytest.raises(TimeoutError):
        alloc.clear(batch(view, [offered("a", sovereign=True)]), hosts, me="E1", exchange=exchange)
    assert not any("a" in s for h in hosts.values() for s in h.live.values())
    assert all(h.work.outstanding(v) == 0 for h in hosts.values() for v in h.vms)
    assert hosts["E1"].budget[("E1", "cb")] == 1


def test_distributed_epoch_sends_each_agents_own_hormone_message():
    """A distributed agent whose last pod of the epoch moved to (or started at) another edge still sends its OWN
    hormone message (70)-(72): every agent's message index is its own, so H after the round equals the central update
    from the same residuals."""
    hosts, view, _ = federation(cap={**CAP, "vm1": 3.0, "vm2": 3.0})
    view.counts[("E1", "eo")] = 0  # E1's pod moves on to E2
    reqs = {"E1": [offered("y", template="ran_entangled")], "E2": []}
    sent = {}
    real = hba.hormone_message

    def spy(i, *a):
        m = real(i, *a)
        sent[threading.current_thread().name] = (i, m)
        return m

    import threading
    hba.hormone_message = spy
    try:
        def run(me, exchange):
            threading.current_thread().name = me
            a = hba.HbaAllocator(TOPO, {**CAP, "vm1": 3.0, "vm2": 3.0}, seed=0)
            a.H = np.array([1.0, 0.0])
            serve = lambda req, r: None if r.edge == "E2" else "capacity"  # noqa: E731  E1 full: the pod moves on
            return a._epoch(batch(view, reqs[me]), serve, lambda r: True,
                            lambda res: {"vm1": 3.0, "vm2": 3.0}, me=me, exchange=exchange)
        _threads(["E1", "E2"], run)
    finally:
        hba.hormone_message = real
    assert {me: i for me, (i, _) in sent.items()} == {"E1": 0, "E2": 1}
