"""The CBRA plus hormone-based scheduler baseline (O2; 09-e4 section 3 rank 2; 15 section 3.3).

Source. K. Wu and M. Schranz, "Consensus-Based Resource Allocation Strategy With Hormone-Based
Workload Scheduler in Edge-Fog-Cloud Continuum", IEEE TCC 14(1):76-91, 2026,
doi 10.1109/TCC.2026.3656609 (CC BY 4.0). Equation numbers below are the paper's.

Consensus layer (Sec. IV-A, Algorithm 1). Each edge resource agent i holds a pool r_i and updates
it by (2) r_i(t+1) = r_i(t) + T (d_i(t) + u_i(t)) with the continuous compensated protocol (54)
u_i = kappa C_i + D F_i(C_i), C_i = sum_j a_ij (r_j - r_i) (31), F_i = 2 C_i / (||C_i|| + eps) (55);
a_ij = 1 on a link (Sec. V-B1). Algorithm 2 lines 3-4 repeat it while the average consensus error
exceeds eps_bar.

Hormone scheduler (Sec. IV-B, after their ref. [26]). Generation (70) dHg_i = k_g sum_res AR_i / r_i,
diffusion (71) dHd-_i = k_d dHg_i, shared among i's neighbours in proportion to chi (inverse link
cost) (72), evaporation (73), combined in (74) H_i = (1 - k_rho) H_i + dHg_i + dHd+_i - dHd-_i once per
iteration (Algorithm 2 line 12). A pod starts at edge agent i with probability H_i / sum_k H_k (75);
if i lacks resources it moves to neighbour j with probability chi_ij^ac H_j^aH / sum (76) and
rechecks, until served. KPI: communication cost (78), the summed link costs of a pod's moves.

Parameters (``HbaParams``) default to the paper's: k_g 0.6, k_d 0.1, k_rho 0.2, d* 0.1, T 0.01,
kappa 0.2, D 0.4 (Sec. V-B1), eps 0.01 (Sec. V-A2).

NPS adaptation. Resource agents are the edge brokers, fully meshed (the federation overlay); a pod
is one request bought as one whole route (13 B-1), served at an edge iff its route there is on its
snapshot menu (tier routes, residency caps, deadline rule at measured service times) and has room:
the view's export counts, which carry each VM's thread-seconds capacity net of committed work, in
``allocate``; the authoritative ``reserve_route`` in ``clear``. One paper iteration is one epoch.
The pool r_i is one resource, the edge VM's thread-seconds C_v = P* x Delta; AR_i is its residual.

DEVIATIONS (the paper is silent or NPS has no counterpart; the simplest reading is taken):
1. One resource (thread-seconds), so (70) has one ratio term, not CPU plus MEM.
2. The consensus state r_i cannot move physical capacity between VMs; it enters only (70)'s
   denominator. Availability is always checked against real capacity (counts or Reserve).
3. C is not a resource agent of the hormone graph: no NPS route runs a pipeline at C alone, so
   pods never move there, and the paper's cloud is unlimited, so (70) is undefined for it. C's
   capacity enters through the availability check. A pod that no edge can serve is rejected
   (the paper's unlimited cloud would absorb it).
4. The average consensus error is mean_i ||C_i||: the vector mean of the C_i is identically 0 on
   an undirected graph. eps_bar (unstated) = eps; the loop is capped at ``max_cbra_steps`` because
   under disturbance the error only enters a bounded set (Theorem 3).
5. d_i(t) is drawn uniform per component in [-d*/sqrt(m), d*/sqrt(m)] (Assumption 1 bounds only
   its norm); seeded.
6. alpha_c, alpha_H are unstated in the TCC paper; the defaults alpha_c = 2, alpha_H = 7 are the values of the authors'
   precursor, Wu, Varzonova and Schranz, ICAART 2026 (doi 10.5220/0014318900004052), whose eq. (15) has the same
   move probability (eta^lambda H^gamma over the neighbours, lambda on the link term, gamma on the hormone term) and
   states "the weighting parameters are selected as lambda = 2 and gamma = 7" for the heavily loaded case. A pod moves only to unvisited neighbours on its menu, and is
   rejected when none is left (otherwise it can cycle among full agents forever). Where (75) or
   (76) has zero total weight the draw is uniform. H starts at 0 (Algorithm 2 "Initialization").
7. chi_ij = 1 / RTT minimum of the edge pair from the snapshot; an unprobed pair has no link.
8. Pods of one epoch are scheduled in arrival order against the hormone of the last update
   (one exchange per epoch, as every arm's snapshot rule).
9. ``epoch_cbra_steps`` caps one epoch's CBRA steps; the pools carry over, so Algorithm 2 lines 3-4 complete over
   several epochs (then take 0 steps). A distributed step is one synchronous round between the edge agents (about
   55 ms on 5GTN), and the testbed pools need about 277 steps: uncapped, the rounds overran the epoch, timed out,
   lost their progress and admitted nothing (first testbed smoke). The pools enter only (70) (DEVIATION 2), so pods
   are scheduled in every epoch either way. None (the default) is the paper's loop.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from src.market.allocators import EpochView, _no_room, empty_menu_reason
from src.market.cbba import _is_fragment
from src.market.export import residuals
from src.market.routes import TEMPLATES, Route, Topology, admissible_routes, tier_segments
from src.measurement.epoch_log import Decision


@dataclass(frozen=True)
class HbaParams:
    k_g: float = 0.6  # (70) release, Sec. V-B1
    k_d: float = 0.1  # (71) diffusion, Sec. V-B1
    k_rho: float = 0.2  # (73) evaporation, Sec. V-B1
    kappa: float = 0.2  # (54) consensus gain, Sec. V-B1
    D: float = 0.4  # (54) compensator gain, Sec. V-B1
    T: float = 0.01  # (2) time interval, Sec. V-B1
    d_star: float = 0.1  # Assumption 1 disturbance bound, Sec. V-B1
    eps: float = 0.01  # (55) threshold, Sec. V-A2
    eps_bar: float = 0.01  # Algorithm 2 line 3; unstated (DEVIATION 4)
    alpha_c: float = 2.0  # (76); unstated, precursor (15) lambda = 2 (DEVIATION 6)
    alpha_h: float = 7.0  # (76); unstated, precursor (15) gamma = 7 (DEVIATION 6)
    max_cbra_steps: int = 10_000  # DEVIATION 4
    epoch_cbra_steps: int | None = None  # DEVIATION 9


# ------------------------------------------------------------ consensus layer


def consensus_error(r: np.ndarray, adj: np.ndarray) -> np.ndarray:
    """(31) C_i = sum_j a_ij (r_j - r_i); rows are agents, columns resources."""
    return adj @ r - adj.sum(1)[:, None] * r


def avg_consensus_error(r: np.ndarray, adj: np.ndarray) -> float:
    return float(np.linalg.norm(consensus_error(r, adj), axis=1).mean())


def cbra_step(r: np.ndarray, adj: np.ndarray, p: HbaParams, d: np.ndarray) -> np.ndarray:
    """(2) with the continuous compensated protocol (54)-(55)."""
    c = consensus_error(r, adj)
    f = 2 * c / (np.linalg.norm(c, axis=1, keepdims=True) + p.eps)
    return r + p.T * (d + p.kappa * c + p.D * f)


def cbra(r: np.ndarray, adj: np.ndarray, p: HbaParams, rng: np.random.Generator, *, me: int | None = None,
         exchange=None) -> tuple[np.ndarray, int]:
    """Algorithm 2 lines 3-4: Algorithm 1 steps while the average consensus error exceeds eps_bar.

    The source (Wu and Schranz, TCC 14(1), p. 84, Algorithm 2) reads: "2 for t <- 1 to T_final do / 3 while
    ||C-bar|| > eps-bar do / 4 Apply the CBRA strategy in Algorithm 1;", and Sec. IV-C: "The CBRA strategy is
    implemented in the edge layer until ||C-bar|| is smaller than the threshold eps-bar." The disturbance d_i(t) enters
    only through (2), r_i(t+1) = r_i(t) + T (d_i(t) + u_i(t)), which Algorithm 1 line 10 applies ("Apply the consensus
    protocol (54)"). So the error is tested before any step, and once the pools are within eps_bar an iteration takes
    no step and draws no disturbance: the source defines no pool motion outside the CBRA loop.

    Distributed (``me`` and ``exchange``, the broker's ``POST /hba/round``): agent ``me`` owns row ``me``;
    ``exchange(step, row)`` sends it to every agent and returns {agent index: row} of that step (step 0 before
    the first update). Every agent then holds every row, so all take the same stopping decision; with a shared
    disturbance seed each agent's row follows the central run exactly.
    """
    def sync(step, r):
        if exchange is None:
            return r
        got = exchange(step, r[me].tolist())
        return np.array([got[i] for i in range(r.shape[0])], float)

    steps = 0
    bound = p.d_star / math.sqrt(r.shape[1])
    r = sync(0, r)
    cap = min(p.max_cbra_steps, p.epoch_cbra_steps or p.max_cbra_steps)
    while steps < cap and avg_consensus_error(r, adj) > p.eps_bar:
        r = cbra_step(r, adj, p, rng.uniform(-bound, bound, r.shape))
        steps += 1
        r = sync(steps, r)
    return r, steps


# ------------------------------------------------------------ hormone layer


def hormone_update(h: np.ndarray, ar: np.ndarray, r: np.ndarray, chi: np.ndarray, p: HbaParams) -> np.ndarray:
    """(70)-(74) on every agent; ``chi[i, j]`` is the inverse link cost, 0 without a link."""
    gen = p.k_g * (ar / r).sum(1)  # (70)
    out = p.k_d * gen  # (71)
    share = np.divide(chi, chi.sum(1, keepdims=True), out=np.zeros_like(chi), where=chi.sum(1, keepdims=True) > 0)
    received = share.T @ out  # (72): agent l sends chi_li / sum_{j in N_l} chi_jl of its dHd-
    return (1 - p.k_rho) * h + gen + received - out  # (73), (74)


def hormone_message(i: int, h: np.ndarray, ar_i: np.ndarray, r_i: np.ndarray, chi: np.ndarray, p: HbaParams) -> dict:
    """Agent i's part of (70)-(72): its release, its diffusion out and the share it sends each agent, and its H."""
    gen = float(p.k_g * (np.asarray(ar_i, float) / np.asarray(r_i, float)).sum())  # (70)
    out = p.k_d * gen  # (71)
    row = chi[i]
    share = out * row / row.sum() if row.sum() > 0 else np.zeros_like(row)  # (72), sender side
    return {"gen": gen, "out": out, "share": share.tolist(), "H": float(h[i])}


def hormone_from_messages(msgs: list[dict], p: HbaParams) -> np.ndarray:
    """(73)-(74) for every agent from every agent's ``hormone_message`` (agent order)."""
    received = np.sum([m["share"] for m in msgs], axis=0)
    return np.array([(1 - p.k_rho) * m["H"] + m["gen"] - m["out"] for m in msgs]) + received


def _norm(w: np.ndarray) -> np.ndarray:
    return w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))  # DEVIATION 6: uniform on zero weight


def start_probs(h: np.ndarray) -> np.ndarray:
    """(75) over the candidate edge agents."""
    return _norm(np.asarray(h, float))


def move_probs(h: np.ndarray, chi: np.ndarray, i: int, nbrs: list[int], p: HbaParams) -> np.ndarray:
    """(76) from agent i over ``nbrs``."""
    return _norm(np.array([chi[i, j] ** p.alpha_c * h[j] ** p.alpha_h for j in nbrs]))


# ---------------------------------------------------------------- allocator


@dataclass
class HbaResult:
    routes: dict  # req_id -> Route or None
    reasons: dict  # req_id -> reject reason
    paths: dict  # req_id -> edges visited, in order
    cc: float  # (78) summed link costs (RTT seconds) of every move this epoch
    cbra_steps: int
    messages: int  # r_j exchanges per CBRA step plus hormone diffusion, per directed link
    refusals: int = 0  # Reserves refused by a host
    stage_vms: dict = field(default_factory=dict)


@dataclass(frozen=True)
class HbaClearing:
    decisions: list[Decision]
    refusals: int
    cc: float
    cbra_steps: int
    control_ms: float  # wall time of the epoch's consensus and scheduling (in-process)
    messages: int


class HbaAllocator:
    """CBRA plus HBA over the epoch's requests in ``view.bids``; agents are the topology's edge brokers.

    State (pools ``r``, hormone ``H``, the disturbance and draw generator) persists across epochs.
    """

    priced = False

    def __init__(self, topology: Topology, capacity: Mapping[str, float], *, params: HbaParams = HbaParams(),
                 seed: int = 0, gov0: bool = False, fed0: bool = False, consensus_seed: int | None = None) -> None:
        """``consensus_seed``: the disturbance generator shared by every agent of a distributed run (``clear`` with
        ``me``); pods then draw from ``seed``, which differs per agent."""
        self.topology, self.params, self.gov0, self.fed0 = topology, params, gov0, fed0
        self.edges = list(topology.edges)
        self.vms = [topology.edges[e].vm for e in self.edges]
        n = len(self.edges)
        self.adj = np.ones((n, n)) - np.eye(n)  # fully meshed edge brokers, a_ij = 1
        self.capacity = {v: capacity[v] for v in self.vms}
        self.r = np.array([[self.capacity[v]] for v in self.vms], float)  # pools start at C_v
        self.H = np.zeros(n)
        self.rng = np.random.default_rng(seed)
        self.cbra_rng = None if consensus_seed is None else np.random.default_rng(consensus_seed)
        self.last: HbaResult | None = None

    def menu(self, view: EpochView, request, gov0: bool | None = None) -> list[Route]:
        gov0 = self.gov0 if gov0 is None else gov0
        if _is_fragment(request):  # an append: its one route (V12 ruling 4, as every arm)
            return view.menu(request, [request.route])
        return view.menu(request, admissible_routes(request, self.topology, gov0=gov0, fed0=self.fed0))

    def _chi(self, view: EpochView) -> np.ndarray:
        n = len(self.edges)
        chi = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                rtt = view.rtt_min_s.get(frozenset({self.edges[i], self.edges[j]}), math.inf)
                if i != j and 0 < rtt < math.inf:
                    chi[i, j] = 1 / rtt
        return chi

    def _edge_s(self, view: EpochView, edge: str, request) -> float:
        if _is_fragment(request):
            return sum(view.stage_s(edge, s) for s in request.stages) if request.route.domains[0] == edge else 0.0
        dag = TEMPLATES[request.template]()
        return sum(view.stage_s(edge, dag.get_stage(s)) for s in tier_segments(dag)["edge"])

    def _epoch(self, view: EpochView, serve, room, residual_after, me: str | None = None, exchange=None) -> HbaResult:
        """One iteration of Algorithm 2. ``serve(request, route)`` is the availability check (None or a reason);
        ``room(route)`` the same check without taking anything (for the reject reason);
        ``residual_after(result)`` gives each edge VM's AR after the epoch's pods, for (70).

        Distributed (``me``, ``exchange(key, msg) -> {agent: msg}``): CBRA rows per step ("r<step>"), then, after
        ``me``'s own pods, one hormone message per agent ("h"), which is also the epoch's barrier."""
        p = self.params
        chi = self._chi(view)
        if exchange is None:
            self.r, steps = cbra(self.r, self.adj, p, self.rng)
        else:
            mine = self.edges.index(me)  # this agent's index; the pod loop below reuses ``i`` for the pod's edge
            self.r, steps = cbra(self.r, self.adj, p, self.cbra_rng or self.rng, me=mine, exchange=lambda s, row: {
                self.edges.index(a): v for a, v in exchange(f"r{s}", row).items()})
        res = HbaResult({}, {}, {}, 0.0, steps, steps * int(self.adj.sum()))
        for req in view.bids:
            menu = self.menu(view, req)
            by_edge = {r.edge: r for r in menu}
            cand = [k for k, e in enumerate(self.edges) if e in by_edge]
            route = why = None
            if cand:
                i = cand[self.rng.choice(len(cand), p=start_probs(self.H[cand]))]
                path = [i]
                while (why := serve(req, by_edge[self.edges[i]])) is not None:
                    nbrs = [j for j in cand if j not in path and chi[i, j] > 0]
                    if not nbrs:
                        break
                    j = nbrs[self.rng.choice(len(nbrs), p=move_probs(self.H, chi, i, nbrs, p))]
                    res.cc += 1 / chi[i, j]
                    path.append(i := j)
                if why is None:
                    route = by_edge[self.edges[i]]
                res.paths[req.req_id] = [self.edges[k] for k in path]
            res.routes[req.req_id] = route
            if route is None:
                uncapped = self.menu(view, req, gov0=True)
                full = [req.route] if _is_fragment(req) else admissible_routes(req, self.topology, gov0=True,
                                                                                 fed0=self.fed0)
                res.reasons[req.req_id] = why if why not in (None, "capacity") else _no_room(
                    menu, uncapped, room, empty_menu_reason(view, req, full))
        left = residual_after(res)
        ar = np.array([[left.get(v, 0.0)] for v in self.vms], float)
        if exchange is None:
            self.H = hormone_update(self.H, ar, self.r, chi, p)
        else:
            got = exchange("h", hormone_message(mine, self.H, ar[mine], self.r[mine], chi, p))
            self.H = hormone_from_messages([got[e] for e in self.edges], p)
        res.messages += int((chi > 0).sum())
        self.last = res
        return res

    def allocate(self, view: EpochView, residual_s: Mapping[str, float] | None = None) -> dict[str, Route | None]:
        """The ``Allocator`` protocol: availability against the snapshot counts, no reservation.

        ``residual_s``: each edge VM's residual thread-seconds at the tick (default C_v); AR for (70) is it
        less the admitted pipelines' edge-tier service seconds."""
        used = Counter()

        def residual_after(res):
            left = dict(self.capacity if residual_s is None else residual_s)
            for req in view.bids:
                if (route := res.routes[req.req_id]) is not None:
                    vm = self.topology.edges[route.edge].vm
                    left[vm] = max(0.0, left[vm] - self._edge_s(view, route.edge, req))
            return left

        def room(route):
            return all(view.counts.get(b, 0) - used[b] > 0 for b in route.blocks)

        def serve(req, route):
            if room(route):
                used.update(route.blocks)
                return None
            return "capacity"

        return dict(self._epoch(view, serve, room, residual_after).routes)

    def clear(self, view: EpochView, hosts, *, me: str | None = None, exchange=None) -> HbaClearing:
        """The availability check is each domain's authoritative Reserve and Commit (``reserve_route``).

        Distributed (the domain broker): ``me`` is this edge agent and ``view.bids`` its own pods; ``hosts`` maps
        peers to proxies, so the reject reason reads the snapshot counts and AR is ``me``'s own residual."""
        from src.broker.admission import _route_stages, reserve_route, route_id, uncommit_route  # (cycle)

        vms, refusals, committed = {}, [0], {}

        def serve(req, route):
            frag = req if _is_fragment(req) else None
            got, fail = reserve_route(route, req.req_id, view.epoch, hosts, _route_stages(route, req, frag),
                                      frag.request if frag else req)
            if fail is None:
                vms[req.req_id], committed[req.req_id] = got, route
            else:
                refusals[0] += 1
            return fail

        def residual_after(res):  # each agent's own residual after the epoch's commits (local information)
            return {v: x for e in self.edges for v, x in residuals(hosts[e].capacity, hosts[e].work).items()}

        if me is not None:
            def residual_after(res):  # noqa: F811 (only my own residual is local information)
                return residuals(hosts[me].capacity, hosts[me].work)

            def room(r):
                return all(view.counts.get(b, 0) > 0 for b in r.blocks)
        else:
            def room(r):
                return all(hosts[b[0]].budget_of(b) > 0 for b in r.blocks)
        ts = time.perf_counter()
        try:
            res = self._epoch(view, serve, room, residual_after, me=me, exchange=exchange)
        except Exception:  # a failed round (the hormone round follows the pods): the epoch admits none of them
            for rid, route in committed.items():
                uncommit_route(route, rid, hosts)
            raise
        control = time.perf_counter() - ts
        res.refusals, res.stage_vms = refusals[0], vms
        decisions = [Decision(r.req_id, route_id(res.routes[r.req_id]), None, None, None, vms[r.req_id])
                     if res.routes[r.req_id] is not None else
                     Decision(r.req_id, None, None, None, res.reasons[r.req_id]) for r in view.bids]
        return HbaClearing(decisions, refusals[0], res.cc, res.cbra_steps, 1000 * control, res.messages)
