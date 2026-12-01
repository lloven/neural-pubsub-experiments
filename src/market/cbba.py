"""The CBBA baseline (07b V12; 15 section 3.3): consensus-based bundle auction over route items.

Source. Renau, Ullah and Hart, "Distributed Resource Selection for Self-Organising Cloud-Edge
Systems", IEEE NCA 2025, pp. 43-50, doi 10.1109/NCA67271.2025.00020 (code: Zenodo
10.5281/zenodo.16681840), adapt the Consensus-Based Bundle Algorithm of Choi, Brunet and How,
IEEE T-RO 25(4):912-926, 2009, doi 10.1109/TRO.2009.2022423, to resource selection: each
provider is an agent bidding on independent tasks, with all-to-all communication. Here the agents
are the edge brokers and the tasks are the epoch's requests; each request is ONE route slice
(13 B-1), so the tasks are independent and CBBA applies unchanged.

Bundle phase (Choi et al.): an agent adds, while it can, the task j maximising c_ij(b_i) among
those with c_ij > y_ij (it outbids the current winning bid); y_ij := c_ij, z_ij := i. Consensus:
every agent broadcasts (y, z, s) to every other agent once per round. Under all-to-all synchronous
exchange an agent's own claim is the freshest information about it (its stamp s is the current
round), so Choi's receiver rules reduce to: task j goes to the highest bid among the agents that
claim j themselves, ties to the lower agent index (Choi's convention; Renau et al.'s code breaks
ties by price discount, then higher id, and NPS has no discounts). An agent that lost item n of
its bundle releases n and every later item (their bids assumed n). The loop stops at the first
round that changes no bundle, or at ``max_rounds`` (the per-epoch cap); the consensus assignment
is conflict-free either way.

Score. Agent e bids for request i through its route r_ei on the request's snapshot menu (the
same ``admissible_routes`` caps and deadline test as the posted arm):
c_ei(b) = v_i (1 - l_e(b + i) / d_i), with l_e(b + i) the snapshot critical path of r_ei plus
the edge-tier service seconds of the pipelines already in b (and committed earlier in the
epoch) divided by ``parallelism``. l_e grows with b, so c has diminishing marginal gains (DMG),
the condition for CBBA's convergence and its 50% bound (Choi et al., Sec. IV). No bid where
l > d or where b already fills e's export count for r_ei's block kind.

Cloud. CBBA has no shared-resource constraint, so C's count enters only through C's
authoritative Reserve in ``reserve_route``. A refusal returns the task to a further consensus
pass with that (task, edge) pair excluded and the committed pipelines as pre-load; the passes
share the round cap and refusals are counted.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Callable, Hashable, Sequence

from src.market.allocators import EpochView, empty_menu_reason
from src.market.defaults import DEFAULT_MAX_ROUNDS
from src.market.routes import TEMPLATES, Route, Topology, admissible_routes, tier_segments
from src.measurement.epoch_log import Decision


def _is_fragment(task) -> bool:
    """An append's ``admission.Fragment`` (admission imports this module, so no isinstance)."""
    return hasattr(task, "parent_route")


@dataclass(frozen=True)
class CbbaResult:
    winners: dict  # task -> agent or None
    bids: dict  # task -> winning bid
    bundles: dict  # agent -> tuple of tasks, in insertion order
    rounds: int
    converged: bool
    messages: int  # (y, z, s) messages sent


def cbba(agents: Sequence[Hashable], tasks: Sequence[Hashable],
         score: Callable[[Hashable, tuple, Hashable], float | None], max_rounds: int = DEFAULT_MAX_ROUNDS, *,
         me: Hashable | None = None, exchange: Callable[[int, tuple], dict] | None = None) -> CbbaResult:
    """Synchronous CBBA, all-to-all. ``score(agent, bundle, task)``: marginal bid, None if the agent cannot take it.

    Distributed (``me`` and ``exchange``, the broker's ``POST /cbba/round``): only ``me``'s bundle
    phase runs here; ``exchange(round, (y, z, bundle))`` sends ``me``'s message to every agent and
    returns every agent's message of that round. Consensus and release then run on the same
    messages at every agent, so every agent holds the central run's state after each round. The
    bundle (ordered) rides along only so that every agent applies the same release and stopping test.
    """
    order = {a: k for k, a in enumerate(agents)}
    local = list(agents) if me is None else [me]
    y = {a: dict.fromkeys(tasks, 0.0) for a in agents}  # each agent's belief: winning bids
    z = {a: dict.fromkeys(tasks) for a in agents}  # and winners
    bundle = {a: [] for a in agents}
    rounds = messages = 0
    converged = not tasks
    while not converged and rounds < max_rounds:
        rounds += 1
        before = {a: list(b) for a, b in bundle.items()}
        for a in local:  # bundle phase
            while True:
                best, best_c = None, 0.0
                for t in tasks:
                    if t in bundle[a]:
                        continue
                    c = score(a, tuple(bundle[a]), t)
                    if c is not None and c > y[a][t] and c > best_c:
                        best, best_c = t, c
                if best is None:
                    break
                bundle[a].append(best)
                y[a][best], z[a][best] = best_c, a
        if exchange is None:
            msgs = {a: (dict(y[a]), dict(z[a]), rounds) for a in agents}  # (y, z, s) broadcast
        else:
            got = exchange(rounds, (dict(y[me]), dict(z[me]), list(bundle[me])))
            msgs = {a: (dict(got[a][0]), dict(got[a][1]), rounds) for a in agents}
            for a in agents:
                if a != me:
                    bundle[a] = list(got[a][2])
        messages += len(agents) * (len(agents) - 1)
        for t in tasks:  # consensus: highest self-claimed bid, ties to the lower index
            claims = [(msgs[a][0][t], -order[a], a) for a in agents if msgs[a][1][t] == a]
            yt, _, zt = max(claims, key=lambda c: c[:2]) if claims else (0.0, 0, None)
            for a in agents:
                y[a][t], z[a][t] = yt, zt
        for a in agents:  # release the first lost item and everything after it
            lost = next((n for n, t in enumerate(bundle[a]) if z[a][t] != a), None)
            if lost is not None:
                for t in bundle[a][lost:]:
                    if z[a][t] == a:
                        y[a][t], z[a][t] = 0.0, None
                bundle[a] = bundle[a][:lost]
        converged = bundle == before
    winners = {t: next((a for a in agents if t in bundle[a]), None) for t in tasks}
    bids = {t: y[winners[t]][t] for t in tasks if winners[t] is not None}
    return CbbaResult(winners, bids, {a: tuple(b) for a, b in bundle.items()}, rounds, converged, messages)


@dataclass(frozen=True)
class CbbaClearing:
    decisions: list[Decision]
    refusals: int  # Reserves refused by a host (C's count, which CBBA does not see)
    passes: int  # consensus passes (the first, plus one per batch of refusals)
    rounds: int
    converged: bool  # every pass converged inside the cap
    control_ms: float  # wall time of the consensus passes (control-plane latency, in-process)
    messages: int
    bid_score: float = 0.0  # CBBA's objective (Choi et al.): the summed winning bids of the awards that reserved


class CbbaAllocator:
    """CBBA over the epoch's requests in ``view.bids``; agents are the topology's edge brokers."""

    priced = False

    def __init__(self, topology: Topology, *, max_rounds: int = DEFAULT_MAX_ROUNDS, parallelism: float = 1.0,
                 gov0: bool = False, fed0: bool = False) -> None:
        # ponytail: the load term is a FIFO queue ahead of i over `parallelism` servers; tune it on development seeds
        self.topology, self.max_rounds, self.parallelism = topology, max_rounds, parallelism
        self.gov0, self.fed0 = gov0, fed0
        self.last: CbbaResult | None = None

    def menu(self, view: EpochView, request) -> list[Route]:
        if _is_fragment(request):  # an append: its one route, caps and switches do not change it (V12 ruling 4)
            return view.menu(request, [request.route])
        return view.menu(request, admissible_routes(request, self.topology, gov0=self.gov0, fed0=self.fed0))

    def edge_s(self, view: EpochView, edge: str, request) -> float:
        """Service seconds request i puts on ``edge``'s VM (its edge-tier stages; a fragment's, if its leaf is ``edge``)."""
        if _is_fragment(request):
            return sum(view.stage_s(edge, s) for s in request.stages) if request.route.domains[0] == edge else 0.0
        dag = TEMPLATES[request.template]()
        return sum(view.stage_s(edge, dag.get_stage(s)) for s in tier_segments(dag)["edge"])

    def score(self, view: EpochView, edge: str, bundle: tuple, request, *, preload_s: float = 0.0,
              used: Counter | None = None, menu: list[Route] | None = None) -> float | None:
        route = next((r for r in (self.menu(view, request) if menu is None else menu) if r.edge == edge), None)
        if route is None:
            return None
        block = route.blocks[0]
        same = sum(1 for k in bundle if self._kind(view, edge, k) == route.kind)
        if (used or Counter())[block] + same >= view.counts.get(block, 0):
            return None
        load_s = preload_s + sum(self.edge_s(view, edge, k) for k in bundle)
        ell = view.latency_ms(route, request) + 1000 * load_s / self.parallelism
        return request.value * (1 - ell / request.deadline_ms) if ell <= request.deadline_ms else None

    def _kind(self, view, edge, request) -> str | None:
        return next((r.kind for r in self.menu(view, request) if r.edge == edge), None)

    def run(self, view: EpochView, requests=None, *, exclude=frozenset(), preload_s=None, used=None,
            max_rounds: int | None = None, me=None, exchange=None) -> CbbaResult:
        reqs = {r.req_id: r for r in (view.bids if requests is None else requests)}
        menus = {i: self.menu(view, r) for i, r in reqs.items()}
        preload_s = preload_s or {}

        def score(edge, bundle, i):
            if (i, edge) in exclude:
                return None
            return self.score(view, edge, tuple(reqs[k] for k in bundle), reqs[i], preload_s=preload_s.get(edge, 0.0),
                              used=used, menu=menus[i])

        self.last = cbba(list(self.topology.edges), list(reqs), score,
                         self.max_rounds if max_rounds is None else max_rounds, me=me, exchange=exchange)
        return self.last

    def allocate(self, view: EpochView) -> dict[str, Route | None]:
        """The ``Allocator`` protocol: one consensus over ``view.bids``, no reservation."""
        res = self.run(view)
        return {r.req_id: self._route(view, r, res.winners[r.req_id]) for r in view.bids}

    def _route(self, view, request, edge) -> Route | None:
        """``edge``'s route on this agent's menu; None if it has none (another agent, on its own snapshot, may win a
        task through a route this agent's menu lacks)."""
        return None if edge is None else next((r for r in self.menu(view, request) if r.edge == edge), None)

    def clear(self, view: EpochView, hosts, *, me=None, exchange=None, share=None,
              concurrent_reserve: bool = False) -> CbbaClearing:
        """Consensus, then Reserve and Commit each award through ``reserve_route`` under the view's tag.

        Distributed (the domain broker): ``me`` is this edge agent, ``exchange(pass, round, msg)`` carries
        the consensus messages, and ``me`` reserves only the awards of requests that originate at it;
        ``share(pass, outcomes)`` returns every agent's outcomes ``{req_id: (edge, ok, reason, stage_vms)}``
        so that every agent applies the same exclusions and pre-load to the next pass.

        ``concurrent_reserve`` (the broker, whose hosts are thread-safe) reserves a pass's awards at once: the
        consensus keeps them within the edges' counts, so only a full cloud orders them (which award it refuses).
        """
        from src.broker.admission import uncommit_route  # admission imports allocators

        committed: dict = {}  # req_id -> route this agent committed
        try:
            return self._clear(view, hosts, me, exchange, share, committed, concurrent_reserve)
        except Exception:  # a failed round after this agent's commits: the broker rejects the epoch's tasks
            for rid, route in committed.items():
                uncommit_route(route, rid, hosts)
            raise

    def _clear(self, view, hosts, me, exchange, share, committed, concurrent=False) -> CbbaClearing:
        from src.broker.admission import _route_stages, reserve_routes, route_id

        pending, exclude, why = list(view.bids), set(), {}
        preload, used = defaultdict(float), Counter()
        decided: dict[str, Decision] = {}
        refusals = passes = rounds = messages = 0
        converged, control, bid_score = True, 0.0, 0.0
        while pending and rounds < self.max_rounds:
            passes += 1
            ts = time.perf_counter()
            ex = None if exchange is None else (lambda r, m, p=passes: exchange(p, r, m))
            res = self.run(view, pending, exclude=exclude, preload_s=preload, used=used,
                           max_rounds=self.max_rounds - rounds, me=me, exchange=ex)
            control += time.perf_counter() - ts
            rounds, messages, converged = rounds + res.rounds, messages + res.messages, converged and res.converged
            outcome, jobs = {}, []
            for req in pending:
                route = self._route(view, req, res.winners[req.req_id])
                if route is None or (me is not None and req.origin != me):
                    continue
                frag = req if _is_fragment(req) else None
                jobs.append((route, req.req_id, _route_stages(route, req, frag), frag.request if frag else req))
            got = reserve_routes(jobs, hosts, view.epoch, concurrent=concurrent)
            for (route, rid, _, _), x in zip(jobs, got):
                if not isinstance(x, Exception):
                    vms, fail = x
                    outcome[rid] = (route.edge, fail is None, fail, vms)
                    if fail is None:
                        committed[rid] = route
            if (exc := next((x for x in got if isinstance(x, Exception)), None)) is not None:
                raise exc  # clear unwinds every commit, those beside it included
            if share is not None:
                outcome = share(passes, outcome)
            retry = []
            for req in pending:
                if req.req_id not in outcome:
                    continue
                edge, ok, fail, vms = outcome[req.req_id]
                route = self._route(view, req, edge)
                if ok:
                    bid_score += res.bids.get(req.req_id, 0.0)
                if ok and route is not None:  # None: another agent's award off this agent's menu (its own books)
                    decided[req.req_id] = Decision(req.req_id, route_id(route), None, None, None, vms)
                    used[route.blocks[0]] += 1
                    preload[route.edge] += self.edge_s(view, route.edge, req)
                elif not ok:
                    refusals += 1
                    exclude.add((req.req_id, edge))
                    why[req.req_id] = fail
                    retry.append(req)
            pending = retry
        decisions = [decided.get(r.req_id) or Decision(r.req_id, None, None, None, why.get(r.req_id) or
                                                       self._reason(view, r)) for r in view.bids]
        return CbbaClearing(decisions, refusals, passes, rounds, converged, 1000 * control, messages, bid_score)

    def _reason(self, view, request) -> str:
        if self.menu(view, request):
            return "capacity"
        if _is_fragment(request):
            return empty_menu_reason(view, request, [request.route])
        full = admissible_routes(request, self.topology, gov0=True, fed0=self.fed0)
        return "residency" if view.menu(request, full) else empty_menu_reason(view, request, full)
