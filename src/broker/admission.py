"""Host-side admission ledger and the atomic multi-domain route reservation (07b V5; 15 section 1).

Each domain host owns its blocks. At tick k it computes its export (C_v - O_v,
``cloud_count`` under a 150 ms budget with an exact/fallback flag), its block
prices (R-4 as corrected: ``used`` = admitted, unreleased pipelines in the
block, ``full`` = used + the exported count, u = used / full)
and opens the epoch-k budget = the count.

F-1: a hold decrements the budget; only the abort of an uncommitted hold (or
its ttl lapse, an explicit abort) restores it; a completion frees O_v for the
next export and never raises the current budget. A hold carries its epoch tag
and survives the host's tick until it is committed or aborted: the new epoch's
budget is taken by it (V4c binding addition), so a tick between Reserve and
Commit cannot break a route. A Reserve whose tag is not the host's epoch is
refused with ``epoch_skew``. Commit writes O_v and assigns each model stage its
VM; it is never partial: if any host's Commit fails, every host that committed
unwinds it (``uncommit``) and the rest abort.

The origin edge broker coordinates (``DomainHost.admit``): snapshot menu,
posted choice, then Reserve on every block of the route (edge first, then C)
and Commit all, or Abort every hold taken: the route is ONE item (13 B-1).

Dynamic workflows (V9; F-3; 16 sections 2-3). An append (``append_fragment``)
is a new request bid in the epoch after its event, with a one-route menu in
the parent's nested family (a C-only leaf for a cloud-bound parent, the parent
edge's edge-only block for ran-entangled); its explicit stage list is its
recipe, which enters the leaf's recipe set at that tick. No edge-only parent
becomes cloud-bound. A revocation (``revoke_stage``) skips one remaining
stage (``skip_stage``: its successors take its predecessor's output); the
stage leaves O_v at once, the slot stays held, the epoch budget does not move,
and the release is logged on the next tick's line.

Ablation switches (V10; 15 section 3.3) come from the host's ``Flags``: MKT0
picks with ``CapacityFirstFitAllocator`` and charges no price; DEPF picks MKT0's
route with ``PostedFirstFitAllocator`` and value-tests and charges it as DEP; FED0 offers the
origin route only and the ingress prices C at C's logged reserve; LED0 admits
against the tick-k count with no hold and no decrement; GOV0 drops the caps
from the menus and the hosts' re-check at Reserve (``would_be_violations``
counts what they would have refused);
PX0 holds every block at its first tick's reserve price for the whole run.
Each tick line records the flags and the reserve prices.
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Mapping

from src.broker.route_dispatch import segments
from src.market import exact
from src.market.ablation import Flags
from src.market.allocators import (  # noqa: F401 (re-export)
    REJECT_REASONS,
    CapacityFirstFitAllocator,
    EpochView,
    PostedAllocator,
    PostedFirstFitAllocator,
    PostedRandomFitAllocator,
    empty_menu_reason,
)
from src.market.export import (
    CommittedWork,
    ServiceTable,
    domain_export_flagged,
    residuals,
    stage_key,
)
from src.market.pricing import DEFAULT_MAX_FACTOR, block_price, route_price, unit_cost
from src.market.export import block_recipes
from src.market.routes import (TEMPLATES, TIER_OF_DOMAIN, Block, Route, Topology, admissible_routes, stage_class,
                               violates_cap)
from src.measurement.epoch_clock import DEFAULT_EPOCH_S, EPOCH_SKEW
from src.measurement.epoch_log import Arrival, Decision, EpochRecord, MenuEntry
from src.pipeline.dag import Edge, PipelineDAG

CLOUD_COUNT_BUDGET_S = 0.15  # 12-PLAN V4 ruling: per tick
DEFAULT_TTL_S = 0.5


def route_id(route: Route) -> str:
    return "/".join(route.key)


# ------------------------------------------------------------ dynamic workflows (V9)


@dataclass(frozen=True)
class Fragment:
    """An append: ``request`` (the W5 fragment request) buys ``stages`` on ``route`` in ``epoch``."""

    request: object
    parent_route: Route
    route: Route
    stages: tuple
    epoch: int  # the event's epoch + 1
    after: tuple = ()  # the parent's stage ids the appended stages follow (R-1 condition 4: dispatched after them)

    # the bid's fields, so batched allocators (CBBA) take a fragment as a task like a request
    req_id = property(lambda self: self.request.req_id)
    agent_id = property(lambda self: self.request.agent_id)
    template = property(lambda self: self.request.template)
    origin = property(lambda self: self.request.origin)
    value = property(lambda self: self.request.value)
    deadline_ms = property(lambda self: self.request.deadline_ms)
    sovereign = property(lambda self: self.request.sovereign)


def append_fragment(event, parent_route: Route, epoch: int, topology: Topology) -> Fragment:
    """The next-epoch request of an append event fired in ``epoch`` on an admitted parent."""
    if event.kind != "append":
        raise ValueError(f"not an append: {event.kind!r}")
    (route,) = admissible_routes(event.fragment, topology, fragment=parent_route)
    tier = "cloud" if route.blocks[0][0] in topology.clouds else "edge"
    off = [s.id for s in event.stages if TIER_OF_DOMAIN[s.metadata["domain"]] != tier]
    if off:
        raise ValueError(f"stages {off} are not in the {tier} tier of leaf {route.blocks[0]}: "
                         "no edge-only parent becomes cloud-bound")
    return Fragment(event.fragment, parent_route, route, tuple(event.stages), epoch + 1, tuple(event.after))


def skip_stage(dag: PipelineDAG, stage_id: str) -> PipelineDAG:
    """The DAG with ``stage_id`` skipped: each successor takes each predecessor's output."""
    out = PipelineDAG(value_budget=dag.value_budget)
    for sid, s in dag.stages.items():
        if sid != stage_id:
            out.add_stage(s)
    for e in dag.edges:
        if stage_id not in (e.source_id, e.target_id):
            out.add_edge(e)
    for q in dag.successors(stage_id):
        for p in dag.predecessors(stage_id):
            if out.get_edge(p, q) is None:
                out.add_edge(Edge(p, q, dag.get_edge(stage_id, q).latency_bound))
    return out


def revoke_stage(hosts: Mapping[str, "DomainHost"], req_id: str, stage_id: str) -> bool:
    """Revoke one committed, not yet completed stage at whichever host holds it."""
    return any(h.revoke(req_id, stage_id) for h in hosts.values())


def _probe(request, frag: Fragment | None, t_arrival: float, deadline_orig_ms: float | None = None) -> Arrival:
    """The logged arrival with an empty menu; menus and the posted rule read it (a fragment carries its stages)."""
    return Arrival(request.req_id, request.agent_id, request.template, request.origin, request.value,
                   request.deadline_ms, request.sovereign, [], getattr(request, "parent_id", None),
                   deadline_orig_ms, t_arrival, frag.stages if frag else None)


def _route_stages(route: Route, request, frag: Fragment | None) -> dict[str, list]:
    if frag is not None:
        return {route.domains[0]: list(frag.stages)}
    dag = TEMPLATES[request.template]()
    return {d: [dag.get_stage(s) for s in ids] for d, ids in segments(dag, route)}


def _unwrap(item, epoch: int):
    """(request, fragment or None); a fragment is bid only in its own epoch."""
    if not isinstance(item, Fragment):
        return item, None
    if item.epoch != epoch:
        raise ValueError(f"fragment {item.request.req_id} is bid in epoch {item.epoch}, not {epoch}")
    return item.request, item


@dataclass
class _Hold:
    block: Block | None
    req_id: str
    expires: float
    placed: dict | None = None
    tag: int | None = None  # the epoch whose budget the hold was taken from  # SL: stage id -> (vm, seconds) held on the thread-seconds budget
    origin: str | None = None  # the request's origin edge (its broker learns of a stage stranded on a dead worker)


class DomainHost:
    """One domain's authoritative budgets, prices and ledger O_v over its VMs."""

    def __init__(self, domain: str, topology: Topology, capacity: Mapping[str, float], table: ServiceTable,
                 recipes: Mapping, *, tokens_per_demand: float, onset: float = 0.0,
                 max_factor: float = DEFAULT_MAX_FACTOR, count_budget_s: float | None = CLOUD_COUNT_BUDGET_S,
                 ttl_s: float = DEFAULT_TTL_S, now: Callable[[], float] = time.time, run_id: str = "",
                 epoch_s: float = DEFAULT_EPOCH_S, flags: Flags = Flags()) -> None:
        self.flags = flags
        edge = domain in topology.edges
        self.domain, self.topology = domain, topology
        self.vms = (topology.edges[domain].vm,) if edge else tuple(topology.clouds[domain].vms)
        self.blocks = [(domain, "cb"), (domain, "eo")] if edge else [(domain, "all")]
        self.capacity = {v: capacity[v] for v in self.vms}
        self.table = table  # live estimates; read only at the tick
        self.recipes = {b: r for b, r in recipes.items() if b[0] == domain}
        self.tpd, self.onset, self.max_factor = tokens_per_demand, onset, max_factor
        self.count_budget_s, self.ttl_s, self.now = count_budget_s, ttl_s, now
        self.run_id, self.epoch_s = run_id, epoch_s
        self.work = CommittedWork()
        self.live: dict[Block, set] = {b: set() for b in self.blocks}
        self._holds: dict[str, _Hold] = {}
        self._ids = itertools.count()
        self._released: list[dict] = []  # revocations since the last tick
        self._ledger: list[dict] = []  # every O_v change since the last tick (G-c), logged on the next tick line
        self.epoch: int | None = None
        self.t_tick: float | None = None
        self.counts: dict[Block, int] = {}
        self.budget: dict[Block, int] = {}
        self.prices: dict[Block, float] = {}
        self.reserve_prices: dict[Block, float] = {}
        self._px0: dict[Block, float] | None = None  # PX0: the first tick's reserve, held for the run
        self.stage_prices: dict[str, float] = {}  # SL: posted price per stage type at the tick
        self.residual_at_tick: dict[str, float] = {}  # SL: C_v - O_v at the tick (exported)
        self.budget_s: dict[str, float] = {}  # SL: the epoch's thread-seconds budget per VM
        self._left: dict[str, float] = {}  # block arms: tick residual C_v - O_v(k) minus the epoch's commits (F-1)
        self._committed_in: dict[str, int] = {}  # req_id -> the epoch whose budget its commit spent
        self._s: dict = {}
        self._taken: Counter = Counter()

    # ------------------------------------------------------------------ tick

    def tick(self, epoch: int, weights: tuple[float, float] = (1.0, 1.0), fragments=()) -> EpochRecord:
        """``fragments``: the epoch's pending appends; those on this host's blocks join the recipe sets."""
        self._expire()  # lapsed holds abort into the old budget, before the new one is opened
        if self.flags.sl:
            return self._carry(self._tick_sl(epoch))
        return self._carry(self._tick_blocks(epoch, weights, fragments))

    def _carry(self, rec: EpochRecord) -> EpochRecord:
        """Open holds survive the tick: each takes its unit (or its seconds) of the new epoch's budget, oldest first.
        A hold the new budget no longer covers is aborted here (reason capacity, on this tick's ledger), so it can
        never commit and its route's Commit all aborts every other hold of the route."""
        for hid, h in list(self._holds.items()):  # insertion order: oldest hold first
            if h.placed is not None:
                if all(self.budget_s[v] >= sec - 1e-12 for v, sec in h.placed.values()):
                    for v, sec in h.placed.values():
                        self.budget_s[v] -= sec
                    continue
            elif self.flags.led0:
                continue
            elif self.budget[h.block] > 0:
                self.budget[h.block] -= 1
                continue
            del self._holds[hid]  # never charged to this budget: nothing to restore
            rec.ledger.append({"op": "abort", "req_id": h.req_id, "t": self.now(), "hold": hid, "reason": "capacity"})
        return rec

    def _tick_blocks(self, epoch: int, weights, fragments) -> EpochRecord:
        weights = (1.0, 1.0) if self.flags.split0 else weights  # SPLIT0: the equal split
        self._s = {v: dict(self.table[v]) for v in self.vms}
        recipes = {b: list(r) for b, r in self.recipes.items()}
        for b, rs in block_recipes(self.topology, {}, self.tpd, [(f.route, f.stages) for f in fragments]).items():
            if b in self.blocks:
                recipes[b] = recipes.get(b, []) + [r for r in rs if r not in recipes.get(b, [])]
        held = Counter(h.block for h in self._holds.values() if h.placed is None) if not self.flags.led0 else {}
        counts, exact = domain_export_flagged(self.domain, self.topology, self.capacity, self.work, recipes,
                                              self._s, weights, time_budget_s=self.count_budget_s, held=held)
        used = {b: len(self.live[b]) for b in self.blocks}
        full = {b: used[b] + counts[b] for b in self.blocks}  # the export is net of committed work (R-4)
        reserve = {b: unit_cost(recipes.get(b, []), self._s, self.vms) for b in self.blocks}  # g = 1 at u = 0
        if self.flags.px0:
            reserve = self._px0 = self._px0 or reserve
            prices = dict(reserve)
        else:
            prices = {b: block_price(reserve[b], used[b], full[b], self.onset, self.max_factor) for b in self.blocks}
        released, self._released = self._released, []
        ledger, self._ledger = self._ledger, []
        self.epoch, self.counts, self.budget, self.prices = epoch, counts, dict(counts), prices
        self._taken = Counter()  # this ingress's admissions onto peers' blocks since the tick
        self._left = residuals(self.capacity, self.work)
        self.reserve_prices = reserve
        self.t_tick = self.now()
        return EpochRecord(
            run_id=self.run_id, domain=self.domain, epoch=epoch, t_tick=self.t_tick, epoch_s=self.epoch_s,
            capacity_s=dict(self.capacity), outstanding_s={v: self.work.outstanding(v) for v in self.vms},
            residuals_s=residuals(self.capacity, self.work), service_s=self._s, recipes=recipes,
            export=counts, full=full, prices=prices, used=used, export_exact=exact, weights=tuple(weights),
            releases=released, flags=self.flags.record(), reserve_prices=dict(reserve), ledger=ledger)

    def _tick_sl(self, epoch: int) -> EpochRecord:
        """SL: post one price per stage type, export the residual thread-seconds; no block export."""
        from src.market.stage_level import stage_type_prices

        self._s = {v: dict(self.table[v]) for v in self.vms}
        res = residuals(self.capacity, self.work)
        used = sum(self.work.outstanding(v) for v in self.vms)
        self.stage_prices = stage_type_prices(self.domain, self.topology, self._s, self.tpd, used,
                                              sum(self.capacity.values()), self.onset, self.max_factor)
        self.residual_at_tick, self.budget_s = dict(res), dict(res)
        released, self._released = self._released, []
        ledger, self._ledger = self._ledger, []
        self.epoch, self.counts, self.budget, self.prices, self.reserve_prices = epoch, {}, {}, {}, {}
        self.t_tick = self.now()
        return EpochRecord(
            run_id=self.run_id, domain=self.domain, epoch=epoch, t_tick=self.t_tick, epoch_s=self.epoch_s,
            capacity_s=dict(self.capacity), outstanding_s={v: self.work.outstanding(v) for v in self.vms},
            residuals_s=dict(res), service_s=self._s, releases=released, flags=self.flags.record(),
            stage_type_posted_price=dict(self.stage_prices), outside_proved_region=True, ledger=ledger)

    def reserve_stages(self, stages, req_id: str, tag: int, *, request=None) -> tuple[str | None, str | None]:
        """SL: hold this domain's model stages of one pipeline on the epoch's thread-seconds budget (worst fit
        per stage, largest first); ``request`` re-checks the residency cap at an edge host."""
        if tag != self.epoch:
            return None, EPOCH_SKEW
        if (request is not None and not self.flags.gov0 and request.sovereign and self.domain in self.topology.edges
                and self.domain != request.origin):
            return None, "residency"
        self._expire()
        left, placed = dict(self.budget_s), {}
        keyed = [(s, stage_key(s, self.tpd)) for s in stages if stage_class(s) == "model"]
        for s, k in sorted(keyed, key=lambda sk: -max(self._s[v][sk[1]] for v in self.vms)):
            v = max(self.vms, key=lambda v: left[v] - self._s[v][k])
            if left[v] < self._s[v][k] - 1e-12:
                return None, "capacity"
            left[v] -= self._s[v][k]
            placed[s.id] = (v, self._s[v][k])
        self.budget_s = left
        hid = f"{self.domain}/{next(self._ids)}"
        self._holds[hid] = _Hold(None, req_id, self.now() + self.ttl_s, placed, tag, getattr(request, "origin", None))
        return hid, None

    # ------------------------------------------------------------ two phase

    def _expire(self) -> None:
        t = self.now()
        for hid in [h for h, x in self._holds.items() if x.expires <= t]:
            self.abort(hid)

    def budget_of(self, block: Block) -> int:
        self._expire()
        return self.budget.get(block, 0)

    def reserve(self, block: Block, req_id: str, tag: int, *, request=None,
                route: Route | None = None) -> tuple[str | None, str | None]:
        """Hold one unit of ``block``; with ``request`` and ``route`` the host re-checks the caps (15 gate 4)."""
        if tag != self.epoch:
            return None, EPOCH_SKEW
        if request is not None and not self.flags.gov0 and violates_cap(request, route):
            return None, "residency"
        if self.flags.led0:  # no hold and no within-epoch decrement: the tick-k count only
            if self.counts.get(block, 0) <= 0:
                return None, "capacity"
            hid = f"{self.domain}/{next(self._ids)}"
            self._holds[hid] = _Hold(block, req_id, float("inf"), tag=tag, origin=getattr(request, "origin", None))
            return hid, None
        if self.budget_of(block) <= 0:
            return None, "capacity"
        self.budget[block] -= 1
        hid = f"{self.domain}/{next(self._ids)}"
        self._holds[hid] = _Hold(block, req_id, self.now() + self.ttl_s, tag=tag,
                                 origin=getattr(request, "origin", None))
        return hid, None

    def alive(self, hid: str) -> bool:
        self._expire()
        return hid in self._holds

    def abort(self, hid: str) -> None:
        """Restore the budget of an uncommitted hold; a no-op for a committed or dropped one."""
        h = self._holds.pop(hid, None)
        if h is not None and h.placed is not None:
            for v, sec in h.placed.values():
                self.budget_s[v] += sec
        elif h is not None and not self.flags.led0:
            self.budget[h.block] += 1

    def commit(self, hid: str, stages) -> dict[str, str] | None:
        """Write the hold's model stages into O_v, each on its VM; None if the hold is gone (lapsed or aborted)."""
        self._expire()
        if hid not in self._holds:
            return None
        h = self._holds.pop(hid)
        if h.placed is not None:  # SL: the placement held at Reserve
            placed = h.placed
        else:
            self.live[h.block].add(h.req_id)
            placed = self._assign(stages)
        self.work.commit(h.req_id, placed)
        self._committed_in[h.req_id] = self.epoch
        self._event("commit", h.req_id, stages={sid: [vm, sec] for sid, (vm, sec) in placed.items()})
        return {sid: vm for sid, (vm, _) in placed.items()}

    def _event(self, op: str, req_id: str, **kw) -> None:
        self._ledger.append({"op": op, "req_id": req_id, "t": self.now(), **kw})

    def _assign(self, stages) -> dict[str, tuple[str, float]]:
        """Worst fit decreasing over the tick's residuals less the epoch's commits: largest stage to the VM left with
        most room. Work freed within the epoch returns at the next tick only (F-1), per VM as in the export."""
        left = self._left
        keyed = [(s, stage_key(s, self.tpd)) for s in stages if stage_class(s) == "model"]
        out = {}
        for s, k in sorted(keyed, key=lambda sk: -max(self._s[v][sk[1]] for v in self.vms)):
            v = max(self.vms, key=lambda v: left[v] - self._s[v][k])
            left[v] -= self._s[v][k]
            out[s.id] = (v, self._s[v][k])
        return out

    def uncommit(self, req_id: str) -> None:
        """Unwind a commit whose route or clearing failed after it: within the commit's own epoch as if it had been
        aborted (budget back); after a tick only as a release, since that tick's export already excluded the work and
        the freed O_v returns at the next one (F-1)."""
        if self._committed_in.get(req_id) == self.epoch:
            for v, sec in (self.work._open.get(req_id) or {}).values():
                if v in self.budget_s:
                    self.budget_s[v] += sec
                if v in self._left:
                    self._left[v] += sec
            for b, s in self.live.items():
                if req_id in s and not self.flags.led0:
                    self.budget[b] += 1
        if req_id in self.work._open:
            self._event("uncommit", req_id, stages={sid: [v, sec] for sid, (v, sec) in self.work._open[req_id].items()})
        self.release(req_id)

    # ------------------------------------------------------------- release

    def release(self, req_id: str) -> None:
        """Completion or failure: O_v drops at once; the epoch budget does not move (F-1)."""
        if self.work._open.get(req_id):
            self._event("release", req_id)
        self.work.release(req_id)
        self._committed_in.pop(req_id, None)
        for s in self.live.values():
            s.discard(req_id)

    def complete_stage(self, req_id: str, stage_id: str) -> None:
        self.work.remove(req_id, stage_id)
        self._event("complete", req_id, stage_id=stage_id)

    def revoke(self, req_id: str, stage_id: str) -> bool:
        """Skip a committed stage: it leaves O_v now; the slot and the epoch budget stay (F-1, R-4).

        False if this host holds no such open stage (completed, never committed, or elsewhere).
        """
        try:
            self.work.revoke(req_id, stage_id)
        except KeyError:
            return False
        self._released.append({"req_id": req_id, "stage_id": stage_id, "kind": "revoke", "t": self.now()})
        self._event("revoke", req_id, stage_id=stage_id)
        return True

    # --------------------------------------------------------- coordinator

    def admit(self, request, view: EpochView, hosts: Mapping[str, "DomainHost"], *, gov0: bool = False,
              fed0: bool = False, allocator=None) -> tuple[Arrival, Decision]:
        """Posted admission of one arrival (a request or a ``Fragment``) at its origin edge, under the view's tag."""
        gov0, fed0 = gov0 or self.flags.gov0, fed0 or self.flags.fed0
        allocator = allocator or (CapacityFirstFitAllocator() if self.flags.mkt0
                                  else PostedFirstFitAllocator() if self.flags.depf
                                  else PostedRandomFitAllocator() if self.flags.depr else PostedAllocator())
        request, frag = _unwrap(request, view.epoch)
        if request.origin != self.domain:
            raise ValueError(f"{request.req_id} originates at {request.origin}, not {self.domain}")
        probe = _probe(request, frag, self.now())
        if frag is not None:  # one route; caps and switches do not change it
            offer = [frag.route]
            menu = uncapped = view.menu(probe, offer)
        else:
            menu = view.menu(probe, admissible_routes(request, self.topology, gov0=gov0, fed0=fed0))
            offer = admissible_routes(request, self.topology, gov0=True, fed0=fed0)
            uncapped = view.menu(probe, offer)
        empty = empty_menu_reason(view, probe, offer)
        arrival = dataclasses.replace(probe, menu=[MenuEntry(route_id(r), r.blocks) for r in menu])
        live = view if self.flags.led0 or self.flags.tick_room else dataclasses.replace(view, counts=self._live_counts(view))
        while True:  # choose on the live budget; a refused block leaves the view and the rule chooses again
            route, why = allocator.choose(probe, menu, live, uncapped, empty)
            age = view.price_age_ms(route.domains if route else {b[0] for r in menu for b in r.blocks}, self.now())
            if route is None:
                break
            stages = _route_stages(route, request, frag)
            stage_vms, why, refused = _reserve_route(route, request.req_id, view.epoch, hosts, stages, request)
            if why is None:
                for b in route.blocks:
                    if b[0] != self.domain:
                        self._taken[b] += 1
                paid = route_price(route, view.prices) if allocator.priced else None
                return arrival, Decision(request.req_id, route_id(route), paid, None, None, stage_vms, age)
            if why != "capacity" or refused is None or live is view:
                break
            live.counts[refused] = 0
        return arrival, Decision(request.req_id, None, None, None, why, price_age_ms=age)

    def _live_counts(self, view: EpochView) -> dict:
        """The counts the ingress decides on: its own blocks' live budget, a peer's block at the peer's last Export less
        this ingress's own admissions onto it since (the peer's other admissions stay unseen until its next Export)."""
        return {b: self.budget_of(b) if b[0] == self.domain else n - self._taken[b] for b, n in view.counts.items()}


def would_be_violations(arrivals, decisions) -> int:
    """GOV0's count: sovereign arrivals admitted on a route whose edge is not their origin (15 section 3.3)."""
    sov = {a.req_id: a.origin for a in arrivals if a.sovereign}
    return sum(1 for d in decisions if d.route_id and d.req_id in sov and d.route_id.split("/")[2] != sov[d.req_id])


def reserve_route(route: Route, req_id: str, epoch: int, hosts: Mapping[str, DomainHost],
                  stages: Mapping[str, list], request=None) -> tuple[dict[str, str] | None, str | None]:
    """Reserve every block in route order, then Commit all; any refusal aborts every hold taken.

    ``request`` lets every host on the route re-check its sovereignty cap (off under GOV0).
    """
    return _reserve_route(route, req_id, epoch, hosts, stages, request)[:2]


def _reserve_route(route, req_id, epoch, hosts, stages, request=None):
    """``reserve_route`` plus the block whose host refused the Reserve (None if the refusal came at Commit)."""
    held = []
    for b in route.blocks:
        hid, why = hosts[b[0]].reserve(b, req_id, epoch, request=request, route=route)
        if hid is None:
            for h, x, _ in held:
                h.abort(x)
            return None, why or "capacity", b
        held.append((hosts[b[0]], hid, b[0]))
    return (*_commit_all(held, stages, req_id), None)


def reserve_routes(jobs, hosts: Mapping[str, DomainHost], epoch: int, *, concurrent: bool = False) -> list:
    """``reserve_route`` for each job ``(route, req_id, stages, request)``, in order. ``concurrent`` (thread-safe hosts:
    the broker's locked local host and HTTP peers) runs every job at once: one after another, each Reserve is a round
    trip and the loop grows with the awards. A job that raises yields its exception, returned only after every job
    ended (serially: the first one ends the loop), so the caller can unwind the jobs that committed before it raises."""
    def one(job):
        try:
            return reserve_route(job[0], job[1], epoch, hosts, job[2], job[3])
        except Exception as exc:  # noqa: BLE001 (handed back: the caller unwinds, then raises)
            return exc
    if concurrent and len(jobs) > 1:
        with ThreadPoolExecutor(min(32, len(jobs))) as pool:
            return list(pool.map(one, jobs))
    out = []
    for job in jobs:
        out.append(one(job))
        if isinstance(out[-1], Exception):
            break
    return out


def uncommit_route(route: Route, req_id: str, hosts: Mapping[str, DomainHost]) -> None:
    """Unwind a committed route at every host on it (its clearing failed after the commit: never launched)."""
    for d in dict.fromkeys(b[0] for b in route.blocks):
        hosts[d].uncommit(req_id)


def _commit_all(held, stages: Mapping[str, list], req_id: str) -> tuple[dict[str, str] | None, str | None]:
    """Commit every hold in turn (a host refuses a lapsed hold at Commit, so no Alive round trip precedes it); a failed
    Commit unwinds the hosts that committed and aborts the rest. The failing host is also told to uncommit (idempotent,
    keyed by req_id): a Commit that took effect there but lost its reply leaves no work behind."""
    vms: dict[str, str] = {}
    for n, (h, x, d) in enumerate(held):
        try:
            got = h.commit(x, stages.get(d, []))
        except Exception:  # noqa: BLE001 (a lost Commit is a failed one)
            got = None
        if got is None:
            for h2, _, _ in held[:n]:
                h2.uncommit(req_id)
            for h2, x2, _ in held[n:]:
                h2.abort(x2)
            h.uncommit(req_id)  # after its abort: a Commit still in flight then finds no hold
            return None, "capacity"
        vms.update(got)
    return vms, None


def reserve_stage_items(domains, stages: Mapping[str, list], req_id: str, epoch: int, hosts: Mapping[str, DomainHost],
                        request=None) -> tuple[dict[str, str] | None, str | None]:
    """SL: ``reserve_route`` with stage items: Reserve each domain's stages in hand-off order, then Commit all;
    any refusal aborts every hold taken (the pipeline is still bought atomically)."""
    held = []
    for d in domains:
        hid, why = hosts[d].reserve_stages(stages[d], req_id, epoch, request=request)
        if hid is None:
            for h, x, _ in held:
                h.abort(x)
            return None, why or "capacity"
        held.append((hosts[d], hid, d))
    return _commit_all(held, stages, req_id)


def epoch_view(hosts: Mapping[str, DomainHost], topology: Topology, table: ServiceTable,
               rtt_min_s: Mapping[frozenset, float], tokens_per_demand: float, **kw) -> EpochView:
    """The ingress's view at the tick: every host's tick counts and prices (in-process stand-in for Exports)."""
    epochs = {h.epoch for h in hosts.values()}
    if len(epochs) != 1:
        raise ValueError(f"hosts are in different epochs: {sorted(epochs)}")
    counts = {b: n for h in hosts.values() for b, n in h.counts.items()}
    prices = {b: p for h in hosts.values() for b, p in h.prices.items()}  # FED0 changes the menu only
    kw.setdefault("price_t", {d: h.t_tick for d, h in hosts.items()})
    return EpochView.snapshot(epochs.pop(), counts, prices, topology, table, rtt_min_s, tokens_per_demand, **kw)


# ------------------------------------------------------------ exact arm (V6)

EXA_WAIT_CAP_S = 0.5


def exa_wait_s(delta_s: float) -> float:
    """How long the clearer waits for the tick-(k+1) exports: min(Delta / 4, 500 ms) (15 section 1)."""
    return min(delta_s / 4, EXA_WAIT_CAP_S)


EXA_SUB_MARGIN_S = 0.25


def exa_subs(delta_s: float, interval_s: float | None) -> tuple[float, ...]:
    """EXA-I: the offsets j x I (j = 1..n-1, n = Delta / I) of an epoch's sub clearings, each kept only if its bid
    wait exa_wait_s(I) and EXA_SUB_MARGIN_S end inside the epoch. None or I = Delta: the tick clearing only."""
    if interval_s is None:
        return ()
    n = round(delta_s / interval_s) if interval_s > 0 else 0
    if n < 1 or not math.isclose(n * interval_s, delta_s, rel_tol=1e-9):
        raise ValueError(f"EXA clearing interval {interval_s} s does not divide the epoch {delta_s} s")
    return tuple(j * interval_s for j in range(1, n)
                 if j * interval_s + exa_wait_s(interval_s) + EXA_SUB_MARGIN_S <= delta_s + 1e-9)


@dataclass(frozen=True)
class HeldArrival:
    request: object
    t_arrival: float
    epoch: int


class ExactIngress:
    """An edge ingress under EXA: holds epoch-k arrivals, hands them to the clearer at tick k + 1."""

    def __init__(self, epoch_of: Callable[[float], int]) -> None:
        self.epoch_of = epoch_of  # EpochClock.index
        self._held: list[HeldArrival] = []

    def hold(self, request, t: float) -> None:
        self._held.append(HeldArrival(request, t, self.epoch_of(t)))

    def take_before(self, epoch: int, t: float) -> list[HeldArrival]:
        """EXA-I sub clearing: the held plain arrivals of ``epoch`` with t_arrival < t (fragments wait for the tick)."""
        keep, out = [], []
        for h in self._held:
            (out if h.epoch == epoch and h.t_arrival < t and not isinstance(h.request, Fragment) else keep).append(h)
        self._held = keep
        return out

    def take(self, epoch: int) -> list[HeldArrival]:
        """The held arrivals of ``epoch`` and of every earlier (skipped) epoch."""
        out = [h for h in self._held if h.epoch <= epoch]
        self._held = [h for h in self._held if h.epoch > epoch]
        return out

    def withdraw(self, req_id: str) -> HeldArrival | None:
        for h in self._held:
            if getattr(h.request, "req_id", None) == req_id:
                self._held.remove(h)
                return h
        return None


@dataclass(frozen=True)
class ExactClearing:
    epoch: int  # the tag the awards reserve under: k + 1 at the tick clearing of epoch k, k at its sub clearings
    ready: set  # domains whose tick-(k+1) export arrived inside the wait cap
    t_clear: float
    arrivals: list[Arrival]
    decisions: list[Decision]
    prices: dict[Block, float]  # block duals (G-3)
    welfare: float
    integral: bool
    solver: str
    payments: dict[str, float]  # agent id -> Clarke payment, agents with a committed award only
    export: dict[Block, int] = dataclasses.field(default_factory=dict)  # the counts the clearing cleared against
    sub: int = 0  # EXA-I: j for the sub clearing at start(k) + j x I; 0 for the tick clearing

    def record(self, run_id: str, t_tick: float, epoch_s: float = DEFAULT_EPOCH_S) -> EpochRecord:
        """The clearer's own line, ``epochs-exa.jsonl``: clearing prices, arrivals, decisions, agent VCG payments."""
        return EpochRecord(run_id=run_id, domain="exa", epoch=self.epoch, t_tick=t_tick, epoch_s=epoch_s,
                           prices=dict(self.prices), arrivals=list(self.arrivals), decisions=list(self.decisions),
                           integral=self.integral, solver=self.solver, ready=sorted(self.ready),
                           t_clear=self.t_clear, vcg_payments=dict(self.payments), export=dict(self.export),
                           sub=self.sub)


async def await_tick(hosts: Mapping[str, DomainHost], epoch: int, wait_s: float, poll_s: float = 0.005) -> set:
    """Domains at ``epoch`` within ``wait_s`` (in-process stand-in for the Export messages)."""
    loop = asyncio.get_running_loop()
    end = loop.time() + wait_s
    while True:
        ready = {d for d, h in hosts.items() if h.epoch == epoch}
        if len(ready) == len(hosts) or loop.time() >= end:
            return ready
        await asyncio.sleep(poll_s)


async def exact_clear(epoch: int, held: list[HeldArrival], hosts: Mapping[str, DomainHost], topology: Topology,
                      table: ServiceTable, rtt_min_s: Mapping[frozenset, float], *, tokens_per_demand: float,
                      delta_s: float, now: Callable[[], float] = time.time, wait_s: float | None = None,
                      poll_s: float = 0.005, gov0: bool = False, fed0: bool = False,
                      excluded: frozenset = frozenset(), concurrent_reserve: bool = False, tag: int | None = None,
                      sub: int = 0, used: dict | None = None) -> ExactClearing:
    """Clear epoch-k bids at tick k + 1 (N-3) on the clearing-time snapshot, then Reserve and Commit under tag k + 1.

    EXA-I: ``tag`` k and ``sub`` j clear epoch k's arrivals before start(k) + j x I instead. ``used`` is the tag's
    remaining-units ledger: the solve's counts are max(0, export - used), and every attempted award adds its blocks
    to it in place (conservative: an award a host then refuses stays counted).

    A domain whose export misses the wait cap contributes count 0 (its routes are not offered).
    Each menu uses the remaining deadline, batching wait included (F-12); the logged
    arrival carries that remaining deadline, so the menu replays from the record.

    ``concurrent_reserve`` (the domain broker, whose hosts are thread-safe: a locked local host and HTTP peers)
    reserves every award at once: the awards fit the counts together, and one after another the round trips grow
    with the number of awards and run past the next tick (``epoch_skew``).
    """
    gov0 = gov0 or any(h.flags.gov0 for h in hosts.values())
    fed0 = fed0 or any(h.flags.fed0 for h in hosts.values())
    tag = epoch + 1 if tag is None else tag
    ready = await await_tick(hosts, tag, exa_wait_s(delta_s) if wait_s is None else wait_s, poll_s)
    left = used or {}
    counts = {b: (max(0, h.counts[b] - left.get(b, 0)) if d in ready else 0)
              for d, h in hosts.items() for b in h.blocks}
    view = EpochView.snapshot(tag, counts, {b: 0.0 for b in counts}, topology, table, rtt_min_s, tokens_per_demand,
                              price_t={d: hosts[d].t_tick for d in ready}, excluded=frozenset(excluded))
    t_clear = now()
    arrivals, bids, why = [], [], {}
    room = lambda x: all(counts.get(b, 0) > 0 for b in x.blocks)
    items = [_unwrap(h.request, epoch) for h in held]
    for h, (req, frag) in zip(held, items):
        r = dataclasses.replace(req, deadline_ms=req.deadline_ms - 1000 * (t_clear - h.t_arrival))
        probe = _probe(r, frag, h.t_arrival, req.deadline_ms)
        offer = [frag.route] if frag else admissible_routes(r, topology, gov0=gov0, fed0=fed0)
        menu = view.menu(probe, offer)
        arrivals.append(dataclasses.replace(probe, menu=[MenuEntry(route_id(x), x.blocks) for x in menu]))
        bids.append(exact.Bid(r.req_id, r.agent_id, r.value, tuple(menu)))
        if not menu:
            full = offer if frag else admissible_routes(r, topology, gov0=True, fed0=fed0)
            uncapped = [] if frag else view.menu(probe, full)
            why[r.req_id] = "residency" if any(room(x) for x in uncapped) else empty_menu_reason(view, probe, full)
        else:  # EXA posts no price: a bid with room the welfare solve left out was not awarded
            why[r.req_id] = "not_awarded" if any(room(x) for x in menu) else "capacity"
    alloc = exact.solve_welfare(bids, counts)
    pay = exact.vcg_payments(bids, counts, alloc)
    routes = [alloc.routes[b.req_id] for b in bids]
    ages = [view.price_age_ms(r.domains if r else {b[0] for x in bid.routes for b in x.blocks}, now())
            for r, bid in zip(routes, bids)]
    jobs = [(r, bid.req_id, _route_stages(r, req, frag), req) for r, bid, (req, frag) in zip(routes, bids, items) if r]
    if used is not None:
        for r, *_ in jobs:
            for b in r.blocks:
                used[b] = used.get(b, 0) + 1
    got = await asyncio.to_thread(reserve_routes, jobs, hosts, tag, concurrent=True) if concurrent_reserve \
        else reserve_routes(jobs, hosts, tag)
    if (exc := next((x for x in got if isinstance(x, Exception)), None)) is not None:
        for (route, rid, _, _), x in zip(jobs, got):  # the clearing fails: no award stays committed, unlaunched
            if not isinstance(x, Exception) and x[1] is None:
                uncommit_route(route, rid, hosts)
        raise exc
    got = iter(got)
    taken = [next(got) if r else (None, None) for r in routes]
    decisions, charged = [], {}
    for bid, route, age, (stage_vms, fail) in zip(bids, routes, ages, taken):
        if route is None:
            decisions.append(Decision(bid.req_id, None, None, None, why[bid.req_id], price_age_ms=age))
            continue
        if fail is not None:
            decisions.append(Decision(bid.req_id, None, None, None, fail, price_age_ms=age))
            continue
        charged[bid.agent_id] = pay[bid.agent_id]  # VCG is per agent: logged once, on the record
        decisions.append(Decision(bid.req_id, route_id(route), None, None, None, stage_vms, age))
    return ExactClearing(tag, ready, t_clear, arrivals, decisions, alloc.prices, alloc.welfare, alloc.integral,
                         alloc.solver, charged, counts, sub)
