"""Host-side admission ledger and the atomic multi-domain route reservation (07b V5; 15 section 1).

Each domain host owns its blocks. At tick k it computes its export (C_v - O_v,
``cloud_count`` under a 150 ms budget with an exact/fallback flag), its block
prices (R-4 as corrected: ``used`` = admitted, unreleased pipelines in the
block, ``full`` = used + the exported count, u = used / full)
and opens the epoch-k budget = the count.

F-1: a hold decrements the budget; only the abort of an uncommitted hold (or
its ttl lapse) restores it; a completion frees O_v for the next export and
never raises the current budget. An uncommitted hold does not survive its
epoch's tick. A Reserve whose tag is not the host's epoch is refused with
``epoch_skew``. Commit writes O_v and assigns each model stage its VM.

The origin edge broker coordinates (``DomainHost.admit``): snapshot menu,
posted choice, then Reserve on every block of the route (edge first, then C)
and Commit all, or Abort every hold taken: the route is ONE item (13 B-1).
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import time
from dataclasses import dataclass
from typing import Callable, Mapping

from src.broker.route_dispatch import segments
from src.market import exact
from src.market.allocators import REJECT_REASONS, EpochView, PostedAllocator  # noqa: F401 (re-export)
from src.market.export import (
    CommittedWork,
    ServiceTable,
    domain_export_flagged,
    residuals,
    stage_key,
)
from src.market.pricing import DEFAULT_MAX_FACTOR, block_price, route_price, unit_cost
from src.market.routes import TEMPLATES, Block, Route, Topology, admissible_routes, stage_class
from src.measurement.epoch_clock import EPOCH_SKEW
from src.measurement.epoch_log import Arrival, Decision, EpochRecord, MenuEntry

CLOUD_COUNT_BUDGET_S = 0.15  # 12-PLAN V4 ruling: per tick
DEFAULT_TTL_S = 0.5


def route_id(route: Route) -> str:
    return "/".join(route.key)


@dataclass
class _Hold:
    block: Block
    req_id: str
    expires: float


class DomainHost:
    """One domain's authoritative budgets, prices and ledger O_v over its VMs."""

    def __init__(self, domain: str, topology: Topology, capacity: Mapping[str, float], table: ServiceTable,
                 recipes: Mapping, *, tokens_per_demand: float, onset: float = 0.0,
                 max_factor: float = DEFAULT_MAX_FACTOR, count_budget_s: float | None = CLOUD_COUNT_BUDGET_S,
                 ttl_s: float = DEFAULT_TTL_S, now: Callable[[], float] = time.time, run_id: str = "",
                 epoch_s: float = 2.0) -> None:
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
        self.epoch: int | None = None
        self.t_tick: float | None = None
        self.counts: dict[Block, int] = {}
        self.budget: dict[Block, int] = {}
        self.prices: dict[Block, float] = {}
        self._s: dict = {}

    # ------------------------------------------------------------------ tick

    def tick(self, epoch: int, weights: tuple[float, float] = (1.0, 1.0)) -> EpochRecord:
        self._holds.clear()  # never restored into the new budget
        self._s = {v: dict(self.table[v]) for v in self.vms}
        counts, exact = domain_export_flagged(self.domain, self.topology, self.capacity, self.work, self.recipes,
                                              self._s, weights, time_budget_s=self.count_budget_s)
        used = {b: len(self.live[b]) for b in self.blocks}
        full = {b: used[b] + counts[b] for b in self.blocks}  # the export is net of committed work (R-4)
        prices = {b: block_price(unit_cost(self.recipes.get(b, []), self._s, self.vms), used[b], full[b],
                                 self.onset, self.max_factor) for b in self.blocks}
        self.epoch, self.counts, self.budget, self.prices = epoch, counts, dict(counts), prices
        self.t_tick = self.now()
        return EpochRecord(
            run_id=self.run_id, domain=self.domain, epoch=epoch, t_tick=self.t_tick, epoch_s=self.epoch_s,
            capacity_s=dict(self.capacity), outstanding_s={v: self.work.outstanding(v) for v in self.vms},
            residuals_s=residuals(self.capacity, self.work), service_s=self._s, recipes=self.recipes,
            export=counts, full=full, prices=prices, used=used, export_exact=exact, weights=tuple(weights))

    # ------------------------------------------------------------ two phase

    def _expire(self) -> None:
        t = self.now()
        for hid in [h for h, x in self._holds.items() if x.expires <= t]:
            self.abort(hid)

    def budget_of(self, block: Block) -> int:
        self._expire()
        return self.budget.get(block, 0)

    def reserve(self, block: Block, req_id: str, tag: int) -> tuple[str | None, str | None]:
        if tag != self.epoch:
            return None, EPOCH_SKEW
        if self.budget_of(block) <= 0:
            return None, "capacity"
        self.budget[block] -= 1
        hid = f"{self.domain}/{next(self._ids)}"
        self._holds[hid] = _Hold(block, req_id, self.now() + self.ttl_s)
        return hid, None

    def alive(self, hid: str) -> bool:
        self._expire()
        return hid in self._holds

    def abort(self, hid: str) -> None:
        """Restore the budget of an uncommitted hold; a no-op for a committed or dropped one."""
        h = self._holds.pop(hid, None)
        if h is not None:
            self.budget[h.block] += 1

    def commit(self, hid: str, stages) -> dict[str, str] | None:
        """Write the hold's model stages into O_v, each on its VM; None if the hold is gone."""
        if not self.alive(hid):
            return None
        h = self._holds.pop(hid)
        self.live[h.block].add(h.req_id)
        placed = self._assign(stages)
        self.work.commit(h.req_id, placed)
        return {sid: vm for sid, (vm, _) in placed.items()}

    def _assign(self, stages) -> dict[str, tuple[str, float]]:
        """Worst fit decreasing over the tick's residuals: largest stage to the VM left with most room."""
        left = residuals(self.capacity, self.work)
        keyed = [(s, stage_key(s, self.tpd)) for s in stages if stage_class(s) == "model"]
        out = {}
        for s, k in sorted(keyed, key=lambda sk: -max(self._s[v][sk[1]] for v in self.vms)):
            v = max(self.vms, key=lambda v: left[v] - self._s[v][k])
            left[v] -= self._s[v][k]
            out[s.id] = (v, self._s[v][k])
        return out

    # ------------------------------------------------------------- release

    def release(self, req_id: str) -> None:
        """Completion or failure: O_v drops at once; the epoch budget does not move (F-1)."""
        self.work.release(req_id)
        for s in self.live.values():
            s.discard(req_id)

    def complete_stage(self, req_id: str, stage_id: str) -> None:
        self.work.remove(req_id, stage_id)

    # --------------------------------------------------------- coordinator

    def admit(self, request, view: EpochView, hosts: Mapping[str, "DomainHost"], *, gov0: bool = False,
              fed0: bool = False, allocator: PostedAllocator | None = None) -> tuple[Arrival, Decision]:
        """Posted admission of one arrival at its origin edge, under the view's epoch tag."""
        if request.origin != self.domain:
            raise ValueError(f"{request.req_id} originates at {request.origin}, not {self.domain}")
        menu = view.menu(request, admissible_routes(request, self.topology, gov0=gov0, fed0=fed0))
        uncapped = view.menu(request, admissible_routes(request, self.topology, gov0=True, fed0=fed0))
        arrival = Arrival(request.req_id, request.agent_id, request.template, request.origin, request.value,
                          request.deadline_ms, request.sovereign, [MenuEntry(route_id(r), r.blocks) for r in menu],
                          getattr(request, "parent_id", None), t_arrival=self.now())
        route, why = (allocator or PostedAllocator()).choose(request, menu, view, uncapped)
        age = view.price_age_ms(route.domains if route else {b[0] for r in menu for b in r.blocks}, self.now())
        if route is not None:
            dag = TEMPLATES[request.template]()
            stages = {d: [dag.get_stage(s) for s in ids] for d, ids in segments(dag, route)}
            stage_vms, why = reserve_route(route, request.req_id, view.epoch, hosts, stages)
            if why is None:
                return arrival, Decision(request.req_id, route_id(route), route_price(route, view.prices), None, None,
                                         stage_vms, age)
        return arrival, Decision(request.req_id, None, None, None, why, price_age_ms=age)


def reserve_route(route: Route, req_id: str, epoch: int, hosts: Mapping[str, DomainHost],
                  stages: Mapping[str, list]) -> tuple[dict[str, str] | None, str | None]:
    """Reserve every block in route order, then Commit all; any refusal aborts every hold taken."""
    held = []
    for b in route.blocks:
        hid, why = hosts[b[0]].reserve(b, req_id, epoch)
        if hid is None:
            break
        held.append((hosts[b[0]], hid))
    else:
        if all(h.alive(x) for h, x in held):
            vms: dict[str, str] = {}
            for h, x in held:
                vms.update(h.commit(x, stages.get(h.domain, [])))
            return vms, None
        why = "capacity"  # a hold lapsed before commit
    for h, x in held:
        h.abort(x)
    return None, why


def epoch_view(hosts: Mapping[str, DomainHost], topology: Topology, table: ServiceTable,
               rtt_min_s: Mapping[frozenset, float], tokens_per_demand: float, **kw) -> EpochView:
    """The ingress's view at the tick: every host's tick counts and prices (in-process stand-in for Exports)."""
    epochs = {h.epoch for h in hosts.values()}
    if len(epochs) != 1:
        raise ValueError(f"hosts are in different epochs: {sorted(epochs)}")
    counts = {b: n for h in hosts.values() for b, n in h.counts.items()}
    prices = {b: p for h in hosts.values() for b, p in h.prices.items()}
    kw.setdefault("price_t", {d: h.t_tick for d, h in hosts.items()})
    return EpochView.snapshot(epochs.pop(), counts, prices, topology, table, rtt_min_s, tokens_per_demand, **kw)


# ------------------------------------------------------------ exact arm (V6)

EXA_WAIT_CAP_S = 0.5


def exa_wait_s(delta_s: float) -> float:
    """How long the clearer waits for the tick-(k+1) exports: min(Delta / 4, 500 ms) (15 section 1)."""
    return min(delta_s / 4, EXA_WAIT_CAP_S)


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

    def take(self, epoch: int) -> list[HeldArrival]:
        out = [h for h in self._held if h.epoch == epoch]
        self._held = [h for h in self._held if h.epoch != epoch]
        return out


@dataclass(frozen=True)
class ExactClearing:
    epoch: int  # k + 1: the tag the awards reserve under
    ready: set  # domains whose tick-(k+1) export arrived inside the wait cap
    t_clear: float
    arrivals: list[Arrival]
    decisions: list[Decision]
    prices: dict[Block, float]  # block duals (G-3)
    welfare: float
    integral: bool
    solver: str
    payments: dict[str, float]  # agent id -> Clarke payment, agents with a committed award only

    def record(self, run_id: str, t_tick: float, epoch_s: float = 2.0) -> EpochRecord:
        """The clearer's own line, ``epochs-exa.jsonl``: clearing prices, arrivals, decisions, agent VCG payments."""
        return EpochRecord(run_id=run_id, domain="exa", epoch=self.epoch, t_tick=t_tick, epoch_s=epoch_s,
                           prices=dict(self.prices), arrivals=list(self.arrivals), decisions=list(self.decisions),
                           integral=self.integral, solver=self.solver, ready=sorted(self.ready),
                           t_clear=self.t_clear, vcg_payments=dict(self.payments))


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
                      poll_s: float = 0.005, gov0: bool = False, fed0: bool = False) -> ExactClearing:
    """Clear epoch-k bids at tick k + 1 (N-3) on the clearing-time snapshot, then Reserve and Commit under tag k + 1.

    A domain whose export misses the wait cap contributes count 0 (its routes are not offered).
    Each menu uses the remaining deadline, batching wait included (F-12); the logged
    arrival carries that remaining deadline, so the menu replays from the record.
    """
    tag = epoch + 1
    ready = await await_tick(hosts, tag, exa_wait_s(delta_s) if wait_s is None else wait_s, poll_s)
    counts = {b: (h.counts[b] if d in ready else 0) for d, h in hosts.items() for b in h.blocks}
    view = EpochView.snapshot(tag, counts, {b: 0.0 for b in counts}, topology, table, rtt_min_s, tokens_per_demand,
                              price_t={d: hosts[d].t_tick for d in ready})
    t_clear = now()
    arrivals, bids, why = [], [], {}
    room = lambda x: all(counts.get(b, 0) > 0 for b in x.blocks)
    for h in held:
        r = dataclasses.replace(h.request, deadline_ms=h.request.deadline_ms - 1000 * (t_clear - h.t_arrival))
        menu = view.menu(r, admissible_routes(r, topology, gov0=gov0, fed0=fed0))
        arrivals.append(Arrival(r.req_id, r.agent_id, r.template, r.origin, r.value, r.deadline_ms, r.sovereign,
                                [MenuEntry(route_id(x), x.blocks) for x in menu], getattr(r, "parent_id", None),
                                h.request.deadline_ms, h.t_arrival))
        bids.append(exact.Bid(r.req_id, r.agent_id, r.value, tuple(menu)))
        if not menu:
            uncapped = view.menu(r, admissible_routes(r, topology, gov0=True, fed0=fed0))
            why[r.req_id] = "sovereignty" if any(room(x) for x in uncapped) else "deadline"
        else:
            why[r.req_id] = "priced_out" if any(room(x) for x in menu) else "capacity"
    alloc = exact.solve_welfare(bids, counts)
    pay = exact.vcg_payments(bids, counts, alloc)
    decisions, charged = [], {}
    for h, bid in zip(held, bids):
        route = alloc.routes[bid.req_id]
        age = view.price_age_ms(route.domains if route else {b[0] for r in bid.routes for b in r.blocks}, now())
        if route is None:
            decisions.append(Decision(bid.req_id, None, None, None, why[bid.req_id], price_age_ms=age))
            continue
        dag = TEMPLATES[h.request.template]()
        stages = {d: [dag.get_stage(s) for s in ids] for d, ids in segments(dag, route)}
        stage_vms, fail = reserve_route(route, bid.req_id, tag, hosts, stages)
        if fail is not None:
            decisions.append(Decision(bid.req_id, None, None, None, fail, price_age_ms=age))
            continue
        charged[bid.agent_id] = pay[bid.agent_id]  # VCG is per agent: logged once, on the record
        decisions.append(Decision(bid.req_id, route_id(route), None, None, None, stage_vms, age))
    return ExactClearing(tag, ready, t_clear, arrivals, decisions, alloc.prices, alloc.welfare, alloc.integral,
                         alloc.solver, charged)
