"""One epoch's view of the market and the posted allocation rule (07b V5; 15 section 1).

``EpochView`` is frozen at the tick-k snapshot (N-2): exported counts and posted
prices per block, s-hat per domain and stage key, RTT minima per hop. Menus and
prices read only the view, so they cannot move inside the epoch. A route is
deadline-admissible iff its zero-queue critical path at the snapshot s-hat plus
its RTT minimum meets the deadline (K-3: latency enters only through the menu).

``Allocator`` is the shared protocol (15 section 4.2) that the exact arm and
CBBA implement; the posted rule decides one arrival at a time (``choose``) and
the host-side reservation lives in ``src.broker.admission``.
"""

from __future__ import annotations

import dataclasses
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Protocol

from src.market.export import ServiceTable, StageKey, stage_key
from src.market.pricing import route_price
from src.market.routes import TEMPLATES, Block, Route, Topology, stage_class
from src.workload.schedules import critical_path_s, route_rtt_s

#: Every reject reason a v2 decision logs: a Reserve under a stale tag; the value below the route's posted price;
#: no route meets the deadline; no menu route has room; the residency cap removed the only route with room; every
#: deadline-feasible route crosses a stale peer; a Reserve call lost in transport; an arrival of a skipped epoch
#: whose deadline lapsed; an EXA bid with room the welfare solve did not award.
REJECT_REASONS = ("epoch_skew", "priced_out", "deadline", "capacity", "residency", "stale_peer", "transport",
                  "epoch_skipped", "not_awarded")
DEFAULT_LIGHT_S_PER_DEMAND = 0.1  # WORKER_LIGHT_MS_PER_DEMAND default, 100 ms


@dataclass(frozen=True)
class EpochView:
    epoch: int
    counts: dict[Block, int]
    prices: dict[Block, float]
    stage_table: dict[str, dict[StageKey, float]]  # domain -> stage key -> s-hat at the tick
    rtt_min_s: dict[frozenset, float]
    tokens_per_demand: float
    light_s_per_demand: float = DEFAULT_LIGHT_S_PER_DEMAND
    device_s_per_demand: float = DEFAULT_LIGHT_S_PER_DEMAND
    export_age_ms: dict[str, float] = field(default_factory=dict)
    price_t: dict[str, float] = field(default_factory=dict)  # domain -> tick time of its snapshot prices
    bids: tuple = ()  # batched arms (EXA, CBBA): the epoch's requests
    excluded: frozenset = frozenset()  # stale peers (no Export for stale_peer_epochs x Delta): on no route

    @classmethod
    def snapshot(cls, epoch: int, counts: Mapping[Block, int], prices: Mapping[Block, float], topology: Topology,
                 table: ServiceTable, rtt_min_s: Mapping[frozenset, float], tokens_per_demand: float,
                 **kw) -> "EpochView":
        """Copy everything; a cloud domain's s-hat is its faster VM's (V7 ruling 6: minimum critical path)."""
        st = {e: dict(table[site.vm]) for e, site in topology.edges.items()}
        for c, cloud in topology.clouds.items():
            keys = set().union(*(table[v] for v in cloud.vms))
            st[c] = {k: min(table[v][k] for v in cloud.vms if k in table[v]) for k in keys}
        return cls(epoch, dict(counts), dict(prices), st, dict(rtt_min_s), tokens_per_demand, **kw)

    def stage_s(self, domain: str, stage) -> float:
        kind = stage_class(stage)
        if kind == "device":
            return stage.computational_demand * self.device_s_per_demand
        if kind == "light":
            return stage.computational_demand * self.light_s_per_demand
        return self.stage_table[domain][stage_key(stage, self.tokens_per_demand)]

    def latency_ms(self, route: Route, request) -> float:
        """Estimated critical path plus RTT minimum; an unprobed hop is infinite.

        A fragment route runs ``request.stages`` in its leaf's domain right after the
        parent's last market stage there, so it has no hand-off RTT (V7 ruling 3).
        """
        if route.kind == "frag":
            return 1000 * sum(self.stage_s(route.domains[-1], s) for s in request.stages)
        dag = TEMPLATES[request.template]()
        rtt = defaultdict(lambda: math.inf, self.rtt_min_s)
        return 1000 * (critical_path_s(dag, route, request.origin, self.stage_s) + route_rtt_s(route, request.origin, rtt))

    def price_age_ms(self, domains, now: float) -> float | None:
        """Age at ``now`` of the oldest snapshot price among ``domains`` (all, if none of them is known)."""
        ts = [self.price_t[d] for d in domains if d in self.price_t] or list(self.price_t.values())
        return 1000 * (now - min(ts)) if ts else None

    def menu(self, request, routes: list[Route]) -> list[Route]:
        """The snapshot menu R_i: routes that meet the deadline at the tick-k estimates and cross no stale peer."""
        return [r for r in routes if not self.excluded.intersection(r.domains)
                and self.latency_ms(r, request) <= request.deadline_ms]


class Allocator(Protocol):
    def allocate(self, view: EpochView) -> dict[str, Route | None]: ...


def empty_menu_reason(view: EpochView, request, routes) -> str:
    """Why *routes* leave an empty snapshot menu: ``stale_peer`` if one of them meets the deadline but crosses a
    stale peer, else ``deadline``."""
    if view.excluded and EpochView.menu(dataclasses.replace(view, excluded=frozenset()), request, routes):
        return "stale_peer"
    return "deadline"


def _no_room(menu: list[Route], uncapped, room, empty: str = "deadline") -> str:
    """Reject reason when no menu route has room: the cap removed the only feasible route, or none fits; an empty
    menu takes *empty* (``empty_menu_reason``)."""
    if any(room(r) for r in uncapped if r not in menu):
        return "residency"
    return "capacity" if menu else empty


class PostedAllocator:
    """Cheapest route with room on the snapshot menu (ties to lower RTT), if the value covers its price."""

    priced = True

    def choose(self, request, menu: list[Route], view: EpochView,
               uncapped: list[Route] = (), empty: str = "deadline") -> tuple[Route | None, str | None]:
        """``menu`` and ``uncapped`` are snapshot menus with and without the residency cap; ``empty``: the reason
        of an empty menu."""
        room = lambda r: all(view.counts.get(b, 0) > 0 for b in r.blocks)
        feasible = [r for r in menu if room(r)]
        if not feasible:
            return None, _no_room(menu, uncapped, room, empty)
        best = min(feasible, key=lambda r: (route_price(r, view.prices), view.latency_ms(r, request)))
        if route_price(best, view.prices) > request.value:
            return None, "priced_out"
        return best, None


class CapacityFirstFitAllocator:
    """MKT0 (15 section 3.3): prices and value test off; the origin edge's route if every block on it
    has budget at the snapshot, else the other edge's (menu order). The host reserve stays atomic."""

    priced = False

    def choose(self, request, menu: list[Route], view: EpochView,
               uncapped: list[Route] = (), empty: str = "deadline") -> tuple[Route | None, str | None]:
        room = lambda r: all(view.counts.get(b, 0) > 0 for b in r.blocks)
        feasible = self._order(request, [r for r in menu if room(r)])
        return (feasible[0], None) if feasible else (None, _no_room(menu, uncapped, room, empty))

    def _order(self, request, feasible: list[Route]) -> list[Route]:
        return sorted(feasible, key=lambda r: r.edge != request.origin)


class PostedFirstFitAllocator(CapacityFirstFitAllocator):
    """DEPF: MKT0's route (origin edge first among routes with room, else menu order), then DEP's value
    test on that route only; prices are charged. Separates route choice by price from admission by price."""

    priced = True

    def choose(self, request, menu: list[Route], view: EpochView,
               uncapped: list[Route] = (), empty: str = "deadline") -> tuple[Route | None, str | None]:
        route, why = super().choose(request, menu, view, uncapped, empty)
        if route is not None and route_price(route, view.prices) > request.value:
            return None, "priced_out"
        return route, why


class PostedRandomFitAllocator(PostedFirstFitAllocator):
    """DEPR: DEPF with the reallocation-storm papers' random strategy (loven2022stormy): the origin edge's route if it
    has room, else the first menu route at an edge drawn uniformly among the other edges with room, then DEP's value
    test. The draw is seeded by the request (id and value), so a run's decisions replay."""

    def _order(self, request, feasible: list[Route]) -> list[Route]:
        home = [r for r in feasible if r.edge == request.origin]
        edges = sorted({r.edge for r in feasible} - {request.origin})
        if home or not edges:
            return home + [r for r in feasible if r.edge != request.origin]
        pick = random.Random(f"{request.req_id}/{request.value!r}").choice(edges)
        return [r for r in feasible if r.edge == pick] + [r for r in feasible if r.edge not in (pick, request.origin)]
