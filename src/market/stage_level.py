"""SL2, the stage-level arm on the v2 DomainBroker (ARM=SL2; 12-PLAN V10s ruling 3; 15 section 3.3; 13 I-4).

SL is the ablation of the route-item factor: it differs from DEP only in item granularity. Each model
stage is an item, priced at its host domain's posted price for its stage type; the domain exports its
stage-type prices and residual thread-seconds in the per-epoch Export (federation and staleness as DEP); the
origin edge buys every stage of a pipeline in one atomic two-phase reservation (as DEP's route), each stage at
the domain of its tier that minimises posted price plus hand-off RTT (v1's SL rule, 07b), under the same caps,
measured RTT minima and value test as DEP (value a_tau = kappa x demand covers the summed stage prices).

Prices. Per stage type t of the domain's tier: unit_t x g(u), unit_t = mean service seconds of the t stages of
the templates at the domain's slowest VM (``pricing.unit_cost`` per type), g DEP's congestion index with
u = committed / capacity thread-seconds at the tick. Logged as ``stage_type_posted_price``; SL has no clearing
price. A pipeline's stages may run at both edges (a crossing placement), so SL is outside the proved region and
every SL record says so; no existence or clearing claim attaches.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping

from src.market.allocators import EpochView
from src.market.export import ServiceTable, stage_key
from src.market.pricing import DEFAULT_MAX_FACTOR, block_price
from src.market.routes import TEMPLATES, Topology, stage_class, tier_segments


def domain_vms(domain: str, topology: Topology) -> tuple[str, ...]:
    return (topology.edges[domain].vm,) if domain in topology.edges else tuple(topology.clouds[domain].vms)


def stage_type_prices(domain: str, topology: Topology, table: ServiceTable, tokens_per_demand: float,
                      used_s: float, full_s: float, onset: float = 0.0,
                      max_factor: float = DEFAULT_MAX_FACTOR) -> dict[str, float]:
    """{stage type: posted price} over the model stage types of the domain's tier."""
    tier = "edge" if domain in topology.edges else "cloud"
    keys: dict[str, set] = defaultdict(set)
    for f in TEMPLATES.values():
        dag = f()
        for sid in tier_segments(dag)[tier]:
            s = dag.get_stage(sid)
            if stage_class(s) == "model":
                keys[s.stage_type].add(stage_key(s, tokens_per_demand))
    vms = domain_vms(domain, topology)
    unit = {t: max(sum(table[v][k] for k in ks) / len(ks) for v in vms) for t, ks in keys.items()}
    return {t: block_price(u, used_s, full_s, onset, max_factor) for t, u in unit.items()}


@dataclass(frozen=True)
class SlPlan:
    stage_domain: dict  # stage id -> host domain ("local" for DU stages)
    price: float  # summed posted prices of the model stages
    reason: str | None  # None = feasible on the snapshot
    route_id: str | None = None  # "sl/<template>/<origin>/<domains in hand-off order, + joined>"


def plan(request, view: EpochView, prices: Mapping[str, Mapping[str, float]], residual_s: Mapping[str, float],
         table: ServiceTable, topology: Topology, *, gov0: bool = False, depr: bool = False) -> SlPlan:
    """The origin's stage-level purchase on the tick-k snapshot: posted prices and residual thread-seconds per VM
    from the Exports, s-hat per VM (``table``) and per domain (``view``), RTT minima (``view``). ``depr`` (DEPR-SL):
    DEPR's order in place of the cheapest domain, an edge stage at the origin while it has room, else at an edge
    drawn (seeded by the request, as DEPR's) among the others with room; the value test is unchanged."""
    dag = TEMPLATES[request.template]()
    tier_of = {s: t for t, ids in tier_segments(dag).items() for s in ids}
    origin, tpd = request.origin, view.tokens_per_demand
    parent = topology.edges[origin].parent
    edges = [origin] + [e for e in topology.edges if e != origin]
    capped = bool(request.sovereign) and not gov0
    added: dict[str, float] = defaultdict(float)
    where: dict[str, str] = {}
    fin: dict[str, float] = {}
    price = 0.0
    rng = random.Random(f"{request.req_id}/{request.value!r}") if depr else None

    def hop(a: str, b: str) -> float:
        a, b = (origin if x == "local" else x for x in (a, b))
        return 0.0 if a == b else view.rtt_min_s.get(frozenset({a, b}), math.inf)

    for sid in dag.topological_sort():
        stage, tier = dag.get_stage(sid), tier_of[sid]
        model = stage_class(stage) == "model"
        preds = dag.predecessors(sid)
        need = (lambda v: table[v][stage_key(stage, tpd)]) if model else (lambda v: 0.0)

        def fits(d: str) -> bool:
            if d in view.excluded:
                return False
            return not model or any(residual_s.get(v, 0.0) - added[v] >= need(v) - 1e-12 for v in domain_vms(d, topology))

        def handoff(d: str) -> float:
            return max((hop(where[p], d) for p in preds), default=hop("local", d))

        def cost(d: str) -> float:
            return (prices[d][stage.stage_type] if model else 0.0) + handoff(d)

        cands = ["local"] if tier == "local" else [parent] if tier == "cloud" else (edges[:1] if capped else edges)
        ok = [d for d in cands if fits(d)]
        if not ok:
            why = "sovereignty" if tier == "edge" and any(fits(d) for d in edges if d not in cands) else "capacity"
            return SlPlan(where, price, why)
        if depr and tier == "edge":
            d = origin if origin in ok else rng.choice(sorted(ok))
        else:
            d = min(ok, key=cost)  # ties to the origin edge (candidate order)
        where[sid] = d
        start = max((fin[p] + hop(where[p], d) for p in preds), default=hop("local", d))
        fin[sid] = start + view.stage_s(origin if d == "local" else d, stage)  # zero queue
        if model:
            v = max(domain_vms(d, topology), key=lambda v: residual_s.get(v, 0.0) - added[v] - need(v))
            added[v] += need(v)
            price += prices[d][stage.stage_type]
    if 1000 * max(fin.values()) > request.deadline_ms:
        return SlPlan(where, price, "deadline")
    if price > request.value:
        return SlPlan(where, price, "priced_out")
    domains = tuple(dict.fromkeys(d for d in where.values() if d != "local"))
    return SlPlan(where, price, None, f"sl/{request.template}/{origin}/{'+'.join(domains)}")
