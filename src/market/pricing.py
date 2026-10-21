"""Posted block prices (07b V5; 15 M-1; 12-PLAN R-4) and route prices (13 B-1).

One congestion-indexed price per exported block, computed once per epoch at
the tick from the epoch-start snapshot and held for the epoch (F-1):
``used`` = admitted, unreleased pipelines in the block, ``full`` = used + the
block's exported count (the export is already net of committed work). Prices are in calibrated service-seconds (K-1); a route is
ONE item whose price is the sum of the block prices along it.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

from src.market.defaults import DEFAULT_MAX_FACTOR
from src.market.export import ServiceTable, recipe_seconds
from src.market.routes import Block, Route


def block_price(unit_cost: float, used: int, full: int, onset: float = 0.0,
                max_factor: float = DEFAULT_MAX_FACTOR) -> float:
    """unit_cost x g(u), u = used / full: g = 1 up to the onset, (1 - onset) / (1 - u) above, capped."""
    u = used / full if full > 0 else 1.0
    if u <= onset:
        return unit_cost
    g = max_factor if u >= 1.0 else min((1.0 - onset) / (1.0 - u), max_factor)
    return unit_cost * g


def unit_cost(recipes: list[Counter], table: ServiceTable, vms: Iterable[str]) -> float:
    """Mean in-block recipe in thread-seconds (16 section 2 item 7), at the block's slowest VM."""
    if not recipes:
        return 0.0
    return max(sum(recipe_seconds(r, table[v]) for r in recipes) / len(recipes) for v in vms)


def route_price(route: Route, prices: Mapping[Block, float]) -> float:
    """P1's induced leaf price: the sum of the block prices on the route."""
    return sum(prices[b] for b in route.blocks)
