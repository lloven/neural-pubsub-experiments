"""The exact arm (EXA, 07b V6; 15 section 1): one epoch's welfare problem over the exposed region.

max sum_i v_i x_ir  s.t.  sum_r x_ir <= 1 per request,  sum_{r contains b} x_ir <= count_b per block,
0 <= x <= 1. One route per request; v_i is route-independent (K-3). On the
nested family the matrix is TU (05b Q2 (a), I6), so HiGHS (``linprog``) returns
an integral vertex; integrality is asserted to 1e-9 and ``milp`` is the logged
fallback. VCG is the Clarke pivot at agent level (remove the agent's every
request and re-solve; P1 Prop. 2 (iii)); clearing prices are the LP's block
duals (G-3), so every block with spare count is at reserve 0 by complementary
slackness. Values and prices are in calibrated service-seconds (K-1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from src.market.routes import Block, Route

INT_TOL = 1e-9
RESERVE = 0.0


@dataclass(frozen=True)
class Bid:
    req_id: str
    agent_id: str
    value: float
    routes: tuple[Route, ...]  # the clearing-time snapshot menu


@dataclass(frozen=True)
class Allocation:
    routes: dict[str, Route | None]  # req_id -> awarded route
    welfare: float
    prices: dict[Block, float]  # block duals of the LP
    integral: bool  # False = the LP vertex was fractional and milp decided
    solver: str  # "linprog" or "milp"


def _program(bids: Sequence[Bid], counts: Mapping[Block, int]):
    cols = [(i, r) for i, b in enumerate(bids) for r in b.routes]
    blocks = sorted(set(counts) | {x for _, r in cols for x in r.blocks})
    row = {b: len(bids) + j for j, b in enumerate(blocks)}
    A = np.zeros((len(bids) + len(blocks), len(cols)))
    for j, (i, r) in enumerate(cols):
        A[i, j] = 1.0
        for b in r.blocks:
            A[row[b], j] = 1.0
    ub = np.array([1.0] * len(bids) + [float(counts.get(b, 0)) for b in blocks])
    c = -np.array([bids[i].value for i, _ in cols])
    return cols, blocks, A, ub, c


def solve_welfare(bids: Sequence[Bid], counts: Mapping[Block, int]) -> Allocation:
    cols, blocks, A, ub, c = _program(bids, counts)
    if not cols:
        return Allocation({b.req_id: None for b in bids}, 0.0, {b: RESERVE for b in blocks}, True, "linprog")
    res = linprog(c, A_ub=A, b_ub=ub, bounds=(0, 1), method="highs")
    if res.status != 0:
        raise RuntimeError(f"welfare LP failed: {res.message}")
    prices = {b: max(RESERVE, -float(res.ineqlin.marginals[len(bids) + j])) for j, b in enumerate(blocks)}
    x, integral, solver = res.x, bool(np.all(np.abs(res.x - np.round(res.x)) <= INT_TOL)), "linprog"
    if not integral:
        m = milp(c, constraints=LinearConstraint(A, -np.inf, ub), integrality=np.ones(len(cols)), bounds=Bounds(0, 1))
        if m.status != 0:
            raise RuntimeError(f"welfare MILP failed: {m.message}")
        x, solver = m.x, "milp"
    routes: dict[str, Route | None] = {b.req_id: None for b in bids}
    welfare = 0.0
    for j, (i, r) in enumerate(cols):
        if x[j] > 0.5:
            routes[bids[i].req_id] = r
            welfare += bids[i].value
    return Allocation(routes, welfare, prices, integral, solver)


def vcg_payments(bids: Sequence[Bid], counts: Mapping[Block, int], alloc: Allocation) -> dict[str, float]:
    """Clarke pivot per agent: W*(without the agent) minus the others' welfare in the chosen allocation."""
    pay = {}
    for agent in dict.fromkeys(b.agent_id for b in bids):
        own = sum(b.value for b in bids if b.agent_id == agent and alloc.routes[b.req_id] is not None)
        if own == 0.0:
            pay[agent] = 0.0
            continue
        others = [b for b in bids if b.agent_id != agent]
        pay[agent] = solve_welfare(others, counts).welfare - (alloc.welfare - own)
    return pay


def clearing_prices(bids: Sequence[Bid], counts: Mapping[Block, int], alloc: Allocation) -> dict[Block, float]:
    """Block prices from the LP duals (G-3); a route's price is the sum over its blocks."""
    return dict(alloc.prices)
