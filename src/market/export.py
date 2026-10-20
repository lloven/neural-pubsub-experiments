"""Per-epoch export in thread-seconds with the F2 split (V3; 16 section 2 items 2-3).

Capacity per VM is C_v = P*_v x Delta thread-seconds. The ledger O_v is the
mean service time of every not-yet-completed model stage at v of every
admitted, unreleased pipeline, upstream stages included; a revocation removes
the skipped stage at once, and the export reads C_v - O_v at the tick (freed
work re-enters only through the next export, F-1).

A recipe is a Counter of stage keys (stage_type, n_tokens) over a block's
model stages; its seconds at VM v come from the injected service table
``table[v][key]`` (mean service time at P*_v; the bench fills it).

- Edge site (one pool): every mix of N pipelines packs iff N * max_a <= R, so
  counts are closed forms; F2 is the Prop. 5 box N_cb a_cb + N_eo a_eo <= R.
- Cloud (pooled VMs): the exact count (largest N such that every mix of N
  pipelines packs over the pools; stages of one pipeline may split across
  VMs), with the Any-Fit floor as a logged fallback. With one recipe it is
  the exact count; with several (templates plus a pending fragment) it is the
  inner count of Prop. 5.
``every_mix_packs`` and ``packs`` (item-level milp) are test oracles.
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter
from typing import Iterable, Mapping

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.market.routes import Block, Route, Topology, is_cloud_bound, stage_class, tier_segments

log = logging.getLogger(__name__)

StageKey = tuple[str, int]  # (stage_type, n_tokens)
ServiceTable = Mapping[str, Mapping[StageKey, float]]  # vm -> key -> mean seconds at P*


# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------


def stage_key(stage, tokens_per_demand: float) -> StageKey:
    """n_tokens = ceil(demand x tokens_per_demand), as the endpoint backend sends it."""
    return (stage.stage_type, max(1, math.ceil(stage.computational_demand * tokens_per_demand)))


def _model_recipe(stages: Iterable, tpd: float) -> Counter:
    return Counter(stage_key(s, tpd) for s in stages if stage_class(s) == "model")


def recipe_seconds(rec: Mapping[StageKey, int], table_v: Mapping[StageKey, float]) -> float:
    return sum(n * table_v[k] for k, n in rec.items())


def block_recipes(topology: Topology, templates: Mapping, tokens_per_demand: float,
                  fragments: Iterable[tuple[Route, list]] = ()) -> dict[Block, list[Counter]]:
    """Recipe set per exported block: workload templates plus pending fragments.

    ``fragments`` are (fragment route, explicit appended stage list) pairs; the
    fragment recipe enters the route's single block (C-only or edge-only leaf).
    """
    out: dict[Block, list[Counter]] = {}

    def add(block, rec):
        if rec and rec not in out.setdefault(block, []):
            out[block].append(rec)

    for factory in templates.values():
        dag = factory()
        seg = tier_segments(dag)
        edge = _model_recipe((dag.get_stage(s) for s in seg["edge"]), tokens_per_demand)
        cloud = _model_recipe((dag.get_stage(s) for s in seg["cloud"]), tokens_per_demand)
        for e, site in topology.edges.items():
            if is_cloud_bound(dag):
                add((e, "cb"), edge)
                add((site.parent, "all"), cloud)
            else:
                add((e, "eo"), edge)
    for route, stages in fragments:
        add(route.blocks[0], _model_recipe(stages, tokens_per_demand))
    return out


# ---------------------------------------------------------------------------
# Ledger O_v and residuals
# ---------------------------------------------------------------------------


class CommittedWork:
    """O_v: committed, unserved model-stage work per VM (A4)."""

    def __init__(self) -> None:
        self._open: dict[str, dict[str, tuple[str, float]]] = {}

    def commit(self, pipeline_id: str, stages: Mapping[str, tuple[str, float]]) -> None:
        """Admit a pipeline: stage_id -> (vm, mean service seconds), every model stage."""
        if pipeline_id in self._open:
            raise ValueError(f"pipeline {pipeline_id} already committed")
        self._open[pipeline_id] = dict(stages)

    def remove(self, pipeline_id: str, stage_id: str) -> None:
        """The stage completed (or was revoked); KeyError if it is not open."""
        del self._open[pipeline_id][stage_id]

    revoke = remove  # a skipped step leaves O_v at once

    def release(self, pipeline_id: str) -> None:
        self._open.pop(pipeline_id, None)

    def outstanding(self, vm: str) -> float:
        # ponytail: full scan per call; keep per-VM running sums if ticks get slow.
        return sum(s for st in self._open.values() for v, s in st.values() if v == vm)


def capacities(p_star: Mapping[str, float], epoch_s: float) -> dict[str, float]:
    """C_v = P*_v x Delta thread-seconds per epoch."""
    return {v: p * epoch_s for v, p in p_star.items()}


def residuals(capacity: Mapping[str, float], ledger: CommittedWork) -> dict[str, float]:
    return {v: max(0.0, c - ledger.outstanding(v)) for v, c in capacity.items()}


# ---------------------------------------------------------------------------
# Edge: one pool
# ---------------------------------------------------------------------------


def uniform_count(residual_s: float, recipes_s: list[float]) -> int:
    """Largest N with every mix of N pipelines fitting one pool: floor(R / max a)."""
    if not recipes_s or residual_s <= 0:
        return 0
    return int(residual_s // max(recipes_s))


def split_export(residual_s: float, cb_recipes_s: list[float], eo_recipes_s: list[float],
                 weights: tuple[float, float] = (1.0, 1.0)) -> tuple[int, int]:
    """F2 counts (n_cb, n_eo) in the box n_cb a_cb + n_eo a_eo <= R.

    Counts are split in proportion to ``weights`` (previous epoch's offered
    shares, a logged tie rule), then the leftover tops up the heavier kind
    first, so neither count can rise by one.
    """
    if not cb_recipes_s or not eo_recipes_s:
        return uniform_count(residual_s, cb_recipes_s), uniform_count(residual_s, eo_recipes_s)
    r = max(residual_s, 0.0)
    a = (max(cb_recipes_s), max(eo_recipes_s))
    w = weights if sum(weights) > 0 else (1.0, 1.0)
    t = r / (w[0] * a[0] + w[1] * a[1])
    n = [int(t * w[0]), int(t * w[1])]
    for i in sorted((0, 1), key=lambda i: -w[i]):
        left = r - n[0] * a[0] - n[1] * a[1]
        n[i] += max(0, int(left // a[i]))
    return n[0], n[1]


# ---------------------------------------------------------------------------
# Cloud: pooled VMs
# ---------------------------------------------------------------------------


def _maximal(recipes: list[Counter]) -> list[Counter]:
    """Drop recipes contained in another: their mixes pack whenever the container's do."""
    out = []
    for i, r in enumerate(recipes):
        if not r:
            continue
        if any(j != i and r <= q and (r != q or j < i) for j, q in enumerate(recipes)):
            continue
        out.append(r)
    return out


def anyfit_floor(res: Mapping[str, float], recipes: list[Counter], table: ServiceTable) -> int:
    """floor((sum R - pools x s_max) / a_max): Any-Fit refuses a stage only when every pool is below s_max.

    a_max sums each stage's slowest VM time, since stages of one pipeline may split.
    """
    recipes = [r for r in recipes if r]
    if not recipes:
        return 0
    vms = list(res)
    s_max = max(table[v][k] for r in recipes for k in r for v in vms)
    a_max = max(sum(n * max(table[v][k] for v in vms) for k, n in r.items()) for r in recipes)
    total = sum(max(0.0, x) for x in res.values())
    return max(0, int((total - len(vms) * s_max) // a_max))


def _mix_packs(res: Mapping[str, float], y: Counter, table: ServiceTable) -> bool:
    """Exact: integer counts x[k, v] with sum_v x = y_k and sum_k x s_v(k) <= R_v."""
    vms = list(res)
    keys = list(y)
    if sum(y[k] * min(table[v][k] for v in vms) for k in keys) > sum(res.values()) + 1e-12:
        return False
    # Certificate first: place each type, largest first, onto pools in order.
    left = dict(res)
    ok = True
    for k in sorted(keys, key=lambda k: -max(table[v][k] for v in vms)):
        need = y[k]
        for v in vms:
            fit = min(need, int((left[v] + 1e-12) // table[v][k]))
            left[v] -= fit * table[v][k]
            need -= fit
        if need:
            ok = False
            break
    if ok:
        return True
    nk, nv = len(keys), len(vms)
    a_eq = np.zeros((nk, nk * nv))
    a_cap = np.zeros((nv, nk * nv))
    for i, k in enumerate(keys):
        for j, v in enumerate(vms):
            a_eq[i, i * nv + j] = 1
            a_cap[j, i * nv + j] = table[v][k]
    yk = np.array([y[k] for k in keys], dtype=float)
    out = milp(np.zeros(nk * nv), integrality=np.ones(nk * nv), bounds=Bounds(0, np.inf),
               constraints=[LinearConstraint(a_eq, yk, yk),
                            LinearConstraint(a_cap, -np.inf, [res[v] + 1e-9 for v in vms])])
    if out.status == 0:
        return True
    if out.status == 2:
        return False
    raise RuntimeError(f"milp failed: {out.message}")


def _compositions(n: int, parts: int):
    """Every tuple of ``parts`` non-negative ints summing to n."""
    if parts == 1:
        yield (n,)
        return
    for c in range(n, -1, -1):
        for rest in _compositions(n - c, parts - 1):
            yield (c,) + rest


def _mixes(recipes: list[Counter], n: int):
    """Every multiset of n recipes as one aggregated Counter (built from counts, O(keys) per mix)."""
    for counts in _compositions(n, len(recipes)):
        y = Counter()
        for c, r in zip(counts, recipes):
            if c:
                for k, m in r.items():
                    y[k] += c * m
        yield y


def cloud_count(res: Mapping[str, float], recipes: list[Counter], table: ServiceTable,
                max_mixes: int = 2000) -> int:
    """Largest N such that every mix of N pipelines packs on the pooled VMs (no time limit)."""
    return cloud_count_flagged(res, recipes, table, max_mixes)[0]


def cloud_count_flagged(res: Mapping[str, float], recipes: list[Counter], table: ServiceTable,
                        max_mixes: int = 2000, time_budget_s: float | None = None) -> tuple[int, bool]:
    """(count, exact): the largest certified N and whether N + 1 was refuted.

    Starts at the Any-Fit floor (certified for every mix), gallops up and then
    bisects; the predicate is down-closed, so the search is exact. A candidate
    with more than ``max_mixes`` mixes, or one reached after ``time_budget_s``,
    counts as not certified: the result is then the largest certified N and
    the fallback is logged (exact = False).
    """
    recipes = _maximal(recipes)
    res = {v: max(0.0, x) for v, x in res.items()}
    n = anyfit_floor(res, recipes, table)
    if not recipes:
        return 0, True
    deadline = math.inf if time_budget_s is None else time.perf_counter() + time_budget_s
    capped = set()

    def ok(m: int) -> bool:
        if math.comb(m + len(recipes) - 1, len(recipes) - 1) > max_mixes or time.perf_counter() >= deadline:
            capped.add(m)
            return False
        return all(_mix_packs(res, y, table) for y in _mixes(recipes, m))

    step = 1
    while ok(n + step):
        n += step
        step *= 2
    hi = n + step  # not certified
    while hi - n > 1:
        mid = (n + hi) // 2
        if ok(mid):
            n = mid
        else:
            hi = mid
    exact = n + 1 not in capped
    if not exact:
        log.warning("cloud_count fallback: N=%d not certified within %d mixes / %s s; exporting %d",
                    n + 1, max_mixes, time_budget_s, n)
    return n, exact


def packs(budgets: list[float], items: list[list[float]]) -> bool:
    """Oracle: items[j][v] = size of item j on pool v; binary assignment by milp."""
    if not items:
        return True
    nj, nv = len(items), len(budgets)
    a_one = np.zeros((nj, nj * nv))
    a_cap = np.zeros((nv, nj * nv))
    for j, sizes in enumerate(items):
        for v in range(nv):
            a_one[j, j * nv + v] = 1
            a_cap[v, j * nv + v] = sizes[v]
    out = milp(np.zeros(nj * nv), integrality=np.ones(nj * nv), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(a_one, 1, 1),
                            LinearConstraint(a_cap, -np.inf, [b + 1e-9 for b in budgets])])
    return out.status == 0


def every_mix_packs(res: Mapping[str, float], recipes: list[Counter], table: ServiceTable, n: int) -> bool:
    """Oracle: every multiset of n recipes packs item by item (no dominance, no aggregation)."""
    vms = list(res)
    budgets = [max(0.0, res[v]) for v in vms]
    for y in _mixes([r for r in recipes if r], n):
        items = [[table[v][k] for v in vms] for k in y.elements()]
        if not packs(budgets, items):
            return False
    return True


# ---------------------------------------------------------------------------
# Domain export
# ---------------------------------------------------------------------------


def domain_export(domain: str, topology: Topology, capacity: Mapping[str, float], ledger: CommittedWork,
                  recipes: Mapping[Block, list[Counter]], table: ServiceTable,
                  weights: tuple[float, float] = (1.0, 1.0), max_mixes: int = 2000) -> dict[Block, int]:
    """Counts per block of one domain at the tick, from C_v - O_v."""
    return domain_export_flagged(domain, topology, capacity, ledger, recipes, table, weights, max_mixes)[0]


def domain_export_flagged(domain: str, topology: Topology, capacity: Mapping[str, float], ledger: CommittedWork,
                          recipes: Mapping[Block, list[Counter]], table: ServiceTable,
                          weights: tuple[float, float] = (1.0, 1.0), max_mixes: int = 2000,
                          time_budget_s: float | None = None,
                          held: Mapping[Block, int] | None = None) -> tuple[dict[Block, int], dict[Block, bool]]:
    """(counts, exact) per block; edge counts are closed forms (always exact).

    ``held``: open holds per block carried over the tick (each takes a unit of this epoch's budget). An edge
    splits the residual left after their recipe work (at the block's largest recipe) and adds them back, so the
    F2 box covers them; a cloud count already covers any mix of its N pipelines, held ones included.
    """
    held = held or {}
    if domain in topology.edges:
        vm = topology.edges[domain].vm
        r = residuals({vm: capacity[vm]}, ledger)[vm]
        cb = [recipe_seconds(x, table[vm]) for x in recipes.get((domain, "cb"), [])]
        eo = [recipe_seconds(x, table[vm]) for x in recipes.get((domain, "eo"), [])]
        h_cb, h_eo = held.get((domain, "cb"), 0), held.get((domain, "eo"), 0)
        r -= h_cb * max(cb, default=0.0) + h_eo * max(eo, default=0.0)
        n_cb, n_eo = split_export(r, cb, eo, weights)
        n_cb, n_eo = n_cb + h_cb, n_eo + h_eo
        log.info("export %s residual_s=%.3f weights=%s cb=%d eo=%d", domain, r, weights, n_cb, n_eo)
        return {(domain, "cb"): n_cb, (domain, "eo"): n_eo}, {(domain, "cb"): True, (domain, "eo"): True}
    vms = topology.clouds[domain].vms
    res = residuals({v: capacity[v] for v in vms}, ledger)
    n, exact = cloud_count_flagged(res, recipes.get((domain, "all"), []), table, max_mixes, time_budget_s)
    log.info("export %s residuals_s=%s all=%d exact=%s", domain, res, n, exact)
    return {(domain, "all"): n}, {(domain, "all"): exact}
