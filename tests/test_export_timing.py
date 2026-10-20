"""V4 (0): cloud_count per tick at bench-sized budgets (12-PLAN section 12, V3 ruling).

About 370 pipelines per VM pair on C (vm3, vm4 at 1.3x), Delta = 2.0 s: the
export of one tick must take under 10% of the epoch. Two recipe sets: C's
real template recipe plus a pending fragment (the deployed shape), and three
non-dominated recipes plus a fragment (the mix count then exceeds the budget
and the count is the logged Any-Fit floor).
"""

import time
from collections import Counter

import pytest

from src.market import export, routes
from tests.test_export import TOPO, TPD, _table

EPOCH_S = 2.0


def _case():
    table = _table(speed={"vm4": 1.3})
    (rec,) = export.block_recipes(TOPO, routes.TEMPLATES, TPD)[("C", "all")]
    frag_key = ("predict", 64)
    for v in table:
        table[v][frag_key] = 0.064 * (1.3 if v == "vm4" else 1.0)
    agg, rep = sorted(rec)
    frag = Counter({frag_key: 1})
    return table, {"template+fragment": [rec, frag],
                   "three+fragment": [rec, Counter({agg: 2}), Counter({rep: 3}), frag]}


@pytest.mark.slow
@pytest.mark.parametrize("label", ["template+fragment", "three+fragment"])
def test_cloud_count_tick_under_tenth_of_epoch(label, record_property):
    table, cases = _case()
    res = {"vm3": 16.0, "vm4": 16.0}
    t = time.perf_counter()
    n = export.cloud_count(res, cases[label], table)
    dt = time.perf_counter() - t
    record_property("cloud_count_s", dt)
    print(f"cloud_count[{label}] N={n} floor={export.anyfit_floor(res, export._maximal(cases[label]), table)} "
          f"t={dt * 1e3:.1f} ms")
    assert n >= 200  # bench-sized: a few hundred pipelines per VM pair
    assert dt < 0.1 * EPOCH_S
