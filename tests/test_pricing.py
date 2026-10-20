"""V5: posted block prices (07b V5, M-1, R-4) and route price = sum of block prices (13 B-1)."""

import pytest

from src.market import pricing, routes
from tests.test_route_admission import federation, offered


def test_price_flat_below_onset_and_rising_above():
    p = lambda used: pricing.block_price(2.0, used, 10, onset=0.5, max_factor=8.0)
    assert p(0) == p(3) == p(5) == 2.0
    assert p(6) == pytest.approx(2.0 * 0.5 / 0.4)
    assert p(5) < p(6) < p(8) < p(9)
    assert p(10) == p(15) == 16.0  # capped at u >= 1
    assert pricing.block_price(2.0, 0, 0, max_factor=8.0) == 16.0  # no exported room: the cap
    assert pricing.block_price(2.0, 9, 10, onset=0.0, max_factor=3.0) == 6.0  # g capped below u = 1 too


def test_unit_cost_is_mean_recipe_at_slowest_vm():
    from collections import Counter

    k1, k2 = ("predict", 10), ("report", 20)
    table = {"a": {k1: 1.0, k2: 2.0}, "b": {k1: 3.0, k2: 1.0}}
    recipes = [Counter({k1: 1}), Counter({k2: 1})]
    # mean over recipes (1.0 at a, 3.0 at b; 2.0 at a, 1.0 at b) = 1.5 at a, 2.0 at b: the slower VM wins.
    assert pricing.unit_cost(recipes, table, ["a", "b"]) == pytest.approx(2.0)
    assert pricing.unit_cost([], table, ["a"]) == 0.0


def test_route_price_is_sum_of_block_prices():
    route = routes.Route("cqi_chain", "E1", "E1", "cb", (("E1", "cb"), ("C", "all")))
    assert pricing.route_price(route, {("E1", "cb"): 0.25, ("C", "all"): 0.5, ("E2", "cb"): 9.0}) == 0.75


def test_prices_fixed_within_epoch():
    hosts, view, _ = federation(cap={"vm1": 5.0, "vm2": 0.7, "vm3": 1.0, "vm4": 1.0})
    p0 = dict(hosts["C"].prices)
    for i in range(3):
        _, d = hosts["E1"].admit(offered(f"r{i}"), view, hosts)
        assert d.route_id is not None
    # R-4: computed once at the tick from the epoch-start snapshot; admissions do not move them.
    assert hosts["C"].prices == p0
    assert view.prices[("C", "all")] == p0[("C", "all")]
    rec = hosts["C"].tick(1)
    # Next tick: used = 3 admitted, unreleased pipelines in C, full = used + the exported count.
    assert rec.used[("C", "all")] == 3
    u = 3 / rec.full[("C", "all")]
    assert rec.prices[("C", "all")] == pytest.approx(p0[("C", "all")] / (1 - u))
    assert hosts["C"].prices[("C", "all")] > p0[("C", "all")]


def test_utilisation_uses_used_plus_export():
    # Corrected R-4 (12-PLAN V5 ruling 1): the export is already net of committed work, so
    # full = used + exported count at the epoch-start snapshot and u = used / full.
    hosts, view, _ = federation(cap={"vm1": 50.0, "vm2": 0.7, "vm3": 1.0, "vm4": 1.0})
    c0 = hosts["C"].counts[("C", "all")]
    p0 = hosts["C"].prices[("C", "all")]
    n = c0 // 2  # half of C's room admitted: the next tick exports about as many slots as are used
    for i in range(n):
        assert hosts["E1"].admit(offered(f"h{i}"), view, hosts)[1].route_id is not None
    rec = hosts["C"].tick(1)
    b = ("C", "all")
    assert rec.used[b] == n
    assert rec.full[b] == n + rec.export[b]
    u = n / rec.full[b]
    assert 0.3 < u < 0.7
    assert rec.prices[b] == pytest.approx(p0 / (1 - u))
    assert rec.prices[b] < pricing.DEFAULT_MAX_FACTOR * p0  # not at the cap at half load
