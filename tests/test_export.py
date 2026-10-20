"""V3: per-epoch export in thread-seconds with the F2 split (16 section 2 items 2-3).

Capacity per VM is C_v = P* x Delta; O_v is the mean service time of every
not-yet-completed model stage at v of every admitted, unreleased pipeline.
Edge counts are closed forms on one pool; C exports the exact two-pool count.
``every_mix_packs`` (item-level milp) is the oracle the counts are checked by.
"""

import dataclasses
import itertools
import logging
import random
from collections import Counter
from pathlib import Path

import pytest

from src.market import export, routes

TOPO = routes.load_topology(Path(__file__).resolve().parents[1] / "deploy" / "topology.yaml")
TPD = 256.0


def _table(vms=("vm1", "vm2", "vm3", "vm4"), speed=None, extra=()):
    """Mean service seconds per (stage_type, n_tokens), linear in tokens, per VM."""
    speed = speed or {}
    keys = set(extra)
    for f in routes.TEMPLATES.values():
        dag = f()
        for sid in dag.topological_sort():
            keys.add(export.stage_key(dag.get_stage(sid), TPD))
    return {v: {k: k[1] * 1e-3 * speed.get(v, 1.0) for k in keys} for v in vms}


def _ledger_free():
    return export.CommittedWork()


# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------


def test_block_recipes_from_routes_model_stages_only():
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    # cqi_chain and anomaly_sp place identical cloud stages: one recipe at C.
    assert len(rec[("C", "all")]) == 1
    (c_rec,) = rec[("C", "all")]
    assert sorted(t for t, _ in c_rec.elements()) == ["aggregate", "report"]
    # Edge cloud-bound block: two templates, light data_collect excluded.
    assert len(rec[("E1", "cb")]) == 2
    assert all(t != "data_collect" for r in rec[("E1", "cb")] for t, _ in r)
    (eo,) = rec[("E1", "eo")]
    assert sum(eo.values()) == 5  # ran_entangled edge model stages


def test_fragment_recipe_enters_its_block():
    dag = routes.TEMPLATES["cqi_chain"]()
    stage = dag.get_stage(routes.tier_segments(dag)["cloud"][0])
    parent = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), TOPO)[0]
    frag_route = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), TOPO, fragment=parent)[0]
    big = dataclasses.replace(stage, id="app", computational_demand=3.0)
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD, fragments=[(frag_route, [big])])
    assert Counter({export.stage_key(big, TPD): 1}) in rec[("C", "all")]
    assert len(rec[("C", "all")]) == 2


# ---------------------------------------------------------------------------
# Ledger O_v
# ---------------------------------------------------------------------------


def test_ledger_counts_upstream_stages():
    """A pipeline still in its edge stages already holds its cloud stages' work."""
    led = export.CommittedWork()
    led.commit("p1", {"e1": ("vm1", 0.5), "e2": ("vm1", 0.3), "c1": ("vm3", 0.2), "c2": ("vm4", 0.1)})
    assert led.outstanding("vm3") == pytest.approx(0.2)
    assert led.outstanding("vm4") == pytest.approx(0.1)
    led.remove("p1", "e1")  # first edge stage completed; cloud work untouched
    assert led.outstanding("vm1") == pytest.approx(0.3)
    assert led.outstanding("vm3") == pytest.approx(0.2)
    led.release("p1")
    assert led.outstanding("vm1") == led.outstanding("vm3") == 0.0


def test_revocation_removes_stage_at_once():
    led = export.CommittedWork()
    led.commit("p1", {"a": ("vm1", 0.4), "b": ("vm1", 0.6)})
    cap = {"vm1": 2.0}
    before = export.residuals(cap, led)["vm1"]
    led.revoke("p1", "b")  # skipped step: gone before it ever ran
    assert export.residuals(cap, led)["vm1"] == pytest.approx(before + 0.6)
    with pytest.raises(KeyError):
        led.revoke("p1", "b")


def test_residual_reduced_by_rollover():
    """Carried (committed, unserved) work lowers the next export; completion restores it."""
    table = _table()
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    cap = export.capacities({"vm1": 4}, epoch_s=2.0)
    led = export.CommittedWork()
    free = export.domain_export("E1", TOPO, cap, led, rec, table)
    led.commit("p1", {"s": ("vm1", 3.0)})
    loaded = export.domain_export("E1", TOPO, cap, led, rec, table)
    assert sum(loaded.values()) < sum(free.values())
    led.remove("p1", "s")
    assert export.domain_export("E1", TOPO, cap, led, rec, table) == free


# ---------------------------------------------------------------------------
# Edge: closed form and F2 box
# ---------------------------------------------------------------------------


def test_uniform_count_closed_form():
    assert export.uniform_count(10.0, [1.1, 2.5, 0.7]) == 4
    assert export.uniform_count(-1.0, [1.0]) == 0
    assert export.uniform_count(5.0, []) == 0


def test_f2_split_counts_are_separate():
    table = _table()
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    cap = export.capacities({"vm1": 4, "vm2": 4}, epoch_s=2.0)
    out = export.domain_export("E1", TOPO, cap, _ledger_free(), rec, table)
    assert set(out) == {("E1", "cb"), ("E1", "eo")}
    a_cb = max(export.recipe_seconds(r, table["vm1"]) for r in rec[("E1", "cb")])
    a_eo = max(export.recipe_seconds(r, table["vm1"]) for r in rec[("E1", "eo")])
    n_cb, n_eo = out[("E1", "cb")], out[("E1", "eo")]
    assert n_cb > 0 and n_eo > 0
    assert n_cb * a_cb + n_eo * a_eo <= cap["vm1"] + 1e-9  # one Prop. 5 box on vm1
    # The weights move the split, never the box.
    skew = export.split_export(cap["vm1"], [a_cb], [a_eo], weights=(0.9, 0.1))
    assert skew[0] > n_cb and skew[1] < n_eo
    assert skew[0] * a_cb + skew[1] * a_eo <= cap["vm1"] + 1e-9
    # Maximal: neither count can rise by one.
    for d in ((1, 0), (0, 1)):
        assert (n_cb + d[0]) * a_cb + (n_eo + d[1]) * a_eo > cap["vm1"]


# ---------------------------------------------------------------------------
# Cloud: exact two-pool count
# ---------------------------------------------------------------------------


def _cloud_case(speed4=1.3):
    table = _table(speed={"vm4": speed4})
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)[("C", "all")]
    return table, rec


def test_cloud_count_exact_without_fragments():
    table, rec = _cloud_case()
    res = {"vm3": 2.0, "vm4": 1.7}
    n = export.cloud_count(res, rec, table)
    assert export.every_mix_packs(res, rec, table, n)
    assert not export.every_mix_packs(res, rec, table, n + 1)
    assert n >= export.anyfit_floor(res, rec, table)


def test_cloud_count_time_budget_returns_certified_count_with_flag():
    """12-PLAN V4 ruling: search up to a time budget, return the largest certified count, flag exact/fallback."""
    table, rec = _cloud_case()
    res = {"vm3": 2.0, "vm4": 1.7}
    n, exact = export.cloud_count_flagged(res, rec, table, time_budget_s=None)
    assert exact and n == export.cloud_count(res, rec, table)
    m, exact0 = export.cloud_count_flagged(res, rec, table, time_budget_s=0.0)
    assert not exact0 and m == export.anyfit_floor(res, rec, table) <= n
    assert export.every_mix_packs(res, rec, table, m)
    counts, flags = export.domain_export_flagged("C", TOPO, {"vm3": 2.0, "vm4": 1.7}, _ledger_free(),
                                                 {("C", "all"): rec}, table, time_budget_s=0.0)
    assert counts == {("C", "all"): m} and flags == {("C", "all"): False}


def test_cloud_count_beats_floor():
    """Exact pooled count with zero exposure loss where the Any-Fit floor loses pipelines."""
    table, rec = _cloud_case()
    res = {"vm3": 2.0, "vm4": 1.7}
    assert export.cloud_count(res, rec, table) > export.anyfit_floor(res, rec, table)


def test_pooled_cloud_export_spans_both_vms():
    table, rec = _cloud_case(speed4=1.0)
    one = export.cloud_count({"vm3": 2.0, "vm4": 0.0}, rec, table)
    two = export.cloud_count({"vm3": 2.0, "vm4": 2.0}, rec, table)
    assert two == 2 * one


def test_inner_count_when_fragment_recipe_pending():
    table, rec = _cloud_case()
    big_key = ("predict", 900)
    for v in table:
        table[v][big_key] = 0.9 * (1.3 if v == "vm4" else 1.0)
    frag = Counter({big_key: 1})
    res = {"vm3": 2.0, "vm4": 1.7}
    pure = export.cloud_count(res, rec, table)
    mixed = export.cloud_count(res, rec + [frag], table)
    assert mixed < pure
    # Inner count: every mix of `mixed` packs, some mix of `mixed + 1` does not.
    assert export.every_mix_packs(res, rec + [frag], table, mixed)
    assert not export.every_mix_packs(res, rec + [frag], table, mixed + 1)
    # Single-recipe count is exact for the fragment alone, and the inner count is below both.
    assert mixed <= export.cloud_count(res, [frag], table)


def test_dominated_fragment_does_not_lower_count():
    table, rec = _cloud_case()
    (r,) = rec
    sub = Counter({next(iter(r)): 1})
    res = {"vm3": 2.0, "vm4": 1.7}
    assert export.cloud_count(res, rec + [sub], table) == export.cloud_count(res, rec, table)


def test_cloud_falls_back_to_floor_when_mixes_explode(caplog):
    table, rec = _cloud_case()
    keys = [("predict", 300 + 50 * i) for i in range(4)]
    for v in table:
        for k in keys:
            table[v][k] = k[1] * 1e-3
    frags = [Counter({k: 1}) for k in keys]
    res = {"vm3": 20.0, "vm4": 17.0}
    with caplog.at_level(logging.WARNING, logger="src.market.export"):
        n = export.cloud_count(res, rec + frags, table, max_mixes=50)
    assert n == export.anyfit_floor(res, rec + frags, table)
    assert "fallback" in caplog.text


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


def test_every_admitted_mix_packs():
    """Random residuals, speeds and recipe sets: every mix within the counts packs (milp oracle)."""
    rng = random.Random(20261020)
    keys = [("predict", t) for t in (100, 200, 350, 500)]
    counts = []
    for _ in range(25):
        table = {v: {k: k[1] * 1e-3 * rng.uniform(0.7, 1.5) for k in keys} for v in ("a", "b")}
        recipes = [Counter(rng.choices(keys, k=rng.randint(1, 3))) for _ in range(rng.randint(1, 3))]
        res = {"a": rng.uniform(0.0, 3.0), "b": rng.uniform(0.0, 3.0)}
        n = export.cloud_count(res, recipes, table)
        counts.append(n)
        assert export.every_mix_packs(res, recipes, table, n)
        assert not export.every_mix_packs(res, recipes, table, n + 1)  # maximal: the inner count
        assert n >= export.anyfit_floor(res, recipes, table)
        # Edge: one pool, F2 box; every joint mix of n_cb cloud-bound and n_eo edge-only pipelines packs.
        cb = [export.recipe_seconds(x, table["a"]) for x in recipes]
        eo = [rng.uniform(0.1, 1.0) for _ in range(rng.randint(1, 2))]
        r = res["a"]
        n_cb, n_eo = export.split_export(r, cb, eo, weights=(rng.random(), rng.random()))
        for mcb in itertools.combinations_with_replacement(cb, n_cb):
            for meo in itertools.combinations_with_replacement(eo, n_eo):
                assert sum(mcb) + sum(meo) <= r + 1e-9
    assert sum(c > 2 for c in counts) >= 10  # non-trivial instances


def test_counts_scale_with_epoch_length():
    table = _table(speed={"vm4": 1.3})
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    led = _ledger_free()
    p = {"vm1": 4, "vm2": 4, "vm3": 4, "vm4": 4}
    short = {d: export.domain_export(d, TOPO, export.capacities(p, 1.0), led, rec, table) for d in ("E1", "C")}
    long = {d: export.domain_export(d, TOPO, export.capacities(p, 4.0), led, rec, table) for d in ("E1", "C")}
    c_short, c_long = short["C"][("C", "all")], long["C"][("C", "all")]
    assert 4 * c_short <= c_long <= 4 * c_short + 8
    e_short = sum(short["E1"].values())
    e_long = sum(long["E1"].values())
    assert 4 * e_short - 4 <= e_long <= 4 * e_short + 8
    assert export.capacities({"vm1": 4}, 2.5) == {"vm1": 10.0}
