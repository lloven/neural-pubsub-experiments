"""E-S central reference (PI ruling on the scale-out cells): each cell's central reference is drawn only from runs at
the cell's own Delta; EXA's variant (its clearing interval I, I = Delta being EXA-epoch) is chosen per cell on the
development seeds 1-3 only, never by an evaluation-seed mean; EXA's hosting (split or single host) is matched across
the Delta grid of a (workload, shape)."""

from __future__ import annotations

import pytest

from scripts.analysis import scaleout_reference as sr

SHAPE = {"workload": "W0", "clouds": 2, "edges_per_cloud": 7}


def run(arm, delta, seed, share, interval=None, host="vm2+vm3", **kw):
    return {**SHAPE, "arm": arm, "delta": delta, "exa_interval": interval, "seed": seed, "share": share,
            "w_delivered": share * 100.0, "host": host, **kw}


def corpus():
    """DEPR and EXA at Delta 1, 2 and 4. At Delta 4 the development seeds favour I = 1 while the evaluation seeds
    favour I = 0.5; the Delta 1 EXA rows score highest of all (the old reference for every Delta cell)."""
    rs = []
    for d in (1.0, 2.0, 4.0):
        for s in (1, 2, 3, 101, 102, 103):
            rs.append(run("DEPR", d, s, 0.60 - 0.001 * (s % 7)))
            rs.append(run("B1", d, s, 0.70))
            if d == 1.0:
                rs += [run("EXA", d, s, 0.95, 0.5), run("EXA", d, s, 0.90)]
                continue
            dev = s < 100
            rs += [run("EXA", d, s, 0.70 if dev else 0.85, 0.5), run("EXA", d, s, 0.80 if dev else 0.75, 1.0),
                   run("EXA", d, s, 0.65, None)]
    return rs


def test_exa_variant_is_chosen_per_cell_on_development_seeds_only():
    choice = sr.choose_exa(corpus())
    assert choice[("W0", 2, 7, 4.0)] == 1.0 and choice[("W0", 2, 7, 2.0)] == 1.0  # the evaluation seeds favour 0.5
    assert choice[("W0", 2, 7, 1.0)] == 0.5
    with pytest.raises(ValueError, match="development"):  # an evaluation-seed row never enters the choice
        sr.choose_exa([r for r in corpus() if r["seed"] > 100])


def test_no_delta_4_cell_reference_comes_from_another_delta():
    rs = corpus()
    refs = sr.references(rs, sr.choose_exa(rs))
    for cell, arms in refs.items():
        for arm, by_seed in arms.items():
            assert by_seed and all(r["delta"] == cell[3] for r in by_seed.values()), (cell, arm)
            assert set(by_seed) == {101, 102, 103}  # evaluation seeds only
    assert {r["exa_interval"] for r in refs[("W0", 2, 7, 4.0)]["EXA"].values()} == {1.0}
    gap = {(g["cell"], g["reference"]): g for g in sr.gaps(rs, sr.choose_exa(rs))}
    # DEPR minus EXA at Delta 4 against EXA-I at I = 1 there (0.75), not the Delta 1 rows (0.95)
    assert gap[(("W0", 2, 7, 4.0), "EXA")]["diff"] == pytest.approx(
        sum(0.60 - 0.001 * (s % 7) - 0.75 for s in (101, 102, 103)) / 3)
    assert gap[(("W0", 2, 7, 4.0), "EXA")]["n"] == 3


def test_a_cell_without_development_exa_runs_has_no_exa_reference():
    rs = [r for r in corpus() if not (r["arm"] == "EXA" and r["delta"] == 2.0 and r["seed"] < 100)]
    choice = sr.choose_exa(rs)
    assert ("W0", 2, 7, 2.0) not in choice
    assert "EXA" not in sr.references(rs, choice)[("W0", 2, 7, 2.0)]


def test_exa_hosting_must_match_across_the_delta_grid():
    rs = corpus()
    assert sr.check_hosting(rs, sr.choose_exa(rs)) == []
    mixed = [{**r, "host": "vm4"} if r["arm"] == "EXA" and r["delta"] == 4.0 else r for r in rs]
    (problem,) = sr.check_hosting(mixed, sr.choose_exa(mixed))
    assert "W0" in problem and "split" in problem and "single" in problem


def test_parse_run_id_reads_the_cell_and_the_interval():
    assert sr.parse_run_id("E-S_EXA_W4-rho1.1_tight_K2M7_D4_I0.5_seed-103") == {
        "arm": "EXA", "workload": "W4", "clouds": 2, "edges_per_cloud": 7, "delta": 4.0, "exa_interval": 0.5,
        "seed": 103}
    assert sr.parse_run_id("E-S_DEPR_W0-rho1.3_tight_K1M2_D1_seed-2")["exa_interval"] is None
