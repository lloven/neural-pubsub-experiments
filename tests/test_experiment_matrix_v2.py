"""The v2 campaign as data (V15; 15 sections 3.1-3.5, 08b sections 2, 5, 6, 12-PLAN section 12 rulings):
one row per run, seed roles disjoint, the right-sized arithmetic reproduced."""

from __future__ import annotations

import pytest

from scripts import experiment_matrix_v2 as mx

VARIANTS = ("right-sized", "full", "minimal-smoke")


@pytest.mark.parametrize("variant", ["right-sized", "full"])
def test_e_f_has_a_fault_free_control_at_rho_072(variant):
    ef = [r for r in mx.build(variant) if r["experiment"] == "E-F"]
    ctrl = [r for r in ef if r["fault"] == "none"]
    assert {(r["arm"], r["rho"]) for r in ctrl} == {(a, 0.72) for a in ("DEP", "B1", "RR")}
    assert all(r["fault_at_s"] is None for r in ctrl) and len(ctrl) == 15
    assert len({r["run_id"] for r in ef}) == len(ef)


def test_right_sized_counts_and_hours_match_plan():
    rows = mx.build("right-sized")
    per = {}
    for r in rows:
        if r["venue"] == "testbed":
            per[r["experiment"]] = per.get(r["experiment"], 0) + 1
    # 08b section 6 with E-A at two deadline levels (12-PLAN ruling 2): 150 -> 300; E-C gains B1-continuous's 20
    # (12-PLAN BINDING ruling 2): 60 -> 80
    # E-M (12-PLAN section 13 item 5): six arms x two misreport modes x five seeds = 60
    # E-F gains a fault-free control at rho 0.72 (three arms x five seeds): 30 -> 45
    assert per == {"E-A": 300, "E-G": 24, "E-B": 30, "E-C": 80, "E-D": 84, "E-E": 30, "E-F": 45, "E-M": 60}
    s = mx.summary(rows)
    assert (s["testbed_runs"], s["with_reserve"]) == (653, 719)
    assert s["run_hours"] == pytest.approx(172.56, abs=0.05)
    # fixed costs 9.7 h + 2.12 h: the pilot is 18 full runs (orchestrator ruling R1), not 9
    assert s["fixed_hours"] == pytest.approx(13.01, abs=0.005)  # tuning: 34 short runs (CBBA grid to 128, cap to 40)
    assert s["total_hours"] == pytest.approx(185.6, abs=0.05)
    assert (s["without_hba"]["with_reserve"], round(s["without_hba"]["total_hours"], 1)) == (686, 177.7)
    full = mx.summary(mx.build("full"))
    assert (full["testbed_runs"], full["with_reserve"], round(full["total_hours"], 1)) == (1167, 1284, 321.2)
    assert len({r["run_id"] for r in rows}) == len(rows)  # run ids are unique


@pytest.mark.parametrize("variant", VARIANTS)
def test_tuning_and_evaluation_seeds_disjoint(variant):
    assert not set(mx.TUNING_SEEDS) & set(mx.EVALUATION_SEEDS)
    assert not set(mx.DEVELOPMENT_SEEDS) & set(mx.EVALUATION_SEEDS)
    rows = mx.build(variant) + mx.build_tuning()
    by_role = {}
    for r in rows:
        by_role.setdefault(r["seed_role"], set()).add(r["seed"])
        assert r["seed"] in {"tuning": mx.TUNING_SEEDS, "evaluation": mx.EVALUATION_SEEDS,
                             "development": mx.DEVELOPMENT_SEEDS}[r["seed_role"]]
    assert not by_role.get("tuning", set()) & by_role.get("evaluation", set())


def test_tuning_grid_reaches_past_the_deployed_values():
    """CBBA's parallelism grid runs through 128 (64, the deployed value, is regenerated inside the matrix and is not
    the grid's edge), and the posted cap grid reaches past 20 (phi_max = 20 is not its edge)."""
    rows = mx.build_tuning()
    par = sorted({r["parallelism"] for r in rows if r["arm"] == "CBBA"})
    assert {8.0, 32.0, 64.0, 128.0} <= set(par) and par[-1] == 128.0
    caps = sorted({r["cap"] for r in rows if r["arm"] == "DEPR"})
    assert 20.0 in caps and caps[-1] > 20.0


def test_tuning_mode_refuses_evaluation_seeds(tmp_path):
    rows = mx.build_tuning()
    assert {r["seed_role"] for r in rows} == {"tuning"}
    knobs = {(r["arm"], r["knob"]) for r in rows}
    assert knobs == {("DEPR", "posted_cap_onset"), ("CBBA", "parallelism")}
    assert mx.summary(rows)["tuning_hours"] == pytest.approx(mx.FIXED_HOURS["tuning"])  # the fixed-cost line
    with pytest.raises(ValueError, match="evaluation"):
        mx.build_tuning(seeds=(11, 101))
    with pytest.raises(SystemExit):
        mx.main(["--tuning", "--seeds", "101", "--kappa", "1", "--out", str(tmp_path / "t.csv")])
    mx.main(["--tuning", "--kappa", "1", "--out", str(tmp_path / "t.csv")])
    back = mx.read_matrix(tmp_path / "t.csv")
    assert back == mx.apply_kappa(rows, 1.0)  # the CSV round-trips with types


@pytest.mark.parametrize("variant", VARIANTS)
def test_sl2_only_w0(variant):
    sl = [r for r in mx.build(variant) if r["arm"] == "SL2"]
    assert sl and {r["workload"] for r in sl} == {"W0"}
    assert all(r["outside_proved_region"] and r["run_id"].endswith("_outside-region") for r in sl)
    assert not any(r["outside_proved_region"] for r in mx.build(variant) if r["arm"] != "SL2")


@pytest.mark.parametrize("variant", VARIANTS)
def test_deadline_relaxed_only_in_e_a(variant):
    rows = mx.build(variant)
    assert {r["experiment"] for r in rows if r["deadline"] == "relaxed"} == {"E-A"}
    assert {r["deadline"] for r in rows} == {"tight", "relaxed"}


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_row_maps_to_a_ledger_row_or_hypothesis(variant):
    for r in mx.build(variant) + mx.build_tuning():
        assert r["ledger_rows"] or r["hypothesis"], r["run_id"]
    ea_b1 = [r for r in mx.build(variant) if r["experiment"] == "E-A" and r["arm"] == "B1"]
    assert ea_b1 and all("C-G2" in r["ledger_rows"].split(";") for r in ea_b1)


@pytest.mark.parametrize("variant", VARIANTS)
def test_hba_in_the_scale_out_and_no_e_h(variant):
    rows = mx.build(variant)
    assert "E-H" not in {r["experiment"] for r in rows}
    if variant != "minimal-smoke":
        es = [r for r in rows if r["experiment"] == "E-S"]
        assert {r["arm"] for r in es} == {"DEP", "EXA", "HBA", "DEPF"} and {r["venue"] for r in es} == {"local"}


@pytest.mark.parametrize("variant", VARIANTS)
def test_b1_continuous_only_in_e_c(variant):
    """B1-continuous (12-PLAN BINDING ruling 2): E-C only, at E-C's two loads, on the evaluation seeds; its rows count
    in the budget (right-sized 558 -> 578 runs, 636 with reserve, 162.3 h; E-M then adds 60: 638, 702, 178.2 h)."""
    rows = mx.build(variant)
    b1c = [r for r in rows if r["arm"] == "B1C"]
    assert b1c and {r["experiment"] for r in b1c} == {"E-C"}
    assert all("within-epoch reuse" in r["hypothesis"] for r in b1c)
    if variant != "minimal-smoke":
        assert len(b1c) == 20 and {r["rho"] for r in b1c} == {0.8, 1.3}
    if variant == "right-sized":
        s = mx.summary(rows)
        assert (s["testbed_runs"], s["with_reserve"], round(s["total_hours"], 1)) == (653, 719, 185.6)  # pilot ruling R1; tuning 34 runs; E-F control 15


@pytest.mark.parametrize("variant", ("right-sized", "full"))
def test_scale_out_rows_cross_delta_with_nested_shapes(variant):
    """E-S (O1, 12-PLAN section 13 item 4): every arm (HBA included) x workload x nested shape (K clouds, M edges
    each, K (M + 1) brokers, up to 16) x Delta in {1, 2, 4} s, {2, 4} s at 16 brokers, five seeds, local; the testbed
    rows keep Delta 2 s."""
    rows = mx.build(variant)
    es = [r for r in rows if r["experiment"] == "E-S"]
    assert {r["delta"] for r in es} == {1.0, 2.0, 4.0}
    assert {r["delta"] for r in es if r["brokers"] == 16} == {1.0, 2.0, 4.0}
    assert {r["delta"] for r in rows if r["experiment"] != "E-S"} == {2.0}
    assert all(r["brokers"] == r["clouds"] * (r["edges_per_cloud"] + 1) for r in rows)
    assert {r["brokers"] for r in es} == {3, 4, 8, 16}
    shapes = {(r["clouds"], r["edges_per_cloud"]) for r in es}
    assert shapes == set(mx.SCALE_OUT_SHAPES) and len(shapes) == 7
    cells = {(r["arm"], r["workload"], r["clouds"], r["edges_per_cloud"], r["delta"]) for r in es}
    assert len(cells) == 4 * 2 * 7 * 3 and len(es) == 5 * len(cells)
    assert all(f"K{r['clouds']}M{r['edges_per_cloud']}" in r["run_id"] and f"D{r['delta']:g}" in r["run_id"]
               for r in es)
    s = mx.summary(rows)
    assert s["local_runs"] == 840 and s["local_hours"] == pytest.approx(840 * mx.SHORT_MIN / 60, abs=0.05)


def test_matrix_csv_round_trips_new_columns(tmp_path):
    rows = [r for r in mx.build("right-sized") if r["experiment"] == "E-S"][:5]
    mx.write_csv(rows, tmp_path / "m.csv")
    assert mx.read_matrix(tmp_path / "m.csv") == rows


# ------------------------------------------------------------ fault anchoring (the cut and recovery inside the window)


def test_fault_times_are_a_third_of_the_measurement_window_each():
    assert mx.fault_times(300) == (100.0, 100.0) and mx.fault_times(600) == (200.0, 200.0)
    with pytest.raises(ValueError, match="measurement_s - 60"):
        mx.fault_times(150)  # 50 + 50 > 150 - 60


def test_every_fault_row_carries_its_anchored_times_and_no_other_row_does():
    rows = mx.build("full") + mx.build("right-sized") + mx.build_stage("smoke")
    faulted = [r for r in rows if r["fault"] != "none"]
    assert {r["experiment"] for r in faulted} >= {"E-E", "E-F", "SMOKE"}
    for r in faulted:
        assert r["fault_at_s"] == r["fault_s"] == r["measurement_s"] / 3, r["run_id"]
        assert r["fault_at_s"] + r["fault_s"] <= r["measurement_s"] - 60
    assert all(r["fault_at_s"] is None and r["fault_s"] is None for r in rows if r["fault"] == "none")


def test_fault_times_survive_the_csv(tmp_path):
    rows = mx.build_stage("smoke")
    mx.write_csv(rows, tmp_path / "m.csv")
    back = {r["run_id"]: r for r in mx.read_matrix(tmp_path / "m.csv")}
    assert all(back[r["run_id"]]["fault_at_s"] == r["fault_at_s"] for r in rows)
