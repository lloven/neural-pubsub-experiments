"""Pre-campaign stage rows (08b sections 1.1, 5, 6; 15 section 3.5): remote smoke, knee and pilot, each on
development seeds only, each runnable by the runner as specified, each emitted as a CSV by the matrix CLI."""

from __future__ import annotations

import pytest

from scripts import experiment_matrix_v2 as mx
from scripts import multi_vm_runner as m

STAGES = ("smoke", "knee", "pilot")


@pytest.mark.parametrize("stage", STAGES)
def test_stage_rows_are_development_runs_the_runner_accepts(stage):
    rows = mx.build_stage(stage)
    assert rows and len({r["run_id"] for r in rows}) == len(rows)
    assert {r["seed_role"] for r in rows} == {"development"}
    assert {r["seed"] for r in rows} <= set(mx.DEVELOPMENT_SEEDS)
    assert {r["venue"] for r in rows} == {"testbed"}
    assert all(m.matrix_refusal(r) is None for r in rows)


def test_knee_is_two_arms_by_eight_rates_short_runs():
    rows = mx.build_stage("knee")
    assert len(rows) == 16 and {r["arm"] for r in rows} == {"B1", "DEP"}  # B1 is the reference (08 section 1.1)
    assert {r["seed"] for r in rows} == {mx.DEVELOPMENT_SEEDS[0]}
    for arm in ("B1", "DEP"):
        rates = sorted(r["rho"] * mx.KNEE_LAM_REF for r in rows if r["arm"] == arm)
        assert rates == pytest.approx(sorted(mx.KNEE_RATES))
    assert min(mx.KNEE_RATES) <= 2.4 and max(mx.KNEE_RATES) >= 12  # spans 15's accepted band [2.4, 12]
    assert {(r["warmup_s"], r["measurement_s"], r["workload"]) for r in rows} == {(120, 300, "W0")}
    assert sum(r["minutes"] for r in rows) / 60 == pytest.approx(mx.FIXED_HOURS["knee"], abs=0.05)
    assert "rate4" in next(r["run_id"] for r in rows if r["arm"] == "B1" and r["rho"] * mx.KNEE_LAM_REF == 4)


def test_pilot_is_three_arms_three_seeds_two_workloads_full_length():
    rows = mx.build_stage("pilot")
    assert {r["arm"] for r in rows} == {"DEP", "EXA", "B1"}
    assert {r["seed"] for r in rows} == set(mx.DEVELOPMENT_SEEDS)
    assert {(r["workload"], r["rho"]) for r in rows} == {("W0", 1.3), ("W4", 1.1)}
    assert len(rows) == 3 * 3 * 2
    assert {(r["warmup_s"], r["measurement_s"], r["deadline"]) for r in rows} == {(240, 600, "tight")}


def test_remote_smoke_is_short_and_covers_the_stage_arms():
    rows = mx.build_stage("smoke")
    assert {"DEP", "EXA", "B1", "RR", "CBBA", "HBA", "SL2"} <= {r["arm"] for r in rows}
    assert any(r["fault"] == "partition_e1_c" for r in rows)  # the tc path, once, before any campaign
    assert sum(r["minutes"] for r in rows) <= 60


@pytest.mark.parametrize("stage", STAGES)
def test_cli_emits_each_stage(tmp_path, stage, capsys):
    out = tmp_path / f"{stage}.csv"
    mx.main(["--stage", stage, "--out", str(out)] + ["--kappa", "3"] * (stage == "pilot"))
    want = mx.build_stage(stage)
    assert mx.read_matrix(out) == (mx.apply_kappa(want, 3.0) if stage == "pilot" else want)
    assert f"{stage}:" in capsys.readouterr().out


def test_pilot_fixed_cost_is_its_eighteen_full_runs():
    """Orchestrator ruling R1: the pilot is W0 and W4, 18 runs; 08b's 2.2 h line counted one workload."""
    assert mx.FIXED_HOURS["pilot"] == pytest.approx(sum(r["minutes"] for r in mx.build_stage("pilot")) / 60)


def test_knee_rerun_at_the_derived_delta_has_its_own_run_ids():
    """Ruling R2: the knee reruns once at Delta = 12 / lambda* when that differs from 2 s (fixed-point check)."""
    first, again = mx.build_stage("knee"), mx.build_stage("knee", delta=2.5)
    assert {r["delta"] for r in first} == {mx.TESTBED_DELTA} and {r["delta"] for r in again} == {2.5}
    assert not {r["run_id"] for r in first} & {r["run_id"] for r in again}
    assert all("_D2.5_" in r["run_id"] for r in again)
    assert {r["arm"] for r in again} == {"B1"} and len(again) == len(mx.KNEE_RATES)  # B1, the reference, only


def test_tuned_values_fill_every_non_tuning_row_without_changing_run_ids(tmp_path):
    """Ruling R4: the pilot and campaign rows carry the tuned posted cap, onset and CBBA parallelism."""
    path = tmp_path / "tuned.yaml"
    path.write_text("posted_cap: 20.0\nposted_onset: 0.5\ncbba_parallelism: 4.0\n")
    tuned = mx.load_tuned(path)
    rows = mx.apply_tuned(mx.build_stage("pilot") + mx.build_tuning(), tuned)
    pilot = [r for r in rows if r["experiment"] == "PILOT"]
    assert {(r["cap"], r["onset"], r["parallelism"]) for r in pilot} == {(20.0, 0.5, 4.0)}
    assert [r["run_id"] for r in pilot] == [r["run_id"] for r in mx.build_stage("pilot")]
    assert [r for r in rows if r["seed_role"] == "tuning"] == mx.build_tuning()  # the grid keeps its own values
    (tmp_path / "bad.yaml").write_text("posted_cap: 1\n")
    with pytest.raises(ValueError, match="cbba_parallelism"):
        mx.load_tuned(tmp_path / "bad.yaml")


def test_cli_applies_tuned_values_and_the_knee_delta(tmp_path):
    (tmp_path / "t.yaml").write_text("posted_cap: 5.0\nposted_onset: 0.0\ncbba_parallelism: 2.0\n")
    mx.main(["--stage", "pilot", "--tuned", str(tmp_path / "t.yaml"), "--kappa", "1", "--out", str(tmp_path / "p.csv")])
    assert {r["cap"] for r in mx.read_matrix(tmp_path / "p.csv")} == {5.0}
    mx.main(["--stage", "knee", "--knee-delta", "1.5", "--out", str(tmp_path / "k.csv")])
    assert {r["delta"] for r in mx.read_matrix(tmp_path / "k.csv")} == {1.5}


# ------------------------------------------------------------------ kappa calibration (G-4: priced_out < 2% at rho 0.8)


def test_kappa_stage_is_dep_w0_rho_0_8_tight_short_one_row_per_kappa():
    rows = mx.build_stage("kappa", delta=1.5)
    assert [r["kappa"] for r in rows] == list(mx.KAPPA_GRID) == [4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
    assert {(r["arm"], r["workload"], r["rho"], r["deadline"], r["seed"], r["seed_role"], r["delta"])
            for r in rows} == {("DEP", "W0", 0.8, "tight", 1, "development", 1.5)}
    assert {(r["warmup_s"], r["measurement_s"]) for r in rows} == {(120, 300)}
    assert rows[0]["run_id"] == "KAPPA_DEP_k4_D1.5_seed-1"
    assert all(m.matrix_refusal(r) is None for r in rows)
    assert [r["kappa"] for r in mx.build_stage("kappa", delta=2.0, kappas=(5, 7.5))] == [5.0, 7.5]


def test_cli_emits_the_kappa_stage_at_its_delta_and_grid(tmp_path):
    out = tmp_path / "kappa.csv"
    mx.main(["--stage", "kappa", "--epoch-s", "1.5", "--kappa-grid", "2", "5", "--out", str(out)])
    rows = mx.read_matrix(out)
    assert [(r["run_id"], r["kappa"], r["delta"]) for r in rows] == [
        ("KAPPA_DEP_k2_D1.5_seed-1", 2.0, 1.5), ("KAPPA_DEP_k5_D1.5_seed-1", 5.0, 1.5)]
    with pytest.raises(SystemExit):
        mx.main(["--stage", "kappa", "--out", str(out)])  # Delta is the operator's, never defaulted


def test_tuning_pilot_and_campaign_rows_refuse_to_build_without_kappa_yaml_or_an_explicit_kappa(tmp_path):
    missing = tmp_path / "kappa.yaml"
    for args in (["--tuning"], ["--stage", "pilot"], ["--variant", "right-sized"], []):
        with pytest.raises(SystemExit):
            mx.main(args + ["--kappa-file", str(missing), "--out", str(tmp_path / "x.csv")])
        mx.main(args + ["--kappa-file", str(missing), "--kappa", "3", "--out", str(tmp_path / "x.csv")])
        assert {r["kappa"] for r in mx.read_matrix(tmp_path / "x.csv")} == {3.0}
    missing.write_text("kappa: 6.0\ntarget_priced_out: 0.02\npriced_out: 0.01\nrun_ids: [a]\n")
    assert mx.load_kappa(missing) == 6.0
    mx.main(["--stage", "pilot", "--kappa-file", str(missing), "--out", str(tmp_path / "p.csv")])
    rows = mx.read_matrix(tmp_path / "p.csv")
    assert {r["kappa"] for r in rows} == {6.0} and [r["run_id"] for r in rows] == [r["run_id"] for r in mx.build_stage("pilot")]


def test_cli_tuning_and_pilot_rows_take_delta_from_epoch_s(tmp_path):
    (tmp_path / "t.yaml").write_text("posted_cap: 5.0\nposted_onset: 0.0\ncbba_parallelism: 2.0\n")
    mx.main(["--tuning", "--epoch-s", "1.5", "--kappa", "1", "--out", str(tmp_path / "t.csv")])
    mx.main(["--stage", "pilot", "--epoch-s", "1.5", "--tuned", str(tmp_path / "t.yaml"), "--kappa", "1", "--out", str(tmp_path / "p.csv")])
    for f in ("t.csv", "p.csv"):
        assert {r["delta"] for r in mx.read_matrix(tmp_path / f)} == {1.5}
    assert [r["run_id"] for r in mx.read_matrix(tmp_path / "t.csv")] == [r["run_id"] for r in mx.build_tuning()]
