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
    mx.main(["--stage", stage, "--out", str(out)])
    assert mx.read_matrix(out) == mx.build_stage(stage)
    assert f"{stage}:" in capsys.readouterr().out
