"""Pre-campaign stage rows (08b sections 1.1, 5, 6; 15 section 3.5): remote smoke, knee and pilot, each on
development seeds only, each runnable by the runner as specified, each emitted as a CSV by the matrix CLI."""

from __future__ import annotations

from itertools import product
from pathlib import Path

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


def test_kappa_stage_is_the_posted_rule_at_its_cap_on_every_development_seed_one_row_per_kappa_and_seed():
    """kappa is calibrated on the posted rule the paper reports (DEPR) at its configured cap phi_max = 20, over every
    development seed, on a grid that reaches below 4 so the smallest kappa meeting the target is bracketed from below."""
    rows = mx.build_stage("kappa", delta=1.5)
    assert sorted({r["kappa"] for r in rows}) == list(mx.KAPPA_GRID) and min(mx.KAPPA_GRID) < 4
    assert len(rows) == len(mx.KAPPA_GRID) * len(mx.DEVELOPMENT_SEEDS)
    assert {(r["arm"], r["cap"], r["onset"], r["workload"], r["rho"], r["deadline"], r["seed_role"], r["delta"])
            for r in rows} == {("DEPR", 20.0, 0.0, "W0", 0.8, "tight", "development", 1.5)}
    assert {r["seed"] for r in rows} == set(mx.DEVELOPMENT_SEEDS) == {1, 2, 3}
    assert {(r["warmup_s"], r["measurement_s"]) for r in rows} == {(120, 300)}
    assert "KAPPA_DEPR_k4_D1.5_seed-1" in {r["run_id"] for r in rows} and len({r["run_id"] for r in rows}) == len(rows)
    assert all(m.matrix_refusal(r) is None for r in rows)
    assert sorted({r["kappa"] for r in mx.build_stage("kappa", delta=2.0, kappas=(5, 7.5))}) == [5.0, 7.5]


def test_cli_emits_the_kappa_stage_at_its_delta_and_grid(tmp_path):
    out = tmp_path / "kappa.csv"
    mx.main(["--stage", "kappa", "--epoch-s", "1.5", "--kappa-grid", "2", "5", "--out", str(out)])
    rows = mx.read_matrix(out)
    assert [(r["run_id"], r["kappa"], r["delta"]) for r in rows] == [
        (f"KAPPA_DEPR_k{k}_D1.5_seed-{s}", float(k), 1.5) for k in (2, 5) for s in (1, 2, 3)]
    with pytest.raises(SystemExit):
        mx.main(["--stage", "kappa", "--out", str(out)])  # Delta is the operator's, never defaulted


def test_code_defaults_equal_the_configured_values():
    """The posted cap phi_max and Delta a broker falls back to are the configured ones (deploy/tuned.yaml), so a
    row that sets neither runs the paper's values."""
    import inspect

    import yaml

    from src.broker.admission import DomainHost
    from src.market.defaults import DEFAULT_MAX_FACTOR
    from src.measurement.epoch_clock import DEFAULT_EPOCH_S

    doc = yaml.safe_load((Path(mx.__file__).resolve().parents[1] / "deploy" / "tuned.yaml").read_text())
    assert DEFAULT_MAX_FACTOR == doc["posted_cap"] == mx.KAPPA_CAP
    assert DEFAULT_EPOCH_S == doc["epoch_s"]
    assert inspect.signature(DomainHost).parameters["epoch_s"].default == DEFAULT_EPOCH_S


# ------------------------------------------------------------------ binding cells (E-P: posted prices where they act)


def test_binding_stage_is_depr_dep_and_the_central_references_at_the_binding_kappa_on_evaluation_seeds():
    from collections import Counter

    rows = mx.build_binding(delta=1.5, kappa_bind=0.5)
    assert mx.BINDING_EXPERIMENT not in {e for e, *_ in mx._cells(True)} | {"TUNE", "KAPPA", "KNEE", "PILOT",
                                                                           "SMOKE", "STR", "E-K"}
    assert Counter((r["arm"], r["rho"]) for r in rows) == {(a, rho): 10 for a in ("DEPR", "DEP", "B1", "EXA")
                                                           for rho in (0.8, 1.3)}
    assert {(r["experiment"], r["workload"], r["deadline"], r["kappa"], r["delta"], r["seed_role"], r["minutes"])
            for r in rows} == {(mx.BINDING_EXPERIMENT, "W0", "tight", 0.5, 1.5, "evaluation", mx.RUN_MIN)}
    assert {r["seed"] for r in rows} == set(mx.EVALUATION_SEEDS)
    ids = {r["run_id"] for r in rows}
    assert len(ids) == 80 and f"{mx.BINDING_EXPERIMENT}_DEPR_W0-rho0.8_tight_k0.5_seed-101" in ids
    assert not ids & {r["run_id"] for r in mx.build_campaign(1.5) + mx.build_rebase(1.5)}
    assert all(m.matrix_refusal(r) is None for r in rows)
    assert mx.apply_kappa(rows, 4.0) == rows  # the binding kappa survives the campaign's


def test_cli_builds_the_binding_stage_from_the_kappa_files_binding_value_never_a_default(tmp_path):
    (tmp_path / "t.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    k = tmp_path / "k.yaml"
    k.write_text("kappa: 4.0\n")
    out = tmp_path / "binding.csv"
    args = ["--stage", "binding", "--epoch-s", "1.5", "--tuned", str(tmp_path / "t.yaml"), "--kappa-file", str(k),
            "--out", str(out)]
    with pytest.raises(SystemExit):
        mx.main(args)  # no kappa_bind in the kappa file: analyze the kappa stage first
    k.write_text("kappa: 4.0\nkappa_bind: 1.0\n")
    mx.main(args)
    rows = mx.read_matrix(out)
    assert [r["run_id"] for r in rows] == [r["run_id"] for r in mx.build_binding(1.5, 1.0)]
    assert {(r["kappa"], r["cap"], r["delta"]) for r in rows} == {(1.0, 20.0, 1.5)}
    assert (tmp_path / "binding.order.yaml").exists()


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


# ------------------------------------------------------------------ the campaign stage (PI GO; testbed rows only)

TUNED = {"posted_cap": 20.0, "posted_onset": 0.0, "cbba_parallelism": 64.0}


def test_campaign_is_the_right_sized_testbed_rows_at_the_stage_delta():
    rows = mx.build_campaign(delta=1.5)
    plan = [r for r in mx.build("right-sized") if r["venue"] == "testbed"]
    assert len(rows) == len(plan) == 638 and {r["venue"] for r in rows} == {"testbed"}  # E-S is its own 5GTN stage
    assert sorted(r["run_id"] for r in rows) == sorted(r["run_id"] for r in plan)
    assert {r["delta"] for r in rows} == {1.5} and "E-S" not in {r["experiment"] for r in rows}
    assert {r["seed_role"] for r in rows} == {"evaluation"} and all(m.matrix_refusal(r) is None for r in rows)


def test_campaign_order_is_seeded_shuffled_and_blocked_by_seed():
    rows = mx.build_campaign(delta=1.5)
    seeds = [r["seed"] for r in rows]
    assert seeds == sorted(seeds)  # all of seed s, then s + 1
    assert [r["run_id"] for r in rows] == [r["run_id"] for r in mx.build_campaign(delta=1.5)]  # deterministic
    block = [r["run_id"] for r in rows if r["seed"] == 101]
    plain = [r["run_id"] for r in mx.build("right-sized") if r["venue"] == "testbed" and r["seed"] == 101]
    assert block != plain and sorted(block) == sorted(plain)
    other = [r["run_id"] for r in mx.build_campaign(delta=1.5, order_seed=mx.CAMPAIGN_ORDER_SEED + 1)]
    assert other != [r["run_id"] for r in rows]


def test_campaign_refuses_development_and_tuning_seeds():
    ok = mx.build_campaign(delta=1.5)
    mx.check_campaign_seeds(ok)
    for seed in (*mx.DEVELOPMENT_SEEDS, *mx.TUNING_SEEDS):
        with pytest.raises(ValueError, match="seed"):
            mx.check_campaign_seeds(ok[:3] + [{**ok[3], "seed": seed}])



# ------------------------------------------------------------------ strengthen (development seeds, full length)


def test_strengthen_is_the_route_split_and_the_kappa_sweep_on_development_seeds():
    rows = mx.build_stage("strengthen", delta=1.5, kappa=4.0)
    assert len(rows) == 9 + 27 and len({r["run_id"] for r in rows}) == len(rows)
    assert {r["seed"] for r in rows} == set(mx.DEVELOPMENT_SEEDS) and {r["seed_role"] for r in rows} == {"development"}
    assert {(r["experiment"], r["ledger_rows"], r["delta"], r["deadline"], r["workload"]) for r in rows} == {
        ("STR", "", 1.5, "tight", "W0")}
    assert {(r["minutes"], r["warmup_s"], r["measurement_s"]) for r in rows} == {(mx.RUN_MIN, 240, 600)}
    split, sweep = [r for r in rows if r["rho"] == 1.3], [r for r in rows if r["rho"] == 1.5]
    assert sorted((r["arm"], r["seed"]) for r in split) == sorted(product(("DEP", "MKT0", "DEPF"), (1, 2, 3)))
    assert {r["kappa"] for r in split} == {4.0}  # the campaign's kappa
    assert sorted((r["arm"], r["kappa"], r["seed"]) for r in sweep) == sorted(
        product(("DEP", "MKT0", "DEPF"), (1.0, 2.0, 4.0), (1, 2, 3)))
    ids = {r["run_id"] for r in rows}
    assert {"STR_DEPF_W0-rho1.3_tight_seed-1", "STR_DEP_W0-rho1.5_tight_k2_seed-1",
            "STR_MKT0_W0-rho1.5_tight_k4_seed-3"} <= ids
    assert all("route split" in r["hypothesis"] for r in split) and all("kappa sweep" in r["hypothesis"] for r in sweep)
    assert all(m.matrix_refusal(r) is None for r in rows)
    assert m.ARMS["DEPF"] == {"ALLOCATOR": "posted_first_fit"} and m.MATRIX_CONFIG["DEPF"] == "DEPF"
    from src.market.ablation import Flags
    assert Flags.from_env(m.ARMS["DEPF"]).depf


def test_strengthen_needs_the_campaign_kappa_and_refuses_evaluation_and_tuning_seeds():
    with pytest.raises(ValueError, match="kappa"):
        mx.build_stage("strengthen", delta=1.5)
    ok = mx.build_stage("strengthen", delta=1.5, kappa=4.0)
    mx.check_development_seeds(ok)
    for seed in (mx.EVALUATION_SEEDS[0], mx.EVALUATION_SEEDS[-1], *mx.TUNING_SEEDS):
        with pytest.raises(ValueError, match="seed"):
            mx.check_development_seeds(ok[:3] + [{**ok[3], "seed": seed}])


def test_cli_builds_strengthen_at_the_drivers_delta_keeping_the_sweeps_own_kappas(tmp_path):
    (tmp_path / "k.yaml").write_text("kappa: 4.0\n")
    out = tmp_path / "strengthen.csv"
    args = ["--stage", "strengthen", "--kappa-file", str(tmp_path / "k.yaml"), "--out", str(out)]
    with pytest.raises(SystemExit):
        mx.main(args)  # Delta is the operator's, never defaulted
    mx.main(args + ["--epoch-s", "1.5"])
    assert mx.read_matrix(out) == mx.build_stage("strengthen", delta=1.5, kappa=4.0)
    assert sorted({r["kappa"] for r in mx.read_matrix(out)}) == [1.0, 2.0, 4.0]


def test_apply_kappa_keeps_a_rows_own_kappa():
    rows = mx.build_stage("strengthen", delta=1.5, kappa=4.0)
    assert mx.apply_kappa(rows, 6.0) == rows
    assert {r["kappa"] for r in mx.apply_kappa(mx.build_stage("pilot"), 6.0)} == {6.0}

def test_tuned_values_fill_only_what_a_row_does_not_set():
    rows = mx.build_campaign(delta=1.5)
    own = {**rows[0], "cap": 5.0, "onset": 0.5}  # a factor that sets the cap keeps it
    out = mx.apply_tuned([own, rows[1]], TUNED)
    assert (out[0]["cap"], out[0]["onset"], out[0]["parallelism"]) == (5.0, 0.5, 64.0)
    assert (out[1]["cap"], out[1]["onset"], out[1]["parallelism"]) == (20.0, 0.0, 64.0)


def test_cli_builds_the_campaign_with_kappa_tuned_and_an_order_sidecar(tmp_path):
    (tmp_path / "t.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "k.yaml").write_text("kappa: 4.0\n")
    out = tmp_path / "campaign.csv"
    args = ["--stage", "campaign", "--epoch-s", "1.5", "--kappa-file", str(tmp_path / "k.yaml"), "--out", str(out)]
    with pytest.raises(SystemExit):
        mx.main(args)  # the campaign never runs untuned
    mx.main(args + ["--tuned", str(tmp_path / "t.yaml")])
    rows = mx.read_matrix(out)
    assert [r["run_id"] for r in rows] == [r["run_id"] for r in mx.build_campaign(delta=1.5)]
    assert {(r["delta"], r["kappa"], r["cap"], r["onset"], r["parallelism"]) for r in rows} == {(1.5, 4.0, 20.0, 0.0, 64.0)}
    import yaml
    side = yaml.safe_load((tmp_path / "campaign.order.yaml").read_text())
    assert side["order_seed"] == mx.CAMPAIGN_ORDER_SEED and side["rows"] == 638
    with pytest.raises(SystemExit):
        mx.main(["--stage", "campaign", "--tuned", str(tmp_path / "t.yaml"), "--kappa", "4", "--out", str(out)])  # no Delta


# ------------------------------------------------------------------ rebase (DEPF the deployed posted rule; evaluation)

#: The E-D DEPF rows already run on evaluation seeds (uniform mix): not built again.
ED_DEPF_DONE = {f"E-D_DEPF_W0-rho{rho:g}_tight_seed-{s}" for rho in (1.0, 1.5, 3.0) for s in range(101, 107)}


def test_rebase_is_the_depf_twins_the_depf_ablations_and_the_price_binding_sweep():
    from collections import Counter

    rows = mx.build_rebase(delta=1.5)
    assert len(rows) == 193 and len({r["run_id"] for r in rows}) == 193
    assert Counter((r["experiment"], r["arm"]) for r in rows) == {
        ("E-A", "DEPF"): 100, ("E-D", "DEPF"): 6, ("E-E", "DEPF"): 15, ("E-F", "DEPF"): 10, ("E-G", "DEPF"): 12,
        ("E-M", "DEPF"): 10, **{("E-B", a): 5 for a in ("DEPF-GOV0", "DEPF-PX0", "DEPF-LED0", "DEPF-FED0")},
        ("E-K", "DEPF"): 10, ("E-K", "MKT0"): 10}
    camp = mx.build_campaign(delta=1.5)
    # a: the DEPF twin of every campaign DEP row (same factors and seeds), less the E-D rows already run
    twins = {r["run_id"].replace("_DEP_", "_DEPF_"): r for r in camp if r["arm"] == "DEP"}
    assert len(twins) == 171 and ED_DEPF_DONE <= set(twins)
    got = {r["run_id"]: r for r in rows if r["arm"] == "DEPF" and r["experiment"] != "E-K"}
    assert set(got) == set(twins) - ED_DEPF_DONE
    keep = set(mx.FIELDS) - {"run_id", "arm", "hypothesis"}
    assert all({k: got[i][k] for k in keep} == {k: twins[i][k] for k in keep} for i in got)
    assert {r["mix"] for r in got.values() if r["experiment"] == "E-D"} == {"cqi_chain"}
    # b: the E-B ablations on DEPF, on the campaign's E-B cells and seeds (PX0 on W1, as there)
    eb = {(r["arm"], r["workload"], r["rho"], r["seed"]) for r in camp if r["experiment"] == "E-B"
          and r["arm"] in ("GOV0", "PX0", "LED0", "FED0")}
    assert {(r["arm"].removeprefix("DEPF-"), r["workload"], r["rho"], r["seed"]) for r in rows
            if r["experiment"] == "E-B"} == eb
    # c: the price-binding sweep, the kappa in the run id
    ek = [r for r in rows if r["experiment"] == "E-K"]
    assert sorted((r["arm"], r["kappa"], r["seed"]) for r in ek) == sorted(
        product(("DEPF", "MKT0"), (1.0, 2.0), range(101, 106)))
    assert {(r["workload"], r["rho"], r["deadline"]) for r in ek} == {("W0", 1.5, "tight")}
    assert "E-K_DEPF_W0-rho1.5_tight_k1_seed-101" in {r["run_id"] for r in ek}
    assert {r["kappa"] for r in rows if r["experiment"] != "E-K"} == {None}
    # every row: evaluation seeds, full length, at the stage's Delta, runnable, and new
    assert {r["seed_role"] for r in rows} == {"evaluation"} and {r["seed"] for r in rows} <= set(mx.EVALUATION_SEEDS)
    assert {(r["delta"], r["minutes"], r["warmup_s"], r["measurement_s"], r["venue"]) for r in rows} == {
        (1.5, mx.RUN_MIN, 240, 600, "testbed")}
    assert all(m.matrix_refusal(r) is None for r in rows)
    ids = {r["run_id"] for r in rows}
    assert not ids & {r["run_id"] for r in camp} and not ids & ED_DEPF_DONE
    # the E-K kappas survive the campaign's kappa; every other row takes it
    k = mx.apply_kappa(rows, 4.0)
    assert sorted((r["run_id"], r["kappa"]) for r in k if r["experiment"] == "E-K") == sorted(
        (r["run_id"], r["kappa"]) for r in ek)
    assert {r["kappa"] for r in k if r["experiment"] != "E-K"} == {4.0}


def test_rebase_order_is_seeded_shuffled_and_blocked_by_seed_and_refuses_non_evaluation_seeds():
    rows = mx.build_rebase(delta=1.5)
    seeds = [r["seed"] for r in rows]
    assert seeds == sorted(seeds)
    assert [r["run_id"] for r in rows] == [r["run_id"] for r in mx.build_rebase(delta=1.5)]
    assert [r["run_id"] for r in rows] != [r["run_id"] for r in mx.build_rebase(1.5, mx.CAMPAIGN_ORDER_SEED + 1)]
    block = [r["run_id"] for r in rows if r["seed"] == 101]
    assert block != sorted(block)  # shuffled within the seed
    for seed in (*mx.DEVELOPMENT_SEEDS, *mx.TUNING_SEEDS):
        with pytest.raises(ValueError, match="seed"):
            mx.check_campaign_seeds(rows[:3] + [{**rows[3], "seed": seed}])


def test_cli_builds_rebase_tuned_at_the_drivers_delta_keeping_the_e_k_kappas(tmp_path):
    (tmp_path / "t.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "k.yaml").write_text("kappa: 4.0\n")
    out = tmp_path / "rebase.csv"
    args = ["--stage", "rebase", "--kappa-file", str(tmp_path / "k.yaml"), "--out", str(out)]
    with pytest.raises(SystemExit):
        mx.main(args + ["--tuned", str(tmp_path / "t.yaml")])  # Delta is the operator's, never defaulted
    with pytest.raises(SystemExit):
        mx.main(args + ["--epoch-s", "1.5"])  # never untuned
    mx.main(args + ["--epoch-s", "1.5", "--tuned", str(tmp_path / "t.yaml")])
    rows = mx.read_matrix(out)
    assert [r["run_id"] for r in rows] == [r["run_id"] for r in mx.build_rebase(delta=1.5)]
    assert {(r["delta"], r["cap"], r["onset"], r["parallelism"]) for r in rows} == {(1.5, 20.0, 0.0, 64.0)}
    assert sorted({r["kappa"] for r in rows}) == [1.0, 2.0, 4.0]
    assert {r["kappa"] for r in rows if r["experiment"] != "E-K"} == {4.0}


def test_as_depr_is_every_depf_row_again_as_depr_and_nothing_else():
    """DEPR replaces DEPF as the reported posted rule: each DEPF row of a stage that ran, and each
    ablation on DEPF, runs again as DEPR with every other field the same, so DEPR pairs with DEPF seed by seed."""
    rows = mx.build_rebase(1.5)
    other = [{**rows[0], "arm": "MKT0", "run_id": rows[0]["run_id"].replace("_DEPF", "_MKT0", 1)}]
    got = mx.as_depr(rows + other)
    depf = [r for r in rows if r["arm"].split("-")[0] == "DEPF"]
    assert len(got) == len(depf) > 0
    for a, b in zip(depf, got):
        assert b["arm"] == "DEPR" + a["arm"][4:] and b["run_id"] == a["run_id"].replace("_DEPF", "_DEPR", 1)
        assert {k: v for k, v in b.items() if k not in ("arm", "run_id", "hypothesis")} == \
               {k: v for k, v in a.items() if k not in ("arm", "run_id", "hypothesis")}
        assert b["hypothesis"].startswith("DEPR in place of DEPF: ")
    assert {r["arm"] for r in got} == {"DEPR", "DEPR-GOV0", "DEPR-PX0", "DEPR-LED0", "DEPR-FED0"}
    assert all(a in m.MATRIX_CONFIG for a in {r["arm"] for r in got})


def test_cli_as_depr_rewrites_a_stage_csv(tmp_path):
    src, out = tmp_path / "rebase.csv", tmp_path / "depr.csv"
    mx.write_csv(mx.build_rebase(1.5), src)
    mx.main(["--as-depr", str(src), "--out", str(out)])
    got = mx.read_matrix(out)
    assert got and {r["arm"].split("-")[0] for r in got} == {"DEPR"}


def test_cli_as_depr_takes_a_stage_csv_from_before_a_column_existed(tmp_path):
    """The DEPF evaluation rows' CSV predates lam_star (non-scaleout stages take the stage's --lam-star): the
    rewrite leaves the missing column empty and every other field as it was."""
    import csv
    src, out = tmp_path / "campaign.csv", tmp_path / "depr.csv"
    mx.write_csv(mx.build_rebase(1.5), src)
    rows = list(csv.DictReader(open(src)))
    cols = [c for c in rows[0] if c != "lam_star"]
    with open(src, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    mx.main(["--as-depr", str(src), "--out", str(out)])
    got = list(csv.DictReader(open(out)))
    depf = [r for r in rows if r["arm"].split("-")[0] == "DEPF"]
    assert len(got) == len(depf) and {r["lam_star"] for r in got} == {""}
    assert all({k for k in cols if a[k] != b[k]} == {"arm", "run_id", "hypothesis"} for a, b in zip(depf, got))


# ------------------------------------------------------------------ the extension stage: the WAN round-trip sweep (E-R)


def test_rtt_sweep_is_depr_and_exa_at_a_national_and_a_long_wan_round_trip_on_evaluation_seeds():
    """E-R: DEPR and EXA at W0 tight rho 1.3, evaluation seeds 101-110, with every domain pair's emulated round trip
    at about 3 ms (2 ms shaped plus the testbed's 0.53-1.06 ms base: the measured national path's 2.90 ms) and at
    80 ms (above the 40 ms maximum of deploy/wan.yaml); a new experiment id."""
    from collections import Counter

    rows = mx.build_extension(delta=1.5)
    er = [r for r in rows if r["experiment"] == mx.RTT_EXPERIMENT]
    assert mx.RTT_EXPERIMENT not in {e for e, *_ in mx._cells(True)} | {
        "TUNE", "KAPPA", "KNEE", "PILOT", "SMOKE", "STR", "E-K", mx.BINDING_EXPERIMENT}
    assert Counter((r["arm"], r["wan_rtt_ms"]) for r in er) == {(a, x): 10 for a in ("DEPR", "EXA")
                                                                for x in mx.RTT_SWEEP_MS}
    assert min(mx.RTT_SWEEP_MS) == 2.0 and max(mx.RTT_SWEEP_MS) > 40.0
    assert {(r["workload"], r["rho"], r["deadline"], r["delta"], r["seed_role"], r["minutes"]) for r in er} == {
        ("W0", 1.3, "tight", 1.5, "evaluation", mx.RUN_MIN)}
    assert {r["seed"] for r in er} == set(mx.EVALUATION_SEEDS)
    ids = {r["run_id"] for r in er}
    assert len(ids) == 40 and f"{mx.RTT_EXPERIMENT}_DEPR_W0-rho1.3_tight_rtt80_seed-101" in ids
    assert not ids & {r["run_id"] for r in mx.build_campaign(1.5) + mx.build_rebase(1.5) + mx.build_binding(1.5, 1.0)}
    assert all(m.matrix_refusal(r) is None for r in rows)
    assert all(r["wan_rtt_ms"] is None for r in mx.build_campaign(1.5))  # every other row: deploy/wan.yaml


def test_wan_rtt_column_roundtrips_and_an_older_csv_without_it_loads(tmp_path):
    import csv

    rows = mx.build_extension(delta=1.5)[:2] + mx.build_campaign(1.5)[:1]
    mx.write_csv(rows, tmp_path / "x.csv")
    assert [r["wan_rtt_ms"] for r in mx.read_matrix(tmp_path / "x.csv")] == [r["wan_rtt_ms"] for r in rows]
    old = tmp_path / "old.csv"
    with open(old, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[c for c in mx.FIELDS if c != "wan_rtt_ms"], extrasaction="ignore")
        w.writeheader()
        w.writerows(mx.build_campaign(1.5)[:1])
    assert mx.read_matrix(old)[0].get("wan_rtt_ms") is None


def test_cli_and_driver_take_the_extension_stage(tmp_path):
    from scripts import testbed_sequence as ts

    (tmp_path / "t.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "k.yaml").write_text("kappa: 4.0\n")
    out = tmp_path / "extension.csv"
    mx.main(["--stage", "extension", "--epoch-s", "1.5", "--tuned", str(tmp_path / "t.yaml"), "--kappa-file",
             str(tmp_path / "k.yaml"), "--out", str(out)])
    rows = mx.read_matrix(out)
    assert [r["run_id"] for r in rows] == [r["run_id"] for r in mx.build_extension(1.5)]
    assert {(r["kappa"], r["cap"], r["delta"]) for r in rows} == {(4.0, 20.0, 1.5)}
    ts.check_stage_rows("extension", rows, epoch_s=1.5)
    with pytest.raises(SystemExit, match="seeds"):
        ts.check_stage_rows("extension", [{**rows[0], "seed": 1}], epoch_s=1.5)
    text = (Path(mx.__file__).parent / "testbed_stage.sh").read_text()
    assert "extension)" in text or "|extension" in text


def test_extension_adds_the_new_depr_ablations_on_the_cell_and_seeds_of_depr_s_e_b_ablations():
    """E-B: DEPR-SPLIT0 (the equal F2 split) and DEPR-SL (DEPR with stage items) on the cell and seeds of DEPR's
    other E-B ablations (the rebase's DEPF ablations as DEPR), so the campaign measures them; DEPR-SL is outside the
    proved region and labelled so in its run id."""
    from collections import Counter

    eb = [r for r in mx.build_extension(1.5) if r["experiment"] == "E-B"]
    depr = [r for r in mx.as_depr(mx.build_rebase(1.5)) if r["experiment"] == "E-B" and r["arm"] == "DEPR-GOV0"]
    cell = lambda r: (r["workload"], r["rho"], r["deadline"], r["delta"], r["kappa"], r["seed_role"])  # noqa: E731
    assert Counter(r["arm"] for r in eb) == {"DEPR-SPLIT0": len(depr), "DEPR-SL": len(depr)}
    assert {cell(r) for r in eb} == {cell(r) for r in depr}
    for a in ("DEPR-SPLIT0", "DEPR-SL"):
        assert sorted(r["seed"] for r in eb if r["arm"] == a) == sorted(r["seed"] for r in depr)
    sl = [r for r in eb if r["arm"] == "DEPR-SL"]
    assert all(r["outside_proved_region"] and r["run_id"].endswith("_outside-region") for r in sl)
    assert not any(r["outside_proved_region"] for r in eb if r["arm"] == "DEPR-SPLIT0")
    assert all(m.matrix_refusal(r) is None and r["arm"] in m.MATRIX_CONFIG for r in eb)
    assert len({r["run_id"] for r in mx.build_extension(1.5)}) == 40 + 2 * len(depr)
