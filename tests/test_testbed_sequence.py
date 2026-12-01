"""The on-VM stage driver and its decision quantities (08b sections 1.1 and 5; 15 section 3.5): knee fit and the
derived Delta, the tokens-per-demand prediction, request outcomes, E1 saturation, sample size, and a stage loop
that holds the 5GTN lock for the stage, logs every run and stops on the first failed run. No ssh, Docker or HTTP."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import experiment_matrix_v2 as mx
from scripts import multi_vm_runner as m
from scripts import testbed_sequence as ts


# ------------------------------------------------------------------ knee, Delta, tokens per demand


def test_knee_fit_finds_the_break_of_completion_against_rate():
    rates = list(mx.KNEE_RATES)
    flat_then_falling = [1.0 if r <= 6 else 1.0 - 0.08 * (r - 6) for r in rates]
    assert ts.knee_fit(rates, flat_then_falling) == pytest.approx(6.0, abs=0.15)
    assert ts.knee_fit(rates, [0.99 if r <= 4 else 0.99 - 0.1 * (r - 4) for r in rates]) == pytest.approx(4.0, abs=0.15)


@pytest.mark.parametrize("lam, delta", [(6.0, 2.0), (5.0, 2.5), (7.0, 1.5), (2.4, 5.0), (12.0, 1.0)])
def test_delta_is_twelve_over_the_knee_in_half_seconds(lam, delta):
    assert ts.delta_for(lam) == delta


def test_knee_band():
    assert ts.in_band(2.4) and ts.in_band(12.0) and not ts.in_band(2.3) and not ts.in_band(12.5)


def test_predicted_knee_falls_with_tokens_per_demand_and_inverts():
    lams = [ts.predict_lambda(t) for t in (256, 1024, 4096)]
    assert lams[0] > lams[1] > lams[2] > 0
    t6 = ts.tpd_for(6.0)
    assert ts.predict_lambda(t6) == pytest.approx(6.0, rel=0.01)


def test_corrected_tokens_per_demand_moves_the_knee_toward_the_target():
    """Measured knee above the target: more tokens per demand; the predictor is scaled by measured / predicted."""
    tpd = 2048.0
    pred = ts.predict_lambda(tpd)
    assert ts.corrected_tpd(tpd, measured=2 * pred, target=pred) > tpd
    assert ts.corrected_tpd(tpd, measured=pred, target=pred) == pytest.approx(tpd, rel=0.01)


# ------------------------------------------------------------------ outcomes, saturation, sample size


def test_outcomes_count_completion_within_deadline_over_offered_in_the_window():
    reqs = [{"req_id": "a", "t_offered": 5.0}, {"req_id": "b", "t_offered": 11.0, "reject_reason": "priced_out"},
            {"req_id": "c", "t_offered": 12.0}, {"req_id": "d", "t_offered": 13.0}, {"req_id": "e", "t_offered": 14.0}]
    deadlines = {"a": 100.0, "c": 1000.0, "d": 1000.0, "e": 1000.0}
    completes = {"a": (True, 5.05), "c": (True, 12.5), "d": (True, 14.5), "e": (False, 14.2)}
    o = ts.outcomes(reqs, deadlines, completes, t_measure=10.0)
    assert o["offered"] == 4 and o["completed"] == 1 and o["completion"] == pytest.approx(0.25)
    assert o["latency_ms_mean"] == pytest.approx(1000.0)  # c 500 ms, d 1500 ms (late but completed)
    assert o["priced_out_share"] == pytest.approx(0.25)


def test_e1_saturation_share_is_the_measured_epochs_with_nothing_exported():
    def rec(k, cb, eo, d="E1"):
        return SimpleNamespace(domain=d, epoch=k, export={(d, "cb"): cb, (d, "eo"): eo})

    recs = [rec(0, 0, 0), rec(1, 0, 0), rec(2, 3, 0), rec(3, 0, 0), rec(1, 0, 0, d="E2")]
    assert ts.e1_saturated_share(recs, k0=1) == pytest.approx(2 / 3)
    assert ts.e1_saturated_share([], k0=0) is None


def test_e1_saturation_is_not_applicable_where_no_export_is_logged():
    """The centralised arms' E1 lines carry no Export at all (empty, not zero), which read as 'saturated in
    every epoch' in the pilot; saturation is defined on the blocks a domain exports."""
    recs = [SimpleNamespace(domain="E1", epoch=k, export={}) for k in range(5)]
    assert ts.e1_saturated_share(recs, k0=1) is None


def test_seeds_needed_follows_the_08_formula():
    assert ts.n_required(71.4, 70.7) == 10   # (2.80 x 71.4 / 70.7)^2 + 2 = 9.996: 08b's n = 10 at 70.7 ms
    assert ts.n_required(71.4, 115.5) == 5
    assert ts.n_required(0.0, 1.0) == 2


# ------------------------------------------------------------------ the stage loop


@pytest.fixture
def cluster(monkeypatch, tmp_path):
    seen = SimpleNamespace(calls=[], runs=[], lock_owner=None)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path)

    def idle(vm, session, dry_run=False):
        seen.calls.append(("idle", vm.name))
        if seen.lock_owner and seen.lock_owner != session:
            raise RuntimeError(f"{vm.name} is in use: lock {seen.lock_owner}")

    monkeypatch.setattr(m, "assert_cluster_idle", idle)
    monkeypatch.setattr(m, "write_lock", lambda vm, s, end, dry_run=False, start=None:
                        seen.calls.append(("lock", vm.name, s, end, start)))
    monkeypatch.setattr(m, "remove_lock", lambda vm, s, dry_run=False: seen.calls.append(("unlock", vm.name, s)))

    def run_row(r, **k):
        seen.runs.append((r["run_id"], k))
        d = tmp_path / "v2" / r["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps({"status": "completed", "t_start": 0, "t_end": 60}))
        return {"status": "completed"}

    monkeypatch.setattr(m, "run_row", run_row)
    return seen


def _stage(tmp_path, rows, gate, **kw):
    opslog = tmp_path / "OPERATIONS_LOG.md"
    lines = []
    ts.run_stage("knee", rows, lam_star=6.0, kappa=1.0, epoch_s=2.0, tokens_per_demand=3000.0, opslog=opslog,
                 gate=gate, progress=lines.append, **kw)
    return opslog, lines


def test_stage_holds_one_lock_runs_every_row_and_releases(cluster, tmp_path):
    rows = mx.build_stage("knee")[:3]
    opslog, lines = _stage(tmp_path, rows, gate=lambda d: {"ok": True, "failures": []})
    assert [r for r, _ in cluster.runs] == [r["run_id"] for r in rows]
    assert all(k["hold_lock"] and k["session"].startswith("NPS-knee-") for _, k in cluster.runs)
    assert {k["tokens_per_demand"] for _, k in cluster.runs} == {3000.0} and {k["epoch_s"] for _, k in cluster.runs} == {2.0}
    locks = [c for c in cluster.calls if c[0] == "lock"]
    unlocks = [c for c in cluster.calls if c[0] == "unlock"]
    assert len(locks) == len(rows) * len(m.VMS) and len(unlocks) == len(m.VMS)  # taken, refreshed between runs
    assert len({c[2] for c in locks}) == 1  # one session's lock throughout
    assert cluster.calls.index(locks[-1]) < cluster.calls.index(unlocks[0])
    log = opslog.read_text()
    assert log.count("\n") == 2 + len(rows) and "knee start" in log and "knee done" in log
    assert sum(" 1/3 " in x or " 3/3 " in x for x in lines) >= 2  # per-run progress lines


def test_stage_stops_on_the_first_failed_gate_and_releases_the_lock(cluster, tmp_path):
    rows = mx.build_stage("knee")[:3]
    def gate(d):
        bad = d.name == rows[1]["run_id"]
        return {"ok": not bad, "failures": ["G-c vm1 epoch 4"] if bad else []}

    with pytest.raises(ts.StageStopped, match="G-c"):
        _stage(tmp_path, rows, gate=gate)
    assert len(cluster.runs) == 2
    assert sum(c[0] == "unlock" for c in cluster.calls) == len(m.VMS)
    assert "STOPPED" in (tmp_path / "OPERATIONS_LOG.md").read_text()


def test_stage_refuses_a_lock_owned_by_someone_else(cluster, tmp_path):
    cluster.lock_owner = "MELD-x"
    with pytest.raises(RuntimeError, match="in use"):
        _stage(tmp_path, mx.build_stage("knee")[:2], gate=lambda d: {"ok": True, "failures": []})
    assert not cluster.runs and not any(c[0] == "lock" for c in cluster.calls)


def test_stage_resume_skips_runs_that_completed_with_passing_gates(cluster, tmp_path):
    rows = mx.build_stage("knee")[:3]
    d = tmp_path / "v2" / rows[0]["run_id"]
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"status": "completed"}))
    (d / "gates.json").write_text(json.dumps({"ok": True}))
    _stage(tmp_path, rows, gate=lambda d: {"ok": True, "failures": []}, resume=True)
    assert [r for r, _ in cluster.runs] == [r["run_id"] for r in rows[1:]]


def test_gate_runs_in_the_platform_image_on_the_control_core():
    cmd = ts.gate_cmd(m.RESULTS_BASE / "v2" / "RUN")
    s = " ".join(cmd)
    assert cmd[:3] == ["docker", "run", "--rm"] and "--network none" in s and "--cpuset-cpus 0" in s
    assert f"{(m.RESULTS_BASE / 'v2' / 'RUN').resolve()}:/run" in s and f"{ts.ROOT}:/w:ro" in s
    assert "-m scripts.testbed_sequence gate /run" in s and ts.GATE_IMAGE in cmd


def test_dry_run_starts_nothing_and_writes_no_log(cluster, tmp_path):
    rows = mx.build_stage("knee")[:2]
    opslog, lines = _stage(tmp_path, rows, gate=lambda d: pytest.fail("no gate on a dry run"), dry_run=True)
    assert not opslog.exists() and all(k["dry_run"] for _, k in cluster.runs)
    assert any("gate:" in x for x in lines)


# ------------------------------------------------------------------ analysis and the host-side dry run


def _gates(tmp_path, row, **kw):
    g = {"run_id": row["run_id"], "arm": row["arm"], "seed": row["seed"], "ok": True, "failures": [], "minutes": 15.0,
         "tokens_per_demand": 3000.0, "completion": 1.0, "latency_ms_mean": 900.0, "priced_out_share": 0.0,
         "offered": 1000, "e1_saturated_share": 0.2, "summary": {"G-e": {"mean_lag_ms": 2.0}},
         "welfare": {"w_f": 100.0, "w_dep": 90.0, "exposure": 4.0, "rule": 3.0, "staleness": 3.0}, **kw}
    if row["arm"] == "EXA":
        g["r5"] = {"exa_epochs": 300, "over_bid_epochs": 45, "share": 0.15, "valid": True}
    d = tmp_path / row["run_id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "gates.json").write_text(json.dumps(g))


def test_knee_analysis_reports_lambda_delta_and_the_tokens_decision(tmp_path):
    rows = mx.build_stage("knee")
    for r in rows:
        rate = r["rho"] * mx.KNEE_LAM_REF
        _gates(tmp_path, r, completion=1.0 if rate <= 5 else 1.0 - 0.07 * (rate - 5))
    lines = []
    dec = ts.analyze_knee(rows, tmp_path, out=lines.append)
    assert dec["lam_star"] == pytest.approx(5.0, abs=0.15) and dec["delta_s"] == 2.5 and dec["in_band"]
    assert "B1" in dec["fits"] and "DEP" in dec["fits"] and dec["priced_out_at_0.8"] == 0.0


def test_pilot_analysis_reports_every_decision_quantity(tmp_path):
    rows = mx.build_stage("pilot")
    for r in rows:
        _gates(tmp_path, r, latency_ms_mean=900.0 + 10 * r["seed"] * (r["arm"] == "DEP"),
               minutes=14.0 + 0.1 * r["seed"])
    lines = []
    dec = ts.analyze_pilot(rows, tmp_path, out=lines.append)
    cell = dec["cells"]["W0@1.3"]
    assert cell["r5"]["valid"] and cell["e1_saturated_max"] == pytest.approx(0.2)
    assert cell["DEP-B1 latency_ms_mean"]["sigma_d"] == pytest.approx(10.0)
    assert not dec["retime_wall_clock"] and dec["G-e"]["checks"] > 0 and not dec["gate_failures"]


def test_host_side_dry_run_of_a_stage_needs_no_numpy(tmp_path):
    import subprocess
    import sys

    from tests.test_runner_testbed import BLOCK, ROOT
    mx.write_csv(mx.build_stage("knee")[:2], tmp_path / "k.csv")
    code = BLOCK + f"""
from pathlib import Path
from scripts import multi_vm_runner as m, testbed_sequence as ts
m.RESULTS_BASE = Path({str(tmp_path)!r})
raise SystemExit(ts.main(["run", "--stage", "knee", "--matrix", {str(tmp_path / "k.csv")!r}, "--lam-star", "6",
                          "--kappa", "1", "--epoch-s", "2", "--tokens-per-demand", "3000", "--dry-run"]))
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "[dry-run] gate:" in out.stdout and "2/2 start" in out.stdout


def test_a_run_that_raises_tears_the_cluster_down_and_releases_the_lock(cluster, tmp_path, monkeypatch):
    """run_single leaves the containers up when it raises mid-run; the stage leaves none (V-12)."""
    stops = []
    monkeypatch.setattr(m, "stop_cluster", lambda **k: stops.append(k))

    def boom(r, **k):
        raise RuntimeError("federation refused")

    monkeypatch.setattr(m, "run_row", boom)
    with pytest.raises(RuntimeError, match="federation"):
        _stage(tmp_path, mx.build_stage("knee")[:2], gate=lambda d: {"ok": True, "failures": []})
    assert len(stops) == 1 and sum(c[0] == "unlock" for c in cluster.calls) == len(m.VMS)


def test_stage_wrapper_writes_the_stage_csv_runs_the_driver_and_logs_the_exit(tmp_path):
    """scripts/testbed_stage.sh is what a tmux session on VM1 runs: one stage, its CSV, a log with the exit code."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHON": sys.executable, "NPS_LOG_DIR": str(tmp_path), "NPS_STAGE_DIR": str(tmp_path)}
    out = subprocess.run(["bash", str(ts.ROOT / "scripts" / "testbed_stage.sh"), "tuning", "--select", "seed == 11 and "
                          "knob == 'parallelism' and parallelism == 1.0", "--lam-star", "6", "--kappa", "1",
                          "--epoch-s", "2", "--tokens-per-demand", "3000", "--dry-run"],
                         cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert mx.read_matrix(tmp_path / "tuning.csv") == mx.apply_kappa(mx.build_tuning(), 1.0)  # the explicit --kappa
    log = (tmp_path / "tuning.log").read_text()
    assert "1/1 start" in log and log.rstrip().endswith("EXIT 0")


# ------------------------------------------------------------------ orchestrator rulings R2-R6


def test_knee_reports_g_b_and_g_d_without_stopping_other_stages_stop():
    """R6: overload is the point of the knee, so G-b and G-d are reported there; every other stage stops on them."""
    fails = ["G-b vm1/detect realised mean 0.3 s > 1.1 x recipe", "G-d vm2 epoch 4 idle while queued 0.2 s"]
    assert ts.blocking_failures("knee", fails) == []
    assert ts.blocking_failures("knee", fails + ["G-c E1 epoch 3"]) == ["G-c E1 epoch 3"]
    for stage in ("smoke", "tuning", "pilot", "campaign"):
        assert ts.blocking_failures(stage, fails) == fails


def test_knee_stage_continues_past_g_b_and_prints_g_d_loudly(cluster, tmp_path):
    rows = mx.build_stage("knee")[:2]
    opslog, lines = _stage(tmp_path, rows, gate=lambda d: {"ok": False, "failures": ["G-d vm1 epoch 9 idle"]})
    assert len(cluster.runs) == 2
    assert any("G-d" in x and "INSTRUMENT" in x for x in lines)


def test_core0_above_80_percent_is_an_instrument_warning():
    assert ts.core0_warnings({"vm1": 0.85, "vm2": 0.3, "vm3": None}) == ["core 0 on vm1 busy 85% (> 80%)",
                                                                        "no core-0 reading from vm3"]
    assert ts.core0_warnings({"vm1": 0.5}) == []


def test_knee_stage_refuses_rows_at_another_delta(cluster, tmp_path):
    with pytest.raises(SystemExit, match="Delta"):
        ts.check_stage_rows("knee", mx.build_stage("knee", delta=2.5), epoch_s=2.0)
    ts.check_stage_rows("knee", mx.build_stage("knee", delta=2.5), epoch_s=2.5)


def test_pilot_refuses_rows_without_tuned_values():
    """R4: the pilot runs at the tuned posted cap, onset and CBBA parallelism."""
    with pytest.raises(SystemExit, match="tuned"):
        ts.check_stage_rows("pilot", mx.build_stage("pilot"), epoch_s=2.0)
    tuned = {"posted_cap": 10.0, "posted_onset": 0.0, "cbba_parallelism": 1.0}
    ts.check_stage_rows("pilot", mx.apply_tuned(mx.build_stage("pilot"), tuned), epoch_s=2.0)


def test_knee_analysis_asks_for_the_fixed_point_rerun_when_delta_moves(tmp_path):
    """R2: knee at Delta 2 s; a derived Delta other than 2 s reruns the knee once at it before anything else."""
    rows = mx.build_stage("knee")
    for r in rows:
        rate = r["rho"] * mx.KNEE_LAM_REF
        _gates(tmp_path, r, epoch_s=2.0, completion=1.0 if rate <= 5 else 1.0 - 0.07 * (rate - 5))
    lines = []
    dec = ts.analyze_knee(rows, tmp_path, out=lines.append)
    assert dec["rerun_delta"] == 2.5 and any("fixed-point" in x and "2.5" in x for x in lines)
    again = mx.build_stage("knee", delta=2.5)
    for r in again:
        rate = r["rho"] * mx.KNEE_LAM_REF
        _gates(tmp_path, r, epoch_s=2.5, completion=1.0 if rate <= 5 else 1.0 - 0.07 * (rate - 5))
    dec = ts.analyze_knee(again, tmp_path, out=lines.append)
    assert dec["rerun_delta"] is None and dec["fixed_point"]


def test_pilot_flags_a_kappa_reset_on_low_r5_or_high_priced_out(tmp_path):
    """R3: R-5 below 10% or DEP priced_out above 50% at rho 1.3: kappa is re-set and the pilot repeats."""
    rows = mx.build_stage("pilot")
    for r in rows:
        _gates(tmp_path, r, priced_out_share=0.6 if r["arm"] == "DEP" else 0.0)
    lines = []
    dec = ts.analyze_pilot(rows, tmp_path, out=lines.append)
    assert dec["kappa_reset"] and any("kappa" in x for x in lines)
    for r in rows:
        _gates(tmp_path, r, priced_out_share=0.1)
    assert not ts.analyze_pilot(rows, tmp_path, out=lines.append)["kappa_reset"]


def test_tuning_analysis_writes_the_tuned_file_the_pilot_rows_read(tmp_path):
    rows = mx.build_tuning()
    for r in rows:
        best = (r["arm"] == "DEPR" and r["cap"] == 20.0 and r["onset"] == 0.5) or (r["arm"] == "CBBA" and r["parallelism"] == 4.0)
        _gates(tmp_path, r, welfare={"w_f": 100.0, "w_dep": 95.0 if best else 80.0, "exposure": None, "rule": None,
                                    "staleness": None, "w_delivered": 90.0 if best else 70.0})
    out = tmp_path / "tuned.yaml"
    ts.analyze_tuning(rows, tmp_path, out=lambda s: None, tuned_path=out)
    assert mx.load_tuned(out) == {"posted_cap": 20.0, "posted_onset": 0.5, "cbba_parallelism": 4.0}
    import yaml
    assert yaml.safe_load(out.read_text())["epoch_s"] == rows[0]["delta"]  # the Delta the tuned values hold at


def test_posted_cap_and_onset_are_tuned_on_the_posted_rule_and_its_realised_welfare(tmp_path):
    """u_0 and phi_max are chosen on DEPR (the reported posted rule) by realised welfare, not on DEP's W_dep."""
    rows = mx.build_tuning()
    assert {r["arm"] for r in rows if r["knob"] == "posted_cap_onset"} == {"DEPR"}
    for r in rows:
        dr = r["arm"] == "DEPR"
        _gates(tmp_path, r, welfare={"w_f": 100.0, "exposure": None, "rule": None, "staleness": None,
                                    "w_dep": 99.0 if dr and r["cap"] == 40.0 else 80.0,
                                    "w_delivered": 85.0 if dr and (r["cap"], r["onset"]) == (10.0, 0.5) else 60.0})
    got = ts.analyze_tuning(rows, tmp_path, out=lambda s: None, tuned_path=tmp_path / "tuned.yaml")
    assert (got["posted_cap"], got["posted_onset"]) == (10.0, 0.5)


def test_cbba_parallelism_is_selected_on_realised_not_admitted_welfare(tmp_path):
    """CBBA's failure mode inflates admitted welfare (W_dep) with awards that miss their deadline; its parallelism is
    chosen on realised welfare (``w_delivered``, the value completed in time), never on W_dep."""
    rows = mx.build_tuning()
    for r in rows:
        cb = r["arm"] == "CBBA"
        _gates(tmp_path, r, welfare={"w_f": 100.0, "exposure": None, "rule": None, "staleness": None,
                                    "w_dep": 99.0 if cb and r["parallelism"] == 64.0 else 80.0,
                                    "w_delivered": 85.0 if cb and r["parallelism"] == 8.0 else 60.0})
    out = tmp_path / "tuned.yaml"
    assert ts.analyze_tuning(rows, tmp_path, out=lambda s: None, tuned_path=out)["cbba_parallelism"] == 8.0


def test_stage_wrapper_runs_the_knee_rerun_and_a_tuned_pilot(tmp_path):
    import os
    import subprocess
    import sys

    (tmp_path / "tuned.yaml").write_text("posted_cap: 5.0\nposted_onset: 0.0\ncbba_parallelism: 2.0\n")
    (tmp_path / "kappa.yaml").write_text("kappa: 6.0\ntarget_priced_out: 0.02\npriced_out: 0.01\nrun_ids: [a]\n")
    env = {**os.environ, "PYTHON": sys.executable, "NPS_LOG_DIR": str(tmp_path), "NPS_STAGE_DIR": str(tmp_path),
           "NPS_TUNED": str(tmp_path / "tuned.yaml"), "NPS_KAPPA": str(tmp_path / "kappa.yaml")}
    common = ["--lam-star", "6", "--tokens-per-demand", "3000", "--dry-run"]
    for stage, sel, delta, kappa in (("knee@2.5", "run_id.startswith('KNEE_B1_rate2_')", "2.5", ["--kappa", "1"]),
                                     ("pilot", "run_id.startswith('PILOT_DEP_W0') and seed == 1", "2", [])):
        out = subprocess.run(["bash", str(ts.ROOT / "scripts" / "testbed_stage.sh"), stage, "--select", sel,
                              "--epoch-s", delta, *kappa, *common], cwd=tmp_path, env=env, capture_output=True,
                             text=True)
        assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
        assert (tmp_path / f"{stage}.log").read_text().rstrip().endswith("EXIT 0")
    assert {r["delta"] for r in mx.read_matrix(tmp_path / "knee@2.5.csv")} == {2.5}
    assert {(r["cap"], r["kappa"]) for r in mx.read_matrix(tmp_path / "pilot.csv")} == {(5.0, 6.0)}


# ------------------------------------------------------------------ kappa calibration (G-4: priced_out < 2% at rho 0.8)


def _kappa_gates(tmp_path, curve):
    """*curve*: kappa -> priced_out, or kappa -> one priced_out per development seed."""
    rows = mx.build_stage("kappa", delta=1.5, kappas=tuple(curve))
    for r in rows:
        po = curve[r["kappa"]]
        po = po[mx.DEVELOPMENT_SEEDS.index(r["seed"])] if isinstance(po, tuple) else po
        _gates(tmp_path, r, priced_out_share=po, completion=0.9, summary={"admitted": 500})
    return rows


def test_kappa_analysis_picks_the_smallest_kappa_under_two_percent_and_writes_kappa_yaml(tmp_path):
    rows = _kappa_gates(tmp_path, {2.0: 0.30, 3.0: 0.12, 4.0: 0.015, 6.0: 0.004, 8.0: 0.0, 12.0: 0.0})
    lines, out = [], tmp_path / "kappa.yaml"
    dec = ts.analyze_kappa(rows, tmp_path, out=lines.append, kappa_path=out)
    assert dec["kappa"] == 4.0 and mx.load_kappa(out) == 4.0
    import yaml
    doc = yaml.safe_load(out.read_text())
    assert doc["target_priced_out"] == 0.02 and doc["priced_out"] == 0.015
    assert doc["run_ids"] == sorted(r["run_id"] for r in rows) or doc["run_ids"] == [r["run_id"] for r in rows]
    assert any("kappa 4" in x and "priced_out 0.015" in x and "admitted 500" in x for x in lines)


def test_kappa_analysis_averages_the_development_seeds_and_picks_the_binding_kappa(tmp_path):
    """The operating kappa: the smallest grid value whose mean priced_out over the development seeds is under 2%.
    The binding kappa (E-P): the largest grid value whose mean priced_out is at least 0.10, so the prices act."""
    rows = _kappa_gates(tmp_path, {0.5: (0.30, 0.40, 0.35), 1.0: (0.12, 0.09, 0.10), 2.0: (0.08, 0.10, 0.09),
                                   4.0: (0.01, 0.03, 0.03), 6.0: (0.01, 0.0, 0.02), 8.0: (0.0, 0.0, 0.0)})
    out = tmp_path / "kappa.yaml"
    dec = ts.analyze_kappa(rows, tmp_path, out=lambda s: None, kappa_path=out)
    assert (dec["kappa"], dec["kappa_bind"]) == (6.0, 1.0)  # kappa 4's mean is 0.0233; kappa 2's 0.09
    assert mx.load_kappa(out) == 6.0 and mx.load_kappa_bind(out) == 1.0
    assert ts.KAPPA_BIND_TARGET == mx.KAPPA_BIND_TARGET == 0.10


def test_kappa_analysis_writes_no_binding_kappa_when_no_grid_value_reaches_it(tmp_path):
    rows = _kappa_gates(tmp_path, {2.0: 0.05, 4.0: 0.01})
    lines, out = [], tmp_path / "kappa.yaml"
    dec = ts.analyze_kappa(rows, tmp_path, out=lines.append, kappa_path=out)
    assert dec["kappa"] == 4.0 and dec["kappa_bind"] is None
    with pytest.raises(ValueError, match="kappa_bind"):
        mx.load_kappa_bind(out)
    assert any("binding" in x.lower() for x in lines)


def test_kappa_analysis_says_when_no_kappa_meets_the_target_and_suggests_the_next_grid(tmp_path):
    rows = _kappa_gates(tmp_path, {2.0: 0.40, 4.0: 0.20, 8.0: 0.10})
    lines, out = [], tmp_path / "kappa.yaml"
    dec = ts.analyze_kappa(rows, tmp_path, out=lines.append, kappa_path=out)
    assert dec["kappa"] is None and not out.exists()
    # priced_out halves per doubling of kappa (inverse in kappa): 0.02 at kappa 8 x 0.1 / 0.02 = 40, bracketed
    assert dec["next_grid"] == (30.0, 40.0, 60.0, 80.0)
    assert any("no kappa" in x.lower() for x in lines) and any("30 40 60 80" in x for x in lines)


def test_kappa_rows_run_at_their_own_delta_and_stop_on_g_b_and_g_d():
    rows = mx.build_stage("kappa", delta=1.5)
    ts.check_stage_rows("kappa", rows, epoch_s=1.5)
    with pytest.raises(SystemExit, match="Delta"):
        ts.check_stage_rows("kappa", rows, epoch_s=2.0)
    assert ts.blocking_failures("kappa", ["G-b vm1 x", "G-d E1 y"]) == ["G-b vm1 x", "G-d E1 y"]


def test_stage_wrapper_builds_the_kappa_rows_at_the_drivers_epoch_s(tmp_path):
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHON": sys.executable, "NPS_LOG_DIR": str(tmp_path), "NPS_STAGE_DIR": str(tmp_path),
           "NPS_KAPPA_GRID": "2 4"}
    out = subprocess.run(["bash", str(ts.ROOT / "scripts" / "testbed_stage.sh"), "kappa", "--select",
                          "run_id.startswith('KAPPA_DEPR_k4_')", "--lam-star", "7.4", "--epoch-s", "1.5",
                          "--tokens-per-demand", "3615", "--dry-run"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    rows = mx.read_matrix(tmp_path / "kappa.csv")
    assert sorted({(r["kappa"], r["delta"]) for r in rows}) == [(2.0, 1.5), (4.0, 1.5)]
    assert "kappa 4 (per row)" in out.stdout  # the operations log records the kappa the rows ran at


def test_tuning_and_pilot_rows_must_match_the_drivers_epoch_s(tmp_path):
    tuned = {"posted_cap": 10.0, "posted_onset": 0.0, "cbba_parallelism": 1.0}
    for stage, rows in (("tuning", mx.build_tuning()), ("pilot", mx.apply_tuned(mx.build_stage("pilot"), tuned))):
        ts.check_stage_rows(stage, rows, epoch_s=2.0)
        with pytest.raises(SystemExit, match="Delta"):
            ts.check_stage_rows(stage, rows, epoch_s=1.5)


def test_stage_wrapper_builds_tuning_rows_at_the_drivers_epoch_s(tmp_path):
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHON": sys.executable, "NPS_LOG_DIR": str(tmp_path), "NPS_STAGE_DIR": str(tmp_path)}
    subprocess.run(["bash", str(ts.ROOT / "scripts" / "testbed_stage.sh"), "tuning", "--select", "seed == 11", "--kappa", "4",
                    "--lam-star", "7.4", "--epoch-s", "1.5", "--tokens-per-demand", "3615", "--dry-run"],
                   cwd=tmp_path, env=env, capture_output=True, text=True)
    assert {r["delta"] for r in mx.read_matrix(tmp_path / "tuning.csv")} == {1.5}


# ------------------------------------------------------------------ the campaign stage (about 150 h on one lock)


def test_long_stage_refreshes_the_lock_end_from_the_measured_pace_and_logs_hours_left(cluster, tmp_path, monkeypatch):
    rows = mx.build_campaign(delta=2.0)[:4]
    clock = iter(range(0, 10 ** 6, 30))  # every time.time() call advances 30 s
    monkeypatch.setattr(ts.time, "time", lambda: float(next(clock)))
    opslog, _ = _stage(tmp_path, rows, gate=lambda d: {"ok": True, "failures": []})
    locks = [c for c in cluster.calls if c[0] == "lock"]
    by_write = [locks[i] for i in range(0, len(locks), len(m.VMS))]
    assert len(by_write) == len(rows)  # taken once, refreshed after each of the first three runs
    starts = {c[4] for c in locks}
    assert len(starts) == 1 and None not in starts  # the lock keeps its original start
    ends = [c[3] for c in by_write]
    assert ends[0] - starts.pop() >= 60 * 1.5 * sum(r["minutes"] for r in rows)  # the whole stage, with margin
    assert ends[1] < ends[0]  # runs here take seconds: the measured pace replaces the 1.5 x plan margin
    runs = [x for x in opslog.read_text().splitlines() if "gates PASS" in x]
    assert len(runs) == len(rows) and all(" h left" in x and "lock to " in x for x in runs)


def test_campaign_rows_must_be_tuned_evaluation_rows_at_the_drivers_delta():
    rows = mx.build_campaign(delta=1.5)
    with pytest.raises(SystemExit, match="tuned"):
        ts.check_stage_rows("campaign", rows, epoch_s=1.5)
    tuned = mx.apply_tuned(rows, {"posted_cap": 20.0, "posted_onset": 0.0, "cbba_parallelism": 64.0})
    ts.check_stage_rows("campaign", tuned, epoch_s=1.5)
    with pytest.raises(SystemExit, match="Delta"):
        ts.check_stage_rows("campaign", tuned, epoch_s=2.0)
    with pytest.raises(SystemExit, match="seed"):
        ts.check_stage_rows("campaign", tuned[:1] + [{**tuned[1], "seed": 2}], epoch_s=1.5)



def test_strengthen_rows_must_be_tuned_development_rows_at_the_drivers_delta():
    rows = mx.build_stage("strengthen", delta=1.5, kappa=4.0)
    with pytest.raises(SystemExit, match="tuned"):
        ts.check_stage_rows("strengthen", rows, epoch_s=1.5)
    tuned = mx.apply_tuned(rows, {"posted_cap": 20.0, "posted_onset": 0.0, "cbba_parallelism": 64.0})
    ts.check_stage_rows("strengthen", tuned, epoch_s=1.5)
    with pytest.raises(SystemExit, match="Delta"):
        ts.check_stage_rows("strengthen", tuned, epoch_s=2.0)
    for seed in (101, 11):
        with pytest.raises(SystemExit, match="seed"):
            ts.check_stage_rows("strengthen", tuned[:1] + [{**tuned[1], "seed": seed}], epoch_s=1.5)


def test_stage_wrapper_builds_strengthen_with_kappa_yaml_tuned_and_the_drivers_delta(tmp_path):
    import os
    import subprocess
    import sys

    (tmp_path / "tuned.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "kappa.yaml").write_text("kappa: 4.0\n")
    env = {**os.environ, "PYTHON": sys.executable, "NPS_LOG_DIR": str(tmp_path), "NPS_STAGE_DIR": str(tmp_path),
           "NPS_TUNED": str(tmp_path / "tuned.yaml"), "NPS_KAPPA": str(tmp_path / "kappa.yaml")}
    cmd = ["bash", str(ts.ROOT / "scripts" / "testbed_stage.sh"), "strengthen", "--select",
           "run_id == 'STR_DEPF_W0-rho1.3_tight_seed-1'",
           "--lam-star", "6.98", "--epoch-s", "1.5", "--tokens-per-demand", "3615", "--dry-run"]
    out = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    rows = mx.read_matrix(tmp_path / "strengthen.csv")
    assert len(rows) == 36 and {(r["delta"], r["cap"], r["parallelism"]) for r in rows} == {(1.5, 20.0, 64.0)}
    assert sorted({r["kappa"] for r in rows}) == [1.0, 2.0, 4.0] and "1/1 start" in out.stdout

def test_campaign_analysis_counts_completed_and_passing_runs_per_cell_and_hours_left(tmp_path):
    rows = [r for r in mx.build_campaign(delta=1.5) if r["experiment"] == "E-A" and r["arm"] == "DEP"
            and r["workload"] == "W0" and r["rho"] == 1.3]
    tight = sorted((r for r in rows if r["deadline"] == "tight"), key=lambda r: r["seed"])
    relaxed = [r for r in rows if r["deadline"] == "relaxed"]
    assert len(tight) == len(relaxed) == 10
    for r in tight[:3]:
        _gates(tmp_path, r, status="completed")
    _gates(tmp_path, tight[3], status="completed", ok=False, failures=["G-c E1 epoch 3"])
    lines = []
    dec = ts.analyze_campaign(rows, tmp_path, out=lines.append)
    t = dec["cells"][("E-A", "DEP", "W0@1.3", "tight")]
    assert (t["planned"], t["completed"], t["passing"]) == (10, 4, 3)
    assert dec["cells"][("E-A", "DEP", "W0@1.3", "relaxed")] == {"planned": 10, "completed": 0, "passing": 0,
                                                                 "hours_left": pytest.approx(10 * 15.0 / 60)}
    assert t["hours_left"] == pytest.approx(7 * 15.0 / 60)  # the measured minutes per run (15 in _gates)
    assert dec["passing"] == 3 and dec["planned"] == 20 and dec["hours_left"] == pytest.approx(17 * 15.0 / 60)
    assert any("E-A DEP W0@1.3 tight" in x and "3/10" in x for x in lines)


def test_stage_wrapper_builds_the_campaign_once_and_forwards_the_driver_arguments(tmp_path):
    import os
    import subprocess
    import sys

    (tmp_path / "tuned.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "kappa.yaml").write_text("kappa: 4.0\n")
    env = {**os.environ, "PYTHON": sys.executable, "NPS_LOG_DIR": str(tmp_path), "NPS_STAGE_DIR": str(tmp_path),
           "NPS_TUNED": str(tmp_path / "tuned.yaml"), "NPS_KAPPA": str(tmp_path / "kappa.yaml")}
    cmd = ["bash", str(ts.ROOT / "scripts" / "testbed_stage.sh"), "campaign", "--select",
           "experiment == 'E-A' and arm == 'DEP' and seed == 101 and workload == 'W0' and rho == 1.3 and deadline == 'tight'",
           "--lam-star", "6.98", "--epoch-s", "1.5", "--tokens-per-demand", "3615", "--dry-run"]
    out = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    rows = mx.read_matrix(tmp_path / "campaign.csv")
    assert len(rows) == 653 and {(r["delta"], r["kappa"], r["cap"], r["parallelism"]) for r in rows} == {(1.5, 4.0, 20.0, 64.0)}
    assert (tmp_path / "campaign.order.yaml").exists() and "1/1 start" in out.stdout
    before = (tmp_path / "campaign.csv").stat().st_mtime_ns
    subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert (tmp_path / "campaign.csv").stat().st_mtime_ns == before  # built only if missing


def test_run_completion_counts_against_the_offered_deadline_for_every_arm(tmp_path):
    """A batched arm (EXA, CBBA, HBA) logs the deadline left at its clearing as ``deadline_ms`` and the offered one
    as ``deadline_orig_ms``; latency runs from the offer, so completion compares it with the offered deadline, as
    for DEP (whose logged deadline is the offered one). E-A EXA W4 tight seed-101: 678 of 4526 against the remaining
    deadline, 2018 against the offered one."""
    from src.measurement.epoch_log import Arrival, EpochLog, EpochRecord

    (tmp_path / "gen-E1.jsonl").write_text("\n".join(json.dumps(
        {"kind": "request", "req_id": q, "t_offered": 10.0}) for q in ("exa", "dep")) + "\n")
    done = [{"event": "complete", "req_id": q, "success": True, "t": 10.8} for q in ("exa", "dep")]
    log = EpochLog(tmp_path, "E1")
    log.write(EpochRecord("t", "E1", 5, 10.0, segments=done, arrivals=[
        Arrival("exa", "exa", "cqi_chain", "E1", 1.0, 300.0, False, [], deadline_orig_ms=1000.0),  # 700 ms waited
        Arrival("dep", "dep", "cqi_chain", "E1", 1.0, 1000.0, False, [])]))
    assert ts._run_outcomes(tmp_path, t_measure=0.0)["completed"] == 2


def test_w_delivered_is_the_value_completed_within_the_offered_deadline(tmp_path):
    """W_dep counts every admitted request; W_delivered only those of the measured population that completed within
    their offered deadline: an on-time completion counts, a late one and a rejection do not."""
    from scripts.replay import hindsight, replay
    from src.measurement.epoch_log import Arrival, Decision, EpochLog, EpochRecord

    (tmp_path / "gen-E1.jsonl").write_text("\n".join(json.dumps(
        {"kind": "request", "req_id": q, "t_offered": 10.0}) for q in ("ontime", "late", "rejected")) + "\n")
    done = [{"event": "complete", "req_id": "ontime", "success": True, "t": 10.8},
            {"event": "complete", "req_id": "late", "success": True, "t": 11.5}]
    EpochLog(tmp_path, "E1").write(EpochRecord("t", "E1", 5, 10.0, segments=done, arrivals=[
        Arrival(q, q, "cqi_chain", "E1", v, 1000.0, False, []) for q, v in (("ontime", 2.0), ("late", 3.0),
                                                                             ("rejected", 5.0))],
        decisions=[Decision("ontime", "cqi_chain/E1/E1/cb", 0.1, None, None),
                   Decision("late", "cqi_chain/E1/E1/cb", 0.1, None, None),
                   Decision("rejected", None, None, None, "capacity")]))
    o = ts._run_outcomes(tmp_path, t_measure=0.0)
    assert o["completed"] == 1 and o["w_delivered"] == pytest.approx(2.0)
    assert hindsight.w_dep(replay.load_epochs(tmp_path)) == pytest.approx(5.0)


def test_gate_welfare_carries_w_f_offered_over_the_measured_epochs():
    r = lambda k, **kw: SimpleNamespace(epoch=k, **{"w_f": 10.0, "w_f_offered": 12.0, "w_dep": 8.0, "exposure": 1.0,
                                                    "rule": 0.5, "staleness": 0.5, "stale_counts": 0.375,
                                                    "stale_prices": 0.125, **kw})
    w = ts.run_welfare([r(0, w_f_offered=99.0), r(1), r(2)], k0=1)
    assert w == {"w_f": 20.0, "w_f_offered": 24.0, "w_dep": 16.0, "exposure": 2.0, "rule": 1.0, "staleness": 1.0,
                 "stale_counts": 0.75, "stale_prices": 0.25}
    assert ts.run_welfare([r(1, w_f_offered=None)], k0=1)["w_f_offered"] is None


def test_w_delivered_uses_the_true_value_and_deadline_of_the_generator_log(tmp_path):
    """E-M: the brokers log the reported value and deadline; W_delivered counts the TRUE value of a request
    completed within its TRUE deadline (the generator's ``true_value`` / ``true_deadline_ms``)."""
    from src.measurement.epoch_log import Arrival, EpochLog, EpochRecord

    (tmp_path / "gen-E1.jsonl").write_text("\n".join(json.dumps(
        {"kind": "request", "req_id": q, "t_offered": 10.0, "true_value": tv, "true_deadline_ms": td})
        for q, tv, td in (("inflated", 2.0, 1000.0), ("urgent", 4.0, 1000.0))) + "\n")
    done = [{"event": "complete", "req_id": q, "success": True, "t": 10.8} for q in ("inflated", "urgent")]
    EpochLog(tmp_path, "E1").write(EpochRecord("t", "E1", 5, 10.0, segments=done, arrivals=[
        Arrival("inflated", "inflated", "cqi_chain", "E1", 3.0, 1000.0, False, []),  # value x 1.5 reported
        Arrival("urgent", "urgent", "cqi_chain", "E1", 4.0, 750.0, False, [])]))  # deadline x 0.75 reported
    o = ts._run_outcomes(tmp_path, t_measure=0.0)
    assert o["completed"] == 2 and o["w_delivered"] == pytest.approx(6.0)


def test_gate_welfare_takes_w_f_offered_from_every_offered_epoch_when_the_replay_has_them():
    """With the generator log the replay's W*(F) offered covers every offered epoch, those without a line too (a
    killed centre): the run's welfare sums that per-epoch map over the measured epochs."""
    r = lambda k: SimpleNamespace(epoch=k, **{x: 1.0 for x in ts.WELFARE})
    w = ts.run_welfare([r(0), r(1)], k0=1, offered_by_epoch={0: 99.0, 1: 5.0, 2: 7.0})
    assert w["w_f_offered"] == pytest.approx(12.0) and w["w_dep"] == pytest.approx(1.0)


def test_rebase_rows_must_be_tuned_evaluation_rows_at_the_drivers_delta():
    rows = mx.build_rebase(delta=1.5)
    with pytest.raises(SystemExit, match="tuned"):
        ts.check_stage_rows("rebase", rows, epoch_s=1.5)
    tuned = mx.apply_tuned(rows, {"posted_cap": 20.0, "posted_onset": 0.0, "cbba_parallelism": 64.0})
    ts.check_stage_rows("rebase", tuned, epoch_s=1.5)
    with pytest.raises(SystemExit, match="Delta"):
        ts.check_stage_rows("rebase", tuned, epoch_s=2.0)
    for seed in (2, 11):
        with pytest.raises(SystemExit, match="seed"):
            ts.check_stage_rows("rebase", tuned[:1] + [{**tuned[1], "seed": seed}], epoch_s=1.5)


def test_rebase_analysis_is_the_campaign_progress(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(ts, "analyze_campaign", lambda rows, results, out=print: seen.append(len(rows)))
    path = tmp_path / "rebase.csv"
    mx.write_csv(mx.build_rebase(delta=1.5), path)
    assert ts.main(["analyze", "--stage", "rebase", "--matrix", str(path), "--results", str(tmp_path)]) == 0
    assert seen == [198]


def test_stage_wrapper_builds_rebase_with_kappa_yaml_tuned_and_the_drivers_delta(tmp_path):
    import os
    import subprocess
    import sys

    (tmp_path / "tuned.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "kappa.yaml").write_text("kappa: 4.0\n")
    env = {**os.environ, "PYTHON": sys.executable, "NPS_LOG_DIR": str(tmp_path), "NPS_STAGE_DIR": str(tmp_path),
           "NPS_TUNED": str(tmp_path / "tuned.yaml"), "NPS_KAPPA": str(tmp_path / "kappa.yaml")}
    cmd = ["bash", str(ts.ROOT / "scripts" / "testbed_stage.sh"), "rebase", "--select",
           "run_id == 'E-B_DEPF-GOV0_W0-rho1.3_tight_seed-101'",
           "--lam-star", "6.98", "--epoch-s", "1.5", "--tokens-per-demand", "3615", "--dry-run"]
    out = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    rows = mx.read_matrix(tmp_path / "rebase.csv")
    assert len(rows) == 198 and {(r["delta"], r["cap"], r["parallelism"]) for r in rows} == {(1.5, 20.0, 64.0)}
    assert sorted({r["kappa"] for r in rows}) == [1.0, 2.0, 4.0] and "1/1 start" in out.stdout
    assert (tmp_path / "rebase.order.yaml").exists()


def test_binding_rows_run_tuned_at_their_delta_on_evaluation_seeds_only():
    rows = mx.apply_tuned(mx.build_binding(delta=1.5, kappa_bind=1.0),
                          {"posted_cap": 20.0, "posted_onset": 0.0, "cbba_parallelism": 64.0})
    ts.check_stage_rows("binding", rows, epoch_s=1.5)
    with pytest.raises(SystemExit, match="Delta"):
        ts.check_stage_rows("binding", rows, epoch_s=2.0)
    with pytest.raises(SystemExit, match="tuned"):
        ts.check_stage_rows("binding", [{**rows[0], "cap": None}], epoch_s=1.5)
    with pytest.raises(SystemExit, match="seed"):
        ts.check_stage_rows("binding", [{**rows[0], "seed": 1}], epoch_s=1.5)


def test_kappa_run_that_prices_out_everything_is_reported_not_stopping():
    """A kappa grid bracketing the binding point from below has values at which DEPR admits nothing: a priced-out run
    is the measurement (priced_out near 1), so its admission-dependent vacuity checks are reported in the kappa stage;
    they still stop it when the run admitted something, and every other stage still stops on them."""
    fails = ["vacuous: admitted 0 of 1700 offered at rho 0.8", "vacuous: G-a checked 0 epochs",
             "vacuous: G-d checked 0 epochs", "vacuous: G-b checked 0 stage rows"]
    assert ts.blocking_failures("kappa", fails) == []
    assert ts.blocking_failures("kappa", fails + ["G-c E1 epoch 3"]) == ["G-c E1 epoch 3"]
    assert ts.blocking_failures("kappa", fails[1:]) == fails[1:]  # admitted something: G-a 0 is a defect
    assert ts.blocking_failures("campaign", fails) == fails
