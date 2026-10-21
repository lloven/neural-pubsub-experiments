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
    monkeypatch.setattr(m, "write_lock", lambda vm, s, end, dry_run=False: seen.calls.append(("lock", vm.name, s)))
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
    assert len(locks) == len(unlocks) == len(m.VMS)
    assert cluster.calls.index(locks[-1]) < cluster.calls.index(unlocks[0])
    log = opslog.read_text()
    assert log.count("\n") == 2 + len(rows) and "knee start" in log and "knee done" in log
    assert sum(" 1/3 " in x or " 3/3 " in x for x in lines) >= 2  # per-run progress lines


def test_stage_stops_on_the_first_failed_gate_and_releases_the_lock(cluster, tmp_path):
    rows = mx.build_stage("knee")[:3]
    def gate(d):
        return {"ok": d.name != rows[1]["run_id"], "failures": ["G-c vm1 epoch 4"]}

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
    assert mx.read_matrix(tmp_path / "tuning.csv") == mx.build_tuning()
    log = (tmp_path / "tuning.log").read_text()
    assert "1/1 start" in log and log.rstrip().endswith("EXIT 0")
