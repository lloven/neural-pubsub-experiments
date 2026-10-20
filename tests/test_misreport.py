"""Agent-misreport test (12-PLAN section 13 item 5): a seeded fraction of agents inflate their reported value or report
a tighter deadline; true and reported values are recorded per request; per arm, the gain of the misreporting agents
is their realised utility minus their truthful counterfactual on the paired seed."""

from __future__ import annotations

import json

import pytest

from scripts import analyze_v2 as an
from scripts import experiment_matrix_v2 as mx
from scripts import multi_vm_runner as m
from src.measurement.epoch_log import Decision, EpochLog, EpochRecord
from src.workload import edge_generator as eg
from src.workload import schedules as ws
from tests.test_edge_generator import FakeTime, Poster, _decided, _seq

W = {"LAM_STAR": "6", "KAPPA": "1.0"}


def test_same_agents_marked_in_every_mode_and_only_reports_change():
    seq = _seq(seed=3, duration_s=120.0)
    runs = {mode: ws.misreport(seq, seed=3, mode=mode, fraction=0.2) for mode in ws.MISREPORT_FACTORS}
    marked = {mode: {k for k, t in truth.items() if t["misreporter"]} for mode, (_, truth) in runs.items()}
    assert marked["none"] == marked["value"] == marked["urgency"]
    assert 0.1 < len(marked["none"]) / len(seq) < 0.3
    assert runs["none"][0] == seq  # the truthful run offers the sequence unchanged
    for mode, (rep, truth) in runs.items():
        assert [r.req_id for r in rep] == [r.req_id for r in seq] and [r.t for r in rep] == [r.t for r in seq]
        for r, t in zip(rep, seq):
            row = truth[r.req_id]
            assert (row["true_value"], row["true_deadline_ms"]) == (t.value, t.deadline_ms)
            assert (row["reported_value"], row["reported_deadline_ms"]) == (r.value, r.deadline_ms)
            lie = row["misreporter"] and mode != "none"
            assert r.value == pytest.approx(t.value * (ws.MISREPORT_FACTORS["value"] if lie and mode == "value" else 1))
            assert r.deadline_ms == pytest.approx(
                t.deadline_ms * (ws.MISREPORT_FACTORS["urgency"] if lie and mode == "urgency" else 1))
    assert ws.misreport(seq, seed=4, mode="value", fraction=0.2)[1] != runs["value"][1]  # seeded per run seed
    with pytest.raises(KeyError):
        ws.misreport(seq, seed=3, mode="lie", fraction=0.2)


def test_generator_logs_true_and_reported_per_request():
    seq = _seq(seed=3)
    rep, truth = ws.misreport(seq, seed=3, mode="value", fraction=0.5)
    ft = FakeTime(0.0)
    rows = ft.run(eg.run_edge("E1", rep, Poster(ft, _decided(None)), t0=1.0, now=ft.now, sleep=ft.sleep,
                              truth=truth))
    assert rows and all(r["kind"] == "request" for r in rows)
    for r in rows:
        assert {k: r[k] for k in truth[r["req_id"]]} == truth[r["req_id"]]
    base = ["--origin", "E1", "--seed", "1", "--lam-star", "6", "--kappa", "1", "--duration", "1", "--t0", "0",
            "--epoch-t0", "0", "--out-dir", "x"]
    a = eg._parse_args(base)
    assert (a.misreport, a.misreport_fraction) == ("none", 0.2)
    assert eg._parse_args(base + ["--misreport", "urgency", "--misreport-fraction", "0.3"]).misreport == "urgency"
    with pytest.raises(SystemExit):
        eg._parse_args(base + ["--misreport", "lie"])
    man = eg.manifest("E1", rep, truthful=seq)
    assert man["true_sequence_hash"] == ws.offered_sequence_hash(seq) != man["offered_sequence_hash"]


def test_runner_passes_the_misreport_treatment():
    cmd = m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=5, warmup_s=10, measurement_s=60,
                                      origin="E2", t0=1.0, epoch_t0=0.0, epoch_s=2.0,
                                      workload_env={**W, "MISREPORT": "value", "MISREPORT_FRACTION": "0.2"})
    assert "--misreport value" in cmd and "--misreport-fraction 0.2" in cmd
    plain = m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=5, warmup_s=10, measurement_s=60,
                                        origin="E2", t0=1.0, epoch_t0=0.0, epoch_s=2.0, workload_env=W)
    assert "--misreport none" in plain


def test_matrix_rows_and_truthful_counterparts(tmp_path, monkeypatch):
    """E-M: one cell per arm and misreport mode at W0 rho 1.3 (tight), five evaluation seeds, testbed; every row's
    truthful counterfactual (same arm, load and seed, misreport none) is an E-A or E-C row of the same matrix."""
    rows = mx.build("right-sized")
    em = [r for r in rows if r["experiment"] == "E-M"]
    assert {r["arm"] for r in em} == set(mx.MISREPORT_ARMS) and {r["misreport"] for r in em} == {"value", "urgency"}
    assert {r["seed"] for r in em} == set(mx.EVALUATION_SEEDS[:5]) and len(em) == len(mx.MISREPORT_ARMS) * 2 * 5
    assert all(r["venue"] == "testbed" and (r["workload"], r["rho"], r["deadline"]) == ("W0", 1.3, "tight")
               and r["misreport_fraction"] == 0.2 for r in em)
    truthful = {(r["arm"], r["workload"], r["rho"], r["deadline"], r["seed"]) for r in rows
                if r["misreport"] == "none" and r["experiment"] in ("E-A", "E-C") and r["fault"] == "none"}
    assert all((r["arm"], r["workload"], r["rho"], r["deadline"], r["seed"]) in truthful for r in em)
    assert all(r["misreport_fraction"] == 0.2 for r in rows)  # every run marks the same agents
    # The runner hands the treatment to the generators.
    path = tmp_path / "m.csv"
    mx.write_csv(em, path)
    got = []
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    monkeypatch.setattr(m, "run_single", lambda **k: got.append(k) or {"status": "completed"})
    monkeypatch.setattr("sys.argv", ["x", "--lam-star", "6", "--kappa", "1", "--matrix", str(path)])
    m.main()
    assert len(got) == len(em)
    assert {(k["workload_env"]["MISREPORT"], k["workload_env"]["MISREPORT_FRACTION"]) for k in got} == \
        {("value", "0.2"), ("urgency", "0.2")}


def test_central_log_records_pipeline_completion(tmp_path):
    """The centralised arms log each pipeline's end on its origin's line, as the DomainBroker does, so realised
    utility is measured the same way for every arm."""
    from src.measurement.epoch_log import read_run
    from tests.test_centralised_offered_sequence import _central, _offered, _submit

    b, c = _central(tmp_path)
    ok = _submit(c, _offered(1, origin="E2", value=3.0))
    pid = next(iter(b.central_log.stage_info))
    b._drop_pipeline(pid, success=True)
    b.central_log.flush()
    (ev,) = [s for r in read_run(tmp_path) for s in r.segments]
    assert (ev["req_id"], ev["domain"], ev["event"], ev["success"]) == ("r000001", "E2", "complete", True)
    assert ok["t_admit"] is not None and ev["t"] >= ok["t_admit"]


# ------------------------------------------------------------------ analysis


def _run_dir(tmp_path, name, outcomes, *, misreport, exa=False):
    """A run directory: generator rows (true and reported values) plus the epoch log's decisions and completions.
    outcomes: req_id -> (misreporter, true value, true deadline ms, admitted, completed after s, payment)."""
    d = tmp_path / name
    d.mkdir()
    gen, decisions, segs, vcg = [], [], [], {}
    for rid, (liar, v, dl, admitted, after_s, pay) in outcomes.items():
        gen.append({"kind": "request", "req_id": rid, "t_offered": 100.0, "t_sent": 100.0,
                    "status": "decided", "misreporter": liar, "true_value": v, "true_deadline_ms": dl,
                    "reported_value": v, "reported_deadline_ms": dl})
        decisions.append(Decision(rid, "r/E1/E1/eo" if admitted else None, None if exa else pay, None,
                                  None if admitted else "price"))
        if exa and admitted:
            vcg[rid] = pay
        if admitted:
            segs.append({"req_id": rid, "domain": "E1", "event": "complete", "success": after_s is not None,
                         "t": 100.0 + (after_s or 0.0)})
    (d / "gen-E1.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gen))
    EpochLog(d, "E1").write(EpochRecord(run_id=name, domain="E1", epoch=0, t_tick=100.0, decisions=decisions,
                                        segments=segs))
    if exa:
        EpochLog(d, "exa").write(EpochRecord(run_id=name, domain="exa", epoch=0, t_tick=100.0, vcg_payments=vcg))
    (d / "manifest.json").write_text(json.dumps({"arm": None if exa else "DEP", "config": "EXA" if exa else "DEP",
                                                 "seed": 101, "status": "completed"}))
    (d / "gen-E1.json").write_text(json.dumps({"origin": "E1", "misreport": misreport, "seed": 101}))
    return d


def test_request_outcomes_realised_utility(tmp_path):
    d = _run_dir(tmp_path, "a", {
        "r1": (True, 5.0, 1000.0, True, 0.5, 2.0),    # completed in time: 5 - 2
        "r2": (True, 5.0, 1000.0, True, 1.5, 2.0),    # late: pays, earns nothing
        "r3": (False, 4.0, 1000.0, False, None, 0.0),  # rejected: 0
        "r4": (True, 3.0, 1000.0, True, None, 1.0),   # failed: -1
    }, misreport="value")
    out = {r["req_id"]: r for r in an.request_outcomes(d)}
    assert {k: v["utility"] for k, v in out.items()} == {"r1": 3.0, "r2": -2.0, "r3": 0.0, "r4": -1.0}
    assert out["r1"]["misreporter"] and not out["r3"]["misreporter"] and out["r1"]["misreport"] == "value"
    assert {(r["arm"], r["seed"]) for r in out.values()} == {("DEP", 101)}
    e = _run_dir(tmp_path, "b", {"r1": (True, 5.0, 1000.0, True, 0.5, 1.5)}, misreport="none", exa=True)
    assert [r["utility"] for r in an.request_outcomes(e)] == [3.5]  # EXA: the agent's Clarke payment


def test_misreport_gain_is_paired_by_seed_and_agent():
    rows = []
    for seed in (101, 102, 103):
        for arm, gain in (("DEP", 1.0), ("EXA", 0.0)):
            for rid, base in (("r1", 2.0), ("r2", 4.0), ("r3", 7.0)):
                liar = rid != "r3"
                for mode in ("none", "value"):
                    u = base + (gain * seed / 100 if mode == "value" and liar else 0.0)
                    rows.append({"arm": arm, "seed": seed, "misreport": mode, "req_id": rid, "misreporter": liar,
                                 "utility": u})
    res = an.misreport_gain(rows, n_boot=200)
    dep, exa = res[("DEP", "value")], res[("EXA", "value")]
    assert dep["n"] == 3 and dep["mean_diff"] == pytest.approx((1.01 + 1.02 + 1.03) / 3)
    assert dep["n_agents"] == 6 and dep["ci_mean"][0] > 0
    assert exa["mean_diff"] == 0.0
    with pytest.raises(ValueError, match="shared seeds"):
        an.misreport_gain([r for r in rows if r["misreport"] == "none" or r["seed"] == 101])
