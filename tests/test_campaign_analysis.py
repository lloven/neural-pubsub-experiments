"""Extraction helpers of scripts.campaign_analysis on a hand-built run directory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import campaign_analysis as ca

T0, WARM = 1000.0, 10.0  # generator start and warm-up: measurement second 0 is t = 1010


def _run(tmp_path, *, sovereign=False):
    d = tmp_path / "run"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"epoch_t0": 1000.0, "epoch_s": 1.0, "seed": 1, "arm": "DEP"}))
    (d / "gen-E1.json").write_text(json.dumps({"origin": "E1", "t0": T0, "warmup": WARM}))
    reqs = [  # (req_id, offered at, value, route, reject reason, admitted at)
        ("a", 1005.0, 9.0, "t/E1/E1/cb", None, 1005.1),  # warm-up: never counted
        ("b", 1011.0, 2.0, "t/E1/E2/cb", None, 1011.2),  # completes in time, non-origin edge
        ("c", 1012.0, 3.0, "t/E1/E1/eo", None, 1012.1),  # completes after its deadline
        ("d", 1013.0, 4.0, None, "priced_out", 1013.05),  # rejected
        ("e", 1020.0, 5.0, "t/E1/E1/cb", None, 1020.3),  # completes in time, after the cut
    ]
    with (d / "gen-E1.jsonl").open("w") as f:
        for rid, t, v, route, why, ta in reqs:
            f.write(json.dumps({"kind": "request", "req_id": rid, "t_offered": t, "true_value": v,
                                "route_id": route, "reject_reason": why, "t_admit": ta}) + "\n")
        f.write(json.dumps({"kind": "event", "req_id": "b"}) + "\n")
    lines = [
        {"epoch": 11, "domain": "E1", "t_tick": 1011.0, "stale_peers": [],
         "arrivals": [{"req_id": r, "deadline_ms": 1000.0, "sovereign": sovereign} for r in "bcd"],
         "decisions": [{"req_id": "b", "route_id": "t/E1/E2/cb"}, {"req_id": "c", "route_id": "t/E1/E1/eo"},
                       {"req_id": "d", "route_id": None}],
         "segments": [{"event": "complete", "req_id": "b", "success": True, "t": 1011.5},
                      {"event": "complete", "req_id": "c", "success": True, "t": 1014.0}]},
        {"epoch": 20, "domain": "E1", "t_tick": 1020.0, "stale_peers": ["C"],
         "arrivals": [{"req_id": "e", "deadline_ms": 2000.0, "sovereign": False}],
         "decisions": [{"req_id": "e", "route_id": "t/E1/E1/cb"}],
         "segments": [{"event": "complete", "req_id": "e", "success": True, "t": 1021.0}]},
    ]
    (d / "epochs-E1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return d


def test_request_table_counts_the_measurement_window_only(tmp_path):
    rows = ca.request_table(_run(tmp_path))
    assert [r["req_id"] for r in rows] == ["b", "c", "d", "e"]
    by = {r["req_id"]: r for r in rows}
    assert by["b"]["done"] and not by["c"]["done"] and not by["d"]["admitted"] and by["e"]["done"]
    assert by["b"]["t"] == pytest.approx(1.0) and by["b"]["latency_ms"] == pytest.approx(500.0)
    assert by["b"]["non_origin_edge"] and not by["e"]["non_origin_edge"]
    assert by["d"]["decision_ms"] == pytest.approx(50.0)


def test_run_outcomes(tmp_path):
    out = ca.outcomes(ca.request_table(_run(tmp_path)))
    assert out["offered"] == 4 and out["admitted"] == 3 and out["completed"] == 2
    assert out["completion"] == pytest.approx(0.5) and out["completion_of_admitted"] == pytest.approx(2 / 3)
    assert out["realised_welfare"] == pytest.approx(7.0)  # b (2) + e (5)
    assert out["non_origin_edge_fraction"] == pytest.approx(1 / 3)
    assert out["admitted_minus_rejected_value"] == pytest.approx((2 + 3 + 5) / 3 - 4)


def test_split_at_a_fault(tmp_path):
    pre, post = ca.split(ca.request_table(_run(tmp_path)), t_cut=1015.0)
    assert (pre["offered"], pre["completed"], post["offered"], post["completed"]) == (3, 1, 1, 1)


def test_bins_and_recovery():
    rows = [{"t": t, "done": ok} for t, ok in
            [(1, True), (2, True), (11, True), (12, True), (21, False), (22, False), (31, False), (32, True),
             (41, True), (42, True)]]
    b = ca.bins(rows, width=10.0)
    assert [x["completion"] for x in b] == [1.0, 1.0, 0.0, 0.5, 1.0]
    # fault at 20, heal at 30: pre-fault level 1.0; the first bin at or above 0.95 from the heal starts at 40
    assert ca.recovery_s(b, t_fault=20.0, t_heal=30.0) == pytest.approx(10.0)
    assert ca.recovery_s(b[:4], t_fault=20.0, t_heal=30.0) is None


def test_stale_detection_resolves_the_rule_instant_below_a_tick(tmp_path):
    """The stale rule fires stale_peer_epochs x Delta after the tick of the last Export the domain received from the
    peer; the first epoch line listing the peer quantises that to a tick (1.5 s)."""
    import csv
    d = tmp_path / "run"
    d.mkdir()
    (d / "flags.json").write_text(json.dumps({"STALE_PEER_EPOCHS": "2"}))
    e1 = [{"epoch": k, "domain": "E1", "t_tick": 1000.0 + 1.5 * k, "epoch_s": 1.5,
           "stale_peers": ["E2"] if 1000.0 + 1.5 * k > 1013.2 else []} for k in range(12)]
    e2 = [{"epoch": k, "domain": "E2", "t_tick": 1000.04 + 1.5 * k, "epoch_s": 1.5, "stale_peers": []}
          for k in range(7)]  # E2's broker dies after its epoch-6 tick (1009.04)
    for name, lines in (("E1", e1), ("E2", e2)):
        (d / f"epochs-{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    with (d / "traffic-E2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("t", "tag", "sender", "receiver", "kind", "dir"))
        w.writeheader()
        for k in range(7):
            w.writerow({"t": 1000.06 + 1.5 * k, "tag": k, "sender": "E2", "receiver": "E1", "kind": "/v2/export",
                        "dir": "req"})
            if k < 6:  # E2's last push (epoch 6) drew no reply: E1 never received it
                w.writerow({"t": 1000.06 + 1.5 * k, "tag": k, "sender": "E1", "receiver": "E2",
                            "kind": "/v2/export", "dir": "resp"})
    got = ca.first_stale_s(d, peer="E2", t_fault=1009.3, domain="E1")
    assert got == pytest.approx(1000.04 + 1.5 * 5 + 3.0 - 1009.3)  # 1.24 s, not the tick at 1013.5 (4.2 s)
    assert ca.first_stale_s(d, peer="C", t_fault=1009.3, domain="E1") is None  # no Export from C at all


def test_recovery_resolves_at_one_second_bins():
    rows = [{"t": t / 4, "done": t / 4 < 20.0 or t / 4 >= 33.4} for t in range(0, 4 * 50)]
    assert ca.RECOVERY_BIN_S == 1.0
    rec = ca.recovery_s(ca.bins(rows, ca.RECOVERY_BIN_S), t_fault=20.0, t_heal=30.0)
    assert rec == pytest.approx(4.0) and rec % 10  # 10 s bins would give 10.0


def test_e_f_splits_at_the_end_of_the_kill_and_runs_a_fault_free_control(tmp_path, monkeypatch):
    runs = []
    for fault in ("kill_quarter", "kill_half", "none"):
        for arm in ("DEP", "B1", "RR"):
            for s in (101, 102):
                d = tmp_path / "v2" / f"{arm}-{fault}-{s}"
                d.mkdir(parents=True)
                if fault != "none":
                    (d / "faults.json").write_text(json.dumps({"t_start": 1200.0, "t_end": 1206.3}))
                runs.append({"experiment": "E-F", "arm": arm, "fault": fault, "seed": s, "dir": d.name})
    # offers at 1201-1205 (inside the kill) and 1207-1209 (after it); the measurement window starts at 1000
    reqs = [{"t_offered": t, "t": t - 1000.0, "done": t > 1206.3, "admitted": True, "value": 1.0, "reason": None,
             "latency_ms": 1.0, "decision_ms": 1.0, "non_origin_edge": False} for t in range(1201, 1210)]
    monkeypatch.setattr(ca, "request_table", lambda d: reqs)
    monkeypatch.setattr(ca, "t_measure", lambda d: 1000.0)
    ca.e_f(runs, tmp_path, tmp_path / "out")
    rows = ca.read_csv(tmp_path / "out" / "E-F_runs.csv")
    kill = [r for r in rows if r["fault"] != "none"]
    assert all(r["pre_offered"] == 6 and r["post_offered"] == 3 and r["post_completion"] == 1.0 for r in kill)
    none = [r for r in rows if r["fault"] == "none"]
    assert len(none) == 6 and all(r["kill_s"] is None and r["post_offered"] == 9 for r in none)  # cut at second 200


def test_residency_and_cross_edge(tmp_path):
    v = ca.route_audit(_run(tmp_path, sovereign=True))
    assert v == {"admitted": 3, "cross_edge": 1, "sovereign_admitted": 2, "residency_violations": 1}


def test_segment_shares():
    # one change at second 10 to rate 2.0; transient 5 s; S is 1 per epoch in the transient, 0 elsewhere
    ep = [{"t": float(t), "w_f": 10.0, "staleness": 1.0 if 10 <= t < 15 else 0.0} for t in range(20)]
    sh = ca.segment_shares(ep, changes=[10.0], rate=lambda t: 1.0 if t < 10 else 2.0, transient_s=5.0)
    assert sh["transient"] == pytest.approx(0.1) and sh["stationary"] == pytest.approx(0.0)
    assert sh["n_transient"] == 5 and sh["n_stationary"] == 5  # matched rate: seconds 15-19 only


def test_epoch_class():
    from src.market import exact
    from src.market.routes import Route

    e1 = Route("t", "E1", "E1", "eo", (("E1", "eo"),))
    c1 = Route("u", "E1", "E1", "cb", (("E1", "cb"), ("C", "all")))
    bids = [exact.Bid("x", "x", 3.0, (e1,)), exact.Bid("y", "y", 2.0, (e1,)), exact.Bid("z", "z", 1.0, (c1,))]
    k = ca.epoch_class([("x", "t"), ("y", "t"), ("z", "u")], bids, {("E1", "eo"): 1, ("E1", "cb"): 5,
                                                                    ("C", "all"): 5})
    assert k == ("mixed", "edge")
    k = ca.epoch_class([("x", "t"), ("y", "t")], bids[:2], {("E1", "eo"): 2})
    assert k == ("single", "none")


def test_offered_deadline_wins_over_the_remaining_one(tmp_path):
    d = _run(tmp_path)
    lines = [json.loads(x) for x in (d / "epochs-E1.jsonl").read_text().splitlines()]
    lines[0]["arrivals"][1].update(deadline_ms=100.0, deadline_orig_ms=3000.0)  # c: an EXA clearer's remaining
    (d / "epochs-E1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert {r["req_id"]: r["done"] for r in ca.request_table(d)}["c"]


def test_other_edge_on_both_route_formats():
    assert ca.other_edge("t/E1/E2/cb", "E1") and not ca.other_edge("t/E1/E1/cb", "E1")
    assert ca.other_edge("sl/t/E1/E1+E2+C", "E1") and not ca.other_edge("sl/t/E1/E1+C", "E1")


def test_run_summary_divides_admitted_and_delivered_welfare_by_the_offered_deadline_benchmark(tmp_path):
    d = _run(tmp_path)
    (d / "gates.json").write_text(json.dumps({
        "ok": True, "summary": {}, "report": {}, "w_f_offered_brackets": 3,
        "welfare": {"w_f": 8.0, "w_f_offered": 10.0, "w_dep": 6.0, "w_delivered": 4.0,
                    "exposure": 1.0, "rule": 0.5, "staleness": 0.5}}))
    plan = {k: "x" for k in ca.PLAN_FIELDS}
    row = ca.run_summary(plan, d)
    assert row["w_dep_share"] == pytest.approx(0.75)  # against W*(F), kept for comparison
    assert row["w_dep_offered_share"] == pytest.approx(0.6)
    assert row["w_delivered_offered_share"] == pytest.approx(0.4)
    assert row["w_f_offered_brackets"] == 3


def test_fragment_stats_skips_a_clearing_logged_before_the_first_tick(tmp_path):
    d = _run(tmp_path)
    with (d / "epochs-E1.jsonl").open("a") as f:  # an empty warm-up clearing: no tick time yet
        f.write(json.dumps({"epoch": 9, "domain": "E1", "t_tick": None, "arrivals": []}) + "\n")
    frag, first = ca.fragment_stats(d)
    assert frag["fragments"] == 0


def test_rounds_per_epoch_is_the_logged_consensus_round_count(tmp_path):
    """E-C's ``rounds_per_epoch``: the mean over measured epochs of CBBA's logged ``control.rounds``, not the count of
    distinct decision exchanges (tasks, reserve, alive, commit) on the wire."""
    import json

    from scripts.campaign_analysis import traffic_per_request
    from src.measurement import traffic
    from src.measurement.epoch_log import EpochLog, EpochRecord

    (tmp_path / "gen-E1.json").write_text(json.dumps({"t0": 10.0, "warmup": 0.0, "epoch_t0": 10.0, "epoch_s": 1.0}))
    for dom in ("E1", "E2"):
        for k, n in ((0, 3), (1, 2)):
            EpochLog(tmp_path, dom).write(EpochRecord("R", dom, k, 0.0, control={"arm": "cbba", "rounds": n}))
    log = traffic.TrafficLog(tmp_path, "E1", "cbba", epoch_of=lambda t: int(t), now=lambda: 0.0)
    for k in (0, 1):
        for kind in ("/cbba/round", "/v2/reserve", "/v2/alive", "/v2/commit", "/v2/bids"):
            log._write({"t": 0.0, "epoch": k, "tag": "", "arm": "cbba", "sender": "E1", "receiver": "E2",
                        "kind": kind, "plane": "control", "dir": "req", "bytes": 1, "fields_top": 1, "fields_leaf": 1,
                        "req_id": "", "key": "x"})
    log.close()
    assert traffic_per_request(tmp_path, 10)["rounds_per_epoch"] == 2.5


def test_e_g_reports_myopia_as_a_share_of_w_myo_for_depr_dep_and_exa(tmp_path, monkeypatch):
    """E-G's myopia term is M_K / W_myo (the sum of the per-epoch optima over the same measured windows), and its
    f contrast runs for the posted rule the paper reports (DEPR) as well as DEP and EXA."""
    runs = [{"experiment": "E-G", "arm": a, "dynamic_f": f, "seed": s, "dir": f"{a}-{f}-{s}", "completion": 0.5,
             "realised_welfare": 1.0, "w_dep": 1.0, "exposure_share": 0.1, "rule_share": 0.0, "staleness_share": 0.0}
            for a in ("DEP", "DEPR", "EXA") for f in (0.1, 0.3) for s in (101, 102, 103)]
    for r in runs:
        (tmp_path / "v2" / r["dir"]).mkdir(parents=True)
        (tmp_path / "v2" / r["dir"] / "gates.json").write_text(json.dumps({"ok": True, "failures": []}))
    monkeypatch.setattr(ca, "cached_hindsight", lambda d, cache: {
        "m_k": 2.0 + len(str(d)) % 3, "w_myo": 20.0, "m_k_share_of_w_myo": (2.0 + len(str(d)) % 3) / 20.0,
        "w_hind_minus_w_dep": 3.0, "hindsight_windows": 40, "epochs_failed": 0, "w_p": 99.0})
    monkeypatch.setattr(ca, "fragment_stats", lambda d: ({"frag_rejected_share": 0.2}, {"first_rejected_share": 0.1}))
    out = ca.e_g(runs, tmp_path, tmp_path / "out")
    labels = [c["contrast"] for c in out["contrasts"]]
    for a in ("DEP", "DEPR", "EXA"):
        assert f"M_K share of W_myo, f 0.3 minus 0.1, {a}" in labels
    rows = ca.read_csv(tmp_path / "out" / "E-G_runs.csv")
    assert all(r["m_k_share_of_w_myo"] == pytest.approx(r["m_k"] / 20.0) for r in rows)


def test_e_g_gates_ok_is_read_from_the_runs_gates_json(tmp_path, monkeypatch):
    runs = [{"experiment": "E-G", "arm": a, "dynamic_f": f, "seed": s, "dir": f"{a}-{f}-{s}", "completion": 0.5,
             "realised_welfare": 1.0, "w_dep": 1.0, "exposure_share": 0.1, "rule_share": 0.0, "staleness_share": 0.0}
            for a in ("DEP", "DEPR", "EXA") for f in (0.1, 0.3) for s in (101, 102)]
    for r in runs:
        d = tmp_path / "v2" / r["dir"]
        d.mkdir(parents=True)
        bad = r["dir"] == "DEPR-0.3-102"
        (d / "gates.json").write_text(json.dumps({"ok": not bad, "failures": ["V-1 over-commit"] if bad else []}))
    monkeypatch.setattr(ca, "cached_hindsight", lambda d, cache: {
        "m_k": 2.0, "w_myo": 20.0, "m_k_share_of_w_myo": 0.1, "w_hind_minus_w_dep": 3.0, "hindsight_windows": 40,
        "epochs_failed": 0})
    monkeypatch.setattr(ca, "fragment_stats", lambda d: ({"frag_rejected_share": 0.2}, {"first_rejected_share": 0.1}))
    ca.e_g(runs, tmp_path, tmp_path / "out")
    rows = {(r["arm"], r["dynamic_f"], r["seed"]): r for r in ca.read_csv(tmp_path / "out" / "E-G_runs.csv")}
    assert rows[("DEPR", 0.3, 102)]["gates_ok"] is False
    assert all(r["gates_ok"] is True for k, r in rows.items() if k != ("DEPR", 0.3, 102))


def test_mechanism_measurements_run_on_depr_as_on_dep(tmp_path, monkeypatch):
    """The broker-kill stale time and the exposure epochs are measured on the posted rule the paper reports (DEPR)
    as well as on DEP."""
    seen = []
    monkeypatch.setattr(ca, "first_stale_s", lambda d, **kw: seen.append((Path(d).name, kw["peer"])) or 1.0)
    monkeypatch.setattr(ca, "request_table", lambda d: [])
    monkeypatch.setattr(ca, "t_measure", lambda d: 0.0)
    runs = []
    for arm in ("DEP", "DEPR"):
        d = tmp_path / "v2" / f"{arm}-kill"
        d.mkdir(parents=True)
        (d / "faults.json").write_text(json.dumps({"t_start": 200.0, "t_end": 201.0,
                                                   "events": [{"broker_kill": "b", "origins": ["E2"], "t": 200.5}]}))
        runs.append({"experiment": "E-E", "arm": arm, "fault": "broker_kill", "seed": 101, "dir": d.name, "v1": 0,
                     "v6": 0, "replay_exempt": 0, "completion": 0.5})
    ca.e_e(runs, tmp_path, tmp_path / "out")
    assert sorted(seen) == [("DEP-kill", "E2"), ("DEPR-kill", "E2")]
    eps = [{"t": 10.0, "mix": "m", "binding": "edge", "w_f": 10.0, "exposure": 1.0, "v1_overcommit": False}]
    monkeypatch.setattr(ca, "cached_epochs", lambda d, cache: eps)
    ea = [{"experiment": "E-A", "arm": a, "workload": "W0", "rho": 1.3, "deadline": "tight", "seed": 101, "dir": a}
          for a in ("DEP", "DEPR", "EXA")]
    rows = ca.exposure_epochs(ea, tmp_path, tmp_path / "cache")
    assert {r["arm"] for r in rows} == {"DEP", "DEPR"} and all(r["epochs_exposure_positive"] == 1 for r in rows)


def _summary(exp, arm, seed, *, w, workload="W0", rho=1.3, **kw):
    return {"experiment": exp, "arm": arm, "seed": seed, "workload": workload, "rho": rho, "deadline": "tight",
            "dir": f"{exp}-{arm}-{rho}-{seed}", "realised_welfare": w, "w_delivered_offered_share": w / 1000,
            "completion": 0.9, "latency_ms_mean": 10.0, "decision_ms_mean": 1.0, "priced_out_share": 0.1,
            "w_dep": w, "messages_per_request": 2.0, "offered": 100, **kw}


def test_e_b_measures_the_depr_ablations_against_depr(tmp_path):
    seeds = (101, 102, 103)
    runs = [_summary("E-A", a, s, w=w + s) for a, w in (("DEP", 500.0), ("DEPR", 600.0)) for s in seeds]
    runs += [_summary("E-B", a, s, w=w + 2 * s) for a, w in (("DEPR-SPLIT0", 580.0), ("DEPR-SL", 400.0)) for s in seeds]
    res = ca.e_b(runs, tmp_path, tmp_path / "out")
    got = {c["contrast"]: c for c in res["primary"]}
    assert set(got) == {"realised_welfare, DEPR-SPLIT0 minus DEPR, W0", "realised_welfare, DEPR-SL minus DEPR, W0"}
    assert got["realised_welfare, DEPR-SPLIT0 minus DEPR, W0"]["mean_diff"] == pytest.approx(-20.0 + 102.0)
    assert all("p_wilcoxon_holm" in c for c in res["primary"])


def test_e_p_contrasts_depr_with_each_arm_at_kappa_bind(tmp_path):
    runs = [_summary("E-P", a, s, w=w * rho + s, rho=rho, kappa=8.0) for a, w in
            (("DEPR", 600.0), ("DEP", 550.0), ("B1", 500.0), ("EXA", 650.0)) for rho in (0.8, 1.3) for s in (101, 102, 103)]
    res = ca.e_p(runs, tmp_path, tmp_path / "out")
    labels = {c["contrast"] for c in res["primary"]}
    assert labels == {f"realised_welfare, DEPR minus {b}, rho {r:g}" for b in ("DEP", "B1", "EXA") for r in (0.8, 1.3)}
    cells = ca.read_csv(tmp_path / "out" / "E-P_cells.csv")
    assert {(c["arm"], c["rho"]) for c in cells} == {(a, r) for a in ("DEPR", "DEP", "B1", "EXA") for r in (0.8, 1.3)}


def test_e_r_measures_the_gap_and_its_change_with_the_round_trip(tmp_path):
    runs = [_summary("E-R", a, s, w=(600.0 if a == "DEPR" else 650.0 - (100.0 if x == 80.0 else 0.0)) + s,
                     wan_rtt_ms=x) for a in ("DEPR", "EXA") for x in (2.0, 80.0) for s in (101, 102, 103)]
    res = ca.e_r(runs, tmp_path, tmp_path / "out")
    got = {c["contrast"]: c for c in res["primary"]}
    assert got["realised_welfare, DEPR minus EXA, RTT 2 ms"]["mean_diff"] == pytest.approx(-50.0)
    assert got["realised_welfare, DEPR minus EXA, RTT 80 ms"]["mean_diff"] == pytest.approx(50.0)
    assert got["realised_welfare gap DEPR minus EXA, RTT 80 minus 2 ms"]["mean_diff"] == pytest.approx(100.0)


def test_main_reads_another_stage_plan(tmp_path):
    runs = [{**_summary("E-P", a, s, w=w + s, rho=rho, kappa=8.0), "run_id": f"E-P_{a}_{rho}_{s}", "mix": "uniform",
             "fault": "none", "misreport": "none"}
            for a, w in (("DEPR", 600.0), ("DEP", 550.0), ("B1", 500.0), ("EXA", 650.0)) for rho in (0.8, 1.3)
            for s in (101, 102, 103)]
    ca.write_csv(tmp_path / "analysis" / "runs-binding.csv", runs)
    assert ca.main([str(tmp_path), "--plan", "binding"]) == 0
    assert len(ca.read_csv(tmp_path / "analysis" / "E-P_contrasts.csv")) == 6 + 24
    assert not (tmp_path / "analysis" / "E-A_cells.csv").exists()  # only the experiments the plan holds
