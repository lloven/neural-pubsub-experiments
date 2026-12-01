"""The Section 5 analysis scripts under scripts/analysis: their cell keys, pairings and reference rows, on hand-built
run tables (no result tree is read)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.analysis import displacement, framed_tables as ft, rebase_analysis as ra, s1_decomp, s2_pairs

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("framed_tables", "s1_decomp", "s2_pairs", "s3_traffic", "s4_declat", "s5_value", "s6_misreport",
           "rebase_analysis", "displacement", "str_analysis", "calib_analysis", "scaleout_reference")


def run(experiment, arm, seed, *, rho=1.3, kappa=4.0, w=100.0, share=0.5, fault="none", **kw):
    return {"run_id": f"{experiment}_{arm}_{rho}_{fault}_k{kappa:g}_{seed}", "experiment": experiment, "arm": arm,
            "workload": "W0", "rho": rho, "deadline": "tight", "mix": "uniform", "fault": fault, "dynamic_f": 0.0,
            "misreport": "none", "kappa": kappa, "seed": seed, "offered": 100.0, "realised_welfare": w,
            "w_delivered_offered_share": share, "completion": 0.9, "w_f_offered": 200.0, "w_f": 180.0,
            "exposure": 10.0, "rule": 5.0, "staleness": 5.0, "w_dep": 160.0, "w_delivered": 100.0, **kw}


def test_every_section_5_script_is_tracked_and_reads_no_fixed_path():
    tracked = subprocess.run(["git", "ls-files", "scripts/analysis"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split()
    assert {f"scripts/analysis/{s}.py" for s in SCRIPTS} <= set(tracked)
    for s in SCRIPTS:
        text = (ROOT / "scripts" / "analysis" / f"{s}.py").read_text()
        assert "results/testbed-v2" not in text and "/Users/" not in text, s


def test_s1_cell_key_separates_kappa():
    rows = [run("E-K", "DEPR", s, kappa=k) for k in (1.0, 2.0, 4.0) for s in (101, 102)]
    cells = s1_decomp.chains(rows)
    assert len(cells) == 3 and {k[-1] for k in cells} == {1.0, 2.0, 4.0}
    assert all(set(arms["DEPR"]) == {101, 102} for arms in cells.values())


def test_s2_key_keeps_e_e_no_fault_replicates_out_of_e_a():
    rows = [run("E-E", "DEP", 101, rho=0.8, w=1.0), run("E-A", "DEP", 101, rho=0.8, w=50.0),
            run("E-A", "DEP", 102, rho=0.8, w=60.0), run("E-E", "DEP", 102, rho=0.8, w=2.0),
            run("E-A", "DEPR", 101, rho=0.8, w=70.0), run("E-A", "DEPR", 102, rho=0.8, w=90.0),
            run("E-C", "RR", 101, rho=0.8, w=40.0), run("E-C", "RR", 102, rho=0.8, w=40.0)]
    idx = s2_pairs.index(rows)
    cell = ("W0", 0.8, "tight", "uniform", "none", "none", 0.0)
    n, ma, mb, *_ = s2_pairs.paired(idx, "DEPR", "DEP", cell, "realised_welfare")
    assert (n, ma, mb) == (2, 80.0, 55.0)  # E-A's DEP, never E-E's
    assert s2_pairs.paired(idx, "DEPR", "RR", cell, "realised_welfare")[2] == 40.0  # E-C's arm against E-A's DEPR


def _rebase_corpus():
    rs = [run("E-A", "DEPR", s, rho=rho, share=0.60 + 0.01 * s % 3) for rho in (0.8, 1.3) for s in (101, 102, 103)]
    rs += [run("E-A", "B1", s, rho=rho, share=0.62) for rho in (0.8, 1.3) for s in (101, 102, 103)]
    rs += [run("E-C", a, s, rho=rho, share=0.55 + 0.002 * s % 5) for a in ("RR", "B1C", "CBBA")
           for rho in (0.8, 1.3) for s in (101, 102, 103)]
    rs += [run("E-E", "B1", s, rho=0.8, share=0.1) for s in (101, 102, 103)]  # replicates of another experiment
    return rs


def test_rebase_pairs_the_e_c_cells_with_depr():
    stats, con = ra.analyse(ra.pool(_rebase_corpus()))
    got = {(c["group"], c["rho"], c["contrast"], c["metric"]) for c in con}
    for rho in (0.8, 1.3):
        for b in ("RR", "B1C", "CBBA", "B1"):
            assert ("E-A", rho, f"DEPR vs {b}", "w_delivered_offered_share") in got
    assert all(c["group"] != "E-C" for c in con)
    b1 = [c for c in con if c["contrast"] == "DEPR vs B1" and c["rho"] == 0.8 and c["metric"] == "realised_welfare"]
    assert len(b1) == 1 and b1[0]["mean_b"] == 100.0  # E-A's B1, not E-E's


def test_framed_table_emits_the_e_c_rr_and_b1c_gaps():
    stats, con = ra.analyse(ra.pool(_rebase_corpus()))
    opt, gaps, same = ft.testbed_tables(stats, ca_rows(con))
    labels = {(g["contrast"], g["metric"]) for g in gaps}
    assert {("DEPR minus RR", ft.SHARE), ("DEPR minus B1C", ft.SHARE), ("DEPR minus B1", ft.SHARE)} <= labels
    assert not any(g["contrast"] == "DEPR minus CBBA" for g in gaps)
    assert any(s["contrast"] == "DEPR minus CBBA" for s in same)
    assert "RR" in {o["arm"] for o in opt} and "B1C" in {o["arm"] for o in opt}


def ca_rows(con):
    """Contrast rows as rebase_analysis writes and framed_tables reads them (CSV strings)."""
    return [{k: "" if v is None else str(v) for k, v in c.items()} for c in con]


def test_fed0_gov0_share_note_names_the_common_optimum():
    assert "common" in ft.note("DEPR-FED0") and ft.note("DEPR", "DEP") == ""
    assert "own" not in ft.note("GOV0")


def _es_run(base: Path, run_id: str, host: str, w_delivered: float, w_f: float = 200.0, ok: bool = True):
    d = base / run_id
    d.mkdir(parents=True)
    (d / "gates.json").write_text(json.dumps({
        "run_id": run_id, "failures": [] if ok else ["V-1"], "offered": 100,
        "welfare": {"w_delivered": w_delivered, "w_f_offered": w_f}}))
    (d / "manifest.json").write_text(json.dumps({"run_id": run_id, "host": host}))


def test_es_reference_comes_from_scaleout_reference_with_the_runs_host(tmp_path):
    for d in (1, 4):
        for s in (1, 2, 101, 102):
            _es_run(tmp_path, f"E-S_DEPR_W0-rho1.3_tight_K2M7_D{d}_seed-{s}", "vm2+vm3", 120.0 + s % 3)
            _es_run(tmp_path, f"E-S_EXA_W0-rho1.3_tight_K2M7_D{d}_I0.5_seed-{s}", "vm2+vm3", 190.0 if d == 1 else 150.0)
            _es_run(tmp_path, f"E-S_EXA_W0-rho1.3_tight_K2M7_D{d}_seed-{s}", "vm2+vm3", 140.0)
    _es_run(tmp_path, "E-S_DEPR_W0-rho1.3_tight_K2M7_D4_seed-103", "vm2+vm3", 1.0, ok=False)  # failed its gates
    recs = ft.es_records([tmp_path])
    assert {r["host"] for r in recs} == {"vm2+vm3"} and not any(r["seed"] == 103 for r in recs)
    opt, gaps, same, problems = ft.es_tables(recs)
    exa = {g["cell"]: g for g in gaps if g["contrast"] == "DEPR minus EXA" and g["metric"] == ft.SHARE}
    d4 = next(v for k, v in exa.items() if k.endswith("D4"))
    assert d4["diff"] == pytest.approx((122.0 + 120.0) / 2 / 200.0 - 150.0 / 200.0)  # own Delta, never D1's 190
    assert not problems


def test_displacement_compares_depr_with_dep_and_saves_its_output(tmp_path):
    def edge_line(k, *, rej, imp_vm=None):
        dec = [{"reject_reason": "capacity", "stage_vms": {}}] * rej
        if imp_vm:
            dec.append({"reject_reason": None, "stage_vms": {"s": imp_vm}})
        return {"epoch": k, "decisions": dec, "ledger": [], "capacity_s": {"vm1": 10.0, "vm2": 10.0},
                "outstanding_s": {"vm1": 5.0, "vm2": 5.0}, "used": {}, "export": {}}

    for arm in ("DEP", "DEPR"):
        for s in (101, 102):
            d = tmp_path / arm / f"E-A_{arm}_W0-rho1.3_tight_seed-{s}"
            d.mkdir(parents=True)
            (d / "epochs-E1.jsonl").write_text("".join(json.dumps(edge_line(k, rej=k % 2, imp_vm="vm2")) + "\n"
                                                       for k in range(4)))
            (d / "epochs-E2.jsonl").write_text("".join(json.dumps(edge_line(k, rej=0)) + "\n" for k in range(4)))
    out = tmp_path / "out"
    displacement.main(["--arm", "DEP", str(tmp_path / "DEP"), "--arm", "DEPR", str(tmp_path / "DEPR"),
                       "--seeds", "101", "102", "--out", str(out)])
    rows = {r["arm"]: r for r in __import__("csv").DictReader((out / "displacement.csv").open())}
    assert set(rows) == {"DEP", "DEPR"} and float(rows["DEPR"]["edge_epochs"]) == 16
    assert "DEPR" in (out / "displacement.txt").read_text()
