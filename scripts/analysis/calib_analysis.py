"""Calibration block: CAL runs against the same arm's earlier-window runs, and same-window DEPR contrasts.

    python3 -m scripts.analysis.calib_analysis --plan PLAN_CSV --v2 V2_DIR --runs RUNS_CSV [RUNS_CSV ...]

``--plan``/``--v2``: the CAL stage plan and its run directories; ``--runs``: the run tables holding the earlier
windows' E-A runs of the same arms, cells and seeds (rebase_analysis's and the campaign's runs.csv).
"""
import argparse
import csv
import sys
from pathlib import Path

from scripts import campaign_analysis as ca

M = ("realised_welfare", "completion", "admitted_fraction", "latency_ms_mean")
ARMS = ("DEPR", "DEPF", "B1", "EXA", "DEP")
CELLS = ("W0-rho1.3_tight", "W0-rho0.8_tight")
SEEDS = range(101, 111)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    a = ap.parse_args(argv)
    plan = {r["run_id"]: r for r in csv.DictReader(a.plan.open())}
    cal = {rid: ca.run_summary(r, a.v2 / rid) for rid, r in plan.items()}
    old = {}
    for f in a.runs:
        for r in ca.read_csv(f):
            old.setdefault(r["run_id"], []).append(r)

    def get(arm, cell, src, m):
        out = {}
        for s in SEEDS:
            rid = f"CAL_{arm}_{cell}_seed-{s}"
            if src == "cal":
                out[s] = float(cal[rid][m])
                continue
            rows = old.get(rid.replace("CAL_", "E-A_"), [])
            if len(rows) != 1:
                print("MATCH", rid, len(rows), file=sys.stderr)
                continue
            out[s] = float(rows[0][m])
        return out

    def fmt(r):
        return (f"{r['contrast']:<38} n{r['n']} {r['mean_diff']:+9.1f} [{r['ci_t_lo']:+8.1f},{r['ci_t_hi']:+8.1f}] "
                f"{r['pct_of_b']:+6.2f}%")

    for cell in CELLS:
        print(f"== {cell}: CAL minus earlier window, same arm")
        for m in M:
            for arm in ARMS:
                print(m[:10], fmt(ca.paired(get(arm, cell, "cal", m), get(arm, cell, "old", m), f"{arm} cal-old")))
        print(f"== {cell}: DEPR minus arm, same window (CAL) vs earlier windows")
        for arm in ARMS[1:]:
            for src in ("cal", "old"):
                print(fmt(ca.paired(get("DEPR", cell, src, "realised_welfare"), get(arm, cell, src, "realised_welfare"),
                                    f"DEPR-{arm} {src}")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
