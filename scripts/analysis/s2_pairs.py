"""Section 5 helper 2: paired-by-seed contrasts of DEPR against arms run in another experiment of the same cell (E-C's
CBBA, HBA, RR, B1C against E-A's DEPR at W0 tight, rho 0.8 and 1.3), plus E-A's B1, DEP and EXA.

    python3 -m scripts.analysis.s2_pairs RUNS_CSV [RUNS_CSV ...]

RUNS_CSV: run tables (rebase_analysis's and the campaign's runs.csv), read in order. A run is indexed by its
experiment (E-B pooled with E-A, as in rebase_analysis), arm, (workload, rho, deadline, mix, fault, misreport,
dynamic_f) and seed; the first run of a key counts. The experiment is in the key so that E-E's fault-free replicates
of the same factors never stand in for E-A's runs. Each arm is read from the experiment it is run in (EXPERIMENT_OF).
Checks that the offered count agrees per pair. Prints, per contrast and metric: n, mean a, mean b, mean diff
[95% t], diff as % of b, seeds with a > b.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics as st

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
K = ("workload", "rho", "deadline", "mix", "fault", "misreport", "dynamic_f")
GROUP = {"E-B": "E-A"}
EXPERIMENT_OF = {"CBBA": "E-C", "HBA": "E-C", "RR": "E-C", "B1C": "E-C"}  # every other arm: E-A
SEEDS = range(101, 111)
METRICS = ("realised_welfare", "w_delivered_offered_share", "w_dep_offered_share", "completion",
           "completion_of_admitted", "admitted_fraction", "latency_ms_mean", "latency_ms_p95", "decision_ms_mean",
           "non_origin_edge_fraction")


def _cell(r) -> tuple:
    return (r["workload"], float(r["rho"]), r["deadline"], r["mix"], r["fault"], r["misreport"], float(r["dynamic_f"]))


def index(rows) -> dict[tuple, dict]:
    idx = {}
    for r in rows:
        idx.setdefault((GROUP.get(r["experiment"], r["experiment"]), r["arm"]) + _cell(r) + (int(r["seed"]),), r)
    return idx


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def paired(idx, a, b, cell, metric):
    xs, ys, bad = [], [], 0
    for s in SEEDS:
        ra = idx.get((EXPERIMENT_OF.get(a, "E-A"), a) + cell + (s,))
        rb = idx.get((EXPERIMENT_OF.get(b, "E-A"), b) + cell + (s,))
        if ra and rb:
            bad += f(ra["offered"]) != f(rb["offered"])
            xs.append(f(ra[metric]))
            ys.append(f(rb[metric]))
    n = len(xs)
    if n < 2 or any(math.isnan(v) for v in xs + ys):
        return None
    d = [x - y for x, y in zip(xs, ys)]
    hw = T95[n] * st.stdev(d) / math.sqrt(n)
    return (n, st.mean(xs), st.mean(ys), st.mean(d), st.mean(d) - hw, st.mean(d) + hw, 100 * st.mean(d) / st.mean(ys),
            sum(v > 0 for v in d), bad)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    idx = index(r for p in ap.parse_args(argv).runs for r in csv.DictReader(open(p)))
    for rho in (0.8, 1.3):
        cell = ("W0", rho, "tight", "uniform", "none", "none", 0.0)
        for b in ("CBBA", "HBA", "RR", "B1C", "B1", "DEP", "EXA"):
            for m in METRICS:
                p = paired(idx, "DEPR", b, cell, m)
                if p:
                    n, ma, mb, md, lo, hi, pct, wins, bad = p
                    print(f"W0 rho {rho:g} tight DEPR vs {b:4} {m:26} n{n} a {ma:.4g} b {mb:.4g} diff {md:+.4g} "
                          f"[{lo:+.4g}, {hi:+.4g}] {pct:+.1f}% wins {wins}/{n} offered-mismatch {bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
