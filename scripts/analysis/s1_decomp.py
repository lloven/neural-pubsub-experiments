"""Section 5 helper 1: per testbed cell, the welfare chain of an arm as shares of W*(F) offered, mean over seeds with
95% t half-width.

    python3 -m scripts.analysis.s1_decomp RUNS_CSV [RUNS_CSV ...] [--arms DEPR,DEP,EXA,DEPF] [--regate DIR]

RUNS_CSV: run tables with a kappa column (rebase_analysis's runs.csv; the campaign's through rebase_analysis), read
in order, the first run of a (cell, arm, seed) counting. Columns used per run: w_f_offered, w_f (W*(F_t) summed over
the run's epoch snapshots), exposure, rule, staleness, w_dep, w_delivered. A cell is every design factor but arm and
seed, kappa included (E-B pools with E-A and E-K with E-D, as in rebase_analysis). Chain (shares of w_f_offered):
carry = (w_f_offered - w_f), exposure, rule, staleness, completion loss = (w_dep - w_delivered), delivered =
w_delivered. Identity check per run: w_f - exposure - rule - staleness == w_dep (printed max abs error). REGATE: a
re-gate output directory with <run_id>/gates.json, whose welfare fields replace the run table's.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as st
from collections import defaultdict

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
GROUP = {"E-B": "E-A", "E-K": "E-D"}
FIELDS = ("w_f_offered", "w_f", "exposure", "rule", "staleness", "w_dep", "w_delivered")


def cell_key(r) -> tuple:
    return (GROUP.get(r["experiment"], r["experiment"]), r["workload"], float(r["rho"]), r["deadline"], r["mix"],
            r["fault"], float(r["dynamic_f"]), r["misreport"], float(r["kappa"]))


def chains(rows, regate: str = "", log=None) -> dict[tuple, dict[str, dict[int, dict]]]:
    """Cell -> arm -> seed -> the chain's shares of W*(F) offered."""
    cells = defaultdict(lambda: defaultdict(dict))
    err, swapped, moved = 0.0, 0, 0.0
    for r in rows:
        if r["w_f_offered"] in ("", None) or r["w_f"] in ("", None) or r["exposure"] in ("", None):
            continue
        f = {k: float(r[k]) for k in FIELDS}
        g = os.path.join(regate, r["run_id"], "gates.json") if regate else ""
        if g and os.path.exists(g):
            w = json.load(open(g))["welfare"]
            moved = max(moved, max(abs(w[k] - f[k]) / max(abs(f[k]), 1.0)
                                   for k in ("w_f_offered", "w_f", "exposure", "w_dep", "w_delivered")))
            f = {k: float(w[k]) for k in f}
            swapped += 1
        err = max(err, abs(f["w_f"] - f["exposure"] - f["rule"] - f["staleness"] - f["w_dep"]))
        o, seed = f["w_f_offered"], int(r["seed"])
        arm = cells[cell_key(r)][r["arm"]]
        if seed in arm:
            continue  # the first run of a seed counts, as rebase_analysis
        arm[seed] = {"carry": (o - f["w_f"]) / o, "exposure": f["exposure"] / o, "rule": f["rule"] / o,
                     "staleness": f["staleness"] / o, "rule_plus_stale": (f["rule"] + f["staleness"]) / o,
                     "admitted": f["w_dep"] / o, "compl_loss": (f["w_dep"] - f["w_delivered"]) / o,
                     "delivered": f["w_delivered"] / o}
    if log:
        log(f"max |identity error| over runs: {err:.3g}")
        if regate:
            log(f"re-gated runs used: {swapped}; largest relative change in the other fields: {moved:.2g}")
    return cells


def mh(v):
    n = len(v)
    return st.mean(v), (T95[n] * st.stdev(v) / math.sqrt(n) if n > 1 else float("nan")), n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--arms", default="DEPR,DEP,EXA,DEPF")
    ap.add_argument("--regate", default="")
    a = ap.parse_args(argv)
    rows = [r for p in a.runs for r in csv.DictReader(open(p))]
    cells = chains(rows, a.regate, log=print)
    for key in sorted(cells, key=lambda k: tuple(map(str, k))):
        for arm in a.arms.split(","):
            if arm not in cells[key]:
                continue
            s = cells[key][arm]
            out = []
            for m in ("delivered", "admitted", "carry", "exposure", "rule", "staleness", "rule_plus_stale", "compl_loss"):
                mean, hw, _ = mh([x[m] for x in s.values()])
                out.append(f"{m} {mean:.3f}±{hw:.3f}")
            print(" ".join(map(str, key)), arm, f"n{len(s)}", " | ".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
