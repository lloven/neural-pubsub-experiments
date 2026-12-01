"""Strengthen stage (development seeds): DEP, MKT0 and DEPF per (rho, kappa) cell, and paired arm contrasts.

    python3 -m scripts.analysis.str_analysis ROOT    # ROOT holds stages/strengthen.csv and v2/STR_*
Writes ROOT/analysis/{runs,cells,contrasts}.csv.
"""
import csv
import sys
from pathlib import Path

from scripts import campaign_analysis as ca

M = ("realised_welfare", "completion", "completion_of_admitted", "admitted_fraction", "priced_out_share",
     "non_origin_edge_fraction", "w_dep_offered_share", "w_delivered_offered_share", "latency_ms_p95")


def main(argv=None) -> int:
    root = Path((sys.argv[1:] if argv is None else argv)[0])
    out = root / "analysis"
    runs = []
    for r in csv.DictReader((root / "stages" / "strengthen.csv").open()):
        d = root / "v2" / r["run_id"]
        if (d / "gates.json").exists():
            runs.append({**ca.run_summary(r, d), "kappa": float(r["kappa"])})
    ca.write_csv(out / "runs.csv", runs)
    ca.write_csv(out / "cells.csv", ca.cell_stats(runs, M, ("rho", "kappa", "arm")))
    con = []
    for rho, kappa in sorted({(r["rho"], r["kappa"]) for r in runs}):
        cell = [r for r in runs if r["rho"] == rho and r["kappa"] == kappa]
        for x, y in (("DEPF", "DEP"), ("DEPF", "MKT0"), ("DEP", "MKT0")):
            for m in ("realised_welfare", "w_delivered_offered_share", "completion"):
                a, b = (ca.by_seed(cell, m, arm=z) for z in (x, y))
                if len(set(a) & set(b)) >= 2:
                    con.append({"rho": rho, "kappa": kappa, "metric": m, **ca.paired(a, b, f"{x}-{y}")})
    ca.write_csv(out / "contrasts.csv", con)
    for c in con:
        if c["metric"] == "realised_welfare":
            print(f"rho {c['rho']} k {c['kappa']} {c['contrast']}: n {c['n']} {c['mean_diff']:+.0f} "
                  f"[{c['ci_t_lo']:+.0f}, {c['ci_t_hi']:+.0f}] ({c['pct_of_b']:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
