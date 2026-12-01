"""Rebase stage (evaluation seeds): DEPR (the method) against every arm of its cell, its fixed-order ablation DEPF
included, DEPR-* and DEPF-* against their arms, and the E-K kappa rows.

    python3 -m scripts.analysis.rebase_analysis --campaign RUNS_CSV PLAN_CSV --stage PLAN_CSV V2_DIR [--stage ...] --out DIR

``--campaign``: the campaign's run table (campaign_analysis's analysis/runs.csv) and its stage plan (for each row's
kappa). ``--stage``: a stage plan and the directory holding its run directories; each of its rows is summarised
(campaign_analysis.run_summary) and written to OUT/runs.csv. A cell is every design factor but arm and seed, kappa
included; E-B and E-C pool with E-A (E-B's DEP and B1 are E-A's; E-C's arms run on E-A's W0 tight cells at rho 0.8
and 1.3, so they pair with E-A's DEPR by seed) and E-K with E-D (E-K is E-D's rho 1.5 uniform cell at kappa 1 and 2).
Within a cell the first run of a seed counts, in input order. Writes OUT/{runs,cells,contrasts}.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from scripts import campaign_analysis as ca

M = ("realised_welfare", "completion", "completion_of_admitted", "admitted_fraction", "priced_out_share",
     "non_origin_edge_fraction", "w_dep_offered_share", "w_delivered_offered_share", "latency_ms_mean",
     "decision_ms_mean")
GROUP = {"E-B": "E-A", "E-C": "E-A", "E-K": "E-D"}
KEY = ("group", "workload", "rho", "deadline", "mix", "fault", "dynamic_f", "misreport", "kappa")
FACTORS = ("experiment", "arm", "workload", "deadline", "mix", "fault", "misreport")


def load(stage_csv, v2) -> list[dict]:
    """``run_summary`` of each row of a stage plan, with its kappa."""
    out = []
    for r in csv.DictReader(Path(stage_csv).open()):
        s = ca.run_summary(r, next(Path(v2).glob(r["run_id"] + "*")))
        out.append({**s, "kappa": float(r["kappa"])})
    return out


def pool(runs) -> dict[tuple, list[dict]]:
    """Cell -> runs, first run of a (cell, arm, seed) only, cells with a DEPF or DEPR arm or an E-K row only."""
    cells: dict = {}
    seen = set()
    for r in runs:
        r = {**r, **{k: str(r[k]) for k in FACTORS}, "seed": int(r["seed"]), "rho": float(r["rho"]),
             "dynamic_f": float(r["dynamic_f"]), "kappa": float(r["kappa"])}
        r["group"] = GROUP.get(r["experiment"], r["experiment"])
        k = tuple(r[x] for x in KEY)
        if (k, r["arm"], r["seed"]) not in seen:
            seen.add((k, r["arm"], r["seed"]))
            cells.setdefault(k, []).append(r)
    return {k: rs for k, rs in cells.items()
            if any(r["arm"].startswith(("DEPF", "DEPR")) or r["experiment"] == "E-K" for r in rs)}


def analyse(cells) -> tuple[list[dict], list[dict]]:
    """(per-cell arm statistics, paired contrasts with Holm-adjusted Wilcoxon p)."""
    stats, con = [], []
    for key, rs in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        cell = dict(zip(KEY, key))
        stats += [{**cell, **c} for c in ca.cell_stats(rs, M, ("arm",))]
        arms = sorted({r["arm"] for r in rs})
        pairs = [("DEPR", x) for x in arms if x != "DEPR" and not x.startswith("DEPF-")] if "DEPR" in arms else []
        pairs += [(x, y) for x in arms if x.startswith(("DEPR-", "DEPF-")) for y in (x[5:],) if y in arms]
        pairs += [("MKT0", "DEP")] if cell["group"] == "E-D" and {"MKT0", "DEP"} <= set(arms) else []
        for a, b in pairs:
            for m in ("realised_welfare", "w_delivered_offered_share", "completion"):
                x, y = ca.by_seed(rs, m, arm=a), ca.by_seed(rs, m, arm=b)
                if len(set(x) & set(y)) >= 2:
                    con.append({**cell, "metric": m, **ca.paired(x, y, f"{a} vs {b}")})
    return stats, ca.with_holm(con) if con else con


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--campaign", nargs=2, metavar=("RUNS_CSV", "PLAN_CSV"), required=True)
    ap.add_argument("--stage", nargs=2, action="append", default=[], metavar=("PLAN_CSV", "V2_DIR"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    new = [x for plan, v2 in a.stage for x in load(plan, v2)]
    ca.write_csv(a.out / "runs.csv", new)
    kappa = {r["run_id"]: float(r["kappa"]) for r in csv.DictReader(Path(a.campaign[1]).open())}
    runs = [{**r, "kappa": kappa[r["run_id"]]} for r in ca.read_csv(Path(a.campaign[0]))]
    runs += ca.read_csv(a.out / "runs.csv")
    stats, con = analyse(pool(runs))
    ca.write_csv(a.out / "cells.csv", stats)
    ca.write_csv(a.out / "contrasts.csv", con)
    for c in con:
        if c["metric"] == "realised_welfare":
            print(f"{c['group']} {c['workload']} rho {c['rho']} {c['deadline']} {c['mix']} {c['fault']} "
                  f"f {c['dynamic_f']} {c['misreport']} k {c['kappa']:g} {c['contrast']:18} n {c['n']:2} "
                  f"{c['pct_of_b']:+6.1f}% [{c['ci_t_lo']:+.0f}, {c['ci_t_hi']:+.0f}] p_W {c['p_wilcoxon']:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
