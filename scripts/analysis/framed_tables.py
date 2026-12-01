"""Tables in the decentralized framing, from the rebase analysis and the E-S runs.

    python3 -m scripts.analysis.framed_tables --rebase DIR [--es DIR ...] --out DIR

``--rebase``: rebase_analysis's output directory (cells.csv, contrasts.csv). ``--es``: directories holding E-S run
directories (<run_id>/gates.json and manifest.json). Writes OUT/{optimum,gaps,same_setting}.csv and OUT/summary.txt.
optimum: each arm's delivered value as a share of W*(F) offered (the per-epoch optimum on the offered requests, full
information; one optimum per seed, common to every arm of the seed). gaps: DEPR (the method) minus each central
reference (B1, B1C, EXA, RR) on that share, paired by seed, with a 95% t interval: the cost of decentralizing against
a central clearer under one operator. On the testbed E-C's RR and B1C pair with E-A's DEPR in its W0 tight cells.
On E-S the references follow scripts.analysis.scaleout_reference: runs at the cell's own Delta only, EXA's clearing
interval chosen on development seeds, EXA's hosting matched across the Delta grid. same_setting: DEPR against the
arms of the same setting (DEPF, its fixed-order ablation, DEP, MKT0, CBBA, HBA) and each ablation against its arm, on
realised welfare and on the share.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

from scripts.analysis import scaleout_reference as sr
from scripts.experiment_matrix_v2 import EVALUATION_SEEDS

CENTRAL_TESTBED = {"B1", "B1C", "EXA", "RR"}
WF_TOL = 0.033  # W*(F) offered per offered request of an arm against the DEPR run of the same seed and cell
T95 = sr.T95
SHARE = "w_delivered_offered_share"
# FED0 and GOV0 narrow the menu. W*(F) offered is the one optimum of the seed on the default menu, common to every
# arm, so their share is comparable with the others' and includes what the narrower menu costs.
OWN_OPT = re.compile(r"FED0|GOV0")
KEY = ("group", "workload", "rho", "deadline", "mix", "fault", "dynamic_f", "misreport", "kappa")


def note(*arms) -> str:
    return "share against the common W*(F) offered: includes the narrower menu's cost" \
        if any(OWN_OPT.search(a) for a in arms) else ""


def paired(x, y):
    d = [a - b for a, b in zip(x, y)]
    hw = T95[len(d)] * st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else None
    return st.mean(d), hw


def cell_name(r) -> str:
    return " ".join(str(r[k]) for k in KEY)


def testbed_tables(cells, con) -> tuple[list, list, list]:
    """(optimum, gaps, same_setting) rows from rebase_analysis's cells and contrasts."""
    opt, gaps, same = [], [], []
    for r in cells:
        opt.append({"study": "testbed", "cell": cell_name(r), "arm": r["arm"], "n": r["n"], "share": r[SHARE],
                    "share_hw": r[SHARE + "_hw"], "note": note(r["arm"])})
    for c in con:
        a, b = c["contrast"].split(" vs ")
        row = {"study": "testbed", "cell": cell_name(c), "contrast": f"{a} minus {b}", "metric": c["metric"],
               "n": c["n"], "diff": c["mean_diff"], "lo": c["ci_t_lo"], "hi": c["ci_t_hi"], "pct_of_b": c["pct_of_b"],
               "p_wilcoxon_holm": c["p_wilcoxon_holm"], "note": note(a, b) if c["metric"] == SHARE else ""}
        if a == "DEPR" and b in CENTRAL_TESTBED:
            if c["metric"] == SHARE:
                gaps.append(row)
        elif c["metric"] in ("realised_welfare", SHARE):
            same.append(row)
    return opt, gaps, same


def es_records(dirs) -> list[dict]:
    """One record per E-S run that passed its gates: the run id's factors, the run's host (its venue, from the
    manifest), share, w_delivered, w_f_offered and offered."""
    out = []
    for base in dirs:
        for g in sorted(Path(base).glob("E-S_*/gates.json")):
            doc = json.loads(g.read_text())
            if "_split_" in doc["run_id"]:  # the bridge set (substrate check), analysed apart
                continue
            if doc.get("failures"):  # a run that failed its gates is not data
                print(f"skipped, gates failed: {doc['run_id']}")
                continue
            man = json.loads((g.parent / "manifest.json").read_text())
            w = doc["welfare"]
            out.append({**sr.parse_run_id(doc["run_id"]), "host": man["host"],
                        "share": w["w_delivered"] / w["w_f_offered"], "w_delivered": w["w_delivered"],
                        "w_f_offered": w["w_f_offered"], "offered": doc["offered"]})
    return out


def _es_cell(c) -> str:
    return f"E-S {c[0]} K{c[1]}M{c[2]} D{c[3]:g}"


def es_tables(records) -> tuple[list, list, list, list[str]]:
    """(optimum, gaps, same_setting, problems) of the E-S runs, the references per scaleout_reference."""
    choice = sr.choose_exa(records)
    problems = sr.check_hosting(records, choice)
    refs = sr.references(records, choice)
    ev = defaultdict(lambda: defaultdict(dict))  # cell -> non-central arm -> seed -> run
    for r in records:
        if r["arm"] not in sr.CENTRAL and r["seed"] in EVALUATION_SEEDS:
            ev[sr.cell(r)][r["arm"]][r["seed"]] = r
    opt, gaps, same = [], [], []
    for c in sorted(set(ev) | set(refs)):
        arms = {**ev[c], **refs.get(c, {})}
        for arm, runs in sorted(arms.items()):
            v = [x["share"] for x in runs.values()]
            opt.append({"study": "E-S", "cell": _es_cell(c), "arm": arm, "n": len(v), "share": st.mean(v),
                        "share_hw": T95[len(v)] * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else None,
                        "note": f"I {choice[c]:g}" if arm == "EXA" else ""})
        method = ev[c].get(sr.METHOD, {})
        for arm, runs in sorted(arms.items()):  # the common optimum: every arm's W*(F) per offered request agrees
            for s, x in runs.items():
                if s in method:
                    a, b = x["w_f_offered"] / x["offered"], method[s]["w_f_offered"] / method[s]["offered"]
                    if abs(a / b - 1) > WF_TOL:
                        problems.append(f"W*(F) offered per offered request, {arm} vs DEPR, off by "
                                        f"{100 * (a / b - 1):+.1f}%: {_es_cell(c)} seed {s}")
        for arm in sorted(set(ev[c]) - {sr.METHOD}) if method else ():
            seeds = sorted(set(method) & set(ev[c][arm]))
            if len(seeds) < 2:
                continue
            for metric in (SHARE, "w_delivered"):
                k = "share" if metric == SHARE else metric
                x, y = [method[s][k] for s in seeds], [ev[c][arm][s][k] for s in seeds]
                dm, hw = paired(x, y)
                same.append({"study": "E-S", "cell": _es_cell(c), "contrast": f"DEPR minus {arm}", "metric": metric,
                             "n": len(seeds), "diff": dm, "lo": dm - hw, "hi": dm + hw,
                             "pct_of_b": 100 * dm / st.mean(y) if st.mean(y) else None, "p_wilcoxon_holm": ""})
    for metric in (SHARE, "w_delivered"):
        for g in sr.gaps(records, choice, "share" if metric == SHARE else metric):
            hw = g["hw"]
            gaps.append({"study": "E-S", "cell": _es_cell(g["cell"]), "contrast": f"DEPR minus {g['reference']}",
                         "metric": metric, "n": g["n"], "diff": g["diff"],
                         "lo": None if hw is None else g["diff"] - hw, "hi": None if hw is None else g["diff"] + hw,
                         "pct_of_b": None, "p_wilcoxon_holm": "",
                         "note": f"EXA at I {g['interval']:g}" if g["interval"] is not None else ""})
    return opt, gaps, same, problems


def rng(rows, pred, col="diff") -> str:
    v = [float(r[col]) for r in rows if pred(r) and r[col] not in ("", None)]
    return f"{min(v):+.3f} to {max(v):+.3f} ({len(v)} cells)" if v else "none"


def summary(opt, gaps, same) -> list[str]:
    lines = []
    for study in ("testbed", "E-S"):
        s = [r for r in opt if r["study"] == study]
        for arm in ("DEPR", "DEPF", "DEP", "MKT0", "CBBA", "HBA", "B1", "B1C", "EXA", "RR"):
            v = [float(r["share"]) for r in s if r["arm"] == arm]
            if v:
                lines.append(f"{study} share of W*(F) offered, {arm}: {min(v):.2f} to {max(v):.2f}, "
                             f"median {st.median(v):.2f} ({len(v)} cells)")
        for b in sorted(CENTRAL_TESTBED):
            lines.append(f"{study} gap DEPR minus {b} (share points): " + rng(
                gaps, lambda r: r["study"] == study and r["contrast"] == f"DEPR minus {b}" and r["metric"] == SHARE))
        if study == "E-S":
            for dd in sorted({r["cell"].rsplit(" D", 1)[1] for r in gaps if r["study"] == "E-S"}, key=float):
                for b in sr.CENTRAL:
                    lines.append(f"  E-S D{dd} gap DEPR minus {b}: " + rng(
                        gaps, lambda r: r["study"] == "E-S" and r["cell"].endswith(" D" + dd)
                        and r["contrast"] == f"DEPR minus {b}" and r["metric"] == SHARE))
        for b in ("DEPF", "DEP", "MKT0", "CBBA", "HBA"):
            lines.append(f"{study} DEPR minus {b}, % of {b}'s welfare: " + rng(
                same, lambda r: r["study"] == study and r["contrast"] == f"DEPR minus {b}"
                and r["metric"] in ("realised_welfare", "w_delivered"), col="pct_of_b"))
    return lines


def write(out: Path, name: str, rows) -> None:
    if not rows:
        return
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rebase", type=Path, required=True)
    ap.add_argument("--es", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    opt, gaps, same = testbed_tables(list(csv.DictReader(open(a.rebase / "cells.csv"))),
                                     list(csv.DictReader(open(a.rebase / "contrasts.csv"))))
    if a.es:
        o, g, s, problems = es_tables(es_records(a.es))
        opt, gaps, same = opt + o, gaps + g, same + s
        for p in problems:
            print(p)
    for name, rows in (("optimum", opt), ("gaps", gaps), ("same_setting", same)):
        write(a.out, name, rows)
    lines = summary(opt, gaps, same)
    (a.out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
