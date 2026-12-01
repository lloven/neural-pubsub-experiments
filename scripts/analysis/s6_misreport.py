"""Section 5 helper 6: E-M misreport gain per arm, with exactly the method behind campaign_analysis's E-M_gain.csv.

    python3 -m scripts.analysis.s6_misreport ARM=V2_DIR [ARM=V2_DIR ...] [--check DEP=E-M_gain.csv]

Method (scripts/campaign_analysis.py e_m): rows = analyze_v2.request_outcomes of every E-M run of the arm plus its
truthful E-A W0 rho 1.3 tight run, seeds <= 105; gain = analyze_v2.misreport_gain (per seed, misreporters' mean
utility under the lie minus under truth, over agents in both runs; paired_contrast over shared seeds). ``--check``
recomputes that arm first and compares it with its rows in the given E-M_gain.csv (they must agree to 1e-9).
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import analyze_v2 as av


def dirs(arm, v2):
    pat = re.compile(rf"^(E-M_{arm}_W0-rho1\.3_tight_lie-(value|urgency)|E-A_{arm}_W0-rho1\.3_tight)_seed-(\d+)$")
    return [d for d in sorted(Path(v2).iterdir()) if (m := pat.match(d.name)) and int(m.group(3)) <= 105]


def gain(arm, v2):
    ds = dirs(arm, v2)
    rows = [x for d in ds for x in av.request_outcomes(d)]
    g = av.misreport_gain(rows)
    base_u = defaultdict(list)
    for x in rows:
        if x["misreporter"] and x["misreport"] == "none":
            base_u[x["arm"]].append(x["utility"])
    return ds, g, {a: float(np.mean(v)) for a, v in base_u.items()}


def show(arm, ds, g, tu):
    print(f"{arm}: {len(ds)} run dirs: " + ", ".join(sorted({re.sub(r'_seed-\d+$', '', d.name) for d in ds})))
    for (a, mode), r in sorted(g.items()):
        print(f"  {a:5} {mode:16} n {r['n']} agents {r['n_agents']:5} gain {r['mean_diff']:+.4f} "
              f"[{r['ci_t'][0]:+.4f}, {r['ci_t'][1]:+.4f}] HL {r['hl']:+.4f} [{r['ci_hl'][0]:+.4f}, {r['ci_hl'][1]:+.4f}] "
              f"p_t {r['p_t']:.3g} p_W {r['p_wilcoxon']:.3g} truthful_u {tu.get(a, float('nan')):.4f} seeds {r['seeds']}")


def check(arm, g, tu, gain_csv) -> float:
    orig = {r["mode"]: r for r in csv.DictReader(open(gain_csv)) if r["arm"] == arm}
    worst = 0.0
    for (a, mode), r in g.items():
        o = orig[mode]
        for k, v in (("mean_diff", r["mean_diff"]), ("ci_t_lo", r["ci_t"][0]), ("ci_t_hi", r["ci_t"][1]), ("hl", r["hl"]),
                     ("ci_hl_lo", r["ci_hl"][0]), ("ci_hl_hi", r["ci_hl"][1]), ("p_wilcoxon", r["p_wilcoxon"])):
            worst = max(worst, abs(v - float(o[k])))
        assert int(o["n"]) == r["n"] and int(o["n_agents"]) == r["n_agents"], (mode, o["n"], r["n"])
        assert abs(tu[a] - float(o["truthful_mean_utility"])) < 1e-9
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("arms", nargs="+", help="ARM=V2_DIR")
    ap.add_argument("--check", help="ARM=E-M_gain.csv: reproduce that arm's rows first")
    a = ap.parse_args(argv)
    src = dict(x.split("=", 1) for x in a.arms)
    if a.check:
        arm, path = a.check.split("=", 1)
        ds, g, tu = gain(arm, src[arm])
        show(f"{arm} (reproduction)", ds, g, tu)
        worst = check(arm, g, tu, path)
        print(f"  reproduction vs {Path(path).name}: n, n_agents, truthful utility equal; max |diff| {worst:.3g}")
        assert worst < 1e-9
    for arm, v2 in src.items():
        if not a.check or arm != a.check.split("=", 1)[0]:
            show(arm, *gain(arm, v2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
