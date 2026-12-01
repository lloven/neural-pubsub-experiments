"""Section 5 helper 5: does admission favour the requests worth most? Per run, the mean TRUE value of admitted minus rejected
requests (all rejects and per reject reason), the reject-reason shares, and the same contrast within template.

Per run (request_table's window): requests from gen-*.jsonl with kind "request" and t_offered >= max(t0 + warmup) of the
gen-*.json; value = true_value; admitted = route_id set; reason = reject_reason. Template = the arrival's "template" in the
epoch logs (first occurrence). Within-template measures, per run and template over the offered requests: rank = mid-rank
percentile of the value in (0, 1) (0.5 = template median; admission blind to value gives admitted - rejected = 0), and
ratio = value / the template's mean offered value. A run's per-reason contrast needs >= 5 requests with that reason.
Cell statistic: mean over seeds of the per-seed difference, 95% t interval over seeds (the seed is the unit), n seeds.
Evaluation seeds 101-110 only; first directory per (cell, arm, seed), in the order of the V2_DIR arguments.

    python3 -m scripts.analysis.s5_value V2_DIR [V2_DIR ...]   (directories holding the run directories)
"""
import argparse
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from src.market.allocators import REJECT_REASONS as REASONS

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
NAME = re.compile(r"^(E-[ADKP])_(DEPR|DEP|B1|EXA)_(W\d)-rho([\d.]+)_(tight|relaxed)(?:_k([\d.]+))?_seed-(\d+)$")


def run_stats(d):
    gens = [json.loads(p.read_text()) for p in sorted(d.glob("gen-*.json"))]
    t_m, kappa = max(g["t0"] + g["warmup"] for g in gens), gens[0]["kappa"]
    tpl = {}
    for p in sorted(d.glob("epochs-*.jsonl")):
        for line in p.open():
            if '"arrivals": [{' in line:
                for a in json.loads(line)["arrivals"]:
                    tpl.setdefault(a["req_id"], a.get("template"))
    rows = []
    for p in sorted(d.glob("gen-*.jsonl")):
        for line in p.open():
            g = json.loads(line)
            if g.get("kind") == "request" and g["t_offered"] >= t_m:
                rows.append({"v": g["true_value"], "adm": g.get("route_id") is not None, "why": g.get("reject_reason"),
                             "tpl": tpl.get(g["req_id"])})
    by = defaultdict(list)
    for r in rows:
        by[r["tpl"]].append(r)
    for rs in by.values():
        vs = sorted(r["v"] for r in rs)
        n, mv = len(vs), st.mean(vs)
        first = {}
        for i, v in enumerate(vs):
            first.setdefault(v, i)
        last = {v: i for i, v in enumerate(vs)}
        for r in rs:
            r["rank"] = (first[r["v"]] + last[r["v"]] + 1) / (2 * n)
            r["ratio"] = r["v"] / mv
    adm = [r for r in rows if r["adm"]]
    out = {"kappa": kappa, "n": len(rows), "no_tpl": sum(r["tpl"] is None for r in rows),
           "adm_share": len(adm) / len(rows)}
    for why in REASONS:
        out[f"share_{why}"] = sum(r["why"] == why for r in rows) / len(rows)
    for m in ("v", "rank", "ratio"):
        a = st.mean(r[m] for r in adm)
        out[f"{m}_adm"] = a
        rej = [r[m] for r in rows if not r["adm"]]
        out[f"{m}_all"] = a - st.mean(rej) if rej else None
        for why in REASONS:
            x = [r[m] for r in rows if r["why"] == why]
            out[f"{m}_{why}"] = a - st.mean(x) if len(x) >= 5 else None
    return out


def mh(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return "      n/a          "
    h = T95[n] * st.stdev(xs) / math.sqrt(n) if n > 1 else float("nan")
    return f"{st.mean(xs):+7.3f}±{h:5.3f}(n{n:2})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("v2", nargs="+", type=Path)
    runs = {}
    for src in ap.parse_args(argv).v2:
        for d in sorted(src.iterdir()):
            m = NAME.match(d.name)
            if not m or not 101 <= int(m.group(7)) <= 110:
                continue
            exp, arm, w, rho, dl, k, seed = m.groups()
            cell = ({"E-K": "E-D"}.get(exp, exp), w, float(rho), dl, k)
            runs.setdefault((cell, arm, int(seed)), d)
    cells = defaultdict(dict)
    for (cell, arm, seed), d in sorted(runs.items(), key=lambda kv: str(kv[0])):
        if arm != "DEPR" and cell[0] not in ("E-A", "E-P"):
            continue  # context arms: E-A and E-P cells only
        s = run_stats(d)
        cells[(cell, arm)][seed] = s
        print(f"# {d.name}: n {s['n']} no-template {s['no_tpl']}", file=sys.stderr)
    print(__doc__.split("\n\n")[0])
    print("Columns: per cell and arm, mean over seeds ± 95% t half-width (n seeds). adm = admitted share of offered; "
          "po = priced-out share; cap = capacity-reject share; dl = deadline-reject share; oth = every other reason's "
          "share. Then, for the measure in the row, admitted-minus-rejected over all rejects and per reason.")
    order = {"DEPR": 0, "DEP": 1, "B1": 2, "EXA": 3}
    main_reasons = ("priced_out", "capacity", "deadline", "residency")
    for (cell, arm) in sorted(cells, key=lambda c: (c[0][0], c[0][1], c[0][2], c[0][3], c[0][4] or "", order[c[1]])):
        ss = list(cells[(cell, arm)].values())
        kap = sorted({s["kappa"] for s in ss})
        g, w, rho, dl, _ = cell
        print(f"\n{g} {w} rho {rho:g} {dl} kappa {','.join(f'{k:g}' for k in kap)} {arm}  runs {len(ss)}  "
              f"offered/run {st.mean(s['n'] for s in ss):.0f}")
        print(f"  adm {mh([s['adm_share'] for s in ss])}  po {mh([s['share_priced_out'] for s in ss])}  "
              f"cap {mh([s['share_capacity'] for s in ss])}  dl {mh([s['share_deadline'] for s in ss])}  "
              f"oth {mh([sum(s[f'share_{x}'] for x in REASONS if x not in main_reasons[:3]) for s in ss])}")
        for m, lab in (("v", "value"), ("rank", "tpl-rank"), ("ratio", "tpl-ratio")):
            print(f"  {lab:9} adm-mean {mh([s[m + '_adm'] for s in ss])}  -all {mh([s[m + '_all'] for s in ss])}  "
                  + "  ".join(f"-{w2} {mh([s[f'{m}_{w2}'] for s in ss])}" for w2 in main_reasons))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
