"""Two checks on a posted rule's routing loss, DEP against DEPR (the posted rule the paper reports), E-A W0 rho 1.3
tight, on the evaluation seeds.

    python3 -m scripts.analysis.displacement --arm DEP V2_DIR --arm DEPR V2_DIR [--seeds 101 ...] --out DIR

``--arm``: an arm and the directory holding its E-A_<arm>_W0-rho1.3_tight_seed-<s>* run directories.
Displacement: per epoch at each edge, the requests of the other origin admitted onto its VM (imports) and its own
requests rejected for capacity; their per-epoch correlation, and the rejections in epochs with and without imports.
Packing: per epoch at each edge VM, the share of C_v committed by the epoch's end (outstanding at the tick plus the
epoch's commits) in epochs where the edge rejected an own request for capacity, and how often the export counts of its
blocks were used up then. Writes OUT/displacement.csv (one row per arm) and OUT/displacement.txt.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from scripts.experiment_matrix_v2 import EVALUATION_SEEDS

EDGE_VM = {"E1": "vm1", "E2": "vm2"}  # deploy/topology.yaml: each edge domain's VM
CELL = "E-A_{arm}_W0-rho1.3_tight_seed-{s}"


def corr(x, y):
    mx, my, sx, sy = st.mean(x), st.mean(y), st.pstdev(x), st.pstdev(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) * sx * sy) if sx and sy else float("nan")


def _mean(v):
    return st.mean(v) if v else float("nan")


def measures(run_dirs) -> dict:
    out = defaultdict(list)
    for d in run_dirs:
        recs = {e: {json.loads(x)["epoch"]: json.loads(x) for x in open(d / f"epochs-{e}.jsonl")} for e in EDGE_VM}
        imports = defaultdict(int)  # (host edge, epoch) -> admissions of the other origin with a stage on its VM
        for e, rs in recs.items():
            for k, r in rs.items():
                for x in r.get("decisions", []):
                    if x["reject_reason"] is None:
                        for h, vm in EDGE_VM.items():
                            if h != e and vm in x["stage_vms"].values():
                                imports[(h, k)] += 1
        for h, vm in EDGE_VM.items():
            for k, r in recs[h].items():
                dec = r.get("decisions", [])
                rej = sum(x["reject_reason"] == "capacity" for x in dec)
                committed = sum(t for ev in r.get("ledger", []) if ev["op"] == "commit"
                                for v, t in ev["stages"].values() if v == vm)
                cap = (r.get("capacity_s") or {}).get(vm)
                use = (r["outstanding_s"][vm] + committed) / cap if cap else None
                spent = all(r["used"].get(b, 0) >= n for b, n in r["export"].items() if b.startswith(h)) \
                    if r.get("export") else None
                out["imp"].append(imports[(h, k)])
                out["rej"].append(rej)
                out["own"].append(len(dec))
                if use is not None:
                    out["use_all"].append(use)
                    if rej:
                        out["use_rej"].append(use)
                        out["spent_rej"].append(bool(spent))
    imp, rej, own = out["imp"], out["rej"], out["own"]
    u = sorted(out["use_rej"])
    return {"edge_epochs": len(imp), "imports_per_edge_epoch": _mean(imp), "capacity_rejections_per_edge_epoch": _mean(rej),
            "corr_imports_rejections": corr(imp, rej),
            "rejections_with_imports": _mean([r for i, r in zip(imp, rej) if i > 0]),
            "epochs_with_imports": sum(i > 0 for i in imp),
            "rejections_without_imports": _mean([r for i, r in zip(imp, rej) if i == 0]),
            "own_arrivals_with_imports": _mean([o for i, o in zip(imp, own) if i]),
            "own_arrivals_without_imports": _mean([o for i, o in zip(imp, own) if not i]),
            "packing_epochs": len(u), "packing_median": st.median(u) if u else float("nan"),
            "packing_q1": u[len(u) // 4] if u else float("nan"), "packing_q3": u[3 * len(u) // 4] if u else float("nan"),
            "packing_median_all": st.median(out["use_all"]) if out["use_all"] else float("nan"),
            "exports_used_up_share": _mean([float(x) for x in out["spent_rej"]])}


def text(arm: str, m: dict) -> list[str]:
    return [f"{arm}: {m['edge_epochs']} edge-epochs; imports per edge-epoch {m['imports_per_edge_epoch']:.2f}; own "
            f"capacity rejections per edge-epoch {m['capacity_rejections_per_edge_epoch']:.2f}",
            f"  displacement: corr(imports, own capacity rejections) {m['corr_imports_rejections']:+.2f}; rejections "
            f"in epochs with imports {m['rejections_with_imports']:.2f} ({m['epochs_with_imports']} epochs), without "
            f"{m['rejections_without_imports']:.2f}; own arrivals then {m['own_arrivals_with_imports']:.2f} and "
            f"{m['own_arrivals_without_imports']:.2f}",
            f"  packing: share of C_v committed in epochs with an own capacity rejection: median "
            f"{m['packing_median']:.2f}, quartiles {m['packing_q1']:.2f}-{m['packing_q3']:.2f} ({m['packing_epochs']} "
            f"epochs; all epochs {m['packing_median_all']:.2f}); every export count used up then in "
            f"{100 * m['exports_used_up_share']:.0f}%"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", nargs=2, action="append", required=True, metavar=("ARM", "V2_DIR"))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(EVALUATION_SEEDS))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows, lines = [], []
    for arm, v2 in a.arm:
        dirs = [next(Path(v2).glob(CELL.format(arm=arm, s=s) + "*")) for s in a.seeds]
        m = measures(dirs)
        rows.append({"arm": arm, "seeds": len(dirs), **m})
        lines += text(arm, m)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "displacement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "displacement.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
