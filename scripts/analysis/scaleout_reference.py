"""E-S (scale-out) central reference per cell, for the Delta 2 and 4 s cells as for Delta 1.

A cell is (workload, clouds, edges per cloud, Delta). Its central references (B1, RR, EXA) are the evaluation-seed
runs at the cell's own Delta only: never a run at another Delta. EXA's variant, its clearing interval I inside the
window Delta (I = Delta, or unset, is EXA-epoch), is chosen per cell on the development seeds only (the highest mean
share of W*(F) offered over them; a tie goes to the larger I, the fewer clearings), never by an evaluation-seed mean;
a cell without development EXA runs has no EXA reference. EXA's hosting (split over two VMs or a single VM) at the
chosen variants must match across the Delta grid of a (workload, shape), so the shared-CPU factor enters every Delta
of the shape alike or none.

A run is a dict with ``arm``, ``workload``, ``clouds``, ``edges_per_cloud``, ``delta``, ``exa_interval`` (None =
Delta), ``seed``, ``host`` (the run's venue; a split venue joins its VMs with "+") and the metrics (``share``:
W_delivered / W*(F) offered).
"""

from __future__ import annotations

import math
import re
import statistics as st
from collections import defaultdict

from scripts.experiment_matrix_v2 import DEVELOPMENT_SEEDS, EVALUATION_SEEDS

CENTRAL = ("B1", "RR", "EXA")
METHOD = "DEPR"
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
_ID = re.compile(r"E-S_([A-Z0-9-]+)_(W\d)-rho[\d.]+_tight_K(\d+)M(\d+)_D([\d.]+)(?:_I([\d.]+))?_seed-(\d+)")


def parse_run_id(run_id: str) -> dict:
    arm, w, k, m, d, i, s = _ID.search(run_id).groups()
    return {"arm": arm, "workload": w, "clouds": int(k), "edges_per_cloud": int(m), "delta": float(d),
            "exa_interval": float(i) if i else None, "seed": int(s)}


def cell(r) -> tuple:
    return r["workload"], r["clouds"], r["edges_per_cloud"], float(r["delta"])


def interval(r) -> float:
    """EXA's clearing interval; unset is Delta (EXA-epoch)."""
    return float(r["exa_interval"]) if r.get("exa_interval") is not None else float(r["delta"])


def choose_exa(runs) -> dict[tuple, float]:
    """Cell -> EXA's interval, chosen on the development seeds of the cell's own Delta only."""
    by: dict = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["arm"] == "EXA" and r["seed"] in DEVELOPMENT_SEEDS:
            by[cell(r)][interval(r)].append(r["share"])
    if not by and any(r["arm"] == "EXA" for r in runs):
        raise ValueError("no development-seed EXA runs: EXA's variant is chosen on development seeds only")
    return {c: max(v, key=lambda i: (st.mean(v[i]), i)) for c, v in by.items()}


def references(runs, choice: dict) -> dict[tuple, dict[str, dict[int, dict]]]:
    """Cell -> central arm -> evaluation seed -> run, every run at the cell's own Delta; EXA at the chosen interval."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        if r["arm"] not in CENTRAL or r["seed"] not in EVALUATION_SEEDS:
            continue
        c = cell(r)
        if r["arm"] == "EXA" and (c not in choice or not math.isclose(interval(r), choice[c])):
            continue
        out[c][r["arm"]][r["seed"]] = r
    for r in runs:  # every cell with a method run is listed, with or without references
        if r["arm"] == METHOD:
            out[cell(r)]
    return {c: dict(v) for c, v in out.items()}


def check_hosting(runs, choice: dict) -> list[str]:
    """Problems: a (workload, shape) whose chosen EXA runs are split at one Delta and single-hosted at another."""
    kinds: dict = defaultdict(set)
    for c, arms in references(runs, choice).items():
        for r in arms.get("EXA", {}).values():
            kinds[c[:3]].add((c[3], "split" if "+" in str(r["host"]) else "single"))
    out = []
    for shape, ks in sorted(kinds.items()):
        if len({k for _, k in ks}) > 1:
            out.append(f"EXA hosting differs across the Delta grid of {shape}: "
                       + ", ".join(f"Delta {d:g} {k}" for d, k in sorted(ks)))
    return out


def gaps(runs, choice: dict, metric: str = "share") -> list[dict]:
    """DEPR minus each central reference of its cell on ``metric``, paired by evaluation seed, with the 95% t
    half-width."""
    method = defaultdict(dict)
    for r in runs:
        if r["arm"] == METHOD and r["seed"] in EVALUATION_SEEDS:
            method[cell(r)][r["seed"]] = r
    out = []
    for c, arms in sorted(references(runs, choice).items()):
        for arm, ref in sorted(arms.items()):
            seeds = sorted(set(ref) & set(method[c]))
            if not seeds:
                continue
            d = [method[c][s][metric] - ref[s][metric] for s in seeds]
            hw = T95[len(d)] * st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else None
            out.append({"cell": c, "reference": arm, "interval": choice.get(c) if arm == "EXA" else None,
                        "metric": metric, "n": len(d), "diff": st.mean(d), "hw": hw})
    return out
