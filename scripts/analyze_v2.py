"""Seed-as-unit analysis for the v2 campaign (C-S1; 08b section 5, 08 section 4.1).

The run (arm, cell, seed) is the unit, never the request: every run is first
reduced to one summary (its mean, or a quantile, of a metric), and arms are
compared only on the seeds they share, as paired differences d_s. Each
contrast reports n (the number of shared seeds), the mean difference with a t
interval and a bootstrap interval over seeds, the Hodges-Lehmann estimate
(median of Walsh averages) with a bootstrap interval, the standardised effect
d_z = mean(d) / sd(d) with a bootstrap interval, and the paired t and exact
Wilcoxon signed-rank p values. ``holm`` adjusts the primary contrasts of one
experiment. Replaces the pooled ``scripts/analyze_results.py`` (retired).

Input: one CSV with a row per request (or per run) and columns ``arm``,
``cell``, ``seed`` and the metric::

    python -m scripts.analyze_v2 runs.csv --metric latency_ms --contrast DEP:B1
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np
from scipy import stats

Key = tuple[str, str, int]


def seed_summaries(rows: Iterable[Mapping], metric: str, stat: str = "mean") -> dict[Key, float]:
    """One value per (arm, cell, seed): the run's mean, median or p95 of ``metric``."""
    runs: dict[Key, list[float]] = defaultdict(list)
    for r in rows:
        if r.get(metric) not in (None, ""):
            runs[(str(r["arm"]), str(r["cell"]), int(r["seed"]))].append(float(r[metric]))
    f = {"mean": np.mean, "median": np.median, "p95": lambda x: np.percentile(x, 95)}[stat]
    return {k: float(f(v)) for k, v in runs.items()}


def _hl(d: np.ndarray) -> float:
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def _dz(d: np.ndarray) -> float:
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def paired_contrast(summ: Mapping[Key, float], arm_a: str, arm_b: str, cell: str,
                    n_boot: int = 5000, seed: int = 0, level: float = 0.95) -> dict:
    """arm_a minus arm_b on the seeds both ran in ``cell``."""
    seeds = sorted({s for a, c, s in summ if a == arm_a and c == cell}
                   & {s for a, c, s in summ if a == arm_b and c == cell})
    if len(seeds) < 2:
        raise ValueError(f"{arm_a} vs {arm_b} in {cell}: {len(seeds)} shared seeds, need 2")
    d = np.array([summ[(arm_a, cell, s)] - summ[(arm_b, cell, s)] for s in seeds])
    n, alpha = len(d), 1 - level
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, n, size=(n_boot, n))]
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]

    def ci(values):
        v = np.asarray(values, dtype=float)
        lo, hi = np.nanpercentile(v, q)
        return (float(lo), float(hi))
    half = stats.t.ppf(1 - alpha / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    p_t = float(stats.ttest_1samp(d, 0.0).pvalue) if d.std(ddof=1) > 0 else float(d.mean() == 0)
    p_w = float(stats.wilcoxon(d, method="exact").pvalue) if np.any(d != 0) else 1.0
    return {"cell": cell, "a": arm_a, "b": arm_b, "n": n, "seeds": seeds,
            "mean_diff": float(d.mean()), "ci_t": (float(d.mean() - half), float(d.mean() + half)),
            "ci_mean": ci(boot.mean(axis=1)),
            "hl": _hl(d), "ci_hl": ci([_hl(b) for b in boot]),
            "d_z": _dz(d), "ci_d_z": ci([_dz(b) for b in boot]),
            "p_t": p_t, "p_wilcoxon": p_w}


def holm(pvals: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p values (monotone, capped at 1)."""
    order = sorted(pvals, key=pvals.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--metric", required=True)
    ap.add_argument("--stat", default="mean", choices=["mean", "median", "p95"])
    ap.add_argument("--contrast", action="append", required=True, help="A:B, A minus B")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    with open(args.csv, newline="") as f:
        summ = seed_summaries(csv.DictReader(f), args.metric, args.stat)
    cells = sorted({c for _, c, _ in summ})
    results = {}
    for spec in args.contrast:
        a, b = spec.split(":")
        for cell in cells:
            try:
                results[(a, b, cell)] = paired_contrast(summ, a, b, cell, args.n_boot, args.seed)
            except ValueError as e:
                print(f"skip: {e}")
    adj = holm({k: r["p_wilcoxon"] for k, r in results.items()})
    for (a, b, cell), r in results.items():
        print(f"{cell} {a}-{b} n={r['n']} mean={r['mean_diff']:.3g} "
              f"[{r['ci_mean'][0]:.3g}, {r['ci_mean'][1]:.3g}] HL={r['hl']:.3g} "
              f"[{r['ci_hl'][0]:.3g}, {r['ci_hl'][1]:.3g}] d_z={r['d_z']:.3g} "
              f"p_t={r['p_t']:.3g} p_W={r['p_wilcoxon']:.3g} p_W_holm={adj[(a, b, cell)]:.3g}")


if __name__ == "__main__":
    main()
