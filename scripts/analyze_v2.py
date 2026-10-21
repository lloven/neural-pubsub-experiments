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


# ------------------------------------------------------------------ agent misreport (12-PLAN section 13 item 5)


def request_outcomes(run_dir) -> list[dict]:
    """One row per offered request of a v2 run: arm, seed, misreport mode, whether the agent misreports, and its
    realised utility = true value x [pipeline completed within its TRUE deadline of its offer] - payment.

    Sources: the generators' ``gen-*.json`` (misreport mode) and ``gen-*.jsonl`` (true and reported values per
    request), the run manifest (arm, seed) and the epoch log: decisions (``price_paid``, or ``vcg_payment``, or the
    clearer line's agent-level Clarke payment) and the origins' ``complete`` segment events. A request without a
    decision or completion earns 0 and pays nothing beyond what its decision records.
    """
    import json
    from pathlib import Path

    from src.measurement.epoch_log import read_manifest, read_run

    run_dir = Path(run_dir)
    man = read_manifest(run_dir)
    modes = {json.loads(p.read_text()).get("misreport", "none") for p in run_dir.glob("gen-*.json")}
    if len(modes) != 1:
        raise ValueError(f"{run_dir}: generators disagree on the misreport mode: {sorted(modes)}")
    (mode,), arm = modes, man.get("arm") or man.get("config")
    pay, done, clarke = {}, {}, {}
    for rec in read_run(run_dir):
        clarke.update(rec.vcg_payments)
        for d in rec.decisions:
            if d.route_id is not None:
                pay[d.req_id] = d.price_paid if d.price_paid is not None else d.vcg_payment
        for e in rec.segments:
            if e.get("event") == "complete":
                done[e["req_id"]] = (bool(e["success"]), float(e["t"]))
    out = []
    for p in sorted(run_dir.glob("gen-*.jsonl")):
        for line in p.read_text().splitlines():
            g = json.loads(line)
            if g.get("kind") != "request" or "true_value" not in g:
                continue
            rid = g["req_id"]
            ok, t = done.get(rid, (False, None))
            in_time = ok and (t - g["t_offered"]) * 1000 <= g["true_deadline_ms"]
            charged = (clarke.get(g.get("agent_id", rid), 0.0) if pay[rid] is None else pay[rid]) if rid in pay else 0.0
            out.append({"arm": arm, "seed": int(man["seed"]), "misreport": mode, "req_id": rid,
                        "misreporter": bool(g["misreporter"]), "utility": g["true_value"] * in_time - charged})
    return out


def misreport_gain(rows: Iterable[Mapping], n_boot: int = 5000, seed: int = 0) -> dict:
    """(arm, mode) -> the misreporting agents' gain: per seed, their mean realised utility under ``mode`` minus
    under ``none`` (the truthful counterfactual, same agents and offered sequence), over the agents present in
    both runs; then ``paired_contrast``'s statistics over the shared seeds. ``n_agents`` counts agent-runs."""
    util: dict = defaultdict(dict)  # (arm, mode, seed) -> req_id -> utility of a misreporting agent
    for r in rows:
        if r["misreporter"]:
            util[(str(r["arm"]), str(r["misreport"]), int(r["seed"]))][r["req_id"]] = float(r["utility"])
    out = {}
    for arm, mode in sorted({(a, m) for a, m, _ in util if m != "none"}):
        summ, n_agents = {}, 0
        for (a, m, s), u in util.items():
            base = util.get((arm, "none", s))
            if a != arm or m != mode or base is None:
                continue
            common = sorted(set(u) & set(base))
            n_agents += len(common)
            summ[(mode, arm, s)] = float(np.mean([u[k] for k in common]))
            summ[("none", arm, s)] = float(np.mean([base[k] for k in common]))
        res = paired_contrast(summ, mode, "none", arm, n_boot, seed)
        out[(arm, mode)] = {**res, "n_agents": n_agents}
    return out


# ------------------------------------------------------------------ cross-domain information (12-PLAN section 13 item 2)

#: The control exchanges between an arrival and its decision; each distinct (kind, key) crossing a domain boundary in
#: an epoch is one round (parallel calls to several hosts are one round). Exports are per epoch, not per decision.
DECISION_KINDS = ("/v2/bids", "/cbba/round", "/hba/round", "/v2/reserve", "/v2/alive", "/v2/commit", "/v2/submit")
TRAFFIC_METRICS = ("messages", "bytes", "fields_leaf", "fields_top", "rounds", "data_messages", "data_bytes",
                   "control_messages_in_domain", "messages_all", "bytes_all")
#: Kinds out of the headline counts: RTT and health probing is network measurement every arm could do (the market
#: brokers probe their peers, the centre polls its workers); ``by_kind`` and the ``*_all`` columns keep them.
EXCLUDE_KINDS = ("/health",)


def measured_k0(run_dir) -> int:
    """The first measured epoch: the generators' start plus their warm-up (``gen-*.json``), on the run's clock."""
    import json
    import math
    from pathlib import Path

    gens = [json.loads(p.read_text()) for p in sorted(Path(run_dir).glob("gen-*.json"))]
    if not gens:
        raise ValueError(f"{run_dir}: no generator record (gen-*.json) to place the warm-up; pass k0")
    return max(math.floor((g["t0"] + g["warmup"] - g["epoch_t0"]) / g["epoch_s"] + 1e-9) for g in gens)


def traffic_summary(run_dir, k0: int | None = None, k1: int | None = None, *,
                    exclude_kinds: Iterable[str] = EXCLUDE_KINDS, centre: str | None = None) -> dict:
    """A run's ``traffic-*.csv`` (``src.measurement.traffic``) per measured epoch in [k0, k1] and per arm.

    ``k0`` defaults to the end of the warm-up (``measured_k0``; no record: an error, never all epochs). A
    centralised arm's broker is the endpoint "<host>:centre"; ``centre`` ("third_party" or "host", default the
    run's ``CENTRE_DOMAIN`` in flags.json, else "third_party") says whether it is a domain of its own or its host's.

    Per epoch, over messages whose sender and receiver domains differ and whose kind is not in ``exclude_kinds``:
    ``messages`` (control requests), ``bytes``, ``fields_leaf`` and ``fields_top`` (control requests and replies),
    ``rounds`` (``DECISION_KINDS``), ``data_messages`` and ``data_bytes`` (worker-to-worker stage hand-offs,
    requests); ``control_messages_in_domain`` counts control requests inside domains too; ``messages_all`` and
    ``bytes_all`` are ``messages`` and ``bytes`` over every kind. Every epoch with a tick line or a message is a
    row (zeros included). Per arm (the manifest's, else the CSV's): the mean and median of each metric over the
    epochs, and ``by_kind``: per "plane kind" crossing domains (every kind), requests and bytes per epoch.
    """
    import json
    from pathlib import Path

    from src.measurement.epoch_log import FLAGS, read_manifest, read_run

    run_dir = Path(run_dir)
    k0 = measured_k0(run_dir) if k0 is None else k0
    if centre is None:
        fp = run_dir / FLAGS
        centre = (json.loads(fp.read_text()) if fp.exists() else {}).get("CENTRE_DOMAIN") or "third_party"
    if centre not in ("third_party", "host"):
        raise ValueError(f"CENTRE_DOMAIN={centre!r}")
    dom = (lambda x: x.split(":")[0]) if centre == "host" else (lambda x: x)  # noqa: E731
    excluded = set(exclude_kinds)
    rows = []
    for p in sorted(run_dir.glob("traffic-*.csv")):
        with p.open(newline="") as f:
            rows += list(csv.DictReader(f))
    arm = read_manifest(run_dir).get("arm") or next((r["arm"] for r in rows), "")
    inside = lambda k: k >= k0 and (k1 is None or k <= k1)  # noqa: E731
    per = {k: dict.fromkeys(TRAFFIC_METRICS, 0) for k in sorted({r.epoch for r in read_run(run_dir)
                                                                 if r.domain != "exa" and inside(r.epoch)})}
    rounds: dict[int, set] = defaultdict(set)
    kinds: dict[str, list] = defaultdict(lambda: [0, 0])  # "plane kind" -> [requests, bytes] crossing domains
    for r in rows:
        k = int(r["epoch"])
        if not inside(k):
            continue
        e = per.setdefault(k, dict.fromkeys(TRAFFIC_METRICS, 0))
        cross, req = dom(r["sender"]) != dom(r["receiver"]), r["dir"] == "req"
        if cross:
            kinds[f"{r['plane']} {r['kind']}"][0] += req
            kinds[f"{r['plane']} {r['kind']}"][1] += int(r["bytes"])
        if r["plane"] == "data":
            if cross and req:
                e["data_messages"] += 1
                e["data_bytes"] += int(r["bytes"])
            continue
        if cross:
            e["messages_all"] += req
            e["bytes_all"] += int(r["bytes"])
        if r["kind"] in excluded:
            continue
        e["control_messages_in_domain"] += req
        if not cross:
            continue
        e["messages"] += req
        e["bytes"] += int(r["bytes"])
        e["fields_leaf"] += int(r["fields_leaf"])
        e["fields_top"] += int(r["fields_top"])
        if req and r["kind"] in DECISION_KINDS:
            rounds[k].add((r["kind"], r["key"]))
    epochs = [{"arm": arm, "epoch": k, **e, "rounds": len(rounds[k])} for k, e in sorted(per.items())]
    summ = {"epochs": len(epochs), "centre_domain": centre, "exclude_kinds": sorted(excluded)}
    for m in TRAFFIC_METRICS:
        v = [e[m] for e in epochs]
        summ[f"{m}_mean"] = float(np.mean(v)) if v else float("nan")
        summ[f"{m}_median"] = float(np.median(v)) if v else float("nan")
    n = max(len(epochs), 1)
    summ["by_kind"] = {k: {"messages": m / n, "bytes": b / n} for k, (m, b) in sorted(kinds.items())}
    return {"epochs": epochs, "arms": {arm: summ}}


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
