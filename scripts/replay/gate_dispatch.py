"""G-e (12-PLAN, last bullet): dispatch lag, the fairness check G-d cannot see.

Per run (one arm) and VM: the inference server's idle thread-time while at least one model stage bound for that VM
is ready at its broker (every predecessor done, admitted) but not yet sent, ``min(P* - busy threads, lagging
stages)`` integrated over time, per epoch as a share of P* x Delta; and the arm's mean dispatch lag per model stage
(t_send - t_ready). Inputs per stage row: ``t_ready``, ``t_send``, ``server_t0``, ``server_t1`` (wall clock; the
server's busy intervals are the rows' [server_t0, server_t1]). Light and device stages never reach the server and
are left out of both.

``cross_arm`` is the campaign check: at each (load, seed), a baseline's mean dispatch lag is at most twice the
market arms' (the mean of their runs' means), else that baseline's dispatch is fixed before any campaign run.

    python -m scripts.replay.gate_dispatch RUN_DIR [--k0 K]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

MARKET = ("DEP", "EXA")
BASELINES = ("B1", "RR", "B1C", "CBBA", "HBA")
RATIO = 2.0


def _f(x):
    return None if x is None or x == "" else float(x)


def g_e(rows, p_star: dict, epoch_t0: float, epoch_s: float, k0: int | None = None) -> dict:
    events, lags = defaultdict(list), []
    for r in rows:
        if r.get("backend") not in ("endpoint", "sampled"):  # served by an inference server (gates.SERVED)
            continue
        vm, ready, send, s0, s1 = r["vm"], _f(r.get("t_ready")), _f(r.get("t_send")), _f(r.get("server_t0")), \
            _f(r.get("server_t1"))
        if ready is not None and send is not None:
            lags.append(send - ready)
            if send > ready:
                events[vm] += [(ready, 0, 1), (send, 0, -1)]
        if s0 is not None and s1 is not None and s1 > s0:
            events[vm] += [(s0, 1, 0), (s1, -1, 0)]
    share = {}
    for vm, ev in events.items():
        ev.sort()
        p, cap = p_star[vm], p_star[vm] * epoch_s
        acc, busy, lag = defaultdict(float), 0, 0
        for (t, db, dl), (t_next, _, _) in zip(ev, ev[1:] + [ev[-1]]):
            busy, lag = busy + db, lag + dl
            idle = min(max(p - busy, 0), lag)
            while t < t_next:   # split the segment at epoch boundaries
                k = math.floor((t - epoch_t0) / epoch_s)
                end = min(t_next, epoch_t0 + (k + 1) * epoch_s)
                acc[k] += idle * (end - t)
                t = end
        share[vm] = {k: v / cap for k, v in sorted(acc.items()) if k0 is None or k >= k0}
    worst = max((s for e in share.values() for s in e.values()), default=0.0)
    return {"share": share, "max_share": worst, "stages": len(lags),
            "mean_lag_s": sum(lags) / len(lags) if lags else 0.0}


def report(run_dir, k0: int | None = None) -> dict:
    """G-e of one run: the stage rows and P*, Delta, epoch origin from the servers' ``inference-metrics.json``."""
    from scripts.replay.gates import _stage_rows

    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "inference-metrics.json").read_text())
    m = next(iter(metrics.values()))
    out = g_e(_stage_rows(run_dir), {vm: x["p"] for vm, x in metrics.items()}, m["epoch_t0"], m["epoch_s"], k0)
    out["mean_share"] = {vm: sum(e.values()) / len(e) if e else 0.0 for vm, e in out["share"].items()}
    return out


def cross_arm(runs, market=MARKET, baselines=BASELINES, ratio: float = RATIO) -> dict:
    """``runs``: dicts with arm, load, seed, mean_lag_s."""
    ref = defaultdict(list)
    for r in runs:
        if r["arm"] in market:
            ref[(r["load"], r["seed"])].append(r["mean_lag_s"])
    fail, unpaired, n = [], [], 0
    for r in runs:
        if r["arm"] not in baselines:
            continue
        key = (r["load"], r["seed"])
        if key not in ref:
            unpaired.append((r["arm"], *key))
            continue
        n += 1
        m = sum(ref[key]) / len(ref[key])
        if r["mean_lag_s"] > ratio * m * (1 + 1e-9):
            fail.append(f"G-e {r['arm']} load {r['load']:g} seed {r['seed']} mean dispatch lag "
                        f"{1000 * r['mean_lag_s']:.4g} ms > {ratio:g} x market {1000 * m:.4g} ms")
    return {"checks": n, "failures": fail, "unpaired": unpaired}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="G-e dispatch lag for one run directory")
    ap.add_argument("run_dir")
    ap.add_argument("--k0", type=int, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(report(a.run_dir, a.k0), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
