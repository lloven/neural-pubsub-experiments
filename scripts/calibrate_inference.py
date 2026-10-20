"""Inference bench: rank candidate models and write a VM's service-curve file.

Runs against the VM's own inference server (``src/inference/server.py``),
started for the bench with a pool at least as large as the largest
concurrency level, so the sweep measures contention, not queueing:

1. Concurrency sweep. Every candidate at the reference length, at each
   concurrency level (default 1, 2, 4, 8): ``calls`` decide calls per level,
   ``c`` at a time.
2. Ranking. Candidates by median service time at concurrency 1 and the
   reference length, ties to the smaller file.
3. P*. The largest concurrency whose mean service time stays within
   ``departure`` (default 20%) of the unloaded mean, for the chosen model.
4. Curve. The chosen model at each length (default three), at P*.
5. N_w. Enough worker processes to keep P* calls in flight (one call per
   worker): N_w = min(P*, N_W_MAX), N_W_MAX = 11 from the port band. A VM's
   capacity is P* x Delta thread-seconds; there is no per-worker share.

Every row reports n, mean, median, p95 and CV of the server-side
``service_ms`` (the time in the passes, without the wait for a thread).
Recipes use the means; the server for the runs is then started with P = P*.

Output (``--out``, ``deploy/capacity/<vm>.json`` with <vm> the runner's VM
name, e.g. vm1)::

    {"schema": "nps.service-curve/1", "vm": ..., "p_star": .., "n_w": ..,
     "cpuset": .., "departure": .., "reference_n_tokens": ..,
     "models": {name: {"sha256": .., "file_bytes": ..}},
     "ranking": [name, ...],
     "concurrency": [row, ...], "curve": [row, ...]}
    row = {model, n_tokens, concurrency, n, mean_ms, median_ms, p95_ms, cv}

Workers read ``curve`` (``src.worker.backends.load_service_curve``); the
runner reads ``n_w``, ``p_star`` and ``cpuset`` (the server's CPU pinning
during the bench, which the runs must repeat).

Usage::

    python -m scripts.calibrate_inference --vm vm1 --cpuset 1-3 \\
        --models deploy/models.yaml --out deploy/capacity/vm1.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
from pathlib import Path

import httpx
import numpy as np

from scripts.multi_vm_runner import N_W_MAX
from src.worker.backends import CURVE_SCHEMA

ROW_KEYS = ("model", "n_tokens", "concurrency", "n", "mean_ms", "median_ms",
            "p95_ms", "cv")


def summarize(samples_ms: list[float]) -> dict:
    mean = statistics.fmean(samples_ms)
    sd = statistics.stdev(samples_ms) if len(samples_ms) > 1 else 0.0
    return {"n": len(samples_ms), "mean_ms": mean,
            "median_ms": statistics.median(samples_ms),
            "p95_ms": float(np.percentile(samples_ms, 95)),
            "cv": sd / mean if mean > 0 else 0.0}


def choose_p_star(rows: list[dict], departure: float = 0.2) -> int:
    """Largest concurrency whose mean stays within ``departure`` of c = 1."""
    by_c = sorted(rows, key=lambda r: r["concurrency"])
    base = by_c[0]["mean_ms"]
    ok = [r["concurrency"] for r in by_c if r["mean_ms"] <= (1 + departure) * base]
    return max(ok)


def n_workers_for(p_star: int) -> int:
    """Workers per VM: P* calls in flight at one call per worker, within the band."""
    return min(p_star, N_W_MAX)


def rank(medians: dict[str, float], file_bytes: dict[str, int]) -> list[str]:
    return sorted(medians, key=lambda m: (medians[m], file_bytes[m]))


async def _point(client, model: str, n_tokens: int, concurrency: int,
                 calls: int, seed0: int = 0) -> tuple[dict, str]:
    """``calls`` decide calls, ``concurrency`` in flight; (row, sha256)."""
    samples: list[float] = []
    shas: set[str] = set()
    sem = asyncio.Semaphore(concurrency)

    async def one(i: int) -> None:
        async with sem:
            r = await client.post("/v1/decide", json={
                "model": model, "n_tokens": n_tokens, "seed": seed0 + i})
            r.raise_for_status()
            body = r.json()
            samples.append(float(body["service_ms"]))
            shas.add(body["model_sha256"])

    await asyncio.gather(*(one(i) for i in range(max(calls, concurrency))))
    if len(shas) != 1:
        raise RuntimeError(f"model {model!r} reported several sha256: {shas}")
    row = {"model": model, "n_tokens": n_tokens, "concurrency": concurrency,
           **summarize(samples)}
    return row, shas.pop()


async def calibrate(client, *, vm: str, candidates: dict[str, int],
                    reference_n_tokens: int, lengths: list[int],
                    concurrency: list[int], calls: int, cpuset: str,
                    departure: float = 0.2) -> dict:
    """The bench; ``candidates`` maps model name to its file size in bytes."""
    if 1 not in concurrency:
        raise ValueError("the concurrency sweep needs the unloaded level 1")
    sweep, shas = [], {}
    for model in candidates:
        await _point(client, model, reference_n_tokens, 1, 2)       # warm-up
        for c in sorted(concurrency):
            row, shas[model] = await _point(client, model, reference_n_tokens,
                                            c, calls)
            sweep.append(row)
    medians = {r["model"]: r["median_ms"] for r in sweep if r["concurrency"] == 1}
    ranking = rank(medians, candidates)
    chosen = ranking[0]
    p_star = choose_p_star([r for r in sweep if r["model"] == chosen], departure)
    curve = [(await _point(client, chosen, n, p_star, calls))[0]
             for n in sorted(lengths)]
    return {"schema": CURVE_SCHEMA, "vm": vm, "p_star": p_star,
            "n_w": n_workers_for(p_star), "cpuset": cpuset,
            "departure": departure, "reference_n_tokens": reference_n_tokens,
            "models": {m: {"sha256": shas[m], "file_bytes": candidates[m]}
                       for m in candidates},
            "ranking": ranking, "concurrency": sweep, "curve": curve}


def validate_curve(doc: dict) -> None:
    """Raise ValueError if ``doc`` is not a service-curve file."""
    if doc.get("schema") != CURVE_SCHEMA:
        raise ValueError(f"schema must be {CURVE_SCHEMA!r}")
    if not isinstance(doc.get("p_star"), int) or doc["p_star"] < 1:
        raise ValueError("p_star must be a positive integer")
    n_w = doc.get("n_w")
    if not isinstance(n_w, int) or not 1 <= n_w <= N_W_MAX:
        raise ValueError(f"n_w must be an integer in [1, {N_W_MAX}], got {n_w!r}")
    if not isinstance(doc.get("cpuset"), str) or not doc["cpuset"]:
        raise ValueError("cpuset must name the server's CPUs during the bench")
    for key in ("vm", "models", "ranking", "concurrency", "curve"):
        if key not in doc:
            raise ValueError(f"missing {key!r}")
    for section in ("concurrency", "curve"):
        for row in doc[section]:
            for k in ROW_KEYS:
                if k not in row:
                    raise ValueError(f"{section} row lacks {k!r}: {row}")
            if row["model"] not in doc["models"]:
                raise ValueError(f"{section} row names unknown model {row['model']!r}")


def write_curve(doc: dict, path) -> None:
    validate_curve(doc)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None) -> None:
    from src.inference.server import load_models_yaml

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vm", required=True, help="runner VM name, e.g. vm1")
    ap.add_argument("--cpuset", required=True,
                    help="the cpuset the server runs pinned to, e.g. 1-3")
    ap.add_argument("--models", default="deploy/models.yaml",
                    help="candidates: every model in this file")
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--reference-n-tokens", type=int, default=256)
    ap.add_argument("--lengths", type=_ints, default=[128, 256, 512])
    ap.add_argument("--concurrency", type=_ints, default=[1, 2, 4, 8])
    ap.add_argument("--calls", type=int, default=64)
    ap.add_argument("--departure", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = load_models_yaml(args.models)
    candidates = {n: os.path.getsize(s.path) for n, s in cfg.models.items()}
    if not candidates:
        raise SystemExit(f"{args.models}: no candidate models")

    async def run() -> dict:
        async with httpx.AsyncClient(base_url=args.url, timeout=300.0) as c:
            return await calibrate(
                c, vm=args.vm, candidates=candidates,
                reference_n_tokens=args.reference_n_tokens, lengths=args.lengths,
                concurrency=args.concurrency, calls=args.calls,
                cpuset=args.cpuset, departure=args.departure)

    doc = asyncio.run(run())
    for name, m in doc["models"].items():
        if m["sha256"] != cfg.models[name].sha256:
            raise SystemExit(f"{name}: server sha256 {m['sha256']} is not the pin")
    write_curve(doc, args.out)
    print(f"{args.vm}: ranking {doc['ranking']}, P* = {doc['p_star']}, "
          f"N_w = {doc['n_w']} -> {args.out}")


if __name__ == "__main__":
    main()
