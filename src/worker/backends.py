"""Backend seam: which backend serves a stage, and running it.

``endpoint`` stages are model calls: they take a server slot and charge the
worker's epoch work account (the worker does both). ``light`` stages
(``data_collect`` in the edge and cloud tiers) load no inference server: a
short fixed sleep of demand x ``light_ms_per_demand``, no slot, no charge.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class BackendResult:
    backend: str          # "endpoint" | "light"
    model_sha256: str     # "" when the backend does not report one
    service_ms: float


def backend_for(stage_type: str, tier: str) -> str:
    """``light`` for data collection, ``endpoint`` for every model stage."""
    return "light" if stage_type == "data_collect" else "endpoint"


async def run(assignment, cfg, client) -> BackendResult:
    tier = assignment.metadata.get("tier", "")
    backend = backend_for(assignment.stage_type, tier)
    t0 = time.perf_counter()
    if backend == "light":
        await asyncio.sleep(
            assignment.computational_demand * cfg.light_ms_per_demand / 1000.0)
    else:
        await _completions(assignment, cfg, client)
    return BackendResult(backend, "", (time.perf_counter() - t0) * 1000.0)


def endpoint_for_worker(cfg) -> str:
    """This worker's inference endpoint, from a single URL or a list.

    The split is by the trailing integer of the node id when there is one, so
    a 12-worker VM lands 4/4/4 across three servers. Deterministic: a run must
    be reproducible from its config.
    """
    endpoints = [e.strip() for e in cfg.inference_endpoint.split(",") if e.strip()]
    if len(endpoints) <= 1:
        return endpoints[0] if endpoints else ""
    tail = cfg.node_id.rsplit("-", 1)[-1]
    index = int(tail) if tail.isdigit() else abs(hash(cfg.node_id))
    return endpoints[index % len(endpoints)]


async def _completions(assignment, cfg, client) -> None:
    """The stage as an OpenAI-compatible completions call.

    The prompt is taken from the assignment's metadata when the workload
    supplies one. ``max_tokens = ceil(demand x tokens_per_demand)``.
    """
    prompt = assignment.metadata.get("prompt") or (
        f"[{assignment.stage_type}] stage {assignment.stage_id} "
        f"of pipeline {assignment.pipeline_id}"
    )
    payload = {
        "model": cfg.inference_model,
        "prompt": prompt,
        "max_tokens": max(1, math.ceil(
            assignment.computational_demand * cfg.inference_tokens_per_demand)),
        "temperature": 0.0,   # seed-to-seed variation must come from the system
    }
    client = client or httpx.AsyncClient(timeout=cfg.inference_timeout_s)
    response = await client.post(
        f"{endpoint_for_worker(cfg).rstrip('/')}/v1/completions",
        json=payload,
        timeout=cfg.inference_timeout_s,
    )
    response.raise_for_status()
