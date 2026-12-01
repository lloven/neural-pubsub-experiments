"""Backend seam: which backend serves a stage, and running it.

``endpoint`` stages are model calls to the VM's inference server: a ``decide``
call sized by input tokens, n_tokens = ceil(demand x tokens_per_demand), or the
OpenAI-compatible completions call kept for the older servers. ``light``
stages (``data_collect`` in the market tiers) sleep demand x
``light_ms_per_demand`` and load no server. ``device`` stages (the DU tier) run
the off-market device law, demand x ``processing_speed``.

The expected service time of a model stage is the bench's service curve at the
stage's own size, mean_s(model, n_tokens); endpoint mode does not run without
the curve.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import zlib
from typing import Optional
from dataclasses import dataclass
from pathlib import Path

import httpx

CURVE_SCHEMA = "nps.service-curve/1"
DEVICE_TIER = "DU"


@dataclass(frozen=True)
class BackendResult:
    backend: str          # "endpoint" | "light" | "device"
    model_sha256: str     # "" when the backend does not report one
    service_ms: float
    server_ms: Optional[float] = None  # the inference server's own service time (decide calls only)
    server_t0: Optional[float] = None  # its busy interval on the server's wall clock (decide calls only; G-e)
    server_t1: Optional[float] = None


def backend_for(stage_type: str, tier: str) -> str:
    """``device`` in the DU tier, ``light`` for data collection, else ``endpoint``."""
    if tier == DEVICE_TIER:
        return "device"
    return "light" if stage_type == "data_collect" else "endpoint"


# ---------------------------------------------------------------------------
# Service curve (written by scripts/calibrate_inference.py)
# ---------------------------------------------------------------------------


class ServiceCurve:
    """Mean service time in seconds per (model, n_tokens), piecewise linear.

    Between measured lengths it interpolates; outside them the nearest
    segment's slope continues (passes above the maximum length are sequential,
    so time grows linearly in tokens). A single point scales proportionally.
    """

    def __init__(self, points: dict[str, list[tuple[int, float]]]) -> None:
        self._pts = {m: sorted(p) for m, p in points.items() if p}

    def mean_s(self, model: str, n_tokens: int) -> float:
        pts = self._pts.get(model)
        if not pts:
            raise RuntimeError(f"no service curve for model {model!r}")
        if len(pts) == 1:
            n0, s0 = pts[0]
            return s0 * n_tokens / n0
        i = 1
        while i < len(pts) - 1 and n_tokens > pts[i][0]:
            i += 1
        (n0, s0), (n1, s1) = pts[i - 1], pts[i]
        return max(s0 + (s1 - s0) * (n_tokens - n0) / (n1 - n0), 0.0)


def load_service_curve(path) -> ServiceCurve:
    """The ``curve`` rows of a bench file (means at P*) as a ServiceCurve."""
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != CURVE_SCHEMA:
        raise ValueError(f"{path}: schema must be {CURVE_SCHEMA!r}")
    points: dict[str, list[tuple[int, float]]] = {}
    for row in doc["curve"]:
        points.setdefault(row["model"], []).append(
            (int(row["n_tokens"]), float(row["mean_ms"]) / 1000.0))
    return ServiceCurve(points)


# ---------------------------------------------------------------------------
# Sizing and model choice
# ---------------------------------------------------------------------------


def n_tokens(demand: float, cfg) -> int:
    return max(1, math.ceil(demand * cfg.inference_tokens_per_demand))


def model_for(stage_type: str, cfg) -> tuple[str, str]:
    """(model name, pinned sha256 or "") for a stage type."""
    models = cfg.inference_models
    if models is not None and stage_type in models.stage_types:
        return models.stage_types[stage_type], models.sha256_for(stage_type)
    if cfg.inference_model:
        return cfg.inference_model, ""
    raise RuntimeError(f"no model for stage type {stage_type!r}: set the model "
                       f"map or inference_model")


def expected_service_s(assignment, cfg) -> float:
    """The curve's mean service time at this stage's model and size."""
    if cfg.service_curve is None:
        raise RuntimeError("endpoint mode needs the bench's service curve; "
                           "none is loaded")
    model, _ = model_for(assignment.stage_type, cfg)
    return cfg.service_curve.mean_s(
        model, n_tokens(assignment.computational_demand, cfg))


# ---------------------------------------------------------------------------
# Running a stage
# ---------------------------------------------------------------------------


async def run(assignment, cfg, client) -> BackendResult:
    backend = backend_for(assignment.stage_type, assignment.metadata.get("tier", ""))
    t0 = time.perf_counter()
    sha, server_ms, t_srv = "", None, (None, None)
    if backend == "light":
        await asyncio.sleep(
            assignment.computational_demand * cfg.light_ms_per_demand / 1000.0)
    elif backend == "device":
        await asyncio.sleep(assignment.computational_demand * cfg.processing_speed)
    elif cfg.inference_api == "completions":
        await _completions(assignment, cfg, client)
    else:
        sha, server_ms, *t_srv, served = await _decide(assignment, cfg, client)
        backend = served or backend  # a sampled-sleep server says so ("sampled"); a real one reports nothing
    return BackendResult(backend, sha, (time.perf_counter() - t0) * 1000.0, server_ms, *t_srv)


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


async def _post(cfg, client, path: str, payload: dict) -> httpx.Response:
    client = client or httpx.AsyncClient(timeout=cfg.inference_timeout_s)
    response = await client.post(f"{endpoint_for_worker(cfg).rstrip('/')}{path}",
                                 json=payload, timeout=cfg.inference_timeout_s)
    response.raise_for_status()
    return response


async def _decide(assignment, cfg, client) -> tuple:
    """The stage as one ``decide`` call; returns the server's model sha256, its own service_ms, its busy
    interval (t_start, t_end) and the backend it reports (None from the real server).

    The seed is a function of the stage, so a rerun sends the same inputs.
    A sha256 that differs from the pin fails the stage.
    """
    model, pinned = model_for(assignment.stage_type, cfg)
    seed = assignment.metadata.get("seed")
    if seed is None:
        seed = zlib.crc32(f"{assignment.pipeline_id}/{assignment.stage_id}".encode())
    body = (await _post(cfg, client, "/v1/decide", {
        "model": model,
        "n_tokens": n_tokens(assignment.computational_demand, cfg),
        "seed": int(seed),
    })).json()
    sha = body.get("model_sha256", "")
    if pinned and sha != pinned:
        raise RuntimeError(f"model {model!r} answered with sha256 {sha!r}, "
                           f"pinned {pinned}")
    return sha, body.get("service_ms"), body.get("t_start"), body.get("t_end"), body.get("backend")


async def _completions(assignment, cfg, client) -> None:
    """The stage as an OpenAI-compatible completions call.

    The prompt is taken from the assignment's metadata when the workload
    supplies one. ``max_tokens = ceil(demand x tokens_per_demand)``.
    """
    prompt = assignment.metadata.get("prompt") or (
        f"[{assignment.stage_type}] stage {assignment.stage_id} "
        f"of pipeline {assignment.pipeline_id}"
    )
    await _post(cfg, client, "/v1/completions", {
        "model": cfg.inference_model,
        "prompt": prompt,
        "max_tokens": n_tokens(assignment.computational_demand, cfg),
        "temperature": 0.0,   # seed-to-seed variation must come from the system
    })
