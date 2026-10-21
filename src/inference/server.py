"""Encoder inference server: one ONNX Runtime session per model, P threads.

``POST /v1/decide {model, n_tokens, seed}`` runs one classification over
``n_tokens`` input ids built from ``seed`` (no tokenizer at run time) and
returns ``{label, probs, n_tokens, model_sha256, service_ms}``. Inputs longer
than the model's maximum length run as sequential passes; the logits are
averaged over passes. ``service_ms`` is the time spent in the passes, without
the wait for a pool thread.

The server owns the VM's capacity: at most P calls run at once (P from the
bench, P*). Calls wait in the pool's one FIFO queue, and a thread that
finishes a call takes the next one itself (work conservation, A1), and every call's busy time is booked per epoch into an
``EpochWorkAccount`` of P x epoch_s thread-seconds, with the thread-seconds
idle while a call waited for a thread (min(idle threads, waiting calls)). ``GET /metrics`` exposes the
concurrency counter and the per-epoch accounts (gates G-a and G-d).

The model outputs are a compute workload only: they are logged by the caller
and nothing branches on them.

Run: ``python -m src.inference.server --models deploy/models.yaml --p 3``
(binds 127.0.0.1:18080).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import math
import os
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.worker.capacity import EpochWorkAccount
from src.market.defaults import SERVER_KEEP_ALIVE_S

MODELS_SCHEMA = "nps.models/1"
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_EPOCHS_KEPT = 1 << 14  # every epoch of a campaign run (432 at 14.4 min and Delta 2 s): G-a and G-d read them all


# ---------------------------------------------------------------------------
# deploy/models.yaml
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: str
    sha256: str
    max_length: int = 512
    vocab_size: int = 30522
    options: int = 4  # option-head models: candidate positions fed per pass


@dataclass(frozen=True)
class ModelsConfig:
    """Models with their pinned sha256, and the model serving each stage type."""

    models: dict[str, ModelSpec] = field(default_factory=dict)
    stage_types: dict[str, str] = field(default_factory=dict)

    def sha256_for(self, stage_type: str) -> str:
        return self.models[self.stage_types[stage_type]].sha256


def load_models_yaml(path) -> ModelsConfig:
    """Parse and check ``deploy/models.yaml``; model paths resolve against it."""
    path = Path(path)
    doc = yaml.safe_load(path.read_text()) or {}
    if doc.get("schema") != MODELS_SCHEMA:
        raise ValueError(f"{path}: schema must be {MODELS_SCHEMA!r}")
    models = {}
    for name, m in (doc.get("models") or {}).items():
        sha = str(m.get("sha256", ""))
        if not _SHA_RE.match(sha):
            raise ValueError(f"{path}: model {name!r} needs a 64-hex sha256")
        models[name] = ModelSpec(
            name=name, path=str((path.parent / m["path"]).resolve()), sha256=sha,
            max_length=int(m.get("max_length", 512)),
            vocab_size=int(m.get("vocab_size", 30522)),
            options=int(m.get("options", 4)))
    stage_types = dict(doc.get("stage_types") or {})
    for st, name in stage_types.items():
        if name not in models:
            raise ValueError(f"{path}: stage type {st!r} maps to unknown model {name!r}")
    return ModelsConfig(models, stage_types)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# One model
# ---------------------------------------------------------------------------


def build_input_ids(seed: int, n_tokens: int, vocab_size: int) -> np.ndarray:
    """Deterministic input ids for one call: same seed, same inputs."""
    return np.random.default_rng(seed).integers(
        0, vocab_size, size=n_tokens, dtype=np.int64)


class OnnxModel:
    """One ONNX Runtime session, single-threaded, shared by the pool threads."""

    def __init__(self, spec: ModelSpec) -> None:
        import onnxruntime as ort

        actual = sha256_file(spec.path)
        if actual != spec.sha256:
            raise ValueError(f"model {spec.name!r}: file sha256 {actual} does not "
                             f"match the pinned sha256 {spec.sha256}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session_options = opts
        self.session = ort.InferenceSession(
            spec.path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.sha256 = spec.sha256
        self.max_length = spec.max_length
        self.vocab_size = spec.vocab_size
        self.options = spec.options
        self._inputs = [i.name for i in self.session.get_inputs()]
        # The decision row: the first pooled (rank-2) output, e.g. sentence_embedding after token_embeddings.
        outs = [len(o.shape) for o in self.session.get_outputs()]
        self._out = outs.index(2) if 2 in outs else 0

    def run_pass(self, ids: np.ndarray) -> np.ndarray:
        """One forward pass over ``ids`` of shape (1, L); logits of the row."""
        feeds = {}
        for name in self._inputs:
            if name == "input_ids":
                feeds[name] = ids
            elif name == "attention_mask":
                feeds[name] = np.ones_like(ids)
            elif "option" in name:     # option head: evenly spaced token positions, all unmasked
                pos = np.linspace(0, ids.shape[1] - 1, self.options).astype(np.int64)[None, :]
                feeds[name] = pos if "position" in name else np.ones_like(pos)
            else:                      # token_type_ids and the like
                feeds[name] = np.zeros_like(ids)
        out = self.session.run(None, feeds)[self._out]
        return np.asarray(out, dtype=np.float64).reshape(-1, out.shape[-1])[0]

    def decide(self, n_tokens: int, seed: int) -> dict:
        ids = build_input_ids(seed, n_tokens, self.vocab_size)
        t0 = time.perf_counter()
        logits = np.mean([self.run_pass(ids[None, i:i + self.max_length])
                          for i in range(0, n_tokens, self.max_length)], axis=0)
        service_ms = (time.perf_counter() - t0) * 1000.0
        z = np.exp(logits - logits.max())
        probs = z / z.sum()
        return {"label": int(probs.argmax()), "probs": probs.tolist(),
                "n_tokens": n_tokens, "model_sha256": self.sha256,
                "service_ms": service_ms}


# ---------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------


class DecideRequest(BaseModel):
    model: str
    n_tokens: int
    seed: int = 0


class InferenceServer:
    """P pool threads over the loaded models, with the VM's epoch accounts."""

    def __init__(self, models: dict, p: int, epoch_s: float = 2.0,
                 epoch_t0: float = 0.0) -> None:
        self.models = models
        self.p = p
        self.epoch_s = epoch_s
        self.epoch_t0 = epoch_t0
        self._pool = ThreadPoolExecutor(max_workers=p, thread_name_prefix="decide")
        self._lock = threading.Lock()
        self._in_flight = 0
        self._waiting = 0  # calls queued for a pool slot
        self._t_mark: Optional[float] = None  # last change of (in flight, waiting)
        self._max_concurrency = 0
        self._calls = 0
        self._epochs: "OrderedDict[int, EpochWorkAccount]" = OrderedDict()
        self.app = self._build_app()

    # -- accounting -------------------------------------------------------

    def book(self, t_start: float, t_end: float) -> None:
        """Book busy time [t_start, t_end] into the epochs it spans."""
        with self._lock:
            self._spread(t_start, t_end, lambda acct, part: acct.record(part, expected_service_s=0.0))

    def _spread(self, t_start: float, t_end: float, add) -> None:
        """Split [t_start, t_end] at epoch boundaries; ``add(account, seconds)`` per epoch (under the lock)."""
        k = math.floor((t_start - self.epoch_t0) / self.epoch_s)
        t = t_start
        while t < t_end:
            boundary = self.epoch_t0 + (k + 1) * self.epoch_s
            part = min(t_end, boundary) - t
            acct = self._epochs.get(k)
            if acct is None:
                acct = self._epochs[k] = EpochWorkAccount(self.p * self.epoch_s)
                while len(self._epochs) > _EPOCHS_KEPT:
                    self._epochs.popitem(last=False)
            add(acct, part)
            t, k = boundary, k + 1

    def _change(self, t: float, running: int = 0, queued: int = 0) -> None:
        """Book the idle threads a waiting call could have taken since the last change (G-d), then apply it.

        A waiting call can use one thread, so the idle thread-time is min(idle threads, waiting calls) integrated
        (as G-e's dispatch lag): one call delayed 21 ms on an idle P* = 7 pool wastes 21 ms, not 7 x 21 ms."""
        with self._lock:
            if self._waiting and self._t_mark is not None and t > self._t_mark:
                idle = min(max(0, self.p - self._in_flight), self._waiting)
                self._spread(self._t_mark, t, lambda acct, part: setattr(
                    acct, "idle_queued_s", acct.idle_queued_s + idle * part))
            self._t_mark = max(t, self._t_mark or t)
            self._in_flight += running
            self._waiting += queued
            self._max_concurrency = max(self._max_concurrency, self._in_flight)

    def _running(self, delta: int, t: float) -> None:
        self._change(t, running=delta)

    def _queued(self, delta: int, t: float) -> None:
        self._change(t, queued=delta)

    def _call(self, model, n_tokens: int, seed: int) -> dict:
        """On a pool thread: the call leaves the queue and starts in one step."""
        t0 = time.time()
        self._change(t0, running=+1, queued=-1)
        try:
            out = model.decide(n_tokens, seed)
        finally:
            t1 = time.time()
            self._running(-1, t1)
            with self._lock:
                self._calls += 1
            self.book(t0, t1)
        return {**out, "t_start": t0, "t_end": t1}  # the busy interval as booked (G-e)

    async def decide(self, req: DecideRequest) -> dict:
        model = self.models.get(req.model)
        if model is None:
            raise HTTPException(404, f"unknown model {req.model!r}")
        if req.n_tokens < 1:
            raise HTTPException(422, "n_tokens must be >= 1")
        self._queued(+1, time.time())
        fut = asyncio.get_running_loop().run_in_executor(self._pool, self._call, model, req.n_tokens, req.seed)
        return await asyncio.shield(fut)  # a cancelled request still runs and books: the queue count stays exact

    def metrics(self) -> dict:
        with self._lock:
            return {
                "p": self.p, "epoch_s": self.epoch_s, "epoch_t0": self.epoch_t0,
                "in_flight": self._in_flight,
                "max_concurrency": self._max_concurrency,
                "calls": self._calls,
                "models": {n: m.sha256 for n, m in self.models.items()},
                "epochs": [{"k": k, "capacity_thread_s": a.capacity_thread_s,
                            "busy_s": a.busy_s, "idle_queued_s": a.idle_queued_s}
                           for k, a in self._epochs.items()],
            }

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="nps-inference")
        app.post("/v1/decide")(self.decide)
        app.get("/metrics")(self.metrics)
        app.get("/health")(lambda: {"status": "ok", "p": self.p})
        return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default=os.environ.get("INFERENCE_MODELS",
                                                       "deploy/models.yaml"))
    ap.add_argument("--p", type=int, default=int(os.environ.get("INFERENCE_P", "1")),
                    help="pool size P (the bench's P*), or $INFERENCE_P")
    ap.add_argument("--epoch-s", type=float,
                    default=float(os.environ.get("EPOCH_S", "2.0")))
    ap.add_argument("--epoch-t0", type=float,
                    default=float(os.environ.get("EPOCH_T0", "0.0")))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    import uvicorn

    args = parse_args(argv)
    cfg = load_models_yaml(args.models)
    if not cfg.models:
        raise SystemExit(f"{args.models}: no models to serve")
    models = {name: OnnxModel(spec) for name, spec in cfg.models.items()}
    server = InferenceServer(models, p=args.p, epoch_s=args.epoch_s,
                             epoch_t0=args.epoch_t0)
    uvicorn.run(server.app, host=args.host, port=args.port, log_level="warning",
                timeout_keep_alive=SERVER_KEEP_ALIVE_S)


if __name__ == "__main__":
    main()
