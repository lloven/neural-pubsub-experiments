"""Emulated inference server for the scale-out (O1): sampled sleeps behind the real server's pool and accounts.

Each emulated VM runs ``src.inference.server.InferenceServer`` with P* pool threads, as on the testbed, but its
models sleep a service time drawn from an empirical sampler instead of running ONNX, so emulated nodes on one
host consume no CPU for service (F-9 evaluation note) while queueing at the pool, the epoch accounts and the
``/v1/decide`` contract stay those of the real server. Workers run their ordinary endpoint backend against it.

The sampler is fitted to a bench file (``nps.service-curve/1``, written by ``scripts.calibrate_inference``): per
curve row (model, n_tokens) a lognormal with the row's median and p95; between measured lengths the median follows
the piecewise-linear curve of medians and sigma is the nearest row's. A call's draw is a function of its seed (the
worker sends one per stage), so a rerun sleeps the same times. Every emulated run is labelled emulated.

    python -m scripts.scaleout.sampler --bench deploy/capacity/vm3.json --models deploy/models.yaml --p 2
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from src.worker.backends import CURVE_SCHEMA, ServiceCurve
from src.market.defaults import SERVER_KEEP_ALIVE_S

Z95 = 1.6448536269514722


class ServiceSampler:
    def __init__(self, rows: list[dict]) -> None:
        pts: dict[str, list] = {}
        self._sigma: dict[str, list[tuple[int, float]]] = {}
        for r in rows:
            med, p95 = float(r["median_ms"]) / 1000, float(r["p95_ms"]) / 1000
            pts.setdefault(r["model"], []).append((int(r["n_tokens"]), med))
            sigma = math.log(p95 / med) / Z95 if med > 0 and p95 > med else 0.0
            self._sigma.setdefault(r["model"], []).append((int(r["n_tokens"]), sigma))
        self._median = ServiceCurve(pts)

    @classmethod
    def from_bench(cls, path) -> "ServiceSampler":
        doc = json.loads(Path(path).read_text())
        if doc.get("schema") != CURVE_SCHEMA:
            raise ValueError(f"{path}: schema must be {CURVE_SCHEMA!r}")
        return cls(doc["curve"])

    def draw_s(self, model: str, n_tokens: int, seed: int) -> float:
        sigma = min(self._sigma[model], key=lambda p: abs(p[0] - n_tokens))[1]
        z = np.random.default_rng(seed).standard_normal()
        return self._median.mean_s(model, n_tokens) * math.exp(sigma * z)


class SampledModel:
    """``OnnxModel``'s interface: ``decide`` sleeps the sampled time on the calling pool thread."""

    def __init__(self, name: str, sampler: ServiceSampler, sha256: str) -> None:
        self.name, self.sampler, self.sha256 = name, sampler, sha256

    def decide(self, n_tokens: int, seed: int) -> dict:
        s = self.sampler.draw_s(self.name, n_tokens, seed)
        time.sleep(s)
        return {"label": 0, "probs": [1.0], "n_tokens": n_tokens, "model_sha256": self.sha256,
                "service_ms": s * 1000.0, "backend": "sampled"}  # a sampled sleep: V-7 never passes it as inference


def main(argv=None) -> None:
    import os

    import uvicorn

    from src.inference.server import InferenceServer, load_models_yaml

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", required=True, help="this VM's capacity file (the sampler's source)")
    ap.add_argument("--models", required=True)
    ap.add_argument("--p", type=int, required=True, help="pool size P*")
    ap.add_argument("--epoch-s", type=float, default=float(os.environ.get("EPOCH_S", "2.0")))
    ap.add_argument("--epoch-t0", type=float, default=float(os.environ.get("EPOCH_T0", "0.0")))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    a = ap.parse_args(argv)
    sampler = ServiceSampler.from_bench(a.bench)
    models = {n: SampledModel(n, sampler, m.sha256) for n, m in load_models_yaml(a.models).models.items()}
    server = InferenceServer(models, p=a.p, epoch_s=a.epoch_s, epoch_t0=a.epoch_t0)
    uvicorn.run(server.app, host=a.host, port=a.port, log_level="warning",
                timeout_keep_alive=SERVER_KEEP_ALIVE_S)


if __name__ == "__main__":
    main()
