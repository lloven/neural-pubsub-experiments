"""The worker's client side of the inference seam.

Model stages go to the VM's inference server as ``decide`` calls sized by
input tokens, n_tokens = ceil(demand x tokens_per_demand); market
``data_collect`` stages run ``light``; DU stages run ``device``. The expected
service time of a model stage is the bench's service curve at the stage's own
size, and endpoint mode refuses to start without that curve.
"""

from __future__ import annotations

import asyncio
import csv
import json
import math

import httpx
import pytest

from src.inference.server import ModelSpec, ModelsConfig
from src.worker import backends
from src.worker.worker import StageAssignment, Worker, WorkerConfig

SHA = "a" * 64
MODEL_STAGE_TYPES = ("preprocess", "feature_extract", "predict", "fuse",
                     "detect", "aggregate", "report")
MARKET_TIERS = ("CU", "near-RT-RIC", "non-RT-RIC", "SMO")


def _curve() -> backends.ServiceCurve:
    # 1 s per 256 tokens, i.e. 1 s per demand unit at tokens_per_demand 256
    return backends.ServiceCurve({"enc": [(256, 1.0), (512, 2.0)]})


def _models() -> ModelsConfig:
    return ModelsConfig(
        models={"enc": ModelSpec(name="enc", path="enc.onnx", sha256=SHA)},
        stage_types={st: "enc" for st in MODEL_STAGE_TYPES})


def _cfg(**kw) -> WorkerConfig:
    base = dict(node_id="w0", domain_id="d1", slice_id="edge", capacity=1.0,
                broker_url="http://broker:8080", compute_backend="endpoint",
                inference_endpoint="http://127.0.0.1:18080",
                service_curve=_curve(),
                inference_models=_models())
    base.update(kw)
    return WorkerConfig(**base)


def _stage(stage_type="predict", demand=0.4, sid="s1", tier="near-RT-RIC"):
    return StageAssignment(pipeline_id="p1", stage_id=sid, stage_type=stage_type,
                           computational_demand=demand, metadata={"tier": tier})


def _decide_server(seen: list, sha: str = SHA, **extra) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        return httpx.Response(200, json={
            "label": 1, "probs": [0.2, 0.8], "n_tokens": body["n_tokens"],
            "model_sha256": sha, "service_ms": 3.0, "t_start": 100.0, "t_end": 100.004, **extra})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_model_stage_types_route_to_endpoint():
    for tier in MARKET_TIERS:
        for st in MODEL_STAGE_TYPES:
            assert backends.backend_for(st, tier) == "endpoint", (st, tier)
    # DU stages run on the device, whatever their type
    for st in ("data_collect",) + MODEL_STAGE_TYPES:
        assert backends.backend_for(st, "DU") == "device"


def test_decide_call_is_sized_by_tokens_and_carries_the_sha():
    seen: list = []
    cfg = _cfg(inference_tokens_per_demand=100.0)

    async def main():
        async with _decide_server(seen) as client:
            return await backends.run(_stage(demand=0.37), cfg, client)

    res = asyncio.run(main())
    ((path, body),) = seen
    assert path == "/v1/decide"
    assert body["model"] == "enc"
    assert body["n_tokens"] == math.ceil(0.37 * 100.0) == 37
    assert isinstance(body["seed"], int)
    assert res.backend == "endpoint" and res.model_sha256 == SHA

    # the seed is a function of the stage, so a rerun sends the same inputs
    seen2: list = []

    async def again():
        async with _decide_server(seen2) as client:
            await backends.run(_stage(demand=0.37), cfg, client)

    asyncio.run(again())
    assert seen2[0][1]["seed"] == body["seed"]


def test_decide_rejects_a_sha_that_differs_from_the_pin():
    async def main():
        async with _decide_server([], sha="b" * 64) as client:
            await backends.run(_stage(), _cfg(), client)

    with pytest.raises(RuntimeError, match="sha256"):
        asyncio.run(main())


def test_a_sampled_servers_backend_is_recorded_as_sampled_whatever_its_sha():
    """The scale-out's sampled-sleep server answers with the pinned sha256 and ``backend: sampled``: the stage is
    recorded as sampled (the real-inference gate V-7 fails it), never as an endpoint call."""
    async def main():
        async with _decide_server([], backend="sampled") as client:
            return await backends.run(_stage(), _cfg(), client)

    res = asyncio.run(main())
    assert res.backend == "sampled" and res.model_sha256 == SHA
    w = Worker(_cfg())
    w._http_client = _decide_server([], backend="sampled")

    async def stage():
        out = await w._run_stage(_stage())
        await w._http_client.aclose()
        return out

    assert asyncio.run(stage()).compute_backend == "sampled"


def test_completions_path_is_kept():
    seen: list = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"choices": [{"text": "ok"}]})

    cfg = _cfg(inference_api="completions", inference_model="m",
               inference_tokens_per_demand=10.0)

    async def main():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await backends.run(_stage(demand=0.5), cfg, c)

    res = asyncio.run(main())
    assert seen[0][0] == "/v1/completions"
    assert seen[0][1]["max_tokens"] == 5
    assert res.backend == "endpoint" and res.model_sha256 == ""


def test_data_collect_runs_light(monkeypatch):
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    assert backends.backend_for("data_collect", "CU") == "light"
    cfg = _cfg(light_ms_per_demand=100.0)
    # no client: a light stage must never touch the inference server
    res = asyncio.run(backends.run(_stage("data_collect", 0.3, tier="CU"), cfg, None))
    assert slept == [pytest.approx(0.03)]
    assert res.backend == "light" and res.model_sha256 == ""


def test_backend_recorded_per_stage():
    seen: list = []
    w = Worker(_cfg())
    w._http_client = _decide_server(seen)
    stages = [_stage("data_collect", 0.1, "du_raw", "DU"),
              _stage("preprocess", 0.1, "du_denoise", "DU"),
              _stage("data_collect", 0.1, "cu_collect", "CU"),
              _stage("predict", 0.4, "ric_predict", "near-RT-RIC")]

    async def main():
        out = []
        for st in stages:
            out.append(await w.execute_stage(st))
        await w._http_client.aclose()
        return out

    from unittest.mock import AsyncMock, patch
    with patch.object(Worker, "_report_result", new=AsyncMock()):
        results = asyncio.run(main())
    got = {r.stage_id: (r.compute_backend, r.model_sha256, r.success)
           for r in results}
    assert got == {"du_raw": ("device", "", True),
                   "du_denoise": ("device", "", True),
                   "cu_collect": ("light", "", True),
                   "ric_predict": ("endpoint", SHA, True)}
    assert [p for p, _ in seen] == ["/v1/decide"]      # only the model stage


def test_model_sha256_reaches_the_report_and_the_csv(tmp_path):
    from src.broker.models import StageResultRequest
    from src.measurement.harness import MetricsCollector, TimestampRecord

    w = Worker(_cfg())
    captured = {}

    class _Client:
        async def post(self, url, json, timeout):
            captured.update(json)
            return httpx.Response(200, request=httpx.Request("POST", url))

    w._http_client = _Client()
    from src.worker.worker import StageResult
    result = StageResult(pipeline_id="p1", stage_id="ric_predict", node_id="w0",
                         start_time=1.0, end_time=2.0, processing_time_ms=1.0,
                         compute_backend="endpoint", model_sha256=SHA)
    asyncio.run(w._report_result(result))
    assert captured["model_sha256"] == SHA
    req = StageResultRequest(**captured)
    assert req.model_sha256 == SHA
    assert StageResultRequest(pipeline_id="p", stage_id="s", node_id="n",
                              start_time=0, end_time=0,
                              processing_time_ms=0).model_sha256 == ""

    async def scenario():
        h = MetricsCollector()
        for ev, meta in (("created", {"pipeline_type": "cqi_chain"}),
                         ("stage_result_received",
                          {"compute_backend": "endpoint", "model_sha256": SHA})):
            await h.record(TimestampRecord(
                pipeline_id="p1", stage_id="ric_predict", event=ev,
                timestamp=1.0, node_id="w0", metadata=meta))
        await h.complete_pipeline("p1", success=True)
        await h.export_csv(str(tmp_path / "out.csv"))

    asyncio.run(scenario())
    (row,) = list(csv.DictReader(open(tmp_path / "out.csv")))
    assert row["backend_ric_predict"] == "endpoint"
    assert row["model_sha256_ric_predict"] == SHA


def test_endpoint_without_service_curve_fails_loudly():
    with pytest.raises(ValueError, match="service curve"):
        _cfg(service_curve=None)
    # the seam itself refuses too, for a config built around the check
    cfg = _cfg()
    object.__setattr__(cfg, "service_curve", None)
    with pytest.raises(RuntimeError, match="service curve"):
        backends.expected_service_s(_stage(), cfg)
    # the sleep backend never needs one
    assert _cfg(compute_backend="sleep", inference_endpoint="",
                service_curve=None).service_curve is None


def test_expected_service_time_is_the_curve_at_the_stage_size():
    cfg = _cfg(inference_tokens_per_demand=256.0)
    # 0.5 demand -> 128 tokens -> extrapolated on the first segment: 0.5 s
    assert backends.expected_service_s(_stage(demand=0.5), cfg) == pytest.approx(0.5)
    # 1.5 demand -> 384 tokens -> interpolated: 1.5 s
    assert backends.expected_service_s(_stage(demand=1.5), cfg) == pytest.approx(1.5)
    # beyond the last point, the last segment's slope continues
    assert backends.expected_service_s(_stage(demand=4.0), cfg) == pytest.approx(4.0)
    with pytest.raises(RuntimeError, match="no service curve for model"):
        backends.ServiceCurve({"other": [(256, 1.0)]}).mean_s("enc", 10)


def test_single_point_curve_scales_proportionally():
    assert backends.ServiceCurve({"m": [(100, 0.2)]}).mean_s("m", 50) == \
        pytest.approx(0.1)


def test_service_curve_loads_from_the_bench_file(tmp_path):
    doc = {"schema": backends.CURVE_SCHEMA, "vm": "vm1", "p_star": 2,
           "curve": [{"model": "enc", "n_tokens": 512, "concurrency": 2,
                      "mean_ms": 2000.0},
                     {"model": "enc", "n_tokens": 256, "concurrency": 2,
                      "mean_ms": 1000.0}]}
    p = tmp_path / "vm1.json"
    p.write_text(json.dumps(doc))
    curve = backends.load_service_curve(p)
    assert curve.mean_s("enc", 384) == pytest.approx(1.5)
    with pytest.raises(FileNotFoundError):
        backends.load_service_curve(tmp_path / "missing.json")
    p.write_text(json.dumps({**doc, "schema": "other"}))
    with pytest.raises(ValueError, match="schema"):
        backends.load_service_curve(p)


def test_cli_loads_model_map_and_curve(tmp_path, monkeypatch):
    import sys
    from src.worker.worker import _parse_args, config_from_args
    (tmp_path / "models.yaml").write_text(
        f"schema: nps.models/1\nmodels:\n  enc: {{path: enc.onnx, sha256: {SHA}}}\n"
        "stage_types: {predict: enc}\n")
    (tmp_path / "vm1.json").write_text(json.dumps(
        {"schema": backends.CURVE_SCHEMA, "vm": "vm1", "p_star": 1,
         "curve": [{"model": "enc", "n_tokens": 256, "concurrency": 1,
                    "mean_ms": 1000.0}]}))
    env = {"WORKER_COMPUTE_BACKEND": "endpoint",
           "WORKER_INFERENCE_ENDPOINT": "http://127.0.0.1:18080",
           "WORKER_INFERENCE_API": "decide",
           "WORKER_INFERENCE_MODEL_MAP": str(tmp_path / "models.yaml"),
           "WORKER_INFERENCE_SERVICE_CURVE": str(tmp_path / "vm1.json")}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", ["worker", "--node-id", "w0", "--domain",
                                      "d1", "--slice", "s", "--broker-url",
                                      "http://b:8080"])
    cfg = config_from_args(_parse_args())
    assert cfg.inference_models.sha256_for("predict") == SHA
    assert cfg.service_curve.mean_s("enc", 256) == pytest.approx(1.0)
    # endpoint mode with the curve variable unset fails at start-up
    monkeypatch.delenv("WORKER_INFERENCE_SERVICE_CURVE")
    with pytest.raises(ValueError, match="service curve"):
        config_from_args(_parse_args())


def test_server_service_ms_reaches_the_report():
    """V4c item 4: the server's own service time travels with the result, so the v2 stage CSV can split the
    worker-measured call into service and queue (limiter wait plus loopback HTTP)."""
    from src.broker.models import StageResultRequest

    seen: list = []
    w = Worker(_cfg())
    w._http_client = _decide_server(seen)
    captured = []

    async def report(self, result, *, result_url=""):
        captured.append(result)

    from unittest.mock import patch
    with patch.object(Worker, "_report_result", new=report):
        model = asyncio.run(w.execute_stage(_stage()))
        light = asyncio.run(w.execute_stage(_stage("data_collect", 0.01, "cu_collect", "CU")))
    assert model.server_ms == 3.0 and light.server_ms is None

    sent = {}

    class _Client:
        async def post(self, url, json, timeout):
            sent.update(json)
            return httpx.Response(200, request=httpx.Request("POST", url))

    w._http_client = _Client()
    asyncio.run(w._report_result(model))
    assert sent["server_ms"] == 3.0 and StageResultRequest(**sent).server_ms == 3.0


def test_server_busy_interval_reaches_the_report():
    """G-e: the server's [t_start, t_end] of a model stage travels with the result as server_t0, server_t1."""
    from unittest.mock import patch

    from src.broker.models import StageResultRequest

    w = Worker(_cfg())
    w._http_client = _decide_server([])

    async def report(self, result, *, result_url=""):
        pass

    with patch.object(Worker, "_report_result", new=report):
        model = asyncio.run(w.execute_stage(_stage()))
        light = asyncio.run(w.execute_stage(_stage("data_collect", 0.01, "cu_collect", "CU")))
    assert (model.server_t0, model.server_t1) == (100.0, 100.004)
    assert (light.server_t0, light.server_t1) == (None, None)
    sent = {}

    class _Client:
        async def post(self, url, json, timeout):
            sent.update(json)
            return httpx.Response(200, request=httpx.Request("POST", url))

    w._http_client = _Client()
    asyncio.run(w._report_result(model))
    req = StageResultRequest(**sent)
    assert (req.server_t0, req.server_t1) == (100.0, 100.004)
