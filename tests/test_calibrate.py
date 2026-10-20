"""The inference bench: ranks candidate models and writes the per-VM service
curve file (mean, median, p95 and CV per model, token count and concurrency,
plus P*) that workers read for expected service times."""

from __future__ import annotations

import asyncio
import json

import pytest

from scripts import calibrate_inference as cal
from src.worker import backends

ROW_KEYS = {"model", "n_tokens", "concurrency", "n", "mean_ms", "median_ms",
            "p95_ms", "cv"}


def test_summary_statistics():
    s = cal.summarize([1.0, 2.0, 3.0, 4.0, 10.0])
    assert s["n"] == 5
    assert s["mean_ms"] == pytest.approx(4.0)
    assert s["median_ms"] == pytest.approx(3.0)
    assert s["p95_ms"] == pytest.approx(8.8)
    assert s["cv"] == pytest.approx(12.5 ** 0.5 / 4.0)   # sample sd / mean


def test_p_star_is_the_largest_concurrency_within_the_departure():
    rows = [{"concurrency": 1, "mean_ms": 10.0}, {"concurrency": 2, "mean_ms": 11.0},
            {"concurrency": 4, "mean_ms": 12.0}, {"concurrency": 8, "mean_ms": 25.0}]
    assert cal.choose_p_star(rows, departure=0.2) == 4
    assert cal.choose_p_star(rows, departure=0.05) == 1


def test_ranking_by_median_then_file_size():
    medians = {"a": 10.0, "b": 8.0, "c": 8.0}
    sizes = {"a": 1, "b": 300, "c": 200}
    assert cal.rank(medians, sizes) == ["c", "b", "a"]


def test_curve_file_schema(tmp_path):
    from httpx import ASGITransport, AsyncClient
    pytest.importorskip("onnxruntime", reason="the bench runs the real server")
    pytest.importorskip("onnx", reason="the tiny model fixture needs onnx")
    from src.inference.server import InferenceServer, OnnxModel
    from tests.test_inference_server import build_tiny_encoder, tiny_spec

    spec, sha = tiny_spec(tmp_path)
    other = tmp_path / "other.onnx"
    other_sha = build_tiny_encoder(other, seed=1)
    from dataclasses import replace
    models = {"tiny": OnnxModel(spec),
              "other": OnnxModel(replace(spec, name="other", path=str(other),
                                         sha256=other_sha))}
    server = InferenceServer(models, p=4)

    async def main():
        async with AsyncClient(transport=ASGITransport(app=server.app),
                               base_url="http://test") as c:
            return await cal.calibrate(
                c, vm="vm1", candidates={"tiny": 100, "other": 200},
                reference_n_tokens=64, lengths=[32, 64, 128],
                concurrency=[1, 2, 4], calls=3, cpuset="0")

    doc = asyncio.run(main())
    cal.validate_curve(doc)
    assert doc["schema"] == backends.CURVE_SCHEMA and doc["vm"] == "vm1"
    assert doc["models"] == {"tiny": {"sha256": sha, "file_bytes": 100},
                             "other": {"sha256": other_sha, "file_bytes": 200}}
    assert sorted(doc["ranking"]) == ["other", "tiny"]
    assert doc["p_star"] in (1, 2, 4)
    # concurrency sweep: every candidate at every level, at the reference length
    assert {(r["model"], r["concurrency"]) for r in doc["concurrency"]} == {
        (m, c) for m in ("tiny", "other") for c in (1, 2, 4)}
    assert all(r["n_tokens"] == 64 for r in doc["concurrency"])
    # curve: the chosen model at three lengths, at P*
    chosen = doc["ranking"][0]
    assert [(r["model"], r["n_tokens"]) for r in doc["curve"]] == [
        (chosen, n) for n in (32, 64, 128)]
    assert all(r["concurrency"] == doc["p_star"] for r in doc["curve"])
    for r in doc["concurrency"] + doc["curve"]:
        assert set(r) == ROW_KEYS

    # the worker reads what the bench writes
    path = tmp_path / "vm1.json"
    cal.write_curve(doc, path)
    curve = backends.load_service_curve(path)
    assert curve.mean_s(chosen, 64) > 0.0

    with pytest.raises(ValueError, match="p_star"):
        cal.validate_curve({**doc, "p_star": 0})
    with pytest.raises(ValueError, match="mean_ms"):
        bad = json.loads(json.dumps(doc))
        del bad["curve"][0]["mean_ms"]
        cal.validate_curve(bad)
