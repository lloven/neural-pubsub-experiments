"""The laptop export step's last stage: dynamic int8 quantization plus the
sha256 file that ``deploy/models.yaml`` pins."""

from __future__ import annotations

import hashlib

import pytest


def test_quantize_writes_model_and_sha(tmp_path):
    pytest.importorskip("onnxruntime.quantization",
                        reason="quantization needs onnxruntime")
    pytest.importorskip("onnx", reason="the tiny model fixture needs onnx")
    from scripts.export_onnx_int8 import quantize_and_hash
    from tests.test_inference_server import build_tiny_encoder

    fp32 = tmp_path / "m.fp32.onnx"
    build_tiny_encoder(fp32)
    out = tmp_path / "m.int8.onnx"
    sha = quantize_and_hash(fp32, out)
    assert sha == hashlib.sha256(out.read_bytes()).hexdigest()
    assert (tmp_path / "m.int8.onnx.sha256").read_text().split()[0] == sha
