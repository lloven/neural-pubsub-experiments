"""V14: the local v2 compose (rungs 1 to 5 on one host): brokers E1, E2 and C,
C over two worker groups, one inference server with a tiny ONNX model that is
in the repo (no download), no tc agent."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "deploy" / "docker-compose.local-v2.yaml"


def _services():
    return yaml.safe_load(LOCAL.read_text())["services"]


def _env(spec):
    return dict(e.split("=", 1) for e in spec.get("environment") or [])


def _arg(spec, flag):
    return next(a.split("=", 1)[1] for a in spec["entrypoint"] if a.startswith(f"--{flag}="))


def test_local_v2_compose_has_three_domains_and_inference():
    from src.inference.server import load_models_yaml
    from src.market import routes
    s = _services()
    brokers = {_arg(v, "domain"): k for k, v in s.items() if k.startswith("broker-")}
    assert set(brokers) == {"E1", "E2", "C"}
    assert {d: _env(s[n])["CLEARER"] for d, n in brokers.items()} == {
        "E1": "false", "E2": "false", "C": "true"}
    groups = {k.split("-worker-")[0] for k in s if "-worker-" in k}
    assert groups == {"vm1", "vm2", "vm3", "vm4"}
    [inf] = [k for k in s if k == "inference"]
    models = ROOT / "deploy" / _env(s[inf])["INFERENCE_MODELS"].removeprefix("deploy/")
    cfg = load_models_yaml(models)
    for spec in cfg.models.values():
        path = Path(spec.path)
        assert path.stat().st_size < 100_000, "a tiny model, nothing large"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec.sha256
    types = {routes.TEMPLATES[t]().get_stage(x).stage_type
             for t in routes.TEMPLATES for x in routes.TEMPLATES[t]().stages}
    assert set(cfg.stage_types) == types - {"data_collect"}
    for k, v in s.items():
        if "-worker-" in k:
            e = _env(v)
            assert e["WORKER_COMPUTE_BACKEND"] == "endpoint"
            assert e["WORKER_INFERENCE_ENDPOINT"] == "http://inference:18080"
            assert e["WORKER_INFERENCE_MODEL_MAP"].endswith("local/models.yaml")
    text = LOCAL.read_text()
    assert "tc_agent" not in text and "8092" not in text, "no tc agent locally"
    assert not any(v.get("cap_add") for v in s.values())


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI not installed")
def test_local_v2_compose_renders():
    r = subprocess.run(["docker", "compose", "-f", str(LOCAL), "config", "-q"],
                       capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert r.returncode == 0, r.stderr
