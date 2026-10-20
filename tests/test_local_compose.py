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


def _broker_domain(spec):
    from src.broker.domain_broker import domain_of_vm
    from src.market.routes import load_topology
    return domain_of_vm(load_topology(ROOT / "deploy" / "topology.yaml"), _arg(spec, "vm"))


LOCAL_CAP = ROOT / "deploy" / "local" / "capacity"


def test_local_v2_compose_has_three_domains_and_inference():
    from src.inference.server import load_models_yaml
    from src.market import routes
    s = _services()
    brokers = {_broker_domain(v): k for k, v in s.items() if k.startswith("broker-")}
    assert set(brokers) == {"E1", "E2", "C"}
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


def test_local_v2_brokers_run_the_domain_broker_cli_with_the_service_names():
    """12-PLAN V4c next (stream B): each compose broker is ``python -m src.broker.domain_broker --vm vmN`` with
    ``--address vm1=broker-e1 vm2=broker-e2 vm3=broker-c``, the local capacity fixtures and the tiny model."""
    import os

    from src.broker import domain_broker as db
    s = _services()
    names = {"vm1": "broker-e1", "vm2": "broker-e2", "vm3": "broker-c"}
    for name, spec in ((k, v) for k, v in s.items() if k.startswith("broker-")):
        ep = spec["entrypoint"]
        assert ep[:3] == ["python3", "-m", "src.broker.domain_broker"], name
        i = ep.index("--address")
        assert ep[i + 1:i + 4] == [f"{vm}={n}" for vm, n in names.items()]
        env = {k: v.split(":-", 1)[1].rstrip("}") if v.startswith("${") else v for k, v in _env(spec).items()}
        cwd = os.getcwd()
        try:
            os.chdir(ROOT)  # the container's /app
            cfg, port, _ = db.config_from_args([a.replace("${RUN_ID:-local}", "local") for a in ep[3:]],
                                               {**env, "EPOCH_T0": "0"})
        finally:
            os.chdir(cwd)
        assert names[_arg(spec, "vm")] == name and port == 8080
        assert cfg.self_url == f"http://{name}:8080"
        assert set(cfg.peers.values()) == {f"http://{n}:8080" for n in names.values() if n != name}
        assert _arg(spec, "capacity-dir") == "deploy/local/capacity"
        assert _arg(spec, "run-dir") == "/results/local-v2/${RUN_ID:-local}"
        for k in ("WORKER_INFERENCE_TOKENS_PER_DEMAND", "WORKER_LIGHT_MS_PER_DEMAND"):  # the workers' knobs, one value
            assert _env(spec)[k] == _env(s["vm1-worker-0"])[k], k
    for k, v in s.items():
        if "-worker-" in k:
            vm = k.split("-worker-")[0]
            assert _env(v)["WORKER_INFERENCE_SERVICE_CURVE"] == f"deploy/local/capacity/{vm}.json", k


def test_local_capacity_fixtures_are_marked_local_and_valid():
    """Laptop fixtures (measured against the tiny model), never the VMs' bench files (rsync excludes them)."""
    import json

    from scripts.calibrate_inference import validate_curve
    s = _services()
    for vm in ("vm1", "vm2", "vm3", "vm4"):
        doc = json.loads((LOCAL_CAP / f"{vm}.json").read_text())
        validate_curve(doc)
        assert doc["vm"] == vm and "laptop" in doc["local_fixture"]
        assert 1 <= doc["n_w"] <= sum(k.startswith(f"{vm}-worker-") for k in s), vm
    assert not (ROOT / "deploy" / "capacity").exists() or not any(
        "local_fixture" in p.read_text() for p in (ROOT / "deploy" / "capacity").glob("*.json"))
