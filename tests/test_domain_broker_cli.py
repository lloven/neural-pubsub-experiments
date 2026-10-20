"""V4c item 1: ``python -m src.broker.domain_broker`` builds its DomainConfig from the deploy files and serves it."""

import json
import shutil
from pathlib import Path

import pytest

from src.broker import domain_broker as db
from src.market.export import stage_key
from src.market.routes import TEMPLATES, stage_class

ROOT = Path(__file__).resolve().parents[1]
P_STAR = {"vm1": 3, "vm2": 4, "vm3": 6, "vm4": 2}


def _deploy(tmp_path):
    cap = tmp_path / "capacity"
    cap.mkdir()
    for i, (vm, p) in enumerate(P_STAR.items()):
        rows = [{"model": "tiny", "n_tokens": 1, "mean_ms": 1.0 + i}, {"model": "tiny", "n_tokens": 1001,
                                                                         "mean_ms": 101.0 + i}]
        (cap / f"{vm}.json").write_text(json.dumps({"schema": "nps.service-curve/1", "vm": vm, "p_star": p,
                                                    "n_w": p, "curve": rows}))
    shutil.copy(ROOT / "deploy" / "local" / "models.yaml", tmp_path / "models.yaml")
    return tmp_path


def _argv(d, domain="E1", **extra):
    argv = ["--domain", domain, "--port", "8085", "--self-url", f"http://{domain.lower()}:8085",
            "--topology", str(ROOT / "deploy" / "topology.yaml"), "--capacity-dir", str(d / "capacity"),
            "--models", str(d / "models.yaml"),
            "--peers", *[f"{p}=http://{p.lower()}:8080" for p in ("E1", "E2", "C") if p != domain]]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", v]
    return argv


ENV = {"EPOCH_T0": "1700000000.5", "EPOCH_S": "1.5", "ALLOCATOR": "exact", "GOVERNANCE": "off",
       "WORKER_INFERENCE_TOKENS_PER_DEMAND": "64", "WORKER_LIGHT_MS_PER_DEMAND": "20"}


def test_config_from_deploy_files_and_env(tmp_path):
    d = _deploy(tmp_path)
    cfg, port, host = db.config_from_args(_argv(d, run_dir=str(tmp_path / "run"), run_id="r7"), ENV)
    assert (cfg.domain, cfg.role, port, host, cfg.self_url) == ("E1", "edge", 8085, "0.0.0.0", "http://e1:8085")
    assert cfg.peers == {"E2": "http://e2:8080", "C": "http://c:8080"}
    assert (cfg.clock.t0, cfg.clock.delta_s) == (1700000000.5, 1.5)
    assert cfg.capacity_s == pytest.approx({vm: p * 1.5 for vm, p in P_STAR.items()})  # C_v = P*_v x Delta
    assert cfg.flags.allocator == "exact" and cfg.flags.gov0
    assert cfg.tokens_per_demand == 64.0 and cfg.light_s_per_demand == pytest.approx(0.02)
    assert (cfg.run_dir, cfg.run_id) == (str(tmp_path / "run"), "r7")
    # s-hat for every VM of the topology (menus span domains), from each VM's bench curve.
    keys = {stage_key(s, 64.0) for f in TEMPLATES.values() for s in f().stages.values() if stage_class(s) == "model"}
    assert set(cfg.table) == set(P_STAR) and all(set(cfg.table[v]) == keys for v in P_STAR)
    k = next(iter(keys))
    assert cfg.table["vm3"][k] == pytest.approx((1.0 + 2 + 0.1 * (k[1] - 1)) / 1000)


def test_config_refuses_missing_peer_and_missing_t0(tmp_path):
    d = _deploy(tmp_path)
    argv = _argv(d)
    with pytest.raises(SystemExit):
        db.config_from_args(argv[:-1], ENV)  # C's URL missing
    with pytest.raises(KeyError):
        db.config_from_args(argv, {k: v for k, v in ENV.items() if k != "EPOCH_T0"})


def test_main_serves_the_app_with_uvicorn(tmp_path, monkeypatch):
    d = _deploy(tmp_path)
    got = {}
    monkeypatch.setattr(db.uvicorn, "run", lambda app, **kw: got.update(app=app, **kw))
    db.main(_argv(d, domain="C"), ENV)
    assert got["port"] == 8085 and got["host"] == "0.0.0.0"
    assert got["app"].title == "DomainBroker [C]"
