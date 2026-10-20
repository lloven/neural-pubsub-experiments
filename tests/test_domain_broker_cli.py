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


VM_OF = {"E1": "vm1", "E2": "vm2", "C": "vm3"}


def _argv(d, domain="E1", **extra):
    argv = ["--vm", VM_OF[domain], "--port", "8085",
            "--topology", str(ROOT / "deploy" / "topology.yaml"), "--capacity-dir", str(d / "capacity"),
            "--models", str(d / "models.yaml")]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", v]
    return argv


# the VM env file's addresses (VMn_IP) and port; its PEER_URL_n list (which names vm4) is not read
ENV = {"VM1_IP": "10.0.0.35", "VM2_IP": "10.0.0.50", "VM3_IP": "10.0.0.51", "VM4_IP": "10.0.0.52",
       "BROKER_PORT": "8080", "PEER_URL_3": "http://10.0.0.52:8080", "EPOCH_T0": "1700000000.5", "EPOCH_S": "1.5", "ALLOCATOR": "exact", "GOVERNANCE": "off",
       "WORKER_INFERENCE_TOKENS_PER_DEMAND": "64", "WORKER_LIGHT_MS_PER_DEMAND": "20"}


def test_config_from_deploy_files_and_env(tmp_path):
    d = _deploy(tmp_path)
    cfg, port, host = db.config_from_args(_argv(d, run_dir=str(tmp_path / "run"), run_id="r7"), ENV)
    assert (cfg.domain, cfg.role, port, host, cfg.self_url) == ("E1", "edge", 8085, "0.0.0.0",
                                                                "http://10.0.0.35:8085")
    # peers from deploy/topology.yaml: the other domains' broker VMs (vm4 runs workers only, never a peer)
    assert cfg.peers == {"E2": "http://10.0.0.50:8080", "C": "http://10.0.0.51:8080"}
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


def test_config_refuses_missing_address_non_broker_vm_and_missing_t0(tmp_path):
    d = _deploy(tmp_path)
    with pytest.raises(SystemExit):
        db.config_from_args(_argv(d), {k: v for k, v in ENV.items() if k != "VM3_IP"})  # C's broker unaddressed
    with pytest.raises(SystemExit):
        db.config_from_args(["--vm", "vm4", *_argv(d)[2:]], ENV)  # no broker on vm4
    with pytest.raises(KeyError):
        db.config_from_args(_argv(d), {k: v for k, v in ENV.items() if k != "EPOCH_T0"})


def test_address_overrides_for_local_compose(tmp_path):
    d = _deploy(tmp_path)
    argv = _argv(d, domain="C") + ["--address", "vm1=broker-e1", "vm2=broker-e2", "vm3=broker-c"]
    cfg, _, _ = db.config_from_args(argv, {"EPOCH_T0": "0"})
    assert cfg.domain == "C" and cfg.self_url == "http://broker-c:8085"
    assert cfg.peers == {"E1": "http://broker-e1:8080", "E2": "http://broker-e2:8080"}


def test_main_serves_the_app_with_uvicorn(tmp_path, monkeypatch):
    d = _deploy(tmp_path)
    got = {}
    monkeypatch.setattr(db.uvicorn, "run", lambda app, **kw: got.update(app=app, **kw))
    db.main(_argv(d, domain="C"), ENV)
    assert got["port"] == 8085 and got["host"] == "0.0.0.0"
    assert got["app"].title == "DomainBroker [C]"


def test_address_may_carry_a_port_for_brokers_sharing_one_host(tmp_path):
    """The laptop smoke runs three brokers on 127.0.0.1, one port each (12-PLAN V4c next, stream B)."""
    d = _deploy(tmp_path)
    argv = _argv(d, domain="E2") + ["--address", "vm1=127.0.0.1:8080", "vm2=127.0.0.1:8081", "vm3=127.0.0.1:8082"]
    cfg, _, _ = db.config_from_args(argv, {"EPOCH_T0": "0"})
    assert cfg.self_url == "http://127.0.0.1:8081"
    assert cfg.peers == {"E1": "http://127.0.0.1:8080", "C": "http://127.0.0.1:8082"}


def test_cbba_and_hba_knobs_from_the_env(tmp_path):
    """V4c ruling (5): the runner's HBA seed and CBBA knobs reach every broker through the env."""
    from src.market.cbba import DEFAULT_MAX_ROUNDS
    d = _deploy(tmp_path)
    cfg, _, _ = db.config_from_args(_argv(d), ENV)
    assert (cfg.hba_seed, cfg.cbba_parallelism, cfg.cbba_max_rounds) == (0, 1.0, DEFAULT_MAX_ROUNDS)
    env = {**ENV, "HBA_SEED": "9", "CBBA_PARALLELISM": "2.5", "CBBA_MAX_ROUNDS": "40"}
    cfg, _, _ = db.config_from_args(_argv(d), env)
    assert (cfg.hba_seed, cfg.cbba_parallelism, cfg.cbba_max_rounds) == (9, 2.5, 40)


def test_offered_templates_from_the_cli_or_the_env(tmp_path):
    """V-5 (12-PLAN V15 ruling 1): the broker packs only the templates the run offers."""
    d = _deploy(tmp_path)
    cfg, _, _ = db.config_from_args(_argv(d), ENV)
    assert cfg.templates == tuple(TEMPLATES)  # default: every template
    cfg, _, _ = db.config_from_args(_argv(d, templates="cqi_chain"), ENV)
    assert cfg.templates == ("cqi_chain",)
    cfg, _, _ = db.config_from_args(_argv(d), {**ENV, "OFFERED_TEMPLATES": "cqi_chain,anomaly_sp"})
    assert cfg.templates == ("cqi_chain", "anomaly_sp") and cfg.resolved()["templates"] == ["cqi_chain", "anomaly_sp"]
    with pytest.raises(SystemExit):
        db.config_from_args(_argv(d, templates="nope"), ENV)


def test_posted_cap_and_onset_from_the_cli_or_the_env(tmp_path):
    """The posted arm's price cap g_max and congestion onset (12-PLAN V5 ruling 2: tuned on tuning seeds)."""
    from src.market.pricing import DEFAULT_MAX_FACTOR

    d = _deploy(tmp_path)
    cfg, _, _ = db.config_from_args(_argv(d), ENV)
    assert (cfg.max_factor, cfg.onset) == (DEFAULT_MAX_FACTOR, 0.0)
    cfg, _, _ = db.config_from_args(_argv(d, max_factor="20", onset="0.5"), ENV)
    assert (cfg.max_factor, cfg.onset) == (20.0, 0.5)
    cfg, _, _ = db.config_from_args(_argv(d), {**ENV, "POSTED_CAP": "5", "POSTED_ONSET": "0.5"})
    assert (cfg.max_factor, cfg.onset) == (5.0, 0.5) and cfg.resolved()["max_factor"] == 5.0
    for bad in ({"onset": "1.0"}, {"max_factor": "0.5"}):
        with pytest.raises(SystemExit):
            db.config_from_args(_argv(d, **bad), ENV)
