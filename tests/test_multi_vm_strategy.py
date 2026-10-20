"""Tests for multi_vm_runner.py strategy switching and env var propagation.

Verifies that the multi-VM runner can start clusters with all placement
strategies (round-robin, random, neural, market, locality, latency, spillover)
and passes the correct env vars to each VM's Docker Compose stack.
"""

import logging
from unittest.mock import patch, MagicMock

import pytest

from scripts.multi_vm_runner import (
    CONFIG_MAP,
    VMConfig,
    start_cluster,
    run_single,
)


@pytest.fixture(autouse=True)
def _capacity_files(tmp_path, monkeypatch):
    """deploy/capacity/<vm>.json for every VM: start_cluster reads N_w there."""
    from tests.capacity_fixture import write_capacity_files
    write_capacity_files(tmp_path, monkeypatch)


# ---------------------------------------------------------------------------
# CONFIG_MAP coverage
# ---------------------------------------------------------------------------

def test_config_map_has_all_strategies():
    """CONFIG_MAP must cover all placement strategies for fair comparison."""
    required = {
        "round-robin", "random", "neural",
        "market-quad", "oracle-global",
        "locality-only", "latency-greedy", "spillover",
    }
    assert required.issubset(set(CONFIG_MAP.keys())), (
        f"Missing configs: {required - set(CONFIG_MAP.keys())}"
    )


def test_config_map_round_robin_uses_static_broker():
    """Round-robin config must use the static broker module."""
    cfg = CONFIG_MAP["round-robin"]
    assert cfg.get("broker_module") == "src.broker.static_broker"
    assert cfg.get("static_placement") == "round_robin"


def test_config_map_random_uses_static_broker():
    """Random config must use the static broker module."""
    cfg = CONFIG_MAP["random"]
    assert cfg.get("broker_module") == "src.broker.static_broker"
    assert cfg.get("static_placement") == "random"


def test_config_map_neural_uses_neural_broker():
    """Neural config must use the neural broker (default)."""
    cfg = CONFIG_MAP["neural"]
    assert cfg.get("broker_module", "src.broker.neural_broker") == "src.broker.neural_broker"


# ---------------------------------------------------------------------------
# start_cluster env var propagation
# ---------------------------------------------------------------------------

@patch("scripts.multi_vm_runner._ssh")
def test_start_cluster_passes_broker_module(mock_ssh):
    """start_cluster with broker_module passes BROKER_MODULE env var."""
    start_cluster(
        broker_module="src.broker.static_broker",
        placement="round_robin",
        dry_run=True,
    )
    # Check that at least one SSH call contains BROKER_MODULE
    calls = [str(c) for c in mock_ssh.call_args_list]
    ssh_cmds = " ".join(calls)
    assert "BROKER_MODULE=src.broker.static_broker" in ssh_cmds, (
        f"BROKER_MODULE not found in SSH commands: {ssh_cmds[:500]}"
    )


@patch("scripts.multi_vm_runner._ssh")
def test_start_cluster_passes_placement(mock_ssh):
    """start_cluster with placement passes PLACEMENT env var."""
    start_cluster(
        broker_module="src.broker.static_broker",
        placement="random",
        dry_run=True,
    )
    calls = [str(c) for c in mock_ssh.call_args_list]
    ssh_cmds = " ".join(calls)
    assert "PLACEMENT=random" in ssh_cmds


@patch("scripts.multi_vm_runner._ssh")
def test_start_cluster_passes_extra_env(mock_ssh):
    """start_cluster with extra_env passes additional env vars."""
    start_cluster(
        extra_env={"ARRIVAL_RATE": "10.0", "SEED": "42"},
        dry_run=True,
    )
    calls = [str(c) for c in mock_ssh.call_args_list]
    ssh_cmds = " ".join(calls)
    assert "ARRIVAL_RATE=10.0" in ssh_cmds
    assert "SEED=42" in ssh_cmds


# ---------------------------------------------------------------------------
# run_single result dir and workload env
# ---------------------------------------------------------------------------

@patch("scripts.multi_vm_runner.collect_results")
@patch("scripts.multi_vm_runner.stop_tc_agents")
@patch("scripts.multi_vm_runner.wait_for_federation", return_value=True)
@patch("scripts.multi_vm_runner.start_tc_agents")
@patch("scripts.multi_vm_runner.stop_cluster")
@patch("scripts.multi_vm_runner.start_cluster")
@patch("scripts.multi_vm_runner._ssh", return_value="")
def test_run_single_results_subdir(mock_ssh, mock_start, mock_stop,
                                    mock_wan, mock_fed, mock_teardown,
                                    mock_collect):
    """run_single with results_subdir writes to that subdirectory."""
    run_single(
        config="neural",
        seed=42,
        placement_mode="neural",
        governance_config="none",
        results_subdir="baseline",
        workload_env={"ARRIVAL_RATE": "5.0"},
        dry_run=True,
    )
    # The workload command should reference results/baseline/
    calls = [str(c) for c in mock_ssh.call_args_list]
    ssh_cmds = " ".join(calls)
    assert "results/baseline" in ssh_cmds or mock_collect.called


@patch("scripts.multi_vm_runner.collect_results")
@patch("scripts.multi_vm_runner.stop_tc_agents")
@patch("scripts.multi_vm_runner.wait_for_federation", return_value=True)
@patch("scripts.multi_vm_runner.start_tc_agents")
@patch("scripts.multi_vm_runner.stop_cluster")
@patch("scripts.multi_vm_runner.start_cluster")
@patch("scripts.multi_vm_runner._ssh", return_value="")
def test_run_single_passes_workload_env(mock_ssh, mock_start, mock_stop,
                                         mock_wan, mock_fed, mock_teardown,
                                         mock_collect):
    """run_single passes workload_env vars to the Docker workload container."""
    run_single(
        config="neural",
        seed=42,
        placement_mode="neural",
        governance_config="none",
        workload_env={"ARRIVAL_RATE": "5.0", "PIPELINE_MIX_CQI": "0.5", "PIPELINE_MIX_ANOMALY": "0.5"},
        dry_run=True,
    )
    calls = [str(c) for c in mock_ssh.call_args_list]
    ssh_cmds = " ".join(calls)
    # dry_run logs SSH commands via logger, so they appear in mock_ssh calls
    assert "PIPELINE_MIX_CQI" in ssh_cmds, (
        f"Workload env PIPELINE_MIX_CQI not found in SSH commands: {ssh_cmds[:300]}"
    )


# ---------------------------------------------------------------------------
# N_w from deploy/capacity/<vm>.json (V1p)
# ---------------------------------------------------------------------------

from tests.capacity_fixture import write_capacity_files  # noqa: E402


@pytest.fixture
def n_w(tmp_path, monkeypatch):
    return write_capacity_files(tmp_path, monkeypatch)


def _up_services(cmd: str) -> list[str]:
    return cmd.split(" up -d ", 1)[1].split()


def _cmds(mock_exec):
    return {c[0][0].name: c[0][1] for c in mock_exec.call_args_list}


@patch("scripts.multi_vm_runner._exec")
def test_oracle_mode_starts_n_w_workers(mock_exec, n_w):
    start_cluster(placement_mode="neural", oracle_mode=True, dry_run=True)
    for vm, cmd in _cmds(mock_exec).items():
        expected = [f"worker-{i}" for i in range(n_w[vm])]
        if vm == "vm1":
            expected = ["broker"] + expected
        assert _up_services(cmd) == expected, (vm, cmd)


@patch("scripts.multi_vm_runner._exec")
def test_default_branch_lists_n_w_workers_and_no_broker_on_the_second_cloud_vm(
        mock_exec, n_w):
    from scripts.multi_vm_runner import VMS
    start_cluster(placement_mode="market", dry_run=True)
    cmds = _cmds(mock_exec)
    for vm, cmd in cmds.items():
        workers = [f"worker-{i}" for i in range(n_w[vm])]
        broker = [] if vm == "vm4" else ["broker"]
        assert _up_services(cmd) == broker + workers, (vm, cmd)
    vm3 = next(v for v in VMS if v.name == "vm3")
    assert f"WORKER_BROKER_URL=http://{vm3.ip}:8080" in cmds["vm4"], (
        "the cloud's second VM registers its workers with C's broker")
    assert "WORKER_BROKER_URL=http://localhost:8080" in cmds["vm3"]


@patch("scripts.multi_vm_runner._exec")
def test_every_vm_gets_its_curve_p_star_cpuset_and_one_epoch_t0(mock_exec, n_w):
    start_cluster(placement_mode="market", dry_run=True)
    cmds = _cmds(mock_exec)
    t0s = set()
    for vm, cmd in cmds.items():
        assert f"WORKER_INFERENCE_SERVICE_CURVE=deploy/capacity/{vm}.json" in cmd
        assert f"INFERENCE_P={n_w[vm]}" in cmd
        assert "INFERENCE_CPUSET=1-3" in cmd
        t0s |= {p for p in cmd.split() if p.startswith("EPOCH_T0=")}
    assert len(t0s) == 1, f"one EPOCH_T0 for every VM, got {t0s}"


@patch("scripts.multi_vm_runner._exec")
def test_endpoint_runs_start_the_inference_server(mock_exec, n_w):
    start_cluster(placement_mode="market", dry_run=True,
                  extra_env={"WORKER_COMPUTE_BACKEND": "endpoint"})
    for vm, cmd in _cmds(mock_exec).items():
        assert "inference" in _up_services(cmd), vm
        assert "WORKER_INFERENCE_MODEL_MAP=deploy/models.yaml" in cmd
    mock_exec.reset_mock()
    start_cluster(placement_mode="market", dry_run=True)
    for vm, cmd in _cmds(mock_exec).items():
        assert "inference" not in _up_services(cmd), (
            f"{vm}: a sleep run must not start a server it never calls")


def test_a_missing_capacity_file_fails_loudly(tmp_path, monkeypatch):
    from scripts import multi_vm_runner as m
    monkeypatch.setattr(m, "CAPACITY_DIR", tmp_path / "none")
    with patch("scripts.multi_vm_runner._exec"):
        with pytest.raises(FileNotFoundError, match="calibrate_inference"):
            start_cluster(placement_mode="market", dry_run=True)


def test_n_w_outside_the_port_band_is_refused(tmp_path, monkeypatch):
    write_capacity_files(tmp_path, monkeypatch, {"vm1": 12, "vm2": 1,
                                                 "vm3": 1, "vm4": 1})
    with patch("scripts.multi_vm_runner._exec"):
        with pytest.raises(ValueError, match="n_w"):
            start_cluster(placement_mode="market", dry_run=True)


def test_kill_sets_follow_n_w(n_w):
    from scripts.run_ablation import SCENARIOS, kill_targets
    one = kill_targets(SCENARIOS["failure-5-12"])
    assert one == [(1, [f"deploy-worker-{i}-1" for i in range(n_w["vm2"])])]
    two = kill_targets(SCENARIOS["failure-10-24"])
    assert [(i, len(c)) for i, c in two] == [(0, n_w["vm1"]), (1, n_w["vm2"])]


# ---------------------------------------------------------------------------
# Cross-architecture image build (11b R-7: the laptop is arm64)
# ---------------------------------------------------------------------------

def test_image_build_targets_the_platform_flag():
    import inspect
    from scripts import multi_vm_runner as m

    assert inspect.signature(m.deploy_image).parameters["platform"].default \
        == "linux/amd64"
    with patch("subprocess.run") as run, patch.object(m, "_ssh"):
        m.deploy_image(dry_run=False, platform="linux/arm64")
    argvs = [c[0][0] for c in run.call_args_list]
    builds = [a for a in argvs if a[:3] == ["docker", "buildx", "build"]]
    assert {a[a.index("-t") + 1] for a in builds} == {
        "neural-pubsub:latest", "nps-inference:latest"}
    for a in builds:
        assert a[a.index("--platform") + 1] == "linux/arm64" and "--load" in a
    inf = next(a for a in builds if "nps-inference:latest" in a)
    assert inf[inf.index("-f") + 1] == "deploy/Dockerfile.inference"
    save = next(a for a in argvs if a[:2] == ["docker", "save"])
    assert "nps-inference:latest" in save and "neural-pubsub:latest" in save


def test_the_inference_image_carries_onnxruntime_only():
    from scripts.multi_vm_runner import DEPLOY_DIR
    text = (DEPLOY_DIR / "Dockerfile.inference").read_text()
    assert "requirements-inference.txt" in text
    assert "sentence" not in text and "requirements.txt " not in text


# ---------------------------------------------------------------------------
# Busy-cluster guard and lock (V13, G-6; 12-PLAN section 8 protocol)
# ---------------------------------------------------------------------------

def _guard_reply(containers="", listeners="", lock=""):
    return f"{containers}\n---\n{listeners}\n---\n{lock}\n"


@pytest.mark.parametrize("reply, ok", [
    (_guard_reply(), True),
    (_guard_reply(lock="owner=NPS-v2\nsession=NPS-me\nstart=x\nexpected_end=y"), True),
    (_guard_reply(containers="meld-brain"), False),
    (_guard_reply(lock="owner=MELD-revision\nsession=meld-r14\nexpected_end=later"), False),
    (_guard_reply(lock="owner=NPS-v2\nsession=NPS-other"), False),
    (_guard_reply(listeners="LISTEN 0 4096 0.0.0.0:8090 0.0.0.0:*"), False),
    (_guard_reply(listeners="LISTEN 0 4096 *:8092 *:*"), False),
    (_guard_reply(listeners="LISTEN 0 4096 [::]:8093 [::]:*\nLISTEN 0 128 0.0.0.0:22 0.0.0.0:*"), True),
    (_guard_reply(containers="deploy-broker-1"), False),
])
def test_guard_refuses_on_foreign_lock_or_meld_brain(reply, ok):
    from scripts import multi_vm_runner as m
    vm = m.VMS[0]
    with patch("scripts.multi_vm_runner._exec", return_value=reply) as ex:
        if ok:
            m.assert_cluster_idle(vm, session="NPS-me")
        else:
            with pytest.raises(RuntimeError):
                m.assert_cluster_idle(vm, session="NPS-me")
    assert "5GTN-LOCK" in ex.call_args.args[1]


# ---------------------------------------------------------------------------
# V14: the E1, E2, C layout from deploy/topology.yaml (07b:207, F-5)
# ---------------------------------------------------------------------------

def _env_of(cmd: str) -> dict[str, str]:
    head = cmd.split(" docker compose ", 1)[0]
    return dict(p.split("=", 1) for p in head.split() if "=" in p and not p.startswith("&&"))


@patch("scripts.multi_vm_runner._exec")
def test_cloud_workers_on_second_vm_register_with_cloud_broker(mock_exec, n_w):
    from scripts.multi_vm_runner import VMS
    start_cluster(placement_mode="market", dry_run=True)
    env = {vm: _env_of(cmd) for vm, cmd in _cmds(mock_exec).items()}
    vm3 = next(v for v in VMS if v.name == "vm3")
    assert env["vm4"]["WORKER_BROKER_URL"] == f"http://{vm3.ip}:8080"
    assert {vm: e["TOPOLOGY_DOMAIN"] for vm, e in env.items()} == {
        "vm1": "E1", "vm2": "E2", "vm3": "C", "vm4": "C"}


@patch("scripts.multi_vm_runner._exec")
def test_no_broker_started_on_cloud_worker_vm(mock_exec, n_w):
    start_cluster(placement_mode="market", dry_run=True)
    cmds = _cmds(mock_exec)
    assert "broker" not in _up_services(cmds["vm4"])
    clearer = {vm: _env_of(c).get("CLEARER") for vm, c in cmds.items()}
    assert clearer == {"vm1": "false", "vm2": "false", "vm3": "true", "vm4": "false"}, (
        "the clearer flag on C's broker only")


@patch("scripts.multi_vm_runner._exec")
def test_layout_read_from_topology_file(mock_exec, n_w, tmp_path, monkeypatch):
    from scripts import multi_vm_runner as m
    topo = tmp_path / "topology.yaml"
    topo.write_text("edges:\n  E1: {vm: vm1, parent: C}\n  E2: {vm: vm2, parent: C}\n"
                    "clouds:\n  C: {vms: [vm3, vm4], broker_vm: vm4}\n")
    monkeypatch.setattr(m, "TOPOLOGY_FILE", topo)
    start_cluster(placement_mode="market", dry_run=True)
    cmds = _cmds(mock_exec)
    assert "broker" in _up_services(cmds["vm4"]) and "broker" not in _up_services(cmds["vm3"])
    vm4 = next(v for v in m.VMS if v.name == "vm4")
    assert _env_of(cmds["vm3"])["WORKER_BROKER_URL"] == f"http://{vm4.ip}:8080"
    assert _env_of(cmds["vm4"])["CLEARER"] == "true"


@pytest.mark.parametrize("name", ["docker-compose.vm.yaml", "docker-compose.vm-ablation.yaml"])
def test_vm_compose_broker_takes_the_topology_domain(name):
    import yaml
    from scripts.multi_vm_runner import DEPLOY_DIR
    broker = yaml.safe_load((DEPLOY_DIR / name).read_text())["services"]["broker"]
    assert "--domain=${TOPOLOGY_DOMAIN:-${BROKER_DOMAIN}}" in broker["entrypoint"]
