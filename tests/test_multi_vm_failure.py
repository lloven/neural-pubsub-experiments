"""Tests for SSH-based failure injection in multi_vm_runner.py."""

from unittest.mock import patch, call

import pytest

from scripts.multi_vm_runner import (
    VMConfig,
    inject_remote_kill,
)


VM1 = VMConfig("vm1", "10.0.0.1", "test-vm1", "vm1.env", "edge", "d1")
VM2 = VMConfig("vm2", "10.0.0.2", "test-vm2", "vm2.env", "edge", "d2")


@patch("scripts.multi_vm_runner._ssh")
def test_inject_remote_kill_dry_run(mock_ssh):
    """inject_remote_kill with dry_run produces SSH docker kill command."""
    inject_remote_kill(VM1, "worker-3", delay_s=0, dry_run=True)
    calls_str = " ".join(str(c) for c in mock_ssh.call_args_list)
    assert "docker" in calls_str
    assert "kill" in calls_str or "stop" in calls_str
    assert "worker-3" in calls_str


@patch("scripts.multi_vm_runner._ssh")
def test_inject_remote_kill_targets_correct_vm(mock_ssh):
    """inject_remote_kill targets the specified VM's SSH host."""
    inject_remote_kill(VM2, "broker", delay_s=0, dry_run=True)
    assert mock_ssh.call_args_list[0][0][0] == "test-vm2"


def test_kill_cell_aborts_on_restart():
    """C-S3: after `docker kill`, a container Docker restarted fails the cell."""
    def fake(host, cmd, **kw):
        return "deploy-broker-1 1 running\n" if "inspect" in cmd else ""
    with patch("scripts.multi_vm_runner._ssh", side_effect=fake) as ssh:
        with pytest.raises(RuntimeError, match="restarted"):
            inject_remote_kill(VM2, "deploy-broker-1")
    cmds = [c.args[1] for c in ssh.call_args_list]
    assert cmds[0] == "docker kill deploy-broker-1"
    assert "RestartCount" in cmds[1]


def test_kill_cell_passes_when_the_container_stays_dead():
    def fake(host, cmd, **kw):
        return "deploy-worker-0-1 0 exited\ndeploy-worker-1-1 0 exited\n" if "inspect" in cmd else ""
    with patch("scripts.multi_vm_runner._ssh", side_effect=fake):
        inject_remote_kill(VM1, ["deploy-worker-0-1", "deploy-worker-1-1"])


def test_failure_thread_error_fails_the_run(monkeypatch, tmp_path):
    """An injector that raised in its thread must not leave a clean-looking run."""
    from scripts import multi_vm_runner as m
    for f in ("start_cluster", "stop_cluster", "collect_results"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    monkeypatch.setattr(m, "_exec", lambda *a, **k: "")
    monkeypatch.setattr(m, "verify_host_flags", lambda *a, **k: None)  # tested in test_runner_manifest

    def boom():
        raise RuntimeError("deploy-broker-1 restarted")
    with pytest.raises(RuntimeError, match="failure injection failed"):
        m.run_single(config="t", seed=1, placement_mode="market", governance_config="all",
                     warmup_s=0, measurement_s=0, workload_env={"ARRIVAL_RATE": "1"},
                     failure_fn=boom, wan_emulation=False, run_id="r", session="NPS-test")


def test_partition_events_name_the_peer_vms(monkeypatch):
    """The gate maps a cut to its domain pairs: each isolate event names the VMs it cut off, not only their IPs."""
    from scripts import multi_vm_runner as m
    monkeypatch.setattr(m, "_agent_post", lambda vm, path, body=None, **k: {"ok": path})
    ev = m.inject_partition([m.VMS[0]], [m.VMS[2], m.VMS[3]], delay_s=0, duration_s=0)
    iso = [e for e in ev if "isolate" in e]
    assert {e["vm"]: e["peer_vms"] for e in iso} == {"vm1": ["vm3", "vm4"], "vm3": ["vm1"], "vm4": ["vm1"]}
    assert sum("heal" in e for e in ev) == 3


def test_run_records_the_fault_times_in_faults_json(monkeypatch, tmp_path):
    """The gates exempt a cut pair only inside the recorded fault window, so the run writes it: the injector's
    start and end and its events (a partition's cut and heal times per VM)."""
    import json

    from scripts import multi_vm_runner as m
    for f in ("start_cluster", "stop_cluster", "collect_results"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    monkeypatch.setattr(m, "_exec", lambda *a, **k: "")
    monkeypatch.setattr(m, "verify_host_flags", lambda *a, **k: None)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path)
    events = [{"t": 10.0, "vm": "vm1", "isolate": ["ip3"], "peer_vms": ["vm3"]}, {"t": 70.0, "vm": "vm1", "heal": True}]
    m.run_single(config="t", seed=1, placement_mode="market", governance_config="all", warmup_s=0, measurement_s=0,
                 workload_env={"ARRIVAL_RATE": "1"}, failure_fn=lambda: events, wan_emulation=False, run_id="r",
                 session="NPS-test", results_subdir="v2")
    rec = json.loads((tmp_path / "v2" / "r" / "faults.json").read_text())
    assert rec["events"] == events and rec["t_start"] <= rec["t_end"]
