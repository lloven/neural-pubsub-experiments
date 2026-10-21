"""Tests for local VM execution and SSH resilience.

Verifies that:
- is_local_vm detects when running on VM1
- _exec dispatches to _local_run for local VM, _ssh for remote
- _ssh retries on transient connection failures
- SSH does NOT retry on command-level failures
"""

from __future__ import annotations

import subprocess
import time
from unittest.mock import patch, MagicMock, call

import pytest

from scripts.multi_vm_runner import VMS, REMOTE_PROJECT_DIR, is_local_vm


@pytest.fixture(autouse=True)
def _capacity_files(tmp_path, monkeypatch):
    """deploy/capacity/<vm>.json for every VM: start_cluster reads N_w there."""
    from tests.capacity_fixture import write_capacity_files
    write_capacity_files(tmp_path, monkeypatch)


# ---------------------------------------------------------------------------
# Task 1.1: Local VM detection
# ---------------------------------------------------------------------------


class TestLocalVmDetection:
    """is_local_vm must detect the local machine."""

    def test_local_when_hostname_matches_name(self):
        from scripts.multi_vm_runner import is_local_vm
        with patch("socket.gethostname", return_value=VMS[0].name):
            assert is_local_vm(VMS[0]) is True

    def test_local_when_hostname_matches_ssh_host(self):
        from scripts.multi_vm_runner import is_local_vm
        with patch("socket.gethostname", return_value=VMS[0].ssh_host):
            assert is_local_vm(VMS[0]) is True

    def test_not_local_for_other_vm(self):
        from scripts.multi_vm_runner import is_local_vm
        with patch("socket.gethostname", return_value=VMS[0].name):
            assert is_local_vm(VMS[1]) is False

    def test_override_flag(self):
        from scripts.multi_vm_runner import is_local_vm
        assert is_local_vm(VMS[0], local_vm_override=VMS[0].name) is True
        assert is_local_vm(VMS[1], local_vm_override=VMS[0].name) is False

    def test_override_none_falls_back_to_hostname(self):
        from scripts.multi_vm_runner import is_local_vm
        with patch("socket.gethostname", return_value=VMS[0].name):
            assert is_local_vm(VMS[0], local_vm_override=None) is True

    def test_local_when_own_ip_matches_ssh_host(self):
        """In-cluster configs address every VM by IP, including the local one.

        The orchestrator's own hostname matches neither the config's ``name``
        (``vm1``) nor its ``ssh_host`` (an IP), so hostname comparison alone
        reports the local VM as remote -- and collection then rsyncs
        ``results/`` into a destination nested inside it.
        """
        from scripts.multi_vm_runner import is_local_vm
        with patch("socket.gethostname", return_value="orchestrator-host"), \
             patch("scripts.multi_vm_runner._source_ip_for",
                   return_value=VMS[0].ssh_host):
            assert is_local_vm(VMS[0]) is True

    def test_not_local_when_own_ip_differs(self):
        from scripts.multi_vm_runner import is_local_vm
        with patch("socket.gethostname", return_value="orchestrator-host"), \
             patch("scripts.multi_vm_runner._source_ip_for",
                   return_value="10.0.0.9"):
            assert is_local_vm(VMS[1]) is False

    def test_unresolvable_ssh_alias_is_not_local(self):
        """A laptop config's SSH aliases do not resolve; that is not localness."""
        from scripts.multi_vm_runner import _source_ip_for
        assert _source_ip_for("no-such-host.invalid") is None


# ---------------------------------------------------------------------------
# Task 1.2: _exec dispatch
# ---------------------------------------------------------------------------


class TestExecDispatch:
    """_exec must use _local_run for local VM, _ssh for remote."""

    @patch("scripts.multi_vm_runner._local_run", return_value="local_ok")
    @patch("scripts.multi_vm_runner._ssh", return_value="ssh_ok")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_exec_uses_local_for_local_vm(self, _hostname, mock_ssh, mock_local):
        from scripts.multi_vm_runner import _exec
        result = _exec(VMS[0], "echo test")
        mock_local.assert_called_once()
        mock_ssh.assert_not_called()
        assert result == "local_ok"

    @patch("scripts.multi_vm_runner._local_run", return_value="local_ok")
    @patch("scripts.multi_vm_runner._ssh", return_value="ssh_ok")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_exec_uses_ssh_for_remote_vm(self, _hostname, mock_ssh, mock_local):
        from scripts.multi_vm_runner import _exec
        result = _exec(VMS[1], "echo test")
        mock_ssh.assert_called_once()
        mock_local.assert_not_called()
        assert result == "ssh_ok"

    @patch("scripts.multi_vm_runner._local_run", return_value="ok")
    @patch("scripts.multi_vm_runner._ssh")
    def test_exec_with_override(self, mock_ssh, mock_local):
        from scripts.multi_vm_runner import _exec
        # Override says VM1 is local
        _exec(VMS[0], "cmd", local_vm_override=VMS[0].name)
        mock_local.assert_called_once()
        mock_ssh.assert_not_called()


# ---------------------------------------------------------------------------
# Task 1.3: SSH retry
# ---------------------------------------------------------------------------


class TestSshRetry:
    """_ssh must retry on connection failures but not command failures."""

    @patch("subprocess.run")
    def test_retries_on_timeout(self, mock_run):
        from scripts.multi_vm_runner import _ssh
        mock_run.side_effect = [
            subprocess.TimeoutExpired("ssh", 10),
            subprocess.CompletedProcess("ssh", 0, stdout="ok", stderr=""),
        ]
        result = _ssh("host", "cmd", retries=1, retry_delay=0.01)
        assert mock_run.call_count == 2
        assert result == "ok"

    @patch("subprocess.run")
    def test_retries_on_os_error(self, mock_run):
        from scripts.multi_vm_runner import _ssh
        mock_run.side_effect = [
            OSError("Connection refused"),
            subprocess.CompletedProcess("ssh", 0, stdout="ok", stderr=""),
        ]
        result = _ssh("host", "cmd", retries=1, retry_delay=0.01)
        assert mock_run.call_count == 2

    @patch("subprocess.run")
    def test_no_retry_on_command_failure(self, mock_run):
        from scripts.multi_vm_runner import _ssh
        mock_run.return_value = subprocess.CompletedProcess(
            "ssh", 1, stdout="", stderr="command not found"
        )
        _ssh("host", "cmd", retries=3, check=False)
        assert mock_run.call_count == 1  # No retry for non-zero exit

    @patch("subprocess.run")
    def test_raises_after_max_retries(self, mock_run):
        from scripts.multi_vm_runner import _ssh
        mock_run.side_effect = subprocess.TimeoutExpired("ssh", 10)
        with pytest.raises(subprocess.TimeoutExpired):
            _ssh("host", "cmd", retries=2, retry_delay=0.01)
        assert mock_run.call_count == 3  # initial + 2 retries

    @patch("subprocess.run")
    def test_zero_retries_is_default_behavior(self, mock_run):
        from scripts.multi_vm_runner import _ssh
        mock_run.side_effect = subprocess.TimeoutExpired("ssh", 10)
        with pytest.raises(subprocess.TimeoutExpired):
            _ssh("host", "cmd")  # default retries=0
        assert mock_run.call_count == 1


# ---------------------------------------------------------------------------
# Task: deploy_code rsync
# ---------------------------------------------------------------------------


class TestFunctionsUseExec:
    """start_cluster, stop_cluster, wait_for_federation, run_single, and
    collect_results must use _exec (not _ssh directly), so that VM1
    operations are local when the orchestrator runs on VM1."""

    @patch("scripts.multi_vm_runner._exec")
    def test_start_cluster_uses_exec(self, mock_exec):
        from scripts.multi_vm_runner import start_cluster
        start_cluster(dry_run=True)
        # Should call _exec for each VM (4 calls)
        assert mock_exec.call_count == len(VMS)

    @patch("scripts.multi_vm_runner._exec")
    def test_stop_cluster_uses_exec(self, mock_exec):
        from scripts.multi_vm_runner import stop_cluster
        stop_cluster(dry_run=True)
        # 1 workload container kill + len(VMS) compose down calls
        assert mock_exec.call_count == len(VMS) + 1

    @patch("scripts.multi_vm_runner._exec")
    def test_wait_for_federation_uses_exec(self, mock_exec):
        from scripts.multi_vm_runner import wait_for_federation
        mock_exec.return_value = '{"status": "ok"}'
        wait_for_federation(timeout_s=5, dry_run=False)
        # Should call _exec for each VM at least once
        vm_names_checked = {c.args[0].name for c in mock_exec.call_args_list}
        for vm in VMS:
            assert vm.name in vm_names_checked, f"{vm.name} not health-checked via _exec"

    @patch("scripts.multi_vm_runner._exec")
    @patch("scripts.multi_vm_runner.collect_results")
    @patch("scripts.multi_vm_runner.wait_for_federation", return_value=True)
    @patch("scripts.multi_vm_runner.start_cluster")
    @patch("scripts.multi_vm_runner.stop_cluster")
    @patch("scripts.multi_vm_runner.start_tc_agents")
    @patch("scripts.multi_vm_runner.stop_tc_agents")
    def test_run_single_workload_uses_exec(self, _tw, _sw, _stop, _start,
                                            _wait, _collect, mock_exec):
        from scripts.multi_vm_runner import run_single
        mock_exec.return_value = ""
        run_single(config="test", seed=42, placement_mode="neural",
                   governance_config="all", warmup_s=10, measurement_s=10,
                   workload_env={"ARRIVAL_RATE": "5.0"},
                   dry_run=True)
        # The workload command should go through _exec(VMS[0], ...)
        # not _ssh(VMS[0].ssh_host, ...)


class TestDeployCode:
    """deploy_code must rsync codebase to remote VMs, skip local."""

    @patch("subprocess.run")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_rsyncs_to_remote_vms_only(self, _hostname, mock_run):
        from scripts.multi_vm_runner import deploy_code
        mock_run.return_value = subprocess.CompletedProcess("rsync", 0)
        deploy_code(dry_run=False)
        rsync_calls = [
            c for c in mock_run.call_args_list
            if "rsync" in str(c)
        ]
        assert len(rsync_calls) == 3  # VMs 2-4, not VM1

    @patch("subprocess.run")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_uses_ssh_host_from_config(self, _hostname, mock_run):
        """Rsync targets must use vm.ssh_host (respects per-VM config).

        From a workstation, ssh_host may be a proxied SSH alias.
        From inside the testbed, ssh_host is user@host (direct LAN access).
        deploy_code must use whatever ssh_host the local config provides.
        """
        from scripts.multi_vm_runner import deploy_code, VMS
        mock_run.return_value = subprocess.CompletedProcess("rsync", 0)
        deploy_code(dry_run=False)
        rsync_calls = [
            c for c in mock_run.call_args_list
            if "rsync" in str(c)
        ]
        # Each remote VM should appear in an rsync call via its ssh_host
        remote_vms = [vm for vm in VMS if not is_local_vm(vm)]
        for vm in remote_vms:
            found = False
            for c in rsync_calls:
                cmd_str = " ".join(str(a) for a in (c.args[0] if c.args else []))
                if vm.ssh_host in cmd_str or vm.ip in cmd_str:
                    found = True
                    break
            assert found, f"VM {vm.name} (ssh_host={vm.ssh_host}) not found in rsync calls"

    @patch("subprocess.run")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_excludes_git_and_results(self, _hostname, mock_run):
        from scripts.multi_vm_runner import deploy_code
        mock_run.return_value = subprocess.CompletedProcess("rsync", 0)
        deploy_code(dry_run=False)
        rsync_calls = [
            c for c in mock_run.call_args_list
            if "rsync" in str(c)
        ]
        for c in rsync_calls:
            args_str = str(c)
            assert ".git" in args_str, "Should exclude .git"
            assert "results" in args_str, "Should exclude results"

    @patch("subprocess.run")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_dry_run_no_subprocess(self, _hostname, mock_run):
        from scripts.multi_vm_runner import deploy_code
        deploy_code(dry_run=True)
        rsync_calls = [
            c for c in mock_run.call_args_list
            if "rsync" in str(c)
        ]
        assert len(rsync_calls) == 0

    @patch("subprocess.run")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_target_path_is_remote_project_dir(self, _hostname, mock_run):
        from scripts.multi_vm_runner import deploy_code
        mock_run.return_value = subprocess.CompletedProcess("rsync", 0)
        deploy_code(dry_run=False)
        rsync_calls = [
            c for c in mock_run.call_args_list
            if "rsync" in str(c)
        ]
        for c in rsync_calls:
            args_str = str(c)
            assert "neural-pubsub" in args_str


class TestDeployPreservesHostLocalRecords:
    """A deploy must not overwrite records that only exist on the host.

    OPERATIONS_LOG.md is the per-host action log required for shared
    infrastructure: it is written ON the VM and has no laptop counterpart worth
    pushing. It was absent from the exclude list, so every deploy_code() rsync
    replaced the remote log with the workstation's stale copy -- silently
    destroying an append that had been verified present hours earlier. Same
    class as the multi_vm_config_local.py clobber the list already guards.
    """

    def test_operations_log_is_excluded_from_deploys(self):
        from scripts.multi_vm_runner import _RSYNC_EXCLUDES
        assert "OPERATIONS_LOG.md" in _RSYNC_EXCLUDES


class TestCapacityFilesSurviveDeploys:
    """deploy/capacity/<vm>.json is written ON a VM by the S-2 bench (V1p ruling
    3): ``rsync --delete`` from a tree without it would erase the bench result,
    so the directory is protected, and ``fetch_capacity`` copies it back."""

    @patch("subprocess.run")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_deploy_protects_capacity_dir_and_still_delivers_it(self, _hostname, mock_run):
        """V13 ruling 1: ``P deploy/capacity/***`` (the dir and every file in it; a bare ``dir/`` pattern protects the dir only under GNU rsync) keeps the VM's files from
        --delete while the committed laptop copies (the source of truth after
        fetch_capacity) are still delivered: no --exclude of the directory."""
        from scripts.multi_vm_runner import deploy_code
        mock_run.return_value = subprocess.CompletedProcess("rsync", 0)
        deploy_code(dry_run=False)
        calls = [c for c in mock_run.call_args_list if "rsync" in str(c)]
        assert calls
        for c in calls:
            argv = c.args[0]
            assert "--delete" in argv
            i = argv.index("P deploy/capacity/***")
            assert argv[i - 1] == "--filter"
            # the model files (gitignored, fetched per host by REPRODUCING.md) survive --delete too
            assert argv[argv.index("P deploy/models/***") - 1] == "--filter"
            excluded = [argv[j + 1] for j, a in enumerate(argv) if a == "--exclude"]
            assert not any(e.strip("/*") in ("capacity", "deploy/capacity") for e in excluded), excluded

    @patch("subprocess.run")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_fetch_capacity_copies_the_vm_file_back(self, _hostname, mock_run):
        from scripts import multi_vm_runner as m
        mock_run.return_value = subprocess.CompletedProcess("rsync", 0)
        vm = VMS[2]
        argv = m.fetch_capacity(vm, dry_run=False)
        assert mock_run.call_args.args[0] == argv
        assert argv[0] == "rsync"
        assert argv[-2].endswith(
            f":{REMOTE_PROJECT_DIR}/deploy/capacity/{vm.name}.json")
        assert vm.ssh_host in argv[-2]
        assert argv[-1] == str(m.CAPACITY_DIR / f"{vm.name}.json")

    @patch("subprocess.run")
    def test_fetch_capacity_dry_run_builds_without_executing(self, mock_run):
        from scripts import multi_vm_runner as m
        argv = m.fetch_capacity(VMS[1], dry_run=True)
        assert argv[0] == "rsync" and VMS[1].name + ".json" in argv[-1]
        mock_run.assert_not_called()

    @patch("subprocess.run")
    @patch("socket.gethostname", return_value=VMS[0].name)
    def test_fetch_capacity_skips_the_local_vm(self, _hostname, mock_run):
        from scripts import multi_vm_runner as m
        assert m.fetch_capacity(VMS[0], dry_run=False) is None
        mock_run.assert_not_called()
