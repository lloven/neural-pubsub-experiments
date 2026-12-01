"""Runner integration of the tc agent (V13; 11b row 14): a partition is a real
network cut through the per-VM agents, not `docker stop deploy-broker-1`; the
WAN delay table comes from deploy/wan.yaml and is recorded per run; no
restart policy anywhere a kill cell can reach. No real ssh, tc or HTTP."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from scripts import multi_vm_runner as m

DEPLOY = Path(m.DEPLOY_DIR)
IPS = {"vm1": "193.0.2.35", "vm2": "193.0.2.50", "vm3": "193.0.2.51", "vm4": "193.0.2.52"}


@pytest.fixture
def vms(monkeypatch, tmp_path):
    from tests.capacity_fixture import write_capacity_files
    write_capacity_files(tmp_path, monkeypatch)
    real = [replace(v, ip=IPS[v.name], ssh_host=f"host-{v.name}") for v in m.VMS]
    monkeypatch.setattr(m, "VMS", real)
    return {v.name: v for v in real}


@pytest.fixture
def agent_calls(monkeypatch):
    calls = []

    def post(vm, path, body=None, timeout=10.0):
        calls.append((vm.name, path, body))
        return {"ok": True, "delays": {}, "isolated": [], "qdisc": "", "filter": ""}
    monkeypatch.setattr(m, "_agent_post", post)
    return calls


@pytest.fixture
def shell(monkeypatch):
    cmds = []

    def run(vm, cmd, dry_run=False, timeout=60, check=False, local_vm_override=None):
        cmds.append((vm.name, cmd))
        return ""
    monkeypatch.setattr(m, "_exec", run)
    monkeypatch.setattr(m, "_ssh", lambda host, cmd, **kw: cmds.append((host, cmd)) or "")
    monkeypatch.setattr(m, "_put_secret", lambda vm, path, text: None)
    return cmds


def test_partition_uses_agent_not_docker_stop(vms, agent_calls, shell, monkeypatch):
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    assert not hasattr(m, "inject_remote_partition")
    m.inject_partition([vms["vm1"]], [vms["vm3"], vms["vm4"]], delay_s=0, duration_s=120)
    isolates = [(v, b["peer_ips"]) for v, p, b in agent_calls if p == "/isolate"]
    assert sorted(isolates) == [("vm1", [IPS["vm3"], IPS["vm4"]]),
                                ("vm3", [IPS["vm1"]]), ("vm4", [IPS["vm1"]])]
    heals = [(v, b) for v, p, b in agent_calls if p == "/heal"]
    assert sorted(heals) == [(v, {"keep_shape": True}) for v in ("vm1", "vm3", "vm4")]
    assert [p for _, p, _ in agent_calls].index("/heal") > 2     # cut first, then heal
    assert not any("docker stop" in c for _, c in shell)


def test_partition_heals_even_if_a_cut_fails(vms, shell, monkeypatch):
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    calls = []

    def post(vm, path, body=None, timeout=10.0):
        calls.append((vm.name, path))
        if path == "/isolate" and vm.name == "vm3":
            raise RuntimeError("read-back differs")
        return {}
    monkeypatch.setattr(m, "_agent_post", post)
    with pytest.raises(RuntimeError):
        m.inject_partition([vms["vm1"]], [vms["vm3"]], duration_s=1)
    assert {v for v, p in calls if p == "/heal"} == {"vm1", "vm3"}


def test_one_failed_heal_does_not_skip_the_others(vms, shell, monkeypatch):
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    heals = []

    def post(vm, path, body=None, timeout=10.0):
        if path == "/heal":
            heals.append(vm.name)
            if vm.name == "vm1":
                raise RuntimeError("agent down")
        return {}
    monkeypatch.setattr(m, "_agent_post", post)
    with pytest.raises(RuntimeError, match="agent down"):
        m.inject_partition([vms["vm1"]], [vms["vm3"], vms["vm4"]], duration_s=1)
    assert heals == ["vm1", "vm3", "vm4"]


def test_federation_partition_cell_cuts_e1_from_the_cloud(vms, monkeypatch):
    """The E-E cell (08b): E1 cut from C (both cloud VMs) through the agents."""
    from scripts import run_federation as rf
    captured = {}
    monkeypatch.setattr(m, "run_single", lambda **kw: captured.update(kw))
    run = rf.RunConfig(config_name="net-part", seed=1, governance=True,
                       network_partition=True)
    rf._run_distributed(run, dry_run=True)
    fn = captured["failure_fn"]
    assert fn.func is m.inject_partition
    assert [v.name for v in fn.keywords["side_a"]] == ["vm1"]
    assert [v.name for v in fn.keywords["side_b"]] == ["vm3", "vm4"]
    assert fn.keywords["duration_s"] == 120


def _services(path):
    return yaml.safe_load(path.read_text())["services"]


def test_no_restart_policy_on_workers_or_broker():
    """C-S3: a killed broker or worker stays dead; Docker never restarts it."""
    for name in ("docker-compose.vm.yaml", "docker-compose.vm-ablation.yaml"):
        services = _services(DEPLOY / name)
        assert "broker" in services and "worker-0" in services
        for svc, spec in services.items():
            assert spec.get("restart", "no") == "no", (name, svc)


def test_wan_yaml_pairs_map_to_per_vm_tables(vms):
    wan = m.load_wan()
    rtt = {p: wan["pairs"][p]["rtt_ms"] for p in ("E1-C", "E2-C", "E1-E2")}
    jit = wan.get("jitter_ms", 0)
    t = m.delay_tables(wan)
    half = {p: {"delay_ms": r / 2, "jitter_ms": jit} for p, r in rtt.items()}
    assert t["vm1"] == {IPS["vm3"]: half["E1-C"], IPS["vm4"]: half["E1-C"],
                        IPS["vm2"]: half["E1-E2"]}
    assert t["vm2"] == {IPS["vm3"]: half["E2-C"], IPS["vm4"]: half["E2-C"],
                        IPS["vm1"]: half["E1-E2"]}
    for c in ("vm3", "vm4"):                     # one cloud domain: no intra-C delay
        assert t[c] == {IPS["vm1"]: half["E1-C"], IPS["vm2"]: half["E2-C"]}


def test_wan_yaml_must_name_every_pair(tmp_path):
    bad = tmp_path / "wan.yaml"
    bad.write_text("pairs:\n  E1-C: {rtt_ms: 20}\n")
    with pytest.raises(ValueError):
        m.load_wan(bad)


def test_run_single_shapes_heartbeats_records_and_heals(vms, agent_calls, shell,
                                                         monkeypatch, tmp_path):
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path)
    monkeypatch.setattr(m, "TC_HEARTBEAT_EVERY_S", 0.01)
    monkeypatch.setattr(m, "_wait_for_agents", lambda dry_run=False: None)
    for f in ("start_cluster", "stop_cluster", "collect_results"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    monkeypatch.setattr(m, "verify_host_flags", lambda *a, **k: None)  # tested in test_runner_manifest
    m.run_single(config="t", seed=1, placement_mode="market", governance_config="all",
                 warmup_s=0, measurement_s=0, workload_env={"ARRIVAL_RATE": "1"},
                 results_subdir="federation", run_id="r1", wan_emulation=True,
                 session="NPS-test")
    starts = [(v, c) for v, c in shell if "tmux new-session -d -s nps-tc" in c]
    assert sorted(v for v, _ in starts) == ["vm1", "vm2", "vm3", "vm4"]
    vm3_start = dict(starts)["vm3"]
    assert f"NPS_TC_PEERS={IPS['vm1']},{IPS['vm2']},{IPS['vm4']}" in vm3_start
    shapes = {v: b["delays"] for v, p, b in agent_calls if p == "/shape"}
    assert shapes == m.delay_tables(m.load_wan())
    paths = [p for _, p, _ in agent_calls]
    assert "/heartbeat" in paths
    assert paths.index("/shape") < len(paths) - 1 - paths[::-1].index("/heal")
    assert {v for v, p, b in agent_calls if p == "/heal" and not b.get("keep_shape")} \
        == {"vm1", "vm2", "vm3", "vm4"}
    assert sum("tmux kill-session -t nps-tc" in c for _, c in shell) >= 4
    rec = json.loads((tmp_path / "federation" / "r1" / "wan.json").read_text())
    assert rec["pairs"] == m.load_wan()["pairs"]
    assert set(rec["readback"]) == {"vm1", "vm2", "vm3", "vm4"}
    # the busy-cluster lock: written before, removed after, only ours
    locks = [c for _, c in shell if "5GTN-LOCK" in c]
    assert any("session=NPS-test" in c and ">" in c for c in locks)
    assert any("rm -f ~/5GTN-LOCK" in c for c in locks)


def test_tc_token_per_run_sent_in_header_and_never_logged(vms, monkeypatch, caplog):
    """V13 ruling 2: a per-run shared token, generated by the runner, reaches
    each agent through a 0600 file (never a command line) and every agent call
    carries it in a header; no log line and no shell command contains it."""
    import logging
    cmds, secrets_put, headers = [], [], []
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **kw: cmds.append(cmd) or "")
    monkeypatch.setattr(m, "_put_secret", lambda vm, path, text: secrets_put.append((vm.name, path, text)))
    monkeypatch.setattr(m, "_wait_for_agents", lambda dry_run=False: None)

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"{}"

    def urlopen(req, timeout=None):
        headers.append(dict(req.header_items()))
        return Resp()
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    caplog.set_level(logging.DEBUG)
    m.start_tc_agents()
    token = m._tc_token
    assert token and len(token) >= 32
    assert {(v, t) for v, _, t in secrets_put} == {(v, token) for v in IPS}
    assert all(f"NPS_TC_TOKEN_FILE={m.TC_TOKEN_FILE}" in c for c in cmds if "tmux new-session" in c)
    m._agent_post(vms["vm1"], "/heartbeat")
    assert headers[-1].get(m.TC_TOKEN_HEADER.capitalize()) == token
    m.stop_tc_agents()
    assert m._tc_token is None
    assert any(f"rm -f {m.TC_TOKEN_FILE}" in c for c in cmds)
    assert not any(token in c for c in cmds)
    assert token not in caplog.text
    m.start_tc_agents()
    assert m._tc_token != token, "one token per run"


def _start_with_waits(monkeypatch, waits, up):
    """start_tc_agents with ``waits`` (each True passes, False raises) and ``up`` (the VMs answering a probe)."""
    starts = []
    monkeypatch.setattr(m, "_put_secret", lambda *a: None)
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **kw: starts.append(vm.name) if "tmux new-session" in cmd else "")

    def wait(dry_run=False):
        if not waits.pop(0):
            raise RuntimeError("tc agent on vm3 not answering on :8092")
    monkeypatch.setattr(m, "_wait_for_agents", wait)
    monkeypatch.setattr(m, "_agent_up", lambda vm: vm.name in up)
    return starts


def test_an_agent_that_did_not_come_up_is_restarted_once(vms, monkeypatch):
    """Campaign: vm3's agent never started once in about 45 starts and the stage stopped; one restart recovers it."""
    starts = _start_with_waits(monkeypatch, [False, True], up={"vm1", "vm2", "vm4"})
    m.start_tc_agents()
    assert sorted(starts) == ["vm1", "vm2", "vm3", "vm3", "vm4"]


def test_an_agent_still_down_after_its_restart_stops_the_run(vms, monkeypatch):
    _start_with_waits(monkeypatch, [False, False], up={"vm1", "vm2", "vm4"})
    with pytest.raises(RuntimeError, match="vm3"):
        m.start_tc_agents()


def test_tc_calls_outlast_resolver_stalls(monkeypatch):
    """A tc call through sudo on a VM can stall in 5 s resolver quanta (11 s seen on a /shape): /shape, /isolate
    and /heal wait out several such stalls; the heartbeat probes keep their own short timeouts."""
    seen = []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"{}"

    def urlopen(req, timeout=None):
        seen.append((req.full_url.rsplit("/", 1)[-1], timeout))
        return Resp()
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(m, "load_wan", lambda rtt_ms=None: {"pairs": {}, "jitter_ms": 0})
    monkeypatch.setattr(m, "delay_tables", lambda wan: {vm.name: {} for vm in m.VMS})
    m.shape_wan()
    assert seen and all(p == "shape" and t >= m.TC_CALL_TIMEOUT_S >= 30 for p, t in seen)
    assert m._agent_up(m.VMS[0]) and seen[-1] == ("heartbeat", 2.0)
