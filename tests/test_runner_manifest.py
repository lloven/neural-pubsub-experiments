"""V14 runner records: the run manifest and flags.json on every run, no epoch
variables in the worker environment (12-PLAN, queued after V9 and V10; W5 event
timing moved to the per-edge generator, tests/test_edge_generator.py). No real
ssh, Docker or HTTP."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from scripts import multi_vm_runner as m
from src.market.ablation import Flags

SWITCHES = tuple(Flags().record())  # every switch Flags records
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def quiet_run(tmp_path, monkeypatch):
    """run_single with every remote step stubbed; returns (results dir, start_cluster calls)."""
    from tests.capacity_fixture import write_capacity_files
    (tmp_path / "cap").mkdir()
    write_capacity_files(tmp_path / "cap", monkeypatch)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    starts = []
    monkeypatch.setattr(m, "start_cluster", lambda *a, **k: starts.append(k))
    for f in ("stop_cluster", "collect_results"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "_exec", lambda *a, **k: "")
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    real = m.verify_host_flags
    monkeypatch.setattr(m, "verify_host_flags", lambda *a, **k: None)
    monkeypatch.undo_verify = lambda: monkeypatch.setattr(m, "verify_host_flags", real)
    return tmp_path / "results", starts


def _run(**kw):
    args = dict(config="t", seed=7, placement_mode="market", governance_config="all",
                warmup_s=0, measurement_s=0, workload_env={"ARRIVAL_RATE": "1"},
                results_subdir="v2", wan_emulation=False, session="NPS-test")
    args.update(kw)
    return m.run_single(**args)


def test_manifest_written_every_run(quiet_run, monkeypatch):
    results, starts = quiet_run
    _run(run_id="ok", extra_env={"WORKER_INFERENCE_TOKENS_PER_DEMAND": "128"})
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: False)
    _run(run_id="failed")                      # a run that never measured still has one
    for run_id, status, tpd in (("ok", "completed", 128.0), ("failed", "failed", m.TOKENS_PER_DEMAND)):
        man = json.loads((results / "v2" / run_id / "manifest.json").read_text())
        assert man["run_id"] == run_id and man["seed"] == 7 and man["status"] == status
        assert man["tokens_per_demand"] == tpd
        curves = man["service_curve_sha256"]
        assert set(curves) == {v.name for v in m.VMS}
        for vm, sha in curves.items():
            assert sha == hashlib.sha256((m.CAPACITY_DIR / f"{vm}.json").read_bytes()).hexdigest()
        assert man["epoch_s"] > 0 and man["epoch_t0"] > 0
    # the manifest's EPOCH_T0 is the one every VM was started with
    ok = json.loads((results / "v2" / "ok" / "manifest.json").read_text())
    assert float(starts[0]["extra_env"]["EPOCH_T0"]) == ok["epoch_t0"]


@pytest.mark.parametrize("arm", sorted(m.ARMS))
def test_every_run_flags_json_carries_all_six_switches(quiet_run, arm):
    results, starts = quiet_run
    _run(run_id=f"r-{arm}", arm=arm)
    sl = arm == "SL" or Flags.from_env(m.ARMS[arm]).sl
    run_id = f"r-{arm}" + ("_outside-region" if sl else "")   # SL ids are labelled (V10s)
    flags = json.loads((results / "v2" / run_id / "flags.json").read_text())
    want = Flags.from_env(m.ARMS[arm]).record()
    assert set(SWITCHES) <= set(flags)
    assert {k: flags[k] for k in SWITCHES} == want
    assert flags["arm"] == arm and flags["seed"] == 7
    env = starts[-1]["extra_env"]
    for k, v in m.ARMS[arm].items():
        assert env[k] == v, (arm, k)


def test_arms_cover_the_ablations_and_reject_conflicts(quiet_run):
    assert {"DEP", "EXA", "MKT0", "FED0", "LED0", "GOV0", "PX0", "SL"} <= set(m.ARMS)
    assert Flags.from_env(m.ARMS["MKT0"]).mkt0 and Flags.from_env(m.ARMS["PX0"]).px0
    assert Flags.from_env(m.ARMS["DEP"]) == Flags()
    with pytest.raises(ValueError, match="ALLOCATOR"):
        _run(run_id="x", arm="DEP", extra_env={"ALLOCATOR": "exact"})


def test_data_plane_is_a_run_switch_on_every_arm(quiet_run):
    """12-PLAN section 13 package 1: DATA_PLANE is not an arm; any v2 arm runs on either plane, recorded and sent to
    every VM. The v1 path (centralised arms) relays every stage through its broker, so it records ``broker`` and
    refuses ``direct`` until it offers one."""
    results, starts = quiet_run
    for arm, plane in (("DEP", "broker"), ("EXA", "direct"), ("MKT0", None)):
        _run(run_id=f"dp-{arm}", arm=arm, extra_env={"DATA_PLANE": plane} if plane else {})
        flags = json.loads((results / "v2" / f"dp-{arm}" / "flags.json").read_text())
        assert flags["DATA_PLANE"] == (plane or "direct") == starts[-1]["extra_env"]["DATA_PLANE"], arm
    # the v1 path: tests/test_runner_v2.py (centralised run_single)


def test_v1_runs_still_record_the_switches(quiet_run):
    results, _ = quiet_run
    _run(run_id="v1")
    flags = json.loads((results / "v2" / "v1" / "flags.json").read_text())
    assert {k: flags[k] for k in SWITCHES} == Flags().record()


def _services(path):
    return yaml.safe_load(Path(path).read_text())["services"]


def _env(spec):
    env = spec.get("environment") or []
    return {e.split("=", 1)[0] for e in env} if isinstance(env, list) else set(env)


@pytest.mark.parametrize("name", ["deploy/docker-compose.vm.yaml",
                                  "deploy/docker-compose.vm-ablation.yaml",
                                  "deploy/docker-compose.local-v2.yaml"])
def test_worker_env_has_no_epoch_vars(name):
    """Workers hold no epoch account since 50f9382: the epoch clock is the brokers'
    and the inference server's only."""
    services = _services(ROOT / name)
    workers = [s for s in services if "worker" in s]
    assert workers
    for s in workers:
        assert not {"EPOCH_S", "EPOCH_T0"} & _env(services[s]), (name, s)
    for s in services:
        if "broker" in s or s == "inference":
            assert {"EPOCH_S", "EPOCH_T0"} <= _env(services[s]), (name, s)


def _inspect_reply(env: dict) -> str:
    return "PATH=/usr/local/bin\n" + "".join(f"{k}={v}\n" for k, v in env.items())


@pytest.mark.parametrize("bad_vm", [None, "vm1", "vm3"])
def test_run_refused_when_host_flags_disagree(quiet_run, monkeypatch, bad_vm):
    """Every broker's switches, read back from its container env, must equal the
    run's flags.json; one disagreeing host refuses the run before any workload."""
    results, _ = quiet_run
    monkeypatch.undo_verify()
    want = Flags.from_env(m.ARMS["MKT0"]).record()
    asked, stopped, workload = [], [], []

    def exec_(vm, cmd, **kw):
        if "docker inspect" in cmd:
            asked.append(vm.name)
            env = dict(want, ALLOCATOR="posted") if vm.name == bad_vm else want
            return _inspect_reply(env)
        if "src.workload.generator" in cmd:
            workload.append(vm.name)
        return ""
    monkeypatch.setattr(m, "_exec", exec_)
    monkeypatch.setattr(m, "stop_cluster", lambda *a, **k: stopped.append(1))
    if bad_vm is None:
        _run(run_id="agree", arm="MKT0")
        assert sorted(asked) == ["vm1", "vm2", "vm3"]          # one broker per domain, none on vm4
        assert workload
        return
    with pytest.raises(RuntimeError, match=f"{bad_vm}.*ALLOCATOR"):
        _run(run_id="disagree", arm="MKT0")
    assert not workload and stopped
    man = json.loads((results / "v2" / "disagree" / "manifest.json").read_text())
    assert man["status"] == "refused"


def test_host_flags_unreadable_refuses(quiet_run, monkeypatch):
    monkeypatch.undo_verify()
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **kw: "")   # no container env at all
    with pytest.raises(RuntimeError, match="cannot read"):
        _run(run_id="blind", arm="DEP")


# ------------------------------------------------------------------ provenance

from scripts.multi_vm_runner import _tree_dirty as real_tree_dirty  # bound before conftest stubs it

CHRONY = "Reference ID    : 0A000001\nSystem time     : 0.000123000 seconds fast of NTP time\nLeap status     : Normal\n"


def test_manifest_records_commit_image_digest_and_every_hosts_clock(quiet_run, monkeypatch):
    """The manifest names the source commit, each VM's image ids, and each VM's clock offset at run start and end."""
    results, _ = quiet_run
    calls = []

    def fake(vm, cmd, **kw):
        calls.append((vm.name, cmd))
        if cmd.startswith("chronyc"):
            return CHRONY
        if "docker image inspect" in cmd:
            return "".join(f"{t} sha256:{vm.name}-{i}\n" for i, (t, _) in enumerate(m.IMAGES))
        return ""

    monkeypatch.setattr(m, "_exec", fake)
    _run(run_id="prov")
    man = json.loads((results / "v2" / "prov" / "manifest.json").read_text())
    assert man["commit"] == m._git_commit() != ""
    assert man["image_digest"] == {v.name: {t: f"sha256:{v.name}-{i}" for i, (t, _) in enumerate(m.IMAGES)}
                                   for v in m.VMS}
    for v in m.VMS:
        got = man["clock_offsets"][v.name]
        assert set(got) == {"start", "end"} and got["start"]["offset_s"] == 0.000123
        assert got["start"]["source"] == "chronyc" and got["end"]["t"] >= got["start"]["t"]
    assert {n for n, c in calls if c.startswith("chronyc")} == {v.name for v in m.VMS}


@pytest.mark.parametrize("sha, dirty", [("", False), ("abc123", True)])
def test_run_refused_without_a_commit_or_from_a_dirty_tree(quiet_run, monkeypatch, sha, dirty):
    results, starts = quiet_run
    monkeypatch.setattr(m, "_git_commit", lambda: sha)
    monkeypatch.setattr(m, "_tree_dirty", lambda: dirty)
    with pytest.raises(RuntimeError, match="commit"):
        _run(run_id="nocommit")
    assert not starts and not (results / "v2" / "nocommit" / "manifest.json").exists()


def test_tree_dirty_sees_a_modified_tracked_file_only(tmp_path, monkeypatch):
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    (tmp_path / "f.py").write_text("x = 1\n")
    git("add", "f.py")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "f")
    (tmp_path / "deploy").mkdir()
    monkeypatch.setattr(m, "DEPLOY_DIR", tmp_path / "deploy")
    (tmp_path / "untracked.txt").write_text("u")
    assert not real_tree_dirty()
    (tmp_path / "f.py").write_text("x = 2\n")
    assert real_tree_dirty()


def test_deploy_refuses_a_dirty_tree(monkeypatch):
    """A delivered tree has no .git: its .deployed-commit must name exactly what is shipped."""
    from types import SimpleNamespace
    monkeypatch.setattr(m, "_tree_dirty", lambda: True)
    shipped = []
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: shipped.append(a) or SimpleNamespace(stdout="abc\n",
                                                                                                    returncode=0))
    with pytest.raises(RuntimeError, match="commit"):
        m.deploy_code()
    assert not shipped
