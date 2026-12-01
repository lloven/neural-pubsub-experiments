"""Runner pieces the testbed sequence needs from VM1 (no ssh, Docker or HTTP): the remote project directory as a
setting, a v2 federation wait over the brokers that exist, a run's per-VM files merged into one run directory,
a stage-held lock, real inference on every matrix row, and a host-side import path free of numpy and scipy."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import experiment_matrix_v2 as mx
from scripts import multi_vm_runner as m
from tests.capacity_fixture import write_capacity_files

ROOT = Path(__file__).resolve().parents[1]


def test_remote_project_dir_is_a_setting():
    code = "from scripts import multi_vm_runner as m; print(m.REMOTE_PROJECT_DIR)"
    env = {**os.environ, "NPS_REMOTE_DIR": "~/somewhere/code"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "~/somewhere/code"
    env.pop("NPS_REMOTE_DIR")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "~/neural-pubsub"


def test_v2_federation_wait_asks_only_the_brokers_of_the_topology(monkeypatch):
    asked = []
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: asked.append(vm.name) or '{"status": "ok"}')
    assert m.wait_for_federation(timeout_s=5, v2=True)
    assert sorted(set(asked)) == ["vm1", "vm2", "vm3"]  # the cloud's second VM has no broker


def test_collect_merges_each_vm_run_dir_into_the_run_dir(monkeypatch, tmp_path):
    """v2 brokers and generators write uniquely named files (epochs-<domain>, stages-<domain>, gen-<origin>) into
    results/<subdir>/<run id> on their own VM; the replay reads them from one directory."""
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path)
    cmds = []
    monkeypatch.setattr(m.subprocess, "run", lambda cmd, **k: cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(m, "is_local_vm", lambda vm, *a: vm.name == "vm1")
    m.collect_results("RUN", results_subdir="v2", merge=True)
    assert len(cmds) == 3 and (tmp_path / "v2" / "RUN").is_dir()
    for vm, cmd in zip(m.VMS[1:], cmds):
        assert vm.ssh_host in cmd and f"cd {m.REMOTE_PROJECT_DIR}/results/v2/RUN 2>/dev/null && tar -cf - ." in cmd
        assert "|| tar -cf - -T /dev/null" in cmd  # no broker or generator on that VM: an empty archive, no failure
        assert f"tar -C {tmp_path / 'v2' / 'RUN'} -xf -" in cmd and "/vm" not in cmd.split("| tar")[1]


def _fake_cluster(monkeypatch):
    for f in ("start_cluster", "stop_cluster", "collect_results", "fetch_inference_metrics", "_run_edge_generators",
              "verify_host_flags"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    monkeypatch.setattr(m, "_exec", lambda *a, **k: "")
    seen = []
    for f in ("assert_cluster_idle", "write_lock", "remove_lock"):
        monkeypatch.setattr(m, f, lambda vm, *a, _f=f, **k: seen.append((_f, vm.name)))
    return seen


@pytest.mark.parametrize("hold", [False, True])
def test_a_stage_held_lock_is_neither_rewritten_nor_removed_by_a_run(tmp_path, monkeypatch, hold):
    write_capacity_files(tmp_path, monkeypatch)
    seen = _fake_cluster(monkeypatch)
    m.run_single(config="DEP", seed=1, placement_mode="v2", governance_config="all", warmup_s=0, measurement_s=1,
                 workload_env={"LAM_STAR": "6", "KAPPA": "1"}, results_subdir="v2", wan_emulation=False,
                 session="NPS-knee-1", arm="DEP", v2=True, hold_lock=hold)
    kinds = {f for f, _ in seen}
    assert "assert_cluster_idle" in kinds  # a foreign lock still stops the run
    assert ("write_lock" in kinds, "remove_lock" in kinds) == (not hold, not hold)


def test_matrix_rows_run_real_inference_at_the_stage_knobs(tmp_path, monkeypatch):
    got = []
    monkeypatch.setattr(m, "run_single", lambda **k: got.append(k) or {"status": "completed"})
    row = mx.build_stage("knee")[0]
    m.run_row(row, lam_star="6", kappa="1.0", epoch_s=2.5, tokens_per_demand=3000.0, session="NPS-knee-1",
              hold_lock=True)
    k = got[0]
    assert k["extra_env"]["WORKER_COMPUTE_BACKEND"] == "endpoint"
    assert (k["extra_env"]["EPOCH_S"], k["extra_env"]["WORKER_INFERENCE_TOKENS_PER_DEMAND"]) == ("2.5", "3000.0")
    assert (k["session"], k["hold_lock"], k["run_id"]) == ("NPS-knee-1", True, row["run_id"])
    assert k["workload_env"]["RHO"] == str(row["rho"]) and k["workload_env"]["LAM_STAR"] == "6"


def test_matrix_cli_takes_epoch_and_tokens_per_demand(tmp_path, monkeypatch):
    path = tmp_path / "k.csv"
    mx.write_csv(mx.build_stage("knee")[:1], path)
    got = []
    monkeypatch.setattr(m, "run_single", lambda **k: got.append(k) or {"status": "completed"})
    monkeypatch.setattr("sys.argv", ["x", "--lam-star", "6", "--kappa", "1", "--matrix", str(path), "--epoch-s", "1.5",
                                     "--tokens-per-demand", "2048"])
    m.main()
    assert got[0]["extra_env"]["EPOCH_S"] == "1.5" and got[0]["extra_env"]["WORKER_INFERENCE_TOKENS_PER_DEMAND"] == "2048.0"


def test_compose_broker_reads_the_run_tokens_per_demand():
    """The centralised placer (b1_v2.placer_from_env) reads these; compose passes only what a service declares."""
    import yaml
    broker = yaml.safe_load((m.DEPLOY_DIR / "docker-compose.vm.yaml").read_text())["services"]["broker"]
    env = {e.split("=", 1)[0] for e in broker["environment"]}
    assert {"WORKER_INFERENCE_TOKENS_PER_DEMAND", "WORKER_LIGHT_MS_PER_DEMAND"} <= env


BLOCK = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('numpy', 'scipy', 'pandas'):
            raise ImportError('blocked on the host: ' + name)
sys.meta_path.insert(0, Block())
"""


def test_host_side_runner_path_needs_no_numpy(tmp_path):
    """VM1's host python has httpx and yaml only: a dry run of a v2 row and of a central row imports nothing more."""
    code = BLOCK + f"""
from scripts import multi_vm_runner as m, experiment_matrix_v2 as mx
from pathlib import Path
m.RESULTS_BASE = Path({str(tmp_path)!r})
for r in (mx.build_stage('knee')[0], mx.build_stage('pilot')[0]):
    m.run_row(r, lam_star='6', kappa='1', epoch_s=2.0, tokens_per_demand=256.0, session='S', dry_run=True)
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, text=True)


# ------------------------------------------------------------------ ruling R4: tuned values; R5: core 0


def test_rows_carrying_tuned_values_reach_the_brokers(monkeypatch):
    got = []
    monkeypatch.setattr(m, "run_single", lambda **k: got.append(k) or {"status": "completed"})
    tuned = {"posted_cap": 20.0, "posted_onset": 0.5, "cbba_parallelism": 4.0}
    for r in mx.apply_tuned(mx.build_stage("pilot")[:1], tuned):
        m.run_row(r, lam_star="6", kappa="1")
    env = got[0]["extra_env"]
    assert (env["POSTED_CAP"], env["POSTED_ONSET"], env["CBBA_PARALLELISM"]) == ("20.0", "0.5", "4.0")


def test_a_rows_own_kappa_overrides_the_cli_kappa(monkeypatch):
    got = []
    monkeypatch.setattr(m, "run_single", lambda **k: got.append(k) or {"status": "completed"})
    m.run_row(mx.build_stage("kappa", delta=1.5)[0], lam_star="7", kappa="1")
    m.run_row(mx.build_stage("pilot")[0], lam_star="7", kappa="1")
    assert [k["workload_env"]["KAPPA"] for k in got] == [str(mx.KAPPA_GRID[0]), "1"]
    with pytest.raises(ValueError, match="kappa"):
        m.run_row(mx.build_stage("pilot")[0], lam_star="7", kappa=None)


def test_matrix_cli_takes_tuned_values(tmp_path, monkeypatch):
    path = tmp_path / "p.csv"
    mx.write_csv(mx.build_stage("pilot")[:2], path)
    (tmp_path / "t.yaml").write_text("posted_cap: 5.0\nposted_onset: 0.0\ncbba_parallelism: 2.0\n")
    got = []
    monkeypatch.setattr(m, "run_single", lambda **k: got.append(k) or {"status": "completed"})
    monkeypatch.setattr("sys.argv", ["x", "--lam-star", "6", "--kappa", "1", "--matrix", str(path),
                                     "--tuned", str(tmp_path / "t.yaml")])
    m.main()
    assert {(k["extra_env"]["POSTED_CAP"], k["extra_env"]["CBBA_PARALLELISM"]) for k in got} == {("5.0", "2.0")}


def test_every_non_inference_container_and_the_tc_agent_run_on_core_0(tmp_path, monkeypatch):
    """Ruling R5: brokers, workers, generators and the tc agent on the control core, the same for every arm."""
    import yaml
    services = yaml.safe_load((m.DEPLOY_DIR / "docker-compose.vm.yaml").read_text())["services"]
    for name, svc in services.items():
        assert svc.get("cpuset") == ("${INFERENCE_CPUSET:-0}" if name == "inference" else m.CONTROL_CPUSET), name
    write_capacity_files(tmp_path, monkeypatch)
    assert f"--cpuset-cpus {m.CONTROL_CPUSET} " in m._v2_broker_launch(m.VMS[0], [], "r", "v2")
    gen = m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=1, warmup_s=0, measurement_s=1, origin="E1",
                                      t0=0.0, epoch_t0=0.0, epoch_s=2.0, workload_env={"LAM_STAR": "6", "KAPPA": "1"})
    assert f"--cpuset-cpus {m.CONTROL_CPUSET} " in gen
    cmds = []
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: cmds.append(cmd) or "")
    m.start_tc_agents(dry_run=True)
    assert all(f"taskset -c {m.CONTROL_CPUSET} python3 -m src.measurement.tc_agent" in c for c in cmds)


def test_core0_busy_share_from_two_proc_stat_lines():
    before = "cpu0 100 0 100 700 100 0 0 0 0 0"
    after = "cpu0 200 0 200 800 100 0 0 0 0 0"   # +200 busy, +100 idle
    assert m.core0_busy(before, after) == pytest.approx(200 / 300)


def test_run_records_core0_utilisation_per_vm(tmp_path, monkeypatch):
    import json
    write_capacity_files(tmp_path, monkeypatch)
    _fake_cluster(monkeypatch)
    ticks = iter(range(1, 100))
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: (f"cpu0 {10 * next(ticks)} 0 0 {10} 0 0 0 0 0 0"
                                                         if "/proc/stat" in cmd else ""))
    m.run_single(config="DEP", seed=1, placement_mode="v2", governance_config="all", warmup_s=0, measurement_s=1,
                 workload_env={"LAM_STAR": "6", "KAPPA": "1"}, results_subdir="v2", wan_emulation=False,
                 session="S", arm="DEP", v2=True, run_id="R")
    doc = json.loads((m.RESULTS_BASE / "v2" / "R" / "core0.json").read_text())
    assert set(doc) == {v.name for v in m.VMS} and all(0 < x <= 1 for x in doc.values())


def test_stale_run_dirs_are_set_aside_on_every_vm_before_a_run(monkeypatch):
    """A rerun of a run id must start empty on every VM: the first testbed smoke's
    directories on vm2/vm3 made the next HBA run append to old epoch logs."""
    import scripts.multi_vm_runner as r
    calls = []
    monkeypatch.setattr(r, "_exec", lambda vm, cmd, **kw: calls.append((vm.name, cmd)) or "")
    r.set_aside_stale_run_dirs("v2", "RUN_X_seed-1")
    assert [vm for vm, _ in calls] == [vm.name for vm in r.VMS]
    for _, cmd in calls:
        assert "results/v2/RUN_X_seed-1" in cmd and "results/v2/.stale/RUN_X_seed-1-" in cmd
        assert cmd.startswith(f"cd {r.REMOTE_PROJECT_DIR} && if [ -e results/v2/RUN_X_seed-1 ]")


def test_worker_kill_rows_check_their_targets_when_the_kill_fires_not_before_the_cluster_exists(monkeypatch):
    """The campaign dry run stopped on an E-F kill row: the target check ran while building the injector, before
    compose created the run's workers, so every real kill row would have stopped too. The check belongs at fire
    time; kill_and_verify then verifies each kill."""
    import scripts.multi_vm_runner as r
    from scripts import run_ablation as ra
    checked, killed = [], []
    monkeypatch.setattr(r, "assert_containers_exist", lambda vm, names, dry_run=False: checked.append((vm.name, names)))
    monkeypatch.setattr(ra, "kill_and_verify", lambda scen, run_dir=None: killed.append(scen) or {})
    fn = r._matrix_failure_fn({"fault": "kill_quarter", "arm": "DEP"}, "RUN_K")
    assert checked == [] and killed == []
    fn()
    assert checked and len(killed) == 1


# ---------------------------------------------------------------- teardown


def _heal_times_out_on_vm2(monkeypatch, trees):
    """vm2's /heal reply times out; ``trees`` is what each read-back of vm2's qdisc shows, in order."""
    def post(vm, path, body=None, timeout=10.0):
        if vm.name == "vm2":
            raise TimeoutError("timed out")
    cmds = []

    def exec_(vm, cmd, **k):
        cmds.append((vm.name, cmd))
        return trees.pop(0) if vm.name == "vm2" and "qdisc show" in cmd else ""
    monkeypatch.setattr(m, "_agent_post", post)
    monkeypatch.setattr(m, "_exec", exec_)
    return cmds


FQ = "qdisc fq_codel 0: root refcnt 2 limit 10240p"
PRIO = "qdisc prio 1: root refcnt 2 bands 5"


def test_a_heal_reply_that_times_out_after_the_agent_healed_is_not_a_failure(monkeypatch):
    cmds = _heal_times_out_on_vm2(monkeypatch, [FQ])  # campaign run 14: the tree was gone at the timeout
    m.stop_tc_agents()
    assert not any("qdisc del" in c for _, c in cmds)


def test_a_tree_left_after_a_failed_heal_is_removed_by_hand(monkeypatch):
    cmds = _heal_times_out_on_vm2(monkeypatch, [PRIO, FQ])
    m.stop_tc_agents()
    assert ("vm2", f"sudo -n tc qdisc del dev {m.WAN_INTERFACE} root") in cmds


def test_a_tree_that_survives_the_hand_removal_fails_the_run(monkeypatch):
    _heal_times_out_on_vm2(monkeypatch, [PRIO, PRIO])
    with pytest.raises(TimeoutError):
        m.stop_tc_agents()


def test_results_are_collected_after_the_cluster_stops(tmp_path, monkeypatch):
    """A broker still ticking while its directory is archived can leave a cut-off last line (tar: file changed)."""
    write_capacity_files(tmp_path, monkeypatch)
    _fake_cluster(monkeypatch)
    order = []
    for f in ("stop_cluster", "collect_results", "fetch_inference_metrics"):
        monkeypatch.setattr(m, f, lambda *a, _f=f, **k: order.append(_f))
    m.run_single(config="DEP", seed=1, placement_mode="v2", governance_config="all", warmup_s=0, measurement_s=1,
                 workload_env={"LAM_STAR": "6", "KAPPA": "1"}, results_subdir="v2", wan_emulation=False,
                 session="NPS-knee-1", arm="DEP", v2=True)
    assert order.index("fetch_inference_metrics") < order.index("stop_cluster") < order.index("collect_results")


def test_a_row_with_a_wan_rtt_shapes_every_pair_at_it_and_tells_the_brokers_and_generators(tmp_path, monkeypatch):
    """E-R: the row's round trip replaces deploy/wan.yaml's for every domain pair: the tc delay tables (rtt / 2 at
    each end), the generators' deadlines (--wan-rtt-ms) and the centralised placer (WAN_RTT_MS); a row without one
    keeps deploy/wan.yaml."""
    got = []
    monkeypatch.setattr(m, "run_single", lambda **k: got.append(k) or {"status": "completed"})
    row = next(r for r in mx.build_extension(1.5) if r["wan_rtt_ms"] == 80.0)
    m.run_row(row, lam_star="6", kappa="1.0", epoch_s=1.5)
    k = got[0]
    assert k["extra_env"]["WAN_RTT_MS"] == "80" and k["workload_env"]["WAN_RTT_MS"] == "80"
    cmd = m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=101, warmup_s=1, measurement_s=1,
                                      origin="E1", t0=0.0, epoch_t0=0.0, epoch_s=1.5, workload_env=k["workload_env"])
    assert "--wan-rtt-ms 80 " in cmd
    plain = m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=101, warmup_s=1, measurement_s=1,
                                        origin="E1", t0=0.0, epoch_t0=0.0, epoch_s=1.5,
                                        workload_env={"LAM_STAR": "6", "KAPPA": "1"})
    assert "--wan-rtt-ms" not in plain
    wan = m.load_wan(rtt_ms=80.0)
    assert {v["rtt_ms"] for v in wan["pairs"].values()} == {80.0}
    assert {d["delay_ms"] for t in m.delay_tables(wan).values() for d in t.values()} == {40.0}
    assert m.load_wan() == m.load_wan(rtt_ms=None)
    got.clear()
    m.run_row(mx.build_campaign(1.5)[0], lam_star="6", kappa="1.0", epoch_s=1.5)
    assert "WAN_RTT_MS" not in got[0]["extra_env"] and "WAN_RTT_MS" not in got[0]["workload_env"]


def test_compose_broker_reads_the_runs_wan_rtt():
    import yaml
    broker = yaml.safe_load((m.DEPLOY_DIR / "docker-compose.vm.yaml").read_text())["services"]["broker"]
    assert "WAN_RTT_MS=${WAN_RTT_MS:-}" in broker["environment"]


def test_the_centralised_placer_and_the_generator_read_the_runs_wan_rtt(tmp_path):
    from src.broker import b1_v2

    wan = m.DEPLOY_DIR / "wan.yaml"
    assert set(b1_v2.rtt_min_from_wan(wan, rtt_ms=80.0).values()) == {0.08}
    assert b1_v2.rtt_min_from_wan(wan, rtt_ms=None) == b1_v2.rtt_min_from_wan(wan)
    assert set(b1_v2.wan_rtt_ms({"WAN_RTT_MS": "80"}) for _ in (0,)) == {80.0}
    assert b1_v2.wan_rtt_ms({"WAN_RTT_MS": ""}) is None and b1_v2.wan_rtt_ms({}) is None
