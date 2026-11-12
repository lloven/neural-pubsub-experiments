"""The multi-process local smoke of the v2 arms (12-PLAN V4c next, stream B): three DomainBroker CLIs, the workers,
one inference server per VM with the tiny model and two edge generators as separate processes on the laptop, then
the replay gates V-1, V-2, V-6 and the inference gate per run. The plan and the summary are pure (fast tests); the
slow test runs the processes."""

from __future__ import annotations

import json

import pytest

from scripts import local_smoke_v2 as ls
from scripts.multi_vm_runner import ARMS

T0, DELTA = 1000.0, 1.0


def _plan(arm="DEP", tmp_path=None):
    return ls.processes(arm, run_dir=str(tmp_path or "/r"), epoch_t0=T0, epoch_s=DELTA)


def test_arms_are_the_six_baselines_and_the_five_switches():
    assert ls.ARMS == ("DEP", "EXA", "CBBA", "HBA", "SL2", "MKT0", "FED0", "LED0", "GOV0", "PX0")
    assert set(ls.ARMS) <= set(ARMS)
    assert ls.warmup_epochs("HBA") > 0 and all(ls.warmup_epochs(a) == 0 for a in ls.ARMS if a != "HBA")


def test_brokers_are_the_cli_on_one_host_with_one_port_each():
    procs = {p.name: p for p in _plan("EXA")}
    addr = ["vm1=127.0.0.1:8080", "vm2=127.0.0.1:8081", "vm3=127.0.0.1:8082"]
    for vm, port in (("vm1", 8080), ("vm2", 8081), ("vm3", 8082)):
        p = procs[f"broker-{vm}"]
        a = p.argv
        assert a[1:4] == ["-m", "src.broker.domain_broker", "--vm"] and a[4] == vm
        assert a[a.index("--port") + 1] == str(port) and p.port == port
        i = a.index("--address")
        assert a[i + 1:i + 4] == addr
        for flag, v in (("--capacity-dir", "deploy/local/capacity"), ("--models", "deploy/local/models.yaml"),
                        ("--run-dir", "/r")):
            assert a[a.index(flag) + 1] == v, flag
        assert p.env["ALLOCATOR"] == "exact" and p.env["EPOCH_T0"] == str(T0) and p.env["EPOCH_S"] == str(DELTA)
        assert p.env["WORKER_INFERENCE_TOKENS_PER_DEMAND"] == str(ls.TOKENS_PER_DEMAND)
    assert "broker-vm4" not in procs


def test_workers_use_their_vms_server_and_broker_and_every_port_is_in_the_band():
    procs = _plan()
    servers = {p.name: p for p in procs if p.name.startswith("inference-")}
    assert sorted(p.port for p in servers.values()) == [18080, 18081, 18082, 18083]
    for vm, s in ((n.split("-")[1], p) for n, p in servers.items()):
        assert s.argv[s.argv.index("--p") + 1] == str(ls.capacity(vm)["p_star"])  # the pool is P*
        assert s.argv[s.argv.index("--epoch-t0") + 1] == str(T0)
    broker_port = {"vm1": 8080, "vm2": 8081, "vm3": 8082, "vm4": 8082}  # vm4's workers register with C's broker
    workers = [p for p in procs if "-worker-" in p.name]
    for vm in ("vm1", "vm2", "vm3", "vm4"):
        mine = [p for p in workers if p.name.startswith(f"{vm}-worker-")]
        assert len(mine) == ls.capacity(vm)["n_w"], vm
        for p in mine:
            a = p.argv
            assert a[a.index("--domain") + 1] == f"d{vm[2:]}"
            assert a[a.index("--broker-url") + 1] == f"http://127.0.0.1:{broker_port[vm]}"
            assert a[a.index("--callback-url") + 1] == f"http://127.0.0.1:{p.port}"
            assert p.env["WORKER_COMPUTE_BACKEND"] == "endpoint"
            assert p.env["WORKER_INFERENCE_ENDPOINT"] == f"http://127.0.0.1:{servers['inference-' + vm].port}"
            assert p.env["WORKER_INFERENCE_SERVICE_CURVE"] == f"deploy/local/capacity/{vm}.json"
    ports = [p.port for p in procs]
    assert len(ports) == len(set(ports))
    assert all(8080 <= p <= 8093 or 18080 <= p <= 18083 for p in ports)


def test_generators_post_to_their_own_edge_on_one_clock(tmp_path):
    gens = {o: ls.generator_argv(o, run_dir=str(tmp_path), seed=5, lam_star=8.0, warmup_s=4.0, duration_s=20.0,
                                 t0=1010.0, epoch_t0=T0, epoch_s=DELTA) for o in ("E1", "E2")}
    for o, port in (("E1", 8080), ("E2", 8081)):
        a = gens[o]
        for flag, v in (("--origin", o), ("--broker-url", f"http://127.0.0.1:{port}"), ("--seed", "5"),
                        ("--warmup", "4.0"), ("--duration", "20.0"), ("--t0", "1010.0"),
                        ("--tokens-per-demand", str(ls.TOKENS_PER_DEMAND)), ("--out-dir", str(tmp_path))):
            assert a[a.index(flag) + 1] == v, (o, flag)
    d = tmp_path / "deploy"  # the generator's deploy dir: topology and WAN table, the local models and fixtures
    for f in ("topology.yaml", "wan.yaml", "models.yaml", "capacity/vm1.json"):
        assert (d / f).exists(), f
    assert gens["E1"][gens["E1"].index("--deploy-dir") + 1] == str(d)


def _gen_rows(tmp_path, origin, rows):
    (tmp_path / f"gen-{origin}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_summary_counts_the_measured_window_and_checks_the_inference_gate(tmp_path):
    t_measure = 1010.0
    _gen_rows(tmp_path, "E1", [
        {"kind": "request", "req_id": "a", "t_offered": 1009.0, "route_id": "x"},  # warm-up: not counted
        {"kind": "request", "req_id": "b", "t_offered": 1010.0, "route_id": "x"},
        {"kind": "request", "req_id": "c", "t_offered": 1011.0, "route_id": None},
        {"kind": "event", "req_id": "b"}])
    _gen_rows(tmp_path, "E2", [{"kind": "request", "req_id": "d", "t_offered": 1012.0, "route_id": "y"},
                               {"kind": "request", "req_id": "e", "t_offered": 1013.0, "error": "boom"}])
    ok = {"p": 1, "epoch_s": 1.0, "max_concurrency": 1,
          "epochs": [{"k": 9, "capacity_thread_s": 1.0, "busy_s": 5.0},  # before the window: not gated
                     {"k": 10, "capacity_thread_s": 1.0, "busy_s": 0.4}]}
    metrics = {f"vm{i}": ok for i in range(1, 5)}
    row = ls.summarize(tmp_path, metrics, t_measure=t_measure, epoch_t0=T0, epoch_s=DELTA, replayed=[])
    assert (row["offered"], row["admitted"], row["post_errors"]) == (4, 2, 1)
    assert row["inference_gate"] == "pass" and row["max_busy_share"] == pytest.approx(0.4)
    bad = {**metrics, "vm3": {**ok, "epochs": [{"k": 11, "capacity_thread_s": 1.0, "busy_s": 1.2}]}}
    assert ls.summarize(tmp_path, bad, t_measure=t_measure, epoch_t0=T0, epoch_s=DELTA,
                        replayed=[])["inference_gate"].startswith("FAIL vm3")
    over = {**metrics, "vm2": {**ok, "max_concurrency": 2}}
    assert ls.summarize(tmp_path, over, t_measure=t_measure, epoch_t0=T0, epoch_s=DELTA,
                        replayed=[])["inference_gate"].startswith("FAIL vm2")


def test_summary_counts_skipped_epochs_and_their_rejections(tmp_path):
    """12-PLAN ruling 1: the run summary counts the epochs the brokers skipped (from the epoch log) and the
    measured requests rejected ``epoch_skipped``."""
    from src.measurement.epoch_log import EpochLog, EpochRecord

    for d, skipped in (("E1", [[], [2, 3]]), ("C", [[], [5]])):
        for k, s in zip((1, 4), skipped):
            EpochLog(tmp_path, d).write(EpochRecord("t", d, k, T0 + k, skipped_epochs=s))
    _gen_rows(tmp_path, "E1", [{"kind": "request", "req_id": "a", "t_offered": 1010.0, "route_id": None,
                                "reject_reason": "epoch_skipped"},
                               {"kind": "request", "req_id": "b", "t_offered": 1010.0, "route_id": None,
                                "reject_reason": "capacity"}])
    _gen_rows(tmp_path, "E2", [])
    row = ls.summarize(tmp_path, {}, t_measure=1010.0, epoch_t0=T0, epoch_s=DELTA, replayed=[])
    assert (row["skipped_epochs"], row["epoch_skipped"]) == (3, 1)


def test_summary_reports_replay_gates_on_measured_epochs_only(tmp_path):
    from scripts.replay.replay import EpochResult
    _gen_rows(tmp_path, "E1", [])
    _gen_rows(tmp_path, "E2", [])
    res = [EpochResult(9, "DEP", 0, 0, 0, 0, 0, True, failures=["V-6 x"]),  # warm-up epoch
           EpochResult(10, "DEP", 0, 0, 0, 0, 0, True), EpochResult(11, "DEP", 0, 0, 0, 0, 0, True)]
    row = ls.summarize(tmp_path, {}, t_measure=1010.0, epoch_t0=T0, epoch_s=DELTA, replayed=res)
    assert (row["epochs"], row["V-1"], row["V-2"], row["V-6"], row["warmup_gate_failures"]) == (2, 0, 0, 0, 1)
    res[2].failures.append("V-1 W_dep 2 > W*(P) 1")
    row = ls.summarize(tmp_path, {}, t_measure=1010.0, epoch_t0=T0, epoch_s=DELTA, replayed=res)
    assert (row["V-1"], row["V-6"]) == (1, 0)


@pytest.mark.slow
def test_multi_process_smoke_dep_and_hba(tmp_path):
    """Processes on the laptop, 20 measured epochs each; the full ten-arm table is scripts/local_smoke_v2.sh."""
    rows = ls.run(["DEP", "HBA"], out_root=tmp_path, epochs=20)
    for r in rows:
        assert r["epochs"] >= 20 and r["offered"] > 0 and r["admitted"] > 0 and r["post_errors"] == 0, r
        assert (r["V-1"], r["V-2"], r["V-6"], r["inference_gate"]) == (0, 0, 0, "pass"), r
    assert ls.ports_in_use() == []


def test_sl2_is_not_replayed_by_the_route_level_gates():
    """SL2 logs stage items outside the proved region; V-1, V-2, V-6 are route-level, so they are n/a there."""
    assert [a for a in ls.ARMS if not ls.replay_applies(a)] == ["SL2"]


def test_led0_overcommitment_is_its_measurement_not_a_smoke_failure():
    """LED0 drops the hold and the within-epoch decrement, so V-1 and V-6 count its over-commitment."""
    row = {"V-1": 0, "V-2": 0, "V-6": 0, "inference_gate": "pass"}
    assert ls.gates_ok({**row, "arm": "DEP"}) and ls.gates_ok({**row, "arm": "SL2", "V-1": "n/a"})
    assert not ls.gates_ok({**row, "arm": "DEP", "V-6": 1})
    assert ls.gates_ok({**row, "arm": "LED0", "V-1": 16, "V-6": 16})
    assert not ls.gates_ok({**row, "arm": "LED0", "V-2": 1}) and not ls.gates_ok({**row, "arm": "LED0", "inference_gate": "FAIL x"})


def test_ledger_off_is_read_from_the_flags_so_a_composed_ablation_arm_is_measured_too():
    """DEPF-LED0 (DEPF with the ledger off) over-commits like LED0; the replay keys it on RESERVATION_LEDGER, so do the gates."""
    row = {"V-1": 296, "V-2": 0, "V-6": 307, "inference_gate": "pass", "arm": "DEPF-LED0"}
    assert ls.gates_ok(row, {"RESERVATION_LEDGER": "off"})
    assert not ls.gates_ok(row, {"RESERVATION_LEDGER": "on"}) and not ls.gates_ok(row)
    assert not ls.gates_ok({**row, "V-2": 1}, {"RESERVATION_LEDGER": "off"})


@pytest.mark.parametrize("arm,mode", [("B1", "b1_v2"), ("RR", "rr_global")])
def test_centralised_arms_are_vm1s_v1_broker_fed_by_both_generators(tmp_path, arm, mode):
    """B1-v2 and rr-global (V-9): one v1 broker on vm1 (oracle mode, every worker registers there) logging its
    decisions into the run dir; both edge generators post to it, on the same seed and clock as the v2 arms."""
    procs = {p.name: p for p in _plan(arm, tmp_path)}
    brokers = [p for n, p in procs.items() if n.startswith("broker-")]
    assert [b.name for b in brokers] == ["broker-vm1"]
    b = brokers[0]
    assert b.argv[1:3] == ["-m", "src.broker.neural_broker"] and b.port == 8080
    assert (b.env["PLACEMENT_MODE"], b.env["EPOCH_LOG_DIR"], b.env["RUN_ID"]) == (mode, str(tmp_path), arm)
    assert b.env["CAPACITY_DIR"] == "deploy/local/capacity" and b.env["WORKER_INFERENCE_MODEL_MAP"] == "deploy/local/models.yaml"
    assert b.env["EPOCH_T0"] == str(T0) and b.env["WORKER_INFERENCE_TOKENS_PER_DEMAND"] == str(ls.TOKENS_PER_DEMAND)
    assert {p.argv[p.argv.index("--broker-url") + 1] for n, p in procs.items() if "-worker-" in n} == {"http://127.0.0.1:8080"}
    for o in ("E1", "E2"):
        a = ls.generator_argv(o, run_dir=str(tmp_path), seed=5, lam_star=8.0, warmup_s=0.0, duration_s=2.0,
                              t0=1010.0, epoch_t0=T0, epoch_s=DELTA, arm=arm)
        assert a[a.index("--broker-url") + 1] == "http://127.0.0.1:8080" and a[a.index("--origin") + 1] == o
    assert ls.broker_ports(arm) == [8080] and ls.broker_ports("DEP") == [8080, 8081, 8082]


def test_summary_reports_g_e_where_the_stage_rows_carry_its_timestamps(tmp_path):
    """G-e per run: mean dispatch lag per model stage and the largest per-VM, per-epoch idle share while a stage
    lagged; n/a where the stage rows lack t_ready (the DomainBroker's, until stream A adds it)."""
    import csv

    _gen_rows(tmp_path, "E1", [])
    _gen_rows(tmp_path, "E2", [])
    metrics = {"vm1": {"p": 1, "epoch_s": DELTA, "epoch_t0": T0, "max_concurrency": 1, "epochs": []}}
    path = tmp_path / "stages-E1.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("stage", "vm", "backend"))
        w.writeheader()
        w.writerow({"stage": "a", "vm": "vm1", "backend": "endpoint"})
    row = ls.summarize(tmp_path, metrics, t_measure=T0, epoch_t0=T0, epoch_s=DELTA, replayed=[])
    assert row["G-e"] == "n/a"
    t = T0 + 0.1
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("stage", "vm", "backend", "t_ready", "t_send", "server_t0", "server_t1"))
        w.writeheader()
        w.writerow({"stage": "a", "vm": "vm1", "backend": "endpoint", "t_ready": t, "t_send": t + 0.01 * DELTA,
                    "server_t0": t + 0.01 * DELTA, "server_t1": t + 0.02 * DELTA})
    row = ls.summarize(tmp_path, metrics, t_measure=T0, epoch_t0=T0, epoch_s=DELTA, replayed=[])
    assert row["G-e"]["mean_lag_ms"] == pytest.approx(10 * DELTA)
    assert row["G-e"]["max_share"] == pytest.approx(0.01) and row["G-e"]["stages"] == 1
