"""Runner wiring of the v2 arms (12-PLAN V4c, stream B): the DomainBroker on vm1, vm2 and vm3 (none on vm4) behind
one command function, and one generator per edge posting to its own ingress. No real ssh, Docker or HTTP."""

from __future__ import annotations

import pytest

from scripts import multi_vm_runner as m
from tests.capacity_fixture import write_capacity_files

V2_ARMS = ("DEP", "EXA", "CBBA", "HBA", "SL2", "MKT0", "DEPF", "FED0", "LED0", "GOV0", "PX0")
W = {"LAM_STAR": "6", "KAPPA": "1.0"}


@pytest.fixture
def n_w(tmp_path, monkeypatch):
    return write_capacity_files(tmp_path, monkeypatch)


def _calls(monkeypatch):
    calls = []
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: calls.append((vm.name, cmd)) or "")
    return calls


@pytest.mark.parametrize("name", V2_ARMS)
def test_config_map_has_every_v2_arm_on_the_domain_broker(name):
    cfg = m.CONFIG_MAP[name]
    assert cfg["v2"] is True and not cfg.get("oracle_mode")
    assert cfg["arm"] in m.ARMS
    assert m.ARMS[cfg["arm"]] == {"DEP": {}, "EXA": {"ALLOCATOR": "exact"}, "CBBA": {"ALLOCATOR": "cbba"},
                                  "HBA": {"ALLOCATOR": "hormone"}, "SL2": {"ARM": "SL2"},
                                  "MKT0": {"ALLOCATOR": "capacity_first_fit"},
                                  "DEPF": {"ALLOCATOR": "posted_first_fit"}, "FED0": {"FEDERATION": "off"},
                                  "LED0": {"RESERVATION_LEDGER": "off"}, "GOV0": {"GOVERNANCE": "off"},
                                  "PX0": {"PRICES": "fixed"}}[name]


def test_v2_broker_cmd_is_the_broker_cli():
    assert m.v2_broker_cmd("vm2", "DEP_seed-3", "v2") == (
        "python -m src.broker.domain_broker --vm vm2 --run-dir /results/v2/DEP_seed-3 --run-id DEP_seed-3")


def test_v2_broker_on_vm1_vm2_vm3_only_and_workers_from_compose(n_w, monkeypatch):
    calls = _calls(monkeypatch)
    m.start_cluster(placement_mode="v2", v2=True, extra_env={"EPOCH_T0": "123"}, run_id="r", results_subdir="v2",
                    dry_run=True)
    brokers = {vm: c for vm, c in calls if m.v2_broker_cmd(vm, "r", "v2") in c}
    assert set(brokers) == {"vm1", "vm2", "vm3"}
    for vm, c in brokers.items():
        assert f"--name {m.V2_BROKER_CONTAINER}" in c and "--network=host" in c
        env_file = {v.name: v.env_file for v in m.VMS}[vm]
        assert f"--env-file deploy/{env_file}" in c  # VMn_IP and BROKER_PORT: the peers' addresses
        assert "-e EPOCH_T0=123" in c and "/app/deploy" in c  # the run's env and the deploy files reach it
    ups = {vm: c.split(" up -d ", 1)[1].split() for vm, c in calls if " up -d " in c}
    assert set(ups) == {"vm1", "vm2", "vm3", "vm4"}
    for vm, services in ups.items():
        assert services == [f"worker-{i}" for i in range(n_w[vm])], vm  # never the v1 compose broker


def test_the_broker_command_is_one_function(n_w, monkeypatch):
    calls = _calls(monkeypatch)
    monkeypatch.setattr(m, "v2_broker_cmd", lambda vm, run_id, sub: f"python -m stream_a_cli --where {vm} {run_id}")
    m.start_cluster(placement_mode="v2", v2=True, run_id="r", dry_run=True)
    assert sum("python -m stream_a_cli --where vm" in c and c.endswith(" r") for _, c in calls) == 3
    with pytest.raises(ValueError, match="run_id"):  # a v2 broker without its run directory logs nowhere
        m.start_cluster(placement_mode="v2", v2=True, dry_run=True)


def test_stop_cluster_removes_the_v2_broker_everywhere(monkeypatch):
    calls = _calls(monkeypatch)
    m.stop_cluster(dry_run=True)
    assert {vm for vm, c in calls if f"docker rm -f {m.V2_BROKER_CONTAINER}" in c} == {v.name for v in m.VMS}


def test_edge_generator_cmd():
    cmd = m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=5, warmup_s=10, measurement_s=60,
                                      origin="E2", t0=1000.0, epoch_t0=990.0, epoch_s=2.0,
                                      workload_env={**W, "WORKLOAD": "W5", "DYNAMIC_F": "0.3"})
    for part in ("-m src.workload.edge_generator", "--origin E2", "--broker-url http://localhost:8080",
                 "--seed 5", "--workload W5", "--lam-star 6", "--kappa 1.0", "--dynamic-f 0.3", "--warmup 10",
                 "--duration 60", "--t0 1000.0", "--epoch-t0 990.0", "--epoch-s 2.0",
                 "--out-dir /results/v2/r", "--name npubsub-gen-E2", "/app/deploy"):
        assert part in cmd, part
    for missing in ("LAM_STAR", "KAPPA"):  # asserted, never defaulted
        with pytest.raises(ValueError, match=missing):
            m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=5, warmup_s=0, measurement_s=1,
                                        origin="E1", t0=0.0, epoch_t0=0.0, epoch_s=2.0,
                                        workload_env={k: v for k, v in W.items() if k != missing})


def test_run_single_v2_starts_one_generator_per_edge_on_its_vm(tmp_path, monkeypatch, n_w):
    calls = _calls(monkeypatch)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    starts = []
    monkeypatch.setattr(m, "start_cluster", lambda *a, **k: starts.append(k))
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    monkeypatch.setattr(m, "verify_host_flags", lambda *a, **k: None)
    for f in ("stop_cluster", "collect_results"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    m.run_single(config="DEP", seed=7, placement_mode="v2", governance_config="all", warmup_s=0, measurement_s=5,
                 workload_env=W, results_subdir="v2", wan_emulation=False, session="NPS-test", arm="DEP", v2=True)
    assert starts[0]["v2"] is True
    assert (starts[0]["run_id"], starts[0]["results_subdir"]) == ("DEP_seed-7", "v2")  # brokers log to the run dir
    gens = [(vm, c) for vm, c in calls if "src.workload.edge_generator" in c]
    assert sorted((vm, c.split("--origin ")[1].split()[0]) for vm, c in gens) == [("vm1", "E1"), ("vm2", "E2")]
    for flag in ("--seed", "--t0", "--epoch-t0"):  # one offered clock and one sequence for both generators
        assert len({c.split(f"{flag} ")[1].split()[0] for _, c in gens}) == 1, flag
    assert all("--broker-url http://localhost:8080" in c for _, c in gens)
    assert not any("src.workload.generator" in c for _, c in calls)  # the v1 generator is not run


def test_cli_passes_v2_and_the_generator_knobs(monkeypatch):
    got = {}
    monkeypatch.setattr(m, "run_single", lambda **k: got.update(k))
    monkeypatch.setattr("sys.argv", ["x", "--config", "EXA", "--seed", "3", "--lam-star", "6", "--kappa", "1.5",
                                     "--workload", "W5", "--dynamic-f", "0.1"])
    m.main()
    assert got["v2"] is True and got["arm"] == "EXA"
    assert got["workload_env"] == {"LAM_STAR": "6", "KAPPA": "1.5", "WORKLOAD": "W5", "RHO": "1.0",
                                   "DYNAMIC_F": "0.1", "DEADLINE": "tight"}


def test_sl2_is_the_v2_stage_level_arm_and_labelled_outside_the_region(tmp_path, monkeypatch, n_w):
    assert m.CONFIG_MAP["SL2"]["arm"] == "SL2" and "SL-v2" not in m.CONFIG_MAP
    _calls(monkeypatch)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    for f in ("start_cluster", "stop_cluster", "collect_results", "verify_host_flags", "_run_edge_generators"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    m.run_single(config="SL2", seed=1, placement_mode="v2", governance_config="all", warmup_s=0, measurement_s=1,
                 workload_env=W, results_subdir="v2", wan_emulation=False, session="NPS-test", arm="SL2", v2=True)
    import json
    [run] = (tmp_path / "results" / "v2").iterdir()
    assert run.name == "SL2_seed-1_outside-region"
    assert json.loads((run / "flags.json").read_text())["outside_proved_region"] is True


def _flags_of_run(tmp_path, monkeypatch, extra_env, arm="HBA", seed=4):
    import json
    _calls(monkeypatch)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    starts = []
    monkeypatch.setattr(m, "start_cluster", lambda *a, **k: starts.append(k))
    for f in ("stop_cluster", "collect_results", "verify_host_flags", "_run_edge_generators"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    m.run_single(config=arm, seed=seed, placement_mode="v2", governance_config="all", warmup_s=0, measurement_s=1,
                 workload_env=W, results_subdir="v2", wan_emulation=False, session="NPS-test", arm=arm, v2=True,
                 extra_env=extra_env)
    [run] = (tmp_path / "results" / "v2").iterdir()
    return json.loads((run / "flags.json").read_text()), starts[0]["extra_env"]


def test_hba_seed_and_cbba_knobs_reach_the_brokers_and_flags_json(tmp_path, monkeypatch, n_w):
    from src.market.cbba import DEFAULT_MAX_ROUNDS
    flags, env = _flags_of_run(tmp_path, monkeypatch, {"HBA_SEED": "9", "CBBA_PARALLELISM": "2.5",
                                                       "CBBA_MAX_ROUNDS": "40"})
    for k, v in (("HBA_SEED", "9"), ("CBBA_PARALLELISM", "2.5"), ("CBBA_MAX_ROUNDS", "40")):
        assert flags[k] == env[k] == v, k


def test_hba_seed_defaults_to_the_run_seed_and_cbba_knobs_to_the_broker_defaults(tmp_path, monkeypatch, n_w):
    from src.market.cbba import DEFAULT_MAX_ROUNDS
    flags, env = _flags_of_run(tmp_path, monkeypatch, None, seed=4)
    assert {k: flags[k] for k in ("HBA_SEED", "CBBA_PARALLELISM", "CBBA_MAX_ROUNDS")} == {
        "HBA_SEED": "4", "CBBA_PARALLELISM": "1.0", "CBBA_MAX_ROUNDS": str(DEFAULT_MAX_ROUNDS)}
    assert {k: env[k] for k in flags if k in ("HBA_SEED", "CBBA_PARALLELISM", "CBBA_MAX_ROUNDS")} == {
        k: flags[k] for k in ("HBA_SEED", "CBBA_PARALLELISM", "CBBA_MAX_ROUNDS")}


def test_cli_passes_the_hba_seed_and_cbba_knobs(monkeypatch):
    got = {}
    monkeypatch.setattr(m, "run_single", lambda **k: got.update(k))
    monkeypatch.setattr("sys.argv", ["x", "--config", "CBBA", "--seed", "3", "--lam-star", "6", "--kappa", "1",
                                     "--hba-seed", "11", "--cbba-parallelism", "2", "--cbba-max-rounds", "50"])
    m.main()
    assert got["extra_env"] == {"HBA_SEED": "11", "CBBA_PARALLELISM": "2", "CBBA_MAX_ROUNDS": "50"}
    monkeypatch.setattr("sys.argv", ["x", "--config", "CBBA", "--seed", "3", "--lam-star", "6", "--kappa", "1"])
    m.main()
    assert got["extra_env"] == {}  # unset knobs take run_single's defaults (recorded in flags.json)


def test_local_capacity_fixtures_are_never_shipped_to_the_vms():
    assert "deploy/local/capacity" in m._RSYNC_EXCLUDES


@pytest.mark.parametrize("level", ["tight", "relaxed", None])
def test_deadline_level_recorded(tmp_path, monkeypatch, n_w, level):
    """The E-A deadline factor (12-PLAN ruling 2): --deadline reaches both generators, flags.json and the manifest;
    unset is tight (M-3)."""
    import json
    got = {}
    monkeypatch.setattr(m, "run_single", lambda **k: got.update(k))
    monkeypatch.setattr("sys.argv", ["x", "--config", "EXA", "--seed", "3", "--lam-star", "6", "--kappa", "1"]
                        + (["--deadline", level] if level else []))
    m.main()
    want = level or "tight"
    assert got["workload_env"]["DEADLINE"] == want
    monkeypatch.undo()

    calls = _calls(monkeypatch)
    monkeypatch.setattr(m, "_tree_dirty", lambda: False)  # undo() dropped conftest's stub too
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    for f in ("start_cluster", "stop_cluster", "collect_results", "verify_host_flags"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    m.run_single(config="EXA", seed=3, placement_mode="v2", governance_config="all", warmup_s=0, measurement_s=1,
                 workload_env=got["workload_env"], results_subdir="v2", wan_emulation=False, session="NPS-test",
                 arm="EXA", v2=True)
    [run] = (tmp_path / "results" / "v2").iterdir()
    assert json.loads((run / "flags.json").read_text())["deadline"] == want
    assert json.loads((run / "manifest.json").read_text())["deadline"] == want
    gens = [c for _, c in calls if "src.workload.edge_generator" in c]
    assert len(gens) == 2 and all(f"--deadline {want}" in c for c in gens)


def test_edge_generator_takes_the_deadline_level():
    from src.workload import edge_generator as eg
    base = ["--origin", "E1", "--seed", "1", "--lam-star", "6", "--kappa", "1", "--duration", "1", "--t0", "0",
            "--epoch-t0", "0", "--out-dir", "x"]
    assert eg._parse_args(base).deadline == "tight"
    assert eg._parse_args(base + ["--deadline", "relaxed"]).deadline == "relaxed"
    with pytest.raises(SystemExit):
        eg._parse_args(base + ["--deadline", "loose"])


def _matrix(tmp_path, rows):
    from scripts import experiment_matrix_v2 as mx
    path = tmp_path / "matrix.csv"
    mx.write_csv(rows, path)
    return path


def _matrix_main(monkeypatch, argv):
    got = []
    monkeypatch.setattr(m, "run_single", lambda **k: got.append(k) or {"status": "completed"})
    monkeypatch.setattr("sys.argv", ["x", "--lam-star", "6", "--kappa", "1"] + argv)
    m.main()
    return got


def test_resume_skips_completed(tmp_path, monkeypatch):
    """--matrix runs the selected rows in order with the row's run id and factors; --resume skips a run id whose
    manifest says completed, and re-runs an aborted or failed one."""
    import json
    from scripts import experiment_matrix_v2 as mx
    rows = [r for r in mx.build("right-sized") if r["experiment"] == "E-G" and r["seed"] in (101, 102)]
    path = _matrix(tmp_path, rows)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    done, aborted = rows[0]["run_id"], rows[1]["run_id"]
    for rid, status in ((done, "completed"), (aborted, "aborted")):
        (tmp_path / "results" / "v2" / rid).mkdir(parents=True)
        (tmp_path / "results" / "v2" / rid / "manifest.json").write_text(json.dumps({"status": status}))

    got = _matrix_main(monkeypatch, ["--matrix", str(path), "--resume"])
    assert [k["run_id"] for k in got] == [r["run_id"] for r in rows if r["run_id"] != done]
    k, r = got[0], rows[1]
    assert (k["config"], k["arm"], k["seed"], k["v2"], k["results_subdir"]) == (r["arm"], r["arm"], r["seed"], True, "v2")
    assert k["workload_env"] == {"LAM_STAR": "6", "KAPPA": "1", "WORKLOAD": "W5", "RHO": str(r["rho"]),
                                 "DYNAMIC_F": str(r["dynamic_f"]), "DEADLINE": "tight",
                                 "MISREPORT": "none", "MISREPORT_FRACTION": "0.2"}
    assert (k["warmup_s"], k["measurement_s"]) == (r["warmup_s"], r["measurement_s"])

    assert len(_matrix_main(monkeypatch, ["--matrix", str(path)])) == len(rows)  # without --resume: every row


def test_matrix_select_expression(tmp_path, monkeypatch):
    from scripts import experiment_matrix_v2 as mx
    path = _matrix(tmp_path, mx.build("right-sized"))
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    got = _matrix_main(monkeypatch, ["--matrix", str(path), "--select",
                                     "experiment == 'E-G' and dynamic_f == 0.3 and seed <= 102"])
    assert len(got) == 2 * 2 and {k["workload_env"]["DYNAMIC_F"] for k in got} == {"0.3"}


def test_matrix_refuses_rows_it_cannot_run_before_starting(tmp_path, monkeypatch):
    """A row whose treatment the runner cannot apply fails the whole selection up front, never silently."""
    from scripts import experiment_matrix_v2 as mx
    rows = mx.build("full")
    for expr in ("arm == 'LOC'", "refresh == '4x'", "experiment == 'E-S'", "fault == 'kill_half_cloud'"):
        path = _matrix(tmp_path, rows)
        with pytest.raises(SystemExit, match="cannot run"):
            _matrix_main(monkeypatch, ["--matrix", str(path), "--select", f"({expr}) or experiment == 'E-G'"])
    with pytest.raises(SystemExit, match="cannot run"):  # a real partition needs the tc agents
        _matrix_main(monkeypatch, ["--matrix", str(path), "--no-wan", "--select", "fault == 'partition_e1_c' and arm == 'DEP'"])


def test_matrix_wires_faults_and_template(tmp_path, monkeypatch):
    from scripts import experiment_matrix_v2 as mx
    rows = mx.build("right-sized")
    path = _matrix(tmp_path, rows)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    monkeypatch.setattr(m, "assert_containers_exist", lambda *a, **k: None)
    monkeypatch.setattr(m, "worker_containers", lambda vm: [f"w{i}" for i in range(4)])
    got = _matrix_main(monkeypatch, ["--matrix", str(path), "--select", "seed == 101 and arm == 'DEP' and "
                                     "experiment in ('E-E', 'E-F', 'E-D')"])
    faults = [k for k in got if k["failure_fn"] is not None]
    assert len(faults) == 4 and all(k["wan_emulation"] for k in got)  # broker kill, partition, two kill levels
    cqi = [k for k in got if k["workload_env"].get("TEMPLATE")]
    assert len(cqi) == 1 and cqi[0]["workload_env"]["TEMPLATE"] == "cqi_chain"


def test_edge_generator_takes_a_single_template():
    from src.workload import edge_generator as eg
    from src.workload import schedules as ws
    base = ["--origin", "E1", "--seed", "1", "--lam-star", "6", "--kappa", "1", "--duration", "1", "--t0", "0",
            "--epoch-t0", "0", "--out-dir", "x"]
    assert eg._parse_args(base).template is None
    assert eg._parse_args(base + ["--template", "cqi_chain"]).template == "cqi_chain"
    assert ws.workload("W0", 6.0, template="cqi_chain")["mix"].at(100.0) == {"cqi_chain": 1.0}
    with pytest.raises(KeyError):
        ws.workload("W0", 6.0, template="nope")
    cmd = m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=5, warmup_s=10, measurement_s=60,
                                      origin="E2", t0=1.0, epoch_t0=0.0, epoch_s=2.0,
                                      workload_env={**W, "TEMPLATE": "cqi_chain"})
    assert "--template cqi_chain" in cmd
    assert "--template" not in m._build_edge_generator_cmd(run_id="r", results_subdir="v2", seed=5, warmup_s=10,
                                                           measurement_s=60, origin="E2", t0=1.0, epoch_t0=0.0,
                                                           epoch_s=2.0, workload_env=W)


def test_matrix_tuning_rows_set_the_posted_cap_and_onset(tmp_path, monkeypatch):
    """Stream A: the DomainBroker CLI reads POSTED_CAP and POSTED_ONSET, so the posted cap/onset grid runs."""
    from scripts import experiment_matrix_v2 as mx
    rows = mx.build_tuning()
    path = _matrix(tmp_path, rows)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    got = _matrix_main(monkeypatch, ["--matrix", str(path), "--select", "knob == 'parallelism'"])
    assert [k["extra_env"]["CBBA_PARALLELISM"] for k in got] == [str(r["parallelism"]) for r in rows
                                                                  if r["knob"] == "parallelism"]
    got = _matrix_main(monkeypatch, ["--matrix", str(path)])
    want = [(str(r["cap"]), str(r["onset"])) for r in rows if r["knob"] == "posted_cap_onset"]
    assert [(k["extra_env"]["POSTED_CAP"], k["extra_env"]["POSTED_ONSET"]) for k in got
            if "POSTED_CAP" in k["extra_env"]] == want and len(want) == len(mx.POSTED_CAPS) * len(mx.POSTED_ONSETS) * len(mx.TUNING_SEEDS)


def test_posted_cap_and_onset_reach_the_brokers_and_flags_json(tmp_path, monkeypatch, n_w):
    from src.market.pricing import DEFAULT_MAX_FACTOR
    flags, env = _run_of(tmp_path / "a", monkeypatch, extra_env={"POSTED_CAP": "20.0", "POSTED_ONSET": "0.5"})
    assert (flags["POSTED_CAP"], flags["POSTED_ONSET"]) == (env["POSTED_CAP"], env["POSTED_ONSET"]) == ("20.0", "0.5")
    flags, env = _run_of(tmp_path / "b", monkeypatch)  # the broker's defaults, recorded
    assert (flags["POSTED_CAP"], flags["POSTED_ONSET"]) == (str(DEFAULT_MAX_FACTOR), "0.0")


def test_b1_rr_rows_no_longer_refused(tmp_path, monkeypatch, n_w):
    """Gate V-9 holds for the centralised arms (12-PLAN BINDING ruling 1): their rows run on the v2 edge generators,
    which post to vm1's broker, and the broker logs its decisions into the run directory."""
    from scripts import experiment_matrix_v2 as mx
    run_single = m.run_single  # _matrix_main stubs it
    rows = [r for r in mx.build("right-sized") if r["arm"] in ("B1", "RR", "B1C")]
    # E-E's broker kill on a centralised arm kills vm1's central broker (BINDING ruling 4): no row is refused.
    assert len(rows) == 227 + 20 and all(m.matrix_refusal(r) is None for r in rows)
    path = _matrix(tmp_path, rows)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    got = _matrix_main(monkeypatch, ["--matrix", str(path), "--select", "seed == 101 and fault == 'none'"])
    assert {(k["config"], k["oracle_mode"], k["v2"]) for k in got} == {
        ("B1-v2", True, False), ("rr-global", True, False), ("B1-continuous", True, False)}
    assert {k["placement_mode"] for k in got} == {"b1_v2", "rr_global", "b1_continuous"}

    # run_single of a centralised arm: v2 generators on their own VMs posting to vm1, the epoch log in the run dir.
    calls = _calls(monkeypatch)
    starts = []
    monkeypatch.setattr(m, "start_cluster", lambda *a, **k: starts.append(k))
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    monkeypatch.setattr(m, "verify_host_flags", lambda *a, **k: None)
    for f in ("stop_cluster", "collect_results"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    run_single(config="B1-v2", seed=7, placement_mode="b1_v2", governance_config="all", warmup_s=0,
                 measurement_s=5, workload_env=W, results_subdir="v2", wan_emulation=False, session="NPS-test",
                 oracle_mode=True)
    gens = [(vm, c) for vm, c in calls if "src.workload.edge_generator" in c]
    vm1 = next(v for v in m.VMS if v.name == "vm1")
    assert sorted((vm, c.split("--origin ")[1].split()[0]) for vm, c in gens) == [("vm1", "E1"), ("vm2", "E2")]
    assert all(f"--broker-url http://{vm1.ip}:8080" in c for vm, c in gens if vm == "vm2")
    assert not any("src.workload.generator " in c for _, c in calls)
    assert starts[0]["oracle_mode"] and starts[0]["extra_env"]["EPOCH_LOG_DIR"] == "/results/v2/B1-v2_seed-7"
    assert starts[0]["extra_env"]["RUN_ID"] == "B1-v2_seed-7"
    import json
    flags = json.loads((tmp_path / "results" / "v2" / "B1-v2_seed-7" / "flags.json").read_text())
    assert (flags["placement_mode"], flags["capacity_semantics"]) == ("b1_v2", "epoch")
    run_single(config="B1-continuous", seed=7, placement_mode="b1_continuous", governance_config="all", warmup_s=0,
               measurement_s=5, workload_env=W, results_subdir="v2", wan_emulation=False, session="NPS-test",
               oracle_mode=True)
    flags = json.loads((tmp_path / "results" / "v2" / "B1-continuous_seed-7" / "flags.json").read_text())
    assert (flags["config"], flags["capacity_semantics"]) == ("B1-continuous", "continuous")
    assert starts[1]["extra_env"]["EPOCH_LOG_DIR"] == "/results/v2/B1-continuous_seed-7"   # a centralised arm


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global", "b1_continuous"])
def test_centralised_arms_accept_direct(tmp_path, monkeypatch, n_w, mode):
    """12-PLAN section 13 package 1: the centralised arms run on either data plane like the v2 arms (default
    direct), the value sent to the VMs, recorded in flags.json and in the broker's epoch-log flags."""
    import json

    from src.broker.neural_broker import BrokerConfig, NeuralBroker
    from tests.b1_fixture import placer

    _calls(monkeypatch)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    starts = []
    monkeypatch.setattr(m, "start_cluster", lambda *a, **k: starts.append(k))
    for f in ("stop_cluster", "collect_results", "verify_host_flags", "_run_edge_generators"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    for i, plane in enumerate(("direct", "broker", None)):
        m.run_single(config=f"C{i}", seed=7, placement_mode=mode, governance_config="all", warmup_s=0,
                     measurement_s=5, workload_env=W, results_subdir="v2", wan_emulation=False, session="NPS-test",
                     oracle_mode=True, extra_env={"DATA_PLANE": plane} if plane else None)
        flags = json.loads((tmp_path / "results" / "v2" / f"C{i}_seed-7" / "flags.json").read_text())
        assert flags["DATA_PLANE"] == starts[-1]["extra_env"]["DATA_PLANE"] == (plane or "direct")
    for plane in ("direct", "broker"):  # the broker records the run's plane, not a fixed one
        monkeypatch.setenv("DATA_PLANE", plane)
        b = NeuralBroker(BrokerConfig(domain_id="E1", broker_id="b-vm1", placement_mode=mode))
        b.central = placer(mode)
        assert b._central_log.flags["DATA_PLANE"] == plane and b.data_plane == plane


def test_compose_broker_takes_the_epoch_log_dir_and_the_deploy_files():
    import yaml
    broker = yaml.safe_load((m.DEPLOY_DIR / "docker-compose.vm.yaml").read_text())["services"]["broker"]
    assert "EPOCH_LOG_DIR=${EPOCH_LOG_DIR:-}" in broker["environment"]
    assert "RUN_ID=${RUN_ID:-}" in broker["environment"]
    assert "./:/app/deploy:ro" in broker["volumes"]  # placer_from_env reads topology, capacity and models there


def test_e_e_central_kill_targets_vm1_broker(monkeypatch):
    """E-E (12-PLAN BINDING ruling 4): a centralised arm's broker kill kills vm1's central broker (the compose
    broker, no restart policy) at the market arms' measurement second; the market arms still kill vm2's broker."""
    from scripts import experiment_matrix_v2 as mx
    ee = [r for r in mx.build("right-sized") if r["experiment"] == "E-E" and r["fault"] == "broker_kill"]
    central = [r for r in ee if r["arm"] in m.CENTRALISED]
    market = [r for r in ee if r["arm"] not in m.CENTRALISED]
    assert central and market and all(m.matrix_refusal(r) is None for r in ee)
    kills, clock = [], iter(range(100, 10_000, 10))
    monkeypatch.setattr(m.time, "time", lambda: float(next(clock)))
    monkeypatch.setattr(m, "inject_remote_kill", lambda vm, c, delay_s=0, dry_run=False: kills.append((vm, c, delay_s))
                        or m.time.time())  # the kill is confirmed at this reading
    for r in central:  # the record names the origins that lost their broker (the gates exempt them after the kill)
        t_call = next(clock)
        [ev] = m._matrix_failure_fn(r, r["run_id"])()
        assert kills.pop() == (m.VMS[0], m.BROKER_CONTAINER, 0)  # the injector waits for fault_at_s, not the kill
        assert ev["broker_kill"] == m.BROKER_CONTAINER and ev["origins"] == ["E1", "E2"]
        assert ev["t_sent"] == t_call + 10 < t_call + 20 < ev["t"]  # stamped once the kill is confirmed, not before
    for r in market:
        [ev] = m._matrix_failure_fn(r, r["run_id"])()
        assert kills.pop() == (m.VMS[1], m.V2_BROKER_CONTAINER, 0) and ev["origins"] == ["E2"]


def _run_of(tmp_path, monkeypatch, *, workload_env=W, extra_env=None, arm="DEP"):
    """(flags.json, the brokers' extra_env) of one dry v2 run (stream A, V-5 and the posted cap/onset)."""
    import json
    _calls(monkeypatch)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path / "results")
    starts = []
    monkeypatch.setattr(m, "start_cluster", lambda *a, **k: starts.append(k))
    for f in ("stop_cluster", "collect_results", "verify_host_flags", "_run_edge_generators"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    m.run_single(config=arm, seed=4, placement_mode="v2", governance_config="all", warmup_s=0, measurement_s=1,
                 workload_env=workload_env, results_subdir="v2", wan_emulation=False, session="NPS-test", arm=arm,
                 v2=True, extra_env=extra_env)
    [run] = (tmp_path / "results" / "v2").iterdir()
    return json.loads((run / "flags.json").read_text()), starts[0]["extra_env"]


def test_single_template_run_tells_the_brokers_what_it_offers(tmp_path, monkeypatch, n_w):
    """V-5 (12-PLAN V15 ruling 1): a single-template row's brokers pack only that template's recipes."""
    flags, env = _run_of(tmp_path / "a", monkeypatch, workload_env={**W, "TEMPLATE": "cqi_chain"})
    assert env["OFFERED_TEMPLATES"] == flags["OFFERED_TEMPLATES"] == "cqi_chain"
    flags, env = _run_of(tmp_path / "b", monkeypatch)
    assert "OFFERED_TEMPLATES" not in env and flags["OFFERED_TEMPLATES"] == "all"


def test_inference_metrics_of_every_vm_are_saved_with_the_run(tmp_path, monkeypatch):
    """G-a and G-d (planning/16 section 2 item 5) read each VM's server accounts: fetched before the teardown."""
    import json
    metrics = {"p": 2, "epoch_s": 2.0, "max_concurrency": 2, "epochs": []}
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: json.dumps({**metrics, "vm": vm.name})
                        if "18080/metrics" in cmd else "")
    m.fetch_inference_metrics(tmp_path)
    got = json.loads((tmp_path / "inference-metrics.json").read_text())
    assert set(got) == {vm.name for vm in m.VMS} and all(got[v]["vm"] == v for v in got)
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: "")  # a VM without a server (or a dry run): omitted
    m.fetch_inference_metrics(tmp_path / "b", dry_run=True)
    assert json.loads((tmp_path / "b" / "inference-metrics.json").read_text()) == {}


def test_run_fetches_inference_metrics_before_teardown(tmp_path, monkeypatch, n_w):
    order = []
    monkeypatch.setattr(m, "fetch_inference_metrics", lambda run_dir, **k: order.append(("fetch", run_dir.name)))
    _run_of(tmp_path, monkeypatch)
    assert order == [("fetch", "DEP_seed-4")]


def test_stale_peer_epochs_reaches_the_brokers_and_flags_json(tmp_path, monkeypatch, n_w):
    flags, env = _flags_of_run(tmp_path, monkeypatch, None)
    assert flags["STALE_PEER_EPOCHS"] == env["STALE_PEER_EPOCHS"] == "2"
    flags, env = _flags_of_run(tmp_path / "b", monkeypatch, {"STALE_PEER_EPOCHS": "3"})
    assert flags["STALE_PEER_EPOCHS"] == env["STALE_PEER_EPOCHS"] == "3"


def test_partition_lasts_the_rows_fault_s_and_old_rows_without_times_are_refused():
    from scripts import experiment_matrix_v2 as mx
    [r] = [r for r in mx.build_stage("smoke") if r["fault"] == "partition_e1_c"]
    fn = m._matrix_failure_fn(r, r["run_id"])
    assert fn.func is m.inject_partition and fn.keywords["delay_s"] == 0 and fn.keywords["duration_s"] == r["fault_s"]
    assert m.matrix_refusal(r) is None
    assert "fault_at_s" in m.matrix_refusal({**r, "fault_at_s": None})
    assert "measurement_s - 60" in m.matrix_refusal({**r, "fault_at_s": 200.0})


def test_the_fault_fires_fault_at_s_into_the_measurement_window_and_is_recorded(monkeypatch, tmp_path):
    """Anchored to the window (generator t0 + warm-up), not to the injector's start; faults.json records it."""
    import json
    import time
    for f in ("start_cluster", "stop_cluster", "collect_results", "verify_host_flags"):
        monkeypatch.setattr(m, f, lambda *a, **k: None)
    monkeypatch.setattr(m, "wait_for_federation", lambda **k: True)
    monkeypatch.setattr(m, "_exec", lambda *a, **k: "")
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path)
    t0 = time.time() + 0.3

    def gens(*a, **k):
        a[7]["generator_t0"] = t0  # the manifest
        time.sleep(1.0)
    monkeypatch.setattr(m, "_run_edge_generators", gens)
    fired = []
    m.run_single(config="DEP", seed=1, placement_mode="v2", governance_config="all", warmup_s=0.2,
                 measurement_s=3, workload_env=W, results_subdir="v2", wan_emulation=False, session="NPS-test",
                 arm="DEP", v2=True, failure_fn=lambda: fired.append(time.time()) or [], fault_at_s=0.25,
                 fault_s=0.5, run_id="r")
    assert fired and fired[0] >= t0 + 0.2 + 0.25 - 0.01
    rec = json.loads((tmp_path / "v2" / "r" / "faults.json").read_text())
    assert rec["t_window"] == t0 + 0.2 and rec["fault_at_s"] == 0.25 and rec["fault_s"] == 0.5


#: The E-B ablations composed on DEPF and on DEPR (the reported posted rule): the base allocator plus
#: one switch, and the component it moves.
SWITCHES = {"GOV0": ({"GOVERNANCE": "off"}, "gov0", {"menus"}),
            "PX0": ({"PRICES": "fixed"}, "px0", {"prices", "view_prices"}),
            "LED0": ({"RESERVATION_LEDGER": "off"}, "led0", {"ledger"}),
            "FED0": ({"FEDERATION": "off"}, "fed0", {"menus"})}  # the menu only: prices as the base arm's
BASES = {"DEPF": ("posted_first_fit", "depf"), "DEPR": ("posted_random_fit", "depr")}
DEPF_ABLATIONS = {f"{b}-{x}": v for b in BASES for x, v in SWITCHES.items()}


def test_depr_reaches_the_testbed_broker_as_the_campaign_arms_do():
    assert m.ARMS["DEPR"] == {"ALLOCATOR": "posted_random_fit"} and m.MATRIX_CONFIG["DEPR"] == "DEPR"
    assert m.CONFIG_MAP["DEPR"] == {"placement": "v2", "governance": "all", "v2": True, "arm": "DEPR"}


@pytest.mark.parametrize("arm", sorted(DEPF_ABLATIONS))
def test_depf_ablation_arms_reach_the_broker_with_both_the_allocator_and_the_switch(arm, tmp_path, monkeypatch, n_w):
    from src.market import allocators
    from src.market.ablation import Flags
    from tests.test_ablation_switches import _components, hosts_with, offered, view_of
    from tests.test_route_admission import CAP

    base_arm = arm.split("-")[0]
    allocator, base_prop = BASES[base_arm]
    switch, prop, moved = DEPF_ABLATIONS[arm]
    assert m.ARMS[arm] == {"ALLOCATOR": allocator, **switch} and m.MATRIX_CONFIG[arm] == arm
    assert m.CONFIG_MAP[arm] == {"placement": "v2", "governance": "all", "v2": True, "arm": arm}
    flags_json, env = _flags_of_run(tmp_path, monkeypatch, None, arm=arm)  # runner -> every broker's env, flags.json
    for k, v in m.ARMS[arm].items():
        assert flags_json[k] == env[k] == v, k
    flags = Flags.from_env(env)  # what the DomainBroker's DomainConfig reads from that env
    assert getattr(flags, base_prop) and getattr(flags, prop) and not flags.mkt0
    assert [p for p in ("fed0", "led0", "gov0", "px0") if getattr(flags, p)] == [prop]
    used = []
    choose = allocators.PostedFirstFitAllocator.choose
    monkeypatch.setattr(allocators.PostedFirstFitAllocator, "choose",
                        lambda self, *a, **k: used.append(type(self)) or choose(self, *a, **k))
    base = hosts_with(cap={**CAP, "vm3": 3.0, "vm4": 3.0})
    for r in (offered("w1"), offered("w2", origin="E2")):  # never released: congestion at tick 1
        base[r.origin].admit(r, view_of(base), base)
    used.clear()
    ref = _components(Flags(allocator=allocator), base)  # the base arm alone
    got = _components(flags, base)
    want = {"DEPF": allocators.PostedFirstFitAllocator, "DEPR": allocators.PostedRandomFitAllocator}[base_arm]
    assert used and set(used) == {want}  # the allocator: the base arm's on every admission
    changed = {k for k in ref if got[k] != ref[k]}
    assert moved <= changed <= moved | {"rule"}, changed  # the switch: its own component on top of DEPF
