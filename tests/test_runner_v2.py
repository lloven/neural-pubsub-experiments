"""Runner wiring of the v2 arms (12-PLAN V4c, stream B): the DomainBroker on vm1, vm2 and vm3 (none on vm4) behind
one command function, and one generator per edge posting to its own ingress. No real ssh, Docker or HTTP."""

from __future__ import annotations

import pytest

from scripts import multi_vm_runner as m
from tests.capacity_fixture import write_capacity_files

V2_ARMS = ("DEP", "EXA", "CBBA", "HBA", "SL-v2", "MKT0", "FED0", "LED0", "GOV0", "PX0")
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
                                  "HBA": {"ALLOCATOR": "hormone"}, "SL-v2": {"ARM": "SL"},
                                  "MKT0": {"ALLOCATOR": "capacity_first_fit"}, "FED0": {"FEDERATION": "off"},
                                  "LED0": {"RESERVATION_LEDGER": "off"}, "GOV0": {"GOVERNANCE": "off"},
                                  "PX0": {"PRICES": "fixed"}}[name]


def test_v2_broker_on_vm1_vm2_vm3_only_and_workers_from_compose(n_w, monkeypatch):
    calls = _calls(monkeypatch)
    m.start_cluster(placement_mode="v2", v2=True, extra_env={"EPOCH_T0": "123"}, dry_run=True)
    brokers = {vm: c for vm, c in calls if m.v2_broker_cmd(vm) in c}
    assert set(brokers) == {"vm1", "vm2", "vm3"}
    for vm, c in brokers.items():
        assert f"--name {m.V2_BROKER_CONTAINER}" in c and "--network=host" in c
        assert "-e EPOCH_T0=123" in c and "/app/deploy" in c  # the run's env and the deploy files reach it
    ups = {vm: c.split(" up -d ", 1)[1].split() for vm, c in calls if " up -d " in c}
    assert set(ups) == {"vm1", "vm2", "vm3", "vm4"}
    for vm, services in ups.items():
        assert services == [f"worker-{i}" for i in range(n_w[vm])], vm  # never the v1 compose broker


def test_the_broker_command_is_one_function(n_w, monkeypatch):
    calls = _calls(monkeypatch)
    monkeypatch.setattr(m, "v2_broker_cmd", lambda vm: f"python -m stream_a_cli --where {vm}")
    m.start_cluster(placement_mode="v2", v2=True, dry_run=True)
    assert sum("python -m stream_a_cli --where vm" in c for _, c in calls) == 3
    assert m.v2_broker_cmd.__module__  # placeholder until stream A's CLI lands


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
                                   "DYNAMIC_F": "0.1"}
