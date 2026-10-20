"""V15 rungs 2 and 3 on the local v2 compose (deploy/docker-compose.local-v2.yaml): the plan is pure (fast tests);
running it needs Docker (``scripts/v15_compose_smoke.py``)."""

from pathlib import Path

from scripts import v15_compose_smoke as cs
from scripts.multi_vm_runner import ARMS

ROOT = Path(__file__).resolve().parents[1]


def test_env_carries_the_arms_switches_clock_and_laptop_knobs():
    env = cs.compose_env("EXA", run_id="v15-EXA", epoch_t0=1000.0, epoch_s=0.5, seed=3)
    assert env["ALLOCATOR"] == "exact" and env["RUN_ID"] == "v15-EXA" and env["HBA_SEED"] == "3"
    assert env["EPOCH_T0"] == "1000.0" and env["EPOCH_S"] == "0.5"
    assert env["WORKER_INFERENCE_TOKENS_PER_DEMAND"] == str(cs.TOKENS_PER_DEMAND)
    # one shared server stands for the four VMs: its pool is the sum of their P* (laptop fixtures)
    assert env["INFERENCE_P"] == str(sum(cs.capacity(vm)["p_star"] for vm in cs.VMS))
    for arm, sw in ARMS.items():
        e = cs.compose_env(arm, run_id="r", epoch_t0=0.0, epoch_s=1.0, seed=1)
        assert all(e[k] == v for k, v in sw.items())


def test_deploy_dir_is_copied_into_the_run_dir_for_the_generator_container(tmp_path):
    d = cs.stage_deploy(tmp_path)
    assert d == tmp_path / "deploy"
    for name in ("topology.yaml", "wan.yaml", "models.yaml", "capacity/vm1.json", "capacity/vm4.json"):
        assert (d / name).is_file() and not (d / name).is_symlink(), name  # symlinks do not resolve in a container
    assert (d / "models.yaml").read_text() == (ROOT / "deploy" / "local" / "models.yaml").read_text()


def test_generator_runs_in_the_compose_network_against_its_own_edge():
    argv = cs.generator_argv("E2", run_id="v15-DEP", seed=3, lam_star=30.0, warmup_s=0.0, duration_s=10.0,
                             t0=1010.0, epoch_t0=1000.0, epoch_s=0.5, workload="W5", dynamic_f=0.3,
                             template="cqi_chain")
    assert argv[:2] == ["docker", "compose"] and "run" in argv and "--rm" in argv and "--no-deps" in argv
    i = argv.index("--broker-url")
    assert argv[i + 1] == "http://broker-e2:8080"
    tail = " ".join(argv)
    assert "--deploy-dir /results/local-v2/v15-DEP/deploy" in tail and "--out-dir /results/local-v2/v15-DEP" in tail
    assert "--workload W5" in tail and "--dynamic-f 0.3" in tail and "--template cqi_chain" in tail
    assert "--epoch-s 0.5" in tail and f"--tokens-per-demand {cs.TOKENS_PER_DEMAND}" in tail
    plain = " ".join(cs.generator_argv("E1", run_id="r", seed=1, lam_star=1.0, warmup_s=0.0, duration_s=1.0, t0=0.0,
                                       epoch_t0=0.0, epoch_s=1.0))
    assert "--template" not in plain and "--workload W0" in plain


def test_compose_project_is_isolated_and_named():
    base = cs.compose_base()
    assert base == ["docker", "compose", "-p", cs.PROJECT, "-f", str(ROOT / cs.COMPOSE)]
    assert cs.PROJECT.startswith("nps-v15")


def test_manipulation_checks_read_prices_and_route_edges(tmp_path):
    """V-11 on a local run: posted prices move with load (spread and correlation with u = used / full per block),
    and the share of admitted requests whose route's edge is not their origin."""
    from src.measurement.epoch_log import Arrival, Decision, EpochLog, EpochRecord

    b = ("E1", "cb")
    for k, (used, price) in enumerate([(0, 1.0), (1, 2.0), (2, 4.0)]):
        arr = [Arrival(f"r{k}", f"r{k}", "cqi_chain", "E1", 1.0, 1e6, False, [])]
        dec = [Decision(f"r{k}", f"cqi_chain/E1/{'E2' if k == 2 else 'E1'}/cb", 1.0, None, None)]
        EpochLog(tmp_path, "E1").write(EpochRecord("t", "E1", k, 1000.0 + k, prices={b: price}, used={b: used},
                                                   full={b: 2}, arrivals=arr, decisions=dec))
    m = cs.manipulation(tmp_path)
    assert m["admitted"] == 3 and m["non_origin_edge_fraction"] == 1 / 3
    assert m["price"]["E1/cb"]["min"] == 1.0 and m["price"]["E1/cb"]["max"] == 4.0
    assert m["price"]["E1/cb"]["corr_u"] > 0.9 and m["prices_move"] is True
