"""The E-S scale-out stage on the four testbed VMs: one run's whole nested topology on one VM, four runs in parallel
(one queue per VM), host budgets from the scale-out compose, seeds, per-run gates, lock and resume. No ssh, Docker
or HTTP: every remote command goes through a fake ``_exec``."""

from __future__ import annotations

import json
import time
from collections import Counter
from types import SimpleNamespace

import pytest
import yaml

from scripts import experiment_matrix_v2 as mx
from scripts import multi_vm_runner as m
from scripts import testbed_sequence as ts
from scripts.scaleout import gen_topology as gt
from scripts.scaleout import stage as st

TPD = 3615.0
PAIR = "vm2+vm3"
#: sha256 of the (run_id, venue) sequence of every row the split leaves on one host, as built before the split
#: existed: their hosts and run order are unchanged.
SINGLE_HOST_DIGEST = "70846fc58eedbe4bf50d2ba2c38c6c0c8c00ad8c1d83d4e83210eacc92b0ab62"


@pytest.fixture(scope="module")
def rows():
    return st.build()


# ------------------------------------------------------------------ budgets from the scale-out compose


@pytest.mark.parametrize("k,mm", [(1, 2), (2, 3), (4, 7)])
def test_container_budget_is_the_generated_compose(tmp_path, k, mm):
    """The budget counts what gen_topology deploys with the stage's bench: per node a broker, N_w workers and a
    sampled-sleep server, plus one generator per edge."""
    gt.generate(tmp_path, clouds=k, edges_per_cloud=mm, bench=st.ROOT / st.BENCH, models=st.ROOT / "deploy/models.yaml")
    svcs = yaml.safe_load((tmp_path / "docker-compose.yaml").read_text())["services"]
    assert st.containers(k, mm, st.bench_n_w()) == len(svcs)


def test_the_largest_shapes_do_not_fit_vm1_and_the_smallest_do():
    for k, mm in ((4, 7), (8, 3), (2, 7), (4, 3)):
        assert not st.fits(k, mm, 0.5, 1.3 * st.lam_star(k, mm), "vm1"), (k, mm)
    assert st.memory_gb(4, 7, st.bench_n_w()) > st.HOSTS["vm1"][1]  # 32 brokers: not even the RAM
    for k, mm in ((1, 2), (1, 3), (2, 1)):
        assert st.fits(k, mm, 0.5, 1.3 * st.lam_star(k, mm), "vm1"), (k, mm)
    assert st.cpuset("vm1") == "1-3" and st.cpuset("vm2") == "1-7"  # core 0 is the control core


def test_core_estimate_grows_with_edges_rate_and_the_export_mesh():
    base = st.cores_needed(2, 3, 2.0, 2.0)
    assert st.cores_needed(4, 3, 2.0, 2.0) > base and st.cores_needed(2, 3, 2.0, 4.0) > base
    assert st.cores_needed(2, 3, 0.5, 2.0) > base  # B (B - 1) Exports per epoch: Delta 0.5 costs most


# ------------------------------------------------------------------ per-shape load: lambda*_shape


def test_testbed_shape_reproduces_the_single_cloud_predictor(tmp_path):
    """K 1, M 2 is the testbed's own shape: lambda*_shape per edge is predict_lambda on its deploy dir over 2."""
    gt.generate(tmp_path, clouds=1, edges_per_cloud=2, bench=st.ROOT / st.BENCH, models=st.ROOT / "deploy/models.yaml")
    assert st.shape_bounds(1, 2, TPD)["lam_star"] == pytest.approx(ts.predict_lambda(TPD, tmp_path) / 2, rel=1e-9)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_seven_edge_shapes_load_their_cloud_at_nominal_rho_not_above(k):
    """lambda*_shape = min(edge bound, cloud bound / M): at rho x lambda*_shape per edge, a cloud's M edges offer it
    at most rho x its bound; with M = 7 the cloud binds, so the cloud is loaded at exactly rho."""
    b = st.shape_bounds(k, 7, TPD)
    assert b["lam_star"] == pytest.approx(b["cloud"] / 7) and b["cloud"] / 7 < b["edge"]
    assert 7 * b["lam_star"] <= b["cloud"] * (1 + 1e-12)
    small = st.shape_bounds(k, 3, TPD)
    assert small["lam_star"] == pytest.approx(min(small["edge"], small["cloud"] / 3))


def test_committed_lambda_table_matches_the_model():
    doc = yaml.safe_load((st.ROOT / st.LAMBDA_FILE).read_text())
    assert doc["tokens_per_demand"] == TPD and doc["bench"] == st.BENCH
    for key, lam in doc["lam_star_per_edge"].items():
        k, mm = (int(x) for x in key[1:].split("M"))
        assert lam == pytest.approx(st.shape_bounds(k, mm, TPD)["lam_star"], rel=1e-6), key
    assert set(doc["lam_star_per_edge"]) >= {f"K{k}M{mm}" for k, mm in mx.SCALE_OUT_SHAPES}


def test_every_row_carries_its_shapes_lambda(rows):
    assert all(r["lam_star"] == st.lam_star(r["clouds"], r["edges_per_cloud"]) for r in rows)


def test_driver_refuses_a_lambda_table_at_other_tokens_per_demand(rows, tmp_path):
    with pytest.raises(SystemExit, match="tokens per demand"):
        st.check_tokens_per_demand(2048.0)
    st.check_tokens_per_demand(TPD)


# ------------------------------------------------------------------ rows, hosts, seeds, order


def test_all_es_rows_each_on_one_host_with_shapes_whole_on_vm1(rows):
    es = [r for r in mx.build("right-sized") if r["experiment"] == "E-S"]
    assert len(rows) == len(es) == 840 and {r["run_id"] for r in rows} == {r["run_id"] for r in es}
    assert {r["venue"] for r in rows} == set(st.HOSTS) | {PAIR}
    on = {h: {(r["clouds"], r["edges_per_cloud"]) for r in rows if r["venue"] == h} for h in st.HOSTS}
    assert all(st.fits(k, mm, 0.5, 1.3 * st.lam_star(k, mm), "vm1") for k, mm in on["vm1"])
    assert not on["vm1"] & (on["vm2"] | on["vm3"] | on["vm4"])  # a shape on vm1 is on vm1 only
    n = Counter(r["venue"] for r in rows)  # the single-host deal (balanced) is unchanged: SINGLE_HOST_DIGEST
    assert n["vm1"] * mx.SHORT_MIN <= sum(r["minutes"] for r in rows) / len(st.HOSTS) + 1e-9


def test_wall_clock_is_the_longest_chain_of_queues(rows):
    """Single-host queues run in parallel; the pair's queue starts when both its hosts' own queues are done."""
    hours = st.queue_hours(rows)
    assert sum(hours.values()) == pytest.approx(840 * mx.SHORT_MIN / 60)
    n = Counter(r["venue"] for r in rows)
    assert n[PAIR] == 240 and sum(n.values()) == 840
    assert st.wall_clock_hours(rows) == pytest.approx(max(hours["vm1"], hours["vm4"],
                                                          max(hours["vm2"], hours["vm3"]) + hours[PAIR]))
    assert st.wall_clock_hours([r for r in rows if r["venue"] == PAIR]) == pytest.approx(240 * mx.SHORT_MIN / 60)


def _b(r) -> int:
    return r["clouds"] * (r["edges_per_cloud"] + 1)


def test_split_rule_takes_every_row_of_a_shape_that_needs_two_hosts_at_some_delta(rows):
    """A shape is split when, at some Delta of the grid, one 8-core host's Export burst at an epoch boundary,
    B (B - 1) pushes at CORE_S_PER_EXPORT on its 7 emulation cores, outlasts the push timeout Delta / 4: at 16 brokers
    and Delta 1. Every row of that shape then runs split, at every Delta, so a cell's hosting (and its shared-CPU
    factor) is matched across the Delta grid."""
    burst = [r for r in rows if st.needs_split(r["clouds"], r["edges_per_cloud"], r["delta"])]
    assert {(_b(r), r["delta"]) for r in burst} == {(16, 1.0)} and len(burst) == 80
    split = [r for r in rows if r["venue"] == PAIR]
    assert {_b(r) for r in split} == {16} and {r["delta"] for r in split} == set(mx.SCALE_OUT_DELTAS)
    assert len(split) == 240 and all(r["venue"] != PAIR for r in rows if _b(r) != 16)
    assert Counter(r["arm"] for r in split) == {"DEP": 60, "EXA": 60, "HBA": 60, "DEPF": 60}
    assert st.export_burst_s(16, 7) == pytest.approx(0.0085 * 240 / 7) and st.export_burst_s(16, 7) > 1.0 / 4
    assert st.export_burst_s(16, 7, parts=2) == pytest.approx(0.0085 * 120 / 7)
    assert st.export_burst_s(16, 7, parts=2) < 1.0 / 4
    assert all(st.export_burst_s(_b(r), 7) <= r["delta"] / 4 for r in rows if r not in burst)


def test_every_shape_has_one_hosting_across_the_delta_grid(rows):
    hosting = {}
    for r in rows:
        hosting.setdefault((r["workload"], _b(r), r["clouds"], r["arm"]), set()).add("+" in r["venue"])
    assert all(len(v) == 1 for v in hosting.values())


def test_split_leaves_every_other_row_on_its_host_in_its_order(rows):
    before = st.order(st.assign([{k: v for k, v in r.items() if k != "venue"} for r in st.build_rows()]),
                      mx.CAMPAIGN_ORDER_SEED)
    single = [(r["run_id"], r["venue"]) for r in rows if r["venue"] != PAIR]
    assert single == [(r["run_id"], r["venue"]) for r in before if not st.split_shape(r["clouds"], r["edges_per_cloud"])]
    seeds = [r["seed"] for r in rows if r["venue"] == PAIR]
    assert seeds == sorted(seeds)  # the pair's queue: seed blocks ascending too


def test_a_pair_venue_fits_on_half_its_load_per_host():
    lam = 1.3 * st.lam_star(2, 7)
    assert st.cpuset(PAIR) == "1-7" and st.members(PAIR) == ["vm2", "vm3"] and st.members("vm4") == ["vm4"]
    whole = st.cores_needed(2, 7, 1.0, lam)
    assert st.fits(2, 7, 1.0, lam, PAIR) and whole / 2 <= st.CORE_HEADROOM * 7


def test_scaleout_rows_are_evaluation_seeds_and_dev_or_tuning_seeds_are_refused(rows):
    assert {r["seed"] for r in rows} == set(mx.EVALUATION_SEEDS[:5]) and {r["seed_role"] for r in rows} == {"evaluation"}
    tuned = mx.apply_tuned(rows, {"posted_cap": 20.0, "posted_onset": 0.0, "cbba_parallelism": 64.0})
    ts.check_stage_rows("scaleout", tuned, epoch_s=None)
    with pytest.raises(SystemExit, match="seed"):
        ts.check_stage_rows("scaleout", tuned[:1] + [{**tuned[1], "seed": 12}], epoch_s=None)
    with pytest.raises(SystemExit, match="tuned"):
        ts.check_stage_rows("scaleout", rows, epoch_s=None)
    with pytest.raises(SystemExit, match="host"):
        ts.check_stage_rows("scaleout", [{**tuned[0], "venue": "local"}], epoch_s=None)
    ts.check_stage_rows("scaleout", [{**tuned[0], "venue": PAIR}], epoch_s=None)
    with pytest.raises(SystemExit, match="host"):
        ts.check_stage_rows("scaleout", [{**tuned[0], "venue": "vm2+local"}], epoch_s=None)


def test_run_order_is_seeded_blocked_by_seed_per_host_and_reproducible(rows):
    again, other = st.build(), st.build(order_seed=7)
    assert [r["run_id"] for r in again] == [r["run_id"] for r in rows]
    assert [r["run_id"] for r in other] != [r["run_id"] for r in rows]
    for h in st.HOSTS:
        seeds = [r["seed"] for r in rows if r["venue"] == h]
        assert seeds == sorted(seeds)  # seed blocks ascending on every host
        block = [r["run_id"] for r in rows if r["venue"] == h and r["seed"] == 101]
        assert block != sorted(block)  # shuffled within the block


def test_matrix_cli_writes_the_stage_csv_and_its_order_file(tmp_path):
    (tmp_path / "tuned.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "kappa.yaml").write_text("kappa: 4.0\n")
    out = tmp_path / "scaleout.csv"
    mx.main(["--stage", "scaleout", "--tuned", str(tmp_path / "tuned.yaml"),
             "--kappa-file", str(tmp_path / "kappa.yaml"), "--out", str(out)])
    back = mx.read_matrix(out)
    assert len(back) == 840 and {r["kappa"] for r in back} == {4.0} and {r["cap"] for r in back} == {20.0}
    assert {r["venue"] for r in back} == set(st.HOSTS) | {PAIR}
    order = yaml.safe_load((tmp_path / "scaleout.order.yaml").read_text())
    assert order["order_seed"] == mx.CAMPAIGN_ORDER_SEED and order["tokens_per_demand"] == TPD
    assert order["lam_star_per_edge"]["K1M2"] == pytest.approx(st.lam_star(1, 2))
    assert {r["lam_star"] for r in back if (r["clouds"], r["edges_per_cloud"]) == (4, 3)} == {st.lam_star(4, 3)}
    assert sum(order["hosts"][h]["runs"] for h in [*st.HOSTS, PAIR]) == 840
    assert order["hosts"][PAIR] == {"runs": 240, "hours": round(240 * mx.SHORT_MIN / 60, 2), "cpuset": "1-7",
                                    "shapes": ["K2M7", "K4M3"], "at_risk": []}


# ------------------------------------------------------------------ one run on one VM


@pytest.fixture
def remote(monkeypatch, tmp_path):
    seen = SimpleNamespace(cmds=[], files={})
    monkeypatch.setattr(m, "VMS", [m.VMConfig(f"vm{i}", f"10.0.0.{i}", f"host{i}", "x.env", "edge", f"d{i}")
                                   for i in range(1, 5)])

    def fake(vm, cmd, dry_run=False, timeout=60, check=False, local_vm_override=None, input=None):
        seen.cmds.append((vm.name, cmd))
        if input is not None and "cat > " in cmd:
            seen.files[cmd.rsplit("cat > ", 1)[1]] = input
        if "/metrics" in cmd:  # 16 busy nodes: well past one argument's 128 kB
            return "".join(f"vm{i} " + json.dumps({"epochs": [{"k": k, "busy_s": 1.0} for k in range(1500)]}) + "\n"
                           for i in range(1, 17))
        if "/health" in cmd:
            return "ok\n" * 64
        if "docker wait" in cmd:
            return "0\n" * cmd.count("nps-emu-g-")
        if "/proc/stat" in cmd:  # first read idle, second read half busy since
            seen.stat = getattr(seen, "stat", -1) + 1
            b = 50 * seen.stat
            return "".join(f"cpu{c} {b} 0 0 {1000 + b} 0 0 0 0 0 0\n" for c in range(8))
        if "gates.json" in cmd and cmd.startswith("cat"):
            return json.dumps({"ok": True, "failures": []})
        return ""

    monkeypatch.setattr(m, "_exec", fake)
    return seen


def _row(rows, k=2, mm=3, arm="DEP", host=None):
    r = next(r for r in rows if (r["clouds"], r["edges_per_cloud"], r["arm"]) == (k, mm, arm)
             and (host is None or r["venue"] == host))
    return {**r, "kappa": 4.0, "cap": 20.0, "onset": 0.0, "parallelism": 64.0}


def test_a_diag_row_switches_the_brokers_control_loop_timing_on(remote, rows):
    from scripts.scaleout import gen_topology
    gen = lambda: next(c for _, c in remote.cmds[::-1] if "scripts.scaleout.gen_topology" in c)  # noqa: E731
    st.run_one(_row(rows), session="NPS-scaleout-1", tokens_per_demand=TPD)
    assert "--diag" not in gen()
    st.run_one({**_row(rows), "diag": "1"}, session="NPS-scaleout-1", tokens_per_demand=TPD)
    assert gen().endswith(" --diag")
    topo = gen_topology.nested_topology(1, 2)
    env = lambda **kw: {n: s.get("environment", {}) for n, s in gen_topology.compose(  # noqa: E731
        topo, {n: 5.0 for n in [*topo.edges, *topo.clouds]}, 1, 4, **kw)["services"].items()}
    assert all("NPS_DIAG" not in e for e in env().values())
    on = env(diag=True)
    assert len([n for n in on if n.startswith("b-")]) == 3
    assert all(e.get("NPS_DIAG") == "1" for n, e in on.items() if n.startswith("b-"))


def test_one_run_sets_aside_generates_runs_tears_down_and_gates_on_its_own_vm(remote, rows):
    r = _row(rows)
    res = st.run_one(r, session="NPS-scaleout-1", tokens_per_demand=TPD)
    assert res["status"] == "completed" and res["gate"]["ok"]
    hosts = {h for h, _ in remote.cmds}
    assert hosts == {r["venue"]}  # nothing on any other VM
    cmds = [c for _, c in remote.cmds]
    idx = lambda s: next(i for i, c in enumerate(cmds) if s in c)  # noqa: E731
    assert idx(".stale") < idx("scripts.scaleout.gen_topology") < idx(" up -d") < idx("--profile gen") \
        < idx(" down") < idx("scripts.testbed_sequence gate")
    gen = cmds[idx("scripts.scaleout.gen_topology")]
    assert f"--clouds {r['clouds']} --edges-per-cloud {r['edges_per_cloud']}" in gen and f"--bench {st.BENCH}" in gen
    assert f"--cpuset {st.cpuset(r['venue'])}" in gen and "--cpuset-cpus 0" in gen
    up = cmds[idx(" up -d")]
    edges = r["clouds"] * r["edges_per_cloud"]
    assert f"LAM_STAR={r['lam_star'] * edges:g}" in up and f"EPOCH_S={r['delta']:g}" in up and "KAPPA=4" in up
    assert f"RUN_ID={r['run_id']}" in up and f"SEED={r['seed']}" in up and f"RHO={r['rho']:g}" in up
    assert "POSTED_CAP=20" in up and "WORKER_INFERENCE_TOKENS_PER_DEMAND=3615" in up
    assert "--cpuset-cpus 0" in cmds[idx("scripts.testbed_sequence gate")]
    manifest = next(v for p, v in remote.files.items() if p.endswith("manifest.json"))
    assert "emulated" in manifest and r["venue"] in manifest
    assert any(p.endswith("cpu.json") for p in remote.files)
    assert any(p.endswith("inference-metrics.json") for p in remote.files)


def test_run_files_go_through_stdin_not_the_command_line(remote, rows):
    """A run's records travel on stdin: one argument above 128 kB fails exec with E2BIG (16-broker inference metrics)."""
    st.run_one(_row(rows), session="s", tokens_per_demand=TPD)
    assert max(len(c) for _, c in remote.cmds) < 32_000
    metrics = json.loads(next(v for p, v in remote.files.items() if p.endswith("inference-metrics.json")))
    assert len(metrics) == 16 and len(metrics["vm16"]["epochs"]) == 1500


def test_local_run_passes_input_on_stdin(tmp_path):
    out = tmp_path / "f.json"
    m._local_run(f"cat > {out}", input="x" * 200_000, check=True)
    assert out.read_text() == "x" * 200_000


def test_commit_on_a_vm_comes_from_the_delivery_marker(tmp_path, monkeypatch):
    """Code reaches a VM by git archive (no .git), so the manifest's commit is the delivery's .deployed-commit."""
    (tmp_path / "deploy").mkdir()
    (tmp_path / ".deployed-commit").write_text("3032943abc\n")
    monkeypatch.setattr(m, "DEPLOY_DIR", tmp_path / "deploy")
    assert m._git_commit() == "3032943abc"


def test_one_run_tears_down_when_a_step_raises(remote, rows, monkeypatch):
    fake = m._exec

    def boom(vm, cmd, **k):
        if "--profile gen up" in cmd:
            raise RuntimeError("generator failed")
        return fake(vm, cmd, **k)

    monkeypatch.setattr(m, "_exec", boom)
    with pytest.raises(RuntimeError, match="generator"):
        st.run_one(_row(rows), session="s", tokens_per_demand=TPD)
    after = [c for _, c in remote.cmds if "chronyc" not in c and "timedatectl" not in c][-4:]  # less the end clocks
    assert any(" down" in c for c in after) and '"status": "aborted"' in remote.files[next(p for p in remote.files if p.endswith("manifest.json"))]


def test_dry_run_of_one_row_touches_nothing(remote, rows):
    res = st.run_one(_row(rows), session="s", tokens_per_demand=TPD, dry_run=True)
    assert res["status"] == "dry-run" and not remote.files


# ------------------------------------------------------------------ the parallel driver


@pytest.fixture
def cluster(monkeypatch, remote):
    seen = SimpleNamespace(calls=[], runs=[], lock_owner=None, fail=set())

    def idle(vm, session, dry_run=False):
        seen.calls.append(("idle", vm.name))
        if seen.lock_owner and seen.lock_owner != session:
            raise RuntimeError(f"{vm.name} is in use: lock {seen.lock_owner}")

    monkeypatch.setattr(m, "assert_cluster_idle", idle)
    monkeypatch.setattr(m, "write_lock", lambda vm, s, end, dry_run=False, start=None:
                        seen.calls.append(("lock", vm.name, s, end, start)))
    monkeypatch.setattr(m, "remove_lock", lambda vm, s, dry_run=False: seen.calls.append(("unlock", vm.name, s)))

    def run_one(r, **k):
        seen.runs.append((r["venue"], r["run_id"], k))
        bad = r["run_id"] in seen.fail
        if not bad and seen.fail:
            time.sleep(0.05)  # the failing queue reports before the others finish their current run
        return {"status": "completed", "gate": {"ok": not bad, "failures": ["V-2 epoch 3"] if bad else []}}

    seen.run_one = run_one
    return seen


def _drive(tmp_path, rows, cluster, **kw):
    lines = []
    st.run_stage(rows, tokens_per_demand=TPD, opslog=tmp_path / "OPS.md",
                 progress=lines.append, run_one=cluster.run_one, **kw)
    return lines


def _few(rows, n=3):
    return [r for h in st.HOSTS for r in [x for x in rows if x["venue"] == h][:n]]


def test_driver_runs_one_queue_per_vm_under_one_lock_and_releases(cluster, tmp_path, rows):
    few = _few(rows)
    lines = _drive(tmp_path, few, cluster)
    by = {h: [rid for v, rid, _ in cluster.runs if v == h] for h in st.HOSTS}
    assert all(by[h] == [r["run_id"] for r in few if r["venue"] == h] for h in st.HOSTS)  # each VM's own order
    locks = [c for c in cluster.calls if c[0] == "lock"]
    assert len({c[2] for c in locks}) == 1 and {c[1] for c in locks} == set(st.HOSTS)
    assert len({c[4] for c in locks}) == 1  # the lock keeps its start
    assert len(locks) >= len(st.HOSTS) * (1 + len(few) - 1)  # refreshed after every run
    assert sum(c[0] == "unlock" for c in cluster.calls) == len(st.HOSTS)
    log = (tmp_path / "OPS.md").read_text()
    assert "scaleout start" in log and "scaleout done" in log and log.count("gates PASS") == len(few)
    assert all("lock to " in x for x in log.splitlines() if "gates PASS" in x)


def test_driver_refreshes_the_lock_end_from_the_measured_pace_of_the_longest_queue(cluster, tmp_path, rows, monkeypatch):
    clock = iter(range(0, 10 ** 7, 30))
    monkeypatch.setattr(st.time, "time", lambda: float(next(clock)))
    few = _few(rows, 2)
    _drive(tmp_path, few, cluster)
    locks = [c for c in cluster.calls if c[0] == "lock"]
    start = locks[0][4]
    assert locks[0][3] - start >= 60 * 1.5 * 2 * mx.SHORT_MIN  # the longest queue, 1.5 x the plan
    assert min(c[3] for c in locks[len(st.HOSTS):]) < locks[0][3]  # runs take seconds here: the measured pace


def test_driver_stops_every_queue_after_a_failed_gate_and_releases_the_lock(cluster, tmp_path, rows):
    few = _few(rows, 3)
    cluster.fail = {next(r["run_id"] for r in few if r["venue"] == "vm2")}
    with pytest.raises(ts.StageStopped, match="V-2"):
        _drive(tmp_path, few, cluster)
    assert sum(v == "vm2" for v, _, _ in cluster.runs) == 1  # the failing queue stops at once
    assert len(cluster.runs) < len(few)  # the others stop after their current run
    assert sum(c[0] == "unlock" for c in cluster.calls) == len(st.HOSTS)
    assert "STOPPED" in (tmp_path / "OPS.md").read_text()


def test_driver_refuses_a_lock_owned_by_someone_else(cluster, tmp_path, rows):
    cluster.lock_owner = "MELD-x"
    with pytest.raises(RuntimeError, match="in use"):
        _drive(tmp_path, _few(rows, 1), cluster)
    assert not cluster.runs and not any(c[0] == "lock" for c in cluster.calls)


def test_a_failed_lock_refresh_after_a_run_is_logged_and_the_queues_go_on(cluster, tmp_path, rows, monkeypatch):
    few = _few(rows, 2)
    n = {"refresh": 0}

    def lock(vm, s, end, dry_run=False, start=None):
        if vm.name == "vm4" and cluster.runs:  # the initial lock lands; vm4's first refresh times out once
            n["refresh"] += 1
            if n["refresh"] == 1:
                raise m.subprocess.CalledProcessError(255, "ssh vm4")
        cluster.calls.append(("lock", vm.name, s, end, start))

    monkeypatch.setattr(m, "write_lock", lock)
    _drive(tmp_path, few, cluster)
    assert len(cluster.runs) == len(few)
    log = (tmp_path / "OPS.md").read_text()
    assert "lock refresh failed on vm4" in log and "scaleout done" in log


def test_an_error_outside_a_run_stops_the_stage_instead_of_ending_one_queue_silently(cluster, tmp_path, rows):
    few = _few(rows, 2)
    bad = next(r["run_id"] for r in few if r["venue"] == "vm2")
    good = cluster.run_one
    cluster.run_one = lambda r, **k: None if r["run_id"] == bad else good(r, **k)  # res.get raises in the queue
    with pytest.raises(ts.StageStopped, match="vm2"):
        _drive(tmp_path, few, cluster)
    assert sum(c[0] == "unlock" for c in cluster.calls) == len(st.HOSTS)


def test_resume_skips_runs_whose_vm_holds_a_completed_passing_run(cluster, tmp_path, rows, remote, monkeypatch):
    few = _few(rows, 2)
    done = few[0]
    fake = m._exec

    def ex(vm, cmd, **k):
        if cmd.startswith("cat ") and done["run_id"] in cmd and vm.name == done["venue"]:
            return json.dumps({"status": "completed"}) + "\n---\n" + json.dumps({"ok": True, "failures": []})
        return "" if cmd.startswith("cat ") else fake(vm, cmd, **k)

    monkeypatch.setattr(m, "_exec", ex)
    _drive(tmp_path, few, cluster, resume=True)
    assert done["run_id"] not in {rid for _, rid, _ in cluster.runs} and len(cluster.runs) == len(few) - 1


def test_dry_run_over_every_row_needs_no_ssh_and_writes_no_log(remote, tmp_path, rows, monkeypatch):
    for f in ("assert_cluster_idle", "write_lock", "remove_lock"):
        monkeypatch.setattr(m, f, lambda *a, dry_run=False, **k: None if dry_run else pytest.fail("not dry"))
    real = m._exec

    def ex(vm, cmd, dry_run=False, **k):
        assert dry_run, cmd
        return real(vm, cmd, dry_run=dry_run, **k)

    monkeypatch.setattr(m, "_exec", ex)
    tuned = mx.apply_kappa(mx.apply_tuned(rows, {"posted_cap": 20.0, "posted_onset": 0.0, "cbba_parallelism": 64.0}), 4.0)
    lines = []
    st.run_stage(tuned, tokens_per_demand=TPD, opslog=tmp_path / "OPS.md",
                 progress=lines.append, dry_run=True)
    assert not (tmp_path / "OPS.md").exists() and sum("start" in x and "[scaleout" in x for x in lines) == 840


# ------------------------------------------------------------------ per-run gates


def test_emulated_gate_expectations_come_from_the_runs_own_topology(tmp_path):
    gt.generate(tmp_path / "deploy", clouds=2, edges_per_cloud=3, bench=st.ROOT / st.BENCH,
                models=st.ROOT / "deploy/models.yaml")
    topo, n_gen, vms = ts.run_expectations(tmp_path)
    assert len(topo.edges) == n_gen == 6 and vms == {f"vm{i}" for i in range(1, 9)}
    topo2, n2, vms2 = ts.run_expectations(tmp_path / "nothing")  # a testbed run: deploy/topology.yaml
    assert n2 == 2 and vms2 == {v.name for v in m.VMS}


def test_a_cpu_starved_emulated_run_fails_its_gate():
    assert st.cpu_failures({"cpuset": "1-7", "busy": 0.5}) == []
    assert any("starved" in f for f in st.cpu_failures({"cpuset": "1-7", "busy": 0.85}))
    assert any("cpu.json" in f for f in st.cpu_failures(None))


def test_scaleout_gate_scope_lists_every_gate_applied_or_not():
    scope = st.GATE_SCOPE
    for g in ("V-1", "V-2", "V-6", "G-a", "G-b", "G-c", "G-d", "traffic", "recipe_fit", "R-5", "V-3",
              "inference", "generators", "non-vacuity", "cpu"):
        assert scope[g].startswith("applies"), g
    for g in ("core-0", "E1 saturation", "faults", "WAN read-back", "V-9", "G-e"):
        assert scope[g].startswith("n/a"), g


# ------------------------------------------------------------------ deployment pieces


def test_generated_services_are_pinned_to_the_emulation_cores(tmp_path):
    gt.generate(tmp_path, clouds=1, edges_per_cloud=2, bench=st.ROOT / st.BENCH, models=st.ROOT / "deploy/models.yaml",
                cpuset="1-7")
    svcs = yaml.safe_load((tmp_path / "docker-compose.yaml").read_text())["services"]
    assert {s.get("cpuset") for s in svcs.values()} == {"1-7"}
    gt.generate(tmp_path / "b", clouds=1, edges_per_cloud=2, bench=st.ROOT / st.BENCH,
                models=st.ROOT / "deploy/models.yaml")
    assert all("cpuset" not in s for s in yaml.safe_load((tmp_path / "b" / "docker-compose.yaml").read_text())["services"].values())


def test_cluster_idle_refuses_a_leftover_scaleout_container(monkeypatch):
    vm = m.VMConfig("vm2", "10.0.0.2", "h2", "x.env", "edge", "d2")
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: "nps-emu-b-c1-1\n---\n---\n")
    with pytest.raises(RuntimeError, match="in use"):
        m.assert_cluster_idle(vm, "s")


def test_set_aside_can_target_one_vm(monkeypatch):
    seen = []
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: seen.append(vm.name))
    m.set_aside_stale_run_dirs("scaleout", "RUN", vms=[m.VMConfig("vm3", "a", "b", "c", "cloud", "d3")])
    assert seen == ["vm3"]


def test_campaign_analysis_keeps_scaleout_cells_apart_by_shape_and_delta(tmp_path, rows):
    cells = ts.analyze_campaign(rows, tmp_path, out=lambda s: None)["cells"]
    assert len(cells) == 4 * 2 * 7 * 3 and all(c["planned"] == 5 for c in cells.values())


def test_stage_wrapper_builds_the_scaleout_rows_and_forwards_a_dry_run(tmp_path):
    import os
    import subprocess
    import sys

    (tmp_path / "tuned.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "kappa.yaml").write_text("kappa: 4.0\n")
    env = {**os.environ, "PYTHON": sys.executable, "NPS_LOG_DIR": str(tmp_path), "NPS_STAGE_DIR": str(tmp_path),
           "NPS_TUNED": str(tmp_path / "tuned.yaml"), "NPS_KAPPA": str(tmp_path / "kappa.yaml")}
    cmd = ["bash", str(ts.ROOT / "scripts" / "testbed_stage.sh"), "scaleout", "--select",
           "arm == 'DEP' and seed == 101 and delta == 4.0 and workload == 'W0'",
           "--tokens-per-demand", "3615", "--dry-run"]
    out = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert len(mx.read_matrix(tmp_path / "scaleout.csv")) == 840 and (tmp_path / "scaleout.order.yaml").exists()
    assert out.stdout.count("start E-S_DEP") == 7 and "EXIT 0" in (tmp_path / "scaleout.log").read_text()


# ------------------------------------------------------------------ one split run on two VMs


@pytest.fixture
def split_remote(remote, monkeypatch):
    """The fake VMs answer per host: metrics only for the nodes the command names, a ping summary, the tunnel
    probe's median round trip (``remote.tunnel_ms``), a running link, and a tar of the second host's run files
    (base64) that the first host receives on stdin."""
    import re

    fake = m._exec
    remote.inputs, remote.tunnel_ms, remote.link = [], "0.950", "true"

    def ex(vm, cmd, **k):
        if "/metrics" in cmd:
            remote.cmds.append((vm.name, cmd))
            return "".join(f"{v} " + json.dumps({"epochs": [{"k": 1, "busy_s": 1.0}]}) + "\n"
                           for v in re.findall(r"inf-(vm\d+)-1", cmd))
        if cmd.endswith("ping -c 10 -q 10.0.0.3"):
            remote.cmds.append((vm.name, cmd))
            return "--- 10.0.0.3 ping statistics ---\nrtt min/avg/max/mdev = 0.412/0.800/1.060/0.100 ms\n"
        if "l2tcp.py rtt" in cmd:
            remote.cmds.append((vm.name, cmd))
            return remote.tunnel_ms + "\n"
        if "docker inspect" in cmd and st.SPLIT_LINK in cmd:
            remote.cmds.append((vm.name, cmd))
            return remote.link + "\n"
        if "base64 -w0" in cmd:
            remote.cmds.append((vm.name, cmd))
            return "QkFTRTY0VEFS"
        if k.get("input") is not None and "base64 -d" in cmd:
            remote.inputs.append((vm.name, cmd, k["input"]))
        if "/proc/stat" in cmd and vm.name == "vm3":  # the second host busier: 70% since the first read
            remote.cmds.append((vm.name, cmd))
            remote.stat3 = getattr(remote, "stat3", -1) + 1
            b = 70 * remote.stat3
            return "".join(f"cpu{c} {b} 0 0 {100 - 70 * 0 + 30 * remote.stat3} 0 0 0 0 0 0\n" for c in range(8))
        return fake(vm, cmd, **k)

    monkeypatch.setattr(m, "_exec", ex)
    return remote


def _split_row(rows, k=2, mm=7):
    r = next(r for r in rows if r["venue"] == PAIR and (r["clouds"], r["edges_per_cloud"]) == (k, mm))
    return {**r, "kappa": 4.0, "cap": 20.0, "onset": 0.0, "parallelism": 64.0}


@pytest.mark.parametrize("k,mm", [(2, 7), (4, 3)])
def test_a_split_run_brings_up_each_half_on_its_host_joined_by_one_tcp_layer2_link(split_remote, rows, k, mm):
    r = _split_row(rows, k, mm)
    res = st.run_one(r, session="s", tokens_per_demand=TPD)
    assert res["status"] == "completed" and res["gate"]["ok"]
    on = {h: [c for v, c in split_remote.cmds if v == h] for h in ("vm2", "vm3")}
    assert {v for v, _ in split_remote.cmds} == {"vm2", "vm3"}
    parts = st.split_parts(k, mm)
    for h, end, part, gw in (("vm2", f"--listen 10.0.0.2:{st.SPLIT_PORT} --peer 10.0.0.3", parts[0], 1),
                             ("vm3", f"--connect 10.0.0.2:{st.SPLIT_PORT}", parts[1], 2)):
        cmds = on[h]
        idx = lambda s: next(i for i, c in enumerate(cmds) if s in c)  # noqa: E731
        last = lambda s: max(i for i, c in enumerate(cmds) if s in c)  # noqa: E731
        assert idx(".stale") < idx("scripts.scaleout.gen_topology") < idx(f"docker rm -f {st.SPLIT_LINK}") \
            < idx("up --no-start") < idx("l2tcp.py link") < last("scripts.scaleout.gen_topology") < idx(" up -d") \
            < idx("--profile gen") < idx("docker inspect") < idx(" down")
        assert "ip link del nps-vx0" in cmds[idx(f"docker rm -f {st.SPLIT_LINK}")]  # a stale VXLAN port goes too
        gens = [c for c in cmds if "scripts.scaleout.gen_topology" in c]
        assert len(gens) == 2 and all(f"--cpuset {st.cpuset(PAIR)}" in g for g in gens)
        assert "--split-rtt-ms 0.800" in gens[0] and "--split-rtt-ms 0.950" in gens[1]  # host ping, then tunnel
        link = cmds[idx("l2tcp.py link")]
        assert link.endswith(end) and f"docker run -d --name {st.SPLIT_LINK} --privileged --network host" in link
        assert f"--tap {st.SPLIT_TAP} --bridge {st.SPLIT_BRIDGE} --mtu {st.SPLIT_MTU} " in link
        assert "-v $PWD:/w:ro" in link and "/w/scripts/scaleout/l2tcp.py" in link
        up = cmds[idx(" up -d")]
        assert f"NPS_GW={gw} " in up and f"RUN_ID={r['run_id']}" in up
        named = set(up.split(" up -d ", 1)[1].split())
        assert {f"inf-{v}" for v in part} <= named and not {f"inf-{v}" for v in set().union(*parts) - set(part)} & named
        gens = cmds[idx("--profile gen")]
        mine = {f"g-e{int(v[2:]) - k}" for v in part if int(v[2:]) > k}
        assert set(gens.split("--no-deps ", 1)[1].split()) == mine
        down = cmds[last(f"docker rm -f {st.SPLIT_LINK}")]
        assert last(f"docker rm -f {st.SPLIT_LINK}") > idx("--profile gen") and f"ip link del {st.SPLIT_TAP}" in down
    # the tunnel's base RTT: probe echo on the second host, timed round trips from the first, both on the segment
    echo = next(c for c in on["vm3"] if "l2tcp.py echo" in c)
    rtt = next(c for c in on["vm2"] if "l2tcp.py rtt" in c)
    assert f"--network {st.PROJECT}_emu --ip {st.PROBE_IPS[1]}" in echo and f"--ip {st.PROBE_IPS[0]}" in rtt
    assert f"--to {st.PROBE_IPS[1]}:{st.PROBE_PORT}" in rtt
    assert on["vm3"].index(echo) > next(i for i, c in enumerate(on["vm3"]) if "l2tcp.py link" in c)
    assert not any("l2tcp.py rtt" in c for c in on["vm3"]) and not any("l2tcp.py echo" in c for c in on["vm2"])
    t0 = {h: next(c for c in on[h] if "--profile gen" in c).split("T0=")[1].split()[0] for h in on}
    assert t0["vm2"] == t0["vm3"]  # one offered clock for both halves
    cross = [c for c in on["vm2"] if "/health" in c and "10.77." in c]
    assert cross and all(f"http://10.77.{int(v[2:])}.2:8080/health" in cross[0] for v in parts[1])
    assert not any("scripts.testbed_sequence gate" in c for c in on["vm3"])  # gated once, on the first host
    gate_at = next(i for i, c in enumerate(on["vm2"]) if "scripts.testbed_sequence gate" in c)
    assert any("base64 -d" in c for c in on["vm2"][:gate_at])
    assert any("base64 -w0" in c for c in on["vm3"])


def test_a_split_run_collects_both_hosts_into_one_run_directory(split_remote, rows):
    r = _split_row(rows)
    st.run_one(r, session="s", tokens_per_demand=TPD)
    (host, cmd, data), = split_remote.inputs
    assert host == "vm2" and data == "QkFTRTY0VEFS" and "tar -xzkf -" in cmd  # -k: a name on both hosts fails
    pack = next(c for v, c in split_remote.cmds if "base64 -w0" in c)
    assert "-maxdepth 1 -type f" in pack and f"results/{st.SUBDIR}/{r['run_id']}" in pack
    metrics = json.loads(next(v for p, v in split_remote.files.items() if p.endswith("inference-metrics.json")))
    assert set(metrics) == {f"vm{i}" for i in range(1, 17)}
    cpu = json.loads(next(v for p, v in split_remote.files.items() if p.endswith("cpu.json")))
    assert set(cpu["hosts"]) == {"vm2", "vm3"} and cpu["busy"] == max(d["busy"] for d in cpu["hosts"].values())
    assert cpu["hosts"]["vm3"]["busy"] == pytest.approx(0.7)
    man = json.loads(next(v for p, v in split_remote.files.items() if p.endswith("manifest.json")))
    assert man["split"] == {"hosts": ["vm2", "vm3"], "link": "tap-tcp", "port": st.SPLIT_PORT, "host_rtt_ms": 0.8,
                            "base_rtt_ms": 0.95, "parts": [list(p) for p in st.split_parts(2, 7)]}
    flags = json.loads(next(v for p, v in split_remote.files.items() if p.endswith("flags.json")))
    assert flags["split"] == man["split"]


def test_a_split_run_tears_down_both_hosts_when_a_step_raises(split_remote, rows, monkeypatch):
    fake = m._exec

    def boom(vm, cmd, **k):
        if "--profile gen up" in cmd and vm.name == "vm3":
            raise RuntimeError("generator failed")
        return fake(vm, cmd, **k)

    monkeypatch.setattr(m, "_exec", boom)
    with pytest.raises(RuntimeError, match="generator"):
        st.run_one(_split_row(rows), session="s", tokens_per_demand=TPD)
    for h in ("vm2", "vm3"):
        cmds = [c for v, c in split_remote.cmds if v == h]
        assert any(" down" in c for c in cmds) and sum(f"docker rm -f {st.SPLIT_LINK}" in c for c in cmds) == 2  # before, after


def test_a_split_run_fails_on_a_tunnel_base_rtt_the_shaping_cannot_absorb(split_remote, rows):
    """r - b/2 toward the other host must stay non-negative for every node (the cloud's r is 5 ms): no clamping."""
    split_remote.tunnel_ms = "10.400"
    with pytest.raises(RuntimeError, match="tunnel base RTT 10.400 ms"):
        st.run_one(_split_row(rows), session="s", tokens_per_demand=TPD)
    for h in ("vm2", "vm3"):
        cmds = [c for v, c in split_remote.cmds if v == h]
        assert not any(" up -d" in c for c in cmds) and sum("scripts.scaleout.gen_topology" in c for c in cmds) == 1
        assert any(" down" in c for c in cmds) and sum(f"docker rm -f {st.SPLIT_LINK}" in c for c in cmds) == 2
    man = json.loads(next(v for p, v in split_remote.files.items() if p.endswith("manifest.json")))
    assert man["status"] == "failed" and man["split"]["base_rtt_ms"] == 10.4


def test_a_split_run_fails_when_its_link_went_down_during_the_run(split_remote, rows):
    split_remote.link = "false"
    with pytest.raises(RuntimeError, match="link"):
        st.run_one(_split_row(rows), session="s", tokens_per_demand=TPD)


def test_link_teardown_is_safe_when_nothing_exists(tmp_path):
    """The teardown (also the pre-run cleanup, run checked) exits 0 on a host with no link container, no probe and
    no tap, and still asks for the tap and a stale VXLAN port to go."""
    import subprocess

    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "docker").write_text('#!/bin/sh\necho "docker $*" >> "$LOG"\n[ "$1" = run ] || { echo "No such container" >&2; '
                                 'exit 1; }\nwhile [ "$1" != -c ]; do shift; done\nexec sh -c "$2"\n')
    (bin_ / "ip").write_text('#!/bin/sh\necho "ip $*" >> "$LOG"\necho "Cannot find device" >&2\nexit 1\n')
    for f in bin_.iterdir():
        f.chmod(0o755)
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "LOG": str(tmp_path / "log")}
    for _ in range(2):
        assert subprocess.run(["sh", "-c", st._UNLINK], env=env, capture_output=True).returncode == 0
    log = (tmp_path / "log").read_text()
    assert f"ip link del {st.SPLIT_TAP}" in log and "ip link del nps-vx0" in log
    assert f"docker rm -f {st.SPLIT_LINK} {st.PROBE}" in log


def test_a_split_run_fails_when_the_halves_cannot_reach_each_other(split_remote, rows, monkeypatch):
    fake = m._exec
    monkeypatch.setattr(m, "_exec", lambda vm, cmd, **k: "" if "/health" in cmd and "10.77." in cmd
                        else fake(vm, cmd, **k))
    with pytest.raises(RuntimeError, match="cross-host"):
        st.run_one(_split_row(rows), session="s", tokens_per_demand=TPD)


def test_cpu_of_a_split_run_is_its_busiest_host():
    a, b = {"cpuset": "1-7", "busy": 0.4, "per_core": {}}, {"cpuset": "1-7", "busy": 0.85, "per_core": {}}
    doc = st.cpu_merge({"vm2": a, "vm3": b})
    assert doc["busy"] == 0.85 and doc["hosts"] == {"vm2": a, "vm3": b} and st.cpu_failures(doc)
    assert st.cpu_merge({"vm2": a, "vm3": {**b, "busy": None}})["busy"] is None


def test_base_rtt_is_the_ping_mean():
    assert st.ping_mean_ms("rtt min/avg/max/mdev = 0.412/0.530/1.060/0.100 ms") == pytest.approx(0.53)
    with pytest.raises(RuntimeError, match="ping"):
        st.ping_mean_ms("100% packet loss")


def test_driver_runs_the_pair_after_both_its_hosts_queues_and_alongside_the_others(cluster, tmp_path, rows):
    few = _few(rows, 2) + [r for r in rows if r["venue"] == PAIR][:2]
    _drive(tmp_path, few, cluster)
    order = [(v, rid) for v, rid, _ in cluster.runs]
    first_pair = next(i for i, (v, _) in enumerate(order) if v == PAIR)
    assert all(i < first_pair for i, (v, _) in enumerate(order) if v in ("vm2", "vm3"))
    assert sum(v == PAIR for v, _ in order) == 2 and len(order) == len(few)


def test_resume_reads_a_split_run_on_its_first_host(cluster, tmp_path, rows, remote, monkeypatch):
    done = next(r for r in rows if r["venue"] == PAIR)
    seen = []

    def ex(vm, cmd, **k):
        seen.append(vm.name)
        return json.dumps({"status": "completed"}) + "\n---\n" + json.dumps({"ok": True, "failures": []})

    monkeypatch.setattr(m, "_exec", ex)
    assert st._done(done) and seen == ["vm2"]


def test_development_twins_clone_evaluation_rows_onto_development_seeds(rows):
    """A screen on development seeds (DEPR against DEPF): each kept evaluation row of the seed at
    the same place in the order (101 -> 1, 102 -> 2, 103 -> 3) becomes one row per arm, development role and run id,
    its host kept; split rows still run after every single-host row."""
    keep = {(2, 3), (2, 7), (4, 3)}
    dev = st.development_twins(rows, arms=("DEPF", "DEPR"), shapes=keep, workloads=("W0",))
    assert len(dev) == 2 * 3 * 3 * 3  # arms x shapes x Deltas x seeds
    assert {r["seed"] for r in dev} == set(mx.DEVELOPMENT_SEEDS) and {r["seed_role"] for r in dev} == {"development"}
    assert {r["arm"] for r in dev} == {"DEPF", "DEPR"} and {(r["clouds"], r["edges_per_cloud"]) for r in dev} == keep
    assert all(r["run_id"].endswith(f"_seed-{r['seed']}") and f"E-S_{r['arm']}_W0" in r["run_id"] for r in dev)
    assert len({r["run_id"] for r in dev}) == len(dev)
    mx.check_development_seeds(dev)
    pair = "+".join(st.SPLIT_PAIR)
    two = [r for r in dev if r["venue"] == pair]
    assert {r["clouds"] * (r["edges_per_cloud"] + 1) for r in two} == {16} and len(two) == 2 * 2 * 3 * 3  # every Delta
    assert [r["venue"] == pair for r in dev] == sorted(r["venue"] == pair for r in dev)  # split rows last
    assert all(m.ARMS[a] for a in ("DEPF", "DEPR")) and m.ARMS["DEPR"] == {"ALLOCATOR": "posted_random_fit"}


def test_a_scaleout_stage_is_all_development_or_all_evaluation(rows):
    dev = [{**r, "kappa": 4.0, "cap": 20.0, "onset": 0.0, "parallelism": 64.0}
           for r in st.development_twins(rows, arms=("DEPR",), shapes={(2, 3)}, workloads=("W0",))]
    ev = [{**r, "kappa": 4.0, "cap": 20.0, "onset": 0.0, "parallelism": 64.0} for r in rows[:4]]
    ts.check_stage_rows("scaleout", dev, epoch_s=1.5)
    ts.check_stage_rows("scaleout", ev, epoch_s=1.5)
    with pytest.raises(SystemExit, match="development"):
        ts.check_stage_rows("scaleout", dev + ev, epoch_s=1.5)
    with pytest.raises(SystemExit, match="development or tuning seeds"):  # an evaluation-role row on a development seed
        ts.check_stage_rows("scaleout", [{**dev[0], "seed_role": "evaluation"}], epoch_s=1.5)
    with pytest.raises(SystemExit, match="evaluation or tuning seeds"):
        ts.check_stage_rows("scaleout", [{**ev[0], "seed_role": "development"}], epoch_s=1.5)


# ------------------------------------------------------------------ EXA-I: the clearing interval column


def _exa(delta=2.0, interval=0.5, seed=101, **kw):
    return mx._row("E-S", "EXA", seed, delta=delta, exa_interval=interval, clouds=1, edges_per_cloud=2, **kw)


def test_exa_interval_below_delta_tags_the_run_id_and_leaves_the_arm_exa():
    r = _exa()
    assert r["run_id"] == "E-S_EXA_W0-rho1_tight_K1M2_D2_I0.5_seed-101" and r["arm"] == "EXA" and r["exa_interval"] == 0.5
    assert _exa(interval=1.0)["run_id"].endswith("_D2_I1_seed-101")
    for same in (_exa(interval=2.0), _exa(interval=None)):  # I = Delta, and unset: today's id
        assert same["run_id"] == "E-S_EXA_W0-rho1_tight_K1M2_D2_seed-101"
    assert "exa_interval" in mx.FIELDS and _exa(interval=None)["exa_interval"] is None


def test_exa_interval_column_roundtrips_and_an_older_csv_without_it_loads(tmp_path):
    import csv
    src = tmp_path / "s.csv"
    mx.write_csv([_exa(), _exa(interval=None, seed=102)], src)
    got = mx.read_matrix(src)
    assert [g["exa_interval"] for g in got] == [0.5, None]
    old = tmp_path / "old.csv"  # a CSV from before the column existed
    cols = [c for c in mx.FIELDS if c != "exa_interval"]
    with open(old, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(got)
    again = mx.read_matrix(old)
    assert len(again) == 2 and all(g.get("exa_interval") is None for g in again)
    mx.write_csv(again, tmp_path / "re.csv")  # and rewrites with the column empty
    assert [g["exa_interval"] for g in mx.read_matrix(tmp_path / "re.csv")] == [None, None]


def test_the_stage_check_refuses_an_interval_off_an_exa_row_or_one_that_does_not_divide_delta():
    ok = [{**_exa(), "cap": 20.0, "onset": 0.0, "parallelism": 64.0, "venue": "vm1"}]
    ts.check_stage_rows("scaleout", ok, 2.0)
    for bad, why in (({**ok[0], "arm": "DEP"}, "EXA"), ({**ok[0], "exa_interval": 0.7}, "divide"),
                     ({**ok[0], "exa_interval": 0.0}, "divide")):
        with pytest.raises(SystemExit, match=why):
            ts.check_stage_rows("scaleout", [bad], 2.0)


def test_an_exa_i_run_passes_the_interval_to_the_brokers_and_the_manifest(remote, rows):
    base = {**_row(rows), "arm": "EXA", "delta": 2.0}
    for interval, env, mval in ((0.5, "EXA_INTERVAL_S=0.5", 0.5), (None, "EXA_INTERVAL_S=''", None)):
        remote.cmds.clear(), remote.files.clear()
        st.run_one({**base, "exa_interval": interval}, session="s", tokens_per_demand=TPD)
        up = next(c for _, c in remote.cmds if " up -d" in c)
        assert env in up
        man = json.loads(next(v for p, v in remote.files.items() if p.endswith("manifest.json")))
        assert man["exa_interval_s"] == mval and man["epoch_s"] == 2.0
    remote.cmds.clear(), remote.files.clear()  # a row from an older CSV has no key at all
    st.run_one({k: v for k, v in base.items() if k != "exa_interval"}, session="s", tokens_per_demand=TPD)
    assert json.loads(next(v for p, v in remote.files.items() if p.endswith("manifest.json")))["exa_interval_s"] is None


def test_resume_and_twins_work_with_the_interval_tag(cluster, tmp_path, rows, remote, monkeypatch):
    tagged = {**_row(rows), "arm": "EXA", "delta": 2.0, "exa_interval": 0.5, "run_id": _exa()["run_id"]}
    other = {**_row(rows, arm="DEP", host=tagged["venue"]), "run_id": "E-S_DEP_x_seed-101"}
    fake = m._exec

    def ex(vm, cmd, **k):
        if cmd.startswith("cat ") and tagged["run_id"] in cmd:
            return json.dumps({"status": "completed"}) + "\n---\n" + json.dumps({"ok": True, "failures": []})
        return "" if cmd.startswith("cat ") else fake(vm, cmd, **k)

    monkeypatch.setattr(m, "_exec", ex)
    _drive(tmp_path, [tagged, other], cluster, resume=True)
    assert [rid for _, rid, _ in cluster.runs] == [other["run_id"]]
    dep = {**mx._row("E-S", "DEP", 101, delta=2.0, exa_interval=0.5, clouds=1, edges_per_cloud=2), "lam_star": 1.0}
    (twin,) = st.development_twins([dep], ("DEPR",), {(1, 2)}, {"W0"})
    assert twin["run_id"] == "E-S_DEPR_W0-rho1_tight_K1M2_D2_I0.5_seed-1" and twin["exa_interval"] == 0.5


# ------------------------------------------------------------------ EXA's variant: a development-seed screen


def test_exa_screen_runs_every_interval_on_development_seeds_with_the_cells_hosting(rows):
    """EXA's clearing interval is chosen per cell on development seeds 1-3 only: every evaluation EXA row of the
    first three evaluation seeds becomes one development row per candidate interval below its Delta that divides it
    (I = 1 included) plus EXA-epoch (I = Delta), on its cell's host, so the 16-broker EXA-I rows at Delta 2 and 4 run
    split like their cells."""
    scr = st.exa_screen(rows)
    mx.check_development_seeds(scr)
    mx.check_exa_interval(scr)
    assert {r["seed"] for r in scr} == set(mx.DEVELOPMENT_SEEDS) and {r["arm"] for r in scr} == {"EXA"}
    assert {r["seed_role"] for r in scr} == {"development"} and len({r["run_id"] for r in scr}) == len(scr)
    got = {}
    for r in scr:
        got.setdefault(r["delta"], set()).add(r["exa_interval"])
    assert got == {1.0: {0.25, 0.5, None}, 2.0: {0.25, 0.5, 1.0, None}, 4.0: {0.25, 0.5, 1.0, None}}
    cells = {(r["workload"], r["clouds"], r["edges_per_cloud"]) for r in rows if r["arm"] == "EXA"}
    assert len(scr) == len(cells) * (3 + 4 + 4) * 3
    venue = {(r["workload"], r["clouds"], r["edges_per_cloud"], r["delta"], r["seed"]): r["venue"] for r in rows
             if r["arm"] == "EXA"}
    assert all(r["venue"] == venue[(r["workload"], r["clouds"], r["edges_per_cloud"], r["delta"], 100 + r["seed"])]
               for r in scr)
    assert {r["exa_interval"] for r in scr if _b(r) == 16 and r["delta"] in (2.0, 4.0) and r["venue"] == PAIR} >= {1.0, 0.5}
    assert [r["venue"] == PAIR for r in scr] == sorted(r["venue"] == PAIR for r in scr)  # split rows last


def test_matrix_cli_writes_the_exa_screen(tmp_path):
    (tmp_path / "tuned.yaml").write_text("posted_cap: 20.0\nposted_onset: 0.0\ncbba_parallelism: 64.0\n")
    (tmp_path / "kappa.yaml").write_text("kappa: 4.0\n")
    out = tmp_path / "exa-screen.csv"
    mx.main(["--stage", "scaleout", "--exa-screen", "--tuned", str(tmp_path / "tuned.yaml"),
             "--kappa-file", str(tmp_path / "kappa.yaml"), "--out", str(out)])
    back = mx.read_matrix(out)
    assert len(back) == len(st.exa_screen(st.build())) and {r["seed_role"] for r in back} == {"development"}
    ts.check_stage_rows("scaleout", back, epoch_s=None)


def test_a_split_run_manifest_records_commit_images_and_both_hosts_clocks(split_remote, rows):
    st.run_one(_split_row(rows), session="s", tokens_per_demand=TPD)
    man = json.loads(next(v for p, v in split_remote.files.items() if p.endswith("manifest.json")))
    assert man["commit"] == m._git_commit() != ""
    assert set(man["image_digest"]) == {"vm2", "vm3"}
    assert {h: set(v) for h, v in man["clock_offsets"].items()} == {"vm2": {"start", "end"}, "vm3": {"start", "end"}}
    assert sum("chronyc" in c for _, c in split_remote.cmds) == 4  # each host, at start and at end


def test_a_run_without_a_commit_is_refused_before_any_remote_step(remote, rows, monkeypatch):
    monkeypatch.setattr(m, "_git_commit", lambda: "")
    with pytest.raises(RuntimeError, match="commit"):
        st.run_one(_row(rows), session="s", tokens_per_demand=TPD)
    assert not remote.cmds
