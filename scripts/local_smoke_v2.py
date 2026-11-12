"""Multi-process local smoke of the v2 arms on the laptop (12-PLAN V4c next, stream B).

Per arm, as separate processes on 127.0.0.1: one inference server per VM (the 34 kB tiny encoder of
deploy/local/models.yaml, pool P* from the laptop fixtures deploy/local/capacity/<vm>.json, ports 18080-18083),
the three DomainBroker CLIs (vm1 E1 :8080, vm2 E2 :8081, vm3 C :8082, addressed as ``--address vmN=127.0.0.1:PORT``),
the N_w workers of each VM on the endpoint backend (ports from 8083; vm4's register with C's broker) and the two
edge generators posting with ``"wait": true`` to their own ingress on one offered clock. Each arm runs its warm-up
(HBA's consensus warm-up only; logged, excluded) and then ``epochs`` measured epochs; afterwards every process is
stopped, the epoch logs are replayed (V-1, V-2, V-6) and the servers' per-epoch accounts give the inference gate
(G-a: busy thread-seconds at most P* x Delta, concurrency at most P*, on measured epochs).

    scripts/local_smoke_v2.sh [--arms DEP,EXA] [--epochs 20] [--out results/local-smoke-v2]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
CAP_DIR = "deploy/local/capacity"
MODELS = "deploy/local/models.yaml"
ARMS = ("DEP", "EXA", "CBBA", "HBA", "SL2", "MKT0", "FED0", "LED0", "GOV0", "PX0")
#: The centralised arms (V-9): vm1's v1 broker in oracle mode, every worker registered there, fed by the same two
#: edge generators; replayed on the replay's route-level path for centralised arms (W*(F), W_dep, V-1 and V-6).
CENTRAL = {"B1": "b1_v2", "RR": "rr_global", "B1C": "b1_continuous"}
#: The tiny model's passes cost about 0.18 ms per 1k tokens on the laptop; at this many tokens per demand unit a
#: pipeline's model stages take tens of ms, so C_v = P* x Delta binds at a few tens of pipelines per second.
TOKENS_PER_DEMAND = 262144.0
LIGHT_MS_PER_DEMAND = 100.0
BROKER_PORT = {"vm1": 8080, "vm2": 8081, "vm3": 8082}
EDGE_VM = {"E1": "vm1", "E2": "vm2"}
VMS = ("vm1", "vm2", "vm3", "vm4")
INFERENCE_PORT = {vm: 18080 + i for i, vm in enumerate(VMS)}
FIRST_WORKER_PORT = 8083
PORTS = (*range(8080, 8094), *INFERENCE_PORT.values())
HBA_WARMUP_EPOCHS = 5
#: W*(F) solve cap per epoch in the replay; beyond it W*(F) is the LP upper bracket (counted as w_f_brackets).
REPLAY_LIMIT_S = 5.0
#: Delta and the knee on the laptop. M-3 deadlines (2 x critical path) are 94-252 ms here, and a batched arm
#: (EXA, CBBA, HBA) spends up to 1.25 Delta of them waiting for tick k + 1, so Delta stays short.
EPOCH_S = 0.25
LAM_STAR = 30.0


@dataclass
class Proc:
    name: str
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    port: int | None = None


def capacity(vm: str) -> dict:
    return json.loads((ROOT / CAP_DIR / f"{vm}.json").read_text())


def warmup_epochs(arm: str) -> int:
    """HBA's consensus warm-up runs before the measurement window (V4c ruling 2); the other arms have none."""
    return HBA_WARMUP_EPOCHS if arm == "HBA" else 0


def replay_applies(arm: str) -> bool:
    """SL2 logs stage items outside P1's proved region; the replay's route-level gates do not apply to it."""
    return arm != "SL2"


def _owner() -> dict[str, str]:
    """VM -> the VM whose broker its workers register with (deploy/topology.yaml)."""
    from src.market.routes import load_topology
    topo = load_topology(ROOT / "deploy" / "topology.yaml")
    owner = {e.vm: e.vm for e in topo.edges.values()}
    for c in topo.clouds.values():
        owner.update({v: c.broker_vm for v in c.vms})
    return owner


def broker_ports(arm: str) -> list[int]:
    return [BROKER_PORT["vm1"]] if arm in CENTRAL else list(BROKER_PORT.values())


def processes(arm: str, *, run_dir: str, epoch_t0: float, epoch_s: float, seed: int = 11) -> list[Proc]:
    """Servers, brokers and workers of one arm's run (the generators start later, on the offered clock)."""
    from scripts.multi_vm_runner import ARMS as SWITCHES
    from src.market.ablation import Flags

    py = sys.executable
    clock = {"EPOCH_T0": str(epoch_t0), "EPOCH_S": str(epoch_s)}
    knobs = {"WORKER_INFERENCE_TOKENS_PER_DEMAND": str(TOKENS_PER_DEMAND),
             "WORKER_LIGHT_MS_PER_DEMAND": str(LIGHT_MS_PER_DEMAND)}
    procs = [Proc(f"inference-{vm}", [py, "-m", "src.inference.server", "--models", MODELS,
                                      "--p", str(capacity(vm)["p_star"]), "--epoch-s", str(epoch_s),
                                      "--epoch-t0", str(epoch_t0), "--port", str(port)], port=port)
             for vm, port in INFERENCE_PORT.items()]
    address = [f"{vm}=127.0.0.1:{p}" for vm, p in BROKER_PORT.items()]
    if arm in CENTRAL:
        env = {**clock, **knobs, **Flags().record(), "PLACEMENT_MODE": CENTRAL[arm], "EPOCH_LOG_DIR": run_dir,
               "RUN_ID": arm, "CAPACITY_DIR": CAP_DIR, "WORKER_INFERENCE_MODEL_MAP": MODELS}
        procs.append(Proc("broker-vm1", [py, "-m", "src.broker.neural_broker", "--domain", "E1", "--host",
                                         "127.0.0.1", "--port", str(BROKER_PORT["vm1"])], env, BROKER_PORT["vm1"]))
        owner = {vm: "vm1" for vm in VMS}
    else:
        env = {**clock, **knobs, **Flags.from_env(SWITCHES[arm]).record(), "HBA_SEED": str(seed)}
        procs += [Proc(f"broker-{vm}", [py, "-m", "src.broker.domain_broker", "--vm", vm, "--port", str(port),
                                        "--host", "127.0.0.1", "--address", *address, "--capacity-dir", CAP_DIR,
                                        "--models", MODELS, "--run-dir", run_dir, "--run-id", arm], env, port)
                  for vm, port in BROKER_PORT.items()]
        owner = _owner()
    port = FIRST_WORKER_PORT
    for vm in VMS:
        for i in range(capacity(vm)["n_w"]):
            procs.append(Proc(f"{vm}-worker-{i}", [
                py, "-m", "src.worker", "--node-id", f"{vm}-worker-{i}", "--domain", f"d{vm[2:]}", "--slice", "URLLC",
                "--broker-url", f"http://127.0.0.1:{BROKER_PORT[owner[vm]]}", "--port", str(port),
                "--callback-url", f"http://127.0.0.1:{port}"],
                {**knobs, "WORKER_COMPUTE_BACKEND": "endpoint", "WORKER_INFERENCE_API": "decide",
                 "WORKER_INFERENCE_ENDPOINT": f"http://127.0.0.1:{INFERENCE_PORT[vm]}",
                 "WORKER_INFERENCE_MODEL_MAP": MODELS, "WORKER_INFERENCE_SERVICE_CURVE": f"{CAP_DIR}/{vm}.json"},
                port))
            port += 1
    return procs


def generator_argv(origin: str, *, run_dir: str, seed: int, lam_star: float, warmup_s: float, duration_s: float,
                   t0: float, epoch_t0: float, epoch_s: float, kappa: float = 1.0, arm: str = "DEP") -> list[str]:
    """One edge generator; its deploy dir (in the run dir) links the topology, WAN table, local models and fixtures.
    A centralised arm's generators both post to vm1's broker."""
    d = Path(run_dir) / "deploy"
    d.mkdir(parents=True, exist_ok=True)
    for name, src in (("topology.yaml", "deploy/topology.yaml"), ("wan.yaml", "deploy/wan.yaml"),
                      ("models.yaml", MODELS), ("capacity", CAP_DIR)):
        if not (d / name).exists():
            (d / name).symlink_to(ROOT / src)
    return [sys.executable, "-m", "src.workload.edge_generator", "--origin", origin,
            "--broker-url", f"http://127.0.0.1:{BROKER_PORT['vm1' if arm in CENTRAL else EDGE_VM[origin]]}",
            "--seed", str(seed),
            "--lam-star", str(lam_star), "--kappa", str(kappa), "--warmup", str(warmup_s), "--duration",
            str(duration_s), "--t0", str(t0), "--epoch-t0", str(epoch_t0), "--epoch-s", str(epoch_s),
            "--tokens-per-demand", str(TOKENS_PER_DEMAND), "--light-ms-per-demand", str(LIGHT_MS_PER_DEMAND),
            "--deploy-dir", str(d), "--out-dir", str(run_dir)]


def summarize(run_dir, metrics: dict, *, t_measure: float, epoch_t0: float, epoch_s: float, replayed) -> dict:
    """Offered and admitted in the measured window, replay gate failures per measured epoch, the inference gate."""
    from src.measurement.epoch_log import read_run

    reqs = [r for p in sorted(Path(run_dir).glob("gen-*.jsonl")) for r in map(json.loads, p.read_text().splitlines())
            if r["kind"] == "request" and r["t_offered"] >= t_measure]
    k0 = math.floor((t_measure - epoch_t0) / epoch_s + 1e-9)
    measured = [r for r in replayed if r.epoch >= k0]
    row = {"k0": k0, "offered": len(reqs), "admitted": sum(r.get("route_id") is not None for r in reqs),
           "post_errors": sum("error" in r for r in reqs), "epochs": len(measured),
           **{g: sum(any(f.startswith(g + " ") for f in r.failures) for r in measured) for g in ("V-1", "V-2", "V-6")},
           "other_gate_failures": sum(any(f.split()[0] not in ("V-1", "V-2", "V-6") for f in r.failures)
                                      for r in measured),
           "warmup_gate_failures": sum(bool(r.failures) for r in replayed if r.epoch < k0),
           # 12-PLAN ruling 1: epochs the brokers' overrun ticks skipped (whole run), and their measured rejections
           "skipped_epochs": sum(len(r.skipped_epochs) for r in read_run(run_dir)),
           "epoch_skipped": sum(r.get("reject_reason") == "epoch_skipped" for r in reqs)}
    bad, share = [], 0.0
    for vm, m in sorted(metrics.items()):
        if m["max_concurrency"] > m["p"]:
            bad.append(f"{vm} concurrency {m['max_concurrency']} > P* {m['p']}")
        for e in m["epochs"]:
            if e["k"] < k0:
                continue
            share = max(share, e["busy_s"] / e["capacity_thread_s"])
            if e["busy_s"] > e["capacity_thread_s"] * (1 + 1e-9):
                bad.append(f"{vm} epoch {e['k']} busy {e['busy_s']:.3f} s > {e['capacity_thread_s']:.3f} s")
    row.update(inference_gate="FAIL " + "; ".join(bad) if bad else "pass", max_busy_share=share)
    from scripts.replay.gate_dispatch import g_e
    from scripts.replay.gates import _stage_rows

    rows = _stage_rows(run_dir)  # G-e needs t_ready on every row (the DomainBroker's lack it until stream A adds it)
    if rows and all(r.get("t_ready") is not None for r in rows):
        ge = g_e(rows, {vm: m["p"] for vm, m in metrics.items()}, epoch_t0, epoch_s, k0)
        row["G-e"] = {"mean_lag_ms": 1000 * ge["mean_lag_s"], "max_share": ge["max_share"], "stages": ge["stages"],
                      "mean_share": {vm: sum(e.values()) / len(e) for vm, e in ge["share"].items() if e}}
    else:
        row["G-e"] = "n/a"
    return row


#: Arms whose design breaks a gate's premise: there the gate counts the arm's effect (reported, not a failure).
#: With the reservation ledger off (LED0, DEPF-LED0) there is no hold and no within-epoch decrement: V-1 and V-6 count
#: the over-commitment, which is the arm's finding. Read from the flags as the replay does; the arm name for rows without.
MEASURED_GATES = {"LED0": ("V-1", "V-6")}


def gates_ok(row: dict, flags: dict | None = None) -> bool:
    skip = MEASURED_GATES["LED0"] if (flags or {}).get("RESERVATION_LEDGER") == "off" else MEASURED_GATES.get(row["arm"], ())
    return row["inference_gate"] == "pass" and all(row[g] in (0, "n/a") for g in ("V-1", "V-2", "V-6") if g not in skip)


def ports_in_use() -> list[int]:
    busy = []
    for p in PORTS:
        with socket.socket() as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", p)) == 0:
                busy.append(p)
    return busy


def _wait(pred, timeout_s: float, what: str) -> None:
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            if pred():
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise TimeoutError(what)


def _stop(running: list[subprocess.Popen]) -> None:
    for p in running:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)  # a broker writes its open epoch line at shutdown
    end = time.time() + 15
    for p in running:
        try:
            p.wait(max(0.1, end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def run_arm(arm: str, out_root, *, epochs: int = 20, epoch_s: float = EPOCH_S, lam_star: float = LAM_STAR,
            seed: int = 11) -> dict:
    from scripts.replay import replay
    from src.measurement.epoch_log import read_run

    if ports_in_use():
        raise RuntimeError(f"ports in use before {arm}: {ports_in_use()}")
    run_dir = Path(out_root).resolve() / arm
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    epoch_t0 = float(math.floor(time.time()))
    plan = processes(arm, run_dir=str(run_dir), epoch_t0=epoch_t0, epoch_s=epoch_s, seed=seed)
    running: list[subprocess.Popen] = []

    def start(p: Proc) -> subprocess.Popen:
        f = open(logs / f"{p.name}.log", "w")
        running.append(subprocess.Popen(p.argv, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1", **p.env},
                                        stdout=f, stderr=subprocess.STDOUT, start_new_session=True))
        f.close()
        return running[-1]

    try:
        for p in plan:
            if "-worker-" not in p.name:
                start(p)
        for p in plan:
            if "-worker-" not in p.name:
                _wait(lambda: httpx.get(f"http://127.0.0.1:{p.port}/health", timeout=1).status_code == 200, 60,
                      f"{p.name} healthy")
        for p in plan:
            if "-worker-" in p.name:
                start(p)
        expect: dict[str, int] = {}
        for p in plan:
            if "-worker-" in p.name:
                url = p.argv[p.argv.index("--broker-url") + 1]
                expect[url] = expect.get(url, 0) + 1
        for url, n in expect.items():
            _wait(lambda: httpx.get(f"{url}/health", timeout=1).json()["workers"] >= n, 60, f"{n} workers at {url}")
        warm = warmup_epochs(arm) * epoch_s
        t0 = epoch_t0 + epoch_s * math.ceil((time.time() + 3 * epoch_s - epoch_t0) / epoch_s)
        gens = [start(Proc(f"gen-{o}", generator_argv(o, run_dir=str(run_dir), seed=seed, lam_star=lam_star,
                                                       warmup_s=warm, duration_s=epochs * epoch_s, t0=t0,
                                                       epoch_t0=epoch_t0, epoch_s=epoch_s, arm=arm)))
                for o in EDGE_VM]
        for g in gens:
            if g.wait(timeout=t0 - time.time() + warm + epochs * epoch_s + 120) != 0:
                raise RuntimeError(f"{arm}: a generator exited {g.returncode}; see {logs}")
        try:  # the pipelines still running finish (bounded), then two ticks close the last epoch lines
            _wait(lambda: all(httpx.get(f"http://127.0.0.1:{p}/health", timeout=1).json()["active_pipelines"] == 0
                              for p in broker_ports(arm)), 30, "brokers drained")
        except TimeoutError:
            pass
        time.sleep(2 * epoch_s)
        metrics = {vm: httpx.get(f"http://127.0.0.1:{p}/metrics", timeout=5).json()
                   for vm, p in INFERENCE_PORT.items()}
        (run_dir / "inference-metrics.json").write_text(json.dumps(metrics, indent=1))
    finally:
        _stop(running)
    if replay_applies(arm):  # a centralised arm takes the replay's route-level path (stream A)
        results, totals = replay.replay_run(run_dir, tokens_per_demand=TOKENS_PER_DEMAND, time_limit_s=REPLAY_LIMIT_S)
    else:
        results, totals = [], {"w_f_brackets": "n/a"}
    t_measure = t0 + warm
    row = {"arm": arm, **summarize(run_dir, metrics, t_measure=t_measure, epoch_t0=epoch_t0, epoch_s=epoch_s,
                                   replayed=results), "w_f_brackets": totals["w_f_brackets"],
           "offered_sequence_hash": sorted({json.loads(p.read_text())["offered_sequence_hash"]
                                            for p in run_dir.glob("gen-*.json")}),
           **{k: totals.get(k) for k in ("w_f", "w_dep", "w_f_minus_w_dep")}}
    if arm in CENTRAL:  # route-level V-1 (W_dep <= W*(F)) and V-6 apply; no counts, so no V-2 (B1C: realised only)
        row.update({"V-2": "n/a"})
    elif not replay_applies(arm):
        row.update({"V-1": "n/a", "V-2": "n/a", "V-6": "n/a", "epochs": len({r.epoch for r in read_run(run_dir)
                                                                            if r.epoch >= row["k0"]})})
    if warm:  # HBA's consensus warm-up: logged, excluded from the measured epochs, reported as control overhead
        k0 = math.floor((t_measure - epoch_t0) / epoch_s + 1e-9)
        ctl = [r.control for r in read_run(run_dir) if r.epoch < k0 and r.control.get("arm") == "hormone"]
        row.update(warmup_epochs=warmup_epochs(arm), warmup_cbra_steps=sum(c.get("cbra_steps", 0) for c in ctl),
                   warmup_control_ms=sum(c.get("control_ms", 0.0) for c in ctl))
    from scripts.analyze_v2 import traffic_summary
    from scripts.replay.gates import g_traffic

    # cross-domain information per measured epoch (12-PLAN section 13 package 2) and its wire-vs-log check
    row.update(traffic=traffic_summary(run_dir, k0=row.get("k0"))["arms"], traffic_gate=g_traffic(run_dir))
    (run_dir / "summary.json").write_text(json.dumps(row, indent=1))
    return row


def run(arms, out_root, *, epochs: int = 20, **kw) -> list[dict]:
    return [run_arm(a, out_root, epochs=epochs, **kw) for a in arms]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epoch-s", type=float, default=EPOCH_S)
    ap.add_argument("--lam-star", type=float, default=LAM_STAR)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="results/local-smoke-v2")
    a = ap.parse_args(argv)
    rows = []
    for arm in a.arms.split(","):
        rows.append(run_arm(arm, a.out, epochs=a.epochs, epoch_s=a.epoch_s, lam_star=a.lam_star, seed=a.seed))
        print(json.dumps(rows[-1]), flush=True)
    cols = ("arm", "offered", "admitted", "post_errors", "epochs", "skipped_epochs", "epoch_skipped", "V-1", "V-2",
            "V-6", "inference_gate", "max_busy_share")
    print("\n" + " | ".join(cols))
    for r in rows:
        print(" | ".join(f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    left = ports_in_use()
    print("ports still in use:", left or "none")
    ok = all(gates_ok(r) for r in rows) and not left
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
