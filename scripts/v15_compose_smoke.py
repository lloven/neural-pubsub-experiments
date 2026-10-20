"""V15 rungs 2 and 3: smokes of the v2 arms on the local v2 compose (deploy/docker-compose.local-v2.yaml).

Per run: the compose (three DomainBroker CLIs, eight endpoint workers, one inference server with the tiny model)
comes up under project ``nps-v15`` with the arm's switches, the two edge generators run as one-off containers of
the platform image in the compose network (``docker compose run``), then everything is stopped and removed. The
epoch logs (results/local-v2/<run id>) are replayed (V-1, V-2, V-6; SL2 by its own path), V-5 and V-7 are checked
(scripts/replay/gates.py) and the manipulation checks are read off the logs. The laptop's knobs are the
multi-process smoke's (scripts/local_smoke_v2.py). One server stands for the four VMs, so its pool is the sum of
their P*; the image is used as built (``--no-build``: build it from the tested commit first).

    python -m scripts.v15_compose_smoke --arms DEP,EXA [--epochs 20] [--workload W5 --dynamic-f 0.3]
        [--template cqi_chain] [--tag -w5]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import httpx

from scripts.local_smoke_v2 import (CAP_DIR, EPOCH_S, LAM_STAR, LIGHT_MS_PER_DEMAND, MODELS, REPLAY_LIMIT_S,
                                    TOKENS_PER_DEMAND, VMS, capacity, gates_ok, replay_applies, summarize,
                                    warmup_epochs)

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = "deploy/docker-compose.local-v2.yaml"
PROJECT = "nps-v15"
EDGE_SERVICE = {"E1": "broker-e1", "E2": "broker-e2"}
BROKERS = {"broker-e1": 2, "broker-e2": 2, "broker-c": 4}  # service -> workers registering with it
RESULTS = ROOT / "results" / "local-v2"


def compose_base() -> list[str]:
    return ["docker", "compose", "-p", PROJECT, "-f", str(ROOT / COMPOSE)]


def compose_env(arm: str, *, run_id: str, epoch_t0: float, epoch_s: float, seed: int) -> dict[str, str]:
    from scripts.multi_vm_runner import ARMS as SWITCHES

    return {"RUN_ID": run_id, "EPOCH_T0": str(epoch_t0), "EPOCH_S": str(epoch_s), "HBA_SEED": str(seed),
            "WORKER_INFERENCE_TOKENS_PER_DEMAND": str(TOKENS_PER_DEMAND),
            "WORKER_LIGHT_MS_PER_DEMAND": str(LIGHT_MS_PER_DEMAND),
            "INFERENCE_P": str(sum(capacity(vm)["p_star"] for vm in VMS)), **SWITCHES[arm]}


def stage_deploy(run_dir) -> Path:
    """Copies (a container cannot follow host symlinks) of the files the generator reads."""
    d = Path(run_dir) / "deploy"
    d.mkdir(parents=True, exist_ok=True)
    for name, src in (("topology.yaml", "deploy/topology.yaml"), ("wan.yaml", "deploy/wan.yaml"),
                      ("models.yaml", MODELS)):
        shutil.copyfile(ROOT / src, d / name)
    shutil.copytree(ROOT / CAP_DIR, d / "capacity", dirs_exist_ok=True)
    return d


def generator_argv(origin: str, *, run_id: str, seed: int, lam_star: float, warmup_s: float, duration_s: float,
                   t0: float, epoch_t0: float, epoch_s: float, workload: str = "W0", dynamic_f: float = 0.0,
                   template: str | None = None, kappa: float = 1.0) -> list[str]:
    run = f"/results/local-v2/{run_id}"
    svc = EDGE_SERVICE[origin]
    argv = [*compose_base(), "run", "--rm", "--no-deps", "-T", "--entrypoint", "python3", svc,
            "-m", "src.workload.edge_generator", "--origin", origin, "--broker-url", f"http://{svc}:8080",
            "--seed", str(seed), "--workload", workload, "--dynamic-f", str(dynamic_f), "--lam-star", str(lam_star),
            "--kappa", str(kappa), "--warmup", str(warmup_s), "--duration", str(duration_s), "--t0", str(t0),
            "--epoch-t0", str(epoch_t0), "--epoch-s", str(epoch_s), "--tokens-per-demand", str(TOKENS_PER_DEMAND),
            "--light-ms-per-demand", str(LIGHT_MS_PER_DEMAND), "--deploy-dir", f"{run}/deploy", "--out-dir", run]
    return argv + (["--template", template] if template else [])


def manipulation(run_dir) -> dict:
    """V-11 off the epoch logs: per block the posted price's range and its correlation with u = used / full; the
    share of admitted requests on a route whose edge is not their origin."""
    from src.measurement.epoch_log import read_run

    recs = read_run(run_dir)
    origin = {a.req_id: a.origin for r in recs for a in r.arrivals}
    series: dict[str, list] = {}
    for r in recs:
        for b, p in r.prices.items():
            full = r.full.get(b) or 0
            series.setdefault(f"{b[0]}/{b[1]}", []).append((r.used.get(b, 0) / full if full else 0.0, p))
    price = {}
    for b, xs in series.items():
        u, p = zip(*xs)
        corr = statistics.correlation(u, p) if len(xs) > 2 and len(set(u)) > 1 and len(set(p)) > 1 else None
        price[b] = {"min": min(p), "max": max(p), "corr_u": corr, "n": len(xs)}
    adm = [d for r in recs for d in r.decisions if d.route_id]
    off = sum(d.route_id.split("/")[2] != origin.get(d.req_id) for d in adm)
    return {"admitted": len(adm), "non_origin_edge_fraction": off / len(adm) if adm else 0.0, "price": price,
            "prices_move": any(v["max"] > v["min"] and (v["corr_u"] or 0) > 0 for v in price.values())}


def _sh(argv, env, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=ROOT, env=env, check=True, text=True, capture_output=True, **kw)


def _health(service: str, env) -> dict:
    code = "import httpx, json; print(json.dumps(httpx.get('http://localhost:8080/health', timeout=2).json()))"
    out = subprocess.run([*compose_base(), "exec", "-T", service, "python3", "-c", code], cwd=ROOT, env=env,
                         text=True, capture_output=True)
    return json.loads(out.stdout) if out.returncode == 0 else {}


def _wait(pred, timeout_s: float, what: str) -> None:
    end = time.time() + timeout_s
    while time.time() < end:
        if pred():
            return
        time.sleep(0.5)
    raise TimeoutError(what)


def run_arm(arm: str, *, epochs: int = 20, epoch_s: float = EPOCH_S, lam_star: float = LAM_STAR, seed: int = 11,
            workload: str = "W0", dynamic_f: float = 0.0, template: str | None = None, tag: str = "") -> dict:
    from scripts.replay import gates, replay

    run_id = f"v15-{arm}{tag}"
    run_dir = RESULTS / run_id
    shutil.rmtree(run_dir, ignore_errors=True)
    stage_deploy(run_dir)
    epoch_t0 = float(math.floor(time.time()))
    env = {**os.environ, **compose_env(arm, run_id=run_id, epoch_t0=epoch_t0, epoch_s=epoch_s, seed=seed)}
    env["OFFERED_TEMPLATES"] = template or ""  # V-5: the brokers pack only the offered template's recipes
    warm = warmup_epochs(arm) * epoch_s
    try:
        _sh([*compose_base(), "up", "-d", "--no-build"], env)
        _wait(lambda: all(_health(s, env).get("workers", -1) >= n for s, n in BROKERS.items()), 90,
              "brokers healthy with their workers")
        # the generator containers take a few seconds to start: the offered clock starts after that
        t0 = epoch_t0 + epoch_s * math.ceil((time.time() + 12 - epoch_t0) / epoch_s)
        gens = [subprocess.Popen(generator_argv(o, run_id=run_id, seed=seed, lam_star=lam_star, warmup_s=warm,
                                                duration_s=epochs * epoch_s, t0=t0, epoch_t0=epoch_t0,
                                                epoch_s=epoch_s, workload=workload, dynamic_f=dynamic_f,
                                                template=template),
                                 cwd=ROOT, env=env, stdout=open(run_dir / f"gen-{o}.log", "w"),
                                 stderr=subprocess.STDOUT)
                for o in EDGE_SERVICE]
        for g in gens:
            if g.wait(timeout=t0 - time.time() + warm + epochs * epoch_s + 180) != 0:
                raise RuntimeError(f"{arm}: a generator exited {g.returncode}; see {run_dir}")
        try:
            _wait(lambda: all(_health(s, env).get("active_pipelines", 1) == 0 for s in BROKERS), 30, "drained")
        except TimeoutError:
            pass
        time.sleep(2 * epoch_s)
        metrics = {"shared": httpx.get("http://127.0.0.1:18080/metrics", timeout=5).json()}
        (run_dir / "inference-metrics.json").write_text(json.dumps(metrics, indent=1))
    finally:
        logs = subprocess.run([*compose_base(), "logs", "--no-color"], cwd=ROOT, env=env, text=True,
                              capture_output=True)
        (run_dir / "compose.log").write_text(logs.stdout + logs.stderr)
        subprocess.run([*compose_base(), "stop", "-t", "15"], cwd=ROOT, env=env, capture_output=True)
        subprocess.run([*compose_base(), "down", "-v", "--remove-orphans"], cwd=ROOT, env=env, capture_output=True)
    results, totals = replay.replay_run(run_dir, tokens_per_demand=TOKENS_PER_DEMAND, time_limit_s=REPLAY_LIMIT_S)
    t_measure = t0 + warm
    row = {"arm": arm, "run_id": run_id, "workload": workload, "template": template,
           **summarize(run_dir, metrics, t_measure=t_measure, epoch_t0=epoch_t0, epoch_s=epoch_s,
                       replayed=results if replay_applies(arm) else []),
           "w_f_brackets": totals["w_f_brackets"], "w_f_solve_s_max": max((r.w_f_solve_s for r in results),
                                                                          default=0.0)}
    if not replay_applies(arm):
        row.update({"V-1": "n/a", "V-2": "n/a", "V-6": "n/a", "sl2_epochs": len(results),
                    "sl2_wf_minus_w": sum((r.w_f or 0) - r.w_dep for r in results)})
    v5, v7 = gates.v5(run_dir, results), gates.v7(run_dir, ROOT / MODELS)
    events = [json.loads(x) for p in sorted(run_dir.glob("gen-*.jsonl")) for x in p.read_text().splitlines()]
    row.update({"V-5_epochs": v5["epochs"], "V-5": len(v5["failures"]),
                "V-5_single_template_other_recipes": v5["single_template_other_recipes"], "V-7_rows": v7["rows"],
                "V-7": len(v7["failures"]), "V-7_first": v7["failures"][:3],
                "w5_events": sum(e["kind"] == "event" for e in events),
                "w5_applied": sum(e["kind"] == "event" and (e.get("reply") or {}).get("status") == "applied"
                                  for e in events),
                **{f"m_{k}": v for k, v in manipulation(run_dir).items() if k != "price"}})
    (run_dir / "summary.json").write_text(json.dumps({**row, "manipulation": manipulation(run_dir)}, indent=1,
                                                     default=str))
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", default="DEP")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epoch-s", type=float, default=EPOCH_S)
    ap.add_argument("--lam-star", type=float, default=LAM_STAR)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--workload", default="W0")
    ap.add_argument("--dynamic-f", type=float, default=0.0)
    ap.add_argument("--template", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    rows = []
    for arm in a.arms.split(","):
        rows.append(run_arm(arm, epochs=a.epochs, epoch_s=a.epoch_s, lam_star=a.lam_star, seed=a.seed,
                            workload=a.workload, dynamic_f=a.dynamic_f, template=a.template, tag=a.tag))
        print(json.dumps(rows[-1], default=str), flush=True)
    return 0 if all(gates_ok(r) and r["V-7"] == 0 and r["V-5"] == 0 for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
