#!/usr/bin/env python3
"""Pre-campaign testbed sequence, one stage at a time from VM1 under tmux (08b sections 1.1 and 5, 15 section 3.5).

Stages, in order: remote smoke, knee (rerun once at the derived Delta if it is not 2 s), kappa, baseline tuning, pilot, then the campaign (rows from ``scripts.experiment_matrix_v2 --stage`` and
``--tuning``). ``run`` takes ``~/5GTN-LOCK`` on all four VMs for the whole stage (refusing a lock that is not its
own), runs the rows serially through the runner with real inference, gates every run in the platform image on the
control core, prints a progress line per run, appends to the host operations log, and stops at the first run that
fails or fails a gate. ``analyze`` prints a stage's decision quantities from the runs' ``gates.json``.

    python3 -m scripts.testbed_sequence run --stage knee --matrix knee.csv --lam-star 6 --kappa 1 \\
        --epoch-s 2 --tokens-per-demand 3000 [--resume] [--dry-run]
    python3 -m scripts.testbed_sequence gate results/v2/<run id>      # in the platform image (numpy, scipy)
    python3 -m scripts.testbed_sequence analyze --stage knee --matrix knee.csv
    python3 -m scripts.testbed_sequence analyze --stage kappa --matrix kappa.csv   # writes deploy/kappa.yaml
    python3 -m scripts.testbed_sequence predict --lam 6               # tokens per demand predicted for a knee

The host side (``run``) imports no numpy or scipy: VM1's host python has httpx and yaml only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from scripts import multi_vm_runner as m
from scripts.experiment_matrix_v2 import KAPPA_ARM, KAPPA_BIND_TARGET, KAPPA_RHO, KAPPA_TARGET, KNEE_LAM_REF, read_matrix
from src.market.defaults import DEFAULT_STALE_PEER_EPOCHS

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
OPSLOG = "~/nps-v2/OPERATIONS_LOG.md"
GATE_IMAGE = "neural-pubsub:latest"
CENTRAL = {"b1_v2": "B1", "rr_global": "RR", "b1_continuous": "B1C"}

#: 15 section 3.1 (F-11): Delta = 12 / lambda* in half seconds; a knee outside [2.4, 12] stops for a re-plan.
ARRIVALS_PER_EPOCH = 12.0
KNEE_BAND = (2.4, 12.0)
KNEE_TARGET = 6.0
#: 08b section 5: the latency prior and the pilot re-time rule.
SIGMA_D_PRIOR_MS = 71.4
RUN_MIN = 14.4


class StageStopped(RuntimeError):
    """A run failed or failed a gate: the stage stops there (the lock is released)."""


#: Ruling R6: overload is the point of the knee, so its G-b and G-d failures are reported, not stopping; G-d is
#: still printed loudly (idling while calls are queued is an instrument defect, not a load effect).
REPORT_ONLY = {"knee": ("G-b ", "G-d ")}
CORE0_WARN = 0.80  # ruling R5: core-0 mean busy share above this is an instrument warning


#: A kappa run that admits nothing is the measurement at that kappa (every request priced out), so in the kappa stage
#: the vacuity checks that only follow from no admission are reported, not stopping.
PRICED_OUT_VACUITY = ("vacuous: admitted 0 ", "vacuous: G-a checked 0", "vacuous: G-d checked 0", "vacuous: G-b checked 0")


def blocking_failures(stage: str, failures) -> list[str]:
    fails = [f for f in failures if not f.startswith(REPORT_ONLY.get(stage, ()))]
    if stage == "kappa" and any(f.startswith(PRICED_OUT_VACUITY[0]) for f in fails):
        fails = [f for f in fails if not f.startswith(PRICED_OUT_VACUITY)]
    return fails


def core0_warnings(doc) -> list[str]:
    out = []
    for vm, x in sorted(doc.items()):
        if x is None:
            out.append(f"no core-0 reading from {vm}")
        elif x > CORE0_WARN:
            out.append(f"core 0 on {vm} busy {100 * x:.0f}% (> {100 * CORE0_WARN:.0f}%)")
    return out


def check_stage_rows(stage: str, rows, epoch_s: float) -> None:
    """Knee rows run at their own Delta (the fixed-point rerun has its own rows), as every kappa, tuning and pilot row at --epoch-s; the pilot runs at the tuned
    posted cap, onset and CBBA parallelism (ruling R4)."""
    if stage in ("knee", "kappa", "tuning", "pilot", "campaign", "strengthen", "rebase", "binding", "extension") and any(abs(r["delta"] - epoch_s) > 1e-9 for r in rows):
        raise SystemExit(f"{stage} rows are at Delta {sorted({r['delta'] for r in rows})} s, --epoch-s is {epoch_s}")
    if stage in ("pilot", "campaign", "scaleout", "strengthen", "rebase", "binding", "extension") and any(r[k] is None for r in rows for k in ("cap", "onset", "parallelism")):
        raise SystemExit(f"{stage} rows lack the tuned values: build them with --tuned deploy/tuned.yaml")
    roles = {r["seed_role"] for r in rows}
    if stage == "scaleout" and len(roles) > 1:
        raise SystemExit(f"a scaleout stage is all development or all evaluation rows, not {sorted(roles)}")
    if stage in ("campaign", "scaleout", "rebase", "binding", "extension") and not (stage == "scaleout" and roles == {"development"}):
        from scripts.experiment_matrix_v2 import check_campaign_seeds
        try:
            check_campaign_seeds(rows)
        except ValueError as e:
            raise SystemExit(str(e)) from None
    if stage == "strengthen" or (stage == "scaleout" and roles == {"development"}):  # a development screen (DEPR)
        from scripts.experiment_matrix_v2 import check_development_seeds
        try:
            check_development_seeds(rows)
        except ValueError as e:
            raise SystemExit(str(e)) from None
    from scripts.experiment_matrix_v2 import check_exa_interval
    try:
        check_exa_interval(rows)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if stage == "scaleout":  # Delta is each row's own (the sweep); its host VM is in venue
        from scripts.scaleout.stage import HOSTS
        if any(r["experiment"] != "E-S" or not set(r["venue"].split("+")) <= set(HOSTS) for r in rows):
            raise SystemExit("scaleout rows must be E-S rows with their host VM in venue (build with --stage scaleout)")


def run_expectations(run_dir):
    """(topology, generator records, VMs with inference metrics) a run must have: an emulated run's own nested
    topology (``<run_dir>/deploy``, E-S), else the testbed's."""
    from src.market.routes import load_topology

    emu = Path(run_dir) / "deploy" / "topology.yaml"
    if emu.exists():
        topo = load_topology(emu)
        return topo, len(topo.edges), {e.vm for e in topo.edges.values()} | {v for c in topo.clouds.values() for v in c.vms}
    topo = load_topology(DEPLOY / "topology.yaml")
    return topo, len(topo.edges), {v.name for v in m.VMS}


# ---------------------------------------------------------------------------- knee, Delta, tokens per demand


def knee_fit(rates, completion) -> float:
    """Breakpoint of a continuous two-segment fit of completion against offered rate (least squares over a grid
    of breakpoints strictly inside the rates), the v1 knee method."""
    import numpy as np

    x, y = np.asarray(rates, float), np.asarray(completion, float)
    best = (math.inf, None)
    for k in np.linspace(x.min(), x.max(), 401)[1:-1]:
        a = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - k)])
        coef, *_ = np.linalg.lstsq(a, y, rcond=None)
        sse = float(((a @ coef - y) ** 2).sum())
        if sse < best[0] - 1e-12:
            best = (sse, float(k))
    return best[1]


def delta_for(lam: float) -> float:
    return max(0.5, round(ARRIVALS_PER_EPOCH / lam / 0.5) * 0.5)


def in_band(lam: float) -> bool:
    return KNEE_BAND[0] - 1e-9 <= lam <= KNEE_BAND[1] + 1e-9


def _service(tpd: float, deploy=DEPLOY):
    from src.broker.b1_v2 import service_table_from_curves
    from src.inference.server import load_models_yaml
    from src.market.routes import load_topology

    topo = load_topology(Path(deploy) / "topology.yaml")
    vms = sorted({e.vm for e in topo.edges.values()} | {v for c in topo.clouds.values() for v in c.vms})
    paths = {v: Path(deploy) / "capacity" / f"{v}.json" for v in vms}
    models = load_models_yaml(Path(deploy) / "models.yaml").stage_types
    return topo, {v: json.loads(p.read_text()) for v, p in paths.items()}, service_table_from_curves(paths, models, tpd)


def predict_lambda(tpd: float, deploy=DEPLOY) -> float:
    """Fluid capacity bound on the offered rate (pipelines/s) under the default mix: edge threads over edge model
    seconds per pipeline, and the cloud's threads over its seconds per cloud-bound pipeline (P* x the bench curves).
    A prediction to choose tokens per demand before the knee runs; the knee runs measure lambda*."""
    from src.market.export import stage_key
    from src.market.routes import TEMPLATES, is_cloud_bound, stage_class, tier_segments
    from src.workload.schedules import DEFAULT_MIX

    topo, caps, table = _service(tpd, deploy)

    def seconds(dag, tier, vm):
        return sum(table[vm][stage_key(dag.get_stage(s), tpd)] for s in tier_segments(dag)[tier]
                   if stage_class(dag.get_stage(s)) == "model")

    dags = {t: f() for t, f in TEMPLATES.items()}
    edge = sum(caps[e.vm]["p_star"] / sum(DEFAULT_MIX[t] * seconds(d, "edge", e.vm) for t, d in dags.items())
               for e in topo.edges.values())
    f_cb = sum(DEFAULT_MIX[t] for t, d in dags.items() if is_cloud_bound(d))
    cloud = min(sum(caps[v]["p_star"] / (sum(DEFAULT_MIX[t] * seconds(d, "cloud", v) for t, d in dags.items()
                                             if is_cloud_bound(d)) / f_cb) for v in c.vms) / f_cb
                for c in topo.clouds.values())
    return min(edge, cloud)


def tpd_for(lam: float, deploy=DEPLOY) -> float:
    """Tokens per demand whose predicted knee is *lam* (bisection; the prediction falls with tokens per demand)."""
    lo, hi = 0.0, 20.0  # log2 bounds: 1 to about a million tokens per demand unit
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if predict_lambda(2 ** mid, deploy) > lam else (lo, mid)
    return round(2 ** ((lo + hi) / 2), 1)


def corrected_tpd(tpd: float, measured: float, target: float = KNEE_TARGET, deploy=DEPLOY) -> float:
    """Tokens per demand for the target knee, the prediction scaled by the measured / predicted knee at *tpd*."""
    return tpd_for(target * predict_lambda(tpd, deploy) / measured, deploy)


def bench_extrapolation(tpd: float, deploy=DEPLOY) -> tuple[int, int]:
    """(largest model-stage n_tokens at *tpd*, largest n_tokens the bench measured): beyond the second, service
    times are extrapolated from the bench's last segment, not measured."""
    from src.market.export import stage_key
    from src.market.routes import TEMPLATES, stage_class

    _, caps, _ = _service(tpd, deploy)
    need = max(stage_key(s, tpd)[1] for f in TEMPLATES.values() for s in f().stages.values()
               if stage_class(s) == "model")
    return need, min(max(r["n_tokens"] for r in c["curve"]) for c in caps.values())


# ---------------------------------------------------------------------------- per-run quantities


def outcomes(requests, deadlines_ms, completes, t_measure: float, values=None) -> dict:
    """Requests offered in the measurement window: completion = completed successfully within the deadline over
    offered (08 section 5); mean latency of the successful completions; the priced-out share (G-4); with
    ``values`` (req_id -> logged value), W_delivered, the value of those completed within the deadline."""
    reqs = [r for r in requests if r["t_offered"] >= t_measure]
    lat, ok, delivered = [], 0, 0.0
    for r in reqs:
        success, t = completes.get(r["req_id"], (False, None))
        if success:
            ms = (t - r["t_offered"]) * 1000
            lat.append(ms)
            on_time = ms <= deadlines_ms.get(r["req_id"], math.inf)
            ok += on_time
            if on_time and values is not None:
                delivered += values[r["req_id"]]
    n = len(reqs)
    return {"offered": n, "completed": ok, "completion": ok / n if n else None,
            **({"w_delivered": delivered} if values is not None else {}),
            "latency_ms_mean": statistics.fmean(lat) if lat else None,
            "priced_out_share": sum(r.get("reject_reason") == "priced_out" for r in reqs) / n if n else None}


def e1_saturated_share(records, k0: int, domain: str = "E1"):
    """Share of measured epochs whose *domain* tick line exports zero on every block (12-PLAN S-1 ruling)."""
    lines = [r for r in records if r.domain == domain and r.epoch >= k0 and r.export]  # central arms export nothing: n/a
    return sum(not any(r.export.values()) for r in lines) / len(lines) if lines else None


def n_required(sigma: float, delta: float) -> int:
    """Seeds for a paired contrast at two-sided 0.05 and power 0.8: n = (2.80 sigma_d / delta)^2 + 2 (08)."""
    return math.ceil(round((2.80 * sigma / delta) ** 2 + 2, 9))


def _run_outcomes(run_dir, t_measure: float) -> dict:
    from src.measurement.epoch_log import read_run

    reqs = [r for p in sorted(Path(run_dir).glob("gen-*.jsonl")) for r in map(json.loads, p.read_text().splitlines())
            if r.get("kind") == "request"]
    deadlines, done, values = {}, {}, {}
    for rec in read_run(run_dir):
        # the offered deadline: a batched arm (EXA, CBBA, HBA) logs the one left at its clearing as deadline_ms
        deadlines.update({a.req_id: a.deadline_ms if a.deadline_orig_ms is None else a.deadline_orig_ms
                          for a in rec.arrivals})
        values.update({a.req_id: a.value for a in rec.arrivals})
        done.update({e["req_id"]: (bool(e["success"]), float(e["t"])) for e in rec.segments
                     if e.get("event") == "complete"})
    # E-M: the brokers log the reported value and deadline; the generator logs the true ones
    values.update({r["req_id"]: r["true_value"] for r in reqs if "true_value" in r})
    deadlines.update({r["req_id"]: r["true_deadline_ms"] for r in reqs if "true_deadline_ms" in r})
    return outcomes(reqs, deadlines, done, t_measure, values)


def broker_kill(run_dir):
    """(origins, t) of the run's broker kill from its injector record: the origins whose broker died and the kill
    time; None if the run killed no broker."""
    p = Path(run_dir) / "faults.json"
    ev = [e for e in (json.loads(p.read_text()).get("events") or []) if "broker_kill" in e] if p.exists() else []
    return (set(ev[0]["origins"]), ev[0]["t"]) if ev else None


def exempt_kill_replay(results, kill, *, epoch_t0, epoch_s, stale_epochs) -> int:
    """Drop V-1 and V-6 failures in the epochs from a broker kill to the stale-peer bound (+1 for the tick): peers may
    still admit on the dead broker's last export, which no tick line records. Returns the failures dropped."""
    if not kill:
        return 0
    k = math.floor((kill[1] - epoch_t0) / epoch_s)
    n = 0
    for r in results:
        if k <= r.epoch <= k + stale_epochs + 1:
            keep = [f for f in r.failures if f.split()[0] not in ("V-1", "V-6")]
            n += len(r.failures) - len(keep)
            r.failures[:] = keep
    return n


def expected_epochs(man, t_measure, kill, origins) -> float:
    """measurement_s / Delta; a kill of every origin's broker (a centralised arm's one broker) ends the epochs."""
    if kill and set(origins) <= kill[0]:
        return max(0.0, kill[1] - t_measure) / man["epoch_s"]
    return man["measurement_s"] / man["epoch_s"]


def post_errors(run_dir, window, kill=None) -> tuple[int, int]:
    """(counted, exempt) generator POST errors: exempt is an origin on a cut pair inside the fault window, or an
    origin whose broker was killed, from the kill on."""
    from scripts.replay.gates import in_window

    n = ex = 0
    for p in sorted(Path(run_dir).glob("gen-*.json")):
        origin = json.loads(p.read_text())["origin"]
        rows = p.with_suffix(".jsonl")
        for r in map(json.loads, rows.read_text().splitlines() if rows.exists() else []):
            if r.get("kind") == "request" and "error" in r:
                if in_window(window, origin, t=r["t_offered"]) or kill and origin in kill[0] \
                        and r["t_offered"] >= kill[1]:
                    ex += 1
                else:
                    n += 1
    return n, ex


def fault_failures(flags, run_dir) -> list[str]:
    """A run that injected a fault must have its injector record (a partition's window comes from it; a kill cuts no
    pair, so has none; an injector error fails the run itself)."""
    return ["fault injected but no faults.json"] if flags.get("failure_injection") \
        and not (Path(run_dir) / "faults.json").exists() else []


#: A gate never passes on empty data: a run at rho >= 0.5 admits something, the measured epochs are at least half
#: of measurement_s / Delta, every gate counted something, and the arm's own counters are on half its edge lines.
VACUITY_SHARE, VACUITY_RHO = 0.5, 0.5
ARM_COUNTER = {"HBA": "cbra_steps", "CBBA": "messages"}  # on the edge tick lines' ``control`` (G-traffic reads CBBA's)


def measured_epochs(recs, k0: int) -> int:
    return len({r.epoch for r in recs if r.epoch >= k0})


def hba_consensus_epoch(recs, edges):
    """The first epoch whose edge lines took 0 CBRA rounds: the pools agreed (they move only by CBRA steps, so they
    stay agreed); None if the run never got there."""
    return min((r.epoch for r in recs if r.domain in edges and r.control.get("cbra_steps") == 0), default=None)


def arm_overruns(recs, edges, *, k0: int) -> dict:
    """CBBA or HBA rounds that missed their epoch bound on the measured edge tick lines (PI ruling, E-S HBA K2M7):
    reported as the arm's scaling limit, with the pods those overruns rejected."""
    lines = [r for r in recs if r.domain in edges and r.epoch >= k0]
    over = [r for r in lines if r.control.get("overrun") is True]
    return {"overrun_lines": len(over), "overrun_share": len(over) / len(lines) if lines else 0.0,
            "overrun_rejected": sum(r.control.get("rejected", 0) for r in over)}


def non_vacuity(row, rep, recs, *, arm, rho, expected_epochs, edges, r5=None) -> list[str]:
    fail = []
    if rho >= VACUITY_RHO and not row["admitted"]:
        fail.append(f"vacuous: admitted 0 of {row['offered']} offered at rho {rho:g}")
    if row["epochs"] < VACUITY_SHARE * expected_epochs:
        fail.append(f"vacuous: {row['epochs']} measured epochs, under {VACUITY_SHARE:.0%} of the "
                    f"{expected_epochs:g} expected")
    for g, key in (("G-a", "epochs"), ("G-d", "epochs"), ("G-c", "checks"), ("traffic", "checks")):
        if isinstance(rep.get(g), dict) and not rep[g].get(key):
            fail.append(f"vacuous: {g} checked 0 {key}")
    if isinstance(rep.get("G-b"), dict) and not sum(rep["G-b"].get("rows", {}).values()):
        fail.append("vacuous: G-b checked 0 stage rows")
    if (key := ARM_COUNTER.get(arm)) is not None:
        # HBA: from consensus when the data show it (the warm-up may end before it), else from the warm-up end
        k = hba_consensus_epoch(recs, edges) if arm == "HBA" else None
        lines = [r for r in recs if r.domain in edges and r.epoch >= (row["k0"] if k is None else k)]
        have = sum(key in r.control or r.control.get("overrun") is True for r in lines)  # cleared, or overran
        if not lines or have < VACUITY_SHARE * len(lines):
            fail.append(f"vacuous: {arm} counter {key} on {have} of {len(lines)} measured edge tick lines")
    if arm == "EXA" and not (r5 or {}).get("exa_epochs"):
        fail.append("vacuous: EXA R-5 counted 0 EXA epochs")
    return fail


WELFARE = ("w_f", "w_f_offered", "w_dep", "exposure", "rule", "staleness", "stale_counts", "stale_prices")


def run_welfare(results, k0: int, offered_by_epoch=None) -> dict:
    """The replay's welfare terms summed over the measured epochs; None where an epoch has none (not applicable).
    ``offered_by_epoch`` (the replay's ``w_f_offered_by_epoch``, every offered epoch) supplies W*(F) offered."""
    out = {}
    for k in WELFARE:
        xs = [getattr(r, k) for r in results if r.epoch >= k0]
        out[k] = sum(xs) if xs and None not in xs else None
    if offered_by_epoch is not None:
        out["w_f_offered"] = sum(w for k, w in offered_by_epoch.items() if int(k) >= k0)
    return out


def gate_run(run_dir) -> dict:
    """Every gate of one run and the quantities the stages decide on; written to ``<run_dir>/gates.json``.
    Needs numpy and scipy (the replay): run it in the platform image (``gate_cmd``)."""
    from scripts.local_smoke_v2 import REPLAY_LIMIT_S, gates_ok, replay_applies, summarize
    from scripts.replay import gates, replay
    from src.measurement.epoch_log import read_manifest, read_run

    run_dir = Path(run_dir)
    man = read_manifest(run_dir)
    topo, n_gens, metric_vms = run_expectations(run_dir)
    emulated = man.get("venue") == "emulated"
    recs = read_run(run_dir)
    fpath = run_dir / "flags.json"
    window = gates.fault_window(run_dir, topo, man["epoch_t0"], man["epoch_s"])
    arm = man.get("arm") or CENTRAL.get(man.get("placement_mode"), man.get("config"))
    fail = [] if man.get("status") == "completed" else [f"run status {man.get('status')!r}"]
    gens = [json.loads(p.read_text()) for p in sorted(run_dir.glob("gen-*.json"))]
    if len(gens) != n_gens:
        fail.append(f"{len(gens)} generator records (want one per edge, {n_gens})")
    t_measure = max((g["t0"] + g["warmup"] for g in gens), default=0.0)
    mpath = run_dir / "inference-metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() else {}
    missing = sorted(metric_vms - set(metrics))
    if missing:
        fail.append(f"no inference metrics from {missing}")
    t = time.time()
    results, totals = (replay.replay_run(run_dir, time_limit_s=REPLAY_LIMIT_S, topology=topo) if replay_applies(arm)
                       else ([], {}))
    replay_s = time.time() - t
    kill = broker_kill(run_dir)
    flags = json.loads(fpath.read_text()) if fpath.exists() else {}
    replay_exempt = exempt_kill_replay(results, kill, epoch_t0=man["epoch_t0"], epoch_s=man["epoch_s"],
                                       stale_epochs=int(flags.get("STALE_PEER_EPOCHS") or DEFAULT_STALE_PEER_EPOCHS))
    row = summarize(run_dir, metrics, t_measure=t_measure, epoch_t0=man["epoch_t0"], epoch_s=man["epoch_s"],
                    replayed=results)
    row["arm"] = arm
    if arm in CENTRAL.values():
        row["V-2"] = "n/a"
    if not replay_applies(arm):  # not replayed: its measured epochs are its tick lines' (as the local smoke)
        row.update({"V-1": "n/a", "V-2": "n/a", "V-6": "n/a", "epochs": measured_epochs(recs, row["k0"])})
    if not gates_ok(row, flags):
        fail.append("replay or inference gate: " + ", ".join(f"{g} {row[g]}" for g in ("V-1", "V-2", "V-6")
                                                             if row[g] not in (0, "n/a")) + f" {row['inference_gate']}")
    fail += fault_failures(flags, run_dir)
    row["replay_exempt"] = replay_exempt
    row["post_errors"], row["post_errors_exempt"] = post_errors(run_dir, window, kill)
    if window is not None:
        row["fault_window"] = {"pairs": sorted(sorted(p) for p in window["pairs"]), "epochs": list(window["epochs"])}
    if row["offered"] == 0 or row["post_errors"]:
        fail.append(f"offered {row['offered']}, post errors {row['post_errors']}")
    rep = gates.report(run_dir, k0=row["k0"], window=window, topology=topo)
    fail += [f for v in rep.values() if isinstance(v, dict) for f in v.get("failures", [])]
    stalls = [w for v in rep.values() if isinstance(v, dict) for w in v.get("warnings", [])]
    k0 = row["k0"]
    run_out = _run_outcomes(run_dir, t_measure)
    welfare = {**run_welfare(results, k0, totals.get("w_f_offered_by_epoch")), "w_delivered": run_out.pop("w_delivered")}
    out = {"run_id": man.get("run_id", run_dir.name), "arm": arm, "seed": man.get("seed"), "status": man.get("status"),
           "minutes": (man["t_end"] - man["t_start"]) / 60 if "t_end" in man else None,
           "tokens_per_demand": man.get("tokens_per_demand"), "epoch_s": man["epoch_s"], "replay_s": replay_s,
           "summary": row, "report": {k: v for k, v in rep.items() if k != "traffic" or isinstance(v, str)},
           "welfare": welfare, "w_f_brackets": totals.get("w_f_brackets"),
           "w_f_offered_brackets": totals.get("w_f_offered_brackets"), **run_out}
    out["e1_saturated_share"] = None if emulated else e1_saturated_share(recs, k0)  # a testbed pilot check
    if arm == "EXA":
        r5 = gates.r5(run_dir)
        out["r5"] = {k: r5[k] for k in ("exa_epochs", "over_bid_epochs", "share", "valid")}
        fail += r5["failures"]
        ec = gates.exa_clearings(run_dir, k0=k0, t_measure=t_measure)
        out["exa_clearings"] = {k: v for k, v in ec.items() if k not in ("failures", "warnings")}
        fail += ec["failures"]
        out.setdefault("pre_warnings", []).extend(ec["warnings"])
    if arm == "HBA":
        out["hba_consensus_epoch"] = k_c = hba_consensus_epoch(recs, set(topo.edges))
        if k_c is None or k_c > k0:
            out.setdefault("pre_warnings", []).append(
                f"HBA pools reached consensus {'never' if k_c is None else f'at epoch {k_c}'}, after the warm-up "
                f"(k0 {k0})")
    if arm in ARM_COUNTER:
        row.update(arm_overruns(recs, set(topo.edges), k0=k0))
    fail += non_vacuity(row, rep, recs, arm=arm, rho=max((g["rho"] for g in gens), default=0.0),
                        expected_epochs=expected_epochs(man, t_measure, kill, {g["origin"] for g in gens}), edges=set(topo.edges), r5=out.get("r5"))
    if arm not in CENTRAL.values():
        from scripts.v15_compose_smoke import manipulation
        out["prices"] = manipulation(run_dir)
    cpath = run_dir / "core0.json"
    out["core0"] = json.loads(cpath.read_text()) if cpath.exists() else {}
    if emulated:  # the run's containers are off core 0: its emulation cores must not be starved (E-S)
        from scripts.scaleout.stage import cpu_failures
        epath = run_dir / "cpu.json"
        out["cpu"] = json.loads(epath.read_text()) if epath.exists() else None
        fail += cpu_failures(out["cpu"])
        out["warnings"] = out.pop("pre_warnings", []) + stalls
    else:
        out["warnings"] = out.pop("pre_warnings", []) + stalls + (core0_warnings(out["core0"]) if out["core0"] else ["no core0.json"])
    out.update(failures=fail, ok=not fail)
    (run_dir / "gates.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def gate_cmd(run_dir) -> list[str]:
    """``gate`` in the platform image (numpy, scipy), code mounted, no network, on the control core."""
    return ["docker", "run", "--rm", "--network", "none", "--cpuset-cpus", "0", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{ROOT}:/w:ro", "-v", f"{Path(run_dir).resolve()}:/run", "-w", "/w", "--entrypoint", "python3",
            GATE_IMAGE, "-m", "scripts.testbed_sequence", "gate", "/run"]


def gate_in_container(run_dir) -> dict:
    proc = subprocess.run(gate_cmd(run_dir), capture_output=True, text=True, timeout=3600)
    path = Path(run_dir) / "gates.json"
    if not path.exists():
        return {"ok": False, "failures": [f"gate crashed (rc {proc.returncode}): {proc.stderr.strip()[-400:]}"]}
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------- the stage loop (host side)


def _stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def run_stage(stage: str, rows, *, lam_star, kappa, epoch_s: float, tokens_per_demand: float, opslog=OPSLOG,
              gate=None, progress=print, resume: bool = False, dry_run: bool = False) -> None:
    gate = gate or gate_in_container
    session = f"NPS-{stage}-{int(time.time())}"
    results = m.RESULTS_BASE / m.MATRIX_SUBDIR

    def log(text: str) -> None:
        line = f"- {_stamp()} NPS {stage}: {text}"
        if dry_run:
            progress(f"[dry-run] opslog: {line}")
            return
        p = Path(os.path.expanduser(str(opslog)))
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as f:
            f.write(line + "\n")

    def done(r) -> bool:
        d = results / r["run_id"]
        try:
            g = json.loads((d / "gates.json").read_text())
            return (json.loads((d / "manifest.json").read_text()).get("status") == "completed"
                    and not blocking_failures(stage, g.get("failures", [])))
        except (OSError, ValueError):
            return False

    todo = [r for r in rows if not (resume and done(r))]
    for vm in m.VMS:  # a lock that is not ours, a listener in the band or a campaign container: refuse
        m.assert_cluster_idle(vm, session, dry_run=dry_run)
    left = sum(r["minutes"] for r in todo)
    # The lock's expected_end covers the whole stage: 1.5 x the plan until a run is measured, then refreshed after
    # every run at the measured pace (+10%), so a days-long stage keeps an honest end on all four VMs.
    t_lock, pace, spent, planned = time.time(), 1.5, 0.0, 0.0

    def lock_until() -> float:
        return time.time() + 60 * (pace * left + 15)

    end = lock_until()
    for vm in m.VMS:
        m.write_lock(vm, session, end, dry_run=dry_run, start=t_lock)
    ks = sorted({r["kappa"] for r in rows if r.get("kappa") is not None})
    kappas = ", ".join(f"{k:g}" for k in ks) + " (per row)" if ks else kappa
    log(f"{stage} start: {len(todo)} runs ({len(rows) - len(todo)} done before), session {session}, lam_star "
        f"{lam_star}, kappa {kappas}, Delta {epoch_s} s, tokens/demand {tokens_per_demand}, commit {m._git_commit()[:12]}")
    try:
        for i, r in enumerate(todo, 1):
            progress(f"{_stamp()} [{stage}] {i}/{len(todo)} start {r['run_id']} ({left:.0f} min left)")
            t = time.time()
            res = m.run_row(r, lam_star=lam_star, kappa=kappa, epoch_s=epoch_s, tokens_per_demand=tokens_per_demand,
                            session=session, hold_lock=True, dry_run=dry_run) or {}
            left -= r["minutes"]
            if dry_run:
                progress(f"[dry-run] gate: {' '.join(gate_cmd(results / r['run_id']))}")
                continue
            g = gate(results / r["run_id"])
            fails = g.get("failures", [])
            stop = blocking_failures(stage, fails)
            verdict = "PASS" if not fails else "FAIL" if stop else "REPORTED"
            took = (time.time() - t) / 60
            spent, planned = spent + took, planned + r["minutes"]
            pace = 1.1 * spent / planned
            end = lock_until()
            line = (f"{i}/{len(todo)} {r['run_id']} {res.get('status')} in {took:.1f} min, gates "
                    f"{verdict}" + (f": {'; '.join((stop or fails)[:3])}" if fails else "")
                    + f"; {spent / planned * left / 60:.1f} h left, lock to "
                    + time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(end)))
            progress(f"{_stamp()} [{stage}] {line}")
            log(line)
            gd = [f for f in fails if f.startswith("G-d ")]
            if gd:
                loud = f"!!! G-d IDLE WHILE CALLS QUEUED, an INSTRUMENT defect, not load: {len(gd)} epochs, e.g. {gd[0]}"
                progress(loud)
                log(loud)
            for w in g.get("warnings", []):
                progress(f"instrument warning: {w}")
                log(f"{r['run_id']} instrument warning: {w}")
            if res.get("status") != "completed" or stop:
                raise StageStopped(line)
            if i < len(todo):
                for vm in m.VMS:
                    m.write_lock(vm, session, end, dry_run=dry_run, start=t_lock)
        log(f"{stage} done: {len(todo)} runs, every gate passed")
    except BaseException as e:
        log(f"{stage} STOPPED: {e!r}")
        if not isinstance(e, StageStopped):  # run_single leaves the containers up when it raises mid-run
            try:
                m.stop_cluster(dry_run=dry_run)
            except Exception as down:  # noqa: BLE001 - the lock is still released below
                log(f"{stage} teardown after the stop failed: {down!r}; run multi_vm_runner --stop by hand")
        raise
    finally:
        for vm in m.VMS:
            m.remove_lock(vm, session, dry_run=dry_run)


# ---------------------------------------------------------------------------- analysis per stage


def _gated(rows, results) -> list[dict]:
    out = []
    for r in rows:
        p = Path(results) / r["run_id"] / "gates.json"
        if p.exists():
            out.append({**json.loads(p.read_text()), "row": r})
    return out


def _cell(g) -> str:
    return f"{g['row']['workload']}@{g['row']['rho']:g}"


def analyze_knee(rows, results, out=print) -> dict:
    gs = _gated(rows, results)
    out(f"knee runs with gates.json: {len(gs)} of {len(rows)}")
    fits = {}
    for arm in sorted({g["arm"] for g in gs}):
        pts = sorted((g["row"]["rho"] * KNEE_LAM_REF, g["completion"], g["priced_out_share"], g["offered"])
                     for g in gs if g["arm"] == arm and g["completion"] is not None)
        for rate, c, po, n in pts:
            out(f"  {arm} rate {rate:5.2f}/s offered {n:5d} completion {c:.3f} priced_out {po:.3f}")
        if len(pts) >= 4:
            fits[arm] = knee_fit([p[0] for p in pts], [p[1] for p in pts])
            out(f"  {arm} knee {fits[arm]:.2f} pipelines/s")
    lam = fits.get("B1")
    if lam is None:
        out("no B1 knee (B1 is the reference arm): no decision")
        return {"fits": fits}
    tpd = next((g["tokens_per_demand"] for g in gs), None)
    dec = {"fits": fits, "lam_star": lam, "delta_s": delta_for(lam), "in_band": in_band(lam), "tokens_per_demand": tpd}
    out(f"lambda* = {lam:.2f} pipelines/s (B1); Delta = 12 / lambda* -> {dec['delta_s']} s; "
        f"{600 / dec['delta_s']:.0f} epochs per 600 s, {lam * dec['delta_s']:.1f} arrivals per epoch")
    run_delta = next((g.get("epoch_s") for g in gs), None)
    dec["fixed_point"] = run_delta is not None and abs(dec["delta_s"] - run_delta) < 1e-9
    dec["rerun_delta"] = None if dec["fixed_point"] else dec["delta_s"]
    if dec["fixed_point"]:
        out(f"fixed point: the knee ran at Delta {run_delta} s and gives Delta {dec['delta_s']} s")
    elif run_delta == mx_delta():
        out(f"fixed-point check: the knee ran at Delta {run_delta} s but gives {dec['delta_s']} s; rerun the knee once "
            f"at Delta {dec['delta_s']} s (stage knee@{dec['delta_s']:g}) before anything else (ruling R2)")
    else:
        out(f"NOT a fixed point after the rerun: ran at Delta {run_delta} s, gives {dec['delta_s']} s; orchestrator ruling")
    gd = [g["run_id"] for g in gs if any(f.startswith("G-d ") for f in g["failures"])]
    if gd:
        out(f"!!! G-d (idle while calls queued, an instrument defect, not load) failed in {len(gd)} runs: {gd}")
    if dec["in_band"]:
        out(f"in the band {KNEE_BAND}: keep tokens per demand {tpd}")
    else:
        dec["suggested_tpd"] = corrected_tpd(tpd, lam)
        out(f"OUTSIDE the band {KNEE_BAND}: stop and re-plan (15 section 3.1); the predictor scaled by the "
            f"measured knee suggests tokens per demand {dec['suggested_tpd']} for lambda* {KNEE_TARGET}")
    dep = [g for g in gs if g["arm"] == "DEP" and g["priced_out_share"] is not None]
    if dep:
        near = min(dep, key=lambda g: abs(g["row"]["rho"] * KNEE_LAM_REF - 0.8 * lam))
        dec["priced_out_at_0.8"] = near["priced_out_share"]
        out(f"G-4 (kappa): DEP priced_out at rate {near['row']['rho'] * KNEE_LAM_REF:g} (nearest 0.8 lambda*) = "
            f"{near['priced_out_share']:.3f} (target < 0.02)")
    return dec


def next_kappa_grid(curve, target: float = KAPPA_TARGET) -> tuple:
    """A grid bracketing the kappa where priced_out(kappa) reaches *target*, from a curve that never reached it:
    the last two points with priced_out above zero extrapolated as a power law (straight in log-log), the grid
    0.75, 1, 1.5 and 2 times that estimate; a curve not falling at its end gives 1.5 to 4 times its largest kappa.
    ponytail: two-point log-log extrapolation, fit the whole curve if it proves too noisy."""
    pts = sorted((k, p) for k, p in curve if p and p > 0)
    if len(pts) >= 2 and pts[-1][1] < pts[-2][1]:
        (k1, p1), (k2, p2) = pts[-2:]
        slope = math.log(p2 / p1) / math.log(k2 / k1)
        k_hat, factors = k2 * (target / p2) ** (1 / slope), (0.75, 1.0, 1.5, 2.0)
    else:
        k_hat, factors = max(k for k, _ in curve), (1.5, 2.0, 3.0, 4.0)
    return tuple(dict.fromkeys(float(f"{k_hat * f:.2g}") for f in factors))


def analyze_kappa(rows, results, out=print, kappa_path=DEPLOY / "kappa.yaml") -> dict:
    """kappa calibration (G-4): priced_out, completion and admitted per run at rho 0.8, then the mean priced_out per
    kappa over its gate-passing development-seed runs. ``kappa``: the smallest grid value with mean priced_out <
    KAPPA_TARGET (2%), the operating point. ``kappa_bind``: the largest grid value with mean priced_out >=
    KAPPA_BIND_TARGET (0.10), the E-P binding cells. Both go to ``deploy/kappa.yaml`` (commit it); if no kappa meets
    the first, no file and the next grid from the observed curve; if none reaches the second, no ``kappa_bind``."""
    gs = sorted(_gated(rows, results), key=lambda g: (g["row"]["kappa"], g["seed"]))
    out(f"kappa runs with gates.json: {len(gs)} of {len(rows)} ({KAPPA_ARM}, W0 rho {KAPPA_RHO:g}, target mean "
        f"priced_out < {KAPPA_TARGET:g}; binding >= {KAPPA_BIND_TARGET:g})")
    for g in gs:
        out(f"  kappa {g['row']['kappa']:g} seed {g['seed']}: priced_out {g['priced_out_share']:.3f} completion "
            f"{g['completion']:.3f} admitted {g['summary'].get('admitted')} of {g['offered']} offered, gates "
            f"{'PASS' if g['ok'] else 'FAIL ' + '; '.join(g['failures'][:3])}")
    per = {}
    for g in gs:
        if g["ok"] and g["priced_out_share"] is not None:
            per.setdefault(g["row"]["kappa"], []).append(g["priced_out_share"])
    curve = sorted((k, statistics.fmean(v)) for k, v in per.items())
    for k, po in curve:
        out(f"  kappa {k:g}: mean priced_out {po:.4f} over {len(per[k])} seeds")
    meet = [k for k, po in curve if po < KAPPA_TARGET]
    bind = [k for k, po in curve if po >= KAPPA_BIND_TARGET]
    kappa_bind = max(bind) if bind else None
    if kappa_bind is None:
        out(f"no binding kappa: no grid value reaches mean priced_out >= {KAPPA_BIND_TARGET:g} (extend the grid "
            f"below {min(per):g})" if per else "no binding kappa: no passing run")
    if not meet:
        grid = next_kappa_grid(curve) if curve else None
        out(f"NO kappa in the grid meets priced_out < {KAPPA_TARGET:g}: no kappa file written; next grid "
            f"{' '.join(f'{k:g}' for k in grid) if grid else 'none (no passing run)'} (--kappa-grid, rebuild kappa.csv)")
        return {"kappa": None, "kappa_bind": kappa_bind, "next_grid": grid}
    import yaml

    best = meet[0]
    pos = dict(curve)
    doc = {"kappa": best, "target_priced_out": KAPPA_TARGET, "priced_out": pos[best],
           "kappa_bind": kappa_bind, "bind_target_priced_out": KAPPA_BIND_TARGET,
           "bind_priced_out": None if kappa_bind is None else pos[kappa_bind],
           "run_ids": [g["run_id"] for g in gs]}
    Path(kappa_path).write_text(
        f"# kappa calibration (scripts.testbed_sequence analyze --stage kappa), {KAPPA_ARM} at W0 rho {KAPPA_RHO:g} on the\n"
        "# development seeds: kappa, the smallest grid value with mean priced_out under the target (every row's\n"
        "# operating point); kappa_bind, the largest with mean priced_out at least the binding target (the E-P rows).\n"
        "# Read by experiment_matrix_v2 --kappa-file.\n"
        + yaml.safe_dump(doc, sort_keys=False))
    out(f"kappa {best:g}: mean priced_out {pos[best]:.3f} < {KAPPA_TARGET:g}; kappa_bind "
        f"{'none' if kappa_bind is None else f'{kappa_bind:g}'} -> {kappa_path} (commit it)")
    return doc


def mx_delta() -> float:
    from scripts.experiment_matrix_v2 import TESTBED_DELTA
    return TESTBED_DELTA


def _sd(xs):
    xs = [x for x in xs if x is not None]
    return statistics.stdev(xs) if len(xs) > 1 else None


def analyze_pilot(rows, results, out=print) -> dict:
    from scripts.replay.gate_dispatch import cross_arm
    from scripts.replay.gates import r5_cell

    gs = _gated(rows, results)
    out(f"pilot runs with gates.json: {len(gs)} of {len(rows)}")
    for g in gs:
        fails = g["failures"]
        out(f"  {g['run_id']}: {g['minutes'] or 0:.1f} min, gates {'PASS' if g['ok'] else 'FAIL ' + '; '.join(fails[:3])}, "
            f"completion {g['completion']}, latency {g['latency_ms_mean']} ms, W_dep {g['welfare']['w_dep']}, "
            f"E1 saturated {g['e1_saturated_share']}")
    dec = {"cells": {}}
    mins = [g["minutes"] for g in gs if g["minutes"]]
    if mins:
        mean = statistics.fmean(mins)
        dec["wall_clock_min"] = mean
        dec["retime_wall_clock"] = abs(mean - RUN_MIN) > 0.10 * RUN_MIN
        out(f"wall clock per run {mean:.2f} min (plan {RUN_MIN}; re-time if off by > 10%: "
            f"{'YES' if dec['retime_wall_clock'] else 'no'})")
    for cell in sorted({_cell(g) for g in gs}):
        cg = [g for g in gs if _cell(g) == cell]
        by = {(g["arm"], g["seed"]): g for g in cg}
        c = dec["cells"][cell] = {}
        exa = [g["r5"] for g in cg if g.get("r5")]
        if exa:
            c["r5"] = r5_cell(exa)
            out(f"{cell}: R-5 over-bid share on EXA {c['r5']['share']:.3f} over {c['r5']['exa_epochs']} epochs "
                f"({'valid' if c['r5']['valid'] else 'BELOW 10%: raise the load'})")
        sat = [g["e1_saturated_share"] for g in cg if g["e1_saturated_share"] is not None]
        if sat:
            c["e1_saturated_max"] = max(sat)
            out(f"{cell}: E1 exports nothing in up to {max(sat):.3f} of measured epochs "
                f"({'SATURATED in every epoch: cap E2 to E1' if max(sat) >= 1.0 else 'not saturated in every epoch'})")
        lat_b1 = statistics.fmean([g["latency_ms_mean"] for g in cg if g["arm"] == "B1" and g["latency_ms_mean"]] or [0])
        w_f = statistics.fmean([g["welfare"]["w_f"] for g in cg if g["arm"] == "DEP" and g["welfare"]["w_f"]] or [0])
        for a, b in (("DEP", "B1"), ("DEP", "EXA")):
            seeds = sorted({s for (x, s) in by if x == a} & {s for (x, s) in by if x == b})
            for metric, delta in (("latency_ms_mean", 0.03 * lat_b1), ("w_dep", 0.01 * w_f)):
                get = (lambda g: g[metric]) if metric != "w_dep" else (lambda g: g["welfare"]["w_dep"])
                d = [get(by[(a, s)]) - get(by[(b, s)]) for s in seeds
                     if get(by[(a, s)]) is not None and get(by[(b, s)]) is not None]
                sd = _sd(d)
                key = f"{a}-{b} {metric}"
                c[key] = {"n": len(d), "sigma_d": sd, "delta": delta,
                          "n_required": n_required(sd, delta) if sd is not None and delta else None}
                flag = ""
                if metric == "latency_ms_mean" and sd is not None and sd > 1.25 * SIGMA_D_PRIOR_MS:
                    flag = " (> 1.25 x 71.4 ms: re-time the budget)"
                out(f"{cell}: sigma_d {key} = {sd} over {len(d)} seeds; delta {delta:.4g} -> n {c[key]['n_required']}{flag}")
        for arm in ("DEP", "EXA"):
            for term in ("w_f", "w_dep", "exposure", "rule", "staleness"):
                sd = _sd([g["welfare"][term] for g in cg if g["arm"] == arm])
                c[f"{arm} {term} sd"] = sd
                out(f"{cell}: {arm} {term} between-seed sd {sd}"
                    + (f"; n at delta 1% W*(F) = {n_required(sd, 0.01 * w_f)}" if sd is not None and w_f else ""))
        prices = [g["prices"] for g in cg if g["arm"] == "DEP" and g.get("prices")]
        if prices:
            out(f"{cell}: DEP prices move with load in {sum(p['prices_move'] for p in prices)} of {len(prices)} runs")
    reset = []
    for cell, c in dec["cells"].items():
        if c.get("r5") and not c["r5"]["valid"]:
            reset.append(f"R-5 {c['r5']['share']:.3f} < 0.10 in {cell}")
    po = [g["priced_out_share"] for g in gs if g["arm"] == "DEP" and _cell(g) == "W0@1.3"
          and g["priced_out_share"] is not None]
    if po:
        dec["dep_priced_out_w0_1.3"] = statistics.fmean(po)
        out(f"DEP priced_out share at W0 rho 1.3: {dec['dep_priced_out_w0_1.3']:.3f} (kappa re-set above 0.50)")
        if dec["dep_priced_out_w0_1.3"] > 0.5:
            reset.append(f"DEP priced_out {dec['dep_priced_out_w0_1.3']:.3f} > 0.50 at W0 rho 1.3")
    dec["kappa_reset"] = bool(reset)
    if reset:
        out("KAPPA RE-SET on development seeds, then repeat the pilot (ruling R3): " + "; ".join(reset))
    lags = [{"arm": g["arm"], "load": g["row"]["rho"], "seed": g["seed"],
             "mean_lag_s": g["summary"]["G-e"]["mean_lag_ms"] / 1000} for g in gs
            if isinstance(g["summary"].get("G-e"), dict)]
    dec["G-e"] = cross_arm(lags)
    out(f"G-e cross-arm dispatch lag: {dec['G-e']['checks']} checks, failures {dec['G-e']['failures'] or 'none'}")
    dec["gate_failures"] = {g["run_id"]: g["failures"] for g in gs if not g["ok"]}
    out(f"runs failing a gate: {len(dec['gate_failures'])}")
    return dec


#: The welfare term each tuned arm is selected on (``gate_run``'s ``welfare``).
TUNE_ON = {"DEPR": "w_delivered", "CBBA": "w_delivered"}


def analyze_tuning(rows, results, out=print, tuned_path=DEPLOY / "tuned.yaml") -> dict:
    """Tuning: the posted cap and onset (on the posted rule DEPR) and CBBA's parallelism, each on mean realised
    welfare (``w_delivered``: awards that miss their deadline inflate W_dep), over the tuning seeds, written to
    ``deploy/tuned.yaml`` with the Delta the rows ran at (commit it), which the pilot and campaign rows read (R4)."""
    analyze_simple(rows, results, out=out)
    means = {}
    for g in _gated(rows, results):
        r = g["row"]
        w = g["welfare"].get(TUNE_ON[r["arm"]])
        if w is not None and not blocking_failures("tuning", g["failures"]):
            means.setdefault((r["arm"], r["cap"], r["onset"], r["parallelism"]), []).append(w)
    mean = {k: statistics.fmean(v) for k, v in means.items()}
    dep = [k for k in mean if k[0] == "DEPR"]
    cbba = [k for k in mean if k[0] == "CBBA"]
    if not dep or not cbba:
        out("tuning incomplete (no passing DEPR or CBBA cell): no tuned file written")
        return {}
    best_dep, best_cbba = max(dep, key=mean.get), max(cbba, key=mean.get)
    tuned = {"posted_cap": best_dep[1], "posted_onset": best_dep[2], "cbba_parallelism": best_cbba[3],
             "epoch_s": rows[0]["delta"]}
    Path(tuned_path).write_text(
        "# Tuned on tuning seeds only (scripts.testbed_sequence analyze --stage tuning): DEPR's cap and onset and\n"
        "# CBBA's parallelism, each on best mean realised welfare (w_delivered); epoch_s, the Delta the rows ran at.\n"
        "# Read by experiment_matrix_v2 --tuned and multi_vm_runner --tuned for the pilot and campaign rows.\n"
        + "".join(f"{k}: {v}\n" for k, v in tuned.items()))
    out(f"tuned: {tuned} -> {tuned_path} (commit it)")
    return tuned


def _factor(r) -> str:
    return " ".join([r["deadline"]] + [f"f{r['dynamic_f']:g}"] * (r["workload"] == "W5")
                    + [r["mix"]] * (r["mix"] != "uniform") + [r["fault"]] * (r["fault"] != "none")
                    + [f"lie-{r['misreport']}"] * (r["misreport"] != "none")
                    + [f"K{r['clouds']}M{r['edges_per_cloud']} D{r['delta']:g}"] * (r["experiment"] == "E-S"))


def analyze_campaign(rows, results, out=print) -> dict:
    """Campaign progress per (experiment, arm, workload, factor) cell: completed and passing runs of planned, and
    the hours left at the measured minutes per run (the plan's before any). The scientific analysis comes later."""
    gs = {g["row"]["run_id"]: g for g in _gated(rows, results)}
    mins = [g["minutes"] for g in gs.values() if g.get("minutes")]
    per = statistics.fmean(mins) if mins else None
    cells = {}
    for r in rows:
        c = cells.setdefault((r["experiment"], r["arm"], f"{r['workload']}@{r['rho']:g}", _factor(r)),
                             {"planned": 0, "completed": 0, "passing": 0, "hours_left": 0.0})
        g = gs.get(r["run_id"]) or {}
        done = g.get("status") == "completed"
        ok = done and not blocking_failures("campaign", g.get("failures", []))
        c["planned"] += 1
        c["completed"] += done
        c["passing"] += ok
        c["hours_left"] += 0.0 if ok else (per or r["minutes"]) / 60
    for k, c in sorted(cells.items()):
        out(f"  {' '.join(k)}: {c['passing']}/{c['planned']} passing, {c['completed']} completed, "
            f"{c['hours_left']:.1f} h left")
    dec = {"cells": cells, **{x: sum(c[x] for c in cells.values()) for x in ("planned", "completed", "passing",
                                                                             "hours_left")}}
    out(f"campaign: {dec['passing']}/{dec['planned']} runs passing, {dec['completed']} completed, "
        f"{dec['hours_left']:.1f} h left at {per or rows[0]['minutes'] if rows else 0:.2f} min per run "
        f"({'measured' if per else 'planned'})")
    return dec


def analyze_simple(rows, results, out=print) -> dict:
    """Smoke and tuning: gates per run; tuning also the mean realised welfare per knob value over its seeds."""
    gs = _gated(rows, results)
    for g in gs:
        out(f"  {g['run_id']}: gates {'PASS' if g['ok'] else 'FAIL ' + '; '.join(g['failures'][:3])}, "
            f"{g['minutes'] or 0:.1f} min, completion {g['completion']}, W_dep {g['welfare']['w_dep']}")
    best = {}
    for g in gs:
        r = g["row"]
        w = g["welfare"].get(TUNE_ON.get(r["arm"], "w_dep"))
        if r["knob"] and w is not None:
            key = (r["arm"], r["knob"], r["cap"], r["onset"], r["parallelism"])
            best.setdefault(key, []).append(w)
    for arm in sorted({k[0] for k in best}):
        means = {k: statistics.fmean(v) for k, v in best.items() if k[0] == arm}
        top = max(means, key=means.get)
        out(f"{arm}: best {top[1]} cap {top[2]} onset {top[3]} parallelism {top[4]}: mean "
            f"{TUNE_ON.get(arm, 'w_dep')} {means[top]:.4g} "
            f"over {len(best[top])} tuning seeds")
    out(f"{sum(g['ok'] for g in gs)} of {len(rows)} runs passed every gate ({len(rows) - len(gs)} without gates.json)")
    return {"passed": sum(g["ok"] for g in gs)}


# ---------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one stage's rows from VM1 (hold the lock, gate every run, stop on failure)")
    r.add_argument("--stage", required=True, choices=["smoke", "knee", "kappa", "pilot", "tuning", "campaign", "scaleout", "strengthen", "rebase", "binding", "extension"])
    r.add_argument("--matrix", type=Path, required=True)
    r.add_argument("--select", default=None, help="Python expression over a row's columns")
    r.add_argument("--lam-star", default=None, help="the knee (required except scaleout: its rows carry lambda*_shape)")
    r.add_argument("--kappa", default=None, help="value scale for rows without their own (kappa.yaml, kappa stage)")
    r.add_argument("--epoch-s", type=float, default=None, help="Delta (required except scaleout: its rows' own)")
    r.add_argument("--tokens-per-demand", type=float, required=True)
    r.add_argument("--opslog", default=OPSLOG)
    r.add_argument("--local-vm", default="vm1", help="the VM this driver runs on (its commands run locally)")
    r.add_argument("--gate-local", action="store_true", help="gate in this python (needs numpy and scipy)")
    r.add_argument("--resume", action="store_true", help="skip runs that completed with every gate passed")
    r.add_argument("--tuned", type=Path, default=None, help="deploy/tuned.yaml for rows without tuned values")
    r.add_argument("--dry-run", action="store_true")
    g = sub.add_parser("gate", help="gate one run directory (in the platform image)")
    g.add_argument("run_dir", type=Path)
    a = sub.add_parser("analyze", help="print a stage's decision quantities from its runs' gates.json")
    a.add_argument("--stage", required=True, choices=["smoke", "knee", "kappa", "pilot", "tuning", "campaign", "scaleout", "strengthen", "rebase", "binding", "extension"])
    a.add_argument("--matrix", type=Path, required=True)
    a.add_argument("--results", type=Path, default=m.RESULTS_BASE / m.MATRIX_SUBDIR)
    a.add_argument("--tuned-out", type=Path, default=DEPLOY / "tuned.yaml", help="tuning: where the tuned file goes")
    a.add_argument("--kappa-out", type=Path, default=DEPLOY / "kappa.yaml", help="kappa: where the kappa file goes")
    p = sub.add_parser("predict", help="tokens per demand predicted for a knee, from the deploy files")
    p.add_argument("--lam", type=float, default=KNEE_TARGET)
    args = ap.parse_args(argv)

    if args.cmd == "gate":
        out = gate_run(args.run_dir)
        print(json.dumps({k: out[k] for k in ("run_id", "ok", "failures", "replay_s")}, indent=1))
        return 0 if out["ok"] else 1
    if args.cmd == "predict":
        tpd = tpd_for(args.lam)
        need, bench = bench_extrapolation(tpd)
        print(f"tokens per demand {tpd} -> predicted knee {predict_lambda(tpd):.2f} pipelines/s; largest call "
              f"{need} tokens, bench measured up to {bench}" + (" (EXTRAPOLATED beyond the bench)" if need > bench else ""))
        for t in (256, 512, 1024, 2048, 4096):
            print(f"  tokens per demand {t}: predicted knee {predict_lambda(t):.2f} pipelines/s")
        return 0
    rows = read_matrix(args.matrix)
    if getattr(args, "select", None):
        code = compile(args.select, "--select", "eval")
        rows = [x for x in rows if eval(code, {"__builtins__": {}}, dict(x))]  # noqa: S307 (the operator's own CLI)
    if args.cmd == "analyze":
        if args.stage == "tuning":
            analyze_tuning(rows, args.results, tuned_path=args.tuned_out)
        elif args.stage == "kappa":
            analyze_kappa(rows, args.results, kappa_path=args.kappa_out)
        else:
            {"knee": analyze_knee, "pilot": analyze_pilot, "campaign": analyze_campaign,
             "scaleout": analyze_campaign, "rebase": analyze_campaign, "binding": analyze_campaign,
             "extension": analyze_campaign}.get(args.stage, analyze_simple)(rows, args.results)
        return 0
    if args.tuned:
        from scripts.experiment_matrix_v2 import apply_tuned, load_tuned
        rows = [x if x["cap"] is not None else y for x, y in zip(rows, apply_tuned(rows, load_tuned(args.tuned)))]
    if args.stage != "scaleout" and (args.epoch_s is None or args.lam_star is None):
        raise SystemExit(f"--stage {args.stage} needs --epoch-s and --lam-star")
    check_stage_rows(args.stage, rows, args.epoch_s)
    if args.kappa is None and any(x.get("kappa") is None for x in rows):
        raise SystemExit("rows without their own kappa need --kappa (tuning and pilot rows: build with deploy/kappa.yaml)")
    bad = {} if args.stage == "scaleout" else {x["run_id"]: why for x in rows if (why := m.matrix_refusal(x))}
    if bad:
        raise SystemExit(f"cannot run {len(bad)} rows: " + "; ".join(sorted(set(bad.values()))))
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    m._LOCAL_VM_OVERRIDE = args.local_vm
    if args.dry_run:  # the runner writes manifests even on a dry run; keep them out of results/ (and --resume)
        import tempfile
        m.RESULTS_BASE = Path(tempfile.mkdtemp(prefix="nps-dry-run-"))
    try:
        if args.stage == "scaleout":  # one queue per VM, each run's whole topology on its VM
            from scripts.scaleout import stage as es
            es.run_stage(rows, tokens_per_demand=args.tokens_per_demand,
                         kappa=args.kappa, opslog=args.opslog, resume=args.resume, dry_run=args.dry_run,
                         progress=lambda s: print(s, flush=True))
            return 0
        run_stage(args.stage, rows, lam_star=args.lam_star, kappa=args.kappa, epoch_s=args.epoch_s,
                  tokens_per_demand=args.tokens_per_demand, opslog=args.opslog, resume=args.resume,
                  gate=gate_run if args.gate_local else None, dry_run=args.dry_run,
                  progress=lambda s: print(s, flush=True))
    except (StageStopped, RuntimeError) as e:
        print(f"STOPPED: {e}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
