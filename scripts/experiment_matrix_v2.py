#!/usr/bin/env python3
"""The v2 campaign as data (V15): one row per run of E-A..E-G and E-S, with every factor level, seed role and
expected minutes, and the ledger rows or hypothesis it serves.

Sources: planning/15 sections 3.1-3.5, 08b sections 2, 5 and 6, and the 12-PLAN section 12 rulings (deadline
levels on E-A only; posted cap/onset and CBBA ``parallelism`` tuned on tuning seeds only; HBA warm-up excluded;
SL2 on W0 only and outside the proved region; HBA also in the scale-out; E-S over nested shapes x Delta; right-sized 558 runs, 614 with reserve,
157.1 h; B1-continuous in E-C adds 20: 578 runs, 636 with reserve, 162.3 h; the E-M agent-misreport cells add 60:
638 runs, 702 with reserve, 178.2 h). The v1 matrix (``scripts/experiment_matrix.py``) is untouched.

    python -m scripts.experiment_matrix_v2 --variant right-sized --out matrix.csv
    python -m scripts.experiment_matrix_v2 --tuning --out tuning.csv
    python -m scripts.experiment_matrix_v2 --stage knee --out knee.csv    # also: smoke, pilot
    python -m scripts.experiment_matrix_v2 --stage kappa --epoch-s 1.5 --out kappa.csv   # --kappa-grid 0.25 0.5 1 ...
    python -m scripts.experiment_matrix_v2 --stage campaign --epoch-s 1.5 --tuned deploy/tuned.yaml \\
        --kappa-file deploy/kappa.yaml --out campaign.csv     # also writes campaign.order.yaml
    python -m scripts.experiment_matrix_v2 --stage strengthen --epoch-s 1.5 --tuned deploy/tuned.yaml \\
        --kappa-file deploy/kappa.yaml --out strengthen.csv
    python -m scripts.experiment_matrix_v2 --stage rebase --epoch-s 1.5 --tuned deploy/tuned.yaml \\
        --kappa-file deploy/kappa.yaml --out rebase.csv       # also writes rebase.order.yaml
    python -m scripts.experiment_matrix_v2 --stage binding --epoch-s 1.5 --tuned deploy/tuned.yaml \\
        --kappa-file deploy/kappa.yaml --out binding.csv      # kappa_bind; also writes binding.order.yaml
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from itertools import product
from pathlib import Path

#: Seed roles, fixed and disjoint (08b section 5): evaluation seeds are never used to tune anything.
EVALUATION_SEEDS = tuple(range(101, 111))
DEVELOPMENT_SEEDS = (1, 2, 3)      # knee, pilot, smoke (08b section 5)
TUNING_SEEDS = (11, 12)            # posted cap/onset grid and CBBA parallelism only

RUN_MIN = 14.4      # 240 s warm-up + 600 s measurement + 0.4 min overhead (08b:216)
SHORT_MIN = 7.4     # 120 s + 300 s + 0.4 min: tuning, smoke and E-S runs
RESERVE = 0.10
#: Tuning grids (12-PLAN V5 ruling 2, V12 ruling 2), shortened runs on each tuning seed.
POSTED_CAPS = (5.0, 10.0, 20.0, 40.0)  # past 20, so a chosen phi_max = 20 is not the grid's edge
POSTED_ONSETS = (0.0, 0.5)
CBBA_PARALLELISM = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)  # through 128: 64 is not the edge

#: Fixed testbed costs (15 section 3.5): knee, model selection and bench, pilot, baseline tuning, remote smoke.
#: The pilot is W0 and W4, 18 full runs (orchestrator ruling R1; 08b's 2.2 h counted one workload).
FIXED_HOURS = {"knee": 2.0, "bench": 1.5, "pilot": 18 * RUN_MIN / 60, "smoke": 1.0,
               "tuning": (len(POSTED_CAPS) * len(POSTED_ONSETS) + len(CBBA_PARALLELISM)) * len(TUNING_SEEDS)
               * SHORT_MIN / 60}

LEDGER = {  # 08b section 2 (15 section 3.2)
    "E-A": "R2-3;R1-9a;R2-12;R2-1a;R2-8;R2-2c;R1-8b;R1-8c;R1-8d;C-S6;C-W2;C-W3;C-W5;C-N3;C-X1;C-G7;C-E1;C-E3",
    "E-G": "R2-4;R2-6b;R2-11",
    "E-B": "R1-12a;R1-12b;R1-12c;R1-12d;R1-11;C-W3;C-W4;C-W9;C-E4;R2-9a",
    "E-C": "R1-13;R1-7a;R1-7c;R1-5b;R1-9b",
    "E-D": "C-X2;C-W7;C-F3;C-F5",
    "E-E": "C-W8;C-S3;C-S4;C-S5;C-E5",
    "E-F": "C-S2",
    "E-M": "",  # NPS's own deployment measurement beside P1's theory; operator misreporting stays with P2A and P2B
    "E-S": "",  # no ledger row depends on it (08b E-S); it strengthens R1-11 and R2-10
}
HYPOTHESIS = {
    "E-A": "loss decomposition: staleness above stationary in W1/W2/W4 transients; exposure positive in mixed "
           "edge-binding epochs; rule term grows with load; DEP welfare above B1 at rho 1.3",
    "E-G": "every W5 epoch passes V-1..V-6; M_K positive and larger at f 0.3; appended steps priced out more often",
    "E-B": "component ablation against E-A's DEP cell (same seeds)",
    "E-C": "DEP welfare above CBBA and HBA at rho 1.3; CBBA pays consensus decision latency",
    "E-D": "COAST clauses under saturation; prices move with load",
    "E-E": "E1-C cut rejects or re-routes E1 cloud-bound requests; recovery within staleness bound plus health window",
    "E-F": "worker-failure factorial (C-S2 disclosure)",
    "E-M": "agent misreport: per-arm gain of agents inflating value or reporting a tighter deadline, against their "
           "truthful counterfactual on the paired seed",
    "E-S": "scale-out: DEP decision latency flat in B; per-broker messages grow with fan-out; staleness and the "
           "staleness term grow with Delta (strengthens R1-11, R2-10)",
}
ARM_HYPOTHESIS = {
    "MKT0": "MKT0: welfare below DEP", "FED0": "FED0: completion and welfare below DEP",
    "LED0": "LED0: over-commitment above zero", "GOV0": "GOV0: violations above zero, welfare cost of residency",
    "PX0": "PX0: welfare below DEP in W1's high-rate segment",
    "SL2": "SL2: more control-plane messages per request than DEP (protocol fact only)",
    "DEPR-SPLIT0": "DEPR-SPLIT0: the edge's F2 counts split equally, not by offered shares: the split rule's share "
                   "of the exposure loss",
    "DEPR-SL": "DEPR-SL: DEPR with stage items in DEPR's origin-first order: only the item varies (outside the "
               "proved region)",
    "B1C": "B1-continuous: B1-v2 with within-epoch reuse of freed capacity, same route menu; the cost of epoch "
           "accounting, compared with B1-v2 on realised welfare on the shared offered sequence, never against "
           "the per-epoch W*(F) (12-PLAN BINDING ruling 2)",
}
#: E-S nested shapes (K clouds, M edges per cloud; O1, F-9): two per broker count B = K (M + 1), one deeper fan-out
#: and one with more clouds, plus the testbed's own shape (K 1, M 2) as the anchor; Delta crossed with each.
#: Up to 16 brokers: one 8-core VM does not carry 32 (post errors 15-21% and no completions at Delta 2 and 4), and
#: Delta 0.5 is below the bench's smallest epoch (a recipe of 2.149 s within P* x Delta, P* = 3).
SCALE_OUT_SHAPES = ((1, 2), (1, 3), (2, 1), (1, 7), (2, 3), (2, 7), (4, 3))
SCALE_OUT_DELTAS = (1.0, 2.0, 4.0)
TESTBED_DELTA = 2.0
#: E-M agent misreport (12-PLAN section 13 item 5): per arm, the seeded misreporting agents' gain at W0 rho 1.3
#: (tight). Every run marks the same agents (fraction 0.2), so the truthful counterfactual of an E-M row is the
#: E-A or E-C row with the same arm, load and seed.
MISREPORT_ARMS = ("DEP", "EXA", "B1", "RR", "CBBA", "HBA")
MISREPORT_MODES = ("value", "urgency")
MISREPORT_FRACTION = 0.2
HBA_NOTE = "consensus warm-up before the measurement window, excluded from measured epochs (V4c ruling 2)"

FIELDS = ("run_id", "experiment", "arm", "workload", "rho", "deadline", "dynamic_f", "mix", "fault", "refresh",
          "brokers", "clouds", "edges_per_cloud", "lam_star", "delta", "exa_interval", "wan_rtt_ms", "kappa", "misreport", "misreport_fraction", "knob", "cap", "onset", "parallelism", "seed", "seed_role", "venue", "warmup_s",
          "measurement_s", "fault_at_s", "fault_s", "minutes", "outside_proved_region", "ledger_rows", "hypothesis",
          "notes")
_INT = {"brokers", "clouds", "edges_per_cloud", "seed", "warmup_s", "measurement_s"}
_FLOAT = {"rho", "lam_star", "delta", "exa_interval", "wan_rtt_ms", "kappa", "misreport_fraction", "dynamic_f", "cap", "onset", "parallelism", "minutes", "fault_at_s",
          "fault_s"}
#: A fault fires FAULT_AT of the way into the measurement window and lasts FAULT_FOR of it (a kill: the recovery
#: observed), so the heal and the recovery both fall inside; at least FAULT_TAIL_S of the window follows.
FAULT_AT, FAULT_FOR, FAULT_TAIL_S = 1 / 3, 1 / 3, 60


def fault_times(measurement_s: float) -> tuple[float, float]:
    """(seconds into the measurement window the fault fires, its duration); refused unless both fit."""
    at, dur = measurement_s * FAULT_AT, measurement_s * FAULT_FOR
    if at + dur > measurement_s - FAULT_TAIL_S + 1e-9:
        raise ValueError(f"fault at {at:g} s for {dur:g} s does not fit measurement_s - {FAULT_TAIL_S} = "
                         f"{measurement_s - FAULT_TAIL_S:g} s")
    return at, dur


def _faulted(row: dict) -> dict:
    at, dur = fault_times(row["measurement_s"]) if row["fault"] != "none" else (None, None)
    return {**row, "fault_at_s": at, "fault_s": dur}


def _row(experiment, arm, seed, *, workload="W0", rho=1.0, deadline="tight", dynamic_f=0.0, mix="uniform",
         fault="none", refresh="default", clouds=1, edges_per_cloud=2, delta=TESTBED_DELTA, exa_interval=None, wan_rtt_ms=None, kappa=None, misreport="none", knob="", cap=None, onset=None, parallelism=None,
         seed_role="evaluation", venue="testbed", short=False, hypothesis=None, ledger=None) -> dict:
    outside = arm in ("SL2", "DEPR-SL")  # stage items: outside the proved region
    parts = [experiment, arm, f"{workload}-rho{rho:g}", deadline]
    parts += [f"f{dynamic_f:g}"] * (workload == "W5") + [mix] * (mix != "uniform") + [fault] * (fault != "none")
    parts += ["refresh4x"] * (refresh == "4x") + [f"K{clouds}M{edges_per_cloud}", f"D{delta:g}"] * (experiment == "E-S")
    if exa_interval is not None and exa_interval < delta:  # EXA-I: the clearing interval I inside the window Delta
        parts.append(f"I{exa_interval:g}")
    if cap is not None:
        parts.append(f"cap{cap:g}-onset{onset:g}")
    if parallelism is not None:
        parts.append(f"par{parallelism:g}")
    parts += [f"lie-{misreport}"] * (misreport != "none")
    if wan_rtt_ms is not None:  # every domain pair's emulated round trip (E-R)
        parts.append(f"rtt{wan_rtt_ms:g}")
    parts += [f"seed-{seed}"] + ["outside-region"] * outside
    ledger = LEDGER.get(experiment, "") if ledger is None else ledger
    if experiment == "E-A" and arm == "B1":
        ledger += ";C-G2"
    hyp = hypothesis if hypothesis is not None else ARM_HYPOTHESIS.get(arm, HYPOTHESIS.get(experiment, ""))
    if deadline == "relaxed":
        hyp += "; time cost of batched exact clearing under tight deadlines (NPS-only, 12-PLAN ruling 2)"
    return _faulted({"run_id": "_".join(parts), "experiment": experiment, "arm": arm, "workload": workload, "rho": rho,
            "deadline": deadline, "dynamic_f": dynamic_f, "mix": mix, "fault": fault, "refresh": refresh,
            "brokers": clouds * (edges_per_cloud + 1), "clouds": clouds, "edges_per_cloud": edges_per_cloud, "lam_star": None,
            "delta": delta, "exa_interval": exa_interval, "wan_rtt_ms": wan_rtt_ms, "kappa": kappa, "misreport": misreport, "misreport_fraction": MISREPORT_FRACTION, "knob": knob, "cap": cap, "onset": onset, "parallelism": parallelism,
            "seed": seed, "seed_role": seed_role, "venue": venue, "warmup_s": 120 if short else 240,
            "measurement_s": 300 if short else 600, "minutes": SHORT_MIN if short else RUN_MIN,
            "outside_proved_region": outside, "ledger_rows": ledger, "hypothesis": hyp,
            "notes": HBA_NOTE if arm == "HBA" else ""})


def _seeds(n: int) -> tuple[int, ...]:
    return EVALUATION_SEEDS[:n]


def _workload(w: str) -> dict:
    """'W0@1.3' -> W0 at rho 1.3; W1, W2, W4 carry their own rate schedule (08b section 1.2: 1.1 lambda* for W2, W4)."""
    name, _, rho = w.partition("@")
    return {"workload": name, "rho": float(rho or {"W2": 1.1, "W4": 1.1, "W3": 1.25}.get(name, 1.0))}


def _cells(full: bool):
    """(experiment, arm, factor kwargs, seeds) per cell, 15 section 3.1 right-sized and 08b section 6 full."""
    s = _seeds
    # E-A: two deadline levels on every core cell (12-PLAN ruling 2); full adds W3 and DEP at the 4x refresh.
    for arm, w, dl in product(("DEP", "EXA", "B1"),
                              ("W0@0.8", "W0@1.3", "W1", "W2", "W4") + (("W3",) if full else ()),
                              ("tight", "relaxed")):
        yield "E-A", arm, {**_workload(w), "deadline": dl}, s(10)
    if full:
        for w in ("W0@1.3", "W4"):
            yield "E-A", "DEP", {**_workload(w), "refresh": "4x"}, s(10)
    for arm, f, rho in product(("DEP", "EXA"), (0.1, 0.3), (1.3, 0.8) if full else (1.3,)):
        yield "E-G", arm, {"workload": "W5", "rho": rho, "dynamic_f": f}, s(10 if full else 6)
    # E-B: DEP and B1 cells are E-A's (same seeds); PX0 on W1; SL2 on W0 only. Full adds rho 0.8 (PX0: W0 at 0.8).
    for arm in ("MKT0", "FED0", "LED0", "GOV0", "PX0", "SL2"):
        yield "E-B", arm, _workload("W1" if arm == "PX0" else "W0@1.3"), s(10 if full else 5)
        if full:
            yield "E-B", arm, _workload("W0@0.8"), s(10)
    for arm, rho in product(("CBBA", "HBA", "RR", "B1C") + (("LOC",) if full else ()), (0.8, 1.3)):
        yield "E-C", arm, {"rho": rho}, s(10)
    if full:
        for arm, w in product(("CBBA", "HBA"), ("W1", "W2")):
            yield "E-C", arm, _workload(w), s(10)
    for arm, rho in product(("DEP", "MKT0", "RR", "B1"), ((0.5,) if full else ()) + (1.0, 1.5, 3.0)):
        yield "E-D", arm, {"rho": rho}, s(6)
    for arm, mix in product(("DEP", "RR"), ("cqi_chain", "anomaly_sp", "ran_entangled") if full else ("cqi_chain",)):
        yield "E-D", arm, {"rho": 1.5, "mix": mix}, s(6)
    for arm, fault in product(("DEP", "B1") + (("CBBA",) if full else ()),
                              ("none", "broker_kill", "partition_e1_c") + (("partition_e1_e2",) if full else ())):
        yield "E-E", arm, {"rho": 0.8, "fault": fault}, s(10 if full else 5)
    for arm, rho, kill in product(("DEP", "B1", "RR"), ((0.36, 0.58) if full else ()) + (0.72,),
                                  ("kill_quarter", "kill_half")):
        yield "E-F", arm, {"rho": rho, "fault": kill}, s(5)
    for arm in ("DEP", "B1", "RR"):  # the fault-free control at the kills' load
        yield "E-F", arm, {"rho": 0.72}, s(5)
    if full:
        for arm, kill in product(("DEP", "B1", "RR"), ("kill_quarter_cloud", "kill_half_cloud")):
            yield "E-F", arm, {"rho": 0.72, "fault": kill}, s(5)
    for arm, mode in product(MISREPORT_ARMS, MISREPORT_MODES):
        yield "E-M", arm, {"rho": 1.3, "misreport": mode}, s(5)
    # E-S (off-testbed, local Docker, short runs): HBA joins DEP and EXA (12-PLAN V4c/O2 ruling 1), and DEPF, the
    # deployed posted rule; nested shapes x the Delta sweep (12-PLAN section 13 item 4).
    for arm, w, (k, m), delta in product(("DEP", "EXA", "HBA", "DEPF"), ("W0@1.3", "W4"), SCALE_OUT_SHAPES, SCALE_OUT_DELTAS):
        yield "E-S", arm, {**_workload(w), "clouds": k, "edges_per_cloud": m, "delta": delta, "venue": "local",
                           "short": True}, s(5)


def build(variant: str = "right-sized") -> list[dict]:
    """Evaluation rows of a variant; ``minimal-smoke`` is one short development run per testbed (experiment, arm)
    plus E-A's relaxed level, for the local smoke ladder."""
    if variant == "minimal-smoke":
        seen, rows = set(), []
        for exp, arm, kw, _ in _cells(False):
            key = (exp, arm, kw.get("deadline", "tight"), kw.get("mix", "uniform"), kw.get("fault", "none"))
            if exp != "E-S" and key not in seen and (exp == "E-A" or kw.get("deadline", "tight") == "tight"):
                seen.add(key)
                rows.append(_row(exp, arm, DEVELOPMENT_SEEDS[0], seed_role="development", venue="local", short=True,
                                 **{k: v for k, v in kw.items() if k not in ("venue", "short")}))
        return rows
    if variant not in ("right-sized", "full"):
        raise ValueError(f"unknown variant {variant!r}")
    return [_row(exp, arm, seed, **kw) for exp, arm, kw, seeds in _cells(variant == "full") for seed in seeds]


def build_tuning(seeds=TUNING_SEEDS, delta: float = TESTBED_DELTA) -> list[dict]:
    """The tuning cells only: the posted rule's (DEPR) cap/onset grid and CBBA's ``parallelism``, at W0 rho 1.3, short runs."""
    bad = sorted(set(seeds) & set(EVALUATION_SEEDS))
    if bad:
        raise ValueError(f"tuning never uses evaluation seeds: {bad}")
    common = {"rho": 1.3, "seed_role": "tuning", "short": True, "ledger": "", "delta": delta}
    rows = [_row("TUNE", "DEPR", s, knob="posted_cap_onset", cap=c, onset=o,
                 hypothesis="tuning: posted cap and onset (12-PLAN V5 ruling 2), grid logged", **common)
            for c, o, s in product(POSTED_CAPS, POSTED_ONSETS, seeds)]
    rows += [_row("TUNE", "CBBA", s, knob="parallelism", parallelism=p,
                  hypothesis="tuning: CBBA load-term parallelism (12-PLAN V12 ruling 2)", **common)
             for p, s in product(CBBA_PARALLELISM, seeds)]
    return rows


#: Knee calibration (08 section 1.1, 08b section 1.1): completion against offered rate, B1 the reference arm and
#: DEP's knee reported; eight rates spanning 15's accepted band [2.4, 12]. Rows carry rho = rate / KNEE_LAM_REF and
#: run with --lam-star KNEE_LAM_REF, so the offered rate is the row's rate.
KNEE_ARMS = ("B1", "DEP")
KNEE_RATES = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
KNEE_LAM_REF = 6.0
#: Pilot (08b section 5): three arms x the development seeds at W0 rho 1.3 and W4, full length.
PILOT_ARMS = ("DEP", "EXA", "B1")
PILOT_WORKLOADS = ("W0@1.3", "W4")
#: Remote smoke (08 section 5.1 rung 7): quick (15 s + 30 s) per arm family the pre-campaign stages use, extended
#: (30 s + 60 s) on the pilot arms, and one short partition rehearsal through the tc agents.
SMOKE_QUICK = ("DEP", "EXA", "B1", "RR", "CBBA", "HBA", "SL2")
SMOKE_EXTENDED = ("DEP", "EXA", "B1")


#: kappa calibration (15-reconciled-design K-1, 07b:223, G-4): the posted rule the paper reports (DEPR) at its
#: configured cap phi_max (KAPPA_CAP, onset 0) at W0 rho 0.8 (tight) over a kappa grid, every development seed,
#: short runs at the derived Delta. Two values go to deploy/kappa.yaml: ``kappa``, the smallest grid value whose
#: mean priced_out over the seeds is below KAPPA_TARGET (the operating point every row carries), and
#: ``kappa_bind``, the largest grid value whose mean priced_out is at least KAPPA_BIND_TARGET (the E-P rows: the
#: prices measured where they act). The grid reaches below 4 so the first is bracketed from below and the second
#: is reachable. Values are kappa x a_tau x U[1,2] demand units against prices in service-seconds.
KAPPA_GRID = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0)
KAPPA_TARGET = 0.02
KAPPA_BIND_TARGET = 0.10
KAPPA_RHO = 0.8
KAPPA_ARM, KAPPA_CAP = "DEPR", 20.0


#: Strengthening rows (development seeds, full length): DEPF (DEP's value test on MKT0's route) against DEP and MKT0
#: at W0 rho 1.3 splits route choice by price from admission by price; the same arms at rho 1.5 over a kappa sweep
#: that includes the campaign's kappa (every other row carries that one).
STRENGTHEN_ARMS = ("DEP", "MKT0", "DEPF")
STRENGTHEN_KAPPAS = (1.0, 2.0)  # plus the campaign's
STRENGTHEN_SPLIT_RHO, STRENGTHEN_SWEEP_RHO = 1.3, 1.5


def _timed(row: dict, warmup_s: int, measurement_s: int, tag: str) -> dict:
    """A smoke row at its own length; the tag keeps quick and extended run ids apart."""
    parts = row["run_id"].split("_")
    return _faulted({**row, "run_id": "_".join(parts[:2] + [tag] + parts[2:]), "warmup_s": warmup_s,
                     "measurement_s": measurement_s, "minutes": round((warmup_s + measurement_s) / 60 + 0.4, 4)})


def build_stage(stage: str, delta: float = TESTBED_DELTA, kappas=KAPPA_GRID, kappa: float | None = None) -> list[dict]:
    """The rows of one pre-campaign stage (smoke, knee, kappa, pilot or strengthen), development seeds only. ``delta`` (knee, kappa, pilot and strengthen): the stage's Delta, with its own run ids (the knee rerun at a Delta other than 2 s is B1 only); ``kappas`` (kappa only): the grid, one row per value; ``kappa`` (strengthen only, required): the campaign's kappa."""
    dev = {"seed_role": "development", "ledger": ""}
    if stage == "strengthen":
        if kappa is None:
            raise ValueError("the strengthen stage needs the campaign's kappa")
        common = {"delta": delta, **dev}
        rows = [_row("STR", arm, seed, rho=STRENGTHEN_SPLIT_RHO, kappa=float(kappa), hypothesis="route split: DEP "
                     "admission by price with MKT0's route choice (DEPF) against DEP and MKT0", **common)
                for arm, seed in product(STRENGTHEN_ARMS, DEVELOPMENT_SEEDS)]
        sweep = sorted({*STRENGTHEN_KAPPAS, float(kappa)})
        rows += [{**_row("STR", arm, seed, rho=STRENGTHEN_SWEEP_RHO, kappa=k, hypothesis=f"kappa sweep at rho "
                         f"{STRENGTHEN_SWEEP_RHO:g}: does any kappa make priced admission beat capacity-only admission",
                         **common),
                  "run_id": f"STR_{arm}_W0-rho{STRENGTHEN_SWEEP_RHO:g}_tight_k{k:g}_seed-{seed}"}
                 for arm, k, seed in product(STRENGTHEN_ARMS, sweep, DEVELOPMENT_SEEDS)]
        check_development_seeds(rows)
        return rows
    if stage == "kappa":
        return [{**_row("KAPPA", KAPPA_ARM, seed, rho=KAPPA_RHO, short=True, delta=delta, kappa=float(k),
                        cap=KAPPA_CAP, onset=0.0, hypothesis=f"kappa calibration: {KAPPA_ARM} mean priced_out < "
                        f"{KAPPA_TARGET:g} (kappa) and >= {KAPPA_BIND_TARGET:g} (kappa_bind) at rho {KAPPA_RHO:g}",
                        **dev),
                 "run_id": f"KAPPA_{KAPPA_ARM}_k{k:g}_D{delta:g}_seed-{seed}"}
                for k, seed in product(kappas, DEVELOPMENT_SEEDS)]
    if stage == "knee":
        tag = "" if delta == TESTBED_DELTA else f"_D{delta:g}"
        return [{**_row("KNEE", arm, DEVELOPMENT_SEEDS[0], rho=rate / KNEE_LAM_REF, short=True, delta=delta,
                        hypothesis="knee: completion against offered rate (segmented regression)", **dev),
                 "run_id": f"KNEE_{arm}_rate{rate:g}{tag}_seed-{DEVELOPMENT_SEEDS[0]}"}
                for arm, rate in product(KNEE_ARMS if not tag else ("B1",), KNEE_RATES)]  # the rerun: B1 only
    if stage == "pilot":
        return [_row("PILOT", arm, seed, hypothesis="pilot: sigma_d, wall clock, R-5, gates, E1 saturation",
                     **_workload(w), delta=delta, **dev)
                for w, arm, seed in product(PILOT_WORKLOADS, PILOT_ARMS, DEVELOPMENT_SEEDS)]
    if stage == "smoke":
        seed, smoke = DEVELOPMENT_SEEDS[0], {"rho": 1.3, "hypothesis": "remote smoke", **dev}
        rows = [_timed(_row("SMOKE", a, seed, **smoke), 15, 30, "quick") for a in SMOKE_QUICK]
        rows += [_timed(_row("SMOKE", a, seed, **smoke), 30, 60, "extended") for a in SMOKE_EXTENDED]
        return rows + [_row("SMOKE", "DEP", seed, fault="partition_e1_c", short=True, **{**smoke, "rho": 0.8})]
    raise ValueError(f"unknown stage {stage!r}")


#: The campaign: the right-sized testbed rows (E-S is its own later stage with its own deployment), in a seeded
#: random order blocked by seed, so arm comparisons do not line up with time-of-day drift on the testbed.
CAMPAIGN_ORDER_SEED = 2027


def check_campaign_seeds(rows) -> None:
    bad = sorted({r["seed"] for r in rows} & set(DEVELOPMENT_SEEDS + TUNING_SEEDS))
    if bad:
        raise ValueError(f"campaign rows on development or tuning seeds {bad}: refused")


def check_exa_interval(rows) -> None:
    """exa_interval (empty = Delta) belongs to EXA rows and must split Delta into a whole number of clearings (the
    brokers' ``admission.exa_subs`` rule, repeated here because a host-side dry run has no numpy to import it)."""
    for r in rows:
        i = r.get("exa_interval")
        if i is None:
            continue
        if r["arm"] != "EXA":
            raise ValueError(f"{r['run_id']}: exa_interval on arm {r['arm']}, only EXA rows take one")
        n = round(r["delta"] / i) if i > 0 else 0
        if n < 1 or abs(n * i - r["delta"]) > 1e-9 * r["delta"]:
            raise ValueError(f"{r['run_id']}: exa_interval {i:g} does not divide Delta {r['delta']:g} into whole clearings")


def check_development_seeds(rows) -> None:
    bad = sorted({r["seed"] for r in rows} & set(EVALUATION_SEEDS + TUNING_SEEDS))
    if bad:
        raise ValueError(f"development rows on evaluation or tuning seeds {bad}: refused")


def _testbed_cells():
    return [(exp, arm, kw, seeds) for exp, arm, kw, seeds in _cells(False) if kw.get("venue", "testbed") == "testbed"]


def build_campaign(delta: float, order_seed: int = CAMPAIGN_ORDER_SEED) -> list[dict]:
    """The right-sized testbed rows at *delta* (a cell's own Delta factor wins), seed by seed, each seed's cells
    shuffled by one generator seeded with *order_seed*."""
    rows = [_row(exp, arm, seed, **{"delta": delta, **kw}) for exp, arm, kw, seeds in _testbed_cells()
            for seed in seeds]
    return _ordered(rows, order_seed)


#: The rebase (DEPF, DEP's value test on MKT0's route, is the deployed posted rule): the DEPF twin of every campaign
#: DEP row, the campaign's E-B ablations composed on DEPF, and a price-binding sweep of DEPF and MKT0 over kappa (E-K).
#: Evaluation seeds, full length, the campaign's Delta, kappa (bar E-K's own) and tuned values.
REBASE_ABLATIONS = ("GOV0", "PX0", "LED0", "FED0")
REBASE_KAPPAS = (1.0, 2.0)
REBASE_K_ARMS, REBASE_K_RHO = ("DEPF", "MKT0"), 1.5


def build_rebase(delta: float, order_seed: int = CAMPAIGN_ORDER_SEED) -> list[dict]:
    """The rebase rows at *delta*, seed blocks ascending, each shuffled as the campaign's. The E-D DEPF rows on the
    uniform mix already ran on evaluation seeds and are not built again."""
    rows = [_row(exp, "DEPF", seed, hypothesis=f"DEPF in place of DEP: {HYPOTHESIS[exp]}", **{"delta": delta, **kw})
            for exp, arm, kw, seeds in _testbed_cells() if arm == "DEP"
            and not (exp == "E-D" and kw.get("mix", "uniform") == "uniform") for seed in seeds]
    rows += [_row(exp, f"DEPF-{arm}", seed, hypothesis=f"component ablation on DEPF against E-A's DEPF cell (same "
                  f"seeds): {ARM_HYPOTHESIS[arm]}", **{"delta": delta, **kw})
             for exp, arm, kw, seeds in _testbed_cells() if exp == "E-B" and arm in REBASE_ABLATIONS for seed in seeds]
    rows += [{**_row("E-K", arm, seed, rho=REBASE_K_RHO, kappa=k, delta=delta, hypothesis=f"price binding at rho "
                     f"{REBASE_K_RHO:g}: does a lower kappa make DEPF's value test bind against MKT0"),
              "run_id": f"E-K_{arm}_W0-rho{REBASE_K_RHO:g}_tight_k{k:g}_seed-{seed}"}
             for arm, k, seed in product(REBASE_K_ARMS, REBASE_KAPPAS, _seeds(5))]
    return _ordered(rows, order_seed)


#: E-P, the binding cells: the posted rule (DEPR), DEP and the central references B1 and EXA at W0 tight, rho 0.8
#: and 1.3, evaluation seeds, full length, at ``kappa_bind`` from deploy/kappa.yaml (development seeds only), so the
#: posted prices are measured where they refuse requests; every other row stays at the operating kappa.
BINDING_EXPERIMENT = "E-P"
BINDING_ARMS, BINDING_RHOS = ("DEPR", "DEP", "B1", "EXA"), (0.8, 1.3)


def build_binding(delta: float, kappa_bind: float, order_seed: int = CAMPAIGN_ORDER_SEED) -> list[dict]:
    """The E-P rows at *delta* and *kappa_bind* (the kappa in the run id), seed blocks ascending, each shuffled."""
    rows = [{**_row(BINDING_EXPERIMENT, arm, seed, rho=rho, kappa=float(kappa_bind), delta=delta,
                    hypothesis=f"binding prices: {arm} at kappa_bind (mean DEPR priced_out >= {KAPPA_BIND_TARGET:g} "
                               f"on development seeds), the posted prices where they act"),
             "run_id": f"{BINDING_EXPERIMENT}_{arm}_W0-rho{rho:g}_tight_k{kappa_bind:g}_seed-{seed}"}
            for arm, rho, seed in product(BINDING_ARMS, BINDING_RHOS, EVALUATION_SEEDS)]
    return _ordered(rows, order_seed)


#: E-R, the WAN round-trip sweep: the posted rule (DEPR) and the central exact clearer (EXA) at W0 tight rho 1.3 on
#: the evaluation seeds, full length, with every domain pair's emulated round trip set to each RTT_SWEEP_MS value in
#: place of deploy/wan.yaml's 20-40 ms: 2 ms shaped, which on the testbed's 0.53-1.06 ms base RTT is the measured
#: national path's 2.90 ms mean, and 80 ms, twice the table's maximum.
RTT_EXPERIMENT = "E-R"
RTT_ARMS, RTT_SWEEP_MS, RTT_RHO = ("DEPR", "EXA"), (2.0, 80.0), 1.3


#: The E-B ablations of DEPR added after the rebase (runner arms of the same name): measured on the cell and seeds of
#: DEPR's other E-B ablations (the rebase's DEPF ablations as DEPR: E-B's GOV0, LED0 and FED0 cell).
EXTENSION_ABLATIONS = ("DEPR-SPLIT0", "DEPR-SL")


def build_extension(delta: float, order_seed: int = CAMPAIGN_ORDER_SEED) -> list[dict]:
    """The extension stage's evaluation rows at *delta*: E-R and the new E-B ablations of DEPR, seed blocks
    ascending, each shuffled."""
    rows = [_row(RTT_EXPERIMENT, arm, seed, rho=RTT_RHO, delta=delta, wan_rtt_ms=x, ledger="",
                 hypothesis=f"WAN round trip {x:g} ms on every domain pair: how {arm}'s welfare and its gap to the "
                            f"other arm move with the propagation delay")
            for arm, x, seed in product(RTT_ARMS, RTT_SWEEP_MS, EVALUATION_SEEDS)]
    kw, seeds = next((kw, seeds) for exp, arm, kw, seeds in _testbed_cells() if exp == "E-B" and arm == "GOV0")
    rows += [_row("E-B", arm, seed, hypothesis=f"component ablation on DEPR against DEPR's E-A cell (same seeds): "
                  f"{ARM_HYPOTHESIS[arm]}", **{"delta": delta, **kw})
             for arm in EXTENSION_ABLATIONS for seed in seeds]
    return _ordered(rows, order_seed)


def as_depr(rows: list[dict]) -> list[dict]:
    """DEPR in place of DEPF: every DEPF row and ablation on DEPF of a stage's rows, again as DEPR with
    every other field the same (so DEPR pairs with DEPF by seed); the other arms' rows are left out."""
    return [{**r, "arm": "DEPR" + r["arm"][4:], "run_id": r["run_id"].replace("_DEPF", "_DEPR", 1),
             "hypothesis": f"DEPR in place of DEPF: {r['hypothesis']}"}
            for r in rows if r["arm"].split("-")[0] == "DEPF"]


def _ordered(rows: list[dict], order_seed: int) -> list[dict]:
    check_campaign_seeds(rows)
    rng, out = random.Random(order_seed), []
    for s in sorted({r["seed"] for r in rows}):
        block = [r for r in rows if r["seed"] == s]
        rng.shuffle(block)
        out += block
    return out


TUNED_KEYS = ("posted_cap", "posted_onset", "cbba_parallelism")


def load_tuned(path) -> dict:
    """``deploy/tuned.yaml`` (written by ``scripts.testbed_sequence analyze --stage tuning``): the tuned posted cap,
    onset and CBBA parallelism (ruling R4)."""
    import yaml

    doc = yaml.safe_load(Path(path).read_text()) or {}
    missing = [k for k in TUNED_KEYS if k not in doc]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    return {k: float(doc[k]) for k in TUNED_KEYS}


def apply_tuned(rows: list[dict], tuned: dict) -> list[dict]:
    """Every row that is not a tuning cell carries the tuned values where it sets none of its own (a factor that
    sets one keeps it; run ids unchanged); tuning cells keep theirs."""
    cols = {"cap": "posted_cap", "onset": "posted_onset", "parallelism": "cbba_parallelism"}
    return [r if r["seed_role"] == "tuning" else {**r, **{c: tuned[k] for c, k in cols.items() if r[c] is None}}
            for r in rows]


def load_kappa(path) -> float:
    """``deploy/kappa.yaml`` (written by ``scripts.testbed_sequence analyze --stage kappa``): the calibrated kappa."""
    import yaml

    doc = yaml.safe_load(Path(path).read_text()) or {}
    if "kappa" not in doc:
        raise ValueError(f"{path}: missing kappa")
    return float(doc["kappa"])


def load_kappa_bind(path) -> float:
    """``deploy/kappa.yaml``'s binding kappa (the E-P rows), written by the kappa stage's analysis only."""
    import yaml

    doc = yaml.safe_load(Path(path).read_text()) or {}
    if doc.get("kappa_bind") is None:
        raise ValueError(f"{path}: missing kappa_bind (run and analyze the kappa stage)")
    return float(doc["kappa_bind"])


def apply_kappa(rows: list[dict], kappa: float) -> list[dict]:
    """Every row without its own kappa carries *kappa* (run ids unchanged); the runner uses a row's own kappa over
    its --kappa."""
    return [r if r["kappa"] is not None else {**r, "kappa": float(kappa)} for r in rows]


def summary(rows: list[dict]) -> dict:
    """Counts and hours: testbed runs with 10% reserve (rounded up) x 14.4 min plus the fixed costs; local and
    tuning runs separately."""
    def testbed(rs):
        n = sum(r["venue"] == "testbed" and r["seed_role"] == "evaluation" for r in rs)
        res = math.ceil(round(n * (1 + RESERVE), 6))
        h = res * RUN_MIN / 60
        return {"testbed_runs": n, "with_reserve": res, "run_hours": h, "total_hours": h + sum(FIXED_HOURS.values())}
    out = testbed(rows)
    out["fixed_hours"] = sum(FIXED_HOURS.values())
    out["without_hba"] = testbed([r for r in rows if r["arm"] != "HBA"])
    out["per_experiment"] = {}
    for r in rows:
        out["per_experiment"][r["experiment"]] = out["per_experiment"].get(r["experiment"], 0) + 1
    local = [r for r in rows if r["venue"] == "local"]
    out["local_runs"], out["local_hours"] = len(local), sum(r["minutes"] for r in local) / 60
    tune = [r for r in rows if r["seed_role"] == "tuning"]
    out["tuning_runs"], out["tuning_hours"] = len(tune), sum(r["minutes"] for r in tune) / 60
    return out


def write_csv(rows: list[dict], path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: ("" if r.get(k) is None else r[k]) for k in FIELDS} for r in rows)  # a CSV from before a column existed leaves it empty


def read_matrix(path) -> list[dict]:
    """The CSV back as typed rows (what ``write_csv`` wrote)."""
    def typed(k, v):
        if k in _INT:
            return int(v)
        if k in _FLOAT:
            return None if v == "" else float(v)
        return v == "True" if k == "outside_proved_region" else v
    with open(path, newline="") as f:
        return [{k: typed(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", default="right-sized", choices=["right-sized", "full", "minimal-smoke"])
    ap.add_argument("--tuning", action="store_true", help="emit only the tuning cells (refuses evaluation seeds)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="tuning seeds (default TUNING_SEEDS)")
    ap.add_argument("--stage", choices=["smoke", "knee", "kappa", "pilot", "campaign", "scaleout", "strengthen",
                                        "rebase", "binding", "extension"],
                    help="emit one stage's rows")
    ap.add_argument("--knee-delta", type=float, default=TESTBED_DELTA, help="knee rows at this Delta (fixed-point rerun)")
    ap.add_argument("--epoch-s", type=float, default=None, help="the Delta the rows run at: required for the kappa stage; the label of the tuning and pilot rows")
    ap.add_argument("--kappa-grid", type=float, nargs="+", default=list(KAPPA_GRID), help="kappa stage: the grid")
    ap.add_argument("--kappa", type=float, default=None,
                    help="tuning, pilot, campaign and strengthen rows: this kappa, not --kappa-file's")
    ap.add_argument("--kappa-file", type=Path, default=Path(__file__).resolve().parents[1] / "deploy" / "kappa.yaml",
                    help="tuning, pilot, campaign and strengthen rows: deploy/kappa.yaml from analyze --stage kappa")
    ap.add_argument("--tuned", type=Path, default=None, help="deploy/tuned.yaml: fill the tuned values into the rows")
    ap.add_argument("--order-seed", type=int, default=CAMPAIGN_ORDER_SEED, help="campaign: the run-order seed")
    ap.add_argument("--as-depr", type=Path, default=None, metavar="CSV",
                    help="the DEPF rows of a stage's CSV again as DEPR, every other field kept (nothing else applied)")
    ap.add_argument("--exa-screen", action="store_true",
                    help="scaleout: the development screen of EXA's clearing interval per cell (stage.exa_screen)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.exa_screen and a.stage != "scaleout":
        ap.error("--exa-screen applies to --stage scaleout only")
    if a.as_depr:
        rows = as_depr(read_matrix(a.as_depr))
        write_csv(rows, a.out)
        print(f"as DEPR: {len(rows)} runs -> {a.out}")
        return
    if a.seeds and not a.tuning:
        ap.error("--seeds applies to --tuning only; evaluation seeds are fixed")
    calibrated = a.tuning or a.stage in ("pilot", "campaign", "scaleout", "strengthen", "rebase", "binding", "extension") or (not a.stage and a.variant != "minimal-smoke")  # campaign rows too
    if a.kappa is not None and not calibrated:
        ap.error("--kappa applies to the tuning, pilot and campaign rows only")
    kappa = None
    if calibrated:  # refuse to build without a calibrated or an explicit kappa
        if a.kappa is not None:
            kappa = a.kappa
        elif a.kappa_file.exists():
            kappa = load_kappa(a.kappa_file)
        else:
            ap.error(f"{a.kappa_file} missing: run and analyze the kappa stage, or pass --kappa explicitly")
    if a.stage:
        if a.stage in ("kappa", "campaign", "strengthen", "rebase", "binding", "extension") and a.epoch_s is None:
            ap.error(f"--stage {a.stage} needs --epoch-s (the Delta the stage runs at)")
        if a.stage in ("campaign", "scaleout", "rebase", "binding", "extension") and not a.tuned:
            ap.error(f"--stage {a.stage} needs --tuned (deploy/tuned.yaml)")
        kw = {"knee": {"delta": a.knee_delta}, "kappa": {"delta": a.epoch_s, "kappas": tuple(a.kappa_grid)},
              "pilot": {"delta": a.epoch_s or TESTBED_DELTA}, "strengthen": {"delta": a.epoch_s, "kappa": kappa}}
        if a.stage == "scaleout":
            from scripts.scaleout import stage as es
            rows = es.build(a.order_seed)
            rows = es.exa_screen(rows) if a.exa_screen else rows
        elif a.stage == "binding":
            try:
                rows = build_binding(a.epoch_s, load_kappa_bind(a.kappa_file), a.order_seed)
            except (OSError, ValueError) as e:
                ap.error(str(e))
        else:
            rows = (build_campaign(a.epoch_s, a.order_seed) if a.stage == "campaign"
                    else build_rebase(a.epoch_s, a.order_seed) if a.stage == "rebase"
                    else build_extension(a.epoch_s, a.order_seed) if a.stage == "extension"
                    else build_stage(a.stage, **kw.get(a.stage, {})))
        if kappa is not None:
            rows = apply_kappa(rows, kappa)
        if a.tuned:
            rows = apply_tuned(rows, load_tuned(a.tuned))
        write_csv(rows, a.out)
        if a.stage in ("campaign", "rebase", "binding", "extension"):
            side = a.out.with_suffix(".order.yaml")
            side.write_text(f"# run order of {a.out.name}: seed blocks ascending, each shuffled by one "
                            f"random.Random(order_seed)\norder_seed: {a.order_seed}\nrows: {len(rows)}\n")
            print(f"order seed {a.order_seed} -> {side}")
        if a.stage == "scaleout":
            import yaml

            side = a.out.with_suffix(".order.yaml")
            doc = es.plan(rows, a.order_seed)
            side.write_text(f"# hosts and run order of {a.out.name}: per host, seed blocks ascending, each shuffled by "
                            f"one random.Random(order_seed)\n" + yaml.safe_dump(doc, sort_keys=False))
            for h, x in doc["hosts"].items():
                print(f"  {h} cores {x['cpuset']}: {x['runs']} runs, {x['hours']:.1f} h, {' '.join(x['shapes'])}"
                      + (f"; AT RISK {'; '.join(x['at_risk'])}" if x["at_risk"] else ""))
            print(f"wall clock {doc['wall_clock_hours']:.1f} h (the longest queue at the planned minutes) -> {side}")
        print(f"{a.stage}: {len(rows)} runs, {sum(r['minutes'] for r in rows) / 60:.2f} h serial -> {a.out}")
        return
    try:
        rows = build_tuning(tuple(a.seeds or TUNING_SEEDS), a.epoch_s or TESTBED_DELTA) if a.tuning else build(a.variant)
    except ValueError as e:
        ap.error(str(e))
    if kappa is not None:
        rows = apply_kappa(rows, kappa)
    if a.tuned:
        rows = apply_tuned(rows, load_tuned(a.tuned))
    write_csv(rows, a.out)
    s = summary(rows)
    print(f"{len(rows)} rows -> {a.out}")
    print(f"per experiment: {s['per_experiment']}")
    if a.tuning:
        print(f"tuning: {s['tuning_runs']} runs x {SHORT_MIN} min = {s['tuning_hours']:.2f} h")
        return
    print(f"testbed: {s['testbed_runs']} runs, {s['with_reserve']} with reserve, {s['run_hours']:.1f} h "
          f"+ {s['fixed_hours']:.1f} h fixed = {s['total_hours']:.1f} h")
    wo = s["without_hba"]
    print(f"without HBA: {wo['testbed_runs']} runs, {wo['with_reserve']} with reserve, {wo['total_hours']:.1f} h")
    print(f"local (E-S, smoke): {s['local_runs']} runs, {s['local_hours']:.1f} h serial")


if __name__ == "__main__":
    main()
