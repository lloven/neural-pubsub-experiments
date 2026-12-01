"""Analysis of the fetched v2 testbed campaign (08b sections 2 to 5; seed as unit, ``scripts.analyze_v2``).

Reads ``<root>/stages/campaign.csv`` and ``<root>/v2/<run id>/`` (never writes there) and writes tables to
``<root>/analysis/``. Per run, summaries first (``request_table`` and ``outcomes``: one row per request offered in
the measurement window); then paired contrasts on shared seeds with ``analyze_v2.paired_contrast`` and Holm within
each experiment's primary family. The per-epoch loss decomposition of the DEP runs (E-A) and M_K (E-G) come from
``scripts.replay.replay`` and are cached under ``analysis/epochs/``::

    python -m scripts.campaign_analysis results/testbed-v2/campaign

Another stage's plan is read with ``--plan`` (``stages/<plan>.csv``: the binding stage's E-P rows, the extension
stage's E-R and E-B rows), and ``--also ROOT PLAN`` pools another stage's runs, e.g. the extension's DEPR ablations
with the DEPR runs of E-A they are measured against::

    python -m scripts.campaign_analysis EXTENSION_ROOT --plan extension --also DEPR_ROOT rebase --only E-B E-R
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------- per-request extraction


def _gens(run_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(run_dir.glob("gen-*.json"))]


def t_measure(run_dir) -> float:
    """Start of the measurement window: the generators' start plus warm-up (the latest, as the gates)."""
    return max(g["t0"] + g["warmup"] for g in _gens(Path(run_dir)))


def epoch_lines(run_dir) -> Iterable[dict]:
    for p in sorted(Path(run_dir).glob("epochs-*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def request_table(run_dir) -> list[dict]:
    """One row per request offered in the measurement window, from the generators' logs and the epoch logs.

    ``done``: completed successfully within the offered deadline, measured from the offer (the generator's
    reported deadline; else the arrival's offered deadline, ``deadline_orig_ms`` on an EXA clearer line, else
    ``deadline_ms``). ``t`` is the measurement second of the offer; ``decision_ms`` the offer-to-decision time
    from the generator's reply; ``non_origin_edge`` is set for an admitted route through the other edge site.
    """
    run_dir = Path(run_dir)
    t_m = t_measure(run_dir)
    deadline, done = {}, {}
    for r in epoch_lines(run_dir):
        for a in r.get("arrivals", []):
            deadline.setdefault(a["req_id"], a.get("deadline_orig_ms") or a["deadline_ms"])
        for e in r.get("segments", []):
            if e.get("event") == "complete":
                done[e["req_id"]] = (bool(e["success"]), float(e["t"]))
    rows = []
    for p in sorted(run_dir.glob("gen-*.jsonl")):
        origin = json.loads(p.with_suffix(".json").read_text())["origin"]
        for line in p.read_text().splitlines():
            g = json.loads(line)
            if g.get("kind") != "request" or g["t_offered"] < t_m:
                continue
            rid, route = g["req_id"], g.get("route_id")
            ok, t_done = done.get(rid, (False, None))
            lat = (t_done - g["t_offered"]) * 1000 if ok else None
            dl = g.get("reported_deadline_ms") or deadline.get(rid, math.inf)
            rows.append({"req_id": rid, "origin": origin, "t": g["t_offered"] - t_m, "t_offered": g["t_offered"],
                         "value": g.get("true_value"), "route": route, "reason": g.get("reject_reason"),
                         "admitted": route is not None, "done": ok and lat <= dl, "latency_ms": lat,
                         "decision_ms": (g["t_admit"] - g["t_offered"]) * 1000 if g.get("t_admit") else None,
                         "non_origin_edge": route is not None and other_edge(route, origin)})
    return sorted(rows, key=lambda r: r["t_offered"])


def other_edge(route: str, origin: str) -> bool:
    """Does an admitted route use an edge site other than its origin? Route ids are
    ``template/origin/edge/class``, or ``sl/template/origin/D1+D2+...`` for stage-level placement."""
    parts = route.split("/")
    doms = parts[3].split("+") if parts[0] == "sl" else [parts[2]]
    return any(d != origin and d != "C" for d in doms)


def outcomes(rows: Sequence[Mapping]) -> dict:
    """A run's (or a window's) summary over its request rows."""
    n = len(rows)
    adm = [r for r in rows if r["admitted"]]
    ok = [r for r in rows if r["done"]]
    lat = [r["latency_ms"] for r in ok]
    dec = [r["decision_ms"] for r in rows if r["decision_ms"] is not None]
    rej = [r["value"] for r in rows if not r["admitted"] and r["value"] is not None]
    return {"offered": n, "admitted": len(adm), "completed": len(ok),
            "completion": len(ok) / n if n else None,
            "completion_of_admitted": len(ok) / len(adm) if adm else None,
            "admitted_fraction": len(adm) / n if n else None,
            "realised_welfare": sum(r["value"] or 0.0 for r in ok),
            "latency_ms_mean": float(np.mean(lat)) if lat else None,
            "latency_ms_p95": float(np.percentile(lat, 95)) if lat else None,
            "decision_ms_mean": float(np.mean(dec)) if dec else None,
            "decision_ms_p95": float(np.percentile(dec, 95)) if dec else None,
            "priced_out_share": sum(r["reason"] == "priced_out" for r in rows) / n if n else None,
            "non_origin_edge_fraction": sum(r["non_origin_edge"] for r in adm) / len(adm) if adm else None,
            "admitted_minus_rejected_value": (float(np.mean([r["value"] for r in adm])) - float(np.mean(rej)))
            if adm and rej else None}


def split(rows: Sequence[Mapping], t_cut: float) -> tuple[dict, dict]:
    """``outcomes`` of the requests offered before and from ``t_cut`` (host clock)."""
    return (outcomes([r for r in rows if r["t_offered"] < t_cut]),
            outcomes([r for r in rows if r["t_offered"] >= t_cut]))


def bins(rows: Sequence[Mapping], width: float = 10.0) -> list[dict]:
    """Completion of offered per ``width``-second bin of the offer's measurement second."""
    by: dict[int, list] = defaultdict(list)
    for r in rows:
        by[int(r["t"] // width)].append(r["done"])
    return [{"t0": k * width, "offered": len(v), "completion": sum(v) / len(v)} for k, v in sorted(by.items())]


def recovery_s(b: Sequence[Mapping], *, t_fault: float, t_heal: float, frac: float = 0.95) -> float | None:
    """Seconds from ``t_heal`` to the start of the first bin starting at or after it whose completion is at least
    ``frac`` of the mean completion of the bins ending before ``t_fault``; None if no bin gets there."""
    width = b[1]["t0"] - b[0]["t0"] if len(b) > 1 else 0.0
    pre = [x["completion"] for x in b if x["t0"] + width <= t_fault]
    if not pre:
        return None
    level = frac * float(np.mean(pre))
    return next((x["t0"] - t_heal for x in b if x["t0"] >= t_heal and x["completion"] >= level), None)


#: Recovery is read on 1 s bins: on the 10 s figure bins it could only take multiples of 10 s after the heal.
RECOVERY_BIN_S = 1.0


def first_stale_s(run_dir, *, peer: str, t_fault: float, domain: str) -> float | None:
    """Seconds from ``t_fault`` to the instant ``domain``'s stale rule fires for ``peer``: STALE_PEER_EPOCHS x Delta
    after the tick of the last Export from ``peer`` that ``domain`` received by ``t_fault`` (a push ``domain`` replied
    to, in the peer's traffic log), unless a later one arrived within that bound. Not the tick of the first epoch line
    listing the peer, which quantises the instant to Delta. None if ``domain`` never received an Export from ``peer``
    or the peer never went stale."""
    from src.market.defaults import DEFAULT_STALE_PEER_EPOCHS
    run_dir = Path(run_dir)
    p = run_dir / f"traffic-{peer}.csv"
    if not p.exists():
        return None
    with p.open(newline="") as f:
        tags = {int(x["tag"]) for x in csv.DictReader(f) if x["kind"] == "/v2/export" and x["dir"] == "resp"
                and x["sender"] == domain and x["tag"] != ""}
    ticks = {r["epoch"]: r for r in epoch_lines(run_dir) if r.get("domain") == peer}
    sent = sorted(ticks[k]["t_tick"] for k in tags if k in ticks)
    before = [t for t in sent if t <= t_fault]
    if not before:
        return None
    flags = json.loads((run_dir / "flags.json").read_text()) if (run_dir / "flags.json").exists() else {}
    lim = int(flags.get("STALE_PEER_EPOCHS") or DEFAULT_STALE_PEER_EPOCHS) * ticks[min(ticks)]["epoch_s"]
    nxt = next((t for t in sent if t > before[-1]), None)
    if nxt is not None and nxt - before[-1] <= lim:
        return None  # the next Export came in time: never stale
    return before[-1] + lim - t_fault


def route_audit(run_dir) -> dict:
    """Admitted routes from the epoch logs: through the other edge site (FED0's manipulation check) and residency
    violations (a sovereign request admitted through an edge site other than its origin; GOV0's)."""
    t_m = t_measure(run_dir)
    lines = list(epoch_lines(run_dir))
    sov = {a["req_id"]: a.get("sovereign", False) for r in lines for a in r.get("arrivals", [])}
    origin_t = {}
    for p in sorted(Path(run_dir).glob("gen-*.jsonl")):
        for line in p.read_text().splitlines():
            g = json.loads(line)
            if g.get("kind") == "request":
                origin_t[g["req_id"]] = g["t_offered"]
    seen, out = set(), {"admitted": 0, "cross_edge": 0, "sovereign_admitted": 0, "residency_violations": 0}
    for r in lines:
        for d in r.get("decisions", []):
            rid, route = d["req_id"], d.get("route_id")
            if route is None or rid in seen or origin_t.get(rid, -math.inf) < t_m:
                continue
            seen.add(rid)
            parts = route.split("/")
            cross = other_edge(route, parts[2] if parts[0] == "sl" else parts[1])
            out["admitted"] += 1
            out["cross_edge"] += cross
            if sov.get(rid):
                out["sovereign_admitted"] += 1
                out["residency_violations"] += cross
    return out


# ---------------------------------------------------------------------------- per-epoch decomposition


def segment_shares(epochs: Sequence[Mapping], *, changes: Sequence[float], rate: Callable[[float], float],
                   transient_s: float = 30.0, term: str = "staleness") -> dict:
    """``term`` as a share of W*(F) over the epochs in the first ``transient_s`` after each change, and over the
    other epochs at the offered rate of a transient (matched rate). ``t`` is an epoch's measurement second."""
    trans = lambda t: any(c <= t < c + transient_s for c in changes)  # noqa: E731
    rates = {rate(c) for c in changes}
    groups = {"transient": [e for e in epochs if trans(e["t"])],
              "stationary": [e for e in epochs if not trans(e["t"]) and rate(e["t"]) in rates]}
    out = {}
    for k, eps in groups.items():
        wf = sum(e["w_f"] for e in eps)
        out[k] = sum(e[term] for e in eps) / wf if wf else None
        out[f"n_{k}"] = len(eps)
    return out


def epoch_class(arrivals: Sequence[tuple[str, str]], bids, counts: Mapping) -> tuple[str, str]:
    """(single or mixed template, binding) of an epoch: a block binds when W*(P)'s allocation uses its whole count
    and a bid left out has a route through it; "edge" if an edge block binds, "cloud" if only C binds, else
    "none". ``arrivals`` are (req_id, template) pairs."""
    from src.market import exact

    mix = "single" if len({t for _, t in arrivals}) <= 1 else "mixed"
    alloc = exact.solve_welfare(bids, counts)
    used: dict = defaultdict(int)
    for r in alloc.routes.values():
        for b in r.blocks if r is not None else ():
            used[b] += 1
    out = {b for x in bids if alloc.routes.get(x.req_id) is None for r in x.routes for b in r.blocks
           if used[b] >= counts.get(b, 0)}
    doms = {b[0] for b in out}
    return mix, ("edge" if doms - {"C"} else "cloud" if doms else "none")


def epoch_table(run_dir) -> list[dict]:
    """The replay's per-epoch decomposition of a DEP or EXA run (``scripts.replay.replay``), each epoch with its
    measurement second and class."""
    from scripts.replay import replay as rp
    from src.measurement.epoch_log import read_manifest

    man = read_manifest(run_dir)
    tpd, t_m = man["tokens_per_demand"], t_measure(run_dir)
    out = []
    for ep in rp.load_epochs(run_dir):
        res = rp.replay_epoch(ep, tpd)
        arrivals, counts = rp.bids_and_counts(ep)
        mix, binding = epoch_class([(a.req_id, a.template) for a in arrivals], rp._bids(arrivals), counts)
        out.append({"epoch": ep.epoch, "t": man["epoch_t0"] + ep.epoch * man["epoch_s"] - t_m,
                    "arrivals": len(arrivals), "mix": mix, "binding": binding,
                    **{k: getattr(res, k) for k in ("w_f", "w_p", "w_post", "w_dep", "exposure", "rule",
                                                    "staleness", "w_f_bracket", "v1_overcommit")},
                    "failures": len(res.failures)})
    return out


def cached_epochs(run_dir, cache: Path) -> list[dict]:
    p = cache / f"{Path(run_dir).name}.csv"
    if not p.exists():
        rows = epoch_table(run_dir)
        cache.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    num = lambda v: v if v in ("mixed", "single", "edge", "cloud", "none") else (  # noqa: E731
        v == "True" if v in ("True", "False") else None if v == "" else float(v))
    with p.open(newline="") as f:
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def cached_hindsight(run_dir, cache: Path, k: int = 10) -> dict:
    """E-G: the replay's run totals with M_K over windows of ``k`` epochs (``replay_run(hindsight_k=k)``)."""
    p = cache / f"{Path(run_dir).name}.hindsight.json"
    if not p.exists():
        from scripts.replay import replay as rp

        results, totals = rp.replay_run(run_dir, hindsight_k=k)
        totals["epochs_rows"] = [{"epoch": r.epoch, "w_f": r.w_f, "w_p": r.w_p, "w_dep": r.w_dep,
                                  "failures": len(r.failures)} for r in results]
        cache.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(totals, default=str))
    return json.loads(p.read_text())


# ---------------------------------------------------------------------------- corpus integrity

#: Arms served by the centralised broker; every other arm runs the federated DomainBroker.
CENTRAL = ("B1", "RR", "B1C")
#: Code deliveries to the testbed during the campaign that change what a run executes are read from
#: ``<root>/analysis/deliveries.json`` (a list of [name, UTC ISO time, scope, note]; scope "all", "federated" or a
#: fault name): the manifests carry no commit, so a run's code is placed by its start time. Gate-only changes are
#: not listed: they change verdicts, never measurements.


def _utc(s: str) -> float:
    from datetime import datetime, timezone

    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


def _last_line_ok(p: Path) -> bool:
    data = p.read_bytes()
    if not data:
        return True
    if not data.endswith(b"\n"):
        return False
    try:
        json.loads(data.rstrip(b"\n").rsplit(b"\n", 1)[-1])
        return True
    except ValueError:
        return False


def integrity(root, deliveries=()) -> tuple[list[dict], dict]:
    """Per campaign row: its run directory, gate verdict and warnings, manifest commit, start time, the code
    deliveries it predates, pipelines failed as stranded on a dead worker (the liveness sweep), and whether every epoch and generator
    log ends on a whole JSON line. Returns (rows, counts)."""
    import re

    root = Path(root)
    plan = list(csv.DictReader((root / "stages" / "campaign.csv").open()))
    dirs = [p for p in (root / "v2").iterdir() if p.is_dir() and p.name.startswith("E-")]
    out, counts = [], defaultdict(int)
    for r in plan:
        match = [p for p in dirs if p.name == r["run_id"] or p.name.startswith(r["run_id"] + "_")]
        row = {"run_id": r["run_id"], "experiment": r["experiment"], "arm": r["arm"], "dirs": len(match)}
        if len(match) == 1:
            d = match[0]
            g = json.loads((d / "gates.json").read_text())
            m = json.loads((d / "manifest.json").read_text())
            text = "".join(p.read_text() for p in d.glob("epochs-*.jsonl"))
            row.update(dir=d.name, ok=g.get("ok"), failures=len(g.get("failures", [])),
                       warnings="; ".join(g.get("warnings", [])), n_warnings=len(g.get("warnings", [])),
                       commit=m.get("commit") or "", t_start=m["t_start"],
                       regated="; ".join(sorted(p.name for p in d.glob("gates?pre*.json"))),
                       inference_gate=g["summary"].get("inference_gate"),
                       stranded_failures=len(re.findall(r"worker \S+ dead", text)),
                       logs_whole=all(_last_line_ok(p) for p in [*d.glob("epochs-*.jsonl"), *d.glob("gen-*.jsonl")]))
            for name, when, scope, _ in deliveries:
                applies = (scope == "all" or (scope == "federated" and r["arm"] not in CENTRAL)
                           or scope == r["fault"])
                row[f"before_{name}"] = applies and m["t_start"] < _utc(when)
        out.append(row)
    named = {p.name for p in dirs}
    used = {x.get("dir") for x in out}
    counts.update(rows=len(plan), dirs=len(dirs), one_dir=sum(x["dirs"] == 1 for x in out),
                  unmatched_dirs=len(named - used), passed=sum(bool(x.get("ok")) for x in out),
                  with_warnings=sum(x.get("n_warnings", 0) > 0 for x in out),
                  empty_commit=sum(x.get("commit") == "" for x in out),
                  logs_whole=sum(bool(x.get("logs_whole")) for x in out),
                  regated=sum(bool(x.get("regated")) for x in out))
    for name, *_ in deliveries:
        counts[f"before_{name}"] = sum(bool(x.get(f"before_{name}")) for x in out)
    return out, dict(counts)


def hash_agreement(root) -> dict:
    """V-9 across arms: per (seed, origin, workload, rho, deadline, f, mix, misreport, fault) the generators'
    offered-sequence hashes; returns the number of groups with more than one arm and those that disagree."""
    root = Path(root)
    groups: dict = defaultdict(set)
    for r in csv.DictReader((root / "stages" / "campaign.csv").open()):
        d = next((root / "v2").glob(r["run_id"] + "*"))
        for g in _gens(d):
            key = (r["seed"], g["origin"], r["workload"], r["rho"], r["deadline"], r["dynamic_f"], r["mix"],
                   r["misreport"])
            groups[key].add((r["arm"], r["experiment"], r["fault"], g["offered_sequence_hash"]))
    multi = {k: v for k, v in groups.items() if len({a for a, *_ in v}) > 1}
    bad = {k: v for k, v in multi.items() if len({h for *_, h in v}) > 1}
    return {"groups": len(multi), "disagree": len(bad), "examples": [list(k) for k in list(bad)[:3]]}


# ---------------------------------------------------------------------------- per-run summaries

PLAN_FIELDS = ("run_id", "experiment", "arm", "workload", "rho", "deadline", "dynamic_f", "mix", "fault", "misreport",
               "seed", "fault_at_s", "fault_s")
#: Plan fields only some stages carry: the run's kappa (E-P runs at kappa_bind) and its WAN round trip (E-R).
OPTIONAL_FIELDS = ("kappa", "wan_rtt_ms")
TERMS = ("exposure", "rule", "staleness")


def run_summary(plan: Mapping, run_dir) -> dict:
    """One row per run: the plan's factors, ``outcomes`` over the measurement window, the gate file's welfare
    terms (allocation welfare W_dep and its decomposition against W*(F)) and instrument counters."""
    run_dir = Path(run_dir)
    g = json.loads((run_dir / "gates.json").read_text())
    s, rep, w = g["summary"], g["report"], g["welfare"]
    row = {k: plan[k] for k in PLAN_FIELDS}
    row.update({k: plan.get(k) for k in OPTIONAL_FIELDS})
    row.update(dir=run_dir.name, **outcomes(request_table(run_dir)))
    row.update(gate_completion=g.get("completion"), gate_latency_ms_mean=g.get("latency_ms_mean"),
               w_f=w.get("w_f"), w_dep=w.get("w_dep"), **{t: w.get(t) for t in TERMS})
    for t in ("w_dep",) + TERMS:
        row[f"{t}_share"] = w[t] / w["w_f"] if w.get(t) is not None and w.get("w_f") else None
    # the common benchmark across arms: menus on the offered deadline (an upper bound in epochs with brackets)
    row.update(w_f_offered=w.get("w_f_offered"), w_delivered=w.get("w_delivered"),
               w_f_offered_brackets=g.get("w_f_offered_brackets"))
    for t in ("w_dep", "w_delivered"):
        row[f"{t}_offered_share"] = w[t] / w["w_f_offered"] if w.get(t) is not None and w.get("w_f_offered") else None
    row.update(v1=s.get("V-1"), v6=s.get("V-6"), replay_exempt=s.get("replay_exempt"),
               over_commit=(rep.get("G-c") or {}).get("over_commit"),
               prices_move=(g.get("prices") or {}).get("prices_move"),
               r5_share=(g.get("r5") or {}).get("share"), n_warnings=len(g.get("warnings", [])),
               **{f"queue_ms_{d}": v.get("queue_ms_mean") for d, v in (rep.get("wait_vs_service_ms") or {}).items()},
               **{f"service_ms_{d}": v.get("service_ms_mean") for d, v in (rep.get("wait_vs_service_ms") or {}).items()})
    row.update(route_audit(run_dir))
    return row


def _num(v):
    if v in ("", None):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def run_table(root, out: Path, plan: str = "campaign") -> list[dict]:
    """``run_summary`` of every row of the stage plan ``root/stages/<plan>.csv``, cached in ``out/runs.csv`` (the
    campaign) or ``out/runs-<plan>.csv``."""
    root = Path(root)
    path = out / ("runs.csv" if plan == "campaign" else f"runs-{plan}.csv")
    if not path.exists():
        rows = []
        for r in csv.DictReader((root / "stages" / f"{plan}.csv").open()):
            rows.append(run_summary(r, next((root / "v2").glob(r["run_id"] + "*"))))
        write_csv(path, rows)
    rows = read_csv(path)
    for r in rows:  # factor columns stay strings
        for k in ("run_id", "experiment", "arm", "workload", "deadline", "mix", "fault", "misreport", "dir"):
            r[k] = str(r[k])
        r["seed"] = int(r["seed"])
    return rows


# ---------------------------------------------------------------------------- statistics


def select(runs: Iterable[Mapping], **kw) -> list[Mapping]:
    return [r for r in runs if all(r[k] == v for k, v in kw.items())]


def by_seed(runs: Iterable[Mapping], metric: str, **kw) -> dict[int, float]:
    sel = select(runs, **kw)
    seeds = [r["seed"] for r in sel]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"{kw}: more than one run per seed")
    return {r["seed"]: r[metric] for r in sel if r[metric] is not None}


def paired(a: Mapping[int, float], b: Mapping[int, float], label: str = "") -> dict:
    """``analyze_v2.paired_contrast`` of a minus b on the seeds both have."""
    from scripts import analyze_v2 as av

    summ = {**{("a", "c", s): v for s, v in a.items()}, **{("b", "c", s): v for s, v in b.items()}}
    res = av.paired_contrast(summ, "a", "b", "c")
    mean_b = float(np.mean([b[s] for s in res["seeds"]]))
    return {"contrast": label, "n": res["n"], "mean_a": float(np.mean([a[s] for s in res["seeds"]])),
            "mean_b": mean_b, "mean_diff": res["mean_diff"], "ci_t_lo": res["ci_t"][0], "ci_t_hi": res["ci_t"][1],
            "hl": res["hl"], "ci_hl_lo": res["ci_hl"][0], "ci_hl_hi": res["ci_hl"][1],
            "pct_of_b": 100 * res["mean_diff"] / mean_b if mean_b else None,
            "d_z": res["d_z"], "p_t": res["p_t"], "p_wilcoxon": res["p_wilcoxon"]}


def with_holm(rows: list[dict]) -> list[dict]:
    from scripts import analyze_v2 as av

    adj = av.holm({i: r["p_wilcoxon"] for i, r in enumerate(rows)})
    return [{**r, "p_wilcoxon_holm": adj[i]} for i, r in enumerate(rows)]


def cell_stats(runs: Sequence[Mapping], metrics: Sequence[str], keys: Sequence[str]) -> list[dict]:
    """Per cell (``keys``): n seeds and, per metric, the mean over seeds and its t half-width at 95%."""
    from scipy import stats

    groups: dict = defaultdict(list)
    for r in runs:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for k, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        row = dict(zip(keys, k), n=len(rs))
        for m in metrics:
            v = np.array([r[m] for r in rs if isinstance(r.get(m), (int, float))], dtype=float)  # "n/a": missing
            row[m] = float(v.mean()) if len(v) else None
            row[f"{m}_hw"] = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) \
                if len(v) > 1 else None
        out.append(row)
    return out


# ---------------------------------------------------------------------------- experiments

OUTCOME = ("completion", "completion_of_admitted", "admitted_fraction", "realised_welfare", "latency_ms_mean",
           "latency_ms_p95", "decision_ms_mean", "priced_out_share", "non_origin_edge_fraction")
OFFERED = ("w_f_offered", "w_dep_offered_share", "w_delivered_offered_share", "w_f_offered_brackets")
DECOMP = ("w_f", "w_dep", "w_dep_share", "exposure_share", "rule_share", "staleness_share") + OFFERED
#: W1, W2 and W4 changes (measurement seconds) and offered rate as a multiple of lambda* (08b section 1.2).
SCHEDULES = {"W1": ([200.0, 400.0], lambda t: 0.6 if t < 200 or t >= 400 else 1.4),
             "W2": ([300.0], lambda t: 1.1), "W4": ([300.0], lambda t: 1.1)}


#: The posted rules whose mechanism measurements (exposure epochs, the broker-kill stale time) are reported: DEP and
#: the posted rule the paper reports, DEPR.
POSTED_ARMS = ("DEP", "DEPR")


def exposure_epochs(ea, root: Path, cache: Path) -> list[dict]:
    """Per posted arm and cell, the measured epochs by mix and binding class, those with positive exposure, and the
    exposure share of W*(F) in them."""
    acc = defaultdict(lambda: defaultdict(float))
    for r in ea:
        if r["arm"] not in POSTED_ARMS:
            continue
        for e in cached_epochs(root / "v2" / r["dir"], cache):
            if not 0 <= e["t"] < 600:
                continue
            k = (r["arm"], r["workload"], r["rho"], r["deadline"], e["mix"], e["binding"])
            acc[k]["epochs"] += 1
            acc[k]["w_f"] += e["w_f"]
            acc[k]["exposure"] += e["exposure"]
            acc[k]["positive"] += e["exposure"] > 1e-6
    return [{"arm": k[0], "workload": k[1], "rho": k[2], "deadline": k[3], "mix": k[4], "binding": k[5],
             "epochs": int(v["epochs"]), "epochs_exposure_positive": int(v["positive"]),
             "exposure_share": v["exposure"] / v["w_f"] if v["w_f"] else None}
            for k, v in sorted(acc.items(), key=lambda kv: tuple(map(str, kv[0])))]


def e_a(runs, root: Path, out: Path) -> dict:
    ea = select(runs, experiment="E-A")
    cells = cell_stats(ea, DECOMP + OUTCOME, ("arm", "workload", "rho", "deadline"))
    write_csv(out / "E-A_cells.csv", cells)
    cache = out / "epochs"
    write_csv(out / "E-A_epoch_classes.csv", exposure_epochs(ea, root, cache))
    seg_rows, v1 = [], defaultdict(lambda: [0, 0])
    for r in select(ea, arm="DEP"):
        eps = [e for e in cached_epochs(root / "v2" / r["dir"], cache) if 0 <= e["t"] < 600]
        for e in eps:
            if e["binding"] != "none":
                v1[(r["workload"], r["rho"], r["deadline"])][0] += 1
                v1[(r["workload"], r["rho"], r["deadline"])][1] += bool(e["v1_overcommit"])
        if r["workload"] in SCHEDULES:
            ch, rate = SCHEDULES[r["workload"]]
            for term in ("staleness", "rule", "exposure"):
                sh = segment_shares(eps, changes=ch, rate=rate, term=term)
                seg_rows.append({"workload": r["workload"], "deadline": r["deadline"], "seed": r["seed"],
                                 "term": term, **sh})
        else:  # W0: the same windows as W2 and W4 (second 300), for a stationary reference
            for term in ("staleness", "rule", "exposure"):
                sh = segment_shares(eps, changes=[300.0], rate=lambda t: 1.0, term=term)
                seg_rows.append({"workload": f"W0@{r['rho']:g}", "deadline": r["deadline"], "seed": r["seed"],
                                 "term": term, **sh})
    write_csv(out / "E-A_segments.csv", seg_rows)
    write_csv(out / "E-A_v1_overcommit.csv", [{"workload": k[0], "rho": k[1], "deadline": k[2], "binding_epochs": n,
                                               "v1_overcommit_epochs": m} for k, (n, m) in sorted(v1.items())])
    primary = []
    for w in ("W1", "W2", "W4"):
        for dl in ("tight", "relaxed"):
            s = [x for x in seg_rows if x["workload"] == w and x["deadline"] == dl and x["term"] == "staleness"]
            primary.append(paired({x["seed"]: x["transient"] for x in s}, {x["seed"]: x["stationary"] for x in s},
                                  f"S share, transient minus stationary at matched rate, DEP {w} {dl}"))
    for dl in ("tight", "relaxed"):
        primary.append(paired(by_seed(ea, "rule_share", arm="DEP", workload="W0", rho=1.3, deadline=dl),
                              by_seed(ea, "rule_share", arm="DEP", workload="W0", rho=0.8, deadline=dl),
                              f"R share, DEP W0 rho 1.3 minus rho 0.8 {dl}"))
    for dl in ("tight", "relaxed"):
        primary.append(paired(by_seed(ea, "realised_welfare", arm="DEP", workload="W0", rho=1.3, deadline=dl),
                              by_seed(ea, "realised_welfare", arm="B1", workload="W0", rho=1.3, deadline=dl),
                              f"realised welfare, DEP minus B1, W0 rho 1.3 {dl}"))
    primary = with_holm(primary)
    secondary = []
    for w, rho in (("W0", 0.8), ("W0", 1.3), ("W1", 1.0), ("W2", 1.1), ("W4", 1.1)):
        for dl in ("tight", "relaxed"):
            kw = dict(workload=w, rho=rho, deadline=dl)
            for a, b, m in (("DEP", "EXA", "w_dep"), ("DEP", "EXA", "w_dep_offered_share"),
                            ("DEP", "EXA", "w_delivered_offered_share"), ("DEP", "EXA", "realised_welfare"),
                            ("DEP", "B1", "realised_welfare"), ("DEP", "B1", "completion"),
                            ("DEP", "B1", "latency_ms_mean"), ("EXA", "B1", "realised_welfare"),
                            ("DEP", "EXA", "decision_ms_mean")):
                secondary.append(paired(by_seed(ea, m, arm=a, **kw), by_seed(ea, m, arm=b, **kw),
                                        f"{m}, {a} minus {b}, {w} rho {rho:g} {dl}"))
    write_csv(out / "E-A_contrasts.csv", primary + secondary)
    return {"primary": primary, "cells": cells}


def ablation_base(arm: str) -> str:
    """The arm an E-B ablation is measured against: DEPR-X and DEPF-X against their posted rule, the rest DEP."""
    return arm.split("-")[0] if arm.startswith(("DEPR-", "DEPF-")) else "DEP"


def e_b(runs, root: Path, out: Path) -> dict:
    """Each ablation against its base arm on the base's E-A cell and seeds (E-A tight, seeds 101-105): MKT0, FED0,
    LED0, GOV0, PX0 and SL2 against DEP, the DEPR-* ablations (DEPR-SPLIT0, DEPR-SL and the others) against DEPR. An
    ablation whose base has no runs in ``runs`` is skipped."""
    eb = select(runs, experiment="E-B")
    bases = {ablation_base(r["arm"]) for r in eb}
    ref = [r for r in select(runs, experiment="E-A", deadline="tight") if r["arm"] in bases]
    rows = eb + [r for r in ref if r["seed"] <= 105 and ((r["workload"], r["rho"]) in (("W0", 1.3), ("W1", 1.0)))]
    for r in rows:  # control-plane messages and bytes per offered request, from the traffic logs
        if "messages_per_request" not in r:
            r.update(traffic_per_request(root / "v2" / r["dir"], r["offered"]))
        if r["workload"] == "W1":  # PX0's high-rate segment, measurement seconds 200-400
            seg = outcomes([x for x in request_table(root / "v2" / r["dir"]) if 200 <= x["t"] < 400])
            r["realised_welfare_high"] = seg["realised_welfare"]
    write_csv(out / "E-B_runs.csv", rows)
    metrics = ("w_dep", "realised_welfare", "completion", "completion_of_admitted", "latency_ms_mean",
               "priced_out_share", "non_origin_edge_fraction", "over_commit", "v1", "v6", "residency_violations",
               "sovereign_admitted", "cross_edge", "messages_per_request", "bytes_per_request", "realised_welfare_high"
               ) + OFFERED
    cells = cell_stats(rows, metrics, ("arm", "workload", "rho"))
    write_csv(out / "E-B_cells.csv", cells)

    def contrast(arm, m):
        w = "W1" if arm.endswith("PX0") else "W0"
        a, b = by_seed(rows, m, arm=arm, workload=w), by_seed(rows, m, arm=ablation_base(arm), workload=w)
        return paired(a, b, f"{m}, {arm} minus {ablation_base(arm)}, {w}") if len(set(a) & set(b)) >= 2 else None

    ablations = sorted({r["arm"] for r in eb})
    primary = [c for arm in ablations if arm != "SL2"
               for c in [contrast(arm, "realised_welfare_high" if arm.endswith("PX0") else "realised_welfare")] if c]
    primary = with_holm(primary) if primary else primary
    secondary = [c for arm in ablations for m in ("w_dep", "realised_welfare", "completion", "latency_ms_mean",
                                                  "messages_per_request")
                 for c in [contrast(arm, m)] if c]
    write_csv(out / "E-B_contrasts.csv", primary + secondary)
    return {"primary": primary, "cells": cells}


def e_p(runs, root: Path, out: Path) -> dict:
    """E-P, the binding cells (kappa_bind): DEPR against DEP, B1 and EXA per rho, where the posted prices refuse."""
    ep = select(runs, experiment="E-P")
    write_csv(out / "E-P_runs.csv", ep)
    cells = cell_stats(ep, OUTCOME + ("w_dep", "priced_out_share") + OFFERED, ("arm", "rho"))
    write_csv(out / "E-P_cells.csv", cells)
    rhos = sorted({r["rho"] for r in ep})
    pair = lambda m, b, rho: paired(by_seed(ep, m, arm="DEPR", rho=rho), by_seed(ep, m, arm=b, rho=rho),  # noqa: E731
                                    f"{m}, DEPR minus {b}, rho {rho:g}")
    primary = with_holm([pair("realised_welfare", b, rho) for rho in rhos for b in ("DEP", "B1", "EXA")])
    secondary = [pair(m, b, rho) for rho in rhos for b in ("DEP", "B1", "EXA")
                 for m in ("w_delivered_offered_share", "completion", "priced_out_share", "latency_ms_mean")]
    write_csv(out / "E-P_contrasts.csv", primary + secondary)
    return {"primary": primary, "cells": cells}


def e_r(runs, root: Path, out: Path) -> dict:
    """E-R, the WAN round-trip sweep: DEPR minus EXA at each round trip, and how that gap moves from the shortest
    round trip to the longest (per seed, the gap at the longest minus the gap at the shortest)."""
    er = select(runs, experiment="E-R")
    write_csv(out / "E-R_runs.csv", er)
    cells = cell_stats(er, OUTCOME + ("w_dep",) + OFFERED, ("arm", "wan_rtt_ms"))
    write_csv(out / "E-R_cells.csv", cells)
    rtts = sorted({r["wan_rtt_ms"] for r in er})
    lo, hi = rtts[0], rtts[-1]

    def gap(m, x):
        a, b = by_seed(er, m, arm="DEPR", wan_rtt_ms=x), by_seed(er, m, arm="EXA", wan_rtt_ms=x)
        return {s: a[s] - b[s] for s in set(a) & set(b)}

    primary = [paired(by_seed(er, "realised_welfare", arm="DEPR", wan_rtt_ms=x),
                      by_seed(er, "realised_welfare", arm="EXA", wan_rtt_ms=x),
                      f"realised_welfare, DEPR minus EXA, RTT {x:g} ms") for x in rtts]
    primary.append(paired(gap("realised_welfare", hi), gap("realised_welfare", lo),
                          f"realised_welfare gap DEPR minus EXA, RTT {hi:g} minus {lo:g} ms"))
    primary = with_holm(primary)
    secondary = [paired(gap(m, hi), gap(m, lo), f"{m} gap DEPR minus EXA, RTT {hi:g} minus {lo:g} ms")
                 for m in ("w_delivered_offered_share", "completion")]
    secondary += [paired(by_seed(er, m, arm=a, wan_rtt_ms=hi), by_seed(er, m, arm=a, wan_rtt_ms=lo),
                         f"{m}, {a}, RTT {hi:g} minus {lo:g} ms")
                  for a in ("DEPR", "EXA") for m in ("realised_welfare", "w_delivered_offered_share", "completion",
                                                     "latency_ms_mean", "decision_ms_mean")]
    write_csv(out / "E-R_contrasts.csv", primary + secondary)
    return {"primary": primary, "cells": cells}


def traffic_per_request(run_dir, offered: float) -> dict:
    """Cross-domain control messages and bytes in the measured epochs per offered request
    (``analyze_v2.traffic_summary``; health probes excluded as there), and the mean consensus rounds per measured
    epoch (CBBA's logged ``control.rounds``, HBA's ``control.cbra_steps``; 0 for arms without consensus)."""
    from scripts import analyze_v2 as av

    t = av.traffic_summary(run_dir)
    ep = t["epochs"]
    return {"messages_per_request": sum(e["messages"] for e in ep) / offered if offered else None,
            "bytes_per_request": sum(e["bytes"] for e in ep) / offered if offered else None,
            "rounds_per_epoch": float(np.mean([e["rounds"] for e in ep])) if ep else None}


def e_c(runs, root: Path, out: Path) -> dict:
    ec = select(runs, experiment="E-C")
    ref = [r for r in select(runs, experiment="E-A", workload="W0", deadline="tight") if r["arm"] in ("DEP", "B1")]
    rows = ec + ref
    for r in rows:
        r.update(traffic_per_request(root / "v2" / r["dir"], r["offered"]))
    write_csv(out / "E-C_runs.csv", rows)
    metrics = OUTCOME + ("w_dep", "messages_per_request", "bytes_per_request", "rounds_per_epoch",
                         "residency_violations") + OFFERED
    cells = cell_stats(rows, metrics, ("arm", "rho"))
    write_csv(out / "E-C_cells.csv", cells)
    primary, secondary = [], []
    for rho in (0.8, 1.3):
        for x in ("CBBA", "HBA", "RR", "B1C"):
            primary.append(paired(by_seed(rows, "realised_welfare", arm="DEP", rho=rho),
                                  by_seed(rows, "realised_welfare", arm=x, rho=rho),
                                  f"realised welfare, DEP minus {x}, rho {rho:g}"))
            a, b = (by_seed(rows, "w_delivered_offered_share", arm=y, rho=rho) for y in ("DEP", x))
            if len(set(a) & set(b)) >= 2:  # the centralised B1C has no epoch log, so no W*(F) offered
                secondary.append(paired(a, b, f"w_delivered_offered_share, DEP minus {x}, rho {rho:g}"))
            for a in ("DEP", "B1"):
                for m in ("completion", "latency_ms_mean", "decision_ms_mean", "messages_per_request"):
                    secondary.append(paired(by_seed(rows, m, arm=a, rho=rho), by_seed(rows, m, arm=x, rho=rho),
                                            f"{m}, {a} minus {x}, rho {rho:g}"))
            secondary.append(paired(by_seed(rows, "realised_welfare", arm="B1", rho=rho),
                                    by_seed(rows, "realised_welfare", arm=x, rho=rho),
                                    f"realised welfare, B1 minus {x}, rho {rho:g}"))
    primary = with_holm(primary)
    write_csv(out / "E-C_contrasts.csv", primary + secondary)
    return {"primary": primary, "cells": cells}


def e_d(runs, root: Path, out: Path) -> dict:
    ed = select(runs, experiment="E-D")
    metrics = OUTCOME + ("admitted_minus_rejected_value", "queue_ms_E1", "queue_ms_E2", "queue_ms_C",
                         "service_ms_E1", "service_ms_E2", "service_ms_C", "prices_move")
    cells = cell_stats(ed, metrics, ("arm", "mix", "rho"))
    write_csv(out / "E-D_cells.csv", cells)
    primary = with_holm([paired(by_seed(ed, "realised_welfare", arm="DEP", mix="uniform", rho=1.5),
                                by_seed(ed, "realised_welfare", arm="MKT0", mix="uniform", rho=1.5),
                                "realised welfare, DEP minus MKT0, rho 1.5")])
    secondary = [paired(by_seed(ed, m, arm=a, mix=mix, rho=rho), by_seed(ed, m, arm=b, mix=mix, rho=rho),
                        f"{m}, {a} minus {b}, {mix} rho {rho:g}")
                 for rho in (1.0, 1.5, 3.0) for a, b in (("DEP", "MKT0"), ("DEP", "RR"), ("DEP", "B1"), ("B1", "RR"))
                 for mix in ("uniform",) for m in ("realised_welfare", "completion", "completion_of_admitted")]
    secondary += [paired(by_seed(ed, m, arm="DEP", mix="cqi_chain", rho=1.5),
                         by_seed(ed, m, arm="RR", mix="cqi_chain", rho=1.5), f"{m}, DEP minus RR, cqi_chain rho 1.5")
                  for m in ("realised_welfare", "completion", "completion_of_admitted")]
    seeds_ok = {rho: sum((r["admitted_minus_rejected_value"] or 0) > 0 for r in select(ed, arm="DEP", mix="uniform",
                                                                                         rho=rho))
                for rho in (1.0, 1.5, 3.0)}
    write_csv(out / "E-D_contrasts.csv", primary + secondary)
    return {"primary": primary, "cells": cells, "admitted_above_rejected_seeds": seeds_ok}


def e_e(runs, root: Path, out: Path) -> dict:
    ee = select(runs, experiment="E-E")
    per_run, bin_rows = [], []
    for r in ee:
        d = root / "v2" / r["dir"]
        reqs = request_table(d)
        t_m = t_measure(d)
        f = json.loads((d / "faults.json").read_text()) if (d / "faults.json").exists() else None
        t_f = f["t_start"] - t_m if f else 200.0
        heal = [e["t"] for e in (f or {}).get("events", []) if e.get("heal")]
        t_h = min(heal) - t_m if heal else (t_f + 200.0 if r["fault"] == "partition_e1_c" else t_f)
        b = bins(reqs)
        bin_rows += [{"arm": r["arm"], "fault": r["fault"], "seed": r["seed"], **x} for x in b]
        for o in ("E1", "E2"):
            bin_rows += [{"arm": r["arm"], "fault": r["fault"], "seed": r["seed"], "origin": o, **x}
                         for x in bins([q for q in reqs if q["origin"] == o])]
        win = lambda q, lo, hi: lo <= q["t"] < hi  # noqa: E731
        row = {"arm": r["arm"], "fault": r["fault"], "seed": r["seed"], "t_fault": t_f, "t_heal": t_h}
        for name, lo, hi in (("pre", 0.0, t_f), ("during", t_f, t_h), ("post", t_h, 600.0)):
            for o in ("all", "E1", "E2"):
                sel = [q for q in reqs if win(q, lo, hi) and (o == "all" or q["origin"] == o)]
                oc = outcomes(sel)
                row[f"completion_{name}_{o}"] = oc["completion"]
                row[f"admitted_{name}_{o}"] = oc["admitted_fraction"]
            sel = [q for q in reqs if win(q, lo, hi) and q["origin"] == "E1" and q["admitted"]]
            row[f"e1_cloud_via_e1_{name}"] = sum(q["route"].endswith("/E1/E1/cb") for q in sel) / max(hi - lo, 1e-9)
            row[f"e1_cloud_via_e2_{name}"] = sum(q["route"].endswith("/E1/E2/cb") for q in sel) / max(hi - lo, 1e-9)
        if r["fault"] != "none":
            row["recovery_s"] = recovery_s(bins(reqs, RECOVERY_BIN_S), t_fault=t_f, t_heal=t_h)
            for o in ("E1", "E2"):
                row[f"recovery_s_{o}"] = recovery_s(bins([q for q in reqs if q["origin"] == o], RECOVERY_BIN_S),
                                                    t_fault=t_f, t_heal=t_h)
        if r["fault"] == "partition_e1_c":
            row["e1_marks_c_stale_s"] = first_stale_s(d, peer="C", t_fault=f["t_start"], domain="E1")
        if r["fault"] == "broker_kill" and r["arm"] in POSTED_ARMS:  # from the confirmed kill, not the injector's start
            kill = next((e["t"] for e in f.get("events") or [] if "broker_kill" in e), f["t_start"])
            row["e1_marks_e2_stale_s"] = first_stale_s(d, peer="E2", t_fault=kill, domain="E1")
        row.update(v1=r["v1"], v6=r["v6"], replay_exempt=r["replay_exempt"], completion=r["completion"])
        per_run.append(row)
    write_csv(out / "E-E_runs.csv", per_run)
    write_csv(out / "E-E_bins.csv", bin_rows)
    keys = [k for k in dict.fromkeys(k for x in per_run for k in x) if k not in ("arm", "fault", "seed")]
    cells = cell_stats(per_run, keys, ("arm", "fault"))
    write_csv(out / "E-E_cells.csv", cells)
    return {"cells": cells}


def e_f(runs, root: Path, out: Path) -> dict:
    ef = select(runs, experiment="E-F")
    per_run = []
    for r in ef:
        d = root / "v2" / r["dir"]
        # split where the kills have completed (t_end, about 6 s after the injector starts); the fault-free control
        # at measurement second 200, where the kills fire (as E-E's)
        f = json.loads((d / "faults.json").read_text()) if r["fault"] != "none" else None
        pre, post = split(request_table(d), f["t_end"] if f else t_measure(d) + 200.0)
        per_run.append({"arm": r["arm"], "fault": r["fault"], "seed": r["seed"],
                        "kill_s": f["t_end"] - t_measure(d) if f else None, "stranded_failures": None,
                        **{f"pre_{k}": v for k, v in pre.items()}, **{f"post_{k}": v for k, v in post.items()}})
    write_csv(out / "E-F_runs.csv", per_run)
    metrics = [k for k in per_run[0] if k.startswith(("pre_", "post_"))]
    cells = cell_stats(per_run, metrics, ("arm", "fault"))
    write_csv(out / "E-F_cells.csv", cells)
    con = []
    for kill in ("kill_quarter", "kill_half"):
        for a, b in (("DEP", "B1"), ("DEP", "RR"), ("B1", "RR")):
            for m in ("post_completion_of_admitted", "post_completion", "post_realised_welfare",
                      "post_admitted_fraction"):
                con.append(paired(by_seed(per_run, m, arm=a, fault=kill), by_seed(per_run, m, arm=b, fault=kill),
                                  f"{m}, {a} minus {b}, {kill}"))
    write_csv(out / "E-F_contrasts.csv", con)
    return {"cells": cells, "contrasts": con}


#: E-G arms whose myopia and appended-step contrasts are reported: the posted rule the paper reports, DEP and EXA.
MYOPIA_ARMS = ("DEP", "DEPR", "EXA")


def gates_ok(run_dir) -> bool:
    """The run's gate verdict as its gates.json records it: no failure listed and ok set."""
    g = json.loads((Path(run_dir) / "gates.json").read_text())
    return bool(g.get("ok")) and not g.get("failures")


def e_g(runs, root: Path, out: Path) -> dict:
    eg = select(runs, experiment="E-G")
    per_run = []
    for r in eg:
        d = root / "v2" / r["dir"]
        tot = cached_hindsight(d, out / "epochs")
        frag, first = fragment_stats(d)
        per_run.append({"arm": r["arm"], "dynamic_f": r["dynamic_f"], "seed": r["seed"], "m_k": tot["m_k"],
                        "w_myo": tot["w_myo"], "m_k_share_of_w_myo": tot["m_k_share_of_w_myo"],
                        "w_hind_minus_w_dep": tot["w_hind_minus_w_dep"], "windows": tot["hindsight_windows"],
                        "replay_epochs_failed": tot["epochs_failed"], "gates_ok": gates_ok(d), **frag, **first,
                        "completion": r["completion"], "realised_welfare": r["realised_welfare"],
                        "w_dep": r["w_dep"], "exposure_share": r["exposure_share"], "rule_share": r["rule_share"],
                        "staleness_share": r["staleness_share"]})
    write_csv(out / "E-G_runs.csv", per_run)
    metrics = [k for k in per_run[0] if k not in ("arm", "dynamic_f", "seed", "gates_ok")]
    cells = cell_stats(per_run, metrics, ("arm", "dynamic_f"))
    write_csv(out / "E-G_cells.csv", cells)
    con = [paired(by_seed(per_run, "m_k_share_of_w_myo", arm=a, dynamic_f=0.3),
                  by_seed(per_run, "m_k_share_of_w_myo", arm=a, dynamic_f=0.1), f"M_K share of W_myo, f 0.3 minus 0.1, {a}")
           for a in MYOPIA_ARMS if select(per_run, arm=a)]
    con += [paired(by_seed(per_run, "frag_rejected_share", arm=a, dynamic_f=f),
                   by_seed(per_run, "first_rejected_share", arm=a, dynamic_f=f),
                   f"rejection share, appended minus first steps in the same epochs, {a} f {f:g}")
            for a in MYOPIA_ARMS if select(per_run, arm=a) for f in (0.1, 0.3)]
    write_csv(out / "E-G_contrasts.csv", con)
    return {"cells": cells, "contrasts": con}


def fragment_stats(run_dir) -> tuple[dict, dict]:
    """W5: appended steps (arrivals with a parent) against first steps arriving in the same epochs: count, admitted
    share, and rejected share (``frag_rejected_share``: any rejection; their price is fixed by the parent's route,
    so a rejection is a price or capacity refusal), plus the appended steps' completion delay from their arrival."""
    lines = list(epoch_lines(run_dir))
    t_m = t_measure(run_dir)
    dec = {d["req_id"]: d.get("route_id") for r in lines for d in r.get("decisions", [])}
    done = {e["req_id"]: (bool(e["success"]), float(e["t"])) for r in lines for e in r.get("segments", [])
            if e.get("event") == "complete"}
    arr, clearer = {}, any(r["domain"] == "exa" for r in lines)  # EXA: the clearer's line holds the bids
    for r in lines:
        if (r["domain"] == "exa") != clearer or r["t_tick"] is None or r["t_tick"] < t_m:
            continue
        for a in r.get("arrivals", []):
            arr.setdefault(a["req_id"], (r["epoch"], a))
    frag_epochs = {k for k, a in arr.values() if a.get("parent_id")}
    fr = [rid for rid, (k, a) in arr.items() if a.get("parent_id")]
    fi = [rid for rid, (k, a) in arr.items() if not a.get("parent_id") and k in frag_epochs]
    rej = lambda ids: sum(dec.get(i) is None for i in ids) / len(ids) if ids else None  # noqa: E731
    delay = [(done[i][1] - arr[i][1]["t_arrival"]) * 1000 for i in fr
             if done.get(i, (False,))[0] and arr[i][1].get("t_arrival")]
    revokes = sum(1 for r in lines for x in r.get("releases", []) if x.get("kind") == "revoke" and x["t"] >= t_m)
    return ({"fragments": len(fr), "frag_admitted_share": 1 - rej(fr) if fr else None, "frag_rejected_share": rej(fr),
             "frag_completed_share": sum(done.get(i, (False,))[0] for i in fr) / len(fr) if fr else None,
             "frag_delay_ms_mean": float(np.mean(delay)) if delay else None, "revokes": revokes},
            {"first_in_frag_epochs": len(fi), "first_rejected_share": rej(fi)})


def e_m(runs, root: Path, out: Path) -> dict:
    """Misreport gain per arm and mode (``analyze_v2.misreport_gain``) against the truthful E-A or E-C run of the
    same arm, load and seed."""
    from scripts import analyze_v2 as av

    em = select(runs, experiment="E-M")
    base = [r for r in runs if r["experiment"] in ("E-A", "E-C") and r["workload"] == "W0" and r["rho"] == 1.3
            and r["deadline"] == "tight" and r["arm"] in {x["arm"] for x in em} and r["seed"] <= 105]
    rows = [x for r in em + base for x in av.request_outcomes(root / "v2" / r["dir"])]
    gains = av.misreport_gain(rows)
    tab = with_holm([{"contrast": f"misreport gain, {arm}, {mode}", "arm": arm, "mode": mode, "n": g["n"],
                      "n_agents": g["n_agents"], "mean_diff": g["mean_diff"], "ci_t_lo": g["ci_t"][0],
                      "ci_t_hi": g["ci_t"][1], "hl": g["hl"], "ci_hl_lo": g["ci_hl"][0], "ci_hl_hi": g["ci_hl"][1],
                      "p_t": g["p_t"], "p_wilcoxon": g["p_wilcoxon"]} for (arm, mode), g in sorted(gains.items())])
    base_u = defaultdict(list)
    for x in rows:
        if x["misreporter"] and x["misreport"] == "none":
            base_u[x["arm"]].append(x["utility"])
    for t in tab:
        t["truthful_mean_utility"] = float(np.mean(base_u[t["arm"]])) if base_u[t["arm"]] else None
    write_csv(out / "E-M_gain.csv", tab)
    return {"gain": tab}


# ---------------------------------------------------------------------------- driver


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the fetched stage directory (stages/ and v2/)")
    ap.add_argument("--plan", default="campaign", help="the stage plan, stages/<plan>.csv (campaign, binding, ...)")
    ap.add_argument("--also", nargs=2, action="append", default=[], metavar=("ROOT", "PLAN"),
                    help="another stage's runs to pool (e.g. the extension's E-B ablations with DEPR's E-A runs)")
    ap.add_argument("--only", nargs="*", default=None, help="integrity, E-A, E-B, ..., E-P, E-R (default: all)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = root / "analysis"
    want = lambda k: a.only is None or k in a.only  # noqa: E731
    if want("integrity") and a.plan == "campaign":
        rows, counts = integrity(root, json.loads((out / "deliveries.json").read_text()))
        write_csv(out / "integrity.csv", rows)
        counts["v9"] = hash_agreement(root)
        (out / "integrity.json").write_text(json.dumps(counts, indent=1))
        print(json.dumps(counts))
    runs = run_table(root, out, a.plan)
    for other, plan in a.also:
        runs += run_table(other, Path(other) / "analysis", plan)
    present = {r["experiment"] for r in runs}
    for name, fn in (("E-A", e_a), ("E-B", e_b), ("E-C", e_c), ("E-D", e_d), ("E-E", e_e), ("E-F", e_f),
                     ("E-G", e_g), ("E-M", e_m), ("E-P", e_p), ("E-R", e_r)):
        if want(name) and name in present:
            res = fn(runs, root, out)
            for c in res.get("primary", []):
                print(f"{name} {c['contrast']}: n {c['n']} diff {c['mean_diff']:.4g} "
                      f"[{c['ci_t_lo']:.4g}, {c['ci_t_hi']:.4g}] p_W {c['p_wilcoxon']:.3g} "
                      f"holm {c['p_wilcoxon_holm']:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
