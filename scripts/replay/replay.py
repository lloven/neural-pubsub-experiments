"""Replay of a logged run (V8; 08b section 3; 15 section 3.4).

Epoch logs are merged by epoch index across the domain lines and the clearer's
``exa`` line. Per epoch, on the tick snapshot:

- W*(F): the true realisable region, a binary program: one menu route or none
  per arrival, every model stage of the route on a VM of its domain, per-VM
  thread-seconds within the tick residual C_v - O_v (in-flight load included;
  16 section 3 item 1). A time cap returns the LP bound as an upper bracket.
- W*(P): the exposed region, ``exact.solve_welfare`` on the logged counts.
- W*(P) at the exact inner count: the cloud count recomputed offline with no
  time or mix budget where the deployment logged a fallback, which splits
  exposure into P1's inner-exposure cost and the deployment's certification
  shortfall (12-PLAN V4 ruling (2)).
- W_post: the posted rule replayed with fresh prices (every host's tick
  prices) in the logged arrival order, choose then reserve against the epoch
  budget, as ``DomainHost.admit`` runs it; W_dep: what the arm admitted. The
  rule is the run's own, read from the epoch lines' ``ALLOCATOR`` flag: DEPR's
  random fit (its draw seeded by the request, so the re-run is the live
  decision on the same state), DEPF's first fit, else DEP's price-routed rule
  (DEP, an arm without a posted rule, a line from before the flag was logged).

Identity: W*(F) - W_dep = exposure + rule + staleness, exposure = inner +
certification. An EXA epoch has no posted rule: W_post is set to W_EXA, so its
rule term is W*(P) - W_EXA (zero under V-1) and its staleness is zero.

Staleness is split by price age: each request's share of W_post - W_dep
is binned by the logged ``price_age_ms`` of its decision.

v1 over-commitment (a disclosure measurement for the v1 defect rows): per
epoch, admit arrivals in arrival order (each on its first menu route, origin
edge first, that fits) while every domain's total seconds stay within v1's
integrator scalar on the tick residuals; the epoch is flagged if that set
does not pack on the residuals.

Gates (instrument checks, reported per epoch, never findings): V-1 W_dep <=
W*(P) <= W*(F), W_post <= W*(P), W*(P) <= W*(P exact) <= W*(F), W_EXA =
W*(P) on each EXA clearing's snapshot (EXA-I clears several times per tag: there per clearing, on its logged
counts, and the pooled tag keeps the inequalities), greedy with a flow test equals the LP; V-2
the epoch's leaf family laminar and the LP vertex integral; V-6 per-block
admissions within the count, the admitted mix packs on the tick residuals,
logged counts within the exact count.

W*(F) offered (``w_f_offered``, outside the identity): one optimum per seed, common to every arm. With the
generators' logs (``gen-*.jsonl`` request rows carrying the request), its instance per epoch is the requests
OFFERED in that epoch (by offer time on the epoch clock), at their TRUE value and deadline (E-M logs the reported
ones at the brokers), whichever arm logged them (EXA logs its bids at the clearing epoch, a dead broker none);
menus are rebuilt on the default (federated, governed) menu over every domain of the run, a domain silent in the
epoch taking its nearest line's estimates; capacity is the full C_v. Totals carry ``w_f_offered_by_epoch``, every
offered epoch included. Without request rows (older runs, in-process fixtures): the epoch's logged arrivals at their
offered deadline (``deadline_orig_ms`` when logged, else ``deadline_ms``) over the domains that ticked. A W5
fragment arises at run time and keeps its logged menu. A batched arm (EXA, CBBA, HBA) logs the deadline left at
its clearing and builds its menus on it, and every arm's residual carries its own in-flight load, so W*(F) is not
a common benchmark across arms; W*(F) offered is.

A W*(F) solve that hits the time cap returns the LP bound (a bracket) and logs ``w_f_gap`` / ``w_f_offered_gap``:
the LP bound minus the best integral solution found (the empty allocation at worst).

SL2 (12-PLAN ruling 3): an SL2 epoch (stage items, no counts) replays W*(F) only, on the route-level menus
rebuilt from the logged arrivals on the tick snapshot (the region every arm is measured against), and the
realised comparison W*(F) - W_SL2, which may be negative (stage placement is outside the proved region).
W*(P), its exact count, W_post and the exposure, certification, rule and staleness terms are not applicable
(None per epoch, "n/a" in the totals); the route-level gates are not run; results keep
``outside_proved_region``.

Centralised arms (12-PLAN ruling 3 after 5ef0bf5): an epoch whose lines carry ``control["arm"]`` in
``CENTRAL_ARMS`` replays W*(F) on its logged route-level menus and tick snapshot, without the outside-region
label. B1-v2 and rr-global are gated: W_dep <= W*(F) (V-1), admissions on the logged menu and their mix packing
on the tick residuals (V-6). B1-continuous reuses capacity within the epoch, so it is compared on realised
welfare only: its W*(F) is None per epoch and "n/a" in the totals. W*(P) and every term against it are "n/a".

Epoch-myopia (E-G, ``--hindsight-k K``): M_K = W_hind - W_myo, its share of W_myo and W_hind - W_dep over
K-epoch windows of the measured epochs, outside the identity (``scripts.replay.hindsight``; planning/16 section 3 item 2).

Usage: ``python -m scripts.replay.replay RUN_DIR [--tokens-per-demand X] [--hindsight-k K]``; the run
manifest supplies tokens_per_demand and the service-curve sha256, the flag only overrides.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.broker.route_dispatch import segments
from pathlib import Path

from src.market import exact
from src.market.ablation import Flags
from src.market.allocators import EpochView, PostedAllocator, PostedFirstFitAllocator, PostedRandomFitAllocator
from src.market.export import cloud_count, stage_key
from src.market.routes import TEMPLATES, Route, admissible_routes, is_laminar, load_topology, stage_class
from src.measurement.epoch_log import Arrival, EpochRecord, MenuEntry, read_manifest, read_run
from scripts.replay.v1_integrator import composite_capacity

TOL = 1e-6
TOPOLOGY = Path(__file__).resolve().parents[2] / "deploy" / "topology.yaml"


@dataclass(frozen=True)
class Epoch:
    epoch: int
    hosts: dict[str, EpochRecord]  # domain lines
    exa: EpochRecord | None = None  # the clearer's line, if this epoch was cleared by EXA; EXA-I: pooled by tag
    clearings: tuple[EpochRecord, ...] = ()  # the tag's exa lines in sub order (one per clearing; (exa,) without I)


def _pooled(lines: Sequence[EpochRecord]) -> EpochRecord:
    """One record for a tag's clearings: arrivals and decisions in clearing order, the rest from the first (sub 0)."""
    if len(lines) == 1:
        return lines[0]
    return dataclasses.replace(lines[0], arrivals=[a for x in lines for a in x.arrivals],
                               decisions=[d for x in lines for d in x.decisions])


def load_epochs(run_dir) -> list[Epoch]:
    """Lines merged by epoch (the tag). EXA-I writes one exa line per clearing: several per tag, one per sub."""
    by: dict[int, dict[str, EpochRecord]] = defaultdict(dict)
    exa: dict[int, dict[int, EpochRecord]] = defaultdict(dict)
    for r in read_run(run_dir):
        if r.domain == "exa":
            j = r.sub or 0
            if j in exa[r.epoch]:
                raise ValueError(f"two exa lines for epoch {r.epoch} sub {j}")
            exa[r.epoch][j] = r
            by.setdefault(r.epoch, {})  # the tag exists even with no host line
            continue
        if r.domain in by[r.epoch]:
            raise ValueError(f"two {r.domain} lines for epoch {r.epoch}")
        by[r.epoch][r.domain] = r
    out = []
    for k, hosts in sorted(by.items()):
        cs = tuple(x for _, x in sorted(exa.get(k, {}).items()))
        out.append(Epoch(k, hosts, _pooled(cs) if cs else None, cs))
    return out


def clearing_instances(ep: Epoch) -> list[tuple[EpochRecord, list[Arrival], dict]]:
    """(line, arrivals, counts) per EXA clearing of the tag: the line's own arrivals and the counts it cleared
    against (its ``export``); a line without export (older runs) uses the host lines' counts at its ready set."""
    out = []
    for c in ep.clearings or ((ep.exa,) if ep.exa else ()):  # an Epoch built by hand may list no clearings
        ready = set(c.ready) if c.ready is not None else set(ep.hosts)
        counts = dict(c.export) if c.export else {b: (n if d in ready else 0) for d, h in ep.hosts.items()
                                                    for b, n in h.export.items()}
        out.append((c, list(c.arrivals), counts))
    return out


def route_of(m: MenuEntry) -> Route:
    template, origin, edge, kind = m.route_id.split("/")
    return Route(template, origin, edge, kind, tuple(m.blocks))


def route_stages(route: Route, arrival: Arrival) -> dict[str, list]:
    """Model stages per market domain on the route; a fragment's come from its logged stage list."""
    if route.kind == "frag":
        ss = [s for s in arrival.stages if stage_class(s) == "model"]
        return {route.domains[0]: ss} if ss else {}
    dag = TEMPLATES[arrival.template]()
    out = {}
    for dom, ids in segments(dag, route):
        ss = [s for s in map(dag.get_stage, ids) if stage_class(s) == "model"]
        if dom != "local" and ss:
            out[dom] = ss
    return out


def route_recipes(route: Route, arrival: Arrival, tpd: float) -> dict[str, Counter]:
    """Model-stage recipe per market domain on the route."""
    return {d: Counter(stage_key(s, tpd) for s in ss) for d, ss in route_stages(route, arrival).items()}


# ---------------------------------------------------------------- W*(F)


def w_star_f(arrivals: Sequence[Arrival], hosts: Mapping[str, EpochRecord], tpd: float,
             fixed: Mapping[str, str | None] | None = None, time_limit_s: float | None = None):
    """(value, bracket, solve_s, gap); value None if ``fixed`` (req_id -> route_id) does not pack. A time cap returns
    the LP bound (bracket True) and its gap to the best integral solution found; gap is None otherwise."""
    cols = [(a, route_of(m)) for a in arrivals for m in a.menu if all(b[0] in hosts for b in m.blocks)]
    vms = [(d, v) for d in sorted(hosts) for v in sorted(hosts[d].capacity_s)]
    vm_row = {dv: i for i, dv in enumerate(vms)}
    reqs = {a.req_id: i for i, a in enumerate(arrivals)}
    ys = []  # (col j, vm, key, n)
    for j, (a, r) in enumerate(cols):
        for dom, rec in route_recipes(r, a, tpd).items():
            for k, n in rec.items():
                ys.extend((j, (dom, v), k, n) for v in sorted(hosts[dom].capacity_s))
    nx, ny = len(cols), len(ys)
    links = sorted({(j, vm[0], k) for j, vm, k, _ in ys})
    link_row = {x: i for i, x in enumerate(links)}
    A_req, A_link, A_vm = np.zeros((len(reqs), nx + ny)), np.zeros((len(links), nx + ny)), np.zeros((len(vms), nx + ny))
    for j, (a, _) in enumerate(cols):
        A_req[reqs[a.req_id], j] = 1.0
    ub_y = []
    for t, (j, (dom, v), k, n) in enumerate(ys):
        A_link[link_row[(j, dom, k)], nx + t] = 1.0
        A_link[link_row[(j, dom, k)], j] = -n  # sum over the domain's VMs of y = n x
        A_vm[vm_row[(dom, v)], nx + t] = hosts[dom].service_s[v][k]
        ub_y.append(n)
    res_v = [max(0.0, hosts[d].residuals_s[v]) + 1e-9 for d, v in vms]
    lo, hi = np.zeros(nx + ny), np.array([1.0] * nx + ub_y)
    if fixed is not None:
        for j, (a, r) in enumerate(cols):
            lo[j] = hi[j] = float(fixed.get(a.req_id) == "/".join(r.key))
        if any(rid is not None and not any(a.req_id == q and "/".join(r.key) == rid for a, r in cols)
               for q, rid in fixed.items()):
            return None, False, 0.0, None
    c = np.concatenate([-np.array([a.value for a, _ in cols]), np.zeros(ny)])
    cons = [LinearConstraint(A_req, -np.inf, 1.0), LinearConstraint(A_link, 0.0, 0.0),
            LinearConstraint(A_vm, -np.inf, res_v)]
    if nx == 0:
        return 0.0, False, 0.0, None
    t0 = time.perf_counter()
    opts = {} if time_limit_s is None else {"time_limit": time_limit_s}
    out = milp(c, constraints=cons, integrality=np.ones(nx + ny), bounds=Bounds(lo, hi), options=opts)
    if out.status == 0:
        return -float(out.fun), False, time.perf_counter() - t0, None
    if out.status == 2:
        return None, False, time.perf_counter() - t0, None
    if out.status == 1:  # time cap: the LP relaxation bounds W*(F) from above
        lp = milp(c, constraints=cons, integrality=np.zeros(nx + ny), bounds=Bounds(lo, hi))
        best = 0.0 if out.fun is None or fixed is not None else -float(out.fun)  # the empty allocation is feasible
        return -float(lp.fun), True, time.perf_counter() - t0, -float(lp.fun) - best
    raise RuntimeError(f"W*(F) milp failed: {out.message}")


def offered_arrivals(ep: Epoch, arrivals: Sequence[Arrival], tpd: float, topology, flags: Flags | None = None
                     ) -> list[Arrival]:
    """The arrivals at their offered deadline, menus rebuilt on the tick estimates over the domains with a line
    (as ``replay_sl2_epoch``), on ``flags``' menu (default: the run's). A fragment keeps its logged menu (its one
    route is its parent's)."""
    flags = flags or Flags.from_env(next(iter(ep.hosts.values())).flags)
    view = _view(ep, {}, tpd)
    ticked = set(ep.hosts)  # a domain that skipped this tick has no line and no capacity in the epoch
    out = []
    for a in arrivals:
        if a.stages is not None or a.parent_id is not None:  # ponytail: a fragment's menu stays the logged one
            out.append(a)
            continue
        a = dataclasses.replace(a, deadline_ms=a.deadline_ms if a.deadline_orig_ms is None else a.deadline_orig_ms)
        rs = [r for r in admissible_routes(a, topology, gov0=flags.gov0, fed0=flags.fed0) if set(r.domains) <= ticked]
        out.append(dataclasses.replace(a, menu=[MenuEntry("/".join(r.key), r.blocks) for r in view.menu(a, rs)]))
    return out


def w_star_f_offered(ep: Epoch, arrivals: Sequence[Arrival], tpd: float, topology,
                     time_limit_s: float | None = None, flags: Flags | None = None) -> tuple[float, bool, float | None]:
    """(W*(F) offered, bracket, gap): W*(F) on the offered-deadline menus and the full capacity C_v."""
    full = {d: dataclasses.replace(h, residuals_s=dict(h.capacity_s)) for d, h in ep.hosts.items()}
    wf, bracket, _, gap = w_star_f(offered_arrivals(ep, arrivals, tpd, topology, flags), full, tpd,
                                   time_limit_s=time_limit_s)
    return wf, bracket, gap


def offered_log(run_dir) -> dict[int, list[Arrival]] | None:
    """Epoch -> the requests offered in it, from the generators' request rows: offer time on the epoch clock, the
    TRUE value and deadline, no menu. None if a generator log is missing or predates the request fields."""
    run_dir = Path(run_dir)
    gens = [json.loads(p.read_text()) for p in sorted(run_dir.glob("gen-*.json"))]
    rows = [r for p in sorted(run_dir.glob("gen-*.jsonl")) for r in map(json.loads, p.read_text().splitlines())
            if r.get("kind") == "request"]
    if not gens or not rows or any("template" not in r or "true_value" not in r for r in rows):
        return None
    t0, dt = gens[0]["epoch_t0"], gens[0]["epoch_s"]
    out: dict[int, list[Arrival]] = defaultdict(list)
    for r in rows:
        out[math.floor((r["t_offered"] - t0) / dt + 1e-9)].append(Arrival(
            r["req_id"], r["agent_id"], r["template"], r["origin"], r["true_value"], r["true_deadline_ms"],
            r["sovereign"], [], t_arrival=r["t_offered"]))
    return dict(out)


def common_offered(epochs: Sequence[Epoch], offered: Mapping[int, list[Arrival]], tpd: float, topology,
                   time_limit_s: float | None = None) -> dict[int, tuple[float, bool, float | None]]:
    """Epoch -> (W*(F) offered, bracket, gap) on the offered requests (``offered_log``) plus the W5 fragments the
    run logged in the epoch, over every domain with a line in the run: a domain silent in the epoch takes its
    nearest line (the last before, else the first after), so the instance is common to every arm of a seed."""
    lines: dict[str, list[tuple[int, EpochRecord]]] = defaultdict(list)
    for e in epochs:
        for d, h in e.hosts.items():
            lines[d].append((e.epoch, h))
    by = {e.epoch: e for e in epochs}
    out = {}
    for k in sorted(offered):
        hosts = {d: (by[k].hosts[d] if k in by and d in by[k].hosts
                     else next((h for j, h in reversed(ls) if j <= k), ls[0][1])) for d, ls in lines.items()}
        ep = Epoch(k, hosts)
        frags = {}
        if k in by:
            for line in (*by[k].hosts.values(), *by[k].clearings):
                frags.update({a.req_id: a for a in line.arrivals if a.stages is not None or a.parent_id is not None})
        out[k] = w_star_f_offered(ep, [*offered[k], *frags.values()], tpd, topology, time_limit_s, Flags())
    return out


# ---------------------------------------------------------------- W*(P)


def _bids(arrivals: Sequence[Arrival]) -> list[exact.Bid]:
    return [exact.Bid(a.req_id, a.agent_id, a.value, tuple(route_of(m) for m in a.menu)) for a in arrivals]


def greedy_flow(bids: Sequence[exact.Bid], counts: Mapping) -> float:
    """Highest value first, kept iff the kept set still fits the counts (flow test via the unit-value LP)."""
    kept: list[exact.Bid] = []
    for b in sorted(bids, key=lambda b: -b.value):
        trial = kept + [b]
        unit = [exact.Bid(x.req_id, x.agent_id, 1.0, x.routes) for x in trial]
        if exact.solve_welfare(unit, counts).welfare >= len(trial) - 0.5:
            kept = trial
    return sum(b.value for b in kept)


def exact_counts(hosts: Mapping[str, EpochRecord]) -> dict:
    """The logged counts with every fallback block replaced by its exact inner count (no time or mix budget)."""
    out = {}
    for d, h in hosts.items():
        for b, n in h.export.items():
            if h.export_exact.get(b, True):
                out[b] = n
            else:  # only a cloud count can fall back; edge counts are closed forms
                out[b] = cloud_count(h.residuals_s, h.recipes.get(b, []), h.service_s, max_mixes=math.inf)
    return out


# ---------------------------------------------------------------- W_post


def _view(ep: Epoch, counts: Mapping, tpd: float) -> EpochView:
    prices = {b: p for h in ep.hosts.values() for b, p in h.prices.items()}
    table = {}
    for d, h in ep.hosts.items():  # a pooled domain's s-hat is its faster VM's (as EpochView.snapshot)
        keys = set().union(*h.service_s.values()) if h.service_s else set()
        table[d] = {k: min(t[k] for t in h.service_s.values() if k in t) for k in keys}
    rtt = {frozenset({d, p}): ms / 1000 for d, h in ep.hosts.items() for p, ms in h.rtt_min_ms.items()}
    return EpochView(ep.epoch, dict(counts), prices, table, rtt, tpd)


def _arrival_order(arrivals: Sequence[Arrival]) -> list[Arrival]:
    return sorted(arrivals, key=lambda a: math.inf if a.t_arrival is None else a.t_arrival)


def posted_rule(ep: Epoch):
    """The run's posted rule, from its epoch lines' flags (as ``DomainHost.admit`` picks it); DEP's otherwise."""
    flags = Flags.from_env(next(iter(ep.hosts.values())).flags)
    return (PostedRandomFitAllocator() if flags.depr else PostedFirstFitAllocator() if flags.depf
            else PostedAllocator())


def room_seen(ep: Epoch) -> str:
    """What the run's ingress read in its room test: "live" (its own blocks' current budget, a peer's last Export less
    its own admissions onto it) or "tick" (the tick counts; runs whose logs carry no ROOM predate the switch)."""
    return next(iter(ep.hosts.values())).flags.get("ROOM") or "tick"


def w_post(ep: Epoch, arrivals: Sequence[Arrival], counts: Mapping, tpd: float, sees: str = "current") -> tuple[float, set]:
    """(welfare, admitted req ids) of the run's posted rule with every domain's tick prices, admitting against one shared
    budget per block in arrival order. ``sees`` is the counts the rule chooses on: "current" the shared budget left
    (W_post), "live" its origin's blocks current and a peer's tick count less its own ingress's admissions onto it,
    "tick" the tick counts."""
    view, budget, rule, won, mine = _view(ep, counts, tpd), dict(counts), posted_rule(ep), set(), defaultdict(Counter)
    for a in _arrival_order(arrivals):
        seen = (budget if sees == "current" else counts if sees == "tick"
                else {b: budget[b] if b[0] == a.origin else n - mine[a.origin][b] for b, n in counts.items()})
        v = dataclasses.replace(view, counts=dict(seen))
        while (r := rule.choose(a, [route_of(m) for m in a.menu], v)[0]) is not None:
            refused = next((b for b in r.blocks if budget.get(b, 0) <= 0), None)
            if refused is None:
                for b in r.blocks:
                    budget[b] -= 1
                    mine[a.origin][b] += 1
                won.add(a.req_id)
                break
            if sees != "live":  # the tick rule rejects on a refusal; "current" never meets one
                break
            v.counts[refused] = 0  # as the live ingress: the refused block leaves its view and it chooses again
    return sum(a.value for a in arrivals if a.req_id in won), won


AGE_BINS_MS = (100.0, 500.0, 1000.0, 2000.0)


def age_bin(age_ms: float | None) -> str:
    if age_ms is None:
        return "unknown"
    lo = 0.0
    for hi in AGE_BINS_MS:
        if age_ms < hi:
            return f"{lo:g}-{hi:g}"
        lo = hi
    return f"{lo:g}+"


# ---------------------------------------------------------------- v1 over-commitment


def v1_admitted(arrivals: Sequence[Arrival], hosts: Mapping[str, EpochRecord], tpd: float) -> dict[str, str]:
    """req_id -> route_id admitted in arrival order while each domain's seconds stay within v1's scalar."""
    s_hat = {d: {k: min(t[k] for t in h.service_s.values() if k in t) for k in set().union(*h.service_s.values())}
             for d, h in hosts.items() if h.service_s}
    used: dict[str, float] = defaultdict(float)
    out = {}
    for a in _arrival_order(arrivals):
        menu = sorted((m for m in a.menu if all(b[0] in s_hat for b in m.blocks)),
                      key=lambda m: route_of(m).edge != a.origin)  # v1 tried the local domain first
        for m in menu:
            rec = route_recipes(route_of(m), a, tpd)
            secs = {d: sum(n * s_hat[d][k] for k, n in r.items()) for d, r in rec.items()}
            if all(used[d] + x <= composite_capacity(list(hosts[d].residuals_s.values()), list(rec[d])) + TOL
                   for d, x in secs.items()):
                for d, x in secs.items():
                    used[d] += x
                out[a.req_id] = m.route_id
                break
    return out


# ---------------------------------------------------------------- per epoch


@dataclass
class EpochResult:
    epoch: int
    arm: str  # "DEP" or "EXA"
    w_f: float
    w_p: float
    w_p_exact: float
    w_post: float
    w_dep: float
    export_exact: bool  # every logged count exact
    w_f_bracket: bool = False  # W*(F) hit the time cap: LP upper bracket
    w_f_solve_s: float = 0.0
    failures: list[str] = field(default_factory=list)
    staleness_by_age: dict[str, float] = field(default_factory=dict)  # price-age bin -> share of W_post_seen - W_dep
    v1_overcommit: bool = False  # v1's scalar admits a set that does not pack

    outside_proved_region: bool = False  # SL2: W*(P) and the terms below are None (not applicable)
    w_f_offered: float | None = None  # W*(F) at the offered deadline on C_v (outside the identity)
    w_f_offered_bracket: bool = False
    w_f_gap: float | None = None  # bracketed W*(F): LP bound minus the best integral solution found
    w_f_offered_gap: float | None = None
    w_post_seen: float | None = None  # the posted rule choosing on the counts the run's ingress saw (room_seen)

    exposure = property(lambda s: _minus(s.w_f, s.w_p))
    inner = property(lambda s: _minus(s.w_f, s.w_p_exact))
    certification = property(lambda s: _minus(s.w_p_exact, s.w_p))
    rule = property(lambda s: _minus(s.w_p, s.w_post))
    staleness = property(lambda s: _minus(s.w_post, s.w_dep))
    stale_counts = property(lambda s: _minus(s.w_post, s.w_post_seen))  # admissions the ingress could not see
    stale_prices = property(lambda s: _minus(s.w_post_seen, s.w_dep))  # prices as of each peer's Export, timing


def _minus(a, b):
    return None if a is None or b is None else a - b


CENTRAL_ARMS = ("b1_v2", "rr_global", "b1_continuous")


def central_arm(ep: Epoch) -> str | None:
    return next((h.control["arm"] for h in ep.hosts.values() if h.control.get("arm") in CENTRAL_ARMS), None)


def is_central(ep: Epoch) -> bool:
    return central_arm(ep) is not None


def replay_central_epoch(ep: Epoch, tpd: float, time_limit_s: float | None = None, topology=None,
                         offered: bool = True) -> EpochResult:
    arm = central_arm(ep)
    arrivals = [a for h in ep.hosts.values() for a in h.arrivals]
    value = {a.req_id: a.value for a in arrivals}
    admitted = {d.req_id: d.route_id for h in ep.hosts.values() for d in h.decisions if d.route_id is not None}
    wdep = sum(value[r] for r in admitted)
    if arm == "b1_continuous":  # within-epoch reuse: never measured against the per-epoch W*(F)
        return EpochResult(ep.epoch, arm, None, None, None, None, wdep, True)
    wf, bracket, solve_s, gap = w_star_f(arrivals, ep.hosts, tpd, time_limit_s=time_limit_s)
    res = EpochResult(ep.epoch, arm, wf, None, None, None, wdep, True, bracket, solve_s, w_f_gap=gap)
    if offered:
        res.w_f_offered, res.w_f_offered_bracket, res.w_f_offered_gap = w_star_f_offered(
            ep, arrivals, tpd, topology or load_topology(TOPOLOGY), time_limit_s)
    if wdep > wf + TOL:
        res.failures.append(f"V-1 W_dep {wdep:.6g} > W*(F) {wf:.6g}")
    menus = {(a.req_id, m.route_id) for a in arrivals for m in a.menu}
    off = sorted(q for q, r in admitted.items() if (q, r) not in menus)
    if off:
        res.failures.append(f"V-6 admitted off the logged menu: {off}")
    elif admitted and w_star_f(arrivals, ep.hosts, tpd, fixed=admitted)[0] is None:
        res.failures.append("V-6 admitted mix does not pack on the tick residuals")
    return res


def is_sl2(ep: Epoch) -> bool:
    return any(h.outside_proved_region for h in ep.hosts.values())


def replay_sl2_epoch(ep: Epoch, tpd: float, topology, time_limit_s: float | None = None,
                     offered: bool = True) -> EpochResult:
    """W*(F) on the route-level menus of the logged arrivals (deadline-feasible on the tick snapshot) and W_SL2."""
    flags = Flags.from_env(next(iter(ep.hosts.values())).flags)
    view = _view(ep, {}, tpd)  # ponytail: default light/device s per demand, as the deployment's defaults
    ticked = set(ep.hosts)  # a domain that skipped this tick has no line and no capacity in the epoch
    logged = [a for h in ep.hosts.values() for a in h.arrivals]
    arrivals = [dataclasses.replace(a, menu=[MenuEntry("/".join(r.key), r.blocks) for r in view.menu(
        a, [r for r in admissible_routes(a, topology, gov0=flags.gov0, fed0=flags.fed0) if set(r.domains) <= ticked])])
                for a in logged]
    value = {a.req_id: a.value for a in arrivals}
    wdep = sum(value[d.req_id] for h in ep.hosts.values() for d in h.decisions if d.route_id is not None)
    wf, bracket, solve_s, gap = w_star_f(arrivals, ep.hosts, tpd, time_limit_s=time_limit_s)
    res = EpochResult(ep.epoch, "SL2", wf, None, None, None, wdep, True, bracket, solve_s, outside_proved_region=True,
                      w_f_gap=gap)
    if offered:
        res.w_f_offered, res.w_f_offered_bracket, res.w_f_offered_gap = w_star_f_offered(ep, logged, tpd, topology,
                                                                                         time_limit_s)
    return res


def bids_and_counts(ep: Epoch) -> tuple[list[Arrival], dict]:
    """The epoch's W*(P) instance: its arrivals (the clearer's on an EXA epoch) and the logged counts, a domain
    whose export missed EXA's wait cap at 0."""
    line = ep.exa
    arrivals = list(line.arrivals) if line else [a for h in ep.hosts.values() for a in h.arrivals]
    ready = set(line.ready) if line and line.ready is not None else set(ep.hosts)
    return arrivals, {b: (n if d in ready else 0) for d, h in ep.hosts.items() for b, n in h.export.items()}


def replay_epoch(ep: Epoch, tpd: float, time_limit_s: float | None = None, topology=None,
                 offered: bool = True) -> EpochResult:
    """``offered`` False: W*(F) offered is left to the caller (``replay_run``'s common instance)."""
    topology = topology or load_topology(TOPOLOGY)
    if is_sl2(ep):
        return replay_sl2_epoch(ep, tpd, topology, time_limit_s, offered)
    if is_central(ep):
        return replay_central_epoch(ep, tpd, time_limit_s, topology, offered)
    line = ep.exa
    arrivals, counts = bids_and_counts(ep)
    decisions = list(line.decisions) if line else [d for h in ep.hosts.values() for d in h.decisions]
    ready = set(line.ready) if line and line.ready is not None else set(ep.hosts)
    counts_x = {b: (n if b[0] in ready else 0) for b, n in exact_counts(ep.hosts).items()}
    value = {a.req_id: a.value for a in arrivals}
    admitted = {d.req_id: d.route_id for d in decisions if d.route_id is not None}

    wf, bracket, solve_s, gap = w_star_f(arrivals, ep.hosts, tpd, time_limit_s=time_limit_s)
    bids = _bids(arrivals)
    alloc = exact.solve_welfare(bids, counts)
    wp, wpx = alloc.welfare, exact.solve_welfare(bids, counts_x).welfare
    wdep = sum(value[r] for r in admitted)
    wpost = wdep if line else w_post(ep, arrivals, counts, tpd)[0]
    res = EpochResult(ep.epoch, "EXA" if line else "DEP", wf, wp, wpx, wpost, wdep,
                      all(f for h in ep.hosts.values() for f in h.export_exact.values()), bracket, solve_s, w_f_gap=gap)
    if offered:
        res.w_f_offered, res.w_f_offered_bracket, res.w_f_offered_gap = w_star_f_offered(ep, arrivals, tpd, topology,
                                                                                         time_limit_s)
    seen_won = set(admitted) if line else w_post(ep, arrivals, counts, tpd, room_seen(ep))[1]
    res.w_post_seen = sum(value[r] for r in seen_won)
    age = {d.req_id: d.price_age_ms for d in decisions}
    for a in arrivals:
        share = a.value * ((a.req_id in seen_won) - (a.req_id in admitted))
        if share:
            k = age_bin(age.get(a.req_id))
            res.staleness_by_age[k] = res.staleness_by_age.get(k, 0.0) + share
    v1 = v1_admitted(arrivals, ep.hosts, tpd)
    res.v1_overcommit = bool(v1) and w_star_f(arrivals, ep.hosts, tpd, fixed=v1)[0] is None
    fail = res.failures.append

    # V-1
    if wdep > wp + TOL:
        fail(f"V-1 W_dep {wdep:.6g} > W*(P) {wp:.6g}")
    if not (wp <= wpx + TOL and wpx <= wf + TOL):
        fail(f"V-1 W*(P) {wp:.6g} <= W*(P exact) {wpx:.6g} <= W*(F) {wf:.6g} violated")
    if wpost > wp + TOL:
        fail(f"V-1 W_post {wpost:.6g} > W*(P) {wp:.6g}")
    for c, c_arr, c_counts in clearing_instances(ep):  # W_EXA = W*(P) per clearing; pooled only with one line
        if not c.export and len(ep.clearings) > 1:
            continue
        won = sum(a.value for a in c_arr if a.req_id in {d.req_id for d in c.decisions if d.route_id is not None})
        w_c = exact.solve_welfare(_bids(c_arr), c_counts).welfare if c.export else wp
        if abs(won - w_c) > TOL:
            fail(f"V-1 W_EXA {won:.6g} != W*(P) {w_c:.6g}" + (f" (sub {c.sub})" if c.sub else ""))
    g = greedy_flow(bids, counts)
    if abs(g - wp) > TOL:
        fail(f"V-1 greedy with flow test {g:.6g} != LP {wp:.6g}")
    # V-2
    fam: dict = defaultdict(set)
    for a in arrivals:
        for m in a.menu:
            for b in m.blocks:
                fam[b].add(m.route_id)
    if not is_laminar(fam):
        fail("V-2 leaf family not laminar")
    if not alloc.integral:
        fail("V-2 W*(P) LP vertex fractional")
    # V-6
    menus = {(a.req_id, m.route_id): m.blocks for a in arrivals for m in a.menu}
    off = [q for q, r in admitted.items() if (q, r) not in menus]
    if off:
        fail(f"V-6 admitted off the logged menu: {sorted(off)}")
    used = Counter(b for q, r in admitted.items() for b in menus.get((q, r), ()))
    for b, n in sorted(used.items()):
        if n > counts.get(b, 0):
            fail(f"V-6 block {b[0]}/{b[1]} admitted {n} > count {counts.get(b, 0)}")
    if admitted and w_star_f(arrivals, ep.hosts, tpd, fixed=admitted)[0] is None:
        fail("V-6 admitted mix does not pack on the tick residuals")
    for b, n in counts.items():
        if n > counts_x[b]:
            fail(f"V-6 block {b[0]}/{b[1]} count {n} above the exact count {counts_x[b]}")
    return res


SUMMED = ("w_f", "w_f_offered", "w_f_gap", "w_f_offered_gap", "w_p", "w_p_exact", "w_post", "w_dep", "exposure", "inner", "certification", "rule",
          "staleness", "w_post_seen", "stale_counts", "stale_prices")


def measured_range(run_dir) -> tuple[int, int] | None:
    """[k0, k1): the epochs offered after the generators' warm-up and before their end (``gen-*.json``), None
    without generator records."""
    gens = [json.loads(p.read_text()) for p in sorted(Path(run_dir).glob("gen-*.json"))]
    if not gens or any("duration" not in g for g in gens):
        return None
    at = lambda g, t: math.floor((g["t0"] + t - g["epoch_t0"]) / g["epoch_s"] + 1e-9)  # noqa: E731
    return max(at(g, g["warmup"]) for g in gens), max(at(g, g["warmup"] + g["duration"]) for g in gens)


def replay_run(run_dir, tokens_per_demand: float | None = None, time_limit_s: float | None = None,
               hindsight_k: int | None = None, topology=None):
    """(per-epoch results, run totals); tokens_per_demand defaults to the run manifest's.

    ``hindsight_k`` (E-G): over consecutive windows of K measured epochs (``measured_range``; every epoch without
    generator records; the last window may be shorter), the totals add M_K = W_hind - W_myo, W_myo (the sum of the
    per-epoch optima), M_K / W_myo and W_hind - W_dep, summed over windows (``scripts.replay.hindsight``).
    """
    manifest = read_manifest(run_dir)
    tpd = tokens_per_demand if tokens_per_demand is not None else manifest.get("tokens_per_demand")
    if tpd is None:
        raise ValueError(f"{run_dir}: no tokens_per_demand in the run manifest and none given")
    epochs = load_epochs(run_dir)
    topology = topology or load_topology(TOPOLOGY)
    offered = offered_log(run_dir)
    results = [replay_epoch(ep, tpd, time_limit_s, topology, offered=offered is None) for ep in epochs]
    totals = {k: sum(x for r in results if (x := getattr(r, k)) is not None) for k in SUMMED}
    if offered is not None:  # one instance per seed, every offered epoch (lines or none)
        common = common_offered(epochs, offered, tpd, topology, time_limit_s)
        for r in results:
            if r.epoch in common:
                r.w_f_offered, r.w_f_offered_bracket, r.w_f_offered_gap = common[r.epoch]
        totals.update(w_f_offered=sum(w for w, _, _ in common.values()),
                      w_f_offered_gap=sum(g for _, _, g in common.values() if g is not None))
        totals["w_f_offered_by_epoch"] = {k: w for k, (w, _, _) in common.items()}
    sl2 = any(r.outside_proved_region for r in results)
    central = {r.arm for r in results} & set(CENTRAL_ARMS)
    if sl2 or central:  # no counts: W*(P) and every term measured against it are not applicable
        totals.update({k: "n/a" for k in SUMMED if k not in ("w_f", "w_f_offered", "w_f_gap", "w_f_offered_gap",
                                                              "w_dep")})
    if "b1_continuous" in central:  # its within-epoch reuse can exceed the per-epoch W*(F); the seed's common offered
        totals["w_f"] = totals["w_f_gap"] = "n/a"  # optimum (generator rows) is arm-independent and stays
        if offered is None:
            totals["w_f_offered"] = totals["w_f_offered_gap"] = "n/a"
    totals.update(outside_proved_region=sl2, w_f_minus_w_dep="n/a" if totals["w_f"] == "n/a"
                  else totals["w_f"] - totals["w_dep"])
    by_age: dict[str, float] = defaultdict(float)
    for r in results:
        for k, x in r.staleness_by_age.items():
            by_age[k] += x
    totals.update(
        tokens_per_demand=tpd, service_curve_sha256=manifest.get("service_curve_sha256"),
        staleness_by_price_age_ms=dict(by_age), v1_overcommit_epochs=sum(r.v1_overcommit for r in results),
        epochs=len(results), epochs_failed=sum(bool(r.failures) for r in results),
        gate_failures=dict(Counter(f.split()[0] for r in results for f in r.failures)),
        fallback_epochs=sum(not r.export_exact for r in results), w_f_brackets=sum(r.w_f_bracket for r in results),
        w_f_offered_brackets=(sum(b for _, b, _ in common.values()) if offered is not None
                              else sum(r.w_f_offered_bracket for r in results)),
        w_f_solve_s_median=statistics.median([r.w_f_solve_s for r in results]) if results else 0.0)
    if hindsight_k:
        from scripts.replay import hindsight as hs

        k0, k1 = measured_range(run_dir) or (-math.inf, math.inf)
        measured = [e for e in epochs if k0 <= e.epoch < k1]
        windows = [measured[i:i + hindsight_k] for i in range(0, len(measured), hindsight_k)]
        hind = [hs.w_hind(w, hindsight_k, tpd=tpd, topology=topology) for w in windows]
        myo = [hs.w_myo(w, hindsight_k, tpd=tpd, topology=topology) for w in windows]
        totals.update(hindsight_k=hindsight_k, hindsight_windows=len(windows),
                      hindsight_epochs=[measured[0].epoch, measured[-1].epoch] if measured else [],
                      m_k=sum(hind) - sum(myo), w_myo=sum(myo),
                      m_k_share_of_w_myo=(sum(hind) - sum(myo)) / sum(myo) if sum(myo) else None,
                      w_hind_minus_w_dep=sum(h - hs.w_dep(w) for h, w in zip(hind, windows)))
    return results, totals


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir")
    p.add_argument("--tokens-per-demand", type=float, default=None, help="override the run manifest's value")
    p.add_argument("--time-limit-s", type=float, default=None, help="W*(F) cap per epoch (LP bracket beyond)")
    p.add_argument("--hindsight-k", type=int, default=None, help="E-G: report M_K and W_hind - W_dep over K-epoch windows")
    a = p.parse_args(argv)
    results, totals = replay_run(a.run_dir, a.tokens_per_demand, a.time_limit_s, a.hindsight_k)
    for r in results:
        for f in r.failures:
            print(f"epoch {r.epoch}: {f}")
    print(json.dumps(totals, indent=1, sort_keys=True))
    return 1 if totals["epochs_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
