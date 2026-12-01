"""Offered workload for the v2 market (V7; 11 G-1, 15 M-3, M-4, M-9).

The offered sequence is a pure function of the configuration and the seeds:
nothing an arm does feeds back into it, so every arm sees the same requests
(common random numbers) and ``offered_sequence_hash`` must agree across arms.
Each edge generator posts the requests whose ``origin`` is its own site.

Every offered quantity has its own seeded substream; each request takes the
same number of draws from each stream whatever the outcome, so changing one
stream's seed leaves the others' sequences unchanged. Only ``rng.random()`` is
used (exponentials by inversion), whose stream numpy keeps stable.

Service times are never hard-coded: deadlines read an injected table
``service_s(domain, stage) -> seconds`` of unloaded service times (the bench
fills it; per the 12-PLAN ruling it is ŝ of the stage's model at the stage's
own size), and ``rtt_min_s[frozenset({a, b})]`` for the RTT minima.
"""

from __future__ import annotations

import bisect
import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional

import numpy as np

from src.market import routes
from src.pipeline.dag import Stage

ServiceTable = Callable[[str, Stage], float]

STREAMS = ("arrival", "template", "origin", "tag", "value", "deadline", "dynamic", "misreport")
# "deadline" draws nothing: M-3 deadlines are fixed per (template, origin). The
# stream exists so a later random deadline rule cannot shift another stream.

DEFAULT_MIX = {t: 1 / 3 for t in routes.TEMPLATES}
DEFAULT_ORIGINS = {"E1": 0.55, "E2": 0.45}


class Substreams:
    """Independent generators, one per stream; ``overrides`` re-seed single streams."""

    def __init__(self, seed: int, **overrides: int) -> None:
        unknown = set(overrides) - set(STREAMS)
        if unknown:
            raise KeyError(unknown)
        self.seeds = {s: overrides.get(s, seed) for s in STREAMS}

    def rng(self, stream: str) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence(self.seeds[stream], spawn_key=(STREAMS.index(stream),)))


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Piecewise:
    """Piecewise-constant schedule ((t0=0, v0), (t1, v1), ...); a rate, a mix or origin shares."""

    points: tuple

    def __post_init__(self) -> None:
        ts = [t for t, _ in self.points]
        if not ts or ts[0] != 0 or ts != sorted(set(ts)):
            raise ValueError("breakpoints must start at 0 and increase")
        object.__setattr__(self, "_starts", tuple(ts))

    def _i(self, t: float) -> int:
        return bisect.bisect_right(self._starts, t) - 1

    def at(self, t: float):
        return self.points[self._i(t)][1]

    def next_break(self, t: float) -> float:
        i = self._i(t) + 1
        return self.points[i][0] if i < len(self.points) else math.inf


@dataclass(frozen=True)
class Mmpp2:
    """Two-state Markov-modulated Poisson process (rates per s, switch rates per s)."""

    lam_lo: float
    lam_hi: float
    q_lo_hi: float
    q_hi_lo: float

    def realise(self, rng: np.random.Generator, duration_s: float) -> Piecewise:
        hi = rng.random() < self.q_lo_hi / (self.q_lo_hi + self.q_hi_lo)  # stationary start
        t, pts = 0.0, []
        while t < duration_s:
            pts.append((t, self.lam_hi if hi else self.lam_lo))
            t += -math.log(1 - rng.random()) / (self.q_hi_lo if hi else self.q_lo_hi)
            hi = not hi
        return Piecewise(tuple(pts))


def arrival_times(rate, duration_s: float, rng: np.random.Generator) -> list[float]:
    """Poisson arrivals under a piecewise rate (exact: restart at each breakpoint)."""
    if isinstance(rate, Mmpp2):
        rate = rate.realise(rng, duration_s)
    t, out = 0.0, []
    while t < duration_s:
        lam, nxt = rate.at(t), rate.next_break(t)
        dt = -math.log(1 - rng.random()) / lam if lam > 0 else math.inf
        if t + dt >= nxt:
            t = nxt
            continue
        t += dt
        if t < duration_s:
            out.append(t)
    return out


def workload(name: str, lam_star: float, *, rho: float = 1.0, f: float = 0.0, warmup_s: float = 0.0,
             measurement_s: float = 600.0, template: str | None = None, origins=None) -> dict:
    """08b section 1.2 workloads; times are measurement seconds (shifted by ``warmup_s``), each change at its share
    of the measured window ``measurement_s`` (W1 at its thirds, W2's mix and W4's origins at its middle: 200, 400
    and 300 s of the full 600 s window), so a short run (E-S, 300 s) holds the change too. ``template`` replaces
    the mix by that one template (E-D's single-template cells, where V-5 is exercised). ``origins`` (the emulated
    scale-out's edge sites, O1) spreads arrivals uniformly over them, and W4 shifts 0.8 of them from the first half
    of the list to the second; None keeps the testbed's two-edge shares.

    Returns the ``rate``, ``mix``, ``origin_share`` and ``dynamic_f`` keywords of
    ``offered_sequence``. W2's mix tuples are in ``routes.TEMPLATES`` order.
    """
    w, m = warmup_s, measurement_s
    const = lambda v: Piecewise(((0, v),))
    if origins is None:
        shares, first, second = DEFAULT_ORIGINS, {"E1": 0.8, "E2": 0.2}, {"E1": 0.2, "E2": 0.8}
    else:
        o, h = list(origins), len(origins) // 2
        shares = {e: 1 / len(o) for e in o}
        first = {e: (0.8 / h if i < h else 0.2 / (len(o) - h)) for i, e in enumerate(o)}
        second = {e: (0.2 / h if i < h else 0.8 / (len(o) - h)) for i, e in enumerate(o)}
    rate, mix, orig, dyn = const(rho * lam_star), const(DEFAULT_MIX), const(shares), 0.0
    if name == "W1":
        rate = Piecewise(((0, 0.6 * lam_star), (w + m / 3, 1.4 * lam_star), (w + 2 * m / 3, 0.6 * lam_star)))
    elif name == "W2":
        rate = const(1.1 * lam_star)
        mix = Piecewise(((0, dict(zip(routes.TEMPLATES, (0.6, 0.2, 0.2)))), (w + m / 2, dict(zip(routes.TEMPLATES, (0.2, 0.2, 0.6))))))
    elif name == "W3":
        rate = Mmpp2(0.5 * lam_star, 2.0 * lam_star, 1 / 60, 1 / 60)
    elif name == "W4":
        rate = const(1.1 * lam_star)
        orig = Piecewise(((0, first), (w + m / 2, second)))
    elif name == "W5":
        dyn = f
    elif name != "W0":
        raise KeyError(name)
    if template is not None:
        if template not in routes.TEMPLATES:
            raise KeyError(template)
        mix = const({template: 1.0})
    return {"rate": rate, "mix": mix, "origin_share": orig, "dynamic_f": dyn}


def _pick(shares: Mapping[str, float], u: float) -> str:
    acc = 0.0
    for k, p in shares.items():
        acc += p
        if u < acc:
            return k
    return k  # u within rounding of 1


# ---------------------------------------------------------------------------
# Values and deadlines
# ---------------------------------------------------------------------------


def market_demand(dag) -> float:
    """a_tau^market: model-stage demand in the edge and cloud tiers (K-1, 15 N-4)."""
    return sum(
        dag.get_stage(s).computational_demand
        for tier in ("edge", "cloud")
        for s in routes.tier_segments(dag)[tier]
        if routes.stage_class(dag.get_stage(s)) == "model"
    )


def stage_times(dag, route: routes.Route, origin: str, service_s: ServiceTable) -> tuple[dict, dict]:
    """(start, finish) per stage from admission at zero queue, each stage at its host's unloaded service time."""
    host = {"local": origin, "edge": route.edge, "cloud": route.domains[-1]}
    tier = {s: t for t, ids in routes.tier_segments(dag).items() for s in ids}
    start: dict[str, float] = {}
    fin: dict[str, float] = {}
    for s in dag.topological_sort():
        start[s] = max((fin[p] for p in dag.predecessors(s)), default=0.0)
        fin[s] = start[s] + service_s(host[tier[s]], dag.get_stage(s))
    return start, fin


def critical_path_s(dag, route: routes.Route, origin: str, service_s: ServiceTable) -> float:
    """CP0_r: zero-queue longest path, each stage at its host's unloaded service time."""
    return max(stage_times(dag, route, origin, service_s)[1].values())


def route_rtt_s(route: routes.Route, origin: str, rtt_min_s: Mapping) -> float:
    """RTT_min_r: sum of RTT minima over the route's hand-offs (origin device, then its domains)."""
    path = [origin, *route.domains]
    return sum(rtt_min_s[frozenset(h)] for h in zip(path, path[1:]) if h[0] != h[1])


def deadline_s(request, topology, service_s: ServiceTable, rtt_min_s: Mapping) -> float:
    """M-3: d = 2 x min over the (template, origin) routes of (CP0_r + RTT_min_r).

    Taken over the uncapped menu, so it is fixed per (template, origin).
    """
    req = routes.RouteRequest(request.template, request.origin)
    dag = routes.TEMPLATES[req.template]()
    return 2 * min(
        critical_path_s(dag, r, req.origin, service_s) + route_rtt_s(r, req.origin, rtt_min_s)
        for r in routes.admissible_routes(req, topology)
    )


#: E-A deadline factor (12-PLAN ruling 2), in epochs added to M-3: relaxed leaves room for one batch wait.
DEADLINE_SLACK_EPOCHS = {"tight": 0, "relaxed": 2}


def deadline_slack_s(level: str, delta_s: float) -> float:
    """Seconds added to every M-3 deadline at deadline level *level* (KeyError if unknown)."""
    return DEADLINE_SLACK_EPOCHS[level] * delta_s


def append_wait_s(delta_s: float) -> float:
    """The longest a batching arm (EXA) holds an append's fragment before clearing it: the fragment bids at the
    tick after its event and clears one epoch later, after the export wait (``admission.exa_wait_s``, repeated
    here so the workload imports no broker). Added to every append deadline, so a batching arm meets an append
    whenever a non-batching arm with the same service could."""
    return delta_s + min(delta_s / 4, 0.5)


# ---------------------------------------------------------------------------
# Offered sequence
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OfferedRequest:
    req_id: str
    agent_id: str  # M-9: the root request id; a fragment inherits its parent's
    t: Optional[float]  # seconds from the generator's t0; None for a fragment (run time)
    template: str
    origin: str
    sovereign: bool
    u_value: float  # the U[1, 2] draw
    value: float
    deadline_ms: float
    event: Optional["DynamicEvent"] = None
    parent_id: Optional[str] = None


@dataclass(frozen=True)
class DynamicEvent:
    """W5 (M-4): one revoke or append, applied only if the pipeline is admitted.

    It fires ``delay_frac`` x ``lead_s`` after admission (V9 applies it): ``lead_s`` is the earliest, over the
    parent's routes at zero queue, that its target is reached (a revoke: the revoked stage's start; an append:
    the finish of the step it follows), so the event reaches a live pipeline and the realised share is f.
    revoke: ``stage_id`` is skipped (its successors take its predecessor's output).
    append: ``stages`` follow ``after`` in the tier of the parent's last market
    stage; ``fragment`` is the next-epoch request that buys them.
    """

    kind: str
    delay_frac: float
    stage_id: Optional[str] = None
    stages: tuple = ()
    after: tuple = ()
    fragment: Optional[OfferedRequest] = None
    lead_s: float = 0.0


def _lead_s(parent: OfferedRequest, dag, topology, service_s, stage_id: str, finish: bool) -> float:
    """The earliest, over the parent's uncapped routes, that *stage_id* starts (or finishes) at zero queue."""
    rs = routes.admissible_routes(routes.RouteRequest(parent.template, parent.origin), topology)
    return min(stage_times(dag, r, parent.origin, service_s)[finish][stage_id] for r in rs)


def _event(parent: OfferedRequest, dag, draws, kappa, topology, service_s, slack_s=0.0,
           wait_s=0.0) -> Optional[DynamicEvent]:
    u_kind, u_stage, u_delay = draws
    seg = routes.tier_segments(dag)
    market = [s for t in ("edge", "cloud") for s in seg[t] if routes.stage_class(dag.get_stage(s)) == "model"]
    if u_kind < 0.5:
        cand = [s for s in market if dag.predecessors(s) and dag.successors(s)]
        sid = cand[int(u_stage * len(cand))]
        return DynamicEvent("revoke", u_delay, stage_id=sid,
                            lead_s=_lead_s(parent, dag, topology, service_s, sid, finish=False))
    tier = "cloud" if seg["cloud"] else "edge"
    last = dag.get_stage([s for s in market if s in seg[tier]][-1])
    # ponytail: the appended step copies the parent's last market stage (same model, tier, size).
    new = dataclasses.replace(last, id=f"{last.id}_app", metadata=dict(last.metadata))
    # the parent's own host for the step: its cloud, or (edge-only) its origin edge, never the fastest of all edges
    host = topology.edges[parent.origin].parent if tier == "cloud" else parent.origin
    frag = dataclasses.replace(
        parent,
        req_id=f"{parent.req_id}.a",
        t=None,
        value=kappa * new.computational_demand * parent.u_value,
        deadline_ms=1000 * (2 * service_s(host, new) + wait_s + slack_s),
        event=None,
        parent_id=parent.req_id,
    )
    return DynamicEvent("append", u_delay, stages=(new,), after=(last.id,), fragment=frag,
                        lead_s=_lead_s(parent, dag, topology, service_s, last.id, finish=True))


def offered_sequence(
    *,
    duration_s: float,
    rate,
    mix: Piecewise,
    origin_share: Piecewise,
    topology,
    service_s: ServiceTable,
    rtt_min_s: Mapping,
    kappa: float,
    substreams: Substreams,
    p_sov: float = 0.3,
    dynamic_f: float = 0.0,
    deadline_slack_s: float = 0.0,
    append_wait_s: float = 0.0,
) -> list[OfferedRequest]:
    """The run's offered requests in arrival order (v = kappa a_tau U[1, 2], d per M-3 plus ``deadline_slack_s``);
    a W5 append's deadline also carries ``append_wait_s`` (``append_wait_s(Delta)``, the batching arms' wait)."""
    rng = {s: substreams.rng(s) for s in STREAMS}
    deadlines: dict = {}
    out = []
    for i, t in enumerate(arrival_times(rate, duration_s, rng["arrival"])):
        template = _pick(mix.at(t), rng["template"].random())
        origin = _pick(origin_share.at(t), rng["origin"].random())
        sovereign = bool(rng["tag"].random() < p_sov)
        u = 1.0 + rng["value"].random()
        dyn = rng["dynamic"].random(4)  # fixed draws per request: has-event, kind, stage, delay
        dag = routes.TEMPLATES[template]()
        if (template, origin) not in deadlines:
            deadlines[(template, origin)] = deadline_s(routes.RouteRequest(template, origin), topology, service_s, rtt_min_s)
        rid = f"r{i:06d}"
        req = OfferedRequest(rid, rid, t, template, origin, sovereign, u, kappa * market_demand(dag) * u, 1000 * (deadlines[(template, origin)] + deadline_slack_s))
        if dyn[0] < dynamic_f:
            req = dataclasses.replace(req, event=_event(req, dag, dyn[1:], kappa, topology, service_s, deadline_slack_s,
                                                        append_wait_s))
        out.append(req)
    return out


#: Agent misreport (12-PLAN section 13 item 5): "value" inflates the reported value by the factor, "urgency" reports
#: the deadline times the factor (a tighter one); "none" is the truthful counterfactual with the same agents marked.
MISREPORT_FACTORS = {"none": 1.0, "value": 1.5, "urgency": 0.75}


def misreport(requests, *, seed: int, mode: str, fraction: float = 0.2, factor: float | None = None):
    """(reported sequence, req_id -> true and reported value and deadline, and whether the agent misreports).

    The misreporting agents are a seeded fraction drawn on their own substream (one draw per request in arrival
    order), so every mode of a seed marks the same agents and no other stream shifts; arrivals are unchanged.
    """
    f = MISREPORT_FACTORS[mode] if factor is None else factor  # KeyError on an unknown mode
    # ponytail: a W5 fragment keeps its true value and deadline; the misreport cells run W0, which has none.
    rng = Substreams(seed).rng("misreport")
    out, truth = [], {}
    for r in requests:
        liar = bool(rng.random() < fraction)
        rep = r
        if liar and mode == "value":
            rep = dataclasses.replace(r, value=r.value * f)
        elif liar and mode == "urgency":
            rep = dataclasses.replace(r, deadline_ms=r.deadline_ms * f)
        out.append(rep)
        truth[r.req_id] = {"misreporter": liar, "true_value": r.value, "reported_value": rep.value,
                           "true_deadline_ms": r.deadline_ms, "reported_deadline_ms": rep.deadline_ms}
    return out, truth


def offered_sequence_hash(requests: Iterable[OfferedRequest]) -> str:
    """sha256 of the canonical JSON of the offered sequence (written to the run manifest)."""
    blob = json.dumps([dataclasses.asdict(r) for r in requests], sort_keys=True, default=repr)
    return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Agents and epochs (M-9)
# ---------------------------------------------------------------------------


def epoch_of(t: float, delta_s: float) -> int:
    """Epoch index k = floor(t / delta), t measured from EPOCH_T0."""
    return math.floor(t / delta_s)


def epoch_batches(entries: Iterable[tuple[int, OfferedRequest]]) -> dict[int, list[OfferedRequest]]:
    """Group (epoch, request) by epoch; ValueError if an agent has two requests in one epoch."""
    out: dict[int, list] = {}
    for k, r in entries:
        batch = out.setdefault(k, [])
        if any(x.agent_id == r.agent_id for x in batch):
            raise ValueError(f"agent {r.agent_id} has two requests in epoch {k}")
        batch.append(r)
    return out
