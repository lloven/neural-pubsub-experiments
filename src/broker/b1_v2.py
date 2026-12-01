"""Centralised arms on the v2 layout: B1-v2 and rr-global (07b V11; 15 row V11; 11b row 16; 11 G-5).

One broker (vm1's, oracle-mode registration) holds every worker of the four
VMs and places each stage on a VM of the stage's tier: DU stages on the
origin edge's device, edge stages on an edge VM, cloud stages on a VM of the
origin edge's parent cloud. The baselines run under the market arms'
restrictions (15 section 3.3):

* service times are the bench's measured curves (the market's ServiceTable,
  vm -> stage key -> seconds at P*), never the declared ``processing_speed``,
  which is not the service-time law under the endpoint backend (11b row 16);
* capacity is C_v = P* x Delta thread-seconds (R-1), bounding the committed,
  unserved model-stage work O_v (``CommittedWork``) at admission;
* a residency-tagged request runs its edge stages only at its origin edge (the
  per-leaf cap, 13:73), re-checked as a blocking check; GOV0 removes both;
* the deadline rule is the market menu's: zero-queue critical path at the
  measured service times plus RTT minima of the hand-offs;
* each pipeline takes ONE route of the market arms' menu
  (``routes.admissible_routes``): all its edge stages at that route's edge, its
  cloud stages in that edge's parent cloud, never split across edge sites;
* epoch capacity semantics (F-1): admission draws on the residuals C_v - O_v
  of the epoch-start snapshot (``tick``); work freed by finishing stages
  re-enters only at the next tick.

B1-v2 (``b1_v2``) is capacity-aware and value-blind: per menu route each stage
goes to the route's tier VM with the earliest estimated finish, queue wait
O_v / P* included, and the route with the earliest estimated end wins.
rr-global (``rr_global``) cycles over the menu routes with room and, within the
cloud pool, over its VMs. B1-continuous (``b1_continuous``, E-C only, 12-PLAN
BINDING ruling 2) is B1-v2 with within-epoch reuse of freed capacity: it admits
against the live C_v - O_v; it measures the cost of epoch accounting itself.

SL (``sl``, 15 row V10s, section 3.3) is the stage-level ablation, outside P1's
proved region (13 I-4): each stage is bought separately at its domain's posted
price for its stage type, v1's marginal bid (``market.compute_clearing_prices``)
over the stage types of the active pipelines, demand = their stage counts plus
the arrival's, each VM bidding service seconds / (1 - O_v / C_v); the stage goes
to the tier VM minimising posted price plus hand-off RTT. Same capacity, caps and
deadline rule as above. Prices are ``posted`` (logged as
``stage_type_posted_price``); no existence or clearing-price claim attaches.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

from src.market.defaults import DEFAULT_STALE_PEER_EPOCHS
from src.market.export import CommittedWork, ServiceTable, capacities, residuals, stage_key
from src.market.routes import (TEMPLATES, Route, Topology, admissible_routes, is_cloud_bound, load_topology,
                               stage_class, tier_segments)
from src.measurement.rtt import RttTable

MODES = ("b1_v2", "rr_global", "sl", "b1_continuous")
DEFAULT_LIGHT_S_PER_DEMAND = 0.1  # WORKER_LIGHT_MS_PER_DEMAND default, 100 ms


@dataclass(frozen=True)
class CentralRequest:
    template: str
    origin: str               # the ingress edge (E1, E2), carried as ``__origin_domain``
    sovereign: bool = False
    deadline_ms: float = math.inf


def cap_violations(dag, plan: Mapping[str, str], request, topology: Topology) -> list[str]:
    """Edge stages of a tagged request placed off its origin edge's VM (blocking re-check)."""
    if not request.sovereign:
        return []
    home = topology.edges[request.origin].vm
    return sorted(s for s in tier_segments(dag)["edge"] if plan[s] != home)


class CentralisedPlacer:
    def __init__(self, topology: Topology, p_star: Mapping[str, int], epoch_s: float, table: ServiceTable,
                 rtt_min_s: Mapping[frozenset, float], tokens_per_demand: float, *, mode: str = "b1_v2",
                 gov0: bool = False, light_s_per_demand: float = DEFAULT_LIGHT_S_PER_DEMAND,
                 device_s_per_demand: float = DEFAULT_LIGHT_S_PER_DEMAND,
                 stale_peer_epochs: int = DEFAULT_STALE_PEER_EPOCHS, rtt_k: int = 5) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.topology, self.mode, self.gov0 = topology, mode, gov0
        self.p_star = dict(p_star)
        self.capacity = capacities(p_star, epoch_s)
        # RTT minima per domain pair: the measured min over the last k probes (``observe_rtt``), read at the tick as
        # the DomainBroker's menus read theirs; ``rtt_min_s`` (the configured table) only for an unprobed pair
        self.table, self.rtt, self.tpd = table, dict(rtt_min_s), tokens_per_demand
        self.probes = RttTable(k=rtt_k)
        self.light_s, self.device_s = light_s_per_demand, device_s_per_demand
        self.ledger = CommittedWork()
        self.events: list[dict] = []    # every O_v change since the log's last tick (G-c), DomainBroker schema
        self.alias: dict[str, str] = {}  # ledger key -> the logged req id (the arrival's, a fragment's own)
        self.continuous = mode == "b1_continuous"   # within-epoch reuse (B1-continuous only)
        self.tick()
        self.domain_of = {e.vm: n for n, e in topology.edges.items()}
        for n, c in topology.clouds.items():
            self.domain_of.update({v: n for v in c.vms})
        self._rr: dict[str, int] = defaultdict(int)
        self.active: dict[str, object] = {}                 # pipeline_id -> dag (SL's demand)
        self.posted: dict[str, dict[str, float]] = {}       # SL: the last arrival's posted table
        # the stale-peer rule (as the v2 brokers'): a VM whose last health answer or report is older than
        # stale_peer_epochs x Delta gets no stage; a VM never heard from is not excluded
        self.epoch_s, self.stale_peer_epochs = epoch_s, stale_peer_epochs
        self.last_seen: dict[str, float] = {}
        self.stale: frozenset = frozenset()

    def observe_rtt(self, a: str, b: str, ms: float) -> None:
        """One measured round trip between domains ``a`` and ``b`` (the centre's /health probes); same domain: none."""
        if a != b and a in self.domain_of.values() and b in self.domain_of.values():
            self.probes.observe("-".join(sorted((a, b))), ms)

    def seen(self, vm: str, t: float) -> None:
        self.last_seen[vm] = max(t, self.last_seen.get(vm, t))

    def refresh_stale(self, t: float) -> frozenset:
        lim = self.stale_peer_epochs * self.epoch_s
        self.stale = frozenset(v for v, s in self.last_seen.items() if t - s > lim)
        return self.stale

    # -- measured inputs ------------------------------------------------

    def stage_s(self, vm: str, stage) -> float:
        kind = stage_class(stage)
        if kind == "device":
            return stage.computational_demand * self.device_s
        if kind == "light":
            return stage.computational_demand * self.light_s
        return self.table[vm][stage_key(stage, self.tpd)]

    def hop_s(self, a: str, b: str) -> float:
        da, db = self.domain_of[a], self.domain_of[b]
        return 0.0 if da == db else self.rtt.get(frozenset({da, db}), math.inf)

    def outstanding(self, vm: str) -> float:
        return self.ledger.outstanding(vm)

    def tick(self) -> None:
        """Epoch start: snapshot the residuals C_v - O_v the epoch's admissions draw on (F-1), and the RTT minima."""
        self.snapshot = residuals(self.capacity, self.ledger)
        self.rtt.update({frozenset(k.split("-")): ms / 1000 for k, ms in self.probes.snapshot()[0].items()})
        self.drawn: dict[str, float] = defaultdict(float)

    def free(self, vm: str) -> float:
        """Thread-seconds admission may still commit at ``vm`` this epoch."""
        if self.continuous:
            return self.capacity[vm] - self.outstanding(vm)
        return self.snapshot[vm] - self.drawn[vm]

    # -- restrictions ---------------------------------------------------

    def candidates(self, tier: str, request, *, capped: bool = True) -> list[str]:
        site = self.topology.edges[request.origin]
        if tier == "local":
            return [site.vm]
        if tier == "cloud":
            return list(self.topology.clouds[site.parent].vms)
        if capped and request.sovereign and not self.gov0:
            return [site.vm]
        return [e.vm for e in self.topology.edges.values()]

    # -- SL: posted per-stage-type prices per domain ---------------------

    def congestion(self, vm: str) -> float:
        """1 - O_v / C_v (floored at 0.01): a bid is service seconds over this."""
        return 1.0 - min(self.outstanding(vm) / self.capacity[vm], 0.99)

    def posted_prices(self, arriving) -> dict[str, dict[str, float]]:
        """{domain: {stage type: posted price}} over the active pipelines' model stages and the arrival's."""
        from src.broker.market import WorkerBid, compute_clearing_prices
        stages = [s for d in (*self.active.values(), arriving) for s in d.stages.values()
                  if stage_class(s) == "model"]
        by_type: dict[str, list] = defaultdict(list)
        for s in stages:
            by_type[s.stage_type].append(stage_key(s, self.tpd))
        bids = []
        for vm in self.capacity:
            for st, keys in by_type.items():
                cost = sum(self.table[vm][k] for k in keys) / len(keys) / self.congestion(vm)
                bids.append(WorkerBid(vm, self.domain_of[vm], st, cost, cost))
        return compute_clearing_prices(bids, Counter(s.stage_type for s in stages))

    # -- placement --------------------------------------------------------

    def place(self, pipeline_id: str, dag, request, *, edge: str | None = None, name: str | None = None
              ) -> tuple[dict[str, str] | None, str | None]:
        """{stage_id: vm} and None, committed to O_v; or None and the reject reason. ``edge`` pins the route's
        edge (an append runs at its parent's edge, F-3); ``name`` is the req id the ledger events carry."""
        if name is not None:
            self.alias[pipeline_id] = name
        if self.mode == "sl":   # stage items, outside the route menu (13 I-4)
            self.posted = self.posted_prices(dag)
            got = self._plan(dag, request, self.candidates("edge", request))
            if isinstance(got, str):
                if got == "capacity":
                    uncapped = self.candidates("edge", request, capped=False)
                    if len(uncapped) > 1 and not isinstance(self._plan(dag, request, uncapped), str):
                        got = "residency"
                return None, got
        else:
            if edge is not None:
                menu = [edge]
            else:
                menu = [r.edge for r in admissible_routes(request, self.topology, gov0=self.gov0)]
                if self.mode == "rr_global":
                    i = self._rr["route"] % len(menu)
                    menu = menu[i:] + menu[:i]
            tries = [self._plan(dag, request, [self.topology.edges[e].vm]) for e in menu]
            ok = [t for t in tries if not isinstance(t, str)]
            if not ok:
                if "deadline" in tries:
                    return None, "deadline"
                off = [e for e in self.topology.edges if e not in menu]
                if edge is None and off and any(not isinstance(self._plan(dag, request, [self.topology.edges[e].vm]),
                                                               str) for e in off):
                    return None, "residency"
                return None, "capacity"
            # B1: the route with the earliest estimated end (menu order breaks ties); RR: the next one with room.
            got = min(ok, key=lambda t: t[2]) if self.mode != "rr_global" else ok[0]
            if self.mode == "rr_global":
                self._rr["route"] += 1
        plan, commit, _, used = got
        if not self.gov0 and cap_violations(dag, plan, request, self.topology):
            return None, "residency"
        for tier, n in used.items():
            self._rr[tier] += n
        self.ledger.commit(pipeline_id, commit)
        self._event("commit", pipeline_id, stages={sid: [vm, sec] for sid, (vm, sec) in commit.items()})
        for vm, sec in commit.values():
            self.drawn[vm] += sec
        self.active[pipeline_id] = dag
        return plan, None

    def _plan(self, dag, request, edge_vms: list[str]):
        """Greedy stage placement with the edge tier on ``edge_vms``: (plan, commit, estimated end, RR steps per
        tier), or the reject reason."""
        tier_of = {s: t for t, ids in tier_segments(dag).items() for s in ids}
        plan: dict[str, str] = {}
        fin: dict[str, float] = {}    # estimated finish with queue wait (B1-v2's objective)
        fin0: dict[str, float] = {}   # zero-queue finish (the deadline rule)
        added: dict[str, float] = defaultdict(float)
        commit: dict[str, tuple[str, float]] = {}
        used: Counter = Counter()
        home = self.topology.edges[request.origin].vm
        paid = 0.0
        for s in dag.topological_sort():
            stage, tier = dag.get_stage(s), tier_of[s]
            model = stage_class(stage) == "model"
            preds = dag.predecessors(s)

            def room(vm):
                if vm in self.stale:
                    return False
                return not model or self.free(vm) - added[vm] - self.stage_s(vm, stage) >= -1e-9

            def finish(vm, f, wait):
                # A source stage starts from the request's origin, so leaving it costs the hand-off.
                ready = max((f[p] + self.hop_s(plan[p], vm) for p in preds), default=self.hop_s(home, vm))
                # Queue wait behind other pipelines' committed work; this pipeline's own
                # stages run along its DAG and are not counted as competing for slots.
                q = self.outstanding(vm) / self.p_star[vm] if wait and model else 0.0
                return ready + q + self.stage_s(vm, stage)

            cands = edge_vms if tier == "edge" else self.candidates(tier, request)
            ok = [vm for vm in cands if room(vm)]
            if not ok:
                return "capacity"
            if self.mode == "sl":
                def price(vm):
                    return self.posted[self.domain_of[vm]][stage.stage_type] if model else 0.0

                def handoff(vm):
                    return max((self.hop_s(plan[p], vm) for p in preds), default=self.hop_s(home, vm))
                # Within a domain (C's two VMs) the cheaper own bid wins the tie.
                vm = min(ok, key=lambda v: (price(v) + handoff(v), self.stage_s(v, stage) / self.congestion(v)))
                paid += price(vm)
            elif self.mode == "rr_global":
                vm = ok[(self._rr[tier] + used[tier]) % len(ok)]
                used[tier] += 1
            else:
                vm = min(ok, key=lambda v: finish(v, fin, True))
            plan[s] = vm
            fin[s], fin0[s] = finish(vm, fin, True), finish(vm, fin0, False)
            if model:
                added[vm] += self.stage_s(vm, stage)
                commit[s] = (vm, self.stage_s(vm, stage))
        if 1000 * max(fin0.values()) > request.deadline_ms:
            return "deadline"
        if not dag.accepts_cost(paid):    # SL buys at posted prices; templates carry no budget (v1 rule)
            return "budget"
        return plan, commit, max(fin.values()), used

    def append(self, pipeline_id: str, dag, request, *, edge: str | None = None, name: str | None = None
               ) -> tuple[dict[str, str] | None, str | None]:
        """A W5 append's stages (``dag``) placed for running pipeline ``pipeline_id`` at its route's ``edge``;
        committed beside it, released with it."""
        return self.place(append_key(pipeline_id), dag, request, edge=edge, name=name)

    def done(self, pipeline_id: str, stage_id: str, op: str = "complete") -> None:
        """A stage completed (``op`` "revoke": was skipped): its work leaves O_v (non-model stages were never
        committed)."""
        for key in (pipeline_id, append_key(pipeline_id)):
            open_ = self.ledger._open.get(key) or {}
            if stage_id in open_:
                vm = open_[stage_id][0]
                self.ledger.remove(key, stage_id)
                self._event(op, key, stage_id=stage_id, vms=[vm])
                return

    def release(self, pipeline_id: str) -> None:
        for key in (pipeline_id, append_key(pipeline_id)):
            if self.ledger._open.get(key):
                self._event("release", key, vms=sorted({vm for vm, _ in self.ledger._open[key].values()}))
            self.ledger.release(key)
            self.active.pop(key, None)
            self.alias.pop(key, None)

    def _event(self, op: str, key: str, **kw) -> None:
        """``vms`` (complete, revoke, release) names the VMs whose domains' lines the event goes on; a commit's
        stages name theirs."""
        self.events.append({"op": op, "req_id": self.alias.get(key, key), "t": time.time(), **kw})


#: G-e's inputs beside the DomainBroker's stage columns: ready at the broker, sent to the worker, the server's
#: busy interval (wall clock; empty where the stage never reaches the inference server).
DISPATCH_COLUMNS = ("t_ready", "t_send", "server_t0", "server_t1")


def append_key(pipeline_id: str) -> str:
    return f"{pipeline_id}+append"


def plan_route(plan: Mapping[str, str], dag, request, topology: Topology) -> Route | str:
    """The menu route a centralised plan took (its edge = the edge VM of its edge stages; none: the origin's), or
    the id ``template/origin/split/kind`` when its edge stages span both edges (no single route)."""
    by_vm = {e.vm: n for n, e in topology.edges.items()}
    edges = {by_vm[plan[s]] for s in tier_segments(dag)["edge"]} or {request.origin}
    if len(edges) > 1:
        return f"{request.template}/{request.origin}/split/{'cb' if is_cloud_bound(dag) else 'eo'}"
    (edge,) = edges
    return next(r for r in admissible_routes(request, topology, gov0=True) if r.edge == edge)


class CentralEpochLog:
    """A centralised arm's decisions in the v2 epoch-log schema (12-PLAN BINDING ruling 1; gate V-9).

    One line per topology domain (E1, E2, C) per epoch, so the replay's W*(F) sees the VMs, residuals and service
    times the market arms are measured on: at tick k, C_v, O_v (the placer's ledger) and C_v - O_v per VM of the
    domain, the measured service table and the RTT minima. Each arrival (``t_arrival``, value, deadline, tag, its
    tick-k snapshot menu; a fragment's stages and parent) and its decision (route id, stage VMs, reject reason,
    ``t_admit``; ``price_age_ms`` = 0, the placer reads its own ledger, no snapshot prices) go on the origin's line.
    ``control["arm"]`` names the arm. ``run_dir`` None: decisions are built, nothing is written.
    """

    def __init__(self, placer: CentralisedPlacer, run_dir, run_id: str, clock, flags: Mapping[str, str],
                 now=time.time) -> None:
        from src.measurement.epoch_log import EpochLog

        self.placer, self.run_id, self.clock, self.flags, self.now = placer, run_id, clock, dict(flags), now
        topo = placer.topology
        self.vms = {n: (e.vm,) for n, e in topo.edges.items()} | {n: tuple(c.vms) for n, c in topo.clouds.items()}
        self.logs = {d: EpochLog(run_dir, d) for d in self.vms} if run_dir else {}
        self.run_dir = Path(run_dir) if run_dir else None
        self.k: int | None = None
        self.lines: dict = {}
        self.view = None
        self.stage_info: dict[str, dict[str, dict]] = {}   # pipeline -> stage -> req id, vm and its times (G-e)
        self.finished: dict[str, dict[str, float]] = {}    # pipeline -> stage -> its result's (or revoke's) arrival
        self.origin_of: dict[str, str] = {}                 # req id -> its origin (the line its end is logged on)

    def tick(self, k: int) -> None:
        """Close the open epoch's lines and snapshot epoch ``k`` (a no-op unless ``k`` is later)."""
        from src.market.allocators import EpochView
        from src.measurement.epoch_log import EpochRecord

        if self.k is not None and k <= self.k:
            return
        self.flush()
        p, t = self.placer, self.now()
        p.tick()
        p.refresh_stale(t)
        ledger = self._split(p.events)
        p.events = []
        rtt = {d: {next(iter(pair - {d})): 1000 * s for pair, s in p.rtt.items() if d in pair} for d in self.vms}
        self.lines = {d: EpochRecord(
            run_id=self.run_id, domain=d, epoch=k, t_tick=t, epoch_s=self.clock.delta_s,
            capacity_s={v: p.capacity[v] for v in vms}, outstanding_s={v: p.outstanding(v) for v in vms},
            residuals_s={v: p.snapshot[v] for v in vms},
            service_s={v: dict(p.table[v]) for v in vms}, rtt_min_ms=rtt[d], flags=self.flags,
            control={"arm": p.mode}, ledger=ledger.get(d, []), stale_peers=sorted(p.stale))
            for d, vms in self.vms.items()}
        self.view = EpochView.snapshot(k, {}, {}, p.topology, p.table, p.rtt, p.tpd, light_s_per_demand=p.light_s,
                                       device_s_per_demand=p.device_s)
        self.k = k

    def record(self, req, t_arrival: float, plan, reason, t_admit, route, *, stages=None, parent_route=None):
        """Log one arrival and its decision on its origin's line; returns the ``Decision``."""
        from src.measurement.epoch_log import Arrival, Decision, MenuEntry

        self.tick(self.clock.index(t_arrival))
        a = Arrival(req.req_id, req.agent_id, req.template, req.origin, req.value, req.deadline_ms, req.sovereign,
                    [], req.parent_id, None, t_arrival, None if stages is None else tuple(stages))
        routes = (admissible_routes(a, self.placer.topology, fragment=parent_route) if parent_route is not None
                  else [] if stages is not None
                  else admissible_routes(a, self.placer.topology, gov0=self.placer.gov0))
        a = dataclasses.replace(a, menu=[MenuEntry("/".join(r.key), r.blocks) for r in self.view.menu(a, routes)])
        rid = None if plan is None else route if isinstance(route, str) else "/".join(route.key)
        d = Decision(req.req_id, rid, None, None, reason, dict(plan or {}), price_age_ms=0.0, t_admit=t_admit)
        line = self.lines[req.origin]
        self.origin_of[req.req_id] = req.origin
        line.arrivals.append(a)
        line.decisions.append(d)
        return d

    def note_stale(self) -> None:
        """The placer's stale VMs as of now, on every open line (the detection delay is read from these)."""
        for line in self.lines.values():
            if not self.placer.stale <= set(line.stale_peers):
                line.stale_peers[:] = sorted(set(line.stale_peers) | self.placer.stale)

    def _split(self, events) -> dict[str, list[dict]]:
        """domain -> its events: a commit's stages split by their VMs' domains, other ops on each named VM's."""
        dom, out = self.placer.domain_of, defaultdict(list)
        for e in events:
            e = dict(e)
            if e["op"] == "commit":
                by = defaultdict(dict)
                for sid, (vm, sec) in e["stages"].items():
                    by[dom[vm]][sid] = [vm, sec]
                for d, st in by.items():
                    out[d].append({**e, "stages": st})
            else:
                for d in dict.fromkeys(dom[v] for v in e.pop("vms")):
                    out[d].append(e)
        return out

    # -- the v2 stage CSV (V-7, G-b, G-c's completions), as the DomainBroker hosts write it

    def plan(self, pipeline_id: str, vm_plan: Mapping[str, str], req_id: str) -> None:
        """The admitted stages' VMs; their rows carry ``req_id`` (the arrival's or the fragment's)."""
        info, t = self.stage_info.setdefault(pipeline_id, {}), time.time()
        info.update({sid: {"req": req_id, "vm": vm, "t_admit": t} for sid, vm in vm_plan.items()})

    def done_at(self, pipeline_id: str, stage_id: str, t: float) -> None:
        """A stage's result (or its revocation) reached the broker at ``t``: its successors may be ready."""
        self.finished.setdefault(pipeline_id, {})[stage_id] = t

    def dispatched(self, pipeline_id: str, stage_id: str, t: float, preds=()) -> None:
        """The stage found ready at ``t``; ready since its admission or its last predecessor's ``done_at``."""
        info = self.stage_info.get(pipeline_id, {}).get(stage_id)
        if info is not None:
            done = self.finished.get(pipeline_id, {})
            info.update(t_dispatch=t, t_ready=max([info["t_admit"], *(done[p] for p in preds if p in done)]))

    def sent(self, pipeline_id: str, stage_id: str, t: float) -> None:
        info = self.stage_info.get(pipeline_id, {}).get(stage_id)
        if info is not None:
            info["t_send"] = t

    def drop(self, pipeline_id: str, success: bool = False) -> None:
        """The pipeline ended: its end goes on its origin's line as the DomainBroker logs it (a ``complete``
        segment event), so realised utility is measured alike for every arm."""
        info = self.stage_info.get(pipeline_id)
        req = next(iter(info.values()))["req"] if info else None
        if req in self.origin_of:
            t = self.now()
            self.tick(self.clock.index(t))
            line = self.lines.get(self.origin_of[req])  # None once the lines were flushed at shutdown
            if line is not None:
                line.segments.append({"req_id": req, "domain": line.domain, "event": "complete", "success": success,
                                      "t": t})
        self.stage_info.pop(pipeline_id, None)
        self.finished.pop(pipeline_id, None)

    def stage_result(self, pipeline_id: str, stage_id: str, row: Mapping, req_id: str | None = None) -> None:
        """One ``stages-<domain>.csv`` row (``domain_broker.stage_row``), the domain that of the stage's VM;
        ``row``: vm, backend, model_sha256, ms, server_ms, success, t_dispatch (the dispatch epoch's time) and
        server_t0, server_t1; G-e's columns follow the DomainBroker's (``DISPATCH_COLUMNS``)."""
        import csv

        from src.broker.domain_broker import STAGE_COLUMNS, stage_row

        if self.run_dir is None:
            return
        info = self.stage_info.get(pipeline_id, {}).get(stage_id) or {"req": req_id or pipeline_id, "vm": row.get("vm")}
        row = {**row, "vm": row.get("vm") or info["vm"]}
        t = row.get("t_dispatch") if row.get("t_dispatch") is not None else info.get("t_dispatch")
        d = self.placer.domain_of[row["vm"]]
        out = stage_row(req_id or info["req"], stage_id, d, row, self.clock.index(self.now() if t is None else t))
        out.update(t_ready=row.get("t_ready", info.get("t_ready")), t_send=row.get("t_send", info.get("t_send")),
                   server_t0=row.get("server_t0"),
                   server_t1=row.get("server_t1"))
        cols = (*STAGE_COLUMNS, *DISPATCH_COLUMNS)
        if self.placer.mode == "sl":  # every SL record is labelled (15 section 3.3)
            cols, out = (*cols, "outside_proved_region"), {**out, "outside_proved_region": True}
        path = self.run_dir / f"stages-{d}.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if new:
                w.writeheader()
            w.writerow(out)

    def flush(self) -> None:
        for d, rec in self.lines.items():
            if d in self.logs:
                self.logs[d].write(rec)
        self.lines = {}


# ---------------------------------------------------------------------------
# Loading the measured inputs from the deploy files
# ---------------------------------------------------------------------------


def service_table_from_curves(curve_paths: Mapping[str, object], stage_models: Mapping[str, str],
                              tokens_per_demand: float) -> dict:
    """vm -> stage key -> the bench curve's mean seconds at that stage's model and size."""
    from src.worker.backends import load_service_curve
    keys = {stage_key(s, tokens_per_demand): s.stage_type for f in TEMPLATES.values()
            for s in f().stages.values() if stage_class(s) == "model"}
    table = {}
    for vm, path in curve_paths.items():
        curve = load_service_curve(path)
        table[vm] = {k: curve.mean_s(stage_models[st], k[1]) for k, st in keys.items()}
    return table


def rtt_min_from_wan(path, rtt_ms: float | None = None) -> dict[frozenset, float]:
    """deploy/wan.yaml round trips (ms) as the menu's RTT minima in seconds, keyed by domain pair; ``rtt_ms`` (the
    run's ``WAN_RTT_MS``, E-R) sets every pair's."""
    pairs = (yaml.safe_load(Path(path).read_text()) or {}).get("pairs") or {}
    return {frozenset(k.split("-")): (v["rtt_ms"] if rtt_ms is None else rtt_ms) / 1000.0 for k, v in pairs.items()}


def wan_rtt_ms(env: Mapping[str, str] = os.environ) -> float | None:
    """The run's every-pair round trip (``WAN_RTT_MS``; empty or unset: deploy/wan.yaml's table)."""
    return float(env["WAN_RTT_MS"]) if env.get("WAN_RTT_MS") else None


def placer_from_env(mode: str, env: Mapping[str, str] = os.environ) -> CentralisedPlacer:
    """The broker's placer from the files the runner delivers (deploy/), knobs from the env."""
    import json

    from src.inference.server import load_models_yaml
    from src.market.ablation import Flags

    topo = load_topology(env.get("TOPOLOGY_FILE", "deploy/topology.yaml"))
    cap_dir = Path(env.get("CAPACITY_DIR", "deploy/capacity"))
    vms = sorted(set(e.vm for e in topo.edges.values()) | {v for c in topo.clouds.values() for v in c.vms})
    paths = {vm: cap_dir / f"{vm}.json" for vm in vms}
    p_star = {vm: int(json.loads(p.read_text())["p_star"]) for vm, p in paths.items()}
    tpd = float(env.get("WORKER_INFERENCE_TOKENS_PER_DEMAND", "256.0"))
    models = load_models_yaml(env.get("WORKER_INFERENCE_MODEL_MAP", "deploy/models.yaml")).stage_types
    # RTT minima: the centre's probes (observe_rtt); wan.yaml only for a pair the centre's host does not cross
    return CentralisedPlacer(
        topo, p_star, float(env.get("EPOCH_S", "2.0")), service_table_from_curves(paths, models, tpd),
        rtt_min_from_wan(env.get("WAN_FILE", "deploy/wan.yaml"), wan_rtt_ms(env)), tpd, mode=mode,
        gov0=Flags.from_env(env).gov0,
        light_s_per_demand=float(env.get("WORKER_LIGHT_MS_PER_DEMAND", "100.0")) / 1000.0,
        stale_peer_epochs=int(env.get("STALE_PEER_EPOCHS") or DEFAULT_STALE_PEER_EPOCHS))
