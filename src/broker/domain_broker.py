"""The v2 domain broker service (07b V4, V4b; 15 section 1).

One ``DomainBroker`` per domain of ``deploy/topology.yaml``: edge sites E1, E2
(own ingress) and cloud domain C (the clearer, root of the nested tree). It
hosts the in-process market components behind HTTP:

- v1 worker wire protocol, reused: ``POST /register`` (a worker's ``domain_id``
  label "dN" is VM vmN's, mapped to its topology domain; 12-PLAN V1p ruling 1),
  ``POST /result``, ``GET /health``; stages go to workers by ``POST /execute``
  with ``result_url`` = this broker.
- ``GET /config``: the resolved configuration and ablation flags (C-S7).
- ``GET /rtt``: the measured RTT table (C-S5), fed by ``probe_rtt``.
- ``POST /v2/export``: peer Exports in. Each tick k the broker computes its export
  and block prices (``DomainHost.tick``) and pushes one Export per peer (the
  clearer is a peer), tagged with k.
- ``POST /v2/submit``: the generators' ingress, a request (template, origin,
  value, deadline, sovereign tag) or a W5 event (revoke or append) on an
  admitted request. Posted arms (DEP, MKT0, DEPF and the switches) decide at arrival;
  EXA and CBBA hold epoch-k arrivals and decide at tick k + 1 under tag k + 1.
- Broker-to-broker: ``/v2/reserve``, ``/v2/alive``, ``/v2/commit``, ``/v2/abort``
  (the atomic two-phase route reservation, coordinated by the origin edge),
  ``/v2/segment`` (a route segment hand-off), ``/v2/complete``,
  ``/v2/release``, ``/v2/revoke``, ``/v2/fragment`` (an append's recipe for
  the leaf host's next tick), ``/v2/bids`` (EXA ingress to clearer) and
  ``/cbba/round`` (CBBA consensus messages).

Concurrency. The market code (``admission``, ``exact``, ``cbba``) is
synchronous and CPU-bound (counts, LPs); it runs in worker threads so the event
loop keeps serving ``/result`` and peers. A peer domain appears to it as a
``PeerHost``: tick state from the peer's latest Export, Reserve/Commit/Abort as
blocking HTTP calls scheduled on the loop. The local ``DomainHost`` is only ever
touched through a lock, and never from the loop thread.

Pipelines. The origin edge runs the DU segment on its device executor (sleep
demand x ``device_s_per_demand``, no exported capacity), then hands the
remaining segments to the first market host; each host dispatches its stages
to its own workers (model stages to the VM their commit assigned), releases its
slot when its segment ends and hands the rest to the next host, the last one
reporting to the origin (``/v2/complete``). A failed stage is re-placed once
inside its host domain, the re-placement logged.

Data plane (12-PLAN section 13 package 1; ``DATA_PLANE``). The above is ``broker``. Under ``direct`` (the default)
the origin builds the committed route plan at launch (every market stage with its host domain, its host broker and a
worker). Each domain's broker chooses the workers of its own stages at Commit (a model stage on the VM the commit
assigned, a light stage anywhere in the domain) and returns only those endpoints in its Commit reply, so no worker
inventory crosses a domain boundary. After the DU segment the origin sends the plan to the first stages' workers.
Each worker forwards its output straight to its successors' workers and reports the stage to its host broker, which
keeps the ledger (``complete_stage``), the stage CSV, the release at the segment's end and the completion to the
origin. A fragment still waits at its leaf host for the parent's ``after``
stages, which then sends its plan. A revocation asks the stage's worker to skip it (refused once started). A worker
that cannot reach the next hop reports it, and the host runs the failure release.

Inter-broker calls go through the injected ``httpx.AsyncClient``, so tests run
three brokers and their workers in one process over an ASGI router.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import csv
import dataclasses
import itertools
import logging
import os
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping, Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request

from src.broker import admission as adm
from src.broker import health_safety
from src.broker.b1_v2 import DISPATCH_COLUMNS
from src.broker.diag import NODIAG, Diag
from src.broker.models import RegisterRequest, RegisterResponse, StageResultRequest
from src.broker.route_dispatch import segments, stage_assignment
from src.market.ablation import Flags
from src.market.allocators import DEFAULT_LIGHT_S_PER_DEMAND, EpochView
from src.market.cbba import DEFAULT_MAX_ROUNDS
from src.market.defaults import DEFAULT_STALE_PEER_EPOCHS
from src.market.export import ServiceTable, block_recipes
from src.market.pricing import DEFAULT_MAX_FACTOR
from src.market.routes import TEMPLATES, Route, Topology, is_cloud_bound
from src.measurement.epoch_clock import EpochClock
from src.measurement.epoch_log import EpochLog, EpochRecord, block_id, export_message, parse_block
from src.measurement.rtt import RttTable
from src.measurement.traffic import Inbound, TrafficLog
from src.pipeline.dag import Stage
from src.workload.schedules import DynamicEvent, OfferedRequest
from src.market.defaults import SERVER_KEEP_ALIVE_S

log = logging.getLogger(__name__)

BATCHED = ("exact", "cbba", "hormone")  # arms that hold epoch-k arrivals to tick k + 1


# ------------------------------------------------------------------ topology


def vm_of_label(label: str) -> str:
    """A worker's domain label: "d4" is vm4's (the vmN env files' BROKER_DOMAIN); a VM name passes through."""
    return f"vm{label[1:]}" if label[:1] == "d" and label[1:].isdigit() else label


def domain_of_vm(topology: Topology, vm: str) -> Optional[str]:
    for e, site in topology.edges.items():
        if site.vm == vm:
            return e
    return next((c for c, cloud in topology.clouds.items() if vm in cloud.vms), None)


def blocks_of(domain: str, topology: Topology) -> list:
    return [(domain, "cb"), (domain, "eo")] if domain in topology.edges else [(domain, "all")]


def route_of(route_id: str, topology: Topology) -> Route:
    """A cloud-bound or edge-only route from its id "template/origin/edge/kind"."""
    template, origin, edge, kind = route_id.split("/")
    if kind == "cb":
        return Route(template, origin, edge, kind, ((edge, "cb"), (topology.edges[edge].parent, "all")))
    if kind == "eo":
        return Route(template, origin, edge, kind, ((edge, "eo"),))
    raise ValueError(f"route {route_id!r}: a fragment route is not recoverable from its id")


# ------------------------------------------------------------------ wire codecs


def enc_route(r: Route) -> dict:
    return {"template": r.template, "origin": r.origin, "edge": r.edge, "kind": r.kind,
            "blocks": [block_id(b) for b in r.blocks]}


def dec_route(d: Mapping) -> Route:
    return Route(d["template"], d["origin"], d["edge"], d["kind"], tuple(parse_block(b) for b in d["blocks"]))


def enc_request(r: OfferedRequest) -> dict:
    """A request on the wire; its W5 event travels separately (``/v2/submit`` event)."""
    return dataclasses.asdict(dataclasses.replace(r, event=None))


def dec_request(d: Mapping) -> OfferedRequest:
    return OfferedRequest(**{**d, "event": None})


def dec_stage(d: Mapping) -> Stage:
    return Stage(**d)


def dec_event(d: Mapping) -> DynamicEvent:
    return DynamicEvent(d["kind"], d.get("delay_frac", 0.0), d.get("stage_id"),
                        tuple(dec_stage(s) for s in d.get("stages") or ()), tuple(d.get("after") or ()),
                        dec_request(d["fragment"]) if d.get("fragment") else None)


def enc_item(item) -> dict:
    """A request or an append's ``Fragment`` (EXA bids, CBBA tasks)."""
    if isinstance(item, adm.Fragment):
        return {"fragment": {"request": enc_request(item.request), "parent_route": enc_route(item.parent_route),
                             "route": enc_route(item.route), "stages": [dataclasses.asdict(s) for s in item.stages],
                             "epoch": item.epoch, "after": list(item.after)}}
    return {"request": enc_request(item)}


def dec_item(d: Mapping):
    if "fragment" in d:
        f = d["fragment"]
        return adm.Fragment(dec_request(f["request"]), dec_route(f["parent_route"]), dec_route(f["route"]),
                            tuple(dec_stage(s) for s in f["stages"]), f["epoch"], tuple(f.get("after") or ()))
    return dec_request(d["request"])


def _req(item):
    return item.request if isinstance(item, adm.Fragment) else item


def _remaining(item, waited_ms: float):
    """The item with its remaining deadline after a batching wait (a fragment's request carries it)."""
    req = _req(item)
    req = dataclasses.replace(req, deadline_ms=req.deadline_ms - waited_ms)
    return dataclasses.replace(item, request=req) if isinstance(item, adm.Fragment) else req


# ------------------------------------------------------------------ stage CSV (V4c item 4)

STAGE_COLUMNS = ("pipeline", "stage", "domain", "vm", "backend", "model_sha256", "service_ms", "queue_ms", "epoch",
                 "success")


def stage_row(req_id: str, sid: str, domain: str, row: Mapping, epoch: int) -> dict:
    """service_ms is the inference server's own time where it reports one (endpoint stages); queue_ms is the rest of
    the worker-measured call (server limiter wait plus loopback HTTP); light, device and sleep stages have no queue.
    ``epoch`` is the dispatch epoch; the G-e columns (``DISPATCH_COLUMNS``) are empty where a stage has none."""
    server = row.get("server_ms")
    return {"pipeline": req_id, "stage": sid, "domain": domain, "vm": row.get("vm", ""), "backend": row.get("backend", ""),
            "model_sha256": row.get("model_sha256", ""), "service_ms": row["ms"] if server is None else server,
            "queue_ms": 0.0 if server is None else row["ms"] - server, "epoch": epoch, "success": row.get("success"),
            **{c: row.get(c) for c in DISPATCH_COLUMNS}}


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class DomainConfig:
    domain: str
    topology: Topology
    capacity_s: Mapping[str, float]  # C_v = P*_v x Delta per VM (any superset of this domain's VMs)
    table: ServiceTable  # s-hat per VM and stage key, every VM of the topology (menus span domains)
    tokens_per_demand: float
    peers: Mapping[str, str] = field(default_factory=dict)  # every other broker: domain -> base URL
    self_url: str = ""
    clock: EpochClock = EpochClock(0.0)
    flags: Flags = Flags()
    run_dir: Optional[str] = None
    run_id: str = ""
    rtt_k: int = 5
    rtt_probes: int = 3  # probes per peer per epoch
    onset: float = 0.0
    max_factor: float = DEFAULT_MAX_FACTOR
    ttl_s: float = adm.DEFAULT_TTL_S
    count_budget_s: Optional[float] = adm.CLOUD_COUNT_BUDGET_S
    device_s_per_demand: float = DEFAULT_LIGHT_S_PER_DEMAND
    light_s_per_demand: float = DEFAULT_LIGHT_S_PER_DEMAND
    cbba_max_rounds: int = DEFAULT_MAX_ROUNDS
    cbba_parallelism: float = 1.0
    hba_seed: int = 0  # HBA: the shared consensus-disturbance seed; edge i draws its pods from hba_seed + 1 + i
    stale_peer_epochs: int = DEFAULT_STALE_PEER_EPOCHS  # a peer whose last Export is older than this x Delta: no route
    hba_epoch_steps: int = 16  # HBA: CBRA rounds per epoch (src.market.hba DEVIATION 9); ~55 ms a round on 5GTN
    http_timeout_s: float = 10.0
    dispatch_timeout_s: float = 120.0
    health_check_interval_s: float = 5.0  # worker liveness, as the centralised broker's (neural_broker)
    health_check_max_failures: int = 3
    # V-5 (12-PLAN V15 ruling 1): the templates the run offers; their recipes (plus pending fragments) are the
    # blocks' recipe sets, so a single-template run exports single-recipe blocks
    templates: tuple[str, ...] = tuple(TEMPLATES)
    diag: bool = False  # NPS_DIAG=1: per-epoch control-loop timing, diag-{domain}.jsonl (src.broker.diag)
    exa_interval_s: Optional[float] = None  # EXA-I: clear every I s inside the epoch's window; None = Delta

    def __post_init__(self) -> None:
        adm.exa_subs(self.clock.delta_s, self.exa_interval_s)  # I must be Delta / n
        if self.domain not in self.topology.edges and self.domain not in self.topology.clouds:
            raise ValueError(f"domain {self.domain!r} is not in the topology")
        unknown = set(self.templates) - set(TEMPLATES)
        if unknown or not self.templates:
            raise ValueError(f"offered templates {sorted(unknown) or '(none)'}: valid {sorted(TEMPLATES)}")

    @property
    def role(self) -> str:
        return "edge" if self.domain in self.topology.edges else "cloud"

    @property
    def clearer(self) -> str:
        """One broker clears EXA for every edge: the first cloud (C on the testbed; C1 in a nested shape)."""
        return next(iter(self.topology.clouds))

    @property
    def vms(self) -> tuple[str, ...]:
        t = self.topology
        return (t.edges[self.domain].vm,) if self.role == "edge" else tuple(t.clouds[self.domain].vms)

    def resolved(self) -> dict:
        return {"domain": self.domain, "role": self.role, "clearer": self.clearer, "vms": list(self.vms),
                "self_url": self.self_url, "peers": dict(self.peers), "epoch_t0": self.clock.t0,
                "epoch_s": self.clock.delta_s, "tokens_per_demand": self.tokens_per_demand,
                "capacity_s": {v: self.capacity_s[v] for v in self.vms}, "flags": self.flags.record(),
                "run_id": self.run_id, "run_dir": None if self.run_dir is None else str(self.run_dir),
                "rtt_k": self.rtt_k, "rtt_probes": self.rtt_probes, "onset": self.onset,
                "max_factor": self.max_factor, "ttl_s": self.ttl_s, "count_budget_s": self.count_budget_s,
                "device_s_per_demand": self.device_s_per_demand, "light_s_per_demand": self.light_s_per_demand,
                "cbba_max_rounds": self.cbba_max_rounds, "cbba_parallelism": self.cbba_parallelism,
                "hba_seed": self.hba_seed, "hba_epoch_steps": self.hba_epoch_steps,
                "stale_peer_epochs": self.stale_peer_epochs, "templates": list(self.templates),
                "exa_interval_s": self.exa_interval_s}


def _tag_of(key: tuple) -> int:
    """The tag an EXA clearing (epoch k, sub j) reserves under: k + 1 at the tick clearing, k at a sub clearing."""
    k, sub = key
    return k if sub else k + 1


# ------------------------------------------------------------------ hosts as the market code sees them


class RoundTimeout(TimeoutError):
    """An all-to-all CBBA or HBA round that missed its epoch bound: which round, and who had not sent."""

    def __init__(self, path: str, k: int, key: str, missing: list) -> None:
        super().__init__(f"{path} {k}/{key}: no message from {missing}")
        self.key, self.missing = key, list(missing)


def _no_stop_iteration(fn, *a, **kw):
    """``fn(*a, **kw)`` for an executor: asyncio cannot set StopIteration on a future (it logs a TypeError in a loop
    callback and the await never returns), so it is raised as a RuntimeError."""
    try:
        return fn(*a, **kw)
    except StopIteration as exc:
        raise RuntimeError(f"{getattr(fn, '__qualname__', fn)} raised StopIteration") from exc


class _Stamp:
    """ASGI: stamps when the event loop took the request (``nps_t0``, perf_counter), for NPS_DIAG."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope["nps_t0"] = time.perf_counter()
        return await self.app(scope, receive, send)


class LockedHost:
    """The local ``DomainHost`` with every method call under one lock (threads and HTTP handlers share it)."""

    def __init__(self, host: adm.DomainHost, diag=NODIAG) -> None:
        self.raw, self.diag = host, diag
        self._lock = threading.RLock()

    def __getattr__(self, name):
        v = getattr(self.raw, name)
        if not callable(v):
            return v

        def locked(*a, **kw):
            t = time.perf_counter()
            with self._lock:
                self.diag.note("lock_wait", time.perf_counter() - t)
                return v(*a, **kw)

        return locked


class PeerHost:
    """A peer domain's host: tick state from its latest Export; two-phase calls over HTTP (blocking, thread side)."""

    def __init__(self, domain: str, url: str, topology: Topology, flags: Flags, call: Callable[[str, str, dict], dict],
                 got: dict | None = None):
        self.domain, self.url, self.flags, self._call = domain, url, flags, call
        self.got = {} if got is None else got  # req id -> {stage id: [node, vm, url]} its Commits returned (direct)
        self._req_of: dict[str, str] = {}  # hold id -> req id, from Reserve to Commit or Abort
        self.blocks = blocks_of(domain, topology)
        self.epoch: Optional[int] = None
        self.t_tick: Optional[float] = None
        self.counts: dict = {}
        self.full: dict = {}
        self.prices: dict = {}
        self.reserve_prices: dict = {}
        self.rtt_min_ms: dict[str, float] = {}
        self.stage_prices: dict[str, float] = {}  # SL
        self.residual_at_tick: dict[str, float] = {}  # SL

    def update(self, msg: Mapping) -> None:
        if self.epoch is not None and msg["epoch"] < self.epoch:
            return  # a reordered, older Export
        blocks = {parse_block(b): v for b, v in msg["blocks"].items()}
        self.epoch, self.t_tick = msg["epoch"], msg["t_sent"]
        self.counts = {b: v["count"] for b, v in blocks.items()}
        self.full = {b: v["full"] for b, v in blocks.items()}
        self.prices = {b: v["price"] for b, v in blocks.items()}
        self.reserve_prices = {b: v.get("reserve") for b, v in blocks.items()}
        self.rtt_min_ms = dict(msg.get("rtt_min_ms") or {})
        self.stage_prices = dict(msg.get("stage_type_posted_price") or {})
        self.residual_at_tick = dict(msg.get("residuals_s") or {})

    def call(self, path: str, body: dict) -> dict:
        return self._call(self.url, path, body)

    def reserve(self, block, req_id: str, tag: int, *, request=None, route: Route | None = None):
        body = {"block": block_id(block), "req_id": req_id, "tag": tag,
                "request": None if request is None else {"sovereign": bool(request.sovereign), "origin": request.origin},
                "route": None if route is None else enc_route(route)}
        return self._reserve(body)

    def _reserve(self, body: dict):
        try:
            r = self.call("/v2/reserve", body)
        except httpx.HTTPError as exc:
            log.warning("Reserve %s at %s failed: %s", body["req_id"], self.domain, exc)
            return None, "capacity"
        if r["hold"] is not None:
            self._req_of[r["hold"]] = body["req_id"]
        return r["hold"], r["reason"]

    def reserve_stages(self, stages, req_id: str, tag: int, *, request=None):
        body = {"stages": [dataclasses.asdict(s) for s in stages], "req_id": req_id, "tag": tag,
                "request": None if request is None else {"sovereign": bool(request.sovereign), "origin": request.origin}}
        return self._reserve(body)

    def alive(self, hid: str) -> bool:
        try:
            return self.call("/v2/alive", {"hold": hid})["alive"]
        except httpx.HTTPError:
            return False

    def abort(self, hid: str) -> None:
        self._req_of.pop(hid, None)
        try:
            self.call("/v2/abort", {"hold": hid})
        except httpx.HTTPError as exc:  # the hold lapses at its ttl
            log.warning("Abort %s at %s failed: %s", hid, self.domain, exc)

    def commit(self, hid: str, stages) -> dict[str, str] | None:
        """The stage VMs; the workers the peer chose for its stages (direct data plane) go to ``got``."""
        rid = self._req_of.pop(hid, None)
        try:
            r = self.call("/v2/commit", {"hold": hid, "stages": [dataclasses.asdict(s) for s in stages]})
        except httpx.HTTPError as exc:  # a lost Commit fails the route (reserve_route unwinds the others)
            log.warning("Commit %s at %s failed: %s", hid, self.domain, exc)
            return None
        if r["stage_vms"] is not None and r.get("endpoints") and rid is not None:
            self.got.setdefault(rid, {}).update(r["endpoints"])
        return r["stage_vms"]

    def uncommit(self, req_id: str) -> None:
        self.got.pop(req_id, None)
        try:
            self.call("/v2/uncommit", {"req_id": req_id})
        except httpx.HTTPError as exc:
            log.warning("Uncommit %s at %s failed: %s", req_id, self.domain, exc)


class OwnHost(LockedHost):
    """The broker's local host as the market code sees it: a Commit also picks this domain's workers for the
    committed stages (``DomainBroker.commit_here``), recorded for the launch like a peer's Commit reply."""

    def __init__(self, broker: "DomainBroker") -> None:
        super().__init__(broker.domain_host, broker.diag)
        self.broker = broker

    def commit(self, hid: str, stages) -> dict[str, str] | None:
        got = self.broker.commit_here(hid, stages)
        if got is None:
            return None
        rid, vms, eps = got
        if eps:
            self.broker._got.setdefault(rid, {}).update(eps)
        return vms

    def uncommit(self, req_id: str) -> None:
        self.broker._got.pop(req_id, None)
        self.broker._chosen.pop(req_id, None)
        with self._lock:
            self.raw.uncommit(req_id)


# ------------------------------------------------------------------ run state


@dataclass
class WorkerRef:
    node_id: str
    vm: str
    url: str


@dataclass
class Pipeline:
    """An admitted request at its origin edge."""

    item: object  # OfferedRequest or adm.Fragment
    route: Route
    segments: list  # [(domain, [Stage])], route order, "local" first if any
    edges: list  # [(source, target)] intra-pipeline
    t_admit: float
    plan: Optional[dict] = None  # direct data plane: the committed route plan (route_dispatch.stage_assignment)


@dataclass
class SegmentRun:
    """One route segment at its host."""

    req_id: str
    origin: str
    stages: dict  # stage id -> Stage, this segment
    preds: dict  # stage id -> predecessor ids
    stage_vms: dict
    rest: list  # the remaining segments, wire form
    edges: list
    t_start: float
    t_admit: float = 0.0  # admission at the origin (G-e: a root stage is ready then)
    t_done: dict = field(default_factory=dict)  # stage id -> done time, earlier segments' included (G-e)
    after: Optional[Mapping] = None  # a fragment's parent stages it waits for
    started: set = field(default_factory=set)
    finished: set = field(default_factory=set)
    skipped: set = field(default_factory=set)
    attempts: dict = field(default_factory=lambda: defaultdict(int))
    rows: dict = field(default_factory=dict)
    failed: bool = False
    over: bool = False
    plan: Optional[dict] = None  # direct data plane: the workers run the stages, this host keeps the books
    sent: bool = False  # direct: the plan went to the segment's first workers


# ------------------------------------------------------------------ the broker


class DomainBroker:
    def __init__(self, config: DomainConfig, *, client: httpx.AsyncClient | None = None,
                 now: Callable[[], float] = time.time, rtt: RttTable | None = None) -> None:
        self.config = c = config
        self.domain, self.topology, self.flags = c.domain, c.topology, c.flags
        self.now = now
        self.rtt = rtt or RttTable(k=c.rtt_k)
        self.client = client
        recipes = block_recipes(c.topology, {t: TEMPLATES[t] for t in c.templates}, c.tokens_per_demand)
        self.domain_host = adm.DomainHost(
            c.domain, c.topology, c.capacity_s, c.table, recipes, tokens_per_demand=c.tokens_per_demand,
            onset=c.onset, max_factor=c.max_factor, count_budget_s=c.count_budget_s if c.role == "cloud" else None,
            ttl_s=c.ttl_s, now=now, run_id=c.run_id, epoch_s=c.clock.delta_s, flags=c.flags)
        self.diag = Diag(Path(c.run_dir) / f"diag-{c.domain}.jsonl") if c.diag and c.run_dir is not None else NODIAG
        # direct data plane: req id -> {stage id: [node, vm, url]}, the workers each Commit of this broker's route
        # chose (popped at launch; the clearer hands them on with its award), and, as a host, what this broker placed
        # on its own workers: req id -> (origin, endpoints) until the segment ends here or the pipeline is released
        self._got: dict[str, dict] = {}
        self._chosen: dict[str, tuple] = {}
        self._worker_domain: dict[str, str] = {}  # a peer worker's url -> its domain, from Commit replies (traffic)
        self.host = OwnHost(self)
        self._host_pool = concurrent.futures.ThreadPoolExecutor(4, thread_name_prefix=f"host-{self.domain}")
        # the tick never waits on a peer, so admissions blocked on a cut peer cannot delay it (first testbed smoke)
        self._tick_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"tick-{self.domain}")
        self.peers = {d: PeerHost(d, u, c.topology, c.flags, self._call_sync, self._got) for d, u in c.peers.items()}
        self.workers: dict[str, WorkerRef] = {}
        self._worker_failures: dict[str, int] = {}
        self._dead: set[str] = set()
        self._rr = itertools.count()
        self._log = EpochLog(c.run_dir, c.domain) if c.run_dir is not None else None
        self._exa_log = EpochLog(c.run_dir, "exa") if c.run_dir is not None and c.domain == c.clearer else None
        self.traffic = (TrafficLog(c.run_dir, c.domain, "SL2" if c.flags.sl else c.flags.allocator,
                                   epoch_of=c.clock.index, now=now) if c.run_dir is not None else None)
        self._rec: Optional[EpochRecord] = None
        self._last_tick: Optional[int] = None
        self._inflight: dict[int, int] = {}  # id(record) -> posted decisions in flight on it
        self._unwritten: dict[int, EpochRecord] = {}  # closed records waiting for those decisions
        self._closing: Optional[EpochRecord] = None  # epoch k - 1's line while tick k runs (not yet written)
        self._pending: dict[int, list] = {}  # tag -> (arrival, decision) decided before that epoch's line opened
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._tasks: set = set()
        # origin edge
        self.pipelines: dict[str, Pipeline] = {}
        self.completed: dict[str, dict] = {}
        self._releasing: set[str] = set()  # failed pipelines whose release fan-out is still in flight (drain waits)
        self._due: list[adm.Fragment] = []  # appends waiting for their bid epoch
        self._offered: dict[int, list] = defaultdict(lambda: [0, 0])  # epoch -> [cloud-bound, edge-only] arrivals
        self._waiters: dict[str, asyncio.Future] = {}  # batched arms: submits waiting for their decision
        self.ingress = adm.ExactIngress(c.clock.index)
        self._exa_subs = adm.exa_subs(c.clock.delta_s, c.exa_interval_s)  # EXA-I sub offsets, () without I
        # every host
        self.segs: dict[str, SegmentRun] = {}
        self._skip: dict[str, set] = defaultdict(set)  # revocations that arrived before their segment
        self._fragments: list[tuple[int, Route, tuple]] = []  # (tick, leaf route, stages) for this host's recipes
        # fragment precedence (V4b ruling 3): a fragment's segment waits for its parent's ``after`` stages here
        # req id -> stage id -> done time; ponytail: kept for the run, prune at parent release if big
        self._done: dict[str, dict] = defaultdict(dict)
        self._failed: set = set()  # parents released after a failure
        self._waiting: dict[str, list] = defaultdict(list)  # parent id -> [(SegmentRun, after stage ids)]
        self._ended: set = set()  # direct: segments ended here (a late report does not reopen one)
        # clearer, keyed by (epoch, sub)
        self._bids: dict[tuple, dict[str, list]] = defaultdict(dict)
        self._clearing: dict[tuple, asyncio.Future | None] = {}  # None once the key's bids are taken
        self._finished: dict[tuple, asyncio.Event] = {}  # set when the key's clearing ended (its tag's next waits)
        self._tag_lock: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)  # one clearing of a tag at a time
        self._used: dict[int, Counter] = defaultdict(Counter)  # tag -> units its clearings awarded (EXA-I ledger)
        # CBBA
        self._cbba_in: dict[tuple, dict] = {}
        self._cbba_cv = threading.Condition()
        self._hba = None  # HBA: this agent's allocator (pools, hormone, generators persist across epochs)
        self._stopped = False

    # -------------------------------------------------------------- plumbing

    def _spawn(self, coro) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _post(self, url: str, path: str, body: dict, timeout: float | None = None) -> dict:
        try:
            r = await self.client.post(f"{url.rstrip('/')}{path}", json=body,
                                       timeout=timeout or self.config.http_timeout_s)
        except httpx.ReadTimeout as exc:  # the request went out whole, no reply came: on the log without one
            if self.traffic is not None:
                self.traffic.unreplied(exc.request, self.domain, self._domain_at(exc.request.url))
            raise
        self._observe(r)
        r.raise_for_status()
        return r.json()

    def _observe(self, r: httpx.Response) -> None:
        """Every outbound call goes on the traffic log (12-PLAN section 13 package 2), its receiver's domain from
        its URL."""
        if self.traffic is not None:
            self.traffic.observe(r, self.domain, self._domain_at(r.request.url))

    def _domain_at(self, url) -> str:
        """The domain of a broker or worker URL: a peer's (or this) broker, a worker registered here, or a worker a
        peer's Commit chose (direct data plane); "?" if unknown."""
        def key(u):
            u = httpx.URL(str(u))
            return u.host, u.port

        k = key(url)
        for d, u in {**self.config.peers, self.domain: self.config.self_url}.items():
            if u and key(u) == k:
                return d
        if any(key(w.url) == k for w in self.workers.values()):
            return self.domain
        return next((d for u, d in self._worker_domain.items() if key(u) == k), "?")

    def _call_sync(self, url: str, path: str, body: dict) -> dict:
        """Blocking HTTP from a market thread, run on the broker's loop (never call it on the loop thread)."""
        return self._run_sync(self._post(url, path, body))

    def _run_sync(self, coro):
        loop = self._loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is None or running is loop:
            coro.close()
            raise RuntimeError("broker loop not bound" if loop is None else "blocking peer call on the event loop thread")
        return asyncio.run_coroutine_threadsafe(coro, loop).result(self.config.http_timeout_s + 1)

    def _bind(self) -> None:
        self._loop = asyncio.get_running_loop()

    async def _thread(self, fn, *a, **kw):
        self._bind()
        return await asyncio.to_thread(_no_stop_iteration, fn, *a, **kw)

    async def _host_call(self, fn, *a, **kw):
        """A host-side two-phase call served for a peer's admission. It never waits on a peer, so it runs on its
        own pool: on the admissions' pool, two edges buying each other's blocks under burst load would each hold
        every thread waiting for the other's Reserve and deadlock until the HTTP timeout."""
        self._bind()
        return await asyncio.get_running_loop().run_in_executor(
            self._host_pool, lambda: _no_stop_iteration(fn, *a, **kw))

    def _hosts(self) -> dict:
        return {self.domain: self.host, **self.peers}

    @property
    def direct(self) -> bool:
        return self.flags.data_plane == "direct"

    def url_of(self, domain: str) -> str:
        return self.config.self_url if domain == self.domain else self.config.peers[domain]

    # -------------------------------------------------------------- epoch

    def close_record(self) -> None:
        """Write the open epoch's line (at shutdown; a tick closes it with ``_close`` once the next one is open)."""
        self._close(self._rec)
        self._rec = None
        if self.traffic is not None:
            self.traffic.close()
        self.diag.close()

    def _close(self, rec: Optional[EpochRecord]) -> None:
        if rec is not None and self._log is not None:
            if self._inflight.get(id(rec)):  # written when its last in-flight decision is logged
                self._unwritten[id(rec)] = rec
            else:
                self._log.write(rec)

    async def epoch_tick(self, k: int) -> EpochRecord:
        """Tick k: close epoch k - 1's line, compute export and prices, push one Export per peer, run the arm."""
        self._bind()
        t_entry = time.perf_counter()
        self.diag.open(k)
        # epoch k - 1's line stays open for decisions in flight until line k exists (logged by tag, below)
        self._closing, self._rec = self._rec, None
        due = [SimpleNamespace(route=r, stages=s) for t, r, s in self._fragments if t <= k]  # t < k: tick t skipped
        self._fragments = [x for x in self._fragments if x[0] > k]
        self._bind()
        done = [0.0]

        def tick(*a):
            t = time.perf_counter()
            try:
                return self.host.tick(*a)
            finally:
                done[0] = time.perf_counter()
                self.diag.note("tick_compute", done[0] - t)  # with the wait on the host's lock (lock_wait)

        rec = await asyncio.get_running_loop().run_in_executor(
            self._tick_pool, _no_stop_iteration, tick, k, self.split_weights(k), due)
        self.diag.note("tick_pickup", time.perf_counter() - done[0])  # the loop takes the computed tick back
        rtt_min, rtt_ewma = self.rtt.snapshot()
        skipped = [] if self._last_tick is None else list(range(self._last_tick + 1, k))
        self._last_tick = k
        self._rec = rec = dataclasses.replace(rec, rtt_min_ms=rtt_min, rtt_ewma_ms=rtt_ewma, skipped_epochs=skipped,
                                              stale_peers=sorted(self.stale_peers()))
        for arrival, d in self._pending.pop(k, []):
            self._append(rec, arrival, d)
        for t in [t for t in self._pending if t < k]:  # their epoch's line never opened (skipped tick)
            log.warning("%s: %d decisions of skipped epoch %d logged in %d", self.domain, len(self._pending[t]), t, k)
            for arrival, d in self._pending.pop(t):
                self._append(rec, arrival, d)
        closing, self._closing = self._closing, None
        with self.diag.span("close_write"):
            self._close(closing)
        msg = export_message(self.domain, k, rec.t_tick, rec.export, rec.full, rec.prices, rtt_min, rtt_ewma,
                             rec.reserve_prices)
        if self.flags.sl:  # stage items: the posted stage-type prices and the residual thread-seconds per VM
            msg.update(stage_type_posted_price=rec.stage_type_posted_price, residuals_s=rec.residuals_s,
                       outside_proved_region=True)
        self.diag.note("tick_to_push", time.perf_counter() - t_entry)
        await asyncio.gather(*(self._push_export(u, msg) for u in self.config.peers.values()))
        if self.config.role == "edge":
            await self._run_arm(k)
        return rec

    def split_weights(self, k: int) -> tuple[float, float]:
        """F2 split weights at tick k: the previous epoch's offered shares (cloud-bound, edge-only) at this ingress,
        (1, 1) if it offered nothing; logged on the tick line (``weights``)."""
        n = self._offered.pop(k - 1, None)
        for j in [j for j in self._offered if j < k - 1]:
            del self._offered[j]
        return (float(n[0]), float(n[1])) if n and sum(n) else (1.0, 1.0)

    async def _push_export(self, url: str, msg: dict) -> None:
        try:
            # bounded like the export wait: a push to a cut peer must not hold the tick past its epoch
            await self._post(url, "/v2/export", msg, timeout=min(self.config.http_timeout_s,
                                                                 self.config.clock.delta_s / 4))
        except httpx.HTTPError as exc:
            log.warning("%s: Export push to %s failed: %s", self.domain, url, exc)

    async def await_exports(self, k: int, wait_s: float, poll_s: float = 0.002) -> set:
        """Peers whose tick-k Export arrived within ``wait_s`` (the clearer's wait cap)."""
        loop = asyncio.get_running_loop()
        end = loop.time() + wait_s
        while True:
            ready = {d for d, p in self.peers.items() if p.epoch == k}
            if len(ready) == len(self.peers) or loop.time() >= end:
                return ready
            await asyncio.sleep(poll_s)

    async def _run_arm(self, k: int) -> None:
        await self.await_exports(k, adm.exa_wait_s(self.config.clock.delta_s))
        due = [self._live_fragment(f, k) for f in self._due if f.epoch <= k]
        self._due = [f for f in self._due if f.epoch > k]
        due = [x for x in due if x is not None]
        if self.flags.allocator in BATCHED:  # a re-bid fragment clears one tick later than its leaf was told
            await asyncio.gather(*(self._send_recipe(f) for f, t in due if t < self.config.clock.start(k)))
        if self.flags.allocator == "exact":
            self.ingress._held += [adm.HeldArrival(f, t, k) for f, t in due]
            await self._exa_ingress(k - 1)
        elif self.flags.allocator in ("cbba", "hormone"):
            self.ingress._held += [adm.HeldArrival(f, t, k) for f, t in due]
            await (self._cbba_epoch(k - 1) if self.flags.allocator == "cbba" else self._hba_epoch(k - 1))
        else:
            for f, t in due:  # the wait for a live epoch is charged to the deadline, as a batching wait (F-12)
                await self._decide(_remaining(f, 1000 * (self.now() - t)))

    def _take_held(self, k: int) -> list:
        """Tick k + 1: the held arrivals of epoch k and of every skipped epoch before it (12-PLAN ruling 1). A
        skipped epoch's arrival or fragment goes to the arm, as a bid of epoch k, if its deadline has not lapsed;
        else it is rejected ``epoch_skipped``."""
        out = []
        for h in self.ingress.take(k):
            if h.epoch == k:
                out.append(h)
            elif 1000 * (self.now() - h.t_arrival) >= _req(h.request).deadline_ms:
                self._reject_skipped(h.request, h.t_arrival)
            else:
                f = h.request
                out.append(dataclasses.replace(
                    h, epoch=k, request=dataclasses.replace(f, epoch=k) if isinstance(f, adm.Fragment) else f))
        return out

    def _live_fragment(self, f, k: int):
        """(fragment, start of its bid) at tick k. A fragment whose epoch was skipped is re-bid in epoch k while its
        deadline allows, like any request (F-3; 12-PLAN ruling after 52d8e76); else rejected ``epoch_skipped``."""
        if f.epoch == k:
            return f, self.now()
        t = self.config.clock.start(f.epoch)
        if 1000 * (self.now() - t) >= f.deadline_ms:
            self._reject_skipped(f, t)
            return None
        return dataclasses.replace(f, epoch=k), t

    def _reject_skipped(self, item, t_arrival: float) -> None:
        req = _req(item)
        d = adm.Decision(req.req_id, None, None, None, "epoch_skipped", peer_export_age_ms=self.peer_ages_ms())
        self._log_decision(adm._probe(req, item if isinstance(item, adm.Fragment) else None, t_arrival,
                                      req.deadline_ms), d)
        self._resolve(dataclasses.asdict(d))

    async def run(self) -> None:
        """Production loop: tick at every epoch start of the shared clock; probe RTTs once per epoch, beside the tick.

        The tick label is always the shared clock's index at the tick (F-13): a tick that overruns its epoch skips
        the epochs it missed (logged) instead of ticking them late. A probe still running at the next epoch start
        is not restarted, so a hanging peer blocks neither the ticks nor the probes of the other peers.
        """
        self._bind()
        clock = self.config.clock
        k = clock.index(self.now())
        probe: Optional[asyncio.Task] = None
        health = asyncio.get_running_loop().create_task(self._health_loop())
        lag = asyncio.get_running_loop().create_task(self.diag.sample_lag()) if self.diag is not NODIAG else None
        try:
            while not self._stopped:
                while (wait := clock.start(k + 1) - self.now()) > 0:  # the loop's timer may wake a hair early
                    await asyncio.sleep(wait)
                nxt = max(k + 1, clock.index(self.now()))
                if nxt > k + 1:
                    log.warning("%s: epochs %d..%d skipped (tick %d overran)", self.domain, k + 1, nxt - 1, k)
                k = nxt
                if probe is None or probe.done():
                    probe = asyncio.get_running_loop().create_task(self.probe_rtt())
                if self._exa_subs and self.config.role == "edge" and self.flags.allocator == "exact":
                    self._spawn(self._exa_sub_ticks(k))
                await self.epoch_tick(k)
        finally:
            health.cancel()
            if lag is not None:
                lag.cancel()
            if probe is not None:
                probe.cancel()

    async def _health_loop(self) -> None:
        while not self._stopped:
            await asyncio.sleep(self.config.health_check_interval_s)
            try:
                await self.check_workers()
            except Exception:  # noqa: BLE001 - a failed sweep must not end liveness for the run
                log.exception("%s: worker sweep failed", self.domain)

    async def check_workers(self) -> None:
        """One liveness sweep, the centralised broker's rule: a worker failing ``health_check_max_failures``
        consecutive /health probes is dead (``health_safety``: broker-side errors do not count, one sweep evicts at
        most a quorum share). A dead worker leaves this domain's plans and its Export, and every pipeline stranded on
        a dead worker fails (a SIGKILLed worker never deregisters and never reports the stage it accepted)."""
        async def probe(n: str, w: WorkerRef):
            try:
                (await self.client.get(f"{w.url.rstrip('/')}/health", timeout=2.0)).raise_for_status()
                return n, True
            except Exception as exc:  # noqa: BLE001 - a silent worker is what the sweep detects
                return n, False if health_safety.is_worker_fault(exc) else None

        fleet, dead = dict(self.workers), []
        for n, ok in await asyncio.gather(*(probe(n, w) for n, w in fleet.items())):
            if ok:
                self._worker_failures.pop(n, None)
            elif ok is False:
                self._worker_failures[n] = self._worker_failures.get(n, 0) + 1
                if self._worker_failures[n] >= self.config.health_check_max_failures:
                    dead.append(n)
        for n in health_safety.evictable(dead, len(fleet)):
            self.workers.pop(n, None)
            self._worker_failures.pop(n, None)
            self._dead.add(n)
            log.error("%s: worker %s dead after %d failed probes; fleet is now %d", self.domain, n,
                      self.config.health_check_max_failures, len(self.workers))
        await self._fail_stranded()

    async def _fail_stranded(self) -> None:
        """Fail what a dead worker of this domain holds: a segment here with an unfinished stage on it, and a
        pipeline whose stage this broker placed on it at Commit (no report yet, so no segment here): its origin
        learns of it and releases it on every host."""
        gone = self._dead
        if not gone:
            return
        for run in [r for r in self.segs.values() if r.plan is not None and not r.over]:
            node = {s: run.rows.get(s, {}).get("node", run.plan["stages"][s]["node"]) for s in run.stages}
            sid = next((s for s in run.stages if s not in run.finished | run.skipped and node[s] in gone), None)
            if sid is not None:
                await self._stage_failed(run, sid, f"worker {node[sid]} dead")
        # ponytail: a stage that already finished on the dead worker also counts; at detection (~15 s after the
        # kill) such a pipeline is long past its deadline, so its completion was already lost
        for rid, (origin, eps) in list(self._chosen.items()):
            if not any(e[0] in gone for e in eps.values()) or self._chosen.pop(rid, None) is None:
                continue
            body = {"req_id": rid, "success": False, "error": "a planned worker died"}
            if origin == self.domain:
                await self.complete(body)
            elif origin is not None:
                with contextlib.suppress(httpx.HTTPError):
                    await self._post(self.url_of(origin), "/v2/complete", body)

    async def probe_rtt(self) -> None:
        """k rounds probing every peer's ``/health`` concurrently (each probe bounded by min(timeout, Delta));
        the table keeps min_k (what admission reads) and the EWMA."""
        cap = min(self.config.http_timeout_s, self.config.clock.delta_s)

        async def one(d: str, url: str) -> None:
            t = time.perf_counter()
            try:
                r = await asyncio.wait_for(self.client.get(f"{url}/health", timeout=cap), cap)
                r.raise_for_status()
            except (httpx.HTTPError, asyncio.TimeoutError):
                return
            self.rtt.observe(d, 1000 * (time.perf_counter() - t))
            self._observe(r)

        for _ in range(self.config.rtt_probes):
            await asyncio.gather(*(one(d, u) for d, u in self.config.peers.items()))

    def rtt_pairs_s(self) -> dict[frozenset, float]:
        """RTT minima per hop in seconds at the tick snapshot (15 section 1: menus use the tick-k minima):
        this broker's own minima for its hops, each peer's exported minima for the peer's."""
        out = {}
        for d, p in self.peers.items():
            for x, ms in p.rtt_min_ms.items():
                out[frozenset({d, x})] = ms / 1000
        own = self._rec.rtt_min_ms if self._rec is not None else self.rtt.snapshot()[0]
        for d, ms in own.items():
            out[frozenset({self.domain, d})] = ms / 1000
        return out

    # -------------------------------------------------------------- posted arms

    def view(self, epoch: int | None = None) -> EpochView:
        hosts = self._hosts()
        counts = {b: n for h in hosts.values() for b, n in h.counts.items()}
        prices = {b: p for h in hosts.values() for b, p in h.prices.items()}
        if self.flags.fed0:  # the ingress prices C at C's reserve (as admission.epoch_view)
            for d, h in hosts.items():
                if d in self.topology.clouds:
                    prices.update(h.reserve_prices)
        price_t = {d: h.t_tick for d, h in hosts.items() if h.t_tick is not None}
        c = self.config
        stale = self.stale_peers()
        self._note_stale(stale)
        return EpochView.snapshot(self.host.epoch if epoch is None else epoch, counts, prices, self.topology, c.table,
                                  self.rtt_pairs_s(), c.tokens_per_demand, price_t=price_t,
                                  light_s_per_demand=c.light_s_per_demand, device_s_per_demand=c.device_s_per_demand,
                                  excluded=stale)

    def stale_peers(self) -> frozenset:
        """Peers whose last received Export is older than ``stale_peer_epochs`` x Delta: no admission offers a route
        through them, so none blocks on a cut peer. A peer never heard from is not excluded (it has no blocks)."""
        lim, t = self.config.stale_peer_epochs * self.config.clock.delta_s, self.now()
        return frozenset(d for d, p in self.peers.items() if p.t_tick is not None and t - p.t_tick > lim)

    def _note_stale(self, stale) -> None:
        rec = self._rec
        if rec is not None and not stale <= set(rec.stale_peers):
            rec.stale_peers[:] = sorted(set(rec.stale_peers) | stale)  # the line is frozen, its list is not

    def peer_ages_ms(self) -> dict[str, float]:
        t = self.now()
        return {d: 1000 * (t - p.t_tick) for d, p in self.peers.items() if p.t_tick is not None}

    def _begin(self) -> Optional[EpochRecord]:
        """A posted decision starts: the open line (or, inside a tick, the closing one) stays unwritten until it is
        logged; it is logged in the line of the epoch whose tag it reserved under."""
        rec = self._rec or self._closing
        if rec is not None:
            self._inflight[id(rec)] = self._inflight.get(id(rec), 0) + 1
        return rec

    def _end(self, rec: Optional[EpochRecord]) -> None:
        if rec is None:
            return
        n = self._inflight.pop(id(rec)) - 1
        if n:
            self._inflight[id(rec)] = n
        elif id(rec) in self._unwritten:  # its epoch closed while the decision was in flight
            self._log.write(self._unwritten.pop(id(rec)))

    def _log_decision(self, arrival, decision, rec: Optional[EpochRecord] = None, tag: Optional[int] = None) -> None:
        """``tag``: the epoch the decision reserved under (its snapshot's); its line, or pending until it opens."""
        if tag is not None:
            live = [rec, self._rec, self._closing, *self._unwritten.values()]
            hit = next((r for r in live if r is not None and r.epoch == tag), None)
            if hit is None and (self._rec is None or self._rec.epoch < tag):
                self._pending.setdefault(tag, []).append((arrival, decision))
                return
            if hit is None:
                log.warning("%s: decision %s of epoch %d after its line was written", self.domain,
                            decision.req_id, tag)
            rec = hit or rec
        rec = rec or self._rec or self._closing
        if rec is None:
            self._pending.setdefault(self.host.epoch, []).append((arrival, decision))
            return
        self._append(rec, arrival, decision)

    @staticmethod
    def _append(rec: EpochRecord, arrival, decision) -> None:
        rec.arrivals.append(arrival)
        rec.decisions.append(decision)
        ages = rec.peer_export_age_ms
        for d, a in decision.peer_export_age_ms.items():
            ages[d] = max(ages.get(d, a), a)

    def _admit_sync(self, item):
        view = self.view()
        arrival, d = adm.DomainHost.admit(self.host, item, view, self._hosts())
        return arrival, dataclasses.replace(d, peer_export_age_ms=self.peer_ages_ms()), view.epoch

    async def _decide(self, item):
        rec = self._begin()
        try:
            arrival, d, tag = await self._thread(self._admit_sync, item)
            self._log_decision(arrival, d, rec, tag)
        finally:
            self._end(rec)
        if d.route_id is not None:
            route = item.route if isinstance(item, adm.Fragment) else route_of(d.route_id, self.topology)
            self._launch(item, route, d.stage_vms)
        return d

    def _admit_sl_sync(self, req):
        from src.market import stage_level as sl

        hosts, c = self._hosts(), self.config
        view = self.view()
        residual = {v: s for h in hosts.values() for v, s in h.residual_at_tick.items()}
        plan = sl.plan(req, view, {d: h.stage_prices for d, h in hosts.items()}, residual, c.table, self.topology,
                       gov0=self.flags.gov0)
        probe = adm._probe(req, None, self.now())
        age = view.price_age_ms(set(plan.stage_domain.values()) - {"local"}, self.now())
        if plan.reason is not None:
            return probe, adm.Decision(req.req_id, None, None, None, plan.reason, price_age_ms=age), plan, view.epoch
        doms = tuple(dict.fromkeys(d for d in plan.stage_domain.values() if d != "local"))
        dag = TEMPLATES[req.template]()
        stages = {d: [dag.get_stage(s) for s, x in plan.stage_domain.items() if x == d] for d in doms}
        arrival = dataclasses.replace(probe, menu=[adm.MenuEntry(plan.route_id, tuple((d, "sl") for d in doms))])
        vms, why = adm.reserve_stage_items(doms, stages, req.req_id, view.epoch, hosts, req)
        if why is not None:
            return arrival, adm.Decision(req.req_id, None, None, None, why, price_age_ms=age), plan, view.epoch
        return arrival, adm.Decision(req.req_id, plan.route_id, plan.price, None, None, vms, age), plan, view.epoch

    async def _decide_sl(self, req):
        """SL at the origin edge: plan stage items on the tick snapshot, reserve them atomically, launch."""
        rec = self._begin()
        try:
            arrival, d, plan, tag = await self._thread(self._admit_sl_sync, req)
            d = dataclasses.replace(d, peer_export_age_ms=self.peer_ages_ms())
            self._log_decision(arrival, d, rec, tag)
        finally:
            self._end(rec)
        if d.route_id is not None:
            dag = TEMPLATES[req.template]()
            local = [dag.get_stage(s) for s, x in plan.stage_domain.items() if x == "local"]
            segs = [("local", local)] if local else []
            for s, x in plan.stage_domain.items():  # topological order: consecutive stages of one host, one segment
                if x == "local":
                    continue
                if not segs or segs[-1][0] != x:
                    segs.append((x, []))
                segs[-1][1].append(dag.get_stage(s))
            doms = tuple(dict.fromkeys(x for x, _ in segs if x != "local"))
            route = Route(req.template, req.origin, req.origin, "sl", tuple((x, "sl") for x in doms))
            self._launch(req, route, d.stage_vms, segs)
        return d

    async def submit(self, body: Mapping) -> dict:
        if self.config.role != "edge":
            raise HTTPException(409, f"{self.domain} is not an ingress")
        if "event" in body:
            return await self.apply_event(body["req_id"], dec_event(body["event"]))
        req = dec_request(body["request"])
        if req.origin != self.domain:
            raise HTTPException(422, f"{req.req_id} originates at {req.origin}, not {self.domain}")
        self._offered[self.config.clock.index(self.now())][0 if is_cloud_bound(TEMPLATES[req.template]()) else 1] += 1
        if self.flags.allocator in BATCHED:
            self.ingress.hold(req, self.now())
            if not body.get("wait"):
                return {"status": "held", "epoch": self.config.clock.index(self.now())}
            fut = self._waiters[req.req_id] = asyncio.get_running_loop().create_future()
            try:  # resolved when tick k + 1 decides it (_resolve), or by its deadline plus one epoch
                return await asyncio.wait_for(asyncio.shield(fut), req.deadline_ms / 1000 + self.config.clock.delta_s)
            except asyncio.TimeoutError:
                h = self.ingress.withdraw(req.req_id)
                if h is not None:  # still held: no tick took it in time
                    self._reject_skipped(h.request, h.t_arrival)
                return await fut  # else the arm is deciding it now
        d = await (self._decide_sl(req) if self.flags.sl else self._decide(req))
        return self._reply(dataclasses.asdict(d))

    def _reply(self, decision: dict) -> dict:
        """The decision with the real admission time (launch at the origin), the W5 timer's anchor; None if rejected."""
        p = self.pipelines.get(decision["req_id"]) if decision.get("route_id") else None
        return {"status": "decided", "decision": decision, "t_admit": None if p is None else p.t_admit}

    def _resolve(self, decision: dict) -> None:
        fut = self._waiters.pop(decision["req_id"], None)
        if fut is not None and not fut.done():
            fut.set_result(self._reply(decision))

    # -------------------------------------------------------------- W5 events (origin)

    async def apply_event(self, req_id: str, ev: DynamicEvent) -> dict:
        p = self.pipelines.get(req_id)
        if p is None or req_id in self.completed:
            return {"status": "not_running", "req_id": req_id}
        if ev.kind == "revoke":
            dom = next((d for d, st in p.segments if any(s.id == ev.stage_id for s in st)), None)
            if dom in (None, "local"):
                return {"status": "refused", "revoked": False}
            worker = p.plan["stages"][ev.stage_id]["url"] if p.plan else None
            r = await self._revoke_at(dom, req_id, ev.stage_id, worker)
            return {"status": "applied", "revoked": r}
        if self.flags.sl:
            return {"status": "refused", "reason": "no appends under SL (it runs W0)"}
        frag = adm.append_fragment(ev, p.route, self.host.epoch, self.topology)
        await self._send_recipe(frag)
        self._due.append(frag)
        return {"status": "applied", "fragment": frag.request.req_id, "epoch": frag.epoch}

    async def _send_recipe(self, frag) -> None:
        """Tell the fragment's leaf host to add its recipe at the tick whose tag its Reserve will carry."""
        tick = frag.epoch + (1 if self.flags.allocator in BATCHED else 0)
        leaf = frag.route.domains[0]
        body = {"route": enc_route(frag.route), "stages": [dataclasses.asdict(s) for s in frag.stages], "tick": tick}
        if leaf == self.domain:
            self._fragment_in(body)
        else:
            await self._post(self.url_of(leaf), "/v2/fragment", body)

    def _fragment_in(self, body: Mapping) -> None:
        self._fragments.append((body["tick"], dec_route(body["route"]), tuple(dec_stage(s) for s in body["stages"])))

    async def _revoke_at(self, domain: str, req_id: str, stage_id: str, worker: Optional[str] = None) -> bool:
        if domain == self.domain:
            return await self.revoke(req_id, stage_id, worker)
        return (await self._post(self.url_of(domain), "/v2/revoke",
                                 {"req_id": req_id, "stage_id": stage_id, "worker": worker}))["revoked"]

    def _open_stage(self, req_id: str, stage_id: str) -> bool:
        with self.host._lock:
            return stage_id in (self.domain_host.work._open.get(req_id) or {})

    async def revoke(self, req_id: str, stage_id: str, worker: Optional[str] = None) -> bool:
        """Skip a committed stage that has not been dispatched: it leaves O_v now (F-3). Direct data plane
        (``worker``: the stage's reserved worker): the worker skips it unless it already started."""
        if worker is not None:
            if not await self._thread(self._open_stage, req_id, stage_id):
                return False
            try:
                ok = (await self._post(worker, "/v2/skip", {"pipeline_id": req_id, "stage_id": stage_id}))["skipped"]
            except httpx.HTTPError as exc:
                log.warning("%s: skip of %s/%s at %s failed: %s", self.domain, req_id, stage_id, worker, exc)
                return False
            return bool(ok) and await self._thread(self.host.revoke, req_id, stage_id)
        run = self.segs.get(req_id)
        if run is not None and (stage_id in run.started or stage_id not in run.stages):
            return False
        if not await self._thread(self.host.revoke, req_id, stage_id):
            return False
        if run is None:
            self._skip[req_id].add(stage_id)
        else:
            run.skipped.add(stage_id)
            await self._advance(run)
        return True

    # -------------------------------------------------------------- pipelines

    def _launch(self, item, route: Route, stage_vms: Mapping[str, str], segs=None,
                endpoints: Optional[Mapping[str, list]] = None) -> None:
        """``endpoints``: the workers the route's Commits chose (an EXA award carries them); by default the ones
        this broker's own Commits recorded."""
        req = _req(item)
        eps = self._got.pop(req.req_id, {}) if endpoints is None else endpoints
        if segs is not None:  # SL: the plan's segments
            edges = [(e.source_id, e.target_id) for e in TEMPLATES[req.template]().edges]
        elif isinstance(item, adm.Fragment):
            segs = [(route.domains[0], list(item.stages))]
            edges = list(zip([s.id for s in item.stages], [s.id for s in item.stages][1:]))
        else:
            dag = TEMPLATES[req.template]()
            segs = [(d, [dag.get_stage(s) for s in ids]) for d, ids in segments(dag, route)]
            edges = [(e.source_id, e.target_id) for e in dag.edges]
        p = self.pipelines[req.req_id] = Pipeline(item, route, segs, edges, self.now())
        if self.direct:  # built now, so a revocation during the DU segment finds the stage's worker
            p.plan = self._route_plan(req.req_id, p, eps)
        self._spawn(self._run_origin(req.req_id, dict(stage_vms)))

    def _route_plan(self, req_id: str, p: Pipeline, endpoints: Mapping[str, list]) -> Optional[dict]:
        """The committed route plan (route_dispatch.stage_assignment): each market stage on the worker its domain's
        broker chose at Commit (``endpoints``); None if a stage has none (its domain had no worker)."""
        stages = {}
        for d, st in p.segments:
            if d == "local":
                continue
            for s in st:
                if s.id not in endpoints:
                    log.warning("%s: no worker chosen in %s for %s/%s", self.domain, d, req_id, s.id)
                    return None
                n, v, u = endpoints[s.id]
                if d != self.domain:
                    self._worker_domain[u] = d
                stages[s.id] = {"stage": dataclasses.asdict(s), "domain": d, "broker": self.url_of(d), "vm": v,
                                "node": n, "url": u}
        after = None
        if isinstance(p.item, adm.Fragment):
            after = {"req_id": p.item.request.parent_id, "stages": list(p.item.after)}
        return {"req_id": req_id, "origin": self.domain, "t_admit": p.t_admit, "edges": [list(e) for e in p.edges],
                "segments": [[d, [s.id for s in st]] for d, st in p.segments if d != "local"], "stages": stages,
                "t_done": {}, "after": after}

    async def _send_plan(self, plan: dict, extra: Optional[Mapping[str, float]] = None) -> None:
        """Send the plan to the workers of its first stages (no market predecessor); raises on a refused hop."""
        roots = [s for s in plan["stages"] if not any(b == s and a in plan["stages"] for a, b in plan["edges"])]

        async def one(sid: str) -> None:
            t_in = {a: plan["t_done"][a] for a, b in plan["edges"] if b == sid and a in plan["t_done"]}
            await self._send_stage(plan, sid, {**t_in, **(extra or {})}, plan["stages"][sid]["url"])

        await asyncio.gather(*(one(s) for s in roots))

    async def _send_stage(self, plan: dict, sid: str, t_done_in: Mapping[str, float], url: str) -> None:
        body = {**stage_assignment(plan, sid, t_done_in), "t_send": self.now()}
        r = await self.client.post(f"{url.rstrip('/')}/execute", json=body, timeout=self.config.http_timeout_s)
        self._observe(r)
        r.raise_for_status()

    async def _run_origin(self, req_id: str, stage_vms: dict) -> None:
        p = self.pipelines[req_id]
        segs, rows = list(p.segments), {}
        if segs and segs[0][0] == "local":  # DU stages on the origin's device executor, off-market
            for s in segs.pop(0)[1]:
                t0 = self.now()
                await asyncio.sleep(s.computational_demand * self.config.device_s_per_demand)
                rows[s.id] = {"vm": self.config.vms[0], "backend": "device", "t_dispatch": t0,
                              "ms": (self.now() - t0) * 1000.0, "success": True}
            self._write_stage_rows(req_id, rows)  # a stage row like every stage's (V-7 device clause)
        msg = {"req_id": req_id, "origin": self.domain, "edges": p.edges, "stage_vms": stage_vms,
               "t_admit": p.t_admit, "t_done": {s: r["t_dispatch"] + r["ms"] / 1000.0 for s, r in rows.items()},
               "segments": [[d, [dataclasses.asdict(s) for s in st]] for d, st in segs]}
        if isinstance(p.item, adm.Fragment):
            msg["after"] = {"req_id": p.item.request.parent_id, "stages": list(p.item.after)}
        if self.direct:
            if p.plan is None:
                await self.complete({"req_id": req_id, "success": False, "error": "no worker for a planned stage"})
                return
            p.plan["t_done"] = msg["t_done"]
            if msg.get("after"):  # a fragment: its leaf host holds it for the parent's stages, then sends the plan
                msg["plan"] = p.plan
            else:
                try:
                    await self._send_plan(p.plan)
                except httpx.HTTPError as exc:
                    log.warning("%s: plan of %s not delivered: %s", self.domain, req_id, exc)
                    await self.complete({"req_id": req_id, "success": False, "error": f"hand-off failed: {exc}"})
                return
        await self._forward(msg)

    async def _forward(self, msg: dict) -> None:
        """Hand the next segment to its host, or report completion to the origin."""
        try:
            if not msg["segments"]:
                body = {"req_id": msg["req_id"], "success": True}
                if msg["origin"] == self.domain:
                    await self.complete(body)
                else:
                    await self._post(self.url_of(msg["origin"]), "/v2/complete", body)
                return
            d = msg["segments"][0][0]
            if d == self.domain:
                await self.start_segment(msg)
            else:
                await self._post(self.url_of(d), "/v2/segment", msg)
        except httpx.HTTPError as exc:
            log.warning("%s: hand-off of %s failed: %s", self.domain, msg["req_id"], exc)
            body = {"req_id": msg["req_id"], "success": False, "error": f"hand-off failed: {exc}"}
            if msg["origin"] == self.domain:
                await self.complete(body)
            else:
                with contextlib.suppress(httpx.HTTPError):
                    await self._post(self.url_of(msg["origin"]), "/v2/complete", body)

    async def start_segment(self, msg: Mapping) -> None:
        (d, stages), rest = msg["segments"][0], msg["segments"][1:]
        st = {s["id"]: dec_stage(s) for s in stages}
        preds = {s: {a for a, b in msg["edges"] if b == s and a in st} for s in st}
        run = SegmentRun(msg["req_id"], msg["origin"], st, preds, dict(msg["stage_vms"]), rest, msg["edges"],
                         self.now(), msg.get("t_admit", 0.0), dict(msg.get("t_done", {})), msg.get("after"),
                         skipped=set(self._skip.pop(msg["req_id"], set())) & set(st), plan=msg.get("plan"))
        self.segs[run.req_id] = run
        dep = msg.get("after")
        if dep and not set(dep["stages"]) <= self._done[dep["req_id"]].keys():
            if dep["req_id"] in self._failed:
                await self._stage_failed(run, next(iter(run.stages)), f"parent {dep['req_id']} failed")
            else:
                self._waiting[dep["req_id"]].append((run, set(dep["stages"])))
            return
        await self._advance(run)

    def _mark_done(self, req_id: str, sid: str) -> None:
        """A stage finished here: wake every fragment segment that waited only for it."""
        self._done[req_id][sid] = self.now()
        ready = [x for x in self._waiting.get(req_id, ()) if x[1] <= self._done[req_id].keys()]
        for x in ready:
            self._waiting[req_id].remove(x)
            self._spawn(self._advance(x[0]))
        if not self._waiting.get(req_id):
            self._waiting.pop(req_id, None)

    async def release_failed(self, req_id: str) -> None:
        """A pipeline failed: release it here; fragment segments waiting for it fail without dispatch. Direct data
        plane: a segment still running here ends now (its later reports are ignored)."""
        await self._thread(self.host.release, req_id)
        self._chosen.pop(req_id, None)
        self._failed.add(req_id)
        run = self.segs.get(req_id)
        if run is not None and run.plan is not None and not run.over:
            run.over = run.failed = True
            self.segs.pop(req_id, None)
            self._ended.add(req_id)
            self._write_stages(run)
        for run, _ in self._waiting.pop(req_id, []):
            await self._stage_failed(run, next(iter(run.stages)), f"parent {req_id} failed")

    async def _advance(self, run: SegmentRun) -> None:
        if run.over:
            return
        if run.plan is not None:  # direct: the workers run the stages; this host only starts a held fragment
            if not run.sent:
                run.sent = True
                extra = {s: self._done[run.after["req_id"]][s] for s in run.after["stages"]} if run.after else {}
                try:
                    await self._send_plan(run.plan, extra)
                except httpx.HTTPError as exc:
                    await self._stage_failed(run, next(iter(run.stages)), f"hand-off failed: {exc}")
            return
        changed = True
        while changed:
            changed = False
            for sid, pre in run.preds.items():
                if sid in run.started or not pre <= run.finished:
                    continue
                run.started.add(sid)
                changed = True
                if sid in run.skipped:
                    run.finished.add(sid)
                    run.t_done[sid] = self.now()
                    self._mark_done(run.req_id, sid)
                else:
                    self._spawn(self._dispatch(run, sid))
        if len(run.finished) == len(run.stages):
            await self._end_segment(run)

    def commit_here(self, hid: str, stages) -> Optional[tuple]:
        """Commit a hold on this domain and, on the direct data plane, choose the worker of each committed stage
        among this domain's own: a model stage on the VM the commit assigned, a light stage on any worker (its VM is
        that worker's), round robin. (req id, stage VMs, {stage id: [node, vm, url]}) or None."""
        with self.host._lock:
            h = self.domain_host._holds.get(hid)
            vms = self.domain_host.commit(hid, stages)
        if vms is None:
            return None
        if not self.direct:
            return h.req_id, vms, {}
        pool, eps = list(self.workers.values()), {}
        for s in stages:
            cands = [w for w in pool if w.vm == vms.get(s.id)] or pool  # a lost VM: re-placed in the domain
            if cands:
                w = cands[next(self._rr) % len(cands)]
                eps[s.id] = [w.node_id, w.vm, w.url]
        if eps:
            origin, had = self._chosen.get(h.req_id, (h.origin, {}))
            self._chosen[h.req_id] = (origin, {**had, **eps})
        return h.req_id, vms, eps

    def _pick_worker(self, run: SegmentRun, sid: str, exclude=()) -> Optional[WorkerRef]:
        vm = run.stage_vms.get(sid)
        pool = [w for w in self.workers.values() if w.node_id not in exclude]
        on_vm = [w for w in pool if w.vm == vm] if vm else []
        pool = on_vm or pool  # light stages: any worker of the domain; a lost VM: re-placed in the domain
        return pool[next(self._rr) % len(pool)] if pool else None

    async def _dispatch(self, run: SegmentRun, sid: str, exclude=()) -> None:
        stage = run.stages[sid]
        tried = set(exclude)
        while True:
            w = self._pick_worker(run, sid, tried)
            if w is None:
                await self._stage_failed(run, sid, "no worker in the domain")
                return
            if tried and self._rec is not None:
                self._rec.replacements.append({"req_id": run.req_id, "stage_id": sid, "to": w.node_id,
                                               "excluded": sorted(tried), "t": self.now()})
            run.attempts[sid] += 1
            t_ready = run.rows.get(sid, {}).get("t_ready") if run.plan else self._t_ready(run, sid)
            run.rows[sid] = {"node": w.node_id, "vm": w.vm, "t_dispatch": self.now(), "t_ready": t_ready}
            payload = {"pipeline_id": run.req_id, "stage_id": sid, "stage_type": stage.stage_type,
                       "computational_demand": stage.computational_demand, "input_data": "",
                       "metadata": {"broker_id": self.domain, "pipeline_type": "v2",
                                    "tier": (stage.metadata or {}).get("domain", "")},
                       "result_url": self.config.self_url}
            if run.plan is not None:  # direct: a re-placement carries the plan; its inputs are in
                payload = stage_assignment(run.plan, sid, {a: t_ready for a, b in run.edges
                                                           if b == sid and a in run.plan["stages"]})
            run.rows[sid]["t_send"] = payload["t_send"] = self.now()
            try:
                r = await self.client.post(f"{w.url.rstrip('/')}/execute", json=payload,
                                           timeout=self.config.dispatch_timeout_s)
                self._observe(r)
                r.raise_for_status()
                return
            except httpx.HTTPError as exc:
                log.warning("%s: dispatch of %s/%s to %s failed: %s", self.domain, run.req_id, sid, w.node_id, exc)
                tried.add(w.node_id)

    def _t_ready(self, run: SegmentRun, sid: str) -> float:
        """G-e: admission, or the last predecessor's done time anywhere on the route (a fragment: its parent's
        awaited stages too)."""
        done = [run.t_done[a] for a, b in run.edges if b == sid and a in run.t_done]
        if run.after:
            parent = self._done.get(run.after["req_id"], {})
            done += [parent[s] for s in run.after["stages"] if s in parent]
        return max([run.t_admit, *done])

    async def stage_result(self, req: StageResultRequest) -> dict:
        if req.direct or req.route_plan is not None:
            return await self._direct_result(req)
        run = self.segs.get(req.pipeline_id)
        if run is None or req.stage_id not in run.stages or run.over:
            return {"status": "unknown_pipeline", "pipeline_id": req.pipeline_id}
        run.rows.setdefault(req.stage_id, {}).update(
            node=req.node_id, ms=req.processing_time_ms, backend=req.compute_backend, model_sha256=req.model_sha256,
            server_ms=req.server_ms, success=req.success, server_t0=req.server_t0, server_t1=req.server_t1)
        if not req.success:
            if run.attempts[req.stage_id] < 2:  # re-placed once inside the host domain
                self._spawn(self._dispatch(run, req.stage_id, exclude={req.node_id}))
            else:
                await self._stage_failed(run, req.stage_id, req.error or "stage failed")
            return {"status": "ok"}
        run.finished.add(req.stage_id)
        run.t_done[req.stage_id] = self.now()
        self._mark_done(run.req_id, req.stage_id)
        await self._thread(self._complete_stage, run.req_id, req.stage_id)
        await self._advance(run)
        return {"status": "ok"}

    def _run_from_plan(self, plan: Mapping) -> SegmentRun:
        segs = plan["segments"]
        i = next(j for j, (d, _) in enumerate(segs) if d == self.domain)
        st = {s: dec_stage(plan["stages"][s]["stage"]) for s in segs[i][1]}
        preds = {s: {a for a, b in plan["edges"] if b == s and a in st} for s in st}
        return SegmentRun(plan["req_id"], plan["origin"], st, preds, {s: plan["stages"][s]["vm"] for s in st},
                          segs[i + 1:], plan["edges"], self.now(), plan["t_admit"], after=plan.get("after"),
                          plan=dict(plan), sent=True)

    async def _direct_result(self, req: StageResultRequest) -> dict:
        """Direct data plane: a worker's completion event. The segment's books open with its first report. A report
        carries no route plan; the plan used is the one this broker holds (its segment's, or the origin's own); a peer
        host that holds none yet answers ``need_plan`` and the worker resends the report with it, once per pipeline."""
        pid, sid = req.pipeline_id, req.stage_id
        run = self.segs.get(pid)
        p = self.pipelines.get(pid)
        plan = req.route_plan or (run.plan if run is not None else None) or (p.plan if p is not None else None)
        if run is None and pid not in self._ended and pid not in self._failed:
            if plan is None:
                return {"status": "need_plan", "pipeline_id": pid}
            if (plan["stages"].get(sid) or {}).get("domain") == self.domain:
                run = self.segs[pid] = self._run_from_plan(plan)
        if run is None or sid not in run.stages or run.over:
            return {"status": "unknown_pipeline", "pipeline_id": pid}
        run.attempts[sid] = max(run.attempts[sid], 1)
        w = self.workers.get(req.node_id)
        row = run.rows.setdefault(sid, {})
        row.update(node=req.node_id, vm=w.vm if w else plan["stages"][sid]["vm"], t_dispatch=req.t_send,
                   t_ready=req.t_ready, t_send=req.t_send)
        if not req.skipped:  # a skipped stage never ran: no stage row
            row.update(ms=req.processing_time_ms, backend=req.compute_backend, model_sha256=req.model_sha256,
                       server_ms=req.server_ms, success=req.success, server_t0=req.server_t0,
                       server_t1=req.server_t1)
        if not req.success:
            if run.attempts[sid] < 2:  # re-placed once inside the host domain
                self._spawn(self._dispatch(run, sid, exclude={req.node_id}))
            else:
                await self._stage_failed(run, sid, req.error or "stage failed")
            return {"status": "ok"}
        run.finished.add(sid)
        run.t_done[sid] = self.now()
        self._mark_done(pid, sid)
        if not req.skipped:
            await self._thread(self._complete_stage, pid, sid)
        if req.next_hop_error:
            await self._stage_failed(run, sid, req.next_hop_error)
        elif len(run.finished) == len(run.stages):
            await self._end_segment(run)
        return {"status": "ok"}

    def _complete_stage(self, req_id: str, stage_id: str) -> None:
        with contextlib.suppress(KeyError):  # light stages are not in O_v
            self.host.complete_stage(req_id, stage_id)

    async def _stage_failed(self, run: SegmentRun, sid: str, error: str) -> None:
        run.failed = True
        run.rows.setdefault(sid, {})["error"] = error
        await self._end_segment(run)

    async def _end_segment(self, run: SegmentRun) -> None:
        if run.over:
            return
        run.over = True
        self.segs.pop(run.req_id, None)
        self._ended.add(run.req_id)
        self._chosen.pop(run.req_id, None)
        await self._thread(self.host.release, run.req_id)
        if self._rec is not None:
            self._rec.segments.append({"req_id": run.req_id, "domain": self.domain, "stages": run.rows,
                                       "t_start": run.t_start, "t_end": self.now(), "success": not run.failed})
        self._write_stages(run)
        msg = {"req_id": run.req_id, "origin": run.origin, "edges": run.edges, "stage_vms": run.stage_vms,
               "t_admit": run.t_admit, "t_done": run.t_done, "segments": run.rest}
        if run.failed:
            body = {"req_id": run.req_id, "success": False, "error": f"segment at {self.domain} failed"}
            if run.origin == self.domain:
                await self.complete(body)
            else:
                with contextlib.suppress(httpx.HTTPError):
                    await self._post(self.url_of(run.origin), "/v2/complete", body)
            return
        if run.plan is not None and run.rest:  # direct: the next segment's workers already have the data
            return
        await self._forward(msg)

    def _write_stages(self, run: SegmentRun) -> None:
        self._write_stage_rows(run.req_id, run.rows)

    def _write_stage_rows(self, req_id: str, stage_rows: Mapping[str, Mapping]) -> None:
        """One ``stages-<domain>.csv`` row per stage that reported a result (V4c item 4)."""
        if self.config.run_dir is None:
            return
        rows = [stage_row(req_id, sid, self.domain, r, self.config.clock.index(r["t_dispatch"]))
                for sid, r in stage_rows.items() if "ms" in r]
        cols = (*STAGE_COLUMNS, *DISPATCH_COLUMNS)
        if self.flags.sl:  # every SL record is labelled (15 section 3.3)
            cols = (*cols, "outside_proved_region")
            rows = [{**r, "outside_proved_region": True} for r in rows]
        if not rows:
            return
        path = Path(self.config.run_dir) / f"stages-{self.domain}.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if new:
                w.writeheader()
            w.writerows(rows)

    async def complete(self, body: Mapping) -> dict:
        """The origin learns its pipeline ended; on failure every host on the route releases it."""
        req_id = body["req_id"]
        p = self.pipelines.get(req_id)
        if p is None or req_id in self.completed:
            return {"status": "unknown_pipeline"}
        self.completed[req_id] = {"success": bool(body["success"]), "t": self.now(), "error": body.get("error")}
        if not body["success"]:
            self._releasing.add(req_id)
            try:
                for d in p.route.domains:
                    if d == self.domain:
                        await self.release_failed(req_id)
                    else:
                        with contextlib.suppress(httpx.HTTPError):
                            await self._post(self.url_of(d), "/v2/release", {"req_id": req_id})
            finally:
                self._releasing.discard(req_id)
        if self._rec is not None:
            self._rec.segments.append({"req_id": req_id, "domain": self.domain, "event": "complete",
                                       "success": bool(body["success"]), "t": self.now()})
        return {"status": "ok"}

    async def drain(self, timeout_s: float = 10.0) -> None:
        """Wait until every pipeline this origin admitted has ended, failure releases included (tests, shutdown)."""
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout_s
        while len(self.completed) < len(self.pipelines) or self.segs or self._releasing:
            if loop.time() >= end:
                raise TimeoutError(f"{self.domain}: {len(self.pipelines) - len(self.completed)} pipelines running")
            await asyncio.sleep(0.002)

    # -------------------------------------------------------------- EXA (15 section 1: C's broker clears)

    async def _exa_ingress(self, k: int) -> None:
        """Tick k + 1 at an edge: send the held epoch-k arrivals to the clearer, launch the awards."""
        if k < 0:
            return
        await self._exa_bid(k, self._take_held(k))

    async def _exa_sub_ticks(self, k: int) -> None:
        """EXA-I at an edge: at start(k) + j x I post sub j of epoch k (none once the epoch is over)."""
        clock = self.config.clock
        for j, off in enumerate(self._exa_subs, 1):
            t = clock.start(k) + off
            while (wait := t - self.now()) > 0:
                await asyncio.sleep(wait)
            if clock.index(self.now()) != k:
                return
            self._spawn(self._exa_sub(k, j, t))

    async def _exa_sub(self, k: int, j: int, t: float) -> None:
        """Sub j of epoch k: the epoch-k requests held from before ``t``; fragments and skipped epochs wait for the
        tick. An empty list still posts, so every clearing runs and logs."""
        await self._exa_bid(k, self.ingress.take_before(k, t), j)

    async def _exa_bid(self, k: int, held: list, sub: int = 0) -> None:
        items = {_req(h.request).req_id: h.request for h in held}
        body = {"epoch": k, "domain": self.domain,
                "held": [{**enc_item(h.request), "t_arrival": h.t_arrival} for h in held]}
        if sub:
            body["sub"] = sub
        if self.config.clearer in self.stale_peers():  # the stale-peer rule: no bids to a silent clearer
            self._note_stale(self.stale_peers())
            for rid in items:
                self._resolve({"req_id": rid, "route_id": None, "reject_reason": "capacity"})
            return
        try:
            out = await self._post(self.url_of(self.config.clearer), "/v2/bids", body,
                                   timeout=self.config.http_timeout_s + self.config.clock.delta_s)
        except httpx.HTTPError as exc:  # the bids are lost: nothing was reserved for them
            log.warning("%s: bids for epoch %d (sub %d) not cleared: %s", self.domain, k, sub, exc)
            for rid in items:
                self._resolve({"req_id": rid, "route_id": None, "reject_reason": "capacity"})
            return
        for x in out["decisions"]:
            if x["route_id"] is not None:
                item = items[x["req_id"]]
                route = item.route if isinstance(item, adm.Fragment) else route_of(x["route_id"], self.topology)
                self._launch(item, route, x["stage_vms"], endpoints=x.get("endpoints", {}))
            self._resolve(x)

    async def clear_bids(self, body: Mapping) -> dict:
        """The clearer: collect every edge's bids of one (epoch, sub) (wait cap exa_wait_s of Delta at the tick, of I
        at a sub), clear once, answer each."""
        if self.domain != self.config.clearer:
            raise HTTPException(409, f"{self.domain} is not the clearer")
        self._bind()
        k = body["epoch"]
        key = (k, body.get("sub", 0))
        held = [adm.HeldArrival(dec_item(x), x["t_arrival"], k) for x in body["held"]]
        if key in self._clearing and key not in self._bids:  # N-3, one clearing per key: these missed it, lost bids
            return {"decisions": [{"req_id": _req(h.request).req_id, "route_id": None, "reject_reason": "capacity"}
                                  for h in held]}
        self._bids[key][body["domain"]] = held
        fut = self._clearing.get(key)
        if fut is None:
            fut = self._clearing[key] = asyncio.get_running_loop().create_future()
            self._finished[key] = asyncio.Event()
            self._spawn(self._clear(key, fut))
        clr = await fut
        mine = {_req(h.request).req_id for h in held}
        return {"decisions": [self._award(d) for d in clr.decisions if d.req_id in mine]}

    def _award(self, d) -> dict:
        """A decision for its ingress, with the workers the route's Commits chose (direct data plane)."""
        x, eps = dataclasses.asdict(d), self._got.pop(d.req_id, None)
        if eps:
            x["endpoints"] = eps
        return x

    async def _clear(self, key: tuple, fut: asyncio.Future) -> None:
        """One clearing of (epoch k, sub j). Its tag (k + 1 at the tick, k at a sub) is cleared tick first, then sub 1,
        2, ...: each waits for the previous clearing of its tag, if that one got bids, and holds the tag's lock."""
        (k, sub), c, done = key, self.config, self._finished[key]
        loop = asyncio.get_running_loop()
        end = loop.time() + adm.exa_wait_s(c.exa_interval_s if sub else c.clock.delta_s)
        while set(self._bids[key]) < set(self.topology.edges) and loop.time() < end:
            await asyncio.sleep(0.002)
        held = sorted((h for hs in self._bids.pop(key).values() for h in hs), key=lambda h: h.t_arrival)
        self._clearing[key] = None  # stays cleared (late bids are lost); its waiters hold the future, not the broker
        tag = _tag_of(key)
        prev = self._finished.get((k - 1, 0) if sub == 1 else (k, sub - 1)) if sub else None
        try:
            if prev is not None:
                await prev.wait()
            async with self._tag_lock[tag]:
                try:
                    with self.diag.span("clear"):  # the snapshot wait, menus, solve, payments and reservations
                        clr = await self._thread(self._exact_clear_sync, k, held, sub)
                except Exception as exc:  # noqa: BLE001 (every waiting ingress gets the error)
                    fut.set_exception(exc)
                    return
                if self._exa_log is not None:
                    t_tick = c.clock.start(k) + sub * c.exa_interval_s if sub else self.domain_host.t_tick
                    with self.diag.span("exa_write"):
                        self._exa_log.write(clr.record(c.run_id, t_tick, c.clock.delta_s))
            fut.set_result(clr)
        finally:
            done.set()
            for x in [x for x in self._finished if _tag_of(x) < tag - 1]:  # f33b3d9: no state of past tags kept
                del self._finished[x]
            for d in (self._tag_lock, self._used):
                for t in [t for t in d if t < tag - 1]:
                    del d[t]

    def _exact_clear_sync(self, k: int, held: list, sub: int = 0) -> adm.ExactClearing:
        c = self.config
        tag = _tag_of((k, sub))
        return asyncio.run(adm.exact_clear(k, held, self._hosts(), self.topology, c.table, self.rtt_pairs_s(),
                                           tokens_per_demand=c.tokens_per_demand, delta_s=c.clock.delta_s,
                                           now=self.now, excluded=self.stale_peers(), concurrent_reserve=True,
                                           tag=tag, sub=sub, used=self._used[tag],
                                           wait_s=adm.exa_wait_s(c.exa_interval_s) if sub else None))

    # -------------------------------------------------------------- CBBA (V12 rulings 3-5: consensus over HTTP)

    async def _cbba_epoch(self, k: int) -> None:
        """Tick k + 1 at an edge agent: share the held epoch-k tasks with the other edges, run CBBA with
        them over ``POST /cbba/round``, reserve the awards of this ingress's own requests under tag k + 1.

        Deadlines are the remaining ones at the epoch-(k + 1) start, batching wait included (as EXA); the
        common clearing time keeps every agent's menus identical.
        """
        if k < 0:
            return
        t_clear = self.config.clock.start(k + 1)
        held = self._take_held(k)
        own = [_remaining(h.request, 1000 * (t_clear - h.t_arrival)) for h in held]
        try:
            clr, view, alloc = await self._thread(self._cbba_sync, k, own)
            decided = {d.req_id: d for d in clr.decisions}
            self._control("cbba", clr, rounds=clr.rounds, passes=clr.passes, converged=clr.converged,
                          refusals=clr.refusals, bid_score=clr.bid_score)
        except Exception as exc:  # noqa: BLE001 (any failure rejects the epoch's tasks; the tick goes on)
            log.warning("%s: CBBA for epoch %d failed: %r", self.domain, k, exc,
                        exc_info=not isinstance(exc, (TimeoutError, httpx.HTTPError)))
            self._overrun("cbba", exc, len(held))
            view, alloc, decided = self.view(epoch=k + 1), self._cbba_allocator(), {}
        self._log_batched(held, own, view, alloc, decided)

    def _overrun(self, arm: str, exc: Exception, rejected: int) -> None:
        """A round that missed its epoch bound is the arm's measured scaling limit (PI ruling, E-S HBA K2M7): the
        tick line says so, unlike control {} (never attempted). An HTTP error is a failure, not an overrun."""
        if self._rec is not None and isinstance(exc, RoundTimeout):
            self._rec.control.update(arm=arm, overrun=True, round=exc.key, missing=exc.missing, rejected=rejected)

    def _control(self, arm: str, clr, **kw) -> None:
        if self._rec is not None:
            self._rec.control.update(arm=arm, control_ms=clr.control_ms, messages=clr.messages, **kw)

    def _log_batched(self, held, own, view, alloc, decided) -> None:
        """Log and launch a batched baseline's epoch: every held item once, with its snapshot menu."""
        for h, item in zip(held, own):
            frag = item if isinstance(item, adm.Fragment) else None
            probe = adm._probe(_req(item), frag, h.t_arrival, h.request.deadline_ms)
            menu = alloc.menu(view, item)
            arrival = dataclasses.replace(probe, menu=[adm.MenuEntry(adm.route_id(r), r.blocks) for r in menu])
            d = decided.get(item.req_id) or adm.Decision(item.req_id, None, None, None, "capacity")
            d = dataclasses.replace(d, peer_export_age_ms=self.peer_ages_ms())
            self._log_decision(arrival, d)
            if d.route_id is not None:
                self._launch(item, frag.route if frag else route_of(d.route_id, self.topology), d.stage_vms)
            self._resolve(dataclasses.asdict(d))

    def _cbba_allocator(self):
        from src.market.cbba import CbbaAllocator

        c = self.config
        return CbbaAllocator(self.topology, max_rounds=c.cbba_max_rounds, parallelism=c.cbba_parallelism,
                             gov0=self.flags.gov0, fed0=self.flags.fed0)

    def _cbba_sync(self, k: int, own: list):
        tasks = self._cbba_exchange(k, "tasks", [enc_item(r) for r in own])
        reqs = sorted((dec_item(x) for xs in tasks.values() for x in xs), key=lambda r: r.req_id)
        view = dataclasses.replace(self.view(epoch=k + 1), bids=tuple(reqs))
        alloc = self._cbba_allocator()

        def share(p, outcome):
            got = self._cbba_exchange(k, f"p{p}/outcome", {q: list(v) for q, v in outcome.items()})
            return {q: tuple(v) for xs in got.values() for q, v in xs.items()}

        clr = alloc.clear(view, self._hosts(), me=self.domain, share=share,
                          exchange=lambda p, r, m: self._cbba_exchange(k, f"p{p}/r{r}", list(m)),
                          concurrent_reserve=True)  # thread-safe hosts (as the EXA clearer)
        return dataclasses.replace(clr, decisions=[d for d, q in zip(clr.decisions, reqs) if q.origin == self.domain]), \
            view, alloc

    def _cbba_exchange(self, k: int, key: str, msg):
        return self._exchange("/cbba/round", k, key, msg)

    def _exchange(self, path: str, k: int, key: str, msg):
        """Send ``msg`` to every other edge agent and wait for theirs (all-to-all, one message per agent per key)."""
        others = [d for d in self.peers if d in self.topology.edges]
        body = {"epoch": k, "key": key, "agent": self.domain, "msg": msg}
        async def send():  # at once: one after another, a round costs one round trip per other agent
            await asyncio.gather(*(self._post(self.url_of(d), path, body) for d in others))

        self._run_sync(send())
        # bounded by epoch k + 1, the clearing epoch: a peer that skipped its tick k + 1 never sends, and waiting
        # longer would make this edge skip the next ticks too (and so on, alternately)
        left = min(self.config.http_timeout_s, self.config.clock.start(k + 2) - self.now())
        end = time.monotonic() + max(0.0, left)
        with self._cbba_cv:
            while not all((path, k, key, d) in self._cbba_in for d in others):
                left = end - time.monotonic()
                if left <= 0:
                    missing = [d for d in others if (path, k, key, d) not in self._cbba_in]
                    raise RoundTimeout(path, k, key, missing)
                self._cbba_cv.wait(left)
            out = {d: self._cbba_in.pop((path, k, key, d)) for d in others}
        out[self.domain] = msg
        return out

    def cbba_message(self, body: Mapping, path: str = "/cbba/round") -> None:
        if self.config.role != "edge":
            raise HTTPException(409, f"{self.domain} is not an edge agent")
        with self._cbba_cv:
            self._cbba_in[(path, body["epoch"], body["key"], body["agent"])] = body["msg"]
            self._cbba_cv.notify_all()

    # -------------------------------------------------------------- HBA (Wu and Schranz; rounds over HTTP)

    async def _hba_epoch(self, k: int) -> None:
        """Tick k + 1 at an edge agent: CBRA rows and hormone diffusion with the other edges over
        ``POST /hba/round``; this ingress's own held epoch-k pods scheduled by (75)-(76) and reserved under tag k + 1
        (remaining deadlines, as CBBA)."""
        if k < 0:
            return
        t_clear = self.config.clock.start(k + 1)
        held = self._take_held(k)
        own = [_remaining(h.request, 1000 * (t_clear - h.t_arrival)) for h in held]
        view = dataclasses.replace(self.view(epoch=k + 1), bids=tuple(own))
        alloc = self._hba_allocator()
        try:
            clr = await self._thread(alloc.clear, view, self._hosts(), me=self.domain,
                                     exchange=lambda key, m: self._exchange("/hba/round", k, key, m))
            decided = {d.req_id: d for d in clr.decisions}
            self._control("hormone", clr, cbra_steps=clr.cbra_steps, cc=clr.cc, refusals=clr.refusals)
        except Exception as exc:  # noqa: BLE001 (any failure rejects the epoch's tasks; the tick goes on)
            log.warning("%s: HBA for epoch %d failed: %r", self.domain, k, exc,
                        exc_info=not isinstance(exc, (TimeoutError, httpx.HTTPError)))
            self._overrun("hormone", exc, len(held))
            decided = {}
        self._log_batched(held, own, view, alloc, decided)

    def _hba_allocator(self):
        if self._hba is None:
            from src.market.hba import HbaAllocator, HbaParams

            c = self.config
            i = list(self.topology.edges).index(self.domain)
            self._hba = HbaAllocator(self.topology, c.capacity_s, params=HbaParams(epoch_cbra_steps=c.hba_epoch_steps),
                                     seed=c.hba_seed + 1 + i, gov0=self.flags.gov0,
                                     fed0=self.flags.fed0, consensus_seed=c.hba_seed)
        return self._hba

    # -------------------------------------------------------------- app

    def build_app(self) -> FastAPI:
        broker = self

        @contextlib.asynccontextmanager
        async def lifespan(app):  # only a served broker runs its loops; in-process tests drive ticks
            broker._bind()
            if broker.client is None:
                broker.client = httpx.AsyncClient(timeout=broker.config.http_timeout_s)
            task = asyncio.get_running_loop().create_task(broker.run())
            yield
            broker._stopped = True
            task.cancel()
            broker.close_record()

        app = FastAPI(title=f"DomainBroker [{self.domain}]", lifespan=lifespan)
        # inbound calls no broker sends: a worker registers and reports here only if it is this domain's (refused
        # otherwise; its result_url is its host broker), a generator submits at its own origin edge
        app.add_middleware(Inbound, get_log=lambda: broker.traffic, sender_of=lambda path, body: broker.domain,
                           receiver=self.domain)
        if self.diag is not NODIAG:  # outermost: the time an Export spends between the loop and its handler thread
            app.add_middleware(_Stamp)

        @app.get("/rtt")
        def rtt() -> dict:
            return {"domain": broker.domain, **broker.rtt.to_json()}

        @app.get("/config")
        def config() -> dict:
            return broker.config.resolved()

        @app.get("/health")
        def health() -> dict:
            return {"broker_id": broker.domain, "domain_id": broker.domain, "role": broker.config.role,
                    "workers": len(broker.workers), "active_pipelines": len(broker.segs),
                    "epoch": broker.domain_host.epoch, "status": "ok"}

        @app.post("/register", response_model=RegisterResponse)
        def register(req: RegisterRequest) -> RegisterResponse:
            vm = vm_of_label(req.domain_id)
            if vm not in broker.config.vms:
                raise HTTPException(409, f"worker {req.node_id}: label {req.domain_id!r} ({vm}) is in "
                                         f"{domain_of_vm(broker.topology, vm)}, not {broker.domain}")
            if not req.url:
                raise HTTPException(422, "v2 workers register with an explicit url")
            broker.workers[req.node_id] = WorkerRef(req.node_id, vm, req.url)
            return RegisterResponse(status="registered", node_id=req.node_id)

        @app.delete("/register/{node_id}")
        def deregister(node_id: str) -> dict:
            if broker.workers.pop(node_id, None) is None:
                raise HTTPException(404, f"Worker '{node_id}' not registered.")
            log.warning("%s: worker %s deregistered; fleet is now %d", broker.domain, node_id, len(broker.workers))
            return {"status": "deregistered", "node_id": node_id}

        @app.post("/result")
        async def result(req: StageResultRequest) -> dict:
            return await broker.stage_result(req)

        @app.post("/v2/export")
        def export_in(msg: dict, request: Request) -> dict:
            if "nps_t0" in request.scope:
                broker.diag.note("export_in_queue", time.perf_counter() - request.scope["nps_t0"])
            p = broker.peers.get(msg.get("domain_id"))
            if p is None:
                raise HTTPException(404, f"unknown peer {msg.get('domain_id')!r}")
            p.update(msg)
            return {"status": "ok"}

        @app.post("/v2/submit")
        async def submit(body: dict) -> dict:
            broker._bind()
            return await broker.submit(body)

        # -- two-phase reservation (this domain is a host on the route)

        @app.post("/v2/reserve")
        async def reserve(body: dict) -> dict:
            req = SimpleNamespace(**body["request"]) if body.get("request") else None
            if "stages" in body:  # SL stage items
                hid, why = await broker._host_call(broker.host.reserve_stages, [dec_stage(s) for s in body["stages"]],
                                                body["req_id"], body["tag"], request=req)
                return {"hold": hid, "reason": why}
            route = dec_route(body["route"]) if body.get("route") else None
            hid, why = await broker._host_call(broker.host.reserve, parse_block(body["block"]), body["req_id"],
                                            body["tag"], request=req, route=route)
            return {"hold": hid, "reason": why}

        @app.post("/v2/alive")
        async def alive(body: dict) -> dict:
            return {"alive": await broker._host_call(broker.host.alive, body["hold"])}

        @app.post("/v2/abort")
        async def abort(body: dict) -> dict:
            await broker._host_call(broker.host.abort, body["hold"])
            return {"status": "ok"}

        @app.post("/v2/commit")
        async def commit(body: dict) -> dict:
            got = await broker._host_call(broker.commit_here, body["hold"], [dec_stage(s) for s in body["stages"]])
            if got is None:
                return {"stage_vms": None}
            out = {"stage_vms": got[1]}
            if got[2]:  # direct data plane: the workers this domain chose for its stages
                out["endpoints"] = got[2]
            return out

        @app.post("/v2/uncommit")
        async def uncommit(body: dict) -> dict:
            await broker._host_call(broker.host.uncommit, body["req_id"])
            return {"status": "ok"}

        @app.post("/v2/release")
        async def release(body: dict) -> dict:
            await broker.release_failed(body["req_id"])
            return {"status": "ok"}

        @app.post("/v2/revoke")
        async def revoke(body: dict) -> dict:
            return {"revoked": await broker.revoke(body["req_id"], body["stage_id"], body.get("worker"))}

        @app.post("/v2/fragment")
        def fragment(body: dict) -> dict:
            broker._fragment_in(body)
            return {"status": "ok"}

        # -- pipelines

        @app.post("/v2/segment")
        async def segment(msg: dict) -> dict:
            broker._spawn(broker.start_segment(msg))
            return {"status": "accepted"}

        @app.post("/v2/complete")
        async def complete(body: dict) -> dict:
            return await broker.complete(body)

        # -- batched arms

        @app.post("/v2/bids")
        async def bids(body: dict) -> dict:
            return await broker.clear_bids(body)

        @app.post("/cbba/round")
        def cbba_round(body: dict) -> dict:
            broker.cbba_message(body)
            return {"status": "ok"}

        @app.post("/hba/round")
        def hba_round(body: dict) -> dict:
            broker.cbba_message(body, "/hba/round")
            return {"status": "ok"}

        return app


# ------------------------------------------------------------------ CLI (V4c item 1)


def config_from_args(argv=None, env: Mapping[str, str] = os.environ) -> tuple[DomainConfig, int, str]:
    """(config, port, host) from the deploy files (topology, ``<capacity-dir>/<vm>.json`` for every VM, models.yaml)
    and the env: EPOCH_T0 (required), EPOCH_S, the section 3.3 flags, OFFERED_TEMPLATES, POSTED_CAP, POSTED_ONSET, WORKER_INFERENCE_TOKENS_PER_DEMAND,
    WORKER_LIGHT_MS_PER_DEMAND, and the runner's HBA_SEED, CBBA_PARALLELISM and CBBA_MAX_ROUNDS. C_v = P*_v x Delta; s-hat from each VM's bench curve at its stage models."""
    import argparse
    import json
    from pathlib import Path

    from src.broker.b1_v2 import service_table_from_curves
    from src.inference.server import load_models_yaml
    from src.market.export import capacities
    from src.market.routes import load_topology

    ap = argparse.ArgumentParser(prog="python -m src.broker.domain_broker")
    ap.add_argument("--vm", required=True, help="this broker's VM; its domain is the one whose broker runs there")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(env.get("BROKER_PORT") or 8080))
    ap.add_argument("--address", nargs="+", default=[], metavar="VM=HOST[:PORT]",
                    help="broker VM addresses (default: the env file's VMn_IP); a PORT overrides BROKER_PORT")
    ap.add_argument("--self-url", default=None, help="default http://<this VM's address>:<port>")
    ap.add_argument("--topology", default=env.get("TOPOLOGY_FILE", "deploy/topology.yaml"))
    ap.add_argument("--capacity-dir", default=env.get("CAPACITY_DIR", "deploy/capacity"))
    ap.add_argument("--models", default=env.get("WORKER_INFERENCE_MODEL_MAP", "deploy/models.yaml"))
    ap.add_argument("--run-dir", default=env.get("RUN_DIR") or None)
    ap.add_argument("--run-id", default=env.get("RUN_ID", ""))
    ap.add_argument("--templates", default=env.get("OFFERED_TEMPLATES") or ",".join(TEMPLATES),
                    help="comma-separated templates the run offers (V-5: the blocks' recipe sets); default all")
    ap.add_argument("--max-factor", type=float, default=float(env.get("POSTED_CAP") or DEFAULT_MAX_FACTOR),
                    help="posted price cap g_max (env POSTED_CAP; tuned on tuning seeds, 12-PLAN V5 ruling 2)")
    ap.add_argument("--onset", type=float, default=float(env.get("POSTED_ONSET") or 0.0),
                    help="posted price congestion onset u_0 in [0, 1) (env POSTED_ONSET)")
    ap.add_argument("--exa-interval", type=float, default=env.get("EXA_INTERVAL_S") or None,
                    help="EXA-I clearing interval I in s, Delta / n (env EXA_INTERVAL_S; empty = Delta)")
    a = ap.parse_args(argv)
    if not 0.0 <= a.onset < 1.0 or a.max_factor < 1.0:
        ap.error(f"posted price: onset {a.onset} must be in [0, 1) and cap {a.max_factor} at least 1")
    templates = tuple(t for t in a.templates.split(",") if t)
    if not templates or set(templates) - set(TEMPLATES):
        ap.error(f"--templates {a.templates!r}: valid {sorted(TEMPLATES)}")
    topo = load_topology(a.topology)
    broker_vm = {e: site.vm for e, site in topo.edges.items()} | {c: cl.broker_vm for c, cl in topo.clouds.items()}
    domain = next((d for d, v in broker_vm.items() if v == a.vm), None)
    if domain is None:
        ap.error(f"{a.vm} runs no broker in {a.topology} (broker VMs: {sorted(broker_vm.values())})")
    given = dict(x.split("=", 1) for x in a.address)

    def addr(vm: str) -> str:
        host = given.get(vm) or env.get(f"{vm.upper()}_IP")
        if not host:
            ap.error(f"no address for {vm}: pass --address {vm}=HOST or set {vm.upper()}_IP")
        return host

    def url(vm: str, port: int) -> str:  # an address HOST:PORT (brokers sharing one host) keeps its own port
        host = addr(vm)
        return f"http://{host}" if ":" in host else f"http://{host}:{port}"

    # peers: every other domain of the topology, at its broker VM (a workers-only VM is never a peer)
    peer_port = int(env.get("BROKER_PORT") or 8080)
    peers = {d: url(v, peer_port) for d, v in broker_vm.items() if d != domain}
    self_url = a.self_url or url(a.vm, a.port)
    clock = EpochClock.from_env(env)
    try:
        adm.exa_subs(clock.delta_s, a.exa_interval)
    except ValueError as exc:
        ap.error(str(exc))
    vms = sorted({e.vm for e in topo.edges.values()} | {v for c in topo.clouds.values() for v in c.vms})
    paths = {vm: Path(a.capacity_dir) / f"{vm}.json" for vm in vms}
    p_star = {vm: float(json.loads(p.read_text())["p_star"]) for vm, p in paths.items()}
    tpd = float(env.get("WORKER_INFERENCE_TOKENS_PER_DEMAND") or 256.0)
    table = service_table_from_curves(paths, load_models_yaml(a.models).stage_types, tpd)
    cfg = DomainConfig(domain=domain, topology=topo, capacity_s=capacities(p_star, clock.delta_s), table=table,
                       tokens_per_demand=tpd, peers=peers, self_url=self_url, clock=clock,
                       flags=Flags.from_env(env), run_dir=a.run_dir, run_id=a.run_id,
                       light_s_per_demand=float(env.get("WORKER_LIGHT_MS_PER_DEMAND") or 100.0) / 1000,
                       cbba_max_rounds=int(env.get("CBBA_MAX_ROUNDS") or DEFAULT_MAX_ROUNDS),
                       cbba_parallelism=float(env.get("CBBA_PARALLELISM") or 1.0),
                       hba_seed=int(env.get("HBA_SEED") or 0), templates=templates,
                       stale_peer_epochs=int(env.get("STALE_PEER_EPOCHS") or DEFAULT_STALE_PEER_EPOCHS),
                       onset=a.onset, max_factor=a.max_factor, diag=env.get("NPS_DIAG") == "1",
                       exa_interval_s=a.exa_interval)
    return cfg, a.port, a.host


def main(argv=None, env: Mapping[str, str] = os.environ) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg, port, host = config_from_args(argv, env)
    uvicorn.run(DomainBroker(cfg).build_app(), host=host, port=port, log_level="info",
                timeout_keep_alive=SERVER_KEEP_ALIVE_S)


__all__ = ["DomainBroker", "DomainConfig", "PeerHost", "LockedHost", "RoundTimeout", "vm_of_label", "domain_of_vm", "route_of",
           "enc_request", "dec_request", "enc_item", "dec_item", "enc_route", "dec_route", "dec_event"]


if __name__ == "__main__":
    main()
