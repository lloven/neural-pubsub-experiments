"""Neural Broker: HTTP API for the Neural Pub/Sub distribution architecture.

Implements a single broker node in the federated architecture (Section 4).
Each broker manages:
- A local Neural Router instance for semantic matching
- A set of registered workers (execution units)
- A placement engine for pipeline stage assignment
- Federation with peer brokers via subscription summaries

The broker is the orchestrator: it receives pipeline requests (publish),
matches them to subscriptions, computes placements, dispatches stages
to workers, and tracks execution via the measurement harness.

Usage:
    python -m src.broker.neural_broker --domain d1 --config configs/domain_d1.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request, Response

from src.broker import b1_v2, health_safety
from src.broker.base import _build_dag
from src.broker.models import (
    HealthResponse,
    PipelineState,
    PublishRequest,
    PublishResponse,
    RegisterRequest,
    RegisterResponse,
    StageResultRequest,
    WorkerInfo,
)
from src.broker.placement import (
    ExecutionUnit,
    GovernancePolicy,
    NetworkTopology,
    find_placement,
    market_mode_placement,
    locality_placement,
    latency_greedy_placement,
    spillover_placement,
)
from src.broker.sharded_oracle_broker import (
    decide_globally,
    is_coordinator_role,
    snapshot_to_topology,
    snapshot_to_worker_urls,
    topology_to_snapshot,
)
from src.federation.propagation import SummaryPropagator
from src.federation.summary import (
    ClusterSummary,
    SubscriptionSummary,
    deserialize,
    serialize,
)
from src.measurement.harness import (
    AdaptationTracker,
    AggregateMetrics,
    FederationMonitor,
    MetricsCollector,
    TimestampRecord,
)
from src.pipeline.dag import PipelineDAG
from src.market.defaults import SERVER_KEEP_ALIVE_S

logger = logging.getLogger(__name__)


def effective_capacity(worker) -> float:
    """Capacity discounted by how slowly this worker actually computes.

    The optimiser's objective ranks workers by nominal ``capacity``, which
    under capacity heterogeneity is not the capacity that decides how long a
    stage takes: a worker with a processing-TIME multiplier ``m`` needs ``m``
    times as long for the same demand, so the capacity it effectively offers is
    ``capacity / m``. Arm B1 supplies exactly this one variable and changes
    nothing else, so that the optimiser's measured failure can be attributed to
    the omission rather than to the arm being a strawman.

    The division is the sign that matters: ``m = 2.0`` (slow) must REDUCE
    effective capacity. Multiplying instead would build a slower-is-better
    optimiser and the arm would measure the wrong thing.
    """
    m = getattr(worker, "processing_speed", 1.0)
    if m <= 0.0:
        raise ValueError(
            f"processing_speed must be positive, got {m!r} for worker "
            f"{getattr(worker, 'node_id', '?')!r}: a non-positive multiplier "
            f"has no physical reading and would divide by zero."
        )
    return worker.capacity / m


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class BrokerConfig:
    """Configuration for a NeuralBroker instance.

    Attributes:
        domain_id: Data-sovereignty domain this broker belongs to.
        broker_id: Unique identifier for this broker instance.
        host: Bind address for the HTTP server.
        port: Listen port for the HTTP server.
        alpha: Latency weight in the placement cost function (Eq. 10).
        beta: Load-balance weight in the placement cost function (Eq. 10).
        gamma: Domain-crossing weight in the placement cost function (Eq. 10).
        peer_urls: Base URLs of federation peer brokers.
        summary_interval_s: Interval (delta_prop) between summary propagation
            rounds in seconds.
        local_stage_types: Stage types that must not leave this domain.
        trust_levels: Mapping from peer domain_id to trust level in [0, 1].
    """

    domain_id: str
    broker_id: str
    host: str = "0.0.0.0"
    port: int = 8080
    # External-facing URL of THIS broker (used by sharded-oracle peer
    # dispatch to tell remote workers where to deliver stage results).
    # Populated from env var BROKER_SELF_URL when present; otherwise
    # derived as ``http://{broker_id}:{port}`` (Docker service name).
    self_url: str = ""
    # Placement weights (Eq. 10)
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    # Federation
    peer_urls: list[str] = field(default_factory=list)
    summary_interval_s: float = 10.0
    # Health monitoring
    health_check_interval_s: float = 5.0
    health_check_max_failures: int = 3
    # Governance
    governance_enabled: bool = False
    local_stage_types: list[str] = field(default_factory=list)
    trust_levels: dict[str, float] = field(default_factory=dict)
    # Placement mode
    # "neural", "market", "locality", "latency", "spillover", "sharded_oracle"
    placement_mode: str = "neural"
    # WAN cost for market-mode cross-domain pricing
    wan_cost_ms: float = 0.0
    # Transport (dual-transport factorial experiment)
    transport: str = "http"  # "http" or "kafka"
    kafka_bootstrap: str | None = None
    # Market mode load-aware worker selection (ablation only).
    # When True, market_mode_placement picks the least-loaded feasible
    # worker within a domain. Default False preserves the main campaign's
    # market behaviour for reproducibility.
    market_load_aware: bool = False
    # Dynamic congestion pricing (ablation only).
    # When True, _compute_clearing_prices_from uses M/M/1 cost model:
    # cost = bid₀ / (1 - utilization) so loaded workers bid higher and
    # their domain's clearing price increases, enabling Walrasian price
    # discovery under heterogeneous conditions. Default False preserves
    # the main campaign's static-bid behaviour.
    dynamic_bidding: bool = False


def load_config(path: str) -> BrokerConfig:
    """Load a BrokerConfig from a YAML file.

    The YAML file may contain any subset of BrokerConfig fields. Missing
    fields fall back to dataclass defaults. The ``domain_id`` and
    ``broker_id`` fields are required.

    Expected YAML structure::

        domain_id: d1
        broker_id: broker-d1-0
        host: "0.0.0.0"
        port: 8080
        alpha: 1.0
        beta: 1.0
        gamma: 1.0
        peer_urls:
          - http://broker-d2:8080
        summary_interval_s: 10.0
        local_stage_types:
          - collect
        trust_levels:
          d2: 0.8
          d3: 0.6

    Args:
        path: Path to the YAML configuration file.

    Returns:
        A populated BrokerConfig.

    Raises:
        ValueError: If required fields (domain_id, broker_id) are absent.
        FileNotFoundError: If the file does not exist.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if "domain_id" not in raw:
        raise ValueError(f"Config '{path}' is missing required field 'domain_id'.")
    if "broker_id" not in raw:
        raise ValueError(f"Config '{path}' is missing required field 'broker_id'.")

    return BrokerConfig(
        domain_id=raw["domain_id"],
        broker_id=raw["broker_id"],
        host=raw.get("host", "0.0.0.0"),
        port=int(raw.get("port", 8080)),
        alpha=float(raw.get("alpha", 1.0)),
        beta=float(raw.get("beta", 1.0)),
        gamma=float(raw.get("gamma", 1.0)),
        peer_urls=list(raw.get("peer_urls", [])),
        summary_interval_s=float(raw.get("summary_interval_s", 10.0)),
        health_check_interval_s=float(raw.get("health_check_interval_s", 5.0)),
        health_check_max_failures=int(raw.get("health_check_max_failures", 3)),
        local_stage_types=list(raw.get("local_stage_types", [])),
        trust_levels={str(k): float(v) for k, v in raw.get("trust_levels", {}).items()},
        wan_cost_ms=float(raw.get("wan_cost_ms", 0.0)),
    )


# WorkerInfo, PipelineState imported from src.broker.models


# _PIPELINE_FACTORIES and _build_dag imported from src.broker.base


# Pydantic models imported from src.broker.models


# ---------------------------------------------------------------------------
# NeuralBroker
# ---------------------------------------------------------------------------


class NeuralBroker:
    """Central broker node for the Neural Pub/Sub federated architecture.

    Owns a local worker registry, placement engine, federation layer, and
    measurement harness. Exposes all functionality through a FastAPI HTTP
    application built by ``build_app()``.

    Lifecycle::

        broker = NeuralBroker(config)
        app = broker.build_app()
        # app is passed to uvicorn; startup/shutdown hooks handle background tasks

    Internal state is protected by ``asyncio.Lock`` where concurrent access
    is possible (worker registry, active pipelines).
    """

    def __init__(self, config: BrokerConfig) -> None:
        self.config = config

        # Worker registry: node_id -> WorkerInfo
        self._workers: dict[str, WorkerInfo] = {}
        self._workers_lock = asyncio.Lock()

        # Network topology (rebuilt on each worker register/deregister)
        self._topology: NetworkTopology = NetworkTopology(nodes=[], latency_matrix={})

        # Governance policy derived from config.  When governance is disabled
        # (the default), use an empty policy so placement ignores constraints.
        if config.governance_enabled:
            self._governance = GovernancePolicy(
                local_stage_types=set(config.local_stage_types),
                trust_levels={
                    (config.domain_id, peer): level
                    for peer, level in config.trust_levels.items()
                },
            )
        else:
            self._governance = GovernancePolicy(
                local_stage_types=set(),
                trust_levels={},
            )

        # Active pipelines: pipeline_id -> PipelineState
        self._active_pipelines: dict[str, PipelineState] = {}
        # Centralised arms (B1-v2, rr-global; src.broker.b1_v2): the placer and
        # its committed-work ledger, loaded from deploy/ at the first publish.
        self.central = None
        self.central_log = None                      # its v2 epoch log (b1_v2.CentralEpochLog)
        self._traffic = None                         # its traffic log (src.measurement.traffic), with the epoch log
        self._v2_runs: dict[str, tuple] = {}         # v2 req_id -> (pipeline_id, route) for W5 events
        self._central_tick: asyncio.Task | None = None
        # 12-PLAN section 13 package 1: a centralised arm on ``direct`` sends each pipeline's route plan to its
        # source stages' workers, which forward stage outputs worker to worker and report here; ``broker`` relays
        # every stage through this broker
        from src.market.ablation import Flags
        self.data_plane = Flags.from_env(os.environ).data_plane
        self._pipelines_lock = asyncio.Lock()

        # Measurement harness
        self._metrics = MetricsCollector()
        self._federation_monitor = FederationMonitor()
        self._metrics.set_federation_monitor(self._federation_monitor)
        self._adaptation_tracker = AdaptationTracker()

        # Health monitoring: consecutive failure count per worker
        self._worker_failures: dict[str, int] = {}
        self._health_check_task: asyncio.Task[None] | None = None

        # Long-lived HTTP client (created in startup, closed in shutdown)
        self._http_client: httpx.AsyncClient | None = None

        # Kafka producer (created in startup if transport='kafka')
        self._producer = None

        # Federation layer
        self._propagator = SummaryPropagator(
            domain_id=config.domain_id,
            peers=config.peer_urls,
            interval_seconds=config.summary_interval_s,
        )
        # Peer summaries cache: domain_id -> list[SubscriptionSummary]
        self._peer_summaries: dict[str, list[SubscriptionSummary]] = {}
        # Peer clearing prices cache: domain_id -> {stage_type: price}
        # Populated by POST /federation/price-signal from federated peers.
        # Merged into local prices in _dispatch_placement_on for cross-domain routing.
        self._peer_prices: dict[str, dict[str, float]] = {}

        # Sharded-oracle: peer topologies most recently fetched by the
        # coordinator. The async publish path calls
        # ``_fetch_sharded_oracle_peer_topologies`` which populates this
        # cache; the synchronous ``_dispatch_placement_on`` then reads
        # from it. State-owners leave this empty.
        self._sharded_peer_topologies: list[NetworkTopology] = []
        # Sharded-oracle peer worker URL cache: ``{node_id: url}`` for
        # workers owned by peer state-owners. Populated alongside the
        # topology snapshots so the coordinator can dispatch stages
        # placed on peer nodes directly via HTTP, without a per-stage
        # federation round-trip.
        self._sharded_peer_worker_urls: dict[str, str] = {}
        # One-shot init log so we can grep for coordinator role activation
        # in smoke tests (per L38 / L53 verification).
        if (
            self.config.placement_mode == "sharded_oracle"
            and is_coordinator_role()
        ):
            logger.info(
                "sharded-oracle: coordinator role active "
                "(IS_COORDINATOR=true, placement_mode=sharded_oracle, "
                "broker_id=%s).",
                self.config.broker_id,
            )
        elif self.config.placement_mode == "sharded_oracle":
            logger.info(
                "sharded-oracle: state-owner role active "
                "(IS_COORDINATOR unset/false, broker_id=%s).",
                self.config.broker_id,
            )

    # ------------------------------------------------------------------
    # Dual-transport dispatch helper
    # ------------------------------------------------------------------

    async def _send_to_worker(
        self,
        worker_url: str,
        payload: dict,
        *,
        worker_id: str | None = None,
        topic: str | None = None,
    ) -> None:
        """Send a stage execution request to a worker via HTTP or Kafka.

        Args:
            worker_url: The worker's base URL (e.g. "http://worker:8081").
            payload: The stage execution payload.
            worker_id: Worker node ID (used in Kafka message for consumer routing).
            topic: Kafka topic (pipeline_type). Required if transport='kafka'.
        """
        if self.config.transport == "kafka":
            msg = {**payload, "target_url": worker_url, "target_worker": worker_id or ""}
            await self._producer.send_and_wait(topic or "default", value=msg)
        else:
            url = f"{worker_url.rstrip('/')}/execute"
            resp = await self._http_client.post(url, json=payload, timeout=30.0)
            resp.raise_for_status()

    # ------------------------------------------------------------------
    # Topology helpers
    # ------------------------------------------------------------------

    def _rebuild_topology(self) -> None:
        """Rebuild the NetworkTopology from the current worker registry.

        Assigns zero intra-domain latency and a fixed cross-domain latency
        (10 ms) when workers share a domain, and a larger default (50 ms)
        otherwise. In a real deployment this would be replaced with measured
        RTT values from a network monitor.

        This method is called every time a worker registers or deregisters.
        It is not async-safe by itself; callers must hold ``_workers_lock``
        or ensure single-threaded access.
        """
        # Arm B1: the capacity-aware mode is the ONLY one that sees effective
        # capacity. Every other mode keeps the nominal view it has always had,
        # so their corpora remain reproducible from their own pins.
        capacity_of = (
            effective_capacity
            if self.config.placement_mode == "capacity_aware"
            else (lambda w: w.capacity)
        )
        nodes = [
            ExecutionUnit(
                node_id=w.node_id,
                domain_id=w.domain_id,
                slice_id=w.slice_id,
                capacity=capacity_of(w),
                current_load=w.current_load,
            )
            for w in self._workers.values()
        ]

        latency_matrix: dict[tuple[str, str], float] = {}
        node_list = list(self._workers.values())
        for i, a in enumerate(node_list):
            for j, b in enumerate(node_list):
                if i >= j:
                    continue
                # Same-domain -> low latency; cross-domain -> higher latency
                if a.domain_id == b.domain_id:
                    latency = 2.0
                else:
                    latency = 20.0
                latency_matrix[(a.node_id, b.node_id)] = latency

        self._topology = NetworkTopology(nodes=nodes, latency_matrix=latency_matrix)
        logger.debug(
            "Topology rebuilt: %d nodes, %d latency pairs.",
            len(nodes),
            len(latency_matrix),
        )
        # Update federation summary with new capacity information
        self._update_and_propagate_summary()

    def _build_local_topology(self) -> NetworkTopology:
        """Build a NetworkTopology snapshot of THIS broker's local workers.

        Used by the sharded-oracle ``GET /sharded-oracle/state`` endpoint
        to publish a snapshot of the local shard's workers. The returned
        topology contains only intra-shard latencies; cross-shard
        latencies are injected by the coordinator via
        ``_cross_latencies`` at merge time.

        This is a lightweight wrapper over the live ``_topology`` cache
        rebuilt on every register/deregister.
        """
        return NetworkTopology(
            nodes=list(self._topology.nodes),
            latency_matrix=dict(self._topology.latency_matrix),
        )

    def _cross_latencies(self) -> dict[tuple[str, str], float]:
        """Return cross-shard pairwise latencies for the sharded oracle.

        For the F1 4-VM testbed the deployment topology is::

            VM1 (DU,    d1, edge)  <-> VM2 (CU/nRT-RIC, d2, edge)
            VM3 (nRT,   d3, cloud) <-> VM4 (SMO,         d4, cloud)
            edge <--- WAN_max=50ms ---> cloud

        We hardcode WAN_max=50 ms between every cross-domain node pair.
        The merge step in ``decide_globally`` overlays these on top of
        the per-shard intra-domain latencies. This is the WAN_max value
        from §4.2.4 of the manuscript.
        """
        nodes = list(self._topology.nodes)
        cross: dict[tuple[str, str], float] = {}
        # Pull peer node ids from the cached snapshots, too.
        peer_nodes: list[ExecutionUnit] = []
        for peer_topo in self._sharded_peer_topologies:
            peer_nodes.extend(peer_topo.nodes)
        for a in nodes:
            for b in peer_nodes:
                if a.domain_id != b.domain_id:
                    cross[(a.node_id, b.node_id)] = 50.0
        # Also peer-to-peer cross-shard pairs (e.g. d2 <-> d3 across the
        # WAN) so the merged topology has full pairwise latency coverage.
        for i, a in enumerate(peer_nodes):
            for b in peer_nodes[i + 1:]:
                if a.domain_id != b.domain_id:
                    cross[(a.node_id, b.node_id)] = 50.0
        return cross

    async def _fetch_sharded_oracle_peer_topologies(self) -> None:
        """Pull each federation peer's sharded-oracle state snapshot.

        Best-effort: a peer that fails (timeout, connection refused) is
        skipped with a warning. Surviving peers populate
        ``self._sharded_peer_topologies`` for the subsequent
        ``_dispatch_placement_on(... "sharded_oracle" ...)`` call.

        Timeout per peer is 2.0 s; failures do not block the publish
        path (the coordinator falls back to whatever peers responded).
        """
        if not self.config.peer_urls:
            self._sharded_peer_topologies = []
            self._sharded_peer_worker_urls = {}
            return
        if self._http_client is None:
            self._sharded_peer_topologies = []
            self._sharded_peer_worker_urls = {}
            return
        peers: list[NetworkTopology] = []
        peer_urls: dict[str, str] = {}
        for peer_url in self.config.peer_urls:
            try:
                resp = await self._http_client.get(
                    f"{peer_url.rstrip('/')}/sharded-oracle/state",
                    timeout=2.0,
                )
                resp.raise_for_status()
                snap = resp.json()
                peers.append(snapshot_to_topology(snap))
                peer_urls.update(snapshot_to_worker_urls(snap))
            except Exception as exc:
                logger.warning(
                    "sharded-oracle: peer state pull from %s failed: %r",
                    peer_url, exc,
                )
        self._sharded_peer_topologies = peers
        self._sharded_peer_worker_urls = peer_urls
        logger.info(
            "sharded-oracle: coordinator pulled %d/%d peer state snapshots "
            "(peer worker urls cached: %d).",
            len(peers), len(self.config.peer_urls), len(peer_urls),
        )

    def _build_capacity_summary(self) -> SubscriptionSummary:
        """Build a capacity-based SubscriptionSummary from registered workers.

        Groups workers by slice and creates one ClusterSummary per slice
        with a zero-vector centroid embedding (capacity-only summary, no
        semantic content). The available_capacity is the sum of spare
        capacity across all workers in that slice.

        This summary is used for federation: peer brokers can see how much
        capacity this domain has, enabling cross-domain pipeline forwarding.
        """
        import numpy as np

        # Group workers by slice_id
        slices: dict[str, float] = {}
        for w in self._workers.values():
            spare = max(0.0, w.capacity - w.current_load)
            slices[w.slice_id] = slices.get(w.slice_id, 0.0) + spare

        # Build one ClusterSummary per slice
        # Use a zero-vector centroid (capacity-only, no semantic matching)
        dim = 384  # all-MiniLM-L6-v2 embedding dimension
        clusters = [
            ClusterSummary(
                cluster_id=f"slice-{slice_id}",
                centroid_embedding=np.zeros(dim, dtype=np.float32),
                radius=1.0,  # broad radius: accept any semantic match
                available_capacity=capacity,
            )
            for slice_id, capacity in slices.items()
        ]

        return SubscriptionSummary(
            domain_id=self.config.domain_id,
            clusters=clusters,
            timestamp=time.time(),
        )

    def _update_and_propagate_summary(self) -> None:
        """Rebuild the capacity summary and push to the propagator.

        Called after any worker register/deregister or load change that
        affects the domain's available capacity.
        """
        summary = self._build_capacity_summary()
        self._propagator.update_local_summary(summary)
        logger.debug(
            "Updated local summary: %d clusters, total capacity %.2f.",
            len(summary.clusters),
            sum(c.available_capacity for c in summary.clusters),
        )
        # Push clearing prices to federation peers (market mode only).
        if self.config.placement_mode == "market":
            import asyncio
            asyncio.ensure_future(self._push_price_signal())

    async def _push_price_signal(self) -> None:
        """Push local clearing prices to all federation peers.

        Best-effort: failures are logged but do not propagate. Stale
        peer prices cause suboptimal routing, not incorrect placement
        (governance constraints are still enforced locally).
        """
        if not self._http_client or not self.config.peer_urls:
            return
        prices = self._compute_clearing_prices_from(self._workers)
        local_prices = prices.get(self.config.domain_id, {})
        if not local_prices:
            return
        payload = {
            "domain_id": self.config.domain_id,
            "prices": local_prices,
        }
        for peer_url in self.config.peer_urls:
            try:
                await self._http_client.post(
                    f"{peer_url}/federation/price-signal",
                    json=payload,
                    timeout=5.0,
                )
            except Exception as exc:
                logger.debug(
                    "Price signal push to %s failed: %s", peer_url, exc,
                )

    def _drop_pipeline(self, pipeline_id: str, success: bool = False) -> None:
        """Forget a finished (``success``) or failed pipeline; a centralised arm's committed work leaves O_v."""
        self._active_pipelines.pop(pipeline_id, None)
        if self.central is not None:
            self.central.release(pipeline_id)
        if self.central_log is not None:
            self.central_log.drop(pipeline_id, success)

    async def _publish_central(self, req: PublishRequest, dag: PipelineDAG) -> PublishResponse:
        """B1-v2 / rr-global: place on tier VMs under caps, capacities and deadlines, or refuse (409).

        The request's origin is ``__origin_domain`` (an edge's generator posting
        to vm1's broker, 11 G-5), else this broker's own domain; ``__sovereign``
        and ``__deadline_ms`` carry the residency tag and the deadline.
        """
        cfg = req.config
        request = b1_v2.CentralRequest(
            req.pipeline_type, cfg.get("__origin_domain") or self.config.domain_id,
            bool(cfg.get("__sovereign", False)), float(cfg.get("__deadline_ms", math.inf)))
        ps, _, why = await self._admit_central(req.pipeline_type, dag, request)
        if ps is None:
            raise HTTPException(status_code=409, detail=f"refused: {why}")
        return PublishResponse(pipeline_id=ps.pipeline_id, placement=ps.placement, status="dispatched")

    def _pick_workers(self, vm_plan: dict[str, str]) -> dict[str, str] | None:
        """stage_id -> the least-loaded worker on its planned VM (labels d1..d4 stand for vm1..vm4, V1p ruling 1);
        None if a planned VM has no worker. Called under ``_workers_lock``."""
        by_vm: dict[str, list[WorkerInfo]] = {}
        for w in self._workers.values():
            by_vm.setdefault(f"vm{w.domain_id[1:]}", []).append(w)
        if not all(by_vm.get(v) for v in vm_plan.values()):
            return None
        taken: dict[str, int] = {}
        placement = {}
        for sid, vm in vm_plan.items():
            w = min(by_vm[vm], key=lambda w: (w.current_load + taken.get(w.node_id, 0), w.node_id))
            taken[w.node_id] = taken.get(w.node_id, 0) + 1
            placement[sid] = w.node_id
        return placement

    async def _admit_central(self, pipeline_type: str, dag: PipelineDAG, request, decide=None, name=None):
        """(pipeline state, VM plan, None) once placed and its source stages dispatched, or (None, None, reason).

        Placement draws on the current epoch's snapshot (F-1); ``decide(plan, reason)`` (the v2 path) logs the
        decision in the same synchronous step, on that epoch: no tick can fall between them. ``name``: the req id
        its ledger events and stage rows carry (the v2 arrival's; else the pipeline id)."""
        if pipeline_type not in b1_v2.TEMPLATES:   # the route menu is defined over these templates only
            raise HTTPException(status_code=422, detail=f"centralised arm {self.central.mode} places "
                                f"{sorted(b1_v2.TEMPLATES)}, not {pipeline_type!r}")
        if request.origin not in self.central.topology.edges:
            raise HTTPException(status_code=422, detail=f"unknown origin {request.origin!r}")
        async with self._workers_lock:
            self._central_log.tick(self._central_log.clock.now_index())
            self.central.refresh_stale(time.time())  # the stale-peer rule, as of this admission
            self._central_log.note_stale()
            pipeline_id = str(uuid.uuid4())
            vm_plan, why = self.central.place(pipeline_id, dag, request, name=name)
            placement = self._pick_workers(vm_plan) if vm_plan is not None else None
            if vm_plan is not None and placement is None:
                self.central.release(pipeline_id)
                why = "no_worker"
            if placement is not None:
                self._central_log.plan(pipeline_id, vm_plan, name or pipeline_id)
            if decide is not None:
                decide(vm_plan if placement is not None else None, why)
            if placement is None:
                return None, None, why

        ps = PipelineState(pipeline_id=pipeline_id, pipeline_type=pipeline_type, dag=dag,
                           placement=placement, origin=request.origin)
        async with self._pipelines_lock:
            self._active_pipelines[pipeline_id] = ps
        meta = {"pipeline_type": pipeline_type, "origin": request.origin}
        if self.central.mode == "sl":   # 15 M-8: posted prices, never a clearing-price field
            meta.update(stage_type_posted_price=self.central.posted, outside_proved_region=True)
        for event in ("created", "placement_complete"):
            await self._metrics.record(TimestampRecord(
                pipeline_id=pipeline_id, stage_id="__pipeline__", event=event,
                timestamp=time.time(), node_id=self.config.broker_id, metadata=meta))
        self._metrics.record_routing_accuracy(pipeline_id, 1.0)
        await self._dispatch_ready_stages(ps)
        return ps, vm_plan, None

    # -- the v2 offered sequence on a centralised arm (12-PLAN BINDING ruling 1, gate V-9; 11 G-5)

    @property
    def _central_log(self) -> "b1_v2.CentralEpochLog":
        """The arm's epoch log: ``EPOCH_LOG_DIR`` (the run directory; unset: nothing written), ``RUN_ID``, the
        run's ``EPOCH_T0`` / ``EPOCH_S`` and arm switches."""
        if self.central_log is None:
            from src.market.ablation import Flags
            from src.measurement.epoch_clock import EpochClock
            env = os.environ
            self.central_log = b1_v2.CentralEpochLog(
                self.central, env.get("EPOCH_LOG_DIR") or None, env.get("RUN_ID") or self.central.mode,
                EpochClock(float(env.get("EPOCH_T0") or 0.0), float(env.get("EPOCH_S") or 2.0)),
                {**Flags.from_env(env).record(), "DATA_PLANE": self.data_plane})
        return self.central_log

    @property
    def _traffic_log(self):
        """A centralised arm's traffic log (12-PLAN section 13 package 2) in its epoch log's run directory; None
        without one. This broker's domain is its VM's (vm1's broker: E1)."""
        if self._traffic is None and self.central is not None and self._central_log.run_dir is not None:
            from src.measurement.traffic import TrafficLog
            self._traffic = TrafficLog(self._central_log.run_dir, self.config.domain_id, self.central.mode,
                                       epoch_of=self._central_log.clock.index)
        return self._traffic

    @property
    def _centre(self) -> str:
        """This broker's endpoint in the traffic log, "<host domain>:centre": the analysis counts it as a third
        party or as its host's domain (``CENTRE_DOMAIN``)."""
        return f"{self.config.domain_id}:centre"

    def _domain_of_label(self, label: str) -> str:
        """A worker label "dN" (vmN's) as its topology domain."""
        return self.central.domain_of.get(f"vm{label[1:]}", "?") if label else "?"

    def _traffic_sender(self, path: str, body) -> str:
        """The domain an inbound call comes from: a worker's VM's, a generator's origin edge."""
        body = body if isinstance(body, dict) else {}
        if path == "/v2/submit":
            req = body.get("request") or {}
            return req.get("origin") or self._central_log.origin_of.get(body.get("req_id"), "?")
        if path == "/register":
            return self._domain_of_label(body.get("domain_id", ""))
        w = self._workers.get(body.get("node_id", ""))
        return self._domain_of_label(w.domain_id) if w else "?"

    def _watch_traffic(self) -> None:
        """Every outbound call of the HTTP client (dispatch, route plans, skips, health probes) goes on the traffic
        log, its receiver's domain from the worker its URL names."""
        def key(u):
            u = httpx.URL(str(u))
            return u.host, u.port

        async def on_response(r: httpx.Response) -> None:
            log = self._traffic_log
            if log is None:
                return
            await r.aread()
            k = key(r.request.url)
            w = next((w for w in self._workers.values() if key(w.url) == k), None)
            log.observe(r, self._centre, self._domain_of_label(w.domain_id) if w else "?")

        self._http_client.event_hooks["response"].append(on_response)

    async def _central_tick_loop(self) -> None:
        """Snapshot every epoch at its tick, arrivals or not (the replay needs each epoch's residuals); ask every
        VM's workers for /health each epoch (the stale-peer rule's liveness), never waiting on them."""
        log = self._central_log
        probe = None
        while True:
            k = log.clock.now_index() + 1
            await asyncio.sleep(max(0.0, log.clock.start(k) - time.time()))
            log.tick(k)
            if probe is None or probe.done():
                probe = asyncio.get_running_loop().create_task(self._probe_vms())

    async def _probe_vms(self, now: float | None = None) -> None:
        """One /health per registered worker, bounded by Delta / 2; an answer marks its VM seen (``vmN`` = label dN)
        and is the centre's RTT probe from its host domain to the VM's (``CentralisedPlacer.observe_rtt``)."""
        cap = min(2.0, self._central_log.clock.delta_s / 2)

        async def one(w):
            t = time.perf_counter()
            try:
                r = await self._http_client.get(f"{w.url.rstrip('/')}/health", timeout=cap)
                r.raise_for_status()
            except Exception:  # noqa: BLE001 - a silent VM is what the rule detects
                return
            self.central.observe_rtt(self.config.domain_id, self._domain_of_label(w.domain_id),
                                     1000 * (time.perf_counter() - t))
            self.central.seen(f"vm{w.domain_id[1:]}", time.time() if now is None else now)

        await asyncio.gather(*(one(w) for w in list(self._workers.values())))

    async def submit_v2(self, body: dict) -> dict:
        """``POST /v2/submit`` on a centralised arm: a v2 edge generator's request (origin, value, deadline, tag)
        or W5 event, answered as the DomainBroker answers it (``status``, ``decision``, ``t_admit``)."""
        from src.broker.domain_broker import dec_event, dec_request

        if "event" in body:
            return await self._central_event(body["req_id"], dec_event(body["event"]))
        req = dec_request(body["request"])
        t = time.time()
        dag = b1_v2.TEMPLATES[req.template]()
        request = b1_v2.CentralRequest(req.template, req.origin, req.sovereign, req.deadline_ms)
        got = {}

        def decide(plan, why):   # t_admit: the commit to O_v, the admission the epoch's snapshot paid for
            route = b1_v2.plan_route(plan, dag, request, self.central.topology) if plan is not None else None
            got.update(route=route, d=self._central_log.record(
                req, t, plan, why, time.time() if plan is not None else None, route))
        ps, _, _ = await self._admit_central(req.template, dag, request, decide, name=req.req_id)
        if ps is not None:
            self._v2_runs[req.req_id] = (ps.pipeline_id, got["route"])
        d = got["d"]
        return {"status": "decided", "decision": dataclasses.asdict(d), "t_admit": d.t_admit}

    async def _central_event(self, req_id: str, ev) -> dict:
        """W5 on a running pipeline: a revoke skips a committed, undispatched stage (its work leaves O_v); an append
        offers its fragment as a request, placed by the arm and joined to the pipeline after ``ev.after``."""
        from src.broker.admission import skip_stage
        from src.pipeline.dag import Edge

        pid, route = self._v2_runs.get(req_id, (None, None))
        ps = self._active_pipelines.get(pid) if pid else None
        if ps is None or ps.failed:
            logger.info("W5 %s for %s: not running", ev.kind, req_id)
            return {"status": "not_running", "req_id": req_id}
        if ev.kind == "revoke":
            sid = ev.stage_id
            if sid not in ps.dag.stages or sid in ps.completed_stages:
                return {"status": "applied", "revoked": False}
            if self._direct and sid in ps.dispatched_stages:  # planned: its worker skips it unless it started
                w, ok = self._workers.get(ps.placement[sid]), False
                if w is not None:
                    try:
                        r = await self._http_client.post(f"{w.url.rstrip('/')}/v2/skip", timeout=30.0,
                                                         json={"pipeline_id": pid, "stage_id": sid})
                        r.raise_for_status()
                        ok = bool(r.json()["skipped"])
                    except httpx.HTTPError as exc:
                        logger.warning("skip of %s/%s failed: %s", pid, sid, exc)
                if ok:  # the skipped stage's report passes its input on; its work leaves O_v now
                    async with self._pipelines_lock:
                        self.central.done(pid, sid, op="revoke")
                        self._central_log.done_at(pid, sid, time.time())
                return {"status": "applied", "revoked": ok}
            if sid in ps.dispatched_stages:
                return {"status": "applied", "revoked": False}
            async with self._pipelines_lock:
                ps.dag = skip_stage(ps.dag, sid)
                ps.all_stages.discard(sid)
                ps.placement.pop(sid, None)
                self.central.done(pid, sid, op="revoke")
                self._central_log.done_at(pid, sid, time.time())
            await self._dispatch_ready_stages(ps)
            return {"status": "applied", "revoked": True}
        frag, t = ev.fragment, time.time()
        parent = route if isinstance(route, b1_v2.Route) else None
        sub = PipelineDAG()
        for st in ev.stages:
            sub.add_stage(st)
        request = b1_v2.CentralRequest(frag.template, frag.origin, frag.sovereign, frag.deadline_ms)
        frag_route = (b1_v2.admissible_routes(frag, self.central.topology, fragment=parent)[0] if parent
                      else f"{frag.template}/{frag.origin}/split/frag")
        async with self._workers_lock:   # placement and record in one step, on the epoch it drew on (F-1)
            self._central_log.tick(self._central_log.clock.now_index())
            plan, why = self.central.append(pid, sub, request, edge=parent.edge if parent else None,
                                            name=frag.req_id)
            placement = self._pick_workers(plan) if plan is not None else None
            if plan is not None and placement is None:
                self.central.release(b1_v2.append_key(pid))
                plan, why = None, "no_worker"
            if placement is not None:
                self._central_log.plan(pid, plan, frag.req_id)
            t_admit = time.time() if placement is not None else None
            d = self._central_log.record(frag, t, plan, why, t_admit, frag_route, stages=ev.stages,
                                         parent_route=parent)
        if placement is not None:
            async with self._pipelines_lock:
                for st in ev.stages:
                    ps.dag.add_stage(st)
                    ps.all_stages.add(st.id)
                    for a in ev.after:
                        ps.dag.add_edge(Edge(a, st.id, math.inf))
                ps.placement.update(placement)
            await self._dispatch_ready_stages(ps)
        return {"status": "applied", "fragment": frag.req_id, "decision": dataclasses.asdict(d), "t_admit": t_admit}

    def _update_worker_load(self, node_id: str, delta: float) -> None:
        """Adjust the current_load of a worker and resync the topology node.

        Args:
            node_id: Worker to update.
            delta: Load change (positive = more load, negative = released load).
        """
        worker = self._workers.get(node_id)
        if worker is None:
            return
        worker.current_load = max(0.0, worker.current_load + delta)
        # Update the corresponding ExecutionUnit in the topology
        for eu in self._topology.nodes:
            if eu.node_id == node_id:
                eu.current_load = worker.current_load
                break

    # ------------------------------------------------------------------
    # Placement dispatch (Task 4)
    # ------------------------------------------------------------------

    def _compute_clearing_prices_from(
        self, workers: dict[str, WorkerInfo],
    ) -> dict[str, dict[str, float]]:
        """Compute market clearing prices from a workers snapshot.

        Each worker bids on all known stage types with its bid_cost_ms.
        Demand per stage type is estimated as 1 (one stage execution per
        pipeline arrival). The clearing price = marginal cost at the
        demand quantity within each (domain, stage_type) group.

        Args:
            workers: Snapshot of the worker registry to compute bids from.

        Returns:
            {domain_id: {stage_type: clearing_price}}
        """
        from src.broker.market import WorkerBid, compute_clearing_prices

        known_stage_types = self._known_stage_types()

        bids = []
        for w in workers.values():
            if self.config.dynamic_bidding:
                # M/M/1 congestion pricing: cost diverges as utilization → 1.
                # Slow/loaded workers produce higher clearing prices in their
                # domain, enabling cross-domain routing to cheaper domains.
                utilization = min(
                    w.current_load / max(w.capacity, 1e-6), 0.99,
                )
                cost = w.bid_cost_ms / (1.0 - utilization)
            else:
                cost = w.bid_cost_ms
            for st in known_stage_types:
                bid = WorkerBid(
                    worker_id=w.node_id,
                    domain_id=w.domain_id,
                    stage_type=st,
                    compute_ms=cost,
                    cost_per_stage=cost,
                )
                bids.append(bid)

        demand = {st: 1 for st in known_stage_types}
        return compute_clearing_prices(bids, demand)

    def _compute_clearing_prices(self) -> dict[str, dict[str, float]]:
        """Compute market clearing prices from the live worker registry.

        Convenience wrapper around _compute_clearing_prices_from that
        reads self._workers. Callers that already hold a workers snapshot
        should use _compute_clearing_prices_from directly.
        """
        return self._compute_clearing_prices_from(self._workers)

    def _known_stage_types(self) -> set[str]:
        """Return the set of stage types of the active pipelines (v1 read a never-assigned ``_pipelines``).

        Falls back to a default set if no pipelines have been submitted yet.
        """
        stage_types: set[str] = set()
        for ps in self._active_pipelines.values():
            if hasattr(ps, "dag") and ps.dag is not None:
                for stage in ps.dag.stages.values():
                    stage_types.add(stage.stage_type)
        if not stage_types:
            # Default stage types from the 3 O-RAN pipeline templates
            stage_types = {
                "data_collect", "preprocess", "feature_extract",
                "predict", "detect", "fuse", "aggregate", "report",
            }
        return stage_types

    def _dispatch_placement_on(
        self,
        dag,
        topology: NetworkTopology,
        governance: GovernancePolicy,
        workers: dict[str, WorkerInfo],
    ) -> dict[str, str] | None:
        """Route placement to the correct algorithm using snapshot state.

        All placement algorithms receive the snapshotted topology,
        governance, and workers rather than reading self._* directly.
        This allows the caller to release _workers_lock before calling
        this method, eliminating lock contention on the publish hot path.

        Args:
            dag: The pipeline DAG to place.
            topology: Snapshotted network topology.
            governance: Snapshotted governance policy.
            workers: Snapshotted worker registry (for market clearing prices).

        Returns:
            Placement dict {stage_id: node_id} or None if rejected (market mode).

        Raises:
            RuntimeError: If no feasible placement exists (neural/heuristic modes).
        """
        mode = self.config.placement_mode

        if mode == "market":
            prices = self._compute_clearing_prices_from(workers)
            # Merge peer clearing prices from federation so
            # market_mode_placement can compare cross-domain costs.
            for domain_id, peer_prices in self._peer_prices.items():
                if domain_id not in prices:
                    prices[domain_id] = dict(peer_prices)
            return market_mode_placement(
                dag,
                topology,
                governance,
                prices,
                self.config.wan_cost_ms,
                self.config.domain_id,
                load_aware=self.config.market_load_aware,
            )
        elif mode == "sharded_oracle":
            # Sharded oracle: coordinator merges its local topology with
            # peer state-owner snapshots (fetched by the async publish path
            # into ``self._sharded_peer_topologies``) and runs the global
            # solver over the merged topology. State-owners should not
            # receive pipeline submissions in this design (workload targets
            # VM1); fall back to local-only placement and warn.
            if is_coordinator_role():
                logger.info(
                    "sharded-oracle: coordinator decide over %d local "
                    "nodes + %d peer shard(s).",
                    len(topology.nodes),
                    len(self._sharded_peer_topologies),
                )
                return decide_globally(
                    dag=dag,
                    local_topology=topology,
                    peer_topologies=self._sharded_peer_topologies,
                    cross_latencies=self._cross_latencies(),
                    governance=governance,
                    alpha=self.config.alpha,
                    beta=self.config.beta,
                    gamma=self.config.gamma,
                )
            else:
                logger.warning(
                    "sharded-oracle state-owner '%s' received a pipeline "
                    "submission directly; expected workload to target the "
                    "coordinator (VM1). Falling back to local placement.",
                    self.config.broker_id,
                )
                return find_placement(
                    dag=dag,
                    topology=topology,
                    governance=governance,
                    alpha=self.config.alpha,
                    beta=self.config.beta,
                    gamma=self.config.gamma,
                )
        elif mode == "locality":
            return locality_placement(
                dag, topology, governance, self.config.domain_id,
            )
        elif mode == "latency":
            return latency_greedy_placement(
                dag, topology, governance,
            )
        elif mode == "spillover":
            return spillover_placement(
                dag, topology, governance, self.config.domain_id,
            )
        else:
            return find_placement(
                dag=dag,
                topology=topology,
                governance=governance,
                alpha=self.config.alpha,
                beta=self.config.beta,
                gamma=self.config.gamma,
            )

    def _dispatch_placement(self, dag) -> dict[str, str] | None:
        """Route placement using live state (convenience wrapper).

        Delegates to _dispatch_placement_on with self._topology,
        self._governance, and self._workers. Used by failure-recovery
        paths that already hold _workers_lock.
        """
        return self._dispatch_placement_on(
            dag, self._topology, self._governance, dict(self._workers),
        )

    # ------------------------------------------------------------------
    # Health monitoring
    # ------------------------------------------------------------------

    async def _health_check_loop(self) -> None:
        """Periodically ping every registered worker's GET /health endpoint.

        Workers that fail ``health_check_max_failures`` consecutive health
        checks are considered dead and removed from the registry. In-flight
        pipelines with stages on the dead worker are re-placed onto surviving
        workers when possible.
        """
        interval = self.config.health_check_interval_s
        max_failures = self.config.health_check_max_failures

        while True:
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break

            # Snapshot current workers under lock
            async with self._workers_lock:
                workers_snapshot = dict(self._workers)

            dead_workers: list[str] = []

            async def _probe(nid: str, w: WorkerInfo) -> tuple[str, bool, float | None]:
                """Probe a single worker; return (node_id, healthy, reported_load).

                The HealthModel response body carries the worker's
                instantaneous current_load (worker.py:333-342). Parsing it
                here lets the broker's M/M/1 pricing (which reads
                ``WorkerInfo.current_load``) reflect real worker state
                rather than a local dispatch/completion estimate. Without
                this sync the price signal lags actual load by 5+ seconds
                at 15 pps arrival, defeating admission control
                (see L53/sat-15 discovery, 2026-04-22).
                """
                try:
                    resp = await self._http_client.get(
                        f"{w.url.rstrip('/')}/health", timeout=2.0
                    )
                    resp.raise_for_status()
                    reported_load: float | None = None
                    try:
                        body = resp.json()
                        if isinstance(body, dict) and "current_load" in body:
                            reported_load = float(body["current_load"])
                    except Exception:
                        # Tolerate malformed/empty body; health is still green.
                        reported_load = None
                    return nid, True, reported_load
                except Exception as exc:
                    # Broker-side resource failure (e.g. connection-pool
                    # exhaustion) is not evidence about this worker.
                    if not health_safety.is_worker_fault(exc):
                        logger.warning(
                            "Health probe for '%s' failed on a broker-side "
                            "resource (%s); not counted against the worker.",
                            nid, type(exc).__name__,
                        )
                        return nid, None, None
                    return nid, False, None

            # --- Concurrent health probes ---
            # All registered workers are probed in parallel via
            # asyncio.gather.  This keeps the total probe time bounded by
            # the slowest single response (plus the 2 s timeout) rather
            # than growing linearly with the number of workers.
            results = await asyncio.gather(
                *(_probe(nid, w) for nid, w in workers_snapshot.items())
            )

            # --- Consecutive-failure tracking + load sync ---
            # A successful probe resets the failure counter to zero and
            # synchronises the worker's reported current_load into the
            # registry. Each failed probe increments the counter. Once a
            # worker reaches ``max_failures`` consecutive failures it is
            # declared dead. Using a consecutive (not cumulative) counter
            # avoids false positives from transient network blips.
            for node_id, healthy, reported_load in results:
                if healthy is None:
                    continue          # inconclusive: broker-side failure
                if healthy:
                    self._worker_failures.pop(node_id, None)
                    if reported_load is not None:
                        async with self._workers_lock:
                            w = self._workers.get(node_id)
                            if w is not None:
                                w.current_load = reported_load
                else:
                    count = self._worker_failures.get(node_id, 0) + 1
                    self._worker_failures[node_id] = count
                    logger.warning(
                        "Health check failed for worker '%s' (%d/%d).",
                        node_id,
                        count,
                        max_failures,
                    )
                    if count >= max_failures:
                        dead_workers.append(node_id)

            # Remove dead workers and trigger re-placement for any
            # in-flight pipelines that had stages on those workers.
            for node_id in health_safety.evictable(dead_workers, len(workers_snapshot)):
                await self._remove_dead_worker(node_id)

    async def _remove_dead_worker(self, node_id: str) -> None:
        """Remove a worker that has failed health checks and re-place its stages.

        Args:
            node_id: The dead worker's node_id.
        """
        logger.error(
            "Worker '%s' declared dead after %d consecutive health check failures.",
            node_id,
            self.config.health_check_max_failures,
        )
        self._worker_failures.pop(node_id, None)

        # Record a failure event so the AdaptationTracker can later compute
        # the time delta between failure detection and successful recovery.
        self._adaptation_tracker.record_failure("worker_health", node_id, time.time())

        # Detection is now complete; record this boundary so that
        # detection time and re-placement time can be measured separately.
        self._adaptation_tracker.record_detection_complete(
            "worker_health", node_id, time.time()
        )

        # Remove the dead worker from the registry and rebuild the
        # NetworkTopology so subsequent placement calls exclude it.
        async with self._workers_lock:
            removed = self._workers.pop(node_id, None)
            if removed is not None:
                self._rebuild_topology()

        # Scan active pipelines for stages assigned to the dead worker and
        # attempt to re-place them onto surviving workers.
        await self._replace_failed_stages(node_id)

    async def _replace_failed_stages(self, dead_node_id: str) -> None:
        """Re-place pipeline stages that were assigned to a dead worker.

        For each active (non-completed, non-failed) pipeline with stages on
        the dead worker, attempts to re-compute placement for the incomplete
        stages using the remaining workers. If re-placement succeeds, updates
        the placement and dispatches the re-placed stages. If it fails, marks
        the pipeline as failed.

        When FUNNEL_BYPASS_REPLACE is active, stages that are predecessors of
        fan-in (funnel) stages are NOT re-placed. This lets the dead worker
        remain in the placement map so that _find_ready_stages can detect it
        and invoke apply_funnel_policy with the actual funnel mode.

        Args:
            dead_node_id: The node_id of the dead worker.
        """
        from src.broker.funnel_resilience import (
            find_funnel_predecessor_stages,
            get_funnel_bypass_replace,
        )

        bypass = get_funnel_bypass_replace()

        # Collect affected pipelines under lock
        async with self._pipelines_lock:
            affected: list[PipelineState] = [
                ps
                for ps in self._active_pipelines.values()
                if not ps.failed
                and dead_node_id in ps.placement.values()
            ]

        for ps in affected:
            # Identify stages on the dead worker that have not yet completed.
            # Already-completed stages do not need re-placement because their
            # results have already been collected.
            dead_stages = [
                sid
                for sid, nid in ps.placement.items()
                if nid == dead_node_id and sid not in ps.completed_stages
            ]
            if not dead_stages:
                continue

            # When bypass is active, exclude stages that are predecessors of
            # fan-in stages from re-placement.
            if bypass:
                funnel_preds = find_funnel_predecessor_stages(ps.dag)
                stages_to_replace = [
                    sid for sid in dead_stages if sid not in funnel_preds
                ]
            else:
                stages_to_replace = dead_stages

            # --- Re-placement strategy ---
            # Invoke the full DAG placement solver (find_placement) on the
            # *complete* DAG, not just the failed stages.  This is necessary
            # because the solver requires the full graph topology (edges,
            # latency bounds, sovereignty labels) to produce a feasible
            # assignment.  Only the assignments for `stages_to_replace` are
            # extracted from the result; all other stages keep their current
            # placement.  Passing a partial sub-graph would require
            # constraint-preserving extraction (future work).
            # A centralised arm (B1, B1-C, RR) never re-places through this
            # v1 objective, as on the dispatch-failure path: the pipeline fails.
            replaced = False
            if stages_to_replace:
                async with self._workers_lock:
                    if self._topology.nodes and self.central is None:
                        try:
                            new_placement = find_placement(
                                dag=ps.dag,
                                topology=self._topology,
                                governance=self._governance,
                                alpha=self.config.alpha,
                                beta=self.config.beta,
                                gamma=self.config.gamma,
                            )
                            # Cherry-pick only the stages to replace from the new solution.
                            for sid in stages_to_replace:
                                ps.placement[sid] = new_placement[sid]
                            replaced = True
                        except RuntimeError as exc:
                            logger.warning(
                                "Re-placement failed for pipeline '%s': %s",
                                ps.pipeline_id,
                                exc,
                            )
            else:
                # All dead stages are funnel predecessors and bypass is active;
                # nothing to re-place, but this is intentional (not a failure).
                replaced = True

            if replaced:
                logger.info(
                    "Re-placed stages %s of pipeline '%s' (dead worker: '%s').",
                    dead_stages,
                    ps.pipeline_id,
                    dead_node_id,
                )
                # Record recovery so the AdaptationTracker can compute the
                # failure-to-recovery time delta.
                self._adaptation_tracker.record_recovery(
                    "worker_health", dead_node_id, time.time()
                )
                # Dispatch the re-placed stages whose predecessors are done.
                await self._dispatch_ready_stages(ps)
            else:
                # --- Pipeline failure path ---
                # When re-placement fails (e.g., no surviving node satisfies
                # the constraint set), the pipeline is marked as permanently
                # failed and removed from the active set.  The metrics
                # collector records a failed completion for aggregate stats.
                async with self._pipelines_lock:
                    ps.failed = True
                    ps.error = (
                        f"Worker '{dead_node_id}' died; re-placement failed "
                        f"for stages {dead_stages}."
                    )
                    self._drop_pipeline(ps.pipeline_id)
                await self._metrics.complete_pipeline(
                    ps.pipeline_id, success=False, error=ps.error
                )
                logger.error(
                    "Pipeline '%s' failed: no re-placement for stages %s.",
                    ps.pipeline_id,
                    dead_stages,
                )

    # ------------------------------------------------------------------
    # Federation forwarding
    # ------------------------------------------------------------------

    async def _try_federation_forward(
        self, req: "PublishRequest"
    ) -> Optional["PublishResponse"]:
        """Attempt to forward a pipeline request to a federation peer.

        Tries each peer broker in order. Returns a ``PublishResponse`` if a
        peer accepts the pipeline, or ``None`` if all peers fail.

        The request is tagged with ``__forwarded_from`` to prevent infinite
        forwarding loops between peers.
        """
        for peer_url in self._propagator.peers:
            try:
                fwd_config = dict(req.config)
                fwd_config["__forwarded_from"] = self.config.domain_id
                resp = await self._http_client.post(
                    f"{peer_url.rstrip('/')}/publish",
                    json={
                        "pipeline_type": req.pipeline_type,
                        "config": fwd_config,
                    },
                    timeout=30.0,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    self._federation_monitor.record_summary_sent(
                        size_bytes=len(resp.content),
                        from_domain=self.config.domain_id,
                        to_domain=result.get("placement", {}).get(
                            "__domain__", peer_url
                        ),
                    )
                    logger.info(
                        "Pipeline forwarded to peer '%s': pipeline_id=%s",
                        peer_url,
                        result.get("pipeline_id"),
                    )
                    return PublishResponse(
                        pipeline_id=result["pipeline_id"],
                        placement=result.get("placement", {}),
                        status="forwarded",
                    )
                else:
                    logger.debug(
                        "Peer '%s' rejected forwarded pipeline: HTTP %d %s",
                        peer_url,
                        resp.status_code,
                        resp.text[:200],
                    )
            except Exception as exc:
                logger.warning(
                    "Federation forward to '%s' failed: %r",
                    peer_url,
                    exc,
                )
        return None

    # ------------------------------------------------------------------
    # Stage dispatch
    # ------------------------------------------------------------------

    async def _dispatch_stage(
        self,
        pipeline_state: PipelineState,
        stage_id: str,
        http_client: httpx.AsyncClient,
    ) -> None:
        """Send a stage execution request to the assigned worker.

        Records a 'dispatched' timestamp in the MetricsCollector and fires a
        POST /execute to the worker. Failures are logged and mark the pipeline
        as failed; they do not raise so that other concurrent dispatches can
        proceed.

        Args:
            pipeline_state: The owning pipeline's state.
            stage_id: The stage to dispatch.
            http_client: Shared async HTTP client for this dispatch round.
        """
        node_id = pipeline_state.placement[stage_id]
        worker = self._workers.get(node_id)
        # Sharded-oracle coordinator: stages may be placed on peer-owned
        # workers. Look up the dispatch URL in the cached peer-worker map
        # populated by ``_fetch_sharded_oracle_peer_topologies``.
        peer_dispatch = False
        if worker is None:
            peer_url = self._sharded_peer_worker_urls.get(node_id)
            if peer_url is not None:
                # Synthesise a transient WorkerInfo for dispatch only; do
                # NOT register the peer worker in ``self._workers`` (the
                # state-owner broker keeps authoritative ownership).
                worker = WorkerInfo(
                    node_id=node_id,
                    domain_id=node_id.split("-")[0]
                    if "-" in node_id else "",
                    slice_id="",
                    capacity=0.0,
                    url=peer_url,
                    current_load=0.0,
                )
                peer_dispatch = True
        if worker is None:
            logger.error(
                "Cannot dispatch stage '%s': worker '%s' not found "
                "(local registry size=%d, peer URL cache size=%d).",
                stage_id, node_id,
                len(self._workers), len(self._sharded_peer_worker_urls),
            )
            async with self._pipelines_lock:
                pipeline_state.failed = True
                pipeline_state.error = f"Worker '{node_id}' not registered."
                self._drop_pipeline(pipeline_state.pipeline_id)
            return

        stage = pipeline_state.dag.get_stage(stage_id)

        # Record dispatch timestamp
        await self._metrics.record(
            TimestampRecord(
                pipeline_id=pipeline_state.pipeline_id,
                stage_id=stage_id,
                event="dispatched",
                timestamp=time.time(),
                node_id=node_id,
                metadata={"pipeline_type": pipeline_state.pipeline_type},
            )
        )

        payload = {
            "pipeline_id": pipeline_state.pipeline_id,
            "stage_id": stage_id,
            "stage_type": stage.stage_type,
            "computational_demand": stage.computational_demand,
            "input_data": "",
            "metadata": {
                "broker_id": self.config.broker_id,
                "pipeline_type": pipeline_state.pipeline_type,
                # The worker's endpoint backend picks device/light/endpoint by tier.
                "tier": (stage.metadata or {}).get("domain", ""),
            },
        }
        # Sharded-oracle peer dispatch: tell the worker to deliver its
        # result to THIS coordinator (which owns the pipeline state),
        # not to the worker's registration broker.
        if peer_dispatch:
            self_url = (
                self.config.self_url
                or os.environ.get("BROKER_SELF_URL")
                or f"http://{self.config.broker_id}:{self.config.port}"
            )
            payload["result_url"] = self_url.rstrip("/")

        # Reserve load at dispatch time (not placement time).
        # Released in stage_result handler via _update_worker_load(-demand).
        async with self._workers_lock:
            self._update_worker_load(node_id, stage.computational_demand)

        try:
            if self.central_log is not None:   # G-e: the end of the stage's dispatch lag
                self.central_log.sent(pipeline_state.pipeline_id, stage_id, time.time())
            await self._send_to_worker(
                worker.url, payload,
                worker_id=node_id, topic=pipeline_state.pipeline_type,
            )
            logger.debug(
                "Dispatched stage '%s' (pipeline=%s) to worker '%s'.",
                stage_id,
                pipeline_state.pipeline_id,
                node_id,
            )
        except Exception as exc:
            # --- Dispatch failure: single-stage retry path ---
            # When a POST /execute fails (network error, worker crash, etc.),
            # the broker treats the worker as unreachable: it removes the
            # worker from the registry, rebuilds the topology, and attempts
            # a single re-placement + re-dispatch cycle for this stage.
            logger.warning(
                "Dispatch of stage '%s' to worker '%s' failed: %s. "
                "Attempting re-placement.",
                stage_id,
                node_id,
                exc,
            )
            # Do NOT evict the worker on a single dispatch failure.
            # Transient errors (network blips, connection pool contention,
            # slow responses) should not permanently remove workers.
            # The health check loop (with consecutive-failure threshold)
            # handles actual worker death.  Instead, increment the failure
            # counter so the health check is aware of the issue.
            async with self._workers_lock:
                count = self._worker_failures.get(node_id, 0) + 1
                self._worker_failures[node_id] = count

            self._adaptation_tracker.record_failure(
                "dispatch_fail", node_id, time.time()
            )
            self._adaptation_tracker.record_detection_complete(
                "dispatch_fail", node_id, time.time()
            )

            # Re-place using the full DAG (see _replace_failed_stages for
            # the rationale).  Only this single stage's assignment is
            # extracted from the new solution.
            re_placed = False
            async with self._workers_lock:
                if self._topology.nodes and self.central is None:
                    try:
                        new_placement = find_placement(
                            dag=pipeline_state.dag,
                            topology=self._topology,
                            governance=self._governance,
                            alpha=self.config.alpha,
                            beta=self.config.beta,
                            gamma=self.config.gamma,
                        )
                        new_node = new_placement[stage_id]
                        pipeline_state.placement[stage_id] = new_node
                        re_placed = True
                    except RuntimeError:
                        pass

            if re_placed:
                # Attempt a single re-dispatch to the replacement worker.
                # If this also fails, the pipeline is marked as failed below
                # (no further retry attempts).
                new_node_id = pipeline_state.placement[stage_id]
                new_worker = self._workers.get(new_node_id)
                if new_worker is not None:
                    logger.info(
                        "Re-placed stage '%s' to worker '%s'.", stage_id, new_node_id
                    )
                    self._adaptation_tracker.record_recovery(
                        "dispatch_fail", node_id, time.time()
                    )
                    try:
                        await self._send_to_worker(
                            new_worker.url, payload,
                            worker_id=new_node_id, topic=pipeline_state.pipeline_type,
                        )
                        return
                    except Exception as exc2:
                        logger.error(
                            "Re-dispatch of stage '%s' to '%s' also failed: %s",
                            stage_id,
                            new_node_id,
                            exc2,
                        )

            # Release load for this dispatched stage (reserved at dispatch time).
            async with self._workers_lock:
                self._update_worker_load(node_id, -stage.computational_demand)

            # Mark pipeline as permanently failed.
            async with self._pipelines_lock:
                pipeline_state.failed = True
                pipeline_state.error = (
                    f"Dispatch of stage '{stage_id}' to '{node_id}' failed "
                    f"and re-placement was unsuccessful: {exc}"
                )
                self._drop_pipeline(pipeline_state.pipeline_id)

    async def _dispatch_ready_stages(
        self,
        pipeline_state: PipelineState,
    ) -> None:
        """Dispatch all stages whose predecessors have completed.

        Uses the shared ``BaseBroker._find_ready_stages`` helper to consult
        the funnel resilience policy for fan-in stages with dead predecessors.

        Args:
            pipeline_state: The pipeline to advance.
        """
        from src.broker.base import BaseBroker

        if pipeline_state.failed:
            return

        # Determine dead workers (workers in placement but not in registry)
        dead_workers: set[str] = set()
        async with self._workers_lock:
            live_workers = set(self._workers.keys())
        placement_workers = set(pipeline_state.placement.values())
        dead_workers = placement_workers - live_workers

        ready, funnel_result = BaseBroker._find_ready_stages(
            pipeline_state, dead_workers=dead_workers,
        )

        # Handle funnel policy results
        if funnel_result is not None and funnel_result.pipeline_failed:
            error_msg = (
                f"funnel_{funnel_result.action}: pipeline failed due to "
                f"funnel resilience policy ({funnel_result.action} mode)"
            )
            async with self._pipelines_lock:
                pipeline_state.failed = True
                pipeline_state.error = error_msg
                self._drop_pipeline(pipeline_state.pipeline_id)
            await self._metrics.complete_pipeline(
                pipeline_state.pipeline_id, success=False, error=error_msg,
            )
            return

        if not ready:
            return
        if self._direct:
            await self._send_route_plan(pipeline_state, ready)
            return

        # Track dispatched stages BEFORE dispatch (prevents re-dispatch
        # if a result callback arrives while dispatch is in-flight).
        async with self._pipelines_lock:
            pipeline_state.dispatched_stages.update(ready)
        if self.central_log is not None:   # the stage row's epoch is its dispatch epoch (as the DomainBroker's)
            for sid in ready:
                self.central_log.dispatched(pipeline_state.pipeline_id, sid, time.time(),
                                            pipeline_state.dag.predecessors(sid))

        tasks = [
            self._dispatch_stage(pipeline_state, sid, self._http_client)
            for sid in ready
        ]
        await asyncio.gather(*tasks)

    @property
    def _direct(self) -> bool:
        return self.central is not None and self.data_plane == "direct"

    async def _send_route_plan(self, ps: PipelineState, ready) -> None:
        """Direct data plane: the stages not yet planned (the pipeline, or an appended fragment once its ``after``
        stages are done) go into one route plan (``route_dispatch.stage_assignment``), sent to its first stages'
        workers; the workers forward the rest and report each stage here."""
        from src.broker.route_dispatch import stage_assignment

        todo = [s for s in ps.dag.topological_sort() if s not in ps.dispatched_stages]
        roots = [s for s in todo if not any(p in todo for p in ps.dag.predecessors(s))]
        if not set(roots) <= set(ready):
            return
        log = self._central_log
        info, done = log.stage_info.get(ps.pipeline_id, {}), log.finished.get(ps.pipeline_id, {})
        broker = self.config.self_url or os.environ.get("BROKER_SELF_URL", "")  # "": the worker's own broker (vm1's)
        async with self._workers_lock:
            stages = {}
            for sid in todo:
                w = self._workers[ps.placement[sid]]
                vm = f"vm{w.domain_id[1:]}"
                stages[sid] = {"stage": dataclasses.asdict(ps.dag.get_stage(sid)), "domain": self.central.domain_of[vm],
                               "broker": broker, "vm": vm, "node": w.node_id, "url": w.url}
                self._update_worker_load(w.node_id, ps.dag.get_stage(sid).computational_demand)
        async with self._pipelines_lock:
            ps.dispatched_stages.update(todo)
        plan = {"req_id": ps.pipeline_id, "origin": ps.origin,
                "t_admit": max([info[s]["t_admit"] for s in todo if s in info] or [time.time()]),
                "edges": [[e.source_id, e.target_id] for e in ps.dag.edges],
                "segments": [[self.config.domain_id, todo]], "stages": stages, "t_done": dict(done), "after": None}

        async def send(sid: str) -> None:
            t_in = {p: done[p] for p in ps.dag.predecessors(sid) if p in done}
            r = await self._http_client.post(f"{stages[sid]['url'].rstrip('/')}/execute", timeout=30.0,
                                             json={**stage_assignment(plan, sid, t_in), "t_send": time.time()})
            r.raise_for_status()

        try:
            await asyncio.gather(*(send(s) for s in roots))
        except httpx.HTTPError as exc:
            logger.warning("route plan of %s not delivered: %s", ps.pipeline_id, exc)
            async with self._workers_lock:
                for sid in todo:
                    self._update_worker_load(stages[sid]["node"], -ps.dag.get_stage(sid).computational_demand)
            async with self._pipelines_lock:
                ps.failed, ps.error = True, f"hand-off failed: {exc}"
                self._drop_pipeline(ps.pipeline_id)
            await self._metrics.complete_pipeline(ps.pipeline_id, success=False, error=ps.error)

    # ------------------------------------------------------------------
    # FastAPI application
    # ------------------------------------------------------------------

    def build_app(self) -> FastAPI:
        """Build and return the FastAPI application.

        Registers startup/shutdown lifecycle hooks that start and stop the
        ``SummaryPropagator`` background task.

        Returns:
            A fully configured FastAPI application.
        """
        app = FastAPI(
            title=f"NeuralBroker [{self.config.broker_id}]",
            description=(
                "Neural Pub/Sub broker: pipeline placement, worker dispatch, "
                "and federation layer."
            ),
            version="0.1.0",
        )
        from src.measurement.traffic import Inbound
        app.add_middleware(Inbound, get_log=lambda: self._traffic_log, sender_of=self._traffic_sender,
                           receiver=self._centre)

        # ------------------------------------------------------------------
        # Lifecycle hooks
        # ------------------------------------------------------------------

        @app.on_event("startup")
        async def _startup() -> None:
            if self.config.placement_mode in b1_v2.MODES and self.central is None:
                self.central = b1_v2.placer_from_env(self.config.placement_mode)
            if self.central is not None:   # every epoch's snapshot (F-1), logged when EPOCH_LOG_DIR is set
                self._central_tick = asyncio.create_task(self._central_tick_loop())
            # Connection pool sized for large worker pools (e.g., 48 workers
            # in oracle mode).  Default limits (20 keepalive) cause connection
            # pool exhaustion when concurrent stage dispatches and health
            # checks compete for connections.
            self._http_client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=1000,
                    max_keepalive_connections=500,
                ),
            )
            if self.central is not None:
                self._watch_traffic()
            if self.config.transport == "kafka" and self.config.kafka_bootstrap:
                import json as _json
                from aiokafka import AIOKafkaProducer
                self._producer = AIOKafkaProducer(
                    bootstrap_servers=self.config.kafka_bootstrap,
                    value_serializer=lambda v: _json.dumps(v).encode("utf-8"),
                )
                await self._producer.start()
                logger.info("Kafka producer started (bootstrap=%s).", self.config.kafka_bootstrap)
            await self._propagator.start()
            self._health_check_task = asyncio.create_task(
                self._health_check_loop()
            )
            logger.info(
                "NeuralBroker '%s' (domain=%s, transport=%s) started on %s:%d.",
                self.config.broker_id,
                self.config.domain_id,
                self.config.transport,
                self.config.host,
                self.config.port,
            )

        @app.on_event("shutdown")
        async def _shutdown() -> None:
            if self._central_tick is not None:
                self._central_tick.cancel()
                self._central_tick = None
            if self.central_log is not None:
                self.central_log.flush()   # the open epoch's lines
            if self._traffic is not None:
                self._traffic.close()
            if self._health_check_task is not None:
                self._health_check_task.cancel()
                try:
                    await self._health_check_task
                except asyncio.CancelledError:
                    pass
                self._health_check_task = None
            await self._propagator.stop()
            if self._producer is not None:
                await self._producer.stop()
                self._producer = None
            if self._http_client is not None:
                await self._http_client.aclose()
                self._http_client = None
            logger.info("NeuralBroker '%s' shut down.", self.config.broker_id)

        # ------------------------------------------------------------------
        # POST /publish
        # ------------------------------------------------------------------

        @app.post("/v2/submit")
        async def submit_v2(body: dict) -> dict:
            """The v2 edge generators' ingress on a centralised arm (gate V-9)."""
            if self.central is None:
                raise HTTPException(status_code=409, detail="/v2/submit needs a centralised arm (b1_v2, rr_global)")
            return await self.submit_v2(body)

        @app.post("/publish", response_model=PublishResponse)
        async def publish(req: PublishRequest) -> PublishResponse:
            """Receive a pipeline request, compute placement, and dispatch.

            Steps:
                1. Build a PipelineDAG from the requested template.
                2. Compute placement via find_placement() (Eq. 10).
                3. Record a 'created' timestamp.
                4. Dispatch source stages to their assigned workers.

            Returns a pipeline_id, the computed placement, and status
            "dispatched" on success, or raises HTTP 422/503 on error.
            """
            # Step 1: Build DAG
            try:
                dag = _build_dag(req.pipeline_type, req.config)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            if self.config.placement_mode in b1_v2.MODES:
                return await self._publish_central(req, dag)

            # Resolve __local__ sovereignty domain to this broker's domain_id
            for stage in dag.stages.values():
                if stage.data_sovereignty_domain == "__local__":
                    stage.data_sovereignty_domain = self.config.domain_id

            # Step 2: Compute placement (local first, then federation)
            #
            # Snapshot-and-release: hold _workers_lock only long enough to
            # capture the topology, governance, and workers state. Release
            # the lock before computing placement, which may take O(|V|*|N|^2)
            # for the DP solver.  This eliminates lock contention at high
            # arrival rates where concurrent publishes would otherwise
            # serialize on the lock.
            placement = None
            local_error = None

            async with self._workers_lock:
                topo_snapshot = self._topology
                gov_snapshot = self._governance
                workers_snapshot = dict(self._workers)
                has_nodes = bool(topo_snapshot.nodes)

            # Sharded-oracle: coordinator must pull peer state BEFORE
            # placement so the global solver sees the merged shard
            # topology. State-owners skip this (they don't decide).
            if (
                self.config.placement_mode == "sharded_oracle"
                and is_coordinator_role()
            ):
                await self._fetch_sharded_oracle_peer_topologies()

            if has_nodes:
                try:
                    placement = self._dispatch_placement_on(
                        dag, topo_snapshot, gov_snapshot, workers_snapshot,
                    )
                except RuntimeError as exc:
                    local_error = str(exc)
            else:
                local_error = "No workers registered; cannot compute placement."

            # Note: load reservation is done per-stage at dispatch time
            # (in _dispatch_stage), not per-pipeline at placement time.
            # Reserving all stages upfront exhausts capacity after ~25
            # concurrent pipelines (48 capacity / 1.9 demand per pipeline).
            # Per-stage reservation only blocks capacity for stages
            # actually being executed, allowing higher concurrency.

            # Step 2b: If local placement failed, try federation forwarding
            # Only forward if this is not already a forwarded request (prevent loops)
            is_forwarded = req.config.get("__forwarded_from") is not None
            if placement is None and self._propagator.peers and not is_forwarded:
                forwarded = await self._try_federation_forward(req)
                if forwarded is not None:
                    return forwarded

                # All peers failed or had no capacity
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"Local placement failed ({local_error}); "
                        f"federation forwarding also failed."
                    ),
                )

            if placement is None:
                raise HTTPException(status_code=503, detail=local_error)

            pipeline_id = str(uuid.uuid4())

            pipeline_state = PipelineState(
                pipeline_id=pipeline_id,
                pipeline_type=req.pipeline_type,
                dag=dag,
                placement=placement,
            )

            async with self._pipelines_lock:
                self._active_pipelines[pipeline_id] = pipeline_state

            # Step 3: Record creation timestamp
            await self._metrics.record(
                TimestampRecord(
                    pipeline_id=pipeline_id,
                    stage_id="__pipeline__",
                    event="created",
                    timestamp=time.time(),
                    node_id=self.config.broker_id,
                    metadata={"pipeline_type": req.pipeline_type},
                )
            )

            # Step 3b: Record placement completion timestamp
            await self._metrics.record(
                TimestampRecord(
                    pipeline_id=pipeline_id,
                    stage_id="__pipeline__",
                    event="placement_complete",
                    timestamp=time.time(),
                    node_id=self.config.broker_id,
                    metadata={"pipeline_type": req.pipeline_type},
                )
            )

            # Step 4a: Post-placement governance feasibility check
            # Use the same topology/governance snapshots from Step 2
            # (consistent with the state used for placement).
            from src.broker.placement import check_feasibility

            # Sharded-oracle coordinator: the placement may target peer
            # nodes not in the local ``topo_snapshot``. Rebuild a merged
            # topology from the cached peer snapshots so the post-hoc
            # feasibility check covers the global node set. Governance
            # was already enforced by ``decide_globally`` over the
            # merged-governance policy; the re-check here is paranoia
            # and may safely be skipped if peer state was unavailable.
            feasibility_topology = topo_snapshot
            if (
                self.config.placement_mode == "sharded_oracle"
                and is_coordinator_role()
                and self._sharded_peer_topologies
            ):
                from src.broker.sharded_oracle_broker import (
                    merge_topologies,
                )
                feasibility_topology = merge_topologies(
                    [topo_snapshot, *self._sharded_peer_topologies],
                    self._cross_latencies(),
                )

            is_feasible, violations = check_feasibility(
                placement, dag, feasibility_topology, gov_snapshot
            )
            if not is_feasible:
                for v in violations:
                    self._metrics.record_governance_violation(
                        pipeline_id, "__placement__", v
                    )
                logger.warning(
                    "Pipeline '%s' has %d governance violation(s): %s",
                    pipeline_id,
                    len(violations),
                    violations,
                )

            # Step 4b: Log routing accuracy (deterministic routing = F1 1.0)
            self._metrics.record_routing_accuracy(pipeline_id, 1.0)

            # Step 5: Dispatch source stages (no predecessors)
            await _dispatch_ready_stages_for(pipeline_state)

            logger.info(
                "Pipeline '%s' (type=%s) dispatched with placement %s.",
                pipeline_id,
                req.pipeline_type,
                placement,
            )
            return PublishResponse(
                pipeline_id=pipeline_id,
                placement=placement,
                status="dispatched",
            )

        # Helper: thin wrapper so inner coroutines can call this
        async def _dispatch_ready_stages_for(ps: PipelineState) -> None:
            await self._dispatch_ready_stages(ps)

        # ------------------------------------------------------------------
        # POST /register
        # ------------------------------------------------------------------

        @app.get("/workers")
        async def workers() -> dict:
            """Return registered workers with URLs (for kafka-consumer sidecar)."""
            async with self._workers_lock:
                return {
                    nid: {"url": w.url, "domain_id": w.domain_id, "slice_id": w.slice_id}
                    for nid, w in self._workers.items()
                }

        @app.post("/register", response_model=RegisterResponse)
        async def register(req: RegisterRequest, request: Request) -> RegisterResponse:
            """Register a worker with this broker.

            Stores the worker in the registry and rebuilds the NetworkTopology.
            If the worker's ``url`` field is empty, the broker constructs a
            fallback URL from the request's client host and a default port
            (8081).
            """
            worker_url = req.url
            if not worker_url:
                client_host = (
                    request.client.host if request.client else "127.0.0.1"
                )
                worker_url = f"http://{client_host}:8081"

            async with self._workers_lock:
                if req.node_id in self._workers:
                    logger.debug("Re-registering existing worker '%s'.", req.node_id)
                self._workers[req.node_id] = WorkerInfo(
                    node_id=req.node_id,
                    domain_id=req.domain_id,
                    slice_id=req.slice_id,
                    capacity=req.capacity,
                    current_load=0.0,
                    url=worker_url,
                    bid_cost_ms=req.bid_cost_ms,
                    processing_speed=req.processing_speed,
                )
                self._rebuild_topology()

            logger.info(
                "Worker '%s' registered (domain=%s, slice=%s, capacity=%.2f, url=%s).",
                req.node_id,
                req.domain_id,
                req.slice_id,
                req.capacity,
                worker_url,
            )
            return RegisterResponse(status="registered", node_id=req.node_id)

        # ------------------------------------------------------------------
        # DELETE /register/{node_id}
        # ------------------------------------------------------------------

        @app.delete("/register/{node_id}")
        async def deregister(node_id: str) -> dict:
            """Deregister a worker and rebuild the topology.

            Pipelines that had stages assigned to the removed node are marked
            as failed so that the caller can detect and react to the loss.
            """
            async with self._workers_lock:
                if node_id not in self._workers:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Worker '{node_id}' not registered.",
                    )
                del self._workers[node_id]
                self._rebuild_topology()

            # Mark affected active pipelines as failed
            async with self._pipelines_lock:
                for ps in self._active_pipelines.values():
                    if node_id in ps.placement.values() and not ps.failed:
                        ps.failed = True
                        ps.error = (
                            f"Worker '{node_id}' deregistered while pipeline "
                            f"'{ps.pipeline_id}' was in flight."
                        )
                        logger.warning(
                            "Pipeline '%s' failed: worker '%s' deregistered.",
                            ps.pipeline_id,
                            node_id,
                        )

            logger.info("Worker '%s' deregistered.", node_id)
            return {"status": "deregistered", "node_id": node_id}

        # ------------------------------------------------------------------
        # POST /result
        # ------------------------------------------------------------------

        @app.post("/result")
        async def result(req: StageResultRequest) -> dict:
            """Handle a stage completion report from a worker.

            Records timing information in the MetricsCollector, updates
            worker load, and dispatches the next ready stages. If all stages
            have completed the pipeline is finalised.

            Returns a brief acknowledgement dict.
            """
            # Record the moment the broker receives the stage result
            t_received = time.time()
            await self._metrics.record(
                TimestampRecord(
                    pipeline_id=req.pipeline_id,
                    stage_id=req.stage_id,
                    event="stage_result_received",
                    timestamp=time.time(),
                    node_id=req.node_id,
                    metadata={"pipeline_type": "__pending__"},
                )
            )

            async with self._pipelines_lock:
                ps = self._active_pipelines.get(req.pipeline_id)
                if ps is None:
                    logger.warning(
                        "Received result for unknown pipeline '%s'.", req.pipeline_id
                    )
                    return {"status": "unknown_pipeline", "pipeline_id": req.pipeline_id}

                # a failed stage leaves O_v with its pipeline's release; a skipped one (direct) left it at its revoke
                if self.central is not None and req.node_id in self._workers:  # a report: its VM is alive
                    self.central.seen(f"vm{self._workers[req.node_id].domain_id[1:]}", t_received)
                if self.central is not None and not req.skipped:
                    if req.success:
                        self.central.done(req.pipeline_id, req.stage_id)
                    self._central_log.done_at(req.pipeline_id, req.stage_id, t_received)
                    # direct data plane: the stage's ready and dispatch times are the workers', from the report
                    times = {} if not (req.direct or req.route_plan) else {"t_ready": req.t_ready, "t_send": req.t_send,
                                                                       "t_dispatch": req.t_send}
                    self._central_log.stage_result(req.pipeline_id, req.stage_id, {
                        "backend": req.compute_backend, "model_sha256": req.model_sha256,
                        "ms": req.processing_time_ms, "server_ms": req.server_ms, "success": req.success,
                        "server_t0": req.server_t0, "server_t1": req.server_t1, **times})
                if req.success:
                    ps.completed_stages.add(req.stage_id)
                else:
                    ps.failed = True
                    ps.error = req.error or f"Stage '{req.stage_id}' failed."
                    logger.error(
                        "Stage '%s' of pipeline '%s' failed: %s",
                        req.stage_id,
                        req.pipeline_id,
                        req.error,
                    )
                if req.next_hop_error:  # direct: the output never reached a successor; the pipeline is released
                    ps.failed, ps.error = True, req.next_hop_error

            # Record stage timing
            await self._metrics.record(
                TimestampRecord(
                    pipeline_id=req.pipeline_id,
                    stage_id=req.stage_id,
                    event="stage_start",
                    timestamp=req.start_time,
                    node_id=req.node_id,
                    metadata={"pipeline_type": ps.pipeline_type},
                )
            )
            await self._metrics.record(
                TimestampRecord(
                    pipeline_id=req.pipeline_id,
                    stage_id=req.stage_id,
                    event="stage_end",
                    timestamp=req.end_time,
                    node_id=req.node_id,
                    metadata={"pipeline_type": ps.pipeline_type},
                )
            )

            # Release worker load
            async with self._workers_lock:
                stage = ps.dag.get_stage(req.stage_id)
                self._update_worker_load(req.node_id, -stage.computational_demand)

            # Check pipeline completion or advance
            if ps.failed:
                if self._direct:  # planned stages that will not report now (their reports are ignored) hold no load
                    async with self._workers_lock:
                        for sid in ps.dispatched_stages - ps.completed_stages - {req.stage_id}:
                            self._update_worker_load(ps.placement[sid], -ps.dag.get_stage(sid).computational_demand)
                await self._metrics.complete_pipeline(
                    req.pipeline_id, success=False, error=ps.error
                )
                async with self._pipelines_lock:
                    self._drop_pipeline(req.pipeline_id)
                return {"status": "pipeline_failed", "pipeline_id": req.pipeline_id}

            if ps.completed_stages == ps.all_stages:
                # All stages done: record delivery and finalise
                await self._metrics.record(
                    TimestampRecord(
                        pipeline_id=req.pipeline_id,
                        stage_id=req.stage_id,
                        event="delivered",
                        timestamp=time.time(),
                        node_id=req.node_id,
                        metadata={"pipeline_type": ps.pipeline_type},
                    )
                )
                await self._metrics.complete_pipeline(req.pipeline_id, success=True)
                async with self._pipelines_lock:
                    self._drop_pipeline(req.pipeline_id, success=True)
                logger.info(
                    "Pipeline '%s' completed successfully.", req.pipeline_id
                )
                return {"status": "pipeline_complete", "pipeline_id": req.pipeline_id}

            # Advance: dispatch newly ready stages
            await _dispatch_ready_stages_for(ps)
            return {
                "status": "stage_recorded",
                "pipeline_id": req.pipeline_id,
                "stage_id": req.stage_id,
            }

        # ------------------------------------------------------------------
        # GET /metrics
        # ------------------------------------------------------------------

        @app.get("/metrics")
        async def metrics() -> dict:
            """Return current aggregate metrics as a JSON dict.

            Includes pipeline counts, latency percentiles, throughput, and
            federation bandwidth as collected by the MetricsCollector and
            FederationMonitor.
            """
            agg: AggregateMetrics = await self._metrics.compute_aggregate()
            fed_bytes = self._federation_monitor.total_bytes()
            return {
                "total_pipelines": agg.total_pipelines,
                "completed": agg.completed,
                "failed": agg.failed,
                "throughput_per_sec": agg.throughput_per_sec,
                "latency_mean_ms": agg.latency_mean_ms,
                "latency_p50_ms": agg.latency_p50_ms,
                "latency_p95_ms": agg.latency_p95_ms,
                "latency_p99_ms": agg.latency_p99_ms,
                "per_stage_latency_mean": agg.per_stage_latency_mean,
                "federation_bandwidth_bytes": fed_bytes,
                "adaptation_events": agg.adaptation_events,
                "adaptation_time_mean_ms": agg.adaptation_time_mean_ms,
                "domain_crossings_mean": agg.domain_crossings_mean,
            }

        # ------------------------------------------------------------------
        # POST /metrics/export  (write CSV to disk)
        # ------------------------------------------------------------------

        @app.post("/metrics/export")
        async def metrics_export(request: Request) -> dict:
            """Export per-pipeline metrics to a CSV file.

            Body: {"path": "/path/to/output.csv"}
            If no path is provided, writes to results/local/metrics.csv.
            """
            body = await request.json()
            path = body.get("path", "results/local/metrics.csv")
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            await self._metrics.export_csv(path)
            if self.config.placement_mode == "sl":
                _label_outside_region(path)
            logger.info("Metrics exported to %s", path)
            return {"status": "exported", "path": path}

        # ------------------------------------------------------------------
        # POST /federation/summary  (receive from peer)
        # ------------------------------------------------------------------

        @app.post("/federation/summary")
        async def federation_summary_receive(request: Request) -> dict:
            """Accept a msgpack-encoded SubscriptionSummary from a peer broker.

            The ``SummaryPropagator`` in each peer pushes its local summary
            here (Content-Type: application/x-msgpack). The summary is stored
            in the peer cache and forwarded to the local propagator so it is
            available for federated routing.

            Returns a brief acknowledgement dict.
            """
            body = await request.body()
            if not body:
                raise HTTPException(status_code=400, detail="Empty body.")
            try:
                summary = deserialize(body)
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to deserialise summary: {exc}",
                ) from exc

            await self._propagator.receive_summary(summary)

            # Update local peer cache (list per domain for multi-summary support)
            domain = summary.domain_id
            self._peer_summaries.setdefault(domain, [])
            # Replace existing summary from the same domain
            self._peer_summaries[domain] = [summary]

            # Track federation bandwidth
            self._federation_monitor.record_summary_received(
                size_bytes=len(body),
                from_domain=summary.domain_id,
                to_domain=self.config.domain_id,
            )

            logger.debug(
                "Received federation summary from domain '%s' (%d bytes, %d clusters).",
                summary.domain_id,
                len(body),
                len(summary.clusters),
            )
            return {
                "status": "received",
                "from_domain": summary.domain_id,
                "clusters": len(summary.clusters),
            }

        # ------------------------------------------------------------------
        # POST /federation/price-signal  (receive peer clearing prices)
        # ------------------------------------------------------------------

        @app.post("/federation/price-signal")
        async def federation_price_receive(request: Request):
            """Receive a peer broker's clearing prices for cross-domain routing.

            Payload: JSON ``{"domain_id": str, "prices": {stage_type: float}}``.
            """
            body = await request.json()
            domain_id = body.get("domain_id")
            prices = body.get("prices", {})
            if not domain_id or not isinstance(prices, dict):
                raise HTTPException(status_code=400, detail="Invalid price signal.")
            self._peer_prices[domain_id] = prices
            logger.debug(
                "Received price signal from domain %s: %d stage types.",
                domain_id, len(prices),
            )
            return {"status": "received", "domain_id": domain_id}

        # ------------------------------------------------------------------
        # GET /federation/summary  (serve to peers)
        # ------------------------------------------------------------------

        @app.get("/federation/summary")
        async def federation_summary_serve() -> Response:
            """Return this broker's local SubscriptionSummary as msgpack bytes.

            Peers may poll this endpoint to pull summaries rather than
            waiting for push propagation. Returns the most recently cached
            local summary set by ``SummaryPropagator.update_local_summary``.

            Returns HTTP 204 if no local summary has been computed yet.
            """
            local = self._propagator.local_summary
            if local is None:
                return Response(status_code=204)

            data = serialize(local)
            self._federation_monitor.record_summary_sent(
                size_bytes=len(data),
                from_domain=self.config.domain_id,
                to_domain="__pull__",
            )
            return Response(
                content=data,
                media_type="application/x-msgpack",
            )

        # ------------------------------------------------------------------
        # GET /sharded-oracle/state
        # ------------------------------------------------------------------

        @app.get("/sharded-oracle/state")
        async def sharded_oracle_state() -> dict:
            """Publish a snapshot of this broker's local shard state.

            Used by the sharded-oracle coordinator to pull peer state
            owners' worker registries. Always-on (does not check
            placement_mode) so the endpoint is harmless when not in
            sharded_oracle mode and the test surface is uniform.
            """
            async with self._workers_lock:
                local_topology = self._build_local_topology()
                worker_urls = {
                    nid: w.url for nid, w in self._workers.items()
                }
            return topology_to_snapshot(local_topology, worker_urls)

        # ------------------------------------------------------------------
        # GET /health
        # ------------------------------------------------------------------

        @app.get("/health", response_model=HealthResponse)
        async def health() -> HealthResponse:
            """Return a compact health summary for monitoring / liveness probes."""
            async with self._workers_lock:
                n_workers = len(self._workers)
            async with self._pipelines_lock:
                n_active = len(self._active_pipelines)
            return HealthResponse(
                broker_id=self.config.broker_id,
                domain_id=self.config.domain_id,
                workers=n_workers,
                active_pipelines=n_active,
                status="ok",
            )

        return app


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _label_outside_region(path: str) -> None:
    """SL's CSV rows say ``outside_proved_region`` (15 section 3.3: labelled in run ids and CSVs)."""
    with open(path, newline="", encoding="utf-8") as f:
        header, *rows = list(csv.reader(f))
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header + ["outside_proved_region"], *(r + ["True"] for r in rows)])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neural Pub/Sub broker node.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--domain",
        required=True,
        dest="domain_id",
        help="Domain ID for this broker.",
    )
    parser.add_argument(
        "--config",
        required=False,
        default=None,
        help="Path to a YAML config file. CLI flags override file values.",
    )
    parser.add_argument(
        "--broker-id",
        dest="broker_id",
        default=None,
        help="Unique broker identifier. Defaults to 'broker-<domain>-0'.",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind host for the HTTP server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Listen port for the HTTP server.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Latency weight for placement cost (Eq. 10).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Load-balance weight for placement cost (Eq. 10).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Domain-crossing weight for placement cost (Eq. 10).",
    )
    parser.add_argument(
        "--peers",
        nargs="*",
        default=[],
        metavar="URL",
        help="Base URLs of federation peer brokers.",
    )
    parser.add_argument(
        "--summary-interval",
        type=float,
        default=float(os.environ.get("FEDERATION_INTERVAL_S", "10.0")),
        dest="summary_interval_s",
        help="Summary propagation interval in seconds (delta_prop).",
    )
    parser.add_argument(
        "--governance-enabled",
        action="store_true",
        default=os.environ.get("GOVERNANCE_ENABLED", "").lower() == "true",
        help="Enable governance constraints on placement.",
    )
    parser.add_argument(
        "--transport",
        default=os.environ.get("TRANSPORT", "http"),
        choices=["http", "kafka"],
        help="Dispatch transport: 'http' (direct) or 'kafka'.",
    )
    parser.add_argument(
        "--kafka-bootstrap",
        default=os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"),
        help="Kafka bootstrap servers (only used with --transport kafka).",
    )
    parser.add_argument(
        "--placement-mode",
        default=os.environ.get("PLACEMENT_MODE", "neural"),
        choices=[
            "neural", "market", "locality", "latency", "spillover",
            "sharded_oracle", "capacity_aware", *b1_v2.MODES,
        ],
        help="Placement strategy: neural (S3), market (price-based), "
        "locality (local-only), latency (greedy), spillover (local+overflow), "
        "sharded_oracle (4-broker centralised, designated coordinator), "
        "capacity_aware (the neural objective over EFFECTIVE capacity, "
        "capacity/m, rather than nominal capacity).",
    )
    parser.add_argument(
        "--wan-cost",
        type=float,
        default=float(os.environ.get("WAN_COST_MS", "0.0")),
        dest="wan_cost_ms",
        help="WAN cost in ms for market-mode cross-domain pricing (default 0.0).",
    )
    parser.add_argument(
        "--market-load-aware",
        action="store_true",
        dest="market_load_aware",
        default=os.environ.get("MARKET_LOAD_AWARE", "false").lower() == "true",
        help="Enable load-aware worker selection in market mode (ablation only).",
    )
    parser.add_argument(
        "--dynamic-bidding",
        action="store_true",
        dest="dynamic_bidding",
        default=os.environ.get("DYNAMIC_BIDDING", "false").lower() == "true",
        help="Enable M/M/1 congestion pricing in market mode (ablation only).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


def _make_config_from_args(args: argparse.Namespace) -> BrokerConfig:
    """Merge YAML file (if provided) with CLI arguments.

    CLI flags take precedence over file values. Fields not specified in
    either source fall back to BrokerConfig defaults.
    """
    if args.config:
        cfg = load_config(args.config)
    else:
        broker_id = args.broker_id or f"broker-{args.domain_id}-0"
        cfg = BrokerConfig(domain_id=args.domain_id, broker_id=broker_id)

    # CLI overrides
    cfg.domain_id = args.domain_id
    if args.broker_id:
        cfg.broker_id = args.broker_id
    cfg.host = args.host
    cfg.port = args.port
    cfg.alpha = args.alpha
    cfg.beta = args.beta
    cfg.gamma = args.gamma
    if args.peers:
        cfg.peer_urls = args.peers
    cfg.summary_interval_s = args.summary_interval_s
    cfg.governance_enabled = args.governance_enabled
    cfg.placement_mode = args.placement_mode
    cfg.wan_cost_ms = args.wan_cost_ms
    cfg.market_load_aware = args.market_load_aware
    cfg.dynamic_bidding = args.dynamic_bidding
    cfg.transport = args.transport
    cfg.kafka_bootstrap = args.kafka_bootstrap if args.transport == "kafka" else None

    return cfg


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = _make_config_from_args(args)
    broker = NeuralBroker(config)
    app = broker.build_app()

    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level=args.log_level.lower(),
        timeout_keep_alive=SERVER_KEEP_ALIVE_S,
    )
