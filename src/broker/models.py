"""Shared Pydantic models and dataclasses for all broker implementations.

Defines the HTTP API contract (request/response models) and internal state
dataclasses used by NeuralBroker, StaticBroker, and KafkaBroker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel

from src.pipeline.dag import PipelineDAG


# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------


class PublishRequest(BaseModel):
    """Body for POST /publish."""

    pipeline_type: str
    config: dict = {}


class PublishResponse(BaseModel):
    """Response for POST /publish."""

    pipeline_id: str
    placement: dict[str, str]
    status: str


class RegisterRequest(BaseModel):
    """Body for POST /register (sent by workers)."""

    node_id: str
    domain_id: str
    slice_id: str
    capacity: float
    url: str = ""  # Optional; workers may omit if they call from their own URL
    bid_cost_ms: float = 0.0  # Market-mode: advertised processing cost per stage (ms)
    # Processing-TIME multiplier (m=2.0 -> stages take twice as long). Optional
    # and inert at its default: only the capacity-aware placement mode reads
    # it, and a fleet that omits it reproduces the nominal-capacity topology
    # exactly. The broker otherwise never learns m -- the market's bid folds it
    # together with a per-domain base and cannot be inverted.
    processing_speed: float = 1.0


class RegisterResponse(BaseModel):
    status: str
    node_id: str


class StageResultRequest(BaseModel):
    """Body for POST /result (sent by workers after stage completion)."""

    pipeline_id: str
    stage_id: str
    node_id: str
    start_time: float
    end_time: float
    processing_time_ms: float
    output_data: str = ""
    success: bool = True
    error: Optional[str] = None
    # Which backend actually served the stage ("sleep" | "endpoint"). Defaults
    # to sleep so a fleet of pre-fork workers still parses. The rung-3
    # admissibility gate reads this from the exported CSV.
    compute_backend: str = "sleep"
    # sha256 of the model that served an endpoint stage ("" otherwise); the
    # V-7 gate checks it against deploy/models.yaml from the exported CSV.
    model_sha256: str = ""
    # the inference server's own service time of an endpoint stage (v2 stage CSV: service vs queue)
    server_ms: Optional[float] = None
    # its busy interval on the server's wall clock (G-e)
    server_t0: Optional[float] = None
    server_t1: Optional[float] = None
    # v2 direct data plane (12-PLAN section 13 package 1): the route plan the stage ran under, its ready and dispatch
    # times as the workers saw them, a revocation's pass-through, and a successor the worker could not reach
    route_plan: Optional[dict] = None
    t_ready: Optional[float] = None
    t_send: Optional[float] = None
    skipped: bool = False
    next_hop_error: Optional[str] = None
    # a direct-plane report; its route plan travels only when the receiving broker asks for it (``need_plan``)
    direct: bool = False


class HealthResponse(BaseModel):
    broker_id: str
    domain_id: str
    workers: int
    active_pipelines: int
    status: str


# ---------------------------------------------------------------------------
# Internal state dataclasses
# ---------------------------------------------------------------------------


@dataclass
class WorkerInfo:
    """Registration record for a connected worker node.

    Attributes:
        node_id: Unique identifier (matches ExecutionUnit.node_id).
        domain_id: Data-sovereignty domain this worker belongs to.
        slice_id: Network slice this worker is part of.
        capacity: Maximum processing capacity (normalised, Eq. 1).
        current_load: Current consumed capacity on this worker.
        url: HTTP base URL for dispatching stage assignments to this worker.
    """

    node_id: str
    domain_id: str
    slice_id: str
    capacity: float
    url: str
    current_load: float = 0.0
    bid_cost_ms: float = 0.0  # Market-mode: advertised processing cost per stage (ms)
    # See RegisterRequest.processing_speed. Default 1.0 keeps every existing
    # placement mode's view of the fleet unchanged.
    processing_speed: float = 1.0


@dataclass
class PipelineState:
    """Tracks an in-flight pipeline execution.

    Attributes:
        pipeline_id: Unique identifier for this pipeline instance.
        pipeline_type: Template name (e.g. "cqi_prediction").
        dag: The pipeline DAG for this instance.
        placement: Mapping from stage_id to the node_id it is assigned to.
        completed_stages: Set of stage_ids that have reported completion.
        failed: True if any stage has failed and the pipeline is aborted.
        error: Human-readable failure description if failed is True.
        all_stages: Cached set of all stage_ids (populated in __post_init__).
    """

    pipeline_id: str
    pipeline_type: str
    dag: PipelineDAG
    placement: dict[str, str]
    completed_stages: set[str] = field(default_factory=set)
    dispatched_stages: set[str] = field(default_factory=set)
    failed: bool = False
    origin: str = ""  # ingress edge of a centralised arm's request (B1-v2, rr-global)
    error: Optional[str] = None
    all_stages: set[str] = field(default_factory=set, init=False, repr=False)
    # Funnel resilience fields (Section 4.4.3)
    partial: bool = False
    skipped_stages: set[str] = field(default_factory=set)
    funnel_wait_start: Optional[float] = None

    def __post_init__(self) -> None:
        self.all_stages = set(self.dag.stages.keys())
