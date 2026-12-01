"""Worker process that executes pipeline stages assigned by the broker.

Each worker represents an ExecutionUnit from placement.py. It registers
with a broker, receives stage execution requests, simulates compute
(configurable processing time), and reports results back.

Usage:
    python -m src.worker --node-id d1-nearrt-1 --slice nearrt --domain d1 \
        --broker-url http://broker-d1:8080 --capacity 1.0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.broker.route_dispatch import stage_assignment
from src.inference.server import ModelsConfig, load_models_yaml
from src.worker import backends
from src.worker.capacity import ServiceEwma
from src.market.defaults import SERVER_KEEP_ALIVE_S

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tiered worker capabilities
# ---------------------------------------------------------------------------


class Tier:
    """Capability tier constants."""

    PRIMARY = "primary"
    SECONDARY = "secondary"
    IMPOSSIBLE = "impossible"

    _VALID = {PRIMARY, SECONDARY, IMPOSSIBLE}

    @classmethod
    def validate(cls, tier: str) -> str:
        if tier not in cls._VALID:
            raise ValueError(
                f"Invalid tier '{tier}'. Must be one of: {cls._VALID}"
            )
        return tier


@dataclass
class Capability:
    """A worker's capability for one stage type.

    Attributes:
        tier: PRIMARY (fast), SECONDARY (slow), or IMPOSSIBLE (rejected).
        compute_ms: Processing time in milliseconds. None for IMPOSSIBLE.
    """

    tier: str
    compute_ms: Optional[float] = None

    @staticmethod
    def resolve_compute_ms(
        capabilities: dict[str, "Capability"], stage_type: str
    ) -> Optional[float]:
        """Return compute time for a stage type, or None for legacy fallback.

        Returns None if:
        - capabilities is empty (no tiered config → use legacy processing_speed)
        - stage_type not in capabilities (unknown → legacy fallback)
        - tier is IMPOSSIBLE (worker should reject this stage)
        """
        if not capabilities:
            return None
        cap = capabilities.get(stage_type)
        if cap is None:
            return None  # Unknown stage → legacy fallback
        if cap.tier == Tier.IMPOSSIBLE:
            return None
        return cap.compute_ms

    @staticmethod
    def can_execute(
        capabilities: dict[str, "Capability"], stage_type: str
    ) -> bool:
        """Return True if the worker can execute this stage type.

        Returns True if:
        - capabilities is empty (no tiered config → accept everything)
        - stage_type not in capabilities (unknown → accept, backward compat)
        - tier is PRIMARY or SECONDARY
        Returns False only if tier is IMPOSSIBLE.
        """
        if not capabilities:
            return True
        cap = capabilities.get(stage_type)
        if cap is None:
            return True  # Unknown stage → accept (backward compat)
        return cap.tier != Tier.IMPOSSIBLE


def parse_capabilities(raw: Optional[str]) -> dict[str, Capability]:
    """Parse WORKER_CAPABILITIES JSON into a dict of Capability objects.

    Args:
        raw: JSON string or None/empty. Format:
            {"stage_type": {"tier": "primary|secondary|impossible", "compute_ms": 50}}

    Returns:
        Dict mapping stage_type to Capability. Empty dict if raw is None/empty.

    Raises:
        ValueError: If a tier value is not recognized.
    """
    if not raw:
        return {}
    import json as _json

    data = _json.loads(raw)
    result = {}
    for stage_type, spec in data.items():
        tier = Tier.validate(spec["tier"])
        compute_ms = spec.get("compute_ms")
        result[stage_type] = Capability(tier=tier, compute_ms=compute_ms)
    return result


# ---------------------------------------------------------------------------
# Configuration and data classes
# ---------------------------------------------------------------------------


#: Selectable worker compute backends. "sleep" is the default and is the
#: behaviour every previously published corpus was collected under; "endpoint"
#: is the rung-3 fork that makes a stage a real model call.
COMPUTE_BACKENDS = frozenset({"sleep", "endpoint"})


@dataclass
class WorkerConfig:
    """Configuration for a worker node.

    Attributes:
        node_id: Unique identifier for this worker (matches ExecutionUnit.node_id).
        domain_id: Data-sovereignty domain this worker belongs to.
        slice_id: Network slice this worker is part of.
        capacity: Maximum processing capacity (normalised, as in Eq. 1).
        broker_url: Base URL of the broker to register with and report to.
        processing_speed: Multiplier applied to a stage's computational_demand
            to derive the simulated sleep time in seconds. A value of 1.0 means
            a stage with demand 0.5 sleeps for 0.5 s; 0.5 means it sleeps 0.25 s.
        port: Port on which the worker's HTTP server listens.
    """

    node_id: str
    domain_id: str
    slice_id: str
    capacity: float
    broker_url: str
    processing_speed: float = 1.0
    port: int = 8081
    bid_cost_ms: float = 0.0  # Market-mode: advertised processing cost per stage (ms)
    callback_url: str = ""  # Explicit callback URL for host networking; empty = auto from port

    # --- compute backend (rung 3) -------------------------------------
    # "sleep"    : simulated service time, demand x processing_speed (DEFAULT,
    #              and the behaviour every published corpus was collected on)
    # "endpoint" : the stage IS a model call; service time is whatever the
    #              inference server takes, and processing_speed stops being the
    #              service-time law. Selected per deployment, never per run.
    compute_backend: str = "sleep"
    inference_endpoint: str = ""
    inference_model: str = ""
    inference_timeout_s: float = 120.0
    # max_tokens = ceil(demand x this). The registration pins the constant;
    # the default is deliberately not a calibrated value.
    inference_tokens_per_demand: float = 256.0
    # "decide": the encoder server's POST /v1/decide, sized by input tokens;
    # "completions": the OpenAI-compatible path, sized by max_tokens.
    inference_api: str = "decide"
    # Stage type -> model and the sha256 pinned per model (deploy/models.yaml);
    # without it every stage uses inference_model and no sha256 is checked.
    inference_models: Optional[ModelsConfig] = None
    # The bench's service curve for this VM (deploy/capacity/<vm>.json): the
    # expected service time of a model stage. Endpoint mode requires it.
    service_curve: Optional[backends.ServiceCurve] = None

    # --- capacity -------------------------------------------------------
    # The VM's inference server owns the P-slot limiter and the per-VM
    # thread-seconds account; the worker forwards model stages uncapped.
    # Light stages (data_collect) sleep demand x light_ms_per_demand.
    light_ms_per_demand: float = 100.0

    def __post_init__(self) -> None:
        if self.compute_backend not in COMPUTE_BACKENDS:
            raise ValueError(
                f"compute_backend must be one of {sorted(COMPUTE_BACKENDS)}, "
                f"got {self.compute_backend!r}. A typo must not silently fall "
                f"back to simulated service time."
            )
        if self.compute_backend == "endpoint" and not self.inference_endpoint:
            raise ValueError(
                "compute_backend='endpoint' requires inference_endpoint; "
                "without it the worker would report instant stages."
            )
        if self.inference_api not in ("decide", "completions"):
            raise ValueError(
                f"inference_api must be 'decide' or 'completions', "
                f"got {self.inference_api!r}")
        if self.compute_backend == "endpoint" and self.service_curve is None:
            raise ValueError(
                "compute_backend='endpoint' requires the bench's service curve "
                "(WORKER_INFERENCE_SERVICE_CURVE); expected service times come "
                "from it and there is no fallback.")


@dataclass
class StageAssignment:
    """A stage execution request sent by the broker to this worker.

    Attributes:
        pipeline_id: Identifier of the pipeline this stage belongs to.
        stage_id: Identifier of the stage to execute.
        stage_type: Semantic type of the stage (e.g. "predict", "aggregate").
        computational_demand: rho_v from the pipeline DAG (Eq. 1). Used to
            derive simulated processing time: sleep = demand * processing_speed.
        input_data: Raw bytes payload from the upstream stage (may be empty).
        metadata: Arbitrary key-value pairs forwarded from the broker.
        result_url: Optional explicit base URL where the stage result must be
            POSTed (overrides the worker's configured broker_url). Used by
            the sharded-oracle coordinator when dispatching stages to peer
            workers: the coordinator includes its own URL so the result is
            delivered back to the placement-owning broker, not to the
            worker's registration broker.
    """

    pipeline_id: str
    stage_id: str
    stage_type: str
    computational_demand: float
    input_data: bytes = field(default_factory=bytes)
    metadata: dict = field(default_factory=dict)
    result_url: str = ""


@dataclass
class StageResult:
    """Result produced after executing a stage assignment.

    Attributes:
        pipeline_id: Pipeline this result belongs to.
        stage_id: Stage that was executed.
        node_id: Worker node that executed the stage.
        start_time: Unix timestamp (seconds) when execution began.
        end_time: Unix timestamp (seconds) when execution completed.
        processing_time_ms: Wall-clock processing duration in milliseconds.
        output_data: Bytes payload to forward to downstream stages (may be empty).
        success: True if the stage completed without error.
        error: Human-readable error message if success is False, else None.
    """

    pipeline_id: str
    stage_id: str
    node_id: str
    start_time: float
    end_time: float
    processing_time_ms: float
    output_data: bytes = field(default_factory=bytes)
    success: bool = True
    error: Optional[str] = None
    # Which backend ACTUALLY served this stage. Set on the path taken, not
    # copied from config: a rung-3 run's admissibility turns on "no stage fell
    # back to sleep", and a silent fallback would otherwise look like a fast
    # tier and read as a placement finding.
    compute_backend: str = "sleep"
    # sha256 of the model that served an endpoint stage, as the server reports
    # it; "" for light, device and sleep stages.
    model_sha256: str = ""
    # the inference server's own service time of an endpoint stage (None otherwise)
    server_ms: Optional[float] = None
    server_t0: Optional[float] = None  # the server's busy interval of an endpoint stage (G-e)
    server_t1: Optional[float] = None


# ---------------------------------------------------------------------------
# Pydantic models for the HTTP API
# ---------------------------------------------------------------------------


class StageAssignmentModel(BaseModel):
    pipeline_id: str
    stage_id: str
    stage_type: str
    computational_demand: float
    input_data: bytes = b""
    metadata: dict = {}
    result_url: str = ""  # Sharded-oracle: dispatcher's URL for result callback
    # v2 direct data plane (12-PLAN section 13 package 1): the committed route plan, the predecessors this message
    # delivers (stage id -> done time) and the sender's send time
    route_plan: Optional[dict] = None
    t_done_in: dict[str, float] = {}
    t_send: Optional[float] = None


class StageResultModel(BaseModel):
    pipeline_id: str
    stage_id: str
    node_id: str
    start_time: float
    end_time: float
    processing_time_ms: float
    output_data: bytes = b""
    success: bool = True
    error: Optional[str] = None
    compute_backend: str = "sleep"
    model_sha256: str = ""


class HealthModel(BaseModel):
    node_id: str
    domain_id: str
    slice_id: str
    capacity: float
    current_load: float
    registered: bool
    service_ewma_s: dict[str, float] = {}


# ---------------------------------------------------------------------------
# Worker class
# ---------------------------------------------------------------------------


class Worker:
    """HTTP worker that registers with a broker and executes pipeline stages.

    Lifecycle:
        1. ``await worker.register()`` — announce this node to the broker.
        2. ``await worker.run()`` — start the FastAPI server (blocks until shutdown).
        3. ``await worker.shutdown()`` — deregister and stop the server.

    The ``run()`` method starts a uvicorn server that exposes:
        * ``POST /execute`` — receive and execute a StageAssignment.
        * ``GET  /health``  — return current load and registration status.
        * ``POST /shutdown`` — trigger graceful shutdown.
    """

    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self._current_load: float = 0.0
        self._load_lock = asyncio.Lock()
        self._registered: bool = False
        self._shutdown_event = asyncio.Event()
        self._http_client: Optional[httpx.AsyncClient] = None
        self._service = ServiceEwma()
        # direct data plane: (pipeline, stage) -> inputs received, skip and start marks
        # entries stay after the stage ran, so a late skip is refused; ponytail: never pruned (a few hundred bytes per
        # stage per run), prune by age if a long run makes it matter
        self._dp: dict[tuple[str, str], dict] = {}
        self._dp_tasks: set = set()
        self._app = self._build_app()

    @property
    def local_url(self) -> str:
        """Return the worker's local URL (localhost + configured port)."""
        return f"http://localhost:{self.config.port}"

    def registration_payload(self) -> dict:
        """Build the registration payload for the broker.

        Includes callback URL and bid_cost_ms for market-mode allocation.
        When ``callback_url`` is set (host networking / multi-VM), it is
        sent explicitly.  When empty (Docker Compose with isolated
        networks), the ``url`` field is omitted so the broker falls back
        to the HTTP request's client IP, which is the container's
        Docker-internal address reachable from other containers.
        """
        payload = {
            "node_id": self.config.node_id,
            "domain_id": self.config.domain_id,
            "slice_id": self.config.slice_id,
            "capacity": self.config.capacity,
            # Scale bid by processing_speed so slow workers advertise higher
            # cost, feeding directly into market clearing prices. A 2x slower
            # worker bids 2x → its domain becomes more expensive → market
            # routes to cheaper (faster) domains.
            "bid_cost_ms": self.config.bid_cost_ms * self.config.processing_speed,
            # Arm B1: report the multiplier itself, not only its effect on the
            # bid. The bid folds m together with a per-domain base and cannot
            # be inverted, so a capacity-aware placement rule cannot recover m
            # from it. Only the capacity_aware mode reads this; every other
            # mode's view of the fleet is unchanged.
            "processing_speed": self.config.processing_speed,
        }
        if self.config.callback_url:
            payload["url"] = self.config.callback_url
        return payload

    # ------------------------------------------------------------------
    # FastAPI application
    # ------------------------------------------------------------------

    def _build_app(self) -> FastAPI:
        app = FastAPI(title=f"Worker {self.config.node_id}")

        @app.post("/execute", response_model=None)
        async def execute(assignment: StageAssignmentModel):
            if assignment.route_plan is not None:  # direct data plane: accepted at once, run when ready
                return self.accept_direct(assignment)
            sa = StageAssignment(
                pipeline_id=assignment.pipeline_id,
                stage_id=assignment.stage_id,
                stage_type=assignment.stage_type,
                computational_demand=assignment.computational_demand,
                input_data=assignment.input_data,
                metadata=assignment.metadata,
                result_url=assignment.result_url,
            )
            result = await self.execute_stage(sa)
            return StageResultModel(
                pipeline_id=result.pipeline_id,
                stage_id=result.stage_id,
                node_id=result.node_id,
                start_time=result.start_time,
                end_time=result.end_time,
                processing_time_ms=result.processing_time_ms,
                output_data=result.output_data,
                success=result.success,
                error=result.error,
            )

        @app.post("/v2/skip")
        async def skip(body: dict) -> dict:
            return {"skipped": self.skip_direct(body["pipeline_id"], body["stage_id"])}

        @app.get("/health", response_model=HealthModel)
        async def health() -> HealthModel:
            return HealthModel(
                node_id=self.config.node_id,
                domain_id=self.config.domain_id,
                slice_id=self.config.slice_id,
                capacity=self.config.capacity,
                current_load=self._current_load,
                registered=self._registered,
                service_ewma_s=self._service.as_dict(),
            )

        @app.post("/shutdown")
        async def shutdown_endpoint() -> dict:
            logger.info("Shutdown requested via HTTP endpoint.")
            self._shutdown_event.set()
            return {"status": "shutting_down", "node_id": self.config.node_id}

        return app

    # ------------------------------------------------------------------
    # Broker communication
    # ------------------------------------------------------------------

    async def register(self) -> None:
        """Register this worker with the broker.

        Sends node_id, domain, slice, and capacity to ``{broker_url}/register``.
        Sets ``self._registered = True`` on success.

        Raises:
            httpx.HTTPStatusError: If the broker returns a non-2xx status.
            httpx.RequestError: If the broker is unreachable.
        """
        payload = self.registration_payload()
        if self._http_client is None:
            raise RuntimeError("Worker not started; call run() first.")
        response = await self._http_client.post(
            f"{self.config.broker_url}/register",
            json=payload,
            timeout=10.0,
        )
        response.raise_for_status()
        self._registered = True
        logger.info(
            "Worker '%s' registered with broker at %s.",
            self.config.node_id,
            self.config.broker_url,
        )

    async def _register_with_retry(
        self, max_attempts: int = 10, delay: float = 2.0,
    ) -> None:
        """Retry registration until success or max_attempts exhausted.

        On each failure, waits *delay* seconds before retrying. If all
        attempts fail, the worker continues running (the broker's health
        check may trigger a later registration).
        """
        for attempt in range(1, max_attempts + 1):
            try:
                await self.register()
                return
            except Exception as exc:  # noqa: BLE001
                if attempt < max_attempts:
                    logger.warning(
                        "Registration attempt %d/%d failed: %s. "
                        "Retrying in %.0fs...",
                        attempt, max_attempts, exc, delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.warning(
                        "Registration failed after %d attempts: %s. "
                        "Worker will run unregistered; broker health "
                        "check may trigger later registration.",
                        max_attempts, exc,
                    )

    async def shutdown(self) -> None:
        """Deregister this worker from the broker and signal the server to stop.

        Sends a DELETE to ``{broker_url}/register/{node_id}``. Errors are
        logged but not re-raised so that shutdown always completes.
        """
        try:
            if self._http_client is not None:
                response = await self._http_client.delete(
                    f"{self.config.broker_url}/register/{self.config.node_id}",
                    timeout=5.0,
                )
                response.raise_for_status()
            logger.info("Worker '%s' deregistered from broker.", self.config.node_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to deregister worker '%s': %s", self.config.node_id, exc
            )
        finally:
            self._registered = False
            self._shutdown_event.set()
            if self._http_client is not None:
                await self._http_client.aclose()
                self._http_client = None

    # ------------------------------------------------------------------
    # Stage execution
    # ------------------------------------------------------------------

    def endpoint_for_this_worker(self) -> str:
        """This worker's inference endpoint (see ``backends.endpoint_for_worker``)."""
        return backends.endpoint_for_worker(self.config)

    async def _infer(self, assignment: StageAssignment) -> backends.BackendResult:
        """Run an endpoint stage as a real model call through the backend seam.

        Under this backend ``processing_speed`` no longer sets the service-time
        law -- the model and the hardware do. The multiplier still scales the
        advertised bid, which keeps the placement signal well defined.
        """
        return await backends.run(assignment, self.config, self._http_client)

    async def _run_endpoint(self, assignment: StageAssignment) -> backends.BackendResult:
        """Forward a model stage to the VM's inference server.

        The server's limiter bounds concurrency and thread-seconds per VM;
        the worker only measures the call. Returns the server's model sha256.
        """
        t0 = time.perf_counter()
        res = await self._infer(assignment)
        self._service.update(assignment.stage_type, time.perf_counter() - t0)
        return res

    async def execute_stage(self, assignment: StageAssignment) -> StageResult:
        """Simulate execution of a pipeline stage.

        The simulated processing time is::

            sleep_seconds = assignment.computational_demand * config.processing_speed

        After sleeping, reports the result back to the broker via
        ``{broker_url}/result``.

        Args:
            assignment: The stage to execute.

        Returns:
            A StageResult with timing metadata. ``success`` is True unless an
            unexpected exception occurs during execution or result reporting.
        """
        result = await self._run_stage(assignment)
        # Sharded-oracle: if the dispatcher specified an explicit
        # result_url (e.g. the coordinator dispatched this stage to us
        # via cross-shard placement), POST the result there instead of
        # to our registration broker.
        await self._report_result(result, result_url=assignment.result_url)
        return result

    async def _run_stage(self, assignment: StageAssignment) -> StageResult:
        """Execute one stage (no report)."""
        sleep_s = assignment.computational_demand * self.config.processing_speed

        # Track load (lock protects against concurrent coroutine interleaving)
        async with self._load_lock:
            self._current_load = min(
                self._current_load + assignment.computational_demand,
                self.config.capacity,
            )

        start_time = time.time()
        error: Optional[str] = None
        success = True
        backend_used = self.config.compute_backend
        model_sha256, server_ms, server_t = "", None, (None, None)

        try:
            if self.config.compute_backend == "endpoint":
                backend_used = backends.backend_for(
                    assignment.stage_type, assignment.metadata.get("tier", ""))
                logger.debug(
                    "Executing stage '%s' (pipeline=%s, demand=%.3f) as %s.",
                    assignment.stage_id,
                    assignment.pipeline_id,
                    assignment.computational_demand,
                    backend_used,
                )
                if backend_used == "endpoint":
                    res = await self._run_endpoint(assignment)
                    model_sha256, server_ms, backend_used = res.model_sha256, res.server_ms, res.backend
                    server_t = (res.server_t0, res.server_t1)
                else:
                    await backends.run(assignment, self.config, self._http_client)
            else:
                backend_used = "sleep"
                logger.debug(
                    "Executing stage '%s' (pipeline=%s, demand=%.3f, sleep=%.3f s).",
                    assignment.stage_id,
                    assignment.pipeline_id,
                    assignment.computational_demand,
                    sleep_s,
                )
                await asyncio.sleep(sleep_s)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            success = False
            logger.error(
                "Stage '%s' execution failed: %s", assignment.stage_id, exc
            )
        finally:
            async with self._load_lock:
                self._current_load = max(
                    self._current_load - assignment.computational_demand, 0.0
                )

        end_time = time.time()
        processing_time_ms = (end_time - start_time) * 1000.0

        result = StageResult(
            pipeline_id=assignment.pipeline_id,
            stage_id=assignment.stage_id,
            node_id=self.config.node_id,
            start_time=start_time,
            end_time=end_time,
            processing_time_ms=processing_time_ms,
            output_data=b"",
            success=success,
            error=error,
            compute_backend=backend_used,
            model_sha256=model_sha256,
            server_ms=server_ms,
            server_t0=server_t[0],
            server_t1=server_t[1],
        )
        return result

    # ------------------------------------------------------------------
    # Direct data plane (12-PLAN section 13 package 1)
    # ------------------------------------------------------------------

    def accept_direct(self, a: StageAssignmentModel) -> dict:
        """One input of a stage arrives with the route plan; the stage runs once every market predecessor's
        output is in (a join waits for all of them)."""
        st = self._dp.setdefault((a.pipeline_id, a.stage_id), {"got": {}, "skipped": False, "started": False})
        if st["started"]:  # a duplicate, or a re-placement already under way
            return {"status": "accepted"}
        st["got"].update(a.t_done_in)
        st["t_send"] = a.t_send  # the input that completes the set is the stage's dispatch (G-e)
        plan = a.route_plan
        preds = {x for x, y in plan["edges"] if y == a.stage_id and x in plan["stages"]}
        if not preds <= st["got"].keys():
            return {"status": "accepted"}
        st["started"] = True
        t = asyncio.get_running_loop().create_task(self._run_direct(a, st))
        self._dp_tasks.add(t)
        t.add_done_callback(self._dp_tasks.discard)
        return {"status": "accepted"}

    def skip_direct(self, pipeline_id: str, stage_id: str) -> bool:
        """A revocation (F-3): skip the stage unless it already started; a skipped stage hands its predecessors'
        output to its successors when they arrive."""
        st = self._dp.setdefault((pipeline_id, stage_id), {"got": {}, "skipped": False, "started": False})
        if st["started"]:
            return False
        st["skipped"] = True
        return True

    async def _run_direct(self, a: StageAssignmentModel, st: dict) -> None:
        plan, sid = a.route_plan, a.stage_id
        preds = {x for x, y in plan["edges"] if y == sid}
        t_ready = max([plan["t_admit"], *st["got"].values(),
                       *(t for p, t in (plan.get("t_done") or {}).items() if p in preds)])
        if st["skipped"]:
            now = time.time()
            result = StageResult(a.pipeline_id, sid, self.config.node_id, now, now, 0.0)
        else:
            result = await self._run_stage(StageAssignment(
                pipeline_id=a.pipeline_id, stage_id=sid, stage_type=a.stage_type,
                computational_demand=a.computational_demand, input_data=a.input_data, metadata=a.metadata,
                result_url=a.result_url))
        error, sent = None, []
        if result.success:  # forward first (the data plane), then report (the broker's ledger, off the path)
            error = await self._forward(plan, sid, result.end_time, sent)
        extra = {"direct": True, "t_ready": t_ready, "t_send": st["t_send"], "skipped": st["skipped"],
                 "next_hop_error": error}
        # the hand-offs' measured sizes ride in a header, outside the measured body (traffic.Inbound)
        headers = {"x-nps-forwarded": json.dumps([{**f, "src": plan["stages"][sid]["domain"],
                                                   "dst": plan["stages"][f["to"]]["domain"]} for f in sent])}
        reply = await self._report_result(result, result_url=a.result_url, extra=extra, headers=headers)
        if (reply or {}).get("status") == "need_plan":  # the host has not seen this pipeline yet: send the plan once
            await self._report_result(result, result_url=a.result_url, extra={**extra, "route_plan": plan})

    async def _forward(self, plan: dict, sid: str, t_done: float, sent: Optional[list] = None) -> Optional[str]:
        """POST the stage's output to every successor's reserved worker; the first failure, or None. ``sent``
        collects each delivered hand-off's measured size (``traffic.measure`` of request and reply), which the
        stage report carries to the host broker's traffic log (12-PLAN section 13 package 2)."""
        from src.measurement.traffic import measure

        succ = [y for x, y in plan["edges"] if x == sid and y in plan["stages"]]

        async def one(nxt: str) -> Optional[str]:
            body = {**stage_assignment(plan, nxt, {sid: t_done}), "t_send": time.time()}
            try:
                r = await self._http_client.post(f"{plan['stages'][nxt]['url'].rstrip('/')}/execute", json=body,
                                                 timeout=5.0)
                if sent is not None:
                    sent.append({"to": nxt, "req": measure(r.request.content), "resp": measure(r.content)})
                r.raise_for_status()
            except httpx.HTTPError as exc:
                logger.warning("next hop %s of %s/%s unreachable: %s", nxt, plan["req_id"], sid, exc)
                return f"next hop {nxt} at {plan['stages'][nxt]['node']} unreachable: {exc}"
            return None

        errors = [e for e in await asyncio.gather(*(one(n) for n in succ)) if e]
        return errors[0] if errors else None

    async def _report_result(
        self, result: StageResult, *, result_url: str = "", extra: Optional[dict] = None,
        headers: Optional[dict] = None,
    ) -> Optional[dict]:
        """POST the stage result back to the broker.

        Sends to ``{result_url}/result`` if ``result_url`` is supplied
        (sharded-oracle cross-shard dispatch), otherwise to
        ``{broker_url}/result`` (default registration broker). On
        failure, retries once after a 1 s delay. If both attempts fail,
        logs a WARNING (L39 compliance). Does not re-raise so the worker
        continues serving other requests.
        """
        target_url = (result_url or self.config.broker_url).rstrip("/")
        payload = {
            "pipeline_id": result.pipeline_id,
            "stage_id": result.stage_id,
            "node_id": result.node_id,
            "start_time": result.start_time,
            "end_time": result.end_time,
            "processing_time_ms": result.processing_time_ms,
            "success": result.success,
            "error": result.error,
            # Which backend actually served the stage. This hand-built dict is
            # exactly where the field went missing once: the worker recorded
            # it, the wire model could carry it, and the POST dropped it -- so
            # the broker defaulted every stage to "sleep" and the rung-3
            # admissibility gate failed a window whose service-time medians
            # prove real inference ran.
            "compute_backend": result.compute_backend,
            "model_sha256": result.model_sha256,
            "server_ms": result.server_ms,
            "server_t0": result.server_t0,
            "server_t1": result.server_t1,
            **(extra or {}),
        }
        if self._http_client is None:
            logger.warning(
                "Cannot report result for pipeline '%s' stage '%s': "
                "no HTTP client available.",
                result.pipeline_id,
                result.stage_id,
            )
            return

        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                response = await self._http_client.post(
                    f"{target_url}/result",
                    json=payload,
                    timeout=5.0,
                    **({"headers": headers} if headers else {}),
                )
                response.raise_for_status()
                break  # success
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    await asyncio.sleep(1.0)
        else:
            response = None
        if response is not None:  # delivered: a reply that is not JSON is no reason to resend
            try:
                return response.json()
            except Exception:  # noqa: BLE001
                return None

        # Both attempts failed
        logger.warning(
            "Failed to report result for pipeline '%s' stage '%s' "
            "after 2 attempts: %s",
            result.pipeline_id,
            result.stage_id,
            last_exc,
        )

    # ------------------------------------------------------------------
    # Server lifecycle
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Start the FastAPI/uvicorn server and block until shutdown is signalled.

        Attempts to register with the broker before starting the server. If
        registration fails the server still starts (to allow the broker to
        reach this worker later).

        The server listens on ``0.0.0.0:{config.port}``.
        """
        self._http_client = httpx.AsyncClient()

        await self._register_with_retry()

        uv_config = uvicorn.Config(
            app=self._app,
            host="0.0.0.0",
            port=self.config.port,
            log_level="info",
            timeout_keep_alive=SERVER_KEEP_ALIVE_S,
        )
        server = uvicorn.Server(uv_config)

        # Run server and shutdown-waiter concurrently; whichever finishes
        # first (the shutdown event) cancels the other.
        server_task = asyncio.create_task(server.serve())
        shutdown_task = asyncio.create_task(self._shutdown_event.wait())

        done, pending = await asyncio.wait(
            {server_task, shutdown_task},
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Initiate uvicorn shutdown if server is still running
        if not server_task.done():
            server.should_exit = True
            await server_task

        logger.info("Worker '%s' server stopped.", self.config.node_id)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Neural Pub/Sub worker node.",
    )
    parser.add_argument("--node-id", required=True, help="Unique node identifier.")
    parser.add_argument("--domain", required=True, dest="domain_id", help="Domain ID.")
    parser.add_argument("--slice", required=True, dest="slice_id", help="Slice ID.")
    parser.add_argument(
        "--broker-url",
        required=True,
        help="Broker base URL, e.g. http://broker:8080.",
    )
    parser.add_argument(
        "--capacity",
        type=float,
        default=1.0,
        help="Node capacity (normalised, default 1.0).",
    )
    parser.add_argument(
        "--processing-speed",
        type=float,
        # Defaults from the environment, the way DYNAMIC_BIDDING already does
        # for the broker. Only deploy/docker-compose.vm-ablation.yaml passes
        # this flag explicitly, so without an environment default a
        # WORKER_PROCESSING_SPEED set in a VM env file reached the container
        # and was then dropped -- every worker silently running at 1.0 on the
        # main campaign's compose file. A malformed value raises here rather
        # than degrading to 1.0, because degrading quietly is how that hid.
        default=float(os.environ.get("WORKER_PROCESSING_SPEED", "1.0")),
        dest="processing_speed",
        help="Multiplier on computational_demand to get sleep time "
             "(default 1.0, or $WORKER_PROCESSING_SPEED).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8081,
        help="Port for the worker HTTP server (default 8081).",
    )
    parser.add_argument(
        "--callback-url",
        default="",
        dest="callback_url",
        help="Explicit callback URL for host networking (default: auto from port).",
    )
    parser.add_argument(
        "--bid-cost",
        type=float,
        default=0.0,
        dest="bid_cost_ms",
        help="Market-mode advertised processing cost per stage in ms (default 0.0).",
    )
    # Compute backend (rung 3). Environment defaults for the same reason
    # --processing-speed has them: a value set in a VM env file must not reach
    # the container and then be dropped on the floor. A malformed value raises
    # here, and an unknown backend raises in WorkerConfig, because degrading
    # quietly to simulated service time is the failure that would be invisible
    # in the results.
    parser.add_argument(
        "--compute-backend",
        default=os.environ.get("WORKER_COMPUTE_BACKEND", "sleep"),
        dest="compute_backend",
        help="'sleep' (default, simulated) or 'endpoint' (real inference); "
             "or $WORKER_COMPUTE_BACKEND.",
    )
    parser.add_argument(
        "--inference-endpoint",
        default=os.environ.get("WORKER_INFERENCE_ENDPOINT", ""),
        dest="inference_endpoint",
        help="Base URL of the inference server, or $WORKER_INFERENCE_ENDPOINT.",
    )
    parser.add_argument(
        "--inference-model",
        default=os.environ.get("WORKER_INFERENCE_MODEL", ""),
        dest="inference_model",
        help="Model name passed to the inference server, or $WORKER_INFERENCE_MODEL.",
    )
    parser.add_argument(
        "--inference-tokens-per-demand",
        type=float,
        default=float(os.environ.get("WORKER_INFERENCE_TOKENS_PER_DEMAND", "256.0")),
        dest="inference_tokens_per_demand",
        help="max_tokens = ceil(demand x this), or "
             "$WORKER_INFERENCE_TOKENS_PER_DEMAND.",
    )
    parser.add_argument(
        "--inference-timeout-s",
        type=float,
        default=float(os.environ.get("WORKER_INFERENCE_TIMEOUT_S", "120.0")),
        dest="inference_timeout_s",
        help="Per-call inference timeout in seconds, or $WORKER_INFERENCE_TIMEOUT_S.",
    )
    parser.add_argument(
        "--inference-api",
        default=os.environ.get("WORKER_INFERENCE_API", "decide"),
        dest="inference_api",
        help="'decide' (encoder server) or 'completions', or $WORKER_INFERENCE_API.",
    )
    parser.add_argument(
        "--inference-model-map",
        default=os.environ.get("WORKER_INFERENCE_MODEL_MAP", ""),
        dest="inference_model_map",
        help="Path to deploy/models.yaml, or $WORKER_INFERENCE_MODEL_MAP.",
    )
    parser.add_argument(
        "--inference-service-curve",
        default=os.environ.get("WORKER_INFERENCE_SERVICE_CURVE", ""),
        dest="inference_service_curve",
        help="Path to the bench's service-curve file for this VM, or "
             "$WORKER_INFERENCE_SERVICE_CURVE.",
    )
    parser.add_argument(
        "--light-ms-per-demand", type=float,
        default=float(os.environ.get("WORKER_LIGHT_MS_PER_DEMAND", "100.0")),
        dest="light_ms_per_demand",
        help="Light-stage sleep per demand unit in ms, or "
             "$WORKER_LIGHT_MS_PER_DEMAND.",
    )
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> WorkerConfig:
    """Build the worker config, loading the model map and the service curve."""
    return WorkerConfig(
        node_id=args.node_id,
        domain_id=args.domain_id,
        slice_id=args.slice_id,
        capacity=args.capacity,
        broker_url=args.broker_url,
        processing_speed=args.processing_speed,
        port=args.port,
        callback_url=args.callback_url,
        bid_cost_ms=args.bid_cost_ms,
        compute_backend=args.compute_backend,
        inference_endpoint=args.inference_endpoint,
        inference_model=args.inference_model,
        inference_tokens_per_demand=args.inference_tokens_per_demand,
        inference_timeout_s=args.inference_timeout_s,
        light_ms_per_demand=args.light_ms_per_demand,
        inference_api=args.inference_api,
        inference_models=(load_models_yaml(args.inference_model_map)
                          if args.inference_model_map else None),
        service_curve=(backends.load_service_curve(args.inference_service_curve)
                       if args.inference_service_curve else None),
    )


def main() -> None:
    """CLI entry point for the worker process."""
    logging.basicConfig(level=logging.INFO)
    config = config_from_args(_parse_args())
    worker = Worker(config)
    asyncio.run(worker.run())


if __name__ == "__main__":
    main()
