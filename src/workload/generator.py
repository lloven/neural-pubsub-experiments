"""Workload generator for Neural Pub/Sub experiments.

Generates pipeline execution requests with Poisson inter-arrival times,
using three pipeline templates from the paper's evaluation scenario:

1. CQI Prediction (collect → feature_extract → predict): tree-structured,
   URLLC slice, data-sovereignty constraint on the collect stage.
2. Anomaly Detection (ingest → preprocess → detect → alert): linear chain,
   eMBB slice.
3. Sensor Fusion (sensor_0..N → fuse → decide): funnel DAG, configurable
   sensor count (default 3, giving 5 stages total).

Inter-arrival times are drawn from an exponential distribution
(Poisson process) with rate ``arrival_rate`` events per second::

    inter_arrival = np.random.exponential(1.0 / arrival_rate)

Usage:
    python -m src.workload --config configs/workload.yaml --broker-url http://broker:8080
"""

from __future__ import annotations

import asyncio
import csv
import logging
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import httpx
import numpy as np
import yaml

from src.pipeline.dag import PipelineDAG
from src.pipeline.patterns import (agentic_toolchain_4stage,
    anomaly_detection_pipeline,
    cqi_prediction_pipeline,
    cqi_prediction_chain_8stage,
    ran_anomaly_detection_8stage,
    ran_intelligence_suite_8stage,
    sensor_fusion_pipeline,
)

logger = logging.getLogger(__name__)

# Default number of sensors used when creating a sensor-fusion request.
# sensor_fusion_pipeline(3) produces 5 stages (3 sensors + fuse + decide).
_DEFAULT_N_SENSORS = 3


# ---------------------------------------------------------------------------
# Configuration and data classes
# ---------------------------------------------------------------------------


@dataclass
class WorkloadConfig:
    """Configuration for the workload generator.

    Attributes:
        arrival_rate: Mean number of pipeline requests generated per second
            (lambda in the Poisson process).
        duration_s: Total duration of the workload generation run in seconds.
        pipeline_mix: Mapping from pipeline template name to selection
            probability. Keys must be a subset of
            {"cqi_prediction", "anomaly_detection", "sensor_fusion"}.
            Values must be non-negative and sum to 1.0.
        broker_url: Base URL of the broker; requests are POSTed to
            ``{broker_url}/publish``.
        seed: Random seed for reproducibility. Passed to
            ``np.random.default_rng``.
    """

    arrival_rate: float
    duration_s: float
    pipeline_mix: dict[str, float]
    broker_url: str
    seed: int = 42
    warmup_s: float = 0.0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        total = sum(self.pipeline_mix.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"pipeline_mix probabilities must sum to 1.0, got {total:.6f}."
            )
        if self.arrival_rate <= 0:
            raise ValueError("arrival_rate must be positive.")
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive.")


@dataclass
class PipelineRequest:
    """A single pipeline execution request to be submitted to the broker.

    Attributes:
        request_id: UUID string uniquely identifying this request.
        pipeline_type: Name of the template used ("cqi_prediction",
            "anomaly_detection", or "sensor_fusion").
        dag: The fully-constructed PipelineDAG for this request.
        created_at: Unix timestamp (seconds) when this request was created.
        metadata: Arbitrary key-value annotations (e.g. sensor count,
            experiment label).
    """

    request_id: str
    pipeline_type: str
    dag: PipelineDAG
    created_at: float
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Workload generator
# ---------------------------------------------------------------------------


class WorkloadGenerator:
    """Generates Poisson-arrival pipeline requests and submits them to a broker.

    The generator maintains an internal numpy RNG seeded from
    ``config.seed`` so that runs are reproducible.

    Example::

        config = WorkloadConfig(
            arrival_rate=5.0,
            duration_s=60.0,
            pipeline_mix={"cqi_prediction": 0.5, "anomaly_detection": 0.3,
                          "sensor_fusion": 0.2},
            broker_url="http://localhost:8080",
            seed=0,
        )
        gen = WorkloadGenerator(config)
        await gen.run()
        print(gen.get_stats())
    """

    # Supported template names and their factory callables.
    _TEMPLATES = {
        "cqi_prediction": cqi_prediction_pipeline,
        "anomaly_detection": anomaly_detection_pipeline,
        "sensor_fusion": lambda: sensor_fusion_pipeline(_DEFAULT_N_SENSORS),
        # 8-stage O-RAN pipelines (Tier 2 market experiments)
        "cqi_chain": cqi_prediction_chain_8stage,
        "anomaly_sp": ran_anomaly_detection_8stage,
        "ran_entangled": ran_intelligence_suite_8stage,
        # 4-stage tool-use agent with measured demands (see patterns.py). This
        # dict is a SECOND enumeration of the broker's pipeline registry, and a
        # type present there but absent here launches a registered grid that
        # dies at the workload's first publish.
        "agentic_sp": agentic_toolchain_4stage,
    }

    # Maximum number of concurrent in-flight publish calls.
    _MAX_CONCURRENT_PUBLISHES = 64

    # Maximum seconds to wait for in-flight publishes after the arrival
    # process ends.  After this timeout, remaining tasks are cancelled.
    # Prevents indefinite hangs when the broker is overloaded (BUG-001).
    _DEFAULT_DRAIN_TIMEOUT_S = 30.0

    def __init__(self, config: WorkloadConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        self._total_generated: int = 0
        self._rejected_submissions: int = 0
        self._by_type: dict[str, int] = {k: 0 for k in self._TEMPLATES}
        self._run_start: Optional[float] = None
        self._publish_semaphore = asyncio.Semaphore(self._MAX_CONCURRENT_PUBLISHES)
        self._pending_tasks: set[asyncio.Task] = set()
        self._warmup_pipeline_ids: set[str] = set()
        self._drain_timeout_s: float = self._DEFAULT_DRAIN_TIMEOUT_S

        # Validate pipeline_mix keys
        unknown = set(config.pipeline_mix) - set(self._TEMPLATES)
        if unknown:
            raise ValueError(
                f"Unknown pipeline types in pipeline_mix: {unknown}. "
                f"Valid types: {set(self._TEMPLATES)}."
            )

    # ------------------------------------------------------------------
    # Request generation
    # ------------------------------------------------------------------

    def generate_request(self) -> PipelineRequest:
        """Generate a single pipeline request by sampling from the template mix.

        The template is chosen according to the weighted probabilities in
        ``config.pipeline_mix``. A fresh PipelineDAG is constructed for each
        request so that concurrent executions are independent.

        Returns:
            A PipelineRequest with a unique request_id and the current
            creation timestamp.
        """
        names = list(self.config.pipeline_mix.keys())
        probs = [self.config.pipeline_mix[n] for n in names]

        # numpy choice requires integer indices; use rng.choice on indices
        idx = int(self._rng.choice(len(names), p=probs))
        pipeline_type = names[idx]

        dag = self._TEMPLATES[pipeline_type]()

        request = PipelineRequest(
            request_id=str(uuid.uuid4()),
            pipeline_type=pipeline_type,
            dag=dag,
            created_at=time.time(),
            metadata={"pipeline_type": pipeline_type},
        )

        self._total_generated += 1
        self._by_type[pipeline_type] = self._by_type.get(pipeline_type, 0) + 1

        logger.debug(
            "Generated request %s (type=%s).", request.request_id, pipeline_type
        )
        return request

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Run the workload generator for ``config.duration_s`` seconds.

        Samples Poisson inter-arrival times and posts each generated request
        to ``{broker_url}/publish`` as a JSON payload. The loop exits after
        ``duration_s`` seconds regardless of how many requests have been sent.

        The JSON body sent to the broker contains:
            - ``request_id``: UUID string.
            - ``pipeline_type``: Template name.
            - ``stage_ids``: List of stage IDs in topological order.
            - ``created_at``: Creation timestamp.
            - ``metadata``: Metadata dict.
        """
        self._run_start = time.time()
        deadline = self._run_start + self.config.duration_s
        mean_inter_arrival = 1.0 / self.config.arrival_rate
        heartbeat_interval = 60.0  # seconds between progress reports
        next_heartbeat = self._run_start + heartbeat_interval

        logger.info(
            "Workload generator starting: rate=%.2f req/s, duration=%.1f s, "
            "broker=%s.",
            self.config.arrival_rate,
            self.config.duration_s,
            self.config.broker_url,
        )

        async with httpx.AsyncClient() as client:
            while True:
                now = time.time()
                remaining = deadline - now
                if remaining <= 0:
                    break

                # Periodic progress heartbeat
                if now >= next_heartbeat:
                    elapsed = now - self._run_start
                    actual_rate = self._total_generated / elapsed if elapsed > 0 else 0.0
                    logger.info(
                        "HEARTBEAT  elapsed=%.0fs  sent=%d  rate=%.2f req/s  "
                        "remaining=%.0fs",
                        elapsed,
                        self._total_generated,
                        actual_rate,
                        remaining,
                    )
                    next_heartbeat = now + heartbeat_interval

                # Poisson inter-arrival time
                inter_arrival = float(
                    self._rng.exponential(mean_inter_arrival)
                )

                # Clamp sleep to remaining time so we don't overshoot
                sleep_time = min(inter_arrival, remaining)
                await asyncio.sleep(sleep_time)

                if time.time() >= deadline:
                    break

                request = self.generate_request()

                # Track requests submitted during warmup period
                warmup_deadline = self._run_start + self.config.warmup_s
                if self.config.warmup_s > 0 and time.time() < warmup_deadline:
                    self._warmup_pipeline_ids.add(request.request_id)

                # Fire publish as a background task so that broker response
                # time does not distort Poisson inter-arrival timing.
                task = asyncio.create_task(
                    self._guarded_publish(client, request)
                )
                self._pending_tasks.add(task)
                task.add_done_callback(self._pending_tasks.discard)

            # Wait for in-flight publishes with a bounded drain timeout.
            # BUG-001: without a timeout, thousands of queued tasks can hang
            # for hours when the broker is overloaded (503 / slow responses).
            if self._pending_tasks:
                n_pending = len(self._pending_tasks)
                logger.info(
                    "Draining %d pending publish tasks (timeout=%.0fs) ...",
                    n_pending, self._drain_timeout_s,
                )
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*self._pending_tasks, return_exceptions=True),
                        timeout=self._drain_timeout_s,
                    )
                except asyncio.TimeoutError:
                    n_remaining = len(self._pending_tasks)
                    logger.warning(
                        "Drain timeout: cancelling %d remaining tasks "
                        "(started with %d).", n_remaining, n_pending,
                    )
                    for task in self._pending_tasks:
                        task.cancel()
                    # Give cancelled tasks a moment to clean up
                    await asyncio.gather(*self._pending_tasks, return_exceptions=True)
                self._pending_tasks.clear()

        elapsed = time.time() - self._run_start
        stats = self.get_stats()
        logger.info(
            "Workload generator finished: %d requests in %.1f s "
            "(actual rate=%.2f req/s, rejected=%d).",
            stats["total_generated"],
            elapsed,
            stats["actual_rate"],
            stats["rejected_submissions"],
        )
        if stats["rejected_submissions"] > 0:
            logger.warning(
                "REJECTED SUBMISSIONS: %d out of %d requests were rejected by "
                "the broker (%.1f%%). Check slice configuration and worker "
                "availability.",
                stats["rejected_submissions"],
                stats["total_generated"],
                100.0 * stats["rejected_submissions"] / max(stats["total_generated"], 1),
            )

        # Request broker to export metrics CSV before we exit
        result_file = self.config.metadata.get("result_file", "")
        if result_file:
            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.post(
                        f"{self.config.broker_url}/metrics/export",
                        json={"path": result_file},
                        timeout=10.0,
                    )
                    if resp.status_code == 200:
                        logger.info("Metrics exported to %s", result_file)
                        # If warmup was configured, tag rows in the CSV
                        if self.config.warmup_s > 0:
                            self._tag_warmup_in_csv(result_file)
                    else:
                        logger.warning("Metrics export failed: HTTP %d", resp.status_code)
            except Exception as e:
                logger.warning("Could not export metrics: %s", e)

    async def _guarded_publish(
        self, client: httpx.AsyncClient, request: PipelineRequest
    ) -> None:
        """Publish with bounded concurrency via semaphore."""
        async with self._publish_semaphore:
            await self._publish(client, request)

    async def _publish(
        self, client: httpx.AsyncClient, request: PipelineRequest
    ) -> None:
        """POST a pipeline request to the broker's /publish endpoint.

        Args:
            client: Shared httpx async client.
            request: The pipeline request to publish.

        The DAG is serialised as a list of stage IDs in topological order
        plus a list of edges, so that the broker can reconstruct the
        dependency structure without importing the DAG class.
        """
        topo_order = request.dag.topological_sort()
        edges = [
            {
                "source_id": e.source_id,
                "target_id": e.target_id,
                "latency_bound": e.latency_bound,
            }
            for e in request.dag.edges
        ]
        stages = [
            {
                "id": s.id,
                "stage_type": s.stage_type,
                "computational_demand": s.computational_demand,
                "output_data_rate": s.output_data_rate,
                "slice_requirement": s.slice_requirement,
                "data_sovereignty_domain": s.data_sovereignty_domain,
            }
            for s in request.dag.stages.values()
        ]

        payload = {
            "request_id": request.request_id,
            "pipeline_type": request.pipeline_type,
            "stage_ids": topo_order,
            "stages": stages,
            "edges": edges,
            "created_at": request.created_at,
            "metadata": request.metadata,
        }
        # One generator per edge: the ingress edge travels with the request, so a
        # centralised arm's single broker keeps it (11 G-5).
        if self.config.metadata.get("origin_domain"):
            payload["config"] = {"__origin_domain": self.config.metadata["origin_domain"]}

        try:
            response = await client.post(
                f"{self.config.broker_url}/publish",
                json=payload,
                timeout=5.0,
            )
            response.raise_for_status()
            logger.debug(
                "Published request %s (type=%s) to broker.",
                request.request_id,
                request.pipeline_type,
            )
        except Exception as exc:  # noqa: BLE001
            self._rejected_submissions += 1
            logger.warning(
                "Failed to publish request %s (rejected #%d): %s",
                request.request_id, self._rejected_submissions, exc,
            )

    # ------------------------------------------------------------------
    # Warmup tagging
    # ------------------------------------------------------------------

    def _tag_warmup_in_csv(self, csv_path: str) -> None:
        """Tag rows in the metrics CSV with warmup=True/False.

        Tags on the broker-side ``created_ts`` column, relative to the earliest
        creation timestamp in the run.

        This previously matched ``self._warmup_pipeline_ids`` -- populated with
        generator-side ``request.request_id`` -- against the CSV's
        ``pipeline_id``, which the broker mints independently
        (``src/broker/base.py``). The two are unrelated uuid4s and
        ``request_id`` reaches no broker code at all, so the intersection was
        empty by construction and NOTHING was ever tagged: the authoritative
        2026-05-01 snapshot carries warmup=False on all 4,587,636 rows.

        The generator never learns the broker's ``pipeline_id`` (publishes are
        fire-and-forget background tasks), so the ids cannot simply be joined.
        Tagging on ``created_ts`` avoids the join entirely. The origin is the
        run's own earliest ``created_ts`` rather than ``self._run_start``
        because the latter is a generator-side clock while ``created_ts`` is
        broker-side; using one clock for both ends keeps this immune to skew
        between hosts.
        """
        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    return
                fieldnames = list(reader.fieldnames) + ["warmup"]
                rows = list(reader)
        except Exception:  # noqa: BLE001
            logger.warning("Could not read CSV for warmup tagging: %s", csv_path)
            return

        if self.config.warmup_s <= 0:
            for row in rows:
                row["warmup"] = "False"
        else:
            stamps = []
            for row in rows:
                raw = row.get("created_ts") or ""
                if raw:
                    try:
                        stamps.append(float(raw))
                    except ValueError:
                        pass
            if not stamps:
                logger.warning(
                    "No usable created_ts in %s; cannot tag warmup. Rows will "
                    "be marked False -- do NOT read that as 'no warmup period'.",
                    csv_path,
                )
                for row in rows:
                    row["warmup"] = "False"
            else:
                deadline = min(stamps) + self.config.warmup_s
                n_tagged = 0
                for row in rows:
                    raw = row.get("created_ts") or ""
                    try:
                        is_warmup = bool(raw) and float(raw) < deadline
                    except ValueError:
                        is_warmup = False
                    row["warmup"] = str(is_warmup)
                    n_tagged += int(is_warmup)
                logger.info(
                    "Tagged %d/%d rows as warmup (%.0fs window).",
                    n_tagged, len(rows), self.config.warmup_s,
                )

        # Write back atomically via temp file
        dir_name = os.path.dirname(csv_path) or "."
        try:
            fd, tmp = tempfile.mkstemp(dir=dir_name, suffix=".csv")
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(tmp, csv_path)
            warmup_count = sum(1 for r in rows if r["warmup"] == "True")
            logger.info(
                "Warmup tagging: %d/%d rows tagged as warmup in %s",
                warmup_count, len(rows), csv_path,
            )
        except Exception:  # noqa: BLE001
            logger.warning("Could not write warmup-tagged CSV: %s", csv_path)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Return summary statistics for the current or completed run.

        Returns:
            Dictionary with keys:
                - ``total_generated`` (int): Total requests generated so far.
                - ``by_type`` (dict[str, int]): Per-template request counts.
                - ``actual_rate`` (float): Observed generation rate (req/s),
                  or 0.0 if the generator has not started yet.
                - ``rejected_submissions`` (int): Number of publish attempts
                  that failed (e.g. HTTP 503 from broker). L39: no silent errors.
        """
        elapsed = (time.time() - self._run_start) if self._run_start else 0.0
        actual_rate = (self._total_generated / elapsed) if elapsed > 0 else 0.0
        return {
            "total_generated": self._total_generated,
            "by_type": dict(self._by_type),
            "actual_rate": actual_rate,
            "rejected_submissions": self._rejected_submissions,
        }


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------


def load_config(path: str) -> WorkloadConfig:
    """Load a WorkloadConfig from a YAML file.

    Expected YAML structure::

        arrival_rate: 5.0
        duration_s: 60.0
        pipeline_mix:
          cqi_prediction: 0.5
          anomaly_detection: 0.3
          sensor_fusion: 0.2
        broker_url: "http://localhost:8080"
        seed: 42

    Args:
        path: Filesystem path to the YAML config file.

    Returns:
        A WorkloadConfig instance with validated parameters.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If required keys are missing.
        ValueError: If pipeline_mix probabilities do not sum to 1.0.
    """
    with open(path) as fh:
        raw = yaml.safe_load(fh)

    return WorkloadConfig(
        arrival_rate=float(raw["arrival_rate"]),
        duration_s=float(raw["duration_s"]),
        pipeline_mix={str(k): float(v) for k, v in raw["pipeline_mix"].items()},
        broker_url=str(raw["broker_url"]),
        seed=int(raw.get("seed", 42)),
    )


# ---------------------------------------------------------------------------
# Pipeline mix from environment variables
# ---------------------------------------------------------------------------


# Default pipeline mix when no env vars or config file override it.
_DEFAULT_PIPELINE_MIX = {
    "cqi_prediction": 0.4,
    "anomaly_detection": 0.4,
    "sensor_fusion": 0.2,
}


def build_pipeline_mix_from_env() -> dict[str, float]:
    """Build a pipeline mix from environment variables.

    Priority:
    1. PIPELINE_TYPE — if set, selects a single pipeline type at 100%.
    2. PIPELINE_MIX_CQI/ANOMALY/FUSION — weighted 3-stage mix.
    3. Default: 40/40/20 cqi/anomaly/sensor_fusion.

    Returns:
        Pipeline mix dict with keys matching template names.

    Raises:
        ValueError: If PIPELINE_TYPE names an unknown template.
    """
    pipeline_type = os.environ.get("PIPELINE_TYPE")
    if pipeline_type:
        if pipeline_type not in WorkloadGenerator._TEMPLATES:
            raise ValueError(
                f"Unknown PIPELINE_TYPE: {pipeline_type!r}. "
                f"Valid: {sorted(WorkloadGenerator._TEMPLATES)}"
            )
        return {pipeline_type: 1.0}

    cqi = os.environ.get("PIPELINE_MIX_CQI")
    anomaly = os.environ.get("PIPELINE_MIX_ANOMALY")
    fusion = os.environ.get("PIPELINE_MIX_FUSION")

    if cqi is not None and anomaly is not None and fusion is not None:
        try:
            mix = {
                "cqi_prediction": float(cqi),
                "anomaly_detection": float(anomaly),
                "sensor_fusion": float(fusion),
            }
            total = sum(mix.values())
            if abs(total - 1.0) > 1e-6:
                logger.warning(
                    "PIPELINE_MIX_* env vars sum to %.6f (not 1.0); "
                    "falling back to default mix.",
                    total,
                )
                return dict(_DEFAULT_PIPELINE_MIX)
            return mix
        except ValueError:
            logger.warning(
                "PIPELINE_MIX_* env vars contain non-numeric values; "
                "falling back to default mix."
            )
            return dict(_DEFAULT_PIPELINE_MIX)

    return dict(_DEFAULT_PIPELINE_MIX)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Neural Pub/Sub workload generator.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--config",
        metavar="PATH",
        help="Path to a YAML workload config file.",
    )
    parser.add_argument(
        "--broker-url",
        default="http://localhost:8080",
        help="Broker base URL (default: http://localhost:8080).",
    )
    parser.add_argument(
        "--arrival-rate",
        type=float,
        default=1.0,
        dest="arrival_rate",
        help="Mean requests per second (default 1.0). Ignored when --config is used.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        dest="duration_s",
        help="Run duration in seconds (default 60). Ignored when --config is used.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default 42). Ignored when --config is used.",
    )
    parser.add_argument(
        "--result-file",
        default="",
        dest="result_file",
        help="Path for metrics CSV export at end of run. If empty, no export.",
    )
    parser.add_argument(
        "--origin-domain",
        default="",
        dest="origin_domain",
        help="Ingress edge (E1, E2) sent as __origin_domain with every request.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        dest="warmup_s",
        help="Warmup period in seconds. Pipelines submitted during warmup are "
             "tagged in the CSV but not counted in steady-state metrics.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for the workload generator."""
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()

    if args.config:
        cfg = load_config(args.config)
        # CLI --warmup overrides config file
        if args.warmup_s > 0:
            cfg.warmup_s = float(args.warmup_s)
    else:
        metadata = {}
        if args.result_file:
            metadata["result_file"] = args.result_file
        if args.origin_domain:
            metadata["origin_domain"] = args.origin_domain
        cfg = WorkloadConfig(
            arrival_rate=args.arrival_rate,
            duration_s=args.duration_s,
            pipeline_mix=build_pipeline_mix_from_env(),
            broker_url=args.broker_url,
            seed=args.seed,
            warmup_s=float(args.warmup_s),
            metadata=metadata,
        )

    gen = WorkloadGenerator(cfg)
    asyncio.run(gen.run())


if __name__ == "__main__":
    main()
