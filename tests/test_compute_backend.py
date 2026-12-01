"""The worker's compute backend is selectable, and `sleep` stays the default.

Rung 3 of the realism ladder replaces simulated service time with real model
inference. That is a change to the MEASUREMENT PATH of a published platform, so
the fork is written to be inert by default: with nothing configured, the worker
must sleep exactly as before, and these tests are what makes "exactly as
before" checkable rather than asserted.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from pathlib import Path

from scripts.multi_vm_runner import N_W_MAX as _N_W_MAX
from src.worker.backends import BackendResult, ServiceCurve
from src.worker.worker import StageAssignment, Worker, WorkerConfig


def _config(**kw) -> WorkerConfig:
    base = dict(
        node_id="w0",
        domain_id="d1",
        slice_id="urllc",
        capacity=10.0,
        broker_url="http://broker:8080",
    )
    base.update(kw)
    if base.get("compute_backend") == "endpoint":
        # endpoint mode needs the bench's service curve; tests inject a table
        # (1 s per demand unit at the default 256 tokens per demand)
        base.setdefault("service_curve", ServiceCurve({"m": [(256, 1.0)]}))
        base.setdefault("inference_model", "m")
    return WorkerConfig(**base)


def _assignment(demand: float = 0.4) -> StageAssignment:
    return StageAssignment(
        pipeline_id="p1",
        stage_id="predict",
        stage_type="predict",
        computational_demand=demand,
        input_data=b"",
        metadata={},
    )


class TestBackendSelection:
    def test_default_backend_is_sleep(self):
        assert _config().compute_backend == "sleep"

    def test_unknown_backend_is_rejected_at_construction(self):
        """A typo must fail loudly, not silently fall back to sleeping."""
        with pytest.raises(ValueError, match="compute_backend"):
            _config(compute_backend="endpint")

    def test_endpoint_backend_requires_an_endpoint_url(self):
        with pytest.raises(ValueError, match="inference_endpoint"):
            _config(compute_backend="endpoint")


class TestInertness:
    """The default path must be byte-for-byte the old behaviour."""

    def test_sleep_backend_sleeps_demand_times_speed(self):
        worker = Worker(_config(processing_speed=2.0))
        with patch("asyncio.sleep", new=AsyncMock()) as slept:
            asyncio.run(worker.execute_stage(_assignment(demand=0.4)))
        slept.assert_awaited_once_with(0.8)

    def test_sleep_backend_makes_no_inference_call(self):
        worker = Worker(_config())
        with patch("asyncio.sleep", new=AsyncMock()), \
             patch.object(Worker, "_infer", new=AsyncMock()) as infer:
            asyncio.run(worker.execute_stage(_assignment()))
        infer.assert_not_awaited()


class TestEnvPlumbing:
    """An env var that reaches the container but is never passed through is
    silently dropped -- exactly how WORKER_PROCESSING_SPEED once left every
    worker running at 1.0. The backend selector must not repeat it."""

    def test_backend_and_endpoint_come_from_the_environment(self):
        from src.worker.worker import _parse_args
        env = {
            "WORKER_COMPUTE_BACKEND": "endpoint",
            "WORKER_INFERENCE_ENDPOINT": "http://localhost:8971",
            "WORKER_INFERENCE_MODEL": "meta-llama/Llama-3.1-8B-Instruct",
            "WORKER_INFERENCE_TOKENS_PER_DEMAND": "512",
        }
        argv = ["worker", "--node-id", "w0", "--domain", "d1",
                "--slice", "urllc", "--capacity", "10",
                "--broker-url", "http://broker:8080"]
        with patch.dict("os.environ", env, clear=False), \
             patch("sys.argv", argv):
            args = _parse_args()
        assert args.compute_backend == "endpoint"
        assert args.inference_endpoint == "http://localhost:8971"
        assert args.inference_model == "meta-llama/Llama-3.1-8B-Instruct"
        assert args.inference_tokens_per_demand == 512.0

    def test_environment_default_is_sleep(self):
        from src.worker.worker import _parse_args
        argv = ["worker", "--node-id", "w0", "--domain", "d1",
                "--slice", "urllc", "--capacity", "10",
                "--broker-url", "http://broker:8080"]
        with patch.dict("os.environ", {}, clear=True), patch("sys.argv", argv):
            args = _parse_args()
        assert args.compute_backend == "sleep"


class TestEndpointFanout:
    """One VM's workers must be able to span several endpoints.

    The rung-3 heterogeneity lever is workers-per-server. Compose puts
    WORKER_INFERENCE_ENDPOINT in a shared block, so a VM's N_w workers would all
    land on one server and the achievable ratio would be 12-vs-24 (=2), not the
    registered 8-vs-24 (=3). A comma-separated list, split deterministically by
    node id, expresses the registered provisioning with ONE env var and no
    per-worker compose entries.
    """

    def test_a_single_endpoint_is_used_by_every_worker(self):
        cfg = _config(compute_backend="endpoint",
                      inference_endpoint="http://a:11434")
        assert Worker(cfg).endpoint_for_this_worker() == "http://a:11434"

    def test_a_list_splits_workers_across_endpoints(self):
        eps = "http://a:11434,http://b:11435,http://c:11436"
        chosen = set()
        for i in range(_N_W_MAX):
            cfg = _config(node_id=f"d3-worker-{i}", compute_backend="endpoint",
                          inference_endpoint=eps)
            chosen.add(Worker(cfg).endpoint_for_this_worker())
        assert chosen == {"http://a:11434", "http://b:11435", "http://c:11436"}

    @pytest.mark.parametrize("n_w", range(3, _N_W_MAX + 1))
    def test_the_split_is_even_across_n_w_workers(self, n_w):
        """Uneven spread would silently change the provisioning ratio."""
        eps = "http://a:11434,http://b:11435,http://c:11436"
        counts = {}
        for i in range(n_w):
            cfg = _config(node_id=f"d3-worker-{i}", compute_backend="endpoint",
                          inference_endpoint=eps)
            e = Worker(cfg).endpoint_for_this_worker()
            counts[e] = counts.get(e, 0) + 1
        assert len(counts) == 3 and max(counts.values()) - min(counts.values()) <= 1, counts

    def test_the_choice_is_deterministic(self):
        eps = "http://a:11434,http://b:11435"
        cfg = _config(node_id="d3-worker-7", compute_backend="endpoint",
                      inference_endpoint=eps)
        a = Worker(cfg).endpoint_for_this_worker()
        b = Worker(cfg).endpoint_for_this_worker()
        assert a == b, "a run must be reproducible from its config"


class TestBackendIsRecorded:
    """Which backend actually served a stage must be in the result.

    A rung-3 run's admissibility turns on "no stage fell back to sleep", and a
    silent fallback would otherwise masquerade as a fast tier -- exactly the
    kind of thing that reads as a placement finding. The field records what
    EXECUTED, so it is set on the path taken, not copied from config.
    """

    def test_sleep_backend_is_recorded(self):
        worker = Worker(_config())
        with patch("asyncio.sleep", new=AsyncMock()):
            result = asyncio.run(worker.execute_stage(_assignment()))
        assert result.compute_backend == "sleep"

    def test_endpoint_backend_is_recorded(self):
        worker = Worker(_config(
            compute_backend="endpoint",
            inference_endpoint="http://localhost:8971",
        ))
        from src.worker.backends import BackendResult
        served = AsyncMock(return_value=BackendResult("endpoint", "", 1.0))
        with patch.object(Worker, "_infer", new=served):
            result = asyncio.run(worker.execute_stage(_assignment()))
        assert result.compute_backend == "endpoint"

    def test_backend_survives_the_wire_model(self):
        from src.worker.worker import StageResultModel
        worker = Worker(_config(
            compute_backend="endpoint",
            inference_endpoint="http://localhost:8971",
        ))
        with patch.object(Worker, "_infer", new=AsyncMock(
                return_value=BackendResult("endpoint", "", 0.0))):
            result = asyncio.run(worker.execute_stage(_assignment()))
        wire = StageResultModel(**{
            k: v for k, v in vars(result).items()
            if k in StageResultModel.model_fields
        })
        assert wire.compute_backend == "endpoint"


class TestEndpointBackend:
    def test_endpoint_backend_infers_instead_of_sleeping(self):
        worker = Worker(_config(
            compute_backend="endpoint",
            inference_endpoint="http://localhost:8971",
        ))
        with patch("asyncio.sleep", new=AsyncMock()) as slept, \
             patch.object(Worker, "_infer", new=AsyncMock()) as infer:
            result = asyncio.run(worker.execute_stage(_assignment()))
        infer.assert_awaited_once()
        slept.assert_not_awaited()
        assert result.success is True

    def test_inference_failure_marks_the_stage_failed(self):
        """A dead endpoint must not be recorded as a fast stage."""
        worker = Worker(_config(
            compute_backend="endpoint",
            inference_endpoint="http://localhost:8971",
        ))
        with patch.object(Worker, "_infer",
                          new=AsyncMock(side_effect=RuntimeError("connection refused"))):
            result = asyncio.run(worker.execute_stage(_assignment()))
        assert result.success is False
        assert "connection refused" in (result.error or "")


class TestBackendReachesTheCSV:
    """The rung-3 gate is 'no stage fell back to sleep', judged FROM THE CSV.

    The worker records the backend and the wire model carries it, but the chain
    died at the broker: StageResultRequest dropped the field and the harness
    never stored it, so the gate had no instrument. Additive end to end.
    """

    def test_the_result_request_carries_the_backend(self):
        from src.broker.models import StageResultRequest
        req = StageResultRequest(
            pipeline_id="p1", stage_id="plan", node_id="w0",
            start_time=1.0, end_time=2.0, processing_time_ms=1000.0,
            compute_backend="endpoint",
        )
        assert req.compute_backend == "endpoint"

    def test_it_defaults_to_sleep_for_old_workers(self):
        """A fleet of pre-fork workers must still parse."""
        from src.broker.models import StageResultRequest
        req = StageResultRequest(
            pipeline_id="p1", stage_id="plan", node_id="w0",
            start_time=1.0, end_time=2.0, processing_time_ms=1000.0,
        )
        assert req.compute_backend == "sleep"

    def test_the_csv_grows_a_backend_column_per_stage(self, tmp_path):
        import asyncio
        import csv as csvmod
        from src.measurement.harness import MetricsCollector, TimestampRecord

        async def scenario():
            h = MetricsCollector()
            for ev, meta in (("created", {"pipeline_type": "agentic_sp"}),
                             ("stage_result_received",
                              {"compute_backend": "endpoint"})):
                await h.record(TimestampRecord(
                    pipeline_id="p1", stage_id="plan", event=ev,
                    timestamp=1.0, node_id="w0", metadata=meta))
            await h.complete_pipeline("p1", success=True)
            await h.export_csv(str(tmp_path / "out.csv"))

        asyncio.run(scenario())
        (row,) = list(csvmod.DictReader(open(tmp_path / "out.csv")))
        assert row["backend_plan"] == "endpoint"


class TestComposeDeclaresTheInferenceEnv:
    """A value that reaches docker compose but is not declared in the service's
    environment block never reaches the container -- the WORKER_PROCESSING_SPEED
    drop, at deployment time. The five inference vars must be declared with
    inert defaults in the worker template of the campaign compose file."""

    def test_worker_common_declares_all_five(self):
        import pathlib
        text = (pathlib.Path(__file__).resolve().parents[1]
                / "deploy" / "docker-compose.vm-ablation.yaml").read_text()
        for var, default in (
            ("WORKER_COMPUTE_BACKEND", "sleep"),
            ("WORKER_INFERENCE_ENDPOINT", "http://127.0.0.1:18080"),
            ("WORKER_INFERENCE_MODEL", ""),
            ("WORKER_INFERENCE_TOKENS_PER_DEMAND", "256.0"),
            ("WORKER_INFERENCE_TIMEOUT_S", "120.0"),
        ):
            needle = f"{var}=${{{var}:-{default}}}"
            assert needle in text, (
                f"compose must declare {needle}; without it the var reaches "
                f"compose and dies there"
            )


class TestTheReportPayloadCarriesTheBackend:
    """The worker's result POST hand-builds its payload dict, and it dropped
    compute_backend: the worker recorded the backend, the wire model could
    carry it, and the POST omitted it -- so the broker defaulted every stage
    to sleep and gate G4 failed a pilot window whose service-time medians
    prove real inference ran. The earlier wire-model test missed this by
    constructing the model itself instead of exercising the payload builder.
    """

    def test_report_result_payload_includes_compute_backend(self):
        from src.worker.worker import StageResult
        worker = Worker(_config())
        result = StageResult(
            pipeline_id="p1", stage_id="plan", node_id="w0",
            start_time=1.0, end_time=2.0, processing_time_ms=1000.0,
            compute_backend="endpoint",
        )
        captured = {}

        class FakeResponse:
            def raise_for_status(self):
                pass

        class FakeClient:
            async def post(self, url, json=None, timeout=None):
                captured["payload"] = json
                return FakeResponse()

        worker._http_client = FakeClient()
        asyncio.run(worker._report_result(result))
        assert captured["payload"]["compute_backend"] == "endpoint"


class TestNoPseudoStageColumns:
    """A pipeline-level record must not become a per-stage CSV column.

    Widening the stage-id union to cover placement and backend keys pulled in
    the pipeline-level '__pipeline__' record, emitting worker___pipeline__ =
    a constant broker label. Every analysis that counts worker_* columns then
    divides by one stage too many: the rung-3 phi read 0.4001 where the four
    real assignments give 0.5002 -- a fabricated departure from the
    structurally pinned value, in the abstract.
    """

    def test_pipeline_level_records_do_not_become_stage_columns(self, tmp_path):
        import asyncio, csv as csvmod
        from src.measurement.harness import MetricsCollector, TimestampRecord

        async def scenario():
            h = MetricsCollector()
            await h.record(TimestampRecord(
                pipeline_id="p1", stage_id="plan", event="created",
                timestamp=1.0, node_id="w0",
                metadata={"pipeline_type": "agentic_sp"}))
            await h.record(TimestampRecord(
                pipeline_id="p1", stage_id="__pipeline__", event="dispatched",
                timestamp=1.0, node_id="static-d1", metadata={}))
            await h.complete_pipeline("p1", success=True)
            await h.export_csv(str(tmp_path / "o.csv"))

        asyncio.run(scenario())
        cols = list(csvmod.DictReader(open(tmp_path / "o.csv")).fieldnames)
        assert "worker___pipeline__" not in cols, cols
        assert "backend___pipeline__" not in cols, cols
        assert "worker_plan" in cols


# ---------------------------------------------------------------------------
# Both campaign composes declare the v2 worker env (V1p; 07b F-1: the v1 main
# compose declared none, so a value set for a run never reached its workers)
# ---------------------------------------------------------------------------

_DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
_CAMPAIGN = {"main": _DEPLOY / "docker-compose.vm.yaml",
             "ablation": _DEPLOY / "docker-compose.vm-ablation.yaml"}
_WORKER_VARS = (
    "WORKER_COMPUTE_BACKEND", "WORKER_INFERENCE_API", "WORKER_INFERENCE_ENDPOINT",
    "WORKER_INFERENCE_MODEL_MAP", "WORKER_INFERENCE_SERVICE_CURVE",
    "WORKER_INFERENCE_TOKENS_PER_DEMAND", "WORKER_INFERENCE_TIMEOUT_S",
    "WORKER_LIGHT_MS_PER_DEMAND")
#: 15 section 3.3 flags plus the role variables, on broker and workers.
_SHARED_VARS = ("ALLOCATOR", "FEDERATION", "RESERVATION_LEDGER", "GOVERNANCE",
                "PRICES", "ARM", "DATA_PLANE", "DEVICE_BACKEND", "ROLE", "CLEARER")
#: The epoch clock: broker only since V14 (workers hold no epoch account).
_BROKER_VARS = ("EPOCH_S", "EPOCH_T0")


def _declared(svc: dict) -> set[str]:
    """Names a service declares, each interpolated from the caller."""
    out = set()
    for e in svc.get("environment", []):
        name, _, value = str(e).partition("=")
        if name in _WORKER_VARS + _SHARED_VARS + _BROKER_VARS:
            assert value.startswith(f"${{{name}"), f"{name} is pinned: {e}"
            out.add(name)
    return out


def _assert_declares_inference_env(path):
    import yaml
    services = yaml.safe_load(path.read_text())["services"]
    workers = [s for s in services if s.startswith("worker-")]
    assert workers
    for w in workers:
        missing = set(_WORKER_VARS + _SHARED_VARS) - _declared(services[w])
        assert not missing, f"{path.name}:{w} lacks {sorted(missing)}"
    missing = set(_SHARED_VARS + _BROKER_VARS) - _declared(services["broker"])
    assert not missing, f"{path.name}:broker lacks {sorted(missing)}"
    assert "inference" in services


@pytest.mark.parametrize("name", sorted(_CAMPAIGN))
def test_both_campaign_composes_declare_inference_env(name):
    _assert_declares_inference_env(_CAMPAIGN[name])


def test_main_campaign_compose_declares_inference_env():
    """The main compose, specifically: it is the one that ran with none (F-1)."""
    _assert_declares_inference_env(_CAMPAIGN["main"])
