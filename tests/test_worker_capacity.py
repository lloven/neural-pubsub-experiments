"""Capacity in thread-seconds per epoch, and the worker's side of it.

C_v = P x epoch_s: P concurrent model calls over one epoch. ``ServerSlots``
and ``EpochWorkAccount`` are the VM inference server's library (the limiter
is per VM); the worker keeps only ``ServiceEwma`` and forwards model stages.
Committed work spanning epochs is carried by the broker's ledger O_v.
"""

from __future__ import annotations

import asyncio

import pytest

from src.worker.capacity import EpochWorkAccount, ServerSlots, ServiceEwma


class TestEpochWorkAccount:
    def test_busy_time_within_epoch_capacity(self):
        acct = EpochWorkAccount(capacity_thread_s=2.0)
        assert acct.admit(1.5) is True
        assert acct.residual_s == pytest.approx(0.5)
        assert acct.admit(1.0) is False          # beyond residual: refused
        assert acct.residual_s == pytest.approx(0.5)
        assert acct.admit(0.5) is True
        acct.record(1.4, expected_service_s=1.5)
        acct.record(0.5, expected_service_s=0.5)
        assert acct.busy_s == pytest.approx(1.9)
        assert acct.busy_s <= acct.capacity_thread_s

    def test_stage_larger_than_epoch_capacity_is_refused(self):
        acct = EpochWorkAccount(capacity_thread_s=2.0)
        assert acct.admit(2.5) is False

    def test_start_epoch_resets_busy_time_and_charges(self):
        # Carried work lives in the broker's ledger O_v (export.CommittedWork);
        # the worker's account is a per-epoch meter and guard (V5, rollover removed).
        acct = EpochWorkAccount(capacity_thread_s=2.0)
        assert acct.admit(0.8)
        acct.record(0.9, expected_service_s=0.8)
        acct.start_epoch()
        assert acct.busy_s == 0.0 and acct.residual_s == pytest.approx(2.0)
        assert not hasattr(EpochWorkAccount, "rollover")


class TestServiceEwma:
    def test_unseen_stage_type_has_no_estimate(self):
        assert ServiceEwma().get("predict") is None

    def test_first_sample_then_smoothing_per_stage_type(self):
        ewma = ServiceEwma(alpha=0.5)
        ewma.update("predict", 1.0)
        ewma.update("predict", 2.0)
        ewma.update("fuse", 0.2)
        assert ewma.get("predict") == pytest.approx(1.5)
        assert ewma.as_dict() == {"predict": pytest.approx(1.5),
                                  "fuse": pytest.approx(0.2)}


class TestServerSlots:
    def test_slots_bound_concurrency(self):
        slots = ServerSlots(2)
        peak = 0

        async def call():
            nonlocal peak
            async with slots:
                peak = max(peak, slots.in_use)
                await asyncio.sleep(0.01)

        async def main():
            await asyncio.gather(*(call() for _ in range(6)))

        asyncio.run(main())
        assert peak == 2
        assert slots.in_use == 0

    def test_p_must_be_positive(self):
        with pytest.raises(ValueError):
            ServerSlots(0)


# ---------------------------------------------------------------------------
# Backend seam and the worker's use of it
# ---------------------------------------------------------------------------

from unittest.mock import AsyncMock, patch  # noqa: E402

from src.worker import backends  # noqa: E402
from src.worker.worker import StageAssignment, Worker, WorkerConfig  # noqa: E402


#: what ``Worker._infer`` returns: the backend seam's result
_OK = backends.BackendResult("endpoint", "", 0.0)


def _worker(**kw) -> Worker:
    base = dict(node_id="w0", domain_id="d1", slice_id="edge", capacity=1.0,
                broker_url="http://broker:8080", compute_backend="endpoint",
                inference_endpoint="http://localhost:18080", inference_model="m",
                # endpoint mode needs the bench's curve; 1 s per demand unit
                service_curve=backends.ServiceCurve({"m": [(256, 1.0)]}))
    base.update(kw)
    return Worker(WorkerConfig(**base))


def _stage(stage_type="predict", demand=0.4, sid="s1") -> StageAssignment:
    return StageAssignment(pipeline_id="p1", stage_id=sid, stage_type=stage_type,
                           computational_demand=demand)


class TestBackendSeam:
    def test_data_collect_is_light_model_stages_are_endpoint(self):
        assert backends.backend_for("data_collect", "CU") == "light"
        for st in ("preprocess", "feature_extract", "predict", "fuse",
                   "detect", "aggregate", "report"):
            assert backends.backend_for(st, "near-RT-RIC") == "endpoint"

    def test_light_run_sleeps_demand_times_light_ms(self):
        cfg = _worker(light_ms_per_demand=100.0).config
        with patch("asyncio.sleep", new=AsyncMock()) as slept:
            res = asyncio.run(backends.run(_stage("data_collect", 0.3), cfg, None))
        slept.assert_awaited_once_with(pytest.approx(0.03))
        assert res.backend == "light"
        assert res.model_sha256 == ""


class TestWorkerCapacity:
    """The VM's inference server limiter is authoritative (per-VM ruling):
    the worker forwards model stages with no per-worker slot cap and no
    per-worker epoch account (work conservation, planning/16 section 2.1)."""

    def test_worker_has_no_per_worker_limiter(self):
        w = _worker()
        assert not hasattr(w, "_slots") and not hasattr(w, "_work")
        for f in ("server_slots", "epoch_s", "epoch_t0"):
            assert f not in WorkerConfig.__dataclass_fields__

    def test_light_stage_makes_no_model_call(self):
        w = _worker()
        with patch("asyncio.sleep", new=AsyncMock()), \
             patch.object(Worker, "_infer", new=AsyncMock(return_value=_OK)) as infer:
            res = asyncio.run(w.execute_stage(_stage("data_collect", 0.1)))
        infer.assert_not_awaited()
        assert res.success and res.compute_backend == "light"

    def test_concurrent_model_stages_are_all_forwarded(self):
        w = _worker()
        live, peak = 0, 0

        async def fake_infer(self, assignment):
            nonlocal live, peak
            live += 1
            peak = max(peak, live)
            await asyncio.sleep(0.01)
            live -= 1
            return _OK

        async def main():
            await asyncio.gather(*(w.execute_stage(_stage(sid=f"s{i}"))
                                   for i in range(6)))

        with patch.object(Worker, "_infer", new=fake_infer):
            asyncio.run(main())
        assert peak == 6

    def test_stage_beyond_one_epoch_is_forwarded_not_refused(self):
        # the server's limiter, not the worker, bounds thread-seconds
        w = _worker()
        with patch.object(Worker, "_infer", new=AsyncMock(return_value=_OK)) as infer:
            res = asyncio.run(w.execute_stage(_stage(demand=500.0)))
        infer.assert_awaited_once()
        assert res.success and res.compute_backend == "endpoint"

    def test_service_ewma_records_the_call(self):
        w = _worker()
        with patch.object(Worker, "_infer", new=AsyncMock(return_value=_OK)):
            asyncio.run(w.execute_stage(_stage()))
        assert w._service.get("predict") is not None

    @pytest.mark.asyncio
    async def test_health_reports_service_estimates_only(self):
        from httpx import ASGITransport, AsyncClient

        w = _worker()
        with patch.object(Worker, "_infer", new=AsyncMock(return_value=_OK)):
            await w.execute_stage(_stage())
        async with AsyncClient(transport=ASGITransport(app=w._app),
                               base_url="http://test") as client:
            data = (await client.get("/health")).json()
        for f in ("server_slots", "slots_in_use", "epoch_capacity_thread_s",
                  "busy_s", "residual_s"):
            assert f not in data
        assert set(data["service_ewma_s"]) == {"predict"}


class TestCapacityEnvPlumbing:
    def test_light_flag_comes_from_the_environment(self):
        import sys
        from src.worker.worker import _parse_args
        env = {"WORKER_LIGHT_MS_PER_DEMAND": "50"}
        argv = ["worker", "--node-id", "w0", "--domain", "d1", "--slice", "s",
                "--broker-url", "http://b:8080"]
        with patch.dict("os.environ", env), patch.object(sys, "argv", argv):
            args = _parse_args()
        assert args.light_ms_per_demand == 50.0
        assert not hasattr(args, "epoch_s")
