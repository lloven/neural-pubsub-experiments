"""Worker capacity in thread-seconds per epoch.

C_v = P x epoch_s: P concurrent model calls (server slots) over one epoch.
A stage's demand is its measured service time for its stage type; admission
refuses work beyond the epoch's residual thread-seconds, and unfinished work
is carried into the next epoch's residual.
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

    def test_unfinished_work_rolls_into_next_residual(self):
        acct = EpochWorkAccount(capacity_thread_s=2.0)
        assert acct.admit(0.8)
        assert acct.admit(0.6)
        acct.record(0.6, expected_service_s=0.6)  # finished in epoch k
        acct.rollover()                            # 0.8 still in flight
        assert acct.busy_s == 0.0
        assert acct.residual_s == pytest.approx(2.0 - 0.8)
        acct.record(0.9, expected_service_s=0.8)  # completes in epoch k+1
        acct.rollover()                            # nothing left to carry
        assert acct.residual_s == pytest.approx(2.0)

    def test_rollover_is_idempotent(self):
        acct = EpochWorkAccount(capacity_thread_s=2.0)
        acct.admit(0.8)
        acct.rollover()
        acct.rollover()
        assert acct.residual_s == pytest.approx(1.2)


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
                inference_endpoint="http://localhost:18080", server_slots=1,
                epoch_s=100.0, inference_model="m",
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
    def test_light_stage_takes_no_slot(self):
        w = _worker()
        seen = {}

        async def fake_sleep(_delay):
            seen["in_use"] = w._slots.in_use

        with patch("asyncio.sleep", new=fake_sleep), \
             patch.object(Worker, "_infer", new=AsyncMock(return_value=_OK)) as infer:
            res = asyncio.run(w.execute_stage(_stage("data_collect", 0.1)))
        infer.assert_not_awaited()
        assert seen["in_use"] == 0
        assert res.success and res.compute_backend == "light"
        assert w._work.residual_s == pytest.approx(w._work.capacity_thread_s)

    def test_endpoint_stage_holds_a_slot_for_its_call(self):
        w = _worker()
        seen = {}

        async def fake_infer(self, assignment):
            seen["in_use"] = w._slots.in_use
            return _OK

        with patch.object(Worker, "_infer", new=fake_infer):
            res = asyncio.run(w.execute_stage(_stage()))
        assert seen["in_use"] == 1
        assert w._slots.in_use == 0
        assert res.success and res.compute_backend == "endpoint"

    def test_concurrency_never_exceeds_P(self):
        w = _worker(server_slots=2)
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
        assert peak == 2

    def test_service_ewma_excludes_slot_wait(self):
        w = _worker(server_slots=1)

        async def fake_infer(self, assignment):
            await asyncio.sleep(0.02)
            return _OK

        async def main():
            await asyncio.gather(*(w.execute_stage(_stage(sid=f"s{i}"))
                                   for i in range(3)))

        with patch.object(Worker, "_infer", new=fake_infer):
            asyncio.run(main())
        # the third stage waited ~0.04 s for the slot; the estimate must not
        assert w._service.get("predict") < 0.035

    def test_admission_refuses_beyond_epoch_residual(self):
        # P = 1, epoch 0.5 s: residual 0.5 thread-s; prior = demand x speed
        w = _worker(epoch_s=0.5, processing_speed=1.0)
        with patch.object(Worker, "_infer", new=AsyncMock(return_value=_OK)) as infer:
            res = asyncio.run(w.execute_stage(_stage(demand=0.8)))
        infer.assert_not_awaited()
        assert res.success is False
        assert "epoch_capacity" in res.error

    def test_endpoint_stage_charges_the_work_account(self):
        w = _worker()
        with patch.object(Worker, "_infer", new=AsyncMock(return_value=_OK)):
            asyncio.run(w.execute_stage(_stage()))
        assert w._work.busy_s > 0.0
        assert w._service.get("predict") is not None

    def test_sleep_backend_takes_no_slot_and_no_charge(self):
        w = _worker(compute_backend="sleep", inference_endpoint="")
        with patch("asyncio.sleep", new=AsyncMock()):
            asyncio.run(w.execute_stage(_stage()))
        assert w._work.busy_s == 0.0

    @pytest.mark.asyncio
    async def test_health_reports_residuals(self):
        from httpx import ASGITransport, AsyncClient

        w = _worker(server_slots=3, epoch_s=2.0)
        with patch.object(Worker, "_infer", new=AsyncMock(return_value=_OK)):
            await w.execute_stage(_stage())
        async with AsyncClient(transport=ASGITransport(app=w._app),
                               base_url="http://test") as client:
            data = (await client.get("/health")).json()
        assert data["server_slots"] == 3
        assert data["slots_in_use"] == 0
        assert data["epoch_capacity_thread_s"] == pytest.approx(6.0)
        assert data["busy_s"] == pytest.approx(w._work.busy_s)
        assert data["residual_s"] == pytest.approx(w._work.residual_s)
        assert set(data["service_ewma_s"]) == {"predict"}


class TestCapacityEnvPlumbing:
    def test_epoch_and_light_flags_come_from_the_environment(self):
        import sys
        from src.worker.worker import _parse_args
        env = {"EPOCH_S": "1.5", "EPOCH_T0": "1700000000.0",
               "WORKER_LIGHT_MS_PER_DEMAND": "50"}
        argv = ["worker", "--node-id", "w0", "--domain", "d1", "--slice", "s",
                "--broker-url", "http://b:8080"]
        with patch.dict("os.environ", env), patch.object(sys, "argv", argv):
            args = _parse_args()
        assert args.epoch_s == 1.5
        assert args.epoch_t0 == 1700000000.0
        assert args.light_ms_per_demand == 50.0
