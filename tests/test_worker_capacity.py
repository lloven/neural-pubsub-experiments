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
