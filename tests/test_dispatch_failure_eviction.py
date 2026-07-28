"""The dispatch path evicts workers too, and it never learned the rules.

`health_safety.is_worker_fault` and `.evictable` were added after a health check
deleted an entire 48-worker fleet. They were wired into the health-check loop
only. The *dispatch* failure path in both brokers still does the unguarded
thing:

    if node_id in self._workers:
        del self._workers[node_id]
        self._on_worker_change()

so a single `PoolTimeout` -- a failure of the broker's own connection pool,
which `is_worker_fault` exists specifically to recognise -- permanently removes
a live worker. The worker registers once at startup and never again, so it does
not come back.

Why this is worse than losing one worker of forty-eight:

`_on_worker_change` rebuilds the round-robin cycle. With 48 workers and an
8-stage pipeline, every pipeline draws one contiguous single-speed block and
placement is a clean 50/50 two-point distribution. With 47 it is not: measured
offline against the deployed placement code, the fraction of pipelines whose
stages straddle both speed tiers goes 0.0000 -> 0.2980. The re-placement draw
that follows the eviction shifts the cycle phase on top of that.

So an unguarded eviction does not degrade the fleet by 2%. It silently changes
the distribution the experiment is measuring, mid-run, with no error recorded on
any pipeline -- which is exactly what it did across five pilot runs before
anyone noticed the fleet had shrunk.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from src.broker.models import WorkerInfo
from src.broker.static_broker import PlacementStrategy, StaticBroker


def _broker(n: int = 48) -> StaticBroker:
    b = StaticBroker(domain_id="d1", broker_id="b1",
                     placement=PlacementStrategy.ROUND_ROBIN)
    for d in range(1, 5):
        for i in range(12):
            wid = f"d{d}-worker-{i}"
            b._workers[wid] = WorkerInfo(
                node_id=wid, domain_id=f"d{d}", slice_id="flat",
                capacity=1.0, url=f"http://{wid}:8081",
            )
    b._on_worker_change()
    return b


class TestDispatchFailureRespectsFaultClassification:

    def test_pool_timeout_on_dispatch_does_not_evict(self):
        """The broker running out of connections is not the worker's fault.

        Same rule the health loop already follows, applied at the other site
        that can delete a worker.
        """
        b = _broker()
        victim = "d1-worker-0"
        before = len(b._workers)

        asyncio.run(b._evict_on_dispatch_failure(victim, httpx.PoolTimeout("pool")))

        assert victim in b._workers, (
            "a pool timeout evicted a live worker; the fleet is now 47 and "
            "every subsequent placement draws from a different rotation"
        )
        assert len(b._workers) == before

    def test_connect_error_on_dispatch_still_evicts(self):
        """The guard must not disable the eviction that is actually warranted."""
        b = _broker()
        victim = "d1-worker-0"
        asyncio.run(b._evict_on_dispatch_failure(victim, httpx.ConnectError("refused")))
        assert victim not in b._workers

    def test_eviction_is_reported_not_silent(self, caplog):
        """A fleet-size change must leave a trace at WARNING or above.

        The pilot lost this to an INFO-level re-placement message: the run
        completed, every pipeline succeeded, and nothing in the results said the
        rotation had changed underneath them.
        """
        b = _broker()
        with caplog.at_level("WARNING"):
            asyncio.run(
                b._evict_on_dispatch_failure("d1-worker-0", httpx.ConnectError("x"))
            )
        assert any("47" in r.message or "fleet" in r.message.lower()
                   for r in caplog.records), (
            "eviction changed the fleet from 48 to 47 without saying so"
        )


class TestThroughTheRealDispatchPath:
    """Exercise `_dispatch_stage`, not just the helper it calls.

    The first version of this file tested `_evict_on_dispatch_failure` directly
    and passed while `_dispatch_stage` raised `UnboundLocalError` on every
    failed dispatch -- Python unbinds an `except ... as exc` target at the end
    of the block, so the exception was gone by the time the eviction ran. A unit
    test of the guard cannot see that; only the path can.
    """

    @staticmethod
    def _pipeline_state(broker: StaticBroker):
        from src.broker.models import PipelineState
        from src.pipeline import patterns

        dag = patterns.cqi_prediction_chain_8stage()
        stage_id = dag.topological_sort()[0]
        ps = PipelineState(
            pipeline_id="p1", pipeline_type="cqi_chain", dag=dag,
            placement={s: "d1-worker-0" for s in dag.topological_sort()},
        )
        broker._active_pipelines = {ps.pipeline_id: ps}
        return ps, stage_id

    @pytest.mark.parametrize("raised,should_evict", [
        (httpx.PoolTimeout("pool"), False),
        (httpx.ConnectError("refused"), True),
    ])
    def test_dispatch_failure_routes_through_the_guard(self, raised, should_evict):
        b = _broker()
        ps, stage_id = self._pipeline_state(b)

        class _Client:
            async def post(self, *a, **kw):
                raise raised

        b._http_client = _Client()
        asyncio.run(b._dispatch_stage(ps, stage_id))

        assert ("d1-worker-0" not in b._workers) is should_evict
        assert len(b._workers) == (47 if should_evict else 48)


class TestTheRotationIsWhatBreaks:
    """Why the guard matters, stated as the property it protects."""

    @staticmethod
    def _mixed_fraction(b: StaticBroker, n: int = 2000) -> float:
        from src.pipeline import patterns
        dag = patterns.cqi_prediction_chain_8stage()
        slow = {"d1", "d2"}
        mixed = 0
        for _ in range(n):
            p = b._compute_placement(dag)
            mixed += len({w.split("-")[0] in slow for w in p.values()}) > 1
        return mixed / n

    def test_the_full_fleet_gives_a_clean_lattice(self):
        assert self._mixed_fraction(_broker()) == 0.0

    def test_losing_one_worker_destroys_it(self):
        """The property is a knife edge, not a robust substrate feature."""
        b = _broker()
        del b._workers["d1-worker-0"]
        b._on_worker_change()
        got = self._mixed_fraction(b)
        assert got > 0.25, (
            f"expected the lattice to collapse at 47 workers, got {got:.4f}; "
            "if this ever passes trivially the offline model has drifted from "
            "the deployed placement code"
        )
