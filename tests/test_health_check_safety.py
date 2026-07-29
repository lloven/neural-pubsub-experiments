"""A liveness check must not be able to delete the whole fleet.

Three defects, all observed together in one campaign, each sufficient on its own
to end a run:

* A probe that fails because the BROKER ran out of connections is scored
  identically to a worker that is genuinely gone. Since every probe in a sweep
  shares one pool, exhaustion makes them all fail at once -- the failure is
  perfectly correlated across exactly the population the check is supposed to
  compare.

* Eviction has no quorum guard. One bad sweep, repeated to the consecutive-
  failure threshold, removes every worker in a single pass.

* A worker registers once at startup and never again, so eviction is permanent
  even though the process is alive and healthy. The broker then rejects
  publishes, and the campaign silently stops recording.

The rule these encode: a health check exists to find the minority that is
broken. When it concludes the entire fleet is broken, the likelier explanation
is the checker.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from src.broker.models import WorkerInfo
from src.broker.static_broker import StaticBroker


def _broker(n_workers: int = 48) -> StaticBroker:
    b = StaticBroker(domain_id="d1", broker_id="b1")
    b._workers = {
        f"d{1 + i // 12}-worker-{i % 12}": WorkerInfo(
            node_id=f"d{1 + i // 12}-worker-{i % 12}", domain_id=f"d{1 + i // 12}",
            slice_id="flat", capacity=1.0, url=f"http://w{i}:8081",
        )
        for i in range(n_workers)
    }
    return b


class TestPoolExhaustionIsNotDeath:

    def test_pool_timeout_is_not_counted_as_a_worker_failure(self):
        """The broker running out of connections says nothing about the worker."""
        b = _broker()
        assert not b._is_worker_fault(httpx.PoolTimeout("pool")), (
            "a pool timeout is a broker-side resource failure; scoring it "
            "against the worker is how a fleet evicts itself"
        )

    def test_connect_error_is_a_worker_fault(self):
        """A refused connection is genuine evidence about the worker."""
        b = _broker()
        assert b._is_worker_fault(httpx.ConnectError("refused"))

    def test_http_error_status_is_a_worker_fault(self):
        b = _broker()
        resp = httpx.Response(500, request=httpx.Request("GET", "http://w/health"))
        assert b._is_worker_fault(
            httpx.HTTPStatusError("boom", request=resp.request, response=resp))


class TestQuorumGuard:

    def test_a_sweep_may_not_evict_the_whole_fleet(self):
        """Correlated failure across every worker indicts the checker."""
        b = _broker(48)
        allowed = b._evictable(list(b._workers), total=48)
        assert len(allowed) < 48, (
            "the health check proposed evicting all 48 workers and was allowed "
            "to; one bad sweep then ends the campaign"
        )

    def test_a_minority_is_still_evictable(self):
        """The guard must not defeat the check's actual purpose."""
        b = _broker(48)
        proposed = list(b._workers)[:3]
        assert b._evictable(proposed, total=48) == proposed

    def test_the_guard_scales_with_fleet_size(self):
        b = _broker(48)
        half = list(b._workers)[:24]
        assert len(b._evictable(half, total=48)) < len(half), (
            "half the fleet failing at once is still a correlated failure"
        )


class TestReRegistration:

    def test_an_evicted_worker_can_register_again(self):
        """Eviction must be recoverable, or one false positive is terminal."""
        b = _broker(4)
        victim = next(iter(b._workers))
        info = b._workers[victim]
        asyncio.run(b._remove_dead_worker(victim))
        assert victim not in b._workers

        asyncio.run(b.register_worker(info))
        assert victim in b._workers, (
            "a worker that is alive and re-registers must be readmitted; "
            "otherwise a transient probe failure removes it permanently"
        )
        assert b._worker_failures.get(victim, 0) == 0, (
            "readmission must clear the failure count, or the worker is "
            "evicted again on the next failed probe"
        )


class TestOnlyPositiveEvidenceEvicts:
    """A transport error mid-request is not evidence the worker is gone.

    `is_worker_fault` was written as "everything except PoolTimeout", which is a
    blocklist: it evicts on any failure nobody has thought to exclude yet. Live
    campaign logs then showed workers evicted on `ReadError` and
    `RemoteProtocolError` while **no worker process ever died** -- 0 container
    restarts across all four hosts for the whole campaign.

    Both errors are what a broken *connection* looks like, and `/execute` is
    exactly the request most exposed to one: it does not return until the whole
    downstream chain completes, seconds later, which is when a keepalive
    connection is most likely to be recycled or reset by either end.

    So the predicate is inverted to an allowlist. Eviction requires positive
    evidence the worker is unreachable or rejecting -- a refused connection or an
    error status. Everything else re-places the stage and leaves the registry
    alone; deciding liveness is the health check's job, and it probes with a
    short request where these races do not arise.

    A blocklist grows forever. An allowlist is bounded by what actually counts
    as evidence.
    """

    @pytest.mark.parametrize("exc", [
        httpx.ReadError("peer closed"),
        httpx.RemoteProtocolError("server disconnected"),
        httpx.WriteError("broken pipe"),
        httpx.PoolTimeout("pool"),
    ])
    def test_transport_failures_do_not_evict(self, exc):
        b = _broker()
        assert not b._is_worker_fault(exc), (
            f"{type(exc).__name__} evicted a live worker; the campaign lost "
            f"70% of its runs to exactly this"
        )

    @pytest.mark.parametrize("exc", [
        httpx.ConnectError("connection refused"),
    ])
    def test_unreachability_still_evicts(self, exc):
        b = _broker()
        assert b._is_worker_fault(exc)

    def test_an_error_status_still_evicts(self):
        b = _broker()
        resp = httpx.Response(503, request=httpx.Request("GET", "http://w/health"))
        assert b._is_worker_fault(
            httpx.HTTPStatusError("boom", request=resp.request, response=resp))


class TestConnectTimeoutIsAmbiguousToo:
    """A timeout is our clock running out; a refusal is the worker answering.

    At lambda=10 a run evicted 27 of 48 workers on ConnectTimeout and the fleet
    fell to 21. The evictions were spread evenly across all four domains --
    7/7/7/6 -- which is the signature the health-check guard already exists to
    recognise: a failure correlated across the whole population indicts the
    checker, not the population. A genuine worker fault does not distribute
    itself uniformly over four independent hosts.

    ConnectError and ConnectTimeout are not the same evidence. A refused
    connection is the remote host actively answering "nothing is listening".
    A connect TIMEOUT means only that we ran out of time, which a saturated
    broker event loop produces against perfectly healthy workers.

    So ConnectTimeout joins PoolTimeout and the transport errors as
    inconclusive, and the quorum cap -- which the health loop has had all along
    -- is extended to the dispatch path, where 27 of 48 should never have been
    reachable in one run.
    """

    def test_connect_timeout_does_not_evict(self):
        b = _broker()
        assert not b._is_worker_fault(httpx.ConnectTimeout("timed out")), (
            "a connect timeout evicted live workers uniformly across four "
            "domains; that pattern indicts the broker"
        )

    def test_connect_error_still_evicts(self):
        """A refusal is the remote host answering. That is real evidence."""
        b = _broker()
        assert b._is_worker_fault(httpx.ConnectError("connection refused"))

    def test_the_dispatch_path_is_also_quorum_capped(self):
        """`evictable` existed but only the health loop used it."""
        b = _broker(48)
        removed = 0
        for i in range(48):
            wid = f"d{1 + i // 12}-worker-{i % 12}"
            if wid in b._workers:
                import asyncio
                if asyncio.run(b._evict_on_dispatch_failure(
                        wid, httpx.ConnectError("refused"))):
                    removed += 1
        assert removed <= 12, (
            f"the dispatch path removed {removed} of 48 workers; the health "
            f"loop caps a sweep at 25% and this path had no cap at all"
        )
