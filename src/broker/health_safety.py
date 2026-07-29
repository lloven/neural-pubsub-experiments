"""Safety rules shared by every broker's health-check loop.

Module-level rather than a base-class method because the two brokers do not
share a base class -- NeuralBroker is standalone -- and adding one now would be
a large refactor of a published platform for no benefit. These are pure
functions; both loops call them.

The rules exist because a health check evicted an entire 48-worker fleet and
ended a campaign's runs at 30% of their measurement window. Two independent
mistakes combined:

* every probe failure was treated as evidence about the worker, including
  failures that happened because the BROKER ran out of connections; and
* the eviction that followed had no cap, so one correlated sweep removed
  everything.
"""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

#: Never evict more than this fraction of the fleet in a single sweep.
EVICTION_QUORUM_FRACTION = 0.25


#: Failures that are positive evidence the worker is unreachable or rejecting.
#: An ALLOWLIST, deliberately. The first version of this predicate was
#: ``not isinstance(exc, httpx.PoolTimeout)`` -- a blocklist, which evicts on any
#: failure nobody has thought to exclude yet, and which duly evicted live workers
#: on ``ReadError`` and ``RemoteProtocolError`` while no worker process ever died
#: (0 container restarts across four hosts for an entire campaign). A blocklist
#: grows forever; an allowlist is bounded by what actually counts as evidence.
WORKER_FAULTS: tuple[type[BaseException], ...] = (
    httpx.ConnectError,        # refused / no route -- the remote ANSWERED
    httpx.HTTPStatusError,     # it answered, and the answer was an error
)

#: Deliberately NOT in the list above, and each for the same reason: they can be
#: produced by a saturated broker against perfectly healthy workers.
#:
#:   PoolTimeout       -- our own pool ran dry
#:   ReadError         -- a connection broke mid-response
#:   RemoteProtocolError, WriteError
#:   ConnectTimeout    -- our clock ran out. A REFUSAL is the remote host
#:                        answering "nothing is listening"; a TIMEOUT is only
#:                        the absence of an answer in time. At lambda=10 one run
#:                        evicted 27 of 48 workers on ConnectTimeout, spread
#:                        7/7/7/6 across four independent hosts -- a genuine
#:                        worker fault does not distribute itself uniformly.


def is_worker_fault(exc: BaseException) -> bool:
    """Whether a failed request is evidence about the WORKER, not the transport.

    Two failure classes reach this through the same ``except`` clause and neither
    says anything about worker liveness:

    * **Pool exhaustion.** A pool timeout means this broker could not obtain a
      connection from its own pool -- a statement about the broker's resources.
      Every probe in a sweep shares one pool, so exhaustion makes them fail
      together, perfectly correlated across exactly the population the check is
      supposed to discriminate within.

    * **A broken connection mid-request.** ``ReadError`` and
      ``RemoteProtocolError`` are what a recycled or reset keepalive looks like,
      and ``/execute`` is the request most exposed to one: it does not return
      until the whole downstream chain completes, seconds later.

    Deciding that a worker is actually gone is the health check's job. It probes
    with a short request, where these races do not arise, and it requires
    consecutive failures before acting.
    """
    return isinstance(exc, WORKER_FAULTS)


def evictable(proposed: list[str], total: int) -> list[str]:
    """Cap how much of the fleet a single sweep may remove.

    A health check exists to find the minority that is broken. When it
    concludes the whole fleet is broken, the likelier explanation is the
    checker -- and acting on that conclusion is unrecoverable, because the
    broker is then left with nothing to place work on.
    """
    if total <= 0 or not proposed:
        return list(proposed)
    cap = max(1, int(total * EVICTION_QUORUM_FRACTION))
    if len(proposed) <= cap:
        return list(proposed)
    logger.error(
        "Health check proposed evicting %d of %d workers; capping at %d. "
        "A fleet-wide probe failure indicts the broker, not the fleet.",
        len(proposed), total, cap,
    )
    return list(proposed)[:cap]


def dispatch_floor(peak_fleet: int) -> int:
    """Fewest workers the DISPATCH path may leave behind.

    The health check caps a single sweep at 25% of the fleet. The dispatch path
    has no sweep -- it removes one worker per failed dispatch -- so the same
    intent has to be expressed as a floor on what remains rather than a limit
    per action. Without it the path removed 27 of 48 one at a time.

    Deciding a worker is genuinely gone remains the health check's job: it
    probes with a short request, requires consecutive failures, and is quorum
    capped. This floor only stops the dispatch path from doing that job badly.
    """
    return int(peak_fleet * (1.0 - EVICTION_QUORUM_FRACTION))


def evict_for_dispatch_failure(workers: dict, node_id: str,
                               exc: BaseException,
                               peak_fleet: int | None = None) -> bool:
    """Apply the same rule at the *dispatch* failure site. Returns True if removed.

    The health-check loop is not the only path that deletes a worker: a failed
    dispatch evicts one too, and that path was written before ``is_worker_fault``
    existed. It therefore treated a ``PoolTimeout`` -- the broker's own pool
    running dry -- as proof the worker was gone.

    Removing a worker is not a 1/48 capacity change. It rebuilds the round-robin
    rotation, and when the pipeline's stage count divides the fleet size the
    rotation is what makes every pipeline land on a single speed class. Going
    from 48 workers to 47 takes the fraction of tier-straddling pipelines from
    0.000 to 0.298. A campaign measuring that distribution is measuring
    something different from the moment this fires, which is why it logs at
    WARNING even when the eviction is correct: a silent change of denominator is
    worse than a wrong one.
    """
    if node_id not in workers:
        return False
    # Quorum cap, same rule the health loop has always applied. `evictable`
    # existed and only the health path used it, so the dispatch path could
    # remove the fleet one worker at a time -- 27 of 48 in a single run.
    floor = dispatch_floor(peak_fleet if peak_fleet else len(workers))
    if len(workers) <= floor:
        logger.error(
            "Refusing to evict '%s': %d workers remain and the dispatch path "
            "may not take the fleet below %d. A correlated failure indicts the "
            "broker; the health check owns liveness decisions.",
            node_id, len(workers), floor,
        )
        return False
    if not is_worker_fault(exc):
        logger.warning(
            "Dispatch to worker '%s' failed with %s, which is a broker-side "
            "resource failure and not evidence about the worker. Keeping it "
            "registered; fleet stays at %d.",
            node_id, type(exc).__name__, len(workers),
        )
        return False
    del workers[node_id]
    logger.warning(
        "Evicted worker '%s' after a dispatch failure (%s). Fleet is now %d. "
        "The placement rotation has been rebuilt: any run in progress is no "
        "longer measuring the fleet it started with.",
        node_id, type(exc).__name__, len(workers),
    )
    return True
