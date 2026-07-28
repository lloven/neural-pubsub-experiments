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


def is_worker_fault(exc: BaseException) -> bool:
    """Whether a failed probe is evidence about the WORKER.

    A pool timeout means this broker could not obtain a connection from its own
    pool. That is a statement about the broker's resources, not the worker's
    liveness, but it arrives through the same ``except`` clause as a refused
    connection. Because every probe in a sweep shares one pool, exhaustion
    makes them fail together -- perfectly correlated across exactly the
    population the check is supposed to discriminate within.
    """
    return not isinstance(exc, httpx.PoolTimeout)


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
