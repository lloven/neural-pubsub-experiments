"""Worker capacity in thread-seconds per epoch.

The inference server runs at most P concurrent model calls; one epoch of
length epoch_s therefore offers C_v = P x epoch_s thread-seconds. A stage's
demand is its measured service time for its stage type (``ServiceEwma``).
"""

from __future__ import annotations

import asyncio
from typing import Optional


class ServerSlots:
    """At most ``p`` concurrent model calls (``async with slots: ...``)."""

    def __init__(self, p: int) -> None:
        if p < 1:
            raise ValueError(f"server slots P must be >= 1, got {p}")
        self.p = p
        self.in_use = 0
        self._sem = asyncio.Semaphore(p)

    async def __aenter__(self) -> "ServerSlots":
        await self._sem.acquire()
        self.in_use += 1
        return self

    async def __aexit__(self, *exc) -> None:
        self.in_use -= 1
        self._sem.release()


class EpochWorkAccount:
    """Thread-seconds admitted and realised within one epoch (a meter and a guard).

    ``admit`` charges a stage's expected service time against the epoch's
    residual and refuses it if it does not fit; ``record`` books the realised
    time as busy time (gate G-a). ``start_epoch`` resets both. Committed work
    that spans epochs is carried by the broker's ledger O_v
    (``src.market.export.CommittedWork``), which the export reads at the tick.
    """

    def __init__(self, capacity_thread_s: float) -> None:
        self.capacity_thread_s = capacity_thread_s
        self.busy_s = 0.0
        self.idle_queued_s = 0.0  # G-d: thread-seconds idle while a call waited for a thread
        self._charged_s = 0.0

    @property
    def residual_s(self) -> float:
        return self.capacity_thread_s - self._charged_s

    def admit(self, expected_service_s: float) -> bool:
        if expected_service_s > self.residual_s + 1e-12:
            return False
        self._charged_s += expected_service_s
        return True

    def record(self, actual_service_s: float, *, expected_service_s: float) -> None:
        self.busy_s += actual_service_s

    def start_epoch(self) -> None:
        self.busy_s = 0.0
        self._charged_s = 0.0


class ServiceEwma:
    """Exponentially weighted service time in seconds, per stage type."""

    def __init__(self, alpha: float = 0.2) -> None:
        self.alpha = alpha
        self._s: dict[str, float] = {}

    def update(self, stage_type: str, service_s: float) -> None:
        prev = self._s.get(stage_type)
        self._s[stage_type] = service_s if prev is None else (
            prev + self.alpha * (service_s - prev))

    def get(self, stage_type: str) -> Optional[float]:
        return self._s.get(stage_type)

    def as_dict(self) -> dict[str, float]:
        return dict(self._s)
