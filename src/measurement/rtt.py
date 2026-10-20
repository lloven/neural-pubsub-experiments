"""Measured RTT per peer (G-7): EWMA and the minimum over the last k probes.

Placement and admission read ``min_k`` only: the windowed minimum tracks the
propagation delay, while the EWMA also carries queueing from load. The EWMA
is logged and exported as context.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Iterable


class RttTable:
    def __init__(self, k: int = 5, alpha: float = 0.2) -> None:
        if k < 1 or not 0 < alpha <= 1:
            raise ValueError(f"need k >= 1 and 0 < alpha <= 1, got k={k}, alpha={alpha}")
        self.k, self.alpha = k, alpha
        self._win: dict[str, deque] = {}
        self._ewma: dict[str, float] = {}
        self._n: dict[str, int] = {}

    def observe(self, peer: str, ms: float) -> None:
        if not ms >= 0:
            raise ValueError(f"RTT must be non-negative, got {ms}")
        self._win.setdefault(peer, deque(maxlen=self.k)).append(ms)
        self._n[peer] = self._n.get(peer, 0) + 1
        e = self._ewma.get(peer)
        self._ewma[peer] = ms if e is None else self.alpha * ms + (1 - self.alpha) * e

    def min_k(self, peer: str) -> float:
        """Minimum of the last k probes; inf for an unprobed peer, so no route crosses it."""
        w = self._win.get(peer)
        return min(w) if w else math.inf

    def ewma(self, peer: str) -> float | None:
        return self._ewma.get(peer)

    def probes(self, peer: str) -> int:
        """Probes observed for ``peer`` since start (not only the window)."""
        return self._n.get(peer, 0)

    def path_min_ms(self, peers: Iterable[str]) -> float:
        """RTT of a route: sum of min_k over the peers it crosses (none for a same-domain route)."""
        return sum(self.min_k(p) for p in peers)

    def meets_deadline(self, critical_path_ms: float, peers: Iterable[str], deadline_ms: float) -> bool:
        return critical_path_ms + self.path_min_ms(peers) <= deadline_ms

    def snapshot(self) -> tuple[dict[str, float], dict[str, float]]:
        """(rtt_min_ms, rtt_ewma_ms) for the Export message and the epoch log."""
        peers = sorted(self._win)
        return {p: self.min_k(p) for p in peers}, {p: self._ewma[p] for p in peers}

    def to_json(self) -> dict:
        """The ``GET /rtt`` body: per probed peer min_k, EWMA and probe count (C-S5 WAN check)."""
        return {"k": self.k, "alpha": self.alpha,
                "peers": {p: {"min_k_ms": self.min_k(p), "ewma_ms": self._ewma[p], "probes": self._n[p]}
                          for p in sorted(self._win)}}
