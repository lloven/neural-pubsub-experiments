"""NPS_DIAG=1: per-epoch timing of one broker's control loop, ``diag-{domain}.jsonl`` (off unless asked for).

One line per epoch, written when the next tick opens: ``spans`` maps a name to [count, total ms, max ms] (named
phases of the tick, the clearing and the Export intake, and waits on the host's lock), ``loop_lag`` is [wakes over
LAG_MS late, the latest wake in ms] of a sampler on the event loop, and ``gc`` maps a collector generation to
[collections, total ms, max ms]. Durations are on ``time.perf_counter``, never the broker's clock.
"""
from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import threading
import time
from pathlib import Path

LAG_MS = 20.0


class Diag:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self._f = None
        self._lock = threading.Lock()  # the tick and host pools note from their own threads
        self._epoch, self._spans, self._lag, self._gc, self._gc_t0 = None, {}, [0, 0.0], {}, None
        gc.callbacks.append(self._on_gc)

    def open(self, epoch: int) -> None:
        """Start epoch ``epoch``'s line; the open one is written."""
        with self._lock:
            self._write()
            self._epoch, self._spans, self._lag, self._gc = epoch, {}, [0, 0.0], {}

    def note(self, name: str, seconds: float) -> None:
        with self._lock:
            n, total, top = self._spans.get(name, (0, 0.0, 0.0))
            ms = 1000 * seconds
            self._spans[name] = (n + 1, total + ms, max(top, ms))

    @contextlib.contextmanager
    def span(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.note(name, time.perf_counter() - t)

    async def sample_lag(self, period_s: float = 0.005) -> None:
        """How late the event loop wakes a sleeper: a blocked loop (a synchronous write, the GIL) shows here."""
        while True:
            t = time.perf_counter()
            await asyncio.sleep(period_s)
            ms = 1000 * (time.perf_counter() - t - period_s)
            with self._lock:
                self._lag[0] += ms > LAG_MS
                self._lag[1] = max(self._lag[1], ms)

    def _on_gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_t0 = time.perf_counter()
        elif self._gc_t0 is not None:
            ms, self._gc_t0 = 1000 * (time.perf_counter() - self._gc_t0), None
            n, total, top = self._gc.get(str(info["generation"]), (0, 0.0, 0.0))
            self._gc[str(info["generation"])] = (n + 1, total + ms, max(top, ms))

    def _write(self) -> None:
        if self._epoch is None:
            return
        if self._f is None:
            self._f = self.path.open("a")
        r = lambda v: [v[0], round(v[1], 3), round(v[2], 3)]
        self._f.write(json.dumps({"epoch": self._epoch, "spans": {k: r(v) for k, v in self._spans.items()},
                                  "loop_lag": [self._lag[0], round(self._lag[1], 3)],
                                  "gc": {k: r(v) for k, v in self._gc.items()}}) + "\n")
        self._f.flush()

    def close(self) -> None:
        with self._lock:
            self._write()
            self._epoch = None
        if self._on_gc in gc.callbacks:
            gc.callbacks.remove(self._on_gc)
        if self._f is not None:
            self._f.close()


class _NoDiag:
    def open(self, epoch: int) -> None:
        pass

    def note(self, name: str, seconds: float) -> None:
        pass

    def span(self, name: str):
        return contextlib.nullcontext()

    def close(self) -> None:
        pass


NODIAG = _NoDiag()
