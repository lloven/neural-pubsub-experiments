"""Epoch clock (F-13): one EPOCH_T0 from the runner, k = floor((t - t0) / Delta) at every broker.

Delta defaults to the configured 1.5 s (deploy/tuned.yaml epoch_s) and comes from $EPOCH_S. Broker clocks are
NTP-synchronised; the run manifest records each host's clock offset at run
start and end (chronyc, else timedatectl), read through an injectable runner.
"""

from __future__ import annotations

import math
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Mapping

DEFAULT_EPOCH_S = 1.5
EPOCH_SKEW = "epoch_skew"


@dataclass(frozen=True)
class EpochClock:
    t0: float
    delta_s: float = DEFAULT_EPOCH_S

    def __post_init__(self):
        if not self.delta_s > 0:
            raise ValueError(f"epoch length must be positive, got {self.delta_s}")

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "EpochClock":
        """EPOCH_T0 is required (the runner's shared origin); EPOCH_S defaults to DEFAULT_EPOCH_S."""
        return cls(t0=float(env["EPOCH_T0"]), delta_s=float(env.get("EPOCH_S", DEFAULT_EPOCH_S)))

    def index(self, t: float) -> int:
        return math.floor((t - self.t0) / self.delta_s)

    def start(self, k: int) -> float:
        return self.t0 + k * self.delta_s

    def now_index(self, now: Callable[[], float] = time.time) -> int:
        return self.index(now())

    def tag_reason(self, tag: int, t: float) -> str | None:
        """A host refuses a Reserve whose epoch tag is not its current epoch."""
        return None if tag == self.index(t) else EPOCH_SKEW


_CHRONY_SYS = re.compile(r"System time\s*:\s*([0-9.eE+-]+) seconds (slow|fast)")
_CHRONY_LEAP = re.compile(r"Leap status\s*:\s*(.+)")


def read_clock_offset(run=subprocess.run) -> dict:
    """Local clock minus NTP time in seconds (negative = behind), or None when unknown."""
    try:
        out = run(["chronyc", "tracking"], capture_output=True, text=True, timeout=5, check=True).stdout
        m = _CHRONY_SYS.search(out)
        if m:
            off = float(m.group(1)) * (-1 if m.group(2) == "slow" else 1)
            leap = _CHRONY_LEAP.search(out)
            return {"source": "chronyc", "offset_s": off, "leap_status": leap.group(1).strip() if leap else None}
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        out = run(["timedatectl", "show", "-p", "NTPSynchronized"], capture_output=True, text=True,
                  timeout=5, check=True).stdout
        return {"source": "timedatectl", "offset_s": None, "ntp_synchronized": "NTPSynchronized=yes" in out}
    except (OSError, subprocess.SubprocessError):
        return {"source": None, "offset_s": None}


def record_run_clock(manifest: dict, phase: str, clock: EpochClock, reader: Callable[[], dict] = read_clock_offset,
                     now: Callable[[], float] = time.time, *, host: str) -> dict:
    """Write EPOCH_T0, Delta and ``host``'s clock offset at this phase ("start" or "end") into the manifest, as
    ``clock_offsets[host][phase]``."""
    if phase not in ("start", "end"):
        raise ValueError(f"phase must be start or end, got {phase!r}")
    manifest["epoch_t0"] = clock.t0
    manifest["epoch_s"] = clock.delta_s
    manifest.setdefault("clock_offsets", {}).setdefault(host, {})[phase] = {**reader(), "t": now()}
    return manifest
