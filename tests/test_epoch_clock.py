"""V4 (F-13): one EPOCH_T0, floor rule, Delta from a flag, clock offsets in the manifest."""

import math
import subprocess

import pytest

from src.measurement import epoch_clock
from src.measurement.epoch_clock import EpochClock

T0 = 1_790_000_000.0


def test_epoch_index_floor_rule():
    c = EpochClock(t0=T0, delta_s=2.0)
    assert c.index(T0) == 0
    assert c.index(T0 + 1.999) == 0
    assert c.index(T0 + 2.0) == 1  # a boundary belongs to the epoch it starts
    assert c.index(T0 + 5.0) == 2
    assert c.index(T0 - 0.001) == -1  # floor, not truncation
    assert c.start(3) == T0 + 6.0
    assert c.index(c.start(7)) == 7


def test_delta_default_and_flag():
    assert epoch_clock.DEFAULT_EPOCH_S == 1.5  # the configured Delta
    c = EpochClock.from_env({"EPOCH_T0": str(T0)})
    assert (c.t0, c.delta_s) == (T0, 1.5)
    assert EpochClock.from_env({"EPOCH_T0": str(T0), "EPOCH_S": "1.5"}).delta_s == 1.5
    with pytest.raises(ValueError):
        EpochClock(t0=T0, delta_s=0.0)


def test_from_env_requires_shared_t0():
    """Every broker reads the runner's EPOCH_T0; a missing one is a deployment error, not 0."""
    with pytest.raises(KeyError):
        EpochClock.from_env({})


def test_two_brokers_50ms_offset_same_partition():
    """Delta = 2 s, clocks 50 ms apart: every event more than 50 ms from a boundary gets one index."""
    a = EpochClock(t0=T0, delta_s=2.0)
    for i in range(4000):
        t = T0 + i * 0.0137  # true time
        phase = (t - T0) % 2.0
        if min(phase, 2.0 - phase) <= 0.05:
            continue
        assert a.index(t + 0.025) == a.index(t - 0.025)


def test_reserve_with_stale_tag_refused_epoch_skew():
    c = EpochClock(t0=T0, delta_s=2.0)
    now = T0 + 9.0  # epoch 4
    assert c.tag_reason(4, now) is None
    assert c.tag_reason(3, now) == "epoch_skew"
    assert c.tag_reason(5, now) == "epoch_skew"


CHRONY = """Reference ID    : C0A80001 (192.168.0.1)
Stratum         : 3
System time     : 0.000431203 seconds slow of NTP time
Last offset     : -0.000012000 seconds
RMS offset      : 0.000100000 seconds
Leap status     : Normal
"""


def _fake_run(outputs):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd[0])
        out = outputs.get(cmd[0])
        if out is None:
            raise FileNotFoundError(cmd[0])
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    return run, calls


def test_chrony_offset_parsed_with_sign():
    run, _ = _fake_run({"chronyc": CHRONY})
    off = epoch_clock.read_clock_offset(run=run)
    assert off["source"] == "chronyc"
    assert math.isclose(off["offset_s"], -0.000431203)  # slow of NTP = local behind
    assert off["leap_status"] == "Normal"
    fast = CHRONY.replace("slow", "fast")
    run, _ = _fake_run({"chronyc": fast})
    assert math.isclose(epoch_clock.read_clock_offset(run=run)["offset_s"], 0.000431203)


def test_timedatectl_fallback_and_unavailable():
    run, calls = _fake_run({"timedatectl": "NTPSynchronized=yes\n"})
    off = epoch_clock.read_clock_offset(run=run)
    assert calls == ["chronyc", "timedatectl"]
    assert off == {"source": "timedatectl", "offset_s": None, "ntp_synchronized": True}
    run, _ = _fake_run({})
    assert epoch_clock.read_clock_offset(run=run) == {"source": None, "offset_s": None}


def test_offsets_recorded_at_start_and_end():
    readings = iter([{"source": "fake", "offset_s": 0.001}, {"source": "fake", "offset_s": -0.002}])
    times = iter([T0 - 5.0, T0 + 600.0])
    manifest = {"run_id": "r1"}
    c = EpochClock(t0=T0, delta_s=2.0)
    epoch_clock.record_run_clock(manifest, "start", c, reader=lambda: next(readings), now=lambda: next(times),
                                 host="vm1")
    epoch_clock.record_run_clock(manifest, "end", c, reader=lambda: next(readings), now=lambda: next(times),
                                 host="vm1")
    assert manifest["epoch_t0"] == T0 and manifest["epoch_s"] == 2.0
    assert manifest["clock_offsets"]["vm1"]["start"] == {"source": "fake", "offset_s": 0.001, "t": T0 - 5.0}
    assert manifest["clock_offsets"]["vm1"]["end"] == {"source": "fake", "offset_s": -0.002, "t": T0 + 600.0}
    with pytest.raises(ValueError):
        epoch_clock.record_run_clock(manifest, "middle", c, reader=dict, host="vm1")
