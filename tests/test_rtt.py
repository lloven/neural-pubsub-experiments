"""V4 (G-7): RttTable keeps EWMA and min over the last k probes; admission reads min_k only."""

import math

import pytest

from src.measurement.rtt import RttTable


def test_min_over_last_k_and_ewma():
    t = RttTable(k=3, alpha=0.5)
    assert t.min_k("C") == math.inf and t.ewma("C") is None  # unprobed peer: no route through it
    for ms in (10.0, 20.0, 30.0):
        t.observe("C", ms)
    assert t.min_k("C") == 10.0
    assert t.ewma("C") == pytest.approx(0.25 * 10 + 0.25 * 20 + 0.5 * 30)  # seeded by the first probe
    t.observe("C", 40.0)  # 10 leaves the window
    assert t.min_k("C") == 20.0
    with pytest.raises(ValueError):
        t.observe("C", -1.0)


def test_placement_uses_min_rtt_not_loaded_ewma():
    """A loaded link (queueing on recent probes) raises the EWMA but not the windowed minimum."""
    t = RttTable(k=5, alpha=0.3)
    for ms in (12.0, 95.0, 110.0, 90.0, 105.0):
        t.observe("C", ms)
    critical_path_ms, deadline_ms = 400.0, 420.0
    assert critical_path_ms + t.ewma("C") > deadline_ms  # an EWMA rule would drop the route
    assert t.path_min_ms(["C"]) == 12.0
    assert t.meets_deadline(critical_path_ms, ["C"], deadline_ms)
    assert t.path_min_ms([]) == 0.0  # same-domain route: no hop


def test_snapshot_for_export_and_log():
    t = RttTable(k=2, alpha=1.0)
    t.observe("E2", 5.0)
    t.observe("C", 7.0)
    t.observe("C", 9.0)
    assert t.snapshot() == ({"C": 7.0, "E2": 5.0}, {"C": 9.0, "E2": 5.0})
