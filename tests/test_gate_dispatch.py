"""G-e (12-PLAN, last bullet): the inference server's idle thread-time while a stage bound for its VM is ready at its
broker but not yet sent (dispatch lag), per VM and epoch, as a share of P* x Delta; the arm's mean dispatch lag per
stage; and the campaign's cross-arm rule (a baseline's mean lag at most twice the market arms' at the same load
and seed)."""

import pytest

from scripts.replay.gate_dispatch import cross_arm, g_e


def row(vm, ready, send, s0=None, s1=None, backend="endpoint"):
    return {"vm": vm, "backend": backend, "t_ready": ready, "t_send": send, "server_t0": s0, "server_t1": s1}


def test_idle_with_ready_stage_counts():
    rows = [row("vm1", 0.0, 0.0, 0.0, 0.2),     # busy [0, 0.2], no lag
            row("vm1", 0.1, 0.25, 0.25, 0.3),  # ready while busy: only [0.2, 0.25] counts
            row("vm1", 0.3, 0.5, 0.5, 0.6),    # ready on an idle server: [0.3, 0.5] counts
            row("vm1", 0.9, 1.1, 1.1, 1.2),    # lag across the epoch boundary: 0.1 s in each epoch
            row("vm2", 0.0, 0.0, 0.0, 1.0),    # P* = 2: one thread busy all epoch,
            row("vm2", 0.2, 0.4, 0.4, 0.5)]    # the free one idles 0.2 s while this one lags
    out = g_e(rows, {"vm1": 1, "vm2": 2}, epoch_t0=0.0, epoch_s=1.0)
    assert out["share"]["vm1"][0] == pytest.approx(0.05 + 0.2 + 0.1)
    assert out["share"]["vm1"][1] == pytest.approx(0.1)
    assert out["share"]["vm2"][0] == pytest.approx(0.2 / 2)
    assert out["mean_lag_s"] == pytest.approx((0 + 0.15 + 0.2 + 0.2 + 0 + 0.2) / 6)
    assert out["stages"] == 6
    assert out["max_share"] == pytest.approx(0.35)


def test_idle_with_no_ready_stage_does_not_count():
    rows = [row("vm1", 0.0, 0.0, 0.0, 0.2),
            row("vm1", 0.6, 0.6, 0.6, 0.7),            # idle gap [0.2, 0.6] with nothing ready
            row("vm1", 0.1, 0.15, 0.15, 0.3),          # ready while the one thread is busy
            row("vm1", 0.3, 0.5, backend="light")]     # a light stage never reaches the server
    out = g_e(rows, {"vm1": 1}, epoch_t0=0.0, epoch_s=1.0)
    assert out["share"]["vm1"] == {0: 0.0}
    assert out["max_share"] == 0.0
    assert out["stages"] == 3   # mean lag over the stages that reach the server
    assert out["mean_lag_s"] == pytest.approx(0.05 / 3)
    # warm-up epochs are excluded from the shares, not from the timeline
    assert g_e(rows, {"vm1": 1}, epoch_t0=0.0, epoch_s=1.0, k0=1)["share"]["vm1"] == {}


def test_cross_arm_rule():
    runs = [{"arm": "DEP", "load": 1.0, "seed": 11, "mean_lag_s": 0.001},
            {"arm": "EXA", "load": 1.0, "seed": 11, "mean_lag_s": 0.003},   # market reference: mean 0.002 s
            {"arm": "B1", "load": 1.0, "seed": 11, "mean_lag_s": 0.004},    # exactly twice: comparable
            {"arm": "RR", "load": 1.0, "seed": 11, "mean_lag_s": 0.0041},   # over twice: fix its dispatch first
            {"arm": "RR", "load": 1.0, "seed": 12, "mean_lag_s": 0.1},      # no market arm at this load and seed
            {"arm": "DEP", "load": 0.5, "seed": 11, "mean_lag_s": 0.002},
            {"arm": "RR", "load": 0.5, "seed": 11, "mean_lag_s": 0.001}]
    out = cross_arm(runs)
    assert out["checks"] == 3
    assert len(out["failures"]) == 1 and out["failures"][0].startswith("G-e RR load 1 seed 11")
    assert out["unpaired"] == [("RR", 1.0, 12)]
