"""Absolute completion timestamps must survive into the CSV, and warm-up
tagging must work through the path production actually uses.

Two defects this pins:

1. `export_csv` recorded only DERIVED durations (`e2e_latency_ms`, `stage_*_ms`).
   The absolute `created` / `delivered` stamps the harness already collects were
   discarded, so no inter-completion point process could be reconstructed from
   the corpus -- which is the stated thesis of the 2026-ACD manuscript.

2. Warm-up tagging never tagged anything. `_warmup_pipeline_ids` is populated
   with the generator's `request.request_id` (generator.py:294) but rows are
   matched on the broker-minted `pipeline_id` (broker/base.py:561). The two are
   independent uuid4s; `request_id` appears nowhere in `src/broker/`. The
   intersection is empty by construction, so `warmup` was False on all
   4,587,636 rows of the authoritative snapshot.

   The pre-existing test (tests/test_csv_integration.py:325) passed throughout
   because it hand-assigned `_warmup_pipeline_ids = {"p0"}` -- an id that DOES
   match a pipeline_id -- and so exercised the tagging mechanism while stepping
   over the identity mismatch that was the actual defect. These tests drive the
   real population path instead.
"""
import asyncio
import csv
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.measurement.harness import MetricsCollector, TimestampRecord  # noqa: E402


def _collect(pipeline_id: str, created: float, delivered: float) -> list:
    return [
        TimestampRecord(pipeline_id=pipeline_id, stage_id="s0", event="created",
                        timestamp=created),
        TimestampRecord(pipeline_id=pipeline_id, stage_id="s0", event="stage_start",
                        timestamp=created + 0.01),
        TimestampRecord(pipeline_id=pipeline_id, stage_id="s0", event="stage_end",
                        timestamp=delivered - 0.01),
        TimestampRecord(pipeline_id=pipeline_id, stage_id="s0", event="delivered",
                        timestamp=delivered),
    ]


async def _write_csv(tmp_path, pipelines):
    collector = MetricsCollector()
    for pid, created, delivered in pipelines:
        for rec in _collect(pid, created, delivered):
            await collector.record(rec)
    out = str(tmp_path / "metrics.csv")
    await collector.export_csv(out)
    with open(out, newline="", encoding="utf-8") as f:
        return out, list(csv.DictReader(f))


def test_export_csv_retains_absolute_created_and_delivered_timestamps(tmp_path):
    t0 = 1_800_000_000.0
    _, rows = asyncio.run(_write_csv(tmp_path, [
        ("p0", t0 + 0.0, t0 + 1.5),
        ("p1", t0 + 0.2, t0 + 1.9),
    ]))
    assert len(rows) == 2
    for r in rows:
        assert "created_ts" in r and "delivered_ts" in r, (
            "absolute timestamps must be persisted, not only derived durations"
        )
        assert float(r["created_ts"]) > 0 and float(r["delivered_ts"]) > 0

    by_id = {r["pipeline_id"]: r for r in rows}
    assert float(by_id["p0"]["created_ts"]) == pytest.approx(t0, abs=1e-6)
    assert float(by_id["p0"]["delivered_ts"]) == pytest.approx(t0 + 1.5, abs=1e-6)


def test_persisted_timestamps_agree_with_the_derived_latency(tmp_path):
    """The new columns must be consistent with the column already trusted."""
    t0 = 1_800_000_000.0
    _, rows = asyncio.run(_write_csv(tmp_path, [("p0", t0, t0 + 2.25)]))
    r = rows[0]
    span_ms = (float(r["delivered_ts"]) - float(r["created_ts"])) * 1000.0
    assert span_ms == pytest.approx(float(r["e2e_latency_ms"]), rel=1e-9)


def test_completion_gaps_are_recoverable_and_ordered(tmp_path):
    """The point process the 2026-ACD thesis needs: ordered completion times."""
    t0 = 1_800_000_000.0
    _, rows = asyncio.run(_write_csv(tmp_path, [
        ("p0", t0 + 0.0, t0 + 1.0),
        ("p1", t0 + 0.2, t0 + 1.7),
        ("p2", t0 + 0.4, t0 + 2.9),
    ]))
    completions = sorted(float(r["delivered_ts"]) for r in rows)
    gaps = [b - a for a, b in zip(completions, completions[1:])]
    assert gaps == pytest.approx([0.7, 1.2], abs=1e-6)


def test_warmup_tagging_works_through_the_real_population_path(tmp_path):
    """Drive tagging the way the run loop does, not with hand-picked ids.

    The run loop adds `request.request_id` to the warm-up set; the CSV carries
    broker-minted `pipeline_id`s. A tagger that relies on those matching tags
    nothing.
    """
    from src.workload.generator import WorkloadConfig, WorkloadGenerator

    t0 = 1_800_000_000.0
    warmup_s = 10.0
    # Three created inside the warm-up window, two after it.
    pipelines = [
        ("bp-0", t0 + 0.0, t0 + 1.0),
        ("bp-1", t0 + 4.0, t0 + 5.0),
        ("bp-2", t0 + 9.5, t0 + 10.5),
        ("bp-3", t0 + 12.0, t0 + 13.0),
        ("bp-4", t0 + 20.0, t0 + 21.0),
    ]
    csv_path, _ = asyncio.run(_write_csv(tmp_path, pipelines))

    cfg = WorkloadConfig(arrival_rate=5.0, duration_s=30.0,
                         pipeline_mix={"cqi_prediction": 1.0},
                         broker_url="http://localhost:8000", warmup_s=warmup_s)
    gen = WorkloadGenerator(cfg)
    # Exactly what the run loop does: generator-side ids, never broker ids.
    gen._warmup_pipeline_ids = {"req-a", "req-b", "req-c"}
    gen._run_start = t0

    gen._tag_warmup_in_csv(csv_path)

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = {r["pipeline_id"]: r for r in csv.DictReader(f)}

    tagged = [pid for pid, r in rows.items() if r["warmup"] == "True"]
    assert tagged, (
        "no row was tagged as warm-up; tagging is matching generator-side "
        "request_ids against broker-minted pipeline_ids"
    )
    assert set(tagged) == {"bp-0", "bp-1", "bp-2"}, (
        f"wrong rows tagged: {sorted(tagged)}"
    )


def test_warmup_tagging_is_a_noop_when_warmup_is_disabled(tmp_path):
    from src.workload.generator import WorkloadConfig, WorkloadGenerator

    t0 = 1_800_000_000.0
    csv_path, _ = asyncio.run(_write_csv(tmp_path, [
        ("bp-0", t0, t0 + 1.0), ("bp-1", t0 + 5.0, t0 + 6.0),
    ]))
    gen = WorkloadGenerator(WorkloadConfig(
        arrival_rate=5.0, duration_s=30.0,
        pipeline_mix={"cqi_prediction": 1.0},
        broker_url="http://x", warmup_s=0.0))
    gen._run_start = t0
    gen._tag_warmup_in_csv(csv_path)
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert all(r["warmup"] == "False" for r in rows)
