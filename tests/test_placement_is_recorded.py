"""The CSV must record WHERE each stage ran, not only how long it took.

The heterogeneity campaign's primary estimand is `phi`, the fraction of stage
assignments landing on slow-tier workers. Its registered definition is over
ASSIGNMENTS. With no worker id in the results, every downstream analysis has had
to infer the tier from the stage's measured duration -- classifying each column
against its own minimum and assuming the two speed classes separate cleanly.

That inference is not the registered quantity, and it fails exactly where it
matters: under contention a fast worker's slow stage and a slow worker's fast
stage overlap, and in a cell where one class never appears the classifier
silently labels everything as the other. No analysis change can fix it, because
the information is not in the file.

The harness already knows the answer -- `PipelineTrace.placement` maps stage_id
to node_id and is populated on every dispatch. It simply was not written out.
"""

from __future__ import annotations

import asyncio
import csv
import tempfile
from pathlib import Path

from src.measurement.harness import MetricsCollector, TimestampRecord


def _one_pipeline(mc: MetricsCollector, pid: str, node_of: dict[str, str]) -> None:
    async def go():
        await mc.record(TimestampRecord(pipeline_id=pid, stage_id="",
                                        event="created", timestamp=1000.0,
                                        metadata={"pipeline_type": "cqi_chain"}))
        t = 1000.0
        for sid, node in node_of.items():
            for ev, ts in (("dispatched", t), ("stage_start", t), ("stage_end", t + 0.1)):
                await mc.record(TimestampRecord(pipeline_id=pid, stage_id=sid,
                                                event=ev, timestamp=ts, node_id=node))
            t += 0.2
        await mc.record(TimestampRecord(pipeline_id=pid, stage_id="",
                                        event="delivered", timestamp=t))
        await mc.complete_pipeline(pid, success=True)
    asyncio.run(go())


def test_every_stage_column_has_a_worker_column_beside_it():
    mc = MetricsCollector()
    nodes = {"du_raw_cqi": "d1-worker-3", "smo_report": "d4-worker-7"}
    _one_pipeline(mc, "p1", nodes)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.csv"
        asyncio.run(mc.export_csv(str(out)))
        rows = list(csv.DictReader(out.open()))

    assert rows, "no rows exported"
    row = rows[0]
    for sid, node in nodes.items():
        col = f"worker_{sid}"
        assert col in row, (
            f"no {col} column; phi must be computed from assignments, not "
            f"inferred from durations"
        )
        assert row[col] == node, f"{col} recorded {row[col]!r}, expected {node!r}"


def test_phi_is_computable_from_the_csv_alone():
    """The whole point: the tier fraction without touching a latency."""
    mc = MetricsCollector()
    # 3 stages on the slow tier (d1/d2 = edge), 1 on the fast tier (d3/d4).
    _one_pipeline(mc, "p1", {"a": "d1-worker-0", "b": "d2-worker-1",
                             "c": "d1-worker-5", "d": "d3-worker-2"})
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.csv"
        asyncio.run(mc.export_csv(str(out)))
        row = next(iter(csv.DictReader(out.open())))

    workers = [v for k, v in row.items() if k.startswith("worker_") and v]
    slow = [w for w in workers if w.split("-")[0] in {"d1", "d2"}]
    assert len(workers) == 4
    assert len(slow) / len(workers) == 0.75
