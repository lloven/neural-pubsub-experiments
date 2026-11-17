"""NPS_DIAG: per-epoch timing of a broker's control loop (diag-{domain}.jsonl), off unless asked for."""
import asyncio
import gc
import json
import time

from src.broker.diag import NODIAG, Diag
from tests.federation_http import Fed


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_spans_and_notes_are_counted_per_epoch_and_flushed_at_the_next_tick(tmp_path):
    d = Diag(tmp_path / "diag-E1.jsonl")
    d.open(3)
    with d.span("tick_compute"):
        time.sleep(0.02)
    d.note("export_in_queue", 0.004)
    d.note("export_in_queue", 0.010)
    d.open(4)  # epoch 3's line is written when epoch 4 opens
    d.close()
    [a, b] = _lines(tmp_path / "diag-E1.jsonl")
    assert a["epoch"] == 3 and b["epoch"] == 4
    n, total, top = a["spans"]["tick_compute"]
    assert n == 1 and 15 <= top <= total < 200
    assert a["spans"]["export_in_queue"] == [2, 14.0, 10.0]
    assert b["spans"] == {}


def test_the_lag_sampler_sees_a_blocked_loop(tmp_path):
    d = Diag(tmp_path / "diag-C1.jsonl")
    d.open(0)

    async def go():
        task = asyncio.get_running_loop().create_task(d.sample_lag(0.005))
        await asyncio.sleep(0.03)
        time.sleep(0.08)  # the loop held, as by a synchronous write
        await asyncio.sleep(0.03)
        task.cancel()

    asyncio.run(go())
    d.close()
    [a] = _lines(tmp_path / "diag-C1.jsonl")
    over, top = a["loop_lag"]
    assert over >= 1 and top >= 60


def test_gc_pauses_are_counted_by_generation(tmp_path):
    d = Diag(tmp_path / "diag-C1.jsonl")
    d.open(0)
    gc.collect()
    d.close()
    [a] = _lines(tmp_path / "diag-C1.jsonl")
    assert a["gc"]["2"][0] >= 1
    assert d not in [getattr(c, "__self__", None) for c in gc.callbacks]  # close unhooks it


def test_nodiag_does_nothing():
    NODIAG.open(1)
    with NODIAG.span("x"):
        pass
    NODIAG.note("x", 1.0)
    NODIAG.close()


def _phases(tmp_path, **kw):
    async def go():
        fed = Fed(tmp_path, workers=(), **kw)
        await fed.start()
        await fed.tick(0)
        fed.clock.t += 1.0
        await fed.tick(1)
        await fed.close()

    asyncio.run(go())


def test_a_diag_broker_logs_its_tick_phases_and_export_intake(tmp_path):
    _phases(tmp_path, diag=True)
    lines = {x["epoch"]: x for x in _lines(tmp_path / "diag-E1.jsonl")}
    spans = lines[0]["spans"]
    for k in ("tick_compute", "tick_pickup", "close_write", "tick_to_push", "export_in_queue", "lock_wait"):
        assert k in spans, k


def test_without_diag_no_diag_file(tmp_path):
    _phases(tmp_path)
    assert not list(tmp_path.glob("diag-*.jsonl"))
