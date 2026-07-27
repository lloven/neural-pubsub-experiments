"""Round-robin's rotation order must not correlate with worker properties.

`_rebuild_cycle` rotates over `sorted(worker_ids)`. Ids are `{domain}-worker-{n}`
and a domain is a physical host, so the sorted order groups every worker of a
host together. When the number of stages in a pipeline divides the fleet size,
each pipeline therefore draws one contiguous, single-host block: every stage of
a given pipeline lands on the same host class, and none is mixed.

That turns a per-stage spread into a per-pipeline all-or-nothing outcome. On a
fleet where hosts differ in speed, the resulting latency distribution is
two-point rather than unimodal, and its median is decided by which side of an
exact 50/50 split the sample happens to fall on -- in a measured corpus, by 7
pipelines in 21,101.

The rotation order is a free implementation choice, not a specified behaviour,
so this adds an option to interleave it and leaves the default exactly as it
was. Nothing already published moves.
"""

from __future__ import annotations

import pytest

from src.broker.models import WorkerInfo


def _fleet(hosts: int = 4, per_host: int = 12) -> dict[str, WorkerInfo]:
    """A fleet laid out as the deployment lays it out: blocked by host."""
    return {
        f"d{h}-worker-{i}": WorkerInfo(
            node_id=f"d{h}-worker-{i}", domain_id=f"d{h}", slice_id="flat",
            capacity=1.0, url=f"http://d{h}:{8081 + i}",
        )
        for h in range(1, hosts + 1)
        for i in range(per_host)
    }


def _draw(broker, n: int) -> list[str]:
    return [next(broker._worker_cycle) for _ in range(n)]


def _make(order: str | None, monkeypatch):
    if order is None:
        monkeypatch.delenv("RR_KEY_ORDER", raising=False)
    else:
        monkeypatch.setenv("RR_KEY_ORDER", order)
    from src.broker.static_broker import StaticBroker
    b = StaticBroker.__new__(StaticBroker)
    b._workers = _fleet()
    b._slice_cycles = {}
    b._worker_cycle = None
    b._rebuild_cycle()
    return b


# Hosts d1,d2 are one speed class and d3,d4 the other, matching the deployment.
# What matters is not whether a pipeline spans two HOSTS but whether it spans
# two SPEED CLASSES: a block of d1 and d2 workers is still uniformly slow.
_CLASS = {"d1": "slow", "d2": "slow", "d3": "fast", "d4": "fast"}


def _classes_of_each_pipeline(draws: list[str], stages: int) -> list[set[str]]:
    return [{_CLASS[w.split("-")[0]] for w in draws[i:i + stages]}
            for i in range(0, len(draws) - stages + 1, stages)]


class TestDefaultIsUnchanged:
    """Every existing result was produced by the sorted order; it must stay."""

    def test_default_order_is_sorted(self, monkeypatch):
        b = _make(None, monkeypatch)
        assert _draw(b, 48) == sorted(_fleet())

    def test_default_reproduces_the_single_speed_class_block(self, monkeypatch):
        """The characterised behaviour, pinned so a change is deliberate."""
        b = _make(None, monkeypatch)
        pipelines = _classes_of_each_pipeline(_draw(b, 48 * 4), stages=8)
        mixed = sum(1 for p in pipelines if len(p) > 1)
        assert mixed == 0, (
            "with 8 stages over 48 workers the sorted order gives every "
            f"pipeline a single-speed-class block; got {mixed} mixed"
        )


class TestInterleavedOrder:

    def test_interleaved_breaks_the_speed_class_block(self, monkeypatch):
        b = _make("interleaved", monkeypatch)
        pipelines = _classes_of_each_pipeline(_draw(b, 48 * 4), stages=8)
        mixed = sum(1 for p in pipelines if len(p) > 1)
        assert mixed == len(pipelines), (
            f"only {mixed} of {len(pipelines)} pipelines span both speed "
            f"classes; interleaving must break the block entirely"
        )

    def test_interleaved_still_visits_every_worker_equally(self, monkeypatch):
        """Interleaving may reorder the rotation; it may not unbalance it."""
        b = _make("interleaved", monkeypatch)
        from collections import Counter
        counts = Counter(_draw(b, 48 * 10))
        assert len(counts) == 48
        assert set(counts.values()) == {10}, (
            f"rotation is no longer uniform: {sorted(set(counts.values()))}"
        )

    def test_interleaved_is_deterministic(self, monkeypatch):
        """A campaign must be reproducible from its seed and config alone."""
        a = _draw(_make("interleaved", monkeypatch), 48)
        b = _draw(_make("interleaved", monkeypatch), 48)
        assert a == b

    def test_unknown_order_is_rejected(self, monkeypatch):
        """A typo must not silently fall back to the pathological default."""
        with pytest.raises(ValueError):
            _make("shuffled-ish", monkeypatch)
