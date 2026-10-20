"""A broker that silently ran the wrong transport is the worst outcome here.

The campaign's failure mode, four times over, has been a well-formed corpus
describing work that did not happen the way it appears: kill targets that
matched nothing, an eviction rule that removed live workers, a run counted
without output, a census made of two runs.

Selecting Kafka has exactly that shape available. If `TRANSPORT` fails to reach
the container, the broker falls back to its `http` default and produces a
complete, plausible corpus of the wrong experiment. Nothing downstream could
tell the difference -- the CSV schema is identical.

So the deployment declares what it requires, and the broker refuses to start if
it did not get it.
"""

from __future__ import annotations

import pytest

from src.broker.transport_guard import assert_transport


class TestRequiredTransportIsEnforced:

    def test_mismatch_raises(self):
        with pytest.raises(RuntimeError) as exc:
            assert_transport(actual="http", required="kafka")
        assert "kafka" in str(exc.value) and "http" in str(exc.value)

    def test_match_passes(self):
        assert_transport(actual="kafka", required="kafka")

    def test_no_requirement_is_permissive(self):
        """Existing HTTP deployments declare nothing and must keep working."""
        assert_transport(actual="http", required=None)
        assert_transport(actual="http", required="")

    def test_the_error_names_both_sides(self):
        """A guard that says only 'wrong transport' costs a debugging cycle."""
        with pytest.raises(RuntimeError) as exc:
            assert_transport(actual="http", required="kafka")
        msg = str(exc.value)
        assert "required" in msg.lower() and "actual" in msg.lower()


class TestProducerMustExistForKafka:
    """Selecting Kafka without a live producer fails every dispatch."""

    def test_kafka_without_producer_raises(self):
        from src.broker.transport_guard import assert_producer_ready
        with pytest.raises(RuntimeError):
            assert_producer_ready(transport="kafka", producer=None)

    def test_kafka_with_producer_passes(self):
        from src.broker.transport_guard import assert_producer_ready
        assert_producer_ready(transport="kafka", producer=object())

    def test_http_needs_no_producer(self):
        from src.broker.transport_guard import assert_producer_ready
        assert_producer_ready(transport="http", producer=None)
