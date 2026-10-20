"""The broker uvicorn serves must be the one the deployment configured.

`python -m src.broker.static_broker` resolves TRANSPORT at module scope, builds
`_broker` with it, validates it against REQUIRE_TRANSPORT -- and then `main()`
constructs a SECOND StaticBroker, passing no transport at all, and serves that
one. So a deployment could declare Kafka, deliver the env var, pass the guard,
and run HTTP.

Verified live: with TRANSPORT=kafka and REQUIRE_TRANSPORT=kafka set and
reaching the container, no Kafka producer was ever started and every dispatch
would have gone out over HTTP. The corpus would have been complete, plausible,
and of a different experiment -- the failure shape this campaign keeps meeting.

Guarding a value the served object never receives is the same defect one level
up. The served broker is what must be asserted.
"""

from __future__ import annotations

import pytest

from src.broker.static_broker import broker_from_env


class TestServedBrokerCarriesTheEnvTransport:

    def test_kafka_env_produces_a_kafka_broker(self, monkeypatch):
        monkeypatch.setenv("TRANSPORT", "kafka")
        monkeypatch.setenv("KAFKA_BOOTSTRAP", "somehost:9092")
        b = broker_from_env(domain="d1", broker_id="b1", placement="round_robin",
                            peers=[], health_interval=5.0, health_failures=3)
        assert b.transport == "kafka"
        assert b.kafka_bootstrap == "somehost:9092"

    def test_default_is_http_and_carries_no_bootstrap(self, monkeypatch):
        monkeypatch.delenv("TRANSPORT", raising=False)
        b = broker_from_env(domain="d1", broker_id="b1", placement="round_robin",
                            peers=[], health_interval=5.0, health_failures=3)
        assert b.transport == "http"
        assert b.kafka_bootstrap is None

    def test_a_required_transport_is_enforced_on_the_served_broker(self, monkeypatch):
        """Not on some other object that happens to read the same variable."""
        monkeypatch.setenv("TRANSPORT", "http")
        monkeypatch.setenv("REQUIRE_TRANSPORT", "kafka")
        with pytest.raises(RuntimeError):
            broker_from_env(domain="d1", broker_id="b1",
                            placement="round_robin", peers=[],
                            health_interval=5.0, health_failures=3)

    def test_matching_requirement_passes(self, monkeypatch):
        monkeypatch.setenv("TRANSPORT", "kafka")
        monkeypatch.setenv("REQUIRE_TRANSPORT", "kafka")
        b = broker_from_env(domain="d1", broker_id="b1", placement="round_robin",
                            peers=[], health_interval=5.0, health_failures=3)
        assert b.transport == "kafka"
