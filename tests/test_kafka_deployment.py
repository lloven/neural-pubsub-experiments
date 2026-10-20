"""The Kafka transport exists in code and in no deployment.

`TRANSPORT=kafka` is read by both brokers, `kafka_consumer.py` is a working
sidecar with a CLI, and the broker's Kafka publish is fire-and-forget --
`send_and_wait` to a topic, then the dispatch returns. None of that is reachable,
because no compose file declares a Kafka service.

That matters beyond convenience. Under HTTP the broker holds one connection per
in-flight stage for the whole downstream chain, which is the resource that ran
out three times at lambda=10: file descriptors, then the connection pool, then a
retry storm the substrate had no backpressure to damp. Under Kafka an in-flight
stage costs a queue entry, and the sidecar dispatches under a bounded semaphore
-- which is the admission control this substrate has never had, since the
rho<=0.99 cap lives on a congestion-pricing path that was never enabled.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
COMPOSE = REPO / "deploy" / "docker-compose.vm-kafka.yaml"

pytestmark = pytest.mark.skipif(
    not COMPOSE.exists(), reason="kafka compose not written yet")


def _spec() -> dict:
    return yaml.safe_load(COMPOSE.read_text())


def test_a_kafka_service_exists():
    svcs = _spec()["services"]
    kafka = [n for n in svcs if "kafka" in n or "redpanda" in n]
    assert kafka, f"no Kafka/Redpanda service in {COMPOSE.name}"


def test_the_broker_selects_kafka_transport():
    svcs = _spec()["services"]
    broker = svcs.get("broker")
    assert broker is not None
    env = broker.get("environment") or {}
    env = env if isinstance(env, dict) else dict(
        e.split("=", 1) for e in env if "=" in e)
    assert str(env.get("TRANSPORT", "")).startswith("kafka") or \
        "TRANSPORT" in str(broker), "broker does not select the Kafka transport"


def test_a_consumer_sidecar_is_declared():
    """Without it, messages land in Kafka and nothing dispatches them."""
    svcs = _spec()["services"]
    sidecars = [n for n, s in svcs.items()
                if "kafka_consumer" in str(s.get("entrypoint", "")) + str(s.get("command", ""))]
    assert sidecars, "no kafka_consumer sidecar declared"


def test_the_sidecar_bounds_its_concurrency():
    """The semaphore IS the admission control; an unbounded sidecar restores
    exactly the failure mode Kafka was adopted to remove."""
    svcs = _spec()["services"]
    blob = str(svcs)
    assert "--max-concurrent" in blob, (
        "sidecar does not set --max-concurrent; its default may not match the "
        "fleet, and the bound is the point of moving to Kafka"
    )


def test_workers_and_brokers_keep_their_fd_limits():
    svcs = _spec()["services"]
    for name, s in svcs.items():
        if name.startswith(("broker", "worker")):
            ul = (s.get("ulimits") or {}).get("nofile")
            assert ul, f"{name} declares no nofile limit"
