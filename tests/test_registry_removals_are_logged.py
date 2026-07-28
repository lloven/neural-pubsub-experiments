"""Every path that removes a worker must say so. One of them does not.

The registry's size is the primary estimand's denominator for the heterogeneity
campaign, so a silent removal is a silent change of what is being measured.
Three paths can remove a worker:

* the health check (`_remove_dead_worker`)  -- logs at ERROR
* a failed dispatch (`health_safety`)       -- logs at WARNING
* `DELETE /register/{node_id}`              -- logs NOTHING

The third is reachable by anything that can talk to the broker, and it left no
application-level trace at all. Seven of ten pilot-03 runs lost workers with no
worker crashing, no worker deregistering itself, and nothing in any log naming
a removal -- an investigation that could not begin because the evidence was
never written.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from src.broker.models import WorkerInfo
from src.broker.static_broker import StaticBroker


def _client():
    b = StaticBroker(domain_id="d1", broker_id="b1")
    b._workers = {
        "d1-worker-0": WorkerInfo(node_id="d1-worker-0", domain_id="d1",
                                  slice_id="flat", capacity=1.0,
                                  url="http://w0:8081"),
        "d1-worker-1": WorkerInfo(node_id="d1-worker-1", domain_id="d1",
                                  slice_id="flat", capacity=1.0,
                                  url="http://w1:8081"),
    }
    b._on_worker_change()
    return b, TestClient(b.build_app())


def test_deregister_logs_the_removal_and_the_new_fleet_size(caplog):
    b, c = _client()
    with caplog.at_level(logging.WARNING):
        assert c.delete("/register/d1-worker-0").status_code == 200
    assert "d1-worker-0" not in b._workers
    msgs = " ".join(r.message for r in caplog.records)
    assert "d1-worker-0" in msgs, (
        "a worker left the registry without any log naming it; the fleet size "
        "is the estimand's denominator and this is how it changes unobserved"
    )
    assert "1" in msgs, "the resulting fleet size must be recorded"


def test_a_deregister_for_an_unknown_worker_is_still_a_404(caplog):
    _, c = _client()
    assert c.delete("/register/nope").status_code == 404
