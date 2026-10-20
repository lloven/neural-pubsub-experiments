"""C-S5 (07b:203; V13 ruling 4): the domain broker serves its RttTable read-only on ``GET /rtt``.

Stream B's run-time WAN check reads min_k (what admission uses), the EWMA and the
probe count per peer, and compares them with the shaped delay table.
"""

from fastapi.testclient import TestClient

from src.broker.domain_broker import DomainBroker
from src.measurement.rtt import RttTable


def test_rtt_endpoint_serves_min_ewma_and_probe_count():
    rtt = RttTable(k=2, alpha=0.5)
    for ms in (30.0, 10.0, 20.0):
        rtt.observe("C", ms)
    rtt.observe("E2", 4.0)
    client = TestClient(DomainBroker("E1", rtt).build_app())
    r = client.get("/rtt")
    assert r.status_code == 200
    assert r.json() == {
        "domain": "E1", "k": 2, "alpha": 0.5,
        "peers": {"C": {"min_k_ms": 10.0, "ewma_ms": 0.25 * 30 + 0.25 * 10 + 0.5 * 20, "probes": 3},
                  "E2": {"min_k_ms": 4.0, "ewma_ms": 4.0, "probes": 1}},
    }
    # Unprobed: an empty peer map, no inf in the JSON.
    assert TestClient(DomainBroker("C").build_app()).get("/rtt").json()["peers"] == {}


def test_rtt_endpoint_is_read_only():
    rtt = RttTable()
    rtt.observe("C", 5.0)
    client = TestClient(DomainBroker("E1", rtt).build_app())
    for method in ("post", "put", "delete"):
        assert getattr(client, method)("/rtt").status_code == 405
    assert rtt.snapshot() == ({"C": 5.0}, {"C": 5.0}) and rtt.probes("C") == 1
