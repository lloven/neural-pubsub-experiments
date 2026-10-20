"""V7 (M-9): agent_id = root request id; a fragment inherits its parent's."""

from pathlib import Path

import pytest

from src.market import routes
from src.workload import schedules as ws

TOPO = routes.load_topology(Path(__file__).resolve().parents[1] / "deploy" / "topology.yaml")
RTT = {frozenset({"E1", "C"}): 0.01, frozenset({"E2", "C"}): 0.02, frozenset({"E1", "E2"}): 0.004}


def test_one_request_per_agent_per_epoch():
    delta = 2.0
    reqs = ws.offered_sequence(
        duration_s=600.0, topology=TOPO, service_s=lambda d, s: s.computational_demand, rtt_min_s=RTT,
        kappa=1.0, substreams=ws.Substreams(5), **ws.workload("W5", lam_star=6.0, f=0.3),
    )
    assert all(r.agent_id == r.req_id and r.parent_id is None for r in reqs)
    assert len({r.req_id for r in reqs}) == len(reqs)
    entries = [(ws.epoch_of(r.t, delta), r) for r in reqs]
    for r in reqs:
        if r.event and r.event.kind == "append":
            frag = r.event.fragment
            assert frag.agent_id == r.agent_id and frag.req_id != r.req_id
            # The event fires after admission; the fragment bids in the epoch after the event.
            event_t = r.t + r.event.delay_frac * r.deadline_ms / 1000
            entries.append((ws.epoch_of(event_t, delta) + 1, frag))
    batches = ws.epoch_batches(entries)
    assert sum(map(len, batches.values())) == len(entries)
    for batch in batches.values():
        agents = [x.agent_id for x in batch]
        assert len(agents) == len(set(agents))
    # A fragment in its parent's epoch is refused (VCG needs one request per agent, Lemma 1 (b)).
    parent = next(r for r in reqs if r.event and r.event.kind == "append")
    with pytest.raises(ValueError, match=parent.agent_id):
        ws.epoch_batches([(0, parent), (0, parent.event.fragment)])
