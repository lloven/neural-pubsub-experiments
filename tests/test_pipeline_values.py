"""Tests for pipeline value budgets (Block 3, Step 11).

Each pipeline has a value_budget representing the maximum total cost
the submitter will pay. High-value pipelines (URLLC CQI) have high
budgets; low-value pipelines (batch anomaly detection) have low budgets.
This creates the demand curve needed for market clearing.
"""

import dataclasses

import pytest

from src.pipeline.dag import PipelineDAG, Stage, Edge


class TestPipelineValueBudget:
    """PipelineDAG carries a value_budget."""

    def test_default_value_budget_is_none(self):
        dag = PipelineDAG()
        assert dag.value_budget is None

    def test_set_value_budget(self):
        dag = PipelineDAG(value_budget=10.0)
        assert dag.value_budget == 10.0

    def test_value_budget_zero_is_valid(self):
        dag = PipelineDAG(value_budget=0.0)
        assert dag.value_budget == 0.0

    def test_pipeline_accepts_when_cost_within_budget(self):
        dag = PipelineDAG(value_budget=10.0)
        assert dag.accepts_cost(8.0) is True

    def test_pipeline_rejects_when_cost_exceeds_budget(self):
        dag = PipelineDAG(value_budget=10.0)
        assert dag.accepts_cost(12.0) is False

    def test_pipeline_accepts_when_cost_equals_budget(self):
        dag = PipelineDAG(value_budget=10.0)
        assert dag.accepts_cost(10.0) is True

    def test_no_budget_always_accepts(self):
        """When value_budget is None (legacy), accept any cost."""
        dag = PipelineDAG()
        assert dag.accepts_cost(999999.0) is True


# ---------------------------------------------------------------------------
# V7 (M-3): per-request deadline = 2 x min over routes of (CP0_r + RTT_min_r)
# ---------------------------------------------------------------------------


def test_deadline_is_twice_min_route_critical_path():
    from pathlib import Path

    from src.market import routes
    from src.workload import schedules as ws

    topo = routes.load_topology(Path(__file__).resolve().parents[1] / "deploy" / "topology.yaml")
    # Injected unloaded service times per (domain, stage); E2 is slower, so E1's route wins from E1.
    speed = {"E1": 1.0, "E2": 3.0, "C": 0.5}
    service = lambda domain, stage: stage.computational_demand * speed[domain]
    rtt = {frozenset({"E1", "C"}): 0.010, frozenset({"E2", "C"}): 0.020, frozenset({"E1", "E2"}): 0.004}

    # cqi_chain is a chain: CP0 = sum over stages at their hosts (DU at the origin device).
    def chain(origin, edge):
        dag = routes.cqi_prediction_chain_8stage()
        host = {"local": origin, "edge": edge, "cloud": "C"}
        seg = routes.tier_segments(dag)
        return sum(service(host[t], dag.get_stage(s)) for t, ids in seg.items() for s in ids)

    via_e1 = chain("E1", "E1") + rtt[frozenset({"E1", "C"})]
    via_e2 = chain("E1", "E2") + rtt[frozenset({"E1", "E2"})] + rtt[frozenset({"E2", "C"})]
    d = ws.deadline_s(routes.RouteRequest("cqi_chain", "E1"), topo, service, rtt)
    assert d == pytest.approx(2 * min(via_e1, via_e2))
    assert d == pytest.approx(2 * via_e1)

    # ran_entangled is a DAG: CP0 is the longest path, not the sum. From E2 the E1 edge-only route
    # (one hop E2-E1) is faster than E2's own edge.
    dag = routes.ran_intelligence_suite_8stage()

    def longest(origin, edge):
        host = {"local": origin, "edge": edge, "cloud": "C"}
        tier = {s: t for t, ids in routes.tier_segments(dag).items() for s in ids}
        fin = {}
        for s in dag.topological_sort():
            fin[s] = max((fin[p] for p in dag.predecessors(s)), default=0.0) + service(host[tier[s]], dag.get_stage(s))
        return max(fin.values())

    expect = 2 * min(longest("E2", "E2"), longest("E2", "E1") + rtt[frozenset({"E1", "E2"})])
    assert ws.deadline_s(routes.RouteRequest("ran_entangled", "E2"), topo, service, rtt) == pytest.approx(expect)
    assert longest("E2", "E1") < sum(service("E1", st) for st in dag.stages.values())

    # Fixed per (template, origin): the residency tag does not change the deadline.
    assert ws.deadline_s(routes.RouteRequest("cqi_chain", "E1", sovereign=True), topo, service, rtt) == pytest.approx(d)
    # A stage missing from the table is an error, never a default.
    with pytest.raises(KeyError):
        ws.deadline_s(routes.RouteRequest("cqi_chain", "E1"), topo, lambda dom, st: {"E1": 1.0}[dom], rtt)


def test_relaxed_deadline_adds_two_epochs():
    """E-A deadline factor (12-PLAN ruling 2): relaxed = M-3's 2 x critical path + 2 Delta, a workload property
    shared by every arm; tight is M-3 unchanged. Only deadlines move: the rest of the sequence is identical."""
    from pathlib import Path

    from src.market import routes
    from src.workload import schedules as ws

    topo = routes.load_topology(Path(__file__).resolve().parents[1] / "deploy" / "topology.yaml")
    service = lambda domain, stage: stage.computational_demand * (1.5 if domain == "E2" else 1.0)
    rtt = {frozenset({"E1", "C"}): 0.010, frozenset({"E2", "C"}): 0.020, frozenset({"E1", "E2"}): 0.004}
    delta = 0.25
    assert ws.deadline_slack_s("tight", delta) == 0.0
    assert ws.deadline_slack_s("relaxed", delta) == pytest.approx(2 * delta)
    with pytest.raises(KeyError):
        ws.deadline_slack_s("loose", delta)

    def seq(level):
        w = ws.workload("W5", lam_star=6.0, f=0.5)
        return ws.offered_sequence(duration_s=60.0, topology=topo, service_s=service, rtt_min_s=rtt, kappa=1.0,
                                   substreams=ws.Substreams(3), deadline_slack_s=ws.deadline_slack_s(level, delta),
                                   **w)

    tight, relaxed = seq("tight"), seq("relaxed")
    assert len(tight) == len(relaxed) > 0
    frags = 0
    for a, b in zip(tight, relaxed):
        assert b.deadline_ms == pytest.approx(a.deadline_ms + 1000 * 2 * delta)
        assert dataclasses.replace(b, deadline_ms=a.deadline_ms, event=a.event) == a
        if a.event is not None and a.event.fragment is not None:  # an appended fragment gets the batch wait too
            frags += 1
            assert b.event.fragment.deadline_ms == pytest.approx(a.event.fragment.deadline_ms + 1000 * 2 * delta)
    assert frags > 0
    # tight is M-3 exactly
    req = tight[0]
    assert req.deadline_ms == pytest.approx(
        1000 * ws.deadline_s(routes.RouteRequest(req.template, req.origin), topo, service, rtt))
