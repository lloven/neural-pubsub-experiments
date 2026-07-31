"""The agentic pipeline mirrors a MEASURED tool-use agent, not a drawn diagram.

Its shape and its per-stage demands come from an instrumented multi-step LLM
agent (plan -> two parallel tool calls -> aggregate), released with a companion
study. Two properties are worth pinning because getting either wrong would make
the simulation describe a different workload than the one measured:

* the demands are proportional to MEASURED WALL-CLOCK, not to token counts.
  In the measured profile these are anti-correlated -- the aggregate stage has
  the most tokens (163 vs 80) and the LEAST latency (980 ms vs 1354 ms), because
  it reads a long prompt and emits a short synthesis. A sleep-based worker
  driven by token weights would run the heaviest stage where the real agent is
  fastest.
* the DAG is series-parallel with a fan-out of exactly two, so its critical
  path is a max over the tool branches rather than a sum.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.patterns import agentic_toolchain_4stage  # noqa: E402
from src.broker.base import _PIPELINE_FACTORIES  # noqa: E402

#: Measured means from the instrumented agent, in ms.
MEASURED_MS = {"plan": 1354.3, "tool": 1016.3, "aggregate": 980.0}


def test_it_is_registered_under_its_own_name():
    assert "agentic_sp" in _PIPELINE_FACTORIES


def test_the_shape_is_plan_two_tools_aggregate():
    dag = agentic_toolchain_4stage()
    assert len(dag.stages) == 4
    ids = set(dag.stages)
    assert ids == {"plan", "tool_a", "tool_b", "aggregate"}
    succ = {s: set() for s in ids}
    for e in dag.edges:
        succ[e.source_id].add(e.target_id)
    assert succ["plan"] == {"tool_a", "tool_b"}, "plan must fan out to both tools"
    assert succ["tool_a"] == {"aggregate"} and succ["tool_b"] == {"aggregate"}
    assert succ["aggregate"] == set()


def test_demands_track_measured_latency_not_tokens():
    """The anti-correlation trap: aggregate has the most tokens and the least
    time, so a token-weighted demand would invert the workload."""
    dag = agentic_toolchain_4stage()
    d = {s: st.computational_demand for s, st in dag.stages.items()}
    assert d["tool_a"] == d["tool_b"], "the parallel branches are one measurement"
    ratio_plan = d["plan"] / d["tool_a"]
    ratio_agg = d["aggregate"] / d["tool_a"]
    assert ratio_plan == pytest.approx(MEASURED_MS["plan"] / MEASURED_MS["tool"], rel=0.01)
    assert ratio_agg == pytest.approx(MEASURED_MS["aggregate"] / MEASURED_MS["tool"], rel=0.01)
    # the trap, stated as an assertion: aggregate is NOT the heaviest
    assert d["aggregate"] < d["plan"], (
        "aggregate came out heaviest -- that is the token-weighted profile, "
        "which is anti-correlated with the measured wall-clock")


def test_the_critical_path_is_a_max_over_branches():
    dag = agentic_toolchain_4stage()
    d = {s: st.computational_demand for s, st in dag.stages.items()}
    critical = d["plan"] + max(d["tool_a"], d["tool_b"]) + d["aggregate"]
    total = sum(d.values())
    assert critical < total, "a fan-out of two must make the path shorter than the sum"
    assert critical == pytest.approx(d["plan"] + d["tool_a"] + d["aggregate"])


def test_existing_pipelines_are_untouched():
    """This addition must be inert for every already-collected corpus."""
    from src.pipeline.patterns import cqi_prediction_chain_8stage
    dag = cqi_prediction_chain_8stage()
    demands = [round(st.computational_demand, 3) for _, st in sorted(dag.stages.items())]
    assert sum(demands) == pytest.approx(1.70), (
        "cqi_chain's demands moved; the 97-run corpus depends on them")
    assert len(_PIPELINE_FACTORIES) == 9, "expected 8 existing + agentic_sp"
