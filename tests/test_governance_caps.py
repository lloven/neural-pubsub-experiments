"""Sovereignty caps in the centralised arms (11 G-5; 15 section 1 "Sovereignty"; 13:73).

A residency-tagged request runs its edge stages only at its origin edge; the cap
blocks in B1-v2 and rr-global as in every market arm, and GOV0 removes it.
"""

from __future__ import annotations

import pytest

from tests.b1_fixture import placer, request
from src.market.routes import TEMPLATES, tier_segments


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global"])
def test_centralised_arm_refuses_violation(mode):
    p = placer(mode, p_star={"vm1": 50, "vm2": 1, "vm3": 50, "vm4": 50})
    dag = TEMPLATES["cqi_chain"]()
    edge = tier_segments(dag)["edge"]
    i = 0
    while p.place(f"fill{i}", dag, request(origin="E2", sovereign=True))[1] is None:
        i += 1
    plan, why = p.place("tagged", dag, request(origin="E2", sovereign=True))
    assert plan is None and why == "sovereignty", "vm1 had room: the cap, not capacity, refused it"
    plan, why = p.place("untagged", dag, request(origin="E2"))
    assert why is None and {plan[s] for s in edge} == {"vm1"}
    gov0 = placer(mode, gov0=True, p_star={"vm1": 50, "vm2": 1, "vm3": 50, "vm4": 50})
    for j in range(i):
        gov0.place(f"fill{j}", dag, request(origin="E2", sovereign=True))
    plan, why = gov0.place("tagged", dag, request(origin="E2", sovereign=True))
    assert why is None and "vm1" in {plan[s] for s in edge}


def test_cap_recheck_is_blocking():
    """Defence in depth: a placement that crosses the cap is reported, whatever produced it."""
    from src.broker.b1_v2 import cap_violations
    from tests.b1_fixture import TOPO
    dag = TEMPLATES["cqi_chain"]()
    seg = tier_segments(dag)
    plan = {s: "vm2" for s in seg["local"]} | {s: "vm1" for s in seg["edge"]} | {s: "vm3" for s in seg["cloud"]}
    req = request(origin="E2", sovereign=True)
    assert cap_violations(dag, plan, req, TOPO) == sorted(seg["edge"])
    assert cap_violations(dag, plan, request(origin="E2"), TOPO) == []
