"""Shared fixture for the centralised arms (B1-v2, rr-global): the testbed topology, one table per VM."""

from __future__ import annotations

import math

from src.market.export import stage_key
from src.market.routes import TEMPLATES, Cloud, EdgeSite, Topology, stage_class

TPD = 64.0
TOPO = Topology(edges={"E1": EdgeSite("vm1", "C"), "E2": EdgeSite("vm2", "C")},
                clouds={"C": Cloud(("vm3", "vm4"), "vm3")})
RTT = {frozenset({"E1", "C"}): 0.02, frozenset({"E2", "C"}): 0.03, frozenset({"E1", "E2"}): 0.04}
P_STAR = {"vm1": 2, "vm2": 2, "vm3": 2, "vm4": 2}
EPOCH_S = 2.0


def table(scale=None, base_s=0.05):
    """vm -> stage key -> seconds; every model stage of every template, scaled per VM."""
    scale = scale or {}
    keys = {stage_key(s, TPD) for f in TEMPLATES.values() for s in f().stages.values()
            if stage_class(s) == "model"}
    return {vm: {k: base_s * scale.get(vm, 1.0) for k in keys} for vm in P_STAR}


def placer(mode="b1_v2", scale=None, gov0=False, p_star=None):
    from src.broker.b1_v2 import CentralisedPlacer
    return CentralisedPlacer(TOPO, p_star or P_STAR, EPOCH_S, table(scale), RTT, TPD, mode=mode, gov0=gov0)


def request(template="cqi_chain", origin="E1", sovereign=False, deadline_ms=math.inf):
    from src.broker.b1_v2 import CentralRequest
    return CentralRequest(template, origin, sovereign, deadline_ms)
