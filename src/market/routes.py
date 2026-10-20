"""Topology, route items, sovereignty caps and the leaf-block family (V2).

Tiers: DU stages run off-market on the origin device ("local"); CU and
near-RT-RIC stages run at an edge site; non-RT-RIC and SMO stages run in the
cloud domain. In the edge and cloud tiers every stage type except
``data_collect`` is a model stage (calls the inference server); ``data_collect``
is a light stage and loads no server (15 N-4).

A recipe at a tier is the multiset of its model stage types. Its capacity in
thread-seconds is ``recipe_seconds(recipe, service_s)`` with the measured
per-stage-type service times (12-PLAN R-1); no seconds live in this module.
"""

from __future__ import annotations

from collections import Counter
from typing import Mapping

from src.pipeline.dag import PipelineDAG, Stage
from src.pipeline.patterns import (
    cqi_prediction_chain_8stage,
    ran_anomaly_detection_8stage,
    ran_intelligence_suite_8stage,
)

TEMPLATES = {
    "cqi_chain": cqi_prediction_chain_8stage,
    "anomaly_sp": ran_anomaly_detection_8stage,
    "ran_entangled": ran_intelligence_suite_8stage,
}

TIER_OF_DOMAIN = {
    "DU": "local",
    "CU": "edge",
    "near-RT-RIC": "edge",
    "non-RT-RIC": "cloud",
    "SMO": "cloud",
}


def tier_segments(dag: PipelineDAG) -> dict[str, list[str]]:
    """Stage ids per tier, in topological order."""
    seg: dict[str, list[str]] = {"local": [], "edge": [], "cloud": []}
    for sid in dag.topological_sort():
        seg[TIER_OF_DOMAIN[dag.get_stage(sid).metadata["domain"]]].append(sid)
    return seg


def stage_class(stage: Stage) -> str:
    """'device' (DU, off-market), 'light' (data_collect) or 'model'."""
    if TIER_OF_DOMAIN[stage.metadata["domain"]] == "local":
        return "device"
    return "light" if stage.stage_type == "data_collect" else "model"


def recipe(dag: PipelineDAG, tier: str) -> Counter:
    """Model stage types at ``tier`` with multiplicity."""
    return Counter(
        dag.get_stage(s).stage_type
        for s in tier_segments(dag)[tier]
        if stage_class(dag.get_stage(s)) == "model"
    )


def recipe_seconds(rec: Mapping[str, int], service_s: Mapping[str, float]) -> float:
    """Thread-seconds of one recipe; KeyError if a stage type was not measured."""
    return sum(n * service_s[t] for t, n in rec.items())


def is_cloud_bound(dag: PipelineDAG) -> bool:
    return bool(tier_segments(dag)["cloud"])
