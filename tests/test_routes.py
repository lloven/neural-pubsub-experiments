"""V2: topology, routes, sovereignty caps and the leaf-block family."""

from collections import Counter

import pytest

from src.market import routes
from src.pipeline import patterns


def _stages(dag, ids):
    return {sid: dag.get_stage(sid) for sid in ids}


def test_template_tier_demands_match_code():
    """Model and light stage sets per tier, read from patterns.py (15 N-4)."""
    expected = {
        # template: {tier: (model stage ids, light stage ids)}
        "cqi_chain": {
            "edge": ({"cu_normalize", "cu_feature_ext", "ric_predict", "ric_validate"}, set()),
            "cloud": ({"nrt_aggregate", "smo_report"}, set()),
        },
        "anomaly_sp": {
            "edge": ({"ric_fuse", "ric_classify"}, {"cu_cp_signaling", "cu_up_traffic"}),
            "cloud": ({"nrt_alert", "smo_log"}, set()),
        },
        "ran_entangled": {
            "edge": ({"cu_feature_extract", "cu_load_normalize", "ric_cqi_predict", "ric_anomaly_detect", "ric_mobility_predict"}, {"cu_cell_load"}),
            "cloud": (set(), set()),
        },
    }
    factories = {
        "cqi_chain": patterns.cqi_prediction_chain_8stage,
        "anomaly_sp": patterns.ran_anomaly_detection_8stage,
        "ran_entangled": patterns.ran_intelligence_suite_8stage,
    }
    for name, tiers in expected.items():
        dag = factories[name]()
        assert routes.TEMPLATES[name] is factories[name]
        seg = routes.tier_segments(dag)
        # DU stages are off-market (device); every stage lands in exactly one tier.
        assert sorted(sum(seg.values(), [])) == sorted(dag.stages)
        assert all(dag.get_stage(s).metadata["domain"] == "DU" for s in seg["local"])
        for tier, (model, light) in tiers.items():
            got_model = {s for s in seg[tier] if routes.stage_class(dag.get_stage(s)) == "model"}
            got_light = {s for s in seg[tier] if routes.stage_class(dag.get_stage(s)) == "light"}
            assert (got_model, got_light) == (model, light), (name, tier)
            # Recipe = multiset of model stage types; light stages load no server.
            assert routes.recipe(dag, tier) == Counter(dag.get_stage(s).stage_type for s in model)
        assert routes.is_cloud_bound(dag) == bool(tiers["cloud"][0])

    # 15 N-4 model-stage demands: edge cqi 1.1, anomaly 0.7, entangled 1.6; cloud 0.3, 0.3, none.
    def tier_demand(name, tier):
        dag = factories[name]()
        return round(sum(dag.get_stage(s).computational_demand for s in routes.tier_segments(dag)[tier] if routes.stage_class(dag.get_stage(s)) == "model"), 6)

    assert [tier_demand(n, "edge") for n in factories] == [1.1, 0.7, 1.6]
    assert [tier_demand(n, "cloud") for n in factories] == [0.3, 0.3, 0.0]


def test_recipe_seconds_multiplies_measured_service_times():
    """No seconds are hard-coded: thread-seconds = sum count x measured service time (R-1)."""
    dag = patterns.cqi_prediction_chain_8stage()
    s = {"preprocess": 0.05, "feature_extract": 0.07, "predict": 0.11, "aggregate": 0.02, "report": 0.03}
    assert routes.recipe_seconds(routes.recipe(dag, "edge"), s) == pytest.approx(0.05 + 0.07 + 2 * 0.11)
    with pytest.raises(KeyError):
        routes.recipe_seconds(routes.recipe(dag, "edge"), {"predict": 0.1})
