"""V2: topology, routes, sovereignty caps and the leaf-block family."""

from collections import Counter
from pathlib import Path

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


TOPO_PATH = Path(__file__).resolve().parents[1] / "deploy" / "topology.yaml"


@pytest.fixture
def topo():
    return routes.load_topology(TOPO_PATH)


def test_topology_file_is_two_edges_feeding_one_cloud(topo):
    assert set(topo.edges) == {"E1", "E2"}
    assert set(topo.clouds) == {"C"}
    assert {e.parent for e in topo.edges.values()} == {"C"}
    assert topo.clouds["C"].broker_vm in topo.clouds["C"].vms and len(topo.clouds["C"].vms) == 2


def test_topology_rejects_edge_not_feeding_exactly_one_known_cloud():
    clouds = {"C": routes.Cloud(vms=("vm3",), broker_vm="vm3")}
    with pytest.raises(ValueError):
        routes.Topology(edges={"E1": routes.EdgeSite(vm="vm1", parent=("C", "C2"))}, clouds=clouds)
    with pytest.raises(ValueError):
        routes.Topology(edges={"E1": routes.EdgeSite(vm="vm1", parent="C9")}, clouds=clouds)


def test_route_is_one_item_covering_all_domains(topo):
    """B-1: the buyer buys the end-to-end route as ONE item, never per-domain sub-slices."""
    menu = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), topo)
    assert {(r.edge, r.kind) for r in menu} == {("E1", "cb"), ("E2", "cb")}
    for r in menu:
        assert isinstance(r, routes.Route)
        assert r.domains == (r.edge, "C")
        assert r.blocks == ((r.edge, "cb"), ("C", "all"))
        assert {b[0] for b in r.blocks} == set(r.domains)
    eo = routes.admissible_routes(routes.RouteRequest("ran_entangled", "E2"), topo)
    assert {(r.edge, r.kind, r.blocks) for r in eo} == {("E1", "eo", (("E1", "eo"),)), ("E2", "eo", (("E2", "eo"),))}
    assert all(r.domains == (r.edge,) for r in eo)


def test_sovereignty_caps_restrict_routes(topo):
    """A residency-tagged request keeps only routes through its origin edge (coordinate cap)."""
    for template in routes.TEMPLATES:
        menu = routes.admissible_routes(routes.RouteRequest(template, "E2", sovereign=True), topo)
        assert [r.edge for r in menu] == ["E2"]
    # A tagged cloud-bound request still reaches C, through its own edge (aggregates only).
    (r,) = routes.admissible_routes(routes.RouteRequest("anomaly_sp", "E1", sovereign=True), topo)
    assert r.domains == ("E1", "C")
    # GOV0 removes the caps.
    gov0 = routes.admissible_routes(routes.RouteRequest("anomaly_sp", "E1", sovereign=True), topo, gov0=True)
    assert {r.edge for r in gov0} == {"E1", "E2"}


def test_fed0_restricts_to_origin_edge(topo):
    for template in routes.TEMPLATES:
        menu = routes.admissible_routes(routes.RouteRequest(template, "E1"), topo, fed0=True)
        assert [r.edge for r in menu] == ["E1"]
    # FED0 keeps the cloud segment (origin edge plus C).
    (r,) = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), topo, fed0=True)
    assert r.domains == ("E1", "C")


def test_unknown_origin_or_template_raises(topo):
    with pytest.raises(KeyError):
        routes.admissible_routes(routes.RouteRequest("cqi_chain", "E9"), topo)
    with pytest.raises(KeyError):
        routes.admissible_routes(routes.RouteRequest("nope", "E1"), topo)


def test_fragment_menu_is_one_route_in_nested_family(topo):
    """F-3: an append is a next-epoch request with a one-route menu inside the family."""
    (parent,) = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), topo, fed0=True)
    (frag,) = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), topo, fragment=parent)
    assert (frag.kind, frag.edge, frag.blocks, frag.domains) == ("frag", "E1", (("C", "all"),), ("C",))
    # Edge-only parent: a leaf of the parent edge's edge-only block; never cloud-bound.
    eo_parent = next(r for r in routes.admissible_routes(routes.RouteRequest("ran_entangled", "E1"), topo) if r.edge == "E2")
    (frag,) = routes.admissible_routes(routes.RouteRequest("ran_entangled", "E1"), topo, fragment=eo_parent, gov0=True, fed0=True)
    assert (frag.kind, frag.edge, frag.blocks, frag.domains) == ("frag", "E2", (("E2", "eo"),), ("E2",))


def test_is_laminar_on_small_families():
    assert routes.is_laminar({"a": frozenset({1, 2}), "b": frozenset({1}), "c": frozenset({3})})
    assert not routes.is_laminar({"a": frozenset({1, 2}), "b": frozenset({2, 3})})


def test_family_with_f2_split_is_laminar(topo):
    fam = routes.leaf_family(topo, routes.TEMPLATES, fragments=False)
    assert set(fam) == {("E1", "cb"), ("E1", "eo"), ("E2", "cb"), ("E2", "eo"), ("C", "all")}
    assert fam[("C", "all")] == fam[("E1", "cb")] | fam[("E2", "cb")]
    assert all(k[3] == "eo" and k[0] == "ran_entangled" for e in ("E1", "E2") for k in fam[(e, "eo")])
    assert routes.is_laminar(fam)


def test_family_without_split_crosses(topo):
    """05b: two ingresses plus an edge-only template cross C when an edge exports one count."""
    fam = routes.leaf_family(topo, routes.TEMPLATES, split=None, fragments=False)
    assert set(fam) == {("E1", "all"), ("E2", "all"), ("C", "all")}
    assert not routes.is_laminar(fam)
    # The second ingress creates the crossing: with one ingress the family is a chain.
    one = routes.Topology(edges={"E1": topo.edges["E1"]}, clouds=topo.clouds)
    assert routes.is_laminar(routes.leaf_family(one, routes.TEMPLATES, split=None, fragments=False))
    # Without the edge-only template the unsplit family nests too.
    assert routes.is_laminar(routes.leaf_family(topo, ["cqi_chain", "anomaly_sp"], split=None, fragments=False))


def test_family_with_fragment_leaves_is_laminar(topo):
    """F-3: C-only fragment leaves are children of C, edge-only ones of the edge-only block."""
    base = routes.leaf_family(topo, routes.TEMPLATES, fragments=False)
    fam = routes.leaf_family(topo, routes.TEMPLATES)
    assert set(fam) == set(base)
    c_frags = fam[("C", "all")] - base[("C", "all")]
    assert c_frags and all(k[3] == "frag" for k in c_frags)
    assert fam[("C", "all")] == fam[("E1", "cb")] | fam[("E2", "cb")] | c_frags
    for e in ("E1", "E2"):
        assert fam[(e, "cb")] == base[(e, "cb")]
        assert fam[(e, "eo")] > base[(e, "eo")]
    assert routes.is_laminar(fam)


def test_unknown_split_raises(topo):
    with pytest.raises(ValueError):
        routes.leaf_family(topo, routes.TEMPLATES, split="F1")
