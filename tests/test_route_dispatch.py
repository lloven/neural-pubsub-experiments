"""V5: a route's DAG split into segments in route order (07b V5)."""

from pathlib import Path

from src.broker.route_dispatch import segments
from src.market import routes

TOPO = routes.load_topology(Path(__file__).resolve().parents[1] / "deploy" / "topology.yaml")


def _route(template, origin, edge):
    menu = routes.admissible_routes(routes.RouteRequest(template, origin), TOPO)
    return next(r for r in menu if r.edge == edge)


def test_segments_follow_route_order():
    dag = routes.TEMPLATES["cqi_chain"]()
    seg = routes.tier_segments(dag)
    out = segments(dag, _route("cqi_chain", "E1", "E2"))
    assert out == [("local", seg["local"]), ("E2", seg["edge"]), ("C", seg["cloud"])]
    order = dag.topological_sort()
    flat = [s for _, ids in out for s in ids]
    assert sorted(flat, key=order.index) == flat and set(flat) == set(order)


def test_entangled_never_touches_cloud():
    dag = routes.TEMPLATES["ran_entangled"]()
    for r in routes.admissible_routes(routes.RouteRequest("ran_entangled", "E2"), TOPO):
        assert [d for d, _ in segments(dag, r)] == ["local", r.edge]
