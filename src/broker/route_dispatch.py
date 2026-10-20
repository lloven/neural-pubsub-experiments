"""A route's pipeline as segments in route order (07b V5).

The DU segment ("local") runs on the origin VM's off-market device executor;
the edge segment goes to the route's edge site, the cloud segment to its
cloud domain. Each market segment is placed by its host over its own workers.
"""

from __future__ import annotations

from src.market.routes import Route, tier_segments


def segments(dag, route: Route) -> list[tuple[str, list[str]]]:
    """[(domain, stage ids in topological order)], local first; empty segments dropped."""
    seg = tier_segments(dag)
    if seg["cloud"] and route.kind != "cb":
        raise ValueError(f"template with cloud stages on a {route.kind!r} route")
    host = {"local": "local", "edge": route.edge, "cloud": route.domains[-1]}
    return [(host[t], seg[t]) for t in ("local", "edge", "cloud") if seg[t]]
