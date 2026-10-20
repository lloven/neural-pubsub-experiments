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


def stage_assignment(plan: dict, sid: str, t_done_in: dict) -> dict:
    """The ``POST /execute`` body of stage ``sid`` on the direct data plane (12-PLAN section 13 package 1).

    ``plan`` is the committed route plan the origin built: ``req_id``, ``origin``, ``t_admit``, the template's
    ``edges``, the market ``segments`` [[domain, [stage ids]]] in route order, ``t_done`` (the DU stages' done
    times), a fragment's ``after`` and, per market stage, its ``stage`` (wire form), ``domain``, ``broker`` (its host
    broker, where the worker reports), and the reserved ``vm``, ``node`` and worker ``url``. ``t_done_in`` maps the
    predecessors this message delivers to their done times. The whole plan travels with the data.
    """
    st = plan["stages"][sid]
    s = st["stage"]
    return {"pipeline_id": plan["req_id"], "stage_id": sid, "stage_type": s["stage_type"],
            "computational_demand": s["computational_demand"], "input_data": "",
            "metadata": {"broker_id": st["domain"], "pipeline_type": "v2",
                         "tier": (s.get("metadata") or {}).get("domain", "")},
            "result_url": st["broker"], "route_plan": plan, "t_done_in": dict(t_done_in)}
