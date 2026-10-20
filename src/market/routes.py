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
from dataclasses import dataclass
from typing import Mapping

import yaml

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


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EdgeSite:
    vm: str
    parent: str


@dataclass(frozen=True)
class Cloud:
    vms: tuple[str, ...]
    broker_vm: str


@dataclass(frozen=True)
class Topology:
    """Edge sites, each feeding exactly one known cloud domain (nested routes)."""

    edges: Mapping[str, EdgeSite]
    clouds: Mapping[str, Cloud]

    def __post_init__(self) -> None:
        for name, e in self.edges.items():
            if not isinstance(e.parent, str) or e.parent not in self.clouds:
                raise ValueError(f"edge {name} must feed exactly one known cloud, got {e.parent!r}")
        for name, c in self.clouds.items():
            if c.broker_vm not in c.vms:
                raise ValueError(f"cloud {name}: broker_vm {c.broker_vm!r} not in its vms")


def load_topology(path) -> Topology:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Topology(
        edges={n: EdgeSite(vm=e["vm"], parent=e["parent"]) for n, e in raw["edges"].items()},
        clouds={n: Cloud(vms=tuple(c["vms"]), broker_vm=c["broker_vm"]) for n, c in raw["clouds"].items()},
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

Block = tuple[str, str]  # ("E1", "cb"), ("E1", "eo"), ("C", "all")


@dataclass(frozen=True)
class RouteRequest:
    """What a menu needs from a request; any object with these attributes works."""

    template: str
    origin: str
    sovereign: bool = False


@dataclass(frozen=True)
class Route:
    """One route slice, bought as ONE item covering every block on it (13 B-1).

    kind: "cb" cloud-bound, "eo" edge-only, "frag" a mid-run append's leaf.
    """

    template: str
    origin: str
    edge: str
    kind: str
    blocks: tuple[Block, ...]

    @property
    def domains(self) -> tuple[str, ...]:
        return tuple(b[0] for b in self.blocks)

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.template, self.origin, self.edge, self.kind)


def _fragment_route(request, parent: Route) -> Route:
    """F-3: C-only leaf for a cloud-bound parent, else the parent edge's edge-only block."""
    if parent.kind == "cb":
        blocks = ((parent.blocks[-1][0], "all"),)
    elif parent.kind == "eo":
        blocks = ((parent.edge, "eo"),)
    else:
        raise ValueError("a fragment's parent must be a cloud-bound or edge-only route")
    return Route(request.template, request.origin, parent.edge, "frag", blocks)


def violates_cap(request, route: Route) -> bool:
    """The residency cap: a sovereign request runs only through its origin edge (13:73)."""
    return bool(request.sovereign) and route.edge != request.origin


def admissible_routes(request, topology: Topology, *, gov0: bool = False, fed0: bool = False, fragment: Route | None = None) -> list[Route]:
    """Route menu of one request, in edge order.

    Cloud-bound templates get (e, parent cloud) per edge, edge-only templates
    one edge-only route per edge. A sovereign request keeps only its origin
    edge (a coordinate cap per leaf) unless ``gov0``; ``fed0`` keeps only the
    origin edge for every request. ``fragment`` (the parent's route) gives the
    one-route menu of a mid-run append; caps and switches do not change it.
    Deadline admissibility is applied by the caller on the epoch snapshot.
    """
    if fragment is not None:
        return [_fragment_route(request, fragment)]
    if request.origin not in topology.edges:
        raise KeyError(request.origin)
    cloud_bound = is_cloud_bound(TEMPLATES[request.template]())
    pinned = fed0 or (request.sovereign and not gov0)
    menu = []
    for e, site in topology.edges.items():
        if pinned and e != request.origin:
            continue
        if cloud_bound:
            menu.append(Route(request.template, request.origin, e, "cb", ((e, "cb"), (site.parent, "all"))))
        else:
            menu.append(Route(request.template, request.origin, e, "eo", ((e, "eo"),)))
    return menu


# ---------------------------------------------------------------------------
# Leaf-block family
# ---------------------------------------------------------------------------


def leaf_family(topology: Topology, templates, split: str | None = "F2", *, fragments: bool = True) -> dict[Block, frozenset]:
    """Exported block -> the route leaves (``Route.key``) it constrains.

    Leaves are every route of every template from every origin, plus (with
    ``fragments``) the one fragment leaf of each such route. ``split="F2"``
    exports separate cloud-bound and edge-only counts per edge; ``split=None``
    is the unsplit family (one count per edge), kept only to show it crosses.
    """
    if split not in ("F2", None):
        raise ValueError(f"unknown split {split!r}")
    fam: dict[Block, set] = {}
    for template in templates:
        for origin in topology.edges:
            for r in admissible_routes(RouteRequest(template, origin), topology):
                leaves = [r] + ([_fragment_route(r, r)] if fragments else [])
                for leaf in leaves:
                    for b in leaf.blocks:
                        if split is None and b[0] in topology.edges:
                            b = (b[0], "all")
                        fam.setdefault(b, set()).add(leaf.key)
    return {b: frozenset(s) for b, s in fam.items()}


def is_laminar(family: Mapping) -> bool:
    """Every two blocks are disjoint or nested."""
    sets = list(family.values())
    # ponytail: O(n^2) pair scan; the family has a handful of blocks per topology.
    return all(not (a & b) or a <= b or b <= a for i, a in enumerate(sets) for b in sets[i + 1:])
