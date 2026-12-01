"""Hindsight program and the epoch-myopia term over a window of K epochs (V9h; 08b:178 as redefined in
planning/16 section 3 item 2). E-G only; no guarantee is attached.

Both programs face the same region per epoch: the exported counts N_b(j), each domain's export at its tick
(``DomainHost``: the edge split at the logged weights, the exact cloud count) on C_v, the window's initial
O_v (the first tick's logged ``outstanding_s``, clipped at C_v) carried in epoch 0 only (committed work within
one epoch of service, R-1). Only carry-over links epochs, in units of the counts (R-4: full = used + export): an
admitted pipeline holds one unit of each block of its route while its work on that block's domain is in service,
until t_arrival + the sum of its model stages' service times on the route (serial, at the domain's faster VM), or
a logged revocation of the stage, whichever comes first. In epoch j a block takes max(0, N_b(j) - carried) new
admissions.

W_hind(K): the time-expanded binary program over the window's arrivals (their logged menus) on those regions;
an append is admitted only with its parent (z_frag <= z_parent) when the parent is in the window.

W_myo(K): the per-epoch exact rule (``exact.solve_welfare``, no batching wait) rolled forward on its own carried
units. An append whose parent it did not admit is never bid. The myopic trajectory is feasible in the hindsight
program, so M_K = W_hind - W_myo >= 0, and at K = 1 the two programs coincide (M_1 = 0): M_K is the horizon alone.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from scripts.replay.replay import TOL, Epoch, route_of, route_stages  # noqa: F401 (route_stages re-exported)
from src.broker import admission as adm
from src.market import exact
from src.market.export import stage_key
from src.market.routes import Route, Topology, load_topology

TOPOLOGY = Path(__file__).resolve().parents[2] / "deploy" / "topology.yaml"


def _fast(rec, key) -> float:
    return min(t[key] for t in rec.service_s.values())


def _ticks(eps: Sequence[Epoch]) -> list[float]:
    return [min(h.t_tick for h in ep.hosts.values()) for ep in eps]


def _arrivals(ep: Epoch):
    return list(ep.exa.arrivals) if ep.exa else [a for h in ep.hosts.values() for a in h.arrivals]


def _items(eps: Sequence[Epoch]):
    """[(epoch j, arrival, routes)]: menu routes whose blocks are all exported (some recipe) in epoch j."""
    out = []
    for j, ep in enumerate(eps):
        for a in _arrivals(ep):
            rs = [r for r in map(route_of, a.menu)
                  if all(b[0] in ep.hosts and ep.hosts[b[0]].recipes.get(b) for b in r.blocks)]
            out.append((j, a, rs))
    return out


def _revoked(eps: Sequence[Epoch]) -> dict:
    return {(x["req_id"], x["stage_id"]): x["t"] for ep in eps for h in ep.hosts.values()
            for x in h.releases if x.get("kind") == "revoke"}


def _work(route: Route, a, ep: Epoch, t_tick: float, revoked: Mapping, tpd: float):
    """[(domain, stage, seconds at the faster VM, t_leave)] of ``a`` admitted on ``route`` in epoch ``ep``."""
    stages = route_stages(route, a)
    secs = [(d, s, _fast(ep.hosts[d], stage_key(s, tpd))) for d, ss in stages.items() for s in ss]
    t_done = (a.t_arrival if a.t_arrival is not None else t_tick) + sum(x for _, _, x in secs)
    return [(d, s, x, min(t_done, revoked.get((a.req_id, s.id), t_done))) for d, s, x in secs]


def _held(route: Route, a, ep: Epoch, t_tick: float, revoked: Mapping, tpd: float) -> dict:
    """Block -> until when ``a`` admitted on ``route`` holds a unit of it: its last stage on the block's domain."""
    leave: dict[str, float] = {}
    for d, _, _, t in _work(route, a, ep, t_tick, revoked, tpd):
        leave[d] = max(leave.get(d, -np.inf), t)
    return {b: leave.get(b[0], -np.inf) for b in route.blocks}


def _parents(items) -> set:
    return {a.req_id for _, a, _ in items}


def counts(eps: Sequence[Epoch], *, tpd: float, topology: Topology | None = None) -> list[dict]:
    """N_b(j): each epoch's exported counts on C_v, the window's initial O_v in epoch 0 only."""
    topo = topology or load_topology(TOPOLOGY)
    out = []
    for j, ep in enumerate(eps):
        n = {}
        for d, r in ep.hosts.items():
            h = adm.DomainHost(d, topo, r.capacity_s, r.service_s, dict(r.recipes), tokens_per_demand=tpd,
                               count_budget_s=None, now=lambda: 0.0)
            if j == 0:
                h.work.commit("__init__", {f"__init__@{v}": (v, min(o, r.capacity_s[v]))
                                           for v, o in r.outstanding_s.items() if o > 0})
            h.tick(j, tuple(r.weights) or (1.0, 1.0))
            n.update(h.counts)
        out.append(n)
    return out


# ---------------------------------------------------------------- W_hind


def solve_hind(epochs: Sequence[Epoch], K: int = 10, *, tpd: float, fixed: Mapping[str, str] | None = None,
               topology: Topology | None = None) -> tuple[float | None, dict[str, str]]:
    """(W_hind, req_id -> route_id); ``fixed`` pins the admitted set (value None if it is infeasible)."""
    eps = list(epochs[:K])
    ticks, revoked, items = _ticks(eps), _revoked(eps), _items(eps)
    N = counts(eps, tpd=tpd, topology=topology)
    cols = [(i, r) for i, (_, _, rs) in enumerate(items) for r in rs]
    if not cols:
        return (0.0 if not fixed else None), {}
    new: dict = {}  # (epoch, block) -> cols admitted there
    held: dict = {}  # (epoch, block) -> cols carried into it
    for c, (i, r) in enumerate(cols):
        j, a, _ = items[i]
        for b in r.blocks:
            new.setdefault((j, b), []).append(c)
        for b, t_leave in _held(r, a, eps[j], ticks[j], revoked, tpd).items():
            for jj in range(j + 1, len(eps)):
                if t_leave > ticks[jj] and b in N[jj]:
                    held.setdefault((jj, b), []).append(c)
    keys = sorted(new)
    n, m = len(cols), len(keys)  # x per column; then per (epoch, block) row: excess e >= 0 and its switch z
    big = float(n)
    A, ub = [], []

    def row(entries, bound):
        x = np.zeros(n + 2 * m)
        for k, v in entries:
            x[k] += v
        A.append(x)
        ub.append(bound)

    for q, (j, b) in enumerate(keys):  # new <= max(0, N - carried): new + carried - e <= N, e <= big z, new <= big (1 - z)
        row([(c, 1.0) for c in new[(j, b)]] + [(c, 1.0) for c in held.get((j, b), [])] + [(n + q, -1.0)],
            N[j].get(b, 0) + TOL)
        row([(n + q, 1.0), (n + m + q, -big)], 0.0)
        row([(c, 1.0) for c in new[(j, b)]] + [(n + m + q, big)], big + TOL)
    req: dict = {}
    for c, (i, _) in enumerate(cols):
        req.setdefault(i, []).append(c)
    for i, cs in req.items():  # one route per request
        row([(c, 1.0) for c in cs], 1.0)
    ids = {a.req_id: i for i, (_, a, _) in enumerate(items)}
    for i, (_, a, _) in enumerate(items):  # z_frag <= z_parent
        if a.parent_id in ids and i in req:
            row([(c, 1.0) for c in req[i]] + [(c, -1.0) for c in req.get(ids[a.parent_id], [])], 0.0)
    lo, hi = np.zeros(n + 2 * m), np.array([1.0] * n + [big] * m + [1.0] * m)
    if fixed is not None:
        for c, (i, r) in enumerate(cols):
            lo[c] = hi[c] = float(fixed.get(items[i][1].req_id) == adm.route_id(r))
        if any(rid is not None and not any(items[i][1].req_id == q and adm.route_id(r) == rid for i, r in cols)
               for q, rid in fixed.items()):
            return None, {}
    value = np.array([items[i][1].value for i, _ in cols])
    out = milp(np.concatenate([-value, np.zeros(2 * m)]), constraints=LinearConstraint(np.array(A), -np.inf,
                                                                                         np.array(ub)),
               integrality=np.array([1] * n + [0] * m + [1] * m), bounds=Bounds(lo, hi))
    if out.status == 2:
        return None, {}
    if out.status != 0:
        raise RuntimeError(f"W_hind milp failed: {out.message}")
    won = {items[i][1].req_id: adm.route_id(r) for c, (i, r) in enumerate(cols) if out.x[c] > 0.5}
    return float(value @ np.round(out.x[:n])), won


def w_hind(epochs: Sequence[Epoch], K: int = 10, *, tpd: float, topology: Topology | None = None) -> float:
    return solve_hind(epochs, K, tpd=tpd, topology=topology)[0]


# ---------------------------------------------------------------- W_myo


def solve_myo(epochs: Sequence[Epoch], K: int = 10, *, tpd: float,
              topology: Topology | None = None) -> tuple[float, dict[str, str]]:
    """(W_myo, req_id -> route_id): the per-epoch exact rule rolled forward on its own carried units."""
    eps = list(epochs[:K])
    ticks, revoked, items = _ticks(eps), _revoked(eps), _items(eps)
    N = counts(eps, tpd=tpd, topology=topology)
    parents = _parents(items)
    carried: list = []  # (block, t_leave)
    won: dict[str, str] = {}
    welfare = 0.0
    for j, ep in enumerate(eps):
        carried = [(b, t) for b, t in carried if t > ticks[j]]
        used = Counter(b for b, _ in carried)
        room = {b: max(0, x - used[b]) for b, x in N[j].items()}
        mine = [(a, rs) for jj, a, rs in items if jj == j and not (a.parent_id in parents and a.parent_id not in won)]
        alloc = exact.solve_welfare([exact.Bid(a.req_id, a.agent_id, a.value, tuple(rs)) for a, rs in mine], room)
        for a, _ in mine:
            r = alloc.routes[a.req_id]
            if r is None:
                continue
            won[a.req_id] = adm.route_id(r)
            welfare += a.value
            carried += list(_held(r, a, ep, ticks[j], revoked, tpd).items())
    return welfare, won


def w_myo(epochs: Sequence[Epoch], K: int = 10, *, tpd: float, topology: Topology | None = None) -> float:
    return solve_myo(epochs, K, tpd=tpd, topology=topology)[0]


def m_k(epochs: Sequence[Epoch], K: int = 10, *, tpd: float, topology: Topology | None = None) -> float:
    """The epoch-myopia term M_K = W_hind(K) - W_myo(K) (>= 0 by construction, 0 at K = 1)."""
    return w_hind(epochs, K, tpd=tpd, topology=topology) - w_myo(epochs, K, tpd=tpd, topology=topology)


def w_dep(epochs: Sequence[Epoch]) -> float:
    """What the deployed arm admitted over the window (the exa line on EXA epochs)."""
    total = 0.0
    for ep in epochs:
        value = {a.req_id: a.value for a in _arrivals(ep)}
        decisions = ep.exa.decisions if ep.exa else [d for h in ep.hosts.values() for d in h.decisions]
        total += sum(value[d.req_id] for d in decisions if d.route_id is not None)
    return total
