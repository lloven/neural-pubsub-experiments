"""Hindsight program and the epoch-myopia term over a window of K epochs (V9h; 08b:178 as redefined in
planning/16 section 3 item 2). E-G only; no guarantee is attached.

Carry-over model (shared by both programs): an admitted request's model stages enter O_v at
admission, each at its logged mean service time, and stay until the pipeline completes at
t_arrival + the sum of its model stages' service times on the route (serial, at the domain's
faster VM), or until a logged revocation of that stage, whichever comes first. The window's
initial O_v (the first tick's logged ``outstanding_s``, clipped at C_v) is served within the
first epoch (committed work within one epoch of service, R-1).

W_hind(K): time-expanded binary program over the window's arrivals (their logged menus), on
the exposed regions as rows per node and epoch: new admissions at their block's largest
logged recipe (the Prop. 5 box; on the pooled cloud a recipe's seconds take each stage at
the faster VM) plus the work still carried at that tick, within the node's C. An append is
admitted only with its parent (z_frag <= z_parent) when the parent is in the window.

W_myo(K): the replay's per-epoch exact rule (``exact.solve_welfare``, no batching wait)
rolled forward on its own state through ``DomainHost`` (its own export, ledger and VM
assignment) from the window's initial state, with the same carry-over model. An append
whose parent it did not admit is never bid. Each export count lies in the box row and
carried work at the faster VM never exceeds the committed work, so the myopic trajectory
is feasible in the hindsight program and M_K = W_hind - W_myo >= 0 by construction.
"""

from __future__ import annotations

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


def _amax(rec, block) -> float:
    return max(sum(n * _fast(rec, k) for k, n in r.items()) for r in rec.recipes[block])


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


def _parents(items) -> set:
    return {a.req_id for _, a, _ in items}


# ---------------------------------------------------------------- W_hind


def solve_hind(epochs: Sequence[Epoch], K: int = 10, *, tpd: float,
               fixed: Mapping[str, str] | None = None) -> tuple[float | None, dict[str, str]]:
    """(W_hind, req_id -> route_id); ``fixed`` pins the admitted set (value None if it is infeasible)."""
    eps = list(epochs[:K])
    ticks, revoked, items = _ticks(eps), _revoked(eps), _items(eps)
    cols = [(i, r) for i, (_, _, rs) in enumerate(items) for r in rs]
    if not cols:
        return (0.0 if not fixed else None), {}
    rows: dict = {}  # (epoch, node) -> {col: seconds}

    def add(key, j, x):
        rows.setdefault(key, {})
        rows[key][j] = rows[key].get(j, 0.0) + x

    for c, (i, r) in enumerate(cols):
        j, a, _ = items[i]
        for b in r.blocks:
            add((j, b[0]), c, _amax(eps[j].hosts[b[0]], b))
        for d, _, x, t_leave in _work(r, a, eps[j], ticks[j], revoked, tpd):
            for jj in range(j + 1, len(eps)):
                if t_leave > ticks[jj] and d in eps[jj].hosts:
                    add((jj, d), c, x)
    n = len(cols)
    A, ub = [], []
    for (j, d), coef in rows.items():
        h = eps[j].hosts[d]
        init = sum(min(o, h.capacity_s[v]) for v, o in h.outstanding_s.items()) if j == 0 else 0.0
        row = np.zeros(n)
        row[list(coef)] = list(coef.values())
        A.append(row)
        ub.append(sum(h.capacity_s.values()) - init + TOL)
    req = {}
    for c, (i, _) in enumerate(cols):
        req.setdefault(i, []).append(c)
    for i, cs in req.items():  # one route per request
        row = np.zeros(n)
        row[cs] = 1.0
        A.append(row)
        ub.append(1.0)
    ids = {a.req_id: i for i, (_, a, _) in enumerate(items)}
    for i, (_, a, _) in enumerate(items):  # z_frag <= z_parent
        if a.parent_id in ids and i in req:
            row = np.zeros(n)
            row[req[i]] = 1.0
            row[req.get(ids[a.parent_id], [])] = -1.0
            A.append(row)
            ub.append(0.0)
    lo, hi = np.zeros(n), np.ones(n)
    if fixed is not None:
        for c, (i, r) in enumerate(cols):
            lo[c] = hi[c] = float(fixed.get(items[i][1].req_id) == adm.route_id(r))
        if any(rid is not None and not any(items[i][1].req_id == q and adm.route_id(r) == rid for i, r in cols)
               for q, rid in fixed.items()):
            return None, {}
    value = np.array([items[i][1].value for i, _ in cols])
    out = milp(-value, constraints=LinearConstraint(np.array(A), -np.inf, np.array(ub)),
               integrality=np.ones(n), bounds=Bounds(lo, hi))
    if out.status == 2:
        return None, {}
    if out.status != 0:
        raise RuntimeError(f"W_hind milp failed: {out.message}")
    won = {items[i][1].req_id: adm.route_id(r) for c, (i, r) in enumerate(cols) if out.x[c] > 0.5}
    return float(value @ np.round(out.x)), won


def w_hind(epochs: Sequence[Epoch], K: int = 10, *, tpd: float) -> float:
    return solve_hind(epochs, K, tpd=tpd)[0]


# ---------------------------------------------------------------- W_myo


def solve_myo(epochs: Sequence[Epoch], K: int = 10, *, tpd: float,
              topology: Topology | None = None) -> tuple[float, dict[str, str]]:
    """(W_myo, req_id -> route_id): the per-epoch exact rule rolled forward on its own state."""
    eps = list(epochs[:K])
    topo = topology or load_topology(TOPOLOGY)
    ticks, revoked, items = _ticks(eps), _revoked(eps), _items(eps)
    parents = _parents(items)
    clock = [ticks[0] if ticks else 0.0]
    hosts: dict[str, adm.DomainHost] = {}
    pending: list = []  # (t_leave, domain, req_id, stage_id)
    won: dict[str, str] = {}
    welfare = 0.0
    for j, ep in enumerate(eps):
        clock[0] = ticks[j]
        for t_leave, d, rid, sid in [p for p in pending if p[0] <= ticks[j]]:
            hosts[d].complete_stage(rid, sid)
        pending = [p for p in pending if p[0] > ticks[j]]
        for d, r in ep.hosts.items():
            h = hosts.get(d)
            if h is None:
                h = hosts[d] = adm.DomainHost(d, topo, r.capacity_s, r.service_s, r.recipes, tokens_per_demand=tpd,
                                              count_budget_s=None, now=lambda: clock[0])
                if j == 0:  # the window's initial state, served within the first epoch
                    h.work.commit("__init__", {f"__init__@{v}": (v, min(o, r.capacity_s[v]))
                                               for v, o in r.outstanding_s.items() if o > 0})
            elif j == 1:
                h.work.release("__init__")
            h.capacity = {v: r.capacity_s[v] for v in h.vms}
            h.table, h.recipes = r.service_s, dict(r.recipes)
            h.tick(j, tuple(r.weights) or (1.0, 1.0))
        live = {d: h for d, h in hosts.items() if d in ep.hosts}
        counts = {b: n for h in live.values() for b, n in h.counts.items()}
        mine = [(a, rs) for jj, a, rs in items if jj == j and not (a.parent_id in parents and a.parent_id not in won)]
        bids = [exact.Bid(a.req_id, a.agent_id, a.value, tuple(rs)) for a, rs in mine]
        alloc = exact.solve_welfare(bids, counts)
        for a, _ in mine:
            r = alloc.routes[a.req_id]
            if r is None:
                continue
            _, why = adm.reserve_route(r, a.req_id, j, live, route_stages(r, a))
            if why is not None:
                raise RuntimeError(f"myopic award {a.req_id} on {adm.route_id(r)} refused: {why}")
            won[a.req_id] = adm.route_id(r)
            welfare += a.value
            pending += [(t, d, a.req_id, s.id) for d, s, _, t in _work(r, a, ep, ticks[j], revoked, tpd)]
    return welfare, won


def w_myo(epochs: Sequence[Epoch], K: int = 10, *, tpd: float, topology: Topology | None = None) -> float:
    return solve_myo(epochs, K, tpd=tpd, topology=topology)[0]


def m_k(epochs: Sequence[Epoch], K: int = 10, *, tpd: float, topology: Topology | None = None) -> float:
    """The epoch-myopia term M_K = W_hind(K) - W_myo(K) (>= 0 by construction)."""
    return w_hind(epochs, K, tpd=tpd) - w_myo(epochs, K, tpd=tpd, topology=topology)


def w_dep(epochs: Sequence[Epoch]) -> float:
    """What the deployed arm admitted over the window (the exa line on EXA epochs)."""
    total = 0.0
    for ep in epochs:
        value = {a.req_id: a.value for a in _arrivals(ep)}
        decisions = ep.exa.decisions if ep.exa else [d for h in ep.hosts.values() for d in h.decisions]
        total += sum(value[d.req_id] for d in decisions if d.route_id is not None)
    return total
