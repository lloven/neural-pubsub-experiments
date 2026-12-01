"""V9h: the hindsight program and the epoch-myopia term (08b:178 as redefined in planning/16 section 3 item 2).

W_hind(K): time-expanded optimum over K epochs on the regions W_myo faces (each epoch's exported counts, a
carried pipeline holding a unit of each block of its route), with the window's arrivals, revocations and
appends known, z_frag <= z_parent. W_myo(K): the per-epoch exact rule rolled forward on its own carried units
from the window's initial state (a pipeline's work stays until it completes at arrival + its serial service
time, or the stage is revoked). M_K = W_hind - W_myo >= 0 by construction and 0 at K = 1; W_hind - W_dep is
reported beside it.
"""

import dataclasses
import itertools
import random

import pytest

from scripts.replay import hindsight as hs
from scripts.replay import replay
from src.broker.admission import route_id
from src.market import exact, export, routes
from src.measurement.epoch_log import Arrival, Decision, EpochRecord, MenuEntry
from tests.test_export import TPD
from tests.test_route_admission import TOPO

RECIPES = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
KEYS = {k for rs in RECIPES.values() for r in rs for k in r}
DELTA = 2.0


def table(s=0.4, vms=("vm1", "vm2", "vm3", "vm4"), jitter=None):
    rng = random.Random(jitter)
    return {v: {k: s * (rng.uniform(0.5, 1.5) if jitter is not None else 1.0) for k in KEYS} for v in vms}


def vms_of(d):
    return (TOPO.edges[d].vm,) if d in TOPO.edges else TOPO.clouds[d].vms


def rec(d, k, cap, svc, arrivals=(), decisions=(), out=None, releases=()):
    vms = vms_of(d)
    return EpochRecord(run_id="h", domain=d, epoch=k, t_tick=DELTA * k, epoch_s=DELTA,
                       capacity_s={v: cap[v] for v in vms}, outstanding_s={v: (out or {}).get(v, 0.0) for v in vms},
                       service_s={v: svc[v] for v in vms}, recipes={b: rs for b, rs in RECIPES.items() if b[0] == d},
                       arrivals=list(arrivals), decisions=list(decisions), releases=list(releases), weights=(1.0, 1.0))


def arr(rid, template, origin, value, t, menu=None, parent=None, stages=None):
    menu = routes.admissible_routes(routes.RouteRequest(template, origin), TOPO) if menu is None else menu
    return Arrival(rid, parent or rid, template, origin, value, 1e6, False,
                   [MenuEntry(route_id(r), r.blocks) for r in menu], parent, None, t, stages)


def window(per_epoch, cap, svc, domains=("E1", "E2", "C"), out=None, releases=None):
    """per_epoch: list over epochs of arrival lists; arrivals logged at their origin's line."""
    eps = []
    for k, arrivals in enumerate(per_epoch):
        hosts = {d: rec(d, k, cap, svc, [a for a in arrivals if a.origin == d], out=out if k == 0 else None,
                        releases=(releases or {}).get(k, ())) for d in domains}
        eps.append(replay.Epoch(k, hosts))
    return eps


# ---------------------------------------------------------------- the two-epoch instance


def only_edge_only(eps):
    """Only ran_entangled is offered: the F2 split weights (offered shares) give E1's whole pool to eo."""
    for ep in eps:
        ep.hosts["E1"] = dataclasses.replace(ep.hosts["E1"], weights=(0.0, 1.0))
    return eps


def test_two_epoch_counterexample():
    # planning/16 section 3 item 2. One block of count 1 (E1's edge-only
    # pool holds one ran_entangled pipeline, 5 stages x 0.25 s = 1.25 s); a pipeline arriving late in
    # the epoch holds its work into the next one. a (value 1) arrives in epoch 0, b (value 1) in epoch 1.
    cap, svc = {"vm1": 1.25}, table(s=0.25)
    a = arr("a", "ran_entangled", "E1", 1.0, 1.0, menu=routes.admissible_routes(
        routes.RouteRequest("ran_entangled", "E1"), TOPO, fed0=True))
    b = dataclasses.replace(a, req_id="b", agent_id="b", t_arrival=2.5)
    eps = only_edge_only(window([[a], [b]], cap, svc, domains=("E1",)))
    # The deployed arm admitted neither: on its snapshots each epoch exports count 1.
    snap = [dataclasses.replace(ep.hosts["E1"], export={("E1", "cb"): 0, ("E1", "eo"): 1}) for ep in eps]
    snapshot_optima = sum(exact.solve_welfare(replay._bids(r.arrivals), r.export).welfare for r in snap)
    assert snapshot_optima == 2.0
    w_hind = hs.w_hind(eps, K=2, tpd=TPD)
    assert w_hind == pytest.approx(1.0)  # a blocks b
    assert w_hind - snapshot_optima == pytest.approx(-1.0)  # 08b's M_K: the old sign argument fails
    w_myo = hs.w_myo(eps, K=2, tpd=TPD)
    assert w_myo == pytest.approx(1.0)
    assert w_hind - w_myo == pytest.approx(0.0)  # the redefined M_K is nonnegative
    # Without the carry (a completes before tick 1) the two optima are jointly feasible.
    early = only_edge_only(window([[dataclasses.replace(a, t_arrival=0.5)], [b]], cap, svc, domains=("E1",)))
    assert hs.w_hind(early, K=2, tpd=TPD) == pytest.approx(2.0) and hs.w_myo(early, K=2, tpd=TPD) == pytest.approx(2.0)


# ---------------------------------------------------------------- enumeration oracle


def _export(eps):
    """N_b(j) from the definition: each line's export on C_v, the epoch-0 line's O_v (clipped) carried."""
    out = []
    for j, ep in enumerate(eps):
        n = {}
        for d, r in ep.hosts.items():
            work = export.CommittedWork()
            if j == 0:
                work.commit("init", {f"i{v}": (v, min(o, r.capacity_s[v])) for v, o in r.outstanding_s.items()})
            n.update(export.domain_export(d, TOPO, r.capacity_s, work, r.recipes, r.service_s, r.weights))
        out.append(n)
    return out


def _enumerate(eps):
    """Brute force over every assignment (none or one menu route per arrival), checked from the definition: in
    epoch j block b takes at most max(0, N_b(j) - carried) new admissions, a pipeline carrying a unit of each block
    of its route while its work on the block's domain is in service."""
    t_tick = [min(r.t_tick for r in ep.hosts.values()) for ep in eps]
    N = _export(eps)
    items = []  # (epoch, arrival)
    for j, ep in enumerate(eps):
        items += [(j, a) for r in ep.hosts.values() for a in r.arrivals]
    parents = {a.req_id for _, a in items}
    revoked = {(x["req_id"], x["stage_id"]): x["t"] for ep in eps for r in ep.hosts.values() for x in r.releases}
    best = 0.0
    for choice in itertools.product(*[[None] + [replay.route_of(m) for m in a.menu] for _, a in items]):
        won = {a.req_id for (_, a), r in zip(items, choice) if r is not None}
        if any(a.parent_id in parents and a.parent_id not in won for (_, a), r in zip(items, choice) if r):
            continue
        new, carried = {}, {}  # (epoch, block) -> units
        for (j, a), r in zip(items, choice):
            if r is None:
                continue
            svc = {d: eps[j].hosts[d].service_s for d in r.domains}
            stages = hs.route_stages(r, a)
            fast = lambda d, s: min(svc[d][v][export.stage_key(s, TPD)] for v in svc[d])
            t_done = (a.t_arrival if a.t_arrival is not None else t_tick[j]) + sum(
                fast(d, s) for d, ss in stages.items() for s in ss)
            for b in r.blocks:
                new[(j, b)] = new.get((j, b), 0) + 1
                leave = max((min(t_done, revoked.get((a.req_id, s.id), t_done)) for s in stages.get(b[0], ())),
                            default=-1.0)
                for jj in range(j + 1, len(eps)):
                    if leave > t_tick[jj]:
                        carried[(jj, b)] = carried.get((jj, b), 0) + 1
        if all(x <= max(0, N[j].get(b, 0) - carried.get((j, b), 0)) for (j, b), x in new.items()):
            best = max(best, sum(a.value for (_, a), r in zip(items, choice) if r is not None))
    return best


@pytest.mark.parametrize("seed", range(6))
def test_w_hind_matches_enumeration_on_tiny_window(seed):
    rng = random.Random(seed)
    svc = table(s=0.3, jitter=seed)
    cap = {"vm1": rng.uniform(1.0, 3.0), "vm2": rng.uniform(1.0, 3.0), "vm3": rng.uniform(0.5, 1.5),
           "vm4": rng.uniform(0.5, 1.5)}
    per_epoch = [[arr(f"r{k}{i}", rng.choice(list(routes.TEMPLATES)), rng.choice(["E1", "E2"]),
                      round(rng.uniform(0.1, 2.0), 2), DELTA * k + rng.uniform(0, DELTA)) for i in range(2)]
                 for k in range(3)]
    eps = window(per_epoch, cap, svc, out={"vm1": rng.uniform(0, 1.0), "vm3": rng.uniform(0, 0.6)})
    assert hs.w_hind(eps, K=3, tpd=TPD) == pytest.approx(_enumerate(eps), abs=1e-6)


# ---------------------------------------------------------------- sign of the redefined term


def _random_window(seed, epochs=6, per=6):
    rng = random.Random(seed)
    svc = table(s=0.35, jitter=seed)
    cap = {v: rng.uniform(1.0, 4.0) for v in ("vm1", "vm2", "vm3", "vm4")}
    per_epoch, releases = [], {}
    for k in range(epochs):
        per_epoch.append([arr(f"r{k}-{i}", rng.choice(list(routes.TEMPLATES)), rng.choice(["E1", "E2"]),
                              round(rng.uniform(0.1, 2.0), 2), DELTA * k + rng.uniform(0, DELTA))
                          for i in range(per)])
    # A revocation on one epoch-0 request, logged on the next tick's line.
    a = per_epoch[0][0]
    sid = next(s.id for ss in hs.route_stages(replay.route_of(a.menu[0]), a).values() for s in ss)
    releases[1] = [{"req_id": a.req_id, "stage_id": sid, "kind": "revoke", "t": DELTA * 0.9}]
    return window(per_epoch, cap, svc, out={"vm2": rng.uniform(0, 1.0), "vm4": rng.uniform(0, 0.8)},
                  releases=releases)


@pytest.mark.parametrize("seed", range(8))
def test_w_hind_at_least_w_myo(seed):
    eps = _random_window(seed)
    myo, myo_won = hs.solve_myo(eps, K=6, tpd=TPD)
    hind, hind_won = hs.solve_hind(eps, K=6, tpd=TPD)
    assert hind >= myo - 1e-6
    # The myopic trajectory is feasible in the time-expanded program (why M_K >= 0 holds by construction).
    assert hs.solve_hind(eps, K=6, tpd=TPD, fixed=myo_won)[0] == pytest.approx(myo)
    assert hs.m_k(eps, K=6, tpd=TPD) == pytest.approx(hind - myo)


@pytest.mark.parametrize("seed", range(8))
def test_one_epoch_windows_have_no_myopia(seed):
    """K = 1: no horizon, so W_hind is the one epoch's optimum on the region W_myo faces (its exported counts) and
    M_1 = 0 to solver precision. The box rows at a^max on pooled domain capacity gave M_1 the size of M_10."""
    eps = _random_window(seed)
    for k in range(len(eps)):
        one = eps[k:k + 1]
        assert hs.m_k(one, K=1, tpd=TPD) == pytest.approx(0.0, abs=1e-6), k
    assert any(hs.w_myo(eps[k:k + 1], K=1, tpd=TPD) > 0 for k in range(len(eps)))  # not vacuous


def test_carry_makes_myopic_rule_lose_on_some_window():
    """Not vacuous: on some random window hindsight strictly beats the rolled-forward myopic rule."""
    assert any(hs.m_k(_random_window(s), K=6, tpd=TPD) > 1e-6 for s in range(8))


# ---------------------------------------------------------------- fragments


def _fragment_window(parent_value):
    """p (cloud-bound parent) and q compete for E1's one cb slot; p's append bids in epoch 1 on C's leaf."""
    svc = table(s=0.25)
    cb = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), TOPO, fed0=True)
    cap = {"vm1": 1.0, "vm2": 0.0, "vm3": 2.0, "vm4": 2.0}  # E1 cb recipe = 4 x 0.25 = 1.0 s: one slot
    p = arr("p", "cqi_chain", "E1", parent_value, 0.1, menu=cb)
    q = arr("q", "cqi_chain", "E1", 1.0, 0.2, menu=cb)
    dag = routes.TEMPLATES["cqi_chain"]()
    last = dag.get_stage(routes.tier_segments(dag)["cloud"][-1])
    new = dataclasses.replace(last, id=f"{last.id}_app", metadata=dict(last.metadata))
    (leaf,) = routes.admissible_routes(routes.RouteRequest("cqi_chain", "E1"), TOPO, fragment=cb[0])
    f = arr("p.a", "cqi_chain", "E1", 5.0, 2.1, menu=[leaf], parent="p", stages=(new,))
    eps = window([[p, q], [f]], cap, svc)
    for ep in eps:  # the fragment recipe joins C's leaf recipe set at tick 1, as the host logs it
        c = ep.hosts["C"]
        rcp = export.block_recipes(TOPO, {}, TPD, [(leaf, [new])])[("C", "all")]
        ep.hosts["C"] = dataclasses.replace(c, recipes={("C", "all"): c.recipes[("C", "all")] + rcp})
    return eps


def test_fragment_bounded_by_parent():
    eps = _fragment_window(parent_value=0.1)
    w, won = hs.solve_hind(eps, K=2, tpd=TPD)
    # Unconstrained, q (1.0) plus the fragment (5.0) would win 6.0; z_frag <= z_parent forces p with it.
    assert w == pytest.approx(5.1) and set(won) == {"p", "p.a"}
    # A fragment whose parent is never admitted is never admitted, in hindsight or by the myopic rule.
    eps0 = _fragment_window(parent_value=0.1)
    eps0[0].hosts["E1"] = dataclasses.replace(eps0[0].hosts["E1"], arrivals=[
        dataclasses.replace(a, menu=[]) if a.req_id == "p" else a for a in eps0[0].hosts["E1"].arrivals])
    assert hs.solve_hind(eps0, K=2, tpd=TPD) == (pytest.approx(1.0), {"q": "cqi_chain/E1/E1/cb"})
    myo, myo_won = hs.solve_myo(eps, K=2, tpd=TPD)
    assert "p.a" not in myo_won and myo == pytest.approx(1.0)  # myopic takes q, so its own state has no parent
    assert hs.m_k(eps, K=2, tpd=TPD) == pytest.approx(4.1)


# ---------------------------------------------------------------- replay report


def test_replay_reports_m_k_and_hind_minus_dep(tmp_path):
    from tests.test_replay import CAP, logged_run
    from src.measurement.epoch_log import write_manifest

    logged_run(tmp_path, cap=CAP, epochs=6, per_epoch=4)
    write_manifest(tmp_path, {"tokens_per_demand": TPD})
    _, totals = replay.replay_run(tmp_path, hindsight_k=3)
    eps = replay.load_epochs(tmp_path)
    windows = [eps[0:3], eps[3:6]]
    assert totals["hindsight_windows"] == 2
    assert totals["m_k"] == pytest.approx(sum(hs.m_k(w, K=3, tpd=TPD) for w in windows))
    w_dep = sum(hs.w_dep(w) for w in windows)
    assert totals["w_hind_minus_w_dep"] == pytest.approx(sum(hs.w_hind(w, K=3, tpd=TPD) for w in windows) - w_dep)
    assert totals["m_k"] >= -1e-6
    assert "m_k" not in replay.replay_run(tmp_path)[1]  # off unless asked


def test_replay_windows_cover_the_measured_epochs_only_and_report_the_share_of_w_myo(tmp_path):
    """M_K is summed over windows of the measured epochs (the generators' warm-up end to their end), not every
    logged epoch, and divided by the sum of the per-epoch optima W_myo over the same windows."""
    import json

    from tests.test_replay import CAP, logged_run
    from src.measurement.epoch_log import write_manifest

    logged_run(tmp_path, cap=CAP, epochs=7, per_epoch=4)
    write_manifest(tmp_path, {"tokens_per_demand": TPD})
    for o in ("E1", "E2"):  # epochs at 1000 + 2k: warm-up to 1002 (k0 1), measurement 8 s (epochs 1 to 4)
        (tmp_path / f"gen-{o}.json").write_text(json.dumps({"origin": o, "t0": 1000.0, "warmup": 2.0,
                                                            "duration": 8.0, "epoch_t0": 1000.0, "epoch_s": 2.0}))
    _, totals = replay.replay_run(tmp_path, hindsight_k=2)
    eps = replay.load_epochs(tmp_path)
    windows = [eps[1:3], eps[3:5]]
    assert totals["hindsight_windows"] == 2 and totals["hindsight_epochs"] == [1, 4]
    assert totals["m_k"] == pytest.approx(sum(hs.m_k(w, K=2, tpd=TPD) for w in windows))
    assert totals["w_myo"] == pytest.approx(sum(hs.w_myo(w, K=2, tpd=TPD) for w in windows)) and totals["w_myo"] > 0
    assert totals["m_k_share_of_w_myo"] == pytest.approx(totals["m_k"] / totals["w_myo"])
