"""V9: fragments and revocations in admission, posted and exact arms (F-3; 15 section 1 Dynamic; 16 sections 2-3).

An append is a new request bid in the epoch after its event, with a one-route
menu inside the parent's nested family (a C-only leaf for a cloud-bound parent,
the parent edge's edge-only block for ran-entangled); no edge-only parent
becomes cloud-bound. A revocation skips one remaining stage: its successors
take its predecessor's output, the stage leaves O_v at once, the slot stays
held and the epoch budget does not move; the release is logged on the next
tick's line and the freed work re-enters through the next export.
"""

import dataclasses
import itertools
import random

import pytest

from scripts.replay import replay
from src.broker import admission as adm
from src.market import exact, export, routes
from src.measurement.epoch_log import EpochLog, read_run
from src.workload import schedules as ws
from tests.test_export import TPD, _table
from tests.test_route_admission import CAP, RTT, TOPO, Clock, federation, offered


def route_of_decision(request, decision):
    return next(r for r in routes.admissible_routes(request, TOPO) if adm.route_id(r) == decision.route_id)


def w5(view, template=None, *, seed=0, n=40):
    """W5 requests (of one template, or the default mix), every one with an event (f = 1), from the generator."""
    w = ws.workload("W5", lam_star=6.0, f=1.0)
    if template is not None:
        w["mix"] = ws.Piecewise(((0, {template: 1.0}),))
    reqs = ws.offered_sequence(duration_s=n / 6.0, topology=TOPO, service_s=view.stage_s, rtt_min_s=RTT,
                               kappa=1.0, substreams=ws.Substreams(seed), **w)
    return [dataclasses.replace(r, deadline_ms=1e6, sovereign=False) for r in reqs]


def first(reqs, kind):
    return next(r for r in reqs if r.event.kind == kind)


# ---------------------------------------------------------------- revocations


def test_revoke_rewires_successor_to_predecessor():
    dag = routes.TEMPLATES["cqi_chain"]()
    out = adm.skip_stage(dag, "ric_validate")
    assert "ric_validate" not in out and "ric_validate" in dag  # the template is untouched
    assert out.predecessors("nrt_aggregate") == ["ric_predict"]  # ric_predict's output goes to nrt_aggregate
    assert out.successors("ric_predict") == ["nrt_aggregate"]
    assert out.topological_sort() == [s for s in dag.topological_sort() if s != "ric_validate"]
    fan = adm.skip_stage(routes.TEMPLATES["anomaly_sp"](), "ric_fuse")  # four inputs, one consumer
    assert sorted(fan.predecessors("ric_classify")) == ["cu_cp_signaling", "cu_up_traffic", "du_metrics", "du_rf_meas"]


def test_revocation_removes_stage_from_ledger_now():
    hosts, view, _ = federation()
    _, d = hosts["E1"].admit(offered("r1"), view, hosts)
    e1, c = hosts["E1"], hosts["C"]
    o0, budget0, c0 = e1.work.outstanding("vm1"), dict(e1.budget), {v: c.work.outstanding(v) for v in ("vm3", "vm4")}
    s = _table()["vm1"][export.stage_key(routes.TEMPLATES["cqi_chain"]().get_stage("ric_validate"), TPD)]
    assert adm.revoke_stage(hosts, "r1", "ric_validate") is True
    assert e1.work.outstanding("vm1") == pytest.approx(o0 - s)  # O_v drops at once
    assert e1.budget == budget0  # F-1: the epoch budget does not move
    assert "r1" in e1.live[("E1", "cb")] and "r1" in c.live[("C", "all")]  # the slot stays held until completion
    assert {v: c.work.outstanding(v) for v in ("vm3", "vm4")} == c0
    # A stage already completed (or never committed) is not revoked twice.
    assert adm.revoke_stage(hosts, "r1", "ric_validate") is False
    e1.complete_stage("r1", "ric_predict")
    assert adm.revoke_stage(hosts, "r1", "ric_predict") is False
    assert d.route_id == "cqi_chain/E1/E1/cb"


def test_revoke_releases_capacity_next_epoch():
    # vm1 = 0.5 thread-s: after r1 (0.284 s) the residual 0.216 s holds no further cloud-bound pipeline;
    # revoking ric_predict (0.103 s) leaves 0.319 s, room for one more at the next tick.
    cap = {**CAP, "vm1": 0.5}
    hosts, view, (table, rtt, clock) = federation(cap=cap)
    hosts["E1"].admit(offered("r1"), view, hosts)
    ctl, cview, _ = federation(cap=cap)
    ctl["E1"].admit(offered("r1"), cview, ctl)
    assert adm.revoke_stage(hosts, "r1", "ric_predict")
    assert hosts["E1"].budget == ctl["E1"].budget  # nothing re-enters within the epoch
    clock.t += 2.0
    rec, ref = hosts["E1"].tick(1), ctl["E1"].tick(1)
    assert rec.residuals_s["vm1"] > ref.residuals_s["vm1"]
    assert rec.export[("E1", "cb")] > ref.export[("E1", "cb")]  # the freed work re-enters through the next export
    assert [(x["req_id"], x["stage_id"], x["kind"]) for x in rec.releases] == [("r1", "ric_predict", "revoke")]
    assert hosts["E1"].tick(2).releases == []  # logged once, on the tick after the release


# ---------------------------------------------------------------- appends


def test_fragment_menu_is_one_route_in_family():
    fam = routes.leaf_family(TOPO, routes.TEMPLATES)
    assert routes.is_laminar(fam)
    for template in routes.TEMPLATES:
        for origin in TOPO.edges:
            req = routes.RouteRequest(template, origin)
            for parent in routes.admissible_routes(req, TOPO):
                menu = routes.admissible_routes(req, TOPO, fragment=parent)
                assert len(menu) == 1 and menu[0].kind == "frag"
                (leaf,) = menu
                want = ((parent.blocks[-1][0], "all"),) if parent.kind == "cb" else ((parent.edge, "eo"),)
                assert leaf.blocks == want
                member = {b for b, keys in fam.items() if leaf.key in keys}
                assert member == set(leaf.blocks)  # one block: {C} or {E_eo}
                # Upward closed: every block containing the leaf's block is a member (16 section 2.2).
                assert all(b in member for b, keys in fam.items() if any(fam[m] <= keys for m in member))


def test_append_is_rebid_not_reserved():
    clock = Clock()
    hosts, view, (table, rtt, _) = federation(clock=clock)
    parent = dataclasses.replace(first(w5(view, "cqi_chain"), "append"), origin="E1")
    _, d = hosts["E1"].admit(parent, view, hosts)
    assert d.route_id is not None
    snap = {dom: (dict(h.budget), {v: h.work.outstanding(v) for v in h.vms}) for dom, h in hosts.items()}
    frag = adm.append_fragment(parent.event, route_of_decision(parent, d), 0, TOPO)
    assert frag.epoch == 1 and frag.route.blocks == (("C", "all"),) and frag.request.parent_id == parent.req_id
    # The event reserves nothing: budgets and O_v are as before.
    assert {dom: (dict(h.budget), {v: h.work.outstanding(v) for v in h.vms}) for dom, h in hosts.items()} == snap
    with pytest.raises(ValueError, match="epoch"):
        hosts["E1"].admit(frag, view, hosts)  # not in the event's epoch
    clock.t += 2.0
    recs = {dom: h.tick(1, fragments=[frag]) for dom, h in hosts.items()}
    frag_rec = export.block_recipes(TOPO, {}, TPD, [(frag.route, frag.stages)])[("C", "all")][0]
    assert frag_rec in recs["C"].recipes[("C", "all")]  # a pending fragment recipe makes C's block mixed
    view1 = adm.epoch_view(hosts, TOPO, table, rtt, TPD)
    c_before = sum(hosts["C"].work.outstanding(v) for v in hosts["C"].vms)
    a1, d1 = hosts["E1"].admit(frag, view1, hosts)
    assert d1.route_id == adm.route_id(frag.route) and d1.price_paid == pytest.approx(view1.prices[("C", "all")])
    assert a1.parent_id == parent.req_id and a1.agent_id == parent.agent_id and a1.stages == frag.stages
    assert [m.route_id for m in a1.menu] == [adm.route_id(frag.route)]
    s = sum(table[d1.stage_vms[st.id]][export.stage_key(st, TPD)] for st in frag.stages)
    assert sum(hosts["C"].work.outstanding(v) for v in hosts["C"].vms) == pytest.approx(c_before + s)
    assert set(d1.stage_vms) == {st.id for st in frag.stages}


def test_no_edge_only_parent_becomes_cloud_bound():
    hosts, view, (table, rtt, clock) = federation(cap={v: 20.0 for v in CAP})
    pending, parents = [], 0
    for p in (r for r in w5(view, "ran_entangled", n=60) if r.event.kind == "append"):
        _, d = hosts[p.origin].admit(p, view, hosts)
        assert d.route_id is not None
        parents += 1
        f = adm.append_fragment(p.event, route_of_decision(p, d), 0, TOPO)
        assert f.route.blocks == ((route_of_decision(p, d).edge, "eo"),)
        assert all(routes.TIER_OF_DOMAIN[s.metadata["domain"]] == "edge" for s in f.stages)
        pending.append(f)
    assert parents > 3
    clock.t += 2.0
    for h in hosts.values():
        h.tick(1, fragments=pending)
    view1 = adm.epoch_view(hosts, TOPO, table, rtt, TPD)
    c0 = (dict(hosts["C"].budget), {v: hosts["C"].work.outstanding(v) for v in hosts["C"].vms})
    for f in pending:  # values raised above the congested edge-only price: every fragment is admitted
        f = dataclasses.replace(f, request=dataclasses.replace(f.request, value=100.0))
        _, d = hosts[f.request.origin].admit(f, view1, hosts)
        assert d.route_id is not None and d.route_id.endswith("/frag")
    assert (dict(hosts["C"].budget), {v: hosts["C"].work.outstanding(v) for v in hosts["C"].vms}) == c0
    # A doctored append with a cloud-tier stage under an edge-only parent is refused at creation.
    p = next(r for r in w5(view, "ran_entangled") if r.event.kind == "append")
    smo = routes.TEMPLATES["cqi_chain"]().get_stage("smo_report")
    bad = dataclasses.replace(p.event, stages=(smo,))
    eo = routes.admissible_routes(p, TOPO)[0]
    with pytest.raises(ValueError, match="cloud-bound"):
        adm.append_fragment(bad, eo, 0, TOPO)


def test_exa_clears_fragments_on_their_one_route_menu():
    import asyncio

    clock = Clock()
    hosts, view, (table, rtt, _) = federation(clock=clock)
    parent = dataclasses.replace(first(w5(view, "cqi_chain"), "append"), origin="E1")
    _, d = hosts["E1"].admit(parent, view, hosts)
    frag = adm.append_fragment(parent.event, route_of_decision(parent, d), 0, TOPO)
    for h in hosts.values():
        h.tick(1, fragments=[frag])
    held = [adm.HeldArrival(frag, clock.t, 1)]
    for h in hosts.values():
        h.tick(2)
    out = asyncio.run(adm.exact_clear(1, held, hosts, TOPO, table, rtt, tokens_per_demand=TPD, delta_s=2.0,
                                      now=clock, poll_s=0.001))
    (a,), (dec,) = out.arrivals, out.decisions
    assert [m.route_id for m in a.menu] == [adm.route_id(frag.route)] and a.stages == frag.stages
    assert dec.route_id == adm.route_id(frag.route) and set(dec.stage_vms) == {s.id for s in frag.stages}
    with pytest.raises(ValueError, match="epoch"):
        asyncio.run(adm.exact_clear(0, [adm.HeldArrival(frag, clock.t, 0)], hosts, TOPO, table, rtt,
                                    tokens_per_demand=TPD, delta_s=2.0, now=clock, poll_s=0.001, wait_s=0.0))


def test_two_epoch_counterexample_reproduces():
    """05 Q5: one slot per epoch; epoch 1 has X (1) and Y1 (0.9), Y1's continuation Y2 (5) exists only if Y1 ran.

    The per-epoch exact rule takes X and never sees Y2 (welfare 1); hindsight with z_Y2 <= z_Y1 takes Y1 then Y2 (5.9).
    """
    block = ("C", "all")
    r = routes.Route("t", "E1", "E1", "frag", (block,))
    bids1 = [exact.Bid("X", "x", 1.0, (r,)), exact.Bid("Y1", "y", 0.9, (r,))]
    a1 = exact.solve_welfare(bids1, {block: 1})
    bids2 = [exact.Bid("Y2", "y", 5.0, (r,))] if a1.routes["Y1"] is not None else []  # appended only if Y1 ran
    myopic = a1.welfare + exact.solve_welfare(bids2, {block: 1}).welfare
    values = {"X": 1.0, "Y1": 0.9, "Y2": 5.0}
    best = max(sum(values[q] for q in pick) for n in range(4) for pick in itertools.combinations(values, n)
               if len({"X", "Y1"} & set(pick)) <= 1 and ("Y2" not in pick or "Y1" in pick))
    assert myopic == pytest.approx(1.0) and best == pytest.approx(5.9)


# ---------------------------------------------------------------- epoch log and replay


def dynamic_run(run_dir, *, epochs=6, per_epoch=8, seed=0):
    """A DEP run in process under W5 (f = 1): revocations applied at admission, appends bid the next epoch."""
    rng, clock, table = random.Random(seed), Clock(), _table()
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    cap = {"vm1": 1.5, "vm2": 1.5, "vm3": 0.4, "vm4": 0.4}
    hosts = {d: adm.DomainHost(d, TOPO, cap, table, rec, tokens_per_demand=TPD, now=clock, run_id="t")
             for d in ("E1", "E2", "C")}
    for h in hosts.values():
        h.tick(-1)
    reqs = w5(adm.epoch_view(hosts, TOPO, table, RTT, TPD), seed=seed, n=2 * epochs * per_epoch)[::-1]
    logs = {d: EpochLog(run_dir, d) for d in hosts}
    pending, live, stats = [], [], {"revoke": 0, "append": 0, "frag_admitted": 0}
    for k in range(epochs):
        clock.t = 1000.0 + 2.0 * k
        due = [f for f in pending if f.epoch == k]
        recs = {d: h.tick(k, fragments=due) for d, h in hosts.items()}
        recs = {d: dataclasses.replace(r, rtt_min_ms={next(iter(p - {d})): 1000 * s for p, s in RTT.items() if d in p})
                for d, r in recs.items()}
        view = adm.epoch_view(hosts, TOPO, table, RTT, TPD)
        lines = {d: ([], []) for d in hosts}
        batch = due + [reqs.pop() for _ in range(per_epoch)]
        for item in batch:
            clock.t += 0.05
            req = item.request if isinstance(item, adm.Fragment) else item
            a, d = hosts[req.origin].admit(item, view, hosts)
            lines[req.origin][0].append(a)
            lines[req.origin][1].append(d)
            if d.route_id is None:
                continue
            live.append(req.req_id)
            stats["frag_admitted"] += isinstance(item, adm.Fragment)
            ev = getattr(req, "event", None)
            if ev is not None and ev.kind == "revoke":
                stats["revoke"] += adm.revoke_stage(hosts, req.req_id, ev.stage_id)
            elif ev is not None:
                pending.append(adm.append_fragment(ev, route_of_decision(req, d), k, TOPO))
                stats["append"] += 1
            if rng.random() < 0.3 and live:
                rid = live.pop(rng.randrange(len(live)))
                for h in hosts.values():
                    h.release(rid)
        for d, log in logs.items():
            log.write(dataclasses.replace(recs[d], arrivals=lines[d][0], decisions=lines[d][1]))
    return stats


def test_parent_child_links_in_epoch_log(tmp_path):
    stats = dynamic_run(tmp_path)
    assert stats["append"] > 0 and stats["revoke"] > 0 and stats["frag_admitted"] > 0
    recs = read_run(tmp_path)
    first_seen = {}
    admitted = set()
    for r in recs:
        for a in r.arrivals:
            first_seen.setdefault(a.req_id, (r.epoch, a))
        admitted |= {d.req_id for d in r.decisions if d.route_id}
    frags = [(k, a) for k, a in first_seen.values() if a.parent_id is not None]
    assert frags
    for k, a in frags:
        pk, parent = first_seen[a.parent_id]
        assert pk < k and a.parent_id in admitted  # bid in a later epoch than an admitted parent
        assert a.agent_id == parent.agent_id and a.stages and len(a.menu) <= 1
    assert any(x["kind"] == "revoke" for r in recs for x in r.releases)


def test_replay_rebuilds_fragment_recipe_from_log(tmp_path):
    dynamic_run(tmp_path, seed=1)
    eps = replay.load_epochs(tmp_path)
    seen = 0
    for ep in eps:
        for h in ep.hosts.values():
            for a in h.arrivals:
                for m in a.menu:
                    if m.route_id.endswith("/frag"):
                        rec = replay.route_recipes(replay.route_of(m), a, TPD)
                        ((dom, counter),) = rec.items()
                        assert counter in ep.hosts[dom].recipes[m.blocks[0]]  # the host exported it as a recipe
                        seen += 1
    assert seen > 0
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    for r in results:
        assert r.failures == [], (r.epoch, r.failures)
    assert totals["w_dep"] > 0
