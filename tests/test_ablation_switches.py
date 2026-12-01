"""V10: one switch per ablation of 15 section 3.3, read from the section 3.3 flag names.

MKT0 ``ALLOCATOR=capacity_first_fit``: prices and value test off; the origin edge's
route if every block on it has budget, else the other edge's; atomic reserve kept.
FED0 ``FEDERATION=off``: only the origin-edge route (plus C if cloud-bound); value
test against the own edge block price plus C's logged reserve price; same atomic
reserve against live host budgets. LED0 ``RESERVATION_LEDGER=off``: no hold and no
within-epoch decrement, admission against tick-k counts only. GOV0
``GOVERNANCE=off``: caps removed from menus, tags still drawn, would-be violations
counted. PX0 ``PRICES=fixed``: block prices fixed at reserve for the whole run.
F2-off is not built (PI; 15 F-8). SL (``ARM=SL``) is stream B's (V10s): recorded only.
"""

import copy
import json
from pathlib import Path

import pytest

from src.broker import admission as adm
from src.market import export, pricing, routes
from src.market.ablation import Flags
from src.measurement import epoch_log
from tests.test_export import TPD, _table
from tests.test_route_admission import CAP, RTT, TOPO, Clock, offered

ROOT = Path(__file__).resolve().parents[1]


def hosts_with(flags=Flags(), cap=None, epoch=0, clock=None):
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    clock = clock or Clock()
    hosts = {d: adm.DomainHost(d, TOPO, dict(CAP if cap is None else cap), _table(), rec, tokens_per_demand=TPD,
                               now=clock, run_id="t", flags=flags) for d in ("E1", "E2", "C")}
    for h in hosts.values():
        h.tick(epoch)
    return hosts


def view_of(hosts):
    return adm.epoch_view(hosts, TOPO, _table(), RTT, TPD)


def test_flags_from_env_names_and_defaults():
    f = Flags.from_env({})
    assert f == Flags() and not (f.mkt0 or f.fed0 or f.led0 or f.gov0 or f.px0)
    # The composes declare every flag as ``${X:-}``: an empty value is the default.
    assert Flags.from_env({k: "" for k in Flags().record()}) == Flags()
    f = Flags.from_env({"ALLOCATOR": "capacity_first_fit", "FEDERATION": "off", "RESERVATION_LEDGER": "off",
                        "GOVERNANCE": "off", "PRICES": "fixed", "ARM": "SL2", "SPLIT": "equal"})
    assert f.mkt0 and f.fed0 and f.led0 and f.gov0 and f.px0 and f.sl and f.split0
    with pytest.raises(ValueError):
        Flags.from_env({"FEDERATION": "of"})
    with pytest.raises(ValueError):
        Flags(prices="frozen")


def test_an_unknown_arm_is_refused_never_run_as_dep():
    for bad in ("SL", "sl2", "DEP"):
        with pytest.raises(ValueError, match="ARM"):
            Flags(arm=bad)
        with pytest.raises(ValueError, match="ARM"):
            Flags.from_env({"ARM": bad})
    assert Flags(arm="SL2").sl and Flags(arm="").arm == ""


def test_split0_exports_the_equal_split_whatever_the_offered_shares():
    """SPLIT0 (SPLIT=equal): an edge splits its F2 counts equally, not by the previous epoch's offered shares, so
    the split rule's share of the exposure term is measured against DEP's."""
    from src.market.export import split_export

    assert split_export(10.0, [1.0], [1.0], (1.0, 1.0)) == (5, 5)
    shares = (3.0, 1.0)
    on, off = hosts_with(), hosts_with(Flags(split="equal"))
    e = {f: h["E1"].tick(1, weights=shares) for f, h in (("dep", on), ("split0", off))}
    assert e["split0"].export == hosts_with()["E1"].tick(1, weights=(1.0, 1.0)).export
    assert e["split0"].export != e["dep"].export and e["split0"].weights == (1.0, 1.0)


def test_px0_prices_constant():
    # Under load the posted prices move; under PX0 they stay at the reserve (g = 1 at u = 0) all run.
    for flags in (Flags(), Flags(prices="fixed")):
        hosts = hosts_with(flags)
        reserve0 = dict(hosts["E1"].reserve_prices)
        seen = []
        for k in range(3):
            if k:
                for h in hosts.values():
                    h.tick(k)
            seen.append(dict(view_of(hosts).prices))
            hosts["E1"].admit(offered(f"r{k}"), view_of(hosts), hosts)  # never released: used grows
        if flags.px0:
            assert seen[0] == seen[1] == seen[2]
            assert {b: p for b, p in seen[0].items() if b[0] == "E1"} == reserve0
            assert hosts["E1"].tick(3).prices == reserve0
        else:
            assert seen[1] != seen[0]


def test_fed0_offers_origin_route_only():
    hosts = hosts_with(Flags(federation="off"), cap={**CAP, "vm3": 3.0, "vm4": 3.0})
    for o in ("E1", "E2"):  # load C, so its posted price rises above its reserve at the next tick
        hosts[o].admit(offered(f"w{o}", origin=o), view_of(hosts), hosts)
    for h in hosts.values():
        h.tick(1)
    c = ("C", "all")
    assert hosts["C"].prices[c] > hosts["C"].reserve_prices[c]
    view = view_of(hosts)
    assert view.prices[c] == hosts["C"].prices[c]  # FED0 changes the menu only: C at its posted price
    view.prices[("E1", "cb")] = view.prices[("E2", "cb")] + 1.0  # posted would route E1's request via E2
    arrival, d = hosts["E1"].admit(offered("r"), view, hosts)
    assert [m.route_id for m in arrival.menu] == ["cqi_chain/E1/E1/cb"]
    assert d.route_id == "cqi_chain/E1/E1/cb"
    assert d.price_paid == pytest.approx(view.prices[("E1", "cb")] + hosts["C"].prices[c])
    # Manipulation check: the non-origin-edge fraction is zero over both origins and templates.
    for i, (o, t) in enumerate([("E1", "ran_entangled"), ("E2", "cqi_chain"), ("E2", "ran_entangled")]):
        a, d = hosts[o].admit(offered(f"m{i}", template=t, origin=o), view, hosts)
        assert all(m.route_id.split("/")[2] == o for m in a.menu) and len(a.menu) == 1
    # The value test still applies (fresh hosts: the requests above spent E2's live budget).
    hosts = hosts_with(Flags(federation="off"), cap={**CAP, "vm3": 3.0, "vm4": 3.0})
    view = view_of(hosts)
    assert hosts["E2"].admit(offered("p", origin="E2", value=0.0), view, hosts)[1].reject_reason == "priced_out"


def test_mkt0_definition_matches_15():
    hosts = hosts_with(Flags(allocator="capacity_first_fit"))
    view = view_of(hosts)
    view.prices[("E1", "cb")] = 1e9  # prices are off: the origin edge's route regardless
    _, d = hosts["E1"].admit(offered("r1", value=1e-9), view, hosts)  # no value test either
    assert d.route_id == "cqi_chain/E1/E1/cb" and d.reject_reason is None and d.price_paid is None
    # The origin edge is out of budget: the other edge's route.
    hosts = hosts_with(Flags(allocator="capacity_first_fit"), cap={**CAP, "vm1": 0.0})
    _, d = hosts["E1"].admit(offered("r2", value=1e-9), view_of(hosts), hosts)
    assert d.route_id == "cqi_chain/E1/E2/cb"
    # Atomic reserve kept: C refuses, the edge hold is aborted.
    hosts = hosts_with(Flags(allocator="capacity_first_fit"))
    for i in range(hosts["C"].budget[("C", "all")]):
        hosts["C"].reserve(("C", "all"), f"x{i}", 0)
    e1 = dict(hosts["E1"].budget)
    _, d = hosts["E1"].admit(offered("r3"), view_of(hosts), hosts)
    assert d.reject_reason == "capacity" and hosts["E1"].budget == e1 and not hosts["E1"]._holds
    # Menus are unchanged: deadline and caps still bind.
    assert hosts["E1"].admit(offered("r4", deadline_ms=1.0), view_of(hosts), hosts)[1].reject_reason == "deadline"




DEPF, MKT0 = Flags(allocator="posted_first_fit"), Flags(allocator="capacity_first_fit")


def decide(flags, r, cap=None, prices=None):
    hosts = hosts_with(flags, cap=cap)
    view = view_of(hosts)
    view.prices.update(prices or {})
    return hosts[r.origin].admit(r, view, hosts)[1]


def test_depf_routes_as_mkt0_and_admits_as_dep():
    # DEPF: MKT0's route choice (origin edge first among routes with room), then DEP's value test on that route.
    assert Flags.from_env({"ALLOCATOR": "posted_first_fit"}).depf and not DEPF.mkt0 and not MKT0.depf
    p = dict(view_of(hosts_with()).prices)
    p[("E1", "cb")] = p[("E2", "cb")] + 1.0  # posted routes E1's request via E2
    own, other = p[("E1", "cb")] + p[("C", "all")], p[("E2", "cb")] + p[("C", "all")]
    assert decide(Flags(), offered("r0"), prices=p).route_id == "cqi_chain/E1/E2/cb"
    d = decide(DEPF, offered("r1"), prices=p)
    assert d.route_id == "cqi_chain/E1/E1/cb" and d.price_paid == pytest.approx(own)
    # The value covers the cheaper other-edge route but not the origin route: priced out, no fall-through.
    assert decide(Flags(), offered("r2", value=other + 0.5), prices=p).route_id == "cqi_chain/E1/E2/cb"
    d = decide(DEPF, offered("r3", value=other + 0.5), prices=p)
    assert d.route_id is None and d.reject_reason == "priced_out"
    # The origin edge is out of budget: the other edge's route, at its posted price.
    d = decide(DEPF, offered("r4"), cap={**CAP, "vm1": 0.0})
    assert d.route_id == "cqi_chain/E1/E2/cb" and d.price_paid is not None


def test_depf_no_room_reasons_match_mkt0():
    cases = [({**CAP, "vm1": 0.0, "vm2": 0.0}, offered("c")),  # no route fits
             (CAP, offered("d", deadline_ms=1.0)),  # empty menu
             ({**CAP, "vm1": 0.0}, offered("s", sovereign=True))]  # the cap removed the only route with room
    got = [(decide(DEPF, r, cap=c).reject_reason, decide(MKT0, r, cap=c).reject_reason) for c, r in cases]
    assert got == [("capacity",) * 2, ("deadline",) * 2, ("sovereignty",) * 2]

def test_led0_definition_matches_15():
    cap = {**CAP, "vm2": 0.0}  # E1's own edge is the only route; it exports one cloud-bound slot
    for flags in (Flags(), Flags(reservation_ledger="off")):
        hosts = hosts_with(flags, cap=cap)
        view = view_of(hosts)
        assert view.counts[("E1", "cb")] == 1
        ds = [hosts["E1"].admit(offered(f"r{i}"), view, hosts)[1] for i in range(3)]
        e1 = hosts["E1"]
        if flags.led0:  # admission against tick-k counts only: every arrival passes, nothing decrements
            assert all(d.route_id == "cqi_chain/E1/E1/cb" for d in ds)
            assert e1.budget == e1.counts and not e1._holds
            assert e1.work.outstanding("vm1") == pytest.approx(3 * 0.284)  # over-commitment written to O_v
        else:
            assert [d.reject_reason for d in ds] == [None, "capacity", "capacity"]
            assert e1.budget[("E1", "cb")] == 0
    # A refused count is still refused: a block exported at zero admits nothing.
    hosts = hosts_with(Flags(reservation_ledger="off"), cap={**CAP, "vm1": 0.0, "vm2": 0.0})
    assert hosts["E1"].admit(offered("z"), view_of(hosts), hosts)[1].reject_reason == "capacity"


def test_gov0_removes_caps_only():
    reqs = [offered("s1", sovereign=True), offered("n1"), offered("s2", origin="E2", sovereign=True),
            offered("n2", template="ran_entangled", origin="E2")]
    out = {}
    for flags in (Flags(), Flags(governance="off")):
        hosts = hosts_with(flags)
        view = view_of(hosts)
        view.prices[("E1", "cb")] = view.prices[("E2", "cb")] + 1.0
        res = [hosts[r.origin].admit(r, view, hosts) for r in reqs]
        out[flags.gov0] = (res, view.prices, {d: h.counts for d, h in hosts.items()})
    (dflt, p0, c0), (gov, p1, c1) = out[False], out[True]
    assert p0 == p1 and c0 == c1  # prices and exports untouched
    for r, (a0, _), (a1, _) in zip(reqs, dflt, gov):
        if r.sovereign:  # tags still drawn; the cap is gone from the menu
            assert a1.sovereign and len(a1.menu) == 2 and len(a0.menu) == 1
        else:
            assert a0.menu == a1.menu
    assert dflt[0][1].route_id == "cqi_chain/E1/E1/cb" and gov[0][1].route_id == "cqi_chain/E1/E2/cb"
    # Would-be violations counted: a sovereign request admitted off its origin edge.
    assert adm.would_be_violations([a for a, _ in dflt], [d for _, d in dflt]) == 0
    assert adm.would_be_violations([a for a, _ in gov], [d for _, d in gov]) == 1


def test_switches_recorded_in_flags_and_log(tmp_path):
    flags = Flags.from_env({"ALLOCATOR": "capacity_first_fit", "GOVERNANCE": "off", "PRICES": "fixed"})
    epoch_log.write_flags(tmp_path, flags.record())
    on_disk = json.loads((tmp_path / "flags.json").read_text())
    assert on_disk == {"ALLOCATOR": "capacity_first_fit", "FEDERATION": "on", "RESERVATION_LEDGER": "on",
                       "GOVERNANCE": "off", "PRICES": "fixed", "ARM": "", "DATA_PLANE": "direct",
                       "CENTRE_DOMAIN": "third_party", "ROOM": "live", "SPLIT": "offered"}
    hosts = hosts_with(flags)
    rec = hosts["C"].tick(1)
    assert rec.flags == flags.record() and rec.reserve_prices == hosts["C"].reserve_prices
    log = epoch_log.EpochLog(tmp_path, "C")
    log.write(rec)
    (back,) = epoch_log.read_epochs(log.path)
    assert back.flags == flags.record() and back.reserve_prices == rec.reserve_prices
    # Older lines without the fields still read.
    d = epoch_log.to_json(rec)
    del d["flags"], d["reserve_prices"]
    assert epoch_log.from_json(d).flags == {}


def test_flags_recorded_in_run_flags(tmp_path):
    # flags.json is the run's flags record (C-S7): other packages' keys (kappa, p_sov) survive the switches.
    (tmp_path / "flags.json").write_text(json.dumps({"kappa": 2.5}))
    epoch_log.write_flags(tmp_path, Flags(federation="off").record())
    got = json.loads((tmp_path / "flags.json").read_text())
    assert got["kappa"] == 2.5 and got["FEDERATION"] == "off"


def _components(flags, base):
    """One recorded epoch (tick 1 of ``base``) replayed under ``flags``: each component of 15 section 3.3."""
    hosts = copy.deepcopy(base)
    for h in hosts.values():
        h.flags = flags
    recs = {d: h.tick(1) for d, h in hosts.items()}
    view = view_of(hosts)
    reqs = [offered("s", sovereign=True), offered("n"), offered("lo", value=1e-9),
            offered("e", template="ran_entangled", origin="E2"), offered("n2", origin="E2")]
    res = [hosts[r.origin].admit(r, view, hosts) for r in reqs]
    admitted = {b: sum(1 for _, x in res if x.route_id and b in dict.fromkeys(_blocks(x.route_id))) for b in view.counts}
    return {
        "export": {d: (r.export, r.used, r.full) for d, r in recs.items()},
        "prices": {d: r.prices for d, r in recs.items()},
        "menus": [a.menu for a, _ in res],
        "view_prices": view.prices,
        "ledger": {b: hosts[b[0]].budget[b] == view.counts[b] - n for b, n in admitted.items()},
        "rule": [(x.route_id, x.price_paid, x.reject_reason) for _, x in res],
    }


def _blocks(route_id):
    t, o, e, kind = route_id.split("/")
    return [(e, kind)] + ([(TOPO.edges[e].parent, "all")] if kind == "cb" else [])


def test_each_flag_changes_only_its_component():
    base = hosts_with(cap={**CAP, "vm3": 3.0, "vm4": 3.0})
    for r in (offered("w1"), offered("w2", origin="E2")):  # never released: congestion at tick 1
        base[r.origin].admit(r, view_of(base), base)
    ref = _components(Flags(room="tick"), base)  # on the tick counts the allocator switches decide apart here
    own = {Flags(allocator="capacity_first_fit", room="tick"): {"rule"},
           Flags(allocator="posted_first_fit", room="tick"): {"rule"},
           Flags(federation="off", room="tick"): {"menus"},
           Flags(reservation_ledger="off", room="tick"): {"ledger"},
           Flags(governance="off", room="tick"): {"menus"},
           Flags(prices="fixed", room="tick"): {"prices", "view_prices"},
           Flags(): {"rule"}}  # ROOM=live: the room test reads the live budget
    for flags, named in own.items():
        got = _components(flags, base)
        changed = {k for k in ref if got[k] != ref[k]}
        assert named <= changed, (flags, changed)        # the flag moves its component ...
        assert changed <= named | {"rule"}, (flags, changed)  # ... and nothing else upstream of the decisions


def test_f2_off_removed():
    # The PI dropped the F2-off arm (12:103; 15 F-8): no flag, no compose variable, no switch in src.
    assert not any("F2" in k for k in Flags().record())
    for compose in ("docker-compose.vm.yaml", "docker-compose.vm-ablation.yaml"):
        text = (ROOT / "deploy" / compose).read_text()
        assert "F2=" not in text and "F2_" not in text
    for p in (ROOT / "src").rglob("*.py"):
        text = p.read_text()
        assert "F2=off" not in text and "F2_OFF" not in text and "f2_off" not in text, p


DEPR = Flags(allocator="posted_random_fit")


def test_depr_is_depf_with_two_edges():
    """DEPR (the reallocation-storm papers' random strategy on DEPF): origin edge first, an overflow to an edge drawn
    uniformly among the other edges with room, DEP's value test. With one other edge it decides as DEPF."""
    assert Flags.from_env({"ALLOCATOR": "posted_random_fit"}).depr and not DEPR.depf and not DEPR.mkt0
    p = dict(view_of(hosts_with()).prices)
    p[("E1", "cb")] = p[("E2", "cb")] + 1.0
    other = p[("E2", "cb")] + p[("C", "all")]
    for r, kw in ((offered("r1"), {"prices": p}), (offered("r3", value=other + 0.5), {"prices": p}),
                  (offered("r4"), {"cap": {**CAP, "vm1": 0.0}}), (offered("c"), {"cap": {**CAP, "vm1": 0.0, "vm2": 0.0}})):
        a, b = decide(DEPR, r, **kw), decide(DEPF, r, **kw)
        assert (a.route_id, a.reject_reason, a.price_paid) == (b.route_id, b.reject_reason, b.price_paid)


def test_depr_overflow_edge_is_uniform_among_edges_with_room_and_replays():
    from collections import Counter
    from types import SimpleNamespace as R

    from src.market.allocators import PostedRandomFitAllocator

    menu = [R(edge=e, blocks=((e, "cb"),), name=f"{e}/{i}") for e in ("E1", "E2", "E3", "E4", "E5") for i in (0, 1)]
    room = {("E1", "cb"): 0, ("E2", "cb"): 1, ("E3", "cb"): 1, ("E4", "cb"): 1, ("E5", "cb"): 0}  # origin E1 full
    feasible = [r for r in menu if room[r.blocks[0]]]
    pick = lambda req: PostedRandomFitAllocator()._order(req, feasible)[0]
    reqs = [R(req_id=f"r{i:06d}", value=1.0 + i / 7, origin="E1") for i in range(3000)]
    got = Counter(pick(q).edge for q in reqs)
    assert set(got) == {"E2", "E3", "E4"} and all(900 < n < 1100 for n in got.values())  # E5 has no room
    assert all(pick(q).name.endswith("/0") for q in reqs)  # the edge's first menu route
    assert [pick(q).name for q in reqs[:50]] == [pick(q).name for q in reqs[:50]]  # seeded by the request: replays
    home = [r for r in menu if r.edge in ("E1", "E3")]
    assert all(pick_.edge == "E1" for pick_ in (PostedRandomFitAllocator()._order(q, home)[0] for q in reqs[:50]))


def test_fed0_prices_the_remaining_routes_as_depr():
    """FED0 on DEPR changes the menu only: under the same load every block of the remaining routes carries DEPR's
    price (the cloud's posted price, not its reserve)."""
    views = {}
    for name, flags in (("depr", DEPR), ("fed0", Flags(allocator="posted_random_fit", federation="off"))):
        hosts = hosts_with(flags, cap={**CAP, "vm3": 3.0, "vm4": 3.0})
        for o in ("E1", "E2"):
            hosts[o].admit(offered(f"w{o}", origin=o), view_of(hosts), hosts)
        for h in hosts.values():
            h.tick(1)
        views[name] = view_of(hosts).prices
    assert views["fed0"] == views["depr"] and views["fed0"][("C", "all")] > hosts["C"].reserve_prices[("C", "all")]
