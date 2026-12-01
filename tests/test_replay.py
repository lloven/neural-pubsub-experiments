"""V8: replay of a logged run (08b section 3; 15 section 3.4).

Per epoch, from the merged host lines (and the clearer's ``exa`` line): W*(F) on
the true region (thread-second pools per VM, in-flight load included, binary
program), W*(P) on the exposed region (LP), W*(P) at the exact inner count
computed offline with no time budget, the posted rule replayed with fresh
prices (W_post) and what the arm admitted. Loss identity
W*(F) - W_dep = exposure + rule + staleness, exposure = inner + certification.
Gates V-1, V-2 and V-6 are checked per epoch and failures reported.
"""

import asyncio
import dataclasses
import itertools
import random

import pytest

from scripts.replay import replay
from src.broker import admission as adm
from src.market import export, routes
from src.market.ablation import Flags
from src.measurement.epoch_log import EpochLog
from src.workload.schedules import OfferedRequest
from tests.test_export import TPD, _table
from tests.test_route_admission import RTT, TOPO, Clock

TEMPLATES = list(routes.TEMPLATES)


def _hosts(cap, clock, table, c_budget_s=adm.CLOUD_COUNT_BUDGET_S, flags=Flags()):
    rec = export.block_recipes(TOPO, routes.TEMPLATES, TPD)
    return {d: adm.DomainHost(d, TOPO, cap, table, rec, tokens_per_demand=TPD, now=clock, run_id="t",
                              count_budget_s=c_budget_s if d == "C" else None, flags=flags)
            for d in ("E1", "E2", "C")}


def _rtt_ms(d):
    return {next(iter(p - {d})): 1000 * s for p, s in RTT.items() if d in p}


def logged_run(run_dir, *, cap, epochs=8, per_epoch=10, seed=0, completions=True, c_budget_s=adm.CLOUD_COUNT_BUDGET_S,
               flags=Flags()):
    """A synthetic DEP run in process (``flags``: its arm): ticks, posted admissions at both ingresses, completions
    inside epochs."""
    rng, clock, table = random.Random(seed), Clock(), _table()
    hosts = _hosts(cap, clock, table, c_budget_s, flags)
    logs = {d: EpochLog(run_dir, d) for d in hosts}
    live, released = [], 0
    for k in range(epochs):
        clock.t = 1000.0 + 2.0 * k
        recs = {d: dataclasses.replace(h.tick(k), rtt_min_ms=_rtt_ms(d)) for d, h in hosts.items()}
        view = adm.epoch_view(hosts, TOPO, table, RTT, TPD)
        lines = {d: ([], []) for d in hosts}
        for j in range(per_epoch):
            clock.t += 0.1
            origin = rng.choice(["E1", "E2"])
            req = OfferedRequest(f"r{k}-{j}", f"a{k}-{j}", None, rng.choice(TEMPLATES), origin, rng.random() < 0.3,
                                 1.5, round(rng.uniform(0.05, 1.5), 3), 1e6)
            a, d = hosts[origin].admit(req, view, hosts)
            lines[origin][0].append(a)
            lines[origin][1].append(d)
            if d.route_id:
                live.append(req.req_id)
            if completions and live and rng.random() < 0.4:  # a pipeline completes inside the epoch
                rid = live.pop(rng.randrange(len(live)))
                for h in hosts.values():
                    h.release(rid)
                released += 1
        for d, log in logs.items():
            log.write(dataclasses.replace(recs[d], arrivals=lines[d][0], decisions=lines[d][1]))
    return released


CAP = {"vm1": 1.5, "vm2": 1.5, "vm3": 0.25, "vm4": 0.25}  # both edges and C bind under 10 arrivals per epoch


def test_identities_on_logged_run_with_inepoch_completions(tmp_path):
    released = logged_run(tmp_path, cap=CAP)
    assert released > 0
    eps = replay.load_epochs(tmp_path)
    assert [e.epoch for e in eps] == list(range(8)) and all(set(e.hosts) == {"E1", "E2", "C"} for e in eps)
    # The posted rule's arrival order across both ingresses replays from the logged arrival times.
    assert all(a.t_arrival is not None for e in eps for h in e.hosts.values() for a in h.arrivals)
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    for r in results:
        assert r.failures == [], (r.epoch, r.failures)
        assert r.w_dep <= r.w_p + 1e-9 <= r.w_f + 2e-9  # V-1
        assert r.stale_prices == pytest.approx(0.0)  # in process every price is fresh: on the tick counts the replay is the live rule
    assert totals["w_f"] > totals["w_dep"] > 0  # binding, not vacuous
    assert totals["epochs_failed"] == 0


def test_replay_reports_gate_failures(tmp_path):
    logged_run(tmp_path, cap=CAP, epochs=2)
    (ep, _) = replay.load_epochs(tmp_path)
    # Doctor epoch 0: E1 admits more than it exported (an over-commitment the gates must catch).
    e1 = ep.hosts["E1"]
    rec = dataclasses.replace(e1, export={b: 0 for b in e1.export})
    won = [d for h in ep.hosts.values() for d in h.decisions if d.route_id and d.route_id.split("/")[2] == "E1"]
    assert won
    r = replay.replay_epoch(dataclasses.replace(ep, hosts={**ep.hosts, "E1": rec}), TPD)
    assert any(f.startswith("V-6") for f in r.failures) and any(f.startswith("V-1") for f in r.failures)


def test_loss_terms_sum_to_total(tmp_path):
    logged_run(tmp_path, cap=CAP, seed=3)
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    for r in results:
        assert r.exposure + r.rule + r.staleness == pytest.approx(r.w_f - r.w_dep)
        assert r.exposure >= -1e-9 and r.rule >= -1e-9
    for k in ("exposure", "rule", "staleness", "inner", "certification"):
        assert totals[k] == pytest.approx(sum(getattr(r, k) for r in results))
    assert totals["exposure"] + totals["rule"] + totals["staleness"] == pytest.approx(totals["w_f"] - totals["w_dep"])


def test_exposure_loss_split_into_inner_and_certification(tmp_path):
    # C's count search has no time (budget 0): it exports the certified Any-Fit floor, below the exact inner count.
    cap = {"vm1": 5.0, "vm2": 5.0, "vm3": 0.2, "vm4": 0.2}
    logged_run(tmp_path / "fb", cap=cap, per_epoch=14, seed=1, c_budget_s=0.0)
    results, totals = replay.replay_run(tmp_path / "fb", tokens_per_demand=TPD)
    assert any(not r.export_exact for r in results)
    for r in results:
        assert r.inner + r.certification == pytest.approx(r.exposure)
        assert r.inner >= -1e-9 and r.certification >= -1e-9
        assert r.w_p <= r.w_p_exact + 1e-9 <= r.w_f + 2e-9
        assert r.failures == [], (r.epoch, r.failures)
    assert totals["certification"] > 0  # the deployment's shortfall, reported apart from P1's inner exposure
    # With an exact count every epoch, the shortfall is zero and exposure is all inner.
    logged_run(tmp_path / "ex", cap=cap, per_epoch=14, seed=1, c_budget_s=None)
    results, totals = replay.replay_run(tmp_path / "ex", tokens_per_demand=TPD)
    assert all(r.export_exact for r in results) and totals["certification"] == pytest.approx(0.0)


def _route_items(rec_by_domain, route, template):
    """Per domain on the route: items (one per model stage) with their size on each VM of that domain."""
    dag = routes.TEMPLATES[template]()
    out = {}
    for dom, ids in adm.segments(dag, route):
        if dom == "local":
            continue
        rec = rec_by_domain[dom]
        vms = sorted(rec.capacity_s)
        for sid in ids:
            s = dag.get_stage(sid)
            if routes.stage_class(s) == "model":
                k = export.stage_key(s, TPD)
                out.setdefault(dom, []).append([rec.service_s[v][k] for v in vms])
    return out


def test_wstar_f_at_least_wstar_p(tmp_path):
    results = []
    for seed in range(4):
        logged_run(tmp_path / str(seed), cap=CAP, epochs=5, seed=seed)
        results += replay.replay_run(tmp_path / str(seed), tokens_per_demand=TPD)[0]
    assert all(r.w_f >= r.w_p - 1e-9 and r.w_f >= r.w_p_exact - 1e-9 for r in results)
    assert any(r.w_f > r.w_p + 1e-9 for r in results)  # exposure loss shows up on this layout (not vacuous)


def test_wstar_f_counts_inflight_load(tmp_path):
    # Admitted, unreleased pipelines carry O_v into later ticks: F_k is cut by C_v - O_v, not by C_v.
    logged_run(tmp_path, cap=CAP, completions=False)
    eps = [e for e in replay.load_epochs(tmp_path) if any(v > 0 for h in e.hosts.values() for v in h.outstanding_s.values())]
    assert eps
    gaps = []
    for ep in eps:
        fresh = {d: dataclasses.replace(h, residuals_s=dict(h.capacity_s)) for d, h in ep.hosts.items()}
        arrivals = [a for h in ep.hosts.values() for a in h.arrivals]
        loaded = replay.w_star_f(arrivals, ep.hosts, TPD)[0]
        gaps.append(replay.w_star_f(arrivals, fresh, TPD)[0] - loaded)
    assert min(gaps) >= -1e-9 and max(gaps) > 0


def test_wstar_f_matches_enumeration_on_tiny_epochs(tmp_path):
    logged_run(tmp_path, cap={"vm1": 0.8, "vm2": 0.8, "vm3": 0.15, "vm4": 0.15}, epochs=3, per_epoch=5, seed=7)
    for ep in replay.load_epochs(tmp_path):
        arrivals = [a for h in ep.hosts.values() for a in h.arrivals]
        menus = [[None] + [replay.route_of(m) for m in a.menu] for a in arrivals]
        best = 0.0
        for choice in itertools.product(*menus):
            items = {}
            for a, r in zip(arrivals, choice):
                if r is not None:
                    for dom, its in _route_items(ep.hosts, r, a.template).items():
                        items.setdefault(dom, []).extend(its)
            if all(export.packs([ep.hosts[d].residuals_s[v] for v in sorted(ep.hosts[d].capacity_s)], its)
                   for d, its in items.items()):
                best = max(best, sum(a.value for a, r in zip(arrivals, choice) if r is not None))
        r = replay.replay_epoch(ep, TPD)
        assert r.w_f == pytest.approx(best), ep.epoch
        assert r.w_f_solve_s >= 0.0  # U-4: solve time stored


def test_exa_line_merged_and_w_exa_equals_w_star_p(tmp_path):
    clock, table = Clock(), _table()
    hosts = _hosts(CAP, clock, table)
    logs = {d: EpochLog(tmp_path, d) for d in (*hosts, "exa")}
    rng = random.Random(5)
    for k in range(4):
        clock.t = 1000.0 + 2.0 * k
        held = [adm.HeldArrival(OfferedRequest(f"r{k}-{j}", f"a{k}-{j % 4}", None, rng.choice(TEMPLATES),
                                               rng.choice(["E1", "E2"]), rng.random() < 0.3, 1.5,
                                               round(rng.uniform(0.05, 1.5), 3), 1e6), clock.t, k)
                for j in range(10)]
        recs = {d: dataclasses.replace(h.tick(k + 1), rtt_min_ms=_rtt_ms(d)) for d, h in hosts.items()}
        for d, log in logs.items():
            if d != "exa":
                log.write(recs[d])
        out = asyncio.run(adm.exact_clear(k, held, hosts, TOPO, table, RTT, tokens_per_demand=TPD, delta_s=2.0,
                                          now=clock, poll_s=0.001))
        logs["exa"].write(out.record("t", clock.t))
    eps = replay.load_epochs(tmp_path)
    assert all(e.exa is not None and e.exa.epoch == e.epoch for e in eps)
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    for r in results:
        assert r.arm == "EXA" and r.failures == [], r.failures
        assert r.w_dep == pytest.approx(r.w_p) and r.w_p <= r.w_f + 1e-9
    assert totals["w_dep"] > 0


EXA_I_CAP = {v: 2 * c for v, c in CAP.items()}  # room for the second clearing, binding over both


def _exa_i_run(run_dir, tags=(1, 2, 3, 4), per_clearing=8, seed=7):
    """A synthetic EXA-I run in process: at each tag the hosts tick, then two clearings against the tag's ledger,
    the tick clearing (sub 0, the previous epoch's arrivals) and sub 1 (this epoch's first arrivals)."""
    clock, table = Clock(), _table()
    hosts = _hosts(EXA_I_CAP, clock, table)
    logs = {d: EpochLog(run_dir, d) for d in (*hosts, "exa")}
    rng = random.Random(seed)
    for k in tags:
        clock.t = 1000.0 + 2.0 * k
        for d, h in hosts.items():
            logs[d].write(dataclasses.replace(h.tick(k), rtt_min_ms=_rtt_ms(d)))
        used = {}
        for sub, epoch in ((0, k - 1), (1, k)):
            held = [adm.HeldArrival(OfferedRequest(f"r{k}.{sub}-{j}", f"a{j % 3}", None, rng.choice(TEMPLATES),
                                                   rng.choice(["E1", "E2"]), rng.random() < 0.3, 1.5,
                                                   round(rng.uniform(0.05, 1.5), 3), 1e6), clock.t, epoch)
                    for j in range(per_clearing)]
            out = asyncio.run(adm.exact_clear(epoch, held, hosts, TOPO, table, RTT, tokens_per_demand=TPD,
                                              delta_s=2.0, now=clock, poll_s=0.001, tag=k, sub=sub, used=used))
            logs["exa"].write(out.record("t", clock.t + sub))
            clock.t += 0.01


def _rewrite_exa(run_dir, f):
    import json

    path = run_dir / "epochs-exa.jsonl"
    path.write_text("".join(json.dumps(f(json.loads(x)), sort_keys=True) + "\n" for x in path.read_text().splitlines()))


def test_exa_i_lines_pool_by_tag_and_list_their_clearings(tmp_path):
    _exa_i_run(tmp_path)
    eps = replay.load_epochs(tmp_path)
    assert [e.epoch for e in eps] == [1, 2, 3, 4]
    for e in eps:
        assert [c.sub for c in e.clearings] == [0, 1] and all(c.export for c in e.clearings)
        assert [a.req_id for a in e.exa.arrivals] == [a.req_id for c in e.clearings for a in c.arrivals]
        assert [d.req_id for d in e.exa.decisions] == [d.req_id for c in e.clearings for d in c.decisions]
        assert (e.exa.ready, e.exa.t_clear, e.exa.t_tick) == (e.clearings[0].ready, e.clearings[0].t_clear,
                                                               e.clearings[0].t_tick)
    # the sub-1 clearing solved against the window less the tick clearing's awards
    e = eps[0]
    assert any(e.clearings[1].export[b] < e.clearings[0].export[b] for b in e.clearings[0].export)


def test_exa_i_run_gates_w_exa_per_clearing_and_only_inequalities_on_the_pooled_tag(tmp_path):
    _exa_i_run(tmp_path)
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert totals["epochs_failed"] == 0, [r.failures for r in results]
    assert all(r.arm == "EXA" and r.w_dep <= r.w_p + 1e-9 <= r.w_f + 2e-9 for r in results)
    assert any(r.w_dep < r.w_p - 1e-6 for r in results)  # myopic clearings: the pooled equality would fail here
    # a clearing that admits less than its own W*(P) fails V-1, named by its sub
    k = next(e.epoch for e in replay.load_epochs(tmp_path) if any(d.route_id for d in e.clearings[1].decisions))
    _rewrite_exa(tmp_path, lambda x: {**x, "decisions": [{**d, "route_id": None} for d in x["decisions"]]}
                 if x["sub"] == 1 and x["epoch"] == k else x)
    (r2,) = [r for r in replay.replay_run(tmp_path, tokens_per_demand=TPD)[0] if r.epoch == k]
    assert [f for f in r2.failures if "W_EXA" in f] and all(
        f.startswith("V-1 W_EXA 0 != W*(P)") and f.endswith("(sub 1)") for f in r2.failures if "W_EXA" in f)


def test_exa_lines_without_sub_or_export_replay_as_before(tmp_path):
    """An older run (exa lines with neither sub nor export) replays on the host lines' counts: as with them."""
    test_exa_line_merged_and_w_exa_equals_w_star_p(tmp_path)
    new, new_tot = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    _rewrite_exa(tmp_path, lambda x: {k: v for k, v in x.items() if k not in ("sub", "export")})
    eps = replay.load_epochs(tmp_path)
    assert all(e.clearings == (e.exa,) and e.exa.sub is None and not e.exa.export for e in eps)
    old, old_tot = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert [(r.w_p, r.w_dep, r.w_f, r.failures) for r in old] == [(r.w_p, r.w_dep, r.w_f, r.failures) for r in new]
    # an old line that admitted below W*(P) still fails the pooled equality, worded as before
    _rewrite_exa(tmp_path, lambda x: {**x, "decisions": [{**d, "route_id": None} for d in x["decisions"]]})
    bad = replay.replay_run(tmp_path, tokens_per_demand=TPD)[0]
    assert any(f.startswith("V-1 W_EXA 0 != W*(P)") and "sub" not in f for r in bad for f in r.failures)


def test_load_epochs_refuses_two_exa_lines_of_one_sub_or_two_host_lines(tmp_path):
    from src.measurement.epoch_log import EpochRecord

    EpochLog(tmp_path, "exa").write(EpochRecord("t", "exa", 3, 1006.0, sub=1))
    EpochLog(tmp_path, "exa").write(EpochRecord("t", "exa", 3, 1006.5, sub=2))
    assert [c.sub for c in replay.load_epochs(tmp_path)[0].clearings] == [1, 2]
    EpochLog(tmp_path, "exa").write(EpochRecord("t", "exa", 3, 1007.0, sub=2))
    with pytest.raises(ValueError, match="two exa lines for epoch 3 sub 2"):
        replay.load_epochs(tmp_path)
    other = tmp_path / "o"
    for _ in range(2):
        EpochLog(other, "E1").write(EpochRecord("t", "E1", 0, 1000.0))
    with pytest.raises(ValueError, match="two E1 lines"):
        replay.load_epochs(other)


# ------------------------------------------------ rulings after V8 (2), (5), (6)


def test_replay_reads_tokens_per_demand_and_curve_sha_from_manifest(tmp_path):
    from src.measurement import epoch_log as el

    logged_run(tmp_path, cap=CAP, epochs=2)
    curve = tmp_path / "vm1.json"
    curve.write_text("{}")
    el.write_manifest(tmp_path, el.record_run_inference({}, tokens_per_demand=TPD, service_curves={"vm1": curve}))
    _, totals = replay.replay_run(tmp_path)
    assert totals["tokens_per_demand"] == TPD
    assert totals["service_curve_sha256"] == el.read_manifest(tmp_path)["service_curve_sha256"]
    assert replay.main([str(tmp_path)]) == 0
    el.write_manifest(tmp_path, {**el.read_manifest(tmp_path), "tokens_per_demand": 2 * TPD})
    _, over = replay.replay_run(tmp_path, tokens_per_demand=TPD)  # the CLI flag only overrides
    assert over["tokens_per_demand"] == TPD
    bare = tmp_path / "bare"
    logged_run(bare, cap=CAP, epochs=1)
    with pytest.raises(ValueError, match="tokens_per_demand"):
        replay.replay_run(bare)


def test_v1_overcommit_flags_epochs_whose_v1_set_does_not_pack(tmp_path):
    # C's two VMs hold 0.05 thread-s each: v1's summed scalar (0.1 s) admits a cloud recipe of 0.078 s
    # whose 0.052 s aggregate stage fits on neither VM. Edge pools are single rows and never flag.
    logged_run(tmp_path / "tight", cap={"vm1": 1.5, "vm2": 1.5, "vm3": 0.05, "vm4": 0.05}, epochs=3, seed=2)
    results, totals = replay.replay_run(tmp_path / "tight", tokens_per_demand=TPD)
    cb = [r for r in results if any(a.template != "ran_entangled" for h in replay.load_epochs(tmp_path / "tight")[r.epoch].hosts.values() for a in h.arrivals)]
    assert cb and all(r.v1_overcommit for r in cb)
    assert totals["v1_overcommit_epochs"] == sum(r.v1_overcommit for r in results) > 0
    logged_run(tmp_path / "roomy", cap={v: 50.0 for v in CAP}, epochs=3, seed=2)
    results, totals = replay.replay_run(tmp_path / "roomy", tokens_per_demand=TPD)
    assert totals["v1_overcommit_epochs"] == 0


def test_v1_set_admits_in_arrival_order_within_the_scalar(tmp_path):
    logged_run(tmp_path, cap={"vm1": 0.6, "vm2": 0.0, "vm3": 1.0, "vm4": 1.0}, epochs=1, per_epoch=6, seed=4)
    (ep,) = replay.load_epochs(tmp_path)
    arrivals = sorted((a for h in ep.hosts.values() for a in h.arrivals), key=lambda a: a.t_arrival)
    chosen = replay.v1_admitted(arrivals, ep.hosts, TPD)
    used = {}
    for a in arrivals:
        r = chosen.get(a.req_id)
        if r is None:
            continue
        for dom, rec in replay.route_recipes(replay.route_of(next(m for m in a.menu if m.route_id == r)), a, TPD).items():
            used[dom] = used.get(dom, 0.0) + sum(n * min(ep.hosts[dom].service_s[v][k] for v in ep.hosts[dom].capacity_s)
                                                 for k, n in rec.items())
    for dom, s in used.items():
        assert s <= sum(ep.hosts[dom].residuals_s.values()) + 1e-9
    assert chosen  # not vacuous


def test_staleness_split_by_price_age(tmp_path):
    logged_run(tmp_path, cap=CAP, epochs=2)
    ep = replay.load_epochs(tmp_path)[0]
    r = replay.replay_epoch(ep, TPD)
    assert sum(r.staleness_by_age.values()) == pytest.approx(r.stale_prices) == pytest.approx(0.0)
    # Doctor epoch 0: E1's admissions became rejections taken on 1.5 s old prices.
    e1 = ep.hosts["E1"]
    lost = {d.req_id for d in e1.decisions if d.route_id}
    assert lost
    stale = [dataclasses.replace(d, route_id=None, price_paid=None, reject_reason="priced_out", price_age_ms=1500.0)
             if d.req_id in lost else d for d in e1.decisions]
    r2 = replay.replay_epoch(dataclasses.replace(ep, hosts={**ep.hosts, "E1": dataclasses.replace(e1, decisions=stale)}), TPD)
    assert r2.stale_prices > 0
    assert r2.staleness_by_age == pytest.approx({"1000-2000": r2.stale_prices})
    _, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert sum(totals["staleness_by_price_age_ms"].values()) == pytest.approx(totals["stale_prices"])


def test_sl2_run_replays_wstar_f_and_marks_p_not_applicable(tmp_path):
    """12-PLAN ruling 3: an SL2 run replays W*(F) (the route-level realisable region, menus rebuilt from the
    logged arrivals on the tick snapshot) and the realised welfare comparison W*(F) - W_SL2; W*(P), the
    exposure and certification split and the posted-rule terms are not applicable (SL2 exports no counts), the
    route-level gates are not run, and every SL2 record keeps ``outside_proved_region: true``."""
    from src.market.ablation import Flags
    from tests.federation_http import Fed, drive

    asyncio.run(drive(Fed(tmp_path, flags=Flags(arm="SL2")), epochs=10, per_epoch=6, seed=11))
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert results and all(r.arm == "SL2" and r.outside_proved_region is True and r.failures == [] for r in results)
    for r in results:
        assert r.w_f is not None and r.w_f >= 0 and r.w_dep >= 0 and r.w_f_offered >= r.w_f - 1e-9
        assert (r.w_p, r.w_p_exact, r.w_post) == (None, None, None)
        assert (r.exposure, r.inner, r.certification, r.rule, r.staleness) == (None,) * 5
    assert totals["w_f"] > 0 and totals["w_dep"] > 0 and totals["outside_proved_region"] is True
    assert totals["w_f_offered"] >= totals["w_f"]
    assert totals["w_f_minus_w_dep"] == pytest.approx(totals["w_f"] - totals["w_dep"])
    for k in ("w_p", "w_p_exact", "w_post", "exposure", "inner", "certification", "rule", "staleness"):
        assert totals[k] == "n/a", k


def test_sl2_epoch_with_a_skipped_domain_line_replays_on_the_domains_that_ticked(tmp_path):
    """A broker that skipped tick k writes no epoch-k line (V15 compose smoke, SL2): that epoch's W*(F) is
    computed on routes whose domains all ticked; the missing domain contributes no capacity."""
    import json

    from src.market.ablation import Flags
    from tests.federation_http import Fed, drive

    asyncio.run(drive(Fed(tmp_path, flags=Flags(arm="SL2")), epochs=6, per_epoch=6, seed=11))
    p = tmp_path / "epochs-E1.jsonl"
    lines = [json.loads(x) for x in p.read_text().splitlines()]
    k = next(r["epoch"] for r in lines if r["epoch"] > 0 and r["arrivals"])
    p.write_text("".join(json.dumps(r) + "\n" for r in lines if r["epoch"] != k))  # E1 skipped tick k
    results, _ = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    r = next(r for r in results if r.epoch == k)
    assert r.w_f is not None and r.w_f >= r.w_dep >= 0


# ------------------------------------------------ W*(F) at the offered deadline, on C_v


def test_w_f_offered_equals_w_f_on_an_epoch_with_no_wait_and_no_inflight_load(tmp_path):
    """DEP logs the offered deadline and the first tick carries no in-flight load: rebuilding the menus at the
    offered deadline on the full capacity C_v gives the logged region, so W*(F) offered is W*(F)."""
    for seed in (0, 3):
        logged_run(tmp_path / str(seed), cap=CAP, epochs=1, seed=seed)
        (ep,) = replay.load_epochs(tmp_path / str(seed))
        assert all(h.residuals_s == h.capacity_s for h in ep.hosts.values())
        r = replay.replay_epoch(ep, TPD, topology=TOPO)
        assert r.w_f > 0 and r.w_f_offered == pytest.approx(r.w_f), seed


def test_w_f_offered_recovers_the_routes_a_batching_wait_cut_from_the_logged_menus(tmp_path):
    """A batched arm logs the deadline left at its clearing, and the menu built on it: a wait that cuts every route
    zeroes W*(F), while W*(F) offered, on the offered deadline (``deadline_orig_ms``), keeps their value."""
    logged_run(tmp_path, cap=CAP, epochs=1)
    (ep,) = replay.load_epochs(tmp_path)
    before = replay.replay_epoch(ep, TPD, topology=TOPO)
    waited = dataclasses.replace(ep, hosts={d: dataclasses.replace(h, arrivals=[
        dataclasses.replace(a, deadline_orig_ms=a.deadline_ms, deadline_ms=1.0, menu=[]) for a in h.arrivals])
        for d, h in ep.hosts.items()})
    r = replay.replay_epoch(waited, TPD, topology=TOPO)
    assert r.w_f == 0.0 and r.w_f_offered >= r.w_f
    assert r.w_f_offered == pytest.approx(before.w_f_offered) and r.w_f_offered > 0


def test_w_f_offered_is_on_c_v_not_the_tick_residual(tmp_path):
    """In-flight load cuts W*(F) (C_v - O_v) but not W*(F) offered, the arm-independent benchmark."""
    logged_run(tmp_path, cap=CAP, completions=False)
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD, topology=TOPO)
    assert all(r.w_f_offered >= r.w_f - 1e-9 for r in results) and any(r.w_f_offered > r.w_f + 1e-9 for r in results)
    assert totals["w_f_offered"] == pytest.approx(sum(r.w_f_offered for r in results))
    assert totals["w_f_offered_brackets"] == 0


def write_gen(run_dir, arrivals, true_scale=1.0):
    """The two generators' records of a ``logged_run`` (epoch clock t0 1000 s, 2 s epochs): one request row per
    offered request at its arrival time, its true value ``true_scale`` x the value the brokers logged."""
    import json

    for o in ("E1", "E2"):
        (run_dir / f"gen-{o}.json").write_text(json.dumps({"origin": o, "t0": 1000.0, "warmup": 0.0,
                                                           "epoch_t0": 1000.0, "epoch_s": 2.0}))
        (run_dir / f"gen-{o}.jsonl").write_text("".join(json.dumps(
            {"kind": "request", "req_id": a.req_id, "agent_id": a.agent_id, "template": a.template, "origin": o,
             "sovereign": a.sovereign, "t_offered": a.t_arrival, "true_value": true_scale * a.value,
             "reported_value": a.value, "true_deadline_ms": a.deadline_ms, "reported_deadline_ms": a.deadline_ms})
            + "\n" for a in arrivals if a.origin == o))


def _logged_arrivals(run_dir):
    return [a for e in replay.load_epochs(run_dir) for h in e.hosts.values() for a in h.arrivals]


def test_w_f_offered_is_common_to_two_arms_of_a_seed_with_a_silent_domain(tmp_path):
    """W*(F) offered is one optimum per seed: built from the generator log (the offered requests, whichever arm
    logged them), menus over every topology domain and capacity C_v, so a domain silent for an epoch (a skipped
    tick, a killed broker) in one arm's run leaves it unchanged. E-E broker_kill seed 101 had B1 7,787.6 against
    DEPR 13,720.5 when the menus were built over the domains that ticked."""
    import json

    for arm, flags in (("dep", Flags()), ("depr", Flags(allocator="posted_random_fit"))):
        logged_run(tmp_path / arm, cap=CAP, epochs=4, seed=5, flags=flags)
    arrivals = _logged_arrivals(tmp_path / "dep")
    p = tmp_path / "depr" / "epochs-E2.jsonl"
    lines = [json.loads(x) for x in p.read_text().splitlines()]
    p.write_text("".join(json.dumps(r) + "\n" for r in lines if r["epoch"] != 2))  # E2 silent in epoch 2
    tot = {}
    for arm in ("dep", "depr"):
        write_gen(tmp_path / arm, arrivals)
        _, tot[arm] = replay.replay_run(tmp_path / arm, tokens_per_demand=TPD, topology=TOPO)
    assert tot["dep"]["w_f_offered_by_epoch"] == pytest.approx(tot["depr"]["w_f_offered_by_epoch"])
    assert sorted(tot["dep"]["w_f_offered_by_epoch"]) == [0, 1, 2, 3]
    assert tot["dep"]["w_f_offered"] == pytest.approx(tot["depr"]["w_f_offered"]) and tot["dep"]["w_f_offered"] > 0
    # Without the generator log (the logged arrivals over the domains that ticked) the silent epoch differs.
    for arm in ("dep", "depr"):
        for g in (tmp_path / arm).glob("gen-*"):
            g.unlink()
    old = {arm: replay.replay_run(tmp_path / arm, tokens_per_demand=TPD, topology=TOPO)[1]["w_f_offered"]
           for arm in ("dep", "depr")}
    assert old["depr"] < old["dep"] - 1e-6


def test_w_f_offered_uses_the_true_values_of_the_generator_log(tmp_path):
    """E-M: the brokers log the reported values; W*(F) offered is the optimum with the TRUE values (here twice the
    reported ones, so the optimum doubles)."""
    logged_run(tmp_path, cap=CAP, epochs=2, seed=5)
    arrivals = _logged_arrivals(tmp_path)
    write_gen(tmp_path, arrivals)
    _, truthful = replay.replay_run(tmp_path, tokens_per_demand=TPD, topology=TOPO)
    write_gen(tmp_path, arrivals, true_scale=2.0)
    _, doubled = replay.replay_run(tmp_path, tokens_per_demand=TPD, topology=TOPO)
    assert doubled["w_f_offered"] == pytest.approx(2.0 * truthful["w_f_offered"]) and truthful["w_f_offered"] > 0


def test_every_bracketed_epoch_carries_its_milp_gap(tmp_path, monkeypatch):
    """A W*(F) solve that hits the time cap returns the LP bound; the epoch then carries the gap between that bound
    and the best integral solution found (the empty allocation at worst), so a share is bounded both ways."""
    real = replay.milp

    def capped(c, *, integrality, **kw):
        out = real(c, integrality=integrality, **kw)
        if integrality.any():  # the integral program "times out" with its optimum as the incumbent
            return dataclasses.replace(out, status=1) if dataclasses.is_dataclass(out) else type(out)(
                {**out, "status": 1})
        return out

    monkeypatch.setattr(replay, "milp", capped)
    logged_run(tmp_path, cap=CAP, epochs=2, seed=5)
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD, topology=TOPO)
    assert results and all(r.w_f_bracket and r.w_f_offered_bracket for r in results)
    for r in results:
        assert r.w_f_gap is not None and r.w_f_gap >= -1e-9 and r.w_f_offered_gap is not None
    assert totals["w_f_offered_gap"] == pytest.approx(sum(r.w_f_offered_gap for r in results))


# ---------------------------------------------------------------- W_post on the run's own posted rule


def _set_allocator(run_dir, allocator):
    """Rewrite every epoch line's ALLOCATOR flag (None: drop it, as a run dir from before the flag was logged)."""
    import json

    for path in run_dir.glob("epochs-*.jsonl"):
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        for x in lines:
            x["flags"].pop("ALLOCATOR", None)
            if allocator is not None:
                x["flags"]["ALLOCATOR"] = allocator
        path.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines))


def _canon(totals):
    import json

    return json.dumps({k: v for k, v in totals.items() if k != "w_f_solve_s_median"}, sort_keys=True)  # wall clock


@pytest.mark.parametrize("allocator", ["posted_random_fit", "posted_first_fit"])
def test_w_post_reruns_the_runs_own_posted_rule(tmp_path, allocator):
    """DEPR and DEPF: the replay re-runs the arm's own rule. On the tick counts (as the live rule decides) and in process
    (every price fresh) it admits what the run admitted; DEP's price-routed rule on the same run decides otherwise (the
    test is not vacuous)."""
    logged_run(tmp_path, cap=CAP, seed=5, per_epoch=14, flags=Flags(allocator=allocator))
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    for r in results:
        assert r.failures == [], (r.epoch, r.failures)  # V-1 W_post <= W*(P) among them
        assert r.stale_prices == pytest.approx(0.0)
        assert r.exposure + r.rule + r.staleness == pytest.approx(r.w_f - r.w_dep)
        assert r.rule >= -1e-9
    _set_allocator(tmp_path, "posted")
    dep_rule = replay.replay_run(tmp_path, tokens_per_demand=TPD)[0]
    assert any(abs(r.stale_prices) > 1e-9 for r in dep_rule)


@pytest.mark.parametrize("allocator", ["posted_random_fit", "posted_first_fit"])
def test_w_post_decides_on_the_current_shared_budget(tmp_path, allocator):
    """W_post (Model: every ingress knows the current budgets) chooses on the shared budget left after the earlier
    admissions of the epoch, so a request whose origin block filled since the tick overflows instead of being refused;
    the staleness term splits into counts the ingress could not see and the rest (prices, timing). A run on the tick
    counts (ROOM=tick, as runs that predate the switch) loses welfare to the counts channel."""
    logged_run(tmp_path, cap=CAP, seed=5, per_epoch=14, flags=Flags(allocator=allocator, room="tick"))
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    for r in results:
        assert r.stale_counts + r.stale_prices == pytest.approx(r.staleness)
        assert r.stale_prices == pytest.approx(0.0)  # in process every price is fresh
        assert r.w_post <= r.w_p + 1e-9
    assert totals["stale_counts"] > 1e-9
    assert totals["stale_counts"] + totals["stale_prices"] == pytest.approx(totals["staleness"])


def test_w_post_rule_is_read_from_the_epoch_lines_flags():
    """DEPR's random fit, DEPF's first fit; DEP, a line without ALLOCATOR and arms without a posted rule (MKT0) keep
    DEP's price-routed rule."""
    from src.market.allocators import PostedAllocator, PostedFirstFitAllocator, PostedRandomFitAllocator
    from src.measurement.epoch_log import EpochRecord

    for env, rule in (({"ALLOCATOR": "posted_random_fit"}, PostedRandomFitAllocator),
                      ({"ALLOCATOR": "posted_first_fit"}, PostedFirstFitAllocator),
                      ({"ALLOCATOR": "posted"}, PostedAllocator), ({}, PostedAllocator),
                      ({"ALLOCATOR": "capacity_first_fit"}, PostedAllocator)):
        ep = replay.Epoch(0, {"E1": EpochRecord("t", "E1", 0, 0.0, flags=env)})
        assert type(replay.posted_rule(ep)) is rule, env


def test_dep_run_and_a_run_dir_without_allocator_replay_as_dep(tmp_path):
    """A DEP run's totals do not depend on whether ALLOCATOR was logged; a DEPR run dir stripped of the flag (a run
    from before it was logged) replays exactly as DEP's rule."""
    logged_run(tmp_path / "dep", cap=CAP, seed=5, per_epoch=14)
    dep = _canon(replay.replay_run(tmp_path / "dep", tokens_per_demand=TPD)[1])
    _set_allocator(tmp_path / "dep", None)
    assert _canon(replay.replay_run(tmp_path / "dep", tokens_per_demand=TPD)[1]) == dep
    logged_run(tmp_path / "depr", cap=CAP, seed=5, per_epoch=14, flags=Flags(allocator="posted_random_fit"))
    _set_allocator(tmp_path / "depr", None)
    old = _canon(replay.replay_run(tmp_path / "depr", tokens_per_demand=TPD)[1])
    _set_allocator(tmp_path / "depr", "posted")
    assert _canon(replay.replay_run(tmp_path / "depr", tokens_per_demand=TPD)[1]) == old
