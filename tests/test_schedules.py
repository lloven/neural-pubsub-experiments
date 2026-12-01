"""V7 (G-1, M-4): workload schedules, substreams, W5 events, offered-sequence hash."""

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.market import routes
from src.workload import schedules as ws

ROOT = Path(__file__).resolve().parents[1]
TOPO = routes.load_topology(ROOT / "deploy" / "topology.yaml")


def _service(domain, stage):
    # Synthetic table: no seconds live in the code; the bench fills the real one.
    return stage.computational_demand * (1.5 if domain == "E2" else 1.0)


RTT = {frozenset({"E1", "C"}): 0.010, frozenset({"E2", "C"}): 0.020, frozenset({"E1", "E2"}): 0.004}


def _offered(seed=7, duration=600.0, **kw):
    w = ws.workload(kw.pop("name", "W0"), lam_star=6.0, f=kw.pop("f", 0.0))
    return ws.offered_sequence(
        duration_s=duration, topology=TOPO, service_s=_service, rtt_min_s=RTT, kappa=1.0,
        substreams=kw.pop("substreams", ws.Substreams(seed)), **w, **kw,
    )


def test_rate_step_schedule():
    """W1: empirical rate per segment within 5% of 0.6, 1.4, 0.6 lambda* (pooled over 20 runs)."""
    w = ws.workload("W1", lam_star=6.0)
    times = [t for seed in range(20) for t in ws.arrival_times(w["rate"], 600.0, ws.Substreams(seed).rng("arrival"))]
    for lo, hi, mult in [(0, 200, 0.6), (200, 400, 1.4), (400, 600, 0.6)]:
        n = sum(lo <= t < hi for t in times)
        assert n / (20 * 200) == pytest.approx(mult * 6.0, rel=0.05), lo


def test_mmpp_mean_rate():
    """W3: two-state MMPP at 0.5 and 2.0 lambda*, mean sojourn 60 s: mean 1.25 lambda*."""
    w = ws.workload("W3", lam_star=6.0)
    rng = ws.Substreams(1).rng("arrival")
    times = ws.arrival_times(w["rate"], 60000.0, rng)
    assert len(times) / 60000.0 == pytest.approx(1.25 * 6.0, rel=0.05)


def test_mix_and_origin_shift_schedules():
    reqs = _offered(name="W4", duration=600.0)
    before = [r for r in reqs if r.t < 300]
    after = [r for r in reqs if r.t >= 300]
    assert sum(r.origin == "E1" for r in before) / len(before) == pytest.approx(0.8, abs=0.04)
    assert sum(r.origin == "E2" for r in after) / len(after) == pytest.approx(0.8, abs=0.04)
    default = _offered(duration=1200.0)
    assert sum(r.origin == "E1" for r in default) / len(default) == pytest.approx(0.55, abs=0.03)
    w2 = _offered(name="W2", duration=600.0)
    late = [r for r in w2 if r.t >= 300]
    assert sum(r.template == "ran_entangled" for r in late) / len(late) == pytest.approx(0.6, abs=0.05)


def test_w5_event_fraction_and_split():
    """M-4: a fraction f of pipelines gets one event, revoke or append with probability 1/2."""
    for f in (0.1, 0.3):
        reqs = _offered(name="W5", f=f, duration=3000.0)
        ev = [r.event for r in reqs if r.event is not None]
        assert len(ev) / len(reqs) == pytest.approx(f, abs=0.015)
        assert sum(e.kind == "append" for e in ev) / len(ev) == pytest.approx(0.5, abs=0.04)
        assert {e.kind for e in ev} == {"append", "revoke"}
        for r in reqs:
            if r.event and r.event.kind == "revoke":
                dag = routes.TEMPLATES[r.template]()
                st = dag.get_stage(r.event.stage_id)
                # A remaining market model step with a predecessor to hand over from and a successor to feed.
                assert routes.stage_class(st) == "model"
                assert dag.predecessors(st.id) and dag.successors(st.id)
    assert all(r.event is None for r in _offered(name="W0"))


def test_append_carries_stage_list_in_same_family():
    """12:147 (2): an append carries an explicit stage list in the parent's last market tier."""
    reqs = _offered(name="W5", f=0.3, duration=1200.0)
    appends = [r for r in reqs if r.event and r.event.kind == "append"]
    assert {r.template for r in appends} == set(routes.TEMPLATES)
    for r in appends:
        dag = routes.TEMPLATES[r.template]()
        tier = "cloud" if routes.is_cloud_bound(dag) else "edge"
        stages = r.event.stages
        assert len(stages) == 1
        (s,) = stages
        assert routes.TIER_OF_DOMAIN[s.metadata["domain"]] == tier
        assert routes.stage_class(s) == "model" and s.id not in dag.stages
        assert set(r.event.after) <= set(routes.tier_segments(dag)[tier])
        # Fragment: same agent, value kappa * a_fragment * U_parent, deadline twice its service time.
        frag = r.event.fragment
        assert (frag.agent_id, frag.parent_id, frag.template, frag.origin) == (r.agent_id, r.req_id, r.template, r.origin)
        u_parent = r.value / ws.market_demand(dag)
        assert frag.value == pytest.approx(s.computational_demand * u_parent)
        host = "C" if tier == "cloud" else r.origin  # an edge-only parent's own edge, never the fastest edge
        assert frag.deadline_ms == pytest.approx(2000 * _service(host, s))
        # The parent's menu fixes the fragment's one-route menu inside the family (V2).
        parent = routes.admissible_routes(r, TOPO)[0]
        (fr,) = routes.admissible_routes(frag, TOPO, fragment=parent)
        assert {routes.TIER_OF_DOMAIN[s.metadata["domain"]]} == {"cloud" if fr.blocks == (("C", "all"),) else "edge"}


def test_append_deadline_leaves_a_batching_arm_its_clearing_wait():
    """An append's fragment is decided at the next tick; a batching arm (EXA) clears it up to Delta + its export
    wait later. The append deadline adds that wait to twice the step's service, so a batching arm meets an append
    whenever a non-batching arm with the same service could (2 x service), and the fraction f is unchanged."""
    from src.broker import admission as adm

    assert ws.append_wait_s(1.5) == pytest.approx(1.5 + adm.exa_wait_s(1.5))
    assert ws.append_wait_s(4.0) == pytest.approx(4.0 + adm.exa_wait_s(4.0))
    base = _offered(name="W5", f=0.3, duration=600.0)
    wide = _offered(name="W5", f=0.3, duration=600.0, append_wait_s=ws.append_wait_s(1.5))
    assert [r.event and r.event.kind for r in base] == [r.event and r.event.kind for r in wide]  # f unchanged
    for a, b in zip(base, wide):
        if a.event and a.event.kind == "append":
            assert b.event.fragment.deadline_ms == pytest.approx(a.event.fragment.deadline_ms + 1000 * ws.append_wait_s(1.5))
            assert b.deadline_ms == a.deadline_ms  # the parent's deadline is M-3's


def test_substreams_independent():
    """Changing one stream's seed leaves every other stream's sequence unchanged."""
    # Under one seed the streams are distinct, not copies of one generator.
    draws = {s: tuple(ws.Substreams(3).rng(s).random(4)) for s in ws.STREAMS}
    assert len(set(draws.values())) == len(ws.STREAMS)
    base = _offered(name="W5", f=0.3, substreams=ws.Substreams(3))
    fields = {"arrival": "t", "template": "template", "origin": "origin", "tag": "sovereign", "value": "u_value", "dynamic": "event"}
    for stream, field in fields.items():
        changed = _offered(name="W5", f=0.3, substreams=ws.Substreams(3, **{stream: 99}))
        n = min(len(base), len(changed))
        for other, ofield in fields.items():
            a = [getattr(r, ofield) for r in base[:n]]
            b = [getattr(r, ofield) for r in changed[:n]]
            if ofield == "event":  # the event's own draws; its stage ids depend on the template
                a = [(e.kind, e.delay_frac) if e else None for e in a]
                b = [(e.kind, e.delay_frac) if e else None for e in b]
            if other == stream:
                assert a != b, stream
            else:
                assert a == b, (stream, other)


def test_offered_sequence_hash_stable():
    reqs = _offered(name="W5", f=0.3)
    h = ws.offered_sequence_hash(reqs)
    assert h == ws.offered_sequence_hash(_offered(name="W5", f=0.3))
    assert len(h) == 64
    assert h != ws.offered_sequence_hash(_offered(seed=8, name="W5", f=0.3))
    edited = list(reqs)
    edited[5] = dataclasses.replace(edited[5], value=edited[5].value + 1e-9)
    assert ws.offered_sequence_hash(edited) != h
    # Independent of the interpreter's hash seed (no set or dict-order dependence).
    code = (
        "import sys; sys.path.insert(0, %r); from tests.test_schedules import _offered; "
        "from src.workload.schedules import offered_sequence_hash as h; print(h(_offered(name='W5', f=0.3)))"
    ) % str(ROOT)
    for hs in ("1", "12345"):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": hs}, check=True)
        assert out.stdout.strip() == h
