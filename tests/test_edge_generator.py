"""Per-edge v2 workload generators (12-PLAN V4c, stream B): E1's on vm1 and E2's on vm2, each posting its
own origin's requests of the one offered sequence to its own ingress's ``/v2/submit``; W5 events posted to the
same endpoint ``delay_frac`` x deadline after admission. No sockets: posts are recorded, time is faked."""

from __future__ import annotations

import asyncio
import dataclasses
import heapq
import itertools
from pathlib import Path

import pytest

from src.broker.domain_broker import dec_event, enc_request
from src.market.allocators import EpochView
from src.workload import edge_generator as eg
from src.workload import schedules as ws
from tests.test_export import TPD, _table
from tests.test_route_admission import RTT, TOPO

@pytest.fixture(autouse=True)
def _current_loop_after():
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


SERVICE = EpochView.snapshot(0, {}, {}, TOPO, _table(), RTT, TPD).stage_s


def _seq(seed=3, duration_s=60.0, f=0.0):
    w = ws.workload("W5" if f else "W0", lam_star=6.0, f=f)
    return ws.offered_sequence(duration_s=duration_s, topology=TOPO, service_s=SERVICE, rtt_min_s=RTT, kappa=1.0,
                               substreams=ws.Substreams(seed), **w)


class FakeTime:
    """Virtual time: ``sleep`` parks the caller; ``run`` wakes the earliest sleeper once every task is blocked."""

    def __init__(self, t=0.0):
        self.t, self._q, self._n = t, [], itertools.count()

    def now(self):
        return self.t

    async def sleep(self, dt):
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._q, (self.t + max(0.0, dt), next(self._n), fut))
        await fut

    def run(self, coro):
        async def go():
            task = asyncio.ensure_future(coro)
            while not task.done():
                for _ in range(50):
                    await asyncio.sleep(0)
                if self._q and not task.done():
                    t, _, fut = heapq.heappop(self._q)
                    self.t = max(self.t, t)
                    fut.set_result(None)
            return task.result()

        return asyncio.run(go())


class Poster:
    def __init__(self, ft, reply):
        self.ft, self.reply, self.calls = ft, reply, []

    async def __call__(self, body):
        self.calls.append((self.ft.t, body))
        return self.reply(body)


def _decided(route):
    return lambda body: {"status": "decided", "decision": {"route_id": route}}


def test_each_generator_posts_only_its_own_origin_on_schedule():
    seq, t0 = _seq(), 500.0
    posted = {}
    for origin in ("E1", "E2"):
        ft = FakeTime(400.0)
        post = Poster(ft, _decided(None))
        ft.run(eg.run_edge(origin, seq, post, t0=t0, now=ft.now, sleep=ft.sleep))
        mine = [r for r in seq if r.origin == origin]
        # "wait": a batched arm (EXA, CBBA, HBA) replies when tick k + 1 decides; a posted arm ignores it
        assert [b for _, b in post.calls] == [{"request": enc_request(r), "wait": True} for r in mine]
        assert [t for t, _ in post.calls] == pytest.approx([t0 + r.t for r in mine])  # on the offered clock
        posted[origin] = {r.req_id for r in mine}
    assert not posted["E1"] & posted["E2"] and posted["E1"] | posted["E2"] == {r.req_id for r in seq}
    share = len(posted["E1"]) / len(seq)
    assert 0.45 < share < 0.65  # origin shares 0.55 / 0.45 split the one sequence across the two generators


def test_both_generators_report_one_offered_sequence_hash():
    a, b = eg.manifest("E1", _seq(seed=3)), eg.manifest("E2", _seq(seed=3))
    assert a["offered_sequence_hash"] == b["offered_sequence_hash"] == ws.offered_sequence_hash(_seq(seed=3))
    assert a["n_offered"] == b["n_offered"] and a["n_own"] + b["n_own"] == a["n_offered"]
    assert eg.manifest("E1", _seq(seed=4))["offered_sequence_hash"] != a["offered_sequence_hash"]


def test_event_round_trips_through_the_broker_codec():
    seq = _seq(f=1.0, duration_s=20.0)
    kinds = set()
    for r in seq:
        assert dec_event(eg.enc_event(r.event)) == r.event
        kinds.add(r.event.kind)
    assert kinds == {"revoke", "append"}


def test_w5_posts_event_delay_frac_times_its_lead_after_admission():
    ev = ws.DynamicEvent("revoke", 0.25, stage_id="s1", lead_s=2.0)
    parent = ws.OfferedRequest("r1", "r1", 1.0, "cqi_chain", "E1", False, 1.5, 3.0, 2000.0, event=ev)
    plain = dataclasses.replace(parent, req_id="r2", event=None)
    ft = FakeTime(10.2)
    post = Poster(ft, lambda b: {"status": "applied"})
    w5 = eg.W5Events(post, now=ft.now, sleep=ft.sleep)
    assert ft.run(w5.admitted(parent, t_admit=10.0)) == pytest.approx(10.5)  # 10 + 0.25 x the 2 s lead
    assert post.calls == [(pytest.approx(10.5), {"req_id": "r1", "event": eg.enc_event(ev)})]
    assert ft.run(w5.admitted(plain, t_admit=10.0)) is None and len(post.calls) == 1  # no event, no post
    ft.t = 99.0
    ft.run(w5.admitted(parent, t_admit=10.0))
    assert post.calls[-1][0] == 99.0  # overdue fires at once


def test_admission_time_is_the_brokers_t_admit():
    # the origin's launch time (V4c ruling 1), for posted and batched arms alike; None when rejected
    assert eg.admission_time({"status": "decided", "decision": {"route_id": "x"}, "t_admit": 104.9}) == 104.9
    assert eg.admission_time({"status": "decided", "decision": {"route_id": None}, "t_admit": None}) is None


def test_admitted_parents_get_their_event_and_rejected_ones_do_not():
    seq = [r for r in _seq(f=1.0, duration_s=20.0) if r.origin == "E1"][:6]
    admit = {r.req_id for r in seq[::2]}
    ft = FakeTime(0.0)

    def reply(body):
        if "event" in body:
            return {"status": "applied"}
        rid = body["request"]["req_id"]
        ok = rid in admit  # admitted 0.7 s after arrival (a batched arm's tick k + 1)
        return {"status": "decided", "decision": {"route_id": "r" if ok else None}, "t_admit": ft.t + 0.7 if ok else None}

    post = Poster(ft, reply)
    out = ft.run(eg.run_edge("E1", seq, post, t0=0.0, now=ft.now, sleep=ft.sleep))
    events = [(t, b) for t, b in post.calls if "event" in b]
    assert sorted(b["req_id"] for _, b in events) == sorted(admit)
    by_id = {r.req_id: r for r in seq}
    for t, b in events:
        r = by_id[b["req_id"]]
        assert t == pytest.approx(r.t + 0.7 + r.event.delay_frac * r.event.lead_s)  # anchored on t_admit
    assert [x["req_id"] for x in out if x["kind"] == "request"] == [r.req_id for r in seq]  # one log row each
    assert sum(x["kind"] == "event" for x in out) == len(admit)


def test_single_template_mix_offers_that_template_only(tmp_path):
    """V15's cqi-only run (V-5 is non-vacuous only on single-template epochs, 15 section 3.4): ``--template``
    replaces the mix with one template; the default keeps the three-way mix."""
    from src.workload import edge_generator as eg

    root = Path(__file__).resolve().parents[1]
    d = tmp_path / "deploy"
    d.mkdir()
    for name, src in (("topology.yaml", "deploy/topology.yaml"), ("wan.yaml", "deploy/wan.yaml"),
                      ("models.yaml", "deploy/local/models.yaml"), ("capacity", "deploy/local/capacity")):
        (d / name).symlink_to(root / src)
    base = ["--origin", "E1", "--seed", "3", "--lam-star", "20", "--kappa", "1", "--duration", "10", "--t0", "0",
            "--epoch-t0", "0", "--out-dir", str(tmp_path), "--deploy-dir", str(d)]
    one = eg.offered_from_deploy(eg._parse_args(base + ["--template", "cqi_chain"]))
    mixed = eg.offered_from_deploy(eg._parse_args(base))
    assert one and {r.template for r in one} == {"cqi_chain"}
    assert len({r.template for r in mixed}) == 3


def _zero_queue(dag, route, origin):
    """(start, finish) per stage on *route* at the unloaded service times, hand-offs free: the earliest a stage
    can start or finish once its pipeline is admitted."""
    host = {"local": origin, "edge": route.edge, "cloud": route.domains[-1]}
    tier = {s: t for t, ids in ws.routes.tier_segments(dag).items() for s in ids}
    start, fin = {}, {}
    for s in dag.topological_sort():
        start[s] = max((fin[p] for p in dag.predecessors(s)), default=0.0)
        fin[s] = start[s] + SERVICE(host[tier[s]], dag.get_stage(s))
    return start, fin


@pytest.mark.parametrize("f", [0.1, 0.3])
def test_w5_events_reach_a_live_pipeline_so_the_realised_share_is_f(f):
    """The paper's W5: a seeded fraction f of admitted pipelines revokes or appends a step. An event takes effect
    only if it reaches its pipeline in time: a revoke before the revoked stage starts, an append before the step it
    follows finishes. Every request admitted at arrival, on any admissible route: the share whose event takes
    effect is f."""
    seq = _seq(seed=5, duration_s=600.0, f=f)
    hit = 0
    for r in seq:
        if r.event is None:
            continue
        dt = eg.fire_time(r, t_admit=r.t) - r.t
        dag = ws.routes.TEMPLATES[r.template]()
        for route in ws.routes.admissible_routes(r, TOPO):
            start, fin = _zero_queue(dag, route, r.origin)
            due = start[r.event.stage_id] if r.event.kind == "revoke" else fin[r.event.after[-1]]
            if dt >= due:
                break
        else:
            hit += 1
    assert hit / len(seq) == pytest.approx(f, abs=0.02)


def test_request_rows_carry_the_offered_request_with_its_true_value_and_deadline():
    """The replay rebuilds W*(F) offered from the generator log (common to every arm of a seed, EXA included), on
    the TRUE value and deadline: every request row carries the request's fields and its true value and deadline;
    under a misreport the row's true and reported values differ."""
    seq = [r for r in _seq(duration_s=10.0) if r.origin == "E1"][:4]
    reported, truth = ws.misreport(seq, seed=3, mode="value", fraction=1.0)
    for s, tr in ((seq, None), (reported, truth)):
        ft = FakeTime(0.0)
        post = Poster(ft, lambda body: {"status": "decided", "decision": {"route_id": None}, "t_admit": None})
        rows = ft.run(eg.run_edge("E1", s, post, t0=0.0, now=ft.now, sleep=ft.sleep, truth=tr))
        for row, r in zip(rows, seq):
            assert (row["agent_id"], row["template"], row["origin"], row["sovereign"]) == (
                r.agent_id, r.template, r.origin, r.sovereign)
            assert (row["true_value"], row["true_deadline_ms"]) == (r.value, r.deadline_ms)
    assert all(row["reported_value"] == pytest.approx(1.5 * row["true_value"]) for row in rows)


def test_es_w4_origin_shift_falls_inside_the_short_measured_window(tmp_path):
    """E-S runs are short (120 s warm-up, 300 s measured): W4's origin shift lands mid-window, at warm-up + half the
    measurement, inside [warm-up, warm-up + 300 s], not at warm-up + 300 s, the end of the generator's clock. The
    full 600 s runs keep the shift at warm-up + 300 s."""
    from scripts import experiment_matrix_v2 as mx

    row = next(r for r in mx.build() if r["experiment"] == "E-S" and r["workload"] == "W4")
    root = Path(__file__).resolve().parents[1]
    d = tmp_path / "deploy"
    d.mkdir()
    for name, src in (("topology.yaml", "deploy/topology.yaml"), ("wan.yaml", "deploy/wan.yaml"),
                      ("models.yaml", "deploy/local/models.yaml"), ("capacity", "deploy/local/capacity")):
        (d / name).symlink_to(root / src)
    w, m = row["warmup_s"], row["measurement_s"]
    args = eg._parse_args(["--origin", "E1", "--seed", "3", "--lam-star", "4", "--kappa", "1", "--workload", "W4",
                           "--warmup", str(w), "--duration", str(m), "--t0", "0", "--epoch-t0", "0",
                           "--out-dir", str(tmp_path), "--deploy-dir", str(d)])
    seq = eg.offered_from_deploy(args)
    share = lambda lo, hi: (sum(r.origin == "E1" for r in seq if lo <= r.t < hi)  # noqa: E731
                            / sum(lo <= r.t < hi for r in seq))
    mid = w + m / 2
    assert share(w, mid) > 0.7 and share(mid, w + m) < 0.3  # E1 0.8 then 0.2, both inside the measured window
    full = ws.workload("W4", 4.0, warmup_s=240.0, measurement_s=600.0)["origin_share"]
    assert full.at(539.9)["E1"] == 0.8 and full.at(540.0)["E1"] == 0.2


def test_a_run_wan_rtt_sets_every_pairs_round_trip_in_the_deadlines(tmp_path):
    """E-R: --wan-rtt-ms replaces deploy/wan.yaml's round trips (M-3 deadlines read them): at 80 ms a deadline whose
    best route crosses domains grows, at 2 ms it shrinks; one served at the origin's edge keeps its own."""
    root = Path(__file__).resolve().parents[1]
    d = tmp_path / "deploy"
    d.mkdir()
    for name, src in (("topology.yaml", "deploy/topology.yaml"), ("wan.yaml", "deploy/wan.yaml"),
                      ("models.yaml", "deploy/local/models.yaml"), ("capacity", "deploy/local/capacity")):
        (d / name).symlink_to(root / src)
    base = ["--origin", "E1", "--seed", "3", "--lam-star", "4", "--kappa", "1", "--duration", "20", "--t0", "0",
            "--epoch-t0", "0", "--out-dir", str(tmp_path), "--deploy-dir", str(d)]
    dl = {x: [r.deadline_ms for r in eg.offered_from_deploy(eg._parse_args(base + (["--wan-rtt-ms", x] if x else [])))]
          for x in (None, "2", "80")}
    assert all(a <= b <= c for a, b, c in zip(dl["2"], dl[None], dl["80"]))
    assert sum(a < b < c for a, b, c in zip(dl["2"], dl[None], dl["80"])) > len(dl[None]) / 4
