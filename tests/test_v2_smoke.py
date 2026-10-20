"""Local end-to-end smoke of the v2 arms without Docker (12-PLAN V4c, stream B).

Three DomainBrokers (E1, E2, C) and six v1 workers in one process behind the ASGI router of
``tests.federation_http``, on the wall clock: every broker runs its production ``run()`` loop on one shared
epoch clock, and the two per-edge generators (``src.workload.edge_generator.run_edge``) post their origin's
requests of one offered sequence to their own ingress in real time. The replay then checks gates V-1, V-2
and V-6 on the epoch logs. Processes are not used because the DomainBroker CLI is stream A's (V4c).
"""

from __future__ import annotations

import asyncio
import json
import math
import time

import httpx
import pytest

from scripts.replay import replay
from src.broker.domain_broker import DomainBroker, DomainConfig
from src.market.ablation import Flags
from src.market.allocators import EpochView
from src.measurement.epoch_clock import EpochClock
from src.workload import edge_generator as eg
from src.workload import schedules as ws
from src.worker.worker import Worker, WorkerConfig
from tests.federation_http import CAP, URL, WORKERS, Router
from tests.test_export import TPD, _table
from tests.test_route_admission import RTT, TOPO


@pytest.fixture(autouse=True)
def _current_loop_after():
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


async def smoke(run_dir, *, epochs: int, delta_s: float, flags: Flags = Flags(), lam: float = 12.0, f: float = 0.0,
                kappa: float = 1.0, seed: int = 11, speed: float = 0.2):
    router = Router()
    client = httpx.AsyncClient(transport=router, timeout=30.0)
    clock = EpochClock(math.floor(time.time()), delta_s)
    table = _table()
    brokers = {}
    for d, url in URL.items():
        cfg = DomainConfig(domain=d, topology=TOPO, capacity_s=dict(CAP), table=table, tokens_per_demand=TPD,
                           peers={p: u for p, u in URL.items() if p != d}, self_url=url, clock=clock, flags=flags,
                           run_dir=run_dir, run_id="smoke", device_s_per_demand=0.0005, rtt_probes=1)
        brokers[d] = DomainBroker(cfg, client=client)
        router.mount(url[len("http://"):], brokers[d].build_app())
    for node, label, d in WORKERS:
        w = Worker(WorkerConfig(node_id=node, domain_id=label, slice_id="s", capacity=1.0, broker_url=URL[d],
                                processing_speed=speed, callback_url=f"http://{node}"))
        w._http_client = client
        router.mount(node, w._app)
        await w.register()
    for b in brokers.values():
        b._bind()
    loops = [asyncio.ensure_future(b.run()) for b in brokers.values()]

    service = EpochView.snapshot(0, {}, {}, TOPO, table, RTT, TPD).stage_s
    w = ws.workload("W5" if f else "W0", lam_star=lam, f=f)
    seq = ws.offered_sequence(duration_s=epochs * delta_s, topology=TOPO, service_s=service, rtt_min_s=RTT,
                              kappa=kappa, substreams=ws.Substreams(seed), **w)
    t0 = clock.start(clock.index(time.time()) + 2)  # the brokers have ticked once before the first arrival

    def poster(origin):
        async def post(body):
            r = await client.post(f"{URL[origin]}/v2/submit", json=body)
            r.raise_for_status()
            return r.json()
        return post

    rows = await asyncio.gather(*(eg.run_edge(o, seq, poster(o), t0=t0, clock=clock) for o in ("E1", "E2")))
    await asyncio.sleep(max(0.0, clock.start(clock.index(time.time()) + 2) - time.time()))  # batched arms decide
    await asyncio.gather(*(b.drain(30.0) for b in brokers.values()))
    for b in brokers.values():
        b._stopped = True
    for t in loops:
        t.cancel()
    await asyncio.gather(*loops, return_exceptions=True)
    for b in brokers.values():
        b.close_record()
    await client.aclose()
    return seq, {o: r for o, r in zip(("E1", "E2"), rows)}, brokers


def _check(tmp_path, seq, rows, epochs):
    for o in ("E1", "E2"):
        reqs = [x for x in rows[o] if x["kind"] == "request"]
        assert [x["req_id"] for x in reqs] == [r.req_id for r in seq if r.origin == o]
        assert not [x for x in reqs if "error" in x]
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    failures = [(r.epoch, r.failures) for r in results if r.failures]
    assert failures == [], failures  # V-1, V-2, V-6
    assert totals["epochs"] >= epochs and totals["w_dep"] > 0
    admitted = sum(x.get("route_id") is not None for o in rows for x in rows[o] if x["kind"] == "request")
    assert 0 < admitted < len(seq)  # binding, not vacuous
    return results, totals, admitted


@pytest.mark.slow
def test_dep_30_epochs_two_generators_replay_gates(tmp_path):
    epochs = 30
    seq, rows, _ = asyncio.run(smoke(tmp_path, epochs=epochs, delta_s=0.5))
    results, totals, admitted = _check(tmp_path, seq, rows, epochs)
    (tmp_path / "smoke.json").write_text(json.dumps(
        {"offered": len(seq), "admitted": admitted, "epochs": totals["epochs"], "w_dep": totals["w_dep"],
         "w_f": totals["w_f"], "gate_failures": totals["gate_failures"]}))
    print("SMOKE", (tmp_path / "smoke.json").read_text())


@pytest.mark.slow  # wall-clock; also exposes the epoch-boundary commit race reported to stream A
def test_w5_events_reach_the_ingress_in_real_time(tmp_path):
    epochs = 6
    seq, rows, brokers = asyncio.run(smoke(tmp_path, epochs=epochs, delta_s=0.25, f=1.0, lam=24.0))
    _check(tmp_path, seq, rows, epochs)
    events = [x for o in rows for x in rows[o] if x["kind"] == "event"]
    assert events and not [x for x in events if "error" in x]
    assert {x["reply"]["status"] for x in events} <= {"applied", "not_running", "refused"}
    assert any(x["reply"]["status"] == "applied" for x in events)  # some fire while the parent runs
