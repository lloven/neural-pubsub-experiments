"""In-process federation over HTTP (V4b): brokers E1, E2, C and v1 workers behind one httpx ASGI router.

Every inter-broker and broker-worker call is a real HTTP request through ``Router``,
which logs (host, method, path, json body) so tests can count Exports, Reserves
and stage dispatches. The epoch clock is a fake (``Clock``); ticks are driven by
the test, so 30 epochs take well under a second of market time.
"""

from __future__ import annotations

import asyncio
import json

import httpx

from src.broker.domain_broker import DomainBroker, DomainConfig
from src.market import routes
from src.market.ablation import Flags
from src.measurement.epoch_clock import EpochClock
from src.workload.schedules import OfferedRequest
from src.worker.worker import Worker, WorkerConfig
from tests.test_export import TPD, _table
from tests.test_route_admission import TOPO, Clock

URL = {"E1": "http://e1", "E2": "http://e2", "C": "http://c"}
T0, DELTA = 1000.0, 2.0
CAP = {"vm1": 1.5, "vm2": 1.5, "vm3": 0.25, "vm4": 0.25}  # both edges and C bind (test_replay)
# Six workers: two on each edge VM, one on each cloud VM; "dN" is vmN's label.
WORKERS = (("w1a", "d1", "E1"), ("w1b", "d1", "E1"), ("w2a", "d2", "E2"), ("w2b", "d2", "E2"),
           ("w3a", "d3", "C"), ("w4a", "d4", "C"))
VM_OF_WORKER = {w: f"vm{label[1:]}" for w, label, _ in WORKERS}


class Router(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.log: list[tuple[str, str, str, object]] = []
        self._t: dict[str, httpx.ASGITransport] = {}
        self.down: set[str] = set()  # hosts that refuse connections
        self.hang_health: set[str] = set()  # hosts whose GET /health never answers (an RTT probe that hangs)
        self.cut: set[str] = set()  # hosts no request reaches and none answers (netem loss 100%: a real partition)

    def mount(self, host: str, app) -> None:
        self._t[host] = httpx.ASGITransport(app=app)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.log.append((request.url.host, request.method, request.url.path, body))
        if request.url.host in self.down:
            raise httpx.ConnectError(f"{request.url.host} down", request=request)
        if request.url.host in self.cut:  # what a socket does: the request's read timeout fires
            await asyncio.sleep((request.extensions.get("timeout") or {}).get("read") or 3600)
            raise httpx.ReadTimeout(f"{request.url.host} cut", request=request)
        if request.url.host in self.hang_health and request.url.path == "/health":
            await asyncio.Event().wait()
        return await self._t[request.url.host].handle_async_request(request)

    def calls(self, host: str | None = None, path: str | None = None, method: str = "POST"):
        return [b for h, m, p, b in self.log if (host is None or h == host) and (path is None or p == path)
                and m == method]


class Fed:
    def __init__(self, run_dir=None, *, flags: Flags = Flags(), cap=None, workers=WORKERS, device_s=0.0005,
                 speed=0.0005, now=None, epoch_clock=None, **kw) -> None:
        self.router, self.clock = Router(), Clock(T0)
        self.client = httpx.AsyncClient(transport=self.router, timeout=30.0)
        self.table = _table()
        self.brokers: dict[str, DomainBroker] = {}
        for d, url in URL.items():
            cfg = DomainConfig(domain=d, topology=TOPO, capacity_s=dict(CAP if cap is None else cap),
                               table=self.table, tokens_per_demand=TPD,
                               peers={p: u for p, u in URL.items() if p != d}, self_url=url,
                               clock=epoch_clock or EpochClock(T0, DELTA), flags=flags, run_dir=run_dir, run_id="t",
                               device_s_per_demand=device_s, **kw)
            b = self.brokers[d] = DomainBroker(cfg, client=self.client, now=now or self.clock)
            self.router.mount(url[len("http://"):], b.build_app())
        self.workers = []
        for node, label, d in workers:
            w = Worker(WorkerConfig(node_id=node, domain_id=label, slice_id="s", capacity=1.0, broker_url=URL[d],
                                    processing_speed=speed, callback_url=f"http://{node}"))
            w._http_client = self.client
            self.router.mount(node, w._app)
            self.workers.append(w)

    async def start(self) -> None:
        for w in self.workers:
            await w.register()
        await asyncio.gather(*(b.probe_rtt() for b in self.brokers.values()))

    async def tick(self, k: int) -> None:
        self.clock.t = T0 + k * DELTA
        await asyncio.gather(*(b.epoch_tick(k) for b in self.brokers.values()))

    async def submit(self, req: OfferedRequest) -> dict:
        r = await self.client.post(f"{URL[req.origin]}/v2/submit", json={"request": _enc(req)})
        r.raise_for_status()
        return r.json()

    async def drain(self, timeout_s: float = 10.0) -> None:
        await asyncio.gather(*(b.drain(timeout_s) for b in self.brokers.values()))

    async def close(self) -> None:
        for b in self.brokers.values():
            b.close_record()
        await self.client.aclose()


def _enc(req):
    from src.broker.domain_broker import enc_request

    return enc_request(req)


def offered(rid, template="cqi_chain", origin="E1", value=100.0, deadline_ms=1e6, sovereign=False, agent=None):
    return OfferedRequest(rid, agent or rid, 0.0, template, origin, sovereign, 1.5, value, deadline_ms)


TEMPLATES = list(routes.TEMPLATES)


ARMS = {"DEP": Flags(), "EXA": Flags(allocator="exact"), "CBBA": Flags(allocator="cbba"),
        "HBA": Flags(allocator="hormone")}


async def drive(fed: Fed, *, epochs: int, per_epoch: int, seed: int = 0, drain_each: bool = True) -> list:
    """Seeded arrivals at both ingresses for ``epochs`` epochs, then one more tick (batched arms decide the
    last epoch's arrivals at it). Returns the offered requests."""
    import random

    rng, offered_ = random.Random(seed), []
    await fed.start()
    for k in range(epochs):
        await fed.tick(k)
        for j in range(per_epoch):
            fed.clock.t += 0.05
            req = offered(f"r{k}-{j}", template=rng.choice(TEMPLATES), origin=rng.choice(["E1", "E2"]),
                          value=round(rng.uniform(0.05, 1.5), 3), sovereign=rng.random() < 0.3)
            offered_.append(req)
            await fed.submit(req)
        if drain_each:
            await fed.drain()
    await fed.tick(epochs)
    await fed.drain()
    await fed.close()
    return offered_
