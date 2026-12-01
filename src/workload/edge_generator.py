"""Per-edge v2 workload generator (12-PLAN V4c; 15 section 1): one per edge site, E1's on vm1, E2's on vm2.

Both generators compute the same offered sequence (``schedules.offered_sequence``, a pure function of the
configuration and the seeds, so its hash is one value across generators and arms, V-9) and each posts the
requests whose origin is its own site to its own ingress broker's ``POST /v2/submit`` at ``t0 + r.t``; the
origin shares (0.55 / 0.45, W4's shift) are applied inside the sequence, so they hold across the two.

W5 (M-4): an admitted parent's revoke or append is posted to the same endpoint (``{"req_id", "event"}``)
``delay_frac`` x its lead (``DynamicEvent.lead_s``, inside the pipeline's lifetime) after admission. Every submit carries ``"wait": true``: a batched arm (EXA, CBBA,
HBA) then replies when tick k + 1 decides the request (a posted arm decides at arrival and ignores it), and every
reply carries ``t_admit``, the origin's launch time, which anchors the event (V4c ruling 1). An event for a
request that was not admitted reaches the broker as ``not_running`` and is logged.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Awaitable, Callable, Optional

from src.broker.domain_broker import enc_request
from src.market.routes import TEMPLATES
from src.workload import schedules as ws

log = logging.getLogger(__name__)

Post = Callable[[dict], Awaitable[dict]]


def enc_event(ev: ws.DynamicEvent) -> dict:
    """A W5 event on the wire (``domain_broker.dec_event`` reads it back)."""
    return dataclasses.asdict(ev)


def admission_time(reply: dict) -> Optional[float]:
    """When the ingress admitted the request (its launch at the origin), from the ``/v2/submit`` reply; None if
    it was rejected."""
    return reply.get("t_admit")


def fire_time(req: ws.OfferedRequest, t_admit: float) -> float:
    """When an admitted parent's event fires: ``delay_frac`` x its lead after admission, before its target."""
    return t_admit + req.event.delay_frac * req.event.lead_s


class W5Events:
    """W5 event timing (M-4; V9 applies the event): an admitted parent's revoke or append is posted at
    ``fire_time``. ``admitted`` returns the fire time (None: no event)."""

    def __init__(self, post: Post, *, now=time.time, sleep=asyncio.sleep) -> None:
        self._post, self._now, self._sleep = post, now, sleep
        self.replies: list[dict] = []

    async def admitted(self, req: ws.OfferedRequest, t_admit: float) -> Optional[float]:
        if req.event is None:
            return None
        t_fire = fire_time(req, t_admit)
        await self._sleep(max(0.0, t_fire - self._now()))
        self.replies.append(await self._post({"req_id": req.req_id, "event": enc_event(req.event)}))
        return t_fire


async def run_edge(origin: str, requests, post: Post, *, t0: float, now=time.time,
                   sleep=asyncio.sleep, truth=None) -> list[dict]:
    """Post *origin*'s requests at ``t0 + r.t`` (one task each, so a slow reply delays no arrival) and their
    W5 events; returns one log row per request and per fired event, in request order. A request row carries the
    request (agent, template, origin, sovereignty) and its true value and deadline, from which the replay rebuilds
    W*(F) offered; ``truth`` (``schedules.misreport``: *requests* are then the reported ones) supplies the true and
    reported value and deadline."""
    w5 = W5Events(post, now=now, sleep=sleep)

    async def one(r: ws.OfferedRequest) -> list[dict]:
        await sleep(max(0.0, t0 + r.t - now()))
        row = {"kind": "request", "req_id": r.req_id, "t_sent": now(), "t_offered": t0 + r.t,
               "agent_id": r.agent_id, "template": r.template, "origin": r.origin, "sovereign": r.sovereign,
               "true_value": r.value, "true_deadline_ms": r.deadline_ms, **(truth or {}).get(r.req_id, {})}
        try:
            reply = await post({"request": enc_request(r), "wait": True})
        except Exception as exc:  # noqa: BLE001 - a failed post is a logged outcome, not a generator crash
            log.warning("%s: submit of %s failed", origin, r.req_id, exc_info=True)
            return [{**row, "error": repr(exc)}]
        t_admit = admission_time(reply)
        row.update(status=reply.get("status"), route_id=(reply.get("decision") or {}).get("route_id"),
                   reject_reason=(reply.get("decision") or {}).get("reject_reason"), t_admit=t_admit)
        if t_admit is None or r.event is None:
            return [row]
        try:
            t_fire = await w5.admitted(r, t_admit)
            ev = {"reply": w5.replies[-1]}
        except Exception as exc:  # noqa: BLE001
            log.warning("%s: event of %s failed", origin, r.req_id, exc_info=True)
            t_fire, ev = None, {"error": repr(exc)}
        return [row, {"kind": "event", "req_id": r.req_id, "event_kind": r.event.kind, "t_fire": t_fire,
                      "t_sent": now(), **ev}]

    rows = await asyncio.gather(*(one(r) for r in requests if r.origin == origin))
    return [x for rs in rows for x in rs]


def manifest(origin: str, requests, truthful=None) -> dict:
    """The generator's record: the hash of the whole offered sequence (equal for both edges) and its share;
    with ``truthful`` (the sequence before misreports) also its hash, equal across a seed's misreport modes."""
    out = {"origin": origin, "offered_sequence_hash": ws.offered_sequence_hash(requests),
           "n_offered": len(requests), "n_own": sum(r.origin == origin for r in requests)}
    if truthful is not None:
        out["true_sequence_hash"] = ws.offered_sequence_hash(truthful)
    return out


# ---------------------------------------------------------------------------- CLI (one container per edge VM)


def offered_from_deploy(args) -> list:
    """The offered sequence from the deploy files: topology, bench curves, models, WAN RTT minima (M-3)."""
    from src.broker.b1_v2 import rtt_min_from_wan, service_table_from_curves
    from src.inference.server import load_models_yaml
    from src.market.allocators import DEFAULT_LIGHT_S_PER_DEMAND, EpochView
    from src.market.routes import load_topology

    d = Path(args.deploy_dir)
    topo = load_topology(d / "topology.yaml")
    vms = sorted({e.vm for e in topo.edges.values()} | {v for c in topo.clouds.values() for v in c.vms})
    models = load_models_yaml(d / "models.yaml").stage_types
    table = service_table_from_curves({vm: d / "capacity" / f"{vm}.json" for vm in vms}, models,
                                      args.tokens_per_demand)
    rtt = rtt_min_from_wan(d / "wan.yaml", getattr(args, "wan_rtt_ms", None))
    # ponytail: deadlines read the configured WAN table, as the centralised placer does; the measured minima are
    # per run, and M-3 fixes deadlines per deployment.
    service = EpochView.snapshot(0, {}, {}, topo, table, rtt, args.tokens_per_demand,
                                 light_s_per_demand=args.light_ms_per_demand / 1000,
                                 device_s_per_demand=DEFAULT_LIGHT_S_PER_DEMAND).stage_s
    w = ws.workload(args.workload, args.lam_star, rho=args.rho, f=args.dynamic_f, warmup_s=args.warmup,
                    measurement_s=args.duration,
                    template=getattr(args, "template", None),
                    origins=None if set(topo.edges) == set(ws.DEFAULT_ORIGINS) else list(topo.edges))
    return ws.offered_sequence(duration_s=args.warmup + args.duration, topology=topo, service_s=service,
                               rtt_min_s=rtt, kappa=args.kappa, substreams=ws.Substreams(args.seed),
                               deadline_slack_s=ws.deadline_slack_s(args.deadline, args.epoch_s),
                               append_wait_s=ws.append_wait_s(args.epoch_s), **w)


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="v2 per-edge workload generator")
    p.add_argument("--origin", required=True, help="this generator's edge site (E1, E2)")
    p.add_argument("--broker-url", default="http://localhost:8080", help="its own ingress broker")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workload", default="W0", choices=["W0", "W1", "W2", "W3", "W4", "W5"])
    p.add_argument("--lam-star", type=float, required=True, help="the knee, pipelines/s (F-11)")
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--dynamic-f", type=float, default=0.0, help="W5 event fraction f")
    p.add_argument("--kappa", type=float, required=True, help="value scale (G-4)")
    p.add_argument("--deadline", default="tight", choices=list(ws.DEADLINE_SLACK_EPOCHS),
                   help="tight = 2 x critical path (M-3); relaxed adds 2 epochs (E-A)")
    p.add_argument("--template", default=None, choices=list(TEMPLATES),
                   help="offer this template only (default: the workload's mix)")
    p.add_argument("--misreport", default="none", choices=list(ws.MISREPORT_FACTORS),
                   help="agent misreport mode of the seeded misreporting agents (truthful: none)")
    p.add_argument("--misreport-fraction", type=float, default=0.2, help="share of agents marked as misreporting")
    p.add_argument("--wan-rtt-ms", type=float, default=None,
                   help="every domain pair's round trip in place of wan.yaml's (E-R; the run's tc tables carry it)")
    p.add_argument("--warmup", type=float, default=0.0)
    p.add_argument("--duration", type=float, required=True, help="measurement seconds after the warm-up")
    p.add_argument("--t0", type=float, required=True, help="absolute start of the offered clock (both edges)")
    p.add_argument("--epoch-t0", type=float, required=True)
    p.add_argument("--epoch-s", type=float, default=2.0)
    p.add_argument("--tokens-per-demand", type=float, default=256.0)
    p.add_argument("--light-ms-per-demand", type=float, default=100.0)
    p.add_argument("--deploy-dir", default="deploy")
    p.add_argument("--out-dir", required=True, help="writes gen-<origin>.json and gen-<origin>.jsonl")
    return p.parse_args(argv)


def main(argv=None) -> None:
    import httpx

    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    true_seq = offered_from_deploy(args)
    seq, truth = ws.misreport(true_seq, seed=args.seed, mode=args.misreport, fraction=args.misreport_fraction)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"gen-{args.origin}.json").write_text(json.dumps({**manifest(args.origin, seq, true_seq), **vars(args)},
                                                            indent=1))

    async def go():
        async with httpx.AsyncClient(timeout=30.0) as client:
            async def post(body):
                r = await client.post(f"{args.broker_url.rstrip('/')}/v2/submit", json=body)
                r.raise_for_status()
                return r.json()

            return await run_edge(args.origin, seq, post, t0=args.t0, truth=truth)

    rows = asyncio.run(go())
    with open(out / f"gen-{args.origin}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    log.info("%s: %d requests posted, %d events", args.origin, sum(r["kind"] == "request" for r in rows),
             sum(r["kind"] == "event" for r in rows))


if __name__ == "__main__":
    main()
