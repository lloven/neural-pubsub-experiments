"""Cross-domain information metric (12-PLAN section 13 package 2): what each arm sends across domain boundaries.

Every broker writes ``<run_dir>/traffic-<domain>.csv``, one row per HTTP message (``COLUMNS``), measured on the
wire at run time:

- outbound: every call the broker makes (to a peer broker, to a worker, an RTT probe), its request and its reply,
  recorded with the serialized body bytes (``observe``);
- inbound: the calls that no broker sends (``INBOUND``: worker registrations and stage reports, generator submits),
  recorded by the receiving broker (``Inbound``), so every message is counted once;
- data plane: a worker's stage-output hand-off to the next reserved worker (``DATA_PLANE=direct``) is measured by
  the sending worker and carried in its stage report's ``x-nps-forwarded`` header (outside the measured body, so
  the measurement adds no bytes to the report); the host broker writes it with ``plane=data``.

A row's ``sender`` and ``receiver`` are topology domains (a worker's is its VM's); a message crosses a domain
boundary iff they differ. ``bytes`` is the HTTP body (headers excluded); ``fields_top`` the top-level fields and
``fields_leaf`` the leaf values of its JSON. ``epoch`` is the sender's epoch index at the send, ``tag`` the epoch
the body carries (``epoch`` or ``tag``), ``req_id`` the request the message is about, ``key`` a consensus
message's round key.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable, Mapping, Optional

COLUMNS = ("t", "epoch", "tag", "arm", "sender", "receiver", "kind", "plane", "dir", "bytes", "fields_top",
           "fields_leaf", "req_id", "key")
INBOUND = ("/register", "/result", "/v2/submit")


def count_fields(obj) -> tuple[int, int]:
    """(top-level fields, leaf values) of a JSON value; a scalar is one of each, an empty container has no leaf."""
    def leaves(x) -> int:
        if isinstance(x, dict):
            return sum(leaves(v) for v in x.values())
        if isinstance(x, list):
            return sum(leaves(v) for v in x)
        return 1

    return (len(obj) if isinstance(obj, (dict, list)) else 1), leaves(obj)


def _json(content: bytes):
    try:
        return json.loads(content) if content else None
    except ValueError:
        return None


def measure(content: bytes) -> list:
    """[bytes, top-level fields, leaf values] of an HTTP body."""
    obj = _json(content)
    return [len(content), *((0, 0) if obj is None else count_fields(obj))]


def _about(body) -> tuple[str, str, str]:
    """(tag, req_id, key) of a request body."""
    if not isinstance(body, dict):
        return "", "", ""
    tag = body.get("epoch", body.get("tag", ""))
    req = body.get("request") if isinstance(body.get("request"), dict) else {}
    rid = body.get("req_id") or body.get("pipeline_id") or req.get("req_id") or ""
    return ("" if not isinstance(tag, int) else tag), rid, body.get("key", "")


class TrafficLog:
    def __init__(self, run_dir, domain: str, arm: str, *, epoch_of: Callable[[float], int],
                 now: Callable[[], float] = time.time) -> None:
        self.path = Path(run_dir) / f"traffic-{domain}.csv"
        self.arm, self.epoch_of, self.now = arm, epoch_of, now
        self._f = self._w = None

    def _write(self, row: Mapping) -> None:
        if self._w is None:
            new = not self.path.exists()
            self._f = self.path.open("a", newline="", buffering=1)  # line-buffered: a killed broker loses no row
            self._w = csv.DictWriter(self._f, fieldnames=COLUMNS)
            if new:
                self._w.writeheader()
        self._w.writerow(row)

    def record(self, sender: str, receiver: str, kind: str, req: list, resp: Optional[list], *, body=None,
               plane: str = "control") -> None:
        """One message and its reply (``req``/``resp`` as ``measure`` gives them; ``resp`` None: no reply)."""
        t = self.now()
        tag, rid, key = _about(body)
        base = {"t": t, "epoch": self.epoch_of(t), "tag": tag, "arm": self.arm, "kind": kind, "plane": plane,
                "req_id": rid, "key": key}
        for d, s, r, m in (("req", sender, receiver, req), ("resp", receiver, sender, resp)):
            if m is not None:
                self._write({**base, "sender": s, "receiver": r, "dir": d, "bytes": m[0], "fields_top": m[1],
                             "fields_leaf": m[2]})

    def observe(self, response, sender: str, receiver: str) -> None:
        """An outbound call and its (read) reply."""
        req = response.request
        self.record(sender, receiver, req.url.path, measure(req.content), measure(response.content),
                    body=_json(req.content))

    def unreplied(self, request, sender: str, receiver: str) -> None:
        """An outbound call sent whole that drew no reply (a read timeout): its request row only."""
        self.record(sender, receiver, request.url.path, measure(request.content), None, body=_json(request.content))

    def inbound(self, path: str, body_bytes: bytes, reply_bytes: bytes, sender: str, receiver: str,
                forwarded: bytes = b"") -> None:
        """An inbound call; a direct-plane stage report's ``x-nps-forwarded`` header also yields the worker's
        measured data hand-offs ([{to, src, dst, req, resp}])."""
        body = _json(body_bytes)
        self.record(sender, receiver, path, measure(body_bytes), measure(reply_bytes), body=body)
        rid = body.get("pipeline_id", "") if isinstance(body, dict) else ""
        for f in _json(forwarded) or ():
            self.record(f["src"], f["dst"], "/execute", f["req"], f["resp"], body={"req_id": rid}, plane="data")

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = self._w = None


class Inbound:
    """ASGI middleware: the ``INBOUND`` calls into a broker, measured on their raw bodies. ``get_log()`` is the
    broker's TrafficLog (None: nothing logged), ``sender_of(path, body)`` the sender's domain."""

    def __init__(self, app, *, get_log: Callable[[], Optional[TrafficLog]], sender_of: Callable, receiver: str):
        self.app, self.get_log, self.sender_of, self.receiver = app, get_log, sender_of, receiver

    async def __call__(self, scope, receive, send):
        log = self.get_log() if scope["type"] == "http" and scope["path"] in INBOUND else None
        if log is None:
            return await self.app(scope, receive, send)
        req, resp = bytearray(), bytearray()

        async def rcv():
            m = await receive()
            if m["type"] == "http.request":
                req.extend(m.get("body", b""))
            return m

        async def snd(m):
            if m["type"] == "http.response.body":
                resp.extend(m.get("body", b""))
            await send(m)

        await self.app(scope, rcv, snd)
        path = scope["path"]
        fwd = dict(scope.get("headers") or ()).get(b"x-nps-forwarded", b"")
        log.inbound(path, bytes(req), bytes(resp), self.sender_of(path, _json(bytes(req))) or "?", self.receiver,
                    fwd)
