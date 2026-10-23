"""Per-VM tc agent: WAN shaping, real partitions and a heartbeat heal (V13).

Ported from MELD WP7 (`smp:src/meld/sync/{partition,wan,watchdog}.py`, NPS
cannot import across repos) with the NPS changes of 07 C-S4 and 07b:203:

- listens on 8092, the only free port of the inter-VM band 8080-8092 (F-2);
- one ``prio`` root owns the host interface: band 1:1 takes all unfiltered
  traffic (priomap all zeros, so no TOS value lands in a netem band), 1:2 is
  ``netem loss 100%``, 1:3 onwards one ``netem delay`` per shaped peer;
- ``/shape`` installs the delay table, one u32 ``dst /32`` filter per peer at
  pref 2; ``/isolate`` adds, per peer /32, u32 filters at pref 1 cutting the
  destination ports 8080-8087 (``0x1f90/0xfff8``) and 8088-8091
  (``0x1f98/0xfffc``) into the loss band, so 8092 (this agent) and 22 stay
  reachable and the shaping survives the cut; ``/heal`` removes the cut
  (``keep_shape``) or the whole tree;
- every change is read back (``tc qdisc show``, ``tc filter show``) and
  compared with the requested state; on a mismatch the tree is removed and
  the call fails (500);
- the orchestrator POSTs ``/heartbeat``; once it is older than the timeout the
  agent removes the tree, once, and refuses installs from then on (409).

Only the configured peer addresses (the other VMs) may be shaped or cut, so
no call can touch the management path, and every call (``/status`` included)
must carry the run's shared token in the ``X-NPS-Token`` header (V13 ruling
2): the runner generates one per run and writes it to a 0600 file on each VM;
it is never on a command line and never logged. Stdlib only; runs on the VM host:
    NPS_TC_PEERS=a,b,c NPS_TC_TOKEN_FILE=~/.nps-tc-token python3 -m src.measurement.tc_agent
Env: NPS_TC_PORT (8092), NPS_TC_IFACE (enp1s0), NPS_TC_TIMEOUT s (180),
NPS_TC_POLL s (5), NPS_TC_EXEC (prefix for tc, default "sudo -n"),
NPS_TC_TOKEN_FILE (required; default ~/.nps-tc-token).
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import math
import re
import threading
import time
from typing import Callable

AGENT_PORT = 8092
TOKEN_HEADER = "X-NPS-Token"
#: (value, mask) of the cut destination ports: 8080-8087 and 8088-8091.
CUT_MASKS = ((0x1F90, 0xFFF8), (0x1F98, 0xFFFC))
ISOLATE_PREF = 1
SHAPE_PREF = 2
LOSS_BAND = "1:2"
_LOSS_HANDLE = "20:"
_MAX_PEERS = 13                                   # prio holds 16 bands


class ReadbackMismatch(RuntimeError):
    """The kernel's tc state differs from the requested state (tree removed)."""


class TornDown(RuntimeError):
    """The heartbeat lapsed; the agent installs nothing any more."""


def _delay_band(i: int) -> str:
    return f"1:{3 + i}"


def _ms(value: str, unit: str) -> float:
    return float(value) * {"us": 1e-3, "ms": 1.0, "s": 1e3}[unit]


_NETEM = re.compile(r"^qdisc netem \S+ parent (\S+) (.*)$", re.M)
_DELAY = re.compile(r"delay ([\d.]+)(us|ms|s)(?:\s+([\d.]+)(us|ms|s))?")
_FILTER = re.compile(r"pref (\d+) .*flowid (\S+)")
_MATCH = re.compile(r"match ([0-9a-f]{8})/([0-9a-f]{8}) at (\d+)")


def parse_qdiscs(show: str) -> tuple[bool, dict[str, tuple]]:
    """(our prio root present, {parent band: ("loss",) | ("delay", ms, jitter)})."""
    root = re.search(r"^qdisc prio 1: root", show or "", re.M) is not None
    bands: dict[str, tuple] = {}
    for parent, args in _NETEM.findall(show or ""):
        d = _DELAY.search(args)
        if "loss 100%" in args:
            bands[parent] = ("loss",)
        elif d:
            jit = _ms(d.group(3), d.group(4)) if d.group(3) else 0.0
            bands[parent] = ("delay", _ms(d.group(1), d.group(2)), jit)
        else:
            bands[parent] = ("other", args)
    return root, bands


def parse_filters(show: str) -> set[tuple]:
    """{(pref, flowid, frozenset of (value, mask, offset))} from `tc filter show`."""
    out, cur = set(), None
    for line in (show or "").splitlines() + [""]:
        m = _MATCH.search(line)
        if m and cur is not None:
            cur[2].add((int(m.group(1), 16), int(m.group(2), 16), int(m.group(3))))
            continue
        if cur is not None:
            out.add((cur[0], cur[1], frozenset(cur[2])))
            cur = None
        f = _FILTER.search(line)
        if f:
            cur = (int(f.group(1)), f.group(2), set())
    return out


def _dst(ip: str) -> tuple:
    return (int(ipaddress.IPv4Address(ip)), 0xFFFFFFFF, 16)


class TcAgent:
    """The tested core. ``runner(argv) -> CompletedProcess`` runs tc (the
    daemon prefixes ``sudo -n``); ``clock`` is monotonic seconds."""

    def __init__(self, runner: Callable, *, iface: str = "enp1s0",
                 heartbeat_timeout_s: float = 180.0,
                 clock: Callable[[], float] = time.monotonic,
                 peers: list[str] | None = None, token: str | None = None):
        self._run = runner
        self._token = token
        self.iface = iface
        self.timeout = heartbeat_timeout_s
        self._clock = clock
        self.peers = {str(ipaddress.IPv4Address(p)) for p in (peers or [])}
        self.delays: dict[str, tuple[float, float]] = {}
        self.isolated: list[str] = []
        self.torn = False
        self._last_beat = clock()
        self._lock = threading.RLock()

    # -- tc ------------------------------------------------------------------
    def _tc(self, *args: str, check: bool = True):
        r = self._run(["tc", *args])
        if check and getattr(r, "returncode", 0) != 0:
            raise RuntimeError(f"tc {' '.join(args)}: rc={r.returncode} {r.stderr}")
        return r

    def _clear(self) -> None:
        # rc != 0 on the default root (nothing installed) is not a failure:
        # the read-back decides (MELD R3.5).
        self._tc("qdisc", "del", "dev", self.iface, "root", check=False)

    def _isolate_filters(self, ip: str) -> None:
        for value, mask in CUT_MASKS:
            self._tc("filter", "add", "dev", self.iface, "protocol", "ip",
                     "parent", "1:0", "prio", str(ISOLATE_PREF), "u32",
                     "match", "ip", "dst", f"{ip}/32",
                     "match", "ip", "dport", str(value), f"0x{mask:x}",
                     "flowid", LOSS_BAND)

    def _build(self) -> None:
        """The whole tree from the requested state, under one root."""
        self._clear()
        peers = sorted(self.delays)
        self._tc("qdisc", "add", "dev", self.iface, "root", "handle", "1:", "prio",
                 "bands", str(2 + len(peers)), "priomap", *["0"] * 16)
        self._tc("qdisc", "add", "dev", self.iface, "parent", LOSS_BAND,
                 "handle", _LOSS_HANDLE, "netem", "loss", "100%")
        for i, ip in enumerate(peers):
            d, j = self.delays[ip]
            self._tc("qdisc", "add", "dev", self.iface, "parent", _delay_band(i),
                     "handle", f"{0x30 + i:x}:", "netem", "delay", f"{d}ms",
                     *([f"{j}ms"] if j else []))
            self._tc("filter", "add", "dev", self.iface, "protocol", "ip",
                     "parent", "1:0", "prio", str(SHAPE_PREF), "u32",
                     "match", "ip", "dst", f"{ip}/32", "flowid", _delay_band(i))
        for ip in self.isolated:
            self._isolate_filters(ip)

    def _installed(self) -> bool:
        return bool(self.delays or self.isolated)

    def _expected(self) -> tuple[bool, dict, set]:
        if not self._installed():
            return False, {}, set()
        peers = sorted(self.delays)
        bands = {LOSS_BAND: ("loss",)}
        filters = set()
        for i, ip in enumerate(peers):
            bands[_delay_band(i)] = ("delay", *self.delays[ip])
            filters.add((SHAPE_PREF, _delay_band(i), frozenset({_dst(ip)})))
        for ip in self.isolated:
            for value, mask in CUT_MASKS:
                filters.add((ISOLATE_PREF, LOSS_BAND,
                             frozenset({_dst(ip), (value, mask, 20)})))
        return True, bands, filters

    def readback(self) -> dict:
        """Compare the kernel's tree with the requested one; on any difference
        remove the tree and raise ReadbackMismatch."""
        q = getattr(self._tc("qdisc", "show", "dev", self.iface), "stdout", "")
        f = getattr(self._tc("filter", "show", "dev", self.iface), "stdout", "")
        root, bands = parse_qdiscs(q)
        filters = parse_filters(f)
        want_root, want_bands, want_filters = self._expected()
        same_bands = bands.keys() == want_bands.keys() and all(
            b[0] == w[0] and all(math.isclose(x, y, abs_tol=0.01)
                                 for x, y in zip(b[1:], w[1:]))
            for b, w in ((bands[k], want_bands[k]) for k in want_bands))
        if root != want_root or not same_bands or filters != want_filters:
            self.delays, self.isolated = {}, []
            self._clear()
            raise ReadbackMismatch(
                f"read-back differs from the request on {self.iface}; tree removed. "
                f"qdisc: {q.strip()!r} filter: {f.strip()!r}")
        return {**self.status(), "qdisc": q, "filter": f}

    # -- validation ------------------------------------------------------------
    def _peer(self, ip) -> str:
        if type(ip) is not str:
            raise ValueError(f"not an address: {ip!r}")
        try:
            ip = str(ipaddress.IPv4Address(ip))
        except ipaddress.AddressValueError as e:
            raise ValueError(str(e)) from None
        if self.peers and ip not in self.peers:
            raise ValueError(f"{ip} is not a configured peer")
        return ip

    def _check_live(self) -> None:
        if self.torn:
            raise TornDown("heartbeat lapsed: no rules after teardown")

    # -- operations ------------------------------------------------------------
    def shape(self, table: dict) -> dict:
        """Install ``{peer_ip: {"delay_ms": d, "jitter_ms": j}}`` (one-way)."""
        if type(table) is not dict or not 0 < len(table) <= _MAX_PEERS:
            raise ValueError(f"delays must map 1 to {_MAX_PEERS} peers")
        delays = {}
        for ip, spec in table.items():
            d = spec.get("delay_ms") if type(spec) is dict else None
            j = spec.get("jitter_ms", 0) if type(spec) is dict else None
            if type(d) not in (int, float) or not 0 < d <= 10_000:
                raise ValueError(f"delay_ms for {ip} must be in (0, 10000]")
            if type(j) not in (int, float) or not 0 <= j <= d:
                raise ValueError(f"jitter_ms for {ip} must be in [0, delay_ms]")
            delays[self._peer(ip)] = (float(d), float(j))
        with self._lock:
            self._check_live()
            self.delays = delays
            self._build()
            return self.readback()

    def isolate(self, peer_ips) -> dict:
        """Cut 8080-8091 toward each peer /32; shaping stays as it is."""
        if type(peer_ips) is not list or not peer_ips:
            raise ValueError("peer_ips must be a non-empty list")
        ips = [self._peer(i) for i in peer_ips]
        with self._lock:
            self._check_live()
            new = [i for i in dict.fromkeys(ips) if i not in self.isolated]
            had_tree = self._installed()
            self.isolated = self.isolated + new
            if had_tree:
                for ip in new:
                    self._isolate_filters(ip)
            else:
                self._build()
            return self.readback()

    def heal(self, keep_shape: bool = False) -> dict:
        """Remove the cut (``keep_shape``) or the whole tree."""
        with self._lock:
            if keep_shape and self.delays:
                if self.isolated:
                    self._tc("filter", "del", "dev", self.iface, "parent", "1:",
                             "prio", str(ISOLATE_PREF), check=False)
                self.isolated = []
            else:
                self.delays, self.isolated = {}, []
                self._clear()
            return self.readback()

    def status(self) -> dict:
        return {"delays": {ip: {"delay_ms": d, "jitter_ms": j}
                           for ip, (d, j) in sorted(self.delays.items())},
                "isolated": list(self.isolated), "torn_down": self.torn,
                "stale": self.stale()}

    # -- heartbeat ---------------------------------------------------------------
    def beat(self) -> None:
        self._last_beat = self._clock()

    def stale(self) -> bool:
        return self._clock() - self._last_beat > self.timeout

    def check_once(self) -> bool:
        """Monitor-loop step: on a stale heartbeat remove the tree, once.
        Returns True once torn down."""
        with self._lock:
            if not self.torn and self.stale():
                self.torn = True
                self.delays, self.isolated = {}, []
                self._clear()
                self.readback()
            return self.torn

    # -- HTTP ----------------------------------------------------------------------
    def handle(self, method: str, path: str, body: bytes = b"",
               token: str | None = None) -> tuple[int, bytes]:
        def reply(status, doc):
            return status, json.dumps(doc).encode()
        if self._token is not None and not hmac.compare_digest(
                (token or "").encode(), self._token.encode()):
            return reply(401, {"error": "missing or wrong run token"})
        if method == "GET" and path == "/status":
            return reply(200, self.status())
        if method != "POST" or path not in ("/shape", "/isolate", "/heal", "/heartbeat"):
            return reply(404, {"error": "not found"})
        if path == "/heartbeat":
            self.beat()
            return reply(200, {"ok": True})
        try:
            req = json.loads(body or b"{}")
            if type(req) is not dict:
                raise ValueError("body must be a JSON object")
            if path == "/shape":
                return reply(200, self.shape(req.get("delays")))
            if path == "/isolate":
                return reply(200, self.isolate(req.get("peer_ips")))
            return reply(200, self.heal(keep_shape=bool(req.get("keep_shape"))))
        except TornDown as e:
            return reply(409, {"error": str(e)})
        except ValueError as e:
            return reply(400, {"error": str(e)})
        except RuntimeError as e:
            return reply(500, {"error": str(e)})


def main() -> None:                                   # pragma: no cover - VM host only
    import os
    import shlex
    import subprocess
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import sys
    import time
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} tc-agent: starting pid {os.getpid()}", file=sys.stderr,
          flush=True)  # a start that dies before "up" still leaves a line
    port = int(os.environ.get("NPS_TC_PORT", AGENT_PORT))
    iface = os.environ.get("NPS_TC_IFACE", "enp1s0")
    timeout = float(os.environ.get("NPS_TC_TIMEOUT", "180"))
    poll = float(os.environ.get("NPS_TC_POLL", "5"))
    prefix = shlex.split(os.environ.get("NPS_TC_EXEC", "sudo -n"))
    peers = [p for p in os.environ.get("NPS_TC_PEERS", "").split(",") if p]
    if not peers:
        raise SystemExit("NPS_TC_PEERS (the other VMs' addresses) is required")
    token_file = os.path.expanduser(os.environ.get("NPS_TC_TOKEN_FILE", "~/.nps-tc-token"))
    try:
        with open(token_file) as f:
            token = f.read().strip()
    except OSError:
        token = ""
    if not token:
        raise SystemExit(f"no run token in {token_file} (written by the runner per run)")

    def log(msg):
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} tc-agent: {msg}",
              flush=True)

    def runner(argv):
        try:
            cp = subprocess.run(prefix + argv, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            cp = subprocess.CompletedProcess(argv, 124, "", "timeout")
        if "show" not in argv:
            log(f"{' '.join(argv)} -> rc={cp.returncode} {cp.stderr.strip()}")
        return cp

    agent = TcAgent(runner, iface=iface, heartbeat_timeout_s=timeout, peers=peers, token=token)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status, body):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):                             # noqa: N802
            self._reply(*agent.handle("GET", self.path, token=self.headers.get(TOKEN_HEADER)))

        def do_POST(self):                            # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            status, resp = agent.handle("POST", self.path, body,
                                        token=self.headers.get(TOKEN_HEADER))
            if self.path != "/heartbeat":
                log(f"POST {self.path} {body.decode(errors='replace')} -> {status}")
            self._reply(status, resp)

        def log_message(self, *_a):
            return

    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    log(f"up on :{port} iface={iface} timeout={timeout}s peers={peers} exec={prefix}")
    while True:
        try:
            if agent.check_once():
                log("heartbeat stale -> tc tree removed; refusing installs")
                break
        except RuntimeError as e:                     # read-back after teardown
            log(f"teardown read-back failed: {e}")
            break
        time.sleep(poll)
    while True:                                       # keep /status answering
        time.sleep(3600)


if __name__ == "__main__":
    main()
