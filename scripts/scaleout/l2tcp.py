"""Layer-2 link over one TCP connection, for the E-S two-host split (``scripts.scaleout.stage``): the VMs' firewalls
pass only TCP 8080-8092 between them, so the two emulation bridges are joined by a tap port on each, whose Ethernet
frames travel as ``!H`` length + frame on one TCP stream (TCP_NODELAY). The first host listens on its own address and
accepts only the peer; the second connects, retrying while the listener comes up. A dropped connection ends the link
with exit 1: the run fails, it does not reconnect. Stdlib only; runs in the platform image (python3, iproute2) with
``--privileged --network host``, from the delivered code dir mounted at /w.

    python3 l2tcp.py link --tap nps-tap0 --bridge nps-emu0 --mtu 1500 --listen <vm2-ip>:8091 --peer <vm3-ip>
    python3 l2tcp.py link --tap nps-tap0 --bridge nps-emu0 --mtu 1500 --connect <vm2-ip>:8091

The probe the stage measures the tunnel's base RTT with, between two containers on the joined segment:

    python3 l2tcp.py echo --port 9000          # serves one connection, echoing
    python3 l2tcp.py rtt --to 10.77.0.12:9000  # prints the median of n TCP round trips, ms
"""

from __future__ import annotations

import argparse
import queue
import socket
import statistics
import struct
import sys
import threading
import time

HDR = struct.Struct("!H")  # a frame is at most the tap MTU + 18 bytes of Ethernet header and tag
TUNSETIFF, IFF_TAP, IFF_NO_PI = 0x400454CA, 0x0002, 0x1000


def open_tap(name: str, bridge: str, mtu: int) -> int:
    """A tap device *name* at *mtu*, up, a port of *bridge* (whose MTU must then be *mtu*); its fd. The tap goes
    away with the process."""
    import fcntl
    import os
    import subprocess

    fd = os.open("/dev/net/tun", os.O_RDWR)
    fcntl.ioctl(fd, TUNSETIFF, struct.pack("16sH", name.encode(), IFF_TAP | IFF_NO_PI))
    subprocess.run(["ip", "link", "set", name, "mtu", str(mtu), "master", bridge, "up"], check=True)
    have = int(open(f"/sys/class/net/{bridge}/mtu").read())
    if have != mtu:
        raise SystemExit(f"bridge {bridge} MTU {have} != tap MTU {mtu}")
    return fd


def _tune(s: socket.socket) -> socket.socket:
    s.settimeout(None)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


def connect(addr, wait: float) -> socket.socket:
    """Connect to *addr*, retrying for *wait* s while nothing answers."""
    end = time.monotonic() + wait
    while True:
        try:
            return _tune(socket.create_connection(addr, timeout=5))
        except OSError:
            if time.monotonic() >= end:
                raise
            time.sleep(1)


def listen(addr, peer: str, wait: float) -> socket.socket:
    """The first connection to *addr* from *peer* within *wait* s; any other caller is closed."""
    end = time.monotonic() + wait
    with socket.create_server(addr) as srv:
        while True:
            srv.settimeout(max(end - time.monotonic(), 0.001))
            s, (ip, _) = srv.accept()  # TimeoutError past the deadline
            if ip == peer:
                return _tune(s)
            s.close()


def _recv(sock: socket.socket, n: int) -> bytes:
    b = bytearray()
    while len(b) < n:
        chunk = sock.recv(n - len(b))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        b += chunk
    return bytes(b)


def forward(read, write, sock: socket.socket) -> str:
    """Frames from *read* to *sock* and from *sock* to *write*, one thread each way, until either fails; why."""
    why: queue.Queue = queue.Queue()

    def out():
        while True:
            f = read()
            sock.sendall(HDR.pack(len(f)) + f)

    def into():
        while True:
            write(_recv(sock, HDR.unpack(_recv(sock, HDR.size))[0]))

    def run(f):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            why.put(repr(e))

    for f in (out, into):
        threading.Thread(target=run, args=(f,), daemon=True).start()
    return why.get()


def echo(srv: socket.socket) -> None:
    """Echo one connection on *srv* until it closes."""
    s, _ = srv.accept()
    with _tune(s):
        while chunk := s.recv(4096):
            s.sendall(chunk)


def rtt(addr, n: int, wait: float) -> float:
    """Median of *n* round trips of a 64-byte message to an ``echo``, ms (a first, warm-up one dropped)."""
    msg, out = b"x" * 64, []
    with connect(addr, wait) as s:
        for _ in range(n + 1):
            t = time.perf_counter()
            s.sendall(msg)
            _recv(s, len(msg))
            out.append(time.perf_counter() - t)
    return 1e3 * statistics.median(out[1:])


def _addr(text: str) -> tuple[str, int]:
    host, _, port = text.rpartition(":")
    return host, int(port)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lk = sub.add_parser("link")
    lk.add_argument("--tap", required=True)
    lk.add_argument("--bridge", required=True)
    lk.add_argument("--mtu", type=int, required=True)
    end = lk.add_mutually_exclusive_group(required=True)
    end.add_argument("--listen", type=_addr, help="own address:port; needs --peer")
    end.add_argument("--connect", type=_addr, help="the listener's address:port")
    lk.add_argument("--peer", help="the only address the listener accepts")
    lk.add_argument("--wait", type=float, default=120.0, help="seconds for the other end to come up")
    ec = sub.add_parser("echo")
    ec.add_argument("--port", type=int, required=True)
    rt = sub.add_parser("rtt")
    rt.add_argument("--to", type=_addr, required=True)
    rt.add_argument("-n", type=int, default=20)
    rt.add_argument("--wait", type=float, default=60.0)
    a = ap.parse_args(argv)
    if a.cmd == "echo":
        echo(socket.create_server(("", a.port)))
        return 0
    if a.cmd == "rtt":
        print(f"{rtt(a.to, a.n, a.wait):.3f}")
        return 0
    if a.listen and not a.peer:
        ap.error("--listen needs --peer")
    import os

    fd = open_tap(a.tap, a.bridge, a.mtu)
    sock = listen(a.listen, a.peer, a.wait) if a.listen else connect(a.connect, a.wait)
    print(f"link up: {a.tap} on {a.bridge} (MTU {a.mtu}) <-> {sock.getpeername()[0]}", flush=True)
    why = forward(lambda: os.read(fd, 65535), lambda f: os.write(fd, f), sock)
    print(f"link down: {why}", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
