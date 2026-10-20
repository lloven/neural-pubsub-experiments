"""The per-VM tc agent (V13; 07 C-S4, 07b:203): /shape, /isolate, /heal with
read-back, heartbeat heal. No real tc: a fake kernel records every argv and
renders `tc qdisc show` / `tc filter show` in iproute2's own output format."""

from __future__ import annotations

import ipaddress
import json
import re
import subprocess

import pytest

from src.measurement import tc_agent as ta

E1, E2, C1, C2 = "193.0.2.35", "193.0.2.50", "193.0.2.51", "193.0.2.52"
IFACE = "enp1s0"


class FakeTc:
    """Enough of tc's state machine for the agent: one prio root, netem
    children, u32 filters. ``drop_filter`` silently loses the n-th filter add
    (the read-back must catch it)."""

    def __init__(self, drop_filter: int | None = None):
        self.calls: list[list[str]] = []
        self.root_bands: int | None = None
        self.netem: dict[str, tuple[str, str]] = {}      # parent -> (handle, args)
        self.filters: list[tuple[int, str, list[str]]] = []
        self._adds = 0
        self.drop_filter = drop_filter

    def __call__(self, argv):
        self.calls.append(list(argv))
        a = list(argv)
        assert a[0] == "tc" and a[3:5] == ["dev", IFACE] or a[2:4] == ["show", "dev"], a
        ok = subprocess.CompletedProcess(a, 0, "", "")
        if a[1:3] == ["qdisc", "show"]:
            return subprocess.CompletedProcess(a, 0, self._qdisc_show(), "")
        if a[1:3] == ["filter", "show"]:
            return subprocess.CompletedProcess(a, 0, self._filter_show(), "")
        if a[1:3] == ["qdisc", "del"]:
            if self.root_bands is None:
                return subprocess.CompletedProcess(
                    a, 2, "", "Error: Cannot delete qdisc with handle of zero.")
            self.root_bands, self.netem, self.filters = None, {}, []
            return ok
        if a[1:3] == ["qdisc", "add"] and a[5] == "root":
            assert self.root_bands is None
            self.root_bands = int(a[a.index("bands") + 1])
            return ok
        if a[1:3] == ["qdisc", "add"] and a[5] == "parent":
            assert self.root_bands is not None
            self.netem[a[6]] = (a[8], " ".join(a[10:]))
            return ok
        if a[1:3] == ["filter", "add"]:
            self._adds += 1
            if self._adds == self.drop_filter:
                return ok
            pref = int(a[a.index("prio") + 1])
            flow = a[a.index("flowid") + 1]
            keys = []
            i = a.index("u32") + 1
            while a[i] == "match":
                if a[i + 2] == "dst":
                    ip = int(ipaddress.ip_address(a[i + 3].split("/")[0]))
                    keys.append(f"match {ip:08x}/ffffffff at 16")
                    i += 4
                else:                                    # ip dport PORT MASK
                    keys.append(f"match {int(a[i + 3]):08x}/{int(a[i + 4], 16):08x} at 20")
                    i += 5
            self.filters.append((pref, flow, keys))
            return ok
        if a[1:3] == ["filter", "del"]:
            pref = int(a[a.index("prio") + 1])
            before = len(self.filters)
            self.filters = [f for f in self.filters if f[0] != pref]
            if before == len(self.filters):
                return subprocess.CompletedProcess(
                    a, 2, "", "Error: Filter with specified priority/protocol not found.")
            return ok
        raise AssertionError(f"unexpected tc call {a}")

    def _qdisc_show(self):
        if self.root_bands is None:
            return ("qdisc fq_codel 0: root refcnt 2 limit 10240p flows 1024 quantum 1514 "
                    "target 5ms interval 100ms memory_limit 32Mb ecn drop_batch 64 \n")
        out = [f"qdisc prio 1: root refcnt 2 bands {self.root_bands} priomap "
               + " ".join(["0"] * 16) + " "]
        for parent, (handle, args) in sorted(self.netem.items()):
            args = re.sub(r"(\d+(?:\.\d+)?)ms", lambda m: f"{float(m.group(1)):g}ms", args).replace("ms ", "ms  ")
            out.append(f"qdisc netem {handle} parent {parent} limit 1000 {args}")
        return "\n".join(out) + "\n"

    def _filter_show(self):
        out, fh = [], 0x800
        for pref in sorted({f[0] for f in self.filters}):
            out.append(f"filter parent 1: protocol ip pref {pref} u32 chain 0 ")
            out.append(f"filter parent 1: protocol ip pref {pref} u32 chain 0 fh {fh:x}: ht divisor 1 ")
            for n, (p, flow, keys) in enumerate(f for f in self.filters if f[0] == pref):
                out.append(f"filter parent 1: protocol ip pref {pref} u32 chain 0 fh {fh:x}::{0x800 + n:x} "
                           f"order {2048 + n} key ht {fh:x} bkt 0 flowid {flow} not_in_hw ")
                out.extend("  " + k for k in keys)
            fh += 1
        return "\n".join(out) + ("\n" if out else "")

    def adds(self, kind):
        return [c for c in self.calls if c[1:3] == [kind, "add"]]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(fake=None, peers=(E2, C1, C2), timeout=180.0):
    fake = fake or FakeTc()
    clock = Clock()
    agent = ta.TcAgent(fake, iface=IFACE, heartbeat_timeout_s=timeout, clock=clock,
                       peers=list(peers))
    return agent, fake, clock


def covered_ports(filter_adds):
    """Destination ports matched by the recorded `match ip dport P MASK` adds."""
    masks = []
    for a in filter_adds:
        if "dport" in a:
            i = a.index("dport")
            masks.append((int(a[i + 1]), int(a[i + 2], 16)))
    return {p for p in range(1, 65536) if any(p & m == v & m for v, m in masks)}


# --- /shape ----------------------------------------------------------------

def test_delay_table_applied_per_pair():
    """Each peer gets its own netem band with its own delay, filtered by /32;
    the read-back confirms the table (15 V13: E1-C, E2-C, E1-E2 differ)."""
    agent, fake, _ = make()
    table = {C1: {"delay_ms": 10.0, "jitter_ms": 1.0}, C2: {"delay_ms": 10.0},
             E2: {"delay_ms": 25.5}}
    rb = agent.shape(table)
    netem = {h: args for _, (h, args) in fake.netem.items()}
    delays = {}
    for pref, flow, keys in fake.filters:
        assert pref == ta.SHAPE_PREF and len(keys) == 1
        ip = str(ipaddress.ip_address(int(keys[0].split()[1].split("/")[0], 16)))
        delays[ip] = fake.netem[flow][1]
    assert delays == {C1: "delay 10.0ms 1.0ms", C2: "delay 10.0ms", E2: "delay 25.5ms"}
    assert len(netem) == 4                       # loss band + one band per peer
    assert rb["delays"] == agent.status()["delays"]
    # all unfiltered traffic goes to band 1:1 (never into a netem band by TOS)
    root = next(c for c in fake.adds("qdisc") if "root" in c)
    assert root[root.index("priomap") + 1:] == ["0"] * 16


def test_shape_rejects_bad_tables():
    agent, fake, _ = make()
    for bad in ({}, {C1: {"delay_ms": 0}}, {C1: {"delay_ms": 20_000}},
                {C1: {"delay_ms": 5, "jitter_ms": 6}}, {"10.9.9.9": {"delay_ms": 5}},
                {"not-an-ip": {"delay_ms": 5}}):
        with pytest.raises(ValueError):
            agent.shape(bad)
    assert fake.adds("qdisc") == []


# --- /isolate ----------------------------------------------------------------

def test_isolate_cuts_only_8080_8091_and_keeps_8092_22():
    agent, fake, _ = make()
    agent.isolate([C1, C2])
    adds = fake.adds("filter")
    assert adds == [
        ["tc", "filter", "add", "dev", IFACE, "protocol", "ip", "parent", "1:0",
         "prio", str(ta.ISOLATE_PREF), "u32", "match", "ip", "dst", f"{ip}/32",
         "match", "ip", "dport", port, mask, "flowid", ta.LOSS_BAND]
        for ip in (C1, C2) for port, mask in (("8080", "0xfff8"), ("8088", "0xfffc"))]
    assert covered_ports(adds) == set(range(8080, 8092))
    assert fake.netem[ta.LOSS_BAND][1] == "loss 100%"


def test_agent_port_not_cut():
    """07 C-S4, re-pointed to 8092 (F-2): the heartbeat and /heal path and ssh
    stay reachable during a partition, or the heartbeat heal would undo it."""
    assert ta.AGENT_PORT == 8092
    agent, fake, _ = make()
    agent.isolate([E2])
    cut = covered_ports(fake.adds("filter"))
    assert ta.AGENT_PORT not in cut and 22 not in cut and 18080 not in cut


def test_isolate_reads_back_exact_filters():
    agent, fake, _ = make()
    rb = agent.isolate([C1])
    assert rb["isolated"] == [C1]
    assert len(fake.filters) == 2
    shows = [c for c in fake.calls if c[2] == "show"]
    assert ["tc", "filter", "show", "dev", IFACE] in shows
    assert ["tc", "qdisc", "show", "dev", IFACE] in shows


def test_shape_and_isolate_share_one_root():
    """A cut on a shaped host adds filters under the same root: the delay
    table survives the partition and the partition heal."""
    agent, fake, _ = make()
    agent.shape({C1: {"delay_ms": 10}, E2: {"delay_ms": 20}})
    roots = len([c for c in fake.adds("qdisc") if "root" in c])
    agent.isolate([C1])
    assert len([c for c in fake.adds("qdisc") if "root" in c]) == roots
    assert not [c for c in fake.calls[-6:] if c[1:3] == ["qdisc", "del"]]
    assert {f[0] for f in fake.filters} == {ta.ISOLATE_PREF, ta.SHAPE_PREF}
    rb = agent.heal(keep_shape=True)
    assert rb["isolated"] == [] and set(rb["delays"]) == {C1, E2}
    assert {f[0] for f in fake.filters} == {ta.SHAPE_PREF}
    agent.heal()
    assert fake.root_bands is None and fake.filters == []


def test_readback_mismatch_raises():
    """A filter the kernel did not keep: heal everything, then raise."""
    agent, fake, _ = make(FakeTc(drop_filter=2))
    with pytest.raises(ta.ReadbackMismatch):
        agent.isolate([C1])
    assert fake.root_bands is None and fake.filters == []
    assert agent.status()["isolated"] == []


def test_readback_mismatch_on_shape_is_a_500():
    agent, fake, _ = make(FakeTc(drop_filter=1))
    status, body = agent.handle("POST", "/shape", json.dumps(
        {"delays": {C1: {"delay_ms": 10}}}).encode())
    assert status == 500 and "read-back" in json.loads(body)["error"]
    assert fake.root_bands is None


# --- heartbeat ---------------------------------------------------------------

def test_heartbeat_expiry_heals():
    agent, fake, clock = make(timeout=180)
    agent.shape({C1: {"delay_ms": 10}})
    agent.isolate([C1])
    clock.t = 100.0
    agent.handle("POST", "/heartbeat")
    clock.t = 279.0
    assert agent.check_once() is False and fake.root_bands is not None
    clock.t = 281.0
    assert agent.check_once() is True
    assert fake.root_bands is None and fake.filters == []
    assert agent.check_once() is True                   # once, idempotent
    assert len([c for c in fake.calls if c[1:3] == ["qdisc", "del"]]) == 2


def test_heal_on_stale_heartbeat():
    """Nothing installed: the del on the default root fails (rc 2) and is
    tolerated (MELD R3.5 crash); after teardown installs are refused (409)."""
    agent, fake, clock = make(timeout=5)
    clock.t = 6.0
    assert agent.check_once() is True
    status, _ = agent.handle("POST", "/isolate", json.dumps({"peer_ips": [C1]}).encode())
    assert status == 409
    assert fake.adds("filter") == []
    status, body = agent.handle("GET", "/status")
    assert status == 200 and json.loads(body)["torn_down"] is True


# --- HTTP surface ------------------------------------------------------------

def test_http_routes():
    agent, fake, _ = make()
    s, b = agent.handle("POST", "/isolate", json.dumps({"peer_ips": [C2]}).encode())
    assert s == 200 and json.loads(b)["isolated"] == [C2]
    s, b = agent.handle("POST", "/isolate", b'{"peer_ips": ["8.8.8.8"]}')
    assert s == 400
    s, b = agent.handle("POST", "/heal", b"{}")
    assert s == 200 and fake.filters == []
    assert agent.handle("GET", "/nope")[0] == 404


def test_requests_without_the_run_token_are_refused():
    """V13 ruling 2: besides the peer allowlist, every call carries the run's token."""
    fake, clock = FakeTc(), Clock()
    agent = ta.TcAgent(fake, iface=IFACE, clock=clock, peers=[E2, C1, C2], token="t" * 32)
    body = json.dumps({"peer_ips": [C1]}).encode()
    for tok in (None, "", "x" * 32):
        assert agent.handle("POST", "/isolate", body, token=tok)[0] == 401
        assert agent.handle("POST", "/heartbeat", token=tok)[0] == 401
        assert agent.handle("GET", "/status", token=tok)[0] == 401
    assert fake.adds("filter") == []
    assert agent.handle("POST", "/isolate", body, token="t" * 32)[0] == 200
    assert agent.handle("GET", "/status", token="t" * 32)[0] == 200


def test_agent_main_refuses_without_a_token_file(tmp_path, monkeypatch):
    monkeypatch.setenv("NPS_TC_PEERS", E2)
    monkeypatch.setenv("NPS_TC_TOKEN_FILE", str(tmp_path / "missing"))
    with pytest.raises(SystemExit, match="token"):
        ta.main()
