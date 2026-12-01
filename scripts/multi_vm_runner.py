#!/usr/bin/env python3
"""Multi-VM experiment runner for 4-domain O-RAN deployment.

Orchestrates experiments across 4 VMs via SSH. Each VM runs a Docker
Compose stack with a broker (none on the cloud's second VM) and N_w workers
(``deploy/capacity/<vm>.json``). The runner:
1. Deploys the Docker image to all VMs
2. Starts compose stacks on all VMs
3. Waits for brokers to federate
4. Starts workload on the primary VM
5. Waits for completion
6. Collects results via rsync
7. Tears down compose stacks

Usage:
    python3 -m scripts.multi_vm_runner --config market-quad --seed 42
    python3 -m scripts.multi_vm_runner --config gov-edge-only --seed 42
    python3 -m scripts.multi_vm_runner --dry-run  # print commands only
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VM topology
# ---------------------------------------------------------------------------

@dataclass
class VMConfig:
    """Configuration for a single VM in the cluster."""
    name: str
    ip: str
    ssh_host: str  # SSH alias or user@host
    env_file: str  # Path to .env file (relative to deploy/)
    site: str      # "edge" or "cloud"
    domain: str    # d1, d2, d3, d4

# Placeholder VMS — override with real IPs and SSH aliases in a git-ignored
# `scripts/multi_vm_config_local.py` module that exports a `VMS` list with the
# same shape. See `deploy/vm*.env.example` for the matching env file templates.
# The placeholder values below are intentionally not valid hosts: running the
# orchestrator without a local override fails fast at SSH resolution.
VMS = [
    VMConfig("vm1", "<vm-1-ip>", "<vm-1-ssh-alias>", "vm1-edge-du.env",   "edge",  "d1"),
    VMConfig("vm2", "<vm-2-ip>", "<vm-2-ssh-alias>", "vm2-edge-ric.env",  "edge",  "d2"),
    VMConfig("vm3", "<vm-3-ip>", "<vm-3-ssh-alias>", "vm3-cloud-nrt.env", "cloud", "d3"),
    VMConfig("vm4", "<vm-4-ip>", "<vm-4-ssh-alias>", "vm4-cloud-smo.env", "cloud", "d4"),
]

try:
    from scripts.multi_vm_config_local import VMS  # noqa: F811
    logger.info("Loaded local VM config from multi_vm_config_local.py")
except ImportError:
    pass

DEPLOY_DIR = Path(__file__).parent.parent / "deploy"
TOPOLOGY_FILE = DEPLOY_DIR / "topology.yaml"   # E1, E2, C: the layout (V2, V14)
CAPACITY_DIR = DEPLOY_DIR / "capacity"  # <vm>.json, written by calibrate_inference

#: The inter-VM firewall passes 8080-8092 only: broker 8080, workers 8081 to
#: 8080 + N_w, tc agent 8092 (15 section 1, F-14). So at most 11 workers.
N_W_MAX = 11
RESULTS_BASE = Path(__file__).parent.parent / "results"
#: The code directory on every VM; NPS_REMOTE_DIR overrides it (the v2 testbed tree is not the v1 one).
REMOTE_PROJECT_DIR = os.environ.get("NPS_REMOTE_DIR", "~/neural-pubsub")

# Module-level override for local VM detection.
# Set via --local-vm CLI flag or auto-detected from hostname.
_LOCAL_VM_OVERRIDE: str | None = None

# ---------------------------------------------------------------------------
# Local VM detection
# ---------------------------------------------------------------------------

import socket


def _source_ip_for(host: str) -> str | None:
    """Local address the kernel would use to reach *host*, or None.

    Equals *host* itself exactly when *host* is one of this machine's own
    addresses. The UDP "connect" sends no packet -- it only asks the routing
    table -- so this costs nothing and needs no reachability. Returns None for
    an SSH alias or any name that does not resolve.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((host, 22))
            return sock.getsockname()[0]
    except OSError:
        return None


def is_local_vm(
    vm: VMConfig, local_vm_override: str | None = None,
) -> bool:
    """Check if *vm* is the local machine (no SSH needed).

    When the orchestrator runs on VM1, operations for VM1 can be
    executed locally (subprocess) instead of via SSH, making them
    immune to SSH connection drops.

    Detection priority:
    1. Explicit override (--local-vm CLI or module-level _LOCAL_VM_OVERRIDE).
    2. Hostname match against vm.name or vm.ssh_host.
    3. vm.ssh_host is one of this machine's own addresses.
    """
    override = local_vm_override or _LOCAL_VM_OVERRIDE
    if override:
        return vm.name == override or vm.ssh_host == override
    hostname = socket.gethostname()
    if hostname == vm.name or hostname == vm.ssh_host:
        return True
    return _source_ip_for(vm.ssh_host) == vm.ssh_host


def _local_run(
    cmd: str,
    dry_run: bool = False,
    timeout: int = 60,
    check: bool = False,
    input: str | None = None,
) -> str:
    """Execute a command locally (for VM1 operations).

    Same interface as _ssh but runs via subprocess.run(shell=True); *input* goes to its stdin.
    """
    if dry_run:
        logger.info("[DRY RUN] LOCAL: %s", cmd)
        return ""
    logger.info("[LOCAL] %s", cmd)
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=timeout, input=input,
    )
    if result.returncode != 0:
        logger.error("Local command failed (rc=%d): %s", result.returncode, result.stderr)
        if check:
            raise subprocess.CalledProcessError(
                result.returncode, cmd, result.stdout, result.stderr,
            )
    return result.stdout


def _exec(
    vm: VMConfig,
    cmd: str,
    dry_run: bool = False,
    timeout: int = 60,
    check: bool = False,
    local_vm_override: str | None = None,
    input: str | None = None,
) -> str:
    """Execute a command on *vm*, locally or via SSH; *input* goes to the command's stdin.

    Routes to _local_run when the VM is the local machine, _ssh with
    retry otherwise.
    """
    if is_local_vm(vm, local_vm_override):
        return _local_run(cmd, dry_run=dry_run, timeout=timeout, check=check, input=input)
    return _ssh(vm.ssh_host, cmd, dry_run=dry_run, timeout=timeout, check=check,
                retries=2, input=input)


# ---------------------------------------------------------------------------
# tc agent: WAN delay table, real partitions, heartbeat (V13)
# ---------------------------------------------------------------------------

WAN_INTERFACE = "enp1s0"  # Primary interface on 5GTNF VMs (not eth0)
WAN_FILE = DEPLOY_DIR / "wan.yaml"
TC_AGENT_PORT = 8092      # src.measurement.tc_agent.AGENT_PORT (stdlib, VM side)
TC_HEARTBEAT_TIMEOUT_S = 180
TC_HEARTBEAT_EVERY_S = 30.0
TC_CALL_TIMEOUT_S = 30.0  # a tc call via sudo can stall in 5 s resolver quanta on a VM (11 s seen); heartbeats pass their own
TC_SESSION = "nps-tc"
#: Every non-inference process on a VM (brokers, workers, generators, the tc agent) runs on the control core, the
#: same for every arm (orchestrator ruling R5); the inference server has the bench's cpuset.
CONTROL_CPUSET = "0"     # tmux session running the agent on each VM
TC_TOKEN_FILE = "~/.nps-tc-token"   # 0600, one token per run (V13 ruling 2)
TC_TOKEN_HEADER = "X-NPS-Token"     # src.measurement.tc_agent.TOKEN_HEADER
#: The current run's agent token; never logged, never on a command line.
#: ponytail: module state, one run per process (the 5GTN lock allows one).
_tc_token: str | None = None


def _vm_domains() -> dict[str, str]:
    """VM name -> topology domain (E1, E2, C) from deploy/topology.yaml."""
    from src.market.routes import load_topology
    topo = load_topology(TOPOLOGY_FILE)
    dom = {e.vm: name for name, e in topo.edges.items()}
    for name, c in topo.clouds.items():
        dom.update({v: name for v in c.vms})
    return dom


def load_wan(path: Path | None = None, rtt_ms: float | None = None) -> dict:
    """deploy/wan.yaml: round-trip times per domain pair, every pair named; ``rtt_ms`` (a row's ``wan_rtt_ms``, E-R)
    sets every pair's round trip."""
    import yaml
    path = Path(path or WAN_FILE)
    doc = yaml.safe_load(path.read_text())
    pairs = doc.get("pairs") or {}
    doms = sorted(set(_vm_domains().values()))
    want = {frozenset((x, y)) for i, x in enumerate(doms) for y in doms[i + 1:]}
    got = {frozenset(k.split("-")) for k in pairs}
    if got != want or len(got) != len(pairs):
        raise ValueError(f"{path}: pairs must name each of "
                         f"{sorted('-'.join(sorted(p)) for p in want)} once, got {sorted(pairs)}")
    for k, v in pairs.items():
        if not isinstance(v, dict) or not isinstance(v.get("rtt_ms"), (int, float)) \
                or v["rtt_ms"] <= 0:
            raise ValueError(f"{path}: {k}.rtt_ms must be a positive number")
    if rtt_ms is not None:
        doc = {**doc, "pairs": {k: {**v, "rtt_ms": float(rtt_ms)} for k, v in pairs.items()}}
    return doc


def delay_tables(wan: dict) -> dict[str, dict[str, dict]]:
    """Per VM, its agent's /shape table: one-way delay rtt/2 toward every VM
    of another domain (both ends shape, so the pair's round trip is rtt)."""
    dom = _vm_domains()
    rtt = {frozenset(k.split("-")): v["rtt_ms"] for k, v in wan["pairs"].items()}
    jitter = wan.get("jitter_ms", 0)
    return {vm.name: {peer.ip: {"delay_ms": rtt[frozenset((dom[vm.name], dom[peer.name]))] / 2,
                                "jitter_ms": jitter}
                      for peer in VMS if dom[peer.name] != dom[vm.name]}
            for vm in VMS}


def _agent_post(vm: VMConfig, path: str, body: dict | None = None,
                timeout: float = TC_CALL_TIMEOUT_S) -> dict:
    """POST to *vm*'s tc agent; raises unless it answers 200."""
    import json
    import urllib.error
    import urllib.request
    req = urllib.request.Request(
        f"http://{vm.ip}:{TC_AGENT_PORT}{path}", method="POST",
        data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json", TC_TOKEN_HEADER: _tc_token or ""})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"tc agent {vm.name}{path}: {e.code} {e.read()!r}") from None


def _wait_for_agents(dry_run: bool = False, timeout_s: float = 15.0) -> None:
    if dry_run:
        return
    deadline = time.time() + timeout_s
    for vm in VMS:
        while True:
            try:
                _agent_post(vm, "/heartbeat", timeout=2.0)
                break
            except (OSError, RuntimeError):
                if time.time() > deadline:
                    raise RuntimeError(f"tc agent on {vm.name} not answering on "
                                       f":{TC_AGENT_PORT}") from None
                time.sleep(0.5)


def _put_secret(vm: VMConfig, path: str, text: str) -> None:
    """Write *text* to *path* (mode 0600) on *vm* through stdin, so it is on
    no command line and in no log line."""
    if is_local_vm(vm):
        p = Path(os.path.expanduser(path))
        p.touch(mode=0o600)
        p.chmod(0o600)
        p.write_text(text)
        return
    subprocess.run(["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10",
                    vm.ssh_host, f"umask 077 && cat > {path}"],
                   input=text, text=True, capture_output=True, timeout=30, check=True)


def _start_agent(vm: VMConfig, dry_run: bool = False) -> None:
    """(Re)start *vm*'s agent in tmux, peers = the other VMs only; tmux's own errors go to tc-agent.log."""
    peers = ",".join(p.ip for p in VMS if p is not vm)
    _exec(vm, (
        f"cd {REMOTE_PROJECT_DIR} && "
        f"(tmux kill-session -t {TC_SESSION} 2>/dev/null; true) && "
        f"tmux new-session -d -s {TC_SESSION} "
        f"'NPS_TC_PEERS={peers} NPS_TC_IFACE={WAN_INTERFACE} "
        f"NPS_TC_TOKEN_FILE={TC_TOKEN_FILE} "
        f"NPS_TC_TIMEOUT={TC_HEARTBEAT_TIMEOUT_S} "
        f"taskset -c {CONTROL_CPUSET} python3 -m src.measurement.tc_agent >> tc-agent.log 2>&1' 2>> tc-agent.log"),
        dry_run=dry_run, check=True)


def _agent_up(vm: VMConfig) -> bool:
    try:
        _agent_post(vm, "/heartbeat", timeout=2.0)
        return True
    except (OSError, RuntimeError):
        return False


def start_tc_agents(dry_run: bool = False) -> None:
    """(Re)start the agent on every VM. The agent itself runs tc through ``sudo -n`` on its host. A fresh token
    per run goes to each VM's TC_TOKEN_FILE; every agent call carries it. An agent that does not come up is
    restarted once (the campaign once saw one never start, with nothing in its log)."""
    import secrets
    global _tc_token
    _tc_token = secrets.token_hex(16)
    for vm in VMS:
        if not dry_run:
            _put_secret(vm, TC_TOKEN_FILE, _tc_token)
        _start_agent(vm, dry_run=dry_run)
    try:
        _wait_for_agents(dry_run=dry_run)
    except RuntimeError as e:
        logger.warning("%s; restarting the agents that do not answer, once", e)
        for vm in VMS:
            if not _agent_up(vm):
                _start_agent(vm, dry_run=dry_run)
        _wait_for_agents(dry_run=dry_run)


def _tc_tree_left(vm: VMConfig) -> bool:
    """Does *vm* still carry a shaping tree (the agent's root is a prio qdisc)?"""
    return "prio" in (_exec(vm, f"tc qdisc show dev {WAN_INTERFACE}") or "")


def stop_tc_agents(dry_run: bool = False) -> None:
    """Remove every tree (read back by the agent), then stop the agents.
    Every VM is attempted; the first failure is raised after the loop."""
    global _tc_token
    err = None
    for vm in VMS:
        try:
            if not dry_run:
                _agent_post(vm, "/heal", {})
        except Exception as e:                          # noqa: BLE001
            # the reply can miss its timeout after the agent healed: the read-back decides, not the reply
            left = _tc_tree_left(vm)
            if left:
                _exec(vm, f"sudo -n tc qdisc del dev {WAN_INTERFACE} root")
                left = _tc_tree_left(vm)
            if left:
                err = err or e
                logger.error("tc heal on %s failed: %s; tree still there after sudo tc qdisc del "
                             "dev %s root", vm.name, e, WAN_INTERFACE)
            else:
                logger.warning("tc heal on %s: %s; read back, no tree left", vm.name, e)
        _exec(vm, f"tmux kill-session -t {TC_SESSION} 2>/dev/null || true; "
                  f"rm -f {TC_TOKEN_FILE}", dry_run=dry_run)
    _tc_token = None
    if err:
        raise err


class _Heartbeat:
    """Beats every agent until stopped; if the orchestrator dies the beats
    stop and each agent removes its tree after TC_HEARTBEAT_TIMEOUT_S."""

    def __init__(self, dry_run: bool = False):
        import threading
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._dry = dry_run

    def _loop(self):
        while True:
            for vm in VMS:
                try:
                    _agent_post(vm, "/heartbeat", timeout=5.0)
                except Exception as e:                  # noqa: BLE001
                    logger.warning("heartbeat to %s failed: %s", vm.name, e)
            if self._stop.wait(TC_HEARTBEAT_EVERY_S):
                return

    def __enter__(self):
        if not self._dry:
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t.is_alive():
            self._t.join(timeout=10)


def shape_wan(dry_run: bool = False, rtt_ms: float | None = None) -> dict:
    """Install deploy/wan.yaml's delay table (every pair at ``rtt_ms`` if given) on every VM; returns the run
    record."""
    wan = load_wan(rtt_ms=rtt_ms)
    tables = delay_tables(wan)
    record = {"pairs": wan["pairs"], "jitter_ms": wan.get("jitter_ms", 0), "wan_rtt_ms": rtt_ms,
              "tables": tables, "readback": {}}
    for vm in VMS:
        if dry_run:
            logger.info("[DRY RUN] tc agent %s /shape %s", vm.name, tables[vm.name])
            continue
        record["readback"][vm.name] = _agent_post(vm, "/shape", {"delays": tables[vm.name]})
    return record


def inject_partition(
    side_a: list[VMConfig],
    side_b: list[VMConfig],
    delay_s: float = 0,
    duration_s: float = 120,
    dry_run: bool = False,
) -> list[dict]:
    """Cut every VM of *side_a* from every VM of *side_b* for *duration_s*.

    A real network cut (11b row 14): each VM's agent drops its egress to the
    other side's /32s on ports 8080-8091, read back by the agent; 8092 and 22
    stay up, the delay table stays installed. Heals (keeping the shaping) on
    every VM even when a cut fails. Returns the agents' read-backs.
    """
    if delay_s > 0 and not dry_run:
        time.sleep(delay_s)
    cuts = [(vm, side_b) for vm in side_a] + [(vm, side_a) for vm in side_b]
    events = []
    try:
        for vm, other in cuts:
            peers = [p.ip for p in other]
            if dry_run:
                logger.info("[DRY RUN] tc agent %s /isolate %s", vm.name, peers)
                continue
            events.append({"t": time.time(), "vm": vm.name, "isolate": peers, "peer_vms": [p.name for p in other],
                           "readback": _agent_post(vm, "/isolate", {"peer_ips": peers})})
        if not dry_run:
            time.sleep(duration_s)
    finally:
        err = None
        for vm, _ in cuts:
            if dry_run:
                continue
            try:
                events.append({"t": time.time(), "vm": vm.name, "heal": True,
                               "readback": _agent_post(vm, "/heal", {"keep_shape": True})})
            except Exception as e:                      # noqa: BLE001
                err = err or e
                logger.error("partition heal on %s failed: %s", vm.name, e)
        if err:
            raise err
    return events

# ---------------------------------------------------------------------------
# Failure injection (SSH-based, no sudo needed)
# ---------------------------------------------------------------------------

def inject_remote_kill(
    vm: VMConfig,
    container: str | list[str],
    delay_s: int = 0,
    dry_run: bool = False,
) -> None:
    """Kill one or more containers on a remote VM via SSH.

    Sleeps delay_s seconds, then runs ``docker kill``. Accepts a single
    container name or a list (for bulk failure injection, e.g. killing
    all N_w workers on a VM). Designed to be called in a daemon thread
    from run_single().

    Raises on a non-zero exit, and that is load-bearing. This ran with
    ``check=False`` for an entire campaign: the kill list named containers that
    did not exist, ``docker kill`` returned "No such container" 2,970 times, each
    miss was logged at WARNING, and every run continued and recorded a complete
    corpus with no treatment in it. An injector that cannot fail cannot be
    trusted to have injected.
    """
    if delay_s > 0 and not dry_run:
        time.sleep(delay_s)
    if isinstance(container, list):
        containers_str = " ".join(container)
    else:
        containers_str = container
    _ssh(vm.ssh_host, f"docker kill {containers_str}", dry_run=dry_run, check=True)
    return assert_not_restarted(vm, containers_str.split(), dry_run=dry_run)


def assert_not_restarted(vm: VMConfig, names: list[str], dry_run: bool = False) -> int:
    """C-S3: a killed container must stay dead. The deploy composes carry no
    restart policy; this reads Docker's own count to prove it. Every name must
    be listed with RestartCount 0 and state exited or dead; returns how many
    kills are so verified (BUG-003: a kill is counted only once it held)."""
    if dry_run:
        return 0
    out = _ssh(vm.ssh_host,
               "docker inspect -f '{{.Name}} {{.RestartCount}} {{.State.Status}}' "
               + " ".join(names), check=True)
    seen = {}
    for line in out.splitlines():
        parts = line.strip().lstrip("/").split()
        if len(parts) == 3:
            seen[parts[0]] = parts
    for name in names:
        if name not in seen:
            raise RuntimeError(f"{name} on {vm.name}: not listed by docker inspect after "
                               f"the kill; the kill cannot be verified")
        _, restarts, status = seen[name]
        if restarts != "0" or status not in ("exited", "dead"):
            raise RuntimeError(
                f"{name} on {vm.name} restarted after the kill "
                f"(RestartCount {restarts}, {status}): the cell is invalid")
    return len(names)


LOCK_PATH = "~/5GTN-LOCK"
LOCK_OWNER = "NPS-v2"
#: The inter-VM band (broker, workers, tc agent): nothing may listen there
#: before our start (MELD's brain and watchdog use 8080 and 8090).
BAND = range(8080, 8093)


def set_aside_stale_run_dirs(results_subdir: str, run_id: str, dry_run: bool = False, vms=None) -> None:
    """Move an earlier copy of *run_id*'s directory aside on every VM (or on *vms*), so a rerun starts empty.

    Brokers and generators append to their logs, so a leftover directory on any VM
    silently merges two runs (the first testbed smoke's HBA rerun on vm2 and vm3).
    """
    d = f"results/{results_subdir}/{run_id}"
    for vm in VMS if vms is None else vms:
        _exec(vm, f"cd {REMOTE_PROJECT_DIR} && if [ -e {d} ]; then mkdir -p results/{results_subdir}/.stale && "
                  f"mv {d} results/{results_subdir}/.stale/{run_id}-$(date +%s); fi", dry_run=dry_run)


def assert_cluster_idle(vm: VMConfig, session: str, dry_run: bool = False) -> None:
    """Refuse to start while anyone else, or a run of ours, uses *vm* (G-6).

    Refuses on a running ``meld-brain`` or campaign container, on any
    listener in 8080-8092, and on a ``~/5GTN-LOCK`` that is not this
    session's (12-PLAN section 8: one study holds the four VMs at a time).
    Two campaigns once ran a few minutes apart on the same hosts; one's
    ``compose down`` tore down the other's containers mid-measurement and the
    corrupted corpus looked normal.
    """
    if dry_run:
        return
    out = _exec(vm, "docker ps --format '{{.Names}}'; echo ---; ss -ltnH; "
                    f"echo ---; cat {LOCK_PATH} 2>/dev/null || true")
    containers, listeners, lock = (out.split("---", 2) + ["", ""])[:3]
    busy = [n for n in containers.split() if re.search(r"meld-brain|broker|npubsub-workload|nps-emu", n)]
    ports = sorted({int(p) for p in re.findall(r"\S*:(\d+)\s", listeners + " ")
                    if int(p) in BAND})
    held = lock.strip() and f"session={session}" not in lock.split()
    if busy or ports or held:
        raise RuntimeError(
            f"{vm.name} is in use: containers {busy}, band listeners {ports}, "
            f"lock {lock.strip()!r}. Refusing to start; wait for its owner's "
            f"teardown (5GTN lock protocol).")


def write_lock(vm: VMConfig, session: str, expected_end: float,
               dry_run: bool = False, start: float | None = None) -> None:
    """Write (or refresh, keeping *start*) this session's lock."""
    import datetime as _dt
    iso = lambda t: _dt.datetime.fromtimestamp(t, _dt.timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    text = (f"owner={LOCK_OWNER}\nsession={session}\nstart={iso(start or time.time())}\n"
            f"expected_end={iso(expected_end)}\n")
    _exec(vm, f"printf '%s' '{text}' > {LOCK_PATH}", dry_run=dry_run, check=True)


def remove_lock(vm: VMConfig, session: str, dry_run: bool = False) -> None:
    """Remove the lock only if it is this session's."""
    _exec(vm, f"grep -qx 'session={session}' {LOCK_PATH} 2>/dev/null && "
              f"rm -f {LOCK_PATH} || true", dry_run=dry_run)


def assert_containers_exist(vm: VMConfig, names: list[str],
                            dry_run: bool = False) -> None:
    """Fail before the run if any injection target does not exist on `vm`.

    ``inject_remote_kill`` raises on a miss, but it fires from a daemon thread,
    where an exception prints a traceback and is otherwise discarded -- the run
    continues and records a full corpus with no treatment in it. Raising there is
    necessary and not sufficient; the targets have to be checked while there is
    still a caller to stop.

    Cheap enough to run unconditionally: one ``docker inspect`` per host.
    """
    if dry_run or not names:
        return
    listed = _ssh(
        vm.ssh_host,
        "docker inspect --format '{{.Name}}' " + " ".join(names)
        + " 2>/dev/null | tr -d '/' || true",
    )
    found = {line.strip() for line in listed.splitlines() if line.strip()}
    missing = [n for n in names if n not in found]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(names)} injection targets do not exist on "
            f"{vm.ssh_host}: {missing}. Refusing to run: a kill list that "
            f"resolves to nothing yields a clean corpus with no treatment in it."
        )


# ---------------------------------------------------------------------------
# SSH helpers
# ---------------------------------------------------------------------------

def _ssh(host: str, cmd: str, dry_run: bool = False, timeout: int = 60,
         check: bool = False, retries: int = 0, retry_delay: float = 2.0, input: str | None = None) -> str:
    """Execute a command on a remote host via SSH.

    Args:
        check: If True, raise subprocess.CalledProcessError on non-zero exit.
        retries: Number of retries on *connection* failures (TimeoutExpired,
            OSError). Command-level failures (non-zero exit) are NOT retried.
        retry_delay: Initial delay between retries (doubles each attempt).
    """
    full_cmd = ["ssh", "-o", "StrictHostKeyChecking=no",
                "-o", "ConnectTimeout=10", host, cmd]
    if dry_run:
        logger.info("[DRY RUN] %s: %s", host, cmd)
        return ""
    for attempt in range(retries + 1):
        try:
            logger.info("[SSH] %s: %s", host, cmd)
            result = subprocess.run(
                full_cmd, capture_output=True, text=True, timeout=timeout, input=input,
            )
            if result.returncode != 0:
                logger.error("SSH failed on %s: %s", host, result.stderr)
                if check:
                    raise subprocess.CalledProcessError(
                        result.returncode, full_cmd, result.stdout, result.stderr,
                    )
            return result.stdout
        except (subprocess.TimeoutExpired, OSError) as exc:
            if attempt < retries:
                delay = retry_delay * (2 ** attempt)
                logger.warning(
                    "SSH to %s failed (attempt %d/%d), retrying in %.0fs: %s",
                    host, attempt + 1, retries + 1, delay, exc,
                )
                time.sleep(delay)
            else:
                raise


def _rsync(src_host: str, src_path: str, dst_path: str, dry_run: bool = False) -> None:
    """Rsync results from a remote host."""
    full_cmd = ["rsync", "-az", "--ignore-errors", f"{src_host}:{src_path}", dst_path]
    if dry_run:
        logger.info("[DRY RUN] rsync %s:%s -> %s", src_host, src_path, dst_path)
        return
    logger.info("[RSYNC] %s:%s -> %s", src_host, src_path, dst_path)
    os.makedirs(dst_path, exist_ok=True)
    result = subprocess.run(full_cmd, capture_output=True, text=True)
    if result.returncode not in (0, 23):  # 23 = partial transfer (permission errors)
        logger.error("rsync failed: %s", result.stderr)
        raise subprocess.CalledProcessError(result.returncode, full_cmd)

# ---------------------------------------------------------------------------
# Deployment
# ---------------------------------------------------------------------------

_RSYNC_EXCLUDES = [
    ".git", "results", "__pycache__", ".pytest_cache",
    "*.pyc", ".mypy_cache", "logs", ".env.local",
    # Never overwrite per-VM config (SSH aliases differ laptop vs VM1)
    "scripts/multi_vm_config_local.py",
    # Never overwrite the HOST-LOCAL action log. It is written on the VM and
    # the workstation's copy is stale by construction; without this, every
    # deploy replaced the remote log with an April snapshot and silently
    # destroyed entries that had been verified present hours earlier.
    "OPERATIONS_LOG.md",
    # The laptop's capacity fixtures (local smoke only); the VMs' files come from the 5GTN bench.
    "deploy/local/capacity",
]
#: The S-2 bench writes deploy/capacity/<vm>.json ON the VM. Protected, not
#: excluded (V13 ruling 1): --delete never removes the VM's files, and the
#: committed laptop copies (the source of truth after fetch_capacity) are
#: still delivered. The model files (deploy/models/, gitignored) likewise.
_RSYNC_FILTERS = ["P deploy/capacity/***", "P deploy/models/***"]


def _write_deploy_marker(dry_run: bool = False) -> str:
    """Record the source commit so an rsynced platform can be identified.

    Clusters are populated by rsync, never by git push, so the copy on a VM has
    no history. Without a marker, a study repo running ON a VM cannot verify it
    is executing against its pinned platform -- and the check that exists to
    make a campaign reproducible would have to be skipped there.
    """
    import subprocess as _sp
    root = Path(__file__).parent.parent
    try:
        out = _sp.run(["git", "rev-parse", "HEAD"], cwd=root,
                      capture_output=True, text=True).stdout
        sha = out.strip() if isinstance(out, str) else ""
    except Exception:                                   # noqa: BLE001
        sha = ""
    # Never let recording identity break a deploy: a missing marker degrades
    # the pin check to "cannot verify", which the caller already handles.
    if sha and not dry_run:
        try:
            (root / ".deployed-commit").write_text(sha + "\n")
        except OSError:
            pass
    return sha


_RSYNC_SSH = "ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10"


def _rsync_target(vm: VMConfig) -> str:
    return vm.ssh_host if "@" in vm.ssh_host else f"lloven@{vm.ssh_host}"


def fetch_capacity(vm: VMConfig, dry_run: bool = False) -> list[str] | None:
    """Copy ``deploy/capacity/<vm>.json`` back from *vm* after the S-2 bench.

    Returns the rsync argv (None for the local VM, whose file is already in
    place). The fetched file is committed (scrubbed) before any campaign.
    """
    if is_local_vm(vm):
        return None
    argv = ["rsync", "-az", "-e", _RSYNC_SSH,
            f"{_rsync_target(vm)}:{REMOTE_PROJECT_DIR}/deploy/capacity/{vm.name}.json",
            str(CAPACITY_DIR / f"{vm.name}.json")]
    if dry_run:
        logger.info("[DRY RUN] %s", " ".join(argv))
        return argv
    CAPACITY_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(argv, check=True, capture_output=True, text=True)
    return argv


def deploy_code(dry_run: bool = False) -> None:
    """Rsync the codebase from the local VM to all remote VMs.

    Skips the local VM (detected via is_local_vm).  Excludes .git,
    results, and caches to keep the transfer fast.
    """
    if not dry_run and _tree_dirty():  # the marker would name a commit the shipped files are not
        raise RuntimeError("tracked files differ from the commit: commit them before a deploy, deploy refused")
    # Record the source commit before copying, so every deployed tree carries
    # its identity. rsync moves files, not history; without this a study repo
    # running ON a VM cannot verify it is executing against its pinned platform.
    sha = _write_deploy_marker(dry_run=dry_run)
    if sha:
        logger.info("Deploy marker: %s", sha[:12])

    src = str(DEPLOY_DIR.parent) + "/"  # trailing slash = contents only
    for vm in VMS:
        if is_local_vm(vm):
            logger.info("Skipping code deploy to %s (local VM).", vm.name)
            continue
        # Use vm.ssh_host for rsync — it respects SSH config aliases
        # (e.g. a proxied alias when run from a workstation) and direct
        # user@host when run from inside the testbed.
        dst = f"{_rsync_target(vm)}:{REMOTE_PROJECT_DIR}/"
        exclude_flags = []
        for pattern in _RSYNC_EXCLUDES:
            exclude_flags.extend(["--exclude", pattern])
        for rule in _RSYNC_FILTERS:
            exclude_flags.extend(["--filter", rule])
        full_cmd = [
            "rsync", "-az", "--delete", "-e", _RSYNC_SSH,
        ] + exclude_flags + [src, dst]
        if dry_run:
            logger.info("[DRY RUN] rsync code to %s", vm.name)
            continue
        logger.info("[RSYNC] code -> %s (%s)", vm.name, dst)
        result = subprocess.run(full_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error("Code deploy to %s failed: %s", vm.name, result.stderr)
            raise subprocess.CalledProcessError(result.returncode, full_cmd)


#: (tag, Dockerfile) built by deploy_image, both from the repo root.
IMAGES = (("neural-pubsub:latest", "Dockerfile"),
          ("nps-inference:latest", "deploy/Dockerfile.inference"))


def deploy_image(dry_run: bool = False, platform: str = "linux/amd64") -> None:
    """Build the platform and inference images for *platform*, ship them to all VMs.

    buildx with an explicit platform: a plain ``docker build`` on the arm64
    laptop yields arm64 images that do not run on amd64 VMs (11b R-7). The
    VMs' architecture is recorded by the S-1 probe; pass it as ``--platform``.
    """
    logger.info("Building Docker images for %s...", platform)
    if not dry_run:
        for tag, dockerfile in IMAGES:
            subprocess.run(
                ["docker", "buildx", "build", "--platform", platform,
                 "-f", dockerfile, "-t", tag, "--load", "."],
                cwd=DEPLOY_DIR.parent,
                check=True,
            )
        subprocess.run(
            ["docker", "save", *(t for t, _ in IMAGES), "-o", "/tmp/npubsub.tar"],
            check=True,
        )
    for vm in VMS:
        if not dry_run:
            subprocess.run(["scp", "/tmp/npubsub.tar", f"{vm.ssh_host}:/tmp/"], check=True)
        _ssh(vm.ssh_host, "docker load -i /tmp/npubsub.tar", dry_run=dry_run)


def capacity(vm: VMConfig) -> dict:
    """The bench's capacity file for *vm*: P*, N_w, the cpuset and the curves."""
    import json
    path = CAPACITY_DIR / f"{vm.name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path}: no capacity file for {vm.name}. Run "
            f"scripts/calibrate_inference.py on the VM (S-2 bench) and commit "
            f"its output; N_w, P* and the cpuset are read from it.")
    doc = json.loads(path.read_text())
    n_w = doc.get("n_w")
    if not isinstance(n_w, int) or not 1 <= n_w <= N_W_MAX:
        raise ValueError(f"{path}: n_w must be in [1, {N_W_MAX}], got {n_w!r}")
    return doc


def worker_services(vm: VMConfig) -> list[str]:
    """Compose service names of *vm*'s N_w workers (ports 8081..8080 + N_w)."""
    return [f"worker-{i}" for i in range(capacity(vm)["n_w"])]


def worker_containers(vm: VMConfig) -> list[str]:
    """Container names of *vm*'s workers ("{project}-{service}-{replica}")."""
    return [f"deploy-{s}-1" for s in worker_services(vm)]


def _broker_vm_names() -> dict[str, str]:
    """VM name -> the VM whose broker its workers register with (topology.yaml)."""
    from src.market.routes import load_topology
    topo = load_topology(TOPOLOGY_FILE)
    owner = {e.vm: e.vm for e in topo.edges.values()}
    for c in topo.clouds.values():
        owner.update({v: c.broker_vm for v in c.vms})
    return owner


#: The v2 DomainBroker's container (not compose-managed: started by ``v2_broker_cmd``).
V2_BROKER_CONTAINER = "nps-v2-broker"
GEN_CONTAINERS = ("npubsub-gen-E1", "npubsub-gen-E2")   # one per-edge generator per edge VM


def v2_broker_cmd(vm: str, run_id: str, results_subdir: str) -> str:
    """The v2 broker's command line on *vm* (stream A's CLI): peers from deploy/topology.yaml at the env file's
    VMn_IP and BROKER_PORT; capacity files and models.yaml from deploy/; epoch logs into the run directory."""
    return f"python -m src.broker.domain_broker --vm {vm} --run-dir /results/{results_subdir}/{run_id} --run-id {run_id}"


def _v2_broker_launch(vm: VMConfig, env_parts: list[str], run_id: str, results_subdir: str) -> str:
    """docker run of ``v2_broker_cmd`` with the VM's env file, the run's env and the deploy files."""
    env = "".join(f"-e {p} " for p in env_parts)
    return (f"cd {REMOTE_PROJECT_DIR} && (docker rm -f {V2_BROKER_CONTAINER} 2>/dev/null || true) && "
            f"mkdir -p results && docker run -d --name {V2_BROKER_CONTAINER} --network=host --cpuset-cpus {CONTROL_CPUSET} "
            f"--user $(id -u):$(id -g) --env-file deploy/{vm.env_file} {env}"
            f"-v $PWD/deploy:/app/deploy:ro -v $PWD/results:/results --entrypoint '' "
            f"neural-pubsub:latest {v2_broker_cmd(vm.name, run_id, results_subdir)}")


def start_cluster(
    placement_mode: str = "market",
    governance_config: str = "all",
    broker_module: str | None = None,
    placement: str | None = None,
    extra_env: dict[str, str] | None = None,
    per_vm_env: dict[str, dict[str, str]] | None = None,
    compose_file: str = "deploy/docker-compose.vm.yaml",
    oracle_mode: bool = False,
    oracle_sharded_mode: bool = False,
    v2: bool = False,
    run_id: str | None = None,
    results_subdir: str = "market",
    dry_run: bool = False,
) -> None:
    """Start compose stacks on all VMs.

    ``v2`` (the DomainBroker arms): each broker VM of deploy/topology.yaml
    (vm1, vm2, vm3; none on vm4) runs ``v2_broker_cmd`` in its own container
    instead of the compose ``broker`` service, logging to ``results/<results_subdir>/<run_id>``; workers still
    come from compose.

    When ``oracle_mode`` is True, only VM1 runs a broker. VM2-4 run
    workers only, all registering with VM1's broker. This implements
    the centralised oracle (upper-bound baseline) described in
    DistributionArch.tex Sec. 4.4.

    When ``oracle_sharded_mode`` is True, all 4 VMs run a broker (like
    the default 4-broker market deployment), but VM1's broker receives
    ``IS_COORDINATOR=true`` so it acts as the coordinator that pulls
    peer state and runs the global solver. VMs 2-4 run state-owners.
    The two modes are mutually exclusive.

    ``compose_file`` and ``per_vm_env`` allow ablation experiments to
    use alternative compose files (e.g., ``docker-compose.vm-ablation.yaml``)
    and per-VM env overrides (e.g., ``WORKER_PROCESSING_SPEED`` for
    heterogeneous capacity scenarios).
    """
    if oracle_mode and oracle_sharded_mode:
        raise ValueError(
            "oracle_mode and oracle_sharded_mode are mutually exclusive."
        )
    if v2 and not run_id:
        raise ValueError("v2 brokers need the run_id: they write the epoch logs into its run directory")

    owner = _broker_vm_names()
    domain_of = _vm_domains()
    from src.market.routes import load_topology
    clearers = {c.broker_vm for c in load_topology(TOPOLOGY_FILE).clouds.values()}
    by_name = {v.name: v for v in VMS}
    caps = {vm.name: capacity(vm) for vm in VMS}       # fail before any start
    env_all = {**(extra_env or {})}
    endpoint = env_all.get("WORKER_COMPUTE_BACKEND") == "endpoint"
    # One epoch origin for every broker, worker and server (15 section 1, F-1).
    epoch_t0 = env_all.get("EPOCH_T0") or str(int(time.time()))

    for vm in VMS:
        gov_enabled = _governance_for_vm(vm, governance_config)

        env_parts = [
            f"PLACEMENT_MODE={placement_mode}",
            f"GOVERNANCE_ENABLED={gov_enabled}",
            f"VM_IP={vm.ip}",
            # The broker's topology domain (E1, E2, C); worker labels d1-d4
            # and node ids stay per VM (V1p ruling 1). The cloud's broker clears.
            f"TOPOLOGY_DOMAIN={domain_of[vm.name]}",
            f"CLEARER={'true' if vm.name in clearers else 'false'}",
        ]

        # Oracle mode: VM2-4 workers register with VM1's broker. Otherwise a
        # VM without a broker of its own (the cloud's second VM) registers its
        # workers with its cloud's broker (deploy/topology.yaml).
        if oracle_mode:
            has_broker = vm == VMS[0]
            broker_vm = VMS[0]
        elif oracle_sharded_mode:
            has_broker, broker_vm = True, vm        # v1: a state-owner per VM
        else:
            broker_vm = by_name[owner[vm.name]]
            has_broker = broker_vm == vm
        if broker_vm == vm:
            env_parts.append("WORKER_BROKER_URL=http://localhost:8080")
        else:
            env_parts.append(f"WORKER_BROKER_URL=http://{broker_vm.ip}:8080")

        cap = caps[vm.name]
        env_parts += [
            f"EPOCH_T0={epoch_t0}",
            f"WORKER_INFERENCE_SERVICE_CURVE=deploy/capacity/{vm.name}.json",
            f"INFERENCE_P={cap['p_star']}",
            f"INFERENCE_CPUSET={cap['cpuset']}",
        ]
        if endpoint:
            env_parts.append("WORKER_INFERENCE_MODEL_MAP=deploy/models.yaml")

        # Sharded oracle: VM1 is the coordinator; VMs 2-4 are state-owners.
        # IS_COORDINATOR is consumed by NeuralBroker via
        # src.broker.sharded_oracle_broker.is_coordinator_role() (per L53).
        if oracle_sharded_mode:
            if vm == VMS[0]:
                env_parts.append("IS_COORDINATOR=true")
            else:
                env_parts.append("IS_COORDINATOR=false")

        if broker_module:
            env_parts.append(f"BROKER_MODULE={broker_module}")
        if placement:
            env_parts.append(f"PLACEMENT={placement}")
        if extra_env:
            env_parts.extend(f"{k}={v}" for k, v in extra_env.items()
                             if k != "EPOCH_T0")
        if per_vm_env and vm.name in per_vm_env:
            env_parts.extend(f"{k}={v}" for k, v in per_vm_env[vm.name].items())

        env_overrides = " ".join(env_parts)

        # Every service named, so a compose file that declares more workers
        # than N_w (it declares the band's 11) never starts them.
        if v2 and has_broker:
            _exec(vm, _v2_broker_launch(vm, env_parts, run_id, results_subdir), dry_run=dry_run)
        services = (["broker"] if has_broker and not v2 else []) \
            + (["inference"] if endpoint else []) + worker_services(vm)
        cmd = (
            f"cd {REMOTE_PROJECT_DIR} && "
            f"{env_overrides} "
            f"docker compose --env-file deploy/{vm.env_file} "
            f"-f {compose_file} up -d {' '.join(services)}"
        )
        _exec(vm, cmd, dry_run=dry_run)


def stop_cluster(
    compose_file: str = "deploy/docker-compose.vm.yaml",
    dry_run: bool = False,
) -> None:
    """Stop and remove compose stacks and workload container on all VMs."""
    # Kill the workload container (started by docker run, not compose-managed).
    # Must happen first — it may be writing results that compose down would interrupt.
    _exec(VMS[0], "docker kill npubsub-workload 2>/dev/null || true", dry_run=dry_run)

    for vm in VMS:
        cmd = (
            f"cd {REMOTE_PROJECT_DIR} && "
            f"(docker rm -f {V2_BROKER_CONTAINER} {' '.join(GEN_CONTAINERS)} 2>/dev/null || true) && "
            f"docker compose --env-file deploy/{vm.env_file} "
            f"-f {compose_file} down --remove-orphans"
        )
        _exec(vm, cmd, dry_run=dry_run)


def _governance_for_vm(vm: VMConfig, governance_config: str) -> str:
    """Determine whether governance is enabled for this VM."""
    if governance_config == "none":
        return "false"
    elif governance_config == "all":
        return "true"
    elif governance_config == "edge-only":
        return "true" if vm.site == "edge" else "false"
    elif governance_config == "cloud-only":
        return "true" if vm.site == "cloud" else "false"
    else:
        raise ValueError(f"Unknown governance config: {governance_config}")

# ---------------------------------------------------------------------------
# Experiment execution
# ---------------------------------------------------------------------------

def wait_for_federation(
    timeout_s: int = 120,
    oracle_mode: bool = False,
    dry_run: bool = False,
    v2: bool = False,
) -> bool:
    """Wait until brokers respond to health checks.

    In normal mode, checks all 4 VMs' brokers.
    In oracle mode, checks only VM1's broker (the sole broker).
    ``v2``: the brokers of deploy/topology.yaml (none on the cloud's second VM).
    """
    if dry_run:
        logger.info("[DRY RUN] Would wait for %s...",
                     "oracle broker" if oracle_mode else "federation")
        return True
    owner = _broker_vm_names()
    vms_to_check = [VMS[0]] if oracle_mode else [v for v in VMS if owner.get(v.name) == v.name] if v2 else VMS
    label = "Oracle broker" if oracle_mode else "All 4 brokers"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        all_ok = True
        for vm in vms_to_check:
            try:
                result = _exec(vm, "curl -sf http://localhost:8080/health")
                if '"status"' not in result:
                    all_ok = False
                    break
                logger.debug("Health OK on %s: %s", vm.name, result.strip())
            except Exception:
                all_ok = False
                break
        if all_ok:
            logger.info("%s healthy.", label)
            return True
        time.sleep(5)
    logger.error("Health-check timeout after %ds", timeout_s)
    return False


def fetch_inference_metrics(run_dir: Path, dry_run: bool = False) -> None:
    """Every VM's inference-server ``/metrics`` (per-epoch busy and idle-while-queued thread-seconds, the
    concurrency counter) into ``<run_dir>/inference-metrics.json``, keyed by VM; a VM that answers nothing is
    omitted (stream A, planning/16 section 2 item 5: gates G-a and G-d)."""
    import json
    out = {}
    for vm in VMS:
        raw = _exec(vm, "curl -sf --max-time 10 http://127.0.0.1:18080/metrics", dry_run=dry_run, timeout=30)
        try:
            out[vm.name] = json.loads(raw)
        except (TypeError, ValueError):
            logger.warning("no inference metrics from %s", vm.name)
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / "inference-metrics.json").write_text(json.dumps(out, indent=1))


def collect_results(run_id: str, results_subdir: str = "market", dry_run: bool = False,
                    merge: bool = False) -> None:
    """Collect results from all VMs to the local results directory.

    For the local VM: copies results locally (no rsync needed).
    For remote VMs: rsyncs over SSH.
    ``merge`` (v2 and centralised arms): each remote VM's ``results/<subdir>/<run id>`` is unpacked into the local
    run directory, where the replay reads every domain's files (their names are unique per domain or origin).
    """
    results_dir = RESULTS_BASE / results_subdir
    results_dir.mkdir(parents=True, exist_ok=True)
    if merge:
        local = results_dir / run_id
        local.mkdir(parents=True, exist_ok=True)
        for vm in VMS:
            if is_local_vm(vm):
                continue
            cmd = (f"ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 {vm.ssh_host} "
                   f"'cd {REMOTE_PROJECT_DIR}/results/{results_subdir}/{run_id} 2>/dev/null && tar -cf - . "
                   f"|| tar -cf - -T /dev/null' | tar -C {local} -xf -")  # a VM that wrote nothing sends an empty tar
            if dry_run:
                logger.info("[DRY RUN] %s", cmd)
                continue
            subprocess.run(cmd, shell=True, check=True, timeout=300)
        return
    for vm in VMS:
        dst = str(results_dir / run_id / vm.name) + "/"
        if is_local_vm(vm):
            # Local VM: the result CSV is already on disk at
            # results/{results_subdir}/{run_id}.csv. No copy needed
            # since collect_results destination is under the same tree.
            if dry_run:
                logger.info("[DRY RUN] local results already on disk for %s", vm.name)
            else:
                logger.info("Local results for %s already at results/%s/", vm.name, results_subdir)
        else:
            _rsync(
                vm.ssh_host,
                f"{REMOTE_PROJECT_DIR}/results/",
                dst,
                dry_run=dry_run,
            )


def _build_workload_cmd(
    *,
    run_id: str,
    results_subdir: str,
    seed: int,
    warmup_s: int,
    measurement_s: int,
    workload_env: dict[str, str] | None,
    broker_url: str = "http://localhost:8080",
    origin_domain: str | None = None,
) -> str:
    """Build the docker-run command for the workload generator.

    ``broker_url`` and ``origin_domain`` come from ``ingress_plan``: a
    centralised arm's edge generators post to vm1's broker with their origin.

    ARRIVAL_RATE MUST be present in ``workload_env``; it is extracted and
    passed as ``--arrival-rate`` on the generator CLI. The workload generator
    (``src/workload/generator.py``) does NOT read ``ARRIVAL_RATE`` from env,
    so leaving it as an env var silently defaults arrival rate to 1.0 pps
    A campaign was once invalidated exactly this way, so the value is
    asserted rather than defaulted.

    Other entries in ``workload_env`` (``PIPELINE_TYPE``, ``FUNNEL_MODE``,
    ``PIPELINE_MIX_*``) ARE consumed by the generator through ``os.environ``
    and are passed through as ``-e`` Docker flags.
    """
    env = dict(workload_env or {})
    if "ARRIVAL_RATE" not in env:
        raise ValueError(
            "workload_env must contain ARRIVAL_RATE; "
            "silent defaulting to 1.0 pps was the 2026-04-18 bug (L53)."
        )
    arrival_rate = env.pop("ARRIVAL_RATE")
    env_flags = "".join(f"-e {k}={v} " for k, v in env.items())
    return (
        f"cd {REMOTE_PROJECT_DIR} && "
        f"mkdir -p results/{results_subdir} && "
        f"docker run --rm --name npubsub-workload --network=host --cpuset-cpus {CONTROL_CPUSET} --user $(id -u):$(id -g) "
        f"--entrypoint python3 "
        f"{env_flags}"
        f"-v $PWD/results:/results "
        f"neural-pubsub:latest "
        f"-m src.workload.generator "
        f"--broker-url {broker_url} "
        + (f"--origin-domain {origin_domain} " if origin_domain else "") +
        f"--seed {seed} "
        f"--warmup {warmup_s} "
        f"--duration {warmup_s + measurement_s} "
        f"--arrival-rate {arrival_rate} "
        f"--result-file /results/{results_subdir}/{run_id}.csv"
    )


def _build_edge_generator_cmd(
    *, run_id: str, results_subdir: str, seed: int, warmup_s: int, measurement_s: int, origin: str,
    t0: float, epoch_t0: float, epoch_s: float, workload_env: dict[str, str] | None,
    broker_url: str = "http://localhost:8080", tokens_per_demand: float | None = None,
) -> str:
    """docker run of the per-edge v2 generator (src.workload.edge_generator) on *origin*'s VM.

    ``workload_env``: LAM_STAR and KAPPA are required (asserted, never
    defaulted); WORKLOAD (W0), RHO (1), DYNAMIC_F (0) and DEADLINE (tight) are optional.
    """
    env = dict(workload_env or {})
    for k in ("LAM_STAR", "KAPPA"):
        if k not in env:
            raise ValueError(f"workload_env must contain {k} for a v2 generator")
    return (
        f"cd {REMOTE_PROJECT_DIR} && mkdir -p results/{results_subdir}/{run_id} && "
        f"docker run --rm --name npubsub-gen-{origin} --network=host --cpuset-cpus {CONTROL_CPUSET} --user $(id -u):$(id -g) "
        f"-v $PWD/deploy:/app/deploy:ro -v $PWD/results:/results --entrypoint python3 "
        f"neural-pubsub:latest -m src.workload.edge_generator "
        f"--origin {origin} --broker-url {broker_url} --seed {seed} "
        f"--workload {env.get('WORKLOAD', 'W0')} --lam-star {env['LAM_STAR']} --rho {env.get('RHO', '1.0')} "
        f"--dynamic-f {env.get('DYNAMIC_F', '0.0')} --kappa {env['KAPPA']} --deadline {env.get('DEADLINE', 'tight')} "
        + (f"--template {env['TEMPLATE']} " if env.get("TEMPLATE") else "")
        + (f"--wan-rtt-ms {env['WAN_RTT_MS']} " if env.get("WAN_RTT_MS") else "") +
        f"--misreport {env.get('MISREPORT', 'none')} --misreport-fraction {env.get('MISREPORT_FRACTION', '0.2')} "
        f"--warmup {warmup_s} --duration {measurement_s} --t0 {t0} --epoch-t0 {epoch_t0} --epoch-s {epoch_s} "
        f"--tokens-per-demand {tokens_per_demand or TOKENS_PER_DEMAND} "
        f"--deploy-dir /app/deploy --out-dir /results/{results_subdir}/{run_id}"
    )


#: The workers' default service-time knob (the composes'
#: WORKER_INFERENCE_TOKENS_PER_DEMAND default); the manifest records the value
#: the run used, the replay reads it there.
TOKENS_PER_DEMAND = 256.0
EPOCH_S = 2.0    # Delta (F-11); a run overrides it through extra_env["EPOCH_S"]

#: The arms of 15 section 3.3 as the env switches of src.market.ablation.Flags
#: (V10); the runner sets them on every VM and records all six in flags.json.
ARMS: dict[str, dict[str, str]] = {
    "DEP": {},
    "EXA": {"ALLOCATOR": "exact"},
    "CBBA": {"ALLOCATOR": "cbba"},
    "HBA": {"ALLOCATOR": "hormone"},
    "MKT0": {"ALLOCATOR": "capacity_first_fit"},
    "DEPF": {"ALLOCATOR": "posted_first_fit"},  # MKT0's route choice, DEP's value test (development seeds)
    "DEPR": {"ALLOCATOR": "posted_random_fit"},  # DEPF, overflow to a random edge with room (E-S screen)
    "FED0": {"FEDERATION": "off"},
    "LED0": {"RESERVATION_LEDGER": "off"},
    "GOV0": {"GOVERNANCE": "off"},
    "PX0": {"PRICES": "fixed"},
    "SL2": {"ARM": "SL2"},  # the v2 stage-level arm on the DomainBroker
    "SL": {},               # the v1-path SL, development only: a v1 placement ("sl"), no v2 switch
    "SPLIT0": {"SPLIT": "equal"},  # an edge's F2 counts split equally (the split rule's share of L_exp)
    "DEPR-SL": {"ALLOCATOR": "posted_random_fit", "ARM": "SL2"},  # DEPR with stage items: only the item varies
}
#: The E-B ablations on DEPF and on DEPR (the reported posted rule): the base allocator plus one switch.
ABLATED = tuple(f"{b}-{a}" for b in ("DEPF", "DEPR") for a in ("GOV0", "PX0", "LED0", "FED0")) + ("DEPR-SPLIT0",)
ARMS.update({x: {**ARMS[x.split("-")[0]], **ARMS[x.split("-")[1]]} for x in ABLATED})


BROKER_CONTAINER = "deploy-broker-1"   # compose project "deploy", service "broker"


def verify_host_flags(expected: dict[str, str], oracle_mode: bool = False,
                      oracle_sharded_mode: bool = False, dry_run: bool = False,
                      container: str = BROKER_CONTAINER) -> None:
    """Refuse the run unless every broker's six switches, read back from its
    running container's env, equal the run's flags.json record (V14). One
    broker per topology domain (none on the cloud's second VM); VM1's only
    in oracle mode."""
    if dry_run:
        return
    from src.market.ablation import Flags
    owner = _broker_vm_names()
    hosts = [VMS[0]] if oracle_mode else list(VMS) if oracle_sharded_mode \
        else [v for v in VMS if owner.get(v.name) == v.name]
    bad = []
    for vm in hosts:
        out = _exec(vm, "docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "
                        + container)
        env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        if "PATH" not in env:
            raise RuntimeError(f"cannot read {container}'s env on {vm.name}; "
                               f"refusing the run (its switches are unverified)")
        got = Flags.from_env(env).record()
        diff = {k: (got[k], expected[k]) for k in expected if got.get(k) != expected[k]}
        if diff:
            bad.append(f"{vm.name}: " + ", ".join(f"{k}={g!r} (run: {w!r})"
                                                  for k, (g, w) in diff.items()))
    if bad:
        raise RuntimeError("host switches disagree with flags.json: " + "; ".join(bad))


def ingress_plan(oracle_mode: bool = False) -> list[tuple[VMConfig, str, str]]:
    """(generator VM, broker URL, origin edge) per edge site of deploy/topology.yaml.

    Market arms: each edge's generator posts to its own broker. Centralised
    arms (oracle mode, one broker on vm1): every edge's generator posts to
    vm1's broker and names its origin (11 G-5).
    """
    from src.market.routes import load_topology
    by_name = {v.name: v for v in VMS}
    plan = []
    for edge, site in load_topology(TOPOLOGY_FILE).edges.items():
        vm = by_name[site.vm]
        url = ("http://localhost:8080" if not oracle_mode or vm == VMS[0]
               else f"http://{VMS[0].ip}:8080")
        plan.append((vm, url, edge))
    return plan


def _git_commit() -> str:
    """HEAD of the checkout, or on a VM (code delivered by git archive, no .git) the delivery's .deployed-commit."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=DEPLOY_DIR.parent,
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        sha = ""
    if sha:
        return sha
    try:
        return (DEPLOY_DIR.parent / ".deployed-commit").read_text().strip()
    except OSError:
        return ""


def _tree_dirty() -> bool:
    """Tracked files differ from HEAD. A delivered tree (no .git) is not checked here: its .deployed-commit names it."""
    try:
        r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=DEPLOY_DIR.parent,
                           capture_output=True, text=True)
    except OSError:
        return False
    return r.returncode == 0 and isinstance(r.stdout, str) and bool(r.stdout.strip())


def run_commit() -> str:
    """The source commit a run records; a run with no commit, or from a tree with uncommitted changes, is refused."""
    sha = _git_commit()
    if not sha:
        raise RuntimeError("no source commit (no git checkout and no .deployed-commit): run refused")
    if _tree_dirty():
        raise RuntimeError(f"tracked files differ from commit {sha[:12]}: commit them first, run refused")
    return sha


def image_digests(vms, dry_run: bool = False) -> dict[str, dict[str, str]]:
    """Each VM's image id per tag in IMAGES ({vm: {tag: sha256:...}}), as docker reports it there."""
    cmd = "; ".join(f"echo {t} $(docker image inspect --format '{{{{.Id}}}}' {t} 2>/dev/null)" for t, _ in IMAGES)
    out = {}
    for vm in vms:
        lines = str(_exec(vm, cmd, dry_run=dry_run) or "").splitlines()
        out[vm.name] = {t: d for t, _, d in (x.strip().partition(" ") for x in lines) if d}
    return out


def record_clocks(manifest: dict, phase: str, vms, dry_run: bool = False) -> None:
    """Each VM's clock offset (chronyc there, else timedatectl) at run ``phase``, into ``clock_offsets[vm]``."""
    import shlex
    from types import SimpleNamespace
    from src.measurement.epoch_clock import EpochClock, read_clock_offset, record_run_clock
    clock = EpochClock(manifest["epoch_t0"], manifest["epoch_s"])
    for vm in vms:
        def run(argv, timeout=60, **_kw):
            return SimpleNamespace(stdout=str(_exec(vm, shlex.join(argv), dry_run=dry_run, timeout=timeout,
                                                    check=True) or ""))
        record_run_clock(manifest, phase, clock, reader=lambda: read_clock_offset(run=run), host=vm.name)


GEN_LEAD_S = 15.0   # the offered clock starts this long after launch, on an epoch boundary


def _run_edge_generators(run_id, results_subdir, seed, warmup_s, measurement_s, workload_env,
                         extra_env, manifest, dry_run, oracle_mode: bool = False) -> None:
    """One generator per edge on its own VM, in parallel; any failure fails the run. ``oracle_mode`` (the
    centralised arms): both post to vm1's broker (``ingress_plan``), the same offered sequence as the v2 arms (V-9)."""
    import math
    from concurrent.futures import ThreadPoolExecutor

    epoch_t0 = float(extra_env["EPOCH_T0"])
    epoch_s = float(extra_env.get("EPOCH_S", EPOCH_S))
    t0 = epoch_t0 + epoch_s * math.ceil((time.time() + GEN_LEAD_S - epoch_t0) / epoch_s)
    manifest["generator_t0"] = t0
    tpd = float(extra_env.get("WORKER_INFERENCE_TOKENS_PER_DEMAND", TOKENS_PER_DEMAND))
    jobs = [(vm, _build_edge_generator_cmd(
        run_id=run_id, results_subdir=results_subdir, seed=seed, warmup_s=warmup_s,
        measurement_s=measurement_s, origin=origin, t0=t0, epoch_t0=epoch_t0, epoch_s=epoch_s,
        workload_env=workload_env, broker_url=url, tokens_per_demand=tpd))
        for vm, url, origin in ingress_plan(oracle_mode)]
    timeout = int(t0 - time.time() + warmup_s + measurement_s + 120)
    with ThreadPoolExecutor(len(jobs)) as pool:
        for f in [pool.submit(_exec, vm, cmd, dry_run=dry_run, timeout=timeout) for vm, cmd in jobs]:
            f.result()


def core0_stat(dry_run: bool = False) -> dict:
    """Each VM's ``cpu0`` line of /proc/stat (the control core's jiffies)."""
    return {vm.name: "" if dry_run else _exec(vm, "grep '^cpu0 ' /proc/stat").strip() for vm in VMS}


def core0_busy(before: str, after: str) -> float | None:
    """Busy share of core 0 between two ``cpu0`` lines: 1 - (idle + iowait) / total jiffies."""
    try:
        a, b = ([int(x) for x in line.split()[1:]] for line in (before, after))
    except (ValueError, IndexError):
        return None
    d = [y - x for x, y in zip(a, b)]
    total = sum(d[:8])  # user nice system idle iowait irq softirq steal (guest is inside user)
    return 1 - (d[3] + d[4]) / total if total > 0 else None


def record_core0(run_dir: Path, before: dict, after: dict) -> None:
    """``<run_dir>/core0.json``: core-0 busy share per VM over the generators' run (ruling R5; gate warns > 80%)."""
    import json
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "core0.json").write_text(json.dumps({v: core0_busy(before.get(v, ""), after.get(v, "")) for v in after}))


def run_single(
    config: str,
    seed: int,
    placement_mode: str,
    governance_config: str,
    warmup_s: int = 240,
    measurement_s: int = 600,
    broker_module: str | None = None,
    placement: str | None = None,
    extra_env: dict[str, str] | None = None,
    per_vm_env: dict[str, dict[str, str]] | None = None,
    compose_file: str = "deploy/docker-compose.vm.yaml",
    workload_env: dict[str, str] | None = None,
    results_subdir: str = "market",
    failure_fn: object | None = None,
    fault_at_s: float | None = None,
    fault_s: float | None = None,
    wan_emulation: bool = True,
    oracle_mode: bool = False,
    oracle_sharded_mode: bool = False,
    run_id: str | None = None,
    session: str | None = None,
    arm: str | None = None,
    v2: bool = False,
    dry_run: bool = False,
    hold_lock: bool = False,
) -> None:
    """Execute a single experiment run on the 4-VM cluster.

    ``v2``: the DomainBroker arms. Brokers on vm1, vm2 and vm3 (``start_cluster``),
    and one generator per edge site on its own VM posting to its own ingress
    (``ingress_plan``), all on one offered clock ``t0`` recorded in the manifest.

    ``wan_emulation`` starts the per-VM tc agents, installs deploy/wan.yaml's
    delay table (recorded in ``<run dir>/wan.json``) and heartbeats the agents
    for the run; ``failure_fn`` may cut the network through them
    (``inject_partition``), fired ``fault_at_s`` into the measurement window (generator t0 plus the warm-up; None:
    at once), lasting ``fault_s`` (both recorded in faults.json). ``session`` names our ``~/5GTN-LOCK``.
    """
    run_id = run_id or f"{config}_seed-{seed}"
    logger.info(
        "=== Run: %s (placement=%s, governance=%s, broker=%s, "
        "oracle=%s, oracle_sharded=%s) ===",
        run_id, placement_mode, governance_config,
        broker_module or "neural_broker", oracle_mode, oracle_sharded_mode,
    )

    # Sharded-oracle uses the same 4-broker per-VM compose file as
    # market-quad (deploy/docker-compose.vm.yaml). The IS_COORDINATOR
    # env var is propagated through the shell into the compose
    # substitution and consumed by NeuralBroker via
    # is_coordinator_role() (per L53). No separate compose file needed
    # for the multi-VM path; docker-compose.oracle-sharded.yaml at the
    # repo root is the LOCAL-Docker smoke variant.

    session = session or os.environ.get("NPS_SESSION", LOCK_OWNER)

    # Arm switches (V10 Flags) on every VM; a conflicting explicit value is an error.
    from src.market.ablation import Flags
    from src.measurement.epoch_log import record_run_inference, write_flags, write_manifest
    extra_env = dict(extra_env or {})
    # An arm fixes all six switches (DEP = every default), so nothing leaks in. DATA_PLANE is a run switch, not an
    # arm's (12-PLAN section 13 package 1): any arm, centralised ones included, runs on either plane.
    for k, v in (Flags.from_env(ARMS[arm]).record() if arm else {}).items():
        if k == "DATA_PLANE":
            extra_env.setdefault(k, v)
            continue
        if extra_env.get(k, v) != v:
            raise ValueError(f"arm {arm} sets {k}={v}, extra_env has {extra_env[k]!r}")
        extra_env[k] = v
    extra_env.setdefault("DATA_PLANE", Flags().data_plane)
    flags = Flags.from_env(extra_env)
    # v2 knobs (V4c ruling 5): the HBA consensus seed defaults to the run's seed, CBBA's to the broker's defaults.
    knobs = {}
    centralised = placement_mode in ("b1_v2", "rr_global", "b1_continuous")
    if v2 or centralised:  # the stale-peer rule, the same for every arm
        from src.market.defaults import DEFAULT_STALE_PEER_EPOCHS
        knobs["STALE_PEER_EPOCHS"] = extra_env.setdefault("STALE_PEER_EPOCHS", str(DEFAULT_STALE_PEER_EPOCHS))
    if v2:
        from src.market.defaults import DEFAULT_MAX_FACTOR, DEFAULT_MAX_ROUNDS
        for k, v in (("HBA_SEED", str(seed)), ("CBBA_PARALLELISM", "1.0"), ("CBBA_MAX_ROUNDS", str(DEFAULT_MAX_ROUNDS)),
                     ("POSTED_CAP", str(DEFAULT_MAX_FACTOR)), ("POSTED_ONSET", "0.0")):
            knobs[k] = extra_env.setdefault(k, v)
    # Centralised arms (B1-v2, rr-global): the v2 edge generators post to vm1's broker, which writes its decisions
    # in the v2 epoch-log schema into the run directory (12-PLAN BINDING ruling 1, gate V-9).
    # SL is outside P1's proved region: labelled in the run id (hence the CSV name) and both records.
    outside = flags.sl or arm == "SL"
    if outside and "outside-region" not in run_id:
        run_id += "_outside-region"
    # The deadline level is a workload property shared by every arm (E-A factor, 12-PLAN ruling 2).
    deadline = (workload_env or {}).get("DEADLINE", "tight")
    # V-5 (12-PLAN V15 ruling 1): a single-template run's brokers pack only that template's recipes.
    if (workload_env or {}).get("TEMPLATE"):
        extra_env.setdefault("OFFERED_TEMPLATES", workload_env["TEMPLATE"])
    # One epoch origin for every broker and server (F-1), recorded in the manifest.
    extra_env.setdefault("EPOCH_T0", str(int(time.time())))
    if centralised:
        extra_env.update(EPOCH_LOG_DIR=f"/results/{results_subdir}/{run_id}", RUN_ID=run_id)
    commit = _git_commit() if dry_run else run_commit()  # refused before anything moves
    if not dry_run:
        set_aside_stale_run_dirs(results_subdir, run_id)
    run_dir = RESULTS_BASE / results_subdir / run_id
    wan_rtt = float(extra_env["WAN_RTT_MS"]) if extra_env.get("WAN_RTT_MS") else None  # E-R: every pair's RTT
    manifest = {"run_id": run_id, "config": config, "seed": seed, "arm": arm,
                "placement_mode": placement_mode, "governance_config": governance_config,
                "compose_file": compose_file, "warmup_s": warmup_s,
                "measurement_s": measurement_s, "commit": commit,
                "epoch_t0": float(extra_env["EPOCH_T0"]),
                "epoch_s": float(extra_env.get("EPOCH_S", EPOCH_S)),
                "outside_proved_region": outside, "deadline": deadline, "wan_rtt_ms": wan_rtt, "status": "started",
                "t_start": time.time(), "image_digest": image_digests(VMS, dry_run=dry_run)}
    record_clocks(manifest, "start", VMS, dry_run=dry_run)
    record_run_inference(
        manifest, tokens_per_demand=float(extra_env.get(
            "WORKER_INFERENCE_TOKENS_PER_DEMAND", TOKENS_PER_DEMAND)),
        service_curves={vm.name: CAPACITY_DIR / f"{vm.name}.json" for vm in VMS
                        if (CAPACITY_DIR / f"{vm.name}.json").exists()})
    write_manifest(run_dir, manifest)
    write_flags(run_dir, {**flags.record(), "arm": arm, "config": config, "seed": seed,
                          "wan_emulation": wan_emulation, "outside_proved_region": outside,
                          "failure_injection": failure_fn is not None, "deadline": deadline, **knobs,
                          "OFFERED_TEMPLATES": extra_env.get("OFFERED_TEMPLATES", "all"),
                          # the centralised arms' capacity semantics: F-1 epochs, or B1-continuous's reuse
                          **({"placement_mode": placement_mode, "capacity_semantics":
                              "continuous" if placement_mode == "b1_continuous" else "epoch"} if centralised else {})})

    def _finish(status: str) -> None:
        manifest.update(status=status, t_end=time.time())
        record_clocks(manifest, "end", VMS, dry_run=dry_run)
        write_manifest(run_dir, manifest)

    for vm in VMS:
        assert_cluster_idle(vm, session, dry_run=dry_run)
    if not hold_lock:  # a stage driver that holds the lock for its whole stage keeps it between runs
        for vm in VMS:
            write_lock(vm, session, time.time() + warmup_s + measurement_s + 900,
                       dry_run=dry_run)
    failure_errors: list[BaseException] = []
    try:
        # 1. tc agents and the WAN delay table (deploy/wan.yaml), recorded per run
        if wan_emulation:
            start_tc_agents(dry_run=dry_run)
        with _Heartbeat(dry_run=dry_run or not wan_emulation):
            if wan_emulation:
                wan_record = shape_wan(dry_run=dry_run, rtt_ms=wan_rtt)
                if not dry_run:
                    import json
                    run_dir = RESULTS_BASE / results_subdir / run_id
                    run_dir.mkdir(parents=True, exist_ok=True)
                    (run_dir / "wan.json").write_text(json.dumps(wan_record, indent=1))

            # 2. Start cluster
            start_cluster(
                placement_mode, governance_config,
                broker_module=broker_module,
                placement=placement,
                extra_env=extra_env,
                per_vm_env=per_vm_env,
                compose_file=compose_file,
                oracle_mode=oracle_mode,
                oracle_sharded_mode=oracle_sharded_mode,
                v2=v2,
                run_id=run_id,
                results_subdir=results_subdir,
                dry_run=dry_run,
            )

            # 3. Wait for federation (oracle: only VM1 broker)
            if not wait_for_federation(oracle_mode=oracle_mode, dry_run=dry_run, v2=v2):
                logger.error("Federation failed, skipping run %s", run_id)
                stop_cluster(compose_file=compose_file, dry_run=dry_run)
                _finish("failed")
                return {"run_id": run_id, "status": "failed", "error": "federation_timeout"}

            # 3b. Every broker runs the switches flags.json records, or no run.
            try:
                verify_host_flags(flags.record(), oracle_mode=oracle_mode,
                                  oracle_sharded_mode=oracle_sharded_mode, dry_run=dry_run,
                                  **({"container": V2_BROKER_CONTAINER} if v2 else {}))
            except RuntimeError:
                stop_cluster(compose_file=compose_file, dry_run=dry_run)
                _finish("refused")
                raise

            # 4. Failure injection in a background thread; its error fails the run
            injector = None
            if failure_fn and not dry_run:
                import threading

                def _inject():
                    import json
                    rec = {"fault_at_s": fault_at_s, "fault_s": fault_s}
                    try:
                        if fault_at_s is not None:  # anchored to the measurement window, not to this thread's start
                            end = time.time() + warmup_s + measurement_s + 600
                            while "generator_t0" not in manifest:
                                if time.time() > end:
                                    raise RuntimeError("no generator t0: the fault has no window to anchor to")
                                time.sleep(0.05)
                            rec["t_window"] = manifest["generator_t0"] + warmup_s
                            time.sleep(max(0.0, rec["t_window"] + fault_at_s - time.time()))
                        rec["t_start"] = time.time()
                        out = failure_fn()
                        rec["events"] = out if isinstance(out, list) else []
                    except BaseException as e:          # noqa: BLE001
                        failure_errors.append(e)
                    finally:  # the gates' fault window (cut and heal times), whatever the injector did
                        rec["t_end"] = time.time()
                        run_dir.mkdir(parents=True, exist_ok=True)
                        (run_dir / "faults.json").write_text(json.dumps(rec, indent=1, default=str))
                injector = threading.Thread(target=_inject, daemon=True)
                injector.start()

            # 5. Start the workload via Docker (blocks until done): v2, one
            #    generator per edge on its VM; v1, one generator on VM1.
            if v2 or centralised:
                stat0 = core0_stat(dry_run=dry_run)
                _run_edge_generators(run_id, results_subdir, seed, warmup_s, measurement_s,
                                     workload_env, extra_env, manifest, dry_run, oracle_mode=centralised)
                record_core0(run_dir, stat0, core0_stat(dry_run=dry_run))
            else:
                workload_cmd = _build_workload_cmd(
                    run_id=run_id,
                    results_subdir=results_subdir,
                    seed=seed,
                    warmup_s=warmup_s,
                    measurement_s=measurement_s,
                    workload_env=workload_env,
                )
                _exec(VMS[0], workload_cmd, dry_run=dry_run,
                      timeout=warmup_s + measurement_s + 120)
            if injector is not None:
                injector.join(timeout=300 + (fault_s or 0))   # a partition heals before it returns

            # 6. Fix result file ownership (Docker writes as root)
            if not dry_run:
                _exec(VMS[0], f"docker run --rm --cpuset-cpus {CONTROL_CPUSET} -v $PWD/results:/results alpine "
                      f"chown -R $(id -u):$(id -g) /results/{results_subdir}/ 2>/dev/null || true")

            # 6b. Each VM's inference-server accounts (gates G-a and G-d), before the teardown resets them
            if v2 or centralised:
                fetch_inference_metrics(run_dir, dry_run=dry_run)

            # 7. Teardown, then collect: a broker still ticking while its directory is archived can cut its last line
            stop_cluster(compose_file=compose_file, dry_run=dry_run)
            collect_results(run_id, results_subdir=results_subdir, dry_run=dry_run, merge=v2 or centralised)
    finally:
        try:
            if wan_emulation:
                stop_tc_agents(dry_run=dry_run)
        finally:
            for vm in VMS:
                if not hold_lock:
                    remove_lock(vm, session, dry_run=dry_run)
            if manifest["status"] == "started":     # an exception left the run
                _finish("aborted")
    if failure_errors:
        _finish("failed")
        raise RuntimeError(f"run {run_id}: failure injection failed: "
                           f"{failure_errors[0]!r}") from failure_errors[0]

    _finish("completed")
    logger.info("=== Completed: %s ===", run_id)
    return {"run_id": run_id, "status": "completed"}

# ---------------------------------------------------------------------------
# Config → placement/governance mapping
# ---------------------------------------------------------------------------

CONFIG_MAP = {
    # --- Baseline strategies (S1/S2/S3) ---
    "round-robin":     {"placement": "neural", "governance": "none",
                        "broker_module": "src.broker.static_broker",
                        "static_placement": "round_robin"},
    "random":          {"placement": "neural", "governance": "none",
                        "broker_module": "src.broker.static_broker",
                        "static_placement": "random"},
    "neural":          {"placement": "neural", "governance": "none"},
    # --- Centralised arms on the v2 layout (V11): one broker on vm1, every worker ---
    "B1-v2":           {"placement": "b1_v2", "governance": "all", "oracle_mode": True},
    "rr-global":       {"placement": "rr_global", "governance": "all", "oracle_mode": True},
    # B1-v2 with within-epoch reuse of freed capacity (E-C only, 12-PLAN BINDING ruling 2)
    "B1-continuous":   {"placement": "b1_continuous", "governance": "all", "oracle_mode": True},
    # --- SL (V10s): stage-level ablation on the same broker, outside P1's proved region ---
    "SL":              {"placement": "sl", "governance": "all", "oracle_mode": True, "arm": "SL"},
    # --- v2 arms on the DomainBroker (V4c): brokers E1, E2, C; one generator per edge ---
    **{name: {"placement": "v2", "governance": "all", "v2": True, "arm": arm}
       for name, arm in (("DEP", "DEP"), ("EXA", "EXA"), ("CBBA", "CBBA"), ("HBA", "HBA"),
                         ("SL2", "SL2"), ("MKT0", "MKT0"), ("DEPF", "DEPF"), ("FED0", "FED0"), ("LED0", "LED0"),
                         ("GOV0", "GOV0"), ("PX0", "PX0"), ("DEPR", "DEPR"), ("SPLIT0", "SPLIT0"),
                         ("DEPR-SL", "DEPR-SL"), *((a, a) for a in ABLATED))},
    # --- Market/allocation strategies ---
    "oracle-global":   {"placement": "oracle",        "governance": "all"},
    "oracle-sharded":  {"placement": "sharded_oracle", "governance": "all",
                        "oracle_sharded_mode": True},
    "market-quad":     {"placement": "market",        "governance": "all"},
    "locality-only":   {"placement": "locality",      "governance": "all"},
    "latency-greedy":  {"placement": "latency_greedy", "governance": "all"},
    "spillover":       {"placement": "spillover",     "governance": "all"},
    # --- Governance composition ---
    "gov-none":        {"placement": "market", "governance": "none"},
    "gov-edge-only":   {"placement": "market", "governance": "edge-only"},
    "gov-cloud-only":  {"placement": "market", "governance": "cloud-only"},
    "gov-both":        {"placement": "market", "governance": "all"},
}

# ---------------------------------------------------------------------------
# Campaign rows (scripts.experiment_matrix_v2, V15)
# ---------------------------------------------------------------------------

MATRIX_SUBDIR = "v2"
#: Matrix arm -> CONFIG_MAP name.
MATRIX_CONFIG = {**{a: a for a in ("DEP", "EXA", "CBBA", "HBA", "SL2", "MKT0", "DEPF", "DEPR", "FED0", "LED0", "GOV0",
                                         "PX0", "SPLIT0", "DEPR-SL", *ABLATED)},
                 "B1": "B1-v2", "RR": "rr-global", "B1C": "B1-continuous"}
#: Matrix arms on vm1's v1 broker (oracle mode), fed by the v2 edge generators (gate V-9).
CENTRALISED = ("B1", "RR", "B1C")
MATRIX_FAULTS = ("none", "broker_kill", "partition_e1_c", "kill_quarter", "kill_half")
#: Measurement second at which E-E's broker kill and E1-C cut start (08b E-E: the cut at second 240, 120 s long).


def matrix_refusal(row: dict, wan: bool = True) -> str | None:
    """Why the runner cannot apply *row*'s treatment as specified (None: it can). Never run a row approximately."""
    if row["fault"].startswith("partition") and not wan:
        return "a real partition needs the tc agents (no --no-wan)"
    if row["venue"] != "testbed":
        return "off-testbed row (E-S scale-out, local smoke): not a 4-VM run"
    if row["arm"] not in MATRIX_CONFIG:
        return f"arm {row['arm']} is not built on the v2 layout"
    if row["refresh"] != "default":
        return "no peer-price refresh-interval knob on the DomainBroker"
    if row["fault"] not in MATRIX_FAULTS:
        return f"fault {row['fault']} is not wired"
    if row["fault"] != "none":
        if row.get("fault_at_s") is None or row.get("fault_s") is None:
            return "fault row without fault_at_s / fault_s: rebuild the matrix (scripts.experiment_matrix_v2)"
        from scripts.experiment_matrix_v2 import FAULT_TAIL_S
        if row["fault_at_s"] + row["fault_s"] > row["measurement_s"] - FAULT_TAIL_S + 1e-9:
            return f"fault at {row['fault_at_s']:g} s for {row['fault_s']:g} s exceeds measurement_s - {FAULT_TAIL_S}"
    return None


def completed_run_ids(results: Path) -> set[str]:
    import json
    from src.measurement.epoch_log import MANIFEST
    done = set()
    for p in results.glob(f"*/{MANIFEST}"):
        try:
            if json.loads(p.read_text()).get("status") == "completed":
                done.add(p.parent.name)
        except (OSError, ValueError):
            pass
    return done


def _matrix_failure_fn(row: dict, run_id: str):
    from functools import partial
    delay = 0  # run_single anchors the fault: the row's fault_at_s into the measurement window
    if row["fault"] == "broker_kill":
        # vm1's central broker takes both origins (BINDING ruling 4); a market arm loses E2's broker (vm2), restart
        # policy "no" (docker run without --restart). The record names the origins the gates exempt after the kill.
        vm, name, origins = ((VMS[0], BROKER_CONTAINER, ["E1", "E2"]) if row["arm"] in CENTRALISED
                             else (VMS[1], V2_BROKER_CONTAINER, ["E2"]))

        def kill():  # the kill lies in [t_sent, t]: t once docker kill and the no-restart check have returned
            t_sent = time.time()
            inject_remote_kill(vm, name, delay_s=delay)
            return [{"broker_kill": name, "origins": origins, "t_sent": t_sent, "t": time.time()}]
        return kill
    if row["fault"] == "partition_e1_c":
        return partial(inject_partition, side_a=[VMS[0]], side_b=[VMS[2], VMS[3]], delay_s=delay,
                       duration_s=row["fault_s"])
    if row["fault"] in ("kill_quarter", "kill_half"):
        from scripts import run_ablation as ra
        scen = {**ra.SCENARIOS[row["fault"].replace("_", "-")], "failure_delay_s": 0}
        def fire():  # compose creates the run's workers, so the targets exist only once the cluster is up
            for i, names in ra.kill_targets(scen):
                assert_containers_exist(VMS[i], names)
            return ra.kill_and_verify(scen, run_dir=RESULTS_BASE / MATRIX_SUBDIR / run_id)
        return fire
    return None


def run_matrix(args) -> None:
    """Run the selected rows of an experiment_matrix_v2 CSV in order; refuse the whole selection up front if
    any row cannot be run as specified; with --resume skip run ids already completed."""
    from scripts.experiment_matrix_v2 import apply_tuned, load_tuned, read_matrix
    rows = read_matrix(args.matrix)
    if args.tuned:
        rows = apply_tuned(rows, load_tuned(args.tuned))
    if args.select:
        code = compile(args.select, "--select", "eval")
        rows = [r for r in rows if eval(code, {"__builtins__": {}}, dict(r))]  # noqa: S307 (the PI's own CLI)
    bad = {r["run_id"]: why for r in rows if (why := matrix_refusal(r, wan=not args.no_wan))}
    if bad:
        reasons = sorted(set(bad.values()))
        raise SystemExit(f"matrix: cannot run {len(bad)} selected rows (e.g. {next(iter(bad))}): " + "; ".join(reasons))
    if rows and (args.lam_star is None or (args.kappa is None and any(r.get("kappa") is None for r in rows))):
        raise SystemExit("matrix: --lam-star, and --kappa for rows without their own kappa, are required for v2 rows")
    done = completed_run_ids(RESULTS_BASE / MATRIX_SUBDIR) if args.resume else set()
    todo = [r for r in rows if r["run_id"] not in done]
    logger.info("matrix: %d selected, %d completed, %d to run", len(rows), len(rows) - len(todo), len(todo))
    for r in todo:
        run_row(r, lam_star=args.lam_star, kappa=args.kappa, epoch_s=args.epoch_s,
                tokens_per_demand=args.tokens_per_demand, wan=not args.no_wan, dry_run=args.dry_run)


def run_row(r: dict, *, lam_star, kappa, epoch_s: float = EPOCH_S, tokens_per_demand: float = TOKENS_PER_DEMAND,
            wan: bool = True, session: str | None = None, hold_lock: bool = False, dry_run: bool = False):
    """One matrix row as one run: real inference (the endpoint backend) at the stage's Delta and tokens per demand."""
    cfg = CONFIG_MAP[MATRIX_CONFIG[r["arm"]]]
    kappa = r["kappa"] if r.get("kappa") is not None else kappa  # a kappa-stage cell, or deploy/kappa.yaml's value
    if kappa is None:
        raise ValueError(f"{r['run_id']}: no kappa (the row carries none and none was given)")
    workload_env = {"LAM_STAR": str(lam_star), "KAPPA": str(kappa), "WORKLOAD": r["workload"],
                    "RHO": str(r["rho"]), "DYNAMIC_F": str(r["dynamic_f"]), "DEADLINE": r["deadline"],
                    "MISREPORT": r["misreport"], "MISREPORT_FRACTION": str(r["misreport_fraction"])}
    if r["mix"] != "uniform":
        workload_env["TEMPLATE"] = r["mix"]
    extra_env = {"WORKER_COMPUTE_BACKEND": "endpoint", "EPOCH_S": str(float(epoch_s)),
                 "WORKER_INFERENCE_TOKENS_PER_DEMAND": str(float(tokens_per_demand))}
    if r.get("wan_rtt_ms") is not None:  # E-R: the tc tables, the generators' deadlines and the centralised placer
        workload_env["WAN_RTT_MS"] = extra_env["WAN_RTT_MS"] = f"{r['wan_rtt_ms']:g}"
    # a tuning cell's own value, or the tuned value the row carries (deploy/tuned.yaml, ruling R4)
    if r["parallelism"] is not None:
        extra_env["CBBA_PARALLELISM"] = str(r["parallelism"])
    if r["cap"] is not None:  # the DomainBroker CLI's POSTED_CAP / POSTED_ONSET (stream A)
        extra_env.update(POSTED_CAP=str(r["cap"]), POSTED_ONSET=str(r["onset"]))
    return run_single(config=MATRIX_CONFIG[r["arm"]], seed=r["seed"], run_id=r["run_id"],
                      placement_mode=cfg["placement"], governance_config=cfg["governance"],
                      oracle_mode=cfg.get("oracle_mode", False), arm=cfg.get("arm"), v2=cfg.get("v2", False),
                      workload_env=workload_env, extra_env=extra_env, results_subdir=MATRIX_SUBDIR,
                      warmup_s=r["warmup_s"], measurement_s=r["measurement_s"],
                      failure_fn=_matrix_failure_fn(r, r["run_id"]), fault_at_s=r.get("fault_at_s"),
                      fault_s=r.get("fault_s"), wan_emulation=wan, session=session,
                      hold_lock=hold_lock, dry_run=dry_run)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-VM experiment runner")
    parser.add_argument("--stop", action="store_true",
                        help="Stop all containers on all VMs and exit")
    parser.add_argument("--fetch-capacity", action="store_true",
                        help="copy deploy/capacity/<vm>.json back from every VM and exit")
    parser.add_argument("--config", default=None, choices=list(CONFIG_MAP.keys()))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--deploy-image", action="store_true", help="Build and push Docker image first")
    parser.add_argument("--platform", default="linux/amd64",
                        help="image platform for --deploy-image (the VMs' architecture)")
    parser.add_argument("--warmup", type=int, default=240)
    parser.add_argument("--measurement", type=int, default=600)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    v2 = parser.add_argument_group("v2 arms (src.workload.edge_generator)")
    v2.add_argument("--lam-star", default=None, help="the knee, pipelines/s (required for a v2 config)")
    v2.add_argument("--kappa", default=None, help="value scale (required for a v2 config)")
    v2.add_argument("--workload", default="W0", choices=["W0", "W1", "W2", "W3", "W4", "W5"])
    v2.add_argument("--rho", default="1.0")
    v2.add_argument("--dynamic-f", default="0.0")
    v2.add_argument("--deadline", default="tight", choices=["tight", "relaxed"],
                    help="workload deadline level: tight = 2 x critical path (M-3), relaxed adds 2 epochs (E-A)")
    v2.add_argument("--hba-seed", default=None, help="HBA consensus-disturbance seed (default: the run's --seed)")
    v2.add_argument("--cbba-parallelism", default=None, help="CBBA load-term servers (default 1.0)")
    v2.add_argument("--cbba-max-rounds", default=None, help="CBBA round cap (default src.market.cbba)")
    mx = parser.add_argument_group("campaign rows (scripts.experiment_matrix_v2)")
    mx.add_argument("--matrix", type=Path, default=None, help="CSV from scripts.experiment_matrix_v2; runs its rows")
    mx.add_argument("--select", default=None,
                    help="Python expression over a row's columns, e.g. \"experiment == 'E-A' and seed <= 105\"")
    mx.add_argument("--resume", action="store_true", help="skip run ids whose manifest says completed")
    mx.add_argument("--no-wan", action="store_true", help="matrix runs without tc WAN emulation (local development)")
    mx.add_argument("--tuned", type=Path, default=None, help="deploy/tuned.yaml: tuned posted cap, onset, CBBA parallelism")
    mx.add_argument("--epoch-s", type=float, default=EPOCH_S, help="Delta, from the knee (08b section 1.1)")
    mx.add_argument("--tokens-per-demand", type=float, default=TOKENS_PER_DEMAND,
                    help="WORKER_INFERENCE_TOKENS_PER_DEMAND, from the knee (08b section 1.1)")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")

    if args.stop:
        logger.info("Stopping all containers on all VMs...")
        stop_cluster(dry_run=args.dry_run)
        return

    if args.fetch_capacity:
        for vm in VMS:
            fetch_capacity(vm, dry_run=args.dry_run)
        return

    if args.matrix:
        run_matrix(args)
        return

    if not args.config or args.seed is None:
        parser.error("--config and --seed are required (unless --stop)")

    if args.deploy_image:
        deploy_image(dry_run=args.dry_run, platform=args.platform)

    cfg = CONFIG_MAP[args.config]
    workload_env = None
    if cfg.get("v2"):
        workload_env = {k: v for k, v in (("LAM_STAR", args.lam_star), ("KAPPA", args.kappa)) if v is not None}
        workload_env.update(WORKLOAD=args.workload, RHO=args.rho, DYNAMIC_F=args.dynamic_f, DEADLINE=args.deadline)
    run_single(
        config=args.config,
        seed=args.seed,
        placement_mode=cfg["placement"],
        governance_config=cfg["governance"],
        broker_module=cfg.get("broker_module"),
        placement=cfg.get("static_placement"),
        oracle_mode=cfg.get("oracle_mode", False),
        oracle_sharded_mode=cfg.get("oracle_sharded_mode", False),
        arm=cfg.get("arm"),
        v2=cfg.get("v2", False),
        workload_env=workload_env,
        extra_env={k: v for k, v in (("HBA_SEED", args.hba_seed), ("CBBA_PARALLELISM", args.cbba_parallelism),
                                     ("CBBA_MAX_ROUNDS", args.cbba_max_rounds)) if v is not None},
        warmup_s=args.warmup,
        measurement_s=args.measurement,
        wan_emulation=False,  # requires sudo; enable when available
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
