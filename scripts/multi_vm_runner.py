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
CAPACITY_DIR = DEPLOY_DIR / "capacity"  # <vm>.json, written by calibrate_inference

#: The inter-VM firewall passes 8080-8092 only: broker 8080, workers 8081 to
#: 8080 + N_w, tc agent 8092 (15 section 1, F-14). So at most 11 workers.
N_W_MAX = 11
RESULTS_BASE = Path(__file__).parent.parent / "results"
REMOTE_PROJECT_DIR = "~/neural-pubsub"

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
) -> str:
    """Execute a command locally (for VM1 operations).

    Same interface as _ssh but runs via subprocess.run(shell=True).
    """
    if dry_run:
        logger.info("[DRY RUN] LOCAL: %s", cmd)
        return ""
    logger.info("[LOCAL] %s", cmd)
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=timeout,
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
) -> str:
    """Execute a command on *vm*, locally or via SSH.

    Routes to _local_run when the VM is the local machine, _ssh with
    retry otherwise.
    """
    if is_local_vm(vm, local_vm_override):
        return _local_run(cmd, dry_run=dry_run, timeout=timeout, check=check)
    return _ssh(vm.ssh_host, cmd, dry_run=dry_run, timeout=timeout, check=check,
                retries=2)


# ---------------------------------------------------------------------------
# WAN emulation
# ---------------------------------------------------------------------------

WAN_DELAY_MS = 50
WAN_JITTER_MS = 5
WAN_INTERFACE = "enp1s0"  # Primary interface on 5GTNF VMs (not eth0)

def setup_wan_emulation(vm2: VMConfig, vm3: VMConfig, dry_run: bool = False) -> None:
    """Add tc qdisc netem delay on VM2's interface for traffic to VM3 (and vice versa).

    This emulates the edge-cloud WAN link (~50ms RTT).  Requires
    passwordless sudo for /sbin/tc on both VMs.  If sudo fails, logs
    a clear hint and continues (best-effort; experiments run without
    WAN shaping rather than crashing).
    """
    for src, dst in [(vm2, vm3), (vm3, vm2)]:
        cmds = [
            f"sudo tc qdisc del dev {WAN_INTERFACE} root 2>/dev/null || true",
            f"sudo tc qdisc add dev {WAN_INTERFACE} root handle 1: prio",
            f"sudo tc qdisc add dev {WAN_INTERFACE} parent 1:3 handle 30: netem delay {WAN_DELAY_MS}ms {WAN_JITTER_MS}ms",
            f"sudo tc filter add dev {WAN_INTERFACE} parent 1:0 protocol ip u32 match ip dst {dst.ip}/32 flowid 1:3",
        ]
        try:
            for cmd in cmds:
                _ssh(src.ssh_host, cmd, dry_run=dry_run)
        except subprocess.CalledProcessError as exc:
            logger.error(
                "tc setup failed on %s: %s. WAN emulation will not be active. "
                "To fix, run on each VM: "
                "echo 'lloven ALL=(ALL) NOPASSWD: /sbin/tc' | "
                "sudo tee /etc/sudoers.d/tc-netem && sudo chmod 440 /etc/sudoers.d/tc-netem",
                src.name,
                exc.stderr or exc,
            )
            return


def teardown_wan_emulation(vm2: VMConfig, vm3: VMConfig, dry_run: bool = False) -> None:
    """Remove tc qdisc rules."""
    for vm in [vm2, vm3]:
        _ssh(vm.ssh_host, f"sudo tc qdisc del dev {WAN_INTERFACE} root 2>/dev/null || true", dry_run=dry_run)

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


def assert_cluster_idle(vm: VMConfig, dry_run: bool = False) -> None:
    """Refuse to start a campaign while another one is using the cluster.

    Two campaigns were once launched a few minutes apart against the same four
    hosts. One campaign's ``compose down`` tears down the other's containers
    mid-measurement, and the corpus that results is well-formed and wrong --
    the same shape of failure as a treatment that never fires.

    Checks for RUNNING containers rather than for a lock file, deliberately:
    a lock goes stale after a crash and then blocks work that should proceed,
    while a running broker or workload is the resource itself and cannot lie.
    It also catches a campaign started by another person or another tool, which
    a lock of ours would not.
    """
    if dry_run:
        return
    busy = _ssh(
        vm.ssh_host,
        "docker ps --format '{{.Names}}' "
        "| grep -E 'broker|npubsub-workload' || true",
    )
    names = [n.strip() for n in busy.splitlines() if n.strip()]
    if names:
        raise RuntimeError(
            f"{vm.ssh_host} is already running a campaign: {names}. Refusing to "
            f"start a second one -- concurrent campaigns tear down each other's "
            f"containers mid-measurement and the corrupted corpus looks normal. "
            f"Wait for it to finish, or bring it down deliberately."
        )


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


def inject_remote_partition(
    vm_src: VMConfig,
    vm_dst: VMConfig,
    delay_s: int = 0,
    dry_run: bool = False,
) -> None:
    """Simulate a network partition by stopping the broker on vm_dst.

    Uses docker stop (no sudo needed) to make vm_dst's broker unreachable
    from vm_src's perspective. This is a coarse partition (full broker down)
    rather than a selective network drop.
    """
    if delay_s > 0 and not dry_run:
        time.sleep(delay_s)
    _ssh(vm_dst.ssh_host, "docker stop deploy-broker-1", dry_run=dry_run)


# ---------------------------------------------------------------------------
# SSH helpers
# ---------------------------------------------------------------------------

def _ssh(host: str, cmd: str, dry_run: bool = False, timeout: int = 60,
         check: bool = False, retries: int = 0, retry_delay: float = 2.0) -> str:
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
                full_cmd, capture_output=True, text=True, timeout=timeout,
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
    # The S-2 bench writes deploy/capacity/<vm>.json ON the VM; --delete from a
    # tree without it would erase the result. fetch_capacity copies it back
    # for commit (V1p ruling 3); the VM keeps its own file.
    "deploy/capacity/",
]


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
    topo = load_topology(DEPLOY_DIR / "topology.yaml")
    owner = {e.vm: e.vm for e in topo.edges.values()}
    for c in topo.clouds.values():
        owner.update({v: c.broker_vm for v in c.vms})
    return owner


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
    dry_run: bool = False,
) -> None:
    """Start compose stacks on all VMs.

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

    owner = _broker_vm_names()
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
        services = (["broker"] if has_broker else []) \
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
) -> bool:
    """Wait until brokers respond to health checks.

    In normal mode, checks all 4 VMs' brokers.
    In oracle mode, checks only VM1's broker (the sole broker).
    """
    if dry_run:
        logger.info("[DRY RUN] Would wait for %s...",
                     "oracle broker" if oracle_mode else "federation")
        return True
    vms_to_check = [VMS[0]] if oracle_mode else VMS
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


def collect_results(run_id: str, results_subdir: str = "market", dry_run: bool = False) -> None:
    """Collect results from all VMs to the local results directory.

    For the local VM: copies results locally (no rsync needed).
    For remote VMs: rsyncs over SSH.
    """
    results_dir = RESULTS_BASE / results_subdir
    results_dir.mkdir(parents=True, exist_ok=True)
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
) -> str:
    """Build the docker-run command for the workload generator.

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
        f"docker run --rm --name npubsub-workload --network=host --user $(id -u):$(id -g) "
        f"--entrypoint python3 "
        f"{env_flags}"
        f"-v $PWD/results:/results "
        f"neural-pubsub:latest "
        f"-m src.workload.generator "
        f"--broker-url http://localhost:8080 "
        f"--seed {seed} "
        f"--warmup {warmup_s} "
        f"--duration {warmup_s + measurement_s} "
        f"--arrival-rate {arrival_rate} "
        f"--result-file /results/{results_subdir}/{run_id}.csv"
    )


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
    wan_emulation: bool = True,
    oracle_mode: bool = False,
    oracle_sharded_mode: bool = False,
    run_id: str | None = None,
    dry_run: bool = False,
) -> None:
    """Execute a single experiment run on the 4-VM cluster."""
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

    # 1. Start cluster
    start_cluster(
        placement_mode, governance_config,
        broker_module=broker_module,
        placement=placement,
        extra_env=extra_env,
        per_vm_env=per_vm_env,
        compose_file=compose_file,
        oracle_mode=oracle_mode,
        oracle_sharded_mode=oracle_sharded_mode,
        dry_run=dry_run,
    )

    # 2. Setup WAN emulation (skip if no sudo or explicitly disabled)
    if wan_emulation:
        setup_wan_emulation(VMS[1], VMS[2], dry_run=dry_run)

    # 3. Wait for federation (oracle: only VM1 broker)
    if not wait_for_federation(oracle_mode=oracle_mode, dry_run=dry_run):
        logger.error("Federation failed, skipping run %s", run_id)
        stop_cluster(compose_file=compose_file, dry_run=dry_run)
        return {"run_id": run_id, "status": "failed", "error": "federation_timeout"}

    # 4. Start failure injection if configured (runs in background thread)
    if failure_fn and not dry_run:
        import threading
        t = threading.Thread(target=failure_fn, daemon=True)
        t.start()

    # 5. Start workload on VM1 via Docker (blocks until done)
    workload_cmd = _build_workload_cmd(
        run_id=run_id,
        results_subdir=results_subdir,
        seed=seed,
        warmup_s=warmup_s,
        measurement_s=measurement_s,
        workload_env=workload_env,
    )
    _exec(VMS[0], workload_cmd, dry_run=dry_run, timeout=warmup_s + measurement_s + 120)

    # 6. Fix result file ownership (Docker writes as root)
    if not dry_run:
        _exec(VMS[0], f"docker run --rm -v $PWD/results:/results alpine "
              f"chown -R $(id -u):$(id -g) /results/{results_subdir}/ 2>/dev/null || true")

    # 7. Collect results
    collect_results(run_id, results_subdir=results_subdir, dry_run=dry_run)

    # 8. Teardown
    if wan_emulation:
        teardown_wan_emulation(VMS[1], VMS[2], dry_run=dry_run)
    stop_cluster(compose_file=compose_file, dry_run=dry_run)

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

    if not args.config or args.seed is None:
        parser.error("--config and --seed are required (unless --stop)")

    if args.deploy_image:
        deploy_image(dry_run=args.dry_run, platform=args.platform)

    cfg = CONFIG_MAP[args.config]
    run_single(
        config=args.config,
        seed=args.seed,
        placement_mode=cfg["placement"],
        governance_config=cfg["governance"],
        broker_module=cfg.get("broker_module"),
        placement=cfg.get("static_placement"),
        oracle_sharded_mode=cfg.get("oracle_sharded_mode", False),
        warmup_s=args.warmup,
        measurement_s=args.measurement,
        wan_emulation=False,  # requires sudo; enable when available
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
