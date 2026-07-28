"""A broker that runs out of file descriptors loses the run, not just a request.

At lambda=10 on a 48-worker fleet the broker emitted 9,237 of

    ERROR:asyncio:socket.accept() out of system resource

and one of four contested-regime cells produced **no CSV at all**. Containers
inherit a 1024 soft nofile limit by default while the host's hard limit is
524288, and no compose file declared otherwise.

The demand is structural, not incidental: `/execute` does not return until the
downstream chain completes, so every in-flight stage holds a connection for
seconds. With 48 workers, a 200-connection outbound pool, inbound workload
connections and a 48-way health sweep, 1024 is inside the working set rather
than above it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
COMPOSES = sorted((REPO / "deploy").glob("docker-compose.vm*.yaml"))

#: Headroom over the measured working set, not a guess at it: 48 workers x
#: several concurrent stages each, plus pools and probes.
MIN_NOFILE = 16384


def _services_needing_fds(spec: dict) -> dict:
    return {n: s for n, s in (spec.get("services") or {}).items()
            if n.startswith(("broker", "worker"))}


def _nofile_of(service: dict) -> int | None:
    ul = service.get("ulimits") or {}
    nofile = ul.get("nofile")
    if nofile is None:
        return None
    if isinstance(nofile, int):
        return nofile
    return nofile.get("soft")


@pytest.mark.parametrize("path", COMPOSES, ids=lambda p: p.name)
def test_every_broker_and_worker_declares_an_nofile_limit(path):
    spec = yaml.safe_load(path.read_text())
    services = _services_needing_fds(spec)
    if not services:
        pytest.skip(f"{path.name} declares no broker/worker services")
    missing = []
    for name, svc in services.items():
        got = _nofile_of(svc)
        if got is None or got < MIN_NOFILE:
            missing.append(f"{name}={got}")
    assert not missing, (
        f"{path.name}: services without an adequate nofile soft limit: {missing}. "
        f"The default 1024 is inside this fleet's working set -- at lambda=10 it "
        f"produced 9,237 'out of system resource' errors and lost a whole run."
    )
