"""Every compose file that starts workers must deliver WORKER_PROCESSING_SPEED.

Compose only injects variables a service DECLARES. A variable set in an
``--env-file`` is available for ``${...}`` interpolation inside the compose
file, but it does NOT reach the container's environment unless the service
lists it under ``environment:`` or interpolates it into the command line.

That distinction is what made this parameter unreachable: it is passed as an
explicit flag by the ablation compose and by nothing else, and the worker had
no environment default, so setting it for the main campaign silently changed
nothing while every worker ran at 1.0.

This test is deliberately general -- it asks, of every compose file that starts
a worker, whether the worker can actually see the value. A new compose file
that forgets it fails here rather than in a campaign's results.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
VAR = "WORKER_PROCESSING_SPEED"
FLAG = "--processing-speed"


# Compose-spec merge tags (!override, !reset) are not YAML types and
# ``yaml.safe_load`` raises on them -- which would make this test error out on
# exactly the override files it exists to check. They carry no information this
# test needs, so they are stripped from the text before parsing. A custom
# loader was tried first and hit recursive-node errors on nested overrides;
# this does the same job in one line and cannot.
_COMPOSE_TAG = re.compile(r"(?<=[:\-] )!\w+ *")


def _load(path: Path) -> dict:
    return yaml.safe_load(_COMPOSE_TAG.sub("", path.read_text())) or {}


def _is_self_contained(service: dict) -> bool:
    """An overlay fragment only tweaks a service defined elsewhere.

    Such a fragment is merged onto a base file that must already deliver the
    variable, so requiring it to redeclare it would be noise. A service that
    brings its own image or build context is the one responsible.
    """
    return bool(service.get("image") or service.get("build"))


def _compose_files() -> list[Path]:
    files = sorted(REPO.glob("docker-compose*.yaml"))
    files += sorted((REPO / "deploy").glob("docker-compose*.yaml"))
    return files


def _starts_a_worker(service: dict) -> bool:
    for key in ("command", "entrypoint"):
        raw = service.get(key)
        if raw is None:
            continue
        text = " ".join(raw) if isinstance(raw, list) else str(raw)
        if "src.worker" in text:
            return True
    return False


def _delivers(service: dict, raw_text: str) -> bool:
    """Either the variable is in the environment or the flag is on the CLI."""
    env = service.get("environment") or []
    if isinstance(env, dict):
        if VAR in env:
            return True
    else:
        if any(str(e).split("=", 1)[0].strip() == VAR for e in env):
            return True
    for key in ("command", "entrypoint"):
        raw = service.get(key)
        if raw is None:
            continue
        text = " ".join(raw) if isinstance(raw, list) else str(raw)
        if FLAG in text:
            return True
    return False


@pytest.mark.parametrize("path", _compose_files(), ids=lambda p: p.name)
def test_worker_services_can_see_the_processing_speed(path: Path) -> None:
    raw_text = path.read_text()
    doc = _load(path)
    services = doc.get("services") or {}

    # Merge keys (<<: *anchor) are resolved by the loader, so a service
    # inheriting an environment block from an anchor is seen as having it.
    offenders = [
        name for name, svc in services.items()
        if isinstance(svc, dict) and _starts_a_worker(svc)
        and _is_self_contained(svc) and not _delivers(svc, raw_text)
    ]
    assert not offenders, (
        f"{path.name}: worker services {offenders} cannot see {VAR}. "
        f"Declare it under environment: (or pass {FLAG}) -- a value that only "
        f"reaches the compose file's interpolation is not a value the worker "
        f"process ever sees."
    )


# --- broker-side delivery ---------------------------------------------------
#
# Same failure mode, other half of the deployment. A broker switch that never
# reaches the broker container makes its arm silently identical to the control
# arm -- the campaign spends the runs and the hypothesis is never tested.

BROKER_VARS = ["RR_KEY_ORDER"]


def _starts_a_broker(service: dict) -> bool:
    """True only if the service RUNS a broker module.

    Matching "broker" anywhere in the command is wrong: every worker carries
    --broker-url and would be misclassified, making this test demand a broker
    switch on services that have no use for one.

    Matching it anywhere in the MODULE PATH is wrong for the same reason one
    level down: `src.broker.kafka_consumer` lives in the broker package but is a
    dispatch sidecar with no placement of its own, so a placement switch means
    nothing to it. The module itself must be a broker.
    """
    for key in ("command", "entrypoint"):
        raw = service.get(key)
        if raw is None:
            continue
        parts = raw if isinstance(raw, list) else str(raw).split()
        parts = [str(x) for x in parts]
        for i, tok in enumerate(parts):
            if tok == "-m" and i + 1 < len(parts):
                module = parts[i + 1].rsplit(".", 1)[-1]
                # the v2 DomainBroker reads the section 3.3 flags, not the v1 static broker's RR_KEY_ORDER
                if module.endswith("broker") and module != "domain_broker":
                    return True
    return False


@pytest.mark.parametrize("path", _compose_files(), ids=lambda p: p.name)
@pytest.mark.parametrize("var", BROKER_VARS)
def test_broker_services_can_see_the_switch(path: Path, var: str) -> None:
    doc = _load(path)
    offenders = []
    for name, svc in (doc.get("services") or {}).items():
        if not isinstance(svc, dict) or not _starts_a_broker(svc):
            continue
        if not (svc.get("image") or svc.get("build")):
            continue
        env = svc.get("environment") or []
        names = (list(env.keys()) if isinstance(env, dict)
                 else [str(e).split("=", 1)[0].strip() for e in env])
        if var not in names:
            offenders.append(name)
    assert not offenders, (
        f"{path.name}: broker services {offenders} cannot see {var}. A switch "
        f"the broker never receives makes its arm identical to the control arm, "
        f"silently."
    )
