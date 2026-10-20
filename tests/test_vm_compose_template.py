"""Tests for deploy/docker-compose.vm.yaml broker module templating.

The VM compose file must support both neural_broker and static_broker
via the BROKER_MODULE env var. Neural-broker-specific CLI flags must
not appear in the entrypoint (they should be in environment block).
"""

from pathlib import Path

import yaml
import pytest

VM_COMPOSE = Path(__file__).resolve().parent.parent / "deploy" / "docker-compose.vm.yaml"


@pytest.fixture
def compose_config():
    """Load the VM compose file as a dict."""
    with open(VM_COMPOSE) as f:
        return yaml.safe_load(f)


def test_broker_entrypoint_uses_broker_module_template(compose_config):
    """Broker entrypoint must use ${BROKER_MODULE} not a hardcoded module."""
    broker = compose_config["services"]["broker"]
    entrypoint = broker.get("entrypoint", [])
    entrypoint_str = " ".join(str(e) for e in entrypoint)
    assert "BROKER_MODULE" in entrypoint_str or "broker_module" in entrypoint_str.lower(), (
        f"Broker entrypoint must use ${{BROKER_MODULE}} template, got: {entrypoint}"
    )
    assert "src.broker.neural_broker" not in entrypoint_str or "BROKER_MODULE" in entrypoint_str, (
        "Broker module must not be hardcoded without a template fallback"
    )


def test_no_neural_broker_specific_flags_in_entrypoint(compose_config):
    """Neural-broker-only flags must be in environment, not entrypoint."""
    broker = compose_config["services"]["broker"]
    entrypoint = broker.get("entrypoint", [])
    entrypoint_str = " ".join(str(e) for e in entrypoint)

    neural_only_flags = ["--placement-mode", "--summary-interval", "--wan-cost"]
    for flag in neural_only_flags:
        assert flag not in entrypoint_str, (
            f"Neural-broker-only flag '{flag}' must be in environment block, "
            f"not entrypoint (breaks static broker)"
        )


def test_broker_environment_has_placement_vars(compose_config):
    """Broker environment must include PLACEMENT_MODE and PLACEMENT for both broker types."""
    broker = compose_config["services"]["broker"]
    env_list = broker.get("environment", [])
    env_str = " ".join(str(e) for e in env_list)

    assert "PLACEMENT_MODE" in env_str, "Missing PLACEMENT_MODE in broker environment"
    assert "PLACEMENT" in env_str, "Missing PLACEMENT in broker environment"
    assert "GOVERNANCE_ENABLED" in env_str, "Missing GOVERNANCE_ENABLED in broker environment"


def test_broker_environment_has_broker_module(compose_config):
    """Broker environment must include BROKER_MODULE so workers/workload know the broker type."""
    broker = compose_config["services"]["broker"]
    env_list = broker.get("environment", [])
    env_str = " ".join(str(e) for e in env_list)

    assert "BROKER_MODULE" in env_str, "Missing BROKER_MODULE in broker environment"


def test_shared_flags_in_entrypoint(compose_config):
    """Entrypoint must contain flags shared by both brokers: --domain, --port, --peers."""
    broker = compose_config["services"]["broker"]
    entrypoint = broker.get("entrypoint", [])
    entrypoint_str = " ".join(str(e) for e in entrypoint)

    for flag in ["--domain", "--port", "--peers"]:
        assert flag in entrypoint_str, (
            f"Shared flag '{flag}' must be in entrypoint (used by both brokers)"
        )


# ---------------------------------------------------------------------------
# Ports (15 section 1, F-14): the inter-VM firewall passes 8080-8092 only.
# Broker 8080, workers 8081..8080 + N_w (N_w <= 11), tc agent 8092, the
# inference server on loopback.
# ---------------------------------------------------------------------------

import re
from unittest.mock import patch

REPO = VM_COMPOSE.parent.parent
CAMPAIGN_COMPOSES = [VM_COMPOSE, REPO / "deploy" / "docker-compose.vm-ablation.yaml"]
BAND = range(8080, 8093)
AGENT_PORT = 8092


def _spec(path):
    return yaml.safe_load(path.read_text())


def _port_of(svc: dict) -> int | None:
    """The port a service listens on, from its entrypoint (host networking)."""
    text = " ".join(str(e) for e in svc.get("entrypoint", []))
    m = re.search(r"--port[= ](?:\$\{\w+:-)?(\d+)", text)
    return int(m.group(1)) if m else None


@pytest.mark.parametrize("path", CAMPAIGN_COMPOSES, ids=lambda p: p.name)
def test_port_plan_inside_open_band(path):
    services = _spec(path)["services"]
    workers = sorted((s for s in services if s.startswith("worker-")),
                     key=lambda s: int(s.split("-")[1]))
    assert _port_of(services["broker"]) == 8080
    assert [_port_of(services[w]) for w in workers] == \
        list(range(8081, 8081 + len(workers)))
    assert len(workers) == 11, "the band holds 11 workers; 8092 is the agent's"


@pytest.mark.parametrize("label,kwargs", [
    ("DEP", {"placement_mode": "market"}),
    ("B1-v2", {"placement_mode": "neural", "oracle_mode": True}),
    ("rr-global", {"placement_mode": "neural", "oracle_mode": True,
                   "broker_module": "src.broker.static_broker"}),
])
@pytest.mark.parametrize("path", CAMPAIGN_COMPOSES, ids=lambda p: p.name)
def test_port_plan_inside_open_band_for_started_services(path, label, kwargs,
                                                         tmp_path, monkeypatch):
    """Every service a dry-run start_cluster names listens inside the band."""
    from scripts.multi_vm_runner import start_cluster
    from tests.capacity_fixture import write_capacity_files

    write_capacity_files(tmp_path, monkeypatch)
    services = _spec(path)["services"]
    rel = str(path.relative_to(REPO))
    with patch("scripts.multi_vm_runner._exec") as ex:
        start_cluster(compose_file=rel, dry_run=True,
                      extra_env={"WORKER_COMPUTE_BACKEND": "endpoint"}, **kwargs)
    assert ex.call_count == 4
    for call in ex.call_args_list:
        for svc in call[0][1].split(" up -d ", 1)[1].split():
            assert svc in services, f"{label}: {svc} not declared in {rel}"
            if svc == "inference":
                continue                       # loopback, see the test below
            port = _port_of(services[svc])
            assert port in BAND and port != AGENT_PORT, (label, svc, port)


def test_only_agent_on_8092():
    """No service but the tc agent binds 8092, in any compose file of the repo."""
    composes = list(REPO.glob("docker-compose*.yaml")) + \
        list((REPO / "deploy").glob("docker-compose*.yaml"))
    assert len(composes) > 2
    for path in composes:
        # text, not YAML: some files use compose-only tags; comments dropped
        text = re.sub(r"#.*", "", path.read_text())
        for m in re.finditer(r"8092", text):
            owners = re.findall(r"^  ([\w-]+):", text[:m.start()], re.M)
            owner = owners[-1] if owners else "?"
            assert owner.startswith("tc-agent"), f"{path.name}: {owner} binds 8092"


@pytest.mark.parametrize("path", CAMPAIGN_COMPOSES, ids=lambda p: p.name)
def test_inference_server_binds_loopback_only(path):
    svc = _spec(path)["services"]["inference"]
    entry = [str(e) for e in svc["entrypoint"]]
    assert svc["network_mode"] == "host"
    assert entry[:3] == ["python3", "-m", "src.inference.server"]
    assert "--host=127.0.0.1" in entry and "--port=18080" in entry
    assert not any("0.0.0.0" in e for e in entry)
    assert "ports" not in svc, "host networking: a ports: mapping would be a lie"
    assert "INFERENCE_CPUSET" in str(svc["cpuset"])
    env = " ".join(svc["environment"])
    for var in ("INFERENCE_P", "INFERENCE_MODELS", "EPOCH_S", "EPOCH_T0"):
        assert f"{var}=${{{var}" in env, var


def test_no_service_has_restart_policy():
    """C-S3 (07): no deploy compose restarts a killed container."""
    deploy = VM_COMPOSE.parent
    files = sorted(deploy.glob("docker-compose.vm*.yaml"))
    assert len(files) >= 3
    for f in files:
        for svc, spec in yaml.safe_load(f.read_text())["services"].items():
            assert spec.get("restart", "no") == "no", (f.name, svc)


def test_local_v2_compose_matches_topology():
    """V14: deploy/topology.yaml decides the local layout too: one broker per
    topology domain, each VM's worker group registers with the broker its VM
    belongs to (vm4's group with C's), and node ids stay unique."""
    from src.market.routes import load_topology
    root = Path(__file__).resolve().parents[1]
    topo = load_topology(root / "deploy" / "topology.yaml")
    owner = {e.vm: name for name, e in topo.edges.items()}
    for name, c in topo.clouds.items():
        owner.update({v: name for v in c.vms})
    s = yaml.safe_load((root / "deploy" / "docker-compose.local-v2.yaml").read_text())["services"]
    from src.broker.domain_broker import domain_of_vm
    brokers = {k: domain_of_vm(topo, next(a.split("=", 1)[1] for a in v["entrypoint"] if a.startswith("--vm=")))
               for k, v in s.items() if k.startswith("broker-")}
    assert sorted(brokers.values()) == sorted([*topo.edges, *topo.clouds])
    url_of = {d: f"http://{k}:8080" for k, d in brokers.items()}
    ids = []
    for k, v in s.items():
        if "-worker-" not in k:
            continue
        vm = k.split("-worker-")[0]
        args = dict(a.split("=", 1) for a in v["entrypoint"] if a.startswith("--") and "=" in a)
        assert args["--broker-url"] == url_of[owner[vm]], k
        ids.append(args["--node-id"])
    assert len(ids) == len(set(ids)) >= 4
