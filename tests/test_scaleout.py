"""O1 emulated scale-out (07b O1; F-9): nested topology generator, compose, emulated delays, service sampler."""

from __future__ import annotations

import json
import re
from itertools import product

import numpy as np
import pytest
import yaml

from scripts.scaleout import gen_topology as gt
from scripts.scaleout import sampler as sp
from src.market.routes import TEMPLATES, is_laminar, leaf_family, load_topology
from src.workload import schedules as ws

BENCH = "deploy/local/capacity/vm1.json"
MODELS = "deploy/local/models.yaml"
GRID = [(k, m) for k, m in product((1, 2, 4, 8), (1, 2, 3, 7)) if 3 <= k * (m + 1) <= 32]


def _gen(tmp_path, k, m, **kw):
    out = tmp_path / f"K{k}M{m}"
    gt.generate(out, clouds=k, edges_per_cloud=m, bench=BENCH, models=MODELS, **kw)
    return out


@pytest.mark.parametrize("k,m", GRID)
def test_generated_topology_nested_and_laminar(tmp_path, k, m):
    """F-9 T1-T3: each edge feeds exactly one parent cloud, every cloud has M edges, the leaf family (fragments
    included) is laminar, and each node exports one count per termination level of the routes through it."""
    out = _gen(tmp_path, k, m)
    topo = load_topology(out / "topology.yaml")
    assert len(topo.clouds) == k and len(topo.edges) == k * m
    assert all(sum(e.parent == c for e in topo.edges.values()) == m for c in topo.clouds)
    fam = leaf_family(topo, TEMPLATES)
    assert is_laminar(fam)
    raw = yaml.safe_load((out / "topology.yaml").read_text())
    counts = {n: v["counts"] for part in ("edges", "clouds") for n, v in raw[part].items()}
    assert counts == {n: sorted(kind for d, kind in fam if d == n) for n in counts}
    vms = [e.vm for e in topo.edges.values()] + [c.broker_vm for c in topo.clouds.values()]
    assert len(set(vms)) == k * (m + 1)


@pytest.mark.parametrize("templates,edge,cloud", [
    (tuple(TEMPLATES), ["cb", "eo"], ["all"]),
    (("cqi_chain",), ["cb"], ["all"]),
    (("ran_entangled",), ["eo"], []),
])
def test_counts_follow_the_template_set(templates, edge, cloud):
    """F-9 (iii): the number of counts per node is derived from the template set, not fixed at two."""
    topo = gt.nested_topology(2, 3)
    c = gt.export_counts(topo, templates)
    assert {c[e] for e in topo.edges} == {tuple(edge)} and {c[x] for x in topo.clouds} == {tuple(cloud)}


@pytest.mark.parametrize("b", [(1, 1), (8, 4), (4, 8)])
def test_broker_count_bounds(tmp_path, b):
    with pytest.raises(ValueError, match="brokers"):
        _gen(tmp_path, *b)


def test_peer_delay_adds_configured_rtt(tmp_path):
    """Each container delays its egress to other domains' subnets by its node's one-way share, so a pair's round
    trip is r_u + r_v, the value wan.yaml records (deadlines read it); traffic inside a domain is not delayed."""
    out = _gen(tmp_path, 2, 3, edge_delay_ms=12.0, cloud_delay_ms=4.0)
    topo = load_topology(out / "topology.yaml")
    r = {**{e: 12.0 for e in topo.edges}, **{c: 4.0 for c in topo.clouds}}
    pairs = yaml.safe_load((out / "wan.yaml").read_text())["pairs"]
    nodes = sorted(r)
    assert len(pairs) == len(nodes) * (len(nodes) - 1) // 2
    for key, v in pairs.items():
        a, b = key.split("-")
        assert v["rtt_ms"] == pytest.approx(r[a] + r[b])
    compose = yaml.safe_load((out / "docker-compose.yaml").read_text())
    node_of_vm = {e.vm: n for n, e in topo.edges.items()} | {c.broker_vm: n for n, c in topo.clouds.items()}
    for name, svc in compose["services"].items():
        vm = svc["labels"]["nps.vm"]
        i = int(vm[2:])
        script = svc["entrypoint"][-1]
        assert f"netem delay {r[node_of_vm[vm]]:g}ms" in script, name
        assert f"match ip dst 10.77.{i}.0/24 flowid 1:1" in script  # own domain: undelayed band
        assert "NET_ADMIN" in svc["cap_add"]
        assert svc["networks"]["emu"]["ipv4_address"].startswith(f"10.77.{i}.")


def test_compose_layout(tmp_path):
    """K(M+1) brokers, each VM's workers and its own sampled-sleep server; every broker addresses every broker VM;
    workers register with their own domain's broker; one generator per edge posting to its own ingress."""
    out = _gen(tmp_path, 2, 3)
    topo = load_topology(out / "topology.yaml")
    svcs = yaml.safe_load((out / "docker-compose.yaml").read_text())["services"]
    kinds = {}
    for n, s in svcs.items():
        kinds.setdefault(s["labels"]["nps.role"], []).append(n)
    n_w = json.loads((out / "capacity" / "vm1.json").read_text())["n_w"]
    assert len(kinds["broker"]) == 8 and len(kinds["inference"]) == 8 and len(kinds["worker"]) == 8 * n_w
    assert len(kinds["generator"]) == len(topo.edges)
    vms = sorted({s["labels"]["nps.vm"] for s in svcs.values()})
    for n in kinds["broker"]:
        cmd = " ".join(svcs[n]["entrypoint"])
        assert all(f"{vm}=" in cmd for vm in vms) and "--topology=deploy/topology.yaml" in cmd
    for n in kinds["worker"]:
        vm = svcs[n]["labels"]["nps.vm"]
        cmd = " ".join(svcs[n]["entrypoint"])
        broker = next(b for b in kinds["broker"] if svcs[b]["labels"]["nps.vm"] == vm)
        ip = lambda svc: svcs[svc]["networks"]["emu"]["ipv4_address"]
        assert f"--broker-url=http://{ip(broker)}:8080" in cmd and f"--callback-url=http://{ip(n)}:8081" in cmd
        assert f"http://{ip('inf-' + vm)}:18080" in json.dumps(svcs[n]["environment"])
    for n in kinds["generator"]:
        cmd = " ".join(svcs[n]["entrypoint"])
        assert "src.workload.edge_generator" in cmd
        # deadlines and values are in service-seconds at the run's tokens per demand, the workers' own knob
        assert "--tokens-per-demand=${WORKER_INFERENCE_TOKENS_PER_DEMAND:-256.0}" in cmd
    for n in kinds["inference"]:
        assert "scripts.scaleout.sampler" in " ".join(svcs[n]["entrypoint"])
    assert all("emulated" in json.loads(p.read_text()) for p in (out / "capacity").glob("*.json"))
    # no service resolves a name: under 16 brokers Docker's embedded DNS fails lookups (EAI_AGAIN) mid-run
    hosts = {h for s in svcs.values() for h in re.findall(r"(?:http://|=vm\d+=)([^:/\s\"]+)", json.dumps(s))}
    assert hosts and all(re.fullmatch(r"10\.77\.\d+\.\d+", h) for h in hosts), hosts
    # compose interpolates every service, profiles included: the generators' required knobs must not fail `up`
    assert "${" in (out / "docker-compose.yaml").read_text() and ":?}" not in (out / "docker-compose.yaml").read_text()


def test_service_sampler_reproduces_measured_quantiles():
    """The sampler fitted to a bench file's curve rows reproduces each row's median and p95."""
    doc = json.loads(open(BENCH).read())
    s = sp.ServiceSampler.from_bench(BENCH)
    for row in doc["curve"]:
        draws = np.array([s.draw_s(row["model"], row["n_tokens"], seed) for seed in range(20000)]) * 1000
        assert np.median(draws) == pytest.approx(row["median_ms"], rel=0.05)
        assert np.percentile(draws, 95) == pytest.approx(row["p95_ms"], rel=0.05)
    assert s.draw_s("tiny", 64, 7) == s.draw_s("tiny", 64, 7)  # the stage's seed fixes its draw


def test_sampled_model_sleeps_its_draw_and_reports_the_pin(monkeypatch):
    slept = []
    monkeypatch.setattr(sp.time, "sleep", slept.append)
    m = sp.SampledModel("tiny", sp.ServiceSampler.from_bench(BENCH), "ab" * 32)
    out = m.decide(256, seed=3)
    assert slept == [pytest.approx(out["service_ms"] / 1000)]
    assert out["model_sha256"] == "ab" * 32 and out["n_tokens"] == 256 and m.sha256 == "ab" * 32


def test_workload_spreads_origins_over_all_edges():
    edges = [f"E{i}" for i in range(1, 7)]
    w0 = ws.workload("W0", 6.0, origins=edges)["origin_share"].at(0.0)
    assert w0 == pytest.approx({e: 1 / 6 for e in edges})
    w4 = ws.workload("W4", 6.0, origins=edges)["origin_share"]
    assert sum(w4.at(0.0)[e] for e in edges[:3]) == pytest.approx(0.8)
    assert sum(w4.at(400.0)[e] for e in edges[:3]) == pytest.approx(0.2)
    assert ws.workload("W0", 6.0)["origin_share"].at(0.0) == ws.DEFAULT_ORIGINS  # the testbed is unchanged
