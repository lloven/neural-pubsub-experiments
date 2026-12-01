"""O1 emulated scale-out (07b O1; F-9): nested topology generator, compose, emulated delays, service sampler."""

from __future__ import annotations

import json
import re
from itertools import combinations, product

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
    assert out["backend"] == "sampled"  # a sampled sleep, never taken for real inference (V-7)


def test_workload_spreads_origins_over_all_edges():
    edges = [f"E{i}" for i in range(1, 7)]
    w0 = ws.workload("W0", 6.0, origins=edges)["origin_share"].at(0.0)
    assert w0 == pytest.approx({e: 1 / 6 for e in edges})
    w4 = ws.workload("W4", 6.0, origins=edges)["origin_share"]
    assert sum(w4.at(0.0)[e] for e in edges[:3]) == pytest.approx(0.8)
    assert sum(w4.at(400.0)[e] for e in edges[:3]) == pytest.approx(0.2)
    assert ws.workload("W0", 6.0)["origin_share"].at(0.0) == ws.DEFAULT_ORIGINS  # the testbed is unchanged


# ------------------------------------------------------------------ two-host split (16 brokers at Delta 1)

#: sha256 of the deploy directory (files and contents, the repo path normalised) generated by the single-host path
#: before the split existed; the stage's bench and models. A change here changes every single-host E-S row.
#: The only change since: every broker and worker service lists ``EXA_INTERVAL_S: ${EXA_INTERVAL_S:-}`` (empty = Delta).
UNSPLIT_DIGEST = {(2, 7, "1-7"): "7bab15590918089c173856785fe52a03605b83f10fae79275b602a6f50365316",
                  (4, 3, "1-7"): "239a871e8e4a8345a8a129f0efe7cf794123fdd43cf8d0246e08dc101ed266fb",
                  (1, 2, None): "69d979424cbecde0e04191676ddb957c617ba6f08dcf54deae30c4c5be21cbd2"}


def _digest(d, repo) -> str:
    import hashlib
    from pathlib import Path

    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(d)).encode())
            h.update(p.read_text().replace(str(repo), "<REPO>").encode())
    return h.hexdigest()


@pytest.mark.parametrize("k,m,cpuset", list(UNSPLIT_DIGEST))
def test_single_host_deploy_dir_is_byte_identical_to_before_the_split(tmp_path, k, m, cpuset):
    from scripts.scaleout import stage as st

    gt.generate(tmp_path, clouds=k, edges_per_cloud=m, bench=st.ROOT / st.BENCH, models=st.ROOT / "deploy/models.yaml",
                cpuset=cpuset)
    assert _digest(tmp_path, st.ROOT) == UNSPLIT_DIGEST[(k, m, cpuset)]


def _delay_to(script: str, j: int) -> float:
    """One-way delay a container's egress applies toward subnet 10.77.j.0/24, read from its tc commands."""
    band = re.search(rf"match ip dst 10\.77\.{j}\.0/24 flowid 1:(\d)", script)
    band = band.group(1) if band else "3"
    if band == "1":
        return 0.0
    return float(re.search(rf"parent 1:{band} handle {band}0: netem delay ([0-9.]+)ms", script).group(1))


@pytest.mark.parametrize("k,m", [(2, 7), (4, 3)])
def test_split_places_each_cloud_subtree_on_one_host_half_the_brokers_each(tmp_path, k, m):
    """Each cloud with its M edges (and their workers, servers and generators) on one host, the first ceil(K/2)
    clouds on the first: 8 brokers per host, every edge with its parent, every generator with its edge."""
    from scripts.scaleout import stage as st

    parts = st.split_parts(k, m)
    assert [len(p) for p in parts] == [k * (m + 1) // 2] * 2 and not set(parts[0]) & set(parts[1])
    out = _gen(tmp_path, k, m, split_rtt_ms=0.8)
    topo = load_topology(out / "topology.yaml")
    part = {vm: i for i, p in enumerate(parts) for vm in p}
    assert all(part[e.vm] == part[topo.clouds[e.parent].broker_vm] for e in topo.edges.values())
    svcs = yaml.safe_load((out / "docker-compose.yaml").read_text())["services"]
    assert all(s["labels"]["nps.part"] == str(part[s["labels"]["nps.vm"]]) for s in svcs.values())


@pytest.mark.parametrize("k,m", [(2, 7), (4, 3)])
def test_split_keeps_addresses_wan_table_and_every_emulated_round_trip(tmp_path, k, m):
    """The split deploy dir is the single-host one but for the netem of cross-host destinations and the bridge
    options: same fixed addresses, commands, topology and wan.yaml; a cross-host pair's two shaped one-way delays
    give up half the measured base RTT each, so shaped + base = r_u + r_v, as on one host."""
    from scripts.scaleout import stage as st

    base = 0.8
    one, two = _gen(tmp_path / "one", k, m), _gen(tmp_path / "two", k, m, split_rtt_ms=base)
    for f in ("topology.yaml", "wan.yaml", "models.yaml"):
        assert (one / f).read_text() == (two / f).read_text()
    a = yaml.safe_load((one / "docker-compose.yaml").read_text())
    b = yaml.safe_load((two / "docker-compose.yaml").read_text())
    assert a["services"].keys() == b["services"].keys()
    for n, s in a["services"].items():
        t = b["services"][n]
        assert t["networks"] == s["networks"] and t["environment"] == s["environment"]
        assert t["entrypoint"][-1].split(" && exec ")[1] == s["entrypoint"][-1].split(" && exec ")[1]
        assert t["entrypoint"][-1].startswith(s["entrypoint"][-1].split(" && exec ")[0])  # additions only
    net = b["networks"]["emu"]
    assert net["driver_opts"] == {"com.docker.network.bridge.name": st.SPLIT_BRIDGE,
                                  "com.docker.network.driver.mtu": str(st.SPLIT_MTU)}
    assert net["ipam"]["config"] == [{"subnet": "10.77.0.0/16", "gateway": "10.77.0.${NPS_GW:-1}"}]
    topo = load_topology(two / "topology.yaml")
    r = {**{e.vm: 15.0 for e in topo.edges.values()}, **{c.broker_vm: 5.0 for c in topo.clouds.values()}}
    part = {vm: i for i, p in enumerate(st.split_parts(k, m)) for vm in p}
    script = {s["labels"]["nps.vm"]: s["entrypoint"][-1] for s in b["services"].values()
              if s["labels"]["nps.role"] == "broker"}
    for u, v in combinations(sorted(r), 2):
        i, j = int(u[2:]), int(v[2:])
        wire = base if part[u] != part[v] else 0.0
        assert _delay_to(script[u], j) + _delay_to(script[v], i) + wire == pytest.approx(r[u] + r[v]), (u, v)
        assert _delay_to(script[u], i) == 0.0  # inside a domain: undelayed


def test_split_refuses_a_base_rtt_the_shaping_cannot_absorb(tmp_path):
    with pytest.raises(ValueError, match="base RTT"):
        _gen(tmp_path, 2, 7, split_rtt_ms=12.0, cloud_delay_ms=5.0)


# ------------------------------------------------------------------ the split's layer-2 link (l2tcp)


def test_l2tcp_carries_whole_frames_both_ways_and_reports_a_dropped_connection():
    """Frames from the tap go out length-prefixed on the TCP stream and arrive whole on the tap the other way, from
    a 1-byte frame to one at the tap MTU; when the peer closes, the link returns its reason (the process exits 1)."""
    import queue
    import socket
    import struct
    import threading

    from scripts.scaleout import l2tcp as l2

    ours, peer = socket.socketpair()
    peer.settimeout(5)
    tap_out, tap_in = queue.Queue(), queue.Queue()  # the fake tap: frames the kernel hands us, frames we write
    why = []
    t = threading.Thread(target=lambda: why.append(l2.forward(tap_out.get, tap_in.put, ours)), daemon=True)
    t.start()
    frames = [b"\x01", bytes(range(256)) * 5 + b"x" * 214, b"\xff" * (1500 + 14)]
    for f in frames:
        tap_out.put(f)
    for f in frames:
        n, = struct.unpack("!H", l2._recv(peer, 2))
        assert l2._recv(peer, n) == f
    peer.sendall(b"".join(struct.pack("!H", len(f)) + f for f in frames))
    assert [tap_in.get(timeout=5) for _ in frames] == frames
    peer.close()
    t.join(5)
    assert why and "closed" in why[0]


def test_l2tcp_listener_accepts_only_its_peer():
    import socket
    import threading

    import pytest

    from scripts.scaleout import l2tcp as l2

    port = socket.create_server(("127.0.0.1", 0)).getsockname()[1]
    for peer, ok in (("127.0.0.1", True), ("127.0.0.2", False)):
        got = []

        def accept():
            try:
                got.append(l2.listen(("127.0.0.1", port), peer, wait=1.0))
            except TimeoutError:  # nobody but the wrong caller within the wait
                pass

        t = threading.Thread(target=accept, daemon=True)
        t.start()
        s = l2.connect(("127.0.0.1", port), wait=2.0)
        t.join(3)
        assert bool(got) == ok
        s.close()
        for g in got:
            g.close()
    with pytest.raises(OSError):
        l2.connect(("127.0.0.1", port), wait=0.0)


def test_l2tcp_probe_reports_the_median_round_trip():
    import socket
    import threading

    from scripts.scaleout import l2tcp as l2

    srv = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=l2.echo, args=(srv,), daemon=True).start()
    ms = l2.rtt(srv.getsockname(), n=5, wait=2.0)
    assert 0 < ms < 100


def test_the_brokers_get_the_exa_clearing_interval_from_the_stage_env(tmp_path):
    """EXA_INTERVAL_S is interpolated into every broker's environment (empty when the stage leaves it unset), so
    an EXA-I row cannot silently run as EXA-epoch."""
    assert "EXA_INTERVAL_S" in gt.PASS_ENV
    svcs = yaml.safe_load((_gen(tmp_path, 1, 2) / "docker-compose.yaml").read_text())["services"]
    for n, s in svcs.items():
        if s["labels"]["nps.role"] == "broker":
            assert s["environment"]["EXA_INTERVAL_S"] == "${EXA_INTERVAL_S:-}", n
