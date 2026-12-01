"""Cross-domain information metric (12-PLAN section 13 package 2): what crosses domain boundaries at run time.

Every broker writes ``traffic-<domain>.csv`` in the run directory: one row per HTTP message it sends or answers
(request and reply), with the epoch, the sender and receiver domains, the message kind (path), the plane (control,
or data for a worker-to-worker stage hand-off reported by the sending worker), the serialized payload bytes and the
top-level and leaf field counts. ``analyze_v2.traffic_summary`` reduces a run to per-epoch counts;
``gates.g_traffic`` checks the wire against the epoch log.
"""

from __future__ import annotations

import asyncio
import csv
import json

import httpx
import pytest

from src.market.ablation import Flags
from src.measurement import traffic
from tests.federation_http import URL, Fed, drive, offered


@pytest.fixture(autouse=True)
def _current_loop_after():
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


def _rows(run_dir):
    out = []
    for p in sorted(run_dir.glob("traffic-*.csv")):
        with p.open(newline="") as f:
            out += list(csv.DictReader(f))
    return out


def test_field_counts():
    assert traffic.count_fields({"a": 1, "b": {"c": [1, 2], "d": "x"}, "e": []}) == (3, 4)
    assert traffic.count_fields([1, {"a": None}]) == (2, 2)
    assert traffic.count_fields("x") == (1, 1)
    assert traffic.measure(b"") == [0, 0, 0]
    assert traffic.measure(b'{"a": [1, 2]}') == [13, 1, 2]


def test_log_writes_request_and_reply_rows(tmp_path):
    async def go():
        def app(request):
            return httpx.Response(200, json={"ok": True, "n": [1, 2, 3]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(app))
        r = await client.post("http://c/v2/reserve", json={"req_id": "r1", "tag": 7, "block": "C/all"})
        return r

    r = asyncio.run(go())
    log = traffic.TrafficLog(tmp_path, "E1", "posted", epoch_of=lambda t: 3, now=lambda: 6.5)
    log.observe(r, "E1", "C")
    log.close()
    rows = _rows(tmp_path)
    assert [x["dir"] for x in rows] == ["req", "resp"]
    req, resp = rows
    assert set(req) == set(traffic.COLUMNS)
    assert (req["sender"], req["receiver"], resp["sender"], resp["receiver"]) == ("E1", "C", "C", "E1")
    assert req["kind"] == resp["kind"] == "/v2/reserve" and req["plane"] == "control"
    assert int(req["bytes"]) == len(r.request.content) and int(resp["bytes"]) == len(r.content)
    assert (req["fields_top"], req["fields_leaf"]) == ("3", "3") and (resp["fields_top"], resp["fields_leaf"]) == ("2", "4")
    assert req["epoch"] == "3" and req["tag"] == "7" and req["req_id"] == "r1" and req["arm"] == "posted"


def test_dep_exports_reserves_and_data_plane_measured(tmp_path):
    async def go():
        fed = Fed(tmp_path)
        await fed.start()
        for k in range(3):
            await fed.tick(k)
        fed.clock.t += 0.1
        out = await fed.submit(offered("r1", template="cqi_chain"))  # cloud-bound
        await fed.drain()
        await fed.close()
        return fed, out

    fed, out = asyncio.run(go())
    assert out["decision"]["route_id"].endswith("/cb")
    rows = _rows(tmp_path)
    assert {p.name for p in tmp_path.glob("traffic-*.csv")} == {f"traffic-{d}.csv" for d in URL}
    exports = [x for x in rows if x["kind"] == "/v2/export" and x["dir"] == "req"]
    for d in URL:  # one Export per peer per epoch, sent and measured by its sender
        for k in range(3):
            got = sorted(x["receiver"] for x in exports if x["sender"] == d and x["tag"] == str(k))
            assert got == sorted(p for p in URL if p != d), (d, k)
    sent = {(m["domain_id"], m["epoch"]): m for m in fed.router.calls(None, "/v2/export")}
    for x in exports:
        assert int(x["fields_top"]) == len(sent[(x["sender"], int(x["tag"]))]) and int(x["bytes"]) > 0
    # the two-phase reservation of the cloud-bound route crosses E1 -> C (the Reserve names the request, the
    # Commit its hold)
    assert any(x["kind"] == "/v2/reserve" and x["sender"] == "E1" and x["receiver"] == "C" and x["req_id"] == "r1"
               for x in rows)
    assert any(x["kind"] == "/v2/commit" and x["sender"] == "E1" and x["receiver"] == "C" for x in rows)
    # direct data plane: the edge stage's worker hands its output to the cloud stage's worker (kind=data)
    data = [x for x in rows if x["plane"] == "data"]
    assert any(x["sender"] == "E1" and x["receiver"] == "C" and x["req_id"] == "r1" and x["dir"] == "req"
               and int(x["bytes"]) > 0 for x in data)
    assert all(x["kind"] == "/execute" for x in data)
    # worker reports and generator submits are inbound rows at the receiving broker, inside its domain
    assert any(x["kind"] == "/result" and x["sender"] == "C" and x["receiver"] == "C" for x in rows)
    assert any(x["kind"] == "/v2/submit" and x["receiver"] == "E1" and x["req_id"] == "r1" for x in rows)


def test_no_run_dir_writes_nothing(tmp_path):
    async def go():
        fed = Fed(None)
        await fed.start()
        await fed.tick(0)
        await fed.close()

    asyncio.run(go())
    assert not list(tmp_path.iterdir())


def test_cbba_rounds_on_the_wire_match_logged_messages(tmp_path):
    from scripts.replay.gates import g_traffic

    asyncio.run(drive(Fed(tmp_path, flags=Flags(allocator="cbba")), epochs=3, per_epoch=3, seed=2))
    rows = _rows(tmp_path)
    rounds = [x for x in rows if x["kind"] == "/cbba/round" and x["dir"] == "req"]
    assert rounds and {x["sender"] for x in rounds} == {"E1", "E2"}
    assert all(x["key"] for x in rounds)
    g = g_traffic(tmp_path)
    assert g["failures"] == [] and g["checks"] > 0


def test_gate_flags_a_missing_export_row(tmp_path):
    from scripts.replay.gates import g_traffic

    async def go():
        fed = Fed(tmp_path, workers=())
        await fed.start()
        for k in range(2):
            await fed.tick(k)
        # teardown: every broker ticks epoch 2 while E1 is already stopping (pushes to it fail), then E1 ticks once
        # more after its peers stopped; the run's last common tick and the ticks after it race the shutdown
        fed.router.down |= {"e1"}
        await fed.tick(2)
        fed.router.down |= {"e2", "c"}
        fed.clock.t += 2.0
        await fed.brokers["E1"].epoch_tick(3)
        await fed.close()

    asyncio.run(go())
    assert g_traffic(tmp_path)["failures"] == []
    p = tmp_path / "traffic-E2.csv"
    lines = p.read_text().splitlines()
    tag = lines[0].split(",").index("tag")  # epoch 1: inside the checked span (the first and last common ticks are not)
    drop = next(i for i, ln in enumerate(lines)
                if "/v2/export" in ln and ",req," in ln and ln.split(",")[tag] == "1")
    p.write_text("\n".join(lines[:drop] + lines[drop + 1:]) + "\n")
    assert g_traffic(tmp_path)["failures"]


def test_central_arm_reports_dispatch_and_requests_cross_to_the_centre(tmp_path):
    from tests.test_b1_v2 import _direct, _drained, _offer, _post, _run

    b, router, client, workers, seen = _direct(tmp_path)
    b._watch_traffic()

    async def go():
        await _post(client, "/v2/submit", _offer(1, origin="E2"))
        await _drained(b)

    _run(go())
    b._traffic_log.close()
    rows = _rows(tmp_path)
    assert {p.name for p in tmp_path.glob("traffic-*.csv")} == {"traffic-E1.csv"}
    # the centre is its own endpoint "E1:centre" (hosted on vm1, E1's VM; CENTRE_DOMAIN picks the view)
    assert any(x["kind"] == "/v2/submit" and x["sender"] == "E2" and x["receiver"] == "E1:centre" and x["dir"] == "req"
               for x in rows)
    # the route plan goes from the centre to the source stage's worker on E2's VM, the reports come back
    assert any(x["kind"] == "/execute" and x["plane"] == "control" and x["sender"] == "E1:centre"
               and x["receiver"] == "E2" for x in rows)
    reports = [x for x in rows if x["kind"] == "/result" and x["dir"] == "req"]
    assert reports and all(x["receiver"] == "E1:centre" and x["sender"] in ("E1", "E2", "C") for x in reports)
    assert all(x["arm"] == "b1_v2" for x in rows)
    # the centre made the plan: no report carries it back
    plan_bytes = min(len(json.dumps(b["route_plan"])) for _, _, path, b in seen if path == "/execute")
    assert all(not b.get("route_plan") for _, _, path, b in seen if path == "/result")
    assert max(int(x["bytes"]) for x in reports) < plan_bytes


def _gen(run_dir, t0=10.0, warmup=0.0, epoch_t0=10.0, epoch_s=1.0):
    (run_dir / "gen-E1.json").write_text(json.dumps({"t0": t0, "warmup": warmup, "epoch_t0": epoch_t0,
                                                     "epoch_s": epoch_s}))


def test_traffic_summary_per_epoch_and_per_arm(tmp_path):
    from scripts.analyze_v2 import traffic_summary

    (tmp_path / "manifest.json").write_text(json.dumps({"arm": "DEP"}))
    _gen(tmp_path)
    log = traffic.TrafficLog(tmp_path, "E1", "posted", epoch_of=lambda t: int(t), now=lambda: 0.0)

    def row(epoch, s, r, kind, b, plane="control", key="", direction="req"):
        log._write({"t": 0.0, "epoch": epoch, "tag": "", "arm": "posted", "sender": s, "receiver": r, "kind": kind,
                    "plane": plane, "dir": direction, "bytes": b, "fields_top": 1, "fields_leaf": 2, "req_id": "",
                    "key": key})

    row(0, "E1", "C", "/v2/export", 100)
    row(0, "E1", "E2", "/v2/export", 100)
    row(0, "C", "E1", "/v2/export", 10, direction="resp")
    row(0, "E1", "E1", "/v2/submit", 50)  # intra-domain: not counted as crossing
    row(0, "E1", "C", "/v2/reserve", 40)
    row(0, "E1", "C", "/v2/commit", 40)
    row(0, "E1", "C", "/execute", 500, plane="data")
    row(0, "E1", "C", "/health", 0)  # an RTT probe: out of the headline (every arm could probe), in the *_all
    row(0, "C", "E1", "/health", 105, direction="resp")
    row(1, "E1", "C", "/v2/export", 100)
    log.close()
    s = traffic_summary(tmp_path)
    e0, e1 = s["epochs"]
    assert e0 == {"arm": "DEP", "epoch": 0, "messages": 4, "bytes": 290, "fields_leaf": 10, "fields_top": 5,
                  "rounds": 0, "data_messages": 1, "data_bytes": 500, "control_messages_in_domain": 5,
                  "messages_all": 5, "bytes_all": 395}
    assert e1["messages"] == 1 and e1["rounds"] == 0 and e1["bytes"] == 100
    a = s["arms"]["DEP"]
    assert a["epochs"] == 2 and a["messages_mean"] == 2.5 and a["messages_median"] == 2.5
    assert a["bytes_mean"] == 195.0 and a["rounds_mean"] == 0.0  # DEP runs no consensus: reserve/commit are no rounds
    assert traffic_summary(tmp_path, k0=1)["arms"]["DEP"]["epochs"] == 1
    # per kind, crossing domains, per epoch (requests counted, request and reply bytes summed)
    assert a["by_kind"]["control /v2/export"] == {"messages": 1.5, "bytes": 155.0}
    assert a["by_kind"]["data /execute"] == {"messages": 0.5, "bytes": 250.0}
    assert "control /v2/submit" not in a["by_kind"]
    assert a["by_kind"]["control /health"] == {"messages": 0.5, "bytes": 52.5}
    assert traffic_summary(tmp_path, exclude_kinds=())["epochs"][0]["messages"] == 5


def test_traffic_summary_rounds_are_the_logged_consensus_rounds(tmp_path):
    """``rounds`` per epoch is the consensus round count each agent logs (CBBA ``control.rounds``, HBA
    ``control.cbra_steps``), never the count of distinct decision exchanges on the wire (reserve, alive, commit, the
    hormone round and task posts are no consensus rounds)."""
    from scripts.analyze_v2 import traffic_summary
    from src.measurement.epoch_log import EpochLog, EpochRecord

    _gen(tmp_path)
    for arm, field_ in (("cbba", "rounds"), ("hba", "cbra_steps")):
        d = tmp_path / arm
        d.mkdir()
        _gen(d)
        for dom in ("E1", "E2"):
            for k, n in ((0, 3), (1, 0)):
                EpochLog(d, dom).write(EpochRecord("R", dom, k, 0.0, control={"arm": arm, field_: n}))
        log = traffic.TrafficLog(d, "E1", arm, epoch_of=lambda t: int(t), now=lambda: 0.0)
        for kind, key in (("/cbba/round", "1"), ("/hba/round", "h"), ("/v2/reserve", "a"), ("/v2/alive", "a"),
                          ("/v2/commit", "a"), ("/v2/bids", "t")):
            log._write({"t": 0.0, "epoch": 0, "tag": "", "arm": arm, "sender": "E1", "receiver": "E2", "kind": kind,
                        "plane": "control", "dir": "req", "bytes": 1, "fields_top": 1, "fields_leaf": 1,
                        "req_id": "", "key": key})
        log.close()
        s = traffic_summary(d)
        assert [e["rounds"] for e in s["epochs"]] == [3, 0], arm
        assert s["arms"][arm]["rounds_mean"] == 1.5


def test_traffic_summary_k0_from_the_warmup(tmp_path):
    from scripts.analyze_v2 import traffic_summary

    log = traffic.TrafficLog(tmp_path, "E1", "posted", epoch_of=lambda t: int(t), now=lambda: 0.0)
    for k in range(6):
        log._write({"t": 0.0, "epoch": k, "tag": "", "arm": "posted", "sender": "E1", "receiver": "C",
                    "kind": "/v2/export", "plane": "control", "dir": "req", "bytes": 1, "fields_top": 1,
                    "fields_leaf": 1, "req_id": "", "key": ""})
    log.close()
    with pytest.raises(ValueError, match="warm-up"):  # no k0 and no generator record: never silently all epochs
        traffic_summary(tmp_path)
    _gen(tmp_path, t0=12.0, warmup=2.0, epoch_t0=10.0, epoch_s=1.0)  # measurement from t = 14: epoch 4
    assert [e["epoch"] for e in traffic_summary(tmp_path)["epochs"]] == [4, 5]


def test_centre_domain_view_from_flags(tmp_path):
    from scripts.analyze_v2 import traffic_summary

    _gen(tmp_path)
    log = traffic.TrafficLog(tmp_path, "E1", "b1_v2", epoch_of=lambda t: 0, now=lambda: 0.0)
    for s_, r in (("E1", "E1:centre"), ("E2", "E1:centre")):
        log._write({"t": 0.0, "epoch": 0, "tag": "", "arm": "b1_v2", "sender": s_, "receiver": r,
                    "kind": "/result", "plane": "control", "dir": "req", "bytes": 10, "fields_top": 1,
                    "fields_leaf": 1, "req_id": "", "key": ""})
    log.close()
    assert traffic_summary(tmp_path)["epochs"][0]["messages"] == 2  # default: the centre is a third party
    (tmp_path / "flags.json").write_text(json.dumps({"CENTRE_DOMAIN": "host"}))
    assert traffic_summary(tmp_path)["epochs"][0]["messages"] == 1  # host view: E1's own report stays inside E1
    assert Flags().centre_domain == "third_party" and Flags().record()["CENTRE_DOMAIN"] == "third_party"
    with pytest.raises(ValueError):
        Flags(centre_domain="nowhere")


def test_reports_carry_the_plan_only_where_the_host_lacks_it(tmp_path):
    """A worker's stage report never carries a route plan its broker holds: the origin built it, a peer host asks
    for it once per pipeline (``need_plan``), so report bytes do not grow with the plan."""
    async def go():
        fed = Fed(tmp_path)
        await fed.start()
        await fed.tick(0)
        for i in range(3):
            fed.clock.t += 0.1
            await fed.submit(offered(f"r{i}", template="cqi_chain", origin="E2" if i % 2 else "E1"))
        await fed.drain()
        await fed.close()
        return fed

    fed = asyncio.run(go())
    plan_bytes = min(len(json.dumps(b["route_plan"])) for b in fed.router.calls(None, "/execute"))
    carried = {}
    for host, method, path, body in fed.router.log:
        if path == "/result" and body.get("route_plan"):
            carried.setdefault((host, body["pipeline_id"]), 0)
            carried[(host, body["pipeline_id"])] += 1
    origin = {"r0": "e1", "r1": "e2", "r2": "e1"}
    assert carried and all(n == 1 and host != origin[pid] for (host, pid), n in carried.items())
    assert all(fed.brokers[d].completed[r]["success"] for r, d in (("r0", "E1"), ("r1", "E2"), ("r2", "E1")))
    planless = [x for x in _rows(tmp_path) if x["kind"] == "/result" and x["dir"] == "req"]
    assert max(int(x["bytes"]) for x in planless if int(x["bytes"]) < plan_bytes)  # plan-free reports exist
    small = sum(int(x["bytes"]) < plan_bytes for x in planless)
    assert small == len(planless) - sum(carried.values())


def test_a_delivered_report_is_not_resent_for_a_non_json_reply():
    """The worker reads the broker's reply (``need_plan``) only after delivery: a reply that is not JSON must not
    make it send the stage report a second time."""
    from src.worker.worker import StageResult, Worker, WorkerConfig

    calls = []

    def app(request):
        calls.append(request.headers.get("x-nps-forwarded"))
        return httpx.Response(200, content=b"ok")

    w = Worker(WorkerConfig(node_id="w", domain_id="d1", slice_id="s", capacity=1.0, broker_url="http://b"))

    async def go():
        w._http_client = httpx.AsyncClient(transport=httpx.MockTransport(app))
        return await w._report_result(StageResult("p", "s1", "w", 0.0, 1.0, 1.0), headers={"x-nps-forwarded": "[]"})

    assert asyncio.run(go()) is None and calls == ["[]"]


def test_a_push_that_times_out_unreplied_leaves_its_request_row(tmp_path):
    """E-S DEP K2M7 Delta 2 seed 105: C1's epoch-227 Export to E5 was sent but drew no reply within the Delta/4 push
    timeout, so it left no row and failed G-traffic as a push never sent. A read timeout means the request went out
    whole: its row is written, with no reply row. A connect error sent nothing and leaves no row."""
    async def go(exc):
        fed = Fed(tmp_path)
        b = fed.brokers["E1"]

        def app(request):
            raise exc("no reply", request=request)

        b.client = httpx.AsyncClient(transport=httpx.MockTransport(app))
        await b._push_export(URL["C"], {"domain_id": "E1", "epoch": 4})
        await fed.close()

    asyncio.run(go(httpx.ReadTimeout))
    rows = _rows(tmp_path)
    assert [(x["sender"], x["receiver"], x["kind"], x["dir"], x["tag"]) for x in rows] == [
        ("E1", "C", "/v2/export", "req", "4")]
    assert int(rows[0]["bytes"]) > 0
    for p in tmp_path.glob("traffic-*.csv"):
        p.unlink()
    asyncio.run(go(httpx.ConnectError))
    assert _rows(tmp_path) == []
