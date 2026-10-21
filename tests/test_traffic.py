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
        # teardown: E1 ticks once more after its peers stopped; its pushes fail, outside the common epochs
        fed.router.down |= {"e2", "c"}
        fed.clock.t += 2.0
        await fed.brokers["E1"].epoch_tick(2)
        await fed.close()

    asyncio.run(go())
    assert g_traffic(tmp_path)["failures"] == []
    p = tmp_path / "traffic-E2.csv"
    lines = p.read_text().splitlines()
    drop = next(i for i, ln in enumerate(lines) if "/v2/export" in ln and ",req," in ln)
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
    # the E2 generator's request crosses to the centre on vm1 (E1)
    assert any(x["kind"] == "/v2/submit" and x["sender"] == "E2" and x["receiver"] == "E1" and x["dir"] == "req"
               for x in rows)
    # the route plan goes from the centre to the source stage's worker on E2's VM, the reports come back
    assert any(x["kind"] == "/execute" and x["plane"] == "control" and x["sender"] == "E1" and x["receiver"] == "E2"
               for x in rows)
    assert any(x["kind"] == "/result" and x["sender"] != "E1" and x["receiver"] == "E1" for x in rows)
    assert all(x["arm"] == "b1_v2" for x in rows)


def test_traffic_summary_per_epoch_and_per_arm(tmp_path):
    from scripts.analyze_v2 import traffic_summary

    (tmp_path / "manifest.json").write_text(json.dumps({"arm": "DEP"}))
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
    row(1, "E1", "C", "/v2/export", 100)
    log.close()
    s = traffic_summary(tmp_path)
    e0, e1 = s["epochs"]
    assert e0 == {"arm": "DEP", "epoch": 0, "messages": 4, "bytes": 290, "fields_leaf": 10, "fields_top": 5,
                  "rounds": 2, "data_messages": 1, "data_bytes": 500, "control_messages_all": 5}
    assert e1["messages"] == 1 and e1["rounds"] == 0 and e1["bytes"] == 100
    a = s["arms"]["DEP"]
    assert a["epochs"] == 2 and a["messages_mean"] == 2.5 and a["messages_median"] == 2.5
    assert a["bytes_mean"] == 195.0 and a["rounds_mean"] == 1.0
    assert traffic_summary(tmp_path, k0=1)["arms"]["DEP"]["epochs"] == 1
    # per kind, crossing domains, per epoch (requests counted, request and reply bytes summed)
    assert a["by_kind"]["control /v2/export"] == {"messages": 1.5, "bytes": 155.0}
    assert a["by_kind"]["data /execute"] == {"messages": 0.5, "bytes": 250.0}
    assert "control /v2/submit" not in a["by_kind"]
