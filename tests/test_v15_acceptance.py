"""V15: the acceptance runs deferred from V5 (12-PLAN V5 ruling 4; 07b:141-143) and the replay LP cross-check.

* 1,000 seeded requests through the in-process federation E1, E2, C: each decided once, every reject carries a
  reason, every decision carries route_id, price_paid, reject_reason and peer_export_age_ms (edge = the route
  id's third field), and zero over-commitment: the replay's V-6 on every epoch, and O_v within C_v at every tick.
* 200 concurrent reservations (the broker's admission threads) with random refusals and failed commits: every
  committed route holds exactly one slot in every block on it and none elsewhere, no block exceeds its tick
  count, and no block holds an uncommitted slot after the hold TTL.
* The replay's W*(P) program against P1's ``node_lp_ip_gap`` (R, lpSolve) on the same instances.
"""

from __future__ import annotations

import asyncio
import json
import random
import shutil
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from src.market.allocators import REJECT_REASONS
from src.broker.domain_broker import route_of
from src.measurement.epoch_log import read_run
from tests.federation_http import ARMS, TPD, URL, Fed, drive, offered

pytestmark = pytest.mark.slow

R_SIM = next((p / "2026-Trilogy-1-RTSE" / "agentic-economy-sim" / "R" / "sim_nodelevel.R"
              for p in Path(__file__).resolve().parents if (p / "2026-Trilogy-1-RTSE").is_dir()), None)


@pytest.fixture(autouse=True)
def _current_loop_after():
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


@pytest.mark.parametrize("arm", ["DEP", "EXA"])
def test_thousand_seeded_requests_in_process(tmp_path, arm):
    from scripts.replay import replay

    fed = Fed(tmp_path, flags=ARMS[arm])
    offered_ = asyncio.run(drive(fed, epochs=50, per_epoch=20, seed=2026, drain_each=False))
    assert len(offered_) == 1000
    recs = read_run(tmp_path)
    lines = [r for r in recs if (r.domain == "exa") == (arm == "EXA")]
    decisions = [d for r in lines for d in r.decisions]
    assert sorted(d.req_id for d in decisions) == sorted(r.req_id for r in offered_)  # each decided once
    admitted = [d for d in decisions if d.route_id]
    assert 0 < len(admitted) < len(decisions)
    for d in decisions:
        if d.route_id is None:
            assert d.reject_reason in REJECT_REASONS, d
        else:
            assert d.reject_reason is None and route_of(d.route_id, fed.brokers["E1"].topology).edge
            assert arm == "EXA" or d.price_paid is not None
        assert isinstance(d.peer_export_age_ms, dict) and set(d.peer_export_age_ms) <= set(URL)
    if arm == "DEP":
        assert all(d.peer_export_age_ms for d in decisions)  # posted decisions read the peers' Exports
    for r in recs:  # O_v within C_v at every tick, every VM
        if r.domain in URL:
            assert all(r.outstanding_s[v] <= r.capacity_s[v] + 1e-9 for v in r.capacity_s), (r.domain, r.epoch)
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert totals["epochs_failed"] == 0, [(r.epoch, r.failures) for r in results if r.failures]  # V-1, V-2, V-6
    assert not any(b.segs or b.domain_host._holds for b in fed.brokers.values())


def test_route_bought_as_one_item_under_200_concurrent_reservations(tmp_path):
    rng = random.Random(7)
    net: dict = defaultdict(Counter)  # block -> req -> committed slots
    lock = threading.Lock()

    async def go():
        fed = Fed(tmp_path, workers=(), cap={"vm1": 6.0, "vm2": 6.0, "vm3": 3.0, "vm4": 3.0})
        for d, b in fed.brokers.items():
            raw = b.domain_host
            reserve, commit, uncommit = raw.reserve, raw.commit, raw.uncommit

            def r(block, req_id, tag, *, _f=reserve, _d=d, **kw):
                time.sleep(rng.random() * 0.002)
                if _d == "C" and rng.random() < 0.25:
                    return None, "capacity"  # a random refusal at the cloud
                return _f(block, req_id, tag, **kw)

            def c(hid, stages, *, _f=commit, _raw=raw):
                time.sleep(rng.random() * 0.002)
                h = _raw._holds.get(hid)
                if h is not None and _raw.domain == "C" and rng.random() < 0.1:
                    return None  # a failed Commit: the route unwinds the hosts already committed
                got = _f(hid, stages)
                if got is not None:
                    with lock:
                        net[h.block][h.req_id] += 1
                return got

            def u(req_id, *, _f=uncommit, _raw=raw):
                with lock:
                    for blk, s in _raw.live.items():
                        if req_id in s:
                            net[blk][req_id] -= 1
                return _f(req_id)

            raw.reserve, raw.commit, raw.uncommit = r, c, u
        await fed.start()
        await fed.tick(0)
        counts = {blk: n for b in fed.brokers.values() for blk, n in b.domain_host.counts.items()}
        reqs = [offered(f"r{i}", template=rng.choice(["cqi_chain", "anomaly_sp", "ran_entangled"]),
                        origin=rng.choice(["E1", "E2"]), value=100.0) for i in range(200)]
        replies = await asyncio.gather(*(fed.submit(q) for q in reqs))
        fed.clock.t += 1.0  # past the 0.5 s hold TTL
        holds = {d: (b.domain_host._expire(), dict(b.domain_host._holds))[1] for d, b in fed.brokers.items()}
        await fed.close()
        return reqs, replies, counts, holds, fed.brokers["E1"].topology

    reqs, replies, counts, holds, topo = asyncio.run(go())
    dec = {r["decision"]["req_id"]: r["decision"] for r in replies}
    admitted = [q for q in dec.values() if q["route_id"]]
    assert len(dec) == 200 and 0 < len(admitted) < 200
    assert any(q["reject_reason"] == "capacity" for q in dec.values())
    for rid, q in dec.items():
        on = set(route_of(q["route_id"], topo).blocks) if q["route_id"] else set()
        for blk in counts:
            assert net[blk][rid] == (1 if blk in on else 0), (rid, blk, q)
    for blk, n in counts.items():
        assert sum(net[blk].values()) <= n, blk  # never above the tick count
    assert holds == {d: {} for d in URL}  # no uncommitted slot outlives the TTL


R_GAP = """
args <- commandArgs(trailingOnly = TRUE)
for (e in parse(file = args[1])) {
  if (is.call(e) && identical(e[[1]], as.name("<-")) && identical(e[[2]], as.name("node_lp_ip_gap"))) eval(e)
}
cases <- jsonlite::fromJSON(args[2], simplifyVector = FALSE)
out <- lapply(cases, function(k) {
  A <- do.call(rbind, lapply(k$A, function(r) as.numeric(unlist(r))))
  g <- node_lp_ip_gap(as.numeric(unlist(k$values)), A, as.numeric(unlist(k$cap)))
  list(lp = g$lp_value, ip = g$ip_value)
})
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, digits = NA), args[3])
"""


def welfare_cases(run_dir) -> list[dict]:
    """Per replayed epoch, the W*(P) program as P1's packing: one task per (request, route) column with the
    request's value; nodes = the blocks (capacity = the logged count) and one node per request (capacity 1, its
    one-route-per-request row). Carries the replay's own LP and IP values (HiGHS)."""
    import numpy as np
    from scipy.optimize import linprog

    from scripts.replay import replay
    from src.market import exact

    cases = []
    for ep in replay.load_epochs(run_dir):
        line = ep.exa
        arrivals = list(line.arrivals) if line else [a for h in ep.hosts.values() for a in h.arrivals]
        ready = set(line.ready) if line and line.ready is not None else set(ep.hosts)
        counts = {b: (n if d in ready else 0) for d, h in ep.hosts.items() for b, n in h.export.items()}
        bids = replay._bids(arrivals)
        cols, blocks, A, ub, c = exact._program(bids, counts)
        if not cols:
            continue
        lp = -linprog(c, A_ub=A, b_ub=ub, bounds=(0, 1), method="highs").fun
        cases.append({"epoch": ep.epoch, "values": (-c).tolist(), "A": A.T.astype(int).tolist(), "cap": ub.tolist(),
                      "py_lp": float(lp), "py_ip": exact.solve_welfare(bids, counts).welfare,
                      "fractional_bids": int(np.sum(A[:len(bids)].sum(axis=1) > 1))})
    return cases


def p1_gap(cases: list[dict], workdir: Path) -> list[dict]:
    src, script = workdir / "cases.json", workdir / "gap.R"
    src.write_text(json.dumps(cases))
    script.write_text(R_GAP)
    out = workdir / "gap.json"
    subprocess.run(["Rscript", str(script), str(R_SIM), str(src), str(out)], check=True, capture_output=True)
    return json.loads(out.read_text())


@pytest.mark.skipif(shutil.which("Rscript") is None or R_SIM is None, reason="Rscript or P1's R source missing")
@pytest.mark.parametrize("arm", ["DEP", "EXA"])
def test_replay_lp_matches_p1_node_lp_ip_gap(tmp_path, arm):
    """The replay's W*(P) program (HiGHS LP and its integral optimum) and P1's ``node_lp_ip_gap`` (lpSolve, the
    same matrix relaxed and binary) agree on every epoch of a driven in-process run, and the gap is zero (TU)."""
    asyncio.run(drive(Fed(tmp_path, flags=ARMS[arm]), epochs=12, per_epoch=12, seed=5, drain_each=False))
    cases = welfare_cases(tmp_path)
    assert len(cases) >= 10 and any(k["fractional_bids"] for k in cases)  # menus with route choice
    got = p1_gap(cases, tmp_path)
    for k, g in zip(cases, got):
        assert g["lp"] == pytest.approx(k["py_lp"], abs=1e-6), k["epoch"]
        assert g["ip"] == pytest.approx(k["py_ip"], abs=1e-6), k["epoch"]
        assert g["lp"] - g["ip"] == pytest.approx(0.0, abs=1e-6), k["epoch"]
