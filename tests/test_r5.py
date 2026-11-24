"""R-5 (11b row 5; 12-PLAN V15 ruling 4): EXA non-vacuity and the misreport certificate.

Per run: the share of EXA epochs with at least one over-bid block (more bids whose menu holds the block than its
count), and a cell-validity flag at a 10% floor (an E-A cell is valid only if at least 10% of its EXA epochs have
an over-bid block). V-3, the misreport certificate (largest gain from a misreport is zero within solver tolerance),
runs on seeded EXA epochs and also on the replay's solves over DEP snapshots, which carry no batching wait.
"""

from __future__ import annotations

import asyncio

import pytest

from scripts.replay import gates
from src.market import exact
from src.market.routes import Route
from src.measurement.epoch_log import Arrival, EpochLog, EpochRecord, MenuEntry
from tests.federation_http import ARMS, Fed, drive

CB = (("E1", "cb"), ("C", "all"))


def _arr(rid, value, agent=None):
    return Arrival(rid, agent or rid, "cqi_chain", "E1", value, 1e6, False, [MenuEntry("cqi_chain/E1/E1/cb", CB)])


def _exa_epoch(tmp, k, arrivals, counts):
    for d in ("E1", "C"):
        EpochLog(tmp, d).write(EpochRecord("t", d, k, 1000.0 + k, export={b: n for b, n in counts.items() if b[0] == d}))
    EpochLog(tmp, "exa").write(EpochRecord("t", "exa", k, 1000.0 + k, arrivals=arrivals, decisions=[],
                                           ready=["E1", "C"]))


def test_over_bid_share_and_cell_floor(tmp_path):
    _exa_epoch(tmp_path, 0, [_arr("a", 1.0), _arr("b", 2.0)], {("E1", "cb"): 1, ("C", "all"): 5})  # over-bid
    _exa_epoch(tmp_path, 1, [_arr("c", 1.0)], {("E1", "cb"): 3, ("C", "all"): 5})
    _exa_epoch(tmp_path, 2, [], {("E1", "cb"): 3, ("C", "all"): 5})
    got = gates.r5(tmp_path)
    assert (got["exa_epochs"], got["over_bid_epochs"]) == (3, 1)
    assert got["share"] == pytest.approx(1 / 3) and got["valid"] is True
    assert gates.r5_cell([{"exa_epochs": 10, "over_bid_epochs": 0}, {"exa_epochs": 10, "over_bid_epochs": 2}]) == {
        "exa_epochs": 20, "over_bid_epochs": 2, "share": 0.1, "valid": True}
    assert gates.r5_cell([{"exa_epochs": 30, "over_bid_epochs": 2}])["valid"] is False
    assert gates.r5_cell([])["valid"] is False  # no EXA epoch: vacuous, not valid


def test_r5_and_v3_count_exa_i_clearings_each_on_its_own_arrivals_and_export(tmp_path):
    """EXA-I: two clearings at tag 0. The tick clearing has room (export 3); the sub clearing has two bids for the one
    unit its export left: over-bid there, not on the pooled tag's host counts (3 units for 3 bids)."""
    for d in ("E1", "C"):
        EpochLog(tmp_path, d).write(EpochRecord("t", d, 0, 1000.0, export={b: 3 for b in CB if b[0] == d}))
    log = EpochLog(tmp_path, "exa")
    log.write(EpochRecord("t", "exa", 0, 1000.0, arrivals=[_arr("a", 1.0)], ready=["E1", "C"], sub=0,
                          export={CB[0]: 3, CB[1]: 3}))
    log.write(EpochRecord("t", "exa", 0, 1000.5, arrivals=[_arr("b", 2.0), _arr("c", 1.0)], ready=["E1", "C"],
                          sub=1, export={CB[0]: 1, CB[1]: 3}))
    got = gates.r5(tmp_path)
    assert (got["exa_epochs"], got["over_bid_epochs"]) == (2, 1) and got["share"] == pytest.approx(0.5)
    assert got["v3"]["exa"]["epochs"] == 2 and got["v3"]["exa"]["failures"] == []


def test_misreport_certificate_is_zero_for_vcg_and_catches_pay_as_bid():
    r = Route("cqi_chain", "E1", "E1", "cb", CB)
    bids = [exact.Bid("a", "A", 3.0, (r,)), exact.Bid("b", "B", 2.0, (r,)), exact.Bid("c", "C", 1.0, (r,)),
            exact.Bid("a2", "A", 0.5, (r,))]
    counts = {CB[0]: 2, CB[1]: 2}
    assert gates.misreport_gain(bids, counts) == pytest.approx(0.0, abs=1e-9)

    def pay_as_bid(bs, cs, alloc):  # first price: shading pays, so a misreport gains
        out = {}
        for b in bs:
            if alloc.routes[b.req_id] is not None:
                out[b.agent_id] = out.get(b.agent_id, 0.0) + b.value
        return out

    assert gates.misreport_gain(bids, counts, pay=pay_as_bid) > 0.1


@pytest.mark.parametrize("arm", ["EXA", "DEP"])
def test_r5_on_an_in_process_run(tmp_path, arm):
    asyncio.run(drive(Fed(tmp_path, flags=ARMS[arm]), epochs=8, per_epoch=8, seed=5, drain_each=False))
    got = gates.r5(tmp_path, n_epochs=6)
    v3 = got["v3"]["exa" if arm == "EXA" else "dep_snapshots"]
    assert v3["epochs"] == 6 and v3["max_gain"] <= 1e-6 and v3["failures"] == []
    if arm == "EXA":
        assert got["exa_epochs"] >= 8 and 0 <= got["share"] <= 1
    else:
        assert got["exa_epochs"] == 0 and got["valid"] is False and got["v3"]["exa"]["epochs"] == 0
