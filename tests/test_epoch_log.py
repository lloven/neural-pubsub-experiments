"""V4: epoch-log schema (07b:163) and the Export message carry the epoch index; JSONL roundtrip."""

import json
from collections import Counter

import pytest

from src.measurement import epoch_log as el


def _record(epoch=7):
    return el.EpochRecord(
        run_id="r1", domain="C", epoch=epoch, t_tick=1000.0 + 2 * (epoch or 0), epoch_s=2.0,
        capacity_s={"vm3": 8.0, "vm4": 8.0}, outstanding_s={"vm3": 1.5, "vm4": 0.0},
        residuals_s={"vm3": 6.5, "vm4": 8.0},
        service_s={"vm3": {("aggregate", 52): 0.052}, "vm4": {("aggregate", 52): 0.068}},
        recipes={("C", "all"): [Counter({("aggregate", 52): 1, ("report", 26): 1})]},
        export={("C", "all"): 97}, full={("C", "all"): 112}, prices={("C", "all"): 0.31},
        used={("C", "all"): 9}, export_exact={("C", "all"): False},
        rtt_min_ms={"E1": 11.0}, rtt_ewma_ms={"E1": 14.5}, peer_export_age_ms={"E1": 120.0},
        arrivals=[el.Arrival(req_id="q1", agent_id="q1", template="cqi_chain", origin="E1", value=1.4,
                             deadline_ms=900.0, sovereign=False,
                             menu=[el.MenuEntry("cqi_chain/E1/E1/cb", (("E1", "cb"), ("C", "all")))])],
        decisions=[el.Decision(req_id="q1", route_id="cqi_chain/E1/E1/cb", price_paid=0.62, vcg_payment=None,
                               reject_reason=None, stage_vms={"nrt_aggregate": "vm3"})],
        releases=[{"req_id": "q0", "stage_id": "ric_validate", "kind": "revoke"}],
        loadavg=(0.5, 0.4, 0.3), weights=(0.55, 0.45),
    )


def test_every_record_carries_epoch_index(tmp_path):
    log = el.EpochLog(tmp_path / "r1", "C")
    for k in (0, 1, 2):
        log.write(_record(k))
    lines = (tmp_path / "r1" / "epochs-C.jsonl").read_text().splitlines()
    assert [json.loads(x)["epoch"] for x in lines] == [0, 1, 2]
    with pytest.raises(TypeError):
        el.EpochRecord(run_id="r1", domain="C", t_tick=0.0)  # epoch has no default
    with pytest.raises(ValueError):
        log.write(_record(epoch=None))
    msg = el.export_message("E1", 7, 1014.0, counts={("E1", "cb"): 3}, prices={("E1", "cb"): 0.2},
                            rtt_min_ms={"C": 11.0})
    assert msg["epoch"] == 7 and msg["domain_id"] == "E1"
    assert msg["blocks"] == {"E1/cb": {"count": 3, "price": 0.2, "reserve": None}}  # only what a receiver reads
    assert set(msg) == {"domain_id", "epoch", "t_sent", "blocks", "rtt_min_ms"}


def test_log_roundtrip_has_replay_fields(tmp_path):
    log = el.EpochLog(tmp_path / "r1", "C")
    rec = _record()
    log.write(rec)
    (back,) = el.read_epochs(tmp_path / "r1" / "epochs-C.jsonl")
    assert back == rec
    # W*(P): logged counts per block and each arrival's value and menu of block tuples.
    assert back.export[("C", "all")] == 97
    assert back.arrivals[0].menu[0].blocks == (("E1", "cb"), ("C", "all"))
    # W*(F): residuals, per-VM service times and block recipes keyed by (stage_type, n_tokens).
    assert back.service_s["vm4"][("aggregate", 52)] == 0.068
    assert back.recipes[("C", "all")][0][("report", 26)] == 1
    # Posted welfare and the ledger: prices, decisions (admissions), O_v.
    assert back.prices[("C", "all")] == 0.31 and back.outstanding_s["vm3"] == 1.5
    assert back.decisions[0].stage_vms == {"nrt_aggregate": "vm3"}
    # R-4 price inputs and the per-epoch exact/fallback flag of cloud_count.
    assert back.used[("C", "all")] == 9 and back.export_exact[("C", "all")] is False
    assert set(el.REPLAY_FIELDS) <= set(json.loads((tmp_path / "r1" / "epochs-C.jsonl").read_text()))


def test_read_all_domains_sorted_by_epoch(tmp_path):
    for d in ("E1", "C"):
        log = el.EpochLog(tmp_path / "r1", d)
        for k in (1, 0):
            r = _record(k)
            log.write(el.dataclasses.replace(r, domain=d))
    recs = el.read_run(tmp_path / "r1")
    assert [(r.epoch, r.domain) for r in recs] == [(0, "C"), (0, "E1"), (1, "C"), (1, "E1")]


def test_exa_schema_fields_roundtrip(tmp_path):
    """Ruling V6 (1), (3), (4): optional solver fields, agent-level VCG, both deadlines; old lines still read."""
    rec = el.dataclasses.replace(
        _record(), domain="exa", integral=False, solver="milp", ready=["C", "E1"], t_clear=1014.3,
        vcg_payments={"agentA": 0.7},
        arrivals=[el.dataclasses.replace(_record().arrivals[0], deadline_orig_ms=1200.0)])
    log = el.EpochLog(tmp_path / "r1", "exa")
    log.write(rec)
    (back,) = el.read_epochs(tmp_path / "r1" / "epochs-exa.jsonl")
    assert back == rec and back.vcg_payments == {"agentA": 0.7} and back.arrivals[0].deadline_orig_ms == 1200.0
    old = el.to_json(_record())
    for k in ("integral", "solver", "ready", "t_clear", "vcg_payments"):
        old.pop(k)
    for a in old["arrivals"]:
        a.pop("deadline_orig_ms")
    back = el.from_json(old)
    assert back.integral is None and back.solver is None and back.ready is None and back.t_clear is None
    assert back.vcg_payments == {} and back.arrivals[0].deadline_orig_ms is None


def test_decision_price_age_and_fragment_stage_list_roundtrip(tmp_path):
    """Rulings after V8 (4), (6): every decision logs price_age_ms; a fragment arrival logs its stage list."""
    from src.pipeline.dag import Stage

    stage = Stage("nrt_aggregate_app", "aggregate", 0.2, 1.0, metadata={"domain": "non-RT-RIC"})
    frag = el.Arrival(req_id="q1.a", agent_id="q1", template="cqi_chain", origin="E1", value=0.3,
                      deadline_ms=110.0, sovereign=False, menu=[el.MenuEntry("cqi_chain/E1/E1/frag", (("C", "all"),))],
                      parent_id="q1", stages=(stage,))
    rec = el.dataclasses.replace(
        _record(), arrivals=[_record().arrivals[0], frag],
        decisions=[el.dataclasses.replace(_record().decisions[0], price_age_ms=312.5)])
    log = el.EpochLog(tmp_path / "r1", "C")
    log.write(rec)
    (back,) = el.read_epochs(tmp_path / "r1" / "epochs-C.jsonl")
    assert back == rec
    assert back.decisions[0].price_age_ms == 312.5
    assert back.arrivals[1].stages == (stage,) and back.arrivals[0].stages is None
    old = el.to_json(_record())  # older lines carry neither field
    old["decisions"][0].pop("price_age_ms")
    old["arrivals"][0].pop("stages")
    back = el.from_json(old)
    assert back.decisions[0].price_age_ms is None and back.arrivals[0].stages is None


def test_run_manifest_records_tokens_per_demand_and_curve_sha256(tmp_path):
    import hashlib

    curve = tmp_path / "vm1.json"
    curve.write_text('{"schema": "x"}')
    m = el.record_run_inference({"run_id": "r1"}, tokens_per_demand=256.0, service_curves={"vm1": curve})
    assert m["tokens_per_demand"] == 256.0
    assert m["service_curve_sha256"] == {"vm1": hashlib.sha256(curve.read_bytes()).hexdigest()}
    el.write_manifest(tmp_path / "run", m)
    assert el.read_manifest(tmp_path / "run") == m
    assert el.read_manifest(tmp_path / "nowhere") == {}


def test_exa_line_carries_its_sub_clearing_index(tmp_path):
    """EXA-I: several exa lines per tag, each with its sub index (0 = the tick clearing) and the counts it cleared
    against; host lines and older exa lines read sub as None."""
    rec = el.dataclasses.replace(_record(), domain="exa", sub=2, export={("C", "all"): 4})
    log = el.EpochLog(tmp_path / "r1", "exa")
    log.write(rec)
    (back,) = el.read_epochs(tmp_path / "r1" / "epochs-exa.jsonl")
    assert back == rec and back.sub == 2 and back.export == {("C", "all"): 4}
    assert _record().sub is None
    old = el.to_json(_record())
    old.pop("sub")
    assert el.from_json(old).sub is None
