"""SL, the stage-level arm (15 row V10s, M-8, section 3.3; 07b SL arm; 13 I-4, I-8).

A labelled ablation outside P1's proved region: each stage is bought separately
at its domain's posted price for its stage type (v1's marginal-bid pricing,
``market.compute_clearing_prices``, over the stage types of the ACTIVE pipelines
with demand from the real arrivals), under the same per-VM thread-seconds
capacity, sovereignty caps and deadline rule as B1-v2 and the market arms. It
logs ``stage_type_posted_price`` and never a clearing-price field, and every run
record says ``outside_proved_region: true``. No existence or clearing claim.
"""

from __future__ import annotations

import csv
import json

import pytest

from src.market.export import stage_key
from src.market.routes import TEMPLATES, stage_class, tier_segments
from tests.b1_fixture import EPOCH_S, P_STAR, RTT, TOPO, TPD, placer, request
from tests.test_b1_v2 import _broker, _vm
from tests.test_runner_manifest import _run, quiet_run  # noqa: F401  (fixture)


def _model_types(*names):
    return {s.stage_type for n in names for s in TEMPLATES[n]().stages.values() if stage_class(s) == "model"}


def _keys_of(st):
    return {stage_key(s, TPD) for f in TEMPLATES.values() for s in f().stages.values()
            if s.stage_type == st and stage_class(s) == "model"}


def _no_clearing(obj):
    if isinstance(obj, dict):
        return all("clearing" not in str(k) and _no_clearing(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_no_clearing(v) for v in obj)
    return True


def test_stage_types_come_from_active_pipelines():
    # v1's broker read a never-assigned ``_pipelines`` and always fell back to the default set.
    from src.broker.models import PipelineState
    from src.broker.neural_broker import BrokerConfig, NeuralBroker
    b = NeuralBroker(BrokerConfig(domain_id="E1", broker_id="b", placement_mode="market"))
    dag = TEMPLATES["cqi_chain"]()
    b._active_pipelines["p"] = PipelineState(pipeline_id="p", pipeline_type="cqi_chain", dag=dag, placement={})
    assert b._known_stage_types() == {s.stage_type for s in dag.stages.values()}

    # The SL placer prices exactly the active pipelines' model stage types plus the arrival's.
    p = placer("sl")
    assert p.place("a", TEMPLATES["anomaly_sp"](), request())[1] is None
    assert set(p.posted["E1"]) == _model_types("anomaly_sp")
    assert p.place("c", TEMPLATES["cqi_chain"](), request())[1] is None
    assert set(p.posted["C"]) == _model_types("anomaly_sp", "cqi_chain")
    p.release("a")
    p.release("c")
    assert p.place("e", TEMPLATES["ran_entangled"](), request())[1] is None
    assert set(p.posted["E2"]) == _model_types("ran_entangled")


def test_sl_buys_stages_separately():
    tbl = {vm: {k: 0.05 for st in _model_types(*TEMPLATES) for k in _keys_of(st)} for vm in P_STAR}
    for k in _keys_of("feature_extract"):
        tbl["vm1"][k] = 0.5
    for k in _keys_of("predict"):
        tbl["vm2"][k] = 0.5
    for k in _keys_of("aggregate"):
        tbl["vm4"][k] = 0.15
    from src.broker.b1_v2 import CentralisedPlacer
    p = CentralisedPlacer(TOPO, P_STAR, EPOCH_S, tbl, RTT, TPD, mode="sl")
    dag = TEMPLATES["cqi_chain"]()
    plan, why = p.place("x", dag, request(origin="E1"))
    assert why is None
    by_type = {}
    for s in tier_segments(dag)["edge"]:
        by_type.setdefault(dag.get_stage(s).stage_type, set()).add(plan[s])
    # Each stage goes where its own type is cheap, hand-off included (E1-E2 RTT 0.04 s).
    assert by_type == {"preprocess": {"vm1"}, "feature_extract": {"vm2"}, "predict": {"vm1"}}
    # Posted prices are the marginal bid per (domain, stage type): service seconds at u = 0.
    assert p.posted["E1"]["feature_extract"] == pytest.approx(0.5)
    assert p.posted["E2"]["feature_extract"] == pytest.approx(0.05)
    # Demand from real arrivals: one aggregate in demand -> the cheaper cloud VM's bid;
    # two (x still active) -> the second VM's, the marginal one.
    assert p.posted["C"]["aggregate"] == pytest.approx(0.05)
    assert p.place("y", TEMPLATES["cqi_chain"](), request(origin="E1"))[1] is None
    assert p.posted["C"]["aggregate"] == pytest.approx(0.15)
    # Congestion raises a domain's price: bids are service seconds / (1 - O_v / C_v).
    u = p.outstanding("vm2") / p.capacity["vm2"]
    assert u > 0
    p.place("z", TEMPLATES["cqi_chain"](), request(origin="E1"))
    assert p.posted["E2"]["feature_extract"] == pytest.approx(0.05 / (1 - u))


def test_sl_uses_same_capacity_caps_and_deadlines():
    p = placer("sl")
    dag = TEMPLATES["cqi_chain"]()
    edge = tier_segments(dag)["edge"]
    plan, why = p.place("s1", dag, request(origin="E2", sovereign=True))
    assert why is None and {plan[s] for s in edge} == {"vm2"}
    before = {vm: p.outstanding(vm) for vm in P_STAR}
    assert p.place("d1", dag, request(deadline_ms=1.0)) == (None, "deadline")
    assert {vm: p.outstanding(vm) for vm in P_STAR} == before
    reasons = []
    for i in range(500):
        plan, why = p.place(f"c{i}", dag, request(origin=("E1", "E2")[i % 2]))
        assert all(p.outstanding(vm) <= P_STAR[vm] * EPOCH_S + 1e-9 for vm in P_STAR)
        reasons += [why] if why else []
    assert reasons and set(reasons) == {"capacity"}
    # GOV0 lifts the cap here too.
    q = placer("sl", gov0=True, scale={"vm2": 10.0})
    plan, why = q.place("g", dag, request(origin="E2", sovereign=True))
    assert why is None and {plan[s] for s in edge} != {"vm2"}


def test_sl_arm_labelled_outside_region(quiet_run, tmp_path):  # noqa: F811
    from scripts import multi_vm_runner as m
    assert m.CONFIG_MAP["SL"] == {"placement": "sl", "governance": "all", "oracle_mode": True, "arm": "SL"}
    results, _ = quiet_run
    _run(run_id="r-sl", arm="SL")
    _run(run_id="r-dep", arm="DEP")
    sl = next((results / "v2").glob("r-sl*"))
    assert "outside-region" in sl.name
    for f in ("manifest.json", "flags.json"):
        assert json.loads((sl / f).read_text())["outside_proved_region"] is True
        assert json.loads((results / "v2" / "r-dep" / f).read_text())["outside_proved_region"] is False

    # Broker: every pipeline record and every CSV row carries the label.
    b, c = _broker(placer("sl"))
    assert c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}}).status_code == 200
    rec = [r for t in b._metrics._traces.values() for r in t.timestamps if r.event == "placement_complete"]
    assert rec and all(r.metadata["outside_proved_region"] is True for r in rec)
    out = tmp_path / "m.csv"
    assert c.post("/metrics/export", json={"path": str(out)}).status_code == 200
    rows = list(csv.DictReader(out.open()))
    assert rows and all(r["outside_proved_region"] == "True" for r in rows)


def test_sl_logs_no_clearing_price_field(tmp_path):
    b, c = _broker(placer("sl"))
    assert c.post("/publish", json={"pipeline_type": "cqi_chain", "config": {}}).status_code == 200
    meta = [r.metadata for t in b._metrics._traces.values() for r in t.timestamps if r.event == "placement_complete"]
    assert meta and all(set(m["stage_type_posted_price"]) == {"E1", "E2", "C"} for m in meta)
    assert all(_no_clearing(m) for m in meta)
    out = tmp_path / "m.csv"
    c.post("/metrics/export", json={"path": str(out)})
    assert "clearing" not in out.read_text().splitlines()[0]
