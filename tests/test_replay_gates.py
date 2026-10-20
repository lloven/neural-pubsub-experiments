"""V15 gate checks over a run directory: V-5 (zero exposure loss in single-template epochs) and V-7 (every stage
reports the backend its class requires, every model stage the sha256 that models.yaml pins for its type)."""

import csv
from collections import Counter
import dataclasses
from pathlib import Path

from scripts.replay import gates
from scripts.replay.replay import EpochResult
from src.market import routes
from src.measurement.epoch_log import Arrival, EpochLog, EpochRecord

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "deploy" / "local" / "models.yaml"
SHA = "c9303add561e2c50609a996b6c16b9d823209f489433f74c5bd145b80d7f235d"


def _arr(rid, template="cqi_chain", parent=None, stages=None):
    return Arrival(rid, rid, template, "E1", 1.0, 1e6, False, [], parent, None, 0.0, stages)


def _line(tmp, k, arrivals, domain="E1", recipes=None):
    EpochLog(tmp, domain).write(EpochRecord("t", domain, k, 1000.0 + k, arrivals=arrivals,
                                            recipes=recipes or {("E1", "cb"): [Counter({("predict", 1): 1})]}))


def _res(k, w_f, w_p):
    return EpochResult(k, "DEP", w_f, w_p, w_p, w_p, w_p, True)


def test_v5_checks_single_template_epochs_with_one_recipe_per_block(tmp_path):
    _line(tmp_path, 0, [_arr("a"), _arr("b")])  # cqi only, one recipe per block: exposure must be zero
    _line(tmp_path, 1, [_arr("c"), _arr("d", "anomaly_sp")])  # mixed: vacuous
    _line(tmp_path, 2, [_arr("e"), _arr("e.a", parent="e", stages=())])  # a fragment recipe: vacuous
    _line(tmp_path, 3, [_arr("f")])  # cqi only, but an exposure gap
    _line(tmp_path, 4, [_arr("g")], recipes={("E1", "cb"): [Counter({("predict", 1): 1}), Counter({("detect", 1): 1})]})  # two recipes at a block
    got = gates.v5(tmp_path, [_res(0, 2.0, 2.0), _res(1, 2.0, 1.0), _res(2, 2.0, 1.0), _res(3, 1.0, 0.0),
                              _res(4, 3.0, 1.0)])
    assert got["epochs"] == 2 and got["failures"] == ["V-5 epoch 3 exposure 1 > 0 (single template cqi_chain)"]
    # outside the precondition the exposure of single-template epochs is reported, not gated
    assert got["single_template_other_recipes"] == {"epochs": 1, "exposure": 2.0}


def _stages_csv(tmp, rows):
    with (tmp / "stages-E1.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pipeline", "stage", "domain", "vm", "backend", "model_sha256"])
        w.writeheader()
        w.writerows(rows)


def test_v7_per_stage_class(tmp_path):
    dag = routes.TEMPLATES["anomaly_sp"]()
    by = {c: [s.id for s in dag.stages.values() if routes.stage_class(s) == c] for c in ("device", "light", "model")}
    assert all(by.values())  # anomaly_sp has a stage of every class
    _line(tmp_path, 0, [_arr("r1", "anomaly_sp")])
    ok = [{"pipeline": "r1", "stage": by["device"][0], "domain": "E1", "vm": "vm1", "backend": "device",
           "model_sha256": ""},
          {"pipeline": "r1", "stage": by["light"][0], "domain": "E1", "vm": "vm1", "backend": "light",
           "model_sha256": ""},
          {"pipeline": "r1", "stage": by["model"][0], "domain": "E1", "vm": "vm1", "backend": "endpoint",
           "model_sha256": SHA}]
    _stages_csv(tmp_path, ok)
    got = gates.v7(tmp_path, MODELS)
    assert got["failures"] == [] and got["rows"] == {"device": 1, "light": 1, "model": 1}
    bad = [dict(ok[0], backend="sleep"), dict(ok[2], model_sha256="0" * 64), dict(ok[2], backend="sleep")]
    _stages_csv(tmp_path, bad)
    f = gates.v7(tmp_path, MODELS)["failures"]
    assert len(f) == 3 and all(x.startswith("V-7 r1/") for x in f)


def test_v7_reads_fragment_stages_from_their_arrival(tmp_path):
    dag = routes.TEMPLATES["cqi_chain"]()
    last = dag.get_stage("smo_report")
    app = dataclasses.replace(last, id="smo_report_app", metadata=dict(last.metadata))
    _line(tmp_path, 0, [_arr("r1"), _arr("r1.a", parent="r1", stages=(app,))])
    _stages_csv(tmp_path, [{"pipeline": "r1.a", "stage": "smo_report_app", "domain": "C", "vm": "vm3",
                            "backend": "endpoint", "model_sha256": SHA}])
    assert gates.v7(tmp_path, MODELS) == {"failures": [], "rows": {"model": 1}}
