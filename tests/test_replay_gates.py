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


def test_v7_fails_a_sampled_response_that_carries_the_pinned_sha(tmp_path):
    """The scale-out's sampled-sleep server reports the pinned sha256; its backend ``sampled`` fails V-7 (real
    inference), so the pin alone never passes a sampled stage."""
    from scripts.scaleout import sampler as sp

    dag = routes.TEMPLATES["cqi_chain"]()
    sid = next(s.id for s in dag.stages.values() if routes.stage_class(s) == "model")
    _line(tmp_path, 0, [_arr("r1")])
    bench = ROOT / "deploy" / "capacity" / "vm1.json"
    model = sp.SampledModel("verdict-small", sp.ServiceSampler.from_bench(bench), SHA)
    model_sleep, sp.time.sleep = sp.time.sleep, lambda s: None
    try:
        reply = model.decide(64, seed=1)
    finally:
        sp.time.sleep = model_sleep
    _stages_csv(tmp_path, [{"pipeline": "r1", "stage": sid, "domain": "E1", "vm": "vm1",
                            "backend": reply["backend"], "model_sha256": reply["model_sha256"]}])
    (f,) = gates.v7(tmp_path, MODELS)["failures"]
    assert "sampled" in f


def test_v7_reads_fragment_stages_from_their_arrival(tmp_path):
    dag = routes.TEMPLATES["cqi_chain"]()
    last = dag.get_stage("smo_report")
    app = dataclasses.replace(last, id="smo_report_app", metadata=dict(last.metadata))
    _line(tmp_path, 0, [_arr("r1"), _arr("r1.a", parent="r1", stages=(app,))])
    _stages_csv(tmp_path, [{"pipeline": "r1.a", "stage": "smo_report_app", "domain": "C", "vm": "vm3",
                            "backend": "endpoint", "model_sha256": SHA}])
    assert gates.v7(tmp_path, MODELS) == {"failures": [], "rows": {"model": 1}}


# ---------------------------------------------------------------- EXA-I clearings


def _exa_i_dir(tmp, *, interval=0.5, subs=(0, 1, 2, 3), took=0.2, skew=0, offered=1000, tags=range(7), **man):
    """Delta 2 from t0 1000, generators from 1000 with 4 s warm-up and 8 s measured: k0 2, measured tags 2..5."""
    import json

    from src.measurement.epoch_log import write_manifest

    write_manifest(tmp, {"epoch_t0": 1000.0, "epoch_s": 2.0, "generator_t0": 1000.0, "warmup_s": 4, "measurement_s": 8,
                         **({"exa_interval_s": interval} if interval != "absent" else {}), **man})
    log = EpochLog(tmp, "exa")
    for k in tags:
        for j in subs:
            t = 1000.0 + 2 * k + 0.5 * j
            log.write(EpochRecord("t", "exa", k, t, t_clear=t + took, sub=j))
    reqs = [{"kind": "request", "req_id": f"r{i}", "t_offered": 1005.0, "reject_reason": "epoch_skew" if i < skew
             else None} for i in range(offered)] + [{"kind": "request", "req_id": "w", "t_offered": 1001.0,
                                                     "reject_reason": "epoch_skew"}]  # warm-up: not counted
    (tmp / "gen-E1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    return gates.exa_clearings(tmp, k0=2, t_measure=1004.0)


def test_exa_i_clearings_pass_with_every_sub_on_time(tmp_path):
    got = _exa_i_dir(tmp_path)
    assert (got["failures"], got["warnings"]) == ([], [])
    assert (got["lines_per_tag"], got["tags"], got["sub_clearings"], got["epoch_skew"], got["offered"]) == (4, 4, 12, 0,
                                                                                                         1000)


def test_exa_i_clearings_fail_on_a_missing_sub_and_on_an_interval_that_never_reached_the_clearer(tmp_path):
    got = _exa_i_dir(tmp_path / "a", subs=(0, 1, 2))
    assert got["failures"] == ["EXA-I 4 of 4 measured tags without 4 exa lines (I 0.5 s, Delta 2 s), e.g. tag 2: 3, "
                               "tag 3: 3, tag 4: 3, tag 5: 3"]
    assert _exa_i_dir(tmp_path / "b", subs=(0,))["failures"][0].startswith("EXA-I 4 of 4 measured tags without 4")
    # no interval in the manifest (absent or null) is Delta: one line per tag, so an old EXA-epoch run passes
    for name, interval in (("c", "absent"), ("d", None)):
        got = _exa_i_dir(tmp_path / name, interval=interval, subs=(0,))
        assert (got["failures"], got["lines_per_tag"]) == ([], 1)
    assert _exa_i_dir(tmp_path / "e", interval=None)["failures"][0].startswith("EXA-I 4 of 4 measured tags without 1")


def test_exa_i_sub_clearing_slow_is_a_warning_and_past_its_epoch_a_failure(tmp_path):
    got = _exa_i_dir(tmp_path / "a", took=0.4)  # over exa_wait_s(0.5) + 0.25 = 0.375 s
    assert got["failures"] == [] and got["warnings"] == [
        "EXA-I 12 sub clearings took over 0.375 s from their t_tick (worst tag 2 sub 1: 0.400 s)"]
    got = _exa_i_dir(tmp_path / "b", took=0.5)  # sub 3 at start(k) + 1.5 s clears at start(k + 1): epoch_skew only
    assert got["failures"] == ["EXA-I 4 sub clearings at or after the end of their epoch, e.g. tag 2 sub 3 at "
                               "start(tag + 1) + 0.000 s, tag 3 sub 3 at start(tag + 1) + 0.000 s, tag 4 sub 3 at "
                               "start(tag + 1) + 0.000 s, tag 5 sub 3 at start(tag + 1) + 0.000 s"]
    assert len(got["warnings"]) == 1 and got["warnings"][0].startswith("EXA-I 8 sub clearings took over 0.375 s")


def test_exa_i_sub_clearing_timing_counts_measured_tags_only(tmp_path):
    """A sub clearing of a warm-up tag (or the teardown's last tag) running late is neither warned nor failed: the 16-broker
    start-up epochs, before the measurement window, are not data (es-exai-eval, tags 5 and 6 of a Delta 2 run with k0 60)."""
    import json

    from src.measurement.epoch_log import write_manifest

    write_manifest(tmp_path, {"epoch_t0": 1000.0, "epoch_s": 2.0, "generator_t0": 1000.0, "warmup_s": 4, "measurement_s": 8,
                              "exa_interval_s": 0.5})
    log = EpochLog(tmp_path, "exa")
    for k in range(7):
        for j in (0, 1, 2, 3):
            t = 1000.0 + 2 * k + 0.5 * j
            log.write(EpochRecord("t", "exa", k, t, t_clear=t + (0.9 if k in (0, 1, 6) and j else 0.2), sub=j))
    (tmp_path / "gen-E1.jsonl").write_text(json.dumps({"kind": "request", "req_id": "r", "t_offered": 1005.0}) + "\n")
    got = gates.exa_clearings(tmp_path, k0=2, t_measure=1004.0)
    assert (got["failures"], got["warnings"], got["sub_clearings"]) == ([], [], 12)


def test_exa_epoch_skew_share_warns_above_half_a_percent_and_fails_above_two(tmp_path):
    for name, skew, fail, warn in (("a", 5, [], []), ("b", 6, [], ["EXA epoch_skew 6 of 1000 offered (0.60%) > 0.5%"]),
                                   ("c", 20, [], ["EXA epoch_skew 20 of 1000 offered (2.00%) > 0.5%"]),
                                   ("d", 21, ["EXA epoch_skew 21 of 1000 offered (2.10%) > 2%"], [])):
        got = _exa_i_dir(tmp_path / name, skew=skew)
        assert (got["epoch_skew"], got["failures"], got["warnings"]) == (skew, fail, warn), name


def test_g_b_and_g_e_count_a_sampled_stage_as_served(tmp_path):
    """The sampler's fidelity (G-b) and the dispatch lag (G-e) are measured on the stages an inference server
    served, sampled ones included (E-S): ``sampled`` fails V-7 only."""
    from scripts.replay.gate_dispatch import g_e
    from src.market.export import stage_key

    dag = routes.TEMPLATES["cqi_chain"]()
    s = next(x for x in dag.stages.values() if routes.stage_class(x) == "model")
    EpochLog(tmp_path, "E1").write(EpochRecord("t", "E1", 0, 1000.0, arrivals=[_arr("r1")],
                                               service_s={"vm1": {stage_key(s, 256.0): 0.1}}))
    with (tmp_path / "stages-E1.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pipeline", "stage", "domain", "vm", "backend", "model_sha256", "epoch",
                                          "success", "service_ms"])
        w.writeheader()
        w.writerow({"pipeline": "r1", "stage": s.id, "domain": "E1", "vm": "vm1", "backend": "sampled",
                    "model_sha256": SHA, "epoch": 0, "success": "True", "service_ms": 100.0})
    assert sum(gates.g_b(tmp_path, 256.0)["rows"].values()) == 1
    row = {"vm": "vm1", "t_ready": 0.0, "t_send": 0.1, "server_t0": 0.1, "server_t1": 0.2}
    assert g_e([{**row, "backend": "sampled"}], {"vm1": 1}, epoch_t0=0.0, epoch_s=1.0)["stages"] == 1
