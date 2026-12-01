"""The replay's route-level path for the centralised arms (12-PLAN ruling 3 after 5ef0bf5; V15 ruling 6).

Epochs whose lines carry ``control["arm"]`` in b1_v2, rr_global or b1_continuous replay W*(F) on the logged
route-level menus and tick snapshot, with no outside-region label; B1-v2 and rr-global must stay at or below
W*(F), admit only logged menu routes, and their admitted mix must pack on the tick residuals (F-1);
B1-continuous (within-epoch reuse) is compared on realised welfare only, never against the per-epoch W*(F).
"""

from __future__ import annotations

import json

import pytest

from scripts.replay import replay
from tests.b1_fixture import TPD
from tests.test_centralised_offered_sequence import _central, _offered, _submit


def _run(tmp_path, mode):
    b, c = _central(tmp_path, mode)
    for i in range(1, 9):
        _submit(c, _offered(i, origin=("E1", "E2")[i % 2], value=float(i)))
    b.central_log.tick(b.central_log.k + 1)
    for i in range(9, 13):
        _submit(c, _offered(i, template="anomaly_sp", value=0.5 * i))
    b.central_log.flush()


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global", "b1_continuous"])
def test_centralised_epochs_take_the_route_level_path(tmp_path, mode):
    _run(tmp_path, mode)
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert len(results) == 2 and {r.arm for r in results} == {mode}
    assert not totals["outside_proved_region"] and not any(r.outside_proved_region for r in results)
    assert totals["epochs_failed"] == 0, [r.failures for r in results]
    assert totals["w_dep"] > 0
    for k in ("w_p", "w_p_exact", "w_post", "exposure", "inner", "certification", "rule", "staleness"):
        assert totals[k] == "n/a", k
    if mode == "b1_continuous":
        assert totals["w_f"] == totals["w_f_minus_w_dep"] == totals["w_f_offered"] == "n/a"
        assert all(r.w_f is None and r.w_f_offered is None for r in results)
    else:
        assert all(r.w_f >= r.w_dep - 1e-9 and r.w_f_offered >= r.w_dep - 1e-9 for r in results)
        assert totals["w_f_offered"] == pytest.approx(sum(r.w_f_offered for r in results))
        assert totals["w_f_minus_w_dep"] == pytest.approx(totals["w_f"] - totals["w_dep"])


def test_centralised_admission_off_the_menu_fails_v6(tmp_path):
    _run(tmp_path, "b1_v2")
    path = tmp_path / "epochs-E1.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    d = next(x for x in lines[0]["decisions"] if x["route_id"])
    d["route_id"] = d["route_id"].rsplit("/", 2)[0] + "/split/cb"  # stage-level placement across both edges
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert any(f.startswith("V-6 admitted off the logged menu") for f in results[0].failures)


def test_b1_continuous_keeps_the_seeds_common_offered_optimum(tmp_path, monkeypatch):
    """With the generator's request rows the offered optimum is one instance per seed, independent of the arm, so B1-C
    is measured against it like every arm; only its per-epoch W*(F) (which its within-epoch reuse can exceed) is n/a."""
    _run(tmp_path, "b1_continuous")
    monkeypatch.setattr(replay, "offered_log", lambda run_dir: {})
    monkeypatch.setattr(replay, "common_offered", lambda epochs, *a, **k: {e.epoch: (10.0, False, None) for e in epochs})
    results, totals = replay.replay_run(tmp_path, tokens_per_demand=TPD)
    assert totals["w_f"] == totals["w_f_minus_w_dep"] == "n/a"
    assert totals["w_f_offered"] == pytest.approx(10.0 * len(results))
