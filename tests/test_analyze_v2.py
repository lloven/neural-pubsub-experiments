"""C-S1: seed is the unit (08b section 5, 08 section 4.1). Per (arm, cell, seed)
one summary first; contrasts pair arms on their shared seeds; effect sizes
carry bootstrap CIs over seeds; Holm across one experiment's primary contrasts."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from scipy import stats

from scripts import analyze_v2 as av


def corpus(effect=10.0, seeds=(1, 2, 3, 4, 5), per_seed=300, extra_b_seed=6, rng_seed=0):
    """Clustered latencies: a large per-seed level shared by both arms, small request noise."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for s in seeds:
        level = rng.normal(700, 50)
        for arm, shift in (("DEP", 0.0), ("B1", effect)):
            for x in level + shift + rng.normal(0, 5, per_seed):
                rows.append({"arm": arm, "cell": "W0-1.3", "seed": s, "latency_ms": x})
    rows += [{"arm": "B1", "cell": "W0-1.3", "seed": extra_b_seed, "latency_ms": 5000.0}] * per_seed
    return rows


def test_seed_is_unit_and_contrasts_paired():
    rows = corpus()
    summ = av.seed_summaries(rows, "latency_ms")
    assert len(summ) == 11                                  # 5 + 6 per-seed summaries, not 3,300 rows
    c = av.paired_contrast(summ, "B1", "DEP", "W0-1.3", n_boot=2000, seed=1)
    assert c["n"] == 5 and c["seeds"] == [1, 2, 3, 4, 5]    # seed 6 has no DEP partner: dropped
    assert c["mean_diff"] == pytest.approx(10.0, abs=1.0)
    lo, hi = c["ci_mean"]
    assert 0 < lo < 10 < hi                                  # pairing removes the seed level
    lo, hi = c["ci_hl"]
    assert lo <= c["hl"] <= hi and lo > 0
    assert c["d_z"] > 0 and c["ci_d_z"][0] <= c["d_z"] <= c["ci_d_z"][1]
    assert c["p_t"] < 0.001
    assert c["p_wilcoxon"] == pytest.approx(2 / 2 ** 5)     # exact floor at n = 5
    # Unpaired over the same per-seed summaries the 50 ms seed level swamps the effect.
    a = [summ[("B1", "W0-1.3", s)] for s in range(1, 6)]
    b = [summ[("DEP", "W0-1.3", s)] for s in range(1, 6)]
    assert stats.ttest_ind(a, b, equal_var=False).pvalue > 0.5


def test_pooled_and_seed_unit_differ_on_clustered_data():
    """No arm effect, but seed levels differ between the arms' runs: pooling the
    requests as if independent finds an effect the seed-unit contrast does not."""
    rng = np.random.default_rng(3)
    rows = []
    for s in range(1, 6):
        for arm in ("DEP", "B1"):
            level = rng.normal(700, 30)                     # per-run level, independent per arm
            rows += [{"arm": arm, "cell": "c", "seed": s, "latency_ms": x}
                     for x in level + rng.normal(0, 5, 300)]
    pooled = stats.ttest_ind([r["latency_ms"] for r in rows if r["arm"] == "B1"],
                             [r["latency_ms"] for r in rows if r["arm"] == "DEP"]).pvalue
    c = av.paired_contrast(av.seed_summaries(rows, "latency_ms"), "B1", "DEP", "c", seed=0)
    assert pooled < 0.01 and c["p_t"] > 0.05 and c["n"] == 5


def test_holm_and_cli(tmp_path, capsys):
    adj = av.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    path = tmp_path / "runs.csv"
    rows = corpus()
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    av.main([str(path), "--metric", "latency_ms", "--contrast", "B1:DEP", "--n-boot", "200"])
    out = capsys.readouterr().out
    assert "W0-1.3" in out and "n=5" in out


def test_old_pooled_script_is_retired():
    import scripts.analyze_results as old
    assert "RETIRED" in (old.__doc__ or "") and "analyze_v2" in old.__doc__
