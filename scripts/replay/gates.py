"""Run-level validity gates beside the replay's per-epoch V-1, V-2 and V-6 (15 section 3.4).

V-5: zero exposure loss (W*(F) - W*(P)) on every epoch whose arrivals are one template with no fragment
(one recipe per block); vacuous on mixed epochs. V-7 (per stage class): every DU stage reports ``device``,
every ``data_collect`` stage ``light``, every model stage ``endpoint`` with the sha256 that models.yaml pins
for its stage type. The image digest and the in-image preflight parts of V-7 are deployment checks, not here.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from src.inference.server import load_models_yaml
from src.market.routes import TEMPLATES, stage_class
from src.measurement.epoch_log import read_run

TOL = 1e-6


def v5(run_dir, results) -> dict:
    """``results``: the replay's EpochResults of the run. Returns the applicable epoch count and failures."""
    by: dict[int, list] = {}
    for r in read_run(run_dir):
        by.setdefault(r.epoch, []).extend(r.arrivals)
    n, fail = 0, []
    for res in results:
        arr = by.get(res.epoch, [])
        templates = {a.template for a in arr}
        if len(templates) != 1 or any(a.stages is not None for a in arr) or res.exposure is None:
            continue
        n += 1
        if res.exposure > TOL:
            fail.append(f"V-5 epoch {res.epoch} exposure {res.exposure:.6g} > 0 (single template {templates.pop()})")
    return {"epochs": n, "failures": fail}


def _stages(run_dir) -> dict:
    """(pipeline, stage id) -> Stage, from the logged arrivals (a fragment's own stage list, else its template)."""
    out = {}
    for r in read_run(run_dir):
        for a in r.arrivals:
            stages = a.stages if a.stages is not None else TEMPLATES[a.template]().stages.values()
            out.update({(a.req_id, s.id): s for s in stages})
    return out


def v7(run_dir, models_yaml) -> dict:
    models = load_models_yaml(models_yaml)
    stages, rows, fail = _stages(run_dir), Counter(), []
    for path in sorted(Path(run_dir).glob("stages-*.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                key = f"{row['pipeline']}/{row['stage']}"
                s = stages.get((row["pipeline"], row["stage"]))
                if s is None:
                    fail.append(f"V-7 {key} not among the logged arrivals' stages")
                    continue
                cls = stage_class(s)
                rows[cls] += 1
                want = {"device": "device", "light": "light", "model": "endpoint"}[cls]
                if row["backend"] != want:
                    fail.append(f"V-7 {key} ({cls}) backend {row['backend']!r} != {want!r}")
                elif cls == "model" and row["model_sha256"] != models.sha256_for(s.stage_type):
                    fail.append(f"V-7 {key} ({s.stage_type}) sha256 {row['model_sha256'][:12]} != pinned")
    return {"failures": fail, "rows": dict(rows)}
