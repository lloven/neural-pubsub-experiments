"""V8: the v1 integrator scalar as a pure replay function; outputs pinned by a fixture generated once from 08fa83b."""

import json
from pathlib import Path

import pytest

from scripts.replay import v1_integrator

FIXTURE = Path(__file__).parent / "fixtures" / "v1_integrator.json"


def test_matches_v1_fixture():
    cases = json.loads(FIXTURE.read_text())["cases"]
    assert len(cases) > 100
    for c in cases:
        residuals = [cap - load for cap, load in c["nodes"]]
        assert v1_integrator.composite_capacity(residuals, c["stages"]) == pytest.approx(c["out"], abs=1e-12), c


def test_runtime_module_deleted():
    root = Path(__file__).resolve().parents[1]
    assert not (root / "src" / "federation" / "integrator.py").exists()  # 07b:73
