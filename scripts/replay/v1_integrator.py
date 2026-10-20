"""The v1 integrator scalar (08fa83b ``src/federation/integrator.py:72-127``) as a pure replay function.

v1 exported, per domain and pipeline type, the minimum over the type's stages
of the summed available capacity of the nodes supporting the stage; every
node supported every stage, so the scalar is the summed positive residual
(0 for a type with no stages). It is in capacity units and carries no packing
test; the replay applies it to snapshot residuals only to count the epochs in
which admitting up to it would over-commit (08 E-A row). The runtime module is
deleted (07b:73); ``tests/fixtures/v1_integrator.json`` pins this function to
the 08fa83b outputs.
"""

from __future__ import annotations

from typing import Sequence


def composite_capacity(residuals: Sequence[float], stages: Sequence[str]) -> float:
    """min over stages of sum over nodes of max(0, residual)."""
    if not stages:
        return 0.0
    return sum(max(0.0, r) for r in residuals)
