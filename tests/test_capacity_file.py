"""The per-VM capacity file ``deploy/capacity/<vm>.json`` (V1p).

The bench writes it once per VM; the runner reads N_w, P* and the server's
cpuset from it, and the workers read the service curves. Capacity per VM is
P* x Delta thread-seconds, so the file carries P*, the curves
and N_w, and no per-worker share.
"""

from __future__ import annotations

import asyncio

import pytest

from scripts import calibrate_inference as cal
from scripts.multi_vm_runner import N_W_MAX


class _Resp:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


class _FlatServer:
    """Every call takes 5 ms whatever the concurrency, so the knee check holds and P* is the cpuset size."""

    async def post(self, path, json):
        return _Resp({"service_ms": 5.0, "model_sha256": "a" * 64})


def _bench(concurrency):
    return asyncio.run(cal.calibrate(
        _FlatServer(), vm="vm1", candidates={"m": 10}, reference_n_tokens=64,
        lengths=[32, 64], concurrency=concurrency, calls=2, cpuset="1-3"))


def test_schema_has_p_star_curves_and_n_w():
    doc = _bench([1, 2, 3, 4])
    cal.validate_curve(doc)
    assert doc["p_star"] == 3                  # cpuset 1-3
    assert doc["n_w"] == 3, "one call per worker: N_w = P* keeps P* calls in flight"
    assert doc["cpuset"] == "1-3"
    assert [r["n_tokens"] for r in doc["curve"]] == [32, 64]
    assert not any(k.startswith("c_") for k in doc), "no C_server / C_w"


def test_n_w_is_capped_by_the_port_band():
    assert N_W_MAX == 11, "workers 8081..8091; 8092 is the tc agent's"
    assert cal.n_workers_for(16) == N_W_MAX
    assert cal.n_workers_for(3) == 3


@pytest.mark.parametrize("bad", [{"n_w": 0}, {"n_w": N_W_MAX + 1}, {"n_w": None},
                                 {"cpuset": ""}])
def test_validation_rejects_a_bad_n_w_or_cpuset(bad):
    doc = {**_bench([1, 2, 3]), **bad}
    with pytest.raises(ValueError, match=next(iter(bad))):
        cal.validate_curve(doc)
