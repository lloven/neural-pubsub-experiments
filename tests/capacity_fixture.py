"""Capacity files for runner tests: ``deploy/capacity/<vm>.json`` in a tmp dir."""

from __future__ import annotations

import json

#: Deliberately unequal, so a test cannot pass by assuming one N_w for all VMs.
N_W = {"vm1": 5, "vm2": 7, "vm3": 11, "vm4": 3}


def write_capacity_files(tmp_path, monkeypatch, n_w=None):
    from scripts import multi_vm_runner as m

    n_w = dict(N_W if n_w is None else n_w)
    for vm, n in n_w.items():
        (tmp_path / f"{vm}.json").write_text(json.dumps(
            {"schema": "nps.service-curve/1", "vm": vm, "p_star": n, "n_w": n,
             "cpuset": "1-3", "curve": []}))
    monkeypatch.setattr(m, "CAPACITY_DIR", tmp_path)
    return n_w
