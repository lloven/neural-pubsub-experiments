"""E-F worker-failure factorial re-specified after BUG-003 (C-S2; 15 section 3.1):
kill a quarter or a half of every VM's N_w workers at measurement second 300,
rho 0.72; every kill is verified after it fired, by Docker's RestartCount and
container state, and the verified count must equal the planned count."""

from __future__ import annotations

import json

import pytest

from scripts import multi_vm_runner as m
from scripts import run_ablation as ra


@pytest.fixture
def n_w(tmp_path, monkeypatch):
    from tests.capacity_fixture import write_capacity_files
    return write_capacity_files(tmp_path, monkeypatch)


def test_factorial_cells(n_w):
    q, h = ra.SCENARIOS["kill-quarter"], ra.SCENARIOS["kill-half"]
    assert (q["kill_fraction"], h["kill_fraction"]) == (0.25, 0.5)
    for s in (q, h):
        assert s["rho"] == 0.72 and s["arrival_rate"] == pytest.approx(0.72 * ra.KNEE_PPS)
        assert s["failure_delay_s"] == s["warmup_s"] + 300     # measurement second 300
    plan = dict(ra.kill_targets(h))
    assert {m.VMS[i].name: len(c) for i, c in plan.items()} == {
        vm: int(n * 0.5 + 0.5) for vm, n in n_w.items()}
    for i, names in plan.items():
        assert names == m.worker_containers(m.VMS[i])[:len(names)]


def _fake_ssh(state):
    """docker kill / inspect against a dict name -> (RestartCount, status)."""
    def ssh(host, cmd, **kw):
        names = cmd.split()[2:] if cmd.startswith("docker kill") else cmd.split("'")[-1].split()
        if cmd.startswith("docker kill"):
            for n in names:
                state[n] = state.get(n, ("0", "exited"))
            return ""
        return "".join(f"/{n} {state[n][0]} {state[n][1]}\n" for n in names if n in state)
    return ssh


def test_kill_counts_verified(n_w, monkeypatch, tmp_path):
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path)
    scen = ra.SCENARIOS["kill-quarter"]
    planned = {m.VMS[i].name: len(c) for i, c in ra.kill_targets(scen)}

    state = {}
    monkeypatch.setattr(m, "_ssh", _fake_ssh(state))
    rec = ra.kill_and_verify(scen, run_dir=tmp_path / "r1")
    assert {vm: r["verified"] for vm, r in rec.items()} == planned
    assert {vm: r["planned"] for vm, r in rec.items()} == planned
    assert json.loads((tmp_path / "r1" / "failure.json").read_text()) == rec

    # A container Docker restarted, one still running, or one inspect does not
    # list: the kill did not hold and the cell fails.
    for bad in (("1", "running"), ("0", "running"), None):
        state = {}
        ssh = _fake_ssh(state)

        def flaky(host, cmd, _ssh=ssh, _bad=bad, _state=state, **kw):
            out = _ssh(host, cmd, **kw)
            if cmd.startswith("docker kill"):
                victim = cmd.split()[2]
                if _bad is None:
                    _state.pop(victim)
                else:
                    _state[victim] = _bad
            return out
        monkeypatch.setattr(m, "_ssh", flaky)
        with pytest.raises(RuntimeError):
            ra.kill_and_verify(scen, run_dir=tmp_path / "r2")
