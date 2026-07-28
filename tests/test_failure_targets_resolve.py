"""A kill list that names nothing produces clean data and no failures.

The ablation failure factorial targeted `deploy-worker-0-{0..11}` while Compose
names containers `deploy-worker-{service_index}-1` -- the trailing `-1` is the
replica suffix, not the worker index. Exactly one of the twelve names existed,
and it existed by coincidence. The injector ran without `check=True`, so 2,970
misses were logged and every run continued: one worker died where twelve were
intended.

Nothing caught it because the result was *plausible*. A failure treatment that
silently does nothing still yields a complete, well-formed corpus -- the
nominal-50%-capacity-loss cell matched the failure-free cell at the same load to
0.4 ms, which is what a treatment that never happened looks like.

Two invariants, because the defect had two halves:

* the target names must be derived from the same source Compose uses, so a
  rename cannot desynchronise them again; and
* a miss must be an error, not a log line.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
COMPOSE = REPO / "deploy" / "docker-compose.vm-ablation.yaml"

#: Compose project name for the multi-VM deployment (the `deploy/` directory).
PROJECT = "deploy"


def _compose_container_names() -> set[str]:
    """The container names Compose will actually create for worker services.

    Compose names a container `{project}-{service}-{replica}`. With no `replicas`
    key every service gets exactly one, numbered 1 -- so the trailing digit is
    always 1 and is NOT the worker index. That is precisely the confusion this
    test exists to prevent.
    """
    spec = yaml.safe_load(COMPOSE.read_text())
    return {
        f"{PROJECT}-{svc}-1"
        for svc in spec.get("services", {})
        if svc.startswith("worker-")
    }


def test_the_compose_file_still_names_workers_the_way_we_think():
    """Pins the premise. If Compose's naming changes, fail here, not in a campaign."""
    names = _compose_container_names()
    assert len(names) == 12, f"expected 12 worker services, got {len(names)}"
    assert "deploy-worker-0-1" in names
    assert "deploy-worker-11-1" in names
    # The historical wrong form must NOT be a real name -- except for the single
    # coincidence that made the defect survive review.
    wrong = {f"deploy-worker-0-{i}" for i in range(12)}
    assert wrong - names == wrong - {"deploy-worker-0-1"}, (
        "the old target form resolves to more than the one coincidental name"
    )


class TestTargetsResolve:

    def test_every_ablation_kill_target_is_a_real_container(self):
        from scripts import run_ablation

        real = _compose_container_names()
        for label in ("_VM1_WORKERS", "_VM2_WORKERS"):
            targets = getattr(run_ablation, label)
            missing = [t for t in targets if t not in real]
            assert not missing, (
                f"{label} names {len(missing)} of {len(targets)} containers that "
                f"do not exist: {missing[:3]}... A kill list that resolves to "
                f"nothing yields a clean corpus with no treatment in it."
            )

    def test_a_full_vm_kill_targets_the_whole_vm(self):
        """12 names, not 1. The defect reduced a 12-worker kill to a 1-worker kill."""
        from scripts import run_ablation

        assert len(set(run_ablation._VM2_WORKERS)) == 12
        assert len(set(run_ablation._VM1_WORKERS)) == 12


class TestAMissIsAnError:

    def test_injector_raises_when_the_container_is_absent(self, monkeypatch):
        """`docker kill` on a missing name must not be swallowed.

        The original called `_ssh` without `check=True`, so a non-zero exit was
        logged and the run proceeded as though the treatment had been applied.
        """
        import subprocess

        from scripts import multi_vm_runner as m

        def _fake_run(cmd, **kw):
            if kw.get("check"):
                raise subprocess.CalledProcessError(1, cmd, stderr="No such container")
            return subprocess.CompletedProcess(cmd, 1, "", "No such container")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        vm = m.VMS[0]
        with pytest.raises(subprocess.CalledProcessError):
            m.inject_remote_kill(vm, "deploy-worker-nope-1", dry_run=False)


class TestTheThreadSwallowsTheError:
    """Why `check=True` on the injector is necessary but not sufficient.

    The kill fires from `threading.Thread(..., daemon=True)`. An exception raised
    inside that thread prints a traceback and is otherwise discarded -- the run
    proceeds and records a full corpus. So the raise makes the failure loud but
    does not make it *stop anything*, which is exactly the property that was
    missing. The treatment must therefore be verified BEFORE the run starts.
    """

    def test_an_exception_in_the_injection_thread_does_not_stop_the_run(self):
        import threading

        survived = []

        def _boom():
            raise RuntimeError("No such container")

        th = threading.Thread(target=_boom, daemon=True)
        th.start()
        th.join()
        survived.append(True)

        assert survived == [True], (
            "if this ever fails, a thread exception now propagates and the "
            "pre-run gate below could be relaxed"
        )


class TestThePreRunGate:

    def test_missing_containers_raise_before_any_run_starts(self, monkeypatch):
        from scripts import multi_vm_runner as m

        def _fake_ssh(host, cmd, **kw):
            # `docker inspect` prints the names it found, one per line.
            return "deploy-worker-0-1\ndeploy-worker-1-1\n"

        monkeypatch.setattr(m, "_ssh", _fake_ssh)
        with pytest.raises(RuntimeError) as exc:
            m.assert_containers_exist(
                m.VMS[0], ["deploy-worker-0-1", "deploy-worker-1-1",
                           "deploy-worker-2-1"])
        assert "deploy-worker-2-1" in str(exc.value)

    def test_a_complete_fleet_passes(self, monkeypatch):
        from scripts import multi_vm_runner as m

        names = [f"deploy-worker-{i}-1" for i in range(12)]
        monkeypatch.setattr(m, "_ssh", lambda host, cmd, **kw: "\n".join(names))
        m.assert_containers_exist(m.VMS[0], names)   # must not raise
