"""Every run_single writes its manifest and flags.json (V14): keep tests out of
the real results/ tree."""

import pytest


@pytest.fixture(autouse=True)
def _runner_results_in_tmp(tmp_path_factory, monkeypatch):
    from scripts import multi_vm_runner as m
    monkeypatch.setattr(m, "RESULTS_BASE", tmp_path_factory.mktemp("results"))
    # a run refuses a tree with uncommitted changes; tests run from one (tests/test_runner_manifest.py covers the check)
    monkeypatch.setattr(m, "_tree_dirty", lambda: False, raising=False)
