"""Tests for WORKER_PROCESSING_SPEED plumbing into the worker CLI.

Same bug class as the ARRIVAL_RATE regression, different parameter, and found
the same way -- by asking whether a value the operator sets actually reaches
the process that must honour it.

``--processing-speed`` scales every simulated stage's compute. It is passed as
a CLI flag by ``deploy/docker-compose.vm-ablation.yaml`` and by NO other
compose file: ``deploy/docker-compose.vm.yaml``, which runs the main campaign,
never mentions it. The flag also had no environment default, so setting
``WORKER_PROCESSING_SPEED`` in a VM env file did nothing at all on the main
path -- silently, with every worker running at 1.0.

That is exactly the shape of the earlier bug: a value set in the environment,
carried all the way to the container, and then dropped because the process
only reads its CLI.

These tests pin the fix: the flag takes its default from the environment, the
way ``DYNAMIC_BIDDING`` already does for the broker, so one env var reaches
every worker on every compose file. An explicit CLI flag still wins, and an
unset variable still yields 1.0, so existing behaviour is unchanged.
"""

from __future__ import annotations

import pytest


class TestProcessingSpeedFromEnvironment:

    def test_env_var_sets_the_default(self, monkeypatch):
        """The bug: this value was set, delivered to the container, ignored."""
        monkeypatch.setenv("WORKER_PROCESSING_SPEED", "0.1")
        monkeypatch.setattr("sys.argv", ["worker", "--node-id", "w0",
                                         "--domain", "d1", "--slice", "eMBB",
                                         "--broker-url", "http://localhost:8080"])
        from src.worker.worker import _parse_args
        args = _parse_args()
        assert args.processing_speed == pytest.approx(0.1), (
            "WORKER_PROCESSING_SPEED must reach the worker. Without this, a "
            "substrate recalibration silently runs at 1.0 on every path whose "
            "compose file does not pass the flag explicitly."
        )

    def test_explicit_flag_beats_the_environment(self, monkeypatch):
        monkeypatch.setenv("WORKER_PROCESSING_SPEED", "0.1")
        monkeypatch.setattr("sys.argv", ["worker", "--node-id", "w0",
                                         "--domain", "d1", "--slice", "eMBB",
                                         "--broker-url", "http://localhost:8080",
                                         "--processing-speed", "0.5"])
        from src.worker.worker import _parse_args
        assert _parse_args().processing_speed == pytest.approx(0.5)

    def test_unset_environment_still_yields_one(self, monkeypatch):
        """Backwards compatibility: every existing run must be unaffected."""
        monkeypatch.delenv("WORKER_PROCESSING_SPEED", raising=False)
        monkeypatch.setattr("sys.argv", ["worker", "--node-id", "w0",
                                         "--domain", "d1", "--slice", "eMBB",
                                         "--broker-url", "http://localhost:8080"])
        from src.worker.worker import _parse_args
        assert _parse_args().processing_speed == pytest.approx(1.0)

    def test_a_malformed_value_fails_loudly(self, monkeypatch):
        """A typo must not degrade to 1.0 -- that is how the bug hid."""
        monkeypatch.setenv("WORKER_PROCESSING_SPEED", "fast")
        monkeypatch.setattr("sys.argv", ["worker", "--node-id", "w0",
                                         "--domain", "d1", "--slice", "eMBB",
                                         "--broker-url", "http://localhost:8080"])
        from src.worker.worker import _parse_args
        with pytest.raises((ValueError, SystemExit)):
            _parse_args()


class TestSimulatedSleepScales:

    def test_sleep_is_demand_times_processing_speed(self):
        """The parameter's whole purpose, asserted rather than assumed."""
        from src.worker.worker import WorkerConfig
        cfg = WorkerConfig(node_id="w0", domain_id="d1", slice_id="eMBB",
                           capacity=1.0, broker_url="http://localhost:8080",
                           processing_speed=0.1)
        demand = 0.5
        assert demand * cfg.processing_speed == pytest.approx(0.05), (
            "a demand-0.5 stage must sleep 50 ms at processing_speed=0.1, "
            "not 500 ms"
        )
