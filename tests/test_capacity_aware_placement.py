"""Arm B1: give the latency-and-load optimiser the one variable it omits.

The optimiser's objective is alpha*L + beta*U + gamma*D over latency, load and
domain crossings, and worker processing speed does NOT enter it: the broker
receives `capacity` (nominal) and never learns the multiplier `m` that decides
how long a stage actually takes there. Under capacity heterogeneity, nominal
capacity is not effective capacity, so the optimiser places work on workers that
are nominally free and actually slow.

B1 registers the DELTA from supplying that one variable, everything else fixed:
a new placement mode consuming `capacity / m` where the existing mode consumes
`capacity`. Every existing mode must stay byte-identical, and a fleet that does
not report a multiplier must reproduce today's topology exactly -- these tests
are what make that checkable rather than asserted.

Frozen design, addendum B1, content hash
cc73ea16394e208224f7b0837754ba43e01214138ac3c3e015eb7f3c4dc4f30c.
"""

from __future__ import annotations

import pytest

from src.broker.models import RegisterRequest, WorkerInfo


class TestRegistrationCarriesSpeed:
    """Point 1-2 of the addendum: an OPTIONAL additive field, default inert."""

    def test_register_request_defaults_to_unit_speed(self):
        req = RegisterRequest(
            node_id="w0", domain_id="d1", slice_id="urllc", capacity=10.0,
        )
        assert req.processing_speed == 1.0

    def test_register_request_accepts_speed(self):
        req = RegisterRequest(
            node_id="w0", domain_id="d1", slice_id="urllc", capacity=10.0,
            processing_speed=2.0,
        )
        assert req.processing_speed == 2.0

    def test_worker_info_defaults_to_unit_speed(self):
        w = WorkerInfo(
            node_id="w0", domain_id="d1", slice_id="urllc",
            capacity=10.0, current_load=0.0, url="http://w0:8081",
        )
        assert w.processing_speed == 1.0


class TestWorkerReportsSpeed:
    """Point 2: the worker sends m, and the broker can therefore learn it.

    The market bid already scales by m, but it folds m together with a
    per-domain base and cannot be inverted -- so a capacity-aware rule cannot
    recover m from the bid. It has to be reported.
    """

    def test_registration_payload_carries_processing_speed(self):
        from src.worker.worker import Worker, WorkerConfig
        w = Worker(WorkerConfig(
            node_id="w0", domain_id="d1", slice_id="urllc", capacity=10.0,
            broker_url="http://b:8080", processing_speed=2.0,
        ))
        payload = w.registration_payload()
        assert payload["processing_speed"] == 2.0

    def test_payload_is_accepted_by_the_broker_model(self):
        """End of the wire: what the worker sends must parse where it lands."""
        from src.worker.worker import Worker, WorkerConfig
        w = Worker(WorkerConfig(
            node_id="w0", domain_id="d1", slice_id="urllc", capacity=10.0,
            broker_url="http://b:8080", processing_speed=0.67,
        ))
        req = RegisterRequest(**w.registration_payload())
        assert req.processing_speed == pytest.approx(0.67)


class TestEffectiveCapacity:
    """Point 4: the new mode consumes capacity / m.

    m is a processing-TIME multiplier: m=2.0 means stages take twice as long,
    so effective capacity is HALVED. Getting this sign wrong would invert the
    arm and make it a slower-is-better optimiser.
    """

    @pytest.mark.parametrize("m,expected", [
        (1.0, 10.0),    # homogeneous fleet: unchanged
        (2.0, 5.0),     # slow worker: half the effective capacity
        (0.67, 10.0 / 0.67),   # fast worker: more effective capacity
    ])
    def test_effective_capacity_divides_by_the_multiplier(self, m, expected):
        from src.broker.neural_broker import effective_capacity
        w = WorkerInfo(
            node_id="w0", domain_id="d1", slice_id="urllc",
            capacity=10.0, current_load=0.0, url="", processing_speed=m,
        )
        assert effective_capacity(w) == pytest.approx(expected)

    def test_a_slow_worker_has_less_effective_capacity_than_a_fast_one(self):
        """The ordering is the whole point of the arm."""
        from src.broker.neural_broker import effective_capacity
        slow = WorkerInfo(node_id="s", domain_id="d1", slice_id="u",
                          capacity=10.0, current_load=0.0, url="",
                          processing_speed=2.0)
        fast = WorkerInfo(node_id="f", domain_id="d1", slice_id="u",
                          capacity=10.0, current_load=0.0, url="",
                          processing_speed=0.67)
        assert effective_capacity(slow) < effective_capacity(fast)

    def test_zero_or_negative_speed_is_rejected(self):
        """A malformed multiplier must raise, not silently divide by zero."""
        from src.broker.neural_broker import effective_capacity
        w = WorkerInfo(node_id="w", domain_id="d1", slice_id="u",
                       capacity=10.0, current_load=0.0, url="",
                       processing_speed=0.0)
        with pytest.raises(ValueError, match="processing_speed"):
            effective_capacity(w)


class TestInertness:
    """A fleet that reports no multiplier must reproduce today's topology."""

    def test_unit_speed_leaves_capacity_untouched(self):
        from src.broker.neural_broker import effective_capacity
        w = WorkerInfo(node_id="w", domain_id="d1", slice_id="u",
                       capacity=7.5, current_load=1.0, url="")
        assert effective_capacity(w) == 7.5

    def test_capacity_aware_mode_is_not_the_default(self):
        from src.broker.neural_broker import BrokerConfig
        cfg = BrokerConfig(domain_id="d1", broker_id="b1")
        assert cfg.placement_mode != "capacity_aware"


class TestModeIsDeployable:
    """The arm is unusable if the CLI rejects its own mode name.

    PLACEMENT_MODE is an argparse choice, so a mode missing from the list is
    refused at container start -- the deployment-time twin of the
    WORKER_PROCESSING_SPEED drop, and just as invisible until a run dies.
    """

    def test_capacity_aware_is_an_accepted_placement_mode(self):
        import argparse
        import src.broker.neural_broker as nb

        found = {}

        real_add = argparse.ArgumentParser.add_argument

        def spy(self, *args, **kw):
            if "--placement-mode" in args and "choices" in kw:
                found["choices"] = kw["choices"]
            return real_add(self, *args, **kw)

        argparse.ArgumentParser.add_argument = spy
        try:
            try:
                nb._parse_args()
            except SystemExit:
                pass
        finally:
            argparse.ArgumentParser.add_argument = real_add

        assert "capacity_aware" in found.get("choices", []), found

    def test_capacity_aware_uses_the_same_objective_as_the_optimiser(self):
        """"Everything else fixed" is the registered claim, so pin it.

        capacity_aware must fall through to the same find_placement solver the
        neural mode uses, with the same alpha/beta/gamma. If it acquired its own
        solver the arm would no longer measure the delta from ONE variable.
        """
        import inspect
        import src.broker.neural_broker as nb

        src = inspect.getsource(nb.NeuralBroker._dispatch_placement_on)
        # No branch may special-case the mode inside placement dispatch: its
        # only effect is on how the topology's capacities were built.
        assert "capacity_aware" not in src, (
            "capacity_aware must not branch in placement dispatch; its whole "
            "effect belongs in topology construction"
        )


# ---------------------------------------------------------------------------
# B1-v2 (07b V11; 11b row 16): measured service times, tier VMs
# ---------------------------------------------------------------------------


def _fill(p, template="cqi_chain", n=2000):
    """Admit until refusal; per VM, the number of committed cloud stages."""
    from tests.b1_fixture import request
    from src.market.routes import TEMPLATES, tier_segments
    dag = TEMPLATES[template]()
    cloud = tier_segments(dag)["cloud"]
    count = {}
    for i in range(n):
        plan, why = p.place(f"p{i}", dag, request(origin=("E1", "E2")[i % 2]))
        if plan:
            for s in cloud:
                count[plan[s]] = count.get(plan[s], 0) + 1
    return count


def test_measured_speed_overrides_declared():
    """Equal declarations, vm4 measured twice as slow: its effective capacity (stages it takes) halves."""
    from tests.b1_fixture import placer
    count = _fill(placer(scale={"vm4": 2.0}, p_star={"vm1": 50, "vm2": 50, "vm3": 2, "vm4": 2}))
    assert count["vm3"] == pytest.approx(2 * count["vm4"], rel=0.1)


@pytest.mark.parametrize("mode", ["b1_v2", "rr_global"])
def test_b1_v2_respects_tiers(mode):
    """DU stages on the origin's device, edge stages on edge VMs, cloud stages on the cloud's VMs."""
    from tests.b1_fixture import placer, request
    from src.market.routes import TEMPLATES, tier_segments
    p = placer(mode)
    for template in TEMPLATES:
        dag = TEMPLATES[template]()
        seg = tier_segments(dag)
        for i, origin in enumerate(("E1", "E2") * 4):
            plan, why = p.place(f"{template}-{i}", dag, request(template, origin))
            assert why is None
            assert {plan[s] for s in seg["local"]} == {"vm1" if origin == "E1" else "vm2"}
            assert {plan[s] for s in seg["edge"]} <= {"vm1", "vm2"}
            assert {plan[s] for s in seg["cloud"]} <= {"vm3", "vm4"}
