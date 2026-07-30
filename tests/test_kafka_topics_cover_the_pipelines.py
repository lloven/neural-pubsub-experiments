"""A sidecar subscribed to the wrong topics consumes nothing, silently.

The consumer hardcodes ("cqi_prediction", "anomaly_detection", "sensor_fusion").
The broker publishes to a topic named after `pipeline_type`, and the 8-stage
O-RAN pipelines this campaign runs are `cqi_chain`, `anomaly_sp` and
`ran_entangled` -- none of which appear in that tuple.

Verified end to end: 77 pipelines were accepted, published to Kafka, and never
dispatched. Completion was 0/77 with an EMPTY error column on every row, because
nothing failed -- the work simply never happened. Same shape as the kill list
that matched no container and the treatment that never fired: a clean, complete
artefact describing work that did not occur.

The topic list must therefore be derived from the pipeline registry, not
maintained by hand beside it.
"""

from __future__ import annotations

from src.broker.base import _PIPELINE_FACTORIES
from src.broker.kafka_consumer import EXPERIMENT_TOPICS


def test_every_registered_pipeline_has_a_topic():
    missing = sorted(set(_PIPELINE_FACTORIES) - set(EXPERIMENT_TOPICS))
    assert not missing, (
        f"the sidecar subscribes to no topic for {missing}. The broker publishes "
        f"to a topic named after pipeline_type, so those pipelines are accepted, "
        f"published, and never dispatched -- 0 completions with no error."
    )


def test_the_campaign_pipeline_is_covered():
    """cqi_chain is what the heterogeneity campaign actually runs."""
    assert "cqi_chain" in EXPERIMENT_TOPICS


def test_the_list_is_derived_not_hand_written():
    """Two lists that must agree will eventually not."""
    assert set(EXPERIMENT_TOPICS) == set(_PIPELINE_FACTORIES), (
        "topic list and pipeline registry have diverged; derive one from the other"
    )
