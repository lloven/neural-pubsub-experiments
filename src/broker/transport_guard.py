"""Refuse to run a deployment that did not get the transport it asked for.

The recurring failure in this codebase is a well-formed artefact describing work
that did not happen the way it appears: kill targets that matched no container,
an eviction rule that removed live workers, a run counted without output, a
census assembled from two runs. Each produced clean, plausible data.

Transport selection has the same shape available. ``TRANSPORT`` is read from the
environment with a default of ``http``; if it fails to reach the container --
a missing ``environment:`` block, a typo, a compose override -- the broker starts
happily on HTTP and produces a complete corpus of the wrong experiment. The CSV
schema is identical either way, so nothing downstream could notice.

A deployment therefore declares what it requires (``REQUIRE_TRANSPORT``) and the
broker refuses to start if it did not get it. Declaring nothing keeps the old
permissive behaviour, so existing HTTP deployments are unaffected.
"""

from __future__ import annotations


def assert_transport(actual: str, required: str | None) -> None:
    """Fail unless the running transport is the one the deployment demanded.

    Args:
        actual: the transport this process actually resolved.
        required: what the deployment declared, or None/"" to require nothing.

    Raises:
        RuntimeError: if a requirement was declared and is not met.
    """
    if not required:
        return
    if actual != required:
        raise RuntimeError(
            f"transport mismatch: required={required!r} but actual={actual!r}. "
            f"The deployment asked for {required!r}; this process resolved "
            f"{actual!r}, which means the setting did not reach it. Refusing to "
            f"start: a broker running the wrong transport produces a complete, "
            f"plausible corpus of a different experiment."
        )


def assert_producer_ready(transport: str, producer: object | None) -> None:
    """Kafka transport without a live producer fails every dispatch.

    Selecting Kafka and failing to connect is not a degraded mode: every
    dispatch raises, every stage is re-placed, and the run becomes a retry storm
    that looks like substrate saturation. Better to refuse at startup, where the
    cause is unambiguous.
    """
    if transport == "kafka" and producer is None:
        raise RuntimeError(
            "transport is 'kafka' but no producer was started. Every dispatch "
            "would fail and be re-placed, which is indistinguishable from "
            "substrate saturation. Check that the Kafka bootstrap is reachable."
        )
