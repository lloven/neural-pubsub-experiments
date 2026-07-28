"""Every broker's HTTP pool must be sized for its fleet, not left at defaults.

A broker holds one outbound connection per dispatched stage for the whole
remainder of that pipeline, because `/execute` does not return until the
downstream chain completes. Health probes draw from the same pool, and the
probe timeout applies to the pool WAIT as well as the request, so a starved
probe raises PoolTimeout -- which the health loop cannot distinguish from a
worker that is actually dead.

The consequence is not a slow probe. It is a fleet-wide eviction: all probes
starve on the same pool and fail together, three rounds later every worker is
struck from the registry, workers register once and never re-register, and the
broker then rejects publishes before recording them.

NeuralBroker was given raised limits for exactly this reason, with a comment
naming 48 workers in oracle mode. StaticBroker shares the base client and never
inherited the fix, which is why a campaign using it lost 70% of its measurement
window to what looked like worker deaths.
"""

from __future__ import annotations

import httpx
import pytest

# Sized to the largest fleet these brokers run: 48 workers, each pipeline
# holding several connections concurrently, plus a 48-way probe sweep.
# Sized to the CONTESTED regime, which is where the campaign's hypotheses live.
# At lambda=10 the fleet holds ~30 pipelines in flight, each pinning 8 stage
# connections for the whole downstream chain: 240 concurrent, plus a 48-way
# health sweep = 288 against the previous ceiling of 200. The rr-randomised cell
# died there -- 802 PoolTimeouts and no output file -- because interleaved
# routing spreads a pipeline's stages across all four hosts, so keepalive reuse
# collapses exactly when demand peaks.
MIN_MAX_CONNECTIONS = 1000
MIN_KEEPALIVE = 500


def _limits_of(client: httpx.AsyncClient) -> httpx.Limits:
    """Read back the limits a client was actually built with."""
    for attr in ("_limits", "limits"):
        got = getattr(client, attr, None)
        if isinstance(got, httpx.Limits):
            return got
    transport = client._transport_for_url(httpx.URL("http://x"))
    pool = getattr(transport, "_pool", None)
    if pool is not None:
        return httpx.Limits(
            max_connections=getattr(pool, "_max_connections", None),
            max_keepalive_connections=getattr(pool, "_max_keepalive_connections", None),
        )
    raise AssertionError("cannot determine the client's limits")


def test_httpx_defaults_would_be_too_small():
    """Pins the premise: the library default is below what this fleet needs.

    If httpx ever raises its defaults above the fleet's demand this test fails,
    and the explicit limits below become belt-and-braces rather than load-bearing
    -- which is worth knowing rather than discovering.
    """
    default = _limits_of(httpx.AsyncClient())
    assert (default.max_connections or 0) < MIN_MAX_CONNECTIONS, (
        f"httpx default max_connections is now {default.max_connections}, at or "
        f"above the {MIN_MAX_CONNECTIONS} this fleet needs"
    )


@pytest.mark.parametrize("broker_cls_path", [
    "src.broker.static_broker:StaticBroker",
    "src.broker.neural_broker:NeuralBroker",
])
def test_broker_client_is_sized_for_the_fleet(broker_cls_path, monkeypatch):
    """Both brokers, not just the one that happened to get the fix."""
    import asyncio
    import importlib

    mod_name, cls_name = broker_cls_path.split(":")
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)

    if cls_name == "StaticBroker":
        broker = cls(domain_id="d1", broker_id="b1")
    else:
        from src.broker.neural_broker import BrokerConfig
        broker = cls(BrokerConfig(domain_id="d1", broker_id="b1"))

    app = broker.build_app()
    # Run the app's startup hooks, which is where the client is created.
    async def _startup():
        for handler in app.router.on_startup:
            await handler()
    asyncio.run(_startup())

    client = broker._http_client
    assert client is not None, f"{cls_name} created no HTTP client at startup"
    limits = _limits_of(client)
    assert (limits.max_connections or 0) >= MIN_MAX_CONNECTIONS, (
        f"{cls_name} pool allows {limits.max_connections} connections; a "
        f"48-worker fleet needs at least {MIN_MAX_CONNECTIONS}. Under-sizing "
        f"this does not slow the broker down -- it makes the broker evict its "
        f"entire fleet as dead."
    )
    assert (limits.max_keepalive_connections or 0) >= MIN_KEEPALIVE, (
        f"{cls_name} keepalive pool is {limits.max_keepalive_connections}; "
        f"needs at least {MIN_KEEPALIVE}"
    )
