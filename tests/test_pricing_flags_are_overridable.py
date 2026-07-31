"""The market's pricing switches must be reachable from outside the platform.

The broker already reads ``MARKET_LOAD_AWARE`` and ``DYNAMIC_BIDDING`` from the
environment as CLI defaults, so the mechanism is documented as switchable
without a platform change. It was not: the ablation compose set both to a
literal ``true`` in its ``environment:`` block, which wins over anything the
caller exports, so no deployment could turn either off.

That is the same defect class as ``WORKER_PROCESSING_SPEED`` -- a parameter
documented as reachable from outside that a compose file quietly pins -- and it
matters because an ablation of the congestion-pricing term is exactly the
experiment the study now needs.

The fix must be INERT: unset, both flags still render ``true``, so every number
already published from this compose stands.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
COMPOSE = REPO / "deploy" / "docker-compose.vm-ablation.yaml"
FLAGS = ("MARKET_LOAD_AWARE", "DYNAMIC_BIDDING")


def _broker_env_block() -> str:
    """The broker service's environment: block, as raw text."""
    text = COMPOSE.read_text()
    start = text.index("\n  broker:")
    nxt = text.index("\n  worker-0:", start)
    return text[start:nxt]


@pytest.mark.parametrize("flag", FLAGS)
def test_the_flag_is_not_pinned_to_a_literal(flag):
    block = _broker_env_block()
    assert f"- {flag}=true" not in block and f"- {flag}=false" not in block, (
        f"{flag} is pinned to a literal in the broker's environment block; a "
        f"caller that exports {flag} cannot override it, so the pricing term "
        f"cannot be ablated without editing the platform"
    )


@pytest.mark.parametrize("flag", FLAGS)
def test_the_flag_interpolates_with_a_true_default(flag):
    block = _broker_env_block()
    assert re.search(rf"- {flag}=\$\{{{flag}:-true\}}", block), (
        f"{flag} must interpolate from the caller with a `true` default, so "
        f"that leaving it unset reproduces every run already collected"
    )


def _render(env: dict[str, str] | None) -> str:
    """Render the compose file the way Docker will, with a given environment."""
    base = {
        **os.environ,
        "BROKER_DOMAIN": "d1", "PEER_URL_1": "http://x", "PEER_URL_2": "http://y",
        "PEER_URL_3": "http://z", "VM_IP": "127.0.0.1", "WORKER_SLICE": "flat",
    }
    base.update(env or {})
    out = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config"],
        env=base, capture_output=True, text=True, timeout=120,
    )
    if out.returncode != 0:
        pytest.skip(f"docker compose config unavailable: {out.stderr[:200]}")
    return out.stdout


@pytest.mark.integration
def test_unset_renders_true_so_the_existing_corpus_is_reproduced():
    rendered = _render(None)
    for flag in FLAGS:
        assert re.search(rf"{flag}:\s*[\"']?true[\"']?", rendered), (
            f"{flag} does not render true when unset; the existing corpus was "
            f"collected with it on, and every published number depends on that"
        )


@pytest.mark.integration
def test_the_caller_can_switch_both_off():
    rendered = _render({"MARKET_LOAD_AWARE": "false", "DYNAMIC_BIDDING": "false"})
    for flag in FLAGS:
        assert re.search(rf"{flag}:\s*[\"']?false[\"']?", rendered), (
            f"{flag} could not be switched off from the caller's environment"
        )
