"""V4 (07b; C-S7): every broker serves its resolved run flags read-only on ``GET /config``."""

import asyncio

import pytest

from src.market.ablation import Flags
from tests.federation_http import Fed, TPD


@pytest.fixture(autouse=True)
def _current_loop_after():
    """asyncio.run leaves the main thread without a current loop; later tests that call get_event_loop need one."""
    yield
    asyncio.set_event_loop(asyncio.new_event_loop())


def test_config_endpoint_dumps_resolved_flags():
    async def go():
        flags = Flags.from_env({"ALLOCATOR": "exact", "PRICES": "fixed", "GOVERNANCE": ""})
        fed = Fed(flags=flags, workers=())
        r = await fed.client.get("http://c/config")
        assert r.status_code == 200
        cfg = r.json()
        assert cfg["flags"] == flags.record() == {**Flags().record(), "ALLOCATOR": "exact", "PRICES": "fixed"}
        assert (cfg["domain"], cfg["role"], cfg["clearer"]) == ("C", "cloud", "C")
        assert (cfg["epoch_t0"], cfg["epoch_s"], cfg["tokens_per_demand"]) == (1000.0, 2.0, TPD)
        assert cfg["capacity_s"] == {"vm3": 0.25, "vm4": 0.25}  # its own VMs only
        assert cfg["peers"] == {"E1": "http://e1", "E2": "http://e2"}
        e1 = (await fed.client.get("http://e1/config")).json()
        assert (e1["role"], e1["clearer"], e1["vms"]) == ("edge", "C", ["vm1"])
        for k in ("ttl_s", "onset", "max_factor", "count_budget_s", "rtt_k", "rtt_probes", "device_s_per_demand",
                  "light_s_per_demand", "cbba_max_rounds", "cbba_parallelism", "run_id", "run_dir"):
            assert k in e1, k
        assert (await fed.client.post("http://c/config")).status_code == 405
        await fed.close()

    asyncio.run(go())
