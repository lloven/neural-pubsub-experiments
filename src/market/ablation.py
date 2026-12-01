"""Ablation switches of 15 section 3.3, one per arm, read from the section 3.3 flag names (V10).

| Arm  | Flag                       | Behaviour (where)                                                  |
|------|----------------------------|--------------------------------------------------------------------|
| MKT0 | ``ALLOCATOR=capacity_first_fit`` | ``CapacityFirstFitAllocator`` (allocators)                   |
| DEPF | ``ALLOCATOR=posted_first_fit`` | ``PostedFirstFitAllocator``: MKT0's route, DEP's value test (allocators) |
| DEPR | ``ALLOCATOR=posted_random_fit`` | ``PostedRandomFitAllocator``: DEPF, overflow to a random edge with room |
| FED0 | ``FEDERATION=off``         | origin-route menus only; every block at its posted price (admission) |
| LED0 | ``RESERVATION_LEDGER=off`` | no hold, no within-epoch decrement (``DomainHost.reserve``)        |
| GOV0 | ``GOVERNANCE=off``         | caps off the menus; would-be violations counted (admission)        |
| PX0  | ``PRICES=fixed``           | block prices at reserve for the whole run (``DomainHost.tick``)    |
| DEPF-X, DEPR-X | the base arm's flag plus X's (X = GOV0, PX0, LED0, FED0) | both apply: the fields are independent |
| SL2  | ``ARM=SL2``                | stage items on the v2 broker (``market.stage_level``; V10s ruling 3) |
| DEPR-SL | ``ARM=SL2`` + DEPR's allocator | stage items in DEPR's origin-first order (``stage_level.plan(depr=True)``) |
| SPLIT0 | ``SPLIT=equal``          | an edge's F2 counts split equally, not by offered shares (``DomainHost.tick``) |

``ARM`` takes "" or "SL2" only: any other value is refused (the v1-path SL is a placement of the v1 broker, not a
v2 switch, so it never runs as DEP under a misleading label).

``DATA_PLANE=direct|broker`` (default ``direct``) selects the data plane of every arm (the
DomainBroker's worker-to-worker route plan, or the broker-dispatched path); it is recorded like the switches.
``CENTRE_DOMAIN=third_party|host`` (default ``third_party``) is the analysis view of a centralised arm's broker in
the cross-domain information metric (``analyze_v2.traffic_summary``), recorded the same way.

F2-off is not built (12:103; 15 F-8). ``ALLOCATOR=exact`` selects the batched arm,
``cbba`` and ``hormone`` are later packages. Every switch is written to the run's
``flags.json`` (C-S7, ``epoch_log.write_flags``) and to every tick line of the epoch log.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Mapping

_VALUES = {
    "allocator": ("posted", "exact", "capacity_first_fit", "posted_first_fit", "posted_random_fit", "cbba", "hormone"),
    "federation": ("on", "off"),
    "reservation_ledger": ("on", "off"),
    "governance": ("on", "off"),
    "prices": ("posted", "fixed"),
    "data_plane": ("direct", "broker"),
    "centre_domain": ("third_party", "host"),
    "room": ("live", "tick"),
    "arm": ("", "SL2"),
    "split": ("offered", "equal"),
}


@dataclass(frozen=True)
class Flags:
    allocator: str = "posted"
    federation: str = "on"
    reservation_ledger: str = "on"
    governance: str = "on"
    prices: str = "posted"
    arm: str = ""  # "SL2": the v2 stage-level arm, outside the proved region (src.market.stage_level)
    # 12-PLAN section 13 package 1: "direct" = workers forward stage outputs to the next reserved worker; "broker" =
    # every stage dispatched by its host broker. A run-level switch, not an arm: every arm runs on either plane.
    data_plane: str = "direct"
    # 12-PLAN section 13 package 2: the domain of a centralised arm's broker in the cross-domain information metric,
    # read by the analysis only: "third_party" (headline; every message to the centre crosses) or "host" (the
    # centre counts as the domain of its VM, a sensitivity view)
    centre_domain: str = "third_party"
    # The counts a posted rule's room test reads: "live" = its own blocks' current budget and a peer's last Export less
    # its own admissions onto it, re-choosing after a refusal; "tick" = the tick counts, a refusal rejects (the rule
    # of runs that predate the switch, whose logs carry no ROOM).
    room: str = "live"
    # The edge's F2 split: "offered" = the previous epoch's offered shares (DEP); "equal" = (1, 1) (SPLIT0).
    split: str = "offered"

    def __post_init__(self) -> None:
        for name, allowed in _VALUES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name.upper()}={getattr(self, name)!r}; expected one of {allowed}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Flags":
        """An unset or empty variable (the composes' ``${X:-}``) takes the default."""
        return cls(**{f.name: env.get(f.name.upper()) or f.default for f in fields(cls)})

    def record(self) -> dict[str, str]:
        """The env-name -> value record written to ``flags.json`` and the epoch log."""
        return {f.name.upper(): getattr(self, f.name) for f in fields(self)}

    mkt0 = property(lambda self: self.allocator == "capacity_first_fit")
    depf = property(lambda self: self.allocator == "posted_first_fit")
    depr = property(lambda self: self.allocator == "posted_random_fit")
    fed0 = property(lambda self: self.federation == "off")
    led0 = property(lambda self: self.reservation_ledger == "off")
    tick_room = property(lambda self: self.room == "tick")
    gov0 = property(lambda self: self.governance == "off")
    px0 = property(lambda self: self.prices == "fixed")
    sl = property(lambda self: self.arm == "SL2")
    split0 = property(lambda self: self.split == "equal")
