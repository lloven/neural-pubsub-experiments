"""Epoch log (07b:163): one JSONL line per (broker, epoch), each carrying its epoch index.

Lines live under ``<run_dir>/epochs-<domain>.jsonl``. A record holds what the
replay (V8) needs to rebuild W*(F), W*(P) and the posted welfare of the epoch:
capacities, committed work O_v, residuals and per-VM mean service times at the
tick; block recipes, exported counts, full counts and posted prices; RTT
minima and EWMA; peer-export ages; arrivals with their snapshot menus; the
decisions (admissions with each stage's VM, prices paid, VCG payments, reject
reasons); segment schedules, re-placements and releases (F-4, V9). The
clearer's ``exa`` line adds solver, integrality, ready domains, the clearing
time and VCG payments per agent (Decision.vcg_payment stays None there, so a
multi-request agent is never misattributed); its arrivals carry both the
original and the remaining deadline.

Rulings after V8: every decision logs ``price_age_ms`` (the age of the
snapshot prices it used); an arrival that buys a fragment logs its explicit
stage list, so the replay rebuilds the fragment recipe. The run manifest
(``<run_dir>/manifest.json``) records ``tokens_per_demand`` and each service
curve's sha256; the replay reads them there (a CLI flag only overrides).

JSON encoding: a block ("E1", "cb") is "E1/cb"; a stage key ("aggregate", 52)
is "aggregate:52"; ``read_epochs`` decodes both back.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

from src.pipeline.dag import Stage

Block = tuple[str, str]
StageKey = tuple[str, int]


def block_id(b: Block) -> str:
    return f"{b[0]}/{b[1]}"


def parse_block(s: str) -> Block:
    d, kind = s.split("/")
    return (d, kind)


def _key_id(k: StageKey) -> str:
    return f"{k[0]}:{k[1]}"


def _parse_key(s: str) -> StageKey:
    t, n = s.rsplit(":", 1)
    return (t, int(n))


def _enc_blocks(m: Mapping[Block, object]) -> dict:
    return {block_id(b): v for b, v in m.items()}


def _dec_blocks(m: Mapping[str, object]) -> dict:
    return {parse_block(b): v for b, v in m.items()}


@dataclass(frozen=True)
class MenuEntry:
    route_id: str
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class Arrival:
    req_id: str
    agent_id: str
    template: str
    origin: str
    value: float
    deadline_ms: float
    sovereign: bool
    menu: list[MenuEntry]  # admissible routes at the tick-k snapshot
    parent_id: Optional[str] = None
    deadline_orig_ms: Optional[float] = None  # EXA: the offered deadline; deadline_ms is then the remaining one
    t_arrival: Optional[float] = None  # host clock at arrival: the replay's arrival order across ingresses
    stages: Optional[tuple[Stage, ...]] = None  # a fragment's explicit appended stage list (W5); None otherwise


@dataclass(frozen=True)
class Decision:
    req_id: str
    route_id: Optional[str]  # None = rejected
    price_paid: Optional[float]
    vcg_payment: Optional[float]
    reject_reason: Optional[str]
    stage_vms: dict[str, str] = field(default_factory=dict)  # stage_id -> VM committed to O_v
    price_age_ms: Optional[float] = None  # decision time minus the tick of the oldest snapshot price it used
    peer_export_age_ms: dict[str, float] = field(default_factory=dict)  # V4: per peer, decision time minus its latest Export's tick
    t_admit: Optional[float] = None  # centralised arms (B1-v2, rr-global): host clock at the commit to O_v; None if rejected


@dataclass(frozen=True)
class EpochRecord:
    run_id: str
    domain: str
    epoch: int
    t_tick: float
    epoch_s: float = 2.0
    capacity_s: dict[str, float] = field(default_factory=dict)        # C_v = P*_v x Delta
    outstanding_s: dict[str, float] = field(default_factory=dict)     # O_v at the tick
    residuals_s: dict[str, float] = field(default_factory=dict)       # C_v - O_v, floored at 0
    service_s: dict[str, dict[StageKey, float]] = field(default_factory=dict)  # s-hat per VM and key
    recipes: dict[Block, list[Counter]] = field(default_factory=dict)
    export: dict[Block, int] = field(default_factory=dict)
    full: dict[Block, int] = field(default_factory=dict)              # R-4: used + export at the tick
    prices: dict[Block, float] = field(default_factory=dict)
    used: dict[Block, int] = field(default_factory=dict)              # R-4: admitted, unreleased pipelines at the tick
    export_exact: dict[Block, bool] = field(default_factory=dict)     # False = certified fallback (time or mix budget)
    rtt_min_ms: dict[str, float] = field(default_factory=dict)
    rtt_ewma_ms: dict[str, float] = field(default_factory=dict)
    peer_export_age_ms: dict[str, float] = field(default_factory=dict)
    arrivals: list[Arrival] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)
    replacements: list[dict] = field(default_factory=list)
    releases: list[dict] = field(default_factory=list)
    loadavg: tuple[float, ...] = ()
    weights: tuple[float, ...] = ()                                   # F2 split weights (logged tie rule)
    # EXA clearer line only (V6 rulings): None on host lines and on older logs.
    integral: Optional[bool] = None                                   # False = fractional LP vertex, milp decided
    solver: Optional[str] = None                                      # "linprog" or "milp"
    ready: Optional[list[str]] = None                                 # domains whose export arrived in the wait cap
    t_clear: Optional[float] = None
    vcg_payments: dict[str, float] = field(default_factory=dict)      # agent id -> Clarke payment (agent level)
    # V10: the run's ablation switches (env name -> value) and each block's reserve price (g = 1 at u = 0),
    # which FED0 ingresses price C at and PX0 holds for the whole run. Empty on older logs.
    flags: dict[str, str] = field(default_factory=dict)
    reserve_prices: dict[Block, float] = field(default_factory=dict)
    # SL (V10s ruling 3): the host's posted price per stage type; every SL line is outside the proved region.
    stage_type_posted_price: dict[str, float] = field(default_factory=dict)
    outside_proved_region: Optional[bool] = None
    # Batched baselines (CBBA, HBA) on an edge line: the epoch's control-plane cost (control_ms, messages, ...).
    control: dict = field(default_factory=dict)
    # 12-PLAN ruling 1: the epochs skipped just before this tick (an overrun tick's missed epochs). Empty on older logs.
    skipped_epochs: list[int] = field(default_factory=list)
    stale_peers: list[str] = field(default_factory=list)  # peers (central arms: VMs) excluded as stale this epoch
    # G-c (planning/16 section 2 item 5): every change to the host's ledger O_v since the previous tick, in order,
    # each with its host-clock time: commit (stage id -> [vm, mean seconds]), complete, revoke, uncommit, release.
    ledger: list[dict] = field(default_factory=list)
    # EXA-I (exa line only): the sub clearing's index j (start(k) + j x I), 0 for the tick clearing; None on host
    # lines and older exa lines. The exa line's ``export`` is then the counts the clearing cleared against.
    sub: Optional[int] = None


REPLAY_FIELDS = ("epoch", "domain", "capacity_s", "outstanding_s", "residuals_s", "service_s", "recipes",
                 "export", "full", "prices", "used", "export_exact", "rtt_min_ms", "arrivals", "decisions", "releases")


_BLOCK_FIELDS = ("export", "full", "prices", "used", "export_exact", "reserve_prices")


def to_json(r: EpochRecord) -> dict:
    d = dataclasses.asdict(r)
    d["service_s"] = {v: {_key_id(k): s for k, s in t.items()} for v, t in r.service_s.items()}
    d["recipes"] = {block_id(b): [{_key_id(k): n for k, n in c.items()} for c in cs] for b, cs in r.recipes.items()}
    for f in _BLOCK_FIELDS:
        d[f] = _enc_blocks(getattr(r, f))
    for a in d["arrivals"]:
        for m in a["menu"]:
            m["blocks"] = [block_id(b) for b in m["blocks"]]
    return d


def from_json(d: dict) -> EpochRecord:
    d = dict(d)
    d["service_s"] = {v: {_parse_key(k): s for k, s in t.items()} for v, t in d["service_s"].items()}
    d["recipes"] = {parse_block(b): [Counter({_parse_key(k): n for k, n in c.items()}) for c in cs]
                    for b, cs in d["recipes"].items()}
    for f in _BLOCK_FIELDS:
        d[f] = _dec_blocks(d.get(f, {}))
    d["arrivals"] = [Arrival(**{**a, "menu": [MenuEntry(m["route_id"], tuple(parse_block(b) for b in m["blocks"]))
                                              for m in a["menu"]],
                                "stages": None if a.get("stages") is None else tuple(Stage(**x) for x in a["stages"])})
                     for a in d["arrivals"]]
    d["decisions"] = [Decision(**x) for x in d["decisions"]]
    d["loadavg"], d["weights"] = tuple(d["loadavg"]), tuple(d["weights"])
    return EpochRecord(**d)


class EpochLog:
    """Appends one line per epoch to ``<run_dir>/epochs-<domain>.jsonl``."""

    def __init__(self, run_dir, domain: str) -> None:
        self.path = Path(run_dir) / f"epochs-{domain}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: EpochRecord) -> None:
        if not isinstance(record.epoch, int) or isinstance(record.epoch, bool):
            raise ValueError(f"epoch index must be an int, got {record.epoch!r}")
        with self.path.open("a") as f:
            f.write(json.dumps(to_json(record), sort_keys=True) + "\n")


def read_epochs(path) -> list[EpochRecord]:
    return [from_json(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def read_run(run_dir) -> list[EpochRecord]:
    """Every domain's records, merged by epoch index (then domain)."""
    recs = [r for p in sorted(Path(run_dir).glob("epochs-*.jsonl")) for r in read_epochs(p)]
    return sorted(recs, key=lambda r: (r.epoch, r.domain))


def export_message(domain: str, epoch: int, t_sent: float, counts: Mapping[Block, int], full: Mapping[Block, int],
                   prices: Mapping[Block, float], rtt_min_ms: Mapping[str, float],
                   rtt_ewma_ms: Mapping[str, float], reserve: Mapping[Block, float] = {}) -> dict:
    """The /v2/export body (07b:87), tagged with the epoch index; ``reserve`` is each block's reserve price (FED0)."""
    return {"domain_id": domain, "epoch": epoch, "t_sent": t_sent,
            "blocks": {block_id(b): {"count": n, "full": full.get(b), "price": prices.get(b), "reserve": reserve.get(b)}
                       for b, n in counts.items()},
            "rtt_min_ms": dict(rtt_min_ms), "rtt_ewma_ms": dict(rtt_ewma_ms)}


# ------------------------------------------------------------------ run manifest

MANIFEST = "manifest.json"


def record_run_inference(manifest: dict, *, tokens_per_demand: float, service_curves: Mapping[str, object]) -> dict:
    """Write the service-time knob and each VM's service-curve file sha256 into the manifest."""
    manifest["tokens_per_demand"] = tokens_per_demand
    manifest["service_curve_sha256"] = {vm: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                        for vm, p in service_curves.items()}
    return manifest


def write_manifest(run_dir, manifest: dict) -> None:
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True))


FLAGS = "flags.json"


def write_flags(run_dir, record: Mapping[str, object]) -> None:
    """Merge ``record`` into the run's flags record (C-S7), keeping keys other packages wrote."""
    p = Path(run_dir) / FLAGS
    p.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**old, **record}, indent=1, sort_keys=True))


def read_manifest(run_dir) -> dict:
    p = Path(run_dir) / MANIFEST
    return json.loads(p.read_text()) if p.exists() else {}
