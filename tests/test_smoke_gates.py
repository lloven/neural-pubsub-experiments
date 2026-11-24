"""Gates on the first 5GTN smoke's evidence. Fixtures in tests/fixtures/smoke are its run files trimmed: tick lines
with arrivals, decisions, segments and ledgers emptied; traffic logs cut to their Export rows; the partition run's
generator rows of epochs 210-232. The partition run predates faults.json: its faults.json is reconstructed from VM1's
tc-agent.log (POST /isolate at 09:31:17Z, POST /heal at 09:33:18Z).

Fault-aware: a partition's cut pairs are exempt from the Export-row check and the post-error check only inside the
recorded fault window [cut epoch, heal epoch + 1]; everything else stays strict. Non-vacuity: a gate never passes
on empty data (HBA admitted 0 of 275 and SL2 counted 0 measured epochs, and both passed).
"""

import csv
import json
import shutil
from pathlib import Path

import pytest

from scripts import testbed_sequence as ts
from scripts.replay import gates
from src.market.routes import load_topology
from src.measurement.epoch_log import read_run

FIX = Path(__file__).resolve().parent / "fixtures" / "smoke"
TOPO = load_topology(Path(__file__).resolve().parents[1] / "deploy" / "topology.yaml")
EDGES = set(TOPO.edges)
# the testbed's own verdict on the partition run (gates.json, smoke.log line 553)
# the late receivers' rows read as stalls, over STALL_SHARE of the fixture's 21 checks, so they still fail
TESTBED_TRAFFIC = ["C epoch 189: 1 Export rows, 2 peers", "E1 epoch 189: 1 Export rows, 2 peers",
                   "C epoch 190: no Export row to E1, which ticked 1.546 s late (push timeout 0.5 s)",
                   "E1 epoch 190: no Export row to C, which ticked 1.036 s late (push timeout 0.5 s)",
                   "E1 epoch 245: no Export row to C, which ticked 1.152 s late (push timeout 0.5 s)"]


@pytest.fixture
def partition(tmp_path):
    d = tmp_path / "partition"
    shutil.copytree(FIX / "partition", d)
    return d


def _window(d):
    m = json.loads((d / "manifest.json").read_text())
    return gates.fault_window(d, TOPO, m["epoch_t0"], m["epoch_s"])


def _drop_export(d, sender, receiver, tag):
    p = d / f"traffic-{sender}.csv"
    with p.open() as f:
        rows = list(csv.DictReader(f))
    keep = [x for x in rows if not (x["sender"] == sender and x["receiver"] == receiver and x["tag"] == str(tag)
                                   and x["dir"] == "req")]
    assert len(keep) == len(rows) - 1
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep)


# ---------------------------------------------------------------- the fault window


def test_fault_window_is_the_cut_pairs_from_cut_epoch_to_heal_epoch_plus_one(partition):
    w = _window(partition)
    assert w["pairs"] == {frozenset({"E1", "C"})}
    assert w["epochs"] == (188, 250)  # cut 09:31:17Z = epoch 188.5, heal 09:33:18Z = epoch 249.0


def test_no_fault_record_no_window(partition):
    (partition / "faults.json").unlink()
    assert _window(partition) is None
    assert ts.fault_failures({"failure_injection": True}, partition) == ["fault injected but no faults.json"]
    assert ts.fault_failures({"failure_injection": False}, partition) == []


def test_a_kill_record_has_no_cut_window_and_passes(partition):
    (partition / "faults.json").write_text('{"fault_at_s": 200.0, "events": []}')  # a worker kill cuts no pair
    assert _window(partition) is None
    assert ts.fault_failures({"failure_injection": True}, partition) == []


# ---------------------------------------------------------------- traffic gate


def test_traffic_gate_without_the_window_is_the_testbeds_verdict(partition):
    # less epoch 245's late receiver: after the generators' end (epoch 228), outside the offered window
    assert gates.g_traffic(partition)["failures"] == TESTBED_TRAFFIC[:4]


def test_traffic_gate_checks_the_offered_window_only(partition):
    """An Export serves the arrivals of its epoch: before the generators' t0 and after their end (t0 + warmup +
    measurement, epoch 228 here) none arrive, and the runner launches and stops containers then (E-S K4M3 Delta 2:
    a whole-host stall at epoch 235, 162 of 240 rows, 4 epochs after the generators' end)."""
    _drop_export(partition, "E1", "E2", 245)
    _drop_export(partition, "E1", "E2", 186)
    assert sorted(gates.g_traffic(partition)["failures"]) == sorted(TESTBED_TRAFFIC[:4]
                                                                    + ["E1 epoch 186: 1 Export rows, 2 peers"])


def test_traffic_gate_exempts_the_cut_pair_inside_the_window(partition):
    assert gates.g_traffic(partition, window=_window(partition))["failures"] == []


def test_traffic_gate_stays_strict_for_the_other_pairs_inside_the_window(partition):
    _drop_export(partition, "E1", "E2", 189)
    assert gates.g_traffic(partition, window=_window(partition))["failures"] == [
        "E1 epoch 189: 0 Export rows to E2 (cut pairs exempt)"]


def test_traffic_gate_stays_strict_for_the_cut_pair_outside_the_window(partition):
    _drop_export(partition, "E1", "C", 186)
    assert gates.g_traffic(partition, window=_window(partition))["failures"] == [
        "E1 epoch 186: 1 Export rows, 2 peers"]


# ---------------------------------------------------------------- post errors


def test_post_errors_at_a_cut_origin_inside_the_window_are_exempt(partition):
    assert ts.post_errors(partition, None) == (22, 0)  # the testbed's 22 (ReadTimeout at E1, epochs 216-228)
    assert ts.post_errors(partition, _window(partition)) == (0, 22)


def test_post_errors_outside_the_window_still_count(partition):
    p = partition / "gen-E1.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    err = next(r for r in rows if "error" in r)
    err["t_offered"] = 1792574700.0 + 2 * 150  # epoch 150, before the cut
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert ts.post_errors(partition, _window(partition)) == (1, 21)


# ---------------------------------------------------------------- non-vacuity


def _vac(name, **over):
    d = FIX / name
    g = json.loads((d / "gates.json").read_text())
    man = json.loads((d / "manifest.json").read_text())
    row = {**g["summary"], **over.pop("row", {})}
    kw = dict(arm=g["arm"], rho=1.3, expected_epochs=man["measurement_s"] / man["epoch_s"], edges=EDGES)
    return ts.non_vacuity(row, g["report"], read_run(d), **{**kw, **over})


def test_hba_smoke_run_fails_non_vacuity():
    fails = _vac("hba")
    assert fails == ["vacuous: admitted 0 of 275 offered at rho 1.3",
                     "vacuous: G-a checked 0 epochs", "vacuous: G-d checked 0 epochs",
                     "vacuous: G-b checked 0 stage rows",
                     "vacuous: HBA counter cbra_steps on 0 of 41 measured edge tick lines"]


def test_cbba_smoke_run_is_not_vacuous():
    assert _vac("cbba") == []


def test_sl2_measured_epochs_come_from_its_tick_lines_not_the_replay():
    """SL2 is not replayed (stage items outside P1's proved region), so the replay's 0 epochs is not its count."""
    d = FIX / "sl2"
    g = json.loads((d / "gates.json").read_text())
    assert g["summary"]["epochs"] == 0
    assert _vac("sl2") == ["vacuous: 0 measured epochs, under 50% of the 15 expected"]
    n = ts.measured_epochs(read_run(d), g["summary"]["k0"])
    assert n >= 15 and _vac("sl2", row={"epochs": n}) == []


def test_no_admission_is_fine_below_half_load():
    assert not any("admitted" in f for f in _vac("hba", rho=0.3))


def test_exa_without_r5_epochs_is_vacuous():
    assert "vacuous: EXA R-5 counted 0 EXA epochs" in _vac("cbba", arm="EXA", r5={"exa_epochs": 0})
    assert "vacuous: EXA R-5 counted 0 EXA epochs" not in _vac("cbba", arm="EXA", r5={"exa_epochs": 40})


def _hba_lines(steps_by_epoch):
    from types import SimpleNamespace
    return [SimpleNamespace(domain=d, epoch=k, control={} if s is None else {"arm": "hormone", "cbra_steps": s})
            for k, s in steps_by_epoch.items() for d in ("E1", "E2")]


def test_hba_consensus_epoch_is_the_first_with_zero_rounds():
    lines = _hba_lines({**{k: 16 for k in range(18)}, **{k: 0 for k in range(18, 40)}})
    assert ts.hba_consensus_epoch(lines, EDGES) == 18
    assert ts.hba_consensus_epoch(_hba_lines({k: 16 for k in range(40)}), EDGES) is None


def test_hba_counter_check_holds_from_consensus_when_the_data_show_it():
    """The counter is required from the consensus epoch (when the data show one), else from the warm-up end."""
    row = {"admitted": 5, "offered": 9, "epochs": 30, "k0": 5}
    kw = dict(arm="HBA", rho=1.3, expected_epochs=30, edges=EDGES)
    late = _hba_lines({**{k: None for k in range(30)}, **{k: 16 for k in range(30, 32)}, **{k: 0 for k in range(32, 40)}})
    assert ts.non_vacuity(row, {}, late, **kw) == []  # missing on 50 of 70 lines from k0, none from consensus (32)
    never = _hba_lines({**{k: None for k in range(25)}, **{k: 16 for k in range(25, 40)}})
    assert ts.non_vacuity(row, {}, never, **kw) == [
        "vacuous: HBA counter cbra_steps on 30 of 70 measured edge tick lines"]  # no consensus: from k0 = 5


def test_traffic_gate_skips_the_first_common_tick_where_a_late_peer_is_not_yet_up(tmp_path):
    """kappa k4 on the testbed: C began ticking at epoch 9, after E1's and E2's epoch-9 Exports to it had
    failed; brokers start one after another as they stop one after another, so the first common tick
    is a boundary like the last. The fixture's epochs all precede the generators' t0 (epoch 24): with its
    manifest none is checked, without it the first-common-tick rule alone passes it."""
    run = Path(__file__).parent / "fixtures" / "smoke" / "startup"
    assert gates.g_traffic(run) == {"checks": 0, "failures": [], "warnings": []}
    shutil.copytree(run, tmp_path / "startup")
    (tmp_path / "startup" / "manifest.json").unlink()
    out = gates.g_traffic(tmp_path / "startup")
    assert out["failures"] == []
    assert out["checks"] > 0



def test_a_push_lost_to_a_stalled_receiver_is_a_warning_not_a_failure(monkeypatch):
    """E-A EXA rho 0.8 seed 105 on the testbed: E2's broker ticked epoch 135 0.58 s late, past the Delta/4 push
    timeout, so C's and E1's epoch-135 Exports to it timed out unlogged (by design: a push must not hold the tick).
    A lone stall is a warning, as in G-d; a receiver that stalls on over STALL_SHARE of the checked epochs fails
    (the fixture keeps 7 checked epochs of the run's 406, so its one stall is over the 1% default)."""
    run = Path(__file__).parent / "fixtures" / "smoke" / "stall"
    stalls = ["C epoch 135: no Export row to E2, which ticked 0.576 s late (push timeout 0.375 s)",
              "E1 epoch 135: no Export row to E2, which ticked 0.576 s late (push timeout 0.375 s)"]
    assert gates.g_traffic(run) == {"checks": 21, "failures": stalls, "warnings": []}
    monkeypatch.setattr(gates, "STALL_SHARE", 0.2)
    assert gates.g_traffic(run) == {"checks": 21, "failures": [], "warnings": stalls}

# ---------------------------------------------------------------- broker kill


def _kill(d, origins, epoch):  # the injector's record of a broker kill at ``epoch`` (fixture: t0 1792574700, 2 s)
    (d / "faults.json").write_text(json.dumps({"fault_at_s": 200.0, "events": [
        {"broker_kill": "deploy-broker-1", "origins": origins, "t": 1792574700.0 + 2 * epoch}]}))


def test_a_broker_kill_is_recorded_and_cuts_no_pair(partition):
    _kill(partition, ["E1"], 200)
    assert ts.broker_kill(partition) == ({"E1"}, 1792575100.0)
    assert _window(partition) is None and ts.fault_failures({"failure_injection": True}, partition) == []
    (partition / "faults.json").write_text('{"fault_at_s": 200.0, "events": []}')  # a worker kill
    assert ts.broker_kill(partition) is None


def test_post_errors_at_a_killed_brokers_origin_after_the_kill_are_exempt(partition):
    kill = ({"E1"}, 1792574700.0 + 2 * 200)  # the 22 errors are E1's, epochs 216-228
    assert ts.post_errors(partition, None, kill) == (0, 22)
    assert ts.post_errors(partition, None, ({"E2"}, kill[1])) == (22, 0)  # another origin's broker
    assert ts.post_errors(partition, None, ({"E1"}, 1792574700.0 + 2 * 220)) == (5, 17)  # errors before the kill count


def test_a_kill_of_every_origins_broker_expects_epochs_only_up_to_the_kill():
    man = {"measurement_s": 600, "epoch_s": 1.5}
    assert ts.expected_epochs(man, 1000.0, None, {"E1", "E2"}) == 400
    assert ts.expected_epochs(man, 1000.0, ({"E2"}, 1200.0), {"E1", "E2"}) == 400  # E1 and C still tick
    assert ts.expected_epochs(man, 1000.0, ({"E1", "E2"}, 1200.0), {"E1", "E2"}) == pytest.approx(200 / 1.5)


def test_replay_failures_are_exempt_only_while_peers_may_still_hold_the_killed_brokers_export():
    """A peer stays on menus until silent STALE_PEER_EPOCHS x Delta, so the epochs from the kill to that bound may
    admit on the dead broker's last export, which no tick line records (campaign: E1 admitted onto E1/E2/eo at
    epoch 318 on E2's 229 ms old export; E2 died in epoch 317). V-1 and V-6 there are exempt, nothing else."""
    from types import SimpleNamespace as R
    rs = [R(epoch=k, failures=["V-1 x", "V-6 y", "V-2 z"]) for k in (316, 317, 320, 321)]
    kill = ({"E2"}, 1000.0 + 317.5 * 1.5)  # epoch_t0 1000, Delta 1.5: the kill falls in epoch 317
    assert ts.exempt_kill_replay(rs, kill, epoch_t0=1000.0, epoch_s=1.5, stale_epochs=2) == 4
    assert [r.failures for r in rs] == [["V-1 x", "V-6 y", "V-2 z"], ["V-2 z"], ["V-2 z"],
                                        ["V-1 x", "V-6 y", "V-2 z"]]
    assert ts.exempt_kill_replay(rs, None, epoch_t0=1000.0, epoch_s=1.5, stale_epochs=2) == 0


def test_a_push_sent_but_unreplied_within_the_push_timeout_is_a_stall_of_its_sender(monkeypatch, tmp_path):
    """E-S DEP K2M7 Delta 2 seed 105: C1 pushed its epoch-227 Export to 15 peers at once and E5's reply came after
    the Delta/4 push timeout (C1's loop, not E5's tick, was late). The request row with no reply row is a stall of
    the sender, warned and capped by STALL_SHARE like a late receiver; a push with no request row still fails."""
    run = tmp_path / "stall"
    shutil.copytree(Path(__file__).parent / "fixtures" / "smoke" / "stall", run)
    with (run / "traffic-C.csv").open("a") as f:  # C's epoch-135 push to E2: sent, no reply
        f.write("1793117105.6,135,135,exact,C,E2,/v2/export,control,req,991,7,39,,\n")
    timed_out = "C epoch 135: Export to E2 sent, no reply within the push timeout 0.375 s"
    late = "E1 epoch 135: no Export row to E2, which ticked 0.576 s late (push timeout 0.375 s)"
    out = gates.g_traffic(run)
    assert out["checks"] == 21 and sorted(out["failures"]) == sorted([timed_out, late]) and out["warnings"] == []
    monkeypatch.setattr(gates, "STALL_SHARE", 0.2)
    out = gates.g_traffic(run)
    assert out["failures"] == [] and sorted(out["warnings"]) == sorted([timed_out, late])



def test_pushes_a_receiver_left_unanswered_are_its_stall_not_its_senders(monkeypatch, tmp_path):
    """E-S EXA W0 rho 1.3 K4M3 Delta 1 seed 104 (two-host split): in 8 epochs C1 answered none or few of its 15
    peers' Exports within the push timeout; charged to each sender, the stalls put E2 at 7 epochs, over the cap,
    though every line named C1 and each sender had only that one push unanswered. An unanswered push is the stall of
    the end that left more pushes unanswered that epoch (the receiver its inbound, the sender its own); a tie stays
    the sender's. Here E2, E1 and C each answer neither peer in one epoch (132, 133,
    134), on top of E2's late tick at 135: by receiver C 1, E1 1, E2 2 stall epochs, under a cap of 2.1 (0.3 of
    7 checked); by sender E2 would be charged 3."""
    run = tmp_path / "stall"
    shutil.copytree(Path(__file__).parent / "fixtures" / "smoke" / "stall", run)
    deaf = {132: "E2", 133: "E1", 134: "C"}
    for p in ("C", "E1", "E2"):
        f = run / f"traffic-{p}.csv"
        f.write_text("".join(x for x in f.read_text().splitlines(True) if not (
            x.split(",")[6:7] == ["/v2/export"] and x.split(",")[8] == "resp" and x.split(",")[5] == p
            and deaf.get(int(x.split(",")[1] or 0)) == x.split(",")[4])))
    monkeypatch.setattr(gates, "STALL_SHARE", 0.3)
    out = gates.g_traffic(run)
    assert out["failures"] == []
    assert "C epoch 132: Export to E2 sent, no reply within the push timeout 0.375 s; E2 left 2 of its 2 peers " \
           "unanswered, its stall" in out["warnings"]
    assert len([w for w in out["warnings"] if "no reply" in w]) == 6


def test_a_push_lost_by_a_stalled_sender_is_a_warning_when_its_peers_saw_the_stall(monkeypatch, tmp_path):
    """E-S EXA W4 rho 1.1 K2M7 Delta 1 seed 101: at epochs 428 and 436 C1's loop answered none of its peers' Exports
    within the push timeout and 3 of its own 15 pushes timed out before going out whole, leaving no row. A missing row is a stall of its sender when most of
    the sender's peers pushed to it that epoch and got no reply in time, warned and capped by STALL_SHARE; without
    that evidence it still fails."""
    run = tmp_path / "stall"
    shutil.copytree(Path(__file__).parent / "fixtures" / "smoke" / "stall", run)

    def drop(name, keep):
        f = run / name
        f.write_text("".join(x for x in f.read_text().splitlines(True) if keep(x.split(","))))

    drop("traffic-C.csv", lambda x: not (x[1] == "133" and {x[4], x[5]} == {"C", "E2"}))  # C's push to E2: no row
    out = gates.g_traffic(run)
    assert "C epoch 133: 1 Export rows, 2 peers" in out["failures"]  # no evidence C stalled: a lost push
    for e in ("E1", "E2"):  # E1's and E2's epoch-133 pushes to C: sent, no reply
        drop(f"traffic-{e}.csv", lambda x: not (x[1] == "133" and x[4] == "C" and x[5] == e and x[8] == "resp"))
    own = ("C epoch 133: no Export row to E2, its own loop stalled (2 of 2 peers' Exports to it unreplied within "
           "the push timeout 0.375 s)")
    sent = [f"{e} epoch 133: Export to C sent, no reply within the push timeout 0.375 s; C left 2 of its 2 peers "
            f"unanswered, its stall" for e in ("E1", "E2")]
    late = ["C epoch 135: no Export row to E2, which ticked 0.576 s late (push timeout 0.375 s)",
            "E1 epoch 135: no Export row to E2, which ticked 0.576 s late (push timeout 0.375 s)"]
    out = gates.g_traffic(run)
    assert sorted(out["failures"]) == sorted([own, *sent, *late]) and out["warnings"] == []  # over the 1% cap
    monkeypatch.setattr(gates, "STALL_SHARE", 0.3)
    out = gates.g_traffic(run)
    assert out["failures"] == [] and sorted(out["warnings"]) == sorted([own, *sent, *late])


def test_a_push_lost_by_the_clearer_while_its_clearing_overran_is_a_stall(monkeypatch, tmp_path):
    """E-S EXA W4 rho 1.1 K4M3 Delta 1 seed 101: C1's clearing line took 0.59 s at epoch 383 (0.2-0.3 s otherwise)
    and C1 pushed 9 of its 15 Exports, while only 2 peers' Exports to it went unreplied. The clearer's own line is
    the evidence: t_clear - t_tick spans its waits for the bids and the peers' Exports, so past the push timeout
    the Exports reached it late. A missing row of the broker that clears (the receiver of /v2/bids) in such an
    epoch is a stall of its sender, warned and capped by STALL_SHARE."""
    run = tmp_path / "stall"
    shutil.copytree(Path(__file__).parent / "fixtures" / "smoke" / "stall", run)
    f = run / "traffic-C.csv"
    f.write_text("".join(x for x in f.read_text().splitlines(True)
                         if not (x.split(",")[1] == "133" and {"C", "E2"} == set(x.split(",")[4:6]))))
    with (run / "traffic-E1.csv").open("a") as g:  # E1 bids at C: C is the clearer
        g.write("1793117100.6,133,133,exact,E1,C,/v2/bids,control,req,300,3,9,,\n")
    line = next(json.loads(x) for x in (run / "epochs-C.jsonl").read_text().splitlines() if json.loads(x)["epoch"] == 133)

    def clearing(took):
        (run / "epochs-exa.jsonl").write_text(json.dumps({**line, "domain": "exa", "t_clear": line["t_tick"] + took}) + "\n")

    clearing(0.2)  # within the push timeout: no evidence, a lost push
    assert "C epoch 133: 1 Export rows, 2 peers" in gates.g_traffic(run)["failures"]
    clearing(0.5)
    own = "C epoch 133: no Export row to E2, its clearing took 0.500 s (push timeout 0.375 s)"
    monkeypatch.setattr(gates, "STALL_SHARE", 0.3)
    out = gates.g_traffic(run)
    assert out["failures"] == [] and own in out["warnings"]
    # E-S EXA W4 rho 1.1 K2M7 Delta 1 seed 103: the clearer cleared the edges' first bids before its own first tick,
    # so that line has no t_tick and no measured clearing time; it is a start-up line, not a crash
    with (run / "epochs-exa.jsonl").open("a") as g:
        g.write(json.dumps({**line, "domain": "exa", "epoch": 1, "t_tick": None, "t_clear": line["t_tick"]}) + "\n")
    assert gates.g_traffic(run) == out
    # EXA-I: a sub clearing's line at the same tag is timed from its own t_tick (gates.exa_clearings); it never stands
    # in for the tick clearing's time, so the missing push stays the clearer's stall
    with (run / "epochs-exa.jsonl").open("a") as g:
        g.write(json.dumps({**line, "domain": "exa", "sub": 1, "t_tick": line["t_tick"] + 0.5,
                            "t_clear": line["t_tick"] + 0.6}) + "\n")
    assert gates.g_traffic(run) == out

def _ctl_lines(ctl_by_epoch):
    from types import SimpleNamespace
    return [SimpleNamespace(domain=d, epoch=k, control=dict(c)) for k, c in ctl_by_epoch.items() for d in ("E1", "E2")]


OVER = {"arm": "hormone", "overrun": True, "round": "h", "missing": ["E2"], "rejected": 3}


def test_an_overrun_round_counts_as_exercised_and_is_reported():
    """PI ruling (E-S HBA K2M7 Delta 2): HBA stays Algorithm 2; a round that overran its epoch is its measured scaling
    limit, so a line that logged the overrun is exercised (not vacuous), and the run reports the overrun share and
    the pods it rejected. A line with neither counter nor overrun is still idle."""
    row = {"admitted": 5, "offered": 9, "epochs": 30, "k0": 5}
    kw = dict(arm="HBA", rho=1.3, expected_epochs=30, edges=EDGES)
    over = _ctl_lines({**{k: {"arm": "hormone", "cbra_steps": 0} for k in range(0, 10)}, **{k: OVER for k in range(10, 40)}})
    assert ts.non_vacuity(row, {}, over, **kw) == []
    assert ts.arm_overruns(over, EDGES, k0=5) == {"overrun_lines": 60, "overrun_share": 60 / 70, "overrun_rejected": 180}
    idle = _ctl_lines({**{k: {"arm": "hormone", "cbra_steps": 0} for k in range(0, 10)}, **{k: {} for k in range(10, 40)}})
    assert ts.non_vacuity(row, {}, idle, **kw) == ["vacuous: HBA counter cbra_steps on 20 of 80 measured edge tick lines"]  # from consensus (0)
    assert ts.arm_overruns(idle, EDGES, k0=5)["overrun_share"] == 0.0
    failed = _ctl_lines({k: {"arm": "hormone", "overrun": False} for k in range(40)})  # not an overrun: idle
    assert ts.non_vacuity(row, {}, failed, **kw) == ["vacuous: HBA counter cbra_steps on 0 of 70 measured edge tick lines"]
