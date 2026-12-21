"""Short runs of the multi-process rehearsal: pipelines in their own processes at the real frame rate."""
import pytest

from pilotproxy.relay import messages as msg
from pilotproxy.relay import rehearsal as rh
from pilotproxy.relay.node import multicast_available


def test_kept_without_bit_follows_the_lock_order_not_the_clock_reads():
    """pf-loss-10 at depth 24 on a loaded host once counted a frame kept without its bit. Pipeline 6's frame thread
    read its clock for the local feed of its own pilot, 28; the network thread then read a later time for the other
    pilots' packets of the frame and took the lock first; the local feed released the frame at its earlier time.
    Every decision was accepted before the release, and the count is 0."""
    inst, period = msg.PATHFINDER, msg.FRAME_SECONDS
    p = rh.HarnessPipeline("gpu6", inst, rh.EPOCH, rh.frequency_lists(inst, 16)[6], msg.bundle_roles(rh.bundle(inst)),
                           rh.HASH, None, [], {}, params=msg.Params(c=24), period=period)
    p.setup(dict(up={}, down={}, copies=1, t0=0.0, no_decision=False), {}, 16)
    s, decision = rh.START * p.n_f, lambda c: rh.truth(c, rh.START, False, period)
    p.receiver.write(s, 0.0)
    for c in p.local:
        if c not in p.bound:
            p.deliver(msg.encode(msg.Packet(inst, c, rh.EPOCH, s, rh.HASH, decision(c))), 0.0053)
    [pilot] = p.bound
    p.receiver.local_feed(msg.Packet(inst, pilot, rh.EPOCH, s, rh.HASH, decision(pilot)), 0.0050)
    summary, lags, used = p.summary((0, 1), 2 * period)
    p.close()
    assert summary["total"] == 22 and summary["kept"] > 0 and min(lags) > 5
    assert summary["without_bit"] == 0 and summary["wrong"] == 0 and len(used) == summary["used"] > 0
    assert summary["refused"] == {} and summary["unstarted"] == 0


@pytest.mark.parametrize("transport", [pytest.param("multicast", marks=pytest.mark.skipif(
    not multicast_available(), reason="no loopback multicast")), "unicast"])
def test_clean_run_keeps_every_keep_frame(transport, tmp_path):
    sc = rh.Scenario("short", "Pathfinder layout, 8 s", transport=transport, seconds=8)
    s = rh.run(sc, tmp_path)
    print(rh.line(s))
    assert s["params"]["c"] == msg.QUEUE_DEPTH[msg.PATHFINDER] == 24  # the Pathfinder's correlation buffer
    assert s["kept_share"] == 1.0 and s["sister_frames"] > 50_000
    assert s["kept_without_bit"] == 0 and s["wrong_keep"] == 0
    assert s["lag_ms"]["max"] < 2 * s["frame_ms"]
    assert "writer_blocked" not in s  # receiver.write frees the GPU's slot by rule: the model cannot count a wait
    assert "37" not in s["channel_frames"] and len(s["channel_frames"]) == 23


def test_masked_control_is_relayed_like_the_others(tmp_path):
    sc = rh.scenarios()["pf-mask-control"]
    sc.transport, sc.seconds = "unicast", 8
    s = rh.run(sc, tmp_path)
    print(rh.line(s))
    assert s["kept_share"] == 1.0 and s["kept_without_bit"] == 0 and s["wrong_keep"] == 0
    assert len(s["channel_frames"]) == 24 and s["channel_frames"]["37"] > 0.99 * s["channel_frames"]["29"]


def test_killed_host_masks_its_channels_link_down(tmp_path):
    sc = rh.Scenario("restart", "CHIME layout, host 9 killed at 4 s and back at 6 s", "chime", transport="unicast",
                     seconds=10, kill_host=(9, 4, 2))
    s = rh.run(sc, tmp_path)
    print(rh.line(s))
    assert s["codes"]["link-down"] > 0 and s["kept_without_bit"] == 0 and s["wrong_keep"] == 0
    assert s["pipelines_reported"] == 64 + 4 and s["complete"], s["incomplete"]  # host 9's pipelines twice
    before = __import__("json").loads((tmp_path / "host9-0.json").read_text())  # saved when it was stopped
    assert len(before) == 4 and sum(r["total"] for r in before) > 0
    assert s["params"]["c"] == msg.QUEUE_DEPTH[msg.CHIME_UPGRADE] == 4


def test_scenario_text_names_the_rule_that_acts_at_the_layout_s_depth():
    known = rh.scenarios()
    assert known["pf-drop2-t3"].about.endswith("so the gap rule acts first")
    assert known["chime-drop2-t3"].about.endswith("and the end of the queue still acts first")


def test_scenario_depth_is_the_layout_s_correlation_buffer_unless_set():
    known = rh.scenarios()
    assert rh.scenario_params(known["pf-drop2-t3"])["c"] == msg.QUEUE_DEPTH[msg.PATHFINDER] == 24
    assert rh.scenario_params(known["chime-drop2-t3"])["c"] == msg.QUEUE_DEPTH[msg.CHIME_UPGRADE] == 4
    sc = known["pf-drop2-t3"]
    sc.params = {**sc.params, "c": 6}  # as --depth sets it
    assert rh.scenario_params(sc)["c"] == 6


def host_row(name, total=10, arrived=10, refused=None, unstarted=0):
    return dict(name=name, total=total, should=8, kept_should=8, kept=8, pairs_should=4, pairs_intact=3, used=arrived,
                without_bit=0, wrong=0, arrived=arrived, codes={"kept": 8, "dtv": total - 8}, channels={"29": total},
                masked_in_time={}, refused=refused or {}, unstarted=unstarted, late=0, alarms=0, sent=0, send_dropped=0,
                write_late_ms={},
                write_call_ms=0.0, slow_writes=0)


def write_host(path, rows, lags=None):
    from array import array
    path.write_text(__import__("json").dumps(rows))
    for suffix in (".lags", ".used"):
        array("f", [5.0] * (sum(r["arrived"] for r in rows) if lags is None else lags)).tofile(
            open(path.with_suffix(suffix), "wb"))


def test_analyse_reconciles_the_host_files(tmp_path):
    """Every pipeline reported and every lag file whole: complete, with the rows the layout schedules beside the
    rows observed and the share of keep pairs intact. A missing pipeline or a short lag file: incomplete."""
    sc = rh.Scenario("stub", "", seconds=8)
    params = rh.scenario_params(sc)
    write_host(tmp_path / "host0-0.json", [host_row(f"gpu{i}") for i in range(16)])
    s = rh.analyse(sc, tmp_path, params, msg.FRAME_SECONDS)
    assert s["complete"] and s["observed_rows"] == 160 and s["scheduled_rows"] == rh.scheduled_rows(sc, msg.FRAME_SECONDS)
    assert s["unavailable_rows"] == s["scheduled_rows"] - 160 and s["pairs_intact_share"] == 0.75
    assert s["over_timeout"] == 0 and s["used_lag_ms"]["n"] == 160
    write_host(tmp_path / "host0-0.json", [host_row(f"gpu{i}") for i in range(15)], lags=3)
    s = rh.analyse(sc, tmp_path, params, msg.FRAME_SECONDS)
    assert not s["complete"] and s["incomplete"] == ["host0-0.lags: 3 lags for 150 arrived",
                                                     "host0-0.used: 3 lags for 150 used", "no report from gpu15"]


def test_analyse_counts_the_refusals_before_the_first_frame_apart(tmp_path):
    """A packet that comes before a receiver's first frame is refused as ahead. The summary of a pipeline and of
    the run give those refusals beside the others, and the printed line names them."""
    sc = rh.Scenario("stub", "", seconds=8)
    rows = [host_row(f"gpu{i}", refused={"ahead": 3, "hash": 1} if i < 2 else None, unstarted=2 * (i < 2))
            for i in range(16)]
    write_host(tmp_path / "host0-0.json", rows)
    s = rh.analyse(sc, tmp_path, rh.scenario_params(sc), msg.FRAME_SECONDS)
    assert s["complete"] and s["refused"] == {"ahead": 6, "hash": 2} and s["unstarted"] == 4
    assert "refused {'ahead': 6, 'hash': 2}, 4 of them before the receiver's first frame" in rh.line(s)


def test_analyse_has_no_timeout_count_without_a_timeout(tmp_path):
    sc = rh.Scenario("stub", "", seconds=8, params=dict(timeout=0))
    write_host(tmp_path / "host0-0.json", [host_row(f"gpu{i}") for i in range(16)])
    assert rh.analyse(sc, tmp_path, rh.scenario_params(sc), msg.FRAME_SECONDS)["over_timeout"] is None


def test_run_needs_a_new_directory(tmp_path):
    (tmp_path / "notes.txt").write_text("keep me")
    with pytest.raises(ValueError, match="not empty"):
        rh.run(rh.Scenario("stub", "", seconds=1), tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "keep me"


def test_main_fails_an_incomplete_run(tmp_path, monkeypatch):
    s = dict(complete=False, incomplete=["no report from gpu3"])
    monkeypatch.setattr(rh, "run", lambda sc, out: s)
    monkeypatch.setattr(rh, "line", lambda s: "")
    assert rh.main([str(tmp_path), "pf-clean-mc"]) == 1
    s.update(complete=True, incomplete=[])
    assert rh.main([str(tmp_path), "pf-clean-mc"]) == 0
