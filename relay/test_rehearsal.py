"""Short runs of the multi-process rehearsal: pipelines in their own processes at the real frame rate."""
import pytest

from relay import messages as msg
from relay import rehearsal as rh
from relay.node import multicast_available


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
    summary, lags = p.summary((0, 1), 2 * period)
    p.close()
    assert summary["total"] == 22 and summary["kept"] > 0 and min(lags) > 5
    assert summary["without_bit"] == 0 and summary["wrong"] == 0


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
    assert s["pipelines_reported"] == 64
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
