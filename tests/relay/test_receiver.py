"""The receiver queue and its release rules, on a simulated clock: no sockets, sleeps or threads.

One test per rule. Time is in frame periods: frame i is written at t = i T_f.
"""
import warnings

import numpy as np
import pytest

from pilotproxy.relay import messages as msg
from pilotproxy.relay.receiver import Receiver

EPOCH, HASH, N_F, T = 1_700_000_000_000_000_000, 0x1234_5678_9ABC_DEF0, 8192, msg.FRAME_SECONDS
PILOT_BINS = {18: 2531, 24: 2715, 29: 2869}
WORDS = {18: 3 << 16, 24: 3 << 16, 29: 2 << 16}
K, F, D, N, X = msg.KEEP, msg.FLAG, msg.NO_DECISION, msg.NONE, msg.REJECT_BIT


def profile(c, rid, status="calibrated", **cal):
    cal = dict(status=status, decision_version="fine_decision_v3", cfar_multiplier_q16=70000, **cal)
    return dict(physical_channel=c, receiver_channel_id=rid, fine_calibration=cal)


BUNDLE = dict(profiles=[profile(c, k, power_limit_multiplier_q16=WORDS[c]) for c, k in PILOT_BINS.items()]
              + [profile(37, 3115, status="control")])
ROLES = msg.bundle_roles(BUNDLE)


class Rx:
    """A receiver holding one bin of channel 29 (and optionally 18), with its releases recorded. The queue is the
    Pathfinder's C = 24, so that only the rule under test masks; the end-of-queue tests set C = 4."""

    def __init__(self, channels=(29,), **params):
        params.setdefault("c", 24)
        bins = {29: 2870, 18: 2532, 24: 2716}
        self.out = []
        self.arrival = {}  # frame -> the arrivals its release carried, by channel
        self.alarms = []
        self.r = Receiver(msg.PATHFINDER, EPOCH, [bins[c] for c in channels], ROLES, HASH,
                          params=msg.Params(**params), on_release=self._release,
                          on_alarm=lambda *a: self.alarms.append(a))

    def _release(self, s, st, tw, tr, ta):
        self.out.append((s // N_F, st, tr))
        self.arrival[s // N_F] = ta

    def write(self, i, t=None):
        self.r.write(i * N_F, i * T if t is None else t)

    def packet(self, i, this, prev=N, t=None, c=29, **kw):
        p = msg.Packet(kw.get("instrument", msg.PATHFINDER), c, kw.get("epoch", EPOCH), i * N_F,
                       kw.get("hash", HASH), this, prev)
        return self.r.packet(msg.encode(p), (i + 0.1) * T if t is None else t)

    def poll(self, t):
        self.r.poll(t)

    def codes(self, c=29):
        return {f: st[c] for f, st, _ in self.out}


def test_packet_is_32_bytes_and_round_trips():
    p = msg.Packet(msg.PATHFINDER, 29, EPOCH, 1000 * N_F, HASH, K, F)
    raw = msg.encode(p)
    assert len(raw) == 32 and msg.decode(raw) == p
    for this in (N, D, F, K):
        for prev in (N, D, F, K):
            q = p._replace(this=this, prev=prev)
            assert msg.decode(msg.encode(q)) == q


@pytest.mark.parametrize("offset, value", [(0, 0), (2, 4), (3, 9), (5, 0x10), (6, 1), (4, 9), (4, 13), (4, 38)],
                         ids=["magic", "version", "instrument", "bits-4-7", "reserved", "channel-9", "channel-13",
                              "channel-38"])
def test_format_check(offset, value):
    raw = bytearray(msg.encode(msg.Packet(msg.PATHFINDER, 29, EPOCH, 1000 * N_F, HASH, K, F)))
    raw[offset] = value
    assert msg.decode(bytes(raw)) is None
    assert msg.decode(bytes(raw[:31])) is None


def test_off_grid_frame_fails_the_format_check():
    assert msg.decode(msg.encode(msg.Packet(msg.PATHFINDER, 29, EPOCH, 1000 * N_F + 1, HASH, K))) is None
    assert msg.decode(msg.encode(msg.Packet(msg.CHIME_UPGRADE, 29, EPOCH, 1001 * N_F, HASH, K))) is None  # N_f 16384


def test_pilot_decides_its_pair_at_the_fixed_word():
    u = 3 << 16
    assert msg.decide((3, 1), u) == K and msg.decide((4, 1), u) == F
    assert msg.decide(msg.UNTESTED_PAIR, u) == D  # the detector did not test the frame
    assert msg.decide((5, 0), u) == D  # d_rho = 0 has no decision


def test_keep_is_pilotproxy_v3_keep():
    top = 2**64 - 1
    assert msg.keep(3, 1, 3 << 16) == 1 and msg.keep(3 * 2**16 + 1, 2**16, 3 << 16) == 0
    assert msg.keep(top, top, 1 << 16) == 1 and msg.keep(top, top - 1, 1 << 16) == 0
    assert msg.keep(top, 1, top) == 0 and msg.keep(0, 1, 1) == 1
    assert msg.keep(5, 0, top) == -1


def test_keep_is_exact_for_numpy_integers():
    """A NumPy uint64 product wraps at 2^64: the channel-29 row (2^48 + 98, 98) at word 72743 flags, and must flag
    from a NumPy row as from Python integers. Both operands near rollover, equality and both sentinels as well."""
    u64, top = np.uint64, 2**64 - 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no overflow warning either
        assert msg.keep(u64(2**48 + 98), u64(98), 72743) == 0 == msg.keep(2**48 + 98, 98, 72743)
        assert msg.decide(np.array([2**48 + 98, 98], np.uint64), np.uint64(72743)) == F
        assert msg.keep(u64(top), u64(top), u64(top)) == 1 and msg.keep(u64(top), u64(top - 1), u64(1 << 16)) == 0
        assert msg.keep(u64(6), u64(2), np.int64(3 << 16)) == 1 and msg.keep(u64(7), u64(2), 3 << 16) == 0
        assert msg.keep(u64(2**47), u64(2**63), u64(1)) == 1 and msg.keep(u64(2**47 + 1), u64(2**63), 1) == 0
        assert msg.decide((u64(0), u64(top)), 7) == D and msg.decide((u64(5), u64(0)), 7) == D
    for bad in ((3.0, 1, 7), (3, 1, 7.0), (True, 1, 7), (-1, 1, 7), (2**64, 1, 7)):
        with pytest.raises((TypeError, ValueError)):
            msg.keep(*bad)


def test_keep_bit_keeps_and_the_other_decisions_mask_at_once():
    rx = Rx()
    for i, d in enumerate((K, F, D)):
        rx.write(i)
        rx.packet(i, d)
    assert rx.codes() == {0: msg.KEPT, 1: msg.DTV | X, 2: msg.UNDECIDED | X}
    assert [tr for _, _, tr in rx.out] == [0.1 * T, 1.1 * T, 2.1 * T]  # released when the bit arrives


def test_one_lost_packet_costs_nothing():
    rx = Rx(timeout=10, k=10)
    for i in range(4):
        rx.write(i)
        if i != 1:
            rx.packet(i, K, K)
    assert rx.codes() == {i: msg.KEPT for i in range(4)}


def test_two_lost_packets_mask_one_frame_by_the_gap_rule():
    rx = Rx(timeout=10, k=10)
    for i in range(5):
        rx.write(i)
        if i not in (1, 2):
            rx.packet(i, K, K)
    # packet 3 carries frames 3 and 2; frame 1 cannot be carried any more and is masked when packet 3 arrives
    assert rx.codes() == {0: msg.KEPT, 1: msg.GAP | X, 2: msg.KEPT, 3: msg.KEPT, 4: msg.KEPT}
    assert rx.out[1][2] == 3.1 * T


def test_a_frame_written_after_its_packets_passed_is_masked_at_its_write():
    rx = Rx(timeout=10, k=10)
    rx.write(0)
    rx.write(1)
    rx.packet(3, K, K, t=1.5 * T)  # the pilot runs ahead of this node by up to F = 2 frames
    rx.write(2, 2 * T)
    rx.write(3, 3 * T)
    assert rx.codes() == {0: msg.GAP | X, 1: msg.GAP | X, 2: msg.KEPT, 3: msg.KEPT}


def test_reordered_packets_lose_nothing():
    rx = Rx(timeout=10, k=10)
    rx.write(0)
    rx.packet(0, K, N)
    for i in range(1, 9, 2):  # packets i and i + 1 swapped
        rx.write(i)
        rx.write(i + 1)
        rx.packet(i + 1, K, K, t=(i + 1.1) * T)
        rx.packet(i, K, K, t=(i + 1.2) * T)
    assert rx.codes() == {i: msg.KEPT for i in range(9)}


def test_no_previous_decision_masks_the_frame_before():
    """A pilot's first packet after a start carries no decision of the frame before, and nothing else will."""
    rx = Rx(timeout=10, k=10)
    rx.write(0)
    rx.write(1)
    rx.packet(1, K, N)
    assert rx.codes() == {0: msg.GAP | X, 1: msg.KEPT}


def test_per_frame_timeout_masks_an_undecided_frame():
    rx = Rx(timeout=2, k=10)
    rx.write(0)
    rx.poll(1.99 * T)
    assert rx.out == []
    rx.poll(2.0 * T)
    assert rx.codes() == {0: msg.TIMEOUT | X}


@pytest.mark.parametrize("t", [1.99, 2.0, 2.01, 10.0])
@pytest.mark.parametrize("poll_first", [True, False], ids=["poll-first", "packet-first"])
def test_time_is_taken_at_service(t, poll_first):
    """Frame 0's own packet is lost; the next packet repeats its keep at t frame periods after frame 0's write. Each
    call carries the time its thread read: the timeout expires frame 0 at or after 2 T when the timer is serviced
    first, and a decision serviced while frame 0 is still held is used, whatever its time. Neither order releases a
    frame before its decision or keeps a frame without its keep bit."""
    rx = Rx(timeout=2, k=100)
    rx.write(0)
    rx.write(1)
    if poll_first:
        rx.poll(t * T)
    rx.packet(1, K, K, t=t * T)
    rx.poll(t * T)
    expired = poll_first and t >= 2
    assert rx.codes()[0] == (msg.TIMEOUT | X if expired else msg.KEPT)
    assert rx.r.late == expired + (poll_first and t >= 3)  # decisions after the release are counted (frame 1 at 3 T)
    assert rx.arrival[0] == ({} if expired else {29: t * T})


def test_the_gap_rule_can_close_a_frame_before_a_timely_repeat():
    """Packets reordered: the packet of frame 2, at 1.25 T, masks frame 0 (its own packet lost) by the gap rule
    before the packet of frame 1, which repeats frame 0's keep, arrives at 1.5 T, inside frame 0's timeout."""
    rx = Rx(timeout=2, k=100)
    rx.write(0)
    rx.write(1)
    rx.packet(2, K, K, t=1.25 * T)
    rx.packet(1, K, K, t=1.5 * T)
    rx.write(2)
    assert rx.codes() == {0: msg.GAP | X, 1: msg.KEPT, 2: msg.KEPT} and rx.r.late == 1


def test_switch_and_epoch_keep_the_decisions_already_made():
    """A frame of two channels, 29 decided (flag) and 18 waiting: switched off, the frame keeps its own mode, so 18
    waits for its decision; at an epoch change, 29 keeps its code and 18 is masked EPOCH. A packet accepted while
    off still decides: its decision and arrival are kept for the frame it names."""
    rx = Rx(channels=(29, 18), timeout=0, k=100)
    rx.write(0)
    rx.packet(0, F, c=29)
    rx.r.set_mode("pass")
    assert rx.out == []
    rx.packet(0, K, c=18, t=0.6 * T)
    assert rx.out[0][1] == {29: msg.DTV | X, 18: msg.KEPT}
    rx = Rx(channels=(29, 18), timeout=0, k=100)
    rx.write(0)
    rx.packet(0, F, c=29)
    rx.r.set_epoch(EPOCH + 1, 0.5 * T)
    assert rx.out[0][1] == {29: msg.DTV | X, 18: msg.EPOCH | X}
    rx = Rx(timeout=0, k=100)
    rx.write(0)
    rx.r.set_mode("pass")
    rx.packet(1, K, N, t=0.5 * T)  # frame 1, not yet written, named while off
    rx.r.set_mode("wait")
    rx.write(1)
    assert rx.codes()[1] == msg.KEPT and rx.arrival[1] == {29: 0.5 * T}


def test_a_seq_off_the_frame_grid_is_not_a_frame():
    """The local write and the local feed get the wire packet's frame check: 24577 is not frame 3."""
    rx = Rx(timeout=0, k=100)
    with pytest.raises(ValueError, match="multiple of N_f"):
        rx.r.write(3 * N_F + 1, 0.0)
    rx.write(3)
    off_grid = msg.Packet(msg.PATHFINDER, 29, EPOCH, 3 * N_F + 1, HASH, K)
    assert rx.r.local_feed(off_grid, 0.1 * T) is None and rx.r.refused["format"] == 1
    assert rx.r.local_feed(off_grid._replace(s=3 * N_F), 0.1 * T) is not None and rx.codes() == {3: msg.KEPT}


def test_a_frequency_list_with_a_freq_twice_is_refused():
    """Python would bind the last copy of a pilot's freq and the C++ stage the first: neither is used."""
    with pytest.raises(ValueError, match="more than once"):
        msg.bound_pilots(ROLES, [2869, 2870, 2869])
    with pytest.raises(ValueError, match="more than once"):
        Receiver(msg.PATHFINDER, EPOCH, [2870, 2871, 2870], ROLES, HASH)
    rx = Receiver(msg.PATHFINDER, EPOCH, iter([2870, 2871]), ROLES, HASH, detector_list=[])
    assert rx.coarse_freq == (2870, 2871)  # an iterator is read once


@pytest.mark.parametrize("field, value", [("physical_channel", 29.0), ("receiver_channel_id", 2869.5),
                                          ("receiver_channel_id", "2869"), ("word", 72743.9), ("word", "72743"),
                                          ("word", True)])
def test_bundle_fields_must_be_integers(field, value):
    row = profile(29, 2869, power_limit_multiplier_q16=72743)
    if field == "word":
        row["fine_calibration"]["power_limit_multiplier_q16"] = value
    else:
        row[field] = value
    with pytest.raises(ValueError, match="must be an integer"):
        msg.bundle_roles(dict(profiles=[row]))
    assert msg.bundle_roles(dict(profiles=[profile(29, 2869, power_limit_multiplier_q16=72743)])).words == {29: 72743}


def test_once_masked_a_frame_stays_masked():
    rx = Rx(timeout=2, k=10)
    rx.write(0)
    rx.poll(2 * T)
    rx.write(1, 2.5 * T)
    rx.packet(1, K, K, t=2.6 * T)  # frame 0's keep bit, late
    assert rx.codes() == {0: msg.TIMEOUT | X, 1: msg.KEPT}
    assert rx.r.late == 1
    rx.write(2, 3 * T)
    rx.packet(2, K, K, t=3.1 * T)  # a routine repeat of frame 1's decision is not late
    assert rx.r.late == 1


def test_end_of_queue_backstop_frees_a_slot_for_the_gpu():
    """With C = 4, one slot kept for the GPU's next write and one for the frame N2Accumulate holds, a frame waits
    one write."""
    rx = Rx(c=4, timeout=0, k=100)
    for i in range(6):
        rx.write(i)
        assert len(rx.r.queue) <= 1
    assert rx.codes() == {i: msg.QUEUE_END | X for i in range(5)}
    assert [tr for _, _, tr in rx.out] == [i * T for i in range(1, 6)]


def test_end_of_queue_in_link_down_counts_as_link_down():
    rx = Rx(c=4, timeout=0, k=3)
    for i in range(5):
        rx.write(i)
    # link-down from the third silent write, at which frame 1 leaves
    assert rx.codes() == {0: msg.QUEUE_END | X, 1: msg.LINK_DOWN | X, 2: msg.LINK_DOWN | X, 3: msg.LINK_DOWN | X}


def test_a_released_frame_does_not_release_the_next():
    """Two late frames in a row: the end of the queue releases only the oldest, and the next waits its own write."""
    rx = Rx(c=4, timeout=0, k=100)
    rx.write(0)
    rx.packet(0, K)
    rx.write(1)
    rx.write(2)  # frame 1's packet is late: it leaves at frame 2's write
    rx.packet(2, K, K, t=2.1 * T)  # frame 1's bit, after its release; frame 2's in time
    rx.write(3)
    assert rx.codes() == {0: msg.KEPT, 1: msg.QUEUE_END | X, 2: msg.KEPT}


def test_frames_leave_in_order():
    rx = Rx(timeout=10, k=10)
    rx.write(0)
    rx.write(1)
    rx.packet(1, K, N, t=1.2 * T)  # decides 1 and masks 0 by the gap rule (no claim on frame 0)
    assert [f for f, _, _ in rx.out] == [0, 1]
    rx2 = Rx(channels=(29, 18), timeout=10, k=10)
    rx2.write(0)
    rx2.write(1)
    for c in (29, 18):
        rx2.packet(1, K, msg.NO_DECISION if c == 18 else K, c=c, t=1.2 * T)
    rx2.packet(0, K, N, c=18, t=1.3 * T)
    assert [f for f, _, _ in rx2.out] == [0, 1]


def test_link_down_waits_out_the_timeout_and_any_packet_ends_it():
    rx = Rx(timeout=2, k=3)
    for i in range(3):
        rx.write(i)
    # three writes without a packet: link-down, but no frame is masked before its timeout
    assert rx.r.down[29] is not None and rx.codes() == {}
    rx.poll(2.0 * T)
    assert rx.codes() == {0: msg.LINK_DOWN | X}
    rx.write(3)
    rx.packet(3, K, K)  # ends link-down; frames 1 and 2 are past the gap horizon, frame 3 is kept
    assert rx.r.down[29] is None
    assert rx.codes() == {0: msg.LINK_DOWN | X, 1: msg.GAP | X, 2: msg.KEPT, 3: msg.KEPT}


def test_link_down_does_not_mask_a_frame_whose_bit_arrives_in_time():
    rx = Rx(timeout=2, k=3)
    for i in range(4):
        rx.write(i)
        rx.poll((i + 0.5) * T)
    assert rx.r.down[29] is not None
    rx.packet(3, K, K, t=3.6 * T)  # the bit for the just-written frame arrives within its timeout
    assert rx.codes()[3] == msg.KEPT and rx.codes()[2] == msg.KEPT


def test_link_down_needs_k_consecutive_silent_frames():
    rx = Rx(timeout=0, k=3)
    for i in range(10):
        rx.write(i)
        if i % 2:  # a packet every other frame, each carrying two decisions
            rx.packet(i, K, K)
    assert set(rx.codes().values()) == {msg.KEPT}


def test_link_down_alarm_after_one_second():
    rx = Rx(timeout=2, k=3)
    for i in range(40):
        rx.write(i)
        rx.poll((i + 0.5) * T)
    assert rx.alarms and rx.alarms[0][:2] == ("link-down", 29) and len(rx.alarms) == 1
    t_alarm = rx.alarms[0][2]
    assert 1.0 <= t_alarm < 1.0 + T


def test_epoch_change_clears_the_queue():
    rx = Rx(timeout=0, k=10)
    rx.write(0)
    rx.write(1)
    rx.packet(1, K, N)
    rx.write(2)
    rx.r.set_epoch(EPOCH + 1, 2.5 * T)
    assert rx.codes() == {0: msg.GAP | X, 1: msg.KEPT, 2: msg.EPOCH | X}
    assert rx.packet(3, K, K) is None  # the old epoch, and no frame written yet
    rx.r.write(0, 3 * T)  # the new epoch restarts the frame count
    assert rx.packet(0, K, N, t=3.1 * T, epoch=EPOCH + 1) is not None
    assert rx.codes()[0] == msg.KEPT and rx.r.refused["epoch"] == 1


def test_operator_switch_passes_the_frames_written_after_it():
    """As Kotekan's receiver: a frame keeps the mode in effect when it is written."""
    rx = Rx(timeout=0, k=10)
    rx.write(0)
    rx.r.set_mode("pass")
    rx.write(1)  # passed through, behind frame 0, which still waits for its own decision
    assert rx.out == []
    rx.packet(1, K, F, t=1.1 * T)
    assert rx.codes() == {0: msg.DTV | X, 1: msg.OFF}  # OFF: no reject bit
    rx.r.set_mode("wait")
    rx.write(2)
    rx.packet(2, F, K)
    assert rx.codes()[2] == msg.DTV | X
    for mode in ("mask", "off"):
        with pytest.raises(ValueError):
            rx.r.set_mode(mode)


def test_frame_waiting_at_a_switch_off_is_masked_at_its_timeout():
    """Frame 1 waits for channel 29 when the switch goes off at frame 2: no frame is kept because of the switch."""
    rx = Rx(timeout=2, k=10)
    rx.write(0)
    rx.packet(0, F)
    rx.write(1)
    rx.r.set_mode("pass")
    rx.write(2)
    assert rx.codes() == {0: msg.DTV | X}
    rx.poll(3 * T)
    assert rx.codes() == {0: msg.DTV | X, 1: msg.TIMEOUT | X, 2: msg.OFF}


@pytest.mark.parametrize("change, reason", [(dict(epoch=EPOCH + 1), "epoch"), (dict(hash=HASH ^ 1), "hash"),
                                            (dict(instrument=msg.CHIME_UPGRADE), "epoch"),
                                            (dict(c=24), "channel"), (dict(i=3), "ahead"),
                                            (dict(i=10**6), "ahead")])
def test_acceptance_refuses_and_changes_nothing(change, reason):
    """A packet of the other instrument is refused with the epoch's reason, as in Kotekan's receiver."""
    rx = Rx(timeout=10, k=10)
    rx.write(0)
    i = change.pop("i", 0)
    assert rx.packet(i, K, K, **change) is None  # 3 is F + 1 frames past the newest written frame
    assert rx.r.refused == {reason: 1} and rx.out == [] and not rx.r.early
    assert rx.packet(0, K, N) is not None and rx.codes() == {0: msg.KEPT}


def test_wrong_frame_number_within_f_decides_the_frame_it_names():
    """A known limit: a packet that names a frame up to F ahead is taken as that frame's decision, and the first
    decision for a frame is used. A pilot reads s from the frame's own metadata, so this needs a pilot bug."""
    rx = Rx(timeout=10, k=10)
    rx.write(0)
    rx.packet(0, K, N)
    rx.packet(2, K, K, t=0.2 * T)  # wrong: frames 1 and 2 are really flagged
    rx.write(1)
    rx.packet(1, F, K)
    rx.write(2)
    rx.packet(2, F, F)
    assert rx.codes() == {0: msg.KEPT, 1: msg.KEPT, 2: msg.KEPT}
    assert rx.packet(3 + 2, K, K) is None  # beyond F of the newest frame: refused


def test_packet_before_the_first_write_is_refused():
    rx = Rx()
    assert rx.packet(0, F) is None and rx.r.refused == {"ahead": 1} and rx.r.unstarted == 1
    # its decision is not lost: the next packet carries it as the previous frame
    rx.write(0)
    rx.write(1)
    assert rx.packet(1, K, F) is not None
    assert rx.codes() == {0: msg.DTV | X, 1: msg.KEPT}
    # a packet too far ahead of a node that has started is refused under the same reason, and counted apart
    assert rx.packet(1 + 3, K, K) is None and rx.r.refused == {"ahead": 2} and rx.r.unstarted == 1


def test_two_packets_before_the_first_write_cost_the_first_frame():
    """A node whose first frame is late by more than a frame hears two packets before it. The first frame's
    decision was in both, so the frame is masked by the gap rule; the later frames are decided."""
    rx = Rx()
    assert rx.packet(0, K) is None and rx.packet(1, K, K) is None and rx.r.unstarted == 2
    for i in range(3):
        rx.write(i)
    rx.packet(2, K, K)
    assert rx.codes() == {0: msg.GAP | X, 1: msg.KEPT, 2: msg.KEPT}


def test_early_decision_is_used_when_the_frame_is_written():
    """A sister whose clock lags the pilot's holds the decision until it writes the frame."""
    rx = Rx(timeout=10, k=10)
    rx.write(0)
    rx.packet(0, K, N)
    rx.packet(1, F, K, t=0.9 * T)
    rx.packet(2, K, F, t=0.95 * T)
    rx.write(1)
    rx.write(2)
    assert rx.codes() == {0: msg.KEPT, 1: msg.DTV | X, 2: msg.KEPT}
    assert not rx.r.early


def test_frame_is_never_kept_without_its_keep_bit():
    """Every rule but a keep bit masks: a random mix of lost, late and reordered packets never keeps a frame
    whose keep bit did not arrive before its release."""
    import random
    rng = random.Random(7)
    for trial in range(30):
        rx = Rx(timeout=rng.choice([0, 1, 2, 3]), k=rng.choice([2, 3, 5]))
        bits, seen = {}, {}
        events = []
        for i in range(60):
            bits[i] = rng.choice([K, K, K, F, D])
            events.append((i * T, "w", i))
            if rng.random() > 0.3:
                events.append((i * T + rng.expovariate(1 / (0.8 * T)), "p", i))
            events.append((i * T + 0.5 * T, "poll", i))
        for t, kind, i in sorted(events):
            if kind == "w":
                rx.write(i, t)
            elif kind == "poll":
                rx.poll(t)
            elif rx.packet(i, bits[i], bits.get(i - 1, N) if i else N, t=t) is not None:
                for f in (i, i - 1):
                    seen.setdefault(f, t)
        for f, st, tr in rx.out:
            if st[29] == msg.KEPT:
                assert bits[f] == K and seen[f] <= tr


def test_release_carries_the_decisions_accepted_before_it():
    """Each thread reads its clock before it takes the lock, so a call can carry an earlier time than the call before
    it. A release carries the first arrival of each decision accepted before it, in lock order, as Kotekan's Release
    does. A decision after the release is not carried, and the arrivals of a frame never written are dropped."""
    rx = Rx(channels=(29, 18), timeout=2, k=10)
    rx.write(0, 0.0)
    rx.packet(0, K, t=0.30 * T, c=18)  # read its clock last, took the lock first
    rx.packet(0, K, t=0.25 * T)  # releases frame 0 at 0.25 T
    assert rx.out == [(0, {18: msg.KEPT, 29: msg.KEPT}, 0.25 * T)]
    assert rx.arrival[0] == {18: 0.30 * T, 29: 0.25 * T}
    rx.write(1, T)
    rx.packet(1, K, K, t=1.1 * T, c=18)
    rx.poll(3.0 * T)  # 29 times out
    rx.packet(2, K, K, t=3.1 * T)  # frame 1's decision after its release, and frame 2 before its write
    assert rx.codes() == {0: msg.KEPT, 1: msg.TIMEOUT | X} and rx.arrival[1] == {18: 1.1 * T} and rx.r.late == 1
    assert set(rx.r.arrival) == {(29, 2)}
    rx.write(3, 3.2 * T)  # frame 2 is never written
    assert rx.r.arrival == {}


def test_frame_is_never_kept_before_its_decision_under_stalls_loss_and_stale_clocks():
    """pf-loss-10 at depth 24 on a loaded host, on a simulated clock: 10% loss on each side, a writer that stalls for
    up to 1.2 s and then writes its backlog at once, 2% of packets up to 0.7 s late, and every call reading its clock
    up to 2 ms before it takes the lock. Calls run in lock order. Every kept frame's keep decision was accepted at or before the call that released
    it, and the release carries its arrival, though that arrival's time can be later than the release's."""
    import random
    rng = random.Random(24)
    chans, n = (29, 18, 24), 1500
    later = 0
    for trial in range(4):
        rx = Rx(channels=chans, c=24, timeout=2, k=3)
        bits = {c: [rng.choice([K, K, K, F, D]) for _ in range(n)] for c in chans}
        stalls, t = [], 0.0
        while t < n * T:
            t += rng.uniform(1.0, 5.0)
            stalls.append((t, t + rng.uniform(0.05, 1.2)))

        def writer(t):  # the frame thread does nothing while it stalls, then catches up in order
            return next((b for a, b in stalls if a <= t < b), t)
        events = []  # (time the call takes the lock, tie-break, kind, frame, channel)
        for i in range(n):
            events.append((writer(i * T), len(events), "write", i, None))
            events += [(writer((i + (q + 0.5) / 4) * T), len(events) + q, "poll", i, None) for q in range(4)]
            for c in chans:
                if rng.random() < 1 - 0.9 ** 2:
                    continue
                lag = 0.005 + rng.expovariate(500) + (rng.uniform(0, 0.7) if rng.random() < 0.02 else 0)
                events.append((i * T + lag, len(events), "packet", i, c))
        accepted, released = {}, {}
        for call, (t_lock, _, kind, i, c) in enumerate(sorted(events)):
            now, before = t_lock - rng.uniform(0, 0.002), len(rx.out)
            if kind == "write":
                rx.write(i, now)
            elif kind == "poll":
                rx.poll(now)
            elif rx.packet(i, bits[c][i], bits[c][i - 1] if i else N, t=now, c=c) is not None:
                for f in (i, i - 1)[: 1 + bool(i)]:
                    accepted.setdefault((c, f), call)
            for f, _, _ in rx.out[before:]:
                released[f] = call
        kept = 0
        for f, st, tr in rx.out:
            for c in chans:
                if st[c] == msg.KEPT:
                    kept += 1
                    assert bits[c][f] == K and accepted[(c, f)] <= released[f] and c in rx.arrival[f]
                    later += rx.arrival[f][c] > tr
        assert kept > 0.7 * sum(bits[c].count(K) for c in chans)
        assert rx.r.refused["ahead"] and rx.r.counts[msg.GAP] and rx.r.counts[msg.TIMEOUT] and rx.r.counts[msg.LINK_DOWN]
        oldest = rx.r.queue[0].f if rx.r.queue else rx.r.newest + 1
        assert all(f >= oldest for _, f in rx.r.arrival)  # nothing left behind
    assert later > 0


def test_writer_never_blocks():
    rx = Rx(c=4, timeout=0, k=10**6)
    for i in range(1000):
        rx.write(i)
        assert len(rx.r.queue) <= rx.r.params.c - rx.r.params.spare - 2
    assert rx.r.counts[msg.QUEUE_END] == 999


def test_write_must_advance():
    rx = Rx()
    rx.write(5)
    with pytest.raises(ValueError):
        rx.write(5)


def test_counters_by_reason():
    rx = Rx(timeout=2, k=10)
    rx.write(0)
    rx.packet(0, K)
    rx.write(1)
    rx.packet(1, F, K)
    rx.write(2)
    rx.poll(4 * T)
    assert rx.r.counts == {msg.KEPT: 1, msg.DTV: 1, msg.TIMEOUT: 1}
    assert rx.r.by_channel[(29, msg.TIMEOUT)] == 1


@pytest.mark.parametrize("change, rule", [(dict(spare=0), "spare"), (dict(spare=2), "spare <= C - 3"),
                                          (dict(c=3), "spare <= C - 3"), (dict(k=1), "K >= 2"),
                                          (dict(timeout=-1), "timeout"), (dict(ahead=-1), "F >= 0")])
def test_parameters_are_checked(change, rule):
    with pytest.raises(ValueError, match=rule):
        msg.check_params(msg.Params(**change))


def test_sister_freq_ids_limit_the_bins_that_wait():
    rx = Receiver(msg.PATHFINDER, EPOCH, [2532, 2870, 2871, 2048], ROLES, HASH, params=msg.Params(c=24),
                  sister_freq_ids=[2870, 3000])
    assert rx.local == [29]
    rx.write(0, 0.0)
    assert rx.packet(msg.encode(msg.Packet(msg.PATHFINDER, 18, EPOCH, 0, HASH, F)), 0.1 * T) is None
    assert rx.refused == {"channel": 1}
    assert rx.decision_frame({29: msg.DTV | X}) == [msg.NOT_RELAYED, msg.DTV | X, msg.NOT_RELAYED, msg.NOT_RELAYED]


def test_straddling_bin_keeps_only_when_both_channels_keep():
    bundle = dict(profiles=[profile(14, 2408), profile(15, 2439)])
    r = Receiver(msg.PATHFINDER, EPOCH, (2437, 2440), msg.bundle_roles(bundle), HASH)
    assert r.local == [14, 15]
    assert r.decision_frame({14: msg.KEPT, 15: msg.KEPT}) == [msg.KEPT, msg.KEPT]
    assert r.decision_frame({14: msg.KEPT, 15: msg.GAP | X}) == [msg.GAP | X, msg.GAP | X]
    p = frozenset({2439})  # channel 15's pilot, so channel 15 is masked outright
    masked = Receiver(msg.PATHFINDER, EPOCH, (2437, 2440), msg.bundle_roles(bundle, p), HASH, permanent=p)
    assert masked.local == [14]
    assert masked.decision_frame({14: msg.KEPT}) == [msg.MASKED | X] * 2


def test_permanent_bins_and_bins_outside_every_channel():
    p = frozenset({2532})
    r = Receiver(msg.PATHFINDER, EPOCH, (2048, 2532, 2533, 2870), ROLES, HASH, permanent=p)
    assert r.decision_frame({18: msg.KEPT, 29: msg.DTV | X}) == [msg.NOT_RELAYED, msg.MASKED | X, msg.KEPT,
                                                                   msg.DTV | X]


def test_control_channel_is_not_relayed():
    r = Receiver(msg.PATHFINDER, EPOCH, (3115, 3116), ROLES, HASH)
    assert r.local == [] and msg.bound_pilots(ROLES, (3115,)) == {}
    assert r.decision_frame({}) == [msg.NOT_RELAYED] * 2


def test_masked_control_is_relayed_like_a_calibrated_channel():
    roles = msg.bundle_roles(BUNDLE, mask_control=True)
    assert msg.bound_pilots(roles, (3115,)) == {37: 0}
    out = []
    r = Receiver(msg.PATHFINDER, EPOCH, (3116, 3117), roles, HASH, on_release=lambda s, st, tw, tr, ta: out.append(st))
    assert r.local == [37]
    for i, d in enumerate((K, F, D)):
        r.write(i * N_F, i * T)
        r.packet(msg.encode(msg.Packet(msg.PATHFINDER, 37, EPOCH, i * N_F, HASH, d)), (i + 0.1) * T)
    r.write(3 * N_F, 3 * T)
    r.poll(6 * T)
    assert [st[37] for st in out] == [msg.KEPT, msg.DTV | X, msg.UNDECIDED | X, msg.TIMEOUT | X]
    assert r.decision_frame({37: msg.DTV | X}) == [msg.DTV | X] * 2
    p = frozenset({3115})  # the control's pilot in P masks the channel outright, as for any relayed channel
    masked = Receiver(msg.PATHFINDER, EPOCH, (3116, 3117), msg.bundle_roles(BUNDLE, p, True), HASH, permanent=p)
    assert masked.local == [] and masked.decision_frame({}) == [msg.MASKED | X] * 2
    unmasked = Receiver(msg.PATHFINDER, EPOCH, (3116, 3117), msg.bundle_roles(BUNDLE, p), HASH, permanent=p)
    assert unmasked.decision_frame({}) == [msg.NOT_RELAYED] * 2


def test_detector_list_must_be_p_on_the_node_s_bins():
    freqs = (2531, 2532, 2715)
    permanent = frozenset({2532, 2049})  # 2049 is on another node
    roles = msg.bundle_roles(BUNDLE, permanent)
    Receiver(msg.PATHFINDER, EPOCH, freqs, roles, HASH, permanent=permanent, detector_list=(2532,))
    for wrong in ((), (2532, 2049), (2531, 2532)):
        with pytest.raises(ValueError, match="permanent_mask_freq_ids"):
            Receiver(msg.PATHFINDER, EPOCH, freqs, roles, HASH, permanent=permanent, detector_list=wrong)
