"""Relay prototype on one machine: four Pathfinder pipelines, real frame timing over loopback UDP."""
import asyncio
import json
import statistics

import pytest

from relay import messages as msg
from relay.broker import Broker
from relay import preflight
from relay.node import FRAME_SECONDS, Node, run_cluster

EPOCH, N_F, START = 1_700_000_000_000_000_000, 8192, 1000
PILOT_BINS = {18: 2531, 24: 2715, 29: 2869}  # pilot coarse_freq of the bound channels
CONTROL_BIN = 3115  # the control's pilot, channel 37
WORDS = {18: 3 << 16, 24: 3 << 16, 29: 2 << 16}  # word u of each relayed channel
OTHER_ROW = (2**63, 1)  # a dtv_stat row the publisher must not read


def profile(c, rid, status="calibrated", **cal):
    cal = dict(status=status, decision_version="fine_decision_v3", cfar_multiplier_q16=70000, **cal)
    return dict(physical_channel=c, receiver_channel_id=rid, fine_calibration=cal)


BUNDLE = dict(profiles=[profile(c, k, power_limit_multiplier_q16=WORDS[c]) for c, k in PILOT_BINS.items()]
              + [profile(37, CONTROL_BIN, status="control")])
HASH = 0x1234_5678_9ABC_DEF0
PIPELINES = 4


def detector(c):
    """dtv_stat pair [n_peak, d_rho] of channel c's pilot: keeps, rejects, the boundary, d_rho = 0 and untested."""
    def pair(frame):
        if c == 24 and frame % 11 == 0:
            return msg.UNTESTED_PAIR
        if c == 18 and frame % 13 == 0:
            return (5, 0)
        d = 2**40 + frame
        u = WORDS[c] >> 16
        return [(u * d + 1, d), (u * d, d), (2 * u * d, d), (d // 2, d), (u * d - 1, d)][(frame * 7 + c) % 5]
    return pair


async def start_brokers(n):
    loop = asyncio.get_running_loop()
    out = []
    for i in range(n):
        transport, broker = await loop.create_datagram_endpoint(lambda i=i: Broker(i + 1, primary=i == 0),
                                                                local_addr=("127.0.0.1", 0))
        out.append((transport, broker))
    return out


def dtv_stat(freqs):
    """The detector's dtv_stat of a node: the pilot rows from detector(), and rows the relay must not read."""
    pilots = {k: detector(c) for c, k in PILOT_BINS.items()}
    return lambda frame: [pilots[k](frame) if k in pilots else OTHER_ROW for k in freqs]


def make_nodes(addrs, loss=0.0, bundle_hash=None, keep_missing=False, permanent=frozenset(), bundle=BUNDLE):
    nodes = []
    roles = msg.bundle_roles(bundle, permanent)
    for p in range(PIPELINES):
        freqs = tuple(k for k in range(2048, 4096) if k % PIPELINES == p)
        nodes.append(Node(f"gpu{p}", msg.PATHFINDER, EPOCH, N_F, freqs, roles,
                          bundle_hash if (bundle_hash and p == 0) else HASH, addrs, dtv_stat(freqs), loss=loss,
                          seed=p + 1, keep_missing=keep_missing, permanent=permanent, relay_id=1))
    return nodes


def run(frames, brokers=1, loss=0.0, events=None, bundle_hash=None, keep_missing=False, permanent=frozenset(),
        bundle=BUNDLE):
    async def main():
        started = await start_brokers(brokers)
        addrs = [t.get_extra_info("sockname") for t, _ in started]
        nodes = make_nodes(addrs, loss, bundle_hash, keep_missing, permanent, bundle)
        bound = {i: (lambda fn=fn: fn(nodes, started)) for i, fn in (events or {}).items()}
        await run_cluster(nodes, frames, events=bound, start_frame=START)
        for t, _ in started:
            t.close()
        return nodes, [b for _, b in started]
    return asyncio.run(main())


def expected(c, s, keep_missing=False):
    n, d = detector(c)(s // N_F)
    if (n, d) == msg.UNTESTED_PAIR:
        return msg.UNTESTED | (0 if keep_missing else msg.REJECT_BIT)
    return msg.VALID | (msg.REJECT_BIT if d == 0 or n * 2**16 > WORDS[c] * d else 0)


def codes(node, first=0, channels=None):
    for s, row in node.frames_out:
        if s // N_F - START >= first:
            for c, code in row.items():
                if channels is None or c in channels:
                    yield c, s, code


def test_every_pipeline_gets_every_decision():
    nodes, _ = run(80)
    for node in nodes:
        assert len(node.frames_out) == 80
        assert sorted(node.local) == [18, 24, 29]
        for c, s, code in codes(node, first=3):
            assert code == expected(c, s), (node.name, c, s, code)
    lag = [x for n in nodes for x in n.lag]
    p99 = statistics.quantiles(lag, n=100, method="inclusive")[98]
    print(f"lag p50 {1e3 * statistics.median(lag):.2f} ms, p99 {1e3 * p99:.2f} ms")
    assert p99 < FRAME_SECONDS


@pytest.mark.parametrize("brokers, floor", [(1, 0.95), (2, 0.99)])
def test_one_lost_message_is_recovered(brokers, floor):
    nodes, _ = run(120, brokers=brokers, loss=0.1)
    total = good = 0
    for node in nodes:
        assert len(node.frames_out) == 120
        for c, s, code in codes(node, first=3):
            total += 1
            if code & 0x0F in (msg.VALID, msg.UNTESTED):
                assert code == expected(c, s)
                good += 1
            else:
                # three frames of silence at 10% loss can also read as an absent pilot
                assert code in (msg.RELAY_MISSING | msg.REJECT_BIT, msg.PILOT_ABSENT | msg.REJECT_BIT)
    print(f"{brokers} broker(s), 10% loss: {100 * good / total:.2f}% of frames resolved from a decision")
    assert good / total > floor


def test_silent_pilot_is_reported_absent_and_never_holds_the_writer():
    owner = PILOT_BINS[18] % PIPELINES
    nodes, brokers = run(90, events={40: lambda nodes, _: setattr(nodes[owner], "publishing", False)})
    assert brokers[0].stats["absent"] > 0
    for node in nodes:
        assert len(node.frames_out) == 90
        late = {code for c, s, code in codes(node, first=45, channels={18, 24})}
        if node is nodes[owner]:
            # the silent pilot node gets no ABSENT for its own channels
            assert late == {msg.RELAY_MISSING | msg.REJECT_BIT}
        else:
            assert msg.PILOT_ABSENT | msg.REJECT_BIT in late
            assert late <= {msg.PILOT_ABSENT | msg.REJECT_BIT, msg.RELAY_MISSING | msg.REJECT_BIT}
        assert all(code == expected(c, s) for c, s, code in codes(node, first=3, channels={29}))


def test_wrong_bundle_is_refused():
    nodes, _ = run(40, bundle_hash=0xBAD)
    assert all(code == msg.ID_MISMATCH | msg.REJECT_BIT for _, _, code in codes(nodes[0], first=3))
    for node in nodes[1:]:
        assert all(code == expected(c, s) for c, s, code in codes(node, first=3))


def test_standby_broker_carries_on_when_the_primary_stops():
    nodes, _ = run(80, brokers=2, events={30: lambda nodes, brokers: brokers[0][0].close()})
    for node in nodes:
        assert all(code == expected(c, s) for c, s, code in codes(node, first=3))


def test_restarted_publisher_is_bound_again():
    owner = PILOT_BINS[29] % PIPELINES
    nodes, _ = run(80, events={40: lambda nodes, _: nodes[owner].restart()})
    for node in nodes:
        assert all(code == expected(c, s) for c, s, code in codes(node, first=44))


def test_missing_policy_keeps_untested_and_missing_frames():
    owner = PILOT_BINS[18] % PIPELINES
    nodes, _ = run(70, keep_missing=True, events={40: lambda nodes, _: setattr(nodes[owner], "publishing", False)})
    for node in nodes:
        # channels 18 and 24 share the stopped pilot node, and 24 carries the untested pair before it stops
        before = [(c, s, code) for c, s, code in codes(node, first=3) if c == 29 or s // N_F - START < 40]
        assert any(code == msg.UNTESTED for _, _, code in before)
        assert all(code == expected(c, s, keep_missing=True) for c, s, code in before)
        late = {code for _, _, code in codes(node, first=45, channels={18, 24})}
        assert late and late <= {msg.PILOT_ABSENT, msg.RELAY_MISSING}


def test_pilots_are_bound_as_the_detector_binds_them():
    roles = msg.bundle_roles(BUNDLE)
    nodes = make_nodes([])
    owners = {c: [n.name for n in nodes if c in n.bound] for c in (18, 24, 29, 37)}
    assert owners == {c: [f"gpu{k % PIPELINES}"] for c, k in {**PILOT_BINS, 37: CONTROL_BIN}.items()}
    for node in nodes:
        assert all(node.coarse_freq[f] == roles.pilots[c] for c, f in node.bound.items())
        assert not node.published >> (37 - 14) & 1  # the control is bound but not relayed


def test_permanent_list_is_cluster_wide_and_masks_a_listed_pilot_s_channel():
    sister = 2870  # a channel 29 bin
    permanent = frozenset({PILOT_BINS[29], sister, 2049})  # 2049 is outside every DTV channel
    nodes, _ = run(40, permanent=permanent)
    assert not any(29 in n.bound for n in nodes)
    for node in nodes:
        assert node.local == [18, 24]
        assert msg.detector_permanent(permanent, node.coarse_freq) == sorted(permanent & set(node.coarse_freq))
        assert all(code == expected(c, s) for c, s, code in codes(node, first=3))
        s, row = node.frames_out[-1]
        for k, code in zip(node.coarse_freq, node.decision_frame(row)):
            channels = msg.bin_channels(msg.PATHFINDER, k)
            if k in permanent or 29 in channels:
                assert code == msg.MASKED | msg.REJECT_BIT
            elif {18, 24} & set(channels):
                (c,) = {18, 24} & set(channels)
                assert code == expected(c, s)
            else:
                assert code == msg.NOT_RELAYED


def test_decision_round_trip():
    pairs, prev = ((2**64 - 2, 2**63 + 1),), (msg.UNTESTED_PAIR,)
    d = msg.Decision(msg.PATHFINDER, EPOCH, 1000 * N_F, N_F, 18, 1, HASH, msg.channel_mask(WORDS), 7, 9, 3, pairs, prev)
    raw = msg.encode(d)
    assert len(raw) == 88 and msg.decode(raw) == d
    first = d._replace(prev_pairs=())
    assert len(msg.encode(first)) == 72 and msg.decode(msg.encode(first)) == first
    assert msg.decode(raw[:-16]) is None  # length disagrees with M + P
    bad = bytearray(raw)
    bad[31] = 2  # P, at offset 31, must be 0 or M
    assert msg.decode(bytes(bad)) is None


def test_keep_is_pilotproxy_v3_keep():
    top = 2**64 - 1
    assert msg.keep(3, 1, 3 << 16) == 1 and msg.keep(3 * 2**16 + 1, 2**16, 3 << 16) == 0
    assert msg.keep(top, top, 1 << 16) == 1 and msg.keep(top, top - 1, 1 << 16) == 0
    assert msg.keep(top, 1, top) == 0 and msg.keep(0, 1, 1) == 1
    assert msg.keep(5, 0, top) == -1


def test_bundle_roles():
    bundle = dict(profiles=[profile(18, 2531), profile(24, 2715, power_limit_multiplier_q16=90000),
                            profile(37, 3115, status="control"), profile(29, 2869, status="pending_campaign")])
    roles = msg.bundle_roles(bundle, frozenset({2869}))
    assert roles.words == {18: 70000, 24: 90000} and roles.masked == {29}
    assert roles.pilots == {18: 2531, 24: 2715, 37: 3115}
    with pytest.raises(ValueError, match="pending_campaign"):
        msg.bundle_roles(bundle)
    old = profile(18, 2531)
    old["fine_calibration"]["decision_version"] = "fine_decision_v2"
    with pytest.raises(ValueError, match="fine_decision_v3"):
        msg.bundle_roles(dict(profiles=[old]))
    with pytest.raises(ValueError, match="receiver_channel_id"):
        msg.bundle_roles(dict(profiles=[profile(18, None)]))


def test_bin_channels_are_exact():
    pathfinder = {k: msg.bin_channels(msg.PATHFINDER, k) for k in range(4096)}
    straddling = [k for k, cs in pathfinder.items() if len(cs) == 2]
    assert len(straddling) == 23 and straddling[0] == 2437 and pathfinder[2437] == (14, 15)
    assert msg.bin_channels(msg.CHIME_UPGRADE, 768) == (18, 19)  # its center is the 500 MHz edge
    assert sum(len(msg.bin_channels(msg.CHIME_UPGRADE, f)) == 2 for f in range(1024)) == 23
    assert all(len(msg.bin_channels(msg.PATHFINDER, k)) == 1 for k in PILOT_BINS.values())
    # CHIME bins are twice as wide, and five pilot bins also overlap the channel below (guide Section 3.1)
    chime_pilots = {c: round((800 - (470 + 6 * (c - 14) + 0.309441)) / 0.390625) for c in range(14, 38)}
    assert {c: f for c, f in chime_pilots.items() if len(msg.bin_channels(msg.CHIME_UPGRADE, f)) == 2} == {
        15: 829, 18: 783, 26: 660, 29: 614, 32: 568}
    assert all(c in msg.bin_channels(msg.CHIME_UPGRADE, f) for c, f in chime_pilots.items())


def test_straddling_bin_keeps_only_when_both_channels_keep():
    roles_bundle = dict(profiles=[profile(14, 2408), profile(15, 2439)])
    roles = msg.bundle_roles(roles_bundle)
    node = Node("gpu0", msg.PATHFINDER, EPOCH, N_F, (2437, 2440), roles, HASH, [])
    assert node.local == [14, 15]
    keep14, reject15 = msg.VALID, msg.RELAY_MISSING | msg.REJECT_BIT
    assert node.decision_frame({14: keep14, 15: msg.VALID}) == [msg.VALID, msg.VALID]
    assert node.decision_frame({14: keep14, 15: reject15}) == [reject15, reject15]
    p = frozenset({2439})  # channel 15's pilot, so channel 15 is masked outright
    masked = Node("gpu0", msg.PATHFINDER, EPOCH, N_F, (2437, 2440), msg.bundle_roles(roles_bundle, p), HASH, [],
                  permanent=p)
    assert masked.decision_frame({14: keep14}) == [msg.MASKED | msg.REJECT_BIT] * 2


def test_channel_with_its_pilot_on_no_node_is_found_before_and_during_the_run(tmp_path):
    bundle = dict(profiles=BUNDLE["profiles"] + [profile(33, 5000, power_limit_multiplier_q16=1 << 16)])
    lists = [[k for k in range(2048, 4096) if k % PIPELINES == p] for p in range(PIPELINES)]
    assert msg.unpiloted(msg.bundle_roles(bundle), lists) == [33]
    assert msg.unpiloted(msg.bundle_roles(BUNDLE), lists) == []
    (tmp_path / "b.json").write_text(json.dumps(bundle))
    (tmp_path / "f.json").write_text(json.dumps(lists))
    assert preflight.main([str(tmp_path / "b.json"), str(tmp_path / "f.json")]) == 1
    assert preflight.main([str(tmp_path / "b.json"), str(tmp_path / "f.json"), "--permanent", "5000"]) == 0
    nodes, brokers = run(90, bundle=bundle)
    assert brokers[0].unpublished == msg.channel_mask([33])
    for node in nodes:
        assert all(code == expected(c, s) for c, s, code in codes(node, first=3, channels={18, 24, 29}))
        assert {code for _, _, code in codes(node, first=3, channels={33})} == {msg.RELAY_MISSING | msg.REJECT_BIT}


def test_detector_list_must_be_p_on_the_node_s_bins():
    freqs = (2531, 2532, 2715)
    permanent = frozenset({2532, 2049})  # 2049 is on another node
    roles = msg.bundle_roles(BUNDLE, permanent)
    Node("gpu0", msg.PATHFINDER, EPOCH, N_F, freqs, roles, HASH, [], permanent=permanent, detector_list=(2532,))
    for wrong in ((), (2532, 2049), (2531, 2532)):
        with pytest.raises(ValueError, match="permanent_mask_freq_ids"):
            Node("gpu0", msg.PATHFINDER, EPOCH, N_F, freqs, roles, HASH, [], permanent=permanent, detector_list=wrong)


# deterministic receiver tests: no brokers, messages handed to datagram_received

def pipeline(p, **extra):
    freqs = tuple(k for k in range(2048, 4096) if k % PIPELINES == p)
    node = Node(f"gpu{p}", msg.PATHFINDER, EPOCH, N_F, freqs, msg.bundle_roles(BUNDLE), HASH, [], dtv_stat(freqs),
                seed=p + 1, **extra)
    node.sent = []
    node._send = lambda raw, node=node: node.sent.append(raw)
    return node


def frame(i):
    return (START + i) * N_F


def test_publisher_sends_previous_pairs_only_after_the_batch_before():
    pub = pipeline(PILOT_BINS[29] % PIPELINES)
    for i in range(5):
        pub.publishing = i not in (2, 3)  # a pause of two frames
        pub.tick(frame(i))
        pub.publish(frame(i))
    sent = [m for m in map(msg.decode, pub.sent) if isinstance(m, msg.Decision) and m.channel == 29]
    assert [m.s for m in sent] == [frame(0), frame(1), frame(4)]
    assert [m.prev_pairs for m in sent] == [(), (tuple(detector(29)(START)),), ()]


def test_paused_publisher_never_lends_a_pair_to_another_frame():
    owner = PILOT_BINS[29] % PIPELINES
    nodes, _ = run(60, events={40: lambda nodes, _: setattr(nodes[owner], "publishing", False),
                               42: lambda nodes, _: setattr(nodes[owner], "publishing", True)})
    for node in nodes:
        for c, s, code in codes(node, first=3, channels={29}):
            if code & 0x0F == msg.VALID:
                assert code == expected(c, s), (node.name, s // N_F - START)


def receiver_and_publisher():
    pub, rx = pipeline(PILOT_BINS[29] % PIPELINES), pipeline((PILOT_BINS[29] + 1) % PIPELINES, relay_id=1)
    rx.tick(frame(0))  # a registration is dated by the receiver's capture clock
    pub.register()
    rx.datagram_received(pub.sent[-1], None)
    return pub, rx


def deliver(pub, rx, i):
    """Publish frame i on the pilot node and hand its channel-29 decision to the receiver."""
    pub.tick(frame(i))
    pub.publish(frame(i))
    raw = next(r for r in reversed(pub.sent) if isinstance(msg.decode(r), msg.Decision) and msg.decode(r).channel == 29)
    rx.datagram_received(raw, None)
    return msg.decode(raw)


def absent(c, s_from, relay):
    return msg.encode(msg.Absent(msg.PATHFINDER, EPOCH, s_from, N_F, c, 0, 0, relay, 1))


def test_absent_and_fast_fail_end_only_at_or_after_their_first_frame():
    pub, rx = receiver_and_publisher()
    rx.tick(frame(0))
    deliver(pub, rx, 0)
    for i in (1, 2, 3):
        rx.tick(frame(i))
    rx.datagram_received(absent(29, frame(3), relay=1), None)
    assert rx.absent[29] == frame(3) and rx.fastfail[29] == frame(3)
    # a decision of the same session for an earlier frame ends neither
    d = deliver(pub, rx, 1)
    assert d.s < frame(3) and rx.absent[29] == frame(3) and rx.fastfail[29] == frame(3)
    # nor does one outside the store horizon (check 6)
    far = msg.encode(d._replace(s=frame(3) + (rx.params.future + 1) * N_F, prev_pairs=()))
    rx.datagram_received(far, None)
    assert rx.absent[29] == frame(3) and rx.fastfail[29] == frame(3)
    assert (29, frame(3) + (rx.params.future + 1) * N_F) not in rx.store
    deliver(pub, rx, 3)
    assert 29 not in rx.absent and rx.fastfail[29] is None


def test_a_new_session_ends_absent_and_fast_fail():
    pub, rx = receiver_and_publisher()
    rx.tick(frame(0))
    deliver(pub, rx, 0)
    rx.tick(frame(1))
    rx.datagram_received(absent(29, frame(5), relay=1), None)
    pub.restart()
    rx.datagram_received(pub.sent[-1], None)  # the new registration
    deliver(pub, rx, 1)
    assert 29 not in rx.absent and rx.fastfail[29] is None


def test_absent_is_taken_only_from_the_allowed_relay():
    pub, rx = receiver_and_publisher()
    rx.tick(frame(0))
    rx.datagram_received(absent(29, frame(1), relay=2), None)  # the standby
    assert 29 not in rx.absent and rx.fastfail[29] is None
    rx.datagram_received(absent(29, frame(1), relay=1), None)
    assert rx.absent[29] == frame(1)
    unset = pipeline(1)
    unset.tick(frame(0))
    unset.datagram_received(absent(29, frame(1), relay=1), None)
    assert 29 not in unset.absent


class Sink:
    def __init__(self):
        self.sent = []

    def sendto(self, raw, addr):
        self.sent.append((msg.decode(raw), addr))


def test_broker_restarts_its_clock_on_a_new_epoch():
    pub = pipeline(PILOT_BINS[29] % PIPELINES)
    rx = pipeline((PILOT_BINS[29] + 1) % PIPELINES)
    broker = Broker(1, primary=True)  # A = 3
    broker.transport = Sink()
    for node, addr in ((pub, "pub"), (rx, "rx")):
        node.register()
        broker.datagram_received(node.sent[-1], addr)
    for i in range(40):
        pub.tick(frame(i))
        pub.publish(frame(i))
        for raw in [r for r in pub.sent if isinstance(msg.decode(r), msg.Decision)][-3:]:
            broker.datagram_received(raw, "pub")
        pub.sent.clear()
    assert broker.epoch == EPOCH and broker.s == frame(39)
    # after a resync every node runs in a later epoch, with frames that start again from a low s
    resync = EPOCH + 10**9
    for node in (pub, rx):
        node.epoch = resync
        node.restart()
        broker.datagram_received(node.sent[-1], node.name)
    assert broker.epoch == resync and broker.s is None and len(broker.regs) == 2
    pub.publishing = True
    for i in range(3):
        pub.tick(frame(i))
        pub.publish(frame(i))
        for raw in [r for r in pub.sent if isinstance(msg.decode(r), msg.Decision)]:
            broker.datagram_received(raw, "pub")
        pub.sent.clear()
    assert broker.s == frame(2)  # the new epoch advances the clock again
    # the publisher falls silent, and the clock of the new epoch still reports it
    other = pipeline(PILOT_BINS[18] % PIPELINES)
    other.epoch = resync
    other.register()
    broker.datagram_received(other.sent[-1], "other")
    for i in range(3, 12):
        other.tick(frame(i))
        other.publish(frame(i))
        for raw in [r for r in other.sent if isinstance(msg.decode(r), msg.Decision)]:
            broker.datagram_received(raw, "other")
        other.sent.clear()
    assert any(isinstance(m, msg.Absent) and m.channel == 29 and m.epoch == resync for m, _ in broker.transport.sent)
    # a message of the old epoch is refused
    refused = broker.stats["refused"]
    old = msg.encode(msg.Register(msg.PATHFINDER, EPOCH, N_F, 7, 7, rx.relayed, 0, HASH, (2048,)))
    broker.datagram_received(old, "late")
    assert broker.stats["refused"] == refused + 1 and broker.epoch == resync


def test_a_channel_outside_14_to_37_fails_the_format_check():
    d = msg.Decision(msg.PATHFINDER, EPOCH, frame(0), N_F, 29, 1, HASH, 0, 1, 1, 1, ((1, 2),))
    assert msg.decode(msg.encode(d)) == d
    for c in (13, 38):
        assert msg.decode(msg.encode(d._replace(channel=c))) is None
        assert msg.decode(absent(c, frame(0), relay=1)) is None
    assert msg.decode(absent(29, frame(0), relay=1)) is not None

