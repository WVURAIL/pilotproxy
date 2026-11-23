"""Deterministic testbench: Node and Broker on a fake network and a fake frame clock.

No sockets, sleeps or wall clock. Each bench frame ticks every node's capture clock, delivers every
datagram that is due, runs every detector, and delivers again. A rule drops a datagram or delays it by
whole frames, so a message delayed k frames arrives after the capture tick k frames later. Each test
names the guide section it checks. The table maps the tests to the replay cases of guide Section 7.

| Section 7 case | test |
|---|---|
| clean pass | test_clean_pass_matches_the_offline_reference |
| 1, one message dropped | test_one_lost_message_is_recovered_by_the_repeat |
| 2, two consecutive messages dropped | test_two_lost_messages_leave_one_batch_relay_missing, test_two_lost_messages_and_the_silence_threshold |
| 3, both carriers past D | test_both_carriers_of_a_frame_past_the_deadline |
| 4, duplicate, epoch, hash, off-boundary s | test_acceptance_checks_change_no_frame, test_channel_with_no_local_bins_is_dropped_without_an_event |
| 5, pilot silenced | test_silent_pilot_is_reported_absent_while_another_publisher_is_live, test_no_absent_without_another_publisher |
| 6, pilot lagging | test_pilot_lagging_under_d_stays_valid_and_is_never_absent, test_pilot_lagging_beyond_d_fails_fast_and_holds_again |
| 7, pilot restarted | test_restarted_pilot_retires_its_old_session, test_a_pause_or_a_restart_inside_a_batch_lends_no_pair |
| 8, sibling restarted | test_restarted_sibling_waits_at_most_r_ref |
| 9, duplicate publisher | test_duplicate_publisher_is_refused_until_one_registration_expires, test_a_conflict_on_every_published_channel_clears_at_the_broker |
| 10, rolling change | test_rolling_change_of_the_bundle_hash, test_rolling_change_of_the_relayed_set, test_persistent_mismatch_at_m_above_k_stays_id_mismatch, test_a_claimant_on_other_inputs_is_no_conflict_at_the_broker |
| 11, UNTESTED and NO_DECISION | test_untested_pair_is_decided_by_k_pi, test_d_rho_0_is_no_decision_and_always_rejected |
| 12, NOT_RELAYED | test_not_relayed_bins_are_unchanged |
| 13, network thread hung, relay failover | test_hung_network_thread_fails_fast_after_k, test_standby_broker_carries_every_decision |
| 15, mutual dependency | not simulated: no stage here blocks on a buffer, so no deadlock can occur. test_hung_network_thread_fails_fast_after_k, with the stall on a pilot node, shows only that a stall on one node leaves the others unaffected |
| 16, the (B) budget | test_messages_delayed_d_minus_1_are_all_valid, test_late_leader_of_s_locks_no_publisher_out |
| 17, epoch change | test_epoch_change, test_broker_restarted_before_the_old_nodes_stop_keeps_the_old_epoch, test_broker_given_the_epoch_serves_the_new_cluster_while_old_nodes_send |

Case 14, the writer watchdog, has no counterpart: the prototype has no watchdog. The resolution order,
the deadline, fast-fail, registration expiry, the broker's capture clock and the parameter checks have tests of
their own.
"""
import hashlib
import heapq
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from relay import messages as msg
from relay import preflight
from relay import broker as relay_broker
from relay.broker import Broker
from relay.node import Node
from relay.test_relay import (BUNDLE, CONTROL_BIN, EPOCH, HASH, N_F, PILOT_BINS, PIPELINES, START, WORDS, detector,
                              dtv_stat, expected, profile)

PILOT = {c: k % PIPELINES for c, k in PILOT_BINS.items()}  # the pipeline of each pilot: 29 on gpu1, 18 and 24 on gpu3
RELAYED = (18, 24, 29)
REJECT = msg.REJECT_BIT
RM, PA, IM = msg.RELAY_MISSING | REJECT, msg.PILOT_ABSENT | REJECT, msg.ID_MISMATCH | REJECT


class Transport:
    def __init__(self, net, addr):
        self.net, self.addr = net, addr

    def sendto(self, raw, addr):
        self.net.send(self.addr, addr, raw)

    def close(self):
        self.net.endpoints.pop(self.addr, None)


class Net:
    """Datagrams between named endpoints, delivered in the order sent once their frame is due."""

    def __init__(self):
        self.endpoints = {}
        self.queue = []  # heap of (due frame, sequence, source, destination, datagram)
        self.seq = itertools.count()
        self.frame = 0
        self.rule = lambda src, dst, m: 0  # frames of delay, or None to drop
        self.log = []  # (frame, source, destination, message) of every datagram sent, dropped or not

    def attach(self, addr, protocol):
        self.endpoints[addr] = protocol
        protocol.connection_made(Transport(self, addr))

    def send(self, src, dst, raw):
        m = msg.decode(raw)
        self.log.append((self.frame, src, dst, m))
        delay = self.rule(src, dst, m)
        if delay is not None:
            heapq.heappush(self.queue, (self.frame + delay, next(self.seq), src, dst, raw))

    def flush(self):
        while self.queue and self.queue[0][0] <= self.frame:
            _, _, src, dst, raw = heapq.heappop(self.queue)
            if dst in self.endpoints:
                self.endpoints[dst].datagram_received(raw, src)

    def sent(self, kind, src=None, dst=None):
        return [(f, m) for f, a, b, m in self.log
                if isinstance(m, kind) and src in (None, a) and dst in (None, b)]


class Bench:
    """Four Pathfinder pipelines with channels 18, 24 and 29 bound, as in test_relay, and its brokers."""

    def __init__(self, brokers=1, params=msg.Params(), **node_args):
        self.net, self.params, self.i, self.first = Net(), params, 0, START
        self.node_args = node_args
        self.roles = msg.bundle_roles(BUNDLE, node_args.get("permanent", frozenset()))
        self.brokers = [None] * brokers
        for b in range(brokers):
            self.broker(b + 1)
        self.nodes = [self.pipeline(p) for p in range(PIPELINES)]
        self.order = None  # the nodes in the order their detectors publish, the list order when None

    def broker(self, b=1, **args):
        """Start relay instance b, 1 the primary, or restart it as a new process, on the bench's frame clock."""
        broker = self.brokers[b - 1] = Broker(b, primary=b == 1, params=self.params,
                                              clock=lambda: self.i * msg.FRAME_SECONDS, **args)
        self.net.attach(f"broker{b}", broker)
        return broker

    def pipeline(self, p, name=None, addr=None, seed=None, epoch=EPOCH, bundle_hash=HASH, roles=None):
        """Pipeline p: every fourth coarse_freq from 2048."""
        freqs = tuple(k for k in range(2048, 4096) if k % PIPELINES == p)
        node = Node(name or f"gpu{p}", msg.PATHFINDER, epoch, N_F, freqs, roles or self.roles, bundle_hash,
                    [f"broker{b + 1}" for b in range(len(self.brokers))], dtv_stat(freqs), params=self.params,
                    relay_id=1, seed=seed or p + 1, clock=lambda: float(self.i), **self.node_args)
        self.net.attach(addr or node.name, node)
        return node

    def node(self, name):
        return next(n for n in self.nodes if n.name == name)

    def replace(self, name, **args):
        """Restart a pipeline as a new process: a new session and an empty store."""
        old = self.node(name)
        new = self.pipeline(int(name[3:]), seed=100 + self.i, **args)
        self.nodes[self.nodes.index(old)] = new
        return new

    def s(self, i=None):
        return (self.first + (self.i if i is None else i)) * N_F

    def run(self, frames, at=None):
        for _ in range(frames):
            if at and self.i in at:
                at[self.i](self)
            self.net.frame, s = self.i, self.s()
            for node in self.nodes:
                node.tick(s)
            self.net.flush()
            for node in self.order or self.nodes:
                node.publish(s)
            self.net.flush()
            self.i += 1
        return self


def frame_of(s):
    return s // N_F - START


def wrong(node, keep_missing=False):
    """{(c, frame): code} of every written frame that differs from the offline reference of test_relay."""
    return {(c, frame_of(s)): row[c] for s, row in node.frames_out for c in RELAYED
            if row[c] != expected(c, s, keep_missing)}


def events(node, *kinds):
    return [e for e in node.events if not kinds or e[0] in kinds]


def decision(pub, c, i, pair=None, prev=(), counter=None, **changes):
    """pub's DECISION for channel c at bench frame i, with fields changed as given."""
    pair = pair or tuple(detector(c)(START + i))
    d = msg.Decision(msg.PATHFINDER, pub.epoch, (START + i) * N_F, N_F, c, 1, pub.bundle_hash, pub.relayed,
                     pub.node, pub.session, i + 1 if counter is None else counter, (pair,), prev)
    return msg.encode(d._replace(**changes))


def absent(c, i, relay=1, offset=0):
    return msg.encode(msg.Absent(msg.PATHFINDER, EPOCH, (START + i) * N_F + offset, N_F, c, 0, 0, relay, 1))


def registration(node):
    return msg.encode(msg.Register(node.instrument, node.epoch, node.n_f, node.node, node.session, node.relayed,
                                   node.published, node.bundle_hash, node.coarse_freq))


def lone_receiver(**args):
    """gpu0 with no network, holding the registrations of gpu1 and gpu3, and channel 29 decided for frame 0."""
    bench = Bench(brokers=0, **args)
    rx = bench.nodes[0]
    rx.tick(bench.s(0))
    for p in (PILOT[29], PILOT[18]):
        rx.datagram_received(registration(bench.nodes[p]), None)
    rx.datagram_received(decision(bench.nodes[PILOT[29]], 29, 0), None)
    return bench, rx


def test_clean_pass_matches_the_offline_reference():
    """Section 7, the clean pass: one decision frame per local frame, each equal to the reference, at once."""
    bench = Bench().run(60)
    for node in bench.nodes:
        assert len(node.frames_out) == 60 and not wrong(node)
        assert node.events == [] and node.alarms == []
        assert node.lag and max(node.lag) == 0  # in frames of the fake clock
    assert bench.brokers[0].stats["absent"] == 0 and bench.brokers[0].alarms == []
    sent = bench.net.sent(msg.Decision, src="gpu1")
    assert {m.channel for _, m in sent} == {29}  # the control 37 is bound on gpu3 and never published
    assert [len(m.prev_pairs) for _, m in sent][:3] == [0, 1, 1]  # the first message of a session claims nothing


def test_acceptance_checks_change_no_frame():
    """Guide Section 3.4, checks 1 to 6, and Section 7 case 4: the output equals the clean pass, one event each."""
    clean = Bench().run(30).nodes[0]
    bench = Bench()
    rx, pub = bench.nodes[0], bench.nodes[PILOT[29]]
    bad = []

    def inject(b):
        good = msg.Decision(msg.PATHFINDER, EPOCH, b.s(), N_F, 29, 1, HASH, rx.relayed, pub.node, pub.session,
                            7, ((1, 1),))
        raw = msg.encode(good)
        cap = rx.s_cap
        bad.extend([
            ("format", b"\x00" + raw[1:]),  # magic
            ("format", raw[:2] + b"\x01" + raw[3:]),  # version 1 is withdrawn
            ("format", raw[:3] + b"\x04" + raw[4:]),  # type
            ("format", raw[:4] + b"\x00\x03" + raw[6:]),  # instrument
            ("format", raw[:-1]),  # length
            ("epoch", msg.encode(good._replace(epoch=EPOCH + 1))),
            ("epoch", msg.encode(good._replace(n_f=2 * N_F))),
            ("deployment", msg.encode(good._replace(bundle_hash=HASH ^ 1))),
            ("deployment", msg.encode(good._replace(relayed=rx.relayed | msg.channel_mask([30])))),
            ("channel", msg.encode(good._replace(channel=30))),  # not relayed
            ("publisher", msg.encode(good._replace(node=pub.node ^ 1))),
            ("publisher", msg.encode(good._replace(session=pub.session ^ 1))),
            ("relay", absent(29, b.i, relay=2)),  # only the primary sends ABSENT
            ("frame", msg.encode(good._replace(s=b.s() + N_F // 2))),
            ("frame", msg.encode(good._replace(s=cap + (rx.params.future + 1) * N_F))),
            ("frame", msg.encode(good._replace(s=cap - rx.params.d * N_F))),
            ("frame", absent(29, b.i, offset=N_F // 2)),
        ])
        for _, raw in bad:
            rx.datagram_received(raw, "injected")

    def duplicate(b):
        (_, last), = [(f, m) for f, m in b.net.sent(msg.Decision, dst="gpu0") if f == 20 and m.channel == 29]
        rx.datagram_received(msg.encode(last), "injected")

    bench.run(30, at={20: inject, 21: duplicate})
    assert rx.frames_out == clean.frames_out
    assert [e[0] for e in rx.events] == [what for what, _ in bad] + ["duplicate"]
    # only a well-formed DECISION inside the horizon that fails check 3 or 5 marks its frame
    assert rx.rejected == {(29, bench.s(20))}
    assert rx.alarms == [] and 29 not in rx.absent


def test_refused_register_is_alarmed_by_every_receiver_and_the_broker():
    """Guide Section 3.4: a REGISTER that fails checks 1 to 3 is refused, logged and alarmed, by the relay layer and
    by every receiver. The publisher's next good REGISTER clears the receiver's alarm."""
    bench, rx = lone_receiver()
    pub = bench.nodes[PILOT[29]]
    good = msg.decode(registration(pub))
    regs = dict(rx.regs)
    rx.datagram_received(msg.encode(good)[:-1], None)  # check 1, the length
    for bad in (good._replace(epoch=EPOCH - 1), good._replace(n_f=2 * N_F), good._replace(bundle_hash=HASH ^ 1),
                good._replace(relayed=0)):
        rx.datagram_received(msg.encode(bad), None)
        assert rx.regs == regs and ("REGISTER refused", pub.node) in rx.raised
        rx.datagram_received(msg.encode(good), None)
        assert ("REGISTER refused", pub.node) not in rx.raised
    assert rx.alarms == [("REGISTER refused", "format")] + [("REGISTER refused", pub.node)] * 4
    assert [e[0] for e in rx.events] == ["format", "epoch", "epoch", "deployment", "deployment"]

    bench = Bench().run(2)
    broker, pub = bench.brokers[0], bench.nodes[PILOT[29]]
    good = msg.decode(registration(pub))
    regs = {n: r.reg for n, r in broker.regs.items()}
    broker.datagram_received(msg.encode(good)[:-1], "injected")
    broker.datagram_received(msg.encode(good._replace(epoch=EPOCH - 1)), "injected")
    broker.datagram_received(msg.encode(good._replace(epoch=EPOCH + 1)), "injected")
    broker.datagram_received(msg.encode(good._replace(n_f=2 * N_F)), "injected")
    assert {n: r.reg for n, r in broker.regs.items()} == regs and broker.stats["epoch"] == 3
    broker.datagram_received(msg.encode(good._replace(coarse_freq=good.coarse_freq[:-1])), "gpu1")
    assert broker.alarms == ["malformed REGISTER from injected refused",
                             f"REGISTER of node {pub.node:08x} for epoch {EPOCH - 1} and N_f {N_F} refused",
                             f"REGISTER of node {pub.node:08x} for epoch {EPOCH + 1} and N_f {N_F} refused",
                             f"REGISTER of node {pub.node:08x} for epoch {EPOCH} and N_f {2 * N_F} refused",
                             f"node ID {pub.node:08x} registered twice with different frequency lists"]


def test_broker_takes_n_f_from_the_instrument_and_refuses_s_off_a_frame_boundary():
    """Guide Sections 3.1 and 3.4, checks 2 and 6: a first message with another N_f, or none, sets nothing at the
    broker, and a DECISION off a frame boundary is not forwarded and does not move S."""
    bench = Bench()
    broker, pub = bench.brokers[0], bench.nodes[PILOT[29]]
    for n_f in (0, 2 * N_F):
        broker.datagram_received(msg.encode(msg.decode(registration(pub))._replace(n_f=n_f)), "gpu9")
        broker.datagram_received(decision(pub, 29, 0, n_f=n_f), "gpu9")
    assert broker.epoch is None and broker.stats["epoch"] == 4
    bench.run(20)
    assert broker.n_f == N_F and all(not wrong(node) for node in bench.nodes)
    forwarded, s = broker.stats["forwarded"], broker.s
    broker.datagram_received(decision(pub, 29, 20, s=bench.s(20) + N_F // 2), "gpu1")
    assert broker.stats["forwarded"] == forwarded and broker.s == s


def test_channel_with_no_local_bins_is_dropped_without_an_event():
    """Guide Section 3.4, check 4: a DECISION or ABSENT for a relayed channel with no local bins leaves no event."""
    bench = Bench(brokers=0)
    pub = bench.nodes[PILOT[29]]
    rx = Node("gpu9", msg.PATHFINDER, EPOCH, N_F, (2531, 2532), bench.roles, HASH, [], relay_id=1)
    assert rx.local == [18]
    rx.tick(bench.s(0))
    rx.datagram_received(registration(pub), None)
    rx.datagram_received(decision(pub, 29, 0), None)
    rx.datagram_received(absent(29, 0), None)
    rx.datagram_received(decision(pub, 30, 0, pair=(1, 1)), None)
    assert [e[0] for e in rx.events] == ["channel"]


@pytest.mark.parametrize("held", [set(x) for n in range(4) for x in itertools.combinations(
    ("decision", "absent", "rejected"), n)], ids=lambda h: "+".join(sorted(h)) or "nothing")
def test_resolution_order(held):
    """Guide Section 3.5: an accepted decision, then ABSENT, then a rejected message, then nothing."""
    bench, rx = lone_receiver()
    pub = bench.nodes[PILOT[29]]
    i = 2  # ahead of the capture clock, inside the store horizon
    if "rejected" in held:
        rx.datagram_received(decision(pub, 29, i, bundle_hash=HASH ^ 1), None)
    if "decision" in held:
        rx.datagram_received(decision(pub, 29, i), None)
    if "absent" in held:
        # an ABSENT recorded after the decision arrived: the decision takes precedence for that frame
        rx.datagram_received(absent(29, i), None)
    for j in range(1, i + rx.params.d + 1):
        rx.tick(bench.s(j))
    want = (msg.VALID if "decision" in held else msg.PILOT_ABSENT if "absent" in held
            else msg.ID_MISMATCH if "rejected" in held else msg.RELAY_MISSING)
    assert rx.resolved[(29, bench.s(i))] & 0x0F == want


def test_a_rejected_message_marks_only_its_own_frames():
    """Guide Section 3.5: a frame with nothing is RELAY_MISSING though a message for the frame before was rejected.

    Only in fast-fail does a rejected message of the last K frames choose ID_MISMATCH (DESIGN.md).
    """
    bench, rx = lone_receiver()
    pub = bench.nodes[PILOT[29]]
    rx.datagram_received(decision(pub, 29, 1, bundle_hash=HASH ^ 1), None)
    rx.datagram_received(decision(pub, 29, 1), None)
    for j in range(1, 2 + rx.params.d + 1):
        rx.tick(bench.s(j))
    assert rx.resolved[(29, bench.s(1))] & 0x0F == msg.VALID
    assert rx.resolved[(29, bench.s(2))] == RM


def test_first_accepted_decision_is_used_and_a_resolved_frame_is_final():
    """Guide Section 3.5: only the first accepted decision for (c, s) counts, and a later one is logged as late."""
    bench, rx = lone_receiver()
    pub = bench.nodes[PILOT[29]]
    word = rx.words[29] >> 16
    rx.datagram_received(decision(pub, 29, 1, pair=(word, 1), counter=2), None)  # keeps
    rx.datagram_received(decision(pub, 29, 1, pair=(word + 1, 1), counter=3), None)  # would reject
    rx.tick(bench.s(1))
    assert rx.resolved[(29, bench.s(1))] == msg.VALID
    assert [e[0] for e in rx.events] == ["late"]
    # in fast-fail frame 2 resolves at completion, and its decision then changes nothing
    rx.datagram_received(absent(29, 2), None)
    rx.tick(bench.s(2))
    rx.datagram_received(decision(pub, 29, 2, counter=4), None)
    assert rx.resolved[(29, bench.s(2))] == PA and events(rx, "late")[-1][2] == bench.s(2)


@pytest.mark.parametrize("hung", [0, PILOT[29], PILOT[18]], ids=["sibling", "pilot-29", "pilot-18-24"])
def test_hung_network_thread_fails_fast_after_k(hung):
    """Guide Sections 3.5 and 3.8; Section 7 cases 13 and 15.

    A node's network thread hangs for 30 frames. Its frames of every channel it does not publish resolve
    RELAY_MISSING at D, K of them held, and then at completion in fast-fail. The first decision after the
    hang ends fast-fail, and the Q-th non-VALID frame raises an alarm. The node keeps publishing, its own
    channels and every other node are unaffected, and so no node waits on another.
    """
    bench = Bench()
    name = f"gpu{hung}"
    rx = bench.node(name)
    bench.net.rule = lambda src, dst, m: None if dst == name and 10 <= bench.i < 40 else 0
    depth, raised_at = [], {}
    for _ in range(60):
        bench.run(1)
        depth.append(bench.i - len(rx.frames_out))
        for a in rx.alarms:
            raised_at.setdefault(a, bench.i - 1)
    p = bench.params
    others = [c for c in RELAYED if c not in rx.bound]
    assert wrong(rx) == {(c, j): RM for c in others for j in range(10, 41)}
    # D frames held, K frames resolved at D, then the normal pace
    assert depth == [0] * 10 + list(range(1, p.d + 1)) + [p.d] * (p.k - 1) + [0] * (60 - 10 - p.d - p.k + 1)
    first_ff = 10 + p.k
    assert all(rx.resolved[(c, bench.s(j))] == RM for c in others for j in range(first_ff, 41))
    assert [a for a in rx.alarms if a[0] == "non-VALID"] == [("non-VALID", c) for c in others]
    # frame 10 + Q - 1, the Q-th non-VALID frame, resolves at its completion in fast-fail
    assert all(raised_at[("non-VALID", c)] == 10 + p.alarm - 1 for c in others)
    assert ("non-VALID", others[0]) not in rx.raised  # cleared by the first VALID frame
    for node in bench.nodes:
        if node is not rx:
            assert not wrong(node)
    assert bench.brokers[0].stats["absent"] == 0


def test_hung_network_thread_ends_fast_fail_only_at_or_after_s_ff():
    """Guide Section 3.5, fast-fail exit: a decision for a frame before s_ff never ends it.

    After K frames resolved at D, every frame before s_ff is at its deadline, so check 6 drops such a decision.
    test_absent_and_fast_fail_end_only_at_or_after_their_first_frame checks the rule inside the horizon.
    """
    bench = Bench()
    rx, pub = bench.nodes[0], bench.nodes[PILOT[29]]
    bench.net.rule = lambda src, dst, m: None if dst == "gpu0" and 10 <= bench.i < 20 else 0
    bench.run(10 + bench.params.k + bench.params.d)  # the K-th frame resolved at D is the last tick
    s_ff = rx.fastfail[29]
    assert s_ff == bench.s(10 + bench.params.k)
    rx.datagram_received(decision(pub, 29, frame_of(s_ff) - 1, counter=99), None)  # outside the store horizon
    assert rx.fastfail[29] == s_ff and events(rx, "frame")[-1][1:3] == (29, s_ff - N_F)
    rx.datagram_received(decision(pub, 29, frame_of(s_ff), counter=100), None)
    assert rx.fastfail[29] is None


@pytest.mark.parametrize("m", [1, 2])
def test_absent_and_fast_fail_end_only_at_or_after_their_first_frame(m):
    """Guide Section 3.5, fast-fail exit and ABSENT at the receiver: a decision for a frame before s_ff and s_from
    ends neither, and one at or after them ends both, and the frames after it wait again.

    The ABSENT names the next frame to resolve, which is then the first frame resolved in fast-fail, so
    s_ff = s_from. At M = 2 a batch that starts before that frame and ends at it ends both.
    """
    params = msg.Params() if m == 1 else msg.Params(m=2, d=9, c=12, a=7)
    bench, rx = lone_receiver(params=params)
    pub = bench.nodes[PILOT[29]]
    rx.tick(bench.s(1))
    rx.datagram_received(absent(29, 1), None)
    assert rx.fastfail[29] == rx.absent[29] == bench.s(1) and rx.resolved[(29, bench.s(1))] == PA
    if m == 1:
        rx.datagram_received(decision(pub, 29, 0, counter=2), None)  # inside the store horizon
        assert rx.fastfail[29] == rx.absent[29] == bench.s(1)
        rx.datagram_received(decision(pub, 29, 1, counter=3), None)
    else:
        pairs = tuple(tuple(detector(29)(START + j)) for j in (0, 1))
        rx.datagram_received(msg.encode(msg.Decision(msg.PATHFINDER, EPOCH, bench.s(0), N_F, 29, 2, HASH, rx.relayed,
                                                     pub.node, pub.session, 2, pairs)), None)
    assert rx.fastfail[29] is None and 29 not in rx.absent
    assert events(rx, "frame") == []  # every message passed check 6
    rx.tick(bench.s(2))
    assert (29, bench.s(2)) not in rx.resolved


def batch(pub, c, i, m, counter):
    """pub's DECISION for channel c with the M = m pairs of bench frames i to i + m - 1."""
    pairs = tuple(tuple(detector(c)(START + i + j)) for j in range(m))
    return msg.encode(msg.Decision(msg.PATHFINDER, pub.epoch, (START + i) * N_F, N_F, c, m, pub.bundle_hash,
                                   pub.relayed, pub.node, pub.session, counter, pairs))


@pytest.mark.parametrize("m", [2, 3])
def test_check_6_takes_each_frame_of_a_batch(m):
    """Guide Section 3.4, check 6, at M > 1: a batch whose first frame is past D is accepted when a later frame is
    inside the store horizon. That frame is stored and resolves from it, and the first is dropped as late. A batch
    with no frame inside the horizon is refused whole."""
    params = msg.Params(m=m, d=3 * m + 3, c=3 * m + 6, a=3 * m + 1)
    bench, rx = lone_receiver(params=params)
    pub = bench.nodes[PILOT[29]]
    for j in range(1, params.d + 2):
        rx.tick(bench.s(j))
    assert rx.resolved[(29, bench.s(1))] == RM  # frame 1 is at its deadline, frame 2 not yet
    rx.datagram_received(batch(pub, 29, 2 - m, m, counter=2), None)  # frames 2 - m to 1, all past D
    assert [e[:3] for e in events(rx, "frame", "late")] == [("frame", 29, bench.s(2 - m))]
    rx.datagram_received(batch(pub, 29, 1, m, counter=3), None)  # frames 1 to m
    assert [e[:3] for e in events(rx, "frame", "late")][1:] == [("late", 29, bench.s(1))]
    for j in range(2, m + 1):
        assert rx.resolved[(29, bench.s(j))] == expected(29, bench.s(j))


def test_fast_fail_and_absent_end_at_a_frame_of_the_batch_inside_the_horizon():
    """Guide Section 3.5, fast-fail exit and ABSENT at the receiver, at M = 2: a batch ends both when one of its
    frames at or after s_ff is inside the store horizon, whether its first frame is past D or its last frame is
    ahead of the horizon. A batch whose only such frame is ahead of the horizon ends neither."""
    params = msg.Params(m=2, d=9, c=12, a=7)
    bench, rx = lone_receiver(params=params)
    pub = bench.nodes[PILOT[29]]
    for j in range(1, params.d + 1):
        rx.tick(bench.s(j))
    rx.datagram_received(absent(29, 1), None)  # frame 0 is past D, frame 1 is not
    assert rx.fastfail[29] == rx.absent[29] == bench.s(1)
    rx.datagram_received(batch(pub, 29, 0, 2, counter=2), None)
    assert rx.fastfail[29] is None and 29 not in rx.absent
    rx.tick(bench.s(params.d + 1))
    assert (29, bench.s(params.d + 1)) not in rx.resolved  # holding again

    bench, rx = lone_receiver(params=msg.Params(m=2, d=9, c=12, a=7, future=1))
    pub = bench.nodes[PILOT[29]]
    rx.datagram_received(absent(29, 2), None)  # ahead of the capture clock, at frame 0
    rx.datagram_received(batch(pub, 29, 1, 2, counter=2), None)  # frame 2 is ahead of the horizon
    assert rx.fastfail[29] == rx.absent[29] == bench.s(2)
    assert [e[:3] for e in events(rx, "frame", "late")] == [("frame", 29, bench.s(2))]
    rx.tick(bench.s(1))
    rx.datagram_received(batch(pub, 29, 2, 2, counter=3), None)  # frame 2 is inside it now
    assert rx.fastfail[29] is None and 29 not in rx.absent


@pytest.mark.parametrize("m", [1, 2])
def test_one_lost_message_is_recovered_by_the_repeat(m):
    """Guide Sections 3.2 and 3.8; Section 7 case 1: the output equals the clean pass and the counter shows the gap.

    At M = 2 the constraints of Section 3.10 need A >= 7 and D >= 9, and C >= D + 3.
    """
    params = msg.Params() if m == 1 else msg.Params(m=2, d=9, c=12, a=7)
    clean = Bench(params=params).run(40)
    for node in clean.nodes:
        assert not wrong(node) and node.events == []
    sent = clean.net.sent(msg.Decision, src="gpu1")
    assert all(d.m == m and len(d.prev_pairs) == (0 if i == 0 else m) for i, (_, d) in enumerate(sent))
    assert {len(msg.encode(d)) for _, d in sent[1:]} == {56 + 32 * m}
    bench = Bench(params=params)
    bench.net.rule = lambda src, dst, d: None if src == "gpu1" and isinstance(d, msg.Decision) and d.s == bench.s(10) else 0
    bench.run(40)
    for node, ref in zip(bench.nodes, clean.nodes):
        assert node.frames_out == ref.frames_out
        if node.name != "gpu1":
            assert events(node) == [("gap", 29, bench.s(10 + m), 1)]


@pytest.mark.parametrize("m", [1, 2])
def test_two_lost_messages_leave_one_batch_relay_missing(m):
    """Guide Section 3.8; Section 7 case 2: at M = 1 exactly one frame is RELAY_MISSING, at M = 2 one batch."""
    params = msg.Params() if m == 1 else msg.Params(m=2, d=9, c=12, a=7)
    bench = Bench(params=params)
    lost = {bench.s(10), bench.s(10 + m)}
    bench.net.rule = lambda src, dst, d: None if src == "gpu1" and isinstance(d, msg.Decision) and d.s in lost else 0
    bench.run(40)
    for node in bench.nodes:
        assert wrong(node) == ({} if node.name == "gpu1" else {(29, j): RM for j in range(10, 10 + m)})
        if node.name != "gpu1":
            assert events(node, "invalid") == [("invalid", 29, bench.s(j), (params.d, msg.RELAY_MISSING))
                                               for j in range(10, 10 + m)]
    assert bench.brokers[0].stats["absent"] == 0


def test_two_lost_messages_and_the_silence_threshold():
    """Guide Sections 3.5 and 3.10 against Section 7 case 2.

    At M = 1 two lost messages are three frames of S without the pilot when another publisher's next
    message reaches the broker first. 3M < A keeps the case to one RELAY_MISSING frame. A = 3, which would
    read it as silence and resolve three frames PILOT_ABSENT, is refused.
    """
    bench = Bench()
    bench.order = bench.nodes[::-1]  # gpu3 publishes before gpu1, the pilot of 29
    lost = {bench.s(10), bench.s(11)}
    bench.net.rule = lambda src, dst, m: None if src == "gpu1" and isinstance(m, msg.Decision) and m.s in lost else 0
    bench.run(40)
    assert bench.brokers[0].stats["absent"] == 0 and wrong(bench.nodes[0]) == {(29, 10): RM}
    with pytest.raises(ValueError, match=re.escape("3M < A <= D - 2")):
        msg.check_params(msg.Params(a=3))


def test_both_carriers_of_a_frame_past_the_deadline():
    """Guide Section 3.6; Section 7 case 3: frame s is RELAY_MISSING with one event, and the late messages are
    logged and discarded. Both carriers delayed D frames, or one delayed and the other dropped."""
    d = msg.Params().d
    for second in (d, None):
        bench = Bench()
        carriers = {bench.s(10): d, bench.s(11): second}
        bench.net.rule = lambda src, dst, m: (carriers.get(m.s, 0) if src == "broker1" and isinstance(m, msg.Decision)
                                              and m.channel == 29 else 0)
        bench.run(30)
        for node in bench.nodes:
            if node.name == "gpu1":
                assert not wrong(node)
                continue
            assert wrong(node) == {(29, 10): RM}
            assert events(node, "invalid") == [("invalid", 29, bench.s(10), (d, msg.RELAY_MISSING))]
            late = [e[2] for e in events(node, "frame")]  # outside the store horizon when they arrive
            assert late == [bench.s(10), bench.s(11)][:2 if second else 1]


def test_messages_delayed_d_minus_1_are_all_valid():
    """Guide Sections 3.3 and 3.6; Section 7 case 16: every message to a sibling delayed D - 1 frames.

    Every frame is VALID, the hold is D - 1 frames on the capture clock and never more.
    """
    d = msg.Params().d
    bench = Bench()
    bench.net.rule = lambda src, dst, m: d - 1 if dst == "gpu0" else 0
    rx = bench.nodes[0]
    depth = []
    for _ in range(40):
        bench.run(1)
        depth.append(bench.i - len(rx.frames_out))
    assert not wrong(rx) and len(rx.frames_out) == 40 - (d - 1)
    assert max(depth) == d - 1 and rx.lag and set(rx.lag) == {d - 1}
    assert events(rx) == []


@pytest.mark.parametrize("params, absent_frames, last", [
    (msg.Params(), range(13, 20), 20),
    (msg.Params(m=2, d=9, c=12, a=7), range(17, 20, 2), 21),
])
def test_silent_pilot_is_reported_absent_while_another_publisher_is_live(params, absent_frames, last):
    """Guide Sections 3.5 and 3.8; Section 7 case 5: ABSENT once S has advanced A frames past the pilot's last batch.

    It names the frame after that batch, arrives before that frame reaches D, and repeats every M frames of S
    while the silence lasts. The siblings fail fast, and the next message returns them to holding. The
    pilot's own bins are unaffected.
    """
    bench = Bench(params=params)
    bench.net.rule = lambda src, dst, m: None if src == "gpu1" and 10 <= bench.i < 20 else 0
    bench.run(40)
    absents = bench.net.sent(msg.Absent, dst="gpu0")
    assert [f for f, _ in absents] == list(absent_frames) and bench.brokers[0].stats["absent"] == len(absents)
    assert {(m.channel, m.s_from, m.node) for _, m in absents} == {(29, bench.s(10), bench.nodes[1].node)}
    assert absent_frames[0] < 10 + params.d
    for node in bench.nodes:
        assert wrong(node) == ({} if node.name == "gpu1" else {(29, j): PA for j in range(10, last + 1)})
        assert 29 not in node.absent and node.fastfail[29] is None


def test_absent_repeats_every_m_frames_of_s():
    """Guide Section 3.5: the repeat is counted in frames of S, so it stays every M frames when S moves one frame
    at a time, as it does with publishers on staggered batches."""
    params = msg.Params(m=2, d=9, c=12, a=7)
    bench = Bench(params=params).run(10)  # gpu1's last batch is frames 8 and 9
    broker, other = bench.brokers[0], bench.nodes[PILOT[18]]
    sent = []
    for i in range(10, 24):
        d = msg.Decision(msg.PATHFINDER, EPOCH, bench.s(i), N_F, 18, 2, HASH, other.relayed, other.node, other.session,
                         100 + i, ((1, 1), (1, 1)))
        before = broker.stats["absent"]
        broker.datagram_received(msg.encode(d), "gpu3")
        sent += [i] * (broker.stats["absent"] - before)
    assert sent == list(range(8 + params.a, 24, params.m))


def test_stopped_detector_keeps_s_from_across_a_refresh():
    """Guide Sections 3.4 and 3.5: a pilot whose detector stops while its process still refreshes its registration.

    The REGISTER is a message, so the silence count starts again after it, and the repeated ABSENT still
    names the frame after the last batch. The pilot node's own bins have no local feed and fail fast.
    """
    bench = Bench()
    pub = bench.nodes[PILOT[29]]
    bench.run(60, at={10: lambda b: setattr(pub, "publishing", False), 40: lambda b: setattr(pub, "publishing", True)})
    refresh = next(j for j in range(11, 40) if (START + j) % bench.params.r_ref == 0)
    a = bench.params.a
    absents = bench.net.sent(msg.Absent, dst="gpu0")
    assert [f for f, _ in absents] == list(range(10 + a - 1, refresh)) + list(range(refresh + a - 1, 40))
    assert {m.s_from for _, m in absents} == {bench.s(10)}
    for node in bench.nodes:
        assert wrong(node) == {(29, j): RM if node is pub else PA for j in range(10, 41)}


def test_no_absent_without_another_publisher():
    """Guide Sections 3.3 and 3.8; Section 7 case 5: with every publisher silent S stops, no ABSENT comes, and
    the receivers fail fast after K frames resolved at D."""
    bench = Bench()
    bench.net.rule = lambda src, dst, m: None if src in ("gpu1", "gpu3") and 10 <= bench.i < 20 else 0
    bench.run(40)
    # None during the silence. When gpu1 returns first, S moves 11 frames at once, and gpu3, silent until
    # its own message later in that frame, is reported for its channels. They are in fast-fail already.
    absents = [(f, m.channel, m.s_from) for f, m in bench.net.sent(msg.Absent, dst="gpu0")]
    assert absents == [(20, 18, bench.s(10)), (20, 24, bench.s(10))]
    for node in bench.nodes:
        others = [c for c in RELAYED if c not in node.bound]
        assert wrong(node) == {(c, j): RM for c in others for j in range(10, 21)}


def test_pilot_lagging_under_d_stays_valid_and_is_never_absent():
    """Guide Sections 3.5 and 3.8; Section 7 case 6: a pilot whose lag grows a frame at a time to D - 1."""
    d = msg.Params().d
    bench = Bench()
    bench.net.rule = lambda src, dst, m: min(bench.i // 4, d - 1) if src == "gpu1" else 0
    bench.run(60)
    assert bench.brokers[0].stats["absent"] == 0 and max(bench.nodes[0].lag) == d - 1
    for node in bench.nodes:
        assert not wrong(node) and all(f is None for f in node.fastfail.values())


def test_pilot_lagging_beyond_d_fails_fast_and_holds_again():
    """Guide Section 3.8; Section 7 case 6: a lag that grows to D + 1 and then drops to 0.

    The frames resolve RELAY_MISSING at D, then in fast-fail, with no ABSENT. The late decisions fall outside
    the store horizon and are events only, so the channel does not flap. Holding resumes on the first
    decision once the lag is under D.
    """
    d = msg.Params().d
    bench = Bench()
    bench.net.rule = lambda src, dst, m: (min(bench.i // 2, d + 1) if bench.i < 40 else 0) if src == "gpu1" else 0
    bench.run(60)
    assert bench.brokers[0].stats["absent"] == 0
    first = 2 * d  # the first frame whose decision arrives D frames late
    for node in bench.nodes:
        if node.name == "gpu1":
            assert not wrong(node)
            continue
        assert wrong(node) == {(29, j): RM for j in range(first, 41)}
        assert events(node, "frame") and all(e[1] == 29 for e in events(node, "frame"))
        assert node.fastfail[29] is None


def test_restarted_pilot_retires_its_old_session():
    """Guide Sections 3.4 and 3.8; Section 7 case 7.

    A new session and registration, with no loss or replay reported. Old-session messages after the new
    REGISTER are rejected, by the broker and by every receiver, and no pair crosses the restart.
    """
    bench = Bench()
    pub = bench.nodes[PILOT[29]]
    old = {}

    def restart(b):
        old["session"], old["register"] = pub.session, registration(pub)
        pub.restart()

    def stale(b):
        stale_decision = decision(pub, 29, b.i, session=old["session"], counter=b.i + 1)
        for node in b.nodes:
            if node is not pub:
                node.datagram_received(stale_decision, "late")
                node.datagram_received(old["register"], "late")
        b.brokers[0].datagram_received(old["register"], "gpu1")
        b.brokers[0].datagram_received(stale_decision, "gpu1")

    bench.run(40, at={20: restart, 22: stale})
    for node in bench.nodes:
        assert not wrong(node)
        if node is not pub:
            assert [e[0] for e in events(node)] == ["retired", "retired"]
            assert node.rejected == set()  # a retired session's DECISION is an event only (guide Section 3.4)
    first = [m for f, m in bench.net.sent(msg.Decision, src="gpu1") if m.session == pub.session][0]
    assert first.s == bench.s(20) and first.counter == 1 and first.prev_pairs == ()
    broker = bench.brokers[0]
    assert (pub.node, old["session"]) in broker.retired
    assert any("retired session" in a for a in broker.alarms)


@pytest.mark.parametrize("bundle_hash", [HASH, HASH ^ 1], ids=["same-inputs", "other-hash"])
def test_a_retired_session_s_decision_is_an_event_only(bundle_hash):
    """Guide Section 3.4, sessions: a DECISION from a retired session is never recorded against its frames, also
    when it fails check 3 too. The frame it names resolves RELAY_MISSING, not ID_MISMATCH."""
    bench, rx = lone_receiver()
    pub = bench.nodes[PILOT[29]]
    old = pub.session
    pub.restart()
    rx.datagram_received(registration(pub), None)
    rx.datagram_received(decision(pub, 29, 1, session=old, bundle_hash=bundle_hash), None)
    for j in range(1, rx.params.d + 2):
        rx.tick(bench.s(j))
    assert events(rx, "retired") == [("retired", 29, bench.s(1), pub.node)]
    assert rx.rejected == set() and rx.resolved[(29, bench.s(1))] == RM


@pytest.mark.parametrize("event", ["pause", "restart"])
def test_a_pause_or_a_restart_inside_a_batch_lends_no_pair(event):
    """Guide Sections 3.2 and 3.4; Section 7 case 7: at M = 2 the pilot of 29 pauses for one frame, or restarts,
    with one frame of a batch filled.

    Every pair sent is the detector's pair of its own frame, and no batch crosses the restart. The siblings
    resolve the frames of the unsent batch RELAY_MISSING.
    """
    params = msg.Params(m=2, d=9, c=12, a=7)
    bench = Bench(params=params)
    pub = bench.nodes[PILOT[29]]
    if event == "pause":
        at = {11: lambda b: setattr(pub, "publishing", False), 12: lambda b: setattr(pub, "publishing", True)}
    else:
        at = {11: lambda b: pub.restart()}
    bench.run(30, at=at)
    sent = [m for _, m in bench.net.sent(msg.Decision, src="gpu1")]
    for d in sent:
        for i, pair in enumerate(d.prev_pairs + d.pairs):
            assert pair == tuple(detector(29)(d.s // N_F - len(d.prev_pairs) + i)), (frame_of(d.s), i)
    after = next(d for d in sent if d.s > bench.s(9))
    assert after.prev_pairs == ()
    if event == "pause":
        unsent, own = [10, 11], [11]  # frame 11 reached no local feed either
        assert after.s == bench.s(12)
    else:
        unsent, own = [10], []
        assert after.s == bench.s(11) and after.session == pub.session and after.counter == 1
    for node in bench.nodes:
        assert wrong(node) == {(29, j): RM for j in (own if node is pub else unsent)}, node.name


@pytest.mark.parametrize("first_register_lost", [False, True])
def test_restarted_sibling_waits_at_most_r_ref(first_register_lost):
    """Guide Section 3.4, receiver start; Section 7 case 8.

    A sibling restarts with an empty store. The broker sends it every publisher's registration when it
    registers, so it decides at once. If that REGISTER is lost, its frames resolve ID_MISMATCH, with an
    alarm, until the publishers' next refresh, at most R_ref frames.
    """
    bench = Bench()
    bench.net.rule = lambda src, dst, m: (None if first_register_lost and src == "gpu0" and bench.i == 10
                                          and isinstance(m, msg.Register) else 0)
    bench.run(10)
    old = bench.nodes[0]
    new = bench.replace("gpu0")
    bench.run(50)
    assert new.session != old.session and new.frames_out[0][0] == bench.s(10)
    if not first_register_lost:
        assert not wrong(new) and new.alarms == []
        return
    refresh = next(j for j in range(11, 50) if (START + j) % bench.params.r_ref == 0)
    assert wrong(new) == {(c, j): IM for c in RELAYED for j in range(10, refresh + 1)}
    assert refresh + 1 - 10 <= bench.params.r_ref
    assert ("no publisher", 29) in new.alarms and ("no publisher", 29) not in new.raised


def test_duplicate_publisher_is_refused_until_one_registration_expires():
    """Guide Sections 3.4 and 3.8; Section 7 case 9.

    A fifth pipeline with gpu1's frequencies binds the pilot of 29 too, and stops ten frames later. Every
    receiver, the pilot node included, and the broker refuse both. The frames are ID_MISMATCH with an
    alarm, no ABSENT is sent, and the conflict clears when the second registration expires.
    """
    bench = Bench()
    twin = []

    def join(b):
        twin.append(b.pipeline(PILOT[29], name="gpu4", seed=5))
        b.nodes.append(twin[0])

    def leave(b):
        b.nodes.remove(twin[0])
        b.net.endpoints.pop("gpu4")

    bench.run(100, at={10: join, 20: leave})
    broker, r_exp = bench.brokers[0], bench.params.r_exp
    # the receivers date the second registration at frame 10 and expire it R_exp frames later
    end = 10 + r_exp + 1
    for node in bench.nodes:
        assert wrong(node) == {(29, j): IM for j in range(10, end + 1)}, node.name
        assert ("duplicate publisher", 29) in node.alarms and ("duplicate publisher", 29) not in node.raised
    assert any(re.match(r"channel 29 is published by nodes", a) for a in broker.alarms)
    assert broker.conflicts == {} and broker.stats["absent"] == 0
    assert broker.stats["refused"] >= 2 * 10  # both claimants' decisions while both ran


def test_a_conflict_on_every_published_channel_clears_at_the_broker():
    """Guide Sections 3.3, 3.4 and 3.8; Section 7 case 9: twins of gpu1 and gpu3 publish every relayed channel for
    ten frames.

    The conflicting decisions still move S, so the twins' registrations expire at the broker and the conflict
    clears there too. A pilot silenced later is reported absent.
    """
    bench = Bench()
    twins = []

    def join(b):
        for p in (PILOT[29], PILOT[18]):
            twins.append(b.pipeline(p, name=f"gpu{4 + len(twins)}", seed=7 + p))
            b.nodes.append(twins[-1])

    def leave(b):
        for twin in twins:
            b.nodes.remove(twin)
            b.net.endpoints.pop(twin.name)

    def silence(b):
        b.net.rule = lambda src, dst, m: None if src == "gpu1" else 0

    bench.run(170, at={10: join, 20: leave, 150: silence})
    broker = bench.brokers[0]
    assert broker.conflicts == {} and sorted(broker.regs) == sorted(n.node for n in bench.nodes)
    assert broker.s == bench.s(169) and broker.stats["absent"] > 0
    end = 10 + bench.params.r_exp + 1
    for node in bench.nodes:
        want = {(c, j): IM for c in RELAYED for j in range(10, end + 1)}
        if node.name != "gpu1":
            want.update({(29, j): PA for j in range(150, 170)})
        assert wrong(node) == want, node.name


def test_registration_expires_r_exp_frames_after_its_last_refresh():
    """Guide Section 3.4: a receiver drops a registration R_exp frames of its capture clock after the last refresh.

    At the broker the registration expires on S, and the broker alarms on a relayed channel with no publisher.
    """
    bench, rx = lone_receiver()
    pub = bench.nodes[PILOT[29]]
    r_exp = rx.params.r_exp
    for j in range(1, r_exp + 3):
        rx.tick(bench.s(j))
        rx.datagram_received(decision(pub, 29, j), None)
    assert rx.resolved[(29, bench.s(r_exp))] & 0x0F == msg.VALID
    assert (29, bench.s(r_exp + 1)) in rx.rejected and ("no publisher", 29) in rx.alarms

    bench = Bench()
    bench.net.rule = lambda src, dst, m: None if src == "gpu1" and isinstance(m, msg.Register) and bench.i > 8 else 0
    bench.run(100)
    broker = bench.brokers[0]
    assert bench.nodes[1].node not in broker.regs
    assert any("relayed channels [29] have no publisher" in a for a in broker.alarms)
    gone = 8 + r_exp  # the broker dates the refresh of frame 8 at S = frame 7
    for node in bench.nodes:
        if node.name != "gpu1":
            assert {j for c, j in wrong(node)} == set(range(gone + 1, 100)) and set(wrong(node).values()) == {RM}


@pytest.mark.parametrize("changed", [0, PILOT[29]], ids=["sibling", "pilot"])
def test_rolling_change_of_the_bundle_hash(changed):
    """Guide Sections 3.1 and 3.4; Section 7 case 10: one node restarts with another bundle hash.

    Frames between it and the others are ID_MISMATCH, never VALID. The node refuses every other publisher's
    REGISTER with an alarm, and the broker alarms on the differing hash.
    """
    bench = Bench()
    bench.run(10)
    name = f"gpu{changed}"
    node = bench.replace(name, bundle_hash=HASH ^ 1)
    bench.run(30)
    if changed == 0:
        assert wrong(node) == {(c, j): IM for c in RELAYED for j in range(10, 40)}
        for other in bench.nodes[1:]:
            assert not wrong(other)
    else:
        # its own channel is decided through the local feed
        assert wrong(node) == {(c, j): IM for c in (18, 24) for j in range(10, 40)}
        for other in bench.nodes:
            if other is not node:
                assert wrong(other) == {(29, j): IM for j in range(10, 40)}
                assert ("REGISTER refused", node.node) in other.alarms
    assert ("REGISTER refused", bench.nodes[PILOT[18]].node) in node.alarms
    # the broker logs the alarm at each refresh of the node and keeps it once
    assert sum(f"bundle hash {HASH ^ 1:016x}" in a for a in bench.brokers[0].alarms) == 1


def test_rolling_change_of_the_relayed_set():
    """Guide Sections 3.1 and 3.4; Section 7 case 10: gpu0 restarts on a bundle without channel 29.

    Its relayed set differs, so it refuses every publisher's REGISTER with an alarm, and its frames of 18 and
    24 are ID_MISMATCH, never VALID. The broker alarms on the differing relayed set. Its bins of 29 are
    NOT_RELAYED, not ID_MISMATCH, since 29 is outside its relayed set. The other pipelines are unaffected.
    """
    bench = Bench().run(10)
    bundle = dict(profiles=[p for p in BUNDLE["profiles"] if p["physical_channel"] != 29])
    node = bench.replace("gpu0", roles=msg.bundle_roles(bundle))
    bench.run(30)
    assert node.local == [18, 24]
    assert {(c, frame_of(s)): code for s, row in node.frames_out for c, code in row.items()} == {
        (c, j): IM for c in (18, 24) for j in range(10, 40)}
    bins = [f for f, k in enumerate(node.coarse_freq) if msg.bin_channels(msg.PATHFINDER, k) == (29,)]
    assert bins and all({node.decision_frame(row)[f] for f in bins} == {msg.NOT_RELAYED} for _, row in node.frames_out)
    assert all(("REGISTER refused", bench.nodes[p].node) in node.alarms for p in (PILOT[29], PILOT[18]))
    assert any(f"relayed set {node.relayed:08x}" in a for a in bench.brokers[0].alarms)
    for other in bench.nodes[1:]:
        assert not wrong(other)


@pytest.mark.parametrize("lag", [0, 2])
def test_persistent_mismatch_at_m_above_k_stays_id_mismatch(lag):
    """Guide Sections 3.5 and 3.8; Section 7 case 10: at M = 4 and K = 3 a sibling restarted with another bundle
    hash resolves every frame ID_MISMATCH, in fast-fail too, with messages to it on time or K - 1 frames late.

    In fast-fail a frame resolves before its own batch arrives, and the last batch received can end M frames
    before it, so a rejected message of the last K + M - 1 frames counts.
    """
    bench = Bench(params=msg.Params(m=4, d=15, c=18, a=13, k=3))
    bench.run(12)
    node = bench.replace("gpu0", bundle_hash=HASH ^ 1)
    bench.net.rule = lambda src, dst, m: lag if dst == "gpu0" else 0
    bench.run(40)
    assert len(node.frames_out) == 40
    assert wrong(node) == {(c, j): IM for c in RELAYED for j in range(12, 52)}


def test_a_claimant_on_other_inputs_is_no_conflict_at_the_broker():
    """Guide Sections 3.4 and 3.8; Section 7 cases 5 and 10: gpu0 restarts on a bundle with another hash that binds
    29 at one of gpu0's own bins.

    Every receiver on the deployed bundle refuses gpu0's REGISTER at check 3, so 29 keeps one current
    publisher. The broker counts no conflict either, and when gpu1 falls silent it sends ABSENT, so the
    siblings resolve PILOT_ABSENT.
    """
    bench = Bench().run(10)
    other = dict(profiles=[p if p["physical_channel"] != 29 else profile(29, 2868, power_limit_multiplier_q16=WORDS[29])
                           for p in BUNDLE["profiles"]])
    node = bench.replace("gpu0", roles=msg.bundle_roles(other), bundle_hash=HASH ^ 1)
    assert msg.channels_of(node.published) == [29]
    bench.net.rule = lambda src, dst, m: None if src == "gpu1" and 20 <= bench.i < 30 else 0
    bench.run(30)
    broker = bench.brokers[0]
    assert broker.conflicts == {} and broker.stats["absent"] > 0
    assert any(f"bundle hash {HASH ^ 1:016x}" in a for a in broker.alarms)
    for rx in bench.nodes[2:]:
        assert wrong(rx) == {(29, j): PA for j in range(20, 31)}, rx.name


def test_broker_alarms_on_a_shared_node_id():
    """Guide Sections 3.1 and 3.4: a node ID unique per pipeline. Two pipelines with one ID retire each other's
    session, and the broker alarms on the retired one."""
    bench = Bench()
    bench.run(10)
    bench.nodes.append(bench.pipeline(2, name="gpu0", addr="gpu0-twin", seed=50))
    bench.run(30)
    assert any(re.match(r"node ID [0-9a-f]{8} registers retired session", a) for a in bench.brokers[0].alarms)


def test_epoch_change():
    """Guide Section 3.8, F-engine resync; Section 7 case 17.

    The broker keeps the epoch it started in, so one node restarted early in a later epoch changes nothing for
    the others. Then every node and the broker restart in the later epoch, with frames from a low s again.
    Decisions of the old epoch that arrive after the restart are events and never mark a frame, though their s
    lies inside the new store horizon.
    """
    bench = Bench()
    bench.net.rule = lambda src, dst, m: 3 if src == "broker1" and isinstance(m, msg.Decision) and bench.i >= 18 else 0
    bench.run(20)
    resync = EPOCH + 10**9
    early = bench.replace("gpu0", epoch=resync)  # holds no pilot
    bench.run(10)
    broker = bench.brokers[0]
    assert broker.epoch == EPOCH and broker.stats["epoch"] >= 1 and broker.regs[early.node].reg.session != early.session
    assert all(not wrong(node) and len(node.frames_out) == 27 for node in bench.nodes[1:])  # 3 frames of delay
    bench.net.rule = lambda src, dst, m: 0
    bench.first = START - bench.i
    broker = bench.broker()
    for name in [n.name for n in bench.nodes]:
        bench.replace(name, epoch=resync)
    bench.run(30)
    assert broker.epoch == resync and broker.s == bench.s(bench.i - 1)
    for node in bench.nodes:
        assert node.epoch == resync and not wrong(node) and len(node.frames_out) == 30
        stale = events(node, "epoch")
        assert stale and all(e[3] == EPOCH and e[2] > node.frames_out[0][0] for e in stale)
        assert node.rejected == set()
        assert all(e[0] == "epoch" for e in events(node))


def test_broker_restarted_before_the_old_nodes_stop_keeps_the_old_epoch():
    """Guide Section 3.8: the limit of the resync order. A broker restarted without --epoch while an old node still
    sends keeps the old epoch, so it refuses the whole new cluster until it restarts again, and every frame fails
    safe."""
    bench = Bench().run(20)
    broker = bench.broker()
    bench.run(1)  # the old nodes have not stopped
    bench.first = START - bench.i
    for name in [n.name for n in bench.nodes]:
        bench.replace(name, epoch=EPOCH + 10**9)
    epoch_refusals = broker.stats["epoch"]
    bench.run(30)
    assert broker.epoch == EPOCH and broker.stats["epoch"] > epoch_refusals and broker.stats["forwarded"] == 0
    for node in bench.nodes:
        assert len(node.frames_out) == 30 and set(wrong(node).values()) == {RM}


def test_broker_given_the_epoch_serves_the_new_cluster_while_old_nodes_send(monkeypatch):
    """Guide Sections 3.8 and 4.1: a broker restarted with --epoch before the old nodes stop refuses them and
    serves the new cluster at once, so the relay instances need not wait for the old nodes to stop."""
    resync = EPOCH + 10**9
    bench = Bench().run(20)
    broker = bench.broker(epoch=resync)
    bench.run(1)  # the old nodes have not stopped
    assert broker.n_f is None and broker.stats["epoch"] > 0 and broker.stats["forwarded"] == 0
    bench.first = START - bench.i
    for name in [n.name for n in bench.nodes]:
        bench.replace(name, epoch=resync)
    bench.run(30)
    assert broker.epoch == resync and broker.n_f == N_F and broker.s == bench.s(bench.i - 1)
    for node in bench.nodes:
        assert not wrong(node) and len(node.frames_out) == 30
    served = []

    async def serve(*args):
        served.append(args)

    monkeypatch.setattr(relay_broker, "serve", serve)
    monkeypatch.setattr(sys, "argv", ["broker.py", "--host", "127.0.0.1", "--relay-id", "1", f"--epoch={resync}"])
    relay_broker.main()
    assert served[0][-1] == resync


@pytest.mark.parametrize("params", [msg.Params(), msg.Params(future=2)])
def test_far_future_s_is_refused_and_s_keeps_running(params):
    """Guide Section 3.3: a DECISION more than F + D frames beyond the broker's capture clock is refused, counted
    and not forwarded, so S, ABSENT and registration expiry keep running. Otherwise one far-future s from a live
    publisher stops them until the broker restarts."""
    bench = Bench(params=params)
    bench.net.rule = lambda src, dst, m: None if src == "gpu1" and bench.i >= 30 else 0
    bench.run(20)
    broker, pub = bench.brokers[0], bench.nodes[PILOT[29]]
    forwarded = broker.stats["forwarded"]
    broker.datagram_received(decision(pub, 29, 10**6), "gpu1")
    assert broker.stats["ahead"] == 1 and broker.stats["forwarded"] == forwarded and broker.s == bench.s(19)
    bench.run(30)
    assert broker.s == bench.s(bench.i - 1) and broker.stats["ahead"] == 1
    assert bench.net.sent(msg.Absent, dst="gpu0")[0][0] == 30 + bench.params.a - 1


@pytest.mark.parametrize("params", [msg.Params(), msg.Params(future=2)])
def test_publishers_resuming_after_s_stalls_are_accepted(params):
    """Guide Section 3.3: the capture clock runs while S stalls, so publishers that resume after a silence of
    more than F + D frames are accepted, where a bound of F + D frames past S would refuse them for good. It
    counts fast, so a VM clock that runs slow locks no publisher out either."""
    bench = Bench(params=params)
    bench.net.rule = lambda src, dst, m: (None if dst == "broker1" and isinstance(m, msg.Decision) and 10 <= bench.i < 40
                                          else 0)
    bench.run(60)
    broker = bench.brokers[0]
    assert broker.stats["ahead"] == 0 and broker.s == bench.s(59)
    for node in bench.nodes:
        assert set(wrong(node)) == {(c, j) for c in RELAYED if c not in node.bound for j in range(10, 41)}
    late = 59 + 10**4
    broker.clock = lambda: (59 + 0.995 * 10**4) * msg.FRAME_SECONDS  # 0.5% slow over the stall
    broker.datagram_received(decision(bench.nodes[PILOT[29]], 29, late), "gpu1")
    assert broker.stats["ahead"] == 0 and broker.s == bench.s(late)


def test_late_leader_of_s_locks_no_publisher_out():
    """Guide Section 3.3; Section 7 case 16: S runs D - 1 frames behind capture while the publisher that leads it
    reaches the broker that late, so an on-time publisher's s lies D - 1 frames past S. At F = 2, gpu1 is silent
    for frames 10 to 19 while gpu3's decisions reach the broker D - 1 frames late, and then resumes on time. No
    decision is refused as ahead, and channel 29 loses only the silence."""
    params = msg.Params(future=2)
    bench = Bench(params=params)
    bench.net.rule = lambda src, dst, m: (None if src == "gpu1" and 10 <= bench.i < 20
                                          else params.d - 1 if src == "gpu3" and dst == "broker1"
                                          and isinstance(m, msg.Decision) else 0)
    bench.run(60)
    assert bench.brokers[0].stats["ahead"] == 0
    for node in bench.nodes:
        assert {key for key in wrong(node) if key[0] == 29} == (
            set() if node.name == "gpu1" else {(29, j) for j in range(10, 21)})


@pytest.mark.parametrize("keep_missing", [False, True])
def test_untested_pair_is_decided_by_k_pi(keep_missing):
    """Guide Sections 3.5 and 3.7; Section 7 case 11: the untested pair is UNTESTED, rejected at k_Pi = 0 and
    kept at k_Pi = 1, and never VALID, so never counted as DTV."""
    bench = Bench(keep_missing=keep_missing).run(40)
    for node in bench.nodes:
        assert not wrong(node, keep_missing)
        untested = [(s, row) for s, row in node.frames_out if detector(24)(s // N_F) == msg.UNTESTED_PAIR]
        assert untested
        for s, row in untested:
            want = msg.UNTESTED | (0 if keep_missing else REJECT)
            bins = [code for k, code in zip(node.coarse_freq, node.decision_frame(row))
                    if msg.bin_channels(msg.PATHFINDER, k) == (24,)]
            assert row[24] == want and set(bins) == {want}


@pytest.mark.parametrize("keep_missing", [False, True])
def test_d_rho_0_is_no_decision_and_always_rejected(keep_missing):
    """Guide Sections 3.5, 3.7 and 3.9; Section 7 case 11: a pair with d_rho = 0 has no decision. It is coded
    NO_DECISION, a value of the 4-bit code field, with the reject bit at either k_Pi, on every bin of the channel.
    It is never VALID, so never counted as DTV."""
    codes = [msg.NOT_RELAYED, msg.VALID, msg.UNTESTED, msg.PILOT_ABSENT, msg.ID_MISMATCH, msg.RELAY_MISSING,
             msg.MASKED, msg.NO_DECISION]
    assert codes == list(range(1, 9)) and msg.NO_DECISION | REJECT == 0x88
    bench = Bench(keep_missing=keep_missing).run(40)
    for node in bench.nodes:
        assert not wrong(node, keep_missing)
        zero = [row for s, row in node.frames_out if detector(18)(s // N_F)[1] == 0]
        assert zero
        for row in zero:
            bins = [code for k, code in zip(node.coarse_freq, node.decision_frame(row))
                    if msg.bin_channels(msg.PATHFINDER, k) == (18,)]
            assert row[18] == msg.NO_DECISION | REJECT and set(bins) == {row[18]}


def test_not_relayed_bins_are_unchanged():
    """Guide Sections 3.1 and 3.9; Section 7 case 12: a bin in no relayed channel is NOT_RELAYED in every frame,
    under faults as in a clean run. The control channel 37 is bound and never relayed."""
    bench = Bench()
    bench.net.rule = lambda src, dst, m: None if (src == "gpu1" or dst == "gpu2") and 10 <= bench.i < 20 else 0
    bench.run(40)
    relayed = set(RELAYED)
    for node in bench.nodes:
        outside = [f for f, k in enumerate(node.coarse_freq) if not relayed & set(msg.bin_channels(msg.PATHFINDER, k))]
        assert any(37 in msg.bin_channels(msg.PATHFINDER, node.coarse_freq[f]) for f in outside)
        for s, row in node.frames_out:
            frame = node.decision_frame(row)
            assert {frame[f] for f in outside} == {msg.NOT_RELAYED}


def test_standby_broker_carries_every_decision():
    """Guide Sections 3.8 and 4.1; Section 7 case 13: dual publish, and the primary stops.

    The receivers deduplicate by (c, s), and the standby, which sends no ABSENT, carries every decision.
    """
    bench = Bench(brokers=2)
    bench.run(40, at={20: lambda b: b.net.endpoints.pop("broker1")})
    for node in bench.nodes:
        assert not wrong(node) and len(node.frames_out) == 40
        assert {e[0] for e in events(node)} == {"duplicate"}
        assert all(e[2] < bench.s(20) for e in events(node))
    assert bench.brokers[1].stats["absent"] == 0 and bench.brokers[1].stats["forwarded"] > 0


@pytest.mark.parametrize("change, rule", [
    (dict(m=0), "M in 1 to 32"), (dict(m=33, d=102, c=105, a=100), "M in 1 to 32"), (dict(q=5), "q + 2M <= D"),
    (dict(c=8), "C >= D + 3"), (dict(a=3), "3M < A <= D - 2"), (dict(a=5), "3M < A <= D - 2"),
    (dict(k=1, alarm=1), "K >= 2"), (dict(alarm=2), "Q >= K"), (dict(future=0), "F >= 1"),
    (dict(r_exp=71), "R_exp >= 3 R_ref"),
])
def test_parameters_meet_section_3_10(change, rule, tmp_path):
    """Guide Section 3.10: one check, used by node and broker construction, the broker's options and preflight."""
    params = msg.Params(**change)
    with pytest.raises(ValueError, match=re.escape(rule)):
        msg.check_params(params)
    with pytest.raises(ValueError, match=re.escape(rule)):
        Node("gpu0", msg.PATHFINDER, EPOCH, N_F, (2531,), msg.bundle_roles(BUNDLE), HASH, [], params=params)
    with pytest.raises(ValueError, match=re.escape(rule)):
        Broker(1, True, params)
    (tmp_path / "b.json").write_text(json.dumps(BUNDLE))
    (tmp_path / "f.json").write_text(json.dumps([[2531, 2715, 2869]]))
    options = [f"--{k.replace('_', '-')}={v}" for k, v in change.items()]
    assert preflight.main([str(tmp_path / "b.json"), str(tmp_path / "f.json")]) == 0
    assert preflight.main([str(tmp_path / "b.json"), str(tmp_path / "f.json"), *options]) == 1
    broker = Path(__file__).with_name("broker.py")
    run = subprocess.run([sys.executable, str(broker), "--host", "127.0.0.1", "--relay-id", "1", *options],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 2 and rule in run.stderr


def test_preflight_checks_the_deployment(tmp_path, capsys):
    """Guide Sections 3.1 and 3.4: preflight names a pilot on no node or on two, a node ID that two pipelines
    share, a name given twice, a relay_bundle_hash that is not the installed bundle's, and a channel outside
    14 to 37."""
    bundle, weights = tmp_path / "pilot_profiles.json", tmp_path / "weights.bin"
    bundle.write_text(json.dumps(BUNDLE))
    weights.write_bytes(bytes(range(256)))
    lists = tmp_path / "f.json"

    def check(freqs, *options):
        lists.write_text(json.dumps(freqs))
        return preflight.main([str(bundle), str(lists), *options])

    pilots = [2531, 2715, 2869]
    assert check([pilots, [2048]]) == 0
    assert check([pilots[:2], [2048]]) == 1  # 29 on no node
    assert check([pilots, [2869]]) == 1  # 29 on two nodes
    assert check({"cxuejgtcuo/gpu0": pilots, "cxiiwucoup/gpu0": [2048]}) == 1  # one CRC-32
    assert check({"cx01/gpu0": pilots, "cx01/gpu1": [2048]}) == 0
    for text in ('{"cx01/gpu0": [2531, 2715, 2869], "cx01/gpu0": [2048]}',
                 '{"cx01/gpu0": [2048], "cx01/gpu0": [2531, 2715, 2869]}'):
        lists.write_text(text)  # a JSON object keeps only one of two equal names
        assert preflight.main([str(bundle), str(lists)]) == 1
        assert "is shared by cx01/gpu0, cx01/gpu0" in capsys.readouterr().out
    # guide Section 3.1: the first 8 bytes, big-endian, of SHA-256 over pilot_profiles.json then weights.bin
    installed = int.from_bytes(hashlib.sha256(bundle.read_bytes() + weights.read_bytes()).digest()[:8], "big")
    assert msg.bundle_hash(str(bundle), str(weights)) == installed
    assert check([pilots], "--bundle-hash", f"{installed:016x}") == 0
    assert check([pilots], "--bundle-hash", f"{installed ^ 1:016x}") == 1
    capsys.readouterr()
    channel_38 = profile(38, 2048, power_limit_multiplier_q16=1 << 16)  # refused for its channel alone
    bundle.write_text(json.dumps(dict(profiles=BUNDLE["profiles"] + [channel_38])))
    assert check([pilots]) == 2
    assert "outside 14 to 37" in capsys.readouterr().err


@pytest.mark.parametrize("profiles, reason", [
    (BUNDLE["profiles"] + [profile(29, 2870, power_limit_multiplier_q16=1 << 16)], "twice"),
    (BUNDLE["profiles"] + [profile(30, PILOT_BINS[29], power_limit_multiplier_q16=1 << 16)], "twice"),
    (BUNDLE["profiles"] + [profile(20, 2600, status="control")], "only 37"),
    (BUNDLE["profiles"][:3] + [profile(37, CONTROL_BIN)], "only 37"),
], ids=["physical-channel", "receiver-channel-id", "control-20", "calibrated-37"])
def test_bundle_is_refused_where_the_detector_refuses_it(profiles, reason, tmp_path, capsys):
    """Guide Section 3.1: the relay takes each channel's role from the detector's bundle, so it refuses a bundle the
    detector refuses (cudaPilotProxyDetector.cpp at kotekan#1924), and preflight exits 2."""
    with pytest.raises(ValueError, match=reason):
        msg.bundle_roles(dict(profiles=profiles))
    (tmp_path / "b.json").write_text(json.dumps(dict(profiles=profiles)))
    (tmp_path / "f.json").write_text(json.dumps([[2531, 2715, 2869]]))
    assert preflight.main([str(tmp_path / "b.json"), str(tmp_path / "f.json")]) == 2
    assert reason in capsys.readouterr().err
