"""Simulated GPU pipeline running the dtvRelay stage: publisher, receiver and frame-clocked writer.

The publisher sends the fine decision v3 pair [n_peak, d_rho] of each bound pilot from dtv_stat, and
the receiver decides each frame with the word of its channel (Appendix G, Equation rx-keep).
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from . import messages as msg

FRAME_SECONDS = msg.FRAME_SECONDS
Params = msg.Params  # guide Section 3.10, checked when a node is built
log = logging.getLogger("dtv-relay-node")


@dataclass
class Node:
    name: str
    instrument: int
    epoch: int
    n_f: int
    coarse_freq: tuple[int, ...]
    roles: msg.Roles  # from the bundle and P (messages.bundle_roles), the same on every node
    bundle_hash: int
    brokers: list
    stat: Callable[[int], Sequence[msg.Pair]] | None = None  # dtv_stat rows of a frame, in local order
    permanent: frozenset[int] = frozenset()  # P, cluster-wide coarse_freq IDs masked whatever the record
    keep_missing: bool = False  # k_Pi, the keep bit of a frame with no tested record
    detector_list: tuple[int, ...] | None = None  # the detector's permanent_mask_freq_ids, checked at start
    relay_id: int | None = None  # the relay instance allowed to send ABSENT (check 5); None accepts none
    params: Params = field(default_factory=Params)
    loss: float = 0.0
    seed: int = 0
    detector_seconds: float = 0.005
    clock: Callable[[], float] = time.monotonic  # stamps the lag statistic only; no code depends on it

    def __post_init__(self):
        msg.check_params(self.params)
        self.node = msg.node_id("sim", self.name)
        self.rng = random.Random(self.seed)
        if self.detector_list is not None:
            msg.check_detector_permanent(self.permanent, self.coarse_freq, self.detector_list)
        self.words = self.roles.words
        self.relayed = msg.channel_mask(self.words)
        self.bound = msg.bound_pilots(self.roles, self.coarse_freq)  # the detector's binding, by channel
        self.session = self.rng.randrange(1, 2**32)
        self.bins = [msg.bin_channels(self.instrument, k) for k in self.coarse_freq]
        self.local = sorted(c for c in set().union(*self.bins) if self.relayed >> (c - 14) & 1)
        self.published = msg.channel_mask(c for c in self.bound if c in self.local)
        self.s_cap = None
        self.completed_at: dict[int, float] = {}
        self.store: dict[tuple[int, int], msg.Pair] = {}
        self.rejected: set[tuple[int, int]] = set()
        self.last_rejected: dict[int, int] = {}
        self.absent: dict[int, int] = {}
        self.regs: dict[int, tuple[msg.Register, int]] = {}
        self.retired: set[tuple[int, int]] = set()
        self.fastfail: dict[int, int | None] = {c: None for c in self.local}
        self.missed: dict[int, int] = {c: 0 for c in self.local}
        self.resolved: dict[tuple[int, int], int] = {}
        self.lag: list[float] = []
        self.frames_out: list[tuple[int, dict[int, int]]] = []
        self.next_out = None
        self.counters: dict[int, int] = {}
        self.prev: dict[int, tuple[int, tuple[msg.Pair, ...]]] = {}  # (s, pairs) of the last batch published
        self.batch: dict[int, tuple[int, tuple[msg.Pair, ...]]] = {}  # (s, pairs) of the batch being filled
        self.sessions: dict[int, int] = {}  # session of the last accepted decision of each channel
        self.heard: dict[tuple[int, int, int], int] = {}  # last counter accepted per (node, session, c)
        self.nonvalid: dict[int, int] = {c: 0 for c in self.local}  # consecutive frames of a non-VALID code
        self.events: list[tuple] = []  # (what, c, s, detail) of each refused or discarded message and invalid frame
        self.alarms: list[tuple] = []  # (what, key) of each alarm raised
        self.raised: set[tuple] = set()  # alarms raised and not cleared
        self.publishing = True
        self.transport = None

    def _event(self, what: str, c: int | None = None, s: int | None = None, detail=None):
        """Log what no frame's code depends on: a refused or discarded message, or an invalid frame."""
        self.events.append((what, c, s, detail))
        log.debug("%s: %s c=%s s=%s %s", self.name, what, c, s, detail)

    def _alarm(self, what: str, key=None):
        """Raise an alarm, once until it clears."""
        if (what, key) not in self.raised:
            self.raised.add((what, key))
            self.alarms.append((what, key))
            log.warning("%s: alarm: %s %s", self.name, what, key)

    def _clear(self, what: str, key=None):
        self.raised.discard((what, key))

    # network
    def _send(self, raw: bytes):
        for addr in self.brokers:
            if self.rng.random() >= self.loss:
                self.transport.sendto(raw, addr)

    def connection_made(self, transport):
        self.transport = transport

    def error_received(self, exc):
        pass

    def connection_lost(self, exc):
        pass

    def register(self):
        self._send(msg.encode(msg.Register(self.instrument, self.epoch, self.n_f, self.node, self.session,
                                           self.relayed, self.published, self.bundle_hash, self.coarse_freq)))

    def restart(self):
        """New session, as after a process restart."""
        self.session = self.rng.randrange(1, 2**32)
        self.counters.clear()
        self.prev.clear()
        self.batch.clear()
        self.register()

    def datagram_received(self, data, addr):
        m = msg.decode(data)
        if m is None:
            self._event("format")  # check 1
            if len(data) >= msg.HEADER.size and data[3] == msg.REGISTER:
                self._alarm("REGISTER refused", "format")
            return
        if m.epoch != self.epoch or m.n_f != self.n_f:
            # check 2: logged only, so a message of another epoch never marks a frame
            self._event("epoch", getattr(m, "channel", None), getattr(m, "s", getattr(m, "s_from", None)), m.epoch)
            if isinstance(m, msg.Register):
                self._alarm("REGISTER refused", m.node)
            return
        if isinstance(m, msg.Register):
            self._register(m)
        elif isinstance(m, msg.Decision):
            self._accept_decision(m)
        elif isinstance(m, msg.Absent):
            self._absent(m)
        self._release()

    def _register(self, m: msg.Register):
        if m.relayed != self.relayed or m.bundle_hash != self.bundle_hash:
            # check 3: a REGISTER that fails checks 1 to 3 is refused, logged and alarmed (guide Section 3.4)
            self._event("deployment", None, None, m.node)
            self._alarm("REGISTER refused", m.node)
            return
        old = self.regs.get(m.node)
        if (m.node, m.session) in self.retired:
            self._event("retired", None, None, m.node)
            return
        if old and old[0].session != m.session:
            self.retired.add((m.node, old[0].session))
        self.regs[m.node] = (m, self.s_cap or 0)
        self._clear("REGISTER refused", m.node)

    def _not_local(self, c: int, s: int) -> bool:
        """True when a message fails check 4. Only a channel outside the relayed set is an event; a relayed channel
        with no local bins is dropped without one."""
        if c in self.fastfail:
            return False
        if not self.relayed >> (c - 14) & 1:
            self._event("channel", c, s)
        return True

    def _absent(self, m: msg.Absent):
        c = m.channel
        if self._not_local(c, m.s_from):
            return
        if m.relay != self.relay_id:
            self._event("relay", c, m.s_from, m.relay)  # check 5: only the allowed relay instance
            return
        if m.s_from % self.n_f:
            self._event("frame", c, m.s_from)  # check 6: s_from on the frame grid
            return
        self.absent[c] = m.s_from
        self._enter_fastfail(c, m.s_from)

    def _claims(self, channel: int) -> list[tuple[int, int]]:
        """(node, session) of every unexpired registration that publishes the channel, this node's own included."""
        horizon = (self.s_cap or 0) - self.params.r_exp * self.n_f
        claims = [(r.node, r.session) for r, seen in self.regs.values()
                  if r.published >> (channel - 14) & 1 and seen >= horizon]
        if self.published >> (channel - 14) & 1:
            claims.append((self.node, self.session))
        return claims

    def _publisher_of(self, channel: int):
        claims = self._claims(channel)
        return claims[0] if len(claims) == 1 else None

    def _in_horizon(self, s: int) -> bool:
        """The store horizon s_cap - D N_f < s <= s_cap + F N_f (guide Section 3.5)."""
        return self.s_cap - self.params.d * self.n_f < s <= self.s_cap + self.params.future * self.n_f

    def _accept_decision(self, d: msg.Decision):
        c = d.channel
        if self._not_local(c, d.s):
            return
        batch = [d.s + i * self.n_f for i in range(d.m)]
        if d.s % self.n_f or self.s_cap is None or not any(map(self._in_horizon, batch)):
            self._event("frame", c, d.s)  # check 6: no frame of the batch is inside the store horizon
            return
        frames = [(d.s - d.m * self.n_f + i * self.n_f, pair) for i, pair in enumerate(d.prev_pairs)]
        frames += list(zip(batch, d.pairs))
        frames = [f for f in frames if self._in_horizon(f[0])]
        if (d.node, d.session) in self.retired:
            # check 5: a retired session's message is an event only, never recorded against its frames
            self._event("retired", c, d.s, d.node)
            return
        publisher = self._publisher_of(c)
        if d.relayed != self.relayed or d.bundle_hash != self.bundle_hash:
            refused = "deployment"  # check 3
        elif (d.node, d.session) != publisher:
            refused = "publisher"  # check 5
            if publisher is None:
                # no registration publishes c, or more than one node's does, and neither claimant is preferred
                self._alarm("duplicate publisher" if self._claims(c) else "no publisher", c)
        else:
            refused = None
        if refused:
            self._event(refused, c, d.s, d.node)
            for s, _ in frames:
                self.rejected.add((c, s))
                self.last_rejected[c] = max(self.last_rejected.get(c, s), s)
            return
        self._clear("duplicate publisher", c)
        self._clear("no publisher", c)
        step = 1
        if d.node != self.node:
            # the per-(node, session, c) counter shows a lost message (guide Section 3.8)
            key = (d.node, d.session, c)
            step = (d.counter - self.heard.get(key, d.counter - 1)) % 2**32
            if 1 < step < 2**31:
                self._event("gap", c, d.s, step - 1)
            if 0 < step < 2**31:
                self.heard[key] = d.counter
        stored = set()
        for s, pair in frames:
            key = (c, s)
            if key in self.resolved or key in self.store:
                continue  # only the first accepted decision is used, and a resolved frame is final (guide Section 3.5)
            self.store[key] = pair
            stored.add(s)
            if s in self.completed_at:
                self.lag.append(self.clock() - self.completed_at[s])
        if step == 0:
            if not stored:
                self._event("duplicate", c, d.s)  # the counter heard last
        else:
            # check 6 takes each frame of the batch on its own: one not stored is dropped as late, or as outside
            # the store horizon when it is ahead of it
            for s in batch:
                if s not in stored:
                    self._event("frame" if s > self.s_cap + self.params.future * self.n_f else "late", c, s)
        # ABSENT and fast-fail end on a decision with a frame at or after their first frame inside the store
        # horizon, or on a new session
        new_session = self.sessions.get(c) != d.session
        self.sessions[c] = d.session
        latest = max(filter(self._in_horizon, batch))
        if c in self.absent and (latest >= self.absent[c] or new_session):
            del self.absent[c]
        s_ff = self.fastfail[c]
        if s_ff is not None and (latest >= s_ff or new_session):
            self.fastfail[c] = None
            self.missed[c] = 0

    def _enter_fastfail(self, c: int, s: int):
        if self.fastfail[c] is None:
            self.fastfail[c] = s

    # capture clock
    def tick(self, s: int):
        self.s_cap = s
        self.completed_at[s] = self.clock()
        first = self.next_out is None
        if first:
            self.next_out = s
        if first or (s // self.n_f) % self.params.r_ref == 0:
            self.register()
        self._release()

    def publish(self, s: int):
        """Detector output for frame s, copied and released, then sent once its batch holds M frames."""
        if not self.publishing:
            return
        rows = self.stat(s // self.n_f) if self.published else ()
        m = self.params.m
        for c in msg.channels_of(self.published):
            pair = tuple(rows[self.bound[c]])
            # the local feed takes each frame at once, so the pilot node's own bins never wait for a batch
            self._accept_decision(msg.Decision(self.instrument, self.epoch, s, self.n_f, c, 1, self.bundle_hash,
                                               self.relayed, self.node, self.session, 0, (pair,)))
            first, pairs = self.batch.get(c, (s, ()))
            if first + len(pairs) * self.n_f != s:
                first, pairs = s, ()  # a gap in publishing starts a new batch
            pairs += (pair,)
            if len(pairs) < m:
                self.batch[c] = (first, pairs)
                continue
            self.batch.pop(c, None)
            self.counters[c] = (self.counters.get(c, 0) + 1) % 2**32
            # the previous pairs are those of the batch at s - M N_f, sent only when that batch was published (P = 0 else)
            last = self.prev.get(c)
            prev = last[1] if last and last[0] == first - m * self.n_f else ()
            d = msg.Decision(self.instrument, self.epoch, first, self.n_f, c, m, self.bundle_hash, self.relayed,
                             self.node, self.session, self.counters[c], pairs, prev)
            self.prev[c] = (first, pairs)
            self._send(msg.encode(d))
        self._release()

    # writer
    def _resolve(self, c: int, s: int) -> int | None:
        key = (c, s)
        if key in self.resolved:
            return self.resolved[key]
        complete = self.s_cap is not None and s <= self.s_cap
        g = self.keep_missing
        if key in self.store:
            pair = self.store[key]
            if pair == msg.UNTESTED_PAIR:
                code = msg.UNTESTED
            elif pair[1] == 0:
                code, g = msg.NO_DECISION, False  # keep() returns -1: no decision, rejected and not counted as DTV
            else:
                code, g = msg.VALID, msg.keep(*pair, self.words[c]) == 1
            self.missed[c] = 0
        elif (self.fastfail[c] is not None and complete) or (complete and self.s_cap - s >= self.params.d * self.n_f):
            if c in self.absent and s >= self.absent[c]:
                code = msg.PILOT_ABSENT
            elif key in self.rejected or (self.fastfail[c] is not None and self.last_rejected.get(c, -1)
                                          >= s - (self.params.k + self.params.m - 1) * self.n_f):
                # in fast-fail the rejected message for s arrives after s resolves, so recent ones count. The last
                # batch received ends up to M frames before s, and K - 1 more frames allow for lag.
                code = msg.ID_MISMATCH
            else:
                code = msg.RELAY_MISSING
            self._event("invalid", c, s, ((self.s_cap - s) // self.n_f, code))  # (c, s, lateness, code), Section 3.6
            self.missed[c] += 1
            if self.missed[c] >= self.params.k:
                self._enter_fastfail(c, s + self.n_f)
        else:
            return None
        # alarm after Q consecutive frames of a non-VALID code (guide Section 3.8)
        self.nonvalid[c] = 0 if code == msg.VALID else self.nonvalid[c] + 1
        if self.nonvalid[c] >= self.params.alarm:
            self._alarm("non-VALID", c)
        elif not self.nonvalid[c]:
            self._clear("non-VALID", c)
        code |= 0 if g else msg.REJECT_BIT
        self.resolved[key] = code
        return code

    def decision_frame(self, codes: dict[int, int]) -> list[int]:
        """The uint8 [1, F] row of a frame in local order.

        A bin in P, or in a channel whose pilot is in P, is MASKED and rejected whatever the record. A bin
        that straddles an edge takes the records of both channels and keeps only when both keep. It
        carries the code of the first channel that rejects it, or of the lower channel when both keep.
        """
        row = []
        for k, channels in zip(self.coarse_freq, self.bins):
            if k in self.permanent or any(c in self.roles.masked for c in channels):
                row.append(msg.MASKED | msg.REJECT_BIT)
                continue
            mine = [codes[c] for c in channels if c in codes]
            rejects = [code for code in mine if code & msg.REJECT_BIT]
            row.append(rejects[0] if rejects else mine[0] if mine else msg.NOT_RELAYED)
        return row

    def _release(self):
        """Resolve each channel's frames in order, every channel on its own, and write each frame once all are resolved.

        A channel in fast-fail resolves every complete frame at once, even while another channel holds the frame.
        """
        if self.next_out is None or self.s_cap is None:
            return
        for c in self.local:
            s = self.next_out
            while s <= self.s_cap and self._resolve(c, s) is not None:
                s += self.n_f
        while self.next_out <= self.s_cap and all((c, self.next_out) in self.resolved for c in self.local):
            s = self.next_out
            self.frames_out.append((s, {c: self.resolved[(c, s)] for c in self.local}))
            self.next_out = s + self.n_f
            for c in self.local:
                self.store.pop((c, s - self.params.d * self.n_f), None)


async def run_cluster(nodes: list[Node], frames: int, events: dict[int, Callable[[], None]] | None = None,
                      start_frame: int = 1000):
    """Drive every node from one capture clock for a number of frames, with events keyed by frame index."""
    loop = asyncio.get_running_loop()
    for node in nodes:
        await loop.create_datagram_endpoint(lambda node=node: node, local_addr=("127.0.0.1", 0))
    events = events or {}
    t0 = loop.time()
    for i in range(frames):
        await asyncio.sleep(max(0.0, t0 + (i + 1) * FRAME_SECONDS - loop.time()))
        if i in events:
            events[i]()
        s = (start_frame + i) * nodes[0].n_f
        for node in nodes:
            node.tick(s)
        await asyncio.sleep(nodes[0].detector_seconds)
        for node in nodes:
            node.publish(s)
    await asyncio.sleep(FRAME_SECONDS * (nodes[0].params.d + 1))
    for node in nodes:
        node.transport.close()
