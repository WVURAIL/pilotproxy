"""Simulated GPU pipeline running the dtvRelay stage: publisher, receiver and frame-clocked writer.

The publisher sends the fine decision v3 pair [n_peak, d_rho] of each bound pilot from dtv_stat, and
the receiver decides each frame with the word of its channel (Appendix G, Equation rx-keep).
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from . import messages as msg

FRAME_SECONDS = 0.04194304


@dataclass
class Params:
    d: int = 5  # deadline, frames after completion: A = 3 <= D - 2 (guide Section 3.10)
    k: int = 3  # frames without a decision before fast-fail
    future: int = 24  # store horizon ahead of capture
    r_ref: int = 24
    r_exp: int = 72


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

    def __post_init__(self):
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
        self.sessions: dict[int, int] = {}  # session of the last accepted decision of each channel
        self.publishing = True
        self.transport = None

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
        self.register()

    def datagram_received(self, data, addr):
        m = msg.decode(data)
        if m is None or m.epoch != self.epoch or m.n_f != self.n_f:
            return
        if isinstance(m, msg.Register):
            if m.relayed != self.relayed or m.bundle_hash != self.bundle_hash:
                return
            old = self.regs.get(m.node)
            if (m.node, m.session) in self.retired:
                return
            if old and old[0].session != m.session:
                self.retired.add((m.node, old[0].session))
            self.regs[m.node] = (m, self.s_cap or 0)
        elif isinstance(m, msg.Decision):
            self._accept_decision(m)
        elif isinstance(m, msg.Absent):
            # check 5: only the allowed relay instance; check 6: s_from on the frame grid
            if m.channel in self.fastfail and m.relay == self.relay_id and not m.s_from % self.n_f:
                self.absent[m.channel] = m.s_from
                self._enter_fastfail(m.channel, m.s_from)
        self._release()

    def _publisher_of(self, channel: int):
        horizon = (self.s_cap or 0) - self.params.r_exp * self.n_f
        claims = [(r.node, r.session) for r, seen in self.regs.values()
                  if r.published >> (channel - 14) & 1 and seen >= horizon]
        if self.published >> (channel - 14) & 1:
            claims.append((self.node, self.session))
        return claims[0] if len(claims) == 1 else None

    def _accept_decision(self, d: msg.Decision):
        c = d.channel
        if c not in self.fastfail or d.s % self.n_f:
            return
        cap = self.s_cap
        if cap is None or not cap - self.params.d * self.n_f < d.s <= cap + self.params.future * self.n_f:
            return  # check 6: the frame is outside the store horizon, so the message names no stored frame
        frames = [(d.s - d.m * self.n_f + i * self.n_f, pair) for i, pair in enumerate(d.prev_pairs)]
        frames += [(d.s + i * self.n_f, pair) for i, pair in enumerate(d.pairs)]
        frames = [f for f in frames if cap - self.params.d * self.n_f < f[0] <= cap + self.params.future * self.n_f]
        ok = (d.relayed == self.relayed and d.bundle_hash == self.bundle_hash
              and (d.node, d.session) == self._publisher_of(c))
        for s, pair in frames:
            key = (c, s)
            if not ok:
                self.rejected.add(key)
                self.last_rejected[c] = max(self.last_rejected.get(c, s), s)
                continue
            if key in self.resolved:
                continue  # a late decision changes nothing (guide Section 3.5)
            if key not in self.store:
                self.store[key] = pair
                if s in self.completed_at:
                    self.lag.append(time.monotonic() - self.completed_at[s])
        if ok:
            # ABSENT and fast-fail end only on a decision at or after their first frame, or a new session
            new_session = self.sessions.get(c) != d.session
            self.sessions[c] = d.session
            last = d.s + (d.m - 1) * self.n_f
            if c in self.absent and (last >= self.absent[c] or new_session):
                del self.absent[c]
            s_ff = self.fastfail[c]
            if s_ff is not None and (last >= s_ff or new_session):
                self.fastfail[c] = None
                self.missed[c] = 0

    def _enter_fastfail(self, c: int, s: int):
        if self.fastfail[c] is None:
            self.fastfail[c] = s

    # capture clock
    def tick(self, s: int):
        self.s_cap = s
        self.completed_at[s] = time.monotonic()
        first = self.next_out is None
        if first:
            self.next_out = s
        if first or (s // self.n_f) % self.params.r_ref == 0:
            self.register()
        self._release()

    def publish(self, s: int):
        """Detector output for frame s, copied and released, then sent."""
        if not self.publishing:
            return
        rows = self.stat(s // self.n_f) if self.published else ()
        for c in msg.channels_of(self.published):
            pairs = (tuple(rows[self.bound[c]]),)
            self.counters[c] = (self.counters.get(c, 0) + 1) % 2**32
            # the previous pairs are those of frame s - N_f, sent only when that batch was published (P = 0 else)
            last = self.prev.get(c)
            prev = last[1] if last and last[0] == s - self.n_f else ()
            d = msg.Decision(self.instrument, self.epoch, s, self.n_f, c, 1, self.bundle_hash, self.relayed,
                             self.node, self.session, self.counters[c], pairs, prev)
            self.prev[c] = (s, pairs)
            self._send(msg.encode(d))
            self._accept_decision(d)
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
            else:
                code, g = msg.VALID, msg.keep(*pair, self.words[c]) == 1  # d_rho = 0 rejects
            self.missed[c] = 0
        elif (self.fastfail[c] is not None and complete) or (complete and self.s_cap - s >= self.params.d * self.n_f):
            if c in self.absent and s >= self.absent[c]:
                code = msg.PILOT_ABSENT
            elif key in self.rejected or self.last_rejected.get(c, -1) >= s - self.params.k * self.n_f:
                # in fast-fail the rejected message for s arrives after s resolves, so recent ones count
                code = msg.ID_MISMATCH
            else:
                code = msg.RELAY_MISSING
            self.missed[c] += 1
            if self.missed[c] >= self.params.k:
                self._enter_fastfail(c, s + self.n_f)
        else:
            return None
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
        while self.next_out is not None and self.s_cap is not None and self.next_out <= self.s_cap:
            s = self.next_out
            codes = {}
            for c in self.local:
                code = self._resolve(c, s)
                if code is None:
                    return
                codes[c] = code
            self.frames_out.append((s, codes))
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
