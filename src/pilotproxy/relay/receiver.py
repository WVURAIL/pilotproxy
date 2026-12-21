"""The receiver: the queue between the GPU correlator and N2Accumulate on one pipeline, and its release rules.

The GPU writes one frame per period into a queue of C slots. The accumulator consumes the oldest frame in order.
Each relayed channel with local bins has its own decision for each frame, and the frame leaves the queue once every
such channel is resolved. A channel's bins are kept only when its pilot's keep bit arrived; otherwise they are
released masked, with the reason as the code. Every call takes the time as an argument, so the rules run the same
under a real clock and in the tests. The network thread calls packet(), and the frame-clocked thread calls write()
and poll(); a lock serialises them. Each thread reads its clock before it takes the lock, so the times of two calls
can be out of order; a release carries the arrivals taken before it under the lock, as in Kotekan's receiver.
"""
from __future__ import annotations

import math
import threading
from collections import Counter, deque
from typing import Callable

from . import messages as msg

PENDING = None
RULES = {msg.GAP, msg.TIMEOUT, msg.QUEUE_END, msg.LINK_DOWN}  # masks made without a decision


class Frame:
    __slots__ = ("f", "t", "deadline", "state")

    def __init__(self, f: int, t: float, deadline: float):
        self.f, self.t, self.deadline = f, t, deadline
        self.state: dict[int, int | None] = {}  # channel -> code, or PENDING


def _code(decision: int) -> int:
    return {msg.KEEP: msg.KEPT, msg.FLAG: msg.DTV | msg.REJECT_BIT, msg.NO_DECISION: msg.UNDECIDED | msg.REJECT_BIT,
            msg.NONE: msg.GAP | msg.REJECT_BIT}[decision]


class Receiver:
    def __init__(self, instrument: int, epoch: int, coarse_freq, roles: msg.Roles, bundle_hash: int,
                 permanent: frozenset[int] = frozenset(), params: msg.Params = msg.Params(), mode: str = "wait",
                 period: float = msg.FRAME_SECONDS,
                 on_release: Callable[[int, dict, float, float, dict], None] | None = None,
                 on_alarm: Callable[[str, int, float], None] | None = None, detector_list=None,
                 sister_freq_ids=None):
        """sister_freq_ids: when given, only these bins wait for the relay; every other bin keeps the local byte,
        as without the relay (NOT_RELAYED). on_release(s, codes, t_write, t_release, arrival) gets each frame as it
        leaves, with arrival the time of the first packet that carried a decision for it, per channel, when that
        packet was accepted before the release."""
        self.params = msg.check_params(params)
        coarse_freq = msg.check_frequencies(coarse_freq)
        if detector_list is not None:
            msg.check_detector_permanent(permanent, coarse_freq, detector_list)
        self.instrument, self.epoch, self.bundle_hash = instrument, epoch, bundle_hash
        self.n_f, self.period = msg.FRAME_LENGTH[instrument], period
        self.coarse_freq, self.roles, self.permanent = coarse_freq, roles, frozenset(permanent)
        self.bins = [msg.bin_channels(instrument, k) for k in self.coarse_freq]
        self.relayed = frozenset(self.coarse_freq if sister_freq_ids is None else sister_freq_ids)
        self.local = msg.local_channels(instrument, roles, [k for k in self.coarse_freq if k in self.relayed])
        self.on_release, self.on_alarm = on_release, on_alarm
        if mode not in ("wait", "pass"):
            raise ValueError(f"mode {mode!r}: wait or pass")
        self.mode = mode
        self.lock = threading.Lock()
        self.counts: Counter = Counter()  # release code (without the reject bit) -> (channel, frame) records
        self.by_channel: Counter = Counter()  # (channel, code) -> records
        self.refused: Counter = Counter()  # reason -> packets
        self.unstarted = 0  # of the "ahead" refusals, the packets that came before this node's first frame
        self.late = 0  # decisions that arrived for frames already masked by a rule
        self.alarms: list[tuple[str, int, float]] = []
        self._reset()

    def _reset(self):
        self.queue: deque[Frame] = deque()
        self.early: dict[tuple[int, int], int] = {}  # (c, f) -> decision, for frames not yet written
        self.arrival: dict[tuple[int, int], float] = {}  # (c, f) -> first arrival of a decision, frames not released
        self.latest: dict[int, int | None] = {c: None for c in self.local}  # newest frame a packet named
        self.heard: set[int] = set()  # channels with a packet since the last write
        self.silent = {c: 0 for c in self.local}  # consecutive writes with no packet
        self.down: dict[int, float | None] = {c: None for c in self.local}  # when link-down began
        self.alarmed: set[int] = set()
        self.newest: int | None = None  # the newest written frame
        self.masked: set[tuple[int, int]] = set()  # (c, f) masked by a rule, kept for 8 frames

    # operator
    def set_mode(self, mode: str):
        """The mode of the frames written from now on. wait: the release rules. pass: every relayed bin passed
        through, code OFF with no reject bit. A frame already written keeps its own mode and waits for its decision
        or a rule."""
        if mode not in ("wait", "pass"):
            raise ValueError(f"mode {mode!r}: wait or pass")
        with self.lock:
            self.mode = mode

    def set_epoch(self, epoch: int, now: float):
        """An F-engine resync: the queued frames leave, undecided channels masked EPOCH, and the state clears."""
        with self.lock:
            for fr in self.queue:
                for c, code in fr.state.items():
                    if code is PENDING:
                        fr.state[c] = msg.EPOCH | msg.REJECT_BIT
            while self.queue:
                self._emit(self.queue.popleft(), now)
            self.epoch = epoch
            self._reset()

    # frame clock
    def write(self, s: int, now: float):
        """The GPU writes frame s. It never waits: once the waiting frames fill their slots, the oldest leaves."""
        if s % self.n_f:
            raise ValueError(f"frame seq {s} is not a multiple of N_f = {self.n_f}")
        with self.lock:
            f = s // self.n_f
            if self.newest is not None and f <= self.newest:
                raise ValueError(f"frame {f} written after {self.newest}")
            for c in self.local:
                self.silent[c] = 0 if c in self.heard else self.silent[c] + 1
                if self.silent[c] >= self.params.k and self.down[c] is None:
                    self.down[c] = now  # link-down: frames still wait, then count as link-down
            self.heard.clear()
            self._check_alarms(now)
            deadline = now + self.params.timeout * self.period if self.params.timeout else math.inf
            fr = Frame(f, now, deadline)
            for c in self.local:
                fr.state[c] = self._initial(c, f)
            for key in [k for k in self.early if k[1] <= f]:
                del self.early[key]
            for key in [k for k in self.arrival if k[1] < f and (self.newest is None or k[1] > self.newest)]:
                del self.arrival[key]  # frames never written
            self.masked = {k for k in self.masked if k[1] > f - 8}
            self.queue.append(fr)
            self.newest = f
            self._release(now)
            # end of queue: N2Accumulate may hold one frame for its pair and the GPU needs `spare` slots, so the
            # waiting frames have C - spare - 1. A frame therefore waits one write at C = 4.
            while self.queue and len(self.queue) >= self.params.c - self.params.spare - 1:
                old = self.queue.popleft()
                for c, code in old.state.items():
                    if code is PENDING:
                        reason = msg.LINK_DOWN if self.down[c] is not None else msg.QUEUE_END
                        old.state[c] = reason | msg.REJECT_BIT
                self._emit(old, now)
                self._release(now)

    def _initial(self, c: int, f: int) -> int | None:
        if self.mode != "wait":
            return msg.OFF
        d = self.early.get((c, f))
        if d is not None:
            return _code(d)
        if self.latest[c] is not None and self.latest[c] >= f + 2:
            return msg.GAP | msg.REJECT_BIT  # the packets that carry f have passed
        return PENDING

    def poll(self, now: float):
        """Per-frame timeout, and the link-down alarm. A frame that times out while its channel is in link-down
        is counted as link-down; link-down itself masks nothing early."""
        with self.lock:
            for fr in self.queue:
                if fr.deadline <= now:
                    for c, code in fr.state.items():
                        if code is PENDING:
                            reason = msg.LINK_DOWN if self.down[c] is not None else msg.TIMEOUT
                            fr.state[c] = reason | msg.REJECT_BIT
            self._check_alarms(now)
            self._release(now)

    def next_deadline(self) -> float:
        with self.lock:
            return min((fr.deadline for fr in self.queue if PENDING in fr.state.values()), default=math.inf)

    def _check_alarms(self, now: float):
        for c, since in self.down.items():
            if since is not None and c not in self.alarmed and now - since >= self.params.alarm:
                self.alarmed.add(c)
                self.alarms.append(("link-down", c, now - since))
                if self.on_alarm:
                    self.on_alarm("link-down", c, now - since)

    # network
    def packet(self, raw: bytes, now: float) -> msg.Packet | None:
        """A datagram from the network thread. Returns the packet when it is accepted."""
        p = msg.decode(raw)
        if p is None:
            self.refused["format"] += 1
            return None
        with self.lock:
            return self._accept(p, now)

    def local_feed(self, p: msg.Packet, now: float) -> msg.Packet | None:
        """The pilot node's own decisions, handed over without the network, with the wire packet's frame check:
        a seq off the frame grid is refused, not rounded to a frame."""
        if p.s % self.n_f:
            self.refused["format"] += 1
            return None
        with self.lock:
            return self._accept(p, now)

    def _accept(self, p: msg.Packet, now: float) -> msg.Packet | None:
        reason = None
        if p.instrument != self.instrument or p.epoch != self.epoch:
            reason = "epoch"
        elif p.bundle_hash != self.bundle_hash:
            reason = "hash"
        elif p.channel not in self.local:
            reason = "channel"
        elif self.newest is None:
            reason = "ahead"  # no frame written yet, so every frame is past this node's clock
            self.unstarted += 1
        elif p.s // self.n_f > self.newest + self.params.ahead:
            reason = "ahead"  # names a frame too far past this node's clock
        if reason:
            self.refused[reason] += 1
            return None
        c, f = p.channel, p.s // self.n_f
        oldest = self.queue[0].f if self.queue else self.newest + 1
        for g, d in ((f, p.this), (f - 1, p.prev)):
            if d != msg.NONE and g >= oldest:
                self.arrival.setdefault((c, g), now)  # the first arrival for each frame not yet released
        self.heard.add(c)
        self.silent[c] = 0
        if self.down[c] is not None:
            self.down[c] = None  # any packet ends link-down
            self.alarmed.discard(c)
        self.latest[c] = f if self.latest[c] is None else max(self.latest[c], f)
        self._decide(c, f, p.this)
        self._decide(c, f - 1, p.prev)
        for fr in self.queue:  # gap rule: no later packet can carry these frames
            if fr.f <= f - 2 and fr.state[c] is PENDING:
                fr.state[c] = msg.GAP | msg.REJECT_BIT
        self._release(now)
        return p

    def _decide(self, c: int, f: int, decision: int):
        if f > self.newest:
            self.early.setdefault((c, f), decision)  # the first decision for a frame is used
            return
        for fr in self.queue:
            if fr.f == f:
                if fr.state[c] is PENDING:
                    fr.state[c] = _code(decision)  # NONE masks: nothing else carries f
                    return
                break
        if decision != msg.NONE and (c, f) in self.masked:
            self.masked.discard((c, f))
            self.late += 1  # the frame stays masked

    # consumer
    def _release(self, now: float):
        """The accumulator takes the oldest frame once every channel of it is resolved."""
        while self.queue and PENDING not in self.queue[0].state.values():
            self._emit(self.queue.popleft(), now)

    def _emit(self, fr: Frame, now: float):
        arrival = {}
        for c, code in fr.state.items():
            if code & 0x0F in RULES:
                self.masked.add((c, fr.f))
            self.counts[code & 0x0F] += 1
            self.by_channel[(c, code & 0x0F)] += 1
            t = self.arrival.pop((c, fr.f), None)
            if t is not None:
                arrival[c] = t
        if self.on_release:
            self.on_release(fr.f * self.n_f, dict(fr.state), fr.t, now, arrival)

    def decision_frame(self, codes: dict[int, int]) -> list[int]:
        """The uint8 code row of a frame in local order: bits 0 to 3 the code, bit 7 the reject bit.

        Kotekan's DtvRelayReceiver writes 0 to the gate byte of each bin whose code has the reject bit; that
        gate, 1 to keep and 0 to skip, is the DTV input of N2Accumulate. The row itself goes only to the
        receiver's record file.

        A bin in P, or in a channel whose pilot is in P, is MASKED and rejected. A bin that straddles an edge keeps
        only when both channels keep, and carries the code of the first channel that rejects it, or of the lower
        channel when both keep. A bin in no relayed channel, or left out of sister_freq_ids, is NOT_RELAYED.
        """
        row = []
        for k, channels in zip(self.coarse_freq, self.bins):
            if k not in self.relayed:
                row.append(msg.NOT_RELAYED)
                continue
            if k in self.permanent or any(c in self.roles.masked for c in channels):
                row.append(msg.MASKED | msg.REJECT_BIT)
                continue
            mine = [codes[c] for c in channels if c in codes]
            rejects = [code for code in mine if code & msg.REJECT_BIT]
            row.append(rejects[0] if rejects else mine[0] if mine else msg.NOT_RELAYED)
        return row
