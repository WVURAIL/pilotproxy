"""Offline rehearsal of the relay: pipelines in separate processes at the real frame rate, with injected faults.

    python -m pilotproxy.relay.rehearsal --list
    python -m pilotproxy.relay.rehearsal OUT_DIR SCENARIO [SCENARIO ...] [--seconds S] [--depth C]

Each host process runs pipelines of pilotproxy.relay.node: a frame-clocked thread that writes one frame per period into
the receiver queue and publishes the pilot's packets, and a network thread. Pilots send straight to the sister
pipelines, by loopback multicast or by a unicast fan-out list. Two layouts: the Pathfinder (16 pipelines, every
channel on every pipeline) and the CHIME upgrade (64 pipelines of 16 strided bins). Every pipeline has its own
frame clock on the cluster-wide grid, offset by its skew. Every process shares the host's monotonic clock, so the
lag from a sister's write of a frame to the arrival of its bit is measured directly.

Faults are injected on the pilot side (delay, jitter and loss, a second copy of each packet, two consecutive
packets lost, reordered packets, a pilot that lags or stalls, wrong frame numbers, frames the detector did not
test) and on the receiver side (delay, jitter, loss, an outage), and by the parent (a host killed and restarted).

The receiver queue has the depth C of the layout's correlation buffer (msg.QUEUE_DEPTH: 24 frames on the
Pathfinder, 4 on the CHIME upgrade) unless --depth or the scenario sets it.

Each scenario writes the per-host files into OUT_DIR/SCENARIO, which must be new or empty, and prints one line.
A host stopped by the parent (the host-restart scenarios) saves what it measured before it exits, and its restart
writes a second file. summary.json is written only when the run is complete: every host process exited as
expected, every pipeline reported, and the codes, lags and rows reconcile; otherwise summary.incomplete.json, with
what is missing, and the exit status is 1. The summary gives the sister rows the layout schedules in the window,
the rows observed, and of the even-odd frame pairs that should keep, the share that stay intact, beside the share
of keep frames kept.
"""
from __future__ import annotations

import argparse
import dataclasses
import heapq
import json
import math
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
from array import array
from collections import Counter
from pathlib import Path

from . import messages as msg, node as nd

EPOCH, START = 1_700_000_000_000_000_000, 1000
HASH = 0x5245_4845_4152_5345
RELAYED = range(14, 37)
ROOT = Path(__file__).resolve().parents[2]  # the directory that holds pilotproxy: the children run -m from it
WARM = 1.0  # s excluded at the start
LAYOUTS = {"pf": (msg.PATHFINDER, 16, 2), "chime": (msg.CHIME_UPGRADE, 64, 4)}  # instrument, pipelines, per host


pilot_bin = msg.pilot_bin


def word(c: int) -> int:
    return (3 << 16) + 997 * c


def bundle(instrument: int) -> dict:
    rows = [dict(physical_channel=c, receiver_channel_id=pilot_bin(instrument, c),
                 fine_calibration=dict(status="control" if c == 37 else "calibrated",
                                       decision_version="fine_decision_v3", cfar_multiplier_q16=word(c)))
            for c in list(RELAYED) + [37]]
    return dict(profiles=rows)


def frequency_lists(instrument: int, nodes: int) -> list[tuple[int, ...]]:
    """Pathfinder: the 6144 bins from 1536, one from every block of `nodes` per pipeline (384 at 16). CHIME upgrade:
    1024 bins strided over the nodes, the map that spreads a channel over the most nodes."""
    if instrument == msg.PATHFINDER:
        return [tuple(k for k in range(1536, 1536 + 6144) if (k - 1536) % nodes == p) for p in range(nodes)]
    return [tuple(f for f in range(1024) if f % nodes == p) for p in range(nodes)]


def untested(c: int, frame: int, period: float) -> bool:
    """Frames the detector does not test in the no-decision scenario: one in 50 per channel, and a block of 24
    frames (about 1 s of bad data) every 20 s."""
    per20 = round(20 / period)
    return (frame + c) % 50 == 0 or (frame - START) % per20 < round(1 / period) and (frame - START) >= per20


def pair(c: int, frame: int, no_decision: bool = False, period: float = msg.FRAME_SECONDS) -> msg.Pair:
    """The detector's pair for channel c in frame `frame`: about 75% keep, deterministic."""
    if no_decision and untested(c, frame, period):
        return msg.UNTESTED_PAIR if frame % 2 else (5, 0)
    n = (frame * 2_654_435_761 + c * 40_503) % (1 << 22)
    return n, 1 << 20


def truth(c: int, frame: int, no_decision: bool, period: float) -> int:
    return msg.decide(pair(c, frame, no_decision, period), word(c))


def stat_of(freqs, roles, no_decision, period):
    rows = {k: c for c, k in roles.pilots.items() if k in set(freqs)}
    other = (2**63, 1)
    return lambda frame: [pair(rows[k], frame, no_decision, period) if k in rows else other for k in freqs]


@dataclasses.dataclass
class Impair:
    delay: float = 0.0  # s, one way
    jitter: float = 0.0  # s, mean of an exponential added to the delay
    loss: float = 0.0


# ---------------------------------------------------------------- host process

class HarnessPipeline(nd.Pipeline):
    """Pipeline with impaired links and the timestamps the rehearsal measures."""

    def setup(self, cfg: dict, spec: dict, frames: int):
        self.cfg, self.spec, self.rng = cfg, spec, random.Random()
        self.up, self.down = Impair(**cfg["up"]), Impair(**cfg["down"])
        self.copies = cfg["copies"]
        self.t0 = cfg["t0"] + spec.get("skew", 0.0)
        self.out: list = []  # (due, n, addr, raw), the sender's queue
        self.inq: list = []  # (due, n, raw), the receiver's delayed datagrams
        self.n = 0
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stalls = [(self.t0 + a, self.t0 + a + d) for a, d in spec.get("stalls", [])]
        self.outage = [(cfg["t0"] + a, cfg["t0"] + a + d) for a, d in cfg.get("outage", [])]
        self.path_down = cfg.get("path_down")  # (copy, from s)
        self.local = list(self.receiver.local)
        self.idx = {c: j for j, c in enumerate(self.local)}
        self.frames = frames
        nan = float("nan")
        self.code = [bytearray(frames) for _ in self.local]
        self.bit = [bytearray(frames) for _ in self.local]  # 1: a decision was accepted before the release
        self.arrival = [array("d", [nan]) * frames for _ in self.local]  # first accepted decision, for the lag
        self.written = array("d", [nan]) * frames
        self.write_lag = array("d")
        self.slow_writes = 0  # write calls that took more than 1 ms
        self.receiver.on_release = self._on_release

    def _on_release(self, s, state, t_write, t_release, arrival):
        """Under the receiver's lock, so `arrival` holds exactly the decisions accepted before this release. Each
        thread reads its clock before it takes the lock, so t_release can be earlier than an arrival it follows."""
        i = s // self.n_f - START
        if 0 <= i < self.frames:
            self.written[i] = t_write
            for c, code in state.items():
                j = self.idx[c]
                self.code[j][i] = code
                self.bit[j][i] = c in arrival

    # pilot side
    def send(self, c: int, raw: bytes):
        now = time.monotonic()
        f = int.from_bytes(raw[16:24], "big") // self.n_f
        drop2, reorder = self.cfg.get("drop2", 0), self.cfg.get("reorder", 0)
        if drop2 and (f - START) % drop2 in (0, 1) and f - START >= drop2:
            return  # two consecutive packets lost
        extra = 1.5 * self.period if reorder and (f - START) % reorder == 0 else 0.0
        for addr in self.dest.get(c, ()):
            for copy in range(self.copies):
                if self.path_down and copy == self.path_down[0] and now >= self.cfg["t0"] + self.path_down[1]:
                    continue
                if self.up.loss and self.rng.random() < self.up.loss:
                    continue
                due = now + self.up.delay + extra + (self.rng.expovariate(1 / self.up.jitter) if self.up.jitter else 0)
                for a, b in self.stalls:
                    if a <= due < b:
                        due = b  # the sender is stalled; its queue goes out in order when it resumes
                if due <= now and not self.out:
                    self._sendto(raw, addr)
                else:
                    with self.lock:
                        self.n += 1
                        heapq.heappush(self.out, (due, self.n, addr, raw))
                    self.wake.set()

    def _sendto(self, raw, addr):
        try:
            self.tx.sendto(raw, addr)
            self.sent += 1
        except OSError:
            self.dropped += 1

    def sender_loop(self):
        while not self.stop.is_set():
            with self.lock:
                due = self.out[0][0] if self.out else None
            if due is None:
                self.wake.wait(0.2)
                self.wake.clear()
                continue
            delay = due - time.monotonic()
            if delay > 0:
                self.wake.wait(delay)
                self.wake.clear()
                continue
            with self.lock:
                _, _, addr, raw = heapq.heappop(self.out)
            self._sendto(raw, addr)

    # receiver side
    def network_loop(self):
        for s in self.rx:
            s.setblocking(False)
        while not self.stop.is_set():
            timeout = 0.2
            if self.inq:
                timeout = max(0.0, min(timeout, self.inq[0][0] - time.monotonic()))
            for raw in self.receive(timeout):
                now = time.monotonic()
                if any(a <= now < b for a, b in self.outage) or (self.down.loss and self.rng.random() < self.down.loss):
                    continue
                if self.down.delay or self.down.jitter:
                    due = now + self.down.delay + (self.rng.expovariate(1 / self.down.jitter) if self.down.jitter else 0)
                    self.n += 1
                    heapq.heappush(self.inq, (due, self.n, raw))
                else:
                    self.deliver(raw, now)
            now = time.monotonic()
            while self.inq and self.inq[0][0] <= now:
                self.deliver(heapq.heappop(self.inq)[2], now)

    def deliver(self, raw: bytes, now: float):
        p = self.receiver.packet(raw, now)
        if p is None:
            return
        j, f = self.idx[p.channel], p.s // self.n_f - START
        for i, d in ((f, p.this), (f - 1, p.prev)):
            if d != msg.NONE and 0 <= i < self.frames and math.isnan(self.arrival[j][i]):
                self.arrival[j][i] = now

    def write(self, s: int, t_frame: float):
        start = time.monotonic()
        self.write_lag.append(start - t_frame)
        super().write(s, t_frame)
        self.slow_writes += time.monotonic() - start > 1e-3

    # summary of this pipeline's sister records
    def summary(self, window: tuple[int, int], timeout_s: float) -> tuple[dict, array, array]:
        """(counts, the lag of every arrival, the lag of the arrivals accepted before their frame's release)"""
        nd_on, period = self.cfg["no_decision"], self.period
        codes, lags, used, masked_in_time, channels = Counter(), array("f"), array("f"), Counter(), Counter()
        should = kept_should = kept = without_bit = wrong = arrived = total = pairs_should = pairs_intact = 0
        for c in self.local:
            if c in self.bound:
                continue  # the pilot's own bins take the local feed
            j = self.idx[c]
            for i in range(*window):
                if not self.code[j][i] or i >= self.frames:
                    continue  # not released inside this incarnation's run
                code, t_w, t_a = self.code[j][i], self.written[i], self.arrival[j][i]
                v = truth(c, START + i, nd_on, period)
                total += 1
                channels[str(c)] += 1
                base = code & 0x0F
                codes[msg.CODE_NAMES[base]] += 1
                is_kept = not code & msg.REJECT_BIT
                kept += is_kept
                should += v == msg.KEEP
                kept_should += is_kept and v == msg.KEEP
                wrong += is_kept and v != msg.KEEP and base == msg.KEPT
                if not math.isnan(t_a):
                    arrived += 1
                    lags.append((t_a - t_w) * 1e3)
                    if self.bit[j][i]:
                        used.append((t_a - t_w) * 1e3)
                    if not is_kept and v == msg.KEEP and t_a - t_w <= timeout_s:
                        masked_in_time[msg.CODE_NAMES[base]] += 1
                without_bit += base == msg.KEPT and not self.bit[j][i]
                if (START + i) % 2 == 0 and i + 1 < min(window[1], self.frames) and self.code[j][i + 1] and \
                        v == msg.KEEP and truth(c, START + i + 1, nd_on, period) == msg.KEEP:
                    pairs_should += 1  # an N2 pair of two keep frames: intact when both are kept
                    pairs_intact += is_kept and not self.code[j][i + 1] & msg.REJECT_BIT
        win = [x for x in self.write_lag[:]]
        return dict(name=self.name, total=total, should=should, kept_should=kept_should, kept=kept,
                    pairs_should=pairs_should, pairs_intact=pairs_intact, used=len(used),
                    without_bit=without_bit, wrong=wrong, arrived=arrived, codes=codes, channels=channels,
                    masked_in_time=masked_in_time, refused=self.receiver.refused,
                    unstarted=self.receiver.unstarted, late=self.receiver.late,
                    alarms=len(self.receiver.alarms), sent=self.sent, send_dropped=self.dropped,
                    write_late_ms=_quantiles([x * 1e3 for x in win]), write_call_ms=self.write_seconds * 1e3,
                    slow_writes=self.slow_writes), lags, used


def run_host(cfg: dict) -> None:
    inst = cfg["instrument"]
    roles = msg.bundle_roles(bundle(inst), mask_control=cfg["mask_control"])
    params = msg.Params(**cfg["params"])
    period = msg.FRAME_SECONDS / cfg["speed"]
    det = min(0.005, 0.1 * period)
    lists = [tuple(s["freqs"]) for s in cfg["nodes"]]
    frames = int(cfg["seconds"] / period) + 16
    pipes = []
    for spec, freqs in zip(cfg["nodes"], lists):
        i = spec["index"]
        local = msg.local_channels(inst, roles, freqs)
        bound = msg.bound_pilots(roles, freqs)
        if cfg["transport"] == "multicast":
            rx = nd.group_sockets(cfg["port"], [msg.group(c) for c in local if c not in bound])
            dest = {c: [(msg.group(c), cfg["port"])] for c in bound}
        else:
            rx = nd.receive_sockets(cfg["port"] + i)
            dest = {c: [(nd.LOOPBACK, cfg["port"] + j) for j in cfg["fanout"][str(c)] if j != i] for c in bound}
        p = HarnessPipeline(spec["name"], inst, EPOCH, freqs, roles, HASH,
                            stat_of(freqs, roles, cfg["no_decision"], period), rx, dest, params=params,
                            period=period, detector_seconds=det)
        p.setup(cfg, spec, frames)
        pipes.append(p)
    threads = []
    for p in pipes:
        threads.append(p.start_network())
        t = threading.Thread(target=p.sender_loop, daemon=True)
        t.start()
        threads.append(t)

    def events_of(p: HarnessPipeline) -> dict:
        out = {}
        for e in p.spec.get("events", []):
            def fire(e=e, p=p):
                if e["action"] == "lag":
                    p.det = det + e["frames"] * period
                elif e["action"] == "silence":
                    p.publishing = False
                elif e["action"] == "jump":
                    s = (START + e["frame"]) * p.n_f
                    for c in p.bound:
                        for j in e["frames"]:
                            raw = msg.encode(msg.Packet(inst, c, EPOCH, s + j * p.n_f, HASH, msg.KEEP, msg.KEEP))
                            p.send(c, raw)
            out[e["frame"]] = fire
        return out

    signal.signal(signal.SIGTERM, lambda *_: [p.stop.set() for p in pipes])  # the parent's stop: save, then exit
    clocks = []
    for p in pipes:
        first_i = max(0, int((time.monotonic() - p.t0) / period))  # a restarted host resumes on the grid
        t = threading.Thread(target=p.clock_loop, args=(p.t0 + first_i * period, START + first_i, None,
                                                        cfg["t_end"] + p.spec.get("skew", 0.0),
                                                        {k - first_i: v for k, v in events_of(p).items()}))
        t.start()
        clocks.append(t)
    for t in clocks:
        t.join()
    time.sleep(0.2)
    window = (int(WARM / period), int(cfg["seconds"] / period) - 8)
    out, lags, used = [], array("f"), array("f")
    for p in pipes:
        s, lag, u = p.summary(window, params.timeout * period if params.timeout else math.inf)
        out.append(s)
        lags.extend(lag)
        used.extend(u)
        p.close()
    for suffix, a in ((".lags", lags), (".used", used)):
        with open(Path(cfg["out"]).with_suffix(suffix), "wb") as f:
            a.tofile(f)
    Path(cfg["out"]).write_text(json.dumps(out))  # last: a host file with its lag files beside it


def host_main(path: str) -> None:
    cfg = json.loads(Path(path).read_text())
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # until run_host has its pipelines
    run_host(cfg)


# ---------------------------------------------------------------- scenarios

@dataclasses.dataclass
class Scenario:
    name: str
    about: str
    layout: str = "pf"
    transport: str = "multicast"
    copies: int = 1
    seconds: float = 60.0
    speed: float = 1.0
    up: Impair = dataclasses.field(default_factory=Impair)
    down: Impair = dataclasses.field(default_factory=Impair)
    skew: dict = dataclasses.field(default_factory=dict)  # node index -> s
    events: dict = dataclasses.field(default_factory=dict)  # node index -> [event]
    stalls: dict = dataclasses.field(default_factory=dict)  # node index -> [(at s, for s)]
    kill_host: tuple | None = None  # (host, at s, down for s)
    outage: list = dataclasses.field(default_factory=list)  # [(at s, for s)]: every receiver hears nothing
    path_down: tuple | None = None  # (copy, from s)
    drop2: int = 0  # every drop2 frames, two consecutive packets of every pilot are lost
    reorder: int = 0  # every reorder frames, a packet is delayed 1.5 frames, behind the next one
    no_decision: bool = False
    mask_control: bool = False  # the control, channel 37, is relayed like a calibrated channel
    params: dict = dataclasses.field(default_factory=dict)

    @property
    def instrument(self):
        return LAYOUTS[self.layout][0]

    @property
    def nodes(self):
        return LAYOUTS[self.layout][1]

    @property
    def per_host(self):
        return LAYOUTS[self.layout][2]


def pilot_node(layout: str, c: int) -> int:
    inst, nodes, _ = LAYOUTS[layout]
    k = pilot_bin(inst, c)
    return next(i for i, f in enumerate(frequency_lists(inst, nodes)) if k in f)


def scenarios() -> dict[str, Scenario]:
    f = 1 / msg.FRAME_SECONDS  # frames per second
    out = []
    for lay in LAYOUTS:
        p18, p29 = pilot_node(lay, 18), pilot_node(lay, 29)
        host29 = p29 // LAYOUTS[lay][2]
        s = lambda name, about, **kw: out.append(Scenario(f"{lay}-{name}", about, lay, **kw))
        s("clean-mc", "multicast, one group per channel, no fault")
        s("clean-uc", "unicast fan-out list, no fault", transport="unicast")
        s("jitter", "5 ms + exponential jitter of mean 10 ms on each side", up=Impair(0.005, 0.010),
          down=Impair(0.005, 0.010))
        s("delay-90", "90 ms + jitter of mean 10 ms on each side", up=Impair(0.090, 0.010), down=Impair(0.090, 0.010))
        s("delay-120", "120 ms + jitter of mean 10 ms on each side", up=Impair(0.120, 0.010),
          down=Impair(0.120, 0.010))
        s("delay-35", "35 ms + jitter of mean 5 ms on each side: median lag near the 2-frame timeout",
          up=Impair(0.035, 0.005), down=Impair(0.035, 0.005))
        s("loss-1", "1% loss on each side, one copy", up=Impair(loss=0.01), down=Impair(loss=0.01))
        s("loss-1-x2", "1% loss on each side, two copies of each packet", copies=2, up=Impair(loss=0.01),
          down=Impair(loss=0.01))
        s("loss-10", "10% loss on each side, one copy", up=Impair(loss=0.1), down=Impair(loss=0.1))
        s("loss-10-x2", "10% loss on each side, two copies", copies=2, up=Impair(loss=0.1), down=Impair(loss=0.1))
        s("host-restart", f"host {host29} (pilot of 29) killed at 20 s, back at 25 s", kill_host=(host29, 20, 5))
        s("net-outage", "every receiver hears nothing from 20 s to 22 s", outage=[(20, 2)])
        s("path-failover", "two copies of each packet; copy 1's path lost from 20 s on", copies=2, path_down=(0, 20))
        s("skew", "frame clocks offset by node (pilot later than its sisters is positive)",
          skew={i: v for i, v in zip(range(0, LAYOUTS[lay][1], max(1, LAYOUTS[lay][1] // 16)),
                                     [0.100, 0.100, 0.180, 0.180, 0.300, 0.300, -0.500, -0.500, -1.2, -1.2,
                                      0.010, 0.010, -0.010, -0.010, 0.030, 0.030])})
        s("frame-jump", f"at 15 s pipeline {p29} sends keep packets 1, 2, 10, 40 and 10^6 frames ahead; at 30 s "
          f"pipeline {p18} falls silent", events={p29: [dict(frame=int(15 * f), action="jump",
                                                             frames=[1, 2, 10, 40, 10**6])],
                                                   p18: [dict(frame=int(30 * f), action="silence")]})
        s("jump-first", f"host {host29} restarted at 20 s; just after, pipeline {p18} sends keep packets 10^6 frames "
          f"ahead for 1 s, so restarted receivers hear them first; at 35 s pipeline {p18} falls silent",
          kill_host=(host29 if host29 != p18 // LAYOUTS[lay][2] else (host29 + 1) % (LAYOUTS[lay][1] // LAYOUTS[lay][2]),
                     19.6, 0.4),
          events={p18: [dict(frame=int(20 * f) + k, action="jump", frames=[10**6]) for k in range(0, 24)]
                  + [dict(frame=int(35 * f), action="silence")]})
        s("late-pilot", f"pipeline {p29}'s detector lags 3 frames from 15 s, 8 frames from 30 s, none from 45 s",
          events={p29: [dict(frame=int(15 * f), action="lag", frames=3), dict(frame=int(30 * f), action="lag", frames=8),
                        dict(frame=int(45 * f), action="lag", frames=0)]})
        s("drop2", "every 50 frames, two consecutive packets of every pilot lost", drop2=50)
        s("drop2-t3", "as drop2, with the timeout at 3 frames, " + (
            "so the gap rule acts first" if msg.QUEUE_DEPTH[LAYOUTS[lay][0]] > 5
            else "and the end of the queue still acts first"), drop2=50, params=dict(timeout=3.0))
        s("reorder", "every 5th packet of every pilot delayed 1.5 frames, behind the next", reorder=5)
        s("no-decision", "the detector does not test one frame in 50 per channel, and a 1 s block every 20 s",
          no_decision=True)
        s("mask-control", "the control masked (mask_control): channel 37 relayed like the others, no fault",
          mask_control=True)
        for ms in (100, 200, 300):
            s(f"stall-{ms}", f"pipeline {p29}'s sender stalls {ms} ms every 5 s, then sends its backlog",
              stalls={p29: [(t, ms / 1e3) for t in range(5, 60, 5)]})
        s("soak", "multicast, 1 ms + jitter of mean 1 ms on each side, 10 minutes", up=Impair(0.001, 0.001),
          down=Impair(0.001, 0.001), seconds=600)
        for x in (2, 4, 8, 16):
            s(f"x{x}", f"frames {x} times faster (load test)", seconds=30, speed=x)
    return {x.name: x for x in out}


# ---------------------------------------------------------------- driver

def _quantiles(xs) -> dict:
    if not len(xs):
        return {}
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return dict(n=len(xs), p50=round(q(0.5), 3), p99=round(q(0.99), 3), p999=round(q(0.999), 3),
                max=round(xs[-1], 3), min=round(xs[0], 3))


class Proc:
    """A child process, with its CPU time sampled while it runs."""

    def __init__(self, args, log):
        self.log = open(log, "a")
        self.p = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT, cwd=ROOT)
        self.cpu = []
        try:
            import psutil
            self.ps = psutil.Process(self.p.pid)
            self.ps.cpu_percent()
        except Exception:
            self.ps = None

    def sample(self):
        if self.ps and self.p.poll() is None:
            try:
                self.cpu.append(self.ps.cpu_percent())
            except Exception:
                pass

    def kill(self):
        """Stop the host: SIGTERM, on which it saves what it measured, then SIGKILL if it has not exited."""
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()


def scenario_params(sc: Scenario) -> dict:
    """The receiver parameters of a scenario: C is the layout's correlation buffer depth unless the scenario sets it."""
    return dataclasses.asdict(msg.check_params(msg.Params(**{"c": msg.QUEUE_DEPTH[sc.instrument], **sc.params})))


def run(sc: Scenario, out_dir: Path) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} is not empty: each run writes into a new directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    params = scenario_params(sc)
    port = 36000 + 100 * random.randrange(200)
    period = msg.FRAME_SECONDS / sc.speed
    t0 = time.monotonic() + 2.0
    t_end = t0 + sc.seconds
    roles = msg.bundle_roles(bundle(sc.instrument), mask_control=sc.mask_control)
    freqs = frequency_lists(sc.instrument, sc.nodes)
    local = [set(msg.local_channels(sc.instrument, roles, x)) for x in freqs]
    fanout = {str(c): [j for j in range(sc.nodes) if c in local[j]] for c in roles.words}
    hosts = [list(range(h, min(h + sc.per_host, sc.nodes))) for h in range(0, sc.nodes, sc.per_host)]

    def host_cfg(h, incarnation):
        cfg = dict(instrument=sc.instrument, params=params, speed=sc.speed, port=port, t0=t0, t_end=t_end,
                   seconds=sc.seconds, transport=sc.transport, copies=sc.copies, fanout=fanout,
                   up=dataclasses.asdict(sc.up), down=dataclasses.asdict(sc.down), outage=sc.outage,
                   path_down=sc.path_down, drop2=sc.drop2, reorder=sc.reorder, no_decision=sc.no_decision,
                   mask_control=sc.mask_control,
                   out=str(out_dir / f"host{h}-{incarnation}.json"),
                   nodes=[dict(name=f"gpu{i}", index=i, freqs=freqs[i], skew=sc.skew.get(i, 0.0),
                               events=sc.events.get(i, []), stalls=sc.stalls.get(i, [])) for i in hosts[h]])
        path = out_dir / f"host{h}-{incarnation}.cfg"
        path.write_text(json.dumps(cfg))
        return Proc([sys.executable, "-m", "pilotproxy.relay.rehearsal", "--host-config", str(path)], out_dir / f"host{h}.log")

    procs = {h: host_cfg(h, 0) for h in range(len(hosts))}
    stopped = []  # the incarnations the parent stopped
    timeline, killed = [], None
    while time.monotonic() < t_end + 30:
        time.sleep(0.25)
        now = time.monotonic() - t0
        if 0 <= now <= sc.seconds:
            for p in procs.values():
                p.sample()
        if sc.kill_host and killed is None and now >= sc.kill_host[1]:
            procs[sc.kill_host[0]].kill()
            stopped.append(procs[sc.kill_host[0]])
            killed = now
            timeline.append(f"{now:.2f} s: host {sc.kill_host[0]} killed")
        if sc.kill_host and killed is not None and killed >= 0 and now >= killed + sc.kill_host[2]:
            old = procs[sc.kill_host[0]]
            procs[sc.kill_host[0]] = host_cfg(sc.kill_host[0], 1)
            procs[sc.kill_host[0]].cpu = old.cpu
            killed = -1
            timeline.append(f"{now:.2f} s: host {sc.kill_host[0]} restarted")
        if all(p.p.poll() is not None for p in procs.values()):
            break
    for p in procs.values():
        try:
            p.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    summary = analyse(sc, out_dir, params, period)
    summary["timeline"] = timeline
    failed = [f"host {h}: exit {p.p.returncode}" for h, p in procs.items() if p.p.returncode != 0]
    if failed:
        summary["complete"] = False
        summary["incomplete"] = failed + summary["incomplete"]
    cpu = [statistics.fmean(p.cpu) for p in procs.values() if p.cpu]
    summary["host_cpu_percent_mean"] = round(statistics.fmean(cpu), 1) if cpu else None
    name = "summary.json" if summary["complete"] else "summary.incomplete.json"
    (out_dir / name).write_text(json.dumps(summary, indent=1))
    return summary


def scheduled_rows(sc: Scenario, period: float) -> int:
    """The sister rows the layout schedules in the window: each pipeline's relayed channels whose pilot it does
    not hold, for every frame of the window."""
    roles = msg.bundle_roles(bundle(sc.instrument), mask_control=sc.mask_control)
    window = int(sc.seconds / period) - 8 - int(WARM / period)
    return sum(len(set(msg.local_channels(sc.instrument, roles, f)) - set(msg.bound_pilots(roles, f))) * window
               for f in frequency_lists(sc.instrument, sc.nodes))


def analyse(sc: Scenario, out_dir: Path, params: dict, period: float) -> dict:
    """Release codes, kept share and bit lag of every (channel, frame) on every sister pipeline, and whether the
    files reconcile: every pipeline of the layout reported, each lag file holds one lag per arrival, the codes sum
    to the rows, and no more rows than the layout schedules."""
    rows, lags, used, incomplete = [], array("f"), array("f"), []
    for path in sorted(out_dir.glob("host*-*.json")):
        part = json.loads(path.read_text())
        rows += part
        for suffix, a, key in ((".lags", lags, "arrived"), (".used", used, "used")):
            data = path.with_suffix(suffix).read_bytes()
            if len(data) != 4 * sum(r[key] for r in part):
                incomplete.append(f"{path.with_suffix(suffix).name}: {len(data) // 4} lags for "
                                  f"{sum(r[key] for r in part)} {key}")
            a.frombytes(data[: len(data) // 4 * 4])
    missing = sorted({f"gpu{i}" for i in range(sc.nodes)} - {r["name"] for r in rows}, key=lambda x: int(x[3:]))
    if missing:
        incomplete.append(f"no report from {', '.join(missing)}")
    add = lambda key: sum(r[key] for r in rows)
    merge = lambda key: sum((Counter(r[key]) for r in rows), Counter())
    total, should = add("total"), add("should")
    codes = merge("codes")
    write_late = [r["write_late_ms"].get("max", 0) for r in rows]
    scheduled = scheduled_rows(sc, period)
    if sum(codes.values()) != total:
        incomplete.append(f"codes sum to {sum(codes.values())}, not the {total} rows")
    if total > scheduled:
        incomplete.append(f"{total} rows observed, more than the {scheduled} scheduled")
    if not total:
        incomplete.append("no sister row observed")
    pairs_should = add("pairs_should")
    timeout_ms = params["timeout"] * period * 1e3
    return dict(complete=not incomplete, incomplete=incomplete, scheduled_rows=scheduled, observed_rows=total,
        unavailable_rows=scheduled - total, pairs_should_keep=pairs_should,
        pairs_intact_share=add("pairs_intact") / pairs_should if pairs_should else None,
        scenario=sc.name, about=sc.about, layout=sc.layout, transport=sc.transport, copies=sc.copies,
        seconds=sc.seconds, speed=sc.speed, mask_control=sc.mask_control, nodes=sc.nodes, params=params,
        frame_ms=round(period * 1e3, 3),
        sister_frames=total, channel_frames=dict(sorted(merge("channels").items(), key=lambda x: int(x[0]))),
        should_keep=should, kept=add("kept"),
        kept_share=add("kept_should") / should if should else None,
        reasons={k: v / total for k, v in sorted(codes.items())} if total else {}, codes=dict(codes),
        bits_arrived=add("arrived") / total if total else None,
        lag_ms=_quantiles(lags), used_lag_ms=_quantiles(used), over_timeout=sum(x > timeout_ms for x in lags) if params["timeout"] else None,
        masked_with_keep_bit_in_time=dict(merge("masked_in_time")),
        kept_without_bit=add("without_bit"), wrong_keep=add("wrong"),
        slow_writes=add("slow_writes"), write_late_ms_max=round(max(write_late, default=0), 3),
        write_call_ms_max=round(max((r["write_call_ms"] for r in rows), default=0), 3),
        refused=dict(merge("refused")), unstarted=add("unstarted"), late_decisions=add("late"),
        alarms=add("alarms"), sent=add("sent"),
        send_dropped=add("send_dropped"), pipelines_reported=len(rows))


def line(s: dict) -> str:
    lag = s["lag_ms"]
    reasons = ", ".join(f"{k} {100 * v:.3f}%" for k, v in s["reasons"].items())
    pairs = s["pairs_intact_share"]
    return (f"{s['scenario']}: {'' if s['complete'] else 'INCOMPLETE (' + '; '.join(s['incomplete']) + ') '}kept "
            f"{100 * (s['kept_share'] or 0):.3f}% of {s['should_keep']} keep frames, "
            f"{'-' if pairs is None else f'{100 * pairs:.3f}'}% of {s['pairs_should_keep']} keep pairs intact "
            f"({s['observed_rows']} of {s['scheduled_rows']} scheduled sister rows observed); lag p50 {lag.get('p50')} p99 {lag.get('p99')} p99.9 "
            f"{lag.get('p999')} max {lag.get('max')} ms; {reasons}; kept without bit {s['kept_without_bit']}, "
            f"wrong keep {s['wrong_keep']}, write late max "
            f"{s['write_late_ms_max']} ms; refused {s['refused']}, {s['unstarted']} of them before the receiver's "
            f"first frame; host CPU {s.get('host_cpu_percent_mean')}%")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", nargs="?")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--seconds", type=float, help="override each scenario's length")
    parser.add_argument("--depth", type=int, help="the correlation buffer depth C "
                        "(default: 4 on the CHIME upgrade, 24 on the Pathfinder)")
    parser.add_argument("--host-config", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.host_config:
        host_main(args.host_config)
        return 0
    known = scenarios()
    if args.list or not args.out:
        for x in known.values():
            print(f"{x.name:20s} {x.about}")
        return 0
    status = False
    for name in args.names or [n for n in known if not n.endswith("soak")]:
        sc = known[name]
        if args.seconds:
            sc.seconds = args.seconds
        if args.depth:
            sc.params = {**sc.params, "c": args.depth}
        s = run(sc, Path(args.out) / name)
        print(line(s), flush=True)
        status = status or not s["complete"]
    return int(status)


if __name__ == "__main__":
    sys.exit(main())
