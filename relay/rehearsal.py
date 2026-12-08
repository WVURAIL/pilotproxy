"""Offline rehearsal of the relay: separate processes for the brokers and the pipelines, at the real frame rate.

    python3 -m relay.rehearsal --list
    python3 -m relay.rehearsal OUT_DIR SCENARIO [SCENARIO ...] [--seconds S]

Each broker is relay/broker.py run as on a VM. Each host process runs pipelines of relay/node.py, the reference
receiver: no Kotekan stage implements the relay yet. Every pipeline has its own capture clock on the
cluster-wide frame grid, offset by its skew, and publishes its pilots' pairs a detector time after each frame
completes. Every process shares the host's monotonic clock, so a decision's delivery is timed from its send on
the pilot node to its store on each sister node. Faults are injected in the pipelines (delay, jitter and loss
on each direction, a pilot that lags, a far-future frame number) and by the parent (a host or a broker killed
and restarted).

Each scenario writes OUT_DIR/SCENARIO/summary.json and the brokers' logs, and the run prints one line per
scenario.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from array import array
from collections import Counter
from pathlib import Path

from . import messages as msg
from .node import Node

EPOCH, START = 1_700_000_000_000_000_000, 1000
HASH = 0x5245_4845_4152_5345
PILOT_OFFSET = 0.309441  # MHz, the ATSC pilot above its channel's lower edge
RELAYED = range(14, 37)
DECIDED = (msg.VALID, msg.UNTESTED, msg.NO_DECISION)  # codes resolved from a decision
REPO = Path(__file__).resolve().parent


def pilot_bin(instrument: int, c: int) -> int:
    nu = 470 + 6 * (c - 14) + PILOT_OFFSET
    w = msg.BIN_WIDTH[instrument]
    return round(nu / w) if instrument == msg.PATHFINDER else round((800 - nu) / w)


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


def pair(c: int, frame: int) -> msg.Pair:
    """The detector's pair for channel c in frame `frame`: about 75% keep, deterministic, so a receiver's code can be
    checked against it."""
    n = (frame * 2_654_435_761 + c * 40_503) % (1 << 22)
    return n, 1 << 20


def expected_reject(c: int, frame: int) -> bool:
    return msg.keep(*pair(c, frame), word(c)) != 1


def stat_of(freqs, roles):
    rows = {k: c for c, k in roles.pilots.items() if k in set(freqs)}
    other = (2**63, 1)
    return lambda frame: [pair(rows[k], frame) if k in rows else other for k in freqs]


@dataclasses.dataclass
class Impair:
    delay: float = 0.0  # s, one way
    jitter: float = 0.0  # s, mean of an exponential added to the delay
    loss: float = 0.0


class RehearsalNode(Node):
    """Node with impaired links and timestamps of what the rehearsal measures."""

    def setup(self, up: Impair, down: Impair, rng: random.Random):
        self.up, self.down, self.irng = up, down, rng
        self.sends: dict[tuple[int, int], float] = {}
        self.arrivals: dict[tuple[int, int], tuple[float, bool]] = {}
        self.released: dict[int, float] = {}
        self._remote, self._batch_s = False, 0
        self.store = _TimedStore(self)

    def _delay(self, imp: Impair) -> float | None:
        if imp.loss and self.irng.random() < imp.loss:
            return None
        return imp.delay + (self.irng.expovariate(1 / imp.jitter) if imp.jitter else 0.0)

    def _send(self, raw: bytes):
        if raw[3] == msg.DECISION:
            s, c = int.from_bytes(raw[16:24], "big"), int.from_bytes(raw[28:30], "big")
            self.sends.setdefault((c, s), time.monotonic())
        loop = asyncio.get_running_loop()
        for addr in self.brokers:
            delay = self._delay(self.up)
            if delay is None:
                continue
            if delay <= 0:
                self.transport.sendto(raw, addr)
            else:
                loop.call_later(delay, self.transport.sendto, raw, addr)

    def datagram_received(self, data, addr):
        delay = self._delay(self.down)
        if delay is None:
            return
        if delay <= 0:
            super().datagram_received(data, addr)
        else:
            asyncio.get_running_loop().call_later(delay, super().datagram_received, data, addr)

    def _accept_decision(self, d: msg.Decision):
        self._remote, self._batch_s = d.node != self.node, d.s
        try:
            super()._accept_decision(d)
        finally:
            self._remote = False

    def _release(self):
        n = len(self.frames_out)
        super()._release()
        now = time.monotonic()
        for s, _ in self.frames_out[n:]:
            self.released[s] = now


class _TimedStore(dict):
    def __init__(self, node: RehearsalNode):
        super().__init__()
        self.node = node

    def __setitem__(self, key, value):
        if self.node._remote:
            self.node.arrivals.setdefault(key, (time.monotonic(), key[1] < self.node._batch_s))
        super().__setitem__(key, value)


# ---------------------------------------------------------------- host process

async def run_host(cfg: dict) -> None:
    loop = asyncio.get_running_loop()
    inst = cfg["instrument"]
    roles = msg.bundle_roles(bundle(inst))
    params = msg.Params(**cfg["params"])
    period = msg.FRAME_SECONDS / cfg["speed"]
    det = min(0.005, 0.1 * period)
    brokers = [("127.0.0.1", p) for p in cfg["broker_ports"]]
    nodes = []
    for spec in cfg["nodes"]:
        freqs = tuple(spec["freqs"])
        node = RehearsalNode(spec["name"], inst, EPOCH, msg.FRAME_LENGTH[inst], freqs, roles, HASH, brokers,
                             stat_of(freqs, roles), relay_id=1, params=params, seed=None, detector_seconds=det)
        node.setup(Impair(**cfg["up"]), Impair(**cfg["down"]), random.Random())
        node.spec = spec
        await loop.create_datagram_endpoint(lambda node=node: node, local_addr=("127.0.0.1", 0))
        nodes.append(node)
    t0, t_end = cfg["t0"], cfg["t_end"]

    async def clock(node: RehearsalNode):
        spec, n_f = node.spec, node.n_f
        skew = spec.get("skew", 0.0)
        events = {e["frame"]: e for e in spec.get("events", [])}
        lag = 0.0
        i = max(0, int((time.monotonic() - t0 - skew) / period))  # a restarted node resumes on the grid
        while True:
            t = t0 + skew + (i + 1) * period
            if t > t_end:
                break
            await asyncio.sleep(max(0.0, t - time.monotonic()))
            s = (START + i) * n_f
            node.tick(s)
            e = events.get(i)
            if e and e["action"] == "lag":
                lag = e["frames"] * period
            elif e and e["action"] == "jump":
                for c in msg.channels_of(node.published):
                    for j in e["frames"]:
                        node._send(msg.encode(msg.Decision(inst, EPOCH, s + j * n_f, n_f, c, 1, HASH, node.relayed,
                                                           node.node, node.session, 0, ((0, 0),))))
            elif e and e["action"] == "silence":
                node.publishing = False
            loop.call_at(loop.time() + det + lag, node.publish, s)
            i += 1

    await asyncio.gather(*(clock(n) for n in nodes))
    await asyncio.sleep(period * (params.d + 2))
    out, sends = [], []
    for node in nodes:
        sends += [[c, s, t] for (c, s), t in node.sends.items()]
        out.append(dict(
            name=node.name, node=node.node, incarnation=cfg["incarnation"], published=msg.channels_of(node.published),
            local=node.local, skew=node.spec.get("skew", 0.0),
            completed={str(s): t for s, t in node.completed_at.items()},
            released={str(s): t for s, t in node.released.items()},
            arrivals=[[c, s, t, r] for (c, s), (t, r) in node.arrivals.items()],
            codes=[[c, s, code] for (c, s), code in node.resolved.items()],
            frames_out=len(node.frames_out), events=Counter(e[0] for e in node.events), alarms=[list(map(str, a))
                                                                                              for a in node.alarms]))
        node.transport.close()
    Path(cfg["out"]).write_text(json.dumps(out))
    Path(cfg["out"]).with_suffix(".sends").write_text(json.dumps(sends))


def host_main(path: str) -> None:
    cfg = json.loads(Path(path).read_text())
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    asyncio.run(run_host(cfg))


# ---------------------------------------------------------------- scenarios

@dataclasses.dataclass
class Scenario:
    name: str
    about: str
    instrument: int = msg.PATHFINDER
    nodes: int = 16
    per_host: int = 2
    brokers: int = 2
    seconds: float = 60.0
    speed: float = 1.0
    up: Impair = dataclasses.field(default_factory=Impair)
    down: Impair = dataclasses.field(default_factory=Impair)
    skew: dict = dataclasses.field(default_factory=dict)  # node index -> s
    events: dict = dataclasses.field(default_factory=dict)  # node index -> [event]
    kill_host: tuple | None = None  # (host, at s, down for s)
    kill_broker: tuple | None = None  # (broker, at s, down for s, or None to leave it down)
    params: dict = dataclasses.field(default_factory=dict)


def _pilot_node(sc: Scenario, c: int) -> int:
    k = pilot_bin(sc.instrument, c)
    return next(i for i, f in enumerate(frequency_lists(sc.instrument, sc.nodes)) if k in f)


def scenarios() -> dict[str, Scenario]:
    pf, ch = msg.PATHFINDER, msg.CHIME_UPGRADE
    f = 1 / msg.FRAME_SECONDS  # frames per second
    p18 = _pilot_node(Scenario("", "", pf), 18)
    p29 = _pilot_node(Scenario("", "", pf), 29)
    jump = next(i for i in range(int(22 * f), 10**6) if (START + i) % msg.Params().r_ref == 0)  # a refresh frame
    t_jump = (jump + 1) * msg.FRAME_SECONDS
    out = [
        Scenario("pf-clean-1", "Pathfinder, 16 pipelines, one broker, no fault", brokers=1),
        Scenario("pf-clean-2", "Pathfinder, 16 pipelines, two brokers (dual publish), no fault"),
        Scenario("pf-jitter", "two brokers; each direction 5 ms + exponential jitter of mean 10 ms",
                 up=Impair(0.005, 0.010), down=Impair(0.005, 0.010)),
        Scenario("pf-delay-90", "two brokers; each direction 90 ms + exponential jitter of mean 10 ms",
                 up=Impair(0.090, 0.010), down=Impair(0.090, 0.010)),
        Scenario("pf-delay-120", "two brokers; each direction 120 ms + exponential jitter of mean 10 ms, median lag "
                 "at the deadline", up=Impair(0.120, 0.010), down=Impair(0.120, 0.010)),
        Scenario("pf-loss-1-1b", "one broker; 1% loss each direction", brokers=1, up=Impair(loss=0.01),
                 down=Impair(loss=0.01)),
        Scenario("pf-loss-1-2b", "two brokers; 1% loss each direction", up=Impair(loss=0.01), down=Impair(loss=0.01)),
        Scenario("pf-loss-10-1b", "one broker; 10% loss each direction", brokers=1, up=Impair(loss=0.1),
                 down=Impair(loss=0.1)),
        Scenario("pf-loss-10-2b", "two brokers; 10% loss each direction", up=Impair(loss=0.1),
                 down=Impair(loss=0.1)),
        Scenario("pf-host-restart", f"two brokers; the host of pipelines 2 and 3 killed at 20 s, back at 25 s",
                 kill_host=(1, 20, 5)),
        Scenario("pf-broker-restart", "one broker, killed at 20 s and restarted at 22 s", brokers=1,
                 kill_broker=(0, 20, 2)),
        Scenario("pf-broker-failover", "two brokers; the primary killed at 20 s and left down",
                 kill_broker=(0, 20, None)),
        Scenario("pf-skew", "two brokers; capture clocks offset by node (pilot later than its sisters is positive)",
                 skew={0: 0.100, 1: 0.100, 2: 0.180, 3: 0.180, 4: 0.300, 5: 0.300, 6: -0.500, 7: -0.500,
                       8: -1.2, 9: -1.2}),
        Scenario("pf-frame-jump", f"two brokers; at 15 s pipeline {p29} sends DECISIONs 10, 40 and 10^6 frames "
                 f"ahead, with d_rho = 0; at 30 s pipeline {p18} falls silent",
                 events={p29: [dict(frame=int(15 * f), action="jump", frames=[10, 40, 10**6])],
                         p18: [dict(frame=int(30 * f), action="silence")]}),
        Scenario("pf-jump-first", f"one broker restarted between two registration refreshes; the first DECISION it "
                 f"hears, from pipeline {p29} at frame {jump}, is 10^6 frames ahead; at 35 s pipeline {p18} falls "
                 "silent", brokers=1, kill_broker=(0, t_jump - 0.9, 0.4),
                 events={p29: [dict(frame=jump, action="jump", frames=[10**6])],
                         p18: [dict(frame=int(35 * f), action="silence")]}),
        Scenario("pf-late-pilot", f"two brokers; pipeline {p29}'s detector lags 3 frames from 15 s, 8 frames from "
                 f"30 s, none from 45 s",
                 events={p29: [dict(frame=int(15 * f), action="lag", frames=3),
                               dict(frame=int(30 * f), action="lag", frames=8),
                               dict(frame=int(45 * f), action="lag", frames=0)]}),
        Scenario("chime-64", "CHIME upgrade: 64 pipelines of 16 strided bins (1024 freq IDs), two brokers",
                 instrument=ch, nodes=64, per_host=4, seconds=120),
        Scenario("pf-soak", "Pathfinder, two brokers, 1 ms + jitter of mean 1 ms, 10 minutes",
                 up=Impair(0.001, 0.001), down=Impair(0.001, 0.001), seconds=600),
    ]
    for x in (2, 4, 8, 16):
        out.append(Scenario(f"chime-64-x{x}", f"CHIME upgrade 64 pipelines, one broker, frames {x} times faster "
                            "(broker load test)", instrument=ch, nodes=64, per_host=4, brokers=1, seconds=30,
                            speed=x))
    return {s.name: s for s in out}


# ---------------------------------------------------------------- driver

def _quantiles(xs) -> dict:
    if not len(xs):
        return {}
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return dict(n=len(xs), median=xs[len(xs) // 2], p99=q(0.99), p999=q(0.999), max=xs[-1], mean=statistics.fmean(xs))


class Proc:
    """A child process, with its CPU time and memory sampled while it runs."""

    def __init__(self, args, log):
        self.log = open(log, "a")
        self.p = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT, cwd=REPO.parent)
        self.cpu, self.rss = [], []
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
                self.rss.append(self.ps.memory_info().rss / 2**20)
            except Exception:
                pass

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()


def run(sc: Scenario, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    params = dataclasses.asdict(msg.check_params(msg.Params(**sc.params)))
    ports = [31000 + 10 * i + random.randrange(10) for i in range(sc.brokers)]
    period = msg.FRAME_SECONDS / sc.speed
    py = sys.executable
    broker_args = lambda b: [py, str(REPO / "broker.py"), "--host", "127.0.0.1", "--port", str(ports[b]), "--relay-id",
                             str(b + 1), "--epoch", str(EPOCH), "--report-seconds", "5"] + (
        ["--primary"] if b == 0 else []) + [a for k, v in sc.params.items() for a in (f"--{k.replace('_', '-')}", str(v))]
    brokers = [Proc(broker_args(b), out_dir / f"broker{b + 1}.log") for b in range(sc.brokers)]
    time.sleep(0.5)
    t0 = time.monotonic() + 2.0
    t_end = t0 + sc.seconds
    freqs = frequency_lists(sc.instrument, sc.nodes)
    hosts = [list(range(h, min(h + sc.per_host, sc.nodes))) for h in range(0, sc.nodes, sc.per_host)]

    def host_cfg(h, incarnation):
        cfg = dict(instrument=sc.instrument, params=params, speed=sc.speed, broker_ports=ports, t0=t0, t_end=t_end,
                   up=dataclasses.asdict(sc.up), down=dataclasses.asdict(sc.down), incarnation=incarnation,
                   out=str(out_dir / f"host{h}-{incarnation}.json"),
                   nodes=[dict(name=f"gpu{i}", freqs=freqs[i], skew=sc.skew.get(i, 0.0), events=sc.events.get(i, []))
                          for i in hosts[h]])
        path = out_dir / f"host{h}-{incarnation}.cfg.json"
        path.write_text(json.dumps(cfg))
        return Proc([py, "-m", "relay.rehearsal", "--host-config", str(path)], out_dir / f"host{h}.log")

    procs = {h: host_cfg(h, 0) for h in range(len(hosts))}
    timeline = []
    killed_host = killed_broker = None
    while time.monotonic() < t_end + period * (params["d"] + 4):
        time.sleep(0.25)
        now = time.monotonic() - t0
        for p in brokers + list(procs.values()):
            if 0 <= now <= sc.seconds:
                p.sample()
        if sc.kill_host and killed_host is None and now >= sc.kill_host[1]:
            procs[sc.kill_host[0]].kill()
            killed_host = now
            timeline.append(f"{now:.2f} s: host {sc.kill_host[0]} killed")
        if sc.kill_host and killed_host is not None and killed_host >= 0 and now >= killed_host + sc.kill_host[2]:
            procs[sc.kill_host[0]] = host_cfg(sc.kill_host[0], 1)
            killed_host = -1
            timeline.append(f"{now:.2f} s: host {sc.kill_host[0]} restarted")
        if sc.kill_broker and killed_broker is None and now >= sc.kill_broker[1]:
            brokers[sc.kill_broker[0]].kill()
            killed_broker = now
            timeline.append(f"{now:.2f} s: broker {sc.kill_broker[0] + 1} killed")
        if (sc.kill_broker and sc.kill_broker[2] is not None and killed_broker is not None and killed_broker >= 0
                and now >= killed_broker + sc.kill_broker[2]):
            old = brokers[sc.kill_broker[0]]
            brokers[sc.kill_broker[0]] = Proc(broker_args(sc.kill_broker[0]), out_dir / f"broker{sc.kill_broker[0] + 1}.log")
            brokers[sc.kill_broker[0]].cpu, brokers[sc.kill_broker[0]].rss = old.cpu, old.rss
            killed_broker = -1
            timeline.append(f"{now:.2f} s: broker {sc.kill_broker[0] + 1} restarted")
        if all(p.p.poll() is not None for p in procs.values()):
            break
    for p in procs.values():
        p.p.wait(timeout=60)
    time.sleep(5.5)  # one more broker status line
    for b in brokers:
        b.p.send_signal(signal.SIGINT)
        try:
            b.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            b.kill()
    summary = analyse(sc, out_dir, params, period, t0)
    summary["timeline"] = timeline
    summary["broker_resources"] = [dict(cpu_percent=_quantiles(b.cpu), rss_mib=_quantiles(b.rss)) for b in brokers]
    summary["broker_status"] = [_last_status(out_dir / f"broker{b + 1}.log") for b in range(sc.brokers)]
    summary["host_cpu_percent_mean"] = statistics.fmean(statistics.fmean(p.cpu) for p in procs.values() if p.cpu) \
        if any(p.cpu for p in procs.values()) else None
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _last_status(log: Path) -> dict | None:
    last = None
    for line in log.read_text().splitlines():
        i = line.find("{")
        if i >= 0:
            try:
                last = json.loads(line[i:])
            except ValueError:
                pass
    alarms = [line.split("WARNING ", 1)[1] for line in log.read_text().splitlines() if "WARNING" in line]
    return dict(status=last, warnings=Counter(a if "expired" not in a else "registration expired" for a in alarms))


def analyse(sc: Scenario, out_dir: Path, params: dict, period: float, t0: float) -> dict:
    """Delivery, latency and codes of every (channel, frame) on every sister node of the channel's pilot."""
    files = [p for p in sorted(out_dir.glob("host*-*.json")) if not p.name.endswith(".cfg.json")]
    pilot = {c: f"gpu{_pilot_node(sc, c)}" for c in RELAYED}
    skew = {f"gpu{i}": sc.skew.get(i, 0.0) for i in range(sc.nodes)}
    sends = {}
    for path in files:
        for c, s, t in json.loads(path.with_suffix(".sends").read_text()):
            sends.setdefault((c, s), t)
    n_f = msg.FRAME_LENGTH[sc.instrument]
    warm = START + int(3 / period)  # receivers wait up to R_ref for the publishers' REGISTER
    last = START + int(sc.seconds / period) - params["d"] - 3
    deadline5 = 5 * period
    codes, lat, lag, lag_by_skew, missed_safe, wrong, late_arrivals = Counter(), array("d"), array("d"), {}, 0, 0, 0
    writer_hold, frames_short, events, alarms, decided_by_skew = array("d"), 0, Counter(), Counter(), {}
    for path in files:
        for n in json.loads(path.read_text()):
            events.update(n["events"])
            alarms.update(a[0] for a in n["alarms"])
            arr = {(c, s): t for c, s, t, _ in n["arrivals"]}
            comp = {int(s): t for s, t in n["completed"].items()}
            rel = {int(s): t for s, t in n["released"].items()}
            writer_hold.extend(rel[s] - comp[s] for s in rel if s in comp and warm * n_f <= s <= last * n_f)
            frames_short += len(comp) - n["frames_out"] > params["d"] + 3
            for c, s, code in n["codes"]:
                if c not in pilot or pilot[c] == n["name"] or not warm <= s // n_f <= last:
                    continue
                base = code & 0x0F
                codes[base] += 1
                sk = round(skew[pilot[c]] - n["skew"], 3)
                by_skew = decided_by_skew.setdefault(sk, [0, 0])
                by_skew[0] += base in DECIDED
                by_skew[1] += 1
                if base not in (msg.VALID, msg.NOT_RELAYED) and not code & msg.REJECT_BIT:
                    missed_safe += 1  # a frame with no tested decision kept at k_Pi = 0
                if base == msg.VALID and bool(code & msg.REJECT_BIT) != expected_reject(c, s // n_f):
                    wrong += 1
                if (c, s) in arr and (c, s) in sends:
                    t = arr[(c, s)]
                    lat.append(t - sends[(c, s)])
                    if s in comp:
                        x = t - comp[s]
                        lag.append(x)
                        lag_by_skew.setdefault(sk, []).append((x, base in DECIDED))
                        late_arrivals += x > params["d"] * period
    total = sum(codes.values())
    decided = sum(codes[k] for k in DECIDED)
    ms = lambda d: {k: (round(v * 1e3, 2) if k not in ("n",) else v) for k, v in d.items()}
    return dict(
        scenario=sc.name, about=sc.about, seconds=sc.seconds, speed=sc.speed, nodes=sc.nodes, brokers=sc.brokers,
        params=params, frame_ms=round(period * 1e3, 3), sister_frames=total,
        delivery_fraction=decided / total if total else None,
        codes={_code_name(k): v for k, v in sorted(codes.items())},
        kept_without_decision=missed_safe, wrong_keep_bit=wrong,
        latency_send_to_store_ms=ms(_quantiles(lat)),
        lag_after_sister_completion_ms=ms(_quantiles(lag)),
        over_5_frames=sum(x > deadline5 for x in lag), over_d_frames=late_arrivals,
        over_frames={str(k): sum(x > k * period for x in lag) for k in (1, 2, 3, 4, 5, 6)},
        lag_by_skew_ms={str(k): dict(ms(_quantiles([x for x, _ in v])), decided=sum(d for _, d in v) / len(v))
                        for k, v in sorted(lag_by_skew.items())},
        delivery_by_skew={str(k): dict(frames=v[1], decided=v[0] / v[1]) for k, v in sorted(decided_by_skew.items())},
        writer_hold_ms=ms(_quantiles(writer_hold)), writers_behind=frames_short,
        receiver_events=events, receiver_alarms=alarms)


def _code_name(code: int) -> str:
    return {v: k for k, v in vars(msg).items() if k.isupper() and isinstance(v, int) and k in (
        "NOT_RELAYED", "VALID", "UNTESTED", "PILOT_ABSENT", "ID_MISMATCH", "RELAY_MISSING", "MASKED",
        "NO_DECISION")}.get(code, str(code))


def line(s: dict) -> str:
    lag, lat = s["lag_after_sister_completion_ms"], s["latency_send_to_store_ms"]
    res = s["broker_resources"][0]
    return (f"{s['scenario']}: delivered {100 * (s['delivery_fraction'] or 0):.4f}% of {s['sister_frames']}; "
            f"latency med {lat.get('median')} p99 {lat.get('p99')} p99.9 {lat.get('p999')} max {lat.get('max')} ms; "
            f"lag max {lag.get('max')} ms, {s['over_5_frames']} over 5 frames; codes {s['codes']}; "
            f"kept without decision {s['kept_without_decision']}, wrong {s['wrong_keep_bit']}; broker CPU mean "
            f"{res['cpu_percent'].get('mean', 0):.1f}% max {res['cpu_percent'].get('max', 0):.1f}%, RSS max "
            f"{res['rss_mib'].get('max', 0):.1f} MiB")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", nargs="?")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--seconds", type=float, help="override each scenario's length")
    parser.add_argument("--host-config", help=argparse.SUPPRESS)
    parser.add_argument("--reanalyse", action="store_true", help="recompute summary.json from a finished run's files")
    args = parser.parse_args(argv)
    if args.host_config:
        host_main(args.host_config)
        return 0
    known = scenarios()
    if args.list or not args.out:
        for s in known.values():
            print(f"{s.name:20s} {s.about}")
        return 0
    for name in args.names or list(known):
        sc = known[name]
        if args.reanalyse:
            d = Path(args.out) / name
            old = json.loads((d / "summary.json").read_text())
            new = analyse(sc, d, old["params"], msg.FRAME_SECONDS / sc.speed, 0.0)
            old.update(new)
            (d / "summary.json").write_text(json.dumps(old, indent=1))
            print(line(old), flush=True)
            continue
        if args.seconds:
            sc.seconds = args.seconds
        print(line(run(sc, Path(args.out) / name)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
