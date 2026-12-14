"""Simulated GPU pipeline: the pilot's sender, the receiver queue, a network thread and a frame-clocked thread.

The pilot node decides each bound pilot at its channel's fixed word and sends one packet per frame per channel,
carrying the decision of that frame and of the frame before. The packet goes straight from the pilot node to the
sister pipelines: to one UDP multicast group per channel, or, where multicast is not available, to a unicast
fan-out list. The send never blocks; a packet that does not fit the socket buffer is dropped.
"""
from __future__ import annotations

import heapq
import select
import socket
import struct
import threading
import time
from typing import Callable, Sequence

from . import messages as msg
from .receiver import Receiver

IP_MULTICAST_ALL = 49  # Linux: deliver only the groups this socket joined
LOOPBACK = "127.0.0.1"
GROUPS_PER_SOCKET = 20  # Linux net.ipv4.igmp_max_memberships defaults to 20 groups per socket


def receive_sockets(port: int, groups: Sequence[str] = (), interface: str = LOOPBACK) -> list[socket.socket]:
    """Sockets that receive the multicast groups on the port, at most 20 groups each, or one unicast socket."""
    groups = list(groups)
    if not groups:
        return [receive_socket(port, (), interface)]
    return [receive_socket(port, groups[i:i + GROUPS_PER_SOCKET], interface)
            for i in range(0, len(groups), GROUPS_PER_SOCKET)]


def group_sockets(port: int, groups: Sequence[str], interface: str = LOOPBACK) -> list[socket.socket]:
    """Sockets of a multicast pipeline: none when it has no group to join, as in Kotekan's receiver. A unicast
    socket there would hold the port, and the next pipeline on the host could not bind it."""
    groups = list(groups)
    return receive_sockets(port, groups, interface) if groups else []


def receive_socket(port: int, groups: Sequence[str] = (), interface: str = LOOPBACK, bind: str = "0.0.0.0"):
    """A socket that receives the multicast groups given on the port, or unicast when there are none."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    if groups:
        # a unicast port is bound once: a second receiver on it would take part of the packets
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.setsockopt(socket.IPPROTO_IP, IP_MULTICAST_ALL, 0)
        s.bind((bind, port))
        for g in groups:
            s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                         struct.pack("4s4s", socket.inet_aton(g), socket.inet_aton(interface)))
    else:
        s.bind((interface, port))
    return s


def send_socket(interface: str = LOOPBACK, ttl: int = 1):
    """A non-blocking sender. On loopback the TTL is 0 and multicast loops back to this host."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(interface))
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 0 if interface == LOOPBACK else ttl)
    s.setblocking(False)
    return s


def multicast_available(port: int = 0) -> bool:
    """True when a loopback multicast datagram reaches a socket on this host."""
    try:
        rx = receive_socket(port or 34999, [msg.group(14, "239.77.99.0")])
        rx.settimeout(0.5)
        tx = send_socket()
        tx.sendto(b"probe", (msg.group(14, "239.77.99.0"), port or 34999))
        ok = rx.recv(16) == b"probe"
        rx.close()
        tx.close()
        return ok
    except OSError:
        return False


class Pipeline:
    """One GPU pipeline. dest maps each published channel to its addresses: the group, or the fan-out list."""

    def __init__(self, name: str, instrument: int, epoch: int, coarse_freq, roles: msg.Roles, bundle_hash: int,
                 stat: Callable[[int], Sequence[msg.Pair]] | None, rx: list[socket.socket], dest: dict[int, list],
                 *, permanent: frozenset[int] = frozenset(), params: msg.Params = msg.Params(), mode: str = "wait",
                 period: float = msg.FRAME_SECONDS, detector_seconds: float = 0.005, on_release=None,
                 on_alarm=None):
        self.name, self.instrument, self.epoch, self.bundle_hash = name, instrument, epoch, bundle_hash
        self.n_f, self.period, self.det = msg.FRAME_LENGTH[instrument], period, detector_seconds
        self.coarse_freq, self.roles, self.stat = tuple(coarse_freq), roles, stat
        self.receiver = Receiver(instrument, epoch, coarse_freq, roles, bundle_hash, permanent, params, mode, period,
                                 on_release, on_alarm)
        self.bound = msg.bound_pilots(roles, coarse_freq)  # the channels this node publishes, by dtv_stat row
        self.rx, self.tx, self.dest = rx, send_socket(), dest
        self.prev: dict[int, tuple[int, int]] = {}  # (frame, decision) last published per channel
        self.publishing = True
        self.sent = self.dropped = 0
        self.write_seconds = 0.0  # the longest write call
        self.write_late = 0.0  # the latest a write ran after its frame time
        self.stop = threading.Event()

    # pilot side
    def decisions(self, f: int) -> dict[int, int]:
        rows = self.stat(f) if self.bound else ()
        return {c: msg.decide(rows[i], self.roles.words[c]) for c, i in self.bound.items()}

    def publish(self, s: int):
        """The detector's output of frame s: one packet per bound channel, fed locally and sent."""
        if not self.publishing:
            return
        f = s // self.n_f
        for c, d in self.decisions(f).items():
            last = self.prev.get(c)
            prev = last[1] if last and last[0] == f - 1 else msg.NONE
            self.prev[c] = (f, d)
            p = msg.Packet(self.instrument, c, self.epoch, s, self.bundle_hash, d, prev)
            self.receiver.local_feed(p, time.monotonic())
            self.send(c, msg.encode(p))

    def send(self, c: int, raw: bytes):
        for addr in self.dest.get(c, ()):
            try:
                self.tx.sendto(raw, addr)
                self.sent += 1
            except OSError:  # EAGAIN or ENOBUFS: dropped, and the gap rule handles it
                self.dropped += 1

    # receiver side
    def deliver(self, raw: bytes, now: float):
        self.receiver.packet(raw, now)

    def receive(self, timeout: float) -> list[bytes]:
        """Every datagram waiting, after waiting up to timeout for the first."""
        try:
            ready, _, _ = select.select(self.rx, [], [], timeout)
        except (OSError, ValueError):
            self.stop.set()
            return []
        out = []
        for s in ready:
            try:
                while True:
                    out.append(s.recv(256))
            except (BlockingIOError, OSError):
                pass
        return out

    def network_loop(self):
        for s in self.rx:
            s.setblocking(False)
        while not self.stop.is_set():
            for raw in self.receive(0.2):
                self.deliver(raw, time.monotonic())

    def write(self, s: int, t_frame: float):
        now = time.monotonic()
        self.write_late = max(self.write_late, now - t_frame)
        self.receiver.write(s, now)
        self.write_seconds = max(self.write_seconds, time.monotonic() - now)

    def clock_loop(self, t0: float, first: int, frames: int | None = None, t_end: float | None = None,
                   events: dict[int, Callable] | None = None):
        """Write frame first + i at t0 + (i + 1) T_f, publish a detector time later, and run the timeouts.

        The thread sleeps until the next write, publish or frame deadline. Nothing here waits on the network.
        """
        events = events or {}
        i, pending = 0, []
        while not self.stop.is_set():
            t_write = t0 + (i + 1) * self.period
            done = (frames is not None and i >= frames) or (t_end is not None and t_write > t_end)
            wake = [] if done else [t_write]
            if pending:
                wake.append(pending[0][0])
            deadline = self.receiver.next_deadline()
            if deadline != float("inf"):
                wake.append(deadline)
            if not wake or (done and not pending and min(wake) > t_write + 2 * self.period):
                return
            delay = min(wake) - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            now = time.monotonic()
            if not done and now >= t_write:
                if i in events:
                    events[i]()
                s = (first + i) * self.n_f
                self.write(s, t_write)
                if self.bound:
                    heapq.heappush(pending, (t_write + self.det, s))
                i += 1
            while pending and pending[0][0] <= now:
                self.publish(heapq.heappop(pending)[1])
            self.receiver.poll(time.monotonic())

    def start_network(self) -> threading.Thread:
        t = threading.Thread(target=self.network_loop, name=f"{self.name}-net", daemon=True)
        t.start()
        return t

    def close(self):
        self.stop.set()
        for s in self.rx:
            s.close()
        self.tx.close()


def cluster(instrument: int, epoch: int, lists, roles: msg.Roles, bundle_hash: int, stat_of, *, multicast: bool,
            port: int, permanent: frozenset[int] = frozenset(), params: msg.Params = msg.Params(),
            pipeline=Pipeline, names=None, **kwargs) -> list[Pipeline]:
    """Pipelines of the given frequency lists on loopback. Under multicast every pipeline joins the group of each
    local channel it does not publish; otherwise each binds port + its index and the pilot sends to a fan-out list
    of the pipelines that hold bins of the channel."""
    local = [msg.local_channels(instrument, roles, freqs) for freqs in lists]
    bound = [msg.bound_pilots(roles, freqs) for freqs in lists]
    out = []
    for i, freqs in enumerate(lists):
        if multicast:
            rx = group_sockets(port, [msg.group(c) for c in local[i] if c not in bound[i]])
            dest = {c: [(msg.group(c), port)] for c in bound[i]}
        else:
            rx = receive_sockets(port + i)
            dest = {c: [(LOOPBACK, port + j) for j in range(len(lists)) if j != i and c in local[j]] for c in bound[i]}
        name = names[i] if names else f"gpu{i}"
        out.append(pipeline(name, instrument, epoch, freqs, roles, bundle_hash, stat_of(freqs), rx, dest,
                            permanent=permanent, params=params, **kwargs))
    return out


def run(pipes: list[Pipeline], frames: int, first: int = 1000, events: dict[int, dict[int, Callable]] | None = None):
    """Run every pipeline on one capture clock for a number of frames, each with its two threads.

    An exception in any thread (a detector, a release callback) stops every pipeline, and run raises the first
    one once the threads have ended: a run with a failed worker does not return as if it had finished."""
    t0 = time.monotonic() + 0.2
    errors: list[BaseException] = []

    def guard(target, *args):
        def body():
            try:
                target(*args)
            except BaseException as e:
                errors.append(e)
                for q in pipes:
                    q.stop.set()
        return body

    nets = []
    for p in pipes:
        t = threading.Thread(target=guard(p.network_loop), name=f"{p.name}-net", daemon=True)
        t.start()
        nets.append(t)
    clocks = [threading.Thread(target=guard(p.clock_loop, t0, first, frames, None, (events or {}).get(i)),
                               daemon=True) for i, p in enumerate(pipes)]
    for t in clocks:
        t.start()
    for t in clocks:
        t.join()
    for p in pipes:
        p.close()
    for t in nets:
        t.join(timeout=1)
    if errors:
        raise errors[0]
