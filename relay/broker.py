"""UDP broker of the DTV mask relay, one process per VM (guide Section 4.1)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time

try:
    from . import messages as msg
except ImportError:  # run as a script on the VM
    import messages as msg

log = logging.getLogger("dtv-relay-broker")
CLOCK_RATE = 1.01  # the capture clock counts 1% fast, so a VM clock that runs slow locks no publisher out


class Registration:
    def __init__(self, reg: msg.Register, addr, raw: bytes, s_now: int):
        self.reg, self.addr, self.raw, self.refreshed = reg, addr, raw, s_now
        self.local = msg.channel_mask(c for k in reg.coarse_freq for c in msg.bin_channels(reg.instrument, k))
        self.last_heard = s_now
        self.last_batch_end: dict[int, int] = {}


class Broker(asyncio.DatagramProtocol):
    def __init__(self, relay_id: int, primary: bool, params: msg.Params | None = None, epoch: int | None = None,
                 clock=time.monotonic):
        self.params = msg.check_params(params or msg.Params())
        self.relay_id, self.primary = relay_id, primary
        self.silent_frames, self.expiry_frames = self.params.a, self.params.r_exp
        self.regs: dict[int, Registration] = {}
        self.retired: set[tuple[int, int]] = set()  # (node, session) replaced by a newer session of the node
        self.conflicts: dict[int, tuple[int, ...]] = {}  # channels that more than one node publishes, and the nodes
        self.s = None  # relay clock S, the largest accepted s of the current epoch (guide Section 3.3)
        self.n_f = None
        self.epoch = epoch  # --epoch, or else the epoch of the first message
        self.clock = clock  # seconds, the broker's own monotonic clock
        self.s_time = None  # the clock when S last moved
        self.counter = 0
        self.absent_sent: dict[int, int] = {}
        self.s_start = None  # the first relay clock value
        self.unpublished = 0  # relayed channels no live registration publishes, once every node has refreshed
        # epoch: refused at check 2; ahead: a DECISION refused beyond the capture clock
        self.stats = dict(decision=0, forwarded=0, register=0, absent=0, refused=0, epoch=0, ahead=0)
        self.alarms: list[str] = []
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def _alarm(self, text: str, *args):
        """Log an alarm each time it is raised, and keep each distinct alarm once, so the list stays bounded."""
        line = text % args
        if line not in self.alarms:
            self.alarms.append(line)
        log.warning(text, *args)

    def _frames(self, s_a: int, s_b: int) -> int:
        return (s_a - s_b) // self.n_f

    def _elapsed(self, now: float) -> float:
        """Frames of the capture clock since S last moved: the broker's monotonic clock over T_f.

        A DECISION may run F + D frames past S and these. A receiver's store horizon runs F frames past its own
        capture clock, and S runs up to D - 1 frames behind capture while the publisher that leads it is late.
        Counting from S rather than from a fixed start keeps the VM clock's drift to one stall, and a publisher
        that resumes after every one was silent is still accepted.
        """
        return (now - self.s_time) * CLOCK_RATE / msg.FRAME_SECONDS

    def datagram_received(self, data, addr):
        message = msg.decode(data)
        if message is None:
            self.stats["refused"] += 1
            if len(data) >= msg.HEADER.size and data[3] == msg.REGISTER:
                self._alarm("malformed REGISTER from %s refused", addr)  # guide Section 3.4, check 1
            return
        if not self._same_epoch(message):
            self.stats["refused"] += 1
            if isinstance(message, msg.Register):
                self._alarm("REGISTER of node %08x for epoch %d and N_f %d refused", message.node, message.epoch,
                            message.n_f)  # check 2
            return
        if isinstance(message, msg.Register):
            self._register(message, addr, data)
        elif isinstance(message, msg.Decision):
            self._decision(message, data)

    def _same_epoch(self, m) -> bool:
        """Keep the epoch given with --epoch, or else that of the first message, and refuse any other until the
        broker restarts.

        An F-engine resync restarts every node and relay instance (guide Section 3.8), so a later epoch is a
        misconfigured node or a stale process, and following it would cut off the whole cluster. The period is
        the instrument's frame length, so a node with another one cannot set it either.
        """
        if self.n_f is None and self.epoch in (None, m.epoch) and m.n_f == msg.FRAME_LENGTH[m.instrument]:
            self.epoch, self.n_f = m.epoch, m.n_f
        if m.epoch == self.epoch and m.n_f == self.n_f:
            return True
        self.stats["epoch"] += 1
        return False

    def _register(self, reg: msg.Register, addr, raw: bytes):
        self.stats["register"] += 1
        if (reg.node, reg.session) in self.retired:
            # a retired session never returns (guide Section 3.4): two pipelines share the ID, or this one was delayed
            self.stats["refused"] += 1
            self._alarm("node ID %08x registers retired session %08x", reg.node, reg.session)
            return
        inputs = {(r.reg.relayed, r.reg.bundle_hash) for r in self.regs.values() if r.reg.node != reg.node}
        if inputs and (reg.relayed, reg.bundle_hash) not in inputs:
            self._alarm("node %08x registers relayed set %08x and bundle hash %016x, others carry %s", reg.node,
                        reg.relayed, reg.bundle_hash, [f"{r:08x} {h:016x}" for r, h in sorted(inputs)])
        old = self.regs.get(reg.node)
        if old and old.reg.session == reg.session and old.reg.coarse_freq != reg.coarse_freq:
            self._alarm("node ID %08x registered twice with different frequency lists", reg.node)
        if old and old.reg.session != reg.session:
            self.retired.add((reg.node, old.reg.session))
        new = Registration(reg, addr, raw, self.s or 0)
        if old and old.reg.session == reg.session:
            new.last_batch_end = old.last_batch_end  # a refresh keeps s_from, the frame after the last batch
        self.regs[reg.node] = new
        self._check_claims()
        if reg.published:
            # every receiver needs the publisher's registration to bind its channels
            for other in self.regs.values():
                if other.reg.node != reg.node:
                    self.transport.sendto(raw, other.addr)
        if not old or old.reg.published != reg.published or old.reg.session != reg.session:
            # a new receiver hears every publisher at once instead of after a refresh
            for other in self.regs.values():
                if other.reg.published and other.reg.node != reg.node:
                    self.transport.sendto(other.raw, addr)

    def _decision(self, d: msg.Decision, raw: bytes):
        self.stats["decision"] += 1
        sender = self.regs.get(d.node)
        if (sender is None or sender.reg.session != d.session or not (sender.reg.published >> (d.channel - 14) & 1)
                or d.s % self.n_f):  # check 6, the frame boundary
            self.stats["refused"] += 1
            return
        now = self.clock()
        if self.s is not None and self._frames(d.s, self.s) > self.params.future + self.params.d + self._elapsed(now):
            # beyond the capture clock: one far-future s would otherwise stop S, ABSENT and expiry. The first
            # decision is not bounded
            self.stats["refused"] += 1
            self.stats["ahead"] += 1
            return
        if self.s is None:
            # registrations heard before the first decision start the relay clock with it
            self.s_start = d.s
            for reg in self.regs.values():
                reg.refreshed = reg.last_heard = d.s
        if self.s is None or d.s > self.s:
            self.s = sender.last_heard = d.s  # the sender is heard before the tick counts silence
            self.s_time = now
            self._tick()
        sender.last_heard = self.s
        if d.channel in self.conflicts:
            # Neither claimant is preferred. The broker refuses the decision and forwards it, so each receiver
            # refuses it too and the frames resolve ID_MISMATCH, as under multicast (guide Section 3.8). It still
            # moves S, so that the registrations expire and the conflict clears when every channel is in conflict.
            self.stats["refused"] += 1
        else:
            sender.last_batch_end[d.channel] = max(sender.last_batch_end.get(d.channel, 0), d.s + d.m * d.n_f)
            self.absent_sent.pop(d.node, None)
        self._forward(d, raw)

    def _forward(self, d: msg.Decision, raw: bytes):
        """Pass the DECISION on verbatim to every other node that holds bins of its channel."""
        bit = 1 << (d.channel - 14)
        for reg in self.regs.values():
            if reg.local & bit and reg.reg.node != d.node:
                self.transport.sendto(raw, reg.addr)
                self.stats["forwarded"] += 1

    def _tick(self):
        self._check_published()
        for node, reg in list(self.regs.items()):
            if self._frames(self.s, reg.refreshed) > self.expiry_frames:
                log.warning("registration of node %08x expired", node)
                del self.regs[node]
        self._check_claims()  # an expiry can end a conflict
        if not self.primary:
            return
        for node, reg in self.regs.items():
            if reg.reg.published and self._frames(self.s, reg.last_heard) >= self.silent_frames:
                last = self.absent_sent.get(node)
                if last is None or self._frames(self.s, last) >= self.params.m:
                    # ABSENT repeats every M frames of S while the silence lasts (guide Section 3.5)
                    self.absent_sent[node] = self.s
                    self._send_absent(reg)

    def _check_claims(self):
        """Alarm while registrations from more than one node publish a channel (guide Section 3.8).

        Only registrations with the same relayed set and bundle hash conflict: a receiver refuses the others at
        check 3. Such a channel has no current publisher. Its decisions move S and count as hearing their
        sender, but move no s_from, and no ABSENT is sent for the channel. The conflict ends when one
        registration expires or is replaced.
        """
        conflicts = {}
        for c in range(msg.FIRST_CHANNEL, msg.CONTROL_CHANNEL + 1):
            claims: dict[tuple[int, int], list[int]] = {}
            for n, r in self.regs.items():
                if r.reg.published >> (c - 14) & 1:
                    claims.setdefault((r.reg.relayed, r.reg.bundle_hash), []).append(n)
            nodes = tuple(sorted(n for same in claims.values() if len(same) > 1 for n in same))
            if nodes:
                conflicts[c] = nodes
                if self.conflicts.get(c) != nodes:
                    self._alarm("channel %d is published by nodes %s", c, " ".join(f"{n:08x}" for n in nodes))
        for c in sorted(set(self.conflicts) - set(conflicts)):
            log.warning("channel %d has one publisher again", c)
        self.conflicts = conflicts

    def _check_published(self):
        """Alarm on a relayed channel that no live registration publishes, such as one whose pilot no node holds.

        Only an alarm: the receivers code its frames from what arrives, and the remedy is a new bundle or P.
        """
        if self._frames(self.s, self.s_start) < self.expiry_frames:
            return  # until every live node has refreshed its registration
        relayed = published = 0
        for reg in self.regs.values():
            relayed |= reg.reg.relayed
            published |= reg.reg.published
        unpublished = relayed & ~published
        if unpublished != self.unpublished:
            if unpublished:
                self._alarm("relayed channels %s have no publisher", msg.channels_of(unpublished))
            self.unpublished = unpublished

    def _send_absent(self, reg: Registration):
        for channel in msg.channels_of(reg.reg.published):
            if channel in self.conflicts:
                continue  # the channel has no current publisher, so no silence of it is counted
            self.counter = (self.counter + 1) % 2**32
            s_from = reg.last_batch_end.get(channel, self.s)
            raw = msg.encode(msg.Absent(reg.reg.instrument, reg.reg.epoch, s_from, reg.reg.n_f, channel,
                                        reg.reg.node, reg.reg.session, self.relay_id, self.counter))
            bit = 1 << (channel - 14)
            for other in self.regs.values():
                if other.local & bit and other.reg.node != reg.reg.node:
                    self.transport.sendto(raw, other.addr)
            self.stats["absent"] += 1


async def serve(host: str, port: int, relay_id: int, primary: bool, report_seconds: float,
                params: msg.Params | None = None, epoch: int | None = None):
    loop = asyncio.get_running_loop()
    transport, broker = await loop.create_datagram_endpoint(lambda: Broker(relay_id, primary, params, epoch),
                                                            local_addr=(host, port))
    try:
        while True:
            await asyncio.sleep(report_seconds)
            log.info(json.dumps(dict(time=time.time(), registrations=len(broker.regs), s=broker.s,
                                     unpublished=msg.channels_of(broker.unpublished), **broker.stats)))
    finally:
        transport.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="the VM's address on the closed X-engine network")
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--relay-id", type=int, required=True)
    parser.add_argument("--primary", action="store_true", help="only the primary sends ABSENT")
    parser.add_argument("--report-seconds", type=float, default=10.0)
    parser.add_argument("--epoch", type=int, help="the F-engine epoch, GPS ns of FPGA sequence 0, as the nodes read "
                        "it; by default the epoch of the first message")
    msg.add_param_arguments(parser)
    args = parser.parse_args()
    try:
        params = msg.params_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve(args.host, args.port, args.relay_id, args.primary, args.report_seconds, params, args.epoch))


if __name__ == "__main__":
    main()
