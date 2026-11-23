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


class Registration:
    def __init__(self, reg: msg.Register, addr, raw: bytes, s_now: int):
        self.reg, self.addr, self.raw, self.refreshed = reg, addr, raw, s_now
        self.local = msg.channel_mask(c for k in reg.coarse_freq for c in msg.bin_channels(reg.instrument, k))
        self.last_heard = s_now
        self.last_batch_end: dict[int, int] = {}


class Broker(asyncio.DatagramProtocol):
    def __init__(self, relay_id: int, primary: bool, silent_frames: int = 3, expiry_frames: int = 72):
        self.relay_id, self.primary = relay_id, primary
        self.silent_frames, self.expiry_frames = silent_frames, expiry_frames
        self.regs: dict[int, Registration] = {}
        self.s = None  # relay clock S, the largest accepted s of the current epoch (guide Section 3.3)
        self.n_f = None
        self.epoch = None
        self.counter = 0
        self.absent_sent: dict[int, int] = {}
        self.s_start = None  # the first relay clock value
        self.unpublished = 0  # relayed channels no live registration publishes, once every node has refreshed
        self.stats = dict(decision=0, forwarded=0, register=0, absent=0, refused=0)
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def _frames(self, s_a: int, s_b: int) -> int:
        return (s_a - s_b) // self.n_f

    def datagram_received(self, data, addr):
        message = msg.decode(data)
        if message is None:
            self.stats["refused"] += 1
            return
        if not self._same_epoch(message):
            self.stats["refused"] += 1
            return
        if isinstance(message, msg.Register):
            self._register(message, addr, data)
        elif isinstance(message, msg.Decision):
            self._decision(message, data)

    def _same_epoch(self, m) -> bool:
        """Follow the epoch: a later one, as after an F-engine resync, restarts the relay clock.

        S is defined per epoch, so the clock, the frame period and the registrations of the old epoch end with it.
        A message of an earlier epoch, or of another period in this one, is refused.
        """
        if self.epoch is None or m.epoch > self.epoch:
            if self.epoch is not None:
                log.warning("epoch %d replaces %d: the relay clock restarts", m.epoch, self.epoch)
            self.epoch, self.n_f, self.s, self.s_start = m.epoch, m.n_f, None, None
            self.regs.clear()
            self.absent_sent.clear()
            self.unpublished = 0
            return True
        return m.epoch == self.epoch and m.n_f == self.n_f

    def _register(self, reg: msg.Register, addr, raw: bytes):
        self.stats["register"] += 1
        hashes = {r.reg.bundle_hash for r in self.regs.values() if r.reg.node != reg.node}
        if hashes and reg.bundle_hash not in hashes:
            log.warning("node %08x registers bundle hash %016x, others carry %s", reg.node, reg.bundle_hash,
                        [f"{h:016x}" for h in hashes])
        old = self.regs.get(reg.node)
        if old and old.reg.session == reg.session and old.reg.coarse_freq != reg.coarse_freq:
            log.warning("node ID %08x registered twice with different frequency lists", reg.node)
        self.regs[reg.node] = Registration(reg, addr, raw, self.s or 0)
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
        if sender is None or sender.reg.session != d.session or not (sender.reg.published >> (d.channel - 14) & 1):
            self.stats["refused"] += 1
            return
        if self.s is None:
            # registrations heard before the first decision start the relay clock with it
            self.s_start = d.s
            for reg in self.regs.values():
                reg.refreshed = reg.last_heard = d.s
        if self.s is None or d.s > self.s:
            self.s = d.s
            self._tick()
        sender.last_heard = self.s
        sender.last_batch_end[d.channel] = max(sender.last_batch_end.get(d.channel, 0), d.s + d.m * d.n_f)
        self.absent_sent.pop(d.node, None)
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
                continue
            if not self.primary or not reg.reg.published:
                continue
            if self._frames(self.s, reg.last_heard) >= self.silent_frames:
                last = self.absent_sent.get(node)
                if last is None or self._frames(self.s, last) >= 1:
                    self.absent_sent[node] = self.s
                    self._send_absent(reg)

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
                log.warning("relayed channels %s have no publisher", msg.channels_of(unpublished))
            self.unpublished = unpublished

    def _send_absent(self, reg: Registration):
        for channel in msg.channels_of(reg.reg.published):
            self.counter = (self.counter + 1) % 2**32
            s_from = reg.last_batch_end.get(channel, self.s)
            raw = msg.encode(msg.Absent(reg.reg.instrument, reg.reg.epoch, s_from, reg.reg.n_f, channel,
                                        reg.reg.node, reg.reg.session, self.relay_id, self.counter))
            bit = 1 << (channel - 14)
            for other in self.regs.values():
                if other.local & bit and other.reg.node != reg.reg.node:
                    self.transport.sendto(raw, other.addr)
            self.stats["absent"] += 1


async def serve(host: str, port: int, relay_id: int, primary: bool, report_seconds: float):
    loop = asyncio.get_running_loop()
    transport, broker = await loop.create_datagram_endpoint(lambda: Broker(relay_id, primary), local_addr=(host, port))
    try:
        while True:
            await asyncio.sleep(report_seconds)
            log.info(json.dumps(dict(time=time.time(), registrations=len(broker.regs), s=broker.s,
                                     unpublished=msg.channels_of(broker.unpublished), **broker.stats)))
    finally:
        transport.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--relay-id", type=int, required=True)
    parser.add_argument("--primary", action="store_true", help="only the primary sends ABSENT")
    parser.add_argument("--report-seconds", type=float, default=10.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve(args.host, args.port, args.relay_id, args.primary, args.report_seconds))


if __name__ == "__main__":
    main()
