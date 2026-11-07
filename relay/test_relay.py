"""Relay prototype on one machine: four Pathfinder pipelines, real frame timing over loopback UDP."""
import asyncio

import numpy as np
import pytest

from relay import messages as msg
from relay.broker import Broker
from relay.node import FRAME_SECONDS, Node, run_cluster

EPOCH, N_F, START = 1_700_000_000_000_000_000, 8192, 1000
PILOT_BINS = {18: 2531, 24: 2715, 29: 2869}  # pilot coarse_freq of the bound channels
RELAYED = msg.channel_mask(PILOT_BINS)
HASH = 0x1234_5678_9ABC_DEF0
PIPELINES = 4


def detector(c):
    return lambda frame: ((frame * 7 + c) % 5 == 0, not (c == 24 and frame % 11 == 0))


async def start_brokers(n):
    loop = asyncio.get_running_loop()
    out = []
    for i in range(n):
        transport, broker = await loop.create_datagram_endpoint(lambda i=i: Broker(i + 1, primary=i == 0),
                                                                local_addr=("127.0.0.1", 0))
        out.append((transport, broker))
    return out


def make_nodes(addrs, loss=0.0, bundle_hash=None):
    nodes = []
    for p in range(PIPELINES):
        freqs = tuple(k for k in range(2048, 4096) if k % PIPELINES == p)
        pilots = {c: detector(c) for c, k in PILOT_BINS.items() if k % PIPELINES == p}
        nodes.append(Node(f"gpu{p}", msg.PATHFINDER, EPOCH, N_F, freqs, RELAYED,
                          bundle_hash if (bundle_hash and p == 0) else HASH, addrs, pilots, loss=loss, seed=p + 1))
    return nodes


def run(frames, brokers=1, loss=0.0, events=None, bundle_hash=None):
    async def main():
        started = await start_brokers(brokers)
        addrs = [t.get_extra_info("sockname") for t, _ in started]
        nodes = make_nodes(addrs, loss, bundle_hash)
        bound = {i: (lambda fn=fn: fn(nodes, started)) for i, fn in (events or {}).items()}
        await run_cluster(nodes, frames, events=bound, start_frame=START)
        for t, _ in started:
            t.close()
        return nodes, [b for _, b in started]
    return asyncio.run(main())


def expected(c, s):
    reject, valid = detector(c)(s // N_F)
    return (msg.VALID | (msg.REJECT_BIT if reject else 0)) if valid else msg.DETECTOR_INVALID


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
    lag = np.concatenate([n.lag for n in nodes])
    print(f"lag p50 {1e3 * np.median(lag):.2f} ms, p99 {1e3 * np.quantile(lag, 0.99):.2f} ms")
    assert np.quantile(lag, 0.99) < FRAME_SECONDS


def test_one_lost_message_is_recovered():
    nodes, _ = run(120, loss=0.1)
    total = good = 0
    for node in nodes:
        assert len(node.frames_out) == 120
        for c, s, code in codes(node, first=3):
            total += 1
            if code & 0x0F in (msg.VALID, msg.DETECTOR_INVALID):
                assert code == expected(c, s)
                good += 1
            else:
                # three frames of silence at 10% loss can also read as an absent pilot
                assert code in (msg.RELAY_MISSING, msg.PILOT_ABSENT)
    assert good / total > 0.95


def test_silent_pilot_is_reported_absent_and_never_holds_the_writer():
    owner = PILOT_BINS[18] % PIPELINES
    nodes, brokers = run(90, events={40: lambda nodes, _: setattr(nodes[owner], "publishing", False)})
    assert brokers[0].stats["absent"] > 0
    for node in nodes:
        assert len(node.frames_out) == 90
        late = [code for c, s, code in codes(node, first=45, channels={18, 24})]
        assert late and all(code in (msg.PILOT_ABSENT, msg.RELAY_MISSING) for code in late)
        assert all(code == expected(c, s) for c, s, code in codes(node, first=3, channels={29}))


def test_wrong_bundle_is_refused():
    nodes, _ = run(40, bundle_hash=0xBAD)
    assert all(code == msg.ID_MISMATCH for _, _, code in codes(nodes[0], first=3))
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
