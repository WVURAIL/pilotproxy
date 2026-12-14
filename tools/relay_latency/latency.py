"""One-way latency of the relay's 32-byte packet on one host: the C sender and receivers, and the same loop in
Python, so the transport and the Python overhead can be told apart.

    cc -O2 -o OUT/udp_latency tools/relay_latency/udp_latency.c
    python tools/relay_latency/latency.py OUT         # every case, C then Python; prints one line per case

Cases: one packet per 41.94304 ms frame to 15 receivers (a Pathfinder pilot and its sisters), by multicast and by
a unicast fan-out list; 23 packets back to back each frame (every relayed channel at once); and a burst of
packets with no pause (multicast, 15 receivers). Each receiver is its own process blocked in recv().
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import socket
import struct
import subprocess
import sys
import time
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pilot_proxy.relay import node as nd  # noqa: E402

GROUP = "239.77.0.29"
PERIOD_NS = 41_943_040
CASES = [  # name, receivers, packets, per period, period ns, unicast
    ("periodic-multicast", 15, 1500, 1, PERIOD_NS, False),
    ("periodic-unicast", 15, 1500, 1, PERIOD_NS, True),
    ("frame-of-23-multicast", 15, 23 * 600, 23, PERIOD_NS, False),
    ("burst-multicast", 15, 20000, 1, 0, False),
]


def quantiles(ns: array) -> dict:
    xs = sorted(x / 1e3 for x in ns)  # us
    if not xs:
        return {}
    q = lambda p: round(xs[min(len(xs) - 1, int(p * len(xs)))], 1)
    return dict(n=len(xs), p50=q(0.5), p99=q(0.99), p999=q(0.999), max=round(xs[-1], 1))


def read(prefix: str, receivers: int) -> array:
    out = array("q")
    for i in range(receivers):
        path = f"{prefix}.{i}"
        if os.path.exists(path):
            with open(path, "rb") as f:
                out.frombytes(f.read())
            os.unlink(path)
    return out


def run_c(binary: str, out: Path, name, r, n, per, period, unicast, port) -> dict:
    prefix = str(out / f"c-{name}")
    args = [binary, "-r", str(r), "-n", str(n), "-b", str(per), "-i", str(period), "-p", str(port), "-o", prefix]
    res = subprocess.run(args + (["-u"] if unicast else []), capture_output=True, text=True, timeout=600)
    lat = read(prefix, r)
    return dict(impl="C", case=name, sender=res.stdout.strip(), expected=n * r, latency_us=quantiles(lat))


def py_receiver(i, unicast, port, n, prefix, ready):
    s = nd.receive_socket(port + 1 + i) if unicast else nd.receive_socket(port, [GROUP])
    s.settimeout(2.0)
    lat = array("q")
    ready.release()
    while len(lat) < n:
        try:
            raw = s.recv(64)
        except socket.timeout:
            break
        t = time.monotonic_ns()
        if len(raw) == 32:
            lat.append(t - struct.unpack_from("<q", raw, 24)[0])
    with open(f"{prefix}.{i}", "wb") as f:
        lat.tofile(f)


def run_py(out: Path, name, r, n, per, period, unicast, port) -> dict:
    prefix = str(out / f"py-{name}")
    ready = mp.Semaphore(0)
    procs = [mp.Process(target=py_receiver, args=(i, unicast, port, n, prefix, ready)) for i in range(r)]
    for p in procs:
        p.start()
    for _ in procs:
        ready.acquire()
    time.sleep(0.1)
    tx = nd.send_socket()
    dest = [("127.0.0.1", port + 1 + i) for i in range(r)] if unicast else [(GROUP, port)]
    pkt = bytearray(b"MR\x03\x02\x1d\x03" + bytes(26))
    sent = dropped = 0
    t_next = time.monotonic_ns()
    seq = 0
    while seq < n:
        if period:
            t_next += period
            delay = (t_next - time.monotonic_ns()) / 1e9
            if delay > 0:
                time.sleep(delay)
        for _ in range(per):
            if seq >= n:
                break
            struct.pack_into("<q", pkt, 16, seq)
            for addr in dest:
                struct.pack_into("<q", pkt, 24, time.monotonic_ns())
                try:
                    tx.sendto(pkt, addr)
                    sent += 1
                except OSError:
                    dropped += 1
            seq += 1
    for p in procs:
        p.join()
    return dict(impl="Python", case=name, sender=f"sent {sent} dropped {dropped}", expected=n * r,
                latency_us=quantiles(read(prefix, r)))


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    binary = str(out / "udp_latency")
    subprocess.run(["cc", "-O2", "-o", binary, str(Path(__file__).with_name("udp_latency.c"))], check=True)
    results = []
    for k, (name, r, n, per, period, unicast) in enumerate(CASES):
        for impl in ("C", "Python"):
            port = 37000 + 100 * k + (50 if impl == "Python" else 0)
            res = (run_c(binary, out, name, r, n, per, period, unicast, port) if impl == "C"
                   else run_py(out, name, r, n, per, period, unicast, port))
            print(json.dumps(res), flush=True)
            results.append(res)
    (out / "latency.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
