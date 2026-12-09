"""Time PilotProxy_Compute_FineStatV3_U64 of one kernel core at the CHIME geometry, for an A/B comparison of cores.

The method is v3_timing.py of the L40S run (RFIM/Datasets/v3-time-upgrade-gpu1-2026-11-22), with the same seeds,
inputs and forms:
  stat/n1        one channel, one FineStatV3 call per frame
  seq_stat/n16   16 handles, 16 sequential FineStatV3 calls per frame, the stage path
  batch_stat/n16 one batch handle of 16 channels, one call per frame
Core 4.2.0 is called with the frame-power output, as on the L40S; core 5.0.0 and later have none.

idle:  after one warm-up call per form, REPEATS measurements of 50 frames per form, order rotated (as v3_timing.py),
       then PERCALL single calls per form, each timed with a device synchronize, in groups of 50, order rotated.
paced: seq_stat/n16 launched once per 41.94 ms frame for DURATION_S seconds (as v3_timing.py).
Every raw time is kept. A digest of the fine powers and statistic of one seq_stat/n16 call checks that the cores
compute the same thing.

usage: core_timing.py idle  LIB OUT.json REPEATS PERCALL
       core_timing.py paced LIB OUT.json DURATION_S
PYTHONPATH must hold the src/ tree that LIB was built from.
"""
import hashlib
import inspect
import json
import platform
import sys
import time

import cupy as cp
import numpy as np
import pilot_proxy
from pilot_proxy.kernel import PilotProxyKernel

MODE, LIB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
K, STREAMS, WINDOWS, TERMS, FINE_BINS = 128, 2048, 128, 3, 256
ROWS = STREAMS * WINDOWS
N_FRAMES = 50
FRAME_MS = WINDOWS * K * 2.56 / 1000.0              # 41.94304 ms at the CHIME sample rate

k = PilotProxyKernel(LIB)
if not k.supports_fine_stat_v3():
    raise SystemExit(f"{LIB} has no PilotProxy_Compute_FineStatV3_U64")
HAS_POWERS = "powers_ptr" in inspect.signature(k.compute_fine_stat_v3_u64).parameters
rng = np.random.default_rng(20261018)
weights = [rng.integers(0, 256, size=(TERMS, K), dtype=np.uint8).astype(np.int8) for _ in range(16)]
cp.random.seed(20261018)
d_in = cp.random.randint(0, 256, size=(16, ROWS, K), dtype=cp.int32).astype(cp.uint8).view(cp.int8)
seq = [k.create_raw(ROWS, d_in[i].data.ptr) for i in range(16)]
batch = k.create_raw_batch(ROWS, 16, d_in.data.ptr)
fine = cp.zeros((16, TERMS, FINE_BINS), dtype=cp.uint64)
stat = cp.zeros((16, 2), dtype=cp.uint64)
power = cp.zeros((16, TERMS), dtype=cp.uint64)
cp.cuda.Device().synchronize()


def call(h, i, w):
    extra = (int(power[i].data.ptr),) if HAS_POWERS else ()
    k.compute_fine_stat_v3_u64(h, weights[w].ctypes.data, int(fine[i].data.ptr), int(stat[i].data.ptr), *extra)


def stat_n1():
    call(seq[0], 0, 0)


def seq_stat_n16():
    for i in range(16):
        call(seq[i], i, i)


def batch_stat_n16():
    call(batch, 0, 0)


def summary(v):
    a = np.asarray(v)
    return dict(n=int(a.size), median_ms=float(np.median(a)), p16_ms=float(np.percentile(a, 16)),
                p84_ms=float(np.percentile(a, 84)), p99_ms=float(np.percentile(a, 99)), max_ms=float(a.max()),
                share_of_frame=float(np.median(a)) / FRAME_MS)


FORMS = {"stat/n1": stat_n1, "seq_stat/n16": seq_stat_n16, "batch_stat/n16": batch_stat_n16}
version = k.version
meta = dict(lib=LIB, src=pilot_proxy.__file__, core=f"{version.major}.{version.minor}.{version.patch}",
            frame_powers_out=HAS_POWERS, gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            host=platform.node(), streams=STREAMS, k=K, frame_ms=FRAME_MS, decision="fine_decision_v3",
            entry="PilotProxy_Compute_FineStatV3_U64", t_start=time.time())

if MODE == "idle":
    repeats, percall = int(sys.argv[4]), int(sys.argv[5])
    for f in FORMS.values():
        f()
    cp.cuda.Device().synchronize()
    names = list(FORMS)
    means = {name: [] for name in FORMS}
    for r in range(repeats):
        for name in names[r % len(names):] + names[:r % len(names)]:
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            for _ in range(N_FRAMES):
                FORMS[name]()
            cp.cuda.Device().synchronize()
            means[name].append((time.perf_counter() - t0) / N_FRAMES * 1e3)
    single = {name: [] for name in FORMS}
    for r in range(percall // N_FRAMES):
        for name in names[r % len(names):] + names[:r % len(names)]:
            for _ in range(N_FRAMES):
                cp.cuda.Device().synchronize()
                t0 = time.perf_counter()
                FORMS[name]()
                cp.cuda.Device().synchronize()
                single[name].append((time.perf_counter() - t0) * 1e3)
    out = dict(meta, mode="idle", frames_per_measurement=N_FRAMES, repeats=repeats, percall=percall,
               forms={n: dict(mean_of_50=summary(means[n]), per_call=summary(single[n])) for n in FORMS},
               raw=dict(mean_of_50=means, per_call=single))
elif MODE == "paced":
    duration = float(sys.argv[4])
    seq_stat_n16()
    cp.cuda.Device().synchronize()
    times, late = [], 0
    t_next = time.perf_counter()
    t_end = t_next + duration
    while t_next < t_end:
        now = time.perf_counter()
        if now < t_next:
            time.sleep(t_next - now)
        t0 = time.perf_counter()
        seq_stat_n16()
        cp.cuda.Device().synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
        t_next += FRAME_MS / 1e3
        if time.perf_counter() > t_next:
            late += 1
    out = dict(meta, mode="paced", form="seq_stat/n16", late_frames=late, **summary(times),
               max_share_of_frame=float(max(times)) / FRAME_MS, raw=dict(paced=times))
else:
    raise SystemExit("mode must be idle or paced")
if k.last_error():
    raise SystemExit(k.last_error())

seq_stat_n16()
cp.cuda.Device().synchronize()
out["digest"] = dict(fine_sha256=hashlib.sha256(fine.get().tobytes()).hexdigest(),
                     stat_sha256=hashlib.sha256(stat.get().tobytes()).hexdigest(),
                     stat_ch0=[int(x) for x in stat[0].get()])
out["t_end"] = time.time()
for h in seq + [batch]:
    k.destroy(h)
print(json.dumps({key: v for key, v in out.items() if key not in ("lib", "raw")}, indent=1))
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
