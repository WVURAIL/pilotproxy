"""Cross-check of run_ab.sh with the cores alternated call by call in one process.

The laptop GPU throttles (SW thermal slowdown) while the blocks run, so a block's times depend on when it ran.
Here both cores' kernel.py wrappers and libraries are loaded in one process and every frame alternates
A (core 4.2.0), B (core 6.0.0), so both see the same thermal state. Inputs, seeds, forms and the 4.2.0 frame-power
output are those of core_timing.py.

idle:  FRAMES frames per core and form, back to back, A and B alternating frame by frame (forms in turn)
paced: seq_stat/n16 once per 41.94 ms frame for DURATION_S seconds, A on even frames and B on odd ones,
       so each core runs once every two frames (83.9 ms)

usage: interleaved.py idle  TREE_A TREE_B OUT.json FRAMES
       interleaved.py paced TREE_A TREE_B OUT.json DURATION_S
TREE_* are pilotproxy worktrees with cuda/libpilotproxy.so built.
"""
import importlib
import inspect
import json
import sys
import time
import types

import cupy as cp
import numpy as np

MODE, TREE_A, TREE_B, OUT, ARG = sys.argv[1:6]
K, STREAMS, WINDOWS, TERMS, FINE_BINS = 128, 2048, 128, 3, 256
ROWS = STREAMS * WINDOWS
FRAME_MS = WINDOWS * K * 2.56 / 1000.0


def load_kernel(tag, tree):
    pkg = types.ModuleType(tag)                    # kernel.py imports only .paths; skip the package __init__
    pkg.__path__ = [f"{tree}/src/pilot_proxy"]
    sys.modules[tag] = pkg
    return importlib.import_module(f"{tag}.kernel").PilotProxyKernel(f"{tree}/cuda/libpilotproxy.so")


rng = np.random.default_rng(20261018)
weights = [rng.integers(0, 256, size=(TERMS, K), dtype=np.uint8).astype(np.int8) for _ in range(16)]
cp.random.seed(20261018)
d_in = cp.random.randint(0, 256, size=(16, ROWS, K), dtype=cp.int32).astype(cp.uint8).view(cp.int8)


class Core:
    def __init__(self, tag, tree):
        self.k = load_kernel(tag, tree)
        v = self.k.version
        self.name = f"{v.major}.{v.minor}.{v.patch}"
        self.has_powers = "powers_ptr" in inspect.signature(self.k.compute_fine_stat_v3_u64).parameters
        self.seq = [self.k.create_raw(ROWS, d_in[i].data.ptr) for i in range(16)]
        self.batch = self.k.create_raw_batch(ROWS, 16, d_in.data.ptr)
        self.fine = cp.zeros((16, TERMS, FINE_BINS), dtype=cp.uint64)
        self.stat = cp.zeros((16, 2), dtype=cp.uint64)
        self.power = cp.zeros((16, TERMS), dtype=cp.uint64)

    def call(self, h, i, w):
        extra = (int(self.power[i].data.ptr),) if self.has_powers else ()
        self.k.compute_fine_stat_v3_u64(h, weights[w].ctypes.data, int(self.fine[i].data.ptr),
                                        int(self.stat[i].data.ptr), *extra)

    def forms(self):
        return {"stat/n1": lambda: self.call(self.seq[0], 0, 0),
                "seq_stat/n16": lambda: [self.call(self.seq[i], i, i) for i in range(16)],
                "batch_stat/n16": lambda: self.call(self.batch, 0, 0)}


cores = [Core("pp_a", TREE_A), Core("pp_b", TREE_B)]
names = [c.name for c in cores]
forms = [c.forms() for c in cores]
cp.cuda.Device().synchronize()


def timed(f):
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    f()
    cp.cuda.Device().synchronize()
    return (time.perf_counter() - t0) * 1e3


def summary(v):
    a = np.asarray(v)
    return dict(n=int(a.size), median_ms=float(np.median(a)), p99_ms=float(np.percentile(a, 99)),
                max_ms=float(a.max()))


for fs in forms:
    for f in fs.values():
        f()
cp.cuda.Device().synchronize()
if MODE == "idle":
    frames = int(ARG)
    raw = {n: {form: [] for form in forms[0]} for n in names}
    for form in forms[0]:
        for j in range(2 * frames):
            c = j % 2
            raw[names[c]][form].append(timed(forms[c][form]))
    res = {form: {n: summary(raw[n][form]) for n in names} for form in forms[0]}
elif MODE == "paced":
    duration = float(ARG)
    raw = {n: {"paced seq_stat/n16": []} for n in names}
    late = {n: 0 for n in names}
    t_next = time.perf_counter()
    t_end = t_next + duration
    j = 0
    while t_next < t_end:
        now = time.perf_counter()
        if now < t_next:
            time.sleep(t_next - now)
        c = j % 2
        raw[names[c]]["paced seq_stat/n16"].append(timed(forms[c]["seq_stat/n16"]))
        t_next += FRAME_MS / 1e3
        if time.perf_counter() > t_next:
            late[names[c]] += 1
        j += 1
    res = {"paced seq_stat/n16": {n: dict(summary(raw[n]["paced seq_stat/n16"]), late_frames=late[n])
                                  for n in names}}
else:
    raise SystemExit("mode must be idle or paced")
for c in cores:
    if c.k.last_error():
        raise SystemExit(c.k.last_error())
for form, r in res.items():
    r["ratio"] = {s: r[names[1]][s] / r[names[0]][s] for s in ("median_ms", "p99_ms", "max_ms")}
out = dict(mode=MODE, cores=names, gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), arg=ARG,
           order="A,B alternating frame by frame", results=res, raw=raw)
print(json.dumps(res, indent=1))
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
