"""Readers of the run records, and the pilot decisions and even-odd pair skips the analysis tools share.

Input formats
-------------
Pairs (dtv_stat). Either Kotekan's dtv_stat HDF5 files (Pathfinder recv files, one-frame, several-frame or
combined; read with pilotproxy's pilot_proxy.run_files, which must be importable), or an .npz with
    seq          int64 [T]        FPGA sequence of the first sample of each frame
    coarse_freq  int   [F]        freq IDs of the columns
    stat         uint64 [T, F, 2] [n_peak, d_rho] per frame and freq
A CHIME rawFileWrite reader does not exist yet; convert CHIME files to the .npz.

N2 files (hdf5N2Write, CHORD or CHIME layout): /index_map/freq (centre, MHz), /fpga_start_tick and
/frame_length_fpga_ticks per time, /frac_dtv_mask_enabled [f, t], and valid_fpga_count, pl_fpga_count,
rfi_only_fpga_count [f, t] at the root (CHORD) or under /flags (CHIME). N2Accumulate keeps the DTV-skipped
ticks out of n_rfi_only_fpga_ticks, so per bin
    dtv ticks = frame_length - valid - pl - rfi_only.
Power for the spectrograms is the median autocorrelation over the good inputs (/flags or /flags/flags > 0),
from /vis and /index_map/prod.

Receiver records (.npz, one per pipeline): what DtvRelayReceiver releases (Receiver::Release: frame, codes,
t_write), with the per-bin row it writes and the arrival of each bit:
    name         str
    coarse_freq  int [F]             the pipeline's freq IDs
    seq          int64 [T]           FPGA sequence of each released frame
    codes        uint8 [T, F]        decision_frame row: code in bits 0-3, reject bit 0x80
    channels     int [C]             Receiver::local(), the relayed channels with local bins
    t_write      float64 [T]         monotonic s of the frame's write
    t_arrival    float64 [T, C]      monotonic s of the first packet carrying a decision for the frame, NaN if none
DtvRelayReceiver writes this record when `record_dir` is set (WVURAIL/kotekan dtv-sender), one file per `record_frames` frames.

Metrics (.csv, optional), one Prometheus sample per row: time_ns, metric, freq_id, reason, value (empty labels
blank).
"""
from __future__ import annotations

import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from relay import messages as msg

INSTRUMENTS = {"pathfinder": msg.PATHFINDER, "chime": msg.CHIME_UPGRADE}
UNTESTED_D = np.uint64(2**64 - 1)


def expand(paths) -> list[str]:
    out = []
    for p in paths:
        out += sorted(glob.glob(p, recursive=True)) if glob.has_magic(p) else [p]
    return out


# ---------------------------------------------------------------- bundle

def bundle_words(pilot_profiles: dict, mask_control: bool = False) -> dict[int, tuple[int, int]]:
    """{pilot freq ID: (channel, word)} of every pilot the gate decides: the relayed channels, and the control with
    mask_control, at the word N2 applies."""
    roles = msg.bundle_roles(pilot_profiles)
    out = {roles.pilots[c]: (c, w) for c, w in roles.words.items()}
    if mask_control and msg.CONTROL_CHANNEL in roles.pilots:
        cal = next(r["fine_calibration"] for r in pilot_profiles["profiles"]
                   if int(r["physical_channel"]) == msg.CONTROL_CHANNEL)
        out[roles.pilots[msg.CONTROL_CHANNEL]] = (msg.CONTROL_CHANNEL,
                                                  int(cal.get("power_limit_multiplier_q16", cal["cfar_multiplier_q16"])))
    return out


def read_bundle(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- pairs

def flags(stat: np.ndarray, word: int) -> np.ndarray:
    """True where the gate rejects a frame: untested, d_rho = 0, or n_peak 2^16 > word d_rho (pilotproxy_v3_keep).

    Exact: floats decide the rows clear of the boundary, and the rows near it are compared as integers.
    """
    stat = np.asarray(stat, dtype=np.uint64)
    n, d = stat[..., 0], stat[..., 1]
    lhs, rhs = n.astype(np.float64) * 65536.0, float(word) * d.astype(np.float64)
    out = lhs > rhs
    for i in np.flatnonzero(np.abs(lhs - rhs) <= 1e-9 * np.maximum(lhs, rhs)):
        out.flat[i] = int(n.flat[i]) * 65536 > word * int(d.flat[i])
    return out | (d == 0) | ((n == 0) & (d == UNTESTED_D))


def ratio(stat: np.ndarray) -> np.ndarray:
    """n_peak / d_rho, NaN for an untested row or d_rho = 0."""
    stat = np.asarray(stat, dtype=np.uint64)
    n, d = stat[..., 0].astype(np.float64), stat[..., 1]
    bad = (d == 0) | ((stat[..., 0] == 0) & (d == UNTESTED_D))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bad, np.nan, n / d.astype(np.float64))


def load_pairs(paths, n_f: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{freq ID: (seq [T], stat [T, 2])} in time order, each frame once."""
    parts = defaultdict(list)
    for path in expand(paths):
        if path.endswith(".npz"):
            z = np.load(path)
            chunks = [(z["seq"].astype(np.int64), z["coarse_freq"], z["stat"])]
        else:
            from pilot_proxy.run_files import iter_windows
            chunks = [(int(a["fpga_seq_num"]) + n_f * np.arange(d.shape[0], dtype=np.int64), a["coarse_freq"], d)
                      for a, d in iter_windows(path)]
        for seq, coarse, stat in chunks:
            for col, k in enumerate(int(c) for c in coarse):
                if k >= 0:
                    parts[k].append((seq, np.asarray(stat)[:, col]))
    out = {}
    for k, chunks in parts.items():
        seq = np.concatenate([c[0] for c in chunks])
        stat = np.concatenate([c[1] for c in chunks]).astype(np.uint64)
        order = np.argsort(seq, kind="stable")
        seq, stat = seq[order], stat[order]
        first = np.r_[True, seq[1:] != seq[:-1]]
        out[k] = (seq[first], stat[first])
    return out


class Frames:
    """Per-frame values on the frame grid from origin, with the even-odd pairs of N2Accumulate.

    N2Accumulate pairs frame k (even, counted from the frame that started its first accumulation bin) with
    frame k + 1, and skips both when either is rejected. A frame with no record is unknown.
    """

    def __init__(self, seq: np.ndarray, flag: np.ndarray, origin: int, n_f: int, value: np.ndarray | None = None):
        k = (np.asarray(seq) - origin) // n_f
        if np.any((np.asarray(seq) - origin) % n_f):
            raise ValueError("frame seqs are not on the frame grid of the origin")
        self.origin, self.n_f = origin, n_f
        self.k0 = int(k.min()) - 1 if k.size else 0
        size = (int(k.max()) - self.k0 + 3) if k.size else 2
        self.have = np.zeros(size, bool)
        self.flag = np.zeros(size, bool)
        self.value = np.full(size, np.nan)
        self.have[k - self.k0] = True
        self.flag[k - self.k0] = flag
        if value is not None:
            self.value[k - self.k0] = value

    def _index(self, start, length):
        lo = -(-(int(start) - self.origin) // self.n_f) - self.k0
        hi = (int(start) + int(length) - self.origin) // self.n_f - self.k0
        return lo, hi

    def _at(self, a: np.ndarray, k: np.ndarray, fill):
        inside = (k >= 0) & (k < a.size)
        return np.where(inside, a[np.clip(k, 0, a.size - 1)], fill)

    def pairs(self, start: int, length: int) -> tuple[int, int, int]:
        """(pairs whose odd frame lies in [start, start + length), pairs skipped, pairs with a frame missing)."""
        lo, hi = self._index(start, length)
        k = np.arange(lo, hi)
        odd = k[(k + self.k0) % 2 == 1]
        have = self._at(self.have, odd, False) & self._at(self.have, odd - 1, False)
        skip = (self._at(self.flag, odd, False) | self._at(self.flag, odd - 1, False)) & have
        return int(odd.size), int(skip.sum()), int((~have).sum())

    def kept_value(self, start: int, length: int) -> float:
        """Mean value over the frames in [start, start + length) whose pair is kept."""
        lo, hi = self._index(start, length)
        k = np.arange(lo, hi)
        mate = np.where((k + self.k0) % 2 == 1, k - 1, k + 1)
        kept = (self._at(self.have, k, False) & self._at(self.have, mate, False)
                & ~self._at(self.flag, k, True) & ~self._at(self.flag, mate, True))
        v = self._at(self.value, k, np.nan)[kept]
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    def all_value(self, start: int, length: int) -> float:
        """Mean value over the frames in [start, start + length)."""
        lo, hi = self._index(start, length)
        v = self._at(self.value, np.arange(lo, hi), np.nan)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")


# ---------------------------------------------------------------- N2 files

def freq_ids(instrument: int, centre_mhz: np.ndarray) -> np.ndarray:
    w = float(msg.BIN_WIDTH[instrument])
    x = centre_mhz / w if instrument == msg.PATHFINDER else (800.0 - centre_mhz) / w
    return np.rint(x).astype(int)


def _get(h, name):
    return h[name] if name in h and not hasattr(h[name], "keys") else h["flags/" + name]


def _power(h, f: int) -> np.ndarray:
    prod = h["index_map/prod"][()]
    autos = np.flatnonzero(prod["input_a"] == prod["input_b"])
    inputs = prod["input_a"][autos]
    auto = h["vis"][f, autos, :].real
    good = _get(h, "flags")[f][inputs] > 0
    out = np.full(auto.shape[1], np.nan)
    for t in range(auto.shape[1]):
        if good[:, t].any():
            out[t] = np.median(auto[good[:, t], t])
    return out


def load_n2(paths, instrument: int, want=None, power: bool = False) -> dict[int, dict[str, np.ndarray]]:
    """{freq ID: {start, length, valid, pl, rfi_only, dtv, enabled, excision[, power]}} over the N2 bins of every
    file, in time order, for the freqs in `want` (all when None). Bins not added are left out."""
    import h5py
    try:
        import hdf5plugin  # noqa: F401  (the bitshuffle filter of Kotekan's files)
    except ImportError:
        pass
    rows = defaultdict(lambda: defaultdict(list))
    for path in expand(paths):
        with h5py.File(path, "r") as h:
            ids = freq_ids(instrument, h["index_map/freq"]["centre"])
            start = h["fpga_start_tick"][()].astype(np.int64)
            length = h["frame_length_fpga_ticks"][()].astype(np.int64)
            excision = h["rfi_frame_excision_enabled"][()].astype(bool) if "rfi_frame_excision_enabled" in h \
                else np.zeros(start.size, bool)
            for f, k in enumerate(ids):
                if want is not None and int(k) not in want:
                    continue
                r = rows[int(k)]
                r["start"].append(start)
                r["length"].append(length)
                r["excision"].append(excision)
                r["added"].append(h["frames_added"][f].astype(bool))
                r["enabled"].append(h["frac_dtv_mask_enabled"][f].astype(np.float64))
                for name, key in (("valid_fpga_count", "valid"), ("pl_fpga_count", "pl"),
                                  ("rfi_only_fpga_count", "rfi_only")):
                    r[key].append(_get(h, name)[f].astype(np.int64))
                if power:
                    r["power"].append(_power(h, f))
    out = {}
    for k, r in rows.items():
        a = {name: np.concatenate(v) for name, v in r.items()}
        keep = a.pop("added") & (a["length"] > 0)
        order = np.argsort(a["start"][keep], kind="stable")
        a = {name: v[keep][order] for name, v in a.items()}
        a["dtv"] = a["length"] - a["valid"] - a["pl"] - a["rfi_only"]
        out[k] = a
    return out


ON, OFF = 0.999, 0.001


def state(enabled: float) -> str:
    return "on" if enabled >= ON else "off" if enabled <= OFF else "switched"


def tick_check(st: str, dtv: int, expected: int, pl: int, excision: bool) -> bool:
    """A bin's DTV-skipped ticks against the ticks of its skipped pairs. Mask off: none. Mask on: all of them, less
    the lost samples (they stay in the packet-loss count); under RFI frame excision a pair skipped by the RFI mask
    counts as RFI, so only the upper bound holds."""
    if st == "off":
        return dtv == 0
    low = 0 if excision else expected - pl
    return low <= dtv <= expected


# ---------------------------------------------------------------- receiver records and metrics

def load_receiver(paths) -> list[dict]:
    out = []
    for path in expand(paths):
        z = np.load(path, allow_pickle=False)
        r = {k: z[k] for k in z.files}
        r["name"] = str(r.get("name", Path(path).stem))
        out.append(r)
    return out


def save_receiver(path, name, coarse_freq, seq, codes, channels, t_write, t_arrival):
    np.savez(path, name=np.array(name), coarse_freq=np.asarray(coarse_freq, int), seq=np.asarray(seq, np.int64),
             codes=np.asarray(codes, np.uint8), channels=np.asarray(channels, int),
             t_write=np.asarray(t_write, np.float64), t_arrival=np.asarray(t_arrival, np.float64))


def load_metrics(path) -> list[dict]:
    with open(path, newline="") as f:
        return [dict(time_ns=int(r["time_ns"]), metric=r["metric"], freq_id=int(r["freq_id"]) if r.get("freq_id") else None,
                     reason=r.get("reason") or None, value=float(r["value"])) for r in csv.DictReader(f)]


def quantiles(xs) -> dict:
    xs = np.sort(np.asarray(xs, np.float64))
    if not xs.size:
        return {}
    q = lambda p: round(float(xs[min(xs.size - 1, int(p * xs.size))]), 3)
    return dict(n=int(xs.size), p50=q(0.5), p99=q(0.99), p999=q(0.999), max=round(float(xs[-1]), 3))
