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
/frame_length_fpga_ticks per time, /frac_dtv_mask_enabled [f, t] (optional: CHIME's archiver does not keep it),
the attributes frame0_unix_ns and fpga_seq_length_ns (the time base of the schedule), and valid_fpga_count, pl_fpga_count,
rfi_only_fpga_count [f, t] at the root (CHORD) or under /flags (CHIME). N2Accumulate keeps the DTV-skipped
ticks out of n_rfi_only_fpga_ticks, so per bin
    dtv ticks = frame_length - valid - pl - rfi_only.
Power for the spectrograms is the median autocorrelation over the good inputs (/flags or /flags/flags > 0),
from /vis and /index_map/prod.

CHIME's N2 product (N2Accumulate -> EigenN2Iter -> n2FrameToVisFrame -> bufferSend) is written on the receiver by
VisWriter (raw vis files, .meta and .data) and VisTranspose (the archive, .h5); load_n2 reads both
(load_chime_raw, load_chime_archive), in the layout of develop and of the receiver's 2021.11_hotfix build alike.
n2FrameToVisFrame keeps fpga_seq_length = frame_length, fpga_seq_total = valid and rfi_total = n_rfi_fpga_ticks
(the RFI ticks, without the DTV ones); the packet loss and the DTV ticks are not kept apart, so pl and dtv are NaN
and pl_dtv = frame_length - valid - rfi_total holds both. The tools skip and report the checks that need dtv.
Raw files keep each sample's fpga_seq_start, ctime and those counts exactly. The archive keeps the start
(index_map/time fpga_count) and ctime, and the counts only as the fractions flags/frac_lost and flags/frac_rfi:
the sample length is the step of fpga_count (archive_sample_ticks). Neither keeps frac_dtv_mask_enabled or
frame0_unix_ns and fpga_seq_length_ns: the time base is fitted to the samples' ctime (n2_timebase). Power is the
median autocorrelation over the inputs good in flags/inputs (raw: the frame's flags); in stacked files, over the
stacks of autocorrelations.

Receiver records (.npz, one per pipeline): what DtvRelayReceiver releases (Receiver::Release: frame, codes,
t_write), with the per-bin row it writes and the arrival of each bit:
    name         str
    coarse_freq  int [F]             the pipeline's freq IDs
    seq          int64 [T]           FPGA sequence of each released frame
    codes        uint8 [T, F]        decision_frame row: code in bits 0-3, reject bit 0x80
    channels     int [C]             Receiver::local(), the relayed channels with local bins
    t_write      float64 [T]         monotonic s of the frame's write
    t_arrival    float64 [T, C]      monotonic s of the first packet carrying a decision for the frame, NaN if none
DtvRelayReceiver writes this record when `record_dir` is set (kotekan#1995, branch pilotproxy-fixed-word), one
file per `record_frames` frames, named <record_name>_<first seq>.npz. Every node gives its files the same name
field by default, so the files of one pipeline are the ones with its coarse_freq list.

Mask schedule (.csv, from pilotproxy's tools/pathfinder_mask_schedule.sh), one row per accepted POST of
/updatable_config/dtv_mask_enabled, in posting order:
    valid_at_time_ns  int   the posted valid_at_time_ns
    enabled           true/false (or 1/0)
    posted_time_ns    int   optional: the poster's clock when it posted
Kotekan (DtvRfiMask, DtvRelayReceiver and N2Accumulate alike) resolves a valid_at_time_ns at or before the time
of the POST to the next whole 5 s at least 1 s ahead (N2::switch_time_ns); with posted_time_ns the tool does the
same. It then switches from the first frame whose FPGA seq is at or after
    S = (valid_at_time_ns - frame0_unix_ns) // fpga_seq_length_ns   (0 before frame0).
Each stage holds one pending switch, so a POST made before the previous one applied replaces it. Before the first
row the state is the startup config, which the schedule does not give.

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
    """{pilot freq ID: (channel, word)} of every pilot the gate decides, at the word N2 applies: the relayed
    channels, the control among them with mask_control."""
    roles = msg.bundle_roles(pilot_profiles, mask_control=mask_control)
    return {roles.pilots[c]: (c, w) for c, w in roles.words.items()}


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

UNKNOWN_DTV = ("CHIME's archive and raw vis files keep fpga_seq_length, fpga_seq_total and rfi_total only, so the "
               "DTV-skipped ticks are not separable from the lost ones")


def _h5py():
    import h5py
    try:
        import hdf5plugin  # noqa: F401  (the bitshuffle filter of Kotekan's files)
    except ImportError:
        pass
    return h5py


def freq_ids(instrument: int, centre_mhz: np.ndarray) -> np.ndarray:
    w = float(msg.BIN_WIDTH[instrument])
    x = centre_mhz / w if instrument == msg.PATHFINDER else (800.0 - centre_mhz) / w
    return np.rint(x).astype(int)


def n2_format(path: str) -> str:
    """'n2' (hdf5N2Write), 'archive' (VisTranspose) or 'raw' (VisWriter .meta and .data)."""
    if path.endswith((".meta", ".data")):
        return "raw"
    with _h5py().File(path, "r") as h:
        if "fpga_start_tick" in h:
            return "n2"
        if "index_map/time" in h and "flags/frac_lost" in h:
            return "archive"
    raise ValueError(f"{path}: neither an hdf5N2Write file nor a CHIME archive file")


def _get(h, name):
    return h[name] if name in h and not hasattr(h[name], "keys") else h["flags/" + name]


def _median_auto(auto: np.ndarray, good: np.ndarray) -> np.ndarray:
    """[T] median over the good rows of auto [A, T]."""
    out = np.full(auto.shape[1], np.nan)
    for t in range(auto.shape[1]):
        if good[:, t].any():
            out[t] = np.median(auto[good[:, t], t])
    return out


def _autos(prod: np.ndarray, stack=None) -> tuple[np.ndarray, np.ndarray]:
    """(columns of the autocorrelations, their inputs); stacked, the stacks whose representative product is an
    autocorrelation, with inputs -1 (the input flags do not apply to a stack)."""
    if stack is not None:
        prod = prod[np.asarray(stack)]
        cols = np.flatnonzero(prod["input_a"] == prod["input_b"])
        return cols, np.full(cols.size, -1)
    cols = np.flatnonzero(prod["input_a"] == prod["input_b"])
    return cols, prod["input_a"][cols].astype(int)


def _power(h, f: int) -> np.ndarray:
    cols, inputs = _autos(h["index_map/prod"][()])
    return _median_auto(h["vis"][f, cols, :].real, _get(h, "flags")[f][inputs] > 0)


def _finish(rows) -> dict[int, dict[str, np.ndarray]]:
    """Concatenate, drop the bins not added, sort by start, and add pl_dtv = length - valid - rfi_only (and, where
    the file has the packet loss apart, dtv = pl_dtv - pl)."""
    out = {}
    for k, r in rows.items():
        a = {name: np.concatenate(v) for name, v in r.items()}
        keep = a.pop("added") & (a["length"] > 0)
        order = np.argsort(a["start"][keep], kind="stable")
        a = {name: v[keep][order] for name, v in a.items()}
        a["pl_dtv"] = a["length"] - a["valid"] - a["rfi_only"]
        if "dtv" not in a:
            a["dtv"] = a["pl_dtv"] - a["pl"]
        out[k] = a
    return out


def _merge(parts: list[dict]) -> dict[int, dict[str, np.ndarray]]:
    if len(parts) == 1:
        return parts[0]
    rows = defaultdict(lambda: defaultdict(list))
    for part in parts:
        for k, a in part.items():
            for name, v in a.items():
                rows[k][name].append(v)
    out = {}
    for k, r in rows.items():
        a = {name: np.concatenate(v) for name, v in r.items() if len(v) == len(r["start"])}
        order = np.argsort(a["start"], kind="stable")
        out[k] = {name: v[order] for name, v in a.items()}
    return out


def load_n2(paths, instrument: int, want=None, power: bool = False) -> dict[int, dict[str, np.ndarray]]:
    """{freq ID: {start, length, valid, pl, rfi_only, dtv, pl_dtv, enabled, excision[, power]}} over the N2 samples of
    every file, in time order, for the freqs in `want` (all when None). Samples not added are left out. The format
    of each file is detected (n2_format): hdf5N2Write, CHIME's archive or CHIME's raw vis files. Where the files do
    not record a field (pl and dtv in CHIME's files, enabled) it is NaN."""
    groups = defaultdict(list)
    for path in expand(paths):
        groups[n2_format(path)].append(path)
    loaders = dict(n2=_load_hdf5n2, archive=load_chime_archive, raw=load_chime_raw)
    return _merge([loaders[f](p, instrument, want, power) for f, p in groups.items()])


def _load_hdf5n2(paths, instrument: int, want=None, power: bool = False) -> dict[int, dict[str, np.ndarray]]:
    h5py = _h5py()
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
                r["enabled"].append(h["frac_dtv_mask_enabled"][f].astype(np.float64) if "frac_dtv_mask_enabled" in h
                                    else np.full(start.size, np.nan))
                for name, key in (("valid_fpga_count", "valid"), ("pl_fpga_count", "pl"),
                                  ("rfi_only_fpga_count", "rfi_only")):
                    r[key].append(_get(h, name)[f].astype(np.int64))
                if power:
                    r["power"].append(_power(h, f))
    return _finish(rows)


def _chime_row(r, start, length, valid, rfi, added):
    """A CHIME sample: valid = fpga_seq_total, rfi_only = rfi_total; pl, dtv and enabled are not recorded."""
    nan = np.full(start.size, np.nan)
    r["start"].append(start)
    r["length"].append(length)
    r["valid"].append(valid)
    r["rfi_only"].append(rfi)
    r["added"].append(added)
    r["pl"].append(nan)
    r["dtv"].append(nan)
    r["enabled"].append(nan)
    r["excision"].append(np.zeros(start.size, bool))


def archive_sample_ticks(starts: np.ndarray, n_f: int) -> int:
    """The length of the archive's samples in FPGA ticks: the archive does not record it, so it is the smallest
    step of index_map/time fpga_count. N2Accumulate's bins are contiguous and, with bin_in_ERA false (the CHIME
    configs), of one length, num_subintegrations_per_bin frames; every step must be a multiple of it."""
    s = np.unique(np.asarray(starts, np.int64))
    if s.size < 2:
        raise ValueError("the archive files have one time sample, so its length is not known")
    d = np.diff(s)
    ticks = int(d.min())
    if np.any(d % ticks) or ticks % n_f:
        raise ValueError(f"the archive's time steps {sorted(set(d.tolist()))[:5]} are not multiples of one sample "
                         f"length of whole {n_f}-sample frames (N2Accumulate bin_in_ERA?)")
    return ticks


NULL_DATASET_ID = b"0" * 32


def load_chime_archive(paths, instrument: int = msg.CHIME_UPGRADE, want=None, power: bool = False) \
        -> dict[int, dict[str, np.ndarray]]:
    """load_n2 on VisTranspose archive files (archive_version 3.1.0, the same in 2021.11_hotfix and develop).

    The receiver gets n2FrameToVisFrame's frames: fpga_seq_start = fpga_start_tick, ctime = frame_start_time_ns,
    fpga_seq_length = frame_length_fpga_ticks, fpga_seq_total = n_valid_fpga_ticks, rfi_total = n_rfi_fpga_ticks.
    The archive keeps index_map/time (fpga_count, ctime), index_map/freq (centre, width), vis [freq, prod or
    stack, time], flags/inputs [input, time], and per freq and time flags/frac_lost = 1 - fpga_seq_total /
    fpga_seq_length, flags/frac_rfi = rfi_total / fpga_seq_length and flags/dataset_id (null where no frame came).
    fpga_seq_length itself is not kept: archive_sample_ticks gives it. The counts come back as whole ticks,
    round(frac * length), which is exact while the sample is under 2^23 ticks (the float32 fractions err by at
    most length 2^-24 ticks; CHIME's 240-frame bins are 3,932,160).
    """
    h5py = _h5py()
    paths = expand(paths)
    n_f = msg.FRAME_LENGTH[instrument]
    starts = []
    for path in paths:
        with h5py.File(path, "r") as h:
            starts.append(h["index_map/time"]["fpga_count"].astype(np.int64))
    ticks = archive_sample_ticks(np.concatenate(starts), n_f) if paths else 0
    rows = defaultdict(lambda: defaultdict(list))
    for path, start in zip(paths, starts):
        with h5py.File(path, "r") as h:
            ids = freq_ids(instrument, h["index_map/freq"]["centre"])
            length = np.full(start.size, ticks, np.int64)
            ds = h["flags/dataset_id"][()] if "flags/dataset_id" in h else None
            for f, k in enumerate(ids):
                if want is not None and int(k) not in want:
                    continue
                lost = np.rint(h["flags/frac_lost"][f].astype(np.float64) * ticks).astype(np.int64)
                rfi = np.rint(h["flags/frac_rfi"][f].astype(np.float64) * ticks).astype(np.int64)
                added = ds[f] != NULL_DATASET_ID if ds is not None else np.ones(start.size, bool)
                r = rows[int(k)]
                _chime_row(r, start, length, length - lost, rfi, added)
                if power:
                    stack = h["index_map/stack"]["prod"][()] if "index_map/stack" in h else None
                    cols, inputs = _autos(h["index_map/prod"][()], stack)
                    good = h["flags/inputs"][()][inputs] > 0 if stack is None \
                        else np.ones((cols.size, start.size), bool)
                    r["power"].append(_median_auto(h["vis"][f, cols, :].real, good))
    return _finish(rows)


# VisMetadataFormat (visBuffer.hpp; VisMetadata in 2021.11_hotfix), written unpadded after the valid byte
VIS_METADATA = np.dtype([("fpga_seq", "<u8"), ("ctime_sec", "<i8"), ("ctime_nsec", "<i8"), ("fpga_length", "<u8"),
                         ("fpga_total", "<u8"), ("rfi_total", "<u8"), ("freq_id", "<u4"), ("pad0", "<u4"),
                         ("dataset_id", "<u8", (2,)), ("num_elements", "<u4"), ("num_prod", "<u4"),
                         ("num_ev", "<u4"), ("pad1", "<u4")])


def _raw_stems(paths) -> list[str]:
    return sorted({p[:-5] if p.endswith((".meta", ".data")) else p for p in expand(paths)})


def read_chime_raw(stem: str):
    """(file metadata, frames [time, freq]) of a VisWriter raw file: stem.meta (msgpack) and stem.data, frames of
    frame_size bytes holding a valid byte, the metadata and the data (vis, weight, flags, ...)."""
    import msgpack
    with open(stem + ".meta", "rb") as f:
        meta = msgpack.unpack(f, raw=False)
    st = meta["structure"]
    if st["metadata_size"] != VIS_METADATA.itemsize:
        raise ValueError(f"{stem}: metadata_size {st['metadata_size']}, not {VIS_METADATA.itemsize}")
    nv = len(meta["index_map"].get("stack", meta["index_map"]["prod"]))
    ne = len(meta["index_map"]["input"])
    data = 1 + VIS_METADATA.itemsize
    frame = np.dtype(dict(names=["valid", "meta", "vis", "flags"],
                          formats=["u1", VIS_METADATA, ("<c8", (nv,)), ("<f4", (ne,))],
                          offsets=[0, 1, data, data + 12 * nv], itemsize=st["frame_size"]))
    ntime = st.get("ntime", len(meta["index_map"]["time"]))
    frames = np.memmap(stem + ".data", dtype=frame, mode="r", shape=(ntime, st["nfreq"]))
    return meta, frames


def load_chime_raw(paths, instrument: int = msg.CHIME_UPGRADE, want=None, power: bool = False) \
        -> dict[int, dict[str, np.ndarray]]:
    """load_n2 on VisWriter raw files (visFileRaw, the same frame layout in 2021.11_hotfix and develop). Each frame
    keeps fpga_seq_length, fpga_seq_total and rfi_total exactly; pl, dtv and enabled are not recorded."""
    rows = defaultdict(lambda: defaultdict(list))
    for stem in _raw_stems(paths):
        meta, frames = read_chime_raw(stem)
        ids = freq_ids(instrument, np.array([f["centre"] for f in meta["index_map"]["freq"]]))
        prod = np.array([tuple(p) for p in meta["index_map"]["prod"]], [("input_a", "u2"), ("input_b", "u2")])
        stack = [s["prod"] for s in meta["index_map"]["stack"]] if "stack" in meta["index_map"] else None
        cols, inputs = _autos(prod, stack)
        for f, k in enumerate(ids):
            if want is not None and int(k) not in want:
                continue
            fr = frames[:, f]
            m = fr["meta"]
            r = rows[int(k)]
            _chime_row(r, m["fpga_seq"].astype(np.int64), m["fpga_length"].astype(np.int64),
                       m["fpga_total"].astype(np.int64), m["rfi_total"].astype(np.int64), fr["valid"] == 1)
            if power:
                good = (fr["flags"][:, inputs].T > 0) if stack is None else np.ones((cols.size, len(fr)), bool)
                r["power"].append(_median_auto(fr["vis"][:, cols].real.T, good))
    return _finish(rows)


def fit_timebase(seq: np.ndarray, t_ns: np.ndarray) -> tuple[int, int] | None:
    """(frame0_unix_ns, fpga_seq_length_ns) from the sample times, None with fewer than two."""
    seq, i = np.unique(np.asarray(seq, np.int64), return_index=True)
    t_ns = np.asarray(t_ns, np.int64)[i]
    if seq.size < 2:
        return None
    seq_ns = int(round((t_ns[-1] - t_ns[0]) / (seq[-1] - seq[0])))
    return int(round(float(np.median(t_ns - seq * seq_ns)))), seq_ns


def n2_timebase(paths) -> tuple[int, int] | None:
    """(frame0_unix_ns, fpga_seq_length_ns) of the N2 files, None when they do not give it. hdf5N2Write records it;
    for CHIME's files it is fitted to the sample times: ctime of index_map/time in the archive (a float64, so
    within about 250 ns), the frame's ctime timespec in raw files (exact)."""
    found, seq, t_ns, stems = set(), [], [], set()
    for path in expand(paths):
        fmt = n2_format(path)
        if fmt == "raw":
            stem = path[:-5]
            if stem in stems:
                continue
            stems.add(stem)
            m = read_chime_raw(stem)[1]["meta"]
            m = m[m["fpga_length"] > 0]
            seq.append(m["fpga_seq"].astype(np.int64))
            t_ns.append(m["ctime_sec"].astype(np.int64) * 10**9 + m["ctime_nsec"].astype(np.int64))
            continue
        with _h5py().File(path, "r") as h:
            if fmt == "archive":
                t = h["index_map/time"][()]
                sec = np.floor(t["ctime"])
                seq.append(t["fpga_count"].astype(np.int64))
                t_ns.append(sec.astype(np.int64) * 10**9 + np.rint((t["ctime"] - sec) * 1e9).astype(np.int64))
            elif "frame0_unix_ns" in h.attrs and "fpga_seq_length_ns" in h.attrs:
                found.add((int(h.attrs["frame0_unix_ns"]), int(h.attrs["fpga_seq_length_ns"])))
    if len(found) > 1:
        raise ValueError(f"the N2 files have different time bases {sorted(found)}: give --frame0-ns and --seq-ns")
    if found:
        return found.pop()
    return fit_timebase(np.concatenate(seq), np.concatenate(t_ns)) if seq else None


ON, OFF = 0.999, 0.001


def state_of(enabled: float) -> str:
    return "on" if enabled >= ON else "off" if enabled <= OFF else "switched"


def tick_check(st: str, dtv: int, expected: int, pl: int, excision: bool) -> bool:
    """A bin's DTV-skipped ticks against the ticks of its skipped pairs. Mask off: none. Mask on: all of them, less
    the lost samples (they stay in the packet-loss count); under RFI frame excision a pair skipped by the RFI mask
    counts as RFI, so only the upper bound holds. The lower bound, expected - pl, counts every skipped pair only
    while pl is under one pair's ticks: `unchecked` takes the other mask-on samples out before this check."""
    if st == "off":
        return dtv == 0
    low = 0 if excision else expected - pl
    return low <= dtv <= expected


def unchecked(a: dict, t: int, st: str, expected: int, out: dict, pair_ticks: int) -> bool:
    """True when sample t cannot confirm the gate; it counts in out["unchecked"].

    A sample that does not record its DTV-skipped ticks (CHIME's files): a mask-on one whose lost ticks,
    pl_dtv = length - valid - rfi_only, fall short of the flagged pairs' also counts in out["lost_below_flagged"].
    Without RFI frame excision (which CHIME's files do not record) pl_dtv is the DTV ticks plus the kept pairs'
    lost samples, so it cannot be below them.

    A mask-on sample with flagged pairs that lost at least one pair's ticks (pl >= pair_ticks = 2 N_f), without
    RFI frame excision: tick_check's lower bound would pass a gate that skipped a pair fewer, and with
    pl >= expected a gate that skipped none. It also counts in out["lossy"]. A sample with more DTV ticks than
    expected is not taken out: tick_check fails it."""
    if not np.isfinite(a["dtv"][t]):
        out["unchecked"] += 1
        if st == "on" and a["pl_dtv"][t] < expected:
            out["lost_below_flagged"] += 1
        return True
    if st == "on" and expected and a["pl"][t] >= pair_ticks and not a["excision"][t] and a["dtv"][t] <= expected:
        out["unchecked"] += 1
        out["lossy"] += 1
        return True
    return False


# ---------------------------------------------------------------- mask schedule

SWITCH_STEP_NS = 5_000_000_000


def switch_time_ns(valid_at_ns: int, now_ns: int) -> int:
    """Kotekan's N2::switch_time_ns: a time not ahead of the POST moves to the next whole 5 s at least 1 s ahead."""
    if valid_at_ns > now_ns:
        return valid_at_ns
    return ((now_ns + 1_000_000_000) // SWITCH_STEP_NS + 1) * SWITCH_STEP_NS


def _enabled(v: str) -> bool:
    v = v.strip().lower()
    if v in ("true", "1"):
        return True
    if v in ("false", "0"):
        return False
    raise ValueError(f"enabled must be true, false, 1 or 0, not {v!r}")


def load_schedule(path) -> list[tuple[int, bool]]:
    """(switch time in ns, enabled) of each switch that takes effect, in time order."""
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = int(r["valid_at_time_ns"])
            posted = (r.get("posted_time_ns") or "").strip()
            if posted:
                t = switch_time_ns(t, int(posted))
                if out and out[-1][0] > int(posted):  # still pending at this POST: replaced
                    out.pop()
            if out and t < out[-1][0]:
                raise ValueError(f"{path}: the switch at {t} ns comes before the one at {out[-1][0]} ns")
            out.append((t, _enabled(r["enabled"])))
    return out


class Schedule:
    """The mask state the schedule gives each frame, from the first frame whose seq is at or after the switch's S."""

    def __init__(self, switches: list[tuple[int, bool]], frame0_ns: int, seq_ns: int):
        t = np.array([s[0] for s in switches], np.int64)
        self.seq = np.where(t < frame0_ns, 0, (t - frame0_ns) // seq_ns)
        self.enabled = np.array([s[1] for s in switches], bool)
        self.frame0_ns, self.seq_ns = int(frame0_ns), int(seq_ns)

    def _span(self, first, last) -> str:
        i0 = np.searchsorted(self.seq, first, side="right") - 1
        i1 = np.searchsorted(self.seq, last, side="right") - 1
        if i0 < 0:
            return "unscheduled"
        e = self.enabled[i0:i1 + 1]
        return "on" if e.all() else "off" if not e.any() else "mixed"

    def samples(self, start, length, n_f: int) -> np.ndarray:
        """on, off, mixed or unscheduled per N2 sample [start, start + length): the states of its frames, which
        start at start + j n_f."""
        start, length = np.asarray(start, np.int64), np.asarray(length, np.int64)
        last = start + (-(-length // n_f) - 1) * n_f
        return np.array([self._span(a, b) for a, b in zip(start, last)], dtype=object)

    def times(self, lo_ns: int, hi_ns: int) -> str:
        """The state over the times [lo_ns, hi_ns)."""
        to_seq = lambda t: max(0, (int(t) - self.frame0_ns) // self.seq_ns)
        return self._span(to_seq(lo_ns), to_seq(max(lo_ns, hi_ns - 1)))

    def on_blocks(self) -> list[tuple[int, int | None]]:
        """(from, to) in ns of each mask-on period; to is None for one still on at the end of the schedule."""
        t = self.frame0_ns + self.seq * self.seq_ns
        out = []
        for i in range(t.size):
            if self.enabled[i] and (i == 0 or not self.enabled[i - 1]):
                ends = np.flatnonzero(~self.enabled[i:])
                out.append((int(t[i]), int(t[i + ends[0]]) if ends.size else None))
        return out


def label_states(n2: dict, schedule: Schedule | None, n_f: int) -> dict:
    """Give each N2 sample its mask state, a["state"]: on, off, switched (left out) or unscheduled (left out).

    frac_dtv_mask_enabled decides where the files have it, the schedule elsewhere (a mixed sample is switched).
    Also a["schedule"], the schedule's state, when there is a schedule. Returns the disagreements between the two.
    """
    disagree, n = [], 0
    for k, a in n2.items():
        have = np.isfinite(a["enabled"])
        state = np.array([state_of(v) if h else None for v, h in zip(a["enabled"], have)], dtype=object)
        if schedule is not None:
            sched = schedule.samples(a["start"], a["length"], n_f)
            a["schedule"] = sched
            as_file = np.where(sched == "mixed", "switched", sched)
            for t in np.flatnonzero(have & (sched != "unscheduled") & (as_file != state)):
                n += 1
                if len(disagree) < 50:
                    disagree.append(dict(freq=int(k), start=int(a["start"][t]), file=state[t], schedule=sched[t]))
            state = np.where(have, state, as_file)
        elif not have.all():
            raise ValueError("the N2 files do not record frac_dtv_mask_enabled: give --schedule")
        a["state"] = state
    return dict(disagreements=n, first_disagreements=disagree)


def schedule_checks(n2: dict, schedule: Schedule, metrics: list[dict] | None = None, lag_ns: int | None = None,
                    disagreements: int | None = None) -> tuple[dict, dict]:
    """Cross-checks of the schedule: (report, checks).

    A check with nothing to compare is not made: it is named in report["not_run"] with the reason (print_checks).

    - Where frac_dtv_mask_enabled is recorded, it agrees with the schedule. Not run when the schedule covers no
      such sample (a schedule of another run leaves every sample unscheduled).
    - In every N2 sample the schedule has off, no DTV-skipped ticks, on every freq loaded (skipped, and named in
      report["skipped"], when the files do not record them). Not run when the schedule has no sample off.
    - With metrics: kotekan has no gauge of the mask state, so the mask shows as DTV activity,
      frac_flagged_fpga_ticks_dtv > 0 or skipped_frames{reason="dtv"} > 0. Both are gauges that N2Accumulate
      sets for each output frame (skipped_frames is a count of pairs on develop and a fraction on chord), not
      running counters. Activity seen at time t comes from N2 samples that ended up to lag_ns before t. No
      activity may fall wholly in a mask-off period, and each mask-on period the metrics cover shows some.
      Without a sample of either gauge neither check is run, nor the second when the metrics cover no whole
      mask-on period.
    """
    report, checks, not_run = {}, {}, {}
    states = {s: int(sum((a["schedule"] == s).sum() for a in n2.values()))
              for s in ("on", "off", "mixed", "unscheduled")}
    unscheduled = f"{states['unscheduled']} of {sum(states.values())} N2 samples are unscheduled"
    if disagreements is not None:
        name = "frac_dtv_mask_enabled agrees with the schedule"
        compared = sum(int((np.isfinite(a["enabled"]) & (a["schedule"] != "unscheduled")).sum()) for a in n2.values())
        report["schedule_samples_compared"] = compared
        if compared:
            checks[name] = disagreements == 0
        else:
            not_run[name] = f"the schedule covers no N2 sample that records frac_dtv_mask_enabled ({unscheduled})"
    off = {str(k): int(((a["schedule"] == "off") & np.isfinite(a["dtv"]) & (a["dtv"] != 0)).sum())
           for k, a in n2.items()}
    known = sum(int(((a["schedule"] == "off") & np.isfinite(a["dtv"])).sum()) for a in n2.values())
    report["schedule_off_samples"] = states["off"]
    report["schedule_off_samples_with_dtv_skips"] = {k: v for k, v in off.items() if v}
    report["schedule_states"] = states
    name = "no DTV skips where the schedule has the mask off"
    if not states["off"]:
        not_run[name] = f"the schedule has the mask off in no N2 sample ({unscheduled})"
    elif known:
        checks[name] = not report["schedule_off_samples_with_dtv_skips"]
    else:
        report["skipped"] = {name: UNKNOWN_DTV}
    if metrics is not None:
        if lag_ns is None:
            longest = max((int(a["length"].max()) for a in n2.values() if a["length"].size), default=0)
            lag_ns = 2 * longest * schedule.seq_ns + 5_000_000_000
        series = defaultdict(list)
        for r in metrics:
            if r["metric"].endswith("frac_flagged_fpga_ticks_dtv") or (
                    r["metric"].endswith("skipped_frames") and r["reason"] == "dtv"):
                series[(r["metric"], r["freq_id"])].append((r["time_ns"], r["value"]))
        active = []
        for pts in series.values():
            active += [(t - lag_ns, t) for t, v in sorted(pts) if v > 0]
        in_off = [w for w in active if schedule.times(*w) == "off"]
        times = [r["time_ns"] for r in metrics]
        covered = [(lo, hi) for lo, hi in schedule.on_blocks()
                   if times and min(times) <= lo and (hi is not None and hi <= max(times))]
        quiet = [b for b in covered if not any(lo < b[1] and hi > b[0] for lo, hi in active)]
        samples = sum(len(pts) for pts in series.values())
        report["metrics"] = dict(lag_ns=lag_ns, samples=samples, active_samples=len(active),
                                 active_in_mask_off=in_off[:20], on_blocks_covered=len(covered),
                                 on_blocks_without_dtv_skips=quiet)
        no_samples = 'the metrics have no sample of frac_flagged_fpga_ticks_dtv or skipped_frames{reason="dtv"}'
        for name, ok, why in (
                ("metrics: no DTV skips while the schedule has the mask off", not in_off, None),
                ("metrics: DTV skips in every mask-on period of the schedule", not quiet,
                 None if covered else "the metrics cover no whole mask-on period of the schedule")):
            if samples and why is None:
                checks[name] = ok
            else:
                not_run[name] = why if samples else no_samples
    if not_run:
        report["not_run"] = not_run
    return report, checks


def add_schedule_args(p, metrics: bool = True):
    p.add_argument("--schedule", help="mask schedule CSV: valid_at_time_ns, enabled[, posted_time_ns]")
    p.add_argument("--frame0-ns", type=int, help="unix ns of FPGA seq 0 (default: frame0_unix_ns of the N2 files)")
    p.add_argument("--seq-ns", type=int, help="ns per FPGA seq (default: fpga_seq_length_ns of the N2 files)")
    p.add_argument("--metrics-lag-s", type=float, help="how long after an N2 sample its DTV skips show in the "
                   "metrics (default: two of the longest samples plus 5 s)")
    if metrics:
        p.add_argument("--metrics", help="metrics CSV (time_ns, metric, freq_id, reason, value), checked against "
                       "the schedule")


def timebase_arg(a) -> tuple[int | None, int | None]:
    return a.frame0_ns, a.seq_ns


def lag_arg(a) -> int | None:
    return None if a.metrics_lag_s is None else int(a.metrics_lag_s * 1e9)


def read_schedule(path, n2_paths, timebase=None) -> Schedule | None:
    """The schedule at path on the time base given, or else that of the N2 files."""
    if not path:
        return None
    frame0, seq_ns = timebase or (None, None)
    if frame0 is None or seq_ns is None:
        found = n2_timebase(n2_paths)
        if found is None:
            raise ValueError("the N2 files do not record frame0_unix_ns and fpga_seq_length_ns: give --frame0-ns "
                             "and --seq-ns")
        frame0 = found[0] if frame0 is None else frame0
        seq_ns = found[1] if seq_ns is None else seq_ns
    return Schedule(load_schedule(path), frame0, seq_ns)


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


def print_checks(report: dict) -> int:
    """Print the checks, the ones not run and the ones skipped; return the exit status.

    report["not_run"] names each check that had nothing to compare (no sample, no flagged frame, no bin), and
    report["skipped"] each check the file format cannot give (CHIME's files keep no DTV counts). The status is 1
    when a check fails; otherwise 2 when a check was not run or no check was made; otherwise 0. A skipped check
    does not change the status."""
    for name, ok in report["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    for name, why in report.get("not_run", {}).items():
        print(f"NOT RUN  {name}: {why}")
    for name, why in report.get("skipped", {}).items():
        print(f"SKIP  {name}: {why}")
    if not all(report["checks"].values()):
        return 1
    return 2 if report.get("not_run") or not report["checks"] else 0


def quantiles(xs) -> dict:
    xs = np.sort(np.asarray(xs, np.float64))
    if not xs.size:
        return {}
    q = lambda p: round(float(xs[min(xs.size - 1, int(p * xs.size))]), 3)
    return dict(n=int(xs.size), p50=q(0.5), p99=q(0.99), p999=q(0.999), max=round(float(xs[-1]), 3))
