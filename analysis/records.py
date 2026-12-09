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
                r["enabled"].append(h["frac_dtv_mask_enabled"][f].astype(np.float64) if "frac_dtv_mask_enabled" in h
                                    else np.full(start.size, np.nan))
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


def state_of(enabled: float) -> str:
    return "on" if enabled >= ON else "off" if enabled <= OFF else "switched"


def tick_check(st: str, dtv: int, expected: int, pl: int, excision: bool) -> bool:
    """A bin's DTV-skipped ticks against the ticks of its skipped pairs. Mask off: none. Mask on: all of them, less
    the lost samples (they stay in the packet-loss count); under RFI frame excision a pair skipped by the RFI mask
    counts as RFI, so only the upper bound holds."""
    if st == "off":
        return dtv == 0
    low = 0 if excision else expected - pl
    return low <= dtv <= expected


def n2_timebase(paths) -> tuple[int, int] | None:
    """(frame0_unix_ns, fpga_seq_length_ns) of the N2 files, None when they do not record it."""
    import h5py
    found = set()
    for path in expand(paths):
        with h5py.File(path, "r") as h:
            if "frame0_unix_ns" in h.attrs and "fpga_seq_length_ns" in h.attrs:
                found.add((int(h.attrs["frame0_unix_ns"]), int(h.attrs["fpga_seq_length_ns"])))
    if len(found) > 1:
        raise ValueError(f"the N2 files have different time bases {sorted(found)}: give --frame0-ns and --seq-ns")
    return found.pop() if found else None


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

    - Where frac_dtv_mask_enabled is recorded, it agrees with the schedule.
    - In every N2 sample the schedule has off, no DTV-skipped ticks, on every freq loaded.
    - With metrics: kotekan has no gauge of the mask state, so the mask shows as DTV activity,
      frac_flagged_fpga_ticks_dtv > 0 or an increase of skipped_frames{reason="dtv"}. Activity seen at time t
      comes from N2 samples that ended up to lag_ns before t (for a counter, before its previous sample). No
      activity may fall wholly in a mask-off period, and each mask-on period the metrics cover shows some.
    """
    report, checks = {}, {}
    if disagreements is not None:
        checks["frac_dtv_mask_enabled agrees with the schedule"] = disagreements == 0
    off = {str(k): int(((a["schedule"] == "off") & (a["dtv"] != 0)).sum()) for k, a in n2.items()}
    report["schedule_off_samples"] = int(sum((a["schedule"] == "off").sum() for a in n2.values()))
    report["schedule_off_samples_with_dtv_skips"] = {k: v for k, v in off.items() if v}
    report["schedule_states"] = {s: int(sum((a["schedule"] == s).sum() for a in n2.values()))
                                 for s in ("on", "off", "mixed", "unscheduled")}
    checks["no DTV skips where the schedule has the mask off"] = not report["schedule_off_samples_with_dtv_skips"]
    if metrics:
        if lag_ns is None:
            longest = max((int(a["length"].max()) for a in n2.values() if a["length"].size), default=0)
            lag_ns = 2 * longest * schedule.seq_ns + 5_000_000_000
        series = defaultdict(list)
        for r in metrics:
            if r["metric"].endswith("frac_flagged_fpga_ticks_dtv") or (
                    r["metric"].endswith("skipped_frames") and r["reason"] == "dtv"):
                series[(r["metric"], r["freq_id"])].append((r["time_ns"], r["value"]))
        active = []
        for (name, _), pts in series.items():
            pts.sort()
            if name.endswith("skipped_frames"):
                active += [(t0 - lag_ns, t1) for (t0, v0), (t1, v1) in zip(pts, pts[1:]) if v1 > v0]
            else:
                active += [(t - lag_ns, t) for t, v in pts if v > 0]
        in_off = [w for w in active if schedule.times(*w) == "off"]
        times = [r["time_ns"] for r in metrics]
        covered = [(lo, hi) for lo, hi in schedule.on_blocks()
                   if times and min(times) <= lo and (hi is not None and hi <= max(times))]
        quiet = [b for b in covered if not any(lo < b[1] and hi > b[0] for lo, hi in active)]
        report["metrics"] = dict(lag_ns=lag_ns, active_samples=len(active), active_in_mask_off=in_off[:20],
                                 on_blocks_covered=len(covered), on_blocks_without_dtv_skips=quiet)
        checks["metrics: no DTV skips while the schedule has the mask off"] = not in_off
        checks["metrics: DTV skips in every mask-on period of the schedule"] = not quiet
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


def quantiles(xs) -> dict:
    xs = np.sort(np.asarray(xs, np.float64))
    if not xs.size:
        return {}
    q = lambda p: round(float(xs[min(xs.size - 1, int(p * xs.size))]), 3)
    return dict(n=int(xs.size), p50=q(0.5), p99=q(0.99), p999=q(0.999), max=round(float(xs[-1]), 3))
