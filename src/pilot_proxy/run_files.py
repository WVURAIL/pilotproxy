"""Windows of a Pathfinder detect-only run, from Kotekan's recv files or from combined files.

Each X-engine half sends one frame of 1024 blocks (about 43 s) per window for each DTV product. recv writes them
in one of two layouts:

- one frame per file, with the window's fpga_seq_num, fpga_seq_time_nsec and coarse_freq as attributes of its one
  dataset. A run of several days is about 10^5 files, and opening each costs about 25 ms over NFS;
- several frames per file in arrival order, from every half, with each frame's metadata in the group
  frame_metadata (kotekan#1925, record_per_frame_metadata). The dataset attributes describe the first frame only.

combine() stacks the one-frame files of each half and product of an acquisition into one file,
<product>.<half>.combined.h5, with the per-window attributes as datasets. A window of a combined or a
several-frame file is named "<file>#<index>", so plans and records list it as they list a one-frame file.
"""
from __future__ import annotations

import glob
import hashlib
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

COMBINED = ".combined.h5"
SCHEMA = "pilotproxy-combined-dtv-v1"
WINDOW_ATTRS = ("fpga_seq_num", "fpga_seq_time_nsec")
FRAMES = "frame_metadata"
# the dataset attributes of a several-frame file that hold its first frame's values
FRAME_ATTRS = ("fpga_seq_num", "fpga_seq_time_nsec", "coarse_freq", "time_downsampling_fpga")


def _h5py():
    import h5py

    try:
        import hdf5plugin  # noqa: F401  (registers the bitshuffle filter of Kotekan's files)
    except ImportError:
        pass
    return h5py


def _codec() -> dict[str, Any]:
    """Byte shuffle and zstd, or gzip where hdf5plugin is not installed; Kotekan's files need it to be read.

    bitshuffle, as in Kotekan's files, cannot write under HDF5 2.0 with hdf5plugin 7.1 (cx50).
    """
    try:
        import hdf5plugin
    except ImportError:
        return dict(shuffle=True, compression="gzip", compression_opts=1)
    return dict(shuffle=True, **hdf5plugin.Zstd())


def _open(path: str | Path):
    """Open a run file for reading, in SWMR mode.

    Kotekan writes a several-frame file in SWMR mode, and while it is open, or after Kotekan was killed, the
    file opens only so (or after h5clear -s). Other files open in this mode as usual.
    """
    return _h5py().File(path, "r", swmr=True)


def _product(handle) -> str:
    return next(name for name in handle if name.startswith("dtv_"))


def split(spec: str | Path) -> tuple[str, int | None]:
    """Return the file and window index of a window name; the index is None for a per-window file."""
    path, mark, index = str(spec).rpartition("#")
    if mark and path.endswith(".h5") and index.isdigit():
        return path, int(index)
    return str(spec), None


def _stamp(path: str) -> tuple[int, int]:
    status = os.stat(path)
    return status.st_mtime_ns, status.st_size


@lru_cache(maxsize=None)
def _probe(path: str, stamp: tuple[int, int]) -> dict[str, Any] | None:
    """Return the dataset attributes of a one-frame file, or None for a file of several frames.

    Cached per file and modification, as several readers ask for the same file's attributes.
    """
    with _open(path) as handle:
        if FRAMES in handle:
            return None
        return dict(handle[_product(handle)].attrs)


def _single(path: str) -> dict[str, Any] | None:
    return _probe(path, _stamp(path))


@lru_cache(maxsize=64)
def _frames(path: str, stamp: tuple[int, int]):
    """Keep a several-frame file open, with each frame's first row, row count and attributes.

    Frame n covers dim[n, 0] rows of the dataset, after the rows of the frames before it. frame_metadata holds
    FPGA_SEQ_NUM but no time; the time of frame n is then the first frame's fpga_seq_time_nsec plus
    seq_length_nsec per FPGA sample after it. A frame more than the file's length before the first frame
    follows an F-engine restart, and its time is not known (-1).
    """
    handle = _open(path)
    data, meta = handle[_product(handle)], handle[FRAMES]
    rows = meta["dim"][:, 0].astype(np.int64)
    # a file still being written can hold a frame's metadata before all of its rows
    rows = rows[:int(np.searchsorted(np.cumsum(rows), data.shape[0], side="right"))]
    start = np.concatenate([[0], np.cumsum(rows)[:-1]]).astype(np.int64)
    attrs = dict(data.attrs)
    per_frame: dict[str, np.ndarray] = {}
    if "FPGA_SEQ_NUM" in meta:
        per_frame["fpga_seq_num"] = meta["FPGA_SEQ_NUM"][:len(rows)].astype(np.int64)
    if "TIME_DOWNSAMPLING_FPGA" in meta:
        per_frame["time_downsampling_fpga"] = meta["TIME_DOWNSAMPLING_FPGA"][:len(rows)].astype(np.int64)
    if "FPGA_SEQ_TIME_NSEC" in meta:
        per_frame["fpga_seq_time_nsec"] = meta["FPGA_SEQ_TIME_NSEC"][:len(rows)].astype(np.int64)
    elif {"fpga_seq_num", "fpga_seq_time_nsec", "seq_length_nsec"} <= set(attrs) and "fpga_seq_num" in per_frame:
        seq, seq0 = per_frame["fpga_seq_num"], int(attrs["fpga_seq_num"])
        span = int(rows.sum()) * int(np.ravel(attrs.get("dim_scalings", [1]))[0])
        times = int(attrs["fpga_seq_time_nsec"]) + (seq - seq0) * int(attrs["seq_length_nsec"])
        per_frame["fpga_seq_time_nsec"] = np.where(seq >= seq0 - span, times, -1)
    coarse = meta["COARSE_FREQ"][:len(rows)].astype(np.int64) if "COARSE_FREQ" in meta else None
    static = {k: v for k, v in attrs.items() if k not in FRAME_ATTRS}
    return handle, data, start, rows, static, per_frame, coarse


def _frame_file(path: str):
    return _frames(path, _stamp(path))


@lru_cache(maxsize=64)
def _combined_file(path: str, stamp: tuple[int, int]):
    """Keep a combined file open, with its dataset, static attributes and per-window attributes.

    Opening a file over NFS costs about 25 ms, so a combined file is opened once per process and modification, not
    per window. A file combined again is opened again.
    """
    handle = _open(path)
    data = handle[_product(handle)]
    return handle, data, dict(data.attrs), {name: handle[name][()] for name in WINDOW_ATTRS if name in handle}


def _combined(path: str):
    return _combined_file(path, _stamp(path))


def windows(path: str | Path) -> list[str]:
    """Return the window names of a combined or several-frame file, or the path itself for any other file.

    A window name is returned as it is. Only recv's files (dtv_<product>.<number>.h5) are opened to tell one
    frame from several, as captures of other formats pass through here too.
    """
    path = str(path)
    if split(path)[1] is not None:
        return [path]
    if path.endswith(COMBINED):
        count = _combined(path)[1].shape[0]
    elif not Path(path).name.startswith("dtv_") or _single(path) is not None:
        return [path]
    else:
        count = len(_frame_file(path)[3])
    return [f"{path}#{i}" for i in range(count)]


def read_attrs(spec: str | Path) -> dict[str, Any]:
    """Return the dataset attributes of one window, with its own fpga_seq_num and fpga_seq_time_nsec."""
    path, index = split(spec)
    if index is None:
        attrs = _single(path)
        if attrs is None:
            raise ValueError(f"{path} holds several frames; name one as {path}#<frame>")
        return dict(attrs)
    if path.endswith(COMBINED):
        _, _, static, per_window = _combined(path)
        coarse = None
    else:
        _, _, _, _, static, per_window, coarse = _frame_file(path)
    attrs = dict(static)
    for name, values in per_window.items():
        # -1 marks a window whose source recorded no such value
        if int(values[index]) >= 0:
            attrs[name] = int(values[index])
    # as in a one-frame file, a frame whose rows are all unused (negative) has no coarse_freq
    if coarse is not None and (coarse[index] >= 0).any():
        attrs["coarse_freq"] = coarse[index].astype(np.int32)
    return attrs


def read_rows(spec: str | Path, channel_id: int, max_frames: int | None = None) -> tuple[np.ndarray | None, dict]:
    """Return the per-block rows of one coarse channel in one window and the window's attributes.

    The rows are None when the window's half does not carry the channel.
    """
    path, index = split(spec)
    attrs = read_attrs(spec)
    # the attribute is dropped, or every label negative, when no row is bound
    coarse = [int(c) for c in attrs.get("coarse_freq", [])]
    if channel_id not in coarse:
        return None, attrs
    if index is not None:
        return _window(path, index, max_frames, coarse.index(channel_id)), attrs
    with _open(path) as handle:
        rows = handle[_product(handle)][:max_frames, coarse.index(channel_id)]
    return rows, attrs


def _window(path: str, index: int, max_frames: int | None = None, column: int | None = None) -> np.ndarray:
    """Return the rows of one window of a combined or several-frame file, or of one of its columns."""
    if path.endswith(COMBINED):
        data = _combined(path)[1]
        return data[index, :max_frames] if column is None else data[index, :max_frames, column]
    _, data, start, rows, _, _, _ = _frame_file(path)
    stop = start[index] + (rows[index] if max_frames is None else min(rows[index], max_frames))
    return data[start[index]:stop] if column is None else data[start[index]:stop, column]


def iter_windows(path: str | Path) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """Yield (attributes, data) of every window of a one-frame, several-frame or combined file."""
    for spec in windows(path):
        file, index = split(spec)
        if index is not None:
            block = _window(file, index)
        else:
            with _open(file) as handle:
                block = handle[_product(handle)][()]
        yield read_attrs(spec), block


def pathfinder_pairs(dtv_dir: str | Path, channels: Sequence[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {channel: (dtv_stat rows [N, 2], frame times ns [N])} from the dtv_stat files under dtv_dir.

    The files are searched recursively, in sorted order, and the windows of each channel are put in fpga_seq_num
    order. A window read twice (a per-window and a combined file) is kept once; two different windows with one
    fpga_seq_num (an F-engine resync) raise ValueError: read each acquisition on its own. A frame's time is its
    window's fpga_seq_time_nsec plus its index times word_sweep.FRAME_NS, and -1 where the window has no time.
    """
    from pilot_proxy.word_sweep import frame_times

    found: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {c: {} for c in channels}
    for path in sorted(glob.glob(os.path.join(str(dtv_dir), "**", "dtv_stat.*.h5"), recursive=True)):
        for spec in windows(path):
            for channel in channels:
                rows, attrs = read_rows(spec, channel)
                if rows is None:
                    continue
                seq = int(attrs["fpga_seq_num"])
                held = found[channel].get(seq)
                if held is not None and not np.array_equal(held[0], rows):
                    raise ValueError(f"dtv_stat windows at fpga_seq_num {seq} differ (an F-engine resync?)")
                start = attrs.get("fpga_seq_time_nsec")
                times = frame_times(start, len(rows)) if start is not None else np.full(len(rows), -1, np.int64)
                found[channel][seq] = (rows, times)
    out = {}
    for channel, held in found.items():
        seqs = sorted(held)
        out[channel] = ((np.concatenate([held[s][0] for s in seqs]), np.concatenate([held[s][1] for s in seqs]))
                        if seqs else (np.zeros((0, 2), np.uint64), np.zeros(0, np.int64)))
    return out


def v3_words(bundle_dir: str | Path | None, *, mask_control: bool = False) -> dict[int, int]:
    """Return {freq_id: word} of the bundle's fine_decision_v3 channels, the word N2 applies.

    Kotekan's DtvRfiMask decides these channels from dtv_stat, so their dtv_mask rows hold 0. The control
    is included only with ``mask_control``, as in DtvRfiMask. An empty mapping without a bundle.
    """
    import json

    from pilot_proxy.fine_decision import FINE_DECISION_VERSION, v3_word

    if not bundle_dir:
        return {}
    bundle = json.loads((Path(bundle_dir) / "pilot_profiles.json").read_text())
    words = {}
    for row in bundle["profiles"]:
        calibration = row["fine_calibration"]
        if calibration.get("decision_version") != FINE_DECISION_VERSION:
            continue
        if calibration.get("status") == "calibrated" or (calibration.get("status") == "control" and mask_control):
            words[int(row["receiver_channel_id"])] = v3_word(calibration)
    return words


def _half(coarse: list[int]) -> str:
    """Name a half by its coarse channels: the bound ones for fine powers, the first and count for the rest."""
    used = [c for c in coarse if c >= 0]
    if not used:
        return "idle"
    return "-".join(map(str, used)) if len(coarse) <= 4 else f"{used[0]}x{len(coarse)}"


def combine(acq_dir: str | Path, out_dir: str | Path, product: str, verify: bool = True) -> list[dict[str, Any]]:
    """Stack the per-window files of one product of one acquisition into one combined file per half.

    Windows are ordered by fpga_seq_time_nsec, or fpga_seq_num where no time is recorded, and keep their
    attributes as datasets. Halves are grouped by their bound channels, since kotekan#1930 labels an unused row -2
    where earlier builds wrote -1, and by their other attributes (cadence, scalings), which a combined file holds
    once. Groups that would share a file name (two layouts of one channel, or one layout at two cadences) are
    written to <half>.part<n>. A half with no bound channel (no coarse_freq, or only negative labels) is left
    out, as it holds no rows. A several-frame file (kotekan#1925) needs no combining and is left out. With verify,
    every file is reopened after the last one is written, and its windows (counter, time, source, attributes and
    rows) must be those of its sources, each source in exactly one file. Returns one summary per file written, and
    a count of each kind left out.
    """
    h5py = _h5py()
    acq_dir, out_dir = Path(acq_dir), Path(out_dir)
    sources = sorted(p for p in acq_dir.glob(f"dtv_{product}.*.h5") if not p.name.endswith(COMBINED))
    groups: dict[tuple[int, ...], list[tuple[int, int, Path]]] = defaultdict(list)
    skipped = several = 0
    for path in sources:
        attrs = _single(str(path))
        if attrs is None:
            several += 1
            continue
        coarse = tuple(int(c) if int(c) >= 0 else -1 for c in attrs.get("coarse_freq", []))
        if not any(c >= 0 for c in coarse):
            skipped += 1
            continue
        seq = int(attrs.get("fpga_seq_num", -1))
        time_ns = int(attrs.get("fpga_seq_time_nsec", -1))
        groups[coarse, _static_key(attrs)].append((time_ns, seq, path))
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [_half(list(coarse)) for coarse, _ in sorted(groups)]
    shared = {name for name in names if names.count(name) > 1}
    part: dict[str, int] = defaultdict(int)
    written, expected = [], {}
    for (coarse, _), members in sorted(groups.items()):
        timed = all(t >= 0 for t, _, _ in members)
        members.sort(key=lambda m: (m[0], m[2].name) if timed else (m[1], m[2].name))
        name = _half(list(coarse))
        if name in shared:
            part[name] += 1
            name = f"{name}.part{part[name] - 1}"
        target = out_dir / f"dtv_{product}.{name}{COMBINED}"
        tmp = target.with_suffix(".tmp")
        digest, window_digests = hashlib.sha256(), []
        with _open(members[0][2]) as first:
            data0 = first[_product(first)]
            shape, dtype, static = data0.shape, data0.dtype, {k: v for k, v in data0.attrs.items() if k not in WINDOW_ATTRS}
        with h5py.File(tmp, "w") as out:
            rows = (1, *shape)
            data = out.create_dataset(f"dtv_{product}", shape=(len(members), *shape), dtype=dtype,
                                      chunks=rows, **_codec())
            for key, value in static.items():
                data.attrs[key] = value
            out["fpga_seq_num"] = np.array([s for _, s, _ in members], np.int64)
            out["fpga_seq_time_nsec"] = np.array([t for t, _, _ in members], np.int64)
            out["source"] = np.array([m[2].name for m in members], dtype=h5py.string_dtype())
            out.attrs.update(schema=SCHEMA, product=product, acquisition=acq_dir.name, windows=len(members))
            for i, (_, _, path) in enumerate(members):
                with _open(path) as source:
                    block = source[_product(source)][()]
                if block.shape != shape or block.dtype != dtype:
                    raise ValueError(f"{path}: shape {block.shape} {block.dtype}, expected {shape} {dtype}")
                data[i] = block
                digest.update(np.ascontiguousarray(block).tobytes())
                window_digests.append(hashlib.sha256(np.ascontiguousarray(block).tobytes()).hexdigest())
        tmp.rename(target)
        expected[target] = ([(t, s, p.name, d) for (t, s, p), d in zip(members, window_digests)], static)
        written.append(dict(file=str(target), product=product, coarse_freq=list(coarse)[:8], windows=len(members),
                            data_sha256=digest.hexdigest(), verified=verify))
    if verify:
        _verify_combined(product, expected, [m[2].name for group in groups.values() for m in group])
    if skipped:
        written.append(dict(product=product, skipped_without_coarse_freq=skipped))
    if several:
        written.append(dict(product=product, skipped_several_frame_files=several))
    return written


def _static_key(attrs: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """The attributes a combined file holds once: all but the per-window counter, time and channel labels."""
    return tuple(sorted((k, repr(np.asarray(v).tolist())) for k, v in attrs.items()
                        if k not in WINDOW_ATTRS and k != "coarse_freq"))


def _verify_combined(product: str, expected: dict[Path, tuple[list, dict]], sources: list[str]) -> None:
    """Reopen every combined file after the last write and compare each window with its source."""
    seen = []
    for target, (members, static) in expected.items():
        with _h5py().File(target, "r") as out:
            data = out[f"dtv_{product}"]
            got = list(zip(out["fpga_seq_time_nsec"][()].tolist(), out["fpga_seq_num"][()].tolist(),
                           [n.decode() if isinstance(n, bytes) else str(n) for n in out["source"][()]]))
            if got != [(t, s, n) for t, s, n, _ in members] or data.shape[0] != len(members):
                raise ValueError(f"{target}: windows read back are not those of its sources")
            if _static_key(dict(data.attrs)) != _static_key(static):
                raise ValueError(f"{target}: attributes read back differ from its sources'")
            for i, (_, _, name, want) in enumerate(members):
                if hashlib.sha256(np.ascontiguousarray(data[i]).tobytes()).hexdigest() != want:
                    raise ValueError(f"{target}: window {i} ({name}) read back differs from its source")
            seen += [n for _, _, n in got]
    if sorted(seen) != sorted(sources):
        raise ValueError(f"the combined {product} files hold {len(seen)} windows of {len(sources)} sources")


def expand_paths(paths: Sequence[str]) -> list[str]:
    """Return the paths with any glob patterns expanded, in sorted order, and combined run files as their windows."""
    found = []
    for path in paths:
        for match in (sorted(glob.glob(path, recursive=True)) if glob.has_magic(path) else [path]):
            found += windows(match)
    return found


@lru_cache(maxsize=None)
def _file_info(path: str) -> tuple[int, int | None, list[int]]:
    """Return the first FPGA sequence number, its time in ns (None if not recorded) and the coarse channels of one run file."""
    attrs = read_attrs(path)
    # the attributes are dropped when every row is unused (-1)
    start = int(attrs.get("fpga_seq_num", 0))
    time_ns = attrs.get("fpga_seq_time_nsec")
    return start, None if time_ns is None else int(time_ns), [int(c) for c in attrs.get("coarse_freq", [])]


def ordered_run_files(runs: list[str]) -> list[tuple[int | None, list[int], str]]:
    """Return (first frame time in ns or None, coarse channels, path) of each run file, in recording order.

    The order is by the first frame's time when every file with data records it, so a recording that an
    F-engine restart split, which resets fpga_seq_num, keeps its order. Otherwise it is by acquisition
    directory, whose name holds the start time of its Kotekan run, then by file and window within it, the
    order recv wrote them. fpga_seq_num is not used, since it restarts near zero after an F-engine restart.
    """
    infos = [(*_file_info(path), path) for path in expand_paths(runs)]
    if all(time_ns is not None for _, time_ns, coarse, _ in infos if coarse):
        def key(item):
            return (-1 if item[1] is None else item[1], item[3])
    else:
        def key(item):
            file, index = split(item[3])
            return (str(Path(file).parent), file, -1 if index is None else index)
    return [(time_ns, coarse, path) for _, time_ns, coarse, path in sorted(infos, key=key)]
