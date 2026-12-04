# coding=utf-8
"""Read the fine-power files of a detect-only run and score their frames at the words of a bundle.

The readers of the Pathfinder run tools (run-spectrogram, the input counts). ``required_words`` gives each
frame's smallest keeping word under a decision version, exactly as the deployed integer path decides it.
"""
from __future__ import annotations

import glob
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from pilot_proxy.fine_decision import (
    FINE_DECISION_V2_VERSION,
    FINE_DECISION_V3_VERSION,
    decision_functions,
    v3_geometry,
)

Q16 = 65536
FINE_BINS = 256
# half width of the v1 and v2 target search around the anchor bin
SEARCH_HALF_WIDTH = 32
# every word from 2**63 up is reported as MAX_SCORE
MAX_SCORE = (1 << 63) - 1
# frames scored at a time
WORD_CHUNK = 65536
# relative distance within which a float word is checked with the exact products
FLOAT_MARGIN = 1e-12


def iter_run_frames(path: str | Path, channel_id: int, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield the uint64 [3, 256] fine powers of one channel from a dtv_fine_powers file of a detect-only run."""
    yield from run_rows(path, channel_id, max_frames)


def run_rows(path: str | Path, channel_id: int, max_frames: int | None = None) -> np.ndarray:
    """Return the uint64 [N, 3, 256] tested fine powers of one channel from a dtv_fine_powers file."""
    from pilot_proxy.run_files import read_rows

    rows, _ = read_rows(path, channel_id, max_frames)
    if rows is None:
        return np.empty((0, 3, FINE_BINS), np.uint64)
    # zeros were not tested, and 0xFF fills a block missing from the concat window
    missing = np.iinfo(np.uint64).max
    return rows[rows.any(axis=(1, 2)) & ~(rows == missing).all(axis=(1, 2))]


def _exact_word(fine: np.ndarray, *, anchor_bin: int, bulk: np.ndarray, rank: int, decision_version: str) -> int:
    _, required = decision_functions(decision_version)
    result = required(
        np.ascontiguousarray(fine), anchor_bin=anchor_bin, designated_half_width=SEARCH_HALF_WIDTH,
        bulk_mask=bulk, cfar_rank=rank)
    return -1 if not result.valid or result.multiplier_q16 is None else min(int(result.multiplier_q16), MAX_SCORE)


def _float_words(fines: np.ndarray, *, anchor_bin: int, bulk: np.ndarray, rank: int,
                 decision_version: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the keep words of a decision version from float powers, and the frames too close to call."""
    unchecked = {FINE_DECISION_V2_VERSION: _float_words_v2_unchecked,
                 FINE_DECISION_V3_VERSION: _float_words_v3_unchecked}.get(decision_version, _float_words_unchecked)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return unchecked(fines, anchor_bin=anchor_bin, bulk=bulk, rank=rank)


def _float_words_unchecked(fines: np.ndarray, *, anchor_bin: int, bulk: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    num = 2.0 * fines[:, 0].astype(np.float64)
    den = fines[:, 1].astype(np.float64) + fines[:, 2].astype(np.float64)
    usable = den > 0
    ratio = np.where(usable, num / np.where(usable, den, 1.0), np.inf)
    background = np.sort(ratio[:, np.flatnonzero(bulk)], axis=1)
    count = np.count_nonzero(usable[:, bulk], axis=1)
    valid = rank < count
    r = background[:, rank]
    # a neighbour within the margin could be the exact rank value
    close = np.zeros(len(fines), bool)
    if rank > 0:
        close |= background[:, rank] - background[:, rank - 1] <= FLOAT_MARGIN * r
    if rank + 1 < background.shape[1]:
        close |= background[:, rank + 1] - r <= FLOAT_MARGIN * r

    search = (anchor_bin + np.arange(-SEARCH_HALF_WIDTH, SEARCH_HALF_WIDTH + 1)) % FINE_BINS
    fires = usable[:, search] & (num[:, search] > 0)
    x = np.where(fires, ratio[:, search], 0.0).max(axis=1) * Q16 / r
    always = fires.any(axis=1) & (r == 0)
    # every word from 2**63 up is reported as MAX_SCORE
    huge = always | (x > 2.0**63 * (1 + FLOAT_MARGIN))
    x = np.where(huge | ~fires.any(axis=1), 1.0, x)
    # the ceiling of a value this close to an integer needs the exact products
    close |= ~huge & fires.any(axis=1) & (np.abs(x - np.rint(x)) <= FLOAT_MARGIN * x)
    words = np.maximum(np.ceil(x), 1.0)
    huge |= words >= 2.0**63
    out = np.where(huge, MAX_SCORE, np.where(huge, 1.0, words).astype(np.int64))
    out = np.where(valid, out, -1)
    return out, close & valid


def _float_words_v2_unchecked(fines: np.ndarray, *, anchor_bin: int, bulk: np.ndarray,
                              rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Version 2: the largest target in the search over the reference of rank `rank` in the background."""
    num = 2.0 * fines[:, 0].astype(np.float64)
    den = fines[:, 1].astype(np.float64) + fines[:, 2].astype(np.float64)
    usable = den > 0
    # a background bin with no reference power holds no rank
    background = np.sort(np.where(usable, den, np.inf)[:, np.flatnonzero(bulk)], axis=1)
    valid = rank < np.count_nonzero(usable[:, bulk], axis=1)
    r = background[:, rank]
    close = np.zeros(len(fines), bool)
    if rank > 0:
        close |= background[:, rank] - background[:, rank - 1] <= FLOAT_MARGIN * r
    if rank + 1 < background.shape[1]:
        close |= background[:, rank + 1] - r <= FLOAT_MARGIN * r

    search = (anchor_bin + np.arange(-SEARCH_HALF_WIDTH, SEARCH_HALF_WIDTH + 1)) % FINE_BINS
    x = num[:, search].max(axis=1) * Q16 / np.where(valid, r, 1.0)
    huge = x > 2.0**63 * (1 + FLOAT_MARGIN)
    # the ceiling of a value this close to an integer needs the exact products
    close |= ~huge & (np.abs(x - np.rint(x)) <= FLOAT_MARGIN * x)
    words = np.maximum(np.ceil(np.where(huge, 1.0, x)), 1.0)
    huge |= words >= 2.0**63
    out = np.where(huge, MAX_SCORE, np.where(huge, 1.0, words).astype(np.int64))
    out = np.where(valid, out, -1)
    return out, close & valid


def _float_words_v3_unchecked(fines: np.ndarray, *, anchor_bin: int, bulk: np.ndarray,
                              rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Version 3: the largest target of all 256 bins over the median reference of the even bins.

    Every bin is searched and the median takes the even bins at rank 63, zeros included, so `anchor_bin`,
    `bulk` and `rank` are not read. A frame whose median reference is zero has no decision.
    """
    even, rank = v3_geometry()
    num = 2.0 * fines[:, 0].astype(np.float64)
    den = fines[:, 1].astype(np.float64) + fines[:, 2].astype(np.float64)
    background = np.sort(den[:, np.flatnonzero(even)], axis=1)
    r = background[:, rank]
    valid = r > 0
    close = (background[:, rank] - background[:, rank - 1] <= FLOAT_MARGIN * r)
    close |= background[:, rank + 1] - r <= FLOAT_MARGIN * r

    x = num.max(axis=1) * Q16 / np.where(valid, r, 1.0)
    huge = x > 2.0**63 * (1 + FLOAT_MARGIN)
    # the ceiling of a value this close to an integer needs the exact products
    close |= ~huge & (np.abs(x - np.rint(x)) <= FLOAT_MARGIN * x)
    words = np.maximum(np.ceil(np.where(huge, 1.0, x)), 1.0)
    huge |= words >= 2.0**63
    out = np.where(huge, MAX_SCORE, np.where(huge, 1.0, words).astype(np.int64))
    out = np.where(valid, out, -1)
    return out, close & valid


def required_words(fines: Sequence[np.ndarray] | np.ndarray, *, anchor_bin: int, bulk: np.ndarray, rank: int,
                   decision_version: str) -> np.ndarray:
    """Return each frame's smallest keeping word, -1 where the rank has too little support.

    Equal to the exact keep boundary of the decision version on every frame. Float powers score
    most frames, and a frame whose rank value or word falls within FLOAT_MARGIN of a tie or an
    integer is scored exactly.
    """
    decision_functions(decision_version)
    bulk = np.asarray(bulk, dtype=bool)
    words = np.empty(len(fines), dtype=np.int64)
    for lo in range(0, len(fines), WORD_CHUNK):
        chunk = np.asarray(fines[lo:lo + WORD_CHUNK], dtype=np.uint64).reshape(-1, 3, FINE_BINS)
        part, close = _float_words(chunk, anchor_bin=anchor_bin, bulk=bulk, rank=rank,
                                   decision_version=decision_version)
        for i in np.flatnonzero(close):
            part[i] = _exact_word(chunk[i], anchor_bin=anchor_bin, bulk=bulk, rank=rank,
                                  decision_version=decision_version)
        words[lo:lo + len(chunk)] = part
    return words


def expand_paths(paths: Sequence[str]) -> list[str]:
    """Return the paths with any glob patterns expanded, in sorted order, and combined run files as their windows."""
    from pilot_proxy.run_files import windows

    found = []
    for path in paths:
        for match in (sorted(glob.glob(path, recursive=True)) if glob.has_magic(path) else [path]):
            found += windows(match)
    return found


def bundle_rows(bundle: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(row["physical_channel"]): row for row in bundle["profiles"]}


@lru_cache(maxsize=None)
def _file_info(path: str) -> tuple[int, int | None, list[int]]:
    """Return the first FPGA sequence number, its time in ns (None if not recorded) and the coarse channels of one run file."""
    from pilot_proxy.run_files import read_attrs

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
    from pilot_proxy.run_files import split

    infos = [(*_file_info(path), path) for path in expand_paths(runs)]
    if all(time_ns is not None for _, time_ns, coarse, _ in infos if coarse):
        def key(item):
            return (-1 if item[1] is None else item[1], item[3])
    else:
        def key(item):
            file, index = split(item[3])
            return (str(Path(file).parent), file, -1 if index is None else index)
    return [(time_ns, coarse, path) for _, time_ns, coarse, path in sorted(infos, key=key)]
