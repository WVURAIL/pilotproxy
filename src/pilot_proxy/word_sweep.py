"""Kept fraction against the word, from recorded fine decision v3 pairs [n_peak, d_rho].

A frame is kept at word u when n_peak * 2**16 <= u * d_rho (fine_keep_v3; 1 keeps). Its keep word is the smallest
word that keeps it, ceil(2**16 n_peak / d_rho) and at least 1 (fine_keep_word_v3), so the frame is kept at every
word from its keep word up. The fraction of frames kept at u is then the fraction of keep words at or below u.
The rows of dtv_stat that are not a test follow masks_from_stat:

- [0, 2**64 - 1], a row the detector did not test, is kept at every word (keep word NOT_TESTED);
- d_rho = 0, a frame with no decision, is rejected at every word (keep word NEVER);
- [2**64 - 1, 2**64 - 1], a block missing from a recorded window, is not a frame (keep word MISSING).

The kept fraction counts the frames present, so at a word u it equals the fraction of 0s in masks_from_stat(stat, u).
"""
from __future__ import annotations

import numpy as np

from pilot_proxy.fine_decision import MISSING_ROW, MULTIPLIER_ONE, stat_rows

MISSING = -1
NOT_TESTED = 0
NEVER = np.iinfo(np.int64).max     # also any keep word of 2**63 or more, far above every word in use
# one detector frame: 8192 samples of 5.12 us on the Pathfinder, 16384 of 2.56 us on the CHIME upgrade
FRAME_NS = 41_943_040
HOUR_NS = 3_600_000_000_000
# DRAO longitude (east positive), for local mean solar time (dissertation scripts/sun.py)
DRAO_LON_DEG = -119.6236


def keep_words(stat) -> np.ndarray:
    """Return the int64 keep word of each recorded row [..., 2], with MISSING, NOT_TESTED and NEVER as above.

    The word is exact. Floats give every row whose ratio is clear of an integer, and the rows near one are
    computed with integers, as in masks_from_stat.
    """
    stat = stat_rows(stat)
    n, d = stat[..., 0], stat[..., 1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = n.astype(np.float64) * MULTIPLIER_ONE / d.astype(np.float64)
        near = np.abs(ratio - np.round(ratio)) <= 1e-9 * np.maximum(ratio, 1.0)
        out = np.where(ratio < 2.0**62, np.ceil(ratio), 0).astype(np.int64)
    out[ratio >= 2.0**62] = NEVER
    for index in np.argwhere(near & (d != 0)):  # argwhere also takes the 0-d arrays of a single row
        index = tuple(index)
        word = (int(n[index]) * MULTIPLIER_ONE + int(d[index]) - 1) // int(d[index])
        out[index] = min(word, NEVER)
    out = np.asarray(np.maximum(out, 1))
    out[d == 0] = NEVER
    out[(n == 0) & (d == np.uint64(MISSING_ROW))] = NOT_TESTED
    out[(n == np.uint64(MISSING_ROW)) & (d == np.uint64(MISSING_ROW))] = MISSING
    return out


def kept_counts(words, grid) -> tuple[np.ndarray, int]:
    """Return the frames kept at each word of the grid, and the frames present (keep word not MISSING)."""
    present = np.sort(np.asarray(words, dtype=np.int64)[np.asarray(words) != MISSING])
    grid = np.asarray(grid, dtype=np.int64)
    if grid.size and (grid.min() < 1 or grid.max() >= NEVER):
        raise ValueError(f"grid words must be in [1, {NEVER - 1}]: NEVER marks frames no word keeps")
    return np.searchsorted(present, grid, side="right"), int(present.size)


def kept_fraction(words, grid) -> np.ndarray:
    """Return the fraction of the present frames kept at each word of the grid (NaN with no frame present)."""
    kept, present = kept_counts(words, grid)
    return kept / present if present else np.full(np.shape(grid), np.nan)


def frame_times(window_ns: int, frames: int, frame_ns: int = FRAME_NS) -> np.ndarray:
    """Return the UNIX ns of each frame of a window that starts at window_ns."""
    return int(window_ns) + np.arange(frames, dtype=np.int64) * frame_ns


def utc_hours(times_ns) -> np.ndarray:
    """Return the UTC hour of day of each time, -1 where the time is not known (negative)."""
    times = np.asarray(times_ns, dtype=np.int64)
    return np.where(times >= 0, (times // HOUR_NS) % 24, -1)


def nights(times_ns, lon_deg: float = DRAO_LON_DEG) -> np.ndarray:
    """Return the night of each time, as the date (YYYY-MM-DD) of its evening, or "" where the time is not known.

    A night runs from local mean solar noon at DRAO to the next, so each frame falls in one night and the
    night's dark hours are in the middle of it.
    """
    times = np.asarray(times_ns, dtype=np.int64)
    days = (times + int(round((lon_deg / 15.0 - 12.0) * HOUR_NS))) // (24 * HOUR_NS)
    labels = days.astype("datetime64[D]").astype(str)
    labels[times < 0] = ""
    return labels


def word_grid(start: int, stop: int, step: int, extra=()) -> np.ndarray:
    """Return the words start, start + step, ... up to stop, with the extra words, sorted and unique."""
    if not 1 <= start <= stop or step < 1:
        raise ValueError("the word grid needs 1 <= start <= stop and step >= 1")
    return np.unique(np.concatenate([np.arange(start, stop + 1, step, dtype=np.int64),
                                     np.asarray(list(extra), dtype=np.int64)]))
