# coding=utf-8
"""Fine decision v3 in exact integer arithmetic.

This module is the Python reference for the fine decision of the kernel
(PilotProxy_Compute_FineStatV3_U64, kernel core 6.0.0). For the same fine
powers, the CUDA implementation must return the same statistic. Python's
arbitrary-precision integers give the reference for the 128-bit products of
the comparison.

Statistic
---------

The input S[term, bin] holds exact uint64 fine powers, which are the
frozen fxfft256 v1 magnitudes summed over feeds. At each bin b:

    num[b] = 2 * S[target, b]
    den[b] = S[ref_lower, b] + S[ref_upper, b]

The statistic of a frame is the pair [n_peak, d_rho]: n_peak is the largest
num[b] over all 256 bins, and d_rho the den[b] of rank 63 over the 128 even
bins, zeros included. The maximum takes every bin, so the padded bins catch
a pilot between two independent bins, and the median takes the even bins,
the independent samples of the unpadded transform. There is no anchor,
search width, bulk mask or bundle rank.

Decision
--------

A frame is kept when n_peak * 2**16 <= multiplier_q16 * d_rho, and d_rho = 0
gives no decision. The kernel writes the pair, and the consumer decides
(fine_keep_v3, pilotproxy_v3_keep in cuda/pilotproxy_decision.h).
masks_from_stat decides recorded rows. A rank and an integer multiplier make
the test exact, where a float threshold on medians and interpolated quantiles
is not bit-exact across NumPy, NVCC and compiler implementations.

Words
-----

A channel's word is its fixed word (fixed_word.py), set from the residual
tolerance, the coupling and the detector geometry and bound into the bundle
by bind-fixed-words. v3_word returns the word that Kotekan's DtvRfiMask
applies to a channel.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any

import numpy as np

from pilot_proxy.fine_reduction import (
    FINE_PAD_FACTOR,
    WEIGHT_TERM_REF_LOWER,
    WEIGHT_TERM_REF_UPPER,
    WEIGHT_TERM_TARGET,
)

FINE_DECISION_VERSION = "fine_decision_v3"
FINE_BINS = 256
MULTIPLIER_Q = 16
MULTIPLIER_ONE = 1 << MULTIPLIER_Q
MAX_MULTIPLIER_Q16 = (1 << 64) - 1
ALWAYS_MASKED_Q16 = 1 << 64


def _exact_integer(value: object, *, field: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{field} must be an integer, not a boolean.")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{field} must be an integer.") from exc


@dataclass(frozen=True)
class FineRequiredMultiplier:
    """Exact Q16 keep boundary of one frame."""

    valid: bool
    n_bulk: int
    rank_bin: int
    limiting_bin: int
    multiplier_q16: int | None


# The reference median is taken over the even bins, which zero padding leaves
# as the independent samples of the unpadded transform.
V3_REFERENCE_BINS = tuple(range(0, FINE_BINS, FINE_PAD_FACTOR))
V3_RANK = (len(V3_REFERENCE_BINS) - 1) // 2


@dataclass(frozen=True)
class FineStat:
    """The statistic of fine decision v3 for one frame (kernel d_stat_out)."""

    n_peak: int        # largest num[b] = 2 S_target[b] over all 256 bins
    d_rho: int         # den of rank V3_RANK over the even bins, zeros included
    peak_bin: int      # lowest bin holding n_peak
    rank_bin: int      # lowest even bin holding d_rho


def fine_stat_v3(fine_powers: Any) -> FineStat:
    """Return the fine decision v3 statistic of one frame's exact fine powers.

    ``n_peak`` is the largest target over all 256 bins, so the padded bins catch a pilot between two
    independent bins, and ``d_rho`` the median reference over the 128 even bins, the independent samples.
    There is no anchor or search width. The GPU entry PilotProxy_Compute_FineStatV3_U64 must return the
    same ``[n_peak, d_rho]``. ``d_rho`` is zero when at least half of the even bins have no reference
    power, and the frame then has no decision.
    """
    S = np.asarray(fine_powers)
    if S.shape != (3, FINE_BINS):
        raise ValueError("fine_powers must have shape [3, 256].")
    if S.dtype != np.dtype(np.uint64):
        raise TypeError("fine_powers must have exact uint64 dtype.")
    num = [2 * int(S[WEIGHT_TERM_TARGET, b]) for b in range(FINE_BINS)]
    den = [int(S[WEIGHT_TERM_REF_LOWER, b]) + int(S[WEIGHT_TERM_REF_UPPER, b]) for b in range(FINE_BINS)]
    d_rho = sorted(den[b] for b in V3_REFERENCE_BINS)[V3_RANK]
    n_peak = max(num)
    return FineStat(n_peak=n_peak, d_rho=d_rho, peak_bin=num.index(n_peak),
                    rank_bin=next(b for b in V3_REFERENCE_BINS if den[b] == d_rho))


def fine_keep_v3(n_peak: int, d_rho: int, multiplier_q16: int) -> int | None:
    """Return 1 to keep, 0 to flag, or None when ``d_rho`` is zero (no decision).

    The frame is kept when ``n_peak * 2**16 <= multiplier_q16 * d_rho``. As in
    Kotekan's RFI mask, 1 keeps. This is pilotproxy_v3_keep in
    cuda/pilotproxy_decision.h.
    """
    mult = _exact_integer(multiplier_q16, field="multiplier_q16")
    if not 0 < mult < (1 << 64):
        raise ValueError("multiplier_q16 must be in [1, 2**64 - 1].")
    n, d = _exact_integer(n_peak, field="n_peak"), _exact_integer(d_rho, field="d_rho")
    if d == 0:
        return None
    return int(n * MULTIPLIER_ONE <= mult * d)


def fine_keep_word_v3(n_peak: int, d_rho: int) -> int | None:
    """Return the smallest Q16 word that keeps the frame.

    ``ALWAYS_MASKED_Q16`` marks a frame that no uint64 word keeps, and ``None``
    a frame with no decision (``d_rho`` zero).
    """
    n, d = _exact_integer(n_peak, field="n_peak"), _exact_integer(d_rho, field="d_rho")
    if d == 0:
        return None
    word = max(1, (n * MULTIPLIER_ONE + d - 1) // d)
    return ALWAYS_MASKED_Q16 if word > MAX_MULTIPLIER_Q16 else word


def fine_required_multiplier_q16(fine_powers: Any) -> FineRequiredMultiplier:
    """Return the exact Q16 keep boundary of one frame, with its diagnostics.

    ``ALWAYS_MASKED_Q16`` marks a frame no uint64 word keeps and ``None`` a
    frame with no decision (``d_rho`` zero).
    """
    stat = fine_stat_v3(fine_powers)
    word = fine_keep_word_v3(stat.n_peak, stat.d_rho)
    n_bulk = len(V3_REFERENCE_BINS)
    if word is None:
        return FineRequiredMultiplier(valid=False, n_bulk=n_bulk, rank_bin=-1, limiting_bin=-1, multiplier_q16=None)
    return FineRequiredMultiplier(valid=True, n_bulk=n_bulk, rank_bin=stat.rank_bin,
                                  limiting_bin=stat.peak_bin if word > 1 else -1, multiplier_q16=word)


MISSING_ROW = (1 << 64) - 1          # a block missing from a recorded window is all 0xFF bytes


def v3_word(calibration: dict) -> int:
    """Return the word that N2 (Kotekan's DtvRfiMask) applies to a fine_decision_v3 channel.

    ``cfar_multiplier_q16``, or the legacy ``power_limit_multiplier_q16`` where a bundle calibrated before
    2026-12-03 carries one (Kotekan reads it the same way). No export or bind writes that field now, and the
    validator refuses it beside a ``fixed_word`` record; it is read only so older bundles replay as they ran.
    """
    return int(calibration.get("power_limit_multiplier_q16", calibration["cfar_multiplier_q16"]))


def stat_rows(stat: Any) -> np.ndarray:
    """Return recorded ``[..., 2]`` rows as uint64, refusing what a cast would change.

    Unsigned and non-negative signed integer arrays convert as they are. Anything else must hold Python or
    NumPy integers in ``[0, 2**64 - 1]`` (a list holding ``MISSING_ROW`` reads as float64, so its integers are
    taken one by one). A fraction, a negative value or a masked array is refused: a cast turned 1.5 into 1,
    -1 into ``MISSING_ROW`` and a masked sample into a decided row.
    """
    if isinstance(stat, np.ma.MaskedArray):
        raise ValueError("stat rows must not be a masked array")
    rows = np.asarray(stat)
    if rows.dtype.kind == "i" and np.any(rows < 0):
        raise ValueError("stat rows must be integers in [0, 2**64 - 1]")
    if rows.dtype.kind not in "iu":
        values = np.asarray(stat, dtype=object)
        if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
                   and 0 <= v < (1 << 64) for v in values.flat):
            raise ValueError("stat rows must be integers in [0, 2**64 - 1]")
    rows = np.asarray(stat, dtype=np.uint64)
    if rows.shape[-1:] != (2,):
        raise ValueError("stat rows must end in [n_peak, d_rho]")
    return rows


def masks_from_stat(stat: Any, multiplier_q16: int) -> np.ndarray:
    """Return the per-block decisions of recorded ``[n_peak, d_rho]`` rows as a dtv_mask would hold them.

    1 rejects, 0 keeps and -1 marks a missing block. A row the detector did not evaluate is kept, and a
    row with ``d_rho = 0`` has no decision and is rejected, as in DtvRfiMask. The test is exact:
    floats decide every row clear of the keep boundary, and the rows near it are compared as integers.
    """
    stat = stat_rows(stat)
    word = _exact_integer(multiplier_q16, field="multiplier_q16")
    if not 0 < word < (1 << 64):
        raise ValueError("multiplier_q16 must be in [1, 2**64 - 1].")
    n, d = stat[..., 0], stat[..., 1]
    missing = (n == np.uint64(MISSING_ROW)) & (d == np.uint64(MISSING_ROW))
    unevaluated = (n == np.uint64(0)) & (d == np.uint64(MISSING_ROW))
    with np.errstate(divide="ignore", invalid="ignore"):
        lhs = n.astype(np.float64) * MULTIPLIER_ONE
        rhs = float(word) * d.astype(np.float64)
        reject = np.asarray(lhs > rhs)
        near = np.abs(lhs - rhs) <= 1e-9 * np.maximum(lhs, rhs)
    for index in np.argwhere(near):  # argwhere also takes the 0-d arrays of a single row
        index = tuple(index)
        reject[index] = int(n[index]) * MULTIPLIER_ONE > word * int(d[index])
    out = np.where(reject | (d == np.uint64(0)), 1, 0).astype(np.int8)
    out[unevaluated] = 0
    out[missing] = -1
    return out
