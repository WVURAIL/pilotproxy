"""Full-power score reduction for fine-detector validation studies.

The fine statistic is that of fine decision v3. For each frame, ``n_peak`` is
the largest ``2 S_target[b]`` over all 256 bins, and ``d_rho`` the reference
power ``S_lo[b] + S_up[b]`` of rank ``V3_RANK`` (63) over the 128 even bins,
zeros included. The response is ``n_peak / d_rho``, and a frame with
``d_rho = 0`` has no decision. No thresholds are fitted here, and every input
frame is kept in the output. The exact keep word of the fixed stage is formed
in arbitrary-precision integers (``fine_decision.fine_keep_word_v3``). The
conversion of the fixed powers to float is a separate ablation and is never
used for the Q16 decision. The fine ratio cancels a common weight-norm
correction. Coarse ratios require an explicit positive ``mu0`` from the
caller.
"""
from __future__ import annotations

from numbers import Real

import numpy as np

from pilot_proxy.fine_decision import (
    ALWAYS_MASKED_Q16,
    FINE_BINS,
    V3_RANK,
    V3_REFERENCE_BINS,
    fine_keep_word_v3,
    fine_stat_v3,
)

EVEN_BINS = np.asarray(V3_REFERENCE_BINS, dtype=np.int64)


def _powers(values, *, fixed):
    values = np.asarray(values)
    if values.ndim != 3 or values.shape[1:] != (3, FINE_BINS):
        raise ValueError("powers must have shape [frames,3,256]")
    if fixed:
        if values.dtype != np.dtype(np.uint64):
            raise TypeError("fixed powers must have exact uint64 dtype")
    else:
        if values.dtype.kind not in "fiu":
            raise TypeError("floating powers must contain real numeric values")
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("powers must be finite and nonnegative; no rows are dropped")
    return values


def _float_ratios(values):
    """Float power-ratio arithmetic without overflowing reference addition."""
    target, lower, upper = (values[:, k].astype(np.float64) for k in range(3))
    maximum_reference = np.maximum(lower, upper)
    positive = maximum_reference > 0
    # The three powers are scaled together by the larger reference. This keeps
    # the ratio and avoids the uint64 sum wrap and float overflow at large
    # finite powers.
    ratio = np.zeros_like(target)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        denominator = np.divide(lower, maximum_reference, where=positive,
                                out=np.zeros_like(lower))
        denominator += np.divide(upper, maximum_reference, where=positive,
                                 out=np.zeros_like(upper))
        numerator = np.divide(target, maximum_reference, where=positive,
                              out=np.zeros_like(target))
        np.divide(numerator, denominator / 2.0, where=positive, out=ratio)
    return ratio, positive


def _coarse(values, n, mu0, *, fixed):
    if isinstance(mu0, (bool, np.bool_)) or not isinstance(mu0, Real):
        raise TypeError("mu0 must be real")
    mu0 = float(mu0)
    if not np.isfinite(mu0) or mu0 <= 0:
        raise ValueError("mu0 must be finite and positive")
    if values is None:
        return {}
    values = np.asarray(values)
    if values.shape != (n, 3):
        raise ValueError("coarse_powers must have shape [frames,3]")
    if fixed:
        if values.dtype != np.dtype(np.uint64):
            raise TypeError("fixed coarse powers must have exact uint64 dtype")
    elif values.dtype.kind not in "fiu":
        raise TypeError("coarse powers must contain real numeric values")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("coarse powers must be finite and nonnegative")
    ratio, valid = _float_ratios(values[:, :, None])
    return {"coarse_ratio": ratio[:, 0] / mu0, "coarse_valid": valid[:, 0], "mu0": mu0}


def float_scores(powers, *, coarse_powers=None, mu0=1.0):
    """Return the floating v3 responses [frames] and explicit validity.

    The three powers of a frame are scaled together by their largest value,
    so ``2 S_target`` and ``S_lo + S_up`` cannot overflow. A frame with
    ``d_rho = 0`` is invalid and has a NaN response. ``peak_bin`` is the
    lowest bin holding ``n_peak`` and ``rank_bin`` the lowest even bin holding
    ``d_rho``.
    """
    powers = _powers(powers, fixed=False)
    n = len(powers)
    values = powers.astype(np.float64)
    scale = values.max(axis=(1, 2), initial=0.0)
    scale = np.where(scale > 0, scale, 1.0)[:, None]
    num = 2.0 * (values[:, 0] / scale)
    den = values[:, 1] / scale + values[:, 2] / scale
    n_peak = num.max(axis=1, initial=0.0)
    peak_bin = np.argmax(num, axis=1) if n else np.zeros(0, dtype=np.int64)
    even = den[:, EVEN_BINS]
    d_rho = np.sort(even, axis=1)[:, V3_RANK] if n else np.zeros(0)
    rank_bin = EVEN_BINS[np.argmax(even == d_rho[:, None], axis=1)] if n else np.zeros(0, dtype=np.int64)
    valid = d_rho > 0
    response = np.full(n, np.nan)
    np.divide(n_peak, d_rho, out=response, where=valid)
    return {
        "response": response,
        "valid": valid,
        "peak_bin": peak_bin.astype(np.int64),
        "rank_bin": np.where(valid, rank_bin, -1).astype(np.int64),
        "zero_reference_bins": np.count_nonzero(den == 0, axis=1),
        **_coarse(coarse_powers, n, mu0, fixed=False),
    }


def fixed_scores(powers, *, coarse_powers=None, mu0=1.0):
    """Reduce exact uint64 powers to the smallest Q16 word that keeps each frame.

    ``required_q16`` [frames] stores 1..2**64-1 for a finite keep word. Zero
    encodes either no decision (valid=False, always_masked=False) or logical
    2**64 (valid=True, always_masked=True), so the flags must be kept with it.
    ``fixed_float_response`` is a float ablation of the same powers and is
    reported on its own.
    """
    powers = _powers(powers, fixed=True)
    n = len(powers)
    required = np.zeros(n, dtype=np.uint64)
    always = np.zeros(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    rank_bins = np.full(n, -1, dtype=np.int64)
    peak_bins = np.zeros(n, dtype=np.int64)
    zero_reference = np.count_nonzero((powers[:, 1] == 0) & (powers[:, 2] == 0), axis=1)
    for row_index, row in enumerate(powers):
        stat = fine_stat_v3(row)
        peak_bins[row_index] = stat.peak_bin
        word = fine_keep_word_v3(stat.n_peak, stat.d_rho)
        if word is None:
            continue
        valid[row_index] = True
        rank_bins[row_index] = stat.rank_bin
        if word == ALWAYS_MASKED_Q16:
            always[row_index] = True
        else:
            required[row_index] = word
    floating = float_scores(powers)
    if not np.array_equal(valid, floating["valid"]):
        raise AssertionError("float and exact reference validity differ")
    return {
        "required_q16": required,
        "always_masked": always,
        "valid": valid,
        "peak_bin": peak_bins,
        "rank_bin": rank_bins,
        "zero_reference_bins": zero_reference,
        "fixed_float_response": floating["response"],
        "fixed_float_rank_bin": floating["rank_bin"],
        **_coarse(coarse_powers, n, mu0, fixed=True),
    }


def decode_requirements(required_q16, always_masked, valid):
    """Return the logical requirements as object integers of the same shape, and refuse invalid rows."""
    encoded = np.asarray(required_q16)
    always = np.asarray(always_masked)
    usable = np.asarray(valid)
    if encoded.dtype != np.dtype(np.uint64):
        raise TypeError("encoded requirements must have uint64 dtype")
    if always.dtype != np.dtype(bool) or usable.dtype != np.dtype(bool):
        raise TypeError("requirement flags must be Boolean")
    if encoded.shape != always.shape or encoded.shape != usable.shape:
        raise ValueError("requirement arrays must have matching shapes")
    if not usable.all():
        raise ValueError("frames without a decision must be reported before calibration; no rows are dropped")
    if np.any((encoded == 0) != always):
        raise ValueError("sentinel flag must correspond exactly to encoded zero")
    result = encoded.astype(object)
    result[always] = ALWAYS_MASKED_Q16
    return result
