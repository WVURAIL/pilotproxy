#!/usr/bin/env python3
# coding=utf-8
"""
Pure-NumPy reference implementation for the local-reference detector kernel.

The packed samples and weights are reduced to exact int32 matched-filter row
projections ``z[n, m]``, which the frozen fxfft256 turns into the fine power
spectra ``S[n, f]``, summed over streams. The packed references below compute
this chain exactly in integers, so a CPU-only sweep has the kernel's semantics.
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np

INT4_COMPONENT_BITS = 4
INT8_COMPONENT_BITS = 8
REFERENCE_WEIGHT_TERMS = 3
REFERENCE_TARGET_TERM_INDEX = 0
REFERENCE_LOWER_TERM_INDEX = 1
REFERENCE_UPPER_TERM_INDEX = 2
FINE_WINDOWS_PER_STREAM = 128  # the frozen fxfft256 input length


def packed_dtype_for_component_bits(bits: int) -> np.dtype:
    """Return a packed integer dtype for a per-component bit depth."""
    if isinstance(bits, (bool, np.bool_)):
        raise TypeError("component bit depth must be an integer, not a boolean.")
    try:
        bits = operator.index(bits)
    except TypeError as exc:
        raise TypeError("component bit depth must be an integer.") from exc
    if bits == INT4_COMPONENT_BITS:
        return np.dtype(np.int8)
    if bits == INT8_COMPONENT_BITS:
        return np.dtype(np.int16)
    raise ValueError(f"Unsupported component bit depth: {bits}. Expected 4 or 8.")


def quantize_complex_numpy(
    data: np.ndarray,
    bits: int,
    scale: float,
) -> np.ndarray:
    """Quantize complex data to packed integer format (NumPy version)."""
    if data.ndim != 2:
        raise ValueError(f"data must be 2D (M, K). Got shape {data.shape}.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("quantization scale must be positive and finite.")
    if not np.all(np.isfinite(data)):
        raise ValueError("quantization samples must be finite.")
    packed_dtype = packed_dtype_for_component_bits(bits)
    bits = operator.index(bits)
    max_int = (1 << (bits - 1)) - 1
    mask = (1 << bits) - 1

    r = np.asarray(
        np.clip(np.round(data.real * scale), -max_int, max_int),
        dtype=np.int32,
    )
    i = np.asarray(
        np.clip(np.round(data.imag * scale), -max_int, max_int),
        dtype=np.int32,
    )
    packed = np.asarray((r << bits) | (i & mask), dtype=packed_dtype)
    return np.ascontiguousarray(packed)


def unpack_packed_complex(
    packed: np.ndarray,
    bits: int,
    *,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Unpack packed integer samples to a complex array."""
    packed_dtype = packed_dtype_for_component_bits(bits)
    bits = operator.index(bits)
    p = np.asarray(packed, dtype=packed_dtype).astype(np.int32, copy=False)
    mask = (1 << bits) - 1
    sign_bit = 1 << (bits - 1)

    real = p >> bits
    imag_raw = p & mask
    imag = np.where(imag_raw & sign_bit, imag_raw - (1 << bits), imag_raw)

    return real.astype(dtype) + 1j * imag.astype(dtype)  # type: ignore[arg-type]


def fine_powers_cpu_reference_packed(
    packed_samples: np.ndarray,
    packed_weights: np.ndarray,
    bits: int,
) -> np.ndarray:
    """Return the kernel's exact fine powers from packed samples and weights.

    The exact row projections
    (:func:`matched_filter_row_projections_cpu_reference_packed`) go through
    the frozen fxfft256 (:func:`pilot_proxy.fxfft.fine_power_fx`), summed over
    streams. Returns ``uint64[3, 256]``. As in the kernel entry point, the
    stream count is ``rows // 128``, and a row count that is not a whole
    number of 128-window streams raises ValueError.
    """
    from pilot_proxy.fxfft import fine_power_fx

    rows = int(np.asarray(packed_samples).shape[0]) if np.ndim(packed_samples) == 2 else -1
    if rows <= 0 or rows % FINE_WINDOWS_PER_STREAM != 0:
        raise ValueError(
            "fine powers are defined over whole 128-window streams: the "
            f"packed row count ({rows}) must be a positive multiple of "
            f"{FINE_WINDOWS_PER_STREAM}."
        )
    projections = matched_filter_row_projections_cpu_reference_packed(
        packed_samples, packed_weights, bits
    )
    return fine_power_fx(
        projections.astype(np.int64),
        num_streams=rows // FINE_WINDOWS_PER_STREAM,
        windows_per_stream=FINE_WINDOWS_PER_STREAM,
        num_weight_terms=REFERENCE_WEIGHT_TERMS,
    )


def matched_filter_row_projections_cpu_reference_packed(
    packed_samples: np.ndarray,
    packed_weights: np.ndarray,
    bits: int,
) -> np.ndarray:
    """Return the kernel's exact integer matched-filter row projections.

    The result has shape ``[terms, rows, 2]`` and dtype ``int32``. Its
    arithmetic and layout are the CPU specification for
    ``PilotProxy_Compute_RowSums_I32``. The packed signed components are
    sign-extended, each row is dotted with the conjugated weight vector, and
    the real and imaginary integer sums are kept as two components. This
    public reference is used by the synthetic sensitivity ablations as the
    boundary between input/weight quantization and the frozen fixed-point
    fine transform.
    """
    samples = np.asarray(packed_samples)
    weights = np.asarray(packed_weights)
    if samples.ndim != 2:
        raise ValueError(
            f"packed_samples must be 2D (rows, K). Got shape {samples.shape}."
        )
    if weights.ndim != 2:
        raise ValueError(
            f"packed_weights must be 2D (terms, K). Got shape {weights.shape}."
        )
    if weights.shape[0] != REFERENCE_WEIGHT_TERMS:
        raise ValueError("packed_weights must have N=3 (target, ref+, ref-).")
    if samples.shape[1] != weights.shape[1]:
        raise ValueError("packed sample and weight K dimensions must match.")

    x = unpack_packed_complex(samples, bits, dtype=np.int64)
    w = unpack_packed_complex(weights, bits, dtype=np.int64)
    xr = np.asarray(x.real, dtype=np.int64)
    xi = np.asarray(x.imag, dtype=np.int64)
    wr = np.asarray(w.real, dtype=np.int64)
    wi = np.asarray(w.imag, dtype=np.int64)

    # z[n, m] = sum_k x[m, k] * conj(w[n, k]). The einsums are exact in int64
    # for integer inputs, and the int4, K <= 128 bound of the detector fits
    # int32.
    real = np.einsum("mk,nk->nm", xr, wr, optimize=True)
    real += np.einsum("mk,nk->nm", xi, wi, optimize=True)
    imag = np.einsum("mk,nk->nm", xi, wr, optimize=True)
    imag -= np.einsum("mk,nk->nm", xr, wi, optimize=True)
    out = np.stack((real, imag), axis=-1)
    info = np.iinfo(np.int32)
    if np.any(out < info.min) or np.any(out > info.max):
        raise OverflowError("matched-filter row projection exceeds int32.")
    return np.ascontiguousarray(out.astype(np.int32))
