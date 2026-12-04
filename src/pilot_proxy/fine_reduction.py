# coding=utf-8
"""Time-coherent fine reduction over exact kernel row sums.

Stage 1 (CUDA or reference) emits exact int32 complex row sums
``z[n, m]`` for every weight term ``n`` and detector row ``m``. Rows are
term-major and stream-major, with re and im interleaved (see
``PilotProxy_Compute_RowSums_I32`` in ``cuda/pilotproxy_detector.h``). This
module is stage 2:

1. the rows of each term are reshaped to
   ``[num_streams, windows_per_stream]``, with no gather since the rows
   are stream-major,
2. an FFT is taken along the window axis with ``FINE_PAD_FACTOR``x zero
   padding,
3. the spectra are squared and summed incoherently over streams to give
   ``S[n, b]``,
4. the fine-bin statistic ``F2[b] = 2 S_t[b] / (S_l[b] + S_u[b])`` is
   formed.

In deployment, the transform is the frozen fixed-point ``fxfft256``
(:func:`pilot_proxy.fxfft.fine_power_fx`), the reference for
``PilotProxy_Compute_FinePowers_U64``.

:func:`fine_reduce` is the float prototype (``numpy.fft`` or
``cupy.fft``), and the deployed statistic is the fixed-point one above.
For the float prototype only, the Parseval identity
``sum_b S[n, b] == pad * windows * sum_m |z[n, m]|^2`` holds, and it is
checked at ULP tolerance in its own tests.

The float prototype runs on either backend, selected with ``xp=numpy``
(default) or ``xp=cupy``. Its integer row energies are computed with
integer dtypes on both backends. Under numpy, the FFTs use complex128
(the prototype and parity reference), and under cupy they use complex64
(production). The GPU result is compared with the prototype at ULP
tolerance in the CUDA test
``test_cupy_fine_reduction_matches_float64_prototype_within_ulp_gate``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

FINE_PAD_FACTOR = 2
CFAR_DEFAULT_GUARD_FINE_BINS = 1

WEIGHT_TERM_TARGET = 0
WEIGHT_TERM_REF_LOWER = 1
WEIGHT_TERM_REF_UPPER = 2


def fine_bin_count(windows_per_stream: int, pad_factor: int = FINE_PAD_FACTOR) -> int:
    return int(pad_factor) * int(windows_per_stream)


def fine_bin_frequencies_hz(
    windows_per_stream: int,
    envelope_rate_hz: float,
    pad_factor: int = FINE_PAD_FACTOR,
) -> np.ndarray:
    """Centered fine-bin envelope frequencies (Hz) for the padded FFT."""
    p2 = fine_bin_count(windows_per_stream, pad_factor)
    bins = np.arange(p2)
    centered = ((bins + p2 // 2) % p2) - p2 // 2
    return centered * (float(envelope_rate_hz) / p2)


def independent_bin_mask(
    num_bins: int,
    *,
    pad_factor: int = FINE_PAD_FACTOR,
    designated_bins: Sequence[int] = (),
    guard_fine_bins: int = CFAR_DEFAULT_GUARD_FINE_BINS,
    census_excluded_bins: Sequence[int] = (),
) -> np.ndarray:
    """Return the boolean mask of independent, non-designated, non-excluded fine bins.

    Zero padding correlates adjacent bins, so every ``pad_factor``-th bin is
    taken as an independent sample of the underlying ``windows``-point
    spectrum.
    Designated bins are removed together with ``guard_fine_bins`` unpadded
    fine bins (``guard_fine_bins * pad_factor`` padded bins) on each side.
    """
    n = int(num_bins)
    mask = np.zeros(n, dtype=bool)
    mask[:: int(pad_factor)] = True
    guard = int(guard_fine_bins) * int(pad_factor)
    for b in designated_bins:
        lo = int(b) - guard
        hi = int(b) + guard
        idx = np.arange(lo, hi + 1) % n
        mask[idx] = False
    for b in census_excluded_bins:
        mask[int(b) % n] = False
    return mask


@dataclass
class FineReductionResult:
    """Per-frame products of the float prototype."""

    fine_power: np.ndarray  # [num_weight_terms, num_bins] float
    fine_power_ratio: np.ndarray  # [num_bins] float
    num_streams: int
    windows_per_stream: int
    pad_factor: int

    @property
    def num_bins(self) -> int:
        return int(self.fine_power_ratio.shape[-1])


def _as_complex_rows(matched_filter_row_projections: Any, num_weight_terms: int, xp: Any) -> Any:
    """Normalize kernel or reference output to complex [terms, rows] or integer [terms, rows, 2]."""
    arr = xp.asarray(matched_filter_row_projections)
    if arr.dtype.kind == "c":
        if arr.ndim != 2 or arr.shape[0] != int(num_weight_terms):
            raise ValueError(
                "complex row sums must have shape [num_weight_terms, rows]."
            )
        return arr
    if arr.ndim == 1:
        if arr.size % (2 * int(num_weight_terms)) != 0:
            raise ValueError("flat row sums size must be terms * rows * 2.")
        arr = arr.reshape(int(num_weight_terms), -1, 2)
    if arr.ndim != 3 or arr.shape[0] != int(num_weight_terms) or arr.shape[-1] != 2:
        raise ValueError(
            "integer row sums must have shape [num_weight_terms, rows, 2]."
        )
    return arr


def fine_reduce(
    matched_filter_row_projections: Any,
    *,
    num_streams: int,
    windows_per_stream: int,
    num_weight_terms: int = 3,
    pad_factor: int = FINE_PAD_FACTOR,
    xp: Any = np,
) -> FineReductionResult:
    """Reduce row sums to fine-bin spectra and the fine statistic (float prototype).

    ``matched_filter_row_projections`` accepts the kernel's flat int32
    buffer, an ``[terms, rows, 2]`` integer array, or a complex
    ``[terms, rows]`` array. The deployed spectra are the fixed-point ones of
    :func:`pilot_proxy.fxfft.fine_power_fx`.
    """
    terms = int(num_weight_terms)
    streams = int(num_streams)
    windows = int(windows_per_stream)
    rows = streams * windows
    p2 = fine_bin_count(windows, pad_factor)

    arr = xp.asarray(matched_filter_row_projections)
    if arr.dtype.kind not in "iuc":
        raise TypeError(
            "row projections must be an integer re/im array or a complex array."
        )
    integer_input = arr.dtype.kind != "c"
    norm = _as_complex_rows(arr, terms, xp)
    if integer_input:
        if norm.shape[1] != rows:
            raise ValueError(
                f"row count {norm.shape[1]} != num_streams * windows_per_stream = {rows}."
            )
        complex_dtype = xp.complex128 if xp is np else xp.complex64
        z = norm[..., 0].astype(complex_dtype) + 1j * norm[..., 1].astype(
            complex_dtype
        )
    else:
        if norm.shape[1] != rows:
            raise ValueError(
                f"row count {norm.shape[1]} != num_streams * windows_per_stream = {rows}."
            )
        z = norm

    z = z.reshape(terms, streams, windows)
    spectra = xp.fft.fft(z, n=p2, axis=-1)
    power = (spectra.real * spectra.real + spectra.imag * spectra.imag).sum(
        axis=1
    )

    s_t = power[WEIGHT_TERM_TARGET]
    s_l = power[WEIGHT_TERM_REF_LOWER]
    s_u = power[WEIGHT_TERM_REF_UPPER]
    den = s_l + s_u
    power_ratio = xp.where(den > 0, 2.0 * s_t / xp.where(den > 0, den, 1.0), 0.0)

    power_host = power.get() if hasattr(power, "get") else power
    pilotproxy_host = power_ratio.get() if hasattr(power_ratio, "get") else power_ratio

    return FineReductionResult(
        fine_power=np.asarray(power_host, dtype=np.float32),
        fine_power_ratio=np.asarray(pilotproxy_host, dtype=np.float32),
        num_streams=streams,
        windows_per_stream=windows,
        pad_factor=int(pad_factor),
    )
