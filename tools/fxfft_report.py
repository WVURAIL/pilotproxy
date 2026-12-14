#!/usr/bin/env python3
# coding=utf-8
"""Measure the quantization error of fxfft256 v1 against the float64 pipeline.

Four quantities are measured on the golden families and on a synthetic
128-stream frame:

1. the spectrum-domain error of the fixed-point FFT against the complex128
   reference, as an absolute value and relative to the spectrum peak;
2. the relative Parseval drift |sum_b |X|^2 - 256 sum_m |z|^2| / (256 sum_m |z|^2),
   which the fixed-point path holds to rounding error (the float pipeline
   holds it at ULP);
3. the headroom, as the per-stage working maxima against the int32 bound;
4. the end-to-end change in the fine statistic F2[b] between the frozen
   fixed-point path and the analyzer's float pipeline (``fine_reduction``),
   on a frame with a line at the survey-measured +1287 Hz offset;
5. on the same frame, the change in the statistic the detector decides on
   (fine decision v3): twice the largest target power over the reference at
   zero-based rank 63 of the 128 even bins, fixed point against binary64 on
   the same projections. The per-bin ratio of 4 has another denominator, and
   the two can differ even in the sign of the peak change.

The fourth quantity shows that the quantization error is negligible against
the coherent gain. These measurements set the frozen tolerances in
``tests/core/test_fxfft256.py`` and are quoted in
``docs/DESIGN_DECISIONS.md``.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from pilot_proxy import fine_reduction  # noqa: E402
from pilot_proxy.fine_decision import V3_RANK, V3_REFERENCE_BINS, fine_stat_v3  # noqa: E402
from pilot_proxy.fxfft import (  # noqa: E402
    fine_power_fx,
    fine_power_ratio_fx,
    fxfft256,
)

GOLDEN = (
    pathlib.Path(__file__).resolve().parents[1]
    / "tests"
    / "data"
    / "fxfft256_golden_v1.npz"
)


def spectrum_errors() -> None:
    z = np.load(GOLDEN, allow_pickle=False)
    x = z["inputs"].astype(np.int64)
    fam = z["family"]
    X, maxima = fxfft256(x, return_stage_maxima=True)
    zc = x[..., 0] + 1j * x[..., 1]
    Xf = np.fft.fft(zc, n=256, axis=-1)
    err = np.hypot(X[..., 0] - Xf.real, X[..., 1] - Xf.imag)
    print("== spectrum-domain error vs complex128 (per family) ==")
    for f in sorted(set(fam.tolist())):
        sel = fam == f
        peak = np.abs(Xf[sel]).max()
        e = err[sel].max()
        rel = e / peak if peak > 0 else 0.0
        print(f"  {f:13s} max|dX| = {e:10.3f}   peak|X| = {peak:12.1f}   "
              f"rel-to-peak = {rel:.2e}")
    print(f"  stage maxima (bits): {[int(m).bit_length() for m in maxima]}"
          f"   int32 bound: 31")
    par_fx = (X.astype(np.int64) ** 2).sum(axis=(-1, -2)).astype(np.float64)
    par_in = 256.0 * (x.astype(np.int64) ** 2).sum(axis=(-1, -2))
    nz = par_in > 0
    drift = np.abs(par_fx[nz] - par_in[nz]) / par_in[nz]
    print(f"  Parseval drift: max {drift.max():.3e}, "
          f"median {np.median(drift):.3e}")
    print()


def line_frame() -> tuple[np.ndarray, int]:
    """Return the projections [3, rows, 2] of a 128-stream frame with a line at +1287 Hz, and the stream count."""
    rng = np.random.default_rng(4242)
    streams, windows = 128, 128
    fine_bin_hz = (390625.0 / 128.0) / 256.0
    rows = streams * windows
    terms = np.zeros((3, rows, 2), np.int64)
    m = np.arange(windows)
    for s in range(streams):
        base = rng.normal(0.0, 120.0, size=(3, windows, 2))
        line = 260.0 * np.exp(
            1j * (2 * np.pi * (1287.0 / fine_bin_hz) * m / 256.0
                  + rng.uniform(0, 2 * np.pi))
        )
        base[0, :, 0] += line.real
        base[0, :, 1] += line.imag
        terms[:, s * windows:(s + 1) * windows, :] = np.round(base)
    return terms, streams


def v3_delta(terms: np.ndarray, streams: int) -> dict:
    """Return the v3 statistic of one frame in fixed point and in binary64 on the same projections, and their
    relative errors: the peak 2 max S_t, the reference at rank 63 of the even bins of S_l + S_u, their ratio, and
    the worst per-bin relative error of the target and of the even-bin reference."""
    fixed = fine_power_fx(terms, num_streams=streams)
    stat = fine_stat_v3(fixed)
    z = (terms[..., 0] + 1j * terms[..., 1]).astype(np.complex128).reshape(3, streams, -1)
    spectra = np.fft.fft(z, n=256, axis=-1)
    power = (spectra.real ** 2 + spectra.imag ** 2).sum(axis=1)
    num, den = 2.0 * power[0], power[1] + power[2]
    even = np.asarray(V3_REFERENCE_BINS)
    n_float, d_float = float(num.max()), float(np.sort(den[even])[V3_RANK])
    num_fx = 2.0 * fixed[0].astype(np.float64)
    den_fx = fixed[1].astype(np.float64) + fixed[2].astype(np.float64)
    target_rel = np.abs(num_fx - num) / np.maximum(num, 1e-300)
    ref_rel = np.abs(den_fx[even] - den[even]) / np.maximum(den[even], 1e-300)
    return dict(peak_bin_fx=stat.peak_bin, peak_bin_float=int(np.argmax(num)), rank_bin_fx=stat.rank_bin,
                n_peak_fx=stat.n_peak, n_peak_float=n_float, d_rho_fx=stat.d_rho, d_rho_float=d_float,
                peak_rel=stat.n_peak / n_float - 1.0, reference_rel=stat.d_rho / d_float - 1.0,
                ratio_fx=stat.n_peak / stat.d_rho, ratio_float=n_float / d_float,
                ratio_rel=(stat.n_peak / stat.d_rho) / (n_float / d_float) - 1.0,
                worst_target_rel=float(target_rel.max()), worst_target_bin=int(np.argmax(target_rel)),
                worst_reference_rel=float(ref_rel.max()), worst_reference_bin=int(even[np.argmax(ref_rel)]))


def v3_report() -> None:
    print("== fine decision v3 statistic (fixed-point vs binary64 on the same projections) ==")
    r = v3_delta(*line_frame())
    print(f"  peak bin fx {r['peak_bin_fx']}, binary64 {r['peak_bin_float']}; rank-63 reference bin {r['rank_bin_fx']}")
    print(f"  2 max S_t: fx {r['n_peak_fx']}, binary64 {r['n_peak_float']:.3f}, relative {r['peak_rel']:+.5e}")
    print(f"  rank-63 reference: fx {r['d_rho_fx']}, binary64 {r['d_rho_float']:.3f}, relative "
          f"{r['reference_rel']:+.5e}")
    print(f"  ratio: fx {r['ratio_fx']:.9f}, binary64 {r['ratio_float']:.9f}, relative {r['ratio_rel']:+.5e}")
    print(f"  worst relative error: target {r['worst_target_rel']:.5e} at bin {r['worst_target_bin']}, "
          f"even-bin reference {r['worst_reference_rel']:.5e} at bin {r['worst_reference_bin']}")
    print()


def f2_delta() -> None:
    print("== end-to-end fine-statistic delta (fixed-point vs float pipeline) ==")
    terms, streams = line_frame()
    windows = 128

    ref = fine_reduction.fine_reduce(
        terms, num_streams=streams, windows_per_stream=windows
    )
    f2_float = ref.fine_power_ratio.astype(np.float64)
    f2_fx = fine_power_ratio_fx(
        fine_power_fx(terms, num_streams=streams, windows_per_stream=windows)
    )
    d = np.abs(f2_fx - f2_float)
    peak = int(np.argmax(f2_float))
    rel = d / np.maximum(f2_float, 1e-30)
    print(f"  streams = {streams}, line at +1287 Hz, peak bin {peak}")
    print(f"  F2[peak]: float = {f2_float[peak]:.6f}   fx = {f2_fx[peak]:.6f}"
          f"   dB delta = {10*np.log10(f2_fx[peak]/f2_float[peak]):+.5f} dB")
    print(f"  max |dF2| (all bins)      = {d.max():.3e}")
    print(f"  max |dF2|/F2 (all bins)   = {rel.max():.3e}")
    print(f"  null-bulk median F2 float = {np.median(f2_float):.4f}, "
          f"fx = {np.median(f2_fx):.4f}")
    print()


if __name__ == "__main__":
    spectrum_errors()
    f2_delta()
    v3_report()
