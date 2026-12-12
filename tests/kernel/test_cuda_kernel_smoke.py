# coding=utf-8
"""Smoke test of the staged GPU library against the exact CPU reference chain.

The frozen chain is run once on the prebuilt DTV weights and a quantized
noise-plus-tone frame. On the GPU, the row projections are computed first,
then the fine powers, and the fused entry computes the fine powers in one
launch. Every integer is compared with the CPU chain of
``matched_filter_row_projections_cpu_reference_packed`` and ``fine_power_fx``,
and exact uint64 equality is required throughout. The packed CPU reference
``fine_powers_cpu_reference_packed`` is the same exact chain.

The all-bin sums of the fine powers are compared with the float sum of |z|^2
over the rows of the unpacked frame only to document how closely the
fixed-point transform follows Parseval's theorem. Their relative departure is
bounded by the drift gate of the frozen transform.
"""
from __future__ import annotations

import numpy as np
import pytest

from pilot_proxy.detector_reference import (
    fine_powers_cpu_reference_packed,
    matched_filter_row_projections_cpu_reference_packed,
    quantize_complex_numpy,
    unpack_packed_complex,
)
from pilot_proxy.detector_weights import DetectorWeightBank
from pilot_proxy.fxfft import fine_power_fx
from gpu import cuda_available
from pilot_proxy.kernel import REQUIRED_CORE_MAJOR, PilotProxyKernel
from pilot_proxy.paths import DEFAULT_LIB_PATH, DEFAULT_WEIGHTS_PATH

TARGET_FREQ_MHZ = 470.309441
REFERENCE_BANDWIDTH_MHZ = 400.0
REFERENCE_NUM_CHANNELS = 1024.0
HALF_CHANNEL_WIDTH = 2.0
KERNEL_SMOKE_RNG_SEED = 1234
TERMS = 3
WINDOWS = 128
FINE_BINS = 256
KERNEL_SMOKE_STREAMS = 1
KERNEL_SMOKE_ROWS = KERNEL_SMOKE_STREAMS * WINDOWS
KERNEL_SMOKE_NOISE_SIGMA = 1.0
QUANTIZER_CLIP_SIGMA = 3.0
COMPLEX_TONE_CYCLES = 2.0
# The Parseval departure of the frozen transform is bounded at 5e-3 on the
# golden vectors (tests/core/test_fxfft256.py). The departure on this frame is
# far below that bound.
PARSEVAL_RELATIVE_BOUND = 5.0e-3


def _import_cupy_or_skip():
    try:
        import cupy as cp
    except Exception as exc:
        pytest.skip(f"CuPy not available: {exc}")
    return cp


def _run_kernel(
    cp,
    kernel: PilotProxyKernel,
    packed_samples: np.ndarray,
    packed_weights: np.ndarray,
):
    """Run the GPU chain on one frame.

    Returns the rows, the staged fine powers and the fused fine powers.
    """
    rows = int(packed_samples.shape[0])
    streams = rows // WINDOWS
    d_in = cp.asarray(packed_samples)
    handle = kernel.create_raw(rows, d_in.data.ptr)
    d_rows = cp.zeros(TERMS * rows * 2, dtype=cp.int32)
    d_fine = cp.zeros((TERMS, FINE_BINS), dtype=cp.uint64)
    d_fine_fused = cp.zeros((TERMS, FINE_BINS), dtype=cp.uint64)
    try:
        kernel.compute_row_projections_i32(
            handle, packed_weights.ctypes.data, d_rows.data.ptr
        )
        kernel.compute_fine_powers_u64(
            int(d_rows.data.ptr), streams, WINDOWS, 1, int(d_fine.data.ptr)
        )
        kernel.compute_fused_fine_u64(
            handle,
            packed_weights.ctypes.data,
            int(d_fine_fused.data.ptr),
            0,
        )
        cp.cuda.Device().synchronize()
        assert kernel.last_error() == ""
        return (
            cp.asnumpy(d_rows).reshape(TERMS, rows, 2),
            cp.asnumpy(d_fine),
            cp.asnumpy(d_fine_fused),
        )
    finally:
        kernel.destroy(handle)


def test_kernel_cpu_gpu_smoke_matches_prebuilt_dtv_weights() -> None:
    cp = _import_cupy_or_skip()
    ok, reason = cuda_available()
    if not ok:
        pytest.skip(f"CUDA not available: {reason}")
    if not DEFAULT_LIB_PATH.exists():
        pytest.skip(f"CUDA kernel library not built: {DEFAULT_LIB_PATH}")
    if not DEFAULT_WEIGHTS_PATH.exists():
        pytest.skip(f"Prebuilt weights not found: {DEFAULT_WEIGHTS_PATH}")

    kernel = PilotProxyKernel(DEFAULT_LIB_PATH)
    assert kernel.version.major == REQUIRED_CORE_MAJOR == 6
    wb = DetectorWeightBank(
        explicit_path=DEFAULT_WEIGHTS_PATH,
        expected_kernel=kernel.specs,
    )
    weights, valid = wb.get_weights_for_pilot_frequency(TARGET_FREQ_MHZ)
    assert valid and weights is not None

    channel_width_mhz = REFERENCE_BANDWIDTH_MHZ / REFERENCE_NUM_CHANNELS
    chan_idx = int(np.argmin(np.abs(wb.reference_freqs - TARGET_FREQ_MHZ)))
    chan_start = (
        float(wb.reference_freqs[chan_idx])
        - channel_width_mhz / HALF_CHANNEL_WIDTH
    )
    norm_target = (TARGET_FREQ_MHZ - chan_start) / channel_width_mhz

    rng = np.random.default_rng(KERNEL_SMOKE_RNG_SEED)
    rows = KERNEL_SMOKE_ROWS
    noise_sigma = KERNEL_SMOKE_NOISE_SIGMA
    noise = (
        rng.standard_normal((rows, kernel.specs.K))
        + 1j * rng.standard_normal((rows, kernel.specs.K))
    ) * noise_sigma
    k = np.arange(kernel.specs.K, dtype=np.float64)
    tone = np.exp(-1j * COMPLEX_TONE_CYCLES * np.pi * norm_target * k)[None, :]
    samples = noise + tone
    scale = float((1 << (kernel.specs.bits - 1)) - 1) / (
        QUANTIZER_CLIP_SIGMA * noise_sigma
    )
    packed = quantize_complex_numpy(samples, kernel.specs.bits, scale)

    gpu_rows, gpu_fine, gpu_fine_fused = _run_kernel(
        cp, kernel, packed, weights
    )

    # exact CPU chain of row projections, frozen transform and fine powers
    cpu_rows = matched_filter_row_projections_cpu_reference_packed(
        packed, weights, kernel.specs.bits
    )
    cpu_fine = fine_power_fx(
        cpu_rows.astype(np.int64), num_streams=KERNEL_SMOKE_STREAMS
    )

    np.testing.assert_array_equal(gpu_rows, cpu_rows)
    np.testing.assert_array_equal(gpu_fine, cpu_fine)
    np.testing.assert_array_equal(gpu_fine_fused, cpu_fine)

    # The packed CPU reference is the same exact chain.
    np.testing.assert_array_equal(
        fine_powers_cpu_reference_packed(packed, weights, kernel.specs.bits), cpu_fine
    )

    # Parseval agreement with the float |z|^2 sum to PARSEVAL_RELATIVE_BOUND
    x = unpack_packed_complex(packed, kernel.specs.bits)
    w = unpack_packed_complex(weights, kernel.specs.bits)
    float_sums = (np.abs(x @ np.conjugate(w).T) ** 2).sum(axis=0)
    bin_sums = gpu_fine.sum(axis=-1, dtype=np.uint64).astype(np.float64)
    assert (bin_sums > 0).all()
    parseval = FINE_BINS * np.asarray(float_sums, dtype=np.float64)
    drift = np.abs(bin_sums - parseval) / parseval
    assert float(drift.max()) <= PARSEVAL_RELATIVE_BOUND, drift
