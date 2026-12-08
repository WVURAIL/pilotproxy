"""Build and exercise both receiver kernels against independent integer oracles."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from pilot_proxy.fine_decision import fine_stat_v3
from pilot_proxy.fxfft import fine_power_fx
from gpu import cuda_available
from pilot_proxy.kernel import PilotProxyKernel

pytestmark = pytest.mark.cuda
ROOT = Path(__file__).resolve().parents[2]
WINDOWS = 128
FINE_BINS = 256
UNWRITTEN = 123  # sentinel the kernel must overwrite (or, for an unbound tap, leave)

# each implementation choice at both K values, with small grids for the grid stride
CONFIGURATIONS = [
    pytest.param((k, mode, threads, grid), id=f"k{k}-{mode}-t{threads}-g{grid}")
    for k in (64, 128)
    for mode, threads, grid in (
        ("shared", 64, 4096),
        ("scalar", 32, 4),
        ("global", 128, 4),
        ("constant", 64, 4),
    )
]

@pytest.fixture(scope="module", params=CONFIGURATIONS)
def kernel_build(request, tmp_path_factory):
    cp = pytest.importorskip("cupy")
    available, reason = cuda_available()
    if not available:
        pytest.skip(reason)
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    if nvcc is None:
        pytest.skip("nvcc is required for the kernel build matrix")
    k, mode, threads, grid = request.param
    build = tmp_path_factory.mktemp(f"kernel-{k}-{mode}")
    source = build / "pilotproxy_detector.cu"
    source.write_text((ROOT / "cuda/pilotproxy_detector.cu").read_text())
    library = build / "libpilotproxy.so"
    result = subprocess.run(
        [
            nvcc,
            "-std=c++14",
            "-O3",
            "-DNDEBUG",
            "-use_fast_math",
            "-Xcompiler=-fPIC",
            "--shared",
            f"-arch=sm_{cp.cuda.Device().compute_capability}",
            f"-DPILOTPROXY_DETECTOR_WINDOW_SAMPLES={k}",
            f"-DPILOTPROXY_USE_DP4A={int(mode != 'scalar')}",
            f"-DPILOTPROXY_USE_SHARED_WEIGHT_LANES={int(mode == 'shared')}",
            f"-DPILOTPROXY_USE_CONSTANT_WEIGHT_LANES={int(mode == 'constant')}",
            f"-DPILOTPROXY_BLOCK_THREADS={threads}",
            f"-DPILOTPROXY_GRID_MAX_BLOCKS={grid}",
            "-I",
            str(ROOT / "cuda"),
            str(source),
            "-o",
            str(library),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    kernel = PilotProxyKernel(library)
    assert kernel.specs.detector_window_samples == k
    assert kernel.features.use_dp4a == (mode != "scalar")
    assert kernel.features.block_threads == threads
    assert kernel.features.grid_max_blocks == grid
    assert kernel.supports_fine_stat_v3()
    assert kernel.version.as_tuple() >= (3, 0, 0)
    return cp, kernel, k


def integer_rows(packed, weights):
    """Direct signed-nibble dot products, independent of the CUDA unpacker."""
    x = packed.astype(np.int64) & 255
    w = weights.astype(np.int64) & 255
    xr, xi = ((x >> 4) ^ 8) - 8, ((x & 15) ^ 8) - 8
    wr, wi = ((w >> 4) ^ 8) - 8, ((w & 15) ^ 8) - 8
    real = xr @ wr.T + xi @ wi.T
    imag = xi @ wr.T - xr @ wi.T
    return np.stack((real.T, imag.T), axis=-1)


@pytest.mark.parametrize(
    "streams,batch,pattern",
    [
        (1, 1, "zero"),
        (3, 3, "random"),
        (5, 2, "extremes"),
        (128, 1, "sparse16"),
        (128, 1, "sparse32"),
    ],
)
def test_all_exact_paths_and_reused_outputs(kernel_build, streams, batch, pattern):
    cp, kernel, k = kernel_build
    rng = np.random.default_rng(20260909)
    rows = streams * WINDOWS
    packed = rng.integers(0, 256, (batch, rows, k), dtype=np.uint8).view(np.int8)
    weights = rng.integers(0, 256, (3, k), dtype=np.uint8).view(np.int8)
    if pattern == "zero":
        packed.fill(0)
    elif pattern == "extremes":
        packed[:] = np.resize(
            np.array([0x88, 0x77, 0x87, 0x78], np.uint8).view(np.int8), packed.shape
        )
        weights[:] = packed[0, :3]
    elif pattern.startswith("sparse"):
        packed[:, int(pattern[6:]) * WINDOWS :] = 0

    expected_rows = np.stack([integer_rows(frame, weights) for frame in packed])
    expected_fine = np.stack(
        [fine_power_fx(frame, num_streams=streams) for frame in expected_rows]
    )
    device_input = cp.asarray(packed)
    handle = kernel.create_raw_batch(rows, batch, device_input.data.ptr)
    tap = cp.full((batch, 3, rows, 2), -1, dtype=cp.int32)
    fine = cp.full((batch, 3, FINE_BINS), UNWRITTEN, dtype=cp.uint64)
    stat = cp.full((batch, 2), UNWRITTEN, dtype=cp.uint64)
    try:
        # In the staged path, the row projections are computed and the fine
        # stage is run over the same device buffer.
        kernel.compute_row_projections_i32(handle, weights.ctypes.data, tap.data.ptr)
        np.testing.assert_array_equal(cp.asnumpy(tap), expected_rows)
        kernel.compute_fine_powers_u64(
            tap.data.ptr, streams, WINDOWS, batch, fine.data.ptr
        )
        np.testing.assert_array_equal(cp.asnumpy(fine), expected_fine)

        # fused path
        kernel.compute_fused_fine_u64(
            handle, weights.ctypes.data, fine.data.ptr, tap.data.ptr
        )
        np.testing.assert_array_equal(cp.asnumpy(fine), expected_fine)
        np.testing.assert_array_equal(cp.asnumpy(tap), expected_rows)

        # Repeated calls must clear the counters and fine powers, even for zero
        # frames. A bound row-projection tap must carry the exact rows, and an
        # unbound tap must be left untouched.
        expected_stat = [[fine_stat_v3(frame).n_peak, fine_stat_v3(frame).d_rho] for frame in expected_fine]
        for taps in (True, False, False):
            tap.fill(-1)
            stat.fill(UNWRITTEN)
            kernel.compute_fine_stat_v3_u64(
                handle,
                weights.ctypes.data,
                fine.data.ptr,
                stat.data.ptr,
                tap.data.ptr if taps else 0,
            )
            np.testing.assert_array_equal(cp.asnumpy(fine), expected_fine)
            assert cp.asnumpy(stat).tolist() == expected_stat
            if taps:
                np.testing.assert_array_equal(cp.asnumpy(tap), expected_rows)
            else:
                assert (cp.asnumpy(tap) == -1).all()
        assert kernel.last_error() == ""
    finally:
        kernel.destroy(handle)


def test_weight_changes_across_live_handles(kernel_build):
    cp, kernel, k = kernel_build
    rng = np.random.default_rng(812)
    packed = rng.integers(0, 256, (WINDOWS, k), dtype=np.uint8).view(np.int8)
    weights = [
        rng.integers(0, 256, (3, k), dtype=np.uint8).view(np.int8) for _ in range(2)
    ]
    device_input = cp.asarray(packed)
    fine = cp.empty((3, FINE_BINS), dtype=cp.uint64)

    def expected_for(w):
        return fine_power_fx(integer_rows(packed, w), num_streams=1)

    handles = []
    try:
        for _ in range(2):
            handles.append(kernel.create_raw(WINDOWS, device_input.data.ptr))
        for index in (0, 1, 0, 1, 0):
            kernel.compute_fused_fine_u64(
                handles[index], weights[index].ctypes.data,
                fine.data.ptr, 0,
            )
            np.testing.assert_array_equal(cp.asnumpy(fine), expected_for(weights[index]))
        # A host buffer can change without its address changing.
        weights[0][:] = weights[1]
        kernel.compute_fused_fine_u64(
            handles[0], weights[0].ctypes.data, fine.data.ptr, 0
        )
        np.testing.assert_array_equal(cp.asnumpy(fine), expected_for(weights[0]))
    finally:
        for handle in handles:
            kernel.destroy(handle)


def test_native_error_does_not_poison_the_next_call(kernel_build):
    cp, kernel, k = kernel_build
    weights = np.ones((3, k), dtype=np.int8)
    fine = cp.empty((3, FINE_BINS), dtype=cp.uint64)
    with pytest.raises(RuntimeError, match="handle is null"):
        kernel.compute_fused_fine_u64(
            None, weights.ctypes.data, fine.data.ptr, 0
        )
    packed = cp.zeros((WINDOWS, k), dtype=cp.int8)
    handle = kernel.create_raw(WINDOWS, packed.data.ptr)
    try:
        kernel.compute_fused_fine_u64(
            handle, weights.ctypes.data, fine.data.ptr, 0
        )
        np.testing.assert_array_equal(
            cp.asnumpy(fine), np.zeros((3, FINE_BINS), dtype=np.uint64)
        )
        assert kernel.last_error() == ""
    finally:
        kernel.destroy(handle)
