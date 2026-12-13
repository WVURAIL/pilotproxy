# coding=utf-8
"""The offline detector of tools/chime_baseband_detect.py against the device kernel, bit for bit.

The same synthetic CHIME blocks (16384 samples of 2048 inputs, stored bytes as the F-engine writes them) go through
two paths at the fixed words of the CHIME bundle chime-fixed-word-5a180a8b:

- offline: ``chime.baseband_detect.detect``, the function of the tool, which packs each block as the stage does
  and runs the integer CPU reference of the statistic (``pathfinder_baseband.block_stat``) and the keep rule;
- device: the stage's packing done here (128 rows of 128 samples per input, each row reversed as the bundle sets,
  each byte XORed with 0x88) and ``PilotProxy_Compute_FineStatV3_U64`` on the whole batch, then ``fine_keep_v3``
  at the same word.

The blocks are noise, a pilot at its nominal offset and at offsets of a few kHz with powers on either side of the
word, a data shelf beside the pilot with and without the pilot, a block driven into clipping, and a block with bad
inputs packed as zero. The pair ``[n_peak, d_rho]`` the kernel publishes and the decision must equal the offline
tool's for every block, and the blocks must hold both decisions.
"""
from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest

from chime_capture import encode
from gpu import cupy_or_skip
from pilot_proxy.chime.baseband_detect import detect
from pilot_proxy.fine_decision import fine_keep_v3
from pilot_proxy.kernel import PilotProxyKernel
from pilot_proxy.paths import DEFAULT_LIB_PATH
from pilot_proxy.pathfinder_baseband import ZERO_SAMPLE, load_bundle

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "tests" / "data" / "chime_fixed_word_5a180a8b"
BLOCK = 16384
WINDOW = 128
WINDOWS = BLOCK // WINDOW
E = 2048
TERMS, FINE_BINS = 3, 256
SAMPLE_RATE_HZ = 390625.0
NOISE_SIGMA = 1.5
START = 7_000_000 * BLOCK                       # on the block grid
# channel 29 (the worked example), channel 14 (the lowest) and the channel 37 control
FREQS = (614, 844, 491)
BAD_INPUTS = (5, 700, 1500, 2047)


def _kernel_or_skip() -> PilotProxyKernel:
    try:
        kernel = PilotProxyKernel(DEFAULT_LIB_PATH)
    except FileNotFoundError:  # pragma: no cover - library not built
        pytest.skip(f"libpilotproxy.so is not built: {DEFAULT_LIB_PATH}")
    if kernel.specs.K != WINDOW:
        pytest.skip(f"the library is built for K={kernel.specs.K}; the CHIME bundle needs K={WINDOW}")
    if not kernel.supports_fine_stat_v3():
        pytest.skip("libpilotproxy.so has no fine decision v3: rebuild from the current CUDA sources.")
    return kernel


def _quantize(x: np.ndarray) -> np.ndarray:
    re = np.clip(np.round(x.real), -8, 7).astype(np.int16)
    im = np.clip(np.round(x.imag), -8, 7).astype(np.int16)
    return encode(re, im)


def _tone(offset_hz: float, amplitude: float, rng) -> np.ndarray:
    """[T, E] tone at offset_hz in the samples, one random phase per input."""
    t = np.arange(BLOCK)
    tone = (amplitude * np.exp(2j * np.pi * offset_hz / SAMPLE_RATE_HZ * t)).astype(np.complex64)
    return tone[:, None] * np.exp(2j * np.pi * rng.random(E)).astype(np.complex64)[None, :]


def _shelf(lo_hz: float, hi_hz: float, sigma: float, rng) -> np.ndarray:
    """[T, E] noise flat over [lo_hz, hi_hz) of the samples' band and empty elsewhere."""
    noise = (rng.standard_normal((BLOCK, E), dtype=np.float32)
             + 1j * rng.standard_normal((BLOCK, E), dtype=np.float32)).astype(np.complex64)
    spectrum = np.fft.fft(noise, axis=0)
    f = np.fft.fftfreq(BLOCK, d=1.0 / SAMPLE_RATE_HZ)
    keep = (f >= lo_hz) & (f < hi_hz)
    spectrum[~keep] = 0
    return (np.fft.ifft(spectrum, axis=0) * (sigma / np.sqrt(keep.mean()))).astype(np.complex64)


def _blocks(row: dict, rng) -> list[tuple[str, np.ndarray, tuple[int, ...]]]:
    """(name, stored bytes [T, E], bad inputs) of each test block of one channel."""
    # Nyquist zone 2 mirrors each coarse channel, so the pilot sits at centre - pilot in the samples
    pilot = row["coarse_channel_center_hz"] - row["pilot_frequency_hz"]

    # one draw of noise and of the shelf per channel; each block takes them shifted in time by a different number of
    # samples that is not a multiple of the window, so no two blocks see the same windows (drawing 2048 x 16384
    # samples per block would triple the test's time)
    base = (rng.standard_normal((BLOCK, E), dtype=np.float32)
            + 1j * rng.standard_normal((BLOCK, E), dtype=np.float32)).astype(np.complex64)
    shift = iter(range(0, 100 * 1237, 1237))

    def noise(sigma=NOISE_SIGMA):
        return np.roll(base, next(shift), axis=0) * np.float32(sigma)

    # the data shelf of the ATSC signal starts 310 kHz above the channel edge, beside the pilot; mirrored, it lies
    # below the pilot in the samples
    shelf = _shelf(-SAMPLE_RATE_HZ / 2, pilot - 10e3, 0.5, rng)
    cases = [
        ("noise", noise(), ()),
        ("weak pilot", noise() + _tone(pilot, 0.01, rng), ()),
        ("pilot", noise() + _tone(pilot, 0.03, rng), ()),
        ("strong pilot", noise() + _tone(pilot, 0.3, rng), ()),
        ("pilot +1 kHz", noise() + _tone(pilot + 1e3, 0.05, rng), ()),
        ("pilot -3 kHz", noise() + _tone(pilot - 3e3, 0.05, rng), ()),
        ("pilot +7 kHz", noise() + _tone(pilot + 7e3, 0.05, rng), ()),
        ("shelf", noise() + shelf, ()),
        ("shelf and pilot", noise() + np.roll(shelf, 4321, axis=0) + _tone(pilot, 0.05, rng), ()),
        ("clipped", noise(6.0) + _tone(pilot, 2.0, rng), ()),
        ("bad inputs", noise() + _tone(pilot, 0.03, rng), BAD_INPUTS),
    ]
    return [(name, _quantize(x), bad) for name, x, bad in cases]


def _offline(stored: np.ndarray, channels, freq_id: int, bad: tuple[int, ...]) -> tuple[int, int, int | None]:
    """[n_peak, d_rho] and keep of one block through the offline tool's detect()."""
    capture = dict(path=None, event_id=1, freq_id=freq_id, samples=stored, present=np.ones(BLOCK, bool),
                   start_seq=START, time0_fpga=START, time0_ctime=float("nan"), problems=[])
    _, entries = detect(capture, channels, bad_inputs=bad)
    assert len(entries) == 1 and entries[0]["status"] != "partial"
    entry = entries[0]
    return entry["n_peak"], entry["d_rho"], entry["keep"]


def _pack(stored: np.ndarray, bad: tuple[int, ...], time_reverse: bool) -> np.ndarray:
    """The stage's packing of one block: [E * 128, 128] int8, stream-major, nibbles in two's complement."""
    stored = stored.copy()
    stored[:, list(bad)] = ZERO_SAMPLE
    rows = np.ascontiguousarray(stored.T).reshape(E * WINDOWS, WINDOW)
    if time_reverse:
        rows = rows[:, ::-1]
    return np.ascontiguousarray(rows ^ np.uint8(0x88)).view(np.int8)


def _device(cp, kernel: PilotProxyKernel, packed: np.ndarray, weights: bytes) -> np.ndarray:
    """[batch, 2] uint64 pairs of PilotProxy_Compute_FineStatV3_U64 on packed [batch, E * 128, 128]."""
    batch = packed.shape[0]
    d_in = cp.asarray(packed)
    weights = np.frombuffer(weights, np.uint8).view(np.int8).reshape(TERMS, WINDOW).copy()
    handle = kernel.create_raw_batch(E * WINDOWS, batch, d_in.data.ptr)
    d_fine = cp.zeros((batch, TERMS, FINE_BINS), dtype=cp.uint64)
    d_stat = cp.full((batch, 2), 77, dtype=cp.uint64)
    try:
        kernel.compute_fine_stat_v3_u64(handle, weights.ctypes.data, int(d_fine.data.ptr), int(d_stat.data.ptr))
        cp.cuda.Device().synchronize()
        assert kernel.last_error() == ""
        return cp.asnumpy(d_stat)
    finally:
        kernel.destroy(handle)


@pytest.mark.parametrize("freq_id", FREQS)
def test_offline_tool_and_device_kernel_agree_bit_for_bit(freq_id):
    cp = cupy_or_skip()
    kernel = _kernel_or_skip()
    rows = {r["receiver_channel_id"]: r for r in json.loads((BUNDLE / "pilot_profiles.json").read_text())["profiles"]}
    channels = load_bundle(BUNDLE, "chime_freq_id", WINDOW)
    channel = channels[freq_id]
    rng = np.random.default_rng(20261213 + freq_id)
    blocks = _blocks(rows[freq_id], rng)
    offline = [_offline(stored, channels, freq_id, bad) for _, stored, bad in blocks]
    packed = np.stack([_pack(stored, bad, channel.time_reverse) for _, stored, bad in blocks])
    stat = _device(cp, kernel, packed, channel.weights)
    for (name, _, _), (n_peak, d_rho, keep), device in zip(blocks, offline, stat):
        device_pair = (int(device[0]), int(device[1]))
        assert device_pair == (n_peak, d_rho), (freq_id, name)
        assert fine_keep_v3(*device_pair, channel.word_q16) == keep, (freq_id, name)
        assert d_rho > 0, (freq_id, name)
    decisions = {name: keep for (name, _, _), (_, _, keep) in zip(blocks, offline)}
    # the noise block is kept and the strong pilot flagged, so both sides of the word are compared
    assert decisions["noise"] == 1 and decisions["strong pilot"] == 0, decisions
