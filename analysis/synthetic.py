"""Synthetic run records for the tests: bundles, dtv_stat pairs, N2 files and receiver records."""
from __future__ import annotations

import json

import numpy as np

from relay import messages as msg

WORD = 75000  # eta about 1.144
FRAME0_NS, SEQ_NS = 1_765_000_000_000_000_000, 2560  # the N2 files' time base


def bundle(pilots: dict[int, int], word: int = WORD, control: int | None = None) -> dict:
    rows = [dict(physical_channel=c, receiver_channel_id=k,
                 fine_calibration=dict(status="calibrated", decision_version="fine_decision_v3",
                                       cfar_multiplier_q16=70000, power_limit_multiplier_q16=word))
            for c, k in pilots.items()]
    if control is not None:
        rows.append(dict(physical_channel=37, receiver_channel_id=control,
                         fine_calibration=dict(status="control", decision_version="fine_decision_v3",
                                               cfar_multiplier_q16=word)))
    return dict(profiles=rows)


def write_bundle(path, b: dict):
    with open(path, "w") as f:
        json.dump(b, f)


def pairs(n: int, seed: int, keep_share: float = 0.8) -> np.ndarray:
    """[n, 2] pairs, d = 2^20: kept frames have n_peak/d in [1, eta - 0.02], flagged ones (about 1 - keep_share)
    in [eta + 0.05, eta + 0.35]."""
    rng = np.random.default_rng(seed)
    d = 1 << 20
    eta = WORD / 65536
    flagged = rng.random(n) > keep_share
    r = np.where(flagged, eta + 0.05 + rng.random(n) * 0.3, 1.0 + rng.random(n) * (eta - 1.02))
    return np.stack([np.rint(r * d).astype(np.uint64), np.full(n, d, np.uint64)], axis=1)


def write_pairs(path, seq, coarse_freq, stat):
    np.savez(path, seq=np.asarray(seq, np.int64), coarse_freq=np.asarray(coarse_freq),
             stat=np.asarray(stat, np.uint64))


def centre(instrument: int, k: int) -> float:
    w = float(msg.BIN_WIDTH[instrument])
    return w * k if instrument == msg.PATHFINDER else 800 - w * k


def write_n2(path, instrument: int, freqs, start, length, dtv, enabled, power=None, pl=None):
    """An hdf5N2Write file: CHORD layout on the Pathfinder, CHIME layout (counts under /flags) on CHIME.
    dtv, enabled, power and pl are [F, T]; valid = length - pl - dtv, rfi_only = 0. enabled None leaves
    frac_dtv_mask_enabled out, as CHIME's archiver does."""
    import h5py

    freqs = list(freqs)
    F, T = len(freqs), len(start)
    length = np.asarray(length, np.int64)
    pl = np.zeros((F, T), np.int64) if pl is None else np.asarray(pl, np.int64)
    dtv = np.asarray(dtv, np.int64)
    power = np.ones((F, T)) if power is None else np.asarray(power, np.float64)
    prefix = "flags/" if instrument == msg.CHIME_UPGRADE else ""
    with h5py.File(path, "w") as h:
        fdt = np.dtype([("centre", "f8"), ("width", "f8")])
        h["index_map/freq"] = np.array([(centre(instrument, k), float(msg.BIN_WIDTH[instrument])) for k in freqs], fdt)
        h["index_map/prod"] = np.array([(0, 0), (0, 1), (1, 1)], np.dtype([("input_a", "u2"), ("input_b", "u2")]))
        h["fpga_start_tick"] = np.asarray(start, np.uint64)
        h["frame_length_fpga_ticks"] = length.astype(np.uint64)
        h["frames_added"] = np.ones((F, T), np.uint8)
        h.attrs["frame0_unix_ns"], h.attrs["fpga_seq_length_ns"] = FRAME0_NS, SEQ_NS
        if enabled is not None:
            h["frac_dtv_mask_enabled"] = np.asarray(enabled, np.float32)
        vis = np.zeros((F, 3, T), np.complex64)
        vis[:, 0], vis[:, 2], vis[:, 1] = power, power, 0.1
        h["vis"] = vis
        h[prefix + "flags"] = np.ones((F, 2, T), np.float32)
        h[prefix + "valid_fpga_count"] = (length[None, :] - pl - dtv).astype(np.uint64)
        h[prefix + "pl_fpga_count"] = pl.astype(np.uint64)
        h[prefix + "rfi_only_fpga_count"] = np.zeros((F, T), np.uint64)


def pair_skips(gate: np.ndarray) -> np.ndarray:
    """[T] per frame: True where the frame's even-odd pair (from frame 0) is skipped."""
    g = gate.reshape(-1, 2).astype(bool)
    return np.repeat(~g.all(axis=1), 2)


def seq_time(seq) -> int:
    """Unix ns of an FPGA seq on the synthetic time base."""
    return FRAME0_NS + int(seq) * SEQ_NS


def write_schedule(path, rows):
    """rows of (valid_at_time_ns, enabled[, posted_time_ns])."""
    with open(path, "w") as f:
        f.write("valid_at_time_ns,enabled,posted_time_ns\n")
        for r in rows:
            f.write(f"{r[0]},{str(bool(r[1])).lower()},{r[2] if len(r) > 2 else ''}\n")
