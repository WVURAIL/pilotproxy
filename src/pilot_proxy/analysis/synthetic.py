"""Synthetic run records for the tests: bundles, dtv_stat pairs, N2 files and receiver records."""
from __future__ import annotations

import json

import numpy as np

from pilot_proxy.relay import messages as msg

WORD = 75000  # eta about 1.144
FRAME0_NS, SEQ_NS = 1_765_000_000_000_000_000, 2560  # the N2 files' time base on CHIME: 2.56 us per FPGA seq
TICK_NS = {msg.CHIME_UPGRADE: SEQ_NS, msg.PATHFINDER: 5120}  # ns per FPGA seq: N_f of each makes T_f = 41.94304 ms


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


def write_n2(path, instrument: int, freqs, start, length, dtv, enabled, power=None, pl=None, rfi=None,
             excision=None):
    """An hdf5N2Write file: CHORD layout on the Pathfinder, CHIME layout (counts under /flags) on CHIME.
    dtv, enabled, power, pl, rfi and excision are [F, T]; valid = length - pl - dtv - rfi, rfi_only = rfi (0 by
    default). enabled None leaves frac_dtv_mask_enabled out, as CHIME's archiver does; excision, when given, is
    written as /rfi_frame_excision_enabled [F, T], as hdf5N2Write writes it."""
    import h5py

    freqs = list(freqs)
    F, T = len(freqs), len(start)
    length = np.asarray(length, np.int64)
    pl = np.zeros((F, T), np.int64) if pl is None else np.asarray(pl, np.int64)
    rfi = np.zeros((F, T), np.int64) if rfi is None else np.asarray(rfi, np.int64)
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
        h.attrs["frame0_unix_ns"], h.attrs["fpga_seq_length_ns"] = FRAME0_NS, TICK_NS[instrument]
        if enabled is not None:
            h["frac_dtv_mask_enabled"] = np.asarray(enabled, np.float32)
        if excision is not None:
            h["rfi_frame_excision_enabled"] = np.asarray(excision, bool)
        vis = np.zeros((F, 3, T), np.complex64)
        vis[:, 0], vis[:, 2], vis[:, 1] = power, power, 0.1
        h["vis"] = vis
        h[prefix + "flags"] = np.ones((F, 2, T), np.float32)
        h[prefix + "valid_fpga_count"] = (length[None, :] - pl - dtv - rfi).astype(np.uint64)
        h[prefix + "pl_fpga_count"] = pl.astype(np.uint64)
        h[prefix + "rfi_only_fpga_count"] = rfi.astype(np.uint64)


def pair_skips(gate: np.ndarray) -> np.ndarray:
    """[T] per frame: True where the frame's even-odd pair (from frame 0) is skipped."""
    g = gate.reshape(-1, 2).astype(bool)
    return np.repeat(~g.all(axis=1), 2)


def seq_time(seq, instrument: int = msg.CHIME_UPGRADE) -> int:
    """Unix ns of an FPGA seq on the synthetic time base of the instrument."""
    return FRAME0_NS + int(seq) * TICK_NS[instrument]


def write_schedule(path, rows):
    """rows of (valid_at_time_ns, enabled[, posted_time_ns[, status]]); the status column only when a row has one."""
    status = any(len(r) > 3 for r in rows)
    with open(path, "w") as f:
        f.write("valid_at_time_ns,enabled,posted_time_ns" + (",status" if status else "") + "\n")
        for r in rows:
            f.write(f"{r[0]},{str(bool(r[1])).lower()},{r[2] if len(r) > 2 else ''}"
                    + (f",{r[3] if len(r) > 3 else ''}" if status else "") + "\n")


def _kotekan_fracs(length, valid, rfi):
    """VisTranspose's flags/frac_lost and flags/frac_rfi, with its float32 arithmetic."""
    L = np.asarray(length, np.float32)
    q = np.asarray(valid, np.float32) / L
    return (1.0 - q.astype(np.float64)).astype(np.float32), np.asarray(rfi, np.float32) / L


def _chime_axes(freqs, power, n_input=2):
    prod = [(a, b) for a in range(n_input) for b in range(a, n_input)]
    vis = np.zeros((len(freqs), len(prod), np.shape(power)[1]), np.complex64)
    for j, (a, b) in enumerate(prod):
        vis[:, j] = power if a == b else 0.1
    return prod, vis


def write_chime_archive(path, freqs, start, length, valid, rfi, power=None, added=None, stack=False):
    """A VisTranspose archive file (visFileArchive, archive_version 3.1.0) of CHIME's N2 product: freqs [F], start
    and length [T] (length is not written), valid, rfi, power and added [F, T]. ctime is on the synthetic time base.
    stack writes the products as an identity stack."""
    import h5py

    F, T = len(freqs), len(start)
    valid, rfi = np.asarray(valid, np.int64), np.asarray(rfi, np.int64)
    power = np.ones((F, T)) if power is None else np.asarray(power, np.float64)
    added = np.ones((F, T), bool) if added is None else np.asarray(added, bool)
    lost, frac_rfi = _kotekan_fracs(np.broadcast_to(length, (F, T)), valid, rfi)
    lost[~added], frac_rfi[~added] = 1.0, 0.0
    prod, vis = _chime_axes(freqs, power)
    with h5py.File(path, "w") as h:
        for k, v in dict(archive_version="3.1.0", instrument_name="chime", weight_type="inverse_var").items():
            h.attrs[k] = v
        fdt = np.dtype([("centre", "f8"), ("width", "f8")])
        h["index_map/freq"] = np.array([(centre(msg.CHIME_UPGRADE, k), 0.390625) for k in freqs], fdt)
        h["index_map/input"] = np.array([(i, b"FCC%06d" % i) for i in range(2)],
                                        np.dtype([("chan_id", "u2"), ("correlator_input", "S32")]))
        h["index_map/prod"] = np.array(prod, np.dtype([("input_a", "u2"), ("input_b", "u2")]))
        h["index_map/time"] = np.array([(s, (FRAME0_NS + int(s) * SEQ_NS) / 1e9) for s in start],
                                       np.dtype([("fpga_count", "u8"), ("ctime", "f8")]))
        if stack:
            h["index_map/stack"] = np.array([(j, False) for j in range(len(prod))],
                                            np.dtype([("prod", "u4"), ("conjugate", "u1")]))
            h["reverse_map/stack"] = np.array([(j, False) for j in range(len(prod))],
                                              np.dtype([("stack", "u4"), ("conjugate", "u1")]))
        vis[~added[:, None, :].repeat(len(prod), axis=1)] = 0
        h["vis"] = vis
        h["flags/vis_weight"] = np.ones(vis.shape, np.float32)
        h["flags/inputs"] = np.ones((2, T), np.float32)
        h["gain"] = np.ones((F, 2, T), np.complex64)
        h["flags/frac_lost"] = lost
        h["flags/frac_rfi"] = frac_rfi
        ids = np.where(added, b"%032x" % 0xd0d0, b"0" * 32)
        h.create_dataset("flags/dataset_id", data=ids.astype("S33"))


def _align(offset, size):
    return offset + (size - offset % size) % size


def write_chime_raw(stem, freqs, start, length, valid, rfi, power=None, added=None):
    """A VisWriter raw file (visFileRaw), stem.meta and stem.data, with the arguments of write_chime_archive."""
    import msgpack

    F, T = len(freqs), len(start)
    power = np.ones((F, T)) if power is None else np.asarray(power, np.float64)
    added = np.ones((F, T), bool) if added is None else np.asarray(added, bool)
    length = np.broadcast_to(np.asarray(length, np.int64), (F, T))
    prod, vis = _chime_axes(freqs, power)
    ne, nv = 2, len(prod)
    # VisBuffer.calculate_layout: vis, weight, flags, eval, evec, erms, gain (no eigenvectors)
    offs, end = {}, 0
    for name, size, n in (("vis", 8, nv), ("weight", 4, nv), ("flags", 4, ne), ("eval", 4, 0), ("evec", 8, 0),
                          ("erms", 4, 1), ("gain", 8, ne)):
        offs[name] = _align(end, size)
        end = offs[name] + size * n
    data_size = _align(end, 8)
    meta_size = 88
    frame_size = _align(data_size + meta_size + 1, 4096)
    buf = np.zeros((T, F, frame_size), np.uint8)
    for t in range(T):
        for f in range(F):
            if not added[f, t]:
                continue
            m = np.zeros(1, np.dtype([("seq", "<u8"), ("sec", "<i8"), ("nsec", "<i8"), ("length", "<u8"),
                                      ("total", "<u8"), ("rfi", "<u8"), ("freq_id", "<u4"), ("pad0", "<u4"),
                                      ("ds", "<u8", (2,)), ("ne", "<u4"), ("np", "<u4"), ("nev", "<u4"),
                                      ("pad1", "<u4")]))
            ns = FRAME0_NS + int(start[t]) * SEQ_NS
            m[0] = (start[t], ns // 10**9, ns % 10**9, length[f, t], valid[f][t], rfi[f][t], freqs[f], 0, (1, 2),
                    ne, nv, 0, 0)
            frame = buf[t, f]
            frame[0] = 1
            frame[1:1 + meta_size] = m.view(np.uint8)
            d = 1 + meta_size
            frame[d + offs["vis"]:d + offs["vis"] + 8 * nv] = np.ascontiguousarray(vis[f, :, t]).view(np.uint8)
            frame[d + offs["flags"]:d + offs["flags"] + 4 * ne] = np.ones(ne, np.float32).view(np.uint8)
    buf.tofile(str(stem) + ".data")
    meta = dict(attributes=dict(instrument_name="chime"),
                index_map=dict(freq=[dict(centre=centre(msg.CHIME_UPGRADE, k), width=0.390625) for k in freqs],
                               input=[[i, "FCC%06d" % i] for i in range(ne)], prod=[list(p) for p in prod],
                               ev=[], time=[dict(fpga_count=int(s), ctime=(FRAME0_NS + int(s) * SEQ_NS) / 1e9)
                                            for s in start]),
                structure=dict(metadata_size=meta_size, data_size=data_size, frame_size=frame_size, nfreq=F, ntime=T))
    with open(str(stem) + ".meta", "wb") as fh:
        fh.write(msgpack.packb(meta))
