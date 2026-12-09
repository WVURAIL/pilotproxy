"""CHIME dtv_mask and dtv_stat files as Kotekan's rawFileWrite writes them, for tests.

The offsets are those of chordMetadataFormat (lib/metadata/chordMetadata.cpp at Kotekan c769e513b) in the
little-endian LP64 ABI, from offsetof on a copy of the struct, written here independently of the reader.
"""
import struct

import numpy as np

META_SIZE = 148888
OFFSETS = dict(fpga_seq_num=32, time_downsampling_fpga=40, name=48, type=72, dims=76, dim=80, dim_name=120,
               dim_scaling=360, stride=440, nfreq=528, coarse_freq=532, freq_upchan_factor=49684,
               freq_upchan_index=98836, first_packet_recv_time=148872)


def metadata(product, seq, coarse_freq, recv_time=(1_800_000_000, 250_000)):
    meta = bytearray(META_SIZE)
    struct.pack_into("<6i", meta, 0, 10, 24, 24, 12288, 128, 8)
    struct.pack_into("<i", meta, 24, 7)                                    # frame_counter
    struct.pack_into("<qq", meta, OFFSETS["fpga_seq_num"], seq, 16384)
    meta[OFFSETS["name"]:OFFSETS["name"] + 8] = f"dtv_{product}".encode()
    dims = (1, len(coarse_freq), 2) if product == "stat" else (1, len(coarse_freq))
    struct.pack_into("<ii", meta, OFFSETS["type"], 6 if product == "stat" else 9, len(dims))
    struct.pack_into(f"<{len(dims)}i", meta, OFFSETS["dim"], *dims)
    struct.pack_into("<i", meta, OFFSETS["nfreq"], len(coarse_freq))
    struct.pack_into(f"<{len(coarse_freq)}i", meta, OFFSETS["coarse_freq"], *coarse_freq)
    struct.pack_into(f"<{len(coarse_freq)}i", meta, OFFSETS["freq_upchan_factor"], *[1] * len(coarse_freq))
    struct.pack_into("<qq", meta, OFFSETS["first_packet_recv_time"], *recv_time)
    return bytes(meta)


def write_raw(path, product, seqs, coarse_freq, rows, times=None, truncate=0):
    """Write frames of [F] int8 (mask) or [F, 2] uint64 (stat) rows; times are (sec, usec) per frame."""
    dtype = np.dtype("<u8") if product == "stat" else np.dtype("i1")
    with open(path, "wb") as out:
        for i, (seq, row) in enumerate(zip(seqs, rows)):
            out.write(struct.pack("<I", META_SIZE))
            out.write(metadata(product, seq, coarse_freq, *([] if times is None else [times[i]])))
            out.write(np.ascontiguousarray(row, dtype=dtype).tobytes())
        if truncate:
            out.write(b"\0" * truncate)                                    # a frame still being written
    return path
