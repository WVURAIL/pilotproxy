"""dtv_mask and dtv_stat files of the CHIME upgrade, as Kotekan's rawFileWrite writes them.

config/chime/dtv.j2 writes each product with rawFileWrite under dtv_output_dir, 1024 frames per file, as
<host>_dtv_<product>_n<numa>_<number, 7 digits>.raw. A frame is one detector block of 16384 samples. rawFileWrite
writes each frame as

- the metadata size, little-endian uint32 (148888 for chordMetadata);
- the frame's chordMetadata, serialized as chordMetadataFormat (lib/metadata/chordMetadata.cpp);
- the payload: dtv_mask [1, F] int8 (1 rejects) or dtv_stat [1, F, 2] uint64 [n_peak, d_rho], F = 16.

The offsets below are those of chordMetadataFormat in the little-endian LP64 ABI of Kotekan c769e513b (#1995),
where time_downsampling_fpga is an int64 (kotekan#1787). They differ from the c81def55 layout of
capture_reference.py from the array name on. first_packet_recv_time is the host's arrival time of the first
packet of the voltage frame the block came from (iceBoardStandard), not a GPS time. A frame cut short at the end
of a file, one still being written, is left out.
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np

METADATA_SIZE = 148888
METADATA_LIMITS = (10, 24, 24, 12288, 128, 8)    # max_dim, max_name, max_dimname, max_freq, max_stream_ids, max_rfi
NUM_FREQ = 16
# product: (payload dtype, Kotekan DataType, trailing shape after [1, F])
PRODUCTS = {"mask": (np.int8, 9, ()), "stat": (np.uint64, 6, (2,))}
# offsets in a frame record: the uint32 size, then chordMetadataFormat from byte 4
_META = 4
_OFFSETS = dict(limits=_META + 0, frame_counter=_META + 24, fpga_seq_num=_META + 32,
                time_downsampling_fpga=_META + 40, name=_META + 48, type=_META + 72, dims=_META + 76,
                dim=_META + 80, nfreq=_META + 528, coarse_freq=_META + 532, recv_time=_META + 148872)
FILE_NAME = re.compile(r"^(?P<prefix>.*dtv_(?P<product>mask|stat)(?P<numa>_n\d+)?)_(?P<number>\d{7})\.raw$")


def frame_dtype(product: str, num_freq: int = NUM_FREQ) -> np.dtype:
    """Return the numpy record of one frame of a product."""
    payload, _, tail = PRODUCTS[product]
    return np.dtype(dict(
        names=["metadata_size", "limits", "frame_counter", "fpga_seq_num", "time_downsampling_fpga", "name", "type",
               "dims", "dim", "nfreq", "coarse_freq", "recv_time", "data"],
        formats=["<u4", ("<i4", 6), "<i4", "<i8", "<i8", "S24", "<i4", "<i4", ("<i4", 10), "<i4", ("<i4", num_freq),
                 ("<i8", 2), (np.dtype(payload).newbyteorder("<"), (1, num_freq, *tail))],
        offsets=[0, *(_OFFSETS[k] for k in ("limits", "frame_counter", "fpga_seq_num", "time_downsampling_fpga",
                                           "name", "type", "dims", "dim", "nfreq", "coarse_freq", "recv_time")),
                 _META + METADATA_SIZE],
        itemsize=_META + METADATA_SIZE + np.dtype(payload).itemsize * num_freq * int(np.prod(tail, dtype=int))))


def read_file(path: str | Path, product: str | None = None, num_freq: int = NUM_FREQ) -> dict[str, np.ndarray]:
    """Return the frames of one file: fpga_seq_num, time_ns (-1 where not recorded), coarse_freq [N, F], data.

    data is [N, F] int8 for dtv_mask and [N, F, 2] uint64 for dtv_stat. The product comes from the file name
    unless given. Every frame must carry chordMetadata of this layout, named for the product.
    """
    path = Path(path)
    if product is None:
        match = FILE_NAME.match(path.name)
        if not match:
            raise ValueError(f"{path}: not a dtv_mask or dtv_stat raw file name")
        product = match["product"]
    record = frame_dtype(product, num_freq)
    count = os.path.getsize(path) // record.itemsize
    frames = np.fromfile(path, dtype=record, count=count)
    _, data_type, _ = PRODUCTS[product]
    checks = [(frames["metadata_size"] == METADATA_SIZE, "metadata size is not 148888 (chordMetadata)"),
              ((frames["limits"] == METADATA_LIMITS).all(axis=1), "chordMetadata limits differ from this layout"),
              (frames["name"] == f"dtv_{product}".encode(), f"array name is not dtv_{product}"),
              (frames["type"] == data_type, f"array type is not {data_type}"),
              (frames["nfreq"] == num_freq, f"frame does not hold {num_freq} frequencies"),
              (frames["fpga_seq_num"] >= 0, "frame has no fpga_seq_num")]
    for ok, message in checks:
        if not ok.all():
            raise ValueError(f"{path}: frame {int(np.argmin(ok))}: {message}")
    sec, usec = frames["recv_time"][:, 0], frames["recv_time"][:, 1]
    return dict(fpga_seq_num=frames["fpga_seq_num"].copy(),
                time_ns=np.where(sec > 0, sec * 10**9 + usec * 1000, -1),
                coarse_freq=frames["coarse_freq"].copy(),
                data=frames["data"][:, 0].copy())


def product_files(root: str | Path, product: str) -> list[str]:
    """Return the raw files of a product under root, searched recursively, by writer and then file number."""
    found = []
    for path in glob.glob(os.path.join(str(root), "**", f"*dtv_{product}*.raw"), recursive=True):
        match = FILE_NAME.match(os.path.basename(path))
        if match and match["product"] == product:
            found.append((os.path.dirname(path), match["prefix"], int(match["number"]), path))
    return [path for *_, path in sorted(found)]


def read_channel(root: str | Path, product: str, freq_id: int, num_freq: int = NUM_FREQ):
    """Return (fpga_seq_num, time_ns, rows) of one coarse frequency over every file of a product under root.

    Frames are in fpga_seq_num order. A frame recorded twice (a copy of a file) is kept once; two different frames
    with one fpga_seq_num, as two runs on either side of an F-engine resync give, are refused.
    """
    seqs, times, rows = [], [], []
    for path in product_files(root, product):
        frames = read_file(path, product, num_freq)
        hit = frames["coarse_freq"] == freq_id
        at = np.flatnonzero(hit.any(axis=1))
        if not at.size:
            continue
        column = hit[at].argmax(axis=1)
        seqs.append(frames["fpga_seq_num"][at])
        times.append(frames["time_ns"][at])
        rows.append(frames["data"][at, column])
    if not seqs:
        tail = PRODUCTS[product][2]
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, *tail), PRODUCTS[product][0])
    seq, time_ns, data = np.concatenate(seqs), np.concatenate(times), np.concatenate(rows)
    order = np.argsort(seq, kind="stable")
    seq, time_ns, data = seq[order], time_ns[order], data[order]
    repeat = np.flatnonzero(np.diff(seq) == 0)
    for i in repeat:
        if not np.array_equal(data[i], data[i + 1]):
            raise ValueError(f"dtv_{product} frames at fpga_seq_num {seq[i]} differ (an F-engine resync?); "
                             "read each run on its own")
    keep = np.ones(seq.size, bool)
    keep[repeat + 1] = False
    return seq[keep], time_ns[keep], data[keep]


def pilot_freq_id(channel: int) -> int:
    """Return the CHIME freq ID of the coarse frequency that holds an ATSC channel's pilot (centre 800 - 0.390625 ID MHz)."""
    from pilot_proxy.atsc_channels import physical_channel_to_pilot_hz

    return int(round((800e6 - physical_channel_to_pilot_hz(channel)) / 390625.0))
