"""CHIME baseband captures written as Kotekan and baseband_archiver.py write them.

basebandReadout (chime/upgrade lib/stages/basebandReadout.cpp extract_data) cuts a frequency's window into slots of
512 samples x 2048 inputs from the window start, each with a BasebandMetadata: time0_fpga the first sample,
time0_ctime its time, frame_fpga_seq the slot's first sample, valid_to its samples and reserved -1. It clears the
last slot past valid_to with 0; write_raw leaves STALE there instead, so a reader that takes those bytes is caught.
BasebandWriter writes each slot to <root>/baseband_raw_<event>/baseband_<event>_<freq_id>
.data as the 96-byte BasebandMetadataFormat and the slot's bytes. baseband_archiver.py writes the samples of a raw
file to the dataset baseband [time, input] of <root>/<yyyy>/<mm>/<dd>/astro_<event>/baseband_<event>_<freq_id>.h5
with the attributes below, and fills the samples the raw file misses with 0.
"""
from pathlib import Path

import h5py
import numpy as np

from pilot_proxy.chime.baseband import METADATA, SLOT_SAMPLES

FPGA0_NS = 1_765_000_000_000_000_000
SEQ_NS = 2560
STALE = 0x5A            # what a reused slot holds past valid_to


def encode(real, imag):
    """Return int4x2_swapped_withoffset bytes: real + 8 in the high nibble, imaginary + 8 in the low."""
    return (((np.asarray(real) + 8) << 4) | (np.asarray(imag) + 8)).astype(np.uint8)


def ctime(seq):
    return (FPGA0_NS + seq * SEQ_NS) / 1e9


def write_raw(root, event_id, freq_id, start_seq, samples, slot_samples=SLOT_SAMPLES):
    """Write one frequency's capture, samples [T, E] stored bytes from start_seq; return the file path."""
    samples = np.asarray(samples, np.uint8)
    directory = Path(root) / f"baseband_raw_{event_id}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"baseband_{event_id}_{freq_id}.data"
    with open(path, "ab") as out:
        for at in range(0, len(samples), slot_samples):
            meta = np.zeros(1, METADATA)
            valid = min(slot_samples, len(samples) - at)
            meta["event_id"], meta["freq_id"] = event_id, freq_id
            meta["event_start_seq"], meta["event_end_seq"] = start_seq, start_seq + len(samples)
            meta["time0_fpga"], meta["time0_ctime"] = start_seq, ctime(start_seq)
            meta["first_packet_recv_time"] = ctime(start_seq) + 0.25
            meta["frame_fpga_seq"], meta["valid_to"] = start_seq + at, valid
            meta["fpga0_ns"], meta["num_elements"], meta["reserved"] = FPGA0_NS, samples.shape[1], 0xFFFFFFFF
            slot = np.full((slot_samples, samples.shape[1]), STALE, np.uint8)
            slot[:valid] = samples[at:at + valid]
            out.write(meta.tobytes() + slot.tobytes())
    return path


def write_archive(root, event_id, freq_id, start_seq, samples):
    """Write one frequency's capture as baseband_archiver.py does; return the file path."""
    samples = np.asarray(samples, np.uint8)
    directory = Path(root) / "2026" / "12" / "15" / f"astro_{event_id}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"baseband_{event_id}_{freq_id}.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs.update(archive_version="NT_3.1.0", delta_time=2.56e-06, event_id=event_id, freq_id=freq_id,
                            freq=800.0 - 400.0 / 1024 * freq_id, time0_fpga_count=np.uint64(start_seq),
                            time0_ctime=ctime(start_seq), time0_ctime_offset=0.0,
                            first_packet_recv_time=ctime(start_seq) + 0.25)
        handle["baseband"] = samples
        handle["baseband"].attrs["axis"] = ["time", "input"]
        inputs = np.zeros(samples.shape[1], np.dtype([("chan_id", "<u2"), ("correlator_input", "S32")]))
        handle["index_map/input"] = inputs
    return path

