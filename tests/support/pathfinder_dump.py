"""Pathfinder baseband dump files, byte for byte as Kotekan writes them (kotekan#1954, 8aa92575c).

basebandReadout::extract_data cuts a frequency's window [start, start + length) into slots of 4096 samples from
the window start, each with a BasebandMetadata, and pads the last slot with 0x88 past valid_to. BasebandWriter
writes each slot to <root>/baseband_raw_<event>/baseband_<event>_<freq_id>.data as the 96-byte
BasebandMetadataFormat (zeroed, so reserved is 0) and the slot's 4096 x 128 bytes.
"""
from pathlib import Path

import numpy as np

from pilot_proxy.chime.baseband import METADATA
from pilot_proxy.pathfinder_baseband import NUM_ELEMENTS, SLOT_SAMPLES, ZERO_SAMPLE

FPGA0_NS = 1_767_225_600_000_000_000
SEQ_NS = 5120


def encode(real, imag):
    """Return int4x2_swapped_withoffset bytes: real + 8 in the high nibble, imaginary + 8 in the low."""
    return (((np.asarray(real) + 8) << 4) | (np.asarray(imag) + 8)).astype(np.uint8)


def write_dump(root, event_id, freq_id, start_seq, samples, event_start_seq=None, event_end_seq=None):
    """Write the dump of one frequency, samples [T, 128] stored bytes from start_seq; return the file path."""
    samples = np.asarray(samples, np.uint8)
    assert samples.shape[1] == NUM_ELEMENTS
    event_start_seq = start_seq if event_start_seq is None else event_start_seq
    event_end_seq = start_seq + len(samples) if event_end_seq is None else event_end_seq
    directory = Path(root) / f"baseband_raw_{event_id}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"baseband_{event_id}_{freq_id}.data"
    time0 = (FPGA0_NS + start_seq * SEQ_NS) / 1e9
    with open(path, "ab") as out:
        for at in range(0, len(samples), SLOT_SAMPLES):
            meta = np.zeros(1, METADATA)
            valid = min(SLOT_SAMPLES, len(samples) - at)
            meta["event_id"], meta["freq_id"] = event_id, freq_id
            meta["event_start_seq"], meta["event_end_seq"] = event_start_seq, event_end_seq
            meta["time0_fpga"], meta["time0_ctime"], meta["time0_ctime_offset"] = start_seq, time0, 0.0
            meta["frame_fpga_seq"], meta["valid_to"] = start_seq + at, valid
            meta["fpga0_ns"], meta["num_elements"], meta["reserved"] = FPGA0_NS, NUM_ELEMENTS, 0
            slot = np.full((SLOT_SAMPLES, NUM_ELEMENTS), ZERO_SAMPLE, np.uint8)
            slot[:valid] = samples[at:at + valid]
            out.write(meta.tobytes() + slot.tobytes())
    return path
