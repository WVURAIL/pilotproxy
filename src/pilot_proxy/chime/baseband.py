"""CHIME baseband captures cut into detector frames, for the baseband checks of test plan C2b.

C2b compares consecutive detector frames of a capture with the pairs the stage recorded for the same frames, so a
capture is cut at the fpga_seq_num of the recorded dtv_stat frames (raw_files.read_channel), 16384 samples each.
Two capture layouts are pinned from Kotekan c769e513b:

- the raw files of BasebandWriter (lib/stages/BasebandWriter.cpp, lib/utils/BasebandFileRaw.cpp),
  <root_path>/baseband_raw_<event>/baseband_<event>_<freq_id>.data: slots of BasebandMetadataFormat
  (lib/metadata/BasebandMetadata.cpp, 96 bytes) and slot_samples x num_elements bytes, of which the first
  valid_to samples hold data. basebandReadout on the upgrade sends slots of 16384 / 32 = 512 samples
  (config/chime/chime_upgrade_2numa.j2, baseband_output_buffers), as baseband_archiver.py assumes.
- the HDF5 archives that python/kotekan/scripts/baseband_archiver.py makes of them: dataset baseband
  [time, input] uint8 from attribute time0_fpga_count, one file per event and freq_id. The archiver fills samples
  missing from the raw file with 0 and does not mark them, so every archived sample reads as present.

Each byte is one complex sample in offset binary, real in the high nibble (int4x2_swapped_withoffset); decode it
with frame_adapter.unpack_chime_offset_binary_i4_to_complex. Inputs are in the order of the F-engine stream, which
the archiver labels with index_map/input from the config's input_reorder.

What the receiving side of the upgrade writes, and how the detector's input order and bad-input mask map onto these
inputs, is not pinned here; docs/RUNNING_THE_DETECTOR.md lists it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FRAME_SAMPLES = 16384
SLOT_SAMPLES = 512
METADATA = np.dtype([("event_id", "<u8"), ("freq_id", "<u8"), ("event_start_seq", "<u8"), ("event_end_seq", "<u8"),
                     ("time0_fpga", "<u8"), ("time0_ctime", "<f8"), ("time0_ctime_offset", "<f8"),
                     ("first_packet_recv_time", "<f8"), ("frame_fpga_seq", "<i8"), ("valid_to", "<i8"),
                     ("fpga0_ns", "<u8"), ("num_elements", "<u4"), ("reserved", "<u4")])


def _capture(freq_id, event_id, start, samples, present):
    return dict(freq_id=int(freq_id), event_id=int(event_id), start_seq=int(start), samples=samples, present=present)


def read_raw(path: str | Path, num_elements: int = 2048, slot_samples: int = SLOT_SAMPLES) -> dict:
    """Return one raw BasebandWriter file as a capture: freq_id, event_id, start_seq, samples [T, E] uint8, present [T].

    Samples between the slots, or past a slot's valid_to, are not present. Every slot must carry the same event,
    frequency and input count.
    """
    record = np.dtype([("meta", METADATA), ("data", "u1", (slot_samples, num_elements))])
    slots = np.fromfile(path, dtype=record, count=Path(path).stat().st_size // record.itemsize)
    if not slots.size:
        raise ValueError(f"{path}: no complete slot of {slot_samples} samples x {num_elements} inputs")
    meta = slots["meta"]
    for field, value in (("event_id", meta["event_id"][0]), ("freq_id", meta["freq_id"][0]),
                         ("num_elements", num_elements)):
        if (meta[field] != value).any():
            raise ValueError(f"{path}: slots differ in {field}, or it is not {value}")
    valid = meta["valid_to"]
    if ((valid < 0) | (valid > slot_samples)).any():
        raise ValueError(f"{path}: valid_to outside [0, {slot_samples}]")
    start = int(meta["frame_fpga_seq"].min())
    stop = int((meta["frame_fpga_seq"] + valid).max())
    samples = np.zeros((stop - start, num_elements), np.uint8)
    present = np.zeros(stop - start, bool)
    for slot, seq, count in zip(slots["data"], meta["frame_fpga_seq"], valid):
        at = int(seq) - start
        if present[at:at + count].any():
            raise ValueError(f"{path}: two slots hold samples from fpga_seq_num {seq}")
        samples[at:at + count] = slot[:count]
        present[at:at + count] = True
    return _capture(meta["freq_id"][0], meta["event_id"][0], start, samples, present)


def read_archive(path: str | Path) -> dict:
    """Return one baseband_archiver HDF5 file as a capture, with every sample present (gaps are not marked)."""
    import h5py

    with h5py.File(path, "r") as handle:
        data = handle["baseband"]
        if data.dtype != np.uint8 or data.ndim != 2:
            raise ValueError(f"{path}: baseband is {data.dtype} {data.shape}, not uint8 [time, input]")
        samples = data[()]
        attrs = handle.attrs
        return _capture(attrs["freq_id"], attrs["event_id"], int(attrs["time0_fpga_count"]), samples,
                        np.ones(len(samples), bool))


def cut_frames(capture: dict, frame_seqs, frame_samples: int = FRAME_SAMPLES) -> tuple[np.ndarray, np.ndarray]:
    """Return the capture's samples of each frame [n, frame_samples, E] and whether each frame is complete.

    frame_seqs are the frames' first fpga_seq_num, as dtv_stat records them. A frame that runs past the capture or
    holds a sample not present is incomplete, and its samples are 0.
    """
    samples, present, start = capture["samples"], capture["present"], capture["start_seq"]
    seqs = np.asarray(frame_seqs, dtype=np.int64)
    frames = np.zeros((seqs.size, frame_samples, samples.shape[1]), np.uint8)
    complete = np.zeros(seqs.size, bool)
    for i, seq in enumerate(seqs):
        at = int(seq) - start
        if 0 <= at and at + frame_samples <= len(samples) and present[at:at + frame_samples].all():
            frames[i] = samples[at:at + frame_samples]
            complete[i] = True
    return frames, complete
