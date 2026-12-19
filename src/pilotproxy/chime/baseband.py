"""CHIME baseband captures: the raw files and archives of a dump, cut into detector frames.

A capture is one frequency of one baseband event. Two capture layouts are pinned from Kotekan:

- the raw files of BasebandWriter (lib/stages/BasebandWriter.cpp, lib/utils/BasebandFileRaw.cpp),
  <root_path>/baseband_raw_<event>/baseband_<event>_<freq_id>.data: slots of BasebandMetadataFormat
  (lib/metadata/BasebandMetadata.cpp, 96 bytes) and slot_samples x num_elements bytes, of which the first
  valid_to samples hold data. basebandReadout on the upgrade sends slots of 16384 / 32 = 512 samples of 2048
  inputs (chime/upgrade config/chime/chime_upgrade_2numa.j2, baseband_output_buffers) with bufferSend to port
  11027 of outrigger-buffer.chime. The CHIME baseband receiver (config/chime_science_run_recv_baseband.yaml of
  Kotekan master, added in #927, removed from develop in #1659) is bufferRecv on that port and BasebandWriter
  with samples_per_data_set 512 and num_elements 2048, root_path /data/baseband_raw/. The metadata layout is the
  same on master and chime/upgrade.
- the HDF5 archives that python/kotekan/scripts/baseband_archiver.py makes of them (archive_version NT_3.1.0):
  dataset baseband [time, input] uint8 from attribute time0_fpga_count, one file per event and freq_id,
  <root>/<yyyy>/<mm>/<dd>/astro_<event>/baseband_<event>_<freq_id>.h5. The archiver fills samples missing from
  the raw file with 0 and does not mark them. 0x00 is -8 - 8i, which no input carries on every input at once in
  real data, so a time sample that is 0x00 on every input is read as missing. The archiver also cuts the dataset to
  the number of samples it read, so the archive of a raw file with lost slots is short by as many samples at its
  end, which the raw file holds.

Each byte is one complex sample in offset binary, real in the high nibble (int4x2_swapped_withoffset). Kotekan's
zeroSamples writes 0x88 (0 + 0i) over the samples of lost packets before basebandReadout and the detector read
them, so a lost sample is a zero in both. Inputs are in the order of the F-engine stream, which the archiver labels
with index_map/input from the config's input_reorder. basebandReadout stamps time0_ctime, the time of the first
sample time0_fpga, and each sample is 2.56 us.
"""
from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Iterable

import numpy as np

FRAME_SAMPLES = 16384
SLOT_SAMPLES = 512
NUM_ELEMENTS = 2048
SAMPLE_SECONDS = 2.56e-6
METADATA = np.dtype([("event_id", "<u8"), ("freq_id", "<u8"), ("event_start_seq", "<u8"), ("event_end_seq", "<u8"),
                     ("time0_fpga", "<u8"), ("time0_ctime", "<f8"), ("time0_ctime_offset", "<f8"),
                     ("first_packet_recv_time", "<f8"), ("frame_fpga_seq", "<i8"), ("valid_to", "<i8"),
                     ("fpga0_ns", "<u8"), ("num_elements", "<u4"), ("reserved", "<u4")])


FILE_NAME = re.compile(r"^baseband_(?P<event>\d+)_(?P<freq>\d+)\.(?P<kind>data|h5)$")


def freq_mhz(freq_id: int) -> float:
    """Return the centre frequency of a CHIME freq_id (800 MHz down in steps of 400 / 1024 MHz)."""
    return 800.0 - 400.0 / 1024 * int(freq_id)


def _capture(freq_id, event_id, start, samples, present, time0_fpga, time0_ctime, problems=()):
    return dict(freq_id=int(freq_id), event_id=int(event_id), start_seq=int(start), samples=samples, present=present,
                time0_fpga=int(time0_fpga), time0_ctime=float(time0_ctime), problems=list(problems))


def read_raw(path: str | Path, num_elements: int = NUM_ELEMENTS, slot_samples: int = SLOT_SAMPLES) -> dict:
    """Return one raw BasebandWriter file as a capture.

    A capture holds freq_id, event_id, start_seq, samples [T, E] uint8, present [T], time0_fpga, time0_ctime and
    problems. Samples between the slots, or past a slot's valid_to, are not present. Every slot must carry the same
    event, frequency and input count. Bytes after the last whole slot are listed in problems.

    basebandReadout stamps every slot of a dump with the dump's window (event_start_seq, event_end_seq) and its
    first sample (time0_fpga), and writes only samples inside the window. BasebandFileRaw appends to a file that
    exists, so an event_id sent twice gives one file of two dumps: its slots differ in those fields and it is
    refused. So is a file whose slots span more samples than the window, which bounds the memory of the read.

    basebandReadout fills every slot of a capture but the last, so a file of several slots with no full one, or
    with a slot that does not parse, was not written with slot_samples and is refused.
    """
    size = Path(path).stat().st_size
    record = np.dtype([("meta", METADATA), ("data", "u1", (slot_samples, num_elements))])
    slots = np.fromfile(path, dtype=record, count=size // record.itemsize)
    problems = []
    if size % record.itemsize:
        problems.append(f"{size % record.itemsize} bytes after the last whole slot (a file still being written?)")
    if not slots.size:
        raise ValueError(f"{path}: no complete slot of {slot_samples} samples x {num_elements} inputs")
    meta = slots["meta"]
    hint = f"are its slots {slot_samples} samples (--slot-samples)?"
    for field, value in (("event_id", meta["event_id"][0]), ("freq_id", meta["freq_id"][0]),
                         ("num_elements", num_elements)):
        if (meta[field] != value).any():
            raise ValueError(f"{path}: slots differ in {field}, or it is not {value}; {hint}")
    for field in ("event_start_seq", "event_end_seq", "time0_fpga"):
        if (meta[field] != meta[field][0]).any():
            raise ValueError(f"{path}: slots differ in {field}: the file holds more than one dump; {hint}")
    valid = meta["valid_to"]
    if ((valid < 0) | (valid > slot_samples)).any():
        raise ValueError(f"{path}: valid_to outside [0, {slot_samples}]; {hint}")
    if (len(slots) > 1 or size % record.itemsize) and not (valid == slot_samples).any():
        raise ValueError(f"{path}: more than one slot and none holds {slot_samples} samples; {hint}")
    start = int(meta["frame_fpga_seq"].min())
    stop = int((meta["frame_fpga_seq"] + valid).max())
    window = int(meta["event_end_seq"][0]) - int(meta["event_start_seq"][0])
    if stop - start > window:
        raise ValueError(f"{path}: the slots span {stop - start} samples, more than the event window of {window}; "
                         f"{hint}")
    # basebandReadout writes only samples inside [event_start_seq, event_end_seq)
    if start < int(meta["event_start_seq"][0]) or stop > int(meta["event_end_seq"][0]):
        raise ValueError(f"{path}: the slots hold samples {start} to {stop}, outside the event window "
                         f"{int(meta['event_start_seq'][0])} to {int(meta['event_end_seq'][0])}")
    samples = np.zeros((stop - start, num_elements), np.uint8)
    present = np.zeros(stop - start, bool)
    for slot, seq, count in zip(slots["data"], meta["frame_fpga_seq"], valid):
        at = int(seq) - start
        if present[at:at + count].any():
            raise ValueError(f"{path}: two slots hold samples from fpga_seq_num {seq}")
        samples[at:at + count] = slot[:count]
        present[at:at + count] = True
    if not present.all():
        problems.append(f"{int((~present).sum())} samples missing between slots")
    return _capture(meta["freq_id"][0], meta["event_id"][0], start, samples, present, meta["time0_fpga"][0],
                    meta["time0_ctime"][0], problems)


def read_archive(path: str | Path, num_elements: int = NUM_ELEMENTS) -> dict:
    """Return one baseband_archiver HDF5 file as a capture; a sample that is 0x00 on every input is not present."""
    import h5py

    with h5py.File(path, "r") as handle:
        data = handle["baseband"]
        if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] != num_elements:
            raise ValueError(f"{path}: baseband is {data.dtype} {data.shape}, not uint8 [time, {num_elements} inputs]")
        samples = data[()]
        attrs = handle.attrs
        present = samples.any(axis=1)
        problems = [] if present.all() else [
            f"{int((~present).sum())} samples filled with 0 by the archiver, which also cuts at least as many from "
            "the end of the capture"]
        return _capture(attrs["freq_id"], attrs["event_id"], int(attrs["time0_fpga_count"]), samples, present,
                        int(attrs["time0_fpga_count"]), attrs.get("time0_ctime", np.nan), problems)


def read_capture(path: str | Path, slot_samples: int = SLOT_SAMPLES) -> dict:
    """Return a raw file (.data) or an archive (.h5) as a capture, with its path."""
    path = Path(path)
    if path.suffix == ".h5":
        capture = read_archive(path)
    else:
        capture = read_raw(path, slot_samples=slot_samples)
    match = FILE_NAME.match(path.name)
    if match and (int(match["event"]), int(match["freq"])) != (capture["event_id"], capture["freq_id"]):
        raise ValueError(f"{path}: the file holds event {capture['event_id']}, freq_id {capture['freq_id']}")
    capture["path"] = str(path)
    return capture


def capture_files(paths: Iterable[str | Path], freq_ids: Iterable[int] | None = None) -> list[Path]:
    """Return the capture files baseband_<event>_<freq_id>.data or .h5 among paths (files, directories or globs).

    Other files of a directory or a glob are passed over. A path that names one file must have a capture's name.
    """
    wanted = None if freq_ids is None else {int(f) for f in freq_ids}
    found = set()
    for spec in paths:
        spec = str(spec)
        if Path(spec).is_dir():
            candidates = glob.glob(str(Path(spec) / "**" / "baseband_*"), recursive=True)
        else:
            candidates = glob.glob(spec) or [spec]
            if candidates == [spec] and not FILE_NAME.match(Path(spec).name):
                raise ValueError(f"{spec}: not named baseband_<event>_<freq_id>.data or .h5")
        for name in candidates:
            match = FILE_NAME.match(Path(name).name)
            if match and (wanted is None or int(match["freq"]) in wanted):
                found.add(Path(name))
    return sorted(found)


def prefer_raw(paths: Iterable[str | Path]) -> tuple[list[Path], dict[Path, list[Path]]]:
    """Return paths without the archives of a capture that is also there as a raw file, and {raw file: archives}.

    A raw file holds every sample its archive holds, so the capture is read once, from the raw file. A raw file
    still being written, or cut short, can hold fewer: chime_baseband_detect.py then reads the archives too and
    keeps the copy with more samples present.
    """
    paths = [Path(p) for p in paths]
    raw = {}
    for path in paths:
        match = FILE_NAME.match(path.name)
        if match and match["kind"] == "data":
            raw.setdefault((match["event"], match["freq"]), path)
    kept, skipped = [], {}
    for path in paths:
        match = FILE_NAME.match(path.name)
        if match and match["kind"] == "h5" and (match["event"], match["freq"]) in raw:
            skipped.setdefault(raw[match["event"], match["freq"]], []).append(path)
        else:
            kept.append(path)
    return kept, skipped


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
