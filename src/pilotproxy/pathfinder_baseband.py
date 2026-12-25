"""Pathfinder baseband dumps replayed through the detector, for a bit-for-bit check of the live dtv_stat.

The facts below are from Kotekan ar/chord_baseband_dump 8aa92575c (kotekan#1954; the chord branch carries it up to
6c52f116d) for the dumps and pilotproxy-core6 c769e513b (kotekan#2004) for the detector.

Dump files
    recv_baseband.j2 runs BasebandWriter on the baseband VM with root_path /mnt/cs00/data/baseband_raw. It writes one file per
    event and frequency, <root_path>/baseband_raw_<event_id>/baseband_<event_id>_<freq_id>.data
    (BasebandWriter.cpp write_data, BasebandFileRaw.cpp adds ".data"). A file is a run of slots, each a
    BasebandMetadataFormat (BasebandMetadata.cpp, 96 bytes, little-endian) followed by 4096 samples of 128 bytes
    (telescope.j2 baseband_samples_per_frame and num_dishes = 64, two polarizations). A slot's frame_fpga_seq is the
    seq of its first sample and valid_to its number of samples; basebandReadout fills each slot from the window start
    and pads the last one past valid_to (0x88 from 8aa92575c, zeros before). The writer appends to a file that
    exists, so a reused event_id gives a file of two dumps.

Samples
    Each byte is one complex sample, int4x2_swapped_withoffset (DataType.hpp): the high nibble is the real part and
    the low nibble the imaginary part, each stored as value + 8. Byte p * 64 + d of a sample is polarization p of dish
    d ([P, D], CHORDBeamformer order). basebandReadout::extract_data copies these bytes unchanged from
    host_voltage_buffer [T, F, P, D], the buffer cudaCopyToRingbuffer moves into the detector's voltage ring
    (pathfinder.j2 run_send_voltage). Between the ring and the dump there is no reorder, conjugation or requantization.

Detector frames
    cudaPilotProxyDetector reads blocks of 8192 samples (128 windows of 64) from its voltage ring, from the first
    sample of the stream, and stamps each block's dtv_stat with block_seq, the seq of its first sample
    (cudaPilotProxyDetector.cpp execute). The block grid is set by the capture's first frame, not by seq modulo 8192,
    and a dump window is cut where the trigger puts it, so the replay takes the block starts from the live dtv_stat
    and uses only the blocks the dump holds whole. NDArrayTimeConcat puts block i of a recorded window at the
    window's fpga_seq_num + i * 8192, and fills a missing block with 0xFF bytes.

Packing
    The packer (cudaPilotProxyPacker.cu) makes 128 rows of 64 samples per stream s = p * 64 + d, reverses each row
    when the bundle sets time_reverse_detector_windows_before_kernel, and XORs each byte with 0x88, which leaves the
    nibbles in two's complement. A stream whose bad feed mask element is 0 is packed as zero. The mask element of a
    block is the bufferBadInputs frame stamped with the block's seq (bf_mask_lifetime_in_samples is 8192 in
    pathfinder.j2). Here a masked stream's bytes are set to 0x88 (0 + 0i) and the block goes through
    capture_reference, the CPU reference of the stage, so the pair is the one the stage computes.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from pilotproxy.capture_reference import (
    CaptureGeometry,
    detector_rows_from_voltage,
    expected_matched_filter_row_projections,
)
from pilotproxy.chime.baseband import METADATA
from pilotproxy.fine_decision import (
    FINE_DECISION_VERSION,
    MISSING_ROW,
    fine_stat_v3,
    v3_word,
)
from pilotproxy.fxfft import fine_power_fx

NUM_DISHES = 64
NUM_ELEMENTS = 2 * NUM_DISHES
SLOT_SAMPLES = 4096
WINDOW_SAMPLES = 64
BLOCK_SAMPLES = 128 * WINDOW_SAMPLES
SLOT_BYTES = METADATA.itemsize + SLOT_SAMPLES * NUM_ELEMENTS
ZERO_SAMPLE = 0x88
# freq_id: ATSC channel of the Pathfinder pilots (channel 37 is the control)
PILOTS = {2531: 18, 2715: 24, 2869: 29, 3115: 37}
FILE_NAME = re.compile(r"^baseband_(?P<event>\d+)_(?P<freq>\d+)\.data$")
# receiver_channel_id = coarse_channel_index + offset, and the coarse channel width, of each namespace (the
# receiver profiles' metadata.channel_id_map: CHIME freq_id f is centred at 800 MHz - f * 390625 Hz)
NAMESPACES = {"chord_freq_id": (0, 195312.5), "chime_freq_id": (1, 390625.0)}
# a dtv_stat row the detector did not evaluate, and one NDArrayTimeConcat filled for a missing block
NOT_EVALUATED = (0, MISSING_ROW)
MISSING_BLOCK = (MISSING_ROW, MISSING_ROW)


@dataclass
class Dump:
    """One dump file: the samples of one frequency of one event, by fpga_seq_num from start_seq."""

    path: str
    event_id: int
    freq_id: int
    start_seq: int
    samples: np.ndarray            # [T, 128] uint8, the stored bytes
    present: np.ndarray            # [T] bool, False between slots and past each slot's valid_to
    event_start_seq: int
    event_end_seq: int
    slots: int
    problems: list[str] = field(default_factory=list)

    @property
    def stop_seq(self) -> int:
        return self.start_seq + len(self.samples)


def read_dump(path: str | Path) -> Dump:
    """Read one BasebandWriter file of the Pathfinder.

    Raises ValueError for a file that is not a Pathfinder dump of one event and frequency. A trailing partial slot,
    a gap between slots or a slot not on the event's window is reported in ``problems``; the samples it misses are
    not present.
    """
    path = Path(path)
    size = path.stat().st_size
    record = np.dtype([("meta", METADATA), ("data", "u1", (SLOT_SAMPLES, NUM_ELEMENTS))])
    slots = np.fromfile(path, dtype=record, count=size // record.itemsize)
    problems = []
    if size % record.itemsize:
        problems.append(f"{size % record.itemsize} bytes after the last whole slot (a file still being written, "
                        "or BasebandFileRaw found it corrupt and dropped the writes after)")
    if not slots.size:
        raise ValueError(f"{path}: no whole slot of {SLOT_SAMPLES} samples x {NUM_ELEMENTS} inputs")
    meta = slots["meta"]
    for name in ("event_id", "freq_id", "event_start_seq", "event_end_seq", "num_elements"):
        if (meta[name] != meta[name][0]).any():
            raise ValueError(f"{path}: the slots differ in {name}")
    if int(meta["num_elements"][0]) != NUM_ELEMENTS:
        raise ValueError(f"{path}: num_elements is {int(meta['num_elements'][0])}, not {NUM_ELEMENTS}")
    match = FILE_NAME.match(path.name)
    if match and (int(match["event"]), int(match["freq"])) != (int(meta["event_id"][0]), int(meta["freq_id"][0])):
        raise ValueError(f"{path}: the slots are of event {int(meta['event_id'][0])}, "
                         f"frequency {int(meta['freq_id'][0])}")
    valid = meta["valid_to"].astype(np.int64)
    if ((valid < 0) | (valid > SLOT_SAMPLES)).any():
        raise ValueError(f"{path}: valid_to outside [0, {SLOT_SAMPLES}]")
    seqs = meta["frame_fpga_seq"].astype(np.int64)
    start, stop = int(seqs.min()), int((seqs + valid).max())
    samples = np.full((stop - start, NUM_ELEMENTS), ZERO_SAMPLE, np.uint8)
    present = np.zeros(stop - start, bool)
    for slot, seq, count in zip(slots["data"], seqs, valid):
        at = int(seq) - start
        if present[at:at + count].any():
            raise ValueError(f"{path}: two slots hold samples from fpga_seq_num {seq}")
        samples[at:at + count] = slot[:count]
        present[at:at + count] = True
    if not present.all():
        problems.append(f"{int((~present).sum())} samples missing between slots")
    if (np.diff(seqs) < 0).any():
        problems.append("slots out of time order")
    event_start, event_end = int(meta["event_start_seq"][0]), int(meta["event_end_seq"][0])
    if start < int(meta["time0_fpga"][0]) or stop > event_end:
        problems.append(f"samples [{start}, {stop}) outside the event window [{event_start}, {event_end})")
    return Dump(str(path), int(meta["event_id"][0]), int(meta["freq_id"][0]), start, samples, present,
                event_start, event_end, len(slots), problems)


def dump_files(paths: Iterable[str | Path], freq_ids: Iterable[int] | None = None) -> list[Path]:
    """Return the dump files among paths (files, directories searched below, or globs), of freq_ids if given."""
    wanted = None if freq_ids is None else {int(f) for f in freq_ids}
    found = set()
    for spec in paths:
        spec = str(spec)
        if Path(spec).is_dir():
            candidates = glob.glob(str(Path(spec) / "**" / "baseband_*.data"), recursive=True)
        else:
            candidates = glob.glob(spec) or [spec]
        for name in candidates:
            match = FILE_NAME.match(Path(name).name)
            if match and (wanted is None or int(match["freq"]) in wanted):
                found.add(Path(name))
    return sorted(found)


@dataclass(frozen=True)
class Channel:
    """A bound channel of a runtime bundle: its weights, the time reversal of its windows and its word."""

    freq_id: int
    physical_channel: int
    weights: bytes
    time_reverse: bool
    word_q16: int


def load_bundle(bundle_dir: str | Path, namespace: str = "chord_freq_id",
                window_samples: int = WINDOW_SAMPLES) -> dict[int, Channel]:
    """Return {freq_id: Channel} of the bundle's channels the stage binds (calibrated, or the control).

    The bundle must be fine_decision_v3 in the given receiver_channel_id_namespace with windows of window_samples
    (chord_freq_id and 64 for the Pathfinder, chime_freq_id and 128 for CHIME), and weights.bin must have the
    digest pilot_profiles.json states, as the stage checks at load. Each row must bind one physical channel, one
    receiver_channel_id (coarse_channel_index + 1 on CHIME, + 0 on CHORD), a coarse channel that holds the channel's
    pilot, and its own bank row (weight_bank_offset_bytes = weight_bank_index x weight_bank_nbytes): a repeated
    receiver_channel_id gave one channel's weights and word to another.
    """
    from pilotproxy.atsc_channels import physical_channel_to_pilot_hz

    bundle_dir = Path(bundle_dir)
    profiles = json.loads((bundle_dir / "pilot_profiles.json").read_text())
    weights = (bundle_dir / "weights.bin").read_bytes()
    if profiles.get("weights_sha256") != hashlib.sha256(weights).hexdigest():
        raise ValueError(f"{bundle_dir}: weights.bin does not have the weights_sha256 of pilot_profiles.json")
    if profiles.get("receiver_channel_id_namespace") != namespace:
        raise ValueError(f"{bundle_dir}: not a {namespace} bundle")
    reverse = profiles["input_preprocessing"]["time_reverse_detector_windows_before_kernel"]
    if not isinstance(reverse, bool):
        raise ValueError(f"{bundle_dir}: time_reverse_detector_windows_before_kernel is not a boolean")
    if namespace not in NAMESPACES:
        raise ValueError(f"no receiver_channel_id map for the namespace {namespace}")
    offset_id, width_hz = NAMESPACES[namespace]
    seen: dict[str, set] = {"receiver_channel_id": set(), "physical_channel": set(), "weight_bank_index": set()}
    for row in profiles["profiles"]:
        for key, held in seen.items():
            value = row.get(key)
            if value is not None and value in held:
                raise ValueError(f"{bundle_dir}: {key} {value} is in two profile rows")
            held.add(value)
        if row.get("receiver_channel_id") is None:
            continue
        channel, receiver = row["physical_channel"], row["receiver_channel_id"]
        if receiver != row.get("coarse_channel_index", -1 - offset_id) + offset_id:
            raise ValueError(f"{bundle_dir}: channel {channel} has receiver_channel_id {receiver} and "
                             f"coarse_channel_index {row.get('coarse_channel_index')}; {namespace} needs index + "
                             f"{offset_id}")
        if not abs(physical_channel_to_pilot_hz(channel) - float(row["coarse_channel_center_hz"])) <= width_hz / 2:
            raise ValueError(f"{bundle_dir}: the coarse channel of receiver_channel_id {receiver} does not hold the "
                             f"pilot of channel {channel}")
        if row["weight_bank_offset_bytes"] != row["weight_bank_index"] * row["weight_bank_nbytes"]:
            raise ValueError(f"{bundle_dir}: channel {channel} does not read its own bank row")
    channels = {}
    for row in profiles["profiles"]:
        calibration = row["fine_calibration"]
        if calibration.get("status") not in ("calibrated", "control") or row.get("receiver_channel_id") is None:
            continue
        if calibration.get("decision_version") != FINE_DECISION_VERSION:
            raise ValueError(f"{bundle_dir}: channel {row['physical_channel']} is not {FINE_DECISION_VERSION}")
        offset, nbytes = int(row["weight_bank_offset_bytes"]), int(row["weight_bank_nbytes"])
        if nbytes != 3 * window_samples or offset + nbytes > len(weights):
            raise ValueError(f"{bundle_dir}: channel {row['physical_channel']} has no 3 x {window_samples}-sample "
                             "weights")
        freq_id = int(row["receiver_channel_id"])
        channels[freq_id] = Channel(freq_id, int(row["physical_channel"]), weights[offset:offset + nbytes], reverse,
                                    v3_word(calibration))
    return channels


def block_stat(block: np.ndarray, channel: Channel, good: np.ndarray | None = None,
               elements: int | None = None) -> tuple[int, int]:
    """Return the [n_peak, d_rho] the stage computes for one block [128 * K, E] of stored bytes.

    K is the channel's window (64 on the Pathfinder, 128 on CHIME) and E the inputs (128 or 2048). good is the bad
    feed mask of the block, [E] with 0 for an input the stage packs as zero, or None when the stage sums every input.
    With elements, a block of another input count is refused.
    """
    block = np.asarray(block, np.uint8)
    window = len(channel.weights) // 3
    samples = 128 * window
    if block.ndim != 2 or block.shape[0] != samples or block.shape[1] % 2:
        raise ValueError(f"a block is [{samples}, 2 x dishes] bytes, not {list(block.shape)}")
    if elements is not None and block.shape[1] != elements:
        raise ValueError(f"a block has {elements} inputs, not {block.shape[1]}")
    elements = block.shape[1]
    if good is not None:
        good = np.asarray(good).reshape(-1)
        if good.shape != (elements,):
            raise ValueError(f"the mask has {good.size} inputs, not {elements}")
        block = np.where(good != 0, block, np.uint8(ZERO_SAMPLE))
    geometry = CaptureGeometry(num_times=samples, k=window, frequency_ids=(channel.freq_id,),
                               num_dishes=elements // 2)
    real, imag = detector_rows_from_voltage(np.ascontiguousarray(block).reshape(-1), 0, channel.time_reverse,
                                            geometry=geometry)
    projections = expected_matched_filter_row_projections(real, imag, channel.weights)
    stat = fine_stat_v3(fine_power_fx(projections, num_streams=elements))
    return stat.n_peak, stat.d_rho


def live_rows(paths: Iterable[str | Path], freq_ids: Iterable[int],
              seq_range: tuple[int, int] | None = None) -> dict[int, dict[int, tuple[int, int]]]:
    """Return {freq_id: {block seq: (n_peak, d_rho)}} from recorded dtv_stat files (files, directories or globs).

    Reads recv's one-frame and several-frame files (kotekan#1925) and combined files. Block i of a window starts at
    the window's fpga_seq_num + i * time_downsampling_fpga, which must be 8192. With seq_range, windows that start
    at or after its end are not read. A block recorded twice with different values stops the read.
    """
    from pilotproxy.run_files import read_attrs, read_rows, windows

    files = set()
    for spec in paths:
        spec = str(spec)
        if Path(spec).is_dir():
            files.update(glob.glob(str(Path(spec) / "**" / "dtv_stat*.h5"), recursive=True))
        else:
            files.update(glob.glob(spec) or [spec])
    out: dict[int, dict[int, tuple[int, int]]] = {int(f): {} for f in freq_ids}
    for path in sorted(files):
        for spec in windows(path):
            attrs = read_attrs(spec)
            seq0 = int(attrs["fpga_seq_num"])
            if seq_range is not None and seq0 >= seq_range[1]:
                continue
            period = int(attrs.get("time_downsampling_fpga", np.ravel(attrs.get("dim_scalings", [BLOCK_SAMPLES]))[0]))
            if period != BLOCK_SAMPLES:
                raise ValueError(f"{spec}: blocks of {period} samples, not {BLOCK_SAMPLES}")
            for freq_id in out:
                rows, _ = read_rows(spec, freq_id)
                if rows is None:
                    continue
                rows = np.asarray(rows, np.uint64).reshape(-1, 2)
                for i, (n_peak, d_rho) in enumerate(rows):
                    seq = seq0 + i * period
                    pair = (int(n_peak), int(d_rho))
                    held = out[freq_id].setdefault(seq, pair)
                    if held != pair:
                        raise ValueError(f"dtv_stat of {freq_id} at fpga_seq_num {seq} differs between files "
                                         f"({held} and {pair} in {spec}); check one acquisition at a time")
    return out


MaskLookup = Callable[[int, int], "np.ndarray | None"]


def constant_mask(bad_inputs: Iterable[int] = ()) -> MaskLookup:
    """Return a mask lookup that marks the listed inputs (p * 64 + d) bad in every block."""
    good = np.ones(NUM_ELEMENTS, np.int8)
    for index in bad_inputs:
        if not 0 <= int(index) < NUM_ELEMENTS:
            raise ValueError(f"input {index} is outside [0, {NUM_ELEMENTS})")
        good[int(index)] = 0
    return lambda freq_id, seq: good


def vis_mask(vis_paths: Iterable[str], freq_ids: Iterable[int]) -> MaskLookup:
    """Return a mask lookup from the bad feed mask the visibility files record, None for a block they miss."""
    from pilotproxy.input_counts import read_bad_feed_masks

    rows = read_bad_feed_masks(list(vis_paths), list(freq_ids))
    return lambda freq_id, seq: rows.get(freq_id, {}).get(seq)


def _grid_phase(seqs: Iterable[int], label: str) -> int | None:
    phases = {int(s) % BLOCK_SAMPLES for s in seqs}
    if len(phases) > 1:
        raise ValueError(f"{label}: the recorded blocks are on {len(phases)} grids (a restart?); give the files of "
                         "the acquisition that holds the dump")
    return phases.pop() if phases else None


def replay(dumps: list[Dump], channels: dict[int, Channel], live: dict[int, dict[int, tuple[int, int]]],
           mask: MaskLookup) -> dict:
    """Compare the pair of each whole detector block of each dump with the live dtv_stat of the same block.

    A block is one of the recorded block grid of the dump's frequency. One the dump holds only in part, or with a
    sample missing, is dropped and listed. A whole block is compared unless the live row is missing, was not
    evaluated, or the mask lookup has no mask for it. Returns the report: dumps, blocks and a summary.
    """
    blocks, files = [], []
    for dump in dumps:
        files.append(dict(file=dump.path, event_id=dump.event_id, freq_id=dump.freq_id, start_seq=dump.start_seq,
                          stop_seq=dump.stop_seq, slots=dump.slots, samples_present=int(dump.present.sum()),
                          event_start_seq=dump.event_start_seq, event_end_seq=dump.event_end_seq,
                          problems=list(dump.problems)))
        channel = channels.get(dump.freq_id)
        if channel is None:
            files[-1]["problems"].append("not a bound channel of the bundle")
            continue
        recorded = live.get(dump.freq_id, {})
        span = 1024 * BLOCK_SAMPLES
        near = [s for s in recorded if dump.start_seq - span <= s < dump.stop_seq + span]
        phase = _grid_phase(near, f"freq_id {dump.freq_id}")
        if phase is None:
            files[-1]["problems"].append("no recorded dtv_stat block near the dump")
            continue
        first = dump.start_seq - (dump.start_seq - phase) % BLOCK_SAMPLES
        for seq in range(first, dump.stop_seq, BLOCK_SAMPLES):
            at = seq - dump.start_seq
            lo, hi = max(at, 0), min(at + BLOCK_SAMPLES, len(dump.samples))
            held = int(dump.present[lo:hi].sum())
            entry = dict(event_id=dump.event_id, freq_id=dump.freq_id, channel=channel.physical_channel,
                         fpga_seq_num=seq, samples_in_dump=held)
            pair = recorded.get(seq)
            if pair is not None:
                entry["live"] = list(pair)
            if held < BLOCK_SAMPLES:
                entry["status"] = "partial"
            elif pair is None:
                entry["status"] = "no_live_row"
            elif pair == MISSING_BLOCK:
                entry["status"] = "missing_live_block"
            elif pair == NOT_EVALUATED:
                entry["status"] = "not_evaluated_live"
            else:
                good = mask(dump.freq_id, seq)
                if good is None:
                    entry["status"] = "no_mask"
                else:
                    offline = block_stat(dump.samples[at:at + BLOCK_SAMPLES], channel, good, NUM_ELEMENTS)
                    entry["offline"] = list(offline)
                    entry["good_inputs"] = int(np.count_nonzero(good))
                    entry["status"] = "matched" if offline == pair else "mismatched"
            blocks.append(entry)
    counts = {}
    for entry in blocks:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    compared = counts.get("matched", 0) + counts.get("mismatched", 0)
    whole = sum(v for k, v in counts.items() if k != "partial")
    # agreement of the compared blocks and coverage of the whole ones are separate: a whole block without a live
    # row or mask is not compared, and the summary says so (complete False)
    summary = dict(dumps=len(dumps), whole_blocks=whole, complete=compared == whole,
                   blocks_compared=compared, blocks_matched=counts.get("matched", 0),
                   blocks_mismatched=counts.get("mismatched", 0), partial_blocks_dropped=counts.get("partial", 0),
                   blocks_not_compared={k: v for k, v in counts.items() if k not in ("matched", "mismatched",
                                                                                     "partial")})
    return dict(summary=summary, dumps=files, blocks=blocks)
