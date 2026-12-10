"""Check the output of run.sh: the replay tool against Kotekan's GPU dtv_stat, and the dumps against the voltages.

    PYTHONPATH=src python check.py <work dir of run.sh> <bundle dir> summary.json

1. tools/pathfinder_baseband_replay.py on Kotekan's dump files and dtv_stat files, with the bad inputs the run
   posted: every whole block must match (exit 0). With every input summed, or with the dumps shifted by one sample,
   or with real and imaginary parts swapped, every block must mismatch (exit 1).
2. The dump samples equal the voltages testDataGen made (rawFileWrite of host_voltage_buffer) at the same seq.
3. The CPU reference (capture_reference.expected_products) on the recorded voltage frames, with the bad inputs
   packed as zero, equals the GPU's dtv_stat on every recorded block, not only the dumped ones.
4. The test writer tests/support/pathfinder_dump.py writes Kotekan's dump files byte for byte, apart from the
   times of the slot metadata, which come from the clock (time0_ctime, time0_ctime_offset, first_packet_recv_time,
   fpga0_ns).
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
from pathfinder_dump import write_dump  # noqa: E402

from pilot_proxy.capture_reference import CaptureGeometry, expected_products  # noqa: E402
from pilot_proxy.chime.baseband import METADATA  # noqa: E402
from pilot_proxy.pathfinder_baseband import (  # noqa: E402
    BLOCK_SAMPLES,
    SLOT_BYTES,
    live_rows,
    read_dump,
)

BAD = [3, 12, 46, 64, 99, 127]
FREQS = (2531, 2715, 2869, 3115)
CLOCK_FIELDS = ("time0_ctime", "time0_ctime_offset", "first_packet_recv_time", "fpga0_ns")
RAW_META = 148888                      # chordMetadata, after the uint32 size of each rawFileWrite frame


def tool(dumps, dtv, bundle, *mask):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.json"
        result = subprocess.run([sys.executable, str(ROOT / "tools" / "pathfinder_baseband_replay.py"), "--dumps",
                                 str(dumps), "--dtv", str(dtv), "--bundle-dir", str(bundle), *mask, "--output",
                                 str(out)], capture_output=True, text=True)
        return result.returncode, json.loads(out.read_text())


def altered(dumps, tmp, change):
    """Copies of the dump files with change(slot metadata, slot data) applied to every slot."""
    record = np.dtype([("meta", METADATA), ("data", "u1", (4096, 128))])
    for path in glob.glob(str(Path(dumps) / "*.data")):
        slots = np.fromfile(path, record)
        change(slots)
        slots.tofile(Path(tmp) / Path(path).name)
    return tmp


def voltages(work):
    """{seq: frame [8192, 4, 128]} of the recorded voltage frames."""
    frames = {}
    for path in sorted(glob.glob(str(Path(work) / "out" / "voltage" / "*.raw"))):
        raw = np.fromfile(path, np.uint8)
        seq = int(raw[4 + 32:4 + 40].view("<i8")[0])
        frames[seq] = raw[4 + RAW_META:].reshape(BLOCK_SAMPLES, 4, 128)
    return frames


def main(work, bundle, output):
    work, bundle = Path(work), Path(bundle)
    dumps, dtv = work / "out" / "baseband_raw" / "baseband_raw_1", work / "out" / "dtv"
    summary = {}

    code, report = tool(dumps, dtv, bundle, "--bad-inputs", ",".join(map(str, BAD)))
    summary["replay"] = dict(exit=code, **report["summary"],
                             partial=[(b["freq_id"], b["fpga_seq_num"], b["samples_in_dump"])
                                      for b in report["blocks"] if b["status"] == "partial"],
                             dump_files=[{k: d[k] for k in ("freq_id", "start_seq", "stop_seq", "slots", "problems")}
                                    for d in report["dumps"]])
    assert code == 0 and report["summary"]["blocks_mismatched"] == 0, report["summary"]
    faults = {}
    code, report = tool(dumps, dtv, bundle, "--all-inputs")
    faults["every input summed"] = (code, report["summary"]["blocks_mismatched"])
    with tempfile.TemporaryDirectory() as tmp:
        def shift(slots):
            slots["meta"]["frame_fpga_seq"] += 1
        code, report = tool(altered(dumps, tmp, shift), dtv, bundle, "--bad-inputs", ",".join(map(str, BAD)))
        faults["dump one sample late"] = (code, report["summary"]["blocks_mismatched"])
    with tempfile.TemporaryDirectory() as tmp:
        def swap(slots):
            slots["data"] = (slots["data"] << 4) | (slots["data"] >> 4)
        code, report = tool(altered(dumps, tmp, swap), dtv, bundle, "--bad-inputs", ",".join(map(str, BAD)))
        faults["real and imaginary swapped"] = (code, report["summary"]["blocks_mismatched"])
    summary["faults"] = {k: dict(exit=c, mismatched=m) for k, (c, m) in faults.items()}
    assert all(c == 1 for c, _ in faults.values()), faults

    frames = voltages(work)
    seqs = sorted(frames)
    stream = np.concatenate([frames[s] for s in seqs])
    assert all(b - a == BLOCK_SAMPLES for a, b in zip(seqs, seqs[1:]))
    same = {}
    for f, freq_id in enumerate(FREQS):
        dump = read_dump(dumps / f"baseband_1_{freq_id}.data")
        at = dump.start_seq - seqs[0]
        same[freq_id] = bool(np.array_equal(dump.samples, stream[at:at + len(dump.samples), f]))
    summary["dump_equals_generated_voltages"] = same
    assert all(same.values())

    profiles = json.loads((bundle / "pilot_profiles.json").read_text())
    weights = (bundle / "weights.bin").read_bytes()
    geometry = CaptureGeometry(num_times=BLOCK_SAMPLES, k=64, frequency_ids=FREQS, num_dishes=64)
    live = live_rows([dtv], FREQS)
    checked = matched = 0
    for seq, frame in frames.items():
        if not all(seq in live[f] for f in FREQS):
            continue
        frame = frame.copy()
        frame[:, :, BAD] = 0x88
        stats = expected_products(frame.reshape(-1), profiles, weights, geometry=geometry).stats
        for f, freq_id in enumerate(FREQS):
            checked += 1
            matched += tuple(int(v) for v in stats[f]) == live[freq_id][seq]
    summary["cpu_reference_vs_gpu"] = dict(blocks=checked, matched=matched)
    assert checked and matched == checked

    offsets = [METADATA.fields[name][1] for name in CLOCK_FIELDS]
    clock = np.zeros(SLOT_BYTES, bool)
    for offset in offsets:
        clock[offset:offset + 8] = True
    writer = {}
    with tempfile.TemporaryDirectory() as tmp:
        for freq_id in FREQS:
            ours = Path(write_dump(tmp, 1, freq_id, *_window(dumps / f"baseband_1_{freq_id}.data")))
            theirs = np.fromfile(dumps / f"baseband_1_{freq_id}.data", np.uint8).reshape(-1, SLOT_BYTES)
            mine = np.fromfile(ours, np.uint8).reshape(-1, SLOT_BYTES)
            writer[freq_id] = bool(theirs.shape == mine.shape and np.array_equal(theirs[:, ~clock], mine[:, ~clock]))
    summary["test_writer_equals_kotekan_writer"] = writer
    assert all(writer.values())
    Path(output).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def _window(path):
    dump = read_dump(path)
    return dump.start_seq, dump.samples, dump.event_start_seq, dump.event_end_seq


if __name__ == "__main__":
    os.environ.setdefault("PYTHONPATH", str(ROOT / "src"))
    main(*sys.argv[1:4])
