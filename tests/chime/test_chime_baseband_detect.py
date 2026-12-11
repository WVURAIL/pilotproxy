"""CHIME baseband captures through the offline detector, against the CPU reference of the stage.

The synthetic capture: four detector blocks of noise on freq_ids 614 (channel 29) and 491 (the control), with a
pilot tone in block 2 of 614, captured from 5000 samples into block 0 to 3000 samples into block 3. The files are
written as BasebandWriter and baseband_archiver.py write them (chime_capture), at the real geometry of 512-sample
slots and 2048 inputs. The reference is capture_reference.expected_products on the original voltages of both
frequencies, under the CHIME fixed-word bundle chime-fixed-word-5a180a8b (kotekan#2012).
"""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from chime_capture import STALE, ctime, encode, write_archive, write_raw
from pilot_proxy.capture_reference import CaptureGeometry, expected_products
from pilot_proxy.chime.baseband import METADATA, capture_files, read_capture
from pilot_proxy.chime.baseband_detect import detect
from pilot_proxy.pathfinder_baseband import load_bundle

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "tests" / "data" / "chime_fixed_word_5a180a8b"
TOOL = ROOT / "tools" / "chime_baseband_detect.py"
BLOCK = 16384
E = 2048
FREQS = (614, 491)
B0 = 6_000_000 * BLOCK              # block grid on multiples of 16384
START = B0 + 5000
LENGTH = 3 * BLOCK - 2000           # blocks 1 and 2 whole, 0 and 3 in part


def block_seq(i):
    return B0 + i * BLOCK


@pytest.fixture(scope="module")
def bundle():
    profiles = json.loads((BUNDLE / "pilot_profiles.json").read_text())
    return profiles, {r["receiver_channel_id"]: r for r in profiles["profiles"]}


@pytest.fixture(scope="module")
def voltages(bundle):
    """{freq_id: stored bytes [4 * 16384, 2048]}: noise, and on 614 a pilot tone in block 2."""
    _, rows = bundle
    rng = np.random.default_rng(20261211)
    t = np.arange(BLOCK)
    out = {}
    for freq_id in FREQS:
        # Nyquist zone 2 mirrors each coarse channel, so the pilot sits at centre - pilot in the samples
        offset = rows[freq_id]["coarse_channel_center_hz"] - rows[freq_id]["pilot_frequency_hz"]
        blocks = []
        for b in range(4):
            amplitude = 0.03 if (freq_id == 614 and b == 2) else 0.0
            tone = (amplitude * np.exp(2j * np.pi * offset / 390625.0 * (t + b * BLOCK))).astype(np.complex64)
            re = rng.standard_normal((BLOCK, E), dtype=np.float32) * 1.5 + tone.real[:, None]
            im = rng.standard_normal((BLOCK, E), dtype=np.float32) * 1.5 + tone.imag[:, None]
            blocks.append(encode(np.clip(np.round(re), -8, 7).astype(np.int16),
                                 np.clip(np.round(im), -8, 7).astype(np.int16)))
        out[freq_id] = np.concatenate(blocks)
    return out


def reference(bundle, voltages, b, bad=()):
    """(stats [F, 2], decisions [F], 1 rejects) of the stage's CPU reference on block b of both frequencies."""
    profiles, _ = bundle
    profiles = json.loads(json.dumps(profiles))
    for row in profiles["profiles"]:
        row["chord_channel_id"] = row["receiver_channel_id"]     # expected_products keys rows by chord_channel_id
    block = np.stack([voltages[f][b * BLOCK:(b + 1) * BLOCK] for f in FREQS], axis=1)   # [T, F, P * D]
    block[:, :, list(bad)] = 0x88
    geometry = CaptureGeometry(num_times=BLOCK, k=128, frequency_ids=FREQS, num_dishes=E // 2)
    products = expected_products(block.reshape(-1), profiles, (BUNDLE / "weights.bin").read_bytes(),
                                 geometry=geometry)
    return products.stats, products.stat_decisions


def captured(voltages, freq_id):
    return voltages[freq_id][START - B0:START - B0 + LENGTH]


def run_tool(tmp_path, *args):
    report = tmp_path / "report.json"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run([sys.executable, str(TOOL), "--bundle-dir", str(BUNDLE), "--output", str(report), *args],
                            capture_output=True, text=True, env=env)
    return result.returncode, json.loads(report.read_text()) if report.exists() else None, result.stdout + result.stderr


def test_raw_file_round_trip(tmp_path):
    values = np.random.default_rng(1).integers(0, 256, (2 * 512 + 100, E), dtype=np.uint8)
    path = write_raw(tmp_path, 41, 736, START, values)
    assert path.name == "baseband_41_736.data" and path.parent.name == "baseband_raw_41"
    assert path.stat().st_size == 3 * (96 + 512 * E)
    raw = path.read_bytes()
    assert set(raw[-(512 - 100) * E:]) == {STALE}           # the last slot past valid_to is not read
    meta = np.frombuffer(raw[2 * (96 + 512 * E):][:96], METADATA)[0]
    assert (meta["frame_fpga_seq"], meta["valid_to"], meta["num_elements"]) == (START + 1024, 100, E)
    capture = read_capture(path)
    assert (capture["event_id"], capture["freq_id"], capture["start_seq"], capture["time0_fpga"]) == (
        41, 736, START, START)
    assert capture["time0_ctime"] == ctime(START) and capture["problems"] == []
    assert capture["present"].all() and np.array_equal(capture["samples"], values)
    # a slot lost in the middle and a file cut short
    path.write_bytes(raw[:96 + 512 * E] + raw[2 * (96 + 512 * E):] + b"\0" * 7)
    capture = read_capture(path)
    assert capture["problems"] == ["7 bytes after the last whole slot (a file still being written?)",
                                   "512 samples missing between slots"]
    assert capture["present"].tolist() == [True] * 512 + [False] * 512 + [True] * 100
    assert np.array_equal(capture["samples"][1024:], values[1024:])


def test_archive_round_trip(tmp_path):
    values = np.random.default_rng(2).integers(1, 256, (3000, E), dtype=np.uint8)
    values[1000:1512] = 0                                    # a slot the raw file missed
    path = write_archive(tmp_path, 41, 736, START, values)
    capture = read_capture(path)
    assert (capture["event_id"], capture["freq_id"], capture["start_seq"]) == (41, 736, START)
    assert capture["time0_ctime"] == ctime(START)
    assert capture["present"].tolist() == [True] * 1000 + [False] * 512 + [True] * 1488
    assert capture["problems"] == ["512 samples filled with 0 by the archiver"]
    assert np.array_equal(capture["samples"], values)


def test_capture_files_and_names(tmp_path):
    values = np.zeros((10, E), np.uint8) + 0x88
    raw = write_raw(tmp_path / "raw", 41, 614, START, values)
    archive = write_archive(tmp_path / "arch", 41, 491, START, values)
    write_raw(tmp_path / "raw", 41, 500, START, values)
    (tmp_path / "raw" / "baseband_raw_41" / "notes.txt").write_text("x")
    assert capture_files([tmp_path], [614, 491]) == sorted([raw, archive])
    assert len(capture_files([tmp_path])) == 3
    moved = raw.parent / "baseband_41_615.data"
    raw.rename(moved)
    with pytest.raises(ValueError, match="holds event 41, freq_id 614"):
        read_capture(moved)


@pytest.fixture(scope="module")
def tool_run(tmp_path_factory, voltages):
    tmp_path = tmp_path_factory.mktemp("tool")
    for freq_id in FREQS:
        write_raw(tmp_path / "captures", 41, freq_id, START, captured(voltages, freq_id))
    return tmp_path, run_tool(tmp_path, "--captures", str(tmp_path / "captures"))


def test_tool_matches_the_reference(tool_run, bundle, voltages):
    _, (code, report, output) = tool_run
    assert code == 0, output
    summary = report["summary"]
    assert (summary["blocks_evaluated"], summary["partial_blocks_dropped"]) == (4, 4), output
    partial = sorted((b["freq_id"], b["fpga_seq_num"], b["samples_in_capture"])
                     for b in report["blocks"] if b["status"] == "partial")
    assert partial == [(491, block_seq(0), BLOCK - 5000), (491, block_seq(3), 3000),
                       (614, block_seq(0), BLOCK - 5000), (614, block_seq(3), 3000)]
    words = {f: load_bundle(BUNDLE, "chime_freq_id", 128)[f].word_q16 for f in FREQS}
    assert words == {614: 72743, 491: 76891}
    for b in (1, 2):
        stats, rejects = reference(bundle, voltages, b)
        for f, freq_id in enumerate(FREQS):
            [row] = [r for r in report["blocks"] if r["freq_id"] == freq_id and r["fpga_seq_num"] == block_seq(b)]
            assert [row["n_peak"], row["d_rho"]] == stats[f].tolist()
            assert row["keep"] == 1 - rejects[f] and row["word_q16"] == words[freq_id]
            assert row["utc"] == datetime.fromtimestamp(ctime(block_seq(b)), timezone.utc).isoformat(
                timespec="microseconds")
            assert row["good_inputs"] == E and row["zero_samples"] == 0
    tone = [r for r in report["blocks"] if r["freq_id"] == 614 and r["fpga_seq_num"] == block_seq(2)][0]
    assert tone["status"] == "flagged" and tone["keep_word_q16"] > tone["word_q16"]
    by_capture = {c["freq_id"]: c for c in report["captures"]}
    assert by_capture[614]["freq_mhz"] == 560.15625 and by_capture[614]["channel"] == 29
    assert by_capture[491]["freq_mhz"] == 608.203125 and by_capture[491]["channel"] == 37
    assert "freq_id 614 (ch29): kept 1, flagged 1, no decision 0, partial 2" in output


def test_archive_gap_bad_inputs_and_grid(tmp_path, tool_run, bundle, voltages):
    _, (_, report, _) = tool_run
    raw_rows = {(r["freq_id"], r["fpga_seq_num"]): r for r in report["blocks"]}
    channels = load_bundle(BUNDLE, "chime_freq_id", 128)
    # the archive of 491 with a zero-filled slot in block 2: block 1 as from the raw file, block 2 not evaluated
    samples = captured(voltages, 491).copy()
    samples[block_seq(2) - START + 512:block_seq(2) - START + 1024] = 0
    summary, blocks = detect(read_capture(write_archive(tmp_path, 41, 491, START, samples)), channels)
    assert summary["problems"] == ["512 samples filled with 0 by the archiver"]
    status = {b["fpga_seq_num"]: b["status"] for b in blocks}
    assert status[block_seq(2)] == "partial" and status[block_seq(0)] == status[block_seq(3)] == "partial"
    [one] = [b for b in blocks if b["fpga_seq_num"] == block_seq(1)]
    assert (one["n_peak"], one["d_rho"]) == (raw_rows[(491, block_seq(1))]["n_peak"],
                                             raw_rows[(491, block_seq(1))]["d_rho"])
    # inputs zeroed as the detector zeroes flagged inputs
    capture = read_capture(write_raw(tmp_path, 42, 614, START, captured(voltages, 614)))
    capture["samples"] = capture["samples"][:2 * BLOCK]        # blocks 0 (part) and 1 only
    capture["present"] = capture["present"][:2 * BLOCK]
    _, blocks = detect(capture, channels, bad_inputs=[5, 1500])
    stats, _ = reference(bundle, voltages, 1, bad=(5, 1500))
    [one] = [b for b in blocks if b["status"] != "partial"]
    assert [one["n_peak"], one["d_rho"]] == stats[0].tolist() and one["good_inputs"] == E - 2
    with pytest.raises(ValueError, match="outside"):
        detect(capture, channels, bad_inputs=[E])
    # another grid phase cuts the capture elsewhere
    capture["samples"], capture["present"] = capture["samples"][:BLOCK], capture["present"][:BLOCK]
    _, blocks = detect(capture, channels, grid_phase=START % BLOCK)
    assert [(b["fpga_seq_num"], b["status"] != "partial") for b in blocks] == [(START, True)]


def test_unbound_and_short_captures(tmp_path):
    write_raw(tmp_path / "c", 43, 500, START, np.full((1000, E), 0x88, np.uint8))
    write_raw(tmp_path / "c", 43, 614, START, np.full((1000, E), 0x88, np.uint8))
    code, report, output = run_tool(tmp_path, "--captures", str(tmp_path / "c"), "--freq-ids", "500,614")
    assert code == 2, output
    problems = {c["freq_id"]: c["problems"] for c in report["captures"]}
    assert problems == {500: ["not a bound channel of the bundle"], 614: []}
    assert report["summary"]["partial_blocks_dropped"] == 1 and report["summary"]["blocks_evaluated"] == 0
