"""CHIME baseband captures through the offline detector, against the CPU reference of the stage.

The synthetic capture: four detector blocks of noise on freq_ids 614 (channel 29) and 491 (the control), with a
pilot tone in block 2 of 614, captured from 5000 samples into block 0 to 3000 samples into block 3. The files are
written as BasebandWriter and baseband_archiver.py write them (chime_capture), at the real geometry of 512-sample
slots and 2048 inputs. The reference is capture_reference.expected_products on the original voltages of both
frequencies, under the CHIME fixed-word bundle chime-fixed-word-5a180a8b (kotekan#2012).
"""
import json
import os
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from chime_capture import STALE, ctime, encode, write_archive, write_raw
from pilot_proxy.capture_reference import CaptureGeometry, expected_products
from pilot_proxy.chime.baseband import METADATA, capture_files, prefer_raw, read_capture, read_raw
from pilot_proxy.chime.baseband_detect import ALL_INPUTS_SUMMED, detect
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


# BasebandMetadataFormat of Kotekan's lib/metadata/BasebandMetadata.cpp, copied by hand: offset, struct code
KOTEKAN_HEADER = dict(event_id=(0, "<Q"), freq_id=(8, "<Q"), event_start_seq=(16, "<Q"), event_end_seq=(24, "<Q"),
                      time0_fpga=(32, "<Q"), time0_ctime=(40, "<d"), time0_ctime_offset=(48, "<d"),
                      first_packet_recv_time=(56, "<d"), frame_fpga_seq=(64, "<q"), valid_to=(72, "<q"),
                      fpga0_ns=(80, "<Q"), num_elements=(88, "<i"), reserved=(92, "<i"))


def test_header_layout_is_kotekans(tmp_path):
    assert METADATA.itemsize == 96
    assert {name: METADATA.fields[name][1] for name in METADATA.names} == {
        name: offset for name, (offset, _) in KOTEKAN_HEADER.items()}
    # a file built with the literal offsets, a different value in every field, and none of the reader's layout
    values = dict(event_id=41, freq_id=736, event_start_seq=89001, event_end_seq=91002, time0_fpga=90000,
                  time0_ctime=1765000000.5, time0_ctime_offset=3.0, first_packet_recv_time=4.0,
                  frame_fpga_seq=90000, valid_to=3, fpga0_ns=1005, num_elements=8, reserved=-1)
    data = np.arange(1, 4 * 8 + 1, dtype=np.uint8).reshape(4, 8)
    raw = b""
    for slot, valid in ((0, 4), (1, 3)):
        header = bytearray(96)
        for name, (offset, code) in KOTEKAN_HEADER.items():
            struct.pack_into(code, header, offset, values[name])
        struct.pack_into("<q", header, 64, 90000 + 4 * slot)
        struct.pack_into("<q", header, 72, valid)
        raw += bytes(header) + (data + 100 * slot).tobytes()
    path = tmp_path / "baseband_41_736.data"
    path.write_bytes(raw)
    capture = read_raw(path, num_elements=8, slot_samples=4)
    assert (capture["event_id"], capture["freq_id"], capture["start_seq"], capture["time0_fpga"],
            capture["time0_ctime"]) == (41, 736, 90000, 90000, 1765000000.5)
    assert capture["present"].all() and capture["problems"] == []
    assert np.array_equal(capture["samples"], np.concatenate([data, (data + 100)[:3]]))


def test_raw_file_of_another_slot_size_is_refused(tmp_path):
    values = np.random.default_rng(3).integers(0, 256, (1024, 16), dtype=np.uint8)
    # slots half the size: the reader would take the first and call the second a file still being written
    half = write_raw(tmp_path / "half", 41, 736, START, values[:512], slot_samples=256)
    with pytest.raises(ValueError, match=r"none holds 512 samples.*--slot-samples"):
        read_raw(half, num_elements=16)
    assert read_raw(half, num_elements=16, slot_samples=256)["present"].all()
    # slots twice the size: the second header is read from the first slot's samples
    double = write_raw(tmp_path / "double", 41, 736, START, np.concatenate([values] * 3), slot_samples=1024)
    with pytest.raises(ValueError, match="--slot-samples"):
        read_raw(double, num_elements=16)
    # one short slot is a whole capture
    assert len(read_raw(write_raw(tmp_path / "short", 41, 736, START, values[:100]), num_elements=16)["samples"]) == 100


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
    assert capture["problems"] == ["512 samples filled with 0 by the archiver, which also cuts at least as many "
                                   "from the end of the capture"]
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
    # a file named on its own must be a capture; in a directory or a glob it is passed over
    notes = tmp_path / "raw" / "baseband_raw_41" / "notes.txt"
    with pytest.raises(ValueError, match="notes.txt: not named baseband_<event>_<freq_id>"):
        capture_files([archive, notes])
    assert capture_files([str(notes.parent / "*")], [615]) == [moved]


def test_a_capture_as_raw_file_and_archive_is_read_once(tmp_path, voltages):
    samples = captured(voltages, 614)[:2 * BLOCK]
    raw = write_raw(tmp_path / "c", 41, 614, START, samples)
    archive = write_archive(tmp_path / "c", 41, 614, START, samples)
    other = write_archive(tmp_path / "c", 41, 491, START, captured(voltages, 491)[:2 * BLOCK])
    assert prefer_raw(capture_files([tmp_path])) == ([other, raw], {raw: [archive]})
    code, report, output = run_tool(tmp_path, "--captures", str(tmp_path / "c"))
    assert code == 0, output
    assert report["summary"]["blocks_evaluated"] == 2 and report["summary"]["partial_blocks_dropped"] == 4
    files = {c["freq_id"]: (c["file"], c["problems"]) for c in report["captures"]}
    assert files == {614: (str(raw), [ALL_INPUTS_SUMMED, f"{archive} is the archive of this capture and was not read"]),
                     491: (str(other), [ALL_INPUTS_SUMMED])}
    assert f"  {archive} is the archive of this capture and was not read" in output
    # the archive is read when the raw file cannot be
    raw.write_bytes(raw.read_bytes()[:50])
    (tmp_path / "again").mkdir()
    code, report, output = run_tool(tmp_path / "again", "--captures", str(tmp_path / "c"), "--freq-ids", "614")
    assert code == 0 and report["summary"]["blocks_evaluated"] == 1, output
    assert [(c["file"], c["problems"][0][:9]) for c in report["captures"]] == [
        (str(raw), "not read:"), (str(archive), ALL_INPUTS_SUMMED[:9])]


def test_a_file_that_cannot_be_read_is_listed_and_the_rest_run(tmp_path, voltages):
    good = write_raw(tmp_path / "c", 41, 614, START, captured(voltages, 614)[:2 * BLOCK])
    bad = tmp_path / "c" / "baseband_41_491.h5"
    bad.write_bytes(b"not an HDF5 file")
    mixed = write_raw(tmp_path / "c", 42, 491, START, np.full((1024, E), 0x88, np.uint8))
    mixed.write_bytes(mixed.read_bytes().replace(struct.pack("<Q", 491), struct.pack("<Q", 492), 1))
    code, report, output = run_tool(tmp_path, "--captures", str(tmp_path / "c"))
    assert code == 0, output
    assert report["summary"]["blocks_evaluated"] == 1
    problems = {c["file"]: c["problems"] for c in report["captures"]}
    assert problems[str(good)] == [ALL_INPUTS_SUMMED]
    assert len(problems[str(bad)]) == 1 and problems[str(bad)][0].startswith("not read: ")
    assert "slots differ in freq_id" in problems[str(mixed)][0]
    assert f"{bad}: event 41 freq_id 491 (608.2031 MHz)\n  not read: " in output
    # a file named on its own that is not a capture stops the run
    (tmp_path / "named").mkdir()
    code, report, output = run_tool(tmp_path / "named", "--captures", str(good), str(tmp_path / "c" / "capture.h5"))
    assert code == 1 and report is None and "capture.h5: not named baseband_<event>_<freq_id>" in output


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
    assert summary["problems"] == ["512 samples filled with 0 by the archiver, which also cuts at least as many "
                                   "from the end of the capture", ALL_INPUTS_SUMMED]
    status = {b["fpga_seq_num"]: b["status"] for b in blocks}
    assert status[block_seq(2)] == "partial" and status[block_seq(0)] == status[block_seq(3)] == "partial"
    [one] = [b for b in blocks if b["fpga_seq_num"] == block_seq(1)]
    assert (one["n_peak"], one["d_rho"]) == (raw_rows[(491, block_seq(1))]["n_peak"],
                                             raw_rows[(491, block_seq(1))]["d_rho"])
    # inputs zeroed as the detector zeroes flagged inputs
    capture = read_capture(write_raw(tmp_path, 42, 614, START, captured(voltages, 614)))
    capture["samples"] = capture["samples"][:2 * BLOCK]        # blocks 0 (part) and 1 only
    capture["present"] = capture["present"][:2 * BLOCK]
    summary, blocks = detect(capture, channels, bad_inputs=[5, 1500])
    assert summary["problems"] == []                           # the mask is given, so nothing to warn of
    stats, _ = reference(bundle, voltages, 1, bad=(5, 1500))
    [one] = [b for b in blocks if b["status"] != "partial"]
    assert [one["n_peak"], one["d_rho"]] == stats[0].tolist() and one["good_inputs"] == E - 2
    with pytest.raises(ValueError, match="outside"):
        detect(capture, channels, bad_inputs=[E])
    # another grid phase cuts the capture elsewhere
    capture["samples"], capture["present"] = capture["samples"][:BLOCK], capture["present"][:BLOCK]
    _, blocks = detect(capture, channels, grid_phase=START % BLOCK)
    assert [(b["fpga_seq_num"], b["status"] != "partial") for b in blocks] == [(START, True)]


def test_a_frequency_with_no_capture_file_is_named(tmp_path, tool_run):
    _, (code, report, output) = tool_run
    # the bundle binds six freq_ids and the capture holds two of them
    assert code == 0 and report["summary"]["freq_ids_without_capture"] == [675, 706, 736, 844]
    assert "no capture file for freq_ids [675, 706, 736, 844]" in output
    path, _ = tool_run
    (tmp_path / "two").mkdir()
    code, report, output = run_tool(tmp_path / "two", "--captures", str(path / "captures"), "--freq-ids", "614,491")
    assert code == 0 and report["summary"]["freq_ids_without_capture"] == [] and "no capture file" not in output


def test_an_archive_of_another_telescope_is_listed_and_the_rest_run(tmp_path, voltages):
    good = write_raw(tmp_path / "c", 44, 614, START, captured(voltages, 614)[:2 * BLOCK])
    small = write_archive(tmp_path / "c", 44, 491, START, np.full((BLOCK, 256), 0x88, np.uint8))
    code, report, output = run_tool(tmp_path, "--captures", str(tmp_path / "c"), "--freq-ids", "614,491")
    assert code == 0, output
    problems = {c["file"]: c["problems"] for c in report["captures"]}
    assert problems[str(good)] == [ALL_INPUTS_SUMMED] and report["summary"]["blocks_evaluated"] == 1
    assert problems[str(small)][0].startswith("not read: ") and "not uint8 [time, 2048 inputs]" in problems[str(small)][0]
    assert "Traceback" not in output


def test_a_bundle_that_cannot_be_loaded_stops_the_run_with_one_line(tmp_path, voltages):
    write_raw(tmp_path / "c", 45, 614, START, captured(voltages, 614)[:BLOCK])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run([sys.executable, str(TOOL), "--bundle-dir", str(tmp_path / "no-such-bundle"),
                             "--captures", str(tmp_path / "c")], capture_output=True, text=True, env=env)
    assert result.returncode == 1 and "Traceback" not in result.stderr
    assert result.stderr.startswith(f"{tmp_path / 'no-such-bundle'}: not a CHIME runtime bundle: ")


def test_unbound_and_short_captures(tmp_path):
    write_raw(tmp_path / "c", 43, 500, START, np.full((1000, E), 0x88, np.uint8))
    write_raw(tmp_path / "c", 43, 614, START, np.full((1000, E), 0x88, np.uint8))
    code, report, output = run_tool(tmp_path, "--captures", str(tmp_path / "c"), "--freq-ids", "500,614")
    assert code == 2, output
    problems = {c["freq_id"]: c["problems"] for c in report["captures"]}
    assert problems == {500: ["not a bound channel of the bundle"], 614: [ALL_INPUTS_SUMMED]}
    assert report["summary"]["partial_blocks_dropped"] == 1 and report["summary"]["blocks_evaluated"] == 0


def test_the_capture_report_reads_the_tool_output(tmp_path, tool_run):
    """report_chime_fixed_words.py --baseband-report on this tool's report: kept fractions and pairs of 614 and 491."""
    import importlib.util
    run_dir, (code, _, output) = tool_run
    assert code == 0, output
    spec = importlib.util.spec_from_file_location("report_chime_fixed_words",
                                                  ROOT / "tools" / "report_chime_fixed_words.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    words = json.loads((ROOT / "projects" / "chime_atsc" / "fixed_word" / "words.json").read_text())

    def record(channel, word):
        return dict(channel=channel, words=dict(measured=word), archive=dict(kappa=0.5, cost_years=2.0))
    archive = dict(budget_years=5.0, control=record(37, 76891),
                   channels=[record(int(c), row["word_q16"]) for c, row in words["channels"].items()
                             if row.get("within_budget")])
    (tmp_path / "archive.json").write_text(json.dumps(archive))
    with pytest.raises(SystemExit) as stop:     # the capture holds only 614 and 491: the other channels are untested
        tool.main(["--baseband-report", str(run_dir / "report.json"), "--archive", str(tmp_path / "archive.json"),
                   "--output-dir", str(tmp_path / "c2b")])
    assert "no tested frame on channel 14, 16, 21, 23, 25" in str(stop.value.code)
    channels = {c["channel"]: c for c in json.loads((tmp_path / "c2b" / "report.json").read_text())["channels"]}
    # blocks 1 and 2 are whole: block 1 (odd) has no partner, and block 2 (even) pairs with block 3, which is partial
    assert (channels[29]["run"]["frames"], channels[29]["run"]["kept"]) == (2, 1)
    assert (channels[37]["run"]["frames"], channels[37]["run"]["kept"]) == (2, 2)
    assert channels[29]["run"]["paired"] == dict(pairs=0, kept_pairs=0, kappa_pair=None, pair_cost_years=None,
                                                 within_budget=None, unpaired_frames=2)
    assert channels[14]["run"]["frames"] == 0


def test_a_raw_file_cut_short_gives_way_to_its_archive(tmp_path, voltages):
    samples = captured(voltages, 614)[:2 * BLOCK]
    raw = write_raw(tmp_path / "c", 41, 614, START, samples)
    archive = write_archive(tmp_path / "c", 41, 614, START, samples)
    slot = METADATA.itemsize + 512 * E
    raw.write_bytes(raw.read_bytes()[:20 * slot + 100])      # 20 of 64 slots and part of the next
    code, report, output = run_tool(tmp_path, "--captures", str(tmp_path / "c"), "--freq-ids", "614")
    assert code == 0, output
    assert report["summary"]["blocks_evaluated"] == 1
    [capture] = report["captures"]
    assert capture["file"] == str(archive)
    assert capture["problems"][-1] == (f"{raw} holds {20 * 512} samples, fewer than its archive {archive} "
                                       f"({2 * BLOCK}): the archive was read")
