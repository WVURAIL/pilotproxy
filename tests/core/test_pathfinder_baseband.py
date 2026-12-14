"""Pathfinder baseband dumps replayed through the detector against a recorded dtv_stat.

The synthetic run: a pilot tone in noise on the four bound channels of the P1 sweep bundle, five detector blocks of
voltages, and a dump that starts and ends inside a block. The "live" dtv_stat is the CPU reference of the stage
(capture_reference.expected_products) on the original voltages of all four channels, written as recv writes it
(kotekan#1925). The dump is written byte for byte as BasebandWriter writes it (pathfinder_dump.write_dump).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from kotekan_files import write_frames_file
from pathfinder_dump import encode, write_dump
from pilot_proxy.capture_reference import CaptureGeometry, expected_products
from pilot_proxy.chime.baseband import METADATA
from pilot_proxy.fine_decision import MISSING_ROW
from pilot_proxy.pathfinder_baseband import (
    BLOCK_SAMPLES,
    NUM_ELEMENTS,
    SLOT_BYTES,
    block_stat,
    constant_mask,
    live_rows,
    load_bundle,
    read_dump,
    replay,
    vis_mask,
)

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "tests" / "data" / "pathfinder_p1_sweep_bundle"
TOOL = ROOT / "tools" / "pathfinder_baseband_replay.py"
FREQS = (2531, 2715, 2869, 3115)
WIDTH_HZ = 195312.5
PHASE = 1000                        # the block grid is not on multiples of 8192
WINDOW_SEQ = PHASE + 100 * BLOCK_SAMPLES
ROWS = 8                            # blocks per recorded window
VOLTAGE_BLOCKS = range(2, 7)        # blocks of the window with voltages
DUMP_START = WINDOW_SEQ + 2 * BLOCK_SAMPLES + 3000
DUMP_LENGTH = 4 * BLOCK_SAMPLES + 1500       # whole blocks 3, 4, 5; blocks 2 and 6 in part


def block_seq(i):
    return WINDOW_SEQ + i * BLOCK_SAMPLES


@pytest.fixture(scope="module")
def voltages():
    """Stored bytes [blocks, T, F, 128] of the window's blocks 2-6, a pilot of rising amplitude in noise."""
    profiles = {r["receiver_channel_id"]: r for r in json.loads((BUNDLE / "pilot_profiles.json").read_text())["profiles"]}
    rng = np.random.default_rng(20261209)
    n = len(VOLTAGE_BLOCKS) * BLOCK_SAMPLES
    t = np.arange(n)
    out = np.empty((n, len(FREQS), NUM_ELEMENTS), np.uint8)
    for f, freq_id in enumerate(FREQS):
        offset = profiles[freq_id]["pilot_frequency_hz"] - freq_id * WIDTH_HZ
        amplitude = 0.4 + 0.3 * (t // BLOCK_SAMPLES)
        tone = amplitude * np.exp(2j * np.pi * offset / WIDTH_HZ * t)
        phases = np.exp(2j * np.pi * rng.random(NUM_ELEMENTS))
        x = 2.0 * (rng.standard_normal((n, NUM_ELEMENTS)) + 1j * rng.standard_normal((n, NUM_ELEMENTS)))
        x += tone[:, None] * phases[None, :]
        re = np.clip(np.round(x.real), -8, 7).astype(np.int16)
        im = np.clip(np.round(x.imag), -8, 7).astype(np.int16)
        out[:, f] = encode(re, im)
    return out.reshape(len(VOLTAGE_BLOCKS), BLOCK_SAMPLES, len(FREQS), NUM_ELEMENTS)


def reference_pairs(voltages, bad_by_block=None):
    """{block: [F, 2]} of the CPU reference of the stage on the original voltages, all four channels at once."""
    bundle = json.loads((BUNDLE / "pilot_profiles.json").read_text())
    weights = (BUNDLE / "weights.bin").read_bytes()
    geometry = CaptureGeometry(num_times=BLOCK_SAMPLES, k=64, frequency_ids=FREQS, num_dishes=64)
    pairs = {}
    for b, block in zip(VOLTAGE_BLOCKS, voltages):
        block = block.copy()
        for bad in (bad_by_block or {}).get(b, ()):
            block[:, :, bad] = 0x88            # the stage packs a bad input as zero
        pairs[b] = expected_products(block.reshape(-1), bundle, weights, geometry=geometry).stats
    return pairs


def write_live(directory, pairs):
    """Write one recorded window of ROWS blocks as recv writes it: block 0 missing, block 7 not evaluated."""
    rows = np.full((ROWS, len(FREQS), 2), MISSING_ROW, np.uint64)
    rows[7, :, 0] = 0
    for b, stat in pairs.items():
        rows[b] = stat
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "one_frame.h5"
    with h5py.File(source, "w") as handle:
        handle["dtv_stat"] = rows
        handle["dtv_stat"].attrs.update(fpga_seq_num=WINDOW_SEQ, coarse_freq=np.array(FREQS, np.int32),
                                       time_downsampling_fpga=BLOCK_SAMPLES)
    write_frames_file([source], directory / "dtv_stat.00000000.h5")
    source.unlink()
    return directory


def write_dumps(root, voltages, start=DUMP_START, transform=None, event_id=7):
    flat = voltages.reshape(-1, len(FREQS), NUM_ELEMENTS)
    at = DUMP_START - block_seq(VOLTAGE_BLOCKS[0])
    for f, freq_id in enumerate(FREQS):
        samples = flat[at:at + DUMP_LENGTH, f]
        write_dump(root, event_id, freq_id, start, transform(samples) if transform else samples)
    return root / f"baseband_raw_{event_id}"


def run_tool(tmp_path, dumps, dtv, *mask):
    report = tmp_path / "report.json"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run([sys.executable, str(TOOL), "--dumps", str(dumps), "--dtv", str(dtv),
                             "--bundle-dir", str(BUNDLE), *mask, "--output", str(report)],
                            capture_output=True, text=True, env=env)
    return result.returncode, json.loads(report.read_text()) if report.exists() else None, result.stdout + result.stderr


@pytest.fixture(scope="module")
def clean_pairs(voltages):
    return reference_pairs(voltages)


def test_dump_file_layout(tmp_path, voltages):
    path = write_dump(tmp_path, 7, 2531, DUMP_START, voltages.reshape(-1, 4, NUM_ELEMENTS)[:5000, 0])
    assert METADATA.itemsize == 96 and SLOT_BYTES == 96 + 4096 * 128
    assert path.name == "baseband_7_2531.data" and path.parent.name == "baseband_raw_7"
    assert path.stat().st_size == 2 * SLOT_BYTES
    raw = path.read_bytes()
    meta = np.frombuffer(raw[SLOT_BYTES:SLOT_BYTES + 96], METADATA)[0]
    assert (meta["frame_fpga_seq"], meta["valid_to"], meta["num_elements"]) == (DUMP_START + 4096, 904, 128)
    # the last slot is padded with 0 + 0i past valid_to
    assert set(raw[SLOT_BYTES + 96 + 904 * 128:]) == {0x88}
    dump = read_dump(path)
    assert (dump.start_seq, dump.stop_seq, dump.slots, dump.problems) == (DUMP_START, DUMP_START + 5000, 2, [])
    assert np.array_equal(dump.samples, voltages.reshape(-1, 4, NUM_ELEMENTS)[:5000, 0])


def test_slot_metadata_as_kotekan_writes_it(tmp_path):
    """The slots of a 1.5 s dump at DM 0 that Kotekan wrote (docs/evidence/pathfinder_baseband_gpu_2026-12-09)."""
    kotekan = np.fromfile(ROOT / "tests" / "data" / "pathfinder_dump_slot_metadata.bin", METADATA)
    path = write_dump(tmp_path, 1, 2869, 248760, np.zeros((292969, NUM_ELEMENTS), np.uint8))
    ours = np.fromfile(path, np.dtype([("meta", METADATA), ("data", "u1", (4096, 128))]))["meta"]
    assert len(kotekan) == len(ours) == 72
    for name in METADATA.names:
        if name not in ("time0_ctime", "time0_ctime_offset", "first_packet_recv_time"):   # from the clock
            assert np.array_equal(kotekan[name], ours[name]), name
    assert kotekan["valid_to"][-1] == 292969 - 71 * 4096


def test_round_trip_matches_the_reference_on_the_original_voltages(tmp_path, voltages, clean_pairs):
    dumps = write_dumps(tmp_path, voltages)
    dtv = write_live(tmp_path / "dtv", clean_pairs)
    code, report, output = run_tool(tmp_path, dumps, dtv, "--all-inputs")
    assert code == 0, output
    summary = report["summary"]
    assert (summary["blocks_compared"], summary["blocks_matched"], summary["partial_blocks_dropped"]) == (12, 12, 8)
    partial = sorted({(b["fpga_seq_num"], b["samples_in_dump"]) for b in report["blocks"] if b["status"] == "partial"})
    assert partial == [(block_seq(2), BLOCK_SAMPLES - 3000), (block_seq(6), 4500)]
    compared = sorted({b["fpga_seq_num"] for b in report["blocks"] if b["status"] == "matched"})
    assert compared == [block_seq(3), block_seq(4), block_seq(5)]
    # the pilot shows: n_peak rises with the tone's amplitude
    ch29 = [b["offline"][0] for b in report["blocks"] if b["status"] == "matched" and b["freq_id"] == 2869]
    assert ch29 == sorted(ch29) and len(set(ch29)) == 3


def test_blocks_outside_the_record_are_not_compared(tmp_path, voltages, clean_pairs):
    channels = load_bundle(BUNDLE)
    live = live_rows([write_live(tmp_path / "dtv", clean_pairs)], FREQS)
    assert live[2531][block_seq(0)] == (MISSING_ROW, MISSING_ROW) and live[2531][block_seq(7)] == (0, MISSING_ROW)
    flat = voltages.reshape(-1, 4, NUM_ELEMENTS)
    # a dump over blocks 6 and 7 (7 not evaluated live) and one from block 0 (missing live) back to the record's start
    late = write_dump(tmp_path / "a", 8, 2531, block_seq(6), np.concatenate([flat[4 * BLOCK_SAMPLES:, 0]] * 2))
    early = write_dump(tmp_path / "b", 9, 2531, block_seq(-1), np.zeros((2 * BLOCK_SAMPLES, NUM_ELEMENTS), np.uint8))
    report = replay([read_dump(late), read_dump(early)], channels, live, constant_mask())
    status = {(b["event_id"], b["fpga_seq_num"]): b["status"] for b in report["blocks"]}
    assert status == {(8, block_seq(6)): "matched", (8, block_seq(7)): "not_evaluated_live",
                      (9, block_seq(-1)): "no_live_row", (9, block_seq(0)): "missing_live_block"}
    # one block agreed, but three whole blocks were not compared: the agreement is not coverage
    summary = report["summary"]
    assert (summary["blocks_mismatched"], summary["whole_blocks"], summary["complete"]) == (0, 4, False)


def test_a_block_of_another_input_count_is_refused(tmp_path, voltages, clean_pairs):
    channels = load_bundle(BUNDLE)
    live = live_rows([write_live(tmp_path / "dtv", clean_pairs)], FREQS)
    dump = read_dump(write_dump(tmp_path, 8, 2531, block_seq(3), voltages[1, :, 0]))
    assert [b["status"] for b in replay([dump], channels, live, constant_mask())["blocks"]] == ["matched"]
    dump.samples = dump.samples[:, :126]
    with pytest.raises(ValueError, match="128 inputs, not 126"):
        replay([dump], channels, live, lambda freq_id, seq: np.ones(126, np.int8))
    block = np.full((BLOCK_SAMPLES, 126), 0x89, np.uint8)
    with pytest.raises(ValueError, match="128 inputs, not 126"):
        block_stat(block, channels[2531], elements=NUM_ELEMENTS)
    assert block_stat(block, channels[2531])[1] == 0              # the CHIME path gives no count


def test_off_by_one_alignment_is_caught(tmp_path, voltages, clean_pairs):
    dtv = write_live(tmp_path / "dtv", clean_pairs)
    for shift in (1, -1, BLOCK_SAMPLES):
        dumps = write_dumps(tmp_path / f"shift{shift}", voltages, start=DUMP_START + shift)
        code, report, output = run_tool(tmp_path, dumps, dtv, "--all-inputs")
        assert code == 1, output
        assert report["summary"]["blocks_matched"] == 0 and report["summary"]["blocks_mismatched"] == 12
        assert "mismatched: 12 blocks" in output


def test_wrong_input_mask_is_caught(tmp_path, voltages):
    bad = (5, 70)
    dtv = write_live(tmp_path / "dtv", reference_pairs(voltages, {b: bad for b in VOLTAGE_BLOCKS}))
    dumps = write_dumps(tmp_path, voltages)
    code, report, output = run_tool(tmp_path, dumps, dtv, "--bad-inputs", "5,70")
    assert code == 0, output
    assert {b["good_inputs"] for b in report["blocks"] if "good_inputs" in b} == {126}
    for mask in (["--bad-inputs", "5"], ["--bad-inputs", "5,71"], ["--all-inputs"]):
        code, report, output = run_tool(tmp_path, dumps, dtv, *mask)
        assert code == 1 and report["summary"]["blocks_mismatched"] == 12, (mask, output)


def test_swapped_real_and_imaginary_parts_are_caught(tmp_path, voltages, clean_pairs):
    dtv = write_live(tmp_path / "dtv", clean_pairs)
    dumps = write_dumps(tmp_path, voltages, transform=lambda s: ((s << 4) | (s >> 4)).astype(np.uint8))
    code, report, output = run_tool(tmp_path, dumps, dtv, "--all-inputs")
    assert code == 1 and report["summary"]["blocks_mismatched"] == 12, output


def test_mask_from_the_visibility_files_changes_by_block(tmp_path, voltages):
    # input 70 (polarization 1, dish 6) is flagged from block 4
    bad_by_block = {b: (70,) for b in VOLTAGE_BLOCKS if b >= 4}
    dtv = write_live(tmp_path / "dtv", reference_pairs(voltages, bad_by_block))
    dumps = write_dumps(tmp_path, voltages)
    mask = np.ones((ROWS, 2, 2, 64), np.int8)    # [time, stream, pol, dish]; stream 1 carries other frequencies
    mask[4:, 0, 1, 6] = 0
    mask[:, 1] = 0
    with h5py.File(tmp_path / "vis.h5", "w") as handle:
        group = handle.create_group("bad_feed_mask")
        group["fpga_seq_num"] = np.array([block_seq(i) for i in range(ROWS)], np.uint64)
        group["mask"] = mask
        group["stream_freq_id"] = np.array([list(FREQS), [1600, 1601, 1602, 1603]], np.int32)
    lookup = vis_mask([str(tmp_path / "vis.h5")], FREQS)
    assert lookup(2531, block_seq(3)).sum() == 128 and lookup(2531, block_seq(4)).sum() == 127
    assert lookup(2531, block_seq(100)) is None
    code, report, output = run_tool(tmp_path, dumps, dtv, "--vis", str(tmp_path / "vis.h5"))
    assert code == 0 and report["summary"]["blocks_matched"] == 12, output
    code, report, output = run_tool(tmp_path, dumps, dtv, "--all-inputs")
    assert code == 1, output
    wrong = sorted({b["fpga_seq_num"] for b in report["blocks"] if b["status"] == "mismatched"})
    assert wrong == [block_seq(4), block_seq(5)]


def test_a_missing_slot_drops_its_blocks(tmp_path, voltages, clean_pairs):
    dumps = write_dumps(tmp_path, voltages)
    for path in dumps.glob("*.data"):
        raw = path.read_bytes()
        # drop the fourth slot, samples [12288, 16384) of the dump, which falls in blocks 3 and 4
        path.write_bytes(raw[:3 * SLOT_BYTES] + raw[4 * SLOT_BYTES:] + b"\0" * 100)
    dump = read_dump(dumps / "baseband_7_2531.data")
    assert dump.problems[0].startswith("100 bytes after the last whole slot")
    assert "4096 samples missing between slots" in dump.problems
    dtv = write_live(tmp_path / "dtv", clean_pairs)
    code, report, output = run_tool(tmp_path, dumps, dtv, "--all-inputs")
    assert code == 0, output
    assert report["summary"]["blocks_matched"] == 4 and report["summary"]["partial_blocks_dropped"] == 16


def test_nothing_to_compare_exits_2(tmp_path, voltages, clean_pairs):
    dumps = write_dumps(tmp_path, voltages, start=DUMP_START + 50 * BLOCK_SAMPLES)
    code, report, output = run_tool(tmp_path, dumps, write_live(tmp_path / "dtv", clean_pairs), "--all-inputs")
    assert code == 2, output
    assert report["summary"]["blocks_compared"] == 0


CHIME_BUNDLE = ROOT / "tests" / "data" / "chime_fixed_word_5a180a8b"


@pytest.mark.parametrize("change, message", [
    # channel 14 given channel 29's ID later in the list: its weights and word were used for 614
    (lambda rows: rows[0].update(receiver_channel_id=614, chime_channel_id=614, coarse_channel_index=613),
     "receiver_channel_id 614 is in two profile rows"),
    (lambda rows: rows[1].update(physical_channel=14), "physical_channel 14 is in two profile rows"),
    (lambda rows: rows[0].update(receiver_channel_id=843, chime_channel_id=843), "needs index \\+ 1"),
    (lambda rows: rows[0].update(physical_channel=15), "does not hold the pilot of channel 15"),
    (lambda rows: rows[0].update(weight_bank_offset_bytes=384), "does not read its own bank row"),
])
def test_load_bundle_needs_one_channel_receiver_coarse_index_and_bank_row_per_row(tmp_path, change, message):
    assert sorted(load_bundle(CHIME_BUNDLE, "chime_freq_id", 128)) == [491, 614, 675, 706, 736, 844]
    bundle = json.loads((CHIME_BUNDLE / "pilot_profiles.json").read_text())
    change(bundle["profiles"])
    (tmp_path / "pilot_profiles.json").write_text(json.dumps(bundle))
    (tmp_path / "weights.bin").write_bytes((CHIME_BUNDLE / "weights.bin").read_bytes())
    with pytest.raises(ValueError, match=message):
        load_bundle(tmp_path, "chime_freq_id", 128)
