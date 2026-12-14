"""Recorded fine decision v3 statistics: their decisions, and the Pathfinder tools that read them."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from kotekan_files import write_frames_file
from pilot_proxy.fine_decision import MISSING_ROW, MULTIPLIER_ONE, fine_keep_v3, masks_from_stat
from pilot_proxy.run_files import v3_words

ROOT = Path(__file__).resolve().parents[2]
V3, V1 = 2531, 2869
BLOCKS = 16


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_masks_equal_the_exact_comparison_near_the_boundary():
    rng = np.random.default_rng(5)
    word = 98304
    d = rng.integers(1, 2**40, size=4000, dtype=np.uint64)
    # n on either side of the keep boundary n 2^16 = word d, where floats cannot tell
    boundary = (d.astype(object) * word) // MULTIPLIER_ONE
    n = np.array([int(b) + int(o) for b, o in zip(boundary, rng.integers(-2, 3, size=d.size))], dtype=np.uint64)
    got = masks_from_stat(np.stack([n, d], axis=1), word)
    want = [1 - fine_keep_v3(int(a), int(b), word) for a, b in zip(n, d)]
    assert got.tolist() == want


def test_unevaluated_missing_and_undecided_rows():
    rows = np.array([[0, MISSING_ROW], [MISSING_ROW, MISSING_ROW], [7, 0], [1, 1], [2, 1]], dtype=np.uint64)
    # kept, missing, no decision (rejected), at the boundary (kept), above it (rejected)
    assert masks_from_stat(rows, MULTIPLIER_ONE).tolist() == [0, -1, 1, 0, 1]
    with pytest.raises(ValueError):
        masks_from_stat(rows[:, :1], MULTIPLIER_ONE)


def _bundle(tmp_path):
    def row(freq, channel, status, version, **words):
        return dict(receiver_channel_id=freq, physical_channel=channel,
                    fine_calibration=dict(status=status, decision_version=version, anchor_bin=141, **words))
    bundle = dict(profiles=[
        row(V3, 18, "calibrated", "fine_decision_v3", cfar_multiplier_q16=65536, power_limit_multiplier_q16=2 * 65536),
        row(2715, 24, "calibrated", "fine_decision_v3", cfar_multiplier_q16=3 * 65536),
        row(V1, 29, "calibrated", "fine_decision_v1", cfar_multiplier_q16=65536),
        row(3115, 37, "control", "fine_decision_v3", cfar_multiplier_q16=65536),
    ])
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle" / "pilot_profiles.json").write_text(json.dumps(bundle))
    return tmp_path / "bundle"


def test_v3_words_are_the_words_n2_applies(tmp_path):
    bundle = _bundle(tmp_path)
    # the power-limit word where there is one, cfar_multiplier_q16 otherwise, the control only with mask_control
    assert v3_words(bundle) == {V3: 2 * 65536, 2715: 3 * 65536}
    assert v3_words(bundle, mask_control=True) == {V3: 2 * 65536, 2715: 3 * 65536, 3115: 65536}
    assert v3_words(None) == {}


def _write(path, product, rows, freqs, seq=0):
    with h5py.File(path, "w") as handle:
        data = handle.create_dataset(f"dtv_{product}", data=rows)
        data.attrs.update(fpga_seq_num=seq, fpga_seq_time_nsec=1_800_000_000 * 10**9 + seq * 5120,
                          coarse_freq=np.array(freqs))


@pytest.fixture
def run(tmp_path):
    dtv = tmp_path / "dtv"
    dtv.mkdir()
    freqs = [V3, V1]
    mask = np.zeros((BLOCKS, 2), np.int8)
    mask[:4, 1] = 1                                       # the v1 channel masks 4 blocks itself
    stat = np.zeros((BLOCKS, 2, 2), np.uint64)
    stat[:, :, 1] = 100
    stat[:, 0, 0] = 100 * 1                               # n/d = 1: kept at the power-limit word 2
    stat[:6, 0, 0] = 100 * 3                              # n/d = 3: rejected
    stat[6, 0] = MISSING_ROW                              # a missing block
    stat[:, 1] = [0, MISSING_ROW]                         # the v1 channel has no statistic
    _write(dtv / "dtv_mask.0.h5", "mask", mask, freqs)
    _write(dtv / "dtv_stat.0.h5", "stat", stat, freqs)
    return dict(dtv=dtv, bundle=_bundle(tmp_path), tmp=tmp_path)


def test_compare_tool_decides_v3_channels_from_the_statistic(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    tool = _tool("compare_pathfinder_dtv_mask")
    masks = tool.read_masks(str(run["dtv"]), v3_words(run["bundle"]))
    assert masks[V3][1].tolist() == [1] * 6 + [-1] + [0] * (BLOCKS - 7)
    assert masks[V1][1].tolist() == [1] * 4 + [0] * (BLOCKS - 4)
    # without a bundle the v3 channel reads its dtv_mask rows, which hold 0
    assert not tool.read_masks(str(run["dtv"]))[V3][1].any()


def test_check_tool_reports_v3_decisions(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    out = run["tmp"] / "check"
    subprocess.run([sys.executable, str(ROOT / "tools" / "check_pathfinder_dtv_run.py"), "--dtv-dir", str(run["dtv"]),
                    "--bundle-dir", str(run["bundle"]), "--channels", str(V3), str(V1), "--output-dir", str(out)],
                   check=True, capture_output=True)
    reports = {r["channel"]: r for r in json.loads((out / "check.json").read_text())}
    assert reports[V3]["missing_blocks"] == 1
    assert reports[V3]["masked_percent"] == round(100 * 6 / (BLOCKS - 1), 3)
    assert reports[V3]["valid_test_percent"] == 100.0
    assert reports[V1]["masked_percent"] == round(100 * 4 / BLOCKS, 3)


def test_check_tool_times_a_window_from_its_statistic_and_counts_the_untimed(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    # the v3 channel's window is recorded in dtv_stat only, and a second window has no recorded time
    (run["dtv"] / "dtv_mask.0.h5").unlink()
    with h5py.File(run["dtv"] / "dtv_stat.0.h5", "r") as handle:
        rows = handle["dtv_stat"][()]
    with h5py.File(run["dtv"] / "dtv_stat.1.h5", "w") as handle:
        handle.create_dataset("dtv_stat", data=rows).attrs.update(fpga_seq_num=BLOCKS * 8192,
                                                                  coarse_freq=np.array([V3, V1]))
    out = run["tmp"] / "check"
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "check_pathfinder_dtv_run.py"), "--dtv-dir",
                           str(run["dtv"]), "--bundle-dir", str(run["bundle"]), "--channels", str(V3),
                           "--output-dir", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert f"freq_id {V3}: 1 of 2 windows have no recorded time" in done.stderr
    report = json.loads((out / "check.json").read_text())[0]
    assert report["windows"] == 2 and report["windows_without_time"] == 1
    # the timed window alone is in the by-hour table: 6 of its 15 present blocks masked
    assert list(report["masked_percent_by_utc_hour"].values()) == [round(100 * 6 / (BLOCKS - 1), 3)]
    assert (out / "masked_by_hour.csv").read_text().splitlines()[1].split(",")[3] == str(BLOCKS - 1)


def test_check_tool_refuses_a_v3_channel_recorded_without_its_statistic(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    (run["dtv"] / "dtv_stat.0.h5").unlink()
    out = run["tmp"] / "check"
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "check_pathfinder_dtv_run.py"), "--dtv-dir",
                           str(run["dtv"]), "--bundle-dir", str(run["bundle"]), "--channels", str(V3), str(V1),
                           "--output-dir", str(out)], capture_output=True, text=True)
    assert done.returncode == 1 and str(V3) in done.stderr
    reports = {r["channel"]: r for r in json.loads((out / "check.json").read_text())}
    # the v3 channel's dtv_mask rows hold 0, and they must not read as a channel that masked nothing
    assert reports[V3]["error"] and reports[V3]["windows"] == 0 and "masked_percent" not in reports[V3]
    assert reports[V3]["windows_without_dtv_stat"] == 1
    assert reports[V1]["masked_percent"] == round(100 * 4 / BLOCKS, 3)


def test_check_tool_fails_when_it_compared_nothing(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    empty = run["tmp"] / "empty"
    empty.mkdir()
    done = _run_tool("check_pathfinder_dtv_run", "--dtv-dir", empty, "--bundle-dir", run["bundle"],
                     "--output-dir", run["tmp"] / "check")
    assert done.returncode == 2 and "FAIL: nothing was compared" in done.stderr
    # channels the run does not hold: no window of any of them
    done = _run_tool("check_pathfinder_dtv_run", "--dtv-dir", run["dtv"], "--bundle-dir", run["bundle"],
                     "--channels", 3000, 3001)
    assert done.returncode == 2 and "FAIL: nothing was compared" in done.stderr


def test_check_tool_fails_on_a_channel_with_no_window_or_no_present_block(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    (run["dtv"] / "dtv_stat.0.h5").unlink()
    out = run["tmp"] / "check"
    done = _run_tool("check_pathfinder_dtv_run", "--dtv-dir", run["dtv"], "--channels", V1, 3000,
                     "--output-dir", out)
    assert done.returncode == 1 and "FAIL: freq_id 3000: no windows" in done.stderr
    reports = {r["channel"]: r for r in json.loads((out / "check.json").read_text())}
    assert reports[3000]["error"] == "no windows" and "error" not in reports[V1]
    _write(run["dtv"] / "dtv_mask.0.h5", "mask", np.full((BLOCKS, 2), -1, np.int8), [V3, V1])
    done = _run_tool("check_pathfinder_dtv_run", "--dtv-dir", run["dtv"], "--channels", V1)
    assert done.returncode == 1 and f"FAIL: freq_id {V1}: no present blocks" in done.stderr
    # a --vis-dir without visibility files would leave frac_dtv_mask_enabled out without a word
    done = _run_tool("check_pathfinder_dtv_run", "--dtv-dir", run["dtv"], "--channels", V1, "--vis-dir", out)
    assert done.returncode == 1 and "FAIL: no vis_*.h5 files" in done.stderr


def test_compare_tool_counts_a_block_read_twice_once(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    tool = _tool("compare_pathfinder_dtv_mask")
    once = tool.read_masks(str(run["dtv"]), v3_words(run["bundle"]))
    # the same window again in a second file, as a combined file beside the per-window files would hold it
    (run["dtv"] / "combined").mkdir()
    for product in ("mask", "stat"):
        with h5py.File(run["dtv"] / f"dtv_{product}.0.h5", "r") as handle:
            rows, freqs = handle[f"dtv_{product}"][()], handle[f"dtv_{product}"].attrs["coarse_freq"]
        _write(run["dtv"] / "combined" / f"dtv_{product}.1.h5", product, rows, freqs)
    twice = tool.read_masks(str(run["dtv"]), v3_words(run["bundle"]))
    for freq_id in (V3, V1):
        assert twice[freq_id][0].tolist() == once[freq_id][0].tolist()
        assert twice[freq_id][1].tolist() == once[freq_id][1].tolist()


def test_compare_tool_stops_on_two_windows_with_one_sequence_number(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    tool = _tool("compare_pathfinder_dtv_mask")
    words = v3_words(run["bundle"])
    # a second acquisition after an F-engine resync starts again at fpga_seq_num 0, with other data
    acq = run["dtv"] / "acq_2"
    acq.mkdir()
    mask = np.zeros((BLOCKS, 2), np.int8)
    mask[:, 1] = 1                                        # the v1 channel: blocks 4 on differ from the first window
    _write(acq / "dtv_mask.0.h5", "mask", mask, [V3, V1])
    with pytest.raises(SystemExit, match=f"freq_id {V1}: the blocks at fpga_seq_num {4 * 8192} differ"):
        tool.read_masks(str(run["dtv"]), words)
    # the v3 channel is decided from dtv_stat: a second window with other pairs and other decisions
    (acq / "dtv_mask.0.h5").unlink()
    stat = np.zeros((BLOCKS, 2, 2), np.uint64)
    stat[:, :, 1] = 100
    stat[:, 0, 0] = 100 * 3                               # every block rejected; the first window keeps blocks 7 on
    _write(acq / "dtv_stat.0.h5", "stat", stat, [V3, V1])
    with pytest.raises(SystemExit, match=f"freq_id {V3}: the blocks at fpga_seq_num {6 * 8192} differ"):
        tool.read_masks(str(run["dtv"]), words)
    done = _run_tool("compare_pathfinder_dtv_mask", "--dtv-dir", run["dtv"], "--vis-dir", run["tmp"],
                     "--bundle-dir", run["bundle"])
    assert done.returncode == 1 and "an F-engine resync?" in done.stderr


def test_compare_tool_reads_past_the_windows_of_a_half_with_no_bound_channel(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    tool = _tool("compare_pathfinder_dtv_mask")
    words = v3_words(run["bundle"])
    before = tool.read_masks(str(run["dtv"]), words)
    # the other half of the band: a several-frame file whose rows are all unused (label -1), which has no
    # coarse_freq for its window, and a one-frame file recorded without the attribute
    other = run["dtv"] / "other"
    other.mkdir()
    _write(other / "one.h5", "mask", np.zeros((BLOCKS, 2), np.int8), [-1, -1])
    write_frames_file([other / "one.h5"], other / "dtv_mask.1.h5")
    (other / "one.h5").unlink()
    with h5py.File(other / "dtv_mask.2.h5", "w") as handle:
        handle.create_dataset("dtv_mask", data=np.zeros((BLOCKS, 2), np.int8)).attrs.update(
            fpga_seq_num=0, fpga_seq_time_nsec=1_800_000_000 * 10**9)
    assert tool.masked_freq_ids(str(run["dtv"]), words) == ({V3, V1}, {V1})
    after = tool.read_masks(str(run["dtv"]), words)
    assert list(after) == list(before)
    for freq_id in before:
        assert after[freq_id][0].tolist() == before[freq_id][0].tolist()
        assert after[freq_id][1].tolist() == before[freq_id][1].tolist()


def _run_tool(name, *args):
    return subprocess.run([sys.executable, str(ROOT / "tools" / f"{name}.py"), *map(str, args)],
                          capture_output=True, text=True)


def test_run_tools_refuse_a_v3_run_without_its_bundle(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    # dtv_stat files are present, so without the bundle the v3 channels would read as never masked
    check = _run_tool("check_pathfinder_dtv_run", "--dtv-dir", run["dtv"], "--channels", V3, V1)
    assert check.returncode == 1 and "--bundle-dir" in check.stderr
    compare = _run_tool("compare_pathfinder_dtv_mask", "--dtv-dir", run["dtv"], "--vis-dir", run["tmp"])
    assert compare.returncode == 1 and "--bundle-dir" in compare.stderr


def test_check_tool_stops_on_two_windows_with_one_sequence_number(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    # a second acquisition after an F-engine resync starts again at fpga_seq_num 0, with other data
    acq = run["dtv"] / "acq_2"
    acq.mkdir()
    mask = np.zeros((BLOCKS, 2), np.int8)
    mask[:, 1] = 1
    _write(acq / "dtv_mask.0.h5", "mask", mask, [V3, V1])
    done = _run_tool("check_pathfinder_dtv_run", "--dtv-dir", run["dtv"], "--bundle-dir", run["bundle"],
                     "--channels", V1)
    assert done.returncode == 1 and "fpga_seq_num 0 differ" in done.stderr




def test_check_tool_keeps_only_the_channel_rows(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    # a view of a window's column would keep the whole window (every frequency of the half) in memory
    stats = _tool("check_pathfinder_dtv_run").collect(str(run["dtv"]), "stat", [V3, V1])
    for channel in (V3, V1):
        for rows in stats[channel].values():
            assert rows.base is None and rows.shape == (BLOCKS, 2)


def test_compare_tool_keeps_only_the_compared_rows(run):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    tool = _tool("compare_pathfinder_dtv_mask")
    words = v3_words(run["bundle"])
    every = tool.read_masks(str(run["dtv"]), words)
    # a view of a window's column would keep the whole window (every frequency of the half) in memory
    one = tool.read_masks(str(run["dtv"]), words, [V1])
    assert list(one) == [V1] and one[V1][1].base is None
    assert one[V1][0].tolist() == every[V1][0].tolist() and one[V1][1].tolist() == every[V1][1].tolist()
    # the default frequencies: V1 masks in dtv_mask; V3's dtv_mask rows are not read, as it is decided from dtv_stat
    present, masked = tool.masked_freq_ids(str(run["dtv"]), words)
    assert present == {V3, V1} and masked == {V1}


BIN_BLOCKS = 10                                           # detector blocks per visibility bin


def _write_vis(path, freq_id, enabled, frac_rfi, start_block=0, gate_skipped=None):
    """A visibility file of two inputs and one frequency, one bin of BIN_BLOCKS blocks per entry of `enabled`.
    With gate_skipped (the share of each bin the DTV gate skipped) the file carries the tick counts, as the gate
    build writes them: the skips leave valid_fpga_count and are not in frac_rfi."""
    bins = len(enabled)
    prod = np.array([(0, 0), (0, 1), (1, 1)], dtype=[("input_a", "<u2"), ("input_b", "<u2")])
    with h5py.File(path, "w") as handle:
        handle.attrs["num_elements"] = 2
        handle["index_map/freq"] = np.array([(freq_id * 0.1953125, 0.1953125)],
                                            dtype=[("centre", "<f8"), ("width", "<f8")])
        handle["index_map/prod"] = prod
        handle["fpga_start_tick"] = (start_block + BIN_BLOCKS * np.arange(bins)) * 8192
        handle["frame_length_fpga_ticks"] = np.full(bins, BIN_BLOCKS * 8192)
        handle["time_center_t_inst_ns"] = 1_800_000_000 * 10**9 + np.arange(bins) * 10**9
        handle["flags"] = np.ones((1, 2, bins), np.float32)
        handle["vis"] = np.ones((1, 3, bins), np.complex64)
        handle["frames_added"] = np.ones((1, bins), np.uint32)
        handle["frac_dtv_mask_enabled"] = np.asarray(enabled, np.float32)[None]
        handle["frac_rfi"] = np.asarray(frac_rfi, np.float32)[None]
        if gate_skipped is not None:
            length = BIN_BLOCKS * 8192
            lost = 8192 // 4                                  # lost samples are not excision
            gone = np.rint((np.asarray(frac_rfi, float) + np.asarray(gate_skipped, float)) * length)
            handle["pl_fpga_count"] = np.full((1, bins), lost, np.uint32)
            handle["valid_fpga_count"] = (length - lost - gone).astype(np.uint32)[None]


@pytest.fixture
def switched(tmp_path):
    """A run of one pilot (freq_id V1) whose detector masks 0 to 9 of each bin's 10 blocks: 6 bins with the mask
    on, which excise what the detector masked, then 6 with it off, which excise nothing."""
    masked = [0, 2, 4, 6, 8, 9] * 2
    mask = np.zeros((BIN_BLOCKS * len(masked), 1), np.int8)
    for b, m in enumerate(masked):
        mask[b * BIN_BLOCKS:b * BIN_BLOCKS + m, 0] = 1
    (tmp_path / "dtv").mkdir()
    (tmp_path / "vis").mkdir()
    _write(tmp_path / "dtv" / "dtv_mask.0.h5", "mask", mask, [V1])
    share = np.array(masked, float) / BIN_BLOCKS
    return dict(tmp=tmp_path, enabled=[1.0] * 6 + [0.0] * 6, frac_rfi=np.r_[share[:6], np.zeros(6)])


def _compare(switched, enabled, frac_rfi, start_block=0, gate_skipped=None):
    _write_vis(switched["tmp"] / "vis" / "vis_0.h5", V1, enabled, frac_rfi, start_block, gate_skipped)
    out = switched["tmp"] / "compare"
    done = _run_tool("compare_pathfinder_dtv_mask", "--dtv-dir", switched["tmp"] / "dtv", "--vis-dir",
                     switched["tmp"] / "vis", "--freq-ids", V1, "--output-dir", out)
    return done, json.loads((out / "compare.json").read_text())


def test_compare_tool_passes_when_every_check_passes_and_fails_a_failed_check(switched):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    done, report = _compare(switched, switched["enabled"], switched["frac_rfi"])
    assert done.returncode == 0, done.stderr
    assert f"PASS: freq_ids {V1}" in done.stdout and report["result"] == "PASS"
    assert set(report["frequencies"][str(V1)]["checks"].values()) == {True}
    # the mask on excises nothing: two checks fail
    done, report = _compare(switched, switched["enabled"], np.zeros(12))
    assert done.returncode == 1 and f"FAIL: freq_id {V1}: failed: mask on excises" in done.stderr
    assert report["frequencies"][str(V1)]["result"] == "FAIL" and report["result"] == "FAIL"


def test_compare_tool_counts_the_gates_skips_as_excised(switched):
    """The gate build skips the masked frames without adding them to frac_rfi. The excised fraction then comes
    from the tick counts: a run whose gate skips what the detector masked passes with frac_rfi zero throughout,
    and one whose gate skips nothing fails."""
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    done, report = _compare(switched, switched["enabled"], np.zeros(12), gate_skipped=switched["frac_rfi"])
    assert done.returncode == 0, done.stderr
    on = report["frequencies"][str(V1)]["mask_on"]
    assert report["result"] == "PASS" and on["excised_slope"] == 1.0 and on["excised_below_detector"] == 0
    done, report = _compare(switched, switched["enabled"], np.zeros(12), gate_skipped=np.zeros(12))
    assert done.returncode == 1 and report["frequencies"][str(V1)]["result"] == "FAIL"


def test_compare_tool_fails_when_it_compared_nothing(switched):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    # the visibility bins lie after the dtv_mask blocks: no bin is covered, so every check is None
    done, report = _compare(switched, switched["enabled"], switched["frac_rfi"], start_block=10_000)
    assert done.returncode == 2 and "FAIL: nothing was compared" in done.stderr
    assert set(report["frequencies"][str(V1)]["checks"].values()) == {None}
    assert report["frequencies"][str(V1)]["result"] == "NOT RUN" and report["result"] == "FAIL"
    assert "NOT RUN" in done.stdout


def test_compare_tool_fails_when_a_check_was_not_run(switched):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    # the mask was never switched off: the mask-on checks pass, the mask-off check has no bins
    done, report = _compare(switched, [1.0] * 12, list(switched["frac_rfi"][:6]) * 2)
    checks = report["frequencies"][str(V1)]["checks"]
    assert sorted(checks.values(), key=str) == [None, True, True]
    assert done.returncode == 1
    assert f"FAIL: freq_id {V1}: not run: excised ignores the detector with the mask off" in done.stderr
    assert report["frequencies"][str(V1)]["result"] == "NOT RUN" and report["result"] == "FAIL"


def test_compare_verdict():
    tool = _tool("compare_pathfinder_dtv_mask")
    passed = dict(checks=dict(a=True, b=True))
    unrun = dict(checks=dict(a=None, b=None))
    mixed = dict(checks=dict(a=True, b=None))
    failed = dict(checks=dict(a=False, b=None))
    assert tool.verdict({}) == (2, "FAIL: nothing was compared: no check ran for freq_ids none")
    assert tool.verdict({"1": unrun})[0] == 2
    assert tool.verdict({"1": dict(error="no visibilities")})[0] == 2
    assert tool.verdict({"1": passed}) == (0, "PASS: freq_ids 1")
    assert tool.verdict({"1": passed, "2": mixed}) == (1, "FAIL: freq_id 2: not run: b")
    assert tool.verdict({"1": passed, "2": unrun}) == (1, "FAIL: freq_id 2: not run: a; b")
    assert tool.verdict({"1": failed}) == (1, "FAIL: freq_id 1: failed: a, not run: b")
    assert tool.verdict({"1": passed, "2": dict(error="no visibilities")}) == (1, "FAIL: freq_id 2: no visibilities")
    assert [tool.frequency_result(r) for r in (passed, unrun, mixed, failed)] == ["PASS", "NOT RUN", "NOT RUN", "FAIL"]


def test_compare_tool_fails_bins_with_overlapping_blocks_or_fractions_out_of_range(switched):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    frac_rfi = switched["frac_rfi"].copy()
    frac_rfi[2] = np.nan
    done, report = _compare(switched, switched["enabled"], frac_rfi)
    assert done.returncode == 1 and "1 covered bins with frac_rfi not a finite fraction" in done.stderr
    assert report["frequencies"][str(V1)]["result"] == "FAIL"
    # a second acquisition half a block later: every bin holds twice the blocks it spans (coverage 200%)
    mask = np.zeros((BIN_BLOCKS * 12, 1), np.int8)
    _write(switched["tmp"] / "dtv" / "dtv_mask.1.h5", "mask", mask, [V1], seq=4096)
    done, report = _compare(switched, switched["enabled"], switched["frac_rfi"])
    assert done.returncode == 1 and "bins hold more blocks than they span" in done.stderr


CONTROL = 3115


@pytest.mark.parametrize("excised, mask_control, result", [
    (False, False, 0),   # the control is not gated and nothing follows its detector: the expected absence of masking
    (True, False, 1),    # excision follows the control's detector, but the run was not to mask it
    (True, True, 0),     # a run with dtv_mask_control: the control is checked like a pilot
    (False, True, 1),
])
def test_compare_tool_checks_an_inactive_control_for_the_absence_of_masking(tmp_path, excised, mask_control, result):
    pytest.importorskip("hdf5plugin")      # the tools read Kotekan's bitshuffled files
    masked = [0, 2, 4, 6, 8, 9] * 2
    stat = np.zeros((BIN_BLOCKS * len(masked), 1, 2), np.uint64)
    stat[:, 0] = [100, 100]                                  # n/d = 1: kept at the word 1.0
    for b, m in enumerate(masked):
        stat[b * BIN_BLOCKS:b * BIN_BLOCKS + m, 0, 0] = 300  # n/d = 3: rejected
    for name in ("dtv", "vis", "bundle"):
        (tmp_path / name).mkdir()
    _write(tmp_path / "dtv" / "dtv_stat.0.h5", "stat", stat, [CONTROL])
    _write(tmp_path / "dtv" / "dtv_mask.0.h5", "mask", np.zeros((len(stat), 1), np.int8), [CONTROL])
    calibration = dict(status="control", decision_version="fine_decision_v3", anchor_bin=141, cfar_multiplier_q16=65536)
    (tmp_path / "bundle" / "pilot_profiles.json").write_text(json.dumps(dict(profiles=[dict(
        receiver_channel_id=CONTROL, physical_channel=37, fine_calibration=calibration)])))
    share = np.array(masked, float) / BIN_BLOCKS
    frac_rfi = np.r_[share[:6] if excised else np.zeros(6), np.zeros(6)]
    _write_vis(tmp_path / "vis" / "vis_0.h5", CONTROL, [1.0] * 6 + [0.0] * 6, frac_rfi)
    done = _run_tool("compare_pathfinder_dtv_mask", "--dtv-dir", tmp_path / "dtv", "--vis-dir", tmp_path / "vis",
                     "--bundle-dir", tmp_path / "bundle", "--freq-ids", CONTROL, "--output-dir", tmp_path / "out",
                     *(["--mask-control"] if mask_control else []))
    assert done.returncode == result, done.stdout + done.stderr
    report = json.loads((tmp_path / "out" / "compare.json").read_text())["frequencies"][str(CONTROL)]
    assert report["masking_expected"] is mask_control
