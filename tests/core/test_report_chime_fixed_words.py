"""The C2 report of the fixed words on a CHIME detect-only run, on synthetic raw files."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from chime_raw import write_raw
from pilotproxy.fine_decision import MISSING_ROW

ROOT = Path(__file__).resolve().parents[2]
WORDS = json.loads((ROOT / "projects" / "chime_atsc" / "fixed_word" / "words.json").read_text())
BOUND = [14, 16, 21, 23, 25, 29]
PILOTS = {14: 844, 16: 813, 21: 736, 23: 706, 25: 675, 29: 614, 37: 491}
WORD_29 = WORDS["channels"]["29"]["word_q16"]
CONTROL_WORD = 76862
NIGHT_NS = 86400 * 10**9


def _archive(path, words=None):
    words = words or {c: WORDS["channels"][str(c)]["word_q16"] for c in BOUND}

    def record(channel, word, kappa, cost):
        return dict(channel=channel, words=dict(measured=word), archive=dict(kappa=kappa, cost_years=cost))
    archive = dict(budget_years=5.0, channels=[record(c, words[c], 0.5, 2.04) for c in BOUND],
                   control=record(37, CONTROL_WORD, 0.95, 1.07))
    path.write_text(json.dumps(archive))
    return path


def _run(tmp_path, change=None):
    # two nights of 4 frames; on each pilot, frame i has n / d = 0.9 + 0.1 i, and the control 0.9 + 0.12 i
    freqs = [*PILOTS.values(), *range(100, 116 - len(PILOTS))]     # 16 frequencies a frame
    frames = 8
    rows = np.zeros((frames, 16, 2), np.uint64)
    rows[:] = [0, MISSING_ROW]
    ratios = {c: [0.9 + 0.1 * (i % 4) for i in range(frames)] for c in BOUND}
    ratios[37] = [0.9 + 0.12 * (i % 4) for i in range(frames)]
    for column, channel in enumerate(PILOTS):
        rows[:, column] = [[int(1_000_000 * r), 1_000_000] for r in ratios[channel]]
    rows[3, 0] = [MISSING_ROW, MISSING_ROW]                     # one block of channel 14 missing
    if change:
        change(rows)
    noon = 1_796_155_200                                        # 2026-12-01 20:00 UTC, just after solar noon
    times = [(noon + 3600 * (i % 4) + (86400 if i >= 4 else 0), 0) for i in range(frames)]
    write_raw(tmp_path / "raw" / "cn01_dtv_stat_n0_0000000.raw", "stat", [16384 * i for i in range(frames)],
              freqs, rows, times=times)
    return tmp_path / "raw"


def test_report(tmp_path):
    (tmp_path / "raw").mkdir()
    raw = _run(tmp_path)
    out = tmp_path / "c2"
    subprocess.run([sys.executable, str(ROOT / "tools" / "report_chime_fixed_words.py"), "--chime-dir", str(raw),
                    "--archive", str(_archive(tmp_path / "archive.json")), "--output-dir", str(out)],
                   check=True, capture_output=True)
    report = json.loads((out / "report.json").read_text())
    # bind-fixed-words --qualify takes this report only for the table and epoch it names
    assert report["table_sha256"] == WORDS["table_sha256"] and report["epoch"] is None
    assert {c["channel"]: c["freq_id"] for c in report["channels"]} == PILOTS
    channels = {c["channel"]: c for c in report["channels"]}
    assert list(channels) == [*BOUND, 37]
    # channel 29, word 75723 (eta 1.155): ratios 0.9, 1.0 and 1.1 are kept, 1.2 is not
    ch29 = channels[29]
    assert ch29["freq_id"] == 614 and ch29["word"] == WORD_29 == 75723
    assert list(ch29["nights"]) == ["2026-12-01", "2026-12-02"]
    night = ch29["nights"]["2026-12-01"]
    assert (night["frames"], night["kept"], night["kappa"]) == (4, 3, 0.75)
    assert (night["not_tested"], night["no_decision"]) == (0, 0)
    assert night["cost_years"] == pytest.approx(0.5 * 2.04 / 0.75) and night["within_budget"]
    # channel 14 (eta 1.272) keeps every frame present, and one block is missing
    assert channels[14]["run"]["frames"] == 7 and channels[14]["run"]["kappa"] == 1.0
    # the control at its own word 76862 (eta 1.173): 0.9, 1.02, 1.14 kept, 1.26 not
    assert channels[37]["word"] == CONTROL_WORD and channels[37]["run"]["kappa"] == 0.75
    control = {row["word_of_channel"]: row for row in report["control_at_bound_words"]}
    # at channel 29's word the control flags 1.26 of the four ratios; at channel 14's none
    assert control[29]["flagged_fraction"] == 0.25 and control[14]["flagged_fraction"] == 0.0
    assert control[29]["model_noise_flag_rate"] == WORDS["channels"]["29"]["noise_flag_rate"]
    lines = (out / "nights.csv").read_text().splitlines()
    assert lines[0].endswith(",within_budget,not_tested,no_decision")
    assert f"29,614,{WORD_29},2026-12-01,4,3,0.750000,1.360,True,0,0" in lines
    assert (out / "control.csv").read_text().count("\n") == 1 + len(BOUND)


def test_rows_the_detector_did_not_test_are_not_kept_frames(tmp_path):
    """kappa counts the tested frames; a channel the detector never tested has none, and the tool exits 1."""
    column = {c: i for i, c in enumerate(PILOTS)}

    def change(rows):
        rows[:, column[25]] = [0, MISSING_ROW]                  # channel 25: the detector tested no row
        rows[:6, column[29]] = [0, MISSING_ROW]                 # channel 29: six rows not tested,
        rows[6:, column[29]] = [[1_300_000, 1_000_000]] * 2     # and the two tested frames flagged (1.3 > 1.155)
        rows[0, column[21]] = [5, 0]                            # channel 21: one frame without a decision

    (tmp_path / "raw").mkdir()
    raw = _run(tmp_path, change)
    out = tmp_path / "c2"
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "report_chime_fixed_words.py"), "--chime-dir",
                           str(raw), "--archive", str(_archive(tmp_path / "archive.json")), "--output-dir", str(out)],
                          capture_output=True, text=True)
    assert done.returncode == 1 and "no tested frame on channel 25" in done.stderr
    runs = {c["channel"]: c["run"] for c in json.loads((out / "report.json").read_text())["channels"]}
    assert (runs[25]["frames"], runs[25]["not_tested"], runs[25]["kept"]) == (8, 8, 0)
    assert runs[25]["kappa"] is None and runs[25]["cost_years"] is None and runs[25]["within_budget"] is None
    assert (runs[29]["frames"], runs[29]["not_tested"], runs[29]["kept"], runs[29]["kappa"]) == (8, 6, 0, 0.0)
    assert runs[29]["cost_years"] is None and runs[29]["within_budget"] is False
    # channel 21 (eta 1.184): the frame with d_rho = 0 is counted apart; of the other seven, the two at 1.2 are flagged
    assert (runs[21]["frames"], runs[21]["no_decision"], runs[21]["kept"]) == (8, 1, 5)
    assert runs[21]["kappa"] == pytest.approx(5 / 7)
    lines = (out / "nights.csv").read_text().splitlines()
    assert "25,675,%d,run,8,0,,,,8,0" % WORDS["channels"]["25"]["word_q16"] in lines
    assert f"29,614,{WORD_29},run,8,0,0.000000,,False,6,0" in lines


def test_report_refuses_an_archive_of_other_words(tmp_path):
    (tmp_path / "raw").mkdir()
    raw = _run(tmp_path)
    words = {c: WORDS["channels"][str(c)]["word_q16"] for c in BOUND}
    words[21] += 1
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "report_chime_fixed_words.py"), "--chime-dir",
                           str(raw), "--archive", str(_archive(tmp_path / "archive.json", words)), "--output-dir",
                           str(tmp_path / "c2")], capture_output=True, text=True)
    assert done.returncode == 1 and "channel 21" in done.stderr


def _tool():
    """The tool, imported in-process so that it runs on this tree's library."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("report_chime_fixed_words",
                                                  ROOT / "tools" / "report_chime_fixed_words.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _main(*argv):
    """Run the tool in-process; return its exit status."""
    try:
        _tool().main([str(a) for a in argv])
    except SystemExit as stop:
        return 0 if stop.code is None else (stop.code if isinstance(stop.code, int) else 1)
    return 0


def test_pairs_of_a_live_run(tmp_path):
    """Even-odd pairs from multiples of 2 x 16384: frames 0-1, 2-3, 4-5, 6-7 of the synthetic run."""
    (tmp_path / "raw").mkdir()
    raw = _run(tmp_path)
    out = tmp_path / "c2"
    assert _main("--chime-dir", raw, "--archive", _archive(tmp_path / "archive.json"), "--output-dir", out) == 0
    channels = {c["channel"]: c for c in json.loads((out / "report.json").read_text())["channels"]}
    # channel 29 keeps ratios 0.9, 1.0, 1.1 and flags 1.2: on each night pair 0-1 is kept and pair 2-3 is not
    pair = channels[29]["nights"]["2026-12-01"]["paired"]
    assert (pair["pairs"], pair["kept_pairs"], pair["kappa_pair"], pair["unpaired_frames"]) == (2, 1, 0.5, 0)
    assert pair["pair_cost_years"] == pytest.approx(0.5 * 2.04 / 0.5) and pair["within_budget"]
    run = channels[29]["run"]["paired"]
    assert (run["pairs"], run["kept_pairs"], run["kappa_pair"]) == (4, 2, 0.5)
    # channel 14 lost frame 3, so pair 2-3 is incomplete and frame 2 has no partner
    run = channels[14]["run"]["paired"]
    assert (run["pairs"], run["kept_pairs"], run["unpaired_frames"]) == (3, 3, 1)
    assert channels[37]["run"]["paired"]["pairs"] == 4
    lines = (out / "pairs.csv").read_text().splitlines()
    assert lines[0] == ("atsc_channel,freq_id,word,night,pairs,kept_pairs,kappa_pair,pair_cost_years,within_budget,"
                        "unpaired_frames")
    assert f"29,614,{WORD_29},run,4,2,0.500000,2.040,True,0" in lines


def _block(freq_id, seq, utc, ratio=None):
    if ratio is None:
        return dict(freq_id=freq_id, fpga_seq_num=seq, utc=utc, status="partial", samples_in_capture=3000)
    return dict(freq_id=freq_id, fpga_seq_num=seq, utc=utc, n_peak=int(round(1_000_000 * ratio)), d_rho=1_000_000,
                status="kept")      # the status of chime_baseband_detect is not read: the word decides


def _capture_report(path, first_frame, utc, ratios):
    """A chime_baseband_detect report: on each pilot frequency a partial block, ten whole blocks from frame
    first_frame of the 16384-sample grid, and a partial block; ratios {freq_id: {block index: n / d}}, 1.0 else."""
    base = 6_000_000 * 16384
    blocks = []
    for freq_id in PILOTS.values():
        blocks.append(_block(freq_id, base + (first_frame - 1) * 16384, utc))
        for i in range(10):
            ratio = ratios.get(freq_id, {}).get(i, 1.0)
            blocks.append(_block(freq_id, base + (first_frame + i) * 16384, utc, ratio))
        blocks.append(_block(freq_id, base + (first_frame + 10) * 16384, utc))
    path.write_text(json.dumps(dict(summary={}, captures=[], blocks=blocks)))
    return path


def test_report_of_baseband_captures(tmp_path):
    """Two captures of ten frames on two nights, read from chime_baseband_detect reports."""
    # capture A starts on an odd frame: pairs 2-3, 4-5, 6-7, 8-9 of blocks 1..8, blocks 0 and 9 without a partner;
    # channel 29 flags block 3 (frame 4), so pair 4-5 is lost. The control has 1.153 in block 5: kept at its own
    # word (1.173) and at every bound word but channel 25's (1.152); the next lowest is channel 29's (1.155).
    a = _capture_report(tmp_path / "a.json", 1, "2026-12-01T06:00:00.000000+00:00", {614: {3: 3.0}, 491: {5: 1.153}})
    # capture B starts on an even frame: five pairs, all kept; channel 14 flags every block
    b = _capture_report(tmp_path / "b.json", 20, "2026-12-02T06:00:00.000000+00:00",
                        {844: dict.fromkeys(range(10), 3.0)})
    out = tmp_path / "c2b"
    assert _main("--baseband-report", a, b, a, "--archive", _archive(tmp_path / "archive.json"),
                 "--output-dir", out) == 0                          # a report given twice is counted once
    report = json.loads((out / "report.json").read_text())
    assert report["source"] == "baseband"
    channels = {c["channel"]: c for c in report["channels"]}
    assert list(channels) == [*BOUND, 37]
    ch29 = channels[29]
    assert list(ch29["nights"]) == ["2026-11-30", "2026-12-01"]
    night = ch29["nights"]["2026-11-30"]
    assert (night["frames"], night["kept"], night["kappa"]) == (10, 9, 0.9)
    assert (night["paired"]["pairs"], night["paired"]["kept_pairs"], night["paired"]["unpaired_frames"]) == (4, 3, 2)
    run = ch29["run"]
    assert (run["frames"], run["kept"], run["kappa"]) == (20, 19, 0.95)
    assert run["cost_years"] == pytest.approx(0.5 * 2.04 / 0.95)
    assert (run["paired"]["pairs"], run["paired"]["kept_pairs"]) == (9, 8)
    assert run["paired"]["kappa_pair"] == pytest.approx(8 / 9)
    assert run["paired"]["pair_cost_years"] == pytest.approx(0.5 * 2.04 * 9 / 8)
    assert (channels[14]["run"]["kept"], channels[14]["run"]["paired"]["kept_pairs"]) == (10, 4)
    assert channels[37]["run"]["kappa"] == 1.0 and channels[37]["run"]["paired"]["pairs"] == 9
    control = {row["word_of_channel"]: row for row in report["control_at_bound_words"]}
    assert control[25]["frames"] == 20 and control[25]["flagged_fraction"] == pytest.approx(0.05)
    assert all(control[c]["flagged_fraction"] == 0.0 for c in BOUND if c != 25)
    assert f"29,614,{WORD_29},run,20,19,0.950000,1.074,True,0,0" in (out / "nights.csv").read_text().splitlines()
    assert (f"37,491,{CONTROL_WORD},run,9,9,1.000000,{0.95 * 1.07:.3f},True,2"
            in (out / "pairs.csv").read_text().splitlines())


def test_baseband_reports_that_differ_on_a_block_are_refused(tmp_path):
    a = _capture_report(tmp_path / "a.json", 1, "2026-12-01T06:00:00.000000+00:00", {})
    b = _capture_report(tmp_path / "b.json", 1, "2026-12-01T06:00:00.000000+00:00", {706: {2: 1.5}})
    assert _main("--baseband-report", a, b, "--archive", _archive(tmp_path / "archive.json"),
                 "--output-dir", tmp_path / "c2b") == 1


def test_a_channel_without_a_capture_exits_1(tmp_path):
    a = _capture_report(tmp_path / "a.json", 1, "2026-12-01T06:00:00.000000+00:00", {})
    report = json.loads(a.read_text())
    report["blocks"] = [block for block in report["blocks"] if block["freq_id"] != 675]
    a.write_text(json.dumps(report))
    out = tmp_path / "c2b"
    assert _main("--baseband-report", a, "--archive", _archive(tmp_path / "archive.json"), "--output-dir", out) == 1
    runs = {c["channel"]: c["run"] for c in json.loads((out / "report.json").read_text())["channels"]}
    assert runs[25]["frames"] == 0 and runs[25]["kappa"] is None and runs[25]["paired"]["pairs"] == 0


def test_report_records_the_epoch_it_is_given(tmp_path):
    (tmp_path / "raw").mkdir()
    raw = _run(tmp_path)
    subprocess.run([sys.executable, str(ROOT / "tools" / "report_chime_fixed_words.py"), "--chime-dir", str(raw),
                    "--archive", str(_archive(tmp_path / "archive.json")), "--output-dir", str(tmp_path / "c2"),
                    "--epoch", "coupling rule, 2026-12-05"], check=True, capture_output=True)
    assert json.loads((tmp_path / "c2" / "report.json").read_text())["epoch"] == "coupling rule, 2026-12-05"
