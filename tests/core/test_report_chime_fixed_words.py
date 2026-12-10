"""The C2 report of the fixed words on a CHIME detect-only run, on synthetic raw files."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from chime_raw import write_raw
from pilot_proxy.fine_decision import MISSING_ROW

ROOT = Path(__file__).resolve().parents[2]
WORDS = json.loads((ROOT / "projects" / "chime_atsc" / "fixed_word" / "words.json").read_text())
BOUND = [14, 21, 23, 25, 29]
PILOTS = {14: 844, 21: 736, 23: 706, 25: 675, 29: 614, 37: 491}
CONTROL_WORD = 76891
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
    freqs = list(PILOTS.values()) + list(range(100, 110))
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
    channels = {c["channel"]: c for c in report["channels"]}
    assert list(channels) == [*BOUND, 37]
    # channel 29, word 72743 (eta 1.110): ratios 0.9, 1.0 and 1.1 are kept, 1.2 is not
    ch29 = channels[29]
    assert ch29["freq_id"] == 614 and ch29["word"] == 72743
    assert list(ch29["nights"]) == ["2026-12-01", "2026-12-02"]
    night = ch29["nights"]["2026-12-01"]
    assert (night["frames"], night["kept"], night["kappa"]) == (4, 3, 0.75)
    assert (night["not_tested"], night["no_decision"]) == (0, 0)
    assert night["cost_years"] == pytest.approx(0.5 * 2.04 / 0.75) and night["within_budget"]
    # channel 14 (eta 1.263) keeps every frame present, and one block is missing
    assert channels[14]["run"]["frames"] == 7 and channels[14]["run"]["kappa"] == 1.0
    # the control at its own word 76891 (eta 1.173): 0.9, 1.02, 1.14 kept, 1.26 not
    assert channels[37]["word"] == CONTROL_WORD and channels[37]["run"]["kappa"] == 0.75
    control = {row["word_of_channel"]: row for row in report["control_at_bound_words"]}
    # at channel 29's word the control flags 1.14 and 1.26; at channel 14's only none
    assert control[29]["flagged_fraction"] == 0.5 and control[14]["flagged_fraction"] == 0.0
    assert control[29]["model_noise_flag_rate"] == WORDS["channels"]["29"]["noise_flag_rate"]
    lines = (out / "nights.csv").read_text().splitlines()
    assert lines[0].endswith(",within_budget,not_tested,no_decision")
    assert "29,614,72743,2026-12-01,4,3,0.750000,1.360,True,0,0" in lines
    assert (out / "control.csv").read_text().count("\n") == 6


def test_rows_the_detector_did_not_test_are_not_kept_frames(tmp_path):
    """kappa counts the tested frames; a channel the detector never tested has none, and the tool exits 1."""
    column = {c: i for i, c in enumerate(PILOTS)}

    def change(rows):
        rows[:, column[25]] = [0, MISSING_ROW]                  # channel 25: the detector tested no row
        rows[:6, column[29]] = [0, MISSING_ROW]                 # channel 29: six rows not tested,
        rows[6:, column[29]] = [[1_300_000, 1_000_000]] * 2     # and the two tested frames flagged (1.3 > 1.110)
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
    assert "29,614,72743,run,8,0,0.000000,,False,6,0" in lines


def test_report_refuses_an_archive_of_other_words(tmp_path):
    (tmp_path / "raw").mkdir()
    raw = _run(tmp_path)
    words = {c: WORDS["channels"][str(c)]["word_q16"] for c in BOUND}
    words[21] += 1
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "report_chime_fixed_words.py"), "--chime-dir",
                           str(raw), "--archive", str(_archive(tmp_path / "archive.json", words)), "--output-dir",
                           str(tmp_path / "c2")], capture_output=True, text=True)
    assert done.returncode == 1 and "channel 21" in done.stderr
