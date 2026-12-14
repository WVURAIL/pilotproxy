"""tools/report_chime_fixed_words.py on baseband captures: the capture-weighted kept fraction of Eq. 5.1 beside the
pooled diagnostic, pairs within one capture, and the blocks it refuses."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORDS = json.loads((ROOT / "projects" / "chime_atsc" / "fixed_word" / "words.json").read_text())
BOUND = [14, 21, 23, 25, 29]
PILOTS = {14: 844, 21: 736, 23: 706, 25: 675, 29: 614, 37: 491}
GAIN = 1.006561                    # the channel-29 cost numerator (1 + g)^2 of the review's example
BASE = 6_000_000 * 16384


def _tool():
    spec = importlib.util.spec_from_file_location("report_chime_fixed_words",
                                                  ROOT / "tools" / "report_chime_fixed_words.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _archive(path, duplicate=False):
    def record(channel, word, kappa, cost):
        return dict(channel=channel, words=dict(measured=word), archive=dict(kappa=kappa, cost_years=cost))
    rows = [record(c, WORDS["channels"][str(c)]["word_q16"], 0.5, 2 * GAIN if c == 29 else 2.04) for c in BOUND]
    if duplicate:
        rows.append(record(29, WORDS["channels"]["29"]["word_q16"], 0.5, 9.0))
    path.write_text(json.dumps(dict(budget_years=5.0, channels=rows,
                                    control=record(37, 76891, 0.95, 1.07))))
    return path


def _captures(path, frames, extra=None):
    """A report of captures {event_id: (first frame, [n_peak / d_rho or None for no decision])} on every pilot
    frequency; the blocks are on the 16384-sample grid, one frame apart in time."""
    blocks = []
    for event, (first, ratios) in frames.items():
        for freq_id in PILOTS.values():
            for i, ratio in enumerate(ratios):
                seq = BASE + (first + i) * 16384
                pair = (1, 0) if ratio is None else (int(round(1_000_000 * ratio)), 1_000_000)
                utc = f"2026-12-0{1 + event % 2}T06:00:{i:02d}.000000+00:00"
                blocks.append(dict(event_id=event, freq_id=freq_id, fpga_seq_num=seq, utc=utc, n_peak=pair[0],
                                   d_rho=pair[1], status="kept", **(extra or {}).get(freq_id, {})))
    path.write_text(json.dumps(dict(summary={}, captures=[], blocks=blocks)))
    return path


def _run29(tmp_path, frames):
    report = _tool().report(None, WORDS, json.loads(_archive(tmp_path / "archive.json").read_text()),
                            [_captures(tmp_path / "a.json", frames)])
    return {c["channel"]: c for c in report["channels"]}[29]["run"]


def test_capture_weighted_kappa_beside_the_pooled_diagnostic(tmp_path):
    # the review's example at word 72743: captures keep 0 of 4 and 2 of 5 frames
    flag, keep = 3.0, 1.0
    run = _run29(tmp_path, {1: (0, [flag] * 4), 2: (100, [keep, keep, flag, flag, flag])})
    assert run["kappa"] == pytest.approx(2 / 9)
    assert run["cost_years"] == pytest.approx(GAIN * 9 / 2) and run["within_budget"]           # 4.5295 years
    weighted = run["capture_weighted"]
    assert weighted["kappa"] == pytest.approx(0.2)
    assert weighted["cost_years"] == pytest.approx(GAIN / 0.2) and not weighted["within_budget"]  # 5.0328 years
    assert weighted["ledger"] == dict(captures=2, captures_without_frames=0, frames_counted=9, kept=2,
                                      no_decision_counted_lost=0, not_tested_left_out=0, missing_left_out=0)


def test_a_frame_without_a_decision_counts_as_lost_in_the_capture_weighted_kappa(tmp_path):
    run = _run29(tmp_path, {1: (0, [1.0, 3.0, 3.0, 3.0, None])})
    assert run["kappa"] == pytest.approx(1 / 4) and run["no_decision"] == 1        # pooled over tested frames
    assert run["capture_weighted"]["kappa"] == pytest.approx(1 / 5)
    assert run["capture_weighted"]["ledger"]["no_decision_counted_lost"] == 1


def test_pairs_are_formed_within_one_capture(tmp_path):
    # capture 1 ends on an even frame and capture 2 starts on the next one, a day later after a counter reset
    run = _run29(tmp_path, {1: (0, [1.0, 1.0, 1.0]), 2: (3, [1.0, 1.0, 1.0])})
    assert run["paired"]["pairs"] == 2 and run["paired"]["unpaired_frames"] == 2


def test_a_block_in_two_captures_is_refused(tmp_path):
    tool = _tool()
    a = _captures(tmp_path / "a.json", {1: (0, [1.0, 1.0])})
    b = _captures(tmp_path / "b.json", {2: (1, [1.0, 1.0])})     # same statistics at a counter already read
    with pytest.raises(ValueError, match="two captures"):
        tool.baseband_blocks([a, b])


def test_a_block_detected_as_another_channel_is_refused(tmp_path):
    # freq_id 614 holds channel 29's pilot; a bundle that gave 614 to channel 14 detected it with 14's weights
    a = _captures(tmp_path / "a.json", {1: (0, [1.0])}, {614: dict(channel=14)})
    with pytest.raises(ValueError, match="detected as channel 14"):
        _tool().baseband_blocks([a])
    ok = _captures(tmp_path / "b.json", {1: (0, [1.0])}, {614: dict(channel=29)})
    assert 614 in _tool().baseband_blocks([ok])


def test_an_archive_with_two_records_of_a_channel_is_refused(tmp_path):
    with pytest.raises(ValueError, match="several records of channel 29"):
        _tool().channel_inputs(WORDS, json.loads(_archive(tmp_path / "archive.json", duplicate=True).read_text()))
