"""The Pathfinder word rule (control quantile at night, scaled by mu0, rounded up) and its binding into a bundle."""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pilot_proxy.fine_decision import MISSING_ROW
from pilot_proxy.pathfinder_words import (
    CONTROL,
    DRAO,
    PILOTS,
    bind_pathfinder_words,
    control_quantile,
    night_mask,
    pathfinder_words,
    scaled_word,
)
from pilot_proxy.pathfinder_words import tested_mask as frames_tested
from pilot_proxy.runtime_bundle import export_runtime_weight_bundle, validate_runtime_weight_bundle
from pilot_proxy.sun import elevation_deg, is_night
from pilot_proxy.word_sweep import MISSING, NEVER, NOT_TESTED, keep_words

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
NIGHT_S = 1782028800        # 2026-06-21 08:00 UTC, near local midnight at DRAO
DAY_S = 1782072000          # 2026-06-21 20:00 UTC, near local noon
# mu0 of the P1 export (pathfinder-p1-sweep-75ba842d) and its words from q = 94866.0
P1_MU0 = {2531: 1.0107799619530755, 2715: 1.0052058684335068, 2869: 1.0101233786776336, 3115: 1.0045647725484024}
P1_WORDS = {2531: 95453, 2715: 94927, 2869: 95391, 3115: 94866}


def test_sun_elevation_at_drao():
    # 90 - 49.32 +/- 23.44 at the June solstice: about 64.1 at noon, -17.2 at midnight
    assert elevation_deg(DAY_S - 6 * 60, *DRAO) == pytest.approx(64.1, abs=0.2)
    assert elevation_deg(NIGHT_S - 6 * 60, *DRAO) == pytest.approx(-17.2, abs=0.2)
    assert list(is_night([NIGHT_S, DAY_S], *DRAO)) == [True, False]


def test_night_mask_needs_a_time_and_the_sun_down():
    times = np.array([NIGHT_S, DAY_S, -1], np.int64) * 10**9
    times[2] = -1
    assert list(night_mask(times)) == [True, False, False]
    # sunset at DRAO on 2026-06-21 is near 04:00 UTC: the mask turns on once, within the hour
    minutes = (NIGHT_S - 6 * 3600 + 60 * np.arange(6 * 60)) * 10**9
    night = night_mask(minutes)
    assert not night[0] and night[-1] and np.count_nonzero(np.diff(night.astype(int))) == 1


def test_tested_frames_leave_out_missing_untested_and_no_decision():
    rows = np.array([[1000, 1000], [0, MISSING_ROW], [MISSING_ROW, MISSING_ROW], [5, 0]], np.uint64)
    words = keep_words(rows)
    assert list(words[1:]) == [NOT_TESTED, MISSING, NEVER]
    assert list(frames_tested(words)) == [True, False, False, False]


def test_control_quantile_is_numpy_linear_over_tested_night_frames():
    words = np.arange(1, 202, dtype=np.int64) + 70000          # 201 words
    tested = np.ones(201, bool)
    night = np.ones(201, bool)
    q, n = control_quantile(words, tested, night)
    assert n == 201 and q == pytest.approx(70001 + 0.99 * 200)     # linear interpolation: 70199.0
    # a large word by day or untested does not count
    words2, tested2, night2 = np.append(words, [10**6, 10**6]), np.append(tested, [True, False]), \
        np.append(night, [False, True])
    assert control_quantile(words2, tested2, night2) == (q, 201)
    # 0.99 needs at least 100 frames
    assert control_quantile(words[:99], tested[:99], night[:99]) == (None, 99)
    assert control_quantile(words[:100], tested[:100], night[:100])[0] is not None


def test_scaled_word_rounds_up_and_reproduces_the_p1_words():
    assert scaled_word(65536.0, 1.0, 1.0) == 65536                 # an exact word is not raised
    assert scaled_word(65536.25, 1.0, 1.0) == 65537
    assert scaled_word(65536.0, 2.0, 1.0) == 131072
    assert scaled_word(65536.0, 1.5, 1.0) == 98304
    assert scaled_word(65536.0, 1.0, 3.0) == math.ceil(65536 / 3)
    # the P1 record: q = 94866.0 over 5,083,375 night frames of the control
    assert {c: scaled_word(94866.0, P1_MU0[c], P1_MU0[CONTROL]) for c in PILOTS} == P1_WORDS


# ---- a small record, its words and the bound bundle

def _window(path, seq, time_ns, rows):
    import h5py

    with h5py.File(path, "w") as handle:
        data = handle.create_dataset("dtv_stat", data=rows)
        data.attrs.update(fpga_seq_num=seq, fpga_seq_time_nsec=time_ns, coarse_freq=np.array(list(PILOTS)))


def _record(tmp_path, shift_s=0):
    """One acquisition: a night window and a day window of 300 frames for the four channels."""
    acq = tmp_path / "run" / "acq_1"
    acq.mkdir(parents=True)
    frames = 300
    night = np.zeros((frames, len(PILOTS), 2), np.uint64)
    night[:, :, 1] = 1000
    night[:, :, 0] = (1400 + np.arange(frames))[:, None]           # keep words 91751 ... 111346
    night[0, 3] = [0, MISSING_ROW]                                  # the control untested once
    night[1, 3] = [7, 0]                                            # and once without a decision
    day = np.full_like(night, 1000)
    day[:, :, 0] = 5000                                             # the Sun: far above every night word
    _window(acq / "dtv_stat.00000000.h5", 1000, (NIGHT_S + shift_s) * 10**9, night)
    _window(acq / "dtv_stat.00000001.h5", 2000, (DAY_S + shift_s) * 10**9, day)
    return acq.parent, keep_words(night[2:, 3])


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("export") / "exported"
    export_runtime_weight_bundle(
        receiver_profile_path=CONFIGS / "receiver_profiles" / "chord_pathfinder_dtv_fengine.json",
        detector_core_profile_path=CONFIGS / "detector_core" / "pilotproxy_cuda_local_reference_power_ratio.json",
        physical_channels=[18, 24, 29, 37], weight_coordinate_system="post_nyquist_zone_normalization",
        output_dir=out)
    return out


def _mu0(exported):
    return {int(p["receiver_channel_id"]): p["null_power_ratio"]
            for p in json.loads((exported / "pilot_profiles.json").read_text())["profiles"]}


def test_words_of_a_record(tmp_path, exported):
    pytest.importorskip("h5py")
    run, control_night = _record(tmp_path)
    record = pathfinder_words(runs=[("r1", run)], exported=exported, output=tmp_path / "words.json")
    q = float(np.quantile(control_night.astype(np.float64), 0.99))
    assert record["control_quantile_q16"] == q and record["control_night_frames"] == 298
    mu0 = _mu0(exported)
    words = {int(c): row["word_q16"] for c, row in record["channels"].items()}
    assert words == {c: scaled_word(q, mu0[c], mu0[CONTROL]) for c in PILOTS}
    assert words[CONTROL] == math.ceil(q)
    control = record["channels"][str(CONTROL)]
    assert control["status"] == "control" and control["runs"]["r1"]["no_decision"] == 1
    assert control["runs"]["r1"]["not_tested"] == 1 and control["runs"]["r1"]["night_frames"] == 300
    assert control["record"]["kept_at_new"]["day"] == 0.0
    assert json.loads((tmp_path / "words.json").read_text()) == record
    assert len(record["dtv_stat_sha256"]) == 2
    with pytest.raises(ValueError, match="exists"):
        pathfinder_words(runs=[("r1", run)], exported=exported, output=tmp_path / "words.json")


def test_words_refuse_a_record_without_a_pilot_or_with_too_few_night_frames(tmp_path, exported):
    pytest.importorskip("h5py")
    acq = tmp_path / "acq_1"
    acq.mkdir()
    rows = np.zeros((300, len(PILOTS), 2), np.uint64)
    rows[:, :, 1] = 1000
    rows[:, :, 0] = 1500
    rows[:, 1] = [0, MISSING_ROW]                                   # 2715 never tested
    _window(acq / "dtv_stat.0.h5", 0, NIGHT_S * 10**9, rows)
    with pytest.raises(ValueError, match="freq_id 2715 .* has no tested frame"):
        pathfinder_words(runs=[("r", tmp_path)], exported=exported, output=tmp_path / "w.json")
    rows[:, 1] = [1500, 1000]
    _window(acq / "dtv_stat.0.h5", 0, DAY_S * 10**9, rows)
    with pytest.raises(ValueError, match="0 night control frames are too few"):
        pathfinder_words(runs=[("r", tmp_path)], exported=exported, output=tmp_path / "w.json")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check(out, run, words, *more):
    """The check.json that tools/check_pathfinder_dtv_run.py --words writes for the record."""
    pytest.importorskip("hdf5plugin")
    subprocess.run([sys.executable, str(ROOT / "tools" / "check_pathfinder_dtv_run.py"), "--dtv-dir", str(run),
                    "--words", str(words), "--output-dir", str(out), *more], check=True, capture_output=True)
    return out / "check.json"


def test_bind_names_the_bundle_by_digest_and_qualifies_only_with_a_reviewer(tmp_path, exported):
    pytest.importorskip("h5py")
    run, _ = _record(tmp_path)
    words = tmp_path / "words.json"
    pathfinder_words(runs=[("r1", run)], exported=exported, output=words)
    report = _check(tmp_path / "check", run, words)
    rows = json.loads(report.read_text())
    assert [(row["channel"], row["words_sha256"], row["blocks"]) for row in rows] == [(c, _sha(words), 600) for c in PILOTS]
    given = dict(exported=exported, words=words, report=report, epoch="test record", purpose="pathfinder-test",
                 out_parent=tmp_path / "bundles", summed_inputs=109)

    detect_only = Path(bind_pathfinder_words(**given)["bundle_dir"])
    assert detect_only.name == f"pathfinder-test-{_sha(detect_only / 'sha256sums.txt')[:8]}"
    assert detect_only.stat().st_mode & 0o777 == 0o755
    assert not validate_runtime_weight_bundle(bundle_dir=detect_only).get("errors")
    record = json.loads(words.read_text())
    for profile in json.loads((detect_only / "pilot_profiles.json").read_text())["profiles"]:
        channel = int(profile["receiver_channel_id"])
        calibration = profile["fine_calibration"]
        assert calibration["cfar_multiplier_q16"] == record["channels"][str(channel)]["word_q16"]
        assert calibration["status"] == ("control" if channel == CONTROL else "calibrated")
        provenance = calibration["provenance"]
        assert provenance["source_product_sha256"] == [_sha(words), _sha(report)]
        assert provenance["summed_inputs"] == 109 and "mask_qualification" not in provenance
    assert (detect_only / "README.md").exists()

    qualified = Path(bind_pathfinder_words(**given, reviewer="A. Reviewer")["bundle_dir"])
    assert qualified != detect_only
    for profile in json.loads((qualified / "pilot_profiles.json").read_text())["profiles"]:
        qualification = profile["fine_calibration"]["provenance"].get("mask_qualification")
        if int(profile["receiver_channel_id"]) == CONTROL:
            assert qualification is None
        else:
            assert qualification == dict(test_report_sha256=_sha(report), reviewer="A. Reviewer")

    # the same inputs give the same bundle, which is never written over
    with pytest.raises(ValueError, match="never changed in place"):
        bind_pathfinder_words(**given)
    # a bound bundle as the export and a summed_inputs of 0 are refused
    with pytest.raises(ValueError, match="bind into a fresh export"):
        bind_pathfinder_words(**{**given, "exported": detect_only})
    with pytest.raises(ValueError, match="positive"):
        bind_pathfinder_words(**{**given, "summed_inputs": 0})


def test_bind_refuses_a_report_that_is_not_the_check_of_these_words(tmp_path, exported):
    pytest.importorskip("h5py")
    run, _ = _record(tmp_path)
    words = tmp_path / "words.json"
    pathfinder_words(runs=[("r1", run)], exported=exported, output=words)
    given = dict(exported=exported, words=words, epoch="test record", purpose="pathfinder-test",
                 out_parent=tmp_path / "bundles", summed_inputs=109)
    other = tmp_path / "other.json"

    def refused(match, content=None, report=other):
        if content is not None:
            other.write_text(json.dumps(content))
        with pytest.raises(ValueError, match=match):
            bind_pathfinder_words(**given, report=report)

    # no words digest: an empty object, the check tool's rows without --words, and a digest without a check
    refused("does not name its words", {})
    rows = json.loads(_check(tmp_path / "check", run, words).read_text())
    refused("does not name its words", [{k: v for k, v in row.items() if k != "words_sha256"} for row in rows])
    refused("holds no check", {"words_sha256": _sha(words)})
    # other words: the check of the same record at a words file of other bytes, and an object naming other words
    changed = tmp_path / "changed.json"
    changed.write_text(words.read_text() + "\n")
    refused("other words", report=_check(tmp_path / "check2", run, changed))
    refused("other words", {"words_sha256": "0" * 64})
    # a check without blocks for a pilot: the control left out, and an acquisition of an object without it
    three = _check(tmp_path / "check3", run, words, "--channels", "2531", "2715", "2869")
    refused("no blocks for freq_ids \\[3115\\]", report=three)
    refused("run r1, acq_1 has no blocks for freq_ids \\[3115\\]",
            {"words_sha256": _sha(words), "runs": {"r1": {"acquisitions": {"acq_1": {"check": rows[:3]}}}}})
    # the object form with the whole check is accepted
    other.write_text(json.dumps({"words_sha256": _sha(words),
                                 "runs": {"r1": {"acquisitions": {"acq_1": {"check": rows}}}}}))
    assert Path(bind_pathfinder_words(**given, report=other)["bundle_dir"]).is_dir()


def test_bind_refuses_words_from_another_export(tmp_path, exported):
    pytest.importorskip("h5py")
    run, _ = _record(tmp_path)
    words = tmp_path / "words.json"
    record = pathfinder_words(runs=[("r1", run)], exported=exported, output=words)
    record["channels"]["2531"]["mu0"] *= 1.001
    words.write_text(json.dumps(record))
    report = tmp_path / "report.json"
    files = sorted(record["dtv_stat_sha256"].values())
    report.write_text(json.dumps([dict(channel=c, blocks=1, valid_test_percent=100.0, words_sha256=_sha(words),
                                       dtv_stat_sha256=files) for c in PILOTS]))
    with pytest.raises(ValueError, match="make the words from this export"):
        bind_pathfinder_words(exported=exported, words=words, report=report, epoch="e", purpose="p",
                              out_parent=tmp_path / "b", summed_inputs=100)


def test_bind_refuses_an_unrelated_or_undecided_check_a_changed_word_and_a_qualified_rehearsal(tmp_path, exported):
    pytest.importorskip("h5py")
    run, _ = _record(tmp_path)
    words = tmp_path / "words.json"
    record = pathfinder_words(runs=[("r1", run)], exported=exported, output=words)
    given = dict(exported=exported, words=words, epoch="test record", purpose="pathfinder-test",
                 out_parent=tmp_path / "bundles", summed_inputs=109)
    report = _check(tmp_path / "check", run, words)
    # a rehearsal is never qualified, whatever the record
    with pytest.raises(ValueError, match="rehearsal .* cannot be qualified"):
        bind_pathfinder_words(**given, report=report, reviewer="A. Reviewer", rehearsal=True)
    # the check of another record at these words: one untested row per channel, no decision
    other = tmp_path / "other" / "acq_1"
    other.mkdir(parents=True)
    rows = np.zeros((1, len(PILOTS), 2), np.uint64)
    rows[:] = [0, MISSING_ROW]
    _window(other / "dtv_stat.00000000.h5", 0, NIGHT_S * 10**9, rows)
    with pytest.raises(ValueError, match="no block with a decision"):
        bind_pathfinder_words(**given, report=_check(tmp_path / "check-other", other.parent, words))
    # decided blocks, but not the record's files
    rows[:] = [1000, 1000]
    _window(other / "dtv_stat.00000000.h5", 0, NIGHT_S * 10**9, rows)
    with pytest.raises(ValueError, match="check of 1 dtv_stat files, the record holds 2"):
        bind_pathfinder_words(**given, report=_check(tmp_path / "check-other2", other.parent, words))
    # 2531's word doubled in the words file and the record checked again at it
    record["channels"]["2531"]["word_q16"] *= 2
    doubled = tmp_path / "doubled.json"
    doubled.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="freq_id 2531: word .* is not the rule's word"):
        bind_pathfinder_words(**{**given, "words": doubled}, report=_check(tmp_path / "check-doubled", run, doubled))
    assert not (tmp_path / "bundles").exists() or not any((tmp_path / "bundles").iterdir())


def test_bind_cites_each_channels_own_count_files(tmp_path, exported):
    pytest.importorskip("h5py")
    from pilot_proxy.input_counts import save_good_inputs

    run, _ = _record(tmp_path)
    words = tmp_path / "words.json"
    pathfinder_words(runs=[("r1", run)], exported=exported, output=words)
    every, extra = tmp_path / "every.npz", tmp_path / "extra.npz"
    save_good_inputs({c: (np.arange(3, dtype=np.int64), np.full(3, 100)) for c in PILOTS}, every)
    save_good_inputs({2531: (np.arange(3, 6, dtype=np.int64), np.full(3, 100))}, extra)
    bundle = Path(bind_pathfinder_words(exported=exported, words=words, report=_check(tmp_path / "check", run, words),
                                        epoch="e", purpose="p", out_parent=tmp_path / "b",
                                        input_counts=[every, extra])["bundle_dir"])
    cited = {int(p["receiver_channel_id"]): p["fine_calibration"]["provenance"]["source_product_sha256"][2:]
             for p in json.loads((bundle / "pilot_profiles.json").read_text())["profiles"]}
    assert cited[2531] == [_sha(every), _sha(extra)]
    assert all(cited[c] == [_sha(every)] for c in PILOTS if c != 2531)


# ---- the two commands through cli.main, as an operator runs them

def _cli(*argv):
    from pilot_proxy import cli

    assert cli.main([str(a) for a in argv]) == 0


def test_cli_pathfinder_words_writes_the_words_of_the_record(tmp_path, exported, capsys):
    pytest.importorskip("h5py")
    run, control_night = _record(tmp_path)
    words = tmp_path / "words.json"
    _cli("pathfinder-words", "--run", f"r1={run}", "--exported", exported, "--output", words)
    record = json.loads(words.read_text())
    q = float(np.quantile(control_night.astype(np.float64), 0.99))
    mu0 = _mu0(exported)
    expected = {c: scaled_word(q, mu0[c], mu0[CONTROL]) for c in PILOTS}
    assert record["control_quantile_q16"] == q and record["control_night_frames"] == 298
    assert {int(c): row["word_q16"] for c, row in record["channels"].items()} == expected
    assert list(record["per_run_rule"]) == ["r1"]
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"control quantile q = {q:.3f} over 298 night control frames"
    assert {int(c): w for c, w in json.loads(out[-1]).items()} == expected

    # two runs are pooled under their labels; one run under two labels would count each frame twice
    second, _ = _record(tmp_path / "second", shift_s=86400)
    _cli("pathfinder-words", "--run", f"r1={run}", "--run", f"r2={second}", "--exported", exported,
         "--output", tmp_path / "pooled.json")
    pooled = json.loads((tmp_path / "pooled.json").read_text())
    assert list(pooled["per_run_rule"]) == ["r1", "r2"] and pooled["control_night_frames"] == 2 * 298
    with pytest.raises(SystemExit, match="frames at one time in two runs"):
        _cli("pathfinder-words", "--run", f"r1={run}", "--run", f"r2={run}", "--exported", exported,
             "--output", tmp_path / "twice.json")

    with pytest.raises(SystemExit, match="must be LABEL=DIR"):
        _cli("pathfinder-words", "--run", run, "--exported", exported, "--output", tmp_path / "w.json")
    with pytest.raises(SystemExit, match="^FAIL: .*exists"):
        _cli("pathfinder-words", "--run", f"r1={run}", "--exported", exported, "--output", words)


def test_cli_bind_pathfinder_words_binds_the_words_and_passes_every_option(tmp_path, exported, capsys):
    pytest.importorskip("h5py")
    run, _ = _record(tmp_path)
    words = tmp_path / "words.json"
    pathfinder_words(runs=[("r1", run)], exported=exported, output=words)
    record = json.loads(words.read_text())
    report = _check(tmp_path / "check", run, words)
    base = ["bind-pathfinder-words", "--exported", exported, "--words", words, "--report", report,
            "--epoch", "test record", "--purpose", "pathfinder-test", "--out-parent", tmp_path / "bundles"]

    def bound(*more):
        _cli(*base, *more)
        *summary, name = capsys.readouterr().out.splitlines()
        summary = json.loads("\n".join(summary))
        bundle = Path(summary["bundle_dir"])
        assert bundle.name == name == f"pathfinder-test-{_sha(bundle / 'sha256sums.txt')[:8]}"
        assert not validate_runtime_weight_bundle(bundle_dir=bundle).get("errors")
        rows = {int(p["receiver_channel_id"]): p["fine_calibration"]
                for p in json.loads((bundle / "pilot_profiles.json").read_text())["profiles"]}
        assert {c: rows[c]["cfar_multiplier_q16"] for c in PILOTS} == {
            c: record["channels"][str(c)]["word_q16"] for c in PILOTS}
        return bundle, rows

    detect_only, rows = bound("--summed-inputs", 109)
    assert all(rows[c]["provenance"]["summed_inputs"] == 109 for c in PILOTS)
    assert all("mask_qualification" not in rows[c]["provenance"] for c in PILOTS)
    assert "REHEARSAL" not in (detect_only / "README.md").read_text()

    qualified, rows = bound("--summed-inputs", 109, "--reviewer", "A. Reviewer")
    assert qualified != detect_only
    assert all(rows[c]["provenance"]["mask_qualification"] == dict(test_report_sha256=_sha(report),
                                                                   reviewer="A. Reviewer")
               for c in PILOTS if c != CONTROL)
    assert "mask_qualification" not in rows[CONTROL]["provenance"]

    rehearsal, _ = bound("--summed-inputs", 110, "--rehearsal")
    assert "REHEARSAL, NOT FOR USE" in (rehearsal / "README.md").read_text()

    from pilot_proxy.input_counts import save_good_inputs

    counts = tmp_path / "counts.npz"
    save_good_inputs({c: (np.arange(5, dtype=np.int64), np.array([100, 104, 107, 108, 120])) for c in PILOTS},
                     counts)
    _, rows = bound("--input-counts", counts)
    assert all(rows[c]["provenance"]["summed_inputs"] == 107 for c in PILOTS)

    with pytest.raises(SystemExit, match="^FAIL: .*never changed in place"):
        _cli(*base, "--summed-inputs", 109)
    with pytest.raises(SystemExit):                     # one of --summed-inputs and --input-counts is required
        _cli(*base)
