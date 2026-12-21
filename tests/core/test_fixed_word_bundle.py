"""Binding fixed words into a runtime bundle, the checks on the word table, and the validator's fixed-word record."""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from pilotproxy.fixed_word import table_digest
from pilotproxy.fixed_word_bundle import bind_fixed_words
from pilotproxy.runtime_bundle import (
    FIXED_WORD_RECORD_SCHEMA,
    _write_sha256sums,
    export_runtime_weight_bundle,
    validate_runtime_weight_bundle,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
TABLE = ROOT / "projects/chime_atsc/fixed_word/words.json"
WORST = ROOT / "projects/chime_atsc/fixed_word/words_worst_case.json"
FILES = ("detector_contract.json", "pilot_profiles.json", "weights.bin", "weights.manifest.json")
CORE = CONFIGS / "detector_core" / "pilotproxy_cuda_local_reference_power_ratio.json"
# within budget in the committed table, and one channel over budget whose word sits in the noise
WITHIN, OVER = (14, 29), 15
WORD_29 = json.loads(TABLE.read_text())["channels"]["29"]["word_q16"]


def _export(out, channels, receiver="chime_dtv_fengine.json"):
    export_runtime_weight_bundle(receiver_profile_path=CONFIGS / "receiver_profiles" / receiver,
                                 detector_core_profile_path=CORE, physical_channels=channels,
                                 weight_coordinate_system="post_nyquist_zone_normalization", output_dir=out)
    return out


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    return _export(tmp_path_factory.mktemp("export") / "bundle", [*WITHIN, 37])


@pytest.fixture(scope="module")
def table():
    return json.loads(TABLE.read_text())


def _write(path, table, *, digest=True):
    table = json.loads(json.dumps(table))
    if digest:
        table["table_sha256"] = table_digest(table)
    path.write_text(json.dumps(table))
    return path


# the CHIME receiver channel (freq_id) of each pilot, as report_chime_fixed_words.py reads it
FREQ_ID = {14: 844, 29: 614, 37: 491}
EPOCH = "coupling rule, 2026-12-05"


def _report(path, table, channels=WITHIN, epoch=EPOCH, **changes):
    """A report.json of tools/report_chime_fixed_words.py for the bound channels, with tested frames."""
    run = dict(frames=100, kept=60, kappa=0.6, cost_years=1.0, within_budget=True, not_tested=0, no_decision=0)
    report = dict(budget_years=5.0, source="dtv_stat", table_sha256=table["table_sha256"], epoch=epoch,
                  channels=[dict(channel=c, freq_id=FREQ_ID[c], word=table["channels"][str(c)]["word_q16"],
                                 run=dict(run), nights={}) for c in channels]
                  + [dict(channel=37, freq_id=491, word=76862, run=dict(run))],
                  control_at_bound_words=[])
    report.update(changes)
    path.write_text(json.dumps(report))
    return path


def _bind(exported, tmp_path, **changes):
    given = dict(bundle_dir=exported, words=TABLE, reviewer="D. Gormley", epoch=EPOCH,
                 control_word_q16=73989, output_dir=tmp_path / "bound")
    given.update(changes)
    return bind_fixed_words(**given)


def _profiles(bundle):
    return {row["physical_channel"]: row["fine_calibration"]
            for row in json.loads((bundle / "pilot_profiles.json").read_text())["profiles"]}


def test_bound_bundle_is_detect_only_by_default(exported, tmp_path, table):
    summary = _bind(exported, tmp_path)
    assert summary["bound_channels"] == list(WITHIN) and summary["qualified"] is False
    assert not validate_runtime_weight_bundle(bundle_dir=tmp_path / "bound").get("errors")
    rows = _profiles(tmp_path / "bound")
    for channel in WITHIN:
        row, word = rows[channel], table["channels"][str(channel)]["word_q16"]
        assert row["status"] == "calibrated" and row["cfar_multiplier_q16"] == word
        assert "power_limit_multiplier_q16" not in row
        provenance = row["provenance"]
        # no mask_qualification: Kotekan's DtvRfiMask does not mask with this bundle
        assert "mask_qualification" not in provenance
        assert provenance["fixed_word"] == dict(schema=FIXED_WORD_RECORD_SCHEMA, words_sha256=summary["words_sha256"],
                                                table_sha256=table["table_sha256"], word_q16=word, worst_case=False,
                                                over_budget_allowed=False)
        assert provenance["summed_inputs"] == 2048 and provenance["null_quantile"] is None
    control = rows[37]
    assert control["status"] == "control" and control["cfar_multiplier_q16"] == 73989


def test_qualify_writes_the_report_digest_and_the_reviewer(exported, tmp_path, table):
    report = _report(tmp_path / "report.json", table)
    summary = _bind(exported, tmp_path, qualify_report=report)
    assert summary["qualified"] is True
    rows = _profiles(tmp_path / "bound")
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    for channel in WITHIN:
        assert rows[channel]["provenance"]["mask_qualification"] == dict(test_report_sha256=digest,
                                                                         reviewer="D. Gormley")
    assert "mask_qualification" not in rows[37]["provenance"]


def _edit_run(c, **run):
    return lambda r: next(e for e in r["channels"] if e["channel"] == c)["run"].update(run)


@pytest.mark.parametrize("write, message", [
    (lambda path, table: path.write_bytes(b""), "is not the report.json"),
    (lambda path, table: path.write_text('{"run": "detect-only"}'), "is not the report.json"),
    # an unrelated words file, and the words of another table
    (lambda path, table: path.write_text(WORST.read_text()), "is not the report.json"),
    (lambda path, table: _report(path, table, table_sha256=json.loads(WORST.read_text())["table_sha256"]),
     "not the bound table"),
    (lambda path, table: _report(path, table, table_sha256=None), "not the bound table"),
    (lambda path, table: _report(path, table, channels=(14,)), "no result for channel 29"),
    (lambda path, table: _report(path, table, channels=(14, 29, 29)), "reports channel 29 twice"),
    (lambda path, table: path.write_text(json.dumps((lambda r: (_edit_run(29, kappa=None)(r), r)[1])(
        json.loads(_report(path, table).read_text())))), "no tested frame of channel 29"),
    (lambda path, table: path.write_text(json.dumps((lambda r: (r["channels"][1].update(word=WORD_29 + 1), r)[1])(
        json.loads(_report(path, table).read_text())))), f"at word {WORD_29 + 1}, not {WORD_29}"),
    # the same table and words on another receiver channel or epoch, and a report written without an epoch
    (lambda path, table: path.write_text(json.dumps((lambda r: (r["channels"][1].update(freq_id=615), r)[1])(
        json.loads(_report(path, table).read_text())))), "on freq_id 615, not the bundle's receiver channel 614"),
    (lambda path, table: _report(path, table, epoch="another epoch"), "is the report of epoch 'another epoch'"),
    (lambda path, table: _report(path, table, epoch=None), "names no epoch; write it with"),
    (lambda path, table: path.write_text(json.dumps((lambda r: (r.pop("epoch"), r)[1])(
        json.loads(_report(path, table).read_text())))), "names no epoch"),
])
def test_qualify_refuses_a_report_that_is_not_the_detect_only_report_of_the_bound_table(exported, tmp_path, table,
                                                                                       write, message):
    report = tmp_path / "report.json"
    write(report, table)
    with pytest.raises(ValueError, match=message):
        _bind(exported, tmp_path, qualify_report=report)
    assert not (tmp_path / "bound").exists()


def _row(c):
    return lambda t: t["channels"][str(c)]


@pytest.mark.parametrize("edit, digest, message", [
    (lambda t: t.update(schema="pilotproxy-fixed-word-v6"), True, "is not a pilotproxy-fixed-word-v10 table"),
    (lambda t: t.pop("receiver"), True, "table fields must be"),
    (lambda t: _row(29)(t).update(word_q16=99999), False, "table_sha256 does not match"),
    (lambda t: _row(29)(t).update(word_q16=99999), True, f"set word {WORD_29}, not 99999"),
    (lambda t: _row(29)(t).update(word_q16=float(WORD_29)), True, "must be an integer"),
    (lambda t: _row(29)(t).update(word_q16=str(WORD_29)), True, "must be an integer"),
    (lambda t: _row(29)(t).update(word_q16=True), True, "must be an integer"),
    (lambda t: t["channels"].update({"29": {"word_q16": WORD_29}}), True, "full record"),
    (lambda t: _row(29)(t).update(width_factor=1.0), True, "not the policy values"),
    (lambda t: _row(29)(t).update(kept_shelf_bound=1.0), True, "exceed their shelves"),
    (lambda t: t.update(inputs=4096), True, "4096 summed inputs"),
    (lambda t: t["receiver"].update(receiver_profile_id="chord_dtv_fengine"), True, "is for receiver"),
    (lambda t: _row(29)(t).update(mu_0=0.95), True, "the weights differ"),
    (lambda t: _row(29)(t).update(within_budget=False), True, "over budget"),
    (lambda t: _row(29)(t).update(within_budget=None), True, "no archive result"),
])
def test_bind_refuses_a_table_that_is_not_whole_unedited_or_for_this_bundle(exported, tmp_path, table, edit, digest,
                                                                            message):
    edited = json.loads(json.dumps(table))
    edit(edited)
    with pytest.raises(ValueError, match=message):
        _bind(exported, tmp_path, words=_write(tmp_path / "edited.json", edited, digest=digest))
    assert not (tmp_path / "bound").exists()


def test_worst_case_table_binds_only_when_asked_and_is_recorded(exported, tmp_path):
    with pytest.raises(ValueError, match="worst-case table"):
        _bind(exported, tmp_path, words=WORST)
    # the worst-case words keep no archive result, so they bind only when forced as well
    summary = _bind(exported, tmp_path, words=WORST, allow_worst_case=True, allow_over_budget=True)
    rows = _profiles(tmp_path / "bound")
    assert summary["worst_case"] is True
    assert all(rows[c]["provenance"]["fixed_word"]["worst_case"] for c in WITHIN)


def test_a_channel_over_budget_binds_only_when_forced(tmp_path):
    bundle = _export(tmp_path / "export", [OVER, 37])
    with pytest.raises(ValueError, match=f"channel {OVER}: over budget; the word keeps under 1/5"):
        _bind(bundle, tmp_path)
    summary = _bind(bundle, tmp_path, allow_over_budget=True)
    assert summary["over_budget_allowed"] == [OVER]
    assert _profiles(tmp_path / "bound")[OVER]["provenance"]["fixed_word"]["over_budget_allowed"] is True


def test_another_receivers_bundle_is_refused(tmp_path):
    bundle = _export(tmp_path / "chord", [32, 37], receiver="chord_dtv_fengine.json")
    with pytest.raises(ValueError, match="is for receiver chime_dtv_fengine"):
        _bind(bundle, tmp_path)


def test_a_bundle_without_the_control_is_refused(tmp_path):
    bundle = _export(tmp_path / "nocontrol", [32])
    with pytest.raises(ValueError, match="no control channel 37"):
        _bind(bundle, tmp_path)


def test_a_channel_missing_from_the_table_is_refused(exported, tmp_path, table):
    edited = json.loads(json.dumps(table))
    edited["channels"].pop("14")
    with pytest.raises(ValueError, match="channel 14 has no word"):
        _bind(exported, tmp_path, words=_write(tmp_path / "one.json", edited))


@pytest.mark.parametrize("change", [dict(reviewer=" "), dict(epoch=""), dict(control_word_q16=0),
                                    dict(control_word_q16=1 << 64)])
def test_invalid_arguments_are_refused(exported, tmp_path, change):
    with pytest.raises(ValueError):
        _bind(exported, tmp_path, **change)


def test_a_bundle_is_never_changed_in_place_or_bound_twice(exported, tmp_path):
    _bind(exported, tmp_path)
    with pytest.raises(ValueError, match="exists"):
        _bind(exported, tmp_path)
    with pytest.raises(ValueError, match="bind into an exported bundle"):
        _bind(tmp_path / "bound", tmp_path, output_dir=tmp_path / "again")


def _edited(bound, tmp_path, edit):
    copy = tmp_path / "edited"
    shutil.copytree(bound, copy)
    bundle = json.loads((copy / "pilot_profiles.json").read_text())
    row = next(r for r in bundle["profiles"] if r["physical_channel"] == 29)["fine_calibration"]
    edit(row)
    (copy / "pilot_profiles.json").write_text(json.dumps(bundle))
    _write_sha256sums(copy, FILES)
    return [e["message"] for e in validate_runtime_weight_bundle(bundle_dir=copy).get("errors", [])]


@pytest.mark.parametrize("edit, message", [
    (lambda r: r.update(cfar_multiplier_q16=99999), "must equal the block's cfar_multiplier_q16"),
    (lambda r: r.update(power_limit_multiplier_q16=99999), "takes no power_limit_multiplier_q16"),
    (lambda r: r["provenance"].update(null_quantile=0.99), "takes no null quantile"),
    (lambda r: r["provenance"]["fixed_word"].update(schema="other"), "must be one of"),
    (lambda r: r["provenance"]["fixed_word"].pop("table_sha256"), "fields must be"),
    (lambda r: r["provenance"]["fixed_word"].update(worst_case=1), "must be true or false"),
    (lambda r: r["provenance"].pop("fixed_word"), "calibrated null_quantile must be numeric"),
])
def test_validator_checks_the_fixed_word_record(exported, tmp_path, edit, message):
    _bind(exported, tmp_path)
    errors = _edited(tmp_path / "bound", tmp_path, edit)
    assert any(message in e for e in errors), errors


def test_validator_still_reads_a_binding_v2_record(exported, tmp_path):
    _bind(exported, tmp_path)

    def older(row):
        record = row["provenance"]["fixed_word"]
        row["provenance"]["fixed_word"] = dict(schema="pilotproxy-fixed-word-binding-v2",
                                               words_sha256=record["words_sha256"], word_q16=record["word_q16"])
    assert _edited(tmp_path / "bound", tmp_path, older) == []


# ---- the two commands through cli.main, as an operator runs them

def _cli(*argv):
    from pilotproxy import cli

    assert cli.main([str(a) for a in argv]) == 0


def test_cli_fixed_words_writes_the_committed_tables(tmp_path, capsys):
    words, worst = tmp_path / "words.json", tmp_path / "worst.json"
    _cli("fixed-words", "--inputs-dir", TABLE.parent, "--summed-inputs", 2048, "--output", words)
    assert json.loads(words.read_text()) == json.loads(TABLE.read_text())
    out = capsys.readouterr().out
    assert f"channel 29: word {WORD_29} " in out and "channel 15: " in out and "over budget" in out
    _cli("fixed-words", "--inputs-dir", TABLE.parent, "--summed-inputs", 2048, "--worst-case", "--output", worst)
    assert json.loads(worst.read_text()) == json.loads(WORST.read_text())
    # another input count gives other words; an existing table is never written over
    other = tmp_path / "other.json"
    _cli("fixed-words", "--inputs-dir", TABLE.parent, "--summed-inputs", 1024, "--output", other)
    assert json.loads(other.read_text())["inputs"] == 1024
    assert json.loads(other.read_text())["channels"]["29"]["word_q16"] != WORD_29
    before = words.read_bytes()
    with pytest.raises(SystemExit, match="^FAIL: .*never overwritten"):
        _cli("fixed-words", "--inputs-dir", TABLE.parent, "--summed-inputs", 1024, "--output", words)
    assert words.read_bytes() == before


def test_cli_fixed_word_commands_refuse_with_a_fail_line_not_a_traceback(exported, tmp_path):
    # the binder's refusal, as bind-pathfinder-words gives it: SystemExit("FAIL: ..."), exit status 1, no traceback
    with pytest.raises(SystemExit, match="^FAIL: .*worst-case table"):
        _cli("bind-fixed-words", "--bundle-dir", exported, "--words", WORST, "--reviewer", "D. Gormley",
             "--epoch", "test epoch", "--control-word-q16", 73989, "--output-dir", tmp_path / "worst")
    assert not (tmp_path / "worst").exists()
    with pytest.raises(SystemExit, match="^FAIL: inputs must be a positive integer"):
        _cli("fixed-words", "--inputs-dir", TABLE.parent, "--summed-inputs", 0, "--output", tmp_path / "w.json")
    assert not (tmp_path / "w.json").exists()


def test_cli_bind_fixed_words_binds_the_words_and_passes_every_option(exported, tmp_path, table, capsys):
    base = ["bind-fixed-words", "--bundle-dir", exported, "--reviewer", "D. Gormley", "--epoch", "test epoch",
            "--control-word-q16", 73989]
    _cli(*base, "--words", TABLE, "--output-dir", tmp_path / "bound")
    summary = json.loads(capsys.readouterr().out)
    assert summary["bound_channels"] == list(WITHIN) and summary["qualified"] is False
    assert summary["words_sha256"] == hashlib.sha256(TABLE.read_bytes()).hexdigest()
    assert not validate_runtime_weight_bundle(bundle_dir=tmp_path / "bound").get("errors")
    rows = _profiles(tmp_path / "bound")
    assert {c: rows[c]["cfar_multiplier_q16"] for c in WITHIN} == {c: table["channels"][str(c)]["word_q16"]
                                                                  for c in WITHIN}
    assert rows[37]["status"] == "control" and rows[37]["cfar_multiplier_q16"] == 73989
    assert all("mask_qualification" not in rows[c]["provenance"] for c in WITHIN)

    report = _report(tmp_path / "report.json", table, epoch="test epoch")
    _cli(*base, "--words", TABLE, "--output-dir", tmp_path / "qualified", "--qualify", report)
    assert json.loads(capsys.readouterr().out)["qualified"] is True
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    rows = _profiles(tmp_path / "qualified")
    assert all(rows[c]["provenance"]["mask_qualification"] == dict(test_report_sha256=digest, reviewer="D. Gormley")
               for c in WITHIN)

    # the worst-case table needs both flags; each one reaches the binder
    with pytest.raises(SystemExit, match="^FAIL: .*worst-case table"):
        _cli(*base, "--words", WORST, "--output-dir", tmp_path / "worst", "--allow-over-budget")
    with pytest.raises(SystemExit, match="^FAIL: .*no archive result"):
        _cli(*base, "--words", WORST, "--output-dir", tmp_path / "worst", "--allow-worst-case")
    _cli(*base, "--words", WORST, "--output-dir", tmp_path / "worst", "--allow-worst-case", "--allow-over-budget")
    summary = json.loads(capsys.readouterr().out)
    assert summary["worst_case"] is True and summary["over_budget_allowed"] == list(WITHIN)
    rows = _profiles(tmp_path / "worst")
    worst = json.loads(WORST.read_text())["channels"]
    assert {c: rows[c]["cfar_multiplier_q16"] for c in WITHIN} == {c: worst[str(c)]["word_q16"] for c in WITHIN}
