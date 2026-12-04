"""Binding fixed words into a runtime bundle that Kotekan masks with, and the validator's fixed-word record."""
import json
import shutil
from pathlib import Path

import pytest

from pilot_proxy.fixed_word import SCHEMA as WORDS_SCHEMA
from pilot_proxy.fixed_word_bundle import bind_fixed_words
from pilot_proxy.runtime_bundle import (
    _write_sha256sums,
    export_runtime_weight_bundle,
    validate_runtime_weight_bundle,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
FILES = ("detector_contract.json", "pilot_profiles.json", "weights.bin", "weights.manifest.json")
WORDS = {32: 78840, 19: 77267}


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("export") / "bundle"
    export_runtime_weight_bundle(
        receiver_profile_path=CONFIGS / "receiver_profiles" / "chime_dtv_fengine.json",
        detector_core_profile_path=CONFIGS / "detector_core" / "pilotproxy_cuda_local_reference_power_ratio.json",
        physical_channels=[19, 32, 37], weight_coordinate_system="post_nyquist_zone_normalization", output_dir=out)
    return out


def _table(path, *, words=WORDS):
    table = dict(schema=WORDS_SCHEMA, inputs=2048, channels={str(c): dict(word_q16=w) for c, w in words.items()})
    path.write_text(json.dumps(table))
    return path


def _bind(exported, tmp_path, **changes):
    given = dict(bundle_dir=exported, words=_table(tmp_path / "words.json"), reviewer="D. Gormley",
                 epoch="pooled era", control_word_q16=73989, output_dir=tmp_path / "bound")
    given.update(changes)
    return bind_fixed_words(**given)


def _profiles(bundle):
    return {row["physical_channel"]: row["fine_calibration"]
            for row in json.loads((bundle / "pilot_profiles.json").read_text())["profiles"]}


def test_bound_bundle_validates_and_carries_what_kotekan_reads(exported, tmp_path):
    summary = _bind(exported, tmp_path)
    assert summary["bound_channels"] == [19, 32] and summary["control_word_q16"] == 73989
    assert not validate_runtime_weight_bundle(bundle_dir=tmp_path / "bound").get("errors")
    rows = _profiles(tmp_path / "bound")
    for channel, word in WORDS.items():
        row = rows[channel]
        assert row["status"] == "calibrated" and row["decision_version"] == "fine_decision_v3"
        assert row["cfar_multiplier_q16"] == word and "power_limit_multiplier_q16" not in row
        provenance = row["provenance"]
        # DtvRfiMask masks only when each calibrated channel has a 64-hex digest and a reviewer
        assert provenance["mask_qualification"] == dict(test_report_sha256=summary["words_sha256"],
                                                        reviewer="D. Gormley")
        assert provenance["fixed_word"]["word_q16"] == word and provenance["null_quantile"] is None
        assert provenance["summed_inputs"] == 2048
    control = rows[37]
    assert control["status"] == "control" and control["cfar_multiplier_q16"] == 73989
    assert "mask_qualification" not in control["provenance"]


def test_a_table_that_is_not_a_fixed_word_table_is_refused(exported, tmp_path):
    other = tmp_path / "other.json"
    other.write_text(json.dumps(dict(schema="pilotproxy-fixed-word-outcome-v2", channels={})))
    with pytest.raises(ValueError, match="not a fixed-word table"):
        _bind(exported, tmp_path, words=other)


def test_a_channel_missing_from_the_table_is_refused(exported, tmp_path):
    with pytest.raises(ValueError, match="channel 19 has no word"):
        _bind(exported, tmp_path, words=_table(tmp_path / "one.json", words={32: 78840}))
    assert not (tmp_path / "bound").exists()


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
    row = next(r for r in bundle["profiles"] if r["physical_channel"] == 32)["fine_calibration"]
    edit(row)
    (copy / "pilot_profiles.json").write_text(json.dumps(bundle))
    _write_sha256sums(copy, FILES)
    return [e["message"] for e in validate_runtime_weight_bundle(bundle_dir=copy).get("errors", [])]


@pytest.mark.parametrize("edit, message", [
    (lambda r: r.update(cfar_multiplier_q16=99999), "must equal the block's cfar_multiplier_q16"),
    (lambda r: r.update(power_limit_multiplier_q16=99999), "takes no power_limit_multiplier_q16"),
    (lambda r: r["provenance"].update(null_quantile=0.99), "takes no null quantile"),
    (lambda r: r["provenance"]["fixed_word"].update(schema="other"), "must be 'pilotproxy-fixed-word-binding-v2'"),
    (lambda r: r["provenance"]["fixed_word"].pop("words_sha256"), "fields must be"),
    (lambda r: r["provenance"].pop("fixed_word"), "calibrated null_quantile must be numeric"),
])
def test_validator_checks_the_fixed_word_record(exported, tmp_path, edit, message):
    _bind(exported, tmp_path)
    errors = _edited(tmp_path / "bound", tmp_path, edit)
    assert any(message in e for e in errors), errors
