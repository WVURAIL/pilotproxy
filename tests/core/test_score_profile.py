"""Tests of the fine score profiles, covering the exact boundaries, the profile guard and the strict reader."""

import numpy as np
import pytest

from pilot_proxy import score_profile as rc
from pilot_proxy.fine_decision import fine_keep_v3, fine_required_multiplier_q16, fine_stat_v3


def profile(name="CH29"):
    return {
        "schema_version": rc.PROFILE_SCHEMA,
        "profile_id": name,
        "decision_version": "fine_decision_v3",
        "score_encoding": rc.SCORE_ENCODING,
        "support_rule": rc.SUPPORT_RULE,
        "receiver_profile_sha256": "a" * 64,
        "weights_sha256": "b" * 64,
        "producer_sha256": "c" * 64,
        "packing_contract_sha256": "d" * 64,
        "input_state_contract_sha256": "1" * 64,
        "input_population_id": "pathfinder-fixed128",
        "physical_channel": 29,
        "num_input_streams": 128,
        "detector_window_samples": 64,
        "windows_per_stream": 128,
        "frame_size_samples": 8192,
        "fine_bins": 256,
    }


def test_required_boundary_matches_actual_integer_runtime():
    power = np.ones((3, 256), np.uint64)
    power[0, 100] = 7
    required = fine_required_multiplier_q16(power).multiplier_q16
    assert required == 7 * 65536
    stat = fine_stat_v3(power)
    assert fine_keep_v3(stat.n_peak, stat.d_rho, required) == 1
    assert fine_keep_v3(stat.n_peak, stat.d_rho, required - 1) == 0


def test_profile_guard_and_geometry_refusal():
    p = profile()
    assert rc.validate_score_profile(p) == 128
    p["frame_size_samples"] = 16384
    with pytest.raises(ValueError, match="Frame size"):
        rc.validate_score_profile(p)


@pytest.mark.parametrize("field,value", [
    ("anchor_bin", 100), ("designated_half_width", 2), ("cfar_rank", 63), ("bulk_mask_words_hex", ["0x0"] * 4),
])
def test_profile_refuses_search_geometry(field, value):
    p = profile()
    p[field] = value
    with pytest.raises(ValueError, match="no search geometry"):
        rc.validate_score_profile(p)


@pytest.mark.parametrize("version", ["fine_decision_v1", "fine_decision_v2", None])
def test_profile_refuses_other_decision_versions(version):
    p = profile()
    p["decision_version"] = version
    with pytest.raises(ValueError, match="decision version"):
        rc.validate_score_profile(p)


@pytest.mark.parametrize("value", [None, "", "not-a-digest"])
def test_missing_or_malformed_input_state_contract_refused(value):
    p = profile()
    p["input_state_contract_sha256"] = value
    with pytest.raises(ValueError, match="input_state_contract_sha256"):
        rc.validate_score_profile(p)


def test_json_duplicate_keys_and_nonfinite_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"a":1,"a":2}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        rc._read(path)
    path.write_text('{"a":NaN}')
    with pytest.raises(ValueError, match="Nonfinite JSON"):
        rc._read(path)
