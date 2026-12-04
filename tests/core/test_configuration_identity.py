# coding=utf-8
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pilot_proxy.detector_contract import (
    REVISION_2_FIELDS,
    WEIGHT_COORDINATE_POST_NYQUIST_ZONE,
    WEIGHT_COORDINATE_RAW_INPUT,
    build_detector_contract,
    validate_detector_contract,
)
from pilot_proxy.detector_weights import DetectorWeightBank
from pilot_proxy.integration.defaults import DEFAULT_DETECTOR_CORE_PROFILE
from pilot_proxy.integration.detector_core import load_detector_core_profile
from pilot_proxy.integration.receiver_profile import load_receiver_profile
from pilot_proxy.integration.schemas import (
    DETECTOR_CORE_ID_PILOT_PROXY_CUDA_LOCAL_REFERENCE_POWER_RATIO,
)
from pilot_proxy.integration.stream_layout import load_stream_map

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
CORE_ID = "pilotproxy_cuda_local_reference_power_ratio"


def test_canonical_detector_core_identity_and_filename() -> None:
    old = CONFIGS / "detector_core" / (
        "pilotproxy_cuda_" + "fstat_v1.json"
    )
    new = (
        CONFIGS
        / "detector_core"
        / "pilotproxy_cuda_local_reference_power_ratio.json"
    )
    assert not old.exists()
    assert new.is_file()
    assert DEFAULT_DETECTOR_CORE_PROFILE.resolve() == new.resolve()
    core = load_detector_core_profile(new)
    assert core.detector_core_id == CORE_ID
    assert (
        DETECTOR_CORE_ID_PILOT_PROXY_CUDA_LOCAL_REFERENCE_POWER_RATIO
        == CORE_ID
    )
    contract = core.to_dict()["kernel_contract"]
    assert not any("coarse" in key or "excess" in key for key in contract)


def _contract() -> dict:
    return build_detector_contract(
        detector_window_samples=128,
        skipped_guard_bins=1,
        reference_offset_bins=2,
        num_weight_terms=3,
        weight_coordinate_system=WEIGHT_COORDINATE_POST_NYQUIST_ZONE,
    )


def test_detector_contract_revision_three_has_no_coarse_ratio() -> None:
    contract = _contract()
    assert contract["schema_version"] == "pilotproxy_detector_contract_v3"
    assert not set(REVISION_2_FIELDS) & set(contract)
    assert validate_detector_contract(contract) == 3
    for field, value in REVISION_2_FIELDS.items():
        with pytest.raises(ValueError, match="unknown fields"):
            validate_detector_contract({**contract, field: value})


def test_revision_two_contract_of_a_shipped_bundle_is_accepted() -> None:
    contract = {**_contract(), **REVISION_2_FIELDS,
                "schema_version": "pilotproxy_detector_contract_v2"}
    assert validate_detector_contract(contract) == 2
    with pytest.raises(ValueError, match="missing required fields"):
        validate_detector_contract(
            {k: v for k, v in contract.items() if k != "mask_rule"})
    with pytest.raises(ValueError, match="revision-2 detector contract combine_mode"):
        validate_detector_contract({**contract, "combine_mode": "per_row"})
    with pytest.raises(ValueError, match="schema_version"):
        validate_detector_contract({**contract, "schema_version": "pilotproxy_detector_contract_v1"})


def test_detector_contract_rejects_time_reversal_for_raw_input_weights() -> None:
    contract = build_detector_contract(
        detector_window_samples=128,
        skipped_guard_bins=1,
        reference_offset_bins=2,
        num_weight_terms=3,
        weight_coordinate_system=WEIGHT_COORDINATE_RAW_INPUT,
        time_reverse_detector_windows_before_kernel=False,
    )
    contract["input_preprocessing"][
        "time_reverse_detector_windows_before_kernel"
    ] = True

    with pytest.raises(ValueError, match="raw input-coordinate weights"):
        validate_detector_contract(contract)


def test_receiver_and_stream_map_ids_are_chronology_free() -> None:
    profile_ids = {
        "reference_800mhz_pfb.json": "reference_800mhz_pfb",
        "chime_dtv_fengine.json": "chime_dtv_fengine",
        "chord_dtv_fengine.json": "chord_dtv_fengine",
        "chord_pathfinder_dtv_fengine.json": "chord_pathfinder_dtv_fengine",
    }
    for filename, expected in profile_ids.items():
        profile = load_receiver_profile(CONFIGS / "receiver_profiles" / filename)
        assert profile.receiver_profile_id == expected
        assert profile.compatible_detector_core_id == CORE_ID

    stream_ids = {
        "chime_feed_pol_example.json": "chime_dtv_fengine",
        "chord_dish_pol_example.json": "chord_dtv_fengine",
        "chord_pathfinder_dish_pol_example.json": (
            "chord_pathfinder_dtv_fengine"
        ),
    }
    for filename, expected in stream_ids.items():
        stream_map = load_stream_map(CONFIGS / "stream_maps" / filename)
        assert stream_map.receiver_profile_id == expected


def test_active_weight_headers_and_manifests_use_canonical_ids() -> None:
    expected = {
        "chime_dtv_weights_k128.bin": "chime_dtv_fengine",
        "chord_dtv_weights_k64.bin": "chord_dtv_fengine",
    }
    for filename, profile_id in expected.items():
        path = ROOT / "weights" / filename
        bank = DetectorWeightBank(explicit_path=path)
        assert bank.header.profile_name == profile_id
        manifest = json.loads(
            path.with_suffix(path.suffix + ".manifest.json").read_text(
                encoding="utf-8"
            )
        )
        assert manifest["receiver_profile"]["receiver_profile_id"] == profile_id
        assert (
            manifest["receiver_profile"]["detector_adapter"]
            ["compatible_detector_core_id"]
            == CORE_ID
        )
        assert all(
            row["reference_selection_method"]
            == "adaptive_circular_reference_placement"
            for row in manifest["target_reference_layout"]
        )
