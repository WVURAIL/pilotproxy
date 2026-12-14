# coding=utf-8
"""Receiver-neutral detector contracts shared by products and runtime bundles."""

from __future__ import annotations

import hashlib
import operator
from collections.abc import Mapping
from typing import Any

import numpy as np

from pilot_proxy.detector_constants import (
    LOCKED_INPUT_FORMAT,
    LOCKED_NUM_WEIGHT_TERMS,
    LOCKED_POWER_ACCUMULATOR,
    LOCKED_REFERENCE_OFFSET_BINS,
    LOCKED_SAMPLE_BITS_PER_COMPONENT,
    LOCKED_SKIPPED_GUARD_BINS,
    POWER_SUM_ACCUMULATOR_BITS as LOCKED_POWER_ACCUMULATOR_BITS,
    SUPPORTED_DETECTOR_WINDOW_SAMPLES,
)
from pilot_proxy.json_utils import json_dumps_strict
from pilot_proxy.schema_identity import schema_token

DETECTOR_CONTRACT_SCHEMA_NAME = "pilotproxy_detector_contract"
# Revision 3 (kernel core 5.0.0) drops the coarse power ratio and its
# positive-excess mask, which no decision uses. Revision 2 bundles, such as
# the Pathfinder bundles shipped with Kotekan, carry them with the fixed
# values in REVISION_2_FIELDS and are still accepted.
DETECTOR_CONTRACT_SCHEMA_REVISION = 3
DETECTOR_CONTRACT_SCHEMA_TOKEN = schema_token(
    DETECTOR_CONTRACT_SCHEMA_NAME,
    DETECTOR_CONTRACT_SCHEMA_REVISION,
)
DETECTOR_CONTRACT_V2_SCHEMA_TOKEN = schema_token(DETECTOR_CONTRACT_SCHEMA_NAME, 2)
CHIME_RUN_CONFIG_SCHEMA_NAME = "pilotproxy_chime_run_config"
CHIME_RUN_CONFIG_SCHEMA_REVISION = 1
CHIME_RUN_CONFIG_SCHEMA_TOKEN = schema_token(
    CHIME_RUN_CONFIG_SCHEMA_NAME, CHIME_RUN_CONFIG_SCHEMA_REVISION
)
CHIME_STATS_SCHEMA_NAME = "pilotproxy_chime_stats"
CHIME_STATS_SCHEMA_REVISION = 1
CHIME_STATS_SCHEMA_TOKEN = schema_token(
    CHIME_STATS_SCHEMA_NAME, CHIME_STATS_SCHEMA_REVISION
)
UINT64_MAX = (1 << 64) - 1
# The fields a revision-2 contract carries in addition to revision 3, with the
# only values that release wrote.
REVISION_2_FIELDS: dict[str, Any] = {
    "coarse_power_ratio_definition": (
        "R_coarse = 2 * sum_f S_target[f] / (sum_f S_ref_lower[f] + "
        "sum_f S_ref_upper[f]); S = fxfft256_v1 fine powers"
    ),
    "all_rows_coarse_power_ratio_definition": (
        "R_coarse = 2 * sum(sum_f S_target[f]) / "
        "(sum(sum_f S_ref_lower[f]) + sum(sum_f S_ref_upper[f])); "
        "S = fxfft256_v1 fine powers"
    ),
    "combine_mode": "all_rows_summed_before_ratio",
    "mask_source": "normalized_positive_excess_decision",
    "valid_rule": "p_ref_sum != 0",
    "mask_rule": (
        "valid && (p_target * reference_norm_sum_sq > target_norm_sq * p_ref_sum)"
    ),
    "equivalent_mask_rule": (
        "R_coarse > R_null; R_null = 2*target_norm_sq/reference_norm_sum_sq"
    ),
    "per_frequency_threshold": False,
    "threshold_mode": "none",
}
# Detector-coordinate weights expect input already put upright for its Nyquist
# zone, which for a mirrored, even-zone channel means time-reversed windows.
WEIGHT_COORDINATE_POST_NYQUIST_ZONE = "post_nyquist_zone_normalization"
WEIGHT_COORDINATE_RAW_INPUT = "raw_input_frequency_coordinate"
INPUT_COORDINATE_POST_NYQUIST_ZONE_NORMALIZED = "post_nyquist_zone_normalized"
INPUT_COORDINATE_RAW_INPUT = "raw_input_frequency_coordinate"
VALID_WEIGHT_COORDINATE_SYSTEMS = frozenset(
    {
        WEIGHT_COORDINATE_POST_NYQUIST_ZONE,
        WEIGHT_COORDINATE_RAW_INPUT,
    }
)
VALID_INPUT_COORDINATE_SYSTEMS = frozenset(
    {
        INPUT_COORDINATE_POST_NYQUIST_ZONE_NORMALIZED,
        INPUT_COORDINATE_RAW_INPUT,
    }
)
# Earlier releases wrote these names, and older callers still pass them. They
# are read as the current names and are never written.
OLD_WEIGHT_COORDINATE_NAMES = {
    "post_spectral_sense_normalization": WEIGHT_COORDINATE_POST_NYQUIST_ZONE,
}
OLD_INPUT_COORDINATE_NAMES = {
    "post_spectral_sense_normalized": INPUT_COORDINATE_POST_NYQUIST_ZONE_NORMALIZED,
}
_DETECTOR_CONTRACT_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "detector_window_samples",
        "skipped_guard_bins",
        "reference_offset_bins",
        "num_weight_terms",
        "sample_bits_per_component",
        "input_format",
        "power_accumulator",
        "power_accumulator_bits",
        "weight_coordinate_system",
        "input_coordinate_system",
        "input_preprocessing",
    }
)
_DETECTOR_CONTRACT_OPTIONAL_FIELDS = frozenset({"reference_placement_summary"})
def normalize_weight_coordinate_system(value: object) -> str:
    """Return a validated public weight-coordinate-system string."""
    normalized = str(value).strip()
    normalized = OLD_WEIGHT_COORDINATE_NAMES.get(normalized, normalized)
    if normalized not in VALID_WEIGHT_COORDINATE_SYSTEMS:
        raise ValueError(
            "weight_coordinate_system must be one of "
            f"{sorted(VALID_WEIGHT_COORDINATE_SYSTEMS)}; got {value!r}."
        )
    return normalized


def normalize_input_coordinate_system(value: object) -> str:
    """Return a validated public input-coordinate-system string."""
    normalized = str(value).strip()
    normalized = OLD_INPUT_COORDINATE_NAMES.get(normalized, normalized)
    if normalized not in VALID_INPUT_COORDINATE_SYSTEMS:
        raise ValueError(
            "input_coordinate_system must be one of "
            f"{sorted(VALID_INPUT_COORDINATE_SYSTEMS)}; got {value!r}."
        )
    return normalized


def input_coordinate_system_for_weight_coordinate(
    weight_coordinate_system: object,
) -> str:
    """Return the input coordinate needed by the selected weights."""
    normalized = normalize_weight_coordinate_system(weight_coordinate_system)
    if normalized == WEIGHT_COORDINATE_RAW_INPUT:
        return INPUT_COORDINATE_RAW_INPUT
    return INPUT_COORDINATE_POST_NYQUIST_ZONE_NORMALIZED


def _contract_int(contract: Mapping[str, Any], field: str) -> int:
    value = contract[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"detector contract {field} must be an integer.")
    return value


def _exact_uint64(value: object, *, field: str, positive: bool = False) -> int:
    """Validate exact detector norm integers without coercion."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{field} must be an integer, not a boolean.")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{field} must be an integer.") from exc
    minimum = 1 if positive else 0
    if not minimum <= result <= UINT64_MAX:
        interval = "[1, 2**64 - 1]" if positive else "[0, 2**64 - 1]"
        raise ValueError(f"{field} must be in {interval}.")
    return result


def validate_detector_contract(contract: Mapping[str, Any]) -> int:
    """Validate a revision-3 or revision-2 detector contract and return its revision.

    A revision-2 contract must carry the fields of REVISION_2_FIELDS with
    exactly the values that release wrote. Every other field is checked as for
    revision 3.
    """
    keys = {str(key) for key in contract}
    revisions = {DETECTOR_CONTRACT_SCHEMA_TOKEN: 3, DETECTOR_CONTRACT_V2_SCHEMA_TOKEN: 2}
    if contract.get("schema_version") not in revisions:
        raise ValueError(
            "detector contract schema_version must be "
            f"{DETECTOR_CONTRACT_SCHEMA_TOKEN!r} or {DETECTOR_CONTRACT_V2_SCHEMA_TOKEN!r}; "
            f"got {contract.get('schema_version')!r}."
        )
    revision = revisions[contract["schema_version"]]
    required = _DETECTOR_CONTRACT_REQUIRED_FIELDS | (
        frozenset(REVISION_2_FIELDS) if revision == 2 else frozenset()
    )
    missing = sorted(required - keys)
    unknown = sorted(keys - required - _DETECTOR_CONTRACT_OPTIONAL_FIELDS)
    if missing:
        raise ValueError(f"detector contract is missing required fields: {missing}")
    if unknown:
        raise ValueError(f"detector contract contains unknown fields: {unknown}")
    if revision == 2:
        for field, expected in REVISION_2_FIELDS.items():
            if contract[field] != expected or type(contract[field]) is not type(expected):
                raise ValueError(
                    f"revision-2 detector contract {field} must be {expected!r}; "
                    f"got {contract[field]!r}."
                )
    detector_window = _contract_int(contract, "detector_window_samples")
    if detector_window not in SUPPORTED_DETECTOR_WINDOW_SAMPLES:
        raise ValueError(
            "detector contract detector_window_samples must be one of "
            f"{sorted(SUPPORTED_DETECTOR_WINDOW_SAMPLES)}."
        )
    locked_values = {
        "skipped_guard_bins": LOCKED_SKIPPED_GUARD_BINS,
        "reference_offset_bins": LOCKED_REFERENCE_OFFSET_BINS,
        "num_weight_terms": LOCKED_NUM_WEIGHT_TERMS,
        "sample_bits_per_component": LOCKED_SAMPLE_BITS_PER_COMPONENT,
        "power_accumulator_bits": LOCKED_POWER_ACCUMULATOR_BITS,
    }
    for field, expected in locked_values.items():
        actual = _contract_int(contract, field)
        if actual != expected:
            raise ValueError(
                f"detector contract {field} must be {expected}; got {actual}."
            )
    fixed_values = {
        "input_format": LOCKED_INPUT_FORMAT,
        "power_accumulator": LOCKED_POWER_ACCUMULATOR,
    }
    for field, expected in fixed_values.items():
        if contract[field] != expected:
            raise ValueError(
                f"detector contract {field} must be {expected!r}; "
                f"got {contract[field]!r}."
            )
    coordinate = normalize_weight_coordinate_system(
        contract["weight_coordinate_system"]
    )
    expected_input_coordinate = input_coordinate_system_for_weight_coordinate(
        coordinate
    )
    if (
        normalize_input_coordinate_system(contract["input_coordinate_system"])
        != expected_input_coordinate
    ):
        raise ValueError(
            "detector contract input_coordinate_system does not match its "
            f"weight coordinate: {contract['input_coordinate_system']!r} != "
            f"{expected_input_coordinate!r}."
        )
    preprocessing = contract["input_preprocessing"]
    if not isinstance(preprocessing, Mapping) or set(preprocessing) != {
        "time_reverse_detector_windows_before_kernel"
    }:
        raise ValueError(
            "detector contract input_preprocessing must contain exactly "
            "time_reverse_detector_windows_before_kernel."
        )
    time_reverse = preprocessing["time_reverse_detector_windows_before_kernel"]
    if not isinstance(time_reverse, bool):
        raise ValueError(
            "detector contract time_reverse_detector_windows_before_kernel "
            "must be boolean."
        )
    if coordinate == WEIGHT_COORDINATE_RAW_INPUT and time_reverse:
        raise ValueError(
            "detector contract raw input-coordinate weights must not request "
            "detector-window time reversal before the kernel."
        )
    return revision


def weight_term_norms_sq(
    packed_weights: "np.ndarray",
    *,
    bits_per_component: int = 4,
) -> tuple[int, int, int]:
    """Return exact integer squared norms (target, ref_lower, ref_upper).

    ``packed_weights`` is the locked ``(3, K)`` packed complex weight array
    (real in the high nibble, imaginary in the low nibble for 4-bit
    components). The components are integers, so the squared norms are exact
    and are returned as Python ints.
    """
    bits = int(bits_per_component)
    if bits not in (4, 8):
        raise ValueError(f"Unsupported component bit depth: {bits}. Expected 4 or 8.")
    w = np.asarray(packed_weights)
    if w.ndim != 2 or w.shape[0] != 3:
        raise ValueError(
            f"packed_weights must have shape (3, K); got {tuple(w.shape)}."
        )
    if w.dtype.kind not in "iu":
        raise ValueError(f"packed_weights must be integers; got {w.dtype}.")
    p = w.astype(np.int32, copy=False)
    mask = (1 << bits) - 1
    sign_bit = 1 << (bits - 1)
    # both components sign-extended from their own bits, so an unsigned view of the bytes gives the same norms
    real_raw = (p >> bits) & mask
    real = np.where(real_raw & sign_bit, real_raw - (1 << bits), real_raw)
    imag_raw = p & mask
    imag = np.where(imag_raw & sign_bit, imag_raw - (1 << bits), imag_raw)
    norms = (real.astype(np.int64) ** 2 + imag.astype(np.int64) ** 2).sum(axis=1)
    return int(norms[0]), int(norms[1]), int(norms[2])


def null_power_ratio_from_weight_norms(target_norm_sq: int, reference_norm_sum_sq: int) -> float:
    """Return the flat-noise ratio implied by the quantized weight norms.

    The value is 2*target_norm_sq/reference_norm_sum_sq, the ratio of the
    expected powers. The expectation E[F] of the power ratio itself is a
    different quantity.
    """
    target_norm = _exact_uint64(
        target_norm_sq,
        field="target_norm_sq",
        positive=True,
    )
    reference_norm = _exact_uint64(
        reference_norm_sum_sq,
        field="reference_norm_sum_sq",
        positive=True,
    )
    return 2.0 * target_norm / reference_norm


def build_detector_contract(
    *,
    detector_window_samples: int,
    skipped_guard_bins: int,
    reference_offset_bins: int,
    num_weight_terms: int,
    sample_bits_per_component: int = 4,
    input_format: str = "complex_int4_packed_int8",
    power_accumulator: str = "uint64",
    power_accumulator_bits: int = 64,
    weight_coordinate_system: str,
    input_coordinate_system: str | None = None,
    time_reverse_detector_windows_before_kernel: bool = True,
    reference_placement_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the public receiver-neutral contract of a runtime bundle."""
    weight_coordinate = normalize_weight_coordinate_system(weight_coordinate_system)
    input_coordinate = (
        input_coordinate_system_for_weight_coordinate(weight_coordinate)
        if input_coordinate_system is None
        else normalize_input_coordinate_system(input_coordinate_system)
    )
    contract: dict[str, Any] = {
        "schema_version": DETECTOR_CONTRACT_SCHEMA_TOKEN,
        "detector_window_samples": int(detector_window_samples),
        "skipped_guard_bins": int(skipped_guard_bins),
        "reference_offset_bins": int(reference_offset_bins),
        "num_weight_terms": int(num_weight_terms),
        "sample_bits_per_component": int(sample_bits_per_component),
        "input_format": str(input_format),
        "power_accumulator": str(power_accumulator),
        "power_accumulator_bits": int(power_accumulator_bits),
        "weight_coordinate_system": weight_coordinate,
        "input_coordinate_system": input_coordinate,
        "input_preprocessing": {
            "time_reverse_detector_windows_before_kernel": bool(
                time_reverse_detector_windows_before_kernel
            ),
        },
    }
    if reference_placement_summary is not None:
        contract["reference_placement_summary"] = reference_placement_summary
    validate_detector_contract(contract)
    return contract


def detector_contract_sha256(contract: dict[str, Any]) -> str:
    """Return the stable SHA256 for a detector-contract JSON object."""
    payload = json_dumps_strict(
        contract,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "DETECTOR_CONTRACT_SCHEMA_NAME",
    "DETECTOR_CONTRACT_SCHEMA_REVISION",
    "DETECTOR_CONTRACT_SCHEMA_TOKEN",
    "DETECTOR_CONTRACT_V2_SCHEMA_TOKEN",
    "CHIME_RUN_CONFIG_SCHEMA_NAME",
    "CHIME_RUN_CONFIG_SCHEMA_REVISION",
    "CHIME_RUN_CONFIG_SCHEMA_TOKEN",
    "CHIME_STATS_SCHEMA_NAME",
    "CHIME_STATS_SCHEMA_REVISION",
    "CHIME_STATS_SCHEMA_TOKEN",
    "INPUT_COORDINATE_POST_NYQUIST_ZONE_NORMALIZED",
    "INPUT_COORDINATE_RAW_INPUT",
    "OLD_INPUT_COORDINATE_NAMES",
    "OLD_WEIGHT_COORDINATE_NAMES",
    "REVISION_2_FIELDS",
    "VALID_INPUT_COORDINATE_SYSTEMS",
    "VALID_WEIGHT_COORDINATE_SYSTEMS",
    "WEIGHT_COORDINATE_POST_NYQUIST_ZONE",
    "WEIGHT_COORDINATE_RAW_INPUT",
    "build_detector_contract",
    "detector_contract_sha256",
    "input_coordinate_system_for_weight_coordinate",
    "normalize_input_coordinate_system",
    "normalize_weight_coordinate_system",
    "null_power_ratio_from_weight_norms",
    "validate_detector_contract",
    "weight_term_norms_sq",
]
