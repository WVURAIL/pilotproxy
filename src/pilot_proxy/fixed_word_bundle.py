# coding=utf-8
"""Bind the fixed words of a fixed-word outcome report into a runtime bundle that Kotekan can mask with.

This replaces calibrate-bundle, test-bundle and qualify-bundle for a telescope with a tolerance. The input
is a bundle as export-runtime-weight-bundle writes it, every channel pending, holding exactly the channels to
mask and the control. Each channel takes the fixed word of the report, which must read "passes" (both
tests) and be within the observing budget. The report is the test that qualifies the channel, so its digest goes into the ``mask_qualification``
record that Kotekan's DtvRfiMask requires, with the name of the person who read it.

The control has no tolerance and never reaches a mask unless Kotekan's ``mask_control`` is set. Its word is
given, and is recorded with the same report.

Kotekan needs no change: it reads ``cfar_multiplier_q16`` of a ``fine_decision_v3`` channel and the
``mask_qualification`` record, and the ``fixed_word`` record beside them is for the validator and the reader.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from pilot_proxy.fine_decision import FINE_DECISION_V3_VERSION
from pilot_proxy.runtime_bundle import (
    DEFAULT_PILOT_PROFILES_FILENAME,
    FIXED_WORD_RECORD_SCHEMA,
    REQUIRED_RUNTIME_BUNDLE_FILES,
    _write_sha256sums,
    validate_runtime_weight_bundle,
)

OUTCOME_SCHEMA = "pilotproxy-fixed-word-outcome-v2"
CONTROL_CHANNEL = 37
PASSES = "passes"
BUNDLE_FILES = tuple(name for name in REQUIRED_RUNTIME_BUNDLE_FILES if name != "sha256sums.txt")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _outcome(path: Path) -> tuple[dict[str, Any], str]:
    data = path.read_bytes()
    report = json.loads(data)
    if report.get("schema") != OUTCOME_SCHEMA:
        raise ValueError(f"{path} is not a fixed-word outcome report ({OUTCOME_SCHEMA})")
    corrections = str(report.get("inputs", {}).get("corrections", ""))
    if corrections != "given":
        raise ValueError(f"{path} was read without the offset, shift and margin corrections, which reads a channel "
                         "low; run tools/fixed_word_outcome.py with --corrections for a word of record")
    return report, _sha256(data)


def bind_fixed_words(*, bundle_dir: Path, outcome: Path, reviewer: str, epoch: str, control_word_q16: int,
                     output_dir: Path) -> dict[str, Any]:
    """Write a copy of a pending bundle with the fixed words bound and qualified, and return its summary."""
    bundle_dir, outcome, output_dir = Path(bundle_dir), Path(outcome), Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"{output_dir} exists; a bundle is never changed in place")
    if not reviewer.strip():
        raise ValueError("a reviewer must be named")
    if not epoch.strip():
        raise ValueError("an epoch must be named")
    if type(control_word_q16) is not int or not 0 < control_word_q16 < (1 << 64):
        raise ValueError("the control word must be an integer in [1, 2**64 - 1]")
    validation = validate_runtime_weight_bundle(bundle_dir=bundle_dir)
    if validation.get("errors"):
        raise ValueError(f"{bundle_dir} failed validation: {validation['errors']}")
    report, digest = _outcome(outcome)
    words = {int(c): v for c, v in report["words"]["channels"].items()}
    results = {int(row["channel"]): row for row in report["channels"]}
    inputs = int(report["words"]["inputs"])

    bundle = json.loads((bundle_dir / DEFAULT_PILOT_PROFILES_FILENAME).read_text())
    bound, control = [], None
    for row in bundle["profiles"]:
        channel = int(row["physical_channel"])
        calibration = row["fine_calibration"]
        if calibration["status"] != "pending_campaign":
            raise ValueError(f"channel {channel} has status {calibration['status']}; bind into an exported bundle")
        if calibration["decision_version"] != FINE_DECISION_V3_VERSION:
            raise ValueError(f"channel {channel} is {calibration['decision_version']}; a fixed word is a "
                             f"{FINE_DECISION_V3_VERSION} word")
        if channel == CONTROL_CHANNEL:
            word, status, control = control_word_q16, "control", control_word_q16
        else:
            if channel not in results or channel not in words:
                raise ValueError(f"channel {channel} is not in {outcome}")
            result = results[channel]
            if result["outcome"] != PASSES or not result.get("within_budget"):
                why = result["outcome"] if result["outcome"] != PASSES else "over the observing budget"
                raise ValueError(f"channel {channel} reads {why!r} in {outcome}; export the bundle with only the "
                                 "channels that pass within the budget, and list the others as permanently masked")
            word, status = int(words[channel]["word_q16"]), "calibrated"
            if int(result["word_q16"]) != word:
                raise ValueError(f"channel {channel} was read at {result['word_q16']} but its word is {word}")
            bound.append(channel)
        provenance = dict(epochs=[epoch.strip()], source_product_sha256=[digest], null_quantile=None,
                          summed_inputs=inputs,
                          note=f"Fixed word read from {outcome.name}: set from the tolerance, the coupling and the "
                               "detector geometry, not calibrated." if status == "calibrated" else
                               f"Control word given when binding {outcome.name}; it masks only with mask_control.",
                          fixed_word=dict(schema=FIXED_WORD_RECORD_SCHEMA, outcome_sha256=digest, word_q16=word))
        if status == "calibrated":
            provenance["mask_qualification"] = dict(test_report_sha256=digest, reviewer=reviewer.strip())
        row["fine_calibration"] = dict(status=status, decision_version=FINE_DECISION_V3_VERSION,
                                       cfar_multiplier_q16=word, provenance=provenance)
    if not bound:
        raise ValueError(f"{bundle_dir} has no channel to bind besides the control")

    output_dir.mkdir(parents=True)
    for name in BUNDLE_FILES:
        if name != DEFAULT_PILOT_PROFILES_FILENAME:
            shutil.copyfile(bundle_dir / name, output_dir / name)
    (output_dir / DEFAULT_PILOT_PROFILES_FILENAME).write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    _write_sha256sums(output_dir, BUNDLE_FILES)
    validation = validate_runtime_weight_bundle(bundle_dir=output_dir)
    if validation.get("errors"):
        shutil.rmtree(output_dir)
        raise ValueError(f"bound bundle failed validation: {validation['errors']}")
    return dict(bundle_dir=str(output_dir), outcome=str(outcome), outcome_sha256=digest, reviewer=reviewer.strip(),
                epoch=epoch.strip(), bound_channels=bound, control_word_q16=control,
                words_q16={c: int(words[c]["word_q16"]) for c in bound})
