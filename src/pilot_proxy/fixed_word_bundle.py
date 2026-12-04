# coding=utf-8
"""Bind fixed words into a runtime bundle that Kotekan can mask with.

The input is a bundle as export-runtime-weight-bundle writes it, every channel pending, holding exactly the
channels to mask and the control, and the word table that ``pilot-proxy fixed-words`` writes. Each channel
takes its fixed word from the table. The word is set from the residual tolerance, the coupling and the detector
geometry, and nothing is calibrated on captures. The table's digest goes into the ``mask_qualification``
record that Kotekan's DtvRfiMask requires, with the name of the person who chose the channels to mask.

The control has no tolerance and never reaches a mask unless Kotekan's ``mask_control`` is set. Its word is
given, and is recorded with the same table.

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
from pilot_proxy.fixed_word import SCHEMA as WORDS_SCHEMA
from pilot_proxy.runtime_bundle import (
    DEFAULT_PILOT_PROFILES_FILENAME,
    FIXED_WORD_RECORD_SCHEMA,
    REQUIRED_RUNTIME_BUNDLE_FILES,
    _write_sha256sums,
    validate_runtime_weight_bundle,
)

CONTROL_CHANNEL = 37
BUNDLE_FILES = tuple(name for name in REQUIRED_RUNTIME_BUNDLE_FILES if name != "sha256sums.txt")


def _words(path: Path) -> tuple[dict[str, Any], str]:
    data = path.read_bytes()
    table = json.loads(data)
    if table.get("schema") != WORDS_SCHEMA:
        raise ValueError(f"{path} is not a fixed-word table ({WORDS_SCHEMA}); write one with pilot-proxy fixed-words")
    return table, hashlib.sha256(data).hexdigest()


def bind_fixed_words(*, bundle_dir: Path, words: Path, reviewer: str, epoch: str, control_word_q16: int,
                     output_dir: Path) -> dict[str, Any]:
    """Write a copy of a pending bundle with the fixed words bound and qualified, and return its summary."""
    bundle_dir, words, output_dir = Path(bundle_dir), Path(words), Path(output_dir)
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
    table, digest = _words(words)
    rows = {int(c): v for c, v in table["channels"].items()}
    inputs = int(table["inputs"])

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
            if channel not in rows:
                raise ValueError(f"channel {channel} has no word in {words}")
            word, status = int(rows[channel]["word_q16"]), "calibrated"
            bound.append(channel)
        provenance = dict(epochs=[epoch.strip()], source_product_sha256=[digest], null_quantile=None,
                          summed_inputs=inputs,
                          note=f"Fixed word from {words.name}: set from the tolerance, the coupling and the detector "
                               "geometry, not calibrated." if status == "calibrated" else
                               f"Control word given when binding {words.name}; it masks only with mask_control.",
                          fixed_word=dict(schema=FIXED_WORD_RECORD_SCHEMA, words_sha256=digest, word_q16=word))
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
    return dict(bundle_dir=str(output_dir), words=str(words), words_sha256=digest, reviewer=reviewer.strip(),
                epoch=epoch.strip(), bound_channels=bound, control_word_q16=control,
                words_q16={c: int(rows[c]["word_q16"]) for c in bound})
