# coding=utf-8
"""Bind fixed words into a runtime bundle that Kotekan can run with.

The input is a bundle as export-runtime-weight-bundle writes it, every channel pending, holding exactly the
channels to bind and the control, and the word table that ``pilot-proxy fixed-words`` writes. Each channel
takes its fixed word from the table, after the table is checked: its schema and digest, the full record of
each row, each word recomputed from the shelves and geometry the row records, the receiver, the weights'
mu_0 and the summed-input count against the bundle, and each channel's archive result.

By default the bound bundle is detect-only: no channel carries the ``mask_qualification`` record that
Kotekan's DtvRfiMask requires before it masks. ``qualify_report`` (``--qualify``) writes that record with the
SHA-256 of the report of the channels' detect-only run and the reviewer. The report must be the report.json of
tools/report_chime_fixed_words.py for the bound table (its ``table_sha256``) and epoch (``--epoch``), with a
result for every bound channel at its word, on its receiver channel and over tested frames; an empty file,
another JSON file, a report without an epoch or the report of another table or epoch is refused. The reviewer's sign-off stays in its own field.

A channel over budget, without an archive result for its word, or whose word keeps under 1/B of noise-only
frames is refused unless ``allow_over_budget``; a worst-case table is refused unless ``allow_worst_case``.
Both are recorded in each channel's ``fixed_word`` record.

The control has no tolerance and never reaches a mask unless Kotekan's ``mask_control`` is set. Its word is
given, and is recorded with the same table.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

from pilot_proxy.fine_decision import FINE_DECISION_VERSION
from pilot_proxy.fixed_word import (
    BUDGET_YEARS,
    ROW_FIELDS,
    SCHEMA as WORDS_SCHEMA,
    TABLE_FIELDS,
    WIDTH_FACTOR,
    loosest_word,
    table_digest,
)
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
    """Return a word table and the SHA-256 of its file, refusing a table that is not whole and unedited."""
    data = path.read_bytes()
    table = json.loads(data)
    if not isinstance(table, dict) or table.get("schema") != WORDS_SCHEMA:
        raise ValueError(f"{path} is not a {WORDS_SCHEMA} table; write one with pilot-proxy fixed-words")
    if set(table) != TABLE_FIELDS:
        raise ValueError(f"{path}: table fields must be {sorted(TABLE_FIELDS)}")
    if table["table_sha256"] != table_digest(table):
        raise ValueError(f"{path}: table_sha256 does not match the table; it was edited after fixed-words wrote it")
    return table, hashlib.sha256(data).hexdigest()


def _check_row(channel: int, row: Any, table: dict[str, Any]) -> int:
    """Return the word of a row after checking that it is whole and that its word is the one its record sets."""
    where = f"channel {channel}"
    if not isinstance(row, dict) or set(row) != ROW_FIELDS:
        raise ValueError(f"{where}: the row must hold the full record {sorted(ROW_FIELDS)}")
    word = row["word_q16"]
    if type(word) is not int or not 0 < word < (1 << 64):
        raise ValueError(f"{where}: word_q16 must be an integer in [1, 2**64 - 1], not {word!r}")
    if row["budget_years"] != BUDGET_YEARS or row["width_factor"] != WIDTH_FACTOR:
        raise ValueError(f"{where}: budget {row['budget_years']} and widening {row['width_factor']} are not the "
                         f"policy values {BUDGET_YEARS} and {WIDTH_FACTOR}")
    steady, second = row["steady_tolerated_shelf"], row["second_tolerated_shelf"]
    if row["kept_shelf_bound"] > steady or (second is not None and row["kept_mean_square_bound"] > second**2):
        raise ValueError(f"{where}: the recorded bounds exceed their shelves")
    again = loosest_word(steady, second=second, null_level=row["null_level"], pilot_passband=row["pilot_passband"],
                         noise_gain_ratio=row["noise_gain_ratio"], shelf_scale=table["shelf_scale"],
                         inputs=table["inputs"])
    if again != word:
        raise ValueError(f"{where}: the recorded shelves and geometry set word {again}, not {word}")
    return word


def _qualification_report(path: Path, table: dict[str, Any], words: dict[int, int], receivers: dict[int, int],
                          epoch: str) -> str:
    """Return the SHA-256 of a detect-only report after checking that it is the report of the bound table and
    epoch, with a kept fraction over tested frames for every bound channel at the word and on the receiver
    channel (freq_id) bound for it."""
    data = path.read_bytes()
    try:
        report = json.loads(data)
    except ValueError:
        report = None
    if (not isinstance(report, dict) or not isinstance(report.get("channels"), list)
            or report.get("source") not in ("dtv_stat", "baseband")):
        raise ValueError(f"{path} is not the report.json of tools/report_chime_fixed_words.py")
    if report.get("table_sha256") != table["table_sha256"]:
        raise ValueError(f"{path} reports the words of table {str(report.get('table_sha256'))[:12]}, not the bound "
                         f"table {table['table_sha256'][:12]}")
    if "epoch" not in report or report["epoch"] is None:
        raise ValueError(f"{path} names no epoch; write it with tools/report_chime_fixed_words.py --epoch {epoch!r}")
    if report["epoch"] != epoch:
        raise ValueError(f"{path} is the report of epoch {report['epoch']!r}, not {epoch!r}")
    results: dict[Any, Any] = {}
    for entry in report["channels"]:
        channel = entry.get("channel") if isinstance(entry, dict) else None
        if channel in results:
            raise ValueError(f"{path} reports channel {channel} twice")
        results[channel] = entry
    for channel, word in words.items():
        entry = results.get(channel)
        if entry is None:
            raise ValueError(f"{path} has no result for channel {channel}")
        if entry.get("word") != word:
            raise ValueError(f"{path} reports channel {channel} at word {entry.get('word')}, not {word}")
        if entry.get("freq_id") != receivers[channel]:
            raise ValueError(f"{path} reports channel {channel} on freq_id {entry.get('freq_id')}, not the bundle's "
                             f"receiver channel {receivers[channel]}")
        if not isinstance(entry.get("run"), dict) or entry["run"].get("kappa") is None:
            raise ValueError(f"{path} has no tested frame of channel {channel}")
    return hashlib.sha256(data).hexdigest()


def _noise_keeps(row: dict[str, Any]) -> bool:
    """Return whether the word keeps at least 1/B of noise-only frames under the noise model."""
    return 1.0 - row["noise_flag_rate"] >= 1.0 / BUDGET_YEARS


def bind_fixed_words(*, bundle_dir: Path, words: Path, reviewer: str, epoch: str, control_word_q16: int,
                     output_dir: Path, qualify_report: Path | None = None, allow_worst_case: bool = False,
                     allow_over_budget: bool = False) -> dict[str, Any]:
    """Write a copy of a pending bundle with the fixed words bound, and return its summary.

    The bundle is detect-only unless `qualify_report` names the report of the detect-only run.
    """
    bundle_dir, words, output_dir = Path(bundle_dir), Path(words), Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"{output_dir} exists; a bundle is never changed in place")
    if not reviewer.strip():
        raise ValueError("a reviewer must be named")
    if not epoch.strip():
        raise ValueError("an epoch must be named")
    if type(control_word_q16) is not int or not 0 < control_word_q16 < (1 << 64):
        raise ValueError("the control word must be an integer in [1, 2**64 - 1]")
    report_digest = None
    validation = validate_runtime_weight_bundle(bundle_dir=bundle_dir)
    if validation.get("errors"):
        raise ValueError(f"{bundle_dir} failed validation: {validation['errors']}")
    table, digest = _words(words)
    if table["worst_case"] and not allow_worst_case:
        raise ValueError(f"{words} is a worst-case table (every channel at f_c = 1), a reference and not the table "
                         "of record. Pass allow_worst_case to bind it")
    inputs = table["inputs"]
    if type(inputs) is not int:
        raise ValueError(f"{words}: inputs must be an integer")

    bundle = json.loads((bundle_dir / DEFAULT_PILOT_PROFILES_FILENAME).read_text())
    manifest = json.loads((bundle_dir / "weights.manifest.json").read_text())
    receiver = table["receiver"]
    if (bundle["receiver_profile_id"] != receiver["receiver_profile_id"]
            or manifest["receiver_profile_hash"] != receiver["receiver_profile_sha256"]):
        raise ValueError(f"{words} is for receiver {receiver['receiver_profile_id']} "
                         f"({receiver['receiver_profile_sha256'][:12]}), the bundle is "
                         f"{bundle['receiver_profile_id']} ({manifest['receiver_profile_hash'][:12]})")
    if inputs != receiver["num_input_streams"]:
        raise ValueError(f"{words} sets the words for {inputs} summed inputs; the bundle's receiver sums "
                         f"{receiver['num_input_streams']}")
    rows = {int(c): v for c, v in table["channels"].items()}
    channels = [int(row["physical_channel"]) for row in bundle["profiles"]]
    if CONTROL_CHANNEL not in channels:
        raise ValueError(f"{bundle_dir} has no control channel {CONTROL_CHANNEL}; export it with the channels to bind")
    bound, control, forced = [], None, []
    for row in bundle["profiles"]:
        channel = int(row["physical_channel"])
        calibration = row["fine_calibration"]
        if calibration["status"] != "pending_campaign":
            raise ValueError(f"channel {channel} has status {calibration['status']}; bind into an exported bundle")
        if calibration["decision_version"] != FINE_DECISION_VERSION:
            raise ValueError(f"channel {channel} is {calibration['decision_version']}; a fixed word is a "
                             f"{FINE_DECISION_VERSION} word")
        if channel == CONTROL_CHANNEL:
            word, status, control = control_word_q16, "control", control_word_q16
        else:
            if channel not in rows:
                raise ValueError(f"channel {channel} has no word in {words}")
            word = _check_row(channel, rows[channel], table)
            if not math.isclose(rows[channel]["mu_0"], row["null_power_ratio"], rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(f"channel {channel}: the table's mu_0 {rows[channel]['mu_0']} is not the bundle's "
                                 f"null_power_ratio {row['null_power_ratio']}; the weights differ")
            reasons = []
            if rows[channel]["within_budget"] is not True:
                reasons.append({False: "over budget", None: "no archive result for this word"}[
                    rows[channel]["within_budget"]])
            if not _noise_keeps(rows[channel]):
                reasons.append(f"the word keeps under 1/{BUDGET_YEARS:g} of noise-only frames")
            if reasons and not allow_over_budget:
                raise ValueError(f"channel {channel}: {'; '.join(reasons)}. Pass allow_over_budget to bind it")
            if reasons:
                forced.append(channel)
            status = "calibrated"
            bound.append(channel)
        record = dict(schema=FIXED_WORD_RECORD_SCHEMA, words_sha256=digest, table_sha256=table["table_sha256"],
                      word_q16=word, worst_case=bool(table["worst_case"]), over_budget_allowed=channel in forced)
        provenance = dict(epochs=[epoch.strip()], source_product_sha256=[digest], null_quantile=None,
                          summed_inputs=inputs,
                          note=f"Fixed word from {words.name}: set from the tolerance, the coupling rule and the "
                               "detector geometry, not calibrated." if status == "calibrated" else
                               f"Control word given when binding {words.name}; it masks only with mask_control.",
                          fixed_word=record)
        row["fine_calibration"] = dict(status=status, decision_version=FINE_DECISION_VERSION,
                                       cfar_multiplier_q16=word, provenance=provenance)
    if not bound:
        raise ValueError(f"{bundle_dir} has no channel to bind besides the control")
    if qualify_report is not None:
        receivers = {int(row["physical_channel"]): int(row["receiver_channel_id"]) for row in bundle["profiles"]}
        report_digest = _qualification_report(Path(qualify_report), table, {c: rows[c]["word_q16"] for c in bound},
                                              receivers, epoch.strip())
        for row in bundle["profiles"]:
            if row["fine_calibration"]["status"] == "calibrated":
                row["fine_calibration"]["provenance"]["mask_qualification"] = dict(
                    test_report_sha256=report_digest, reviewer=reviewer.strip())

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
                words_q16={c: rows[c]["word_q16"] for c in bound}, qualified=report_digest is not None,
                test_report_sha256=report_digest, worst_case=bool(table["worst_case"]), over_budget_allowed=forced,
                summed_inputs=inputs)
