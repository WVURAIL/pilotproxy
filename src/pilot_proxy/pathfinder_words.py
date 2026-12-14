# coding=utf-8
"""Pathfinder words from a detect-only record, and their binding into an exported bundle.

No forecast applies to the Pathfinder, so it has no fixed word. Its words come from the channel-37 control, the rule of
pathfinder-run1-day1-ef14658c and pathfinder-p1-sweep-75ba842d:

- each frame's statistic is its keep word ceil(2^16 n_peak / d_rho) (word_sweep.keep_words), over the tested
  frames only (not missing, not untested, d_rho > 0);
- a night frame has the Sun's geometric elevation below 0 at DRAO (sun.is_night), at its time;
- q is the 0.99 quantile (numpy, linear) of the control's night keep words, pooled over every run;
- the word of channel c is ceil(q / 2^16 * mu0_c / mu0_37 * 2^16), with mu0 the null_power_ratio of the exported
  bundle; the control's word is ceil(q).

``pathfinder_words`` writes the words of a record (schema WORDS_SCHEMA). ``bind_pathfinder_words`` writes them into
a fresh export, with summed_inputs and, given a reviewer, mask_qualification on the pilots, and names the bundle
<purpose>-<first 8 hex of sha256(sha256sums.txt)>.
"""
from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from pilot_proxy.fine_decision import FINE_DECISION_VERSION, MULTIPLIER_ONE
from pilot_proxy.provenance import file_sha256
from pilot_proxy.runtime_bundle import (
    DEFAULT_PILOT_PROFILES_FILENAME,
    DEFAULT_SHA256SUMS_FILENAME,
    REQUIRED_RUNTIME_BUNDLE_FILES,
    _write_sha256sums,
    validate_runtime_weight_bundle,
)
from pilot_proxy.sun import is_night

# chord_freq_id: ATSC channel
PILOTS = {2531: 18, 2715: 24, 2869: 29, 3115: 37}
CONTROL = 3115
NULL_QUANTILE = 0.99
DRAO = (49.3208, -119.6236)          # latitude, east longitude (deg)
WORDS_SCHEMA = "p1-default-words-v2"  # the schema of the P1 record's default_words.json
SUMMED_INPUTS_TOLERANCE = 0.1        # cudaPilotProxyDetector warns beyond 10%
BUNDLE_FILES = tuple(name for name in REQUIRED_RUNTIME_BUNDLE_FILES if name != DEFAULT_SHA256SUMS_FILENAME)
RULE = ("0.99 quantile (numpy linear) of the channel-37 control's keep words ceil(2^16 n/d) over its tested "
        "night frames (Sun's geometric elevation < 0 at 49.3208 N, -119.6236 E), pooled over the runs; "
        "word = ceil(q/2^16 * mu0_c/mu0_37 * 2^16); control word ceil(q).")


# ---- the rule

def night_mask(times_ns, site: tuple[float, float] = DRAO) -> np.ndarray:
    """Return True for the frames whose time is known (>= 0) and at which the Sun is below the horizon."""
    times = np.asarray(times_ns, dtype=np.int64)
    night = np.zeros(times.shape, bool)
    timed = times >= 0
    night[timed] = is_night(times[timed] / 1e9, *site)
    return night


def tested_mask(words) -> np.ndarray:
    """Return True for the frames with a decision: not missing, not untested, d_rho > 0."""
    from pilot_proxy.word_sweep import MISSING, NEVER, NOT_TESTED

    words = np.asarray(words)
    return (words != MISSING) & (words != NOT_TESTED) & (words != NEVER)


def control_quantile(words, tested, night, quantile: float = NULL_QUANTILE) -> tuple[float | None, int]:
    """Return the quantile of the tested night keep words and their count; None when fewer than 1/(1 - quantile)."""
    pick = np.asarray(tested, bool) & np.asarray(night, bool)
    count = int(pick.sum())
    if count * (1.0 - quantile) < 1:
        return None, count
    return float(np.quantile(np.asarray(words)[pick].astype(np.float64), quantile)), count


def scaled_word(q: float, mu0_channel: float, mu0_control: float) -> int:
    """Return the word of a channel: the control quantile times mu0_c / mu0_control, rounded up."""
    return int(math.ceil(q / MULTIPLIER_ONE * (mu0_channel / mu0_control) * MULTIPLIER_ONE))


# ---- the words of a record

def _acquisitions(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("acq_*") if p.is_dir()) or [directory]


def pathfinder_words(*, runs: Sequence[tuple[str, Path]], exported: Path, output: Path) -> dict[str, Any]:
    """Write the words of a detect-only record to `output` (JSON) and return the record.

    `runs` is [(label, directory)]: a directory is one acquisition or a folder of acquisitions (acq_*), each read on
    its own (fpga_seq_num restarts with each). A frame time in two runs or acquisitions is refused. `exported` is the pending bundle the words are bound into; its
    null_power_ratio is mu0.
    """
    from pilot_proxy.run_files import pathfinder_pairs
    from pilot_proxy.word_sweep import MISSING, NEVER, NOT_TESTED, keep_words

    output = Path(output)
    if output.exists():
        raise ValueError(f"{output} exists")
    if not runs:
        raise ValueError("name at least one run")
    if len({label for label, _ in runs}) != len(runs):
        raise ValueError("run labels must differ")
    profiles = {int(p["receiver_channel_id"]): p for p in json.loads(
        (Path(exported) / DEFAULT_PILOT_PROFILES_FILENAME).read_text())["profiles"]}
    absent = sorted(set(PILOTS) - set(profiles))
    if absent:
        raise ValueError(f"the exported bundle has no profile for freq_ids {absent}")
    mu0 = {c: float(profiles[c]["null_power_ratio"]) for c in PILOTS}

    frames, problems, per_acq, files = {}, [], {}, []
    for label, directory in runs:
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"run {label}: {directory} is not a directory")
        rows_by, times_by = {c: [] for c in PILOTS}, {c: [] for c in PILOTS}
        for acq in _acquisitions(directory):
            found = sorted(acq.rglob("dtv_stat.*.h5"))
            if not found:
                raise ValueError(f"run {label}: no dtv_stat.*.h5 under {acq}")
            files += [(label, directory, path) for path in found]
            got = pathfinder_pairs(acq, list(PILOTS))
            for channel in PILOTS:
                rows, times = got[channel]
                per_acq.setdefault(label, {}).setdefault(acq.name, {})[str(channel)] = int(len(rows))
                if not len(rows):
                    problems.append(f"run {label}, {acq.name}: no rows for freq_id {channel} (ATSC {PILOTS[channel]})")
                rows_by[channel].append(np.asarray(rows).reshape(-1, 2))
                times_by[channel].append(np.asarray(times, np.int64))
        for channel in PILOTS:
            words = keep_words(np.concatenate(rows_by[channel]))
            times = np.concatenate(times_by[channel])
            tested = tested_mask(words)
            frames[label, channel] = dict(words=words, tested=tested, night=night_mask(times), times=times)
            if not tested.any():
                problems.append(f"run {label}: freq_id {channel} (ATSC {PILOTS[channel]}) has no tested frame")
    if problems:
        raise ValueError("; ".join(problems))
    # a frame read twice (one acquisition under two labels, or a copy of its files) would count twice
    for channel in PILOTS:
        times = np.concatenate([frames[label, channel]["times"][(frames[label, channel]["words"] != MISSING)
                                                                & (frames[label, channel]["times"] >= 0)]
                                for label, _ in runs])
        if np.unique(times).size != times.size:
            raise ValueError(f"freq_id {channel}: frames at one time in two runs or acquisitions; name each "
                             "acquisition once")

    def pooled(channel, key):
        return np.concatenate([frames[label, channel][key] for label, _ in runs])

    q, night_frames = control_quantile(pooled(CONTROL, "words"), pooled(CONTROL, "tested"), pooled(CONTROL, "night"))
    if q is None:
        raise ValueError(f"{night_frames} night control frames are too few for the {NULL_QUANTILE} quantile")
    words_q16 = {c: scaled_word(q, mu0[c], mu0[CONTROL]) for c in PILOTS}
    per_run = {}
    for label, _ in runs:
        f = frames[label, CONTROL]
        q_run, n_run = control_quantile(f["words"], f["tested"], f["night"])
        per_run[label] = dict(control_quantile_q16=q_run, control_night_frames=n_run,
                              words_q16=({str(c): scaled_word(q_run, mu0[c], mu0[CONTROL]) for c in PILOTS}
                                         if q_run is not None else None))

    def kept(w, word):
        return round(float(np.count_nonzero(w <= word)) / w.size, 6) if w.size else None

    channels = {}
    for channel in PILOTS:
        word = words_q16[channel]
        run_rows = {}
        for label, _ in runs:
            f = frames[label, channel]
            w = f["words"]
            run_rows[label] = dict(frames=int(np.count_nonzero(w != MISSING)), tested=int(f["tested"].sum()),
                                   missing_blocks=int(np.count_nonzero(w == MISSING)),
                                   not_tested=int(np.count_nonzero(w == NOT_TESTED)),
                                   no_decision=int(np.count_nonzero(w == NEVER)),
                                   night_frames=int(np.count_nonzero(f["night"] & (w != MISSING))))
        w, times, night = pooled(channel, "words"), pooled(channel, "times"), pooled(channel, "night")
        present = w != MISSING
        timed = present & (times >= 0)
        channels[str(channel)] = dict(
            atsc=PILOTS[channel], status="control" if channel == CONTROL else "calibrated", word_q16=word,
            eta=round(word / MULTIPLIER_ONE, 6), mu0=mu0[channel], scale=mu0[channel] / mu0[CONTROL],
            runs=run_rows, record=dict(kept_at_new=dict(all=kept(w[present], word), night=kept(w[timed & night], word),
                                                        day=kept(w[timed & ~night], word))))
    record = dict(
        schema=WORDS_SCHEMA, rule=RULE + " Made by pilot-proxy pathfinder-words.",
        runs={label: str(Path(directory).resolve()) for label, directory in runs},
        exported=str(Path(exported).resolve()), null_quantile=NULL_QUANTILE,
        site=dict(latitude_deg=DRAO[0], longitude_deg_east=DRAO[1]), control_freq_id=CONTROL,
        control_quantile_q16=q, control_night_frames=night_frames, per_run_rule=per_run,
        rows_by_acquisition=per_acq, channels=channels,
        dtv_stat_sha256={f"{label}/{path.relative_to(directory)}": file_sha256(path)
                         for label, directory, path in files})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=1) + "\n")
    return record


# ---- the binding

def summed_inputs_from_counts(paths: Iterable[Path], channels: Iterable[int]) -> dict[int, dict[str, Any]]:
    """Return each channel's summed_inputs: the median good-input count (one row per frame) over the .npz files."""
    from pilot_proxy.input_counts import load_good_inputs

    paths = [Path(p) for p in paths]
    loaded = [(p, load_good_inputs(p)) for p in paths]
    out = {}
    for channel in channels:
        parts = [(p, counts[channel][1]) for p, counts in loaded if channel in counts]
        if not parts:
            raise ValueError(f"no good-input counts for freq_id {channel} in {[str(p) for p in paths]}")
        good = np.concatenate([g for _, g in parts])
        median = int(round(float(np.median(good))))
        out[channel] = dict(summed_inputs=median, min=int(good.min()), max=int(good.max()), rows=int(good.size),
                            outside_10_percent=round(float(np.mean(
                                np.abs(good - median) > SUMMED_INPUTS_TOLERANCE * median)), 4),
                            source=f"median of {', '.join(p.name for p, _ in parts)}",
                            files={str(p.resolve()): file_sha256(p) for p, _ in parts})
    return out


def _check_report(report_path: Path, words_digest: str, record_files: Iterable[str]) -> dict[str, Any]:
    """Refuse a report that is not a check of the record at these words, with decided blocks for every pilot.

    The report is the check.json of tools/check_pathfinder_dtv_run.py --words, a list of per-channel rows that each
    carry words_sha256 and the SHA-256 of the dtv_stat files read (dtv_stat_sha256). It may also be an object with
    words_sha256 and one such check per acquisition, under runs.<label>.acquisitions.<acquisition>.check. The files
    checked must be the record's (record_files, its dtv_stat_sha256), and each pilot must have a block with a
    decision (valid_test_percent above 0) in each check.
    """
    report = json.loads(Path(report_path).read_text())
    if isinstance(report, list) and all(isinstance(row, dict) for row in report):
        checks = {"the check": report}
        digests = {row.get("words_sha256") for row in report if row.get("channel") in PILOTS}
    elif isinstance(report, dict):
        checks = {f"run {label}, {acq}": part["check"] for label, run in (report.get("runs") or {}).items()
                  for acq, part in (run.get("acquisitions") or {}).items() if "check" in part}
        digests = {report.get("words_sha256")}
    else:
        raise ValueError(f"{report_path} is not a check report")
    if digests - {None, words_digest}:
        raise ValueError(f"{report_path} was made with other words")
    if digests != {words_digest}:
        raise ValueError(f"{report_path} does not name its words (words_sha256); check the record with "
                         "tools/check_pathfinder_dtv_run.py --words")
    if not checks:
        raise ValueError(f"{report_path} holds no check of the record")
    files: set[str] = set()
    for label, rows in checks.items():
        checked = {int(r["channel"]) for r in rows if r.get("blocks") and "error" not in r}
        if set(PILOTS) - checked:
            raise ValueError(f"{report_path}: {label} has no blocks for freq_ids {sorted(set(PILOTS) - checked)}")
        decided = {int(r["channel"]) for r in rows if (r.get("valid_test_percent") or 0) > 0}
        if set(PILOTS) - decided:
            raise ValueError(f"{report_path}: {label} has no block with a decision for freq_ids "
                             f"{sorted(set(PILOTS) - decided)}")
        files.update(d for r in rows if r.get("channel") in PILOTS for d in r.get("dtv_stat_sha256") or [])
    if files != set(record_files):
        raise ValueError(f"{report_path} is a check of {len(files)} dtv_stat files, the record holds "
                         f"{len(set(record_files))} others or more; check the record's own files with "
                         "tools/check_pathfinder_dtv_run.py --words")
    return report if isinstance(report, dict) else {}


def bind_pathfinder_words(*, exported: Path, words: Path, report: Path, epoch: str, purpose: str, out_parent: Path,
                          reviewer: str = "", summed_inputs: int | None = None,
                          input_counts: Sequence[Path] | None = None, rehearsal: bool = False) -> dict[str, Any]:
    """Bind the words of `words` (pathfinder-words) into the pending export `exported` and return a summary.

    Writes <out_parent>/<purpose>-<8 hex> with a README.md. Channels 18, 24 and 29 are calibrated and channel 37
    the control. `report` is the report of the record's check at these words (the check.json of
    tools/check_pathfinder_dtv_run.py --words): its SHA-256 is recorded on every channel and, with
    a `reviewer`, in the pilots' mask_qualification, so Kotekan's DtvRfiMask can mask them. Without a reviewer the
    bundle is detect-only. A rehearsal is never qualified, so it refuses a reviewer. Each word must be the rule's
    word from the record's control quantile and mu0. summed_inputs is `summed_inputs`, or the median good-input count
    of `input_counts`.
    """
    exported, words, report, out_parent = Path(exported), Path(words), Path(report), Path(out_parent)
    if not epoch.strip():
        raise ValueError("name the epoch")
    if not purpose.strip() or "/" in purpose:
        raise ValueError("purpose must be a plain name, e.g. pathfinder-p1-sweep")
    if (summed_inputs is None) == (not input_counts):
        raise ValueError("give either summed_inputs or input_counts")
    if rehearsal and reviewer.strip():
        raise ValueError("a rehearsal is not for use and cannot be qualified for masking; leave out the reviewer")
    validation = validate_runtime_weight_bundle(bundle_dir=exported)
    if validation.get("errors"):
        raise ValueError(f"{exported} failed validation: {validation['errors']}")
    record = json.loads(words.read_text())
    if record.get("schema") != WORDS_SCHEMA:
        raise ValueError(f"{words} is not a {WORDS_SCHEMA} record; write one with pilot-proxy pathfinder-words")
    rows = {int(c): r for c, r in record["channels"].items()}
    digests = dict(words=file_sha256(words), report=file_sha256(report))
    report_data = _check_report(report, digests["words"], (record.get("dtv_stat_sha256") or {}).values())

    if summed_inputs is not None:
        if type(summed_inputs) is not int or summed_inputs <= 0:
            raise ValueError("summed_inputs must be a positive integer")
        counts = {c: dict(summed_inputs=summed_inputs, source="given") for c in PILOTS}
    else:
        counts = summed_inputs_from_counts(input_counts, list(PILOTS))

    bundle = json.loads((exported / DEFAULT_PILOT_PROFILES_FILENAME).read_text())
    in_bundle = {int(p["receiver_channel_id"]) for p in bundle["profiles"]}
    if in_bundle != set(PILOTS) or set(rows) != set(PILOTS):
        raise ValueError(f"bundle channels {sorted(in_bundle)} and word channels {sorted(rows)} must both be "
                         f"{sorted(PILOTS)}")
    prefix = "REHEARSAL, NOT FOR USE. " if rehearsal else ""
    for profile in bundle["profiles"]:
        channel = int(profile["receiver_channel_id"])
        row = rows[channel]
        calibration = profile["fine_calibration"]
        if calibration["status"] != "pending_campaign" or calibration["decision_version"] != FINE_DECISION_VERSION:
            raise ValueError(f"freq_id {channel} is {calibration['status']} {calibration['decision_version']}; "
                             "bind into a fresh export")
        if not math.isclose(float(profile["null_power_ratio"]), row["mu0"], rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"freq_id {channel}: the words used mu0 {row['mu0']}, the bundle has "
                             f"{profile['null_power_ratio']}; make the words from this export")
        status = "control" if channel == CONTROL else "calibrated"
        if row["status"] != status:
            raise ValueError(f"freq_id {channel} is {row['status']} in the words, {status} here")
        word = row["word_q16"]
        if type(word) is not int or not 0 < word < (1 << 64):
            raise ValueError(f"freq_id {channel}: word {word!r} is not an integer in [1, 2**64 - 1]")
        derived = scaled_word(float(record["control_quantile_q16"]), row["mu0"], rows[CONTROL]["mu0"])
        if word != derived:
            raise ValueError(f"freq_id {channel}: word {word} is not the rule's word {derived} from the record's "
                             "control quantile and mu0")
        channel_files = counts[channel].get("files", {})
        provenance = dict(
            epochs=[epoch.strip()],
            source_product_sha256=[digests["words"], digests["report"], *channel_files.values()],
            null_quantile=record["null_quantile"],
            summed_inputs=counts[channel]["summed_inputs"],
            note=(f"{prefix}P1 sweep word: 0.99 quantile of the channel-37 control's keep words on the night "
                  "frames of the record, times mu0 of the channel over mu0 of the control, rounded up"
                  + ("." if status == "calibrated" else "; the control word itself.")
                  + (f" summed_inputs: the median good-input count per frame in "
                     f"{', '.join(Path(f).name for f in channel_files)} (tools/pathfinder_input_counts.py)."
                     if channel_files else " summed_inputs: a given value.")))
        if status == "calibrated" and reviewer.strip():
            provenance["mask_qualification"] = dict(test_report_sha256=digests["report"], reviewer=reviewer.strip())
        profile["fine_calibration"] = dict(status=status, decision_version=FINE_DECISION_VERSION,
                                           cfar_multiplier_q16=word, provenance=provenance)

    out_parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{purpose}-", dir=out_parent))
    try:
        for name in BUNDLE_FILES:
            if name != DEFAULT_PILOT_PROFILES_FILENAME:
                shutil.copyfile(exported / name, work / name)
        (work / DEFAULT_PILOT_PROFILES_FILENAME).write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        _write_sha256sums(work, BUNDLE_FILES)
        validation = validate_runtime_weight_bundle(bundle_dir=work)
        if validation.get("errors"):
            raise ValueError(f"bound bundle failed validation: {validation['errors']}")
        name = f"{purpose}-{file_sha256(work / DEFAULT_SHA256SUMS_FILENAME)[:8]}"
        target = out_parent / name
        if target.exists():
            raise ValueError(f"{target} exists; a bundle is never changed in place")
        (work / "README.md").write_text(_readme(name, epoch.strip(), reviewer.strip(), rehearsal, record, rows,
                                                counts, digests, report_data))
        work.chmod(0o755)        # mkdtemp makes it 0700, and Kotekan may run as another account
        work.rename(target)
    finally:
        if work.exists():
            shutil.rmtree(work)
    return dict(bundle_dir=str(target), words_q16={c: rows[c]["word_q16"] for c in PILOTS},
                summed_inputs={c: counts[c]["summed_inputs"] for c in PILOTS}, qualified=bool(reviewer.strip()),
                digests=digests)


def _readme(name, epoch, reviewer, rehearsal, record, rows, counts, digests, report) -> str:
    lines = [f"# {name}", ""]
    if rehearsal:
        lines += ["**REHEARSAL, NOT FOR USE.** Made only to test the binding steps. Never install it.", ""]
    runs = list(report.get("runs") or record.get("runs") or {})
    lines += [
        f"Pathfinder `{FINE_DECISION_VERSION}` words for channels 18, 24 and 29 and the channel-37 control, set from "
        f"every frame's recorded pair [n_peak, d_rho] in {epoch}"
        + (f" (runs {', '.join(f'`{r}`' for r in runs)})" if runs else "") + ". The pair is computed before the mask, "
        "so frames recorded with the mask on count as well.", "",
        (f"Qualified for masking: channels 18, 24 and 29 carry `mask_qualification` (reviewer {reviewer}), so "
         "`/dtv_mask_enabled` can switch on." if reviewer else
         "Detect-only: no channel carries `mask_qualification`, so `/dtv_mask_enabled` cannot switch on. To mask, "
         "bind again with `--reviewer` (a new digest)."), "",
        "## Words", "", record["rule"], "",
        f"Control quantile {record['control_quantile_q16']:.3f} over {record['control_night_frames']} night frames "
        "of the control.", "",
        "| Channel | `chord_freq_id` | Word (Q16) | eta | Status | `mu0` | Kept, record | Kept, night | "
        "`summed_inputs` |", "|---|---|---|---|---|---|---|---|---|"]
    for channel in PILOTS:
        row = rows[channel]
        kept = (row.get("record") or {}).get("kept_at_new") or {}
        cell = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "-"  # noqa: E731
        lines.append(f"| {row['atsc']} | {channel} | {row['word_q16']} | {row['eta']:.4f} | {row['status']} | "
                     f"{row['mu0']:.7f} | {cell(kept.get('all'))} | {cell(kept.get('night'))} | "
                     f"{counts[channel]['summed_inputs']} |")
    if record.get("per_run_rule"):
        lines += ["", "The same rule on each run alone:", ""]
        for label, run in record["per_run_rule"].items():
            q = run["control_quantile_q16"]
            lines.append(f"- `{label}`: control quantile {'-' if q is None else f'{q:.3f}'} over "
                         f"{run['control_night_frames']} night frames, words "
                         + ", ".join(f"{c}: {w}" for c, w in (run["words_q16"] or {}).items()))
    lines += ["", "`source_product_sha256` of every channel, in order:", "",
              f"- the words: `{digests['words']}`", f"- the report of the record's check: `{digests['report']}`"]
    for path, digest in counts[CONTROL].get("files", {}).items():
        lines.append(f"- `{Path(path).name}` (good-input counts): `{digest}`")
    lines.append("")
    count = counts[CONTROL]
    if count["source"] == "given":
        lines += [f"`summed_inputs` {count['summed_inputs']} is a given value.", ""]
    else:
        lines += ["`summed_inputs`: the median of each channel's good-input counts (one row per frame), "
                  "from `tools/pathfinder_input_counts.py`: "
                  + ", ".join(f"{c}: {counts[c]['summed_inputs']} (range {counts[c]['min']} to {counts[c]['max']}, "
                              f"{100 * counts[c]['outside_10_percent']:.1f}% of rows outside 10%)" for c in PILOTS)
                  + ". Kotekan warns while the live count differs from it by more than 10%.", ""]
    lines += ["Made by `pilot-proxy bind-pathfinder-words` from a fresh `export-runtime-weight-bundle`. Render "
              "`pathfinder.j2` with `dtv_runtime_bundle_dir` set to this directory.", ""]
    return "\n".join(lines)
