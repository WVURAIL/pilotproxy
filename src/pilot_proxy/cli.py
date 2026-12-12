# coding=utf-8
"""CLI for the standalone PilotProxy pilot detector testbench."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence, cast

from pilot_proxy.atsc_channels import physical_channel_to_pilot_hz
from pilot_proxy.detector_contract import (
    WEIGHT_COORDINATE_POST_NYQUIST_ZONE,
    WEIGHT_COORDINATE_RAW_INPUT,
    normalize_weight_coordinate_system,
)
from pilot_proxy.detector_weights import DetectorWeightBank
from pilot_proxy.integration import (
    DEFAULT_DETECTOR_CORE_PROFILE,
    default_reference_receiver_profile,
    layout_uint64_bound_check,
    load_detector_core_profile,
    load_receiver_profile,
    load_stream_map,
    parse_physical_channel_selection,
    write_weight_bank_from_receiver_profile,
)
from pilot_proxy.integration.stream_layout import validate_integration_compatibility
from pilot_proxy.json_utils import write_json_strict
from pilot_proxy.paths import (
    DEFAULT_WEIGHTS_PATH,
    GENERATED_DIR,
    SOURCE_CHECKOUT_ROOT,
    resolve_user_path,
)
from pilot_proxy.runtime_bundle import (
    export_runtime_weight_bundle,
    validate_runtime_weight_bundle,
)
from pilot_proxy.secondary_python import (
    package_only_pythonpath,
    prepend_pythonpath,
)

# GNU Radio is typically installed into the system Python on Linux/WSL, while
# CUDA/CuPy is installed in the active detector environment.
DEFAULT_GNURADIO_PYTHON = "/usr/bin/python3"
DEFAULT_CLEAN_ATSC_IQ_SAMPLES = 600_000
DEFAULT_TS_PACKETS = 4096
# A fixed seed keeps generate-atsc output reproducible.
DEFAULT_GENERATOR_SEED = 12345
DEFAULT_FRAME_SIZE_SAMPLES = 16_384
DEFAULT_NUM_INPUT_STREAMS = 1
HZ_PER_MHZ = 1.0e6


def _run_module(
    module_name: str,
    args: list[str],
    *,
    python: str | None = None,
    env_updates: dict[str, str] | None = None,
) -> None:
    with package_only_pythonpath(python) as package_bridge:
        env = os.environ.copy()
        if package_bridge is not None:
            prepend_pythonpath(env, package_bridge)
        elif SOURCE_CHECKOUT_ROOT is not None:
            # Same-interpreter source runs still need the checkout import root
            # when invoked without an editable installation.
            prepend_pythonpath(env, SOURCE_CHECKOUT_ROOT / "src")
        if env_updates:
            env.update(env_updates)

        cmd = [str(python or sys.executable), "-m", module_name, *args]
        print(f"[run] {' '.join(cmd)}", flush=True)
        result = subprocess.run(cmd, cwd=Path.cwd(), env=env)
    if result.returncode != 0:
        raise SystemExit(f"Command failed with exit={result.returncode}: {cmd}")


def _caller_absolute_path(value: str | os.PathLike[str]) -> str:
    return str(resolve_user_path(value))


def _cmd_generate_atsc(args: argparse.Namespace) -> None:
    argv = [
        "--output-iq",
        _caller_absolute_path(args.output_iq),
        "--output-ts",
        _caller_absolute_path(args.output_ts),
        "--num-iq-samples",
        str(args.num_iq_samples),
        "--num-ts-packets",
        str(args.num_ts_packets),
        "--seed",
        str(args.seed),
    ]
    env_updates = {}
    if not args.python_user_site:
        env_updates["PYTHONNOUSERSITE"] = "1"
    _run_module(
        "pilot_proxy.testbench.generate_atsc_signal",
        argv,
        python=args.gnuradio_python,
        env_updates=env_updates,
    )


def _cmd_audit_atsc(args: argparse.Namespace) -> None:
    argv = [
        "--input-iq",
        args.input_iq,
        "--output-json",
        args.output_json,
    ]
    if args.fail_on_quality:
        argv.append("--fail-on-quality")
    _run_module("pilot_proxy.testbench.audit_atsc_signal", argv)


def _add_optional_arg(
    argv: list[str],
    flag: str,
    value: object | None,
) -> None:
    if value is not None:
        argv.extend([flag, str(value)])


def _cmd_check_layout(args: argparse.Namespace) -> None:
    profile = (
        load_receiver_profile(args.receiver_profile)
        if args.receiver_profile is not None
        else default_reference_receiver_profile(
            frame_size_samples=int(
                DEFAULT_FRAME_SIZE_SAMPLES
                if args.frame_size_samples is None
                else args.frame_size_samples
            ),
            num_input_streams=int(
                DEFAULT_NUM_INPUT_STREAMS
                if args.num_input_streams is None
                else args.num_input_streams
            ),
        )
    )
    stream_map = None if args.stream_map is None else load_stream_map(args.stream_map)
    frame_size_samples = int(
        profile.frame_size_samples
        if args.frame_size_samples is None
        else args.frame_size_samples
    )
    num_input_streams = int(
        profile.num_input_streams
        if args.num_input_streams is None
        else args.num_input_streams
    )
    if stream_map is not None:
        validate_integration_compatibility(profile=profile, stream_map=stream_map)
        num_input_streams = int(stream_map.num_streams)
    detector_window_samples = int(
        profile.detector_window_samples
        if args.detector_window_samples is None
        else args.detector_window_samples
    )
    check = layout_uint64_bound_check(
        frame_size_samples=frame_size_samples,
        detector_window_samples=detector_window_samples,
        num_input_streams=num_input_streams,
        num_selected_channels=int(args.num_selected_channels),
    )
    payload = {
        "schema_version": "pilotproxy_layout_check_v1",
        "receiver_profile": profile.to_dict(),
        "stream_map": None if stream_map is None else stream_map.to_dict(),
        "layout_check": check,
    }
    if args.output_json:
        write_json_strict(Path(args.output_json), payload, indent=2, sort_keys=True)
        print(f"Wrote {args.output_json}")
    print("detector_rows_per_frame, power_sum_fits_uint64, recommended_batching")
    print(
        f"{int(check['detector_rows_per_frame'])}, "
        f"{bool(check['power_sum_fits_uint64'])}, "
        f"{check['recommended_batching']}"
    )


def _cmd_check_profile(args: argparse.Namespace) -> None:
    profile = load_receiver_profile(args.receiver_profile)
    detector_core = (
        None
        if args.detector_core_profile is None
        else load_detector_core_profile(args.detector_core_profile)
    )
    stream_map = None if args.stream_map is None else load_stream_map(args.stream_map)
    validate_integration_compatibility(
        profile=profile,
        detector_core=detector_core,
        stream_map=stream_map,
    )
    payload = {
        "schema_version": "pilotproxy_profile_check_v1",
        "receiver_profile": profile.to_dict(),
        "detector_core_profile": (
            None if detector_core is None else detector_core.to_dict()
        ),
        "stream_map": None if stream_map is None else stream_map.to_dict(),
    }
    if args.output_json:
        write_json_strict(Path(args.output_json), payload, indent=2, sort_keys=True)
        print(f"Wrote {args.output_json}")
    print("receiver_profile_id, num_input_streams, frame_size_samples, nyquist_zone")
    print(
        f"{profile.receiver_profile_id}, {int(profile.num_input_streams)}, "
        f"{int(profile.frame_size_samples)}, {int(profile.nyquist_zone)}"
    )


def _cmd_make_weights(args: argparse.Namespace) -> None:
    profile = load_receiver_profile(args.receiver_profile)
    detector_core = load_detector_core_profile(args.detector_core_profile)
    physical_channels = parse_physical_channel_selection(
        physical_channels=args.physical_channel,
        physical_channel_range=args.physical_channel_range,
    )
    pilot_overrides_hz: dict[int, float] = {}
    for item in args.pilot_override or ():
        channel_text, _, hz_text = item.partition("=")
        if not hz_text:
            raise SystemExit(f"--pilot-override expects CH=HZ, got {item!r}")
        pilot_overrides_hz[int(channel_text)] = float(hz_text)
    manifest = write_weight_bank_from_receiver_profile(
        output_path=args.output,
        profile=profile,
        core=detector_core,
        physical_channels=physical_channels,
        weight_coordinate_system=args.weight_coordinate_system,
        pilot_overrides_hz=pilot_overrides_hz or None,
    )
    print(f"Wrote {args.output}")
    print(f"Wrote {args.output}.manifest.json")
    print("physical_channels, receiver_profile_hash")
    print(
        f"{','.join(str(channel) for channel in physical_channels)}, "
        f"{manifest['receiver_profile_hash']}"
    )
    _print_adaptive_reference_diagnostics(
        cast(Sequence[Mapping[str, Any]], manifest.get("target_reference_layout", ()))
    )


def _cmd_export_runtime_weight_bundle(args: argparse.Namespace) -> None:
    physical_channels = parse_physical_channel_selection(
        physical_channels=args.physical_channel,
        physical_channel_range=args.physical_channel_range,
    )
    outputs = export_runtime_weight_bundle(
        receiver_profile_path=Path(args.receiver_profile),
        detector_core_profile_path=Path(args.detector_core_profile),
        physical_channels=physical_channels,
        weight_coordinate_system=args.weight_coordinate_system,
        output_dir=Path(args.output_dir),
    )
    for label, path in outputs.items():
        print(f"{label}: {path}")


def _cmd_validate_runtime_weight_bundle(args: argparse.Namespace) -> None:
    report = validate_runtime_weight_bundle(
        bundle_dir=Path(args.bundle_dir),
        output_json=args.output_json,
    )
    print("valid, num_errors, bundle_dir", flush=True)
    print(
        f"{bool(report['valid'])}, {int(report['num_errors'])}, {report['bundle_dir']}",
        flush=True,
    )
    for error in report["errors"]:
        print(f"ERROR {error['check']}: {error['message']}", flush=True)
    if not report["valid"]:
        raise SystemExit(1)


def _cmd_fixed_words(args: argparse.Namespace) -> None:
    from pilot_proxy.fixed_word import words_from_inputs

    if args.output.exists():
        raise SystemExit(f"FAIL: {args.output} exists; a word table is never overwritten")
    try:
        table = words_from_inputs(args.inputs_dir, inputs=args.summed_inputs, worst_case=args.worst_case)
    except ValueError as exc:
        raise SystemExit(f"FAIL: {exc}") from exc
    write_json_strict(args.output, table)
    for channel, row in table["channels"].items():
        budget = {True: "within budget", False: "over budget", None: "no archive result"}[row["within_budget"]]
        print(f"channel {channel}: word {row['word_q16']} (eta {row['eta']:.4f}), set by the {row['set_by']} bound; "
              f"smaller shelf: {row['binding_test']} test; {budget}")


def _cmd_bind_fixed_words(args: argparse.Namespace) -> None:
    from pilot_proxy.fixed_word_bundle import bind_fixed_words

    try:
        summary = bind_fixed_words(bundle_dir=args.bundle_dir, words=args.words, reviewer=args.reviewer,
                                   epoch=args.epoch, control_word_q16=args.control_word_q16,
                                   output_dir=args.output_dir, qualify_report=args.qualify,
                                   allow_worst_case=args.allow_worst_case, allow_over_budget=args.allow_over_budget)
    except ValueError as exc:
        raise SystemExit(f"FAIL: {exc}") from exc
    print(json.dumps(summary, indent=2))


def _cmd_pathfinder_words(args: argparse.Namespace) -> None:
    from pilot_proxy.pathfinder_words import pathfinder_words

    runs = []
    for item in args.run:
        label, _, directory = item.partition("=")
        if not label or not directory:
            raise SystemExit(f"--run {item!r} must be LABEL=DIR")
        runs.append((label, Path(directory)))
    try:
        record = pathfinder_words(runs=runs, exported=args.exported, output=args.output)
    except ValueError as exc:
        raise SystemExit(f"FAIL: {exc}") from exc
    print(f"control quantile q = {record['control_quantile_q16']:.3f} over {record['control_night_frames']} "
          "night control frames")
    for label, row in record["per_run_rule"].items():
        print(f"  run {label} alone: q = {row['control_quantile_q16']}, words {row['words_q16']}")
    print(json.dumps({c: row["word_q16"] for c, row in record["channels"].items()}))


def _cmd_bind_pathfinder_words(args: argparse.Namespace) -> None:
    from pilot_proxy.pathfinder_words import bind_pathfinder_words

    try:
        summary = bind_pathfinder_words(exported=args.exported, words=args.words, report=args.report,
                                        epoch=args.epoch, purpose=args.purpose, out_parent=args.out_parent,
                                        reviewer=args.reviewer, summed_inputs=args.summed_inputs,
                                        input_counts=args.input_counts, rehearsal=args.rehearsal)
    except ValueError as exc:
        raise SystemExit(f"FAIL: {exc}") from exc
    print(json.dumps(summary, indent=2))
    print(Path(summary["bundle_dir"]).name)


def _cmd_list_channels(args: argparse.Namespace) -> None:
    weights = DetectorWeightBank(explicit_path=args.weights_path)
    layouts: list[Mapping[str, Any]] = []
    print(
        "physical_channel,pilot_mhz,coarse_channel_index,"
        "adaptive_reference_placement"
    )
    for channel in weights.supported_physical_channels():
        layout = weights.layout_for_physical_channel(channel)
        layouts.append(cast(Mapping[str, Any], layout))
        coarse_channel_index = cast(int, layout["coarse_channel_index"])
        adaptive_reference_placement = cast(
            bool,
            layout.get("adaptive_reference_placement", False),
        )
        print(
            f"{channel},"
            f"{physical_channel_to_pilot_hz(channel) / HZ_PER_MHZ:.6f},"
            f"{int(coarse_channel_index)},"
            f"{bool(adaptive_reference_placement)}"
        )
    _print_adaptive_reference_diagnostics(layouts)


def _print_adaptive_reference_diagnostics(
    layouts: Sequence[Mapping[str, Any]],
) -> None:
    for layout in layouts:
        if not bool(layout.get("adaptive_reference_placement", False)):
            continue
        channel = layout.get("physical_channel", "?")
        coarse = layout.get("coarse_channel_index", "?")
        status = str(layout.get("reference_placement_status", "unknown"))
        reason = str(layout.get("reference_placement_reason", "unknown"))
        lower = layout.get("lower_reference_offset_bins", "?")
        upper = layout.get("upper_reference_offset_bins", "?")
        details: list[str] = []
        if bool(layout.get("lower_reference_edge_wrapped", False)):
            details.append("lower_reference=edge_wrapped")
        if bool(layout.get("upper_reference_edge_wrapped", False)):
            details.append("upper_reference=edge_wrapped")
        if details and "frame_origin_description" not in layout:
            # A manifest written before the origin description was recorded
            # gets a note on the wrap, since "edge" alone would read as the
            # channel edge.
            details.append(
                "edge_wrapped=wrap across the baseband-frame origin nu=0 "
                "(the coarse-channel center/DC for a center-at-DC profile, "
                "not the channel edge)"
            )
        if bool(layout.get("lower_reference_dc_shifted", False)):
            details.append("lower_reference=dc_shifted")
        if bool(layout.get("upper_reference_dc_shifted", False)):
            details.append("upper_reference=dc_shifted")
        warning = str(layout.get("placement_warnings", "")).strip()
        detail_text = f"; {'; '.join(details)}" if details else ""
        warning_text = f"; warning={warning}" if warning else ""
        print(
            "NOTE adaptive reference placement: "
            f"physical_channel={channel}, coarse_channel_index={coarse}, "
            f"status={status}, reason={reason}, "
            f"lower_reference_offset_bins={lower}, "
            f"upper_reference_offset_bins={upper}"
            f"{detail_text}{warning_text}",
            file=sys.stderr,
        )
    _print_channel_edge_diagnostics(layouts)


def _reference_crosses_channel_edge(
    layout: Mapping[str, Any], side: str
) -> bool:
    """True when a reference was requested more than fs/2 from the channel center.

    Manifests that record ``*_crosses_channel_edge`` are read directly. In an
    older manifest the stored reference offset is the circular (aliased)
    offset, so it differs from ``target_offset_hz`` plus the reference's
    relative offset only when the request crossed the physical coarse-channel
    edge.
    """
    key = f"{side}_reference_crosses_channel_edge"
    if key in layout:
        return bool(layout[key])
    try:
        target = float(layout["target_offset_hz"])
        relative = float(layout[f"{side}_reference_relative_to_target_hz"])
        stored = float(layout[f"{side}_reference_offset_hz"])
    except (KeyError, TypeError, ValueError):
        return False
    return abs((target + relative) - stored) > 1.0


def _print_channel_edge_diagnostics(
    layouts: Sequence[Mapping[str, Any]],
) -> None:
    for layout in layouts:
        crossing = [
            side
            for side in ("lower", "upper")
            if _reference_crosses_channel_edge(layout, side)
        ]
        if not crossing:
            continue
        channel = layout.get("physical_channel", "?")
        coarse = layout.get("coarse_channel_index", "?")
        note = str(layout.get("channel_edge_notes", "")).strip()
        note_text = f"; {note}" if note else ""
        print(
            "NOTE reference beyond coarse-channel half-width: "
            f"physical_channel={channel}, coarse_channel_index={coarse}, "
            f"references={','.join(crossing)}; the reference aliases to the "
            "opposite channel edge and samples the channelizer roll-off "
            "(placement unchanged; detection arithmetic unaffected)"
            f"{note_text}",
            file=sys.stderr,
        )


def _cmd_replay_fine_capture(args: argparse.Namespace) -> None:
    from pilot_proxy.capture_replay import write_replay

    try:
        report = write_replay(args.plan, args.output_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Replay written to {args.output_dir}: {report['status']}; {report['invalid_rows']} invalid rows retained.")
    if not report["product_agreement"]:
        raise SystemExit(1)


def _cmd_validate_fine_capture_replay(args: argparse.Namespace) -> None:
    from pilot_proxy.capture_replay import validate_replay

    try:
        report = validate_replay(args.replay_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Replay identities and calculations verified: {report['status']}.")
    if not report["product_agreement"]:
        raise SystemExit(1)




def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run PilotProxy detector, validation, and CHIME workflows.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    from pilot_proxy import __version__

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def _add_command(name: str, summary: str) -> argparse.ArgumentParser:
        # One string is both the one-liner in `pilot-proxy --help` and
        # the description at the top of `pilot-proxy <command> --help`.
        return subparsers.add_parser(name, help=summary, description=summary)

    gen = _add_command(
        "generate-atsc",
        "Generate a reference ATSC 8-VSB IQ capture (and transport stream) "
        "with GNU Radio.",
    )
    gen.add_argument(
        "--output-iq",
        default=str(GENERATED_DIR / "atsc" / "atsc_8vsb_complex64.cfile"),
    )
    gen.add_argument(
        "--output-ts",
        default=str(GENERATED_DIR / "atsc" / "atsc_test_pattern.ts"),
    )
    gen.add_argument(
        "--num-iq-samples", type=int, default=DEFAULT_CLEAN_ATSC_IQ_SAMPLES
    )
    gen.add_argument("--num-ts-packets", type=int, default=DEFAULT_TS_PACKETS)
    gen.add_argument("--seed", type=int, default=DEFAULT_GENERATOR_SEED)
    gen.add_argument(
        "--gnuradio-python",
        default=DEFAULT_GNURADIO_PYTHON,
        help="Python executable that can import GNU Radio.",
    )
    gen.add_argument(
        "--python-user-site",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow the GNU Radio Python to load user-site packages.",
    )
    gen.set_defaults(func=_cmd_generate_atsc)

    audit = _add_command(
        "audit-atsc",
        "Verify a generated IQ capture: pilot frequency and level, occupied "
        "bandwidth, shelf flatness, edge rolloff.",
    )
    audit.add_argument(
        "--input-iq",
        default=str(GENERATED_DIR / "atsc" / "atsc_8vsb_complex64.cfile"),
    )
    audit.add_argument(
        "--output-json",
        default=str(GENERATED_DIR / "atsc" / "atsc_waveform_audit.json"),
    )
    audit.add_argument(
        "--fail-on-quality",
        action="store_true",
        help="Exit non-zero if any waveform quality check fails.",
    )
    audit.set_defaults(func=_cmd_audit_atsc)

    channels = _add_command(
        "list-channels",
        "List the ATSC channels present in a weight bank (CSV on stdout).",
    )
    channels.add_argument("--weights-path", default=str(DEFAULT_WEIGHTS_PATH))
    channels.set_defaults(func=_cmd_list_channels)

    check_profile = _add_command(
        "check-profile",
        "Validate a receiver-profile JSON (and optional stream map) against "
        "the detector-core contract.",
    )
    check_profile.add_argument("--receiver-profile", required=True,
                               help="Receiver-profile JSON to validate.")
    check_profile.add_argument(
        "--detector-core-profile",
        default=str(DEFAULT_DETECTOR_CORE_PROFILE),
    )
    check_profile.add_argument("--stream-map", default=None)
    check_profile.add_argument("--output-json", default=None)
    check_profile.set_defaults(func=_cmd_check_profile)

    check_layout = _add_command(
        "check-layout",
        "Report the detector row layout and the uint64 accumulator-bound "
        "check for a frame geometry.",
    )
    check_layout.add_argument("--receiver-profile", default=None)
    check_layout.add_argument("--stream-map", default=None)
    check_layout.add_argument(
        "--frame-size-samples",
        dest="frame_size_samples",
        type=int,
        default=None,
    )
    check_layout.add_argument(
        "--num-input-streams",
        dest="num_input_streams",
        type=int,
        default=None,
    )
    check_layout.add_argument(
        "--num-selected-channels",
        type=int,
        default=1,
    )
    check_layout.add_argument(
        "--detector-window-samples",
        type=int,
        default=None,
        help="Detector-window samples; defaults to the receiver profile's "
             "declared value.",
    )
    check_layout.add_argument("--output-json", default=None)
    check_layout.set_defaults(func=_cmd_check_layout)

    make_weights = _add_command(
        "make-weights",
        "Generate a packed int4 detector weight bank from a receiver profile.",
    )
    make_weights.add_argument("--receiver-profile", required=True,
                              help="Receiver-profile JSON describing the "
                                   "channelizer geometry.")
    make_weights.add_argument(
        "--detector-core-profile",
        default=str(DEFAULT_DETECTOR_CORE_PROFILE),
    )
    make_weights.add_argument(
        "--physical-channel",
        type=int,
        action="append",
        default=None,
        help="ATSC physical channel to include. Repeat as needed.",
    )
    make_weights.add_argument(
        "--physical-channel-range",
        default=None,
        help="Inclusive range like 14:36, comma list, or single channel.",
    )
    make_weights.add_argument(
        "--weight-coordinate-system",
        type=normalize_weight_coordinate_system,
        choices=[
            WEIGHT_COORDINATE_POST_NYQUIST_ZONE,
            WEIGHT_COORDINATE_RAW_INPUT,
        ],
        required=True,
        help=(
            "Coordinate convention used to generate the weights. Use "
            "post_nyquist_zone_normalization for detector-coordinate weights "
            "(input windows of a mirrored, even-zone channel time-reversed "
            "first), or raw_input_frequency_coordinate for native "
            "receiver-coordinate weights."
        ),
    )
    make_weights.add_argument(
        "--pilot-override",
        action="append",
        default=None,
        metavar="CH=HZ",
        help="Build a channel's template at a measured carrier instead of the nominal ATSC "
        "pilot, e.g. 33=584305600. The manifest keeps the nominal pilot as the key. Repeat as needed.",
    )
    make_weights.add_argument("--output", required=True,
                              help="Output path for the packed weight bank "
                                   "(.bin); a .manifest.json is written "
                                   "beside it.")
    make_weights.set_defaults(func=_cmd_make_weights)

    export_bundle = _add_command(
        "export-runtime-weight-bundle",
        "Export the compact runtime bundle (weights plus manifests) for "
        "deployment handoff.",
    )
    export_bundle.add_argument("--receiver-profile", required=True,
                               help="Receiver-profile JSON describing the "
                                    "channelizer geometry.")
    export_bundle.add_argument(
        "--detector-core-profile",
        default=str(DEFAULT_DETECTOR_CORE_PROFILE),
    )
    export_bundle.add_argument(
        "--weight-coordinate-system",
        type=normalize_weight_coordinate_system,
        choices=[
            WEIGHT_COORDINATE_POST_NYQUIST_ZONE,
            WEIGHT_COORDINATE_RAW_INPUT,
        ],
        required=True,
    )
    export_bundle.add_argument(
        "--physical-channel",
        type=int,
        action="append",
        default=None,
        help="ATSC physical channel to include. Repeat as needed.",
    )
    export_bundle.add_argument(
        "--physical-channel-range",
        default=None,
        help="Inclusive range like 14:36, comma list, or single channel.",
    )
    export_bundle.add_argument("--output-dir", required=True,
                               help="Directory to write the runtime bundle "
                                    "into.")
    export_bundle.set_defaults(func=_cmd_export_runtime_weight_bundle)

    validate_bundle = _add_command(
        "validate-runtime-weight-bundle",
        "Re-validate a bundle directory written by "
        "export-runtime-weight-bundle.",
    )
    validate_bundle.add_argument("--bundle-dir", type=Path, required=True,
                                 help="Bundle directory to validate.")
    validate_bundle.add_argument("--output-json", type=Path, default=None)
    validate_bundle.set_defaults(func=_cmd_validate_runtime_weight_bundle)


    words = _add_command(
        "fixed-words",
        "Write the fixed word of each channel from the tolerance, the coupling and the detector geometry.",
    )
    words.add_argument("--inputs-dir", type=Path, required=True,
                       help="Directory of coupling.json, second_test.json, power_limits.json, pilot_passband.json and "
                            "null_level.json, as tools/build_fixed_word_inputs.py writes them.")
    words.add_argument("--summed-inputs", type=int, required=True, help="Inputs the detector sums (2048 on CHIME).")
    words.add_argument("--worst-case", action="store_true",
                       help="Words of every channel as if it failed the phase call (f_c = 1, second test kept).")
    words.add_argument("--output", type=Path, required=True, help="New word table (JSON).")
    words.set_defaults(func=_cmd_fixed_words)

    bind = _add_command(
        "bind-fixed-words",
        "Bind the fixed words of a word table into an exported bundle: detect-only, or qualified for masking "
        "with --qualify.",
    )
    bind.add_argument("--bundle-dir", type=Path, required=True,
                      help="Bundle from export-runtime-weight-bundle: the channels to mask and the control.")
    bind.add_argument("--words", type=Path, required=True, help="Word table from pilot-proxy fixed-words.")
    bind.add_argument("--reviewer", required=True, help="Person who chose the channels to mask.")
    bind.add_argument("--epoch", required=True, help="Label of the inputs the words were set from.")
    bind.add_argument("--control-word-q16", type=int, required=True,
                      help="Word of the control, recorded; it masks only with Kotekan's mask_control.")
    bind.add_argument("--output-dir", type=Path, required=True, help="New bundle directory.")
    bind.add_argument("--qualify", type=Path, default=None, metavar="REPORT",
                      help="Qualify the bound channels for masking with the report of their detect-only run; its "
                           "SHA-256 goes into mask_qualification. Without it the bundle is detect-only.")
    bind.add_argument("--allow-worst-case", action="store_true",
                      help="Bind a --worst-case table (every channel at f_c = 1); recorded in each fixed_word record.")
    bind.add_argument("--allow-over-budget", action="store_true",
                      help="Bind channels over budget, without an archive result, or whose word keeps under 1/B of "
                           "noise-only frames; recorded in each fixed_word record.")
    bind.set_defaults(func=_cmd_bind_fixed_words)

    pf_words = _add_command(
        "pathfinder-words",
        "Set the Pathfinder words from a detect-only record: the 0.99 quantile of the channel-37 control's night "
        "keep words, scaled by mu0.",
    )
    pf_words.add_argument("--run", action="append", required=True, metavar="LABEL=DIR",
                          help="A recording: its label and a directory of dtv_stat files, one acquisition or a "
                               "folder of acquisitions (acq_*). Repeat for each run; the runs are pooled.")
    pf_words.add_argument("--exported", type=Path, required=True,
                          help="Pending bundle from export-runtime-weight-bundle; its null_power_ratio is mu0.")
    pf_words.add_argument("--output", type=Path, required=True, help="New words record (JSON).")
    pf_words.set_defaults(func=_cmd_pathfinder_words)

    pf_bind = _add_command(
        "bind-pathfinder-words",
        "Bind the words of pathfinder-words into a pending Pathfinder export, named <purpose>-<digest>.",
    )
    pf_bind.add_argument("--exported", type=Path, required=True,
                         help="Pending bundle from export-runtime-weight-bundle (channels 18, 24, 29 and 37), the "
                              "one the words were set from.")
    pf_bind.add_argument("--words", type=Path, required=True, help="Words record from pilot-proxy pathfinder-words.")
    pf_bind.add_argument("--report", type=Path, required=True,
                         help="Report of the record's check at these words, the check.json of "
                              "tools/check_pathfinder_dtv_run.py --words; its SHA-256 is recorded on every "
                              "channel and in mask_qualification.")
    pf_bind.add_argument("--epoch", required=True, help="Label of the record the words come from.")
    pf_bind.add_argument("--reviewer", default="",
                         help="Person who qualifies channels 18, 24 and 29 for masking. Without it the bundle is "
                              "detect-only.")
    pf_inputs = pf_bind.add_mutually_exclusive_group(required=True)
    pf_inputs.add_argument("--summed-inputs", type=int, help="summed_inputs of every channel, a given value.")
    pf_inputs.add_argument("--input-counts", type=Path, nargs="+",
                           help=".npz files of tools/pathfinder_input_counts.py; summed_inputs is the median "
                                "good-input count per frame.")
    pf_bind.add_argument("--purpose", required=True, help="Bundle name before the digest, e.g. pathfinder-p1-sweep.")
    pf_bind.add_argument("--out-parent", type=Path, required=True, help="Directory the new bundle is written in.")
    pf_bind.add_argument("--rehearsal", action="store_true", help="Mark the bundle a rehearsal, not for use.")
    pf_bind.set_defaults(func=_cmd_bind_pathfinder_words)

    fine_capture = _add_command(
        "replay-fine-capture",
        "Replay declared native voltage captures and export exact fine scores with validity.",
    )
    fine_capture.add_argument("--plan", type=Path, required=True)
    fine_capture.add_argument("--output-dir", type=Path, required=True,
                              help="New evidence directory; existing outputs are never overwritten.")
    fine_capture.set_defaults(func=_cmd_replay_fine_capture)

    validate_capture = _add_command(
        "validate-fine-capture-replay",
        "Authenticate and recompute a fine capture replay.",
    )
    validate_capture.add_argument("--replay-dir", type=Path, required=True)
    validate_capture.set_defaults(func=_cmd_validate_fine_capture_replay)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # A detached launcher (``nohup cmd &`` in a script) starts the process
    # with SIGINT ignored, and Python keeps that setting. An interrupt is then
    # lost and a long run cannot be stopped, so the default handler is
    # restored here.
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
