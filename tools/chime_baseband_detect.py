#!/usr/bin/env python3
"""Run the DTV detector offline on CHIME baseband captures and decide each block at the bundle's fixed words.

    chime_baseband_detect.py --captures <baseband_raw_<event> or astro_<event>> \
        --bundle-dir <kotekan>/config/chime/dtv_bundles/chime-fixed-word-e54db645 --output report.json

A capture is one file per event and frequency: the raw file of BasebandWriter (baseband_<event>_<freq_id>.data,
slots of 512 samples x 2048 inputs) or its baseband_archiver archive (baseband_<event>_<freq_id>.h5). Each whole
16384-sample block from a multiple of 16384 goes through the stage's packing and the CPU reference of the
statistic, and its [n_peak, d_rho] is decided at the channel's word (1 keeps). Blocks the capture cuts are listed
as partial. pilot_proxy.chime.baseband_detect gives the sources of each fact.

Without --bad-inputs every input is summed, and each capture's problems say that the live detector, which zeroes
the inputs bufferBadInputs flags, can decide otherwise. --bad-inputs lists the inputs to zero in the capture's input
order (the F-engine stream). Kotekan's bad_inputs config list is in cylinder order: do not paste it here.

A capture that is there as a raw file and as an archive is read once, from the raw file, or from the archive when
the raw file cannot be read. A file that cannot be read is listed with the error and the others are run. Prefer the
raw files: the archive of a raw file with lost slots is also short at its end.

A freq_id that was asked for (--freq-ids, or by default every channel of the bundle) and has no capture file is
listed in the summary as freq_ids_without_capture and printed.

Exit status: 0 when at least one block was evaluated, 2 when none was.
"""
import argparse
import json
import sys

from pilot_proxy.chime.baseband import FILE_NAME, SLOT_SAMPLES, capture_files, freq_mhz, prefer_raw, read_capture
from pilot_proxy.chime.baseband_detect import detect, summarize
from pilot_proxy.pathfinder_baseband import load_bundle


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--captures", nargs="+", required=True, help="capture files, directories or globs")
    parser.add_argument("--bundle-dir", required=True, help="the CHIME runtime bundle (chime_freq_id, 128-sample "
                                                            "windows)")
    parser.add_argument("--freq-ids", help="comma-separated freq_ids to run (default: the bundle's channels)")
    parser.add_argument("--bad-inputs",
                        help="comma-separated inputs the detector zeroes, in the capture's input order (the F-engine "
                             "stream); Kotekan's bad_inputs config list is in cylinder order and cannot be pasted "
                             "here")
    parser.add_argument("--grid-phase", type=int, default=0,
                        help="blocks start at fpga_seq_num = this modulo 16384 (default 0)")
    parser.add_argument("--slot-samples", type=int, default=SLOT_SAMPLES,
                        help=f"samples per slot of a raw file (default {SLOT_SAMPLES})")
    parser.add_argument("--output", help="write the report as JSON")
    return parser.parse_args(argv)


def _ints(text):
    return [int(v) for v in text.split(",") if v.strip()] if text else []


def main(argv=None):
    args = parse_args(argv)
    try:
        channels = load_bundle(args.bundle_dir, namespace="chime_freq_id", window_samples=128)
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"{args.bundle_dir}: not a CHIME runtime bundle: {error}")
    freq_ids = _ints(args.freq_ids) or sorted(channels)
    try:
        paths, archives = prefer_raw(capture_files(args.captures, freq_ids))
    except ValueError as error:
        sys.exit(str(error))
    if not paths:
        sys.exit(f"no capture file of freq_ids {freq_ids} in {args.captures}")
    captures, blocks = [], []
    while paths:
        path = paths.pop(0)
        try:
            capture = read_capture(path, args.slot_samples)
            notes = []
            if capture["problems"]:                          # a raw file cut short can hold less than its archive
                for archive in list(archives.get(path, [])):
                    try:
                        other = read_capture(archive, args.slot_samples)
                    except (OSError, KeyError, ValueError, MemoryError):
                        continue
                    if other["present"].sum() > capture["present"].sum():
                        notes.append(f"{path} holds {int(capture['present'].sum())} samples, fewer than its archive "
                                     f"{archive} ({int(other['present'].sum())}): the archive was read")
                        archives[path].remove(archive)
                        capture = other
            summary, rows = detect(capture, channels, _ints(args.bad_inputs), args.grid_phase)
            summary["problems"] += notes
        except (OSError, KeyError, ValueError, MemoryError) as error:
            summary, rows = not_read(path, error), []
            paths = archives.pop(path, []) + paths           # the archive of a raw file that cannot be read
        summary["problems"] += [f"{archive} is the archive of this capture and was not read"
                                for archive in archives.get(path, [])]
        captures.append(summary)
        blocks.extend(rows)
    summary = summarize(blocks)
    have = {capture["freq_id"] for capture in captures}
    summary["freq_ids_without_capture"] = [f for f in freq_ids if f not in have]
    report = dict(summary=summary, captures=captures, blocks=blocks,
                  inputs=dict(captures=args.captures, bundle_dir=args.bundle_dir, freq_ids=freq_ids,
                              bad_inputs=_ints(args.bad_inputs), grid_phase=args.grid_phase))
    if args.output:
        with open(args.output, "w") as out:
            json.dump(report, out, indent=1)
            out.write("\n")
    print_report(report)
    return 0 if summary["blocks_evaluated"] else 2


def not_read(path, error):
    """Return the summary of a capture file that could not be read, with the event and frequency of its name."""
    match = FILE_NAME.match(path.name)
    return dict(file=str(path), event_id=int(match["event"]), freq_id=int(match["freq"]),
                freq_mhz=freq_mhz(match["freq"]), read=False, problems=[f"not read: {error}"])


def print_report(report):
    for capture in report["captures"]:
        if capture.get("read") is False:
            print(f"{capture['file']}: event {capture['event_id']} freq_id {capture['freq_id']} "
                  f"({capture['freq_mhz']:.4f} MHz)")
        else:
            print(f"{capture['file']}: event {capture['event_id']} freq_id {capture['freq_id']} "
                  f"({capture['freq_mhz']:.4f} MHz, ch{capture['channel']}, word {capture['word_q16']}), samples "
                  f"[{capture['start_seq']}, {capture['stop_seq']}), first sample {capture['time0_utc']}")
        for problem in capture["problems"]:
            print(f"  {problem}")
    print(f"{'freq_id':>7} {'ch':>3} {'fpga_seq_num':>14} {'utc':<32} {'n_peak':>20} {'d_rho':>20} "
          f"{'ratio_q16':>10} {'word':>6}  status")
    for block in report["blocks"]:
        if block["status"] == "partial":
            print(f"{block['freq_id']:>7} {block['channel']:>3} {block['fpga_seq_num']:>14} {block['utc'] or '':<32} "
                  f"{'':>20} {'':>20} {'':>10} {'':>6}  partial ({block['samples_in_capture']} samples)")
            continue
        ratio = "" if block["ratio_q16"] is None else f"{block['ratio_q16']:.0f}"
        print(f"{block['freq_id']:>7} {block['channel']:>3} {block['fpga_seq_num']:>14} {block['utc'] or '':<32} "
              f"{block['n_peak']:>20} {block['d_rho']:>20} {ratio:>10} {block['word_q16']:>6}  {block['status']}")
    summary = report["summary"]
    for freq_id, row in summary["by_freq_id"].items():
        print(f"freq_id {freq_id} (ch{row['channel']}): kept {row['kept']}, flagged {row['flagged']}, "
              f"no decision {row['no_decision']}, partial {row['partial']}")
    print(f"blocks evaluated {summary['blocks_evaluated']}, kept {summary['blocks_kept']}, flagged "
          f"{summary['blocks_flagged']}, no decision {summary['blocks_no_decision']}, partial blocks dropped "
          f"{summary['partial_blocks_dropped']}")
    if summary["freq_ids_without_capture"]:
        print(f"no capture file for freq_ids {summary['freq_ids_without_capture']}")


if __name__ == "__main__":
    sys.exit(main())
