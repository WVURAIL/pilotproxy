#!/usr/bin/env python3
"""Replay Pathfinder baseband dumps through the detector and compare each block with the live dtv_stat.

    pathfinder_baseband_replay.py --dumps /mnt/cs00/data/baseband_raw/baseband_raw_<event> \
        --dtv /mnt/cs00/data/dtv --bundle-dir <bundle> --vis <vis files of the run> --output report.json

The pilot frequencies of the bundle are read from the dumps (baseband_<event>_<freq_id>.data). Each detector block
the dump holds whole goes through the stage's packing and the CPU reference of the statistic, and its
[n_peak, d_rho] must equal the dtv_stat row Kotekan recorded for the block, bit for bit. The blocks start where the
recorded dtv_stat blocks start; a block the dump holds only in part is dropped and listed.

The live detector packs the inputs bufferBadInputs marks bad as zero. Give the mask it used: --vis reads it block by
block from the visibility files (bad_feed_mask group), --bad-inputs lists the bad inputs (p * 64 + d) of a constant
mask, and --all-inputs sums every input, as the stage does without bf_mask_name.

Exit status: 0 when every compared block matches, 1 on any mismatch, 2 when no block could be compared.
"""
import argparse
import json
import sys

from pilot_proxy.pathfinder_baseband import (
    BLOCK_SAMPLES,
    constant_mask,
    dump_files,
    live_rows,
    load_bundle,
    read_dump,
    replay,
    vis_mask,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dumps", nargs="+", required=True, help="dump files or directories (baseband_raw_<event>)")
    parser.add_argument("--dtv", nargs="+", required=True, help="dtv_stat files or directories, as recv wrote them")
    parser.add_argument("--bundle-dir", required=True, help="the runtime bundle the run used")
    masks = parser.add_mutually_exclusive_group(required=True)
    masks.add_argument("--vis", nargs="+", help="visibility files or globs with the run's bad_feed_mask")
    masks.add_argument("--bad-inputs", help="comma-separated bad inputs (p * 64 + d) of a constant mask")
    masks.add_argument("--all-inputs", action="store_true", help="sum every input (no bad feed mask)")
    parser.add_argument("--freq-ids", help="comma-separated freq_ids to check (default: the bundle's channels)")
    parser.add_argument("--output", help="write the report as JSON")
    parser.add_argument("--show", type=int, default=20, help="blocks listed per status (default 20)")
    return parser.parse_args(argv)


def _ints(text):
    return [int(v) for v in text.split(",") if v.strip()] if text else []


def main(argv=None):
    args = parse_args(argv)
    channels = load_bundle(args.bundle_dir)
    freq_ids = _ints(args.freq_ids) or sorted(channels)
    paths = dump_files(args.dumps, freq_ids)
    if not paths:
        sys.exit(f"no dump file of freq_ids {freq_ids} in {args.dumps}")
    dumps = [read_dump(p) for p in paths]
    start = min(d.start_seq for d in dumps)
    stop = max(d.stop_seq for d in dumps)
    live = live_rows(args.dtv, freq_ids, (start - BLOCK_SAMPLES, stop))
    if args.vis:
        mask, mask_source = vis_mask(args.vis, freq_ids), "visibility files: " + " ".join(args.vis)
    else:
        bad = _ints(args.bad_inputs)
        mask, mask_source = constant_mask(bad), f"constant, bad inputs {bad}" if bad else "every input"
    report = replay(dumps, channels, live, mask)
    report["inputs"] = dict(dumps=args.dumps, dtv=args.dtv, bundle_dir=args.bundle_dir, mask=mask_source,
                            freq_ids=freq_ids)
    if args.output:
        with open(args.output, "w") as out:
            json.dump(report, out, indent=1)
            out.write("\n")
    print_report(report, args.show)
    summary = report["summary"]
    if summary["blocks_mismatched"]:
        return 1
    return 0 if summary["blocks_compared"] else 2


def print_report(report, show):
    summary = report["summary"]
    print(f"mask: {report['inputs']['mask']}")
    for dump in report["dumps"]:
        print(f"{dump['file']}: event {dump['event_id']} freq_id {dump['freq_id']}, samples "
              f"[{dump['start_seq']}, {dump['stop_seq']}), {dump['slots']} slots")
        for problem in dump["problems"]:
            print(f"  {problem}")
    by_status = {}
    for block in report["blocks"]:
        by_status.setdefault(block["status"], []).append(block)
    for status in ("mismatched", "partial", "no_live_row", "missing_live_block", "not_evaluated_live", "no_mask"):
        listed = by_status.get(status, [])
        if not listed:
            continue
        print(f"{status}: {len(listed)} blocks")
        for block in listed[:show]:
            values = "".join(f" {key} {block[key]}" for key in ("offline", "live", "samples_in_dump") if key in block)
            print(f"  freq_id {block['freq_id']} (ch{block['channel']}) seq {block['fpga_seq_num']}:{values}")
    print(f"blocks compared {summary['blocks_compared']} of {summary['whole_blocks']} whole blocks"
          f"{'' if summary['complete'] else ' (INCOMPLETE: the agreement covers the compared blocks only)'}, "
          f"matched {summary['blocks_matched']}, mismatched {summary['blocks_mismatched']}, partial blocks dropped "
          f"{summary['partial_blocks_dropped']}")


if __name__ == "__main__":
    sys.exit(main())
