#!/usr/bin/env python3
"""Check a Pathfinder DTV run from the recv node's files.

    check_pathfinder_dtv_run.py --dtv-dir /mnt/cs00/data/dtv --bundle-dir <bundle> \
        --vis-dir /mnt/cs00/data/kotekan_vis_files/subset/acq_<...> --output-dir check

For each channel: windows and gaps, missing blocks, valid tests, masked percent and the
visibilities' frac_dtv_mask_enabled. The masked percent of every channel by UTC hour, from the
window times recv writes (fpga_seq_time_nsec), goes to masked_by_hour.csv and a figure. A window
without a recorded time is left out of it and counted (windows_without_time).
A fine_decision_v3 channel of the bundle is decided from its dtv_stat rows at the word N2 applies
(the control at its own word, so its false alarms show), since its dtv_mask rows hold 0. Such a
channel with no dtv_stat rows is reported with an error, as is any channel with no windows or no present block,
and the exit status is then 1 with a FAIL: line. When no channel has a window, nothing was compared: FAIL: and
exit status 2. A --vis-dir without vis_*.h5 files is refused (exit status 1).
With --words, the channels of a pathfinder-words record are decided at its words instead, and their rows of
check.json name the record (words_sha256) and the SHA-256 of every dtv_stat file read (dtv_stat_sha256). That
check.json is the --report of pilot-proxy bind-pathfinder-words, which needs those to be the record's files.
Reads per-window or combined files (combine_pathfinder_dtv_run.py). Needs numpy, h5py, hdf5plugin and pilot-proxy.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

import h5py
import hdf5plugin  # noqa: F401  (registers the bitshuffle filter)
import numpy as np

from pilot_proxy.fine_decision import MISSING_ROW, masks_from_stat
from pilot_proxy.run_files import iter_windows, read_attrs, v3_words, windows

SAMPLE_NS = 5120
BLOCK_SAMPLES = 8192
FREQ_WIDTH_MHZ = 0.1953125
# freq_id: ATSC channel
PILOTS = {2531: 18, 2715: 24, 2869: 29, 3115: 37}


def product_files(dtv_dir, product):
    """The recv files (one frame or several) and combined files of one product under dtv_dir."""
    return sorted(glob.glob(os.path.join(dtv_dir, "**", f"dtv_{product}.*.h5"), recursive=True))


def collect(dtv_dir, product, channels):
    """Return {channel: {window seq: per-block array}} for one product.

    A window read twice, from a per-window and a combined file, is kept once. Two different windows with one
    fpga_seq_num, as two acquisitions on either side of an F-engine resync give, stop the check: one window
    would silently replace the other.
    """
    found, origin = defaultdict(dict), {}
    for path in product_files(dtv_dir, product):
        for attrs, data in iter_windows(path):
            coarse = [int(c) for c in attrs.get("coarse_freq", [])]
            seq = int(attrs["fpga_seq_num"])
            for channel in channels:
                if channel in coarse:
                    # a copy, so the window's other channels are freed (a view keeps the whole window)
                    rows = data[:, coarse.index(channel)].copy()
                    held = found[channel].get(seq)
                    if held is not None and not np.array_equal(held, rows):
                        sys.exit(f"dtv_{product} windows at fpga_seq_num {seq} differ between {origin[channel, seq]} "
                                 f"and {path} (an F-engine resync?); check each acquisition with its own --dtv-dir")
                    found[channel][seq], origin[channel, seq] = rows, path
    return found


def window_times(dtv_dir):
    """Return {window seq: UNIX ns of its first block} from the dtv_mask and dtv_stat files that record it."""
    times = {}
    for product in ("mask", "stat"):
        for path in product_files(dtv_dir, product):
            for spec in windows(path):
                attrs = read_attrs(spec)
                if "fpga_seq_time_nsec" in attrs:
                    times[int(attrs["fpga_seq_num"])] = int(attrs["fpga_seq_time_nsec"])
    return times


def masked_by_hour(masks, times):
    """Return {utc hour: (masked blocks, present blocks)} for one channel."""
    counts = defaultdict(lambda: [0, 0])
    for seq, mask in masks.items():
        if seq not in times:
            continue
        hours = ((times[seq] + np.arange(mask.size) * BLOCK_SAMPLES * SAMPLE_NS) // 3_600_000_000_000) % 24
        present = mask != -1
        for hour in np.unique(hours[present]):
            at = present & (hours == hour)
            counts[int(hour)][0] += int(np.count_nonzero(mask[at] == 1))
            counts[int(hour)][1] += int(np.count_nonzero(at))
    return {hour: tuple(value) for hour, value in sorted(counts.items())}


def plot_by_hour(by_hour, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for channel, counts in by_hour.items():
        if counts:
            hours = list(counts)
            ax.plot(hours, [100.0 * m / p for m, p in counts.values()], "o-", ms=4,
                    label=f"freq_id {channel} (ATSC {PILOTS.get(channel, '?')})")
    ax.set(xlabel="UTC hour", ylabel="masked percent", xlim=(-0.5, 23.5), ylim=(-2, 102), xticks=range(0, 24, 2))
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def v3_support(stat):
    """Return fine-support rows for a v3 channel: 1 decided, 0 no decision (d_rho = 0), -1 not tested."""
    d = stat[:, 1]
    valid = np.where(d > 0, 1, 0)
    valid[d == np.uint64(MISSING_ROW)] = -1
    return np.stack([valid, np.full(len(valid), 128)], axis=1)


def vis_fractions(vis_dir, channels):
    """Return the mean frac_dtv_mask_enabled of each channel over the visibility files."""
    sums, counts = defaultdict(float), defaultdict(int)
    for path in sorted(glob.glob(os.path.join(vis_dir, "vis_*.h5"))):
        with h5py.File(path, "r") as handle:
            ids = np.rint(handle["index_map/freq"]["centre"] / FREQ_WIDTH_MHZ).astype(int)
            frac = handle["frac_dtv_mask_enabled"][()]
        for channel in channels:
            rows = np.flatnonzero(ids == channel)
            if rows.size:
                sums[channel] += float(frac[rows].sum())
                counts[channel] += frac[rows].size
    return {c: sums[c] / counts[c] for c in counts}


def check_channel(channel, masks, supports):
    seqs = sorted(masks)
    report = dict(channel=channel, atsc=PILOTS.get(channel), windows=len(seqs))
    if not seqs:
        return report
    window = len(masks[seqs[0]]) * BLOCK_SAMPLES
    steps = np.diff(seqs)
    report.update(minutes=len(seqs) * window * SAMPLE_NS / 6e10,
                  gaps=int(np.count_nonzero(steps != window)),
                  missing_windows=int(np.sum(np.maximum(steps // window - 1, 0))))
    mask = np.concatenate([masks[s] for s in seqs])
    support = np.concatenate([supports[s][:, 0] for s in seqs if s in supports]) if supports else np.array([])
    present = mask != -1
    report.update(blocks=int(mask.size), missing_blocks=int(np.count_nonzero(~present)),
                  masked_percent=round(100.0 * np.count_nonzero(mask == 1) / max(1, present.sum()), 3))
    if support.size:
        report.update(valid_test_percent=round(100.0 * np.count_nonzero(support == 1) / max(1, present.sum()), 3),
                      invalid_tests=int(np.count_nonzero(support == 0)))

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dtv-dir", required=True, help="Directory of dtv_*.h5 files, searched recursively.")
    parser.add_argument("--channels", type=int, nargs="+", default=list(PILOTS), help="freq_ids to check.")
    parser.add_argument("--bundle-dir", help="Bundle of the run, for its v3 words.")
    parser.add_argument("--words", help="Words record of pilot-proxy pathfinder-words: its channels are decided at "
                                        "its words, and their rows of check.json carry its SHA-256.")
    parser.add_argument("--vis-dir", help="Visibility acquisition of the run.")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    if not args.bundle_dir and not args.words and product_files(args.dtv_dir, "stat"):
        # without the bundle a v3 channel would be read from its dtv_mask rows, which hold 0
        sys.exit(f"{args.dtv_dir} holds dtv_stat files: pass --bundle-dir, or its v3 channels read as never masked")
    if args.vis_dir and not glob.glob(os.path.join(args.vis_dir, "vis_*.h5")):
        sys.exit(f"FAIL: no vis_*.h5 files in --vis-dir {args.vis_dir}")
    masks = collect(args.dtv_dir, "mask", args.channels)
    supports = {}
    words = {c: w for c, w in v3_words(args.bundle_dir, mask_control=True).items() if c in args.channels}
    record_words, digest = {}, None
    if args.words:
        with open(args.words, "rb") as handle:
            raw = handle.read()
        digest = hashlib.sha256(raw).hexdigest()
        record_words = {int(c): int(row["word_q16"]) for c, row in json.loads(raw)["channels"].items()
                        if int(c) in args.channels}
        words.update(record_words)
    stats = collect(args.dtv_dir, "stat", list(words))
    # windows of a v3 channel recorded in dtv_mask but not in dtv_stat, which would otherwise go uncounted
    without_stat = {c: len(set(masks.get(c, {})) - set(stats.get(c, {}))) for c in words}
    for channel in words:
        # a v3 channel's dtv_mask rows hold 0, so only its dtv_stat rows say what was masked
        rows = stats.get(channel, {})
        masks[channel] = {seq: masks_from_stat(stat, words[channel]) for seq, stat in rows.items()}
        supports[channel] = {seq: v3_support(stat) for seq, stat in rows.items()}
    fractions = vis_fractions(args.vis_dir, args.channels) if args.vis_dir else {}
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    stat_digests = sorted(hashlib.sha256(open(path, "rb").read()).hexdigest()
                          for path in product_files(args.dtv_dir, "stat")) if record_words else []
    reports = []
    for channel in args.channels:
        report = check_channel(channel, masks.get(channel, {}), supports.get(channel, {}))
        if channel in record_words:
            report["words_sha256"] = digest
            report["dtv_stat_sha256"] = stat_digests
        if channel in words:
            report["windows_without_dtv_stat"] = without_stat[channel]
            if not stats.get(channel):
                report["error"] = "fine_decision_v3 channel with no dtv_stat rows"
        if "error" not in report:
            if not report["windows"]:
                report["error"] = "no windows"
            elif report["missing_blocks"] == report["blocks"]:
                report["error"] = "no present blocks"
        if channel in fractions:
            report["frac_dtv_mask_enabled"] = round(fractions[channel], 4)
        reports.append(report)
        print(json.dumps(report))
    times = window_times(args.dtv_dir)
    by_hour = {channel: masked_by_hour(masks.get(channel, {}), times) for channel in args.channels}
    for report in reports:
        counts = by_hour[report["channel"]]
        untimed = sum(seq not in times for seq in masks.get(report["channel"], {}))
        if report["windows"]:
            report["windows_without_time"] = untimed
        if untimed:
            print(f"freq_id {report['channel']}: {untimed} of {report['windows']} windows have no recorded time and "
                  "are left out of the by-hour table", file=sys.stderr)
        if counts:
            report["masked_percent_by_utc_hour"] = {h: round(100.0 * m / p, 3) for h, (m, p) in counts.items()}
    if args.output_dir:
        with open(os.path.join(args.output_dir, "check.json"), "w") as out:
            json.dump(reports, out, indent=1)
        with open(os.path.join(args.output_dir, "masked_by_hour.csv"), "w") as out:
            out.write("freq_id,atsc_channel,utc_hour,blocks,masked_percent\n")
            for channel, counts in by_hour.items():
                for hour, (masked, present) in counts.items():
                    out.write(f"{channel},{PILOTS.get(channel, '')},{hour},{present},{100.0 * masked / present:.3f}\n")
        if any(by_hour.values()):
            try:
                plot_by_hour(by_hour, os.path.join(args.output_dir, "masked_by_hour.png"))
            except ImportError:
                pass
    if not any(r["windows"] for r in reports):
        print(f"FAIL: nothing was compared: no windows of freq_ids {args.channels} under {args.dtv_dir}",
              file=sys.stderr)
        sys.exit(2)
    failed = {r["channel"]: r["error"] for r in reports if "error" in r}
    if failed:
        sys.exit("FAIL: " + "; ".join(f"freq_id {c}: {e}" for c, e in failed.items()))


if __name__ == "__main__":
    main()
