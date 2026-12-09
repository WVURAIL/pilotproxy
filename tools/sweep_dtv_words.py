#!/usr/bin/env python3
"""Sweep the word over a detect-only run: the kept fraction at every word, per channel and per UTC hour.

    sweep_dtv_words.py --dtv-dir /mnt/cs00/data/dtv --bundle-dir <bundle> --output-dir sweep
    sweep_dtv_words.py --chime-dir <copy of dtv_output_dir> --channels 844 736 706 675 614 491 --output-dir sweep

Each frame's keep word is ceil(2^16 n_peak / d_rho), the smallest word that keeps it (pilot_proxy.word_sweep).
A frame is kept at word u when n_peak 2^16 <= u d_rho, so the kept fraction at u is the fraction of keep words
at or below u. A row the detector did not test is kept at every word, a frame with d_rho = 0 at none, and a
missing block is not counted. The flagged fraction is one minus the kept fraction.

Reads the dtv_stat files of a Pathfinder run (recv files or combine_pathfinder_dtv_run.py files, --dtv-dir) or
the HDF5 or raw files of the CHIME upgrade (--chime-dir). Writes sweep.csv (every channel, hour and word; hour
"all" for the whole run), sweep.json (counts, the kept fraction at the bundle's words and at --words, and keep-word
quantiles) and sweep.png. Hours are UTC hours of day, from the window times recv writes (Pathfinder) or each
frame's first_packet_recv_time (CHIME). A channel with no frame (a pilot missing from the run) is reported, and
the exit status is then 1. Needs numpy, h5py, hdf5plugin (except for CHIME raw files) and pilot-proxy.
"""
import argparse
import json
import os
import sys

import numpy as np

from pilot_proxy.chime import raw_files
from pilot_proxy.run_files import read_rows, v3_words, windows
from pilot_proxy.word_sweep import (MISSING, NEVER, NOT_TESTED, frame_times, keep_words, kept_counts, utc_hours,
                                    word_grid)

# freq_id: ATSC channel
PATHFINDER_PILOTS = {2531: 18, 2715: 24, 2869: 29, 3115: 37}
CHIME_PILOTS = {raw_files.pilot_freq_id(c): c for c in (14, 21, 23, 25, 29, 37)}


def pathfinder_pairs(dtv_dir, channels):
    """Return {channel: (stat rows [N, 2], frame times ns [N])} from the dtv_stat files under dtv_dir.

    A window read twice (a per-window and a combined file) is kept once; two different windows with one
    fpga_seq_num stop the sweep, as in check_pathfinder_dtv_run.py.
    """
    import glob

    found = {c: {} for c in channels}
    for path in sorted(glob.glob(os.path.join(dtv_dir, "**", "dtv_stat.*.h5"), recursive=True)):
        for spec in windows(path):
            for channel in channels:
                rows, attrs = read_rows(spec, channel)
                if rows is None:
                    continue
                seq = int(attrs["fpga_seq_num"])
                held = found[channel].get(seq)
                if held is not None and not np.array_equal(held[0], rows):
                    sys.exit(f"dtv_stat windows at fpga_seq_num {seq} differ (an F-engine resync?); "
                             "sweep each acquisition with its own --dtv-dir")
                start = attrs.get("fpga_seq_time_nsec")
                times = frame_times(start, len(rows)) if start is not None else np.full(len(rows), -1, np.int64)
                found[channel][seq] = (rows, times)
    out = {}
    for channel, held in found.items():
        seqs = sorted(held)
        out[channel] = ((np.concatenate([held[s][0] for s in seqs]), np.concatenate([held[s][1] for s in seqs]))
                        if seqs else (np.zeros((0, 2), np.uint64), np.zeros(0, np.int64)))
    return out


def chime_pairs(chime_dir, channels):
    """Return {channel: (stat rows [N, 2], frame times ns [N])} from the CHIME raw dtv_stat files under chime_dir."""
    out = {}
    for channel in channels:
        _, times, rows = raw_files.read_channel(chime_dir, "stat", channel)
        out[channel] = (rows, times)
    return out


def summary(words, wanted):
    """Counts of one channel's frames and the kept fraction at each wanted word."""
    tested = words[(words != MISSING) & (words != NOT_TESTED) & (words != NEVER)]
    kept, present = kept_counts(words, sorted(wanted))
    report = dict(frames=present, missing_blocks=int(np.count_nonzero(words == MISSING)),
                  not_tested=int(np.count_nonzero(words == NOT_TESTED)),
                  no_decision=int(np.count_nonzero(words == NEVER)),
                  kept_fraction={str(w): (round(k / present, 6) if present else None)
                                 for w, k in zip(sorted(wanted), kept)})
    if tested.size:
        report["keep_word_quantiles"] = {str(q): int(np.quantile(tested, q / 100, method="higher"))
                                         for q in (1, 10, 50, 90, 99)}
    return report


def plot(curves, grid, marks, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    channels = list(curves)
    fig, axes = plt.subplots(len(channels), 1, figsize=(8, 2.6 * len(channels)), sharex=True, squeeze=False)
    eta = grid / 65536
    cmap = plt.get_cmap("twilight")
    for ax, channel in zip(axes[:, 0], channels):
        for hour, kept in curves[channel].items():
            if hour != "all":
                ax.plot(eta, 100 * kept, color=cmap(hour / 24), lw=0.8)
        ax.plot(eta, 100 * curves[channel]["all"], color="black", lw=2, label="all hours")
        if channel in marks:
            ax.axvline(marks[channel] / 65536, color="0.4", ls="--", lw=1, label=f"bundle word {marks[channel]}")
        ax.set(ylabel="kept percent", ylim=(-2, 102), title=f"freq_id {channel} (ATSC {labels.get(channel, '?')})")
        ax.legend(loc="lower right", fontsize=8)
    axes[-1, 0].set_xlabel("word / 2^16 (eta); thin lines: one UTC hour each, coloured by hour")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dtv-dir", help="Pathfinder dtv_stat.*.h5 files, searched recursively.")
    source.add_argument("--chime-dir", help="CHIME upgrade dtv_stat raw files, searched recursively.")
    parser.add_argument("--channels", type=int, nargs="+", help="freq_ids (default: the pilots and the control).")
    parser.add_argument("--bundle-dir", help="Bundle of the run, to mark and report its fine_decision_v3 words.")
    parser.add_argument("--words", type=int, nargs="*", default=[], help="Further words to report.")
    parser.add_argument("--word-min", type=int, default=65536)
    parser.add_argument("--word-max", type=int, default=131072)
    parser.add_argument("--word-step", type=int, default=256)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    labels = PATHFINDER_PILOTS if args.dtv_dir else CHIME_PILOTS
    channels = args.channels or list(labels)
    marks = {c: w for c, w in v3_words(args.bundle_dir, mask_control=True).items() if c in channels}
    grid = word_grid(args.word_min, args.word_max, args.word_step, [*marks.values(), *args.words])
    pairs = pathfinder_pairs(args.dtv_dir, channels) if args.dtv_dir else chime_pairs(args.chime_dir, channels)
    os.makedirs(args.output_dir, exist_ok=True)

    reports, curves = [], {}
    with open(os.path.join(args.output_dir, "sweep.csv"), "w") as out:
        out.write("freq_id,atsc_channel,utc_hour,word,eta,frames,kept,kept_fraction\n")
        for channel in channels:
            rows, times = pairs[channel]
            words, hours = keep_words(rows), utc_hours(times)
            wanted = {*args.words, *([marks[channel]] if channel in marks else [])}
            report = dict(channel=channel, atsc=labels.get(channel), bundle_word=marks.get(channel),
                          **summary(words, wanted))
            report["frames_without_time"] = int(np.count_nonzero((hours < 0) & (words != MISSING)))
            curves[channel] = {}
            for hour in ["all", *range(24)]:
                selected = words if hour == "all" else words[hours == hour]
                kept, present = kept_counts(selected, grid)
                if not present:
                    continue
                curves[channel][hour] = kept / present
                for word, k in zip(grid, kept):
                    out.write(f"{channel},{labels.get(channel, '')},{hour},{word},{word / 65536:.6f},{present},{k},"
                              f"{k / present:.6f}\n")
            reports.append(report)
            print(json.dumps(report))
    with open(os.path.join(args.output_dir, "sweep.json"), "w") as out:
        json.dump(dict(source=args.dtv_dir or args.chime_dir, grid=[int(grid[0]), int(grid[-1]), args.word_step],
                       channels=reports), out, indent=1)
    curves = {c: v for c, v in curves.items() if v}
    if curves:
        try:
            plot(curves, grid, marks, labels, os.path.join(args.output_dir, "sweep.png"))
        except ImportError:
            pass
    empty = [r["channel"] for r in reports if not r["frames"]]
    if empty:
        sys.exit(f"no frames for freq_ids {empty}: missing from the run, or from the files read")


if __name__ == "__main__":
    main()
