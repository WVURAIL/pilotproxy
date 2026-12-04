"""Kept fraction against the threshold word for each channel of a run's score cache.

For a telescope with no forecast (the CHORD Pathfinder), where no fixed word applies. It needs the
per-frame peak and median of the detector alone, as the score cache holds them, and no control.
"""
import argparse
import csv
from pathlib import Path

from pilot_proxy.characterization import fixed_word_outcome as outcome
from pilot_proxy.characterization import threshold_rule as rule


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--channels", required=True, help="comma-separated channel numbers of the score cache")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plot", action="store_true", help="also write curves.pdf (needs matplotlib)")
    args = ap.parse_args(argv)
    channels = [int(c) for c in args.channels.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    curves = {}
    for channel in channels:
        curve = curves[channel] = outcome.kept_curve(rule.load_frames(channel, args.scores))
        with (args.out / f"ch{channel}.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["word_q16", "eta", "kept_fraction", "kept_frames", "kept_captures"])
            writer.writerows(zip(curve["word"].tolist(), curve["eta"].tolist(), curve["kappa"].tolist(),
                                 curve["kept_frames"].tolist(), curve["kept_events"].tolist()))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from pilot_proxy import wvu_palette as palette

        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        for k, (channel, curve) in enumerate(curves.items()):
            ax.step(curve["eta"], curve["kappa"], where="post", label=f"channel {channel}",
                    color=palette.SERIES[k % len(palette.SERIES)], linestyle=palette.LINESTYLES[k % len(palette.LINESTYLES)])
        ax.set_xscale("log")
        ax.set_xlabel("Threshold on the fine ratio")
        ax.set_ylabel("Kept fraction")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(args.out / "curves.pdf")
    return curves


if __name__ == "__main__":
    main()
