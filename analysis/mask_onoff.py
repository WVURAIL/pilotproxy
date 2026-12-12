"""C4 on/off comparison: the whole-channel mask in N2, against the recorded pairs, by mask state.

    python3 -m analysis.mask_onoff --instrument chime --bundle BUNDLE/pilot_profiles.json \
        --stat 'DTV_DIR/*.npz' --n2 'N2_DIR/*.h5' [--records 'RX_DIR/*.npz'] [--mask-control] \
        [--schedule mask_schedule.csv [--metrics metrics.csv]] [--pair-origin SEQ] [--out OUT_DIR]

The CHIME counterpart of pilotproxy's compare_pathfinder_dtv_mask.py, for every bin of each relayed channel and
of the control. Each N2 bin is labelled by frac_dtv_mask_enabled: on (1), off (0) or switched (left out). CHIME's
archived N2 does not keep frac_dtv_mask_enabled; there --schedule labels each bin from the posted switches
(records.py gives the format and kotekan's rule): on, off, or mixed (a switch inside it; left out). Where the files
have frac_dtv_mask_enabled it decides, and any disagreement with the schedule fails a check. With --schedule, the
bins the schedule has off must have no DTV-skipped ticks, and with --metrics the DTV skips in the metrics must
follow the schedule's on and off periods. A schedule or metrics check with nothing to compare (a schedule that
covers no N2 sample, metrics without a sample) is reported NOT RUN and does not pass (records.schedule_checks).

Row 4. A bin's frames are flagged when the pilot of any relayed channel it lies in rejects them at the word. With
--mask-control the control is relayed, so its bins are flagged by its pilot like any other channel's. With --records, frames the receiver masked by a rule (gap,
timeout, end-of-queue, link-down, epoch) are flagged as well. Under the pair gate a flagged frame skips its
pair. Per N2 bin, the excised fraction, (frame_length - valid - pl - rfi_only) / frame_length, is set against
the flagged fraction, 2 N_f flagged pairs / frame_length. Mask on: the DTV-excised ticks equal the ticks of the
flagged pairs, less at most the bin's lost samples. A mask-on bin with flagged pairs that lost one pair's ticks
(2 N_f) or more cannot tell a skipped pair from lost samples: it is left out and counted. Mask off: zero.

Row 5. Power is the median autocorrelation over the good inputs. Per channel, the spectrogram (power against bin
and time) and the time-averaged spectrum in each state. The pilot line test: E = pilot-bin power over the median
of its sister bins, minus 1. In the mask-off bins E is fitted as a x + b, with x the mean of n_peak/d_rho - 1
over the bin's frames; sigma is the scatter about the fit. In the mask-on bins the prediction is a x_kept + b,
with x_kept over the kept frames only. The line is removed when the mean mask-on residual is within 3 standard
errors, sigma sqrt(1/n_on + 1/n_off + (mean x_kept - mean x_off)^2 / S_xx), and the mean mask-on E lies more than
3 sigma sqrt(1/n_on + 1/n_off) below the mean mask-off E. "Far below" has no agreed number; 3 sigma is a working
value. Checked for the relayed channels; the control, when not masked, is reported.

The N2 files are hdf5N2Write files or CHIME's archive or raw vis files (records.py). CHIME's files do not record
the DTV-skipped ticks apart from the lost ones, nor frac_dtv_mask_enabled: there Row 4 and the schedule's
mask-off check are skipped and reported, the mask-on bins whose lost ticks fall short of the flagged pairs' are
counted, and --schedule is needed; Row 5 and the metrics checks run as usual.

Writes OUT_DIR/mask_onoff.json and, with matplotlib, OUT_DIR/spectrogram_ch<c>.png. The exit status is 1 when a
check fails; otherwise 2 when a check was not run or no check could be made; otherwise 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from relay import messages as msg
from relay.receiver import RULES

from . import records as rec

MASKED_BY_RULE = RULES | {msg.EPOCH}


def bin_flags(k: int, instrument: int, channel_flags: dict, records: list[dict]):
    """(seq, flag) of bin k, or None when no gate acts on it."""
    gated = [c for c in msg.bin_channels(instrument, k) if c in channel_flags]
    if not gated:
        return None
    seq, flag = channel_flags[gated[0]]
    for c in gated[1:]:
        s2, f2 = channel_flags[c]
        seq, i, j = np.intersect1d(seq, s2, return_indices=True)
        flag = flag[i] | f2[j]
    flag = flag.copy()
    for r in records:
        cols = np.flatnonzero(r["coarse_freq"] == k)
        if cols.size:
            ruled = np.isin(r["codes"][:, cols[0]] & 0x0F, list(MASKED_BY_RULE))
            i = np.searchsorted(seq, r["seq"][ruled])
            ok = i < seq.size
            i = i[ok][seq[i[ok]] == r["seq"][ruled][ok]]
            flag[i] = True
    return seq, flag


def row4(n2: dict, frames: rec.Frames | None, n_f: int) -> dict:
    out = {s: dict(bins=0, failed=0, excised=0.0, flagged=0.0) for s in ("on", "off")}
    out.update(switched=0, unscheduled=0, uncovered=0, unchecked=0, lossy=0, lost_below_flagged=0, failures=[])
    for t in range(n2["start"].size):
        st = n2["state"][t]
        if st not in ("on", "off"):
            out[st] += 1
            continue
        if frames is None:
            expected = 0
        else:
            p = frames.pairs(n2["start"][t], n2["length"][t])
            if p[2]:
                out["uncovered"] += 1
                continue
            expected = 2 * n_f * p[1]
        if rec.unchecked(n2, t, st, expected, out, 2 * n_f):
            continue
        length, dtv = int(n2["length"][t]), int(n2["dtv"][t])
        s = out[st]
        s["bins"] += 1
        s["excised"] += dtv / length
        s["flagged"] += expected / length
        if not rec.tick_check(st, dtv, expected, int(n2["pl"][t]), bool(n2["excision"][t])):
            s["failed"] += 1
            out["failures"].append(dict(start=int(n2["start"][t]), state=st, expected_ticks=expected, dtv_ticks=dtv))
    for st in ("on", "off"):
        n = out[st]["bins"]
        for key in ("excised", "flagged"):
            out[st][key] = round(out[st][key] / n, 6) if n else None
    return out


def pilot_line(n2: dict, pilot: int, sisters: list[int], frames: rec.Frames) -> dict:
    """The pilot line test of Row 5 on the bins all of these freqs share."""
    a = n2[pilot]
    start = a["start"]
    for k in sisters:
        start = np.intersect1d(start, n2[k]["start"])
    pick = lambda k: n2[k]["power"][np.searchsorted(n2[k]["start"], start)]
    pp = pick(pilot)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = pp / np.nanmedian(np.stack([pick(k) for k in sisters]), axis=0) - 1
    i = np.searchsorted(a["start"], start)
    st = a["state"][i]
    length = a["length"][i]
    x_all = np.array([frames.all_value(s, n) for s, n in zip(start, length)])
    x_kept = np.array([frames.kept_value(s, n) for s, n in zip(start, length)])
    off = (st == "off") & np.isfinite(e) & np.isfinite(x_all)
    on = (st == "on") & np.isfinite(e) & np.isfinite(x_kept)
    out = dict(bins_on=int(on.sum()), bins_off=int(off.sum()))
    if off.sum() < 3 or not on.any():
        return out
    xo, xk = x_all[off], x_kept[on]
    if np.ptp(xo) > 0:
        slope, icept = np.polyfit(xo, e[off], 1)
        sigma = float(np.std(e[off] - (slope * xo + icept), ddof=2))
        fit_var = 1 / xo.size + (xk.mean() - xo.mean()) ** 2 / np.sum((xo - xo.mean()) ** 2)
    else:  # no spread to fit an intercept: a line through the origin
        slope, icept = float(e[off].mean() / xo.mean()), 0.0
        sigma = float(np.std(e[off], ddof=1))
        fit_var = (xk.mean() / xo.mean()) ** 2 / xo.size
    resid = e[on] - (slope * xk + icept)
    se = sigma * np.sqrt(1 / on.sum() + fit_var)  # the mean residual's error, the fit's included
    gap = float(e[off].mean() - e[on].mean())
    gap_se = sigma * np.sqrt(1 / on.sum() + 1 / off.sum())
    out.update(slope=float(slope), intercept=float(icept), sigma=sigma, excess_off=float(e[off].mean()),
               excess_on=float(e[on].mean()), predicted_on=float((slope * x_kept[on] + icept).mean()),
               residual_on=float(resid.mean()), residual_se=float(se),
               agrees=bool(abs(resid.mean()) <= 3 * se), far_below=bool(gap > 3 * gap_se))
    return out


def spectra(n2: dict, bins: list[int]) -> dict:
    """Time-averaged power per bin in each state."""
    out = {}
    for st in ("on", "off"):
        out[st] = {}
        for k in bins:
            sel = (n2[k]["state"] == st) & np.isfinite(n2[k]["power"])
            out[st][str(k)] = float(n2[k]["power"][sel].mean()) if sel.any() else None
    return out


def plot(c: int, n2: dict, bins: list[int], spec: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start = np.unique(np.concatenate([n2[k]["start"] for k in bins]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), gridspec_kw=dict(width_ratios=(2, 2, 1.3)))
    images = {}
    for st in ("off", "on"):
        img = np.full((len(bins), start.size), np.nan)
        for r, k in enumerate(bins):
            a = n2[k]
            sel = a["state"] == st
            img[r, np.searchsorted(start, a["start"])[sel]] = a["power"][sel]
        with np.errstate(divide="ignore", invalid="ignore"):
            images[st] = 10 * np.log10(img[:, np.isfinite(img).any(axis=0)])
    both = np.concatenate([v.ravel() for v in images.values()])
    both = both[np.isfinite(both)]
    lim = dict(vmin=both.min(), vmax=both.max()) if both.size else {}
    for ax, st in zip(axes, ("off", "on")):
        im = ax.imshow(images[st], aspect="auto", origin="lower", interpolation="nearest",
                       extent=(0, images[st].shape[1], -0.5, len(bins) - 0.5), **lim)
        ax.set_yticks(range(len(bins))[::2], [str(k) for k in bins][::2], fontsize=7)
        ax.set(title=f"mask {st}", xlabel="N2 bin (in this state)", ylabel="freq ID")
    fig.colorbar(im, ax=axes[:2], label="median autocorrelation (dB)")
    for st, color in (("off", "#1f77b4"), ("on", "#ff7f0e")):
        y = [spec[st][str(k)] for k in bins]
        axes[2].plot(bins, [np.nan if v is None else 10 * np.log10(v) for v in y], "o-", ms=3,
                     color=color, label=f"mask {st}")
    axes[2].set(title="time-averaged spectrum", xlabel="freq ID", ylabel="dB")
    axes[2].legend(fontsize=8)
    fig.suptitle(f"ATSC channel {c}", fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(instrument: int, bundle: dict, stat_paths, n2_paths, record_paths=(), mask_control=False, origin=None,
        out_dir: Path | None = None, schedule_path=None, metrics_path=None, timebase=None, lag_ns=None) -> dict:
    n_f = msg.FRAME_LENGTH[instrument]
    roles = msg.bundle_roles(bundle, mask_control=mask_control)
    pilots = rec.bundle_words(bundle, mask_control)
    pairs = rec.load_pairs(stat_paths, n_f)
    records = rec.load_receiver(record_paths) if record_paths else []
    channels = sorted(set(roles.words) | ({msg.CONTROL_CHANNEL} if msg.CONTROL_CHANNEL in roles.pilots else set()))
    want = {k for c in channels for k in range(8192) if c in msg.bin_channels(instrument, k)}
    n2 = rec.load_n2(n2_paths, instrument, want, power=True)
    schedule = rec.read_schedule(schedule_path, n2_paths, timebase)
    labels = rec.label_states(n2, schedule, n_f)
    if origin is None:
        origin = min(int(a["start"][0]) for a in n2.values() if a["start"].size)
    channel_flags = {c: (pairs[k][0], rec.flags(pairs[k][1], w)) for k, (c, w) in pilots.items() if k in pairs}
    report = dict(pair_origin=origin, channels={}, skipped={})
    checks_ok, unchecked_row4 = [], False
    for c in channels:
        bins = sorted(k for k in n2 if c in msg.bin_channels(instrument, k))
        pilot = roles.pilots[c]
        r = dict(pilot=pilot, bins=bins, row4={})
        for k in bins:
            bf = bin_flags(k, instrument, channel_flags, records)
            frames = rec.Frames(*bf, origin, n_f) if bf is not None else None
            r["row4"][str(k)] = row4(n2[k], frames, n_f)
        checked = any(x["on"]["bins"] + x["off"]["bins"] for x in r["row4"].values())
        r["row4_pass"] = None if not checked and any(x["unchecked"] > x["lossy"] for x in r["row4"].values()) else \
            all(x["on"]["failed"] == 0 and x["off"]["failed"] == 0 for x in r["row4"].values()) \
            and any(x["on"]["bins"] for x in r["row4"].values())
        sisters = [k for k in bins if k != pilot and msg.bin_channels(instrument, k) == (c,)]
        if pilot in n2 and pilot in pairs and sisters:
            seq, stat = pairs[pilot]
            flag = rec.flags(stat, pilots[pilot][1]) if pilot in pilots else np.zeros(seq.size, bool)
            frames = rec.Frames(seq, flag, origin, n_f, rec.ratio(stat) - 1)
            r["row5"] = pilot_line(n2, pilot, sisters, frames)
        else:
            r["row5"] = dict(error="no pilot bin, pairs or sister bins")
        r["spectrum"] = spectra(n2, bins)
        if r["row4_pass"] is not None:
            checks_ok.append(r["row4_pass"])
        else:
            unchecked_row4 = True
        if c in roles.words:
            checks_ok.append(bool(r["row5"].get("agrees")) and bool(r["row5"].get("far_below")))
        report["channels"][str(c)] = r
        if out_dir is not None and bins:
            try:
                plot(c, n2, bins, r["spectrum"], out_dir / f"spectrogram_ch{c}.png")
            except ImportError:
                pass
    if unchecked_row4:
        report["skipped"]["row 4"] = rec.UNKNOWN_DTV
    name = "row 5 passes on every channel" if unchecked_row4 else "row 4 and row 5 pass on every channel"
    report["checks"] = {name: bool(checks_ok) and all(checks_ok)}
    if schedule is not None:
        has_file = any(np.isfinite(a["enabled"]).any() for a in n2.values())
        sr, sc = rec.schedule_checks(n2, schedule, rec.load_metrics(metrics_path) if metrics_path else None, lag_ns,
                                     labels["disagreements"] if has_file else None)
        report["skipped"].update(sr.pop("skipped", {}))
        report["not_run"] = sr.pop("not_run", {})
        report["schedule"] = dict(labels, **sr)
        report["checks"].update(sc)
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instrument", choices=rec.INSTRUMENTS, default="chime")
    p.add_argument("--bundle", required=True, help="pilot_profiles.json of the masked bundle")
    p.add_argument("--stat", nargs="+", required=True, help="the pilots' dtv_stat .npz or .h5 files (globs allowed)")
    p.add_argument("--n2", nargs="+", required=True, help="N2 files of the channels' bins (globs allowed)")
    p.add_argument("--records", nargs="*", default=(), help="receiver records, .npz per pipeline (globs allowed)")
    p.add_argument("--mask-control", action="store_true", help="the run masked the control (mask_control): it is relayed")
    p.add_argument("--pair-origin", type=int, help="fpga_start_tick of the run's first N2 bin")
    rec.add_schedule_args(p)
    p.add_argument("--out", type=Path, help="directory for mask_onoff.json and the spectrograms")
    a = p.parse_args(argv)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    r = run(rec.INSTRUMENTS[a.instrument], rec.read_bundle(a.bundle), a.stat, a.n2, a.records, a.mask_control,
            a.pair_origin, a.out, a.schedule, a.metrics, rec.timebase_arg(a), rec.lag_arg(a))
    for c, x in r["channels"].items():
        on = [v["on"] for v in x["row4"].values()]
        failed = sum(v["on"]["failed"] + v["off"]["failed"] for v in x["row4"].values())
        row4 = "not checkable" if x["row4_pass"] is None else "pass" if x["row4_pass"] else "FAIL"
        short = sum(v["lost_below_flagged"] for v in x["row4"].values())
        print(f"ch{c}: {len(x['bins'])} bins, row 4 {row4} ({failed} N2 bins differ, mask-on N2 bins "
              f"{sum(v['bins'] for v in on)}, {sum(v['lossy'] for v in x['row4'].values())} left out with a pair's "
              f"ticks or more lost, {short} mask-on bins with fewer lost ticks than flagged); "
              f"row 5 {x['row5']}")
    if "schedule" in r:
        print("schedule: N2 samples " + ", ".join(f"{k} {v}" for k, v in r["schedule"]["schedule_states"].items()))
    if a.out:
        with open(a.out / "mask_onoff.json", "w") as f:
            json.dump(r, f, indent=1)
    return rec.print_checks(r)


if __name__ == "__main__":
    sys.exit(main())
