"""P1b gate check: the DTV skips of N2Accumulate against the frames each pilot flags, with local decisions only.

    python3 -m analysis.gate_check --instrument pathfinder --bundle BUNDLE/pilot_profiles.json \
        --stat 'DTV_DIR/**/dtv_stat.*.h5' --n2 'VIS_DIR/*.h5' [--metrics metrics.csv] [--mask-control] \
        [--schedule mask_schedule.csv] [--pair-origin SEQ] [--out report.json]

For each pilot the gate decides, the frames it flags are those whose dtv_stat row at the word is untested, has
d_rho = 0, or fails n_peak 2^16 <= u d_rho. N2Accumulate pairs even and odd frames and skips a pair when either
frame is flagged. Per N2 bin, labelled by frac_dtv_mask_enabled or, where the files lack it, by --schedule (the
posted mask switches; see mask_onoff and records.py):
  - mask on: the DTV-skipped ticks of the pilot bin (frame_length - valid - pl - rfi_only) equal 2 N_f times its
    flagged pairs, less at most the bin's lost samples. A bin with flagged pairs that lost one pair's ticks (2 N_f)
    or more cannot tell a skipped pair from lost samples: it is left out and counted;
  - mask off: zero;
  - every other bin: zero DTV-skipped ticks in every bin.
Bins that switch state inside, or that the pairs do not cover, are left out and counted. The pairs start at
--pair-origin, the fpga_start_tick of the run's first N2 bin (default: the earliest bin in the files).
With --metrics: skipped_frames{reason="dtv"} and frac_flagged_fpga_ticks_dtv stay 0 on every other bin, and
dtv_gate_correlation_buffer_full_total stays 0.

A check that had nothing to compare is reported NOT RUN, with the reason, and does not pass: the pilot check
when a pilot flags no pair in its mask-on bins (a gate that skips nothing would pass it), the other-bin check
when the N2 files hold no other bin, a metrics check with no sample, and a schedule check when the schedule
covers no N2 sample (records.schedule_checks).

CHIME's archive and raw vis files (records.py) do not record the DTV-skipped ticks apart from the lost ones: on
them the tick checks are skipped and reported, and the mask-on bins whose lost ticks fall short of the flagged
pairs' are counted. The exit status is 1 when a check fails; otherwise 2 when a check was not run or no check
could be made; otherwise 0.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from relay import messages as msg

from . import records as rec


def check_pilot(n2: dict, frames: rec.Frames, n_f: int) -> dict:
    out = dict(on=dict(bins=0, failed=0, skipped_pairs=0, dtv_ticks=0), off=dict(bins=0, failed=0, dtv_ticks=0),
               switched=0, unscheduled=0, uncovered=0, unchecked=0, lossy=0, lost_below_flagged=0, failures=[])
    for t in range(n2["start"].size):
        st = n2["state"][t]
        p = frames.pairs(n2["start"][t], n2["length"][t])
        if st not in ("on", "off"):
            out[st] += 1
            continue
        if p[2]:
            out["uncovered"] += 1
            continue
        expected = 2 * n_f * p[1]
        if rec.unchecked(n2, t, st, expected, out, 2 * n_f):
            continue
        dtv = int(n2["dtv"][t])
        ok = rec.tick_check(st, dtv, expected, int(n2["pl"][t]), bool(n2["excision"][t]))
        s = out[st]
        s["bins"] += 1
        s["dtv_ticks"] += dtv
        if st == "on":
            s["skipped_pairs"] += p[1]
        if not ok:
            s["failed"] += 1
            out["failures"].append(dict(start=int(n2["start"][t]), state=st, expected_ticks=expected, dtv_ticks=dtv,
                                        pl_ticks=int(n2["pl"][t])))
    return out


def check_metrics(rows: list[dict], gated: set[int]) -> dict:
    """The metrics checks: checks, the ones not run for want of a sample (with the reason), and the sample counts."""
    other = [r for r in rows if r["freq_id"] is not None and r["freq_id"] not in gated and (
        (r["metric"].endswith("skipped_frames") and r["reason"] == "dtv")
        or r["metric"].endswith("frac_flagged_fpga_ticks_dtv"))]
    stalls = [r["value"] for r in rows if r["metric"].endswith("dtv_gate_correlation_buffer_full_total")]
    out = dict(checks={}, not_run={}, samples=dict(other_bins=len(other), stall_counter=len(stalls)))
    for name, n, ok, what in (
            ("other bins never DTV-skipped (metrics)", len(other), all(r["value"] == 0 for r in other),
             'skipped_frames{reason="dtv"} or frac_flagged_fpga_ticks_dtv with the freq_id of another bin'),
            ("dtv_gate_correlation_buffer_full_total stays 0", len(stalls), max(stalls, default=0) == 0,
             "dtv_gate_correlation_buffer_full_total")):
        if n:
            out["checks"][name] = ok
        else:
            out["not_run"][name] = f"the metrics have no sample of {what}"
    return out


def run(instrument: int, bundle: dict, stat_paths, n2_paths, metrics_path=None, mask_control=False,
        origin=None, schedule_path=None, timebase=None, lag_ns=None) -> dict:
    n_f = msg.FRAME_LENGTH[instrument]
    pilots = rec.bundle_words(bundle, mask_control)
    pairs = rec.load_pairs(stat_paths, n_f)
    n2 = rec.load_n2(n2_paths, instrument)
    schedule = rec.read_schedule(schedule_path, n2_paths, timebase)
    labels = rec.label_states(n2, schedule, n_f)
    if origin is None:
        origin = min(int(a["start"][0]) for a in n2.values() if a["start"].size)
    report = dict(pair_origin=origin, pilots={}, other_bins={})
    for k, (c, word) in sorted(pilots.items()):
        if k not in pairs or k not in n2:
            report["pilots"][str(k)] = dict(channel=c, error="no dtv_stat rows" if k not in pairs else "no N2 bins")
            continue
        seq, stat = pairs[k]
        flag = rec.flags(stat, word)
        r = check_pilot(n2[k], rec.Frames(seq, flag, origin, n_f), n_f)
        r.update(channel=c, word=word, frames=int(seq.size), flagged_frames=int(flag.sum()),
                 flagged_seq=seq[flag].tolist())
        report["pilots"][str(k)] = r
    other = {k: a for k, a in n2.items() if k not in pilots}
    dirty = {k: int((np.isfinite(a["dtv"]) & (a["dtv"] != 0)).sum()) for k, a in other.items()}
    known = any(np.isfinite(a["dtv"]).any() for a in n2.values())
    report["other_bins"] = dict(bins=len(dirty), samples=int(sum(np.isfinite(a["dtv"]).sum() for a in other.values())),
                                with_dtv_skips={str(k): v for k, v in dirty.items() if v})
    pilots_ok = [("error" not in r and r["on"]["failed"] == 0 and r["off"]["failed"] == 0 and r["on"]["bins"] > 0)
                 for r in report["pilots"].values()]
    # a pilot with no flagged pair in its mask-on bins: a gate that skips nothing would pass
    untested = [f"{k} (channel {r['channel']})" for k, r in report["pilots"].items()
                if "error" not in r and r["on"]["skipped_pairs"] == 0]
    checks, skipped, not_run = {}, {}, {}
    name = "every pilot: mask-on skips equal flagged pairs, mask-off none"
    if not known:
        skipped[name] = rec.UNKNOWN_DTV
    elif untested and pilots_ok and all(pilots_ok):
        not_run[name] = f"no flagged pair in a mask-on bin of pilot {', '.join(untested)}"
    else:
        checks[name] = bool(pilots_ok) and all(pilots_ok)
    name = "every other bin: no DTV skip (N2 counts)"
    if not known:
        skipped[name] = rec.UNKNOWN_DTV
    elif not report["other_bins"]["samples"]:
        not_run[name] = "the N2 files hold no bin other than the pilots'"
    else:
        checks[name] = not report["other_bins"]["with_dtv_skips"]
    metrics = rec.load_metrics(metrics_path) if metrics_path else None
    if metrics_path:
        m = check_metrics(metrics, set(pilots))
        report["metric_samples"] = m["samples"]
        checks.update(m["checks"])
        not_run.update(m["not_run"])
    if schedule is not None:
        has_file = any(np.isfinite(a["enabled"]).any() for a in n2.values())
        sr, sc = rec.schedule_checks(n2, schedule, metrics, lag_ns, labels["disagreements"] if has_file else None)
        skipped.update(sr.pop("skipped", {}))
        not_run.update(sr.pop("not_run", {}))
        report["schedule"] = dict(labels, **sr)
        checks.update(sc)
    report["checks"], report["not_run"], report["skipped"] = checks, not_run, skipped
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instrument", choices=rec.INSTRUMENTS, default="pathfinder")
    p.add_argument("--bundle", required=True, help="pilot_profiles.json of the run's bundle")
    p.add_argument("--stat", nargs="+", required=True, help="dtv_stat .h5 or .npz files (globs allowed)")
    p.add_argument("--n2", nargs="+", required=True, help="N2 files (globs allowed)")
    p.add_argument("--metrics", help="metrics CSV: time_ns, metric, freq_id, reason, value")
    p.add_argument("--mask-control", action="store_true", help="the run set dtv_mask_control")
    p.add_argument("--pair-origin", type=int, help="fpga_start_tick of the run's first N2 bin")
    rec.add_schedule_args(p, metrics=False)
    p.add_argument("--out", help="write the report as JSON")
    a = p.parse_args(argv)
    r = run(rec.INSTRUMENTS[a.instrument], rec.read_bundle(a.bundle), a.stat, a.n2, a.metrics, a.mask_control,
            a.pair_origin, a.schedule, rec.timebase_arg(a), rec.lag_arg(a))
    for k, x in r["pilots"].items():
        if "error" in x:
            print(f"{k} ch{x['channel']}: {x['error']}")
            continue
        print(f"{k} ch{x['channel']}: {x['flagged_frames']} of {x['frames']} frames flagged; mask on "
              f"{x['on']['bins']} bins, {x['on']['skipped_pairs']} pairs expected, {x['on']['failed']} failed; "
              f"mask off {x['off']['bins']} bins, {x['off']['failed']} failed; {x['switched']} switched, "
              f"{x['unscheduled']} unscheduled, "
              f"{x['uncovered']} uncovered, {x['lossy']} with a pair's ticks or more lost, "
              f"{x['unchecked'] - x['lossy']} without DTV counts"
              + (f" ({x['lost_below_flagged']} mask-on with fewer lost ticks than flagged)"
                 if x['unchecked'] > x['lossy'] else ""))
    print(f"other bins: {r['other_bins']['bins']}, with DTV skips: {r['other_bins']['with_dtv_skips'] or 'none'}")
    if "schedule" in r:
        print("schedule: N2 samples " + ", ".join(f"{k} {v}" for k, v in r["schedule"]["schedule_states"].items()))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    return rec.print_checks(r)


if __name__ == "__main__":
    sys.exit(main())
