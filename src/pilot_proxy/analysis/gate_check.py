"""P1b gate check: the DTV skips of N2Accumulate against the frames each pilot flags, with local decisions only.

    python -m pilot_proxy.analysis.gate_check --instrument pathfinder --bundle BUNDLE/pilot_profiles.json \
        --stat 'DTV_DIR/**/dtv_stat.*.h5' --n2 'VIS_DIR/*.h5' [--metrics metrics.csv] [--mask-control] \
        [--schedule mask_schedule.csv [--schedule-bins bins.json]] [--pair-origin SEQ] [--out report.json]

For each pilot the gate decides, the frames it flags are those whose dtv_stat row at the word is untested, has
d_rho = 0, or fails n_peak 2^16 <= u d_rho. N2Accumulate pairs even and odd frames and skips a pair when either
frame is flagged. A row of all ones holds no statistic (records.missing): the frame is taken as one without a row,
so a mask-on bin whose pairs need it is uncovered. Per pilot, frames counts the rows with a statistic, and
flagged_frames those it flags; missing_frames counts the rows without one. Per N2 bin, labelled by frac_dtv_mask_enabled or, where the files lack it, by --schedule (the
posted mask switches; see mask_onoff and records.py), with E = 2 N_f times the bin's flagged pairs, D its DTV-skipped
ticks (frame_length - valid - pl - rfi_only), L its lost ticks and R its rfi_only ticks (records.sample_verdict
gives N2Accumulate's veto order):
  - mask off: D = 0, whether or not the pairs cover the bin;
  - mask on: max(0, E - L) <= D <= E, or max(0, E - L - R) <= D <= E where rfi_frame_excision_enabled says the
    second-stage frame mask was on (a pair it rejects is never DTV-skipped). Every count lies in [0, length]. A bin
    within the bound whose L (plus R under second-stage excision) is a pair's ticks (2 N_f) or more cannot tell a
    skipped pair from lost or excised samples: it is counted as ambiguous and confirms nothing;
  - every other bin: zero DTV-skipped ticks in every bin.
Mask-on bins that switch state inside, or that the pairs do not cover, are left out and counted. With
--schedule, a switch posted more than once to the same state (a failed read-back, re-posted later) leaves the
interval between its first and last valid times unresolved, and so does an unconfirmed row up to the next
confirmed one: a stage that got only the later post switches at the later time, so the nodes, and DtvRfiMask and
N2Accumulate, can disagree there, and the bins it touches are left out and counted as unresolved, not failed or
passed. The pairs start at --pair-origin, the fpga_start_tick of the run's first N2 bin (default: the earliest bin in the files).
With --metrics: skipped_frames{reason="dtv"} and frac_flagged_fpga_ticks_dtv stay 0 on every other bin, and
dtv_gate_correlation_buffer_full_total stays 0.

A check that had nothing to compare is reported NOT RUN, with the reason, and does not pass: the pilot check
when a pilot has no mask-on bin with a flagged pair that the counts attribute (a gate that skips nothing would
pass it) or no mask-off bin, the other-bin check when the N2 files hold no other bin, a metrics check with no
sample, and a schedule check when the schedule covers no N2 sample (records.schedule_checks).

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

from pilot_proxy.relay import messages as msg

from . import records as rec


def check_pilot(n2: dict, frames: rec.Frames, n_f: int) -> dict:
    """The pilot bin's N2 samples against its flagged pairs (records.sample_verdict). A mask-off sample must have
    no DTV tick whether or not the pairs cover it; a mask-on sample needs every frame's pair."""
    out = dict(on=dict(bins=0, failed=0, skipped_pairs=0, dtv_ticks=0), off=dict(bins=0, failed=0, dtv_ticks=0),
               switched=0, unresolved=0, unscheduled=0, uncovered=0, unchecked=0, ambiguous=0, lost_below_flagged=0,
               failures=[])
    for t in range(n2["start"].size):
        st = n2["state"][t]
        if st not in ("on", "off"):
            out[st] += 1
            continue
        expected = 0
        if st == "on":
            p = frames.pairs(n2["start"][t], n2["length"][t])
            if p[2]:
                out["uncovered"] += 1
                continue
            expected = 2 * n_f * p[1]
        verdict = rec.sample_verdict(n2, t, st, expected, 2 * n_f)
        if verdict == "unknown":  # CHIME's files: no DTV count
            out["unchecked"] += 1
            out["lost_below_flagged"] += st == "on" and n2["pl_dtv"][t] < expected
            continue
        dtv = int(n2["dtv"][t])
        s = out[st]
        if verdict == "ambiguous":  # within the bounds, but loss or RFI leaves the skipped pairs open
            out["ambiguous"] += 1
            continue
        s["bins"] += 1
        s["dtv_ticks"] += dtv
        if st == "on":
            s["skipped_pairs"] += expected // (2 * n_f)
        if verdict == "fail":
            s["failed"] += 1
            out["failures"].append(dict(start=int(n2["start"][t]), state=st, expected_ticks=expected, dtv_ticks=dtv,
                                        pl_ticks=int(n2["pl"][t]), rfi_only_ticks=int(n2["rfi_only"][t]),
                                        excision=bool(n2["excision"][t])))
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
        origin=None, schedule_path=None, timebase=None, lag_ns=None, schedule_bins=None) -> dict:
    n_f = msg.FRAME_LENGTH[instrument]
    pilots = rec.bundle_words(bundle, mask_control)
    pairs = rec.load_pairs(stat_paths, n_f)
    n2 = rec.load_n2(n2_paths, instrument)
    schedule = rec.read_schedule(schedule_path, n2_paths, timebase)
    if schedule_bins is not None and schedule is None:
        raise ValueError("--schedule-bins needs --schedule")
    scheduled = rec.read_schedule_bins(schedule_bins, n2)
    labels = rec.label_states(n2, schedule, n_f, scheduled)
    if origin is None:
        origin = min(int(a["start"][0]) for a in n2.values() if a["start"].size)
    report = dict(pair_origin=origin, pilots={}, other_bins={})
    for k, (c, word) in sorted(pilots.items()):
        if k not in pairs or k not in n2:
            report["pilots"][str(k)] = dict(channel=c, error="no dtv_stat rows" if k not in pairs else "no N2 bins")
            continue
        seq, stat = pairs[k]
        gone = rec.missing(stat)  # no statistic: a frame without a row, unknown to the comparison (Frames)
        seq, stat = seq[~gone], stat[~gone]
        flag = rec.flags(stat, word)
        r = check_pilot(n2[k], rec.Frames(seq, flag, origin, n_f), n_f)
        r.update(channel=c, word=word, frames=int(seq.size), missing_frames=int(gone.sum()),
                 flagged_frames=int(flag.sum()),
                 excision_samples=int(n2[k]["excision"].sum()),
                 flagged_seq=seq[flag].tolist())
        report["pilots"][str(k)] = r
    other = {k: a for k, a in n2.items() if k not in pilots}
    dirty = {k: int((np.isfinite(a["dtv"]) & (a["dtv"] != 0)).sum()) for k, a in other.items()}
    known = any(np.isfinite(a["dtv"]).any() for a in n2.values())
    report["other_bins"] = dict(bins=len(dirty), samples=int(sum(np.isfinite(a["dtv"]).sum() for a in other.values())),
                                with_dtv_skips={str(k): v for k, v in dirty.items() if v})
    found = [r for r in report["pilots"].values() if "error" not in r]
    failed = bool(len(found) < len(report["pilots"]) or any(r["on"]["failed"] or r["off"]["failed"] for r in found))
    # what a contradiction-free run still leaves untested: a pilot with no flagged pair in a mask-on sample that
    # fixes the skipped pairs (a gate that skips nothing would pass), or with no mask-off sample
    open_ = [f"{k} (channel {r['channel']}): "
             + "; ".join(why for why, bad in (
                 ("no mask-on sample with a flagged pair that the counts can attribute"
                  + (f" ({r['ambiguous']} within the bounds but with a pair's ticks or more lost"
                     + (", or RFI-excised under second-stage excision" if r["excision_samples"] else "") + ")"
                     if r["ambiguous"] else ""), r["on"]["skipped_pairs"] == 0),
                 ("no mask-off sample", r["off"]["bins"] == 0)) if bad)
             for k, r in report["pilots"].items() if "error" not in r
             and (r["on"]["skipped_pairs"] == 0 or r["off"]["bins"] == 0)]
    checks, skipped, not_run = {}, {}, {}
    name = "every pilot: mask-on skips equal flagged pairs, mask-off none"
    if not known:
        skipped[name] = rec.UNKNOWN_DTV
    elif not failed and found and open_:
        not_run[name] = "; ".join(open_)
    else:
        checks[name] = bool(found) and not failed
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
        if scheduled is not None:
            report["schedule"]["scheduled_bins"] = len(scheduled & set(n2))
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
            a.pair_origin, a.schedule, rec.timebase_arg(a), rec.lag_arg(a), a.schedule_bins)
    for k, x in r["pilots"].items():
        if "error" in x:
            print(f"{k} ch{x['channel']}: {x['error']}")
            continue
        print(f"{k} ch{x['channel']}: {x['flagged_frames']} of {x['frames']} frames flagged "
              f"({x['missing_frames']} rows without a statistic not counted); mask on "
              f"{x['on']['bins']} bins, {x['on']['skipped_pairs']} pairs expected, {x['on']['failed']} failed; "
              f"mask off {x['off']['bins']} bins, {x['off']['failed']} failed; {x['switched']} switched, "
              f"{x['unresolved']} unresolved, {x['unscheduled']} unscheduled, "
              f"{x['uncovered']} uncovered, {x['ambiguous']} within the bounds but not attributable, "
              f"{x['unchecked']} without DTV counts; second-stage excision on in {x['excision_samples']}"
              + (f" ({x['lost_below_flagged']} mask-on with fewer lost ticks than flagged)"
                 if x['unchecked'] else ""))
    print(f"other bins: {r['other_bins']['bins']}, with DTV skips: {r['other_bins']['with_dtv_skips'] or 'none'}")
    if "schedule" in r:
        print("schedule: N2 samples " + ", ".join(f"{k} {v}" for k, v in r["schedule"]["schedule_states"].items()))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    return rec.print_checks(r)


if __name__ == "__main__":
    sys.exit(main())
