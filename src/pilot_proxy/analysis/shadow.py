"""P2/C3 shadow comparison: every sister's received bit against the pilot's own decision, per (channel, frame).

    python -m pilot_proxy.analysis.shadow --instrument pathfinder --bundle BUNDLE/pilot_profiles.json \
        --stat 'DTV_DIR/**/dtv_stat.*.h5' --records 'RX_DIR/*.npz' [--mask-control] [--sister-freq-ids K ...] \
        [--seq-range FIRST LAST] [--out report.json]

The records are the receiver records of records.py. The files of one pipeline, those with its coarse_freq list (and,
in records that carry them, one run and epoch), are joined in seq order, so every count below runs across file
boundaries; frames are keyed by (run, epoch, seq), so a restart or a resync starts a new pipeline. Records of
several runs or epochs, or records with and without the run fields, of one coarse_freq list are counted as
separate pipelines, whose counts add; the report lists them under separated_pipelines. --seq-range keeps
the frames whose seq lies in [FIRST, LAST]: one part of a run, such as the frames between two restarts of a build
whose records carry no run field. On each pipeline, a relayed channel
whose pilot bin the pipeline does not hold is a sister channel there; its code is the code of its bins that lie in
that channel alone. With --mask-control the control, channel 37, is relayed and checked like any other channel.
With --sister-freq-ids (the run's relay_sister_freq_ids) only those bins are checked: the others do not wait. The
channels checked are the relayed channels of the bundle, or with --sister-freq-ids those with a listed bin of
their own; one with no sister record fails and is named. The pilot's decision is its dtv_stat row at the
channel's word. Per channel, over every sister pipeline:
  - a received decision (kept, dtv, no-decision) is compared as a bit: kept must be the pilot's keep, and dtv or
    no-decision its reject, no-decision exactly where the pilot made none (an untested row or d_rho = 0). A channel with no frame compared fails. A bin on a channel edge must be kept exactly
    when every relayed channel it lies in keeps, a channel whose pilot the pipeline holds included, and its keep
    must carry an arrival of every one of those channels' bits;
  - every decided frame has a pilot row: a decision whose frame the --stat files lack, or whose row is all ones
    (no statistic, records.missing), cannot be compared. The
    detector sends its rows in frames of many blocks (dtv_blocks_per_frame), and the last, partial one is not
    sent when a pipeline stops. With --stat-tail-frames N, up to N decided frames of a pipeline after the pilot's
    last row are left out and reported; more than N fail as before (default 0: none are left out);
  - frames masked by a rule (gap, timeout, end-of-queue, and link-down, which is a timeout while the channel
    is silent) are counted, at most --max-rule 1e-5 of the channel's frames, and at most --max-burst 2 in a row on
    one pipeline. Both counts run on each pipeline from the first to the last frame for which a packet of the
    channel arrived, so that pipelines started or stopped on different frames do not count; the frames left out
    before and after are reported. A pipeline with no arrival of the channel fails the check;
  - no frame is kept without its bit: a kept frame must carry the arrival of an accepted decision (in records with
    t_decision, the time its usable decision set the code);
  - the lag from the frame's write to its decision, 99.9th percentile under one frame: t_decision where the record
    has it, else the first arrival of a packet carrying a decision for the frame. A decision taken after its
    frame's deadline (t_deadline in the record, or --timeout-frames after the write) while the frame was still
    held is used, by the receiver's release rule; such decisions (t_decision > t_deadline) are counted and
    reported beside the lag as overdue, not failed;
  - every code byte is a release code with its reject bit set as the code requires, and no checked bin is
    not-relayed.
Frames released off (a receiver in apply mode with the mask switched off; a shadow receiver runs its rules with
the switch on or off) or epoch are counted and left out; the reasons are shares of the frames counted. A receiver
that releases the frames still waiting at an on-to-off switch as off, without a decision (builds that do not
finish queued frames under their own mode), leaves up to two such frames: the first two off frames after a frame
that is not off are reported as "not compared (switch boundary)", never as a pass or a mismatch.

The comparison is complete when every listed sister bin (--sister-freq-ids) has a record and every frame from the
first to the last recorded frame of each pipeline is recorded once. A missing bin or frame is reported NOT RUN,
with what is missing. The exit status is 1 when a check fails; otherwise 2 when the comparison is incomplete;
otherwise 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from pilot_proxy.relay import messages as msg
from pilot_proxy.relay.receiver import RULES

from . import records as rec

DECIDED = {msg.KEPT, msg.DTV, msg.UNDECIDED}
LEFT_OUT_CODES = [msg.OFF, msg.EPOCH]  # switched off, F-engine resync
LEFT_OUT = {msg.CODE_NAMES[c] for c in LEFT_OUT_CODES}
# the bytes a release writes: the code in bits 0 to 3, and the reject bit exactly on the codes that reject
LEGAL = {msg.NOT_RELAYED, msg.KEPT, msg.OFF} | {c | msg.REJECT_BIT for c in (
    msg.DTV, msg.UNDECIDED, msg.GAP, msg.TIMEOUT, msg.QUEUE_END, msg.LINK_DOWN, msg.EPOCH, msg.MASKED)}


def truth_lookup(pairs, pilot: int, word: int):
    """at(seq) -> 1 where the pilot keeps the frame, 0 where it flags it, 2 where it makes no decision (an
    untested row or d_rho = 0), -1 where it has no row or a row without a statistic (records.missing)."""
    seq, stat = pairs.get(pilot, (np.zeros(0, np.int64), np.zeros((0, 2), np.uint64)))
    stat = np.asarray(stat, np.uint64).reshape(-1, 2)
    keep = (~rec.flags(stat, word)).astype(np.int8)
    keep[(stat[:, 1] == 0) | ((stat[:, 0] == 0) & (stat[:, 1] == np.uint64(2**64 - 1)))] = 2
    keep[rec.missing(stat)] = -1

    def at(query):
        query = np.asarray(query)
        if not seq.size:
            return np.full(query.shape, -1, np.int8)
        i = np.minimum(np.searchsorted(seq, query), seq.size - 1)
        return np.where(seq[i] == query, keep[i], -1)
    return at


def checked_channels(instrument: int, roles: msg.Roles, sister_freq_ids=None) -> list[int]:
    """The channels the run relays to a sister bin: every relayed channel of the bundle, or with sister_freq_ids
    those with a listed bin that lies in that channel alone."""
    if sister_freq_ids is None:
        return sorted(roles.words)
    own = (tuple(c for c in msg.bin_channels(instrument, int(k)) if c in roles.words) for k in sister_freq_ids)
    return sorted({b[0] for b in own if len(b) == 1})


def _scalar(r: dict, field: str) -> int | None:
    """The record's run or epoch, None when the file has no such field."""
    if field not in r:
        return None
    v = np.unique(r[field])
    if v.size != 1:
        raise ValueError(f"record {r['path']}: {field} holds {v.size} values, not one")
    return int(v[0])


def pipelines(records: list[dict], n_f: int, seq_range=None) -> list[dict]:
    """Each pipeline's record files, those with one coarse_freq list, run and epoch, joined in seq order and cut to
    seq_range.

    Frames are keyed by (run, epoch, seq): files of another run or epoch are another pipeline. Files without run
    and epoch fields (records written before Kotekan added them) are one pipeline per coarse_freq list. A frame
    two files of one pipeline hold is kept once when their rows agree. When they differ the records are refused,
    naming both files: without run fields, a restart that reuses sequence numbers is the likely cause. "missing"
    counts the frames absent between the first and the last, and "gaps" gives the first few as (first missing
    seq, frames)."""
    groups = defaultdict(list)
    for r in records:
        groups[(tuple(int(k) for k in r["coarse_freq"]), _scalar(r, "run"), _scalar(r, "epoch"))].append(r)
    out = []
    for (freqs, run_id, epoch), files in groups.items():
        names = {tuple(int(c) for c in r["channels"]) for r in files}
        if len(names) > 1:
            raise ValueError(f"the record files of pipeline {files[0]['name']} ({freqs[0]}, ...) list different "
                             f"channels {sorted(names)}")
        chans = names.pop()
        fields = ["seq", "codes", "t_write", "t_arrival"] + [f for f in ("t_release", "t_deadline", "t_decision")
                                                              if all(f in r for r in files)]
        for r in files:
            T = np.shape(r["seq"])[0] if np.ndim(r["seq"]) == 1 else -1
            want = dict(seq=(T,), codes=(T, len(freqs)), t_write=(T,), t_arrival=(T, len(chans)),
                        t_release=(T,), t_deadline=(T,), t_decision=(T, len(chans)))
            bad = [f for f in fields if np.shape(r[f]) != want[f]]
            if T < 0 or bad:
                raise ValueError(f"record {r['name']}: {', '.join(bad) or 'seq'} not of the shape the coarse_freq, "
                                 f"channels and seq give")
        a = {f: np.concatenate([np.asarray(r[f]) for r in files]) for f in fields}
        a["seq"] = a["seq"].astype(np.int64)
        a["src"] = np.concatenate([np.full(np.shape(r["seq"])[0], i) for i, r in enumerate(files)])
        if seq_range is not None:
            a = {f: v[(a["seq"] >= seq_range[0]) & (a["seq"] <= seq_range[1])] for f, v in a.items()}
        order = np.argsort(a["seq"], kind="stable")
        a = {f: v[order] for f, v in a.items()}
        for i in np.flatnonzero(a["seq"][1:] == a["seq"][:-1]) + 1:
            if not all(np.array_equal(a[f][i], a[f][i - 1], equal_nan=True) for f in fields):
                raise ValueError(f"seq {a['seq'][i]} of pipeline {files[0]['name']} ({freqs[0]}, ...) differs between "
                                 f"{files[a['src'][i - 1]]['path']} and {files[a['src'][i]]['path']}: a restart "
                                 f"that reused sequence numbers is the likely cause; analyse each run on its own "
                                 f"(its own files, or --seq-range)")
        first = np.r_[True, a["seq"][1:] != a["seq"][:-1]] if a["seq"].size else np.zeros(0, bool)
        a = {f: v[first] for f, v in a.items()}
        step = np.diff(a["seq"]) // n_f
        gaps = [(int(a["seq"][i]) + n_f, int(step[i]) - 1) for i in np.flatnonzero(step > 1)]
        suffix = "" if run_id is None and epoch is None else f" run {run_id} epoch {epoch}"
        out.append(dict(a, name=files[0]["name"], label=f"{files[0]['name']} {freqs[0]}{suffix}", suffix=suffix,
                        coarse_freq=list(freqs), channels=list(chans), files=len(files), run=run_id, epoch=epoch,
                        missing=int(sum(g[1] for g in gaps)), gaps=gaps[:10]))
    return out


def run_lengths(flag: np.ndarray, start: np.ndarray) -> list[int]:
    """The length of each run of True in flag that begins where start is True."""
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(np.int8), 0]))
    return [int(b - a) for a, b in zip(edges[::2], edges[1::2]) if start[a]]


def longest_run(flag: np.ndarray) -> int:
    """The longest run of consecutive True."""
    if not flag.any():
        return 0
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(np.int8), 0]))
    return int((edges[1::2] - edges[::2]).max())


def run(instrument: int, bundle: dict, stat_paths, record_paths, max_rule=1e-5, max_lag_frames=1.0,
        mask_control=False, sister_freq_ids=None, seq_range=None, max_burst=2, timeout_frames=2.0,
        stat_tail_frames=0) -> dict:
    n_f = msg.FRAME_LENGTH[instrument]
    roles = msg.bundle_roles(bundle, mask_control=mask_control)
    pairs = rec.load_pairs(stat_paths, n_f)
    truth = {c: truth_lookup(pairs, roles.pilots[c], w) for c, w in roles.words.items()}
    have = {k: seq[~rec.missing(stat)] for k, (seq, stat) in pairs.items()}  # the rows with a statistic
    last_row = {c: int(have[roles.pilots[c]].max()) for c in roles.words
                if roles.pilots[c] in have and len(have[roles.pilots[c]])}

    def without_row(missing, seq, chans_of_bin):
        """(frames that fail for want of a pilot row, frames left out after the pilot's last row). The frames
        after the last row of any of the bin's channels are left out when the pipeline has at most
        stat_tail_frames of them."""
        tail = missing & np.any([seq > last_row[c] for c in chans_of_bin if c in last_row] or
                                [np.zeros(seq.shape, bool)], axis=0)
        n = int(tail.sum())
        return (int((missing & ~tail).sum()), n) if 0 < n <= stat_tail_frames else (int(missing.sum()), 0)
    codes = defaultdict(Counter)
    lags = defaultdict(list)
    late = defaultdict(list)  # per channel: lags of decisions taken after their frame's deadline
    wrong = Counter()
    wrong_reason = Counter()  # a reject labelled DTV where the pilot made no decision, or the other way round
    compared = Counter()
    no_pilot = Counter()
    after_rows = Counter()  # per channel: decided frames after the pilot's last row, left out (stat_tail_frames)
    edge_after_rows = Counter()
    inconsistent = Counter()
    edge = Counter()
    edge_without_bit = Counter()
    edge_no_pilot = Counter()
    without_bit = Counter()
    burst = Counter()  # per channel: the longest run of rule-masked frames on one pipeline
    window = defaultdict(Counter)  # per channel: frames and rule-masked frames inside the arrival spans, and outside
    silent = defaultdict(set)  # per channel: pipelines with no arrival
    boundary = Counter()  # per channel: frames released OFF at an on-to-off switch, not compared
    illegal = {}
    pipes = pipelines(rec.load_receiver(record_paths), n_f, seq_range)
    for r in pipes:
        freqs, seq, code = r["coarse_freq"], r["seq"], r["codes"]
        label = r["label"]
        chans = r["channels"]
        # the decision time: when the usable decision set the code, or else the first arrival of a decision
        t_dec = r["t_decision"] if "t_decision" in r else r["t_arrival"]
        bound = {c for c in roles.words if roles.pilots[c] in freqs}
        bins = [tuple(c for c in msg.bin_channels(instrument, k) if c in roles.words)
                if sister_freq_ids is None or k in sister_freq_ids else () for k in freqs]
        checked = np.array([bool(b) for b in bins])
        bad = ~np.isin(code, list(LEGAL)) | ((code == msg.NOT_RELAYED) & checked[None, :])
        if bad.any():
            illegal[label] = dict(bytes=int(bad.sum()), first=sorted({int(x) for x in code[bad]})[:5])
        deadline = r["t_deadline"] if "t_deadline" in r else r["t_write"] + timeout_frames * msg.FRAME_SECONDS
        for j, c in enumerate(chans):
            if c in bound or c not in roles.words:
                continue
            cols = [i for i, b in enumerate(bins) if b == (c,)]
            if not cols:
                continue
            cc = code[:, cols]
            inconsistent[c] += int((cc != cc[:, :1]).any(axis=1).sum())
            base, kept = cc[:, 0] & 0x0F, (cc[:, 0] & msg.REJECT_BIT) == 0
            for b, n in zip(*np.unique(base, return_counts=True)):
                codes[c][msg.CODE_NAMES.get(int(b), str(int(b)))] += int(n)
            t = truth[c](seq)
            decided = np.isin(base, list(DECIDED))
            failed, left = without_row(decided & (t < 0), seq, (c,))
            no_pilot[c] += failed
            after_rows[c] += left
            compared[c] += int((decided & (t >= 0)).sum())
            wrong[c] += int((decided & (t >= 0) & (kept != (t == 1))).sum())
            wrong_reason[c] += int((decided & (t >= 0) & ~kept & ((base == msg.UNDECIDED) != (t == 2))).sum())
            arrived = np.isfinite(r["t_arrival"][:, j])
            has_dec = np.isfinite(t_dec[:, j])
            without_bit[c] += int((kept & (base == msg.KEPT) & ~has_dec).sum())
            lag = (t_dec[:, j] - r["t_write"]) * 1e3
            lags[c] += lag[has_dec].tolist()
            late[c] += lag[has_dec & (t_dec[:, j] > deadline)].tolist()
            off = base == msg.OFF
            start = off & ~np.r_[True, off[:-1]]  # the first OFF frame after a frame that is not OFF
            boundary[c] += int(sum(min(2, n) for n in run_lengths(off, start)))
            counted, ruled = ~np.isin(base, LEFT_OUT_CODES), np.isin(base, list(RULES))
            span = (int(seq[arrived].min()), int(seq[arrived].max())) if arrived.any() else None
            if span is None:  # no packet of the channel ever arrived here: every frame counts
                silent[c].add(f"{r['name']} {freqs[cols[0]]}{r['suffix']}")
                span = (seq.min(), seq.max()) if seq.size else (0, 0)
            before, after = seq < span[0], seq > span[1]
            inside = ~before & ~after
            w = window[c]
            w["frames"] += int((counted & inside).sum())
            w["rule_masked"] += int((ruled & inside).sum())
            w["frames_before"] += int((counted & before).sum())
            w["frames_after"] += int((counted & after).sum())
            w["rule_masked_outside"] += int((ruled & (before | after)).sum())
            burst[c] = max(burst[c], longest_run(ruled & inside))
        for i, b in enumerate(bins):  # a bin on a channel edge keeps only when every channel it lies in keeps
            if len(b) < 2:
                continue
            base, kept = code[:, i] & 0x0F, (code[:, i] & msg.REJECT_BIT) == 0
            t = np.stack([truth[c](seq) for c in b])
            known = (t >= 0).all(axis=0)
            use = (kept | np.isin(base, list(DECIDED))) & known
            edge[b] += int((use & (kept != (t == 1).all(axis=0))).sum())
            failed, left = without_row((kept | np.isin(base, list(DECIDED))) & ~known, seq, b)
            edge_no_pilot[b] += failed
            edge_after_rows[b] += left
            remote = [c for c in b if c not in bound]  # a bound channel's decision is the pipeline's own
            legs = [chans.index(c) for c in remote if c in chans]
            bits = (np.isfinite(t_dec[:, legs]).all(axis=1) if len(legs) == len(remote)
                    else np.zeros(seq.size, bool))
            edge_without_bit[b] += int((kept & (base == msg.KEPT) & ~bits).sum())
    frame_ms = msg.FRAME_SECONDS * 1e3
    channels = {}
    for c in sorted(codes):
        total = sum(n for k, n in codes[c].items() if k not in LEFT_OUT)
        w = window[c]
        channels[str(c)] = dict(frames=total, codes=dict(codes[c]),
                                reasons={k: n / total for k, n in sorted(codes[c].items()) if k not in LEFT_OUT}
                                if total else {},
                                left_out={k: n for k, n in codes[c].items() if k in LEFT_OUT},
                                not_compared_switch_boundary=boundary[c],
                                rule_masked=w["rule_masked"],
                                rule_fraction=w["rule_masked"] / w["frames"] if w["frames"] else None,
                                rule_burst=burst[c],
                                rule_window=dict(frames=w["frames"], frames_before=w["frames_before"],
                                                 frames_after=w["frames_after"],
                                                 rule_masked_outside=w["rule_masked_outside"],
                                                 pipelines_without_arrival=sorted(silent[c])),
                                compared=compared[c], wrong_bit=wrong[c], wrong_reason=wrong_reason[c],
                                kept_without_bit=without_bit[c],
                                no_pilot_row=no_pilot[c],
                                after_last_pilot_row=after_rows[c],
                                inconsistent_bins=inconsistent[c],
                                lag_ms=rec.quantiles(lags[c]),
                                after_deadline=dict(n=len(late[c]), max_ms=round(max(late[c]), 3) if late[c] else None))
    expected = checked_channels(instrument, roles, sister_freq_ids)
    missing = [c for c in expected if c not in codes]
    all_lags = [x for c in lags for x in lags[c]]
    lag = rec.quantiles(all_lags)
    edges = lambda counter: {"-".join(map(str, b)): n for b, n in counter.items() if n}
    checks = {
        "every relayed channel has a sister record": bool(expected) and not missing,
        "every received bit equals the pilot's decision": bool(channels) and all(
            x["compared"] > 0 and x["wrong_bit"] == 0 and x["wrong_reason"] == 0 and x["inconsistent_bins"] == 0
            for x in channels.values()) and not sum(edge.values()),
        "every decided frame has a pilot row": bool(channels) and all(
            x["no_pilot_row"] == 0 for x in channels.values()) and not sum(edge_no_pilot.values()),
        "no frame kept without its bit": bool(channels) and all(
            x["kept_without_bit"] == 0 for x in channels.values()) and not sum(edge_without_bit.values()),
        f"rule-masked frames at most {max_rule:g} per channel, at most {max_burst} in a row": bool(channels) and all(
            x["rule_fraction"] is not None and x["rule_fraction"] <= max_rule and x["rule_burst"] <= max_burst
            and not x["rule_window"]["pipelines_without_arrival"] for x in channels.values()),
        "lag p99.9 under one frame": bool(lag) and lag["p999"] < max_lag_frames * frame_ms,
        "every code byte is a release code": bool(pipes) and not illegal,
    }
    not_run = {}
    held = {k for r in pipes for k in r["coarse_freq"]}
    absent = [int(k) for k in sister_freq_ids or () if int(k) not in held]
    if absent:
        not_run["every listed sister bin has a record"] = f"no record holds freq {absent}"
    unrecorded = {r["label"]: dict(missing=r["missing"], gaps=r["gaps"])
                  for r in pipes if r["missing"]}
    if unrecorded:
        not_run["every frame of each pipeline is recorded"] = "; ".join(
            f"{k}: {v['missing']} frames missing, first at seq {v['gaps'][0][0]}" for k, v in unrecorded.items())
    late_all = [x for c in late for x in late[c]]
    extra = dict(lag_from="t_decision") if any("t_decision" in r for r in pipes) else {}
    # the pipelines one name and coarse_freq list split into: several runs or epochs, or old and new records
    split = defaultdict(list)
    for r in pipes:
        split[f"{r['name']} {r['coarse_freq'][0]}"].append(r["label"] if r["suffix"] else f"{r['label']} (no run)")
    separated = {k: sorted(v) for k, v in split.items() if len(v) > 1}
    if separated:
        extra["separated_pipelines"] = separated
    return dict(**extra, channels=channels, relayed_channels=expected, no_sister_record=missing,
                edge_bin_mismatches=edges(edge), edge_bin_kept_without_bit=edges(edge_without_bit),
                edge_bin_no_pilot_row=edges(edge_no_pilot), edge_bin_after_last_pilot_row=edges(edge_after_rows),
                stat_tail_frames=stat_tail_frames, illegal_codes=illegal, unrecorded=unrecorded,
                pipelines=len(pipes), seq_range=list(seq_range) if seq_range else None,
                lag_ms=lag, frame_ms=frame_ms, timeout_ms=timeout_frames * frame_ms,
                after_deadline=dict(n=len(late_all), max_ms=round(max(late_all), 3) if late_all else None),
                checks=checks, not_run=not_run)


def line(c: str, x: dict) -> str:
    lag, w = x["lag_ms"], x["rule_window"]
    reasons = ", ".join(f"{k} {100 * v:.4f}%" for k, v in x["reasons"].items())
    silent = f", no arrival on {', '.join(w['pipelines_without_arrival'])}" if w["pipelines_without_arrival"] else ""
    return (f"ch{c}: {x['frames']} sister frames; {reasons}; left out {x['left_out'] or 'none'}; rule-masked "
            f"{x['rule_fraction']} ({x['rule_masked']} of {w['frames']} frames from the first to the last arrival, at "
            f"most {x['rule_burst']} in a row; left out {w['frames_before']} frames before and {w['frames_after']} "
            f"after, {w['rule_masked_outside']} of them rule-masked{silent}); wrong bit {x['wrong_bit']} of "
            f"{x['compared']} compared; no pilot row {x['no_pilot_row']}; "
            f"left out after the pilot's last row {x['after_last_pilot_row']}; kept without bit {x['kept_without_bit']}; "
            f"lag p50 {lag.get('p50')} p99 {lag.get('p99')} p99.9 {lag.get('p999')} max {lag.get('max')} ms, "
            f"{x['after_deadline']['n']} bits used after their frame's deadline; "
            f"{x['not_compared_switch_boundary']} frames not compared (switch boundary)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instrument", choices=rec.INSTRUMENTS, default="pathfinder")
    p.add_argument("--bundle", required=True, help="pilot_profiles.json of the run's bundle")
    p.add_argument("--stat", nargs="+", required=True, help="the pilots' dtv_stat .h5 or .npz files (globs allowed)")
    p.add_argument("--records", nargs="+", required=True, help="receiver records, .npz per pipeline (globs allowed)")
    p.add_argument("--max-rule", type=float, default=1e-5, help="largest rule-masked fraction per channel")
    p.add_argument("--max-burst", type=int, default=2, help="most rule-masked frames in a row on one pipeline")
    p.add_argument("--mask-control", action="store_true", help="the run set dtv_mask_control: the control is relayed")
    p.add_argument("--sister-freq-ids", nargs="+", type=int, help="the run's relay_sister_freq_ids")
    p.add_argument("--seq-range", nargs=2, type=int, metavar=("FIRST", "LAST"),
                   help="only the frames whose seq lies in [FIRST, LAST]")
    p.add_argument("--max-lag-frames", type=float, default=1.0, help="bound on the lag's 99.9th percentile")
    p.add_argument("--timeout-frames", type=float, default=2.0,
                   help="the receivers' timeout, for records without t_deadline (default 2)")
    p.add_argument("--stat-tail-frames", type=int, default=0,
                   help="leave out up to this many decided frames of a pipeline after the pilot's last row: the "
                        "detector's last, partial frame of rows (dtv_blocks_per_frame, 1024 on the Pathfinder) is "
                        "not sent when a pipeline stops (default 0)")
    p.add_argument("--out", help="write the report as JSON")
    a = p.parse_args(argv)
    r = run(rec.INSTRUMENTS[a.instrument], rec.read_bundle(a.bundle), a.stat, a.records, a.max_rule,
            a.max_lag_frames, a.mask_control, a.sister_freq_ids, a.seq_range, a.max_burst, a.timeout_frames,
            a.stat_tail_frames)
    for c, x in r["channels"].items():
        print(line(c, x))
    for c in r["no_sister_record"]:
        print(f"ch{c}: no sister record")
    print(f"all channels: lag {r['lag_ms']}; {r['after_deadline']['n']} bits used after their frame's deadline "
          f"({r['timeout_ms']:.3f} ms after the write unless the record gives it), latest "
          f"{r['after_deadline']['max_ms']} ms; edge-bin mismatches {r['edge_bin_mismatches'] or 'none'}")
    for k, v in r.get("separated_pipelines", {}).items():
        print(f"{k}: counted as {len(v)} pipelines, {'; '.join(v)}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    return rec.print_checks(r)


if __name__ == "__main__":
    sys.exit(main())
