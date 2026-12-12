"""P2/C3 shadow comparison: every sister's received bit against the pilot's own decision, per (channel, frame).

    python3 -m analysis.shadow --instrument pathfinder --bundle BUNDLE/pilot_profiles.json \
        --stat 'DTV_DIR/**/dtv_stat.*.h5' --records 'RX_DIR/*.npz' [--mask-control] [--sister-freq-ids K ...] \
        [--out report.json]

The records are the receiver records of records.py; the files of one pipeline are those with its coarse_freq
list. On each pipeline, a relayed channel whose pilot bin the pipeline does not hold is a sister channel there;
its code is the code of its bins that lie in that channel alone. With --mask-control the control, channel 37, is
relayed and checked like any other channel. With --sister-freq-ids (the run's relay_sister_freq_ids) only those
bins are checked: the others do not wait. The channels checked are the relayed channels of the bundle, or with
--sister-freq-ids those with a listed bin of their own; one with no sister record fails and is named.
The pilot's decision is its dtv_stat row at the channel's word. Per channel, over every
sister pipeline:
  - a received decision (kept, dtv, no-decision) is compared as a bit: kept must be the pilot's keep, and dtv or
    no-decision its reject. A bin on a channel edge must be kept exactly when both channels keep. A channel with
    no frame compared fails;
  - every decided frame has a pilot row: a decision whose frame the --stat files lack cannot be compared;
  - frames masked by a rule (gap, timeout, end-of-queue, and link-down, which is a timeout while the channel
    is silent) are counted, at most --max-rule 1e-5 of the channel's frames. Both counts run on each pipeline
    from the first to the last frame for which a packet of the channel arrived, so that pipelines started or
    stopped on different frames do not count; the frames left out before and after are reported. A pipeline
    with no arrival of the channel fails the check;
  - no frame is kept without its bit: a kept frame must carry the arrival of an accepted decision;
  - the lag from the frame's write to the first arrival of its bit, 99.9th percentile under one frame.
Frames released off (a receiver in apply mode with the mask switched off; a shadow receiver runs its rules
with the switch on or off) or epoch are counted and left out. The exit status is 1 when a check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from relay import messages as msg
from relay.receiver import RULES

from . import records as rec

DECIDED = {msg.KEPT, msg.DTV, msg.UNDECIDED}
LEFT_OUT_CODES = [msg.OFF, msg.EPOCH, 0]  # switched off, F-engine resync, never released
LEFT_OUT = {msg.CODE_NAMES.get(c, str(c)) for c in LEFT_OUT_CODES}


def truth_lookup(pairs, pilot: int, word: int):
    """at(seq) -> 1 where the pilot keeps the frame, 0 where it rejects it, -1 where it has no row."""
    seq, stat = pairs.get(pilot, (np.zeros(0, np.int64), np.zeros((0, 2), np.uint64)))
    keep = (~rec.flags(stat, word)).astype(np.int8)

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


def arrival_spans(records: list[dict]) -> dict:
    """{(pipeline, channel): (seq of the first frame with an arrival, seq of the last)} over all the record files
    of the pipeline, which share its coarse_freq list."""
    spans = {}
    for r in records:
        pipeline = tuple(int(k) for k in r["coarse_freq"])
        for j, c in enumerate(int(c) for c in r["channels"]):
            seq = r["seq"][np.isfinite(r["t_arrival"][:, j])]
            if seq.size:
                lo, hi = spans.get((pipeline, c), (int(seq.min()), int(seq.max())))
                spans[(pipeline, c)] = (min(lo, int(seq.min())), max(hi, int(seq.max())))
    return spans


def run(instrument: int, bundle: dict, stat_paths, record_paths, max_rule=1e-5, max_lag_frames=1.0,
        mask_control=False, sister_freq_ids=None) -> dict:
    n_f = msg.FRAME_LENGTH[instrument]
    roles = msg.bundle_roles(bundle, mask_control=mask_control)
    pairs = rec.load_pairs(stat_paths, n_f)
    truth = {c: truth_lookup(pairs, roles.pilots[c], w) for c, w in roles.words.items()}
    codes = defaultdict(Counter)
    lags = defaultdict(list)
    wrong = Counter()
    compared = Counter()
    no_pilot = Counter()
    inconsistent = Counter()
    edge = Counter()
    without_bit = Counter()
    window = defaultdict(Counter)  # per channel: frames and rule-masked frames inside the arrival spans, and outside
    silent = defaultdict(set)  # per channel: pipelines with no arrival
    records = rec.load_receiver(record_paths)
    spans = arrival_spans(records)
    for r in records:
        freqs, seq, code = [int(k) for k in r["coarse_freq"]], r["seq"], r["codes"]
        chans = [int(c) for c in r["channels"]]
        bound = {c for c in roles.words if roles.pilots[c] in freqs}
        bins = [tuple(c for c in msg.bin_channels(instrument, k) if c in roles.words)
                if sister_freq_ids is None or k in sister_freq_ids else () for k in freqs]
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
            no_pilot[c] += int((decided & (t < 0)).sum())
            compared[c] += int((decided & (t >= 0)).sum())
            wrong[c] += int((decided & (t >= 0) & (kept != (t == 1))).sum())
            arrived = np.isfinite(r["t_arrival"][:, j])
            without_bit[c] += int((kept & (base == msg.KEPT) & ~arrived).sum())
            lag = (r["t_arrival"][:, j] - r["t_write"]) * 1e3
            lags[c] += lag[np.isfinite(lag)].tolist()
            counted, ruled = ~np.isin(base, LEFT_OUT_CODES), np.isin(base, list(RULES))
            span = spans.get((tuple(freqs), c))
            if span is None:  # no packet of the channel ever arrived here: every frame counts
                silent[c].add(f"{r['name']} {freqs[cols[0]]}")
                span = (seq.min(), seq.max()) if seq.size else (0, 0)
            before, after = seq < span[0], seq > span[1]
            w = window[c]
            w["frames"] += int((counted & ~before & ~after).sum())
            w["rule_masked"] += int((ruled & ~before & ~after).sum())
            w["frames_before"] += int((counted & before).sum())
            w["frames_after"] += int((counted & after).sum())
            w["rule_masked_outside"] += int((ruled & (before | after)).sum())
        for i, b in enumerate(bins):  # a bin on a channel edge keeps only when both channels keep
            if len(b) < 2 or any(c in bound for c in b):
                continue
            base, kept = code[:, i] & 0x0F, (code[:, i] & msg.REJECT_BIT) == 0
            t = np.stack([truth[c](seq) for c in b])
            use = np.isin(base, list(DECIDED)) & (t >= 0).all(axis=0)
            edge[b] += int((use & (kept != (t == 1).all(axis=0))).sum())
    frame_ms = msg.FRAME_SECONDS * 1e3
    channels = {}
    for c in sorted(codes):
        total = sum(n for k, n in codes[c].items() if k not in LEFT_OUT)
        w = window[c]
        channels[str(c)] = dict(frames=total, codes=dict(codes[c]),
                                reasons={k: n / total for k, n in sorted(codes[c].items())} if total else {},
                                rule_masked=w["rule_masked"],
                                rule_fraction=w["rule_masked"] / w["frames"] if w["frames"] else None,
                                rule_window=dict(frames=w["frames"], frames_before=w["frames_before"],
                                                 frames_after=w["frames_after"],
                                                 rule_masked_outside=w["rule_masked_outside"],
                                                 pipelines_without_arrival=sorted(silent[c])),
                                compared=compared[c], wrong_bit=wrong[c], kept_without_bit=without_bit[c],
                                no_pilot_row=no_pilot[c],
                                inconsistent_bins=inconsistent[c],
                                lag_ms=rec.quantiles(lags[c]))
    expected = checked_channels(instrument, roles, sister_freq_ids)
    missing = [c for c in expected if c not in codes]
    all_lags = [x for c in lags for x in lags[c]]
    lag = rec.quantiles(all_lags)
    checks = {
        "every relayed channel has a sister record": bool(expected) and not missing,
        "every received bit equals the pilot's decision": bool(channels) and all(
            x["compared"] > 0 and x["wrong_bit"] == 0 and x["inconsistent_bins"] == 0
            for x in channels.values()) and not sum(edge.values()),
        "every decided frame has a pilot row": bool(channels) and all(
            x["no_pilot_row"] == 0 for x in channels.values()),
        "no frame kept without its bit": bool(channels) and all(
            x["kept_without_bit"] == 0 for x in channels.values()),
        f"rule-masked frames at most {max_rule:g} per channel": bool(channels) and all(
            x["rule_fraction"] is not None and x["rule_fraction"] <= max_rule
            and not x["rule_window"]["pipelines_without_arrival"] for x in channels.values()),
        "lag p99.9 under one frame": bool(lag) and lag["p999"] < max_lag_frames * frame_ms,
    }
    return dict(channels=channels, relayed_channels=expected, no_sister_record=missing,
                edge_bin_mismatches={"-".join(map(str, b)): n for b, n in edge.items() if n},
                lag_ms=lag, frame_ms=frame_ms, checks=checks)


def line(c: str, x: dict) -> str:
    lag, w = x["lag_ms"], x["rule_window"]
    reasons = ", ".join(f"{k} {100 * v:.4f}%" for k, v in x["reasons"].items())
    silent = f", no arrival on {', '.join(w['pipelines_without_arrival'])}" if w["pipelines_without_arrival"] else ""
    return (f"ch{c}: {x['frames']} sister frames; {reasons}; rule-masked {x['rule_fraction']} ({x['rule_masked']} "
            f"of {w['frames']} frames from the first to the last arrival; left out {w['frames_before']} frames "
            f"before and {w['frames_after']} after, {w['rule_masked_outside']} of them rule-masked{silent}); wrong bit "
            f"{x['wrong_bit']} of {x['compared']} compared; no pilot row {x['no_pilot_row']}; kept without bit {x['kept_without_bit']}; lag p50 {lag.get('p50')} p99 {lag.get('p99')} p99.9 {lag.get('p999')} max "
            f"{lag.get('max')} ms")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instrument", choices=rec.INSTRUMENTS, default="pathfinder")
    p.add_argument("--bundle", required=True, help="pilot_profiles.json of the run's bundle")
    p.add_argument("--stat", nargs="+", required=True, help="the pilots' dtv_stat .h5 or .npz files (globs allowed)")
    p.add_argument("--records", nargs="+", required=True, help="receiver records, .npz per pipeline (globs allowed)")
    p.add_argument("--max-rule", type=float, default=1e-5, help="largest rule-masked fraction per channel")
    p.add_argument("--mask-control", action="store_true", help="the run set dtv_mask_control: the control is relayed")
    p.add_argument("--sister-freq-ids", nargs="+", type=int, help="the run's relay_sister_freq_ids")
    p.add_argument("--max-lag-frames", type=float, default=1.0, help="bound on the lag's 99.9th percentile")
    p.add_argument("--out", help="write the report as JSON")
    a = p.parse_args(argv)
    r = run(rec.INSTRUMENTS[a.instrument], rec.read_bundle(a.bundle), a.stat, a.records, a.max_rule,
            a.max_lag_frames, a.mask_control, a.sister_freq_ids)
    for c, x in r["channels"].items():
        print(line(c, x))
    for c in r["no_sister_record"]:
        print(f"ch{c}: no sister record")
    print(f"all channels: lag {r['lag_ms']}; edge-bin mismatches {r['edge_bin_mismatches'] or 'none'}")
    for name, ok in r["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    return 0 if all(r["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
