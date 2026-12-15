"""P3 offline reference: the gate bytes and DTV skips a file-fed Kotekan replay of recorded pairs must reproduce.

    python -m pilot_proxy.analysis.replay_reference --instrument pathfinder --bundle BUNDLE/pilot_profiles.json \
        --stat 'P1_DIR/**/dtv_stat.*.h5' --layout layout.json --case clean --bin-frames 230 OUT_DIR \
        [--mask-control] [--sister-freq-ids K ...] [--depth C] [--frames N] [--n2 'REPLAY_VIS/*.h5']
    python -m pilot_proxy.analysis.replay_reference --list

layout.json maps each replay pipeline's name to its coarse_freq list. The recorded pairs drive the pilots: each
frame, a pipeline holding a pilot bin writes its local gate byte (0 where the pair at the word rejects the frame,
1 elsewhere) and publishes the frame's decision with the one before it, as pilot_proxy.relay.node does. Its own receiver
takes the same decision (DtvRelayReceiver's local feed from stat_buf), not the gate byte. Every pipeline
runs pilot_proxy.relay.receiver on a simulated clock: frame i is written at i T_f and its packets arrive 5 ms later,
unless the case drops or delays them. The receiver's queue has the depth C of the replay's correlation buffer
(--depth; default 4 on CHIME and 24 on the Pathfinder), which decides the frames a lost or late packet costs.
The gate byte of a bin is the local byte, cleared when the receiver rejects the bin (DtvRelayReceiver::emit). A
frame with no recorded pair for a pilot gets no packet, and its own receiver masks it (gap). A recorded row of all
ones (no statistic, records.missing) is decided as Kotekan decides that row (DtvRelayMessages decide and
DtvRfiMask both take it as tested and apply pilotproxy_v3_keep: kept at a word above 2^16, flagged below), so the
arrays still compare row by row with a replay that reads it. The totals in reference.json leave out the frames of
a bin whose relayed pilot has no statistic for them (a pair holding one, for the DTV-skipped pairs), and
rows_without_statistic and each pipeline's frames_without_statistic count them. With
--sister-freq-ids (relay_sister_freq_ids), only those bins wait for the relay, and every other bin keeps its
local byte.

The cases are the offline rehearsal's faults that fix the outcome of every frame (pilot_proxy.relay.rehearsal):
  clean        no fault
  drop2        every 50 frames, two consecutive packets of every pilot lost
  net-outage   no packet of frames 20 s to 22 s after the start reaches any receiver
  reorder      every 5th packet of every pilot delayed 1.5 frames, behind the next
  no-decision  the pilots do not test one frame in 50 per channel, and a 1 s block every 20 s
The replay applies the same case to its sender; the dropped and delayed packets are listed in reference.json.

Writes OUT_DIR/<pipeline>.npz: seq [T], coarse_freq [F], gate [T, F] (1 keep), codes [T, F] (decision_frame
rows), bin_start [B] and dtv_pairs [B, F], the pairs N2Accumulate skips per bin of --bin-frames frames from the
first frame; and OUT_DIR/reference.json, the run's manifest (instrument, epoch, layout, stat files, first frame
and frame count, bin length, bins per pipeline, mask state, depth, case, sister bins), the totals and a SHA-256
of each gate array. The replay's visibilities and counts must match a replay that writes these gate bytes; the
codes name the reason, which may differ (gap or timeout) where timing decides it.

With --n2, the replay's N2 files are checked against the manifest's pipelines (an .npz left in OUT_DIR by an
earlier run is not read): every N2 sample of a reference freq that starts inside the reference span must start
on a reference bin, last its bin length and have the mask on all through it, and its DTV-skipped ticks must
equal 2 N_f dtv_pairs (less the bin's lost samples; a bin with skipped pairs that lost one pair's ticks or more
is left out and counted). Two different samples of one (freq, bin) are refused by records.load_n2. The check is
not run, and says so, when a reference (freq, bin) has no N2 sample or is left out, when a pipeline of the
reference has no bin compared (its N2 file is missing), or when none of the bins compared on a pipeline is one
its receiver gates (a bin of a relayed channel). The exit status is 1 when the check fails, otherwise 2 when it
is not run, otherwise 0.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from pilot_proxy.relay import messages as msg, rehearsal as rh
from pilot_proxy.relay.receiver import Receiver

from . import records as rec

EPOCH, HASH = rh.EPOCH, rh.HASH
DETECTOR = 0.005  # s from a frame's write to its packets
CASES = {
    "clean": "no fault",
    "drop2": "every 50 frames, two consecutive packets of every pilot lost",
    "net-outage": "no packet of frames 20 s to 22 s after the start reaches any receiver",
    "reorder": "every 5th packet of every pilot delayed 1.5 frames, behind the next",
    "no-decision": "the pilots do not test one frame in 50 per channel, and a 1 s block every 20 s",
}


def decisions(case: str, seqs: np.ndarray, pairs, pilots: dict[int, tuple[int, int]]) -> dict[int, np.ndarray]:
    """Per pilot freq ID, the decision of each frame (msg.NONE where it has no recorded pair)."""
    T = msg.FRAME_SECONDS
    out = {}
    for k, (c, word) in pilots.items():
        d = np.full(seqs.size, msg.NONE, np.uint8)
        if k in pairs:
            seq, stat = pairs[k]
            i = np.searchsorted(seqs, seq)
            ok = (i < seqs.size) & (seqs[np.minimum(i, seqs.size - 1)] == seq)
            for j, pair in zip(i[ok], stat[ok]):
                pr = (int(pair[0]), int(pair[1]))
                if case == "no-decision" and rh.untested(c, rh.START + int(j), T):
                    pr = msg.UNTESTED_PAIR if j % 2 else (5, 0)
                d[j] = msg.decide(pr, word)
        out[k] = d
    return out


def faults(case: str, n: int) -> tuple[set[int], set[int]]:
    """(frames whose packets are dropped, frames whose packets are delayed 1.5 frames)."""
    i = np.arange(n)
    T = msg.FRAME_SECONDS
    if case == "drop2":
        return set(i[(i % 50 < 2) & (i >= 50)].tolist()), set()
    if case == "net-outage":
        return set(range(round(20 / T), min(n, round(22 / T)))), set()
    if case == "reorder":
        return set(), set(i[i % 5 == 0].tolist())
    return set(), set()


def simulate(instrument: int, freqs: list[int], roles: msg.Roles, seqs: np.ndarray, dec: dict, pilots: dict,
             dropped: set[int], delayed: set[int], sister_freq_ids=None, depth=None) -> tuple[np.ndarray, np.ndarray]:
    """(gate [T, F], codes [T, F]) of one pipeline, at queue depth C = depth (default: the instrument's)."""
    T, n = msg.FRAME_SECONDS, seqs.size
    index = {s: i for i, s in enumerate(seqs.tolist())}
    gate = np.ones((n, len(freqs)), np.uint8)
    for col, k in enumerate(freqs):
        if k in dec:
            gate[:, col] = dec[k] == msg.KEEP
    codes = np.zeros((n, len(freqs)), np.uint8)
    rx = Receiver(instrument, EPOCH, freqs, roles, HASH, params=msg.Params(c=depth or msg.QUEUE_DEPTH[instrument]),
                  period=T, sister_freq_ids=sister_freq_ids)

    def release(s, state, t_w, t_r, arrival):
        row = np.array(rx.decision_frame(state), np.uint8)
        i = index[s]
        codes[i] = row
        gate[i] &= (row & msg.REJECT_BIT) == 0
    rx.on_release = release
    local = set(rx.local)
    # channel -> local index; its own receiver takes the decision the packet carries
    bound = {c: i for c, i in msg.bound_pilots(roles, freqs).items() if c in local}
    remote = {c: roles.pilots[c] for c in local if c not in bound}
    queue: list = []
    order = itertools.count()

    def deliver_until(t):
        while queue and queue[0][0] <= t:
            due, _, raw = heapq.heappop(queue)
            rx.poll(due)
            rx.packet(raw, due)
        rx.poll(t)

    for i, s in enumerate(seqs.tolist()):
        t = i * T
        deliver_until(t)
        rx.write(s, t)
        for c, col in bound.items():
            rx.local_feed(msg.Packet(instrument, c, EPOCH, s, HASH, int(dec[freqs[col]][i])), t)
        if i in dropped:
            continue
        for c, k in remote.items():
            this = int(dec[k][i])
            if this == msg.NONE:
                continue
            prev = int(dec[k][i - 1]) if i and seqs[i - 1] == s - msg.FRAME_LENGTH[instrument] else msg.NONE
            raw = msg.encode(msg.Packet(instrument, c, EPOCH, s, HASH, this, prev))
            due = t + DETECTOR + (1.5 * T if i in delayed else 0.0)
            heapq.heappush(queue, (due, next(order), raw))
    deliver_until((n + 3) * T)
    return gate, codes


def without_statistic(instrument: int, freqs: list[int], roles: msg.Roles, seqs: np.ndarray, pairs,
                      pilots: dict) -> np.ndarray:
    """[T, F] True where a relayed pilot that a bin lies in has a row of all ones (records.missing) for the frame."""
    gone = {}
    for k in pilots:
        g = np.zeros(seqs.size, bool)
        if k in pairs:
            seq, stat = pairs[k]
            seq = seq[rec.missing(stat)]
            i = np.searchsorted(seqs, seq)
            ok = (i < seqs.size) & (seqs[np.minimum(i, seqs.size - 1)] == seq)
            g[i[ok]] = True
        gone[k] = g
    out = np.zeros((seqs.size, len(freqs)), bool)
    for col, k in enumerate(freqs):
        for c in msg.bin_channels(instrument, k):
            if c in roles.words and roles.pilots[c] in gone:
                out[:, col] |= gone[roles.pilots[c]]
    return out


def dtv_pairs(gate: np.ndarray, bin_frames: int) -> np.ndarray:
    """[B, F] pairs skipped per N2 bin: a pair (2j, 2j + 1) from the first frame with either gate byte 0."""
    b = gate.shape[0] // bin_frames
    g = gate[:b * bin_frames].reshape(b, bin_frames // 2, 2, -1)
    return (g == 0).any(axis=2).sum(axis=1)


def run(instrument: int, bundle: dict, stat_paths, layout: dict[str, list[int]], case: str, bin_frames: int,
        out_dir: Path, mask_control=False, frames=None, sister_freq_ids=None, depth=None) -> dict:
    if not isinstance(bin_frames, int) or bin_frames <= 0 or bin_frames % 2:
        raise ValueError(f"--bin-frames {bin_frames}: an N2 bin holds whole pairs, so a positive even number")
    n_f = msg.FRAME_LENGTH[instrument]
    roles = msg.bundle_roles(bundle, mask_control=mask_control)
    pilots = rec.bundle_words(bundle, mask_control)
    pairs = rec.load_pairs(stat_paths, n_f)
    held = [pairs[k][0] for k in pilots if k in pairs]
    if not held:
        raise ValueError("no recorded pairs of the bundle's pilots")
    first, last = min(int(s[0]) for s in held), max(int(s[-1]) for s in held)
    seqs = np.arange(first, last + n_f, n_f, dtype=np.int64)[:frames]
    dec = decisions(case, seqs, pairs, pilots)
    dropped, delayed = faults(case, seqs.size)
    depth = depth or msg.QUEUE_DEPTH[instrument]
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = {name: [int(k) for k in freqs] for name, freqs in layout.items()}
    summary = dict(case=case, about=CASES[case], instrument=instrument, epoch=EPOCH, stat_files=rec.expand(stat_paths),
                   layout=layout, frames=int(seqs.size), first_seq=first, bin_frames=bin_frames,
                   bins=int(seqs.size // bin_frames), state="on", mask_control=mask_control, depth=depth,
                   sister_freq_ids=sister_freq_ids,
                   rows_without_statistic={str(k): int(rec.missing(pairs[k][1]).sum()) for k in pilots if k in pairs},
                   dropped_packet_seqs=[int(seqs[i]) for i in sorted(dropped)],
                   delayed_packet_seqs=[int(seqs[i]) for i in sorted(delayed)], pipelines={})
    for name, freqs in layout.items():
        gate, codes = simulate(instrument, freqs, roles, seqs, dec, pilots, dropped, delayed, sister_freq_ids,
                               depth)
        skips = dtv_pairs(gate, bin_frames)
        starts = first + n_f * bin_frames * np.arange(skips.shape[0], dtype=np.int64)
        np.savez(out_dir / f"{name}.npz", seq=seqs, coarse_freq=np.array(freqs), gate=gate, codes=codes,
                 bin_start=starts, dtv_pairs=skips)
        # the totals leave out the frames without a statistic, and the pairs that hold one
        left = without_statistic(instrument, freqs, roles, seqs, pairs, pilots)
        rejected = (gate == 0) & ~left
        counted = dtv_pairs((gate | left).astype(np.uint8), bin_frames) if left.any() else skips
        base = (codes & 0x0F)[~left]
        summary["pipelines"][name] = dict(
            gate_sha256=hashlib.sha256(np.ascontiguousarray(gate).tobytes()).hexdigest(),
            rejected_frames={str(k): int(rejected[:, j].sum()) for j, k in enumerate(freqs) if rejected[:, j].any()},
            dtv_pairs={str(k): int(counted[:, j].sum()) for j, k in enumerate(freqs) if counted[:, j].any()},
            codes={msg.CODE_NAMES.get(int(b), str(int(b))): int(n) for b, n in zip(*np.unique(base, return_counts=True))},
            frames_without_statistic={str(k): int(left[:, j].sum()) for j, k in enumerate(freqs) if left[:, j].any()})
    (out_dir / "reference.json").write_text(json.dumps(summary, indent=1))
    return summary


def check_n2(instrument: int, ref_dir: Path, n2_paths) -> dict:
    """The replay's DTV-skipped ticks per (freq, bin) against the reference.

    Per pipeline of the reference: its (freq, bin) count, how many were compared, how many have no N2 sample,
    and both counts again for the bins its receiver gates (a code other than NOT_RELAYED). not_run lists why the
    check does not stand: a reference bin not compared, a pipeline with nothing compared, or one with no gated bin
    compared.
    """
    n_f = msg.FRAME_LENGTH[instrument]
    manifest = json.loads((ref_dir / "reference.json").read_text())
    if manifest["instrument"] != instrument:
        raise ValueError(f"{ref_dir}/reference.json is a reference of instrument {manifest['instrument']}")
    bin_ticks = manifest["bin_frames"] * n_f
    span = (manifest["first_seq"], manifest["first_seq"] + manifest["bins"] * bin_ticks)
    expected, owner, gated, pipelines = {}, {}, set(), {}
    for name in manifest["pipelines"]:
        z = np.load(ref_dir / f"{name}.npz")
        acts = ((z["codes"] & 0x0F) > msg.NOT_RELAYED).any(axis=0)
        pipelines[name] = dict(bins=0, compared=0, missing=0, gated_bins=0, gated_compared=0)
        for j, k in enumerate(z["coarse_freq"].tolist()):
            for b, s in enumerate(z["bin_start"].tolist()):
                expected[(k, s)] = 2 * n_f * int(z["dtv_pairs"][b, j])
                owner[(k, s)] = name
                pipelines[name]["bins"] += 1
                if acts[j]:
                    gated.add((k, s))
                    pipelines[name]["gated_bins"] += 1
    n2 = rec.load_n2(n2_paths, instrument, {k for k, _ in expected})
    failed, compared, seen, out = [], 0, set(), dict(unchecked=0, lossy=0)
    for k, a in n2.items():
        for t, s in enumerate(a["start"].tolist()):
            if (k, s) not in expected:
                if span[0] <= s < span[1]:
                    failed.append(dict(freq_id=k, start=s, why="starts on no reference bin"))
                continue
            seen.add((k, s))
            if not np.isfinite(a["dtv"][t]):
                raise ValueError("the replay's N2 files do not record the DTV-skipped ticks (CHIME archive or raw?)")
            wrong = [why for bad, why in ((a["length"][t] != bin_ticks, f"lasts {int(a['length'][t])} ticks, not "
                                           f"{bin_ticks}"), (not a["enabled"][t] == 1, f"mask on for "
                                           f"{a['enabled'][t]} of it")) if bad]
            if wrong:
                compared += 1
                pipelines[owner[(k, s)]]["compared"] += 1
                failed.append(dict(freq_id=k, start=s, why="; ".join(wrong)))
                continue
            verdict = rec.sample_verdict(a, t, "on", expected[(k, s)], 2 * n_f)
            if verdict == "ambiguous":
                out["lossy"] += 1
                continue
            compared += 1
            pipelines[owner[(k, s)]]["compared"] += 1
            pipelines[owner[(k, s)]]["gated_compared"] += (k, s) in gated
            if verdict == "fail":
                failed.append(dict(freq_id=k, start=s, expected_ticks=expected[(k, s)], dtv_ticks=int(a["dtv"][t])))
    for key in set(expected) - seen:
        pipelines[owner[key]]["missing"] += 1
    not_run = [] if compared else ["no bin compared"]
    if compared and compared < len(expected):
        not_run.append(f"{len(expected) - compared} of {len(expected)} reference bins not compared "
                       f"({len(expected) - len(seen)} with no N2 sample, {out['lossy']} lossy)")
    for name, x in pipelines.items():
        if not x["compared"]:
            not_run.append(f"pipeline {name}: none of its {x['bins']} reference bins compared")
        elif x["gated_bins"] and not x["gated_compared"]:
            not_run.append(f"pipeline {name}: none of its {x['gated_bins']} gated reference bins compared")
    if compared and not any(x["gated_compared"] for x in pipelines.values()):
        not_run.append("no bin compared is one the reference gates")
    return dict(compared=compared, lossy=out["lossy"], failed=failed, reference_bins=len(expected),
                missing=len(expected) - len(seen), pipelines=pipelines, not_run=not_run)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--list", action="store_true")
    p.add_argument("--instrument", choices=rec.INSTRUMENTS, default="pathfinder")
    p.add_argument("--bundle", help="pilot_profiles.json of the replay's bundle")
    p.add_argument("--stat", nargs="+", help="recorded dtv_stat .h5 or .npz files (globs allowed)")
    p.add_argument("--layout", help="JSON: each replay pipeline's name and coarse_freq list")
    p.add_argument("--case", choices=CASES, default="clean")
    p.add_argument("--bin-frames", type=int, help="frames per N2 bin (even); bins start at the first frame")
    p.add_argument("--frames", type=int, help="only the first N frames")
    p.add_argument("--mask-control", action="store_true", help="the replay sets dtv_mask_control: the control is relayed")
    p.add_argument("--sister-freq-ids", nargs="+", type=int,
                   help="the replay sets relay_sister_freq_ids: only these bins wait for the relay")
    p.add_argument("--depth", type=int, help="frames of the replay's correlation buffer, C (default: 4 on CHIME, "
                   "24 on the Pathfinder)")
    p.add_argument("--n2", nargs="+", help="the replay's N2 files, checked against the reference")
    a = p.parse_args(argv)
    if a.out and a.stat and not (a.bundle and a.layout and a.bin_frames):
        p.error("--stat needs --bundle, --layout and --bin-frames")
    if not a.out and (a.stat or a.n2):
        p.error("OUT_DIR is required")
    if a.list or not a.out:
        for name, about in CASES.items():
            print(f"{name:12s} {about}")
        return 0
    inst = rec.INSTRUMENTS[a.instrument]
    if a.stat:
        with open(a.layout) as f:
            layout = json.load(f)
        s = run(inst, rec.read_bundle(a.bundle), a.stat, layout, a.case, a.bin_frames, a.out, a.mask_control,
                a.frames, a.sister_freq_ids, a.depth)
        for name, x in s["pipelines"].items():
            print(f"{s['case']} {name}: codes {x['codes']}; DTV-skipped pairs {x['dtv_pairs']}")
        print(f"pilot rows without a statistic (decided as Kotekan decides them, left out of the totals): "
              f"{s['rows_without_statistic']}")
    if a.n2:
        c = check_n2(inst, a.out, a.n2)
        print(f"N2 check: {c['compared']} of {c['reference_bins']} reference bins compared, {len(c['failed'])} "
              f"differ, {c['lossy']} left out with a pair's ticks or more lost, {c['missing']} with no N2 sample")
        for name, x in c["pipelines"].items():
            print(f"  {name}: {x['compared']} of {x['bins']} compared ({x['gated_compared']} of {x['gated_bins']} "
                  f"gated), {x['missing']} with no N2 sample")
        for why in c["not_run"]:
            print(f"NOT RUN  {why}")
        with open(a.out / "n2_check.json", "w") as f:
            json.dump(c, f, indent=1)
        return 1 if c["failed"] else 2 if c["not_run"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
