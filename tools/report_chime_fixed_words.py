#!/usr/bin/env python3
"""Kept fraction and observing cost of the fixed words on a CHIME detect-only run (C2) or on baseband captures (C2b).

    report_chime_fixed_words.py --chime-dir <copy of dtv_output_dir> \
        --archive <dissertation>/data/assembly/analytic/archive.json --output-dir c2
    report_chime_fixed_words.py --baseband-report <chime_baseband_detect.py --output files> \
        --archive <dissertation>/data/assembly/analytic/archive.json --output-dir c2b

--chime-dir reads the dtv_stat files of a live run. --baseband-report reads instead the whole blocks of
chime_baseband_detect.py reports (one or many, for example one per capture), with each block's [n_peak, d_rho] and
its time from the capture's time0_ctime; the partial blocks are not frames. A block in two reports is counted once.

For each channel within budget in words.json, and the control (channel 37) at its own word, per night and over
the run: the frames present, the kept fraction kappa at the channel's word and the cost (1 + g)^2 / kappa in
years, within budget when at most the archive's budget_years. kappa is taken over the tested frames, those with a
decision (pathfinder_words.tested_mask). The rows the detector did not test (not_tested) and the frames with
d_rho = 0 (no_decision) are counted beside it. (1 + g)^2 is the channel's archive cost times its
archive kappa (archive.json, as in tables/fixed_word_outcome.tex). A night runs from local mean solar noon at
DRAO to the next and is named by the date of its evening; frames whose time is not recorded are under "unknown".

Pairs (CHIME's even-odd estimator, conclusions.tex): N2Accumulate pairs correlation frames from multiples of
2 x 16384 samples (one detector frame is one correlation frame on the upgrade), so a frame whose fpga_seq_num is a
multiple of 32768 pairs with the next frame. A pair is tested when both frames are; it is kept when both are kept
at the channel's word. kappa_pair is the kept share of the tested pairs and the pair cost (1 + g)^2 / kappa_pair
(dissertation Appendix, Paired Exposure at the Fixed Words). unpaired_frames counts the tested frames without a
tested partner (the edges of a capture). A pair is counted in the night of its even frame and dropped from the
nights, not the run, when its frames fall in two nights.

With --baseband-report, each channel's run also has a capture-weighted kept fraction (capture_weighted), the
estimator of the dissertation's Eq. 5.1: each capture (event_id) keeps kept / (tested + no_decision) of its frames,
a frame with no decision counting as lost, and kappa is the mean over the captures with a frame. Its ledger lists
the captures, those without a frame, and the frames counted, lost without a decision and left out (not tested).
The pooled kappa above stays the diagnostic. Pairs are formed within one capture only, and a block reported by two
captures, or at two times, is refused (two epochs share the counter after a reset). A block whose channel is not
the one whose pilot its freq_id holds is refused.

For the control, also its flagged fraction (one minus kept) of the tested frames at each bound channel's word,
beside that word's model noise flag rate (noise_flag_rate in words.json).

The pilot of channel c is read from the coarse frequency that holds it (14: 844, 16: 813, 21: 736, 23: 706,
25: 675, 29: 614, 37: 491). Writes report.json, nights.csv, pairs.csv and control.csv, and exits 1 when a channel has no tested
frame. report.json names the word table by its table_sha256, the epoch given with --epoch and each channel's
freq_id: bind-fixed-words --qualify takes it only for that table, that epoch and the bundle's receiver channels. The words of words.json and archive.json must agree. Needs numpy and pilotproxy.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


import numpy as np

from pilotproxy.chime import raw_files
from pilotproxy.chime.baseband import FRAME_SAMPLES
from pilotproxy.pathfinder_words import tested_mask
from pilotproxy.word_sweep import MISSING, NEVER, NOT_TESTED, keep_words, kept_counts, nights

ROOT = Path(__file__).resolve().parents[1]
WORDS = ROOT / "projects" / "chime_atsc" / "fixed_word" / "words.json"
CONTROL = 37
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
PAIR_SAMPLES = 2 * FRAME_SAMPLES        # N2Accumulate's even-odd pairs start on multiples of this


def channel_inputs(words, archive):
    """Return {channel: (word, (1 + g)^2)} of the bound channels and the control, and the budget in years."""
    channels = [int(r["channel"]) for r in archive["channels"]]
    repeated = sorted({c for c in channels if channels.count(c) > 1})
    if repeated:
        raise ValueError(f"archive.json has several records of channel {', '.join(map(str, repeated))}")
    records = {int(r["channel"]): r for r in archive["channels"]}
    records[CONTROL] = archive["control"]
    bound = sorted(int(c) for c, row in words["channels"].items() if row.get("within_budget"))
    out = {}
    for channel in [*bound, CONTROL]:
        record = records[channel]
        word = int(record["words"]["measured"])
        if channel != CONTROL and word != int(words["channels"][str(channel)]["word_q16"]):
            raise ValueError(f"channel {channel}: word {words['channels'][str(channel)]['word_q16']} in words.json, "
                             f"{word} in archive.json; use the archive record of this word table")
        out[channel] = (word, record["archive"]["cost_years"] * record["archive"]["kappa"])
    return out, float(archive["budget_years"])


def _cost(kappa, gain, budget):
    cost = gain / kappa if kappa else None
    return cost, None if kappa is None else bool(cost is not None and cost <= budget)


def pair_row(seqs, words, word, gain, budget, captures=None):
    """Return the even-odd pairs of the frames (fpga_seq_num, keep word): tested, kept at word, kappa_pair, cost.

    With captures (one label per frame), the two frames of a pair must be of one capture.
    """
    seqs, words = np.asarray(seqs, np.int64), np.asarray(words, np.int64)
    tested = tested_mask(words)
    at = {int(s): i for i, s in enumerate(seqs) if tested[i]}
    pairs = [(i, at[int(s) + FRAME_SAMPLES]) for i, s in enumerate(seqs)
             if tested[i] and s % PAIR_SAMPLES == 0 and int(s) + FRAME_SAMPLES in at]
    if captures is not None:
        pairs = [(i, j) for i, j in pairs if captures[i] == captures[j]]
    kept = sum(1 for i, j in pairs if words[i] <= word and words[j] <= word)
    kappa = kept / len(pairs) if pairs else None
    cost, within = _cost(kappa, gain, budget)
    return dict(pairs=len(pairs), kept_pairs=kept, kappa_pair=kappa, pair_cost_years=cost, within_budget=within,
                unpaired_frames=int(tested.sum()) - 2 * len(pairs))


def kept_row(words, word, gain, budget, seqs, captures=None):
    kept, tested = kept_counts(words[tested_mask(words)], [word])
    kappa = kept[0] / tested if tested else None
    cost, within = _cost(kappa, gain, budget)
    return dict(frames=int((words != MISSING).sum()), kept=int(kept[0]), kappa=kappa, cost_years=cost,
                within_budget=within, not_tested=int((words == NOT_TESTED).sum()),
                no_decision=int((words == NEVER).sum()), paired=pair_row(seqs, words, word, gain, budget, captures))


def capture_weighted_row(words, word, gain, budget, captures):
    """Return the capture-weighted kept fraction of Eq. 5.1 and its ledger: the mean over captures of each capture's
    kept / (tested + no_decision), a frame with no decision counting as lost and an untested row left out."""
    words, captures = np.asarray(words, np.int64), np.asarray(captures, dtype=object)
    counted = (words != MISSING) & (words != NOT_TESTED)
    fractions, ledger = [], dict(captures=0, captures_without_frames=0, frames_counted=0, kept=0,
                                 no_decision_counted_lost=0, not_tested_left_out=int((words == NOT_TESTED).sum()),
                                 missing_left_out=int((words == MISSING).sum()))
    for label in sorted(set(captures.tolist()), key=str):
        hit = captures == label
        frames = int((hit & counted).sum())
        kept = int((hit & tested_mask(words) & (words <= word)).sum())
        ledger["captures"] += 1
        ledger["frames_counted"] += frames
        ledger["kept"] += kept
        ledger["no_decision_counted_lost"] += int((hit & (words == NEVER)).sum())
        if frames:
            fractions.append(kept / frames)
        else:
            ledger["captures_without_frames"] += 1
    kappa = float(np.mean(fractions)) if fractions else None
    cost, within = _cost(kappa, gain, budget)
    return dict(kappa=kappa, cost_years=cost, within_budget=within, ledger=ledger)


def _time_ns(utc):
    if utc is None:
        return -1
    return (datetime.fromisoformat(utc) - EPOCH) // timedelta(microseconds=1) * 1000


def baseband_blocks(paths):
    """Return {freq_id: {fpga_seq_num: (time_ns, [n_peak, d_rho], event_id)}} of the whole blocks of
    chime_baseband_detect reports. A block in two reports must agree in its pair, time and capture, and a block's
    channel must be the one whose pilot its freq_id holds."""
    pilots = {raw_files.pilot_freq_id(c): c for c in range(14, 38)}
    out = {}
    for path in paths:
        for block in json.loads(Path(path).read_text())["blocks"]:
            if block["status"] == "partial":
                continue
            freq_id = int(block["freq_id"])
            if "channel" in block and int(block["channel"]) != pilots.get(freq_id):
                raise ValueError(f"freq_id {freq_id} block {block['fpga_seq_num']} was detected as channel "
                                 f"{block['channel']}, but freq_id {freq_id} holds the pilot of channel "
                                 f"{pilots.get(freq_id)} ({path}); check the bundle's receiver_channel_id")
            row = (_time_ns(block["utc"]), (int(block["n_peak"]), int(block["d_rho"])), block.get("event_id"))
            seen = out.setdefault(freq_id, {}).setdefault(int(block["fpga_seq_num"]), row)
            if seen[1] != row[1]:
                raise ValueError(f"freq_id {freq_id} block {block['fpga_seq_num']}: two reports differ ({path})")
            if seen != row:
                raise ValueError(f"freq_id {freq_id} block {block['fpga_seq_num']} is in two captures or at two "
                                 f"times ({seen[2]} at {seen[0]} ns, {row[2]} at {row[0]} ns, {path}): a counter "
                                 "reset; report each epoch on its own")
    return out


def baseband_channel(blocks, freq_id):
    """Return (fpga_seq_num, time_ns, rows [n, 2], event_id) of one freq_id from baseband_blocks, in fpga_seq_num
    order."""
    held = sorted(blocks.get(freq_id, {}).items())
    seqs = np.array([s for s, _ in held], np.int64)
    times = np.array([t for _, (t, _, _) in held], np.int64)
    rows = np.array([r for _, (_, r, _) in held], np.uint64).reshape(-1, 2)
    events = np.array([e for _, (_, _, e) in held], dtype=object)
    return seqs, times, rows, events


def report(chime_dir, words, archive, baseband_reports=None, epoch=None):
    """Return the report of a live run's dtv_stat files under chime_dir, or of chime_baseband_detect reports."""
    inputs, budget = channel_inputs(words, archive)
    blocks = baseband_blocks(baseband_reports) if baseband_reports else None
    channels, control = [], None
    for channel, (word, gain) in inputs.items():
        freq_id = raw_files.pilot_freq_id(channel)
        if blocks is None:
            seqs, times, rows = raw_files.read_channel(chime_dir, "stat", freq_id)
            events = None
        else:
            seqs, times, rows, events = baseband_channel(blocks, freq_id)
        frame_words, night = keep_words(rows), nights(times)
        by_night = {}
        for label in sorted(set(night[frame_words != MISSING])):
            hit = night == label
            by_night[label or "unknown"] = kept_row(frame_words[hit], word, gain, budget, seqs[hit],
                                                    None if events is None else events[hit])
        run = kept_row(frame_words, word, gain, budget, seqs, events)
        if events is not None:
            run["capture_weighted"] = capture_weighted_row(frame_words, word, gain, budget, events)
        entry = dict(channel=channel, freq_id=freq_id, word=word, eta=word / 65536, one_plus_g_squared=gain,
                     run=run, nights=by_night)
        channels.append(entry)
        if channel == CONTROL:
            bound = [c for c in inputs if c != CONTROL]
            kept, tested = kept_counts(frame_words[tested_mask(frame_words)], [inputs[c][0] for c in bound])
            control = [dict(word_of_channel=c, word=inputs[c][0], frames=tested,
                            flagged_fraction=(1 - k / tested) if tested else None,
                            model_noise_flag_rate=words["channels"][str(c)]["noise_flag_rate"])
                       for c, k in zip(bound, kept)]
    return dict(budget_years=budget, source="baseband" if blocks is not None else "dtv_stat",
                table_sha256=words.get("table_sha256"), epoch=epoch, channels=channels, control_at_bound_words=control)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--chime-dir", help="CHIME dtv_stat HDF5 or raw files, searched recursively.")
    source.add_argument("--baseband-report", nargs="+",
                        help="Reports (--output) of chime_baseband_detect.py, one or many.")
    parser.add_argument("--archive", required=True, help="The dissertation's data/assembly/analytic/archive.json.")
    parser.add_argument("--words", default=str(WORDS), help="Word table (default: the repository's words.json).")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epoch", help="The epoch label the words are bound with (bind-fixed-words --epoch); "
                        "bind-fixed-words --qualify refuses a report of another epoch or of none.")
    args = parser.parse_args(argv)
    try:
        result = report(args.chime_dir, json.loads(Path(args.words).read_text()),
                        json.loads(Path(args.archive).read_text()), args.baseband_report, args.epoch)
    except (OSError, KeyError, ValueError) as exc:
        sys.exit(str(exc))
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "report.json"), "w") as out:
        json.dump(result, out, indent=1)
    with open(os.path.join(args.output_dir, "nights.csv"), "w") as out:
        out.write("atsc_channel,freq_id,word,night,frames,kept,kappa,cost_years,within_budget,not_tested,"
                  "no_decision\n")
        for entry in result["channels"]:
            for night, row in [*entry["nights"].items(), ("run", entry["run"])]:
                kappa = "" if row["kappa"] is None else f"{row['kappa']:.6f}"
                cost = "" if row["cost_years"] is None else f"{row['cost_years']:.3f}"
                out.write(f"{entry['channel']},{entry['freq_id']},{entry['word']},{night},{row['frames']},"
                          f"{row['kept']},{kappa},{cost},{'' if row['within_budget'] is None else row['within_budget']},"
                          f"{row['not_tested']},{row['no_decision']}\n")
    with open(os.path.join(args.output_dir, "pairs.csv"), "w") as out:
        out.write("atsc_channel,freq_id,word,night,pairs,kept_pairs,kappa_pair,pair_cost_years,within_budget,"
                  "unpaired_frames\n")
        for entry in result["channels"]:
            for night, row in [*entry["nights"].items(), ("run", entry["run"])]:
                pair = row["paired"]
                kappa = "" if pair["kappa_pair"] is None else f"{pair['kappa_pair']:.6f}"
                cost = "" if pair["pair_cost_years"] is None else f"{pair['pair_cost_years']:.3f}"
                within = "" if pair["within_budget"] is None else pair["within_budget"]
                out.write(f"{entry['channel']},{entry['freq_id']},{entry['word']},{night},{pair['pairs']},"
                          f"{pair['kept_pairs']},{kappa},{cost},{within},{pair['unpaired_frames']}\n")
    with open(os.path.join(args.output_dir, "control.csv"), "w") as out:
        out.write("word_of_channel,word,frames,flagged_fraction,model_noise_flag_rate\n")
        for row in result["control_at_bound_words"] or []:
            flagged = "" if row["flagged_fraction"] is None else f"{row['flagged_fraction']:.6g}"
            out.write(f"{row['word_of_channel']},{row['word']},{row['frames']},{flagged},"
                      f"{row['model_noise_flag_rate']:.6g}\n")
    for entry in result["channels"]:
        run = entry["run"]
        print(f"ch {entry['channel']} (freq_id {entry['freq_id']}, word {entry['word']}): {run['frames']} frames, "
              f"{run['not_tested']} not tested, {run['no_decision']} without a decision, "
              f"kappa {run['kappa']}, cost {run['cost_years']} yr, {len(entry['nights'])} nights; "
              f"{run['paired']['pairs']} pairs, kappa_pair {run['paired']['kappa_pair']}, pair cost "
              f"{run['paired']['pair_cost_years']} yr" + (
                  f"; capture-weighted kappa {run['capture_weighted']['kappa']}, cost "
                  f"{run['capture_weighted']['cost_years']} yr over {run['capture_weighted']['ledger']['captures']} "
                  "captures" if "capture_weighted" in run else ""))
    for row in result["control_at_bound_words"] or []:
        print(f"control at ch {row['word_of_channel']}'s word {row['word']}: flagged {row['flagged_fraction']} of "
              f"{row['frames']} frames, model {row['model_noise_flag_rate']:.3g}")
    untested = [str(entry["channel"]) for entry in result["channels"] if entry["run"]["kappa"] is None]
    if untested:
        sys.exit(f"no tested frame on channel {', '.join(untested)}: the detector did not test it in these files")


if __name__ == "__main__":
    main()
