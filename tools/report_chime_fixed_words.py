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

For the control, also its flagged fraction (one minus kept) of the tested frames at each bound channel's word,
beside that word's model noise flag rate (noise_flag_rate in words.json).

The pilot of channel c is read from the coarse frequency that holds it (14: 844, 21: 736, 23: 706, 25: 675,
29: 614, 37: 491). Writes report.json, nights.csv, pairs.csv and control.csv, and exits 1 when a channel has no tested
frame. The words of words.json and archive.json must agree. Needs numpy and pilot-proxy.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


import numpy as np

from pilot_proxy.chime import raw_files
from pilot_proxy.chime.baseband import FRAME_SAMPLES
from pilot_proxy.pathfinder_words import tested_mask
from pilot_proxy.word_sweep import MISSING, NEVER, NOT_TESTED, keep_words, kept_counts, nights

ROOT = Path(__file__).resolve().parents[1]
WORDS = ROOT / "projects" / "chime_atsc" / "fixed_word" / "words.json"
CONTROL = 37
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
PAIR_SAMPLES = 2 * FRAME_SAMPLES        # N2Accumulate's even-odd pairs start on multiples of this


def channel_inputs(words, archive):
    """Return {channel: (word, (1 + g)^2)} of the bound channels and the control, and the budget in years."""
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


def pair_row(seqs, words, word, gain, budget):
    """Return the even-odd pairs of the frames (fpga_seq_num, keep word): tested, kept at word, kappa_pair, cost."""
    seqs, words = np.asarray(seqs, np.int64), np.asarray(words, np.int64)
    tested = tested_mask(words)
    at = {int(s): i for i, s in enumerate(seqs) if tested[i]}
    pairs = [(i, at[int(s) + FRAME_SAMPLES]) for i, s in enumerate(seqs)
             if tested[i] and s % PAIR_SAMPLES == 0 and int(s) + FRAME_SAMPLES in at]
    kept = sum(1 for i, j in pairs if words[i] <= word and words[j] <= word)
    kappa = kept / len(pairs) if pairs else None
    cost, within = _cost(kappa, gain, budget)
    return dict(pairs=len(pairs), kept_pairs=kept, kappa_pair=kappa, pair_cost_years=cost, within_budget=within,
                unpaired_frames=int(tested.sum()) - 2 * len(pairs))


def kept_row(words, word, gain, budget, seqs):
    kept, tested = kept_counts(words[tested_mask(words)], [word])
    kappa = kept[0] / tested if tested else None
    cost, within = _cost(kappa, gain, budget)
    return dict(frames=int((words != MISSING).sum()), kept=int(kept[0]), kappa=kappa, cost_years=cost,
                within_budget=within, not_tested=int((words == NOT_TESTED).sum()),
                no_decision=int((words == NEVER).sum()), paired=pair_row(seqs, words, word, gain, budget))


def _time_ns(utc):
    if utc is None:
        return -1
    return (datetime.fromisoformat(utc) - EPOCH) // timedelta(microseconds=1) * 1000


def baseband_blocks(paths):
    """Return {freq_id: {fpga_seq_num: (time_ns, [n_peak, d_rho])}} of the whole blocks of chime_baseband_detect
    reports. A block in two reports must agree."""
    out = {}
    for path in paths:
        for block in json.loads(Path(path).read_text())["blocks"]:
            if block["status"] == "partial":
                continue
            row = (_time_ns(block["utc"]), (int(block["n_peak"]), int(block["d_rho"])))
            seen = out.setdefault(int(block["freq_id"]), {}).setdefault(int(block["fpga_seq_num"]), row)
            if seen[1] != row[1]:
                raise ValueError(f"freq_id {block['freq_id']} block {block['fpga_seq_num']}: two reports differ "
                                 f"({path})")
    return out


def baseband_channel(blocks, freq_id):
    """Return (fpga_seq_num, time_ns, rows [n, 2]) of one freq_id from baseband_blocks, in fpga_seq_num order."""
    held = sorted(blocks.get(freq_id, {}).items())
    seqs = np.array([s for s, _ in held], np.int64)
    times = np.array([t for _, (t, _) in held], np.int64)
    rows = np.array([r for _, (_, r) in held], np.uint64).reshape(-1, 2)
    return seqs, times, rows


def report(chime_dir, words, archive, baseband_reports=None):
    """Return the report of a live run's dtv_stat files under chime_dir, or of chime_baseband_detect reports."""
    inputs, budget = channel_inputs(words, archive)
    blocks = baseband_blocks(baseband_reports) if baseband_reports else None
    channels, control = [], None
    for channel, (word, gain) in inputs.items():
        freq_id = raw_files.pilot_freq_id(channel)
        if blocks is None:
            seqs, times, rows = raw_files.read_channel(chime_dir, "stat", freq_id)
        else:
            seqs, times, rows = baseband_channel(blocks, freq_id)
        frame_words, night = keep_words(rows), nights(times)
        by_night = {}
        for label in sorted(set(night[frame_words != MISSING])):
            hit = night == label
            by_night[label or "unknown"] = kept_row(frame_words[hit], word, gain, budget, seqs[hit])
        entry = dict(channel=channel, freq_id=freq_id, word=word, eta=word / 65536, one_plus_g_squared=gain,
                     run=kept_row(frame_words, word, gain, budget, seqs), nights=by_night)
        channels.append(entry)
        if channel == CONTROL:
            bound = [c for c in inputs if c != CONTROL]
            kept, tested = kept_counts(frame_words[tested_mask(frame_words)], [inputs[c][0] for c in bound])
            control = [dict(word_of_channel=c, word=inputs[c][0], frames=tested,
                            flagged_fraction=(1 - k / tested) if tested else None,
                            model_noise_flag_rate=words["channels"][str(c)]["noise_flag_rate"])
                       for c, k in zip(bound, kept)]
    return dict(budget_years=budget, source="baseband" if blocks is not None else "dtv_stat", channels=channels,
                control_at_bound_words=control)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--chime-dir", help="CHIME dtv_stat HDF5 or raw files, searched recursively.")
    source.add_argument("--baseband-report", nargs="+",
                        help="Reports (--output) of chime_baseband_detect.py, one or many.")
    parser.add_argument("--archive", required=True, help="The dissertation's data/assembly/analytic/archive.json.")
    parser.add_argument("--words", default=str(WORDS), help="Word table (default: the repository's words.json).")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        result = report(args.chime_dir, json.loads(Path(args.words).read_text()),
                        json.loads(Path(args.archive).read_text()), args.baseband_report)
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
              f"{run['paired']['pair_cost_years']} yr")
    for row in result["control_at_bound_words"] or []:
        print(f"control at ch {row['word_of_channel']}'s word {row['word']}: flagged {row['flagged_fraction']} of "
              f"{row['frames']} frames, model {row['model_noise_flag_rate']:.3g}")
    untested = [str(entry["channel"]) for entry in result["channels"] if entry["run"]["kappa"] is None]
    if untested:
        sys.exit(f"no tested frame on channel {', '.join(untested)}: the detector did not test it in these files")


if __name__ == "__main__":
    main()
