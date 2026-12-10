#!/usr/bin/env python3
"""Kept fraction and observing cost of the fixed words on a CHIME detect-only run (test plan C2).

    report_chime_fixed_words.py --chime-dir <copy of dtv_output_dir> \
        --archive <dissertation>/data/assembly/analytic/archive.json --output-dir c2

For each channel within budget in words.json, and the control (channel 37) at its own word, per night and over
the run: the frames present, the kept fraction kappa at the channel's word and the cost (1 + g)^2 / kappa in
years, within budget when at most the archive's budget_years. kappa is taken over the tested frames, those with a
decision (pathfinder_words.tested_mask). The rows the detector did not test (not_tested) and the frames with
d_rho = 0 (no_decision) are counted beside it. (1 + g)^2 is the channel's archive cost times its
archive kappa (archive.json, as in tables/fixed_word_outcome.tex). A night runs from local mean solar noon at
DRAO to the next and is named by the date of its evening; frames whose time is not recorded are under "unknown".

For the control, also its flagged fraction (one minus kept) of the tested frames at each bound channel's word,
beside that word's model noise flag rate (noise_flag_rate in words.json).

The pilot of channel c is read from the coarse frequency that holds it (14: 844, 21: 736, 23: 706, 25: 675,
29: 614, 37: 491). Writes report.json, nights.csv and control.csv, and exits 1 when a channel has no tested
frame. The words of words.json and archive.json must agree. Needs numpy and pilot-proxy.
"""
import argparse
import json
import os
import sys
from pathlib import Path


from pilot_proxy.chime import raw_files
from pilot_proxy.pathfinder_words import tested_mask
from pilot_proxy.word_sweep import MISSING, NEVER, NOT_TESTED, keep_words, kept_counts, nights

ROOT = Path(__file__).resolve().parents[1]
WORDS = ROOT / "projects" / "chime_atsc" / "fixed_word" / "words.json"
CONTROL = 37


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


def kept_row(words, word, gain, budget):
    kept, tested = kept_counts(words[tested_mask(words)], [word])
    kappa = kept[0] / tested if tested else None
    cost = gain / kappa if kappa else None
    return dict(frames=int((words != MISSING).sum()), kept=int(kept[0]), kappa=kappa, cost_years=cost,
                within_budget=None if kappa is None else bool(cost is not None and cost <= budget),
                not_tested=int((words == NOT_TESTED).sum()), no_decision=int((words == NEVER).sum()))


def report(chime_dir, words, archive):
    inputs, budget = channel_inputs(words, archive)
    channels, control = [], None
    for channel, (word, gain) in inputs.items():
        freq_id = raw_files.pilot_freq_id(channel)
        _, times, rows = raw_files.read_channel(chime_dir, "stat", freq_id)
        frame_words, night = keep_words(rows), nights(times)
        by_night = {}
        for label in sorted(set(night[frame_words != MISSING])):
            by_night[label or "unknown"] = kept_row(frame_words[night == label], word, gain, budget)
        entry = dict(channel=channel, freq_id=freq_id, word=word, eta=word / 65536, one_plus_g_squared=gain,
                     run=kept_row(frame_words, word, gain, budget), nights=by_night)
        channels.append(entry)
        if channel == CONTROL:
            bound = [c for c in inputs if c != CONTROL]
            kept, tested = kept_counts(frame_words[tested_mask(frame_words)], [inputs[c][0] for c in bound])
            control = [dict(word_of_channel=c, word=inputs[c][0], frames=tested,
                            flagged_fraction=(1 - k / tested) if tested else None,
                            model_noise_flag_rate=words["channels"][str(c)]["noise_flag_rate"])
                       for c, k in zip(bound, kept)]
    return dict(budget_years=budget, channels=channels, control_at_bound_words=control)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chime-dir", required=True, help="CHIME dtv_stat HDF5 or raw files, searched recursively.")
    parser.add_argument("--archive", required=True, help="The dissertation's data/assembly/analytic/archive.json.")
    parser.add_argument("--words", default=str(WORDS), help="Word table (default: the repository's words.json).")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        result = report(args.chime_dir, json.loads(Path(args.words).read_text()),
                        json.loads(Path(args.archive).read_text()))
    except ValueError as exc:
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
              f"kappa {run['kappa']}, cost {run['cost_years']} yr, {len(entry['nights'])} nights")
    untested = [str(entry["channel"]) for entry in result["channels"] if entry["run"]["kappa"] is None]
    if untested:
        sys.exit(f"no tested frame on channel {', '.join(untested)}: the detector did not test it in these files")


if __name__ == "__main__":
    main()
