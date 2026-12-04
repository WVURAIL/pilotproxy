"""Read the acceptance test at the fixed word of each channel, with no selection over words.

The words come from pilot_proxy.fixed_word. The frames are the score cache of the threshold rule.
--start and --stop restrict the frames to a span, in the units of the cache's frame time, so the same
words are read on a whole era and on its last months. Each channel is read on the steady test, then on its noise or remainder test (--second-test), with the
observing cost (1 + g)^2 / kappa against --budget-years.
"""
import argparse
import csv
import json
from pathlib import Path

from pilot_proxy import fixed_word
from pilot_proxy.characterization import fixed_word_outcome as outcome
from pilot_proxy.characterization import threshold_rule as rule


def _by_channel(path: Path, field: str | None = None) -> dict[int, float]:
    given = json.loads(path.read_text())
    given = given.get("channels", given)
    return {int(c): (v if field is None else v[field]) for c, v in given.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True, help="channel table of the telescope the scores come from")
    ap.add_argument("--power-limits", type=Path, required=True, help="checked power limit of each channel, mK^2")
    ap.add_argument("--coupling", type=Path, required=True, help="coupling.json of the coupling measurement")
    ap.add_argument("--coupling-field", default="coupling", help='field read from it, "coupling_upper_84" for the bound')
    ap.add_argument("--pilot-passband", type=Path, required=True, help="pilot passband factor r_c of each channel")
    ap.add_argument("--null-level", type=Path, required=True, help="null level of the fine ratio of each channel")
    ap.add_argument("--corrections", type=Path,
                    help='optional {"channel": {"offset": ..., "shift": ..., "margin": ...}} in shelf units')
    ap.add_argument("--second-test", type=Path, required=True,
                    help="second_test.json: the noise or remainder test inputs of each channel")
    ap.add_argument("--budget-years", type=float, default=10.0, help="observing budget, in clean-exposure years")
    ap.add_argument("--inputs", type=int, required=True, help="summed inputs of the detector")
    ap.add_argument("--channels", help="comma-separated channel numbers")
    ap.add_argument("--start", type=float)
    ap.add_argument("--stop", type=float)
    ap.add_argument("--detection-probability", type=float, default=fixed_word.DETECTION_PROBABILITY)
    ap.add_argument("--margin-db", type=float, default=fixed_word.MARGIN_DB)
    args = ap.parse_args(argv)
    if (args.out / "outcome.json").exists():
        ap.error("outcome.json already exists; use a new output directory")
    table = rule.load_table(args.table)
    limits = {int(c): float(v) for c, v in json.loads(args.power_limits.read_text()).items()}
    channels = [int(c) for c in args.channels.split(",")] if args.channels else sorted(c for c in limits if c != 37)
    limits = {c: limits[c] for c in channels}
    coupling = _by_channel(args.coupling, args.coupling_field)
    second = {int(c): v for c, v in json.loads(args.second_test.read_text())["channels"].items()}
    if args.coupling_field != "coupling":
        # the 84% bound scales every coupling power of a channel, the noise and steady fractions included
        scale = {c: coupling[c] / _by_channel(args.coupling, "coupling")[c] for c in channels}
        second = {c: {k: (x * scale[c] if k in ("noise_fraction", "steady_fraction") and x is not None else x)
                      for k, x in v.items()}
                  for c, v in second.items() if c in scale}
    passband, null = _by_channel(args.pilot_passband), _by_channel(args.null_level)
    corrections = {int(c): v for c, v in json.loads(args.corrections.read_text()).items()} if args.corrections else {}
    words = fixed_word.fixed_words(
        limits=limits, power_scales={c: rule.power_scale(table, c) for c in channels}, coupling=coupling,
        pilot_passband=passband, null_level=null, shelf_scale=rule.SHELF, inputs=args.inputs,
        second_test=second,
        detection_probability=args.detection_probability, margin_db=args.margin_db)
    rows = []
    for channel in channels:
        frames = outcome.restrict(rule.load_frames(channel, args.scores), start=args.start, stop=args.stop)
        fixed = words["channels"][channel]
        test = {k: v for k, v in second[channel].items() if k in fixed_word.SECOND_TEST_FIELDS[second[channel]["test"]]}
        rows.append(dict(
            outcome.full_outcome(frames, fixed["word_q16"], second_test=test, budget_years=args.budget_years,
                                 shelf=rule.SHELF, power_scale=rule.power_scale(table, channel),
                                 power_limit=limits[channel], tone_passband=passband[channel],
                                 coupling=coupling[channel], **corrections.get(channel, {})),
            binding_test=fixed["binding_test"], tolerated_over_limit=fixed["tolerated_over_limit"]))
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(schema="pilotproxy-fixed-word-outcome-v2", words=words,
                  inputs=dict(scores=str(args.scores.resolve()), start=args.start, stop=args.stop,
                              coupling_field=args.coupling_field, budget_years=args.budget_years,
                              table_provenance=table["provenance"],
                              corrections="given" if corrections else "none: offset, shift and margin read as 0"),
                  test="steady test and the noise or remainder test at the fixed word", channels=rows)
    (args.out / "outcome.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    columns = ["channel", "word_q16", "eta", "binding_test", "outcome", "within_budget", "cost_years", "kappa",
               "kept_captures", "steady_outcome", "upper_power_over_limit", "second_test", "second_ratio", "growth",
               "x", "upper_shelf", "tolerated_over_limit"]
    with (args.out / "outcome.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return result


if __name__ == "__main__":
    main()
