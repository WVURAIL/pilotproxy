"""Write the inputs of tools/fixed_word_outcome.py for CHIME from the records of the archive study.

    python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
        --scores <score cache> --out projects/chime_atsc/fixed_word

Inputs, all by channel:
  coupling.json       f_c = min[(gamma_c s_c)^2, gamma_tot^2] (temporal_rule.json), its 84% bound
                      f_c K_0.84 (coupling_bootstrap.json, both factors one-sided), and the class
  null_level.json     mu_0 g_c: the flat-noise ratio of the weights times the passband factor
                      (default_words.json), the level a noise-only fine ratio sits at
  pilot_passband.json r_c (pilot_passband.json)
  power_limits.json   checked power limit a_lim (model_thresholds.json)
  corrections.json    at the fixed word: the passband offset o_c (estimate_offset.json), the selection
                      shift of the control and the margin pad (sweeps65/ch<c>.npz), in shelf units
  windows.json        the last 12 months of each channel's era (recent_year.json), in frame time
  second_test.json    the template projects/chime_atsc/second_test.template.json with its null fields
                      filled: growth_per_power G = growth / noise power of the reference noise forecast
                      (coupling/noise_budget.json "s_meas" for the noise test, coupling/remainder_budget.json
                      growth_ref / P_mK2 for the remainder test), and the noise-like noise_fraction
                      gamma^2 <s_b^2> (noise_budget.json gamma2 * s2). A channel with no reference forecast
                      keeps its nulls and is left out of the words.

The corrections depend on the word, so the words are computed here with the frozen policy values of
pilot_proxy.fixed_word, and fixed_word_outcome.py recomputes the same words from the same inputs. The
words at the 84% coupling bound scale the noise and steady fractions with the coupling, as the tool does.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from pilot_proxy import fixed_word
from pilot_proxy.characterization import threshold_rule as rule

CONTROL = 37


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> dict[int, dict]:
    rows = json.loads(path.read_text())["channels"]
    if isinstance(rows, dict):
        return {int(c): r for c, r in rows.items()}
    return {int(r["channel"]): r for r in rows}


def _month_start(label: str) -> float:
    y, m = map(int, label.split("-"))
    return dt.datetime(y, m, 1, tzinfo=dt.timezone.utc).timestamp()


def _month_end(label: str) -> float:
    y, m = map(int, label.split("-"))
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return dt.datetime(y, m, 1, tzinfo=dt.timezone.utc).timestamp()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="data/assembly of the archive study")
    ap.add_argument("--scores", type=Path, required=True, help="score cache the records were built from")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inputs", type=int, default=2048)
    ap.add_argument("--template", type=Path, default=Path("projects/chime_atsc/second_test.template.json"))
    args = ap.parse_args(argv)
    r = args.records
    sources = ["temporal_rule.json", "coupling_bootstrap.json", "default_words.json", "pilot_passband.json",
               "model_thresholds.json", "estimate_offset.json", "recent_year.json"]
    temporal, boot = _rows(r / sources[0]), _rows(r / sources[1])
    default, passband = _rows(r / sources[2]), _rows(r / sources[3])
    thresholds, offsets = _rows(r / sources[4]), _rows(r / sources[5])
    recent = _rows(r / sources[6])
    sources += ["coupling/noise_budget.json", "coupling/remainder_budget.json"]
    noise_budget = {int(x["channel"]): x for x in json.loads((r / sources[7]).read_text())}
    remainder_budget = {int(x["channel"]): x for x in json.loads((r / sources[8]).read_text())}
    template = json.loads(args.template.read_text())
    second = {}
    for c, given in template["channels"].items():
        row = dict(given)
        n, m = noise_budget.get(int(c)), remainder_budget.get(int(c))
        if row["test"] == "noise" and n is not None:
            row["growth_per_power"] = n["s_meas"]["growth"] / n["s_meas"]["P_d_mK2"]
            row["noise_fraction"] = n["gamma2"] * n["s2"]
        elif row["test"] == "remainder" and m is not None:
            row["growth_per_power"] = m["growth_ref"] / m["P_mK2"]
        second[c] = row
    complete = {int(c) for c, v in second.items()
                if all(v.get(k) is not None for k in fixed_word.SECOND_TEST_FIELDS[v["test"]])}
    channels = sorted(c for c in thresholds if c != CONTROL and c in temporal and c in complete)

    coupling, null, rc, limits, windows = {}, {}, {}, {}, {}
    for c in channels:
        t = temporal[c]
        redundant = (t["gamma_uq"] * t["s"]) ** 2
        stack = t.get("gamma_tot")
        f = min(redundant, stack ** 2) if stack is not None and np.isfinite(stack) else redundant
        k84 = boot[c]["K_0.84"]["K"] if c in boot else None
        coupling[str(c)] = dict(coupling=f, coupling_upper_84=None if k84 is None else min(f * k84, 1.0),
                                redundant_gamma=t["gamma_uq"], temporal_factor=t["s"], stack_gamma_tot=stack,
                                temporal_floor=None, captures=boot.get(c, {}).get("captures"), **{"class": t["call"]},
                                epochs=[])
        null[str(c)] = default[c]["mu0"] * default[c]["g"]
        rc[str(c)] = passband[c]["r_c"]
        limits[str(c)] = thresholds[c]["power_limit"]
        months = recent[c]["windows"]["last_12_months"]["months"]
        windows[str(c)] = dict(months=months[:2], start=_month_start(months[0]), stop=_month_end(months[1]))

    table = rule.load_table()
    words = fixed_word.fixed_words(
        limits={c: limits[str(c)] for c in channels},
        power_scales={c: rule.power_scale(table, c) for c in channels},
        coupling={c: coupling[str(c)]["coupling"] for c in channels},
        pilot_passband={c: rc[str(c)] for c in channels}, null_level={c: null[str(c)] for c in channels},
        shelf_scale=rule.SHELF, inputs=args.inputs,
        second_test={c: second[str(c)] for c in channels})
    scale = {c: coupling[str(c)]["coupling_upper_84"] / coupling[str(c)]["coupling"] for c in channels
             if coupling[str(c)]["coupling_upper_84"]}
    second_bound = {c: {k: (v * scale[c] if k in ("noise_fraction", "steady_fraction") and v is not None else v)
                        for k, v in second[str(c)].items()} for c in scale}
    bound_words = fixed_word.fixed_words(
        limits={c: limits[str(c)] for c in channels if coupling[str(c)]["coupling_upper_84"]},
        power_scales={c: rule.power_scale(table, c) for c in channels},
        coupling={c: coupling[str(c)]["coupling_upper_84"] for c in channels},
        pilot_passband={c: rc[str(c)] for c in channels}, null_level={c: null[str(c)] for c in channels},
        shelf_scale=rule.SHELF, inputs=args.inputs, second_test=second_bound)
    est = json.loads((r / "estimate_offset.json").read_text())

    def corrections(table_of_words):
        out = {}
        for c, w in table_of_words["channels"].items():
            z = np.load(r / "sweeps65" / f"ch{c}.npz")
            j = int(np.searchsorted(z["word"], np.uint64(w["word_q16"]), side="right")) - 1
            if j < 0:
                out[str(c)] = dict(offset=offsets[c]["predicted"], shift=0.0, margin=0.0)
                continue
            o = offsets[c]
            pad = (2 * z["selection_shift_se"][j] + 2 * o["null_se"] + est["route_disagreement"]
                   + 2 * o["curvature_se"])
            out[str(c)] = dict(offset=float(o["predicted"]), shift=float(z["selection_shift"][j]), margin=float(pad))
        return out

    args.out.mkdir(parents=True, exist_ok=True)
    provenance = dict(records=f"{r.resolve().parent.parent.name}/{r.parent.name}/{r.name}", scores=args.scores.resolve().parent.name,
                      sha256={n: _sha(r / n) for n in sources})
    meas = dict(schema="pilotproxy-coupling-v1", provenance=provenance,
                note="f_c = min[(gamma s)^2, gamma_tot^2] of temporal_rule.json; the 84% bound multiplies it by "
                     "K_0.84 of coupling_bootstrap.json. The second test is in second_test.json.",
                measurement=dict(captures_digest=provenance["sha256"]["temporal_rule.json"], code_commit=None,
                                 gain_solution_max_age_hours=48),
                channels=coupling)
    files = {"coupling.json": meas, "null_level.json": null, "pilot_passband.json": rc, "power_limits.json": limits,
             "corrections.json": corrections(words), "corrections_upper_84.json": corrections(bound_words),
             "windows.json": windows,
             "second_test.json": dict(template, channels=second,
                                      note=template["note"] + " Filled by tools/build_fixed_word_inputs.py.",
                                      provenance=provenance),
             "channels.json": dict(channels=channels,
                                   left_out=sorted(int(c) for c in second if int(c) not in complete),
                                   reason="no reference noise forecast for the second test"),
             "policy.json": dict(detection_probability=fixed_word.DETECTION_PROBABILITY,
                                 margin_db=fixed_word.MARGIN_DB, frozen=dt.date.today().isoformat())}
    for name, value in files.items():
        (args.out / name).write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    return files


if __name__ == "__main__":
    main()
