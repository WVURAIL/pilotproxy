"""Write the inputs of ``pilot-proxy fixed-words`` for CHIME.

    python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
        --out projects/chime_atsc/fixed_word

Every input describes the instrument, the forecast or the coupling. None is measured from frame powers.
All by channel:

  coupling.json       f_c = min[(gamma_c s_c)^2, gamma_tot_max^2], with gamma_c and s_c from temporal_rule.json and
                      gamma_tot_max the largest stacked bound over the epochs of coupling/tier2_epochs.json (the
                      stack term moved between epochs; the capture term did not), its 84% bound f_c K_0.84
                      (coupling_bootstrap.json, both factors one-sided), and the class
  second_test.json    the template projects/chime_atsc/second_test.template.json with its null fields
                      filled: growth_per_power G = growth / noise power of the reference noise forecast
                      (coupling/noise_budget.json "s_meas" for the noise test, coupling/remainder_budget.json
                      growth_ref / P_mK2 for the remainder test), and the noise-like noise_fraction
                      gamma^2 <s_b^2> (noise_budget.json gamma2 * s2). The remainder steady fraction is
                      min[gamma^2 (s^2 - floor^2), gamma_tot_max^2] to four significant figures, with the floor of
                      coupling/temporal.json over 0.886.
  power_limits.json   checked power limit a_lim (model_thresholds.json)
  pilot_passband.json r_c of the channelizer model: tone gain x line factor / model noise gain at the pilot
                      (pilot_passband.json "model")
  null_level.json     the level a noise-only fine ratio sits at: mu_0 = 2 |w_t|^2 / (|w_lo|^2 + |w_up|^2) of
                      the deployed weights, times the model ratio of the target to the reference noise gain
                      (pilot_passband.json "model")
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from pilot_proxy import fixed_word
from pilot_proxy.detector_contract import null_power_ratio_from_weight_norms, weight_term_norms_sq
from pilot_proxy.paths import CONFIGS_DIR
from pilot_proxy.runtime_bundle import export_runtime_weight_bundle

CONTROL = 37
RECEIVER = CONFIGS_DIR / "receiver_profiles" / "chime_dtv_fengine.json"
CORE = CONFIGS_DIR / "detector_core" / "pilotproxy_cuda_local_reference_power_ratio.json"
TEMPLATE = Path(__file__).resolve().parents[1] / "projects" / "chime_atsc" / "second_test.template.json"
SOURCES = ("temporal_rule.json", "coupling_bootstrap.json", "pilot_passband.json", "model_thresholds.json",
           "coupling/noise_budget.json", "coupling/remainder_budget.json", "coupling/tier2_epochs.json",
           "coupling/temporal.json")
FLOOR = 0.886  # mean resultant length of N random unit phasors, times sqrt(N)


def _sig4(v):
    return float(f"{v:.4g}")


def _rows(path: Path) -> dict[int, dict]:
    rows = json.loads(path.read_text())
    rows = rows["channels"] if isinstance(rows, dict) else rows
    if isinstance(rows, dict):
        return {int(c): r for c, r in rows.items()}
    return {int(r["channel"]): r for r in rows}


def weight_nulls(channels: list[int]) -> dict[int, float]:
    """Return mu_0 of the deployed CHIME weights of each channel, from an exported bundle."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "bundle"
        export_runtime_weight_bundle(receiver_profile_path=RECEIVER, detector_core_profile_path=CORE,
                                     physical_channels=channels,
                                     weight_coordinate_system="post_nyquist_zone_normalization", output_dir=out)
        bank = (out / "weights.bin").read_bytes()
        rows = json.loads((out / "pilot_profiles.json").read_text())["profiles"]
        nulls = {}
        for row in rows:
            offset, size = int(row["weight_bank_offset_bytes"]), int(row["weight_bank_nbytes"])
            weights = np.frombuffer(bank[offset:offset + size], dtype=np.int8).reshape(3, -1)
            target, lower, upper = weight_term_norms_sq(weights)
            nulls[int(row["physical_channel"])] = null_power_ratio_from_weight_norms(target, lower + upper)
    return nulls


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="data/assembly of the archive study")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--template", type=Path, default=TEMPLATE)
    args = ap.parse_args(argv)
    r = args.records
    temporal, boot, passband, thresholds = (_rows(r / name) for name in SOURCES[:4])
    noise_budget, remainder_budget = (_rows(r / name) for name in SOURCES[4:6])
    template = json.loads(args.template.read_text())
    epochs = {int(e["channel"]): e for e in json.loads((r / SOURCES[6]).read_text())["channels"]}
    floors = {int(f["channel"]): f["floor_longest"] for f in json.loads((r / SOURCES[7]).read_text())}
    for c, t in temporal.items():
        if t.get("gamma_tot") is not None and c in epochs:
            t["gamma_tot"] = epochs[c]["gamma_tot_max"]

    second = {}
    for c, given in template["channels"].items():
        row = dict(given)
        n, m = noise_budget.get(int(c)), remainder_budget.get(int(c))
        if row["test"] == "noise" and n is not None:
            row["growth_per_power"] = n["s_meas"]["growth"] / n["s_meas"]["P_d_mK2"]
            row["noise_fraction"] = n["gamma2"] * n["s2"]
        elif row["test"] == "remainder" and m is not None:
            row["growth_per_power"] = m["growth_ref"] / m["P_mK2"]
        if row["test"] == "remainder" and temporal.get(int(c), {}).get("gamma_tot") is not None:
            t = temporal[int(c)]
            floor = floors[int(c)] / FLOOR
            row["steady_fraction"] = _sig4(min(t["gamma_uq"] ** 2 * (t["s"] ** 2 - floor ** 2), t["gamma_tot"] ** 2))
        second[c] = row
    complete = {int(c) for c, v in second.items()
                if all(v.get(k) is not None for k in fixed_word.SECOND_TEST_FIELDS[v["test"]])}
    channels = sorted(c for c in thresholds if c != CONTROL and c in temporal and c in complete)

    mu0 = weight_nulls(channels)
    coupling, null, rc, limits = {}, {}, {}, {}
    for c in channels:
        t = temporal[c]
        redundant = (t["gamma_uq"] * t["s"]) ** 2
        stack = t.get("gamma_tot")
        f = min(redundant, stack ** 2) if stack is not None and np.isfinite(stack) else redundant
        k84 = boot[c]["K_0.84"]["K"] if c in boot else None
        coupling[str(c)] = dict(coupling=f, coupling_upper_84=None if k84 is None else min(f * k84, 1.0),
                                redundant_gamma=t["gamma_uq"], temporal_factor=t["s"], stack_gamma_tot=stack,
                                captures=boot.get(c, {}).get("captures"), **{"class": t["call"]})
        model = passband[c]["model"]
        rc[str(c)] = model["r_c"]
        null[str(c)] = mu0[c] * model["noise_gain_target"] / model["noise_gain_reference"]
        limits[str(c)] = thresholds[c]["power_limit"]

    provenance = dict(records="dissertation-proposal/data/assembly",
                      sha256={n: hashlib.sha256((r / n).read_bytes()).hexdigest() for n in SOURCES})
    files = {
        "coupling.json": dict(schema="pilotproxy-coupling-v1", provenance=provenance,
                              note="f_c = min[(gamma s)^2, gamma_tot_max^2], gamma_tot_max from coupling/tier2_epochs.json; the 84% bound "
                                   "multiplies it by K_0.84 of coupling_bootstrap.json.",
                              channels=coupling),
        "second_test.json": dict(template, channels={str(c): second[str(c)] for c in channels},
                                 note=template["note"] + " Filled by tools/build_fixed_word_inputs.py.",
                                 provenance=provenance),
        "power_limits.json": limits,
        "pilot_passband.json": dict(note="r_c of the channelizer model (pilot_passband.json model.r_c)",
                                    channels=rc),
        "null_level.json": dict(note="mu_0 of the deployed weights times the model noise-gain ratio of the target "
                                     "to the references (pilot_passband.json model)", channels=null),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        (args.out / name).write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    return files


if __name__ == "__main__":
    main()
