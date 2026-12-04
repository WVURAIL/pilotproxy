"""Write the inputs of ``pilot-proxy fixed-words`` for CHIME.

    python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
        --out projects/chime_atsc/fixed_word

Every input describes the instrument, the forecast or the coupling. None is measured from frame powers.
All by channel:

  coupling.json       the coupling rule, from the capture count N and the phase call of coupling/phase_call.json
                      (all captures of the channel, no era restriction; coherent if s > 0.7, noise-like if
                      s <= floor / 0.886 = 1/sqrt(N) for unit phasors, mixed otherwise; checked here). Geometry bounds gamma at 1, and a phase
                      random between N captures leaves 1/N of the power: a noise-like channel has f_c = f_n = 1/N,
                      a mixed or coherent one f_c = 1. The noise fraction is f_n = 1/N, and a remainder channel
                      has the steady fraction f_s = 1 - 1/N (1/N if it is called noise-like).
  second_test.json    the template projects/chime_atsc/second_test.template.json with its null fields
                      filled: growth_per_power G = growth / noise power of the reference noise forecast
                      (coupling/noise_budget.json "s_meas" for the noise test; for the remainder test
                      analytic/inputs/remainder_reference.json, the forecast at the rule power
                      P_ref = a_lim/(N - 1), the wandering part of a kept power whose steady part 1 - 1/N
                      reaches a_lim), and f_n and f_s of the coupling rule.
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
SOURCES = ("coupling/phase_call.json", "pilot_passband.json", "model_thresholds.json", "coupling/noise_budget.json",
           "analytic/inputs/remainder_reference.json")


# noise-like when the temporal factor is within floor / 0.886, 1/sqrt(N) for unit phasors: a steady part that
# passes then leaves at most 1/N of the power (T_CALL of the proposal's coupling/phase_call.py)
T_CALL = 1 / 0.886
COHERENT = 0.7


def phase_call(s: float, floor: float) -> str:
    """Return the phase call of a channel from its temporal factor s and random-phase floor."""
    return "coherent" if s > COHERENT else "noise-like" if s <= T_CALL * floor else "mixed"


def coupling_rule(captures: int, call: str, test: str) -> dict:
    """Return f_c, f_n and, for the remainder test, f_s of a channel with N captures and its phase call."""
    if captures < 1 or call not in ("noise-like", "mixed", "coherent"):
        raise ValueError(f"no coupling rule for N = {captures} and call {call!r}")
    rule = dict(coupling=1.0 / captures if call == "noise-like" else 1.0, noise_fraction=1.0 / captures)
    if test == "remainder":
        rule["steady_fraction"] = 1.0 - 1.0 / captures if call != "noise-like" else 1.0 / captures
    return rule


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
    phase, passband, thresholds, noise_budget, remainder_reference = (_rows(r / name) for name in SOURCES)
    template = json.loads(args.template.read_text())

    second, coupling = {}, {}
    for c, given in template["channels"].items():
        row = dict(given)
        n, m = noise_budget.get(int(c)), remainder_reference.get(int(c))
        if row["test"] == "noise" and n is not None:
            row["growth_per_power"] = n["s_meas"]["growth"] / n["s_meas"]["P_d_mK2"]
        elif row["test"] == "remainder" and m is not None:
            if int(c) in phase and m["N"] != phase[int(c)]["N"]:
                raise ValueError(f"channel {c}: remainder_reference.json has N = {m['N']}, phase_call.json "
                                 f"{phase[int(c)]['N']}")
            row["growth_per_power"] = m["growth_per_power"]
        if int(c) in phase:
            ph = phase[int(c)]
            if phase_call(ph["s"], ph["floor"]) != ph["call"]:
                raise ValueError(f"channel {c}: phase_call.json calls {ph['call']}, not the call of T_CALL")
            rule = coupling_rule(ph["N"], ph["call"], row["test"])
            row.update({k: v for k, v in rule.items() if k != "coupling"})
            coupling[c] = dict(rule, captures=ph["N"], temporal_factor=ph["s"], temporal_floor=ph["floor"],
                               **{"class": ph["call"]})
        second[c] = row
    complete = {int(c) for c, v in second.items()
                if all(v.get(k) is not None for k in fixed_word.SECOND_TEST_FIELDS[v["test"]])}
    channels = sorted(c for c in thresholds if c != CONTROL and c in phase and c in complete)

    mu0 = weight_nulls(channels)
    null, rc, limits = {}, {}, {}
    for c in channels:
        model = passband[c]["model"]
        rc[str(c)] = model["r_c"]
        null[str(c)] = mu0[c] * model["noise_gain_target"] / model["noise_gain_reference"]
        limits[str(c)] = thresholds[c]["power_limit"]

    provenance = dict(records="dissertation-proposal/data/assembly",
                      sha256={n: hashlib.sha256((r / n).read_bytes()).hexdigest() for n in SOURCES})
    files = {
        "coupling.json": dict(schema="pilotproxy-coupling-v2", provenance=provenance,
                              note="Coupling rule: noise-like call f_c = f_n = 1/N; mixed or coherent f_c = 1, f_n = 1/N, "
                                   "remainder f_s = 1 - 1/N. N and the call over all captures (coupling/phase_call.json).",
                              channels={str(c): coupling[str(c)] for c in channels}),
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
