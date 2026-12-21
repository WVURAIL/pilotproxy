"""Write the inputs of ``pilotproxy fixed-words`` for CHIME.

    python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
        --out projects/chime_atsc/fixed_word

Every input is read from a hashed record of the dissertation proposal, or computed from the packaged receiver
profile and weights. All by channel:

  coupling.json       the phase call of coupling/phase_call.json (recomputed here: pass if s <= floor / 0.886
                      = 1/sqrt(N) for unit phasors, fail otherwise) with its capture count N, and the coupling
                      rule of pilotproxy.fixed_word: a channel that passes has f_c = ln(1/(1 - Phi(3)))/N_s and
                      f_n = 1/N_s, N_s = 365 daily phases of the survey; any other f_c = 1, f_n = 1/N_s and a
                      remainder f_s = 1 - 1/N_s.
  second_test.json    test, the criterion zeta and, on a remainder channel, bias_at_limit b from
                      analytic/inputs/second_test.json: zeta is the acceptance criterion of the power limits, at which
                      the test holds the distance error; b is the smallest magnitude of the finite bias at the limit
                      over the quadrature orders (4, 8), (8, 16) and (16, 32), at full precision;
                      growth_per_power G from analytic/inputs/second_test_direct.json, the growth per power at
                      which the closed form of the test returns the second shelf solved on the direct forecast;
                      f_n and f_s of the rule, which must be those of the direct solve.
  power_limits.json   power limit a_lim (model_thresholds.json): the searched limit or, if lower, the shared
                      tolerance of the channel's bins (shared_tolerance.json); checked against
                      analytic/inputs/power_limits.json
  pilot_passband.json r_c as the detector reads the pilot (pilot_passband.json "detector"): the tone gain of the
                      channelizer model times the response of the stored four-bit target weight at the pilot
                      line, less the pilot's leak into the reference, over the noise gain of the recorded control
                      spectrum
  null_level.json     mu_0 = 2 |w_t|^2 / (|w_lo|^2 + |w_up|^2) of the deployed weights, times the gain ratio of
                      noise_gain_ratio.json
  noise_gain_ratio.json  h_c (1 + eps_min): the model ratio h_c of the target to the reference noise gain
                      (pilot_passband.json "model") times the lowest bin null of the target band over its mean,
                      1 + eps_min, eps_b = 2 (127/128) Re[C_1 exp(2 pi i b/256)]/q of the channelizer model
                      (analytic/inputs/bin_null_model.json); the pilot's excess over the null is delta / (h_c (1 + eps_min))
  receiver.json       the receiver profile id, its SHA-256 and input count, and each channel's mu_0, which
                      bind-fixed-words compares with the bundle
  budget.json         the archive result of each word (analytic/archive.json): within budget, cost, kappa

A channel of --channels that cannot be filled is an error, with the reason. Before the join, every record must
give each channel once, by a plain integer id and without duplicate keys; the records joined by channel must hold
the same DTV channels; and a record that cites another of these inputs by SHA-256 must cite the file read here.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from pilotproxy import fixed_word
from pilotproxy.detector_contract import null_power_ratio_from_weight_norms, weight_term_norms_sq
from pilotproxy.paths import CONFIGS_DIR
from pilotproxy.runtime_bundle import export_runtime_weight_bundle

CONTROL = 37
DTV_CHANNELS = tuple(range(14, 37))
RECEIVER = CONFIGS_DIR / "receiver_profiles" / "chime_dtv_fengine.json"
CORE = CONFIGS_DIR / "detector_core" / "pilotproxy_cuda_local_reference_power_ratio.json"
TEMPLATE = Path(__file__).resolve().parents[1] / "projects" / "chime_atsc" / "second_test.template.json"
SOURCES = ("coupling/phase_call.json", "pilot_passband.json", "model_thresholds.json",
           "analytic/inputs/second_test_direct.json", "analytic/inputs/second_test.json", "analytic/archive.json",
           "analytic/inputs/power_limits.json", "analytic/inputs/bin_null_model.json")


def _read(path: Path):
    """Return a record, refusing a duplicate key, which json.loads would collapse to its last value."""
    return json.loads(path.read_text(), object_pairs_hook=fixed_word._unique_pairs)


def _rows(path: Path) -> dict[int, dict]:
    """Return a record's rows by channel, refusing a channel id that is not a plain integer or appears twice."""
    rows = _read(path)
    rows = rows["channels"] if isinstance(rows, dict) and "channels" in rows else rows
    pairs = list(rows.items()) if isinstance(rows, dict) else [(r["channel"], r) for r in rows]
    out = {}
    for key, row in pairs:
        if type(key) is int:
            channel = key
        elif isinstance(key, str) and key.isdigit() and key == str(int(key)):
            channel = int(key)
        else:
            raise ValueError(f"{path}: channel id {key!r} is not a plain integer")
        if channel in out:
            raise ValueError(f"{path}: channel {channel} appears twice")
        out[channel] = row
    return out


def check_identities(records: Path) -> None:
    """Refuse records that cite another input of SOURCES at other contents than the file read here."""
    actual = {n: hashlib.sha256((records / n).read_bytes()).hexdigest() for n in SOURCES}
    for name in SOURCES:
        given = _read(records / name)
        if not isinstance(given, dict):
            continue
        provenance = given.get("provenance")
        for cited in (given.get("sources"), given.get("input_sha256"),
                      provenance.get("sha256") if isinstance(provenance, dict) else None):
            for path, digest in (cited.items() if isinstance(cited, dict) else ()):
                other = path.removeprefix("dissertation/").removeprefix("data/assembly/")
                if other in actual and digest != actual[other]:
                    raise ValueError(f"{name} was made from another {other} (SHA-256 {str(digest)[:12]}, the file "
                                     f"read is {actual[other][:12]})")


def weight_nulls(channels: list[int]) -> tuple[dict[int, float], dict[str, str]]:
    """Return mu_0 of the deployed CHIME weights of each channel and the receiver of an exported bundle."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "bundle"
        export_runtime_weight_bundle(receiver_profile_path=RECEIVER, detector_core_profile_path=CORE,
                                     physical_channels=channels,
                                     weight_coordinate_system="post_nyquist_zone_normalization", output_dir=out)
        bank = (out / "weights.bin").read_bytes()
        profiles = json.loads((out / "pilot_profiles.json").read_text())
        manifest = json.loads((out / "weights.manifest.json").read_text())
        nulls = {}
        for row in profiles["profiles"]:
            offset, size = int(row["weight_bank_offset_bytes"]), int(row["weight_bank_nbytes"])
            weights = np.frombuffer(bank[offset:offset + size], dtype=np.int8).reshape(3, -1)
            target, lower, upper = weight_term_norms_sq(weights)
            nulls[int(row["physical_channel"])] = null_power_ratio_from_weight_norms(target, lower + upper)
            if abs(nulls[int(row["physical_channel"])] - row["null_power_ratio"]) > 1e-12:
                raise ValueError(f"channel {row['physical_channel']}: mu_0 differs from the bundle's null_power_ratio")
    return nulls, dict(receiver_profile_id=profiles["receiver_profile_id"],
                       receiver_profile_sha256=manifest["receiver_profile_hash"])


def build(records: Path, template: dict, channels: tuple[int, ...] = DTV_CHANNELS) -> dict[str, dict]:
    """Return the input files, refusing any channel of `channels` that cannot be filled."""
    check_identities(records)
    rows = {name: _rows(records / name) for name in SOURCES}
    phase, passband, thresholds, direct, record_second, results, analytic_limits, bin_null = rows.values()
    # every input joined by channel holds the same DTV channels (the control aside, which some hold)
    held = {name: sorted(set(r) - {CONTROL}) for name, r in rows.items() if name != "analytic/archive.json"}
    if len({tuple(v) for v in held.values()}) > 1:
        raise ValueError(f"the inputs hold different channels: {held}")
    archive = _read(records / "analytic/archive.json")
    second, coupling, dropped = {}, {}, {}
    for c in channels:
        if c == CONTROL:
            continue
        missing = [name for name, rows in (("phase_call", phase), ("model_thresholds", thresholds),
                                           ("pilot_passband", passband), ("second_test", record_second))
                   if c not in rows]
        if missing:
            dropped[c] = f"not in {missing}"
            continue
        given, ph = record_second[c], phase[c]
        test = given["test"]
        row = dict(test=test, criterion=given["criterion"])
        if test == "remainder":
            row["bias_at_limit"] = given["bias_at_limit"]
        if c not in direct:
            dropped[c] = "no direct second test"
            continue
        d = direct[c]
        if (d["test"], d.get("criterion"), d.get("bias_at_limit")) != (test, row["criterion"], row.get("bias_at_limit")):
            raise ValueError(f"channel {c}: second_test_direct.json is for {d['test']} with zeta = {d.get('criterion')} "
                             f"and b = {d.get('bias_at_limit')}, not {test} with zeta = {row['criterion']} and "
                             f"b = {row.get('bias_at_limit')}")
        row["growth_per_power"] = d["growth_per_power"]
        call = fixed_word.phase_call(ph["s"], ph["floor"])
        if call != ph["call"]:
            raise ValueError(f"channel {c}: phase_call.json calls {ph['call']}, the rule (T_CALL) calls {call}")
        if thresholds[c]["power_limit"] != analytic_limits[c]:
            raise ValueError(f"channel {c}: model_thresholds.json and analytic/inputs/power_limits.json differ")
        rule = fixed_word.coupling_rule(call, test)
        row.update({k: v for k, v in rule.items() if k != "coupling"})
        if (d["noise_fraction"], d["steady_fraction"]) != (row["noise_fraction"], row.get("steady_fraction")):
            raise ValueError(f"channel {c}: second_test_direct.json is not at the fractions of the coupling rule")
        coupling[c] = dict(rule, captures=ph["N"], temporal_factor=ph["s"], temporal_floor=ph["floor"],
                           survey_phases=fixed_word.SURVEY_PHASES, coupling_level=fixed_word.COUPLING_LEVEL,
                           **{"class": call})
        second[c] = row
    if dropped:
        raise ValueError(f"channels that cannot be filled: {dropped}")
    built = sorted(coupling)
    fixed_word.check_coupling_rule(coupling, second)

    mu0, receiver = weight_nulls(built)
    profile = json.loads(RECEIVER.read_text())
    null, rc, limits, gains = {}, {}, {}, {}
    for c in built:
        model = passband[c]["model"]
        if "detector" not in passband[c]:
            raise ValueError(f"channel {c}: pilot_passband.json has no detector r_c (a record older than "
                             f"pilot-passband-v2)")
        rc[str(c)] = passband[c]["detector"]["r_c"]
        # the lowest bin null of the band: h_c (1 + eps_min)
        gains[str(c)] = model["noise_gain_target"] / model["noise_gain_reference"] * (1 + bin_null[c]["delta_min"])
        null[str(c)] = mu0[c] * gains[str(c)]
        limits[str(c)] = thresholds[c]["power_limit"]
    budget = {str(c): dict(word_q16=results[c]["words"]["measured"], within_budget=results[c]["archive"]["within_budget"],
                           cost_years=results[c]["archive"]["cost_years"], kappa=results[c]["archive"]["kappa"])
              for c in built if c in results}

    provenance = dict(records="dissertation-proposal/data/assembly",
                      sha256={n: hashlib.sha256((records / n).read_bytes()).hexdigest() for n in SOURCES})
    schemas = fixed_word.INPUT_SCHEMAS
    return {
        "coupling.json": dict(schema=schemas["coupling.json"], provenance=provenance,
                              note="Coupling rule: a channel that passes the phase call has f_c = "
                                   "ln(1/(1 - level))/N_s and f_n = 1/N_s; any other f_c = 1, f_n = 1/N_s and a remainder "
                                   "f_s = 1 - 1/N_s. The call and N (captures) from coupling/phase_call.json.",
                              channels={str(c): coupling[c] for c in built}),
        "second_test.json": dict(schema=schemas["second_test.json"], note=template["note"], provenance=provenance,
                                 channels={str(c): second[c] for c in built}),
        "power_limits.json": dict(schema=schemas["power_limits.json"], note="power limit a_lim in mK^2, the searched limit "
                                  "or the shared tolerance if lower (model_thresholds.json)", provenance=provenance, channels=limits),
        "pilot_passband.json": dict(schema=schemas["pilot_passband.json"],
                                    note="r_c as the detector reads the pilot (pilot_passband.json detector.r_c): "
                                         "the tone gain of the channelizer model times the response of the stored "
                                         "four-bit target weight at the pilot line, less the pilot's leak into the "
                                         "reference, over the noise gain of the recorded control spectrum",
                                    provenance=provenance, channels=rc),
        "null_level.json": dict(schema=schemas["null_level.json"],
                                note="mu_0 of the deployed weights times the gain ratio of noise_gain_ratio.json, "
                                     "h_c (1 + eps_min): the null of the lowest-null fine bin of the band",
                                provenance=provenance,
                                channels=null),
        "noise_gain_ratio.json": dict(schema=schemas["noise_gain_ratio.json"],
                                      note="h_c (1 + eps_min): the model noise gain at the target over that at the "
                                           "references (pilot_passband.json model) times the lowest bin null of the "
                                           "target band over its mean (analytic/inputs/bin_null_model.json); the "
                                           "pilot's excess over the null is delta/(h_c (1 + eps_min))",
                                      provenance=provenance, channels=gains),
        "receiver.json": dict(schema=schemas["receiver.json"], **receiver,
                              num_input_streams=int(profile["input_streams"]["num_input_streams"]),
                              note="mu_0 (null_power_ratio) of the deployed weights; bind-fixed-words compares it, "
                                   "the profile id and SHA-256 with the bundle",
                              channels={str(c): dict(null_power_ratio=mu0[c]) for c in built}),
        "budget.json": dict(schema=schemas["budget.json"], budget_years=archive["budget_years"],
                            note="archive result of each word (analytic/archive.json); it applies to that word only",
                            provenance=provenance, channels=budget),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="data/assembly of the dissertation proposal")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--template", type=Path, default=TEMPLATE)
    ap.add_argument("--channel", type=int, action="append", default=None,
                    help="Channel to fill (repeat); default every DTV channel, 14 to 36.")
    args = ap.parse_args(argv)
    files = build(args.records, json.loads(args.template.read_text()),
                  tuple(args.channel) if args.channel else DTV_CHANNELS)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        (args.out / name).write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    return files


if __name__ == "__main__":
    main()
