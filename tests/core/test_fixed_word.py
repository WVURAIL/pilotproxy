"""The fixed operating word: tolerance, coupling and detector geometry, with no captures."""
import importlib.util
import copy
import json
import math
from statistics import NormalDist
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

import pilotproxy.fixed_word as fixed_word_module
from pilotproxy import channel_table
from pilotproxy.fine_decision import fine_keep_v3
from pilotproxy.fixed_word import (
    BUDGET_YEARS,
    INPUT_FILES,
    Q16,
    REFERENCE_BINS,
    SHELF_CAP,
    T_CALL,
    WIDTH_FACTOR,
    WORST_SCALLOP,
    bin_excess,
    certify_word,
    COUPLING_LEVEL,
    SURVEY_PHASES,
    allowance,
    coupling_rule,
    fixed_word,
    fixed_words,
    keep_probability,
    kept_shelf_bound,
    loosest_word,
    noise_flag_rate,
    phase_call,
    second_test_shelf,
    steady_coupling,
    table_digest,
    tolerated_shelf,
    words_from_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
PROJECT_INPUTS = ROOT / "projects/chime_atsc/fixed_word"

INPUTS = 2048
# C_s of the CHIME receiver profile: 10^(11.3/10) * 3051.7578125 / 6e6
SHELF_SCALE = 10 ** 1.13 * 3051.7578125 / 6.0e6
# channel 32 of the dissertation: checked power limit (mK^2) and pilot passband factor
LIMIT_32 = 4.124e-10
R_32 = 0.594
SCALE_32 = channel_table.power_scale(channel_table.load_table(), 32)
# a noise test that does not bind on channel 32: the criterion of record zeta = 1, growth small
LOOSE = dict(test="noise", criterion=1.0, growth_per_power=1.0e6, noise_fraction=0.001)


def _word(**changes):
    # 0.011 is an example coupling, not a record
    given = dict(power_limit=LIMIT_32, power_scale=SCALE_32, coupling=0.011, pilot_passband=R_32, null_level=1.0,
                 noise_gain_ratio=1.0, shelf_scale=SHELF_SCALE, inputs=INPUTS, second_test=LOOSE)
    given.update(changes)
    return fixed_word(**given)


def test_shelf_limit_of_channel_32():
    # the dissertation's shelf limit of channel 32 is -55.57 dB
    x = tolerated_shelf(power_limit=LIMIT_32, power_scale=SCALE_32, coupling=1.0)
    assert 10 * math.log10(x) == pytest.approx(-55.57, abs=0.01)


def test_coupling_raises_the_tolerated_shelf_by_its_root():
    full = tolerated_shelf(power_limit=LIMIT_32, power_scale=SCALE_32, coupling=1.0)
    measured = tolerated_shelf(power_limit=LIMIT_32, power_scale=SCALE_32, coupling=0.011)
    assert measured / full == pytest.approx(1 / math.sqrt(0.011))
    # the dissertation tolerates 9.6 shelf limits on channel 32
    assert measured / full == pytest.approx(9.6, rel=0.02)


def test_bin_excess_agrees_with_the_detection_benchmark():
    # channel 32 crosses 90% detection at -49.83 dB on the sky with the pilot on a bin (scallop 1), where the
    # all-bin peak needs 1.64 dB more than the ideal known-bin excess of 0.0826
    delta = bin_excess(10 ** -4.983, pilot_passband=R_32, shelf_scale=SHELF_SCALE, scallop=1.0)
    assert 10 * math.log10(delta / (0.0826 * 10 ** 0.164)) == pytest.approx(0.0, abs=0.3)


def test_worst_scallop_is_the_padded_half_bin_loss():
    assert 10 * math.log10(WORST_SCALLOP) == pytest.approx(-0.91, abs=0.01)


def test_word_at_full_coupling_sits_inside_the_noise():
    full = _word(coupling=1.0)
    assert full["noise_flag_rate"] > 0.99
    assert full["tolerated_over_limit"] == pytest.approx(1.0)


def test_word_at_measured_coupling_clears_the_noise():
    measured = _word()
    assert measured["noise_flag_rate"] < 1e-6
    assert 1.1 < measured["eta"] < 1.3
    assert measured["eta"] == measured["word_q16"] / Q16
    assert measured["eta_over_null"] == measured["word_q16"] / (measured["null_level"] * Q16)


def test_word_falls_as_coupling_rises():
    words = [_word(coupling=f)["word_q16"] for f in (0.005, 0.011, 0.05, 0.2, 1.0)]
    assert words == sorted(words, reverse=True) and len(set(words)) == len(words)


def test_noise_test_binds_when_it_tolerates_less():
    steady = _word()
    assert steady["binding_test"] == "steady" and steady["second_test"] == "noise"
    tight = dict(LOOSE, growth_per_power=2.0e10)
    capped = _word(second_test=tight)
    assert capped["binding_test"] == "noise" and capped["word_q16"] < steady["word_q16"]
    assert capped["steady_tolerated_shelf"] == pytest.approx(steady["tolerated_shelf"])
    assert capped["tolerated_shelf"] == pytest.approx(capped["second_tolerated_shelf"])


def test_noise_shelf_meets_its_allowance_exactly():
    x = second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32, **dict(LOOSE, growth_per_power=2.0e10))
    growth = 2.0e10 * LOOSE["noise_fraction"] * SCALE_32 * x**2
    assert growth == pytest.approx(math.sqrt(2) - 1)
    # the allowance is that of the criterion, the same on every channel
    assert allowance(0.5) == pytest.approx(math.sqrt(1.25) - 1)


def test_remainder_shelf_meets_its_loss_exactly():
    given = dict(test="remainder", criterion=1.0, bias_at_limit=0.639, growth_per_power=3.0e9, noise_fraction=0.002,
                 steady_fraction=0.003)
    x = second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32, **given)
    power = SCALE_32 * x**2
    growth = 3.0e9 * 0.002 * power
    steady_bias = 0.639 * 0.003 * power / LIMIT_32
    assert (1 + growth) ** 2 + steady_bias**2 == pytest.approx(1 + 1.0**2)
    # with no steady part the remainder reduces to the noise test
    alone = second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32, **dict(given, steady_fraction=0.0))
    noise = second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32,
                              **{k: v for k, v in given.items() if k not in ("steady_fraction", "bias_at_limit")}
                              | dict(test="noise"))
    assert alone == pytest.approx(noise)


@pytest.mark.parametrize("change", [dict(test="other"), dict(noise_fraction=2.0), dict(growth_per_power=0.0),
                                    dict(test="remainder"), dict(test="remainder", steady_fraction=0.5),
                                    dict(criterion=0.0)])
def test_invalid_second_tests_are_refused(change):
    with pytest.raises(ValueError):
        second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32, **dict(LOOSE, **change))


def test_null_level_scales_the_word():
    # the bound acts on eta / null, so the word scales with the null to within the integer step
    assert _word(null_level=1.007)["word_q16"] == pytest.approx(1.007 * _word()["word_q16"], abs=2)


def test_the_pilot_excess_is_relative_to_the_null():
    # the ratio has the mean mu_0 (h_c + delta): over the null mu_0 h_c the excess is delta / h_c, so a gain ratio
    # h_c acts as the shelf scaled by 1 / h_c
    s = np.linspace(1e-6, 4e-5, 50)
    geometry = dict(eta_over_null=1.2, pilot_passband=R_32, shelf_scale=SHELF_SCALE, inputs=INPUTS)
    for h in (0.996, 1.004):
        assert np.allclose(keep_probability(s, noise_gain_ratio=h, **geometry),
                           keep_probability(s / h, noise_gain_ratio=1.0, **geometry), rtol=1e-13, atol=0)


def test_the_reference_term_scales_with_the_square_of_the_mean():
    from pilotproxy.fixed_word import ratio_sigma
    for r in (0.0, 0.133, 0.5):
        assert ratio_sigma(r, inputs=INPUTS) ** 2 == pytest.approx(
            (1 + 2 * r) / INPUTS + math.pi * (1 + r) ** 2 / (4 * 128 * INPUTS), rel=1e-14)


def test_noise_flag_rate_is_one_percent_near_the_model_quantile():
    # 128 independent bins of width 1/sqrt(2048): the 1% point of the peak is near 1.08
    assert noise_flag_rate(1.082, inputs=INPUTS, width_factor=1.0) == pytest.approx(0.01, rel=0.5)
    # widened by WIDTH_FACTOR, the 1% point moves out by the same factor
    assert noise_flag_rate(1 + 0.082 * WIDTH_FACTOR, inputs=INPUTS) == pytest.approx(0.01, rel=0.5)


@pytest.mark.parametrize("change", [dict(coupling=1.5), dict(coupling=0.0), dict(pilot_passband=-1.0),
                                    dict(power_limit=float("nan")), dict(null_level=0.0),
                                    dict(budget_years=0.0), dict(width_factor=0.9), dict(noise_gain_ratio=0.0),
                                    dict(noise_gain_ratio=1.3)])
def test_invalid_inputs_are_refused(change):
    with pytest.raises(ValueError):
        _word(**change)


def test_every_channel_needs_its_own_coupling():
    given = dict(limits={32: LIMIT_32, 16: 1.756e-10}, power_scales={32: SCALE_32, 16: 36.1175},
                 pilot_passband={32: R_32, 16: 0.976}, null_level={32: 1.0, 16: 1.0},
                 noise_gain_ratio={32: 1.0, 16: 1.0}, shelf_scale=SHELF_SCALE,
                 inputs=INPUTS, second_test={32: LOOSE, 16: LOOSE})
    with pytest.raises(ValueError, match="channel 16 has no coupling"):
        fixed_words(coupling={32: 0.011}, **given)
    with pytest.raises(ValueError, match="channel 16 has no coupling"):
        fixed_words(coupling={32: 0.011, 16: None}, **given)
    table = fixed_words(coupling={32: 0.011, 16: 0.015}, **given)
    assert sorted(table["channels"]) == [16, 32]


def test_every_channel_needs_a_complete_second_test():
    given = dict(limits={32: LIMIT_32}, power_scales={32: SCALE_32}, coupling={32: 0.011}, pilot_passband={32: R_32},
                 null_level={32: 1.0}, noise_gain_ratio={32: 1.0}, shelf_scale=SHELF_SCALE, inputs=INPUTS)
    with pytest.raises(ValueError, match="channel 32 needs a second test"):
        fixed_words(second_test={}, **given)
    with pytest.raises(ValueError, match=r"channel 32 has no \['growth_per_power'\]"):
        fixed_words(second_test={32: dict(LOOSE, growth_per_power=None)}, **given)
    with pytest.raises(ValueError, match="steady_fraction"):
        fixed_words(second_test={32: dict(LOOSE, test="remainder")}, **given)


GEOMETRY = dict(pilot_passband=R_32, noise_gain_ratio=1.0, shelf_scale=SHELF_SCALE, inputs=INPUTS)


def _bound(word, tolerated, budget=BUDGET_YEARS):
    return kept_shelf_bound(word, tolerated, null_level=1.0, budget_years=budget, **GEOMETRY)["bound"]


def test_loosest_word_is_the_largest_safe_word():
    word = _word()
    tolerated = word["tolerated_shelf"]
    assert word["kept_shelf_bound"] == _bound(word["word_q16"], tolerated) <= tolerated
    assert _bound(word["word_q16"] + 1, tolerated) > tolerated
    assert word["leakage_peak_shelf"] > word["reference_shelf"]
    assert word["kept_shelf_bound"] == pytest.approx(word["reference_shelf"] + BUDGET_YEARS * word["leakage"], rel=1e-12)


def test_kept_shelf_bound_rises_with_the_word():
    tolerated = _word()["tolerated_shelf"]
    bounds = [_bound(u, tolerated) for u in range(77000, 80001, 500)]
    assert bounds == sorted(bounds) and len(set(bounds)) == len(bounds)


def test_word_falls_as_the_budget_rises():
    tolerated = _word()["tolerated_shelf"]
    words = [loosest_word(tolerated, null_level=1.0, budget_years=b, **GEOMETRY) for b in (2.0, 5.0, 10.0, 20.0)]
    assert words == sorted(words, reverse=True) and len(set(words)) == len(words)


def test_detection_at_the_tolerated_shelf_is_an_outcome_near_one_less_one_over_the_budget():
    # the term s = x_tol of the bound forces P_keep(x_tol) <= 1/B: nothing chooses it
    for budget in (5.0, 10.0):
        word = _word(budget_years=budget)
        assert word["detection_probability_at_tolerated"] == pytest.approx(1 - 1 / budget, abs=2e-3)


def test_noise_widening_lowers_the_word():
    word = _word()
    assert word["width_factor"] == WIDTH_FACTOR == 1.15
    assert word["word_q16"] < _word(width_factor=1.0)["word_q16"]


@pytest.mark.parametrize("worst_case, words", [(False, {14: 83349, 16: 82627, 21: 77162, 23: 76026, 25: 75483, 29: 75723, 32: 64524}),
                                               (True, {14: 66773, 16: 66515, 32: 64524})])
def test_regression_pins_of_the_project_words(worst_case, words):
    # a regression pin, not an independent check: the proposal's scripts/analytic_words.py copies this code.
    # Its data/assembly/analytic/words.json ("measured", "worst_case") holds the same words.
    table = words_from_inputs(PROJECT_INPUTS, inputs=INPUTS, worst_case=worst_case)
    assert table["worst_case"] is worst_case
    assert {c: table["channels"][c]["word_q16"] for c in words} == words


@pytest.mark.parametrize("name, worst_case", [("words.json", False), ("words_worst_case.json", True)])
def test_committed_tables_are_the_words_of_the_committed_inputs(name, worst_case):
    committed = json.loads((PROJECT_INPUTS / name).read_text())
    again = json.loads(json.dumps(words_from_inputs(PROJECT_INPUTS, inputs=INPUTS, worst_case=worst_case)))
    if sys.version_info[:2] == (3, 12):
        assert committed == again  # bit for bit on the Python the full suite runs on
    else:
        # noise_flag_rate is 1 - Phi(z)^128, a difference that carries the rounding of the C library's error
        # function 128 times over. Another Python moves it by about 1e-14 (three values under 3.14), and the
        # digest with it. Every other field, the words included, is the same
        a, b = copy.deepcopy(committed), copy.deepcopy(again)
        for table in (a, b):
            table.pop("table_sha256")
        for c in a["channels"]:
            assert abs(a["channels"][c].pop("noise_flag_rate") - b["channels"][c].pop("noise_flag_rate")) < 1e-12, c
        assert a == b
    assert committed["table_sha256"] == table_digest(committed)
    for file in INPUT_FILES:
        assert committed["input_sha256"][file] == __import__("hashlib").sha256(
            (PROJECT_INPUTS / file).read_bytes()).hexdigest()
    assert committed["input_sha256"]["tolerance_table.json"] == channel_table.packaged_table_sha256()


def test_doc_word_table_matches_the_committed_words():
    words = json.loads((PROJECT_INPUTS / "words.json").read_text())["channels"]
    worst = json.loads((PROJECT_INPUTS / "words_worst_case.json").read_text())["channels"]
    rows = [line.split("|")[1:-1] for line in (ROOT / "docs/FIXED_WORD.md").read_text().splitlines()
            if line.startswith("| ") and line.split("|")[1].strip().isdigit()]
    table = {r[0].strip(): r for r in rows if len(r) > 10}
    assert sorted(table, key=int) == sorted(words, key=int)
    for c, r in table.items():
        assert int(r[10]) == words[c]["word_q16"] and int(r[12]) == worst[c]["word_q16"]
        assert r[9].strip() == words[c]["set_by"]


def test_worst_case_is_never_looser_than_the_table_of_record():
    record = json.loads((PROJECT_INPUTS / "words.json").read_text())["channels"]
    worst = json.loads((PROJECT_INPUTS / "words_worst_case.json").read_text())["channels"]
    assert all(worst[c]["word_q16"] <= record[c]["word_q16"] for c in record)


def test_worst_case_takes_full_coupling_and_keeps_the_second_test():
    table = words_from_inputs(PROJECT_INPUTS, inputs=INPUTS, worst_case=True)["channels"]
    assert all(r["coupling"] == 1.0 and r["second_test"] is not None and r["steady_tolerated_shelf"] == r["shelf_limit"]
               and r["within_budget"] is None for r in table.values())


def _inputs(tmp_path, edit, name):
    copy = tmp_path / "inputs"
    shutil.copytree(PROJECT_INPUTS, copy)
    path = copy / name
    text = path.read_text()
    path.write_text(edit(text) if callable(edit) else text)
    return copy


def _json_edit(update):
    def edit(text):
        given = json.loads(text)
        update(given)
        return json.dumps(given)
    return edit


def _c(n):
    return lambda g: g["channels"][str(n)]


@pytest.mark.parametrize("name, edit, message", [
    ("coupling.json", _json_edit(lambda g: _c(32)(g).update(coupling=0.0108)), "the rule gives"),
    ("coupling.json", _json_edit(lambda g: g.update(schema="pilotproxy-coupling-v1")), "is not a pilotproxy-coupling-v3"),
    ("second_test.json", _json_edit(lambda g: g.update(schema="other")), "is not a pilotproxy-second-test-v5"),
    ("coupling.json", _json_edit(lambda g: _c(14)(g).update({"class": "fail"})), "the rule calls"),
    ("coupling.json", _json_edit(lambda g: _c(32)(g).update(survey_phases=300)), "not the policy values"),
    ("coupling.json", _json_edit(lambda g: _c(14)(g).update(coupling_level=0.99)), "not the policy values"),
    ("second_test.json", _json_edit(lambda g: _c(32)(g).update(noise_fraction=1e-4)), "the rule gives"),
    ("second_test.json", _json_edit(lambda g: _c(14)(g).update(test="remainder", steady_fraction=0.5)),
     "pass and takes the noise test"),
    ("second_test.json", _json_edit(lambda g: _c(15)(g).update(test="noise")), "fail and takes the remainder test"),
    ("second_test.json", _json_edit(lambda g: _c(32)(g).update(criterion=50)), "outside \\(0, 1\\]"),
    ("second_test.json", _json_edit(lambda g: _c(15)(g).update(bias_at_limit=50)), "outside \\(0, 1\\]"),
    ("second_test.json", _json_edit(lambda g: _c(32)(g).pop("criterion")), r"has no \['criterion'\]"),
    ("pilot_passband.json", _json_edit(lambda g: g["channels"].update({"32": 3.0})), "not a passband factor"),
    ("null_level.json", _json_edit(lambda g: g["channels"].update({"32": 1.3})), "null_level is not mu_0 times"),
    ("noise_gain_ratio.json", _json_edit(lambda g: g["channels"].update({"32": 1.01})), "null_level is not mu_0 times"),
    ("noise_gain_ratio.json", _json_edit(lambda g: g["channels"].pop("32")), "no noise_gain_ratio"),
    ("second_test.json", _json_edit(lambda g: g.update(schema="pilotproxy-second-test-v4")),
     "is not a pilotproxy-second-test-v5"),
    ("coupling.json", lambda text: text.replace('"32": {', '"032": {"coupling": 0.001}, "32": {', 1),
     "plain channel number"),
    ("coupling.json", lambda text: text.replace('"32": {', '"32": {"coupling": 0.001}, "32": {', 1), "duplicate keys"),
    ("receiver.json", _json_edit(lambda g: g.update(num_input_streams=1024)), "more than the 1024 input streams"),
])
def test_fixed_words_refuses_inputs_that_break_the_rule_or_the_schema(tmp_path, name, edit, message):
    with pytest.raises(ValueError, match=message):
        words_from_inputs(_inputs(tmp_path, edit, name), inputs=INPUTS)


@pytest.mark.parametrize("inputs", [2048.5, True, 0, 4096])
def test_fixed_words_refuses_an_input_count_that_is_not_a_whole_count_of_the_receiver(inputs):
    with pytest.raises(ValueError):
        words_from_inputs(PROJECT_INPUTS, inputs=inputs)


def test_a_channel_missing_from_the_channel_table_is_named():
    with pytest.raises(ValueError, match="channel 99 is not in the channel table"):
        channel_table.power_scale(channel_table.load_table(), 99)


def test_a_refusal_names_its_channel():
    with pytest.raises(ValueError, match="channel 32: power_limit must be finite"):
        fixed_words(limits={32: float("nan")}, power_scales={32: SCALE_32}, coupling={32: 0.011},
                    pilot_passband={32: R_32}, null_level={32: 1.0}, noise_gain_ratio={32: 1.0}, shelf_scale=SHELF_SCALE,
                    inputs=INPUTS,
                    second_test={32: LOOSE})


def test_steady_coupling_is_the_level_quantile_over_the_survey_phases():
    assert (SURVEY_PHASES, COUPLING_LEVEL) == (365, NormalDist().cdf(3.0)) and COUPLING_LEVEL == pytest.approx(0.99865, abs=1e-5)
    assert steady_coupling() == pytest.approx(-math.log(1 - COUPLING_LEVEL) / 365, rel=1e-15) == pytest.approx(0.0181033595, rel=1e-8)
    # the power of the mean of N random unit phasors is close to exponential with mean 1/N
    rng = np.random.default_rng(5)
    power = np.abs(np.exp(2j * np.pi * rng.random((20000, 365))).mean(axis=1)) ** 2
    assert np.quantile(power, COUPLING_LEVEL) <= steady_coupling() * 1.1
    for args in ((0.999, 0), (0.999, 365.0), (1.0, 365)):
        with pytest.raises(ValueError):
            steady_coupling(*args)


def test_coupling_rule():
    f_c = steady_coupling()
    assert coupling_rule("pass", "noise") == dict(coupling=f_c, noise_fraction=1 / 365)
    assert coupling_rule("fail", "remainder") == dict(coupling=1.0, noise_fraction=1 / 365,
                                                      steady_fraction=1 - 1 / 365)
    assert coupling_rule("pass", "noise", phases=20, level=0.5) == dict(coupling=math.log(2) / 20,
                                                                        noise_fraction=0.05)
    for args in (("mixed", "noise"), ("noise-like", "noise"), ("fail", "other")):
        with pytest.raises(ValueError):
            coupling_rule(*args)


def _square(word, tolerated, budget=BUDGET_YEARS):
    return kept_shelf_bound(word, tolerated, null_level=1.0, budget_years=budget, power=2, **GEOMETRY)["bound"]


def test_noise_test_word_bounds_the_mean_square_and_the_next_word_fails():
    word = _word(second_test=dict(LOOSE, growth_per_power=2.0e10))
    steady, second = word["steady_tolerated_shelf"], word["second_tolerated_shelf"]
    assert word["binding_test"] == "noise" and second < steady
    u = word["word_q16"]
    assert _bound(u, steady) <= steady and _square(u, second) <= second**2
    assert word["kept_mean_square_bound"] == _square(u, second)
    assert word["rms_bound_over_second"] == pytest.approx(math.sqrt(_square(u, second)) / second) and \
        word["rms_bound_over_second"] <= 1
    mean_fails, square_fails = _bound(u + 1, steady) > steady, _square(u + 1, second) > second**2
    assert mean_fails or square_fails
    assert word["set_by"] == ("mean" if mean_fails else "mean square")


def test_steady_only_words_have_no_mean_square_bound():
    word = _word(coupling=1.0, second_test=None)
    assert word["set_by"] == "mean" and word["kept_mean_square_bound"] is None
    assert word["second_tolerated_shelf"] is None


def test_kept_shelf_bound_refuses_other_powers():
    with pytest.raises(ValueError, match="power"):
        kept_shelf_bound(78000, 2.67e-5, null_level=1.0, power=3, **GEOMETRY)


def test_the_steady_test_binds_and_the_mean_bound_sets_every_project_word():
    # with the second test at the criterion zeta = 1 the steady shelf is the smaller on every channel, the remainder
    # channels 24, 30 and 35 included, and the mean bound stops the next word
    table = words_from_inputs(PROJECT_INPUTS, inputs=INPUTS)["channels"]
    assert all(r["binding_test"] == "steady" and r["set_by"] == "mean" for r in table.values())
    assert {c: table[c]["word_q16"] for c in (24, 30, 35)} == {24: 65218, 30: 65738, 35: 64376}


def test_phase_call_threshold():
    assert T_CALL == pytest.approx(1 / 0.886)
    floor = 0.886 / math.sqrt(23)  # unit phasors: a pass up to s = 1/sqrt(N)
    assert phase_call(1.128 * floor, floor) == "pass"
    assert phase_call(1.153 * floor, floor) == "fail"
    assert phase_call(0.71, 0.2) == "fail"


def _builder():
    spec = importlib.util.spec_from_file_location("build_fixed_word_inputs_tested",
                                                  ROOT / "tools/build_fixed_word_inputs.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


def _records(tmp_path, **edits):
    """Write a minimal record set for channel 32, as the proposal's data/assembly holds it."""
    r = tmp_path / "records"
    files = {
        "coupling/phase_call.json": dict(channels={"32": dict(N=21, s=0.18, floor=0.886 / math.sqrt(21), call="pass")}),
        "pilot_passband.json": dict(channels=[dict(channel=32, detector=dict(r_c=0.6),
                                                   model=dict(r_c=0.62, noise_gain_target=1.0,
                                                              noise_gain_reference=1.0))]),
        "model_thresholds.json": dict(channels=[dict(channel=32, power_limit=4.1e-10)]),
        "analytic/inputs/second_test_direct.json": dict(channels=[dict(
            channel=32, test="noise", criterion=1.0, bias_at_limit=None, noise_fraction=1 / 365, steady_fraction=None,
            growth_per_power=1e9)]),
        "analytic/inputs/second_test.json": dict(channels={"32": dict(test="noise", criterion=1.0)}),
        "analytic/archive.json": dict(budget_years=5.0, channels=[]),
        "analytic/inputs/power_limits.json": {"32": 4.1e-10},
        "analytic/inputs/bin_null_model.json": dict(channels={"32": dict(delta_min=-0.004)}),
    }
    for name, value in files.items():
        if name in edits:
            edits[name](value)
        (r / name).parent.mkdir(parents=True, exist_ok=True)
        (r / name).write_text(json.dumps(value))
    return r


TEMPLATE = dict(note="")


def test_builder_refuses_a_call_that_is_not_the_rules(tmp_path):
    # s = 0.18 is within 1/sqrt(N) = 0.218, so a pass; recorded as a fail it is refused
    edit = {"coupling/phase_call.json": lambda v: v["channels"]["32"].update(call="fail")}
    with pytest.raises(ValueError, match="channel 32: phase_call.json calls fail"):
        _builder().build(_records(tmp_path, **edit), TEMPLATE, (32,))


def test_builder_names_the_channels_it_cannot_fill(tmp_path):
    with pytest.raises(ValueError, match=r"channels that cannot be filled: \{31: \"not in \['phase_call'"):
        _builder().build(_records(tmp_path / "a"), TEMPLATE, (31, 32))
    edit = {"analytic/inputs/second_test_direct.json": lambda v: v["channels"].clear()}
    with pytest.raises(ValueError, match="the inputs hold different channels"):
        _builder().build(_records(tmp_path / "b", **edit), TEMPLATE, (32,))


@pytest.mark.parametrize("name, edit, message", [
    # a duplicated row: the join kept the last one
    ("model_thresholds.json", lambda v: v["channels"].insert(0, dict(channel=32, power_limit=9e-10)), "appears twice"),
    ("pilot_passband.json", lambda v: v["channels"].append(dict(v["channels"][0])), "appears twice"),
    ("analytic/archive.json", lambda v: v["channels"].extend([dict(channel=32), dict(channel=32)]), "appears twice"),
    ("model_thresholds.json", lambda v: v["channels"][0].update(channel="032"), "not a plain integer"),
    ("model_thresholds.json", lambda v: v["channels"][0].update(channel=32.0), "not a plain integer"),
    # an extra channel in one input only
    ("analytic/inputs/bin_null_model.json", lambda v: v["channels"].update({"31": dict(delta_min=0.0)}),
     "hold different channels"),
    # a record made from another second test or phase call than the one read
    ("analytic/inputs/second_test_direct.json",
     lambda v: v.update(sources={"data/assembly/analytic/inputs/second_test.json": "0" * 64}),
     "second_test_direct.json was made from another analytic/inputs/second_test.json"),
    ("analytic/inputs/second_test.json",
     lambda v: v.update(provenance=dict(sha256={"coupling/phase_call.json": "0" * 64})),
     "made from another coupling/phase_call.json"),
])
def test_builder_refuses_inputs_that_do_not_join_one_to_one(tmp_path, name, edit, message):
    with pytest.raises(ValueError, match=message):
        _builder().build(_records(tmp_path, **{name: edit}), TEMPLATE, (32,))


def test_builder_refuses_a_duplicate_key_in_a_record(tmp_path):
    records = _records(tmp_path)
    path = records / "analytic/inputs/power_limits.json"
    path.write_text('{"32": 9e-10, "32": 4.1e-10}')
    with pytest.raises(ValueError, match="duplicate keys"):
        _builder().build(records, TEMPLATE, (32,))


def test_builder_takes_the_passband_factor_as_the_detector_reads_the_pilot(tmp_path):
    # detector.r_c: the stored four-bit weight, the pilot's leak into the reference and the recorded noise gain;
    # model.r_c is the channelizer model alone, and a record without the detector's value is refused
    built = _builder().build(_records(tmp_path / "a"), TEMPLATE, (32,))
    assert built["pilot_passband.json"]["channels"] == {"32": 0.6}
    edit = {"pilot_passband.json": lambda v: v["channels"][0].pop("detector")}
    with pytest.raises(ValueError, match="channel 32: pilot_passband.json has no detector r_c"):
        _builder().build(_records(tmp_path / "b", **edit), TEMPLATE, (32,))


def test_builder_accepts_a_record_that_cites_the_inputs_read(tmp_path):
    records = _records(tmp_path)
    digest = __import__("hashlib").sha256((records / "analytic/inputs/second_test.json").read_bytes()).hexdigest()
    path = records / "analytic/inputs/second_test_direct.json"
    given = json.loads(path.read_text())
    given["sources"] = {"data/assembly/analytic/inputs/second_test.json": digest, "data/assembly/other.json": "0" * 64}
    path.write_text(json.dumps(given))
    assert sorted(_builder().build(records, TEMPLATE, (32,))) == sorted(INPUT_FILES)


@pytest.mark.parametrize("order", [0, 1])
def test_a_channel_table_with_a_repeated_channel_is_refused_in_either_order(order):
    table = channel_table.load_table()
    row = next(r for r in table["channels"] if r["channel"] == 32)
    other = json.loads(json.dumps(row))
    other["normalization"]["power_scale"] *= 2
    rows = [r for r in table["channels"] if r["channel"] != 32] + ([row, other] if order else [other, row])
    with pytest.raises(ValueError, match="channel 32 appears 2 times"):
        channel_table.power_scale(dict(table, channels=rows), 32)


def test_builder_refuses_a_direct_solve_at_other_inputs(tmp_path):
    builder = _builder()
    edit = {"analytic/inputs/second_test_direct.json": lambda v: v["channels"][0].update(criterion=0.5)}
    with pytest.raises(ValueError, match="second_test_direct.json is for noise with zeta = 0.5"):
        builder.build(_records(tmp_path / "a", **edit), TEMPLATE, (32,))
    edit = {"analytic/inputs/second_test_direct.json": lambda v: v["channels"][0].update(noise_fraction=1 / 300)}
    with pytest.raises(ValueError, match="not at the fractions of the coupling rule"):
        builder.build(_records(tmp_path / "b", **edit), TEMPLATE, (32,))


def test_a_wider_real_width_up_to_the_widening_never_loosens_a_word():
    # every committed word at w = WIDTH_FACTOR is at or below the word at any smaller width
    words = json.loads((PROJECT_INPUTS / "words.json").read_text())
    for c, r in words["channels"].items():
        for w in (1.0, 1.07, 1.1):
            looser = loosest_word(r["steady_tolerated_shelf"], second=r["second_tolerated_shelf"],
                                  null_level=r["null_level"], pilot_passband=r["pilot_passband"],
                                  noise_gain_ratio=r["noise_gain_ratio"], shelf_scale=words["shelf_scale"],
                                  inputs=INPUTS, width_factor=w)
            assert r["word_q16"] <= looser, (c, w)


@pytest.mark.parametrize("channel", ["14", "29", "30"])
def test_kept_mean_and_mean_square_stay_within_their_shelves_for_every_two_shelf_population(channel):
    # independent of kept_shelf_bound: frames at two shelves s0 <= s1 in any proportion q, kept with the modeled
    # probability; every population that keeps at least 1/B of its frames has a kept mean within x_s and a kept
    # mean square within x_2^2
    words = json.loads((PROJECT_INPUTS / "words.json").read_text())
    r = words["channels"][channel]
    xs, x2 = r["steady_tolerated_shelf"], r["second_tolerated_shelf"]
    s = np.linspace(0, 1.6 * max(xs, x2), 301)
    p = keep_probability(s, eta_over_null=r["eta_over_null"], pilot_passband=r["pilot_passband"],
                         noise_gain_ratio=r["noise_gain_ratio"], shelf_scale=words["shelf_scale"], inputs=INPUTS)
    upper = s[:, None] >= s[None, :]
    for q in np.linspace(0.005, 1, 80):
        kappa = q * p[:, None] + (1 - q) * p[None, :]
        ok = upper & (kappa >= 1 / BUDGET_YEARS)
        with np.errstate(divide="ignore", invalid="ignore"):       # cells that keep nothing are not in `ok`
            mean = (q * s[:, None] * p[:, None] + (1 - q) * s[None, :] * p[None, :]) / kappa
            square = (q * s[:, None] ** 2 * p[:, None] + (1 - q) * s[None, :] ** 2 * p[None, :]) / kappa
        assert mean[ok].max() <= xs and square[ok].max() <= x2**2


def test_fine_keep_v3_keeps_at_the_word_and_flags_above_it():
    word = json.loads((PROJECT_INPUTS / "words.json").read_text())["channels"]["14"]["word_q16"]
    # kept when n_peak * 2^16 <= word * d_rho: a larger word is looser
    assert fine_keep_v3(word, Q16, word) == 1 and fine_keep_v3(word + 1, Q16, word) == 0
    assert fine_keep_v3(10**12, 10**12 * Q16 // word, word) == 0
    assert fine_keep_v3(1, 0, word) is None  # d_rho = 0 has no decision; Kotekan masks it


def test_simulated_frames_at_the_tolerated_shelf_are_kept_less_than_the_bound_allows():
    # 2048 white inputs, the pilot midway between padded bins, decided with fine_keep_v3 at channel 14's word
    words = json.loads((PROJECT_INPUTS / "words.json").read_text())
    r = words["channels"]["14"]
    word = round(r["eta_over_null"] * Q16)  # the simulated null level is 1
    rng = np.random.default_rng(20261205)
    windows, frames = 128, 120
    tone = np.fft.fft(np.exp(2j * np.pi * 40.25 * np.arange(windows) / windows), n=2 * windows)
    excess = bin_excess(r["steady_tolerated_shelf"], pilot_passband=r["pilot_passband"],
                        shelf_scale=words["shelf_scale"], scallop=1.0)
    kept = {"noise": 0, "shelf": 0}
    for _ in range(frames):
        z = (rng.standard_normal((INPUTS, windows)) + 1j * rng.standard_normal((INPUTS, windows))) * math.sqrt(0.5)
        spectrum = np.fft.fft(z, n=2 * windows, axis=1)
        d_rho = np.sort(windows * rng.gamma(2 * INPUTS, 1.0, size=windows))[63]
        for name, amplitude in (("noise", 0.0), ("shelf", math.sqrt(excess / windows))):
            n_peak = (2.0 * (np.abs(spectrum + amplitude * tone) ** 2).sum(axis=0)).max()
            kept[name] += fine_keep_v3(int(n_peak * 1000), int(d_rho * 1000), word)
    # the bound allows 1/B = 0.1 at the tolerated shelf; noise-only frames are mostly kept
    assert kept["shelf"] / frames <= 1 / BUDGET_YEARS
    assert kept["noise"] / frames > 0.5


def _decimal_shelf(test, *, power_scale, power_limit, criterion, growth_per_power, noise_fraction,
                   bias_at_limit=None, steady_fraction=None):
    """second_test_shelf at 60 digits, in the direct forms."""
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 60
        z, g = Decimal(criterion), Decimal(growth_per_power) * Decimal(noise_fraction)
        if test == "noise":
            return float(((((1 + z * z).sqrt() - 1) / (g * Decimal(power_scale)))).sqrt())
        k = g * g + (Decimal(bias_at_limit) * Decimal(steady_fraction) / Decimal(power_limit)) ** 2
        return float((((-g + (g * g + k * z * z).sqrt()) / k) / Decimal(power_scale)).sqrt())


@pytest.mark.parametrize("criterion", [1e-8, 1e-5, 0.009, 0.011, 0.5, 1.0])
@pytest.mark.parametrize("test", ["noise", "remainder"])
def test_second_test_shelf_has_no_cancellation_at_a_small_criterion(test, criterion):
    # PP-46: at 1e-8 the direct form sqrt(1 + zeta^2) - 1 rounds to zero, and so would the shelf
    given = dict(power_scale=SCALE_32, power_limit=LIMIT_32, criterion=criterion, growth_per_power=1.0e8,
                 noise_fraction=1 / 365,
                 **({"bias_at_limit": 0.639, "steady_fraction": 1 - 1 / 365} if test == "remainder" else {}))
    shelf = second_test_shelf(test=test, **given)
    assert shelf > 0
    assert shelf == pytest.approx(_decimal_shelf(test, **given), rel=1e-11)


@pytest.mark.parametrize("edit, message", [
    # the string "false" approved channel 18 at 12.8 years through bool()
    (lambda g: _c(18)(g).update(within_budget="false"), "within_budget must be true or false"),
    (lambda g: _c(14)(g).update(cost_years=float("nan")), "must be finite and positive"),
    (lambda g: _c(14)(g).update(cost_years=-1.0), "must be finite and positive"),
    (lambda g: _c(18)(g).update(within_budget=True), "does not follow"),
    (lambda g: _c(14)(g).update(cost_years=None), "no cost_years at kappa"),
    (lambda g: _c(15)(g).update(cost_years=3.0), "at a kappa above 0"),
    (lambda g: _c(14)(g).update(kappa=1.5), "kept fraction"),
])
def test_fixed_words_refuses_an_archive_result_that_is_not_strict(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        words_from_inputs(_inputs(tmp_path, _json_edit(edit), "budget.json"), inputs=INPUTS)


def test_archive_cost_is_dropped_when_the_growth_it_was_computed_at_changed(tmp_path):
    record = json.loads((PROJECT_INPUTS / "words.json").read_text())["channels"]["21"]
    # the stored cost is (1 + g)^2 / kappa at the stored inputs, to the last bit
    assert record["within_budget"] is True and record["cost_years"] is not None
    doubled = _inputs(tmp_path, _json_edit(lambda g: _c(21)(g).update(
        growth_per_power=2 * _c(21)(g)["growth_per_power"])), "second_test.json")
    row = words_from_inputs(doubled, inputs=INPUTS)["channels"][21]
    assert row["word_q16"] == record["word_q16"]  # the same word: integer equality alone would keep the old cost
    assert row["within_budget"] is None and row["cost_years"] is None


def _row_geometry(table, row):
    return dict(null_level=row["null_level"], pilot_passband=row["pilot_passband"],
                noise_gain_ratio=row["noise_gain_ratio"], shelf_scale=table["shelf_scale"], inputs=table["inputs"])


@pytest.mark.parametrize("name", ["words.json", "words_worst_case.json"])
def test_every_stored_word_is_certified_up_to_the_shelf_cap_and_its_successor_fails_the_grid_bound(name):
    # PP-22: the sampled bound can understate the continuous one; the certificate refines each stationary point,
    # counts a frame below the threshold shelf as kept, covers the shelves from its grid to the cap, and must still
    # hold at every stored word. The grid picks the word, so its successor fails the grid bound (the refined
    # certificate may accept it)
    table = json.loads((PROJECT_INPUTS / name).read_text())
    for c, row in table["channels"].items():
        given = _row_geometry(table, row)
        shelves = [(row["steady_tolerated_shelf"], 1)]
        if row["second_tolerated_shelf"] is not None:
            shelves.append((row["second_tolerated_shelf"], 2))
        assert all(certify_word(row["word_q16"], x, power=n, successor=False, **given)["bound"] <= x**n
                   for x, n in shelves), c
        assert any(kept_shelf_bound(row["word_q16"] + 1, x, power=n, **given)["bound"] > x**n for x, n in shelves), c


@pytest.mark.parametrize("name", ["words.json", "words_worst_case.json"])
def test_refined_reference_shelf_never_raises_the_certificate(monkeypatch, name):
    # any reference shelf gives a valid bound; the grid's own candidates stay among those evaluated, so refining
    # them can only lower the bound, of the word and of its successor
    table = json.loads((PROJECT_INPUTS / name).read_text())
    rows = list(table["channels"].values())
    pairs = [(row, x, n) for row in rows for x, n in ((row["steady_tolerated_shelf"], 1),
                                                       (row["second_tolerated_shelf"], 2)) if x is not None]
    refined = [certify_word(row["word_q16"], x, power=n, **_row_geometry(table, row)) for row, x, n in pairs]
    monkeypatch.setattr(fixed_word_module, "REF_FINE_REACH", 0.0)
    coarse = [certify_word(row["word_q16"], x, power=n, **_row_geometry(table, row)) for row, x, n in pairs]
    assert all(f["bound"] <= g["bound"] and f["successor_bound"] <= g["successor_bound"]
               for f, g in zip(refined, coarse))
    # and it does tighten, on most of them
    assert sum(f["bound"] < g["bound"] for f, g in zip(refined, coarse)) > len(pairs) // 2


def test_certificate_holds_over_a_dense_shelf_grid():
    # at the certificate's reference shelf the leakage on a grid 100 times finer than the word search's stays
    # within the certified bound: the continuous maximum, not the sampled one, is certified
    table = json.loads((PROJECT_INPUTS / "words.json").read_text())
    row = table["channels"]["14"]
    given = _row_geometry(table, row)
    tolerated = row["steady_tolerated_shelf"]
    cert = certify_word(row["word_q16"], tolerated, successor=False, **given)
    ref = cert["reference_shelf"]
    geometry = {k: given[k] for k in ("pilot_passband", "noise_gain_ratio", "shelf_scale", "inputs")}
    shelves = np.linspace(ref, 1.2 * tolerated, 2_000_001)
    keep = keep_probability(shelves, eta_over_null=row["word_q16"] / (row["null_level"] * 65536), **geometry)
    dense = ref + row["budget_years"] * float(np.max((shelves - ref) * keep))
    assert dense <= cert["bound"] <= tolerated


def _clauses(table):
    return [(c, row, x, n) for c, row in table["channels"].items()
            for x, n in ((row["steady_tolerated_shelf"], 1), (row["second_tolerated_shelf"], 2)) if x is not None]


def _argument(shelves, row, table):
    """The argument of Phi in P_keep at each shelf."""
    excess, sigma = fixed_word_module._shelf_sigma(
        shelves, pilot_passband=row["pilot_passband"], noise_gain_ratio=row["noise_gain_ratio"],
        shelf_scale=table["shelf_scale"], inputs=table["inputs"], windows=128, scallop=WORST_SCALLOP,
        width_factor=row["width_factor"])
    return (row["word_q16"] / (row["null_level"] * Q16) - 1 - excess) / sigma


def test_keep_bound_falls_with_the_shelf_to_a_floor_above_zero():
    # the argument of Phi falls with the shelf everywhere and tends to -sqrt(4 R N_in / pi) / w, so P_keep never
    # reaches zero and (s^n - x_ref^n) P_keep has no maximum over all shelves
    table = json.loads((PROJECT_INPUTS / "words.json").read_text())
    floor = -math.sqrt(4 * REFERENCE_BINS * table["inputs"] / math.pi) / WIDTH_FACTOR
    assert floor == pytest.approx(-502.374, abs=1e-3)
    for c, row in table["channels"].items():
        z = _argument(np.geomspace(1e-9, 1e7, 3201), row, table)     # to a thousand times the cap
        assert np.all(np.diff(z) < 0), c
        assert floor < _argument(1e12, row, table) < floor + 1e-3, c
        assert floor < _argument(SHELF_CAP, row, table) < floor + 10, c


@pytest.mark.parametrize("name", ["words.json", "words_worst_case.json"])
def test_certificate_covers_the_shelves_between_its_grid_and_the_cap(name):
    # between the end of the grid and the cap, P_keep is at most its value at the end of the grid, so the leakage
    # there is at most cap^n times it: below 1e-100 of the allowed moment on every stored word
    from scipy.special import log_ndtr
    table = json.loads((PROJECT_INPUTS / name).read_text())
    for c, row, x, n in _clauses(table):
        given = _row_geometry(table, row)
        slope = 128 * WORST_SCALLOP * row["pilot_passband"] / table["shelf_scale"] / row["noise_gain_ratio"]
        one = WIDTH_FACTOR * fixed_word_module.ratio_sigma(slope * x, inputs=table["inputs"]) / slope
        end = x + fixed_word_module.REACH_SIGMA * one - fixed_word_module.GRID_SIGMA * one   # at or below the last grid shelf
        log10_tail = float(log_ndtr(_argument(end, row, table))) / math.log(10) + n * math.log10(SHELF_CAP / x)
        assert log10_tail < -100, (c, n)
        # and a dense set of shelves from the reference to the cap stays within the certified bound
        cert = certify_word(row["word_q16"], x, power=n, successor=False, **given)
        ref = cert["reference_shelf"]
        shelves = np.geomspace(ref, SHELF_CAP, 200_001)
        geometry = {k: given[k] for k in ("pilot_passband", "noise_gain_ratio", "shelf_scale", "inputs")}
        keep = keep_probability(shelves, eta_over_null=row["word_q16"] / (row["null_level"] * Q16), **geometry)
        threshold = (row["word_q16"] / (row["null_level"] * Q16) - 1) / slope
        keep = np.where(shelves < threshold, 1.0, keep)
        dense = ref**n + row["budget_years"] * float(np.max((shelves**n - ref**n) * keep))
        assert dense <= cert["bound"] <= x**n, (c, n)


def test_no_bound_holds_without_a_shelf_cap():
    # with the cap raised without limit the tail term exceeds the allowed moment: the certificate is a statement
    # about shelves up to the cap, not about every shelf
    table = json.loads((PROJECT_INPUTS / "words.json").read_text())
    row = table["channels"]["14"]
    given = _row_geometry(table, row)
    x = row["steady_tolerated_shelf"]
    at_cap = certify_word(row["word_q16"], x, successor=False, **given)
    assert at_cap == certify_word(row["word_q16"], x, successor=False, shelf_cap=SHELF_CAP, **given)
    assert at_cap["bound"] <= x < certify_word(row["word_q16"], x, successor=False, shelf_cap=1e150, **given)["bound"]
    with pytest.raises(ValueError, match="shelf_cap"):
        certify_word(row["word_q16"], x, successor=False, shelf_cap=x, **given)


def test_certificate_admits_a_few_words_above_the_grid_s_word_on_five_channels():
    # the grid proposes the word and the certificate, which refines the reference shelf, is the tighter of the
    # two. docs/FIXED_WORD.md states these counts
    table = json.loads((PROJECT_INPUTS / "words.json").read_text())
    above = {}
    for c, row in table["channels"].items():
        given = _row_geometry(table, row)
        shelves = [(x, n) for x, n in ((row["steady_tolerated_shelf"], 1), (row["second_tolerated_shelf"], 2))
                   if x is not None]

        def certified(u):
            return all(certify_word(u, x, power=n, successor=False, **given)["bound"] <= x**n for x, n in shelves)

        k = 0
        while certified(row["word_q16"] + k + 1):
            k += 1
        if k:
            above[int(c)] = k
    assert above == {21: 1, 22: 1, 32: 3, 33: 1, 35: 2}


def test_fixed_words_refuses_a_word_the_certificate_rejects(monkeypatch):
    # a steady-only tolerance just above the one at which a word meets the sampled bound: the grid passes it by
    # 5e-7, and the certificate on the grid's reference shelves alone (no refinement) rejects it by 1.3e-6, so
    # fixed_words raises rather than search for another word. The case was found by search at these inputs, a
    # fixed set for channel 14's power scale and not the project's
    monkeypatch.setattr(fixed_word_module, "REF_FINE_REACH", 0.0)
    table = json.loads((PROJECT_INPUTS / "words.json").read_text())
    row = dict(pilot_passband=1.0020045975972856, null_level=1.0011399126251785,
               noise_gain_ratio=0.9990864543001347)
    scale = channel_table.power_scale(channel_table.load_table(), 14)
    limit = 1.893449776500219e-05 ** 2 * scale
    with pytest.raises(ValueError, match=r"channel 14: word 82685 fails the certificate of the steady \(mean\) "
                                         r"test, 1\.0000013\d+ of the allowed moment"):
        fixed_words(limits={14: limit}, power_scales={14: scale}, coupling={14: 1.0},
                    pilot_passband={14: row["pilot_passband"]}, null_level={14: row["null_level"]},
                    noise_gain_ratio={14: row["noise_gain_ratio"]}, shelf_scale=table["shelf_scale"], inputs=INPUTS,
                    second_test=None)
