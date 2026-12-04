"""The fixed operating word: tolerance, coupling and detector geometry, with no captures."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pilot_proxy import channel_table
from pilot_proxy.fixed_word import (
    Q16,
    WIDTH_FACTOR,
    WORST_SCALLOP,
    bin_excess,
    fixed_word,
    fixed_words,
    keep_probability,
    kept_shelf_bound,
    loosest_word,
    noise_flag_rate,
    second_test_shelf,
    tolerated_shelf,
    words_from_inputs,
)

PROJECT_INPUTS = Path(__file__).resolve().parents[2] / "projects/chime_atsc/fixed_word"

INPUTS = 2048
# C_s of the CHIME receiver profile: 10^(11.3/10) * 3051.7578125 / 6e6
SHELF_SCALE = 10 ** 1.13 * 3051.7578125 / 6.0e6
# channel 32 of the dissertation: checked power limit (mK^2) and pilot passband factor
LIMIT_32 = 4.124e-10
R_32 = 0.594
SCALE_32 = channel_table.power_scale(channel_table.load_table(), 32)
# a noise test that does not bind on channel 32: b = 0.797 (Table A.6), growth small
LOOSE = dict(test="noise", bias_at_limit=0.797, growth_per_power=1.0e6, noise_fraction=0.001)


def _word(**changes):
    given = dict(power_limit=LIMIT_32, power_scale=SCALE_32, coupling=0.011, pilot_passband=R_32, null_level=1.0,
                 shelf_scale=SHELF_SCALE, inputs=INPUTS, second_test=LOOSE)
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
    tight = dict(LOOSE, growth_per_power=1.0e10)
    capped = _word(second_test=tight)
    assert capped["binding_test"] == "noise" and capped["word_q16"] < steady["word_q16"]
    assert capped["steady_tolerated_shelf"] == pytest.approx(steady["tolerated_shelf"])
    assert capped["tolerated_shelf"] == pytest.approx(capped["second_tolerated_shelf"])


def test_noise_shelf_meets_its_allowance_exactly():
    x = second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32, **dict(LOOSE, growth_per_power=1.0e10))
    growth = 1.0e10 * LOOSE["noise_fraction"] * SCALE_32 * x**2
    assert growth == pytest.approx(math.sqrt(1 + 0.797**2) - 1)


def test_remainder_shelf_meets_its_loss_exactly():
    given = dict(test="remainder", bias_at_limit=0.639, growth_per_power=3.0e9, noise_fraction=0.002,
                 steady_fraction=0.003)
    x = second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32, **given)
    power = SCALE_32 * x**2
    growth = 3.0e9 * 0.002 * power
    steady_bias = 0.639 * 0.003 * power / LIMIT_32
    assert (1 + growth) ** 2 + steady_bias**2 == pytest.approx(1 + 0.639**2)
    # with no steady part the remainder reduces to the noise test
    alone = second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32, **dict(given, steady_fraction=0.0))
    noise = second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32,
                              **{k: v for k, v in given.items() if k != "steady_fraction"} | dict(test="noise"))
    assert alone == pytest.approx(noise)


@pytest.mark.parametrize("change", [dict(test="other"), dict(noise_fraction=2.0), dict(growth_per_power=0.0),
                                    dict(test="remainder")])
def test_invalid_second_tests_are_refused(change):
    with pytest.raises(ValueError):
        second_test_shelf(power_scale=SCALE_32, power_limit=LIMIT_32, **dict(LOOSE, **change))


def test_null_level_scales_the_word():
    # the bound acts on eta / null, so the word scales with the null to within the integer step
    assert _word(null_level=1.007)["word_q16"] == pytest.approx(1.007 * _word()["word_q16"], abs=2)


def test_noise_flag_rate_is_one_percent_near_the_model_quantile():
    # 128 independent bins of width 1/sqrt(2048): the 1% point of the peak is near 1.08
    assert noise_flag_rate(1.082, inputs=INPUTS, width_factor=1.0) == pytest.approx(0.01, rel=0.5)
    # widened by 1.25, the 1% point moves out by the same factor
    assert noise_flag_rate(1.1025, inputs=INPUTS) == pytest.approx(0.01, rel=0.5)


@pytest.mark.parametrize("change", [dict(coupling=1.5), dict(coupling=0.0), dict(pilot_passband=-1.0),
                                    dict(power_limit=float("nan")), dict(null_level=0.0),
                                    dict(budget_years=0.0), dict(width_factor=0.9)])
def test_invalid_inputs_are_refused(change):
    with pytest.raises(ValueError):
        _word(**change)


def test_every_channel_needs_its_own_coupling():
    given = dict(limits={32: LIMIT_32, 16: 1.756e-10}, power_scales={32: SCALE_32, 16: 36.1175},
                 pilot_passband={32: R_32, 16: 0.976}, null_level={32: 1.0, 16: 1.0}, shelf_scale=SHELF_SCALE,
                 inputs=INPUTS, second_test={32: LOOSE, 16: LOOSE})
    with pytest.raises(ValueError, match="channel 16 has no coupling"):
        fixed_words(coupling={32: 0.011}, **given)
    with pytest.raises(ValueError, match="channel 16 has no coupling"):
        fixed_words(coupling={32: 0.011, 16: None}, **given)
    table = fixed_words(coupling={32: 0.011, 16: 0.015}, **given)
    assert sorted(table["channels"]) == [16, 32]


def test_every_channel_needs_a_complete_second_test():
    given = dict(limits={32: LIMIT_32}, power_scales={32: SCALE_32}, coupling={32: 0.011}, pilot_passband={32: R_32},
                 null_level={32: 1.0}, shelf_scale=SHELF_SCALE, inputs=INPUTS)
    with pytest.raises(ValueError, match="channel 32 needs a second test"):
        fixed_words(second_test={}, **given)
    with pytest.raises(ValueError, match=r"channel 32 has no \['growth_per_power'\]"):
        fixed_words(second_test={32: dict(LOOSE, growth_per_power=None)}, **given)
    with pytest.raises(ValueError, match="steady_fraction"):
        fixed_words(second_test={32: dict(LOOSE, test="remainder")}, **given)


GEOMETRY = dict(pilot_passband=R_32, shelf_scale=SHELF_SCALE, inputs=INPUTS)


def _bound(word, tolerated, budget=10.0):
    return kept_shelf_bound(word, tolerated, null_level=1.0, budget_years=budget, **GEOMETRY)["bound"]


def test_loosest_word_is_the_largest_safe_word():
    word = _word()
    tolerated = word["tolerated_shelf"]
    assert word["kept_shelf_bound"] == _bound(word["word_q16"], tolerated) <= tolerated
    assert _bound(word["word_q16"] + 1, tolerated) > tolerated
    assert word["leakage_peak_shelf"] > word["reference_shelf"]
    assert word["kept_shelf_bound"] == pytest.approx(word["reference_shelf"] + 10 * word["leakage"], rel=1e-12)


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
        keep = keep_probability(np.array([word["tolerated_shelf"]]), eta_over_null=word["word_q16"] / Q16,
                                **GEOMETRY)[0]
        assert word["detection_probability_at_tolerated"] == pytest.approx(1 - keep)


def test_noise_widening_lowers_the_word():
    word = _word()
    assert word["width_factor"] == WIDTH_FACTOR == 1.25
    assert word["word_q16"] < _word(width_factor=1.0)["word_q16"]


@pytest.mark.parametrize("worst_case, words", [(False, {16: 71261, 19: 65864, 30: 65630, 32: 70498, 33: 65912}),
                                               (True, {16: 66440, 19: 65864, 32: 64696})])
def test_words_of_the_project_inputs_match_the_proposal(worst_case, words):
    # data/assembly/analytic/words.json of the dissertation proposal at 3f75ce7: "measured" and "worst_case"
    table = words_from_inputs(PROJECT_INPUTS, inputs=INPUTS, worst_case=worst_case)
    assert table["worst_case"] is worst_case
    assert {c: table["channels"][c]["word_q16"] for c in words} == words


def test_worst_case_takes_full_coupling_and_the_steady_test_alone():
    table = words_from_inputs(PROJECT_INPUTS, inputs=INPUTS, worst_case=True)["channels"]
    assert all(r["coupling"] == 1.0 and r["second_test"] is None and r["binding_test"] == "steady"
               and r["tolerated_over_limit"] == 1.0 for r in table.values())


def test_project_inputs_follow_the_coupling_rule():
    coupling = json.loads((PROJECT_INPUTS / "coupling.json").read_text())["channels"]
    second = json.loads((PROJECT_INPUTS / "second_test.json").read_text())["channels"]
    for c, k in coupling.items():
        n = k["captures"]
        assert k["coupling"] == (1.0 / n if k["class"] == "noise-like" else 1.0)
        assert second[c]["noise_fraction"] == k["noise_fraction"] == 1.0 / n
        if second[c]["test"] == "remainder":
            assert second[c]["steady_fraction"] == (1.0 - 1.0 / n if k["class"] != "noise-like" else 1.0 / n)
    # channel 19 is mixed with a noise test: f_c = 1 and f_n = 1/N
    assert coupling["19"]["class"] == "mixed" and second["19"]["test"] == "noise" and coupling["19"]["coupling"] == 1.0


def test_coupling_rule_of_the_inputs_builder():
    spec = importlib.util.spec_from_file_location("build_fixed_word_inputs_tested",
                                                  PROJECT_INPUTS.parents[2] / "tools/build_fixed_word_inputs.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert builder.coupling_rule(20, "noise-like", "noise") == dict(coupling=0.05, noise_fraction=0.05)
    assert builder.coupling_rule(20, "mixed", "noise") == dict(coupling=1.0, noise_fraction=0.05)
    assert builder.coupling_rule(20, "coherent", "remainder") == dict(coupling=1.0, noise_fraction=0.05,
                                                                      steady_fraction=0.95)
    with pytest.raises(ValueError):
        builder.coupling_rule(0, "mixed", "noise")
    with pytest.raises(ValueError):
        builder.coupling_rule(20, "unknown", "noise")


def _square(word, tolerated, budget=10.0):
    return kept_shelf_bound(word, tolerated, null_level=1.0, budget_years=budget, power=2, **GEOMETRY)["bound"]


def test_noise_test_word_bounds_the_mean_square_and_the_next_word_fails():
    word = _word(second_test=dict(LOOSE, growth_per_power=1.0e10))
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


def test_mean_square_sets_channels_16_and_29_at_their_mean_words():
    # dissertation proposal: 16 and 29 are set by the mean-square bound at the same integers as before
    table = words_from_inputs(PROJECT_INPUTS, inputs=INPUTS)["channels"]
    assert {c: (table[c]["word_q16"], table[c]["set_by"]) for c in (16, 29)} == {
        16: (71261, "mean square"), 29: (71592, "mean square")}
    assert all(r["kept_shelf_bound"] <= r["steady_tolerated_shelf"] for r in table.values())
    assert all(r["kept_mean_square_bound"] <= r["second_tolerated_shelf"] ** 2 for r in table.values())


def test_phase_call_threshold_of_the_inputs_builder():
    spec = importlib.util.spec_from_file_location("build_fixed_word_inputs_call",
                                                  PROJECT_INPUTS.parents[2] / "tools/build_fixed_word_inputs.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert builder.T_CALL == pytest.approx(1 / 0.886)
    floor = 0.886 / math.sqrt(23)  # unit phasors: noise-like up to s = 1/sqrt(N)
    assert builder.phase_call(1.128 * floor, floor) == "noise-like"  # channel 34
    assert builder.phase_call(1.153 * floor, floor) == "mixed"  # channel 15
    assert builder.phase_call(0.71, 0.2) == "coherent"
    coupling = json.loads((PROJECT_INPUTS / "coupling.json").read_text())["channels"]
    assert {c: coupling[c]["class"] for c in ("15", "20", "22", "34")} == {
        "15": "mixed", "20": "mixed", "22": "mixed", "34": "noise-like"}
