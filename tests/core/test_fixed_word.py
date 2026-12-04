"""The fixed operating word: tolerance, coupling and detector geometry, with no captures."""
import math
from pathlib import Path

import pytest

from pilot_proxy import channel_table
from pilot_proxy.fixed_word import (
    Q16,
    WIDTH_FACTOR,
    WORST_SCALLOP,
    _word_at,
    bin_excess,
    design_shelf,
    fixed_word,
    fixed_words,
    keep_probability,
    leakage,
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
    assert measured["word_q16"] == math.floor(measured["null_level"] * measured["eta_over_null"] * Q16)


def test_word_falls_as_coupling_rises():
    words = [_word(coupling=f)["word_q16"] for f in (0.005, 0.011, 0.05, 0.2, 1.0)]
    assert words == sorted(words, reverse=True) and len(set(words)) == len(words)


def test_margin_and_detection_probability_lower_the_word():
    base = _word()["word_q16"]
    assert _word(margin_db=1.0)["word_q16"] < base
    assert _word(detection_probability=0.99)["word_q16"] < base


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
    assert _word(null_level=1.007)["word_q16"] == math.floor(1.007 * _word()["eta_over_null"] * Q16)


def test_noise_flag_rate_is_one_percent_near_the_model_quantile():
    # 128 independent bins of width 1/sqrt(2048): the 1% point of the peak is near 1.08
    assert noise_flag_rate(1.082, inputs=INPUTS, width_factor=1.0) == pytest.approx(0.01, rel=0.5)
    # widened by 1.25, the 1% point moves out by the same factor
    assert noise_flag_rate(1.1025, inputs=INPUTS) == pytest.approx(0.01, rel=0.5)


@pytest.mark.parametrize("change", [dict(coupling=1.5), dict(coupling=0.0), dict(pilot_passband=-1.0),
                                    dict(power_limit=float("nan")), dict(detection_probability=0.3),
                                    dict(margin_db=-1.0), dict(null_level=0.0), dict(budget_years=0.0),
                                    dict(width_factor=0.9)])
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
WORD = dict(GEOMETRY, null_level=1.0, windows=128, scallop=WORST_SCALLOP, detection_probability=0.9,
            width_factor=WIDTH_FACTOR)


def _kept_bound(design, budget=10.0):
    word = _word_at(design, **WORD)[0]
    return design + budget * leakage(design, eta_over_null=word / Q16, **GEOMETRY)[0]


def test_design_shelf_is_the_root_of_the_leakage_bound():
    target = _word()["tolerated_shelf"]
    design = design_shelf(target, **WORD)
    assert design < target
    assert _kept_bound(design) <= target < _kept_bound(design * (1 + 1e-9))


def test_design_shelf_is_monotonic_in_the_target_and_the_budget():
    targets = [1e-5, 2e-5, 2.67e-5, 4e-5, 8e-5]
    designs = [design_shelf(x, **WORD) for x in targets]
    assert designs == sorted(designs) and all(d <= x for d, x in zip(designs, targets))
    budgets = [1.0, 3.0, 10.0, 30.0]
    designs = [design_shelf(2.67e-5, budget_years=b, **WORD) for b in budgets]
    assert designs == sorted(designs, reverse=True) and len(set(designs)) == len(designs)


def test_word_bounds_the_kept_shelf_at_the_tolerated_shelf():
    word = _word()
    assert word["design_shelf"] <= word["tolerated_shelf"]
    assert word["kept_shelf_bound"] == pytest.approx(word["tolerated_shelf"], rel=1e-9)
    assert word["kept_shelf_bound"] <= word["tolerated_shelf"] * (1 + 1e-12)
    assert word["leakage_peak_shelf"] > word["design_shelf"]
    # the word flags a pilot at the design shelf with probability 0.9, less the floor of the word
    keep = keep_probability([word["design_shelf"]], eta_over_null=word["word_q16"] / Q16, **GEOMETRY)[0]
    assert keep == pytest.approx(0.1, abs=1e-3) and keep <= 0.1
    # a longer budget admits a lower kept fraction, so the word sits lower
    assert _word(budget_years=20.0)["word_q16"] < word["word_q16"] < _word(budget_years=5.0)["word_q16"]


def test_noise_widening_lowers_the_word_and_scales_sigma():
    word = _word()
    assert word["width_factor"] == WIDTH_FACTOR == 1.25
    white = _word(width_factor=1.0)
    assert word["word_q16"] < white["word_q16"] and word["design_shelf"] < white["design_shelf"]
    # at its own design shelf the widened word sits z_0.9 * 1.25 sigma below the pilot's mean
    sigma = math.sqrt((1 + 2 * word["bin_excess"]) / INPUTS + math.pi / (4 * 128 * INPUTS))
    assert 1 + word["bin_excess"] - word["eta_over_null"] == pytest.approx(1.2815515655446004 * 1.25 * sigma)


@pytest.mark.parametrize("field, words", [("coupling", {16: 72165, 19: 76827, 32: 78253}),
                                          ("coupling_upper_84", {16: 71821, 19: 75772, 32: 75647})])
def test_words_of_the_project_inputs_match_the_proposal(field, words):
    # data/assembly/analytic/words.json of the dissertation proposal at b7622e1
    table = words_from_inputs(PROJECT_INPUTS, inputs=INPUTS, coupling_field=field)["channels"]
    assert {c: table[c]["word_q16"] for c in words} == words
