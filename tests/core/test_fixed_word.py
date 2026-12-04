"""The fixed operating word: tolerance, coupling and detector geometry, with no captures."""
import math

import pytest

from pilot_proxy.characterization import threshold_rule
from pilot_proxy.fixed_word import (
    Q16,
    WORST_SCALLOP,
    bin_excess,
    fixed_word,
    fixed_words,
    noise_flag_rate,
    tolerated_shelf,
)

INPUTS = 2048
# C_s of the CHIME receiver profile: 10^(11.3/10) * 3051.7578125 / 6e6
SHELF_SCALE = 10 ** 1.13 * 3051.7578125 / 6.0e6
# channel 32 of the dissertation: checked power limit (mK^2) and pilot passband factor
LIMIT_32 = 4.124e-10
R_32 = 0.594
SCALE_32 = threshold_rule.power_scale(threshold_rule.load_table(), 32)


def _word(**changes):
    given = dict(power_limit=LIMIT_32, power_scale=SCALE_32, coupling=0.011, pilot_passband=R_32, null_level=1.0,
                 shelf_scale=SHELF_SCALE, inputs=INPUTS)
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


def test_noise_cap_binds_when_it_is_the_smaller():
    steady = _word()
    assert steady["binding_test"] == "steady"
    capped = _word(shelf_cap=0.5 * steady["tolerated_shelf"])
    assert capped["binding_test"] == "noise" and capped["word_q16"] < steady["word_q16"]
    assert capped["steady_tolerated_shelf"] == pytest.approx(steady["tolerated_shelf"])
    loose = _word(shelf_cap=2.0 * steady["tolerated_shelf"])
    assert loose["binding_test"] == "steady" and loose["word_q16"] == steady["word_q16"]


def test_null_level_scales_the_word():
    assert _word(null_level=1.007)["word_q16"] == math.floor(1.007 * _word()["eta_over_null"] * Q16)


def test_noise_flag_rate_is_one_percent_near_the_model_quantile():
    # 128 independent bins of width 1/sqrt(2048): the 1% point of the peak is near 1.08
    assert noise_flag_rate(1.082, inputs=INPUTS) == pytest.approx(0.01, rel=0.5)


@pytest.mark.parametrize("change", [dict(coupling=1.5), dict(coupling=0.0), dict(pilot_passband=-1.0),
                                    dict(power_limit=float("nan")), dict(detection_probability=0.3),
                                    dict(margin_db=-1.0), dict(null_level=0.0)])
def test_invalid_inputs_are_refused(change):
    with pytest.raises(ValueError):
        _word(**change)


def test_every_channel_needs_its_own_coupling():
    given = dict(limits={32: LIMIT_32, 16: 1.756e-10}, power_scales={32: SCALE_32, 16: 36.1175},
                 pilot_passband={32: R_32, 16: 0.976}, null_level={32: 1.0, 16: 1.0}, shelf_scale=SHELF_SCALE,
                 inputs=INPUTS)
    with pytest.raises(ValueError, match="channel 16 has no coupling"):
        fixed_words(coupling={32: 0.011}, **given)
    with pytest.raises(ValueError, match="channel 16 has no coupling"):
        fixed_words(coupling={32: 0.011, 16: None}, **given)
    table = fixed_words(coupling={32: 0.011, 16: 0.015}, **given)
    assert sorted(table["channels"]) == [16, 32]
