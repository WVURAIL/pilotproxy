"""The acceptance test at a fixed word, and the kept fraction against the word."""
import numpy as np
import pytest

from pilot_proxy.characterization import fixed_word_outcome as o
from pilot_proxy.characterization import threshold_rule as t
from pilot_proxy.power_limit_word import limit_test


def frames(seed=3, n=4000, events=120, time=True):
    rng = np.random.default_rng(seed)
    event = rng.integers(0, events, n)
    counts = np.bincount(event, minlength=events)
    required = rng.integers(60000, 140000, n).astype(np.uint64)
    # frames that need a higher word carry more pilot
    excess = 2e-4 * (required.astype(float) / 65536 - 0.9) + rng.normal(0, 1e-3, n)
    return t.ChannelFrames(channel=32, required=required, weight=1.0 / (events * counts[event]),
                           supported=np.ones(n, dtype=bool), event=event, excess=excess,
                           time=np.arange(n, dtype=float) if time else None)


GIVEN = dict(shelf=t.SHELF, power_scale=53.634, power_limit=4.124e-10, tone_passband=0.594, coupling=0.011)


def test_outcome_matches_the_limit_test_at_the_same_word():
    f = frames()
    sweep = t.sweep(f, shelf=t.SHELF)
    selected = limit_test(sweep, **{("pilot_passband" if k == "tone_passband" else k): v for k, v in GIVEN.items()})
    assert selected["outcome"] == "useful"
    at = o.outcome_at_word(f, selected["word"], **GIVEN)
    assert at["outcome"] == "within limit"
    assert at["kappa"] == pytest.approx(selected["kappa"])
    assert at["upper_power_over_limit"] == pytest.approx(selected["ratio"])
    assert at["x"] == pytest.approx(selected["x"])


def test_word_between_two_scores_keeps_the_frames_of_the_lower():
    f = frames()
    words = np.unique(f.required)
    lower, upper = int(words[100]), int(words[101])
    if upper - lower > 1:
        assert o.outcome_at_word(f, upper - 1, **GIVEN)["kept_frames"] == o.outcome_at_word(f, lower, **GIVEN)["kept_frames"]
    assert o.outcome_at_word(f, upper, **GIVEN)["kept_frames"] > o.outcome_at_word(f, lower, **GIVEN)["kept_frames"]


def test_word_below_every_score_keeps_nothing():
    at = o.outcome_at_word(frames(), 1000, **GIVEN)
    assert at["outcome"] == "no frame kept" and at["kappa"] == 0.0


def test_upper_power_scales_with_the_coupling():
    f = frames()
    word = int(np.quantile(f.required, 0.6))
    measured = o.outcome_at_word(f, word, **GIVEN)
    full = o.outcome_at_word(f, word, **dict(GIVEN, coupling=1.0))
    assert full["upper_power_over_limit"] == pytest.approx(measured["upper_power_over_limit"] / 0.011)
    assert full["kappa"] == measured["kappa"]
    tight = o.outcome_at_word(f, word, **dict(GIVEN, power_limit=GIVEN["power_limit"] * measured["upper_power_over_limit"] / 2))
    assert measured["outcome"] == "within limit" and tight["outcome"] == "over limit"


def test_too_few_captures_is_reported_as_such():
    at = o.outcome_at_word(frames(), int(np.quantile(frames().required, 0.6)), min_captures=10_000, **GIVEN)
    assert at["outcome"] == "fewer than 10000 captures kept"


def test_restrict_reads_a_span_of_time():
    f = frames()
    late = o.restrict(f, start=3000)
    assert len(late.required) == 1000 and late.time.min() == 3000
    assert o.restrict(f) is f
    with pytest.raises(ValueError, match="no frame lies in the span"):
        o.restrict(f, start=1e9)
    with pytest.raises(ValueError, match="no time"):
        o.restrict(frames(time=False), start=0)


def test_kept_curve_rises_to_one():
    curve = o.kept_curve(frames())
    assert np.all(np.diff(curve["kappa"]) > 0) and curve["kappa"][-1] == pytest.approx(1.0)
    assert np.all(np.diff(curve["word"].astype(np.int64)) > 0)
    assert np.allclose(curve["eta"], curve["word"] / 65536)


@pytest.mark.parametrize("change", [dict(coupling=2.0), dict(tone_passband=0.0), dict(power_limit=float("inf"))])
def test_invalid_inputs_are_refused(change):
    with pytest.raises(ValueError):
        o.outcome_at_word(frames(), 90000, **dict(GIVEN, **change))


NOISE = dict(test="noise", bias_at_limit=0.797, growth_per_power=2.0e7, noise_fraction=0.01)


def test_second_test_ratio_is_growth_over_allowance():
    at = o.second_test_at(2.0e-5, power_scale=53.634, power_limit=4.124e-10, **NOISE)
    growth = 2.0e7 * 0.01 * 53.634 * 4e-10
    assert at["growth"] == pytest.approx(growth)
    assert at["second_ratio"] == pytest.approx(growth / (np.sqrt(1 + 0.797**2) - 1))
    assert at["second_passes"] == (at["second_ratio"] <= 1)


def test_remainder_ratio_reduces_to_the_noise_loss_without_a_steady_part():
    rem = o.second_test_at(2.0e-5, power_scale=53.634, power_limit=4.124e-10,
                           **dict(NOISE, test="remainder", steady_fraction=0.0))
    assert rem["second_ratio"] == pytest.approx(((1 + rem["growth"]) ** 2 - 1) / 0.797**2)
    more = o.second_test_at(2.0e-5, power_scale=53.634, power_limit=4.124e-10,
                            **dict(NOISE, test="remainder", steady_fraction=0.5))
    assert more["second_ratio"] > rem["second_ratio"] and more["steady_bias"] > 0


def test_full_outcome_passes_both_tests_and_reports_the_cost():
    f = frames()
    word = int(np.quantile(f.required, 0.6))
    full = o.full_outcome(f, word, second_test=NOISE, budget_years=10.0, **GIVEN)
    steady = o.outcome_at_word(f, word, **GIVEN)
    assert full["steady_outcome"] == steady["outcome"] == "within limit"
    assert full["outcome"] == "passes" and full["within_budget"]
    assert full["cost_years"] == pytest.approx((1 + full["growth"]) ** 2 / steady["kappa"])


def test_full_outcome_reports_a_failed_second_test_and_the_budget():
    f = frames()
    word = int(np.quantile(f.required, 0.6))
    failed = o.full_outcome(f, word, second_test=dict(NOISE, growth_per_power=1e12), budget_years=10.0, **GIVEN)
    assert failed["steady_outcome"] == "within limit" and failed["outcome"] == "fails the noise test"
    assert not failed["within_budget"]
    over = o.full_outcome(f, word, second_test=NOISE, budget_years=1.0, **GIVEN)
    assert over["outcome"] == "passes" and not over["within_budget"]


def test_full_outcome_with_nothing_kept_has_no_second_test():
    at = o.full_outcome(frames(), 1000, second_test=NOISE, budget_years=10.0, **GIVEN)
    assert at["outcome"] == "no frame kept" and not at["within_budget"] and "second_ratio" not in at
