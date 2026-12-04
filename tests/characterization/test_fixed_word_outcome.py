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
