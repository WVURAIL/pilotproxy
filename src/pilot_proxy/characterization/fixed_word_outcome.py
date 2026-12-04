# coding=utf-8
"""Outcome of a channel at a word that was fixed beforehand, and the kept fraction against the word.

The acceptance test of power_limit_word is read at one word, the fixed word of fixed_word, with no
selection over words: the steady test, then the noise test or the remainder test on the same upper
shelf, and the observing cost (1 + g)^2 / kappa in units of the clean exposure. The frames may be
restricted to a span of time, so a word can be read on a whole era and on its last months.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from pilot_proxy.characterization import threshold_rule
from pilot_proxy.power_limit_word import MARGIN_STANDARD_ERRORS

PASSES = "passes"


def restrict(frames: threshold_rule.ChannelFrames, *, start: float | None = None,
             stop: float | None = None) -> threshold_rule.ChannelFrames:
    """Return the frames with start <= time < stop, in the units of the score cache's frame time."""
    if start is None and stop is None:
        return frames
    if frames.time is None:
        raise ValueError("the frames have no time, so they cannot be restricted to a span")
    time = np.asarray(frames.time, dtype=np.float64)
    inside = np.ones(time.shape, dtype=bool)
    if start is not None:
        inside &= time >= start
    if stop is not None:
        inside &= time < stop
    if not inside.any():
        raise ValueError("no frame lies in the span")
    return replace(frames, required=frames.required[inside], weight=frames.weight[inside],
                   supported=frames.supported[inside], event=frames.event[inside], excess=frames.excess[inside],
                   current_keep=None if frames.current_keep is None else frames.current_keep[inside],
                   time=time[inside])


def kept_curve(frames: threshold_rule.ChannelFrames) -> dict[str, np.ndarray]:
    """Return the kept fraction, kept frames and kept captures at every distinct word of the frames."""
    sweep = threshold_rule.sweep(frames)
    return dict(word=sweep["word"], eta=sweep["word"] / threshold_rule.Q16, kappa=sweep["kappa"],
                kept_frames=sweep["kept_frames"], kept_events=sweep["kept_events"])


def outcome_at_word(frames: threshold_rule.ChannelFrames, word: int, *, shelf: float, power_scale: float,
                    power_limit: float, tone_passband: float, coupling: float, offset: float = 0.0,
                    shift: float = 0.0, margin: float = 0.0, min_captures: int = 30) -> dict[str, Any]:
    """Return the acceptance test of a channel at one fixed word.

    `offset`, `shift` and `margin` are in shelf units, as in power_limit_word.limit_test: the passband offset,
    the selection shift of the control at this word, and the margin added to two standard errors.
    """
    for name, value in (("shelf", shelf), ("power_scale", power_scale), ("power_limit", power_limit),
                        ("tone_passband", tone_passband), ("coupling", coupling)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if coupling > 1:
        raise ValueError("the coupling fraction is at most 1, its worst case")
    sweep = threshold_rule.sweep(frames, shelf=shelf)
    # the frames a word keeps are those of the largest distinct word not above it
    i = int(np.searchsorted(sweep["word"], np.uint64(word), side="right")) - 1
    result: dict[str, Any] = dict(channel=int(frames.channel), word_q16=int(word), eta=word / threshold_rule.Q16,
                                  coupling=float(coupling), power_limit=float(power_limit),
                                  frames=int(frames.supported.sum()))
    if i < 0:
        return dict(result, outcome="no frame kept", kappa=0.0, kept_frames=0, kept_captures=0)
    x = max(shelf * sweep["mean_excess"][i] - shift - offset, 0.0) / tone_passband
    upper = x + (MARGIN_STANDARD_ERRORS * sweep["se"][i] + margin) / tone_passband
    ratio = coupling * power_scale * upper**2 / power_limit
    kappa, captures = float(sweep["kappa"][i]), int(sweep["kept_events"][i])
    if captures < min_captures:
        outcome = f"fewer than {min_captures} captures kept"
    else:
        outcome = "within limit" if ratio <= 1.0 else "over limit"
    return dict(result, outcome=outcome, kappa=kappa, exposure_years_per_kept_year=1.0 / kappa,
                kept_frames=int(sweep["kept_frames"][i]), kept_captures=captures, x=float(x), upper_shelf=float(upper),
                upper_power_over_limit=float(ratio))


def second_test_at(upper_shelf: float, *, test: str, power_scale: float, power_limit: float, bias_at_limit: float,
                   growth_per_power: float, noise_fraction: float, steady_fraction: float | None = None) -> dict[str, Any]:
    """Return the noise or remainder test of an upper shelf, with the error growth g it implies.

    The ratio is at most 1 when the test passes: g over its allowance sqrt(1 + b^2) - 1 for the noise test,
    and ((1 + g)^2 + b_s^2 - 1) / b^2 for the remainder, where b_s = b * steady power / limit.
    """
    for name, value in (("power_scale", power_scale), ("power_limit", power_limit), ("bias_at_limit", bias_at_limit),
                        ("growth_per_power", growth_per_power), ("noise_fraction", noise_fraction)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not np.isfinite(upper_shelf) or upper_shelf < 0:
        raise ValueError("upper_shelf must be finite and nonnegative")
    power = power_scale * upper_shelf**2
    growth = growth_per_power * noise_fraction * power
    allowance = float(np.sqrt(1.0 + bias_at_limit**2) - 1.0)
    if test == "noise":
        ratio = growth / allowance
        steady_bias = 0.0
    elif test == "remainder":
        if steady_fraction is None or not np.isfinite(steady_fraction) or not 0 <= steady_fraction <= 1:
            raise ValueError("the remainder test needs a steady fraction in [0, 1]")
        steady_bias = bias_at_limit * steady_fraction * power / power_limit
        ratio = ((1.0 + growth) ** 2 + steady_bias**2 - 1.0) / bias_at_limit**2
    else:
        raise ValueError(f"test must be noise or remainder, not {test!r}")
    return dict(second_test=test, growth=float(growth), allowance=allowance, steady_bias=float(steady_bias),
                second_ratio=float(ratio), second_passes=bool(ratio <= 1.0))


def full_outcome(frames: threshold_rule.ChannelFrames, word: int, *, second_test: dict[str, Any],
                 budget_years: float, **steady: Any) -> dict[str, Any]:
    """Return the steady test, the second test and the observing cost of a channel at one fixed word.

    `outcome` is "passes" when both tests pass with enough captures; the budget is reported beside it, as
    `within_budget`, since a passing channel over budget is a result, not a failure of the tests.
    """
    if not np.isfinite(budget_years) or budget_years <= 0:
        raise ValueError("budget_years must be finite and positive")
    result = outcome_at_word(frames, word, **steady)
    steady_outcome = result.pop("outcome")
    result["steady_outcome"] = steady_outcome
    if "upper_shelf" not in result:
        return dict(result, outcome=steady_outcome, within_budget=False)
    second = second_test_at(result["upper_shelf"], power_scale=steady["power_scale"],
                            power_limit=steady["power_limit"], **second_test)
    cost = (1.0 + second["growth"]) ** 2 / result["kappa"]
    if steady_outcome != "within limit":
        outcome = steady_outcome
    elif not second["second_passes"]:
        outcome = f"fails the {second['second_test']} test"
    else:
        outcome = PASSES
    return dict(result, **second, outcome=outcome, cost_years=float(cost),
                within_budget=bool(outcome == PASSES and cost <= budget_years))
