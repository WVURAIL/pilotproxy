# coding=utf-8
"""Outcome of a channel at a word that was fixed beforehand, and the kept fraction against the word.

The acceptance test of power_limit_word is read at one word, the fixed word of fixed_word, with no
selection over words. The frames may be restricted to a span of time, so a word can be read on a whole
era and on its last months.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from pilot_proxy.characterization import threshold_rule
from pilot_proxy.power_limit_word import MARGIN_STANDARD_ERRORS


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
