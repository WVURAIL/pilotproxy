# coding=utf-8
"""Fixed operating word of a DTV channel, from the power tolerance, the coupling and the detector geometry.

The word needs no captures, no control and no era. Its inputs are the checked power limit and the power
scale of the forecast, the coupling fraction f_c, the pilot passband factor r_c, the null level of the
fine ratio and the shelf scale C_s of the receiver profile.

The shelf that the forecast tolerates in the kept frames is

    x_tol = sqrt(limit / (f_c * power_scale)),

the shelf limit at f_c = 1. A pilot whose shelf is x raises the frame-level ratio by e = r_c x / C_s. The
fine transform gathers the pilot of M windows into one of its bins, so the fine ratio of that bin rises
by

    delta = M * scallop * e,

with `scallop` the worst response of a bin to a pilot between two bins. The word flags a frame whose
pilot is at the tolerated shelf, less a margin, with a stated probability:

    eta = null * (1 + delta - z_p * sigma),    sigma^2 = (1 + 2 delta) / N_in + pi / (4 R N_in),

and the word is floor(eta * 2^16), since a frame is kept when n * 2^16 <= word * d.

PLACEHOLDER policy values: DETECTION_PROBABILITY and MARGIN_DB are to be fixed, and recorded, before any
channel outcome is computed with them. They are not to be tuned on the outcome.

The steady tolerance above is the bias test alone. On a channel whose kept DTV phase is random between
captures the noise test binds first and tolerates less (channels 14, 16, 18, 27 and 29 of the pooled
archive). PLACEHOLDER: until that test has a closed form here, its tolerated shelf is the input
`shelf_cap`, and a channel classed noise-like must be given one.

The word bounds the pilot of each kept frame, not the mean shelf of the kept frames, and it assumes the
pilot traces the shelf. Whether a channel is useful at its word (how many frames it keeps, and at what
observing cost) is measured on data, not derived here.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Mapping

Q16 = 1 << 16
WINDOWS = 128
REFERENCE_BINS = 128
# response of a fine bin to a pilot midway to its neighbor, twofold zero padding: sinc^2(1/4)
WORST_SCALLOP = (math.sin(math.pi / 4) / (math.pi / 4)) ** 2
# PLACEHOLDER policy values, see the module docstring
DETECTION_PROBABILITY = 0.9
MARGIN_DB = 0.0
SCHEMA = "pilotproxy-fixed-word-v1"


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def tolerated_shelf(*, power_limit: float, power_scale: float, coupling: float) -> float:
    """Return the kept shelf, in units of the noise density, at which f * power_scale * x^2 meets the limit."""
    _positive(power_limit=power_limit, power_scale=power_scale, coupling=coupling)
    if coupling > 1:
        raise ValueError("the coupling fraction is at most 1, its worst case")
    return math.sqrt(power_limit / (coupling * power_scale))


def bin_excess(shelf: float, *, pilot_passband: float, shelf_scale: float, windows: int = WINDOWS,
               scallop: float = WORST_SCALLOP) -> float:
    """Return the rise of the fine ratio in the pilot's bin for a shelf x on the sky."""
    _positive(pilot_passband=pilot_passband, shelf_scale=shelf_scale, windows=windows, scallop=scallop)
    if shelf < 0 or not math.isfinite(shelf):
        raise ValueError("shelf must be finite and nonnegative")
    return windows * scallop * pilot_passband * shelf / shelf_scale


def ratio_sigma(delta: float, *, inputs: int, reference_bins: int = REFERENCE_BINS) -> float:
    """Return the standard deviation of the fine ratio of a bin whose excess is delta, under the noise model."""
    _positive(inputs=inputs, reference_bins=reference_bins)
    return math.sqrt((1.0 + 2.0 * delta) / inputs + math.pi / (4.0 * reference_bins * inputs))


def noise_flag_rate(eta_over_null: float, *, inputs: int, bins: int = REFERENCE_BINS) -> float:
    """Return the modeled share of noise-only frames whose peak exceeds the threshold.

    A Gaussian estimate over `bins` independent bins. The recorded control runs above this model, so it
    tells a word inside the noise from one clear of it, and is not a measured false-alarm rate.
    """
    z = (eta_over_null - 1.0) / ratio_sigma(0.0, inputs=inputs)
    return 1.0 - NormalDist().cdf(z) ** bins


def fixed_word(*, power_limit: float, power_scale: float, coupling: float, pilot_passband: float, null_level: float,
               shelf_scale: float, inputs: int, windows: int = WINDOWS, scallop: float = WORST_SCALLOP,
               detection_probability: float = DETECTION_PROBABILITY, margin_db: float = MARGIN_DB,
               shelf_cap: float | None = None) -> dict[str, Any]:
    """Return the fixed word of one channel with every quantity that set it.

    `shelf_cap` is the shelf that the noise test tolerates, in the units of the shelf limit's own scale
    (noise density). The smaller of it and the steady tolerance sets the word.
    """
    _positive(null_level=null_level)
    if not 0.5 <= detection_probability < 1:
        raise ValueError("detection_probability must be in [0.5, 1)")
    if margin_db < 0 or not math.isfinite(margin_db):
        raise ValueError("margin_db must be finite and nonnegative")
    limit_shelf = tolerated_shelf(power_limit=power_limit, power_scale=power_scale, coupling=1.0)
    steady = tolerated_shelf(power_limit=power_limit, power_scale=power_scale, coupling=coupling)
    if shelf_cap is not None:
        _positive(shelf_cap=shelf_cap)
    shelf = steady if shelf_cap is None else min(steady, shelf_cap)
    binding = "steady" if shelf == steady else "noise"
    delta = bin_excess(shelf * 10 ** (-margin_db / 10), pilot_passband=pilot_passband, shelf_scale=shelf_scale,
                       windows=windows, scallop=scallop)
    z = NormalDist().inv_cdf(detection_probability)
    eta = 1.0 + delta - z * ratio_sigma(delta, inputs=inputs)
    word = math.floor(null_level * eta * Q16)
    if word < 1:
        raise ValueError("the word is below 1: no frame would be kept")
    return dict(word_q16=int(word), eta=word / Q16, eta_over_null=eta, shelf_limit=limit_shelf, tolerated_shelf=shelf,
                tolerated_over_limit=shelf / limit_shelf, steady_tolerated_shelf=steady, binding_test=binding,
                bin_excess=delta, coupling=float(coupling),
                pilot_passband=float(pilot_passband), null_level=float(null_level),
                noise_flag_rate=noise_flag_rate(eta, inputs=inputs),
                detection_probability=float(detection_probability), margin_db=float(margin_db))


def fixed_words(*, limits: Mapping[int, float], power_scales: Mapping[int, float], coupling: Mapping[int, float],
                pilot_passband: Mapping[int, float], null_level: Mapping[int, float], shelf_scale: float, inputs: int,
                shelf_cap: Mapping[int, float] | None = None, **policy: Any) -> dict[str, Any]:
    """Return the fixed word of every channel that has a checked limit.

    Every channel needs its own coupling, passband factor and null level. None is defaulted: a missing
    coupling would otherwise fall to a value that nobody measured.
    """
    channels: dict[int, dict[str, Any]] = {}
    for channel in sorted(limits):
        for name, given in (("power_scales", power_scales), ("coupling", coupling),
                            ("pilot_passband", pilot_passband), ("null_level", null_level)):
            if channel not in given or given[channel] is None:
                raise ValueError(f"channel {channel} has no {name} entry")
        channels[channel] = fixed_word(
            power_limit=limits[channel], power_scale=power_scales[channel], coupling=coupling[channel],
            pilot_passband=pilot_passband[channel], null_level=null_level[channel], shelf_scale=shelf_scale,
            inputs=inputs, shelf_cap=(shelf_cap or {}).get(channel), **policy)
    return dict(schema=SCHEMA, inputs=int(inputs), shelf_scale=float(shelf_scale), channels=channels)
