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

The steady tolerance above is the bias test alone. A second test bounds the part of the kept power that
wanders in phase and so enters as noise. With b the bias at the limit in statistical errors, the error may
grow by A = sqrt(1 + b^2) - 1, and the growth is linear in the added power, g = G * f_n * power_scale * x^2,
with G the growth per unit power of the channel's reference forecast and f_n the noise fraction:

    noise test (noise-like channel):   x_n = sqrt(A / (G f_n power_scale))
    remainder (mixed or coherent):     (1 + g)^2 + (b f_s power_scale x^2 / limit)^2 <= 1 + b^2,

the second solved in closed form for x. The word is set at the smallest of the tolerated shelves. These
inputs come from the forecast and the coupling measurement, never from the outcome.

The word bounds the pilot of each kept frame, not the mean shelf of the kept frames, and it assumes the
pilot traces the shelf. Whether a channel is useful at its word (how many frames it keeps, and at what
observing cost) is measured on data, not derived here.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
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
SCHEMA = "pilotproxy-fixed-word-v2"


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


def second_test_shelf(*, test: str, power_scale: float, power_limit: float, bias_at_limit: float,
                      growth_per_power: float, noise_fraction: float, steady_fraction: float | None = None) -> float:
    """Return the shelf that the noise test or the remainder test tolerates, in the units of `tolerated_shelf`."""
    _positive(power_scale=power_scale, power_limit=power_limit, bias_at_limit=bias_at_limit,
              growth_per_power=growth_per_power, noise_fraction=noise_fraction)
    if noise_fraction > 1:
        raise ValueError("the noise fraction is at most 1")
    allowance = math.sqrt(1.0 + bias_at_limit**2) - 1.0
    growth = growth_per_power * noise_fraction
    if test == "noise":
        return math.sqrt(allowance / (growth * power_scale))
    if test != "remainder":
        raise ValueError(f"test must be noise or remainder, not {test!r}")
    if steady_fraction is None or not math.isfinite(steady_fraction) or steady_fraction < 0 or steady_fraction > 1:
        raise ValueError("the remainder test needs a steady fraction in [0, 1]")
    # (1 + growth p)^2 + (b steady p / limit)^2 = 1 + b^2 in the power p = power_scale x^2
    k = growth**2 + (bias_at_limit * steady_fraction / power_limit) ** 2
    power = (-growth + math.sqrt(growth**2 + k * bias_at_limit**2)) / k
    return math.sqrt(power / power_scale)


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


SECOND_TEST_FIELDS = {"noise": {"test", "bias_at_limit", "growth_per_power", "noise_fraction"},
                      "remainder": {"test", "bias_at_limit", "growth_per_power", "noise_fraction", "steady_fraction"}}


def _second_test(given: Mapping[str, Any] | None, channel: int) -> dict[str, Any]:
    """Return the second-test inputs of a channel, refusing a missing or null field."""
    if not isinstance(given, Mapping) or given.get("test") not in SECOND_TEST_FIELDS:
        raise ValueError(f"channel {channel} needs a second test, noise or remainder")
    fields = SECOND_TEST_FIELDS[given["test"]]
    missing = sorted(k for k in fields if given.get(k) is None)
    if missing:
        raise ValueError(f"channel {channel} has no {missing} in its second test")
    return {k: given[k] for k in fields}


def fixed_word(*, power_limit: float, power_scale: float, coupling: float, pilot_passband: float, null_level: float,
               shelf_scale: float, inputs: int, second_test: Mapping[str, Any], windows: int = WINDOWS,
               scallop: float = WORST_SCALLOP, detection_probability: float = DETECTION_PROBABILITY,
               margin_db: float = MARGIN_DB) -> dict[str, Any]:
    """Return the fixed word of one channel with every quantity that set it.

    `second_test` holds the inputs of the noise or remainder test (see the module docstring). The smaller of
    its tolerated shelf and the steady one sets the word.
    """
    _positive(null_level=null_level)
    if not 0.5 <= detection_probability < 1:
        raise ValueError("detection_probability must be in [0.5, 1)")
    if margin_db < 0 or not math.isfinite(margin_db):
        raise ValueError("margin_db must be finite and nonnegative")
    test = _second_test(second_test, -1)
    limit_shelf = tolerated_shelf(power_limit=power_limit, power_scale=power_scale, coupling=1.0)
    steady = tolerated_shelf(power_limit=power_limit, power_scale=power_scale, coupling=coupling)
    second = second_test_shelf(power_scale=power_scale, power_limit=power_limit, **test)
    shelf = min(steady, second)
    binding = "steady" if steady <= second else test["test"]
    delta = bin_excess(shelf * 10 ** (-margin_db / 10), pilot_passband=pilot_passband, shelf_scale=shelf_scale,
                       windows=windows, scallop=scallop)
    z = NormalDist().inv_cdf(detection_probability)
    eta = 1.0 + delta - z * ratio_sigma(delta, inputs=inputs)
    word = math.floor(null_level * eta * Q16)
    if word < 1:
        raise ValueError("the word is below 1: no frame would be kept")
    return dict(word_q16=int(word), eta=word / Q16, eta_over_null=eta, shelf_limit=limit_shelf, tolerated_shelf=shelf,
                tolerated_over_limit=shelf / limit_shelf, steady_tolerated_shelf=steady,
                second_tolerated_shelf=second, second_test=test["test"], binding_test=binding,
                bin_excess=delta, coupling=float(coupling),
                pilot_passband=float(pilot_passband), null_level=float(null_level),
                noise_flag_rate=noise_flag_rate(eta, inputs=inputs),
                detection_probability=float(detection_probability), margin_db=float(margin_db))


def fixed_words(*, limits: Mapping[int, float], power_scales: Mapping[int, float], coupling: Mapping[int, float],
                pilot_passband: Mapping[int, float], null_level: Mapping[int, float], shelf_scale: float, inputs: int,
                second_test: Mapping[int, Mapping[str, Any]], **policy: Any) -> dict[str, Any]:
    """Return the fixed word of every channel that has a checked limit.

    Every channel needs its own coupling, passband factor, null level and second test. None is defaulted:
    a missing coupling would otherwise fall to a value that nobody measured.
    """
    channels: dict[int, dict[str, Any]] = {}
    for channel in sorted(limits):
        for name, given in (("power_scales", power_scales), ("coupling", coupling),
                            ("pilot_passband", pilot_passband), ("null_level", null_level)):
            if channel not in given or given[channel] is None:
                raise ValueError(f"channel {channel} has no {name} entry")
        test = _second_test(second_test.get(channel), channel)
        channels[channel] = fixed_word(
            power_limit=limits[channel], power_scale=power_scales[channel], coupling=coupling[channel],
            pilot_passband=pilot_passband[channel], null_level=null_level[channel], shelf_scale=shelf_scale,
            inputs=inputs, second_test=test, **policy)
    return dict(schema=SCHEMA, inputs=int(inputs), shelf_scale=float(shelf_scale), channels=channels)


INPUT_FILES = ("coupling.json", "second_test.json", "power_limits.json", "pilot_passband.json", "null_level.json")


def _by_channel(path: Path, field: str | None = None) -> dict[int, Any]:
    given = json.loads(Path(path).read_text())
    given = given.get("channels", given)
    return {int(c): (v if field is None else v[field]) for c, v in given.items()}


def words_from_inputs(directory: str | Path, *, inputs: int, coupling_field: str = "coupling",
                      table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the fixed words of the channels of an inputs directory, with the SHA-256 of every input.

    The directory holds INPUT_FILES as tools/build_fixed_word_inputs.py writes them. With
    ``coupling_field="coupling_upper_84"`` the words are those of the 84% bound of the coupling, and the noise
    and steady fractions of the second test scale with it.
    """
    from pilot_proxy.channel_table import SHELF, load_table, power_scale

    directory = Path(directory)
    table = load_table() if table is None else table
    limits = {c: float(v) for c, v in _by_channel(directory / "power_limits.json").items()}
    coupling = _by_channel(directory / "coupling.json", coupling_field)
    second = _by_channel(directory / "second_test.json")
    if coupling_field != "coupling":
        point = _by_channel(directory / "coupling.json", "coupling")
        scale = {c: coupling[c] / point[c] for c in limits if coupling.get(c) and point.get(c)}
        second = {c: {k: (x * scale[c] if k in ("noise_fraction", "steady_fraction") and x is not None else x)
                      for k, x in v.items()} for c, v in second.items() if c in scale}
    words = fixed_words(limits=limits, power_scales={c: power_scale(table, c) for c in limits}, coupling=coupling,
                        pilot_passband=_by_channel(directory / "pilot_passband.json"),
                        null_level=_by_channel(directory / "null_level.json"), shelf_scale=SHELF, inputs=inputs,
                        second_test=second)
    words["coupling_field"] = coupling_field
    words["input_sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in INPUT_FILES}
    return words
