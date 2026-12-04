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

with `scallop` the worst response of a bin to a pilot between two bins. A frame is kept when
n * 2^16 <= u * d, so with a word u a frame whose pilot is at the shelf s is kept with probability at most

    P_keep(s; u) = Phi((u / (null 2^16) - 1 - delta(s)) / (w * sigma(delta(s)))),
    sigma^2 = (1 + 2 delta) / N_in + pi / (4 R N_in).

For any reference shelf x_ref, the mean shelf of the kept frames is at most x_ref + (F_a / kappa) L, with
F_a <= 1 the share of frames at or above x_ref, kappa the kept fraction and the leakage

    L(x_ref; u) = max_{s >= x_ref} (s - x_ref) P_keep(s; u).

A channel within the observing budget of B years keeps kappa >= 1 / B. The steady test acts on the mean
kept shelf, and the noise and remainder tests, which add powers, on its mean square, bounded in the same
way with L_2(x_ref; u) = max_{s >= x_ref} (s^2 - x_ref^2) P_keep(s; u). The word is the loosest one the
guarantee allows, the largest integer u with both

    min over x_ref in (0, x_s] of [x_ref + B L(x_ref; u)] <= x_s,
    min over x_ref in (0, x_2] of [x_ref^2 + B L_2(x_ref; u)] <= x_2^2,

with x_s the steady and x_2 the second-test shelf, so every channel within budget keeps a mean shelf within
x_s and a mean square within x_2^2 (dissertation proposal, Section 5.2, and its scripts/analytic_words.py).
Each minimum runs over a grid of shelves around its shelf (GRID_SIGMA and the constants beside it). L rises with u, so u is found by bisection on the integers.
Raising a word keeps more frames, so the loosest safe word is also the safe word of lowest observing cost.
No detection or false-alarm probability is chosen. The term s = x_tol of the bound forces
P_keep(x_tol; u) <= 1 / B, so the detection probability at x_tol comes out near 1 - 1/B, as an outcome.

Policy values, not tuned on any outcome: the observing budget BUDGET_YEARS (2026-12-03) and the noise
widening w = WIDTH_FACTOR (2026-12-04): sigma is the white-input model, and real frames are wider by up to
w (the largest measured width over the model).

The steady tolerance above is the bias test alone. A second test bounds the part of the kept power that
wanders in phase and so enters as noise. With b the bias at the limit in statistical errors, the error may
grow by A = sqrt(1 + b^2) - 1, and the growth is linear in the added power, g = G * f_n * power_scale * x^2,
with G the growth per unit power of the channel's reference forecast and f_n the noise fraction:

    noise test (noise-like channel):   x_n = sqrt(A / (G f_n power_scale))
    remainder (mixed or coherent):     (1 + g)^2 + (b f_s power_scale x^2 / limit)^2 <= 1 + b^2,

the second solved in closed form for x. The word is set at the smallest of the tolerated shelves. These
inputs come from the forecast and the coupling measurement, never from the outcome.

The bound assumes the worst scallop for every pilot, the Gaussian law of the fine ratio and a pilot that
traces the shelf. Whether a channel is useful at its word (how many frames it keeps, and at what
observing cost) is measured on data, not derived here.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping

import numpy as np

Q16 = 1 << 16
WINDOWS = 128
REFERENCE_BINS = 128
# response of a fine bin to a pilot midway to its neighbor, twofold zero padding: sinc^2(1/4)
WORST_SCALLOP = (math.sin(math.pi / 4) / (math.pi / 4)) ** 2
# policy values, see the module docstring
BUDGET_YEARS = 10.0
WIDTH_FACTOR = 1.25
# shelf grid of the bound, in widened sigmas of the ratio at x_tol: step, reach above and below x_tol, and the
# stride of the candidate reference shelves
GRID_SIGMA = 0.01
REACH_SIGMA = 40.0
BELOW_SIGMA = 80.0
REF_STRIDE = 5
SCHEMA = "pilotproxy-fixed-word-v6"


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


def noise_flag_rate(eta_over_null: float, *, inputs: int, bins: int = REFERENCE_BINS,
                    width_factor: float = WIDTH_FACTOR) -> float:
    """Return the modeled share of noise-only frames whose peak exceeds the threshold.

    A Gaussian estimate over `bins` independent bins. The recorded control runs above this model, so it
    tells a word inside the noise from one clear of it, and is not a measured false-alarm rate.
    """
    z = (eta_over_null - 1.0) / (width_factor * ratio_sigma(0.0, inputs=inputs))
    return 1.0 - NormalDist().cdf(z) ** bins


def _shelf_sigma(shelves: Any, *, pilot_passband: float, shelf_scale: float, inputs: int, windows: int,
                 scallop: float, width_factor: float) -> tuple[np.ndarray, np.ndarray]:
    """Return delta(s) at the worst scallop and the widened standard deviation w sigma(delta(s))."""
    delta = windows * scallop * pilot_passband * np.asarray(shelves, dtype=float) / shelf_scale
    sigma = width_factor * np.sqrt((1 + 2 * np.asarray(delta)) / inputs + math.pi / (4 * REFERENCE_BINS * inputs))
    return delta, sigma


def keep_probability(shelves: Any, *, eta_over_null: float, pilot_passband: float, shelf_scale: float, inputs: int,
                     windows: int = WINDOWS, scallop: float = WORST_SCALLOP,
                     width_factor: float = WIDTH_FACTOR) -> np.ndarray:
    """Return the bound on the probability that a frame whose pilot is at each shelf is kept."""
    try:
        from scipy.special import ndtr
    except ImportError as error:  # scipy is in the testbench and test extras
        raise ImportError("fixed words need scipy: pip install 'pilot-proxy[testbench]'") from error
    delta, sigma = _shelf_sigma(shelves, pilot_passband=pilot_passband, shelf_scale=shelf_scale, inputs=inputs,
                                windows=windows, scallop=scallop, width_factor=width_factor)
    return ndtr((eta_over_null - 1 - delta) / sigma)


def kept_shelf_bound(word: int, tolerated: float, *, null_level: float, budget_years: float = BUDGET_YEARS,
                     power: int = 1, pilot_passband: float, shelf_scale: float, inputs: int, windows: int = WINDOWS,
                     scallop: float = WORST_SCALLOP, width_factor: float = WIDTH_FACTOR) -> dict[str, float]:
    """Return min over x_ref in (0, x_tol] of x_ref^n + B L_n(x_ref; u) on the shelf grid, with its x_ref and peak.

    L_n(x_ref; u) = max over s >= x_ref of (s^n - x_ref^n) P_keep(s; u), with n = `power`. n = 1 bounds the mean
    shelf of the kept frames (the steady test), n = 2 its mean square (the noise and remainder tests, which add
    powers). The grid steps GRID_SIGMA widened sigmas at x_tol, from BELOW_SIGMA of them below x_tol to
    REACH_SIGMA above it, and every REF_STRIDE-th point up to x_tol is a candidate x_ref. Every grid point is a
    valid x_ref, so the minimum over the grid bounds the kept mean (square) from above.
    """
    _positive(tolerated=tolerated, null_level=null_level, budget_years=budget_years)
    if power not in (1, 2):
        raise ValueError("power must be 1 (mean) or 2 (mean square)")
    geometry = dict(pilot_passband=pilot_passband, shelf_scale=shelf_scale, inputs=inputs, windows=windows,
                    scallop=scallop, width_factor=width_factor)
    eta_over_null = word / (null_level * Q16)
    _, sigma_tol = _shelf_sigma(tolerated, **geometry)
    one = float(sigma_tol) * shelf_scale / (windows * scallop * pilot_passband)  # one widened sigma, in shelf
    step = GRID_SIGMA * one
    lo = max(step, tolerated - BELOW_SIGMA * one)
    shelves = np.arange(lo, tolerated + REACH_SIGMA * one, step)
    keep = keep_probability(shelves, eta_over_null=eta_over_null, **geometry)
    powers = shelves**power
    best, best_ref, best_peak, best_leak = np.inf, None, None, None
    for i in np.flatnonzero(shelves <= tolerated)[::REF_STRIDE]:
        terms = (powers[i:] - powers[i]) * keep[i:]
        k = int(np.argmax(terms))
        bound = powers[i] + budget_years * terms[k]
        if bound < best:
            best, best_ref, best_peak, best_leak = bound, float(shelves[i]), float(shelves[i + k]), float(terms[k])
            if i + k == len(shelves) - 1:
                raise ValueError("the leakage peaks at the end of the shelf grid")
    # a minimum at the lower end of the grid only makes the bound conservative; the mean-square bound meets it
    # where the steady test sets the word and its leakage is negligible
    if best_ref is None or not (best_ref > lo or lo == step or power == 2):
        raise ValueError("the best reference shelf lies at the lower end of the shelf grid")
    return dict(bound=float(best), reference_shelf=best_ref, leakage=best_leak,
                leakage_peak_shelf=best_peak)


def loosest_word(steady: float, *, second: float | None = None, null_level: float,
                 budget_years: float = BUDGET_YEARS, pilot_passband: float, shelf_scale: float, inputs: int,
                 windows: int = WINDOWS, scallop: float = WORST_SCALLOP, width_factor: float = WIDTH_FACTOR) -> int:
    """Return the largest integer word u whose bounds hold, by bisection.

    The mean bound must be within the steady shelf and, when a second-test shelf is given, the mean-square
    bound within its square. The search runs from 20 widened sigmas below the mean of a pilot at
    x_tol = min(steady, second) to 5 above it.
    """
    geometry = dict(pilot_passband=pilot_passband, shelf_scale=shelf_scale, inputs=inputs, windows=windows,
                    scallop=scallop, width_factor=width_factor)
    tolerated = steady if second is None else min(steady, second)

    def safe(word: int) -> bool:
        ok = kept_shelf_bound(word, steady, null_level=null_level, budget_years=budget_years,
                              **geometry)["bound"] <= steady
        return ok and (second is None or kept_shelf_bound(word, second, null_level=null_level,
                                                          budget_years=budget_years, power=2,
                                                          **geometry)["bound"] <= second**2)

    delta, sigma = (float(v) for v in _shelf_sigma(tolerated, **geometry))
    lo = max(1, math.floor(null_level * Q16 * (1 + delta - 20 * sigma)))
    hi = math.ceil(null_level * Q16 * (1 + delta + 5 * sigma))
    if not safe(lo):
        raise ValueError("the lowest word of the search does not meet the bound")
    if safe(hi):
        raise ValueError("the highest word of the search meets the bound")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if safe(mid):
            lo = mid
        else:
            hi = mid
    return lo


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
               shelf_scale: float, inputs: int, second_test: Mapping[str, Any] | None, windows: int = WINDOWS,
               scallop: float = WORST_SCALLOP, budget_years: float = BUDGET_YEARS,
               width_factor: float = WIDTH_FACTOR) -> dict[str, Any]:
    """Return the fixed word of one channel with every quantity that set it.

    `second_test` holds the inputs of the noise or remainder test (see the module docstring). The smaller of
    its tolerated shelf and the steady one is x_tol, and the word is the loosest one whose kept-shelf bound
    stays at or below x_tol. With `second_test=None` the steady test alone sets x_tol, as in the worst case
    f_c = 1, where the second test scales with the coupling.
    """
    _positive(null_level=null_level, budget_years=budget_years, pilot_passband=pilot_passband, shelf_scale=shelf_scale,
              inputs=inputs, windows=windows, scallop=scallop)
    if not isinstance(width_factor, (int, float)) or not math.isfinite(width_factor) or width_factor < 1:
        raise ValueError("width_factor must be finite and at least 1")
    test = None if second_test is None else _second_test(second_test, -1)
    limit_shelf = tolerated_shelf(power_limit=power_limit, power_scale=power_scale, coupling=1.0)
    steady = tolerated_shelf(power_limit=power_limit, power_scale=power_scale, coupling=coupling)
    second = math.inf if test is None else second_test_shelf(power_scale=power_scale, power_limit=power_limit, **test)
    shelf = min(steady, second)
    binding = "steady" if steady <= second else test["test"]
    geometry = dict(pilot_passband=pilot_passband, shelf_scale=shelf_scale, inputs=inputs, windows=windows,
                    scallop=scallop, width_factor=width_factor)
    second_shelf = None if test is None else second
    word = loosest_word(steady, second=second_shelf, null_level=null_level, budget_years=budget_years, **geometry)
    bound = kept_shelf_bound(word, steady, null_level=null_level, budget_years=budget_years, **geometry)
    mean_square: dict[str, Any] = dict(kept_mean_square_bound=None, rms_bound_over_second=None,
                                       mean_square_reference_shelf=None, set_by="mean")
    if second_shelf is not None:
        square = kept_shelf_bound(word, second_shelf, null_level=null_level, budget_years=budget_years, power=2,
                                  **geometry)
        # the bound that stops the next word
        mean_stops = kept_shelf_bound(word + 1, steady, null_level=null_level, budget_years=budget_years,
                                      **geometry)["bound"] > steady
        mean_square = dict(kept_mean_square_bound=square["bound"],
                           rms_bound_over_second=math.sqrt(square["bound"]) / second_shelf,
                           mean_square_reference_shelf=square["reference_shelf"],
                           set_by="mean" if mean_stops else "mean square")
    eta_over_null = word / (null_level * Q16)
    delta = bin_excess(shelf, pilot_passband=pilot_passband, shelf_scale=shelf_scale, windows=windows,
                       scallop=scallop)
    keep = float(keep_probability(np.array([shelf]), eta_over_null=eta_over_null, **geometry)[0])
    return dict(word_q16=int(word), eta=word / Q16, eta_over_null=eta_over_null, shelf_limit=limit_shelf,
                tolerated_shelf=shelf, tolerated_over_limit=shelf / limit_shelf, steady_tolerated_shelf=steady,
                second_tolerated_shelf=second_shelf,
                second_test=None if test is None else test["test"], binding_test=binding,
                reference_shelf=bound["reference_shelf"], reference_over_steady=bound["reference_shelf"] / steady,
                leakage=bound["leakage"], leakage_peak_shelf=bound["leakage_peak_shelf"],
                kept_shelf_bound=bound["bound"], **mean_square, bin_excess_at_tolerated=delta,
                detection_probability_at_tolerated=1.0 - keep, coupling=float(coupling),
                pilot_passband=float(pilot_passband), null_level=float(null_level),
                noise_flag_rate=noise_flag_rate(eta_over_null, inputs=inputs, width_factor=width_factor),
                budget_years=float(budget_years), width_factor=float(width_factor))


def fixed_words(*, limits: Mapping[int, float], power_scales: Mapping[int, float], coupling: Mapping[int, float],
                pilot_passband: Mapping[int, float], null_level: Mapping[int, float], shelf_scale: float, inputs: int,
                second_test: Mapping[int, Mapping[str, Any]] | None, **policy: Any) -> dict[str, Any]:
    """Return the fixed word of every channel that has a checked limit.

    Every channel needs its own coupling, passband factor, null level and second test. None is defaulted:
    a missing coupling would otherwise fall to a value that nobody measured. `second_test=None` sets every
    word by the steady test alone (the worst case).
    """
    channels: dict[int, dict[str, Any]] = {}
    for channel in sorted(limits):
        for name, given in (("power_scales", power_scales), ("coupling", coupling),
                            ("pilot_passband", pilot_passband), ("null_level", null_level)):
            if channel not in given or given[channel] is None:
                raise ValueError(f"channel {channel} has no {name} entry")
        test = None if second_test is None else _second_test(second_test.get(channel), channel)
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


def words_from_inputs(directory: str | Path, *, inputs: int, worst_case: bool = False,
                      table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the fixed words of the channels of an inputs directory, with the SHA-256 of every input.

    The directory holds INPUT_FILES as tools/build_fixed_word_inputs.py writes them. With ``worst_case`` every
    channel takes f_c = 1 and the steady test alone, as no coherence loss is assumed.
    """
    from pilot_proxy.channel_table import SHELF, load_table, power_scale

    directory = Path(directory)
    table = load_table() if table is None else table
    limits = {c: float(v) for c, v in _by_channel(directory / "power_limits.json").items()}
    coupling = _by_channel(directory / "coupling.json", "coupling")
    second: dict[int, Any] | None = _by_channel(directory / "second_test.json")
    if worst_case:
        coupling, second = {c: 1.0 for c in limits}, None
    words = fixed_words(limits=limits, power_scales={c: power_scale(table, c) for c in limits}, coupling=coupling,
                        pilot_passband=_by_channel(directory / "pilot_passband.json"),
                        null_level=_by_channel(directory / "null_level.json"), shelf_scale=SHELF, inputs=inputs,
                        second_test=second)
    words["worst_case"] = bool(worst_case)
    words["input_sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in INPUT_FILES}
    return words
