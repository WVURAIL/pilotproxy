# coding=utf-8
"""Fixed operating word of a DTV channel, from the power tolerance, the coupling and the detector geometry.

The word needs no detector scores, of captures, of a run or of the control, and no era. Its inputs are the
checked power limit and the power scale of the forecast, the coupling fraction f_c, the pilot passband factor
r_c as the detector reads the pilot (docs/FIXED_WORD.md), the null level of the fine ratio and the shelf scale
C_s of the receiver profile.

The shelf that the forecast tolerates in the kept frames is

    x_tol = sqrt(limit / (f_c * power_scale)),

the shelf limit at f_c = 1. A pilot whose shelf is x raises the frame-level ratio by e = r_c x / C_s. The
fine transform gathers the pilot of M windows into one of its bins, so the fine ratio of that bin rises
by

    delta = M * scallop * e,

with `scallop` the worst response of a bin to a pilot between two bins, relative to the weight-norm ratio mu_0.
The channelizer correlates adjacent windows, so the noise of fine bin b is the band mean times 1 + eps_b, with
eps_b = 2 (127/128) Re[C_1 exp(2 pi i b/256)] / q of the channelizer model; the word takes the lowest bin of the
band, eps_min, as it takes the worst scallop. r_c divides by the noise gain at the references, so the ratio has the
mean mu_0 (h_c (1 + eps_min) + delta), with h_c the noise gain at the target over that at the references, and
relative to the null level mu_c = mu_0 h_c (1 + eps_min) the pilot's excess is r = delta / (h_c (1 + eps_min))
(`noise_gain_ratio` is h_c (1 + eps_min)). For independent target and reference fluctuations the reference-median term scales
with the square of the mean. A frame is kept when n * 2^16 <= u * d, so with a word u a frame whose pilot is at
the shelf s is kept with probability

    P_keep(s; u) = Phi((u / (mu_c 2^16) - 1 - r(s)) / (w * sigma(r(s)))),
    sigma^2(r) = [1 + 2 r + pi (1 + r)^2 / (4 R)] / N_in,

at most, for shelves at or above the threshold shelf (argument of Phi <= 0), where widening sigma can only
raise it. Below the threshold shelf the widened P_keep can understate the keep rate, and some reference shelves
of the mean-square bound lie there, so the certificate counts every frame below the threshold shelf as kept.

P_keep falls with the shelf at and above the threshold shelf (the argument of Phi has a negative derivative in
r for every r >= 0), towards Phi(-sqrt(4 R N_in / pi) / w), which is Phi(-502) for R = 128, N_in = 2048 and
w = 1.15, and not zero. A moment s^n times that floor grows without limit, so no bound of this form holds over
all shelves. The bounds here cover shelves up to SHELF_CAP = 1e4, 40 dB above the receiver noise, which no
recorded frame approaches. Between the end of the shelf grid and the cap the certificate uses only that P_keep
falls with the shelf: the leakage there is at most its value with P_keep held at the end of the grid, a term
below 1e-100 of the allowed moment on every stored word, as it is for any cap up to 1e5.

For any reference shelf x_ref, the mean shelf of the kept frames is at most x_ref + (F_a / kappa) L, with
F_a <= 1 the share of frames at or above x_ref, kappa the kept fraction and the leakage

    L(x_ref; u) = sup over x_ref <= s <= SHELF_CAP of (s - x_ref) P_keep(s; u).

It is a supremum because the certificate counts P_keep as one below the threshold shelf: the count steps down
there, and the least upper bound can be the limit from below the step.

The mean is over the population of frames the shelves are drawn from, of any distribution on [0, SHELF_CAP]: a
frame at shelf s is kept with probability at most P_keep(s; u), independently of how the other frames fall.
A channel within the observing budget of B years keeps kappa >= 1 / B. The steady test acts on the mean
kept shelf, and the noise and remainder tests, which add powers, on its mean square, bounded in the same
way with L_2(x_ref; u) = sup over x_ref <= s <= SHELF_CAP of (s^2 - x_ref^2) P_keep(s; u). The word is the
loosest one the grid bound allows, the largest integer u with both

    min over x_ref in (0, x_s] of [x_ref + B L(x_ref; u)] <= x_s,
    min over x_ref in (0, x_2] of [x_ref^2 + B L_2(x_ref; u)] <= x_2^2,

on the shelf grid, with x_s the steady and x_2 the second-test shelf, so every channel within budget keeps a
mean shelf within x_s and a mean square within x_2^2 (dissertation proposal, Section 5.2, and its
scripts/analytic_words.py). Each minimum runs over a grid of shelves around its shelf (GRID_SIGMA and the
constants beside it). L rises with u, so u is found by bisection on the integers. The grid proposes the word
and the certificate decides it: `certify_word` bounds the two moments over the continuum of shelves up to the
cap, and `fixed_words` refuses a word it rejects (no other word is searched for). The certificate refines the
reference shelf and is the tighter of the two, so on some channels it also admits a few words above the stored
one (docs/FIXED_WORD.md counts them). The stored word is the largest the grid admits, which is one rule for
every channel.
Raising a word keeps more frames, so the stored word keeps the most frames of the words the grid admits. The
observing cost also depends on the growth g, which takes the mean-square bound where that exceeds x_tol^2
(`archive_cost`) and can rise with the word.
No detection or false-alarm probability is chosen. Where the bound at x_tol sets the word, its term
s = x_tol forces P_keep(x_tol; u) <= 1 / B, so the detection probability at x_tol comes out near 1 - 1/B,
as an outcome.

Policy values, not tuned on any outcome: the observing budget BUDGET_YEARS = 5, the planned length of CHORD
(Vanderlinde et al. 2019), which is also the B of the bound, so kappa >= 1/B; the noise widening
w = WIDTH_FACTOR = 1.15: sigma is the white-input model, and w is the 99% bootstrap upper bound (over captures)
on the measured width over the model, 1.145, rounded up (the proposal's noise_widening.json); and the coupling
level COUPLING_LEVEL = Phi(3), one-sided 3 sigma.

The steady tolerance above is the bias test alone. A second test bounds the part of the kept power that
wanders in phase and so enters as noise. It holds the distance error at the acceptance criterion zeta of the
power limits (|b_d|/sigma_d <= zeta, zeta = 1): a bias of zeta errors raises the root-mean-square error by
sqrt(1 + zeta^2), so the error may grow by A = sqrt(1 + zeta^2) - 1. The steady part of a remainder channel keeps
its own bias b_s = b f_s p / limit, with b the bias at the limit in statistical errors (the smallest magnitude
over the quadrature orders of the finite fit, at full precision). The growth g of the error with the wandering
power f_n p added to the thermal noise, p = power_scale x^2, is solved on the direct forecast by bisection (the
dissertation's scripts/second_test_direct.py), and G is the growth per unit power at which the closed forms

    noise test (passes the phase call):   x_n = sqrt(A / (G f_n power_scale))
    remainder (fails the phase call):     (1 + G f_n p)^2 + (b f_s p / limit)^2 = 1 + zeta^2,

return that direct solution, so the second shelf here is the direct one. The steady shelf x_s bounds the mean, and the second-test shelf x_2
the mean square, of the kept shelf; `binding_test` names the smaller shelf and `set_by` the bound that
stops the next word. These inputs come from the forecast and the coupling rule, never from the outcome.

The coupling rule: geometry bounds the coupled power at gamma = 1, and a DTV phase random from one day to
the next leaves the survey, which averages N_s = SURVEY_PHASES daily phases, a stacked power close to
exponential with mean 1/N_s. The phase call tests that assumption on the captures, pass or fail: a channel
passes when its temporal factor s <= floor / 0.886 (1/sqrt(N) for unit phasors, T_CALL). A
channel that passes has f_c = ln(1 / (1 - COUPLING_LEVEL)) / N_s, the COUPLING_LEVEL quantile, and
f_n = 1/N_s, the mean; any other has f_c = 1, f_n = 1/N_s and a remainder f_s = 1 - 1/N_s.
`words_from_inputs` recomputes the call from s and the floor and every fraction from the policy values, and
refuses inputs that disagree.

The word assumes INPUTS summed inputs. Fewer live inputs widen sigma by sqrt(N / N_live) and loosen the
bound (docs/FIXED_WORD.md gives the rate); the table and the bound bundle record the count.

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
BUDGET_YEARS = 5.0
WIDTH_FACTOR = 1.15
# shelf grid of the bound, in widened sigmas of the ratio at x_tol: step, reach above and below x_tol, and the
# stride of the candidate reference shelves
GRID_SIGMA = 0.01
# the certificate refines the reference shelf every REF_FINE_SIGMA widened sigmas within REF_FINE_REACH of each of
# its best grid candidates (the resolution of the dissertation's continuous check, Appendix C)
REF_FINE_SIGMA = 0.002
REF_FINE_REACH = 1.0
REACH_SIGMA = 40.0
BELOW_SIGMA = 80.0
REF_STRIDE = 5
# the bounds cover shelves up to this one, 40 dB above the receiver noise (a policy value, far above the shelf
# of any recorded frame). With no cap the bounds have no finite value: P_keep falls with the shelf to a floor
# above zero while s^n grows (module docstring). Any cap up to 1e5 gives the same bounds to within 1e-100 of
# the allowed moment
SHELF_CAP = 1e4
# the phase call, a pass/fail check that the DTV phase is random between days: a channel passes when
# s <= T_CALL * floor and fails otherwise
T_CALL = 1 / 0.886
PHASE_CALLS = ("pass", "fail")
# the coupling (2026-12-05): the survey averages SURVEY_PHASES independent phases, one per day of its one retained
# year, and the steady test takes the COUPLING_LEVEL quantile of their stacked power (policy values)
SURVEY_PHASES = 365
COUPLING_LEVEL = NormalDist().cdf(3.0)
# plausible ranges of the instrument inputs; a value outside is a units or file slip
PASSBAND_MAX = 1.05
NULL_RANGE = (0.9, 1.1)
SCHEMA = "pilotproxy-fixed-word-v10"
INPUT_SCHEMAS = {"coupling.json": "pilotproxy-coupling-v3", "second_test.json": "pilotproxy-second-test-v5",
                 "power_limits.json": "pilotproxy-power-limits-v1", "pilot_passband.json": "pilotproxy-pilot-passband-v1",
                 "null_level.json": "pilotproxy-null-level-v1", "noise_gain_ratio.json": "pilotproxy-noise-gain-ratio-v1",
                 "receiver.json": "pilotproxy-receiver-v1", "budget.json": "pilotproxy-budget-v1"}
INPUT_FILES = tuple(INPUT_SCHEMAS)


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def phase_call(s: float, floor: float) -> str:
    """Return the phase call of a channel from its temporal factor s and random-phase floor."""
    _positive(temporal_factor=s, temporal_floor=floor)
    return "pass" if s <= T_CALL * floor else "fail"


def steady_coupling(level: float | None = None, phases: int | None = None) -> float:
    """Return the steady coupling of a channel that passes the phase call: the `level` quantile of the power of
    the mean of `phases` random unit phasors, ln(1 / (1 - level)) / phases."""
    level = COUPLING_LEVEL if level is None else level
    phases = SURVEY_PHASES if phases is None else phases
    if type(phases) is not int or phases < 1:
        raise ValueError(f"the number of independent phases must be a positive integer, not {phases!r}")
    if not 0 < level < 1:
        raise ValueError(f"the coupling level must be in (0, 1), not {level!r}")
    return math.log(1.0 / (1.0 - level)) / phases


def coupling_rule(call: str, test: str, *, phases: int = SURVEY_PHASES,
                  level: float = COUPLING_LEVEL) -> dict[str, float]:
    """Return f_c, f_n and, for the remainder test, f_s of a channel from its phase call and test.

    The one place the coupling is set. A channel that passes the phase call has
    f_c = ln(1 / (1 - level)) / N_s and f_n = 1/N_s, with N_s the independent phases the survey averages; any
    other channel has f_c = 1, f_n = 1/N_s and, for the remainder test, f_s = 1 - 1/N_s.
    """
    if call not in PHASE_CALLS:
        raise ValueError(f"no coupling rule for the call {call!r}")
    if test not in SECOND_TEST_FIELDS:
        raise ValueError(f"test must be noise or remainder, not {test!r}")
    passes = call == "pass"
    rule = dict(coupling=steady_coupling(level, phases) if passes else 1.0, noise_fraction=1.0 / phases)
    if test == "remainder":
        rule["steady_fraction"] = steady_coupling(level, phases) if passes else 1.0 - 1.0 / phases
    return rule


def tolerated_shelf(*, power_limit: float, power_scale: float, coupling: float) -> float:
    """Return the kept shelf, in units of the noise density, at which f * power_scale * x^2 meets the limit."""
    _positive(power_limit=power_limit, power_scale=power_scale, coupling=coupling)
    if coupling > 1:
        raise ValueError("the coupling fraction is at most 1, its worst case")
    return math.sqrt(power_limit / (coupling * power_scale))


def allowance(criterion: float) -> float:
    """Return A = sqrt(1 + zeta^2) - 1, the growth of the error that a bias of zeta errors gives in quadrature, in
    the rationalised form, which does not cancel at a small zeta."""
    _positive(criterion=criterion)
    z2 = criterion**2
    return z2 / (math.sqrt(1.0 + z2) + 1.0)


def second_test_shelf(*, test: str, power_scale: float, power_limit: float, criterion: float,
                      growth_per_power: float, noise_fraction: float, bias_at_limit: float | None = None,
                      steady_fraction: float | None = None) -> float:
    """Return the shelf that the noise test or the remainder test tolerates, in the units of `tolerated_shelf`.

    Noise test: g <= A(zeta). Remainder test: (1 + g)^2 + (b f_s p / limit)^2 <= 1 + zeta^2, which needs the bias
    at the limit b and the steady fraction f_s; the noise test takes neither."""
    _positive(power_scale=power_scale, power_limit=power_limit, criterion=criterion,
              growth_per_power=growth_per_power, noise_fraction=noise_fraction)
    if noise_fraction > 1:
        raise ValueError("the noise fraction is at most 1")
    growth = growth_per_power * noise_fraction
    if test == "noise":
        return math.sqrt(allowance(criterion) / (growth * power_scale))
    if test != "remainder":
        raise ValueError(f"test must be noise or remainder, not {test!r}")
    if steady_fraction is None or not math.isfinite(steady_fraction) or steady_fraction < 0 or steady_fraction > 1:
        raise ValueError("the remainder test needs a steady fraction in [0, 1]")
    if bias_at_limit is None or not math.isfinite(bias_at_limit) or bias_at_limit < 0:
        raise ValueError("the remainder test needs a finite nonnegative bias at the limit")
    # (1 + growth p)^2 + (b steady p / limit)^2 = 1 + zeta^2 in the power p = power_scale x^2:
    # k p^2 + 2 growth p - zeta^2 = 0, whose positive root in the rationalised form does not cancel
    z2 = criterion**2
    k = growth**2 + (bias_at_limit * steady_fraction / power_limit) ** 2
    power = z2 / (growth + math.sqrt(growth**2 + k * z2))
    return math.sqrt(power / power_scale)


def bin_excess(shelf: float, *, pilot_passband: float, shelf_scale: float, windows: int = WINDOWS,
               scallop: float = WORST_SCALLOP) -> float:
    """Return the rise of the fine ratio in the pilot's bin for a shelf x on the sky."""
    _positive(pilot_passband=pilot_passband, shelf_scale=shelf_scale, windows=windows, scallop=scallop)
    if shelf < 0 or not math.isfinite(shelf):
        raise ValueError("shelf must be finite and nonnegative")
    return windows * scallop * pilot_passband * shelf / shelf_scale


def ratio_sigma(excess: float, *, inputs: int, reference_bins: int = REFERENCE_BINS) -> float:
    """Return the standard deviation, relative to the null level, of the fine ratio of a bin whose excess over the
    null is r, under the noise model: sigma^2 = [1 + 2 r + pi (1 + r)^2 / (4 R)] / N_in."""
    _positive(inputs=inputs, reference_bins=reference_bins)
    return math.sqrt((1.0 + 2.0 * excess + math.pi * (1.0 + excess) ** 2 / (4.0 * reference_bins)) / inputs)


def noise_flag_rate(eta_over_null: float, *, inputs: int, bins: int = REFERENCE_BINS,
                    width_factor: float = WIDTH_FACTOR) -> float:
    """Return the modeled share of noise-only frames whose peak exceeds the threshold.

    A Gaussian estimate over `bins` independent bins. The recorded control runs above this model, so it
    tells a word inside the noise from one clear of it, and is not a measured false-alarm rate.
    """
    z = (eta_over_null - 1.0) / (width_factor * ratio_sigma(0.0, inputs=inputs))
    return 1.0 - NormalDist().cdf(z) ** bins


def _shelf_sigma(shelves: Any, *, pilot_passband: float, noise_gain_ratio: float, shelf_scale: float, inputs: int,
                 windows: int, scallop: float, width_factor: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the excess r(s) = delta(s) / h_c over the null at the worst scallop and the widened standard
    deviation w sigma(r(s)), relative to the null."""
    excess = windows * scallop * pilot_passband * np.asarray(shelves, dtype=float) / shelf_scale / noise_gain_ratio
    sigma = width_factor * np.sqrt((1 + 2 * excess + math.pi * (1 + excess) ** 2 / (4 * REFERENCE_BINS)) / inputs)
    return excess, sigma


def keep_probability(shelves: Any, *, eta_over_null: float, pilot_passband: float, noise_gain_ratio: float,
                     shelf_scale: float, inputs: int, windows: int = WINDOWS, scallop: float = WORST_SCALLOP,
                     width_factor: float = WIDTH_FACTOR) -> np.ndarray:
    """Return the bound on the probability that a frame whose pilot is at each shelf is kept."""
    try:
        from scipy.special import ndtr
    except ImportError as error:  # scipy is in the testbench and test extras
        raise ImportError("fixed words need scipy: pip install 'pilotproxy[testbench]'") from error
    _positive(noise_gain_ratio=noise_gain_ratio)
    excess, sigma = _shelf_sigma(shelves, pilot_passband=pilot_passband, noise_gain_ratio=noise_gain_ratio,
                                 shelf_scale=shelf_scale, inputs=inputs, windows=windows, scallop=scallop,
                                 width_factor=width_factor)
    return ndtr((eta_over_null - 1 - excess) / sigma)


def kept_shelf_bound(word: int, tolerated: float, *, null_level: float, budget_years: float = BUDGET_YEARS,
                     power: int = 1, pilot_passband: float, noise_gain_ratio: float, shelf_scale: float, inputs: int,
                     windows: int = WINDOWS, scallop: float = WORST_SCALLOP,
                     width_factor: float = WIDTH_FACTOR) -> dict[str, float]:
    """Return min over x_ref in (0, x_tol] of x_ref^n + B L_n(x_ref; u) on the shelf grid, with its x_ref and peak.

    L_n(x_ref; u) = max over s >= x_ref of (s^n - x_ref^n) P_keep(s; u), with n = `power`. n = 1 bounds the mean
    shelf of the kept frames (the steady test), n = 2 its mean square (the noise and remainder tests, which add
    powers). The grid steps GRID_SIGMA widened sigmas at x_tol, from BELOW_SIGMA of them below x_tol to
    REACH_SIGMA above it, and every REF_STRIDE-th point up to x_tol is a candidate x_ref. The frames at shelves
    above x_ref are counted as kept with the probability keep_probability bounds, which holds at or above the
    threshold shelf. The inner maximum is sampled on the grid, so the result bounds the kept mean (square) only
    over the sampled shelves; certify_word bounds it over every shelf up to SHELF_CAP.
    """
    _positive(tolerated=tolerated, null_level=null_level, budget_years=budget_years)
    if power not in (1, 2):
        raise ValueError("power must be 1 (mean) or 2 (mean square)")
    geometry = dict(pilot_passband=pilot_passband, noise_gain_ratio=noise_gain_ratio, shelf_scale=shelf_scale,
                    inputs=inputs, windows=windows, scallop=scallop, width_factor=width_factor)
    eta_over_null = word / (null_level * Q16)
    _, sigma_tol = _shelf_sigma(tolerated, **geometry)
    # one widened sigma, in shelf
    one = float(sigma_tol) * shelf_scale * noise_gain_ratio / (windows * scallop * pilot_passband)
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


def certify_word(word: int, tolerated: float, *, null_level: float, budget_years: float = BUDGET_YEARS,
                 power: int = 1, pilot_passband: float, noise_gain_ratio: float, shelf_scale: float, inputs: int,
                 windows: int = WINDOWS, scallop: float = WORST_SCALLOP, width_factor: float = WIDTH_FACTOR,
                 candidates: int = 3, successor: bool = True, shelf_cap: float = SHELF_CAP) -> dict[str, float | None]:
    """Return a bound on the kept moment of `word`, and of its successor, that holds over every shelf up to
    `shelf_cap`.

    kept_shelf_bound samples the inner maximum on its grid, which can understate it between samples, and tries
    reference shelves only every REF_STRIDE grid points. For every x_ref > 0 the kept mean (square) is at most
    x_ref^n + B L_n(x_ref; u): frames below x_ref add at most x_ref^n, and those above add at most their leakage.
    Any x_ref therefore gives a valid bound, and the least over any set of reference shelves is one too; choosing
    them more finely only tightens it. Here the reference shelf is refined every REF_FINE_SIGMA widened sigmas
    within REF_FINE_REACH of each of the `candidates` grid references with the lowest sampled bound, down towards
    zero, and the `candidates` refined shelves with the lowest sampled bound are kept. At each of them the inner
    maximum of (s^n - x_ref^n) P_keep(s; u) over s >= x_ref is found over the continuum. P_keep is set to one
    below the threshold shelf s_t (argument of Phi above 0), where the model can understate the keep rate, so a
    reference below s_t is covered too: there the supremum is s_t^n - x_ref^n. Above s_t each stationary point is
    the bracketed root of the derivative between two grid shelves at which it changes sign, and an allowance of
    the root tolerance times the largest |derivative| on the grid is added. From the end of the grid to the cap
    P_keep is at most its value at the end of the grid, because it falls with the shelf, so the leakage there is at
    most (shelf_cap^n - x_ref^n) times that value. With no cap the maximum is infinite (module docstring). The
    least of these bounds bounds the kept mean (n = 1) or mean square (n = 2) from above, and is never above the
    same certificate on the grid's reference shelves alone.

    Returns bound and successor_bound (each x_ref^n + B max; successor_bound None unless `successor`),
    allowed = tolerated^n, and the reference shelf. A word is certified when bound <= allowed.
    """
    from scipy.optimize import brentq
    from scipy.special import ndtr

    _positive(tolerated=tolerated, null_level=null_level, budget_years=budget_years, shelf_cap=shelf_cap)
    if power not in (1, 2):
        raise ValueError("power must be 1 (mean) or 2 (mean square)")
    if shelf_cap <= tolerated:
        raise ValueError("shelf_cap must be above the tolerated shelf")
    geometry = dict(pilot_passband=pilot_passband, noise_gain_ratio=noise_gain_ratio, shelf_scale=shelf_scale,
                    inputs=inputs, windows=windows, scallop=scallop, width_factor=width_factor)
    slope = windows * scallop * pilot_passband / shelf_scale / noise_gain_ratio  # r(s) = slope * s
    _, sigma_tol = _shelf_sigma(tolerated, **geometry)
    one = float(sigma_tol) / slope
    step = GRID_SIGMA * one
    lo = max(step, tolerated - BELOW_SIGMA * one)
    shelves = np.arange(lo, tolerated + REACH_SIGMA * one, step)
    refs = np.flatnonzero(shelves <= tolerated)[::REF_STRIDE]
    fine_step = REF_FINE_SIGMA * one
    xtol = 1e-9 * step

    def bound_of(u: int) -> tuple[float, float]:
        eta_over_null = u / (null_level * Q16)
        threshold = max((eta_over_null - 1.0) / slope, 0.0)

        def keep(s):
            excess, sigma = _shelf_sigma(s, **geometry)
            z = (eta_over_null - 1.0 - excess) / sigma
            return np.where(np.asarray(s) < threshold, 1.0, ndtr(z)), excess, sigma, z

        def derivative(s, ref):
            p, excess, sigma, z = keep(s)
            dsigma = width_factor**2 * (2.0 + math.pi * (1.0 + excess) / (2.0 * REFERENCE_BINS)) * slope / (
                2.0 * sigma * inputs)
            dz = (-slope * sigma - (eta_over_null - 1.0 - excess) * dsigma) / sigma**2
            dp = np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi) * dz
            return power * np.asarray(s) ** (power - 1) * p + (np.asarray(s) ** power - ref**power) * dp

        p_grid = keep(shelves)[0]
        powers = shelves**power

        def sampled(ref: float) -> float:
            above = shelves >= ref
            return ref**power + budget_years * float(np.max((powers[above] - ref**power) * p_grid[above]))

        coarse = sorted((sampled(float(shelves[i])), float(shelves[i])) for i in refs)[:candidates]
        fine = {ref for _, ref in coarse}
        for _, ref in coarse:
            lo_ref = max(fine_step, ref - REF_FINE_REACH * one)
            fine.update(float(x) for x in np.arange(lo_ref, min(ref + REF_FINE_REACH * one, tolerated), fine_step))
        best = (np.inf, None)
        # the grid's own candidates are evaluated too, so refining never raises the bound
        exact = {ref for _, ref in coarse} | {ref for _, ref in sorted((sampled(r), r) for r in fine)[:candidates]}
        for ref in sorted(exact):
            peak = threshold**power - ref**power if ref < threshold else 0.0
            start = max(ref, threshold)
            s = np.concatenate([[start], shelves[shelves > start]])
            f = (s**power - ref**power) * keep(s)[0]
            d = derivative(s, ref)
            if d[-1] > 0:  # zero only where P_keep has underflowed
                raise ValueError("the leakage still rises at the end of the shelf grid")
            # beyond the grid: P_keep falls with the shelf, so it is at most its value at the last grid shelf
            tail = (shelf_cap**power - ref**power) * float(keep(s[-1])[0]) if shelf_cap > s[-1] else 0.0
            peak = max(peak, float(f.max()), tail)
            for k in np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)):
                root = brentq(lambda x: float(derivative(x, ref)), s[k], s[k + 1], xtol=xtol)
                peak = max(peak, float((root**power - ref**power) * keep(root)[0]))
            value = ref**power + budget_years * (peak + xtol * float(np.abs(d).max()))
            if value < best[0]:
                best = (value, ref)
        return best

    bound, reference = bound_of(word)
    after = bound_of(word + 1)[0] if successor else None
    return dict(bound=bound, successor_bound=after, allowed=tolerated**power, reference_shelf=reference)


def check_certified(channel: int, row: Mapping[str, Any], *, shelf_scale: float, inputs: int, windows: int = WINDOWS,
                    scallop: float = WORST_SCALLOP) -> None:
    """Refuse a word row whose word the certificate rejects, naming the channel, the test and the ratio of the
    certified bound to the allowed moment. The grid of kept_shelf_bound proposes the word; this decides it."""
    given = dict(null_level=row["null_level"], budget_years=row["budget_years"], pilot_passband=row["pilot_passband"],
                 noise_gain_ratio=row["noise_gain_ratio"], shelf_scale=shelf_scale, inputs=inputs,
                 width_factor=row["width_factor"], windows=windows, scallop=scallop, successor=False)
    tests = [("steady (mean)", row["steady_tolerated_shelf"], 1)]
    if row["second_tolerated_shelf"] is not None:
        tests.append((f"{row['second_test']} (mean square)", row["second_tolerated_shelf"], 2))
    for name, shelf, power in tests:
        result = certify_word(row["word_q16"], shelf, power=power, **given)
        if result["bound"] > result["allowed"]:
            raise ValueError(f"channel {channel}: word {row['word_q16']} fails the certificate of the {name} test, "
                             f"{result['bound'] / result['allowed']:.9f} of the allowed moment")


def loosest_word(steady: float, *, second: float | None = None, null_level: float,
                 budget_years: float = BUDGET_YEARS, pilot_passband: float, noise_gain_ratio: float,
                 shelf_scale: float, inputs: int, windows: int = WINDOWS, scallop: float = WORST_SCALLOP,
                 width_factor: float = WIDTH_FACTOR) -> int:
    """Return the largest integer word u whose bounds hold, by bisection.

    The mean bound must be within the steady shelf and, when a second-test shelf is given, the mean-square
    bound within its square. The search runs from 20 widened sigmas below the mean of a pilot at
    x_tol = min(steady, second) to 5 above it.
    """
    geometry = dict(pilot_passband=pilot_passband, noise_gain_ratio=noise_gain_ratio, shelf_scale=shelf_scale,
                    inputs=inputs, windows=windows, scallop=scallop, width_factor=width_factor)
    tolerated = steady if second is None else min(steady, second)

    def safe(word: int) -> bool:
        ok = kept_shelf_bound(word, steady, null_level=null_level, budget_years=budget_years,
                              **geometry)["bound"] <= steady
        return ok and (second is None or kept_shelf_bound(word, second, null_level=null_level,
                                                          budget_years=budget_years, power=2,
                                                          **geometry)["bound"] <= second**2)

    excess, sigma = (float(v) for v in _shelf_sigma(tolerated, **geometry))
    lo = max(1, math.floor(null_level * Q16 * (1 + excess - 20 * sigma)))
    hi = math.ceil(null_level * Q16 * (1 + excess + 5 * sigma))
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


SECOND_TEST_FIELDS = {"noise": {"test", "criterion", "growth_per_power", "noise_fraction"},
                      "remainder": {"test", "criterion", "bias_at_limit", "growth_per_power", "noise_fraction",
                                    "steady_fraction"}}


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
               noise_gain_ratio: float, shelf_scale: float, inputs: int, second_test: Mapping[str, Any] | None,
               windows: int = WINDOWS,
               scallop: float = WORST_SCALLOP, budget_years: float = BUDGET_YEARS,
               width_factor: float = WIDTH_FACTOR) -> dict[str, Any]:
    """Return the fixed word of one channel with every quantity that set it.

    `second_test` holds the inputs of the noise or remainder test (see the module docstring). The word is the
    loosest one whose mean bound stays within the steady shelf x_s and whose mean-square bound stays within
    x_2^2, x_2 the second-test shelf. With `second_test=None` the steady test alone sets the word.
    `noise_gain_ratio` is h_c (1 + eps_min), the noise gain at the target over that at the references times the
    lowest bin null of the band, of which `null_level` mu_c = mu_0 h_c (1 + eps_min) is a part.
    """
    _positive(null_level=null_level, budget_years=budget_years, pilot_passband=pilot_passband, shelf_scale=shelf_scale,
              windows=windows, scallop=scallop, noise_gain_ratio=noise_gain_ratio)
    if not NULL_RANGE[0] <= noise_gain_ratio <= NULL_RANGE[1]:
        raise ValueError(f"noise_gain_ratio {noise_gain_ratio} is outside {NULL_RANGE}")
    if type(inputs) is not int or inputs < 1:
        raise ValueError("inputs must be a positive integer")
    if pilot_passband > PASSBAND_MAX:
        raise ValueError(f"pilot_passband {pilot_passband} is above {PASSBAND_MAX}: not a passband factor")
    if not NULL_RANGE[0] <= null_level <= NULL_RANGE[1]:
        raise ValueError(f"null_level {null_level} is outside {NULL_RANGE}")
    if not isinstance(width_factor, (int, float)) or not math.isfinite(width_factor) or width_factor < 1:
        raise ValueError("width_factor must be finite and at least 1")
    test = None if second_test is None else _second_test(second_test, -1)
    if test is not None and not 0 < test["criterion"] <= 1:
        raise ValueError(f"criterion {test['criterion']} is outside (0, 1]: the bias is held at most at one error")
    if test is not None and test["test"] == "remainder" and not 0 < test["bias_at_limit"] <= 1:
        raise ValueError(f"bias_at_limit {test['bias_at_limit']} is outside (0, 1]: b is at most one error")
    limit_shelf = tolerated_shelf(power_limit=power_limit, power_scale=power_scale, coupling=1.0)
    steady = tolerated_shelf(power_limit=power_limit, power_scale=power_scale, coupling=coupling)
    second = math.inf if test is None else second_test_shelf(power_scale=power_scale, power_limit=power_limit, **test)
    shelf = min(steady, second)
    binding = "steady" if steady <= second else test["test"]
    geometry = dict(pilot_passband=pilot_passband, noise_gain_ratio=noise_gain_ratio, shelf_scale=shelf_scale,
                    inputs=inputs, windows=windows, scallop=scallop, width_factor=width_factor)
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
                noise_gain_ratio=float(noise_gain_ratio), noise_flag_rate=noise_flag_rate(eta_over_null, inputs=inputs, width_factor=width_factor),
                budget_years=float(budget_years), width_factor=float(width_factor))


def fixed_words(*, limits: Mapping[int, float], power_scales: Mapping[int, float], coupling: Mapping[int, float],
                pilot_passband: Mapping[int, float], null_level: Mapping[int, float],
                noise_gain_ratio: Mapping[int, float], shelf_scale: float, inputs: int,
                second_test: Mapping[int, Mapping[str, Any]] | None, **policy: Any) -> dict[str, Any]:
    """Return the fixed word of every channel that has a checked limit, each certified (check_certified).

    Every channel needs its own coupling, passband factor, null level, noise-gain ratio and second test. None is defaulted:
    a missing coupling would otherwise fall to a value that nobody measured. `second_test=None` sets every
    word by the steady test alone.
    """
    channels: dict[int, dict[str, Any]] = {}
    for channel in sorted(limits):
        for name, given in (("power_scales", power_scales), ("coupling", coupling),
                            ("pilot_passband", pilot_passband), ("null_level", null_level),
                            ("noise_gain_ratio", noise_gain_ratio)):
            if channel not in given or given[channel] is None:
                raise ValueError(f"channel {channel} has no {name} entry")
        test = None if second_test is None else _second_test(second_test.get(channel), channel)
        try:
            channels[channel] = fixed_word(
                power_limit=limits[channel], power_scale=power_scales[channel], coupling=coupling[channel],
                pilot_passband=pilot_passband[channel], null_level=null_level[channel],
                noise_gain_ratio=noise_gain_ratio[channel], shelf_scale=shelf_scale,
                inputs=inputs, second_test=test, **policy)
        except ValueError as error:
            raise ValueError(f"channel {channel}: {error}") from error
        check_certified(channel, channels[channel], shelf_scale=shelf_scale, inputs=inputs,
                        **{k: v for k, v in policy.items() if k in ("windows", "scallop")})
    return dict(schema=SCHEMA, inputs=inputs, shelf_scale=float(shelf_scale), channels=channels)


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate keys: {sorted(k for k in set(keys) if keys.count(k) > 1)}")
    return dict(pairs)


def read_input(path: Path) -> dict[str, Any]:
    """Return one input file, refusing a wrong schema or a duplicate key."""
    path = Path(path)
    given = json.loads(path.read_text(), object_pairs_hook=_unique_pairs)
    want = INPUT_SCHEMAS[path.name]
    if not isinstance(given, dict) or given.get("schema") != want or not isinstance(given.get("channels"), dict):
        raise ValueError(f"{path} is not a {want} file with a channels object; write it with "
                         "tools/build_fixed_word_inputs.py")
    return given


def _by_channel(given: Mapping[str, Any], name: str) -> dict[int, Any]:
    rows: dict[int, Any] = {}
    for key, value in given["channels"].items():
        if not key.isdigit() or key != str(int(key)):
            raise ValueError(f"{name}: channel key {key!r} is not a plain channel number")
        rows[int(key)] = value
    return rows


def check_coupling_rule(coupling: Mapping[int, Mapping[str, Any]], second: Mapping[int, Mapping[str, Any]]) -> None:
    """Refuse a channel whose call, coupling or fractions are not those of the coupling rule.

    The call is recomputed from the temporal factor and floor, and f_c, f_n and f_s from N. A channel that
    passes takes the noise test, and one that fails the remainder test.
    """
    for channel, given in coupling.items():
        where = f"channel {channel}"
        call = phase_call(given["temporal_factor"], given["temporal_floor"])
        if given["class"] != call:
            raise ValueError(f"{where}: coupling.json calls {given['class']}, the rule calls {call}")
        if channel not in second:
            raise ValueError(f"{where} has no second test")
        test = second[channel].get("test")
        expected = "noise" if call == "pass" else "remainder"
        if test != expected:
            raise ValueError(f"{where} has the phase call {call} and takes the {expected} test, not {test!r}")
        if given.get("survey_phases") != SURVEY_PHASES or given.get("coupling_level") != COUPLING_LEVEL:
            raise ValueError(f"{where}: coupling.json has N_s {given.get('survey_phases')!r} and level "
                             f"{given.get('coupling_level')!r}, not the policy values {SURVEY_PHASES} and {COUPLING_LEVEL}")
        rule = coupling_rule(call, test)
        if given["coupling"] != rule["coupling"] or given.get("noise_fraction") != rule["noise_fraction"]:
            raise ValueError(f"{where}: coupling.json has f_c {given['coupling']!r}, f_n "
                             f"{given.get('noise_fraction')!r}; the rule gives {rule['coupling']!r}, "
                             f"{rule['noise_fraction']!r}")
        for field in ("noise_fraction", "steady_fraction"):
            if field in rule and second[channel].get(field) != rule[field]:
                raise ValueError(f"{where}: second_test.json {field} {second[channel].get(field)!r}, the rule "
                                 f"gives {rule[field]!r}")


def check_archive_result(channel: int, result: Mapping[str, Any]) -> None:
    """Refuse an archive result (budget.json) that is not a strict, self-consistent record.

    within_budget is a JSON boolean, kappa a kept fraction in [0, 1], and cost_years null exactly when kappa is
    0, otherwise finite and positive; within_budget holds exactly when the cost is at most BUDGET_YEARS. The cost
    (1 + g)^2 / kappa is at least 1 (g >= 0, kappa <= 1), so a zero cost is refused: even a word that keeps every
    frame costs (1 + g)^2.
    """
    where = f"budget.json channel {channel}"
    flag, cost, kappa = result.get("within_budget"), result.get("cost_years"), result.get("kappa")
    if type(flag) is not bool:
        raise ValueError(f"{where}: within_budget must be true or false, not {flag!r}")
    if type(kappa) not in (int, float) or not 0 <= kappa <= 1:
        raise ValueError(f"{where}: kappa must be a kept fraction in [0, 1], not {kappa!r}")
    if cost is None:
        if kappa != 0:
            raise ValueError(f"{where}: no cost_years at kappa {kappa}")
    elif type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0 or kappa == 0:
        raise ValueError(f"{where}: cost_years must be finite and positive at a kappa above 0, not {cost!r}")
    if flag != (cost is not None and cost <= BUDGET_YEARS):
        raise ValueError(f"{where}: within_budget {flag} does not follow from cost_years {cost} and the budget "
                         f"of {BUDGET_YEARS} years")


def archive_cost(kappa: float, row: Mapping[str, Any], second: Mapping[str, Any], power_scale: float) -> float:
    """Return the observing cost (1 + g)^2 / kappa in years of a word row, with g = G f_n P_s max(x_tol^2, M_2) the
    error growth of its second test at the tolerated shelf, or at the mean-square bound where that is larger (the
    dissertation's scripts/analytic_archive.py and analytic_words.py growth_power)."""
    square = row["tolerated_shelf"] ** 2
    if row.get("kept_mean_square_bound") is not None:
        square = max(square, row["kept_mean_square_bound"])
    growth = second["growth_per_power"] * second["noise_fraction"] * power_scale * square
    return (1 + growth) ** 2 / kappa


def words_from_inputs(directory: str | Path, *, inputs: int, worst_case: bool = False,
                      table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the fixed words of the channels of an inputs directory, with the SHA-256 of every input.

    The directory holds INPUT_FILES as tools/build_fixed_word_inputs.py writes them. Every file's schema is
    checked, and the coupling rule is recomputed from the call (the temporal factor and floor) and the policy
    values. With ``worst_case`` every channel takes the coupling of a failed phase call, f_c = 1, with its second
    test kept, so no worst-case word is looser than the rule's; bind-fixed-words refuses that table unless
    asked for. The table carries the receiver of the weights, each
    channel's mu_0 and the archive result of its word, which bind-fixed-words checks, and ``table_sha256``,
    the digest of everything else in it.
    """
    from pilotproxy.channel_table import (
        SHELF,
        load_table,
        packaged_table_sha256,
        power_scale,
    )

    if type(inputs) is not int or inputs < 1:
        raise ValueError("inputs must be a positive integer")
    directory = Path(directory)
    files = {name: read_input(directory / name) for name in INPUT_FILES}
    rows = {name: _by_channel(given, name) for name, given in files.items()}
    receiver, budget = files["receiver.json"], files["budget.json"]
    if inputs > receiver["num_input_streams"]:
        raise ValueError(f"{inputs} summed inputs is more than the {receiver['num_input_streams']} input streams of "
                         f"{receiver['receiver_profile_id']}")
    if budget["budget_years"] != BUDGET_YEARS:
        raise ValueError(f"budget.json is for a budget of {budget['budget_years']} years, not {BUDGET_YEARS}")
    limits = {c: float(v) for c, v in rows["power_limits.json"].items()}
    coupling_rows, second = rows["coupling.json"], rows["second_test.json"]
    check_coupling_rule(coupling_rows, second)
    coupling = {c: v["coupling"] for c, v in coupling_rows.items()}
    second_tests: dict[int, Any] | None = second
    if worst_case:
        # every channel as one that fails the phase call, with its second test kept: never looser than the rule
        coupling = {c: 1.0 for c in limits}
        second_tests = {c: {**v, **{k: x for k, x in coupling_rule("fail", v["test"]).items() if k != "coupling"}}
                        for c, v in second.items()}
    source = load_table() if table is None else table
    try:
        scales = {c: power_scale(source, c) for c in limits}
    except ValueError as error:
        raise ValueError(f"power scale: {error}") from error
    mu0, archive = rows["receiver.json"], rows["budget.json"]
    gains = rows["noise_gain_ratio.json"]
    for channel in limits:
        if channel not in mu0:
            raise ValueError(f"channel {channel} has no mu_0 in receiver.json")
        if channel not in gains or channel not in rows["null_level.json"]:
            raise ValueError(f"channel {channel} has no noise_gain_ratio or null_level entry")
        # the null level is mu_0 h_c (1 + eps_min)
        if not math.isclose(rows["null_level.json"][channel], mu0[channel]["null_power_ratio"] * gains[channel],
                            rel_tol=1e-12):
            raise ValueError(f"channel {channel}: null_level is not mu_0 times noise_gain_ratio")
    words = fixed_words(limits=limits, power_scales=scales, coupling=coupling,
                        pilot_passband=rows["pilot_passband.json"], null_level=rows["null_level.json"],
                        noise_gain_ratio=gains, shelf_scale=SHELF, inputs=inputs, second_test=second_tests)
    for channel, result in archive.items():
        check_archive_result(channel, result)
    for channel, row in words["channels"].items():
        row["mu_0"] = float(mu0[channel]["null_power_ratio"])
        result = archive.get(channel)
        # the archive result applies only to the word it was read at, and its cost only to the growth it was
        # computed at: a cost that the inputs no longer give is stale
        applies = not worst_case and result is not None and result["word_q16"] == row["word_q16"]
        if applies and result["cost_years"] is not None:
            again = archive_cost(result["kappa"], row, second[channel], scales[channel])
            applies = math.isclose(again, result["cost_years"], rel_tol=1e-12)
        row["within_budget"] = result["within_budget"] if applies else None
        row["cost_years"] = result["cost_years"] if applies else None
    words["worst_case"] = bool(worst_case)
    words["receiver"] = {k: receiver[k] for k in ("receiver_profile_id", "receiver_profile_sha256", "num_input_streams")}
    words["input_sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in INPUT_FILES}
    words["input_sha256"]["tolerance_table.json"] = (packaged_table_sha256() if table is None
                                                     else table_digest(dict(table)))
    words["table_sha256"] = table_digest(words)
    return words


ROW_FIELDS = frozenset({
    "word_q16", "eta", "eta_over_null", "shelf_limit", "tolerated_shelf", "tolerated_over_limit",
    "steady_tolerated_shelf", "second_tolerated_shelf", "second_test", "binding_test", "reference_shelf",
    "reference_over_steady", "leakage", "leakage_peak_shelf", "kept_shelf_bound", "kept_mean_square_bound",
    "rms_bound_over_second", "mean_square_reference_shelf", "set_by", "bin_excess_at_tolerated",
    "detection_probability_at_tolerated", "coupling", "pilot_passband", "null_level", "noise_gain_ratio",
    "noise_flag_rate",
    "budget_years", "width_factor", "mu_0", "within_budget", "cost_years"})
TABLE_FIELDS = frozenset({"schema", "inputs", "shelf_scale", "channels", "worst_case", "receiver", "input_sha256",
                          "table_sha256"})


def table_digest(table: Mapping[str, Any]) -> str:
    """Return the SHA-256 of a word table without its own ``table_sha256``, in canonical JSON."""
    content = json.loads(json.dumps({k: v for k, v in table.items() if k != "table_sha256"}, allow_nan=False))
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()
