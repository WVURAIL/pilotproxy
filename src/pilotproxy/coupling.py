# coding=utf-8
"""Coupling of a kept DTV residual to the science data, and the phase test of a random daily phase.

The coupling f_c is the fraction of the kept DTV power that reaches the forecast. `fixed_word.coupling_rule`
sets it; this module holds the estimators behind that rule and the test that decides which branch a channel
takes. Every function takes plain arrays and reads no file.

Notation. A redundant group b collects the n_b baselines (input pairs) of one separation. Its group visibility
in sample t (a capture, a day) is G_bt = sum_{k in b} V_kt, and its unit phasor is u_bt = G_bt / |G_bt|. Arrays
of group visibilities have the shape (n_samples, n_groups). A zero entry marks a group with no live pair in that
sample and is left out of that group's sums.

1. Geometry. The redundant average of a group gives

       gamma_b = |sum_{k in b} V_k| / sum_{k in b} w_k,      w_k = sqrt(e_s e_s'),

   with e_s and e_s' the pilot excesses of the two inputs of pair k (`redundant_coupling`). For a steady pilot
   |V_k| = w_k, and the magnitude of a mean of phasors cannot exceed the mean of their magnitudes, so gamma_b <= 1.
   A plane wave from any direction gives every copy of a baseline one phase and reaches 1, so the rule takes
   gamma = 1. Random phases give the rms value
   sqrt(sum_k w_k^2) / sum_k w_k, 1/sqrt(n_b) for equal excesses (the floor). A capture's coupling is the median
   of gamma_b over the groups of at least MIN_PAIRS pairs (`capture_coupling`), and a channel's is the upper
   quartile over its captures (`channel_coupling`). The rule does not credit this loss.

2. Random phase over the survey. With one independent, uniform DTV phase per day and equal weights, the survey
   holds the mean of N_s unit phasors. For large N_s, 2 N_s |mean|^2 tends to chi^2 with two degrees of freedom,
   the law of the Rayleigh test of uniformity (Mardia & Jupp 2000, Sec. 6.3), so |mean|^2 is close to
   exponential with mean 1/N_s and its quantile at probability P_c is ln[1/(1 - P_c)] / N_s
   (`fixed_word.steady_coupling`). `stacked_power_quantile` gives the exact quantile by simulation, which lies
   slightly below. P_c = Phi(3), one-sided 3 sigma (Navas et al. 2024, Table 40.1).

3. The temporal factor and the phase test. For group b, live in N_b of the samples,

       s_b = (1/N_b) |sum_t u_bt|,

   the mean resultant length of directional statistics (Mardia & Jupp 2000). It measures how far the phases of
   the group agree, with each sample at unit weight, and is the fraction of the group visibility that survives
   the average in time when the samples have equal amplitudes. It is 1 for a stable phase. For N independent
   uniform phases its mean square is exactly 1/N, its mean tends to sqrt(pi) / (2 sqrt(N)) ~
   FLOOR_FACTOR / sqrt(N) (the floor) and its median to sqrt(ln 2 / N) ~ 0.83/sqrt(N) for large N, from the
   chi^2 law above. A group live in one sample has s_b = 1 whatever its phase, so a group enters only when it is
   live in at least MIN_SAMPLES samples. The temporal factor s_c of a channel is the median of s_b over the
   groups of at least MIN_PAIRS pairs, and <s_b^2> is the mean of s_b^2 over the same groups weighted by n_b,
   1/N for random phases (`temporal_factor`). The phase test finds a channel noise-like when s_c is at most the
   median over the groups of the rms value 1/sqrt(N_b),

       s_c <= floor / FLOOR_FACTOR,       1 / sqrt(N) when the median group is live in all N samples,

   (`phase_test`, the decision of `fixed_word.phase_call`). A steady part of mean resultant length s_0 raises the
   expected s_b^2 to 1/N + (1 - 1/N) s_0^2 (`random_phase_power`), so a steady part with more than about 1/N of
   the power tends to raise s_c above the cutoff. The cutoff is a screening rule with no stated false-pass rate:
   the second-moment formula does not calibrate a median over groups that share inputs.
   (N <s_b^2> - 1) / (N - 1) estimates s_0^2 (`steady_fraction`).

4. Effective number of phases. With unit phasors D_bd of whole days (`block_phasors`), the pair coherence of
   days d and d' is C_dd' = sum_b n_b Re(D_bd conj D_bd') / sum_b n_b over the groups live on both days
   (`pair_coherence`); the day blocks keep the many captures of one night from counting as independent phases.
   Two days with no group live on both have no measured coherence (NaN), which is not a coherence of zero, and
   they enter no mean. Let rho_short be the mean coherence over day pairs 1 to SHORT_LAG_DAYS days apart and
   rho_long over pairs further apart (`lag_coherence`), each set to zero when negative. The long class pools
   every longer lag, later years included, unless `long_max` ends it (364 days keeps the lags a survey of one
   year holds). The mean power of N_s consecutive correlated unit phasors of equal weight is
   (1/N_s^2) sum_{d,d'} rho(|d - d'|) = 1/N_eff, with N_s terms at lag 0 and 2 (N_s - k) at lag k, so

       N_eff = N_s / [1 + 2 sum_{k=1}^{N_s-1} (1 - k/N_s) rho_k]

   (`effective_phases`). N_eff fixes that mean power only. The quantile of the stacked power also depends on the
   law of the phases, so scaling f_c, a quantile, by N_s / N_eff as the rule scales f_n is a model, the
   exponential law of independent phases with N_eff in place of N_s. A bootstrap over days gives the range of
   N_eff, each draw with its own rho_short and rho_long (`effective_phases_range`).

These are the estimators of the dissertation's coupling appendix (its temporal factor, phase test, day blocks
and N_eff with its range), with the same arithmetic. Two cases that the dissertation's records do not hold are
treated differently. A group live in one sample is left out here, where the dissertation counts it with
s_b = 1. Two days with no group live on both have no coherence here, where the dissertation counts zero. The
redundant grouping of an instrument (CHIME's stack_chime_in_cyl in kotekan) and the reading of captures are the
caller's.

References: Mardia, K. V. & Jupp, P. E. 2000, Directional Statistics (Chichester: Wiley); Navas, S. et al.
(Particle Data Group) 2024, Phys. Rev. D 110, 030001.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from pilotproxy.fixed_word import COUPLING_LEVEL, SURVEY_PHASES, T_CALL, phase_call

# mean of the random-phase mean resultant length times sqrt(N): sqrt(pi)/2 = 0.88623, to three decimals as in the
# dissertation's records; the phase test's cutoff floor * T_CALL is then 1/sqrt(N)
FLOOR_FACTOR = 0.886
# a group enters the temporal factor and the capture coupling with at least this many pairs (the dissertation's
# choice, a policy value)
MIN_PAIRS = 4
# a group enters the temporal factor when it is live in at least this many samples: with one, s_b = 1 whatever
# the phase, which is no measurement
MIN_SAMPLES = 2
# the short class of day lags, 1 day to 3 months, the third lag class of the dissertation's pair coherence
SHORT_LAG_DAYS = 91
# the simulation of `stacked_power_quantile`
QUANTILE_DRAWS = 400_000
QUANTILE_CHUNKS = 20
QUANTILE_SEED = 1
# the bootstrap over days of `effective_phases_range`
BOOTSTRAP_DRAWS = 1000


def _complex_2d(g: np.ndarray, name: str) -> np.ndarray:
    g = np.asarray(g)
    if g.ndim != 2:
        raise ValueError(f"{name} must have the shape (n_samples, n_groups)")
    return g.astype(np.complex128, copy=False)


def _group_mask(n_pairs: np.ndarray, n_groups: int, groups: np.ndarray | None, min_pairs: int) -> np.ndarray:
    n_pairs = np.asarray(n_pairs)
    if n_pairs.shape != (n_groups,):
        raise ValueError(f"n_pairs must have one entry per group ({n_groups})")
    keep = n_pairs >= min_pairs
    if groups is not None:
        groups = np.asarray(groups, dtype=bool)
        if groups.shape != (n_groups,):
            raise ValueError(f"groups must be a boolean mask of {n_groups} groups")
        keep = keep & groups
    return keep


def unit_phasors(g: np.ndarray) -> np.ndarray:
    """Return G / |G| elementwise, with zero left at zero (a group with no live pair)."""
    g = np.asarray(g)
    return g / np.where(np.abs(g) > 0, np.abs(g), 1)


def mean_resultant_length(g: np.ndarray, *, unit: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return s_b and its random-phase floor for each group of g (n_samples, n_groups).

    With unit=True each sample enters as its unit phasor, s_b = |sum_t u_bt| / N_b, N_b the samples in which the
    group is live. With unit=False each enters with its amplitude, s_b = |sum_t G_bt| / sum_t |G_bt|. The floor
    is FLOOR_FACTOR sqrt(sum_t |g_bt|^2) / sum_t |g_bt|, FLOOR_FACTOR / sqrt(N_b) for unit phasors. A group
    live in no sample gives NaN.
    """
    g = _complex_2d(g, "g")
    if unit:
        g = unit_phasors(g)
    a = np.abs(g).sum(0)
    live = a > 0
    s = np.full(a.shape, np.nan)
    floor = np.full(a.shape, np.nan)
    s[live] = np.abs(g.sum(0))[live] / a[live]
    floor[live] = FLOOR_FACTOR * np.sqrt((np.abs(g) ** 2).sum(0))[live] / a[live]
    return s, floor


@dataclass(frozen=True)
class TemporalFactor:
    """The temporal factor of a channel over `samples` samples and `groups` groups."""

    s: float          # median s_b over the groups, s_c
    floor: float      # median random-phase floor over the groups
    s2_mean: float    # mean of s_b^2 over the groups weighted by n_b, <s_b^2>
    samples: int      # N, the samples averaged
    groups: int       # the groups that entered


@dataclass(frozen=True)
class PhaseTest(TemporalFactor):
    """The phase test of a channel: its temporal factor and the decision."""

    call: str         # "pass" (noise-like, s <= floor/FLOOR_FACTOR) or "fail"

    @property
    def s_sqrt_n(self) -> float:
        """s_c over its cutoff T_CALL floor: at most 1 on a channel that passes and above 1 on one that fails.
        It is s_c sqrt(N) when the median group is live in all N samples."""
        return self.s / (T_CALL * self.floor)


def temporal_factor(g: np.ndarray, n_pairs: np.ndarray, *, groups: np.ndarray | None = None,
                    min_pairs: int = MIN_PAIRS, min_samples: int = MIN_SAMPLES, unit: bool = True) -> TemporalFactor:
    """Return s_c, its floor and <s_b^2> of group visibilities g (n_samples, n_groups).

    n_pairs is the pair count n_b of each group; a group enters when it has at least min_pairs pairs, is in the
    optional boolean mask `groups` and is live in at least min_samples samples. unit selects unit phasors (the
    rule) or amplitude weights, as in `mean_resultant_length`. With no such group there is nothing to measure,
    and the call raises instead of returning a factor.
    """
    g = _complex_2d(g, "g")
    if min_samples < 2:
        raise ValueError("min_samples must be at least 2: one sample has s_b = 1 whatever its phase")
    keep = _group_mask(n_pairs, g.shape[1], groups, min_pairs)
    s_b, floor_b = mean_resultant_length(g, unit=unit)
    ok = keep & ((np.abs(g) > 0).sum(0) >= min_samples)
    if not ok.any():
        raise ValueError(f"no group is live in at least {min_samples} samples: the temporal factor has no data")
    s = s_b[ok]
    w = np.asarray(n_pairs)[ok]
    return TemporalFactor(s=float(np.median(s)), floor=float(np.median(floor_b[ok])),
                          s2_mean=float(np.sum(w * s**2) / np.sum(w)), samples=int(g.shape[0]), groups=int(ok.sum()))


def phase_test(g: np.ndarray, n_pairs: np.ndarray, *, groups: np.ndarray | None = None,
               min_pairs: int = MIN_PAIRS, min_samples: int = MIN_SAMPLES) -> PhaseTest:
    """Return the phase test of group visibilities g (n_samples, n_groups): pass when s_c <= floor/FLOOR_FACTOR.

    The temporal factor uses unit phasors. Its samples may be captures, or blocks from `block_phasors`. Too few
    live samples give no call: `temporal_factor` raises.
    """
    t = temporal_factor(g, n_pairs, groups=groups, min_pairs=min_pairs, min_samples=min_samples, unit=True)
    return PhaseTest(**vars(t), call=phase_call(t.s, t.floor))


def random_phase_power(steady_length: float, samples: int) -> float:
    """Return E[s_b^2] = 1/N + (1 - 1/N) s_0^2 for N phases with a steady part of mean resultant length s_0."""
    if samples < 1:
        raise ValueError("samples must be at least 1")
    return 1.0 / samples + (1.0 - 1.0 / samples) * steady_length**2


def steady_fraction(s2_mean: float, samples: int) -> float:
    """Return (N <s_b^2> - 1) / (N - 1), the estimate of s_0^2 that inverts `random_phase_power`."""
    if samples < 2:
        raise ValueError("samples must be at least 2")
    return (samples * s2_mean - 1) / (samples - 1)


def block_phasors(u: np.ndarray, keys: Sequence[int]) -> tuple[np.ndarray, list[int]]:
    """Return one unit phasor per block and the sorted block keys.

    u holds the unit phasors of the samples (n_samples, n_groups), from `unit_phasors`. Those that share a key (a
    day number, a week) are summed, and the block phasor is that sum over its magnitude, so a block of many
    samples counts once.
    """
    u = _complex_2d(u, "u")
    keys = np.asarray(keys)
    if keys.shape != (u.shape[0],):
        raise ValueError("keys must give one block per sample")
    blocks = sorted(set(keys.tolist()))
    return unit_phasors(np.stack([u[np.flatnonzero(keys == b)].sum(0) for b in blocks])), blocks


def pair_coherence(u: np.ndarray, n_pairs: np.ndarray, *, groups: np.ndarray | None = None,
                   min_pairs: int = MIN_PAIRS) -> np.ndarray:
    """Return C_ij = sum_b n_b Re(u_bi conj u_bj) / sum_b n_b over the groups live in both samples.

    u holds unit phasors (n_samples, n_groups), from `unit_phasors` or `block_phasors`. For N samples with every
    group live in all, <s_b^2> = 1/N + (N - 1)/N mean_{i != j} C_ij. Two samples with no group live in both
    have no measured coherence, and their entry is NaN, not zero.
    """
    u = _complex_2d(u, "u")
    keep = _group_mask(n_pairs, u.shape[1], groups, min_pairs)
    n_pairs = np.asarray(n_pairs)
    live = keep[None, :] & (np.abs(u) > 0)
    weighted = np.where(live, u, 0) * np.sqrt(n_pairs)[None, :]
    shared = (live * n_pairs[None, :]).astype(float) @ live.T.astype(float)
    return np.where(shared > 0, (weighted @ weighted.conj().T).real / np.maximum(shared, 1), np.nan)


@dataclass(frozen=True)
class LagCoherence:
    """Mean pair coherence over short and long day lags, None where a class holds no measured pair. The pair
    counts are of the measured pairs."""

    rho_short: float | None
    pairs_short: int
    rho_long: float | None
    pairs_long: int


def lag_coherence(c: np.ndarray, days: Sequence[int], *, short: int = SHORT_LAG_DAYS, long_max: int | None = None,
                  pick: np.ndarray | None = None) -> LagCoherence:
    """Return the mean of C over day pairs 1 to `short` days apart and over pairs further apart.

    days are integer day numbers of the rows of c. The long class holds every lag above `short`, later years
    included, or the lags up to `long_max` days when that is given. pick, a bootstrap draw of row indices,
    restricts the pairs to those rows; a pair of a day with its own copy (lag 0) is left out, and so is a pair
    with no measured coherence (NaN in c).
    """
    c = np.asarray(c)
    days = np.asarray(days)
    if long_max is not None and long_max <= short:
        raise ValueError("long_max must exceed short")
    idx = np.arange(len(days)) if pick is None else np.asarray(pick)
    i, j = np.triu_indices(len(idx), 1)
    i, j = idx[i], idx[j]
    lag = np.abs(days[i] - days[j])
    keep = (lag > 0) & np.isfinite(c[i, j])
    cij, lag = c[i, j][keep], lag[keep]
    s, lo = lag <= short, (lag > short) if long_max is None else (lag > short) & (lag <= long_max)
    return LagCoherence(rho_short=float(cij[s].mean()) if s.any() else None, pairs_short=int(s.sum()),
                        rho_long=float(cij[lo].mean()) if lo.any() else None, pairs_long=int(lo.sum()))


def effective_phases(rho_short: float | None, rho_long: float | None, phases: int = SURVEY_PHASES, *,
                     short: int = SHORT_LAG_DAYS) -> float:
    """Return N_eff = N_s / [1 + 2 sum_{k=1}^{N_s-1} (1 - k/N_s) rho_k] for N_s = phases consecutive days.

    rho_k is rho_short for k <= short and rho_long beyond, each set to zero when negative or None. None is a
    lag class with no measured pair: counting it as zero is an assumption, and `LagCoherence.pairs_short` and
    `pairs_long` say when it was made.
    """
    if type(phases) is not int or phases < 1:
        raise ValueError(f"phases must be a positive integer, not {phases!r}")
    k = np.arange(1, phases)
    r = np.where(k <= short, max(rho_short or 0.0, 0.0), max(rho_long or 0.0, 0.0))
    return float(phases / (1 + 2 * np.sum((1 - k / phases) * r)))


@dataclass(frozen=True)
class EffectivePhases:
    """N_eff with its bootstrap range over days, and the lag coherences behind it. The range is None when at
    most half of the draws could be used; draws_used counts them. The rho percentiles describe each lag class
    alone."""

    n_eff: float
    n_eff_lo: float | None
    n_eff_hi: float | None
    lags: LagCoherence
    rho_short_lo: float | None
    rho_short_hi: float | None
    rho_long_lo: float | None
    rho_long_hi: float | None
    draws_used: int


def effective_phases_range(c: np.ndarray, days: Sequence[int], phases: int = SURVEY_PHASES, *,
                           short: int = SHORT_LAG_DAYS, long_max: int | None = None, draws: int = BOOTSTRAP_DRAWS,
                           seed: int = 0, coverage: float = 0.9) -> EffectivePhases:
    """Return N_eff of day-pair coherences c and its `coverage` range from a bootstrap over days.

    Each draw resamples the days with replacement, recomputes rho_short and rho_long (`lag_coherence`) and gives
    one N_eff from the two together. The range is the percentile range of these N_eff, so the two lag classes
    vary as they do in the data. Percentiles of each rho taken apart and then combined give a wider range that
    no single draw has. A draw that loses a lag class the days themselves hold is degenerate and is left out; a
    class the days do not hold counts as zero in every draw, as in N_eff itself. The range needs more than half
    of the draws, and is None otherwise.
    """
    if not 0 < coverage < 1:
        raise ValueError("coverage must be in (0, 1)")
    days = np.asarray(days)
    base = lag_coherence(c, days, short=short, long_max=long_max)
    rng = np.random.default_rng(seed)
    boot = [lag_coherence(c, days, short=short, long_max=long_max, pick=rng.integers(0, len(days), len(days)))
            for _ in range(draws)]
    lo_q, hi_q = 50 * (1 - coverage), 50 * (1 + coverage)

    def pct(values: list[float], q: float) -> float | None:
        return float(np.percentile(values, q)) if len(values) > draws // 2 else None

    held = [name for name in ("rho_short", "rho_long") if getattr(base, name) is not None]
    joint = [effective_phases(b.rho_short, b.rho_long, phases, short=short) for b in boot
             if all(getattr(b, name) is not None for name in held)]
    rho = {name: [getattr(b, name) for b in boot if getattr(b, name) is not None] for name in ("rho_short", "rho_long")}
    return EffectivePhases(n_eff=effective_phases(base.rho_short, base.rho_long, phases, short=short),
                           n_eff_lo=pct(joint, lo_q), n_eff_hi=pct(joint, hi_q), lags=base,
                           rho_short_lo=pct(rho["rho_short"], lo_q), rho_short_hi=pct(rho["rho_short"], hi_q),
                           rho_long_lo=pct(rho["rho_long"], lo_q), rho_long_hi=pct(rho["rho_long"], hi_q),
                           draws_used=len(joint))


def stacked_power_quantile(phases: int = SURVEY_PHASES, level: float = COUPLING_LEVEL, *,
                           draws: int = QUANTILE_DRAWS, seed: int = QUANTILE_SEED,
                           chunks: int = QUANTILE_CHUNKS) -> float:
    """Return the `level` quantile of |mean of `phases` independent uniform unit phasors|^2, by simulation.

    The exponential approximation is `fixed_word.steady_coupling`, ln[1/(1 - level)] / phases. The draws are
    made in `chunks` equal blocks so the memory stays bounded.
    """
    if type(phases) is not int or phases < 1:
        raise ValueError(f"phases must be a positive integer, not {phases!r}")
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), not {level!r}")
    if draws % chunks:
        raise ValueError("draws must be a multiple of chunks")
    rng = np.random.default_rng(seed)
    r = np.concatenate([np.abs(np.exp(1j * rng.uniform(0, 2 * np.pi, (draws // chunks, phases))).mean(1)) ** 2
                        for _ in range(chunks)])
    return float(np.quantile(r, level))


@dataclass(frozen=True)
class RedundantCoupling:
    """gamma_b, its random-phase floor and n_b of each redundant group, in the order of `labels`."""

    labels: np.ndarray
    gamma: np.ndarray
    floor: np.ndarray
    n_pairs: np.ndarray


def redundant_coupling(visibility: np.ndarray, amplitude: np.ndarray, group: np.ndarray) -> RedundantCoupling:
    """Return gamma_b = |sum_k V_k| / sum_k w_k and the floor sqrt(sum_k w_k^2) / sum_k w_k of each group.

    visibility holds the time-averaged visibility V_k of each pair, amplitude its aligned amplitude
    w_k = sqrt(e_s e_s') and group its group label; pairs with a non-positive excess are the caller's to drop.
    gamma_b is 1 when every pair of the group agrees in phase.
    """
    v = np.asarray(visibility, dtype=np.complex128)
    w = np.asarray(amplitude, dtype=float)
    group = np.asarray(group)
    if not (v.ndim == 1 and v.shape == w.shape == group.shape):
        raise ValueError("visibility, amplitude and group must be 1-d arrays of one entry per pair")
    if np.any(~np.isfinite(w) | (w <= 0)):
        raise ValueError("every aligned amplitude must be finite and positive")
    labels, inv = np.unique(group, return_inverse=True)
    m = len(labels)
    sum_v = np.bincount(inv, weights=v.real, minlength=m) + 1j * np.bincount(inv, weights=v.imag, minlength=m)
    sum_w = np.bincount(inv, weights=w, minlength=m)
    sum_w2 = np.bincount(inv, weights=w**2, minlength=m)
    return RedundantCoupling(labels=labels, gamma=np.abs(sum_v) / sum_w, floor=np.sqrt(sum_w2) / sum_w,
                             n_pairs=np.bincount(inv, minlength=m))


def capture_coupling(gamma: np.ndarray, n_pairs: np.ndarray, *, min_pairs: int = MIN_PAIRS) -> float:
    """Return the coupling of one capture: the median gamma_b over the groups of at least min_pairs pairs."""
    gamma, n_pairs = np.asarray(gamma, dtype=float), np.asarray(n_pairs)
    keep = n_pairs >= min_pairs
    if not keep.any():
        raise ValueError("no group has enough pairs")
    return float(np.median(gamma[keep]))


def channel_coupling(capture_values: Sequence[float]) -> float:
    """Return gamma_c, the upper quartile of the capture couplings of a channel."""
    values = np.asarray(capture_values, dtype=float)
    if values.size == 0:
        raise ValueError("no capture")
    return float(np.percentile(values, 75))
