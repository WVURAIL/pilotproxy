"""The coupling estimators and the phase test on synthetic phases with known coherence."""

import math

import numpy as np
import pytest

from pilotproxy import coupling as C
from pilotproxy.fixed_word import COUPLING_LEVEL, T_CALL, steady_coupling


def random_groups(rng, samples, groups, steady=0.0):
    """Group visibilities with a steady part `steady` beside a uniform random phase of unit amplitude."""
    base = np.exp(2j * np.pi * rng.random(groups))
    g = steady * base[None, :] + np.exp(2j * np.pi * rng.random((samples, groups)))
    return g, base


def steady_length(g, base):
    """The mean resultant length of the unit phasors of g along the steady phase, estimated on every sample."""
    return float(np.mean((C.unit_phasors(g) * base.conj()).real))


def test_the_cutoff_is_one_over_root_n():
    assert T_CALL * C.FLOOR_FACTOR == pytest.approx(1.0, rel=1e-15)
    assert C.FLOOR_FACTOR == pytest.approx(math.sqrt(math.pi) / 2, abs=5e-4)


def test_a_stable_phase_survives_and_fails_the_test():
    rng = np.random.default_rng(1)
    base = np.exp(2j * np.pi * rng.random(500))
    g = np.tile(base, (40, 1)) * (1 + 0.1 * rng.random((40, 500)))
    t = C.phase_test(g, np.full(500, 8))
    assert t.s == pytest.approx(1.0) and t.s2_mean == pytest.approx(1.0)
    assert t.call == "fail" and t.samples == 40 and t.groups == 500


def test_random_phases_sit_at_the_random_phase_values_and_pass():
    rng = np.random.default_rng(2)
    n, groups = 200, 20000
    t = C.phase_test(random_groups(rng, n, groups)[0], np.full(groups, 5))
    assert t.floor == pytest.approx(C.FLOOR_FACTOR / math.sqrt(n), rel=1e-9)
    assert t.s == pytest.approx(math.sqrt(math.log(2) / n), rel=0.02)     # median of the Rayleigh law
    assert t.s2_mean == pytest.approx(1 / n, rel=0.03)
    assert t.call == "pass" and t.s_sqrt_n < 1


def test_an_injected_steady_part_is_recovered():
    rng = np.random.default_rng(3)
    n, groups = 100, 20000
    g, base = random_groups(rng, n, groups, steady=0.3)
    t = C.temporal_factor(g, np.full(groups, 4))
    s0_unit = steady_length(g, base)
    assert t.s2_mean == pytest.approx(C.random_phase_power(s0_unit, n), rel=0.03)
    assert C.steady_fraction(t.s2_mean, n) == pytest.approx(s0_unit**2, rel=0.05)
    assert C.phase_test(g, np.full(groups, 4)).call == "fail"


def test_groups_with_few_pairs_or_masked_or_dead_are_left_out():
    rng = np.random.default_rng(4)
    g = random_groups(rng, 30, 6)[0]
    g[:, 0] = 1.0                                     # a steady group with 3 pairs: left out
    g[:, 5] = 0.0                                     # live in no sample: left out
    n_pairs = np.array([3, 4, 4, 4, 4, 4])
    t = C.temporal_factor(g, n_pairs)
    assert t.groups == 4
    s_b, _ = C.mean_resultant_length(g)
    assert np.isnan(s_b[5]) and s_b[0] == pytest.approx(1.0)
    assert t.s == pytest.approx(float(np.median(s_b[1:5])))
    masked = C.temporal_factor(g, n_pairs, groups=np.array([1, 1, 1, 0, 0, 0], bool))
    assert masked.groups == 2
    with pytest.raises(ValueError):
        C.temporal_factor(g, n_pairs, min_pairs=5)


def test_a_dead_sample_drops_out_of_its_group_only():
    g = np.array([[1, 1], [1j, 0], [-1, 1]], complex)
    s_b, floor_b = C.mean_resultant_length(g)
    assert s_b[0] == pytest.approx(1 / 3) and s_b[1] == pytest.approx(1.0)
    assert floor_b[1] == pytest.approx(C.FLOOR_FACTOR / math.sqrt(2))


def test_a_group_live_in_one_sample_is_no_measurement():
    # each group live in one sample: s_b = 1 whatever its phase, so the test has no data and makes no call
    g = np.array([[1, 0], [0, 1j]], complex)
    s_b, floor_b = C.mean_resultant_length(g)
    np.testing.assert_allclose(s_b, 1)
    np.testing.assert_allclose(floor_b, C.FLOOR_FACTOR)
    for f in (C.temporal_factor, C.phase_test):
        with pytest.raises(ValueError, match="no data"):
            f(g, np.array([4, 4]))
    with pytest.raises(ValueError, match="at least 2"):
        C.temporal_factor(g, np.array([4, 4]), min_samples=1)
    # beside groups that have data, such a group is left out
    rng = np.random.default_rng(12)
    g = random_groups(rng, 30, 5)[0]
    g[1:, 0] = 0
    t = C.temporal_factor(g, np.full(5, 4))
    assert t.groups == 4 and t.s == pytest.approx(float(np.median(C.mean_resultant_length(g)[0][1:])))
    with pytest.raises(ValueError, match="no data"):
        C.temporal_factor(g, np.full(5, 4), min_samples=31)


def test_s_sqrt_n_is_measured_against_the_cutoff_in_use():
    # every group is dead in half of the 8 samples, so the cutoff is 1/sqrt(4), not 1/sqrt(8)
    phases = np.array([0, 0, 1.7, -1.7])
    g = np.zeros((8, 6), complex)
    g[:4] = np.exp(1j * (phases[:, None] + np.arange(6)[None, :]))
    t = C.phase_test(g, np.full(6, 4))
    s = (2 + 2 * math.cos(1.7)) / 4
    assert t.samples == 8 and t.s == pytest.approx(s) and t.floor == pytest.approx(C.FLOOR_FACTOR / 2)
    assert 1 / math.sqrt(8) < s < 1 / math.sqrt(4) and t.call == "pass"
    assert t.s_sqrt_n == pytest.approx(s * 2) and t.s_sqrt_n <= 1 < t.s * math.sqrt(t.samples)
    steady = C.phase_test(np.ones((8, 6)), np.full(6, 4))
    assert steady.call == "fail" and steady.s_sqrt_n == pytest.approx(math.sqrt(8))


def test_amplitude_weights_equal_unit_weights_for_equal_amplitudes():
    rng = np.random.default_rng(5)
    u = C.unit_phasors(random_groups(rng, 20, 300)[0])
    assert C.temporal_factor(3 * u, np.full(300, 4), unit=False).s == pytest.approx(C.temporal_factor(u, np.full(300, 4)).s)
    # with one bright sample the amplitude-weighted factor follows it
    a = np.ones((20, 300)); a[0] = 1000
    assert C.temporal_factor(u * a, np.full(300, 4), unit=False).s > 0.9


def test_block_phasors_count_each_block_once():
    rng = np.random.default_rng(6)
    day = np.exp(2j * np.pi * rng.random((10, 50)))
    keys = np.repeat(np.arange(10) * 3, 4)            # four identical samples per day
    u = np.repeat(day, 4, axis=0)
    b, blocks = C.block_phasors(u, keys)
    assert blocks == list(range(0, 30, 3))
    np.testing.assert_allclose(b, day, atol=1e-12)
    t_days, t_samples = C.phase_test(b, np.full(50, 4)), C.phase_test(u, np.full(50, 4))
    assert t_days.samples == 10 and t_samples.s == pytest.approx(t_days.s)
    assert t_samples.s_sqrt_n == pytest.approx(2 * t_days.s_sqrt_n)   # copies inflate s sqrt(N)


def test_pair_coherence_gives_the_temporal_factor():
    rng = np.random.default_rng(7)
    n, groups = 25, 400
    u = C.unit_phasors(random_groups(rng, n, groups, steady=0.4)[0])
    n_pairs = rng.integers(4, 30, groups)
    c = C.pair_coherence(u, n_pairs)
    assert np.allclose(np.diag(c), 1)
    i, j = np.triu_indices(n, 1)
    t = C.temporal_factor(u, n_pairs)
    assert t.s2_mean == pytest.approx(1 / n + (n - 1) / n * c[i, j].mean(), rel=1e-12)


def test_pair_coherence_uses_groups_live_in_both():
    u = np.array([[1, 1, 0], [1, -1, 1]], complex)
    c = C.pair_coherence(u, np.array([4, 4, 8]))
    assert c[0, 1] == pytest.approx(0.0)              # group 2 is dead in sample 0
    c = C.pair_coherence(u, np.array([4, 8, 4]))
    assert c[0, 1] == pytest.approx((4 - 8) / 12)


def test_samples_with_no_shared_group_have_no_coherence():
    u = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], complex)
    c = C.pair_coherence(u, np.array([4, 4, 4]))
    assert np.isnan(c[0, 1]) and np.isnan(c[1, 0])                 # not zero: the pair was not measured
    assert c[0, 2] == pytest.approx(1.0) and c[1, 2] == pytest.approx(1.0)
    np.testing.assert_allclose(np.diag(c), 1)
    assert np.isnan(C.pair_coherence(np.zeros((2, 3)), np.array([4, 4, 4]))).all()   # dead samples
    # an unmeasured pair enters no mean and no pair count
    lag = C.lag_coherence(c, np.array([0, 1, 2]))
    assert (lag.rho_short, lag.pairs_short, lag.rho_long, lag.pairs_long) == (1.0, 2, None, 0)
    only = C.lag_coherence(c[:2, :2], np.array([0, 1]))
    assert (only.rho_short, only.pairs_short) == (None, 0)
    assert C.effective_phases(only.rho_short, only.rho_long, 365) == 365.0   # counted as zero, by assumption


def test_lag_coherence_splits_short_and_long_lags():
    days = np.array([0, 1, 100])
    c = np.array([[1, 0.5, 0.1], [0.5, 1, 0.3], [0.1, 0.3, 1]])
    lag = C.lag_coherence(c, days)
    assert (lag.rho_short, lag.pairs_short) == (0.5, 1)
    assert lag.rho_long == pytest.approx(0.2) and lag.pairs_long == 2
    copy = C.lag_coherence(c, days, pick=np.array([0, 0, 1]))   # a day with its own copy is left out
    assert (copy.rho_short, copy.pairs_short, copy.rho_long, copy.pairs_long) == (0.5, 2, None, 0)


def test_long_lag_class_can_end_at_the_survey_length():
    days = np.array([0, 1, 100, 500])
    c = np.array([[1, 0.5, 0.1, 0.7], [0.5, 1, 0.3, 0.9], [0.1, 0.3, 1, 0.8], [0.7, 0.9, 0.8, 1]])
    pooled = C.lag_coherence(c, days)
    assert pooled.pairs_long == 5 and pooled.rho_long == pytest.approx((0.1 + 0.3 + 0.7 + 0.9 + 0.8) / 5)
    year = C.lag_coherence(c, days, long_max=364)                 # lags of 99 and 100 days only
    assert year.pairs_long == 2 and year.rho_long == pytest.approx(0.2)
    assert (year.rho_short, year.pairs_short) == (pooled.rho_short, pooled.pairs_short) == (0.5, 1)
    with pytest.raises(ValueError):
        C.lag_coherence(c, days, long_max=91)


@pytest.mark.parametrize("rho", [0.0, 0.01, 0.2, 1.0])
def test_effective_phases_of_a_constant_coherence(rho):
    # 1 + 2 sum_k (1 - k/N) rho = 1 + (N - 1) rho
    assert C.effective_phases(rho, rho, 365) == pytest.approx(365 / (1 + 364 * rho), rel=1e-12)


def test_effective_phases_ignores_negative_and_missing_coherence():
    assert C.effective_phases(-0.1, None, 365) == 365.0
    assert C.effective_phases(0.0, 0.05, 50) == 50.0              # no lag beyond 91 days
    assert C.effective_phases(0.0, 0.05, 365) < C.effective_phases(0.0, 0.0, 365)
    with pytest.raises(ValueError):
        C.effective_phases(0.0, 0.0, 0)


def test_effective_phases_of_independent_days_is_near_the_survey():
    rng = np.random.default_rng(8)
    days = np.sort(rng.choice(3000, 60, replace=False))
    u = np.exp(2j * np.pi * rng.random((60, 20000)))
    e = C.effective_phases_range(C.pair_coherence(u, np.full(20000, 4)), days, 365, draws=200, seed=1)
    assert e.n_eff_lo <= e.n_eff <= e.n_eff_hi <= 365.0
    assert e.n_eff > 300


def test_effective_phases_of_a_partly_steady_phase_falls_to_its_value():
    rng = np.random.default_rng(9)
    g, base = random_groups(rng, 40, 4000, steady=0.3)
    e = C.effective_phases_range(C.pair_coherence(C.unit_phasors(g), np.full(4000, 4)), np.arange(40) * 10, 365,
                                 draws=200)
    rho = steady_length(g, base) ** 2                 # the coherence of every pair of days
    assert e.lags.rho_short == pytest.approx(rho, rel=0.05) and e.lags.rho_long == pytest.approx(rho, rel=0.05)
    assert e.n_eff == pytest.approx(365 / (1 + 364 * rho), rel=0.05)
    assert e.n_eff_lo < e.n_eff < e.n_eff_hi


def _draws(c, days, phases, draws, seed, **kw):
    """N_eff, rho_short and rho_long of each bootstrap draw of days, as `effective_phases_range` draws them."""
    rng = np.random.default_rng(seed)
    lags = [C.lag_coherence(c, days, pick=rng.integers(0, len(days), len(days)), **kw) for _ in range(draws)]
    return lags


def test_the_range_of_effective_phases_takes_both_lag_classes_from_one_draw():
    # days whose short-lag coherence is high have a low long-lag coherence, so the two classes move against
    # each other between draws
    days = np.concatenate([np.arange(15), 200 + np.arange(15)])
    a = np.arange(30) % 2
    mean = (a[:, None] + a[None, :]) / 2
    short = np.abs(days[:, None] - days[None, :]) <= C.SHORT_LAG_DAYS
    c = np.where(short, 0.02 * mean, 0.02 * (1 - mean))
    e = C.effective_phases_range(c, days, 365, draws=400, seed=3)
    lags = _draws(c, days, 365, 400, 3)
    assert all(b.rho_short is not None and b.rho_long is not None for b in lags) and e.draws_used == 400
    n = [C.effective_phases(b.rho_short, b.rho_long, 365) for b in lags]
    assert e.n_eff_lo == pytest.approx(np.percentile(n, 5)) and e.n_eff_hi == pytest.approx(np.percentile(n, 95))
    assert e.rho_short_hi == pytest.approx(np.percentile([b.rho_short for b in lags], 95))
    assert e.rho_long_lo == pytest.approx(np.percentile([b.rho_long for b in lags], 5))
    # the percentiles of each class taken apart and then combined give a range that no draw has
    apart_lo = C.effective_phases(e.rho_short_hi, e.rho_long_hi, 365)
    apart_hi = C.effective_phases(e.rho_short_lo, e.rho_long_lo, 365)
    assert apart_lo < min(n) and max(n) < apart_hi
    assert apart_lo < e.n_eff_lo < e.n_eff < e.n_eff_hi < apart_hi


def test_a_lag_class_the_days_do_not_hold_counts_as_zero_in_every_draw():
    rng = np.random.default_rng(13)
    days = np.arange(12)                                           # no lag beyond 91 days
    c = np.full((12, 12), 0.01) + 0.002 * rng.random((12, 12))
    c = (c + c.T) / 2
    e = C.effective_phases_range(c, days, 365, draws=200)
    assert e.lags.rho_long is None and e.lags.pairs_long == 0
    assert e.rho_long_lo is None and e.rho_long_hi is None
    assert e.draws_used == 200 and e.n_eff_lo < e.n_eff < e.n_eff_hi
    assert e.n_eff == pytest.approx(C.effective_phases(e.lags.rho_short, None, 365))


def test_too_few_usable_draws_give_no_range():
    # three days: a draw keeps both lag classes only when it holds all three, 6 of 27 draws
    days = np.array([0, 1, 200])
    c = np.array([[1, 0.02, 0.01], [0.02, 1, 0.01], [0.01, 0.01, 1]])
    e = C.effective_phases_range(c, days, 365, draws=540, seed=2)
    assert e.n_eff == pytest.approx(C.effective_phases(0.02, 0.01, 365))
    assert e.n_eff_lo is None and e.n_eff_hi is None
    assert e.draws_used == pytest.approx(540 * 6 / 27, abs=40) and e.draws_used <= 270
    assert e.rho_short_lo is None and e.rho_long_lo == pytest.approx(0.01)   # each class alone: 12 and 18 of 27


def test_stacked_power_quantile_lies_just_below_the_exponential():
    q = C.stacked_power_quantile(365, COUPLING_LEVEL, draws=60_000)
    exp = steady_coupling(COUPLING_LEVEL, 365)
    assert 0.9 * exp < q < exp
    assert C.stacked_power_quantile(50, 0.9, draws=2000) == C.stacked_power_quantile(50, 0.9, draws=2000)   # seeded
    assert C.stacked_power_quantile(1, 0.5, draws=1000) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        C.stacked_power_quantile(365, 1.0)
    with pytest.raises(ValueError):
        C.stacked_power_quantile(10, 0.5, draws=1001)


def test_redundant_coupling_is_one_for_aligned_pairs_and_at_most_one():
    rng = np.random.default_rng(10)
    w = rng.uniform(0.5, 2, 60)
    group = np.repeat([7, 3, 11], 20)
    phase = np.repeat(np.exp(2j * np.pi * rng.random(3)), 20)
    r = C.redundant_coupling(w * phase, w, group)
    assert list(r.labels) == [3, 7, 11] and list(r.n_pairs) == [20, 20, 20]
    np.testing.assert_allclose(r.gamma, 1)
    np.testing.assert_allclose(r.floor, [np.sqrt((w[group == g]**2).sum()) / w[group == g].sum() for g in r.labels])
    scattered = C.redundant_coupling(w * np.exp(2j * np.pi * rng.random(60)), w, group)
    assert np.all(scattered.gamma <= 1)


def test_redundant_coupling_of_random_phases_sits_at_its_floor():
    rng = np.random.default_rng(11)
    n_b, groups = 16, 5000
    group = np.repeat(np.arange(groups), n_b)
    r = C.redundant_coupling(np.exp(2j * np.pi * rng.random(n_b * groups)), np.ones(n_b * groups), group)
    np.testing.assert_allclose(r.floor, 1 / math.sqrt(n_b))
    assert np.sqrt(np.mean(r.gamma**2)) == pytest.approx(1 / math.sqrt(n_b), rel=0.02)
    assert C.capture_coupling(r.gamma, r.n_pairs) == pytest.approx(float(np.median(r.gamma)))
    with pytest.raises(ValueError):
        C.capture_coupling(r.gamma, r.n_pairs, min_pairs=17)


def test_channel_coupling_is_the_upper_quartile():
    assert C.channel_coupling([0.1, 0.2, 0.3, 0.4, 0.5]) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        C.channel_coupling([])


def test_inputs_are_checked():
    with pytest.raises(ValueError):
        C.temporal_factor(np.ones(5), np.ones(5))
    with pytest.raises(ValueError):
        C.temporal_factor(np.ones((3, 5)), np.ones(4))
    with pytest.raises(ValueError):
        C.block_phasors(np.ones((3, 5)), [0, 1])
    with pytest.raises(ValueError):
        C.redundant_coupling(np.ones(3), np.array([1, 0, 1.0]), np.zeros(3))
    with pytest.raises(ValueError):
        C.steady_fraction(0.1, 1)
