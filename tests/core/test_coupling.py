"""The coupling estimators and the phase test on synthetic phases with known coherence."""

import math

import numpy as np
import pytest

from pilot_proxy import coupling as C
from pilot_proxy.fixed_word import COUPLING_LEVEL, T_CALL, steady_coupling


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


def test_lag_coherence_splits_short_and_long_lags():
    days = np.array([0, 1, 100])
    c = np.array([[1, 0.5, 0.1], [0.5, 1, 0.3], [0.1, 0.3, 1]])
    lag = C.lag_coherence(c, days)
    assert (lag.rho_short, lag.pairs_short) == (0.5, 1)
    assert lag.rho_long == pytest.approx(0.2) and lag.pairs_long == 2
    copy = C.lag_coherence(c, days, pick=np.array([0, 0, 1]))   # a day with its own copy is left out
    assert (copy.rho_short, copy.pairs_short, copy.rho_long, copy.pairs_long) == (0.5, 2, None, 0)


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
