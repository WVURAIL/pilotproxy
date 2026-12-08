from fractions import Fraction

import numpy as np
import pytest

from pilot_proxy.fine_decision import (
    ALWAYS_MASKED_Q16,
    MAX_MULTIPLIER_Q16,
    V3_RANK,
    fine_keep_v3,
    fine_keep_word_v3,
    fine_stat_v3,
)
from pilot_proxy.testbench.fine_validation_scores import (
    decode_requirements,
    fixed_scores,
    float_scores,
)

EVEN = np.arange(0, 256, 2)


def test_exact_scores_match_the_v3_reference_and_keep_test():
    rng = np.random.default_rng(7328)
    # Wide uint64 inputs force reference sums beyond machine integers.
    powers = rng.integers(0, 1 << 63, (6, 3, 256), dtype=np.uint64)
    result = fixed_scores(powers)
    logical = decode_requirements(result["required_q16"], result["always_masked"], result["valid"])
    for i, row in enumerate(powers):
        stat = fine_stat_v3(row)
        assert logical[i] == fine_keep_word_v3(stat.n_peak, stat.d_rho)
        assert result["rank_bin"][i] == stat.rank_bin and result["peak_bin"][i] == stat.peak_bin
        boundary = int(logical[i])
        for word in {max(1, boundary - 1), boundary, min(MAX_MULTIPLIER_Q16, boundary + 1)}:
            assert fine_keep_v3(stat.n_peak, stat.d_rho, word) == int(word >= boundary)


@pytest.mark.parametrize("boundary", [(1 << 53) + 1, (1 << 53) + 2, (1 << 64) - 2, (1 << 64) - 1])
def test_adjacent_large_exact_q16_boundaries_survive_float_aliasing(boundary):
    row = np.full((1, 3, 256), 65536, dtype=np.uint64)  # den = 2**17 in every bin
    row[0, 0] = 1
    row[0, 0, 29] = boundary  # n_peak = 2 * boundary, so the word is the boundary itself
    result = fixed_scores(row)
    assert result["required_q16"].tolist() == [boundary]
    assert not result["always_masked"].any()
    assert fine_keep_v3(2 * boundary, 1 << 17, boundary - 1) == 0
    assert fine_keep_v3(2 * boundary, 1 << 17, boundary) == 1


def test_sentinel_and_no_decision_are_distinct_and_never_dropped():
    powers = np.ones((3, 3, 256), dtype=np.uint64)
    powers[0, 0, 7] = 1 << 63  # word above uint64: always masked
    powers[1, 1:, EVEN[:64]] = 0  # half of the even bins without reference: d_rho = 0
    powers[2, 1:, EVEN[:63]] = 0  # one fewer: d_rho > 0
    result = fixed_scores(powers)
    assert result["always_masked"].tolist() == [True, False, False]
    assert result["valid"].tolist() == [True, False, True]
    assert result["required_q16"].tolist() == [0, 0, 65536]
    assert np.isfinite(result["fixed_float_response"][0])  # finite float can exceed the deployable Q16 range
    assert np.isnan(result["fixed_float_response"][1])
    assert result["rank_bin"].tolist()[1] == -1
    with pytest.raises(ValueError, match="without a decision"):
        decode_requirements(result["required_q16"], result["always_masked"], result["valid"])
    decoded = decode_requirements(result["required_q16"][[0, 2]], result["always_masked"][[0, 2]], result["valid"][[0, 2]])
    assert decoded.tolist() == [ALWAYS_MASKED_Q16, 65536]


def test_zero_target_keeps_at_the_smallest_word():
    powers = np.zeros((1, 3, 256), dtype=np.uint64)
    powers[:, 1:] = 1
    result = fixed_scores(powers)
    assert result["valid"].all() and result["required_q16"].tolist() == [1]
    assert result["fixed_float_response"].tolist() == [0.0]


def test_median_takes_only_the_even_bins_and_includes_zeros():
    powers = np.zeros((1, 3, 256), dtype=np.uint64)
    powers[0, 1, EVEN] = np.arange(128, dtype=np.uint64)  # den over the even bins: 0..127
    powers[0, 1, 1::2] = 1000  # odd bins never enter the median
    powers[0, 0, 101] = 63  # n_peak = 126, in an odd bin
    result = fixed_scores(powers)
    assert result["rank_bin"].tolist() == [2 * V3_RANK]
    assert result["peak_bin"].tolist() == [101]
    assert result["required_q16"].tolist() == [-(-126 * 65536 // V3_RANK)]
    np.testing.assert_allclose(result["fixed_float_response"], [126 / V3_RANK], rtol=1e-15)


def test_float_response_is_peak_over_median_and_scale_invariant():
    powers = np.ones((2, 3, 256), dtype=float)
    powers[:, 1, EVEN] = np.arange(1, 129)
    powers[:, 0, 77] = 50.0
    powers[1] *= 13.0
    result = float_scores(powers)
    expected = 100.0 / (V3_RANK + 2)  # den of rank 63 = (64) + 1
    np.testing.assert_allclose(result["response"], [expected, expected], rtol=2e-15)
    assert result["peak_bin"].tolist() == [77, 77]
    assert result["valid"].all()


def test_coarse_normalization_is_once_and_reference_sum_cannot_wrap():
    fine = np.ones((2, 3, 256), dtype=np.uint64)
    maximum = np.iinfo(np.uint64).max
    coarse = np.array([[maximum, maximum, maximum], [1, 0, 0]], dtype=np.uint64)
    result = fixed_scores(fine, coarse_powers=coarse, mu0=2.0)
    np.testing.assert_array_equal(result["coarse_ratio"], [0.5, 0.0])
    np.testing.assert_array_equal(result["coarse_valid"], [True, False])
    assert np.all(result["fixed_float_response"] == 1)  # fine norm cancels


def test_extreme_finite_float_powers_do_not_overflow():
    powers = np.full((1, 3, 256), 1e308)
    result = float_scores(powers, coarse_powers=powers[:, :, 0])
    assert np.all(result["response"] == 1)
    assert result["coarse_ratio"][0] == 1


def test_fraction_oracle_demonstrates_exact_word_not_float_ratio():
    powers = np.zeros((1, 3, 256), dtype=np.uint64)
    # The reference and target values alias to the same float64.
    powers[0, 1] = (1 << 60) + 3
    powers[0, 0, 5] = (1 << 60) + 4
    result = fixed_scores(powers)
    value = Fraction(2 * ((1 << 60) + 4) * 65536, (1 << 60) + 3)
    assert int(result["required_q16"][0]) == -(-value.numerator // value.denominator) == 131073
    assert result["fixed_float_response"][0] == 2.0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1])
def test_bad_float_power_refused_without_changing_denominator(bad):
    powers = np.ones((2, 3, 256))
    powers[1, 0, 42] = bad
    with pytest.raises(ValueError, match="no rows are dropped"):
        float_scores(powers)


def test_wrong_integer_representation_refused():
    with pytest.raises(TypeError, match="uint64"):
        fixed_scores(np.ones((1, 3, 256), dtype=np.int64))
    with pytest.raises(ValueError, match="shape"):
        fixed_scores(np.ones((1, 3, 128), dtype=np.uint64))


@pytest.mark.parametrize("mu0", [0, -1, np.inf, np.nan, True])
def test_invalid_norm_refused_even_without_coarse_output(mu0):
    with pytest.raises((ValueError, TypeError)):
        float_scores(np.ones((1, 3, 256)), mu0=mu0)


def test_decode_refuses_ambiguous_encoding_and_bad_flags():
    with pytest.raises(ValueError, match="sentinel"):
        decode_requirements(np.array([0], dtype=np.uint64), np.array([False]), np.array([True]))
    with pytest.raises(TypeError, match="Boolean"):
        decode_requirements(np.array([1], dtype=np.uint64), np.array([0]), np.array([True]))


def test_empty_batches_preserve_shapes():
    result = fixed_scores(np.empty((0, 3, 256), dtype=np.uint64))
    assert result["required_q16"].shape == (0,)
    assert result["fixed_float_response"].shape == (0,)
