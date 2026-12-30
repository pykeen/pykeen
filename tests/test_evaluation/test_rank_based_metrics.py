"""Tests for rank-based metrics."""

import itertools
import time
import unittest
from collections.abc import Callable, Collection, Sequence
from typing import ClassVar

import numpy as np
import pytest
import scipy.special
import unittest_templates
from scipy.stats import bootstrap

import pykeen.metrics.ranking
import pykeen.metrics.utils
from pykeen.metrics.ranking import generalized_harmonic_numbers, harmonic_variances
from pykeen.metrics.utils import (
    compute_log_expected_power,
    compute_median_mean,
    compute_median_moments,
    truncated_median_survival_function,
    weighted_harmonic_mean,
    weighted_mean_expectation,
    weighted_mean_variance,
    weighted_median,
)
from tests import cases


class AdjustedArithmeticMeanRankTests(cases.RankBasedMetricTestCase):
    """Tests for adjusted arithmetic mean rank."""

    cls = pykeen.metrics.ranking.AdjustedArithmeticMeanRank


class AdjustedArithmeticMeanRankIndexTests(cases.RankBasedMetricTestCase):
    """Tests for adjusted arithmetic mean rank index."""

    cls = pykeen.metrics.ranking.AdjustedArithmeticMeanRankIndex


class ZInverseHarmonicMeanRankTests(cases.ZRankBasedMetricTestCase):
    """Tests for adjusted MRR."""

    cls = pykeen.metrics.ranking.ZInverseHarmonicMeanRank


class AdjustedHitsAtKTests(cases.RankBasedMetricTestCase):
    """Tests for adjusted hits at k."""

    cls = pykeen.metrics.ranking.AdjustedHitsAtK


class AdjustedInverseHarmonicMeanRankTests(cases.RankBasedMetricTestCase):
    """Tests for adjusted MRR."""

    cls = pykeen.metrics.ranking.AdjustedInverseHarmonicMeanRank


class ArithmeticMeanRankTests(cases.RankBasedMetricTestCase):
    """Tests for arithmetic mean rank."""

    cls = pykeen.metrics.ranking.ArithmeticMeanRank


class ZArithmeticMeanRankTests(cases.ZRankBasedMetricTestCase):
    """Tests for z-scored arithmetic mean rank."""

    cls = pykeen.metrics.ranking.ZArithmeticMeanRank


class CountTests(cases.RankBasedMetricTestCase):
    """Tests for rank count."""

    cls = pykeen.metrics.ranking.Count


class GeometricMeanRankTests(cases.RankBasedMetricTestCase):
    """Tests for geometric mean rank."""

    cls = pykeen.metrics.ranking.GeometricMeanRank

    def test_integer_weights(self) -> None:
        """Integer weights give the same expectation and variance as float weights."""
        num_candidates = np.array([5, 7, 11])
        int_weights = np.array([1, 2, 3])
        float_weights = int_weights.astype(float)
        assert self.instance.expected_value(num_candidates, weights=int_weights) == pytest.approx(
            self.instance.expected_value(num_candidates, weights=float_weights)
        )
        assert self.instance.variance(num_candidates, weights=int_weights) == pytest.approx(
            self.instance.variance(num_candidates, weights=float_weights)
        )

    def test_moments_against_sampling(self) -> None:
        """Expectation and variance match a Monte-Carlo estimate with weights."""
        num_candidates = np.array([3, 6, 10])
        weights = np.array([1.0, 2.0, 0.5])
        generator = np.random.default_rng(42)
        ranks = np.stack([generator.integers(1, c + 1, size=200_000) for c in num_candidates])
        values = np.exp((weights[:, None] / weights.sum() * np.log(ranks)).sum(axis=0))
        assert self.instance.expected_value(num_candidates, weights=weights) == pytest.approx(values.mean(), rel=1e-2)
        assert self.instance.variance(num_candidates, weights=weights) == pytest.approx(values.var(), rel=5e-2)


class AdjustedGeometricMeanRankIndexTests(cases.RankBasedMetricTestCase):
    """Tests for adjusted geometric mean rank index."""

    cls = pykeen.metrics.ranking.AdjustedGeometricMeanRankIndex

    def test_weights_coherence(self) -> None:
        # TODO: do we want this interpretation?
        raise unittest.SkipTest("The weights of a geometric mean do not represent sample weights.")


class ZGeometricMeanRankTests(cases.ZRankBasedMetricTestCase):
    """Tests for z-geometric mean rank."""

    cls = pykeen.metrics.ranking.ZGeometricMeanRank


class HarmonicMeanRankTests(cases.RankBasedMetricTestCase):
    """Tests for harmonic mean rank."""

    cls = pykeen.metrics.ranking.HarmonicMeanRank


class HitsAtKTests(cases.RankBasedMetricTestCase):
    """Tests for Hits at k."""

    cls = pykeen.metrics.ranking.HitsAtK


class ZHitsAtKTests(cases.ZRankBasedMetricTestCase):
    """Tests for z-scored hits at k."""

    cls = pykeen.metrics.ranking.ZHitsAtK


class InverseArithmeticMeanRankTests(cases.RankBasedMetricTestCase):
    """Tests for inverse arithmetic mean rank."""

    cls = pykeen.metrics.ranking.InverseArithmeticMeanRank


class InverseMedianRankTests(cases.RankBasedMetricTestCase):
    """Tests for inverse median rank."""

    cls = pykeen.metrics.ranking.InverseMedianRank


class InverseGeometricMeanRankTests(cases.RankBasedMetricTestCase):
    """Tests for inverse geometric mean rank."""

    cls = pykeen.metrics.ranking.InverseGeometricMeanRank


class InverseHarmonicMeanRankTests(cases.RankBasedMetricTestCase):
    """Tests for inverse harmonic mean rank."""

    cls = pykeen.metrics.ranking.InverseHarmonicMeanRank


class MedianAbsoluteDeviationTests(cases.RankBasedMetricTestCase):
    """Tests for MAD."""

    cls = pykeen.metrics.ranking.MedianAbsoluteDeviation

    def test_weights_coherence(self) -> None:
        raise unittest.SkipTest("Does not work well with the sampling weight interpretation.")

    def test_weights_direction(self) -> None:
        raise unittest.SkipTest("Test does not make sense to dispersion metrics")

    def test_equal_weights_match_unweighted(self) -> None:
        """Test that equal weights reproduce the unweighted MAD to tight tolerance."""
        metric = self.cls()
        for n in (9, 10):
            ranks = np.random.default_rng(seed=n).integers(1, 100, size=n)
            for weight in (0.1, 1, 3.5):
                np.testing.assert_allclose(
                    metric(ranks, weights=np.full(n, weight)),
                    metric(ranks),
                    rtol=1.0e-12,
                )


class MedianRankTests(cases.RankBasedMetricTestCase):
    """Tests for median rank."""

    cls = pykeen.metrics.ranking.MedianRank


class StandardDeviationTests(cases.RankBasedMetricTestCase):
    """Tests for rank standard deviation."""

    cls = pykeen.metrics.ranking.StandardDeviation

    def test_weights_direction(self) -> None:
        raise unittest.SkipTest("Test does not make sense to dispersion metrics")


class VarianceTests(cases.RankBasedMetricTestCase):
    """Tests for rank variance."""

    cls = pykeen.metrics.ranking.Variance

    def test_weights_direction(self) -> None:
        raise unittest.SkipTest("Test does not make sense to dispersion metrics")


class RankBasedMetricsTest(unittest_templates.MetaTestCase[pykeen.metrics.ranking.RankBasedMetric]):
    """Test for test coverage for rank-based metrics."""

    base_cls = pykeen.metrics.ranking.RankBasedMetric
    base_test = cases.RankBasedMetricTestCase
    skip_cls: ClassVar[Collection[type]] = {
        pykeen.metrics.ranking.ExpectationNormalizedMetric,
        pykeen.metrics.ranking.ReindexedMetric,
        pykeen.metrics.ranking.ZMetric,
        pykeen.metrics.ranking.DerivedRankBasedMetric,
    }


class BaseExpectationTests(unittest.TestCase):
    """Verification of expectation and variance of individual ranks."""

    n: int = 1_000

    def setUp(self) -> None:
        """Prepare ranks."""
        self.ranks = np.arange(1, self.n + 1).astype(float)

    def test_rank_mean(self) -> None:
        """Verify expectation of individual ranks."""
        # expectation = (1 + n) / 2
        mean = self.ranks.mean()
        np.testing.assert_allclose(mean, 0.5 * (1 + self.n))

    def test_rank_var(self) -> None:
        """Verify variance of individual ranks."""
        # variance = (n**2 - 1) / 12
        variance = self.ranks.var()
        np.testing.assert_allclose(variance, (self.n**2 - 1) / 12.0)

    def test_inverse_rank_mean(self) -> None:
        """Verify the expectation of the inverse rank."""
        mean = np.reciprocal(self.ranks).mean()
        np.testing.assert_allclose(mean, generalized_harmonic_numbers(n=self.n, p=-1)[-1] / self.n)

    def test_inverse_rank_var(self) -> None:
        """Verify the variance of the inverse rank."""
        var = np.reciprocal(self.ranks).var()
        np.testing.assert_allclose(var, harmonic_variances(n=self.n)[-1])


class WeightedTests(unittest.TestCase):
    """Tests for weighted aggregations."""

    def setUp(self) -> None:
        """Prepare input."""
        generator = np.random.default_rng()
        self.array = generator.random(size=(10,))

    def _test_equal_weights(self, func: Callable[[np.ndarray, np.ndarray | None], np.ndarray | np.floating]) -> None:
        """Verify that equal weights lead to unweighted results."""
        weights = np.full_like(self.array, fill_value=2.0)
        assert func(self.array, None).item() == pytest.approx(func(self.array, weights).item())

    def test_weighted_harmonic_mean(self) -> None:
        """Test weighted harmonic mean."""
        self._test_equal_weights(weighted_harmonic_mean)

    def test_weighted_median(self) -> None:
        """Test weighted median."""
        self._test_equal_weights(weighted_median)

    def test_weighted_median_equal_weights_matches_median(self) -> None:
        """Test that equal weights of any scale reproduce the unweighted median (including averaging the middle)."""
        for n in (1, 2, 3, 10, 11, 100):
            for weight in (0.1, 1, 3, 0.3, 1 / 7, 1.0e-3, 1.0e3):
                with self.subTest(n=n, weight=weight):
                    a = np.random.default_rng(seed=n).permutation(np.arange(1, n + 1))
                    assert weighted_median(a, np.full(n, weight)) == np.median(a)

    def test_weighted_median_low_precision_weights(self) -> None:
        """Test that exact ties are detected for float32 weights, whose representation error exceeds 1e-9."""
        # two groups of equal total weight 1, i.e., the cumulative weight is exactly half after the first group
        for dtype in (np.float32, np.float64):
            weights = np.concatenate([np.full(3, 1 / 3), np.full(7, 1 / 7)]).astype(dtype)
            assert weighted_median(np.arange(10), weights) == 2.5

    def test_weighted_median_degenerate(self) -> None:
        """Test that all-zero weights are rejected."""
        with pytest.raises(ValueError, match="must be positive"):
            weighted_median(np.arange(3), np.zeros(3))

    def _test_weighted_mean_moment(
        self,
        closed_form: Callable[[np.ndarray, np.ndarray | None], float],
        statistic: Callable[[np.ndarray], np.ndarray],
        key: str,
    ) -> None:
        """Check the analytic expectation / variance of weighted mean against bootstrapped confidence intervals."""
        generator = np.random.default_rng(seed=0)
        individual = generator.random(size=(13,))
        # x_i ~ N(mu_i, 1)
        value = individual if key == "loc" else np.sqrt(individual)
        samples = generator.normal(size=(1000, *individual.shape), **{key: value})

        for weights in (None, generator.random(size=individual.shape)):
            # closed-form solution
            closed = closed_form(individual, weights)
            # sampled confidence interval
            result = np.average(samples, weights=weights, axis=-1)
            low, high = bootstrap((result,), statistic=statistic).confidence_interval
            # check that closed-form is in confidence interval of sampled
            assert low <= closed
            assert closed <= high

    def test_weighted_mean_expectation(self) -> None:
        """Test weighted mean expectation."""
        self._test_weighted_mean_moment(closed_form=weighted_mean_expectation, statistic=np.mean, key="loc")

    def test_weighted_mean_variance(self) -> None:
        """Test weighted mean variance."""
        self._test_weighted_mean_moment(closed_form=weighted_mean_variance, statistic=np.var, key="scale")


def _compute_log_expected_power_reference_single(k: int, p: float) -> float:
    """Compute the reference value for compute_log_expected_power."""
    # ln( E[X^p] )
    ks = np.arange(1, k + 1, dtype=np.float64)
    k_sum = (ks**p).sum()
    return np.log(k_sum) - np.log(k)


def _compute_test_compute_log_expected_power_reference(ks: Sequence[int], ps: Sequence[float]) -> float:
    """Compute the reference value for compute_log_expected_power."""
    # $sum( ln( E[X_i^p_i] ) )$.
    return sum(_compute_log_expected_power_reference_single(k=k, p=p) for k, p in zip(ks, ps, strict=True))


@pytest.mark.parametrize(
    ("ks", "ps"),
    [
        # Single elements with various k and p values
        ([5], [-1.0]),
        ([5], [0.0]),
        ([5], [1.0]),
        ([10], [-1.0]),
        ([10], [2.0]),
        ([50], [0.5]),
        ([100], [3.0]),
        # Multiple elements
        ([3, 5, 7], [1.0, 2.0, 0.5]),
        ([10, 20, 30], [0.0, 1.0, 2.0]),
        ([5, 10, 15, 20], [1.0, 1.5, 2.0, 0.5]),
    ],
)
def test_compute_log_expected_power(ks: list[int], ps: list[float]) -> None:
    """Test compute_log_expected_power with single and multiple elements."""
    k_values = np.array(ks)
    powers = np.array(ps)

    expected = _compute_test_compute_log_expected_power_reference(ks, ps)
    result = compute_log_expected_power(k_values, powers)
    assert result == pytest.approx(expected, rel=1e-10)


def test_compute_log_expected_power_batching_consistency() -> None:
    """Test that different memory limits produce the same result."""
    # Use a moderate-sized input
    rng = np.random.default_rng(42)
    k_values = rng.integers(10, 100, size=50)
    powers = rng.uniform(0.5, 3.0, size=50)

    # Compute reference value
    expected = _compute_test_compute_log_expected_power_reference(k_values.tolist(), powers.tolist())

    # Compute with different memory limits - all should match the reference
    result_large = compute_log_expected_power(k_values, powers, memory_limit_elements=10**7)
    result_small = compute_log_expected_power(k_values, powers, memory_limit_elements=100)
    result_tiny = compute_log_expected_power(k_values, powers, memory_limit_elements=10)

    assert result_large == pytest.approx(expected, rel=1e-10)
    assert result_small == pytest.approx(expected, rel=1e-10)
    assert result_tiny == pytest.approx(expected, rel=1e-10)


def test_compute_log_expected_power_sorted_vs_unsorted() -> None:
    """Test that the function handles both sorted and unsorted k_values correctly."""
    # Base data
    k_values = np.array([5, 10, 15, 20])
    powers = np.array([1.0, 1.5, 2.0, 0.5])

    # Indices for different orderings
    unsorted_idx = np.array([2, 0, 3, 1])  # reorders to [15, 5, 20, 10]

    result_sorted = compute_log_expected_power(k_values, powers)
    result_unsorted = compute_log_expected_power(k_values[unsorted_idx], powers[unsorted_idx])

    # Should get the same result regardless of input order
    assert result_sorted == pytest.approx(result_unsorted, rel=1e-10)


@pytest.mark.parametrize("memory_limit_elements", [10**7, 10])
def test_compute_log_expected_power_large_powers(memory_limit_elements: int) -> None:
    """Test that large powers, for which the naive power sum over- or underflows, are handled correctly."""
    # for p = 200, the first terms are ~ 1000^-200 smaller than the largest, i.e., underflow when scaled; a second,
    # moderate power in the same batch checks that only the affected rows are replaced
    ks = np.array([1, 1000, 5, 20])
    ps = np.array([200.0, 200.0, 2.0, 200.0])
    # reference in log-space; the direct power sum would overflow, since 1000^200 = 1e600
    expected = sum(
        scipy.special.logsumexp(p * np.log(np.arange(1, k + 1))) - np.log(k) for k, p in zip(ks, ps, strict=True)
    )
    result = compute_log_expected_power(ks, ps, memory_limit_elements=memory_limit_elements)
    assert np.isfinite(result)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("k", [0, -1])
def test_compute_log_expected_power_invalid_k(k: int) -> None:
    """Test that non-positive upper bounds are rejected."""
    with pytest.raises(ValueError, match="at least 1"):
        compute_log_expected_power(np.array([5, k]), np.array([1.0, 1.0]))


def _assert_valid_survival_function(sf: np.ndarray, k_max: int, atol: float = 0.0) -> None:
    """Assert that the given array is a valid survival function.

    :param sf: The survival function array
    :param k_max: The maximum $k$.
    :param atol: Absolute tolerance for boundary checks and monotonicity
    """
    # 0 to k_max - 1; the value for k_max is always 0
    assert len(sf) == k_max
    # All probabilities should be in [0, 1]
    assert all(sf >= 0.0)
    assert all(sf <= 1.0)
    # Starts at 1
    assert sf[0] == pytest.approx(1.0, abs=atol)
    # Monotonically non-increasing
    # Check monotonicity: sf[i] >= sf[i+1]
    differences = np.diff(sf)
    assert all(differences <= atol)


def test_median_survival_function_single_candidate() -> None:
    """Test with a single variable."""
    # Single variable with k=10
    num_candidates = np.array([10])
    sf = truncated_median_survival_function(num_candidates)

    # For single variable, median is just that variable
    # P(X > x) = (k - x) / k for x in [0, k)
    expected = np.linspace(1.0, 0.0, 11)[:-1]
    np.testing.assert_allclose(sf, expected, atol=1e-10)


@pytest.mark.parametrize(
    "num_candidates",
    [
        pytest.param(np.full(3, 5), id="uniform_candidates"),
        pytest.param(np.array([3, 5, 7]), id="different_candidates"),
        pytest.param(np.full(2, 4), id="two_variables_even"),
        pytest.param(np.full(3, 6), id="three_variables_odd"),
    ],
)
def test_median_survival_function_basic_properties(num_candidates: np.ndarray) -> None:
    """Test basic survival function properties for various candidate configurations."""
    sf = truncated_median_survival_function(num_candidates)
    _assert_valid_survival_function(sf, k_max=int(num_candidates.max()))


def test_median_survival_function_against_simulation() -> None:
    """Test against empirical simulation for validation."""
    generator = np.random.default_rng(seed=42)
    num_candidates = np.array([10, 15, 20])

    # Compute analytical survival function
    sf = truncated_median_survival_function(num_candidates)

    # Run simulation
    n_samples = 10_000
    samples = np.array([np.median([generator.integers(1, k + 1) for k in num_candidates]) for _ in range(n_samples)])

    # Compute empirical survival function
    empirical_sf = np.array([(samples > x).mean() for x in range(len(sf))])

    # The analytical result should be close to empirical (with some tolerance)
    np.testing.assert_allclose(sf, empirical_sf, rtol=0.05, atol=1e-9)


def _brute_force_median_moments(num_candidates: Sequence[int]) -> tuple[float, float]:
    """Enumerate all rank tuples to get the exact mean and variance of `np.median`."""
    medians = np.array([np.median(ranks) for ranks in itertools.product(*(range(1, k + 1) for k in num_candidates))])
    return medians.mean().item(), medians.var().item()


MEDIAN_BRUTE_FORCE_CASES = [
    pytest.param([5], id="single"),
    pytest.param([5, 5, 5], id="odd-single-k"),
    pytest.param([5, 5, 5, 5], id="even-single-k"),
    pytest.param([6, 6], id="two"),
    pytest.param([3, 5, 7], id="odd-multi-k"),
    pytest.param([4, 4, 6, 6], id="even-multi-k"),
    pytest.param([2, 3, 4, 5, 6, 6], id="even-six"),
    pytest.param([1, 1, 3, 3], id="with-single-candidate"),
]


@pytest.mark.parametrize("num_candidates", MEDIAN_BRUTE_FORCE_CASES)
def test_median_moments_brute_force(num_candidates: list[int]) -> None:
    """Compare the closed-form mean and variance of the median to exhaustive enumeration."""
    expected_mean, expected_variance = _brute_force_median_moments(num_candidates)
    ks = np.asarray(num_candidates)
    mean, variance = compute_median_moments(ks)
    assert mean == pytest.approx(expected_mean, abs=1e-9)
    assert variance == pytest.approx(expected_variance, abs=1e-9)
    assert compute_median_mean(ks) == pytest.approx(expected_mean, abs=1e-9)
    # the metric uses the same code path
    metric = pykeen.metrics.ranking.MedianRank()
    assert metric.expected_value(num_candidates=ks) == pytest.approx(expected_mean, abs=1e-9)
    assert metric.variance(num_candidates=ks) == pytest.approx(expected_variance, abs=1e-9)
    assert metric.std(num_candidates=ks) == pytest.approx(expected_variance**0.5, abs=1e-6)


def test_median_survival_function_even_is_upper_median() -> None:
    """For even n, the survival function is that of the upper median, i.e., the order statistic n // 2 + 1."""
    num_candidates = [5, 5, 5, 5]
    upper = np.array([sorted(ranks)[2] for ranks in itertools.product(*(range(1, k + 1) for k in num_candidates))])
    sf = truncated_median_survival_function(np.asarray(num_candidates))
    np.testing.assert_allclose(sf, [(upper > x).mean() for x in range(len(sf))], atol=1e-12)


def test_median_expected_value_even_regression() -> None:
    """Regression test: the expected median of 4 ranks with k=5 is 3.0, not the upper median 3.5."""
    ks = np.full(4, 5)
    assert pykeen.metrics.ranking.MedianRank().expected_value(num_candidates=ks) == pytest.approx(3.0)


@pytest.mark.parametrize("num_ranks", [1, 2, 3, 4, 50, 51])
@pytest.mark.parametrize("k", [1, 2, 7])
def test_median_variance_non_negative(num_ranks: int, k: int) -> None:
    """The variance must never be negative (e.g., due to cancellation), so that the standard deviation is defined."""
    metric = pykeen.metrics.ranking.MedianRank()
    ks = np.full(num_ranks, k)
    assert metric.variance(num_candidates=ks) >= 0.0
    assert metric.std(num_candidates=ks) >= 0.0


def test_median_variance_degenerate() -> None:
    """If there is a single candidate, the median is deterministic."""
    assert compute_median_moments(np.ones(4, dtype=int)) == (1.0, 0.0)


def test_median_variance_fallback_to_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """For even n with multiple k whose exact variance is too expensive, the sampling path is used."""
    monkeypatch.setattr(pykeen.metrics.utils, "_MAX_PAIRWISE_WORK", 0.0)
    ks = np.array([4, 4, 6, 6])
    metric = pykeen.metrics.ranking.MedianRank()
    with pytest.raises(NotImplementedError):
        compute_median_moments(ks)
    with pytest.raises(pykeen.metrics.ranking.NoClosedFormError):
        metric.variance(num_candidates=ks)
    expected_value, expected_variance = _brute_force_median_moments(ks.tolist())
    estimate = metric.variance(num_candidates=ks, num_samples=20_000, generator=np.random.default_rng(42))
    assert estimate == pytest.approx(expected_variance, rel=0.1)
    # the expectation is always exact
    assert metric.expected_value(num_candidates=ks) == pytest.approx(expected_value)


@pytest.mark.parametrize("num_ranks", [2_000, 2_001])
def test_median_moments_single_k_large(num_ranks: int) -> None:
    """Smoke test: with a single k, the cost is independent of the number of ranks; compare to simulation."""
    k = 1_500
    start = time.perf_counter()
    mean, variance = compute_median_moments(np.full(num_ranks, k))
    assert time.perf_counter() - start < 5.0
    # median of many uniform ranks concentrates around the center
    assert mean == pytest.approx((k + 1) / 2, abs=0.5)
    generator = np.random.default_rng(seed=0)
    samples = np.median(generator.integers(1, k + 1, size=(2_000, num_ranks)), axis=1)
    assert variance == pytest.approx(samples.var(), rel=0.15)


def test_median_moments_multiple_k_against_simulation() -> None:
    """Compare the exact moments for many distinct k (even and odd n) to a simulation."""
    generator = np.random.default_rng(seed=1)
    for n in (40, 41):
        ks = generator.integers(20, 60, size=n)
        samples = np.median(generator.integers(1, ks[None, :] + 1, size=(50_000, n)), axis=1)
        mean, variance = compute_median_moments(ks)
        assert mean == pytest.approx(samples.mean(), abs=0.1)
        assert variance == pytest.approx(samples.var(), rel=0.05)


def test_generate_num_candidates_and_ranks_range() -> None:
    """Test that the maximum number of candidates is reachable, and all values are within valid ranges."""
    max_num_candidates = 5
    ranks, num_candidates = pykeen.metrics.ranking.generate_num_candidates_and_ranks(
        num_ranks=1_000, max_num_candidates=max_num_candidates, seed=42
    )
    assert num_candidates.min() >= 1
    assert num_candidates.max() == max_num_candidates
    assert (ranks >= 1).all()
    assert (ranks <= num_candidates).all()
