"""Tests for the deterministic Monte-Carlo utilities."""

from __future__ import annotations

import math
import unittest

from clinical_mediation_cli.montecarlo import (
    RandomSource,
    percentile,
    sample_sd,
    simulation_p_value,
    summarise,
)


class TestPercentile(unittest.TestCase):
    def test_median_of_sorted(self):
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0], 0.5), 2.0)

    def test_lower_edge(self):
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0], 0.0), 1.0)

    def test_upper_edge(self):
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0], 1.0), 3.0)

    def test_interpolation(self):
        self.assertAlmostEqual(percentile([0.0, 10.0], 0.25), 2.5)

    def test_single_value(self):
        self.assertAlmostEqual(percentile([4.2], 0.9), 4.2)

    def test_unsorted_input(self):
        self.assertAlmostEqual(percentile([3.0, 1.0, 2.0], 0.5), 2.0)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            percentile([], 0.5)

    def test_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            percentile([1.0], 1.5)


class TestSummaryStatistics(unittest.TestCase):
    def test_sample_sd_known(self):
        self.assertAlmostEqual(sample_sd([1.0, 2.0, 3.0, 4.0]), 1.2909944487358056)

    def test_sample_sd_singleton(self):
        self.assertEqual(sample_sd([5.0]), 0.0)

    def test_sample_sd_constant(self):
        self.assertEqual(sample_sd([2.0, 2.0, 2.0]), 0.0)


class TestPValue(unittest.TestCase):
    def test_symmetric_around_zero(self):
        draws = [-1.0, -0.5, 0.5, 1.0]
        self.assertAlmostEqual(simulation_p_value(draws), 1.0)

    def test_all_positive(self):
        self.assertEqual(simulation_p_value([1.0, 2.0, 3.0]), 0.0)

    def test_bounds(self):
        for draws in ([0.1, 0.2], [-0.1, 0.2], [0.0, 0.0]):
            value = simulation_p_value(draws)
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            simulation_p_value([])


class TestRandomSource(unittest.TestCase):
    def test_same_seed_same_stream(self):
        a = RandomSource(123)
        b = RandomSource(123)
        self.assertEqual([a.uniform() for _ in range(5)], [b.uniform() for _ in range(5)])

    def test_different_seed_differs(self):
        a = RandomSource(1)
        b = RandomSource(2)
        self.assertNotEqual(a.uniform(), b.uniform())

    def test_normals_mean_near_zero(self):
        rng = RandomSource(99)
        values = rng.normals(4000)
        mean = sum(values) / len(values)
        self.assertLess(abs(mean), 0.08)

    def test_normals_variance_near_one(self):
        rng = RandomSource(100)
        values = rng.normals(4000)
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        self.assertAlmostEqual(var, 1.0, delta=0.08)

    def test_chi_square_mean(self):
        rng = RandomSource(5)
        values = [rng.chi_square(4) for _ in range(2000)]
        self.assertAlmostEqual(sum(values) / len(values), 4.0, delta=0.2)

    def test_chi_square_zero_df_raises(self):
        with self.assertRaises(ValueError):
            RandomSource(1).chi_square(0)

    def test_multivariate_normal_mean(self):
        rng = RandomSource(11)
        mean = [1.0, -1.0]
        cov = [[2.0, 0.5], [0.5, 1.0]]
        samples = [rng.multivariate_normal(mean, cov) for _ in range(3000)]
        avg0 = sum(s[0] for s in samples) / len(samples)
        avg1 = sum(s[1] for s in samples) / len(samples)
        self.assertAlmostEqual(avg0, 1.0, delta=0.12)
        self.assertAlmostEqual(avg1, -1.0, delta=0.08)

    def test_multivariate_normal_covariance(self):
        rng = RandomSource(12)
        cov = [[1.0, 0.6], [0.6, 1.0]]
        samples = [rng.multivariate_normal([0.0, 0.0], cov) for _ in range(4000)]
        c01 = sum(s[0] * s[1] for s in samples) / len(samples)
        self.assertAlmostEqual(c01, 0.6, delta=0.06)

    def test_choice_indices_bounds(self):
        rng = RandomSource(3)
        picks = rng.choice_indices(5, 20)
        self.assertEqual(len(picks), 20)
        self.assertTrue(all(0 <= p < 5 for p in picks))

    def test_seed_is_recorded(self):
        self.assertEqual(RandomSource(77).seed, 77)


class TestSummarise(unittest.TestCase):
    def test_keys(self):
        out = summarise([0.1, 0.2, 0.3, 0.4], 0.25)
        self.assertEqual(
            sorted(out),
            ["ci_high", "ci_low", "estimate", "n_sims", "p_value", "se"],
        )

    def test_estimate_passthrough(self):
        self.assertAlmostEqual(summarise([1.0, 2.0], 1.5)["estimate"], 1.5)

    def test_ci_ordering(self):
        out = summarise([-2.0, -1.0, 0.5, 2.0], 0.0)
        self.assertLess(out["ci_low"], out["ci_high"])

    def test_n_sims(self):
        self.assertEqual(summarise([1.0, 2.0, 3.0], 2.0)["n_sims"], 3)


if __name__ == "__main__":
    unittest.main()
