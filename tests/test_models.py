"""Tests for the OLS and logistic regression engines."""

from __future__ import annotations

import math
import unittest

from clinical_mediation_cli.models import (
    LogisticFit,
    LinearFit,
    RegressionError,
    fit_logit,
    fit_ols,
)


def simple_data(n=60, seed=11, slope=2.0, intercept=1.0, noise=1.0):
    import random

    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(n):
        x = rng.uniform(-2.0, 2.0)
        y = intercept + slope * x + rng.gauss(0.0, noise)
        xs.append(x)
        ys.append(y)
    return [[1.0, v] for v in xs], ys


class TestOLS(unittest.TestCase):
    def setUp(self):
        self.x, self.y = simple_data()
        self.fit = fit_ols(self.y, self.x, ["(Intercept)", "x"])

    def test_type(self):
        self.assertIsInstance(self.fit, LinearFit)

    def test_recovers_intercept(self):
        self.assertAlmostEqual(self.fit.coef[0], 1.0, delta=0.35)

    def test_recovers_slope(self):
        self.assertAlmostEqual(self.fit.coef[1], 2.0, delta=0.12)

    def test_df(self):
        self.assertEqual(self.fit.df, 58)

    def test_sigma_positive(self):
        self.assertGreater(self.fit.sigma, 0.0)

    def test_r_squared_between_zero_and_one(self):
        self.assertGreater(self.fit.r_squared, 0.8)
        self.assertLessEqual(self.fit.r_squared, 1.0)

    def test_residuals_sum_to_zero(self):
        self.assertAlmostEqual(sum(self.fit.residuals), 0.0, places=9)

    def test_residuals_orthogonal_to_predictor(self):
        dot = sum(r * row[1] for r, row in zip(self.fit.residuals, self.x))
        self.assertAlmostEqual(dot, 0.0, places=9)

    def test_se_matches_analytic_slope(self):
        n = len(self.y)
        mean_x = sum(row[1] for row in self.x) / n
        sxx = sum((row[1] - mean_x) ** 2 for row in self.x)
        expected = math.sqrt(self.fit.sigma2 / sxx)
        self.assertAlmostEqual(self.fit.se[1], expected, places=12)

    def test_cov_symmetric(self):
        self.assertAlmostEqual(self.fit.cov[0][1], self.fit.cov[1][0], places=15)

    def test_cov_diagonal_matches_se(self):
        for i in range(2):
            self.assertAlmostEqual(math.sqrt(self.fit.cov[i][i]), self.fit.se[i], places=14)

    def test_term_lookup(self):
        self.assertAlmostEqual(self.fit.term("x"), self.fit.coef[1])

    def test_term_missing_raises(self):
        with self.assertRaises(KeyError):
            self.fit.term("z")

    def test_as_dict_keys(self):
        payload = self.fit.as_dict()
        for key in ("terms", "coefficients", "std_errors", "sigma", "df_residual"):
            self.assertIn(key, payload)

    def test_as_dict_lengths(self):
        payload = self.fit.as_dict()
        self.assertEqual(len(payload["coefficients"]), 2)
        self.assertEqual(len(payload["std_errors"]), 2)


class TestOLSEdgeCases(unittest.TestCase):
    def test_perfect_fit_zero_residual(self):
        x = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
        y = [1.0, 3.0, 5.0]
        fit = fit_ols(y, x, ["a", "b"])
        self.assertAlmostEqual(fit.rss, 0.0, places=18)
        self.assertAlmostEqual(fit.coef[1], 2.0, places=12)

    def test_too_few_observations(self):
        with self.assertRaises(RegressionError):
            fit_ols([1.0, 2.0], [[1.0, 1.0], [1.0, 2.0]], ["a", "b"])

    def test_empty(self):
        with self.assertRaises(RegressionError):
            fit_ols([], [], [])

    def test_ragged_rows(self):
        with self.assertRaises(RegressionError):
            fit_ols([1.0, 2.0, 3.0], [[1.0, 1.0], [1.0], [1.0, 3.0]], ["a", "b"])

    def test_rank_deficient(self):
        with self.assertRaises(RegressionError):
            fit_ols([1.0, 2.0, 3.0, 4.0], [[1, 1], [1, 1], [1, 1], [1, 1]], ["a", "b"])

    def test_single_parameter(self):
        x = [[1.0], [1.0], [1.0], [1.0]]
        y = [2.0, 3.0, 4.0, 5.0]
        fit = fit_ols(y, x, ["mu"])
        self.assertAlmostEqual(fit.coef[0], 3.5, places=12)

    def test_no_variance_response(self):
        x = [[1.0], [1.0], [1.0]]
        fit = fit_ols([2.0, 2.0, 2.0], x, ["mu"])
        self.assertEqual(fit.r_squared, 0.0)


class TestLogistic(unittest.TestCase):
    def setUp(self):
        import random

        rng = random.Random(4)
        xs, ys = [], []
        for _ in range(400):
            x = rng.gauss(0.0, 1.0)
            eta = -0.3 + 1.2 * x
            p = 1.0 / (1.0 + math.exp(-eta))
            xs.append([1.0, x])
            ys.append(1.0 if rng.random() < p else 0.0)
        self.x, self.y = xs, ys
        self.fit = fit_logit(self.y, self.x, ["(Intercept)", "x"])

    def test_type(self):
        self.assertIsInstance(self.fit, LogisticFit)

    def test_converged(self):
        self.assertTrue(self.fit.converged)

    def test_recovers_slope(self):
        self.assertAlmostEqual(self.fit.coef[1], 1.2, delta=0.25)

    def test_recovers_intercept(self):
        self.assertAlmostEqual(self.fit.coef[0], -0.3, delta=0.25)

    def test_se_positive(self):
        self.assertTrue(all(se > 0.0 for se in self.fit.se))

    def test_deviance_below_null(self):
        self.assertLess(self.fit.deviance, self.fit.null_deviance)

    def test_cov_symmetric(self):
        self.assertAlmostEqual(self.fit.cov[0][1], self.fit.cov[1][0], places=14)

    def test_term_lookup(self):
        self.assertAlmostEqual(self.fit.term("x"), self.fit.coef[1])

    def test_as_dict(self):
        payload = self.fit.as_dict()
        self.assertIn("deviance", payload)
        self.assertIn("iterations", payload)

    def test_iterations_recorded(self):
        self.assertGreaterEqual(self.fit.iterations, 1)


class TestLogisticValidation(unittest.TestCase):
    def test_rejects_non_binary(self):
        x = [[1.0], [1.0], [1.0]]
        with self.assertRaises(RegressionError):
            fit_logit([0.0, 1.0, 2.0], x, ["mu"])

    def test_rejects_single_class(self):
        x = [[1.0], [1.0], [1.0], [1.0]]
        with self.assertRaises(RegressionError):
            fit_logit([1.0, 1.0, 1.0, 1.0], x, ["mu"])

    def test_rejects_zero_class(self):
        x = [[1.0], [1.0], [1.0], [1.0]]
        with self.assertRaises(RegressionError):
            fit_logit([0.0, 0.0, 0.0, 0.0], x, ["mu"])

    def test_rejects_too_few_rows(self):
        with self.assertRaises(RegressionError):
            fit_logit([0.0, 1.0], [[1.0, 0.0], [1.0, 1.0]], ["a", "b"])

    def test_rejects_separation(self):
        x = [[1.0, v] for v in range(6)]
        y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        with self.assertRaises(RegressionError):
            fit_logit(y, x, ["a", "b"], max_iter=40)

    def test_ragged(self):
        with self.assertRaises(RegressionError):
            fit_logit([0.0, 1.0, 0.0], [[1.0, 1.0], [1.0], [1.0, 2.0]], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
