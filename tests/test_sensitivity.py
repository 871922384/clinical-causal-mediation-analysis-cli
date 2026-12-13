"""Tests for the Imai-Keele-Yamamoto rho sensitivity analysis."""

from __future__ import annotations

import unittest

from clinical_mediation_cli.mediation import AnalysisError
from clinical_mediation_cli.sensitivity import (
    components,
    parse_rho_grid,
    sensitivity,
)
from tests.helpers import linear_design, linear_spec, logit_design, logit_spec


class TestParseRhoGrid(unittest.TestCase):
    def test_default_range(self):
        grid = parse_rho_grid("-0.9:0.9:0.05")
        self.assertEqual(len(grid), 37)
        self.assertAlmostEqual(grid[0], -0.9, places=12)
        self.assertAlmostEqual(grid[-1], 0.9, places=12)

    def test_step_included(self):
        grid = parse_rho_grid("-0.2:0.2:0.1")
        self.assertEqual(len(grid), 5)
        for got, want in zip(grid, (-0.2, -0.1, 0.0, 0.1, 0.2)):
            self.assertAlmostEqual(got, want, places=12)

    def test_rejects_wrong_shape(self):
        for text in ("0.5", "0:1", "0:1:0.1:0.2"):
            with self.subTest(text=text):
                with self.assertRaises(AnalysisError):
                    parse_rho_grid(text)

    def test_rejects_non_numeric(self):
        with self.assertRaises(AnalysisError):
            parse_rho_grid("a:b:c")

    def test_rejects_non_positive_step(self):
        for text in ("-0.5:0.5:0", "-0.5:0.5:-0.1"):
            with self.subTest(text=text):
                with self.assertRaises(AnalysisError):
                    parse_rho_grid(text)

    def test_rejects_endpoints_outside_open_unit_interval(self):
        for text in ("-1:0.5:0.1", "-0.5:1:0.1", "-1.2:0.5:0.1"):
            with self.subTest(text=text):
                with self.assertRaises(AnalysisError):
                    parse_rho_grid(text)

    def test_rejects_inverted_range(self):
        with self.assertRaises(AnalysisError):
            parse_rho_grid("0.5:-0.5:0.1")

    def test_rejects_too_few_points(self):
        with self.assertRaises(AnalysisError):
            parse_rho_grid("0.0:0.0:0.1")

    def test_rejects_too_dense(self):
        with self.assertRaises(AnalysisError):
            parse_rho_grid("-0.9:0.9:0.001")

    def test_values_are_snapped(self):
        for value in parse_rho_grid("-0.33:0.33:0.11"):
            self.assertEqual(value, round(value, 10))


class TestSensitivityEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = sensitivity(linear_design(), linear_spec(), n_sims=40, seed=11)
        cls.base = components(linear_design(), linear_spec())

    def test_grid_length(self):
        self.assertEqual(len(self.result.grid), 37)

    def test_acme_hat(self):
        self.assertAlmostEqual(
            self.result.acme_hat, self.base.a1 * self.base.b2, delta=1e-12
        )

    def test_rho_at_zero_formula(self):
        expected = self.base.b2 * self.base.sigma_m / self.base.sigma_y
        self.assertAlmostEqual(self.result.rho_at_zero, expected, delta=1e-12)

    def test_r2_product_at_zero(self):
        self.assertAlmostEqual(
            self.result.r2_product_at_zero,
            self.result.rho_at_zero ** 2,
            delta=1e-12,
        )

    def test_acme_at_rho_zero_equals_acme_hat(self):
        found = min(self.result.grid, key=lambda row: abs(row.rho))
        self.assertAlmostEqual(found.rho, 0.0, places=12)
        self.assertAlmostEqual(found.acme, self.result.acme_hat, delta=1e-12)

    def test_acme_vanishes_at_rho_at_zero(self):
        scale = self.base.sigma_y / self.base.sigma_m
        self.assertAlmostEqual(
            self.base.a1 * (self.base.b2 - self.result.rho_at_zero * scale),
            0.0,
            delta=1e-12,
        )

    def test_acme_row_formula(self):
        scale = self.base.sigma_y / self.base.sigma_m
        for row in self.result.grid:
            with self.subTest(rho=row.rho):
                self.assertAlmostEqual(
                    row.acme,
                    self.base.a1 * (self.base.b2 - row.rho * scale),
                    delta=1e-12,
                )

    def test_total_effect_invariant(self):
        for row in self.result.grid:
            with self.subTest(rho=row.rho):
                self.assertAlmostEqual(row.total_effect, self.result.total_effect, delta=1e-10)

    def test_ade_moves_opposite_to_acme(self):
        scale = self.base.sigma_y / self.base.sigma_m
        for row in self.result.grid:
            with self.subTest(rho=row.rho):
                self.assertAlmostEqual(
                    row.ade,
                    self.base.ade + row.rho * self.base.a1 * scale,
                    delta=1e-10,
                )
                self.assertAlmostEqual(
                    row.acme + row.ade, self.result.total_effect, delta=1e-10
                )

    def test_r2_product_column(self):
        for row in self.result.grid:
            with self.subTest(rho=row.rho):
                self.assertAlmostEqual(row.r2_product, row.rho * row.rho, delta=1e-15)

    def test_interval_ordering(self):
        for row in self.result.grid:
            with self.subTest(rho=row.rho):
                self.assertLessEqual(row.ci_low, row.ci_high)
                self.assertGreaterEqual(row.se, 0.0)

    def test_zero_crossing_matches_rho_at_zero(self):
        self.assertIsNotNone(self.result.zero_crossing)
        self.assertAlmostEqual(
            self.result.zero_crossing, self.result.rho_at_zero, places=2
        )

    def test_zero_crossing_when_rho_at_zero_in_range(self):
        self.assertGreaterEqual(self.result.rho_at_zero, -0.9)
        self.assertLessEqual(self.result.rho_at_zero, 0.9)

    def test_deterministic_same_seed(self):
        again = sensitivity(linear_design(), linear_spec(), n_sims=40, seed=11)
        self.assertEqual(
            [row.ci_low for row in again.grid], [row.ci_low for row in self.result.grid]
        )
        self.assertEqual(
            [row.ci_high for row in again.grid],
            [row.ci_high for row in self.result.grid],
        )

    def test_boundary_crosses_zero(self):
        acme_left = self.result.grid[0].acme
        acme_right = self.result.grid[-1].acme
        self.assertGreater(acme_left, 0.0)
        self.assertLess(acme_right, 0.0)

    def test_to_dict_schema(self):
        payload = self.result.to_dict()
        self.assertEqual(payload["engine"], "sensitivity")
        for key in (
            "rho_at_zero",
            "r2_product_at_zero",
            "zero_crossing",
            "acme_hat",
            "ade_hat",
            "total_effect",
            "grid",
        ):
            self.assertIn(key, payload)
        self.assertEqual(len(payload["grid"]), 37)
        self.assertTrue(payload["acme_at_zero_within_range"])

    def test_to_dict_grid_row_fields(self):
        row = self.result.to_dict()["grid"][0]
        self.assertEqual(
            sorted(row),
            ["acme", "ade", "ci_high", "ci_low", "r2_product", "rho", "se", "total_effect"],
        )


class TestSensitivityOptions(unittest.TestCase):
    def test_custom_grid(self):
        result = sensitivity(
            linear_design(),
            linear_spec(),
            rho_values=[-0.25, 0.0, 0.25],
            n_sims=20,
            seed=2,
        )
        self.assertEqual([row.rho for row in result.grid], [-0.25, 0.0, 0.25])

    def test_crossing_none_when_grid_avoids_zero(self):
        result = sensitivity(
            linear_design(),
            linear_spec(),
            rho_values=[0.1, 0.2, 0.3],
            n_sims=20,
            seed=2,
        )
        self.assertIsNone(result.zero_crossing)

    def test_crossing_exact_grid_point(self):
        # rho_at_zero for the bundled data is approximately -0.49.
        result = sensitivity(
            linear_design(),
            linear_spec(),
            rho_values=[-0.6, -0.5, -0.4],
            n_sims=20,
            seed=2,
        )
        self.assertIsNotNone(result.zero_crossing)

    def test_rejects_interaction(self):
        with self.assertRaises(AnalysisError):
            sensitivity(linear_design(), linear_spec(interaction=True), n_sims=20)

    def test_rejects_logit(self):
        with self.assertRaises(AnalysisError):
            sensitivity(logit_design(), logit_spec(), n_sims=20)

    def test_rejects_single_rho(self):
        with self.assertRaises(AnalysisError):
            sensitivity(linear_design(), linear_spec(), rho_values=[0.0], n_sims=20)

    def test_rejects_rho_outside_range(self):
        for rho in (-1.0, 1.0, 1.5):
            with self.subTest(rho=rho):
                with self.assertRaises(AnalysisError):
                    sensitivity(
                        linear_design(), linear_spec(), rho_values=[-0.1, rho], n_sims=20
                    )

    def test_rejects_small_n_sims(self):
        with self.assertRaises(AnalysisError):
            sensitivity(linear_design(), linear_spec(), n_sims=5)

    def test_rejects_bad_alpha(self):
        with self.assertRaises(AnalysisError):
            sensitivity(linear_design(), linear_spec(), n_sims=20, alpha=0.0)

    def test_components(self):
        base = components(linear_design(), linear_spec())
        self.assertGreater(base.a1, 0.0)
        self.assertLess(base.b2, 0.0)
        self.assertGreater(base.sigma_m, 0.0)
        self.assertGreater(base.sigma_y, 0.0)
        self.assertAlmostEqual(base.total, base.ade + base.a1 * base.b2, delta=1e-10)


if __name__ == "__main__":
    unittest.main()
