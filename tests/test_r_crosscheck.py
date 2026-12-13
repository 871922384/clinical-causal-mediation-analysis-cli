"""Numerical cross-check against the R 4.6.1 reference file.

``examples/r_cross_check.R`` re-derives every quantity with base R ``stats``
and writes ``tests/r_reference_mediation.json``.  This module asserts agreement
to better than ``1e-11`` on point estimates, covariance matrices, the Sobel
test and the sensitivity curve.
"""

from __future__ import annotations

import json
import unittest

from clinical_mediation_cli.mediation import fit_mediation
from clinical_mediation_cli.sensitivity import sensitivity
from tests.helpers import (
    REFERENCE,
    linear_design,
    linear_spec,
    logit_design,
    logit_spec,
)

DELTA = 1e-11


def _load() -> dict:
    with open(REFERENCE, "r", encoding="utf-8") as handle:
        return json.load(handle)


REF = _load()


def _coef_map(names: list[str], values: list[float]) -> dict[str, float]:
    return dict(zip(names, values))


class TestReferenceMetadata(unittest.TestCase):
    def test_r_version(self):
        # The committed reference was produced by R 4.6.1.  CI may regenerate it
        # with the pinned R release, so accept any R 4.x patch but require a
        # well-formed version string.
        self.assertRegex(REF["meta"]["r_version"], r"^R version 4\.\d+\.\d+")

    def test_sample_size(self):
        self.assertEqual(REF["meta"]["n"], 400)

    def test_dataset(self):
        self.assertEqual(REF["meta"]["dataset"], "examples/syn_trial_mediation.csv")

    def test_term_orders_differ_by_design(self):
        self.assertIn("treatment:mediator", REF["terms"]["interaction"])
        self.assertNotIn("treatment:mediator", REF["terms"]["outcome"])


class TestLinearReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_mediation(linear_design(), linear_spec())
        cls.r = REF["linear"]

    def test_mediator_coefficients(self):
        for got, want in zip(self.fit.mediator_model.coef, self.r["coef_m"]):
            self.assertAlmostEqual(got, want, delta=DELTA)

    def test_outcome_coefficients(self):
        for got, want in zip(self.fit.outcome_model.coef, self.r["coef_y"]):
            self.assertAlmostEqual(got, want, delta=DELTA)

    def test_mediator_covariance(self):
        p = len(self.r["coef_m"])
        for i in range(p):
            for j in range(p):
                self.assertAlmostEqual(
                    self.fit.mediator_model.cov[i][j], self.r["vcov_m"][i][j], delta=DELTA
                )

    def test_outcome_covariance(self):
        p = len(self.r["coef_y"])
        for i in range(p):
            for j in range(p):
                self.assertAlmostEqual(
                    self.fit.outcome_model.cov[i][j], self.r["vcov_y"][i][j], delta=DELTA
                )

    def test_standard_errors(self):
        for got, want in zip(self.fit.mediator_model.se, self.r["se_m"]):
            self.assertAlmostEqual(got, want, delta=DELTA)
        for got, want in zip(self.fit.outcome_model.se, self.r["se_y"]):
            self.assertAlmostEqual(got, want, delta=DELTA)

    def test_residual_sigmas(self):
        self.assertAlmostEqual(self.fit.sigma_m, self.r["sigma_m"], delta=DELTA)
        self.assertAlmostEqual(self.fit.sigma_y, self.r["sigma_y"], delta=DELTA)

    def test_effect_decomposition(self):
        for name in (
            "acme_control",
            "acme_treated",
            "acme_average",
            "ade_control",
            "ade_treated",
            "ade_average",
            "total_effect",
            "proportion_mediated",
        ):
            with self.subTest(name=name):
                self.assertAlmostEqual(getattr(self.fit, name), self.r[name], delta=DELTA)

    def test_sobel_family(self):
        pairs = {
            "se": "sobel_se",
            "aroian_se": "aroian_se",
            "goodman_se": "goodman_se",
            "z": "sobel_z",
            "p_value": "sobel_p",
        }
        for py_key, r_key in pairs.items():
            with self.subTest(key=py_key):
                self.assertAlmostEqual(self.fit.sobel[py_key], self.r[r_key], delta=DELTA)

    def test_identity_holds_with_reference_values(self):
        self.assertAlmostEqual(
            self.r["acme_treated"] + self.r["ade_control"], self.r["total_effect"], delta=DELTA
        )
        self.assertAlmostEqual(
            self.r["acme_control"] + self.r["ade_treated"], self.r["total_effect"], delta=DELTA
        )


class TestInteractionReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = linear_design()
        cls.fit = fit_mediation(cls.design, linear_spec(interaction=True))
        cls.r = REF["linear_interaction"]

    def test_coefficients_mapped_by_name(self):
        python = _coef_map(self.fit.outcome_model.names, self.fit.outcome_model.coef)
        reference = _coef_map(REF["terms"]["interaction"], self.r["coef_y"])
        for term, want in reference.items():
            with self.subTest(term=term):
                self.assertAlmostEqual(python[term], want, delta=DELTA)

    def test_conditional_effects(self):
        for name in (
            "acme_control",
            "acme_treated",
            "acme_average",
            "ade_control",
            "ade_treated",
            "ade_average",
            "total_effect",
        ):
            with self.subTest(name=name):
                self.assertAlmostEqual(getattr(self.fit, name), self.r[name], delta=DELTA)

    def test_mediator_means(self):
        a = self.fit.mediator_model.coef
        design = self.design
        extra = sum(
            sum(a[2 + j] * design.covariates[i][j] for j in range(len(design.covariate_names)))
            for i in range(design.n)
        ) / design.n
        mbar0 = a[0] + extra
        self.assertAlmostEqual(mbar0, self.r["mbar0"], delta=DELTA)
        self.assertAlmostEqual(mbar0 + a[1], self.r["mbar1"], delta=DELTA)

    def test_interaction_identity(self):
        self.assertAlmostEqual(
            self.r["acme_treated"] + self.r["ade_control"], self.r["total_effect"], delta=DELTA
        )
        self.assertAlmostEqual(
            self.r["acme_control"] + self.r["ade_treated"], self.r["total_effect"], delta=DELTA
        )


class TestLogisticReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_mediation(logit_design(), logit_spec())
        cls.r = REF["logit"]

    def test_coefficients_mapped_by_name(self):
        python = _coef_map(self.fit.outcome_model.names, self.fit.outcome_model.coef)
        reference = _coef_map(REF["terms"]["logit"], self.r["coef_y"])
        for term, want in reference.items():
            with self.subTest(term=term):
                self.assertAlmostEqual(python[term], want, delta=DELTA)

    def test_covariance_at_converged_mle(self):
        r_names = REF["terms"]["logit"]
        p_names = self.fit.outcome_model.names
        for i, name_i in enumerate(r_names):
            for j, name_j in enumerate(r_names):
                pi = p_names.index(name_i)
                pj = p_names.index(name_j)
                self.assertAlmostEqual(
                    self.fit.outcome_model.cov[pi][pj],
                    self.r["vcov_y"][i][j],
                    delta=DELTA,
                )

    def test_standard_errors(self):
        r_names = REF["terms"]["logit"]
        for i, name in enumerate(r_names):
            self.assertAlmostEqual(
                self.fit.outcome_model.se[self.fit.outcome_model.names.index(name)],
                self.r["se_y"][i],
                delta=DELTA,
            )

    def test_deviance(self):
        self.assertAlmostEqual(
            self.fit.outcome_model.deviance, self.r["deviance"], delta=DELTA
        )

    def test_potential_means(self):
        mapping = {
            "p00": (0.0, 0.0),
            "p01": (0.0, 1.0),
            "p10": (1.0, 0.0),
            "p11": (1.0, 1.0),
        }
        for name, key in mapping.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(self.fit.potential[key], self.r[name], delta=DELTA)

    def test_effects(self):
        for name in (
            "acme_control",
            "acme_treated",
            "acme_average",
            "ade_control",
            "ade_treated",
            "ade_average",
            "total_effect",
        ):
            with self.subTest(name=name):
                self.assertAlmostEqual(getattr(self.fit, name), self.r[name], delta=DELTA)


class TestSensitivityReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = sensitivity(linear_design(), linear_spec(), n_sims=20, seed=1)
        cls.r = REF["linear"]

    def test_rho_at_zero(self):
        self.assertAlmostEqual(self.result.rho_at_zero, self.r["rho_at_zero"], delta=DELTA)

    def test_r2_product(self):
        self.assertAlmostEqual(
            self.result.r2_product_at_zero, self.r["r2_product_at_zero"], delta=DELTA
        )

    def test_rho_grid(self):
        rho_values = [row.rho for row in self.result.grid]
        self.assertEqual(len(rho_values), len(self.r["rho_grid"]))
        for got, want in zip(rho_values, self.r["rho_grid"]):
            self.assertAlmostEqual(got, want, delta=DELTA)

    def test_acme_by_rho(self):
        for index, (row, want) in enumerate(zip(self.result.grid, self.r["acme_by_rho"])):
            with self.subTest(index=index, rho=row.rho):
                self.assertAlmostEqual(row.acme, want, delta=DELTA)

    def test_total_effect_invariant_across_grid(self):
        for row in self.result.grid:
            self.assertAlmostEqual(row.total_effect, self.r["total_effect"], delta=DELTA)


class TestMaxDeltaBudget(unittest.TestCase):
    def test_all_linear_deltas_under_budget(self):
        fit = fit_mediation(linear_design(), linear_spec())
        r = REF["linear"]
        deltas = [
            abs(got - want)
            for got, want in zip(fit.mediator_model.coef, r["coef_m"])
        ]
        deltas += [
            abs(got - want) for got, want in zip(fit.outcome_model.coef, r["coef_y"])
        ]
        deltas += [abs(fit.sigma_m - r["sigma_m"]), abs(fit.sigma_y - r["sigma_y"])]
        deltas += [
            abs(fit.acme_average - r["acme_average"]),
            abs(fit.ade_average - r["ade_average"]),
            abs(fit.total_effect - r["total_effect"]),
            abs(fit.sobel["se"] - r["sobel_se"]),
        ]
        self.assertLess(max(deltas), DELTA)


if __name__ == "__main__":
    unittest.main()
