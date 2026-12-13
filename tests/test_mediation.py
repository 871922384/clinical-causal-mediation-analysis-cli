"""Tests for the mediation engine: decomposition, interaction and inference."""

from __future__ import annotations

import unittest

from clinical_mediation_cli.mediation import (
    AnalysisError,
    MediationSpec,
    fit_mediation,
    mediate,
    potential_means,
)
from clinical_mediation_cli.data import build_design, load_table
from tests.helpers import JSON_INPUT, LINEAR_CSV, linear_design, linear_spec, logit_design, logit_spec


class TestClosedFormLinear(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_mediation(linear_design(), linear_spec())

    def test_acme_is_a1_times_b2(self):
        a1 = self.fit.mediator_model.coef[1]
        b2 = self.fit.outcome_model.coef[2]
        self.assertAlmostEqual(self.fit.acme_control, a1 * b2, delta=1e-12)

    def test_acme_control_equals_treated_without_interaction(self):
        self.assertAlmostEqual(
            self.fit.acme_control, self.fit.acme_treated, delta=1e-12
        )

    def test_ade_is_treatment_coefficient(self):
        b1 = self.fit.outcome_model.coef[1]
        self.assertAlmostEqual(self.fit.ade_control, b1, delta=1e-12)

    def test_ade_control_equals_treated(self):
        self.assertAlmostEqual(self.fit.ade_control, self.fit.ade_treated, delta=1e-12)

    def test_total_effect(self):
        a1 = self.fit.mediator_model.coef[1]
        b1 = self.fit.outcome_model.coef[1]
        b2 = self.fit.outcome_model.coef[2]
        self.assertAlmostEqual(self.fit.total_effect, b1 + a1 * b2, delta=1e-10)

    def test_identity_first(self):
        left = self.fit.acme_treated + self.fit.ade_control
        self.assertAlmostEqual(left, self.fit.total_effect, delta=1e-10)

    def test_identity_second(self):
        right = self.fit.acme_control + self.fit.ade_treated
        self.assertAlmostEqual(right, self.fit.total_effect, delta=1e-10)

    def test_average_relationship(self):
        self.assertAlmostEqual(
            self.fit.acme_average,
            0.5 * (self.fit.acme_control + self.fit.acme_treated),
            delta=1e-15,
        )

    def test_proportion_mediated(self):
        self.assertAlmostEqual(
            self.fit.proportion_mediated,
            self.fit.acme_average / self.fit.total_effect,
            delta=1e-12,
        )

    def test_proportion_between_zero_and_one(self):
        self.assertGreater(self.fit.proportion_mediated, 0.0)
        self.assertLess(self.fit.proportion_mediated, 1.0)

    def test_potential_outcome_keys(self):
        self.assertEqual(
            sorted(self.fit.potential),
            [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)],
        )

    def test_effect_dict(self):
        effects = self.fit.effects()
        self.assertIn("acme_average", effects)
        self.assertIn("proportion_mediated", effects)


class TestSobel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_mediation(linear_design(), linear_spec())

    def test_present(self):
        self.assertIsNotNone(self.fit.sobel)

    def test_estimate_matches_acme(self):
        self.assertAlmostEqual(
            self.fit.sobel["estimate"], self.fit.acme_control, delta=1e-12
        )

    def test_se_positive(self):
        self.assertGreater(self.fit.sobel["se"], 0.0)

    def test_standard_error_ordering(self):
        self.assertGreaterEqual(
            self.fit.sobel["aroian_se"], self.fit.sobel["se"] - 1e-15
        )
        self.assertLessEqual(self.fit.sobel["goodman_se"], self.fit.sobel["se"] + 1e-15)

    def test_z_is_estimate_over_se(self):
        self.assertAlmostEqual(
            self.fit.sobel["z"],
            self.fit.sobel["estimate"] / self.fit.sobel["se"],
            delta=1e-12,
        )

    def test_p_value_in_range(self):
        self.assertGreaterEqual(self.fit.sobel["p_value"], 0.0)
        self.assertLessEqual(self.fit.sobel["p_value"], 1.0)

    def test_absent_with_interaction(self):
        fit = fit_mediation(linear_design(), linear_spec(interaction=True))
        self.assertIsNone(fit.sobel)

    def test_absent_for_logit(self):
        fit = fit_mediation(logit_design(), logit_spec())
        self.assertIsNone(fit.sobel)


class TestInteraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_mediation(linear_design(), linear_spec(interaction=True))

    def test_acme_control_formula(self):
        a1 = self.fit.mediator_model.coef[1]
        b2 = self.fit.outcome_model.coef[2]
        self.assertAlmostEqual(self.fit.acme_control, a1 * b2, delta=1e-10)

    def test_acme_treated_formula(self):
        a1 = self.fit.mediator_model.coef[1]
        b2 = self.fit.outcome_model.coef[2]
        b3 = self.fit.outcome_model.coef[3]
        self.assertAlmostEqual(self.fit.acme_treated, a1 * (b2 + b3), delta=1e-10)

    def test_identity(self):
        left = self.fit.acme_treated + self.fit.ade_control
        right = self.fit.acme_control + self.fit.ade_treated
        self.assertAlmostEqual(left, self.fit.total_effect, delta=1e-10)
        self.assertAlmostEqual(right, self.fit.total_effect, delta=1e-10)

    def test_conditional_effects_differ(self):
        self.assertNotAlmostEqual(
            self.fit.acme_control, self.fit.acme_treated, places=6
        )

    def test_ade_uses_mediator_mean(self):
        a0 = self.fit.mediator_model.coef[0]
        a1 = self.fit.mediator_model.coef[1]
        n = self.fit.n
        a_cov = self.fit.mediator_model.coef[2:]
        mean_contrib = sum(
            sum(a_cov[j] * self.fit.design.covariates[i][j] for j in range(len(a_cov)))
            for i in range(n)
        ) / n
        b1 = self.fit.outcome_model.coef[1]
        b3 = self.fit.outcome_model.coef[3]
        expected = b1 + b3 * (a0 + mean_contrib)
        self.assertAlmostEqual(self.fit.ade_control, expected, delta=1e-10)

    def test_total_effect_follows_interaction_formula(self):
        # With an exposure-mediator product term the model-implied total effect
        # is c1 + a1*b2 + b3*E[M(1)].  It differs from the no-interaction fit by
        # b3*E[M(1)], so it must not be asserted equal to the plain fit.
        design = linear_design()
        a = self.fit.mediator_model.coef
        b = self.fit.outcome_model.coef
        n = self.fit.n
        mbar1 = a[0] + a[1] + sum(
            sum(a[2 + j] * design.covariates[i][j] for j in range(len(design.covariate_names)))
            for i in range(n)
        ) / n
        expected = b[1] + a[1] * b[2] + b[3] * mbar1
        self.assertAlmostEqual(self.fit.total_effect, expected, delta=1e-10)

    def test_total_effect_no_interaction_matches_reduced_model(self):
        plain = fit_mediation(linear_design(), linear_spec(interaction=False))
        from clinical_mediation_cli.models import fit_ols

        design = linear_design()
        reduced = [
            [1.0, design.treatment[i]] + list(design.covariates[i])
            for i in range(design.n)
        ]
        fit = fit_ols(design.y, reduced, ["(Intercept)"] + design.mediator_names()[1:])
        self.assertAlmostEqual(plain.total_effect, fit.coef[1], delta=1e-10)


class TestLogisticOutcome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit_mediation(logit_design(), logit_spec())

    def test_potential_means_are_probabilities(self):
        for value in self.fit.potential.values():
            self.assertGreater(value, 0.0)
            self.assertLess(value, 1.0)

    def test_acme_within_minus_one_and_one(self):
        self.assertGreater(self.fit.acme_control, -1.0)
        self.assertLess(self.fit.acme_control, 1.0)

    def test_identity(self):
        left = self.fit.acme_treated + self.fit.ade_control
        self.assertAlmostEqual(left, self.fit.total_effect, delta=1e-10)

    def test_identity_other_way(self):
        right = self.fit.acme_control + self.fit.ade_treated
        self.assertAlmostEqual(right, self.fit.total_effect, delta=1e-10)

    def test_sigma_y_is_latent_one(self):
        self.assertEqual(self.fit.sigma_y, 1.0)

    def test_proportion_mediated_finite(self):
        self.assertIsNotNone(self.fit.proportion_mediated)

    def test_logit_interaction_runs(self):
        fit = fit_mediation(logit_design(), logit_spec(interaction=True))
        self.assertAlmostEqual(
            fit.acme_treated + fit.ade_control, fit.total_effect, delta=1e-10
        )


class TestPotentialMeansDirect(unittest.TestCase):
    def test_linear_matches_manual(self):
        design = linear_design()
        fit = fit_mediation(design, linear_spec())
        out = potential_means(
            fit.mediator_model.coef,
            fit.outcome_model.coef,
            design,
            interaction=False,
            family="linear",
            sigma_m=fit.sigma_m,
        )
        for key in ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)):
            self.assertAlmostEqual(out[key], fit.potential[key], delta=1e-12)

    def test_logit_matches_engine(self):
        design = logit_design()
        fit = fit_mediation(design, logit_spec())
        out = potential_means(
            fit.mediator_model.coef,
            fit.outcome_model.coef,
            design,
            interaction=False,
            family="logit",
            sigma_m=fit.sigma_m,
        )
        self.assertAlmostEqual(out[(0.0, 0.0)], fit.potential[(0.0, 0.0)], delta=1e-12)


class TestMediateInference(unittest.TestCase):
    def test_quasi_bayes_summary_shape(self):
        result = mediate(linear_design(), linear_spec(), n_sims=60, seed=1)
        self.assertEqual(result.sim_method, "quasi-bayes")
        self.assertEqual(result.acme.n_sims, 60)

    def test_point_estimate_is_analytical(self):
        result = mediate(linear_design(), linear_spec(), n_sims=40, seed=1)
        self.assertAlmostEqual(result.acme.estimate, result.fit.acme_average, delta=1e-15)

    def test_ci_ordering_linear(self):
        result = mediate(linear_design(), linear_spec(), n_sims=200, seed=5)
        self.assertLess(result.acme.ci_low, result.acme.ci_high)

    def test_ci_brackets_estimate(self):
        result = mediate(linear_design(), linear_spec(), n_sims=200, seed=5)
        self.assertLessEqual(result.acme.ci_low, result.acme.estimate)
        self.assertGreaterEqual(result.acme.ci_high, result.acme.estimate)

    def test_se_positive(self):
        result = mediate(linear_design(), linear_spec(), n_sims=80, seed=3)
        self.assertGreater(result.acme.se, 0.0)

    def test_deterministic_same_seed(self):
        a = mediate(linear_design(), linear_spec(), n_sims=80, seed=17)
        b = mediate(linear_design(), linear_spec(), n_sims=80, seed=17)
        self.assertEqual(a.acme.ci_low, b.acme.ci_low)
        self.assertEqual(a.acme.ci_high, b.acme.ci_high)
        self.assertEqual(a.acme.p_value, b.acme.p_value)

    def test_different_seed_changes_ci(self):
        a = mediate(linear_design(), linear_spec(), n_sims=80, seed=17)
        b = mediate(linear_design(), linear_spec(), n_sims=80, seed=18)
        self.assertNotEqual(a.acme.ci_low, b.acme.ci_low)

    def test_bootstrap_runs(self):
        result = mediate(
            linear_design(), linear_spec(), sim_method="bootstrap", n_sims=40, seed=2
        )
        self.assertEqual(result.sim_method, "bootstrap")
        self.assertGreater(result.acme.se, 0.0)

    def test_bootstrap_deterministic(self):
        a = mediate(linear_design(), linear_spec(), sim_method="bootstrap", n_sims=30, seed=9)
        b = mediate(linear_design(), linear_spec(), sim_method="bootstrap", n_sims=30, seed=9)
        self.assertEqual(a.acme.ci_low, b.acme.ci_low)

    def test_interaction_inference(self):
        result = mediate(linear_design(), linear_spec(interaction=True), n_sims=60, seed=4)
        self.assertLess(result.acme.ci_low, result.acme.ci_high)
        self.assertLess(result.ade.ci_low, result.ade.ci_high)

    def test_logit_inference(self):
        result = mediate(logit_design(), logit_spec(), n_sims=60, seed=6)
        self.assertLess(result.acme.ci_low, result.acme.ci_high)
        self.assertGreater(result.acme.se, 0.0)

    def test_proportion_mediated_summary(self):
        result = mediate(linear_design(), linear_spec(), n_sims=100, seed=7)
        self.assertIsNotNone(result.proportion_mediated)
        self.assertLessEqual(
            result.proportion_mediated.ci_low, result.proportion_mediated.ci_high
        )

    def test_p_value_bounds(self):
        result = mediate(linear_design(), linear_spec(), n_sims=80, seed=8)
        for summary in (result.acme, result.ade, result.total_effect):
            self.assertGreaterEqual(summary.p_value, 0.0)
            self.assertLessEqual(summary.p_value, 1.0)

    def test_rejects_small_n_sims(self):
        with self.assertRaises(AnalysisError):
            mediate(linear_design(), linear_spec(), n_sims=5)

    def test_rejects_bad_alpha(self):
        with self.assertRaises(AnalysisError):
            mediate(linear_design(), linear_spec(), n_sims=20, alpha=1.5)

    def test_rejects_bad_method(self):
        with self.assertRaises(AnalysisError):
            mediate(linear_design(), linear_spec(), sim_method="magic")

    def test_to_dict_structure(self):
        result = mediate(linear_design(), linear_spec(), n_sims=30, seed=1)
        payload = result.to_dict()
        self.assertEqual(payload["engine"], "mediate")
        for key in ("models", "potential_outcomes", "effects", "decomposition"):
            self.assertIn(key, payload)

    def test_to_dict_decomposition_matches(self):
        result = mediate(linear_design(), linear_spec(), n_sims=30, seed=1)
        payload = result.to_dict()
        self.assertAlmostEqual(
            payload["decomposition"]["acme_average"], result.fit.acme_average
        )


class TestZeroEffect(unittest.TestCase):
    def _constant_outcome_design(self):
        rows = []
        for i in range(40):
            rows.append(
                {
                    "treatment": i % 2,
                    "mediator": float(i % 7) + 1.0,
                    "outcome": 5.0,
                }
            )
        from tests.helpers import write_rows
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = write_rows(
            __import__("pathlib").Path(tmp.name) / "const.csv",
            rows,
            ["treatment", "mediator", "outcome"],
        )
        return build_design(
            load_table(str(path)),
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=[],
        )

    def test_proportion_mediated_is_none(self):
        design = self._constant_outcome_design()
        spec = MediationSpec("treatment", "mediator", "outcome")
        fit = fit_mediation(design, spec)
        self.assertAlmostEqual(fit.total_effect, 0.0, places=12)
        self.assertIsNone(fit.proportion_mediated)

    def test_mediate_handles_zero_total_effect(self):
        design = self._constant_outcome_design()
        spec = MediationSpec("treatment", "mediator", "outcome")
        result = mediate(design, spec, n_sims=20, seed=1)
        self.assertIsNone(result.proportion_mediated)


class TestInputFormats(unittest.TestCase):
    def test_json_and_csv_agree(self):
        csv_design = linear_design()
        json_table = load_table(str(JSON_INPUT))
        json_design = build_design(
            json_table,
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=["age", "severity"],
        )
        self.assertEqual(csv_design.n, json_design.n)
        self.assertAlmostEqual(csv_design.y[0], json_design.y[0], places=12)

    def test_csv_path_constant(self):
        self.assertTrue(LINEAR_CSV.exists())


if __name__ == "__main__":
    unittest.main()
