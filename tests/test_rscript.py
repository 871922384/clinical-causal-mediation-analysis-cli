"""Tests for the reproducible base-R script emitter."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from clinical_mediation_cli.mediation import fit_mediation
from clinical_mediation_cli.rscript import render_r_code
from tests.helpers import LINEAR_CSV, ROOT, linear_design, linear_spec, logit_design, logit_spec

RSCRIPT = shutil.which("Rscript")


class TestRenderLinear(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = linear_spec()
        cls.code = render_r_code(linear_design(), cls.spec, data_path=str(LINEAR_CSV))

    def test_shebang(self):
        self.assertTrue(self.code.startswith("#!/usr/bin/env Rscript"))

    def test_reads_the_same_dataset(self):
        self.assertIn(str(LINEAR_CSV), self.code)
        self.assertIn("read.csv(data_path", self.code)

    def test_mediator_and_outcome_formulas(self):
        self.assertIn("lm(mediator ~ treatment + age + severity, data = d)", self.code)
        self.assertIn(
            "lm(outcome ~ treatment + mediator + age + severity, data = d)", self.code
        )

    def test_sobel_block(self):
        for token in ("Sobel_SE", "Aroian_SE", "Goodman_SE", "Sobel_Z", "Sobel_P"):
            self.assertIn(token, self.code)

    def test_sensitivity_block(self):
        self.assertIn("rho_at_zero", self.code)
        self.assertIn("ACME_rho_", self.code)
        self.assertIn("sigma_m", self.code)

    def test_effect_printing(self):
        for token in ("ACME_control=", "ACME_treated=", "ADE_control=", "TE="):
            self.assertIn(token, self.code)

    def test_uses_base_r_only(self):
        self.assertNotIn("library(", self.code)
        self.assertNotIn("require(", self.code)


class TestRenderInteraction(unittest.TestCase):
    def test_interaction_formula_and_decomposition(self):
        code = render_r_code(
            linear_design(), linear_spec(interaction=True), data_path=str(LINEAR_CSV)
        )
        self.assertIn("lm(outcome ~ treatment * mediator + age + severity", code)
        self.assertIn('b3 <- unname(b["treatment:mediator"])', code)
        self.assertIn("mbar0", code)
        self.assertIn("mbar1", code)


class TestRenderLogit(unittest.TestCase):
    def test_logit_formula_and_quadrature(self):
        code = render_r_code(
            logit_design(), logit_spec(), data_path=str(LINEAR_CSV)
        )
        self.assertIn("glm(outcome_binary ~ treatment + mediator + age + severity", code)
        self.assertIn('family = binomial(link = "logit")', code)
        self.assertIn("gauleg <- function", code)
        self.assertIn("plogis", code)
        self.assertIn("sigma_m", code)


class TestIdentifierQuoting(unittest.TestCase):
    def test_non_syntactic_names_are_backticked(self):
        from clinical_mediation_cli.mediation import MediationSpec

        spec = MediationSpec(
            treatment="dose mg",
            mediator="m value",
            outcome="response",
            covariates=("age@baseline",),
        )
        code = render_r_code(linear_design(), spec, data_path="path with space.csv")
        self.assertIn("`m value` ~ `dose mg` + `age@baseline`", code)
        self.assertIn("response ~ `dose mg` + `m value` + `age@baseline`", code)

    def test_path_quotes_are_escaped(self):
        code = render_r_code(linear_design(), linear_spec(), data_path='a"b.csv')
        self.assertIn('data_path <- "a\\"b.csv"', code)


@unittest.skipUnless(RSCRIPT, "Rscript is not installed")
class TestExecuteEmittedScript(unittest.TestCase):
    def _run(self, code: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "check.R"
            script.write_text(code, encoding="utf-8", newline="\n")
            proc = subprocess.run(
                [RSCRIPT, str(script)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return proc.stdout

    def _scalar(self, output: str, name: str) -> float:
        match = re.search(rf"^{re.escape(name)}=(-?[0-9.eE+]+)$", output, re.MULTILINE)
        self.assertIsNotNone(match, name)
        return float(match.group(1))

    def test_linear_script_matches_engine(self):
        fit = fit_mediation(linear_design(), linear_spec())
        output = self._run(
            render_r_code(linear_design(), linear_spec(), data_path=str(LINEAR_CSV))
        )
        self.assertAlmostEqual(self._scalar(output, "ACME_control"), fit.acme_control, delta=1e-9)
        self.assertAlmostEqual(self._scalar(output, "ADE_control"), fit.ade_control, delta=1e-9)
        self.assertAlmostEqual(self._scalar(output, "TE"), fit.total_effect, delta=1e-9)
        self.assertAlmostEqual(
            self._scalar(output, "Sobel_SE"), fit.sobel["se"], delta=1e-9
        )
        self.assertAlmostEqual(
            self._scalar(output, "rho_at_zero"),
            fit.outcome_model.coef[2] * fit.sigma_m / fit.sigma_y,
            delta=1e-9,
        )

    def test_logit_script_matches_engine(self):
        fit = fit_mediation(logit_design(), logit_spec())
        output = self._run(
            render_r_code(logit_design(), logit_spec(), data_path=str(LINEAR_CSV))
        )
        for name, key in (
            ("ACME_control", "acme_control"),
            ("ACME_treated", "acme_treated"),
            ("ADE_control", "ade_control"),
            ("ADE_treated", "ade_treated"),
            ("TE", "total_effect"),
        ):
            with self.subTest(name=name):
                self.assertAlmostEqual(
                    self._scalar(output, name), getattr(fit, key), delta=1e-9
                )


if __name__ == "__main__":
    unittest.main()
