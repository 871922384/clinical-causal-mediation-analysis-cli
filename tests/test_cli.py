"""End-to-end tests for the ``clinical-mediation`` command line."""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from tests.helpers import LINEAR_CSV, inprocess_main, run_cli

DATA = str(LINEAR_CSV)
BASE = [
    "--data",
    DATA,
    "--treatment",
    "treatment",
    "--mediator",
    "mediator",
    "--outcome",
    "outcome",
    "--covariates",
    "age,severity",
]


class TestVersionAndEngines(unittest.TestCase):
    def test_version_flag(self):
        proc = run_cli(["--version"])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("clinical-mediation 1.0.0", proc.stdout)

    def test_engines_text(self):
        code, out, err = inprocess_main(["engines"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        for name in ("mediate", "sensitivity", "plot-mediation", "plot-sensitivity"):
            self.assertIn(name, out)
        self.assertIn("Imai, Keele & Tingley (2010)", out)

    def test_engines_json(self):
        code, out, _ = inprocess_main(["engines", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["version"], "1.0.0")
        names = [engine["name"] for engine in payload["engines"]]
        self.assertEqual(
            names, ["mediate", "sensitivity", "plot-mediation", "plot-sensitivity"]
        )

    def test_module_entry_point(self):
        proc = run_cli(["engines", "--json"])
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(proc.stdout)["version"], "1.0.0")


class TestMediateCli(unittest.TestCase):
    def test_text_report(self):
        code, out, err = inprocess_main(
            ["mediate"] + BASE + ["--n-sims", "40", "--seed", "3"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("mediate", out)
        self.assertIn("ACME (average)", out)
        self.assertIn("ADE (average)", out)
        self.assertIn("Total effect", out)
        self.assertIn("Proportion mediated", out)
        self.assertIn("identity:", out)
        self.assertIn("Sobel / Aroian / Goodman", out)
        self.assertIn("synthetic demo data only", out)

    def test_json_report_schema(self):
        code, out, _ = inprocess_main(
            ["mediate"] + BASE + ["--n-sims", "40", "--seed", "3", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["engine"], "mediate")
        self.assertEqual(payload["version"], "1.0.0")
        self.assertEqual(payload["n"], 400)
        self.assertEqual(payload["treatment"], "treatment")
        self.assertEqual(payload["covariates"], ["age", "severity"])
        for key in ("models", "potential_outcomes", "effects", "decomposition", "sobel"):
            self.assertIn(key, payload)
        self.assertIn("ci_low", payload["effects"]["acme"])
        self.assertAlmostEqual(
            payload["decomposition"]["acme_control"],
            payload["decomposition"]["acme_treated"],
            delta=1e-12,
        )

    def test_bootstrap_method(self):
        code, out, _ = inprocess_main(
            ["mediate"]
            + BASE
            + ["--n-sims", "40", "--seed", "3", "--sim-method", "bootstrap", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["sim_method"], "bootstrap")
        self.assertEqual(payload["n_sims"], 40)

    def test_interaction_flag(self):
        code, out, _ = inprocess_main(
            ["mediate"] + BASE + ["--interaction", "T:M", "--n-sims", "30", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(payload["interaction"])
        self.assertIn("treatment:mediator", payload["models"]["outcome"]["terms"])
        self.assertNotAlmostEqual(
            payload["decomposition"]["acme_control"],
            payload["decomposition"]["acme_treated"],
            places=6,
        )

    def test_interaction_auto_value(self):
        code, _, _ = inprocess_main(
            ["mediate"] + BASE + ["--interaction", "--n-sims", "20", "--json"]
        )
        self.assertEqual(code, 0)

    def test_logit_outcome(self):
        args = [
            "--data",
            DATA,
            "--treatment",
            "treatment",
            "--mediator",
            "mediator",
            "--outcome",
            "outcome_binary",
            "--covariates",
            "age,severity",
        ]
        code, out, _ = inprocess_main(
            ["mediate"] + args + ["--outcome-family", "logit", "--n-sims", "30", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["outcome_family"], "logit")
        for key in ("y00", "y01", "y10", "y11"):
            self.assertGreater(payload["potential_outcomes"][key], 0.0)
            self.assertLess(payload["potential_outcomes"][key], 1.0)
        self.assertIsNone(payload["sobel"])

    def test_r_code_output(self):
        code, out, _ = inprocess_main(["mediate"] + BASE + ["--r-code"])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("#!/usr/bin/env Rscript"))
        self.assertIn("lm(mediator ~ treatment + age + severity", out)
        self.assertIn("Sobel_SE", out)
        self.assertIn("rho_at_zero", out)

    def test_missing_file_returns_error(self):
        code, _, err = inprocess_main(
            ["mediate", "--data", "/nonexistent/x.csv", "--treatment", "t",
             "--mediator", "m", "--outcome", "y"]
        )
        self.assertEqual(code, 2)
        self.assertIn("not found", err)

    def test_unknown_column_returns_error(self):
        code, _, err = inprocess_main(
            ["mediate", "--data", DATA, "--treatment", "nope",
             "--mediator", "mediator", "--outcome", "outcome"]
        )
        self.assertEqual(code, 2)
        self.assertIn("nope", err)

    def test_invalid_interaction_returns_error(self):
        code, _, err = inprocess_main(
            ["mediate"] + BASE + ["--interaction", "dose:response"]
        )
        self.assertEqual(code, 2)
        self.assertIn("--interaction", err)

    def test_missing_required_argument_exits(self):
        with self.assertRaises(SystemExit) as ctx:
            inprocess_main(["mediate"])
        self.assertEqual(ctx.exception.code, 2)


class TestSensitivityCli(unittest.TestCase):
    def test_json_report(self):
        code, out, _ = inprocess_main(
            ["sensitivity"]
            + BASE
            + ["--n-sims", "30", "--seed", "4", "--rho-grid=-0.4:0.4:0.2", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["engine"], "sensitivity")
        self.assertEqual(len(payload["grid"]), 5)
        self.assertIn("rho_at_zero", payload)
        self.assertIn("r2_product_at_zero", payload)

    def test_text_report(self):
        code, out, _ = inprocess_main(
            ["sensitivity"] + BASE + ["--n-sims", "30", "--rho-grid=-0.2:0.2:0.1"]
        )
        self.assertEqual(code, 0)
        self.assertIn("rho at which ACME = 0", out)
        self.assertIn("R_M^2", out)

    def test_interaction_rejected(self):
        code, _, err = inprocess_main(["sensitivity"] + BASE + ["--interaction"])
        self.assertEqual(code, 2)
        self.assertIn("interaction", err)

    def test_logit_rejected(self):
        args = [
            "--data", DATA, "--treatment", "treatment", "--mediator", "mediator",
            "--outcome", "outcome_binary", "--covariates", "age,severity",
        ]
        code, _, err = inprocess_main(
            ["sensitivity"] + args + ["--outcome-family", "logit", "--n-sims", "20"]
        )
        self.assertEqual(code, 2)
        self.assertIn("continuous outcome", err)

    def test_bad_grid_returns_error(self):
        code, _, err = inprocess_main(
            ["sensitivity"] + BASE + ["--n-sims", "20", "--rho-grid", "bogus"]
        )
        self.assertEqual(code, 2)
        self.assertIn("rho grid", err)


class TestPlotCli(unittest.TestCase):
    def test_plot_mediation_to_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "mediation.svg"
            code, out, _ = inprocess_main(
                ["plot-mediation"] + BASE + ["--n-sims", "30", "--out", str(out_path)]
            )
            self.assertEqual(code, 0)
            self.assertIn("wrote", out)
            self.assertTrue(out_path.is_file())
            root = ET.fromstring(out_path.read_bytes())
            self.assertTrue(root.tag.endswith("svg"))

    def test_plot_mediation_to_stdout(self):
        code, out, _ = inprocess_main(
            ["plot-mediation"] + BASE + ["--n-sims", "20"]
        )
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("<?xml"))
        self.assertTrue(out.endswith("</svg>\n"))

    def test_plot_sensitivity_to_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "sensitivity.svg"
            code, out, _ = inprocess_main(
                ["plot-sensitivity"]
                + BASE
                + ["--n-sims", "30", "--rho-grid=-0.3:0.3:0.3", "--out", str(out_path)]
            )
            self.assertEqual(code, 0)
            self.assertIn("wrote", out)
            root = ET.fromstring(out_path.read_bytes())
            self.assertTrue(root.tag.endswith("svg"))

    def test_plot_sensitivity_rejects_interaction(self):
        code, _, err = inprocess_main(
            ["plot-sensitivity"] + BASE + ["--n-sims", "20", "--interaction"]
        )
        self.assertEqual(code, 2)
        self.assertIn("does not accept", err)

    def test_plot_logit_mediation(self):
        args = [
            "--data", DATA, "--treatment", "treatment", "--mediator", "mediator",
            "--outcome", "outcome_binary", "--covariates", "age,severity",
        ]
        code, out, _ = inprocess_main(
            ["plot-mediation"] + args + ["--outcome-family", "logit", "--n-sims", "20"]
        )
        self.assertEqual(code, 0)
        self.assertIn("outcome: logit", out)


class TestParserDefaults(unittest.TestCase):
    def test_mediate_defaults(self):
        from clinical_mediation_cli.cli import build_parser

        args = build_parser().parse_args(
            ["mediate", "--data", "x.csv", "--treatment", "t", "--mediator", "m",
             "--outcome", "y"]
        )
        self.assertEqual(args.n_sims, 1000)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.alpha, 0.05)
        self.assertEqual(args.sim_method, "quasi-bayes")
        self.assertEqual(args.outcome_family, "linear")
        self.assertIsNone(args.interaction)
        self.assertFalse(args.json)

    def test_sensitivity_default_grid(self):
        from clinical_mediation_cli.cli import build_parser

        args = build_parser().parse_args(
            ["sensitivity", "--data", "x.csv", "--treatment", "t", "--mediator", "m",
             "--outcome", "y"]
        )
        self.assertEqual(args.rho_grid, "-0.9:0.9:0.05")


if __name__ == "__main__":
    unittest.main()
