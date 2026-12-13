"""Tests for the deterministic SVG renderers."""

from __future__ import annotations

import hashlib
import re
import unittest
import xml.etree.ElementTree as ET

from clinical_mediation_cli.mediation import mediate
from clinical_mediation_cli.sensitivity import parse_rho_grid, sensitivity
from clinical_mediation_cli.svg import esc, fmt, num, render_mediation_svg, render_sensitivity_svg
from tests.helpers import GALLERY, linear_design, linear_spec, logit_design, logit_spec

_NS = "{http://www.w3.org/2000/svg}"
_COORD = re.compile(r'(?:x|y|x1|y1|x2|y2)="(-?\d+(?:\.\d+)?)"')


class TestFormatting(unittest.TestCase):
    def test_fmt_snaps_to_six_then_two(self):
        self.assertEqual(fmt(1.2345674), "1.23")
        self.assertEqual(fmt(1.2355674), "1.24")
        self.assertEqual(fmt(-0.0), "0.00")
        self.assertEqual(fmt(0.0), "0.00")

    def test_num_fixed_places(self):
        self.assertEqual(num(1.23456, 3), "1.235")
        self.assertEqual(num(1.2, 0), "1")
        self.assertEqual(num(float("nan")), "n/a")

    def test_esc_escapes_markup(self):
        self.assertEqual(
            esc('a & b < c > d "e"'), "a &amp; b &lt; c &gt; d &quot;e&quot;"
        )


class TestMediationSvg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = mediate(linear_design(), linear_spec(), n_sims=40, seed=3)
        cls.svg = render_mediation_svg(cls.result)

    def test_xml_declaration_and_root(self):
        self.assertTrue(self.svg.startswith('<?xml version="1.0" encoding="UTF-8"?>\n'))
        self.assertIn('<svg xmlns="http://www.w3.org/2000/svg"', self.svg)
        self.assertTrue(self.svg.endswith("</svg>\n"))

    def test_well_formed_xml(self):
        root = ET.fromstring(self.svg)
        self.assertEqual(root.tag, f"{_NS}svg")
        self.assertEqual(root.get("width"), "1040")
        self.assertEqual(root.get("height"), "660")

    def test_contains_effect_labels(self):
        for label in ("ACME", "ADE", "Total effect", "Proportion", "mediated"):
            with self.subTest(label=label):
                self.assertIn(label, self.svg)

    def test_contains_causal_diagram_nodes(self):
        for label in ("Treatment", "Mediator", "Outcome", "treatment", "mediator", "outcome"):
            with self.subTest(label=label):
                self.assertIn(label, self.svg)

    def test_deterministic_same_result(self):
        self.assertEqual(render_mediation_svg(self.result), self.svg)

    def test_deterministic_independent_runs(self):
        again = mediate(linear_design(), linear_spec(), n_sims=40, seed=3)
        self.assertEqual(render_mediation_svg(again), self.svg)

    def test_coordinates_have_at_most_two_decimals(self):
        for match in _COORD.finditer(self.svg):
            text = match.group(1)
            if "." in text:
                self.assertLessEqual(len(text.split(".", 1)[1]), 2, text)

    def test_uses_svg_primitives_only(self):
        self.assertNotIn("<image", self.svg)
        self.assertNotIn("<foreignObject", self.svg)
        self.assertIn("<rect", self.svg)
        self.assertIn("<line", self.svg)
        self.assertIn("<path", self.svg)
        self.assertIn("<text", self.svg)

    def test_escapes_special_characters_in_text(self):
        # Column names that need XML escaping must not break well-formedness.
        from clinical_mediation_cli.mediation import MediationSpec

        design = linear_design()
        spec = MediationSpec(
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=("age", "severity"),
        )
        result = mediate(design, spec, n_sims=20, seed=1)
        ET.fromstring(render_mediation_svg(result))


class TestSensitivitySvg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = sensitivity(
            linear_design(),
            linear_spec(),
            rho_values=parse_rho_grid("-0.9:0.9:0.3"),
            n_sims=30,
            seed=5,
        )
        cls.svg = render_sensitivity_svg(cls.result)

    def test_well_formed_xml(self):
        root = ET.fromstring(self.svg)
        self.assertEqual(root.tag, f"{_NS}svg")
        self.assertEqual(root.get("width"), "920")

    def test_contains_curve_and_annotations(self):
        for label in ("ACME(rho)", "ACME = 0", "95% confidence ribbon", "rho*"):
            with self.subTest(label=label):
                self.assertIn(label, self.svg)

    def test_contains_rho_at_zero_value(self):
        self.assertIn(f"rho* = {num(self.result.rho_at_zero, 3)}", self.svg)

    def test_deterministic(self):
        again = sensitivity(
            linear_design(),
            linear_spec(),
            rho_values=parse_rho_grid("-0.9:0.9:0.3"),
            n_sims=30,
            seed=5,
        )
        self.assertEqual(render_sensitivity_svg(again), self.svg)

    def test_coordinates_have_at_most_two_decimals(self):
        for match in _COORD.finditer(self.svg):
            text = match.group(1)
            if "." in text:
                self.assertLessEqual(len(text.split(".", 1)[1]), 2, text)


class TestLogitSvg(unittest.TestCase):
    def test_logit_svg_renders(self):
        result = mediate(logit_design(), logit_spec(), n_sims=30, seed=8)
        svg = render_mediation_svg(result)
        ET.fromstring(svg)
        self.assertIn("outcome: logit", svg)


class TestGallery(unittest.TestCase):
    FILES = (
        "mediation-linear.svg",
        "mediation-interaction.svg",
        "mediation-logit.svg",
        "sensitivity-linear.svg",
    )

    def test_gallery_files_exist(self):
        for name in self.FILES:
            with self.subTest(name=name):
                self.assertTrue((GALLERY / name).is_file(), name)

    def test_gallery_files_are_valid_xml(self):
        for name in self.FILES:
            with self.subTest(name=name):
                root = ET.fromstring((GALLERY / name).read_bytes())
                self.assertEqual(root.tag, f"{_NS}svg")

    def test_gallery_files_use_lf_newlines(self):
        for name in self.FILES:
            with self.subTest(name=name):
                raw = (GALLERY / name).read_bytes()
                self.assertNotIn(b"\r\n", raw)
                self.assertTrue(raw.endswith(b"</svg>\n"))

    def test_gallery_files_are_distinct(self):
        digests = {
            hashlib.sha256((GALLERY / name).read_bytes()).hexdigest()
            for name in self.FILES
        }
        self.assertEqual(len(digests), len(self.FILES))

    def test_gallery_mentions_synthetic_provenance(self):
        for name in self.FILES:
            with self.subTest(name=name):
                text = (GALLERY / name).read_text(encoding="utf-8")
                self.assertIn("Synthetic data only", text)
                self.assertIn("clinical-mediation 1.0.0", text)


if __name__ == "__main__":
    unittest.main()
