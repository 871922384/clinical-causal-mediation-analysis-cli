"""Compliance redline checks for synthetic data and neutral framing."""

from __future__ import annotations

import csv
import json
import re
import unittest

from tests.helpers import EXAMPLES, ROOT

TEXT_SUFFIXES = {
    ".py", ".md", ".toml", ".cff", ".yml", ".yaml", ".sh", ".R",
    ".json", ".csv", ".svg", ".txt", ".cfg", ".ini",
}
SKIP_PARTS = {".git", "__pycache__", "build", "dist", ".venv", "venv", "node_modules"}

# Unfiled mainland LLM brand names that must not appear anywhere.
LLM_BRANDS = (
    "DeepSeek",
    "Qwen",
    "Kimi",
    "Doubao",
    "ERNIE",
    "文心一言",
    "通义千问",
    "豆包",
    "智谱",
    "月之暗面",
    "百川智能",
)
# Journal-metric claims that are out of scope for this methodology tool.
METRIC_CLAIMS = ("Clarivate", "Journal Citation Reports", "CAS quartile", "JCR")

# Columns that would suggest real patient-identifying information.
PHI_COLUMNS = {
    "name", "mrn", "ssn", "dob", "date_of_birth", "address", "phone",
    "email", "patient_name", "medical_record_number",
}


def _text_files():
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        # This module necessarily contains the forbidden tokens it checks for.
        if path.name == "test_compliance.py":
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            yield path


class TestSyntheticProvenance(unittest.TestCase):
    def test_csv_identifiers_are_synthetic(self):
        path = EXAMPLES / "syn_trial_mediation.csv"
        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertIn("subject_id", reader.fieldnames)
            rows = list(reader)
        self.assertEqual(len(rows), 400)
        for row in rows:
            self.assertTrue(row["subject_id"].startswith("SYN-"), row["subject_id"])

    def test_json_identifiers_are_synthetic(self):
        with open(EXAMPLES / "syn_trial_mediation.json", "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["dataset"], "SYN-trial")
        self.assertEqual(len(payload["rows"]), 400)
        for row in payload["rows"]:
            self.assertTrue(row["subject_id"].startswith("SYN-"))

    def test_csv_has_no_phi_columns(self):
        path = EXAMPLES / "syn_trial_mediation.csv"
        with open(path, "r", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        lower = {name.lower() for name in header}
        self.assertEqual(lower & PHI_COLUMNS, set())

    def test_example_columns_are_the_documented_ones(self):
        path = EXAMPLES / "syn_trial_mediation.csv"
        with open(path, "r", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        self.assertEqual(
            header,
            [
                "subject_id",
                "treatment",
                "mediator",
                "outcome",
                "outcome_binary",
                "age",
                "severity",
            ],
        )

    def test_no_real_world_entity_names_in_examples(self):
        forbidden = ("Hospital", "Clinic", "Pfizer", "Moderna", "Roche", "Novartis")
        for path in EXAMPLES.iterdir():
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for word in forbidden:
                with self.subTest(file=path.name, word=word):
                    self.assertNotIn(word, text)


class TestFraming(unittest.TestCase):
    def test_readme_has_scope_disclaimer(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("statistical methodology tool", text)
        self.assertIn("does not diagnose, treat, prescribe", text)
        self.assertIn("must not be used as clinical advice", text)

    def test_readme_states_synthetic_data(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("100% synthetic", text)

    def test_no_metric_claims(self):
        for path in _text_files():
            text = path.read_text(encoding="utf-8", errors="ignore")
            for claim in METRIC_CLAIMS:
                with self.subTest(file=str(path.relative_to(ROOT)), claim=claim):
                    self.assertNotIn(claim, text)

    def test_no_unfiled_llm_brands(self):
        for path in _text_files():
            text = path.read_text(encoding="utf-8", errors="ignore")
            lowered = text.lower()
            for brand in LLM_BRANDS:
                with self.subTest(file=str(path.relative_to(ROOT)), brand=brand):
                    self.assertNotIn(brand.lower(), lowered)

    def test_no_paywall_links(self):
        forbidden_hosts = ("sci-hub", "jstor.org", "sciencedirect.com", "springer.com")
        for path in _text_files():
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
            for host in forbidden_hosts:
                with self.subTest(file=str(path.relative_to(ROOT)), host=host):
                    self.assertNotIn(host, text)

    def test_gallery_does_not_claim_clinical_use(self):
        for path in sorted((ROOT / "gallery").glob("*.svg")):
            text = path.read_text(encoding="utf-8").lower()
            self.assertIn("synthetic data only", text)
            self.assertNotIn("prescribe", text)


class TestIdentifiersInSource(unittest.TestCase):
    def test_no_syn_identifiers_leak_into_engine_logic(self):
        # The engine must not special-case the demo identifiers.
        for path in sorted((ROOT / "src" / "clinical_mediation_cli").glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotRegex(text, re.compile(r"'SYN-|\"SYN-"))


if __name__ == "__main__":
    unittest.main()
