"""Packaging, metadata and repository-standard checks."""

from __future__ import annotations

import ast
import os
import re
import unittest

from tests.helpers import ROOT

PYPROJECT = ROOT / "pyproject.toml"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
STDLIB_ALLOWLIST = {
    "__future__",
    "argparse",
    "csv",
    "json",
    "math",
    "os",
    "random",
    "re",
    "sys",
    "dataclasses",
}


def _pyproject_text() -> str:
    return PYPROJECT.read_text(encoding="utf-8")


class TestPyproject(unittest.TestCase):
    def test_metadata(self):
        text = _pyproject_text()
        self.assertIn('name = "clinical-mediation-cli"', text)
        self.assertIn('version = "1.0.0"', text)
        self.assertIn('requires-python = ">=3.10"', text)
        self.assertIn('license = { text = "MIT" }', text)

    def test_build_backend(self):
        text = _pyproject_text()
        self.assertIn('build-backend = "setuptools.build_meta"', text)
        self.assertIn("setuptools>=68", text)

    def test_zero_runtime_dependencies(self):
        text = _pyproject_text()
        self.assertRegex(text, r"(?m)^dependencies = \[\]$")

    def test_console_script(self):
        self.assertIn(
            'clinical-mediation = "clinical_mediation_cli.cli:main"', _pyproject_text()
        )

    def test_src_layout_and_typed_marker(self):
        text = _pyproject_text()
        self.assertIn('package-dir = { "" = "src" }', text)
        self.assertTrue((ROOT / "src" / "clinical_mediation_cli" / "py.typed").is_file())

    def test_python_classifiers_cover_ci_matrix(self):
        text = _pyproject_text()
        for version in ("3.10", "3.11", "3.12"):
            self.assertIn(f"Programming Language :: Python :: {version}", text)


class TestMetadataFiles(unittest.TestCase):
    def test_license_is_mit(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("MIT License"))
        self.assertIn("Permission is hereby granted", text)

    def test_citation(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("version: 1.0.0", text)
        self.assertIn("license: MIT", text)
        self.assertIn("clinical-mediation", text)

    def test_version_metadata_is_consistent(self):
        from clinical_mediation_cli import __version__, _version

        self.assertEqual(__version__, "1.0.0")
        self.assertEqual(_version.__version__, "1.0.0")
        self.assertIn('version = "1.0.0"', _pyproject_text())

    def test_readme_links(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        required = [
            "https://jikeyan.cn/en/tools/",
            "https://global.jikeyan.cn/en/mesh/",
            "https://jikeyan.cn/download/",
            "jikeyan-research-mcp",
            "clinical-regression-models-cli",
            "propensity-score-matching-cli",
        ]
        for link in required:
            with self.subTest(link=link):
                self.assertIn(link, text)


class TestRepositoryStandards(unittest.TestCase):
    def test_gallery_script_and_outputs(self):
        script = ROOT / "scripts" / "build_gallery.sh"
        self.assertTrue(script.is_file())
        self.assertTrue(os.access(script, os.X_OK))
        text = script.read_text(encoding="utf-8")
        for name in (
            "mediation-linear.svg",
            "mediation-interaction.svg",
            "mediation-logit.svg",
            "sensitivity-linear.svg",
        ):
            self.assertIn(name, text)
            self.assertTrue((ROOT / "gallery" / name).is_file())

    def test_r_cross_check_assets(self):
        self.assertTrue((ROOT / "examples" / "r_cross_check.R").is_file())
        self.assertTrue((ROOT / "tests" / "r_reference_mediation.json").is_file())
        self.assertTrue((ROOT / "docs" / "r-crosscheck.md").is_file())

    def test_ci_workflow_jobs(self):
        self.assertTrue(WORKFLOW.is_file())
        text = WORKFLOW.read_text(encoding="utf-8")
        for token in (
            "3.10",
            "3.11",
            "3.12",
            "scripts/build_gallery.sh",
            "git diff --exit-code -- gallery",
            "python -m build",
            "test_r_crosscheck",
            "Rscript examples/r_cross_check.R",
            "--r-code",
        ):
            with self.subTest(token=token):
                self.assertIn(token, text)

    def test_ci_matrix_and_jobs(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("matrix:", text)
        for job in ("tests:", "gallery:", "wheel:", "r-crosscheck:"):
            with self.subTest(job=job):
                self.assertIn(job, text)


class TestZeroDependencySource(unittest.TestCase):
    def test_all_imports_are_stdlib(self):
        package = ROOT / "src" / "clinical_mediation_cli"
        for path in sorted(package.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".", 1)[0]
                        self.assertIn(root, STDLIB_ALLOWLIST, f"{path.name}: {root}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level:  # relative import inside the package
                        continue
                    root = (node.module or "").split(".", 1)[0]
                    self.assertIn(root, STDLIB_ALLOWLIST, f"{path.name}: {root}")

    def test_no_dynamic_third_party_imports(self):
        package = ROOT / "src" / "clinical_mediation_cli"
        for path in sorted(package.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("importlib.import_module", text)
            self.assertNotIn("__import__", text)


class TestCommitHygiene(unittest.TestCase):
    def test_gitignore_covers_build_and_cache_artifacts(self):
        text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in ("__pycache__/", "*.py[cod]", "build/", "dist/", "*.egg-info/", ".venv/"):
            self.assertIn(pattern, text)

    def test_gallery_is_tracked_not_ignored(self):
        text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertNotIn("gallery/", text)


if __name__ == "__main__":
    unittest.main()
