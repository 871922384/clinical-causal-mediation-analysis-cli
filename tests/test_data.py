"""Tests for CSV/JSON loading and design construction."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from clinical_mediation_cli.data import DataError, build_design, load_table
from tests.helpers import LINEAR_CSV, JSON_INPUT, write_json, write_rows


class DataTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def csv(self, rows, columns, name="data.csv"):
        return write_rows(self.tmp / name, rows, columns)


class TestLoading(DataTestBase):
    def test_load_example_csv(self):
        table = load_table(str(LINEAR_CSV))
        self.assertEqual(table.n_rows, 400)
        self.assertIn("subject_id", table.column_names)
        self.assertIn("outcome", table.column_names)

    def test_load_example_json(self):
        table = load_table(str(JSON_INPUT))
        self.assertEqual(table.n_rows, 400)
        self.assertIn("treatment", table.column_names)

    def test_json_list_payload(self):
        path = write_json(self.tmp / "list.json", [{"a": 1, "b": 2}, {"a": 3, "b": 4}])
        self.assertEqual(load_table(str(path)).n_rows, 2)

    def test_json_data_key(self):
        path = write_json(self.tmp / "d.json", {"data": [{"a": 1}]})
        self.assertEqual(load_table(str(path)).n_rows, 1)

    def test_json_missing_container_raises(self):
        path = write_json(self.tmp / "bad.json", {"foo": []})
        with self.assertRaises(DataError):
            load_table(str(path))

    def test_json_scalar_raises(self):
        path = write_json(self.tmp / "scalar.json", 5)
        with self.assertRaises(DataError):
            load_table(str(path))

    def test_json_non_object_records_raise(self):
        path = write_json(self.tmp / "recs.json", [[1, 2]])
        with self.assertRaises(DataError):
            load_table(str(path))

    def test_missing_file_raises(self):
        with self.assertRaises(DataError):
            load_table(str(self.tmp / "nope.csv"))

    def test_invalid_json_raises(self):
        path = self.tmp / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(DataError):
            load_table(str(path))

    def test_empty_csv_raises(self):
        path = self.tmp / "empty.csv"
        path.write_text("", encoding="utf-8")
        with self.assertRaises(DataError):
            load_table(str(path))

    def test_duplicate_header_raises(self):
        path = self.tmp / "dup.csv"
        path.write_text("a,a\n1,2\n", encoding="utf-8")
        with self.assertRaises(DataError):
            load_table(str(path))

    def test_non_utf8_raises(self):
        path = self.tmp / "bin.csv"
        path.write_bytes(b"\xff\xfe\x00a")
        with self.assertRaises(DataError):
            load_table(str(path))


class TestCoercion(DataTestBase):
    def test_identifier_column_is_ignored(self):
        path = self.csv(
            [
                {"id": "SYN-1", "treatment": 0, "mediator": 1.0, "outcome": 2.0},
                {"id": "SYN-2", "treatment": 1, "mediator": 2.0, "outcome": 3.0},
            ],
            ["id", "treatment", "mediator", "outcome"],
        )
        table = load_table(str(path))
        design = build_design(
            table,
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=[],
        )
        self.assertEqual(design.n, 2)

    def test_non_numeric_required_column_raises(self):
        path = self.csv(
            [
                {"treatment": "high", "mediator": 1.0, "outcome": 2.0},
            ],
            ["treatment", "mediator", "outcome"],
        )
        with self.assertRaises(DataError):
            build_design(
                load_table(str(path)),
                treatment="treatment",
                mediator="mediator",
                outcome="outcome",
                covariates=[],
            )

    def test_missing_values_dropped(self):
        path = self.csv(
            [
                {"treatment": 0, "mediator": 1.0, "outcome": 2.0},
                {"treatment": 1, "mediator": "", "outcome": 3.0},
                {"treatment": 0, "mediator": 2.0, "outcome": 4.0},
            ],
            ["treatment", "mediator", "outcome"],
        )
        design = build_design(
            load_table(str(path)),
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=[],
        )
        self.assertEqual(design.n, 2)
        self.assertEqual(design.dropped, 1)
        self.assertEqual(design.n_rows, 3)

    def test_na_strings_dropped(self):
        path = self.csv(
            [
                {"treatment": 0, "mediator": "NA", "outcome": 2.0},
                {"treatment": 1, "mediator": 2.0, "outcome": 3.0},
            ],
            ["treatment", "mediator", "outcome"],
        )
        design = build_design(
            load_table(str(path)),
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=[],
        )
        self.assertEqual(design.n, 1)

    def test_all_missing_raises(self):
        path = self.csv(
            [{"treatment": "", "mediator": "", "outcome": ""}],
            ["treatment", "mediator", "outcome"],
        )
        with self.assertRaises(DataError):
            build_design(
                load_table(str(path)),
                treatment="treatment",
                mediator="mediator",
                outcome="outcome",
                covariates=[],
            )


class TestValidation(DataTestBase):
    def setUp(self):
        super().setUp()
        self.table = load_table(str(LINEAR_CSV))

    def design(self, **kwargs):
        params = dict(
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=[],
        )
        params.update(kwargs)
        return build_design(self.table, **params)

    def test_unknown_treatment(self):
        with self.assertRaises(DataError):
            self.design(treatment="nope")

    def test_unknown_covariate(self):
        with self.assertRaises(DataError):
            self.design(covariates=["nope"])

    def test_duplicate_covariate(self):
        with self.assertRaises(DataError):
            self.design(covariates=["age", "age"])

    def test_covariate_overlaps_outcome(self):
        with self.assertRaises(DataError):
            self.design(covariates=["outcome"])

    def test_same_column_twice(self):
        with self.assertRaises(DataError):
            self.design(treatment="mediator")

    def test_unknown_family(self):
        with self.assertRaises(DataError):
            self.design(outcome_family="poisson")

    def test_logit_requires_binary(self):
        with self.assertRaises(DataError):
            self.design(outcome_family="logit")

    def test_logit_accepts_binary(self):
        design = self.design(outcome="outcome_binary", outcome_family="logit")
        self.assertEqual(design.outcome_family, "logit")
        self.assertTrue(all(v in (0.0, 1.0) for v in design.y))


class TestDesignLayout(DataTestBase):
    def setUp(self):
        super().setUp()
        self.design = build_design(
            load_table(str(LINEAR_CSV)),
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=["age", "severity"],
        )

    def test_n(self):
        self.assertEqual(self.design.n, 400)

    def test_mediator_matrix_width(self):
        self.assertEqual(len(self.design.matrix_mediator()[0]), 4)

    def test_outcome_matrix_width(self):
        self.assertEqual(len(self.design.matrix_outcome(False)[0]), 5)
        self.assertEqual(len(self.design.matrix_outcome(True)[0]), 6)

    def test_outcome_interaction_column(self):
        row = self.design.matrix_outcome(True)[0]
        t = self.design.treatment[0]
        m = self.design.mediator[0]
        self.assertAlmostEqual(row[3], t * m)

    def test_names_order(self):
        self.assertEqual(
            self.design.outcome_names(True),
            ["(Intercept)", "treatment", "mediator", "treatment:mediator", "age", "severity"],
        )

    def test_mediator_names(self):
        self.assertEqual(
            self.design.mediator_names(), ["(Intercept)", "treatment", "age", "severity"]
        )

    def test_subset_rows(self):
        sub = self.design.subset([0, 2, 4])
        self.assertEqual(sub.n, 3)
        self.assertEqual(sub.y, [self.design.y[i] for i in (0, 2, 4)])

    def test_subset_keeps_names(self):
        sub = self.design.subset([1])
        self.assertEqual(sub.covariate_names, self.design.covariate_names)
        self.assertEqual(sub.treatment_name, self.design.treatment_name)

    def test_no_covariates(self):
        design = build_design(
            load_table(str(LINEAR_CSV)),
            treatment="treatment",
            mediator="mediator",
            outcome="outcome",
            covariates=[],
        )
        self.assertEqual(len(design.matrix_mediator()[0]), 2)


if __name__ == "__main__":
    unittest.main()
