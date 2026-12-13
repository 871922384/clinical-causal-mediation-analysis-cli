"""Data loading and validation for the mediation engines.

The loader accepts CSV or JSON records and keeps the raw values; numeric
coercion and complete-case filtering are applied only to the columns an
analysis actually uses.  This lets a dataset carry an identifier column such as
``subject_id`` without forcing it to be numeric.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass

__all__ = ["DataError", "Table", "Design", "load_table", "build_design"]


class DataError(ValueError):
    """Raised for malformed or unusable input data."""


@dataclass
class Table:
    """Raw records with a stable column order."""

    records: list[dict]
    column_names: list[str]
    source: str

    @property
    def n_rows(self) -> int:
        return len(self.records)


@dataclass
class Design:
    """Numeric arrays prepared for the mediation engines."""

    y: list[float]
    treatment: list[float]
    mediator: list[float]
    covariates: list[list[float]]
    covariate_names: list[str]
    n: int
    n_rows: int
    dropped: int
    outcome_family: str
    treatment_name: str
    mediator_name: str
    outcome_name: str

    def matrix_mediator(self) -> list[list[float]]:
        return [[1.0, self.treatment[i]] + list(self.covariates[i]) for i in range(self.n)]

    def matrix_outcome(self, interaction: bool) -> list[list[float]]:
        rows = []
        for i in range(self.n):
            row = [1.0, self.treatment[i], self.mediator[i]]
            if interaction:
                row.append(self.treatment[i] * self.mediator[i])
            row.extend(self.covariates[i])
            rows.append(row)
        return rows

    def mediator_names(self) -> list[str]:
        return ["(Intercept)", self.treatment_name] + list(self.covariate_names)

    def outcome_names(self, interaction: bool) -> list[str]:
        names = ["(Intercept)", self.treatment_name, self.mediator_name]
        if interaction:
            names.append(f"{self.treatment_name}:{self.mediator_name}")
        return names + list(self.covariate_names)

    def subset(self, indices: list[int]) -> "Design":
        """Return a new design containing only the requested row indices."""

        return Design(
            y=[self.y[i] for i in indices],
            treatment=[self.treatment[i] for i in indices],
            mediator=[self.mediator[i] for i in indices],
            covariates=[list(self.covariates[i]) for i in indices],
            covariate_names=list(self.covariate_names),
            n=len(indices),
            n_rows=self.n_rows,
            dropped=self.dropped,
            outcome_family=self.outcome_family,
            treatment_name=self.treatment_name,
            mediator_name=self.mediator_name,
            outcome_name=self.outcome_name,
        )


def _coerce(value: object, column: str, row_index: int) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        v = float(value)
    else:
        text = str(value).strip()
        if text == "" or text.lower() in {"na", "nan", "null", "none", "."}:
            return float("nan")
        try:
            v = float(text)
        except ValueError as exc:
            raise DataError(
                f"column {column!r} row {row_index} is not numeric: {value!r}"
            ) from exc
    if not math.isfinite(v):
        return float("nan")
    return v


def _records_to_table(records: list[dict], source: str) -> Table:
    if not records:
        raise DataError(f"{source} contains no records")
    names: list[str] = []
    seen: set[str] = set()
    for rec in records:
        for key in rec:
            if key not in seen:
                seen.add(key)
                names.append(key)
    if not names:
        raise DataError(f"{source} has no columns")
    for idx, rec in enumerate(records):
        if set(rec.keys()) != set(names):
            missing = sorted(set(names) - set(rec.keys()))
            extra = sorted(set(rec.keys()) - set(names))
            detail = []
            if missing:
                detail.append(f"missing {missing}")
            if extra:
                detail.append(f"unexpected {extra}")
            raise DataError(
                f"{source}: record {idx} has inconsistent fields "
                f"({'; '.join(detail)}); every record must share the same columns"
            )
    return Table(records=records, column_names=names, source=source)


def load_table(path: str) -> Table:
    """Load a CSV or JSON table from ``path``."""

    if not os.path.exists(path):
        raise DataError(f"input file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".json":
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, dict):
                if "rows" in payload and isinstance(payload["rows"], list):
                    records = payload["rows"]
                elif "data" in payload and isinstance(payload["data"], list):
                    records = payload["data"]
                else:
                    raise DataError(
                        "JSON input must be a list of records or an object with a "
                        "'rows' or 'data' array"
                    )
            elif isinstance(payload, list):
                records = payload
            else:
                raise DataError("JSON input must be a list of records")
            if not all(isinstance(r, dict) for r in records):
                raise DataError("each JSON record must be an object of column values")
            return _records_to_table(records, path)

        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DataError(f"CSV input has no header row: {path}")
            if len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise DataError(f"CSV header contains duplicate column names: {path}")
            records = [dict(row) for row in reader]
        return _records_to_table(records, path)
    except json.JSONDecodeError as exc:
        raise DataError(f"invalid JSON in {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataError(f"{path} is not valid UTF-8 text") from exc
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc


def build_design(
    table: Table,
    *,
    treatment: str,
    mediator: str,
    outcome: str,
    covariates: list[str],
    outcome_family: str = "linear",
) -> Design:
    """Validate column names, coerce numerics and drop incomplete rows."""

    required = [treatment, mediator, outcome]
    for name in required:
        if name not in table.column_names:
            raise DataError(f"column {name!r} not found in {table.source}")
    if len(set(required)) != 3:
        raise DataError("treatment, mediator and outcome must be three distinct columns")
    for name in covariates:
        if name not in table.column_names:
            raise DataError(f"covariate {name!r} not found in {table.source}")
        if name in required:
            raise DataError(
                f"covariate {name!r} duplicates one of treatment/mediator/outcome"
            )
    if len(set(covariates)) != len(covariates):
        raise DataError("covariates contain duplicate names")
    if outcome_family not in {"linear", "logit"}:
        raise DataError(
            f"unknown outcome family {outcome_family!r}; use 'linear' or 'logit'"
        )

    needed = required + list(covariates)
    raw: dict[str, list[float]] = {}
    for name in needed:
        raw[name] = [
            _coerce(rec[name], name, idx) for idx, rec in enumerate(table.records)
        ]

    keep = [
        idx
        for idx in range(table.n_rows)
        if all(not math.isnan(raw[name][idx]) for name in needed)
    ]
    if not keep:
        raise DataError(
            f"{table.source} has no complete rows for the requested columns"
        )

    y = [raw[outcome][idx] for idx in keep]
    if outcome_family == "logit":
        for pos, value in enumerate(y):
            if value not in (0.0, 1.0):
                raise DataError(
                    f"outcome {outcome!r} must be coded 0/1 for a logistic model "
                    f"(row {keep[pos]} has {value!r})"
                )

    return Design(
        y=y,
        treatment=[raw[treatment][idx] for idx in keep],
        mediator=[raw[mediator][idx] for idx in keep],
        covariates=[[raw[name][idx] for name in covariates] for idx in keep],
        covariate_names=list(covariates),
        n=len(keep),
        n_rows=table.n_rows,
        dropped=table.n_rows - len(keep),
        outcome_family=outcome_family,
        treatment_name=treatment,
        mediator_name=mediator,
        outcome_name=outcome,
    )
