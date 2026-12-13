#!/usr/bin/env python3
"""Generate the fully synthetic example datasets shipped with the repository.

Every subject identifier is prefixed with ``SYN-`` and no real patient,
hospital or product information is used.  The generator is seeded so the CSV
files are reproducible byte for byte.
"""

from __future__ import annotations

import csv
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")


def build_rows(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        age = rng.randint(34, 72)
        severity = round(rng.gauss(50.0, 10.0), 1)
        treatment = 1 if rng.random() < 0.5 else 0
        e_m = rng.gauss(0.0, 7.0)
        mediator = round(
            42.0
            + 9.5 * treatment
            + 0.12 * (severity - 50.0)
            - 0.05 * (age - 55.0)
            + e_m,
            2,
        )
        e_y = rng.gauss(0.0, 5.0)
        outcome = round(
            8.0
            - 4.2 * treatment
            - 0.35 * mediator
            + 0.18 * (severity - 50.0)
            + 0.04 * (age - 55.0)
            + e_y,
            2,
        )
        eta = (
            -0.8
            - 0.7 * treatment
            - 0.035 * mediator
            + 0.015 * (severity - 50.0)
            - 0.01 * (age - 55.0)
        )
        p = 1.0 / (1.0 + pow(2.718281828459045, -eta))
        response = 1 if rng.random() < p else 0
        rows.append(
            {
                "subject_id": f"SYN-{i + 1:04d}",
                "treatment": treatment,
                "mediator": mediator,
                "outcome": outcome,
                "outcome_binary": response,
                "age": age,
                "severity": severity,
            }
        )
    return rows


def write_csv(path: str, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in columns})


def main() -> None:
    os.makedirs(EXAMPLES, exist_ok=True)
    rows = build_rows(400, seed=20261213)
    columns = [
        "subject_id",
        "treatment",
        "mediator",
        "outcome",
        "outcome_binary",
        "age",
        "severity",
    ]
    write_csv(os.path.join(EXAMPLES, "syn_trial_mediation.csv"), rows, columns)
    with open(
        os.path.join(EXAMPLES, "syn_trial_mediation.json"), "w", encoding="utf-8", newline="\n"
    ) as handle:
        json.dump({"dataset": "SYN-trial", "rows": rows}, handle, indent=1)
        handle.write("\n")
    print("wrote examples/syn_trial_mediation.csv and examples/syn_trial_mediation.json")


if __name__ == "__main__":
    main()
