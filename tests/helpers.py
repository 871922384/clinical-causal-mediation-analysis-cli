"""Shared helpers for the unittest suite."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
EXAMPLES = ROOT / "examples"
LINEAR_CSV = EXAMPLES / "syn_trial_mediation.csv"
JSON_INPUT = EXAMPLES / "syn_trial_mediation.json"
GALLERY = ROOT / "gallery"
REFERENCE = ROOT / "tests" / "r_reference_mediation.json"

from clinical_mediation_cli.data import build_design, load_table  # noqa: E402
from clinical_mediation_cli.mediation import MediationSpec  # noqa: E402

BASE = dict(
    treatment="treatment",
    mediator="mediator",
    outcome="outcome",
    covariates=["age", "severity"],
)


def linear_design(**overrides):
    kwargs = dict(BASE)
    kwargs.update(overrides)
    return build_design(load_table(str(LINEAR_CSV)), **kwargs)


def linear_spec(interaction: bool = False, family: str = "linear", outcome: str = "outcome"):
    return MediationSpec(
        treatment="treatment",
        mediator="mediator",
        outcome=outcome,
        covariates=("age", "severity"),
        interaction=interaction,
        outcome_family=family,
    )


def logit_design():
    return linear_design(outcome="outcome_binary", outcome_family="logit")


def logit_spec(interaction: bool = False):
    return linear_spec(interaction=interaction, family="logit", outcome="outcome_binary")


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> Path:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


def cli_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("PYTHONHASHSEED", "0")
    return env


def run_cli(args: list[str], timeout: int = 300):
    return subprocess.run(
        [sys.executable, "-m", "clinical_mediation_cli"] + args,
        cwd=str(ROOT),
        env=cli_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@contextlib.contextmanager
def captured():
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        yield out, err


def inprocess_main(argv: list[str]):
    from clinical_mediation_cli.cli import main

    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


def make_simple_rows(n=80, seed=7, slope_m=1.5, slope_y=0.8, direct=0.5):
    """Deterministic in-memory dataset with a known linear signal."""

    import random

    rng = random.Random(seed)
    rows = []
    for i in range(n):
        t = 1 if rng.random() < 0.5 else 0
        m = 2.0 + slope_m * t + rng.gauss(0.0, 1.0)
        y = 1.0 + direct * t + slope_y * m + rng.gauss(0.0, 1.0)
        rows.append(
            {
                "subject_id": f"SYN-{i + 1:03d}",
                "treatment": t,
                "mediator": round(m, 6),
                "outcome": round(y, 6),
            }
        )
    return rows
