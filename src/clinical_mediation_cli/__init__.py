"""Clinical causal mediation analysis with zero third-party dependencies.

The public API mirrors the command line tool:

* :func:`clinical_mediation_cli.mediate` for ACME / ADE / total effect,
* :func:`clinical_mediation_cli.sensitivity` for the Imai-Keele-Yamamoto
  correlated-residual analysis,
* :func:`clinical_mediation_cli.render_mediation_svg` and
  :func:`clinical_mediation_cli.render_sensitivity_svg` for deterministic SVG.
"""

from __future__ import annotations

from ._version import VERSION, __version__
from .data import DataError, Design, Table, build_design, load_table
from .mediation import (
    AnalysisError,
    EffectSummary,
    MediationResult,
    MediationSpec,
    fit_mediation,
    mediate,
)
from .sensitivity import SensitivityResult, parse_rho_grid, sensitivity
from .svg import render_mediation_svg, render_sensitivity_svg

__all__ = [
    "__version__",
    "VERSION",
    "AnalysisError",
    "DataError",
    "Design",
    "EffectSummary",
    "MediationResult",
    "MediationSpec",
    "SensitivityResult",
    "Table",
    "build_design",
    "fit_mediation",
    "load_table",
    "mediate",
    "parse_rho_grid",
    "render_mediation_svg",
    "render_sensitivity_svg",
    "sensitivity",
]
