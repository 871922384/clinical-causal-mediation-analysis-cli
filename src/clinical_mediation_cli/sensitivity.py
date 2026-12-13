"""Imai-Keele-Yamamoto correlated-residual sensitivity analysis.

The sensitivity parameter ``rho`` is the correlation between the residuals of
the mediator model and the outcome model.  When ``rho`` is non-zero the
observed mediator-outcome association is partly confounded, and the closed
form regression adjustment of Imai, Keele & Yamamoto (2010) gives

    ACME(rho) = a1 * (b2 - rho * sigma_y / sigma_m)
    ADE(rho)  = ADE_hat + rho * a1 * sigma_y / sigma_m

so that ``ACME(rho) + ADE(rho)`` equals the total effect at every ``rho``.
The value of ``rho`` at which the ACME vanishes is

    rho_at_zero = b2 * sigma_m / sigma_y .

The variance-explained product reported alongside each grid point is
``R_M^2 * R_Y^2 = rho^2``, i.e. the share of residual variance in the mediator
and in the outcome that a single unobserved confounder would have to explain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .data import Design
from .mediation import AnalysisError, MediationFit, MediationSpec, fit_mediation
from .models import RegressionError, fit_ols
from .montecarlo import RandomSource, percentile, sample_sd

__all__ = [
    "SensitivityRow",
    "SensitivityResult",
    "parse_rho_grid",
    "sensitivity",
    "components",
]


@dataclass
class SensitivityRow:
    rho: float
    acme: float
    se: float
    ci_low: float
    ci_high: float
    ade: float
    total_effect: float
    r2_product: float

    def as_dict(self) -> dict:
        return {
            "rho": self.rho,
            "acme": self.acme,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ade": self.ade,
            "total_effect": self.total_effect,
            "r2_product": self.r2_product,
        }


@dataclass
class SensitivityResult:
    grid: list[SensitivityRow]
    rho_at_zero: float
    r2_product_at_zero: float
    acme_hat: float
    ade_hat: float
    total_effect: float
    a1: float
    b2: float
    sigma_m: float
    sigma_y: float
    n_sims: int
    seed: int
    zero_crossing: float | None

    def to_dict(self) -> dict:
        return {
            "engine": "sensitivity",
            "rho_at_zero": self.rho_at_zero,
            "r2_product_at_zero": self.r2_product_at_zero,
            "zero_crossing": self.zero_crossing,
            "acme_at_zero_within_range": abs(self.rho_at_zero) <= 1.0,
            "acme_hat": self.acme_hat,
            "ade_hat": self.ade_hat,
            "total_effect": self.total_effect,
            "a1": self.a1,
            "b2": self.b2,
            "sigma_m": self.sigma_m,
            "sigma_y": self.sigma_y,
            "n_sims": self.n_sims,
            "seed": self.seed,
            "grid": [row.as_dict() for row in self.grid],
        }


def parse_rho_grid(text: str) -> list[float]:
    """Parse a ``min:max:step`` grid specification into a list of rho values."""

    parts = text.split(":")
    if len(parts) != 3:
        raise AnalysisError(
            f"rho grid must be 'min:max:step' (got {text!r})"
        )
    try:
        lo, hi, step = (float(p) for p in parts)
    except ValueError as exc:
        raise AnalysisError(f"rho grid values must be numeric (got {text!r})") from exc
    if step <= 0.0:
        raise AnalysisError("rho grid step must be positive")
    if not (-1.0 < lo < 1.0) or not (-1.0 < hi < 1.0):
        raise AnalysisError("rho grid must lie strictly inside (-1, 1)")
    if lo > hi:
        raise AnalysisError("rho grid minimum must not exceed maximum")
    count = int(round((hi - lo) / step)) + 1
    if count < 2:
        raise AnalysisError("rho grid must contain at least two points")
    if count > 401:
        raise AnalysisError("rho grid is too dense (maximum 401 points)")
    out = []
    for k in range(count):
        value = lo + k * step
        if value > hi + 1e-12:
            break
        out.append(round(value, 10))
    return out


def _check_supported(spec: MediationSpec) -> None:
    if spec.interaction:
        raise AnalysisError(
            "sensitivity analysis is defined for models without an exposure-"
            "mediator interaction term; rerun without --interaction"
        )
    if spec.outcome_family != "linear":
        raise AnalysisError(
            "the closed-form sensitivity analysis implemented here is defined "
            "for a continuous outcome; rerun with --outcome-family linear"
        )


@dataclass
class _Components:
    a1: float
    b2: float
    sigma_m: float
    sigma_y: float
    ade: float
    total: float


def components(design: Design, spec: MediationSpec) -> _Components:
    fit = fit_mediation(design, spec)
    return _from_fit(fit)


def _from_fit(fit: MediationFit) -> _Components:
    return _Components(
        a1=fit.mediator_model.coef[1],
        b2=fit.outcome_model.coef[2],
        sigma_m=fit.sigma_m,
        sigma_y=fit.sigma_y,
        ade=fit.ade_average,
        total=fit.total_effect,
    )


def _bootstrap_components(
    design: Design, spec: MediationSpec, rng: RandomSource, n_sims: int
) -> list[_Components]:
    out: list[_Components] = []
    n = design.n
    attempts = 0
    limit = n_sims * 10
    while len(out) < n_sims and attempts < limit:
        attempts += 1
        indices = rng.choice_indices(n, n)
        sub = design.subset(indices)
        try:
            fit = fit_mediation(sub, spec)
        except (RegressionError, AnalysisError):
            continue
        out.append(_from_fit(fit))
    if not out:
        raise AnalysisError("every bootstrap replicate failed to fit")
    return out


def sensitivity(
    design: Design,
    spec: MediationSpec,
    *,
    rho_values: list[float] | None = None,
    n_sims: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> SensitivityResult:
    """Evaluate ``ACME(rho)`` across a rho grid with bootstrap intervals."""

    _check_supported(spec)
    if rho_values is None:
        rho_values = parse_rho_grid("-0.9:0.9:0.05")
    if len(rho_values) < 2:
        raise AnalysisError("at least two rho values are required")
    for rho in rho_values:
        if not (-1.0 < rho < 1.0):
            raise AnalysisError("rho values must lie strictly inside (-1, 1)")
    if n_sims < 10:
        raise AnalysisError("n_sims must be at least 10 for stable intervals")
    if not 0.0 < alpha < 1.0:
        raise AnalysisError("alpha must lie strictly between 0 and 1")

    base = components(design, spec)
    if base.sigma_m <= 0.0 or base.sigma_y <= 0.0:  # pragma: no cover - defensive
        raise AnalysisError("residual standard deviations must be positive")

    scale = base.sigma_y / base.sigma_m
    rho_at_zero = base.b2 / scale
    acme_hat = base.a1 * base.b2

    rng = RandomSource(seed)
    draws = _bootstrap_components(design, spec, rng, n_sims)

    rows: list[SensitivityRow] = []
    for rho in rho_values:
        est = base.a1 * (base.b2 - rho * scale)
        ade = base.ade + rho * base.a1 * scale
        values = [
            d.a1 * (d.b2 - rho * d.sigma_y / d.sigma_m) for d in draws
        ]
        rows.append(
            SensitivityRow(
                rho=float(rho),
                acme=float(est),
                se=float(sample_sd(values)),
                ci_low=float(percentile(values, alpha / 2.0)),
                ci_high=float(percentile(values, 1.0 - alpha / 2.0)),
                ade=float(ade),
                total_effect=float(est + ade),
                r2_product=float(rho * rho),
            )
        )

    # Locate a sign change on the grid by linear interpolation.  The ACME is
    # exactly linear in rho, so the crossing equals rho_at_zero whenever it
    # falls inside the grid; interpolation keeps the number robust otherwise.
    crossing: float | None = None
    for left, right in zip(rows, rows[1:]):
        if left.acme == 0.0:
            crossing = left.rho
            break
        if (left.acme < 0.0) != (right.acme < 0.0):
            frac = left.acme / (left.acme - right.acme)
            crossing = left.rho + frac * (right.rho - left.rho)
            break
    if crossing is None and rows and rows[-1].acme == 0.0:
        crossing = rows[-1].rho

    return SensitivityResult(
        grid=rows,
        rho_at_zero=float(rho_at_zero),
        r2_product_at_zero=float(rho_at_zero * rho_at_zero),
        acme_hat=float(acme_hat),
        ade_hat=float(base.ade),
        total_effect=float(base.total),
        a1=float(base.a1),
        b2=float(base.b2),
        sigma_m=float(base.sigma_m),
        sigma_y=float(base.sigma_y),
        n_sims=n_sims,
        seed=seed,
        zero_crossing=crossing,
    )
