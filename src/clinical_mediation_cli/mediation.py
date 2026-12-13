"""Causal mediation analysis in the Imai-Keele-Tingley potential-outcomes framework.

The engine estimates the average causal mediation effect (ACME), the average
direct effect (ADE), the total effect (TE) and the proportion mediated (PM)
for a binary or continuous treatment, a continuous mediator and a continuous or
binary outcome.  An exposure-mediator product term can be included.

The point estimates are analytical.  Interval estimates come from either

* deterministic quasi-Bayesian Monte Carlo draws of the model coefficients
  (the default), or
* a nonparametric row bootstrap.

Both paths use a seeded generator so results are reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data import Design
from .linalg import gauss_legendre, stable_logistic
from .models import LinearFit, LogisticFit, RegressionError, fit_logit, fit_ols
from .montecarlo import RandomSource, percentile, sample_sd, simulation_p_value

__all__ = [
    "AnalysisError",
    "MediationSpec",
    "EffectSummary",
    "MediationResult",
    "MediationFit",
    "mediate",
    "fit_mediation",
    "potential_means",
]

# Large quadrature rule for analytical (non-simulated) logistic expectations.
_GL_BIG = gauss_legendre(96, -9.0, 9.0)
# Smaller rule used inside the Monte-Carlo loop; the extra error is tiny
# relative to the simulation variability of the interval itself.
_GL_SMALL = gauss_legendre(9, -9.0, 9.0)

_ZERO_TOL = 1e-12
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _normal_pdf(u: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * u * u)


class AnalysisError(ValueError):
    """Raised when an analysis cannot be completed."""


@dataclass(frozen=True)
class MediationSpec:
    treatment: str
    mediator: str
    outcome: str
    covariates: tuple[str, ...] = ()
    interaction: bool = False
    outcome_family: str = "linear"


@dataclass
class EffectSummary:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    n_sims: int

    def as_dict(self) -> dict:
        return {
            "estimate": self.estimate,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "n_sims": self.n_sims,
        }


@dataclass
class MediationFit:
    """Analytical point-estimate fit, before any simulation is run."""

    spec: MediationSpec
    design: Design
    mediator_model: LinearFit
    outcome_model: LinearFit | LogisticFit
    sigma_m: float
    sigma_y: float
    potential: dict[tuple[float, float], float]
    acme_control: float
    acme_treated: float
    acme_average: float
    ade_control: float
    ade_treated: float
    ade_average: float
    total_effect: float
    proportion_mediated: float | None
    sobel: dict | None

    @property
    def n(self) -> int:
        return self.design.n

    def effects(self) -> dict:
        return {
            "acme_control": self.acme_control,
            "acme_treated": self.acme_treated,
            "acme_average": self.acme_average,
            "ade_control": self.ade_control,
            "ade_treated": self.ade_treated,
            "ade_average": self.ade_average,
            "total_effect": self.total_effect,
            "proportion_mediated": self.proportion_mediated,
        }


@dataclass
class MediationResult:
    fit: MediationFit
    sim_method: str
    n_sims: int
    seed: int
    acme: EffectSummary
    ade: EffectSummary
    total_effect: EffectSummary
    proportion_mediated: EffectSummary | None
    acme_control_draws: list[float] = field(repr=False, default_factory=list)
    acme_treated_draws: list[float] = field(repr=False, default_factory=list)
    ade_control_draws: list[float] = field(repr=False, default_factory=list)
    ade_treated_draws: list[float] = field(repr=False, default_factory=list)

    def to_dict(self) -> dict:
        fit = self.fit
        payload = {
            "engine": "mediate",
            "n": fit.n,
            "outcome_family": fit.spec.outcome_family,
            "interaction": bool(fit.spec.interaction),
            "sim_method": self.sim_method,
            "n_sims": self.n_sims,
            "seed": self.seed,
            "treatment": fit.spec.treatment,
            "mediator": fit.spec.mediator,
            "outcome": fit.spec.outcome,
            "covariates": list(fit.spec.covariates),
            "models": {
                "mediator": fit.mediator_model.as_dict(),
                "outcome": fit.outcome_model.as_dict(),
            },
            "potential_outcomes": {
                "y00": fit.potential[(0.0, 0.0)],
                "y01": fit.potential[(0.0, 1.0)],
                "y10": fit.potential[(1.0, 0.0)],
                "y11": fit.potential[(1.0, 1.0)],
            },
            "effects": {
                "acme": self.acme.as_dict(),
                "ade": self.ade.as_dict(),
                "total_effect": self.total_effect.as_dict(),
                "proportion_mediated": (
                    self.proportion_mediated.as_dict()
                    if self.proportion_mediated is not None
                    else None
                ),
            },
            "decomposition": {
                "acme_control": fit.acme_control,
                "acme_treated": fit.acme_treated,
                "acme_average": fit.acme_average,
                "ade_control": fit.ade_control,
                "ade_treated": fit.ade_treated,
                "ade_average": fit.ade_average,
                "total_effect": fit.total_effect,
            },
            "sobel": fit.sobel,
        }
        return payload


def _covariate_product(coefficients: list[float], design: Design, start: int) -> list[float]:
    k = len(design.covariate_names)
    weights = coefficients[start : start + k]
    return [
        sum(weights[j] * design.covariates[i][j] for j in range(k))
        for i in range(design.n)
    ]


def _mediator_means(a: list[float], design: Design) -> tuple[list[float], list[float]]:
    a0, a1 = a[0], a[1]
    base = _covariate_product(a, design, 2)
    mu0 = [a0 + base[i] for i in range(design.n)]
    mu1 = [mu0[i] + a1 for i in range(design.n)]
    return mu0, mu1


def potential_means(
    a: list[float],
    b: list[float],
    design: Design,
    *,
    interaction: bool,
    family: str,
    sigma_m: float,
    nodes: list[float] | None = None,
    weights: list[float] | None = None,
) -> dict[tuple[float, float], float]:
    """Expected potential outcomes ``E[Y(t, M(t'))]`` for ``t, t' in {0, 1}``.

    For a linear outcome the expectation is exact.  For a binary outcome the
    expectation of the logistic link over the normally distributed mediator
    residual is evaluated with Gauss-Legendre quadrature on ``[-9, 9]``.
    """

    mu0, mu1 = _mediator_means(a, design)
    cov_y = _covariate_product(b, design, 4 if interaction else 3)
    b0, b1, b2 = b[0], b[1], b[2]
    b3 = b[3] if interaction else 0.0
    n = design.n

    out: dict[tuple[float, float], float] = {}
    for t in (0.0, 1.0):
        slope = b2 + (b3 * t if interaction else 0.0)
        for tp in (0.0, 1.0):
            mu = mu1 if tp == 1.0 else mu0
            if family == "linear":
                total = 0.0
                for i in range(n):
                    total += b0 + b1 * t + slope * mu[i] + cov_y[i]
                out[(t, tp)] = total / n
            else:
                if nodes is None or weights is None:
                    nodes, weights = _GL_BIG
                total = 0.0
                for i in range(n):
                    centre = b0 + b1 * t + slope * mu[i] + cov_y[i]
                    scale = slope * sigma_m
                    acc = 0.0
                    for u, w in zip(nodes, weights):
                        acc += w * _normal_pdf(u) * stable_logistic(centre + scale * u)
                    total += acc
                out[(t, tp)] = total / n
    return out


def _sobel(
    a1: float, a1_se: float, b2: float, b2_se: float, estimate: float
) -> dict:
    va = a1_se * a1_se
    vb = b2_se * b2_se
    se_sobel = math.sqrt(b2 * b2 * va + a1 * a1 * vb)
    se_aroian = math.sqrt(b2 * b2 * va + a1 * a1 * vb + va * vb)
    goodman_sq = b2 * b2 * va + a1 * a1 * vb - va * vb
    se_goodman = math.sqrt(max(goodman_sq, 0.0))
    z = estimate / se_sobel if se_sobel > 0.0 else float("nan")
    p = math.erfc(abs(z) / math.sqrt(2.0)) if math.isfinite(z) else float("nan")
    return {
        "estimate": estimate,
        "se": se_sobel,
        "z": z,
        "p_value": p,
        "aroian_se": se_aroian,
        "goodman_se": se_goodman,
        "df": None,
        "method": "sobel",
    }


def fit_mediation(design: Design, spec: MediationSpec) -> MediationFit:
    """Fit both regressions and evaluate the analytical decomposition."""

    xm = design.matrix_mediator()
    mediator_model = fit_ols(design.mediator, xm, design.mediator_names())

    xy = design.matrix_outcome(spec.interaction)
    if spec.outcome_family == "linear":
        outcome_model: LinearFit | LogisticFit = fit_ols(
            design.y, xy, design.outcome_names(spec.interaction)
        )
        sigma_y = outcome_model.sigma
    else:
        outcome_model = fit_logit(design.y, xy, design.outcome_names(spec.interaction))
        sigma_y = 1.0  # latent-variable scale

    sigma_m = mediator_model.sigma
    potential = potential_means(
        mediator_model.coef,
        outcome_model.coef,
        design,
        interaction=spec.interaction,
        family=spec.outcome_family,
        sigma_m=sigma_m,
        nodes=_GL_BIG[0],
        weights=_GL_BIG[1],
    )

    p00 = potential[(0.0, 0.0)]
    p01 = potential[(0.0, 1.0)]
    p10 = potential[(1.0, 0.0)]
    p11 = potential[(1.0, 1.0)]

    acme_control = p01 - p00
    acme_treated = p11 - p10
    ade_control = p10 - p00
    ade_treated = p11 - p01
    total = p11 - p00

    acme_avg = 0.5 * (acme_control + acme_treated)
    ade_avg = 0.5 * (ade_control + ade_treated)
    if abs(total) > _ZERO_TOL:
        pm = acme_avg / total
    else:
        pm = None

    sobel = None
    if spec.outcome_family == "linear" and not spec.interaction:
        sobel = _sobel(
            mediator_model.coef[1],
            mediator_model.se[1],
            outcome_model.coef[2],
            outcome_model.se[2],
            mediator_model.coef[1] * outcome_model.coef[2],
        )

    return MediationFit(
        spec=spec,
        design=design,
        mediator_model=mediator_model,
        outcome_model=outcome_model,
        sigma_m=sigma_m,
        sigma_y=sigma_y,
        potential=potential,
        acme_control=acme_control,
        acme_treated=acme_treated,
        acme_average=acme_avg,
        ade_control=ade_control,
        ade_treated=ade_treated,
        ade_average=ade_avg,
        total_effect=total,
        proportion_mediated=pm,
        sobel=sobel,
    )


def _summarise_from_draws(
    draws: list[float], estimate: float, alpha: float
) -> EffectSummary:
    if not draws:
        raise AnalysisError("no successful simulation draws")
    return EffectSummary(
        estimate=float(estimate),
        se=float(sample_sd(draws)),
        ci_low=float(percentile(draws, alpha / 2.0)),
        ci_high=float(percentile(draws, 1.0 - alpha / 2.0)),
        p_value=float(simulation_p_value(draws)),
        n_sims=len(draws),
    )


def _effect_tuple(fit: MediationFit) -> tuple[float, float, float, float, float, float]:
    return (
        fit.acme_control,
        fit.acme_treated,
        fit.acme_average,
        fit.ade_control,
        fit.ade_treated,
        fit.total_effect,
    )


def _quasi_bayes_draws(
    fit: MediationFit, rng: RandomSource, n_sims: int
) -> tuple[list[list[float]], list[float]]:
    """Draw ``(acme_c, acme_t, acme_avg, ade_c, ade_t, te, pm)`` per iteration."""

    design = fit.design
    mm = fit.mediator_model
    om = fit.outcome_model
    family = fit.spec.outcome_family
    draws: list[list[float]] = []
    pms: list[float] = []
    for _ in range(n_sims):
        a_draw = rng.multivariate_normal(mm.coef, mm.cov)
        b_draw = rng.multivariate_normal(om.coef, om.cov)
        if family == "logit":
            sigma_m_draw = math.sqrt(mm.df * mm.sigma2 / rng.chi_square(mm.df))
        else:
            sigma_m_draw = mm.sigma
        pot = potential_means(
            a_draw,
            b_draw,
            design,
            interaction=fit.spec.interaction,
            family=family,
            sigma_m=sigma_m_draw,
            nodes=_GL_SMALL[0],
            weights=_GL_SMALL[1],
        )
        p00, p01 = pot[(0.0, 0.0)], pot[(0.0, 1.0)]
        p10, p11 = pot[(1.0, 0.0)], pot[(1.0, 1.0)]
        acme_c = p01 - p00
        acme_t = p11 - p10
        ade_c = p10 - p00
        ade_t = p11 - p01
        te = p11 - p00
        acme_avg = 0.5 * (acme_c + acme_t)
        draws.append([acme_c, acme_t, acme_avg, ade_c, ade_t, te])
        if abs(te) > _ZERO_TOL:
            pms.append(acme_avg / te)
    return draws, pms


def _bootstrap_draws(
    design: Design, spec: MediationSpec, rng: RandomSource, n_sims: int
) -> tuple[list[list[float]], list[float]]:
    draws: list[list[float]] = []
    pms: list[float] = []
    n = design.n
    attempts = 0
    limit = n_sims * 10
    while len(draws) < n_sims and attempts < limit:
        attempts += 1
        indices = rng.choice_indices(n, n)
        sub = design.subset(indices)
        try:
            sub_fit = fit_mediation(sub, spec)
        except (RegressionError, AnalysisError):
            continue
        values = _effect_tuple(sub_fit)
        draws.append(list(values[:6]))
        if abs(sub_fit.total_effect) > _ZERO_TOL:
            pms.append(sub_fit.acme_average / sub_fit.total_effect)
    if not draws:
        raise AnalysisError(
            "every bootstrap replicate failed to fit; the sample may be too small "
            "or too collinear"
        )
    return draws, pms


def mediate(
    design: Design,
    spec: MediationSpec,
    *,
    sim_method: str = "quasi-bayes",
    n_sims: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MediationResult:
    """Run the full mediation analysis with simulation-based inference."""

    if n_sims < 10:
        raise AnalysisError("n_sims must be at least 10 for stable intervals")
    if not 0.0 < alpha < 1.0:
        raise AnalysisError("alpha must lie strictly between 0 and 1")
    if sim_method not in {"quasi-bayes", "bootstrap"}:
        raise AnalysisError(
            f"unknown sim_method {sim_method!r}; use 'quasi-bayes' or 'bootstrap'"
        )

    fit = fit_mediation(design, spec)
    rng = RandomSource(seed)
    if sim_method == "quasi-bayes":
        draws, pm_draws = _quasi_bayes_draws(fit, rng, n_sims)
    else:
        draws, pm_draws = _bootstrap_draws(design, spec, rng, n_sims)

    acme_c = [d[0] for d in draws]
    acme_t = [d[1] for d in draws]
    acme_avg = [d[2] for d in draws]
    ade_c = [d[3] for d in draws]
    ade_t = [d[4] for d in draws]
    te = [d[5] for d in draws]
    ade_avg_draws = [0.5 * (c + t) for c, t in zip(ade_c, ade_t)]

    acme_summary = _summarise_from_draws(acme_avg, fit.acme_average, alpha)
    ade_summary = _summarise_from_draws(ade_avg_draws, fit.ade_average, alpha)
    te_summary = _summarise_from_draws(te, fit.total_effect, alpha)
    pm_summary = (
        _summarise_from_draws(pm_draws, fit.proportion_mediated, alpha)
        if fit.proportion_mediated is not None and pm_draws
        else None
    )

    return MediationResult(
        fit=fit,
        sim_method=sim_method,
        n_sims=n_sims,
        seed=seed,
        acme=acme_summary,
        ade=ade_summary,
        total_effect=te_summary,
        proportion_mediated=pm_summary,
        acme_control_draws=acme_c,
        acme_treated_draws=acme_t,
        ade_control_draws=ade_c,
        ade_treated_draws=ade_t,
    )
