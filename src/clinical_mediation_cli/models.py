"""Regression engines for the mediator and outcome models.

Only two estimators are required by the causal mediation framework:

* ordinary least squares for the linear mediator/outcome models, and
* iteratively reweighted least squares (IRLS) for a binary logistic outcome.

Both are fitted with a Householder QR factorisation so that coefficients,
standard errors and covariance matrices agree with R's ``stats::lm`` and
``stats::glm`` to near machine precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .linalg import (
    QR,
    SingularMatrixError,
    stable_logistic,
)

__all__ = ["LinearFit", "LogisticFit", "fit_ols", "fit_logit", "RegressionError"]


class RegressionError(ValueError):
    """Raised when a regression cannot be estimated."""


@dataclass
class LinearFit:
    """Ordinary least squares fit."""

    names: list[str]
    coef: list[float]
    se: list[float]
    cov: list[list[float]]
    sigma2: float
    sigma: float
    df: int
    n: int
    rss: float
    tss: float
    r_squared: float
    residuals: list[float] = field(repr=False, default_factory=list)

    def term(self, name: str) -> float:
        try:
            return self.coef[self.names.index(name)]
        except ValueError as exc:  # pragma: no cover - defensive
            raise KeyError(f"term {name!r} not in model") from exc

    def as_dict(self) -> dict:
        return {
            "terms": list(self.names),
            "coefficients": [float(v) for v in self.coef],
            "std_errors": [float(v) for v in self.se],
            "sigma": float(self.sigma),
            "df_residual": int(self.df),
        }


@dataclass
class LogisticFit:
    """Binary logistic regression fit via IRLS."""

    names: list[str]
    coef: list[float]
    se: list[float]
    cov: list[list[float]]
    deviance: float
    null_deviance: float
    n: int
    df: int
    iterations: int
    converged: bool

    def term(self, name: str) -> float:
        try:
            return self.coef[self.names.index(name)]
        except ValueError as exc:  # pragma: no cover - defensive
            raise KeyError(f"term {name!r} not in model") from exc

    def as_dict(self) -> dict:
        return {
            "terms": list(self.names),
            "coefficients": [float(v) for v in self.coef],
            "std_errors": [float(v) for v in self.se],
            "deviance": float(self.deviance),
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
        }


def _check_design(x: list[list[float]], n: int) -> None:
    if len(x) != n:
        raise RegressionError(f"design has {len(x)} rows but response has {n}")
    width = len(x[0]) if x else 0
    for i, row in enumerate(x):
        if len(row) != width:
            raise RegressionError(f"ragged design matrix at row {i}")


def fit_ols(y: list[float], x: list[list[float]], names: list[str]) -> LinearFit:
    """Fit ``y ~ X`` by least squares with a Householder QR factorisation."""

    n = len(y)
    if n == 0:
        raise RegressionError("cannot fit a model with zero observations")
    _check_design(x, n)
    p = len(x[0])
    if n <= p:
        raise RegressionError(
            f"need more observations ({n}) than parameters ({p}) to fit"
        )
    try:
        qr = QR(x)
    except SingularMatrixError as exc:
        raise RegressionError(str(exc)) from exc
    coef = qr.solve(y)
    residuals = [y[i] - sum(x[i][j] * coef[j] for j in range(p)) for i in range(n)]
    rss = sum(r * r for r in residuals)
    df = n - p
    sigma2 = rss / df
    inv = qr.inverse_xtx()
    cov = [[sigma2 * inv[i][j] for j in range(p)] for i in range(p)]
    se = [math.sqrt(cov[i][i]) for i in range(p)]
    mean = sum(y) / n
    tss = sum((v - mean) ** 2 for v in y)
    if tss > 0.0:
        r2 = 1.0 - rss / tss
    else:  # pragma: no cover - degenerate constant response
        r2 = 0.0
    return LinearFit(
        names=list(names),
        coef=coef,
        se=se,
        cov=cov,
        sigma2=sigma2,
        sigma=math.sqrt(sigma2),
        df=df,
        n=n,
        rss=rss,
        tss=tss,
        r_squared=r2,
        residuals=residuals,
    )


def _weighted_qr(x: list[list[float]], w: list[float]) -> QR:
    root = [math.sqrt(max(wi, 0.0)) for wi in w]
    rows = [[root[i] * x[i][j] for j in range(len(x[0]))] for i in range(len(x))]
    return QR(rows)


def fit_logit(
    y: list[float],
    x: list[list[float]],
    names: list[str],
    *,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> LogisticFit:
    """Fit a binary logistic model by IRLS.

    ``y`` must contain only ``0.0`` and ``1.0``.  The convergence criterion is
    the maximum absolute change in the linear predictor between iterations,
    which is stricter than R's default deviance tolerance and therefore yields
    coefficients that agree with ``glm`` to many digits.
    """

    n = len(y)
    if n == 0:
        raise RegressionError("cannot fit a model with zero observations")
    _check_design(x, n)
    p = len(x[0])
    if n <= p:
        raise RegressionError(
            f"need more observations ({n}) than parameters ({p}) to fit"
        )
    bad = [v for v in y if v not in (0.0, 1.0)]
    if bad:
        raise RegressionError("logistic outcome must be coded 0/1")
    counts = sum(y)
    if counts == 0 or counts == n:
        raise RegressionError("logistic outcome has only one observed class")

    beta = [0.0] * p
    eta = [0.0] * n
    converged = False
    iterations = 0
    w = [0.0] * n
    mu = [0.0] * n
    qr = None

    for iterations in range(1, max_iter + 1):
        mu = [stable_logistic(eta[i]) for i in range(n)]
        w = [max(mu[i] * (1.0 - mu[i]), 1e-12) for i in range(n)]
        z = [eta[i] + (y[i] - mu[i]) / w[i] for i in range(n)]
        try:
            qr = _weighted_qr(x, w)
        except SingularMatrixError as exc:
            raise RegressionError(
                "logistic design is rank deficient or separated"
            ) from exc
        root = [math.sqrt(wi) for wi in w]
        zy = [root[i] * z[i] for i in range(n)]
        new_beta = qr.solve(zy)
        new_eta = [sum(x[i][j] * new_beta[j] for j in range(p)) for i in range(n)]
        delta = max(abs(new_eta[i] - eta[i]) for i in range(n))
        eta = new_eta
        beta = new_beta
        if delta < tol:
            converged = True
            break

    if not converged:
        raise RegressionError(
            f"logistic IRLS did not converge in {max_iter} iterations "
            "(possible complete separation)"
        )
    if qr is None:  # pragma: no cover - loop always assigns
        raise RegressionError("internal error: no factorisation computed")

    mu = [stable_logistic(eta[i]) for i in range(n)]
    w = [max(mu[i] * (1.0 - mu[i]), 1e-12) for i in range(n)]
    # Rebuild the factorisation from the final IRLS weights so the covariance
    # matrix matches R's ``vcov.glm`` exactly.
    try:
        qr = _weighted_qr(x, w)
    except SingularMatrixError as exc:  # pragma: no cover - defensive
        raise RegressionError("logistic design is rank deficient") from exc
    inv = qr.inverse_xtx()
    cov = [[inv[i][j] for j in range(p)] for i in range(p)]
    se = [math.sqrt(max(cov[i][i], 0.0)) for i in range(p)]

    def loglik(yi: float, m: float) -> float:
        if yi == 1.0:
            mm = min(max(m, 1e-15), 1.0 - 1e-15)
            return math.log(mm)
        mm = min(max(1.0 - m, 1e-15), 1.0 - 1e-15)
        return math.log(mm)

    ll = sum(loglik(y[i], mu[i]) for i in range(n))
    deviance = -2.0 * ll
    pbar = counts / n
    null_ll = counts * math.log(pbar) + (n - counts) * math.log(1.0 - pbar)
    null_deviance = -2.0 * null_ll

    return LogisticFit(
        names=list(names),
        coef=beta,
        se=se,
        cov=cov,
        deviance=deviance,
        null_deviance=null_deviance,
        n=n,
        df=n - p,
        iterations=iterations,
        converged=converged,
    )
