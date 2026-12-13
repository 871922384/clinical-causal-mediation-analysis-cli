"""Deterministic pseudo-random plumbing for Monte-Carlo inference.

The generators here are built only on :class:`random.Random`, whose core
Mersenne-Twister stream is stable across Python releases and platforms.  The
normal generator uses the Marsaglia polar method (only arithmetic, ``log`` and
``sqrt``) so a given seed always produces the same draws on a given build.
"""

from __future__ import annotations

import math
import random

from .linalg import cholesky

__all__ = [
    "RandomSource",
    "percentile",
    "simulation_p_value",
    "summarise",
]


class RandomSource:
    """A thin deterministic wrapper around :class:`random.Random`."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(int(seed))
        self.seed = int(seed)

    def uniform(self) -> float:
        return self._rng.random()

    def normal(self) -> float:
        # Marsaglia polar method; avoids any platform trigonometric tables.
        while True:
            u = 2.0 * self.uniform() - 1.0
            v = 2.0 * self.uniform() - 1.0
            s = u * u + v * v
            if 0.0 < s < 1.0:
                factor = math.sqrt(-2.0 * math.log(s) / s)
                return u * factor

    def normals(self, count: int) -> list[float]:
        return [self.normal() for _ in range(count)]

    def chi_square(self, df: int) -> float:
        if df <= 0:
            raise ValueError("degrees of freedom must be positive")
        total = 0.0
        for _ in range(df):
            z = self.normal()
            total += z * z
        return total

    def multivariate_normal(
        self, mean: list[float], cov: list[list[float]]
    ) -> list[float]:
        # A perfectly fitted model (for example a constant response) has a zero
        # residual variance, hence a zero coefficient covariance.  The draw is
        # then degenerate and equal to the point estimate.
        if not cov or all(value == 0.0 for row in cov for value in row):
            return [float(value) for value in mean]
        low = cholesky(cov)
        p = len(mean)
        z = self.normals(p)
        out = [0.0] * p
        for i in range(p):
            s = 0.0
            for j in range(i + 1):
                s += low[i][j] * z[j]
            out[i] = mean[i] + s
        return out

    def choice_indices(self, n: int, size: int) -> list[int]:
        return [self._rng.randrange(n) for _ in range(size)]


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile of a sample (``q`` in ``[0, 1]``)."""

    if not values:
        raise ValueError("cannot take a percentile of an empty sample")
    if not 0.0 <= q <= 1.0:
        raise ValueError("percentile must lie in [0, 1]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lower = int(math.floor(pos))
    upper = min(lower + 1, len(ordered) - 1)
    frac = pos - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_sd(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mu = mean(values)
    var = sum((v - mu) ** 2 for v in values) / (n - 1)
    return math.sqrt(var)


def simulation_p_value(draws: list[float]) -> float:
    """Two-sided p-value from the position of zero in a simulation sample."""

    if not draws:
        raise ValueError("no draws supplied")
    below = sum(1 for d in draws if d <= 0.0)
    above = sum(1 for d in draws if d >= 0.0)
    p = 2.0 * min(below, above) / len(draws)
    return min(max(p, 0.0), 1.0)


def summarise(draws: list[float], estimate: float, alpha: float = 0.05) -> dict:
    """Summarise a simulation sample into estimate/SE/CI/p-value fields."""

    return {
        "estimate": float(estimate),
        "se": float(sample_sd(draws)),
        "ci_low": float(percentile(draws, alpha / 2.0)),
        "ci_high": float(percentile(draws, 1.0 - alpha / 2.0)),
        "p_value": float(simulation_p_value(draws)),
        "n_sims": len(draws),
    }
