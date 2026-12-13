"""Dense linear algebra kernels implemented with the Python standard library.

Every routine here is intentionally small and dependency free.  The least
squares solver uses a Householder QR factorisation rather than the normal
equations, which keeps the numerical condition number of the design matrix
squared only once and lets results agree with R's ``lm()`` / ``glm()`` to
double precision.
"""

from __future__ import annotations

import math

__all__ = [
    "SingularMatrixError",
    "zeros",
    "identity",
    "transpose",
    "mat_vec",
    "mat_mul",
    "mat_add",
    "scalar_mul",
    "symmetrise",
    "cholesky",
    "QR",
    "gauss_legendre",
    "stable_logistic",
]


class SingularMatrixError(ValueError):
    """Raised when a matrix is structurally singular or not positive definite."""


def zeros(n: int, m: int | None = None) -> list[list[float]]:
    """Return an ``n`` by ``m`` list-of-lists filled with ``0.0``."""

    if m is None:
        m = n
    return [[0.0] * m for _ in range(n)]


def identity(n: int) -> list[list[float]]:
    """Return the ``n`` by ``n`` identity matrix."""

    out = zeros(n, n)
    for i in range(n):
        out[i][i] = 1.0
    return out


def transpose(a: list[list[float]]) -> list[list[float]]:
    if not a:
        return []
    return [list(row) for row in zip(*a)]


def mat_vec(a: list[list[float]], x: list[float]) -> list[float]:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    if not a or not b:
        return []
    bt = transpose(b)
    return [[sum(ai * bj for ai, bj in zip(row, col)) for col in bt] for row in a]


def mat_add(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def scalar_mul(a: list[list[float]], c: float) -> list[list[float]]:
    return [[c * x for x in row] for row in a]


def symmetrise(a: list[list[float]]) -> list[list[float]]:
    """Return the symmetric part ``(a + a.T) / 2`` of a square matrix."""

    n = len(a)
    out = zeros(n, n)
    for i in range(n):
        for j in range(i, n):
            v = 0.5 * (a[i][j] + a[j][i])
            out[i][j] = v
            out[j][i] = v
    return out


def cholesky(a: list[list[float]]) -> list[list[float]]:
    """Lower-triangular Cholesky factor of a symmetric positive definite matrix."""

    n = len(a)
    low = zeros(n, n)
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 0.0 or not math.isfinite(s):
                    raise SingularMatrixError(
                        "matrix is not positive definite; cannot factor"
                    )
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


class QR:
    """Householder QR factorisation of a tall matrix.

    Parameters
    ----------
    a:
        A list of ``n`` rows, each of length ``p`` with ``n >= p``.
    """

    def __init__(self, a: list[list[float]]) -> None:
        if not a:
            raise SingularMatrixError("cannot factor an empty matrix")
        self.n = len(a)
        self.p = len(a[0])
        if self.n < self.p:
            raise SingularMatrixError(
                f"design matrix has fewer rows ({self.n}) than columns ({self.p})"
            )
        self.r = [row[:] for row in a]
        self._reflectors: list[tuple[int, list[float], float]] = []

        for k in range(self.p):
            column = [self.r[i][k] for i in range(k, self.n)]
            norm = math.sqrt(sum(v * v for v in column))
            if norm <= 1e-14 * max(1.0, max(abs(v) for v in column)):
                raise SingularMatrixError(
                    f"design matrix is rank deficient at column {k}"
                )
            alpha = -norm if column[0] >= 0.0 else norm
            v = column[:]
            v[0] -= alpha
            vv = sum(t * t for t in v)
            if vv <= 0.0:
                continue
            length = len(v)
            for j in range(k, self.p):
                dot = 0.0
                for i in range(length):
                    dot += v[i] * self.r[k + i][j]
                f = 2.0 * dot / vv
                for i in range(length):
                    self.r[k + i][j] -= f * v[i]
            self._reflectors.append((k, v, vv))

        for i in range(self.n):
            for j in range(min(i, self.p)):
                self.r[i][j] = 0.0
        self.rm = [self.r[i][: self.p] for i in range(self.p)]

    def apply_qt(self, b: list[float]) -> list[float]:
        """Return ``Q.T @ b`` for a vector ``b`` of length ``n``."""

        y = list(b)
        for k, v, vv in self._reflectors:
            dot = 0.0
            for i in range(len(v)):
                dot += v[i] * y[k + i]
            f = 2.0 * dot / vv
            for i in range(len(v)):
                y[k + i] -= f * v[i]
        return y

    def solve(self, b: list[float]) -> list[float]:
        """Least-squares solution of ``A x = b``."""

        y = self.apply_qt(b)
        return upper_solve(self.rm, y[: self.p])

    def inverse_xtx(self) -> list[list[float]]:
        """Return ``(A.T @ A)^{-1}`` computed from the ``R`` factor."""

        return xtx_inverse(self.rm)

    def diag_inverse_xtx(self) -> list[float]:
        inv = xtx_inverse(self.rm)
        return [inv[i][i] for i in range(self.p)]


def upper_solve(r: list[list[float]], b: list[float]) -> list[float]:
    """Back substitution for an upper-triangular system ``R x = b``."""

    p = len(r)
    x = [0.0] * p
    for i in range(p - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, p):
            s -= r[i][j] * x[j]
        d = r[i][i]
        if d == 0.0:
            raise SingularMatrixError("singular upper-triangular system")
        x[i] = s / d
    return x


def upper_inverse(r: list[list[float]]) -> list[list[float]]:
    """Inverse of an upper-triangular matrix."""

    p = len(r)
    inv = zeros(p, p)
    for i in range(p - 1, -1, -1):
        if r[i][i] == 0.0:
            raise SingularMatrixError("singular upper-triangular matrix")
        inv[i][i] = 1.0 / r[i][i]
        for j in range(i + 1, p):
            s = 0.0
            for k in range(i + 1, p):
                s += r[i][k] * inv[k][j]
            inv[i][j] = -s / r[i][i]
    return inv


def xtx_inverse(r: list[list[float]]) -> list[list[float]]:
    """``(R.T R)^{-1} = R^{-1} R^{-T}`` for an upper-triangular ``R``."""

    inv = upper_inverse(r)
    p = len(r)
    out = zeros(p, p)
    for i in range(p):
        for j in range(i, p):
            s = 0.0
            for k in range(p):
                s += inv[i][k] * inv[j][k]
            out[i][j] = s
            out[j][i] = s
    return out


def stable_logistic(x: float) -> float:
    """Numerically stable logistic sigmoid."""

    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def gauss_legendre(n: int, a: float = -1.0, b: float = 1.0) -> tuple[list[float], list[float]]:
    """Nodes and weights of the ``n``-point Gauss-Legendre rule on ``[a, b]``.

    The classical Newton iteration on the Legendre polynomials is used.  For
    ``n <= 200`` convergence takes only a handful of steps.
    """

    if n < 1:
        raise ValueError("quadrature order must be positive")
    m = (n + 1) // 2
    xm = 0.5 * (b + a)
    xl = 0.5 * (b - a)
    nodes = [0.0] * n
    weights = [0.0] * n
    for i in range(1, m + 1):
        z = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        pp = 0.0
        for _ in range(50):
            p1 = 1.0
            p2 = 0.0
            for j in range(1, n + 1):
                p3 = p2
                p2 = p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            z1 = z
            z = z1 - p1 / pp
            if abs(z - z1) <= 3.0e-16:
                break
        nodes[i - 1] = xm - xl * z
        nodes[n - i] = xm + xl * z
        w = 2.0 * xl / ((1.0 - z * z) * pp * pp)
        weights[i - 1] = w
        weights[n - i] = w
    return nodes, weights
