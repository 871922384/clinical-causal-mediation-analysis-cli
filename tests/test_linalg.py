"""Tests for the dependency-free linear algebra kernels."""

from __future__ import annotations

import math
import unittest

from clinical_mediation_cli.linalg import (
    QR,
    SingularMatrixError,
    cholesky,
    gauss_legendre,
    identity,
    mat_add,
    mat_mul,
    mat_vec,
    scalar_mul,
    stable_logistic,
    symmetrise,
    transpose,
    zeros,
)


class TestBasics(unittest.TestCase):
    def test_zeros_shape(self):
        self.assertEqual(len(zeros(3, 4)), 3)
        self.assertEqual(len(zeros(3, 4)[0]), 4)

    def test_zeros_square(self):
        self.assertEqual(zeros(2), [[0.0, 0.0], [0.0, 0.0]])

    def test_identity(self):
        self.assertEqual(identity(3), [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])

    def test_transpose(self):
        self.assertEqual(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])

    def test_transpose_empty(self):
        self.assertEqual(transpose([]), [])

    def test_mat_vec(self):
        self.assertEqual(mat_vec([[1, 2], [3, 4]], [1, 1]), [3, 7])

    def test_mat_mul_identity(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        self.assertEqual(mat_mul(a, identity(2)), a)

    def test_mat_add(self):
        self.assertEqual(mat_add([[1, 2]], [[3, 4]]), [[4.0, 6.0]])

    def test_scalar_mul(self):
        self.assertEqual(scalar_mul([[1, 2]], 2), [[2.0, 4.0]])

    def test_symmetrise(self):
        out = symmetrise([[1.0, 2.0], [0.0, 4.0]])
        self.assertAlmostEqual(out[0][1], 1.0)
        self.assertAlmostEqual(out[1][0], 1.0)


class TestCholesky(unittest.TestCase):
    def test_factor_reconstructs(self):
        a = [[4.0, 2.0], [2.0, 3.0]]
        low = cholesky(a)
        rebuilt = mat_mul(low, transpose(low))
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(rebuilt[i][j], a[i][j], places=12)

    def test_lower_triangular(self):
        low = cholesky([[2.0, 0.5], [0.5, 1.0]])
        self.assertEqual(low[0][1], 0.0)

    def test_non_positive_definite_raises(self):
        with self.assertRaises(SingularMatrixError):
            cholesky([[1.0, 2.0], [2.0, 1.0]])

    def test_zero_matrix_raises(self):
        with self.assertRaises(SingularMatrixError):
            cholesky([[0.0]])


class TestQR(unittest.TestCase):
    def test_solve_exact_system(self):
        # y = 2 + 3x on three points
        x = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
        y = [2.0, 5.0, 8.0]
        coef = QR(x).solve(y)
        self.assertAlmostEqual(coef[0], 2.0, places=12)
        self.assertAlmostEqual(coef[1], 3.0, places=12)

    def test_solve_least_squares(self):
        x = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
        y = [1.0, 2.0, 2.0]
        coef = QR(x).solve(y)
        self.assertAlmostEqual(coef[0], 7.0 / 6.0, places=10)
        self.assertAlmostEqual(coef[1], 0.5, places=10)

    def test_inverse_xtx_two_by_two(self):
        # X = [[1,1],[1,2],[1,3]] -> X'X = [[3,6],[6,14]], det 6 -> inv
        x = [[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]
        inv = QR(x).inverse_xtx()
        self.assertAlmostEqual(inv[0][0], 14.0 / 6.0, places=12)
        self.assertAlmostEqual(inv[0][1], -6.0 / 6.0, places=12)
        self.assertAlmostEqual(inv[1][1], 3.0 / 6.0, places=12)

    def test_inverse_xtx_symmetric(self):
        x = [[1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 2.0, 3.0], [1.0, 3.0, 2.0]]
        inv = QR(x).inverse_xtx()
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(inv[i][j], inv[j][i], places=14)

    def test_apply_qt_preserves_norm(self):
        x = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
        qr = QR(x)
        b = [1.0, 2.0, 3.0]
        rotated = qr.apply_qt(b)
        self.assertAlmostEqual(
            sum(v * v for v in rotated), sum(v * v for v in b), places=12
        )

    def test_rank_deficient_raises(self):
        with self.assertRaises(SingularMatrixError):
            QR([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])

    def test_more_columns_than_rows_raises(self):
        with self.assertRaises(SingularMatrixError):
            QR([[1.0, 2.0, 3.0]])

    def test_empty_raises(self):
        with self.assertRaises(SingularMatrixError):
            QR([])

    def test_constant_column_raises(self):
        with self.assertRaises(SingularMatrixError):
            QR([[1.0, 5.0], [1.0, 5.0], [1.0, 5.0]])


class TestQuadrature(unittest.TestCase):
    def test_weights_sum_to_interval_length(self):
        nodes, weights = gauss_legendre(8, 0.0, 2.0)
        self.assertAlmostEqual(sum(weights), 2.0, places=13)
        self.assertEqual(len(nodes), 8)

    def test_integrates_quadratic_exactly(self):
        nodes, weights = gauss_legendre(4, -1.0, 1.0)
        integral = sum(w * x * x for x, w in zip(nodes, weights))
        self.assertAlmostEqual(integral, 2.0 / 3.0, places=14)

    def test_integrates_quartic_exactly(self):
        nodes, weights = gauss_legendre(5, -1.0, 1.0)
        integral = sum(w * x ** 4 for x, w in zip(nodes, weights))
        self.assertAlmostEqual(integral, 2.0 / 5.0, places=14)

    def test_nodes_symmetric(self):
        nodes, _ = gauss_legendre(9, -1.0, 1.0)
        for i in range(len(nodes)):
            self.assertAlmostEqual(nodes[i], -nodes[-1 - i], places=13)

    def test_invalid_order(self):
        with self.assertRaises(ValueError):
            gauss_legendre(0)

    def test_normal_expectation(self):
        nodes, weights = gauss_legendre(96, -9.0, 9.0)
        total = 0.0
        for u, w in zip(nodes, weights):
            total += w * math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
        self.assertAlmostEqual(total, 1.0, places=12)


class TestLogistic(unittest.TestCase):
    def test_symmetry(self):
        self.assertAlmostEqual(
            stable_logistic(1.3) + stable_logistic(-1.3), 1.0, places=15
        )

    def test_zero(self):
        self.assertAlmostEqual(stable_logistic(0.0), 0.5, places=15)

    def test_large_positive(self):
        self.assertAlmostEqual(stable_logistic(800.0), 1.0, places=15)

    def test_large_negative(self):
        self.assertAlmostEqual(stable_logistic(-800.0), 0.0, places=15)

    def test_bounds(self):
        for value in (-50, -1, 0, 1, 50):
            self.assertGreaterEqual(stable_logistic(value), 0.0)
            self.assertLessEqual(stable_logistic(value), 1.0)


if __name__ == "__main__":
    unittest.main()
