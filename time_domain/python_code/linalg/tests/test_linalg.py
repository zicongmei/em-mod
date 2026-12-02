"""Standalone tests for the swappable Python linalg package (float32 and float64)."""

from __future__ import annotations

from array import array
import math
import unittest

from linalg import (
    BackendRegistry,
    DenseMatrix,
    LinearSolver,
    PurePythonOperator,
    PurePythonSolver,
    SymmetryHint,
    as_real_vector,
    default_registry,
    is_single_precision,
    real_bytes,
)


def _make_spd(n: int) -> DenseMatrix:
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            v = math.exp(-0.25 * (i - j) ** 2)
            if i == j:
                v += 0.5 * n
            row.append(v)
        rows.append(row)
    return DenseMatrix.from_rows(rows)


def _make_general(n: int) -> DenseMatrix:
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            v = math.sin(1.7 * (i + 1) + 0.9 * (j + 1))
            if i == j:
                v += 4.0
            row.append(v)
        rows.append(row)
    return DenseMatrix.from_rows(rows)


class _CountingCustomSolver(LinearSolver):
    def __init__(self) -> None:
        self._inner = PurePythonSolver()
        self.solve_calls = 0

    @property
    def backend_name(self) -> str:
        return "custom_counting"

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    @property
    def used_cholesky(self) -> bool:
        return self._inner.used_cholesky

    def factorize(self, matrix: DenseMatrix, hint: SymmetryHint = SymmetryHint.SPD) -> None:
        self._inner.factorize(matrix, hint)

    def solve(self, rhs) -> array:
        self.solve_calls += 1
        return self._inner.solve(rhs)


class TestLinalgPackage(unittest.TestCase):
    def _verify_backend(self, registry: BackendRegistry, name: str) -> None:
        tol = 5e-4 if is_single_precision() else 1e-11
        n = 14
        solver = registry.create_solver(name)
        op = registry.create_operator(name)

        x_true = as_real_vector(math.cos(0.4 * (i + 1)) for i in range(n))
        spd = _make_spd(n)
        rhs = op.symv(spd, x_true)
        solver.factorize(spd, SymmetryHint.SPD)
        self.assertTrue(solver.used_cholesky)
        x_sol = solver.solve(rhs)
        err = math.sqrt(sum((a - b) ** 2 for a, b in zip(x_sol, x_true)))
        ref = math.sqrt(sum(b * b for b in x_true))
        self.assertLess(err / ref, tol)

        gen = _make_general(n)
        rhs_g = op.gemv(gen, x_true)
        solver.factorize(gen, SymmetryHint.GENERAL)
        self.assertFalse(solver.used_cholesky)
        x_g = solver.solve(rhs_g)
        err_g = math.sqrt(sum((a - b) ** 2 for a, b in zip(x_g, x_true)))
        self.assertLess(err_g / ref, tol)

        y0 = as_real_vector([2.0] * n)
        y_out = op.gemv(gen, x_true, alpha=-0.5, beta=1.5, y=y0)
        for i in range(n):
            expected = -0.5 * rhs_g[i] + 3.0
            self.assertLess(abs(y_out[i] - expected), tol * 10.0)

    def test_builtin_backends(self) -> None:
        expected_bytes = 4 if is_single_precision() else 8
        self.assertEqual(real_bytes(), expected_bytes)
        for name in default_registry.available_backends():
            self._verify_backend(default_registry, name)

    def test_custom_backend_registration(self) -> None:
        reg = BackendRegistry()
        created: list[_CountingCustomSolver] = []

        def make_custom() -> LinearSolver:
            s = _CountingCustomSolver()
            created.append(s)
            return s

        reg.register("custom_counting", make_custom, PurePythonOperator)
        self._verify_backend(reg, "custom_counting")
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].solve_calls, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
