"""Pure Python standard-library dense linear solver (zero third-party dependencies)."""

from __future__ import annotations

from array import array
import math
from typing import List, Sequence

from linalg.base import LinearSolver, MatrixOperator, SymmetryHint
from linalg.config import array_typecode
from linalg.matrix import DenseMatrix, real_vector


class PurePythonSolver(LinearSolver):
    """Cholesky (L L^T) with automatic pivoted LU fallback using pure Python stdlib."""

    def __init__(self) -> None:
        self._dim: int = 0
        self._is_cholesky: bool = False
        self._factors: List[List[float]] = []
        self._pivots: List[int] = []

    @property
    def backend_name(self) -> str:
        return "python"

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def used_cholesky(self) -> bool:
        return self._is_cholesky

    def factorize(
        self,
        matrix: DenseMatrix,
        hint: SymmetryHint = SymmetryHint.SPD,
    ) -> None:
        if not matrix.is_square or matrix.rows == 0:
            raise ValueError("PurePythonSolver.factorize requires a non-empty square matrix")
        self._dim = matrix.rows
        if hint == SymmetryHint.SPD and self._try_cholesky(matrix):
            self._is_cholesky = True
            return
        self._is_cholesky = False
        self._factorize_lu(matrix)

    def _try_cholesky(self, matrix: DenseMatrix) -> bool:
        n = self._dim
        src = matrix.data
        low: List[List[float]] = [[0.0] * n for _ in range(n)]
        tc = array_typecode()
        quantize = (tc == "f")
        buf = array("f", [0.0]) if quantize else None

        for i in range(n):
            row_i = low[i]
            base_i = i * n
            for j in range(i + 1):
                row_j = low[j]
                s = src[base_i + j]
                for k in range(j):
                    s -= row_i[k] * row_j[k]
                if i == j:
                    if not (s > 0.0) or not math.isfinite(s):
                        return False
                    val = math.sqrt(s)
                else:
                    val = s / row_j[j]
                if quantize:
                    buf[0] = val
                    val = buf[0]
                row_i[j] = val
        self._factors = low
        self._pivots = []
        return True

    def _factorize_lu(self, matrix: DenseMatrix) -> None:
        n = self._dim
        lu = matrix.to_nested_lists()
        piv = list(range(n))
        tc = array_typecode()
        quantize = (tc == "f")
        buf = array("f", [0.0]) if quantize else None

        for k in range(n):
            pivot_row = k
            max_val = abs(lu[k][k])
            for i in range(k + 1, n):
                cand = abs(lu[i][k])
                if cand > max_val:
                    max_val = cand
                    pivot_row = i
            if max_val == 0.0 or not math.isfinite(max_val):
                raise RuntimeError("PurePythonSolver: singular matrix in LU factorization")
            if pivot_row != k:
                piv[k], piv[pivot_row] = piv[pivot_row], piv[k]
                lu[k], lu[pivot_row] = lu[pivot_row], lu[k]

            row_k = lu[k]
            diag = row_k[k]
            for i in range(k + 1, n):
                row_i = lu[i]
                mult = row_i[k] / diag
                if quantize:
                    buf[0] = mult
                    mult = buf[0]
                row_i[k] = mult
                for j in range(k + 1, n):
                    val = row_i[j] - mult * row_k[j]
                    if quantize:
                        buf[0] = val
                        val = buf[0]
                    row_i[j] = val

        self._factors = lu
        self._pivots = piv

    def solve(self, rhs: Sequence[float]) -> array:
        n = self._dim
        if n == 0:
            raise RuntimeError("PurePythonSolver.solve called before factorize()")
        if len(rhs) != n:
            raise ValueError(f"RHS length {len(rhs)} does not match matrix dimension {n}")

        if self._is_cholesky:
            low = self._factors
            y = [0.0] * n
            for i in range(n):
                row_i = low[i]
                s = float(rhs[i])
                for k in range(i):
                    s -= row_i[k] * y[k]
                y[i] = s / row_i[i]
            x = [0.0] * n
            for i in range(n - 1, -1, -1):
                s = y[i]
                for k in range(i + 1, n):
                    s -= low[k][i] * x[k]
                x[i] = s / low[i][i]
            return array(array_typecode(), x)

        lu = self._factors
        piv = self._pivots
        y = [float(rhs[piv[i]]) for i in range(n)]
        for i in range(n):
            row_i = lu[i]
            s = y[i]
            for k in range(i):
                s -= row_i[k] * y[k]
            y[i] = s
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            row_i = lu[i]
            s = y[i]
            for k in range(i + 1, n):
                s -= row_i[k] * x[k]
            x[i] = s / row_i[i]
        return array(array_typecode(), x)


class PurePythonOperator(MatrixOperator):
    """Pure Python standard-library dense GEMV / SYMV operator."""

    @property
    def backend_name(self) -> str:
        return "python"

    def gemv(
        self,
        matrix: DenseMatrix,
        x: Sequence[float],
        alpha: float = 1.0,
        beta: float = 0.0,
        y: Sequence[float] | None = None,
    ) -> array:
        m, n = matrix.shape
        if len(x) != n:
            raise ValueError(f"Vector x length {len(x)} does not match matrix cols {n}")
        out = real_vector(m, 0.0)
        data = matrix.data
        x_list = list(x)
        has_beta = (beta != 0.0 and y is not None)
        for i in range(m):
            base = i * n
            acc = 0.0
            for j in range(n):
                acc += data[base + j] * x_list[j]
            prev = beta * y[i] if has_beta else 0.0
            out[i] = alpha * acc + prev
        return out
