"""Optional CUDA GPU (cuSOLVER / cuBLAS via CuPy) backend for the swappable linalg package."""

from __future__ import annotations

from array import array
from typing import Any, Sequence

from linalg.base import LinearSolver, MatrixOperator, SymmetryHint
from linalg.config import array_typecode, is_single_precision
from linalg.matrix import DenseMatrix

try:
    import cupy as _cp
    import cupyx.scipy.linalg as _cpx_linalg
except ImportError:  # pragma: no cover - optional GPU dependency
    _cp = None
    _cpx_linalg = None


def cupy_available() -> bool:
    return _cp is not None and _cpx_linalg is not None


class CupyCudaSolver(LinearSolver):
    """GPU Cholesky / LU solver backed by NVIDIA cuSOLVER through CuPy."""

    def __init__(self) -> None:
        if not cupy_available():
            raise ImportError("CuPy with cupyx.scipy.linalg is required for CupyCudaSolver")
        self._dim = 0
        self._is_cholesky = False
        self._chol: Any = None
        self._lu: Any = None

    @property
    def backend_name(self) -> str:
        return "cuda"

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
        dt = _cp.float32 if is_single_precision() else _cp.float64
        self._dim = matrix.rows
        d_a = _cp.asarray(matrix.to_nested_lists(), dtype=dt)
        self._chol = None
        self._lu = None

        if hint == SymmetryHint.SPD:
            try:
                self._chol = _cpx_linalg.cho_factor(d_a, lower=True)
                self._is_cholesky = True
                return
            except Exception:
                pass
        self._lu = _cpx_linalg.lu_factor(d_a)
        self._is_cholesky = False

    def solve(self, rhs: Sequence[float]) -> array:
        dt = _cp.float32 if is_single_precision() else _cp.float64
        d_b = _cp.asarray(list(rhs), dtype=dt)
        if self._is_cholesky:
            d_x = _cpx_linalg.cho_solve(self._chol, d_b)
        else:
            d_x = _cpx_linalg.lu_solve(self._lu, d_b)
        return array(array_typecode(), d_x.get().tolist())


class CupyCudaOperator(MatrixOperator):
    """GPU cuBLAS matrix-vector operator through CuPy."""

    def __init__(self) -> None:
        if not cupy_available():
            raise ImportError("CuPy is required for CupyCudaOperator")

    @property
    def backend_name(self) -> str:
        return "cuda"

    def gemv(
        self,
        matrix: DenseMatrix,
        x: Sequence[float],
        alpha: float = 1.0,
        beta: float = 0.0,
        y: Sequence[float] | None = None,
    ) -> array:
        dt = _cp.float32 if is_single_precision() else _cp.float64
        d_a = _cp.asarray(matrix.to_nested_lists(), dtype=dt)
        d_x = _cp.asarray(list(x), dtype=dt)
        d_res = dt(alpha) * (d_a @ d_x)
        if beta != 0.0 and y is not None:
            d_res = d_res + dt(beta) * _cp.asarray(list(y), dtype=dt)
        return array(array_typecode(), d_res.get().tolist())
