"""Optional NumPy/SciPy (LAPACK/BLAS) backend for the swappable linalg package."""

from __future__ import annotations

from array import array
from typing import Any, Sequence

from linalg.base import LinearSolver, MatrixOperator, SymmetryHint
from linalg.config import array_typecode, is_single_precision
from linalg.matrix import DenseMatrix

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None

try:
    import scipy.linalg as _sp_linalg
except ImportError:  # pragma: no cover - optional dependency
    _sp_linalg = None


def numpy_available() -> bool:
    return _np is not None


def scipy_available() -> bool:
    return _np is not None and _sp_linalg is not None


def _np_dtype() -> Any:
    return _np.float32 if is_single_precision() else _np.float64


class NumpyScipySolver(LinearSolver):
    """LAPACK-backed Cholesky / LU solver using SciPy (or NumPy fallback)."""

    def __init__(self) -> None:
        if _np is None:
            raise ImportError("NumPy is required for NumpyScipySolver")
        self._dim = 0
        self._is_cholesky = False
        self._chol: Any = None
        self._lu: Any = None
        self._mat: Any = None

    @property
    def backend_name(self) -> str:
        return "scipy" if _sp_linalg is not None else "numpy"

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
            raise ValueError("NumpyScipySolver requires non-empty square matrix")
        self._dim = matrix.rows
        arr = _np.frombuffer(matrix.data, dtype=_np_dtype()).reshape(self._dim, self._dim).copy()
        self._chol = None
        self._lu = None
        self._mat = None

        if _sp_linalg is not None:
            if hint == SymmetryHint.SPD:
                try:
                    self._chol = _sp_linalg.cho_factor(arr, lower=True, check_finite=False)
                    self._is_cholesky = True
                    return
                except _sp_linalg.LinAlgError:
                    pass
            self._lu = _sp_linalg.lu_factor(arr, check_finite=False)
            self._is_cholesky = False
            return

        # Pure NumPy fallback (no SciPy)
        if hint == SymmetryHint.SPD:
            try:
                self._chol = _np.linalg.cholesky(arr)
                self._is_cholesky = True
                return
            except _np.linalg.LinAlgError:
                pass
        self._mat = arr
        self._is_cholesky = False

    def solve(self, rhs: Sequence[float]) -> array:
        if self._dim == 0:
            raise RuntimeError("NumpyScipySolver.solve called before factorize()")
        b = _np.asarray(rhs, dtype=_np_dtype())
        if _sp_linalg is not None:
            if self._is_cholesky:
                sol = _sp_linalg.cho_solve(self._chol, b, check_finite=False)
            else:
                sol = _sp_linalg.lu_solve(self._lu, b, check_finite=False)
        else:
            if self._is_cholesky:
                low = self._chol
                y = _np.linalg.solve(low, b)
                sol = _np.linalg.solve(low.T, y)
            else:
                sol = _np.linalg.solve(self._mat, b)
        return array(array_typecode(), sol.tolist())


class NumpyOperator(MatrixOperator):
    """BLAS-backed matrix-vector operator using NumPy."""

    def __init__(self) -> None:
        if _np is None:
            raise ImportError("NumPy is required for NumpyOperator")

    @property
    def backend_name(self) -> str:
        return "scipy" if _sp_linalg is not None else "numpy"

    def gemv(
        self,
        matrix: DenseMatrix,
        x: Sequence[float],
        alpha: float = 1.0,
        beta: float = 0.0,
        y: Sequence[float] | None = None,
    ) -> array:
        dt = _np_dtype()
        a = _np.frombuffer(matrix.data, dtype=dt).reshape(matrix.rows, matrix.cols)
        xv = _np.asarray(x, dtype=dt)
        res = dt(alpha) * (a @ xv)
        if beta != 0.0 and y is not None:
            res = res + dt(beta) * _np.asarray(y, dtype=dt)
        return array(array_typecode(), res.tolist())
