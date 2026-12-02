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
    import numpy as _np
except ImportError:  # pragma: no cover - optional GPU dependency
    _cp = None
    _cpx_linalg = None
    _np = None


def cupy_available() -> bool:
    return _cp is not None and _cpx_linalg is not None and _np is not None


def _np_dtype() -> Any:
    return _np.float32 if is_single_precision() else _np.float64


def _cp_dtype() -> Any:
    return _cp.float32 if is_single_precision() else _cp.float64


def _dense_to_cupy(matrix: DenseMatrix) -> Any:
    h_view = _np.frombuffer(matrix.data, dtype=_np_dtype()).reshape(matrix.rows, matrix.cols)
    return _cp.asarray(h_view)


def _seq_to_cupy(x: Sequence[float]) -> Any:
    dt = _np_dtype()
    if isinstance(x, array) and x.typecode == array_typecode():
        return _cp.asarray(_np.frombuffer(x, dtype=dt))
    return _cp.asarray(_np.asarray(x, dtype=dt))


def _cupy_to_real_array(d_vec: Any) -> array:
    h_vec = _np.ascontiguousarray(d_vec.get(), dtype=_np_dtype())
    out = array(array_typecode())
    out.frombytes(h_vec.tobytes())
    return out


class CupyCudaSolver(LinearSolver):
    """GPU Cholesky / LU solver backed by NVIDIA cuSOLVER through CuPy."""

    def __init__(self) -> None:
        if not cupy_available():
            raise ImportError("CuPy with cupyx.scipy.linalg is required for CupyCudaSolver")
        self._dim = 0
        self._is_cholesky = False
        self._chol_mode: str = ""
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
        if not matrix.is_square or matrix.rows == 0:
            raise ValueError("CupyCudaSolver requires non-empty square matrix")
        self._dim = matrix.rows
        d_a = _dense_to_cupy(matrix)
        self._chol_mode = ""
        self._chol = None
        self._lu = None

        if hint == SymmetryHint.SPD:
            try:
                if hasattr(_cpx_linalg, "cho_factor"):
                    self._chol = _cpx_linalg.cho_factor(d_a, lower=True)
                    self._chol_mode = "cho"
                else:
                    # CuPy 14+ provides cupy.linalg.cholesky + cupyx.scipy.linalg.solve_triangular
                    d_l = _cp.linalg.cholesky(d_a)
                    if bool(_cp.all(_cp.isfinite(d_l))):
                        self._chol = d_l
                        self._chol_mode = "L"
                    else:
                        raise RuntimeError("Non-SPD Cholesky factor")
                self._is_cholesky = True
                return
            except Exception:
                self._chol = None
                self._chol_mode = ""
        self._lu = _cpx_linalg.lu_factor(d_a)
        self._is_cholesky = False

    def solve(self, rhs: Sequence[float]) -> array:
        if self._dim == 0:
            raise RuntimeError("CupyCudaSolver.solve called before factorize()")
        d_b = _seq_to_cupy(rhs)
        if self._is_cholesky:
            if self._chol_mode == "cho":
                d_x = _cpx_linalg.cho_solve(self._chol, d_b)
            else:
                d_l = self._chol
                d_y = _cpx_linalg.solve_triangular(d_l, d_b, lower=True, check_finite=False)
                d_x = _cpx_linalg.solve_triangular(d_l.T, d_y, lower=False, check_finite=False)
        else:
            d_x = _cpx_linalg.lu_solve(self._lu, d_b)
        return _cupy_to_real_array(d_x)


class CupyCudaOperator(MatrixOperator):
    """GPU cuBLAS matrix-vector operator through CuPy with device-resident caching."""

    def __init__(self) -> None:
        if not cupy_available():
            raise ImportError("CuPy is required for CupyCudaOperator")

    @property
    def backend_name(self) -> str:
        return "cuda"

    def prepare_symmetric(self, sym_matrix: DenseMatrix) -> Any:
        if not sym_matrix.is_square or sym_matrix.rows == 0:
            return None
        return _dense_to_cupy(sym_matrix)

    def symv_prepared(
        self,
        prepared: Any,
        sym_matrix: DenseMatrix,
        x: Sequence[float],
        alpha: float = 1.0,
        beta: float = 0.0,
        y: Sequence[float] | None = None,
    ) -> array:
        if prepared is None:
            return self.symv(sym_matrix, x, alpha=alpha, beta=beta, y=y)
        dt = _cp_dtype()
        d_x = _seq_to_cupy(x)
        d_res = dt(alpha) * (prepared @ d_x)
        if beta != 0.0 and y is not None:
            d_res = d_res + dt(beta) * _seq_to_cupy(y)
        return _cupy_to_real_array(d_res)

    def gemv(
        self,
        matrix: DenseMatrix,
        x: Sequence[float],
        alpha: float = 1.0,
        beta: float = 0.0,
        y: Sequence[float] | None = None,
    ) -> array:
        dt = _cp_dtype()
        d_a = _dense_to_cupy(matrix)
        d_x = _seq_to_cupy(x)
        d_res = dt(alpha) * (d_a @ d_x)
        if beta != 0.0 and y is not None:
            d_res = d_res + dt(beta) * _seq_to_cupy(y)
        return _cupy_to_real_array(d_res)
