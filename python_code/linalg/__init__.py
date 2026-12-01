"""Standalone swappable linear algebra package for precision-configurable dense solvers."""

from __future__ import annotations

from linalg.base import BackendRegistry, LinearSolver, MatrixOperator, SymmetryHint
from linalg.config import (
    USE_SINGLE_PRECISION,
    array_typecode,
    is_single_precision,
    machine_epsilon,
    quantize_real,
    real_bytes,
)
from linalg.cupy_cuda_backend import CupyCudaOperator, CupyCudaSolver, cupy_available
from linalg.matrix import DenseMatrix, as_real_vector, real_vector, vector_l2_norm
from linalg.numpy_scipy_backend import (
    NumpyOperator,
    NumpyScipySolver,
    numpy_available,
    scipy_available,
)
from linalg.pure_python_backend import PurePythonOperator, PurePythonSolver

default_registry = BackendRegistry()
default_registry.register("python", PurePythonSolver, PurePythonOperator)
# Convenient alias so `--solver cpu` works consistently across C, C++, and Python CLIs.
default_registry.register("cpu", PurePythonSolver, PurePythonOperator)

if numpy_available():
    default_registry.register("numpy", NumpyScipySolver, NumpyOperator)
if scipy_available():
    default_registry.register("scipy", NumpyScipySolver, NumpyOperator)
    default_registry.register("lapack", NumpyScipySolver, NumpyOperator)
if cupy_available():
    default_registry.register("cuda", CupyCudaSolver, CupyCudaOperator)

__all__ = [
    "USE_SINGLE_PRECISION",
    "is_single_precision",
    "array_typecode",
    "real_bytes",
    "machine_epsilon",
    "quantize_real",
    "DenseMatrix",
    "real_vector",
    "as_real_vector",
    "vector_l2_norm",
    "SymmetryHint",
    "LinearSolver",
    "MatrixOperator",
    "BackendRegistry",
    "default_registry",
    "PurePythonSolver",
    "PurePythonOperator",
    "NumpyScipySolver",
    "NumpyOperator",
    "CupyCudaSolver",
    "CupyCudaOperator",
]
