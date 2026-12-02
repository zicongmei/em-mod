"""Abstract linear-algebra interfaces and swappable backend registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from array import array
from enum import Enum
from typing import Any, Callable, Dict, List, Sequence, Tuple

from linalg.matrix import DenseMatrix


class SymmetryHint(Enum):
    GENERAL = "general"
    SPD = "spd"


class LinearSolver(ABC):
    """Abstract factorize-once / solve-many dense linear system solver."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of the concrete linear algebra backend."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Matrix dimension N after factorize()."""

    @property
    @abstractmethod
    def used_cholesky(self) -> bool:
        """True if Cholesky factorization succeeded on the last factorize() call."""

    @abstractmethod
    def factorize(
        self,
        matrix: DenseMatrix,
        hint: SymmetryHint = SymmetryHint.SPD,
    ) -> None:
        """Factorize square matrix A (attempting Cholesky for SPD with LU fallback)."""

    @abstractmethod
    def solve(self, rhs: Sequence[float]) -> array:
        """Solve A * x = rhs using the stored factorization and return x."""


class MatrixOperator(ABC):
    """Abstract dense matrix-vector product operator (y = alpha * A * x + beta * y)."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of the concrete operator backend."""

    @abstractmethod
    def gemv(
        self,
        matrix: DenseMatrix,
        x: Sequence[float],
        alpha: float = 1.0,
        beta: float = 0.0,
        y: Sequence[float] | None = None,
    ) -> array:
        """Compute y = alpha * matrix * x + beta * y."""

    def symv(
        self,
        sym_matrix: DenseMatrix,
        x: Sequence[float],
        alpha: float = 1.0,
        beta: float = 0.0,
        y: Sequence[float] | None = None,
    ) -> array:
        """Compute y = alpha * sym_matrix * x + beta * y for symmetric matrix."""
        return self.gemv(sym_matrix, x, alpha=alpha, beta=beta, y=y)

    def prepare_symmetric(self, sym_matrix: DenseMatrix) -> Any:
        """Optional hook to cache a symmetric matrix on the backend device (e.g. GPU VRAM)."""
        return None

    def symv_prepared(
        self,
        prepared: Any,
        sym_matrix: DenseMatrix,
        x: Sequence[float],
        alpha: float = 1.0,
        beta: float = 0.0,
        y: Sequence[float] | None = None,
    ) -> array:
        """Compute y = alpha * A * x + beta * y using a prepared symmetric matrix handle."""
        return self.symv(sym_matrix, x, alpha=alpha, beta=beta, y=y)


class BackendRegistry:
    """Registry allowing built-in or user-supplied linear algebra backends to be swapped at runtime."""

    def __init__(self) -> None:
        self._backends: Dict[
            str, Tuple[Callable[[], LinearSolver], Callable[[], MatrixOperator]]
        ] = {}

    def register(
        self,
        name: str,
        solver_factory: Callable[[], LinearSolver],
        operator_factory: Callable[[], MatrixOperator],
    ) -> None:
        if not name or name == "auto":
            raise ValueError(f"Invalid backend name: {name!r}")
        self._backends[name] = (solver_factory, operator_factory)

    def has_backend(self, name: str) -> bool:
        return name == "auto" or name in self._backends

    def available_backends(self) -> List[str]:
        return list(self._backends.keys())

    def _resolve_auto(self) -> str:
        for preferred in ("cuda", "scipy", "numpy", "python"):
            if preferred in self._backends:
                return preferred
        if not self._backends:
            raise RuntimeError("No linear algebra backends registered")
        return next(iter(self._backends))

    def create_solver(self, name: str = "auto") -> LinearSolver:
        target = self._resolve_auto() if name == "auto" else name
        if target not in self._backends:
            raise KeyError(
                f"Unknown linear solver backend {name!r}; available={self.available_backends()}"
            )
        return self._backends[target][0]()

    def create_operator(self, name: str = "auto") -> MatrixOperator:
        target = self._resolve_auto() if name == "auto" else name
        if target not in self._backends:
            raise KeyError(
                f"Unknown matrix operator backend {name!r}; available={self.available_backends()}"
            )
        return self._backends[target][1]()
