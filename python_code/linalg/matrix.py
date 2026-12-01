"""Dense matrix and real-vector storage backed by precision-configurable IEEE-754 arrays."""

from __future__ import annotations

from array import array
import math
from typing import Iterable, List, Sequence, Tuple

from linalg.config import array_typecode, is_single_precision


def real_vector(length: int, fill: float = 0.0) -> array:
    """Allocate a contiguous IEEE-754 float32 or float64 vector."""
    tc = array_typecode()
    if fill == 0.0:
        return array(tc, [0.0]) * length
    return array(tc, [float(fill)]) * length


def as_real_vector(values: Iterable[float]) -> array:
    """Convert any numeric iterable into a precision-typed contiguous real array."""
    return array(array_typecode(), (float(v) for v in values))


def vector_l2_norm(vec: Sequence[float]) -> float:
    """Euclidean L2 norm accumulated in 64-bit float."""
    acc = 0.0
    for v in vec:
        acc += v * v
    return math.sqrt(acc)


class DenseMatrix:
    """Contiguous row-major dense matrix honoring linalg.config precision (float32/float64)."""

    __slots__ = ("_rows", "_cols", "_data")

    def __init__(self, rows: int, cols: int, fill: float = 0.0) -> None:
        if rows < 0 or cols < 0:
            raise ValueError("DenseMatrix dimensions must be non-negative")
        self._rows = int(rows)
        self._cols = int(cols)
        self._data = real_vector(self._rows * self._cols, fill)

    @classmethod
    def from_rows(cls, rows_data: Sequence[Sequence[float]]) -> DenseMatrix:
        if not rows_data:
            return cls(0, 0)
        nrows = len(rows_data)
        ncols = len(rows_data[0])
        mat = cls(nrows, ncols)
        data = mat._data
        idx = 0
        for row in rows_data:
            if len(row) != ncols:
                raise ValueError("Ragged row lengths in DenseMatrix.from_rows")
            for val in row:
                data[idx] = float(val)
                idx += 1
        return mat

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._rows, self._cols)

    @property
    def is_square(self) -> bool:
        return self._rows == self._cols

    @property
    def data(self) -> array:
        return self._data

    def copy(self) -> DenseMatrix:
        out = DenseMatrix.__new__(DenseMatrix)
        out._rows = self._rows
        out._cols = self._cols
        out._data = array(self._data.typecode, self._data)
        return out

    def __getitem__(self, key: Tuple[int, int]) -> float:
        r, c = key
        return self._data[r * self._cols + c]

    def __setitem__(self, key: Tuple[int, int], value: float) -> None:
        r, c = key
        self._data[r * self._cols + c] = float(value)

    def row_slice(self, r: int) -> array:
        start = r * self._cols
        return self._data[start : start + self._cols]

    def to_nested_lists(self) -> List[List[float]]:
        cols = self._cols
        d = self._data
        return [list(d[r * cols : (r + 1) * cols]) for r in range(self._rows)]

    def symmetrize(self) -> None:
        if not self.is_square:
            raise ValueError("Cannot symmetrize a non-square matrix")
        n = self._rows
        d = self._data
        for i in range(n):
            row_i = i * n
            for j in range(i + 1, n):
                avg = 0.5 * (d[row_i + j] + d[j * n + i])
                d[row_i + j] = avg
                d[j * n + i] = avg

    def frobenius_norm(self) -> float:
        return vector_l2_norm(self._data)

    def __repr__(self) -> str:
        prec = "float32" if is_single_precision() else "float64"
        return f"DenseMatrix(shape={self.shape}, dtype={prec})"
