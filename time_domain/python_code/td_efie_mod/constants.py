"""Physical constants (SI units) and active floating-point precision helpers."""

from __future__ import annotations

import math

from linalg import (
    array_typecode,
    is_single_precision,
    machine_epsilon,
    quantize_real,
    real_bytes,
)

PI: float = math.pi
FOUR_PI: float = 4.0 * math.pi
INV_FOUR_PI: float = 1.0 / FOUR_PI

C0: float = 299792458.0                  # Speed of light in free space [m/s]
MU0: float = 4.0e-7 * math.pi            # Permeability of free space [H/m]
EPS0: float = 1.0 / (MU0 * C0 * C0)      # Permittivity of free space [F/m]
ETA0: float = MU0 * C0                   # Intrinsic impedance of free space [Ohm]

__all__ = [
    "PI",
    "FOUR_PI",
    "INV_FOUR_PI",
    "C0",
    "MU0",
    "EPS0",
    "ETA0",
    "is_single_precision",
    "array_typecode",
    "real_bytes",
    "machine_epsilon",
    "quantize_real",
]
