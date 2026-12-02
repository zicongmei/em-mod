"""Single-file floating-point precision configuration for the linalg package.

Set USE_SINGLE_PRECISION = True for 32-bit single precision (IEEE-754 float32),
or False for 64-bit double precision (IEEE-754 float64, default).

Can also be overridden without editing this file via environment variable:
    EM_USE_FLOAT=1
"""

from __future__ import annotations

import os
import struct

# Default precision: 64-bit double (set True to switch to 32-bit float globally).
USE_SINGLE_PRECISION: bool = False


def is_single_precision() -> bool:
    """Return True when configured for 32-bit IEEE-754 single precision."""
    env = os.environ.get("EM_USE_FLOAT")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "float", "float32")
    return USE_SINGLE_PRECISION


def array_typecode() -> str:
    """Return Python `array.array` typecode ('f' for float32, 'd' for float64)."""
    return "f" if is_single_precision() else "d"


def real_bytes() -> int:
    """Return storage size in bytes per real scalar (4 or 8)."""
    return 4 if is_single_precision() else 8


def machine_epsilon() -> float:
    """Return machine epsilon for the active precision."""
    return 1.19209290e-7 if is_single_precision() else 2.2204460492503131e-16


def quantize_real(value: float) -> float:
    """Round a Python float to exact IEEE-754 float32 if single precision is active."""
    if is_single_precision():
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]
    return float(value)
