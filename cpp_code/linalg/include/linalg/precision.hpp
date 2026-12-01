#pragma once

#include <cmath>
#include <cstddef>

// ============================================================================
// Single-header floating-point precision configuration.
//
// Set LINALG_USE_FLOAT to 1 for 32-bit single precision (float),
// or 0 for 64-bit double precision (double, default).
// Can also be overridden from the compiler command line: -DLINALG_USE_FLOAT=1
// ============================================================================
#ifndef LINALG_USE_FLOAT
#define LINALG_USE_FLOAT 0
#endif

namespace linalg {

#if LINALG_USE_FLOAT
using Real = float;
inline constexpr bool kIsSinglePrecision = true;
inline constexpr Real kMachineEpsilon = 1.19209290e-7f;
#else
using Real = double;
inline constexpr bool kIsSinglePrecision = false;
inline constexpr Real kMachineEpsilon = 2.2204460492503131e-16;
#endif

constexpr Real real_cast(double value) noexcept {
    return static_cast<Real>(value);
}

}  // namespace linalg
