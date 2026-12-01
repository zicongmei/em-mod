#pragma once

#include <cmath>

#include "linalg/precision.hpp"

namespace mod_em {

using linalg::Real;
using linalg::kIsSinglePrecision;
using linalg::real_cast;

namespace physics {

inline constexpr double kPi = 3.14159265358979323846264338327950288;
inline constexpr double kFourPi = 4.0 * kPi;
inline constexpr double kInvFourPi = 1.0 / kFourPi;

// Free-space electromagnetic constants (SI units).
inline constexpr double kSpeedOfLight = 299792458.0;                         // c_0 [m/s]
inline constexpr double kPermeability0 = 4.0e-7 * kPi;                       // mu_0 [H/m]
inline constexpr double kPermittivity0 =
    1.0 / (kPermeability0 * kSpeedOfLight * kSpeedOfLight);                  // eps_0 [F/m]
inline constexpr double kImpedance0 = kPermeability0 * kSpeedOfLight;        // eta_0 [Ohm]

}  // namespace physics

}  // namespace mod_em
