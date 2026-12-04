#pragma once

#include "fd_em/vec3.hpp"

namespace fd_em {

// Exact Wilton analytical triangle singular integrals:
//   Ib = int_T (1 / R) dS'
//   Ia = int_T ((r' - r_obs) / R) dS'
void wilton_tri_integrals(const Vec3& r_obs,
                          const Vec3& v0, const Vec3& v1, const Vec3& v2,
                          Vec3 n_hat,
                          Real* out_Ib,
                          Vec3* out_Ia) noexcept;

// Exact Wilton analytical integral int_T R dS'.
Real wilton_tri_R_integral(const Vec3& r_obs,
                           const Vec3& v0, const Vec3& v1, const Vec3& v2,
                           Vec3 n_hat) noexcept;

// Exact Wilton analytical surface gradient integral int_T grad_S'(1 / R) dS'.
Vec3 wilton_tri_grad_inv_R(const Vec3& r_obs,
                           const Vec3& v0, const Vec3& v1, const Vec3& v2,
                           Vec3 n_hat) noexcept;

// Exact thin-wire analytical integrals along a straight segment of length L, radius a:
//   I0 = int_0^L (1 / R) dxi,   I1 = int_0^L (xi / R) dxi
void wire_line_integrals(const Vec3& r_obs,
                         const Vec3& r0, const Vec3& t_hat,
                         Real length, Real radius,
                         Real* out_I0,
                         Real* out_I1) noexcept;

// Exact junction-ray analytical moments j0, j1, j2 for attachment ring self-singularity.
void junc_ray_integrals_012(const Vec3& ra, const Vec3& vj, const Vec3& qv,
                            Real a_eff, Real* out_j0, Real* out_j1,
                            Real* out_j2) noexcept;

// Cancellation-free smooth remainder of exp(-j*k*R)/R - 1/R.
inline Complex green_smooth(Real R, Real k) noexcept {
    const Real kr = k * R;
    if (kr < EM_R(1e-4)) {
        const Real k2 = k * k;
        const Real re = EM_R(-0.5) * k2 * R;
        const Real im = -k + (EM_R(1.0) / EM_R(6.0)) * k2 * k * R * R;
        return Complex{re, im};
    }
    const Real s_half = std::sin(EM_R(0.5) * kr);
    const Real re = (EM_R(-2.0) * s_half * s_half) / R;
    const Real im = -std::sin(kr) / R;
    return Complex{re, im};
}

// Cancellation-free smooth remainder of (exp(-kappa * R) - 1) / R.
Real yukawa_smooth(Real R, Real kappa) noexcept;

}  // namespace fd_em
