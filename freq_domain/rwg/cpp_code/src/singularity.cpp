#include "fd_em/singularity.hpp"

#include <array>
#include <cmath>

namespace fd_em {

namespace {

inline Real safe_log_ratio(Real R0_sq, Real lm, Real lp, Real Rm,
                           Real Rp) noexcept {
    if (lm >= EM_R(0.0)) {
        return std::log((Rp + lp) / (Rm + lm));
    }
    if (lp <= EM_R(0.0)) {
        return std::log((Rm - lm) / (Rp - lp));
    }
    return std::log(((Rp + lp) * (Rm - lm)) / R0_sq);
}

#if EM_USE_FLOAT
inline constexpr Real kR0TolFac = EM_R(1e-12);
inline constexpr Real kLinTolFac = EM_R(1e-6);
inline constexpr Real kWireDTolFac = EM_R(1e-13);
inline constexpr Real kYukawaXTol = EM_R(1e-2);
#else
inline constexpr Real kR0TolFac = EM_R(1e-28);
inline constexpr Real kLinTolFac = EM_R(1e-15);
inline constexpr Real kWireDTolFac = EM_R(1e-30);
inline constexpr Real kYukawaXTol = EM_R(1e-4);
#endif

}  // namespace

void wilton_tri_integrals(const Vec3& r_obs,
                          const Vec3& v0, const Vec3& v1, const Vec3& v2,
                          Vec3 n_hat,
                          Real* out_Ib,
                          Vec3* out_Ia) noexcept {
    const Vec3 e01 = v1 - v0;
    const Vec3 e02 = v2 - v0;
    const Vec3 cr = cross(e01, e02);
    if (dot(cr, n_hat) < EM_R(0.0)) {
        n_hat = -n_hat;
    }

    const std::array<Vec3, 3> verts{v0, v1, v2};
    const Real d = dot(r_obs - v0, n_hat);
    const Real ad = std::fabs(d);
    const Vec3 r_proj = r_obs - n_hat * d;

    Real Ib = EM_R(0.0);
    Vec3 Ia_par{};

    for (int e = 0; e < 3; ++e) {
        const Vec3& vm = verts[static_cast<std::size_t>(e)];
        const Vec3& vp = verts[static_cast<std::size_t>((e + 1) % 3)];
        const Vec3 edge = vp - vm;
        const Real L = edge.norm();
        if (L <= EM_R(0.0)) continue;

        const Vec3 l_hat = edge * (EM_R(1.0) / L);
        const Vec3 u_hat = cross(l_hat, n_hat);

        const Vec3 dm = vm - r_proj;
        const Vec3 dp = vp - r_proj;
        const Real P0 = dot(dm, u_hat);
        const Real lm = dot(dm, l_hat);
        const Real lp = dot(dp, l_hat);

        const Real R0_sq = P0 * P0 + d * d;
        const Real Rm = std::sqrt(R0_sq + lm * lm);
        const Real Rp = std::sqrt(R0_sq + lp * lp);

        Real f2 = EM_R(0.0);
        Real f3 = EM_R(0.0);
        const Real tol_sq = kR0TolFac * L * L;

        if (R0_sq > tol_sq) {
            f2 = safe_log_ratio(R0_sq, lm, lp, Rm, Rp);
            if (ad > kLinTolFac * L && std::fabs(P0) > kLinTolFac * L) {
                const Real t_p = std::atan2(P0 * lp, R0_sq + ad * Rp);
                const Real t_m = std::atan2(P0 * lm, R0_sq + ad * Rm);
                f3 = t_p - t_m;
            }
            Ib += P0 * f2 - ad * f3;
        }

        const Real coeff = EM_R(0.5) * (R0_sq * f2 + lp * Rp - lm * Rm);
        Ia_par = axpy(coeff, u_hat, Ia_par);
    }

    if (out_Ib) *out_Ib = Ib;
    if (out_Ia) *out_Ia = Ia_par - n_hat * (d * Ib);
}

Real wilton_tri_R_integral(const Vec3& r_obs,
                           const Vec3& v0, const Vec3& v1, const Vec3& v2,
                           Vec3 n_hat) noexcept {
    const Vec3 e01 = v1 - v0;
    const Vec3 e02 = v2 - v0;
    if (dot(cross(e01, e02), n_hat) < EM_R(0.0)) {
        n_hat = -n_hat;
    }

    const std::array<Vec3, 3> verts{v0, v1, v2};
    const Real d = dot(r_obs - v0, n_hat);
    const Real ad = std::fabs(d);
    const Vec3 r_proj = r_obs - n_hat * d;

    Real Ib = EM_R(0.0);
    Real edge_sum = EM_R(0.0);

    for (int e = 0; e < 3; ++e) {
        const Vec3& vm = verts[static_cast<std::size_t>(e)];
        const Vec3& vp = verts[static_cast<std::size_t>((e + 1) % 3)];
        const Vec3 edge = vp - vm;
        const Real L = edge.norm();
        if (L <= EM_R(0.0)) continue;

        const Vec3 l_hat = edge * (EM_R(1.0) / L);
        const Vec3 u_hat = cross(l_hat, n_hat);

        const Vec3 dm = vm - r_proj;
        const Vec3 dp = vp - r_proj;
        const Real P0 = dot(dm, u_hat);
        const Real lm = dot(dm, l_hat);
        const Real lp = dot(dp, l_hat);

        const Real R0_sq = P0 * P0 + d * d;
        const Real Rm = std::sqrt(R0_sq + lm * lm);
        const Real Rp = std::sqrt(R0_sq + lp * lp);

        Real f2 = EM_R(0.0);
        Real f3 = EM_R(0.0);
        const Real tol_sq = kR0TolFac * L * L;
        if (R0_sq > tol_sq) {
            f2 = safe_log_ratio(R0_sq, lm, lp, Rm, Rp);
            if (ad > kLinTolFac * L && std::fabs(P0) > kLinTolFac * L) {
                f3 = std::atan2(P0 * lp, R0_sq + ad * Rp) -
                     std::atan2(P0 * lm, R0_sq + ad * Rm);
            }
            Ib += P0 * f2 - ad * f3;
        }
        edge_sum += P0 * EM_R(0.5) * (R0_sq * f2 + lp * Rp - lm * Rm);
    }

    return (d * d * Ib + edge_sum) / EM_R(3.0);
}

Vec3 wilton_tri_grad_inv_R(const Vec3& r_obs,
                           const Vec3& v0, const Vec3& v1, const Vec3& v2,
                           Vec3 n_hat) noexcept {
    const Vec3 e01 = v1 - v0;
    const Vec3 e02 = v2 - v0;
    if (dot(cross(e01, e02), n_hat) < EM_R(0.0)) {
        n_hat = -n_hat;
    }

    const std::array<Vec3, 3> verts{v0, v1, v2};
    const Real d = dot(r_obs - v0, n_hat);
    const Vec3 r_proj = r_obs - n_hat * d;

    Vec3 grad_s{};
    for (int e = 0; e < 3; ++e) {
        const Vec3& vm = verts[static_cast<std::size_t>(e)];
        const Vec3& vp = verts[static_cast<std::size_t>((e + 1) % 3)];
        const Vec3 edge = vp - vm;
        const Real L = edge.norm();
        if (L <= EM_R(0.0)) continue;

        const Vec3 l_hat = edge * (EM_R(1.0) / L);
        const Vec3 u_hat = cross(l_hat, n_hat);

        const Vec3 dm = vm - r_proj;
        const Vec3 dp = vp - r_proj;
        const Real P0 = dot(dm, u_hat);
        const Real lm = dot(dm, l_hat);
        const Real lp = dot(dp, l_hat);

        const Real R0_sq = P0 * P0 + d * d;
        const Real Rm = std::sqrt(R0_sq + lm * lm);
        const Real Rp = std::sqrt(R0_sq + lp * lp);

        if (R0_sq > kR0TolFac * L * L) {
            const Real f2 = safe_log_ratio(R0_sq, lm, lp, Rm, Rp);
            grad_s = axpy(f2, u_hat, grad_s);
        }
    }
    return grad_s;
}

void wire_line_integrals(const Vec3& r_obs,
                         const Vec3& r0, const Vec3& t_hat,
                         Real length, Real radius,
                         Real* out_I0,
                         Real* out_I1) noexcept {
    const Vec3 dr = r_obs - r0;
    const Real xi_p = dot(dr, t_hat);
    Real perp_sq = dr.norm_sq() - xi_p * xi_p;
    if (perp_sq < EM_R(0.0)) perp_sq = EM_R(0.0);
    const Real d_sq = perp_sq + radius * radius;

    const Real u0 = -xi_p;
    const Real u1 = length - xi_p;
    const Real R0 = std::sqrt(u0 * u0 + d_sq);
    const Real R1 = std::sqrt(u1 * u1 + d_sq);

    Real I0 = EM_R(0.0);
    if (d_sq > kWireDTolFac * length * length) {
        I0 = safe_log_ratio(d_sq, u0, u1, R0, R1);
    } else if (u0 > EM_R(0.0) && u1 > EM_R(0.0)) {
        I0 = std::log(u1 / u0);
    } else if (u0 < EM_R(0.0) && u1 < EM_R(0.0)) {
        I0 = std::log((-u0) / (-u1));
    }

    const Real I1 = (R1 - R0) + xi_p * I0;
    if (out_I0) *out_I0 = I0;
    if (out_I1) *out_I1 = I1;
}

void junc_ray_integrals_012(const Vec3& ra, const Vec3& vj, const Vec3& qv,
                            Real a_eff, Real* out_j0, Real* out_j1,
                            Real* out_j2) noexcept {
    const Real L = qv.norm();
    const Vec3 t_hat = qv * (EM_R(1.0) / L);
    Real I0 = EM_R(0.0);
    Real I1 = EM_R(0.0);
    wire_line_integrals(ra, vj, t_hat, L, a_eff, &I0, &I1);
    const Vec3 rel = ra - vj;
    const Real xi0 = dot(rel, t_hat);
    Real d2 = rel.norm_sq() - xi0 * xi0 + a_eff * a_eff;
    if (d2 < a_eff * a_eff) d2 = a_eff * a_eff;
    const Real R0 = std::sqrt(xi0 * xi0 + d2);
    const Real R1 = std::sqrt((L - xi0) * (L - xi0) + d2);
    const Real I2 = EM_R(0.5) * (L + EM_R(3.0) * xi0) * R1 -
                    EM_R(1.5) * xi0 * R0 + (xi0 * xi0 - EM_R(0.5) * d2) * I0;
    if (out_j0) *out_j0 = I0 / L;
    if (out_j1) *out_j1 = I1 / (L * L);
    if (out_j2) *out_j2 = I2 / (L * L * L);
}

Real yukawa_smooth(Real R, Real kappa) noexcept {
    const Real x = kappa * R;
    if (x < kYukawaXTol) {
        const Real poly =
            EM_R(1.0) +
            x * (EM_R(-0.5) +
                 x * (EM_R(1.0 / 6.0) +
                      x * (EM_R(-1.0 / 24.0) + x * EM_R(1.0 / 120.0))));
        return -kappa * poly;
    }
    return std::expm1(-x) / R;
}

}  // namespace fd_em
