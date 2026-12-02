#include "singularity.h"

#include <math.h>

static em_real_t safe_log_ratio(em_real_t R0_sq, em_real_t lm, em_real_t lp,
                                em_real_t Rm, em_real_t Rp) {
    if (lm >= EM_R(0.0)) {
        return EM_LOG((Rp + lp) / (Rm + lm));
    }
    if (lp <= EM_R(0.0)) {
        return EM_LOG((Rm - lm) / (Rp - lp));
    }
    return EM_LOG(((Rp + lp) * (Rm - lm)) / R0_sq);
}

void em_wilton_tri_integrals(vec3_t r_obs,
                             vec3_t v0, vec3_t v1, vec3_t v2,
                             vec3_t n_hat,
                             em_real_t *out_Ib,
                             vec3_t *out_Ia) {
    vec3_t e01 = vec3_sub(v1, v0);
    vec3_t e02 = vec3_sub(v2, v0);
    vec3_t cr = vec3_cross(e01, e02);
    if (vec3_dot(cr, n_hat) < EM_R(0.0)) {
        n_hat = vec3_scale(n_hat, EM_R(-1.0));
    }

    vec3_t verts[3] = {v0, v1, v2};
    em_real_t d = vec3_dot(vec3_sub(r_obs, v0), n_hat);
    em_real_t ad = EM_FABS(d);
    vec3_t r_proj = vec3_sub(r_obs, vec3_scale(n_hat, d));

    em_real_t Ib = EM_R(0.0);
    vec3_t Ia_par = vec3_zero();

#if EM_USE_FLOAT
    const em_real_t r0_tol_fac = EM_R(1e-12);
    const em_real_t lin_tol_fac = EM_R(1e-6);
#else
    const em_real_t r0_tol_fac = EM_R(1e-28);
    const em_real_t lin_tol_fac = EM_R(1e-15);
#endif

    for (int e = 0; e < 3; ++e) {
        vec3_t vm = verts[e];
        vec3_t vp = verts[(e + 1) % 3];
        vec3_t edge = vec3_sub(vp, vm);
        em_real_t L = vec3_norm(edge);
        if (L <= EM_R(0.0)) continue;

        vec3_t l_hat = vec3_scale(edge, EM_R(1.0) / L);
        vec3_t u_hat = vec3_cross(l_hat, n_hat);

        vec3_t dm = vec3_sub(vm, r_proj);
        vec3_t dp = vec3_sub(vp, r_proj);
        em_real_t P0 = vec3_dot(dm, u_hat);
        em_real_t lm = vec3_dot(dm, l_hat);
        em_real_t lp = vec3_dot(dp, l_hat);

        em_real_t R0_sq = P0 * P0 + d * d;
        em_real_t Rm = EM_SQRT(R0_sq + lm * lm);
        em_real_t Rp = EM_SQRT(R0_sq + lp * lp);

        em_real_t f2 = EM_R(0.0);
        em_real_t f3 = EM_R(0.0);
        em_real_t tol_sq = r0_tol_fac * L * L;

        if (R0_sq > tol_sq) {
            f2 = safe_log_ratio(R0_sq, lm, lp, Rm, Rp);
            if (ad > lin_tol_fac * L && EM_FABS(P0) > lin_tol_fac * L) {
                em_real_t t_p = EM_ATAN2(P0 * lp, R0_sq + ad * Rp);
                em_real_t t_m = EM_ATAN2(P0 * lm, R0_sq + ad * Rm);
                f3 = t_p - t_m;
            }
            Ib += P0 * f2 - ad * f3;
        }

        em_real_t coeff = EM_R(0.5) * (R0_sq * f2 + lp * Rp - lm * Rm);
        Ia_par = vec3_axpy(coeff, u_hat, Ia_par);
    }

    if (out_Ib) *out_Ib = Ib;
    if (out_Ia) *out_Ia = vec3_sub(Ia_par, vec3_scale(n_hat, d * Ib));
}

void em_wire_line_integrals(vec3_t r_obs,
                            vec3_t r0, vec3_t t_hat,
                            em_real_t length, em_real_t radius,
                            em_real_t *out_I0,
                            em_real_t *out_I1) {
    vec3_t dr = vec3_sub(r_obs, r0);
    em_real_t xi_p = vec3_dot(dr, t_hat);
    em_real_t perp_sq = vec3_norm2(dr) - xi_p * xi_p;
    if (perp_sq < EM_R(0.0)) perp_sq = EM_R(0.0);
    em_real_t d_sq = perp_sq + radius * radius;

    em_real_t u0 = -xi_p;
    em_real_t u1 = length - xi_p;
    em_real_t R0 = EM_SQRT(u0 * u0 + d_sq);
    em_real_t R1 = EM_SQRT(u1 * u1 + d_sq);

#if EM_USE_FLOAT
    const em_real_t d_tol_fac = EM_R(1e-13);
#else
    const em_real_t d_tol_fac = EM_R(1e-30);
#endif

    em_real_t I0 = EM_R(0.0);
    if (d_sq > d_tol_fac * length * length) {
        I0 = safe_log_ratio(d_sq, u0, u1, R0, R1);
    } else if (u0 > EM_R(0.0) && u1 > EM_R(0.0)) {
        I0 = EM_LOG(u1 / u0);
    } else if (u0 < EM_R(0.0) && u1 < EM_R(0.0)) {
        I0 = EM_LOG((-u0) / (-u1));
    }

    em_real_t I1 = (R1 - R0) + xi_p * I0;
    if (out_I0) *out_I0 = I0;
    if (out_I1) *out_I1 = I1;
}

em_real_t em_yukawa_smooth(em_real_t R, em_real_t kappa) {
    em_real_t x = kappa * R;
#if EM_USE_FLOAT
    const em_real_t x_tol = EM_R(1e-2);
#else
    const em_real_t x_tol = EM_R(1e-4);
#endif
    if (x < x_tol) {
        em_real_t poly =
            EM_R(1.0) +
            x * (EM_R(-0.5) +
                 x * (EM_R(1.0 / 6.0) +
                      x * (EM_R(-1.0 / 24.0) + x * EM_R(1.0 / 120.0))));
        return -kappa * poly;
    }
    return EM_EXPM1(-x) / R;
}
