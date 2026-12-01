#include "excitation.h"
#include "laguerre.h"
#include "quadrature.h"
#include "singularity.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#if EM_USE_FLOAT
#define TOL_QUAD_SUM   2.0e-6
#define TOL_QUAD_MONO  5.0e-6
#define TOL_LAG_ORTHO  1.0e-4
#define TOL_LAG_SHIFT  1.0e-4
#define TOL_LAG_LIM    1.0e-5
#define TOL_WILTON     2.0e-5
#define TOL_WIRE_INT   2.0e-5
#define TOL_YUKAWA_0   1.0e-5
#else
#define TOL_QUAD_SUM   1.0e-14
#define TOL_QUAD_MONO  1.0e-13
#define TOL_LAG_ORTHO  1.0e-12
#define TOL_LAG_SHIFT  1.0e-12
#define TOL_LAG_LIM    1.0e-13
#define TOL_WILTON     1.0e-13
#define TOL_WIRE_INT   1.0e-11
#define TOL_YUKAWA_0   1.0e-15
#endif

static double factorial_d(int n) {
    double f = 1.0;
    for (int k = 2; k <= n; ++k) f *= (double)k;
    return f;
}

/* Exact integral of l0^a * l1^b * l2^c over unit-area reference triangle:
 *   2 * a! b! c! / (a + b + c + 2)!
 */
static double exact_tri_monomial(int a, int b, int c) {
    return 2.0 * factorial_d(a) * factorial_d(b) * factorial_d(c) /
           factorial_d(a + b + c + 2);
}

static void test_quadrature(void) {
    const int orders[] = {1, 3, 7, 16, 25, 36};
    const int exact_deg[] = {1, 2, 5, 7, 9, 11};

    for (size_t idx = 0; idx < sizeof(orders) / sizeof(orders[0]); ++idx) {
        em_tri_quad_t q;
        assert(em_tri_quad_create(orders[idx], &q) == EM_OK);
        double wsum = 0.0;
        for (int k = 0; k < q.n; ++k) {
            assert(q.w[k] > EM_R(0.0));
            assert(fabs((double)q.l0[k] + (double)q.l1[k] + (double)q.l2[k] -
                        1.0) < TOL_QUAD_SUM);
            wsum += (double)q.w[k];
        }
        assert(fabs(wsum - 1.0) < TOL_QUAD_SUM);

        int max_d = exact_deg[idx];
        for (int a = 0; a <= max_d; ++a) {
            for (int b = 0; b <= max_d - a; ++b) {
                int c = max_d - a - b;
                double num = 0.0;
                for (int k = 0; k < q.n; ++k) {
                    num += (double)q.w[k] * pow((double)q.l0[k], a) *
                           pow((double)q.l1[k], b) * pow((double)q.l2[k], c);
                }
                double ref = exact_tri_monomial(a, b, c);
                assert(fabs(num - ref) < TOL_QUAD_MONO);
            }
        }
        em_tri_quad_free(&q);
    }

    /* 1D Gauss-Legendre exactness up to degree 2*n - 1 */
    em_line_quad_t lq;
    assert(em_line_quad_create(10, &lq) == EM_OK);
    for (int d = 0; d <= 19; ++d) {
        double num = 0.0;
        for (int k = 0; k < lq.n; ++k) {
            num += (double)lq.w[k] * pow((double)lq.x[k], d);
        }
        assert(fabs(num - 1.0 / (double)(d + 1)) < TOL_QUAD_SUM);
    }
    em_line_quad_free(&lq);
    printf("  [PASS] Dunavant & Gauss-Jacobi/Legendre quadrature exactness\n");
}

static void test_laguerre(void) {
    /* 1. Orthogonality int_0^inf phi_i(x) phi_j(x) dx = delta_ij (i,j <= 20) */
    em_line_quad_t gl;
    assert(em_line_quad_create(16, &gl) == EM_OK);
    const int M = 20;
    const int n_panels = 60;
    const double x_max = 180.0;
    double dx = x_max / (double)n_panels;
    em_real_t phi[21];
    double gram[21][21];
    for (int i = 0; i <= M; ++i)
        for (int j = 0; j <= M; ++j) gram[i][j] = 0.0;

    for (int p = 0; p < n_panels; ++p) {
        double a = (double)p * dx;
        for (int q = 0; q < gl.n; ++q) {
            double x = a + dx * (double)gl.x[q];
            double w = dx * (double)gl.w[q];
            em_laguerre_phi_all(EM_R(x), M, phi);
            for (int i = 0; i <= M; ++i) {
                for (int j = i; j <= M; ++j) {
                    gram[i][j] += w * (double)phi[i] * (double)phi[j];
                }
            }
        }
    }
    for (int i = 0; i <= M; ++i) {
        for (int j = i; j <= M; ++j) {
            double target = (i == j) ? 1.0 : 0.0;
            assert(fabs(gram[i][j] - target) < TOL_LAG_ORTHO);
        }
    }

    /* 2. Shift integral I_{ij}(y) = phi_{i-j}(y) - phi_{i-j-1}(y) vs quadrature */
    em_real_t y = EM_R(3.7);
    em_real_t phi_y[21];
    em_laguerre_phi_all(y, M, phi_y);
    int ti = 14, tj = 6;
    double I_num = 0.0;
    for (int p = 0; p < n_panels; ++p) {
        double a = (double)y + (double)p * dx;
        for (int q = 0; q < gl.n; ++q) {
            double x = a + dx * (double)gl.x[q];
            double w = dx * (double)gl.w[q];
            em_real_t pa[21], pb[21];
            em_laguerre_phi_all(EM_R(x), ti, pa);
            em_laguerre_phi_all(EM_R(x - (double)y), tj, pb);
            I_num += w * (double)pa[ti] * (double)pb[tj];
        }
    }
    double I_exact = (double)phi_y[ti - tj] - (double)phi_y[ti - tj - 1];
    assert(fabs(I_num - I_exact) < TOL_LAG_SHIFT);

    /* 3. Non-singular R -> 0 limit & small-x accuracy of G_k(R) (Eq. B.6) */
    em_real_t s = EM_R(5.0e8);
    em_real_t G0[20], Gtiny[20], Gsmall[20];
    em_laguerre_greens_all(EM_R(0.0), s, 20, G0);
    em_laguerre_greens_all(EM_R(1e-11), s, 20, Gtiny);
    double R_small = 1.5e-3; /* x = 0.0025: tests L^{(1)} branch in float */
    em_laguerre_greens_all(EM_R(R_small), s, 20, Gsmall);
    double lim = -(double)s / (4.0 * 3.14159265358979323846 * 299792458.0);
    for (int k = 0; k < 20; ++k) {
        assert(fabs((double)G0[k] - lim) < TOL_LAG_LIM * fabs(lim));
        assert(fabs((double)Gtiny[k] - lim) / fabs(lim) < 1e-4);
    }
    /* Reference double-precision phi_k(x) - phi_{k-1}(x) / (4*pi*R_small) */
    {
        double xs = ((double)s / 299792458.0) * R_small;
        double p0 = exp(-0.5 * xs);
        double p1 = (1.0 - xs) * p0;
        double inv_4piR = 1.0 / (4.0 * 3.14159265358979323846 * R_small);
        double g_ref = (p1 - p0) * inv_4piR;
        assert(fabs((double)Gsmall[0] - g_ref) <=
               TOL_LAG_LIM * (fabs(g_ref) + fabs(lim)));
        for (int k = 2; k <= 20; ++k) {
            double dk = (double)k;
            double p2 = ((2.0 * dk - 1.0 - xs) * p1 - (dk - 1.0) * p0) / dk;
            g_ref = (p2 - p1) * inv_4piR;
            assert(fabs((double)Gsmall[k - 1] - g_ref) <=
                   (EM_USE_FLOAT ? 2e-4 : 1e-11) * (fabs(g_ref) + fabs(lim)));
            p0 = p1;
            p1 = p2;
        }
    }

    /* 4. 3-term basis derivative identities Eqs. (3.4)-(3.5) vs central FD */
    em_real_t t = EM_R(13.4e-9);
#if EM_USE_FLOAT
    em_real_t dt1 = EM_R(1.0e-11);
    em_real_t dt2 = EM_R(5.0e-11);
#else
    em_real_t dt1 = EM_R(1.0e-13);
    em_real_t dt2 = EM_R(1.0e-13);
#endif
    em_real_t p_c[8], p_p1[8], p_m1[8], p_p2[8], p_m2[8];
    em_laguerre_phi_all(s * t, 7, p_c);
    em_laguerre_phi_all(s * (t + dt1), 7, p_p1);
    em_laguerre_phi_all(s * (t - dt1), 7, p_m1);
    em_laguerre_phi_all(s * (t + dt2), 7, p_p2);
    em_laguerre_phi_all(s * (t - dt2), 7, p_m2);
    for (int j = 0; j <= 5; ++j) {
        double b_p1 = (double)p_p1[j] - 2.0 * (double)p_p1[j + 1] + (double)p_p1[j + 2];
        double b_m1 = (double)p_m1[j] - 2.0 * (double)p_m1[j + 1] + (double)p_m1[j + 2];
        double b_p2 = (double)p_p2[j] - 2.0 * (double)p_p2[j + 1] + (double)p_p2[j + 2];
        double b_m2 = (double)p_m2[j] - 2.0 * (double)p_m2[j + 1] + (double)p_m2[j + 2];
        double b_c = (double)p_c[j] - 2.0 * (double)p_c[j + 1] + (double)p_c[j + 2];
        double d1_fd = (b_p1 - b_m1) / (2.0 * (double)dt1);
        double d2_fd = (b_p2 - 2.0 * b_c + b_m2) / ((double)dt2 * (double)dt2);
        double d1_an = 0.5 * (double)s * ((double)p_c[j] - (double)p_c[j + 2]);
        double d2_an = 0.25 * (double)s * (double)s *
                       ((double)p_c[j] + 2.0 * (double)p_c[j + 1] + (double)p_c[j + 2]);
        assert(fabs(d1_fd - d1_an) / (fabs(d1_an) + 0.5 * (double)s) <
               (EM_USE_FLOAT ? 2e-3 : 1e-6));
        assert(fabs(d2_fd - d2_an) / (fabs(d2_an) + 0.25 * (double)s * (double)s) <
               (EM_USE_FLOAT ? 2e-2 : 1e-4));
    }

    /* 5. Appendix C Example 2: Gaussian mu=20ns, sigma=2ns => s_opt ~= 7.071e8 */
    em_waveform_t gw;
    em_waveform_init_gaussian(&gw, EM_R(1.0), EM_R(20e-9), EM_R(2e-9));
    em_real_t s_opt = em_waveform_optimal_s(&gw);
    assert(fabs((double)s_opt - 7.0710678e8) / 7.0710678e8 < 1e-3);

    em_line_quad_free(&gl);
    printf("  [PASS] Associated Laguerre orthogonality, I_ij, 3-term derivatives, s_opt=%.4e\n",
           (double)s_opt);
}

/* Reference double-precision Duffy integration of 1/R and (r'-r_obs)/R over triangle */
static void duffy_ref_tri(vec3_t r_obs_r, vec3_t v0_r, vec3_t v1_r, vec3_t v2_r,
                          double *out_Ib, double out_Ia[3]) {
    em_line_quad_t gl;
    assert(em_line_quad_create(64, &gl) == EM_OK);

    double ro[3] = {(double)r_obs_r.x, (double)r_obs_r.y, (double)r_obs_r.z};
    double vs[3][3] = {
        {(double)v0_r.x, (double)v0_r.y, (double)v0_r.z},
        {(double)v1_r.x, (double)v1_r.y, (double)v1_r.z},
        {(double)v2_r.x, (double)v2_r.y, (double)v2_r.z}
    };
    double e1[3] = {vs[1][0] - vs[0][0], vs[1][1] - vs[0][1], vs[1][2] - vs[0][2]};
    double e2[3] = {vs[2][0] - vs[0][0], vs[2][1] - vs[0][1], vs[2][2] - vs[0][2]};
    double nh[3] = {
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0]
    };
    double nn = sqrt(nh[0] * nh[0] + nh[1] * nh[1] + nh[2] * nh[2]);
    nh[0] /= nn; nh[1] /= nn; nh[2] /= nn;

    double d = (ro[0] - vs[0][0]) * nh[0] + (ro[1] - vs[0][1]) * nh[1] +
               (ro[2] - vs[0][2]) * nh[2];
    double rp[3] = {ro[0] - d * nh[0], ro[1] - d * nh[1], ro[2] - d * nh[2]};

    double Ib = 0.0;
    double Ia[3] = {0.0, 0.0, 0.0};

    for (int e = 0; e < 3; ++e) {
        const double *va = vs[e];
        const double *vb = vs[(e + 1) % 3];
        double d1[3] = {va[0] - rp[0], va[1] - rp[1], va[2] - rp[2]};
        double d2[3] = {vb[0] - rp[0], vb[1] - rp[1], vb[2] - rp[2]};
        double cr[3] = {
            d1[1] * d2[2] - d1[2] * d2[1],
            d1[2] * d2[0] - d1[0] * d2[2],
            d1[0] * d2[1] - d1[1] * d2[0]
        };
        double signed_2A = cr[0] * nh[0] + cr[1] * nh[1] + cr[2] * nh[2];
        if (fabs(signed_2A) < 1e-18) continue;

        for (int it = 0; it < gl.n; ++it) {
            double tv = (double)gl.x[it];
            double wt = (double)gl.w[it];
            double qv[3] = {
                (1.0 - tv) * d1[0] + tv * d2[0],
                (1.0 - tv) * d1[1] + tv * d2[1],
                (1.0 - tv) * d1[2] + tv * d2[2]
            };
            for (int is = 0; is < gl.n; ++is) {
                double sv = (double)gl.x[is];
                double ws = (double)gl.w[is];
                double diff[3] = {
                    rp[0] + sv * qv[0] - ro[0],
                    rp[1] + sv * qv[1] - ro[1],
                    rp[2] + sv * qv[2] - ro[2]
                };
                double R = sqrt(diff[0] * diff[0] + diff[1] * diff[1] +
                                diff[2] * diff[2]);
                double jac = signed_2A * sv * ws * wt;
                Ib += jac / R;
                Ia[0] += (jac / R) * diff[0];
                Ia[1] += (jac / R) * diff[1];
                Ia[2] += (jac / R) * diff[2];
            }
        }
    }

    em_line_quad_free(&gl);
    *out_Ib = Ib;
    out_Ia[0] = Ia[0];
    out_Ia[1] = Ia[1];
    out_Ia[2] = Ia[2];
}

static void test_singularity(void) {
    vec3_t v0 = vec3_make(EM_R(0.1), EM_R(-0.05), EM_R(0.02));
    vec3_t v1 = vec3_make(EM_R(0.42), EM_R(0.03), EM_R(0.07));
    vec3_t v2 = vec3_make(EM_R(0.18), EM_R(0.35), EM_R(-0.04));
    vec3_t n_hat = vec3_normalize(vec3_cross(vec3_sub(v1, v0), vec3_sub(v2, v0)));

    /* 5 geometric test points: interior, on edge, on vertex, exterior coplanar, close off-plane */
    vec3_t pts[5];
    pts[0] = em_tri_bary_point(v0, v1, v2, EM_R(0.31), EM_R(0.42), EM_R(0.27));
    pts[1] = vec3_scale(vec3_add(v0, v1), EM_R(0.5));
    pts[2] = v2;
    pts[3] = vec3_add(v0, vec3_scale(vec3_sub(v1, v2), EM_R(0.8)));
    pts[4] = vec3_axpy(EM_R(0.015), n_hat,
                       em_tri_bary_point(v0, v1, v2, EM_R(0.2), EM_R(0.5),
                                         EM_R(0.3)));

    for (int k = 0; k < 5; ++k) {
        em_real_t Ib_w = EM_R(0.0);
        vec3_t Ia_w = vec3_zero();
        double Ib_ref = 0.0, Ia_ref[3] = {0.0, 0.0, 0.0};
        em_wilton_tri_integrals(pts[k], v0, v1, v2, n_hat, &Ib_w, &Ia_w);
        duffy_ref_tri(pts[k], v0, v1, v2, &Ib_ref, Ia_ref);
        double err_b = fabs((double)Ib_w - Ib_ref) / fabs(Ib_ref);
        double dx = (double)Ia_w.x - Ia_ref[0];
        double dy = (double)Ia_w.y - Ia_ref[1];
        double dz = (double)Ia_w.z - Ia_ref[2];
        double ia_norm = sqrt(Ia_ref[0] * Ia_ref[0] + Ia_ref[1] * Ia_ref[1] +
                              Ia_ref[2] * Ia_ref[2]);
        double err_a = sqrt(dx * dx + dy * dy + dz * dz) / (ia_norm + 1e-12);
        assert(err_b < TOL_WILTON);
        assert(err_a < TOL_WILTON);
    }

    /* Thin-wire analytical integrals vs composite 1D Gauss-Legendre in double */
    vec3_t r0 = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(0.0));
    vec3_t t_hat = vec3_normalize(vec3_make(EM_R(0.3), EM_R(-0.4), EM_R(0.86)));
    em_real_t L = EM_R(0.1);
    em_real_t a = EM_R(1e-4); /* Very thin wire: a / L = 1e-3 */

    em_line_quad_t gl;
    assert(em_line_quad_create(16, &gl) == EM_OK);
    vec3_t w_obs[3] = {
        vec3_axpy(EM_R(0.037), t_hat, r0),
        vec3_axpy(EM_R(-0.02), t_hat, r0),
        vec3_add(vec3_axpy(EM_R(0.05), t_hat, r0),
                 vec3_make(EM_R(0.004), EM_R(0.003), EM_R(0.0)))
    };
    for (int k = 0; k < 3; ++k) {
        em_real_t I0_an = EM_R(0.0), I1_an = EM_R(0.0);
        em_wire_line_integrals(w_obs[k], r0, t_hat, L, a, &I0_an, &I1_an);
        double I0_num = 0.0, I1_num = 0.0;
        int np = 1024;
        double Ld = (double)L, ad = (double)a;
        double dxi = Ld / (double)np;
        for (int p = 0; p < np; ++p) {
            double x0 = (double)p * dxi;
            for (int q = 0; q < gl.n; ++q) {
                double xi = x0 + dxi * (double)gl.x[q];
                double rx = (double)r0.x + xi * (double)t_hat.x - (double)w_obs[k].x;
                double ry = (double)r0.y + xi * (double)t_hat.y - (double)w_obs[k].y;
                double rz = (double)r0.z + xi * (double)t_hat.z - (double)w_obs[k].z;
                double R = sqrt(rx * rx + ry * ry + rz * rz + ad * ad);
                double wt = dxi * (double)gl.w[q];
                I0_num += wt / R;
                I1_num += wt * xi / R;
            }
        }
        assert(fabs((double)I0_an - I0_num) / fabs(I0_num) < TOL_WIRE_INT);
        assert(fabs((double)I1_an - I1_num) / (fabs(I1_num) + 1e-12) <
               TOL_WIRE_INT);
    }

    /* Smooth Yukawa continuity across small-x threshold */
    em_real_t kappa = EM_R(2.5);
    assert(fabs((double)em_yukawa_smooth(EM_R(0.0), kappa) + (double)kappa) <
           TOL_YUKAWA_0);
#if EM_USE_FLOAT
    em_real_t r_lo = EM_R(0.999e-2) / kappa;
    em_real_t r_hi = EM_R(1.001e-2) / kappa;
    assert(fabs((double)em_yukawa_smooth(r_lo, kappa) -
                (double)em_yukawa_smooth(r_hi, kappa)) < 1e-4);
#else
    em_real_t r_lo = EM_R(0.9999e-4) / kappa;
    em_real_t r_hi = EM_R(1.0001e-4) / kappa;
    assert(fabs((double)em_yukawa_smooth(r_lo, kappa) -
                (double)em_yukawa_smooth(r_hi, kappa)) < 1e-7);
#endif

    em_line_quad_free(&gl);
    printf("  [PASS] Wilton 1/R triangle integrals & analytical thin-wire integrals\n");
}

int main(void) {
    printf("Running test_math (precision=%s, sizeof=%zu)...\n",
           EM_REAL_NAME, sizeof(em_real_t));
    test_quadrature();
    test_laguerre();
    test_singularity();
    printf("All test_math checks passed!\n");
    return 0;
}
