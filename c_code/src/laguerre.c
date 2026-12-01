#include "laguerre.h"
#include "quadrature.h"

#include <math.h>
#include <stdlib.h>

#if EM_USE_FLOAT
#define LAG_DIRECT_X_MAX   EM_R(140.0)
#define LAG_LOG_UNDERFLOW  EM_R(-85.0)
#define LAG_RESCALE_BIG    EM_R(1e25)
#define LAG_RESCALE_SMALL  EM_R(1e-25)
#define LAG_RESCALE_LOG    EM_R(57.56462732485114) /* 25 * ln(10) */
#define LAG_CUTOFF_PAD     EM_R(60.0)
#define LAG_SMALL_X_TOL    EM_R(1e-2)
#else
#define LAG_DIRECT_X_MAX   EM_R(1200.0)
#define LAG_LOG_UNDERFLOW  EM_R(-745.0)
#define LAG_RESCALE_BIG    EM_R(1e150)
#define LAG_RESCALE_SMALL  EM_R(1e-150)
#define LAG_RESCALE_LOG    EM_R(345.38776394910684) /* 150 * ln(10) */
#define LAG_CUTOFF_PAD     EM_R(140.0)
#define LAG_SMALL_X_TOL    EM_R(1e-5)
#endif

void em_laguerre_phi_all(em_real_t x, int max_deg, em_real_t *phi) {
    if (max_deg < 0 || !phi) return;
    if (x < EM_R(0.0)) {
        for (int k = 0; k <= max_deg; ++k) phi[k] = EM_R(0.0);
        return;
    }
    em_real_t cutoff = EM_R(4.0) * (em_real_t)max_deg + LAG_CUTOFF_PAD;
    if (x > cutoff) {
        for (int k = 0; k <= max_deg; ++k) phi[k] = EM_R(0.0);
        return;
    }

    if (x <= LAG_DIRECT_X_MAX) {
        em_real_t p0 = EM_EXP(EM_R(-0.5) * x);
        phi[0] = p0;
        if (max_deg == 0) return;

        em_real_t p1 = (EM_R(1.0) - x) * p0;
        phi[1] = p1;
        for (int k = 2; k <= max_deg; ++k) {
            em_real_t dk = (em_real_t)k;
            em_real_t p2 =
                ((EM_R(2.0) * dk - EM_R(1.0) - x) * p1 - (dk - EM_R(1.0)) * p0) /
                dk;
            phi[k] = p2;
            p0 = p1;
            p1 = p2;
        }
    } else {
        em_real_t log_scale = EM_R(-0.5) * x;
        em_real_t p0 = EM_R(1.0);
        em_real_t p1 = EM_R(1.0) - x;
        phi[0] = (log_scale > LAG_LOG_UNDERFLOW) ? p0 * EM_EXP(log_scale) : EM_R(0.0);
        if (max_deg == 0) return;
        phi[1] = (log_scale > LAG_LOG_UNDERFLOW) ? p1 * EM_EXP(log_scale) : EM_R(0.0);

        for (int k = 2; k <= max_deg; ++k) {
            em_real_t dk = (em_real_t)k;
            em_real_t p2 =
                ((EM_R(2.0) * dk - EM_R(1.0) - x) * p1 - (dk - EM_R(1.0)) * p0) /
                dk;
            em_real_t mag = EM_FABS(p2);
            if (mag > LAG_RESCALE_BIG) {
                p1 *= LAG_RESCALE_SMALL;
                p2 *= LAG_RESCALE_SMALL;
                log_scale += LAG_RESCALE_LOG;
            } else if (mag > EM_R(0.0) && mag < LAG_RESCALE_SMALL) {
                p1 *= LAG_RESCALE_BIG;
                p2 *= LAG_RESCALE_BIG;
                log_scale -= LAG_RESCALE_LOG;
            }
            phi[k] = (log_scale > LAG_LOG_UNDERFLOW) ? p2 * EM_EXP(log_scale)
                                                     : EM_R(0.0);
            p0 = p1;
            p1 = p2;
        }
    }
}

void em_laguerre_greens_all(em_real_t R, em_real_t s, int max_lag,
                            em_real_t *G) {
    if (max_lag <= 0 || !G) return;
    em_real_t x = (s / EM_C0) * R;
    if (x < LAG_SMALL_X_TOL) {
        /*
         * Exact cancellation-free identity for all R >= 0:
         *   (phi_k(x) - phi_{k-1}(x)) / (4*pi*R)
         *     = -(s / (4*pi*c)) * exp(-x/2) * L_{k-1}^{(1)}(x) / k
         * using r_m = exp(-x/2) * L_m^{(1)}(x):
         *   r_0 = exp(-x/2), r_1 = (2 - x) * r_0,
         *   r_m = (2 - x / m) * r_{m-1} - r_{m-2}.
         */
        em_real_t c = -s / (EM_R(4.0) * EM_PI * EM_C0);
        em_real_t r0 = EM_EXP(EM_R(-0.5) * x);
        G[0] = c * r0;
        if (max_lag == 1) return;
        em_real_t r1 = (EM_R(2.0) - x) * r0;
        G[1] = c * (EM_R(0.5) * r1);
        for (int k = 3; k <= max_lag; ++k) {
            em_real_t m = (em_real_t)(k - 1);
            em_real_t r2 = (EM_R(2.0) - x / m) * r1 - r0;
            G[k - 1] = c * (r2 / (em_real_t)k);
            r0 = r1;
            r1 = r2;
        }
        return;
    }

    em_real_t cutoff = EM_R(4.0) * (em_real_t)max_lag + LAG_CUTOFF_PAD;
    if (x > cutoff) {
        for (int k = 0; k < max_lag; ++k) G[k] = EM_R(0.0);
        return;
    }

    em_real_t inv_4piR = EM_R(1.0) / (EM_R(4.0) * EM_PI * R);
    if (x <= LAG_DIRECT_X_MAX) {
        em_real_t p0 = EM_EXP(EM_R(-0.5) * x);
        em_real_t p1 = (EM_R(1.0) - x) * p0;
        G[0] = (p1 - p0) * inv_4piR;
        for (int k = 2; k <= max_lag; ++k) {
            em_real_t dk = (em_real_t)k;
            em_real_t p2 =
                ((EM_R(2.0) * dk - EM_R(1.0) - x) * p1 - (dk - EM_R(1.0)) * p0) /
                dk;
            G[k - 1] = (p2 - p1) * inv_4piR;
            p0 = p1;
            p1 = p2;
        }
    } else {
        em_real_t *phi =
            (em_real_t *)malloc((size_t)(max_lag + 1) * sizeof(em_real_t));
        if (!phi) {
            for (int k = 0; k < max_lag; ++k) G[k] = EM_R(0.0);
            return;
        }
        em_laguerre_phi_all(x, max_lag, phi);
        for (int k = 1; k <= max_lag; ++k) {
            G[k - 1] = (phi[k] - phi[k - 1]) * inv_4piR;
        }
        free(phi);
    }
}

int em_laguerre_transform(em_waveform_fn_t fn, const void *ctx,
                          em_real_t s, int max_deg,
                          em_real_t t_min, em_real_t t_max,
                          em_real_t *coeffs) {
    if (!fn || !coeffs || s <= EM_R(0.0) || max_deg < 0) {
        return EM_ERR_INVALID_ARG;
    }
    for (int i = 0; i <= max_deg; ++i) coeffs[i] = EM_R(0.0);

    if (t_min < EM_R(0.0)) t_min = EM_R(0.0);
    if (t_max <= t_min) return EM_OK;

    const int gl_order = 16;
    em_real_t x_span = s * (t_max - t_min);
    int n_panels = (int)EM_CEIL((x_span + (em_real_t)(max_deg + 1)) / EM_R(8.0));
    if (n_panels < 8) n_panels = 8;
    if (n_panels > 512) n_panels = 512;

    em_line_quad_t gl;
    int rc = em_line_quad_create(gl_order, &gl);
    if (rc != EM_OK) return rc;

    em_real_t *phi =
        (em_real_t *)malloc((size_t)(max_deg + 1) * sizeof(em_real_t));
    if (!phi) {
        em_line_quad_free(&gl);
        return EM_ERR_ALLOC;
    }

    em_real_t dt = (t_max - t_min) / (em_real_t)n_panels;
    for (int p = 0; p < n_panels; ++p) {
        em_real_t a = t_min + (em_real_t)p * dt;
        for (int q = 0; q < gl.n; ++q) {
            em_real_t t = a + dt * gl.x[q];
            em_real_t fval = fn(t, ctx);
            if (fval == EM_R(0.0)) continue;
            em_real_t wt = (s * dt * gl.w[q]) * fval;
            em_laguerre_phi_all(s * t, max_deg, phi);
            for (int i = 0; i <= max_deg; ++i) {
                coeffs[i] += wt * phi[i];
            }
        }
    }

    free(phi);
    em_line_quad_free(&gl);
    return EM_OK;
}

em_real_t em_laguerre_optimal_s(em_waveform_fn_t fn, em_waveform_fn_t dfn,
                                const void *ctx, em_real_t t_min,
                                em_real_t t_max) {
    if (!fn || t_max <= t_min) return EM_R(1.0e9);
    if (t_min < EM_R(0.0)) t_min = EM_R(0.0);
    if (t_max <= t_min) return EM_R(1.0e9);

    const int n_panels = 64;
    const int gl_order = 16;
    em_line_quad_t gl;
    if (em_line_quad_create(gl_order, &gl) != EM_OK) return EM_R(1.0e9);

    em_real_t dt = (t_max - t_min) / (em_real_t)n_panels;
#if EM_USE_FLOAT
    em_real_t h = EM_R(1e-3) * (t_max - t_min);
#else
    em_real_t h = EM_R(1e-6) * (t_max - t_min);
#endif
    /* Accumulate energy moments in double to avoid float underflow on (ns)^2 */
    double norm2 = 0.0, num_m1 = 0.0, num_m2 = 0.0;

    for (int p = 0; p < n_panels; ++p) {
        em_real_t a = t_min + (em_real_t)p * dt;
        for (int q = 0; q < gl.n; ++q) {
            em_real_t t = a + dt * gl.x[q];
            double w = (double)dt * (double)gl.w[q];
            double fv = (double)fn(t, ctx);
            double dfv =
                dfn ? (double)dfn(t, ctx)
                    : ((double)fn(t + h, ctx) - (double)fn(t - h, ctx)) /
                          (2.0 * (double)h);
            norm2 += w * fv * fv;
            num_m1 += w * (double)t * fv * fv;
            num_m2 += w * (double)t * dfv * dfv;
        }
    }

    em_line_quad_free(&gl);

    if (!(norm2 > 0.0) || !(num_m1 > 0.0) || !(num_m2 > 0.0)) {
        return EM_R(1.0e9);
    }
    double m1 = num_m1 / norm2;
    double m2 = num_m2 / norm2;
    return EM_R(sqrt(4.0 * m2 / m1));
}
