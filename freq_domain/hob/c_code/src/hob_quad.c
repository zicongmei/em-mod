#include "hob_quad.h"

#include <math.h>
#include <stdlib.h>

int hob_gl1d_create(int n, hob_gl1d_t *out) {
    if (!out || n < 1) return HOB_ERR_INVALID_ARG;
    out->n = n;
    out->x = (em_real_t *)malloc((size_t)n * sizeof(em_real_t));
    out->w = (em_real_t *)malloc((size_t)n * sizeof(em_real_t));
    if (!out->x || !out->w) {
        free(out->x);
        free(out->w);
        out->x = out->w = NULL;
        out->n = 0;
        return HOB_ERR_ALLOC;
    }

    const double pi = 3.141592653589793238462643383279502884;
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = cos(pi * ((double)i + 0.75) / ((double)n + 0.5));
        double pp = 1.0;
        for (int iter = 0; iter < 64; ++iter) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * (double)j - 1.0) * z * p2 -
                      ((double)j - 1.0) * p3) /
                     (double)j;
            }
            pp = (double)n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1e-15) break;
        }
        double w = 2.0 / ((1.0 - z * z) * pp * pp);
        out->x[i] = EM_R(-z);
        out->x[n - 1 - i] = EM_R(z);
        out->w[i] = EM_R(w);
        out->w[n - 1 - i] = EM_R(w);
    }
    return HOB_OK;
}

void hob_gl1d_free(hob_gl1d_t *q) {
    if (!q) return;
    free(q->x);
    free(q->w);
    q->x = q->w = NULL;
    q->n = 0;
}

void hob_eval_legendre_norm(int order, em_real_t x, em_real_t *P_out) {
    if (order <= 0) return;
    double xd = (double)x;
    double raw[HOB_MAX_ORDER + 2];
    raw[0] = 1.0;
    if (order > 1) raw[1] = xd;
    for (int k = 2; k < order; ++k) {
        raw[k] = ((2.0 * (double)k - 1.0) * xd * raw[k - 1] -
                  ((double)k - 1.0) * raw[k - 2]) /
                 (double)k;
    }
    for (int j = 0; j < order; ++j) {
        double scale = sqrt(0.5 * (2.0 * (double)j + 1.0));
        P_out[j] = EM_R(scale * raw[j]);
    }
}

void hob_eval_mod_legendre(int order, em_real_t x,
                           em_real_t *f_out, em_real_t *df_out) {
    double xd = (double)x;
    double raw[HOB_MAX_ORDER + 2];
    raw[0] = 1.0;
    if (order >= 1) raw[1] = xd;
    for (int k = 2; k <= order; ++k) {
        raw[k] = ((2.0 * (double)k - 1.0) * xd * raw[k - 1] -
                  ((double)k - 1.0) * raw[k - 2]) /
                 (double)k;
    }

    /* Edge continuity modes i = 0, 1 */
    f_out[0] = EM_R(0.5 * (1.0 - xd));
    df_out[0] = EM_R(-0.5);
    if (order >= 1) {
        f_out[1] = EM_R(0.5 * (1.0 + xd));
        df_out[1] = EM_R(0.5);
    }

    /*
     * Interior bubble modes i >= 2 (vanish at x = +-1):
     *   f_i(x)  = (P_i(x) - P_{i-2}(x)) / sqrt(2 * (2i - 1))
     *   f_i'(x) = (2i - 1) * P_{i-1}(x) / sqrt(2 * (2i - 1))
     *           = sqrt((2i - 1) / 2) * P_{i-1}(x)
     */
    for (int i = 2; i <= order; ++i) {
        double twom1 = 2.0 * (double)i - 1.0;
        double inv_norm = 1.0 / sqrt(2.0 * twom1);
        f_out[i] = EM_R((raw[i] - raw[i - 2]) * inv_norm);
        df_out[i] = EM_R(sqrt(0.5 * twom1) * raw[i - 1]);
    }
}
