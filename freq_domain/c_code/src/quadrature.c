#include "quadrature.h"

#include <math.h>
#include <stdlib.h>

/*
 * Generate 1D Gauss-Legendre & Gauss-Jacobi(1,0) nodes/weights internally in
 * double precision once at setup, then cast to em_real_t so float builds also
 * receive maximally accurate quadrature rules.
 */
static int gauss_legendre_m11(int n, double *x, double *w) {
    if (n <= 0 || !x || !w) return EM_ERR_INVALID_ARG;
    const double pi = 3.141592653589793238462643383279502884;
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = cos(pi * ((double)i + 0.75) / ((double)n + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 64; ++iter) {
            double p1 = 1.0, p2 = 0.0;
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
            if (fabs(dz) <= 1e-15 * (1.0 + fabs(z))) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    return EM_OK;
}

static int gauss_jacobi_10_m11(int n, double *x, double *w) {
    if (n <= 0 || !x || !w) return EM_ERR_INVALID_ARG;
    const double pi = 3.141592653589793238462643383279502884;
    for (int i = 0; i < n; ++i) {
        double theta = pi * (4.0 * (double)i + 5.0) / (4.0 * (double)n + 4.0);
        double z = cos(theta);
        double pp = 0.0;

        for (int iter = 0; iter < 100; ++iter) {
            double p0 = 1.0, p1 = 0.5 * (1.0 + 3.0 * z);
            double pk = (n == 1) ? p1 : p0, pkm1 = p0;
            if (n > 1) {
                for (int k = 2; k <= n; ++k) {
                    double dk = (double)k;
                    double a = (2.0 * dk - 1.0) * (2.0 * dk + 1.0) * z + 1.0;
                    double b = (dk - 1.0) * (2.0 * dk + 1.0);
                    double c = (dk + 1.0) * (2.0 * dk - 1.0);
                    double p2 = (a * p1 - b * p0) / c;
                    p0 = p1;
                    p1 = p2;
                }
                pk = p1;
                pkm1 = p0;
            }
            double dn = (double)n;
            pp = (dn * (1.0 - (2.0 * dn + 1.0) * z) * pk +
                  2.0 * dn * (dn + 1.0) * pkm1) /
                 ((2.0 * dn + 1.0) * (1.0 - z * z));
            double sum_inv = 0.0;
            for (int j = 0; j < i; ++j) sum_inv += 1.0 / (z - x[j]);
            double dz = pk / (pp - pk * sum_inv);
            z -= dz;
            if (fabs(dz) <= 1e-15 * (1.0 + fabs(z))) break;
        }
        {
            double p0 = 1.0, p1 = 0.5 * (1.0 + 3.0 * z);
            double pk = (n == 1) ? p1 : p0, pkm1 = p0;
            if (n > 1) {
                for (int k = 2; k <= n; ++k) {
                    double dk = (double)k;
                    double a = (2.0 * dk - 1.0) * (2.0 * dk + 1.0) * z + 1.0;
                    double b = (dk - 1.0) * (2.0 * dk + 1.0);
                    double c = (dk + 1.0) * (2.0 * dk - 1.0);
                    double p2 = (a * p1 - b * p0) / c;
                    p0 = p1;
                    p1 = p2;
                }
                pk = p1;
                pkm1 = p0;
            }
            double dn = (double)n;
            pp = (dn * (1.0 - (2.0 * dn + 1.0) * z) * pk +
                  2.0 * dn * (dn + 1.0) * pkm1) /
                 ((2.0 * dn + 1.0) * (1.0 - z * z));
        }
        x[i] = z;
        w[i] = 4.0 / ((1.0 - z * z) * pp * pp);
    }
    return EM_OK;
}

int em_line_quad_create(int n, em_line_quad_t *out) {
    if (n <= 0 || !out) return EM_ERR_INVALID_ARG;
    double *xd = (double *)malloc((size_t)n * sizeof(double));
    double *wd = (double *)malloc((size_t)n * sizeof(double));
    out->x = (em_real_t *)malloc((size_t)n * sizeof(em_real_t));
    out->w = (em_real_t *)malloc((size_t)n * sizeof(em_real_t));
    out->n = n;
    if (!xd || !wd || !out->x || !out->w) {
        free(xd); free(wd);
        em_line_quad_free(out);
        return EM_ERR_ALLOC;
    }
    int rc = gauss_legendre_m11(n, xd, wd);
    if (rc == EM_OK) {
        for (int i = 0; i < n; ++i) {
            out->x[i] = EM_R(0.5 * (xd[i] + 1.0));
            out->w[i] = EM_R(0.5 * wd[i]);
        }
    } else {
        em_line_quad_free(out);
    }
    free(xd);
    free(wd);
    return rc;
}

void em_line_quad_free(em_line_quad_t *q) {
    if (!q) return;
    free(q->x);
    free(q->w);
    q->x = q->w = NULL;
    q->n = 0;
}

static int alloc_tri_quad(int n, em_tri_quad_t *out) {
    out->n = n;
    out->l0 = (em_real_t *)malloc((size_t)n * sizeof(em_real_t));
    out->l1 = (em_real_t *)malloc((size_t)n * sizeof(em_real_t));
    out->l2 = (em_real_t *)malloc((size_t)n * sizeof(em_real_t));
    out->w = (em_real_t *)malloc((size_t)n * sizeof(em_real_t));
    if (!out->l0 || !out->l1 || !out->l2 || !out->w) {
        em_tri_quad_free(out);
        return EM_ERR_ALLOC;
    }
    return EM_OK;
}

int em_tri_quad_create(int requested_pts, em_tri_quad_t *out) {
    if (requested_pts <= 0 || !out) return EM_ERR_INVALID_ARG;
    out->l0 = out->l1 = out->l2 = out->w = NULL;
    out->n = 0;

    if (requested_pts == 1) {
        if (alloc_tri_quad(1, out) != EM_OK) return EM_ERR_ALLOC;
        out->l0[0] = EM_R(1.0 / 3.0);
        out->l1[0] = EM_R(1.0 / 3.0);
        out->l2[0] = EM_R(1.0 / 3.0);
        out->w[0] = EM_R(1.0);
        return EM_OK;
    }

    if (requested_pts <= 3) {
        if (alloc_tri_quad(3, out) != EM_OK) return EM_ERR_ALLOC;
        const em_real_t a = EM_R(2.0 / 3.0);
        const em_real_t b = EM_R(1.0 / 6.0);
        const em_real_t w = EM_R(1.0 / 3.0);
        out->l0[0] = a; out->l1[0] = b; out->l2[0] = b; out->w[0] = w;
        out->l0[1] = b; out->l1[1] = a; out->l2[1] = b; out->w[1] = w;
        out->l0[2] = b; out->l1[2] = b; out->l2[2] = a; out->w[2] = w;
        return EM_OK;
    }

    if (requested_pts == 7) {
        if (alloc_tri_quad(7, out) != EM_OK) return EM_ERR_ALLOC;
        const double s15 = sqrt(15.0);
        const em_real_t a1 = EM_R((6.0 - s15) / 21.0);
        const em_real_t b1 = EM_R((9.0 + 2.0 * s15) / 21.0);
        const em_real_t w1 = EM_R((155.0 - s15) / 1200.0);
        const em_real_t a2 = EM_R((6.0 + s15) / 21.0);
        const em_real_t b2 = EM_R((9.0 - 2.0 * s15) / 21.0);
        const em_real_t w2 = EM_R((155.0 + s15) / 1200.0);

        out->l0[0] = EM_R(1.0 / 3.0);
        out->l1[0] = EM_R(1.0 / 3.0);
        out->l2[0] = EM_R(1.0 / 3.0);
        out->w[0] = EM_R(9.0 / 40.0);

        out->l0[1] = b1; out->l1[1] = a1; out->l2[1] = a1; out->w[1] = w1;
        out->l0[2] = a1; out->l1[2] = b1; out->l2[2] = a1; out->w[2] = w1;
        out->l0[3] = a1; out->l1[3] = a1; out->l2[3] = b1; out->w[3] = w1;

        out->l0[4] = b2; out->l1[4] = a2; out->l2[4] = a2; out->w[4] = w2;
        out->l0[5] = a2; out->l1[5] = b2; out->l2[5] = a2; out->w[5] = w2;
        out->l0[6] = a2; out->l1[6] = a2; out->l2[6] = b2; out->w[6] = w2;
        return EM_OK;
    }

    int m = (int)ceil(sqrt((double)requested_pts));
    if (m < 2) m = 2;
    int n = m * m;

    double *uj = (double *)malloc((size_t)m * sizeof(double));
    double *wj = (double *)malloc((size_t)m * sizeof(double));
    double *vl = (double *)malloc((size_t)m * sizeof(double));
    double *wl = (double *)malloc((size_t)m * sizeof(double));
    if (!uj || !wj || !vl || !wl) {
        free(uj); free(wj); free(vl); free(wl);
        return EM_ERR_ALLOC;
    }

    int rc = gauss_jacobi_10_m11(m, uj, wj);
    if (rc == EM_OK) rc = gauss_legendre_m11(m, vl, wl);
    if (rc == EM_OK) rc = alloc_tri_quad(n, out);
    if (rc != EM_OK) {
        free(uj); free(wj); free(vl); free(wl);
        em_tri_quad_free(out);
        return rc;
    }

    int idx = 0;
    for (int i = 0; i < m; ++i) {
        double s = 0.5 * (1.0 + uj[i]);
        double oms = 1.0 - s;
        for (int j = 0; j < m; ++j) {
            double t = 0.5 * (1.0 + vl[j]);
            out->l0[idx] = EM_R(s);
            out->l1[idx] = EM_R(oms * t);
            out->l2[idx] = EM_R(oms * (1.0 - t));
            out->w[idx] = EM_R(0.25 * wj[i] * wl[j]);
            ++idx;
        }
    }

    free(uj);
    free(wj);
    free(vl);
    free(wl);
    return EM_OK;
}

void em_tri_quad_free(em_tri_quad_t *q) {
    if (!q) return;
    free(q->l0);
    free(q->l1);
    free(q->l2);
    free(q->w);
    q->l0 = q->l1 = q->l2 = q->w = NULL;
    q->n = 0;
}
