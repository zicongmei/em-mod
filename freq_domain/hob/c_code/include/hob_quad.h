#ifndef HOB_QUAD_H
#define HOB_QUAD_H

#include "hob_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HOB_MAX_ORDER 8

typedef struct {
    int n;
    em_real_t *x; /* Gauss-Legendre nodes on [-1, 1] */
    em_real_t *w; /* Gauss-Legendre weights on [-1, 1] (sum = 2) */
} hob_gl1d_t;

/* Compute n-point Gauss-Legendre rule on [-1, 1] via Newton-Raphson. */
int hob_gl1d_create(int n, hob_gl1d_t *out);
void hob_gl1d_free(hob_gl1d_t *q);

/*
 * Evaluate normalized Legendre polynomials P_hat_j(x) = sqrt((2j+1)/2) * P_j(x)
 * for j = 0 .. order-1 at x in [-1, 1].
 */
void hob_eval_legendre_norm(int order, em_real_t x, em_real_t *P_out);

/*
 * Evaluate Sarkar/Zhang Modified Legendre longitudinal basis functions and
 * their first derivatives for i = 0 .. order at x in [-1, 1]:
 *   i = 0:      f_0(x) = (1 - x) / 2,         f_0'(x) = -1/2
 *   i = 1:      f_1(x) = (1 + x) / 2,         f_1'(x) = +1/2
 *   i >= 2:     f_i(x) = (P_i(x) - P_{i-2}(x)) / sqrt(2*(2i-1))
 *               f_i'(x) = sqrt((2i-1)/2) * P_{i-1}(x)
 */
void hob_eval_mod_legendre(int order, em_real_t x,
                           em_real_t *f_out, em_real_t *df_out);

#ifdef __cplusplus
}
#endif

#endif /* HOB_QUAD_H */
