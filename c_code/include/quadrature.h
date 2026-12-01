#ifndef EM_QUADRATURE_H
#define EM_QUADRATURE_H

#include "em_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n;
    em_real_t *l0;
    em_real_t *l1;
    em_real_t *l2;
    em_real_t *w;
} em_tri_quad_t;

typedef struct {
    int n;
    em_real_t *x;
    em_real_t *w;
} em_line_quad_t;

int em_tri_quad_create(int requested_pts, em_tri_quad_t *out);
void em_tri_quad_free(em_tri_quad_t *q);

int em_line_quad_create(int n, em_line_quad_t *out);
void em_line_quad_free(em_line_quad_t *q);

static inline vec3_t em_tri_bary_point(vec3_t v0, vec3_t v1, vec3_t v2,
                                       em_real_t l0, em_real_t l1, em_real_t l2) {
    return vec3_make(l0 * v0.x + l1 * v1.x + l2 * v2.x,
                     l0 * v0.y + l1 * v1.y + l2 * v2.y,
                     l0 * v0.z + l1 * v1.z + l2 * v2.z);
}

#ifdef __cplusplus
}
#endif

#endif /* EM_QUADRATURE_H */
