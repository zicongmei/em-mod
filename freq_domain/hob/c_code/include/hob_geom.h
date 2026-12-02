#ifndef HOB_GEOM_H
#define HOB_GEOM_H

#include "hob_types.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Bilinear quadrilateral patch parameterized on (p, s) in [-1, 1] x [-1, 1]:
 *   v[0] -> (-1, -1), v[1] -> (+1, -1), v[2] -> (+1, +1), v[3] -> (-1, +1)
 *   r(p, s) = rc + rp*p + rs*s + rps*p*s
 *   a_p(s)  = rp + rps*s
 *   a_s(p)  = rs + rps*p
 */
typedef struct {
    int v[4];
    vec3_t rc;
    vec3_t rp;
    vec3_t rs;
    vec3_t rps;
    vec3_t centroid;
    em_real_t area;
    em_real_t h_max;      /* max edge / diagonal characteristic length */
    em_real_t edge_len[4];/* lengths of edges 0..3 */
} hob_quad_patch_t;

typedef struct {
    size_t num_verts;
    vec3_t *verts;

    size_t num_quads;
    hob_quad_patch_t *quads;

    em_real_t total_area;
    em_real_t max_edge;
    em_real_t avg_edge;
} hob_geom_t;

static inline vec3_t hob_patch_pos(const hob_quad_patch_t *q,
                                   em_real_t p, em_real_t s) {
    return vec3_make(
        q->rc.x + q->rp.x * p + q->rs.x * s + q->rps.x * p * s,
        q->rc.y + q->rp.y * p + q->rs.y * s + q->rps.y * p * s,
        q->rc.z + q->rp.z * p + q->rs.z * s + q->rps.z * p * s);
}

static inline vec3_t hob_patch_ap(const hob_quad_patch_t *q, em_real_t s) {
    return vec3_axpy(s, q->rps, q->rp);
}

static inline vec3_t hob_patch_as(const hob_quad_patch_t *q, em_real_t p) {
    return vec3_axpy(p, q->rps, q->rs);
}

/* Load all-quadrilateral Gmsh MSH v2.2 or v4.1 ASCII mesh (elemType = 3). */
int hob_geom_load(const char *msh_path, em_real_t weld_tol, hob_geom_t *out);

/* Build geometry directly from vertex & quad arrays (useful for unit tests). */
int hob_geom_build(size_t num_verts, const vec3_t *verts,
                   size_t num_quads, const int (*quad_verts)[4],
                   em_real_t weld_tol, hob_geom_t *out);

void hob_geom_free(hob_geom_t *g);

#ifdef __cplusplus
}
#endif

#endif /* HOB_GEOM_H */
