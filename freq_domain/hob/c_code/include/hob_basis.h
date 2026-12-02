#ifndef HOB_BASIS_H
#define HOB_BASIS_H

#include "hob_geom.h"
#include "hob_quad.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HOB_BASIS_EDGE = 0,     /* Normal-continuous edge basis shared across 2 quads */
    HOB_BASIS_INTERIOR = 1  /* Patch-local interior bubble basis (i >= 2) */
} hob_basis_kind_t;

/*
 * One local basis mode on a single quad patch q:
 *   dir == 0 (p-directed): J(p,s)*f(p,s) = sign * a_p(s) * f_tilde_{i_long}(p) * P_hat_{j_trans}(s)
 *                          J(p,s)*div f  = sign * f_tilde'_{i_long}(p) * P_hat_{j_trans}(s)
 *   dir == 1 (s-directed): J(p,s)*f(p,s) = sign * a_s(p) * P_hat_{j_trans}(p) * f_tilde_{i_long}(s)
 *                          J(p,s)*div f  = sign * P_hat_{j_trans}(p) * f_tilde'_{i_long}(s)
 *
 * Notice the surface Jacobian J(p,s) cancels identically in dS = J(p,s) dp ds!
 */
typedef struct {
    int global_idx;  /* global unknown index in [0, num_total) */
    int8_t sign;     /* +1 or -1 for edge continuity and transverse parity */
    uint8_t dir;     /* 0 = p-directed, 1 = s-directed */
    uint8_t i_long;  /* longitudinal Modified Legendre index (0..order) */
    uint8_t j_trans; /* transverse normalized Legendre index (0..order-1) */
} hob_local_mode_t;

typedef struct {
    int order_p;             /* longitudinal/transverse polynomial order along p */
    int order_s;             /* longitudinal/transverse polynomial order along s */
    int num_local;           /* number of active local modes on this quad */
    hob_local_mode_t *modes; /* [num_local] */
} hob_patch_dof_t;

typedef struct {
    hob_basis_kind_t kind;
    int quad_a;
    int quad_b; /* -1 for interior modes */
    uint8_t i_long;
    uint8_t j_trans;
    vec3_t pos; /* edge midpoint or patch centroid */
} hob_basis_meta_t;

typedef struct {
    size_t num_quads;
    size_t num_edges_interior;
    size_t num_edge_basis;
    size_t num_interior_basis;
    size_t num_total;
    int max_order;

    hob_patch_dof_t *patch_dofs; /* [num_quads] */
    hob_basis_meta_t *meta;      /* [num_total] */

    /* Adjacency: lists of quad pairs sharing >= 1 vertex for fast near/touch detection */
    uint8_t *quad_touch_flags;   /* unused if num_quads large; use CSR below */
    size_t *touch_row_ptr;       /* [num_quads + 1] */
    int *touch_col_idx;          /* sorted touching quad indices (excluding self) */
} hob_basis_set_t;

/*
 * Build divergence-conforming Modified Legendre HOBs over all bilinear quads in `g`.
 * If order_p == order_s > 0, assigns uniform order across every patch (e.g. N = 2*p^2*Q
 * on a closed manifold). Supports 1 <= order <= HOB_MAX_ORDER.
 */
int hob_basis_build(const hob_geom_t *g, int order_p, int order_s,
                    hob_basis_set_t *out);

void hob_basis_free(hob_basis_set_t *b);

/* Check if quads p and q (p != q) share at least one vertex (binary search on CSR). */
int hob_quads_touch(const hob_basis_set_t *b, size_t p, size_t q);

#ifdef __cplusplus
}
#endif

#endif /* HOB_BASIS_H */
