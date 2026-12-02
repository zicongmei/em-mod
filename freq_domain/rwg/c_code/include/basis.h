#ifndef EM_BASIS_H
#define EM_BASIS_H

#include "geom.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EM_BASIS_RWG = 0,
    EM_BASIS_WIRE = 1,
    EM_BASIS_JUNCTION = 2
} em_basis_type_t;

typedef struct {
    int tri_plus;
    int tri_minus;
    int v_edge[2];
    int v_free_plus;
    int v_free_minus;
    em_real_t length;
    em_real_t coeff_plus;
    em_real_t coeff_minus;
    em_real_t div_plus;
    em_real_t div_minus;
    vec3_t edge_mid;
} em_rwg_basis_t;

typedef struct {
    int seg_plus;
    int seg_minus;
    int v_node;
    int v_free_plus;
    int v_free_minus;
    em_real_t len_plus;
    em_real_t len_minus;
    em_real_t div_plus;
    em_real_t div_minus;
    em_real_t radius;
    vec3_t node_pos;
} em_wire_basis_t;

typedef struct {
    int tri_idx;
    int v_opp[2];
    em_real_t theta;
    em_real_t area;
} em_junc_tri_t;

typedef struct {
    int v_junc;
    int seg_idx;
    int v_wire_free;
    em_real_t wire_len;
    em_real_t wire_div;
    em_real_t wire_radius;
    em_real_t theta_sum;
    int num_tris;
    em_junc_tri_t *tris;
    vec3_t junc_pos;
} em_junc_basis_t;

typedef struct {
    int count;
    int cap;
    int *basis_idx;
    int8_t *sign;
} em_tri_inc_t;

typedef struct {
    int count;
    int cap;
    int *basis_idx;
    int8_t *sign;
} em_seg_inc_t;

typedef struct {
    size_t num_rwg;
    size_t num_wire;
    size_t num_junc;
    size_t num_total;

    em_rwg_basis_t *rwg;
    em_wire_basis_t *wire;
    em_junc_basis_t *junc;

    size_t num_tris;
    size_t num_segs;
    em_tri_inc_t *tri_inc;
    em_seg_inc_t *seg_inc;
} em_basis_set_t;

int em_basis_build(const em_geom_t *g, em_basis_set_t *out);
void em_basis_free(em_basis_set_t *b);

em_basis_type_t em_basis_type(const em_basis_set_t *b, size_t global_idx);
vec3_t em_basis_position(const em_basis_set_t *b, size_t global_idx);
int em_basis_find_nearest_wire_port(const em_basis_set_t *b, vec3_t p);

static inline vec3_t em_rwg_eval(const em_geom_t *g, const em_rwg_basis_t *r,
                                 int8_t sign, vec3_t pos) {
    if (sign > 0) {
        return vec3_scale(vec3_sub(pos, g->verts[r->v_free_plus]),
                          r->coeff_plus);
    }
    return vec3_scale(vec3_sub(g->verts[r->v_free_minus], pos), r->coeff_minus);
}

vec3_t em_seg_basis_eval(const em_geom_t *g, const em_basis_set_t *b,
                         int global_idx, int8_t sign, vec3_t pos);

em_real_t em_seg_basis_div(const em_basis_set_t *b, int global_idx, int8_t sign);

#ifdef __cplusplus
}
#endif

#endif /* EM_BASIS_H */
