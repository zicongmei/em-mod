#include "basis.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int tri_inc_push(em_tri_inc_t *inc, int basis_idx, int8_t sign) {
    if (inc->count == inc->cap) {
        int ncap = (inc->cap == 0) ? 4 : inc->cap * 2;
        int *nb = (int *)realloc(inc->basis_idx, (size_t)ncap * sizeof(int));
        int8_t *ns =
            (int8_t *)realloc(inc->sign, (size_t)ncap * sizeof(int8_t));
        if (!nb || !ns) {
            free(nb);
            free(ns);
            return EM_ERR_ALLOC;
        }
        inc->basis_idx = nb;
        inc->sign = ns;
        inc->cap = ncap;
    }
    inc->basis_idx[inc->count] = basis_idx;
    inc->sign[inc->count] = sign;
    inc->count++;
    return EM_OK;
}

static int seg_inc_push(em_seg_inc_t *inc, int basis_idx, int8_t sign) {
    if (inc->count == inc->cap) {
        int ncap = (inc->cap == 0) ? 4 : inc->cap * 2;
        int *nb = (int *)realloc(inc->basis_idx, (size_t)ncap * sizeof(int));
        int8_t *ns =
            (int8_t *)realloc(inc->sign, (size_t)ncap * sizeof(int8_t));
        if (!nb || !ns) {
            free(nb);
            free(ns);
            return EM_ERR_ALLOC;
        }
        inc->basis_idx = nb;
        inc->sign = ns;
        inc->cap = ncap;
    }
    inc->basis_idx[inc->count] = basis_idx;
    inc->sign[inc->count] = sign;
    inc->count++;
    return EM_OK;
}

typedef struct {
    int v0, v1;
    int count;
    int cap;
    int *tris;
    int *free_v;
    int occupied;
} edge_bucket_t;

static uint64_t hash_edge(int v0, int v1) {
    uint64_t key = ((uint64_t)(uint32_t)v0 << 32) | (uint64_t)(uint32_t)v1;
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return key;
}

static int edge_insert(edge_bucket_t *ht, size_t cap, int a, int b,
                       int tri_idx, int free_v) {
    int v0 = a < b ? a : b;
    int v1 = a < b ? b : a;
    size_t slot = (size_t)(hash_edge(v0, v1) & (cap - 1));
    while (ht[slot].occupied && (ht[slot].v0 != v0 || ht[slot].v1 != v1)) {
        slot = (slot + 1) & (cap - 1);
    }
    edge_bucket_t *e = &ht[slot];
    if (!e->occupied) {
        e->v0 = v0;
        e->v1 = v1;
        e->occupied = 1;
    }
    if (e->count == e->cap) {
        int ncap = (e->cap == 0) ? 2 : e->cap * 2;
        int *nt = (int *)realloc(e->tris, (size_t)ncap * sizeof(int));
        int *nf = (int *)realloc(e->free_v, (size_t)ncap * sizeof(int));
        if (!nt || !nf) {
            free(nt);
            free(nf);
            return EM_ERR_ALLOC;
        }
        e->tris = nt;
        e->free_v = nf;
        e->cap = ncap;
    }
    e->tris[e->count] = tri_idx;
    e->free_v[e->count] = free_v;
    e->count++;
    return EM_OK;
}

typedef struct {
    int count;
    int cap;
    int *items;
} int_list_t;

static int int_list_push(int_list_t *l, int v) {
    if (l->count == l->cap) {
        int ncap = (l->cap == 0) ? 4 : l->cap * 2;
        int *ni = (int *)realloc(l->items, (size_t)ncap * sizeof(int));
        if (!ni) return EM_ERR_ALLOC;
        l->items = ni;
        l->cap = ncap;
    }
    l->items[l->count++] = v;
    return EM_OK;
}

int em_basis_build(const em_geom_t *g, em_basis_set_t *out) {
    if (!g || !out) return EM_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    out->num_tris = g->num_tris;
    out->num_segs = g->num_segs;
    if (g->num_tris > 0) {
        out->tri_inc =
            (em_tri_inc_t *)calloc(g->num_tris, sizeof(em_tri_inc_t));
        if (!out->tri_inc) return EM_ERR_ALLOC;
    }
    if (g->num_segs > 0) {
        out->seg_inc =
            (em_seg_inc_t *)calloc(g->num_segs, sizeof(em_seg_inc_t));
        if (!out->seg_inc) {
            em_basis_free(out);
            return EM_ERR_ALLOC;
        }
    }

    /* 1. RWG surface bases */
    if (g->num_tris > 0) {
        size_t ht_cap = 16;
        while (ht_cap < g->num_tris * 6) ht_cap <<= 1;
        edge_bucket_t *ht =
            (edge_bucket_t *)calloc(ht_cap, sizeof(edge_bucket_t));
        if (!ht) {
            em_basis_free(out);
            return EM_ERR_ALLOC;
        }

        for (size_t t = 0; t < g->num_tris; ++t) {
            int v0 = g->tris[t][0], v1 = g->tris[t][1], v2 = g->tris[t][2];
            if (edge_insert(ht, ht_cap, v0, v1, (int)t, v2) != EM_OK ||
                edge_insert(ht, ht_cap, v1, v2, (int)t, v0) != EM_OK ||
                edge_insert(ht, ht_cap, v2, v0, (int)t, v1) != EM_OK) {
                for (size_t s = 0; s < ht_cap; ++s) {
                    free(ht[s].tris);
                    free(ht[s].free_v);
                }
                free(ht);
                em_basis_free(out);
                return EM_ERR_ALLOC;
            }
        }

        size_t rwg_count = 0;
        for (size_t s = 0; s < ht_cap; ++s) {
            if (ht[s].occupied && ht[s].count >= 2) {
                rwg_count += (size_t)(ht[s].count - 1);
            }
        }

        if (rwg_count > 0) {
            out->rwg =
                (em_rwg_basis_t *)calloc(rwg_count, sizeof(em_rwg_basis_t));
            if (!out->rwg) {
                for (size_t s = 0; s < ht_cap; ++s) {
                    free(ht[s].tris);
                    free(ht[s].free_v);
                }
                free(ht);
                em_basis_free(out);
                return EM_ERR_ALLOC;
            }

            size_t idx = 0;
            for (size_t s = 0; s < ht_cap; ++s) {
                edge_bucket_t *e = &ht[s];
                if (!e->occupied || e->count < 2) continue;

                em_real_t len = vec3_dist(g->verts[e->v0], g->verts[e->v1]);
                vec3_t mid = vec3_scale(
                    vec3_add(g->verts[e->v0], g->verts[e->v1]), EM_R(0.5));

                int tp = e->tris[0];
                int vfp = e->free_v[0];
                em_real_t ap = g->tri_areas[tp];

                for (int k = 1; k < e->count; ++k) {
                    int tm = e->tris[k];
                    int vfm = e->free_v[k];
                    em_real_t am = g->tri_areas[tm];

                    em_rwg_basis_t *rb = &out->rwg[idx];
                    rb->tri_plus = tp;
                    rb->tri_minus = tm;
                    rb->v_edge[0] = e->v0;
                    rb->v_edge[1] = e->v1;
                    rb->v_free_plus = vfp;
                    rb->v_free_minus = vfm;
                    rb->length = len;
                    rb->coeff_plus = len / (EM_R(2.0) * ap);
                    rb->coeff_minus = len / (EM_R(2.0) * am);
                    rb->div_plus = len / ap;
                    rb->div_minus = -len / am;
                    rb->edge_mid = mid;

                    if (tri_inc_push(&out->tri_inc[tp], (int)idx, +1) != EM_OK ||
                        tri_inc_push(&out->tri_inc[tm], (int)idx, -1) != EM_OK) {
                        for (size_t j = 0; j < ht_cap; ++j) {
                            free(ht[j].tris);
                            free(ht[j].free_v);
                        }
                        free(ht);
                        em_basis_free(out);
                        return EM_ERR_ALLOC;
                    }
                    ++idx;
                }
            }
            out->num_rwg = rwg_count;
        }

        for (size_t s = 0; s < ht_cap; ++s) {
            free(ht[s].tris);
            free(ht[s].free_v);
        }
        free(ht);
    }

    /* 2. Thin-wire and connected wire-to-surface junction bases */
    if (g->num_segs > 0) {
        int_list_t *v_tris =
            (int_list_t *)calloc(g->num_verts, sizeof(int_list_t));
        int_list_t *v_segs =
            (int_list_t *)calloc(g->num_verts, sizeof(int_list_t));
        if (!v_tris || !v_segs) {
            free(v_tris);
            free(v_segs);
            em_basis_free(out);
            return EM_ERR_ALLOC;
        }

        int err = EM_OK;
        for (size_t t = 0; t < g->num_tris && err == EM_OK; ++t) {
            for (int k = 0; k < 3; ++k) {
                err = int_list_push(&v_tris[g->tris[t][k]], (int)t);
                if (err != EM_OK) break;
            }
        }
        for (size_t s = 0; s < g->num_segs && err == EM_OK; ++s) {
            err = int_list_push(&v_segs[g->segs[s].v[0]], (int)s);
            if (err == EM_OK) {
                err = int_list_push(&v_segs[g->segs[s].v[1]], (int)s);
            }
        }

        size_t wire_count = 0, junc_count = 0;
        for (size_t v = 0; v < g->num_verts && err == EM_OK; ++v) {
            if (v_segs[v].count == 0) continue;
            if (v_tris[v].count > 0) junc_count += (size_t)v_segs[v].count;
            else if (v_segs[v].count >= 2) wire_count += (size_t)(v_segs[v].count - 1);
        }

        if (err == EM_OK && wire_count > 0) {
            out->wire =
                (em_wire_basis_t *)calloc(wire_count, sizeof(em_wire_basis_t));
            if (!out->wire) err = EM_ERR_ALLOC;
        }
        if (err == EM_OK && junc_count > 0) {
            out->junc =
                (em_junc_basis_t *)calloc(junc_count, sizeof(em_junc_basis_t));
            if (!out->junc) err = EM_ERR_ALLOC;
        }

        size_t w_idx = 0, j_idx = 0;
        for (size_t v = 0; v < g->num_verts && err == EM_OK; ++v) {
            if (v_segs[v].count == 0) continue;

            if (v_tris[v].count == 0) {
                if (v_segs[v].count < 2) continue;
                int sp = v_segs[v].items[0];
                int vfp = (g->segs[sp].v[0] == (int)v) ? g->segs[sp].v[1]
                                                       : g->segs[sp].v[0];
                for (int k = 1; k < v_segs[v].count; ++k) {
                    int sm = v_segs[v].items[k];
                    int vfm = (g->segs[sm].v[0] == (int)v) ? g->segs[sm].v[1]
                                                           : g->segs[sm].v[0];
                    em_wire_basis_t *wb = &out->wire[w_idx];
                    wb->seg_plus = sp;
                    wb->seg_minus = sm;
                    wb->v_node = (int)v;
                    wb->v_free_plus = vfp;
                    wb->v_free_minus = vfm;
                    wb->len_plus = g->segs[sp].length;
                    wb->len_minus = g->segs[sm].length;
                    wb->div_plus = EM_R(1.0) / wb->len_plus;
                    wb->div_minus = EM_R(-1.0) / wb->len_minus;
                    wb->radius =
                        EM_R(0.5) * (g->segs[sp].radius + g->segs[sm].radius);
                    wb->node_pos = g->verts[v];

                    int g_idx = (int)(out->num_rwg + w_idx);
                    if (seg_inc_push(&out->seg_inc[sp], g_idx, +1) != EM_OK ||
                        seg_inc_push(&out->seg_inc[sm], g_idx, -1) != EM_OK) {
                        err = EM_ERR_ALLOC;
                        break;
                    }
                    ++w_idx;
                }
            } else {
                int ntri = v_tris[v].count;
                for (int k = 0; k < v_segs[v].count; ++k) {
                    int seg_id = v_segs[v].items[k];
                    int v_far = (g->segs[seg_id].v[0] == (int)v)
                                    ? g->segs[seg_id].v[1]
                                    : g->segs[seg_id].v[0];
                    em_junc_basis_t *jb = &out->junc[j_idx];
                    jb->v_junc = (int)v;
                    jb->seg_idx = seg_id;
                    jb->v_wire_free = v_far;
                    jb->wire_len = g->segs[seg_id].length;
                    jb->wire_div = EM_R(-1.0) / jb->wire_len;
                    jb->wire_radius = g->segs[seg_id].radius;
                    jb->junc_pos = g->verts[v];
                    jb->num_tris = ntri;
                    jb->tris = (em_junc_tri_t *)calloc((size_t)ntri,
                                                       sizeof(em_junc_tri_t));
                    if (!jb->tris) {
                        err = EM_ERR_ALLOC;
                        break;
                    }

                    em_real_t theta_sum = EM_R(0.0);
                    for (int m = 0; m < ntri; ++m) {
                        int tid = v_tris[v].items[m];
                        int tv[3] = {g->tris[tid][0], g->tris[tid][1],
                                     g->tris[tid][2]};
                        int opp0 = -1, opp1 = -1;
                        if (tv[0] == (int)v) { opp0 = tv[1]; opp1 = tv[2]; }
                        else if (tv[1] == (int)v) { opp0 = tv[2]; opp1 = tv[0]; }
                        else { opp0 = tv[0]; opp1 = tv[1]; }

                        vec3_t u1 = vec3_normalize(
                            vec3_sub(g->verts[opp0], g->verts[v]));
                        vec3_t u2 = vec3_normalize(
                            vec3_sub(g->verts[opp1], g->verts[v]));
                        em_real_t cos_th = vec3_dot(u1, u2);
                        if (cos_th > EM_R(1.0)) cos_th = EM_R(1.0);
                        if (cos_th < EM_R(-1.0)) cos_th = EM_R(-1.0);
                        em_real_t th = EM_ACOS(cos_th);

                        jb->tris[m].tri_idx = tid;
                        jb->tris[m].v_opp[0] = opp0;
                        jb->tris[m].v_opp[1] = opp1;
                        jb->tris[m].theta = th;
                        jb->tris[m].area = g->tri_areas[tid];
                        theta_sum += th;
                    }
                    jb->theta_sum = theta_sum;

                    int g_idx = (int)(out->num_rwg + wire_count + j_idx);
                    if (seg_inc_push(&out->seg_inc[seg_id], g_idx, -1) !=
                        EM_OK) {
                        err = EM_ERR_ALLOC;
                        break;
                    }
                    ++j_idx;
                }
            }
        }

        out->num_wire = w_idx;
        out->num_junc = j_idx;

        for (size_t v = 0; v < g->num_verts; ++v) {
            free(v_tris[v].items);
            free(v_segs[v].items);
        }
        free(v_tris);
        free(v_segs);

        if (err != EM_OK) {
            em_basis_free(out);
            return err;
        }
    }

    out->num_total = out->num_rwg + out->num_wire + out->num_junc;
    if (out->num_total == 0) {
        em_basis_free(out);
        return EM_ERR_GEOM;
    }
    return EM_OK;
}

void em_basis_free(em_basis_set_t *b) {
    if (!b) return;
    if (b->junc) {
        for (size_t j = 0; j < b->num_junc; ++j) free(b->junc[j].tris);
    }
    free(b->rwg);
    free(b->wire);
    free(b->junc);
    if (b->tri_inc) {
        for (size_t t = 0; t < b->num_tris; ++t) {
            free(b->tri_inc[t].basis_idx);
            free(b->tri_inc[t].sign);
        }
    }
    if (b->seg_inc) {
        for (size_t s = 0; s < b->num_segs; ++s) {
            free(b->seg_inc[s].basis_idx);
            free(b->seg_inc[s].sign);
        }
    }
    free(b->tri_inc);
    free(b->seg_inc);
    memset(b, 0, sizeof(*b));
}

em_basis_type_t em_basis_type(const em_basis_set_t *b, size_t global_idx) {
    if (global_idx < b->num_rwg) return EM_BASIS_RWG;
    if (global_idx < b->num_rwg + b->num_wire) return EM_BASIS_WIRE;
    return EM_BASIS_JUNCTION;
}

vec3_t em_basis_position(const em_basis_set_t *b, size_t global_idx) {
    if (global_idx < b->num_rwg) return b->rwg[global_idx].edge_mid;
    if (global_idx < b->num_rwg + b->num_wire) {
        return b->wire[global_idx - b->num_rwg].node_pos;
    }
    return b->junc[global_idx - b->num_rwg - b->num_wire].junc_pos;
}

int em_basis_find_nearest_wire_port(const em_basis_set_t *b, vec3_t p) {
    if (!b || (b->num_wire == 0 && b->num_junc == 0)) return -1;
    int best = -1;
    em_real_t best_d2 = EM_REAL_BIG;
    for (size_t i = b->num_rwg; i < b->num_total; ++i) {
        em_real_t d2 = vec3_dist2(em_basis_position(b, i), p);
        if (d2 < best_d2) {
            best_d2 = d2;
            best = (int)i;
        }
    }
    return best;
}

vec3_t em_seg_basis_eval(const em_geom_t *g, const em_basis_set_t *b,
                         int global_idx, int8_t sign, vec3_t pos) {
    size_t idx = (size_t)global_idx;
    if (idx < b->num_rwg + b->num_wire) {
        const em_wire_basis_t *w = &b->wire[idx - b->num_rwg];
        if (sign > 0) {
            return vec3_scale(vec3_sub(pos, g->verts[w->v_free_plus]),
                              EM_R(1.0) / w->len_plus);
        }
        return vec3_scale(vec3_sub(g->verts[w->v_free_minus], pos),
                          EM_R(1.0) / w->len_minus);
    }
    const em_junc_basis_t *jb = &b->junc[idx - b->num_rwg - b->num_wire];
    return vec3_scale(vec3_sub(g->verts[jb->v_wire_free], pos),
                      EM_R(1.0) / jb->wire_len);
}

em_real_t em_seg_basis_div(const em_basis_set_t *b, int global_idx,
                           int8_t sign) {
    size_t idx = (size_t)global_idx;
    if (idx < b->num_rwg + b->num_wire) {
        const em_wire_basis_t *w = &b->wire[idx - b->num_rwg];
        return (sign > 0) ? w->div_plus : w->div_minus;
    }
    const em_junc_basis_t *jb = &b->junc[idx - b->num_rwg - b->num_wire];
    return jb->wire_div;
}
