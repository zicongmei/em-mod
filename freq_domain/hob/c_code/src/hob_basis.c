#include "hob_basis.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    int v_lo;
    int v_hi;
    int quad_idx;
    uint8_t local_edge; /* 0..3 */
    uint8_t dir;        /* 0 = p-directed, 1 = s-directed */
    uint8_t mode_i;     /* 0 (at -1) or 1 (at +1) */
    int8_t s_out;       /* +1 or -1 outward flux sign of raw mode */
    int8_t aligned;     /* +1 if local transverse (-1->+1) == (v_lo->v_hi), else -1 */
    int trans_order;
} edge_rec_t;

static int cmp_edge_rec(const void *a, const void *b) {
    const edge_rec_t *ea = (const edge_rec_t *)a;
    const edge_rec_t *eb = (const edge_rec_t *)b;
    if (ea->v_lo != eb->v_lo) return (ea->v_lo < eb->v_lo) ? -1 : 1;
    if (ea->v_hi != eb->v_hi) return (ea->v_hi < eb->v_hi) ? -1 : 1;
    return (ea->quad_idx > eb->quad_idx) - (ea->quad_idx < eb->quad_idx);
}

static int cmp_int(const void *a, const void *b) {
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

static int append_local_mode(hob_patch_dof_t *pd, int *cap,
                             hob_local_mode_t m) {
    if (pd->num_local >= *cap) {
        int ncap = (*cap == 0) ? 16 : (*cap * 2);
        hob_local_mode_t *tmp = (hob_local_mode_t *)realloc(
            pd->modes, (size_t)ncap * sizeof(hob_local_mode_t));
        if (!tmp) return HOB_ERR_ALLOC;
        pd->modes = tmp;
        *cap = ncap;
    }
    pd->modes[pd->num_local++] = m;
    return HOB_OK;
}

static int build_touch_csr(const hob_geom_t *g, hob_basis_set_t *b) {
    size_t nv = g->num_verts;
    size_t nq = g->num_quads;

    /* Vertex -> incident quads CSR */
    size_t *v_deg = (size_t *)calloc(nv + 1, sizeof(size_t));
    if (!v_deg) return HOB_ERR_ALLOC;
    for (size_t q = 0; q < nq; ++q) {
        for (int k = 0; k < 4; ++k) v_deg[g->quads[q].v[k] + 1]++;
    }
    for (size_t v = 0; v < nv; ++v) v_deg[v + 1] += v_deg[v];
    int *v_quads = (int *)malloc(v_deg[nv] * sizeof(int));
    size_t *v_cur = (size_t *)malloc(nv * sizeof(size_t));
    if (!v_quads || !v_cur) {
        free(v_deg);
        free(v_quads);
        free(v_cur);
        return HOB_ERR_ALLOC;
    }
    memcpy(v_cur, v_deg, nv * sizeof(size_t));
    for (size_t q = 0; q < nq; ++q) {
        for (int k = 0; k < 4; ++k) {
            int vid = g->quads[q].v[k];
            v_quads[v_cur[vid]++] = (int)q;
        }
    }
    free(v_cur);

    b->touch_row_ptr = (size_t *)calloc(nq + 1, sizeof(size_t));
    size_t cap_col = nq * 12;
    if (cap_col < 64) cap_col = 64;
    int *cols = (int *)malloc(cap_col * sizeof(int));
    if (!b->touch_row_ptr || !cols) {
        free(v_deg);
        free(v_quads);
        free(cols);
        return HOB_ERR_ALLOC;
    }

    int tmp_buf[256];
    size_t nnz = 0;
    for (size_t q = 0; q < nq; ++q) {
        b->touch_row_ptr[q] = nnz;
        int ntmp = 0;
        int *dyn = NULL;
        int dyn_cap = 0;
        for (int k = 0; k < 4; ++k) {
            int vid = g->quads[q].v[k];
            for (size_t idx = v_deg[vid]; idx < v_deg[vid + 1]; ++idx) {
                int nbr = v_quads[idx];
                if ((size_t)nbr == q) continue;
                if (!dyn && ntmp < 256) {
                    tmp_buf[ntmp++] = nbr;
                } else {
                    if (!dyn) {
                        dyn_cap = 512;
                        dyn = (int *)malloc((size_t)dyn_cap * sizeof(int));
                        if (!dyn) {
                            free(v_deg);
                            free(v_quads);
                            free(cols);
                            return HOB_ERR_ALLOC;
                        }
                        memcpy(dyn, tmp_buf, (size_t)ntmp * sizeof(int));
                    } else if (ntmp == dyn_cap) {
                        dyn_cap *= 2;
                        int *nd =
                            (int *)realloc(dyn, (size_t)dyn_cap * sizeof(int));
                        if (!nd) {
                            free(dyn);
                            free(v_deg);
                            free(v_quads);
                            free(cols);
                            return HOB_ERR_ALLOC;
                        }
                        dyn = nd;
                    }
                    dyn[ntmp++] = nbr;
                }
            }
        }
        int *arr = dyn ? dyn : tmp_buf;
        if (ntmp > 1) qsort(arr, (size_t)ntmp, sizeof(int), cmp_int);
        int prev = -1;
        for (int i = 0; i < ntmp; ++i) {
            if (arr[i] == prev) continue;
            prev = arr[i];
            if (nnz == cap_col) {
                cap_col *= 2;
                int *nc = (int *)realloc(cols, cap_col * sizeof(int));
                if (!nc) {
                    free(dyn);
                    free(v_deg);
                    free(v_quads);
                    free(cols);
                    return HOB_ERR_ALLOC;
                }
                cols = nc;
            }
            cols[nnz++] = arr[i];
        }
        free(dyn);
    }
    b->touch_row_ptr[nq] = nnz;
    b->touch_col_idx = cols;
    free(v_deg);
    free(v_quads);
    return HOB_OK;
}

int hob_quads_touch(const hob_basis_set_t *b, size_t p, size_t q) {
    if (!b || !b->touch_row_ptr || p == q) return 0;
    size_t lo = b->touch_row_ptr[p];
    size_t hi = b->touch_row_ptr[p + 1];
    int target = (int)q;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        int val = b->touch_col_idx[mid];
        if (val < target) lo = mid + 1;
        else if (val > target) hi = mid;
        else return 1;
    }
    return 0;
}

int hob_basis_build(const hob_geom_t *g, int order_p, int order_s,
                    hob_basis_set_t *out) {
    if (!g || !out || g->num_quads == 0 ||
        order_p < 1 || order_p > HOB_MAX_ORDER ||
        order_s < 1 || order_s > HOB_MAX_ORDER) {
        return HOB_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    size_t nq = g->num_quads;
    out->num_quads = nq;
    out->max_order = (order_p > order_s) ? order_p : order_s;

    out->patch_dofs =
        (hob_patch_dof_t *)calloc(nq, sizeof(hob_patch_dof_t));
    int *patch_caps = (int *)calloc(nq, sizeof(int));
    edge_rec_t *erecs = (edge_rec_t *)malloc(4 * nq * sizeof(edge_rec_t));
    if (!out->patch_dofs || !patch_caps || !erecs) {
        free(patch_caps);
        free(erecs);
        hob_basis_free(out);
        return HOB_ERR_ALLOC;
    }

    for (size_t q = 0; q < nq; ++q) {
        out->patch_dofs[q].order_p = order_p;
        out->patch_dofs[q].order_s = order_s;

        const int *v = g->quads[q].v;
        /*
         * Quad local edges and transverse coordinate (-1 -> +1) vertex pairs:
         *   e=0 (s=-1): s-flow, mode_i=0, s_out=-1, transverse p: v[0] -> v[1]
         *   e=1 (p=+1): p-flow, mode_i=1, s_out=+1, transverse s: v[1] -> v[2]
         *   e=2 (s=+1): s-flow, mode_i=1, s_out=+1, transverse p: v[3] -> v[2]
         *   e=3 (p=-1): p-flow, mode_i=0, s_out=-1, transverse s: v[0] -> v[3]
         */
        const int va_arr[4] = {v[0], v[1], v[3], v[0]};
        const int vb_arr[4] = {v[1], v[2], v[2], v[3]};
        const uint8_t dir_arr[4] = {1, 0, 1, 0};
        const uint8_t mode_arr[4] = {0, 1, 1, 0};
        const int8_t sout_arr[4] = {-1, 1, 1, -1};
        const int tord_arr[4] = {order_p, order_s, order_p, order_s};

        for (int e = 0; e < 4; ++e) {
            edge_rec_t *r = &erecs[4 * q + (size_t)e];
            int va = va_arr[e];
            int vb = vb_arr[e];
            if (va < vb) {
                r->v_lo = va;
                r->v_hi = vb;
                r->aligned = 1;
            } else {
                r->v_lo = vb;
                r->v_hi = va;
                r->aligned = -1;
            }
            r->quad_idx = (int)q;
            r->local_edge = (uint8_t)e;
            r->dir = dir_arr[e];
            r->mode_i = mode_arr[e];
            r->s_out = sout_arr[e];
            r->trans_order = tord_arr[e];
        }
    }

    qsort(erecs, 4 * nq, sizeof(edge_rec_t), cmp_edge_rec);

    /* Pass 1: count edge & interior unknowns */
    size_t n_int_edges = 0;
    size_t n_edge_dofs = 0;
    for (size_t i = 0; i < 4 * nq;) {
        size_t j = i + 1;
        while (j < 4 * nq && erecs[j].v_lo == erecs[i].v_lo &&
               erecs[j].v_hi == erecs[i].v_hi) {
            ++j;
        }
        size_t mult = j - i;
        if (mult >= 2) {
            ++n_int_edges;
            int tord = erecs[i].trans_order;
            for (size_t k = i + 1; k < j; ++k) {
                if (erecs[k].trans_order < tord) tord = erecs[k].trans_order;
            }
            n_edge_dofs += (mult - 1) * (size_t)tord;
        }
        i = j;
    }

    size_t n_interior_dofs =
        nq * (size_t)((order_p - 1) * order_s + order_p * (order_s - 1));
    size_t n_total = n_edge_dofs + n_interior_dofs;
    if (n_total == 0) {
        free(patch_caps);
        free(erecs);
        hob_basis_free(out);
        return HOB_ERR_GEOM;
    }

    out->num_edges_interior = n_int_edges;
    out->num_edge_basis = n_edge_dofs;
    out->num_interior_basis = n_interior_dofs;
    out->num_total = n_total;
    out->meta = (hob_basis_meta_t *)calloc(n_total, sizeof(hob_basis_meta_t));
    if (!out->meta) {
        free(patch_caps);
        free(erecs);
        hob_basis_free(out);
        return HOB_ERR_ALLOC;
    }

    /* Pass 2: assign edge-continuity unknowns (handling arbitrary orientation & junctions) */
    size_t gidx = 0;
    for (size_t i = 0; i < 4 * nq;) {
        size_t j = i + 1;
        while (j < 4 * nq && erecs[j].v_lo == erecs[i].v_lo &&
               erecs[j].v_hi == erecs[i].v_hi) {
            ++j;
        }
        size_t mult = j - i;
        if (mult >= 2) {
            int tord = erecs[i].trans_order;
            for (size_t k = i + 1; k < j; ++k) {
                if (erecs[k].trans_order < tord) tord = erecs[k].trans_order;
            }
            const edge_rec_t *ra = &erecs[i];
            vec3_t emid = vec3_scale(
                vec3_add(g->verts[ra->v_lo], g->verts[ra->v_hi]), EM_R(0.5));

            for (size_t k = i + 1; k < j; ++k) {
                const edge_rec_t *rb = &erecs[k];
                for (int jt = 0; jt < tord; ++jt) {
                    int8_t par_a = (ra->aligned < 0 && (jt & 1)) ? -1 : 1;
                    int8_t par_b = (rb->aligned < 0 && (jt & 1)) ? -1 : 1;
                    /* Leaving quad A -> +P_jt(tau), entering quad B -> -(+P_jt(tau)) */
                    int8_t sgn_a = (int8_t)(ra->s_out * par_a);
                    int8_t sgn_b = (int8_t)(-rb->s_out * par_b);

                    hob_local_mode_t ma = {(int)gidx, sgn_a, ra->dir,
                                           ra->mode_i, (uint8_t)jt};
                    hob_local_mode_t mb = {(int)gidx, sgn_b, rb->dir,
                                           rb->mode_i, (uint8_t)jt};
                    if (append_local_mode(&out->patch_dofs[ra->quad_idx],
                                          &patch_caps[ra->quad_idx], ma) != HOB_OK ||
                        append_local_mode(&out->patch_dofs[rb->quad_idx],
                                          &patch_caps[rb->quad_idx], mb) != HOB_OK) {
                        free(patch_caps);
                        free(erecs);
                        hob_basis_free(out);
                        return HOB_ERR_ALLOC;
                    }

                    out->meta[gidx].kind = HOB_BASIS_EDGE;
                    out->meta[gidx].quad_a = ra->quad_idx;
                    out->meta[gidx].quad_b = rb->quad_idx;
                    out->meta[gidx].i_long = 0;
                    out->meta[gidx].j_trans = (uint8_t)jt;
                    out->meta[gidx].pos = emid;
                    ++gidx;
                }
            }
        }
        i = j;
    }

    /* Pass 3: assign patch-local interior bubble modes (i >= 2) */
    for (size_t q = 0; q < nq; ++q) {
        vec3_t cen = g->quads[q].centroid;
        /* p-directed interior modes: i = 2..order_p, j = 0..order_s-1 */
        for (int il = 2; il <= order_p; ++il) {
            for (int jt = 0; jt < order_s; ++jt) {
                hob_local_mode_t m = {(int)gidx, 1, 0, (uint8_t)il,
                                      (uint8_t)jt};
                if (append_local_mode(&out->patch_dofs[q], &patch_caps[q], m) !=
                    HOB_OK) {
                    free(patch_caps);
                    free(erecs);
                    hob_basis_free(out);
                    return HOB_ERR_ALLOC;
                }
                out->meta[gidx].kind = HOB_BASIS_INTERIOR;
                out->meta[gidx].quad_a = (int)q;
                out->meta[gidx].quad_b = -1;
                out->meta[gidx].i_long = (uint8_t)il;
                out->meta[gidx].j_trans = (uint8_t)jt;
                out->meta[gidx].pos = cen;
                ++gidx;
            }
        }
        /* s-directed interior modes: i = 2..order_s, j = 0..order_p-1 */
        for (int il = 2; il <= order_s; ++il) {
            for (int jt = 0; jt < order_p; ++jt) {
                hob_local_mode_t m = {(int)gidx, 1, 1, (uint8_t)il,
                                      (uint8_t)jt};
                if (append_local_mode(&out->patch_dofs[q], &patch_caps[q], m) !=
                    HOB_OK) {
                    free(patch_caps);
                    free(erecs);
                    hob_basis_free(out);
                    return HOB_ERR_ALLOC;
                }
                out->meta[gidx].kind = HOB_BASIS_INTERIOR;
                out->meta[gidx].quad_a = (int)q;
                out->meta[gidx].quad_b = -1;
                out->meta[gidx].i_long = (uint8_t)il;
                out->meta[gidx].j_trans = (uint8_t)jt;
                out->meta[gidx].pos = cen;
                ++gidx;
            }
        }
    }

    free(patch_caps);
    free(erecs);

    int rc = build_touch_csr(g, out);
    if (rc != HOB_OK) {
        hob_basis_free(out);
        return rc;
    }
    return HOB_OK;
}

void hob_basis_free(hob_basis_set_t *b) {
    if (!b) return;
    if (b->patch_dofs) {
        for (size_t q = 0; q < b->num_quads; ++q) {
            free(b->patch_dofs[q].modes);
        }
        free(b->patch_dofs);
    }
    free(b->meta);
    free(b->quad_touch_flags);
    free(b->touch_row_ptr);
    free(b->touch_col_idx);
    memset(b, 0, sizeof(*b));
}
