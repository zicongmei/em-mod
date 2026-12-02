#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "mod_solver.h"
#include "assemble_cuda.h"
#include "dist_solver.h"
#include "laguerre.h"
#include "march_cuda.h"
#include "quadrature.h"
#include "singularity.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef EM_MOD_ENABLE_LAPACK
#if EM_USE_FLOAT
extern void sgetrf_(const int *m, const int *n, em_real_t *a, const int *lda,
                    int *ipiv, int *info);
extern void strsm_(const char *side, const char *uplo, const char *transa,
                   const char *diag, const int *m, const int *n,
                   const em_real_t *alpha, const em_real_t *a, const int *lda,
                   em_real_t *b, const int *ldb);
extern void sgemm_(const char *transa, const char *transb,
                   const int *m, const int *n, const int *k,
                   const em_real_t *alpha, const em_real_t *a, const int *lda,
                   const em_real_t *b, const int *ldb,
                   const em_real_t *beta, em_real_t *c, const int *ldc);
extern void sgemv_(const char *trans, const int *m, const int *n,
                   const em_real_t *alpha, const em_real_t *a, const int *lda,
                   const em_real_t *x, const int *incx,
                   const em_real_t *beta, em_real_t *y, const int *incy);
#define MOD_LAPACK_GETRF sgetrf_
#define MOD_BLAS_TRSM    strsm_
#define MOD_BLAS_GEMM    sgemm_
#define MOD_BLAS_GEMV    sgemv_
#else
extern void dgetrf_(const int *m, const int *n, em_real_t *a, const int *lda,
                    int *ipiv, int *info);
extern void dtrsm_(const char *side, const char *uplo, const char *transa,
                   const char *diag, const int *m, const int *n,
                   const em_real_t *alpha, const em_real_t *a, const int *lda,
                   em_real_t *b, const int *ldb);
extern void dgemm_(const char *transa, const char *transb,
                   const int *m, const int *n, const int *k,
                   const em_real_t *alpha, const em_real_t *a, const int *lda,
                   const em_real_t *b, const int *ldb,
                   const em_real_t *beta, em_real_t *c, const int *ldc);
extern void dgemv_(const char *trans, const int *m, const int *n,
                   const em_real_t *alpha, const em_real_t *a, const int *lda,
                   const em_real_t *x, const int *incx,
                   const em_real_t *beta, em_real_t *y, const int *incy);
#define MOD_LAPACK_GETRF dgetrf_
#define MOD_BLAS_TRSM    dtrsm_
#define MOD_BLAS_GEMM    dgemm_
#define MOD_BLAS_GEMV    dgemv_
#endif
#endif

#if EM_USE_FLOAT
#define MOD_LAG_DIRECT_X_MAX EM_R(140.0)
#define MOD_LAG_CUTOFF_PAD   EM_R(60.0)
#define MOD_LAG_SMALL_X_TOL  EM_R(1e-2)
#else
#define MOD_LAG_DIRECT_X_MAX EM_R(1200.0)
#define MOD_LAG_CUTOFF_PAD   EM_R(140.0)
#define MOD_LAG_SMALL_X_TOL  EM_R(1e-5)
#endif

static double wall_time_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

void em_mod_config_default(em_mod_config_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->s = EM_R(0.0); /* Auto-select Appendix C optimal s_opt */
    cfg->max_degree = 60;
    cfg->quad_tri_near = 16;
    cfg->quad_tri_mid = 7;
    cfg->quad_tri_far = 3;
    cfg->quad_wire_near = 12;
    cfg->quad_wire_far = 4;
    cfg->quad_junc_duffy = 8;
    cfg->near_ratio = EM_R(2.0);
    cfg->mid_ratio = EM_R(5.0);
    cfg->backend = EM_LS_BACKEND_AUTO;
    cfg->storage = EM_MOD_STORAGE_IN_CORE;
    cfg->ooc_dir = "/tmp/em_mod_ooc";
    cfg->ooc_slab_cols = 0;
    cfg->ooc_max_mem_gib = 0.0;
    cfg->ooc_keep_files = 0;
    cfg->num_threads = 0;
    cfg->verbose = 0;
}

/* ---------------- Precomputed Element Quadrature Tables ---------------- */

typedef struct {
    int n_pts;
    vec3_t *pos;     /* [num_tris * n_pts] */
    em_real_t *aw;   /* [num_tris * n_pts] = area * w_q */
} tri_tier_t;

typedef struct {
    int n_pts;
    vec3_t *pos;     /* [num_segs * n_pts] */
    em_real_t *lw;   /* [num_segs * n_pts] = length * w_q */
} seg_tier_t;

/* Precomputed graded Duffy polar quadrature samples on a junction surface ring. */
typedef struct {
    int n_pts;          /* num_tris * gl_n * gl_n */
    vec3_t *pos;        /* [n_pts] 3D sample positions */
    vec3_t *f_dS;       /* [n_pts] f_{J,k}^{surf}(r) * dS_weight */
    em_real_t *div_dS;  /* [n_pts] (div_S f_{J,k}^{surf}(r)) * dS_weight */
} junc_ring_pts_t;

static int build_tri_tier(const em_geom_t *g, int req_pts, tri_tier_t *out) {
    memset(out, 0, sizeof(*out));
    if (g->num_tris == 0) return EM_OK;

    em_tri_quad_t q;
    int rc = em_tri_quad_create(req_pts, &q);
    if (rc != EM_OK) return rc;

    size_t total = g->num_tris * (size_t)q.n;
    out->n_pts = q.n;
    out->pos = (vec3_t *)malloc(total * sizeof(vec3_t));
    out->aw = (em_real_t *)malloc(total * sizeof(em_real_t));
    if (!out->pos || !out->aw) {
        free(out->pos);
        free(out->aw);
        em_tri_quad_free(&q);
        return EM_ERR_ALLOC;
    }

    for (size_t t = 0; t < g->num_tris; ++t) {
        vec3_t v0 = g->verts[g->tris[t][0]];
        vec3_t v1 = g->verts[g->tris[t][1]];
        vec3_t v2 = g->verts[g->tris[t][2]];
        em_real_t area = g->tri_areas[t];
        for (int k = 0; k < q.n; ++k) {
            size_t idx = t * (size_t)q.n + (size_t)k;
            out->pos[idx] =
                em_tri_bary_point(v0, v1, v2, q.l0[k], q.l1[k], q.l2[k]);
            out->aw[idx] = area * q.w[k];
        }
    }

    em_tri_quad_free(&q);
    return EM_OK;
}

static void free_tri_tier(tri_tier_t *t) {
    free(t->pos);
    free(t->aw);
    memset(t, 0, sizeof(*t));
}

static int build_seg_tier(const em_geom_t *g, int n_pts, seg_tier_t *out) {
    memset(out, 0, sizeof(*out));
    if (g->num_segs == 0) return EM_OK;

    em_line_quad_t q;
    int rc = em_line_quad_create(n_pts, &q);
    if (rc != EM_OK) return rc;

    size_t total = g->num_segs * (size_t)q.n;
    out->n_pts = q.n;
    out->pos = (vec3_t *)malloc(total * sizeof(vec3_t));
    out->lw = (em_real_t *)malloc(total * sizeof(em_real_t));
    if (!out->pos || !out->lw) {
        free(out->pos);
        free(out->lw);
        em_line_quad_free(&q);
        return EM_ERR_ALLOC;
    }

    for (size_t s = 0; s < g->num_segs; ++s) {
        vec3_t r0 = g->verts[g->segs[s].v[0]];
        vec3_t dr = vec3_sub(g->verts[g->segs[s].v[1]], r0);
        em_real_t L = g->segs[s].length;
        for (int k = 0; k < q.n; ++k) {
            size_t idx = s * (size_t)q.n + (size_t)k;
            out->pos[idx] = vec3_axpy(q.x[k], dr, r0);
            out->lw[idx] = L * q.w[k];
        }
    }

    em_line_quad_free(&q);
    return EM_OK;
}

static void free_seg_tier(seg_tier_t *s) {
    free(s->pos);
    free(s->lw);
    memset(s, 0, sizeof(*s));
}

static int build_junc_rings(const em_geom_t *g, const em_basis_set_t *b,
                            int duffy_order, junc_ring_pts_t **out_rings) {
    *out_rings = NULL;
    if (b->num_junc == 0) return EM_OK;

    em_line_quad_t gl;
    int rc = em_line_quad_create(duffy_order > 0 ? duffy_order : 10, &gl);
    if (rc != EM_OK) return rc;

    junc_ring_pts_t *rings =
        (junc_ring_pts_t *)calloc(b->num_junc, sizeof(junc_ring_pts_t));
    if (!rings) {
        em_line_quad_free(&gl);
        return EM_ERR_ALLOC;
    }

    for (size_t j = 0; j < b->num_junc; ++j) {
        const em_junc_basis_t *jb = &b->junc[j];
        int npts = jb->num_tris * gl.n * gl.n;
        rings[j].n_pts = npts;
        rings[j].pos = (vec3_t *)malloc((size_t)npts * sizeof(vec3_t));
        rings[j].f_dS = (vec3_t *)malloc((size_t)npts * sizeof(vec3_t));
        rings[j].div_dS = (em_real_t *)malloc((size_t)npts * sizeof(em_real_t));
        if (!rings[j].pos || !rings[j].f_dS || !rings[j].div_dS) {
            for (size_t k = 0; k <= j; ++k) {
                free(rings[k].pos);
                free(rings[k].f_dS);
                free(rings[k].div_dS);
            }
            free(rings);
            em_line_quad_free(&gl);
            return EM_ERR_ALLOC;
        }

        vec3_t vj = jb->junc_pos;
        int idx = 0;
        for (int kt = 0; kt < jb->num_tris; ++kt) {
            const em_junc_tri_t *jt = &jb->tris[kt];
            vec3_t d1 = vec3_sub(g->verts[jt->v_opp[0]], vj);
            vec3_t d2 = vec3_sub(g->verts[jt->v_opp[1]], vj);
            em_real_t c_vec = EM_R(-2.0) * jt->area / jb->theta_sum;
            em_real_t c_div = EM_R(4.0) * jt->area / jb->theta_sum;

            for (int it = 0; it < gl.n; ++it) {
                em_real_t tv = gl.x[it];
                em_real_t wt = gl.w[it];
                vec3_t qv = vec3_add(vec3_scale(d1, EM_R(1.0) - tv),
                                     vec3_scale(d2, tv));
                em_real_t inv_q2 = EM_R(1.0) / vec3_norm2(qv);

                /*
                 * Graded radial Duffy mapping s = u^2, ds = 2*u*du clusters
                 * radial samples near the wire attachment vertex v_J so the
                 * O(a) regularized self-inductance layer converges cleanly.
                 */
                for (int is = 0; is < gl.n; ++is) {
                    em_real_t u = gl.x[is];
                    em_real_t sv = u * u;
                    em_real_t w2d = EM_R(2.0) * u * gl.w[is] * wt;
                    rings[j].pos[idx] = vec3_axpy(sv, qv, vj);
                    rings[j].f_dS[idx] = vec3_scale(
                        qv, w2d * c_vec * (EM_R(1.0) - sv * sv) * inv_q2);
                    rings[j].div_dS[idx] = w2d * c_div * sv * inv_q2;
                    ++idx;
                }
            }
        }
    }

    em_line_quad_free(&gl);
    *out_rings = rings;
    return EM_OK;
}

static void free_junc_rings(junc_ring_pts_t *rings, size_t num_junc) {
    if (!rings) return;
    for (size_t j = 0; j < num_junc; ++j) {
        free(rings[j].pos);
        free(rings[j].f_dS);
        free(rings[j].div_dS);
    }
    free(rings);
}

/* Helper: classify distance tier (0=near, 1=mid, 2=far) */
static inline int classify_tri_pair(const em_geom_t *g, size_t p, size_t q,
                                    em_real_t near_ratio, em_real_t mid_ratio) {
    if (p == q) return 0;
    em_real_t d = vec3_dist(g->tri_centroids[p], g->tri_centroids[q]);
    em_real_t h = g->tri_h[p] > g->tri_h[q] ? g->tri_h[p] : g->tri_h[q];
    if (d < near_ratio * h) return 0;
    if (d < mid_ratio * h) return 1;
    return 2;
}

static inline int is_seg_pair_near(const em_geom_t *g, size_t u, size_t v,
                                   em_real_t near_ratio) {
    if (u == v) return 1;
    em_real_t d = vec3_dist(g->segs[u].midpoint, g->segs[v].midpoint);
    em_real_t h = g->segs[u].length > g->segs[v].length ? g->segs[u].length
                                                        : g->segs[v].length;
    return (d < near_ratio * h) ? 1 : 0;
}

static inline int classify_tri_seg(const em_geom_t *g, size_t p, size_t v,
                                   em_real_t near_ratio, em_real_t mid_ratio) {
    em_real_t d = vec3_dist(g->tri_centroids[p], g->segs[v].midpoint);
    em_real_t h = g->tri_h[p] > g->segs[v].length ? g->tri_h[p]
                                                  : g->segs[v].length;
    if (d < near_ratio * h) return 0;
    if (d < mid_ratio * h) return 1;
    return 2;
}

/* Helper: free vertex of WIRE or JUNCTION basis on a segment */
static inline int seg_basis_free_vertex(const em_basis_set_t *b, int global_idx,
                                        int8_t sign) {
    size_t idx = (size_t)global_idx;
    if (idx < b->num_rwg + b->num_wire) {
        const em_wire_basis_t *w = &b->wire[idx - b->num_rwg];
        return (sign > 0) ? w->v_free_plus : w->v_free_minus;
    }
    return b->junc[idx - b->num_rwg - b->num_wire].v_wire_free;
}

static inline em_real_t seg_basis_len(const em_basis_set_t *b, int global_idx,
                                      int8_t sign) {
    size_t idx = (size_t)global_idx;
    if (idx < b->num_rwg + b->num_wire) {
        const em_wire_basis_t *w = &b->wire[idx - b->num_rwg];
        return (sign > 0) ? w->len_plus : w->len_minus;
    }
    return b->junc[idx - b->num_rwg - b->num_wire].wire_len;
}

/*
 * Evaluate analytical 1/R_a inner vector integral over wire segment `seg_idx`
 * for basis `n` (with sign `sn`) given precomputed I0, I1:
 *   int_0^L f_n(r'(xi)) / R_a(xi) dxi
 */
static inline vec3_t seg_basis_wilton_vec(const em_geom_t *g,
                                          const em_basis_set_t *b,
                                          size_t seg_idx, int n_global,
                                          int8_t sn, em_real_t I0,
                                          em_real_t I1) {
    const em_wire_seg_t *seg = &g->segs[seg_idx];
    int v_free = seg_basis_free_vertex(b, n_global, sn);
    em_real_t L = seg_basis_len(b, n_global, sn);
    /*
     * f_n(r'(xi)) = (sn / L) * (r'(xi) - r_free):
     *   if v_free == seg.v[0]: r'(xi) - r_0 = xi * t_hat         -> I1
     *   if v_free == seg.v[1]: r'(xi) - r_1 = (xi - L) * t_hat   -> I1 - L*I0
     */
    em_real_t coeff = (v_free == seg->v[0]) ? I1 : (I1 - seg->length * I0);
    return vec3_scale(seg->tangent, ((em_real_t)sn / L) * coeff);
}

/*
 * Analytical radial Duffy integrals over s in [0, 1] along ray r'(s) = vj + s*qv:
 *   j0 = int_0^1 1 / R_a(s) ds
 *   j1 = int_0^1 s / R_a(s) ds
 *   j2 = int_0^1 s^2 / R_a(s) ds
 * where R_a(s) = sqrt(|ra - (vj + s*qv)|^2 + a_eff^2).
 */
static inline void junc_ray_integrals_012(vec3_t ra, vec3_t vj, vec3_t qv,
                                          em_real_t a_eff, em_real_t *out_j0,
                                          em_real_t *out_j1,
                                          em_real_t *out_j2) {
    em_real_t L = vec3_norm(qv);
    em_real_t inv_L = EM_R(1.0) / L;
    vec3_t t_hat = vec3_scale(qv, inv_L);
    em_real_t I0 = EM_R(0.0), I1 = EM_R(0.0);
    em_wire_line_integrals(ra, vj, t_hat, L, a_eff, &I0, &I1);

    vec3_t d = vec3_sub(ra, vj);
    em_real_t xi0 = vec3_dot(d, t_hat);
    em_real_t a2 = a_eff * a_eff;
    em_real_t d2 = vec3_norm2(d) - xi0 * xi0 + a2;
    if (d2 < a2) d2 = a2;
    em_real_t R0 = EM_SQRT(xi0 * xi0 + d2);
    em_real_t R1 = EM_SQRT((L - xi0) * (L - xi0) + d2);
    em_real_t I2 = EM_R(0.5) * (L + EM_R(3.0) * xi0) * R1 -
                   EM_R(1.5) * xi0 * R0 +
                   (xi0 * xi0 - EM_R(0.5) * d2) * I0;

    *out_j0 = I0 * inv_L;
    *out_j1 = I1 * inv_L * inv_L;
    *out_j2 = I2 * inv_L * inv_L * inv_L;
}

static inline void junc_eval_ray_t2(vec3_t ra, vec3_t fa, em_real_t da,
                                    vec3_t vj, vec3_t d1b, vec3_t d2b,
                                    em_real_t cv2, em_real_t cd2,
                                    em_real_t a_eff, em_real_t inv_4pi,
                                    em_real_t t2, em_real_t wt2,
                                    em_real_t *sum_a, em_real_t *sum_b) {
    vec3_t qb =
        vec3_add(vec3_scale(d1b, EM_R(1.0) - t2), vec3_scale(d2b, t2));
    em_real_t inv_qb2 = EM_R(1.0) / vec3_norm2(qb);
    em_real_t j0 = EM_R(0.0), j1 = EM_R(0.0), j2 = EM_R(0.0);
    junc_ray_integrals_012(ra, vj, qb, a_eff, &j0, &j1, &j2);
    *sum_a += inv_4pi * wt2 * cv2 * inv_qb2 * vec3_dot(fa, qb) * (j0 - j2);
    *sum_b += inv_4pi * wt2 * cd2 * inv_qb2 * da * j1;
}

/* Matrix scatter target: supports both full N x N and 2D block-cyclic tiles. */
typedef struct {
    em_real_t *A;
    em_real_t *B;
    size_t N;
    int distributed;
    int ooc_mode; /* 1 = assemble only global columns [col0, col1) */
    size_t col0;
    size_t col1;
    size_t mb;
    size_t nb;
    size_t nprow;
    size_t npcol;
    size_t myrow;
    size_t mycol;
    size_t lld;
    size_t loc_n;
} mat_target_t;

static inline void target_add(const mat_target_t *t, size_t m, size_t n,
                              em_real_t da, em_real_t db) {
    size_t idx;
    if (t->ooc_mode) {
        if (n < t->col0 || n >= t->col1) return;
        size_t sn = n - t->col0;
        if (!t->distributed) {
            idx = sn * t->N + m;
        } else {
            size_t bc = sn / t->nb;
            if ((bc % t->npcol) != t->mycol) return;
            size_t lc = (bc / t->npcol) * t->nb + (sn % t->nb);
            idx = lc * t->N + m;
        }
    } else if (!t->distributed) {
        idx = n * t->N + m;
    } else {
        size_t br = m / t->mb;
        if ((br % t->nprow) != t->myrow) return;
        size_t bc = n / t->nb;
        if ((bc % t->npcol) != t->mycol) return;
        size_t lr = (br / t->nprow) * t->mb + (m % t->mb);
        size_t lc = (bc / t->npcol) * t->nb + (n % t->nb);
        idx = lc * t->lld + lr;
    }
    #pragma omp atomic
    t->A[idx] += da;
    #pragma omp atomic
    t->B[idx] += db;
}

/* Atomic symmetric scatter for self-element blocks (m <= n: diagonal added once). */
static inline void scatter_sym(const mat_target_t *t,
                               size_t m, size_t n, em_real_t da, em_real_t db) {
    target_add(t, m, n, da, db);
    if (m != n) {
        target_add(t, n, m, da, db);
    }
}

/*
 * Atomic symmetric scatter for distinct element pairs (p < q or u < v):
 * Both (p, q) and (q, p) contribute, so when m == n (e.g., T_m^+ with T_m^-
 * or L_m^+ with L_m^-), the diagonal entry MUST receive 2*da and 2*db!
 */
static inline void scatter_pair_both(const mat_target_t *t,
                                     size_t m, size_t n, em_real_t da,
                                     em_real_t db) {
    if (m == n) {
        target_add(t, m, m, EM_R(2.0) * da, EM_R(2.0) * db);
    } else {
        target_add(t, m, n, da, db);
        target_add(t, n, m, da, db);
    }
}

/* ---------------- Phase 1: Assemble alpha, beta, Z ---------------- */

#ifdef EM_ENABLE_CUDA
static void mod_build_index_maps(const mat_target_t *tgt,
                                 int32_t *row_map, int32_t *col_map) {
    size_t N = tgt->N;
    if (tgt->ooc_mode) {
        for (size_t m = 0; m < N; ++m) row_map[m] = (int32_t)m;
        for (size_t n = 0; n < N; ++n) {
            if (n < tgt->col0 || n >= tgt->col1) {
                col_map[n] = -1;
            } else {
                size_t sn = n - tgt->col0;
                if (!tgt->distributed) {
                    col_map[n] = (int32_t)sn;
                } else {
                    size_t bc = sn / tgt->nb;
                    if ((bc % tgt->npcol) != tgt->mycol) {
                        col_map[n] = -1;
                    } else {
                        col_map[n] =
                            (int32_t)((bc / tgt->npcol) * tgt->nb + (sn % tgt->nb));
                    }
                }
            }
        }
    } else if (!tgt->distributed) {
        for (size_t i = 0; i < N; ++i) {
            row_map[i] = (int32_t)i;
            col_map[i] = (int32_t)i;
        }
    } else {
        for (size_t m = 0; m < N; ++m) {
            size_t br = m / tgt->mb;
            if ((br % tgt->nprow) != tgt->myrow) {
                row_map[m] = -1;
            } else {
                row_map[m] =
                    (int32_t)((br / tgt->nprow) * tgt->mb + (m % tgt->mb));
            }
        }
        for (size_t n = 0; n < N; ++n) {
            size_t bc = n / tgt->nb;
            if ((bc % tgt->npcol) != tgt->mycol) {
                col_map[n] = -1;
            } else {
                col_map[n] =
                    (int32_t)((bc / tgt->npcol) * tgt->nb + (n % tgt->nb));
            }
        }
    }
}

static int assemble_tris_gpu_into(const em_geom_t *g, const em_basis_set_t *b,
                                  em_real_t kappa, const mat_target_t *tgt,
                                  em_asm_cuda_t *gpu_asm,
                                  em_real_t *d_slab_ext,
                                  int combine_z_on_dev,
                                  em_real_t c_a, em_real_t c_b,
                                  int *out_z_on_device) {
    if (out_z_on_device) *out_z_on_device = 0;
    size_t N = tgt->N;
    size_t nt = g->num_tris;
    size_t lld_eff = (tgt->ooc_mode || tgt->distributed) ? tgt->lld : tgt->N;
    size_t loc_n_eff = (tgt->ooc_mode || tgt->distributed) ? tgt->loc_n : tgt->N;
    if (lld_eff == 0 || loc_n_eff == 0) {
        if (out_z_on_device && d_slab_ext && combine_z_on_dev) {
            *out_z_on_device = 1;
        }
        return EM_OK;
    }

    int32_t *row_map = (int32_t *)malloc(N * sizeof(int32_t));
    int32_t *col_map = (int32_t *)malloc(N * sizeof(int32_t));
    uint32_t *r_list = (uint32_t *)malloc(nt * sizeof(uint32_t));
    uint32_t *c_list = (uint32_t *)malloc(nt * sizeof(uint32_t));
    if (!row_map || !col_map || !r_list || !c_list) {
        free(row_map); free(col_map); free(r_list); free(c_list);
        return EM_ERR_ALLOC;
    }
    mod_build_index_maps(tgt, row_map, col_map);

    size_t n_r = 0;
    for (size_t p = 0; p < nt; ++p) {
        const em_tri_inc_t *inc = &b->tri_inc[p];
        for (int im = 0; im < inc->count; ++im) {
            if (row_map[inc->basis_idx[im]] >= 0) {
                r_list[n_r++] = (uint32_t)p;
                break;
            }
        }
    }

    int rc = EM_OK;
    int done_direct = 0;
    if (d_slab_ext != NULL) {
        size_t n_c = 0;
        for (size_t q = 0; q < nt; ++q) {
            const em_tri_inc_t *inc = &b->tri_inc[q];
            for (int in = 0; in < inc->count; ++in) {
                if (col_map[inc->basis_idx[in]] >= 0) {
                    c_list[n_c++] = (uint32_t)q;
                    break;
                }
            }
        }
        rc = em_asm_cuda_assemble_ooc_direct(
            gpu_asm, kappa, lld_eff, loc_n_eff, row_map, col_map,
            r_list, n_r, c_list, n_c, d_slab_ext, tgt->A, tgt->B,
            combine_z_on_dev, c_a, c_b, &done_direct);
        if (rc == EM_OK && done_direct && out_z_on_device && combine_z_on_dev) {
            *out_z_on_device = 1;
        }
    }

    if (rc == EM_OK && !done_direct) {
        size_t free_vram = em_asm_cuda_free_vram();
        size_t bytes_per_col = 2u * lld_eff * sizeof(em_real_t);
        size_t avail = (size_t)(0.55 * (double)free_vram);
        size_t strip_cols = (bytes_per_col > 0) ? (avail / bytes_per_col) : 0;
        if (strip_cols > loc_n_eff) strip_cols = loc_n_eff;

        if (strip_cols == 0) {
            free(row_map); free(col_map); free(r_list); free(c_list);
            return EM_ERR_ALLOC;
        }

        if (!tgt->ooc_mode && !tgt->distributed && strip_cols == loc_n_eff) {
            /* Single-node full N x N in 1 pass: upper-triangle symmetry = 2x faster */
            rc = em_asm_cuda_assemble_tris(
                gpu_asm, kappa, lld_eff, loc_n_eff, row_map, col_map,
                r_list, n_r, r_list, n_r, 1, NULL, NULL, tgt->A, tgt->B);
        } else {
            int32_t *strip_col_map = (int32_t *)malloc(N * sizeof(int32_t));
            if (!strip_col_map) {
                rc = EM_ERR_ALLOC;
            } else {
                for (size_t sc0 = 0; sc0 < loc_n_eff && rc == EM_OK; sc0 += strip_cols) {
                    size_t sc_w = (sc0 + strip_cols <= loc_n_eff)
                                      ? strip_cols
                                      : (loc_n_eff - sc0);
                    size_t sc1 = sc0 + sc_w;
                    for (size_t n = 0; n < N; ++n) {
                        int32_t lc = col_map[n];
                        if (lc >= 0 && (size_t)lc >= sc0 && (size_t)lc < sc1) {
                            strip_col_map[n] = (int32_t)((size_t)lc - sc0);
                        } else {
                            strip_col_map[n] = -1;
                        }
                    }
                    size_t n_c = 0;
                    for (size_t q = 0; q < nt; ++q) {
                        const em_tri_inc_t *inc = &b->tri_inc[q];
                        for (int in = 0; in < inc->count; ++in) {
                            if (strip_col_map[inc->basis_idx[in]] >= 0) {
                                c_list[n_c++] = (uint32_t)q;
                                break;
                            }
                        }
                    }
                    rc = em_asm_cuda_assemble_tris(
                        gpu_asm, kappa, lld_eff, sc_w, row_map, strip_col_map,
                        r_list, n_r, c_list, n_c, 0, NULL, NULL,
                        tgt->A + sc0 * lld_eff, tgt->B + sc0 * lld_eff);
                }
                free(strip_col_map);
            }
        }
    }

    free(row_map);
    free(col_map);
    free(r_list);
    free(c_list);
    return rc;
}
#endif /* EM_ENABLE_CUDA */

static int assemble_matrices_into(const em_geom_t *g, const em_basis_set_t *b,
                                  const em_mod_config_t *cfg, em_real_t s,
                                  const mat_target_t *tgt,
                                  em_real_t *Z_out,
                                  void *gpu_asm_v,
                                  em_real_t *d_slab_ext,
                                  int combine_z_on_dev,
                                  int *out_z_on_device) {
    if (out_z_on_device) *out_z_on_device = 0;
    if (!g || !b || !cfg || s <= EM_R(0.0) || !tgt) {
        return EM_ERR_INVALID_ARG;
    }

    size_t loc_elems = (tgt->ooc_mode || tgt->distributed)
                           ? (tgt->lld * tgt->loc_n)
                           : (tgt->N * tgt->N);
    if (loc_elems == 0) {
        if (out_z_on_device && d_slab_ext && combine_z_on_dev &&
            g->num_segs == 0 && b->num_junc == 0) {
            *out_z_on_device = 1;
        }
        return EM_OK;
    }
    if (!tgt->A || !tgt->B) return EM_ERR_INVALID_ARG;

    em_real_t kappa = s / (EM_R(2.0) * EM_C0);
    em_real_t inv_4pi = EM_R(1.0) / (EM_R(4.0) * EM_PI);

    tri_tier_t tri_tiers[3];
    seg_tier_t seg_tiers[2];
    junc_ring_pts_t *jrings = NULL;

    int rc = build_tri_tier(g, cfg->quad_tri_near, &tri_tiers[0]);
    if (rc == EM_OK) rc = build_tri_tier(g, cfg->quad_tri_mid, &tri_tiers[1]);
    if (rc == EM_OK) rc = build_tri_tier(g, cfg->quad_tri_far, &tri_tiers[2]);
    if (rc == EM_OK) rc = build_seg_tier(g, cfg->quad_wire_near, &seg_tiers[0]);
    if (rc == EM_OK) rc = build_seg_tier(g, cfg->quad_wire_far, &seg_tiers[1]);
    if (rc == EM_OK) rc = build_junc_rings(g, b, cfg->quad_junc_duffy, &jrings);
    if (rc != EM_OK) {
        for (int k = 0; k < 3; ++k) free_tri_tier(&tri_tiers[k]);
        for (int k = 0; k < 2; ++k) free_seg_tier(&seg_tiers[k]);
        free_junc_rings(jrings, b->num_junc);
        return rc;
    }

    int gpu_tris_done = 0;
#ifdef EM_ENABLE_CUDA
    if (g->num_tris > 0 && b->num_rwg > 0 &&
        (gpu_asm_v != NULL ||
         cfg->backend == EM_LS_BACKEND_AUTO ||
         cfg->backend == EM_LS_BACKEND_CUDA)) {
        em_asm_cuda_t *gpu_asm = (em_asm_cuda_t *)gpu_asm_v;
        em_asm_cuda_t *owned_gpu = NULL;
        if (!gpu_asm) {
            em_asm_tri_tier_desc_t tdesc[3];
            for (int k = 0; k < 3; ++k) {
                tdesc[k].n_pts = tri_tiers[k].n_pts;
                tdesc[k].pos = tri_tiers[k].pos;
                tdesc[k].aw = tri_tiers[k].aw;
            }
            if (em_asm_cuda_create(g, b, tdesc, cfg->near_ratio, cfg->mid_ratio,
                                   &owned_gpu) == EM_OK) {
                gpu_asm = owned_gpu;
            }
        }
        if (gpu_asm) {
            em_real_t c_a = EM_R(0.25) * (s * EM_MU0) * s;
            em_real_t c_b = EM_R(1.0) / EM_EPS0;
            int pure_tri = (g->num_segs == 0 && b->num_junc == 0);
            int grc = assemble_tris_gpu_into(
                g, b, kappa, tgt, gpu_asm, d_slab_ext,
                (combine_z_on_dev && pure_tri) ? 1 : 0, c_a, c_b,
                out_z_on_device);
            if (grc == EM_OK) {
                gpu_tris_done = 1;
            }
            if (owned_gpu) em_asm_cuda_destroy(owned_gpu);
        }
    }
#else
    (void)gpu_asm_v;
    (void)d_slab_ext;
    (void)combine_z_on_dev;
#endif

    if (!gpu_tris_done) {
        memset(tgt->A, 0, loc_elems * sizeof(em_real_t));
        memset(tgt->B, 0, loc_elems * sizeof(em_real_t));
    }

    /* 1. Triangle-Triangle (RWG-RWG) CPU path (when GPU assembly not used) */
    if (!gpu_tris_done && g->num_tris > 0 && b->num_rwg > 0) {
        int use_tri_filter = (tgt->ooc_mode || tgt->distributed);
        uint8_t *tri_r_act = NULL;
        uint8_t *tri_c_act = NULL;
        if (use_tri_filter) {
            tri_r_act = (uint8_t *)calloc(g->num_tris, sizeof(uint8_t));
            tri_c_act = (uint8_t *)calloc(g->num_tris, sizeof(uint8_t));
            if (!tri_r_act || !tri_c_act) {
                free(tri_r_act);
                free(tri_c_act);
                for (int k = 0; k < 3; ++k) free_tri_tier(&tri_tiers[k]);
                for (int k = 0; k < 2; ++k) free_seg_tier(&seg_tiers[k]);
                free_junc_rings(jrings, b->num_junc);
                return EM_ERR_ALLOC;
            }
            for (size_t p = 0; p < g->num_tris; ++p) {
                const em_tri_inc_t *inc_p = &b->tri_inc[p];
                if (inc_p->count == 0) continue;
                if (tgt->ooc_mode) {
                    tri_r_act[p] = 1u;
                    for (int im = 0; im < inc_p->count; ++im) {
                        size_t m = (size_t)inc_p->basis_idx[im];
                        if (m < tgt->col0 || m >= tgt->col1) continue;
                        size_t sn = m - tgt->col0;
                        if (!tgt->distributed ||
                            ((sn / tgt->nb) % tgt->npcol) == tgt->mycol) {
                            tri_c_act[p] = 1u;
                            break;
                        }
                    }
                } else {
                    for (int im = 0; im < inc_p->count; ++im) {
                        size_t m = (size_t)inc_p->basis_idx[im];
                        if (((m / tgt->mb) % tgt->nprow) == tgt->myrow) {
                            tri_r_act[p] = 1u;
                        }
                        if (((m / tgt->nb) % tgt->npcol) == tgt->mycol) {
                            tri_c_act[p] = 1u;
                        }
                    }
                }
            }
        }

        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t p = 0; p < g->num_tris; ++p) {
            const em_tri_inc_t *inc_p = &b->tri_inc[p];
            if (inc_p->count == 0) continue;
            if (use_tri_filter && !tri_r_act[p] && !tri_c_act[p]) continue;

            for (size_t q = p; q < g->num_tris; ++q) {
                const em_tri_inc_t *inc_q = &b->tri_inc[q];
                if (inc_q->count == 0) continue;
                if (use_tri_filter) {
                    int want_pq = (tri_r_act[p] && tri_c_act[q]);
                    int want_qp = (p != q) && (tri_r_act[q] && tri_c_act[p]);
                    if (!want_pq && !want_qp) continue;
                }

                int tier = classify_tri_pair(g, p, q, cfg->near_ratio,
                                             cfg->mid_ratio);
                const tri_tier_t *tq = &tri_tiers[tier];
                int nq = tq->n_pts;
                const vec3_t *pos_p = tq->pos + p * (size_t)nq;
                const em_real_t *aw_p = tq->aw + p * (size_t)nq;
                const vec3_t *pos_q = tq->pos + q * (size_t)nq;
                const em_real_t *aw_q = tq->aw + q * (size_t)nq;

                em_real_t loc_a[16];
                em_real_t loc_b[16];
                int np_b = inc_p->count;
                int nq_b = inc_q->count;
                int max_sz = np_b * nq_b;
                em_real_t *pa = (max_sz <= 16)
                                    ? loc_a
                                    : (em_real_t *)calloc((size_t)max_sz,
                                                          sizeof(em_real_t));
                em_real_t *pb = (max_sz <= 16)
                                    ? loc_b
                                    : (em_real_t *)calloc((size_t)max_sz,
                                                          sizeof(em_real_t));
                if (max_sz <= 16) {
                    memset(loc_a, 0, (size_t)max_sz * sizeof(em_real_t));
                    memset(loc_b, 0, (size_t)max_sz * sizeof(em_real_t));
                }

                if (tier == 0) {
                    /* Analytical Wilton 1/R inner + smooth Yukawa remainder */
                    vec3_t qv0 = g->verts[g->tris[q][0]];
                    vec3_t qv1 = g->verts[g->tris[q][1]];
                    vec3_t qv2 = g->verts[g->tris[q][2]];
                    vec3_t qn = g->tri_normals[q];

                    for (int a = 0; a < nq; ++a) {
                        vec3_t ra = pos_p[a];
                        em_real_t wa = aw_p[a];

                        em_real_t Ib = EM_R(0.0);
                        vec3_t Ia = vec3_zero();
                        em_wilton_tri_integrals(ra, qv0, qv1, qv2, qn, &Ib, &Ia);
                        Ib *= inv_4pi;
                        Ia = vec3_scale(Ia, inv_4pi);

                        /* Singular 1/R contribution */
                        for (int im = 0; im < np_b; ++im) {
                            int m = inc_p->basis_idx[im];
                            int8_t sm = inc_p->sign[im];
                            vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                            em_real_t dm =
                                (sm > 0) ? b->rwg[m].div_plus
                                         : b->rwg[m].div_minus;

                            for (int in = 0; in < nq_b; ++in) {
                                int n = inc_q->basis_idx[in];
                                int8_t sn = inc_q->sign[in];
                                const em_rwg_basis_t *rn = &b->rwg[n];
                                vec3_t v_free =
                                    g->verts[(sn > 0) ? rn->v_free_plus
                                                      : rn->v_free_minus];
                                em_real_t cn = (sn > 0) ? rn->coeff_plus
                                                        : -rn->coeff_minus;
                                em_real_t dn =
                                    (sn > 0) ? rn->div_plus : rn->div_minus;

                                vec3_t Ivec = vec3_scale(
                                    vec3_add(Ia,
                                             vec3_scale(vec3_sub(ra, v_free),
                                                        Ib)),
                                    cn);
                                pa[im * nq_b + in] += wa * vec3_dot(fm, Ivec);
                                pb[im * nq_b + in] += wa * dm * dn * Ib;
                            }
                        }

                        /* Smooth remainder (exp(-kappa*R) - 1) / (4*pi*R) */
                        for (int b_pt = 0; b_pt < nq; ++b_pt) {
                            vec3_t rb = pos_q[b_pt];
                            em_real_t R = vec3_dist(ra, rb);
                            em_real_t gw =
                                wa * aw_q[b_pt] * inv_4pi *
                                em_yukawa_smooth(R, kappa);

                            for (int im = 0; im < np_b; ++im) {
                                int m = inc_p->basis_idx[im];
                                int8_t sm = inc_p->sign[im];
                                vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                                em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                        : b->rwg[m].div_minus;
                                for (int in = 0; in < nq_b; ++in) {
                                    int n = inc_q->basis_idx[in];
                                    int8_t sn = inc_q->sign[in];
                                    vec3_t fn =
                                        em_rwg_eval(g, &b->rwg[n], sn, rb);
                                    em_real_t dn = (sn > 0) ? b->rwg[n].div_plus
                                                            : b->rwg[n].div_minus;
                                    pa[im * nq_b + in] +=
                                        gw * vec3_dot(fm, fn);
                                    pb[im * nq_b + in] += gw * dm * dn;
                                }
                            }
                        }
                    }
                } else {
                    /* Non-singular mid/far triangle pair */
                    for (int a = 0; a < nq; ++a) {
                        vec3_t ra = pos_p[a];
                        em_real_t wa = aw_p[a];
                        for (int b_pt = 0; b_pt < nq; ++b_pt) {
                            vec3_t rb = pos_q[b_pt];
                            em_real_t R = vec3_dist(ra, rb);
                            em_real_t gw = wa * aw_q[b_pt] * inv_4pi *
                                           EM_EXP(-kappa * R) / R;
                            for (int im = 0; im < np_b; ++im) {
                                int m = inc_p->basis_idx[im];
                                int8_t sm = inc_p->sign[im];
                                vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                                em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                        : b->rwg[m].div_minus;
                                for (int in = 0; in < nq_b; ++in) {
                                    int n = inc_q->basis_idx[in];
                                    int8_t sn = inc_q->sign[in];
                                    vec3_t fn =
                                        em_rwg_eval(g, &b->rwg[n], sn, rb);
                                    em_real_t dn = (sn > 0) ? b->rwg[n].div_plus
                                                            : b->rwg[n].div_minus;
                                    pa[im * nq_b + in] +=
                                        gw * vec3_dot(fm, fn);
                                    pb[im * nq_b + in] += gw * dm * dn;
                                }
                            }
                        }
                    }
                }

                /* Scatter into global symmetric column-major alpha & beta */
                if (p == q) {
                    for (int im = 0; im < np_b; ++im) {
                        int m = inc_p->basis_idx[im];
                        for (int in = im; in < nq_b; ++in) {
                            int n = inc_q->basis_idx[in];
                            em_real_t da = EM_R(0.5) * (pa[im * nq_b + in] +
                                                        pa[in * nq_b + im]);
                            em_real_t db = EM_R(0.5) * (pb[im * nq_b + in] +
                                                        pb[in * nq_b + im]);
                            scatter_sym(tgt, (size_t)m, (size_t)n, da, db);
                        }
                    }
                } else {
                    for (int im = 0; im < np_b; ++im) {
                        int m = inc_p->basis_idx[im];
                        for (int in = 0; in < nq_b; ++in) {
                            int n = inc_q->basis_idx[in];
                            scatter_pair_both(tgt, (size_t)m, (size_t)n,
                                              pa[im * nq_b + in],
                                              pb[im * nq_b + in]);
                        }
                    }
                }

                if (max_sz > 16) {
                    free(pa);
                    free(pb);
                }
            }
        }
        free(tri_r_act);
        free(tri_c_act);
    }

    /* 2. Segment-Segment (WIRE & JUNCTION wire halves) */
    if (g->num_segs > 0 && (b->num_wire > 0 || b->num_junc > 0)) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t u = 0; u < g->num_segs; ++u) {
            const em_seg_inc_t *inc_u = &b->seg_inc[u];
            if (inc_u->count == 0) continue;

            for (size_t v = u; v < g->num_segs; ++v) {
                const em_seg_inc_t *inc_v = &b->seg_inc[v];
                if (inc_v->count == 0) continue;

                int near = is_seg_pair_near(g, u, v, cfg->near_ratio);
                const seg_tier_t *st = &seg_tiers[near ? 0 : 1];
                int nq = st->n_pts;
                const vec3_t *pos_u = st->pos + u * (size_t)nq;
                const em_real_t *lw_u = st->lw + u * (size_t)nq;
                const vec3_t *pos_v = st->pos + v * (size_t)nq;
                const em_real_t *lw_v = st->lw + v * (size_t)nq;

                em_real_t a_eff = EM_SQRT(
                    EM_R(0.5) * (g->segs[u].radius * g->segs[u].radius +
                                 g->segs[v].radius * g->segs[v].radius));
                em_real_t a2 = a_eff * a_eff;

                int nu_b = inc_u->count;
                int nv_b = inc_v->count;
                em_real_t loc_a[16], loc_b[16];
                int max_sz = nu_b * nv_b;
                em_real_t *pa = (max_sz <= 16)
                                    ? loc_a
                                    : (em_real_t *)calloc((size_t)max_sz,
                                                          sizeof(em_real_t));
                em_real_t *pb = (max_sz <= 16)
                                    ? loc_b
                                    : (em_real_t *)calloc((size_t)max_sz,
                                                          sizeof(em_real_t));
                if (max_sz <= 16) {
                    memset(loc_a, 0, (size_t)max_sz * sizeof(em_real_t));
                    memset(loc_b, 0, (size_t)max_sz * sizeof(em_real_t));
                }

                if (near) {
                    vec3_t r0_v = g->verts[g->segs[v].v[0]];
                    vec3_t tv = g->segs[v].tangent;
                    em_real_t Lv = g->segs[v].length;

                    for (int a = 0; a < nq; ++a) {
                        vec3_t ra = pos_u[a];
                        em_real_t wa = lw_u[a];

                        em_real_t I0 = EM_R(0.0), I1 = EM_R(0.0);
                        em_wire_line_integrals(ra, r0_v, tv, Lv, a_eff, &I0,
                                               &I1);
                        I0 *= inv_4pi;
                        I1 *= inv_4pi;

                        for (int im = 0; im < nu_b; ++im) {
                            int m = inc_u->basis_idx[im];
                            int8_t sm = inc_u->sign[im];
                            vec3_t fm = em_seg_basis_eval(g, b, m, sm, ra);
                            em_real_t dm = em_seg_basis_div(b, m, sm);
                            for (int in = 0; in < nv_b; ++in) {
                                int n = inc_v->basis_idx[in];
                                int8_t sn = inc_v->sign[in];
                                vec3_t Ivec = seg_basis_wilton_vec(
                                    g, b, v, n, sn, I0, I1);
                                em_real_t dn = em_seg_basis_div(b, n, sn);
                                pa[im * nv_b + in] += wa * vec3_dot(fm, Ivec);
                                pb[im * nv_b + in] += wa * dm * dn * I0;
                            }
                        }

                        for (int b_pt = 0; b_pt < nq; ++b_pt) {
                            vec3_t rb = pos_v[b_pt];
                            em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + a2);
                            em_real_t gw = wa * lw_v[b_pt] * inv_4pi *
                                           em_yukawa_smooth(R, kappa);
                            for (int im = 0; im < nu_b; ++im) {
                                int m = inc_u->basis_idx[im];
                                int8_t sm = inc_u->sign[im];
                                vec3_t fm = em_seg_basis_eval(g, b, m, sm, ra);
                                em_real_t dm = em_seg_basis_div(b, m, sm);
                                for (int in = 0; in < nv_b; ++in) {
                                    int n = inc_v->basis_idx[in];
                                    int8_t sn = inc_v->sign[in];
                                    vec3_t fn =
                                        em_seg_basis_eval(g, b, n, sn, rb);
                                    em_real_t dn = em_seg_basis_div(b, n, sn);
                                    pa[im * nv_b + in] +=
                                        gw * vec3_dot(fm, fn);
                                    pb[im * nv_b + in] += gw * dm * dn;
                                }
                            }
                        }
                    }
                } else {
                    for (int a = 0; a < nq; ++a) {
                        vec3_t ra = pos_u[a];
                        em_real_t wa = lw_u[a];
                        for (int b_pt = 0; b_pt < nq; ++b_pt) {
                            vec3_t rb = pos_v[b_pt];
                            em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + a2);
                            em_real_t gw = wa * lw_v[b_pt] * inv_4pi *
                                           EM_EXP(-kappa * R) / R;
                            for (int im = 0; im < nu_b; ++im) {
                                int m = inc_u->basis_idx[im];
                                int8_t sm = inc_u->sign[im];
                                vec3_t fm = em_seg_basis_eval(g, b, m, sm, ra);
                                em_real_t dm = em_seg_basis_div(b, m, sm);
                                for (int in = 0; in < nv_b; ++in) {
                                    int n = inc_v->basis_idx[in];
                                    int8_t sn = inc_v->sign[in];
                                    vec3_t fn =
                                        em_seg_basis_eval(g, b, n, sn, rb);
                                    em_real_t dn = em_seg_basis_div(b, n, sn);
                                    pa[im * nv_b + in] +=
                                        gw * vec3_dot(fm, fn);
                                    pb[im * nv_b + in] += gw * dm * dn;
                                }
                            }
                        }
                    }
                }

                if (u == v) {
                    for (int im = 0; im < nu_b; ++im) {
                        int m = inc_u->basis_idx[im];
                        for (int in = im; in < nv_b; ++in) {
                            int n = inc_v->basis_idx[in];
                            em_real_t da = EM_R(0.5) * (pa[im * nv_b + in] +
                                                        pa[in * nv_b + im]);
                            em_real_t db = EM_R(0.5) * (pb[im * nv_b + in] +
                                                        pb[in * nv_b + im]);
                            scatter_sym(tgt, (size_t)m, (size_t)n, da, db);
                        }
                    }
                } else {
                    for (int im = 0; im < nu_b; ++im) {
                        int m = inc_u->basis_idx[im];
                        for (int in = 0; in < nv_b; ++in) {
                            int n = inc_v->basis_idx[in];
                            scatter_pair_both(tgt, (size_t)m, (size_t)n,
                                              pa[im * nv_b + in],
                                              pb[im * nv_b + in]);
                        }
                    }
                }

                if (max_sz > 16) {
                    free(pa);
                    free(pb);
                }
            }
        }
    }

    /* 3. Triangle-Segment (RWG <-> WIRE / JUNCTION wire half) */
    if (g->num_tris > 0 && g->num_segs > 0 && b->num_rwg > 0 &&
        (b->num_wire > 0 || b->num_junc > 0)) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t p = 0; p < g->num_tris; ++p) {
            const em_tri_inc_t *inc_p = &b->tri_inc[p];
            if (inc_p->count == 0) continue;

            for (size_t v = 0; v < g->num_segs; ++v) {
                const em_seg_inc_t *inc_v = &b->seg_inc[v];
                if (inc_v->count == 0) continue;

                int tier = classify_tri_seg(g, p, v, cfg->near_ratio,
                                            cfg->mid_ratio);
                const tri_tier_t *tt = &tri_tiers[tier];
                const seg_tier_t *st = &seg_tiers[(tier == 0) ? 0 : 1];
                int nqp = tt->n_pts;
                int nqv = st->n_pts;
                const vec3_t *pos_p = tt->pos + p * (size_t)nqp;
                const em_real_t *aw_p = tt->aw + p * (size_t)nqp;
                const vec3_t *pos_v = st->pos + v * (size_t)nqv;
                const em_real_t *lw_v = st->lw + v * (size_t)nqv;
                em_real_t av = g->segs[v].radius;
                em_real_t av2 = av * av;

                int np_b = inc_p->count;
                int nv_b = inc_v->count;
                em_real_t loc_a[16], loc_b[16];
                int max_sz = np_b * nv_b;
                em_real_t *pa = (max_sz <= 16)
                                    ? loc_a
                                    : (em_real_t *)calloc((size_t)max_sz,
                                                          sizeof(em_real_t));
                em_real_t *pb = (max_sz <= 16)
                                    ? loc_b
                                    : (em_real_t *)calloc((size_t)max_sz,
                                                          sizeof(em_real_t));
                if (max_sz <= 16) {
                    memset(loc_a, 0, (size_t)max_sz * sizeof(em_real_t));
                    memset(loc_b, 0, (size_t)max_sz * sizeof(em_real_t));
                }

                if (tier == 0) {
                    vec3_t r0_v = g->verts[g->segs[v].v[0]];
                    vec3_t tv = g->segs[v].tangent;
                    em_real_t Lv = g->segs[v].length;

                    for (int a = 0; a < nqp; ++a) {
                        vec3_t ra = pos_p[a];
                        em_real_t wa = aw_p[a];
                        em_real_t I0 = EM_R(0.0), I1 = EM_R(0.0);
                        em_wire_line_integrals(ra, r0_v, tv, Lv, av, &I0, &I1);
                        I0 *= inv_4pi;
                        I1 *= inv_4pi;

                        for (int im = 0; im < np_b; ++im) {
                            int m = inc_p->basis_idx[im];
                            int8_t sm = inc_p->sign[im];
                            vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                            em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                    : b->rwg[m].div_minus;
                            for (int in = 0; in < nv_b; ++in) {
                                int n = inc_v->basis_idx[in];
                                int8_t sn = inc_v->sign[in];
                                vec3_t Ivec = seg_basis_wilton_vec(
                                    g, b, v, n, sn, I0, I1);
                                em_real_t dn = em_seg_basis_div(b, n, sn);
                                pa[im * nv_b + in] += wa * vec3_dot(fm, Ivec);
                                pb[im * nv_b + in] += wa * dm * dn * I0;
                            }
                        }

                        for (int b_pt = 0; b_pt < nqv; ++b_pt) {
                            vec3_t rb = pos_v[b_pt];
                            em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + av2);
                            em_real_t gw = wa * lw_v[b_pt] * inv_4pi *
                                           em_yukawa_smooth(R, kappa);
                            for (int im = 0; im < np_b; ++im) {
                                int m = inc_p->basis_idx[im];
                                int8_t sm = inc_p->sign[im];
                                vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                                em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                        : b->rwg[m].div_minus;
                                for (int in = 0; in < nv_b; ++in) {
                                    int n = inc_v->basis_idx[in];
                                    int8_t sn = inc_v->sign[in];
                                    vec3_t fn =
                                        em_seg_basis_eval(g, b, n, sn, rb);
                                    em_real_t dn = em_seg_basis_div(b, n, sn);
                                    pa[im * nv_b + in] +=
                                        gw * vec3_dot(fm, fn);
                                    pb[im * nv_b + in] += gw * dm * dn;
                                }
                            }
                        }
                    }
                } else {
                    for (int a = 0; a < nqp; ++a) {
                        vec3_t ra = pos_p[a];
                        em_real_t wa = aw_p[a];
                        for (int b_pt = 0; b_pt < nqv; ++b_pt) {
                            vec3_t rb = pos_v[b_pt];
                            em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + av2);
                            em_real_t gw = wa * lw_v[b_pt] * inv_4pi *
                                           EM_EXP(-kappa * R) / R;
                            for (int im = 0; im < np_b; ++im) {
                                int m = inc_p->basis_idx[im];
                                int8_t sm = inc_p->sign[im];
                                vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                                em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                        : b->rwg[m].div_minus;
                                for (int in = 0; in < nv_b; ++in) {
                                    int n = inc_v->basis_idx[in];
                                    int8_t sn = inc_v->sign[in];
                                    vec3_t fn =
                                        em_seg_basis_eval(g, b, n, sn, rb);
                                    em_real_t dn = em_seg_basis_div(b, n, sn);
                                    pa[im * nv_b + in] +=
                                        gw * vec3_dot(fm, fn);
                                    pb[im * nv_b + in] += gw * dm * dn;
                                }
                            }
                        }
                    }
                }

                for (int im = 0; im < np_b; ++im) {
                    int m = inc_p->basis_idx[im];
                    for (int in = 0; in < nv_b; ++in) {
                        int n = inc_v->basis_idx[in];
                        scatter_sym(tgt, (size_t)m, (size_t)n,
                                    pa[im * nv_b + in], pb[im * nv_b + in]);
                    }
                }
                if (max_sz > 16) {
                    free(pa);
                    free(pb);
                }
            }
        }
    }

    /* 4. Connected Wire-to-Surface Junction Surface Attachment Rings */
    if (b->num_junc > 0) {
        size_t j_offset = b->num_rwg + b->num_wire;

        /* 4a. Jsurf <-> Tri (RWG) */
        if (g->num_tris > 0 && b->num_rwg > 0) {
            for (size_t j = 0; j < b->num_junc; ++j) {
                size_t m_junc = j_offset + j;
                const junc_ring_pts_t *jr = &jrings[j];
                vec3_t vj = b->junc[j].junc_pos;

                #pragma omp parallel for schedule(dynamic, 4)
                for (size_t q = 0; q < g->num_tris; ++q) {
                    const em_tri_inc_t *inc_q = &b->tri_inc[q];
                    if (inc_q->count == 0) continue;

                    em_real_t dist = vec3_dist(vj, g->tri_centroids[q]);
                    int near =
                        (dist < (cfg->near_ratio + EM_R(1.5)) * g->tri_h[q]);
                    const tri_tier_t *tq = &tri_tiers[near ? 0 : 2];
                    int nq = tq->n_pts;
                    const vec3_t *pos_q = tq->pos + q * (size_t)nq;
                    const em_real_t *aw_q = tq->aw + q * (size_t)nq;

                    int nq_b = inc_q->count;
                    em_real_t loc_a[8] = {0}, loc_b[8] = {0};
                    em_real_t *pa =
                        (nq_b <= 8)
                            ? loc_a
                            : (em_real_t *)calloc((size_t)nq_b,
                                                  sizeof(em_real_t));
                    em_real_t *pb =
                        (nq_b <= 8)
                            ? loc_b
                            : (em_real_t *)calloc((size_t)nq_b,
                                                  sizeof(em_real_t));

                    if (near) {
                        vec3_t qv0 = g->verts[g->tris[q][0]];
                        vec3_t qv1 = g->verts[g->tris[q][1]];
                        vec3_t qv2 = g->verts[g->tris[q][2]];
                        vec3_t qn = g->tri_normals[q];

                        for (int a = 0; a < jr->n_pts; ++a) {
                            vec3_t ra = jr->pos[a];
                            vec3_t fja = jr->f_dS[a];
                            em_real_t dja = jr->div_dS[a];

                            em_real_t Ib = EM_R(0.0);
                            vec3_t Ia = vec3_zero();
                            em_wilton_tri_integrals(ra, qv0, qv1, qv2, qn, &Ib,
                                                    &Ia);
                            Ib *= inv_4pi;
                            Ia = vec3_scale(Ia, inv_4pi);

                            for (int in = 0; in < nq_b; ++in) {
                                int n = inc_q->basis_idx[in];
                                int8_t sn = inc_q->sign[in];
                                const em_rwg_basis_t *rn = &b->rwg[n];
                                vec3_t v_free =
                                    g->verts[(sn > 0) ? rn->v_free_plus
                                                      : rn->v_free_minus];
                                em_real_t cn = (sn > 0) ? rn->coeff_plus
                                                        : -rn->coeff_minus;
                                em_real_t dn =
                                    (sn > 0) ? rn->div_plus : rn->div_minus;
                                vec3_t Ivec = vec3_scale(
                                    vec3_add(Ia,
                                             vec3_scale(vec3_sub(ra, v_free),
                                                        Ib)),
                                    cn);
                                pa[in] += vec3_dot(fja, Ivec);
                                pb[in] += dja * dn * Ib;
                            }

                            for (int b_pt = 0; b_pt < nq; ++b_pt) {
                                vec3_t rb = pos_q[b_pt];
                                em_real_t R = vec3_dist(ra, rb);
                                em_real_t gw = aw_q[b_pt] * inv_4pi *
                                               em_yukawa_smooth(R, kappa);
                                for (int in = 0; in < nq_b; ++in) {
                                    int n = inc_q->basis_idx[in];
                                    int8_t sn = inc_q->sign[in];
                                    vec3_t fn =
                                        em_rwg_eval(g, &b->rwg[n], sn, rb);
                                    em_real_t dn = (sn > 0) ? b->rwg[n].div_plus
                                                            : b->rwg[n].div_minus;
                                    pa[in] += gw * vec3_dot(fja, fn);
                                    pb[in] += gw * dja * dn;
                                }
                            }
                        }
                    } else {
                        for (int a = 0; a < jr->n_pts; ++a) {
                            vec3_t ra = jr->pos[a];
                            vec3_t fja = jr->f_dS[a];
                            em_real_t dja = jr->div_dS[a];
                            for (int b_pt = 0; b_pt < nq; ++b_pt) {
                                vec3_t rb = pos_q[b_pt];
                                em_real_t R = vec3_dist(ra, rb);
                                em_real_t gw = aw_q[b_pt] * inv_4pi *
                                               EM_EXP(-kappa * R) / R;
                                for (int in = 0; in < nq_b; ++in) {
                                    int n = inc_q->basis_idx[in];
                                    int8_t sn = inc_q->sign[in];
                                    vec3_t fn =
                                        em_rwg_eval(g, &b->rwg[n], sn, rb);
                                    em_real_t dn = (sn > 0) ? b->rwg[n].div_plus
                                                            : b->rwg[n].div_minus;
                                    pa[in] += gw * vec3_dot(fja, fn);
                                    pb[in] += gw * dja * dn;
                                }
                            }
                        }
                    }

                    for (int in = 0; in < nq_b; ++in) {
                        int n = inc_q->basis_idx[in];
                        scatter_sym(tgt, m_junc, (size_t)n, pa[in], pb[in]);
                    }
                    if (nq_b > 8) {
                        free(pa);
                        free(pb);
                    }
                }
            }
        }

        /* 4b. Jsurf <-> Seg (all WIRE bases AND JUNCTION wire halves!) */
        for (size_t j = 0; j < b->num_junc; ++j) {
            size_t m_junc = j_offset + j;
            const junc_ring_pts_t *jr = &jrings[j];
            vec3_t vj = b->junc[j].junc_pos;

            for (size_t v = 0; v < g->num_segs; ++v) {
                const em_seg_inc_t *inc_v = &b->seg_inc[v];
                if (inc_v->count == 0) continue;

                em_real_t dist = vec3_dist(vj, g->segs[v].midpoint);
                int near =
                    (dist <
                     (cfg->near_ratio + EM_R(1.5)) * g->segs[v].length) ||
                    ((int)v == b->junc[j].seg_idx);
                const seg_tier_t *st = &seg_tiers[near ? 0 : 1];
                int nqv = st->n_pts;
                const vec3_t *pos_v = st->pos + v * (size_t)nqv;
                const em_real_t *lw_v = st->lw + v * (size_t)nqv;
                em_real_t av = g->segs[v].radius;
                em_real_t av2 = av * av;

                int nv_b = inc_v->count;
                em_real_t loc_a[8] = {0}, loc_b[8] = {0};
                em_real_t *pa =
                    (nv_b <= 8)
                        ? loc_a
                        : (em_real_t *)calloc((size_t)nv_b, sizeof(em_real_t));
                em_real_t *pb =
                    (nv_b <= 8)
                        ? loc_b
                        : (em_real_t *)calloc((size_t)nv_b, sizeof(em_real_t));

                if (near) {
                    vec3_t r0_v = g->verts[g->segs[v].v[0]];
                    vec3_t tv = g->segs[v].tangent;
                    em_real_t Lv = g->segs[v].length;

                    for (int a = 0; a < jr->n_pts; ++a) {
                        vec3_t ra = jr->pos[a];
                        vec3_t fja = jr->f_dS[a];
                        em_real_t dja = jr->div_dS[a];

                        em_real_t I0 = EM_R(0.0), I1 = EM_R(0.0);
                        em_wire_line_integrals(ra, r0_v, tv, Lv, av, &I0, &I1);
                        I0 *= inv_4pi;
                        I1 *= inv_4pi;

                        for (int in = 0; in < nv_b; ++in) {
                            int n = inc_v->basis_idx[in];
                            int8_t sn = inc_v->sign[in];
                            vec3_t Ivec =
                                seg_basis_wilton_vec(g, b, v, n, sn, I0, I1);
                            em_real_t dn = em_seg_basis_div(b, n, sn);
                            pa[in] += vec3_dot(fja, Ivec);
                            pb[in] += dja * dn * I0;
                        }

                        for (int b_pt = 0; b_pt < nqv; ++b_pt) {
                            vec3_t rb = pos_v[b_pt];
                            em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + av2);
                            em_real_t gw = lw_v[b_pt] * inv_4pi *
                                           em_yukawa_smooth(R, kappa);
                            for (int in = 0; in < nv_b; ++in) {
                                int n = inc_v->basis_idx[in];
                                int8_t sn = inc_v->sign[in];
                                vec3_t fn =
                                    em_seg_basis_eval(g, b, n, sn, rb);
                                em_real_t dn = em_seg_basis_div(b, n, sn);
                                pa[in] += gw * vec3_dot(fja, fn);
                                pb[in] += gw * dja * dn;
                            }
                        }
                    }
                } else {
                    for (int a = 0; a < jr->n_pts; ++a) {
                        vec3_t ra = jr->pos[a];
                        vec3_t fja = jr->f_dS[a];
                        em_real_t dja = jr->div_dS[a];
                        for (int b_pt = 0; b_pt < nqv; ++b_pt) {
                            vec3_t rb = pos_v[b_pt];
                            em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + av2);
                            em_real_t gw = lw_v[b_pt] * inv_4pi *
                                           EM_EXP(-kappa * R) / R;
                            for (int in = 0; in < nv_b; ++in) {
                                int n = inc_v->basis_idx[in];
                                int8_t sn = inc_v->sign[in];
                                vec3_t fn =
                                    em_seg_basis_eval(g, b, n, sn, rb);
                                em_real_t dn = em_seg_basis_div(b, n, sn);
                                pa[in] += gw * vec3_dot(fja, fn);
                                pb[in] += gw * dja * dn;
                            }
                        }
                    }
                }

                for (int in = 0; in < nv_b; ++in) {
                    size_t n = (size_t)inc_v->basis_idx[in];
                    /*
                     * Note: when n == m_junc, <f_J^surf, f_J^wire> AND
                     * <f_J^wire, f_J^surf> BOTH contribute to the diagonal!
                     */
                    if (n == m_junc) {
                        scatter_pair_both(tgt, m_junc, m_junc, pa[in], pb[in]);
                    } else {
                        scatter_sym(tgt, m_junc, n, pa[in], pb[in]);
                    }
                }
                if (nv_b > 8) {
                    free(pa);
                    free(pb);
                }
            }
        }

        /*
         * 4c. Jsurf <-> Jsurf:
         *   - Self-junction (j1 == j2): exact analytical radial 1/R_a ray
         *     integration (I0, I1, I2) + split-angle quadratic grading at t2=t1
         *     on same triangle + smooth Yukawa remainder (converges to 5 digits
         *     at duffy=8 even for tiny wire radius a/h ~ 1e-3).
         *   - Distinct junctions (j1 < j2): standard regularized Yukawa kernel.
         */
        em_line_quad_t jgl;
        int jgl_rc = em_line_quad_create(
            cfg->quad_junc_duffy > 0 ? cfg->quad_junc_duffy : 8, &jgl);
        if (jgl_rc != EM_OK) {
            for (int k = 0; k < 3; ++k) free_tri_tier(&tri_tiers[k]);
            for (int k = 0; k < 2; ++k) free_seg_tier(&seg_tiers[k]);
            free_junc_rings(jrings, b->num_junc);
            return jgl_rc;
        }

        for (size_t j1 = 0; j1 < b->num_junc; ++j1) {
            const junc_ring_pts_t *r1 = &jrings[j1];
            const em_junc_basis_t *jb1 = &b->junc[j1];
            em_real_t a1 = jb1->wire_radius;

            /* Self-junction: analytical radial 1/R_a + smooth Yukawa remainder */
            {
                em_real_t reg2 = a1 * a1;
                vec3_t vj = jb1->junc_pos;
                em_real_t sum_a = EM_R(0.0);
                em_real_t sum_b = EM_R(0.0);
                int gln = jgl.n;

                #pragma omp parallel for reduction(+:sum_a, sum_b) schedule(static)
                for (int a = 0; a < r1->n_pts; ++a) {
                    int k1 = a / (gln * gln);
                    int rem = a % (gln * gln);
                    int it1 = rem / gln;
                    em_real_t t1 = jgl.x[it1];
                    vec3_t ra = r1->pos[a];
                    vec3_t fa = r1->f_dS[a];
                    em_real_t da = r1->div_dS[a];

                    /* Analytical 1/R_a inner integration over all ring triangles */
                    for (int k2 = 0; k2 < jb1->num_tris; ++k2) {
                        const em_junc_tri_t *jt2 = &jb1->tris[k2];
                        vec3_t d1b = vec3_sub(g->verts[jt2->v_opp[0]], vj);
                        vec3_t d2b = vec3_sub(g->verts[jt2->v_opp[1]], vj);
                        em_real_t cv2 = EM_R(-2.0) * jt2->area / jb1->theta_sum;
                        em_real_t cd2 = EM_R(4.0) * jt2->area / jb1->theta_sum;

                        if (k1 == k2) {
                            for (int q = 0; q < gln; ++q) {
                                em_real_t v = jgl.x[q];
                                em_real_t dv = EM_R(2.0) * v * jgl.w[q];
                                junc_eval_ray_t2(
                                    ra, fa, da, vj, d1b, d2b, cv2, cd2, a1,
                                    inv_4pi, t1 * (EM_R(1.0) - v * v), t1 * dv,
                                    &sum_a, &sum_b);
                                junc_eval_ray_t2(
                                    ra, fa, da, vj, d1b, d2b, cv2, cd2, a1,
                                    inv_4pi, t1 + (EM_R(1.0) - t1) * v * v,
                                    (EM_R(1.0) - t1) * dv, &sum_a, &sum_b);
                            }
                        } else {
                            for (int it2 = 0; it2 < gln; ++it2) {
                                junc_eval_ray_t2(ra, fa, da, vj, d1b, d2b, cv2,
                                                 cd2, a1, inv_4pi, jgl.x[it2],
                                                 jgl.w[it2], &sum_a, &sum_b);
                            }
                        }
                    }

                    /* Smooth Yukawa remainder (exp(-kappa*R_a) - 1) / (4*pi*R_a) */
                    for (int b_pt = 0; b_pt < r1->n_pts; ++b_pt) {
                        em_real_t R =
                            EM_SQRT(vec3_dist2(ra, r1->pos[b_pt]) + reg2);
                        em_real_t gval = inv_4pi * em_yukawa_smooth(R, kappa);
                        sum_a += gval * vec3_dot(fa, r1->f_dS[b_pt]);
                        sum_b += gval * da * r1->div_dS[b_pt];
                    }
                }
                scatter_sym(tgt, j_offset + j1, j_offset + j1, sum_a, sum_b);
            }

            /* Distinct junctions j1 < j2 */
            for (size_t j2 = j1 + 1; j2 < b->num_junc; ++j2) {
                const junc_ring_pts_t *r2 = &jrings[j2];
                em_real_t a2 = b->junc[j2].wire_radius;
                em_real_t reg2 = EM_R(0.5) * (a1 * a1 + a2 * a2);

                em_real_t sum_a = EM_R(0.0);
                em_real_t sum_b = EM_R(0.0);
                #pragma omp parallel for reduction(+:sum_a, sum_b) schedule(static)
                for (int a = 0; a < r1->n_pts; ++a) {
                    vec3_t ra = r1->pos[a];
                    vec3_t fa = r1->f_dS[a];
                    em_real_t da = r1->div_dS[a];
                    for (int b_pt = 0; b_pt < r2->n_pts; ++b_pt) {
                        em_real_t R =
                            EM_SQRT(vec3_dist2(ra, r2->pos[b_pt]) + reg2);
                        em_real_t gval = inv_4pi * EM_EXP(-kappa * R) / R;
                        sum_a += gval * vec3_dot(fa, r2->f_dS[b_pt]);
                        sum_b += gval * da * r2->div_dS[b_pt];
                    }
                }
                scatter_sym(tgt, j_offset + j1, j_offset + j2, sum_a, sum_b);
            }
        }
        em_line_quad_free(&jgl);
    }

    if (Z_out && loc_elems > 0) {
        em_real_t c_a = EM_R(0.25) * (s * EM_MU0) * s;
        em_real_t c_b = EM_R(1.0) / EM_EPS0;
        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < loc_elems; ++idx) {
            Z_out[idx] = c_a * tgt->A[idx] + c_b * tgt->B[idx];
        }
    }

    for (int k = 0; k < 3; ++k) free_tri_tier(&tri_tiers[k]);
    for (int k = 0; k < 2; ++k) free_seg_tier(&seg_tiers[k]);
    free_junc_rings(jrings, b->num_junc);
    return EM_OK;
}

int em_mod_assemble_matrices(const em_geom_t *g, const em_basis_set_t *b,
                             const em_mod_config_t *cfg, em_real_t s,
                             em_real_t *alpha_colmajor,
                             em_real_t *beta_colmajor,
                             em_real_t *Z_colmajor) {
    if (!g || !b || !cfg || !alpha_colmajor || !beta_colmajor) {
        return EM_ERR_INVALID_ARG;
    }
    mat_target_t tgt;
    memset(&tgt, 0, sizeof(tgt));
    tgt.A = alpha_colmajor;
    tgt.B = beta_colmajor;
    tgt.N = b->num_total;
    tgt.distributed = 0;
    return assemble_matrices_into(g, b, cfg, s, &tgt, Z_colmajor, NULL, NULL, 0, NULL);
}

/* ---------------- Phase 2: Fused Non-Singular MOD Marching ---------------- */

typedef struct {
    int max_deg;
    em_real_t *inv_k; /* 1 / k */
    em_real_t *c1_k;  /* (2k - 1) / k */
    em_real_t *c2_k;  /* (k - 1) / k */
} lag_recur_table_t;

static int build_lag_recur_table(int max_deg, lag_recur_table_t *tbl) {
    size_t cnt = (size_t)(max_deg + 1);
    tbl->max_deg = max_deg;
    tbl->inv_k = (em_real_t *)calloc(cnt, sizeof(em_real_t));
    tbl->c1_k = (em_real_t *)calloc(cnt, sizeof(em_real_t));
    tbl->c2_k = (em_real_t *)calloc(cnt, sizeof(em_real_t));
    if (!tbl->inv_k || !tbl->c1_k || !tbl->c2_k) {
        free(tbl->inv_k); free(tbl->c1_k); free(tbl->c2_k);
        tbl->inv_k = tbl->c1_k = tbl->c2_k = NULL;
        return EM_ERR_ALLOC;
    }
    for (int k = 1; k <= max_deg; ++k) {
        double dk = (double)k;
        tbl->inv_k[k] = EM_R(1.0 / dk);
        tbl->c1_k[k] = EM_R((2.0 * dk - 1.0) / dk);
        tbl->c2_k[k] = EM_R((dk - 1.0) / dk);
    }
    return EM_OK;
}

static void free_lag_recur_table(lag_recur_table_t *tbl) {
    free(tbl->inv_k);
    free(tbl->c1_k);
    free(tbl->c2_k);
    tbl->inv_k = tbl->c1_k = tbl->c2_k = NULL;
}

typedef struct {
    size_t *near_ptr;
    uint32_t *near_idx;
    size_t nnz_near;
    size_t *mid_ptr;
    uint32_t *mid_idx;
    size_t nnz_mid;
} tri_csr_tiers_t;

static int build_tri_csr_tiers(const em_geom_t *g, const em_basis_set_t *b,
                               em_real_t near_ratio, em_real_t mid_ratio,
                               tri_csr_tiers_t *out) {
    memset(out, 0, sizeof(*out));
    size_t nt = g->num_tris;
    out->near_ptr = (size_t *)calloc(nt + 1, sizeof(size_t));
    out->mid_ptr = (size_t *)calloc(nt + 1, sizeof(size_t));
    if (!out->near_ptr || !out->mid_ptr) return EM_ERR_ALLOC;

    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < nt; ++p) {
        if (b->tri_inc[p].count == 0) continue;
        size_t cn = 0, cm = 0;
        for (size_t q = 0; q < nt; ++q) {
            if (b->tri_inc[q].count == 0) continue;
            int tier = classify_tri_pair(g, p, q, near_ratio, mid_ratio);
            if (tier == 0) ++cn;
            else if (tier == 1) ++cm;
        }
        out->near_ptr[p + 1] = cn;
        out->mid_ptr[p + 1] = cm;
    }
    for (size_t p = 0; p < nt; ++p) {
        out->near_ptr[p + 1] += out->near_ptr[p];
        out->mid_ptr[p + 1] += out->mid_ptr[p];
    }
    out->nnz_near = out->near_ptr[nt];
    out->nnz_mid = out->mid_ptr[nt];
    if (out->nnz_near > 0) {
        out->near_idx = (uint32_t *)malloc(out->nnz_near * sizeof(uint32_t));
        if (!out->near_idx) return EM_ERR_ALLOC;
    }
    if (out->nnz_mid > 0) {
        out->mid_idx = (uint32_t *)malloc(out->nnz_mid * sizeof(uint32_t));
        if (!out->mid_idx) return EM_ERR_ALLOC;
    }

    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < nt; ++p) {
        if (b->tri_inc[p].count == 0) continue;
        size_t kn = out->near_ptr[p];
        size_t km = out->mid_ptr[p];
        for (size_t q = 0; q < nt; ++q) {
            if (b->tri_inc[q].count == 0) continue;
            int tier = classify_tri_pair(g, p, q, near_ratio, mid_ratio);
            if (tier == 0) out->near_idx[kn++] = (uint32_t)q;
            else if (tier == 1) out->mid_idx[km++] = (uint32_t)q;
        }
    }
    return EM_OK;
}

static void free_tri_csr_tiers(tri_csr_tiers_t *t) {
    free(t->near_ptr);
    free(t->near_idx);
    free(t->mid_ptr);
    free(t->mid_idx);
    memset(t, 0, sizeof(*t));
}

/*
 * Division-free element-major (degree-contiguous) SoA single-pair Laguerre
 * accumulator:
 *   Ex_pt = Ex_tri[tier] + pt_idx * deg_count (contiguous in j = 0..i-1)
 *   D_q   = D_tri_q      + q_tri  * deg_count (contiguous in j = 0..i-1)
 */
static inline void accum_lag_pair_qmaj(
    em_real_t R, em_real_t s, int i, em_real_t weight,
    const em_real_t *Ex_pt, const em_real_t *Ey_pt, const em_real_t *Ez_pt,
    const em_real_t *D_q, const lag_recur_table_t *tbl,
    em_real_t *Wx_acc, em_real_t *Wy_acc, em_real_t *Wz_acc,
    em_real_t *S_acc) {
    em_real_t x = (s / EM_C0) * R;
    em_real_t wx = EM_R(0.0), wy = EM_R(0.0), wz = EM_R(0.0), sc = EM_R(0.0);
    const em_real_t *inv_k = tbl->inv_k;
    const em_real_t *c1_k = tbl->c1_k;
    const em_real_t *c2_k = tbl->c2_k;

    if (x < MOD_LAG_SMALL_X_TOL) {
        em_real_t c = -s / (EM_R(4.0) * EM_PI * EM_C0);
        em_real_t r0 = EM_EXP(EM_R(-0.5) * x);
        {
            em_real_t g1 = c * r0;
            int j = i - 1;
            wx += g1 * Ex_pt[j]; wy += g1 * Ey_pt[j]; wz += g1 * Ez_pt[j];
            sc += g1 * D_q[j];
        }
        if (i >= 2) {
            em_real_t r1 = (EM_R(2.0) - x) * r0;
            em_real_t g2 = c * (EM_R(0.5) * r1);
            int j2 = i - 2;
            wx += g2 * Ex_pt[j2]; wy += g2 * Ey_pt[j2]; wz += g2 * Ez_pt[j2];
            sc += g2 * D_q[j2];
            for (int k = 3; k <= i; ++k) {
                em_real_t r2 = (EM_R(2.0) - x * inv_k[k - 1]) * r1 - r0;
                em_real_t gk = c * (r2 * inv_k[k]);
                int jj = i - k;
                wx += gk * Ex_pt[jj]; wy += gk * Ey_pt[jj]; wz += gk * Ez_pt[jj];
                sc += gk * D_q[jj];
                r0 = r1;
                r1 = r2;
            }
        }
    } else if (x <= EM_R(4.0) * (em_real_t)i + MOD_LAG_CUTOFF_PAD) {
        em_real_t inv_4piR = EM_R(1.0) / (EM_R(4.0) * EM_PI * R);
        if (x <= MOD_LAG_DIRECT_X_MAX) {
            em_real_t p0 = EM_EXP(EM_R(-0.5) * x);
            em_real_t p1 = (EM_R(1.0) - x) * p0;
            {
                em_real_t g1 = (p1 - p0) * inv_4piR;
                int j = i - 1;
                wx += g1 * Ex_pt[j]; wy += g1 * Ey_pt[j]; wz += g1 * Ez_pt[j];
                sc += g1 * D_q[j];
            }
            for (int k = 2; k <= i; ++k) {
                em_real_t p2 = (c1_k[k] - x * inv_k[k]) * p1 - c2_k[k] * p0;
                em_real_t gk = (p2 - p1) * inv_4piR;
                int jj = i - k;
                wx += gk * Ex_pt[jj]; wy += gk * Ey_pt[jj]; wz += gk * Ez_pt[jj];
                sc += gk * D_q[jj];
                p0 = p1;
                p1 = p2;
            }
        } else {
            em_real_t G_buf[1024];
            em_real_t *G = (i <= 1024)
                               ? G_buf
                               : (em_real_t *)malloc((size_t)i * sizeof(em_real_t));
            if (G) {
                em_laguerre_greens_all(R, s, i, G);
                for (int k = 1; k <= i; ++k) {
                    em_real_t gk = G[k - 1];
                    int jj = i - k;
                    wx += gk * Ex_pt[jj]; wy += gk * Ey_pt[jj]; wz += gk * Ez_pt[jj];
                    sc += gk * D_q[jj];
                }
                if (G != G_buf) free(G);
            }
        }
    }

    *Wx_acc += weight * wx;
    *Wy_acc += weight * wy;
    *Wz_acc += weight * wz;
    *S_acc += weight * sc;
}

/*
 * 8-observation x 1-source zero-gather SIMD Laguerre accumulator.
 * All 8 observation lanes broadcast the same L1-contiguous source history
 * (Ex_pt[j], Ey_pt[j], Ez_pt[j], D_q[j]), giving 100% unit-stride SIMD FMA
 * throughput with zero memory gathers. Masked/inactive lanes pass x_arr[l]=1,
 * inv4piR_w[l]=0 so they contribute exactly 0 without branching.
 */
static inline void accum_lag_8obs_1src(
    int i,
    const em_real_t x_arr[8], const em_real_t inv4piR_w[8],
    const em_real_t *Ex_pt, const em_real_t *Ey_pt, const em_real_t *Ez_pt,
    const em_real_t *D_q, const lag_recur_table_t *tbl,
    em_real_t wx[8], em_real_t wy[8], em_real_t wz[8], em_real_t sc[8]) {
    em_real_t p0[8], p1[8];
    const em_real_t *inv_k = tbl->inv_k;
    const em_real_t *c1_k = tbl->c1_k;
    const em_real_t *c2_k = tbl->c2_k;

    {
        int j = i - 1;
        em_real_t e0x = Ex_pt[j], e0y = Ey_pt[j], e0z = Ez_pt[j], d0 = D_q[j];
        for (int l = 0; l < 8; ++l) {
            em_real_t xl = x_arr[l];
            em_real_t e0 = EM_EXP(EM_R(-0.5) * xl);
            em_real_t e1 = (EM_R(1.0) - xl) * e0;
            em_real_t g1 = (e1 - e0) * inv4piR_w[l];
            p0[l] = e0;
            p1[l] = e1;
            wx[l] += g1 * e0x;
            wy[l] += g1 * e0y;
            wz[l] += g1 * e0z;
            sc[l] += g1 * d0;
        }
    }

    for (int k = 2; k <= i; ++k) {
        em_real_t a1 = c1_k[k];
        em_real_t a2 = c2_k[k];
        em_real_t ik = inv_k[k];
        int j = i - k;
        em_real_t exj = Ex_pt[j];
        em_real_t eyj = Ey_pt[j];
        em_real_t ezj = Ez_pt[j];
        em_real_t dj = D_q[j];

        #pragma omp simd
        for (int l = 0; l < 8; ++l) {
            em_real_t p2 = (a1 - x_arr[l] * ik) * p1[l] - a2 * p0[l];
            em_real_t gk = (p2 - p1[l]) * inv4piR_w[l];
            wx[l] += gk * exj;
            wy[l] += gk * eyj;
            wz[l] += gk * ezj;
            sc[l] += gk * dj;
            p0[l] = p1[l];
            p1[l] = p2;
        }
    }
}

/*
 * Inline register Laguerre recurrence over lag k = 1 .. i:
 * Computes:
 *   W += sum_{k=1}^i G_k(R) * E_src[i - k]
 *   S += sum_{k=1}^i G_k(R) * D_src[i - k]
 * where E_src[0..i-1] and D_src[0..i-1] are contiguous in j.
 */
static inline void accum_lag_pair(em_real_t R, em_real_t s, int i,
                                  em_real_t weight, const vec3_t *E_src,
                                  const em_real_t *D_src, vec3_t *W_acc,
                                  em_real_t *S_acc) {
    em_real_t x = (s / EM_C0) * R;
    em_real_t wx = EM_R(0.0), wy = EM_R(0.0), wz = EM_R(0.0), sc = EM_R(0.0);

    if (x < MOD_LAG_SMALL_X_TOL) {
        /* Exact cancellation-free L_{k-1}^{(1)}(x) / k recurrence */
        em_real_t c = -s / (EM_R(4.0) * EM_PI * EM_C0);
        em_real_t r0 = EM_EXP(EM_R(-0.5) * x);
        {
            em_real_t g1 = c * r0;
            int j = i - 1;
            wx += g1 * E_src[j].x;
            wy += g1 * E_src[j].y;
            wz += g1 * E_src[j].z;
            sc += g1 * D_src[j];
        }
        if (i >= 2) {
            em_real_t r1 = (EM_R(2.0) - x) * r0;
            em_real_t g2 = c * (EM_R(0.5) * r1);
            int j = i - 2;
            wx += g2 * E_src[j].x;
            wy += g2 * E_src[j].y;
            wz += g2 * E_src[j].z;
            sc += g2 * D_src[j];
            for (int k = 3; k <= i; ++k) {
                em_real_t m = (em_real_t)(k - 1);
                em_real_t r2 = (EM_R(2.0) - x / m) * r1 - r0;
                em_real_t gk = c * (r2 / (em_real_t)k);
                int jj = i - k;
                wx += gk * E_src[jj].x;
                wy += gk * E_src[jj].y;
                wz += gk * E_src[jj].z;
                sc += gk * D_src[jj];
                r0 = r1;
                r1 = r2;
            }
        }
    } else if (x <= EM_R(4.0) * (em_real_t)i + MOD_LAG_CUTOFF_PAD) {
        em_real_t inv_4piR = EM_R(1.0) / (EM_R(4.0) * EM_PI * R);
        if (x <= MOD_LAG_DIRECT_X_MAX) {
            em_real_t p0 = EM_EXP(EM_R(-0.5) * x);
            em_real_t p1 = (EM_R(1.0) - x) * p0;
            {
                em_real_t g1 = (p1 - p0) * inv_4piR;
                int j = i - 1;
                wx += g1 * E_src[j].x;
                wy += g1 * E_src[j].y;
                wz += g1 * E_src[j].z;
                sc += g1 * D_src[j];
            }
            for (int k = 2; k <= i; ++k) {
                em_real_t dk = (em_real_t)k;
                em_real_t p2 =
                    ((EM_R(2.0) * dk - EM_R(1.0) - x) * p1 -
                     (dk - EM_R(1.0)) * p0) /
                    dk;
                em_real_t gk = (p2 - p1) * inv_4piR;
                int j = i - k;
                wx += gk * E_src[j].x;
                wy += gk * E_src[j].y;
                wz += gk * E_src[j].z;
                sc += gk * D_src[j];
                p0 = p1;
                p1 = p2;
            }
        } else {
            em_real_t G_buf[1024];
            em_real_t *G =
                (i <= 1024) ? G_buf
                            : (em_real_t *)malloc((size_t)i * sizeof(em_real_t));
            if (G) {
                em_laguerre_greens_all(R, s, i, G);
                for (int k = 1; k <= i; ++k) {
                    em_real_t gk = G[k - 1];
                    int j = i - k;
                    wx += gk * E_src[j].x;
                    wy += gk * E_src[j].y;
                    wz += gk * E_src[j].z;
                    sc += gk * D_src[j];
                }
                if (G != G_buf) free(G);
            }
        }
    }

    W_acc->x += weight * wx;
    W_acc->y += weight * wy;
    W_acc->z += weight * wz;
    *S_acc += weight * sc;
}

/* Scalar-only lag recurrence (used for single junction basis weight arrays e_j, d_j). */
static inline void accum_lag_scalar(em_real_t R, em_real_t s, int i,
                                    const em_real_t *e_src,
                                    const em_real_t *d_src,
                                    em_real_t *out_e_sum,
                                    em_real_t *out_d_sum) {
    em_real_t x = (s / EM_C0) * R;
    em_real_t es = EM_R(0.0), ds = EM_R(0.0);

    if (x < MOD_LAG_SMALL_X_TOL) {
        em_real_t c = -s / (EM_R(4.0) * EM_PI * EM_C0);
        em_real_t r0 = EM_EXP(EM_R(-0.5) * x);
        {
            em_real_t g1 = c * r0;
            es += g1 * e_src[i - 1];
            ds += g1 * d_src[i - 1];
        }
        if (i >= 2) {
            em_real_t r1 = (EM_R(2.0) - x) * r0;
            em_real_t g2 = c * (EM_R(0.5) * r1);
            es += g2 * e_src[i - 2];
            ds += g2 * d_src[i - 2];
            for (int k = 3; k <= i; ++k) {
                em_real_t m = (em_real_t)(k - 1);
                em_real_t r2 = (EM_R(2.0) - x / m) * r1 - r0;
                em_real_t gk = c * (r2 / (em_real_t)k);
                int j = i - k;
                es += gk * e_src[j];
                ds += gk * d_src[j];
                r0 = r1;
                r1 = r2;
            }
        }
    } else if (x <= EM_R(4.0) * (em_real_t)i + MOD_LAG_CUTOFF_PAD) {
        em_real_t inv_4piR = EM_R(1.0) / (EM_R(4.0) * EM_PI * R);
        if (x <= MOD_LAG_DIRECT_X_MAX) {
            em_real_t p0 = EM_EXP(EM_R(-0.5) * x);
            em_real_t p1 = (EM_R(1.0) - x) * p0;
            {
                em_real_t g1 = (p1 - p0) * inv_4piR;
                es += g1 * e_src[i - 1];
                ds += g1 * d_src[i - 1];
            }
            for (int k = 2; k <= i; ++k) {
                em_real_t dk = (em_real_t)k;
                em_real_t p2 =
                    ((EM_R(2.0) * dk - EM_R(1.0) - x) * p1 -
                     (dk - EM_R(1.0)) * p0) /
                    dk;
                em_real_t gk = (p2 - p1) * inv_4piR;
                int j = i - k;
                es += gk * e_src[j];
                ds += gk * d_src[j];
                p0 = p1;
                p1 = p2;
            }
        } else {
            em_real_t G_buf[1024];
            em_real_t *G =
                (i <= 1024) ? G_buf
                            : (em_real_t *)malloc((size_t)i * sizeof(em_real_t));
            if (G) {
                em_laguerre_greens_all(R, s, i, G);
                for (int k = 1; k <= i; ++k) {
                    em_real_t gk = G[k - 1];
                    int j = i - k;
                    es += gk * e_src[j];
                    ds += gk * d_src[j];
                }
                if (G != G_buf) free(G);
            }
        }
    }
    *out_e_sum = es;
    *out_d_sum = ds;
}

/* ---------------- Out-of-Core Left-Looking Real Slab LU Engine ---------------- */

static void cpu_real_laswp(em_real_t *A, size_t lda, size_t ncols,
                           size_t col_offset, size_t n_pivs,
                           const int64_t *ipiv_1based) {
    if (ncols == 0 || n_pivs == 0) return;
    #pragma omp parallel for schedule(static) if (ncols > 16)
    for (size_t j = 0; j < ncols; ++j) {
        em_real_t *col = A + j * lda;
        for (size_t c = 0; c < n_pivs; ++c) {
            size_t r1 = col_offset + c;
            size_t r2 = col_offset + (size_t)(ipiv_1based[c] - 1);
            if (r1 != r2) {
                em_real_t tmp = col[r1];
                col[r1] = col[r2];
                col[r2] = tmp;
            }
        }
    }
}

static void cpu_real_trsm_llnu(size_t m, size_t n,
                               const em_real_t *L, size_t ldL,
                               em_real_t *B, size_t ldB) {
    if (m == 0 || n == 0) return;
    #pragma omp parallel for schedule(static) if (n > 8)
    for (size_t j = 0; j < n; ++j) {
        em_real_t *bj = B + j * ldB;
        for (size_t k = 0; k < m; ++k) {
            em_real_t bkj = bj[k];
            const em_real_t *lk = L + k * ldL;
            for (size_t i = k + 1; i < m; ++i) {
                bj[i] -= lk[i] * bkj;
            }
        }
    }
}

static void cpu_real_gemm_nn_sub(size_t m, size_t n, size_t k,
                                 const em_real_t *A, size_t ldA,
                                 const em_real_t *B, size_t ldB,
                                 em_real_t *C, size_t ldC) {
    if (m == 0 || n == 0 || k == 0) return;
    #pragma omp parallel for schedule(static) if (n > 4)
    for (size_t j = 0; j < n; ++j) {
        em_real_t *cj = C + j * ldC;
        const em_real_t *bj = B + j * ldB;
        for (size_t p = 0; p < k; ++p) {
            em_real_t bpj = bj[p];
            const em_real_t *ap = A + p * ldA;
            for (size_t i = 0; i < m; ++i) {
                cj[i] -= ap[i] * bpj;
            }
        }
    }
}

static int cpu_real_getrf_rect(size_t m, size_t n, em_real_t *A, size_t lda,
                               int64_t *ipiv_1based) {
    if (m < n) return EM_ERR_INVALID_ARG;
    for (size_t k = 0; k < n; ++k) {
        size_t p = k;
        em_real_t maxv = EM_FABS(A[k * lda + k]);
        for (size_t i = k + 1; i < m; ++i) {
            em_real_t v = EM_FABS(A[k * lda + i]);
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > EM_R(0.0))) {
            return EM_ERR_SOLVER;
        }
        ipiv_1based[k] = (int64_t)(p + 1);
        if (p != k) {
            for (size_t j = 0; j < n; ++j) {
                em_real_t tmp = A[j * lda + k];
                A[j * lda + k] = A[j * lda + p];
                A[j * lda + p] = tmp;
            }
        }
        em_real_t inv_diag = EM_R(1.0) / A[k * lda + k];
        em_real_t *col_k = A + k * lda;
        for (size_t i = k + 1; i < m; ++i) {
            col_k[i] *= inv_diag;
        }
        #pragma omp parallel for schedule(static) if (n - k > 32)
        for (size_t j = k + 1; j < n; ++j) {
            em_real_t akj = A[j * lda + k];
            em_real_t *col_j = A + j * lda;
            for (size_t i = k + 1; i < m; ++i) {
                col_j[i] -= col_k[i] * akj;
            }
        }
    }
    return EM_OK;
}

static void local_mod_ooc_update_panel(em_ls_backend_t backend, size_t N,
                                       em_real_t *h_slab, size_t slab_cols,
                                       size_t g_col0, size_t w,
                                       const em_real_t *h_panel) {
    if (slab_cols == 0 || w == 0) return;
    size_t rows = N - g_col0;
    size_t rem_rows = rows - w;
#ifdef EM_MOD_ENABLE_LAPACK
    if (backend != EM_LS_BACKEND_CPU) {
        char side = 'L', uplo = 'L', trans = 'N', diag = 'U';
        int wi = (int)w;
        int nci = (int)slab_cols;
        int ldL = (int)rows;
        int ldB = (int)N;
        em_real_t one = EM_R(1.0);
        em_real_t neg_one = EM_R(-1.0);
        MOD_BLAS_TRSM(&side, &uplo, &trans, &diag, &wi, &nci, &one,
                      h_panel, &ldL, h_slab + g_col0, &ldB);
        if (rem_rows > 0) {
            int rmi = (int)rem_rows;
            MOD_BLAS_GEMM(&trans, &trans, &rmi, &nci, &wi, &neg_one,
                          h_panel + w, &ldL,
                          h_slab + g_col0, &ldB,
                          &one, h_slab + g_col0 + w, &ldB);
        }
        return;
    }
#else
    (void)backend;
#endif
    cpu_real_trsm_llnu(w, slab_cols, h_panel, rows, h_slab + g_col0, N);
    if (rem_rows > 0) {
        cpu_real_gemm_nn_sub(rem_rows, slab_cols, w,
                             h_panel + w, rows,
                             h_slab + g_col0, N,
                             h_slab + g_col0 + w, N);
    }
}

static int local_mod_ooc_factor_panel(em_ls_backend_t backend, size_t N,
                                      em_real_t *h_slab, size_t col_offset,
                                      size_t slab_cols, int64_t *ipiv_out,
                                      const char **used_name) {
    size_t M_k = N - col_offset;
#ifdef EM_MOD_ENABLE_LAPACK
    if (backend != EM_LS_BACKEND_CPU) {
        int mi = (int)M_k;
        int ni = (int)slab_cols;
        int lda = (int)N;
        int info = 0;
        int *ipiv_i = (int *)malloc(slab_cols * sizeof(int));
        if (!ipiv_i) return EM_ERR_ALLOC;
        MOD_LAPACK_GETRF(&mi, &ni, h_slab + col_offset, &lda, ipiv_i, &info);
        if (info == 0) {
            for (size_t c = 0; c < slab_cols; ++c) {
                ipiv_out[c] = (int64_t)ipiv_i[c];
            }
        }
        free(ipiv_i);
        if (used_name) *used_name = "lapack+ooc";
        return (info == 0) ? EM_OK : EM_ERR_SOLVER;
    }
#else
    (void)backend;
#endif
    if (used_name) *used_name = "cpu+ooc";
    return cpu_real_getrf_rect(M_k, slab_cols, h_slab + col_offset, N, ipiv_out);
}

static void local_mod_ooc_gemv_add(em_ls_backend_t backend, size_t N, size_t w,
                                   const em_real_t *panel,
                                   const em_real_t *x_sub, em_real_t *y) {
    if (w == 0) return;
#ifdef EM_MOD_ENABLE_LAPACK
    if (backend != EM_LS_BACKEND_CPU) {
        char trans = 'N';
        int mi = (int)N;
        int ni = (int)w;
        int inc = 1;
        em_real_t one = EM_R(1.0);
        MOD_BLAS_GEMV(&trans, &mi, &ni, &one, panel, &mi, x_sub, &inc, &one, y,
                      &inc);
        return;
    }
#else
    (void)backend;
#endif
    #pragma omp parallel for schedule(static) if (N > 256)
    for (size_t r = 0; r < N; ++r) {
        em_real_t sum = EM_R(0.0);
        for (size_t c = 0; c < w; ++c) {
            sum += panel[c * N + r] * x_sub[c];
        }
        y[r] += sum;
    }
}

static int mod_ooc_mkdir_p(const char *path) {
    if (!path || path[0] == '\0') return EM_ERR_INVALID_ARG;
    char tmp[512];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return EM_ERR_INVALID_ARG;
    memcpy(tmp, path, len + 1);
    while (len > 1 && tmp[len - 1] == '/') tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return EM_ERR_IO;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return EM_ERR_IO;
    return EM_OK;
}

static void mod_ooc_slab_path(char *out, size_t out_sz, const char *dir,
                              const char *tag, size_t slab_idx, int rank) {
    snprintf(out, out_sz, "%s/mod_%s_s%zu_r%d.bin", dir, tag, slab_idx, rank);
}

static int mod_ooc_write_all(FILE *fp, const void *buf, size_t nbytes) {
    const unsigned char *p = (const unsigned char *)buf;
    const size_t chunk = (size_t)128 * 1024 * 1024;
    while (nbytes > 0) {
        size_t n = (nbytes > chunk) ? chunk : nbytes;
        if (fwrite(p, 1, n, fp) != n) return EM_ERR_IO;
        p += n;
        nbytes -= n;
    }
    return EM_OK;
}

static int mod_ooc_read_all(FILE *fp, void *buf, size_t nbytes) {
    unsigned char *p = (unsigned char *)buf;
    const size_t chunk = (size_t)128 * 1024 * 1024;
    while (nbytes > 0) {
        size_t n = (nbytes > chunk) ? chunk : nbytes;
        if (fread(p, 1, n, fp) != n) return EM_ERR_IO;
        p += n;
        nbytes -= n;
    }
    return EM_OK;
}

static int mod_ooc_read_panel_compact(FILE *fp, size_t N, size_t loc_col0,
                                      size_t w, size_t row0, em_real_t *buf) {
    off_t byte_off = (off_t)(loc_col0 * N) * (off_t)sizeof(em_real_t);
    if (fseeko(fp, byte_off, SEEK_SET) != 0) return EM_ERR_IO;
    int rc = mod_ooc_read_all(fp, buf, N * w * sizeof(em_real_t));
    if (rc != EM_OK) return rc;
    if (row0 > 0) {
        size_t rows = N - row0;
        for (size_t c = 0; c < w; ++c) {
            memmove(buf + c * rows, buf + c * N + row0,
                    rows * sizeof(em_real_t));
        }
    }
    return EM_OK;
}

static size_t mod_ooc_local_cols(size_t slab_cols, size_t nb,
                                 int use_dist, int rank, int nranks) {
    if (!use_dist) return slab_cols;
#ifdef EM_ENABLE_MPI
    return em_dist_ooc_numroc(slab_cols, nb, rank, nranks);
#else
    (void)nb; (void)rank; (void)nranks;
    return slab_cols;
#endif
}

static void mod_ooc_choose_params(size_t N, const em_mod_config_t *cfg,
                                  int use_dist, int nranks,
                                  size_t *out_nb, size_t *out_slab_cols,
                                  size_t *out_num_slabs) {
    size_t np = (use_dist && nranks > 0) ? (size_t)nranks : 1;
    size_t nb = 512;
    if (N < 512) {
        nb = 16;
    } else if (N < 4096) {
        nb = 128;
    } else if (N < 16384) {
        nb = 256;
    }
    if (nb > N) nb = N;

    size_t slab_cols = 0;
    if (cfg->ooc_slab_cols > 0) {
        slab_cols = cfg->ooc_slab_cols;
        if (slab_cols > N) slab_cols = N;
        while (nb > 16 && nb > slab_cols) nb /= 2;
        if (nb > slab_cols) nb = slab_cols;
    } else {
        double budget_gib =
            (cfg->ooc_max_mem_gib > 0.0) ? cfg->ooc_max_mem_gib : 6.0;
        double budget_bytes = budget_gib * 1024.0 * 1024.0 * 1024.0;
        double bytes_per_col = (double)N * (double)sizeof(em_real_t);
        size_t loc_target = (size_t)floor(budget_bytes / bytes_per_col);
        if (loc_target < nb) loc_target = nb;
        size_t step = nb * np;
        slab_cols = ((loc_target * np) / step) * step;
        if (slab_cols < step) slab_cols = step;
        if (slab_cols > N) slab_cols = N;
    }

    size_t num_slabs = (N + slab_cols - 1) / slab_cols;
    *out_nb = nb;
    *out_slab_cols = slab_cols;
    *out_num_slabs = num_slabs;
}

typedef struct {
    int active;
    char ooc_dir[512];
    size_t N;
    size_t nb;
    size_t slab_cols;
    size_t num_slabs;
    size_t *slab_col0;
    size_t *slab_width;
    size_t *slab_loc_cols;
    int64_t **ipiv_all;
    em_real_t *h_panel;
    int use_dist;
    int mpi_rank;
    int mpi_size;
    int keep_files;
    em_ls_backend_t backend;
    double time_ooc_io;
    const char *backend_used;
#ifdef EM_ENABLE_MPI
    em_dist_ooc_ctx_t *dist_ctx;
#endif
} mod_ooc_state_t;

static void mod_ooc_cleanup_files(const mod_ooc_state_t *st) {
    if (!st || !st->active) return;
    static const char *tags[3] = {"alpha", "beta", "lu"};
    char path[640];
    for (size_t s = 0; s < st->num_slabs; ++s) {
        for (int ti = 0; ti < 3; ++ti) {
            mod_ooc_slab_path(path, sizeof(path), st->ooc_dir, tags[ti], s,
                              st->mpi_rank);
            (void)unlink(path);
        }
    }
}

static void mod_ooc_destroy(mod_ooc_state_t *st, int force_unlink) {
    if (!st || !st->active) return;
    if (!st->keep_files || force_unlink) {
        mod_ooc_cleanup_files(st);
    }
    if (st->ipiv_all) {
        for (size_t s = 0; s < st->num_slabs; ++s) free(st->ipiv_all[s]);
    }
    free(st->ipiv_all);
    free(st->slab_col0);
    free(st->slab_width);
    free(st->slab_loc_cols);
    free(st->h_panel);
#ifdef EM_ENABLE_MPI
    em_dist_ooc_destroy(st->dist_ctx);
#endif
    memset(st, 0, sizeof(*st));
}

static int mod_ooc_sync_rc(mod_ooc_state_t *st, int rc) {
#ifdef EM_ENABLE_MPI
    if (st->use_dist && st->dist_ctx) {
        return em_dist_ooc_sync_rc(st->dist_ctx, rc);
    }
#else
    (void)st;
#endif
    return rc;
}

static int mod_ooc_build_and_factor(
    const em_geom_t *g, const em_basis_set_t *b, const em_mod_config_t *cfg,
    em_real_t s, em_real_t c_a, em_real_t c_b,
    int use_dist, int mpi_rank, int mpi_size,
    mod_ooc_state_t *st, double *out_time_asm, double *out_time_fact) {
    memset(st, 0, sizeof(*st));
    size_t N = b->num_total;
    const char *dir =
        (cfg->ooc_dir && cfg->ooc_dir[0] != '\0') ? cfg->ooc_dir : "/tmp/em_mod_ooc";

    st->active = 1;
    snprintf(st->ooc_dir, sizeof(st->ooc_dir), "%s", dir);
    st->N = N;
    st->use_dist = use_dist;
    st->mpi_rank = mpi_rank;
    st->mpi_size = mpi_size;
    st->keep_files = cfg->ooc_keep_files;
    st->backend = cfg->backend;
    st->backend_used = "none";

    mod_ooc_choose_params(N, cfg, use_dist, mpi_size,
                          &st->nb, &st->slab_cols, &st->num_slabs);

    size_t max_loc_cols =
        mod_ooc_local_cols(st->slab_cols, st->nb, use_dist, mpi_rank, mpi_size);
    size_t slab_elems = N * (max_loc_cols > 0 ? max_loc_cols : 1);

    st->slab_col0 = (size_t *)calloc(st->num_slabs, sizeof(size_t));
    st->slab_width = (size_t *)calloc(st->num_slabs, sizeof(size_t));
    st->slab_loc_cols = (size_t *)calloc(st->num_slabs, sizeof(size_t));
    st->ipiv_all = (int64_t **)calloc(st->num_slabs, sizeof(int64_t *));
    st->h_panel = (em_real_t *)malloc(N * st->nb * sizeof(em_real_t));
    em_real_t *h_alpha_slab = (em_real_t *)malloc(slab_elems * sizeof(em_real_t));
    em_real_t *h_beta_slab = (em_real_t *)malloc(slab_elems * sizeof(em_real_t));

    int rc = EM_OK;
    if (!st->slab_col0 || !st->slab_width || !st->slab_loc_cols ||
        !st->ipiv_all || !st->h_panel || !h_alpha_slab || !h_beta_slab) {
        rc = EM_ERR_ALLOC;
    }
    if (rc == EM_OK) {
        for (size_t k = 0; k < st->num_slabs; ++k) {
            size_t c0 = k * st->slab_cols;
            size_t w = (c0 + st->slab_cols <= N) ? st->slab_cols : (N - c0);
            st->slab_col0[k] = c0;
            st->slab_width[k] = w;
            st->slab_loc_cols[k] =
                mod_ooc_local_cols(w, st->nb, use_dist, mpi_rank, mpi_size);
            st->ipiv_all[k] = (int64_t *)malloc(w * sizeof(int64_t));
            if (!st->ipiv_all[k]) rc = EM_ERR_ALLOC;
        }
    }

#ifdef EM_ENABLE_MPI
    if (rc == EM_OK && use_dist) {
        rc = em_dist_ooc_create(N, st->slab_cols, st->nb, cfg->verbose,
                                &st->dist_ctx);
    }
#endif
    if (rc == EM_OK) rc = mod_ooc_mkdir_p(st->ooc_dir);
    rc = mod_ooc_sync_rc(st, rc);
    if (rc != EM_OK) {
        free(h_alpha_slab);
        free(h_beta_slab);
        mod_ooc_destroy(st, 1);
        return rc;
    }

    if (cfg->verbose && mpi_rank == 0) {
        double mat_gib = (double)N * (double)N * (double)sizeof(em_real_t) /
                         (1024.0 * 1024.0 * 1024.0);
        double slab_gib = (double)N * (double)max_loc_cols *
                          (double)sizeof(em_real_t) /
                          (1024.0 * 1024.0 * 1024.0);
        printf("[em-mod-ooc] out-of-core left-looking real slab LU: "
               "N=%zu (Z=%.2f GiB, alpha+beta+LU=%.2f GiB), slabs=%zu, "
               "slab_cols=%zu, nb=%zu, rank_slab=%.2f GiB, dir='%s'\n",
               N, mat_gib, 3.0 * mat_gib, st->num_slabs, st->slab_cols, st->nb,
               slab_gib, st->ooc_dir);
        fflush(stdout);
    }

    double t_asm_tot = 0.0;
    double t_fact_tot = 0.0;
    char path[640];

    void *ooc_gpu_asm_v = NULL;
#ifdef EM_ENABLE_CUDA
    em_asm_cuda_t *ooc_gpu_asm = NULL;
    if (g->num_tris > 0 && b->num_rwg > 0 &&
        (cfg->backend == EM_LS_BACKEND_AUTO ||
         cfg->backend == EM_LS_BACKEND_CUDA)) {
        tri_tier_t ooc_tiers[3];
        memset(ooc_tiers, 0, sizeof(ooc_tiers));
        int trc = build_tri_tier(g, cfg->quad_tri_near, &ooc_tiers[0]);
        if (trc == EM_OK) trc = build_tri_tier(g, cfg->quad_tri_mid, &ooc_tiers[1]);
        if (trc == EM_OK) trc = build_tri_tier(g, cfg->quad_tri_far, &ooc_tiers[2]);
        if (trc == EM_OK) {
            em_asm_tri_tier_desc_t tdesc[3];
            for (int t = 0; t < 3; ++t) {
                tdesc[t].n_pts = ooc_tiers[t].n_pts;
                tdesc[t].pos = ooc_tiers[t].pos;
                tdesc[t].aw = ooc_tiers[t].aw;
            }
            if (em_asm_cuda_create(g, b, tdesc, cfg->near_ratio, cfg->mid_ratio,
                                   &ooc_gpu_asm) != EM_OK) {
                ooc_gpu_asm = NULL;
            }
        }
        for (int t = 0; t < 3; ++t) free_tri_tier(&ooc_tiers[t]);
#ifdef EM_ENABLE_MPI
        if (use_dist) {
            int local_ok = (ooc_gpu_asm != NULL) ? 1 : 0;
            int all_ok = 0;
            if (em_dist_allreduce_min_int(local_ok, &all_ok) != EM_OK || !all_ok) {
                em_asm_cuda_destroy(ooc_gpu_asm);
                ooc_gpu_asm = NULL;
            }
        }
#endif
        ooc_gpu_asm_v = (void *)ooc_gpu_asm;
        if (ooc_gpu_asm && cfg->verbose && mpi_rank == 0) {
            printf("[em-mod-ooc] GPU RWG matrix filling enabled across %zu slabs\n",
                   st->num_slabs);
            fflush(stdout);
        }
    }
#endif

    for (size_t k = 0; k < st->num_slabs && rc == EM_OK; ++k) {
        size_t col_k = st->slab_col0[k];
        size_t B_k = st->slab_width[k];
        size_t loc_k = st->slab_loc_cols[k];

        mat_target_t tgt;
        memset(&tgt, 0, sizeof(tgt));
        tgt.A = h_alpha_slab;
        tgt.B = h_beta_slab;
        tgt.N = N;
        tgt.distributed = use_dist;
        tgt.ooc_mode = 1;
        tgt.col0 = col_k;
        tgt.col1 = col_k + B_k;
        tgt.nb = st->nb;
        tgt.npcol = use_dist ? (size_t)mpi_size : 1;
        tgt.mycol = use_dist ? (size_t)mpi_rank : 0;
        tgt.lld = N;
        tgt.loc_n = loc_k;

        em_real_t *d_slab_ext = NULL;
#ifdef EM_ENABLE_MPI
        if (use_dist && ooc_gpu_asm_v != NULL) {
            d_slab_ext = em_dist_ooc_device_slab(st->dist_ctx);
        }
#endif
        int z_on_device = 0;

#ifdef EM_ENABLE_MPI
        if (use_dist) em_dist_barrier();
#endif
        double ta0 = wall_time_sec();
        rc = assemble_matrices_into(g, b, cfg, s, &tgt, NULL, ooc_gpu_asm_v,
                                    d_slab_ext, (d_slab_ext != NULL) ? 1 : 0,
                                    &z_on_device);
        rc = mod_ooc_sync_rc(st, rc);
#ifdef EM_ENABLE_MPI
        if (use_dist) em_dist_barrier();
#endif
        double ta_slab = wall_time_sec() - ta0;
        t_asm_tot += ta_slab;
        if (rc != EM_OK) break;

        double tf0 = wall_time_sec();
        double tio_slab = 0.0;

        /* Write alpha & beta slabs to disk, then build Z_slab in-place if not already on GPU */
        if (loc_k > 0) {
            size_t slab_bytes = N * loc_k * sizeof(em_real_t);
            double io0 = wall_time_sec();
            mod_ooc_slab_path(path, sizeof(path), st->ooc_dir, "alpha", k, mpi_rank);
            FILE *fa = fopen(path, "wb");
            if (!fa) {
                rc = EM_ERR_IO;
            } else {
                rc = mod_ooc_write_all(fa, h_alpha_slab, slab_bytes);
                if (fclose(fa) != 0 && rc == EM_OK) rc = EM_ERR_IO;
            }
            if (rc == EM_OK) {
                mod_ooc_slab_path(path, sizeof(path), st->ooc_dir, "beta", k, mpi_rank);
                FILE *fb = fopen(path, "wb");
                if (!fb) {
                    rc = EM_ERR_IO;
                } else {
                    rc = mod_ooc_write_all(fb, h_beta_slab, slab_bytes);
                    if (fclose(fb) != 0 && rc == EM_OK) rc = EM_ERR_IO;
                }
            }
            double dio = wall_time_sec() - io0;
            tio_slab += dio;
            st->time_ooc_io += dio;

            if (rc == EM_OK && !z_on_device) {
                size_t ne = N * loc_k;
                #pragma omp parallel for schedule(static)
                for (size_t idx = 0; idx < ne; ++idx) {
                    h_alpha_slab[idx] =
                        c_a * h_alpha_slab[idx] + c_b * h_beta_slab[idx];
                }
            }
        }
        rc = mod_ooc_sync_rc(st, rc);
        if (rc != EM_OK) break;

#ifdef EM_ENABLE_MPI
        if (use_dist) {
            int up_rc = EM_OK;
            if (!z_on_device) {
                up_rc = em_dist_ooc_upload_slab(st->dist_ctx, h_alpha_slab, loc_k);
            }
            rc = mod_ooc_sync_rc(st, up_rc);
            if (rc != EM_OK) break;
        }
#endif

        /* Left-looking updates from previously factored LU slabs j = 0 .. k-1 */
        for (size_t j = 0; j < k && rc == EM_OK; ++j) {
            size_t col_j = st->slab_col0[j];
            size_t B_j = st->slab_width[j];
            size_t loc_j = st->slab_loc_cols[j];

            if (!use_dist) {
                cpu_real_laswp(h_alpha_slab, N, loc_k, col_j, B_j,
                               st->ipiv_all[j]);
            } else {
#ifdef EM_ENABLE_MPI
                rc = em_dist_ooc_apply_pivots(st->dist_ctx, loc_k, col_j, B_j,
                                              st->ipiv_all[j]);
                rc = mod_ooc_sync_rc(st, rc);
                if (rc != EM_OK) break;
#endif
            }

            FILE *fp_j = NULL;
            if (loc_j > 0) {
                mod_ooc_slab_path(path, sizeof(path), st->ooc_dir, "lu", j, mpi_rank);
                fp_j = fopen(path, "rb");
                if (!fp_j) rc = EM_ERR_IO;
            }
            rc = mod_ooc_sync_rc(st, rc);
            if (rc != EM_OK) {
                if (fp_j) fclose(fp_j);
                break;
            }

            size_t n_sub = (B_j + st->nb - 1) / st->nb;
            for (size_t t = 0; t < n_sub && rc == EM_OK; ++t) {
                size_t g_col0 = col_j + t * st->nb;
                size_t w = (t * st->nb + st->nb <= B_j) ? st->nb : (B_j - t * st->nb);
                int owner = use_dist ? (int)(t % (size_t)mpi_size) : 0;

                if (mpi_rank == owner) {
                    size_t loc_col0 =
                        (t / (size_t)(use_dist ? mpi_size : 1)) * st->nb;
                    double io0 = wall_time_sec();
                    rc = mod_ooc_read_panel_compact(fp_j, N, loc_col0, w, g_col0,
                                                    st->h_panel);
                    double dio = wall_time_sec() - io0;
                    tio_slab += dio;
                    st->time_ooc_io += dio;
                }
                rc = mod_ooc_sync_rc(st, rc);
                if (rc != EM_OK) break;

                if (!use_dist) {
                    local_mod_ooc_update_panel(cfg->backend, N, h_alpha_slab,
                                               loc_k, g_col0, w, st->h_panel);
                } else {
#ifdef EM_ENABLE_MPI
                    rc = em_dist_ooc_update_panel(
                        st->dist_ctx, loc_k, g_col0, w, owner,
                        (mpi_rank == owner) ? st->h_panel : NULL);
                    rc = mod_ooc_sync_rc(st, rc);
#endif
                }
            }
            if (fp_j) fclose(fp_j);
        }
        if (rc != EM_OK) break;

        /* Rectangular LU factorization of active slab panel (N - col_k) x B_k */
        if (!use_dist) {
            rc = local_mod_ooc_factor_panel(cfg->backend, N, h_alpha_slab,
                                            col_k, B_k, st->ipiv_all[k],
                                            &st->backend_used);
        } else {
#ifdef EM_ENABLE_MPI
            rc = em_dist_ooc_factor_panel(st->dist_ctx, col_k, B_k, loc_k,
                                          st->ipiv_all[k]);
            st->backend_used = "cuda+mpi+cusolverMp+ooc";
#endif
        }
        if (rc != EM_OK) break;

        size_t M_k = N - col_k;
        for (size_t c = 0; c < B_k; ++c) {
            if (st->ipiv_all[k][c] < 1 || (size_t)st->ipiv_all[k][c] > M_k) {
                fprintf(stderr,
                        "[em-mod-ooc rank %d] Error: invalid pivot ipiv[%zu]=%lld (M_k=%zu)\n",
                        mpi_rank, c, (long long)st->ipiv_all[k][c], M_k);
                rc = EM_ERR_SOLVER;
                break;
            }
        }
        rc = mod_ooc_sync_rc(st, rc);
        if (rc != EM_OK) break;

#ifdef EM_ENABLE_MPI
        if (use_dist) {
            rc = em_dist_ooc_download_slab(st->dist_ctx, h_alpha_slab, loc_k);
            rc = mod_ooc_sync_rc(st, rc);
            if (rc != EM_OK) break;
        }
#endif
        if (loc_k > 0) {
            double io0 = wall_time_sec();
            mod_ooc_slab_path(path, sizeof(path), st->ooc_dir, "lu", k, mpi_rank);
            FILE *fw = fopen(path, "wb");
            if (!fw) {
                rc = EM_ERR_IO;
            } else {
                rc = mod_ooc_write_all(fw, h_alpha_slab,
                                       N * loc_k * sizeof(em_real_t));
                if (fclose(fw) != 0 && rc == EM_OK) rc = EM_ERR_IO;
            }
            double dio = wall_time_sec() - io0;
            tio_slab += dio;
            st->time_ooc_io += dio;
        }
        rc = mod_ooc_sync_rc(st, rc);
#ifdef EM_ENABLE_MPI
        if (use_dist) em_dist_barrier();
#endif
        double tf_slab = wall_time_sec() - tf0;
        t_fact_tot += tf_slab;

        if (cfg->verbose && mpi_rank == 0 && rc == EM_OK) {
            printf("[em-mod-ooc] slab %zu/%zu (cols [%zu,%zu)): "
                   "asm=%.2fs, fact+upd+io=%.2fs (io=%.2fs)\n",
                   k + 1, st->num_slabs, col_k, col_k + B_k,
                   ta_slab, tf_slab, tio_slab);
            fflush(stdout);
        }
    }

#ifdef EM_ENABLE_CUDA
    em_asm_cuda_destroy(ooc_gpu_asm);
#endif
    free(h_alpha_slab);
    free(h_beta_slab);

    if (rc != EM_OK) {
        mod_ooc_destroy(st, 1);
        return rc;
    }

#ifdef EM_ENABLE_MPI
    /* Release GPU factorization buffers so CUDA marching gets full VRAM */
    if (use_dist && st->dist_ctx) {
        em_dist_ooc_release_factor_gpu(st->dist_ctx);
    }
#endif

    if (out_time_asm) *out_time_asm = t_asm_tot;
    if (out_time_fact) *out_time_fact = t_fact_tot;
    return EM_OK;
}

static int mod_ooc_matvec(mod_ooc_state_t *st, const char *tag,
                          const em_real_t *x_global, em_real_t *y_out) {
    size_t N = st->N;
    memset(y_out, 0, N * sizeof(em_real_t));
    int rc = EM_OK;
    char path[640];

    for (size_t k = 0; k < st->num_slabs && rc == EM_OK; ++k) {
        size_t loc_k = st->slab_loc_cols[k];
        if (loc_k == 0) continue;

        size_t col_k = st->slab_col0[k];
        size_t B_k = st->slab_width[k];
        mod_ooc_slab_path(path, sizeof(path), st->ooc_dir, tag, k, st->mpi_rank);
        FILE *fp = fopen(path, "rb");
        if (!fp) {
            rc = EM_ERR_IO;
            break;
        }

        size_t n_sub = (B_k + st->nb - 1) / st->nb;
        for (size_t t = 0; t < n_sub && rc == EM_OK; ++t) {
            int owner = st->use_dist ? (int)(t % (size_t)st->mpi_size) : 0;
            if (owner != st->mpi_rank) continue;
            size_t g_col0 = col_k + t * st->nb;
            size_t w = (t * st->nb + st->nb <= B_k) ? st->nb : (B_k - t * st->nb);
            double io0 = wall_time_sec();
            rc = mod_ooc_read_all(fp, st->h_panel, N * w * sizeof(em_real_t));
            st->time_ooc_io += (wall_time_sec() - io0);
            if (rc != EM_OK) break;
            local_mod_ooc_gemv_add(st->backend, N, w, st->h_panel,
                                   x_global + g_col0, y_out);
        }
        fclose(fp);
    }

    rc = mod_ooc_sync_rc(st, rc);
    if (rc != EM_OK) return rc;
#ifdef EM_ENABLE_MPI
    if (st->use_dist) {
        rc = em_dist_allreduce_sum(y_out, N);
    }
#endif
    return rc;
}

static int mod_ooc_solve_lu(mod_ooc_state_t *st, const em_real_t *rhs,
                            em_real_t *x_out) {
    size_t N = st->N;
    memcpy(x_out, rhs, N * sizeof(em_real_t));
    int rc = EM_OK;
    char path[640];

    /* Forward substitution: j = 0 .. num_slabs - 1 */
    for (size_t j = 0; j < st->num_slabs && rc == EM_OK; ++j) {
        size_t col_j = st->slab_col0[j];
        size_t B_j = st->slab_width[j];
        size_t loc_j = st->slab_loc_cols[j];

        for (size_t c = 0; c < B_j; ++c) {
            size_t r1 = col_j + c;
            size_t r2 = col_j + (size_t)(st->ipiv_all[j][c] - 1);
            if (r1 != r2) {
                em_real_t tmp = x_out[r1];
                x_out[r1] = x_out[r2];
                x_out[r2] = tmp;
            }
        }

        FILE *fp_j = NULL;
        if (loc_j > 0) {
            mod_ooc_slab_path(path, sizeof(path), st->ooc_dir, "lu", j, st->mpi_rank);
            fp_j = fopen(path, "rb");
            if (!fp_j) rc = EM_ERR_IO;
        }
        rc = mod_ooc_sync_rc(st, rc);
        if (rc != EM_OK) {
            if (fp_j) fclose(fp_j);
            break;
        }

        size_t n_sub = (B_j + st->nb - 1) / st->nb;
        for (size_t t = 0; t < n_sub && rc == EM_OK; ++t) {
            size_t g_col0 = col_j + t * st->nb;
            size_t w = (t * st->nb + st->nb <= B_j) ? st->nb : (B_j - t * st->nb);
            int owner = st->use_dist ? (int)(t % (size_t)st->mpi_size) : 0;

            if (st->mpi_rank == owner) {
                size_t loc_col0 =
                    (t / (size_t)(st->use_dist ? st->mpi_size : 1)) * st->nb;
                double io0 = wall_time_sec();
                rc = mod_ooc_read_panel_compact(fp_j, N, loc_col0, w, 0,
                                                st->h_panel);
                st->time_ooc_io += (wall_time_sec() - io0);
            }
            rc = mod_ooc_sync_rc(st, rc);
            if (rc != EM_OK) break;

            if (st->mpi_rank == owner) {
                for (size_t c = 0; c < w; ++c) {
                    size_t u = g_col0 + c;
                    em_real_t yu = x_out[u];
                    const em_real_t *col_u = st->h_panel + c * N;
                    for (size_t r = u + 1; r < N; ++r) {
                        x_out[r] -= col_u[r] * yu;
                    }
                }
            }
#ifdef EM_ENABLE_MPI
            if (st->use_dist) {
                rc = em_dist_ooc_bcast_vec(st->dist_ctx, x_out + g_col0,
                                           N - g_col0, owner);
            }
#endif
        }
        if (fp_j) fclose(fp_j);
    }

    /* Back substitution: k = num_slabs - 1 down to 0 */
    for (size_t k = st->num_slabs; k-- > 0 && rc == EM_OK;) {
        size_t col_k = st->slab_col0[k];
        size_t B_k = st->slab_width[k];
        size_t loc_k = st->slab_loc_cols[k];

        FILE *fp_k = NULL;
        if (loc_k > 0) {
            mod_ooc_slab_path(path, sizeof(path), st->ooc_dir, "lu", k, st->mpi_rank);
            fp_k = fopen(path, "rb");
            if (!fp_k) rc = EM_ERR_IO;
        }
        rc = mod_ooc_sync_rc(st, rc);
        if (rc != EM_OK) {
            if (fp_k) fclose(fp_k);
            break;
        }

        size_t n_sub = (B_k + st->nb - 1) / st->nb;
        for (size_t t = n_sub; t-- > 0 && rc == EM_OK;) {
            size_t g_col0 = col_k + t * st->nb;
            size_t w = (t * st->nb + st->nb <= B_k) ? st->nb : (B_k - t * st->nb);
            int owner = st->use_dist ? (int)(t % (size_t)st->mpi_size) : 0;

            if (st->mpi_rank == owner) {
                size_t loc_col0 =
                    (t / (size_t)(st->use_dist ? st->mpi_size : 1)) * st->nb;
                double io0 = wall_time_sec();
                rc = mod_ooc_read_panel_compact(fp_k, N, loc_col0, w, 0,
                                                st->h_panel);
                st->time_ooc_io += (wall_time_sec() - io0);
            }
            rc = mod_ooc_sync_rc(st, rc);
            if (rc != EM_OK) break;

            if (st->mpi_rank == owner) {
                for (size_t c = w; c-- > 0;) {
                    size_t u = g_col0 + c;
                    const em_real_t *col_u = st->h_panel + c * N;
                    em_real_t xu = x_out[u] / col_u[u];
                    x_out[u] = xu;
                    for (size_t r = 0; r < u; ++r) {
                        x_out[r] -= col_u[r] * xu;
                    }
                }
            }
#ifdef EM_ENABLE_MPI
            if (st->use_dist) {
                rc = em_dist_ooc_bcast_vec(st->dist_ctx, x_out, g_col0 + w,
                                           owner);
            }
#endif
        }
        if (fp_k) fclose(fp_k);
    }

    return rc;
}

int em_mod_solve(const em_geom_t *g, const em_basis_set_t *b,
                 const em_source_t *src, const em_mod_config_t *cfg_in,
                 em_mod_solution_t *sol) {
    if (!g || !b || !src || !sol) return EM_ERR_INVALID_ARG;
    memset(sol, 0, sizeof(*sol));

    em_mod_config_t cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        em_mod_config_default(&cfg);
    }
    if (cfg.max_degree < 0) return EM_ERR_INVALID_ARG;

#ifdef _OPENMP
    if (cfg.num_threads > 0) {
        omp_set_num_threads(cfg.num_threads);
    }
#endif

    em_real_t s =
        (cfg.s > EM_R(0.0)) ? cfg.s : em_waveform_optimal_s(&src->wave);
    size_t N = b->num_total;
    int I = cfg.max_degree;
    size_t deg_count = (size_t)(I + 1);
    em_real_t c_a = EM_R(0.25) * (s * EM_MU0) * s;
    em_real_t c_b = EM_R(1.0) / EM_EPS0;
    int use_ooc = (cfg.storage == EM_MOD_STORAGE_OUT_OF_CORE);

    int mpi_rank = 0;
    int mpi_size = 1;
    int use_dist = 0;
    em_real_t *mv_tmp = NULL;
#ifdef EM_ENABLE_MPI
    em_dist_get_rank_size(&mpi_rank, &mpi_size);
    if (cfg.backend == EM_LS_BACKEND_AUTO ||
        cfg.backend == EM_LS_BACKEND_CUDA) {
        use_dist = 1;
    }
    em_dist_layout_t dist_lay;
    memset(&dist_lay, 0, sizeof(dist_lay));
    em_dist_ctx_t *dist_ctx = NULL;
    em_real_t *alpha_loc = NULL;
    em_real_t *beta_loc = NULL;
    em_real_t *Z_loc = NULL;
    em_real_t *gamma_march = NULL;
#endif
    size_t obs_offset = use_dist ? (size_t)mpi_rank : 0;
    size_t obs_stride = use_dist ? (size_t)mpi_size : 1;

    em_real_t *Omega = (em_real_t *)malloc(deg_count * N * sizeof(em_real_t));
    em_real_t *u_all = (em_real_t *)calloc(deg_count * N, sizeof(em_real_t));
    if (!Omega || !u_all) {
        free(Omega); free(u_all);
        return EM_ERR_ALLOC;
    }

    em_linsolver_t *solver = NULL;
    em_matop_t *op_alpha = NULL;
    em_matop_t *op_beta = NULL;
    mod_ooc_state_t ooc;
    memset(&ooc, 0, sizeof(ooc));
    int rc = EM_OK;
    double t0 = 0.0;

    if (use_ooc) {
        mv_tmp = (em_real_t *)malloc(N * sizeof(em_real_t));
        if (!mv_tmp) rc = EM_ERR_ALLOC;
#ifdef EM_ENABLE_MPI
        if (rc == EM_OK && use_dist) {
            gamma_march = (em_real_t *)malloc(N * sizeof(em_real_t));
            if (!gamma_march) rc = EM_ERR_ALLOC;
        }
#endif
        if (rc == EM_OK) {
            rc = mod_ooc_build_and_factor(
                g, b, &cfg, s, c_a, c_b, use_dist, mpi_rank, mpi_size, &ooc,
                &sol->time_assemble_z, &sol->time_factorize);
        }
        if (rc != EM_OK) {
            free(mv_tmp);
#ifdef EM_ENABLE_MPI
            free(gamma_march);
#endif
            free(Omega); free(u_all);
            return rc;
        }
        sol->backend_used = ooc.backend_used;
        sol->precision_used = EM_REAL_NAME;
        sol->storage_used = "out_of_core";
        sol->ooc_num_slabs = ooc.num_slabs;
        sol->ooc_slab_cols = ooc.slab_cols;
    } else if (!use_dist) {
        /* Single-node path: allocate full N x N matrices */
        em_real_t *alpha = (em_real_t *)malloc(N * N * sizeof(em_real_t));
        em_real_t *beta = (em_real_t *)malloc(N * N * sizeof(em_real_t));
        em_real_t *Z = (em_real_t *)malloc(N * N * sizeof(em_real_t));
        if (!alpha || !beta || !Z) {
            free(alpha); free(beta); free(Z); free(Omega); free(u_all);
            return EM_ERR_ALLOC;
        }

        /* Step 1: Assemble alpha, beta, Z */
        t0 = wall_time_sec();
        rc = em_mod_assemble_matrices(g, b, &cfg, s, alpha, beta, Z);
        sol->time_assemble_z = wall_time_sec() - t0;
        if (rc != EM_OK) {
            free(alpha); free(beta); free(Z); free(Omega); free(u_all);
            return rc;
        }

        /* Step 2: Hand Z, alpha, beta to pluggable linsolve package & factorize Z once */
        t0 = wall_time_sec();
        int lrc = em_linsolver_create(cfg.backend, N, EM_LS_SYMMETRIC_PD, &solver);
        if (lrc == EM_LS_OK) lrc = em_linsolver_factorize(solver, Z);
        free(Z);
        if (lrc == EM_LS_OK) lrc = em_matop_create(cfg.backend, N, 1, alpha, &op_alpha);
        free(alpha);
        if (lrc == EM_LS_OK) lrc = em_matop_create(cfg.backend, N, 1, beta, &op_beta);
        free(beta);
        sol->time_factorize = wall_time_sec() - t0;
        sol->backend_used = solver ? em_linsolver_backend_name(solver) : "none";
        sol->precision_used = EM_REAL_NAME;
        sol->storage_used = "in_core";

        if (lrc != EM_LS_OK) {
            em_linsolver_destroy(solver);
            em_matop_destroy(op_alpha);
            em_matop_destroy(op_beta);
            free(Omega);
            free(u_all);
            return EM_ERR_SOLVER;
        }
    } else {
#ifdef EM_ENABLE_MPI
        /* Distributed multi-VM MPI + NCCL + cuSOLVERMp path (zero full N x N allocation) */
        em_dist_choose_layout(N, mpi_rank, mpi_size, &dist_lay);
        size_t loc_elems = dist_lay.lld * dist_lay.loc_n;
        size_t alloc_elems = (loc_elems > 0) ? loc_elems : 1;

        alpha_loc = (em_real_t *)malloc(alloc_elems * sizeof(em_real_t));
        beta_loc = (em_real_t *)malloc(alloc_elems * sizeof(em_real_t));
        Z_loc = (em_real_t *)malloc(alloc_elems * sizeof(em_real_t));
        gamma_march = (em_real_t *)malloc(N * sizeof(em_real_t));
        mv_tmp = (em_real_t *)malloc(N * sizeof(em_real_t));
        if (!alpha_loc || !beta_loc || !Z_loc || !gamma_march || !mv_tmp) {
            free(alpha_loc); free(beta_loc); free(Z_loc);
            free(gamma_march); free(mv_tmp);
            free(Omega); free(u_all);
            return EM_ERR_ALLOC;
        }

        /* Step 1: Select rank GPU & assemble ONLY this rank's 2D block-cyclic tile */
        (void)em_dist_select_device();
        em_dist_barrier();
        t0 = wall_time_sec();
        mat_target_t dtgt;
        memset(&dtgt, 0, sizeof(dtgt));
        dtgt.A = alpha_loc;
        dtgt.B = beta_loc;
        dtgt.N = N;
        dtgt.distributed = 1;
        dtgt.mb = dist_lay.mb;
        dtgt.nb = dist_lay.nb;
        dtgt.nprow = (size_t)dist_lay.nprow;
        dtgt.npcol = (size_t)dist_lay.npcol;
        dtgt.myrow = (size_t)dist_lay.myrow;
        dtgt.mycol = (size_t)dist_lay.mycol;
        dtgt.lld = dist_lay.lld;
        dtgt.loc_n = dist_lay.loc_n;

        rc = assemble_matrices_into(g, b, &cfg, s, &dtgt, Z_loc, NULL, NULL, 0, NULL);
        em_dist_barrier();
        sol->time_assemble_z = wall_time_sec() - t0;
        if (rc != EM_OK) {
            free(alpha_loc); free(beta_loc); free(Z_loc);
            free(gamma_march); free(mv_tmp);
            free(Omega); free(u_all);
            return rc;
        }

        /* Step 2: Initialize NCCL + cuSOLVERMp & factorize distributed Z once */
        em_dist_barrier();
        t0 = wall_time_sec();
        rc = em_dist_create(&dist_lay, &dist_ctx);
        if (rc == EM_OK) rc = em_dist_factorize_z(dist_ctx, Z_loc);
        free(Z_loc);
        Z_loc = NULL;
        em_dist_barrier();
        sol->time_factorize = wall_time_sec() - t0;
        sol->backend_used = dist_ctx ? em_dist_backend_name(dist_ctx) : "none";
        sol->precision_used = EM_REAL_NAME;
        sol->storage_used = "in_core";

        if (rc != EM_OK) {
            em_dist_destroy(dist_ctx);
            free(alpha_loc); free(beta_loc);
            free(gamma_march); free(mv_tmp);
            free(Omega); free(u_all);
            return rc;
        }
#endif
    }

    /* Step 3: Assemble temporally & spatially tested excitation Omega_{m,i} */
    t0 = wall_time_sec();
    rc = em_excitation_assemble_omega(g, b, src, s, I, cfg.quad_tri_mid,
                                      cfg.quad_wire_near, Omega);
    sol->time_omega = wall_time_sec() - t0;
    if (rc != EM_OK) {
        mod_ooc_destroy(&ooc, 1);
        em_linsolver_destroy(solver);
        em_matop_destroy(op_alpha);
        em_matop_destroy(op_beta);
        free(mv_tmp);
#ifdef EM_ENABLE_MPI
        em_dist_destroy(dist_ctx);
        free(alpha_loc); free(beta_loc);
        free(gamma_march);
#endif
        free(Omega);
        free(u_all);
        return rc;
    }

    /* Step 4: Precompute quadrature tiers & history tables for fused MOD loop */
    tri_tier_t tri_tiers[3];
    seg_tier_t seg_tiers[2];
    junc_ring_pts_t *jrings = NULL;
    memset(tri_tiers, 0, sizeof(tri_tiers));
    memset(seg_tiers, 0, sizeof(seg_tiers));

    rc = build_tri_tier(g, cfg.quad_tri_near, &tri_tiers[0]);
    if (rc == EM_OK) rc = build_tri_tier(g, cfg.quad_tri_mid, &tri_tiers[1]);
    if (rc == EM_OK) rc = build_tri_tier(g, cfg.quad_tri_far, &tri_tiers[2]);
    if (rc == EM_OK) rc = build_seg_tier(g, cfg.quad_wire_near, &seg_tiers[0]);
    if (rc == EM_OK) rc = build_seg_tier(g, cfg.quad_wire_far, &seg_tiers[1]);
    if (rc == EM_OK) rc = build_junc_rings(g, b, cfg.quad_junc_duffy, &jrings);

    /*
     * Element-level history buffers (element-major / degree-contiguous for L1
     * cache locality in both CPU 8-obs broadcast SIMD and CUDA warp broadcast):
     *   Triangles:
     *     Ex_tri[tier][(t * n_pts + q) * deg_count + j]
     *     Ey_tri[tier][...], Ez_tri[tier][...]
     *     D_tri_soa[t * deg_count + j]
     *   Wires & junctions:
     *     E_seg[tier][(s * n_pts + q) * deg_count + j], D_seg[s * deg_count + j]
     *     e_junc[j_id * deg_count + j], d_junc[j_id * deg_count + j]
     */
    em_real_t *Ex_tri[3] = {NULL, NULL, NULL};
    em_real_t *Ey_tri[3] = {NULL, NULL, NULL};
    em_real_t *Ez_tri[3] = {NULL, NULL, NULL};
    em_real_t *D_tri_soa = NULL;
    size_t q_total[3] = {0, 0, 0};

    /* SoA geometry, far-tier output buffer & CSR neighbor tiers */
    em_real_t *pos_x[3] = {NULL, NULL, NULL};
    em_real_t *pos_y[3] = {NULL, NULL, NULL};
    em_real_t *pos_z[3] = {NULL, NULL, NULL};
    em_real_t *far_Wx = NULL, *far_Wy = NULL, *far_Wz = NULL, *far_S = NULL;
    em_real_t *tri_cx = NULL, *tri_cy = NULL, *tri_cz = NULL;
    uint8_t *tri_has_rwg = NULL;
    tri_csr_tiers_t tri_csr;
    memset(&tri_csr, 0, sizeof(tri_csr));

    lag_recur_table_t lag_tbl;
    memset(&lag_tbl, 0, sizeof(lag_tbl));
    if (rc == EM_OK) rc = build_lag_recur_table(I, &lag_tbl);

#ifdef EM_ENABLE_CUDA
    em_march_cuda_t *march_cuda = NULL;
    em_real_t *gpu_Wx[3] = {NULL, NULL, NULL};
    em_real_t *gpu_Wy[3] = {NULL, NULL, NULL};
    em_real_t *gpu_Wz[3] = {NULL, NULL, NULL};
    em_real_t *gpu_S[3] = {NULL, NULL, NULL};
    em_real_t *slice_Ex[3] = {NULL, NULL, NULL};
    em_real_t *slice_Ey[3] = {NULL, NULL, NULL};
    em_real_t *slice_Ez[3] = {NULL, NULL, NULL};
    em_real_t *slice_D = NULL;
#endif

    vec3_t *E_seg[2] = {NULL, NULL};
    em_real_t *D_seg = NULL;
    em_real_t *e_junc = NULL;
    em_real_t *d_junc = NULL;

    em_real_t *e_tilde = (em_real_t *)malloc(N * sizeof(em_real_t));
    em_real_t *d_tilde = (em_real_t *)malloc(N * sizeof(em_real_t));
    em_real_t *e_cur = (em_real_t *)malloc(N * sizeof(em_real_t));
    em_real_t *d_cur = (em_real_t *)malloc(N * sizeof(em_real_t));
    em_real_t *gamma = (em_real_t *)malloc(N * sizeof(em_real_t));

    if (!e_tilde || !d_tilde || !e_cur || !d_cur || !gamma) {
        rc = EM_ERR_ALLOC;
    }

    if (rc == EM_OK && g->num_tris > 0 && b->num_rwg > 0) {
        D_tri_soa =
            (em_real_t *)calloc(g->num_tris * deg_count, sizeof(em_real_t));
        tri_cx = (em_real_t *)malloc(g->num_tris * sizeof(em_real_t));
        tri_cy = (em_real_t *)malloc(g->num_tris * sizeof(em_real_t));
        tri_cz = (em_real_t *)malloc(g->num_tris * sizeof(em_real_t));
        tri_has_rwg = (uint8_t *)malloc(g->num_tris * sizeof(uint8_t));
        if (!D_tri_soa || !tri_cx || !tri_cy || !tri_cz || !tri_has_rwg) {
            rc = EM_ERR_ALLOC;
        } else {
            for (size_t t = 0; t < g->num_tris; ++t) {
                tri_cx[t] = g->tri_centroids[t].x;
                tri_cy[t] = g->tri_centroids[t].y;
                tri_cz[t] = g->tri_centroids[t].z;
                tri_has_rwg[t] = (b->tri_inc[t].count > 0) ? 1u : 0u;
            }
        }
        for (int tier = 0; tier < 3 && rc == EM_OK; ++tier) {
            q_total[tier] = g->num_tris * (size_t)tri_tiers[tier].n_pts;
            size_t cnt = q_total[tier] * deg_count;
            Ex_tri[tier] = (em_real_t *)calloc(cnt, sizeof(em_real_t));
            Ey_tri[tier] = (em_real_t *)calloc(cnt, sizeof(em_real_t));
            Ez_tri[tier] = (em_real_t *)calloc(cnt, sizeof(em_real_t));
            pos_x[tier] = (em_real_t *)malloc(q_total[tier] * sizeof(em_real_t));
            pos_y[tier] = (em_real_t *)malloc(q_total[tier] * sizeof(em_real_t));
            pos_z[tier] = (em_real_t *)malloc(q_total[tier] * sizeof(em_real_t));
            if (!Ex_tri[tier] || !Ey_tri[tier] || !Ez_tri[tier] ||
                !pos_x[tier] || !pos_y[tier] || !pos_z[tier]) {
                rc = EM_ERR_ALLOC;
            } else {
                for (size_t k = 0; k < q_total[tier]; ++k) {
                    pos_x[tier][k] = tri_tiers[tier].pos[k].x;
                    pos_y[tier][k] = tri_tiers[tier].pos[k].y;
                    pos_z[tier][k] = tri_tiers[tier].pos[k].z;
                }
            }
        }
        if (rc == EM_OK) {
            far_Wx = (em_real_t *)malloc(q_total[2] * sizeof(em_real_t));
            far_Wy = (em_real_t *)malloc(q_total[2] * sizeof(em_real_t));
            far_Wz = (em_real_t *)malloc(q_total[2] * sizeof(em_real_t));
            far_S = (em_real_t *)malloc(q_total[2] * sizeof(em_real_t));
            if (!far_Wx || !far_Wy || !far_Wz || !far_S) {
                rc = EM_ERR_ALLOC;
            }
        }
        if (rc == EM_OK) {
            rc = build_tri_csr_tiers(g, b, cfg.near_ratio, cfg.mid_ratio,
                                     &tri_csr);
        }
#ifdef EM_ENABLE_CUDA
        if (rc == EM_OK && sol->backend_used &&
            strncmp(sol->backend_used, "cuda", 4) == 0) {
            int n_pts_arr[3] = {tri_tiers[0].n_pts, tri_tiers[1].n_pts,
                                tri_tiers[2].n_pts};
            const em_real_t *px_arr[3] = {pos_x[0], pos_x[1], pos_x[2]};
            const em_real_t *py_arr[3] = {pos_y[0], pos_y[1], pos_y[2]};
            const em_real_t *pz_arr[3] = {pos_z[0], pos_z[1], pos_z[2]};
            const em_real_t *aw_arr[3] = {tri_tiers[0].aw, tri_tiers[1].aw,
                                          tri_tiers[2].aw};
            int crc = em_march_cuda_create(
                g->num_tris, n_pts_arr, px_arr, py_arr, pz_arr, aw_arr,
                tri_cx, tri_cy, tri_cz, g->tri_h, tri_has_rwg, cfg.mid_ratio,
                tri_csr.near_ptr, tri_csr.near_idx, tri_csr.nnz_near,
                tri_csr.mid_ptr, tri_csr.mid_idx, tri_csr.nnz_mid, I, s,
                &march_cuda);
            if (crc == EM_OK) {
                em_march_cuda_set_obs_partition(march_cuda, obs_offset,
                                                obs_stride);
                slice_D = (em_real_t *)calloc(g->num_tris, sizeof(em_real_t));
                if (!slice_D) rc = EM_ERR_ALLOC;
                for (int tier = 0; tier < 3 && rc == EM_OK; ++tier) {
                    gpu_Wx[tier] =
                        (em_real_t *)malloc(q_total[tier] * sizeof(em_real_t));
                    gpu_Wy[tier] =
                        (em_real_t *)malloc(q_total[tier] * sizeof(em_real_t));
                    gpu_Wz[tier] =
                        (em_real_t *)malloc(q_total[tier] * sizeof(em_real_t));
                    gpu_S[tier] =
                        (em_real_t *)malloc(q_total[tier] * sizeof(em_real_t));
                    slice_Ex[tier] =
                        (em_real_t *)calloc(q_total[tier], sizeof(em_real_t));
                    slice_Ey[tier] =
                        (em_real_t *)calloc(q_total[tier], sizeof(em_real_t));
                    slice_Ez[tier] =
                        (em_real_t *)calloc(q_total[tier], sizeof(em_real_t));
                    if (!gpu_Wx[tier] || !gpu_Wy[tier] || !gpu_Wz[tier] ||
                        !gpu_S[tier] || !slice_Ex[tier] || !slice_Ey[tier] ||
                        !slice_Ez[tier]) {
                        rc = EM_ERR_ALLOC;
                    }
                }
            } else if (use_dist) {
                rc = crc;
            }
        }
#endif
    }

#ifdef EM_ENABLE_MPI
    if (rc == EM_OK && use_dist && !use_ooc) {
        /* Upload alpha_loc/beta_loc AFTER march_cuda reserves its ~1 GiB VRAM */
        double t_ab = wall_time_sec();
        rc = em_dist_set_alpha_beta(dist_ctx, alpha_loc, beta_loc, cfg.verbose);
        free(alpha_loc);
        free(beta_loc);
        alpha_loc = NULL;
        beta_loc = NULL;
        sol->time_factorize += (wall_time_sec() - t_ab);
    }
#endif

    if (rc == EM_OK && g->num_segs > 0 &&
        (b->num_wire > 0 || b->num_junc > 0)) {
        D_seg = (em_real_t *)calloc(g->num_segs * deg_count, sizeof(em_real_t));
        if (!D_seg) rc = EM_ERR_ALLOC;
        for (int tier = 0; tier < 2 && rc == EM_OK; ++tier) {
            size_t cnt =
                g->num_segs * (size_t)seg_tiers[tier].n_pts * deg_count;
            E_seg[tier] = (vec3_t *)calloc(cnt, sizeof(vec3_t));
            if (!E_seg[tier]) rc = EM_ERR_ALLOC;
        }
    }

    if (rc == EM_OK && b->num_junc > 0) {
        e_junc =
            (em_real_t *)calloc(b->num_junc * deg_count, sizeof(em_real_t));
        d_junc =
            (em_real_t *)calloc(b->num_junc * deg_count, sizeof(em_real_t));
        if (!e_junc || !d_junc) rc = EM_ERR_ALLOC;
    }

    if (rc != EM_OK) {
        for (int k = 0; k < 3; ++k) {
            free_tri_tier(&tri_tiers[k]);
            free(Ex_tri[k]); free(Ey_tri[k]); free(Ez_tri[k]);
            free(pos_x[k]); free(pos_y[k]); free(pos_z[k]);
#ifdef EM_ENABLE_CUDA
            free(gpu_Wx[k]); free(gpu_Wy[k]); free(gpu_Wz[k]); free(gpu_S[k]);
            free(slice_Ex[k]); free(slice_Ey[k]); free(slice_Ez[k]);
#endif
        }
#ifdef EM_ENABLE_CUDA
        free(slice_D);
        em_march_cuda_destroy(march_cuda);
#endif
        free(far_Wx); free(far_Wy); free(far_Wz); free(far_S);
        free_tri_csr_tiers(&tri_csr);
        free_lag_recur_table(&lag_tbl);
        free(tri_cx); free(tri_cy); free(tri_cz); free(tri_has_rwg);
        for (int k = 0; k < 2; ++k) {
            free_seg_tier(&seg_tiers[k]);
            free(E_seg[k]);
        }
        free(D_tri_soa); free(D_seg); free(e_junc); free(d_junc);
        free_junc_rings(jrings, b->num_junc);
        free(e_tilde); free(d_tilde); free(e_cur); free(d_cur); free(gamma);
        mod_ooc_destroy(&ooc, 1);
        em_linsolver_destroy(solver);
        em_matop_destroy(op_alpha);
        em_matop_destroy(op_beta);
        free(mv_tmp);
#ifdef EM_ENABLE_MPI
        em_dist_destroy(dist_ctx);
        free(alpha_loc); free(beta_loc);
        free(gamma_march);
#endif
        free(Omega);
        free(u_all);
        return rc;
    }

    /* Step 5: Marching-on-in-Degree loop i = 0 .. I */
#ifdef EM_ENABLE_MPI
    if (use_dist) em_dist_barrier();
#endif
    t0 = wall_time_sec();
    size_t j_offset = b->num_rwg + b->num_wire;

    for (int i = 0; i <= I; ++i) {
        /* 5a. Start RHS with Omega_{:,i} */
        memcpy(gamma, Omega + (size_t)i * N, N * sizeof(em_real_t));

        /* 5b. Subtract exact singular j=i history via symmetric matvec */
        if (i >= 1) {
            const em_real_t *u_im1 = u_all + (size_t)(i - 1) * N;
            const em_real_t *u_im2 =
                (i >= 2) ? (u_all + (size_t)(i - 2) * N) : NULL;
            for (size_t n = 0; n < N; ++n) {
                em_real_t um1 = u_im1[n];
                em_real_t um2 = u_im2 ? u_im2[n] : EM_R(0.0);
                e_tilde[n] = um2 + EM_R(2.0) * um1;
                d_tilde[n] = um2 - EM_R(2.0) * um1;
            }
            if (use_ooc) {
                rc = mod_ooc_matvec(&ooc, "alpha", e_tilde, mv_tmp);
                if (rc != EM_OK) break;
                for (size_t n = 0; n < N; ++n) gamma[n] -= c_a * mv_tmp[n];
                rc = mod_ooc_matvec(&ooc, "beta", d_tilde, mv_tmp);
                if (rc != EM_OK) break;
                for (size_t n = 0; n < N; ++n) gamma[n] -= c_b * mv_tmp[n];
#ifdef EM_ENABLE_MPI
                if (use_dist) memset(gamma_march, 0, N * sizeof(em_real_t));
#endif
            } else if (!use_dist) {
                em_matop_matvec(op_alpha, -c_a, e_tilde, EM_R(1.0), gamma);
                em_matop_matvec(op_beta, -c_b, d_tilde, EM_R(1.0), gamma);
            } else {
#ifdef EM_ENABLE_MPI
                rc = em_dist_matvec_alpha(dist_ctx, e_tilde, mv_tmp);
                if (rc != EM_OK) break;
                for (size_t n = 0; n < N; ++n) gamma[n] -= c_a * mv_tmp[n];
                rc = em_dist_matvec_beta(dist_ctx, d_tilde, mv_tmp);
                if (rc != EM_OK) break;
                for (size_t n = 0; n < N; ++n) gamma[n] -= c_b * mv_tmp[n];
                memset(gamma_march, 0, N * sizeof(em_real_t));
#endif
            }
            em_real_t *g_acc = gamma;
#ifdef EM_ENABLE_MPI
            if (use_dist) g_acc = gamma_march;
#endif

            /* 5c. Non-singular j < i fused retarded history across all element pairs */

            /* (i) Observation on RWG triangles (sources: Tri + Seg + Jsurf) */
            if (g->num_tris > 0 && b->num_rwg > 0) {
                int used_cuda_tri = 0;
#ifdef EM_ENABLE_CUDA
                if (march_cuda) {
                    if (em_march_cuda_eval_degree(march_cuda, i, gpu_Wx, gpu_Wy,
                                                  gpu_Wz, gpu_S) == EM_OK) {
                        used_cuda_tri = 1;
                    }
                }
#endif
                if (!used_cuda_tri) {
                    /*
                     * Tier 2 (far) CPU pass: 8-observation x 1-source zero-gather
                     * broadcast SIMD across all far-tier observation points.
                     */
                    const int tier = 2;
                    const tri_tier_t *tt = &tri_tiers[tier];
                    const int nq = tt->n_pts;
                    const size_t n_obs_tot = q_total[tier];
                    const size_t n_blocks = (n_obs_tot + 7u) / 8u;
                    const em_real_t s_over_c = s / EM_C0;
                    const em_real_t x_cutoff =
                        EM_R(4.0) * (em_real_t)i + MOD_LAG_CUTOFF_PAD;
                    const em_real_t inv_4pi =
                        EM_R(1.0) / (EM_R(4.0) * EM_PI);
                    const em_real_t far_ratio =
                        (cfg.mid_ratio > cfg.near_ratio) ? cfg.mid_ratio
                                                         : cfg.near_ratio;

                    #pragma omp parallel for schedule(dynamic, 4)
                    for (size_t blk = 0; blk < n_blocks; ++blk) {
                        const size_t obs0 = blk * 8u;
                        size_t p_lane[8];
                        uint8_t v_lane[8];
                        em_real_t ox[8], oy[8], oz[8];
                        int any_valid = 0;
                        for (int l = 0; l < 8; ++l) {
                            size_t idx = obs0 + (size_t)l;
                            if (idx < n_obs_tot) {
                                size_t p = idx / (size_t)nq;
                                p_lane[l] = p;
                                v_lane[l] = tri_has_rwg[p];
                                ox[l] = pos_x[tier][idx];
                                oy[l] = pos_y[tier][idx];
                                oz[l] = pos_z[tier][idx];
                                if (v_lane[l]) any_valid = 1;
                            } else {
                                p_lane[l] = 0;
                                v_lane[l] = 0;
                                ox[l] = oy[l] = oz[l] = EM_R(0.0);
                            }
                        }
                        if (!any_valid) {
                            for (int l = 0; l < 8 && obs0 + (size_t)l < n_obs_tot; ++l) {
                                far_Wx[obs0 + (size_t)l] = EM_R(0.0);
                                far_Wy[obs0 + (size_t)l] = EM_R(0.0);
                                far_Wz[obs0 + (size_t)l] = EM_R(0.0);
                                far_S[obs0 + (size_t)l] = EM_R(0.0);
                            }
                            continue;
                        }

                        /* Deduplicate the <= 8 test triangles in this 8-pt block */
                        size_t uniq_p[8];
                        int lane_u[8];
                        int n_uniq = 0;
                        for (int l = 0; l < 8; ++l) {
                            if (!v_lane[l]) {
                                lane_u[l] = -1;
                                continue;
                            }
                            int found = -1;
                            for (int u = 0; u < n_uniq; ++u) {
                                if (uniq_p[u] == p_lane[l]) {
                                    found = u;
                                    break;
                                }
                            }
                            if (found < 0) {
                                found = n_uniq;
                                uniq_p[n_uniq++] = p_lane[l];
                            }
                            lane_u[l] = found;
                        }
                        em_real_t ucx[8], ucy[8], ucz[8], uh[8];
                        for (int u = 0; u < n_uniq; ++u) {
                            size_t p = uniq_p[u];
                            ucx[u] = tri_cx[p];
                            ucy[u] = tri_cy[p];
                            ucz[u] = tri_cz[p];
                            uh[u] = g->tri_h[p];
                        }

                        em_real_t wx[8] = {0}, wy[8] = {0}, wz[8] = {0}, sc[8] = {0};

                        for (size_t q = 0; q < g->num_tris; ++q) {
                            if (!tri_has_rwg[q]) continue;
                            em_real_t qcx = tri_cx[q], qcy = tri_cy[q],
                                      qcz = tri_cz[q], qh = g->tri_h[q];
                            uint8_t u_far[8];
                            int any_far = 0;
                            for (int u = 0; u < n_uniq; ++u) {
                                if (uniq_p[u] == q) {
                                    u_far[u] = 0;
                                    continue;
                                }
                                em_real_t dcx = ucx[u] - qcx;
                                em_real_t dcy = ucy[u] - qcy;
                                em_real_t dcz = ucz[u] - qcz;
                                em_real_t dist_c =
                                    EM_SQRT(dcx * dcx + dcy * dcy + dcz * dcz);
                                em_real_t hmax = (uh[u] > qh) ? uh[u] : qh;
                                u_far[u] = (dist_c >= far_ratio * hmax) ? 1u : 0u;
                                any_far |= u_far[u];
                            }
                            if (!any_far) continue;

                            const em_real_t *Dq = D_tri_soa + q * deg_count;
                            const size_t q_base = q * (size_t)nq;
                            for (int b_pt = 0; b_pt < nq; ++b_pt) {
                                const size_t qb = q_base + (size_t)b_pt;
                                const em_real_t sx = pos_x[tier][qb];
                                const em_real_t sy = pos_y[tier][qb];
                                const em_real_t sz = pos_z[tier][qb];
                                const em_real_t sw = tt->aw[qb];
                                const em_real_t *Exq = Ex_tri[tier] + qb * deg_count;
                                const em_real_t *Eyq = Ey_tri[tier] + qb * deg_count;
                                const em_real_t *Ezq = Ez_tri[tier] + qb * deg_count;

                                em_real_t x_arr[8], inv_w[8];
                                int active_simd = 0;
                                for (int l = 0; l < 8; ++l) {
                                    int u = lane_u[l];
                                    if (u < 0 || !u_far[u]) {
                                        x_arr[l] = EM_R(1.0);
                                        inv_w[l] = EM_R(0.0);
                                        continue;
                                    }
                                    em_real_t dx = ox[l] - sx;
                                    em_real_t dy = oy[l] - sy;
                                    em_real_t dz = oz[l] - sz;
                                    em_real_t R = EM_SQRT(dx * dx + dy * dy + dz * dz);
                                    em_real_t x = s_over_c * R;
                                    if (x >= MOD_LAG_SMALL_X_TOL &&
                                        x <= MOD_LAG_DIRECT_X_MAX &&
                                        x <= x_cutoff) {
                                        x_arr[l] = x;
                                        inv_w[l] = (inv_4pi / R) * sw;
                                        active_simd = 1;
                                    } else {
                                        x_arr[l] = EM_R(1.0);
                                        inv_w[l] = EM_R(0.0);
                                        if (x <= x_cutoff) {
                                            accum_lag_pair_qmaj(
                                                R, s, i, sw, Exq, Eyq, Ezq, Dq,
                                                &lag_tbl, &wx[l], &wy[l],
                                                &wz[l], &sc[l]);
                                        }
                                    }
                                }
                                if (active_simd) {
                                    accum_lag_8obs_1src(
                                        i, x_arr, inv_w, Exq, Eyq, Ezq, Dq,
                                        &lag_tbl, wx, wy, wz, sc);
                                }
                            }
                        }

                        for (int l = 0; l < 8 && obs0 + (size_t)l < n_obs_tot; ++l) {
                            size_t idx = obs0 + (size_t)l;
                            far_Wx[idx] = wx[l];
                            far_Wy[idx] = wy[l];
                            far_Wz[idx] = wz[l];
                            far_S[idx] = sc[l];
                        }
                    }
                }

                #pragma omp parallel for schedule(dynamic, 4)
                for (size_t p = obs_offset; p < g->num_tris; p += obs_stride) {
                    const em_tri_inc_t *inc_p = &b->tri_inc[p];
                    if (inc_p->count == 0) continue;

                    int np_b = inc_p->count;
                    em_real_t loc_k[8] = {0}, loc_h[8] = {0};
                    em_real_t *pk =
                        (np_b <= 8)
                            ? loc_k
                            : (em_real_t *)calloc((size_t)np_b,
                                                  sizeof(em_real_t));
                    em_real_t *ph =
                        (np_b <= 8)
                            ? loc_h
                            : (em_real_t *)calloc((size_t)np_b,
                                                  sizeof(em_real_t));

                    /* Source: all RWG triangles q (CUDA GPU or 8-obs SIMD CPU) */
                    if (used_cuda_tri) {
#ifdef EM_ENABLE_CUDA
                        for (int tier = 0; tier < 3; ++tier) {
                            const tri_tier_t *tt = &tri_tiers[tier];
                            int nq = tt->n_pts;
                            size_t base = p * (size_t)nq;
                            const vec3_t *pos_p = tt->pos + base;
                            const em_real_t *aw_p = tt->aw + base;
                            for (int a = 0; a < nq; ++a) {
                                size_t obs = base + (size_t)a;
                                vec3_t Wa = vec3_make(gpu_Wx[tier][obs],
                                                      gpu_Wy[tier][obs],
                                                      gpu_Wz[tier][obs]);
                                em_real_t Sa = gpu_S[tier][obs];
                                vec3_t ra = pos_p[a];
                                em_real_t wa = aw_p[a];
                                for (int im = 0; im < np_b; ++im) {
                                    int m = inc_p->basis_idx[im];
                                    int8_t sm = inc_p->sign[im];
                                    vec3_t fm =
                                        em_rwg_eval(g, &b->rwg[m], sm, ra);
                                    em_real_t dm = (sm > 0)
                                                       ? b->rwg[m].div_plus
                                                       : b->rwg[m].div_minus;
                                    pk[im] += wa * vec3_dot(fm, Wa);
                                    ph[im] += wa * dm * Sa;
                                }
                            }
                        }
#endif
                    } else {
                        const em_real_t s_over_c = s / EM_C0;
                        const em_real_t x_cutoff =
                            EM_R(4.0) * (em_real_t)i + MOD_LAG_CUTOFF_PAD;
                        const em_real_t inv_4pi =
                            EM_R(1.0) / (EM_R(4.0) * EM_PI);

                        /* Test precomputed Tier 2 (far) observation potentials */
                        {
                            const tri_tier_t *tt = &tri_tiers[2];
                            int nq = tt->n_pts;
                            size_t base = p * (size_t)nq;
                            const vec3_t *pos_p = tt->pos + base;
                            const em_real_t *aw_p = tt->aw + base;
                            for (int a = 0; a < nq; ++a) {
                                size_t obs = base + (size_t)a;
                                vec3_t Wa = vec3_make(far_Wx[obs], far_Wy[obs],
                                                      far_Wz[obs]);
                                em_real_t Sa = far_S[obs];
                                vec3_t ra = pos_p[a];
                                em_real_t wa = aw_p[a];
                                for (int im = 0; im < np_b; ++im) {
                                    int m = inc_p->basis_idx[im];
                                    int8_t sm = inc_p->sign[im];
                                    vec3_t fm =
                                        em_rwg_eval(g, &b->rwg[m], sm, ra);
                                    em_real_t dm = (sm > 0)
                                                       ? b->rwg[m].div_plus
                                                       : b->rwg[m].div_minus;
                                    pk[im] += wa * vec3_dot(fm, Wa);
                                    ph[im] += wa * dm * Sa;
                                }
                            }
                        }

                        /* Tier 0 (near) and Tier 1 (mid) via CSR + 8-obs broadcast SIMD */
                        for (int tier = 0; tier < 2; ++tier) {
                            const size_t *rptr =
                                (tier == 0) ? tri_csr.near_ptr : tri_csr.mid_ptr;
                            const uint32_t *cidx =
                                (tier == 0) ? tri_csr.near_idx : tri_csr.mid_idx;
                            size_t e_start = rptr[p];
                            size_t e_end = rptr[p + 1];
                            if (e_start == e_end) continue;

                            const tri_tier_t *tt = &tri_tiers[tier];
                            int nq = tt->n_pts;
                            const vec3_t *pos_p = tt->pos + p * (size_t)nq;
                            const em_real_t *aw_p = tt->aw + p * (size_t)nq;

                            for (int a0 = 0; a0 < nq; a0 += 8) {
                                int n_lanes = (a0 + 8 <= nq) ? 8 : (nq - a0);
                                em_real_t ox[8], oy[8], oz[8];
                                for (int l = 0; l < 8; ++l) {
                                    int idx = a0 + (l < n_lanes ? l : 0);
                                    ox[l] = pos_p[idx].x;
                                    oy[l] = pos_p[idx].y;
                                    oz[l] = pos_p[idx].z;
                                }
                                em_real_t wx[8] = {0}, wy[8] = {0}, wz[8] = {0},
                                          sc[8] = {0};

                                for (size_t ei = e_start; ei < e_end; ++ei) {
                                    size_t q = (size_t)cidx[ei];
                                    const em_real_t *Dq = D_tri_soa + q * deg_count;
                                    size_t q_base = q * (size_t)nq;
                                    for (int b_pt = 0; b_pt < nq; ++b_pt) {
                                        size_t qb = q_base + (size_t)b_pt;
                                        em_real_t sx = pos_x[tier][qb];
                                        em_real_t sy = pos_y[tier][qb];
                                        em_real_t sz = pos_z[tier][qb];
                                        em_real_t sw = tt->aw[qb];
                                        const em_real_t *Exq =
                                            Ex_tri[tier] + qb * deg_count;
                                        const em_real_t *Eyq =
                                            Ey_tri[tier] + qb * deg_count;
                                        const em_real_t *Ezq =
                                            Ez_tri[tier] + qb * deg_count;

                                        em_real_t x_arr[8], inv_w[8];
                                        int active_simd = 0;
                                        for (int l = 0; l < 8; ++l) {
                                            if (l >= n_lanes) {
                                                x_arr[l] = EM_R(1.0);
                                                inv_w[l] = EM_R(0.0);
                                                continue;
                                            }
                                            em_real_t dx = ox[l] - sx;
                                            em_real_t dy = oy[l] - sy;
                                            em_real_t dz = oz[l] - sz;
                                            em_real_t R = EM_SQRT(
                                                dx * dx + dy * dy + dz * dz);
                                            em_real_t x = s_over_c * R;
                                            if (x >= MOD_LAG_SMALL_X_TOL &&
                                                x <= MOD_LAG_DIRECT_X_MAX &&
                                                x <= x_cutoff) {
                                                x_arr[l] = x;
                                                inv_w[l] = (inv_4pi / R) * sw;
                                                active_simd = 1;
                                            } else {
                                                x_arr[l] = EM_R(1.0);
                                                inv_w[l] = EM_R(0.0);
                                                if (x <= x_cutoff) {
                                                    accum_lag_pair_qmaj(
                                                        R, s, i, sw, Exq, Eyq,
                                                        Ezq, Dq, &lag_tbl,
                                                        &wx[l], &wy[l], &wz[l],
                                                        &sc[l]);
                                                }
                                            }
                                        }
                                        if (active_simd) {
                                            accum_lag_8obs_1src(
                                                i, x_arr, inv_w, Exq, Eyq, Ezq,
                                                Dq, &lag_tbl, wx, wy, wz, sc);
                                        }
                                    }
                                }

                                for (int l = 0; l < n_lanes; ++l) {
                                    int a = a0 + l;
                                    vec3_t Wa = vec3_make(wx[l], wy[l], wz[l]);
                                    em_real_t Sa = sc[l];
                                    vec3_t ra = pos_p[a];
                                    em_real_t wa = aw_p[a];
                                    for (int im = 0; im < np_b; ++im) {
                                        int m = inc_p->basis_idx[im];
                                        int8_t sm = inc_p->sign[im];
                                        vec3_t fm =
                                            em_rwg_eval(g, &b->rwg[m], sm, ra);
                                        em_real_t dm = (sm > 0)
                                                           ? b->rwg[m].div_plus
                                                           : b->rwg[m].div_minus;
                                        pk[im] += wa * vec3_dot(fm, Wa);
                                        ph[im] += wa * dm * Sa;
                                    }
                                }
                            }
                        }
                    }

                    /* Source: all wire segments v (WIRE + JUNCTION wire halves) */
                    if (g->num_segs > 0 &&
                        (b->num_wire > 0 || b->num_junc > 0)) {
                        for (size_t v = 0; v < g->num_segs; ++v) {
                            if (b->seg_inc[v].count == 0) continue;
                            int tier = classify_tri_seg(g, p, v, cfg.near_ratio,
                                                        cfg.mid_ratio);
                            const tri_tier_t *tt = &tri_tiers[tier];
                            const seg_tier_t *st =
                                &seg_tiers[(tier == 0) ? 0 : 1];
                            int nqp = tt->n_pts;
                            int nqv = st->n_pts;
                            const vec3_t *pos_p = tt->pos + p * (size_t)nqp;
                            const em_real_t *aw_p = tt->aw + p * (size_t)nqp;
                            const vec3_t *pos_v = st->pos + v * (size_t)nqv;
                            const em_real_t *lw_v = st->lw + v * (size_t)nqv;
                            const em_real_t *Dv = D_seg + v * deg_count;
                            em_real_t av2 =
                                g->segs[v].radius * g->segs[v].radius;
                            int s_tier = (tier == 0) ? 0 : 1;

                            for (int a = 0; a < nqp; ++a) {
                                vec3_t ra = pos_p[a];
                                vec3_t Wa = vec3_zero();
                                em_real_t Sa = EM_R(0.0);
                                for (int b_pt = 0; b_pt < nqv; ++b_pt) {
                                    em_real_t R = EM_SQRT(
                                        vec3_dist2(ra, pos_v[b_pt]) + av2);
                                    const vec3_t *Evb =
                                        E_seg[s_tier] +
                                        (v * (size_t)nqv + (size_t)b_pt) *
                                            deg_count;
                                    accum_lag_pair(R, s, i, lw_v[b_pt], Evb, Dv,
                                                   &Wa, &Sa);
                                }
                                em_real_t wa = aw_p[a];
                                for (int im = 0; im < np_b; ++im) {
                                    int m = inc_p->basis_idx[im];
                                    int8_t sm = inc_p->sign[im];
                                    vec3_t fm =
                                        em_rwg_eval(g, &b->rwg[m], sm, ra);
                                    em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                            : b->rwg[m].div_minus;
                                    pk[im] += wa * vec3_dot(fm, Wa);
                                    ph[im] += wa * dm * Sa;
                                }
                            }
                        }
                    }

                    /* Source: all junction surface rings j */
                    for (size_t j = 0; j < b->num_junc; ++j) {
                        const junc_ring_pts_t *jr = &jrings[j];
                        const em_real_t *ej = e_junc + j * deg_count;
                        const em_real_t *dj = d_junc + j * deg_count;
                        em_real_t dist =
                            vec3_dist(b->junc[j].junc_pos, g->tri_centroids[p]);
                        int near =
                            (dist < (cfg.near_ratio + EM_R(1.5)) * g->tri_h[p]);
                        const tri_tier_t *tt = &tri_tiers[near ? 0 : 2];
                        int nqp = tt->n_pts;
                        const vec3_t *pos_p = tt->pos + p * (size_t)nqp;
                        const em_real_t *aw_p = tt->aw + p * (size_t)nqp;

                        for (int a = 0; a < nqp; ++a) {
                            vec3_t ra = pos_p[a];
                            vec3_t Wa = vec3_zero();
                            em_real_t Sa = EM_R(0.0);
                            for (int b_pt = 0; b_pt < jr->n_pts; ++b_pt) {
                                em_real_t R = vec3_dist(ra, jr->pos[b_pt]);
                                em_real_t es = EM_R(0.0), ds = EM_R(0.0);
                                accum_lag_scalar(R, s, i, ej, dj, &es, &ds);
                                Wa = vec3_axpy(es, jr->f_dS[b_pt], Wa);
                                Sa += ds * jr->div_dS[b_pt];
                            }
                            em_real_t wa = aw_p[a];
                            for (int im = 0; im < np_b; ++im) {
                                int m = inc_p->basis_idx[im];
                                int8_t sm = inc_p->sign[im];
                                vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                                em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                        : b->rwg[m].div_minus;
                                pk[im] += wa * vec3_dot(fm, Wa);
                                ph[im] += wa * dm * Sa;
                            }
                        }
                    }

                    for (int im = 0; im < np_b; ++im) {
                        int m = inc_p->basis_idx[im];
                        em_real_t contrib = -(c_a * pk[im] + c_b * ph[im]);
                        #pragma omp atomic
                        g_acc[m] += contrib;
                    }
                    if (np_b > 8) {
                        free(pk);
                        free(ph);
                    }
                }
            }

            /* (ii) Observation on wire segments (WIRE + JUNCTION wire halves) */
            if (g->num_segs > 0 && (b->num_wire > 0 || b->num_junc > 0)) {
                #pragma omp parallel for schedule(dynamic, 4)
                for (size_t u = obs_offset; u < g->num_segs; u += obs_stride) {
                    const em_seg_inc_t *inc_u = &b->seg_inc[u];
                    if (inc_u->count == 0) continue;

                    int nu_b = inc_u->count;
                    em_real_t loc_k[8] = {0}, loc_h[8] = {0};
                    em_real_t *pk =
                        (nu_b <= 8)
                            ? loc_k
                            : (em_real_t *)calloc((size_t)nu_b,
                                                  sizeof(em_real_t));
                    em_real_t *ph =
                        (nu_b <= 8)
                            ? loc_h
                            : (em_real_t *)calloc((size_t)nu_b,
                                                  sizeof(em_real_t));

                    /* Source: all wire segments v */
                    for (size_t v = 0; v < g->num_segs; ++v) {
                        if (b->seg_inc[v].count == 0) continue;
                        int near = is_seg_pair_near(g, u, v, cfg.near_ratio);
                        int tier = near ? 0 : 1;
                        const seg_tier_t *st = &seg_tiers[tier];
                        int nq = st->n_pts;
                        const vec3_t *pos_u = st->pos + u * (size_t)nq;
                        const em_real_t *lw_u = st->lw + u * (size_t)nq;
                        const vec3_t *pos_v = st->pos + v * (size_t)nq;
                        const em_real_t *lw_v = st->lw + v * (size_t)nq;
                        const em_real_t *Dv = D_seg + v * deg_count;
                        em_real_t a2 =
                            EM_R(0.5) * (g->segs[u].radius * g->segs[u].radius +
                                         g->segs[v].radius * g->segs[v].radius);

                        for (int a = 0; a < nq; ++a) {
                            vec3_t ra = pos_u[a];
                            vec3_t Wa = vec3_zero();
                            em_real_t Sa = EM_R(0.0);
                            for (int b_pt = 0; b_pt < nq; ++b_pt) {
                                em_real_t R =
                                    EM_SQRT(vec3_dist2(ra, pos_v[b_pt]) + a2);
                                const vec3_t *Evb =
                                    E_seg[tier] +
                                    (v * (size_t)nq + (size_t)b_pt) * deg_count;
                                accum_lag_pair(R, s, i, lw_v[b_pt], Evb, Dv,
                                               &Wa, &Sa);
                            }
                            em_real_t wa = lw_u[a];
                            for (int im = 0; im < nu_b; ++im) {
                                int m = inc_u->basis_idx[im];
                                int8_t sm = inc_u->sign[im];
                                vec3_t fm = em_seg_basis_eval(g, b, m, sm, ra);
                                em_real_t dm = em_seg_basis_div(b, m, sm);
                                pk[im] += wa * vec3_dot(fm, Wa);
                                ph[im] += wa * dm * Sa;
                            }
                        }
                    }

                    /* Source: all RWG triangles q */
                    if (g->num_tris > 0 && b->num_rwg > 0) {
                        em_real_t au2 = g->segs[u].radius * g->segs[u].radius;
                        for (size_t q = 0; q < g->num_tris; ++q) {
                            if (b->tri_inc[q].count == 0) continue;
                            int tier = classify_tri_seg(g, q, u, cfg.near_ratio,
                                                        cfg.mid_ratio);
                            const tri_tier_t *tt = &tri_tiers[tier];
                            const seg_tier_t *st =
                                &seg_tiers[(tier == 0) ? 0 : 1];
                            int nqu = st->n_pts;
                            int nqq = tt->n_pts;
                            const vec3_t *pos_u = st->pos + u * (size_t)nqu;
                            const em_real_t *lw_u = st->lw + u * (size_t)nqu;
                            const vec3_t *pos_q = tt->pos + q * (size_t)nqq;
                            const em_real_t *aw_q = tt->aw + q * (size_t)nqq;

                            for (int a = 0; a < nqu; ++a) {
                                vec3_t ra = pos_u[a];
                                vec3_t Wa = vec3_zero();
                                em_real_t Sa = EM_R(0.0);
                                for (int b_pt = 0; b_pt < nqq; ++b_pt) {
                                    em_real_t R = EM_SQRT(
                                        vec3_dist2(ra, pos_q[b_pt]) + au2);
                                    size_t qb = q * (size_t)nqq + (size_t)b_pt;
                                    accum_lag_pair_qmaj(
                                        R, s, i, aw_q[b_pt],
                                        Ex_tri[tier] + qb * deg_count,
                                        Ey_tri[tier] + qb * deg_count,
                                        Ez_tri[tier] + qb * deg_count,
                                        D_tri_soa + q * deg_count, &lag_tbl,
                                        &Wa.x, &Wa.y, &Wa.z, &Sa);
                                }
                                em_real_t wa = lw_u[a];
                                for (int im = 0; im < nu_b; ++im) {
                                    int m = inc_u->basis_idx[im];
                                    int8_t sm = inc_u->sign[im];
                                    vec3_t fm =
                                        em_seg_basis_eval(g, b, m, sm, ra);
                                    em_real_t dm = em_seg_basis_div(b, m, sm);
                                    pk[im] += wa * vec3_dot(fm, Wa);
                                    ph[im] += wa * dm * Sa;
                                }
                            }
                        }
                    }

                    /* Source: all junction surface rings j */
                    if (b->num_junc > 0) {
                        em_real_t au2 = g->segs[u].radius * g->segs[u].radius;
                        for (size_t j = 0; j < b->num_junc; ++j) {
                            const junc_ring_pts_t *jr = &jrings[j];
                            const em_real_t *ej = e_junc + j * deg_count;
                            const em_real_t *dj = d_junc + j * deg_count;
                            em_real_t dist = vec3_dist(b->junc[j].junc_pos,
                                                       g->segs[u].midpoint);
                            int near =
                                (dist < (cfg.near_ratio + EM_R(1.5)) *
                                            g->segs[u].length) ||
                                ((int)u == b->junc[j].seg_idx);
                            const seg_tier_t *st = &seg_tiers[near ? 0 : 1];
                            int nqu = st->n_pts;
                            const vec3_t *pos_u = st->pos + u * (size_t)nqu;
                            const em_real_t *lw_u = st->lw + u * (size_t)nqu;

                            for (int a = 0; a < nqu; ++a) {
                                vec3_t ra = pos_u[a];
                                vec3_t Wa = vec3_zero();
                                em_real_t Sa = EM_R(0.0);
                                for (int b_pt = 0; b_pt < jr->n_pts; ++b_pt) {
                                    em_real_t R = EM_SQRT(
                                        vec3_dist2(ra, jr->pos[b_pt]) + au2);
                                    em_real_t es = EM_R(0.0), ds = EM_R(0.0);
                                    accum_lag_scalar(R, s, i, ej, dj, &es, &ds);
                                    Wa = vec3_axpy(es, jr->f_dS[b_pt], Wa);
                                    Sa += ds * jr->div_dS[b_pt];
                                }
                                em_real_t wa = lw_u[a];
                                for (int im = 0; im < nu_b; ++im) {
                                    int m = inc_u->basis_idx[im];
                                    int8_t sm = inc_u->sign[im];
                                    vec3_t fm =
                                        em_seg_basis_eval(g, b, m, sm, ra);
                                    em_real_t dm = em_seg_basis_div(b, m, sm);
                                    pk[im] += wa * vec3_dot(fm, Wa);
                                    ph[im] += wa * dm * Sa;
                                }
                            }
                        }
                    }

                    for (int im = 0; im < nu_b; ++im) {
                        int m = inc_u->basis_idx[im];
                        em_real_t contrib = -(c_a * pk[im] + c_b * ph[im]);
                        #pragma omp atomic
                        g_acc[m] += contrib;
                    }
                    if (nu_b > 8) {
                        free(pk);
                        free(ph);
                    }
                }
            }

            /* (iii) Observation on junction surface attachment rings */
            for (size_t j = obs_offset; j < b->num_junc; j += obs_stride) {
                const junc_ring_pts_t *jr = &jrings[j];
                vec3_t vj = b->junc[j].junc_pos;
                em_real_t a1 = b->junc[j].wire_radius;
                em_real_t k_sum = EM_R(0.0), h_sum = EM_R(0.0);

                #pragma omp parallel for reduction(+:k_sum, h_sum) schedule(static)
                for (int a = 0; a < jr->n_pts; ++a) {
                    vec3_t ra = jr->pos[a];
                    vec3_t fa = jr->f_dS[a];
                    em_real_t da = jr->div_dS[a];
                    vec3_t Wa = vec3_zero();
                    em_real_t Sa = EM_R(0.0);

                    /* Source: all RWG triangles q */
                    for (size_t q = 0; q < g->num_tris; ++q) {
                        if (b->tri_inc[q].count == 0) continue;
                        em_real_t dist = vec3_dist(vj, g->tri_centroids[q]);
                        int near =
                            (dist < (cfg.near_ratio + EM_R(1.5)) * g->tri_h[q]);
                        int tier = near ? 0 : 2;
                        const tri_tier_t *tt = &tri_tiers[tier];
                        int nqq = tt->n_pts;
                        const vec3_t *pos_q = tt->pos + q * (size_t)nqq;
                        const em_real_t *aw_q = tt->aw + q * (size_t)nqq;

                        for (int b_pt = 0; b_pt < nqq; ++b_pt) {
                            em_real_t R = vec3_dist(ra, pos_q[b_pt]);
                            size_t qb = q * (size_t)nqq + (size_t)b_pt;
                            accum_lag_pair_qmaj(
                                R, s, i, aw_q[b_pt],
                                Ex_tri[tier] + qb * deg_count,
                                Ey_tri[tier] + qb * deg_count,
                                Ez_tri[tier] + qb * deg_count,
                                D_tri_soa + q * deg_count, &lag_tbl,
                                &Wa.x, &Wa.y, &Wa.z, &Sa);
                        }
                    }

                    /* Source: all wire segments v */
                    for (size_t v = 0; v < g->num_segs; ++v) {
                        if (b->seg_inc[v].count == 0) continue;
                        em_real_t dist = vec3_dist(vj, g->segs[v].midpoint);
                        int near =
                            (dist < (cfg.near_ratio + EM_R(1.5)) *
                                        g->segs[v].length) ||
                            ((int)v == b->junc[j].seg_idx);
                        int tier = near ? 0 : 1;
                        const seg_tier_t *st = &seg_tiers[tier];
                        int nqv = st->n_pts;
                        const vec3_t *pos_v = st->pos + v * (size_t)nqv;
                        const em_real_t *lw_v = st->lw + v * (size_t)nqv;
                        const em_real_t *Dv = D_seg + v * deg_count;
                        em_real_t av2 = g->segs[v].radius * g->segs[v].radius;

                        for (int b_pt = 0; b_pt < nqv; ++b_pt) {
                            em_real_t R =
                                EM_SQRT(vec3_dist2(ra, pos_v[b_pt]) + av2);
                            const vec3_t *Evb =
                                E_seg[tier] +
                                (v * (size_t)nqv + (size_t)b_pt) * deg_count;
                            accum_lag_pair(R, s, i, lw_v[b_pt], Evb, Dv, &Wa,
                                           &Sa);
                        }
                    }

                    /* Source: all junction surface rings j2 */
                    for (size_t j2 = 0; j2 < b->num_junc; ++j2) {
                        const junc_ring_pts_t *r2 = &jrings[j2];
                        const em_real_t *ej2 = e_junc + j2 * deg_count;
                        const em_real_t *dj2 = d_junc + j2 * deg_count;
                        em_real_t a2 = b->junc[j2].wire_radius;
                        em_real_t reg2 = EM_R(0.5) * (a1 * a1 + a2 * a2);

                        for (int b_pt = 0; b_pt < r2->n_pts; ++b_pt) {
                            em_real_t R =
                                EM_SQRT(vec3_dist2(ra, r2->pos[b_pt]) + reg2);
                            em_real_t es = EM_R(0.0), ds = EM_R(0.0);
                            accum_lag_scalar(R, s, i, ej2, dj2, &es, &ds);
                            Wa = vec3_axpy(es, r2->f_dS[b_pt], Wa);
                            Sa += ds * r2->div_dS[b_pt];
                        }
                    }

                    k_sum += vec3_dot(fa, Wa);
                    h_sum += da * Sa;
                }

                g_acc[j_offset + j] -= (c_a * k_sum + c_b * h_sum);
            }

#ifdef EM_ENABLE_MPI
            if (use_dist) {
                rc = em_dist_allreduce_sum(gamma_march, N);
                if (rc != EM_OK) break;
                for (size_t m = 0; m < N; ++m) {
                    gamma[m] += gamma_march[m];
                }
            }
#endif
        }

        /* 5d. Solve Z * u_{:,i} = gamma_{:,i} via OOC, pluggable, or distributed solver */
        em_real_t *u_i = u_all + (size_t)i * N;
        if (use_ooc) {
            rc = mod_ooc_solve_lu(&ooc, gamma, u_i);
            if (rc != EM_OK) break;
            if (cfg.verbose && mpi_rank == 0 &&
                (i == 1 || (i % 10) == 0 || i == I)) {
                printf("[em-mod-ooc] degree %d/%d (march elapsed %.1fs, ooc_io=%.1fs)\n",
                       i, I, wall_time_sec() - t0, ooc.time_ooc_io);
                fflush(stdout);
            }
        } else if (!use_dist) {
            int lrc = em_linsolver_solve(solver, gamma, u_i);
            if (lrc != EM_LS_OK) {
                rc = EM_ERR_SOLVER;
                break;
            }
        } else {
#ifdef EM_ENABLE_MPI
            rc = em_dist_solve_z(dist_ctx, gamma, u_i);
            if (rc != EM_OK) break;
            if (cfg.verbose && mpi_rank == 0 && (i == 1 || (i % 10) == 0 || i == I)) {
                printf("[em-mod-mpi] degree %d/%d (march elapsed %.1fs)\n",
                       i, I, wall_time_sec() - t0);
                fflush(stdout);
            }
#endif
        }

        /* 5e. Compute e_{n,i}, d_{n,i} (Eqs. 3.8-3.9) and populate history degree i */
        for (size_t n = 0; n < N; ++n) {
            em_real_t um1 =
                (i >= 1) ? u_all[(size_t)(i - 1) * N + n] : EM_R(0.0);
            em_real_t um2 =
                (i >= 2) ? u_all[(size_t)(i - 2) * N + n] : EM_R(0.0);
            e_cur[n] = um2 + EM_R(2.0) * um1 + u_i[n];
            d_cur[n] = um2 - EM_R(2.0) * um1 + u_i[n];
        }

        if (g->num_tris > 0 && b->num_rwg > 0) {
            #pragma omp parallel for schedule(static)
            for (size_t t = 0; t < g->num_tris; ++t) {
                const em_tri_inc_t *inc = &b->tri_inc[t];
                if (inc->count == 0) continue;

                em_real_t dt = EM_R(0.0);
                for (int k = 0; k < inc->count; ++k) {
                    int n = inc->basis_idx[k];
                    em_real_t dn = (inc->sign[k] > 0) ? b->rwg[n].div_plus
                                                      : b->rwg[n].div_minus;
                    dt += d_cur[n] * dn;
                }
                D_tri_soa[t * deg_count + (size_t)i] = dt;
#ifdef EM_ENABLE_CUDA
                if (slice_D) slice_D[t] = dt;
#endif

                for (int tier = 0; tier < 3; ++tier) {
                    int nq = tri_tiers[tier].n_pts;
                    size_t base = t * (size_t)nq;
                    const vec3_t *pos_t = tri_tiers[tier].pos + base;
                    for (int q = 0; q < nq; ++q) {
                        vec3_t et = vec3_zero();
                        for (int k = 0; k < inc->count; ++k) {
                            int n = inc->basis_idx[k];
                            vec3_t fn = em_rwg_eval(g, &b->rwg[n], inc->sign[k],
                                                    pos_t[q]);
                            et = vec3_axpy(e_cur[n], fn, et);
                        }
                        size_t pt = base + (size_t)q;
                        size_t off = pt * deg_count + (size_t)i;
                        Ex_tri[tier][off] = et.x;
                        Ey_tri[tier][off] = et.y;
                        Ez_tri[tier][off] = et.z;
#ifdef EM_ENABLE_CUDA
                        if (slice_Ex[tier]) {
                            slice_Ex[tier][pt] = et.x;
                            slice_Ey[tier][pt] = et.y;
                            slice_Ez[tier][pt] = et.z;
                        }
#endif
                    }
                }
            }
#ifdef EM_ENABLE_CUDA
            if (march_cuda && i < I) {
                const em_real_t *cx[3] = {slice_Ex[0], slice_Ex[1], slice_Ex[2]};
                const em_real_t *cy[3] = {slice_Ey[0], slice_Ey[1], slice_Ey[2]};
                const em_real_t *cz[3] = {slice_Ez[0], slice_Ez[1], slice_Ez[2]};
                if (em_march_cuda_push_degree(march_cuda, i, cx, cy, cz,
                                              slice_D) != EM_OK) {
                    em_march_cuda_destroy(march_cuda);
                    march_cuda = NULL;
                }
            }
#endif
        }

        if (g->num_segs > 0 && (b->num_wire > 0 || b->num_junc > 0)) {
            #pragma omp parallel for schedule(static)
            for (size_t seg = 0; seg < g->num_segs; ++seg) {
                const em_seg_inc_t *inc = &b->seg_inc[seg];
                if (inc->count == 0) continue;

                em_real_t ds = EM_R(0.0);
                for (int k = 0; k < inc->count; ++k) {
                    int n = inc->basis_idx[k];
                    ds += d_cur[n] * em_seg_basis_div(b, n, inc->sign[k]);
                }
                D_seg[seg * deg_count + (size_t)i] = ds;

                for (int tier = 0; tier < 2; ++tier) {
                    int nq = seg_tiers[tier].n_pts;
                    const vec3_t *pos_s =
                        seg_tiers[tier].pos + seg * (size_t)nq;
                    for (int q = 0; q < nq; ++q) {
                        vec3_t es = vec3_zero();
                        for (int k = 0; k < inc->count; ++k) {
                            int n = inc->basis_idx[k];
                            vec3_t fn = em_seg_basis_eval(g, b, n, inc->sign[k],
                                                          pos_s[q]);
                            es = vec3_axpy(e_cur[n], fn, es);
                        }
                        E_seg[tier][(seg * (size_t)nq + (size_t)q) * deg_count +
                                    (size_t)i] = es;
                    }
                }
            }
        }

        for (size_t j = 0; j < b->num_junc; ++j) {
            e_junc[j * deg_count + (size_t)i] = e_cur[j_offset + j];
            d_junc[j * deg_count + (size_t)i] = d_cur[j_offset + j];
        }
    }
#ifdef EM_ENABLE_MPI
    if (use_dist) em_dist_barrier();
#endif
    sol->time_march = wall_time_sec() - t0;

    /* Cleanup temporaries */
    for (int k = 0; k < 3; ++k) {
        free_tri_tier(&tri_tiers[k]);
        free(Ex_tri[k]);
        free(Ey_tri[k]);
        free(Ez_tri[k]);
        free(pos_x[k]);
        free(pos_y[k]);
        free(pos_z[k]);
#ifdef EM_ENABLE_CUDA
        free(gpu_Wx[k]);
        free(gpu_Wy[k]);
        free(gpu_Wz[k]);
        free(gpu_S[k]);
        free(slice_Ex[k]);
        free(slice_Ey[k]);
        free(slice_Ez[k]);
#endif
    }
#ifdef EM_ENABLE_CUDA
    free(slice_D);
    em_march_cuda_destroy(march_cuda);
#endif
    free(far_Wx);
    free(far_Wy);
    free(far_Wz);
    free(far_S);
    free_tri_csr_tiers(&tri_csr);
    free_lag_recur_table(&lag_tbl);
    free(tri_cx);
    free(tri_cy);
    free(tri_cz);
    free(tri_has_rwg);
    for (int k = 0; k < 2; ++k) {
        free_seg_tier(&seg_tiers[k]);
        free(E_seg[k]);
    }
    free(D_tri_soa);
    free(D_seg);
    free(e_junc);
    free(d_junc);
    free_junc_rings(jrings, b->num_junc);
    free(e_tilde);
    free(d_tilde);
    free(e_cur);
    free(d_cur);
    free(gamma);
    double t_ooc_io_final = ooc.time_ooc_io;
    mod_ooc_destroy(&ooc, rc != EM_OK);
    em_linsolver_destroy(solver);
    em_matop_destroy(op_alpha);
    em_matop_destroy(op_beta);
    free(mv_tmp);
#ifdef EM_ENABLE_MPI
    em_dist_destroy(dist_ctx);
    free(alpha_loc);
    free(beta_loc);
    free(gamma_march);
#endif
    free(Omega);

    if (rc != EM_OK) {
        free(u_all);
        return rc;
    }

    sol->num_basis = N;
    sol->max_degree = I;
    sol->s = s;
    sol->u = u_all;
    sol->time_ooc_io = t_ooc_io_final;

    if (cfg.verbose && mpi_rank == 0) {
        printf("[em-mod] N=%zu (rwg=%zu, wire=%zu, junc=%zu), I=%d, s=%.6e, "
               "precision=%s, storage=%s, backend=%s",
               N, b->num_rwg, b->num_wire, b->num_junc, I, (double)s,
               sol->precision_used, sol->storage_used ? sol->storage_used : "in_core",
               sol->backend_used);
        if (use_dist) {
            printf(" (ranks=%d)", mpi_size);
        }
        if (use_ooc) {
            printf(" (slabs=%zu, B=%zu)", sol->ooc_num_slabs, sol->ooc_slab_cols);
        }
        printf("\n");
        if (use_ooc) {
            printf("[em-mod] timing (s): assemble_Z=%.3f, factorize=%.3f, "
                   "omega=%.3f, march=%.3f (ooc_io=%.3f)\n",
                   sol->time_assemble_z, sol->time_factorize, sol->time_omega,
                   sol->time_march, sol->time_ooc_io);
        } else {
            printf("[em-mod] timing (s): assemble_Z=%.3f, factorize=%.3f, "
                   "omega=%.3f, march=%.3f\n",
                   sol->time_assemble_z, sol->time_factorize, sol->time_omega,
                   sol->time_march);
        }
        fflush(stdout);
    }

    return EM_OK;
}

void em_mod_solution_free(em_mod_solution_t *sol) {
    if (!sol) return;
    free(sol->u);
    memset(sol, 0, sizeof(*sol));
}

/* ---------------- Time-Domain Basis Weight Reconstruction ---------------- */

int em_mod_reconstruct_weights(const em_mod_solution_t *sol,
                               const em_real_t *times, size_t n_times,
                               em_real_t *out_I_weights,
                               em_real_t *out_u_weights) {
    if (!sol || !sol->u || !times || n_times == 0) return EM_ERR_INVALID_ARG;
    if (!out_I_weights && !out_u_weights) return EM_OK;

    size_t N = sol->num_basis;
    int I = sol->max_degree;
    em_real_t half_s = EM_R(0.5) * sol->s;
    int err = 0;

    #pragma omp parallel
    {
        em_real_t *phi = (em_real_t *)malloc((size_t)(I + 3) * sizeof(em_real_t));
        if (!phi) {
            #pragma omp atomic write
            err = 1;
        }
        #pragma omp for schedule(static)
        for (size_t k = 0; k < n_times; ++k) {
            if (!phi) continue;
            em_laguerre_phi_all(sol->s * times[k], I + 2, phi);

            em_real_t *row_I = out_I_weights ? (out_I_weights + k * N) : NULL;
            em_real_t *row_u = out_u_weights ? (out_u_weights + k * N) : NULL;
            if (row_I) memset(row_I, 0, N * sizeof(em_real_t));
            if (row_u) memset(row_u, 0, N * sizeof(em_real_t));

            for (int j = 0; j <= I; ++j) {
                const em_real_t *u_j = sol->u + (size_t)j * N;
                if (row_I) {
                    /* Eq. (3.4): du_n/dt = (s/2) * sum u_{n,j} * (phi_j - phi_{j+2}) */
                    em_real_t wI = half_s * (phi[j] - phi[j + 2]);
                    if (wI != EM_R(0.0)) {
                        for (size_t n = 0; n < N; ++n) {
                            row_I[n] += wI * u_j[n];
                        }
                    }
                }
                if (row_u) {
                    /* Eq. (3.1): u_n(t) = sum u_{n,j} * (phi_j - 2*phi_{j+1} + phi_{j+2}) */
                    em_real_t wu = phi[j] - EM_R(2.0) * phi[j + 1] + phi[j + 2];
                    if (wu != EM_R(0.0)) {
                        for (size_t n = 0; n < N; ++n) {
                            row_u[n] += wu * u_j[n];
                        }
                    }
                }
            }
        }
        free(phi);
    }

    return err ? EM_ERR_ALLOC : EM_OK;
}

int em_mod_reconstruct_single(const em_mod_solution_t *sol, size_t basis_idx,
                              const em_real_t *times, size_t n_times,
                              em_real_t *out_I) {
    if (!sol || !sol->u || !times || !out_I || basis_idx >= sol->num_basis) {
        return EM_ERR_INVALID_ARG;
    }
    size_t N = sol->num_basis;
    int I = sol->max_degree;
    em_real_t half_s = EM_R(0.5) * sol->s;
    em_real_t *phi = (em_real_t *)malloc((size_t)(I + 3) * sizeof(em_real_t));
    if (!phi) return EM_ERR_ALLOC;

    for (size_t k = 0; k < n_times; ++k) {
        em_laguerre_phi_all(sol->s * times[k], I + 2, phi);
        em_real_t sum = EM_R(0.0);
        for (int j = 0; j <= I; ++j) {
            sum += sol->u[(size_t)j * N + basis_idx] * (phi[j] - phi[j + 2]);
        }
        out_I[k] = half_s * sum;
    }

    free(phi);
    return EM_OK;
}
