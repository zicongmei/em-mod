#include "mod_solver.h"
#include "laguerre.h"
#include "quadrature.h"
#include "singularity.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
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
    timespec_get(&ts, TIME_UTC);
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

/* Atomic symmetric scatter for self-element blocks (m <= n: diagonal added once). */
static inline void scatter_sym(em_real_t *A, em_real_t *B, size_t N,
                               size_t m, size_t n, em_real_t da, em_real_t db) {
    #pragma omp atomic
    A[n * N + m] += da;
    #pragma omp atomic
    B[n * N + m] += db;
    if (m != n) {
        #pragma omp atomic
        A[m * N + n] += da;
        #pragma omp atomic
        B[m * N + n] += db;
    }
}

/*
 * Atomic symmetric scatter for distinct element pairs (p < q or u < v):
 * Both (p, q) and (q, p) contribute, so when m == n (e.g., T_m^+ with T_m^-
 * or L_m^+ with L_m^-), the diagonal entry MUST receive 2*da and 2*db!
 */
static inline void scatter_pair_both(em_real_t *A, em_real_t *B, size_t N,
                                     size_t m, size_t n, em_real_t da,
                                     em_real_t db) {
    if (m == n) {
        #pragma omp atomic
        A[m * N + m] += EM_R(2.0) * da;
        #pragma omp atomic
        B[m * N + m] += EM_R(2.0) * db;
    } else {
        #pragma omp atomic
        A[n * N + m] += da;
        #pragma omp atomic
        B[n * N + m] += db;
        #pragma omp atomic
        A[m * N + n] += da;
        #pragma omp atomic
        B[m * N + n] += db;
    }
}

/* ---------------- Phase 1: Assemble alpha, beta, Z ---------------- */

int em_mod_assemble_matrices(const em_geom_t *g, const em_basis_set_t *b,
                             const em_mod_config_t *cfg, em_real_t s,
                             em_real_t *alpha_colmajor,
                             em_real_t *beta_colmajor,
                             em_real_t *Z_colmajor) {
    if (!g || !b || !cfg || s <= EM_R(0.0) || !alpha_colmajor ||
        !beta_colmajor) {
        return EM_ERR_INVALID_ARG;
    }

    size_t N = b->num_total;
    memset(alpha_colmajor, 0, N * N * sizeof(em_real_t));
    memset(beta_colmajor, 0, N * N * sizeof(em_real_t));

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

    /* 1. Triangle-Triangle (RWG-RWG) */
    if (g->num_tris > 0 && b->num_rwg > 0) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t p = 0; p < g->num_tris; ++p) {
            const em_tri_inc_t *inc_p = &b->tri_inc[p];
            if (inc_p->count == 0) continue;

            for (size_t q = p; q < g->num_tris; ++q) {
                const em_tri_inc_t *inc_q = &b->tri_inc[q];
                if (inc_q->count == 0) continue;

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
                            scatter_sym(alpha_colmajor, beta_colmajor, N,
                                        (size_t)m, (size_t)n, da, db);
                        }
                    }
                } else {
                    for (int im = 0; im < np_b; ++im) {
                        int m = inc_p->basis_idx[im];
                        for (int in = 0; in < nq_b; ++in) {
                            int n = inc_q->basis_idx[in];
                            scatter_pair_both(alpha_colmajor, beta_colmajor, N,
                                              (size_t)m, (size_t)n,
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
                            scatter_sym(alpha_colmajor, beta_colmajor, N,
                                        (size_t)m, (size_t)n, da, db);
                        }
                    }
                } else {
                    for (int im = 0; im < nu_b; ++im) {
                        int m = inc_u->basis_idx[im];
                        for (int in = 0; in < nv_b; ++in) {
                            int n = inc_v->basis_idx[in];
                            scatter_pair_both(alpha_colmajor, beta_colmajor, N,
                                              (size_t)m, (size_t)n,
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
                        scatter_sym(alpha_colmajor, beta_colmajor, N,
                                    (size_t)m, (size_t)n, pa[im * nv_b + in],
                                    pb[im * nv_b + in]);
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
                        scatter_sym(alpha_colmajor, beta_colmajor, N, m_junc,
                                    (size_t)n, pa[in], pb[in]);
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
                        alpha_colmajor[m_junc * N + m_junc] +=
                            EM_R(2.0) * pa[in];
                        beta_colmajor[m_junc * N + m_junc] +=
                            EM_R(2.0) * pb[in];
                    } else {
                        scatter_sym(alpha_colmajor, beta_colmajor, N, m_junc, n,
                                    pa[in], pb[in]);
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
                scatter_sym(alpha_colmajor, beta_colmajor, N, j_offset + j1,
                            j_offset + j1, sum_a, sum_b);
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
                scatter_sym(alpha_colmajor, beta_colmajor, N, j_offset + j1,
                            j_offset + j2, sum_a, sum_b);
            }
        }
        em_line_quad_free(&jgl);
    }

    if (Z_colmajor) {
        em_real_t c_a = EM_R(0.25) * (s * EM_MU0) * s;
        em_real_t c_b = EM_R(1.0) / EM_EPS0;
        size_t nn = N * N;
        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < nn; ++idx) {
            Z_colmajor[idx] = c_a * alpha_colmajor[idx] + c_b * beta_colmajor[idx];
        }
    }

    for (int k = 0; k < 3; ++k) free_tri_tier(&tri_tiers[k]);
    for (int k = 0; k < 2; ++k) free_seg_tier(&seg_tiers[k]);
    free_junc_rings(jrings, b->num_junc);
    return EM_OK;
}

/* ---------------- Phase 2: Fused Non-Singular MOD Marching ---------------- */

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

    /* Allocate matrices & solution storage */
    em_real_t *alpha = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    em_real_t *beta = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    em_real_t *Z = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    em_real_t *Omega = (em_real_t *)malloc(deg_count * N * sizeof(em_real_t));
    em_real_t *u_all = (em_real_t *)calloc(deg_count * N, sizeof(em_real_t));
    if (!alpha || !beta || !Z || !Omega || !u_all) {
        free(alpha); free(beta); free(Z); free(Omega); free(u_all);
        return EM_ERR_ALLOC;
    }

    /* Step 1: Assemble alpha, beta, Z */
    double t0 = wall_time_sec();
    int rc = em_mod_assemble_matrices(g, b, &cfg, s, alpha, beta, Z);
    sol->time_assemble_z = wall_time_sec() - t0;
    if (rc != EM_OK) {
        free(alpha); free(beta); free(Z); free(Omega); free(u_all);
        return rc;
    }

    /* Step 2: Hand Z, alpha, beta to pluggable linsolve package & factorize Z once */
    t0 = wall_time_sec();
    em_linsolver_t *solver = NULL;
    em_matop_t *op_alpha = NULL;
    em_matop_t *op_beta = NULL;

    int lrc = em_linsolver_create(cfg.backend, N, EM_LS_SYMMETRIC_PD, &solver);
    if (lrc == EM_LS_OK) lrc = em_linsolver_factorize(solver, Z);
    if (lrc == EM_LS_OK) lrc = em_matop_create(cfg.backend, N, 1, alpha, &op_alpha);
    if (lrc == EM_LS_OK) lrc = em_matop_create(cfg.backend, N, 1, beta, &op_beta);
    sol->time_factorize = wall_time_sec() - t0;
    sol->backend_used = solver ? em_linsolver_backend_name(solver) : "none";
    sol->precision_used = EM_REAL_NAME;

    /* Host copies of alpha, beta, Z are no longer needed once copied into linsolve */
    free(alpha);
    free(beta);
    free(Z);

    if (lrc != EM_LS_OK) {
        em_linsolver_destroy(solver);
        em_matop_destroy(op_alpha);
        em_matop_destroy(op_beta);
        free(Omega);
        free(u_all);
        return EM_ERR_SOLVER;
    }

    /* Step 3: Assemble temporally & spatially tested excitation Omega_{m,i} */
    t0 = wall_time_sec();
    rc = em_excitation_assemble_omega(g, b, src, s, I, cfg.quad_tri_mid,
                                      cfg.quad_wire_near, Omega);
    sol->time_omega = wall_time_sec() - t0;
    if (rc != EM_OK) {
        em_linsolver_destroy(solver);
        em_matop_destroy(op_alpha);
        em_matop_destroy(op_beta);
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
     * Element-level history buffers (contiguous in degree j for L1 streaming):
     *   E_tri[tier][(t * n_pts + q) * deg_count + j]
     *   D_tri[t * deg_count + j]
     *   E_seg[tier][(s * n_pts + q) * deg_count + j]
     *   D_seg[s * deg_count + j]
     *   e_junc[j_id * deg_count + j], d_junc[j_id * deg_count + j]
     */
    vec3_t *E_tri[3] = {NULL, NULL, NULL};
    em_real_t *D_tri = NULL;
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
        D_tri = (em_real_t *)calloc(g->num_tris * deg_count, sizeof(em_real_t));
        if (!D_tri) rc = EM_ERR_ALLOC;
        for (int tier = 0; tier < 3 && rc == EM_OK; ++tier) {
            size_t cnt =
                g->num_tris * (size_t)tri_tiers[tier].n_pts * deg_count;
            E_tri[tier] = (vec3_t *)calloc(cnt, sizeof(vec3_t));
            if (!E_tri[tier]) rc = EM_ERR_ALLOC;
        }
    }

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
            free(E_tri[k]);
        }
        for (int k = 0; k < 2; ++k) {
            free_seg_tier(&seg_tiers[k]);
            free(E_seg[k]);
        }
        free(D_tri); free(D_seg); free(e_junc); free(d_junc);
        free_junc_rings(jrings, b->num_junc);
        free(e_tilde); free(d_tilde); free(e_cur); free(d_cur); free(gamma);
        em_linsolver_destroy(solver);
        em_matop_destroy(op_alpha);
        em_matop_destroy(op_beta);
        free(Omega);
        free(u_all);
        return rc;
    }

    /* Step 5: Marching-on-in-Degree loop i = 0 .. I */
    t0 = wall_time_sec();
    size_t j_offset = b->num_rwg + b->num_wire;

    for (int i = 0; i <= I; ++i) {
        /* 5a. Start RHS with Omega_{:,i} */
        memcpy(gamma, Omega + (size_t)i * N, N * sizeof(em_real_t));

        /* 5b. Subtract exact singular j=i history via linsolve symmetric matvec */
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
            em_matop_matvec(op_alpha, -c_a, e_tilde, EM_R(1.0), gamma);
            em_matop_matvec(op_beta, -c_b, d_tilde, EM_R(1.0), gamma);

            /* 5c. Non-singular j < i fused retarded history across all element pairs */

            /* (i) Observation on RWG triangles (sources: Tri + Seg + Jsurf) */
            if (g->num_tris > 0 && b->num_rwg > 0) {
                #pragma omp parallel for schedule(dynamic, 4)
                for (size_t p = 0; p < g->num_tris; ++p) {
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

                    /* Source: all RWG triangles q */
                    for (size_t q = 0; q < g->num_tris; ++q) {
                        if (b->tri_inc[q].count == 0) continue;
                        int tier = classify_tri_pair(g, p, q, cfg.near_ratio,
                                                     cfg.mid_ratio);
                        const tri_tier_t *tt = &tri_tiers[tier];
                        int nq = tt->n_pts;
                        const vec3_t *pos_p = tt->pos + p * (size_t)nq;
                        const em_real_t *aw_p = tt->aw + p * (size_t)nq;
                        const vec3_t *pos_q = tt->pos + q * (size_t)nq;
                        const em_real_t *aw_q = tt->aw + q * (size_t)nq;
                        const em_real_t *Dq = D_tri + q * deg_count;

                        for (int a = 0; a < nq; ++a) {
                            vec3_t ra = pos_p[a];
                            vec3_t Wa = vec3_zero();
                            em_real_t Sa = EM_R(0.0);
                            for (int b_pt = 0; b_pt < nq; ++b_pt) {
                                em_real_t R = vec3_dist(ra, pos_q[b_pt]);
                                const vec3_t *Eqb =
                                    E_tri[tier] +
                                    (q * (size_t)nq + (size_t)b_pt) * deg_count;
                                accum_lag_pair(R, s, i, aw_q[b_pt], Eqb, Dq,
                                               &Wa, &Sa);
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
                        gamma[m] += contrib;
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
                for (size_t u = 0; u < g->num_segs; ++u) {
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
                            const em_real_t *Dq = D_tri + q * deg_count;

                            for (int a = 0; a < nqu; ++a) {
                                vec3_t ra = pos_u[a];
                                vec3_t Wa = vec3_zero();
                                em_real_t Sa = EM_R(0.0);
                                for (int b_pt = 0; b_pt < nqq; ++b_pt) {
                                    em_real_t R = EM_SQRT(
                                        vec3_dist2(ra, pos_q[b_pt]) + au2);
                                    const vec3_t *Eqb =
                                        E_tri[tier] +
                                        (q * (size_t)nqq + (size_t)b_pt) *
                                            deg_count;
                                    accum_lag_pair(R, s, i, aw_q[b_pt], Eqb, Dq,
                                                   &Wa, &Sa);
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
                        gamma[m] += contrib;
                    }
                    if (nu_b > 8) {
                        free(pk);
                        free(ph);
                    }
                }
            }

            /* (iii) Observation on junction surface attachment rings */
            for (size_t j = 0; j < b->num_junc; ++j) {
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
                        const em_real_t *Dq = D_tri + q * deg_count;

                        for (int b_pt = 0; b_pt < nqq; ++b_pt) {
                            em_real_t R = vec3_dist(ra, pos_q[b_pt]);
                            const vec3_t *Eqb =
                                E_tri[tier] +
                                (q * (size_t)nqq + (size_t)b_pt) * deg_count;
                            accum_lag_pair(R, s, i, aw_q[b_pt], Eqb, Dq, &Wa,
                                           &Sa);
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

                gamma[j_offset + j] -= (c_a * k_sum + c_b * h_sum);
            }
        }

        /* 5d. Solve Z * u_{:,i} = gamma_{:,i} via pluggable linear solver */
        em_real_t *u_i = u_all + (size_t)i * N;
        lrc = em_linsolver_solve(solver, gamma, u_i);
        if (lrc != EM_LS_OK) {
            rc = EM_ERR_SOLVER;
            break;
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
                D_tri[t * deg_count + (size_t)i] = dt;

                for (int tier = 0; tier < 3; ++tier) {
                    int nq = tri_tiers[tier].n_pts;
                    const vec3_t *pos_t = tri_tiers[tier].pos + t * (size_t)nq;
                    for (int q = 0; q < nq; ++q) {
                        vec3_t et = vec3_zero();
                        for (int k = 0; k < inc->count; ++k) {
                            int n = inc->basis_idx[k];
                            vec3_t fn = em_rwg_eval(g, &b->rwg[n], inc->sign[k],
                                                    pos_t[q]);
                            et = vec3_axpy(e_cur[n], fn, et);
                        }
                        E_tri[tier][(t * (size_t)nq + (size_t)q) * deg_count +
                                    (size_t)i] = et;
                    }
                }
            }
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
    sol->time_march = wall_time_sec() - t0;

    /* Cleanup temporaries */
    for (int k = 0; k < 3; ++k) {
        free_tri_tier(&tri_tiers[k]);
        free(E_tri[k]);
    }
    for (int k = 0; k < 2; ++k) {
        free_seg_tier(&seg_tiers[k]);
        free(E_seg[k]);
    }
    free(D_tri);
    free(D_seg);
    free(e_junc);
    free(d_junc);
    free_junc_rings(jrings, b->num_junc);
    free(e_tilde);
    free(d_tilde);
    free(e_cur);
    free(d_cur);
    free(gamma);
    em_linsolver_destroy(solver);
    em_matop_destroy(op_alpha);
    em_matop_destroy(op_beta);
    free(Omega);

    if (rc != EM_OK) {
        free(u_all);
        return rc;
    }

    sol->num_basis = N;
    sol->max_degree = I;
    sol->s = s;
    sol->u = u_all;

    if (cfg.verbose) {
        printf("[em-mod] N=%zu (rwg=%zu, wire=%zu, junc=%zu), I=%d, s=%.6e, "
               "precision=%s, backend=%s\n",
               N, b->num_rwg, b->num_wire, b->num_junc, I, (double)s,
               sol->precision_used, sol->backend_used);
        printf("[em-mod] timing (s): assemble_Z=%.3f, factorize=%.3f, "
               "omega=%.3f, march=%.3f\n",
               sol->time_assemble_z, sol->time_factorize, sol->time_omega,
               sol->time_march);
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
