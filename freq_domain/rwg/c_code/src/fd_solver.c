#include "fd_solver.h"
#include "fd_assemble_cuda.h"
#include "fd_dist_solver.h"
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

#ifdef EM_FD_ENABLE_LAPACK
#if EM_USE_FLOAT
extern void cgetrf_(const int *m, const int *n, em_cplx_t *a, const int *lda,
                    int *ipiv, int *info);
extern void cgetrs_(const char *trans, const int *n, const int *nrhs,
                    const em_cplx_t *a, const int *lda, const int *ipiv,
                    em_cplx_t *b, const int *ldb, int *info);
#define FD_LAPACK_GETRF cgetrf_
#define FD_LAPACK_GETRS cgetrs_
#else
extern void zgetrf_(const int *m, const int *n, em_cplx_t *a, const int *lda,
                    int *ipiv, int *info);
extern void zgetrs_(const char *trans, const int *n, const int *nrhs,
                    const em_cplx_t *a, const int *lda, const int *ipiv,
                    em_cplx_t *b, const int *ldb, int *info);
#define FD_LAPACK_GETRF zgetrf_
#define FD_LAPACK_GETRS zgetrs_
#endif
#endif

static double fd_wall_time(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

void fd_config_default(fd_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->quad_tri_near = 16;
    cfg->quad_tri_mid = 7;
    cfg->quad_tri_far = 3;
    cfg->near_ratio = EM_R(2.0);
    cfg->mid_ratio = EM_R(5.0);
    cfg->quad_wire_near = 12;
    cfg->quad_wire_far = 4;
    cfg->quad_junc_duffy = 8;
    cfg->backend = FD_BACKEND_AUTO;
    cfg->num_threads = 0;
    cfg->verbose = 1;
}

em_cplx_t fd_source_spectrum(const fd_source_t *src, double freq_hz) {
    if (!src) return cplx_make(EM_R(1.0), EM_R(0.0));
    if (src->wave_type == FD_WAVE_UNIT) {
        return cplx_make(src->amplitude, EM_R(0.0));
    }
    /* Exact Fourier transform of time_domain Gaussian A * exp(-0.5 * ((t - t0) / sigma)^2):
     *   A * sigma * sqrt(2*pi) * exp(-j * w * t0) * exp(-0.5 * (w * sigma)^2) */
    double w = 2.0 * 3.14159265358979323846 * freq_hz;
    double sig = (double)src->sigma;
    double t0 = (double)src->t0;
    double ws = w * sig;
    double mag = (double)src->amplitude * sig *
                 sqrt(2.0 * 3.14159265358979323846) * exp(-0.5 * ws * ws);
    double ph = w * t0;
    return cplx_make((em_real_t)(mag * cos(ph)), (em_real_t)(-mag * sin(ph)));
}

/* Smooth remainder of exp(-j*k*R)/R - 1/R without catastrophic cancellation */
static inline em_cplx_t fd_green_smooth(em_real_t R, em_real_t k) {
    em_real_t kr = k * R;
    if (kr < EM_R(1e-4)) {
        em_real_t k2 = k * k;
        em_real_t re = EM_R(-0.5) * k2 * R;
        em_real_t im = -k + (EM_R(1.0) / EM_R(6.0)) * k2 * k * R * R;
        return cplx_make(re, im);
    }
    em_real_t s_half = EM_SIN(EM_R(0.5) * kr);
    em_real_t re = (EM_R(-2.0) * s_half * s_half) / R;
    em_real_t im = -EM_SIN(kr) / R;
    return cplx_make(re, im);
}

/* ---------------- Precomputed Quadrature Tiers ---------------- */

typedef struct {
    int n_pts;
    vec3_t *pos;   /* [num_tris * n_pts] */
    em_real_t *aw; /* [num_tris * n_pts] */
} fd_tri_tier_t;

typedef struct {
    int n_pts;
    vec3_t *pos;   /* [num_segs * n_pts] */
    em_real_t *lw; /* [num_segs * n_pts] */
} fd_seg_tier_t;

typedef struct {
    int n_pts;
    vec3_t *pos;
    vec3_t *f_dS;
    em_real_t *div_dS;
} fd_junc_ring_t;

static int build_tri_tier(const em_geom_t *g, int order, fd_tri_tier_t *out) {
    memset(out, 0, sizeof(*out));
    if (g->num_tris == 0) return EM_OK;
    em_tri_quad_t tq;
    int rc = em_tri_quad_create(order, &tq);
    if (rc != EM_OK) return rc;
    out->n_pts = tq.n;
    size_t tot = g->num_tris * (size_t)tq.n;
    out->pos = (vec3_t *)malloc(tot * sizeof(vec3_t));
    out->aw = (em_real_t *)malloc(tot * sizeof(em_real_t));
    if (!out->pos || !out->aw) {
        free(out->pos);
        free(out->aw);
        em_tri_quad_free(&tq);
        return EM_ERR_ALLOC;
    }
    for (size_t t = 0; t < g->num_tris; ++t) {
        vec3_t v0 = g->verts[g->tris[t][0]];
        vec3_t v1 = g->verts[g->tris[t][1]];
        vec3_t v2 = g->verts[g->tris[t][2]];
        em_real_t area = g->tri_areas[t];
        for (int q = 0; q < tq.n; ++q) {
            size_t idx = t * (size_t)tq.n + (size_t)q;
            out->pos[idx] =
                em_tri_bary_point(v0, v1, v2, tq.l0[q], tq.l1[q], tq.l2[q]);
            out->aw[idx] = area * tq.w[q];
        }
    }
    em_tri_quad_free(&tq);
    return EM_OK;
}

static void free_tri_tier(fd_tri_tier_t *t) {
    free(t->pos);
    free(t->aw);
    memset(t, 0, sizeof(*t));
}

static int build_seg_tier(const em_geom_t *g, int order, fd_seg_tier_t *out) {
    memset(out, 0, sizeof(*out));
    if (g->num_segs == 0) return EM_OK;
    em_line_quad_t lq;
    int rc = em_line_quad_create(order, &lq);
    if (rc != EM_OK) return rc;
    out->n_pts = lq.n;
    size_t tot = g->num_segs * (size_t)lq.n;
    out->pos = (vec3_t *)malloc(tot * sizeof(vec3_t));
    out->lw = (em_real_t *)malloc(tot * sizeof(em_real_t));
    if (!out->pos || !out->lw) {
        free(out->pos);
        free(out->lw);
        em_line_quad_free(&lq);
        return EM_ERR_ALLOC;
    }
    for (size_t s = 0; s < g->num_segs; ++s) {
        vec3_t r0 = g->verts[g->segs[s].v[0]];
        vec3_t r1 = g->verts[g->segs[s].v[1]];
        vec3_t dr = vec3_sub(r1, r0);
        em_real_t len = g->segs[s].length;
        for (int q = 0; q < lq.n; ++q) {
            size_t idx = s * (size_t)lq.n + (size_t)q;
            out->pos[idx] = vec3_axpy(lq.x[q], dr, r0);
            out->lw[idx] = len * lq.w[q];
        }
    }
    em_line_quad_free(&lq);
    return EM_OK;
}

static void free_seg_tier(fd_seg_tier_t *t) {
    free(t->pos);
    free(t->lw);
    memset(t, 0, sizeof(*t));
}

static int build_junc_rings(const em_geom_t *g, const em_basis_set_t *b,
                            int duffy_order, fd_junc_ring_t **out_rings) {
    *out_rings = NULL;
    if (b->num_junc == 0) return EM_OK;
    em_line_quad_t gl;
    int rc = em_line_quad_create(duffy_order > 0 ? duffy_order : 8, &gl);
    if (rc != EM_OK) return rc;

    fd_junc_ring_t *rings =
        (fd_junc_ring_t *)calloc(b->num_junc, sizeof(*rings));
    if (!rings) {
        em_line_quad_free(&gl);
        return EM_ERR_ALLOC;
    }

    for (size_t j = 0; j < b->num_junc; ++j) {
        const em_junc_basis_t *jb = &b->junc[j];
        int n_pts = jb->num_tris * gl.n * gl.n;
        rings[j].n_pts = n_pts;
        rings[j].pos = (vec3_t *)malloc((size_t)n_pts * sizeof(vec3_t));
        rings[j].f_dS = (vec3_t *)malloc((size_t)n_pts * sizeof(vec3_t));
        rings[j].div_dS = (em_real_t *)malloc((size_t)n_pts * sizeof(em_real_t));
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
        int idx = 0;
        vec3_t vj = jb->junc_pos;
        for (int kt = 0; kt < jb->num_tris; ++kt) {
            const em_junc_tri_t *jt = &jb->tris[kt];
            vec3_t d1 = vec3_sub(g->verts[jt->v_opp[0]], vj);
            vec3_t d2 = vec3_sub(g->verts[jt->v_opp[1]], vj);
            em_real_t c_vec = EM_R(-2.0) * jt->area / jb->theta_sum;
            em_real_t c_div = EM_R(4.0) * jt->area / jb->theta_sum;
            for (int it = 0; it < gl.n; ++it) {
                em_real_t tv = gl.x[it];
                vec3_t qv = vec3_add(vec3_scale(d1, EM_R(1.0) - tv),
                                     vec3_scale(d2, tv));
                em_real_t inv_q2 = EM_R(1.0) / vec3_norm2(qv);
                for (int is = 0; is < gl.n; ++is) {
                    em_real_t u = gl.x[is];
                    em_real_t sv = u * u;
                    em_real_t w2 = EM_R(2.0) * u * gl.w[is] * gl.w[it];
                    rings[j].pos[idx] = vec3_axpy(sv, qv, vj);
                    rings[j].f_dS[idx] = vec3_scale(
                        qv, w2 * c_vec * (EM_R(1.0) - sv * sv) * inv_q2);
                    rings[j].div_dS[idx] = w2 * c_div * sv * inv_q2;
                    ++idx;
                }
            }
        }
    }
    em_line_quad_free(&gl);
    *out_rings = rings;
    return EM_OK;
}

static void free_junc_rings(fd_junc_ring_t *rings, size_t n) {
    if (!rings) return;
    for (size_t j = 0; j < n; ++j) {
        free(rings[j].pos);
        free(rings[j].f_dS);
        free(rings[j].div_dS);
    }
    free(rings);
}

static int classify_tri_pair(const em_geom_t *g, size_t p, size_t q,
                             em_real_t near_ratio, em_real_t mid_ratio) {
    if (p == q) return 0;
    em_real_t d = vec3_dist(g->tri_centroids[p], g->tri_centroids[q]);
    em_real_t h = (g->tri_h[p] > g->tri_h[q]) ? g->tri_h[p] : g->tri_h[q];
    if (d < near_ratio * h) return 0;
    if (d < mid_ratio * h) return 1;
    return 2;
}

static int is_seg_pair_near(const em_geom_t *g, size_t u, size_t v,
                            em_real_t near_ratio) {
    if (u == v) return 1;
    em_real_t d = vec3_dist(g->segs[u].midpoint, g->segs[v].midpoint);
    em_real_t h = (g->segs[u].length > g->segs[v].length) ? g->segs[u].length
                                                          : g->segs[v].length;
    return d < near_ratio * h;
}

static inline int fd_seg_basis_free_vertex(const em_basis_set_t *b,
                                           int global_idx, int8_t sign) {
    size_t idx = (size_t)global_idx;
    if (idx < b->num_rwg + b->num_wire) {
        const em_wire_basis_t *w = &b->wire[idx - b->num_rwg];
        return (sign > 0) ? w->v_free_plus : w->v_free_minus;
    }
    return b->junc[idx - b->num_rwg - b->num_wire].v_wire_free;
}

static inline em_real_t fd_seg_basis_len(const em_basis_set_t *b,
                                         int global_idx, int8_t sign) {
    size_t idx = (size_t)global_idx;
    if (idx < b->num_rwg + b->num_wire) {
        const em_wire_basis_t *w = &b->wire[idx - b->num_rwg];
        return (sign > 0) ? w->len_plus : w->len_minus;
    }
    return b->junc[idx - b->num_rwg - b->num_wire].wire_len;
}

static inline vec3_t fd_seg_basis_wilton_vec(const em_geom_t *g,
                                             const em_basis_set_t *b,
                                             size_t seg_idx, int n_global,
                                             int8_t sn, em_real_t I0,
                                             em_real_t I1) {
    const em_wire_seg_t *seg = &g->segs[seg_idx];
    int v_free = fd_seg_basis_free_vertex(b, n_global, sn);
    em_real_t L = fd_seg_basis_len(b, n_global, sn);
    em_real_t coeff = (v_free == seg->v[0]) ? I1 : (I1 - seg->length * I0);
    return vec3_scale(seg->tangent, ((em_real_t)sn / L) * coeff);
}

static void junc_ray_integrals_012(vec3_t ra, vec3_t vj, vec3_t qv,
                                   em_real_t a_eff, em_real_t *j0,
                                   em_real_t *j1, em_real_t *j2) {
    em_real_t L = vec3_norm(qv);
    vec3_t t_hat = vec3_scale(qv, EM_R(1.0) / L);
    em_real_t I0 = EM_R(0.0), I1 = EM_R(0.0);
    em_wire_line_integrals(ra, vj, t_hat, L, a_eff, &I0, &I1);
    vec3_t rel = vec3_sub(ra, vj);
    em_real_t xi0 = vec3_dot(rel, t_hat);
    em_real_t d2 = vec3_norm2(rel) - xi0 * xi0 + a_eff * a_eff;
    if (d2 < a_eff * a_eff) d2 = a_eff * a_eff;
    em_real_t R0 = EM_SQRT(xi0 * xi0 + d2);
    em_real_t R1 = EM_SQRT((L - xi0) * (L - xi0) + d2);
    em_real_t I2 = EM_R(0.5) * (L + EM_R(3.0) * xi0) * R1 -
                   EM_R(1.5) * xi0 * R0 + (xi0 * xi0 - EM_R(0.5) * d2) * I0;
    *j0 = I0 / L;
    *j1 = I1 / (L * L);
    *j2 = I2 / (L * L * L);
}

static void junc_eval_ray_t2(vec3_t ra, vec3_t fa, em_real_t da, vec3_t vj,
                             vec3_t d1b, vec3_t d2b, em_real_t cv2,
                             em_real_t cd2, em_real_t a_eff, em_real_t inv_4pi,
                             em_real_t t2, em_real_t wt2,
                             em_cplx_t *sum_a, em_cplx_t *sum_b) {
    vec3_t qb =
        vec3_add(vec3_scale(d1b, EM_R(1.0) - t2), vec3_scale(d2b, t2));
    em_real_t inv_qb2 = EM_R(1.0) / vec3_norm2(qb);
    em_real_t j0 = EM_R(0.0), j1 = EM_R(0.0), j2 = EM_R(0.0);
    junc_ray_integrals_012(ra, vj, qb, a_eff, &j0, &j1, &j2);
    sum_a->re += inv_4pi * wt2 * cv2 * inv_qb2 * vec3_dot(fa, qb) * (j0 - j2);
    sum_b->re += inv_4pi * wt2 * cd2 * inv_qb2 * da * j1;
}

/* ---------------- Complex Matrix Scatter Target ---------------- */

#ifdef EM_ENABLE_CUDA
typedef struct {
    fd_asm_triplet_t *buf;
    size_t len;
    size_t cap;
    int err;
} fd_trip_vec_t;

static inline void fd_trip_push(fd_trip_vec_t *v, size_t idx, em_cplx_t dz) {
    if (v->err) return;
    if (v->len == v->cap) {
        size_t ncap = (v->cap == 0) ? 4096u : (v->cap * 2u);
        fd_asm_triplet_t *nbuf =
            (fd_asm_triplet_t *)realloc(v->buf, ncap * sizeof(*nbuf));
        if (!nbuf) {
            v->err = 1;
            return;
        }
        v->buf = nbuf;
        v->cap = ncap;
    }
    v->buf[v->len].idx = idx;
    v->buf[v->len].val = dz;
    v->len++;
}
#endif

typedef struct {
    em_cplx_t *Z;
    size_t N;
    int distributed;
    size_t mb;
    size_t nb;
    size_t nprow;
    size_t npcol;
    size_t myrow;
    size_t mycol;
    size_t lld;
    size_t loc_n;
    em_cplx_t c_a;
    em_cplx_t c_b;
#ifdef EM_ENABLE_CUDA
    fd_trip_vec_t *thr_trips;
    int n_thr_trips;
#endif
} fd_mat_target_t;

static inline void fd_target_add(const fd_mat_target_t *t, size_t m, size_t n,
                                 em_cplx_t da, em_cplx_t db) {
    em_cplx_t dz = cplx_add(cplx_mul(t->c_a, da), cplx_mul(t->c_b, db));
    size_t idx;
    if (!t->distributed) {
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
#ifdef EM_ENABLE_CUDA
    if (t->thr_trips) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        if (tid < 0 || tid >= t->n_thr_trips) tid = 0;
        fd_trip_push(&t->thr_trips[tid], idx, dz);
        return;
    }
#endif
    #pragma omp atomic
    t->Z[idx].re += dz.re;
    #pragma omp atomic
    t->Z[idx].im += dz.im;
}

static inline void fd_scatter_sym(const fd_mat_target_t *t, size_t m, size_t n,
                                  em_cplx_t da, em_cplx_t db) {
    fd_target_add(t, m, n, da, db);
    if (m != n) {
        fd_target_add(t, n, m, da, db);
    }
}

static inline void fd_scatter_pair_both(const fd_mat_target_t *t, size_t m,
                                        size_t n, em_cplx_t da, em_cplx_t db) {
    if (m == n) {
        fd_target_add(t, m, m, cplx_scale(da, EM_R(2.0)),
                      cplx_scale(db, EM_R(2.0)));
    } else {
        fd_target_add(t, m, n, da, db);
        fd_target_add(t, n, m, da, db);
    }
}

/* ---------------- Assemble Z(omega) & V(omega) ---------------- */

#ifdef EM_ENABLE_CUDA
static int fd_assemble_tris_gpu(const em_geom_t *g, const em_basis_set_t *b,
                                em_real_t k_wave, const fd_mat_target_t *tgt,
                                fd_asm_cuda_t *gpu_asm, em_cplx_t *d_Z_ext) {
    size_t N = tgt->N;
    size_t nt = g->num_tris;
    size_t lld_eff = tgt->distributed ? tgt->lld : tgt->N;
    size_t loc_n_eff = tgt->distributed ? tgt->loc_n : tgt->N;
    if (lld_eff == 0 || loc_n_eff == 0) return EM_OK;

    int32_t *row_map = (int32_t *)malloc(N * sizeof(int32_t));
    int32_t *col_map = (int32_t *)malloc(N * sizeof(int32_t));
    uint32_t *r_list = (uint32_t *)malloc(nt * sizeof(uint32_t));
    uint32_t *c_list = (uint32_t *)malloc(nt * sizeof(uint32_t));
    if (!row_map || !col_map || !r_list || !c_list) {
        free(row_map); free(col_map); free(r_list); free(c_list);
        return EM_ERR_ALLOC;
    }

    if (!tgt->distributed) {
        for (size_t i = 0; i < N; ++i) {
            row_map[i] = (int32_t)i;
            col_map[i] = (int32_t)i;
        }
    } else {
        for (size_t m = 0; m < N; ++m) {
            size_t br = m / tgt->mb;
            row_map[m] = ((br % tgt->nprow) == tgt->myrow)
                             ? (int32_t)((br / tgt->nprow) * tgt->mb + (m % tgt->mb))
                             : -1;
        }
        for (size_t n = 0; n < N; ++n) {
            size_t bc = n / tgt->nb;
            col_map[n] = ((bc % tgt->npcol) == tgt->mycol)
                             ? (int32_t)((bc / tgt->npcol) * tgt->nb + (n % tgt->nb))
                             : -1;
        }
    }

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
    if (d_Z_ext != NULL) {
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
        rc = fd_asm_cuda_assemble_tris(
            gpu_asm, k_wave, tgt->c_a, tgt->c_b, lld_eff, loc_n_eff,
            row_map, col_map, r_list, n_r, c_list, n_c, 0, d_Z_ext, NULL);
    } else {
        size_t free_vram = fd_asm_cuda_free_vram();
        size_t bytes_per_col = lld_eff * sizeof(em_cplx_t);
        size_t avail = (size_t)(0.55 * (double)free_vram);
        size_t strip_cols = (bytes_per_col > 0) ? (avail / bytes_per_col) : 0;
        if (strip_cols > loc_n_eff) strip_cols = loc_n_eff;

        if (strip_cols == 0) {
            free(row_map); free(col_map); free(r_list); free(c_list);
            return EM_ERR_ALLOC;
        }

        if (!tgt->distributed && strip_cols == loc_n_eff) {
            rc = fd_asm_cuda_assemble_tris(
                gpu_asm, k_wave, tgt->c_a, tgt->c_b, lld_eff, loc_n_eff,
                row_map, col_map, r_list, n_r, r_list, n_r, 1, NULL, tgt->Z);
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
                        strip_col_map[n] = (lc >= 0 && (size_t)lc >= sc0 && (size_t)lc < sc1)
                                               ? (int32_t)((size_t)lc - sc0)
                                               : -1;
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
                    rc = fd_asm_cuda_assemble_tris(
                        gpu_asm, k_wave, tgt->c_a, tgt->c_b, lld_eff, sc_w,
                        row_map, strip_col_map, r_list, n_r, c_list, n_c, 0,
                        NULL, tgt->Z + sc0 * lld_eff);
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
#endif

static int assemble_fd_system(
    const em_geom_t *g, const em_basis_set_t *b, const fd_source_t *src,
    const fd_config_t *cfg, double freq_hz,
    const fd_tri_tier_t tri_tiers[3], const fd_seg_tier_t seg_tiers[2],
    const fd_junc_ring_t *jrings, const uint8_t *tri_r_act,
    const uint8_t *tri_c_act, const fd_mat_target_t *tgt_in, em_cplx_t *V_out,
    void *gpu_asm_v, em_cplx_t *d_Z_ext, int *out_z_on_device) {
    if (out_z_on_device) *out_z_on_device = 0;
    size_t N = b->num_total;
    size_t loc_elems =
        tgt_in->distributed ? (tgt_in->lld * tgt_in->loc_n) : (tgt_in->N * tgt_in->N);
    memset(V_out, 0, N * sizeof(em_cplx_t));

    em_real_t omega = EM_R(2.0) * EM_PI * (em_real_t)freq_hz;
    em_real_t k = omega / EM_C0;
    em_real_t inv_4pi = EM_R(1.0) / (EM_R(4.0) * EM_PI);

    fd_mat_target_t tgt_local = *tgt_in;
    const fd_mat_target_t *tgt = &tgt_local;

    int gpu_tris_done = 0;
#ifdef EM_ENABLE_CUDA
    fd_asm_cuda_t *gpu_asm = (fd_asm_cuda_t *)gpu_asm_v;
    fd_trip_vec_t *thr_trips = NULL;
    int n_thr_trips = 0;
    if (gpu_asm && g->num_tris > 0 && b->num_rwg > 0) {
        int grc = fd_assemble_tris_gpu(g, b, k, tgt, gpu_asm, d_Z_ext);
        if (grc == EM_OK) {
            gpu_tris_done = 1;
            if (d_Z_ext != NULL) {
                if (out_z_on_device) *out_z_on_device = 1;
                if (g->num_segs > 0 || b->num_junc > 0) {
                    n_thr_trips = 1;
#ifdef _OPENMP
                    n_thr_trips = omp_get_max_threads();
                    if (n_thr_trips < 1) n_thr_trips = 1;
#endif
                    thr_trips = (fd_trip_vec_t *)calloc((size_t)n_thr_trips,
                                                        sizeof(*thr_trips));
                    if (!thr_trips) return EM_ERR_ALLOC;
                    tgt_local.thr_trips = thr_trips;
                    tgt_local.n_thr_trips = n_thr_trips;
                }
            }
        }
    }
#else
    (void)gpu_asm_v;
    (void)d_Z_ext;
#endif

    if (!gpu_tris_done && loc_elems > 0) {
        memset(tgt->Z, 0, loc_elems * sizeof(em_cplx_t));
    }

    /* 1. Triangle-Triangle (RWG-RWG) CPU path */
    if (!gpu_tris_done && g->num_tris > 0 && b->num_rwg > 0) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t p = 0; p < g->num_tris; ++p) {
            const em_tri_inc_t *inc_p = &b->tri_inc[p];
            if (inc_p->count == 0) continue;
            if (tgt->distributed && !tri_r_act[p] && !tri_c_act[p]) continue;

            for (size_t q = p; q < g->num_tris; ++q) {
                const em_tri_inc_t *inc_q = &b->tri_inc[q];
                if (inc_q->count == 0) continue;
                if (tgt->distributed) {
                    int want_pq = (tri_r_act[p] && tri_c_act[q]);
                    int want_qp = (p != q) && (tri_r_act[q] && tri_c_act[p]);
                    if (!want_pq && !want_qp) continue;
                }

                int tier = classify_tri_pair(g, p, q, cfg->near_ratio,
                                             cfg->mid_ratio);
                const fd_tri_tier_t *tq = &tri_tiers[tier];
                int nq = tq->n_pts;
                const vec3_t *pos_p = tq->pos + p * (size_t)nq;
                const em_real_t *aw_p = tq->aw + p * (size_t)nq;
                const vec3_t *pos_q = tq->pos + q * (size_t)nq;
                const em_real_t *aw_q = tq->aw + q * (size_t)nq;

                int np_b = inc_p->count;
                int nq_b = inc_q->count;
                int max_sz = np_b * nq_b;
                em_cplx_t loc_a[16], loc_b[16];
                em_cplx_t *pa = (max_sz <= 16)
                                    ? loc_a
                                    : (em_cplx_t *)calloc((size_t)max_sz,
                                                          sizeof(em_cplx_t));
                em_cplx_t *pb = (max_sz <= 16)
                                    ? loc_b
                                    : (em_cplx_t *)calloc((size_t)max_sz,
                                                          sizeof(em_cplx_t));
                if (max_sz <= 16) {
                    memset(loc_a, 0, (size_t)max_sz * sizeof(em_cplx_t));
                    memset(loc_b, 0, (size_t)max_sz * sizeof(em_cplx_t));
                }

                if (tier == 0) {
                    /* Analytical Wilton 1/R singular part + smooth remainder */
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

                        for (int im = 0; im < np_b; ++im) {
                            int m = inc_p->basis_idx[im];
                            int8_t sm = inc_p->sign[im];
                            vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                            em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                    : b->rwg[m].div_minus;
                            for (int in = 0; in < nq_b; ++in) {
                                int n = inc_q->basis_idx[in];
                                int8_t sn = inc_q->sign[in];
                                const em_rwg_basis_t *rn = &b->rwg[n];
                                vec3_t vf = g->verts[(sn > 0) ? rn->v_free_plus
                                                              : rn->v_free_minus];
                                em_real_t cn = (sn > 0) ? rn->coeff_plus
                                                        : -rn->coeff_minus;
                                em_real_t dn =
                                    (sn > 0) ? rn->div_plus : rn->div_minus;
                                vec3_t Ivec = vec3_scale(
                                    vec3_add(Ia,
                                             vec3_scale(vec3_sub(ra, vf), Ib)),
                                    cn);
                                pa[im * nq_b + in].re +=
                                    wa * vec3_dot(fm, Ivec);
                                pb[im * nq_b + in].re += wa * dm * dn * Ib;
                            }
                        }

                        for (int bp = 0; bp < nq; ++bp) {
                            vec3_t rb = pos_q[bp];
                            em_real_t R = vec3_dist(ra, rb);
                            em_cplx_t gv = fd_green_smooth(R, k);
                            em_real_t w_ab = wa * aw_q[bp] * inv_4pi;
                            em_cplx_t gw = cplx_scale(gv, w_ab);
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
                                    em_real_t fdot = vec3_dot(fm, fn);
                                    em_real_t dprod = dm * dn;
                                    pa[im * nq_b + in].re += gw.re * fdot;
                                    pa[im * nq_b + in].im += gw.im * fdot;
                                    pb[im * nq_b + in].re += gw.re * dprod;
                                    pb[im * nq_b + in].im += gw.im * dprod;
                                }
                            }
                        }
                    }
                } else {
                    /* Non-singular mid (7pt) or far (3pt) quadrature */
                    vec3_t fm_tab[16][4];
                    em_real_t dm_tab[4];
                    vec3_t fn_tab[16][4];
                    em_real_t dn_tab[4];
                    int fast_tab = (np_b <= 4 && nq_b <= 4 && nq <= 16);
                    if (fast_tab) {
                        for (int im = 0; im < np_b; ++im) {
                            int m = inc_p->basis_idx[im];
                            int8_t sm = inc_p->sign[im];
                            dm_tab[im] = (sm > 0) ? b->rwg[m].div_plus
                                                  : b->rwg[m].div_minus;
                            for (int a = 0; a < nq; ++a) {
                                fm_tab[a][im] =
                                    em_rwg_eval(g, &b->rwg[m], sm, pos_p[a]);
                            }
                        }
                        for (int in = 0; in < nq_b; ++in) {
                            int n = inc_q->basis_idx[in];
                            int8_t sn = inc_q->sign[in];
                            dn_tab[in] = (sn > 0) ? b->rwg[n].div_plus
                                                  : b->rwg[n].div_minus;
                            for (int bp = 0; bp < nq; ++bp) {
                                fn_tab[bp][in] =
                                    em_rwg_eval(g, &b->rwg[n], sn, pos_q[bp]);
                            }
                        }
                    }

                    em_real_t g_sum_re = EM_R(0.0);
                    em_real_t g_sum_im = EM_R(0.0);

                    for (int a = 0; a < nq; ++a) {
                        vec3_t ra = pos_p[a];
                        em_real_t wa = aw_p[a];
                        for (int bp = 0; bp < nq; ++bp) {
                            vec3_t rb = pos_q[bp];
                            em_real_t R = vec3_dist(ra, rb);
                            em_real_t kr = k * R;
                            em_real_t w_ab = (wa * aw_q[bp] * inv_4pi) / R;
                            em_real_t g_re = w_ab * EM_COS(kr);
                            em_real_t g_im = -w_ab * EM_SIN(kr);
                            g_sum_re += g_re;
                            g_sum_im += g_im;

                            if (fast_tab) {
                                for (int im = 0; im < np_b; ++im) {
                                    vec3_t fm = fm_tab[a][im];
                                    for (int in = 0; in < nq_b; ++in) {
                                        em_real_t fdot =
                                            vec3_dot(fm, fn_tab[bp][in]);
                                        int kidx = im * nq_b + in;
                                        pa[kidx].re += g_re * fdot;
                                        pa[kidx].im += g_im * fdot;
                                    }
                                }
                            } else {
                                for (int im = 0; im < np_b; ++im) {
                                    int m = inc_p->basis_idx[im];
                                    int8_t sm = inc_p->sign[im];
                                    vec3_t fm =
                                        em_rwg_eval(g, &b->rwg[m], sm, ra);
                                    for (int in = 0; in < nq_b; ++in) {
                                        int n = inc_q->basis_idx[in];
                                        int8_t sn = inc_q->sign[in];
                                        vec3_t fn =
                                            em_rwg_eval(g, &b->rwg[n], sn, rb);
                                        em_real_t fdot = vec3_dot(fm, fn);
                                        int kidx = im * nq_b + in;
                                        pa[kidx].re += g_re * fdot;
                                        pa[kidx].im += g_im * fdot;
                                    }
                                }
                            }
                        }
                    }

                    /* Divergence is constant on each triangle: factor out g_sum */
                    if (fast_tab) {
                        for (int im = 0; im < np_b; ++im) {
                            em_real_t dm = dm_tab[im];
                            for (int in = 0; in < nq_b; ++in) {
                                em_real_t dprod = dm * dn_tab[in];
                                int kidx = im * nq_b + in;
                                pb[kidx].re = g_sum_re * dprod;
                                pb[kidx].im = g_sum_im * dprod;
                            }
                        }
                    } else {
                        for (int im = 0; im < np_b; ++im) {
                            int m = inc_p->basis_idx[im];
                            int8_t sm = inc_p->sign[im];
                            em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                    : b->rwg[m].div_minus;
                            for (int in = 0; in < nq_b; ++in) {
                                int n = inc_q->basis_idx[in];
                                int8_t sn = inc_q->sign[in];
                                em_real_t dn = (sn > 0) ? b->rwg[n].div_plus
                                                        : b->rwg[n].div_minus;
                                em_real_t dprod = dm * dn;
                                int kidx = im * nq_b + in;
                                pb[kidx].re = g_sum_re * dprod;
                                pb[kidx].im = g_sum_im * dprod;
                            }
                        }
                    }
                }

                if (p == q) {
                    for (int im = 0; im < np_b; ++im) {
                        int m = inc_p->basis_idx[im];
                        for (int in = im; in < nq_b; ++in) {
                            int n = inc_q->basis_idx[in];
                            em_cplx_t da = cplx_scale(
                                cplx_add(pa[im * nq_b + in], pa[in * nq_b + im]),
                                EM_R(0.5));
                            em_cplx_t db = cplx_scale(
                                cplx_add(pb[im * nq_b + in], pb[in * nq_b + im]),
                                EM_R(0.5));
                            fd_scatter_sym(tgt, (size_t)m, (size_t)n, da, db);
                        }
                    }
                } else {
                    for (int im = 0; im < np_b; ++im) {
                        int m = inc_p->basis_idx[im];
                        for (int in = 0; in < nq_b; ++in) {
                            int n = inc_q->basis_idx[in];
                            fd_scatter_pair_both(tgt, (size_t)m, (size_t)n,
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

    /* 2. Segment-Segment (Wire + Junction wire halves) */
    if (g->num_segs > 0 && (b->num_wire > 0 || b->num_junc > 0)) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t u = 0; u < g->num_segs; ++u) {
            const em_seg_inc_t *inc_u = &b->seg_inc[u];
            if (inc_u->count == 0) continue;
            for (size_t v = u; v < g->num_segs; ++v) {
                const em_seg_inc_t *inc_v = &b->seg_inc[v];
                if (inc_v->count == 0) continue;

                int near = is_seg_pair_near(g, u, v, cfg->near_ratio);
                const fd_seg_tier_t *st = &seg_tiers[near ? 0 : 1];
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
                int max_sz = nu_b * nv_b;
                em_cplx_t loc_a[16], loc_b[16];
                em_cplx_t *pa = (max_sz <= 16)
                                    ? loc_a
                                    : (em_cplx_t *)calloc((size_t)max_sz,
                                                          sizeof(em_cplx_t));
                em_cplx_t *pb = (max_sz <= 16)
                                    ? loc_b
                                    : (em_cplx_t *)calloc((size_t)max_sz,
                                                          sizeof(em_cplx_t));
                if (max_sz <= 16) {
                    memset(loc_a, 0, (size_t)max_sz * sizeof(em_cplx_t));
                    memset(loc_b, 0, (size_t)max_sz * sizeof(em_cplx_t));
                }

                if (near) {
                    vec3_t v0 = g->verts[g->segs[v].v[0]];
                    vec3_t vt = g->segs[v].tangent;
                    em_real_t Lv = g->segs[v].length;

                    for (int a = 0; a < nq; ++a) {
                        vec3_t ra = pos_u[a];
                        em_real_t wa = lw_u[a];
                        em_real_t I0 = EM_R(0.0), I1 = EM_R(0.0);
                        em_wire_line_integrals(ra, v0, vt, Lv, a_eff, &I0, &I1);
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
                                vec3_t Ivec = fd_seg_basis_wilton_vec(
                                    g, b, v, n, sn, I0, I1);
                                em_real_t dn = em_seg_basis_div(b, n, sn);
                                pa[im * nv_b + in].re +=
                                    wa * vec3_dot(fm, Ivec);
                                pb[im * nv_b + in].re += wa * dm * dn * I0;
                            }
                        }

                        for (int bp = 0; bp < nq; ++bp) {
                            vec3_t rb = pos_v[bp];
                            em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + a2);
                            em_cplx_t gv = fd_green_smooth(R, k);
                            em_cplx_t gw = cplx_scale(gv, wa * lw_v[bp] * inv_4pi);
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
                                    em_real_t fdot = vec3_dot(fm, fn);
                                    em_real_t dprod = dm * dn;
                                    pa[im * nv_b + in].re += gw.re * fdot;
                                    pa[im * nv_b + in].im += gw.im * fdot;
                                    pb[im * nv_b + in].re += gw.re * dprod;
                                    pb[im * nv_b + in].im += gw.im * dprod;
                                }
                            }
                        }
                    }
                } else {
                    for (int a = 0; a < nq; ++a) {
                        vec3_t ra = pos_u[a];
                        em_real_t wa = lw_u[a];
                        for (int bp = 0; bp < nq; ++bp) {
                            vec3_t rb = pos_v[bp];
                            em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + a2);
                            em_real_t w_ab = (wa * lw_v[bp] * inv_4pi) / R;
                            em_cplx_t gw = cplx_scale(cplx_exp_mi(k * R), w_ab);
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
                                    em_real_t fdot = vec3_dot(fm, fn);
                                    em_real_t dprod = dm * dn;
                                    pa[im * nv_b + in].re += gw.re * fdot;
                                    pa[im * nv_b + in].im += gw.im * fdot;
                                    pb[im * nv_b + in].re += gw.re * dprod;
                                    pb[im * nv_b + in].im += gw.im * dprod;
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
                            em_cplx_t da = cplx_scale(
                                cplx_add(pa[im * nv_b + in], pa[in * nv_b + im]),
                                EM_R(0.5));
                            em_cplx_t db = cplx_scale(
                                cplx_add(pb[im * nv_b + in], pb[in * nv_b + im]),
                                EM_R(0.5));
                            fd_scatter_sym(tgt, (size_t)m, (size_t)n, da, db);
                        }
                    }
                } else {
                    for (int im = 0; im < nu_b; ++im) {
                        int m = inc_u->basis_idx[im];
                        for (int in = 0; in < nv_b; ++in) {
                            int n = inc_v->basis_idx[in];
                            fd_scatter_pair_both(tgt, (size_t)m, (size_t)n,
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

    /* 3. Triangle-Segment (RWG <-> Wire & Junction wire halves) */
    if (g->num_tris > 0 && g->num_segs > 0 && b->num_rwg > 0 &&
        (b->num_wire > 0 || b->num_junc > 0)) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t p = 0; p < g->num_tris; ++p) {
            const em_tri_inc_t *inc_p = &b->tri_inc[p];
            if (inc_p->count == 0) continue;
            for (size_t v = 0; v < g->num_segs; ++v) {
                const em_seg_inc_t *inc_v = &b->seg_inc[v];
                if (inc_v->count == 0) continue;

                em_real_t dist =
                    vec3_dist(g->tri_centroids[p], g->segs[v].midpoint);
                em_real_t h = (g->tri_h[p] > g->segs[v].length)
                                  ? g->tri_h[p]
                                  : g->segs[v].length;
                int near = (dist < cfg->near_ratio * h);

                const fd_tri_tier_t *tt = &tri_tiers[near ? 0 : 2];
                const fd_seg_tier_t *st = &seg_tiers[near ? 0 : 1];
                int nqp = tt->n_pts, nqv = st->n_pts;
                const vec3_t *pos_p = tt->pos + p * (size_t)nqp;
                const em_real_t *aw_p = tt->aw + p * (size_t)nqp;
                const vec3_t *pos_v = st->pos + v * (size_t)nqv;
                const em_real_t *lw_v = st->lw + v * (size_t)nqv;
                em_real_t av2 = g->segs[v].radius * g->segs[v].radius;

                int np_b = inc_p->count, nv_b = inc_v->count;
                int max_sz = np_b * nv_b;
                em_cplx_t loc_a[16], loc_b[16];
                em_cplx_t *pa = (max_sz <= 16)
                                    ? loc_a
                                    : (em_cplx_t *)calloc((size_t)max_sz,
                                                          sizeof(em_cplx_t));
                em_cplx_t *pb = (max_sz <= 16)
                                    ? loc_b
                                    : (em_cplx_t *)calloc((size_t)max_sz,
                                                          sizeof(em_cplx_t));
                if (max_sz <= 16) {
                    memset(loc_a, 0, (size_t)max_sz * sizeof(em_cplx_t));
                    memset(loc_b, 0, (size_t)max_sz * sizeof(em_cplx_t));
                }

                for (int a = 0; a < nqp; ++a) {
                    vec3_t ra = pos_p[a];
                    em_real_t wa = aw_p[a];
                    for (int bp = 0; bp < nqv; ++bp) {
                        vec3_t rb = pos_v[bp];
                        em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + av2);
                        em_real_t w_ab = (wa * lw_v[bp] * inv_4pi) / R;
                        em_cplx_t gw = cplx_scale(cplx_exp_mi(k * R), w_ab);
                        for (int im = 0; im < np_b; ++im) {
                            int m = inc_p->basis_idx[im];
                            int8_t sm = inc_p->sign[im];
                            vec3_t fm = em_rwg_eval(g, &b->rwg[m], sm, ra);
                            em_real_t dm = (sm > 0) ? b->rwg[m].div_plus
                                                    : b->rwg[m].div_minus;
                            for (int in = 0; in < nv_b; ++in) {
                                int n = inc_v->basis_idx[in];
                                int8_t sn = inc_v->sign[in];
                                vec3_t fn = em_seg_basis_eval(g, b, n, sn, rb);
                                em_real_t dn = em_seg_basis_div(b, n, sn);
                                em_real_t fdot = vec3_dot(fm, fn);
                                em_real_t dprod = dm * dn;
                                pa[im * nv_b + in].re += gw.re * fdot;
                                pa[im * nv_b + in].im += gw.im * fdot;
                                pb[im * nv_b + in].re += gw.re * dprod;
                                pb[im * nv_b + in].im += gw.im * dprod;
                            }
                        }
                    }
                }

                for (int im = 0; im < np_b; ++im) {
                    int m = inc_p->basis_idx[im];
                    for (int in = 0; in < nv_b; ++in) {
                        int n = inc_v->basis_idx[in];
                        fd_scatter_sym(tgt, (size_t)m, (size_t)n,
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
                const fd_junc_ring_t *jr = &jrings[j];
                vec3_t vj = b->junc[j].junc_pos;

                #pragma omp parallel for schedule(dynamic, 4)
                for (size_t q = 0; q < g->num_tris; ++q) {
                    const em_tri_inc_t *inc_q = &b->tri_inc[q];
                    if (inc_q->count == 0) continue;
                    em_real_t dist = vec3_dist(vj, g->tri_centroids[q]);
                    int near =
                        (dist < (cfg->near_ratio + EM_R(1.5)) * g->tri_h[q]);
                    const fd_tri_tier_t *tq = &tri_tiers[near ? 0 : 2];
                    int nq = tq->n_pts;
                    const vec3_t *pos_q = tq->pos + q * (size_t)nq;
                    const em_real_t *aw_q = tq->aw + q * (size_t)nq;

                    int nq_b = inc_q->count;
                    em_cplx_t loc_a[8], loc_b[8];
                    em_cplx_t *pa = (nq_b <= 8)
                                        ? loc_a
                                        : (em_cplx_t *)calloc((size_t)nq_b,
                                                              sizeof(em_cplx_t));
                    em_cplx_t *pb = (nq_b <= 8)
                                        ? loc_b
                                        : (em_cplx_t *)calloc((size_t)nq_b,
                                                              sizeof(em_cplx_t));
                    if (nq_b <= 8) {
                        memset(loc_a, 0, (size_t)nq_b * sizeof(em_cplx_t));
                        memset(loc_b, 0, (size_t)nq_b * sizeof(em_cplx_t));
                    }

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
                                vec3_t vf = g->verts[(sn > 0) ? rn->v_free_plus
                                                              : rn->v_free_minus];
                                em_real_t cn = (sn > 0) ? rn->coeff_plus
                                                        : -rn->coeff_minus;
                                em_real_t dn =
                                    (sn > 0) ? rn->div_plus : rn->div_minus;
                                vec3_t Ivec = vec3_scale(
                                    vec3_add(Ia,
                                             vec3_scale(vec3_sub(ra, vf), Ib)),
                                    cn);
                                pa[in].re += vec3_dot(fja, Ivec);
                                pb[in].re += dja * dn * Ib;
                            }
                            for (int bp = 0; bp < nq; ++bp) {
                                vec3_t rb = pos_q[bp];
                                em_real_t R = vec3_dist(ra, rb);
                                em_cplx_t gw = cplx_scale(
                                    fd_green_smooth(R, k), aw_q[bp] * inv_4pi);
                                for (int in = 0; in < nq_b; ++in) {
                                    int n = inc_q->basis_idx[in];
                                    int8_t sn = inc_q->sign[in];
                                    vec3_t fn =
                                        em_rwg_eval(g, &b->rwg[n], sn, rb);
                                    em_real_t dn = (sn > 0) ? b->rwg[n].div_plus
                                                            : b->rwg[n].div_minus;
                                    em_real_t fdot = vec3_dot(fja, fn);
                                    em_real_t dprod = dja * dn;
                                    pa[in].re += gw.re * fdot;
                                    pa[in].im += gw.im * fdot;
                                    pb[in].re += gw.re * dprod;
                                    pb[in].im += gw.im * dprod;
                                }
                            }
                        }
                    } else {
                        for (int a = 0; a < jr->n_pts; ++a) {
                            vec3_t ra = jr->pos[a];
                            vec3_t fja = jr->f_dS[a];
                            em_real_t dja = jr->div_dS[a];
                            for (int bp = 0; bp < nq; ++bp) {
                                vec3_t rb = pos_q[bp];
                                em_real_t R = vec3_dist(ra, rb);
                                em_cplx_t gw = cplx_scale(
                                    cplx_exp_mi(k * R),
                                    (aw_q[bp] * inv_4pi) / R);
                                for (int in = 0; in < nq_b; ++in) {
                                    int n = inc_q->basis_idx[in];
                                    int8_t sn = inc_q->sign[in];
                                    vec3_t fn =
                                        em_rwg_eval(g, &b->rwg[n], sn, rb);
                                    em_real_t dn = (sn > 0) ? b->rwg[n].div_plus
                                                            : b->rwg[n].div_minus;
                                    em_real_t fdot = vec3_dot(fja, fn);
                                    em_real_t dprod = dja * dn;
                                    pa[in].re += gw.re * fdot;
                                    pa[in].im += gw.im * fdot;
                                    pb[in].re += gw.re * dprod;
                                    pb[in].im += gw.im * dprod;
                                }
                            }
                        }
                    }
                    for (int in = 0; in < nq_b; ++in) {
                        fd_scatter_sym(tgt, m_junc,
                                       (size_t)inc_q->basis_idx[in], pa[in],
                                       pb[in]);
                    }
                    if (nq_b > 8) {
                        free(pa);
                        free(pb);
                    }
                }
            }
        }

        /* 4b. Jsurf <-> Seg */
        for (size_t j = 0; j < b->num_junc; ++j) {
            size_t m_junc = j_offset + j;
            const fd_junc_ring_t *jr = &jrings[j];
            vec3_t vj = b->junc[j].junc_pos;

            for (size_t v = 0; v < g->num_segs; ++v) {
                const em_seg_inc_t *inc_v = &b->seg_inc[v];
                if (inc_v->count == 0) continue;
                em_real_t dist = vec3_dist(vj, g->segs[v].midpoint);
                int near =
                    (dist < (cfg->near_ratio + EM_R(1.5)) * g->segs[v].length) ||
                    ((int)v == b->junc[j].seg_idx);
                const fd_seg_tier_t *st = &seg_tiers[near ? 0 : 1];
                int nq = st->n_pts;
                const vec3_t *pos_v = st->pos + v * (size_t)nq;
                const em_real_t *lw_v = st->lw + v * (size_t)nq;
                em_real_t av2 = g->segs[v].radius * g->segs[v].radius;

                int nv_b = inc_v->count;
                em_cplx_t loc_a[8], loc_b[8];
                em_cplx_t *pa = (nv_b <= 8)
                                    ? loc_a
                                    : (em_cplx_t *)calloc((size_t)nv_b,
                                                          sizeof(em_cplx_t));
                em_cplx_t *pb = (nv_b <= 8)
                                    ? loc_b
                                    : (em_cplx_t *)calloc((size_t)nv_b,
                                                          sizeof(em_cplx_t));
                if (nv_b <= 8) {
                    memset(loc_a, 0, (size_t)nv_b * sizeof(em_cplx_t));
                    memset(loc_b, 0, (size_t)nv_b * sizeof(em_cplx_t));
                }

                for (int a = 0; a < jr->n_pts; ++a) {
                    vec3_t ra = jr->pos[a];
                    vec3_t fja = jr->f_dS[a];
                    em_real_t dja = jr->div_dS[a];
                    for (int bp = 0; bp < nq; ++bp) {
                        vec3_t rb = pos_v[bp];
                        em_real_t R = EM_SQRT(vec3_dist2(ra, rb) + av2);
                        em_cplx_t gw = cplx_scale(cplx_exp_mi(k * R),
                                                  (lw_v[bp] * inv_4pi) / R);
                        for (int in = 0; in < nv_b; ++in) {
                            int n = inc_v->basis_idx[in];
                            int8_t sn = inc_v->sign[in];
                            vec3_t fn = em_seg_basis_eval(g, b, n, sn, rb);
                            em_real_t dn = em_seg_basis_div(b, n, sn);
                            em_real_t fdot = vec3_dot(fja, fn);
                            em_real_t dprod = dja * dn;
                            pa[in].re += gw.re * fdot;
                            pa[in].im += gw.im * fdot;
                            pb[in].re += gw.re * dprod;
                            pb[in].im += gw.im * dprod;
                        }
                    }
                }
                for (int in = 0; in < nv_b; ++in) {
                    size_t n = (size_t)inc_v->basis_idx[in];
                    if (n == m_junc) {
                        fd_scatter_pair_both(tgt, m_junc, m_junc, pa[in],
                                             pb[in]);
                    } else {
                        fd_scatter_sym(tgt, m_junc, n, pa[in], pb[in]);
                    }
                }
                if (nv_b > 8) {
                    free(pa);
                    free(pb);
                }
            }
        }

        /* 4c. Jsurf <-> Jsurf */
        em_line_quad_t jgl;
        int jrc = em_line_quad_create(
            cfg->quad_junc_duffy > 0 ? cfg->quad_junc_duffy : 8, &jgl);
        if (jrc != EM_OK) return jrc;

        for (size_t j1 = 0; j1 < b->num_junc; ++j1) {
            const fd_junc_ring_t *r1 = &jrings[j1];
            const em_junc_basis_t *jb1 = &b->junc[j1];
            em_real_t a1 = jb1->wire_radius;

            {
                em_real_t reg2 = a1 * a1;
                vec3_t vj = jb1->junc_pos;
                em_cplx_t sum_a = cplx_zero(), sum_b = cplx_zero();
                int gln = jgl.n;

                for (int a = 0; a < r1->n_pts; ++a) {
                    int k1 = a / (gln * gln);
                    int rem = a % (gln * gln);
                    int it1 = rem / gln;
                    em_real_t t1 = jgl.x[it1];
                    vec3_t ra = r1->pos[a];
                    vec3_t fa = r1->f_dS[a];
                    em_real_t da = r1->div_dS[a];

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

                    for (int bp = 0; bp < r1->n_pts; ++bp) {
                        em_real_t R =
                            EM_SQRT(vec3_dist2(ra, r1->pos[bp]) + reg2);
                        em_cplx_t gv =
                            cplx_scale(fd_green_smooth(R, k), inv_4pi);
                        em_real_t fdot = vec3_dot(fa, r1->f_dS[bp]);
                        em_real_t dprod = da * r1->div_dS[bp];
                        sum_a.re += gv.re * fdot;
                        sum_a.im += gv.im * fdot;
                        sum_b.re += gv.re * dprod;
                        sum_b.im += gv.im * dprod;
                    }
                }
                fd_scatter_sym(tgt, j_offset + j1, j_offset + j1, sum_a, sum_b);
            }

            for (size_t j2 = j1 + 1; j2 < b->num_junc; ++j2) {
                const fd_junc_ring_t *r2 = &jrings[j2];
                em_real_t a2 = b->junc[j2].wire_radius;
                em_real_t reg2 = EM_R(0.5) * (a1 * a1 + a2 * a2);
                em_cplx_t sum_a = cplx_zero(), sum_b = cplx_zero();
                for (int a = 0; a < r1->n_pts; ++a) {
                    vec3_t ra = r1->pos[a];
                    vec3_t fa = r1->f_dS[a];
                    em_real_t da = r1->div_dS[a];
                    for (int bp = 0; bp < r2->n_pts; ++bp) {
                        em_real_t R =
                            EM_SQRT(vec3_dist2(ra, r2->pos[bp]) + reg2);
                        em_cplx_t gv =
                            cplx_scale(cplx_exp_mi(k * R), inv_4pi / R);
                        em_real_t fdot = vec3_dot(fa, r2->f_dS[bp]);
                        em_real_t dprod = da * r2->div_dS[bp];
                        sum_a.re += gv.re * fdot;
                        sum_a.im += gv.im * fdot;
                        sum_b.re += gv.re * dprod;
                        sum_b.im += gv.im * dprod;
                    }
                }
                fd_scatter_sym(tgt, j_offset + j1, j_offset + j2, sum_a, sum_b);
            }
        }
        em_line_quad_free(&jgl);
    }

#ifdef EM_ENABLE_CUDA
    if (thr_trips) {
        int trc = EM_OK;
        for (int t = 0; t < n_thr_trips && trc == EM_OK; ++t) {
            if (thr_trips[t].err) trc = EM_ERR_ALLOC;
        }
        for (int t = 0; t < n_thr_trips && trc == EM_OK; ++t) {
            if (thr_trips[t].len > 0) {
                trc = fd_asm_cuda_add_triplets(gpu_asm, d_Z_ext,
                                               thr_trips[t].buf,
                                               thr_trips[t].len);
            }
        }
        for (int t = 0; t < n_thr_trips; ++t) free(thr_trips[t].buf);
        free(thr_trips);
        if (trc != EM_OK) return trc;
    }
#endif

    /* 5. Assemble excitation RHS V(omega) */
    em_cplx_t spec = fd_source_spectrum(src, freq_hz);
    if (src->type == FD_SRC_WIRE_VOLTAGE) {
        if (src->port_basis_idx < (int)b->num_rwg ||
            (size_t)src->port_basis_idx >= N) {
            return EM_ERR_INVALID_ARG;
        }
        V_out[src->port_basis_idx] = cplx_scale(spec, src->port_weight);
    } else {
        /* Plane wave excitation on triangles (mid 7pt), segments (near 12pt), and junctions */
        if (g->num_tris > 0 && b->num_rwg > 0) {
            const fd_tri_tier_t *tt = &tri_tiers[1];
            int nq = tt->n_pts;
            #pragma omp parallel for schedule(static)
            for (size_t t = 0; t < g->num_tris; ++t) {
                const em_tri_inc_t *inc = &b->tri_inc[t];
                if (inc->count == 0) continue;
                const vec3_t *pos_t = tt->pos + t * (size_t)nq;
                const em_real_t *aw_t = tt->aw + t * (size_t)nq;
                for (int q = 0; q < nq; ++q) {
                    em_real_t ph =
                        k * vec3_dot(vec3_sub(pos_t[q], src->r_ref), src->k_hat);
                    em_cplx_t ef = cplx_scale(
                        cplx_mul(spec, cplx_exp_mi(ph)), aw_t[q]);
                    for (int im = 0; im < inc->count; ++im) {
                        int m = inc->basis_idx[im];
                        vec3_t fm =
                            em_rwg_eval(g, &b->rwg[m], inc->sign[im], pos_t[q]);
                        em_real_t dot = vec3_dot(fm, src->E0);
                        #pragma omp atomic
                        V_out[m].re += ef.re * dot;
                        #pragma omp atomic
                        V_out[m].im += ef.im * dot;
                    }
                }
            }
        }
        if (g->num_segs > 0 && (b->num_wire > 0 || b->num_junc > 0)) {
            const fd_seg_tier_t *st = &seg_tiers[0];
            int nq = st->n_pts;
            #pragma omp parallel for schedule(static)
            for (size_t s_idx = 0; s_idx < g->num_segs; ++s_idx) {
                const em_seg_inc_t *inc = &b->seg_inc[s_idx];
                if (inc->count == 0) continue;
                const vec3_t *pos_s = st->pos + s_idx * (size_t)nq;
                const em_real_t *lw_s = st->lw + s_idx * (size_t)nq;
                for (int q = 0; q < nq; ++q) {
                    em_real_t ph =
                        k * vec3_dot(vec3_sub(pos_s[q], src->r_ref), src->k_hat);
                    em_cplx_t ef = cplx_scale(
                        cplx_mul(spec, cplx_exp_mi(ph)), lw_s[q]);
                    for (int im = 0; im < inc->count; ++im) {
                        int m = inc->basis_idx[im];
                        vec3_t fm = em_seg_basis_eval(g, b, m, inc->sign[im],
                                                      pos_s[q]);
                        em_real_t dot = vec3_dot(fm, src->E0);
                        #pragma omp atomic
                        V_out[m].re += ef.re * dot;
                        #pragma omp atomic
                        V_out[m].im += ef.im * dot;
                    }
                }
            }
        }
        if (b->num_junc > 0) {
            size_t j_offset = b->num_rwg + b->num_wire;
            for (size_t j = 0; j < b->num_junc; ++j) {
                const fd_junc_ring_t *jr = &jrings[j];
                em_cplx_t acc = cplx_zero();
                for (int a = 0; a < jr->n_pts; ++a) {
                    em_real_t ph =
                        k * vec3_dot(vec3_sub(jr->pos[a], src->r_ref),
                                     src->k_hat);
                    em_cplx_t ef = cplx_mul(spec, cplx_exp_mi(ph));
                    em_real_t dot = vec3_dot(jr->f_dS[a], src->E0);
                    acc.re += ef.re * dot;
                    acc.im += ef.im * dot;
                }
                V_out[j_offset + j].re += acc.re;
                V_out[j_offset + j].im += acc.im;
            }
        }
    }

    return EM_OK;
}

/* ---------------- Single-Node Complex LU Solvers ---------------- */

/* Column-major in-place complex LU with partial pivoting: A[col * n + row] */
static int cpu_cplx_lu_solve(size_t n, em_cplx_t *A, em_cplx_t *b) {
    size_t *piv = (size_t *)malloc(n * sizeof(size_t));
    if (!piv) return EM_ERR_ALLOC;

    for (size_t k = 0; k < n; ++k) {
        size_t p = k;
        em_real_t maxv = cplx_abs2(A[k * n + k]);
        for (size_t i = k + 1; i < n; ++i) {
            em_real_t v = cplx_abs2(A[k * n + i]);
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > EM_R(0.0))) {
            free(piv);
            return EM_ERR_SOLVER;
        }
        piv[k] = p;
        if (p != k) {
            for (size_t j = 0; j < n; ++j) {
                em_cplx_t tmp = A[j * n + k];
                A[j * n + k] = A[j * n + p];
                A[j * n + p] = tmp;
            }
            em_cplx_t tb = b[k];
            b[k] = b[p];
            b[p] = tb;
        }
        em_cplx_t diag = A[k * n + k];
        for (size_t i = k + 1; i < n; ++i) {
            A[k * n + i] = cplx_div(A[k * n + i], diag);
        }
        #pragma omp parallel for schedule(static) if (n - k > 64)
        for (size_t j = k + 1; j < n; ++j) {
            em_cplx_t akj = A[j * n + k];
            em_cplx_t *col_j = A + j * n;
            const em_cplx_t *col_k = A + k * n;
            for (size_t i = k + 1; i < n; ++i) {
                em_cplx_t prod = cplx_mul(col_k[i], akj);
                col_j[i].re -= prod.re;
                col_j[i].im -= prod.im;
            }
        }
    }

    /* Forward substitution L * y = P * b */
    for (size_t k = 0; k < n; ++k) {
        em_cplx_t bk = b[k];
        const em_cplx_t *col_k = A + k * n;
        for (size_t i = k + 1; i < n; ++i) {
            em_cplx_t prod = cplx_mul(col_k[i], bk);
            b[i].re -= prod.re;
            b[i].im -= prod.im;
        }
    }

    /* Back substitution U * x = y */
    for (size_t k = n; k-- > 0;) {
        em_cplx_t xk = cplx_div(b[k], A[k * n + k]);
        b[k] = xk;
        const em_cplx_t *col_k = A + k * n;
        for (size_t i = 0; i < k; ++i) {
            em_cplx_t prod = cplx_mul(col_k[i], xk);
            b[i].re -= prod.re;
            b[i].im -= prod.im;
        }
    }

    free(piv);
    return EM_OK;
}

static int local_cplx_solve(fd_backend_t backend, size_t n, em_cplx_t *A,
                            em_cplx_t *b, const char **used_name) {
#ifdef EM_FD_ENABLE_LAPACK
    if (backend != FD_BACKEND_CPU) {
        int ni = (int)n;
        int nrhs = 1;
        int info = 0;
        int *ipiv = (int *)malloc(n * sizeof(int));
        if (!ipiv) return EM_ERR_ALLOC;
        char trans = 'N';
        FD_LAPACK_GETRF(&ni, &ni, A, &ni, ipiv, &info);
        if (info == 0) {
            FD_LAPACK_GETRS(&trans, &ni, &nrhs, A, &ni, ipiv, b, &ni, &info);
        }
        free(ipiv);
        if (used_name) *used_name = "lapack";
        return (info == 0) ? EM_OK : EM_ERR_SOLVER;
    }
#else
    (void)backend;
#endif
    if (used_name) *used_name = "cpu";
    return cpu_cplx_lu_solve(n, A, b);
}

/* ---------------- Public Frequency-Range Sweep Solver ---------------- */

int fd_mom_solve_sweep(const em_geom_t *g, const em_basis_set_t *b,
                       const fd_source_t *src, const fd_config_t *cfg_in,
                       fd_solution_t *sol) {
    if (!g || !b || !src || !cfg_in || !sol || !cfg_in->freqs_hz ||
        cfg_in->num_freqs == 0) {
        return EM_ERR_INVALID_ARG;
    }
    memset(sol, 0, sizeof(*sol));

    fd_config_t cfg = *cfg_in;
#ifdef _OPENMP
    if (cfg.num_threads > 0) {
        omp_set_num_threads(cfg.num_threads);
    }
#endif

    size_t N = b->num_total;
    size_t nf = cfg.num_freqs;
    if (N == 0) return EM_ERR_INVALID_ARG;

    int mpi_rank = 0;
    int mpi_size = 1;
    int use_dist = 0;
#ifdef EM_ENABLE_MPI
    fd_dist_get_rank_size(&mpi_rank, &mpi_size);
    if (cfg.backend == FD_BACKEND_AUTO || cfg.backend == FD_BACKEND_CUDA) {
        use_dist = 1;
    }
    fd_dist_layout_t dist_lay;
    memset(&dist_lay, 0, sizeof(dist_lay));
    fd_dist_ctx_t *dist_ctx = NULL;
#endif

    /* Precompute 3-tier quadrature geometry once across all frequencies */
    fd_tri_tier_t tri_tiers[3];
    fd_seg_tier_t seg_tiers[2];
    fd_junc_ring_t *jrings = NULL;
    memset(tri_tiers, 0, sizeof(tri_tiers));
    memset(seg_tiers, 0, sizeof(seg_tiers));

    int rc = build_tri_tier(g, cfg.quad_tri_near, &tri_tiers[0]);
    if (rc == EM_OK) rc = build_tri_tier(g, cfg.quad_tri_mid, &tri_tiers[1]);
    if (rc == EM_OK) rc = build_tri_tier(g, cfg.quad_tri_far, &tri_tiers[2]);
    if (rc == EM_OK) rc = build_seg_tier(g, cfg.quad_wire_near, &seg_tiers[0]);
    if (rc == EM_OK) rc = build_seg_tier(g, cfg.quad_wire_far, &seg_tiers[1]);
    if (rc == EM_OK) rc = build_junc_rings(g, b, cfg.quad_junc_duffy, &jrings);

    double *freqs_copy = (double *)malloc(nf * sizeof(double));
    em_cplx_t *I_all = (em_cplx_t *)calloc(nf * N, sizeof(em_cplx_t));
    em_cplx_t *V_buf = (em_cplx_t *)malloc(N * sizeof(em_cplx_t));
    if (rc == EM_OK && (!freqs_copy || !I_all || !V_buf)) {
        rc = EM_ERR_ALLOC;
    }

    fd_mat_target_t tgt;
    memset(&tgt, 0, sizeof(tgt));
    tgt.N = N;

    em_cplx_t *Z_buf = NULL;
    uint8_t *tri_r_act = NULL;
    uint8_t *tri_c_act = NULL;

    double t_start_all = fd_wall_time();

    if (rc == EM_OK) {
        memcpy(freqs_copy, cfg.freqs_hz, nf * sizeof(double));
        if (!use_dist) {
            Z_buf = (em_cplx_t *)malloc(N * N * sizeof(em_cplx_t));
            if (!Z_buf) rc = EM_ERR_ALLOC;
            tgt.Z = Z_buf;
            tgt.distributed = 0;
        } else {
#ifdef EM_ENABLE_MPI
            fd_dist_choose_layout(N, mpi_rank, mpi_size, &dist_lay);
            size_t loc_elems = dist_lay.lld * dist_lay.loc_n;
            Z_buf = (em_cplx_t *)malloc(
                (loc_elems > 0 ? loc_elems : 1) * sizeof(em_cplx_t));
            if (!Z_buf) {
                rc = EM_ERR_ALLOC;
            } else {
                rc = fd_dist_create(&dist_lay, cfg.verbose, &dist_ctx);
            }
            if (rc == EM_OK && g->num_tris > 0) {
                tri_r_act = (uint8_t *)calloc(g->num_tris, sizeof(uint8_t));
                tri_c_act = (uint8_t *)calloc(g->num_tris, sizeof(uint8_t));
                if (!tri_r_act || !tri_c_act) {
                    rc = EM_ERR_ALLOC;
                } else {
                    for (size_t p = 0; p < g->num_tris; ++p) {
                        const em_tri_inc_t *inc_p = &b->tri_inc[p];
                        for (int im = 0; im < inc_p->count; ++im) {
                            size_t m = (size_t)inc_p->basis_idx[im];
                            if (((m / dist_lay.mb) % (size_t)dist_lay.nprow) ==
                                (size_t)dist_lay.myrow) {
                                tri_r_act[p] = 1u;
                            }
                            if (((m / dist_lay.nb) % (size_t)dist_lay.npcol) ==
                                (size_t)dist_lay.mycol) {
                                tri_c_act[p] = 1u;
                            }
                        }
                    }
                }
            }
            tgt.Z = Z_buf;
            tgt.distributed = 1;
            tgt.mb = dist_lay.mb;
            tgt.nb = dist_lay.nb;
            tgt.nprow = (size_t)dist_lay.nprow;
            tgt.npcol = (size_t)dist_lay.npcol;
            tgt.myrow = (size_t)dist_lay.myrow;
            tgt.mycol = (size_t)dist_lay.mycol;
            tgt.lld = dist_lay.lld;
            tgt.loc_n = dist_lay.loc_n;
#endif
        }
    }

    const char *used_backend = "none";
    double t_asm_total = 0.0;
    double t_slv_total = 0.0;

    void *gpu_asm_v = NULL;
#ifdef EM_ENABLE_CUDA
    fd_asm_cuda_t *gpu_asm = NULL;
    if (rc == EM_OK && g->num_tris > 0 && b->num_rwg > 0 &&
        (cfg.backend == FD_BACKEND_AUTO || cfg.backend == FD_BACKEND_CUDA)) {
        fd_asm_tri_tier_desc_t tdesc[3];
        for (int t = 0; t < 3; ++t) {
            tdesc[t].n_pts = tri_tiers[t].n_pts;
            tdesc[t].pos = tri_tiers[t].pos;
            tdesc[t].aw = tri_tiers[t].aw;
        }
        if (fd_asm_cuda_create(g, b, tdesc, cfg.near_ratio, cfg.mid_ratio,
                               &gpu_asm) != EM_OK) {
            gpu_asm = NULL;
        }
#ifdef EM_ENABLE_MPI
        if (use_dist) {
            int local_ok = (gpu_asm != NULL) ? 1 : 0;
            int all_ok = 0;
            if (fd_dist_allreduce_min_int(local_ok, &all_ok) != EM_OK || !all_ok) {
                fd_asm_cuda_destroy(gpu_asm);
                gpu_asm = NULL;
            }
        }
#endif
        gpu_asm_v = (void *)gpu_asm;
        if (gpu_asm && use_dist && Z_buf) {
            free(Z_buf);
            Z_buf = NULL;
            tgt.Z = NULL;
        }
        if (gpu_asm && cfg.verbose && mpi_rank == 0) {
            printf("[em-fd] GPU RWG matrix filling enabled (direct_vram=%s)\n",
                   use_dist ? "yes" : "strip");
            fflush(stdout);
        }
    }
#endif

    for (size_t fi = 0; fi < nf && rc == EM_OK; ++fi) {
        double f = freqs_copy[fi];
        if (!(f > 0.0)) {
            rc = EM_ERR_INVALID_ARG;
            break;
        }
        em_real_t omega = EM_R(2.0) * EM_PI * (em_real_t)f;
        tgt.c_a = cplx_make(EM_R(0.0), omega * EM_MU0);
        tgt.c_b = cplx_make(EM_R(0.0), -EM_R(1.0) / (omega * EM_EPS0));

#ifdef EM_ENABLE_MPI
        if (use_dist) fd_dist_barrier();
#endif
        double ta0 = fd_wall_time();
        em_cplx_t *d_z_ext = NULL;
#ifdef EM_ENABLE_MPI
        if (use_dist && gpu_asm_v != NULL) {
            d_z_ext = fd_dist_device_z(dist_ctx);
        }
#endif
        int z_on_device = 0;
        rc = assemble_fd_system(g, b, src, &cfg, f, tri_tiers, seg_tiers,
                                jrings, tri_r_act, tri_c_act, &tgt, V_buf,
                                gpu_asm_v, d_z_ext, &z_on_device);
#ifdef EM_ENABLE_MPI
        if (use_dist) fd_dist_barrier();
#endif
        double dt_asm = fd_wall_time() - ta0;
        t_asm_total += dt_asm;
        if (rc != EM_OK) break;

        em_cplx_t *I_fi = I_all + fi * N;
        double ts0 = fd_wall_time();
        if (!use_dist) {
            memcpy(I_fi, V_buf, N * sizeof(em_cplx_t));
            rc = local_cplx_solve(cfg.backend, N, Z_buf, I_fi, &used_backend);
        } else {
#ifdef EM_ENABLE_MPI
            used_backend = fd_dist_backend_name(dist_ctx);
            if (z_on_device) {
                rc = fd_dist_solve_device(dist_ctx, V_buf, I_fi);
            } else {
                rc = fd_dist_solve(dist_ctx, Z_buf, V_buf, I_fi);
            }
            fd_dist_barrier();
#else
            (void)z_on_device;
#endif
        }
        double dt_slv = fd_wall_time() - ts0;
        t_slv_total += dt_slv;
        if (rc != EM_OK) break;

        if (cfg.verbose && mpi_rank == 0) {
            double max_i = 0.0;
            for (size_t n = 0; n < N; ++n) {
                double v = (double)cplx_abs(I_fi[n]);
                if (v > max_i) max_i = v;
            }
            printf("[em-fd] freq %zu/%zu: f=%.4f MHz | assemble=%.2fs, "
                   "solve=%.2fs, max|I|=%.4e\n",
                   fi + 1, nf, f * 1e-6, dt_asm, dt_slv, max_i);
            fflush(stdout);
        }
    }

    double t_total = fd_wall_time() - t_start_all;

#ifdef EM_ENABLE_CUDA
    fd_asm_cuda_destroy(gpu_asm);
#endif
    for (int k = 0; k < 3; ++k) free_tri_tier(&tri_tiers[k]);
    for (int k = 0; k < 2; ++k) free_seg_tier(&seg_tiers[k]);
    free_junc_rings(jrings, b->num_junc);
    free(tri_r_act);
    free(tri_c_act);
    free(Z_buf);
    free(V_buf);
#ifdef EM_ENABLE_MPI
    fd_dist_destroy(dist_ctx);
#endif

    if (rc != EM_OK) {
        free(freqs_copy);
        free(I_all);
        return rc;
    }

    sol->num_basis = N;
    sol->num_freqs = nf;
    sol->freqs_hz = freqs_copy;
    sol->I_sol = I_all;
    sol->backend_used = used_backend;
    sol->precision_used = EM_REAL_NAME;
    sol->time_assemble = t_asm_total;
    sol->time_solve = t_slv_total;
    sol->time_total = t_total;

    if (cfg.verbose && mpi_rank == 0) {
        printf("[em-fd] DONE: N=%zu (rwg=%zu, wire=%zu, junc=%zu), freqs=%zu, "
               "precision=%s, backend=%s",
               N, b->num_rwg, b->num_wire, b->num_junc, nf,
               sol->precision_used, sol->backend_used);
        if (use_dist) printf(" (ranks=%d)", mpi_size);
        printf("\n");
        printf("[em-fd] total timing (s): assemble=%.3f, solve=%.3f, wall=%.3f\n",
               sol->time_assemble, sol->time_solve, sol->time_total);
        fflush(stdout);
    }

    return EM_OK;
}

void fd_solution_free(fd_solution_t *sol) {
    if (!sol) return;
    free(sol->freqs_hz);
    free(sol->I_sol);
    memset(sol, 0, sizeof(*sol));
}
