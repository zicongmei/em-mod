#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "hob_solver.h"
#include "hob_assemble_cuda.h"
#include "hob_dist_solver.h"
#include "hob_quad.h"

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

#ifdef EM_FD_ENABLE_LAPACK
#if EM_USE_FLOAT
extern void cgetrf_(const int *m, const int *n, em_cplx_t *a, const int *lda,
                    int *ipiv, int *info);
extern void cgetrs_(const char *trans, const int *n, const int *nrhs,
                    const em_cplx_t *a, const int *lda, const int *ipiv,
                    em_cplx_t *b, const int *ldb, int *info);
extern void ctrsm_(const char *side, const char *uplo, const char *transa,
                   const char *diag, const int *m, const int *n,
                   const em_cplx_t *alpha, const em_cplx_t *a, const int *lda,
                   em_cplx_t *b, const int *ldb);
extern void cgemm_(const char *transa, const char *transb,
                   const int *m, const int *n, const int *k,
                   const em_cplx_t *alpha, const em_cplx_t *a, const int *lda,
                   const em_cplx_t *b, const int *ldb,
                   const em_cplx_t *beta, em_cplx_t *c, const int *ldc);
#define HOB_LAPACK_GETRF cgetrf_
#define HOB_LAPACK_GETRS cgetrs_
#define HOB_BLAS_TRSM ctrsm_
#define HOB_BLAS_GEMM cgemm_
#else
extern void zgetrf_(const int *m, const int *n, em_cplx_t *a, const int *lda,
                    int *ipiv, int *info);
extern void zgetrs_(const char *trans, const int *n, const int *nrhs,
                    const em_cplx_t *a, const int *lda, const int *ipiv,
                    em_cplx_t *b, const int *ldb, int *info);
extern void ztrsm_(const char *side, const char *uplo, const char *transa,
                   const char *diag, const int *m, const int *n,
                   const em_cplx_t *alpha, const em_cplx_t *a, const int *lda,
                   em_cplx_t *b, const int *ldb);
extern void zgemm_(const char *transa, const char *transb,
                   const int *m, const int *n, const int *k,
                   const em_cplx_t *alpha, const em_cplx_t *a, const int *lda,
                   const em_cplx_t *b, const int *ldb,
                   const em_cplx_t *beta, em_cplx_t *c, const int *ldc);
#define HOB_LAPACK_GETRF zgetrf_
#define HOB_LAPACK_GETRS zgetrs_
#define HOB_BLAS_TRSM ztrsm_
#define HOB_BLAS_GEMM zgemm_
#endif
#endif

static double hob_wall_time(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

void hob_config_default(hob_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->near_ratio = EM_R(2.5);
    cfg->backend = HOB_BACKEND_AUTO;
    cfg->storage = HOB_STORAGE_IN_CORE;
    cfg->ooc_dir = "/tmp/em_hob_ooc";
    cfg->ooc_slab_cols = 0;
    cfg->ooc_max_mem_gib = 0.0;
    cfg->ooc_keep_files = 0;
    cfg->num_threads = 0;
    cfg->verbose = 1;
}

em_cplx_t hob_source_spectrum(const hob_source_t *src, double freq_hz) {
    if (!src) return cplx_make(EM_R(1.0), EM_R(0.0));
    if (src->wave_type == HOB_WAVE_UNIT) {
        return cplx_make(src->amplitude, EM_R(0.0));
    }
    double w = 2.0 * 3.14159265358979323846 * freq_hz;
    double sig = (double)src->sigma;
    double t0 = (double)src->t0;
    double ws = w * sig;
    double mag = (double)src->amplitude * sig *
                 sqrt(2.0 * 3.14159265358979323846) * exp(-0.5 * ws * ws);
    double ph = w * t0;
    return cplx_make((em_real_t)(mag * cos(ph)), (em_real_t)(-mag * sin(ph)));
}

/* ---------------- Precomputed Per-Patch Quadrature Tables ---------------- */

typedef struct {
    int n1d;
    int m_pts;         /* n1d * n1d */
    size_t num_quads;
    vec3_t *pos;       /* [num_quads * m_pts] */
    size_t *dof_off;   /* [num_quads + 1] cumulative local mode offset * m_pts */
    em_real_t *Fx;     /* [total_modes * m_pts] */
    em_real_t *Fy;
    em_real_t *Fz;
    em_real_t *Div;
} hob_tier_table_t;

static void free_tier_table(hob_tier_table_t *t) {
    if (!t) return;
    free(t->pos);
    free(t->dof_off);
    free(t->Fx);
    free(t->Fy);
    free(t->Fz);
    free(t->Div);
    memset(t, 0, sizeof(*t));
}

static int build_tier_table(const hob_geom_t *g, const hob_basis_set_t *b,
                            int n1d, hob_tier_table_t *out) {
    memset(out, 0, sizeof(*out));
    hob_gl1d_t gl;
    int rc = hob_gl1d_create(n1d, &gl);
    if (rc != HOB_OK) return rc;

    size_t nq = g->num_quads;
    int mp = n1d * n1d;
    out->n1d = n1d;
    out->m_pts = mp;
    out->num_quads = nq;

    out->dof_off = (size_t *)malloc((nq + 1) * sizeof(size_t));
    out->pos = (vec3_t *)malloc(nq * (size_t)mp * sizeof(vec3_t));
    if (!out->dof_off || !out->pos) {
        hob_gl1d_free(&gl);
        free_tier_table(out);
        return HOB_ERR_ALLOC;
    }

    size_t tot_mode_pts = 0;
    for (size_t q = 0; q < nq; ++q) {
        out->dof_off[q] = tot_mode_pts;
        tot_mode_pts += (size_t)b->patch_dofs[q].num_local * (size_t)mp;
    }
    out->dof_off[nq] = tot_mode_pts;

    out->Fx = (em_real_t *)malloc((tot_mode_pts ? tot_mode_pts : 1) * sizeof(em_real_t));
    out->Fy = (em_real_t *)malloc((tot_mode_pts ? tot_mode_pts : 1) * sizeof(em_real_t));
    out->Fz = (em_real_t *)malloc((tot_mode_pts ? tot_mode_pts : 1) * sizeof(em_real_t));
    out->Div = (em_real_t *)malloc((tot_mode_pts ? tot_mode_pts : 1) * sizeof(em_real_t));
    if (!out->Fx || !out->Fy || !out->Fz || !out->Div) {
        hob_gl1d_free(&gl);
        free_tier_table(out);
        return HOB_ERR_ALLOC;
    }

    /* Precompute 1D Modified Legendre & normalized Legendre values at GL nodes */
    int max_ord = b->max_order;
    em_real_t *f1d = (em_real_t *)malloc((size_t)n1d * (size_t)(max_ord + 1) * sizeof(em_real_t));
    em_real_t *df1d = (em_real_t *)malloc((size_t)n1d * (size_t)(max_ord + 1) * sizeof(em_real_t));
    em_real_t *P1d = (em_real_t *)malloc((size_t)n1d * (size_t)max_ord * sizeof(em_real_t));
    if (!f1d || !df1d || !P1d) {
        free(f1d);
        free(df1d);
        free(P1d);
        hob_gl1d_free(&gl);
        free_tier_table(out);
        return HOB_ERR_ALLOC;
    }
    for (int a = 0; a < n1d; ++a) {
        hob_eval_mod_legendre(max_ord, gl.x[a],
                              f1d + (size_t)a * (size_t)(max_ord + 1),
                              df1d + (size_t)a * (size_t)(max_ord + 1));
        hob_eval_legendre_norm(max_ord, gl.x[a], P1d + (size_t)a * (size_t)max_ord);
    }

    #pragma omp parallel for schedule(static)
    for (size_t q = 0; q < nq; ++q) {
        const hob_quad_patch_t *qp = &g->quads[q];
        const hob_patch_dof_t *pd = &b->patch_dofs[q];
        vec3_t *qpos = out->pos + q * (size_t)mp;
        size_t base = out->dof_off[q];

        for (int ip = 0; ip < n1d; ++ip) {
            em_real_t pv = gl.x[ip];
            em_real_t wp = gl.w[ip];
            vec3_t as_p = hob_patch_as(qp, pv);
            const em_real_t *fp = f1d + (size_t)ip * (size_t)(max_ord + 1);
            const em_real_t *dfp = df1d + (size_t)ip * (size_t)(max_ord + 1);
            const em_real_t *Pp = P1d + (size_t)ip * (size_t)max_ord;

            for (int is = 0; is < n1d; ++is) {
                int pt = ip * n1d + is;
                em_real_t sv = gl.x[is];
                em_real_t w2d = wp * gl.w[is];
                qpos[pt] = hob_patch_pos(qp, pv, sv);

                vec3_t ap_s = hob_patch_ap(qp, sv);
                const em_real_t *fs = f1d + (size_t)is * (size_t)(max_ord + 1);
                const em_real_t *dfs = df1d + (size_t)is * (size_t)(max_ord + 1);
                const em_real_t *Ps = P1d + (size_t)is * (size_t)max_ord;

                for (int m = 0; m < pd->num_local; ++m) {
                    const hob_local_mode_t *lm = &pd->modes[m];
                    em_real_t sgn_w = (em_real_t)lm->sign * w2d;
                    size_t idx = base + (size_t)m * (size_t)mp + (size_t)pt;
                    if (lm->dir == 0) {
                        /* p-directed: a_p(s) * f_i(p) * P_j(s) */
                        em_real_t sc = sgn_w * fp[lm->i_long] * Ps[lm->j_trans];
                        out->Fx[idx] = ap_s.x * sc;
                        out->Fy[idx] = ap_s.y * sc;
                        out->Fz[idx] = ap_s.z * sc;
                        out->Div[idx] = sgn_w * dfp[lm->i_long] * Ps[lm->j_trans];
                    } else {
                        /* s-directed: a_s(p) * P_j(p) * f_i(s) */
                        em_real_t sc = sgn_w * Pp[lm->j_trans] * fs[lm->i_long];
                        out->Fx[idx] = as_p.x * sc;
                        out->Fy[idx] = as_p.y * sc;
                        out->Fz[idx] = as_p.z * sc;
                        out->Div[idx] = sgn_w * Pp[lm->j_trans] * dfs[lm->i_long];
                    }
                }
            }
        }
    }

    free(f1d);
    free(df1d);
    free(P1d);
    hob_gl1d_free(&gl);
    return HOB_OK;
}

/* ---------------- Complex Matrix Scatter Target ---------------- */

#ifdef EM_ENABLE_CUDA
typedef struct {
    hob_cuda_triplet_t *buf;
    size_t len;
    size_t cap;
    int err;
} hob_trip_vec_t;

static inline void hob_trip_push(hob_trip_vec_t *v, size_t idx, em_cplx_t dz) {
    if (v->err) return;
    if (v->len == v->cap) {
        size_t ncap = (v->cap == 0) ? 4096u : (v->cap * 2u);
        hob_cuda_triplet_t *nbuf =
            (hob_cuda_triplet_t *)realloc(v->buf, ncap * sizeof(*nbuf));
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
    em_cplx_t c_a; /* +j * omega * mu0 */
    em_cplx_t c_b; /* -j / (omega * eps0) */
#ifdef EM_ENABLE_CUDA
    hob_trip_vec_t *thr_trips; /* per-OpenMP-thread triplet capture when assembling directly on GPU */
    int n_thr_trips;
#endif
} hob_mat_target_t;

static inline void hob_target_add(const hob_mat_target_t *t, size_t m, size_t n,
                                  em_cplx_t dz) {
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
#ifdef EM_ENABLE_CUDA
    if (t->thr_trips) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        if (tid < 0 || tid >= t->n_thr_trips) tid = 0;
        hob_trip_push(&t->thr_trips[tid], idx, dz);
        return;
    }
#endif
    #pragma omp atomic
    t->Z[idx].re += dz.re;
    #pragma omp atomic
    t->Z[idx].im += dz.im;
}

static inline void hob_scatter_pair_both(const hob_mat_target_t *t, size_t m,
                                         size_t n, em_cplx_t dz) {
    if (m == n) {
        hob_target_add(t, m, m, cplx_scale(dz, EM_R(2.0)));
    } else {
        hob_target_add(t, m, n, dz);
        hob_target_add(t, n, m, dz);
    }
}

/* ---------------- Self-Patch 4-Subtriangle Duffy Integrator ---------------- */

static void integrate_self_patch(
    const hob_geom_t *g, const hob_basis_set_t *b, size_t q,
    em_real_t k, em_real_t inv_4pi,
    const hob_gl1d_t *gl_obs, const hob_gl1d_t *gl_duf,
    const hob_mat_target_t *tgt) {
    const hob_quad_patch_t *qp = &g->quads[q];
    const hob_patch_dof_t *pd = &b->patch_dofs[q];
    int K = pd->num_local;
    if (K == 0) return;

    int max_ord = b->max_order;
    int no = gl_obs->n;
    int nd = gl_duf->n;

    em_cplx_t *acc_A = (em_cplx_t *)calloc((size_t)K * (size_t)K, sizeof(em_cplx_t));
    em_cplx_t *acc_B = (em_cplx_t *)calloc((size_t)K * (size_t)K, sizeof(em_cplx_t));
    /* Per-obs-point accumulated source integrals (K entries) */
    em_cplx_t *Ix = (em_cplx_t *)malloc((size_t)K * sizeof(em_cplx_t));
    em_cplx_t *Iy = (em_cplx_t *)malloc((size_t)K * sizeof(em_cplx_t));
    em_cplx_t *Iz = (em_cplx_t *)malloc((size_t)K * sizeof(em_cplx_t));
    em_cplx_t *Id = (em_cplx_t *)malloc((size_t)K * sizeof(em_cplx_t));
    em_real_t *obs_fx = (em_real_t *)malloc((size_t)K * sizeof(em_real_t));
    em_real_t *obs_fy = (em_real_t *)malloc((size_t)K * sizeof(em_real_t));
    em_real_t *obs_fz = (em_real_t *)malloc((size_t)K * sizeof(em_real_t));
    em_real_t *obs_dv = (em_real_t *)malloc((size_t)K * sizeof(em_real_t));
    if (!acc_A || !acc_B || !Ix || !Iy || !Iz || !Id ||
        !obs_fx || !obs_fy || !obs_fz || !obs_dv) {
        free(acc_A); free(acc_B); free(Ix); free(Iy); free(Iz); free(Id);
        free(obs_fx); free(obs_fy); free(obs_fz); free(obs_dv);
        return;
    }

    em_real_t fp[HOB_MAX_ORDER + 2], dfp[HOB_MAX_ORDER + 2], Pp[HOB_MAX_ORDER + 2];
    em_real_t fs[HOB_MAX_ORDER + 2], dfs[HOB_MAX_ORDER + 2], Ps[HOB_MAX_ORDER + 2];
    em_real_t s_fp[HOB_MAX_ORDER + 2], s_dfp[HOB_MAX_ORDER + 2], s_Pp[HOB_MAX_ORDER + 2];
    em_real_t s_fs[HOB_MAX_ORDER + 2], s_dfs[HOB_MAX_ORDER + 2], s_Ps[HOB_MAX_ORDER + 2];

    const em_real_t tri_bx[4] = {EM_R(1.0), EM_R(1.0), EM_R(-1.0), EM_R(-1.0)};
    const em_real_t tri_by[4] = {EM_R(-1.0), EM_R(1.0), EM_R(1.0), EM_R(-1.0)};
    const em_real_t tri_cx[4] = {EM_R(1.0), EM_R(-1.0), EM_R(-1.0), EM_R(1.0)};
    const em_real_t tri_cy[4] = {EM_R(1.0), EM_R(1.0), EM_R(-1.0), EM_R(-1.0)};

    for (int ip = 0; ip < no; ++ip) {
        em_real_t pa = gl_obs->x[ip];
        em_real_t wp = gl_obs->w[ip];
        vec3_t as_o = hob_patch_as(qp, pa);
        hob_eval_mod_legendre(max_ord, pa, fp, dfp);
        hob_eval_legendre_norm(max_ord, pa, Pp);

        for (int is = 0; is < no; ++is) {
            em_real_t sa = gl_obs->x[is];
            em_real_t w_obs = wp * gl_obs->w[is];
            vec3_t ro = hob_patch_pos(qp, pa, sa);
            vec3_t ap_o = hob_patch_ap(qp, sa);
            hob_eval_mod_legendre(max_ord, sa, fs, dfs);
            hob_eval_legendre_norm(max_ord, sa, Ps);

            for (int m = 0; m < K; ++m) {
                const hob_local_mode_t *lm = &pd->modes[m];
                em_real_t sgn_w = (em_real_t)lm->sign * w_obs;
                if (lm->dir == 0) {
                    em_real_t sc = sgn_w * fp[lm->i_long] * Ps[lm->j_trans];
                    obs_fx[m] = ap_o.x * sc;
                    obs_fy[m] = ap_o.y * sc;
                    obs_fz[m] = ap_o.z * sc;
                    obs_dv[m] = sgn_w * dfp[lm->i_long] * Ps[lm->j_trans];
                } else {
                    em_real_t sc = sgn_w * Pp[lm->j_trans] * fs[lm->i_long];
                    obs_fx[m] = as_o.x * sc;
                    obs_fy[m] = as_o.y * sc;
                    obs_fz[m] = as_o.z * sc;
                    obs_dv[m] = sgn_w * Pp[lm->j_trans] * dfs[lm->i_long];
                }
            }

            memset(Ix, 0, (size_t)K * sizeof(em_cplx_t));
            memset(Iy, 0, (size_t)K * sizeof(em_cplx_t));
            memset(Iz, 0, (size_t)K * sizeof(em_cplx_t));
            memset(Id, 0, (size_t)K * sizeof(em_cplx_t));

            em_real_t areas[4] = {
                EM_R(1.0) - pa, EM_R(1.0) - sa,
                EM_R(1.0) + pa, EM_R(1.0) + sa
            };

            /* 4 Duffy sub-triangles meeting at singular apex (pa, sa) */
            for (int t = 0; t < 4; ++t) {
                em_real_t area2 = EM_R(2.0) * areas[t];
                em_real_t b_ax = tri_bx[t] - pa;
                em_real_t b_ay = tri_by[t] - sa;
                em_real_t c_ax = tri_cx[t] - pa;
                em_real_t c_ay = tri_cy[t] - sa;

                for (int iv = 0; iv < nd; ++iv) {
                    em_real_t v = EM_R(0.5) * (EM_R(1.0) + gl_duf->x[iv]);
                    em_real_t dv = EM_R(0.5) * gl_duf->w[iv];
                    em_real_t rx = (EM_R(1.0) - v) * b_ax + v * c_ax;
                    em_real_t ry = (EM_R(1.0) - v) * b_ay + v * c_ay;

                    for (int iu = 0; iu < nd; ++iu) {
                        em_real_t u = EM_R(0.5) * (EM_R(1.0) + gl_duf->x[iu]);
                        em_real_t du = EM_R(0.5) * gl_duf->w[iu];
                        em_real_t ps = pa + u * rx;
                        em_real_t ss = sa + u * ry;
                        em_real_t w_src = area2 * u * du * dv;

                        vec3_t rs_pt = hob_patch_pos(qp, ps, ss);
                        em_real_t R = vec3_dist(ro, rs_pt);
                        if (!(R > EM_R(0.0))) continue;

                        em_real_t kr = k * R;
                        em_real_t mag = (w_src * inv_4pi) / R;
                        em_real_t g_re = mag * EM_COS(kr);
                        em_real_t g_im = -mag * EM_SIN(kr);

                        vec3_t ap_s = hob_patch_ap(qp, ss);
                        vec3_t as_s = hob_patch_as(qp, ps);
                        hob_eval_mod_legendre(max_ord, ps, s_fp, s_dfp);
                        hob_eval_legendre_norm(max_ord, ps, s_Pp);
                        hob_eval_mod_legendre(max_ord, ss, s_fs, s_dfs);
                        hob_eval_legendre_norm(max_ord, ss, s_Ps);

                        for (int n = 0; n < K; ++n) {
                            const hob_local_mode_t *ln = &pd->modes[n];
                            em_real_t sgn = (em_real_t)ln->sign;
                            em_real_t fx, fy, fz, dv_n;
                            if (ln->dir == 0) {
                                em_real_t sc = sgn * s_fp[ln->i_long] * s_Ps[ln->j_trans];
                                fx = ap_s.x * sc;
                                fy = ap_s.y * sc;
                                fz = ap_s.z * sc;
                                dv_n = sgn * s_dfp[ln->i_long] * s_Ps[ln->j_trans];
                            } else {
                                em_real_t sc = sgn * s_Pp[ln->j_trans] * s_fs[ln->i_long];
                                fx = as_s.x * sc;
                                fy = as_s.y * sc;
                                fz = as_s.z * sc;
                                dv_n = sgn * s_Pp[ln->j_trans] * s_dfs[ln->i_long];
                            }
                            Ix[n].re += g_re * fx; Ix[n].im += g_im * fx;
                            Iy[n].re += g_re * fy; Iy[n].im += g_im * fy;
                            Iz[n].re += g_re * fz; Iz[n].im += g_im * fz;
                            Id[n].re += g_re * dv_n; Id[n].im += g_im * dv_n;
                        }
                    }
                }
            }

            /* Outer product obs[m] * src_integral[n] */
            for (int m = 0; m < K; ++m) {
                em_real_t fxm = obs_fx[m], fym = obs_fy[m], fzm = obs_fz[m], dvm = obs_dv[m];
                em_cplx_t *row_A = acc_A + (size_t)m * (size_t)K;
                em_cplx_t *row_B = acc_B + (size_t)m * (size_t)K;
                for (int n = 0; n < K; ++n) {
                    row_A[n].re += fxm * Ix[n].re + fym * Iy[n].re + fzm * Iz[n].re;
                    row_A[n].im += fxm * Ix[n].im + fym * Iy[n].im + fzm * Iz[n].im;
                    row_B[n].re += dvm * Id[n].re;
                    row_B[n].im += dvm * Id[n].im;
                }
            }
        }
    }

    /* Symmetrize self block slightly for numerical cleanliness and scatter */
    for (int m = 0; m < K; ++m) {
        size_t gm = (size_t)pd->modes[m].global_idx;
        for (int n = m; n < K; ++n) {
            size_t gn = (size_t)pd->modes[n].global_idx;
            em_cplx_t da = cplx_scale(
                cplx_add(acc_A[(size_t)m * (size_t)K + (size_t)n],
                         acc_A[(size_t)n * (size_t)K + (size_t)m]),
                EM_R(0.5));
            em_cplx_t db = cplx_scale(
                cplx_add(acc_B[(size_t)m * (size_t)K + (size_t)n],
                         acc_B[(size_t)n * (size_t)K + (size_t)m]),
                EM_R(0.5));
            em_cplx_t dz = cplx_add(cplx_mul(tgt->c_a, da), cplx_mul(tgt->c_b, db));
            if (m == n) {
                hob_target_add(tgt, gm, gn, dz);
            } else {
                hob_scatter_pair_both(tgt, gm, gn, dz);
            }
        }
    }

    free(acc_A); free(acc_B); free(Ix); free(Iy); free(Iz); free(Id);
    free(obs_fx); free(obs_fy); free(obs_fz); free(obs_dv);
}

/* ---------------- Factored Non-Singular Patch-Pair Assembly ---------------- */

/*
 * Compute C_re[m,n] += sum_b (sum_a FP[m,a] G_re[a,b]) FQ[n,b]
 * and     C_im[m,n] += sum_b (sum_a FP[m,a] G_im[a,b]) FQ[n,b].
 */
static void accumulate_factored(
    int KP, int KQ, int M,
    const em_real_t *FP, const em_real_t *FQ,
    const em_real_t *G_re, const em_real_t *G_im,
    em_real_t *T_re, em_real_t *T_im,
    em_real_t *out_re, em_real_t *out_im) {
    /* T[KP x M] = FP[KP x M] * G[M x M] */
    for (int m = 0; m < KP; ++m) {
        const em_real_t *fp_m = FP + (size_t)m * (size_t)M;
        em_real_t *tr_m = T_re + (size_t)m * (size_t)M;
        em_real_t *ti_m = T_im + (size_t)m * (size_t)M;
        for (int b = 0; b < M; ++b) {
            tr_m[b] = EM_R(0.0);
            ti_m[b] = EM_R(0.0);
        }
        for (int a = 0; a < M; ++a) {
            em_real_t fval = fp_m[a];
            const em_real_t *gr_a = G_re + (size_t)a * (size_t)M;
            const em_real_t *gi_a = G_im + (size_t)a * (size_t)M;
            for (int b = 0; b < M; ++b) {
                tr_m[b] += fval * gr_a[b];
                ti_m[b] += fval * gi_a[b];
            }
        }
    }

    /* out[KP x KQ] += T[KP x M] * FQ^T[M x KQ] */
    for (int m = 0; m < KP; ++m) {
        const em_real_t *tr_m = T_re + (size_t)m * (size_t)M;
        const em_real_t *ti_m = T_im + (size_t)m * (size_t)M;
        em_real_t *or_m = out_re + (size_t)m * (size_t)KQ;
        em_real_t *oi_m = out_im + (size_t)m * (size_t)KQ;
        for (int n = 0; n < KQ; ++n) {
            const em_real_t *fq_n = FQ + (size_t)n * (size_t)M;
            em_real_t sr = EM_R(0.0);
            em_real_t si = EM_R(0.0);
            for (int b = 0; b < M; ++b) {
                sr += tr_m[b] * fq_n[b];
                si += ti_m[b] * fq_n[b];
            }
            or_m[n] += sr;
            oi_m[n] += si;
        }
    }
}

static int assemble_hob_system(
    const hob_geom_t *g, const hob_basis_set_t *b, const hob_source_t *src,
    const hob_config_t *cfg, double freq_hz,
    const hob_tier_table_t tiers[3],
    const hob_gl1d_t *gl_self_obs, const hob_gl1d_t *gl_self_duf,
    const uint8_t *quad_r_act, const uint8_t *quad_c_act,
    const hob_mat_target_t *tgt, em_cplx_t *V_out) {
    size_t N = b->num_total;
    size_t nq = g->num_quads;
    size_t loc_elems =
        (tgt->ooc_mode || tgt->distributed) ? (tgt->lld * tgt->loc_n)
                                            : (tgt->N * tgt->N);
    if (loc_elems > 0) {
        memset(tgt->Z, 0, loc_elems * sizeof(em_cplx_t));
    }
    if (V_out) {
        memset(V_out, 0, N * sizeof(em_cplx_t));
    }

    em_real_t omega = EM_R(2.0) * EM_PI * (em_real_t)freq_hz;
    em_real_t k = omega / EM_C0;
    em_real_t inv_4pi = EM_R(1.0) / (EM_R(4.0) * EM_PI);

    int use_filter = (quad_r_act != NULL && quad_c_act != NULL);

    if (loc_elems > 0) {
        /* Find maximum local basis count and max quadrature points across tiers */
        int max_K = 0;
        for (size_t q = 0; q < nq; ++q) {
            if (b->patch_dofs[q].num_local > max_K) max_K = b->patch_dofs[q].num_local;
        }
        int max_M = tiers[0].m_pts;
        if (tiers[1].m_pts > max_M) max_M = tiers[1].m_pts;
        if (tiers[2].m_pts > max_M) max_M = tiers[2].m_pts;

        /* 1. Self-patch diagonal blocks via exact 4-subtriangle Duffy quadrature */
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t p = 0; p < nq; ++p) {
            if (use_filter && (!quad_r_act[p] || !quad_c_act[p])) continue;
            integrate_self_patch(g, b, p, k, inv_4pi, gl_self_obs, gl_self_duf, tgt);
        }

        /* 2. Off-diagonal patch pairs (p < q) via 3-tier factored matrix multiplication */
        int alloc_err = 0;
        #pragma omp parallel
        {
            em_real_t *G_re = (em_real_t *)malloc((size_t)max_M * (size_t)max_M * sizeof(em_real_t));
            em_real_t *G_im = (em_real_t *)malloc((size_t)max_M * (size_t)max_M * sizeof(em_real_t));
            em_real_t *T_re = (em_real_t *)malloc((size_t)max_K * (size_t)max_M * sizeof(em_real_t));
            em_real_t *T_im = (em_real_t *)malloc((size_t)max_K * (size_t)max_M * sizeof(em_real_t));
            em_real_t *A_re = (em_real_t *)malloc((size_t)max_K * (size_t)max_K * sizeof(em_real_t));
            em_real_t *A_im = (em_real_t *)malloc((size_t)max_K * (size_t)max_K * sizeof(em_real_t));
            em_real_t *B_re = (em_real_t *)malloc((size_t)max_K * (size_t)max_K * sizeof(em_real_t));
            em_real_t *B_im = (em_real_t *)malloc((size_t)max_K * (size_t)max_K * sizeof(em_real_t));
            if (!G_re || !G_im || !T_re || !T_im || !A_re || !A_im || !B_re || !B_im) {
                #pragma omp atomic write
                alloc_err = 1;
            }

            #pragma omp for schedule(dynamic, 4)
            for (size_t p = 0; p < nq; ++p) {
                if (alloc_err) continue;
                const hob_patch_dof_t *dp = &b->patch_dofs[p];
                int KP = dp->num_local;
                if (KP == 0) continue;
                if (use_filter && !quad_r_act[p] && !quad_c_act[p]) continue;

                vec3_t cp = g->quads[p].centroid;
                em_real_t hp = g->quads[p].h_max;

                for (size_t q = p + 1; q < nq; ++q) {
                    const hob_patch_dof_t *dq = &b->patch_dofs[q];
                    int KQ = dq->num_local;
                    if (KQ == 0) continue;

                    if (use_filter) {
                        int want_pq = (quad_r_act[p] && quad_c_act[q]);
                        int want_qp = (quad_r_act[q] && quad_c_act[p]);
                        if (!want_pq && !want_qp) continue;
                    }

                    int tier = 2; /* far */
                    if (hob_quads_touch(b, p, q)) {
                        tier = 0; /* touching (shared edge or vertex) */
                    } else {
                        em_real_t dist = vec3_dist(cp, g->quads[q].centroid);
                        em_real_t h = (hp > g->quads[q].h_max) ? hp : g->quads[q].h_max;
                        if (dist < cfg->near_ratio * h) tier = 1; /* near */
                    }

                    const hob_tier_table_t *tt = &tiers[tier];
                    int M = tt->m_pts;
                    const vec3_t *pos_p = tt->pos + p * (size_t)M;
                    const vec3_t *pos_q = tt->pos + q * (size_t)M;

                    /* Build M x M complex Green's matrix G(r_a, r_b) */
                    for (int a = 0; a < M; ++a) {
                        vec3_t ra = pos_p[a];
                        em_real_t *gr_row = G_re + (size_t)a * (size_t)M;
                        em_real_t *gi_row = G_im + (size_t)a * (size_t)M;
                        for (int bp = 0; bp < M; ++bp) {
                            em_real_t R = vec3_dist(ra, pos_q[bp]);
                            em_real_t kr = k * R;
                            em_real_t invR = inv_4pi / R;
                            gr_row[bp] = invR * EM_COS(kr);
                            gi_row[bp] = -invR * EM_SIN(kr);
                        }
                    }

                    size_t blk_sz = (size_t)KP * (size_t)KQ;
                    memset(A_re, 0, blk_sz * sizeof(em_real_t));
                    memset(A_im, 0, blk_sz * sizeof(em_real_t));
                    memset(B_re, 0, blk_sz * sizeof(em_real_t));
                    memset(B_im, 0, blk_sz * sizeof(em_real_t));

                    size_t off_p = tt->dof_off[p];
                    size_t off_q = tt->dof_off[q];

                    accumulate_factored(KP, KQ, M, tt->Fx + off_p, tt->Fx + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Fy + off_p, tt->Fy + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Fz + off_p, tt->Fz + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Div + off_p, tt->Div + off_q,
                                        G_re, G_im, T_re, T_im, B_re, B_im);

                    for (int im = 0; im < KP; ++im) {
                        size_t gm = (size_t)dp->modes[im].global_idx;
                        for (int in = 0; in < KQ; ++in) {
                            size_t gn = (size_t)dq->modes[in].global_idx;
                            size_t kidx = (size_t)im * (size_t)KQ + (size_t)in;
                            em_cplx_t da = cplx_make(A_re[kidx], A_im[kidx]);
                            em_cplx_t db = cplx_make(B_re[kidx], B_im[kidx]);
                            em_cplx_t dz = cplx_add(cplx_mul(tgt->c_a, da),
                                                    cplx_mul(tgt->c_b, db));
                            hob_scatter_pair_both(tgt, gm, gn, dz);
                        }
                    }
                }
            }

            free(G_re); free(G_im); free(T_re); free(T_im);
            free(A_re); free(A_im); free(B_re); free(B_im);
        }

        if (alloc_err) return HOB_ERR_ALLOC;
    }

    if (!V_out) return HOB_OK;

    /* 3. Assemble plane-wave excitation RHS V(omega) using near-tier quadrature */
    em_cplx_t spec = hob_source_spectrum(src, freq_hz);
    const hob_tier_table_t *vt = &tiers[1];
    int Mv = vt->m_pts;
    #pragma omp parallel for schedule(static)
    for (size_t q = 0; q < nq; ++q) {
        const hob_patch_dof_t *dq = &b->patch_dofs[q];
        int KQ = dq->num_local;
        if (KQ == 0) continue;
        const vec3_t *pos_q = vt->pos + q * (size_t)Mv;
        size_t off_q = vt->dof_off[q];

        for (int a = 0; a < Mv; ++a) {
            em_real_t ph = k * vec3_dot(vec3_sub(pos_q[a], src->r_ref), src->k_hat);
            em_cplx_t ef = cplx_mul(spec, cplx_exp_mi(ph));
            for (int m = 0; m < KQ; ++m) {
                size_t idx = off_q + (size_t)m * (size_t)Mv + (size_t)a;
                em_real_t dot = vt->Fx[idx] * src->E0.x +
                                vt->Fy[idx] * src->E0.y +
                                vt->Fz[idx] * src->E0.z;
                size_t gm = (size_t)dq->modes[m].global_idx;
                #pragma omp atomic
                V_out[gm].re += ef.re * dot;
                #pragma omp atomic
                V_out[gm].im += ef.im * dot;
            }
        }
    }

    return HOB_OK;
}

#ifdef EM_ENABLE_CUDA
static void hob_build_index_maps(const hob_mat_target_t *tgt,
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

static int hob_assemble_cpu_residual(
    const hob_geom_t *g, const hob_basis_set_t *b, const hob_config_t *cfg,
    em_real_t k, em_real_t inv_4pi,
    const hob_tier_table_t tiers[3],
    const hob_gl1d_t *gl_self_obs, const hob_gl1d_t *gl_self_duf,
    const uint8_t *quad_r_act, const uint8_t *quad_c_act,
    const int tier_gpu_ok[2],
    const hob_mat_target_t *tgt) {
    size_t nq = g->num_quads;
    int use_filter = (quad_r_act != NULL && quad_c_act != NULL);

    int max_K = 0;
    for (size_t q = 0; q < nq; ++q) {
        if (b->patch_dofs[q].num_local > max_K) max_K = b->patch_dofs[q].num_local;
    }
    int max_M = tiers[0].m_pts;
    if (!tier_gpu_ok[0] && tiers[1].m_pts > max_M) max_M = tiers[1].m_pts;
    if (!tier_gpu_ok[1] && tiers[2].m_pts > max_M) max_M = tiers[2].m_pts;

    /* 1. Self-patch diagonal blocks via exact 4-subtriangle Duffy quadrature */
    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t p = 0; p < nq; ++p) {
        if (use_filter && (!quad_r_act[p] || !quad_c_act[p])) continue;
        integrate_self_patch(g, b, p, k, inv_4pi, gl_self_obs, gl_self_duf, tgt);
    }

    /* 2. Touching pairs (tier 0) + any tier not resident on GPU */
    int alloc_err = 0;
    int need_full_scan = (!tier_gpu_ok[0] || !tier_gpu_ok[1]);
    #pragma omp parallel
    {
        em_real_t *G_re = (em_real_t *)malloc((size_t)max_M * (size_t)max_M * sizeof(em_real_t));
        em_real_t *G_im = (em_real_t *)malloc((size_t)max_M * (size_t)max_M * sizeof(em_real_t));
        em_real_t *T_re = (em_real_t *)malloc((size_t)max_K * (size_t)max_M * sizeof(em_real_t));
        em_real_t *T_im = (em_real_t *)malloc((size_t)max_K * (size_t)max_M * sizeof(em_real_t));
        em_real_t *A_re = (em_real_t *)malloc((size_t)max_K * (size_t)max_K * sizeof(em_real_t));
        em_real_t *A_im = (em_real_t *)malloc((size_t)max_K * (size_t)max_K * sizeof(em_real_t));
        em_real_t *B_re = (em_real_t *)malloc((size_t)max_K * (size_t)max_K * sizeof(em_real_t));
        em_real_t *B_im = (em_real_t *)malloc((size_t)max_K * (size_t)max_K * sizeof(em_real_t));
        if (!G_re || !G_im || !T_re || !T_im || !A_re || !A_im || !B_re || !B_im) {
            #pragma omp atomic write
            alloc_err = 1;
        }

        #pragma omp for schedule(dynamic, 4)
        for (size_t p = 0; p < nq; ++p) {
            if (alloc_err) continue;
            const hob_patch_dof_t *dp = &b->patch_dofs[p];
            int KP = dp->num_local;
            if (KP == 0) continue;
            if (use_filter && !quad_r_act[p] && !quad_c_act[p]) continue;

            if (!need_full_scan) {
                /* Fast O(Q) path: iterate ONLY over CSR touching neighbors q > p */
                size_t t0 = b->touch_row_ptr[p];
                size_t t1 = b->touch_row_ptr[p + 1];
                const hob_tier_table_t *tt = &tiers[0];
                int M = tt->m_pts;
                const vec3_t *pos_p = tt->pos + p * (size_t)M;
                size_t off_p = tt->dof_off[p];

                for (size_t ti = t0; ti < t1; ++ti) {
                    size_t q = (size_t)b->touch_col_idx[ti];
                    if (q <= p) continue;
                    const hob_patch_dof_t *dq = &b->patch_dofs[q];
                    int KQ = dq->num_local;
                    if (KQ == 0) continue;
                    if (use_filter) {
                        int want_pq = (quad_r_act[p] && quad_c_act[q]);
                        int want_qp = (quad_r_act[q] && quad_c_act[p]);
                        if (!want_pq && !want_qp) continue;
                    }

                    const vec3_t *pos_q = tt->pos + q * (size_t)M;
                    for (int a = 0; a < M; ++a) {
                        vec3_t ra = pos_p[a];
                        em_real_t *gr_row = G_re + (size_t)a * (size_t)M;
                        em_real_t *gi_row = G_im + (size_t)a * (size_t)M;
                        for (int bp = 0; bp < M; ++bp) {
                            em_real_t R = vec3_dist(ra, pos_q[bp]);
                            em_real_t kr = k * R;
                            em_real_t invR = inv_4pi / R;
                            gr_row[bp] = invR * EM_COS(kr);
                            gi_row[bp] = -invR * EM_SIN(kr);
                        }
                    }

                    size_t blk_sz = (size_t)KP * (size_t)KQ;
                    memset(A_re, 0, blk_sz * sizeof(em_real_t));
                    memset(A_im, 0, blk_sz * sizeof(em_real_t));
                    memset(B_re, 0, blk_sz * sizeof(em_real_t));
                    memset(B_im, 0, blk_sz * sizeof(em_real_t));

                    size_t off_q = tt->dof_off[q];
                    accumulate_factored(KP, KQ, M, tt->Fx + off_p, tt->Fx + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Fy + off_p, tt->Fy + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Fz + off_p, tt->Fz + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Div + off_p, tt->Div + off_q,
                                        G_re, G_im, T_re, T_im, B_re, B_im);

                    for (int im = 0; im < KP; ++im) {
                        size_t gm = (size_t)dp->modes[im].global_idx;
                        for (int in = 0; in < KQ; ++in) {
                            size_t gn = (size_t)dq->modes[in].global_idx;
                            size_t kidx = (size_t)im * (size_t)KQ + (size_t)in;
                            em_cplx_t da = cplx_make(A_re[kidx], A_im[kidx]);
                            em_cplx_t db = cplx_make(B_re[kidx], B_im[kidx]);
                            em_cplx_t dz = cplx_add(cplx_mul(tgt->c_a, da),
                                                    cplx_mul(tgt->c_b, db));
                            hob_scatter_pair_both(tgt, gm, gn, dz);
                        }
                    }
                }
            } else {
                vec3_t cp = g->quads[p].centroid;
                em_real_t hp = g->quads[p].h_max;
                for (size_t q = p + 1; q < nq; ++q) {
                    const hob_patch_dof_t *dq = &b->patch_dofs[q];
                    int KQ = dq->num_local;
                    if (KQ == 0) continue;
                    if (use_filter) {
                        int want_pq = (quad_r_act[p] && quad_c_act[q]);
                        int want_qp = (quad_r_act[q] && quad_c_act[p]);
                        if (!want_pq && !want_qp) continue;
                    }
                    int tier = 2;
                    if (hob_quads_touch(b, p, q)) {
                        tier = 0;
                    } else {
                        em_real_t dist = vec3_dist(cp, g->quads[q].centroid);
                        em_real_t h = (hp > g->quads[q].h_max) ? hp : g->quads[q].h_max;
                        if (dist < cfg->near_ratio * h) tier = 1;
                    }
                    if (tier == 1 && tier_gpu_ok[0]) continue;
                    if (tier == 2 && tier_gpu_ok[1]) continue;

                    const hob_tier_table_t *tt = &tiers[tier];
                    int M = tt->m_pts;
                    const vec3_t *pos_p = tt->pos + p * (size_t)M;
                    const vec3_t *pos_q = tt->pos + q * (size_t)M;
                    for (int a = 0; a < M; ++a) {
                        vec3_t ra = pos_p[a];
                        em_real_t *gr_row = G_re + (size_t)a * (size_t)M;
                        em_real_t *gi_row = G_im + (size_t)a * (size_t)M;
                        for (int bp = 0; bp < M; ++bp) {
                            em_real_t R = vec3_dist(ra, pos_q[bp]);
                            em_real_t kr = k * R;
                            em_real_t invR = inv_4pi / R;
                            gr_row[bp] = invR * EM_COS(kr);
                            gi_row[bp] = -invR * EM_SIN(kr);
                        }
                    }

                    size_t blk_sz = (size_t)KP * (size_t)KQ;
                    memset(A_re, 0, blk_sz * sizeof(em_real_t));
                    memset(A_im, 0, blk_sz * sizeof(em_real_t));
                    memset(B_re, 0, blk_sz * sizeof(em_real_t));
                    memset(B_im, 0, blk_sz * sizeof(em_real_t));

                    size_t off_p = tt->dof_off[p];
                    size_t off_q = tt->dof_off[q];
                    accumulate_factored(KP, KQ, M, tt->Fx + off_p, tt->Fx + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Fy + off_p, tt->Fy + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Fz + off_p, tt->Fz + off_q,
                                        G_re, G_im, T_re, T_im, A_re, A_im);
                    accumulate_factored(KP, KQ, M, tt->Div + off_p, tt->Div + off_q,
                                        G_re, G_im, T_re, T_im, B_re, B_im);

                    for (int im = 0; im < KP; ++im) {
                        size_t gm = (size_t)dp->modes[im].global_idx;
                        for (int in = 0; in < KQ; ++in) {
                            size_t gn = (size_t)dq->modes[in].global_idx;
                            size_t kidx = (size_t)im * (size_t)KQ + (size_t)in;
                            em_cplx_t da = cplx_make(A_re[kidx], A_im[kidx]);
                            em_cplx_t db = cplx_make(B_re[kidx], B_im[kidx]);
                            em_cplx_t dz = cplx_add(cplx_mul(tgt->c_a, da),
                                                    cplx_mul(tgt->c_b, db));
                            hob_scatter_pair_both(tgt, gm, gn, dz);
                        }
                    }
                }
            }
        }

        free(G_re); free(G_im); free(T_re); free(T_im);
        free(A_re); free(A_im); free(B_re); free(B_im);
    }

    return alloc_err ? HOB_ERR_ALLOC : HOB_OK;
}

static int hob_stream_gpu_pairs(
    const hob_geom_t *g, const hob_basis_set_t *b, const hob_config_t *cfg,
    const uint8_t *quad_r_act, const uint8_t *quad_c_act,
    hob_cuda_asm_t *gpu_asm, const int tier_gpu_ok[2]) {
    const size_t nq = g->num_quads;
    const int use_filter = (quad_r_act != NULL && quad_c_act != NULL);
    const size_t batch_cap = 262144u;
    const em_real_t nr2 = cfg->near_ratio * cfg->near_ratio;

    uint32_t *bp[2] = {NULL, NULL};
    uint32_t *bq[2] = {NULL, NULL};
    size_t bcnt[2] = {0, 0};

    for (int t = 0; t < 2; ++t) {
        if (!tier_gpu_ok[t]) continue;
        bp[t] = (uint32_t *)malloc(batch_cap * sizeof(uint32_t));
        bq[t] = (uint32_t *)malloc(batch_cap * sizeof(uint32_t));
        if (!bp[t] || !bq[t]) {
            free(bp[0]); free(bq[0]); free(bp[1]); free(bq[1]);
            return HOB_ERR_ALLOC;
        }
    }

    int rc = HOB_OK;
    for (size_t p = 0; p < nq && rc == HOB_OK; ++p) {
        if (b->patch_dofs[p].num_local == 0) continue;
        if (use_filter && !quad_r_act[p] && !quad_c_act[p]) continue;

        const vec3_t cp = g->quads[p].centroid;
        const em_real_t hp = g->quads[p].h_max;
        const int rp = use_filter ? (int)quad_r_act[p] : 1;
        const int cp_act = use_filter ? (int)quad_c_act[p] : 1;
        const size_t t0 = b->touch_row_ptr[p];
        const size_t t1 = b->touch_row_ptr[p + 1];
        size_t ti = t0;
        while (ti < t1 && (size_t)b->touch_col_idx[ti] <= p) ++ti;

        for (size_t q = p + 1; q < nq; ++q) {
            /* Advance sorted CSR touching cursor in O(1) amortized */
            int is_touch = 0;
            if (ti < t1 && (size_t)b->touch_col_idx[ti] == q) {
                is_touch = 1;
                ++ti;
            }
            if (is_touch) continue;
            if (b->patch_dofs[q].num_local == 0) continue;
            if (use_filter) {
                int want_pq = (rp && quad_c_act[q]);
                int want_qp = (quad_r_act[q] && cp_act);
                if (!want_pq && !want_qp) continue;
            }

            em_real_t dx = cp.x - g->quads[q].centroid.x;
            em_real_t dy = cp.y - g->quads[q].centroid.y;
            em_real_t dz = cp.z - g->quads[q].centroid.z;
            em_real_t d2 = dx * dx + dy * dy + dz * dz;
            em_real_t h = (hp > g->quads[q].h_max) ? hp : g->quads[q].h_max;
            int gt = (d2 < nr2 * h * h) ? 0 : 1; /* 0 = near (tier 1), 1 = far (tier 2) */
            if (!tier_gpu_ok[gt]) continue;

            bp[gt][bcnt[gt]] = (uint32_t)p;
            bq[gt][bcnt[gt]] = (uint32_t)q;
            bcnt[gt]++;
            if (bcnt[gt] == batch_cap) {
                rc = hob_cuda_asm_add_pairs(gpu_asm, gt, bp[gt], bq[gt], bcnt[gt]);
                bcnt[gt] = 0;
                if (rc != HOB_OK) break;
            }
        }
    }

    for (int t = 0; t < 2 && rc == HOB_OK; ++t) {
        if (bcnt[t] > 0) {
            rc = hob_cuda_asm_add_pairs(gpu_asm, t, bp[t], bq[t], bcnt[t]);
        }
    }

    free(bp[0]); free(bq[0]); free(bp[1]); free(bq[1]);
    return rc;
}

/*
 * GPU-accelerated HOB matrix assembly for both In-Core and Out-of-Core.
 *
 * If d_Z_ext != NULL (MPI direct-to-VRAM in-core or OOC): fills d_Z_ext
 * directly on GPU without allocating or transferring a host matrix buffer.
 *
 * If d_Z_ext == NULL (single-GPU in-core or OOC): fills tgt->Z on GPU in one
 * pass (or automatically in column strips if tgt->Z exceeds free VRAM).
 */
static int assemble_hob_system_gpu(
    const hob_geom_t *g, const hob_basis_set_t *b, const hob_source_t *src,
    const hob_config_t *cfg, double freq_hz,
    const hob_tier_table_t tiers[3],
    const hob_gl1d_t *gl_self_obs, const hob_gl1d_t *gl_self_duf,
    const uint8_t *quad_r_act, const uint8_t *quad_c_act,
    const hob_mat_target_t *tgt, em_cplx_t *V_out,
    hob_cuda_asm_t *gpu_asm, const int tier_gpu_ok[2],
    em_cplx_t *d_Z_ext) {
    size_t N = b->num_total;
    size_t nq = g->num_quads;
    size_t lld_eff = (tgt->ooc_mode || tgt->distributed) ? tgt->lld : tgt->N;
    size_t loc_n_eff = (tgt->ooc_mode || tgt->distributed) ? tgt->loc_n : tgt->N;
    size_t loc_elems = lld_eff * loc_n_eff;

    em_real_t omega = EM_R(2.0) * EM_PI * (em_real_t)freq_hz;
    em_real_t k = omega / EM_C0;
    em_real_t inv_4pi = EM_R(1.0) / (EM_R(4.0) * EM_PI);

    int rc = HOB_OK;

    if (loc_elems > 0) {
        int32_t *row_map = (int32_t *)malloc(N * sizeof(int32_t));
        int32_t *col_map = (int32_t *)malloc(N * sizeof(int32_t));
        if (!row_map || !col_map) {
            free(row_map);
            free(col_map);
            return HOB_ERR_ALLOC;
        }
        hob_build_index_maps(tgt, row_map, col_map);

        if (d_Z_ext != NULL) {
            /* Direct-to-VRAM path (MPI In-Core d_Z or MPI OOC d_slab) */
            rc = hob_cuda_asm_begin(gpu_asm, d_Z_ext, lld_eff, loc_n_eff,
                                    row_map, col_map, k, tgt->c_a, tgt->c_b);
            if (rc == HOB_OK) {
                rc = hob_stream_gpu_pairs(g, b, cfg, quad_r_act, quad_c_act,
                                          gpu_asm, tier_gpu_ok);
            }

            /* Overlap CPU self-patch Duffy + touching pairs while GPU kernels execute */
            int n_thr = 1;
#ifdef _OPENMP
            n_thr = omp_get_max_threads();
            if (n_thr < 1) n_thr = 1;
#endif
            hob_trip_vec_t *thr_trips =
                (hob_trip_vec_t *)calloc((size_t)n_thr, sizeof(*thr_trips));
            if (!thr_trips) {
                rc = HOB_ERR_ALLOC;
            } else if (rc == HOB_OK) {
                hob_mat_target_t cpu_tgt = *tgt;
                cpu_tgt.thr_trips = thr_trips;
                cpu_tgt.n_thr_trips = n_thr;
                rc = hob_assemble_cpu_residual(g, b, cfg, k, inv_4pi, tiers,
                                               gl_self_obs, gl_self_duf,
                                               quad_r_act, quad_c_act,
                                               tier_gpu_ok, &cpu_tgt);
                for (int t = 0; t < n_thr && rc == HOB_OK; ++t) {
                    if (thr_trips[t].err) rc = HOB_ERR_ALLOC;
                }
                for (int t = 0; t < n_thr && rc == HOB_OK; ++t) {
                    if (thr_trips[t].len > 0) {
                        rc = hob_cuda_asm_add_triplets(gpu_asm, thr_trips[t].buf,
                                                       thr_trips[t].len);
                    }
                }
            }
            if (thr_trips) {
                for (int t = 0; t < n_thr; ++t) free(thr_trips[t].buf);
                free(thr_trips);
            }

            if (rc == HOB_OK) {
                rc = hob_cuda_asm_finish(gpu_asm, NULL, lld_eff, loc_n_eff);
            }
        } else {
            /* Single-GPU host-target path (auto column-strip chunking for VRAM safety) */
            size_t free_vram = hob_cuda_asm_free_vram();
            size_t bytes_per_col = lld_eff * sizeof(em_cplx_t);
            size_t avail = (size_t)(0.55 * (double)free_vram);
            size_t strip_cols = (bytes_per_col > 0) ? (avail / bytes_per_col) : 0;
            if (strip_cols > loc_n_eff) strip_cols = loc_n_eff;

            if (strip_cols == 0) {
                /* VRAM cannot fit even 1 column: fall back transparently to CPU */
                free(row_map);
                free(col_map);
                return assemble_hob_system(g, b, src, cfg, freq_hz, tiers,
                                           gl_self_obs, gl_self_duf,
                                           quad_r_act, quad_c_act, tgt, V_out);
            }

            int32_t *strip_col_map = (int32_t *)malloc(N * sizeof(int32_t));
            uint8_t *strip_c_act = (uint8_t *)malloc(nq * sizeof(uint8_t));
            uint8_t *strip_r_own = NULL;
            const uint8_t *strip_r_ptr = quad_r_act;
            if (!strip_r_ptr) {
                strip_r_own = (uint8_t *)malloc(nq * sizeof(uint8_t));
                if (strip_r_own) memset(strip_r_own, 1, nq * sizeof(uint8_t));
                strip_r_ptr = strip_r_own;
            }
            if (!strip_col_map || !strip_c_act || (!quad_r_act && !strip_r_own)) {
                free(strip_col_map);
                free(strip_c_act);
                free(strip_r_own);
                free(row_map);
                free(col_map);
                return HOB_ERR_ALLOC;
            }

            for (size_t sc0 = 0; sc0 < loc_n_eff && rc == HOB_OK; sc0 += strip_cols) {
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
                for (size_t q = 0; q < nq; ++q) {
                    uint8_t act = 0u;
                    const hob_patch_dof_t *pd = &b->patch_dofs[q];
                    for (int m = 0; m < pd->num_local; ++m) {
                        if (strip_col_map[pd->modes[m].global_idx] >= 0) {
                            act = 1u;
                            break;
                        }
                    }
                    strip_c_act[q] = act;
                }

                rc = hob_cuda_asm_begin(gpu_asm, NULL, lld_eff, sc_w,
                                        row_map, strip_col_map, k,
                                        tgt->c_a, tgt->c_b);
                if (rc == HOB_OK) {
                    rc = hob_stream_gpu_pairs(g, b, cfg, strip_r_ptr, strip_c_act,
                                              gpu_asm, tier_gpu_ok);
                }
                if (rc == HOB_OK) {
                    rc = hob_cuda_asm_finish(gpu_asm, tgt->Z + sc0 * lld_eff,
                                             lld_eff, sc_w);
                }
            }

            free(strip_col_map);
            free(strip_c_act);
            free(strip_r_own);

            /* Add CPU self-patch Duffy + touching contributions directly into tgt->Z */
            if (rc == HOB_OK) {
                rc = hob_assemble_cpu_residual(g, b, cfg, k, inv_4pi, tiers,
                                               gl_self_obs, gl_self_duf,
                                               quad_r_act, quad_c_act,
                                               tier_gpu_ok, tgt);
            }
        }

        free(row_map);
        free(col_map);
        if (rc != HOB_OK) return rc;
    }

    if (!V_out) return HOB_OK;

    memset(V_out, 0, N * sizeof(em_cplx_t));
    em_cplx_t spec = hob_source_spectrum(src, freq_hz);
    const hob_tier_table_t *vt = &tiers[1];
    int Mv = vt->m_pts;
    #pragma omp parallel for schedule(static)
    for (size_t q = 0; q < nq; ++q) {
        const hob_patch_dof_t *dq = &b->patch_dofs[q];
        int KQ = dq->num_local;
        if (KQ == 0) continue;
        const vec3_t *pos_q = vt->pos + q * (size_t)Mv;
        size_t off_q = vt->dof_off[q];

        for (int a = 0; a < Mv; ++a) {
            em_real_t ph = k * vec3_dot(vec3_sub(pos_q[a], src->r_ref), src->k_hat);
            em_cplx_t ef = cplx_mul(spec, cplx_exp_mi(ph));
            for (int m = 0; m < KQ; ++m) {
                size_t idx = off_q + (size_t)m * (size_t)Mv + (size_t)a;
                em_real_t dot = vt->Fx[idx] * src->E0.x +
                                vt->Fy[idx] * src->E0.y +
                                vt->Fz[idx] * src->E0.z;
                size_t gm = (size_t)dq->modes[m].global_idx;
                #pragma omp atomic
                V_out[gm].re += ef.re * dot;
                #pragma omp atomic
                V_out[gm].im += ef.im * dot;
            }
        }
    }

    return HOB_OK;
}
#endif /* EM_ENABLE_CUDA */

/* ---------------- Single-Node Complex LU Solvers ---------------- */

static int cpu_cplx_lu_solve(size_t n, em_cplx_t *A, em_cplx_t *b) {
    size_t *piv = (size_t *)malloc(n * sizeof(size_t));
    if (!piv) return HOB_ERR_ALLOC;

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
            return HOB_ERR_SOLVER;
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

    for (size_t k = 0; k < n; ++k) {
        em_cplx_t bk = b[k];
        const em_cplx_t *col_k = A + k * n;
        for (size_t i = k + 1; i < n; ++i) {
            em_cplx_t prod = cplx_mul(col_k[i], bk);
            b[i].re -= prod.re;
            b[i].im -= prod.im;
        }
    }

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
    return HOB_OK;
}

static int local_cplx_solve(hob_backend_t backend, size_t n, em_cplx_t *A,
                            em_cplx_t *b, const char **used_name) {
#ifdef EM_FD_ENABLE_LAPACK
    if (backend != HOB_BACKEND_CPU) {
        int ni = (int)n;
        int nrhs = 1;
        int info = 0;
        int *ipiv = (int *)malloc(n * sizeof(int));
        if (!ipiv) return HOB_ERR_ALLOC;
        char trans = 'N';
        HOB_LAPACK_GETRF(&ni, &ni, A, &ni, ipiv, &info);
        if (info == 0) {
            HOB_LAPACK_GETRS(&trans, &ni, &nrhs, A, &ni, ipiv, b, &ni, &info);
        }
        free(ipiv);
        if (used_name) *used_name = "lapack";
        return (info == 0) ? HOB_OK : HOB_ERR_SOLVER;
    }
#else
    (void)backend;
#endif
    if (used_name) *used_name = "cpu";
    return cpu_cplx_lu_solve(n, A, b);
}

/* ---------------- Out-of-Core Left-Looking Slab LU Engine ---------------- */

static void cpu_cplx_laswp(em_cplx_t *A, size_t lda, size_t ncols,
                           size_t col_offset, size_t n_pivs,
                           const int64_t *ipiv_1based) {
    if (ncols == 0 || n_pivs == 0) return;
    #pragma omp parallel for schedule(static) if (ncols > 16)
    for (size_t j = 0; j < ncols; ++j) {
        em_cplx_t *col = A + j * lda;
        for (size_t c = 0; c < n_pivs; ++c) {
            size_t r1 = col_offset + c;
            size_t r2 = col_offset + (size_t)(ipiv_1based[c] - 1);
            if (r1 != r2) {
                em_cplx_t tmp = col[r1];
                col[r1] = col[r2];
                col[r2] = tmp;
            }
        }
    }
}

static void cpu_cplx_trsm_llnu(size_t m, size_t n,
                               const em_cplx_t *L, size_t ldL,
                               em_cplx_t *B, size_t ldB) {
    if (m == 0 || n == 0) return;
    #pragma omp parallel for schedule(static) if (n > 8)
    for (size_t j = 0; j < n; ++j) {
        em_cplx_t *bj = B + j * ldB;
        for (size_t k = 0; k < m; ++k) {
            em_cplx_t bkj = bj[k];
            const em_cplx_t *lk = L + k * ldL;
            for (size_t i = k + 1; i < m; ++i) {
                em_cplx_t prod = cplx_mul(lk[i], bkj);
                bj[i].re -= prod.re;
                bj[i].im -= prod.im;
            }
        }
    }
}

static void cpu_cplx_gemm_nn_sub(size_t m, size_t n, size_t k,
                                 const em_cplx_t *A, size_t ldA,
                                 const em_cplx_t *B, size_t ldB,
                                 em_cplx_t *C, size_t ldC) {
    if (m == 0 || n == 0 || k == 0) return;
    #pragma omp parallel for schedule(static) if (n > 4)
    for (size_t j = 0; j < n; ++j) {
        em_cplx_t *cj = C + j * ldC;
        const em_cplx_t *bj = B + j * ldB;
        for (size_t p = 0; p < k; ++p) {
            em_cplx_t bpj = bj[p];
            const em_cplx_t *ap = A + p * ldA;
            for (size_t i = 0; i < m; ++i) {
                em_cplx_t prod = cplx_mul(ap[i], bpj);
                cj[i].re -= prod.re;
                cj[i].im -= prod.im;
            }
        }
    }
}

static int cpu_cplx_getrf_rect(size_t m, size_t n, em_cplx_t *A, size_t lda,
                               int64_t *ipiv_1based) {
    if (m < n) return HOB_ERR_INVALID_ARG;
    for (size_t k = 0; k < n; ++k) {
        size_t p = k;
        em_real_t maxv = cplx_abs2(A[k * lda + k]);
        for (size_t i = k + 1; i < m; ++i) {
            em_real_t v = cplx_abs2(A[k * lda + i]);
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > EM_R(0.0))) {
            return HOB_ERR_SOLVER;
        }
        ipiv_1based[k] = (int64_t)(p + 1);
        if (p != k) {
            for (size_t j = 0; j < n; ++j) {
                em_cplx_t tmp = A[j * lda + k];
                A[j * lda + k] = A[j * lda + p];
                A[j * lda + p] = tmp;
            }
        }
        em_cplx_t diag = A[k * lda + k];
        em_cplx_t *col_k = A + k * lda;
        for (size_t i = k + 1; i < m; ++i) {
            col_k[i] = cplx_div(col_k[i], diag);
        }
        #pragma omp parallel for schedule(static) if (n - k > 32)
        for (size_t j = k + 1; j < n; ++j) {
            em_cplx_t akj = A[j * lda + k];
            em_cplx_t *col_j = A + j * lda;
            for (size_t i = k + 1; i < m; ++i) {
                em_cplx_t prod = cplx_mul(col_k[i], akj);
                col_j[i].re -= prod.re;
                col_j[i].im -= prod.im;
            }
        }
    }
    return HOB_OK;
}

static void local_ooc_update_panel(hob_backend_t backend, size_t N,
                                   em_cplx_t *h_slab, size_t slab_cols,
                                   size_t g_col0, size_t w,
                                   const em_cplx_t *h_panel) {
    if (slab_cols == 0 || w == 0) return;
    size_t rows = N - g_col0;
    size_t rem_rows = rows - w;
#ifdef EM_FD_ENABLE_LAPACK
    if (backend != HOB_BACKEND_CPU) {
        char side = 'L', uplo = 'L', trans = 'N', diag = 'U';
        int wi = (int)w;
        int nci = (int)slab_cols;
        int ldL = (int)rows;
        int ldB = (int)N;
        em_cplx_t one = cplx_make(EM_R(1.0), EM_R(0.0));
        em_cplx_t neg_one = cplx_make(EM_R(-1.0), EM_R(0.0));
        HOB_BLAS_TRSM(&side, &uplo, &trans, &diag, &wi, &nci, &one,
                      h_panel, &ldL, h_slab + g_col0, &ldB);
        if (rem_rows > 0) {
            int rmi = (int)rem_rows;
            HOB_BLAS_GEMM(&trans, &trans, &rmi, &nci, &wi, &neg_one,
                          h_panel + w, &ldL,
                          h_slab + g_col0, &ldB,
                          &one, h_slab + g_col0 + w, &ldB);
        }
        return;
    }
#else
    (void)backend;
#endif
    cpu_cplx_trsm_llnu(w, slab_cols, h_panel, rows, h_slab + g_col0, N);
    if (rem_rows > 0) {
        cpu_cplx_gemm_nn_sub(rem_rows, slab_cols, w,
                             h_panel + w, rows,
                             h_slab + g_col0, N,
                             h_slab + g_col0 + w, N);
    }
}

static int local_ooc_factor_panel(hob_backend_t backend, size_t N,
                                  em_cplx_t *h_slab, size_t col_offset,
                                  size_t slab_cols, int64_t *ipiv_out,
                                  const char **used_name) {
    size_t M_k = N - col_offset;
#ifdef EM_FD_ENABLE_LAPACK
    if (backend != HOB_BACKEND_CPU) {
        int mi = (int)M_k;
        int ni = (int)slab_cols;
        int lda = (int)N;
        int info = 0;
        int *ipiv_i = (int *)malloc(slab_cols * sizeof(int));
        if (!ipiv_i) return HOB_ERR_ALLOC;
        HOB_LAPACK_GETRF(&mi, &ni, h_slab + col_offset, &lda, ipiv_i, &info);
        if (info == 0) {
            for (size_t c = 0; c < slab_cols; ++c) {
                ipiv_out[c] = (int64_t)ipiv_i[c];
            }
        }
        free(ipiv_i);
        if (used_name) *used_name = "lapack+ooc";
        return (info == 0) ? HOB_OK : HOB_ERR_SOLVER;
    }
#else
    (void)backend;
#endif
    if (used_name) *used_name = "cpu+ooc";
    return cpu_cplx_getrf_rect(M_k, slab_cols, h_slab + col_offset, N, ipiv_out);
}

static int ooc_mkdir_p(const char *path) {
    if (!path || path[0] == '\0') return HOB_ERR_INVALID_ARG;
    char tmp[512];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return HOB_ERR_INVALID_ARG;
    memcpy(tmp, path, len + 1);
    while (len > 1 && tmp[len - 1] == '/') {
        tmp[--len] = '\0';
    }
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return HOB_ERR_IO;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return HOB_ERR_IO;
    }
    return HOB_OK;
}

static void ooc_slab_path(char *out, size_t out_sz, const char *dir,
                          size_t fi, size_t slab_idx, int rank) {
    snprintf(out, out_sz, "%s/hob_slab_f%zu_s%zu_r%d.bin",
             dir, fi, slab_idx, rank);
}

static int ooc_write_all(FILE *fp, const void *buf, size_t nbytes) {
    const unsigned char *p = (const unsigned char *)buf;
    const size_t chunk = (size_t)128 * 1024 * 1024;
    while (nbytes > 0) {
        size_t n = (nbytes > chunk) ? chunk : nbytes;
        if (fwrite(p, 1, n, fp) != n) return HOB_ERR_IO;
        p += n;
        nbytes -= n;
    }
    return HOB_OK;
}

static int ooc_read_all(FILE *fp, void *buf, size_t nbytes) {
    unsigned char *p = (unsigned char *)buf;
    const size_t chunk = (size_t)128 * 1024 * 1024;
    while (nbytes > 0) {
        size_t n = (nbytes > chunk) ? chunk : nbytes;
        if (fread(p, 1, n, fp) != n) return HOB_ERR_IO;
        p += n;
        nbytes -= n;
    }
    return HOB_OK;
}

static int ooc_read_panel_compact(FILE *fp, size_t N, size_t loc_col0,
                                  size_t w, size_t row0, em_cplx_t *buf) {
    off_t byte_off = (off_t)(loc_col0 * N) * (off_t)sizeof(em_cplx_t);
    if (fseeko(fp, byte_off, SEEK_SET) != 0) return HOB_ERR_IO;
    int rc = ooc_read_all(fp, buf, N * w * sizeof(em_cplx_t));
    if (rc != HOB_OK) return rc;
    if (row0 > 0) {
        size_t rows = N - row0;
        for (size_t c = 0; c < w; ++c) {
            memmove(buf + c * rows, buf + c * N + row0,
                    rows * sizeof(em_cplx_t));
        }
    }
    return HOB_OK;
}

static void ooc_cleanup_freq_files(const char *dir, size_t fi,
                                   size_t num_slabs, int rank) {
    char path[640];
    for (size_t s = 0; s < num_slabs; ++s) {
        ooc_slab_path(path, sizeof(path), dir, fi, s, rank);
        (void)unlink(path);
    }
}

static size_t hob_ooc_local_cols(size_t slab_cols, size_t nb,
                                 int use_dist, int rank, int nranks) {
    if (!use_dist) return slab_cols;
#ifdef EM_ENABLE_MPI
    return hob_dist_ooc_numroc(slab_cols, nb, rank, nranks);
#else
    (void)nb; (void)rank; (void)nranks;
    return slab_cols;
#endif
}

static void hob_ooc_choose_params(size_t N, const hob_config_t *cfg,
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
        double bytes_per_col = (double)N * (double)sizeof(em_cplx_t);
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

static int solve_freq_out_of_core(
    const hob_geom_t *g, const hob_basis_set_t *b, const hob_source_t *src,
    const hob_config_t *cfg, size_t fi, double freq_hz,
    const hob_tier_table_t tiers[3],
    const hob_gl1d_t *gl_self_obs, const hob_gl1d_t *gl_self_duf,
    size_t nb, size_t max_slab_cols, size_t num_slabs,
    int use_dist, int mpi_rank, int mpi_size,
    void *dist_ooc_ctx_v,
    void *gpu_asm_v, const int tier_gpu_ok[2],
    em_cplx_t *h_slab, em_cplx_t *h_panel,
    uint8_t *quad_r_act, uint8_t *quad_c_act,
    em_cplx_t *V_buf, em_cplx_t *I_out,
    const char **used_backend,
    double *out_dt_asm, double *out_dt_slv, double *out_dt_io) {
    size_t N = b->num_total;
    const char *ooc_dir =
        (cfg->ooc_dir && cfg->ooc_dir[0] != '\0') ? cfg->ooc_dir : "/tmp/em_hob_ooc";

    int rc = ooc_mkdir_p(ooc_dir);
#ifdef EM_ENABLE_MPI
    hob_dist_ooc_ctx_t *ooc_ctx = (hob_dist_ooc_ctx_t *)dist_ooc_ctx_v;
    if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#else
    (void)dist_ooc_ctx_v;
#endif
#ifdef EM_ENABLE_CUDA
    hob_cuda_asm_t *gpu_asm = (hob_cuda_asm_t *)gpu_asm_v;
#else
    (void)gpu_asm_v;
    (void)tier_gpu_ok;
#endif
    if (rc != HOB_OK) return rc;

    size_t *slab_col0 = (size_t *)calloc(num_slabs, sizeof(size_t));
    size_t *slab_width = (size_t *)calloc(num_slabs, sizeof(size_t));
    size_t *slab_loc_cols = (size_t *)calloc(num_slabs, sizeof(size_t));
    int64_t **ipiv_all = (int64_t **)calloc(num_slabs, sizeof(int64_t *));
    if (!slab_col0 || !slab_width || !slab_loc_cols || !ipiv_all) {
        free(slab_col0); free(slab_width); free(slab_loc_cols); free(ipiv_all);
        return HOB_ERR_ALLOC;
    }

    for (size_t s = 0; s < num_slabs; ++s) {
        size_t c0 = s * max_slab_cols;
        size_t w = (c0 + max_slab_cols <= N) ? max_slab_cols : (N - c0);
        slab_col0[s] = c0;
        slab_width[s] = w;
        slab_loc_cols[s] = hob_ooc_local_cols(w, nb, use_dist, mpi_rank, mpi_size);
        ipiv_all[s] = (int64_t *)malloc(w * sizeof(int64_t));
        if (!ipiv_all[s]) rc = HOB_ERR_ALLOC;
    }
#ifdef EM_ENABLE_MPI
    if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif

    em_real_t omega = EM_R(2.0) * EM_PI * (em_real_t)freq_hz;
    hob_mat_target_t tgt;
    memset(&tgt, 0, sizeof(tgt));
    tgt.Z = h_slab;
    tgt.N = N;
    tgt.distributed = use_dist;
    tgt.ooc_mode = 1;
    tgt.nb = nb;
    tgt.npcol = use_dist ? (size_t)mpi_size : 1;
    tgt.mycol = use_dist ? (size_t)mpi_rank : 0;
    tgt.lld = N;
    tgt.c_a = cplx_make(EM_R(0.0), omega * EM_MU0);
    tgt.c_b = cplx_make(EM_R(0.0), -EM_R(1.0) / (omega * EM_EPS0));

    memset(quad_r_act, 1, g->num_quads * sizeof(uint8_t));

    double dt_asm = 0.0;
    double dt_slv = 0.0;
    double dt_io = 0.0;
    char path[640];

    /* Phase 1: Fused Slab Assembly -> Left-Looking Updates -> Panel LU -> Single Disk Write */
    for (size_t k = 0; k < num_slabs && rc == HOB_OK; ++k) {
        size_t col_k = slab_col0[k];
        size_t B_k = slab_width[k];
        size_t loc_k = slab_loc_cols[k];

        tgt.col0 = col_k;
        tgt.col1 = col_k + B_k;
        tgt.loc_n = loc_k;

        memset(quad_c_act, 0, g->num_quads * sizeof(uint8_t));
        if (loc_k > 0) {
            for (size_t q = 0; q < g->num_quads; ++q) {
                const hob_patch_dof_t *pd = &b->patch_dofs[q];
                for (int m = 0; m < pd->num_local; ++m) {
                    size_t gn = (size_t)pd->modes[m].global_idx;
                    if (gn < col_k || gn >= col_k + B_k) continue;
                    size_t sn = gn - col_k;
                    if (!use_dist ||
                        ((sn / nb) % (size_t)mpi_size) == (size_t)mpi_rank) {
                        quad_c_act[q] = 1u;
                        break;
                    }
                }
            }
        }

#ifdef EM_ENABLE_MPI
        if (use_dist) hob_dist_barrier();
#endif
        double ta0 = hob_wall_time();
        int slab_on_device = 0;
#ifdef EM_ENABLE_CUDA
        if (gpu_asm) {
            em_cplx_t *d_slab_ext = NULL;
#ifdef EM_ENABLE_MPI
            if (use_dist) {
                d_slab_ext = hob_dist_ooc_device_slab(ooc_ctx);
                slab_on_device = 1;
            }
#endif
            rc = assemble_hob_system_gpu(g, b, src, cfg, freq_hz, tiers,
                                         gl_self_obs, gl_self_duf,
                                         quad_r_act, quad_c_act, &tgt,
                                         (k == 0) ? V_buf : NULL,
                                         gpu_asm, tier_gpu_ok, d_slab_ext);
        } else
#endif
        {
            rc = assemble_hob_system(g, b, src, cfg, freq_hz, tiers, gl_self_obs,
                                     gl_self_duf, quad_r_act, quad_c_act, &tgt,
                                     (k == 0) ? V_buf : NULL);
        }
#ifdef EM_ENABLE_MPI
        if (use_dist) {
            rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
            hob_dist_barrier();
        }
#endif
        double ta_slab = hob_wall_time() - ta0;
        dt_asm += ta_slab;
        if (rc != HOB_OK) break;

        double ts0 = hob_wall_time();
        double tio_slab = 0.0;

#ifdef EM_ENABLE_MPI
        if (use_dist && !slab_on_device) {
            rc = hob_dist_ooc_upload_slab(ooc_ctx, h_slab, loc_k);
            rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
            if (rc != HOB_OK) break;
        }
#else
        (void)slab_on_device;
#endif

        /* Left-looking updates from previously factored slabs j = 0 .. k-1 */
        for (size_t j = 0; j < k && rc == HOB_OK; ++j) {
            size_t col_j = slab_col0[j];
            size_t B_j = slab_width[j];
            size_t loc_j = slab_loc_cols[j];

            /* Apply slab j's row pivots BEFORE streaming unpermuted L_j */
            if (!use_dist) {
                cpu_cplx_laswp(h_slab, N, loc_k, col_j, B_j, ipiv_all[j]);
            } else {
#ifdef EM_ENABLE_MPI
                rc = hob_dist_ooc_apply_pivots(ooc_ctx, loc_k, col_j, B_j,
                                               ipiv_all[j]);
                rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
                if (rc != HOB_OK) break;
#endif
            }

            FILE *fp_j = NULL;
            if (loc_j > 0) {
                ooc_slab_path(path, sizeof(path), ooc_dir, fi, j, mpi_rank);
                fp_j = fopen(path, "rb");
                if (!fp_j) rc = HOB_ERR_IO;
            }
#ifdef EM_ENABLE_MPI
            if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif
            if (rc != HOB_OK) {
                if (fp_j) fclose(fp_j);
                break;
            }

            size_t n_sub = (B_j + nb - 1) / nb;
            for (size_t t = 0; t < n_sub && rc == HOB_OK; ++t) {
                size_t g_col0 = col_j + t * nb;
                size_t w = (t * nb + nb <= B_j) ? nb : (B_j - t * nb);
                int owner = use_dist ? (int)(t % (size_t)mpi_size) : 0;

                if (mpi_rank == owner) {
                    size_t loc_col0 = (t / (size_t)(use_dist ? mpi_size : 1)) * nb;
                    double io0 = hob_wall_time();
                    rc = ooc_read_panel_compact(fp_j, N, loc_col0, w, g_col0,
                                                h_panel);
                    double dio = hob_wall_time() - io0;
                    tio_slab += dio;
                    dt_io += dio;
                }
#ifdef EM_ENABLE_MPI
                if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif
                if (rc != HOB_OK) break;

                if (!use_dist) {
                    local_ooc_update_panel(cfg->backend, N, h_slab, loc_k,
                                           g_col0, w, h_panel);
                } else {
#ifdef EM_ENABLE_MPI
                    rc = hob_dist_ooc_update_panel(
                        ooc_ctx, loc_k, g_col0, w, owner,
                        (mpi_rank == owner) ? h_panel : NULL);
                    rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif
                }
            }

            if (fp_j) fclose(fp_j);
        }
        if (rc != HOB_OK) break;

        /* Rectangular LU factorization of active slab panel (N - col_k) x B_k */
        if (!use_dist) {
            rc = local_ooc_factor_panel(cfg->backend, N, h_slab, col_k, B_k,
                                        ipiv_all[k], used_backend);
        } else {
#ifdef EM_ENABLE_MPI
            rc = hob_dist_ooc_factor_panel(ooc_ctx, col_k, B_k, loc_k,
                                           ipiv_all[k]);
            if (used_backend) *used_backend = "cuda+mpi+cusolverMp+ooc";
#endif
        }
        if (rc != HOB_OK) break;

        /* Validate pivot indices in [1 .. N - col_k] */
        size_t M_k = N - col_k;
        for (size_t c = 0; c < B_k; ++c) {
            if (ipiv_all[k][c] < 1 || (size_t)ipiv_all[k][c] > M_k) {
                fprintf(stderr,
                        "[em-hob-ooc rank %d] Error: invalid pivot ipiv[%zu]=%lld (M_k=%zu)\n",
                        mpi_rank, c, (long long)ipiv_all[k][c], M_k);
                rc = HOB_ERR_SOLVER;
                break;
            }
        }
#ifdef EM_ENABLE_MPI
        if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif
        if (rc != HOB_OK) break;

        /* Download factored slab from GPU and write to local disk ONCE */
#ifdef EM_ENABLE_MPI
        if (use_dist) {
            rc = hob_dist_ooc_download_slab(ooc_ctx, h_slab, loc_k);
            rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
            if (rc != HOB_OK) break;
        }
#endif
        if (loc_k > 0) {
            double io0 = hob_wall_time();
            ooc_slab_path(path, sizeof(path), ooc_dir, fi, k, mpi_rank);
            FILE *fp_w = fopen(path, "wb");
            if (!fp_w) {
                rc = HOB_ERR_IO;
            } else {
                rc = ooc_write_all(fp_w, h_slab,
                                   N * loc_k * sizeof(em_cplx_t));
                if (fclose(fp_w) != 0 && rc == HOB_OK) rc = HOB_ERR_IO;
            }
            double dio = hob_wall_time() - io0;
            tio_slab += dio;
            dt_io += dio;
        }
#ifdef EM_ENABLE_MPI
        if (use_dist) {
            rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
            hob_dist_barrier();
        }
#endif
        double ts_slab = hob_wall_time() - ts0;
        dt_slv += ts_slab;

        if (cfg->verbose && mpi_rank == 0 && rc == HOB_OK) {
            printf("[em-hob-ooc] freq %zu slab %zu/%zu (cols [%zu,%zu)): "
                   "asm=%.2fs, fact+upd+io=%.2fs (io=%.2fs)\n",
                   fi + 1, k + 1, num_slabs, col_k, col_k + B_k,
                   ta_slab, ts_slab, tio_slab);
            fflush(stdout);
        }
    }

    /* Phase 2: Out-of-Core Forward & Back Substitution (streaming slabs from disk) */
    if (rc == HOB_OK) {
        double ts_tr0 = hob_wall_time();
        memcpy(I_out, V_buf, N * sizeof(em_cplx_t));

        /* Forward substitution: j = 0 .. num_slabs - 1 */
        for (size_t j = 0; j < num_slabs && rc == HOB_OK; ++j) {
            size_t col_j = slab_col0[j];
            size_t B_j = slab_width[j];
            size_t loc_j = slab_loc_cols[j];

            /* Apply slab j pivots to RHS vector y BEFORE unpermuted L_j */
            for (size_t c = 0; c < B_j; ++c) {
                size_t r1 = col_j + c;
                size_t r2 = col_j + (size_t)(ipiv_all[j][c] - 1);
                if (r1 != r2) {
                    em_cplx_t tmp = I_out[r1];
                    I_out[r1] = I_out[r2];
                    I_out[r2] = tmp;
                }
            }

            FILE *fp_j = NULL;
            if (loc_j > 0) {
                ooc_slab_path(path, sizeof(path), ooc_dir, fi, j, mpi_rank);
                fp_j = fopen(path, "rb");
                if (!fp_j) rc = HOB_ERR_IO;
            }
#ifdef EM_ENABLE_MPI
            if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif
            if (rc != HOB_OK) {
                if (fp_j) fclose(fp_j);
                break;
            }

            size_t n_sub = (B_j + nb - 1) / nb;
            for (size_t t = 0; t < n_sub && rc == HOB_OK; ++t) {
                size_t g_col0 = col_j + t * nb;
                size_t w = (t * nb + nb <= B_j) ? nb : (B_j - t * nb);
                int owner = use_dist ? (int)(t % (size_t)mpi_size) : 0;

                if (mpi_rank == owner) {
                    size_t loc_col0 = (t / (size_t)(use_dist ? mpi_size : 1)) * nb;
                    double io0 = hob_wall_time();
                    rc = ooc_read_panel_compact(fp_j, N, loc_col0, w, 0,
                                                h_panel);
                    dt_io += (hob_wall_time() - io0);
                }
#ifdef EM_ENABLE_MPI
                if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif
                if (rc != HOB_OK) break;

                if (mpi_rank == owner) {
                    for (size_t c = 0; c < w; ++c) {
                        size_t u = g_col0 + c;
                        em_cplx_t yu = I_out[u];
                        const em_cplx_t *col_u = h_panel + c * N;
                        for (size_t r = u + 1; r < N; ++r) {
                            em_cplx_t prod = cplx_mul(col_u[r], yu);
                            I_out[r].re -= prod.re;
                            I_out[r].im -= prod.im;
                        }
                    }
                }
#ifdef EM_ENABLE_MPI
                if (use_dist) {
                    rc = hob_dist_ooc_bcast_vec(ooc_ctx, I_out + g_col0,
                                                N - g_col0, owner);
                }
#endif
            }
            if (fp_j) fclose(fp_j);
        }

        /* Back substitution: k = num_slabs - 1 down to 0 */
        for (size_t k = num_slabs; k-- > 0 && rc == HOB_OK;) {
            size_t col_k = slab_col0[k];
            size_t B_k = slab_width[k];
            size_t loc_k = slab_loc_cols[k];

            FILE *fp_k = NULL;
            if (loc_k > 0) {
                ooc_slab_path(path, sizeof(path), ooc_dir, fi, k, mpi_rank);
                fp_k = fopen(path, "rb");
                if (!fp_k) rc = HOB_ERR_IO;
            }
#ifdef EM_ENABLE_MPI
            if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif
            if (rc != HOB_OK) {
                if (fp_k) fclose(fp_k);
                break;
            }

            size_t n_sub = (B_k + nb - 1) / nb;
            for (size_t t = n_sub; t-- > 0 && rc == HOB_OK;) {
                size_t g_col0 = col_k + t * nb;
                size_t w = (t * nb + nb <= B_k) ? nb : (B_k - t * nb);
                int owner = use_dist ? (int)(t % (size_t)mpi_size) : 0;

                if (mpi_rank == owner) {
                    size_t loc_col0 = (t / (size_t)(use_dist ? mpi_size : 1)) * nb;
                    double io0 = hob_wall_time();
                    rc = ooc_read_panel_compact(fp_k, N, loc_col0, w, 0,
                                                h_panel);
                    dt_io += (hob_wall_time() - io0);
                }
#ifdef EM_ENABLE_MPI
                if (use_dist) rc = hob_dist_ooc_sync_rc(ooc_ctx, rc);
#endif
                if (rc != HOB_OK) break;

                if (mpi_rank == owner) {
                    for (size_t c = w; c-- > 0;) {
                        size_t u = g_col0 + c;
                        const em_cplx_t *col_u = h_panel + c * N;
                        em_cplx_t xu = cplx_div(I_out[u], col_u[u]);
                        I_out[u] = xu;
                        for (size_t r = 0; r < u; ++r) {
                            em_cplx_t prod = cplx_mul(col_u[r], xu);
                            I_out[r].re -= prod.re;
                            I_out[r].im -= prod.im;
                        }
                    }
                }
#ifdef EM_ENABLE_MPI
                if (use_dist) {
                    rc = hob_dist_ooc_bcast_vec(ooc_ctx, I_out, g_col0 + w,
                                                owner);
                }
#endif
            }
            if (fp_k) fclose(fp_k);
        }

        dt_slv += (hob_wall_time() - ts_tr0);
    }

    if (!cfg->ooc_keep_files || rc != HOB_OK) {
        ooc_cleanup_freq_files(ooc_dir, fi, num_slabs, mpi_rank);
    }

    for (size_t s = 0; s < num_slabs; ++s) free(ipiv_all[s]);
    free(ipiv_all);
    free(slab_col0);
    free(slab_width);
    free(slab_loc_cols);

    if (out_dt_asm) *out_dt_asm = dt_asm;
    if (out_dt_slv) *out_dt_slv = dt_slv;
    if (out_dt_io) *out_dt_io = dt_io;
    return rc;
}

/* ---------------- Public Sweep Solver ---------------- */

int hob_mom_solve_sweep(const hob_geom_t *g, const hob_basis_set_t *b,
                        const hob_source_t *src, const hob_config_t *cfg_in,
                        hob_solution_t *sol) {
    if (!g || !b || !src || !cfg_in || !sol || !cfg_in->freqs_hz ||
        cfg_in->num_freqs == 0 || b->num_total == 0) {
        return HOB_ERR_INVALID_ARG;
    }
    memset(sol, 0, sizeof(*sol));

    hob_config_t cfg = *cfg_in;
#ifdef _OPENMP
    if (cfg.num_threads > 0) omp_set_num_threads(cfg.num_threads);
#endif

    int ord = b->max_order;
    int n_self_o = (cfg.quad_self_outer > 0) ? cfg.quad_self_outer : (ord + 2 > 5 ? ord + 2 : 5);
    int n_self_d = (cfg.quad_self_duffy > 0) ? cfg.quad_self_duffy : (ord + 2 > 5 ? ord + 2 : 5);
    int n_touch  = (cfg.quad_touch > 0) ? cfg.quad_touch : (ord + 4 > 7 ? ord + 4 : 7);
    int n_near   = (cfg.quad_near > 0) ? cfg.quad_near : (ord + 2 > 5 ? ord + 2 : 5);
    int n_far    = (cfg.quad_far > 0) ? cfg.quad_far : (ord + 1 > 3 ? ord + 1 : 3);

    size_t N = b->num_total;
    size_t nf = cfg.num_freqs;
    int use_ooc = (cfg.storage == HOB_STORAGE_OUT_OF_CORE);

    int mpi_rank = 0;
    int mpi_size = 1;
    int use_dist = 0;
#ifdef EM_ENABLE_MPI
    hob_dist_get_rank_size(&mpi_rank, &mpi_size);
    if (cfg.backend == HOB_BACKEND_AUTO || cfg.backend == HOB_BACKEND_CUDA) {
        use_dist = 1;
    }
    hob_dist_layout_t dist_lay;
    memset(&dist_lay, 0, sizeof(dist_lay));
    hob_dist_ctx_t *dist_ctx = NULL;
    hob_dist_ooc_ctx_t *dist_ooc_ctx = NULL;
#else
    void *dist_ooc_ctx = NULL;
#endif

    hob_tier_table_t tiers[3];
    memset(tiers, 0, sizeof(tiers));
    hob_gl1d_t gl_self_o = {0, NULL, NULL};
    hob_gl1d_t gl_self_d = {0, NULL, NULL};

    int rc = build_tier_table(g, b, n_touch, &tiers[0]);
    if (rc == HOB_OK) rc = build_tier_table(g, b, n_near, &tiers[1]);
    if (rc == HOB_OK) rc = build_tier_table(g, b, n_far, &tiers[2]);
    if (rc == HOB_OK) rc = hob_gl1d_create(n_self_o, &gl_self_o);
    if (rc == HOB_OK) rc = hob_gl1d_create(n_self_d, &gl_self_d);

    double *freqs_copy = (double *)malloc(nf * sizeof(double));
    em_cplx_t *I_all = (em_cplx_t *)calloc(nf * N, sizeof(em_cplx_t));
    em_cplx_t *V_buf = (em_cplx_t *)malloc(N * sizeof(em_cplx_t));
    if (rc == HOB_OK && (!freqs_copy || !I_all || !V_buf)) {
        rc = HOB_ERR_ALLOC;
    }

    hob_mat_target_t tgt;
    memset(&tgt, 0, sizeof(tgt));
    tgt.N = N;

    em_cplx_t *Z_buf = NULL;
    em_cplx_t *h_panel_buf = NULL;
    uint8_t *quad_r_act = NULL;
    uint8_t *quad_c_act = NULL;
    size_t ooc_nb = 0;
    size_t ooc_slab_cols = 0;
    size_t ooc_num_slabs = 0;

    double t_start_all = hob_wall_time();

    if (rc == HOB_OK) {
        memcpy(freqs_copy, cfg.freqs_hz, nf * sizeof(double));
        if (use_ooc) {
            hob_ooc_choose_params(N, &cfg, use_dist, mpi_size,
                                  &ooc_nb, &ooc_slab_cols, &ooc_num_slabs);
            size_t max_loc_cols =
                hob_ooc_local_cols(ooc_slab_cols, ooc_nb, use_dist,
                                   mpi_rank, mpi_size);
            size_t slab_elems = N * (max_loc_cols > 0 ? max_loc_cols : 1);
            Z_buf = (em_cplx_t *)malloc(slab_elems * sizeof(em_cplx_t));
            h_panel_buf = (em_cplx_t *)malloc(N * ooc_nb * sizeof(em_cplx_t));
            quad_r_act = (uint8_t *)malloc(g->num_quads * sizeof(uint8_t));
            quad_c_act = (uint8_t *)malloc(g->num_quads * sizeof(uint8_t));
            if (!Z_buf || !h_panel_buf || !quad_r_act || !quad_c_act) {
                rc = HOB_ERR_ALLOC;
            }
#ifdef EM_ENABLE_MPI
            if (rc == HOB_OK && use_dist) {
                rc = hob_dist_ooc_create(N, ooc_slab_cols, ooc_nb, cfg.verbose,
                                         &dist_ooc_ctx);
            }
#endif
            if (rc == HOB_OK && cfg.verbose && mpi_rank == 0) {
                const char *dir =
                    (cfg.ooc_dir && cfg.ooc_dir[0] != '\0') ? cfg.ooc_dir
                                                            : "/tmp/em_hob_ooc";
                double full_gib = (double)N * (double)N *
                                  (double)sizeof(em_cplx_t) /
                                  (1024.0 * 1024.0 * 1024.0);
                double slab_gib = (double)N * (double)max_loc_cols *
                                  (double)sizeof(em_cplx_t) /
                                  (1024.0 * 1024.0 * 1024.0);
                printf("[em-hob-ooc] out-of-core left-looking slab LU: "
                       "N=%zu (full Z=%.2f GiB), slabs=%zu, slab_cols=%zu, "
                       "nb=%zu, rank_slab=%.2f GiB, dir='%s'\n",
                       N, full_gib, ooc_num_slabs, ooc_slab_cols, ooc_nb,
                       slab_gib, dir);
                fflush(stdout);
            }
        } else if (!use_dist) {
            Z_buf = (em_cplx_t *)malloc(N * N * sizeof(em_cplx_t));
            if (!Z_buf) rc = HOB_ERR_ALLOC;
            tgt.Z = Z_buf;
            tgt.distributed = 0;
        } else {
#ifdef EM_ENABLE_MPI
            hob_dist_choose_layout(N, mpi_rank, mpi_size, &dist_lay);
            size_t loc_elems = dist_lay.lld * dist_lay.loc_n;
            Z_buf = (em_cplx_t *)malloc(
                (loc_elems > 0 ? loc_elems : 1) * sizeof(em_cplx_t));
            if (!Z_buf) {
                rc = HOB_ERR_ALLOC;
            } else {
                rc = hob_dist_create(&dist_lay, cfg.verbose, &dist_ctx);
            }
            if (rc == HOB_OK) {
                quad_r_act = (uint8_t *)calloc(g->num_quads, sizeof(uint8_t));
                quad_c_act = (uint8_t *)calloc(g->num_quads, sizeof(uint8_t));
                if (!quad_r_act || !quad_c_act) {
                    rc = HOB_ERR_ALLOC;
                } else {
                    for (size_t q = 0; q < g->num_quads; ++q) {
                        const hob_patch_dof_t *pd = &b->patch_dofs[q];
                        for (int m = 0; m < pd->num_local; ++m) {
                            size_t gm = (size_t)pd->modes[m].global_idx;
                            if (((gm / dist_lay.mb) % (size_t)dist_lay.nprow) ==
                                (size_t)dist_lay.myrow) {
                                quad_r_act[q] = 1u;
                            }
                            if (((gm / dist_lay.nb) % (size_t)dist_lay.npcol) ==
                                (size_t)dist_lay.mycol) {
                                quad_c_act[q] = 1u;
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
    double t_io_total = 0.0;

    void *gpu_asm_v = NULL;
    int tier_gpu_ok[2] = {0, 0};
#ifdef EM_ENABLE_CUDA
    hob_cuda_asm_t *gpu_asm = NULL;
    if (rc == HOB_OK &&
        (cfg.backend == HOB_BACKEND_AUTO || cfg.backend == HOB_BACKEND_CUDA)) {
        size_t nq = g->num_quads;
        uint32_t *q_dof_off = (uint32_t *)malloc((nq + 1) * sizeof(uint32_t));
        size_t tot_modes = 0;
        int max_K = 0;
        for (size_t q = 0; q < nq; ++q) {
            if (q_dof_off) q_dof_off[q] = (uint32_t)tot_modes;
            int kl = b->patch_dofs[q].num_local;
            if (kl > max_K) max_K = kl;
            tot_modes += (size_t)kl;
        }
        if (q_dof_off) q_dof_off[nq] = (uint32_t)tot_modes;
        int32_t *q_gidx =
            (int32_t *)malloc((tot_modes > 0 ? tot_modes : 1) * sizeof(int32_t));
        if (q_dof_off && q_gidx && max_K > 0) {
            size_t pos = 0;
            for (size_t q = 0; q < nq; ++q) {
                const hob_patch_dof_t *pd = &b->patch_dofs[q];
                for (int m = 0; m < pd->num_local; ++m) {
                    q_gidx[pos++] = (int32_t)pd->modes[m].global_idx;
                }
            }
            hob_cuda_tier_desc_t ctiers[2];
            for (int t = 0; t < 2; ++t) {
                const hob_tier_table_t *src_t = &tiers[t + 1];
                ctiers[t].m_pts = src_t->m_pts;
                ctiers[t].pos = src_t->pos;
                ctiers[t].dof_off = src_t->dof_off;
                ctiers[t].Fx = src_t->Fx;
                ctiers[t].Fy = src_t->Fy;
                ctiers[t].Fz = src_t->Fz;
                ctiers[t].Div = src_t->Div;
            }
            int grc = hob_cuda_asm_create(N, nq, max_K, q_dof_off, q_gidx,
                                          ctiers, tier_gpu_ok, &gpu_asm);
            int local_ok = (grc == HOB_OK && gpu_asm != NULL) ? 1 : 0;
#ifdef EM_ENABLE_MPI
            if (use_dist) {
                int all_ok = 0;
                if (hob_dist_allreduce_min_int(local_ok, &all_ok) != HOB_OK) {
                    all_ok = 0;
                }
                int t0_min = 0, t1_min = 0;
                if (all_ok) {
                    hob_dist_allreduce_min_int(tier_gpu_ok[0], &t0_min);
                    hob_dist_allreduce_min_int(tier_gpu_ok[1], &t1_min);
                    tier_gpu_ok[0] = t0_min;
                    tier_gpu_ok[1] = t1_min;
                }
                if (!all_ok || (!tier_gpu_ok[0] && !tier_gpu_ok[1])) {
                    hob_cuda_asm_destroy(gpu_asm);
                    gpu_asm = NULL;
                    tier_gpu_ok[0] = tier_gpu_ok[1] = 0;
                }
            }
#else
            (void)local_ok;
#endif
        }
        free(q_dof_off);
        free(q_gidx);
        gpu_asm_v = (void *)gpu_asm;
        if (gpu_asm && use_dist && !use_ooc && Z_buf) {
            /* Direct-to-VRAM MPI in-core assembly needs no host Z_buf copy */
            free(Z_buf);
            Z_buf = NULL;
            tgt.Z = NULL;
        }
        if (gpu_asm && cfg.verbose && mpi_rank == 0) {
            printf("[em-hob] GPU matrix filling enabled (near=%s, far=%s, direct_vram=%s)\n",
                   tier_gpu_ok[0] ? "GPU" : "CPU",
                   tier_gpu_ok[1] ? "GPU" : "CPU",
                   use_dist ? "yes" : "strip");
            fflush(stdout);
        }
    }
#endif

    for (size_t fi = 0; fi < nf && rc == HOB_OK; ++fi) {
        double f = freqs_copy[fi];
        if (!(f > 0.0)) {
            rc = HOB_ERR_INVALID_ARG;
            break;
        }
        em_cplx_t *I_fi = I_all + fi * N;
        double dt_asm = 0.0, dt_slv = 0.0, dt_io = 0.0;

        if (use_ooc) {
            rc = solve_freq_out_of_core(
                g, b, src, &cfg, fi, f, tiers, &gl_self_o, &gl_self_d,
                ooc_nb, ooc_slab_cols, ooc_num_slabs,
                use_dist, mpi_rank, mpi_size, (void *)dist_ooc_ctx,
                gpu_asm_v, tier_gpu_ok,
                Z_buf, h_panel_buf, quad_r_act, quad_c_act,
                V_buf, I_fi, &used_backend, &dt_asm, &dt_slv, &dt_io);
            t_asm_total += dt_asm;
            t_slv_total += dt_slv;
            t_io_total += dt_io;
            if (rc != HOB_OK) break;
        } else {
            em_real_t omega = EM_R(2.0) * EM_PI * (em_real_t)f;
            tgt.c_a = cplx_make(EM_R(0.0), omega * EM_MU0);
            tgt.c_b = cplx_make(EM_R(0.0), -EM_R(1.0) / (omega * EM_EPS0));

#ifdef EM_ENABLE_MPI
            if (use_dist) hob_dist_barrier();
#endif
            double ta0 = hob_wall_time();
            int z_on_device = 0;
#ifdef EM_ENABLE_CUDA
            if (gpu_asm) {
                em_cplx_t *d_z_ext = NULL;
#ifdef EM_ENABLE_MPI
                if (use_dist) {
                    d_z_ext = hob_dist_device_z(dist_ctx);
                    z_on_device = 1;
                }
#endif
                rc = assemble_hob_system_gpu(g, b, src, &cfg, f, tiers,
                                             &gl_self_o, &gl_self_d,
                                             quad_r_act, quad_c_act, &tgt,
                                             V_buf, gpu_asm, tier_gpu_ok,
                                             d_z_ext);
            } else
#endif
            {
                rc = assemble_hob_system(g, b, src, &cfg, f, tiers, &gl_self_o,
                                         &gl_self_d, quad_r_act, quad_c_act, &tgt,
                                         V_buf);
            }
#ifdef EM_ENABLE_MPI
            if (use_dist) hob_dist_barrier();
#endif
            dt_asm = hob_wall_time() - ta0;
            t_asm_total += dt_asm;
            if (rc != HOB_OK) break;

            double ts0 = hob_wall_time();
            if (!use_dist) {
                memcpy(I_fi, V_buf, N * sizeof(em_cplx_t));
                rc = local_cplx_solve(cfg.backend, N, Z_buf, I_fi, &used_backend);
            } else {
#ifdef EM_ENABLE_MPI
                if (z_on_device) {
                    rc = hob_dist_solve_device(dist_ctx, V_buf, I_fi);
                } else {
                    rc = hob_dist_solve(dist_ctx, Z_buf, V_buf, I_fi);
                }
                used_backend = hob_dist_backend_name(dist_ctx);
#else
                (void)z_on_device;
#endif
            }
            dt_slv = hob_wall_time() - ts0;
            t_slv_total += dt_slv;
            if (rc != HOB_OK) break;
        }

        if (cfg.verbose && mpi_rank == 0) {
            double max_i = 0.0;
            for (size_t n = 0; n < N; ++n) {
                double mag = (double)cplx_abs(I_fi[n]);
                if (mag > max_i) max_i = mag;
            }
            if (use_ooc) {
                printf("[em-hob] freq %zu/%zu: f=%.4f MHz | assemble=%.2fs, "
                       "solve=%.2fs (ooc_io=%.2fs), max|I|=%.4e\n",
                       fi + 1, nf, f * 1e-6, dt_asm, dt_slv, dt_io, max_i);
            } else {
                printf("[em-hob] freq %zu/%zu: f=%.4f MHz | assemble=%.2fs, "
                       "solve=%.2fs, max|I|=%.4e\n",
                       fi + 1, nf, f * 1e-6, dt_asm, dt_slv, max_i);
            }
            fflush(stdout);
        }
    }

    double t_wall = hob_wall_time() - t_start_all;

#ifdef EM_ENABLE_CUDA
    hob_cuda_asm_destroy(gpu_asm);
#endif
    free(Z_buf);
    free(h_panel_buf);
    free(quad_r_act);
    free(quad_c_act);
    free(V_buf);
    for (int k = 0; k < 3; ++k) free_tier_table(&tiers[k]);
    hob_gl1d_free(&gl_self_o);
    hob_gl1d_free(&gl_self_d);
#ifdef EM_ENABLE_MPI
    hob_dist_destroy(dist_ctx);
    hob_dist_ooc_destroy(dist_ooc_ctx);
#endif

    if (rc != HOB_OK) {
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
    sol->storage_used = use_ooc ? "out_of_core" : "in_core";
    sol->ooc_num_slabs = ooc_num_slabs;
    sol->ooc_slab_cols = ooc_slab_cols;
    sol->time_assemble = t_asm_total;
    sol->time_solve = t_slv_total;
    sol->time_ooc_io = t_io_total;
    sol->time_total = t_wall;

    if (cfg.verbose && mpi_rank == 0) {
        printf("[em-hob] DONE: quads=%zu, order=%d, N=%zu (edge=%zu, int=%zu), "
               "freqs=%zu, precision=%s, storage=%s, backend=%s",
               g->num_quads, b->max_order, N, b->num_edge_basis,
               b->num_interior_basis, nf, sol->precision_used,
               sol->storage_used, sol->backend_used);
        if (use_dist) printf(" (ranks=%d)", mpi_size);
        if (use_ooc) printf(" (slabs=%zu, B=%zu)", ooc_num_slabs, ooc_slab_cols);
        printf("\n");
        if (use_ooc) {
            printf("[em-hob] total timing (s): assemble=%.3f, solve=%.3f "
                   "(ooc_io=%.3f), wall=%.3f\n",
                   t_asm_total, t_slv_total, t_io_total, t_wall);
        } else {
            printf("[em-hob] total timing (s): assemble=%.3f, solve=%.3f, "
                   "wall=%.3f\n",
                   t_asm_total, t_slv_total, t_wall);
        }
        fflush(stdout);
    }

    return HOB_OK;
}

int hob_eval_centroid_currents(const hob_geom_t *g, const hob_basis_set_t *b,
                               const hob_solution_t *sol, size_t freq_idx,
                               em_cplx_t *out_J_xyz) {
    if (!g || !b || !sol || !sol->I_sol || !out_J_xyz ||
        freq_idx >= sol->num_freqs) {
        return HOB_ERR_INVALID_ARG;
    }
    int max_ord = b->max_order;
    em_real_t f0[HOB_MAX_ORDER + 2], df0[HOB_MAX_ORDER + 2], P0[HOB_MAX_ORDER + 2];
    hob_eval_mod_legendre(max_ord, EM_R(0.0), f0, df0);
    hob_eval_legendre_norm(max_ord, EM_R(0.0), P0);

    const em_cplx_t *I_fi = sol->I_sol + freq_idx * sol->num_basis;
    for (size_t q = 0; q < g->num_quads; ++q) {
        const hob_quad_patch_t *qp = &g->quads[q];
        const hob_patch_dof_t *pd = &b->patch_dofs[q];
        vec3_t ap = hob_patch_ap(qp, EM_R(0.0));
        vec3_t as = hob_patch_as(qp, EM_R(0.0));
        em_real_t inv_J = EM_R(1.0) / vec3_norm(vec3_cross(ap, as));

        em_cplx_t jx = cplx_zero(), jy = cplx_zero(), jz = cplx_zero();
        for (int m = 0; m < pd->num_local; ++m) {
            const hob_local_mode_t *lm = &pd->modes[m];
            em_cplx_t w = I_fi[lm->global_idx];
            em_real_t sc = (em_real_t)lm->sign * inv_J *
                           f0[lm->i_long] * P0[lm->j_trans];
            vec3_t a = (lm->dir == 0) ? ap : as;
            jx.re += w.re * a.x * sc; jx.im += w.im * a.x * sc;
            jy.re += w.re * a.y * sc; jy.im += w.im * a.y * sc;
            jz.re += w.re * a.z * sc; jz.im += w.im * a.z * sc;
        }
        out_J_xyz[3 * q + 0] = jx;
        out_J_xyz[3 * q + 1] = jy;
        out_J_xyz[3 * q + 2] = jz;
    }
    return HOB_OK;
}

void hob_solution_free(hob_solution_t *sol) {
    if (!sol) return;
    free(sol->freqs_hz);
    free(sol->I_sol);
    memset(sol, 0, sizeof(*sol));
}
