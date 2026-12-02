#include "hob_solver.h"
#include "hob_dist_solver.h"
#include "hob_quad.h"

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
#define HOB_LAPACK_GETRF cgetrf_
#define HOB_LAPACK_GETRS cgetrs_
#else
extern void zgetrf_(const int *m, const int *n, em_cplx_t *a, const int *lda,
                    int *ipiv, int *info);
extern void zgetrs_(const char *trans, const int *n, const int *nrhs,
                    const em_cplx_t *a, const int *lda, const int *ipiv,
                    em_cplx_t *b, const int *ldb, int *info);
#define HOB_LAPACK_GETRF zgetrf_
#define HOB_LAPACK_GETRS zgetrs_
#endif
#endif

static double hob_wall_time(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

void hob_config_default(hob_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->near_ratio = EM_R(2.5);
    cfg->backend = HOB_BACKEND_AUTO;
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
    em_cplx_t c_a; /* +j * omega * mu0 */
    em_cplx_t c_b; /* -j / (omega * eps0) */
} hob_mat_target_t;

static inline void hob_target_add(const hob_mat_target_t *t, size_t m, size_t n,
                                  em_cplx_t dz) {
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
        tgt->distributed ? (tgt->lld * tgt->loc_n) : (tgt->N * tgt->N);
    if (loc_elems > 0) {
        memset(tgt->Z, 0, loc_elems * sizeof(em_cplx_t));
    }
    memset(V_out, 0, N * sizeof(em_cplx_t));

    em_real_t omega = EM_R(2.0) * EM_PI * (em_real_t)freq_hz;
    em_real_t k = omega / EM_C0;
    em_real_t inv_4pi = EM_R(1.0) / (EM_R(4.0) * EM_PI);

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
        if (tgt->distributed && (!quad_r_act[p] || !quad_c_act[p])) continue;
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
            if (tgt->distributed && !quad_r_act[p] && !quad_c_act[p]) continue;

            vec3_t cp = g->quads[p].centroid;
            em_real_t hp = g->quads[p].h_max;

            for (size_t q = p + 1; q < nq; ++q) {
                const hob_patch_dof_t *dq = &b->patch_dofs[q];
                int KQ = dq->num_local;
                if (KQ == 0) continue;

                if (tgt->distributed) {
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
    uint8_t *quad_r_act = NULL;
    uint8_t *quad_c_act = NULL;

    double t_start_all = hob_wall_time();

    if (rc == HOB_OK) {
        memcpy(freqs_copy, cfg.freqs_hz, nf * sizeof(double));
        if (!use_dist) {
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

    for (size_t fi = 0; fi < nf && rc == HOB_OK; ++fi) {
        double f = freqs_copy[fi];
        if (!(f > 0.0)) {
            rc = HOB_ERR_INVALID_ARG;
            break;
        }
        em_real_t omega = EM_R(2.0) * EM_PI * (em_real_t)f;
        tgt.c_a = cplx_make(EM_R(0.0), omega * EM_MU0);
        tgt.c_b = cplx_make(EM_R(0.0), -EM_R(1.0) / (omega * EM_EPS0));

#ifdef EM_ENABLE_MPI
        if (use_dist) hob_dist_barrier();
#endif
        double ta0 = hob_wall_time();
        rc = assemble_hob_system(g, b, src, &cfg, f, tiers, &gl_self_o,
                                 &gl_self_d, quad_r_act, quad_c_act, &tgt,
                                 V_buf);
#ifdef EM_ENABLE_MPI
        if (use_dist) hob_dist_barrier();
#endif
        double dt_asm = hob_wall_time() - ta0;
        t_asm_total += dt_asm;
        if (rc != HOB_OK) break;

        em_cplx_t *I_fi = I_all + fi * N;
        double ts0 = hob_wall_time();
        if (!use_dist) {
            memcpy(I_fi, V_buf, N * sizeof(em_cplx_t));
            rc = local_cplx_solve(cfg.backend, N, Z_buf, I_fi, &used_backend);
        } else {
#ifdef EM_ENABLE_MPI
            rc = hob_dist_solve(dist_ctx, Z_buf, V_buf, I_fi);
            used_backend = hob_dist_backend_name(dist_ctx);
#endif
        }
        double dt_slv = hob_wall_time() - ts0;
        t_slv_total += dt_slv;
        if (rc != HOB_OK) break;

        if (cfg.verbose && mpi_rank == 0) {
            double max_i = 0.0;
            for (size_t n = 0; n < N; ++n) {
                double mag = (double)cplx_abs(I_fi[n]);
                if (mag > max_i) max_i = mag;
            }
            printf("[em-hob] freq %zu/%zu: f=%.4f MHz | assemble=%.2fs, "
                   "solve=%.2fs, max|I|=%.4e\n",
                   fi + 1, nf, f * 1e-6, dt_asm, dt_slv, max_i);
            fflush(stdout);
        }
    }

    double t_wall = hob_wall_time() - t_start_all;

    free(Z_buf);
    free(quad_r_act);
    free(quad_c_act);
    free(V_buf);
    for (int k = 0; k < 3; ++k) free_tier_table(&tiers[k]);
    hob_gl1d_free(&gl_self_o);
    hob_gl1d_free(&gl_self_d);
#ifdef EM_ENABLE_MPI
    hob_dist_destroy(dist_ctx);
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
    sol->time_assemble = t_asm_total;
    sol->time_solve = t_slv_total;
    sol->time_total = t_wall;

    if (cfg.verbose && mpi_rank == 0) {
        printf("[em-hob] DONE: quads=%zu, order=%d, N=%zu (edge=%zu, int=%zu), "
               "freqs=%zu, precision=%s, backend=%s",
               g->num_quads, b->max_order, N, b->num_edge_basis,
               b->num_interior_basis, nf, sol->precision_used,
               sol->backend_used);
        if (use_dist) printf(" (ranks=%d)", mpi_size);
        printf("\n");
        printf("[em-hob] total timing (s): assemble=%.3f, solve=%.3f, wall=%.3f\n",
               t_asm_total, t_slv_total, t_wall);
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
