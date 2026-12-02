#include "basis.h"
#include "excitation.h"
#include "geom.h"
#include "io_weights.h"
#include "laguerre.h"
#include "mod_solver.h"
#include "quadrature.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if EM_USE_FLOAT
#define TOL_SYM    1.0e-5
#define TOL_FUSED  5.0e-4
#define TOL_SWAP   5.0e-4
#else
#define TOL_SYM    1.0e-13
#define TOL_FUSED  1.0e-12
#define TOL_SWAP   1.0e-12
#endif

/*
 * Build a small mixed geometry containing ALL 3 basis types at once:
 *   - 2x2 PEC square plate (8 triangles -> 8 RWG bases)
 *   - 2-segment monopole attached to center vertex (0,0,0) (1 JUNCTION + 1 WIRE)
 *   - 2-segment detached wire nearby (1 WIRE)
 * Total: 8 RWG + 2 WIRE + 1 JUNCTION = 11 bases, exercising all 6 interaction blocks!
 */
static void make_mixed_geom(em_geom_t *g) {
    assert(em_geom_make_monopole_on_plate(EM_R(0.6), 2, 2, EM_R(0.3), 2,
                                          EM_R(2e-3), g) == EM_OK);
    int w0 = em_geom_add_vertex(g, vec3_make(EM_R(0.5), EM_R(0.0), EM_R(0.05)));
    int w1 = em_geom_add_vertex(g, vec3_make(EM_R(0.5), EM_R(0.0), EM_R(0.20)));
    int w2 = em_geom_add_vertex(g, vec3_make(EM_R(0.5), EM_R(0.0), EM_R(0.35)));
    em_geom_add_wire_seg(g, w0, w1, EM_R(2e-3));
    em_geom_add_wire_seg(g, w1, w2, EM_R(2e-3));
    assert(em_geom_finalize(g, EM_R(1e-6)) == EM_OK);
}

/*
 * Completely independent textbook Eq. (3.18) basis-pair reference solver:
 * Explicitly computes A_{mnij} and B_{mnij} for every lag k = 1..I using
 * uniform quadrature matching the solver, then marches directly via Eq. (3.18).
 */
typedef struct {
    int n_pts;
    vec3_t *pos;
    vec3_t *f_w;      /* f_n(r) * dOmega_weight */
    em_real_t *div_w; /* (div f_n(r)) * dOmega_weight */
    em_real_t reg2;   /* wire radius^2 if wire/junction-self, else 0 */
    int is_wire;
} basis_samples_t;

static void build_basis_samples(const em_geom_t *g, const em_basis_set_t *b,
                                const em_mod_config_t *cfg,
                                basis_samples_t *out) {
    em_tri_quad_t tq;
    em_line_quad_t lq, dq;
    assert(em_tri_quad_create(cfg->quad_tri_near, &tq) == EM_OK);
    assert(em_line_quad_create(cfg->quad_wire_near, &lq) == EM_OK);
    assert(em_line_quad_create(cfg->quad_junc_duffy, &dq) == EM_OK);

    for (size_t n = 0; n < b->num_total; ++n) {
        em_basis_type_t bt = em_basis_type(b, n);
        memset(&out[n], 0, sizeof(out[n]));
        if (bt == EM_BASIS_RWG) {
            const em_rwg_basis_t *rb = &b->rwg[n];
            int npts = 2 * tq.n;
            out[n].n_pts = npts;
            out[n].pos = (vec3_t *)malloc((size_t)npts * sizeof(vec3_t));
            out[n].f_w = (vec3_t *)malloc((size_t)npts * sizeof(vec3_t));
            out[n].div_w = (em_real_t *)malloc((size_t)npts * sizeof(em_real_t));
            int tris[2] = {rb->tri_plus, rb->tri_minus};
            int8_t signs[2] = {+1, -1};
            em_real_t divs[2] = {rb->div_plus, rb->div_minus};
            int idx = 0;
            for (int side = 0; side < 2; ++side) {
                int t = tris[side];
                vec3_t v0 = g->verts[g->tris[t][0]];
                vec3_t v1 = g->verts[g->tris[t][1]];
                vec3_t v2 = g->verts[g->tris[t][2]];
                em_real_t area = g->tri_areas[t];
                for (int q = 0; q < tq.n; ++q) {
                    vec3_t p = em_tri_bary_point(v0, v1, v2, tq.l0[q], tq.l1[q],
                                                 tq.l2[q]);
                    em_real_t aw = area * tq.w[q];
                    out[n].pos[idx] = p;
                    out[n].f_w[idx] =
                        vec3_scale(em_rwg_eval(g, rb, signs[side], p), aw);
                    out[n].div_w[idx] = divs[side] * aw;
                    ++idx;
                }
            }
        } else if (bt == EM_BASIS_WIRE) {
            const em_wire_basis_t *wb = &b->wire[n - b->num_rwg];
            int npts = 2 * lq.n;
            out[n].n_pts = npts;
            out[n].is_wire = 1;
            out[n].reg2 = wb->radius * wb->radius;
            out[n].pos = (vec3_t *)malloc((size_t)npts * sizeof(vec3_t));
            out[n].f_w = (vec3_t *)malloc((size_t)npts * sizeof(vec3_t));
            out[n].div_w = (em_real_t *)malloc((size_t)npts * sizeof(em_real_t));
            int segs[2] = {wb->seg_plus, wb->seg_minus};
            int8_t signs[2] = {+1, -1};
            int idx = 0;
            for (int side = 0; side < 2; ++side) {
                int s = segs[side];
                vec3_t r0 = g->verts[g->segs[s].v[0]];
                vec3_t dr = vec3_sub(g->verts[g->segs[s].v[1]], r0);
                em_real_t L = g->segs[s].length;
                em_real_t dv = em_seg_basis_div(b, (int)n, signs[side]);
                for (int q = 0; q < lq.n; ++q) {
                    vec3_t p = vec3_axpy(lq.x[q], dr, r0);
                    em_real_t lw = L * lq.w[q];
                    out[n].pos[idx] = p;
                    out[n].f_w[idx] = vec3_scale(
                        em_seg_basis_eval(g, b, (int)n, signs[side], p), lw);
                    out[n].div_w[idx] = dv * lw;
                    ++idx;
                }
            }
        } else {
            const em_junc_basis_t *jb = &b->junc[n - b->num_rwg - b->num_wire];
            int npts = lq.n + jb->num_tris * dq.n * dq.n;
            out[n].n_pts = npts;
            out[n].is_wire = 1;
            out[n].reg2 = jb->wire_radius * jb->wire_radius;
            out[n].pos = (vec3_t *)malloc((size_t)npts * sizeof(vec3_t));
            out[n].f_w = (vec3_t *)malloc((size_t)npts * sizeof(vec3_t));
            out[n].div_w = (em_real_t *)malloc((size_t)npts * sizeof(em_real_t));
            int idx = 0;
            /* Wire half-segment */
            int s = jb->seg_idx;
            vec3_t r0 = g->verts[g->segs[s].v[0]];
            vec3_t dr = vec3_sub(g->verts[g->segs[s].v[1]], r0);
            em_real_t L = g->segs[s].length;
            for (int q = 0; q < lq.n; ++q) {
                vec3_t p = vec3_axpy(lq.x[q], dr, r0);
                em_real_t lw = L * lq.w[q];
                out[n].pos[idx] = p;
                out[n].f_w[idx] =
                    vec3_scale(em_seg_basis_eval(g, b, (int)n, -1, p), lw);
                out[n].div_w[idx] = jb->wire_div * lw;
                ++idx;
            }
            /* Surface ring (graded radial Duffy: s = u^2, ds = 2*u*du) */
            vec3_t vj = jb->junc_pos;
            for (int kt = 0; kt < jb->num_tris; ++kt) {
                const em_junc_tri_t *jt = &jb->tris[kt];
                vec3_t d1 = vec3_sub(g->verts[jt->v_opp[0]], vj);
                vec3_t d2 = vec3_sub(g->verts[jt->v_opp[1]], vj);
                em_real_t cv = EM_R(-2.0) * jt->area / jb->theta_sum;
                em_real_t cd = EM_R(4.0) * jt->area / jb->theta_sum;
                for (int it = 0; it < dq.n; ++it) {
                    vec3_t qv = vec3_add(vec3_scale(d1, EM_R(1.0) - dq.x[it]),
                                         vec3_scale(d2, dq.x[it]));
                    em_real_t inv_q2 = EM_R(1.0) / vec3_norm2(qv);
                    for (int is = 0; is < dq.n; ++is) {
                        em_real_t u = dq.x[is];
                        em_real_t sv = u * u;
                        em_real_t w2 = EM_R(2.0) * u * dq.w[is] * dq.w[it];
                        out[n].pos[idx] = vec3_axpy(sv, qv, vj);
                        out[n].f_w[idx] = vec3_scale(
                            qv, w2 * cv * (EM_R(1.0) - sv * sv) * inv_q2);
                        out[n].div_w[idx] = w2 * cd * sv * inv_q2;
                        ++idx;
                    }
                }
            }
        }
    }

    em_tri_quad_free(&tq);
    em_line_quad_free(&lq);
    em_line_quad_free(&dq);
}

static void solve_naive_eq318(const em_geom_t *g, const em_basis_set_t *b,
                              const em_source_t *src, const em_mod_config_t *cfg,
                              em_real_t s, em_real_t *u_out) {
    size_t N = b->num_total;
    int I = cfg->max_degree;
    size_t deg_count = (size_t)(I + 1);
    em_real_t c_a = EM_R(0.25) * (s * EM_MU0) * s;
    em_real_t c_b = EM_R(1.0) / EM_EPS0;

    em_real_t *alpha = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    em_real_t *beta = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    em_real_t *Z = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    em_real_t *Omega = (em_real_t *)malloc(deg_count * N * sizeof(em_real_t));
    assert(alpha && beta && Z && Omega);

    assert(em_mod_assemble_matrices(g, b, cfg, s, alpha, beta, Z) == EM_OK);
    assert(em_excitation_assemble_omega(g, b, src, s, I, cfg->quad_tri_mid,
                                        cfg->quad_wire_near, Omega) == EM_OK);

    em_linsolver_t *ls = NULL;
    assert(em_linsolver_create(EM_LS_BACKEND_CPU, N, EM_LS_SYMMETRIC_PD, &ls) ==
           EM_LS_OK);
    assert(em_linsolver_factorize(ls, Z) == EM_LS_OK);

    basis_samples_t *bsamp =
        (basis_samples_t *)calloc(N, sizeof(basis_samples_t));
    build_basis_samples(g, b, cfg, bsamp);

    /* Precompute A_lag[k * N * N + n * N + m] and B_lag for k = 1..I */
    em_real_t *A_lag = (em_real_t *)calloc((size_t)I * N * N, sizeof(em_real_t));
    em_real_t *B_lag = (em_real_t *)calloc((size_t)I * N * N, sizeof(em_real_t));
    em_real_t *Gbuf = (em_real_t *)malloc((size_t)I * sizeof(em_real_t));
    assert(A_lag && B_lag && Gbuf);

    for (size_t m = 0; m < N; ++m) {
        for (size_t n = 0; n < N; ++n) {
            em_basis_type_t tm = em_basis_type(b, m);
            em_basis_type_t tn = em_basis_type(b, n);
            int n_wire_m = (tm == EM_BASIS_JUNCTION)
                               ? cfg->quad_wire_near
                               : (tm == EM_BASIS_WIRE ? bsamp[m].n_pts : 0);
            int n_wire_n = (tn == EM_BASIS_JUNCTION)
                               ? cfg->quad_wire_near
                               : (tn == EM_BASIS_WIRE ? bsamp[n].n_pts : 0);

            for (int a = 0; a < bsamp[m].n_pts; ++a) {
                int a_is_wire = (a < n_wire_m);
                int a_is_jsurf = (tm == EM_BASIS_JUNCTION && !a_is_wire);
                for (int bp = 0; bp < bsamp[n].n_pts; ++bp) {
                    int b_is_wire = (bp < n_wire_n);
                    int b_is_jsurf = (tn == EM_BASIS_JUNCTION && !b_is_wire);
                    em_real_t reg2 = EM_R(0.0);
                    if (a_is_wire && b_is_wire) {
                        reg2 = EM_R(0.5) * (bsamp[m].reg2 + bsamp[n].reg2);
                    } else if (a_is_wire) {
                        reg2 = bsamp[m].reg2;
                    } else if (b_is_wire) {
                        reg2 = bsamp[n].reg2;
                    } else if (a_is_jsurf && b_is_jsurf) {
                        reg2 = EM_R(0.5) * (bsamp[m].reg2 + bsamp[n].reg2);
                    }
                    em_real_t R = EM_SQRT(
                        vec3_dist2(bsamp[m].pos[a], bsamp[n].pos[bp]) + reg2);
                    em_laguerre_greens_all(R, s, I, Gbuf);
                    em_real_t fd = vec3_dot(bsamp[m].f_w[a], bsamp[n].f_w[bp]);
                    em_real_t dd = bsamp[m].div_w[a] * bsamp[n].div_w[bp];
                    for (int k = 1; k <= I; ++k) {
                        size_t off = (size_t)(k - 1) * N * N + n * N + m;
                        A_lag[off] += Gbuf[k - 1] * fd;
                        B_lag[off] += Gbuf[k - 1] * dd;
                    }
                }
            }
        }
    }

    em_real_t *gamma = (em_real_t *)malloc(N * sizeof(em_real_t));
    memset(u_out, 0, deg_count * N * sizeof(em_real_t));
    for (int i = 0; i <= I; ++i) {
        memcpy(gamma, Omega + (size_t)i * N, N * sizeof(em_real_t));
        for (size_t m = 0; m < N; ++m) {
            em_real_t sum_k = EM_R(0.0), sum_h = EM_R(0.0);
            for (size_t n = 0; n < N; ++n) {
                em_real_t um1 =
                    (i >= 1) ? u_out[(size_t)(i - 1) * N + n] : EM_R(0.0);
                em_real_t um2 =
                    (i >= 2) ? u_out[(size_t)(i - 2) * N + n] : EM_R(0.0);
                sum_k += (um2 + EM_R(2.0) * um1) * alpha[n * N + m];
                sum_h += (um2 - EM_R(2.0) * um1) * beta[n * N + m];
                for (int j = 0; j < i; ++j) {
                    em_real_t uj = u_out[(size_t)j * N + n];
                    em_real_t ujm1 =
                        (j >= 1) ? u_out[(size_t)(j - 1) * N + n] : EM_R(0.0);
                    em_real_t ujm2 =
                        (j >= 2) ? u_out[(size_t)(j - 2) * N + n] : EM_R(0.0);
                    em_real_t enj = ujm2 + EM_R(2.0) * ujm1 + uj;
                    em_real_t dnj = ujm2 - EM_R(2.0) * ujm1 + uj;
                    int k = i - j;
                    size_t off = (size_t)(k - 1) * N * N + n * N + m;
                    sum_k += enj * A_lag[off];
                    sum_h += dnj * B_lag[off];
                }
            }
            gamma[m] -= c_a * sum_k + c_b * sum_h;
        }
        assert(em_linsolver_solve(ls, gamma, u_out + (size_t)i * N) == EM_LS_OK);
    }

    for (size_t n = 0; n < N; ++n) {
        free(bsamp[n].pos);
        free(bsamp[n].f_w);
        free(bsamp[n].div_w);
    }
    free(bsamp);
    free(A_lag);
    free(B_lag);
    free(Gbuf);
    free(gamma);
    em_linsolver_destroy(ls);
    free(alpha);
    free(beta);
    free(Z);
    free(Omega);
}

static double rel_l2_err(size_t n, const em_real_t *a, const em_real_t *b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

int main(void) {
    printf("Running test_solver (precision=%s, linsolve=%s)...\n",
           EM_REAL_NAME, em_ls_precision_name());
    assert(strcmp(EM_REAL_NAME, em_ls_precision_name()) == 0);

    em_geom_t g;
    make_mixed_geom(&g);
    em_basis_set_t b;
    assert(em_basis_build(&g, &b) == EM_OK);
    assert(b.num_rwg == 8 && b.num_wire == 2 && b.num_junc == 1);

    /* Use uniform quadrature across tiers so fused vs naive Eq. (3.18) match exactly */
    em_mod_config_t cfg;
    em_mod_config_default(&cfg);
    cfg.s = EM_R(8.0e8);
    cfg.max_degree = 18;
    cfg.quad_tri_near = 7;
    cfg.quad_tri_mid = 7;
    cfg.quad_tri_far = 7;
    cfg.quad_wire_near = 6;
    cfg.quad_wire_far = 6;
    cfg.quad_junc_duffy = 6;
    cfg.near_ratio = EM_R(100.0);
    cfg.mid_ratio = EM_R(200.0);

    /* 1. Verify exact symmetry of alpha, beta, Z on mixed RWG+wire+junction mesh */
    size_t N = b.num_total;
    em_real_t *alpha = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    em_real_t *beta = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    em_real_t *Z = (em_real_t *)malloc(N * N * sizeof(em_real_t));
    assert(em_mod_assemble_matrices(&g, &b, &cfg, cfg.s, alpha, beta, Z) ==
           EM_OK);
    for (size_t i = 0; i < N; ++i) {
        assert(Z[i * N + i] > EM_R(0.0));
        for (size_t j = i + 1; j < N; ++j) {
            double ea = fabs((double)alpha[j * N + i] - (double)alpha[i * N + j]);
            double eb = fabs((double)beta[j * N + i] - (double)beta[i * N + j]);
            double ez = fabs((double)Z[j * N + i] - (double)Z[i * N + j]);
            assert(ea <= TOL_SYM * (fabs((double)alpha[j * N + i]) + 1.0));
            assert(eb <= TOL_SYM * (fabs((double)beta[j * N + i]) + 1.0));
            assert(ez <= TOL_SYM * (fabs((double)Z[j * N + i]) + 1.0));
        }
    }
    free(alpha); free(beta); free(Z);
    printf("  [PASS] Mixed RWG+wire+junction matrix symmetry (N=%zu)\n", N);

    /* 2. Fused element-pair solver vs textbook naive Eq. (3.18): Plane wave */
    em_waveform_t wave;
    em_waveform_init_gaussian(&wave, EM_R(1.0), EM_R(10e-9), EM_R(1.5e-9));
    em_source_t src_pw;
    em_source_init_plane_wave(
        &src_pw, vec3_make(EM_R(0.3), EM_R(-0.2), EM_R(-1.0)),
        vec3_make(EM_R(1.0), EM_R(0.5), EM_R(0.2)), vec3_zero(), &wave);

    em_mod_solution_t sol_fused;
    assert(em_mod_solve(&g, &b, &src_pw, &cfg, &sol_fused) == EM_OK);
    assert(strcmp(sol_fused.precision_used, EM_REAL_NAME) == 0);

    size_t total_u = (size_t)(cfg.max_degree + 1) * N;
    em_real_t *u_naive = (em_real_t *)malloc(total_u * sizeof(em_real_t));
    solve_naive_eq318(&g, &b, &src_pw, &cfg, cfg.s, u_naive);

    double err_pw = rel_l2_err(total_u, sol_fused.u, u_naive);
    printf("  [PASS] Plane wave fused vs naive Eq. (3.18): rel_L2 = %.3e\n",
           err_pw);
    assert(err_pw < TOL_FUSED);

    /* 3. Fused vs naive Eq. (3.18): Wire-junction delta-gap voltage source */
    int junc_idx = (int)(b.num_rwg + b.num_wire);
    em_wire_port_t port = {junc_idx, EM_R(1.0)};
    em_source_t src_wire;
    assert(em_source_init_wire_voltage(&src_wire, &port, 1, &wave) == EM_OK);

    em_mod_solution_t sol_wire;
    assert(em_mod_solve(&g, &b, &src_wire, &cfg, &sol_wire) == EM_OK);
    solve_naive_eq318(&g, &b, &src_wire, &cfg, cfg.s, u_naive);

    double err_w = rel_l2_err(total_u, sol_wire.u, u_naive);
    printf("  [PASS] Wire-junction voltage fused vs naive Eq. (3.18): rel_L2 = %.3e\n",
           err_w);
    assert(err_w < TOL_FUSED);

    /* 4. Backend swap (CPU vs LAPACK) & OpenMP thread invariance (1 vs 4) */
    em_mod_config_t cfg_cpu = cfg;
    cfg_cpu.backend = EM_LS_BACKEND_CPU;
    cfg_cpu.num_threads = 1;
    em_mod_solution_t sol_cpu;
    assert(em_mod_solve(&g, &b, &src_wire, &cfg_cpu, &sol_cpu) == EM_OK);
    assert(rel_l2_err(total_u, sol_wire.u, sol_cpu.u) < TOL_SWAP);

    em_mod_config_t cfg_mt = cfg;
    cfg_mt.num_threads = 4;
    em_mod_solution_t sol_mt;
    assert(em_mod_solve(&g, &b, &src_wire, &cfg_mt, &sol_mt) == EM_OK);
    assert(rel_l2_err(total_u, sol_mt.u, sol_cpu.u) < TOL_SWAP);
    printf("  [PASS] Backend swap (%s vs %s) & OpenMP thread invariance\n",
           sol_wire.backend_used, sol_cpu.backend_used);

    /* 5. Weight output CSV / binary / time-domain export & binary header check */
    const char *csv_p = "/tmp/em_mod_w.csv";
    const char *bin_p = "/tmp/em_mod_w.bin";
    const char *tim_p = "/tmp/em_mod_t.csv";
    assert(em_io_write_laguerre_weights_csv(&b, &sol_wire, csv_p) == EM_OK);
    assert(em_io_write_laguerre_weights_bin(&b, &sol_wire, bin_p) == EM_OK);
    assert(em_io_write_time_weights_csv(&sol_wire, EM_R(0.0), EM_R(25e-9), 51,
                                        tim_p) == EM_OK);
    {
        FILE *fp = fopen(bin_p, "rb");
        assert(fp != NULL);
        char magic[4];
        uint32_t ver = 0, real_bytes = 0, reserved = 99;
        assert(fread(magic, 1, 4, fp) == 4);
        assert(memcmp(magic, "EMMD", 4) == 0);
        assert(fread(&ver, sizeof(uint32_t), 1, fp) == 1 && ver == 1);
        assert(fread(&real_bytes, sizeof(uint32_t), 1, fp) == 1 &&
               real_bytes == (uint32_t)sizeof(em_real_t));
        assert(fread(&reserved, sizeof(uint32_t), 1, fp) == 1 && reserved == 0);
        fclose(fp);
    }
    remove(csv_p);
    remove(bin_p);
    remove(tim_p);
    printf("  [PASS] Basis-weight CSV/binary (real_bytes=%zu)/time-domain export\n",
           sizeof(em_real_t));

    /* 7. Out-of-Core (OOC) disk-backed left-looking slab LU + disk alpha/beta matvec
     *    on BOTH mixed RWG+Wire+Junction (N=11) AND pure-RWG 6x6 plate (N=96) */
    {
        char ooc_dir[128];
        snprintf(ooc_dir, sizeof(ooc_dir), "/tmp/em_mod_ooc_test_%ld",
                 (long)getpid());
        size_t mix_widths[] = {3, 5};
        em_ls_backend_t backends[] = {EM_LS_BACKEND_AUTO, EM_LS_BACKEND_CPU};
        for (size_t bi = 0; bi < 2; ++bi) {
            for (size_t si = 0; si < 2; ++si) {
                em_mod_config_t ocfg = cfg;
                ocfg.storage = EM_MOD_STORAGE_OUT_OF_CORE;
                ocfg.backend = backends[bi];
                ocfg.ooc_dir = ooc_dir;
                ocfg.ooc_slab_cols = mix_widths[si];
                ocfg.ooc_keep_files = 0;

                em_mod_solution_t sol_ooc;
                assert(em_mod_solve(&g, &b, &src_pw, &ocfg, &sol_ooc) == EM_OK);
                assert(strcmp(sol_ooc.storage_used, "out_of_core") == 0);
                size_t exp_slabs =
                    (b.num_total + mix_widths[si] - 1) / mix_widths[si];
                assert(sol_ooc.ooc_num_slabs == exp_slabs);

                double err2 = 0.0, ref2 = 0.0;
                size_t tot = (size_t)(ocfg.max_degree + 1) * b.num_total;
                for (size_t k = 0; k < tot; ++k) {
                    double d = (double)sol_ooc.u[k] - (double)sol_fused.u[k];
                    err2 += d * d;
                    ref2 += (double)sol_fused.u[k] * (double)sol_fused.u[k];
                }
                double rel = (ref2 > 0.0) ? sqrt(err2 / ref2) : sqrt(err2);
                assert(rel < TOL_FUSED);

                char fpath[256];
                snprintf(fpath, sizeof(fpath), "%s/mod_lu_s0_r0.bin", ooc_dir);
                assert(access(fpath, F_OK) != 0);
                snprintf(fpath, sizeof(fpath), "%s/mod_alpha_s0_r0.bin", ooc_dir);
                assert(access(fpath, F_OK) != 0);

                printf("  [PASS] OOC mixed RWG+Wire+Junc (N=%zu, B=%zu, slabs=%zu, %s): rel_L2=%.3e\n",
                       b.num_total, mix_widths[si], sol_ooc.ooc_num_slabs,
                       sol_ooc.backend_used, rel);
                em_mod_solution_free(&sol_ooc);
            }
        }

        /* Pure-RWG 6x6 plate (N=96, multi-slab unaligned B=20 -> 5 slabs) */
        em_geom_t gp;
        assert(em_geom_make_plate(EM_R(1.0), EM_R(1.0), 6, 6, EM_R(0.0), &gp) == EM_OK);
        em_basis_set_t bp;
        assert(em_basis_build(&gp, &bp) == EM_OK);

        em_mod_config_t pcfg;
        em_mod_config_default(&pcfg);
        pcfg.max_degree = 12;
        pcfg.verbose = 0;

        em_mod_solution_t sp_ref, sp_ooc;
        assert(em_mod_solve(&gp, &bp, &src_pw, &pcfg, &sp_ref) == EM_OK);

        pcfg.storage = EM_MOD_STORAGE_OUT_OF_CORE;
        pcfg.ooc_dir = ooc_dir;
        pcfg.ooc_slab_cols = 20;
        pcfg.ooc_keep_files = 0;
        assert(em_mod_solve(&gp, &bp, &src_pw, &pcfg, &sp_ooc) == EM_OK);

        double err2 = 0.0, ref2 = 0.0;
        size_t tot = (size_t)(pcfg.max_degree + 1) * bp.num_total;
        for (size_t k = 0; k < tot; ++k) {
            double d = (double)sp_ooc.u[k] - (double)sp_ref.u[k];
            err2 += d * d;
            ref2 += (double)sp_ref.u[k] * (double)sp_ref.u[k];
        }
        double rel = (ref2 > 0.0) ? sqrt(err2 / ref2) : sqrt(err2);
        assert(rel < TOL_FUSED);
        printf("  [PASS] OOC 6x6 RWG plate (N=%zu, B=20, slabs=%zu, %s): rel_L2=%.3e\n",
               bp.num_total, sp_ooc.ooc_num_slabs, sp_ooc.backend_used, rel);

        em_mod_solution_free(&sp_ref);
        em_mod_solution_free(&sp_ooc);
        em_basis_free(&bp);
        em_geom_free(&gp);
        (void)rmdir(ooc_dir);
    }

    free(u_naive);
    em_mod_solution_free(&sol_fused);
    em_mod_solution_free(&sol_wire);
    em_mod_solution_free(&sol_cpu);
    em_mod_solution_free(&sol_mt);
    em_source_free(&src_pw);
    em_source_free(&src_wire);
    em_waveform_free(&wave);
    em_basis_free(&b);
    em_geom_free(&g);
    printf("All test_solver checks passed!\n");
    return 0;
}
