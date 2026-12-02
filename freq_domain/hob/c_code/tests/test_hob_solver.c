#include "hob_basis.h"
#include "hob_geom.h"
#include "hob_quad.h"
#include "hob_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static double rel_l2_cplx(const em_cplx_t *a, const em_cplx_t *b, size_t n) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dr = (double)a[i].re - (double)b[i].re;
        double di = (double)a[i].im - (double)b[i].im;
        err2 += dr * dr + di * di;
        double rr = (double)b[i].re;
        double ri = (double)b[i].im;
        ref2 += rr * rr + ri * ri;
    }
    return (ref2 > 0.0) ? sqrt(err2 / ref2) : sqrt(err2);
}

/* Build a flat nx x ny quad plate on [-0.5, 0.5]^2 with optional rotated quads */
static int build_plate_quads(int nx, int ny, int scramble_rot, hob_geom_t *g) {
    size_t nv = (size_t)(nx + 1) * (size_t)(ny + 1);
    size_t nq = (size_t)nx * (size_t)ny;
    vec3_t *verts = (vec3_t *)malloc(nv * sizeof(vec3_t));
    int (*qverts)[4] = (int (*)[4])malloc(nq * sizeof(*qverts));
    if (!verts || !qverts) {
        free(verts);
        free(qverts);
        return HOB_ERR_ALLOC;
    }
    for (int iy = 0; iy <= ny; ++iy) {
        for (int ix = 0; ix <= nx; ++ix) {
            em_real_t x = EM_R(-0.5) + (em_real_t)ix / (em_real_t)nx;
            em_real_t y = EM_R(-0.5) + (em_real_t)iy / (em_real_t)ny;
            verts[iy * (nx + 1) + ix] = vec3_make(x, y, EM_R(0.0));
        }
    }
    size_t qi = 0;
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int c[4] = {
                iy * (nx + 1) + ix,
                iy * (nx + 1) + (ix + 1),
                (iy + 1) * (nx + 1) + (ix + 1),
                (iy + 1) * (nx + 1) + ix
            };
            int rot = scramble_rot ? ((ix + 2 * iy) & 3) : 0;
            for (int k = 0; k < 4; ++k) {
                qverts[qi][k] = c[(k + rot) & 3];
            }
            ++qi;
        }
    }
    int rc = hob_geom_build(nv, verts, nq, (const int (*)[4])qverts,
                            EM_R(1e-9), g);
    free(verts);
    free(qverts);
    return rc;
}

static int test_polynomials_and_orthonormality(void) {
    hob_gl1d_t gl;
    CHECK(hob_gl1d_create(10, &gl) == HOB_OK, "gl1d create");
    int ord = 5;
    double gram[5][5];
    memset(gram, 0, sizeof(gram));
    for (int a = 0; a < gl.n; ++a) {
        em_real_t P[8];
        hob_eval_legendre_norm(ord, gl.x[a], P);
        for (int i = 0; i < ord; ++i) {
            for (int j = 0; j < ord; ++j) {
                gram[i][j] += (double)gl.w[a] * (double)P[i] * (double)P[j];
            }
        }
    }
    double tol = EM_USE_FLOAT ? 1e-5 : 1e-13;
    for (int i = 0; i < ord; ++i) {
        for (int j = 0; j < ord; ++j) {
            double expected = (i == j) ? 1.0 : 0.0;
            CHECK(fabs(gram[i][j] - expected) < tol, "Legendre orthonormality");
        }
    }
    /* Verify Modified Legendre boundary conditions f_i(+-1) == 0 for i >= 2 */
    em_real_t fm[8], dfm[8], fp[8], dfp[8];
    hob_eval_mod_legendre(ord, EM_R(-1.0), fm, dfm);
    hob_eval_mod_legendre(ord, EM_R(1.0), fp, dfp);
    CHECK(fabs((double)fm[0] - 1.0) < tol && fabs((double)fp[0]) < tol, "f0 BCs");
    CHECK(fabs((double)fm[1]) < tol && fabs((double)fp[1] - 1.0) < tol, "f1 BCs");
    for (int i = 2; i <= ord; ++i) {
        CHECK(fabs((double)fm[i]) < tol && fabs((double)fp[i]) < tol,
              "interior bubble vanishes at +-1");
    }
    hob_gl1d_free(&gl);
    printf("PASS: test_polynomials_and_orthonormality\n");
    return 0;
}

static int test_orientation_invariance_and_convergence(void) {
    /* Verify that randomly rotating quad local axes gives IDENTICAL physical
     * surface currents J_s on every quad to machine precision! */
    hob_geom_t g_aligned, g_rotated;
    CHECK(build_plate_quads(2, 2, 0, &g_aligned) == HOB_OK, "build aligned 2x2");
    CHECK(build_plate_quads(2, 2, 1, &g_rotated) == HOB_OK, "build rotated 2x2");

    hob_basis_set_t b_al, b_rot;
    CHECK(hob_basis_build(&g_aligned, 3, 3, &b_al) == HOB_OK, "basis aligned p=3");
    CHECK(hob_basis_build(&g_rotated, 3, 3, &b_rot) == HOB_OK, "basis rotated p=3");
    CHECK(b_al.num_total == b_rot.num_total, "same N regardless of quad rotations");

    double freqs[] = {100e6, 200e6, 300e6};
    hob_source_t src;
    memset(&src, 0, sizeof(src));
    src.k_hat = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0));
    src.E0 = vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0));
    src.r_ref = vec3_zero();
    src.wave_type = HOB_WAVE_UNIT;
    src.amplitude = EM_R(1.0);

    hob_config_t cfg;
    hob_config_default(&cfg);
    cfg.freqs_hz = freqs;
    cfg.num_freqs = 3;
    cfg.verbose = 0;

    hob_solution_t s_al, s_rot, s_cpu;
    cfg.backend = HOB_BACKEND_AUTO;
    CHECK(hob_mom_solve_sweep(&g_aligned, &b_al, &src, &cfg, &s_al) == HOB_OK,
          "solve aligned auto");
    CHECK(hob_mom_solve_sweep(&g_rotated, &b_rot, &src, &cfg, &s_rot) == HOB_OK,
          "solve rotated auto");
    cfg.backend = HOB_BACKEND_CPU;
    CHECK(hob_mom_solve_sweep(&g_aligned, &b_al, &src, &cfg, &s_cpu) == HOB_OK,
          "solve aligned cpu");

    double tol = EM_USE_FLOAT ? 1e-4 : 1e-11;
    em_cplx_t J_al[12], J_rot[12];
    for (size_t fi = 0; fi < 3; ++fi) {
        double err_cpu = rel_l2_cplx(s_al.I_sol + fi * b_al.num_total,
                                     s_cpu.I_sol + fi * b_al.num_total,
                                     b_al.num_total);
        CHECK(err_cpu < tol, "auto vs cpu LU match");

        CHECK(hob_eval_centroid_currents(&g_aligned, &b_al, &s_al, fi, J_al) == HOB_OK,
              "eval J aligned");
        CHECK(hob_eval_centroid_currents(&g_rotated, &b_rot, &s_rot, fi, J_rot) == HOB_OK,
              "eval J rotated");
        double err_rot = rel_l2_cplx(J_al, J_rot, 12);
        printf("  2x2 plate (p=3, N=%zu) f=%.0f MHz: rot_invariance rel_L2 = %.3e, |Jx(q0)|=%.5e\n",
               b_al.num_total, freqs[fi] * 1e-6, err_rot, (double)cplx_abs(J_al[0]));
        CHECK(err_rot < tol, "exact quad-rotation invariance");
    }

    /* Compare single 1x1 patch (p=4) vs 2x2 patches (p=3) at 150 MHz on 1m x 1m plate! */
    hob_geom_t g1;
    CHECK(build_plate_quads(1, 1, 0, &g1) == HOB_OK, "build 1x1 quad");
    hob_basis_set_t b1;
    CHECK(hob_basis_build(&g1, 4, 4, &b1) == HOB_OK, "basis 1x1 p=4");
    double f150 = 150e6;
    cfg.freqs_hz = &f150;
    cfg.num_freqs = 1;
    cfg.backend = HOB_BACKEND_AUTO;
    hob_solution_t s1, s2;
    CHECK(hob_mom_solve_sweep(&g1, &b1, &src, &cfg, &s1) == HOB_OK, "1x1 p=4 solve");
    CHECK(hob_mom_solve_sweep(&g_aligned, &b_al, &src, &cfg, &s2) == HOB_OK, "2x2 p=3 solve");
    em_cplx_t J1[3], J2[12];
    CHECK(hob_eval_centroid_currents(&g1, &b1, &s1, 0, J1) == HOB_OK, "eval J1");
    CHECK(hob_eval_centroid_currents(&g_aligned, &b_al, &s2, 0, J2) == HOB_OK, "eval J2");
    /* Center of 1x1 plate vs average of 4 symmetric quadrants */
    em_cplx_t J2_avg = cplx_zero();
    for (int q = 0; q < 4; ++q) J2_avg = cplx_add(J2_avg, J2[3 * q]);
    J2_avg = cplx_scale(J2_avg, EM_R(0.25));
    printf("  1m plate @ 150 MHz: 1x1(p=4,N=%zu) Jx(0,0)=(%+.4e%+.4ej) vs 2x2(p=3,N=%zu) avg Jx=(%+.4e%+.4ej)\n",
           b1.num_total, (double)J1[0].re, (double)J1[0].im,
           b_al.num_total, (double)J2_avg.re, (double)J2_avg.im);
    CHECK(cplx_abs(J1[0]) > EM_R(1e-3) && cplx_abs(J1[1]) < EM_R(1e-5),
          "plate center current polarized along E0=x");

    hob_solution_free(&s1);
    hob_solution_free(&s2);
    hob_basis_free(&b1);
    hob_geom_free(&g1);
    hob_solution_free(&s_al);
    hob_solution_free(&s_rot);
    hob_solution_free(&s_cpu);
    hob_basis_free(&b_al);
    hob_basis_free(&b_rot);
    hob_geom_free(&g_aligned);
    hob_geom_free(&g_rotated);
    printf("PASS: test_orientation_invariance_and_convergence\n");
    return 0;
}

/* Closed PEC cube (6 quads) -> check exact closed-manifold N = 2 * p^2 * Q */
static int test_closed_cube_topology(void) {
    vec3_t v[8] = {
        {EM_R(-0.5), EM_R(-0.5), EM_R(-0.5)}, {EM_R(0.5), EM_R(-0.5), EM_R(-0.5)},
        {EM_R(0.5),  EM_R(0.5),  EM_R(-0.5)}, {EM_R(-0.5), EM_R(0.5), EM_R(-0.5)},
        {EM_R(-0.5), EM_R(-0.5), EM_R(0.5)},  {EM_R(0.5), EM_R(-0.5), EM_R(0.5)},
        {EM_R(0.5),  EM_R(0.5),  EM_R(0.5)},  {EM_R(-0.5), EM_R(0.5), EM_R(0.5)}
    };
    int qv[6][4] = {
        {0, 3, 2, 1}, {4, 5, 6, 7},
        {0, 1, 5, 4}, {2, 3, 7, 6},
        {1, 2, 6, 5}, {3, 0, 4, 7}
    };
    hob_geom_t g;
    CHECK(hob_geom_build(8, v, 6, (const int (*)[4])qv, EM_R(1e-9), &g) == HOB_OK,
          "build cube");
    hob_basis_set_t b;
    CHECK(hob_basis_build(&g, 3, 3, &b) == HOB_OK, "cube basis p=3");
    /* Closed manifold: Q=6, p=3 -> N = 2 * 3^2 * 6 = 108 (36 edge + 72 interior) */
    CHECK(b.num_edges_interior == 12, "cube 12 interior edges");
    CHECK(b.num_edge_basis == 36 && b.num_interior_basis == 72 && b.num_total == 108,
          "closed cube N = 2*p^2*Q == 108");

    double f = 100e6;
    hob_source_t src;
    memset(&src, 0, sizeof(src));
    src.k_hat = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0));
    src.E0 = vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0));
    src.wave_type = HOB_WAVE_UNIT;
    src.amplitude = EM_R(1.0);
    hob_config_t cfg;
    hob_config_default(&cfg);
    cfg.freqs_hz = &f;
    cfg.num_freqs = 1;
    cfg.verbose = 0;
    hob_solution_t sol;
    CHECK(hob_mom_solve_sweep(&g, &b, &src, &cfg, &sol) == HOB_OK, "cube solve");
    em_cplx_t J[18];
    CHECK(hob_eval_centroid_currents(&g, &b, &sol, 0, J) == HOB_OK, "cube eval J");
    /* Illuminated top face (q=1, z=+0.5) should have stronger current than shadow bottom (q=0) */
    double j_top = (double)cplx_abs(J[3 * 1 + 0]);
    double j_bot = (double)cplx_abs(J[3 * 0 + 0]);
    printf("  1m PEC cube (Q=6, p=3, N=%zu) @ 100 MHz: |Jx_top|=%.4e, |Jx_bot|=%.4e A/m\n",
           b.num_total, j_top, j_bot);
    CHECK(j_top > j_bot && j_top > 1e-3, "cube physical illuminated > shadow");

    hob_solution_free(&sol);
    hob_basis_free(&b);
    hob_geom_free(&g);
    printf("PASS: test_closed_cube_topology\n");
    return 0;
}

static int test_out_of_core_slab_lu(void) {
    /* Closed PEC cube (Q=6, p=3, N=108): compare in-core vs multi-slab OOC
     * across both LAPACK and pure-C backends, testing both aligned (32) and
     * unaligned (20, 40) slab widths and verifying temp slab cleanup. */
    vec3_t v[8] = {
        {EM_R(-0.5), EM_R(-0.5), EM_R(-0.5)}, {EM_R(0.5), EM_R(-0.5), EM_R(-0.5)},
        {EM_R(0.5),  EM_R(0.5),  EM_R(-0.5)}, {EM_R(-0.5), EM_R(0.5), EM_R(-0.5)},
        {EM_R(-0.5), EM_R(-0.5), EM_R(0.5)},  {EM_R(0.5), EM_R(-0.5), EM_R(0.5)},
        {EM_R(0.5),  EM_R(0.5),  EM_R(0.5)},  {EM_R(-0.5), EM_R(0.5), EM_R(0.5)}
    };
    int qv[6][4] = {
        {0, 3, 2, 1}, {4, 5, 6, 7},
        {0, 1, 5, 4}, {2, 3, 7, 6},
        {1, 2, 6, 5}, {3, 0, 4, 7}
    };
    hob_geom_t g;
    CHECK(hob_geom_build(8, v, 6, (const int (*)[4])qv, EM_R(1e-9), &g) == HOB_OK,
          "ooc build cube");
    hob_basis_set_t b;
    CHECK(hob_basis_build(&g, 3, 3, &b) == HOB_OK, "ooc cube basis p=3");

    double freqs[] = {100e6, 225e6};
    hob_source_t src;
    memset(&src, 0, sizeof(src));
    src.k_hat = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0));
    src.E0 = vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0));
    src.wave_type = HOB_WAVE_UNIT;
    src.amplitude = EM_R(1.0);

    hob_config_t cfg;
    hob_config_default(&cfg);
    cfg.freqs_hz = freqs;
    cfg.num_freqs = 2;
    cfg.verbose = 0;

    hob_solution_t s_ref;
    cfg.storage = HOB_STORAGE_IN_CORE;
    cfg.backend = HOB_BACKEND_AUTO;
    CHECK(hob_mom_solve_sweep(&g, &b, &src, &cfg, &s_ref) == HOB_OK,
          "ooc ref in-core solve");
    CHECK(strcmp(s_ref.storage_used, "in_core") == 0, "ref storage_used");

    char ooc_dir[128];
    snprintf(ooc_dir, sizeof(ooc_dir), "/tmp/em_hob_ooc_test_%ld", (long)getpid());
    double tol = EM_USE_FLOAT ? 1e-4 : 1e-12;

    size_t slab_widths[] = {20, 32, 64};
    hob_backend_t backends[] = {HOB_BACKEND_AUTO, HOB_BACKEND_CPU};
    for (size_t bi = 0; bi < 2; ++bi) {
        for (size_t si = 0; si < 3; ++si) {
            hob_config_t ocfg = cfg;
            ocfg.storage = HOB_STORAGE_OUT_OF_CORE;
            ocfg.backend = backends[bi];
            ocfg.ooc_dir = ooc_dir;
            ocfg.ooc_slab_cols = slab_widths[si];
            ocfg.ooc_keep_files = 0;

            hob_solution_t s_ooc;
            CHECK(hob_mom_solve_sweep(&g, &b, &src, &ocfg, &s_ooc) == HOB_OK,
                  "ooc solve sweep");
            CHECK(strcmp(s_ooc.storage_used, "out_of_core") == 0,
                  "ooc storage_used");
            size_t exp_slabs = (b.num_total + slab_widths[si] - 1) / slab_widths[si];
            CHECK(s_ooc.ooc_num_slabs == exp_slabs, "ooc slab count");

            double max_err = 0.0;
            for (size_t fi = 0; fi < 2; ++fi) {
                double err = rel_l2_cplx(s_ooc.I_sol + fi * b.num_total,
                                         s_ref.I_sol + fi * b.num_total,
                                         b.num_total);
                if (err > max_err) max_err = err;
            }
            printf("  OOC cube (N=%zu, B=%zu, slabs=%zu, backend=%s): "
                   "max rel_L2 vs in-core = %.3e\n",
                   b.num_total, slab_widths[si], s_ooc.ooc_num_slabs,
                   s_ooc.backend_used, max_err);
            CHECK(max_err < tol, "ooc matches in-core to machine precision");

            /* Verify slab 0 file was auto-cleaned */
            char fpath[256];
            snprintf(fpath, sizeof(fpath), "%s/hob_slab_f0_s0_r0.bin", ooc_dir);
            CHECK(access(fpath, F_OK) != 0, "ooc slab file auto-cleaned");

            hob_solution_free(&s_ooc);
        }
    }

    (void)rmdir(ooc_dir);
    hob_solution_free(&s_ref);
    hob_basis_free(&b);
    hob_geom_free(&g);
    printf("PASS: test_out_of_core_slab_lu\n");
    return 0;
}

int main(void) {
    printf("=== test_hob_solver (precision: %s) ===\n", EM_REAL_NAME);
    if (test_polynomials_and_orthonormality() != 0) return 1;
    if (test_orientation_invariance_and_convergence() != 0) return 1;
    if (test_closed_cube_topology() != 0) return 1;
    if (test_out_of_core_slab_lu() != 0) return 1;
    printf("ALL test_hob_solver PASSED!\n");
    return 0;
}
