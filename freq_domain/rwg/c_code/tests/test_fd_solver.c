#include "basis.h"
#include "fd_solver.h"
#include "geom.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* Build a 1.0 m thin-wire dipole along Z in [-0.5, +0.5] with n_seg segments */
static int build_dipole_geom(size_t n_seg, em_real_t radius, em_geom_t *g) {
    memset(g, 0, sizeof(*g));
    g->num_verts = n_seg + 1;
    g->num_tris = 0;
    g->num_segs = n_seg;
    g->verts = (vec3_t *)calloc(g->num_verts, sizeof(vec3_t));
    g->segs = (em_wire_seg_t *)calloc(g->num_segs, sizeof(em_wire_seg_t));
    if (!g->verts || !g->segs) {
        em_geom_free(g);
        return EM_ERR_ALLOC;
    }
    for (size_t i = 0; i <= n_seg; ++i) {
        em_real_t z = EM_R(-0.5) + EM_R(1.0) * (em_real_t)i / (em_real_t)n_seg;
        g->verts[i] = vec3_make(EM_R(0.0), EM_R(0.0), z);
    }
    for (size_t i = 0; i < n_seg; ++i) {
        g->segs[i].v[0] = (int)i;
        g->segs[i].v[1] = (int)(i + 1);
        g->segs[i].radius = radius;
        vec3_t d = vec3_sub(g->verts[i + 1], g->verts[i]);
        g->segs[i].length = vec3_norm(d);
        g->segs[i].tangent = vec3_scale(d, EM_R(1.0) / g->segs[i].length);
        g->segs[i].midpoint =
            vec3_scale(vec3_add(g->verts[i], g->verts[i + 1]), EM_R(0.5));
    }
    return EM_OK;
}

static int test_half_wave_dipole(void) {
    em_geom_t g;
    CHECK(build_dipole_geom(20, EM_R(1e-3), &g) == EM_OK, "build dipole geom");
    em_basis_set_t b;
    CHECK(em_basis_build(&g, &b) == EM_OK, "build dipole basis");
    CHECK(b.num_wire == 19 && b.num_total == 19, "dipole N=19");

    int port = em_basis_find_nearest_wire_port(&b, vec3_zero());
    CHECK(port == 9, "center port index == 9");

    double freqs[] = {120e6, 135e6, 143e6, 150e6, 165e6};
    fd_source_t src;
    memset(&src, 0, sizeof(src));
    src.type = FD_SRC_WIRE_VOLTAGE;
    src.port_basis_idx = port;
    src.port_weight = EM_R(1.0);
    src.wave_type = FD_WAVE_UNIT;
    src.amplitude = EM_R(1.0);

    fd_config_t cfg;
    fd_config_default(&cfg);
    cfg.freqs_hz = freqs;
    cfg.num_freqs = 5;
    cfg.verbose = 0;
    cfg.backend = FD_BACKEND_AUTO;

    fd_solution_t sol_auto, sol_cpu;
    CHECK(fd_mom_solve_sweep(&g, &b, &src, &cfg, &sol_auto) == EM_OK,
          "dipole sweep auto");
    cfg.backend = FD_BACKEND_CPU;
    CHECK(fd_mom_solve_sweep(&g, &b, &src, &cfg, &sol_cpu) == EM_OK,
          "dipole sweep cpu");

    double tol = EM_USE_FLOAT ? 1e-4 : 1e-12;
    for (size_t fi = 0; fi < 5; ++fi) {
        double err = rel_l2_cplx(sol_auto.I_sol + fi * b.num_total,
                                 sol_cpu.I_sol + fi * b.num_total, b.num_total);
        CHECK(err < tol, "dipole auto vs cpu match");
    }

    /* Check Z_in = V / I_port at each frequency: passive (R_in > 0) and
     * half-wave resonance zero-crossing between 135 MHz and 150 MHz. */
    double r_143 = 0.0, x_135 = 0.0, x_150 = 0.0;
    for (size_t fi = 0; fi < 5; ++fi) {
        em_cplx_t I_port = sol_auto.I_sol[fi * b.num_total + (size_t)port];
        em_cplx_t Z_in = cplx_div(cplx_make(EM_R(1.0), EM_R(0.0)), I_port);
        printf("  dipole f=%.0f MHz: Z_in = %.2f %+.2fj Ohm\n",
               freqs[fi] * 1e-6, (double)Z_in.re, (double)Z_in.im);
        CHECK(Z_in.re > EM_R(10.0), "dipole passivity R_in > 0");
        if (fi == 1) x_135 = (double)Z_in.im;
        if (fi == 2) r_143 = (double)Z_in.re;
        if (fi == 3) x_150 = (double)Z_in.im;
    }
    CHECK(x_135 < 0.0 && x_150 > 0.0, "dipole capacitive -> inductive across resonance");
    CHECK(r_143 > 55.0 && r_143 < 90.0, "dipole resonant R_in near ~72 Ohm");

    fd_solution_free(&sol_auto);
    fd_solution_free(&sol_cpu);
    em_basis_free(&b);
    em_geom_free(&g);
    printf("PASS: test_half_wave_dipole\n");
    return 0;
}

static int test_plate_and_monopole_meshes(void) {
    const char *plate_msh = "../../../time_domain/examples/plate/plate.msh";
    const char *mono_msh =
        "../../../time_domain/examples/monopole_plate/monopole_plate.msh";
    FILE *fp = fopen(plate_msh, "r");
    if (!fp) {
        /* Try running from repo root */
        plate_msh = "time_domain/examples/plate/plate.msh";
        mono_msh = "time_domain/examples/monopole_plate/monopole_plate.msh";
    } else {
        fclose(fp);
    }

    double tol = EM_USE_FLOAT ? 1e-4 : 1e-12;

    /* 1. PEC plate plane-wave sweep */
    {
        em_geom_t g;
        CHECK(em_geom_load(plate_msh, EM_R(1e-3), EM_R(1e-9), &g) == EM_OK,
              "load plate.msh");
        em_basis_set_t b;
        CHECK(em_basis_build(&g, &b) == EM_OK, "build plate basis");

        double freqs[] = {50e6, 100e6, 150e6};
        fd_source_t src;
        memset(&src, 0, sizeof(src));
        src.type = FD_SRC_PLANE_WAVE;
        src.k_hat = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0));
        src.E0 = vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0));
        src.r_ref = vec3_zero();
        src.wave_type = FD_WAVE_UNIT;
        src.amplitude = EM_R(1.0);

        fd_config_t cfg;
        fd_config_default(&cfg);
        cfg.freqs_hz = freqs;
        cfg.num_freqs = 3;
        cfg.verbose = 0;

        fd_solution_t s_auto, s_cpu;
        cfg.backend = FD_BACKEND_AUTO;
        CHECK(fd_mom_solve_sweep(&g, &b, &src, &cfg, &s_auto) == EM_OK,
              "plate auto solve");
        cfg.backend = FD_BACKEND_CPU;
        CHECK(fd_mom_solve_sweep(&g, &b, &src, &cfg, &s_cpu) == EM_OK,
              "plate cpu solve");

        for (size_t fi = 0; fi < 3; ++fi) {
            double err = rel_l2_cplx(s_auto.I_sol + fi * b.num_total,
                                     s_cpu.I_sol + fi * b.num_total,
                                     b.num_total);
            CHECK(err < tol, "plate auto vs cpu match");
            /* Check non-zero finite current */
            double norm2 = 0.0;
            for (size_t n = 0; n < b.num_total; ++n) {
                em_cplx_t v = s_auto.I_sol[fi * b.num_total + n];
                CHECK(isfinite((double)v.re) && isfinite((double)v.im),
                      "plate finite");
                norm2 += (double)cplx_abs2(v);
            }
            CHECK(norm2 > 0.0, "plate non-zero current");
        }
        fd_solution_free(&s_auto);
        fd_solution_free(&s_cpu);
        em_basis_free(&b);
        em_geom_free(&g);
        printf("PASS: test_plate_plane_wave (N=40, 3 freqs)\n");
    }

    /* 2. Monopole-on-plate (RWG + Wire + Junction) */
    {
        em_geom_t g;
        CHECK(em_geom_load(mono_msh, EM_R(1e-3), EM_R(1e-9), &g) == EM_OK,
              "load monopole_plate.msh");
        em_basis_set_t b;
        CHECK(em_basis_build(&g, &b) == EM_OK, "build monopole basis");
        CHECK(b.num_rwg > 0 && b.num_wire > 0 && b.num_junc > 0,
              "monopole has RWG + Wire + Junc");

        int port = em_basis_find_nearest_wire_port(&b, vec3_zero());
        CHECK(port >= (int)b.num_rwg && (size_t)port < b.num_total,
              "monopole port valid");

        double freqs[] = {100e6, 150e6, 200e6};
        fd_source_t src;
        memset(&src, 0, sizeof(src));
        src.type = FD_SRC_WIRE_VOLTAGE;
        src.port_basis_idx = port;
        src.port_weight = EM_R(1.0);
        src.wave_type = FD_WAVE_UNIT;
        src.amplitude = EM_R(1.0);

        fd_config_t cfg;
        fd_config_default(&cfg);
        cfg.freqs_hz = freqs;
        cfg.num_freqs = 3;
        cfg.verbose = 0;

        fd_solution_t s_auto, s_cpu;
        cfg.backend = FD_BACKEND_AUTO;
        CHECK(fd_mom_solve_sweep(&g, &b, &src, &cfg, &s_auto) == EM_OK,
              "monopole auto solve");
        cfg.backend = FD_BACKEND_CPU;
        CHECK(fd_mom_solve_sweep(&g, &b, &src, &cfg, &s_cpu) == EM_OK,
              "monopole cpu solve");

        for (size_t fi = 0; fi < 3; ++fi) {
            double err = rel_l2_cplx(s_auto.I_sol + fi * b.num_total,
                                     s_cpu.I_sol + fi * b.num_total,
                                     b.num_total);
            CHECK(err < tol, "monopole auto vs cpu match");
            em_cplx_t I_port = s_auto.I_sol[fi * b.num_total + (size_t)port];
            em_cplx_t Z_in = cplx_div(cplx_make(EM_R(1.0), EM_R(0.0)), I_port);
            printf("  monopole f=%.0f MHz: Z_in = %.2f %+.2fj Ohm\n",
                   freqs[fi] * 1e-6, (double)Z_in.re, (double)Z_in.im);
            CHECK(Z_in.re > EM_R(0.0), "monopole passivity R_in > 0");
        }
        fd_solution_free(&s_auto);
        fd_solution_free(&s_cpu);
        em_basis_free(&b);
        em_geom_free(&g);
        printf("PASS: test_monopole_plate (N=48, RWG+Wire+Junc, 3 freqs)\n");
    }

    return 0;
}

int main(void) {
    printf("=== test_fd_solver (precision: %s) ===\n", EM_REAL_NAME);
    if (test_half_wave_dipole() != 0) return 1;
    if (test_plate_and_monopole_meshes() != 0) return 1;
    printf("ALL test_fd_solver PASSED!\n");
    return 0;
}
