#include "hob_basis.h"
#include "hob_dist_solver.h"
#include "hob_geom.h"
#include "hob_solver.h"

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int build_cube(hob_geom_t *g) {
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
    return hob_geom_build(8, v, 6, (const int (*)[4])qv, EM_R(1e-9), g);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    hob_geom_t g;
    if (build_cube(&g) != HOB_OK) {
        MPI_Finalize();
        return 1;
    }
    hob_basis_set_t b;
    if (hob_basis_build(&g, 3, 3, &b) != HOB_OK) {
        hob_geom_free(&g);
        MPI_Finalize();
        return 1;
    }

    double freqs[] = {75e6, 150e6, 225e6};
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
    cfg.verbose = (rank == 0);
    cfg.backend = HOB_BACKEND_CUDA;
    cfg.storage = HOB_STORAGE_IN_CORE;

    hob_solution_t s_dist;
    int rc = hob_mom_solve_sweep(&g, &b, &src, &cfg, &s_dist);
    int fail = (rc != HOB_OK);

    /* Multi-VM GPU Out-of-Core test 1: aligned B=32 (4 slabs; final slab=12 <= nb=16) */
    hob_config_t ocfg1 = cfg;
    ocfg1.storage = HOB_STORAGE_OUT_OF_CORE;
    ocfg1.ooc_dir = "/tmp/em_hob_ooc_mpi_test";
    ocfg1.ooc_slab_cols = 32;
    ocfg1.ooc_keep_files = 0;
    hob_solution_t s_ooc1;
    memset(&s_ooc1, 0, sizeof(s_ooc1));
    if (!fail) {
        rc = hob_mom_solve_sweep(&g, &b, &src, &ocfg1, &s_ooc1);
        if (rc != HOB_OK) fail = 1;
    }

    /* Multi-VM GPU Out-of-Core test 2: unaligned B=40 (3 slabs across ranks) */
    hob_config_t ocfg2 = ocfg1;
    ocfg2.ooc_slab_cols = 40;
    hob_solution_t s_ooc2;
    memset(&s_ooc2, 0, sizeof(s_ooc2));
    if (!fail) {
        rc = hob_mom_solve_sweep(&g, &b, &src, &ocfg2, &s_ooc2);
        if (rc != HOB_OK) fail = 1;
    }

    if (!fail && rank == 0) {
        cfg.backend = HOB_BACKEND_CPU;
        cfg.storage = HOB_STORAGE_IN_CORE;
        cfg.verbose = 0;
        hob_solution_t s_ref;
        if (hob_mom_solve_sweep(&g, &b, &src, &cfg, &s_ref) != HOB_OK) {
            fail = 1;
        } else {
            double tol = EM_USE_FLOAT ? 1e-4 : 1e-11;
            double max_err_ic = 0.0, max_err_ooc1 = 0.0, max_err_ooc2 = 0.0;
            for (size_t fi = 0; fi < 3; ++fi) {
                double e0 = rel_l2_cplx(s_dist.I_sol + fi * b.num_total,
                                        s_ref.I_sol + fi * b.num_total,
                                        b.num_total);
                double e1 = rel_l2_cplx(s_ooc1.I_sol + fi * b.num_total,
                                        s_ref.I_sol + fi * b.num_total,
                                        b.num_total);
                double e2 = rel_l2_cplx(s_ooc2.I_sol + fi * b.num_total,
                                        s_ref.I_sol + fi * b.num_total,
                                        b.num_total);
                if (e0 > max_err_ic) max_err_ic = e0;
                if (e1 > max_err_ooc1) max_err_ooc1 = e1;
                if (e2 > max_err_ooc2) max_err_ooc2 = e2;
            }
            printf("[test_hob_mpi] 1m PEC cube (Q=6, p=3, N=%zu, 3 freqs, ranks=%d):\n"
                   "  in-core (%s):                max rel_L2 vs cpu = %.3e\n"
                   "  ooc B=32 (%zu slabs, %s):  max rel_L2 vs cpu = %.3e\n"
                   "  ooc B=40 (%zu slabs, %s):  max rel_L2 vs cpu = %.3e\n",
                   b.num_total, nranks,
                   s_dist.backend_used, max_err_ic,
                   s_ooc1.ooc_num_slabs, s_ooc1.backend_used, max_err_ooc1,
                   s_ooc2.ooc_num_slabs, s_ooc2.backend_used, max_err_ooc2);
            if (!(max_err_ic < tol) || !(max_err_ooc1 < tol) ||
                !(max_err_ooc2 < tol)) {
                fprintf(stderr,
                        "FAIL: errs=(%.3e, %.3e, %.3e) >= tol=%.3e\n",
                        max_err_ic, max_err_ooc1, max_err_ooc2, tol);
                fail = 1;
            }
            hob_solution_free(&s_ref);
        }
    }

    MPI_Bcast(&fail, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0 && !fail) {
        printf("ALL test_hob_mpi (in-core + out-of-core) PASSED across %d ranks!\n",
               nranks);
    }

    hob_solution_free(&s_ooc2);
    hob_solution_free(&s_ooc1);
    hob_solution_free(&s_dist);
    hob_basis_free(&b);
    hob_geom_free(&g);
    MPI_Finalize();
    return fail ? 1 : 0;
}
