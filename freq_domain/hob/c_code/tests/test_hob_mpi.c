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

    hob_solution_t s_dist;
    int rc = hob_mom_solve_sweep(&g, &b, &src, &cfg, &s_dist);
    int fail = (rc != HOB_OK);

    if (!fail && rank == 0) {
        cfg.backend = HOB_BACKEND_CPU;
        cfg.verbose = 0;
        hob_solution_t s_ref;
        if (hob_mom_solve_sweep(&g, &b, &src, &cfg, &s_ref) != HOB_OK) {
            fail = 1;
        } else {
            double tol = EM_USE_FLOAT ? 1e-4 : 1e-11;
            double max_err = 0.0;
            for (size_t fi = 0; fi < 3; ++fi) {
                double err = rel_l2_cplx(s_dist.I_sol + fi * b.num_total,
                                         s_ref.I_sol + fi * b.num_total,
                                         b.num_total);
                if (err > max_err) max_err = err;
            }
            printf("[test_hob_mpi] 1m PEC cube (Q=6, p=3, N=%zu, 3 freqs, ranks=%d, backend=%s): "
                   "max rel_L2(dist vs cpu) = %.3e\n",
                   b.num_total, nranks, s_dist.backend_used, max_err);
            if (!(max_err < tol)) {
                fprintf(stderr, "FAIL: max_err=%.3e >= tol=%.3e\n", max_err, tol);
                fail = 1;
            }
            hob_solution_free(&s_ref);
        }
    }

    MPI_Bcast(&fail, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0 && !fail) {
        printf("ALL test_hob_mpi PASSED across %d ranks!\n", nranks);
    }

    hob_solution_free(&s_dist);
    hob_basis_free(&b);
    hob_geom_free(&g);
    MPI_Finalize();
    return fail ? 1 : 0;
}
