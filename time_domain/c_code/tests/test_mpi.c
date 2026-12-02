#include "basis.h"
#include "excitation.h"
#include "geom.h"
#include "mod_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef EM_ENABLE_MPI
#include <mpi.h>
#endif

static double rel_l2_diff(const em_real_t *a, const em_real_t *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)a[i] * (double)a[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

static int run_case(const char *name, const char *msh_path, int is_wire_port,
                    int max_deg, int rank, int nranks) {
    em_geom_t geom;
    int rc;
    if (msh_path) {
        rc = em_geom_load(msh_path, EM_R(0.002), EM_R(1e-9), &geom);
    } else {
        rc = em_geom_make_plate(EM_R(2.0), EM_R(2.0), 8, 8, EM_R(0.0), &geom);
    }
    if (rc != EM_OK) {
        if (rank == 0) fprintf(stderr, "[FAIL] %s: load/build mesh failed\n", name);
        return 1;
    }

    em_basis_set_t basis;
    rc = em_basis_build(&geom, &basis);
    if (rc != EM_OK) {
        if (rank == 0) fprintf(stderr, "[FAIL] %s: build basis failed\n", name);
        em_geom_free(&geom);
        return 1;
    }

    em_waveform_t wave;
    em_source_t src;
    if (!is_wire_port) {
        em_waveform_init_gaussian(&wave, EM_R(1.0), EM_R(20e-9), EM_R(2e-9));
        em_source_init_plane_wave(
            &src, vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0)),
            vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0)), vec3_zero(), &wave);
    } else {
        em_waveform_init_gaussian(&wave, EM_R(1.0), EM_R(20e-9), EM_R(2e-9));
        int port_idx = em_basis_find_nearest_wire_port(&basis, vec3_zero());
        em_wire_port_t port = {port_idx, EM_R(1.0)};
        em_source_init_wire_voltage(&src, &port, 1, &wave);
    }
    em_waveform_free(&wave);

    em_mod_config_t cfg_dist;
    em_mod_config_default(&cfg_dist);
    cfg_dist.max_degree = max_deg;
    cfg_dist.backend = EM_LS_BACKEND_CUDA;
    cfg_dist.storage = EM_MOD_STORAGE_IN_CORE;
    cfg_dist.verbose = (rank == 0) ? 1 : 0;

    em_mod_solution_t sol_dist;
    rc = em_mod_solve(&geom, &basis, &src, &cfg_dist, &sol_dist);
    if (rc != EM_OK) {
        fprintf(stderr, "[rank %d] [FAIL] %s: distributed in-core solve rc=%d\n",
                rank, name, rc);
        em_source_free(&src);
        em_basis_free(&basis);
        em_geom_free(&geom);
        return 1;
    }

    /* Multi-VM GPU Out-of-Core check (B=20 forces multiple slabs across ranks) */
    em_mod_config_t cfg_ooc = cfg_dist;
    cfg_ooc.storage = EM_MOD_STORAGE_OUT_OF_CORE;
    cfg_ooc.ooc_dir = "/tmp/em_mod_ooc_mpi_test";
    cfg_ooc.ooc_slab_cols = 20;
    cfg_ooc.ooc_keep_files = 0;

    em_mod_solution_t sol_ooc;
    rc = em_mod_solve(&geom, &basis, &src, &cfg_ooc, &sol_ooc);
    if (rc != EM_OK) {
        fprintf(stderr, "[rank %d] [FAIL] %s: distributed OOC solve rc=%d\n",
                rank, name, rc);
        em_mod_solution_free(&sol_dist);
        em_source_free(&src);
        em_basis_free(&basis);
        em_geom_free(&geom);
        return 1;
    }

    int failed = 0;
    if (rank == 0) {
        em_mod_config_t cfg_ref;
        em_mod_config_default(&cfg_ref);
        cfg_ref.max_degree = max_deg;
        cfg_ref.backend = EM_LS_BACKEND_CPU;
        cfg_ref.storage = EM_MOD_STORAGE_IN_CORE;
        cfg_ref.verbose = 0;

        em_mod_solution_t sol_ref;
        rc = em_mod_solve(&geom, &basis, &src, &cfg_ref, &sol_ref);
        if (rc != EM_OK) {
            fprintf(stderr, "[FAIL] %s: CPU ref solve rc=%d\n", name, rc);
            failed = 1;
        } else {
            size_t tot = sol_dist.num_basis * (size_t)(sol_dist.max_degree + 1);
            double err_ic = rel_l2_diff(sol_ref.u, sol_dist.u, tot);
            double err_ooc = rel_l2_diff(sol_ref.u, sol_ooc.u, tot);
            double tol = (sizeof(em_real_t) == 4) ? 5e-4 : 1e-11;
            if (!(err_ic < tol) || !(err_ooc < tol)) {
                fprintf(stderr,
                        "[FAIL] %s (ranks=%d, N=%zu): ic=%.3e ooc=%.3e >= %.1e\n",
                        name, nranks, sol_dist.num_basis, err_ic, err_ooc, tol);
                failed = 1;
            } else {
                printf("  [PASS] %s (ranks=%d, N=%zu): in-core=%s (rel_L2=%.3e), "
                       "ooc=%s slabs=%zu (rel_L2=%.3e)\n",
                       name, nranks, sol_dist.num_basis, sol_dist.backend_used,
                       err_ic, sol_ooc.backend_used, sol_ooc.ooc_num_slabs,
                       err_ooc);
            }
            em_mod_solution_free(&sol_ref);
        }
    }

#ifdef EM_ENABLE_MPI
    MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    em_mod_solution_free(&sol_ooc);
    em_mod_solution_free(&sol_dist);
    em_source_free(&src);
    em_basis_free(&basis);
    em_geom_free(&geom);
    return failed;
}

int main(int argc, char **argv) {
    int rank = 0, nranks = 1;
#ifdef EM_ENABLE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
#else
    (void)argc;
    (void)argv;
#endif

    if (rank == 0) {
        printf("Running test_mpi (ranks=%d, precision=%s)...\n",
               nranks, EM_REAL_NAME);
    }

    int fail = 0;
    fail |= run_case("PEC plate (RWG, plane wave)",
                     "examples/plate/plate.msh", 0, 20, rank, nranks);
    fail |= run_case("8x8 PEC plate (RWG, near+mid+far tiers)",
                     NULL, 0, 12, rank, nranks);
    fail |= run_case("Monopole-on-plate (RWG+Wire+Junc, voltage port)",
                     "examples/monopole_plate/monopole_plate.msh", 1, 20,
                     rank, nranks);

    if (rank == 0 && !fail) {
        printf("All test_mpi checks passed!\n");
    }

#ifdef EM_ENABLE_MPI
    MPI_Finalize();
#endif
    return fail ? 1 : 0;
}
