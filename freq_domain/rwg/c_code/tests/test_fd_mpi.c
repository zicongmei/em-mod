#include "basis.h"
#include "fd_dist_solver.h"
#include "fd_solver.h"
#include "geom.h"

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

static int verify_mesh(const char *label, const char *mesh_path,
                       int is_wire_port, const double *freqs, size_t nf,
                       int rank, int nranks) {
    em_geom_t g;
    int grc = mesh_path
                  ? em_geom_load(mesh_path, EM_R(1e-3), EM_R(1e-9), &g)
                  : em_geom_make_plate(EM_R(2.0), EM_R(2.0), 8, 8, EM_R(0.0), &g);
    if (grc != EM_OK) {
        if (rank == 0) fprintf(stderr, "FAIL: cannot load/build %s\n", label);
        return 1;
    }
    em_basis_set_t b;
    if (em_basis_build(&g, &b) != EM_OK) {
        if (rank == 0) fprintf(stderr, "FAIL: basis build for %s\n", label);
        em_geom_free(&g);
        return 1;
    }

    fd_source_t src;
    memset(&src, 0, sizeof(src));
    src.wave_type = FD_WAVE_UNIT;
    src.amplitude = EM_R(1.0);
    if (is_wire_port) {
        src.type = FD_SRC_WIRE_VOLTAGE;
        src.port_basis_idx = em_basis_find_nearest_wire_port(&b, vec3_zero());
        src.port_weight = EM_R(1.0);
    } else {
        src.type = FD_SRC_PLANE_WAVE;
        src.k_hat = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0));
        src.E0 = vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0));
        src.r_ref = vec3_zero();
    }

    fd_config_t cfg;
    fd_config_default(&cfg);
    cfg.freqs_hz = freqs;
    cfg.num_freqs = nf;
    cfg.verbose = (rank == 0);

    /* Distributed MPI + NCCL + cuSOLVERMp solve across all ranks */
    cfg.backend = FD_BACKEND_CUDA;
    fd_solution_t s_dist;
    int rc = fd_mom_solve_sweep(&g, &b, &src, &cfg, &s_dist);
    if (rc != EM_OK) {
        if (rank == 0) {
            fprintf(stderr, "FAIL: distributed solve for %s (rc=%d)\n", label,
                    rc);
        }
        em_basis_free(&b);
        em_geom_free(&g);
        return 1;
    }

    int fail = 0;
    if (rank == 0) {
        /* Single-node CPU reference on rank 0 */
        cfg.backend = FD_BACKEND_CPU;
        cfg.verbose = 0;
        fd_solution_t s_ref;
        rc = fd_mom_solve_sweep(&g, &b, &src, &cfg, &s_ref);
        if (rc != EM_OK) {
            fprintf(stderr, "FAIL: CPU reference solve for %s\n", label);
            fail = 1;
        } else {
            double tol = EM_USE_FLOAT ? 1e-4 : 1e-11;
            double max_err = 0.0;
            for (size_t fi = 0; fi < nf; ++fi) {
                double err = rel_l2_cplx(s_dist.I_sol + fi * b.num_total,
                                         s_ref.I_sol + fi * b.num_total,
                                         b.num_total);
                if (err > max_err) max_err = err;
            }
            printf("[test_fd_mpi] %s (N=%zu, %zu freqs, ranks=%d, backend=%s): "
                   "max rel_L2(dist vs cpu) = %.3e\n",
                   label, b.num_total, nf, nranks, s_dist.backend_used, max_err);
            if (!(max_err < tol)) {
                fprintf(stderr, "FAIL: max_err=%.3e >= tol=%.3e\n", max_err,
                        tol);
                fail = 1;
            }
            fd_solution_free(&s_ref);
        }
    }

    MPI_Bcast(&fail, 1, MPI_INT, 0, MPI_COMM_WORLD);
    fd_solution_free(&s_dist);
    em_basis_free(&b);
    em_geom_free(&g);
    return fail;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    const char *plate_msh = "../../time_domain/examples/plate/plate.msh";
    const char *mono_msh =
        "../../time_domain/examples/monopole_plate/monopole_plate.msh";
    FILE *fp = fopen(plate_msh, "r");
    if (fp) {
        fclose(fp);
    } else {
        plate_msh = "../../../time_domain/examples/plate/plate.msh";
        mono_msh = "../../../time_domain/examples/monopole_plate/monopole_plate.msh";
    }

    double f_plate[] = {50e6, 100e6, 150e6};
    double f_mono[] = {100e6, 150e6, 200e6};

    int fail = 0;
    fail |= verify_mesh("PEC plate (RWG, plane wave)", plate_msh, 0, f_plate, 3,
                        rank, nranks);
    fail |= verify_mesh("8x8 PEC plate (RWG, near+mid+far tiers)", NULL, 0,
                        f_plate, 2, rank, nranks);
    fail |= verify_mesh("Monopole-on-plate (RWG+Wire+Junc, wire port)",
                        mono_msh, 1, f_mono, 3, rank, nranks);

    if (rank == 0 && !fail) {
        printf("ALL test_fd_mpi PASSED across %d ranks!\n", nranks);
    }
    MPI_Finalize();
    return fail ? 1 : 0;
}
