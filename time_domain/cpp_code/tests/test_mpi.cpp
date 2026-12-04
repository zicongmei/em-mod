#include "mod_em/excitation.hpp"
#include "mod_em/geometry.hpp"
#include "mod_em/mod_solver.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>

#include <unistd.h>

#ifdef EM_ENABLE_MPI
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#include <mpi.h>
#endif

namespace {

using namespace mod_em;

double rel_l2_diff(const BasisWeightsResult& ref, const BasisWeightsResult& test) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t n = 0; n < ref.num_bases(); ++n) {
        for (std::size_t i = 0; i < ref.num_degrees(); ++i) {
            const double a = static_cast<double>(ref.weight(n, i));
            const double b = static_cast<double>(test.weight(n, i));
            const double d = a - b;
            num += d * d;
            den += a * a;
        }
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

int run_case(const char* name,
             const ConductorMesh& mesh,
             bool is_wire_port,
             std::size_t max_deg,
             int rank,
             int nranks) {
    try {
        auto pulse = std::make_shared<GaussianPulse>(1.0, 20e-9, 2e-9);
        std::unique_ptr<ExcitationSource> src;
        if (!is_wire_port) {
            src = std::make_unique<PlaneWaveSource>(
                Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), pulse);
        } else {
            src = std::make_unique<WireDeltaGapSource>(
                WireDeltaGapSource::at_position(Vec3(0.0, 0.0, 0.0), pulse, 1.0));
        }

        ModSolverOptions opts_dist;
        opts_dist.max_degree = max_deg;
#ifdef LINALG_HAVE_CUDA
        opts_dist.linear_backend = "cuda";
#else
        opts_dist.linear_backend = "auto";
#endif
        opts_dist.storage = StorageMode::InCore;
        opts_dist.verbose = (rank == 0);

        TdEfieModSolver solver_dist(mesh, opts_dist);
        const BasisWeightsResult sol_dist = solver_dist.solve(*src);

        // Multi-VM GPU Out-of-Core check (B=20 forces multiple slabs across ranks)
        ModSolverOptions opts_ooc = opts_dist;
        opts_ooc.storage = StorageMode::OutOfCore;
        opts_ooc.ooc_dir = "/tmp/em_mod_ooc_cpp_mpi_test";
        opts_ooc.ooc_slab_cols = 20;
        opts_ooc.ooc_keep_files = false;

        TdEfieModSolver solver_ooc(mesh, opts_ooc);
        const BasisWeightsResult sol_ooc = solver_ooc.solve(*src);

        int failed = 0;
        if (rank == 0) {
            ModSolverOptions opts_ref;
            opts_ref.max_degree = max_deg;
            opts_ref.linear_backend = "cpu";
            opts_ref.storage = StorageMode::InCore;
            opts_ref.verbose = false;

            TdEfieModSolver solver_ref(mesh, opts_ref);
            const BasisWeightsResult sol_ref = solver_ref.solve(*src);

            const double err_ic = rel_l2_diff(sol_ref, sol_dist);
            const double err_ooc = rel_l2_diff(sol_ref, sol_ooc);
            const double tol = kIsSinglePrecision ? 5e-4 : 1e-10;
            if (!(err_ic < tol) || !(err_ooc < tol)) {
                std::fprintf(stderr,
                             "[FAIL] %s (ranks=%d, N=%zu): ic=%.3e ooc=%.3e >= %.1e\n",
                             name, nranks, sol_dist.num_bases(), err_ic, err_ooc, tol);
                failed = 1;
            } else {
                std::printf("  [PASS] %s (ranks=%d, N=%zu): in-core=%s (rel_L2=%.3e), "
                            "ooc=%s slabs=%zu (rel_L2=%.3e)\n",
                            name, nranks, sol_dist.num_bases(),
                            sol_dist.backend_name().c_str(), err_ic,
                            sol_ooc.backend_name().c_str(), sol_ooc.ooc_num_slabs(),
                            err_ooc);
                std::fflush(stdout);
            }
        }

#ifdef EM_ENABLE_MPI
        MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
        return failed;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[rank %d] [FAIL] %s: %s\n", rank, name, ex.what());
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
    int rank = 0;
    int nranks = 1;
#ifdef EM_ENABLE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
#else
    (void)argc;
    (void)argv;
#endif

    if (rank == 0) {
        std::printf("Running cpp_code test_mpi (ranks=%d, precision=%s)...\n",
                    nranks, kIsSinglePrecision ? "float32" : "float64");
        std::fflush(stdout);
    }

    int fail = 0;
    fail |= run_case("PEC plate 4x4 (RWG, N=40, plane wave)",
                     ConductorMesh::make_rectangular_plate(1.0, 1.0, 4, 4),
                     false, 20, rank, nranks);
    fail |= run_case("8x8 PEC plate (RWG, N=176, near+mid+far tiers)",
                     ConductorMesh::make_rectangular_plate(2.0, 2.0, 8, 8),
                     false, 12, rank, nranks);
    fail |= run_case("Monopole-on-plate (RWG+Wire+Junc, N=48, voltage port)",
                     ConductorMesh::make_monopole_on_plate(1.0, 4, 0.5, 8, 0.002),
                     true, 20, rank, nranks);

#ifdef EM_ENABLE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    if (rank == 0) {
        (void)rmdir("/tmp/em_mod_ooc_cpp_mpi_test");
        if (!fail) {
            std::printf("All cpp_code test_mpi checks passed!\n");
            std::fflush(stdout);
        }
    }

#ifdef EM_ENABLE_MPI
    MPI_Finalize();
#endif
    return fail ? 1 : 0;
}
