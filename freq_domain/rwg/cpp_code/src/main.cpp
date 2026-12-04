#include "fd_em/basis.hpp"
#include "fd_em/fd_io.hpp"
#include "fd_em/fd_solver.hpp"
#include "fd_em/geometry.hpp"
#include "fd_em/precision.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#ifdef EM_ENABLE_MPI
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#include <mpi.h>
#endif

namespace {

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s <sweep.cfg>   (compiled precision: %s)\n"
        "       %s --config <sweep.cfg>\n"
        "Specify mesh, excitation, and frequency range "
        "(freq_start/freq_end/num_freqs, freq_step, or freq_list) "
        "inside the .cfg file.\n",
        prog, fd_em::kPrecisionName, prog);
}

int run_app(int argc, char** argv, int mpi_rank) {
    std::string config_path;
    if (argc == 2) {
        if (std::strcmp(argv[1], "--help") == 0 ||
            std::strcmp(argv[1], "-h") == 0) {
            if (mpi_rank == 0) print_usage(argv[0]);
            return 0;
        }
        if (argv[1][0] == '-') {
            if (mpi_rank == 0) {
                std::fprintf(stderr, "Error: unknown option '%s'.\n", argv[1]);
                print_usage(argv[0]);
            }
            return 1;
        }
        config_path = argv[1];
    } else if (argc == 3 && (std::strcmp(argv[1], "--config") == 0 ||
                             std::strcmp(argv[1], "-c") == 0)) {
        config_path = argv[2];
    } else {
        if (mpi_rank == 0) print_usage(argv[0]);
        return 1;
    }

    try {
        fd_em::JobConfig cfg = fd_em::JobConfig::load_from_file(config_path);
        if (cfg.mesh_path.empty()) {
            if (mpi_rank == 0) {
                std::fprintf(
                    stderr,
                    "Error: config file '%s' must specify 'mesh = <file.msh>'.\n",
                    config_path.c_str());
            }
            return 1;
        }

        cfg.solver_cfg.freqs_hz = cfg.build_frequency_grid();
        const fd_em::ConductorMesh mesh = fd_em::ConductorMesh::load_from_file(
            cfg.mesh_path, cfg.wire_radius, cfg.weld_tol);
        const fd_em::BasisSpace basis = fd_em::BasisSpace::build(mesh);
        const fd_em::FdSource src = cfg.build_source(basis);

        const fd_em::FdSolution sol =
            fd_em::FdEfieSolver::solve_sweep(mesh, basis, src, cfg.solver_cfg);

        if (mpi_rank == 0 && !cfg.out_freq_csv.empty()) {
            fd_em::WeightsExporter::write_csv(basis, sol, cfg.out_freq_csv);
            if (cfg.solver_cfg.verbose) {
                std::printf("[em-fd] wrote frequency weights -> %s\n",
                            cfg.out_freq_csv.c_str());
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        if (mpi_rank == 0) {
            std::fprintf(stderr, "Error: %s\n", ex.what());
        }
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
    int mpi_rank = 0;
#ifdef EM_ENABLE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
#endif
    const int exit_code = run_app(argc, argv, mpi_rank);
#ifdef EM_ENABLE_MPI
    MPI_Finalize();
#endif
    return exit_code;
}
