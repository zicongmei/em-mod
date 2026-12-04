#include "hob_em/hob_basis.hpp"
#include "hob_em/hob_geom.hpp"
#include "hob_em/hob_io.hpp"
#include "hob_em/hob_solver.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#ifdef EM_ENABLE_MPI
#include <mpi.h>
#endif

namespace {

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s <sweep.cfg>   (Sarkar HOBs C++17, compiled precision: %s)\n"
        "       %s --config <sweep.cfg>\n",
        prog, hob_em::kRealName, prog);
}

int run_app(int argc, char** argv, int mpi_rank) {
    const char* config_path = nullptr;
    if (argc == 2) {
        if (std::strcmp(argv[1], "--help") == 0 ||
            std::strcmp(argv[1], "-h") == 0) {
            if (mpi_rank == 0) print_usage(argv[0]);
            return 0;
        }
        if (argv[1][0] == '-') {
            if (mpi_rank == 0) print_usage(argv[0]);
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
        const hob_em::JobConfig cfg = hob_em::JobConfig::load_from_file(config_path);
        if (cfg.mesh_path.empty()) {
            if (mpi_rank == 0) {
                std::fprintf(
                    stderr,
                    "Error: config '%s' must specify 'mesh = <quad.msh|quad.obj>'.\n",
                    config_path);
            }
            return 1;
        }

        const hob_em::HobConfig solver_cfg = cfg.build_solver_config();
        const hob_em::QuadMesh mesh =
            hob_em::QuadMesh::load(cfg.mesh_path, cfg.weld_tol);
        const hob_em::HobBasisSpace basis =
            hob_em::HobBasisSpace::build(mesh, cfg.order_p, cfg.order_s);

        if (solver_cfg.verbose && mpi_rank == 0) {
            std::printf(
                "[em-hob-cpp] mesh='%s': verts=%zu, quads=%zu, area=%.2f m^2, "
                "avg_edge=%.3f m, max_edge=%.3f m\n",
                cfg.mesh_path.c_str(), mesh.num_verts(), mesh.num_quads(),
                static_cast<double>(mesh.total_area()),
                static_cast<double>(mesh.avg_edge()),
                static_cast<double>(mesh.max_edge()));
            std::printf(
                "[em-hob-cpp] HOB basis: order=(%d,%d), N=%zu (edge=%zu, "
                "interior=%zu), dense Z=%.2f GiB\n",
                cfg.order_p, cfg.order_s, basis.num_total(),
                basis.num_edge_basis(), basis.num_interior_basis(),
                static_cast<double>(basis.num_total()) *
                    static_cast<double>(basis.num_total()) *
                    static_cast<double>(sizeof(hob_em::Complex)) /
                    (1024.0 * 1024.0 * 1024.0));
            std::fflush(stdout);
        }

        const hob_em::HobSource src = cfg.build_source();
        const hob_em::HobEfieSolver solver(mesh, basis);
        const hob_em::HobSolution sol = solver.solve_sweep(src, solver_cfg);

        if (mpi_rank == 0) {
            if (!cfg.out_freq_csv.empty()) {
                hob_em::HobExporter::write_weights_csv(basis, sol,
                                                       cfg.out_freq_csv);
                if (solver_cfg.verbose) {
                    std::printf("[em-hob-cpp] wrote HOB weights -> %s\n",
                                cfg.out_freq_csv.c_str());
                }
            }
            if (!cfg.out_current_msh.empty()) {
                hob_em::HobExporter::write_current_msh(mesh, basis, sol,
                                                       cfg.out_current_msh);
                if (solver_cfg.verbose) {
                    std::printf("[em-hob-cpp] wrote Gmsh current view -> %s\n",
                                cfg.out_current_msh.c_str());
                }
            }
        }
    } catch (const std::exception& ex) {
        if (mpi_rank == 0) {
            std::fprintf(stderr, "Error: %s\n", ex.what());
        }
        return 1;
    }

    return 0;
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
