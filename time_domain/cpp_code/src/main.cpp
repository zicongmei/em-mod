#include "mod_em/geometry.hpp"
#include "mod_em/io.hpp"
#include "mod_em/mod_solver.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " <job.cfg>\n"
              << "       " << prog << " --config <job.cfg>\n"
              << "All mesh (Gmsh .msh), excitation, solver, and output parameters "
              << "must be specified in the config file.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string config_path;
        if (argc == 2) {
            std::string arg = argv[1];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            }
            if (!arg.empty() && arg[0] == '-') {
                throw std::invalid_argument(
                    "Unknown option '" + arg +
                    "'. Pass only a config file; set all parameters inside the .cfg file.");
            }
            config_path = arg;
        } else if (argc == 3 &&
                   (std::string(argv[1]) == "--config" || std::string(argv[1]) == "-c")) {
            config_path = argv[2];
        } else {
            print_usage(argv[0]);
            return 1;
        }

        const mod_em::JobConfig cfg = mod_em::JobConfig::load_from_file(config_path);
#ifdef _OPENMP
        if (cfg.threads > 0) {
            omp_set_num_threads(cfg.threads);
        }
#endif

        const auto t_start = std::chrono::steady_clock::now();
        const mod_em::ConductorMesh mesh =
            mod_em::ConductorMesh::load_from_file(cfg.mesh_path, cfg.wire_radius);
        const mod_em::TdEfieModSolver solver(mesh, cfg.solver_opts);
        const auto source = cfg.build_source();
        const mod_em::BasisWeightsResult result = solver.solve(*source);
        const auto t_end = std::chrono::steady_clock::now();
        const double elapsed_s =
            std::chrono::duration<double>(t_end - t_start).count();

        if (!cfg.out_laguerre_csv.empty()) {
            mod_em::WeightsExporter::write_laguerre_csv(
                cfg.out_laguerre_csv, solver.basis_space(), result);
        }
        if (!cfg.out_laguerre_bin.empty()) {
            mod_em::WeightsExporter::write_laguerre_binary(
                cfg.out_laguerre_bin, solver.basis_space(), result);
        }
        if (!cfg.out_time_csv.empty() && cfg.out_n_times > 0) {
            std::vector<double> times(cfg.out_n_times);
            for (std::size_t k = 0; k < cfg.out_n_times; ++k) {
                double frac = (cfg.out_n_times > 1)
                                  ? static_cast<double>(k) / static_cast<double>(cfg.out_n_times - 1)
                                  : 0.0;
                times[k] = cfg.out_t_start + frac * (cfg.out_t_end - cfg.out_t_start);
            }
            mod_em::WeightsExporter::write_time_csv(
                cfg.out_time_csv, solver.basis_space(), result, times);
        }

        std::cout << "Solved PEC TD-EFIE MOD (C++ OOP): N=" << result.num_bases()
                  << " (RWG=" << solver.basis_space().num_rwg()
                  << ", WIRE=" << solver.basis_space().num_wire()
                  << ", JUNCTION=" << solver.basis_space().num_junction() << ")"
                  << ", I=" << result.max_degree()
                  << ", s=" << result.scale_s()
                  << ", backend=" << result.backend_name()
                  << (result.used_cholesky() ? "(Cholesky)" : "(LU)")
                  << ", Real=" << sizeof(mod_em::Real) * 8 << "-bit"
                  << ", elapsed=" << elapsed_s << "s\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
