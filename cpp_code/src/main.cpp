#include "mod_em/geometry.hpp"
#include "mod_em/io.hpp"
#include "mod_em/mod_solver.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " --config <job.cfg> [overrides]\n"
              << "Overrides:\n"
              << "  --mesh <path>              Override input PEC mesh (.obj/.geo)\n"
              << "  --solver <name>            Linear solver backend (auto|cpu|lapack|cuda)\n"
              << "  --max-degree <I>           Maximum Laguerre degree\n"
              << "  --scale-s <s>              Laguerre scaling factor (<=0 for Appendix C s_opt)\n"
              << "  --out-laguerre-csv <path>  Output Laguerre basis weights CSV\n"
              << "  --out-laguerre-bin <path>  Output Laguerre basis weights binary\n"
              << "  --out-time-csv <path>      Output reconstructed basis current weights CSV\n"
              << "  --verbose                  Print solver summary\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string config_path;
        std::string mesh_override, solver_override, out_lag_csv, out_lag_bin, out_time_csv;
        int max_deg_override = -1;
        double scale_override = -1.0;
        bool has_scale_override = false;
        bool verbose = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto next_arg = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(std::string("Missing value after ") + flag);
                }
                return argv[++i];
            };

            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--config" || arg == "-c") {
                config_path = next_arg("--config");
            } else if (arg == "--mesh") {
                mesh_override = next_arg("--mesh");
            } else if (arg == "--solver") {
                solver_override = next_arg("--solver");
            } else if (arg == "--max-degree") {
                max_deg_override = std::stoi(next_arg("--max-degree"));
            } else if (arg == "--scale-s") {
                scale_override = std::stod(next_arg("--scale-s"));
                has_scale_override = true;
            } else if (arg == "--out-laguerre-csv") {
                out_lag_csv = next_arg("--out-laguerre-csv");
            } else if (arg == "--out-laguerre-bin") {
                out_lag_bin = next_arg("--out-laguerre-bin");
            } else if (arg == "--out-time-csv") {
                out_time_csv = next_arg("--out-time-csv");
            } else if (arg == "--verbose" || arg == "-v") {
                verbose = true;
            } else {
                throw std::invalid_argument("Unknown option: " + arg);
            }
        }

        if (config_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }

        mod_em::JobConfig cfg = mod_em::JobConfig::load_from_file(config_path);
        if (!mesh_override.empty()) cfg.mesh_path = mesh_override;
        if (!solver_override.empty()) cfg.solver_opts.linear_backend = solver_override;
        if (max_deg_override >= 0) cfg.solver_opts.max_degree = static_cast<std::size_t>(max_deg_override);
        if (has_scale_override) cfg.solver_opts.scale_s = scale_override;
        if (!out_lag_csv.empty()) cfg.out_laguerre_csv = out_lag_csv;
        if (!out_lag_bin.empty()) cfg.out_laguerre_bin = out_lag_bin;
        if (!out_time_csv.empty()) cfg.out_time_csv = out_time_csv;
        cfg.solver_opts.verbose = verbose;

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
