#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "mod_em/excitation.hpp"
#include "mod_em/mod_solver.hpp"
#include "mod_em/spatial_basis.hpp"
#include "mod_em/vec3.hpp"

namespace mod_em {

// Parsed simulation job specification loaded from a key=value config file.
struct JobConfig {
    std::string mesh_path;
    double wire_radius = 1e-3;

    // Source ("plane_wave" or "wire_voltage")
    std::string source_type = "plane_wave";
    Vec3 k_dir{0.0, 0.0, -1.0};
    Vec3 e0{1.0, 0.0, 0.0};
    Vec3 r_ref{0.0, 0.0, 0.0};

    bool port_by_index = false;
    std::size_t port_index = 0;
    Vec3 port_pos{0.0, 0.0, 0.0};
    double port_weight = 1.0;

    // Waveform
    std::string waveform = "gaussian";
    double amplitude = 1.0;
    double t0 = 20e-9;
    double sigma = 2e-9;
    double width_lm = 8.0;
    double center_freq = 100e6;
    double duration = 10e-9;
    std::string pulse_file;

    // Solver
    ModSolverOptions solver_opts;
    int threads = 0;  // <= 0 uses OpenMP runtime default

    // Outputs (basis function weights ONLY)
    std::string out_laguerre_csv;
    std::string out_laguerre_bin;
    std::string out_time_csv;
    double out_t_start = 0.0;
    double out_t_end = 50e-9;
    std::size_t out_n_times = 0;

    static JobConfig load_from_file(const std::string& path);

    std::shared_ptr<TemporalPulse> build_pulse() const;
    std::unique_ptr<ExcitationSource> build_source() const;
};

// Exports basis function expansion weights ONLY (CSV and binary formats).
class WeightsExporter {
  public:
    static void write_laguerre_csv(const std::string& path,
                                   const BasisSpace& space,
                                   const BasisWeightsResult& result);

    static void write_laguerre_binary(const std::string& path,
                                      const BasisSpace& space,
                                      const BasisWeightsResult& result);

    static void write_time_csv(const std::string& path,
                               const BasisSpace& space,
                               const BasisWeightsResult& result,
                               const std::vector<double>& times);
};

}  // namespace mod_em
