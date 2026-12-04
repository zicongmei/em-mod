#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "fd_em/basis.hpp"
#include "fd_em/fd_solver.hpp"
#include "fd_em/vec3.hpp"

namespace fd_em {

// Parsed frequency-domain simulation job specification loaded from a .cfg file.
struct JobConfig {
    std::string mesh_path;
    Real wire_radius = EM_R(1e-3);
    Real weld_tol = EM_R(1e-9);

    // Source configuration
    SourceType src_type = SourceType::PlaneWave;
    Vec3 k_dir{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    Vec3 E0{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
    Vec3 r_ref{};

    int port_basis_idx = -1;
    bool has_port_pos = false;
    Vec3 port_pos{};
    Real port_weight = EM_R(1.0);
    Real port_len = EM_R(0.0);
    Vec3 port_dir{EM_R(0.0), EM_R(0.0), EM_R(1.0)};

    // Waveform / spectrum configuration
    WaveType wave_type = WaveType::Unit;
    Real amplitude = EM_R(1.0);
    Real t0 = EM_R(0.0);
    Real sigma = EM_R(1e-9);

    // Frequency range configuration
    double freq_start = 0.0;
    double freq_end = 0.0;
    double freq_step = 0.0;
    std::size_t num_freqs = 0;
    bool has_freq_start = false;
    bool has_freq_end = false;
    bool has_freq_step = false;
    bool has_num_freqs = false;
    std::vector<double> freq_list;

    // Solver configuration
    FdSolverConfig solver_cfg;

    // Output CSV path
    std::string out_freq_csv = "weights_freq.csv";

    static JobConfig load_from_file(const std::string& path);

    std::vector<double> build_frequency_grid() const;
    FdSource build_source(const BasisSpace& basis) const;
};

// Exports frequency-sweep complex basis currents I_n(f) in exact em-fd CSV format.
class WeightsExporter {
  public:
    static void write_csv(const BasisSpace& basis,
                          const FdSolution& sol,
                          const std::string& path);
};

}  // namespace fd_em
