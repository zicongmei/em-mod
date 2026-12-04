#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "hob_em/hob_basis.hpp"
#include "hob_em/hob_geom.hpp"
#include "hob_em/hob_solver.hpp"
#include "hob_em/precision.hpp"
#include "hob_em/vec3.hpp"

namespace hob_em {

struct JobConfig {
    std::string mesh_path;
    Real weld_tol = EM_R(1e-9);
    int order_p = 2;
    int order_s = 2;

    Vec3 k_dir{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    Vec3 E0{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
    Vec3 r_ref{EM_R(0.0), EM_R(0.0), EM_R(0.0)};
    HobWaveType wave_type = HobWaveType::Unit;
    Real amplitude = EM_R(1.0);
    Real t0 = EM_R(0.0);
    Real sigma = EM_R(1e-9);

    double freq_start = 0.0;
    double freq_end = 0.0;
    double freq_step = 0.0;
    std::size_t num_freqs = 0;
    bool has_freq_start = false;
    bool has_freq_end = false;
    bool has_freq_step = false;
    bool has_num_freqs = false;
    std::vector<double> freq_list;

    HobConfig solver_cfg;

    std::string out_freq_csv = "weights_hob.csv";
    std::string out_current_msh;

    static JobConfig load_from_file(const std::string& path);

    std::vector<double> build_frequency_grid() const;
    HobSource build_source() const;
    HobConfig build_solver_config() const;
};

class HobExporter {
  public:
    static void write_weights_csv(const HobBasisSpace& basis,
                                  const HobSolution& sol,
                                  const std::string& path);

    static void write_current_msh(const QuadMesh& mesh,
                                  const HobBasisSpace& basis,
                                  const HobSolution& sol,
                                  const std::string& path);
};

}  // namespace hob_em
