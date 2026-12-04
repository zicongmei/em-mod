#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "hob_em/hob_basis.hpp"
#include "hob_em/hob_geom.hpp"
#include "hob_em/precision.hpp"
#include "hob_em/vec3.hpp"

namespace hob_em {

enum class HobWaveType : int {
    Unit = 0,
    Gaussian = 1
};

enum class HobBackend : int {
    Auto = 0,
    Cpu = 1,
    Lapack = 2,
    Cuda = 3
};

enum class HobStorageMode : int {
    InCore = 0,
    OutOfCore = 1
};

struct HobSource {
    Vec3 k_hat{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    Vec3 E0{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
    Vec3 r_ref{EM_R(0.0), EM_R(0.0), EM_R(0.0)};
    HobWaveType wave_type = HobWaveType::Unit;
    Real amplitude = EM_R(1.0);
    Real t0 = EM_R(0.0);
    Real sigma = EM_R(1e-9);

    Complex spectrum(double freq_hz) const noexcept;
};

struct HobConfig {
    std::vector<double> freqs_hz;

    // Quadrature orders per 1D axis (0 = auto based on basis order)
    int quad_self_outer = 0;  // default max(order + 2, 5)
    int quad_self_duffy = 0;  // default max(order + 2, 5)
    int quad_touch = 0;       // default max(order + 4, 7) for touching quads
    int quad_near = 0;        // default max(order + 2, 5) for close quads
    int quad_far = 0;         // default max(order + 1, 3) for far quads
    Real near_ratio = EM_R(2.5);

    HobBackend backend = HobBackend::Auto;
    HobStorageMode storage = HobStorageMode::InCore;
    std::string ooc_dir = "/tmp/em_hob_ooc";
    std::size_t ooc_slab_cols = 0;    // 0 = auto from ooc_max_mem_gib
    double ooc_max_mem_gib = 0.0;     // 0 = default (6.0 GiB)
    bool ooc_keep_files = false;      // false = delete slab files after solve

    int num_threads = 0;
    bool verbose = true;
};

struct HobSolution {
    std::size_t num_basis = 0;
    std::size_t num_freqs = 0;
    std::vector<double> freqs_hz;
    std::vector<Complex> I_sol;  // [num_freqs * num_basis]
    std::string backend_used;
    std::string precision_used;
    std::string storage_used;
    std::size_t ooc_num_slabs = 0;
    std::size_t ooc_slab_cols = 0;
    double time_assemble = 0.0;
    double time_solve = 0.0;
    double time_ooc_io = 0.0;
    double time_total = 0.0;

    const Complex* weights_at(std::size_t freq_idx) const noexcept {
        return I_sol.data() + freq_idx * num_basis;
    }
};

// Frequency-Domain Sarkar Higher-Order Basis (HOB) EFIE Method of Moments solver.
class HobEfieSolver {
  public:
    HobEfieSolver(const QuadMesh& mesh, const HobBasisSpace& basis);

    HobSolution solve_sweep(const HobSource& src, const HobConfig& cfg) const;

    // Evaluate complex surface current density J_s(r_c) [A/m] at each quad
    // centroid (p=0, s=0) for frequency index `freq_idx`.
    // Returns 3 * mesh.num_quads entries (interleaved Jx, Jy, Jz per quad).
    std::vector<Complex> eval_centroid_currents(const HobSolution& sol,
                                                std::size_t freq_idx) const;

    static std::vector<Complex> eval_centroid_currents(
        const QuadMesh& mesh,
        const HobBasisSpace& basis,
        const HobSolution& sol,
        std::size_t freq_idx);

  private:
    const QuadMesh& mesh_;
    const HobBasisSpace& basis_;
};

}  // namespace hob_em
