#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "fd_em/basis.hpp"
#include "fd_em/geometry.hpp"
#include "fd_em/precision.hpp"
#include "fd_em/vec3.hpp"

namespace fd_em {

enum class SourceType {
    PlaneWave = 0,
    WireVoltage = 1,
};

enum class WaveType {
    Unit = 0,      // Unit harmonic transfer function: E(w) = amplitude
    Gaussian = 1,  // FT of A*exp(-0.5*((t-t0)/sigma)^2)
};

enum class SolverBackend {
    Auto = 0,
    Cpu = 1,
    Lapack = 2,
    Cuda = 3,
};

struct FdSource {
    SourceType type = SourceType::PlaneWave;
    // Plane wave parameters
    Vec3 k_hat{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    Vec3 E0{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
    Vec3 r_ref{};
    // Wire / junction delta-gap voltage port
    int port_basis_idx = -1;
    Real port_weight = EM_R(1.0);
    // Optional pulse spectrum weighting
    WaveType wave_type = WaveType::Unit;
    Real amplitude = EM_R(1.0);
    Real t0 = EM_R(0.0);
    Real sigma = EM_R(1e-9);

    Complex spectrum(double freq_hz) const noexcept;
};

struct FdSolverConfig {
    std::vector<double> freqs_hz;

    // 3-tier quadrature defaults matching freq_domain/rwg/c_code identically
    int quad_tri_near = 16;   // 4x4 Stroud conical + Wilton 1/R extraction
    int quad_tri_mid = 7;     // 7-pt Dunavant
    int quad_tri_far = 3;     // 3-pt Dunavant
    Real near_ratio = EM_R(2.0);
    Real mid_ratio = EM_R(5.0);
    int quad_wire_near = 12;
    int quad_wire_far = 4;
    int quad_junc_duffy = 8;

    SolverBackend backend = SolverBackend::Auto;
    int num_threads = 0;  // 0 = OpenMP default
    bool verbose = true;
};

struct FdSolution {
    std::size_t num_basis = 0;
    std::size_t num_freqs = 0;
    std::vector<double> freqs_hz;
    std::vector<Complex> I_sol;  // [num_freqs * num_basis]
    std::string backend_used;
    std::string precision_used;
    double time_assemble = 0.0;
    double time_solve = 0.0;
    double time_total = 0.0;

    const Complex* freq_slice(std::size_t fi) const noexcept {
        return I_sol.data() + fi * num_basis;
    }
};

// Frequency-domain RWG + thin-wire + wire-surface junction EFIE MoM solver.
class FdEfieSolver {
  public:
    static FdSolution solve_sweep(const ConductorMesh& mesh,
                                  const BasisSpace& basis,
                                  const FdSource& src,
                                  const FdSolverConfig& cfg);
};

}  // namespace fd_em
