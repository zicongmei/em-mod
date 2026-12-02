#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "linalg/dense_matrix.hpp"
#include "linalg/linear_solver.hpp"
#include "mod_em/constants.hpp"
#include "mod_em/excitation.hpp"
#include "mod_em/geometry.hpp"
#include "mod_em/integrals.hpp"
#include "mod_em/laguerre.hpp"
#include "mod_em/spatial_basis.hpp"

namespace mod_em {

struct ModSolverOptions {
    std::size_t max_degree = 60;
    double scale_s = 0.0;  // <= 0 selects Appendix C optimal s_opt automatically
    std::string linear_backend = "auto";  // "auto" | "cpu" | "lapack" | "cuda" | registered custom
    QuadratureOptions quadrature;
    bool verbose = false;
};

// Output container holding ONLY the solved basis function expansion weights u_{n,i}
// (plus reconstruction of time-domain basis current weights I_n(t) via Eq. 3.4).
// Far-field scattering patterns and visualization are intentionally excluded.
class BasisWeightsResult {
  public:
    BasisWeightsResult(std::size_t num_bases,
                       std::size_t max_degree,
                       double scale_s,
                       std::string backend_name,
                       bool used_cholesky);

    std::size_t num_bases() const noexcept { return num_bases_; }
    std::size_t max_degree() const noexcept { return max_degree_; }
    std::size_t num_degrees() const noexcept { return max_degree_ + 1; }
    double scale_s() const noexcept { return scale_s_; }
    const std::string& backend_name() const noexcept { return backend_name_; }
    bool used_cholesky() const noexcept { return used_cholesky_; }

    // Access Hertz vector potential Laguerre coefficient u_{n, i} [Eq. (3.1)].
    Real& weight(std::size_t basis_id, std::size_t degree_i) noexcept {
        return weights_(basis_id, degree_i);
    }
    const Real& weight(std::size_t basis_id, std::size_t degree_i) const noexcept {
        return weights_(basis_id, degree_i);
    }

    const linalg::DenseMatrix<Real>& weight_matrix() const noexcept { return weights_; }

    // Reconstruct time-domain basis current weight I_n(t) [Eq. (3.4)] at a single time.
    double evaluate_current(std::size_t basis_id, double time_t) const;

    // Reconstruct I_n(t_k) for all bases n = 0..N-1 and sample times t_0..t_{M-1}.
    // Returned matrix has shape N x M where entry (n, k) = I_n(t_k).
    linalg::DenseMatrix<Real> reconstruct_current_series(const std::vector<double>& times) const;

  private:
    std::size_t num_bases_ = 0;
    std::size_t max_degree_ = 0;
    double scale_s_ = 1.0e9;
    std::string backend_name_;
    bool used_cholesky_ = false;
    linalg::DenseMatrix<Real> weights_;  // N x (I + 1)
};

// Primary object-oriented TD-EFIE Marching-on-in-Degree solver implementing
// Mei et al. (IEEE TAP 2011) and Zicong Mei's Dissertation (Ch. 2-3, App. A-D).
class TdEfieModSolver {
  public:
    TdEfieModSolver(const ConductorMesh& mesh, ModSolverOptions options = ModSolverOptions{});

    // Inject custom linear solver / matrix operator instances directly (in addition to
    // selecting any registered backend via options.linear_backend).
    void set_linear_backend(std::unique_ptr<linalg::LinearSolver> solver,
                            std::unique_ptr<linalg::MatrixOperator> mat_op);

    const BasisSpace& basis_space() const noexcept { return space_; }
    const ModSolverOptions& options() const noexcept { return options_; }

    // Solve for basis function expansion weights u_{n, i} under the given excitation.
    BasisWeightsResult solve(const ExcitationSource& source) const;

    // Reference direct Eq. (3.18) marching (assembles per-lag A_k, B_k matrices explicitly)
    // used by verification tests to confirm mathematical identity with the fused algorithm.
    BasisWeightsResult solve_direct_reference(const ExcitationSource& source) const;

  private:
    const ConductorMesh& mesh_;
    BasisSpace space_;
    ModSolverOptions options_;
    std::unique_ptr<linalg::LinearSolver> custom_solver_;
    std::unique_ptr<linalg::MatrixOperator> custom_op_;

    double resolve_scale(const ExcitationSource& source) const;
    std::pair<std::unique_ptr<linalg::LinearSolver>, std::unique_ptr<linalg::MatrixOperator>>
    acquire_backend() const;
};

}  // namespace mod_em
