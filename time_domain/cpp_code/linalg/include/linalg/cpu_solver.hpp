#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "linalg/linear_solver.hpp"

namespace linalg {

// Pure C++17 dense solver using Cholesky (L L^T) for SPD systems with
// automatic fallback to Gaussian elimination with partial pivoting (PA = LU).
class CpuLinearSolver final : public LinearSolver {
  public:
    std::string backend_name() const override { return "cpu"; }

    void factorize(const DenseMatrix<Real>& matrix,
                   SymmetryHint hint = SymmetryHint::SymmetricPositiveDefinite) override;

    std::vector<Real> solve(const std::vector<Real>& rhs) const override;
    void solve_in_place(std::vector<Real>& rhs_and_sol) const override;

    std::size_t dimension() const noexcept override { return dim_; }
    bool used_cholesky() const noexcept override { return is_cholesky_; }

  private:
    bool try_cholesky(const DenseMatrix<Real>& matrix);
    void factorize_lu(const DenseMatrix<Real>& matrix);

    std::size_t dim_ = 0;
    bool is_cholesky_ = false;
    DenseMatrix<Real> factors_;
    std::vector<std::size_t> pivots_;
};

class CpuMatrixOperator final : public MatrixOperator {
  public:
    std::string backend_name() const override { return "cpu"; }

    void gemv(const DenseMatrix<Real>& matrix,
              const std::vector<Real>& x,
              std::vector<Real>& y,
              Real alpha = Real{1},
              Real beta = Real{0}) const override;

    void symv(const DenseMatrix<Real>& sym_matrix,
              const std::vector<Real>& x,
              std::vector<Real>& y,
              Real alpha = Real{1},
              Real beta = Real{0}) const override;
};

}  // namespace linalg
