#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "linalg/linear_solver.hpp"

namespace linalg {

// LAPACK/BLAS linear solver backend using Cholesky (dpotrf/spotrf + dpotrs/spotrs)
// with automatic fallback to LU (dgetrf/sgetrf + dgetrs/sgetrs).
class LapackLinearSolver final : public LinearSolver {
  public:
    std::string backend_name() const override { return "lapack"; }

    void factorize(const DenseMatrix<Real>& matrix,
                   SymmetryHint hint = SymmetryHint::SymmetricPositiveDefinite) override;

    std::vector<Real> solve(const std::vector<Real>& rhs) const override;
    void solve_in_place(std::vector<Real>& rhs_and_sol) const override;

    std::size_t dimension() const noexcept override { return dim_; }
    bool used_cholesky() const noexcept override { return is_cholesky_; }

  private:
    std::size_t dim_ = 0;
    bool is_cholesky_ = false;
    std::vector<Real> col_major_factors_;
    std::vector<int> ipiv_;
};

class BlasMatrixOperator final : public MatrixOperator {
  public:
    std::string backend_name() const override { return "lapack"; }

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
