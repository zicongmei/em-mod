#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "linalg/linear_solver.hpp"

namespace linalg {

// GPU linear solver backed by NVIDIA cuSOLVER & cuBLAS (enabled with USE_CUDA=1).
class CudaLinearSolver final : public LinearSolver {
  public:
    CudaLinearSolver();
    ~CudaLinearSolver() override;

    CudaLinearSolver(const CudaLinearSolver&) = delete;
    CudaLinearSolver& operator=(const CudaLinearSolver&) = delete;

    std::string backend_name() const override { return "cuda"; }

    void factorize(const DenseMatrix<Real>& matrix,
                   SymmetryHint hint = SymmetryHint::SymmetricPositiveDefinite) override;

    std::vector<Real> solve(const std::vector<Real>& rhs) const override;
    void solve_in_place(std::vector<Real>& rhs_and_sol) const override;

    std::size_t dimension() const noexcept override { return dim_; }
    bool used_cholesky() const noexcept override { return is_cholesky_; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::size_t dim_ = 0;
    bool is_cholesky_ = false;
};

class CudaMatrixOperator final : public MatrixOperator {
  public:
    CudaMatrixOperator();
    ~CudaMatrixOperator() override;

    CudaMatrixOperator(const CudaMatrixOperator&) = delete;
    CudaMatrixOperator& operator=(const CudaMatrixOperator&) = delete;

    std::string backend_name() const override { return "cuda"; }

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

    std::unique_ptr<PreparedMatrix> prepare_symmetric(
        const DenseMatrix<Real>& sym_matrix) const override;

    void symv_prepared(const PreparedMatrix& prepared,
                       const DenseMatrix<Real>& fallback_matrix,
                       const std::vector<Real>& x,
                       std::vector<Real>& y,
                       Real alpha = Real{1},
                       Real beta = Real{0}) const override;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace linalg
