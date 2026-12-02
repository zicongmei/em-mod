#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "linalg/dense_matrix.hpp"
#include "linalg/precision.hpp"

namespace linalg {

enum class SymmetryHint {
    General,
    SymmetricPositiveDefinite,
};

// Abstract interface for factorize-once / solve-many dense linear solvers.
// Implementations can wrap native CPU code, LAPACK, CUDA cuSOLVER, or custom solvers.
class LinearSolver {
  public:
    virtual ~LinearSolver() = default;

    virtual std::string backend_name() const = 0;

    // Factorize A (n x n). May use Cholesky when hint == SymmetricPositiveDefinite,
    // automatically falling back to LU with partial pivoting if not numerically SPD.
    virtual void factorize(const DenseMatrix<Real>& matrix,
                           SymmetryHint hint = SymmetryHint::SymmetricPositiveDefinite) = 0;

    // Solve A * x = b using the stored factorization.
    virtual std::vector<Real> solve(const std::vector<Real>& rhs) const = 0;

    // Solve in-place: overwrites rhs_and_sol with solution x.
    virtual void solve_in_place(std::vector<Real>& rhs_and_sol) const = 0;

    virtual std::size_t dimension() const noexcept = 0;
    virtual bool used_cholesky() const noexcept = 0;
};

// Abstract interface for dense matrix-vector operations (y = alpha * A * x + beta * y).
class MatrixOperator {
  public:
    // Optional opaque handle for device-resident / pre-packed symmetric matrices
    // reused across many symv calls (e.g., alpha/beta on GPU VRAM).
    class PreparedMatrix {
      public:
        virtual ~PreparedMatrix() = default;
    };

    virtual ~MatrixOperator() = default;

    virtual std::string backend_name() const = 0;

    virtual void gemv(const DenseMatrix<Real>& matrix,
                      const std::vector<Real>& x,
                      std::vector<Real>& y,
                      Real alpha = Real{1},
                      Real beta = Real{0}) const = 0;

    virtual void symv(const DenseMatrix<Real>& sym_matrix,
                      const std::vector<Real>& x,
                      std::vector<Real>& y,
                      Real alpha = Real{1},
                      Real beta = Real{0}) const = 0;

    // Optional hook to pre-upload/prepare a symmetric matrix once. Default
    // returns nullptr so existing CPU/LAPACK/custom operators need no changes.
    virtual std::unique_ptr<PreparedMatrix> prepare_symmetric(
        const DenseMatrix<Real>& /*sym_matrix*/) const {
        return nullptr;
    }

    virtual void symv_prepared(const PreparedMatrix& /*prepared*/,
                               const DenseMatrix<Real>& fallback_matrix,
                               const std::vector<Real>& x,
                               std::vector<Real>& y,
                               Real alpha = Real{1},
                               Real beta = Real{0}) const {
        symv(fallback_matrix, x, y, alpha, beta);
    }
};

// Factory and extensibility registry so users can pick built-in backends
// ("auto", "cpu", "lapack", "cuda") or register their own custom backends at runtime.
class BackendRegistry {
  public:
    using SolverCreator = std::function<std::unique_ptr<LinearSolver>()>;
    using OperatorCreator = std::function<std::unique_ptr<MatrixOperator>()>;

    static BackendRegistry& instance();

    void register_backend(const std::string& name,
                          SolverCreator solver_creator,
                          OperatorCreator operator_creator);

    bool has_backend(const std::string& name) const;
    std::vector<std::string> available_backends() const;

    std::unique_ptr<LinearSolver> create_solver(const std::string& name = "auto") const;
    std::unique_ptr<MatrixOperator> create_operator(const std::string& name = "auto") const;

  private:
    BackendRegistry();

    struct Entry {
        std::string name;
        SolverCreator make_solver;
        OperatorCreator make_operator;
    };

    std::vector<Entry> entries_;
    std::string resolve_auto() const;
};

}  // namespace linalg
