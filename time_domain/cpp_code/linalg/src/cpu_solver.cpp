#include "linalg/cpu_solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace linalg {

void CpuLinearSolver::factorize(const DenseMatrix<Real>& matrix, SymmetryHint hint) {
    if (!matrix.is_square() || matrix.empty()) {
        throw std::invalid_argument("CpuLinearSolver::factorize requires non-empty square matrix");
    }
    dim_ = matrix.rows();
    if (hint == SymmetryHint::SymmetricPositiveDefinite && try_cholesky(matrix)) {
        is_cholesky_ = true;
        return;
    }
    is_cholesky_ = false;
    factorize_lu(matrix);
}

bool CpuLinearSolver::try_cholesky(const DenseMatrix<Real>& matrix) {
    factors_.resize(dim_, dim_, Real{0});
    for (std::size_t i = 0; i < dim_; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = static_cast<double>(matrix(i, j));
            for (std::size_t k = 0; k < j; ++k) {
                sum -= static_cast<double>(factors_(i, k)) * static_cast<double>(factors_(j, k));
            }
            if (i == j) {
                if (!(sum > 0.0)) {
                    return false;
                }
                factors_(i, j) = static_cast<Real>(std::sqrt(sum));
            } else {
                factors_(i, j) = static_cast<Real>(sum / static_cast<double>(factors_(j, j)));
            }
        }
    }
    return true;
}

void CpuLinearSolver::factorize_lu(const DenseMatrix<Real>& matrix) {
    factors_ = matrix;
    pivots_.resize(dim_);
    for (std::size_t i = 0; i < dim_; ++i) {
        pivots_[i] = i;
    }

    for (std::size_t k = 0; k < dim_; ++k) {
        std::size_t pivot_row = k;
        double max_val = std::abs(static_cast<double>(factors_(k, k)));
        for (std::size_t i = k + 1; i < dim_; ++i) {
            double cand = std::abs(static_cast<double>(factors_(i, k)));
            if (cand > max_val) {
                max_val = cand;
                pivot_row = i;
            }
        }
        if (max_val == 0.0 || !std::isfinite(max_val)) {
            throw std::runtime_error("CpuLinearSolver: singular matrix encountered in LU");
        }
        if (pivot_row != k) {
            std::swap(pivots_[k], pivots_[pivot_row]);
            for (std::size_t j = 0; j < dim_; ++j) {
                std::swap(factors_(k, j), factors_(pivot_row, j));
            }
        }

        const double diag = static_cast<double>(factors_(k, k));
        for (std::size_t i = k + 1; i < dim_; ++i) {
            const double mult = static_cast<double>(factors_(i, k)) / diag;
            factors_(i, k) = static_cast<Real>(mult);
            for (std::size_t j = k + 1; j < dim_; ++j) {
                double val = static_cast<double>(factors_(i, j)) -
                             mult * static_cast<double>(factors_(k, j));
                factors_(i, j) = static_cast<Real>(val);
            }
        }
    }
}

std::vector<Real> CpuLinearSolver::solve(const std::vector<Real>& rhs) const {
    std::vector<Real> x = rhs;
    solve_in_place(x);
    return x;
}

void CpuLinearSolver::solve_in_place(std::vector<Real>& rhs_and_sol) const {
    if (dim_ == 0) {
        throw std::logic_error("CpuLinearSolver::solve called before factorize");
    }
    if (rhs_and_sol.size() != dim_) {
        throw std::invalid_argument("CpuLinearSolver::solve rhs size mismatch");
    }

    if (is_cholesky_) {
        // Forward substitution: L * y = b
        for (std::size_t i = 0; i < dim_; ++i) {
            double sum = static_cast<double>(rhs_and_sol[i]);
            for (std::size_t k = 0; k < i; ++k) {
                sum -= static_cast<double>(factors_(i, k)) * static_cast<double>(rhs_and_sol[k]);
            }
            rhs_and_sol[i] = static_cast<Real>(sum / static_cast<double>(factors_(i, i)));
        }
        // Back substitution: L^T * x = y
        for (std::size_t i = dim_; i-- > 0;) {
            double sum = static_cast<double>(rhs_and_sol[i]);
            for (std::size_t k = i + 1; k < dim_; ++k) {
                sum -= static_cast<double>(factors_(k, i)) * static_cast<double>(rhs_and_sol[k]);
            }
            rhs_and_sol[i] = static_cast<Real>(sum / static_cast<double>(factors_(i, i)));
        }
        return;
    }

    // Apply row permutation P * b
    std::vector<double> y(dim_);
    for (std::size_t i = 0; i < dim_; ++i) {
        y[i] = static_cast<double>(rhs_and_sol[pivots_[i]]);
    }
    // Forward substitution: L * y = P * b (unit diagonal L)
    for (std::size_t i = 0; i < dim_; ++i) {
        double sum = y[i];
        for (std::size_t k = 0; k < i; ++k) {
            sum -= static_cast<double>(factors_(i, k)) * y[k];
        }
        y[i] = sum;
    }
    // Back substitution: U * x = y
    for (std::size_t i = dim_; i-- > 0;) {
        double sum = y[i];
        for (std::size_t k = i + 1; k < dim_; ++k) {
            sum -= static_cast<double>(factors_(i, k)) * y[k];
        }
        y[i] = sum / static_cast<double>(factors_(i, i));
        rhs_and_sol[i] = static_cast<Real>(y[i]);
    }
}

void CpuMatrixOperator::gemv(const DenseMatrix<Real>& matrix,
                             const std::vector<Real>& x,
                             std::vector<Real>& y,
                             Real alpha,
                             Real beta) const {
    if (x.size() != matrix.cols()) {
        throw std::invalid_argument("CpuMatrixOperator::gemv x size mismatch");
    }
    if (y.size() != matrix.rows()) {
        y.assign(matrix.rows(), Real{0});
    }
    const std::size_t m = matrix.rows();
    const std::size_t n = matrix.cols();
    const double a = static_cast<double>(alpha);
    const double b = static_cast<double>(beta);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 64)
#endif
    for (std::size_t i = 0; i < m; ++i) {
        double dot = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            dot += static_cast<double>(matrix(i, j)) * static_cast<double>(x[j]);
        }
        const double prev = (b == 0.0) ? 0.0 : b * static_cast<double>(y[i]);
        y[i] = static_cast<Real>(a * dot + prev);
    }
}

void CpuMatrixOperator::symv(const DenseMatrix<Real>& sym_matrix,
                             const std::vector<Real>& x,
                             std::vector<Real>& y,
                             Real alpha,
                             Real beta) const {
    gemv(sym_matrix, x, y, alpha, beta);
}

}  // namespace linalg
