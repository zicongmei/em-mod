#include "linalg/lapack_solver.hpp"

#include <stdexcept>
#include <string>

#ifdef LINALG_HAVE_LAPACK

extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs,
             const double* a, const int* lda, double* b, const int* ldb, int* info);
void dgetrf_(const int* m, const int* n, double* a, const int* lda, int* ipiv, int* info);
void dgetrs_(const char* trans, const int* n, const int* nrhs,
             const double* a, const int* lda, const int* ipiv,
             double* b, const int* ldb, int* info);
void dgemv_(const char* trans, const int* m, const int* n, const double* alpha,
            const double* a, const int* lda, const double* x, const int* incx,
            const double* beta, double* y, const int* incy);
void dsymv_(const char* uplo, const int* n, const double* alpha,
            const double* a, const int* lda, const double* x, const int* incx,
            const double* beta, double* y, const int* incy);

void spotrf_(const char* uplo, const int* n, float* a, const int* lda, int* info);
void spotrs_(const char* uplo, const int* n, const int* nrhs,
             const float* a, const int* lda, float* b, const int* ldb, int* info);
void sgetrf_(const int* m, const int* n, float* a, const int* lda, int* ipiv, int* info);
void sgetrs_(const char* trans, const int* n, const int* nrhs,
             const float* a, const int* lda, const int* ipiv,
             float* b, const int* ldb, int* info);
void sgemv_(const char* trans, const int* m, const int* n, const float* alpha,
            const float* a, const int* lda, const float* x, const int* incx,
            const float* beta, float* y, const int* incy);
void ssymv_(const char* uplo, const int* n, const float* alpha,
            const float* a, const int* lda, const float* x, const int* incx,
            const float* beta, float* y, const int* incy);
}

namespace {

inline void call_potrf(char uplo, int n, double* a, int lda, int& info) {
    dpotrf_(&uplo, &n, a, &lda, &info);
}
inline void call_potrf(char uplo, int n, float* a, int lda, int& info) {
    spotrf_(&uplo, &n, a, &lda, &info);
}

inline void call_potrs(char uplo, int n, int nrhs, const double* a, int lda,
                       double* b, int ldb, int& info) {
    dpotrs_(&uplo, &n, &nrhs, a, &lda, b, &ldb, &info);
}
inline void call_potrs(char uplo, int n, int nrhs, const float* a, int lda,
                       float* b, int ldb, int& info) {
    spotrs_(&uplo, &n, &nrhs, a, &lda, b, &ldb, &info);
}

inline void call_getrf(int m, int n, double* a, int lda, int* ipiv, int& info) {
    dgetrf_(&m, &n, a, &lda, ipiv, &info);
}
inline void call_getrf(int m, int n, float* a, int lda, int* ipiv, int& info) {
    sgetrf_(&m, &n, a, &lda, ipiv, &info);
}

inline void call_getrs(char trans, int n, int nrhs, const double* a, int lda,
                       const int* ipiv, double* b, int ldb, int& info) {
    dgetrs_(&trans, &n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
}
inline void call_getrs(char trans, int n, int nrhs, const float* a, int lda,
                       const int* ipiv, float* b, int ldb, int& info) {
    sgetrs_(&trans, &n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
}

inline void call_gemv(char trans, int m, int n, double alpha, const double* a, int lda,
                      const double* x, int incx, double beta, double* y, int incy) {
    dgemv_(&trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy);
}
inline void call_gemv(char trans, int m, int n, float alpha, const float* a, int lda,
                      const float* x, int incx, float beta, float* y, int incy) {
    sgemv_(&trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy);
}

inline void call_symv(char uplo, int n, double alpha, const double* a, int lda,
                      const double* x, int incx, double beta, double* y, int incy) {
    dsymv_(&uplo, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy);
}
inline void call_symv(char uplo, int n, float alpha, const float* a, int lda,
                      const float* x, int incx, float beta, float* y, int incy) {
    ssymv_(&uplo, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy);
}

}  // namespace

namespace linalg {

void LapackLinearSolver::factorize(const DenseMatrix<Real>& matrix, SymmetryHint hint) {
    if (!matrix.is_square() || matrix.empty()) {
        throw std::invalid_argument("LapackLinearSolver::factorize requires non-empty square matrix");
    }
    dim_ = matrix.rows();
    const int n = static_cast<int>(dim_);
    int info = 0;

    if (hint == SymmetryHint::SymmetricPositiveDefinite) {
        col_major_factors_ = matrix.to_column_major();
        call_potrf('L', n, col_major_factors_.data(), n, info);
        if (info == 0) {
            is_cholesky_ = true;
            ipiv_.clear();
            return;
        }
    }

    is_cholesky_ = false;
    col_major_factors_ = matrix.to_column_major();
    ipiv_.assign(dim_, 0);
    call_getrf(n, n, col_major_factors_.data(), n, ipiv_.data(), info);
    if (info != 0) {
        throw std::runtime_error("LapackLinearSolver: getrf failed with info=" +
                                 std::to_string(info));
    }
}

std::vector<Real> LapackLinearSolver::solve(const std::vector<Real>& rhs) const {
    std::vector<Real> x = rhs;
    solve_in_place(x);
    return x;
}

void LapackLinearSolver::solve_in_place(std::vector<Real>& rhs_and_sol) const {
    if (dim_ == 0) {
        throw std::logic_error("LapackLinearSolver::solve called before factorize");
    }
    if (rhs_and_sol.size() != dim_) {
        throw std::invalid_argument("LapackLinearSolver::solve rhs size mismatch");
    }

    const int n = static_cast<int>(dim_);
    int info = 0;
    if (is_cholesky_) {
        call_potrs('L', n, 1, col_major_factors_.data(), n, rhs_and_sol.data(), n, info);
    } else {
        call_getrs('N', n, 1, col_major_factors_.data(), n, ipiv_.data(),
                   rhs_and_sol.data(), n, info);
    }
    if (info != 0) {
        throw std::runtime_error("LapackLinearSolver: triangular solve failed with info=" +
                                 std::to_string(info));
    }
}

void BlasMatrixOperator::gemv(const DenseMatrix<Real>& matrix,
                              const std::vector<Real>& x,
                              std::vector<Real>& y,
                              Real alpha,
                              Real beta) const {
    if (x.size() != matrix.cols()) {
        throw std::invalid_argument("BlasMatrixOperator::gemv x size mismatch");
    }
    if (y.size() != matrix.rows()) {
        y.assign(matrix.rows(), Real{0});
    }
    // Row-major M x N matrix A is identical in memory to column-major N x M matrix A^T.
    // Hence A * x == (A^T)^T * x, invoked via BLAS gemv('T', cols, rows, ...).
    const int n_cols = static_cast<int>(matrix.cols());
    const int m_rows = static_cast<int>(matrix.rows());
    call_gemv('T', n_cols, m_rows, alpha, matrix.data(), n_cols,
              x.data(), 1, beta, y.data(), 1);
}

void BlasMatrixOperator::symv(const DenseMatrix<Real>& sym_matrix,
                              const std::vector<Real>& x,
                              std::vector<Real>& y,
                              Real alpha,
                              Real beta) const {
    if (!sym_matrix.is_square() || x.size() != sym_matrix.cols()) {
        throw std::invalid_argument("BlasMatrixOperator::symv dimension mismatch");
    }
    if (y.size() != sym_matrix.rows()) {
        y.assign(sym_matrix.rows(), Real{0});
    }
    // For symmetric matrix A, row-major and column-major layouts are identical.
    const int n = static_cast<int>(sym_matrix.rows());
    call_symv('U', n, alpha, sym_matrix.data(), n, x.data(), 1, beta, y.data(), 1);
}

}  // namespace linalg

#endif  // LINALG_HAVE_LAPACK
