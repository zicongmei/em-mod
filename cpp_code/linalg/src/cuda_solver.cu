#include "linalg/cuda_solver.hpp"

#ifdef LINALG_HAVE_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <stdexcept>
#include <string>

namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

inline void check_cusolver(cusolverStatus_t st, const char* msg) {
    if (st != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ": cuSOLVER status=" +
                                 std::to_string(static_cast<int>(st)));
    }
}

inline void check_cublas(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ": cuBLAS status=" +
                                 std::to_string(static_cast<int>(st)));
    }
}

inline cusolverStatus_t call_potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n,
                                       double* a, int lda, int* lwork) {
    return cusolverDnDpotrf_bufferSize(h, u, n, a, lda, lwork);
}
inline cusolverStatus_t call_potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n,
                                       float* a, int lda, int* lwork) {
    return cusolverDnSpotrf_bufferSize(h, u, n, a, lda, lwork);
}

inline cusolverStatus_t call_potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n,
                                   double* a, int lda, double* work, int lwork, int* info) {
    return cusolverDnDpotrf(h, u, n, a, lda, work, lwork, info);
}
inline cusolverStatus_t call_potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n,
                                   float* a, int lda, float* work, int lwork, int* info) {
    return cusolverDnSpotrf(h, u, n, a, lda, work, lwork, info);
}

inline cusolverStatus_t call_potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs,
                                   const double* a, int lda, double* b, int ldb, int* info) {
    return cusolverDnDpotrs(h, u, n, nrhs, a, lda, b, ldb, info);
}
inline cusolverStatus_t call_potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs,
                                   const float* a, int lda, float* b, int ldb, int* info) {
    return cusolverDnSpotrs(h, u, n, nrhs, a, lda, b, ldb, info);
}

inline cusolverStatus_t call_getrf_buf(cusolverDnHandle_t h, int m, int n,
                                       double* a, int lda, int* lwork) {
    return cusolverDnDgetrf_bufferSize(h, m, n, a, lda, lwork);
}
inline cusolverStatus_t call_getrf_buf(cusolverDnHandle_t h, int m, int n,
                                       float* a, int lda, int* lwork) {
    return cusolverDnSgetrf_bufferSize(h, m, n, a, lda, lwork);
}

inline cusolverStatus_t call_getrf(cusolverDnHandle_t h, int m, int n, double* a, int lda,
                                   double* work, int* ipiv, int* info) {
    return cusolverDnDgetrf(h, m, n, a, lda, work, ipiv, info);
}
inline cusolverStatus_t call_getrf(cusolverDnHandle_t h, int m, int n, float* a, int lda,
                                   float* work, int* ipiv, int* info) {
    return cusolverDnSgetrf(h, m, n, a, lda, work, ipiv, info);
}

inline cusolverStatus_t call_getrs(cusolverDnHandle_t h, cublasOperation_t op, int n, int nrhs,
                                   const double* a, int lda, const int* ipiv,
                                   double* b, int ldb, int* info) {
    return cusolverDnDgetrs(h, op, n, nrhs, a, lda, ipiv, b, ldb, info);
}
inline cusolverStatus_t call_getrs(cusolverDnHandle_t h, cublasOperation_t op, int n, int nrhs,
                                   const float* a, int lda, const int* ipiv,
                                   float* b, int ldb, int* info) {
    return cusolverDnSgetrs(h, op, n, nrhs, a, lda, ipiv, b, ldb, info);
}

inline cublasStatus_t call_gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                const double* alpha, const double* a, int lda,
                                const double* x, int incx, const double* beta,
                                double* y, int incy) {
    return cublasDgemv(h, op, m, n, alpha, a, lda, x, incx, beta, y, incy);
}
inline cublasStatus_t call_gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                const float* alpha, const float* a, int lda,
                                const float* x, int incx, const float* beta,
                                float* y, int incy) {
    return cublasSgemv(h, op, m, n, alpha, a, lda, x, incx, beta, y, incy);
}

}  // namespace

namespace linalg {

struct CudaLinearSolver::Impl {
    cusolverDnHandle_t handle = nullptr;
    Real* d_factors = nullptr;
    Real* d_work = nullptr;
    Real* d_b = nullptr;
    int* d_ipiv = nullptr;
    int* d_info = nullptr;
    int lwork = 0;

    Impl() { check_cusolver(cusolverDnCreate(&handle), "cusolverDnCreate"); }

    ~Impl() {
        release_buffers();
        if (handle) {
            cusolverDnDestroy(handle);
        }
    }

    void release_buffers() {
        if (d_factors) cudaFree(d_factors);
        if (d_work) cudaFree(d_work);
        if (d_b) cudaFree(d_b);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_info) cudaFree(d_info);
        d_factors = nullptr;
        d_work = nullptr;
        d_b = nullptr;
        d_ipiv = nullptr;
        d_info = nullptr;
        lwork = 0;
    }
};

CudaLinearSolver::CudaLinearSolver() : impl_(std::make_unique<Impl>()) {}
CudaLinearSolver::~CudaLinearSolver() = default;

void CudaLinearSolver::factorize(const DenseMatrix<Real>& matrix, SymmetryHint hint) {
    if (!matrix.is_square() || matrix.empty()) {
        throw std::invalid_argument("CudaLinearSolver::factorize requires non-empty square matrix");
    }
    impl_->release_buffers();
    dim_ = matrix.rows();
    const int n = static_cast<int>(dim_);
    std::vector<Real> col_major = matrix.to_column_major();

    check_cuda(cudaMalloc(&impl_->d_factors, dim_ * dim_ * sizeof(Real)), "cudaMalloc d_factors");
    check_cuda(cudaMalloc(&impl_->d_b, dim_ * sizeof(Real)), "cudaMalloc d_b");
    check_cuda(cudaMalloc(&impl_->d_info, sizeof(int)), "cudaMalloc d_info");

    int host_info = 0;
    if (hint == SymmetryHint::SymmetricPositiveDefinite) {
        check_cuda(cudaMemcpy(impl_->d_factors, col_major.data(),
                              dim_ * dim_ * sizeof(Real), cudaMemcpyHostToDevice),
                   "cudaMemcpy H2D");
        check_cusolver(call_potrf_buf(impl_->handle, CUBLAS_FILL_MODE_LOWER, n,
                                      impl_->d_factors, n, &impl_->lwork),
                       "potrf_bufferSize");
        check_cuda(cudaMalloc(&impl_->d_work, static_cast<std::size_t>(impl_->lwork) * sizeof(Real)),
                   "cudaMalloc d_work");
        check_cusolver(call_potrf(impl_->handle, CUBLAS_FILL_MODE_LOWER, n,
                                  impl_->d_factors, n, impl_->d_work, impl_->lwork, impl_->d_info),
                       "potrf");
        check_cuda(cudaMemcpy(&host_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost),
                   "cudaMemcpy info");
        if (host_info == 0) {
            is_cholesky_ = true;
            return;
        }
        cudaFree(impl_->d_work);
        impl_->d_work = nullptr;
    }

    is_cholesky_ = false;
    check_cuda(cudaMemcpy(impl_->d_factors, col_major.data(),
                          dim_ * dim_ * sizeof(Real), cudaMemcpyHostToDevice),
               "cudaMemcpy H2D LU");
    check_cuda(cudaMalloc(&impl_->d_ipiv, dim_ * sizeof(int)), "cudaMalloc d_ipiv");
    check_cusolver(call_getrf_buf(impl_->handle, n, n, impl_->d_factors, n, &impl_->lwork),
                   "getrf_bufferSize");
    check_cuda(cudaMalloc(&impl_->d_work, static_cast<std::size_t>(impl_->lwork) * sizeof(Real)),
               "cudaMalloc d_work LU");
    check_cusolver(call_getrf(impl_->handle, n, n, impl_->d_factors, n,
                              impl_->d_work, impl_->d_ipiv, impl_->d_info),
                   "getrf");
    check_cuda(cudaMemcpy(&host_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost),
               "cudaMemcpy info LU");
    if (host_info != 0) {
        throw std::runtime_error("CudaLinearSolver: getrf failed with info=" +
                                 std::to_string(host_info));
    }
}

std::vector<Real> CudaLinearSolver::solve(const std::vector<Real>& rhs) const {
    std::vector<Real> x = rhs;
    solve_in_place(x);
    return x;
}

void CudaLinearSolver::solve_in_place(std::vector<Real>& rhs_and_sol) const {
    if (dim_ == 0) {
        throw std::logic_error("CudaLinearSolver::solve called before factorize");
    }
    if (rhs_and_sol.size() != dim_) {
        throw std::invalid_argument("CudaLinearSolver::solve rhs size mismatch");
    }

    const int n = static_cast<int>(dim_);
    Real* d_b = impl_->d_b;
    check_cuda(cudaMemcpy(d_b, rhs_and_sol.data(), dim_ * sizeof(Real), cudaMemcpyHostToDevice),
               "cudaMemcpy rhs H2D");
    if (is_cholesky_) {
        check_cusolver(call_potrs(impl_->handle, CUBLAS_FILL_MODE_LOWER, n, 1,
                                  impl_->d_factors, n, d_b, n, impl_->d_info),
                       "potrs");
    } else {
        check_cusolver(call_getrs(impl_->handle, CUBLAS_OP_N, n, 1,
                                  impl_->d_factors, n, impl_->d_ipiv, d_b, n, impl_->d_info),
                       "getrs");
    }
    check_cuda(cudaMemcpy(rhs_and_sol.data(), d_b, dim_ * sizeof(Real), cudaMemcpyDeviceToHost),
               "cudaMemcpy sol D2H");
}

struct CudaMatrixOperator::Impl {
    cublasHandle_t handle = nullptr;
    Impl() { check_cublas(cublasCreate(&handle), "cublasCreate"); }
    ~Impl() {
        if (handle) cublasDestroy(handle);
    }
};

CudaMatrixOperator::CudaMatrixOperator() : impl_(std::make_unique<Impl>()) {}
CudaMatrixOperator::~CudaMatrixOperator() = default;

void CudaMatrixOperator::gemv(const DenseMatrix<Real>& matrix,
                              const std::vector<Real>& x,
                              std::vector<Real>& y,
                              Real alpha,
                              Real beta) const {
    if (x.size() != matrix.cols()) {
        throw std::invalid_argument("CudaMatrixOperator::gemv x size mismatch");
    }
    if (y.size() != matrix.rows()) {
        y.assign(matrix.rows(), Real{0});
    }
    const int n_cols = static_cast<int>(matrix.cols());
    const int m_rows = static_cast<int>(matrix.rows());

    Real *d_a = nullptr, *d_x = nullptr, *d_y = nullptr;
    check_cuda(cudaMalloc(&d_a, matrix.rows() * matrix.cols() * sizeof(Real)), "cudaMalloc d_a");
    check_cuda(cudaMalloc(&d_x, x.size() * sizeof(Real)), "cudaMalloc d_x");
    check_cuda(cudaMalloc(&d_y, y.size() * sizeof(Real)), "cudaMalloc d_y");

    check_cuda(cudaMemcpy(d_a, matrix.data(),
                          matrix.rows() * matrix.cols() * sizeof(Real), cudaMemcpyHostToDevice),
               "cudaMemcpy d_a");
    check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(Real), cudaMemcpyHostToDevice),
               "cudaMemcpy d_x");
    check_cuda(cudaMemcpy(d_y, y.data(), y.size() * sizeof(Real), cudaMemcpyHostToDevice),
               "cudaMemcpy d_y");

    check_cublas(call_gemv(impl_->handle, CUBLAS_OP_T, n_cols, m_rows,
                           &alpha, d_a, n_cols, d_x, 1, &beta, d_y, 1),
                 "cublas gemv");
    check_cuda(cudaMemcpy(y.data(), d_y, y.size() * sizeof(Real), cudaMemcpyDeviceToHost),
               "cudaMemcpy d_y");

    cudaFree(d_a);
    cudaFree(d_x);
    cudaFree(d_y);
}

void CudaMatrixOperator::symv(const DenseMatrix<Real>& sym_matrix,
                              const std::vector<Real>& x,
                              std::vector<Real>& y,
                              Real alpha,
                              Real beta) const {
    gemv(sym_matrix, x, y, alpha, beta);
}

namespace {

struct CudaPreparedMatrix final : public MatrixOperator::PreparedMatrix {
    std::size_t n = 0;
    Real* d_a = nullptr;
    Real* d_x = nullptr;
    Real* d_y = nullptr;

    ~CudaPreparedMatrix() override {
        if (d_a) cudaFree(d_a);
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
    }
};

}  // namespace

std::unique_ptr<MatrixOperator::PreparedMatrix> CudaMatrixOperator::prepare_symmetric(
    const DenseMatrix<Real>& sym_matrix) const {
    if (!sym_matrix.is_square() || sym_matrix.empty()) {
        return nullptr;
    }
    auto prep = std::make_unique<CudaPreparedMatrix>();
    prep->n = sym_matrix.rows();
    const std::size_t bytes = prep->n * prep->n * sizeof(Real);
    check_cuda(cudaMalloc(&prep->d_a, bytes), "cudaMalloc prepared d_a");
    check_cuda(cudaMalloc(&prep->d_x, prep->n * sizeof(Real)), "cudaMalloc prepared d_x");
    check_cuda(cudaMalloc(&prep->d_y, prep->n * sizeof(Real)), "cudaMalloc prepared d_y");
    check_cuda(cudaMemcpy(prep->d_a, sym_matrix.data(), bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy prepared d_a H2D");
    return prep;
}

void CudaMatrixOperator::symv_prepared(const PreparedMatrix& prepared,
                                       const DenseMatrix<Real>& fallback_matrix,
                                       const std::vector<Real>& x,
                                       std::vector<Real>& y,
                                       Real alpha,
                                       Real beta) const {
    const auto* cp = dynamic_cast<const CudaPreparedMatrix*>(&prepared);
    if (!cp || cp->n != x.size()) {
        symv(fallback_matrix, x, y, alpha, beta);
        return;
    }
    if (y.size() != cp->n) {
        y.assign(cp->n, Real{0});
    }
    const int n = static_cast<int>(cp->n);
    check_cuda(cudaMemcpy(cp->d_x, x.data(), cp->n * sizeof(Real), cudaMemcpyHostToDevice),
               "cudaMemcpy prepared d_x");
    if (beta != Real{0}) {
        check_cuda(cudaMemcpy(cp->d_y, y.data(), cp->n * sizeof(Real), cudaMemcpyHostToDevice),
                   "cudaMemcpy prepared d_y");
    }
    // Symmetric matrix: row-major == col-major, so OP_N / OP_T are identical.
    check_cublas(call_gemv(impl_->handle, CUBLAS_OP_N, n, n,
                           &alpha, cp->d_a, n, cp->d_x, 1, &beta, cp->d_y, 1),
                 "cublas symv_prepared");
    check_cuda(cudaMemcpy(y.data(), cp->d_y, cp->n * sizeof(Real), cudaMemcpyDeviceToHost),
               "cudaMemcpy prepared d_y D2H");
}

}  // namespace linalg

#endif  // LINALG_HAVE_CUDA
