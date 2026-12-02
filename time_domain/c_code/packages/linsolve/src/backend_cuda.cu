#ifdef EM_LS_ENABLE_CUDA

#include "em_linsolve.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <limits.h>
#include <stdlib.h>

#if EM_USE_FLOAT
#define CU_POTRF_BUFSIZE cusolverDnSpotrf_bufferSize
#define CU_POTRF         cusolverDnSpotrf
#define CU_POTRS         cusolverDnSpotrs
#define CU_GETRF_BUFSIZE cusolverDnSgetrf_bufferSize
#define CU_GETRF         cusolverDnSgetrf
#define CU_GETRS         cusolverDnSgetrs
#define CU_SYMV          cublasSsymv
#define CU_GEMV          cublasSgemv
#else
#define CU_POTRF_BUFSIZE cusolverDnDpotrf_bufferSize
#define CU_POTRF         cusolverDnDpotrf
#define CU_POTRS         cusolverDnDpotrs
#define CU_GETRF_BUFSIZE cusolverDnDgetrf_bufferSize
#define CU_GETRF         cusolverDnDgetrf
#define CU_GETRS         cusolverDnDgetrs
#define CU_SYMV          cublasDsymv
#define CU_GEMV          cublasDgemv
#endif

typedef struct {
    int n;
    em_ls_matrix_kind_t kind;
    int used_cholesky;
    cusolverDnHandle_t handle;
    em_ls_real_t *d_A;
    em_ls_real_t *d_b;
    em_ls_real_t *d_work;
    int lwork;
    int *d_ipiv;
    int *d_info;
} cuda_solver_t;

typedef struct {
    int n;
    int is_symmetric;
    cublasHandle_t handle;
    em_ls_real_t *d_M;
    em_ls_real_t *d_x;
    em_ls_real_t *d_y;
} cuda_matop_t;

static int cuda_is_available(void) {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) ? 1 : 0;
}

static int cuda_solver_create(size_t n, em_ls_matrix_kind_t kind, void **impl) {
    if (n > (size_t)INT_MAX) return EM_LS_ERR_INVALID_ARG;
    cuda_solver_t *s = (cuda_solver_t *)calloc(1, sizeof(*s));
    if (!s) return EM_LS_ERR_ALLOC;
    s->n = (int)n;
    s->kind = kind;

    if (cusolverDnCreate(&s->handle) != CUSOLVER_STATUS_SUCCESS) {
        free(s);
        return EM_LS_ERR_BACKEND;
    }

    size_t nn_bytes = n * n * sizeof(em_ls_real_t);
    size_t n_bytes = n * sizeof(em_ls_real_t);
    if (cudaMalloc((void **)&s->d_A, nn_bytes) != cudaSuccess ||
        cudaMalloc((void **)&s->d_b, n_bytes) != cudaSuccess ||
        cudaMalloc((void **)&s->d_ipiv, n * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **)&s->d_info, sizeof(int)) != cudaSuccess) {
        cudaFree(s->d_A);
        cudaFree(s->d_b);
        cudaFree(s->d_ipiv);
        cudaFree(s->d_info);
        cusolverDnDestroy(s->handle);
        free(s);
        return EM_LS_ERR_ALLOC;
    }

    int lwork_potrf = 0, lwork_getrf = 0;
    CU_POTRF_BUFSIZE(s->handle, CUBLAS_FILL_MODE_LOWER, s->n, s->d_A, s->n,
                     &lwork_potrf);
    CU_GETRF_BUFSIZE(s->handle, s->n, s->n, s->d_A, s->n, &lwork_getrf);
    s->lwork = (lwork_potrf > lwork_getrf) ? lwork_potrf : lwork_getrf;
    if (s->lwork < 1) s->lwork = 1;
    if (cudaMalloc((void **)&s->d_work, (size_t)s->lwork * sizeof(em_ls_real_t)) !=
        cudaSuccess) {
        cudaFree(s->d_A);
        cudaFree(s->d_b);
        cudaFree(s->d_ipiv);
        cudaFree(s->d_info);
        cusolverDnDestroy(s->handle);
        free(s);
        return EM_LS_ERR_ALLOC;
    }

    *impl = s;
    return EM_LS_OK;
}

static int cuda_solver_factorize(void *impl, const em_ls_real_t *A_colmajor) {
    cuda_solver_t *s = (cuda_solver_t *)impl;
    size_t nn_bytes = (size_t)s->n * (size_t)s->n * sizeof(em_ls_real_t);
    int h_info = 0;

    if (cudaMemcpy(s->d_A, A_colmajor, nn_bytes, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        return EM_LS_ERR_BACKEND;
    }

    if (s->kind == EM_LS_SYMMETRIC_PD) {
        cusolverStatus_t st =
            CU_POTRF(s->handle, CUBLAS_FILL_MODE_LOWER, s->n, s->d_A, s->n,
                     s->d_work, s->lwork, s->d_info);
        if (st == CUSOLVER_STATUS_SUCCESS &&
            cudaMemcpy(&h_info, s->d_info, sizeof(int),
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
            h_info == 0) {
            s->used_cholesky = 1;
            return EM_LS_OK;
        }
        if (cudaMemcpy(s->d_A, A_colmajor, nn_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            return EM_LS_ERR_BACKEND;
        }
    }

    s->used_cholesky = 0;
    if (CU_GETRF(s->handle, s->n, s->n, s->d_A, s->n, s->d_work, s->d_ipiv,
                 s->d_info) != CUSOLVER_STATUS_SUCCESS) {
        return EM_LS_ERR_BACKEND;
    }
    if (cudaMemcpy(&h_info, s->d_info, sizeof(int), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        return EM_LS_ERR_BACKEND;
    }
    if (h_info > 0) return EM_LS_ERR_SINGULAR;
    return (h_info == 0) ? EM_LS_OK : EM_LS_ERR_BACKEND;
}

static int cuda_solver_solve(void *impl, const em_ls_real_t *rhs,
                             em_ls_real_t *x) {
    cuda_solver_t *s = (cuda_solver_t *)impl;
    size_t n_bytes = (size_t)s->n * sizeof(em_ls_real_t);
    int h_info = 0;

    if (cudaMemcpy(s->d_b, rhs, n_bytes, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        return EM_LS_ERR_BACKEND;
    }

    cusolverStatus_t st;
    if (s->used_cholesky) {
        st = CU_POTRS(s->handle, CUBLAS_FILL_MODE_LOWER, s->n, 1, s->d_A, s->n,
                      s->d_b, s->n, s->d_info);
    } else {
        st = CU_GETRS(s->handle, CUBLAS_OP_N, s->n, 1, s->d_A, s->n, s->d_ipiv,
                      s->d_b, s->n, s->d_info);
    }
    if (st != CUSOLVER_STATUS_SUCCESS) return EM_LS_ERR_BACKEND;
    if (cudaMemcpy(&h_info, s->d_info, sizeof(int), cudaMemcpyDeviceToHost) !=
            cudaSuccess ||
        h_info != 0) {
        return EM_LS_ERR_BACKEND;
    }
    if (cudaMemcpy(x, s->d_b, n_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return EM_LS_ERR_BACKEND;
    }
    return EM_LS_OK;
}

static void cuda_solver_destroy(void *impl) {
    cuda_solver_t *s = (cuda_solver_t *)impl;
    if (!s) return;
    cudaFree(s->d_work);
    cudaFree(s->d_info);
    cudaFree(s->d_ipiv);
    cudaFree(s->d_b);
    cudaFree(s->d_A);
    cusolverDnDestroy(s->handle);
    free(s);
}

static int cuda_matop_create(size_t n, int is_symmetric,
                             const em_ls_real_t *M_colmajor, void **impl) {
    if (n > (size_t)INT_MAX) return EM_LS_ERR_INVALID_ARG;
    cuda_matop_t *op = (cuda_matop_t *)calloc(1, sizeof(*op));
    if (!op) return EM_LS_ERR_ALLOC;
    op->n = (int)n;
    op->is_symmetric = is_symmetric;
    if (cublasCreate(&op->handle) != CUBLAS_STATUS_SUCCESS) {
        free(op);
        return EM_LS_ERR_BACKEND;
    }
    size_t nn_bytes = n * n * sizeof(em_ls_real_t);
    size_t n_bytes = n * sizeof(em_ls_real_t);
    if (cudaMalloc((void **)&op->d_M, nn_bytes) != cudaSuccess ||
        cudaMalloc((void **)&op->d_x, n_bytes) != cudaSuccess ||
        cudaMalloc((void **)&op->d_y, n_bytes) != cudaSuccess ||
        cudaMemcpy(op->d_M, M_colmajor, nn_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
        cudaFree(op->d_M);
        cudaFree(op->d_x);
        cudaFree(op->d_y);
        cublasDestroy(op->handle);
        free(op);
        return EM_LS_ERR_ALLOC;
    }
    *impl = op;
    return EM_LS_OK;
}

static int cuda_matop_matvec(void *impl, em_ls_real_t alpha,
                             const em_ls_real_t *x, em_ls_real_t beta,
                             em_ls_real_t *y) {
    cuda_matop_t *op = (cuda_matop_t *)impl;
    size_t n_bytes = (size_t)op->n * sizeof(em_ls_real_t);

    if (cudaMemcpy(op->d_x, x, n_bytes, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        return EM_LS_ERR_BACKEND;
    }
    if (beta != EM_LS_R(0.0)) {
        if (cudaMemcpy(op->d_y, y, n_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            return EM_LS_ERR_BACKEND;
        }
    }

    cublasStatus_t st;
    if (op->is_symmetric) {
        st = CU_SYMV(op->handle, CUBLAS_FILL_MODE_LOWER, op->n, &alpha, op->d_M,
                     op->n, op->d_x, 1, &beta, op->d_y, 1);
    } else {
        st = CU_GEMV(op->handle, CUBLAS_OP_N, op->n, op->n, &alpha, op->d_M,
                     op->n, op->d_x, 1, &beta, op->d_y, 1);
    }
    if (st != CUBLAS_STATUS_SUCCESS) return EM_LS_ERR_BACKEND;
    if (cudaMemcpy(y, op->d_y, n_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return EM_LS_ERR_BACKEND;
    }
    return EM_LS_OK;
}

static void cuda_matop_destroy(void *impl) {
    cuda_matop_t *op = (cuda_matop_t *)impl;
    if (!op) return;
    cudaFree(op->d_y);
    cudaFree(op->d_x);
    cudaFree(op->d_M);
    cublasDestroy(op->handle);
    free(op);
}

extern "C" const em_ls_backend_ops_t em_ls_ops_cuda = {
    "cuda",
    cuda_is_available,
    cuda_solver_create,
    cuda_solver_factorize,
    cuda_solver_solve,
    cuda_solver_destroy,
    cuda_matop_create,
    cuda_matop_matvec,
    cuda_matop_destroy,
};

#endif /* EM_LS_ENABLE_CUDA */
