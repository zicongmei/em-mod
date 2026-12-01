#ifdef EM_LS_ENABLE_LAPACK

#include "em_linsolve.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* Fortran-ABI LAPACK / BLAS dispatch selected by EM_USE_FLOAT. */
#if EM_USE_FLOAT
extern void spotrf_(const char *uplo, const int *n, float *a, const int *lda,
                    int *info);
extern void spotrs_(const char *uplo, const int *n, const int *nrhs,
                    const float *a, const int *lda, float *b, const int *ldb,
                    int *info);
extern void sgetrf_(const int *m, const int *n, float *a, const int *lda,
                    int *ipiv, int *info);
extern void sgetrs_(const char *trans, const int *n, const int *nrhs,
                    const float *a, const int *lda, const int *ipiv, float *b,
                    const int *ldb, int *info);
extern void ssymv_(const char *uplo, const int *n, const float *alpha,
                   const float *a, const int *lda, const float *x,
                   const int *incx, const float *beta, float *y,
                   const int *incy);
extern void sgemv_(const char *trans, const int *m, const int *n,
                   const float *alpha, const float *a, const int *lda,
                   const float *x, const int *incx, const float *beta, float *y,
                   const int *incy);
#define LAPACK_POTRF spotrf_
#define LAPACK_POTRS spotrs_
#define LAPACK_GETRF sgetrf_
#define LAPACK_GETRS sgetrs_
#define BLAS_SYMV    ssymv_
#define BLAS_GEMV    sgemv_
#else
extern void dpotrf_(const char *uplo, const int *n, double *a, const int *lda,
                    int *info);
extern void dpotrs_(const char *uplo, const int *n, const int *nrhs,
                    const double *a, const int *lda, double *b, const int *ldb,
                    int *info);
extern void dgetrf_(const int *m, const int *n, double *a, const int *lda,
                    int *ipiv, int *info);
extern void dgetrs_(const char *trans, const int *n, const int *nrhs,
                    const double *a, const int *lda, const int *ipiv,
                    double *b, const int *ldb, int *info);
extern void dsymv_(const char *uplo, const int *n, const double *alpha,
                   const double *a, const int *lda, const double *x,
                   const int *incx, const double *beta, double *y,
                   const int *incy);
extern void dgemv_(const char *trans, const int *m, const int *n,
                   const double *alpha, const double *a, const int *lda,
                   const double *x, const int *incx, const double *beta,
                   double *y, const int *incy);
#define LAPACK_POTRF dpotrf_
#define LAPACK_POTRS dpotrs_
#define LAPACK_GETRF dgetrf_
#define LAPACK_GETRS dgetrs_
#define BLAS_SYMV    dsymv_
#define BLAS_GEMV    dgemv_
#endif

typedef struct {
    int n;
    em_ls_matrix_kind_t kind;
    int used_cholesky;
    em_ls_real_t *lu;
    int *ipiv;
} lapack_solver_t;

typedef struct {
    int n;
    int is_symmetric;
    em_ls_real_t *M;
} lapack_matop_t;

static int lapack_is_available(void) {
    return 1;
}

static int lapack_solver_create(size_t n, em_ls_matrix_kind_t kind,
                                void **impl) {
    if (n > (size_t)INT_MAX) return EM_LS_ERR_INVALID_ARG;
    lapack_solver_t *s = (lapack_solver_t *)calloc(1, sizeof(*s));
    if (!s) return EM_LS_ERR_ALLOC;
    s->n = (int)n;
    s->kind = kind;
    s->lu = (em_ls_real_t *)malloc(n * n * sizeof(em_ls_real_t));
    s->ipiv = (int *)malloc(n * sizeof(int));
    if (!s->lu || !s->ipiv) {
        free(s->lu);
        free(s->ipiv);
        free(s);
        return EM_LS_ERR_ALLOC;
    }
    *impl = s;
    return EM_LS_OK;
}

static int lapack_solver_factorize(void *impl, const em_ls_real_t *A_colmajor) {
    lapack_solver_t *s = (lapack_solver_t *)impl;
    size_t nn = (size_t)s->n * (size_t)s->n;
    int n = s->n;
    int info = 0;

    memcpy(s->lu, A_colmajor, nn * sizeof(em_ls_real_t));

    if (s->kind == EM_LS_SYMMETRIC_PD) {
        char uplo = 'L';
        LAPACK_POTRF(&uplo, &n, s->lu, &n, &info);
        if (info == 0) {
            s->used_cholesky = 1;
            return EM_LS_OK;
        }
        memcpy(s->lu, A_colmajor, nn * sizeof(em_ls_real_t));
    }

    s->used_cholesky = 0;
    LAPACK_GETRF(&n, &n, s->lu, &n, s->ipiv, &info);
    if (info > 0) return EM_LS_ERR_SINGULAR;
    return (info == 0) ? EM_LS_OK : EM_LS_ERR_BACKEND;
}

static int lapack_solver_solve(void *impl, const em_ls_real_t *rhs,
                               em_ls_real_t *x) {
    const lapack_solver_t *s = (const lapack_solver_t *)impl;
    int n = s->n;
    int nrhs = 1;
    int info = 0;

    if (x != rhs) {
        memcpy(x, rhs, (size_t)n * sizeof(em_ls_real_t));
    }

    if (s->used_cholesky) {
        char uplo = 'L';
        LAPACK_POTRS(&uplo, &n, &nrhs, s->lu, &n, x, &n, &info);
    } else {
        char trans = 'N';
        LAPACK_GETRS(&trans, &n, &nrhs, s->lu, &n, s->ipiv, x, &n, &info);
    }
    return (info == 0) ? EM_LS_OK : EM_LS_ERR_BACKEND;
}

static void lapack_solver_destroy(void *impl) {
    lapack_solver_t *s = (lapack_solver_t *)impl;
    if (!s) return;
    free(s->lu);
    free(s->ipiv);
    free(s);
}

static int lapack_matop_create(size_t n, int is_symmetric,
                               const em_ls_real_t *M_colmajor, void **impl) {
    if (n > (size_t)INT_MAX) return EM_LS_ERR_INVALID_ARG;
    lapack_matop_t *op = (lapack_matop_t *)calloc(1, sizeof(*op));
    if (!op) return EM_LS_ERR_ALLOC;
    op->n = (int)n;
    op->is_symmetric = is_symmetric;
    op->M = (em_ls_real_t *)malloc(n * n * sizeof(em_ls_real_t));
    if (!op->M) {
        free(op);
        return EM_LS_ERR_ALLOC;
    }
    memcpy(op->M, M_colmajor, n * n * sizeof(em_ls_real_t));
    *impl = op;
    return EM_LS_OK;
}

static int lapack_matop_matvec(void *impl, em_ls_real_t alpha,
                               const em_ls_real_t *x, em_ls_real_t beta,
                               em_ls_real_t *y) {
    const lapack_matop_t *op = (const lapack_matop_t *)impl;
    int n = op->n;
    int inc = 1;
    if (op->is_symmetric) {
        char uplo = 'L';
        BLAS_SYMV(&uplo, &n, &alpha, op->M, &n, x, &inc, &beta, y, &inc);
    } else {
        char trans = 'N';
        BLAS_GEMV(&trans, &n, &n, &alpha, op->M, &n, x, &inc, &beta, y, &inc);
    }
    return EM_LS_OK;
}

static void lapack_matop_destroy(void *impl) {
    lapack_matop_t *op = (lapack_matop_t *)impl;
    if (!op) return;
    free(op->M);
    free(op);
}

const em_ls_backend_ops_t em_ls_ops_lapack = {
    .name = "lapack",
    .is_available = lapack_is_available,
    .solver_create = lapack_solver_create,
    .solver_factorize = lapack_solver_factorize,
    .solver_solve = lapack_solver_solve,
    .solver_destroy = lapack_solver_destroy,
    .matop_create = lapack_matop_create,
    .matop_matvec = lapack_matop_matvec,
    .matop_destroy = lapack_matop_destroy,
};

#endif /* EM_LS_ENABLE_LAPACK */
