#ifndef EM_LINSOLVE_H
#define EM_LINSOLVE_H

#include "em_ls_precision.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by em_linsolve API functions. */
typedef enum {
    EM_LS_OK = 0,
    EM_LS_ERR_INVALID_ARG = -1,
    EM_LS_ERR_ALLOC = -2,
    EM_LS_ERR_UNAVAILABLE = -3,
    EM_LS_ERR_SINGULAR = -4,
    EM_LS_ERR_NOT_FACTORIZED = -5,
    EM_LS_ERR_BACKEND = -6
} em_ls_status_t;

/* Selectable dense linear algebra backends. */
typedef enum {
    EM_LS_BACKEND_AUTO = 0,   /* Priority: CUDA (if built & GPU ready) -> LAPACK -> CPU */
    EM_LS_BACKEND_CPU = 1,    /* Pure-C OpenMP Cholesky / LU */
    EM_LS_BACKEND_LAPACK = 2, /* System LAPACK / BLAS */
    EM_LS_BACKEND_CUDA = 3,   /* NVIDIA cuSOLVER / cuBLAS */
    EM_LS_BACKEND_CUSTOM = 4  /* User-registered backend vtable */
} em_ls_backend_t;

/* Matrix structure hint for factorization. */
typedef enum {
    EM_LS_SYMMETRIC_PD = 0, /* Try Cholesky (L*L^T); auto-fallback to pivoted LU */
    EM_LS_GENERAL = 1       /* Pivoted LU (P*A = L*U) directly */
} em_ls_matrix_kind_t;

typedef struct em_linsolver em_linsolver_t;
typedef struct em_matop em_matop_t;

/*
 * Pluggable backend vtable.
 *
 * Matrix layout convention across ALL backends is COLUMN-MAJOR:
 *   element (row, col) is at A[col * n + row], 0 <= row, col < n.
 * Scalar type `em_ls_real_t` is configured in em_ls_precision.h (double/float).
 */
typedef struct {
    const char *name;
    int (*is_available)(void);

    int (*solver_create)(size_t n, em_ls_matrix_kind_t kind, void **impl);
    int (*solver_factorize)(void *impl, const em_ls_real_t *A_colmajor);
    int (*solver_solve)(void *impl, const em_ls_real_t *rhs, em_ls_real_t *x);
    void (*solver_destroy)(void *impl);

    int (*matop_create)(size_t n, int is_symmetric,
                        const em_ls_real_t *M_colmajor, void **impl);
    int (*matop_matvec)(void *impl, em_ls_real_t alpha, const em_ls_real_t *x,
                        em_ls_real_t beta, em_ls_real_t *y);
    void (*matop_destroy)(void *impl);
} em_ls_backend_ops_t;

/* Register a custom backend (used with EM_LS_BACKEND_CUSTOM). */
int em_ls_register_custom_backend(const em_ls_backend_ops_t *ops);

/* Returns 1 if the requested backend is compiled and runnable, 0 otherwise. */
int em_ls_backend_available(em_ls_backend_t backend);

/* Parse backend name string ("auto", "cpu", "lapack", "cuda", "custom"). */
int em_ls_parse_backend(const char *name, em_ls_backend_t *out);

/* Return precision name ("double" or "float"). */
const char *em_ls_precision_name(void);

/* Dense linear solver: factorize once, solve for many right-hand sides. */
int em_linsolver_create(em_ls_backend_t backend, size_t n,
                        em_ls_matrix_kind_t kind, em_linsolver_t **out);
int em_linsolver_factorize(em_linsolver_t *solver,
                           const em_ls_real_t *A_colmajor);
int em_linsolver_solve(em_linsolver_t *solver, const em_ls_real_t *rhs,
                       em_ls_real_t *x);
void em_linsolver_destroy(em_linsolver_t *solver);
const char *em_linsolver_backend_name(const em_linsolver_t *solver);
size_t em_linsolver_dim(const em_linsolver_t *solver);

/*
 * Persistent dense matrix-vector operator:
 *   y <- alpha * M * x + beta * y
 * Keeps M resident in host RAM (CPU/LAPACK) or device VRAM (CUDA).
 */
int em_matop_create(em_ls_backend_t backend, size_t n, int is_symmetric,
                    const em_ls_real_t *M_colmajor, em_matop_t **out);
int em_matop_matvec(em_matop_t *op, em_ls_real_t alpha, const em_ls_real_t *x,
                    em_ls_real_t beta, em_ls_real_t *y);
void em_matop_destroy(em_matop_t *op);
const char *em_matop_backend_name(const em_matop_t *op);

#ifdef __cplusplus
}
#endif

#endif /* EM_LINSOLVE_H */
