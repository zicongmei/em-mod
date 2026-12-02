#include "em_linsolve.h"

#include <stdlib.h>
#include <string.h>
#include <strings.h>

extern const em_ls_backend_ops_t em_ls_ops_cpu;

#ifdef EM_LS_ENABLE_LAPACK
extern const em_ls_backend_ops_t em_ls_ops_lapack;
#endif

#ifdef EM_LS_ENABLE_CUDA
extern const em_ls_backend_ops_t em_ls_ops_cuda;
#endif

static const em_ls_backend_ops_t *g_custom_ops = NULL;

struct em_linsolver {
    const em_ls_backend_ops_t *ops;
    void *impl;
    size_t n;
    int factorized;
};

struct em_matop {
    const em_ls_backend_ops_t *ops;
    void *impl;
    size_t n;
};

static const em_ls_backend_ops_t *resolve_backend(em_ls_backend_t backend) {
    switch (backend) {
    case EM_LS_BACKEND_AUTO:
#ifdef EM_LS_ENABLE_CUDA
        if (em_ls_ops_cuda.is_available && em_ls_ops_cuda.is_available()) {
            return &em_ls_ops_cuda;
        }
#endif
#ifdef EM_LS_ENABLE_LAPACK
        if (em_ls_ops_lapack.is_available && em_ls_ops_lapack.is_available()) {
            return &em_ls_ops_lapack;
        }
#endif
        return &em_ls_ops_cpu;

    case EM_LS_BACKEND_CPU:
        return &em_ls_ops_cpu;

    case EM_LS_BACKEND_LAPACK:
#ifdef EM_LS_ENABLE_LAPACK
        if (em_ls_ops_lapack.is_available && em_ls_ops_lapack.is_available()) {
            return &em_ls_ops_lapack;
        }
#endif
        return NULL;

    case EM_LS_BACKEND_CUDA:
#ifdef EM_LS_ENABLE_CUDA
        if (em_ls_ops_cuda.is_available && em_ls_ops_cuda.is_available()) {
            return &em_ls_ops_cuda;
        }
#endif
        return NULL;

    case EM_LS_BACKEND_CUSTOM:
        if (g_custom_ops &&
            (!g_custom_ops->is_available || g_custom_ops->is_available())) {
            return g_custom_ops;
        }
        return NULL;

    default:
        return NULL;
    }
}

int em_ls_register_custom_backend(const em_ls_backend_ops_t *ops) {
    if (!ops || !ops->name || !ops->solver_create || !ops->solver_factorize ||
        !ops->solver_solve || !ops->solver_destroy || !ops->matop_create ||
        !ops->matop_matvec || !ops->matop_destroy) {
        return EM_LS_ERR_INVALID_ARG;
    }
    g_custom_ops = ops;
    return EM_LS_OK;
}

int em_ls_backend_available(em_ls_backend_t backend) {
    return resolve_backend(backend) != NULL ? 1 : 0;
}

int em_ls_parse_backend(const char *name, em_ls_backend_t *out) {
    if (!name || !out) return EM_LS_ERR_INVALID_ARG;
    if (strcasecmp(name, "auto") == 0) { *out = EM_LS_BACKEND_AUTO; return EM_LS_OK; }
    if (strcasecmp(name, "cpu") == 0) { *out = EM_LS_BACKEND_CPU; return EM_LS_OK; }
    if (strcasecmp(name, "lapack") == 0) { *out = EM_LS_BACKEND_LAPACK; return EM_LS_OK; }
    if (strcasecmp(name, "cuda") == 0) { *out = EM_LS_BACKEND_CUDA; return EM_LS_OK; }
    if (strcasecmp(name, "custom") == 0) { *out = EM_LS_BACKEND_CUSTOM; return EM_LS_OK; }
    return EM_LS_ERR_INVALID_ARG;
}

const char *em_ls_precision_name(void) {
    return EM_LS_REAL_NAME;
}

int em_linsolver_create(em_ls_backend_t backend, size_t n,
                        em_ls_matrix_kind_t kind, em_linsolver_t **out) {
    if (!out || n == 0) return EM_LS_ERR_INVALID_ARG;
    *out = NULL;

    const em_ls_backend_ops_t *ops = resolve_backend(backend);
    if (!ops) return EM_LS_ERR_UNAVAILABLE;

    em_linsolver_t *solver = (em_linsolver_t *)calloc(1, sizeof(*solver));
    if (!solver) return EM_LS_ERR_ALLOC;

    void *impl = NULL;
    int rc = ops->solver_create(n, kind, &impl);
    if (rc != EM_LS_OK) {
        free(solver);
        return rc;
    }

    solver->ops = ops;
    solver->impl = impl;
    solver->n = n;
    solver->factorized = 0;
    *out = solver;
    return EM_LS_OK;
}

int em_linsolver_factorize(em_linsolver_t *solver,
                           const em_ls_real_t *A_colmajor) {
    if (!solver || !A_colmajor) return EM_LS_ERR_INVALID_ARG;
    int rc = solver->ops->solver_factorize(solver->impl, A_colmajor);
    solver->factorized = (rc == EM_LS_OK) ? 1 : 0;
    return rc;
}

int em_linsolver_solve(em_linsolver_t *solver, const em_ls_real_t *rhs,
                       em_ls_real_t *x) {
    if (!solver || !rhs || !x) return EM_LS_ERR_INVALID_ARG;
    if (!solver->factorized) return EM_LS_ERR_NOT_FACTORIZED;
    return solver->ops->solver_solve(solver->impl, rhs, x);
}

void em_linsolver_destroy(em_linsolver_t *solver) {
    if (!solver) return;
    if (solver->ops && solver->impl) {
        solver->ops->solver_destroy(solver->impl);
    }
    free(solver);
}

const char *em_linsolver_backend_name(const em_linsolver_t *solver) {
    return (solver && solver->ops && solver->ops->name) ? solver->ops->name
                                                        : "unknown";
}

size_t em_linsolver_dim(const em_linsolver_t *solver) {
    return solver ? solver->n : 0;
}

int em_matop_create(em_ls_backend_t backend, size_t n, int is_symmetric,
                    const em_ls_real_t *M_colmajor, em_matop_t **out) {
    if (!out || n == 0 || !M_colmajor) return EM_LS_ERR_INVALID_ARG;
    *out = NULL;

    const em_ls_backend_ops_t *ops = resolve_backend(backend);
    if (!ops) return EM_LS_ERR_UNAVAILABLE;

    em_matop_t *op = (em_matop_t *)calloc(1, sizeof(*op));
    if (!op) return EM_LS_ERR_ALLOC;

    void *impl = NULL;
    int rc = ops->matop_create(n, is_symmetric, M_colmajor, &impl);
    if (rc != EM_LS_OK) {
        free(op);
        return rc;
    }

    op->ops = ops;
    op->impl = impl;
    op->n = n;
    *out = op;
    return EM_LS_OK;
}

int em_matop_matvec(em_matop_t *op, em_ls_real_t alpha, const em_ls_real_t *x,
                    em_ls_real_t beta, em_ls_real_t *y) {
    if (!op || !x || !y) return EM_LS_ERR_INVALID_ARG;
    return op->ops->matop_matvec(op->impl, alpha, x, beta, y);
}

void em_matop_destroy(em_matop_t *op) {
    if (!op) return;
    if (op->ops && op->impl) {
        op->ops->matop_destroy(op->impl);
    }
    free(op);
}

const char *em_matop_backend_name(const em_matop_t *op) {
    return (op && op->ops && op->ops->name) ? op->ops->name : "unknown";
}
