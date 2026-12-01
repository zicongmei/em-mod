#include "em_linsolve.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    size_t n;
    em_ls_matrix_kind_t kind;
    int used_cholesky;
    em_ls_real_t *lu;
    size_t *ipiv;
} cpu_solver_t;

typedef struct {
    size_t n;
    int is_symmetric;
    em_ls_real_t *M;
} cpu_matop_t;

static int cpu_is_available(void) {
    return 1;
}

static int cpu_solver_create(size_t n, em_ls_matrix_kind_t kind, void **impl) {
    cpu_solver_t *s = (cpu_solver_t *)calloc(1, sizeof(*s));
    if (!s) return EM_LS_ERR_ALLOC;
    s->n = n;
    s->kind = kind;
    s->lu = (em_ls_real_t *)malloc(n * n * sizeof(em_ls_real_t));
    s->ipiv = (size_t *)malloc(n * sizeof(size_t));
    if (!s->lu || !s->ipiv) {
        free(s->lu);
        free(s->ipiv);
        free(s);
        return EM_LS_ERR_ALLOC;
    }
    *impl = s;
    return EM_LS_OK;
}

static int cholesky_factorize(size_t n, em_ls_real_t *L) {
    for (size_t j = 0; j < n; ++j) {
        em_ls_real_t *col_j = L + j * n;
        em_ls_real_t diag = col_j[j];
        if (!(diag > EM_LS_R(0.0)) || isnan(diag)) {
            return EM_LS_ERR_SINGULAR;
        }
        em_ls_real_t r = EM_LS_SQRT(diag);
        col_j[j] = r;
        em_ls_real_t inv_r = EM_LS_R(1.0) / r;
        for (size_t i = j + 1; i < n; ++i) {
            col_j[i] *= inv_r;
        }

        size_t rem = n - (j + 1);
        #pragma omp parallel for schedule(static) if (rem >= 96)
        for (size_t k = j + 1; k < n; ++k) {
            em_ls_real_t *col_k = L + k * n;
            em_ls_real_t lkj = col_j[k];
            for (size_t i = k; i < n; ++i) {
                col_k[i] -= lkj * col_j[i];
            }
        }
    }
    return EM_LS_OK;
}

static int lu_factorize(size_t n, em_ls_real_t *A, size_t *ipiv) {
    for (size_t k = 0; k < n; ++k) {
        em_ls_real_t *col_k = A + k * n;
        size_t piv = k;
        em_ls_real_t max_val = EM_LS_FABS(col_k[k]);
        for (size_t i = k + 1; i < n; ++i) {
            em_ls_real_t v = EM_LS_FABS(col_k[i]);
            if (v > max_val) {
                max_val = v;
                piv = i;
            }
        }
        if (!(max_val > EM_LS_R(0.0)) || isnan(max_val)) {
            return EM_LS_ERR_SINGULAR;
        }
        ipiv[k] = piv;

        if (piv != k) {
            for (size_t j = 0; j < n; ++j) {
                em_ls_real_t *col_j = A + j * n;
                em_ls_real_t tmp = col_j[k];
                col_j[k] = col_j[piv];
                col_j[piv] = tmp;
            }
        }

        em_ls_real_t inv_piv = EM_LS_R(1.0) / col_k[k];
        for (size_t i = k + 1; i < n; ++i) {
            col_k[i] *= inv_piv;
        }

        size_t rem = n - (k + 1);
        #pragma omp parallel for schedule(static) if (rem >= 96)
        for (size_t j = k + 1; j < n; ++j) {
            em_ls_real_t *col_j = A + j * n;
            em_ls_real_t ukj = col_j[k];
            if (ukj != EM_LS_R(0.0)) {
                for (size_t i = k + 1; i < n; ++i) {
                    col_j[i] -= ukj * col_k[i];
                }
            }
        }
    }
    return EM_LS_OK;
}

static int cpu_solver_factorize(void *impl, const em_ls_real_t *A_colmajor) {
    cpu_solver_t *s = (cpu_solver_t *)impl;
    size_t n = s->n;
    memcpy(s->lu, A_colmajor, n * n * sizeof(em_ls_real_t));

    if (s->kind == EM_LS_SYMMETRIC_PD) {
        if (cholesky_factorize(n, s->lu) == EM_LS_OK) {
            s->used_cholesky = 1;
            return EM_LS_OK;
        }
        memcpy(s->lu, A_colmajor, n * n * sizeof(em_ls_real_t));
    }

    s->used_cholesky = 0;
    return lu_factorize(n, s->lu, s->ipiv);
}

static int cpu_solver_solve(void *impl, const em_ls_real_t *rhs,
                            em_ls_real_t *x) {
    const cpu_solver_t *s = (const cpu_solver_t *)impl;
    size_t n = s->n;
    const em_ls_real_t *F = s->lu;
    if (x != rhs) {
        memcpy(x, rhs, n * sizeof(em_ls_real_t));
    }

    if (s->used_cholesky) {
        for (size_t j = 0; j < n; ++j) {
            const em_ls_real_t *col_j = F + j * n;
            em_ls_real_t xj = x[j] / col_j[j];
            x[j] = xj;
            for (size_t i = j + 1; i < n; ++i) {
                x[i] -= col_j[i] * xj;
            }
        }
        for (size_t j = n; j-- > 0;) {
            const em_ls_real_t *col_j = F + j * n;
            em_ls_real_t sum = x[j];
            for (size_t i = j + 1; i < n; ++i) {
                sum -= col_j[i] * x[i];
            }
            x[j] = sum / col_j[j];
        }
    } else {
        for (size_t k = 0; k < n; ++k) {
            size_t piv = s->ipiv[k];
            if (piv != k) {
                em_ls_real_t tmp = x[k];
                x[k] = x[piv];
                x[piv] = tmp;
            }
        }
        for (size_t j = 0; j < n; ++j) {
            const em_ls_real_t *col_j = F + j * n;
            em_ls_real_t xj = x[j];
            for (size_t i = j + 1; i < n; ++i) {
                x[i] -= col_j[i] * xj;
            }
        }
        for (size_t j = n; j-- > 0;) {
            const em_ls_real_t *col_j = F + j * n;
            em_ls_real_t xj = x[j] / col_j[j];
            x[j] = xj;
            for (size_t i = 0; i < j; ++i) {
                x[i] -= col_j[i] * xj;
            }
        }
    }
    return EM_LS_OK;
}

static void cpu_solver_destroy(void *impl) {
    cpu_solver_t *s = (cpu_solver_t *)impl;
    if (!s) return;
    free(s->lu);
    free(s->ipiv);
    free(s);
}

static int cpu_matop_create(size_t n, int is_symmetric,
                            const em_ls_real_t *M_colmajor, void **impl) {
    cpu_matop_t *op = (cpu_matop_t *)calloc(1, sizeof(*op));
    if (!op) return EM_LS_ERR_ALLOC;
    op->n = n;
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

static int cpu_matop_matvec(void *impl, em_ls_real_t alpha,
                            const em_ls_real_t *x, em_ls_real_t beta,
                            em_ls_real_t *y) {
    const cpu_matop_t *op = (const cpu_matop_t *)impl;
    size_t n = op->n;
    const em_ls_real_t *M = op->M;

    if (op->is_symmetric) {
        #pragma omp parallel for schedule(static) if (n >= 128)
        for (size_t i = 0; i < n; ++i) {
            const em_ls_real_t *col_i = M + i * n;
            em_ls_real_t sum = EM_LS_R(0.0);
            for (size_t j = 0; j < n; ++j) {
                sum += col_i[j] * x[j];
            }
            y[i] = (beta == EM_LS_R(0.0)) ? (alpha * sum)
                                          : (beta * y[i] + alpha * sum);
        }
    } else {
        #pragma omp parallel for schedule(static) if (n >= 128)
        for (size_t i = 0; i < n; ++i) {
            em_ls_real_t sum = EM_LS_R(0.0);
            for (size_t j = 0; j < n; ++j) {
                sum += M[j * n + i] * x[j];
            }
            y[i] = (beta == EM_LS_R(0.0)) ? (alpha * sum)
                                          : (beta * y[i] + alpha * sum);
        }
    }
    return EM_LS_OK;
}

static void cpu_matop_destroy(void *impl) {
    cpu_matop_t *op = (cpu_matop_t *)impl;
    if (!op) return;
    free(op->M);
    free(op);
}

const em_ls_backend_ops_t em_ls_ops_cpu = {
    .name = "cpu",
    .is_available = cpu_is_available,
    .solver_create = cpu_solver_create,
    .solver_factorize = cpu_solver_factorize,
    .solver_solve = cpu_solver_solve,
    .solver_destroy = cpu_solver_destroy,
    .matop_create = cpu_matop_create,
    .matop_matvec = cpu_matop_matvec,
    .matop_destroy = cpu_matop_destroy,
};
