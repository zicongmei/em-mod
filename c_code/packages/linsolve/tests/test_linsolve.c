#include "em_linsolve.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void fill_spd_matrix(size_t n, em_ls_real_t *A) {
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < n; ++i) {
            double d = (double)(i > j ? i - j : j - i);
            A[j * n + i] = EM_LS_R(exp(-0.25 * d) / (1.0 + d));
        }
        A[j * n + j] += EM_LS_R(2.0);
    }
}

static void fill_general_matrix(size_t n, em_ls_real_t *A) {
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < n; ++i) {
            double v = sin(0.7 * (double)(i + 1) + 1.3 * (double)(j + 1));
            if (i == j) v += (i % 2 == 0) ? 3.5 : -3.5;
            A[j * n + i] = EM_LS_R(v);
        }
    }
}

static double max_rel_err(size_t n, const em_ls_real_t *a,
                          const em_ls_real_t *b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > num) num = d;
        if (fabs((double)b[i]) > den) den = fabs((double)b[i]);
    }
    return den > 0.0 ? num / den : num;
}

static void test_backend(em_ls_backend_t backend, const char *label) {
    if (!em_ls_backend_available(backend)) {
        printf("  [SKIP] backend=%s (not available)\n", label);
        return;
    }

#if EM_USE_FLOAT
    const double tol_matvec = 1e-5;
    const double tol_spd = 1e-5;
    const double tol_lu = 1e-4;
#else
    const double tol_matvec = 1e-12;
    const double tol_spd = 1e-12;
    const double tol_lu = 1e-11;
#endif

    const size_t n = 48;
    em_ls_real_t *A = (em_ls_real_t *)malloc(n * n * sizeof(em_ls_real_t));
    em_ls_real_t *x_true = (em_ls_real_t *)malloc(n * sizeof(em_ls_real_t));
    em_ls_real_t *rhs = (em_ls_real_t *)malloc(n * sizeof(em_ls_real_t));
    em_ls_real_t *x_sol = (em_ls_real_t *)malloc(n * sizeof(em_ls_real_t));
    em_ls_real_t *y = (em_ls_real_t *)malloc(n * sizeof(em_ls_real_t));
    assert(A && x_true && rhs && x_sol && y);

    for (size_t i = 0; i < n; ++i) {
        x_true[i] = EM_LS_R(cos(0.37 * (double)(i + 1)));
    }

    /* 1. SPD matrix: Cholesky fast path + symmetric matvec */
    fill_spd_matrix(n, A);
    em_matop_t *op = NULL;
    assert(em_matop_create(backend, n, 1, A, &op) == EM_LS_OK);
    for (size_t i = 0; i < n; ++i) y[i] = EM_LS_R(1.0);
    assert(em_matop_matvec(op, EM_LS_R(1.0), x_true, EM_LS_R(0.0), rhs) ==
           EM_LS_OK);

    for (size_t i = 0; i < n; ++i) {
        double ref = 0.0;
        for (size_t j = 0; j < n; ++j) ref += (double)A[j * n + i] * (double)x_true[j];
        assert(fabs((double)rhs[i] - ref) < tol_matvec * (fabs(ref) + 1.0));
    }

    assert(em_matop_matvec(op, EM_LS_R(-0.5), x_true, EM_LS_R(2.0), y) ==
           EM_LS_OK);
    for (size_t i = 0; i < n; ++i) {
        double ref = 2.0 - 0.5 * (double)rhs[i];
        assert(fabs((double)y[i] - ref) < tol_matvec * (fabs(ref) + 1.0));
    }

    em_linsolver_t *solver = NULL;
    assert(em_linsolver_create(backend, n, EM_LS_SYMMETRIC_PD, &solver) ==
           EM_LS_OK);
    assert(em_linsolver_factorize(solver, A) == EM_LS_OK);
    for (int rep = 0; rep < 3; ++rep) {
        assert(em_linsolver_solve(solver, rhs, x_sol) == EM_LS_OK);
        assert(max_rel_err(n, x_sol, x_true) < tol_spd);
    }
    em_linsolver_destroy(solver);
    em_matop_destroy(op);

    /* 2. Indefinite general matrix: tests automatic LU fallback */
    fill_general_matrix(n, A);
    for (size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < n; ++j) sum += (double)A[j * n + i] * (double)x_true[j];
        rhs[i] = EM_LS_R(sum);
    }

    assert(em_linsolver_create(backend, n, EM_LS_SYMMETRIC_PD, &solver) ==
           EM_LS_OK);
    assert(em_linsolver_factorize(solver, A) == EM_LS_OK);
    assert(em_linsolver_solve(solver, rhs, x_sol) == EM_LS_OK);
    assert(max_rel_err(n, x_sol, x_true) < tol_lu);
    em_linsolver_destroy(solver);

    assert(em_matop_create(backend, n, 0, A, &op) == EM_LS_OK);
    assert(em_matop_matvec(op, EM_LS_R(1.0), x_true, EM_LS_R(0.0), y) ==
           EM_LS_OK);
    assert(max_rel_err(n, y, rhs) < tol_matvec);
    em_matop_destroy(op);

    printf("  [PASS] backend=%s precision=%s (SPD Cholesky, LU fallback, sym/gen matvec)\n",
           label, em_ls_precision_name());

    free(A);
    free(x_true);
    free(rhs);
    free(x_sol);
    free(y);
}

extern const em_ls_backend_ops_t em_ls_ops_cpu;

int main(void) {
    printf("Running linsolve standalone tests (precision=%s)...\n",
           em_ls_precision_name());
    test_backend(EM_LS_BACKEND_CPU, "cpu");
    test_backend(EM_LS_BACKEND_LAPACK, "lapack");
    test_backend(EM_LS_BACKEND_CUDA, "cuda");
    test_backend(EM_LS_BACKEND_AUTO, "auto");

    em_ls_backend_ops_t custom = em_ls_ops_cpu;
    custom.name = "custom-mock";
    assert(em_ls_register_custom_backend(&custom) == EM_LS_OK);
    test_backend(EM_LS_BACKEND_CUSTOM, "custom");

    printf("All linsolve tests passed!\n");
    return 0;
}
