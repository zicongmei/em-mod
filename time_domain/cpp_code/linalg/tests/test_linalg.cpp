#include "linalg/cpu_solver.hpp"
#include "linalg/dense_matrix.hpp"
#include "linalg/linear_solver.hpp"
#include "linalg/precision.hpp"

#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using linalg::BackendRegistry;
using linalg::DenseMatrix;
using linalg::LinearSolver;
using linalg::MatrixOperator;
using linalg::Real;
using linalg::SymmetryHint;

constexpr double kTol = linalg::kIsSinglePrecision ? 5e-4 : 1e-11;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("FAILED: " + msg);
    }
}

DenseMatrix<Real> make_spd_matrix(std::size_t n) {
    DenseMatrix<Real> a(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double d = static_cast<double>(i) - static_cast<double>(j);
            double v = std::exp(-0.25 * d * d);
            if (i == j) v += static_cast<double>(n) * 0.5;
            a(i, j) = static_cast<Real>(v);
        }
    }
    return a;
}

DenseMatrix<Real> make_nonsymmetric_matrix(std::size_t n) {
    DenseMatrix<Real> a(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double v = std::sin(1.7 * static_cast<double>(i + 1) +
                                0.9 * static_cast<double>(j + 1));
            if (i == j) v += 4.0;
            a(i, j) = static_cast<Real>(v);
        }
    }
    return a;
}

void verify_backend(const std::string& name) {
    auto& reg = BackendRegistry::instance();
    auto solver = reg.create_solver(name);
    auto op = reg.create_operator(name);

    const std::size_t n = 18;
    const DenseMatrix<Real> spd = make_spd_matrix(n);
    std::vector<Real> x_true(n);
    for (std::size_t i = 0; i < n; ++i) {
        x_true[i] = static_cast<Real>(std::cos(0.4 * static_cast<double>(i + 1)));
    }
    std::vector<Real> rhs(n, Real{0});
    op->symv(spd, x_true, rhs, Real{1}, Real{0});

    solver->factorize(spd, SymmetryHint::SymmetricPositiveDefinite);
    check(solver->used_cholesky(), name + " should use Cholesky on SPD matrix");
    std::vector<Real> x_sol = solver->solve(rhs);

    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(x_sol[i]) - static_cast<double>(x_true[i]);
        err2 += d * d;
        ref2 += static_cast<double>(x_true[i]) * static_cast<double>(x_true[i]);
    }
    double rel_spd = std::sqrt(err2 / ref2);
    check(rel_spd < kTol, name + " SPD relative error too large: " + std::to_string(rel_spd));

    // Verify LU path on general non-symmetric matrix
    const DenseMatrix<Real> gen = make_nonsymmetric_matrix(n);
    std::vector<Real> rhs_gen(n, Real{0});
    op->gemv(gen, x_true, rhs_gen, Real{1}, Real{0});

    solver->factorize(gen, SymmetryHint::General);
    check(!solver->used_cholesky(), name + " should use LU for General hint");
    std::vector<Real> x_gen = solver->solve(rhs_gen);

    err2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(x_gen[i]) - static_cast<double>(x_true[i]);
        err2 += d * d;
    }
    double rel_gen = std::sqrt(err2 / ref2);
    check(rel_gen < kTol, name + " LU relative error too large: " + std::to_string(rel_gen));

    // Verify gemv alpha/beta scaling
    std::vector<Real> y(n, Real{2});
    op->gemv(gen, x_true, y, Real{-0.5}, Real{1.5});
    for (std::size_t i = 0; i < n; ++i) {
        double expected = -0.5 * static_cast<double>(rhs_gen[i]) + 1.5 * 2.0;
        double diff = std::abs(static_cast<double>(y[i]) - expected);
        check(diff < kTol * 10.0, name + " gemv alpha/beta mismatch");
    }

    std::cout << "  [OK] backend=" << solver->backend_name()
              << " spd_err=" << rel_spd << " lu_err=" << rel_gen << "\n";
}

// Custom user-defined backend proving runtime swappability.
class CountingCustomSolver final : public LinearSolver {
  public:
    static int solve_calls;

    std::string backend_name() const override { return "custom_counting"; }

    void factorize(const DenseMatrix<Real>& matrix, SymmetryHint hint) override {
        inner_.factorize(matrix, hint);
    }

    std::vector<Real> solve(const std::vector<Real>& rhs) const override {
        ++solve_calls;
        return inner_.solve(rhs);
    }

    void solve_in_place(std::vector<Real>& rhs_and_sol) const override {
        ++solve_calls;
        inner_.solve_in_place(rhs_and_sol);
    }

    std::size_t dimension() const noexcept override { return inner_.dimension(); }
    bool used_cholesky() const noexcept override { return inner_.used_cholesky(); }

  private:
    linalg::CpuLinearSolver inner_;
};

int CountingCustomSolver::solve_calls = 0;

}  // namespace

int main() {
    std::cout << "Running cpp_code linalg tests (sizeof(Real)=" << sizeof(Real) << ")...\n";

    auto& reg = BackendRegistry::instance();
    for (const auto& name : reg.available_backends()) {
        verify_backend(name);
    }

    // Register and verify custom backend
    reg.register_backend(
        "custom_counting",
        []() { return std::make_unique<CountingCustomSolver>(); },
        []() { return std::make_unique<linalg::CpuMatrixOperator>(); });

    CountingCustomSolver::solve_calls = 0;
    verify_backend("custom_counting");
    check(CountingCustomSolver::solve_calls == 2, "Custom solver was not invoked as expected");

    std::cout << "All cpp_code linalg tests PASSED.\n";
    return 0;
}
