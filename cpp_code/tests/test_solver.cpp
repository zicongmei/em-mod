#include "linalg/cpu_solver.hpp"
#include "linalg/linear_solver.hpp"
#include "mod_em/excitation.hpp"
#include "mod_em/geometry.hpp"
#include "mod_em/io.hpp"
#include "mod_em/mod_solver.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace mod_em;

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

double relative_l2_diff(const BasisWeightsResult& a, const BasisWeightsResult& b) {
    check(a.num_bases() == b.num_bases() && a.num_degrees() == b.num_degrees(),
          "Result shape mismatch");
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t n = 0; n < a.num_bases(); ++n) {
        for (std::size_t i = 0; i < a.num_degrees(); ++i) {
            double da = static_cast<double>(a.weight(n, i));
            double db = static_cast<double>(b.weight(n, i));
            err2 += (da - db) * (da - db);
            ref2 += db * db;
        }
    }
    return std::sqrt(err2 / (ref2 + 1e-30));
}

class InjectedCustomSolver final : public linalg::LinearSolver {
  public:
    explicit InjectedCustomSolver(int& counter) : counter_(counter) {}

    std::string backend_name() const override { return "injected_custom"; }

    void factorize(const linalg::DenseMatrix<Real>& m, linalg::SymmetryHint hint) override {
        inner_.factorize(m, hint);
    }

    std::vector<Real> solve(const std::vector<Real>& rhs) const override {
        ++counter_;
        return inner_.solve(rhs);
    }

    void solve_in_place(std::vector<Real>& rhs) const override {
        ++counter_;
        inner_.solve_in_place(rhs);
    }

    std::size_t dimension() const noexcept override { return inner_.dimension(); }
    bool used_cholesky() const noexcept override { return inner_.used_cholesky(); }

  private:
    int& counter_;
    linalg::CpuLinearSolver inner_;
};

void test_fused_vs_direct_and_backend_swap() {
    const double tol_fused = kIsSinglePrecision ? 5e-4 : 1e-11;
    const double tol_backend = kIsSinglePrecision ? 5e-4 : 1e-11;

    // 1. PEC plate under plane-wave illumination
    {
        const ConductorMesh plate = ConductorMesh::make_rectangular_plate(0.6, 0.6, 2, 2);
        ModSolverOptions opts;
        opts.max_degree = 18;
        opts.scale_s = 0.0;  // Appendix C auto s_opt
        opts.linear_backend = "cpu";

        auto pulse = std::make_shared<GaussianPulse>(1.0, 20e-9, 2e-9);
        PlaneWaveSource pw(Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), pulse);

        TdEfieModSolver solver(plate, opts);
        const auto res_fused = solver.solve(pw);
        const auto res_direct = solver.solve_direct_reference(pw);
        const double diff = relative_l2_diff(res_fused, res_direct);
        check(diff < tol_fused, "Plate fused vs direct mismatch: " + std::to_string(diff));

        // Verify backend swap with LAPACK (if enabled) and injected custom solver
        if (linalg::BackendRegistry::instance().has_backend("lapack")) {
            opts.linear_backend = "lapack";
            TdEfieModSolver lap_solver(plate, opts);
            const auto res_lap = lap_solver.solve(pw);
            const double d_lap = relative_l2_diff(res_fused, res_lap);
            check(d_lap < tol_backend, "CPU vs LAPACK mismatch: " + std::to_string(d_lap));
        }

        int custom_calls = 0;
        solver.set_linear_backend(std::make_unique<InjectedCustomSolver>(custom_calls),
                                  std::make_unique<linalg::CpuMatrixOperator>());
        const auto res_custom = solver.solve(pw);
        check(custom_calls == static_cast<int>(opts.max_degree + 1),
              "Injected custom solver call count mismatch");
        check(res_custom.backend_name() == "injected_custom", "Custom backend name mismatch");
        check(relative_l2_diff(res_fused, res_custom) < tol_backend,
              "Injected custom solver weights mismatch");

        std::cout << "  [OK] plate plane-wave fused vs Eq.(3.18) direct rel_L2=" << diff
                  << " (custom_calls=" << custom_calls << ")\n";
    }

    // 2. Hybrid monopole-on-plate with connected wire-to-surface junction under wire voltage feed
    {
        const ConductorMesh mono = ConductorMesh::make_monopole_on_plate(1.0, 2, 0.5, 4, 0.002);
        ModSolverOptions opts;
        opts.max_degree = 16;
        opts.scale_s = 0.0;
        opts.linear_backend = "auto";

        auto pulse = std::make_shared<GaussianPulse>(1.0, 10e-9, 1.5e-9);
        auto src = WireDeltaGapSource::at_position(Vec3(0.0, 0.0, 0.0), pulse, 1.0);

        TdEfieModSolver solver(mono, opts);
        const auto res_fused = solver.solve(src);
        const auto res_direct = solver.solve_direct_reference(src);
        const double diff = relative_l2_diff(res_fused, res_direct);
        check(diff < tol_fused, "Monopole-junction fused vs direct mismatch: " + std::to_string(diff));

        // Verify weights exporter (CSV + binary + time CSV) to /tmp and clean up
        const std::string csv_path = "/tmp/em_mod_cpp_test_weights.csv";
        const std::string bin_path = "/tmp/em_mod_cpp_test_weights.bin";
        const std::string t_path = "/tmp/em_mod_cpp_test_time.csv";
        WeightsExporter::write_laguerre_csv(csv_path, solver.basis_space(), res_fused);
        WeightsExporter::write_laguerre_binary(bin_path, solver.basis_space(), res_fused);
        WeightsExporter::write_time_csv(t_path, solver.basis_space(), res_fused,
                                        {0.0, 5e-9, 10e-9, 15e-9});

        std::ifstream bifs(bin_path, std::ios::binary);
        char magic[8] = {};
        bifs.read(magic, 8);
        check(std::string(magic, 8) == "MODWGT01", "Binary weights magic header mismatch");
        bifs.close();

        std::remove(csv_path.c_str());
        std::remove(bin_path.c_str());
        std::remove(t_path.c_str());

        std::cout << "  [OK] monopole-junction fused vs Eq.(3.18) direct rel_L2=" << diff
                  << " backend=" << res_fused.backend_name() << "\n";
    }
}

}  // namespace

int main() {
    std::cout << "Running cpp_code solver tests (Real=" << sizeof(Real) * 8 << "-bit)...\n";
    test_fused_vs_direct_and_backend_swap();
    std::cout << "All cpp_code solver tests PASSED.\n";
    return 0;
}
