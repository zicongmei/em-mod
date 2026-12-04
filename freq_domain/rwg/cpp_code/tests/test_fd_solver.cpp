#include "fd_em/basis.hpp"
#include "fd_em/fd_solver.hpp"
#include "fd_em/geometry.hpp"
#include "fd_em/quadrature.hpp"
#include "fd_em/singularity.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         (msg));                                               \
            return 1;                                                          \
        }                                                                      \
    } while (0)

namespace {

using namespace fd_em;

double rel_l2_cplx(const Complex* a, const Complex* b, std::size_t n) {
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dr =
            static_cast<double>(a[i].real()) - static_cast<double>(b[i].real());
        const double di =
            static_cast<double>(a[i].imag()) - static_cast<double>(b[i].imag());
        err2 += dr * dr + di * di;
        const double rr = static_cast<double>(b[i].real());
        const double ri = static_cast<double>(b[i].imag());
        ref2 += rr * rr + ri * ri;
    }
    return (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

std::string find_mesh_path(const std::string& rel_from_repo_root) {
    const std::vector<std::string> prefixes{
        "../../../",
        "../../",
        "",
    };
    for (const auto& pfx : prefixes) {
        const std::string cand = pfx + rel_from_repo_root;
        std::ifstream ifs(cand);
        if (ifs.good()) return cand;
    }
    return "../../../" + rel_from_repo_root;
}

int test_quadrature_and_singularity() {
    const int orders[] = {1, 3, 4, 7, 13, 16};
    const double qtol = kIsSinglePrecision ? 1e-5 : 1e-13;
    for (int ord : orders) {
        const TriangleQuadrature q = TriangleQuadrature::create(ord);
        CHECK(q.num_points() == ord, "triangle quadrature point count");
        double wsum = 0.0;
        double xsum = 0.0;
        for (int i = 0; i < q.num_points(); ++i) {
            const auto iu = static_cast<std::size_t>(i);
            wsum += static_cast<double>(q.w()[iu]);
            xsum += static_cast<double>(q.w()[iu] * q.l0()[iu]);
        }
        CHECK(std::fabs(wsum - 1.0) < qtol, "triangle weights sum to 1");
        CHECK(std::fabs(xsum - 1.0 / 3.0) < qtol, "triangle linear exactness");
    }

    // Verify Wilton 1/R, R, and grad_S(1/R) at an off-plane point against 16-pt rule
    const Vec3 v0{EM_R(0.0), EM_R(0.0), EM_R(0.0)};
    const Vec3 v1{EM_R(0.4), EM_R(0.0), EM_R(0.0)};
    const Vec3 v2{EM_R(0.1), EM_R(0.35), EM_R(0.0)};
    const Vec3 n_hat{EM_R(0.0), EM_R(0.0), EM_R(1.0)};
    const Real area = EM_R(0.5) * cross(v1 - v0, v2 - v0).norm();
    const Vec3 r_obs{EM_R(0.15), EM_R(0.1), EM_R(0.5)};

    Real Ib = EM_R(0.0);
    Vec3 Ia{};
    wilton_tri_integrals(r_obs, v0, v1, v2, n_hat, &Ib, &Ia);
    const Real I_R = wilton_tri_R_integral(r_obs, v0, v1, v2, n_hat);
    const Vec3 grad_inv_R = wilton_tri_grad_inv_R(r_obs, v0, v1, v2, n_hat);

    const TriangleQuadrature q100 = TriangleQuadrature::create(100);
    double ref_Ib = 0.0, ref_R = 0.0;
    double ref_Ia_x = 0.0, ref_Ia_y = 0.0, ref_Ia_z = 0.0;
    double ref_gx = 0.0, ref_gy = 0.0;
    for (int i = 0; i < q100.num_points(); ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const Vec3 rp = TriangleQuadrature::bary_point(
            v0, v1, v2, q100.l0()[iu], q100.l1()[iu], q100.l2()[iu]);
        const Vec3 diff = rp - r_obs;
        const double R = static_cast<double>(diff.norm());
        const double w = static_cast<double>(area * q100.w()[iu]);
        ref_Ib += w / R;
        ref_R += w * R;
        ref_Ia_x += w * static_cast<double>(diff.x) / R;
        ref_Ia_y += w * static_cast<double>(diff.y) / R;
        ref_Ia_z += w * static_cast<double>(diff.z) / R;
        // grad_S'(1/R) = -(r'_proj - r_proj) / R^3
        const double invR3 = 1.0 / (R * R * R);
        ref_gx += -w * static_cast<double>(diff.x) * invR3;
        ref_gy += -w * static_cast<double>(diff.y) * invR3;
    }

    const double wtol = kIsSinglePrecision ? 1e-4 : 1e-10;
    if (std::fabs(static_cast<double>(Ib) - ref_Ib) >= wtol * ref_Ib) {
        std::fprintf(stderr, "  Ib=%.17g ref_Ib=%.17g diff=%.3e\n",
                     static_cast<double>(Ib), ref_Ib,
                     std::fabs(static_cast<double>(Ib) - ref_Ib));
    }
    CHECK(std::fabs(static_cast<double>(Ib) - ref_Ib) < wtol * ref_Ib,
          "Wilton Ib matches numerical quadrature");
    CHECK(std::fabs(static_cast<double>(I_R) - ref_R) < wtol * ref_R,
          "Wilton R integral matches numerical quadrature");
    CHECK(std::fabs(static_cast<double>(Ia.x) - ref_Ia_x) < wtol,
          "Wilton Ia.x matches numerical quadrature");
    CHECK(std::fabs(static_cast<double>(Ia.y) - ref_Ia_y) < wtol,
          "Wilton Ia.y matches numerical quadrature");
    CHECK(std::fabs(static_cast<double>(Ia.z) - ref_Ia_z) < wtol,
          "Wilton Ia.z matches numerical quadrature");
    CHECK(std::fabs(static_cast<double>(grad_inv_R.x) - ref_gx) < wtol,
          "Wilton grad_S(1/R).x matches numerical quadrature");
    CHECK(std::fabs(static_cast<double>(grad_inv_R.y) - ref_gy) < wtol,
          "Wilton grad_S(1/R).y matches numerical quadrature");

    std::printf("PASS: test_quadrature_and_singularity\n");
    return 0;
}

int test_half_wave_dipole_and_reciprocity() {
    const ConductorMesh g =
        ConductorMesh::make_wire_dipole(EM_R(1.0), 20, EM_R(1e-3), 2, Vec3{});
    const BasisSpace b = BasisSpace::build(g);
    CHECK(b.num_wire() == 19 && b.num_total() == 19, "dipole N=19");

    const int port = b.find_nearest_wire_port(Vec3{});
    CHECK(port == 9, "center port index == 9");

    FdSource src;
    src.type = SourceType::WireVoltage;
    src.port_basis_idx = port;
    src.port_weight = EM_R(1.0);
    src.wave_type = WaveType::Unit;
    src.amplitude = EM_R(1.0);

    FdSolverConfig cfg;
    cfg.freqs_hz = {120e6, 135e6, 143e6, 150e6, 165e6};
    cfg.verbose = false;

    cfg.backend = SolverBackend::Auto;
    const FdSolution sol_auto = FdEfieSolver::solve_sweep(g, b, src, cfg);

    cfg.backend = SolverBackend::Cpu;
    const FdSolution sol_cpu = FdEfieSolver::solve_sweep(g, b, src, cfg);

    const double tol = kIsSinglePrecision ? 1e-4 : 1e-12;
    for (std::size_t fi = 0; fi < cfg.freqs_hz.size(); ++fi) {
        const double err = rel_l2_cplx(sol_auto.freq_slice(fi),
                                       sol_cpu.freq_slice(fi), b.num_total());
        CHECK(err < tol, "dipole auto vs cpu match");
    }

    double r_143 = 0.0, x_135 = 0.0, x_150 = 0.0;
    for (std::size_t fi = 0; fi < cfg.freqs_hz.size(); ++fi) {
        const Complex I_port =
            sol_auto.freq_slice(fi)[static_cast<std::size_t>(port)];
        const Complex Z_in = Complex{EM_R(1.0), EM_R(0.0)} / I_port;
        std::printf("  dipole f=%.0f MHz: Z_in = %.2f %+.2fj Ohm (backend=%s)\n",
                    cfg.freqs_hz[fi] * 1e-6, static_cast<double>(Z_in.real()),
                    static_cast<double>(Z_in.imag()),
                    sol_auto.backend_used.c_str());
        CHECK(Z_in.real() > EM_R(10.0), "dipole passivity R_in > 0");
        if (fi == 1) x_135 = static_cast<double>(Z_in.imag());
        if (fi == 2) r_143 = static_cast<double>(Z_in.real());
        if (fi == 3) x_150 = static_cast<double>(Z_in.imag());
    }
    CHECK(x_135 < 0.0 && x_150 > 0.0,
          "dipole capacitive -> inductive across resonance");
    CHECK(r_143 > 55.0 && r_143 < 90.0, "dipole resonant R_in near ~72 Ohm");

    // Lorentz reciprocity check: I_q^(p) == I_p^(q) (verifies Z = Z^T)
    FdSolverConfig rec_cfg;
    rec_cfg.freqs_hz = {145e6};
    rec_cfg.verbose = false;
    rec_cfg.backend = SolverBackend::Auto;

    FdSource src_p = src;
    src_p.port_basis_idx = 4;
    const FdSolution sp = FdEfieSolver::solve_sweep(g, b, src_p, rec_cfg);

    FdSource src_q = src;
    src_q.port_basis_idx = 13;
    const FdSolution sq = FdEfieSolver::solve_sweep(g, b, src_q, rec_cfg);

    const Complex Iq_from_p = sp.freq_slice(0)[13];
    const Complex Ip_from_q = sq.freq_slice(0)[4];
    const double rec_err = static_cast<double>(std::abs(Iq_from_p - Ip_from_q)) /
                           static_cast<double>(std::abs(Iq_from_p));
    CHECK(rec_err < tol, "dipole Lorentz reciprocity I_q^(p) == I_p^(q)");

    std::printf("PASS: test_half_wave_dipole_and_reciprocity (rec_err=%.3e)\n",
                rec_err);
    return 0;
}

int test_plate_and_monopole_meshes() {
    const std::string plate_msh =
        find_mesh_path("time_domain/examples/plate/plate.msh");
    const std::string mono_msh =
        find_mesh_path("time_domain/examples/monopole_plate/monopole_plate.msh");
    const double tol = kIsSinglePrecision ? 1e-4 : 1e-12;

    // 1. PEC plate plane-wave sweep
    {
        const ConductorMesh g =
            ConductorMesh::load_from_file(plate_msh, EM_R(1e-3), EM_R(1e-9));
        const BasisSpace b = BasisSpace::build(g);

        FdSource src;
        src.type = SourceType::PlaneWave;
        src.k_hat = Vec3{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
        src.E0 = Vec3{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
        src.r_ref = Vec3{};
        src.wave_type = WaveType::Unit;
        src.amplitude = EM_R(1.0);

        FdSolverConfig cfg;
        cfg.freqs_hz = {50e6, 100e6, 150e6};
        cfg.verbose = false;

        cfg.backend = SolverBackend::Auto;
        const FdSolution s_auto = FdEfieSolver::solve_sweep(g, b, src, cfg);

        cfg.backend = SolverBackend::Cpu;
        const FdSolution s_cpu = FdEfieSolver::solve_sweep(g, b, src, cfg);

#ifdef EM_FD_ENABLE_LAPACK
        cfg.backend = SolverBackend::Lapack;
        const FdSolution s_lap = FdEfieSolver::solve_sweep(g, b, src, cfg);
#endif

        for (std::size_t fi = 0; fi < cfg.freqs_hz.size(); ++fi) {
            const double err = rel_l2_cplx(s_auto.freq_slice(fi),
                                           s_cpu.freq_slice(fi), b.num_total());
            CHECK(err < tol, "plate auto vs cpu match");
#ifdef EM_FD_ENABLE_LAPACK
            const double err_lap = rel_l2_cplx(
                s_lap.freq_slice(fi), s_cpu.freq_slice(fi), b.num_total());
            CHECK(err_lap < tol, "plate lapack vs cpu match");
#endif
            double norm2 = 0.0;
            for (std::size_t n = 0; n < b.num_total(); ++n) {
                const Complex v = s_auto.freq_slice(fi)[n];
                CHECK(std::isfinite(static_cast<double>(v.real())) &&
                          std::isfinite(static_cast<double>(v.imag())),
                      "plate finite");
                norm2 += static_cast<double>(abs_sq(v));
            }
            CHECK(norm2 > 0.0, "plate non-zero current");
        }
        std::printf("PASS: test_plate_plane_wave (N=%zu, 3 freqs, backend=%s)\n",
                    b.num_total(), s_auto.backend_used.c_str());
    }

    // 2. Procedural 6x6 PEC plate exercising all 3 tiers (near + mid + far)
    {
        const ConductorMesh g =
            ConductorMesh::make_plate(EM_R(2.0), EM_R(2.0), 6, 6, EM_R(0.0));
        const BasisSpace b = BasisSpace::build(g);

        FdSource src;
        src.type = SourceType::PlaneWave;
        src.k_hat = Vec3{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
        src.E0 = Vec3{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
        src.r_ref = Vec3{};

        FdSolverConfig cfg;
        cfg.freqs_hz = {75e6, 125e6};
        cfg.verbose = false;

        cfg.backend = SolverBackend::Auto;
        const FdSolution s_auto = FdEfieSolver::solve_sweep(g, b, src, cfg);

        cfg.backend = SolverBackend::Cpu;
        const FdSolution s_cpu = FdEfieSolver::solve_sweep(g, b, src, cfg);

        for (std::size_t fi = 0; fi < cfg.freqs_hz.size(); ++fi) {
            const double err = rel_l2_cplx(s_auto.freq_slice(fi),
                                           s_cpu.freq_slice(fi), b.num_total());
            CHECK(err < tol, "6x6 plate all-tiers auto vs cpu match");
        }
        std::printf("PASS: test_6x6_plate_all_tiers (N=%zu, backend=%s)\n",
                    b.num_total(), s_auto.backend_used.c_str());
    }

    // 3. Monopole-on-plate (RWG + Wire + Junction)
    {
        const ConductorMesh g =
            ConductorMesh::load_from_file(mono_msh, EM_R(1e-3), EM_R(1e-9));
        const BasisSpace b = BasisSpace::build(g);
        CHECK(b.num_rwg() > 0 && b.num_wire() > 0 && b.num_junc() > 0,
              "monopole has RWG + Wire + Junc");

        const int port = b.find_nearest_wire_port(Vec3{});
        CHECK(port >= static_cast<int>(b.num_rwg()) &&
                  static_cast<std::size_t>(port) < b.num_total(),
              "monopole port valid");

        FdSource src;
        src.type = SourceType::WireVoltage;
        src.port_basis_idx = port;
        src.port_weight = EM_R(1.0);
        src.wave_type = WaveType::Unit;
        src.amplitude = EM_R(1.0);

        FdSolverConfig cfg;
        cfg.freqs_hz = {100e6, 150e6, 200e6};
        cfg.verbose = false;

        cfg.backend = SolverBackend::Auto;
        const FdSolution s_auto = FdEfieSolver::solve_sweep(g, b, src, cfg);

        cfg.backend = SolverBackend::Cpu;
        const FdSolution s_cpu = FdEfieSolver::solve_sweep(g, b, src, cfg);

        for (std::size_t fi = 0; fi < cfg.freqs_hz.size(); ++fi) {
            const double err = rel_l2_cplx(s_auto.freq_slice(fi),
                                           s_cpu.freq_slice(fi), b.num_total());
            CHECK(err < tol, "monopole auto vs cpu match");
            const Complex I_port =
                s_auto.freq_slice(fi)[static_cast<std::size_t>(port)];
            const Complex Z_in = Complex{EM_R(1.0), EM_R(0.0)} / I_port;
            std::printf("  monopole f=%.0f MHz: Z_in = %.2f %+.2fj Ohm\n",
                        cfg.freqs_hz[fi] * 1e-6,
                        static_cast<double>(Z_in.real()),
                        static_cast<double>(Z_in.imag()));
            CHECK(Z_in.real() > EM_R(0.0), "monopole passivity R_in > 0");
        }
        std::printf("PASS: test_monopole_plate (N=%zu, RWG+Wire+Junc, 3 freqs)\n",
                    b.num_total());
    }

    return 0;
}

int test_obj_loader() {
    const std::string obj_path = "/tmp/test_fd_em_cpp_plate_wire.obj";
    {
        std::ofstream ofs(obj_path);
        ofs << "# Simple 2-triangle quad + 2-segment wire\n";
        ofs << "v 0.0 0.0 0.0\n";
        ofs << "v 0.5 0.0 0.0\n";
        ofs << "v 0.5 0.5 0.0\n";
        ofs << "v 0.0 0.5 0.0\n";
        ofs << "v 0.0 0.0 0.25\n";
        ofs << "v 0.0 0.0 0.50\n";
        ofs << "f 1 2 3 4\n";
        ofs << "l 1 5 6\n";
    }
    const ConductorMesh g =
        ConductorMesh::load_from_file(obj_path, EM_R(1e-3), EM_R(1e-9));
    std::remove(obj_path.c_str());

    CHECK(g.num_tris() == 2 && g.num_segs() == 2, "OBJ loaded 2 tris + 2 segs");
    const BasisSpace b = BasisSpace::build(g);
    CHECK(b.num_rwg() == 1 && b.num_wire() == 1 && b.num_junc() == 1,
          "OBJ mesh built 1 RWG + 1 Wire + 1 Junc");

    FdSource src;
    src.type = SourceType::PlaneWave;
    src.k_hat = Vec3{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    src.E0 = Vec3{EM_R(1.0), EM_R(0.0), EM_R(0.0)};

    FdSolverConfig cfg;
    cfg.freqs_hz = {100e6};
    cfg.verbose = false;
    const FdSolution sol = FdEfieSolver::solve_sweep(g, b, src, cfg);
    CHECK(sol.I_sol.size() == b.num_total(), "OBJ solve succeeded");
    std::printf("PASS: test_obj_loader (N=%zu)\n", b.num_total());
    return 0;
}

}  // namespace

int main() {
    std::printf("=== test_fd_solver (C++17, precision: %s) ===\n",
                fd_em::kPrecisionName);
    if (test_quadrature_and_singularity() != 0) return 1;
    if (test_half_wave_dipole_and_reciprocity() != 0) return 1;
    if (test_plate_and_monopole_meshes() != 0) return 1;
    if (test_obj_loader() != 0) return 1;
    std::printf("ALL test_fd_solver PASSED!\n");
    return 0;
}
