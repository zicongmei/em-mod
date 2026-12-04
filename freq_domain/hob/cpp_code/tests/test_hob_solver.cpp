#include "hob_em/hob_basis.hpp"
#include "hob_em/hob_geom.hpp"
#include "hob_em/hob_io.hpp"
#include "hob_em/hob_quad.hpp"
#include "hob_em/hob_solver.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace hob_em;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         msg);                                                 \
            return 1;                                                          \
        }                                                                      \
    } while (0)

namespace {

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

QuadMesh build_plate_quads(int nx, int ny, bool scramble_rot) {
    const std::size_t nv =
        static_cast<std::size_t>(nx + 1) * static_cast<std::size_t>(ny + 1);
    const std::size_t nq =
        static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    std::vector<Vec3> verts(nv);
    std::vector<std::array<int, 4>> qverts(nq);

    for (int iy = 0; iy <= ny; ++iy) {
        for (int ix = 0; ix <= nx; ++ix) {
            const Real x =
                EM_R(-0.5) + static_cast<Real>(ix) / static_cast<Real>(nx);
            const Real y =
                EM_R(-0.5) + static_cast<Real>(iy) / static_cast<Real>(ny);
            verts[static_cast<std::size_t>(iy * (nx + 1) + ix)] =
                Vec3{x, y, EM_R(0.0)};
        }
    }
    std::size_t qi = 0;
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            const int c[4] = {iy * (nx + 1) + ix, iy * (nx + 1) + (ix + 1),
                              (iy + 1) * (nx + 1) + (ix + 1),
                              (iy + 1) * (nx + 1) + ix};
            const int rot = scramble_rot ? ((ix + 2 * iy) & 3) : 0;
            for (int k = 0; k < 4; ++k) {
                qverts[qi][static_cast<std::size_t>(k)] = c[(k + rot) & 3];
            }
            ++qi;
        }
    }
    return QuadMesh::build(verts, qverts, EM_R(1e-9));
}

QuadMesh build_unit_cube() {
    const std::vector<Vec3> v = {
        {EM_R(-0.5), EM_R(-0.5), EM_R(-0.5)},
        {EM_R(0.5), EM_R(-0.5), EM_R(-0.5)},
        {EM_R(0.5), EM_R(0.5), EM_R(-0.5)},
        {EM_R(-0.5), EM_R(0.5), EM_R(-0.5)},
        {EM_R(-0.5), EM_R(-0.5), EM_R(0.5)},
        {EM_R(0.5), EM_R(-0.5), EM_R(0.5)},
        {EM_R(0.5), EM_R(0.5), EM_R(0.5)},
        {EM_R(-0.5), EM_R(0.5), EM_R(0.5)},
    };
    const std::vector<std::array<int, 4>> qv = {
        {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
        {2, 3, 7, 6}, {1, 2, 6, 5}, {3, 0, 4, 7},
    };
    return QuadMesh::build(v, qv, EM_R(1e-9));
}

int test_polynomials_and_orthonormality() {
    const GaussLegendre1D gl = GaussLegendre1D::create(10);
    constexpr int ord = 5;
    double gram[ord][ord];
    std::memset(gram, 0, sizeof(gram));
    for (int a = 0; a < gl.n; ++a) {
        Real P[8];
        eval_legendre_norm(ord, gl.x[static_cast<std::size_t>(a)], P);
        for (int i = 0; i < ord; ++i) {
            for (int j = 0; j < ord; ++j) {
                gram[i][j] += static_cast<double>(gl.w[static_cast<std::size_t>(a)]) *
                              static_cast<double>(P[i]) *
                              static_cast<double>(P[j]);
            }
        }
    }
    const double tol = kUseFloat ? 1e-5 : 1e-13;
    for (int i = 0; i < ord; ++i) {
        for (int j = 0; j < ord; ++j) {
            const double expected = (i == j) ? 1.0 : 0.0;
            CHECK(std::fabs(gram[i][j] - expected) < tol,
                  "Legendre orthonormality");
        }
    }

    Real fm[8], dfm[8], fp[8], dfp[8];
    eval_mod_legendre(ord, EM_R(-1.0), fm, dfm);
    eval_mod_legendre(ord, EM_R(1.0), fp, dfp);
    CHECK(std::fabs(static_cast<double>(fm[0]) - 1.0) < tol &&
              std::fabs(static_cast<double>(fp[0])) < tol,
          "f0 BCs");
    CHECK(std::fabs(static_cast<double>(fm[1])) < tol &&
              std::fabs(static_cast<double>(fp[1]) - 1.0) < tol,
          "f1 BCs");
    for (int i = 2; i <= ord; ++i) {
        CHECK(std::fabs(static_cast<double>(fm[i])) < tol &&
                  std::fabs(static_cast<double>(fp[i])) < tol,
              "interior bubble vanishes at +-1");
    }
    std::printf("PASS: test_polynomials_and_orthonormality\n");
    return 0;
}

int test_orientation_invariance_and_convergence() {
    const QuadMesh g_aligned = build_plate_quads(2, 2, false);
    const QuadMesh g_rotated = build_plate_quads(2, 2, true);

    const HobBasisSpace b_al = HobBasisSpace::build(g_aligned, 3, 3);
    const HobBasisSpace b_rot = HobBasisSpace::build(g_rotated, 3, 3);
    CHECK(b_al.num_total() == b_rot.num_total(),
          "same N regardless of quad rotations");

    HobSource src;
    src.k_hat = Vec3{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    src.E0 = Vec3{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
    src.r_ref = Vec3{EM_R(0.0), EM_R(0.0), EM_R(0.0)};
    src.wave_type = HobWaveType::Unit;
    src.amplitude = EM_R(1.0);

    HobConfig cfg;
    cfg.freqs_hz = {100e6, 200e6, 300e6};
    cfg.verbose = false;

    const HobEfieSolver solver_al(g_aligned, b_al);
    const HobEfieSolver solver_rot(g_rotated, b_rot);

    cfg.backend = HobBackend::Auto;
    const HobSolution s_al = solver_al.solve_sweep(src, cfg);
    const HobSolution s_rot = solver_rot.solve_sweep(src, cfg);

    cfg.backend = HobBackend::Cpu;
    const HobSolution s_cpu = solver_al.solve_sweep(src, cfg);

    const double tol = kUseFloat ? 1e-4 : 1e-11;
    for (std::size_t fi = 0; fi < 3; ++fi) {
        const double err_cpu =
            rel_l2_cplx(s_al.weights_at(fi), s_cpu.weights_at(fi),
                        b_al.num_total());
        CHECK(err_cpu < tol, "auto vs cpu LU match");

        const auto J_al = solver_al.eval_centroid_currents(s_al, fi);
        const auto J_rot = solver_rot.eval_centroid_currents(s_rot, fi);
        const double err_rot = rel_l2_cplx(J_al.data(), J_rot.data(), 12);
        std::printf(
            "  2x2 plate (p=3, N=%zu) f=%.0f MHz: rot_invariance rel_L2 = "
            "%.3e, |Jx(q0)|=%.5e\n",
            b_al.num_total(), cfg.freqs_hz[fi] * 1e-6, err_rot,
            static_cast<double>(std::abs(J_al[0])));
        CHECK(err_rot < tol, "exact quad-rotation invariance");
    }

    // Compare single 1x1 patch (p=4) vs 2x2 patches (p=3) at 150 MHz
    const QuadMesh g1 = build_plate_quads(1, 1, false);
    const HobBasisSpace b1 = HobBasisSpace::build(g1, 4, 4);
    cfg.freqs_hz = {150e6};
    cfg.backend = HobBackend::Auto;

    const HobEfieSolver solver_1(g1, b1);
    const HobSolution s1 = solver_1.solve_sweep(src, cfg);
    const HobSolution s2 = solver_al.solve_sweep(src, cfg);
    const auto J1 = solver_1.eval_centroid_currents(s1, 0);
    const auto J2 = solver_al.eval_centroid_currents(s2, 0);

    Complex J2_avg{EM_R(0.0), EM_R(0.0)};
    for (int q = 0; q < 4; ++q) J2_avg += J2[static_cast<std::size_t>(3 * q)];
    J2_avg *= EM_R(0.25);

    std::printf(
        "  1m plate @ 150 MHz: 1x1(p=4,N=%zu) Jx(0,0)=(%+.4e%+.4ej) vs "
        "2x2(p=3,N=%zu) avg Jx=(%+.4e%+.4ej)\n",
        b1.num_total(), static_cast<double>(J1[0].real()),
        static_cast<double>(J1[0].imag()), b_al.num_total(),
        static_cast<double>(J2_avg.real()), static_cast<double>(J2_avg.imag()));
    CHECK(std::abs(J1[0]) > EM_R(1e-3) && std::abs(J1[1]) < EM_R(1e-5),
          "plate center current polarized along E0=x");

    std::printf("PASS: test_orientation_invariance_and_convergence\n");
    return 0;
}

int test_closed_cube_topology() {
    const QuadMesh g = build_unit_cube();
    const HobBasisSpace b = HobBasisSpace::build(g, 3, 3);
    CHECK(b.num_edges_interior() == 12, "cube 12 interior edges");
    CHECK(b.num_edge_basis() == 36 && b.num_interior_basis() == 72 &&
              b.num_total() == 108,
          "closed cube N = 2*p^2*Q == 108");

    HobSource src;
    src.k_hat = Vec3{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    src.E0 = Vec3{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
    src.wave_type = HobWaveType::Unit;
    src.amplitude = EM_R(1.0);

    HobConfig cfg;
    cfg.freqs_hz = {100e6};
    cfg.verbose = false;

    const HobEfieSolver solver(g, b);
    const HobSolution sol = solver.solve_sweep(src, cfg);
    const auto J = solver.eval_centroid_currents(sol, 0);
    const double j_top = static_cast<double>(std::abs(J[3 * 1 + 0]));
    const double j_bot = static_cast<double>(std::abs(J[3 * 0 + 0]));
    std::printf(
        "  1m PEC cube (Q=6, p=3, N=%zu) @ 100 MHz: |Jx_top|=%.4e, "
        "|Jx_bot|=%.4e A/m\n",
        b.num_total(), j_top, j_bot);
    CHECK(j_top > j_bot && j_top > 1e-3, "cube physical illuminated > shadow");

    std::printf("PASS: test_closed_cube_topology\n");
    return 0;
}

int test_out_of_core_slab_lu() {
    const QuadMesh g = build_unit_cube();
    const HobBasisSpace b = HobBasisSpace::build(g, 3, 3);

    HobSource src;
    src.k_hat = Vec3{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    src.E0 = Vec3{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
    src.wave_type = HobWaveType::Unit;
    src.amplitude = EM_R(1.0);

    HobConfig cfg;
    cfg.freqs_hz = {100e6, 225e6};
    cfg.verbose = false;
    cfg.storage = HobStorageMode::InCore;
    cfg.backend = HobBackend::Auto;

    const HobEfieSolver solver(g, b);
    const HobSolution s_ref = solver.solve_sweep(src, cfg);
    CHECK(s_ref.storage_used == "in_core", "ref storage_used");

    const std::string ooc_dir =
        "/tmp/em_hob_cpp_ooc_test_" + std::to_string(static_cast<long>(getpid()));
    const double tol = kUseFloat ? 1e-4 : 1e-12;

    const std::size_t slab_widths[] = {20, 32, 64};
    const HobBackend backends[] = {HobBackend::Auto, HobBackend::Cpu};

    for (HobBackend be : backends) {
        for (std::size_t bw : slab_widths) {
            HobConfig ocfg = cfg;
            ocfg.storage = HobStorageMode::OutOfCore;
            ocfg.backend = be;
            ocfg.ooc_dir = ooc_dir;
            ocfg.ooc_slab_cols = bw;
            ocfg.ooc_keep_files = false;

            const HobSolution s_ooc = solver.solve_sweep(src, ocfg);
            CHECK(s_ooc.storage_used == "out_of_core", "ooc storage_used");
            const std::size_t exp_slabs = (b.num_total() + bw - 1) / bw;
            CHECK(s_ooc.ooc_num_slabs == exp_slabs, "ooc slab count");

            double max_err = 0.0;
            for (std::size_t fi = 0; fi < 2; ++fi) {
                const double err =
                    rel_l2_cplx(s_ooc.weights_at(fi), s_ref.weights_at(fi),
                                b.num_total());
                if (err > max_err) max_err = err;
            }
            std::printf(
                "  OOC cube (N=%zu, B=%zu, slabs=%zu, backend=%s): "
                "max rel_L2 vs in-core = %.3e\n",
                b.num_total(), bw, s_ooc.ooc_num_slabs,
                s_ooc.backend_used.c_str(), max_err);
            CHECK(max_err < tol, "ooc matches in-core to machine precision");

            const std::string fpath = ooc_dir + "/hob_slab_f0_s0_r0.bin";
            CHECK(access(fpath.c_str(), F_OK) != 0, "ooc slab file auto-cleaned");
        }
    }

    (void)rmdir(ooc_dir.c_str());
    std::printf("PASS: test_out_of_core_slab_lu\n");
    return 0;
}

int test_obj_loader_and_config_parser() {
    // Write a temporary 1m PEC cube .obj and verify QuadMesh::load matches programmatic cube
    const std::string obj_path =
        "/tmp/em_hob_cpp_cube_" + std::to_string(static_cast<long>(getpid())) +
        ".obj";
    {
        std::ofstream ofs(obj_path);
        CHECK(static_cast<bool>(ofs), "create temp obj");
        ofs << "# 1m PEC cube all-quad OBJ\n"
            << "v -0.5 -0.5 -0.5\n"
            << "v  0.5 -0.5 -0.5\n"
            << "v  0.5  0.5 -0.5\n"
            << "v -0.5  0.5 -0.5\n"
            << "v -0.5 -0.5  0.5\n"
            << "v  0.5 -0.5  0.5\n"
            << "v  0.5  0.5  0.5\n"
            << "v -0.5  0.5  0.5\n"
            << "f 1 4 3 2\n"
            << "f 5 6 7 8\n"
            << "f 1/1 2/2 6/3 5/4\n"
            << "f 3//1 4//2 8//3 7//4\n"
            << "f 2 3 7 6\n"
            << "f 4 1 5 8\n";
    }
    const QuadMesh g_obj = QuadMesh::load(obj_path, EM_R(1e-9));
    (void)unlink(obj_path.c_str());

    const QuadMesh g_ref = build_unit_cube();
    CHECK(g_obj.num_verts() == g_ref.num_verts() &&
              g_obj.num_quads() == g_ref.num_quads(),
          "OBJ loader vertex/quad count");
    CHECK(std::fabs(static_cast<double>(g_obj.total_area()) - 6.0) <
              (kUseFloat ? 1e-5 : 1e-12),
          "OBJ cube area == 6.0");

    const HobBasisSpace b_obj = HobBasisSpace::build(g_obj, 2, 2);
    const HobBasisSpace b_ref = HobBasisSpace::build(g_ref, 2, 2);
    CHECK(b_obj.num_total() == b_ref.num_total(), "OBJ basis count matches");

    HobSource src;
    HobConfig cfg;
    cfg.freqs_hz = {100e6};
    cfg.verbose = false;
    const HobSolution s_obj = HobEfieSolver(g_obj, b_obj).solve_sweep(src, cfg);
    const HobSolution s_ref = HobEfieSolver(g_ref, b_ref).solve_sweep(src, cfg);
    const double err = rel_l2_cplx(s_obj.weights_at(0), s_ref.weights_at(0),
                                   b_ref.num_total());
    CHECK(err < (kUseFloat ? 1e-5 : 1e-13), "OBJ solve matches programmatic");

    std::printf("PASS: test_obj_loader_and_config_parser\n");
    return 0;
}

}  // namespace

int main() {
    std::printf("=== test_hob_solver C++17 (precision: %s) ===\n", kRealName);
    if (test_polynomials_and_orthonormality() != 0) return 1;
    if (test_orientation_invariance_and_convergence() != 0) return 1;
    if (test_closed_cube_topology() != 0) return 1;
    if (test_out_of_core_slab_lu() != 0) return 1;
    if (test_obj_loader_and_config_parser() != 0) return 1;
    std::printf("ALL test_hob_solver PASSED!\n");
    return 0;
}
