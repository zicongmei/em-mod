#include "mod_em/constants.hpp"
#include "mod_em/excitation.hpp"
#include "mod_em/geometry.hpp"
#include "mod_em/integrals.hpp"
#include "mod_em/laguerre.hpp"
#include "mod_em/quadrature.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace mod_em;

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

double factorial(std::size_t k) {
    double f = 1.0;
    for (std::size_t i = 2; i <= k; ++i) f *= static_cast<double>(i);
    return f;
}

void test_quadrature_exactness() {
    // 1. Verify Gauss-Legendre integrates polynomials up to degree 2n-1 on [0, 1]
    GaussLegendreRule gl(8);
    for (std::size_t deg = 0; deg <= 15; ++deg) {
        double num = 0.0;
        for (std::size_t i = 0; i < gl.size(); ++i) {
            num += gl.weights_01()[i] * std::pow(gl.nodes_01()[i], static_cast<double>(deg));
        }
        double exact = 1.0 / static_cast<double>(deg + 1);
        check(std::abs(num - exact) < 1e-13, "GaussLegendre exactness failed at deg=" + std::to_string(deg));
    }

    // 2. Verify Dunavant 7-point (degree 5) and 16-point (degree 7) and Stroud 6x6 (degree 11)
    auto check_tri_rule = [](const TriangleQuadratureRule& rule, std::size_t max_deg, const char* label) {
        for (std::size_t a = 0; a <= max_deg; ++a) {
            for (std::size_t b = 0; a + b <= max_deg; ++b) {
                std::size_t c = max_deg - a - b;
                double num = 0.0;
                for (const auto& s : rule.samples()) {
                    num += s.weight *
                           std::pow(s.bary[0], static_cast<double>(a)) *
                           std::pow(s.bary[1], static_cast<double>(b)) *
                           std::pow(s.bary[2], static_cast<double>(c));
                }
                // Normalized triangle weights integrate over unit-area reference triangle:
                //   2 * int_T l0^a l1^b l2^c dA = 2 * a! b! c! / (a + b + c + 2)!
                double exact = 2.0 * factorial(a) * factorial(b) * factorial(c) /
                               factorial(a + b + c + 2);
                check(std::abs(num - exact) < 1e-12,
                      std::string(label) + " monomial (" + std::to_string(a) + "," +
                          std::to_string(b) + "," + std::to_string(c) + ") err=" +
                          std::to_string(std::abs(num - exact)));
            }
        }
    };

    check_tri_rule(TriangleQuadratureRule::create(7), 5, "Dunavant-7");
    check_tri_rule(TriangleQuadratureRule::create(16), 7, "Dunavant-16");
    check_tri_rule(TriangleQuadratureRule::stroud_conical(6), 11, "Stroud-6x6");
    std::cout << "  [OK] quadrature monomial exactness (GL, Dunavant, Stroud conical)\n";
}

void test_laguerre_identities() {
    // 1. Orthogonality Eq. (A.5): int_0^inf phi_i(x) phi_j(x) dx = delta_{ij}
    const GaussLegendreRule gl(24);
    const std::size_t panels = 40;
    const double x_max = 120.0;
    const double dx = x_max / static_cast<double>(panels);
    const std::size_t max_p = 8;
    std::vector<double> gram((max_p + 1) * (max_p + 1), 0.0);
    std::vector<double> phi;

    for (std::size_t p = 0; p < panels; ++p) {
        for (std::size_t q = 0; q < gl.size(); ++q) {
            double x = (static_cast<double>(p) + gl.nodes_01()[q]) * dx;
            double w = dx * gl.weights_01()[q];
            ThreeTermLaguerreBasis::eval_phi_sequence(x, max_p, phi);
            for (std::size_t i = 0; i <= max_p; ++i) {
                for (std::size_t j = 0; j <= max_p; ++j) {
                    gram[i * (max_p + 1) + j] += w * phi[i] * phi[j];
                }
            }
        }
    }
    for (std::size_t i = 0; i <= max_p; ++i) {
        for (std::size_t j = 0; j <= max_p; ++j) {
            double expected = (i == j) ? 1.0 : 0.0;
            check(std::abs(gram[i * (max_p + 1) + j] - expected) < 1e-12,
                  "Laguerre orthogonality failed");
        }
    }

    // 2. Non-singular retarded Green's function limit Eq. (B.6) & branch continuity at x = 0.05
    const double s = 1.0e9;
    ThreeTermLaguerreBasis basis(s, 40);
    std::vector<double> g_zero;
    basis.eval_retarded_greens(0.0, 25, g_zero);
    const double exact_zero = -s / (physics::kFourPi * physics::kSpeedOfLight);
    for (std::size_t k = 0; k < 25; ++k) {
        check(std::abs(g_zero[k] - exact_zero) / std::abs(exact_zero) < 1e-13,
              "G_k(R=0) limit mismatch at k=" + std::to_string(k + 1));
    }

    const double r_below = 0.049999 * physics::kSpeedOfLight / s;
    const double r_above = 0.050001 * physics::kSpeedOfLight / s;
    std::vector<double> g_lo, g_hi;
    basis.eval_retarded_greens(r_below, 25, g_lo);
    basis.eval_retarded_greens(r_above, 25, g_hi);
    for (std::size_t k = 0; k < 25; ++k) {
        double rel = std::abs(g_hi[k] - g_lo[k]) / (std::abs(g_lo[k]) + 1e-30);
        check(rel < 2e-3, "Retarded Green's discontinuity across x=0.05 at k=" + std::to_string(k + 1));
    }

    // 3. Appendix C.4 Example 2: Gaussian pulse mu=20 ns, sigma=2 ns -> s_opt ~ 7.0680e8
    GaussianPulse ex2(1.0, 20.0e-9, 2.0e-9);
    const double s_opt = ex2.optimal_laguerre_scale();
    const double rel_s = std::abs(s_opt - 7.0710678e8) / 7.0710678e8;
    check(rel_s < 1e-3, "Appendix C Ex. 2 s_opt unexpected: " + std::to_string(s_opt));

    // 4. Smooth Yukawa limit at R -> 0: -s / (8 pi c0)
    const double y0 = basis.eval_yukawa_smooth(0.0);
    const double y_eps = basis.eval_yukawa_smooth(1e-8);
    const double y_exact = -s / (2.0 * physics::kFourPi * physics::kSpeedOfLight);
    check(std::abs(y0 - y_exact) / std::abs(y_exact) < 1e-14, "Yukawa smooth R=0 mismatch");
    check(std::abs(y_eps - y_exact) / std::abs(y_exact) < 1e-6, "Yukawa smooth small-R mismatch");

    std::cout << "  [OK] Laguerre identities, G_k(0) limit, App. C Ex. 2 (s_opt=" << s_opt << ")\n";
}

void test_analytical_kernels() {
    // 1. Wilton triangle 1/R & linear vector vs Stroud 20x20 numerical quadrature at off-plane point
    ConductorMesh m;
    auto v0 = m.add_vertex(Vec3(0.0, 0.0, 0.0));
    auto v1 = m.add_vertex(Vec3(0.3, 0.05, 0.0));
    auto v2 = m.add_vertex(Vec3(0.1, 0.28, 0.0));
    m.add_triangle(v0, v1, v2);
    const auto& tri = m.triangles()[0];

    const Vec3 obs(0.12, 0.09, 0.07);
    const auto wilton = WiltonTriangleKernel::integrate(obs, tri);
    const Vec3 lin_w = WiltonTriangleKernel::integrate_linear_over_r(obs, tri, tri.vertex(0));

    const auto fine = TriangleQuadratureRule::stroud_conical(32);
    double num_s = 0.0;
    Vec3 num_v(0.0, 0.0, 0.0);
    for (const auto& s : fine.samples()) {
        Vec3 r = tri.point_at_bary(s.bary);
        double inv_r = 1.0 / obs.distance_to(r);
        double w = s.weight * tri.area();
        num_s += w * inv_r;
        num_v += (r - tri.vertex(0)) * (w * inv_r);
    }
    check(std::abs(wilton.scalar_1_over_r - num_s) / num_s < 1e-11, "Wilton scalar 1/R mismatch");
    check((lin_w - num_v).norm() / num_v.norm() < 1e-11, "Wilton vector linear/R mismatch");

    // 2. ThinWireKernel vs high-order GL quadrature
    const Vec3 p0(0.0, 0.0, 0.0), p1(0.0, 0.0, 0.25);
    const double a = 0.002;
    const Vec3 wobs(0.01, -0.02, 0.11);
    const auto wm = ThinWireKernel::integrate(wobs, p0, p1, a);
    GaussLegendreRule gl(128);
    double wi0 = 0.0, wi1 = 0.0;
    for (std::size_t q = 0; q < gl.size(); ++q) {
        double xi = gl.nodes_01()[q];
        Vec3 rp = p0 + xi * (p1 - p0);
        double ra = std::sqrt((wobs - rp).norm_sq() + a * a);
        wi0 += gl.weights_01()[q] / ra;
        wi1 += gl.weights_01()[q] * xi / ra;
    }
    check(std::abs(wm.i0 - wi0) / wi0 < 1e-12, "ThinWireKernel I0 mismatch");
    check(std::abs(wm.i1 - wi1) / wi1 < 1e-12, "ThinWireKernel I1 mismatch");

    // 3. JunctionRayKernel (J0, J1, J2) vs high-order GL quadrature
    const Vec3 vj(0.0, 0.0, 0.0), qray(0.25, 0.12, 0.0), jobs(0.06, -0.05, 0.0);
    const auto rm = JunctionRayKernel::integrate(jobs, vj, qray, 0.0);
    double j0 = 0.0, j1 = 0.0, j2 = 0.0;
    for (std::size_t q = 0; q < gl.size(); ++q) {
        double s = gl.nodes_01()[q];
        double r = (jobs - (vj + s * qray)).norm();
        j0 += gl.weights_01()[q] / r;
        j1 += gl.weights_01()[q] * s / r;
        j2 += gl.weights_01()[q] * s * s / r;
    }
    check(std::abs(rm.j0 - j0) / j0 < 1e-11, "JunctionRayKernel J0 mismatch");
    check(std::abs(rm.j1 - j1) / j1 < 1e-11, "JunctionRayKernel J1 mismatch");
    check(std::abs(rm.j2 - j2) / j2 < 1e-11, "JunctionRayKernel J2 mismatch");

    std::cout << "  [OK] analytical potential kernels (Wilton, ThinWire, JunctionRay)\n";
}

}  // namespace

int main() {
    std::cout << "Running cpp_code math tests (Real=" << sizeof(Real) * 8 << "-bit)...\n";
    test_quadrature_exactness();
    test_laguerre_identities();
    test_analytical_kernels();
    std::cout << "All cpp_code math tests PASSED.\n";
    return 0;
}
