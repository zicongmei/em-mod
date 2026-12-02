#include "linalg/cpu_solver.hpp"
#include "mod_em/excitation.hpp"
#include "mod_em/geometry.hpp"
#include "mod_em/integrals.hpp"
#include "mod_em/laguerre.hpp"
#include "mod_em/quadrature.hpp"
#include "mod_em/spatial_basis.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

using namespace mod_em;

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

void test_basis_kcl_and_topology() {
    // Monopole on 1m x 1m plate (4x4 grid = 32 triangles, 40 interior edges, 8 wire segs):
    // Expect: 40 RWG bases, 7 interior wire bases, 1 connected wire-to-surface junction basis.
    const ConductorMesh mesh = ConductorMesh::make_monopole_on_plate(1.0, 4, 0.5, 8, 0.002);
    const BasisSpace space(mesh);

    check(space.num_rwg() == 40, "Expected 40 RWG bases, got " + std::to_string(space.num_rwg()));
    check(space.num_wire() == 7, "Expected 7 wire bases, got " + std::to_string(space.num_wire()));
    check(space.num_junction() == 1,
          "Expected 1 junction basis, got " + std::to_string(space.num_junction()));

    // Verify charge neutrality of every RWG basis
    for (std::size_t id : space.rwg_ids()) {
        const auto& rwg = space.as_rwg(id);
        double q_plus = rwg.divergence(true) * mesh.triangles()[rwg.tri_plus()].area();
        double q_minus = rwg.divergence(false) * mesh.triangles()[rwg.tri_minus()].area();
        check(std::abs(q_plus + q_minus) < 1e-13, "RWG charge neutrality violated");
    }

    // Verify charge neutrality of every WireTriangular basis
    for (std::size_t id : space.wire_ids()) {
        const auto& wb = space.as_wire(id);
        double q_plus = wb.divergence(true) * wb.len_plus();
        double q_minus = wb.divergence(false) * wb.len_minus();
        check(std::abs(q_plus + q_minus) < 1e-13, "Wire basis charge neutrality violated");
    }

    // Verify exact KCL & charge neutrality of WireSurfaceJunctionBasis
    const auto& junc = space.as_junction(space.junction_ids()[0]);
    const double q_wire = junc.divergence_wire() * junc.wire_length();
    check(std::abs(q_wire + 1.0) < 1e-14, "Junction wire charge must be -1");

    const GaussLegendreRule gl(16);
    double q_surf = 0.0;
    for (const auto& ft : junc.fan()) {
        for (std::size_t ir = 0; ir < gl.size(); ++ir) {
            const double u = gl.nodes_01()[ir];
            const double s = u * u;
            const double ds = 2.0 * u * gl.weights_01()[ir];
            for (std::size_t it = 0; it < gl.size(); ++it) {
                q_surf += junc.divergence_surface_dS(ft, s, gl.nodes_01()[it]) * ds * gl.weights_01()[it];
            }
        }
    }
    check(std::abs(q_surf - 1.0) < 1e-10,
          "Junction surface fan charge must be +1, got " + std::to_string(q_surf));
    check(std::abs(q_wire + q_surf) < 1e-10, "Junction total charge neutrality violated");

    // Verify radial flux entering vertex matches wire current leaving vertex (= 1.0)
    const Vec3 wire_val_at_base = junc.eval_wire(junc.vertex_pos());
    check(std::abs(wire_val_at_base.norm() - 1.0) < 1e-14, "Junction wire value at vertex must be 1");

    std::cout << "  [OK] basis topology & KCL charge neutrality (RWG=" << space.num_rwg()
              << ", WIRE=" << space.num_wire() << ", JUNCTION=" << space.num_junction()
              << ", q_surf=" << q_surf << ")\n";
}

void test_matrix_symmetry_spd_and_port_guard() {
    const ConductorMesh mesh = ConductorMesh::make_monopole_on_plate(1.0, 2, 0.5, 4, 0.002);
    const BasisSpace space(mesh);
    const double s = 1.0e9;
    const ThreeTermLaguerreBasis temporal(s, 10);
    const GalerkinInteractionEngine engine(space, temporal);

    linalg::DenseMatrix<Real> alpha, beta;
    engine.assemble_static_matrices(alpha, beta);

    const std::size_t n = space.size();
    const double coeff_a = 0.25 * s * s * physics::kPermeability0;
    const double coeff_b = 1.0 / physics::kPermittivity0;
    linalg::DenseMatrix<Real> z(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            check(std::abs(static_cast<double>(alpha(i, j)) - static_cast<double>(alpha(j, i))) < 1e-12,
                  "alpha symmetry failed");
            check(std::abs(static_cast<double>(beta(i, j)) - static_cast<double>(beta(j, i))) < 1e-12,
                  "beta symmetry failed");
            z(i, j) = static_cast<Real>(coeff_a * static_cast<double>(alpha(i, j)) +
                                        coeff_b * static_cast<double>(beta(i, j)));
        }
    }

    // Z must be strictly symmetric positive definite (Cholesky succeeds!)
    linalg::CpuLinearSolver cholesky_check;
    cholesky_check.factorize(z, linalg::SymmetryHint::SymmetricPositiveDefinite);
    check(cholesky_check.used_cholesky(), "Combined RWG+Wire+Junction Z matrix must be SPD!");

    // Enforce user requirement: WireDeltaGapSource MUST reject RWG surface edge bases.
    auto pulse = std::make_shared<GaussianPulse>(1.0, 10e-9, 2e-9);
    const std::size_t rwg_id = space.rwg_ids().at(0);
    bool rejected_rwg = false;
    try {
        auto bad_src = WireDeltaGapSource::at_basis(rwg_id, pulse);
        (void)bad_src.resolve_ports(space);
    } catch (const std::invalid_argument&) {
        rejected_rwg = true;
    }
    check(rejected_rwg, "WireDeltaGapSource must reject RWG surface edge basis");

    // Must accept junction basis and wire basis
    auto good_junc = WireDeltaGapSource::at_basis(space.junction_ids().at(0), pulse);
    auto resolved = good_junc.resolve_ports(space);
    check(resolved.size() == 1 && resolved[0].first == space.junction_ids().at(0),
          "WireDeltaGapSource should accept junction basis");

    std::cout << "  [OK] combined RWG+Wire+Junction Z is SPD & voltage port guard enforced\n";
}

void test_gmsh_msh_v2_and_v4() {
    // 1. Gmsh v2.2 round-trip on monopole-on-plate preserving topology & wire radius metadata
    const ConductorMesh orig = ConductorMesh::make_monopole_on_plate(1.0, 4, 0.5, 6, 0.0025);
    const std::string p_v2 = "/tmp/cpp_test_mono_v2.msh";
    orig.save_to_msh(p_v2);
    const ConductorMesh rel = ConductorMesh::load_from_file(p_v2, 0.0005);
    std::remove(p_v2.c_str());

    const BasisSpace bs_orig(orig);
    const BasisSpace bs_rel(rel);
    check(bs_rel.num_rwg() == bs_orig.num_rwg(), "Gmsh v2.2 RWG count mismatch");
    check(bs_rel.num_wire() == bs_orig.num_wire(), "Gmsh v2.2 Wire count mismatch");
    check(bs_rel.num_junction() == bs_orig.num_junction(), "Gmsh v2.2 Junction count mismatch");
    check(std::abs(rel.wires().at(0).radius() - 0.0025) < 1e-7,
          "Gmsh v2.2 wire radius from $PhysicalNames mismatch");

    // 2. Gmsh v4.1 ASCII with non-contiguous node tags, untagged boundary curve (filtered out),
    //    and tagged 2-segment monopole wire with radius=0.003.
    const std::string p_v4 = "/tmp/cpp_test_mono_v41.msh";
    {
        std::ofstream ofs(p_v4);
        ofs << "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
            << "$PhysicalNames\n2\n"
            << "1 10 \"monopole_r=0.003\"\n"
            << "2 20 \"PEC_plate\"\n"
            << "$EndPhysicalNames\n"
            << "$Entities\n0 2 1 0\n"
            << "1 0 0 0 1 0 0 0 0\n"
            << "2 0 0 0 0 0 0.5 1 10 0\n"
            << "1 0 0 0 1 1 0 1 20 0\n"
            << "$EndEntities\n"
            << "$Nodes\n2 6 10 60\n"
            << "2 1 0 4\n10\n20\n30\n40\n"
            << "0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
            << "1 2 0 2\n50\n60\n"
            << "0 0 0.25\n0 0 0.5\n"
            << "$EndNodes\n"
            << "$Elements\n3 5 1 5\n"
            << "1 1 1 1\n1 10 20\n"
            << "1 2 1 2\n2 10 50\n3 50 60\n"
            << "2 1 2 2\n4 10 20 30\n5 10 30 40\n"
            << "$EndElements\n";
    }
    const ConductorMesh m4 = ConductorMesh::load_from_file(p_v4, 0.001);
    std::remove(p_v4.c_str());

    check(m4.num_triangles() == 2, "Gmsh v4.1 expected 2 triangles");
    check(m4.num_wires() == 2, "Gmsh v4.1 expected 2 wires (boundary curve must be filtered out)");
    check(std::abs(m4.wires().at(0).radius() - 0.003) < 1e-7,
          "Gmsh v4.1 wire radius tag mismatch");
    const BasisSpace bs4(m4);
    check(bs4.num_rwg() == 1 && bs4.num_wire() == 1 && bs4.num_junction() == 1,
          "Gmsh v4.1 basis counts mismatch");

    // 3. Reject non-Gmsh input (e.g., Wavefront .obj)
    const std::string p_bad = "/tmp/cpp_test_not_msh.obj";
    {
        std::ofstream ofs(p_bad);
        ofs << "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    }
    bool rejected_non_msh = false;
    try {
        (void)ConductorMesh::load_from_file(p_bad, 0.001);
    } catch (const std::runtime_error&) {
        rejected_non_msh = true;
    }
    std::remove(p_bad.c_str());
    check(rejected_non_msh, "ConductorMesh::load_from_file must reject non-Gmsh input");

    std::cout << "  [OK] Gmsh .msh v2.2 round-trip, v4.1 ASCII, boundary filter, and non-Gmsh rejection\n";
}

}  // namespace

int main() {
    std::cout << "Running cpp_code basis tests (Real=" << sizeof(Real) * 8 << "-bit)...\n";
    test_basis_kcl_and_topology();
    test_matrix_symmetry_spd_and_port_guard();
    test_gmsh_msh_v2_and_v4();
    std::cout << "All cpp_code basis tests PASSED.\n";
    return 0;
}
