#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "linalg/dense_matrix.hpp"
#include "mod_em/constants.hpp"
#include "mod_em/geometry.hpp"
#include "mod_em/laguerre.hpp"
#include "mod_em/quadrature.hpp"
#include "mod_em/spatial_basis.hpp"
#include "mod_em/vec3.hpp"

namespace mod_em {

// Analytical 1/R potential integrals over a flat triangle (Wilton et al. 1984;
// Dissertation Appendix B Eqs. B.8-B.12):
//   scalar_I = int_T (1 / R) dS'
//   vector_I = int_T (r' - r_proj) / R dS'  (tangent to triangle plane)
// allowing exact evaluation of int_T (r' - v_free) / R dS' = vector_I + (r_proj - v_free) * scalar_I.
class WiltonTriangleKernel {
  public:
    struct PotentialPair {
        double scalar_1_over_r = 0.0;   // int_T (1 / R) dS'
        Vec3 vector_rho_over_r;         // int_T (r' - r_proj) / R dS'
        Vec3 r_proj;                    // Projection of observation point r onto triangle plane
    };

    static PotentialPair integrate(const Vec3& obs_point, const TrianglePatch& tri);

    // Evaluate int_T (r' - v_free) / R dS' directly.
    static Vec3 integrate_linear_over_r(const Vec3& obs_point,
                                        const TrianglePatch& tri,
                                        const Vec3& v_free);
};

// Analytical 1D integrals over a straight thin-wire segment W: r'(xi) = p0 + xi*(p1 - p0),
// xi in [0, 1], with reduced kernel R_a = sqrt(|r - r'|^2 + a^2):
//   I0 = int_0^1 (1 / R_a) dxi
//   I1 = int_0^1 (xi / R_a) dxi
// (multiply by L for dL' integration).
class ThinWireKernel {
  public:
    struct LineMoments {
        double i0 = 0.0;  // int_0^1 dxi / R_a
        double i1 = 0.0;  // int_0^1 xi dxi / R_a
    };

    static LineMoments integrate(const Vec3& obs_point,
                                 const Vec3& p0,
                                 const Vec3& p1,
                                 double wire_radius);
};

// Analytical radial integrals along a Duffy ray r'(s) = v_J + s * q, s in [0, 1],
// for observation point r with offset d = r - v_J and optional regularization radius a_eff:
//   J0 = int_0^1 ds / R(s), J1 = int_0^1 s ds / R(s), J2 = int_0^1 s^2 ds / R(s).
class JunctionRayKernel {
  public:
    struct RayMoments {
        double j0 = 0.0;
        double j1 = 0.0;
        double j2 = 0.0;
    };

    static RayMoments integrate(const Vec3& obs_point,
                                const Vec3& vertex_pos,
                                const Vec3& ray_q,
                                double radius_eff = 0.0);
};

// Quadrature configuration controlling spatial accuracy (Appendix D recommends
// increased quadrature order for closely spaced patches and high Laguerre degrees).
struct QuadratureOptions {
    std::size_t tri_far_points = 7;
    std::size_t tri_near_points = 16;
    std::size_t tri_self_points = 16;
    double near_distance_ratio = 2.0;  // Use near quadrature when dist < ratio * max(diam_p, diam_q)
    std::size_t wire_quad_order = 6;
    std::size_t wire_near_order = 10;
    std::size_t junction_radial_order = 8;
    std::size_t junction_angle_order = 8;
};

// Computes static-like instantaneous Galerkin matrices alpha & beta [Eqs. (3.13a)-(3.13b)]
// and fused retarded Green's history contractions [Eqs. (3.19)-(3.24)] across all
// RWG, thin-wire, and connected wire-to-surface junction interactions.
class GalerkinInteractionEngine {
  public:
    GalerkinInteractionEngine(const BasisSpace& space,
                              const ThreeTermLaguerreBasis& temporal,
                              QuadratureOptions quad_opts = QuadratureOptions{});

    // Assemble symmetric matrices alpha_{mn} and beta_{mn} (N x N) with
    // exact singularity extraction (Appendix B).
    void assemble_static_matrices(linalg::DenseMatrix<Real>& alpha_out,
                                  linalg::DenseMatrix<Real>& beta_out) const;

    // Evaluate fused retarded history vectors at degree i >= 1 [Mei 2011 Eqs. (14)-(17),
    // Dissertation Eqs. (3.19)-(3.24)]:
    //   hist_A[m] = sum_{n=0}^{N-1} sum_{j=0}^{i-1} e_{n,j} * A_{m,n,i-j}
    //   hist_B[m] = sum_{n=0}^{N-1} sum_{j=0}^{i-1} d_{n,j} * B_{m,n,i-j}
    // where e_hist and d_hist store degree history row-major as (N x stride) with entry (n, j).
    void evaluate_fused_history(std::size_t degree_i,
                                const std::vector<double>& e_hist,
                                const std::vector<double>& d_hist,
                                std::size_t hist_stride,
                                std::vector<double>& hist_a_out,
                                std::vector<double>& hist_b_out) const;

    // Direct single-lag matrices A_{mn}^{(k)} and B_{mn}^{(k)} for lag k = i - j >= 1
    // [Eqs. (B.1)-(B.2)], provided for direct Eq. (3.18) cross-validation in tests.
    void assemble_single_lag_matrices(std::size_t lag_k,
                                      linalg::DenseMatrix<Real>& a_lag_out,
                                      linalg::DenseMatrix<Real>& b_lag_out) const;

  private:
    const BasisSpace& space_;
    const ThreeTermLaguerreBasis& temporal_;
    QuadratureOptions opts_;

    TriangleQuadratureRule tri_far_;
    TriangleQuadratureRule tri_near_;
    TriangleQuadratureRule tri_self_;
    GaussLegendreRule wire_far_;
    GaussLegendreRule wire_near_;
    GaussLegendreRule junc_radial_;
    GaussLegendreRule junc_angle_;

    // Precomputed quadrature point clouds for fast inner loops during MOD marching.
    struct TriQuadCache {
        std::vector<Vec3> pts;
        std::vector<double> w_area;  // weight * area
    };
    struct WireQuadCache {
        std::vector<Vec3> pts;
        std::vector<double> xi;
        std::vector<double> w_len;   // weight * length
    };
    struct JunctionFanSample {
        Vec3 pos;
        Vec3 f_dS;       // f_J(r) * dS * quad_weight
        double div_dS;   // (nabla_S . f_J) * dS * quad_weight
    };

    std::vector<TriQuadCache> tri_far_cache_;
    std::vector<TriQuadCache> tri_near_cache_;
    std::vector<TriQuadCache> tri_self_cache_;
    std::vector<WireQuadCache> wire_far_cache_;
    std::vector<WireQuadCache> wire_near_cache_;
    std::vector<std::vector<JunctionFanSample>> junction_fan_cache_;

    void build_quadrature_caches();
    bool triangles_are_near(std::size_t p, std::size_t q) const noexcept;
    bool wires_are_near(std::size_t p, std::size_t q) const noexcept;
    bool tri_wire_are_near(std::size_t tri_id, std::size_t wire_id) const noexcept;

    // Static assembly sub-blocks
    void assemble_tri_tri_static(std::vector<double>& alpha, std::vector<double>& beta) const;
    void assemble_wire_wire_static(std::vector<double>& alpha, std::vector<double>& beta) const;
    void assemble_tri_wire_static(std::vector<double>& alpha, std::vector<double>& beta) const;
    void assemble_junction_tri_static(std::vector<double>& alpha, std::vector<double>& beta) const;
    void assemble_junction_wire_static(std::vector<double>& alpha, std::vector<double>& beta) const;
    void assemble_junction_junction_static(std::vector<double>& alpha,
                                           std::vector<double>& beta) const;

    // Single-lag helper (for tests)
    void eval_pair_lag_kernel(double dist_r, std::size_t lag_k, double& g_k) const;
};

}  // namespace mod_em
