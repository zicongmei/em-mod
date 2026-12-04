#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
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
// Defaults match c_code's 3-tier triangle (16/7/3) and 2-tier wire (12/4) rules.
struct QuadratureOptions {
    std::size_t tri_near_points = 16;
    std::size_t tri_mid_points = 7;
    std::size_t tri_far_points = 3;
    std::size_t tri_self_points = 16;
    double near_distance_ratio = 2.0;  // Tier 0 (near): dist < near_ratio * max(diam_p, diam_q)
    double mid_distance_ratio = 5.0;   // Tier 1 (mid): near <= dist < mid_ratio * h; Tier 2 (far): >= mid
    std::size_t wire_quad_order = 4;
    std::size_t wire_near_order = 12;
    std::size_t junction_radial_order = 8;
    std::size_t junction_angle_order = 8;
};

class CudaTriangleMarcher;
class CudaRwgAssembler;

// Target buffer descriptor for column-major static matrix assembly.
// Supports full N x N (single-node), 2D block-cyclic distributed tiles (MPI),
// and Out-of-Core column slabs [col0, col1).
struct MatrixAssemblyTarget {
    Real* alpha = nullptr;
    Real* beta = nullptr;
    std::size_t n = 0;
    bool distributed = false;
    bool ooc_mode = false;
    std::size_t col0 = 0;
    std::size_t col1 = 0;
    std::size_t mb = 0;
    std::size_t nb = 0;
    std::size_t nprow = 1;
    std::size_t npcol = 1;
    std::size_t myrow = 0;
    std::size_t mycol = 0;
    std::size_t lld = 0;
    std::size_t loc_n = 0;
};

// Computes static-like instantaneous Galerkin matrices alpha & beta [Eqs. (3.13a)-(3.13b)]
// and fused retarded Green's history contractions [Eqs. (3.19)-(3.24)] across all
// RWG, thin-wire, and connected wire-to-surface junction interactions.
class GalerkinInteractionEngine {
  public:
    // Persistent element-level triangle-triangle marching accelerator supporting
    // both zero-gather 8-obs x 1-src SIMD on CPU and 3-tier fused CUDA kernels on GPU.
    class TriangleMarchState {
      public:
        TriangleMarchState(const GalerkinInteractionEngine& engine,
                           std::size_t max_degree,
                           bool use_cuda,
                           bool strict_cuda = false);
        ~TriangleMarchState();

        TriangleMarchState(const TriangleMarchState&) = delete;
        TriangleMarchState& operator=(const TriangleMarchState&) = delete;

        void set_obs_partition(std::size_t obs_offset, std::size_t obs_stride) noexcept;

        bool using_cuda() const noexcept {
#ifdef LINALG_HAVE_CUDA
            return cuda_marcher_ != nullptr;
#else
            return false;
#endif
        }

        // Populate element-level source history slices E_tri, D_tri for solved degree j.
        void push_degree(std::size_t deg_j,
                         const std::vector<double>& e_cur,
                         const std::vector<double>& d_cur);

        // Accumulate triangle-triangle retarded history into hist_a_out, hist_b_out at degree i >= 1.
        void accumulate_degree(std::size_t deg_i,
                               std::vector<double>& hist_a_out,
                               std::vector<double>& hist_b_out) const;

      private:
        const GalerkinInteractionEngine& engine_;
        std::size_t num_tris_ = 0;
        std::size_t max_degree_ = 0;
        std::size_t deg_count_ = 0;
        std::size_t obs_offset_ = 0;
        std::size_t obs_stride_ = 1;
        Real scale_s_ = Real{0};
        Real far_ratio_ = Real{5};

        std::array<int, 3> n_pts_ = {0, 0, 0};
        std::array<std::size_t, 3> q_total_ = {0, 0, 0};
        std::array<std::vector<Real>, 3> pos_x_;
        std::array<std::vector<Real>, 3> pos_y_;
        std::array<std::vector<Real>, 3> pos_z_;
        std::array<std::vector<Real>, 3> aw_;

        std::vector<Real> tri_cx_, tri_cy_, tri_cz_, tri_h_;
        std::vector<std::uint8_t> tri_has_rwg_;

        std::vector<std::uint32_t> near_ptr_, near_idx_;
        std::vector<std::uint32_t> mid_ptr_, mid_idx_;

        std::vector<Real> inv_k_, c1_k_, c2_k_;

        // Element-major (degree-contiguous) SoA history:
        //   Ex[tier][pt * deg_count + j], D[tri * deg_count + j]
        std::array<std::vector<Real>, 3> ex_, ey_, ez_;
        std::vector<Real> d_tri_;

        // Scratch buffers for far-tier CPU output / CUDA D2H & H2D staging
        mutable std::vector<Real> far_wx_, far_wy_, far_wz_, far_s_;
#ifdef LINALG_HAVE_CUDA
        std::array<std::vector<Real>, 3> slice_ex_, slice_ey_, slice_ez_;
        std::vector<Real> slice_d_;
        mutable std::array<std::vector<Real>, 3> gpu_wx_, gpu_wy_, gpu_wz_, gpu_s_;
        std::unique_ptr<CudaTriangleMarcher> cuda_marcher_;
#endif
    };

    GalerkinInteractionEngine(const BasisSpace& space,
                              const ThreeTermLaguerreBasis& temporal,
                              QuadratureOptions quad_opts = QuadratureOptions{});

    // Assemble symmetric matrices alpha_{mn} and beta_{mn} (N x N) with
    // exact singularity extraction (Appendix B).
    void assemble_static_matrices(linalg::DenseMatrix<Real>& alpha_out,
                                  linalg::DenseMatrix<Real>& beta_out) const;

#ifdef LINALG_HAVE_CUDA
    // Create reusable GPU RWG assembler uploading triangle geometry and 3 quadrature tiers once.
    // Returns nullptr if CUDA is unavailable, non-manifold >4 bases/tri, or tri_self != tri_near.
    std::unique_ptr<CudaRwgAssembler> create_cuda_rwg_assembler() const;
#endif

    // Assemble alpha, beta (and optionally Z = coeff_a * alpha + coeff_b * beta) into a
    // full N x N buffer, 2D block-cyclic tile, or Out-of-Core column slab.
    // Uses GPU 3-tier RWG assembly when compiled with USE_CUDA=1 and allow_gpu == true,
    // followed by CPU wire and wire-surface junction overlay.
    void assemble_static_target(const MatrixAssemblyTarget& target,
                                Real* z_out = nullptr,
                                double coeff_a = 0.0,
                                double coeff_b = 0.0,
                                bool allow_gpu = false,
                                CudaRwgAssembler* reusable_gpu_asm = nullptr,
                                Real* d_slab_ext = nullptr,
                                bool combine_z_on_dev = false,
                                bool* out_z_on_device = nullptr) const;

    // Create persistent accelerated triangle-triangle marching state (CPU SIMD or CUDA).
    std::unique_ptr<TriangleMarchState> create_triangle_march_state(
        std::size_t max_degree,
        bool use_cuda,
        bool strict_cuda = false) const;

    // Evaluate non-triangle (wire-wire, tri-wire, junction) fused retarded history into
    // hist_a_out, hist_b_out (additive, does not zero outputs). Supports optional MPI
    // observation partitioning via (obs_offset, obs_stride).
    void accumulate_non_tri_history(std::size_t degree_i,
                                    const std::vector<double>& e_hist,
                                    const std::vector<double>& d_hist,
                                    std::size_t hist_stride,
                                    std::vector<double>& hist_a_out,
                                    std::vector<double>& hist_b_out,
                                    std::size_t obs_offset = 0,
                                    std::size_t obs_stride = 1) const;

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
                                std::vector<double>& hist_b_out,
                                std::size_t obs_offset = 0,
                                std::size_t obs_stride = 1) const;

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
    TriangleQuadratureRule tri_mid_;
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
    std::vector<TriQuadCache> tri_mid_cache_;
    std::vector<TriQuadCache> tri_near_cache_;
    std::vector<TriQuadCache> tri_self_cache_;
    std::vector<WireQuadCache> wire_far_cache_;
    std::vector<WireQuadCache> wire_near_cache_;
    std::vector<std::vector<JunctionFanSample>> junction_fan_cache_;

    void build_quadrature_caches();
    int classify_tri_pair(std::size_t p, std::size_t q) const noexcept;
    int classify_tri_wire(std::size_t tri_id, std::size_t wire_id) const noexcept;
    bool triangles_are_near(std::size_t p, std::size_t q) const noexcept;
    bool wires_are_near(std::size_t p, std::size_t q) const noexcept;
    bool tri_wire_are_near(std::size_t tri_id, std::size_t wire_id) const noexcept;
    const TriQuadCache& tri_cache_for_tier(int tier, std::size_t tri_id) const noexcept;

    // Static assembly sub-blocks (scatter directly into column-major target)
    void assemble_tri_tri_target(const MatrixAssemblyTarget& target) const;
    void assemble_wire_wire_target(const MatrixAssemblyTarget& target) const;
    void assemble_tri_wire_target(const MatrixAssemblyTarget& target) const;
    void assemble_junction_tri_target(const MatrixAssemblyTarget& target) const;
    void assemble_junction_wire_target(const MatrixAssemblyTarget& target) const;
    void assemble_junction_junction_target(const MatrixAssemblyTarget& target) const;
#ifdef LINALG_HAVE_CUDA
    bool assemble_tris_gpu_into(const MatrixAssemblyTarget& target,
                                CudaRwgAssembler& gpu_asm,
                                Real* d_slab_ext,
                                bool combine_z_on_dev,
                                Real c_a,
                                Real c_b,
                                bool* out_z_on_device) const;
#endif

    // Single-lag helper (for tests)
    void eval_pair_lag_kernel(double dist_r, std::size_t lag_k, double& g_k) const;
};

}  // namespace mod_em
