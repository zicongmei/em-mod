#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hob_em/hob_geom.hpp"
#include "hob_em/hob_quad.hpp"

namespace hob_em {

enum class HobBasisKind : int {
    Edge = 0,      // Normal-continuous edge basis shared across 2 quads
    Interior = 1   // Patch-local interior bubble basis (i >= 2)
};

/*
 * One local basis mode on a single quad patch q:
 *   dir == 0 (p-directed): J(p,s)*f(p,s) = sign * a_p(s) * f_tilde_{i_long}(p) * P_hat_{j_trans}(s)
 *                          J(p,s)*div f  = sign * f_tilde'_{i_long}(p) * P_hat_{j_trans}(s)
 *   dir == 1 (s-directed): J(p,s)*f(p,s) = sign * a_s(p) * P_hat_{j_trans}(p) * f_tilde_{i_long}(s)
 *                          J(p,s)*div f  = sign * P_hat_{j_trans}(p) * f_tilde'_{i_long}(s)
 *
 * Notice the surface Jacobian J(p,s) cancels identically in dS = J(p,s) dp ds!
 */
struct LocalMode {
    int global_idx = 0;
    std::int8_t sign = 1;
    std::uint8_t dir = 0;      // 0 = p-directed, 1 = s-directed
    std::uint8_t i_long = 0;   // longitudinal Modified Legendre index (0..order)
    std::uint8_t j_trans = 0;  // transverse normalized Legendre index (0..order-1)
};

struct PatchDof {
    int order_p = 0;
    int order_s = 0;
    std::vector<LocalMode> modes;
};

struct BasisMeta {
    HobBasisKind kind = HobBasisKind::Edge;
    int quad_a = -1;
    int quad_b = -1;  // -1 for interior modes
    std::uint8_t i_long = 0;
    std::uint8_t j_trans = 0;
    Vec3 pos;  // edge midpoint or patch centroid
};

// Divergence-conforming Sarkar/Zhang Modified Legendre HOB basis space over a QuadMesh.
class HobBasisSpace {
  public:
    HobBasisSpace() = default;

    static HobBasisSpace build(const QuadMesh& mesh, int order_p, int order_s);

    std::size_t num_quads() const noexcept { return num_quads_; }
    std::size_t num_edges_interior() const noexcept { return num_edges_interior_; }
    std::size_t num_edge_basis() const noexcept { return num_edge_basis_; }
    std::size_t num_interior_basis() const noexcept { return num_interior_basis_; }
    std::size_t num_total() const noexcept { return num_total_; }
    int max_order() const noexcept { return max_order_; }

    const std::vector<PatchDof>& patch_dofs() const noexcept { return patch_dofs_; }
    const std::vector<BasisMeta>& meta() const noexcept { return meta_; }
    const std::vector<std::size_t>& touch_row_ptr() const noexcept { return touch_row_ptr_; }
    const std::vector<int>& touch_col_idx() const noexcept { return touch_col_idx_; }

    // Check if quads p and q (p != q) share at least one vertex (binary search on CSR).
    bool quads_touch(std::size_t p, std::size_t q) const noexcept;

  private:
    void build_touch_csr(const QuadMesh& mesh);

    std::size_t num_quads_ = 0;
    std::size_t num_edges_interior_ = 0;
    std::size_t num_edge_basis_ = 0;
    std::size_t num_interior_basis_ = 0;
    std::size_t num_total_ = 0;
    int max_order_ = 0;

    std::vector<PatchDof> patch_dofs_;
    std::vector<BasisMeta> meta_;
    std::vector<std::size_t> touch_row_ptr_;
    std::vector<int> touch_col_idx_;
};

}  // namespace hob_em
