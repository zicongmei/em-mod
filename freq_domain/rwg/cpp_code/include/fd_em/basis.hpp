#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "fd_em/geometry.hpp"

namespace fd_em {

enum class BasisType {
    Rwg = 0,
    Wire = 1,
    Junction = 2,
};

struct RwgBasis {
    int tri_plus = -1;
    int tri_minus = -1;
    std::array<int, 2> v_edge{-1, -1};
    int v_free_plus = -1;
    int v_free_minus = -1;
    Real length = EM_R(0.0);
    Real coeff_plus = EM_R(0.0);
    Real coeff_minus = EM_R(0.0);
    Real div_plus = EM_R(0.0);
    Real div_minus = EM_R(0.0);
    Vec3 edge_mid{};
};

struct WireBasis {
    int seg_plus = -1;
    int seg_minus = -1;
    int v_node = -1;
    int v_free_plus = -1;
    int v_free_minus = -1;
    Real len_plus = EM_R(0.0);
    Real len_minus = EM_R(0.0);
    Real div_plus = EM_R(0.0);
    Real div_minus = EM_R(0.0);
    Real radius = EM_R(0.0);
    Vec3 node_pos{};
};

struct JuncTri {
    int tri_idx = -1;
    std::array<int, 2> v_opp{-1, -1};
    Real theta = EM_R(0.0);
    Real area = EM_R(0.0);
};

struct JunctionBasis {
    int v_junc = -1;
    int seg_idx = -1;
    int v_wire_free = -1;
    Real wire_len = EM_R(0.0);
    Real wire_div = EM_R(0.0);
    Real wire_radius = EM_R(0.0);
    Real theta_sum = EM_R(0.0);
    std::vector<JuncTri> tris;
    Vec3 junc_pos{};
};

struct ElemIncidence {
    std::vector<int> basis_idx;
    std::vector<int8_t> sign;

    int count() const noexcept { return static_cast<int>(basis_idx.size()); }
    bool empty() const noexcept { return basis_idx.empty(); }
};

// Complete spatial basis space (RWG surface + thin-wire + KCL wire-surface junctions).
class BasisSpace {
  public:
    BasisSpace() = default;

    static BasisSpace build(const ConductorMesh& mesh);

    std::size_t num_rwg() const noexcept { return rwg_.size(); }
    std::size_t num_wire() const noexcept { return wire_.size(); }
    std::size_t num_junc() const noexcept { return junc_.size(); }
    std::size_t num_total() const noexcept {
        return rwg_.size() + wire_.size() + junc_.size();
    }

    const std::vector<RwgBasis>& rwg() const noexcept { return rwg_; }
    const std::vector<WireBasis>& wire() const noexcept { return wire_; }
    const std::vector<JunctionBasis>& junc() const noexcept { return junc_; }
    const std::vector<ElemIncidence>& tri_inc() const noexcept {
        return tri_inc_;
    }
    const std::vector<ElemIncidence>& seg_inc() const noexcept {
        return seg_inc_;
    }

    BasisType type_of(std::size_t global_idx) const noexcept;
    Vec3 position_of(std::size_t global_idx) const noexcept;
    int find_nearest_wire_port(const Vec3& p) const noexcept;

    inline Vec3 eval_rwg(const ConductorMesh& g, int rwg_idx, int8_t sign,
                         const Vec3& pos) const noexcept {
        const RwgBasis& r = rwg_[static_cast<std::size_t>(rwg_idx)];
        const auto& verts = g.verts();
        if (sign > 0) {
            return (pos - verts[static_cast<std::size_t>(r.v_free_plus)]) *
                   r.coeff_plus;
        }
        return (verts[static_cast<std::size_t>(r.v_free_minus)] - pos) *
               r.coeff_minus;
    }

    Vec3 eval_seg_basis(const ConductorMesh& g, int global_idx, int8_t sign,
                        const Vec3& pos) const noexcept;
    Real seg_basis_div(int global_idx, int8_t sign) const noexcept;
    int seg_basis_free_vertex(int global_idx, int8_t sign) const noexcept;
    Real seg_basis_len(int global_idx, int8_t sign) const noexcept;

  private:
    std::vector<RwgBasis> rwg_;
    std::vector<WireBasis> wire_;
    std::vector<JunctionBasis> junc_;
    std::vector<ElemIncidence> tri_inc_;
    std::vector<ElemIncidence> seg_inc_;
};

}  // namespace fd_em
