#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "mod_em/geometry.hpp"
#include "mod_em/vec3.hpp"

namespace mod_em {

enum class BasisKind {
    RwgSurfaceEdge,
    WireTriangular,
    WireSurfaceJunction,
};

// Abstract base class representing a single spatial basis function f_n(r)
// in the unified PEC surface / thin-wire / wire-to-surface junction discretization.
class SpatialBasis {
  public:
    explicit SpatialBasis(std::size_t id) noexcept : id_(id) {}
    virtual ~SpatialBasis() = default;

    std::size_t id() const noexcept { return id_; }
    virtual BasisKind kind() const noexcept = 0;
    virtual std::string kind_name() const = 0;

    // Only thin-wire interior bases and wire-to-surface junctions can host a delta-gap voltage source.
    virtual bool is_wire_port_eligible() const noexcept = 0;

    // Geometric anchor point (edge midpoint for RWG, interior node for wire, attachment vertex for junction).
    virtual Vec3 reference_point() const noexcept = 0;

    // Characteristic physical scale (edge length for RWG, average segment length for wire, wire length for junction).
    virtual double characteristic_length() const noexcept = 0;

  private:
    std::size_t id_ = 0;
};

// Rao-Wilton-Glisson (RWG) edge basis on two adjacent triangular patches T+ and T-
// (Dissertation Ch. 2, Eqs. 2.12-2.15).
class RwgBasis final : public SpatialBasis {
  public:
    RwgBasis(std::size_t id,
             std::size_t tri_plus,
             std::size_t tri_minus,
             std::size_t edge_v0,
             std::size_t edge_v1,
             const Vec3& free_plus,
             const Vec3& free_minus,
             double edge_length,
             double area_plus,
             double area_minus,
             const Vec3& edge_midpoint);

    BasisKind kind() const noexcept override { return BasisKind::RwgSurfaceEdge; }
    std::string kind_name() const override { return "RWG"; }
    bool is_wire_port_eligible() const noexcept override { return false; }
    Vec3 reference_point() const noexcept override { return edge_midpoint_; }
    double characteristic_length() const noexcept override { return edge_length_; }

    std::size_t tri_plus() const noexcept { return tri_plus_; }
    std::size_t tri_minus() const noexcept { return tri_minus_; }
    std::size_t edge_v0() const noexcept { return edge_v0_; }
    std::size_t edge_v1() const noexcept { return edge_v1_; }
    double edge_length() const noexcept { return edge_length_; }

    const Vec3& free_vertex(bool is_plus) const noexcept {
        return is_plus ? free_plus_ : free_minus_;
    }

    // Evaluate f_n(r) on T+ (is_plus=true) or T- (is_plus=false) [Eq. 2.12].
    Vec3 eval(const Vec3& r, bool is_plus) const noexcept {
        return is_plus ? (scale_plus_ * (r - free_plus_))
                       : (scale_minus_ * (r - free_minus_));
    }

    // Constant surface divergence nabla_S . f_n on T+ or T- [Eq. 2.15].
    double divergence(bool is_plus) const noexcept {
        return is_plus ? div_plus_ : div_minus_;
    }

    // Signed linear basis scale factor (+l_n / (2 A+) on T+, -l_n / (2 A-) on T-).
    double scale(bool is_plus) const noexcept {
        return is_plus ? scale_plus_ : scale_minus_;
    }

  private:
    std::size_t tri_plus_ = 0;
    std::size_t tri_minus_ = 0;
    std::size_t edge_v0_ = 0;
    std::size_t edge_v1_ = 0;
    Vec3 free_plus_;
    Vec3 free_minus_;
    double edge_length_ = 0.0;
    double scale_plus_ = 0.0;   // +l_n / (2 A+)
    double scale_minus_ = 0.0;  // -l_n / (2 A-)
    double div_plus_ = 0.0;     // +l_n / A+
    double div_minus_ = 0.0;    // -l_n / A-
    Vec3 edge_midpoint_;
};

// Piecewise triangular thin-wire basis spanning two connected wire segments W+ and W-
// meeting at a shared interior wire vertex (Dissertation Ch. 2, Eqs. 2.8-2.11).
class WireTriangularBasis final : public SpatialBasis {
  public:
    WireTriangularBasis(std::size_t id,
                        std::size_t wire_plus,
                        std::size_t wire_minus,
                        std::size_t node_vid,
                        const Vec3& node_pos,
                        const Vec3& far_plus,
                        const Vec3& far_minus,
                        double len_plus,
                        double len_minus);

    BasisKind kind() const noexcept override { return BasisKind::WireTriangular; }
    std::string kind_name() const override { return "WIRE"; }
    bool is_wire_port_eligible() const noexcept override { return true; }
    Vec3 reference_point() const noexcept override { return node_pos_; }
    double characteristic_length() const noexcept override { return 0.5 * (len_plus_ + len_minus_); }

    std::size_t wire_plus() const noexcept { return wire_plus_; }
    std::size_t wire_minus() const noexcept { return wire_minus_; }
    std::size_t node_vertex_id() const noexcept { return node_vid_; }
    double len_plus() const noexcept { return len_plus_; }
    double len_minus() const noexcept { return len_minus_; }

    // Evaluate f_n(r) on W+ (pointing toward node_pos) or W- (pointing away from node_pos).
    Vec3 eval(const Vec3& r, bool is_plus) const noexcept {
        return is_plus ? ((r - far_plus_) / len_plus_)
                       : ((far_minus_ - r) / len_minus_);
    }

    // Constant line divergence nabla_L . f_n on W+ (+1/L+) or W- (-1/L-).
    double divergence(bool is_plus) const noexcept {
        return is_plus ? (1.0 / len_plus_) : (-1.0 / len_minus_);
    }

  private:
    std::size_t wire_plus_ = 0;
    std::size_t wire_minus_ = 0;
    std::size_t node_vid_ = 0;
    Vec3 node_pos_;
    Vec3 far_plus_;
    Vec3 far_minus_;
    double len_plus_ = 0.0;
    double len_minus_ = 0.0;
};

// Connected wire-to-surface attachment basis enforcing Kirchhoff's Current Law
// between an attached wire half-segment and the surrounding fan of surface triangles.
class WireSurfaceJunctionBasis final : public SpatialBasis {
  public:
    struct FanTriangle {
        std::size_t tri_id = 0;
        Vec3 opp_v1;     // First vertex on opposite edge
        Vec3 opp_v2;     // Second vertex on opposite edge
        double area = 0.0;
        double angle = 0.0;  // Vertex interior angle theta_k at attachment vertex
    };

    WireSurfaceJunctionBasis(std::size_t id,
                             std::size_t vertex_id,
                             const Vec3& vertex_pos,
                             std::size_t wire_id,
                             const Vec3& wire_far_pos,
                             double wire_length,
                             double wire_radius,
                             std::vector<FanTriangle> fan);

    BasisKind kind() const noexcept override { return BasisKind::WireSurfaceJunction; }
    std::string kind_name() const override { return "JUNCTION"; }
    bool is_wire_port_eligible() const noexcept override { return true; }
    Vec3 reference_point() const noexcept override { return vertex_pos_; }
    double characteristic_length() const noexcept override { return wire_length_; }

    std::size_t vertex_id() const noexcept { return vertex_id_; }
    const Vec3& vertex_pos() const noexcept { return vertex_pos_; }
    std::size_t wire_id() const noexcept { return wire_id_; }
    const Vec3& wire_far_pos() const noexcept { return wire_far_pos_; }
    double wire_length() const noexcept { return wire_length_; }
    double wire_radius() const noexcept { return wire_radius_; }
    double total_angle() const noexcept { return total_angle_; }
    const std::vector<FanTriangle>& fan() const noexcept { return fan_; }

    // Wire half-segment evaluation: linear from 1 at vertex_pos to 0 at wire_far_pos,
    // directed away from the surface along (wire_far_pos - vertex_pos).
    Vec3 eval_wire(const Vec3& r) const noexcept {
        return (wire_far_pos_ - r) / wire_length_;
    }

    double divergence_wire() const noexcept {
        return -1.0 / wire_length_;
    }

    // Ray vector q_k(t) from attachment vertex to point (1-t)*opp_v1 + t*opp_v2 on opposite edge.
    Vec3 ray_vector(const FanTriangle& ft, double t) const noexcept {
        return (1.0 - t) * (ft.opp_v1 - vertex_pos_) + t * (ft.opp_v2 - vertex_pos_);
    }

    // Physical position r(s, t) = v_J + s * q_k(t) on fan triangle ft, s in [0, 1], t in [0, 1].
    Vec3 surface_point(const FanTriangle& ft, double s, double t) const noexcept {
        return vertex_pos_ + s * ray_vector(ft, t);
    }

    // Non-singular Jacobian-weighted surface current element f_J(r) * dS / (ds dt):
    //   f_J * dS = -(2 A_k / Theta) * (1 - s^2) * q_k(t) / |q_k(t)|^2 * ds dt.
    Vec3 eval_surface_dS(const FanTriangle& ft, double s, double t) const noexcept {
        const Vec3 q = ray_vector(ft, t);
        const double q2 = q.norm_sq();
        const double coeff = -(2.0 * ft.area / total_angle_) * (1.0 - s * s) / q2;
        return coeff * q;
    }

    // Non-singular Jacobian-weighted surface divergence (nabla_S . f_J) * dS / (ds dt):
    //   (nabla_S . f_J) * dS = +(4 A_k / Theta) * s / |q_k(t)|^2 * ds dt.
    double divergence_surface_dS(const FanTriangle& ft, double s, double t) const noexcept {
        const Vec3 q = ray_vector(ft, t);
        const double q2 = q.norm_sq();
        return (4.0 * ft.area / total_angle_) * s / q2;
    }

  private:
    std::size_t vertex_id_ = 0;
    Vec3 vertex_pos_;
    std::size_t wire_id_ = 0;
    Vec3 wire_far_pos_;
    double wire_length_ = 0.0;
    double wire_radius_ = 0.0;
    double total_angle_ = 0.0;
    std::vector<FanTriangle> fan_;
};

// Complete spatial discretization built from a ConductorMesh, owning all RWG,
// thin-wire triangular, and wire-to-surface junction basis functions plus element adjacency.
class BasisSpace {
  public:
    struct TriangleRwgRef {
        std::size_t basis_id;
        bool is_plus;
    };

    struct WireBasisRef {
        std::size_t basis_id;
        bool is_junction;
        bool is_plus;  // For WireTriangularBasis; ignored when is_junction == true
    };

    explicit BasisSpace(const ConductorMesh& mesh);

    const ConductorMesh& mesh() const noexcept { return mesh_; }

    std::size_t size() const noexcept { return bases_.size(); }
    std::size_t num_rwg() const noexcept { return rwg_ids_.size(); }
    std::size_t num_wire() const noexcept { return wire_ids_.size(); }
    std::size_t num_junction() const noexcept { return junction_ids_.size(); }

    const SpatialBasis& basis(std::size_t id) const { return *bases_.at(id); }
    const RwgBasis& as_rwg(std::size_t id) const;
    const WireTriangularBasis& as_wire(std::size_t id) const;
    const WireSurfaceJunctionBasis& as_junction(std::size_t id) const;

    const std::vector<std::size_t>& rwg_ids() const noexcept { return rwg_ids_; }
    const std::vector<std::size_t>& wire_ids() const noexcept { return wire_ids_; }
    const std::vector<std::size_t>& junction_ids() const noexcept { return junction_ids_; }

    const std::vector<TriangleRwgRef>& rwgs_on_triangle(std::size_t tri_id) const {
        return tri_to_rwgs_.at(tri_id);
    }

    const std::vector<WireBasisRef>& bases_on_wire(std::size_t wire_id) const {
        return wire_to_bases_.at(wire_id);
    }

    // Locate the nearest wire or wire-to-surface junction basis to `target_pos`.
    // Throws std::runtime_error if no eligible wire/junction basis exists.
    std::size_t find_nearest_wire_port(const Vec3& target_pos) const;

  private:
    const ConductorMesh& mesh_;
    std::vector<std::unique_ptr<SpatialBasis>> bases_;
    std::vector<std::size_t> rwg_ids_;
    std::vector<std::size_t> wire_ids_;
    std::vector<std::size_t> junction_ids_;
    std::vector<std::vector<TriangleRwgRef>> tri_to_rwgs_;
    std::vector<std::vector<WireBasisRef>> wire_to_bases_;
};

}  // namespace mod_em
