#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "mod_em/vec3.hpp"

namespace mod_em {

// Single triangular PEC surface patch with precomputed geometric metrics.
class TrianglePatch {
  public:
    TrianglePatch(std::size_t id,
                  std::array<std::size_t, 3> vertex_ids,
                  const std::array<Vec3, 3>& verts);

    std::size_t id() const noexcept { return id_; }
    const std::array<std::size_t, 3>& vertex_ids() const noexcept { return vertex_ids_; }
    const std::array<Vec3, 3>& vertices() const noexcept { return vertices_; }
    const Vec3& vertex(std::size_t local_idx) const noexcept { return vertices_[local_idx]; }

    double area() const noexcept { return area_; }
    double diameter() const noexcept { return diameter_; }
    const Vec3& centroid() const noexcept { return centroid_; }
    const Vec3& unit_normal() const noexcept { return normal_; }

    Vec3 point_at_bary(const std::array<double, 3>& bary) const noexcept {
        return bary[0] * vertices_[0] + bary[1] * vertices_[1] + bary[2] * vertices_[2];
    }

    // Interior angle [rad] at local vertex index (0, 1, or 2).
    double interior_angle(std::size_t local_idx) const noexcept;

    // Local index (0, 1, or 2) of a global vertex id, or 3 if not found.
    std::size_t local_index_of(std::size_t global_vid) const noexcept;

  private:
    std::size_t id_ = 0;
    std::array<std::size_t, 3> vertex_ids_{0, 0, 0};
    std::array<Vec3, 3> vertices_;
    double area_ = 0.0;
    double diameter_ = 0.0;
    Vec3 centroid_;
    Vec3 normal_;
};

// Single straight thin-wire PEC segment with radius a.
class ThinWireSegment {
  public:
    ThinWireSegment(std::size_t id,
                    std::size_t v0,
                    std::size_t v1,
                    const Vec3& p0,
                    const Vec3& p1,
                    double radius);

    std::size_t id() const noexcept { return id_; }
    std::size_t start_vertex_id() const noexcept { return v0_; }
    std::size_t end_vertex_id() const noexcept { return v1_; }
    const Vec3& start_point() const noexcept { return p0_; }
    const Vec3& end_point() const noexcept { return p1_; }

    double length() const noexcept { return length_; }
    double radius() const noexcept { return radius_; }
    const Vec3& midpoint() const noexcept { return midpoint_; }
    const Vec3& unit_tangent() const noexcept { return tangent_; }

    Vec3 point_at_param(double xi) const noexcept {
        return p0_ + xi * (p1_ - p0_);
    }

  private:
    std::size_t id_ = 0;
    std::size_t v0_ = 0;
    std::size_t v1_ = 0;
    Vec3 p0_;
    Vec3 p1_;
    double length_ = 0.0;
    double radius_ = 0.0;
    Vec3 midpoint_;
    Vec3 tangent_;
};

// Pre-existing PEC conductor geometry consisting of triangular patches and/or thin wires.
class ConductorMesh {
  public:
    ConductorMesh() = default;

    std::size_t add_vertex(const Vec3& p);
    std::size_t add_triangle(std::size_t v0, std::size_t v1, std::size_t v2);
    std::size_t add_wire(std::size_t v0, std::size_t v1, double radius);

    // Merge coincident vertices within tolerance (useful for imported meshes and wire junctions).
    void weld_vertices(double tolerance = 1e-9);

    // Load pre-existing PEC mesh in Gmsh .msh format (v2.2 or v4.1 ASCII only).
    static ConductorMesh load_from_file(const std::string& path, double default_wire_radius = 1e-3);
    static ConductorMesh load_from_msh(const std::string& path, double default_wire_radius = 1e-3);

    // Export mesh to Gmsh .msh v2.2 ASCII format (preserving triangles, thin wires, and radii).
    void save_to_msh(const std::string& path) const;

    // Procedural benchmark geometry constructors (used in validation tests).
    static ConductorMesh make_rectangular_plate(double width_x, double length_y,
                                                std::size_t nx, std::size_t ny,
                                                double z_plane = 0.0);
    static ConductorMesh make_bent_plates(double side_length, double angle_degrees,
                                          std::size_t n_along_hinge, std::size_t n_per_wing);
    static ConductorMesh make_linear_dipole(double total_length, std::size_t n_segments,
                                            double wire_radius);
    static ConductorMesh make_monopole_on_plate(double plate_size, std::size_t plate_grid,
                                                double monopole_height, std::size_t wire_segments,
                                                double wire_radius);
    static ConductorMesh make_thin_wire_helix(double radius, double pitch, double turns,
                                              std::size_t n_segments, double wire_radius);

    const std::vector<Vec3>& vertices() const noexcept { return vertices_; }
    const std::vector<TrianglePatch>& triangles() const noexcept { return triangles_; }
    const std::vector<ThinWireSegment>& wires() const noexcept { return wires_; }

    std::size_t num_vertices() const noexcept { return vertices_.size(); }
    std::size_t num_triangles() const noexcept { return triangles_.size(); }
    std::size_t num_wires() const noexcept { return wires_.size(); }

    double bounding_diameter() const noexcept;

  private:
    std::vector<Vec3> vertices_;
    std::vector<TrianglePatch> triangles_;
    std::vector<ThinWireSegment> wires_;
};

}  // namespace mod_em
