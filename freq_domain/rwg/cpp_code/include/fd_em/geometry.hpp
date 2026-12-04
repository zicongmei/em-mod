#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "fd_em/vec3.hpp"

namespace fd_em {

struct WireSegment {
    std::array<int, 2> v{0, 0};
    Real radius = EM_R(0.0);
    Real length = EM_R(0.0);
    Real eff_length = EM_R(0.0);
    Vec3 tangent{};
    Vec3 midpoint{};
};

// PEC conductor mesh composed of triangular patches and/or thin-wire segments.
class ConductorMesh {
  public:
    ConductorMesh() = default;

    int add_vertex(const Vec3& p);
    int add_triangle(int v0, int v1, int v2);
    int add_wire_seg(int v0, int v1, Real radius);

    // Weld coincident vertices (if weld_tol > 0) and compute derived metrics.
    void finalize(Real weld_tol = EM_R(0.0));

    // Load Gmsh .msh (v2.2 / v4.1 ASCII) or Wavefront .obj mesh.
    static ConductorMesh load_from_msh(const std::string& path,
                                       Real default_wire_radius = EM_R(1e-3),
                                       Real weld_tol = EM_R(1e-9));
    static ConductorMesh load_from_obj(const std::string& path,
                                       Real default_wire_radius = EM_R(1e-3),
                                       Real weld_tol = EM_R(1e-9));
    static ConductorMesh load_from_file(const std::string& path,
                                        Real default_wire_radius = EM_R(1e-3),
                                        Real weld_tol = EM_R(1e-9));

    void save_to_msh(const std::string& path) const;

    // Procedural benchmark geometries matching freq_domain/rwg/c_code.
    static ConductorMesh make_plate(Real width_x, Real width_y, int nx, int ny,
                                    Real z0 = EM_R(0.0));
    static ConductorMesh make_bent_plates(Real width, Real length,
                                          Real angle_deg, int nx, int ny);
    static ConductorMesh make_sphere(Real radius, int subdivisions);
    static ConductorMesh make_wire_dipole(Real length, int num_segs,
                                          Real radius, int axis = 2,
                                          Vec3 center = Vec3{});
    static ConductorMesh make_wire_helix(Real radius_helix, Real height,
                                         Real turns, int num_segs,
                                         Real wire_radius);
    static ConductorMesh make_monopole_on_plate(Real plate_w, int nx, int ny,
                                                Real mono_len, int n_wire_segs,
                                                Real wire_radius);

    const std::vector<Vec3>& verts() const noexcept { return verts_; }
    const std::vector<std::array<int, 3>>& tris() const noexcept { return tris_; }
    const std::vector<WireSegment>& segs() const noexcept { return segs_; }

    const std::vector<Vec3>& tri_centroids() const noexcept {
        return tri_centroids_;
    }
    const std::vector<Vec3>& tri_normals() const noexcept {
        return tri_normals_;
    }
    const std::vector<Real>& tri_areas() const noexcept { return tri_areas_; }
    const std::vector<Real>& tri_h() const noexcept { return tri_h_; }

    const Vec3& bbox_min() const noexcept { return bbox_min_; }
    const Vec3& bbox_max() const noexcept { return bbox_max_; }

    std::size_t num_verts() const noexcept { return verts_.size(); }
    std::size_t num_tris() const noexcept { return tris_.size(); }
    std::size_t num_segs() const noexcept { return segs_.size(); }

  private:
    void weld_vertices(Real tol);

    std::vector<Vec3> verts_;
    std::vector<std::array<int, 3>> tris_;
    std::vector<WireSegment> segs_;

    std::vector<Vec3> tri_centroids_;
    std::vector<Vec3> tri_normals_;
    std::vector<Real> tri_areas_;
    std::vector<Real> tri_h_;

    Vec3 bbox_min_{};
    Vec3 bbox_max_{};
};

}  // namespace fd_em
