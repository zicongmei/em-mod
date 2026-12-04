#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "hob_em/vec3.hpp"

namespace hob_em {

/*
 * Bilinear quadrilateral patch parameterized on (p, s) in [-1, 1] x [-1, 1]:
 *   v[0] -> (-1, -1), v[1] -> (+1, -1), v[2] -> (+1, +1), v[3] -> (-1, +1)
 *   r(p, s) = rc + rp*p + rs*s + rps*p*s
 *   a_p(s)  = rp + rps*s
 *   a_s(p)  = rs + rps*p
 */
struct QuadPatch {
    std::array<int, 4> v{0, 0, 0, 0};
    Vec3 rc;
    Vec3 rp;
    Vec3 rs;
    Vec3 rps;
    Vec3 centroid;
    Real area = EM_R(0.0);
    Real h_max = EM_R(0.0);
    std::array<Real, 4> edge_len{EM_R(0.0), EM_R(0.0), EM_R(0.0), EM_R(0.0)};

    constexpr Vec3 pos(Real p, Real s) const noexcept {
        return Vec3{
            rc.x + rp.x * p + rs.x * s + rps.x * p * s,
            rc.y + rp.y * p + rs.y * s + rps.y * p * s,
            rc.z + rp.z * p + rs.z * s + rps.z * p * s,
        };
    }

    constexpr Vec3 ap(Real s) const noexcept { return axpy(s, rps, rp); }

    constexpr Vec3 as(Real p) const noexcept { return axpy(p, rps, rs); }

    constexpr Vec3 normal_vec(Real p, Real s) const noexcept {
        return ap(s).cross(as(p));
    }

    Real jacobian(Real p, Real s) const noexcept {
        return normal_vec(p, s).norm();
    }
};

// All-quadrilateral surface mesh with optional vertex welding and patch metrics.
class QuadMesh {
  public:
    QuadMesh() = default;

    // Load all-quad Gmsh .msh (v2.2 / v4.1 ASCII, elemType=3) or Wavefront .obj mesh.
    static QuadMesh load(const std::string& path, Real weld_tol = EM_R(1e-9));

    // Build geometry directly from vertex and quad arrays.
    static QuadMesh build(const std::vector<Vec3>& raw_verts,
                          const std::vector<std::array<int, 4>>& raw_quads,
                          Real weld_tol = EM_R(1e-9));

    std::size_t num_verts() const noexcept { return verts_.size(); }
    std::size_t num_quads() const noexcept { return quads_.size(); }
    const std::vector<Vec3>& verts() const noexcept { return verts_; }
    const std::vector<QuadPatch>& quads() const noexcept { return quads_; }
    Real total_area() const noexcept { return total_area_; }
    Real max_edge() const noexcept { return max_edge_; }
    Real avg_edge() const noexcept { return avg_edge_; }

  private:
    std::vector<Vec3> verts_;
    std::vector<QuadPatch> quads_;
    Real total_area_ = EM_R(0.0);
    Real max_edge_ = EM_R(0.0);
    Real avg_edge_ = EM_R(0.0);
};

}  // namespace hob_em
