#pragma once

#include <vector>

#include "fd_em/vec3.hpp"

namespace fd_em {

// Triangle quadrature rule in barycentric coordinates (weights sum to 1).
// Supports Dunavant 1, 3, 4, 7, 13 pt rules and Gauss-Jacobi(1,0) x Gauss-Legendre
// conical product rules (including 16-pt = 4x4 matching c_code identically).
class TriangleQuadrature {
  public:
    static TriangleQuadrature create(int requested_pts);

    int num_points() const noexcept { return static_cast<int>(w_.size()); }
    const std::vector<Real>& l0() const noexcept { return l0_; }
    const std::vector<Real>& l1() const noexcept { return l1_; }
    const std::vector<Real>& l2() const noexcept { return l2_; }
    const std::vector<Real>& w() const noexcept { return w_; }

    static constexpr Vec3 bary_point(const Vec3& v0, const Vec3& v1,
                                     const Vec3& v2, Real l0, Real l1,
                                     Real l2) noexcept {
        return Vec3{l0 * v0.x + l1 * v1.x + l2 * v2.x,
                    l0 * v0.y + l1 * v1.y + l2 * v2.y,
                    l0 * v0.z + l1 * v1.z + l2 * v2.z};
    }

  private:
    std::vector<Real> l0_;
    std::vector<Real> l1_;
    std::vector<Real> l2_;
    std::vector<Real> w_;
};

// 1D Gauss-Legendre quadrature rule mapped to [0, 1].
class LineQuadrature {
  public:
    static LineQuadrature create(int n);

    int num_points() const noexcept { return static_cast<int>(w_.size()); }
    const std::vector<Real>& x() const noexcept { return x_; }
    const std::vector<Real>& w() const noexcept { return w_; }

  private:
    std::vector<Real> x_;
    std::vector<Real> w_;
};

}  // namespace fd_em
