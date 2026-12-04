#pragma once

#include <cmath>

#include "hob_em/precision.hpp"

namespace hob_em {

inline constexpr Real kPi = EM_R(3.141592653589793238462643383279502884);
inline constexpr Real kC0 = EM_R(299792458.0);
inline constexpr Real kMu0 =
    EM_R(4.0e-7 * 3.141592653589793238462643383279502884);
inline constexpr Real kEps0 = EM_R(
    1.0 / (4.0e-7 * 3.141592653589793238462643383279502884 * 299792458.0 *
           299792458.0));
inline constexpr Real kEta0 =
    EM_R(4.0e-7 * 3.141592653589793238462643383279502884 * 299792458.0);

struct Vec3 {
    Real x = EM_R(0.0);
    Real y = EM_R(0.0);
    Real z = EM_R(0.0);

    HOB_HD constexpr Vec3() noexcept = default;
    HOB_HD constexpr Vec3(Real px, Real py, Real pz) noexcept
        : x(px), y(py), z(pz) {}

    HOB_HD constexpr Vec3 operator+(const Vec3& o) const noexcept {
        return Vec3{x + o.x, y + o.y, z + o.z};
    }
    HOB_HD constexpr Vec3 operator-(const Vec3& o) const noexcept {
        return Vec3{x - o.x, y - o.y, z - o.z};
    }
    HOB_HD constexpr Vec3 operator-() const noexcept {
        return Vec3{-x, -y, -z};
    }
    HOB_HD constexpr Vec3 operator*(Real s) const noexcept {
        return Vec3{x * s, y * s, z * s};
    }
    HOB_HD constexpr Vec3 operator/(Real s) const noexcept {
        return Vec3{x / s, y / s, z / s};
    }

    HOB_HD Vec3& operator+=(const Vec3& o) noexcept {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    HOB_HD Vec3& operator-=(const Vec3& o) noexcept {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }
    HOB_HD Vec3& operator*=(Real s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }

    HOB_HD constexpr Real dot(const Vec3& o) const noexcept {
        return x * o.x + y * o.y + z * o.z;
    }

    HOB_HD constexpr Vec3 cross(const Vec3& o) const noexcept {
        return Vec3{y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }

    HOB_HD constexpr Real norm_sq() const noexcept { return dot(*this); }

    Real norm() const noexcept { return std::sqrt(norm_sq()); }

    HOB_HD constexpr Real dist_sq(const Vec3& o) const noexcept {
        return (*this - o).norm_sq();
    }

    Real dist(const Vec3& o) const noexcept {
        return std::sqrt(dist_sq(o));
    }

    Vec3 normalized() const noexcept {
        const Real n = norm();
        return (n > EM_R(0.0)) ? (*this * (EM_R(1.0) / n)) : Vec3{};
    }
};

HOB_HD inline constexpr Vec3 operator*(Real s, const Vec3& v) noexcept {
    return Vec3{s * v.x, s * v.y, s * v.z};
}

HOB_HD inline constexpr Real dot(const Vec3& a, const Vec3& b) noexcept {
    return a.dot(b);
}

HOB_HD inline constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return a.cross(b);
}

HOB_HD inline constexpr Vec3 axpy(Real a, const Vec3& x,
                                  const Vec3& y) noexcept {
    return Vec3{a * x.x + y.x, a * x.y + y.y, a * x.z + y.z};
}

inline Real dist(const Vec3& a, const Vec3& b) noexcept {
    return a.dist(b);
}

}  // namespace hob_em
