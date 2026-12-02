#pragma once

#include <cmath>
#include <stdexcept>

#include "mod_em/constants.hpp"

namespace mod_em {

// Value-semantic 3D Euclidean vector used across geometry, spatial bases, and fields.
// Stores coordinates in double for geometric accuracy while converting seamlessly to Real.
class Vec3 {
  public:
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(double px, double py, double pz) noexcept : x(px), y(py), z(pz) {}

    constexpr Vec3 operator+(const Vec3& o) const noexcept {
        return Vec3(x + o.x, y + o.y, z + o.z);
    }
    constexpr Vec3 operator-(const Vec3& o) const noexcept {
        return Vec3(x - o.x, y - o.y, z - o.z);
    }
    constexpr Vec3 operator-() const noexcept {
        return Vec3(-x, -y, -z);
    }
    constexpr Vec3 operator*(double s) const noexcept {
        return Vec3(x * s, y * s, z * s);
    }
    constexpr Vec3 operator/(double s) const noexcept {
        return Vec3(x / s, y / s, z / s);
    }

    Vec3& operator+=(const Vec3& o) noexcept {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    Vec3& operator-=(const Vec3& o) noexcept {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }
    Vec3& operator*=(double s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }

    constexpr double dot(const Vec3& o) const noexcept {
        return x * o.x + y * o.y + z * o.z;
    }

    constexpr Vec3 cross(const Vec3& o) const noexcept {
        return Vec3(y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x);
    }

    constexpr double norm_sq() const noexcept { return dot(*this); }
    double norm() const noexcept { return std::sqrt(norm_sq()); }
    double distance_to(const Vec3& o) const noexcept { return (*this - o).norm(); }

    Vec3 normalized() const {
        double n = norm();
        if (n == 0.0) {
            throw std::domain_error("Cannot normalize zero-length Vec3");
        }
        return *this / n;
    }
};

inline constexpr Vec3 operator*(double s, const Vec3& v) noexcept {
    return Vec3(s * v.x, s * v.y, s * v.z);
}

inline constexpr double dot(const Vec3& a, const Vec3& b) noexcept {
    return a.dot(b);
}

inline constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return a.cross(b);
}

}  // namespace mod_em
