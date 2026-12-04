#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

/*
 * Single point of precision configuration for freq_domain/hob/cpp_code.
 *
 * Set EM_USE_FLOAT to 0 for double / std::complex<double> (FP64, default),
 * or 1 for float / std::complex<float> (FP32), or pass `make PRECISION=float`.
 */
#ifndef EM_USE_FLOAT
#define EM_USE_FLOAT 0
#endif

#ifdef __CUDACC__
#define HOB_HD __host__ __device__
#else
#define HOB_HD
#endif

namespace hob_em {

#if EM_USE_FLOAT
using Real = float;
inline constexpr bool kUseFloat = true;
inline constexpr const char* kRealName = "float";
inline constexpr Real kRealEps = 1.1920929e-7f;
#define EM_REAL_FMT       "%.9g"
#define EM_REAL_FMT_SHORT "%.6g"
#else
using Real = double;
inline constexpr bool kUseFloat = false;
inline constexpr const char* kRealName = "double";
inline constexpr Real kRealEps = 2.220446049250313e-16;
#define EM_REAL_FMT       "%.17g"
#define EM_REAL_FMT_SHORT "%.12g"
#endif

#define EM_R(x) (static_cast<::hob_em::Real>(x))

using Complex = std::complex<Real>;

// Standard-layout POD complex struct binary-compatible with std::complex<Real>,
// CUDA cuDoubleComplex/cuComplex (CUDA_C_64F/CUDA_C_32F), and Fortran LAPACK/BLAS.
struct PodComplex {
    Real re;
    Real im;
};

static_assert(std::is_standard_layout_v<PodComplex>, "PodComplex must be standard layout");
static_assert(sizeof(PodComplex) == sizeof(Complex),
              "PodComplex must match std::complex<Real> size");
static_assert(alignof(PodComplex) == alignof(Complex),
              "PodComplex must match std::complex<Real> alignment");

HOB_HD inline constexpr PodComplex pod_make(Real re, Real im) noexcept {
    return PodComplex{re, im};
}

HOB_HD inline constexpr PodComplex pod_zero() noexcept {
    return PodComplex{EM_R(0.0), EM_R(0.0)};
}

HOB_HD inline constexpr PodComplex pod_add(PodComplex a, PodComplex b) noexcept {
    return PodComplex{a.re + b.re, a.im + b.im};
}

HOB_HD inline constexpr PodComplex pod_sub(PodComplex a, PodComplex b) noexcept {
    return PodComplex{a.re - b.re, a.im - b.im};
}

HOB_HD inline constexpr PodComplex pod_scale(PodComplex a, Real s) noexcept {
    return PodComplex{a.re * s, a.im * s};
}

HOB_HD inline constexpr PodComplex pod_mul(PodComplex a, PodComplex b) noexcept {
    return PodComplex{a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

inline PodComplex to_pod(const Complex& z) noexcept {
    return PodComplex{z.real(), z.imag()};
}

inline Complex from_pod(const PodComplex& z) noexcept {
    return Complex{z.re, z.im};
}

inline PodComplex* as_pod_ptr(Complex* p) noexcept {
    return reinterpret_cast<PodComplex*>(p);
}

inline const PodComplex* as_pod_ptr(const Complex* p) noexcept {
    return reinterpret_cast<const PodComplex*>(p);
}

inline Real* as_real_ptr(Complex* p) noexcept {
    return reinterpret_cast<Real*>(p);
}

inline const Real* as_real_ptr(const Complex* p) noexcept {
    return reinterpret_cast<const Real*>(p);
}

inline Real abs2(const Complex& z) noexcept {
    return z.real() * z.real() + z.imag() * z.imag();
}

inline Complex exp_mi(Real theta) noexcept {
    return Complex{std::cos(theta), -std::sin(theta)};
}

}  // namespace hob_em
