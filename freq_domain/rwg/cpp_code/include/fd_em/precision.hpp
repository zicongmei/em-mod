#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>

/*
 * Single point of precision configuration for freq_domain/rwg/cpp_code.
 *
 * Set EM_USE_FLOAT to 0 for double / std::complex<double> (FP64, default),
 * or 1 for float / std::complex<float> (FP32), or pass `make PRECISION=float`.
 */
#ifndef EM_USE_FLOAT
#define EM_USE_FLOAT 0
#endif

#if defined(__CUDACC__) || defined(EM_ENABLE_CUDA)
#include <cuComplex.h>
#endif

namespace fd_em {

#if EM_USE_FLOAT
using Real = float;
inline constexpr bool kIsSinglePrecision = true;
inline constexpr const char* kPrecisionName = "float";
inline constexpr Real kRealEps = 1.1920929e-7f;
inline constexpr Real kRealBig = 1.0e30f;
#define EM_R(x)           (static_cast<float>(x))
#define EM_REAL_FMT       "%.9g"
#define EM_REAL_FMT_SHORT "%.6g"
#else
using Real = double;
inline constexpr bool kIsSinglePrecision = false;
inline constexpr const char* kPrecisionName = "double";
inline constexpr Real kRealEps = 2.220446049250313e-16;
inline constexpr Real kRealBig = 1.0e300;
#define EM_R(x)           (static_cast<double>(x))
#define EM_REAL_FMT       "%.17g"
#define EM_REAL_FMT_SHORT "%.12g"
#endif

using Complex = std::complex<Real>;

/*
 * Trivial POD complex pair binary-compatible with:
 *   - C++17 std::complex<Real> (guaranteed by [complex.numbers.general])
 *   - CUDA cuDoubleComplex / cuFloatComplex (CUDA_C_64F / CUDA_C_32F)
 *   - Fortran COMPLEX*16 / COMPLEX*8 (LAPACK zgetrf_ / cgetrf_)
 * Safe to pass by value into CUDA __global__ kernels without __host__ issues.
 */
struct CplxPod {
    Real re;
    Real im;
};

static_assert(sizeof(Complex) == 2 * sizeof(Real),
              "std::complex<Real> must have tightly packed [re, im] layout");
static_assert(sizeof(CplxPod) == sizeof(Complex),
              "CplxPod must match std::complex<Real> size");

#if defined(__CUDACC__) || defined(EM_ENABLE_CUDA)
#if EM_USE_FLOAT
using CudaComplex = cuFloatComplex;
#else
using CudaComplex = cuDoubleComplex;
#endif
static_assert(sizeof(CudaComplex) == sizeof(Complex),
              "CudaComplex must match std::complex<Real> size");
#endif

inline CplxPod to_pod(const Complex& z) noexcept {
    return CplxPod{z.real(), z.imag()};
}

inline Complex from_pod(const CplxPod& z) noexcept {
    return Complex{z.re, z.im};
}

inline Real abs_sq(const Complex& z) noexcept {
    return z.real() * z.real() + z.imag() * z.imag();
}

// exp(-j * theta) = cos(theta) - j * sin(theta)
inline Complex exp_mi(Real theta) noexcept {
    return Complex{std::cos(theta), -std::sin(theta)};
}

}  // namespace fd_em
