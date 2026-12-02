#ifndef EM_PRECISION_H
#define EM_PRECISION_H

#include <math.h>

/*
 * Single point of precision configuration for freq_domain/c_code.
 *
 * Set EM_USE_FLOAT to 0 for double / double complex (FP64, default),
 * or 1 for float / float complex (FP32), or pass `make PRECISION=float`.
 */
#ifndef EM_USE_FLOAT
#define EM_USE_FLOAT 0
#endif

#if EM_USE_FLOAT
typedef float em_real_t;
#define EM_REAL_NAME      "float"
#define EM_R(x)           ((float)(x))
#define EM_REAL_FMT       "%.9g"
#define EM_REAL_FMT_SHORT "%.6g"
#define EM_REAL_EPS       1.1920929e-7f
#define EM_REAL_BIG       1.0e30f
#define EM_FABS(x)        fabsf(x)
#define EM_SQRT(x)        sqrtf(x)
#define EM_EXP(x)         expf(x)
#define EM_EXPM1(x)       expm1f(x)
#define EM_LOG(x)         logf(x)
#define EM_SIN(x)         sinf(x)
#define EM_COS(x)         cosf(x)
#define EM_ACOS(x)        acosf(x)
#define EM_ATAN2(y, x)    atan2f((y), (x))
#define EM_FLOOR(x)       floorf(x)
#define EM_CEIL(x)        ceilf(x)
#define EM_POW(x, y)      powf((x), (y))
#else
typedef double em_real_t;
#define EM_REAL_NAME      "double"
#define EM_R(x)           ((double)(x))
#define EM_REAL_FMT       "%.17g"
#define EM_REAL_FMT_SHORT "%.12g"
#define EM_REAL_EPS       2.220446049250313e-16
#define EM_REAL_BIG       1.0e300
#define EM_FABS(x)        fabs(x)
#define EM_SQRT(x)        sqrt(x)
#define EM_EXP(x)         exp(x)
#define EM_EXPM1(x)       expm1(x)
#define EM_LOG(x)         log(x)
#define EM_SIN(x)         sin(x)
#define EM_COS(x)         cos(x)
#define EM_ACOS(x)        acos(x)
#define EM_ATAN2(y, x)    atan2((y), (x))
#define EM_FLOOR(x)       floor(x)
#define EM_CEIL(x)        ceil(x)
#define EM_POW(x, y)      pow((x), (y))
#endif

/*
 * Portable POD complex type binary-compatible with:
 *   - C11 double _Complex / float _Complex
 *   - CUDA cuDoubleComplex / cuFloatComplex (CUDA_C_64F / CUDA_C_32F)
 *   - Fortran COMPLEX*16 / COMPLEX*8 (LAPACK zgetrf_ / cgetrf_)
 */
typedef struct {
    em_real_t re;
    em_real_t im;
} em_cplx_t;

static inline em_cplx_t cplx_make(em_real_t re, em_real_t im) {
    em_cplx_t z = {re, im};
    return z;
}

static inline em_cplx_t cplx_zero(void) {
    em_cplx_t z = {EM_R(0.0), EM_R(0.0)};
    return z;
}

static inline em_cplx_t cplx_add(em_cplx_t a, em_cplx_t b) {
    return cplx_make(a.re + b.re, a.im + b.im);
}

static inline em_cplx_t cplx_sub(em_cplx_t a, em_cplx_t b) {
    return cplx_make(a.re - b.re, a.im - b.im);
}

static inline em_cplx_t cplx_scale(em_cplx_t a, em_real_t s) {
    return cplx_make(a.re * s, a.im * s);
}

static inline em_cplx_t cplx_mul(em_cplx_t a, em_cplx_t b) {
    return cplx_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

static inline em_cplx_t cplx_div(em_cplx_t a, em_cplx_t b) {
    em_real_t br = EM_FABS(b.re), bi = EM_FABS(b.im);
    if (br >= bi) {
        em_real_t r = b.im / b.re;
        em_real_t d = b.re + b.im * r;
        return cplx_make((a.re + a.im * r) / d, (a.im - a.re * r) / d);
    } else {
        em_real_t r = b.re / b.im;
        em_real_t d = b.im + b.re * r;
        return cplx_make((a.re * r + a.im) / d, (a.im * r - a.re) / d);
    }
}

static inline em_real_t cplx_abs2(em_cplx_t a) {
    return a.re * a.re + a.im * a.im;
}

static inline em_real_t cplx_abs(em_cplx_t a) {
    return EM_SQRT(cplx_abs2(a));
}

/* exp(-j * theta) = cos(theta) - j * sin(theta) */
static inline em_cplx_t cplx_exp_mi(em_real_t theta) {
    return cplx_make(EM_COS(theta), -EM_SIN(theta));
}

#endif /* EM_PRECISION_H */
