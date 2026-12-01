#ifndef EM_TYPES_H
#define EM_TYPES_H

#include "em_precision.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact SI physical constants in configured precision em_real_t */
#define EM_PI   EM_R(3.141592653589793238462643383279502884)
#define EM_C0   EM_R(299792458.0)
#define EM_MU0  EM_R(4.0e-7 * 3.141592653589793238462643383279502884)
#define EM_EPS0 EM_R(1.0 / (4.0e-7 * 3.141592653589793238462643383279502884 * 299792458.0 * 299792458.0))
#define EM_ETA0 EM_R(4.0e-7 * 3.141592653589793238462643383279502884 * 299792458.0)

typedef enum {
    EM_OK = 0,
    EM_ERR_INVALID_ARG = -1,
    EM_ERR_ALLOC = -2,
    EM_ERR_IO = -3,
    EM_ERR_PARSE = -4,
    EM_ERR_GEOM = -5,
    EM_ERR_SOLVER = -6
} em_status_t;

typedef struct {
    em_real_t x;
    em_real_t y;
    em_real_t z;
} vec3_t;

static inline vec3_t vec3_make(em_real_t x, em_real_t y, em_real_t z) {
    vec3_t v = {x, y, z};
    return v;
}

static inline vec3_t vec3_zero(void) {
    vec3_t v = {EM_R(0.0), EM_R(0.0), EM_R(0.0)};
    return v;
}

static inline vec3_t vec3_add(vec3_t a, vec3_t b) {
    return vec3_make(a.x + b.x, a.y + b.y, a.z + b.z);
}

static inline vec3_t vec3_sub(vec3_t a, vec3_t b) {
    return vec3_make(a.x - b.x, a.y - b.y, a.z - b.z);
}

static inline vec3_t vec3_scale(vec3_t a, em_real_t s) {
    return vec3_make(a.x * s, a.y * s, a.z * s);
}

static inline vec3_t vec3_axpy(em_real_t a, vec3_t x, vec3_t y) {
    return vec3_make(a * x.x + y.x, a * x.y + y.y, a * x.z + y.z);
}

static inline em_real_t vec3_dot(vec3_t a, vec3_t b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline vec3_t vec3_cross(vec3_t a, vec3_t b) {
    return vec3_make(a.y * b.z - a.z * b.y,
                     a.z * b.x - a.x * b.z,
                     a.x * b.y - a.y * b.x);
}

static inline em_real_t vec3_norm2(vec3_t a) {
    return vec3_dot(a, a);
}

static inline em_real_t vec3_norm(vec3_t a) {
    return EM_SQRT(vec3_dot(a, a));
}

static inline em_real_t vec3_dist2(vec3_t a, vec3_t b) {
    return vec3_norm2(vec3_sub(a, b));
}

static inline em_real_t vec3_dist(vec3_t a, vec3_t b) {
    return EM_SQRT(vec3_dist2(a, b));
}

static inline vec3_t vec3_normalize(vec3_t a) {
    em_real_t n = vec3_norm(a);
    return (n > EM_R(0.0)) ? vec3_scale(a, EM_R(1.0) / n) : vec3_zero();
}

#ifdef __cplusplus
}
#endif

#endif /* EM_TYPES_H */
