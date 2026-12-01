#ifndef EM_PRECISION_H
#define EM_PRECISION_H

#include "em_ls_precision.h"

#include <math.h>

/*
 * Single point of precision configuration for em-mod.
 *
 * `em_real_t` mirrors `em_ls_real_t` (configured by EM_USE_FLOAT in
 * packages/linsolve/include/em_ls_precision.h, or via -DEM_USE_FLOAT=1 /
 * `make PRECISION=float`). Default is double precision (EM_USE_FLOAT = 0).
 */
typedef em_ls_real_t em_real_t;

#if EM_USE_FLOAT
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

#endif /* EM_PRECISION_H */
