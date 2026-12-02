#ifndef EM_LS_PRECISION_H
#define EM_LS_PRECISION_H

/*
 * Configurable floating-point precision for libem_linsolve (and em-mod).
 *
 * Change EM_USE_FLOAT to:
 *   0 -> double precision (FP64, default)
 *   1 -> single precision (FP32, float)
 *
 * Can also be overridden from the command line or Makefile via:
 *   -DEM_USE_FLOAT=1   (or `make PRECISION=float`)
 */
#ifndef EM_USE_FLOAT
#define EM_USE_FLOAT 0
#endif

#if EM_USE_FLOAT
typedef float em_ls_real_t;
#define EM_LS_REAL_NAME "float"
#define EM_LS_R(x)      ((float)(x))
#define EM_LS_FABS(x)   fabsf(x)
#define EM_LS_SQRT(x)   sqrtf(x)
#else
typedef double em_ls_real_t;
#define EM_LS_REAL_NAME "double"
#define EM_LS_R(x)      ((double)(x))
#define EM_LS_FABS(x)   fabs(x)
#define EM_LS_SQRT(x)   sqrt(x)
#endif

#endif /* EM_LS_PRECISION_H */
