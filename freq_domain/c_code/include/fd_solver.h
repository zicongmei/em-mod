#ifndef FD_SOLVER_H
#define FD_SOLVER_H

#include "basis.h"
#include "em_types.h"
#include "geom.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FD_SRC_PLANE_WAVE = 0,
    FD_SRC_WIRE_VOLTAGE = 1
} fd_source_type_t;

typedef enum {
    FD_WAVE_UNIT = 0,      /* Unit harmonic amplitude: E(w) = amplitude (transfer function) */
    FD_WAVE_GAUSSIAN = 1   /* Gaussian pulse FT of A*exp(-0.5*((t-t0)/sigma)^2): A*sigma*sqrt(2*pi)*exp(-j*w*t0 - 0.5*(w*sigma)^2) */
} fd_wave_type_t;

typedef enum {
    FD_BACKEND_AUTO = 0,
    FD_BACKEND_CPU = 1,
    FD_BACKEND_LAPACK = 2,
    FD_BACKEND_CUDA = 3
} fd_backend_t;

typedef struct {
    fd_source_type_t type;
    /* Plane wave parameters */
    vec3_t k_hat;
    vec3_t E0;
    vec3_t r_ref;
    /* Wire / junction delta-gap voltage port */
    int port_basis_idx;
    em_real_t port_weight;
    /* Optional pulse spectrum weighting */
    fd_wave_type_t wave_type;
    em_real_t amplitude;
    em_real_t t0;
    em_real_t sigma;
} fd_source_t;

typedef struct {
    const double *freqs_hz;
    size_t num_freqs;

    /* 3-tier quadrature defaults matching time_domain/c_code identically */
    int quad_tri_near;     /* default 16 (Wilton 1/R + smooth remainder) */
    int quad_tri_mid;      /* default 7 */
    int quad_tri_far;      /* default 3 */
    em_real_t near_ratio;  /* default 2.0 */
    em_real_t mid_ratio;   /* default 5.0 */
    int quad_wire_near;    /* default 12 */
    int quad_wire_far;     /* default 4 */
    int quad_junc_duffy;   /* default 8 */

    fd_backend_t backend;
    int num_threads;       /* 0 = OpenMP default */
    int verbose;
} fd_config_t;

typedef struct {
    size_t num_basis;
    size_t num_freqs;
    double *freqs_hz;        /* [num_freqs] */
    em_cplx_t *I_sol;        /* [num_freqs * num_basis], row f = I_sol + f * num_basis */
    const char *backend_used;
    const char *precision_used;
    double time_assemble;    /* total assembly time across all freqs (s) */
    double time_solve;       /* total factorization + solve time across all freqs (s) */
    double time_total;       /* total wall time (s) */
} fd_solution_t;

void fd_config_default(fd_config_t *cfg);

/* Evaluate Fourier spectrum of the configured excitation waveform at angular freq w. */
em_cplx_t fd_source_spectrum(const fd_source_t *src, double freq_hz);

/* Solve FD-EFIE MoM across all frequencies in cfg->freqs_hz[0..num_freqs-1]. */
int fd_mom_solve_sweep(const em_geom_t *g,
                       const em_basis_set_t *b,
                       const fd_source_t *src,
                       const fd_config_t *cfg,
                       fd_solution_t *sol);

void fd_solution_free(fd_solution_t *sol);

#ifdef __cplusplus
}
#endif

#endif /* FD_SOLVER_H */
