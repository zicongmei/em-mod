#ifndef HOB_SOLVER_H
#define HOB_SOLVER_H

#include "hob_basis.h"
#include "hob_geom.h"
#include "hob_types.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HOB_WAVE_UNIT = 0,
    HOB_WAVE_GAUSSIAN = 1
} hob_wave_type_t;

typedef enum {
    HOB_BACKEND_AUTO = 0,
    HOB_BACKEND_CPU = 1,
    HOB_BACKEND_LAPACK = 2,
    HOB_BACKEND_CUDA = 3
} hob_backend_t;

typedef enum {
    HOB_STORAGE_IN_CORE = 0,
    HOB_STORAGE_OUT_OF_CORE = 1
} hob_storage_t;

typedef struct {
    vec3_t k_hat;
    vec3_t E0;
    vec3_t r_ref;
    hob_wave_type_t wave_type;
    em_real_t amplitude;
    em_real_t t0;
    em_real_t sigma;
} hob_source_t;

typedef struct {
    const double *freqs_hz;
    size_t num_freqs;

    /* Quadrature orders per 1D axis (0 = auto based on basis order) */
    int quad_self_outer; /* default max(order + 2, 5) */
    int quad_self_duffy; /* default max(order + 2, 5) */
    int quad_touch;      /* default max(order + 4, 7) for touching quads */
    int quad_near;       /* default max(order + 2, 5) for close quads */
    int quad_far;        /* default max(order + 1, 3) for far quads */
    em_real_t near_ratio;/* default 2.5 */

    hob_backend_t backend;
    hob_storage_t storage;     /* HOB_STORAGE_IN_CORE (default) or HOB_STORAGE_OUT_OF_CORE */
    const char *ooc_dir;       /* directory for slab files (default "/tmp/em_hob_ooc") */
    size_t ooc_slab_cols;      /* explicit slab width B (0 = auto from ooc_max_mem_gib) */
    double ooc_max_mem_gib;    /* per-rank memory budget (GiB) for active slab (0 = default) */
    int ooc_keep_files;        /* 0 = delete slab files after solve, 1 = keep */

    int num_threads;
    int verbose;
} hob_config_t;

typedef struct {
    size_t num_basis;
    size_t num_freqs;
    double *freqs_hz;
    em_cplx_t *I_sol; /* [num_freqs * num_basis] */
    const char *backend_used;
    const char *precision_used;
    const char *storage_used;
    size_t ooc_num_slabs;
    size_t ooc_slab_cols;
    double time_assemble;
    double time_solve;
    double time_ooc_io;
    double time_total;
} hob_solution_t;

void hob_config_default(hob_config_t *cfg);

em_cplx_t hob_source_spectrum(const hob_source_t *src, double freq_hz);

/* Solve Sarkar HOB frequency-domain EFIE MoM across cfg->freqs_hz[0..num_freqs-1]. */
int hob_mom_solve_sweep(const hob_geom_t *g,
                        const hob_basis_set_t *b,
                        const hob_source_t *src,
                        const hob_config_t *cfg,
                        hob_solution_t *sol);

/*
 * Evaluate complex surface current density J_s(r_c) [A/m] at each quad centroid
 * (p = 0, s = 0) for frequency index `freq_idx`.
 * out_J_xyz must have length 3 * g->num_quads (interleaved Jx, Jy, Jz per quad).
 */
int hob_eval_centroid_currents(const hob_geom_t *g,
                               const hob_basis_set_t *b,
                               const hob_solution_t *sol,
                               size_t freq_idx,
                               em_cplx_t *out_J_xyz);

void hob_solution_free(hob_solution_t *sol);

#ifdef __cplusplus
}
#endif

#endif /* HOB_SOLVER_H */
