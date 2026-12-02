#ifndef EM_MOD_SOLVER_H
#define EM_MOD_SOLVER_H

#include "basis.h"
#include "em_linsolve.h"
#include "excitation.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EM_MOD_STORAGE_IN_CORE = 0,
    EM_MOD_STORAGE_OUT_OF_CORE = 1
} em_mod_storage_t;

typedef struct {
    em_real_t s;
    int max_degree;
    int quad_tri_near;
    int quad_tri_mid;
    int quad_tri_far;
    int quad_wire_near;
    int quad_wire_far;
    int quad_junc_duffy;
    em_real_t near_ratio;
    em_real_t mid_ratio;
    em_ls_backend_t backend;
    em_mod_storage_t storage;  /* EM_MOD_STORAGE_IN_CORE (default) or OUT_OF_CORE */
    const char *ooc_dir;       /* directory for OOC slab files (default "/tmp/em_mod_ooc") */
    size_t ooc_slab_cols;      /* explicit slab width B (0 = auto from ooc_max_mem_gib) */
    double ooc_max_mem_gib;    /* per-rank active slab budget in GiB (0 = default 6.0) */
    int ooc_keep_files;        /* 0 = auto-delete slab files after solve, 1 = keep */
    int num_threads;
    int verbose;
} em_mod_config_t;

typedef struct {
    size_t num_basis;
    int max_degree;
    em_real_t s;
    em_real_t *u;

    /* Wall-clock timing diagnostics (always double seconds) */
    double time_assemble_z;
    double time_factorize;
    double time_omega;
    double time_march;
    double time_ooc_io;
    const char *backend_used;
    const char *precision_used;
    const char *storage_used;
    size_t ooc_num_slabs;
    size_t ooc_slab_cols;
} em_mod_solution_t;

void em_mod_config_default(em_mod_config_t *cfg);

int em_mod_assemble_matrices(const em_geom_t *g, const em_basis_set_t *b,
                             const em_mod_config_t *cfg, em_real_t s,
                             em_real_t *alpha_colmajor,
                             em_real_t *beta_colmajor,
                             em_real_t *Z_colmajor);

int em_mod_solve(const em_geom_t *g, const em_basis_set_t *b,
                 const em_source_t *src, const em_mod_config_t *cfg,
                 em_mod_solution_t *sol);

void em_mod_solution_free(em_mod_solution_t *sol);

int em_mod_reconstruct_weights(const em_mod_solution_t *sol,
                               const em_real_t *times, size_t n_times,
                               em_real_t *out_I_weights,
                               em_real_t *out_u_weights);

int em_mod_reconstruct_single(const em_mod_solution_t *sol, size_t basis_idx,
                              const em_real_t *times, size_t n_times,
                              em_real_t *out_I);

#ifdef __cplusplus
}
#endif

#endif /* EM_MOD_SOLVER_H */
