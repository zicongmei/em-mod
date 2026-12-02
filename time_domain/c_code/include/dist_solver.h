#ifndef EM_DIST_SOLVER_H
#define EM_DIST_SOLVER_H

#include "em_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef EM_ENABLE_MPI

typedef struct {
    int rank;
    int nranks;
    int nprow;
    int npcol;
    int myrow;
    int mycol;
    size_t N;
    size_t mb;
    size_t nb;
    size_t loc_m;
    size_t loc_n;
    size_t lld;
} em_dist_layout_t;

typedef struct em_dist_ctx em_dist_ctx_t;

int em_dist_get_rank_size(int *rank, int *nranks);

void em_dist_choose_layout(size_t N, int rank, int nranks,
                           em_dist_layout_t *layout);

int em_dist_create(const em_dist_layout_t *layout, em_dist_ctx_t **out_ctx);

int em_dist_factorize_z(em_dist_ctx_t *ctx, const em_real_t *h_Z_loc);

int em_dist_set_alpha_beta(em_dist_ctx_t *ctx,
                           const em_real_t *h_alpha_loc,
                           const em_real_t *h_beta_loc,
                           int verbose);

int em_dist_matvec_alpha(em_dist_ctx_t *ctx, const em_real_t *x_global,
                         em_real_t *y_global);

int em_dist_matvec_beta(em_dist_ctx_t *ctx, const em_real_t *x_global,
                        em_real_t *y_global);

int em_dist_solve_z(em_dist_ctx_t *ctx, const em_real_t *gamma_global,
                    em_real_t *u_global);

int em_dist_allreduce_sum(em_real_t *buf, size_t count);

int em_dist_allreduce_max_int(int local_val, int *global_max);

int em_dist_allreduce_min_int(int local_val, int *global_min);

int em_dist_select_device(void);

int em_dist_barrier(void);

const char *em_dist_backend_name(const em_dist_ctx_t *ctx);

void em_dist_destroy(em_dist_ctx_t *ctx);

/*
 * Multi-VM GPU Out-of-Core Left-Looking Real Slab LU Context (1 x nranks grid)
 * for Time-Domain RWG/Wire/Junction MOD.
 */
typedef struct em_dist_ooc_ctx em_dist_ooc_ctx_t;

size_t em_dist_ooc_numroc(size_t n, size_t nb, int rank, int nranks);

int em_dist_ooc_create(size_t N, size_t max_slab_cols, size_t nb, int verbose,
                       em_dist_ooc_ctx_t **out_ctx);

int em_dist_ooc_upload_slab(em_dist_ooc_ctx_t *ctx,
                            const em_real_t *h_slab_loc,
                            size_t loc_cols);

/* Return device pointer to local active OOC slab buffer (N * max_loc_cols). */
em_real_t *em_dist_ooc_device_slab(em_dist_ooc_ctx_t *ctx);

int em_dist_ooc_apply_pivots(em_dist_ooc_ctx_t *ctx,
                             size_t loc_cols,
                             size_t col_offset,
                             size_t n_pivs,
                             const int64_t *h_ipiv_1based);

int em_dist_ooc_update_panel(em_dist_ooc_ctx_t *ctx,
                             size_t loc_cols,
                             size_t g_col0,
                             size_t w,
                             int owner_rank,
                             const em_real_t *h_panel_owner);

int em_dist_ooc_factor_panel(em_dist_ooc_ctx_t *ctx,
                             size_t col_offset,
                             size_t slab_cols,
                             size_t loc_cols,
                             int64_t *h_ipiv_out);

int em_dist_ooc_download_slab(em_dist_ooc_ctx_t *ctx,
                              em_real_t *h_slab_loc,
                              size_t loc_cols);

/* Free GPU factorization buffers before CUDA marching so marching gets full VRAM. */
void em_dist_ooc_release_factor_gpu(em_dist_ooc_ctx_t *ctx);

int em_dist_ooc_bcast_vec(em_dist_ooc_ctx_t *ctx,
                          em_real_t *vec,
                          size_t count,
                          int root_rank);

int em_dist_ooc_sync_rc(em_dist_ooc_ctx_t *ctx, int local_rc);

void em_dist_ooc_destroy(em_dist_ooc_ctx_t *ctx);

#endif /* EM_ENABLE_MPI */

#ifdef __cplusplus
}
#endif

#endif /* EM_DIST_SOLVER_H */
