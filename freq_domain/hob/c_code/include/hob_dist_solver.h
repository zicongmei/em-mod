#ifndef HOB_DIST_SOLVER_H
#define HOB_DIST_SOLVER_H

#include "hob_types.h"

#include <stddef.h>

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
} hob_dist_layout_t;

typedef struct hob_dist_ctx hob_dist_ctx_t;

int hob_dist_get_rank_size(int *rank, int *nranks);

void hob_dist_choose_layout(size_t N, int rank, int nranks,
                            hob_dist_layout_t *layout);

int hob_dist_create(const hob_dist_layout_t *layout, int verbose,
                    hob_dist_ctx_t **out_ctx);

int hob_dist_solve(hob_dist_ctx_t *ctx,
                   const em_cplx_t *h_Z_loc,
                   const em_cplx_t *h_V_all,
                   em_cplx_t *h_I_out);

/* Return device pointer to local 2D block-cyclic Z tile (lld * loc_n). */
em_cplx_t *hob_dist_device_z(hob_dist_ctx_t *ctx);

/* Factorize and solve directly from ctx->d_Z (already filled on GPU). */
int hob_dist_solve_device(hob_dist_ctx_t *ctx,
                          const em_cplx_t *h_V_all,
                          em_cplx_t *h_I_out);

int hob_dist_barrier(void);

int hob_dist_allreduce_min_int(int local_val, int *global_min);

const char *hob_dist_backend_name(const hob_dist_ctx_t *ctx);

void hob_dist_destroy(hob_dist_ctx_t *ctx);

/*
 * Multi-VM GPU Out-of-Core Left-Looking Slab LU Context (1 x nranks grid).
 *
 * Each slab A_k (N x B_k) is distributed 1 x nranks with block size `nb` so
 * sub-panel t of width <= nb belongs wholly to rank (t % nranks) on its local
 * disk, while every rank holds full column height N of its local slab columns
 * (enabling 100% local cuBLAS TRSM + GEMM updates with zero network traffic).
 */
typedef struct hob_dist_ooc_ctx hob_dist_ooc_ctx_t;

size_t hob_dist_ooc_numroc(size_t n, size_t nb, int rank, int nranks);

int hob_dist_ooc_create(size_t N, size_t max_slab_cols, size_t nb, int verbose,
                        hob_dist_ooc_ctx_t **out_ctx);

int hob_dist_ooc_upload_slab(hob_dist_ooc_ctx_t *ctx,
                             const em_cplx_t *h_slab_loc,
                             size_t loc_cols);

/* Return device pointer to local active OOC slab buffer (N * max_loc_cols). */
em_cplx_t *hob_dist_ooc_device_slab(hob_dist_ooc_ctx_t *ctx);

int hob_dist_ooc_apply_pivots(hob_dist_ooc_ctx_t *ctx,
                              size_t loc_cols,
                              size_t col_offset,
                              size_t n_pivs,
                              const int64_t *h_ipiv_1based);

int hob_dist_ooc_update_panel(hob_dist_ooc_ctx_t *ctx,
                              size_t loc_cols,
                              size_t g_col0,
                              size_t w,
                              int owner_rank,
                              const em_cplx_t *h_panel_owner);

int hob_dist_ooc_factor_panel(hob_dist_ooc_ctx_t *ctx,
                              size_t col_offset,
                              size_t slab_cols,
                              size_t loc_cols,
                              int64_t *h_ipiv_out);

int hob_dist_ooc_download_slab(hob_dist_ooc_ctx_t *ctx,
                               em_cplx_t *h_slab_loc,
                               size_t loc_cols);

int hob_dist_ooc_bcast_vec(hob_dist_ooc_ctx_t *ctx,
                           em_cplx_t *vec,
                           size_t count,
                           int root_rank);

int hob_dist_ooc_sync_rc(hob_dist_ooc_ctx_t *ctx, int local_rc);

void hob_dist_ooc_destroy(hob_dist_ooc_ctx_t *ctx);

#endif /* EM_ENABLE_MPI */

#ifdef __cplusplus
}
#endif

#endif /* HOB_DIST_SOLVER_H */
