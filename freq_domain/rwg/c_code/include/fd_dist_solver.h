#ifndef FD_DIST_SOLVER_H
#define FD_DIST_SOLVER_H

#include "em_types.h"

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
} fd_dist_layout_t;

typedef struct fd_dist_ctx fd_dist_ctx_t;

int fd_dist_get_rank_size(int *rank, int *nranks);

void fd_dist_choose_layout(size_t N, int rank, int nranks,
                           fd_dist_layout_t *layout);

int fd_dist_create(const fd_dist_layout_t *layout, int verbose,
                   fd_dist_ctx_t **out_ctx);

/*
 * Factorize and solve complex dense system Z * I = V across all MPI GPUs using
 * cuSOLVERMp (cusolverMpGetrf + cusolverMpGetrs in CUDA_C_64F / CUDA_C_32F).
 *
 * h_Z_loc : this rank's 2D block-cyclic column-major tile (lld * loc_n)
 * h_V_all : global RHS vector of length N (identical on all ranks)
 * h_I_out : solved global current vector of length N (delivered to all ranks)
 */
int fd_dist_solve(fd_dist_ctx_t *ctx,
                  const em_cplx_t *h_Z_loc,
                  const em_cplx_t *h_V_all,
                  em_cplx_t *h_I_out);

/* Return device pointer to local 2D block-cyclic Z tile (lld * loc_n). */
em_cplx_t *fd_dist_device_z(fd_dist_ctx_t *ctx);

/* Factorize and solve directly from ctx->d_Z (already filled on GPU). */
int fd_dist_solve_device(fd_dist_ctx_t *ctx,
                         const em_cplx_t *h_V_all,
                         em_cplx_t *h_I_out);

int fd_dist_allreduce_min_int(int local_val, int *global_min);

int fd_dist_barrier(void);

const char *fd_dist_backend_name(const fd_dist_ctx_t *ctx);

void fd_dist_destroy(fd_dist_ctx_t *ctx);

#endif /* EM_ENABLE_MPI */

#ifdef __cplusplus
}
#endif

#endif /* FD_DIST_SOLVER_H */
