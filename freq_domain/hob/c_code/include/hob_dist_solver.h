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

int hob_dist_barrier(void);

const char *hob_dist_backend_name(const hob_dist_ctx_t *ctx);

void hob_dist_destroy(hob_dist_ctx_t *ctx);

#endif /* EM_ENABLE_MPI */

#ifdef __cplusplus
}
#endif

#endif /* HOB_DIST_SOLVER_H */
