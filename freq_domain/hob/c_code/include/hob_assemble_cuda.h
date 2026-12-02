#ifndef HOB_ASSEMBLE_CUDA_H
#define HOB_ASSEMBLE_CUDA_H

#include "hob_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef EM_ENABLE_CUDA

typedef struct hob_cuda_asm hob_cuda_asm_t;

typedef struct {
    int m_pts;
    const vec3_t *pos;       /* [num_quads * m_pts] */
    const size_t *dof_off;   /* [num_quads + 1] */
    const em_real_t *Fx;     /* [dof_off[num_quads]] */
    const em_real_t *Fy;
    const em_real_t *Fz;
    const em_real_t *Div;
} hob_cuda_tier_desc_t;

typedef struct {
    size_t idx;
    em_cplx_t val;
} hob_cuda_triplet_t;

/*
 * Create a reusable GPU HOB matrix assembly context on the current CUDA device.
 *
 * tiers_in[0] = near tier (tiers[1] in hob_solver.c)
 * tiers_in[1] = far  tier (tiers[2] in hob_solver.c)
 *
 * Sets out_tier_gpu_ok[t] = 1 if tier t is resident on GPU and fits shared
 * memory, or 0 if caller should assemble tier t on CPU.
 */
int hob_cuda_asm_create(size_t N,
                        size_t num_quads,
                        int max_K,
                        const uint32_t *quad_dof_off,
                        const int32_t *quad_gidx,
                        const hob_cuda_tier_desc_t tiers_in[2],
                        int out_tier_gpu_ok[2],
                        hob_cuda_asm_t **out_ctx);

void hob_cuda_asm_destroy(hob_cuda_asm_t *ctx);

/* Query free VRAM in bytes on the current CUDA device (0 if unavailable). */
size_t hob_cuda_asm_free_vram(void);

/*
 * Begin assembling a target matrix/slab/strip into `d_Z_ext` (caller-owned
 * GPU buffer of `lld * loc_n` complex entries) OR internal GPU buffer if
 * `d_Z_ext == NULL`.
 *
 * Zeroes the device buffer and uploads global-to-local index maps
 * `h_row_map[N]` and `h_col_map[N]` (-1 indicates unowned row/col).
 */
int hob_cuda_asm_begin(hob_cuda_asm_t *ctx,
                       em_cplx_t *d_Z_ext,
                       size_t lld,
                       size_t loc_n,
                       const int32_t *h_row_map,
                       const int32_t *h_col_map,
                       em_real_t k_wave,
                       em_cplx_t c_a,
                       em_cplx_t c_b);

/*
 * Enqueue GPU assembly for a batch of `(p, q)` quad pairs (p < q) of tier
 * `tier_idx` (0 = near, 1 = far). Accumulates symmetrically into the active
 * target buffer via row_map/col_map (matching hob_scatter_pair_both).
 */
int hob_cuda_asm_add_pairs(hob_cuda_asm_t *ctx,
                           int tier_idx,
                           const uint32_t *h_p,
                           const uint32_t *h_q,
                           size_t n_pairs);

/*
 * Scatter sparse CPU contributions (e.g., self-patch Duffy + touching tier 0)
 * onto the active GPU target buffer.
 */
int hob_cuda_asm_add_triplets(hob_cuda_asm_t *ctx,
                              const hob_cuda_triplet_t *h_triplets,
                              size_t n_triplets);

/*
 * Synchronize GPU assembly stream and optionally download `lld * loc_n`
 * complex entries to `h_Z_out` (if non-NULL).
 */
int hob_cuda_asm_finish(hob_cuda_asm_t *ctx,
                        em_cplx_t *h_Z_out,
                        size_t lld,
                        size_t loc_n);

#endif /* EM_ENABLE_CUDA */

#ifdef __cplusplus
}
#endif

#endif /* HOB_ASSEMBLE_CUDA_H */
