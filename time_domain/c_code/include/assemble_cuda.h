#ifndef EM_ASSEMBLE_CUDA_H
#define EM_ASSEMBLE_CUDA_H

#include "basis.h"
#include "em_types.h"
#include "geom.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef EM_ENABLE_CUDA

typedef struct em_asm_cuda em_asm_cuda_t;

typedef struct {
    int n_pts;
    const vec3_t *pos;   /* [num_tris * n_pts] */
    const em_real_t *aw; /* [num_tris * n_pts] */
} em_asm_tri_tier_desc_t;

/*
 * Create a reusable GPU RWG Triangle-Triangle assembly context for Time-Domain
 * MOD on the current CUDA device. Uploads precomputed triangle geometry, RWG
 * basis evaluations across all 3 quadrature tiers (near/mid/far), and vertices
 * for analytical GPU Wilton 1/R singularity evaluation.
 */
int em_asm_cuda_create(const em_geom_t *g,
                       const em_basis_set_t *b,
                       const em_asm_tri_tier_desc_t tiers[3],
                       em_real_t near_ratio,
                       em_real_t mid_ratio,
                       em_asm_cuda_t **out_ctx);

void em_asm_cuda_destroy(em_asm_cuda_t *ctx);

/* Query free VRAM in bytes on current CUDA device (0 if unavailable). */
size_t em_asm_cuda_free_vram(void);

/*
 * Assemble RWG Triangle-Triangle contributions into (alpha, beta) for a target
 * tile/slab/strip described by row_map[N], col_map[N], leading dimension `lld`,
 * and `loc_n` columns.
 *
 * - If d_A_ext != NULL and d_B_ext != NULL: writes directly into caller's
 *   device buffers (zeroing them first). If h_A_out / h_B_out are non-NULL,
 *   also downloads results to host.
 * - If d_A_ext == NULL (or d_B_ext == NULL): allocates/reuses internal GPU
 *   buffers of size `lld * loc_n` and downloads to h_A_out / h_B_out.
 * - If `symmetric_upper != 0` (e.g., full single-node N x N): evaluates upper
 *   triangle (p <= q) only and scatters symmetrically (2x faster).
 * - If `symmetric_upper == 0` (e.g., OOC slab or 2D distributed tile): evaluates
 *   ordered active pairs (r_list x c_list) directly into owned (row, col) entries.
 */
int em_asm_cuda_assemble_tris(em_asm_cuda_t *ctx,
                              em_real_t kappa,
                              size_t lld,
                              size_t loc_n,
                              const int32_t *h_row_map,
                              const int32_t *h_col_map,
                              const uint32_t *h_r_list,
                              size_t n_r,
                              const uint32_t *h_c_list,
                              size_t n_c,
                              int symmetric_upper,
                              em_real_t *d_A_ext,
                              em_real_t *d_B_ext,
                              em_real_t *h_A_out,
                              em_real_t *h_B_out);

/*
 * Direct-to-VRAM OOC helper: uses caller's `d_slab` as d_A and a temporary
 * device buffer for d_B (only if it fits in <= 60% of free VRAM), downloads
 * alpha -> h_A_out and beta -> h_B_out, optionally combines
 * d_slab = c_a * d_slab + c_b * d_B on GPU, and immediately frees temporary d_B.
 * Sets *out_used_direct = 1 if executed, or 0 if VRAM was too tight.
 */
int em_asm_cuda_assemble_ooc_direct(em_asm_cuda_t *ctx,
                                    em_real_t kappa,
                                    size_t lld,
                                    size_t loc_n,
                                    const int32_t *h_row_map,
                                    const int32_t *h_col_map,
                                    const uint32_t *h_r_list,
                                    size_t n_r,
                                    const uint32_t *h_c_list,
                                    size_t n_c,
                                    em_real_t *d_slab,
                                    em_real_t *h_A_out,
                                    em_real_t *h_B_out,
                                    int combine_z,
                                    em_real_t c_a,
                                    em_real_t c_b,
                                    int *out_used_direct);

/*
 * In-place GPU linear combination: d_A[i] = c_a * d_A[i] + c_b * d_B[i].
 */
int em_asm_cuda_combine_z(em_asm_cuda_t *ctx,
                          em_real_t *d_A,
                          const em_real_t *d_B,
                          size_t count,
                          em_real_t c_a,
                          em_real_t c_b);

#endif /* EM_ENABLE_CUDA */

#ifdef __cplusplus
}
#endif

#endif /* EM_ASSEMBLE_CUDA_H */
