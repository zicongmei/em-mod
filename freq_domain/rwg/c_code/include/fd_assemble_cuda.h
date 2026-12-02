#ifndef FD_ASSEMBLE_CUDA_H
#define FD_ASSEMBLE_CUDA_H

#include "basis.h"
#include "em_types.h"
#include "geom.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef EM_ENABLE_CUDA

typedef struct fd_asm_cuda fd_asm_cuda_t;

typedef struct {
    int n_pts;
    const vec3_t *pos;   /* [num_tris * n_pts] */
    const em_real_t *aw; /* [num_tris * n_pts] */
} fd_asm_tri_tier_desc_t;

typedef struct {
    size_t idx;
    em_cplx_t val;
} fd_asm_triplet_t;

/*
 * Create reusable GPU RWG Triangle-Triangle assembly context for Frequency-Domain
 * EFIE MoM on the current CUDA device.
 */
int fd_asm_cuda_create(const em_geom_t *g,
                       const em_basis_set_t *b,
                       const fd_asm_tri_tier_desc_t tiers[3],
                       em_real_t near_ratio,
                       em_real_t mid_ratio,
                       fd_asm_cuda_t **out_ctx);

void fd_asm_cuda_destroy(fd_asm_cuda_t *ctx);

size_t fd_asm_cuda_free_vram(void);

/*
 * Assemble complex RWG Triangle-Triangle entries into `d_Z_ext` (if non-NULL)
 * or internal device buffer (if NULL), with optional download to `h_Z_out`.
 */
int fd_asm_cuda_assemble_tris(fd_asm_cuda_t *ctx,
                              em_real_t k_wave,
                              em_cplx_t c_a,
                              em_cplx_t c_b,
                              size_t lld,
                              size_t loc_n,
                              const int32_t *h_row_map,
                              const int32_t *h_col_map,
                              const uint32_t *h_r_list,
                              size_t n_r,
                              const uint32_t *h_c_list,
                              size_t n_c,
                              int symmetric_upper,
                              em_cplx_t *d_Z_ext,
                              em_cplx_t *h_Z_out);

/* Scatter sparse CPU wire/junction triplets onto `d_Z_ext`. */
int fd_asm_cuda_add_triplets(fd_asm_cuda_t *ctx,
                             em_cplx_t *d_Z_ext,
                             const fd_asm_triplet_t *h_triplets,
                             size_t n_triplets);

#endif /* EM_ENABLE_CUDA */

#ifdef __cplusplus
}
#endif

#endif /* FD_ASSEMBLE_CUDA_H */
