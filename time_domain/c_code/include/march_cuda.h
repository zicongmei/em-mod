#ifndef EM_MARCH_CUDA_H
#define EM_MARCH_CUDA_H

#include "em_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct em_march_cuda em_march_cuda_t;

#ifdef EM_ENABLE_CUDA

int em_march_cuda_create(
    size_t num_tris,
    const int n_pts[3],
    const em_real_t *const pos_x[3],
    const em_real_t *const pos_y[3],
    const em_real_t *const pos_z[3],
    const em_real_t *const aw[3],
    const em_real_t *tri_cx,
    const em_real_t *tri_cy,
    const em_real_t *tri_cz,
    const em_real_t *tri_h,
    const uint8_t *tri_has_rwg,
    em_real_t mid_ratio,
    const size_t *near_ptr,
    const uint32_t *near_idx,
    size_t nnz_near,
    const size_t *mid_ptr,
    const uint32_t *mid_idx,
    size_t nnz_mid,
    int max_degree,
    em_real_t s,
    em_march_cuda_t **out_ctx);

int em_march_cuda_push_degree(
    em_march_cuda_t *ctx,
    int deg_j,
    const em_real_t *const Ex_slice[3],
    const em_real_t *const Ey_slice[3],
    const em_real_t *const Ez_slice[3],
    const em_real_t *D_slice);

int em_march_cuda_eval_degree(
    em_march_cuda_t *ctx,
    int deg_i,
    em_real_t *out_Wx[3],
    em_real_t *out_Wy[3],
    em_real_t *out_Wz[3],
    em_real_t *out_S[3]);

void em_march_cuda_set_obs_partition(
    em_march_cuda_t *ctx,
    size_t obs_offset,
    size_t obs_stride);

void em_march_cuda_destroy(em_march_cuda_t *ctx);

#endif /* EM_ENABLE_CUDA */

#ifdef __cplusplus
}
#endif

#endif /* EM_MARCH_CUDA_H */
