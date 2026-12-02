#ifdef EM_ENABLE_CUDA

#include "march_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdlib.h>

#if EM_USE_FLOAT
#define CUDA_DIRECT_X_MAX   140.0f
#define CUDA_LOG_UNDERFLOW  -85.0f
#define CUDA_RESCALE_BIG    1e25f
#define CUDA_RESCALE_SMALL  1e-25f
#define CUDA_RESCALE_LOG    57.56462732485114f
#define CUDA_CUTOFF_PAD     60.0f
#define CUDA_SMALL_X_TOL    1e-2f
__device__ static __forceinline__ float d_exp(float x) { return expf(x); }
__device__ static __forceinline__ float d_sqrt(float x) { return sqrtf(x); }
__device__ static __forceinline__ float d_fabs(float x) { return fabsf(x); }
__device__ static __forceinline__ float d_fmax(float a, float b) { return fmaxf(a, b); }
#else
#define CUDA_DIRECT_X_MAX   1200.0
#define CUDA_LOG_UNDERFLOW  -745.0
#define CUDA_RESCALE_BIG    1e150
#define CUDA_RESCALE_SMALL  1e-150
#define CUDA_RESCALE_LOG    345.38776394910684
#define CUDA_CUTOFF_PAD     140.0
#define CUDA_SMALL_X_TOL    1e-5
__device__ static __forceinline__ double d_exp(double x) { return exp(x); }
__device__ static __forceinline__ double d_sqrt(double x) { return sqrt(x); }
__device__ static __forceinline__ double d_fabs(double x) { return fabs(x); }
__device__ static __forceinline__ double d_fmax(double a, double b) { return fmax(a, b); }
#endif

struct em_march_cuda {
    size_t num_tris;
    int max_degree;
    size_t deg_count;
    int n_pts[3];
    size_t q_total[3];
    size_t obs_offset;
    size_t obs_stride;
    em_real_t s;
    em_real_t mid_ratio;

    em_real_t *d_pos_x[3];
    em_real_t *d_pos_y[3];
    em_real_t *d_pos_z[3];
    em_real_t *d_aw[3];

    em_real_t *d_tri_cx;
    em_real_t *d_tri_cy;
    em_real_t *d_tri_cz;
    em_real_t *d_tri_h;
    uint8_t *d_has_rwg;

    /* CSR neighbor lists for near (tier 0) and mid (tier 1) */
    uint32_t *d_near_ptr;
    uint32_t *d_near_idx;
    uint32_t *d_mid_ptr;
    uint32_t *d_mid_idx;

    /* Precomputed recurrence tables [deg_count] */
    em_real_t *d_inv_k;
    em_real_t *d_c1_k;
    em_real_t *d_c2_k;

    /*
     * Element-major (degree-contiguous) SoA history tables on device for optimal
     * L1 spatial locality when all warp threads broadcast the same source (qb, j):
     *   d_Ex[tier][pt * deg_count + j]
     *   d_D[q * deg_count + j]
     */
    em_real_t *d_Ex[3];
    em_real_t *d_Ey[3];
    em_real_t *d_Ez[3];
    em_real_t *d_D;

    /* Staging buffers for contiguous H2D degree slice upload + GPU scatter */
    em_real_t *d_stage_x[3];
    em_real_t *d_stage_y[3];
    em_real_t *d_stage_z[3];
    em_real_t *d_stage_D;

    /* Per-tier accumulated observation potentials [q_total[tier]] */
    em_real_t *d_Wx[3];
    em_real_t *d_Wy[3];
    em_real_t *d_Wz[3];
    em_real_t *d_S[3];
};

__global__ void kernel_scatter_vec3_degree(
    size_t n_pts, size_t deg_count, size_t deg_j,
    const em_real_t *__restrict__ sx,
    const em_real_t *__restrict__ sy,
    const em_real_t *__restrict__ sz,
    em_real_t *__restrict__ Ex,
    em_real_t *__restrict__ Ey,
    em_real_t *__restrict__ Ez) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pts) return;
    const size_t dst = idx * deg_count + deg_j;
    Ex[dst] = sx[idx];
    Ey[dst] = sy[idx];
    Ez[dst] = sz[idx];
}

__global__ void kernel_scatter_scalar_degree(
    size_t n_elem, size_t deg_count, size_t deg_j,
    const em_real_t *__restrict__ src,
    em_real_t *__restrict__ dst) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elem) return;
    dst[idx * deg_count + deg_j] = src[idx];
}

__device__ static __forceinline__ void dev_accum_lag_pair(
    em_real_t R, em_real_t s, int i, em_real_t weight,
    const em_real_t *__restrict__ Ex_pt,
    const em_real_t *__restrict__ Ey_pt,
    const em_real_t *__restrict__ Ez_pt,
    const em_real_t *__restrict__ D_q,
    const em_real_t *__restrict__ inv_k,
    const em_real_t *__restrict__ c1_k,
    const em_real_t *__restrict__ c2_k,
    em_real_t &Wa_x, em_real_t &Wa_y, em_real_t &Wa_z, em_real_t &Sa) {
    const em_real_t x = (s / EM_C0) * R;
    em_real_t wx = EM_R(0.0), wy = EM_R(0.0), wz = EM_R(0.0), sc = EM_R(0.0);

    if (x < CUDA_SMALL_X_TOL) {
        const em_real_t c = -s / (EM_R(4.0) * EM_PI * EM_C0);
        em_real_t r0 = d_exp(EM_R(-0.5) * x);
        {
            const em_real_t g1 = c * r0;
            const int j = i - 1;
            wx += g1 * Ex_pt[j];
            wy += g1 * Ey_pt[j];
            wz += g1 * Ez_pt[j];
            sc += g1 * D_q[j];
        }
        if (i >= 2) {
            em_real_t r1 = (EM_R(2.0) - x) * r0;
            const em_real_t g2 = c * (EM_R(0.5) * r1);
            const int j2 = i - 2;
            wx += g2 * Ex_pt[j2];
            wy += g2 * Ey_pt[j2];
            wz += g2 * Ez_pt[j2];
            sc += g2 * D_q[j2];
            for (int k = 3; k <= i; ++k) {
                const em_real_t r2 = (EM_R(2.0) - x * inv_k[k - 1]) * r1 - r0;
                const em_real_t gk = c * (r2 * inv_k[k]);
                const int jj = i - k;
                wx += gk * Ex_pt[jj];
                wy += gk * Ey_pt[jj];
                wz += gk * Ez_pt[jj];
                sc += gk * D_q[jj];
                r0 = r1;
                r1 = r2;
            }
        }
    } else if (x <= EM_R(4.0) * (em_real_t)i + CUDA_CUTOFF_PAD) {
        const em_real_t inv_4piR = EM_R(1.0) / (EM_R(4.0) * EM_PI * R);
        if (x <= CUDA_DIRECT_X_MAX) {
            em_real_t p0 = d_exp(EM_R(-0.5) * x);
            em_real_t p1 = (EM_R(1.0) - x) * p0;
            {
                const em_real_t g1 = (p1 - p0) * inv_4piR;
                const int j = i - 1;
                wx += g1 * Ex_pt[j];
                wy += g1 * Ey_pt[j];
                wz += g1 * Ez_pt[j];
                sc += g1 * D_q[j];
            }
            for (int k = 2; k <= i; ++k) {
                const em_real_t p2 =
                    (c1_k[k] - x * inv_k[k]) * p1 - c2_k[k] * p0;
                const em_real_t gk = (p2 - p1) * inv_4piR;
                const int jj = i - k;
                wx += gk * Ex_pt[jj];
                wy += gk * Ey_pt[jj];
                wz += gk * Ez_pt[jj];
                sc += gk * D_q[jj];
                p0 = p1;
                p1 = p2;
            }
        } else {
            em_real_t log_scale = EM_R(-0.5) * x;
            em_real_t p0 = EM_R(1.0);
            em_real_t p1 = EM_R(1.0) - x;
            em_real_t phi_prev =
                (log_scale > CUDA_LOG_UNDERFLOW) ? p0 * d_exp(log_scale) : EM_R(0.0);
            em_real_t phi_curr =
                (log_scale > CUDA_LOG_UNDERFLOW) ? p1 * d_exp(log_scale) : EM_R(0.0);
            {
                const em_real_t g1 = (phi_curr - phi_prev) * inv_4piR;
                const int j = i - 1;
                wx += g1 * Ex_pt[j];
                wy += g1 * Ey_pt[j];
                wz += g1 * Ez_pt[j];
                sc += g1 * D_q[j];
            }
            for (int k = 2; k <= i; ++k) {
                em_real_t p2 = (c1_k[k] - x * inv_k[k]) * p1 - c2_k[k] * p0;
                const em_real_t mag = d_fabs(p2);
                if (mag > CUDA_RESCALE_BIG) {
                    p1 *= CUDA_RESCALE_SMALL;
                    p2 *= CUDA_RESCALE_SMALL;
                    log_scale += CUDA_RESCALE_LOG;
                } else if (mag > EM_R(0.0) && mag < CUDA_RESCALE_SMALL) {
                    p1 *= CUDA_RESCALE_BIG;
                    p2 *= CUDA_RESCALE_BIG;
                    log_scale -= CUDA_RESCALE_LOG;
                }
                const em_real_t phi_next =
                    (log_scale > CUDA_LOG_UNDERFLOW) ? p2 * d_exp(log_scale) : EM_R(0.0);
                const em_real_t gk = (phi_next - phi_curr) * inv_4piR;
                const int jj = i - k;
                wx += gk * Ex_pt[jj];
                wy += gk * Ey_pt[jj];
                wz += gk * Ez_pt[jj];
                sc += gk * D_q[jj];
                p0 = p1;
                p1 = p2;
                phi_prev = phi_curr;
                phi_curr = phi_next;
            }
        }
    }

    Wa_x += weight * wx;
    Wa_y += weight * wy;
    Wa_z += weight * wz;
    Sa += weight * sc;
}

#define FAR_TILE_TRIS 64

__global__ void kernel_march_far(
    size_t num_tris, size_t obs_offset, size_t obs_stride, size_t n_owned_tris,
    int nq, int deg_i, size_t deg_count,
    em_real_t s, em_real_t mid_ratio,
    const em_real_t *__restrict__ pos_x,
    const em_real_t *__restrict__ pos_y,
    const em_real_t *__restrict__ pos_z,
    const em_real_t *__restrict__ aw,
    const em_real_t *__restrict__ tri_cx,
    const em_real_t *__restrict__ tri_cy,
    const em_real_t *__restrict__ tri_cz,
    const em_real_t *__restrict__ tri_h,
    const uint8_t *__restrict__ has_rwg,
    const em_real_t *__restrict__ Ex,
    const em_real_t *__restrict__ Ey,
    const em_real_t *__restrict__ Ez,
    const em_real_t *__restrict__ D,
    const em_real_t *__restrict__ inv_k,
    const em_real_t *__restrict__ c1_k,
    const em_real_t *__restrict__ c2_k,
    em_real_t *__restrict__ out_Wx,
    em_real_t *__restrict__ out_Wy,
    em_real_t *__restrict__ out_Wz,
    em_real_t *__restrict__ out_S) {
    const size_t total_owned = n_owned_tris * (size_t)nq;
    const size_t loc_obs = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t loc_p = loc_obs / (size_t)nq;
    const size_t a = loc_obs - loc_p * (size_t)nq;
    const size_t p = obs_offset + loc_p * obs_stride;
    const size_t obs_idx = p * (size_t)nq + a;
    const bool valid = (loc_obs < total_owned) && (p < num_tris) && (has_rwg[p] != 0);

    em_real_t rax = EM_R(0.0), ray = EM_R(0.0), raz = EM_R(0.0);
    em_real_t pcx = EM_R(0.0), pcy = EM_R(0.0), pcz = EM_R(0.0), ph = EM_R(0.0);
    if (valid) {
        rax = pos_x[obs_idx];
        ray = pos_y[obs_idx];
        raz = pos_z[obs_idx];
        pcx = tri_cx[p];
        pcy = tri_cy[p];
        pcz = tri_cz[p];
        ph = tri_h[p];
    }

    em_real_t Wa_x = EM_R(0.0), Wa_y = EM_R(0.0), Wa_z = EM_R(0.0), Sa = EM_R(0.0);

    __shared__ em_real_t s_cx[FAR_TILE_TRIS];
    __shared__ em_real_t s_cy[FAR_TILE_TRIS];
    __shared__ em_real_t s_cz[FAR_TILE_TRIS];
    __shared__ em_real_t s_h[FAR_TILE_TRIS];
    __shared__ uint8_t s_rwg[FAR_TILE_TRIS];

    for (size_t q0 = 0; q0 < num_tris; q0 += FAR_TILE_TRIS) {
        const size_t tile_n =
            (q0 + FAR_TILE_TRIS <= num_tris) ? FAR_TILE_TRIS : (num_tris - q0);
        if (threadIdx.x < tile_n) {
            const size_t qt = q0 + threadIdx.x;
            s_cx[threadIdx.x] = tri_cx[qt];
            s_cy[threadIdx.x] = tri_cy[qt];
            s_cz[threadIdx.x] = tri_cz[qt];
            s_h[threadIdx.x] = tri_h[qt];
            s_rwg[threadIdx.x] = has_rwg[qt];
        }
        __syncthreads();

        if (valid) {
            for (size_t t = 0; t < tile_n; ++t) {
                if (!s_rwg[t]) continue;
                const size_t q = q0 + t;
                if (p == q) continue;
                const em_real_t dcx = pcx - s_cx[t];
                const em_real_t dcy = pcy - s_cy[t];
                const em_real_t dcz = pcz - s_cz[t];
                const em_real_t dist_c = d_sqrt(dcx * dcx + dcy * dcy + dcz * dcz);
                const em_real_t hmax = d_fmax(ph, s_h[t]);
                if (dist_c < mid_ratio * hmax) continue;

                const em_real_t *Dq = D + q * deg_count;
                const size_t q_base = q * (size_t)nq;
                for (int b = 0; b < nq; ++b) {
                    const size_t qb = q_base + (size_t)b;
                    const em_real_t dx = rax - pos_x[qb];
                    const em_real_t dy = ray - pos_y[qb];
                    const em_real_t dz = raz - pos_z[qb];
                    const em_real_t R = d_sqrt(dx * dx + dy * dy + dz * dz);
                    const size_t e_off = qb * deg_count;
                    dev_accum_lag_pair(R, s, deg_i, aw[qb],
                                       Ex + e_off, Ey + e_off, Ez + e_off, Dq,
                                       inv_k, c1_k, c2_k,
                                       Wa_x, Wa_y, Wa_z, Sa);
                }
            }
        }
        __syncthreads();
    }

    if (loc_obs < total_owned && p < num_tris) {
        out_Wx[obs_idx] = Wa_x;
        out_Wy[obs_idx] = Wa_y;
        out_Wz[obs_idx] = Wa_z;
        out_S[obs_idx] = Sa;
    }
}

__global__ void kernel_march_sparse(
    size_t num_tris, size_t obs_offset, size_t obs_stride, size_t n_owned_tris,
    int nq, int deg_i, size_t deg_count, em_real_t s,
    const em_real_t *__restrict__ pos_x,
    const em_real_t *__restrict__ pos_y,
    const em_real_t *__restrict__ pos_z,
    const em_real_t *__restrict__ aw,
    const uint8_t *__restrict__ has_rwg,
    const uint32_t *__restrict__ row_ptr,
    const uint32_t *__restrict__ col_idx,
    const em_real_t *__restrict__ Ex,
    const em_real_t *__restrict__ Ey,
    const em_real_t *__restrict__ Ez,
    const em_real_t *__restrict__ D,
    const em_real_t *__restrict__ inv_k,
    const em_real_t *__restrict__ c1_k,
    const em_real_t *__restrict__ c2_k,
    em_real_t *__restrict__ out_Wx,
    em_real_t *__restrict__ out_Wy,
    em_real_t *__restrict__ out_Wz,
    em_real_t *__restrict__ out_S) {
    const size_t total_owned = n_owned_tris * (size_t)nq;
    const size_t loc_obs = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (loc_obs >= total_owned) return;

    const size_t loc_p = loc_obs / (size_t)nq;
    const size_t a = loc_obs - loc_p * (size_t)nq;
    const size_t p = obs_offset + loc_p * obs_stride;
    if (p >= num_tris) return;
    const size_t obs_idx = p * (size_t)nq + a;
    if (!has_rwg[p]) {
        out_Wx[obs_idx] = EM_R(0.0);
        out_Wy[obs_idx] = EM_R(0.0);
        out_Wz[obs_idx] = EM_R(0.0);
        out_S[obs_idx] = EM_R(0.0);
        return;
    }

    const em_real_t rax = pos_x[obs_idx];
    const em_real_t ray = pos_y[obs_idx];
    const em_real_t raz = pos_z[obs_idx];
    em_real_t Wa_x = EM_R(0.0), Wa_y = EM_R(0.0), Wa_z = EM_R(0.0), Sa = EM_R(0.0);

    const uint32_t start = row_ptr[p];
    const uint32_t end = row_ptr[p + 1];
    for (uint32_t e = start; e < end; ++e) {
        const size_t q = (size_t)col_idx[e];
        const em_real_t *Dq = D + q * deg_count;
        const size_t q_base = q * (size_t)nq;
        for (int b = 0; b < nq; ++b) {
            const size_t qb = q_base + (size_t)b;
            const em_real_t dx = rax - pos_x[qb];
            const em_real_t dy = ray - pos_y[qb];
            const em_real_t dz = raz - pos_z[qb];
            const em_real_t R = d_sqrt(dx * dx + dy * dy + dz * dz);
            const size_t e_off = qb * deg_count;
            dev_accum_lag_pair(R, s, deg_i, aw[qb],
                               Ex + e_off, Ey + e_off, Ez + e_off, Dq,
                               inv_k, c1_k, c2_k,
                               Wa_x, Wa_y, Wa_z, Sa);
        }
    }

    out_Wx[obs_idx] = Wa_x;
    out_Wy[obs_idx] = Wa_y;
    out_Wz[obs_idx] = Wa_z;
    out_S[obs_idx] = Sa;
}

extern "C" {

void em_march_cuda_destroy(em_march_cuda_t *ctx) {
    if (!ctx) return;
    for (int t = 0; t < 3; ++t) {
        if (ctx->d_pos_x[t]) cudaFree(ctx->d_pos_x[t]);
        if (ctx->d_pos_y[t]) cudaFree(ctx->d_pos_y[t]);
        if (ctx->d_pos_z[t]) cudaFree(ctx->d_pos_z[t]);
        if (ctx->d_aw[t]) cudaFree(ctx->d_aw[t]);
        if (ctx->d_Ex[t]) cudaFree(ctx->d_Ex[t]);
        if (ctx->d_Ey[t]) cudaFree(ctx->d_Ey[t]);
        if (ctx->d_Ez[t]) cudaFree(ctx->d_Ez[t]);
        if (ctx->d_stage_x[t]) cudaFree(ctx->d_stage_x[t]);
        if (ctx->d_stage_y[t]) cudaFree(ctx->d_stage_y[t]);
        if (ctx->d_stage_z[t]) cudaFree(ctx->d_stage_z[t]);
        if (ctx->d_Wx[t]) cudaFree(ctx->d_Wx[t]);
        if (ctx->d_Wy[t]) cudaFree(ctx->d_Wy[t]);
        if (ctx->d_Wz[t]) cudaFree(ctx->d_Wz[t]);
        if (ctx->d_S[t]) cudaFree(ctx->d_S[t]);
    }
    if (ctx->d_D) cudaFree(ctx->d_D);
    if (ctx->d_stage_D) cudaFree(ctx->d_stage_D);
    if (ctx->d_tri_cx) cudaFree(ctx->d_tri_cx);
    if (ctx->d_tri_cy) cudaFree(ctx->d_tri_cy);
    if (ctx->d_tri_cz) cudaFree(ctx->d_tri_cz);
    if (ctx->d_tri_h) cudaFree(ctx->d_tri_h);
    if (ctx->d_has_rwg) cudaFree(ctx->d_has_rwg);
    if (ctx->d_near_ptr) cudaFree(ctx->d_near_ptr);
    if (ctx->d_near_idx) cudaFree(ctx->d_near_idx);
    if (ctx->d_mid_ptr) cudaFree(ctx->d_mid_ptr);
    if (ctx->d_mid_idx) cudaFree(ctx->d_mid_idx);
    if (ctx->d_inv_k) cudaFree(ctx->d_inv_k);
    if (ctx->d_c1_k) cudaFree(ctx->d_c1_k);
    if (ctx->d_c2_k) cudaFree(ctx->d_c2_k);
    free(ctx);
}

#define CHECK_CU(call)                    \
    do {                                  \
        if ((call) != cudaSuccess) {      \
            em_march_cuda_destroy(ctx);   \
            return EM_ERR_SOLVER;         \
        }                                 \
    } while (0)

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
    em_march_cuda_t **out_ctx) {
    if (!out_ctx || num_tris == 0 || max_degree < 0) return EM_ERR_INVALID_ARG;
    *out_ctx = NULL;

    em_march_cuda_t *ctx = (em_march_cuda_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return EM_ERR_ALLOC;

    ctx->num_tris = num_tris;
    ctx->max_degree = max_degree;
    ctx->deg_count = (size_t)(max_degree + 1);
    ctx->obs_offset = 0;
    ctx->obs_stride = 1;
    ctx->s = s;
    ctx->mid_ratio = mid_ratio;

    for (int t = 0; t < 3; ++t) {
        ctx->n_pts[t] = n_pts[t];
        ctx->q_total[t] = num_tris * (size_t)n_pts[t];
        const size_t qb = ctx->q_total[t] * sizeof(em_real_t);
        const size_t hb = ctx->q_total[t] * ctx->deg_count * sizeof(em_real_t);

        CHECK_CU(cudaMalloc(&ctx->d_pos_x[t], qb));
        CHECK_CU(cudaMalloc(&ctx->d_pos_y[t], qb));
        CHECK_CU(cudaMalloc(&ctx->d_pos_z[t], qb));
        CHECK_CU(cudaMalloc(&ctx->d_aw[t], qb));
        CHECK_CU(cudaMemcpy(ctx->d_pos_x[t], pos_x[t], qb, cudaMemcpyHostToDevice));
        CHECK_CU(cudaMemcpy(ctx->d_pos_y[t], pos_y[t], qb, cudaMemcpyHostToDevice));
        CHECK_CU(cudaMemcpy(ctx->d_pos_z[t], pos_z[t], qb, cudaMemcpyHostToDevice));
        CHECK_CU(cudaMemcpy(ctx->d_aw[t], aw[t], qb, cudaMemcpyHostToDevice));

        CHECK_CU(cudaMalloc(&ctx->d_Ex[t], hb));
        CHECK_CU(cudaMalloc(&ctx->d_Ey[t], hb));
        CHECK_CU(cudaMalloc(&ctx->d_Ez[t], hb));
        CHECK_CU(cudaMemset(ctx->d_Ex[t], 0, hb));
        CHECK_CU(cudaMemset(ctx->d_Ey[t], 0, hb));
        CHECK_CU(cudaMemset(ctx->d_Ez[t], 0, hb));

        CHECK_CU(cudaMalloc(&ctx->d_stage_x[t], qb));
        CHECK_CU(cudaMalloc(&ctx->d_stage_y[t], qb));
        CHECK_CU(cudaMalloc(&ctx->d_stage_z[t], qb));

        CHECK_CU(cudaMalloc(&ctx->d_Wx[t], qb));
        CHECK_CU(cudaMalloc(&ctx->d_Wy[t], qb));
        CHECK_CU(cudaMalloc(&ctx->d_Wz[t], qb));
        CHECK_CU(cudaMalloc(&ctx->d_S[t], qb));
    }

    CHECK_CU(cudaMalloc(&ctx->d_D, num_tris * ctx->deg_count * sizeof(em_real_t)));
    CHECK_CU(cudaMemset(ctx->d_D, 0, num_tris * ctx->deg_count * sizeof(em_real_t)));
    CHECK_CU(cudaMalloc(&ctx->d_stage_D, num_tris * sizeof(em_real_t)));

    const size_t tb = num_tris * sizeof(em_real_t);
    CHECK_CU(cudaMalloc(&ctx->d_tri_cx, tb));
    CHECK_CU(cudaMalloc(&ctx->d_tri_cy, tb));
    CHECK_CU(cudaMalloc(&ctx->d_tri_cz, tb));
    CHECK_CU(cudaMalloc(&ctx->d_tri_h, tb));
    CHECK_CU(cudaMalloc(&ctx->d_has_rwg, num_tris * sizeof(uint8_t)));
    CHECK_CU(cudaMemcpy(ctx->d_tri_cx, tri_cx, tb, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(ctx->d_tri_cy, tri_cy, tb, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(ctx->d_tri_cz, tri_cz, tb, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(ctx->d_tri_h, tri_h, tb, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(ctx->d_has_rwg, tri_has_rwg, num_tris * sizeof(uint8_t),
                        cudaMemcpyHostToDevice));

    uint32_t *h_ptr = (uint32_t *)malloc((num_tris + 1) * sizeof(uint32_t));
    if (!h_ptr) {
        em_march_cuda_destroy(ctx);
        return EM_ERR_ALLOC;
    }
    for (size_t i = 0; i <= num_tris; ++i) h_ptr[i] = (uint32_t)near_ptr[i];
    CHECK_CU(cudaMalloc(&ctx->d_near_ptr, (num_tris + 1) * sizeof(uint32_t)));
    CHECK_CU(cudaMemcpy(ctx->d_near_ptr, h_ptr, (num_tris + 1) * sizeof(uint32_t),
                        cudaMemcpyHostToDevice));
    if (nnz_near > 0) {
        CHECK_CU(cudaMalloc(&ctx->d_near_idx, nnz_near * sizeof(uint32_t)));
        CHECK_CU(cudaMemcpy(ctx->d_near_idx, near_idx, nnz_near * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
    }

    for (size_t i = 0; i <= num_tris; ++i) h_ptr[i] = (uint32_t)mid_ptr[i];
    CHECK_CU(cudaMalloc(&ctx->d_mid_ptr, (num_tris + 1) * sizeof(uint32_t)));
    CHECK_CU(cudaMemcpy(ctx->d_mid_ptr, h_ptr, (num_tris + 1) * sizeof(uint32_t),
                        cudaMemcpyHostToDevice));
    if (nnz_mid > 0) {
        CHECK_CU(cudaMalloc(&ctx->d_mid_idx, nnz_mid * sizeof(uint32_t)));
        CHECK_CU(cudaMemcpy(ctx->d_mid_idx, mid_idx, nnz_mid * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
    }
    free(h_ptr);

    em_real_t *h_inv = (em_real_t *)malloc(ctx->deg_count * sizeof(em_real_t));
    em_real_t *h_c1 = (em_real_t *)malloc(ctx->deg_count * sizeof(em_real_t));
    em_real_t *h_c2 = (em_real_t *)malloc(ctx->deg_count * sizeof(em_real_t));
    if (!h_inv || !h_c1 || !h_c2) {
        free(h_inv); free(h_c1); free(h_c2);
        em_march_cuda_destroy(ctx);
        return EM_ERR_ALLOC;
    }
    h_inv[0] = EM_R(0.0);
    h_c1[0] = EM_R(0.0);
    h_c2[0] = EM_R(0.0);
    for (int k = 1; k <= max_degree; ++k) {
        const double dk = (double)k;
        h_inv[k] = EM_R(1.0 / dk);
        h_c1[k] = EM_R((2.0 * dk - 1.0) / dk);
        h_c2[k] = EM_R((dk - 1.0) / dk);
    }
    const size_t db = ctx->deg_count * sizeof(em_real_t);
    CHECK_CU(cudaMalloc(&ctx->d_inv_k, db));
    CHECK_CU(cudaMalloc(&ctx->d_c1_k, db));
    CHECK_CU(cudaMalloc(&ctx->d_c2_k, db));
    CHECK_CU(cudaMemcpy(ctx->d_inv_k, h_inv, db, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(ctx->d_c1_k, h_c1, db, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(ctx->d_c2_k, h_c2, db, cudaMemcpyHostToDevice));
    free(h_inv); free(h_c1); free(h_c2);

    *out_ctx = ctx;
    return EM_OK;
}

int em_march_cuda_push_degree(
    em_march_cuda_t *ctx,
    int deg_j,
    const em_real_t *const Ex_slice[3],
    const em_real_t *const Ey_slice[3],
    const em_real_t *const Ez_slice[3],
    const em_real_t *D_slice) {
    if (!ctx || deg_j < 0 || deg_j > ctx->max_degree) return EM_ERR_INVALID_ARG;
    const size_t j = (size_t)deg_j;
    const int threads = 256;
    for (int t = 0; t < 3; ++t) {
        const size_t n = ctx->q_total[t];
        const size_t qb = n * sizeof(em_real_t);
        if (cudaMemcpy(ctx->d_stage_x[t], Ex_slice[t], qb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_stage_y[t], Ey_slice[t], qb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_stage_z[t], Ez_slice[t], qb, cudaMemcpyHostToDevice) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
        const int blocks = (int)((n + (size_t)threads - 1) / (size_t)threads);
        kernel_scatter_vec3_degree<<<blocks, threads>>>(
            n, ctx->deg_count, j,
            ctx->d_stage_x[t], ctx->d_stage_y[t], ctx->d_stage_z[t],
            ctx->d_Ex[t], ctx->d_Ey[t], ctx->d_Ez[t]);
    }
    if (cudaMemcpy(ctx->d_stage_D, D_slice,
                   ctx->num_tris * sizeof(em_real_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return EM_ERR_SOLVER;
    }
    {
        const int blocks = (int)((ctx->num_tris + (size_t)threads - 1) / (size_t)threads);
        kernel_scatter_scalar_degree<<<blocks, threads>>>(
            ctx->num_tris, ctx->deg_count, j, ctx->d_stage_D, ctx->d_D);
    }
    return EM_OK;
}

void em_march_cuda_set_obs_partition(
    em_march_cuda_t *ctx,
    size_t obs_offset,
    size_t obs_stride) {
    if (!ctx) return;
    ctx->obs_offset = obs_offset;
    ctx->obs_stride = (obs_stride > 0) ? obs_stride : 1;
}

int em_march_cuda_eval_degree(
    em_march_cuda_t *ctx,
    int deg_i,
    em_real_t *out_Wx[3],
    em_real_t *out_Wy[3],
    em_real_t *out_Wz[3],
    em_real_t *out_S[3]) {
    if (!ctx || deg_i <= 0 || deg_i > ctx->max_degree) return EM_ERR_INVALID_ARG;
    const int threads = 128;
    const size_t n_owned_tris =
        (ctx->obs_offset < ctx->num_tris)
            ? ((ctx->num_tris - 1 - ctx->obs_offset) / ctx->obs_stride + 1)
            : 0;

    if (n_owned_tris > 0) {
        /* Tier 2 (far) */
        {
            const size_t owned_q = n_owned_tris * (size_t)ctx->n_pts[2];
            const int blocks = (int)((owned_q + (size_t)threads - 1) / (size_t)threads);
            kernel_march_far<<<blocks, threads>>>(
                ctx->num_tris, ctx->obs_offset, ctx->obs_stride, n_owned_tris,
                ctx->n_pts[2], deg_i, ctx->deg_count, ctx->s, ctx->mid_ratio,
                ctx->d_pos_x[2], ctx->d_pos_y[2], ctx->d_pos_z[2], ctx->d_aw[2],
                ctx->d_tri_cx, ctx->d_tri_cy, ctx->d_tri_cz, ctx->d_tri_h, ctx->d_has_rwg,
                ctx->d_Ex[2], ctx->d_Ey[2], ctx->d_Ez[2], ctx->d_D,
                ctx->d_inv_k, ctx->d_c1_k, ctx->d_c2_k,
                ctx->d_Wx[2], ctx->d_Wy[2], ctx->d_Wz[2], ctx->d_S[2]);
        }

        /* Tier 1 (mid) */
        if (ctx->d_mid_idx) {
            const size_t owned_q = n_owned_tris * (size_t)ctx->n_pts[1];
            const int blocks = (int)((owned_q + (size_t)threads - 1) / (size_t)threads);
            kernel_march_sparse<<<blocks, threads>>>(
                ctx->num_tris, ctx->obs_offset, ctx->obs_stride, n_owned_tris,
                ctx->n_pts[1], deg_i, ctx->deg_count, ctx->s,
                ctx->d_pos_x[1], ctx->d_pos_y[1], ctx->d_pos_z[1], ctx->d_aw[1],
                ctx->d_has_rwg, ctx->d_mid_ptr, ctx->d_mid_idx,
                ctx->d_Ex[1], ctx->d_Ey[1], ctx->d_Ez[1], ctx->d_D,
                ctx->d_inv_k, ctx->d_c1_k, ctx->d_c2_k,
                ctx->d_Wx[1], ctx->d_Wy[1], ctx->d_Wz[1], ctx->d_S[1]);
        } else {
            const size_t qb = ctx->q_total[1] * sizeof(em_real_t);
            cudaMemset(ctx->d_Wx[1], 0, qb);
            cudaMemset(ctx->d_Wy[1], 0, qb);
            cudaMemset(ctx->d_Wz[1], 0, qb);
            cudaMemset(ctx->d_S[1], 0, qb);
        }

        /* Tier 0 (near) */
        if (ctx->d_near_idx) {
            const size_t owned_q = n_owned_tris * (size_t)ctx->n_pts[0];
            const int blocks = (int)((owned_q + (size_t)threads - 1) / (size_t)threads);
            kernel_march_sparse<<<blocks, threads>>>(
                ctx->num_tris, ctx->obs_offset, ctx->obs_stride, n_owned_tris,
                ctx->n_pts[0], deg_i, ctx->deg_count, ctx->s,
                ctx->d_pos_x[0], ctx->d_pos_y[0], ctx->d_pos_z[0], ctx->d_aw[0],
                ctx->d_has_rwg, ctx->d_near_ptr, ctx->d_near_idx,
                ctx->d_Ex[0], ctx->d_Ey[0], ctx->d_Ez[0], ctx->d_D,
                ctx->d_inv_k, ctx->d_c1_k, ctx->d_c2_k,
                ctx->d_Wx[0], ctx->d_Wy[0], ctx->d_Wz[0], ctx->d_S[0]);
        } else {
            const size_t qb = ctx->q_total[0] * sizeof(em_real_t);
            cudaMemset(ctx->d_Wx[0], 0, qb);
            cudaMemset(ctx->d_Wy[0], 0, qb);
            cudaMemset(ctx->d_Wz[0], 0, qb);
            cudaMemset(ctx->d_S[0], 0, qb);
        }
    }

    if (cudaDeviceSynchronize() != cudaSuccess) return EM_ERR_SOLVER;

    for (int t = 0; t < 3; ++t) {
        const size_t qb = ctx->q_total[t] * sizeof(em_real_t);
        if (cudaMemcpy(out_Wx[t], ctx->d_Wx[t], qb, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_Wy[t], ctx->d_Wy[t], qb, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_Wz[t], ctx->d_Wz[t], qb, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_S[t], ctx->d_S[t], qb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
    }
    return EM_OK;
}

} /* extern "C" */

#endif /* EM_ENABLE_CUDA */
