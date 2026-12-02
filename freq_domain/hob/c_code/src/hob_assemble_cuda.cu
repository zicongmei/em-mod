#ifdef EM_ENABLE_CUDA

#include "hob_assemble_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HOB_CUDA_PAIR_BATCH   262144u
#define HOB_CUDA_BLOCK_SIZE   256
#define HOB_CUDA_MAX_SMEM     (44u * 1024u)
#define HOB_CUDA_ITEMS_CHUNK  8

#if EM_USE_FLOAT
__device__ static __forceinline__ float hob_dev_sqrt(float x) { return sqrtf(x); }
__device__ static __forceinline__ void hob_dev_sincos(float x, float *s, float *c) {
    sincosf(x, s, c);
}
#else
__device__ static __forceinline__ double hob_dev_sqrt(double x) { return sqrt(x); }
__device__ static __forceinline__ void hob_dev_sincos(double x, double *s, double *c) {
    sincos(x, s, c);
}
#endif

__device__ static __forceinline__ void hob_dev_atomic_add_real(em_real_t *addr,
                                                               em_real_t val) {
#if !EM_USE_FLOAT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)
    unsigned long long int *ull = (unsigned long long int *)addr;
    unsigned long long int old = *ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#else
    atomicAdd(addr, val);
#endif
}

typedef struct {
    int ready;
    int m_pts;
    size_t smem_bytes;
    em_real_t *d_pos_x;
    em_real_t *d_pos_y;
    em_real_t *d_pos_z;
    size_t *d_dof_off;
    em_real_t *d_Fx;
    em_real_t *d_Fy;
    em_real_t *d_Fz;
    em_real_t *d_Div;
} hob_cuda_tier_dev_t;

struct hob_cuda_asm {
    size_t N;
    size_t num_quads;
    int max_K;
    cudaStream_t stream;

    uint32_t *d_quad_dof_off;
    int32_t *d_quad_gidx;
    hob_cuda_tier_dev_t tiers[2];

    int32_t *d_row_map;
    int32_t *d_col_map;

    /* Double-buffered pair staging (pinned host + device) for true async streaming */
    uint32_t *h_pair_p[2];
    uint32_t *h_pair_q[2];
    uint32_t *d_pair_p[2];
    uint32_t *d_pair_q[2];
    cudaEvent_t pair_ev[2];
    int pair_slot;

    /* Internal target buffer when caller does not supply d_Z_ext */
    em_cplx_t *d_Z_int;
    size_t d_Z_int_cap;

    /* On-demand staging for sparse CPU triplets */
    hob_cuda_triplet_t *d_trip;
    size_t d_trip_cap;

    /* Active assembly target state */
    em_cplx_t *d_Z_cur;
    size_t cur_lld;
    size_t cur_loc_n;
    em_real_t cur_k;
    em_cplx_t cur_ca;
    em_cplx_t cur_cb;
};

/*
 * Factored off-diagonal patch-pair kernel (1 thread block = 1 (p, q) pair).
 *
 * Shared memory layout (dynamic):
 *   s_Gre[M * M]
 *   s_Gim[M * M]
 *   s_Tre[max_K * M]
 *   s_Tim[max_K * M]
 *
 * Computes A = sum_{c in {x,y,z}} (F_{c,p} G F_{c,q}^T), B = Div_p G Div_q^T,
 * dz = c_a * A + c_b * B, and scatters symmetrically via row_map / col_map.
 */
__global__ static void kernel_hob_pairs(
    const uint32_t *__restrict__ pair_p,
    const uint32_t *__restrict__ pair_q,
    size_t n_pairs,
    int M,
    int max_K,
    const uint32_t *__restrict__ quad_dof_off,
    const int32_t *__restrict__ quad_gidx,
    const em_real_t *__restrict__ pos_x,
    const em_real_t *__restrict__ pos_y,
    const em_real_t *__restrict__ pos_z,
    const size_t *__restrict__ tier_dof_off,
    const em_real_t *__restrict__ Fx,
    const em_real_t *__restrict__ Fy,
    const em_real_t *__restrict__ Fz,
    const em_real_t *__restrict__ Div,
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    em_real_t k_wave,
    em_real_t inv_4pi,
    em_cplx_t c_a,
    em_cplx_t c_b,
    size_t lld,
    em_cplx_t *__restrict__ d_Z) {
    const size_t pid = (size_t)blockIdx.x;
    if (pid >= n_pairs) return;

    const uint32_t p = pair_p[pid];
    const uint32_t q = pair_q[pid];

    const uint32_t dp0 = quad_dof_off[p];
    const int KP = (int)(quad_dof_off[p + 1] - dp0);
    const uint32_t dq0 = quad_dof_off[q];
    const int KQ = (int)(quad_dof_off[q + 1] - dq0);
    if (KP <= 0 || KQ <= 0) return;

    extern __shared__ unsigned char smem_raw[];
    em_real_t *smem = (em_real_t *)smem_raw;
    const int mm = M * M;
    const int km = max_K * M;
    em_real_t *s_Gre = smem;
    em_real_t *s_Gim = s_Gre + mm;
    em_real_t *s_Tre = s_Gim + mm;
    em_real_t *s_Tim = s_Tre + km;

    const int tid = (int)threadIdx.x;

    /* 1. Build M x M complex Green's matrix G(r_a, r_b) */
    const size_t base_p = (size_t)p * (size_t)M;
    const size_t base_q = (size_t)q * (size_t)M;
    for (int idx = tid; idx < mm; idx += HOB_CUDA_BLOCK_SIZE) {
        const int a = idx / M;
        const int bp = idx - a * M;
        const em_real_t dx = pos_x[base_p + (size_t)a] - pos_x[base_q + (size_t)bp];
        const em_real_t dy = pos_y[base_p + (size_t)a] - pos_y[base_q + (size_t)bp];
        const em_real_t dz = pos_z[base_p + (size_t)a] - pos_z[base_q + (size_t)bp];
        const em_real_t R = hob_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const em_real_t kr = k_wave * R;
        const em_real_t invR = inv_4pi / R;
        em_real_t s_kr, c_kr;
        hob_dev_sincos(kr, &s_kr, &c_kr);
        s_Gre[idx] = invR * c_kr;
        s_Gim[idx] = -invR * s_kr;
    }
    __syncthreads();

    const size_t off_p = tier_dof_off[p];
    const size_t off_q = tier_dof_off[q];
    const em_real_t *FP_arr[4] = {Fx + off_p, Fy + off_p, Fz + off_p, Div + off_p};
    const em_real_t *FQ_arr[4] = {Fx + off_q, Fy + off_q, Fz + off_q, Div + off_q};

    const int kp_m = KP * M;
    const int tot_k = KP * KQ;
    const int chunk_span = HOB_CUDA_BLOCK_SIZE * HOB_CUDA_ITEMS_CHUNK;

    for (int chunk0 = 0; chunk0 < tot_k; chunk0 += chunk_span) {
        em_real_t a_re[HOB_CUDA_ITEMS_CHUNK];
        em_real_t a_im[HOB_CUDA_ITEMS_CHUNK];
        #pragma unroll
        for (int it = 0; it < HOB_CUDA_ITEMS_CHUNK; ++it) {
            a_re[it] = EM_R(0.0);
            a_im[it] = EM_R(0.0);
        }

        for (int comp = 0; comp < 4; ++comp) {
            const em_real_t *FP = FP_arr[comp];
            const em_real_t *FQ = FQ_arr[comp];

            /* T[KP x M] = FP[KP x M] * G[M x M] */
            for (int idx = tid; idx < kp_m; idx += HOB_CUDA_BLOCK_SIZE) {
                const int im = idx / M;
                const int bp = idx - im * M;
                const em_real_t *fp_m = FP + (size_t)im * (size_t)M;
                em_real_t sr = EM_R(0.0);
                em_real_t si = EM_R(0.0);
                for (int a = 0; a < M; ++a) {
                    const em_real_t fv = fp_m[a];
                    const int gidx = a * M + bp;
                    sr += fv * s_Gre[gidx];
                    si += fv * s_Gim[gidx];
                }
                s_Tre[idx] = sr;
                s_Tim[idx] = si;
            }
            __syncthreads();

            /* C[im, in] += T[im, :] . FQ[in, :] */
            #pragma unroll
            for (int it = 0; it < HOB_CUDA_ITEMS_CHUNK; ++it) {
                const int kidx = chunk0 + it * HOB_CUDA_BLOCK_SIZE + tid;
                if (kidx >= tot_k) break;
                const int im = kidx / KQ;
                const int in = kidx - im * KQ;
                const em_real_t *tr_m = s_Tre + im * M;
                const em_real_t *ti_m = s_Tim + im * M;
                const em_real_t *fq_n = FQ + (size_t)in * (size_t)M;
                em_real_t sr = EM_R(0.0);
                em_real_t si = EM_R(0.0);
                for (int bp = 0; bp < M; ++bp) {
                    const em_real_t fv = fq_n[bp];
                    sr += tr_m[bp] * fv;
                    si += ti_m[bp] * fv;
                }
                if (comp < 3) {
                    a_re[it] += sr;
                    a_im[it] += si;
                } else {
                    /* Final component (Div): combine c_a * A + c_b * B and scatter */
                    const em_real_t dz_re =
                        (c_a.re * a_re[it] - c_a.im * a_im[it]) +
                        (c_b.re * sr - c_b.im * si);
                    const em_real_t dz_im =
                        (c_a.re * a_im[it] + c_a.im * a_re[it]) +
                        (c_b.re * si + c_b.im * sr);

                    const int gm = quad_gidx[dp0 + (uint32_t)im];
                    const int gn = quad_gidx[dq0 + (uint32_t)in];
                    if (gm == gn) {
                        const int lr = row_map[gm];
                        const int lc = col_map[gm];
                        if (lr >= 0 && lc >= 0) {
                            const size_t zidx = (size_t)lc * lld + (size_t)lr;
                            hob_dev_atomic_add_real(&d_Z[zidx].re, EM_R(2.0) * dz_re);
                            hob_dev_atomic_add_real(&d_Z[zidx].im, EM_R(2.0) * dz_im);
                        }
                    } else {
                        const int lr1 = row_map[gm];
                        const int lc1 = col_map[gn];
                        if (lr1 >= 0 && lc1 >= 0) {
                            const size_t zidx = (size_t)lc1 * lld + (size_t)lr1;
                            hob_dev_atomic_add_real(&d_Z[zidx].re, dz_re);
                            hob_dev_atomic_add_real(&d_Z[zidx].im, dz_im);
                        }
                        const int lr2 = row_map[gn];
                        const int lc2 = col_map[gm];
                        if (lr2 >= 0 && lc2 >= 0) {
                            const size_t zidx = (size_t)lc2 * lld + (size_t)lr2;
                            hob_dev_atomic_add_real(&d_Z[zidx].re, dz_re);
                            hob_dev_atomic_add_real(&d_Z[zidx].im, dz_im);
                        }
                    }
                }
            }
            if (comp < 3) __syncthreads();
        }
        if (chunk0 + chunk_span < tot_k) __syncthreads();
    }
}

__global__ static void kernel_hob_add_triplets(
    const hob_cuda_triplet_t *__restrict__ trips,
    size_t n_trips,
    em_cplx_t *__restrict__ d_Z) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n_trips) return;
    const size_t idx = trips[i].idx;
    hob_dev_atomic_add_real(&d_Z[idx].re, trips[i].val.re);
    hob_dev_atomic_add_real(&d_Z[idx].im, trips[i].val.im);
}

static void free_tier_dev(hob_cuda_tier_dev_t *td) {
    if (!td) return;
    if (td->d_pos_x) cudaFree(td->d_pos_x);
    if (td->d_pos_y) cudaFree(td->d_pos_y);
    if (td->d_pos_z) cudaFree(td->d_pos_z);
    if (td->d_dof_off) cudaFree(td->d_dof_off);
    if (td->d_Fx) cudaFree(td->d_Fx);
    if (td->d_Fy) cudaFree(td->d_Fy);
    if (td->d_Fz) cudaFree(td->d_Fz);
    if (td->d_Div) cudaFree(td->d_Div);
    memset(td, 0, sizeof(*td));
}

static int upload_tier_dev(size_t num_quads, int max_K,
                           const hob_cuda_tier_desc_t *in,
                           hob_cuda_tier_dev_t *out) {
    memset(out, 0, sizeof(*out));
    if (!in || in->m_pts <= 0) return HOB_OK;

    const int M = in->m_pts;
    const size_t smem =
        (size_t)2 * ((size_t)M * (size_t)M + (size_t)max_K * (size_t)M) *
        sizeof(em_real_t);
    if (smem > HOB_CUDA_MAX_SMEM) {
        /* Exceeds conservative 44 KiB shared-memory limit; leave on CPU */
        return HOB_OK;
    }

    const size_t n_pos = num_quads * (size_t)M;
    const size_t n_f = in->dof_off[num_quads];
    const size_t f_alloc = (n_f > 0) ? n_f : 1;

    em_real_t *h_px = (em_real_t *)malloc((n_pos > 0 ? n_pos : 1) * sizeof(em_real_t));
    em_real_t *h_py = (em_real_t *)malloc((n_pos > 0 ? n_pos : 1) * sizeof(em_real_t));
    em_real_t *h_pz = (em_real_t *)malloc((n_pos > 0 ? n_pos : 1) * sizeof(em_real_t));
    if (!h_px || !h_py || !h_pz) {
        free(h_px); free(h_py); free(h_pz);
        return HOB_ERR_ALLOC;
    }
    for (size_t i = 0; i < n_pos; ++i) {
        h_px[i] = in->pos[i].x;
        h_py[i] = in->pos[i].y;
        h_pz[i] = in->pos[i].z;
    }

    if (cudaMalloc(&out->d_pos_x, (n_pos > 0 ? n_pos : 1) * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&out->d_pos_y, (n_pos > 0 ? n_pos : 1) * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&out->d_pos_z, (n_pos > 0 ? n_pos : 1) * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&out->d_dof_off, (num_quads + 1) * sizeof(size_t)) != cudaSuccess ||
        cudaMalloc(&out->d_Fx, f_alloc * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&out->d_Fy, f_alloc * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&out->d_Fz, f_alloc * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&out->d_Div, f_alloc * sizeof(em_real_t)) != cudaSuccess) {
        free(h_px); free(h_py); free(h_pz);
        free_tier_dev(out);
        /* Non-fatal VRAM pressure: leave tier on CPU */
        return HOB_OK;
    }

    int ok = 1;
    if (n_pos > 0) {
        if (cudaMemcpy(out->d_pos_x, h_px, n_pos * sizeof(em_real_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out->d_pos_y, h_py, n_pos * sizeof(em_real_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out->d_pos_z, h_pz, n_pos * sizeof(em_real_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = 0;
        }
    }
    if (ok && cudaMemcpy(out->d_dof_off, in->dof_off, (num_quads + 1) * sizeof(size_t),
                         cudaMemcpyHostToDevice) != cudaSuccess) {
        ok = 0;
    }
    if (ok && n_f > 0) {
        if (cudaMemcpy(out->d_Fx, in->Fx, n_f * sizeof(em_real_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out->d_Fy, in->Fy, n_f * sizeof(em_real_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out->d_Fz, in->Fz, n_f * sizeof(em_real_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out->d_Div, in->Div, n_f * sizeof(em_real_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = 0;
        }
    }

    free(h_px);
    free(h_py);
    free(h_pz);

    if (!ok) {
        free_tier_dev(out);
        return HOB_ERR_SOLVER;
    }

    out->ready = 1;
    out->m_pts = M;
    out->smem_bytes = smem;
    return HOB_OK;
}

extern "C" {

size_t hob_cuda_asm_free_vram(void) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

void hob_cuda_asm_destroy(hob_cuda_asm_t *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    for (int s = 0; s < 2; ++s) {
        if (ctx->pair_ev[s]) cudaEventDestroy(ctx->pair_ev[s]);
        if (ctx->h_pair_p[s]) cudaFreeHost(ctx->h_pair_p[s]);
        if (ctx->h_pair_q[s]) cudaFreeHost(ctx->h_pair_q[s]);
        if (ctx->d_pair_p[s]) cudaFree(ctx->d_pair_p[s]);
        if (ctx->d_pair_q[s]) cudaFree(ctx->d_pair_q[s]);
    }
    if (ctx->d_trip) cudaFree(ctx->d_trip);
    if (ctx->d_Z_int) cudaFree(ctx->d_Z_int);
    if (ctx->d_row_map) cudaFree(ctx->d_row_map);
    if (ctx->d_col_map) cudaFree(ctx->d_col_map);
    for (int t = 0; t < 2; ++t) free_tier_dev(&ctx->tiers[t]);
    if (ctx->d_quad_dof_off) cudaFree(ctx->d_quad_dof_off);
    if (ctx->d_quad_gidx) cudaFree(ctx->d_quad_gidx);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

int hob_cuda_asm_create(size_t N,
                        size_t num_quads,
                        int max_K,
                        const uint32_t *quad_dof_off,
                        const int32_t *quad_gidx,
                        const hob_cuda_tier_desc_t tiers_in[2],
                        int out_tier_gpu_ok[2],
                        hob_cuda_asm_t **out_ctx) {
    if (!out_ctx || !quad_dof_off || !quad_gidx || !tiers_in || !out_tier_gpu_ok ||
        N == 0 || num_quads == 0 || max_K <= 0) {
        return HOB_ERR_INVALID_ARG;
    }
    *out_ctx = NULL;
    out_tier_gpu_ok[0] = 0;
    out_tier_gpu_ok[1] = 0;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return HOB_ERR_SOLVER;
    }

    hob_cuda_asm_t *ctx = (hob_cuda_asm_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return HOB_ERR_ALLOC;
    ctx->N = N;
    ctx->num_quads = num_quads;
    ctx->max_K = max_K;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        hob_cuda_asm_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    size_t tot_modes = (size_t)quad_dof_off[num_quads];
    size_t modes_alloc = (tot_modes > 0) ? tot_modes : 1;

    if (cudaMalloc(&ctx->d_quad_dof_off, (num_quads + 1) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_quad_gidx, modes_alloc * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_row_map, N * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_col_map, N * sizeof(int32_t)) != cudaSuccess) {
        hob_cuda_asm_destroy(ctx);
        return HOB_ERR_ALLOC;
    }

    if (cudaMemcpy(ctx->d_quad_dof_off, quad_dof_off, (num_quads + 1) * sizeof(uint32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        (tot_modes > 0 &&
         cudaMemcpy(ctx->d_quad_gidx, quad_gidx, tot_modes * sizeof(int32_t),
                    cudaMemcpyHostToDevice) != cudaSuccess)) {
        hob_cuda_asm_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    for (int s = 0; s < 2; ++s) {
        if (cudaMallocHost(&ctx->h_pair_p[s], HOB_CUDA_PAIR_BATCH * sizeof(uint32_t)) != cudaSuccess ||
            cudaMallocHost(&ctx->h_pair_q[s], HOB_CUDA_PAIR_BATCH * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_pair_p[s], HOB_CUDA_PAIR_BATCH * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_pair_q[s], HOB_CUDA_PAIR_BATCH * sizeof(uint32_t)) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx->pair_ev[s], cudaEventDisableTiming) != cudaSuccess) {
            hob_cuda_asm_destroy(ctx);
            return HOB_ERR_ALLOC;
        }
        cudaEventRecord(ctx->pair_ev[s], ctx->stream);
    }

    /* Upload far tier (1) FIRST so VRAM pressure prioritizes the O(Q^2) far tier */
    int rc = upload_tier_dev(num_quads, max_K, &tiers_in[1], &ctx->tiers[1]);
    if (rc == HOB_OK) {
        rc = upload_tier_dev(num_quads, max_K, &tiers_in[0], &ctx->tiers[0]);
    }
    if (rc != HOB_OK) {
        hob_cuda_asm_destroy(ctx);
        return rc;
    }

    out_tier_gpu_ok[0] = ctx->tiers[0].ready;
    out_tier_gpu_ok[1] = ctx->tiers[1].ready;

    if (!ctx->tiers[0].ready && !ctx->tiers[1].ready) {
        hob_cuda_asm_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    *out_ctx = ctx;
    return HOB_OK;
}

int hob_cuda_asm_begin(hob_cuda_asm_t *ctx,
                       em_cplx_t *d_Z_ext,
                       size_t lld,
                       size_t loc_n,
                       const int32_t *h_row_map,
                       const int32_t *h_col_map,
                       em_real_t k_wave,
                       em_cplx_t c_a,
                       em_cplx_t c_b) {
    if (!ctx || !h_row_map || !h_col_map) return HOB_ERR_INVALID_ARG;

    const size_t elems = lld * loc_n;
    ctx->cur_lld = lld;
    ctx->cur_loc_n = loc_n;
    ctx->cur_k = k_wave;
    ctx->cur_ca = c_a;
    ctx->cur_cb = c_b;

    if (elems == 0) {
        ctx->d_Z_cur = d_Z_ext;
        return HOB_OK;
    }

    if (d_Z_ext) {
        ctx->d_Z_cur = d_Z_ext;
    } else {
        if (elems > ctx->d_Z_int_cap) {
            if (ctx->d_Z_int) {
                cudaFree(ctx->d_Z_int);
                ctx->d_Z_int = NULL;
                ctx->d_Z_int_cap = 0;
            }
            if (cudaMalloc(&ctx->d_Z_int, elems * sizeof(em_cplx_t)) != cudaSuccess) {
                return HOB_ERR_ALLOC;
            }
            ctx->d_Z_int_cap = elems;
        }
        ctx->d_Z_cur = ctx->d_Z_int;
    }

    if (cudaMemsetAsync(ctx->d_Z_cur, 0, elems * sizeof(em_cplx_t), ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_row_map, h_row_map, ctx->N * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_col_map, h_col_map, ctx->N * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return HOB_ERR_SOLVER;
    }

    return HOB_OK;
}

int hob_cuda_asm_add_pairs(hob_cuda_asm_t *ctx,
                           int tier_idx,
                           const uint32_t *h_p,
                           const uint32_t *h_q,
                           size_t n_pairs) {
    if (!ctx || tier_idx < 0 || tier_idx > 1) return HOB_ERR_INVALID_ARG;
    if (n_pairs == 0 || ctx->cur_lld == 0 || ctx->cur_loc_n == 0) return HOB_OK;
    if (!h_p || !h_q || !ctx->tiers[tier_idx].ready) return HOB_ERR_INVALID_ARG;

    const hob_cuda_tier_dev_t *td = &ctx->tiers[tier_idx];
    const em_real_t inv_4pi = EM_R(1.0) / (EM_R(4.0) * EM_PI);

    size_t off = 0;
    while (off < n_pairs) {
        size_t cnt = n_pairs - off;
        if (cnt > HOB_CUDA_PAIR_BATCH) cnt = HOB_CUDA_PAIR_BATCH;

        int slot = ctx->pair_slot;
        ctx->pair_slot ^= 1;

        if (cudaEventSynchronize(ctx->pair_ev[slot]) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }

        memcpy(ctx->h_pair_p[slot], h_p + off, cnt * sizeof(uint32_t));
        memcpy(ctx->h_pair_q[slot], h_q + off, cnt * sizeof(uint32_t));

        if (cudaMemcpyAsync(ctx->d_pair_p[slot], ctx->h_pair_p[slot],
                            cnt * sizeof(uint32_t), cudaMemcpyHostToDevice,
                            ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_pair_q[slot], ctx->h_pair_q[slot],
                            cnt * sizeof(uint32_t), cudaMemcpyHostToDevice,
                            ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
        kernel_hob_pairs<<<(unsigned int)cnt, HOB_CUDA_BLOCK_SIZE, td->smem_bytes,
                           ctx->stream>>>(
            ctx->d_pair_p[slot], ctx->d_pair_q[slot], cnt,
            td->m_pts, ctx->max_K,
            ctx->d_quad_dof_off, ctx->d_quad_gidx,
            td->d_pos_x, td->d_pos_y, td->d_pos_z,
            td->d_dof_off, td->d_Fx, td->d_Fy, td->d_Fz, td->d_Div,
            ctx->d_row_map, ctx->d_col_map,
            ctx->cur_k, inv_4pi, ctx->cur_ca, ctx->cur_cb,
            ctx->cur_lld, ctx->d_Z_cur);

        if (cudaGetLastError() != cudaSuccess ||
            cudaEventRecord(ctx->pair_ev[slot], ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }

        off += cnt;
    }

    return HOB_OK;
}

int hob_cuda_asm_add_triplets(hob_cuda_asm_t *ctx,
                              const hob_cuda_triplet_t *h_triplets,
                              size_t n_triplets) {
    if (!ctx) return HOB_ERR_INVALID_ARG;
    if (n_triplets == 0 || ctx->cur_lld == 0 || ctx->cur_loc_n == 0) return HOB_OK;
    if (!h_triplets) return HOB_ERR_INVALID_ARG;

    const size_t chunk_cap = 262144u;
    size_t want = (n_triplets < chunk_cap) ? n_triplets : chunk_cap;
    if (want > ctx->d_trip_cap) {
        if (ctx->d_trip) {
            cudaFree(ctx->d_trip);
            ctx->d_trip = NULL;
            ctx->d_trip_cap = 0;
        }
        if (cudaMalloc(&ctx->d_trip, want * sizeof(hob_cuda_triplet_t)) != cudaSuccess) {
            return HOB_ERR_ALLOC;
        }
        ctx->d_trip_cap = want;
    }

    size_t off = 0;
    while (off < n_triplets) {
        size_t cnt = n_triplets - off;
        if (cnt > ctx->d_trip_cap) cnt = ctx->d_trip_cap;
        if (cudaMemcpyAsync(ctx->d_trip, h_triplets + off,
                            cnt * sizeof(hob_cuda_triplet_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
        unsigned int threads = 256u;
        unsigned int blocks = (unsigned int)((cnt + threads - 1u) / threads);
        kernel_hob_add_triplets<<<blocks, threads, 0, ctx->stream>>>(
            ctx->d_trip, cnt, ctx->d_Z_cur);
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
        off += cnt;
    }

    return HOB_OK;
}

int hob_cuda_asm_finish(hob_cuda_asm_t *ctx,
                        em_cplx_t *h_Z_out,
                        size_t lld,
                        size_t loc_n) {
    if (!ctx) return HOB_ERR_INVALID_ARG;
    const size_t elems = lld * loc_n;
    if (h_Z_out && elems > 0) {
        if (cudaMemcpyAsync(h_Z_out, ctx->d_Z_cur, elems * sizeof(em_cplx_t),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return HOB_ERR_SOLVER;
    }
    return HOB_OK;
}

} /* extern "C" */

#endif /* EM_ENABLE_CUDA */
