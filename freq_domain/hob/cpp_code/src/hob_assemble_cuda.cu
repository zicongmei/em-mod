#ifdef EM_ENABLE_CUDA

#include "hob_em/hob_assemble_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace hob_em {

namespace {

constexpr unsigned int kHobCudaPairBatch = 262144u;
constexpr int kHobCudaBlockSize = 256;
constexpr std::size_t kHobCudaMaxSmem = 44u * 1024u;
constexpr int kHobCudaItemsChunk = 8;

#if EM_USE_FLOAT
using CudaComplex = cuComplex;
#define HOB_CUSOLVER_GETRF_BUF cusolverDnCgetrf_bufferSize
#define HOB_CUSOLVER_GETRF     cusolverDnCgetrf
#define HOB_CUSOLVER_GETRS     cusolverDnCgetrs
#define HOB_CUBLAS_TRSM        cublasCtrsm
#define HOB_CUBLAS_GEMM        cublasCgemm
inline CudaComplex make_cuda_cplx(float re, float im) noexcept {
    return make_cuComplex(re, im);
}
__device__ static __forceinline__ float hob_dev_sqrt(float x) {
    return sqrtf(x);
}
__device__ static __forceinline__ void hob_dev_sincos(float x, float* s,
                                                      float* c) {
    sincosf(x, s, c);
}
#else
using CudaComplex = cuDoubleComplex;
#define HOB_CUSOLVER_GETRF_BUF cusolverDnZgetrf_bufferSize
#define HOB_CUSOLVER_GETRF     cusolverDnZgetrf
#define HOB_CUSOLVER_GETRS     cusolverDnZgetrs
#define HOB_CUBLAS_TRSM        cublasZtrsm
#define HOB_CUBLAS_GEMM        cublasZgemm
inline CudaComplex make_cuda_cplx(double re, double im) noexcept {
    return make_cuDoubleComplex(re, im);
}
__device__ static __forceinline__ double hob_dev_sqrt(double x) {
    return sqrt(x);
}
__device__ static __forceinline__ void hob_dev_sincos(double x, double* s,
                                                      double* c) {
    sincos(x, s, c);
}
#endif

static_assert(sizeof(CudaComplex) == sizeof(PodComplex),
              "CudaComplex and PodComplex must have identical byte size");

__device__ static __forceinline__ void hob_dev_atomic_add_real(Real* addr,
                                                               Real val) {
#if !EM_USE_FLOAT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)
    unsigned long long int* ull = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(
            ull, assumed,
            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#else
    atomicAdd(addr, val);
#endif
}

struct CudaTierDev {
    int ready = 0;
    int m_pts = 0;
    std::size_t smem_bytes = 0;
    Real* d_pos_x = nullptr;
    Real* d_pos_y = nullptr;
    Real* d_pos_z = nullptr;
    std::size_t* d_dof_off = nullptr;
    Real* d_Fx = nullptr;
    Real* d_Fy = nullptr;
    Real* d_Fz = nullptr;
    Real* d_Div = nullptr;

    void release() noexcept {
        if (d_pos_x) cudaFree(d_pos_x);
        if (d_pos_y) cudaFree(d_pos_y);
        if (d_pos_z) cudaFree(d_pos_z);
        if (d_dof_off) cudaFree(d_dof_off);
        if (d_Fx) cudaFree(d_Fx);
        if (d_Fy) cudaFree(d_Fy);
        if (d_Fz) cudaFree(d_Fz);
        if (d_Div) cudaFree(d_Div);
        *this = CudaTierDev{};
    }
};

/*
 * Factored off-diagonal patch-pair kernel (1 thread block = 1 (p, q) pair).
 *
 * Shared memory layout (dynamic):
 *   s_Gre[M * M]
 *   s_Gim[M * M]
 *   s_Tre[max_K * M]
 *   s_Tim[max_K * M]
 */
__global__ void kernel_hob_pairs(
    const std::uint32_t* __restrict__ pair_p,
    const std::uint32_t* __restrict__ pair_q,
    std::size_t n_pairs,
    int M,
    int max_K,
    const std::uint32_t* __restrict__ quad_dof_off,
    const std::int32_t* __restrict__ quad_gidx,
    const Real* __restrict__ pos_x,
    const Real* __restrict__ pos_y,
    const Real* __restrict__ pos_z,
    const std::size_t* __restrict__ tier_dof_off,
    const Real* __restrict__ Fx,
    const Real* __restrict__ Fy,
    const Real* __restrict__ Fz,
    const Real* __restrict__ Div,
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ col_map,
    Real k_wave,
    Real inv_4pi,
    PodComplex c_a,
    PodComplex c_b,
    std::size_t lld,
    PodComplex* __restrict__ d_Z) {
    const std::size_t pid = static_cast<std::size_t>(blockIdx.x);
    if (pid >= n_pairs) return;

    const std::uint32_t p = pair_p[pid];
    const std::uint32_t q = pair_q[pid];

    const std::uint32_t dp0 = quad_dof_off[p];
    const int KP = static_cast<int>(quad_dof_off[p + 1] - dp0);
    const std::uint32_t dq0 = quad_dof_off[q];
    const int KQ = static_cast<int>(quad_dof_off[q + 1] - dq0);
    if (KP <= 0 || KQ <= 0) return;

    extern __shared__ unsigned char smem_raw[];
    Real* smem = reinterpret_cast<Real*>(smem_raw);
    const int mm = M * M;
    const int km = max_K * M;
    Real* s_Gre = smem;
    Real* s_Gim = s_Gre + mm;
    Real* s_Tre = s_Gim + mm;
    Real* s_Tim = s_Tre + km;

    const int tid = static_cast<int>(threadIdx.x);

    // 1. Build M x M complex Green's matrix G(r_a, r_b)
    const std::size_t base_p =
        static_cast<std::size_t>(p) * static_cast<std::size_t>(M);
    const std::size_t base_q =
        static_cast<std::size_t>(q) * static_cast<std::size_t>(M);
    for (int idx = tid; idx < mm; idx += kHobCudaBlockSize) {
        const int a = idx / M;
        const int bp = idx - a * M;
        const Real dx =
            pos_x[base_p + static_cast<std::size_t>(a)] -
            pos_x[base_q + static_cast<std::size_t>(bp)];
        const Real dy =
            pos_y[base_p + static_cast<std::size_t>(a)] -
            pos_y[base_q + static_cast<std::size_t>(bp)];
        const Real dz =
            pos_z[base_p + static_cast<std::size_t>(a)] -
            pos_z[base_q + static_cast<std::size_t>(bp)];
        const Real R = hob_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const Real kr = k_wave * R;
        const Real invR = inv_4pi / R;
        Real s_kr = EM_R(0.0);
        Real c_kr = EM_R(0.0);
        hob_dev_sincos(kr, &s_kr, &c_kr);
        s_Gre[idx] = invR * c_kr;
        s_Gim[idx] = -invR * s_kr;
    }
    __syncthreads();

    const std::size_t off_p = tier_dof_off[p];
    const std::size_t off_q = tier_dof_off[q];
    const Real* FP_arr[4] = {Fx + off_p, Fy + off_p, Fz + off_p, Div + off_p};
    const Real* FQ_arr[4] = {Fx + off_q, Fy + off_q, Fz + off_q, Div + off_q};

    const int kp_m = KP * M;
    const int tot_k = KP * KQ;
    const int chunk_span = kHobCudaBlockSize * kHobCudaItemsChunk;

    for (int chunk0 = 0; chunk0 < tot_k; chunk0 += chunk_span) {
        Real a_re[kHobCudaItemsChunk];
        Real a_im[kHobCudaItemsChunk];
        #pragma unroll
        for (int it = 0; it < kHobCudaItemsChunk; ++it) {
            a_re[it] = EM_R(0.0);
            a_im[it] = EM_R(0.0);
        }

        for (int comp = 0; comp < 4; ++comp) {
            const Real* FP = FP_arr[comp];
            const Real* FQ = FQ_arr[comp];

            // T[KP x M] = FP[KP x M] * G[M x M]
            for (int idx = tid; idx < kp_m; idx += kHobCudaBlockSize) {
                const int im = idx / M;
                const int bp = idx - im * M;
                const Real* fp_m =
                    FP + static_cast<std::size_t>(im) * static_cast<std::size_t>(M);
                Real sr = EM_R(0.0);
                Real si = EM_R(0.0);
                for (int a = 0; a < M; ++a) {
                    const Real fv = fp_m[a];
                    const int gidx = a * M + bp;
                    sr += fv * s_Gre[gidx];
                    si += fv * s_Gim[gidx];
                }
                s_Tre[idx] = sr;
                s_Tim[idx] = si;
            }
            __syncthreads();

            // C[im, in] += T[im, :] . FQ[in, :]
            #pragma unroll
            for (int it = 0; it < kHobCudaItemsChunk; ++it) {
                const int kidx = chunk0 + it * kHobCudaBlockSize + tid;
                if (kidx >= tot_k) break;
                const int im = kidx / KQ;
                const int in = kidx - im * KQ;
                const Real* tr_m = s_Tre + im * M;
                const Real* ti_m = s_Tim + im * M;
                const Real* fq_n =
                    FQ + static_cast<std::size_t>(in) * static_cast<std::size_t>(M);
                Real sr = EM_R(0.0);
                Real si = EM_R(0.0);
                for (int bp = 0; bp < M; ++bp) {
                    const Real fv = fq_n[bp];
                    sr += tr_m[bp] * fv;
                    si += ti_m[bp] * fv;
                }
                if (comp < 3) {
                    a_re[it] += sr;
                    a_im[it] += si;
                } else {
                    const Real dz_re =
                        (c_a.re * a_re[it] - c_a.im * a_im[it]) +
                        (c_b.re * sr - c_b.im * si);
                    const Real dz_im =
                        (c_a.re * a_im[it] + c_a.im * a_re[it]) +
                        (c_b.re * si + c_b.im * sr);

                    const int gm = quad_gidx[dp0 + static_cast<std::uint32_t>(im)];
                    const int gn = quad_gidx[dq0 + static_cast<std::uint32_t>(in)];
                    if (gm == gn) {
                        const int lr = row_map[gm];
                        const int lc = col_map[gm];
                        if (lr >= 0 && lc >= 0) {
                            const std::size_t zidx =
                                static_cast<std::size_t>(lc) * lld +
                                static_cast<std::size_t>(lr);
                            hob_dev_atomic_add_real(&d_Z[zidx].re,
                                                    EM_R(2.0) * dz_re);
                            hob_dev_atomic_add_real(&d_Z[zidx].im,
                                                    EM_R(2.0) * dz_im);
                        }
                    } else {
                        const int lr1 = row_map[gm];
                        const int lc1 = col_map[gn];
                        if (lr1 >= 0 && lc1 >= 0) {
                            const std::size_t zidx =
                                static_cast<std::size_t>(lc1) * lld +
                                static_cast<std::size_t>(lr1);
                            hob_dev_atomic_add_real(&d_Z[zidx].re, dz_re);
                            hob_dev_atomic_add_real(&d_Z[zidx].im, dz_im);
                        }
                        const int lr2 = row_map[gn];
                        const int lc2 = col_map[gm];
                        if (lr2 >= 0 && lc2 >= 0) {
                            const std::size_t zidx =
                                static_cast<std::size_t>(lc2) * lld +
                                static_cast<std::size_t>(lr2);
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

__global__ void kernel_hob_add_triplets(
    const CudaTriplet* __restrict__ trips,
    std::size_t n_trips,
    PodComplex* __restrict__ d_Z) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (i >= n_trips) return;
    const std::size_t idx = trips[i].idx;
    hob_dev_atomic_add_real(&d_Z[idx].re, trips[i].val.re);
    hob_dev_atomic_add_real(&d_Z[idx].im, trips[i].val.im);
}

__global__ void kernel_single_ooc_laswp(
    PodComplex* __restrict__ A,
    std::size_t N,
    std::size_t ncols,
    std::size_t col_offset,
    std::size_t n_pivs,
    const std::int64_t* __restrict__ ipiv) {
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (col >= ncols) return;
    PodComplex* col_ptr = A + col * N;
    for (std::size_t c = 0; c < n_pivs; ++c) {
        const std::size_t r1 = col_offset + c;
        const std::size_t r2 =
            col_offset + static_cast<std::size_t>(ipiv[c] - 1);
        if (r1 != r2) {
            const PodComplex tmp = col_ptr[r1];
            col_ptr[r1] = col_ptr[r2];
            col_ptr[r2] = tmp;
        }
    }
}

int upload_tier_dev(std::size_t num_quads, int max_K,
                    const CudaTierDesc& in, CudaTierDev& out) {
    out.release();
    if (in.m_pts <= 0) return 0;

    const int M = in.m_pts;
    const std::size_t smem =
        static_cast<std::size_t>(2) *
        (static_cast<std::size_t>(M) * static_cast<std::size_t>(M) +
         static_cast<std::size_t>(max_K) * static_cast<std::size_t>(M)) *
        sizeof(Real);
    if (smem > kHobCudaMaxSmem) {
        return 0;  // Exceeds conservative 44 KiB shared-memory limit; leave on CPU
    }

    const std::size_t n_pos = num_quads * static_cast<std::size_t>(M);
    const std::size_t n_f = in.dof_off[num_quads];
    const std::size_t pos_alloc = (n_pos > 0) ? n_pos : 1;
    const std::size_t f_alloc = (n_f > 0) ? n_f : 1;

    std::vector<Real> h_px(pos_alloc);
    std::vector<Real> h_py(pos_alloc);
    std::vector<Real> h_pz(pos_alloc);
    for (std::size_t i = 0; i < n_pos; ++i) {
        h_px[i] = in.pos[i].x;
        h_py[i] = in.pos[i].y;
        h_pz[i] = in.pos[i].z;
    }

    if (cudaMalloc(&out.d_pos_x, pos_alloc * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&out.d_pos_y, pos_alloc * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&out.d_pos_z, pos_alloc * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&out.d_dof_off, (num_quads + 1) * sizeof(std::size_t)) !=
            cudaSuccess ||
        cudaMalloc(&out.d_Fx, f_alloc * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&out.d_Fy, f_alloc * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&out.d_Fz, f_alloc * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&out.d_Div, f_alloc * sizeof(Real)) != cudaSuccess) {
        (void)cudaGetLastError();
        out.release();
        return 0;  // Non-fatal VRAM pressure: leave tier on CPU
    }

    bool ok = true;
    if (n_pos > 0) {
        if (cudaMemcpy(out.d_pos_x, h_px.data(), n_pos * sizeof(Real),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_pos_y, h_py.data(), n_pos * sizeof(Real),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_pos_z, h_pz.data(), n_pos * sizeof(Real),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
        }
    }
    if (ok && cudaMemcpy(out.d_dof_off, in.dof_off,
                         (num_quads + 1) * sizeof(std::size_t),
                         cudaMemcpyHostToDevice) != cudaSuccess) {
        ok = false;
    }
    if (ok && n_f > 0) {
        if (cudaMemcpy(out.d_Fx, in.Fx, n_f * sizeof(Real),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_Fy, in.Fy, n_f * sizeof(Real),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_Fz, in.Fz, n_f * sizeof(Real),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_Div, in.Div, n_f * sizeof(Real),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
        }
    }

    if (!ok) {
        out.release();
        return -6;
    }

    out.ready = 1;
    out.m_pts = M;
    out.smem_bytes = smem;
    return 0;
}

}  // namespace

// ======================= CudaHobAssembler =======================

struct CudaHobAssembler::Impl {
    std::size_t N = 0;
    std::size_t num_quads = 0;
    int max_K = 0;
    cudaStream_t stream = nullptr;

    std::uint32_t* d_quad_dof_off = nullptr;
    std::int32_t* d_quad_gidx = nullptr;
    CudaTierDev tiers[2];

    std::int32_t* d_row_map = nullptr;
    std::int32_t* d_col_map = nullptr;

    std::uint32_t* h_pair_p[2] = {nullptr, nullptr};
    std::uint32_t* h_pair_q[2] = {nullptr, nullptr};
    std::uint32_t* d_pair_p[2] = {nullptr, nullptr};
    std::uint32_t* d_pair_q[2] = {nullptr, nullptr};
    cudaEvent_t pair_ev[2] = {nullptr, nullptr};
    int pair_slot = 0;

    PodComplex* d_Z_int = nullptr;
    std::size_t d_Z_int_cap = 0;

    CudaTriplet* d_trip = nullptr;
    std::size_t d_trip_cap = 0;

    PodComplex* d_Z_cur = nullptr;
    std::size_t cur_lld = 0;
    std::size_t cur_loc_n = 0;
    Real cur_k = EM_R(0.0);
    PodComplex cur_ca{EM_R(0.0), EM_R(0.0)};
    PodComplex cur_cb{EM_R(0.0), EM_R(0.0)};

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        for (int s = 0; s < 2; ++s) {
            if (pair_ev[s]) cudaEventDestroy(pair_ev[s]);
            if (h_pair_p[s]) cudaFreeHost(h_pair_p[s]);
            if (h_pair_q[s]) cudaFreeHost(h_pair_q[s]);
            if (d_pair_p[s]) cudaFree(d_pair_p[s]);
            if (d_pair_q[s]) cudaFree(d_pair_q[s]);
        }
        if (d_trip) cudaFree(d_trip);
        if (d_Z_int) cudaFree(d_Z_int);
        if (d_row_map) cudaFree(d_row_map);
        if (d_col_map) cudaFree(d_col_map);
        tiers[0].release();
        tiers[1].release();
        if (d_quad_dof_off) cudaFree(d_quad_dof_off);
        if (d_quad_gidx) cudaFree(d_quad_gidx);
        if (stream) cudaStreamDestroy(stream);
    }
};

CudaHobAssembler::CudaHobAssembler(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CudaHobAssembler::~CudaHobAssembler() = default;
CudaHobAssembler::CudaHobAssembler(CudaHobAssembler&&) noexcept = default;
CudaHobAssembler& CudaHobAssembler::operator=(CudaHobAssembler&&) noexcept =
    default;

std::size_t CudaHobAssembler::free_vram_bytes() noexcept {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 0;
    }
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

std::unique_ptr<CudaHobAssembler> CudaHobAssembler::create(
    std::size_t N,
    std::size_t num_quads,
    int max_K,
    const std::uint32_t* quad_dof_off,
    const std::int32_t* quad_gidx,
    const CudaTierDesc tiers_in[2],
    int out_tier_gpu_ok[2]) {
    if (!quad_dof_off || !quad_gidx || !tiers_in || !out_tier_gpu_ok ||
        N == 0 || num_quads == 0 || max_K <= 0) {
        return nullptr;
    }
    out_tier_gpu_ok[0] = 0;
    out_tier_gpu_ok[1] = 0;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return nullptr;
    }

    auto impl = std::make_unique<Impl>();
    impl->N = N;
    impl->num_quads = num_quads;
    impl->max_K = max_K;

    if (cudaStreamCreate(&impl->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }

    const std::size_t tot_modes = static_cast<std::size_t>(quad_dof_off[num_quads]);
    const std::size_t modes_alloc = (tot_modes > 0) ? tot_modes : 1;

    if (cudaMalloc(&impl->d_quad_dof_off,
                   (num_quads + 1) * sizeof(std::uint32_t)) != cudaSuccess ||
        cudaMalloc(&impl->d_quad_gidx, modes_alloc * sizeof(std::int32_t)) !=
            cudaSuccess ||
        cudaMalloc(&impl->d_row_map, N * sizeof(std::int32_t)) != cudaSuccess ||
        cudaMalloc(&impl->d_col_map, N * sizeof(std::int32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }

    if (cudaMemcpy(impl->d_quad_dof_off, quad_dof_off,
                   (num_quads + 1) * sizeof(std::uint32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        (tot_modes > 0 &&
         cudaMemcpy(impl->d_quad_gidx, quad_gidx,
                    tot_modes * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice) != cudaSuccess)) {
        (void)cudaGetLastError();
        return nullptr;
    }

    for (int s = 0; s < 2; ++s) {
        if (cudaMallocHost(&impl->h_pair_p[s],
                           kHobCudaPairBatch * sizeof(std::uint32_t)) !=
                cudaSuccess ||
            cudaMallocHost(&impl->h_pair_q[s],
                           kHobCudaPairBatch * sizeof(std::uint32_t)) !=
                cudaSuccess ||
            cudaMalloc(&impl->d_pair_p[s],
                       kHobCudaPairBatch * sizeof(std::uint32_t)) !=
                cudaSuccess ||
            cudaMalloc(&impl->d_pair_q[s],
                       kHobCudaPairBatch * sizeof(std::uint32_t)) !=
                cudaSuccess ||
            cudaEventCreateWithFlags(&impl->pair_ev[s],
                                     cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        cudaEventRecord(impl->pair_ev[s], impl->stream);
    }

    // Upload far tier (1) FIRST so VRAM pressure prioritizes the O(Q^2) far tier
    int rc = upload_tier_dev(num_quads, max_K, tiers_in[1], impl->tiers[1]);
    if (rc == 0) {
        rc = upload_tier_dev(num_quads, max_K, tiers_in[0], impl->tiers[0]);
    }
    if (rc != 0) {
        return nullptr;
    }

    out_tier_gpu_ok[0] = impl->tiers[0].ready;
    out_tier_gpu_ok[1] = impl->tiers[1].ready;

    if (!impl->tiers[0].ready && !impl->tiers[1].ready) {
        return nullptr;
    }

    return std::unique_ptr<CudaHobAssembler>(
        new CudaHobAssembler(std::move(impl)));
}

int CudaHobAssembler::begin(Complex* d_Z_ext,
                            std::size_t lld,
                            std::size_t loc_n,
                            const std::int32_t* h_row_map,
                            const std::int32_t* h_col_map,
                            Real k_wave,
                            Complex c_a,
                            Complex c_b) {
    if (!impl_ || !h_row_map || !h_col_map) return -1;

    const std::size_t elems = lld * loc_n;
    impl_->cur_lld = lld;
    impl_->cur_loc_n = loc_n;
    impl_->cur_k = k_wave;
    impl_->cur_ca = to_pod(c_a);
    impl_->cur_cb = to_pod(c_b);

    if (elems == 0) {
        impl_->d_Z_cur = as_pod_ptr(d_Z_ext);
        return 0;
    }

    if (d_Z_ext) {
        impl_->d_Z_cur = as_pod_ptr(d_Z_ext);
    } else {
        if (elems > impl_->d_Z_int_cap) {
            if (impl_->d_Z_int) {
                cudaFree(impl_->d_Z_int);
                impl_->d_Z_int = nullptr;
                impl_->d_Z_int_cap = 0;
            }
            if (cudaMalloc(&impl_->d_Z_int, elems * sizeof(PodComplex)) !=
                cudaSuccess) {
                (void)cudaGetLastError();
                return -2;
            }
            impl_->d_Z_int_cap = elems;
        }
        impl_->d_Z_cur = impl_->d_Z_int;
    }

    if (cudaMemsetAsync(impl_->d_Z_cur, 0, elems * sizeof(PodComplex),
                        impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_row_map, h_row_map,
                        impl_->N * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_col_map, h_col_map,
                        impl_->N * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        return -6;
    }

    return 0;
}

int CudaHobAssembler::add_pairs(int tier_idx,
                                const std::uint32_t* h_p,
                                const std::uint32_t* h_q,
                                std::size_t n_pairs) {
    if (!impl_ || tier_idx < 0 || tier_idx > 1) return -1;
    if (n_pairs == 0 || impl_->cur_lld == 0 || impl_->cur_loc_n == 0) return 0;
    if (!h_p || !h_q || !impl_->tiers[tier_idx].ready) return -1;

    const CudaTierDev& td = impl_->tiers[tier_idx];
    const Real inv_4pi = EM_R(1.0) / (EM_R(4.0) * kPi);

    std::size_t off = 0;
    while (off < n_pairs) {
        std::size_t cnt = n_pairs - off;
        if (cnt > kHobCudaPairBatch) cnt = kHobCudaPairBatch;

        const int slot = impl_->pair_slot;
        impl_->pair_slot ^= 1;

        if (cudaEventSynchronize(impl_->pair_ev[slot]) != cudaSuccess) {
            return -6;
        }

        std::memcpy(impl_->h_pair_p[slot], h_p + off,
                    cnt * sizeof(std::uint32_t));
        std::memcpy(impl_->h_pair_q[slot], h_q + off,
                    cnt * sizeof(std::uint32_t));

        if (cudaMemcpyAsync(impl_->d_pair_p[slot], impl_->h_pair_p[slot],
                            cnt * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream) !=
                cudaSuccess ||
            cudaMemcpyAsync(impl_->d_pair_q[slot], impl_->h_pair_q[slot],
                            cnt * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream) !=
                cudaSuccess) {
            return -6;
        }

        kernel_hob_pairs<<<static_cast<unsigned int>(cnt), kHobCudaBlockSize,
                           td.smem_bytes, impl_->stream>>>(
            impl_->d_pair_p[slot], impl_->d_pair_q[slot], cnt,
            td.m_pts, impl_->max_K,
            impl_->d_quad_dof_off, impl_->d_quad_gidx,
            td.d_pos_x, td.d_pos_y, td.d_pos_z,
            td.d_dof_off, td.d_Fx, td.d_Fy, td.d_Fz, td.d_Div,
            impl_->d_row_map, impl_->d_col_map,
            impl_->cur_k, inv_4pi, impl_->cur_ca, impl_->cur_cb,
            impl_->cur_lld, impl_->d_Z_cur);

        if (cudaGetLastError() != cudaSuccess ||
            cudaEventRecord(impl_->pair_ev[slot], impl_->stream) !=
                cudaSuccess) {
            return -6;
        }

        off += cnt;
    }

    return 0;
}

int CudaHobAssembler::add_triplets(const CudaTriplet* h_triplets,
                                   std::size_t n_triplets) {
    if (!impl_) return -1;
    if (n_triplets == 0 || impl_->cur_lld == 0 || impl_->cur_loc_n == 0) {
        return 0;
    }
    if (!h_triplets) return -1;

    constexpr std::size_t kChunkCap = 262144u;
    const std::size_t want = (n_triplets < kChunkCap) ? n_triplets : kChunkCap;
    if (want > impl_->d_trip_cap) {
        if (impl_->d_trip) {
            cudaFree(impl_->d_trip);
            impl_->d_trip = nullptr;
            impl_->d_trip_cap = 0;
        }
        if (cudaMalloc(&impl_->d_trip, want * sizeof(CudaTriplet)) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return -2;
        }
        impl_->d_trip_cap = want;
    }

    std::size_t off = 0;
    while (off < n_triplets) {
        std::size_t cnt = n_triplets - off;
        if (cnt > impl_->d_trip_cap) cnt = impl_->d_trip_cap;
        if (cudaMemcpyAsync(impl_->d_trip, h_triplets + off,
                            cnt * sizeof(CudaTriplet),
                            cudaMemcpyHostToDevice, impl_->stream) !=
            cudaSuccess) {
            return -6;
        }
        constexpr unsigned int threads = 256u;
        const unsigned int blocks =
            static_cast<unsigned int>((cnt + threads - 1u) / threads);
        kernel_hob_add_triplets<<<blocks, threads, 0, impl_->stream>>>(
            impl_->d_trip, cnt, impl_->d_Z_cur);
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
            return -6;
        }
        off += cnt;
    }

    return 0;
}

int CudaHobAssembler::finish(Complex* h_Z_out, std::size_t lld,
                             std::size_t loc_n) {
    if (!impl_) return -1;
    const std::size_t elems = lld * loc_n;
    if (h_Z_out && elems > 0) {
        if (cudaMemcpyAsync(as_pod_ptr(h_Z_out), impl_->d_Z_cur,
                            elems * sizeof(PodComplex), cudaMemcpyDeviceToHost,
                            impl_->stream) != cudaSuccess) {
            return -6;
        }
    }
    if (cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }
    return 0;
}

// ======================= CudaDenseSolver (single-GPU) =======================

struct CudaDenseSolver::Impl {
    std::size_t N = 0;
    cudaStream_t stream = nullptr;
    cusolverDnHandle_t handle = nullptr;
    PodComplex* d_Z = nullptr;
    PodComplex* d_b = nullptr;
    int* d_ipiv = nullptr;
    int* d_info = nullptr;
    CudaComplex* d_work = nullptr;
    int lwork = 0;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_work) cudaFree(d_work);
        if (d_info) cudaFree(d_info);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_b) cudaFree(d_b);
        if (d_Z) cudaFree(d_Z);
        if (handle) cusolverDnDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
    }
};

CudaDenseSolver::CudaDenseSolver(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CudaDenseSolver::~CudaDenseSolver() = default;
CudaDenseSolver::CudaDenseSolver(CudaDenseSolver&&) noexcept = default;
CudaDenseSolver& CudaDenseSolver::operator=(CudaDenseSolver&&) noexcept =
    default;

std::unique_ptr<CudaDenseSolver> CudaDenseSolver::create(std::size_t N,
                                                         bool verbose) {
    if (N == 0 || N > static_cast<std::size_t>(INT_MAX)) return nullptr;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return nullptr;
    }

    auto impl = std::make_unique<Impl>();
    impl->N = N;
    const int n = static_cast<int>(N);

    if (cudaStreamCreate(&impl->stream) != cudaSuccess ||
        cusolverDnCreate(&impl->handle) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(impl->handle, impl->stream) !=
            CUSOLVER_STATUS_SUCCESS) {
        (void)cudaGetLastError();
        return nullptr;
    }

    const std::size_t z_bytes = N * N * sizeof(PodComplex);
    if (cudaMalloc(&impl->d_Z, z_bytes) != cudaSuccess ||
        cudaMalloc(&impl->d_b, N * sizeof(PodComplex)) != cudaSuccess ||
        cudaMalloc(&impl->d_ipiv, N * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&impl->d_info, sizeof(int)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }

    if (HOB_CUSOLVER_GETRF_BUF(impl->handle, n, n,
                               reinterpret_cast<CudaComplex*>(impl->d_Z), n,
                               &impl->lwork) != CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }
    const std::size_t ws_elems =
        (impl->lwork > 0) ? static_cast<std::size_t>(impl->lwork) : 1;
    if (cudaMalloc(&impl->d_work, ws_elems * sizeof(CudaComplex)) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }

    if (verbose) {
        std::size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        const std::size_t used_vram = total_vram - free_vram;
        const double used_pct =
            (total_vram > 0)
                ? (100.0 * static_cast<double>(used_vram) /
                   static_cast<double>(total_vram))
                : 0.0;
        std::printf(
            "[em-hob-cuda] single-GPU cuSOLVER: N=%zu (Z=%.1f MiB, "
            "work=%.1f MiB), vram_used=%.1f/%.1f MiB (%.1f%%)\n",
            N, static_cast<double>(z_bytes) / (1024.0 * 1024.0),
            static_cast<double>(ws_elems * sizeof(CudaComplex)) /
                (1024.0 * 1024.0),
            static_cast<double>(used_vram) / (1024.0 * 1024.0),
            static_cast<double>(total_vram) / (1024.0 * 1024.0), used_pct);
        std::fflush(stdout);
    }

    return std::unique_ptr<CudaDenseSolver>(
        new CudaDenseSolver(std::move(impl)));
}

Complex* CudaDenseSolver::device_z() noexcept {
    return impl_ ? reinterpret_cast<Complex*>(impl_->d_Z) : nullptr;
}

int CudaDenseSolver::solve_device(const Complex* h_V, Complex* h_I) {
    if (!impl_ || !h_V || !h_I) return -1;
    const std::size_t N = impl_->N;
    const int n = static_cast<int>(N);

    if (cudaMemcpyAsync(impl_->d_b, as_pod_ptr(h_V), N * sizeof(PodComplex),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream) !=
            cudaSuccess) {
        return -6;
    }

    cusolverStatus_t st = HOB_CUSOLVER_GETRF(
        impl_->handle, n, n, reinterpret_cast<CudaComplex*>(impl_->d_Z), n,
        impl_->d_work, impl_->d_ipiv, impl_->d_info);
    if (st != CUSOLVER_STATUS_SUCCESS ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }
    int h_info = 0;
    if (cudaMemcpy(&h_info, impl_->d_info, sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        h_info != 0) {
        std::fprintf(stderr,
                     "[em-hob-cuda] Error: cusolverDnGetrf failed (info=%d)\n",
                     h_info);
        return -6;
    }

    if (cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream) !=
        cudaSuccess) {
        return -6;
    }
    st = HOB_CUSOLVER_GETRS(
        impl_->handle, CUBLAS_OP_N, n, 1,
        reinterpret_cast<const CudaComplex*>(impl_->d_Z), n, impl_->d_ipiv,
        reinterpret_cast<CudaComplex*>(impl_->d_b), n, impl_->d_info);
    if (st != CUSOLVER_STATUS_SUCCESS ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }
    if (cudaMemcpy(&h_info, impl_->d_info, sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        h_info != 0) {
        std::fprintf(stderr,
                     "[em-hob-cuda] Error: cusolverDnGetrs failed (info=%d)\n",
                     h_info);
        return -6;
    }

    if (cudaMemcpy(as_pod_ptr(h_I), impl_->d_b, N * sizeof(PodComplex),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -6;
    }
    return 0;
}

int CudaDenseSolver::solve_host(const Complex* h_Z, const Complex* h_V,
                                Complex* h_I) {
    if (!impl_ || !h_Z || !h_V || !h_I) return -1;
    if (cudaMemcpyAsync(impl_->d_Z, as_pod_ptr(h_Z),
                        impl_->N * impl_->N * sizeof(PodComplex),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        return -6;
    }
    return solve_device(h_V, h_I);
}

// ======================= CudaOocSlabEngine (single-GPU) =======================

struct CudaOocSlabEngine::Impl {
    std::size_t N = 0;
    std::size_t max_slab_cols = 0;
    std::size_t nb = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas_handle = nullptr;
    cusolverDnHandle_t cusolver_handle = nullptr;

    PodComplex* d_slab = nullptr;
    PodComplex* d_panel = nullptr;
    int* d_ipiv_int = nullptr;
    std::int64_t* d_ipiv64 = nullptr;
    int* d_info = nullptr;
    CudaComplex* d_work = nullptr;
    int lwork_cap = 0;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_work) cudaFree(d_work);
        if (d_info) cudaFree(d_info);
        if (d_ipiv64) cudaFree(d_ipiv64);
        if (d_ipiv_int) cudaFree(d_ipiv_int);
        if (d_panel) cudaFree(d_panel);
        if (d_slab) cudaFree(d_slab);
        if (cusolver_handle) cusolverDnDestroy(cusolver_handle);
        if (cublas_handle) cublasDestroy(cublas_handle);
        if (stream) cudaStreamDestroy(stream);
    }
};

CudaOocSlabEngine::CudaOocSlabEngine(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CudaOocSlabEngine::~CudaOocSlabEngine() = default;
CudaOocSlabEngine::CudaOocSlabEngine(CudaOocSlabEngine&&) noexcept = default;
CudaOocSlabEngine& CudaOocSlabEngine::operator=(CudaOocSlabEngine&&) noexcept =
    default;

std::unique_ptr<CudaOocSlabEngine> CudaOocSlabEngine::create(
    std::size_t N, std::size_t max_slab_cols, std::size_t nb, bool verbose) {
    if (N == 0 || max_slab_cols == 0 || nb == 0 ||
        N > static_cast<std::size_t>(INT_MAX)) {
        return nullptr;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return nullptr;
    }

    auto impl = std::make_unique<Impl>();
    impl->N = N;
    impl->max_slab_cols = max_slab_cols;
    impl->nb = nb;

    if (cudaStreamCreate(&impl->stream) != cudaSuccess ||
        cublasCreate(&impl->cublas_handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(impl->cublas_handle, impl->stream) !=
            CUBLAS_STATUS_SUCCESS ||
        cusolverDnCreate(&impl->cusolver_handle) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(impl->cusolver_handle, impl->stream) !=
            CUSOLVER_STATUS_SUCCESS) {
        (void)cudaGetLastError();
        return nullptr;
    }

    const std::size_t slab_bytes = N * max_slab_cols * sizeof(PodComplex);
    const std::size_t panel_bytes = N * nb * sizeof(PodComplex);
    if (cudaMalloc(&impl->d_slab, slab_bytes) != cudaSuccess ||
        cudaMalloc(&impl->d_panel, panel_bytes) != cudaSuccess ||
        cudaMalloc(&impl->d_ipiv_int, max_slab_cols * sizeof(int)) !=
            cudaSuccess ||
        cudaMalloc(&impl->d_ipiv64, max_slab_cols * sizeof(std::int64_t)) !=
            cudaSuccess ||
        cudaMalloc(&impl->d_info, sizeof(int)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }

    int lwork = 0;
    if (HOB_CUSOLVER_GETRF_BUF(
            impl->cusolver_handle, static_cast<int>(N),
            static_cast<int>(max_slab_cols),
            reinterpret_cast<CudaComplex*>(impl->d_slab), static_cast<int>(N),
            &lwork) != CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }
    const std::size_t ws_elems =
        (lwork > 0) ? static_cast<std::size_t>(lwork) : 1;
    if (cudaMalloc(&impl->d_work, ws_elems * sizeof(CudaComplex)) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    impl->lwork_cap = static_cast<int>(ws_elems);

    if (verbose) {
        std::size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        const std::size_t used_vram = total_vram - free_vram;
        const double used_pct =
            (total_vram > 0)
                ? (100.0 * static_cast<double>(used_vram) /
                   static_cast<double>(total_vram))
                : 0.0;
        std::printf(
            "[em-hob-ooc-cuda] single-GPU OOC: nb=%zu, slab_max=%zux%zu "
            "(d_slab=%.1f MiB, d_panel=%.1f MiB, work=%.1f MiB), "
            "vram_used=%.1f/%.1f MiB (%.1f%%)\n",
            nb, N, max_slab_cols,
            static_cast<double>(slab_bytes) / (1024.0 * 1024.0),
            static_cast<double>(panel_bytes) / (1024.0 * 1024.0),
            static_cast<double>(ws_elems * sizeof(CudaComplex)) /
                (1024.0 * 1024.0),
            static_cast<double>(used_vram) / (1024.0 * 1024.0),
            static_cast<double>(total_vram) / (1024.0 * 1024.0), used_pct);
        std::fflush(stdout);
    }

    return std::unique_ptr<CudaOocSlabEngine>(
        new CudaOocSlabEngine(std::move(impl)));
}

Complex* CudaOocSlabEngine::device_slab() noexcept {
    return impl_ ? reinterpret_cast<Complex*>(impl_->d_slab) : nullptr;
}

int CudaOocSlabEngine::upload_slab(const Complex* h_slab,
                                   std::size_t slab_cols) {
    if (!impl_ || !h_slab) return -1;
    if (slab_cols == 0) return 0;
    if (cudaMemcpyAsync(impl_->d_slab, as_pod_ptr(h_slab),
                        impl_->N * slab_cols * sizeof(PodComplex),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }
    return 0;
}

int CudaOocSlabEngine::apply_pivots(std::size_t slab_cols,
                                    std::size_t col_offset,
                                    std::size_t n_pivs,
                                    const std::int64_t* h_ipiv_1based) {
    if (!impl_ || !h_ipiv_1based) return -1;
    if (slab_cols == 0 || n_pivs == 0) return 0;
    if (cudaMemcpyAsync(impl_->d_ipiv64, h_ipiv_1based,
                        n_pivs * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                        impl_->stream) != cudaSuccess) {
        return -6;
    }
    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((slab_cols + static_cast<std::size_t>(threads) - 1) /
                         static_cast<std::size_t>(threads));
    kernel_single_ooc_laswp<<<blocks, threads, 0, impl_->stream>>>(
        impl_->d_slab, impl_->N, slab_cols, col_offset, n_pivs,
        impl_->d_ipiv64);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -6;
}

int CudaOocSlabEngine::update_panel(std::size_t slab_cols,
                                    std::size_t g_col0,
                                    std::size_t w,
                                    const Complex* h_panel) {
    if (!impl_ || !h_panel || w == 0 || g_col0 + w > impl_->N) return -1;
    if (slab_cols == 0) return 0;
    const std::size_t rows = impl_->N - g_col0;

    if (cudaMemcpyAsync(impl_->d_panel, as_pod_ptr(h_panel),
                        rows * w * sizeof(PodComplex), cudaMemcpyHostToDevice,
                        impl_->stream) != cudaSuccess ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }

    const CudaComplex one = make_cuda_cplx(EM_R(1.0), EM_R(0.0));
    const CudaComplex neg_one = make_cuda_cplx(EM_R(-1.0), EM_R(0.0));

    cublasStatus_t cst = HOB_CUBLAS_TRSM(
        impl_->cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
        CUBLAS_OP_N, CUBLAS_DIAG_UNIT, static_cast<int>(w),
        static_cast<int>(slab_cols), &one,
        reinterpret_cast<const CudaComplex*>(impl_->d_panel),
        static_cast<int>(rows),
        reinterpret_cast<CudaComplex*>(impl_->d_slab + g_col0),
        static_cast<int>(impl_->N));
    if (cst != CUBLAS_STATUS_SUCCESS) return -6;

    const std::size_t rem_rows = rows - w;
    if (rem_rows > 0) {
        cst = HOB_CUBLAS_GEMM(
            impl_->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
            static_cast<int>(rem_rows), static_cast<int>(slab_cols),
            static_cast<int>(w), &neg_one,
            reinterpret_cast<const CudaComplex*>(impl_->d_panel + w),
            static_cast<int>(rows),
            reinterpret_cast<const CudaComplex*>(impl_->d_slab + g_col0),
            static_cast<int>(impl_->N), &one,
            reinterpret_cast<CudaComplex*>(impl_->d_slab + g_col0 + w),
            static_cast<int>(impl_->N));
        if (cst != CUBLAS_STATUS_SUCCESS) return -6;
    }
    return 0;
}

int CudaOocSlabEngine::factor_panel(std::size_t col_offset,
                                    std::size_t slab_cols,
                                    std::int64_t* h_ipiv_out) {
    if (!impl_ || !h_ipiv_out || col_offset + slab_cols > impl_->N) return -1;
    const std::size_t M_k = impl_->N - col_offset;

    int lwork = 0;
    cusolverStatus_t st = HOB_CUSOLVER_GETRF_BUF(
        impl_->cusolver_handle, static_cast<int>(M_k),
        static_cast<int>(slab_cols),
        reinterpret_cast<CudaComplex*>(impl_->d_slab + col_offset),
        static_cast<int>(impl_->N), &lwork);
    if (st != CUSOLVER_STATUS_SUCCESS) return -6;

    if (lwork > impl_->lwork_cap) {
        if (impl_->d_work) {
            cudaFree(impl_->d_work);
            impl_->d_work = nullptr;
            impl_->lwork_cap = 0;
        }
        if (cudaMalloc(&impl_->d_work,
                       static_cast<std::size_t>(lwork) * sizeof(CudaComplex)) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return -2;
        }
        impl_->lwork_cap = lwork;
    }

    if (cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream) !=
        cudaSuccess) {
        return -6;
    }
    st = HOB_CUSOLVER_GETRF(
        impl_->cusolver_handle, static_cast<int>(M_k),
        static_cast<int>(slab_cols),
        reinterpret_cast<CudaComplex*>(impl_->d_slab + col_offset),
        static_cast<int>(impl_->N), impl_->d_work, impl_->d_ipiv_int,
        impl_->d_info);
    if (st != CUSOLVER_STATUS_SUCCESS ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }

    int h_info = 0;
    if (cudaMemcpy(&h_info, impl_->d_info, sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        h_info != 0) {
        std::fprintf(stderr,
                     "[em-hob-ooc-cuda] Error: cusolverDnGetrf(M=%zu, B=%zu) "
                     "failed (info=%d)\n",
                     M_k, slab_cols, h_info);
        return -6;
    }

    std::vector<int> h_ipiv_i(slab_cols);
    if (cudaMemcpy(h_ipiv_i.data(), impl_->d_ipiv_int,
                   slab_cols * sizeof(int), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        return -6;
    }
    for (std::size_t c = 0; c < slab_cols; ++c) {
        h_ipiv_out[c] = static_cast<std::int64_t>(h_ipiv_i[c]);
    }
    return 0;
}

int CudaOocSlabEngine::download_slab(Complex* h_slab, std::size_t slab_cols) {
    if (!impl_ || !h_slab) return -1;
    if (slab_cols == 0) return 0;
    if (cudaMemcpyAsync(as_pod_ptr(h_slab), impl_->d_slab,
                        impl_->N * slab_cols * sizeof(PodComplex),
                        cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }
    return 0;
}

}  // namespace hob_em

#endif  // EM_ENABLE_CUDA
