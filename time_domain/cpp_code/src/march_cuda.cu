#include "mod_em/march_cuda.hpp"

#ifdef LINALG_HAVE_CUDA

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace mod_em {

namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

#if LINALG_USE_FLOAT
constexpr float kCudaDirectXMax = 140.0f;
constexpr float kCudaLogUnderflow = -85.0f;
constexpr float kCudaRescaleBig = 1e25f;
constexpr float kCudaRescaleSmall = 1e-25f;
constexpr float kCudaRescaleLog = 57.56462732485114f;
constexpr float kCudaCutoffPad = 60.0f;
constexpr float kCudaSmallXTol = 1e-2f;
constexpr float kCudaC0 = 299792458.0f;
constexpr float kCudaPi = 3.14159265358979323846f;
__device__ static __forceinline__ float d_exp(float x) { return expf(x); }
__device__ static __forceinline__ float d_sqrt(float x) { return sqrtf(x); }
__device__ static __forceinline__ float d_fabs(float x) { return fabsf(x); }
__device__ static __forceinline__ float d_fmax(float a, float b) { return fmaxf(a, b); }
#else
constexpr double kCudaDirectXMax = 1200.0;
constexpr double kCudaLogUnderflow = -745.0;
constexpr double kCudaRescaleBig = 1e150;
constexpr double kCudaRescaleSmall = 1e-150;
constexpr double kCudaRescaleLog = 345.38776394910684;
constexpr double kCudaCutoffPad = 140.0;
constexpr double kCudaSmallXTol = 1e-5;
constexpr double kCudaC0 = 299792458.0;
constexpr double kCudaPi = 3.14159265358979323846;
__device__ static __forceinline__ double d_exp(double x) { return exp(x); }
__device__ static __forceinline__ double d_sqrt(double x) { return sqrt(x); }
__device__ static __forceinline__ double d_fabs(double x) { return fabs(x); }
__device__ static __forceinline__ double d_fmax(double a, double b) { return fmax(a, b); }
#endif

__global__ void kernel_scatter_vec3_degree(
    std::size_t n_pts, std::size_t deg_count, std::size_t deg_j,
    const Real* __restrict__ sx,
    const Real* __restrict__ sy,
    const Real* __restrict__ sz,
    Real* __restrict__ Ex,
    Real* __restrict__ Ey,
    Real* __restrict__ Ez) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_pts) return;
    const std::size_t dst = idx * deg_count + deg_j;
    Ex[dst] = sx[idx];
    Ey[dst] = sy[idx];
    Ez[dst] = sz[idx];
}

__global__ void kernel_scatter_scalar_degree(
    std::size_t n_elem, std::size_t deg_count, std::size_t deg_j,
    const Real* __restrict__ src,
    Real* __restrict__ dst) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elem) return;
    dst[idx * deg_count + deg_j] = src[idx];
}

__device__ static __forceinline__ void dev_accum_lag_pair(
    Real R, Real s, int i, Real weight,
    const Real* __restrict__ Ex_pt,
    const Real* __restrict__ Ey_pt,
    const Real* __restrict__ Ez_pt,
    const Real* __restrict__ D_q,
    const Real* __restrict__ inv_k,
    const Real* __restrict__ c1_k,
    const Real* __restrict__ c2_k,
    Real& Wa_x, Real& Wa_y, Real& Wa_z, Real& Sa) {
    const Real x = (s / kCudaC0) * R;
    Real wx = Real{0}, wy = Real{0}, wz = Real{0}, sc = Real{0};

    if (x < kCudaSmallXTol) {
        const Real c = -s / (Real{4} * kCudaPi * kCudaC0);
        Real r0 = d_exp(Real{-0.5} * x);
        {
            const Real g1 = c * r0;
            const int j = i - 1;
            wx += g1 * Ex_pt[j];
            wy += g1 * Ey_pt[j];
            wz += g1 * Ez_pt[j];
            sc += g1 * D_q[j];
        }
        if (i >= 2) {
            Real r1 = (Real{2} - x) * r0;
            const Real g2 = c * (Real{0.5} * r1);
            const int j2 = i - 2;
            wx += g2 * Ex_pt[j2];
            wy += g2 * Ey_pt[j2];
            wz += g2 * Ez_pt[j2];
            sc += g2 * D_q[j2];
            for (int k = 3; k <= i; ++k) {
                const Real r2 = (Real{2} - x * inv_k[k - 1]) * r1 - r0;
                const Real gk = c * (r2 * inv_k[k]);
                const int jj = i - k;
                wx += gk * Ex_pt[jj];
                wy += gk * Ey_pt[jj];
                wz += gk * Ez_pt[jj];
                sc += gk * D_q[jj];
                r0 = r1;
                r1 = r2;
            }
        }
    } else if (x <= Real{4} * static_cast<Real>(i) + kCudaCutoffPad) {
        const Real inv_4piR = Real{1} / (Real{4} * kCudaPi * R);
        if (x <= kCudaDirectXMax) {
            Real p0 = d_exp(Real{-0.5} * x);
            Real p1 = (Real{1} - x) * p0;
            {
                const Real g1 = (p1 - p0) * inv_4piR;
                const int j = i - 1;
                wx += g1 * Ex_pt[j];
                wy += g1 * Ey_pt[j];
                wz += g1 * Ez_pt[j];
                sc += g1 * D_q[j];
            }
            for (int k = 2; k <= i; ++k) {
                const Real p2 = (c1_k[k] - x * inv_k[k]) * p1 - c2_k[k] * p0;
                const Real gk = (p2 - p1) * inv_4piR;
                const int jj = i - k;
                wx += gk * Ex_pt[jj];
                wy += gk * Ey_pt[jj];
                wz += gk * Ez_pt[jj];
                sc += gk * D_q[jj];
                p0 = p1;
                p1 = p2;
            }
        } else {
            Real log_scale = Real{-0.5} * x;
            Real p0 = Real{1};
            Real p1 = Real{1} - x;
            Real phi_prev = (log_scale > kCudaLogUnderflow) ? p0 * d_exp(log_scale) : Real{0};
            Real phi_curr = (log_scale > kCudaLogUnderflow) ? p1 * d_exp(log_scale) : Real{0};
            {
                const Real g1 = (phi_curr - phi_prev) * inv_4piR;
                const int j = i - 1;
                wx += g1 * Ex_pt[j];
                wy += g1 * Ey_pt[j];
                wz += g1 * Ez_pt[j];
                sc += g1 * D_q[j];
            }
            for (int k = 2; k <= i; ++k) {
                Real p2 = (c1_k[k] - x * inv_k[k]) * p1 - c2_k[k] * p0;
                const Real mag = d_fabs(p2);
                if (mag > kCudaRescaleBig) {
                    p1 *= kCudaRescaleSmall;
                    p2 *= kCudaRescaleSmall;
                    log_scale += kCudaRescaleLog;
                } else if (mag > Real{0} && mag < kCudaRescaleSmall) {
                    p1 *= kCudaRescaleBig;
                    p2 *= kCudaRescaleBig;
                    log_scale -= kCudaRescaleLog;
                }
                const Real phi_next =
                    (log_scale > kCudaLogUnderflow) ? p2 * d_exp(log_scale) : Real{0};
                const Real gk = (phi_next - phi_curr) * inv_4piR;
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

constexpr std::size_t kFarTileTris = 64;

__global__ void kernel_march_far(
    std::size_t num_tris, std::size_t obs_offset, std::size_t obs_stride, std::size_t n_owned_tris,
    int nq, int deg_i, std::size_t deg_count,
    Real s, Real far_ratio,
    const Real* __restrict__ pos_x,
    const Real* __restrict__ pos_y,
    const Real* __restrict__ pos_z,
    const Real* __restrict__ aw,
    const Real* __restrict__ tri_cx,
    const Real* __restrict__ tri_cy,
    const Real* __restrict__ tri_cz,
    const Real* __restrict__ tri_h,
    const std::uint8_t* __restrict__ has_rwg,
    const Real* __restrict__ Ex,
    const Real* __restrict__ Ey,
    const Real* __restrict__ Ez,
    const Real* __restrict__ D,
    const Real* __restrict__ inv_k,
    const Real* __restrict__ c1_k,
    const Real* __restrict__ c2_k,
    Real* __restrict__ out_Wx,
    Real* __restrict__ out_Wy,
    Real* __restrict__ out_Wz,
    Real* __restrict__ out_S) {
    const std::size_t total_owned = n_owned_tris * static_cast<std::size_t>(nq);
    const std::size_t loc_obs = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t loc_p = loc_obs / static_cast<std::size_t>(nq);
    const std::size_t a = loc_obs - loc_p * static_cast<std::size_t>(nq);
    const std::size_t p = obs_offset + loc_p * obs_stride;
    const std::size_t obs_idx = p * static_cast<std::size_t>(nq) + a;
    const bool valid = (loc_obs < total_owned) && (p < num_tris) && (has_rwg[p] != 0);

    Real rax = Real{0}, ray = Real{0}, raz = Real{0};
    Real pcx = Real{0}, pcy = Real{0}, pcz = Real{0}, ph = Real{0};
    if (valid) {
        rax = pos_x[obs_idx];
        ray = pos_y[obs_idx];
        raz = pos_z[obs_idx];
        pcx = tri_cx[p];
        pcy = tri_cy[p];
        pcz = tri_cz[p];
        ph = tri_h[p];
    }

    Real Wa_x = Real{0}, Wa_y = Real{0}, Wa_z = Real{0}, Sa = Real{0};

    __shared__ Real s_cx[kFarTileTris];
    __shared__ Real s_cy[kFarTileTris];
    __shared__ Real s_cz[kFarTileTris];
    __shared__ Real s_h[kFarTileTris];
    __shared__ std::uint8_t s_rwg[kFarTileTris];

    for (std::size_t q0 = 0; q0 < num_tris; q0 += kFarTileTris) {
        const std::size_t tile_n =
            (q0 + kFarTileTris <= num_tris) ? kFarTileTris : (num_tris - q0);
        if (threadIdx.x < tile_n) {
            const std::size_t qt = q0 + threadIdx.x;
            s_cx[threadIdx.x] = tri_cx[qt];
            s_cy[threadIdx.x] = tri_cy[qt];
            s_cz[threadIdx.x] = tri_cz[qt];
            s_h[threadIdx.x] = tri_h[qt];
            s_rwg[threadIdx.x] = has_rwg[qt];
        }
        __syncthreads();

        if (valid) {
            for (std::size_t t = 0; t < tile_n; ++t) {
                if (!s_rwg[t]) continue;
                const std::size_t q = q0 + t;
                if (p == q) continue;
                const Real dcx = pcx - s_cx[t];
                const Real dcy = pcy - s_cy[t];
                const Real dcz = pcz - s_cz[t];
                const Real dist_c = d_sqrt(dcx * dcx + dcy * dcy + dcz * dcz);
                const Real hmax = d_fmax(ph, s_h[t]);
                if (dist_c < far_ratio * hmax) continue;

                const Real* Dq = D + q * deg_count;
                const std::size_t q_base = q * static_cast<std::size_t>(nq);
                for (int b = 0; b < nq; ++b) {
                    const std::size_t qb = q_base + static_cast<std::size_t>(b);
                    const Real dx = rax - pos_x[qb];
                    const Real dy = ray - pos_y[qb];
                    const Real dz = raz - pos_z[qb];
                    const Real R = d_sqrt(dx * dx + dy * dy + dz * dz);
                    const std::size_t e_off = qb * deg_count;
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
    std::size_t num_tris, std::size_t obs_offset, std::size_t obs_stride, std::size_t n_owned_tris,
    int nq, int deg_i, std::size_t deg_count, Real s,
    const Real* __restrict__ pos_x,
    const Real* __restrict__ pos_y,
    const Real* __restrict__ pos_z,
    const Real* __restrict__ aw,
    const std::uint8_t* __restrict__ has_rwg,
    const std::uint32_t* __restrict__ row_ptr,
    const std::uint32_t* __restrict__ col_idx,
    const Real* __restrict__ Ex,
    const Real* __restrict__ Ey,
    const Real* __restrict__ Ez,
    const Real* __restrict__ D,
    const Real* __restrict__ inv_k,
    const Real* __restrict__ c1_k,
    const Real* __restrict__ c2_k,
    Real* __restrict__ out_Wx,
    Real* __restrict__ out_Wy,
    Real* __restrict__ out_Wz,
    Real* __restrict__ out_S) {
    const std::size_t total_owned = n_owned_tris * static_cast<std::size_t>(nq);
    const std::size_t loc_obs = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (loc_obs >= total_owned) return;

    const std::size_t loc_p = loc_obs / static_cast<std::size_t>(nq);
    const std::size_t a = loc_obs - loc_p * static_cast<std::size_t>(nq);
    const std::size_t p = obs_offset + loc_p * obs_stride;
    if (p >= num_tris) return;
    const std::size_t obs_idx = p * static_cast<std::size_t>(nq) + a;
    if (!has_rwg[p]) {
        out_Wx[obs_idx] = Real{0};
        out_Wy[obs_idx] = Real{0};
        out_Wz[obs_idx] = Real{0};
        out_S[obs_idx] = Real{0};
        return;
    }

    const Real rax = pos_x[obs_idx];
    const Real ray = pos_y[obs_idx];
    const Real raz = pos_z[obs_idx];
    Real Wa_x = Real{0}, Wa_y = Real{0}, Wa_z = Real{0}, Sa = Real{0};

    const std::uint32_t start = row_ptr[p];
    const std::uint32_t end = row_ptr[p + 1];
    for (std::uint32_t e = start; e < end; ++e) {
        const std::size_t q = static_cast<std::size_t>(col_idx[e]);
        const Real* Dq = D + q * deg_count;
        const std::size_t q_base = q * static_cast<std::size_t>(nq);
        for (int b = 0; b < nq; ++b) {
            const std::size_t qb = q_base + static_cast<std::size_t>(b);
            const Real dx = rax - pos_x[qb];
            const Real dy = ray - pos_y[qb];
            const Real dz = raz - pos_z[qb];
            const Real R = d_sqrt(dx * dx + dy * dy + dz * dz);
            const std::size_t e_off = qb * deg_count;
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

}  // namespace

struct CudaTriangleMarcher::Impl {
    std::size_t num_tris = 0;
    std::size_t max_degree = 0;
    std::size_t deg_count = 0;
    std::size_t obs_offset = 0;
    std::size_t obs_stride = 1;
    std::array<int, 3> n_pts = {0, 0, 0};
    std::array<std::size_t, 3> q_total = {0, 0, 0};
    Real scale_s = Real{0};
    Real far_ratio = Real{5};

    std::array<Real*, 3> d_pos_x = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_pos_y = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_pos_z = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_aw = {nullptr, nullptr, nullptr};

    Real* d_tri_cx = nullptr;
    Real* d_tri_cy = nullptr;
    Real* d_tri_cz = nullptr;
    Real* d_tri_h = nullptr;
    std::uint8_t* d_has_rwg = nullptr;

    std::uint32_t* d_near_ptr = nullptr;
    std::uint32_t* d_near_idx = nullptr;
    std::uint32_t* d_mid_ptr = nullptr;
    std::uint32_t* d_mid_idx = nullptr;

    Real* d_inv_k = nullptr;
    Real* d_c1_k = nullptr;
    Real* d_c2_k = nullptr;

    std::array<Real*, 3> d_Ex = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_Ey = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_Ez = {nullptr, nullptr, nullptr};
    Real* d_D = nullptr;

    std::array<Real*, 3> d_stage_x = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_stage_y = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_stage_z = {nullptr, nullptr, nullptr};
    Real* d_stage_D = nullptr;

    std::array<Real*, 3> d_Wx = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_Wy = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_Wz = {nullptr, nullptr, nullptr};
    std::array<Real*, 3> d_S = {nullptr, nullptr, nullptr};

    ~Impl() {
        for (int t = 0; t < 3; ++t) {
            if (d_pos_x[t]) cudaFree(d_pos_x[t]);
            if (d_pos_y[t]) cudaFree(d_pos_y[t]);
            if (d_pos_z[t]) cudaFree(d_pos_z[t]);
            if (d_aw[t]) cudaFree(d_aw[t]);
            if (d_Ex[t]) cudaFree(d_Ex[t]);
            if (d_Ey[t]) cudaFree(d_Ey[t]);
            if (d_Ez[t]) cudaFree(d_Ez[t]);
            if (d_stage_x[t]) cudaFree(d_stage_x[t]);
            if (d_stage_y[t]) cudaFree(d_stage_y[t]);
            if (d_stage_z[t]) cudaFree(d_stage_z[t]);
            if (d_Wx[t]) cudaFree(d_Wx[t]);
            if (d_Wy[t]) cudaFree(d_Wy[t]);
            if (d_Wz[t]) cudaFree(d_Wz[t]);
            if (d_S[t]) cudaFree(d_S[t]);
        }
        if (d_D) cudaFree(d_D);
        if (d_stage_D) cudaFree(d_stage_D);
        if (d_tri_cx) cudaFree(d_tri_cx);
        if (d_tri_cy) cudaFree(d_tri_cy);
        if (d_tri_cz) cudaFree(d_tri_cz);
        if (d_tri_h) cudaFree(d_tri_h);
        if (d_has_rwg) cudaFree(d_has_rwg);
        if (d_near_ptr) cudaFree(d_near_ptr);
        if (d_near_idx) cudaFree(d_near_idx);
        if (d_mid_ptr) cudaFree(d_mid_ptr);
        if (d_mid_idx) cudaFree(d_mid_idx);
        if (d_inv_k) cudaFree(d_inv_k);
        if (d_c1_k) cudaFree(d_c1_k);
        if (d_c2_k) cudaFree(d_c2_k);
    }
};

CudaTriangleMarcher::CudaTriangleMarcher(const InitData& init)
    : impl_(std::make_unique<Impl>()) {
    if (init.num_tris == 0) {
        throw std::invalid_argument("CudaTriangleMarcher requires num_tris > 0");
    }
    impl_->num_tris = init.num_tris;
    impl_->max_degree = init.max_degree;
    impl_->deg_count = init.max_degree + 1;
    impl_->scale_s = init.scale_s;
    impl_->far_ratio = init.far_ratio;

    for (int t = 0; t < 3; ++t) {
        impl_->n_pts[t] = init.n_pts[t];
        impl_->q_total[t] = init.num_tris * static_cast<std::size_t>(init.n_pts[t]);
        const std::size_t qb = impl_->q_total[t] * sizeof(Real);
        const std::size_t hb = impl_->q_total[t] * impl_->deg_count * sizeof(Real);

        check_cuda(cudaMalloc(&impl_->d_pos_x[t], qb), "cudaMalloc d_pos_x");
        check_cuda(cudaMalloc(&impl_->d_pos_y[t], qb), "cudaMalloc d_pos_y");
        check_cuda(cudaMalloc(&impl_->d_pos_z[t], qb), "cudaMalloc d_pos_z");
        check_cuda(cudaMalloc(&impl_->d_aw[t], qb), "cudaMalloc d_aw");
        check_cuda(cudaMemcpy(impl_->d_pos_x[t], init.pos_x[t], qb, cudaMemcpyHostToDevice),
                   "cudaMemcpy d_pos_x");
        check_cuda(cudaMemcpy(impl_->d_pos_y[t], init.pos_y[t], qb, cudaMemcpyHostToDevice),
                   "cudaMemcpy d_pos_y");
        check_cuda(cudaMemcpy(impl_->d_pos_z[t], init.pos_z[t], qb, cudaMemcpyHostToDevice),
                   "cudaMemcpy d_pos_z");
        check_cuda(cudaMemcpy(impl_->d_aw[t], init.aw[t], qb, cudaMemcpyHostToDevice),
                   "cudaMemcpy d_aw");

        check_cuda(cudaMalloc(&impl_->d_Ex[t], hb), "cudaMalloc d_Ex");
        check_cuda(cudaMalloc(&impl_->d_Ey[t], hb), "cudaMalloc d_Ey");
        check_cuda(cudaMalloc(&impl_->d_Ez[t], hb), "cudaMalloc d_Ez");
        check_cuda(cudaMemset(impl_->d_Ex[t], 0, hb), "cudaMemset d_Ex");
        check_cuda(cudaMemset(impl_->d_Ey[t], 0, hb), "cudaMemset d_Ey");
        check_cuda(cudaMemset(impl_->d_Ez[t], 0, hb), "cudaMemset d_Ez");

        check_cuda(cudaMalloc(&impl_->d_stage_x[t], qb), "cudaMalloc d_stage_x");
        check_cuda(cudaMalloc(&impl_->d_stage_y[t], qb), "cudaMalloc d_stage_y");
        check_cuda(cudaMalloc(&impl_->d_stage_z[t], qb), "cudaMalloc d_stage_z");

        check_cuda(cudaMalloc(&impl_->d_Wx[t], qb), "cudaMalloc d_Wx");
        check_cuda(cudaMalloc(&impl_->d_Wy[t], qb), "cudaMalloc d_Wy");
        check_cuda(cudaMalloc(&impl_->d_Wz[t], qb), "cudaMalloc d_Wz");
        check_cuda(cudaMalloc(&impl_->d_S[t], qb), "cudaMalloc d_S");
    }

    const std::size_t db_d = init.num_tris * impl_->deg_count * sizeof(Real);
    check_cuda(cudaMalloc(&impl_->d_D, db_d), "cudaMalloc d_D");
    check_cuda(cudaMemset(impl_->d_D, 0, db_d), "cudaMemset d_D");
    check_cuda(cudaMalloc(&impl_->d_stage_D, init.num_tris * sizeof(Real)), "cudaMalloc d_stage_D");

    const std::size_t tb = init.num_tris * sizeof(Real);
    check_cuda(cudaMalloc(&impl_->d_tri_cx, tb), "cudaMalloc d_tri_cx");
    check_cuda(cudaMalloc(&impl_->d_tri_cy, tb), "cudaMalloc d_tri_cy");
    check_cuda(cudaMalloc(&impl_->d_tri_cz, tb), "cudaMalloc d_tri_cz");
    check_cuda(cudaMalloc(&impl_->d_tri_h, tb), "cudaMalloc d_tri_h");
    check_cuda(cudaMalloc(&impl_->d_has_rwg, init.num_tris * sizeof(std::uint8_t)),
               "cudaMalloc d_has_rwg");
    check_cuda(cudaMemcpy(impl_->d_tri_cx, init.tri_cx, tb, cudaMemcpyHostToDevice),
               "cudaMemcpy d_tri_cx");
    check_cuda(cudaMemcpy(impl_->d_tri_cy, init.tri_cy, tb, cudaMemcpyHostToDevice),
               "cudaMemcpy d_tri_cy");
    check_cuda(cudaMemcpy(impl_->d_tri_cz, init.tri_cz, tb, cudaMemcpyHostToDevice),
               "cudaMemcpy d_tri_cz");
    check_cuda(cudaMemcpy(impl_->d_tri_h, init.tri_h, tb, cudaMemcpyHostToDevice),
               "cudaMemcpy d_tri_h");
    check_cuda(cudaMemcpy(impl_->d_has_rwg, init.tri_has_rwg,
                          init.num_tris * sizeof(std::uint8_t), cudaMemcpyHostToDevice),
               "cudaMemcpy d_has_rwg");

    const std::size_t pb = (init.num_tris + 1) * sizeof(std::uint32_t);
    check_cuda(cudaMalloc(&impl_->d_near_ptr, pb), "cudaMalloc d_near_ptr");
    check_cuda(cudaMemcpy(impl_->d_near_ptr, init.near_ptr, pb, cudaMemcpyHostToDevice),
               "cudaMemcpy d_near_ptr");
    if (init.nnz_near > 0) {
        check_cuda(cudaMalloc(&impl_->d_near_idx, init.nnz_near * sizeof(std::uint32_t)),
                   "cudaMalloc d_near_idx");
        check_cuda(cudaMemcpy(impl_->d_near_idx, init.near_idx,
                              init.nnz_near * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
                   "cudaMemcpy d_near_idx");
    }

    check_cuda(cudaMalloc(&impl_->d_mid_ptr, pb), "cudaMalloc d_mid_ptr");
    check_cuda(cudaMemcpy(impl_->d_mid_ptr, init.mid_ptr, pb, cudaMemcpyHostToDevice),
               "cudaMemcpy d_mid_ptr");
    if (init.nnz_mid > 0) {
        check_cuda(cudaMalloc(&impl_->d_mid_idx, init.nnz_mid * sizeof(std::uint32_t)),
                   "cudaMalloc d_mid_idx");
        check_cuda(cudaMemcpy(impl_->d_mid_idx, init.mid_idx,
                              init.nnz_mid * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
                   "cudaMemcpy d_mid_idx");
    }

    std::vector<Real> h_inv(impl_->deg_count, Real{0});
    std::vector<Real> h_c1(impl_->deg_count, Real{0});
    std::vector<Real> h_c2(impl_->deg_count, Real{0});
    for (std::size_t k = 1; k <= init.max_degree; ++k) {
        const double dk = static_cast<double>(k);
        h_inv[k] = static_cast<Real>(1.0 / dk);
        h_c1[k] = static_cast<Real>((2.0 * dk - 1.0) / dk);
        h_c2[k] = static_cast<Real>((dk - 1.0) / dk);
    }
    const std::size_t rec_b = impl_->deg_count * sizeof(Real);
    check_cuda(cudaMalloc(&impl_->d_inv_k, rec_b), "cudaMalloc d_inv_k");
    check_cuda(cudaMalloc(&impl_->d_c1_k, rec_b), "cudaMalloc d_c1_k");
    check_cuda(cudaMalloc(&impl_->d_c2_k, rec_b), "cudaMalloc d_c2_k");
    check_cuda(cudaMemcpy(impl_->d_inv_k, h_inv.data(), rec_b, cudaMemcpyHostToDevice),
               "cudaMemcpy d_inv_k");
    check_cuda(cudaMemcpy(impl_->d_c1_k, h_c1.data(), rec_b, cudaMemcpyHostToDevice),
               "cudaMemcpy d_c1_k");
    check_cuda(cudaMemcpy(impl_->d_c2_k, h_c2.data(), rec_b, cudaMemcpyHostToDevice),
               "cudaMemcpy d_c2_k");
}

CudaTriangleMarcher::~CudaTriangleMarcher() = default;

void CudaTriangleMarcher::set_obs_partition(std::size_t obs_offset,
                                            std::size_t obs_stride) noexcept {
    impl_->obs_offset = obs_offset;
    impl_->obs_stride = (obs_stride > 0) ? obs_stride : 1;
}

void CudaTriangleMarcher::push_degree(std::size_t deg_j,
                                      const std::array<const Real*, 3>& ex_slice,
                                      const std::array<const Real*, 3>& ey_slice,
                                      const std::array<const Real*, 3>& ez_slice,
                                      const Real* d_slice) {
    const int threads = 256;
    for (int t = 0; t < 3; ++t) {
        const std::size_t n = impl_->q_total[t];
        const std::size_t qb = n * sizeof(Real);
        check_cuda(cudaMemcpy(impl_->d_stage_x[t], ex_slice[t], qb, cudaMemcpyHostToDevice),
                   "push_degree Ex H2D");
        check_cuda(cudaMemcpy(impl_->d_stage_y[t], ey_slice[t], qb, cudaMemcpyHostToDevice),
                   "push_degree Ey H2D");
        check_cuda(cudaMemcpy(impl_->d_stage_z[t], ez_slice[t], qb, cudaMemcpyHostToDevice),
                   "push_degree Ez H2D");
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        kernel_scatter_vec3_degree<<<blocks, threads>>>(
            n, impl_->deg_count, deg_j,
            impl_->d_stage_x[t], impl_->d_stage_y[t], impl_->d_stage_z[t],
            impl_->d_Ex[t], impl_->d_Ey[t], impl_->d_Ez[t]);
    }
    check_cuda(cudaMemcpy(impl_->d_stage_D, d_slice, impl_->num_tris * sizeof(Real),
                          cudaMemcpyHostToDevice),
               "push_degree D H2D");
    const int blocks = static_cast<int>((impl_->num_tris + threads - 1) / threads);
    kernel_scatter_scalar_degree<<<blocks, threads>>>(
        impl_->num_tris, impl_->deg_count, deg_j, impl_->d_stage_D, impl_->d_D);
}

void CudaTriangleMarcher::eval_degree(std::size_t deg_i,
                                      const std::array<Real*, 3>& out_wx,
                                      const std::array<Real*, 3>& out_wy,
                                      const std::array<Real*, 3>& out_wz,
                                      const std::array<Real*, 3>& out_s) const {
    const int threads = 128;
    const int i = static_cast<int>(deg_i);
    const std::size_t n_owned_tris =
        (impl_->obs_offset < impl_->num_tris)
            ? ((impl_->num_tris - 1 - impl_->obs_offset) / impl_->obs_stride + 1)
            : 0;

    if (n_owned_tris > 0) {
        // Tier 2 (far)
        {
            const std::size_t owned_q = n_owned_tris * static_cast<std::size_t>(impl_->n_pts[2]);
            const int blocks = static_cast<int>((owned_q + threads - 1) / threads);
            kernel_march_far<<<blocks, threads>>>(
                impl_->num_tris, impl_->obs_offset, impl_->obs_stride, n_owned_tris,
                impl_->n_pts[2], i, impl_->deg_count,
                impl_->scale_s, impl_->far_ratio,
                impl_->d_pos_x[2], impl_->d_pos_y[2], impl_->d_pos_z[2], impl_->d_aw[2],
                impl_->d_tri_cx, impl_->d_tri_cy, impl_->d_tri_cz, impl_->d_tri_h, impl_->d_has_rwg,
                impl_->d_Ex[2], impl_->d_Ey[2], impl_->d_Ez[2], impl_->d_D,
                impl_->d_inv_k, impl_->d_c1_k, impl_->d_c2_k,
                impl_->d_Wx[2], impl_->d_Wy[2], impl_->d_Wz[2], impl_->d_S[2]);
        }

        // Tier 1 (mid)
        if (impl_->d_mid_idx) {
            const std::size_t owned_q = n_owned_tris * static_cast<std::size_t>(impl_->n_pts[1]);
            const int blocks = static_cast<int>((owned_q + threads - 1) / threads);
            kernel_march_sparse<<<blocks, threads>>>(
                impl_->num_tris, impl_->obs_offset, impl_->obs_stride, n_owned_tris,
                impl_->n_pts[1], i, impl_->deg_count, impl_->scale_s,
                impl_->d_pos_x[1], impl_->d_pos_y[1], impl_->d_pos_z[1], impl_->d_aw[1],
                impl_->d_has_rwg, impl_->d_mid_ptr, impl_->d_mid_idx,
                impl_->d_Ex[1], impl_->d_Ey[1], impl_->d_Ez[1], impl_->d_D,
                impl_->d_inv_k, impl_->d_c1_k, impl_->d_c2_k,
                impl_->d_Wx[1], impl_->d_Wy[1], impl_->d_Wz[1], impl_->d_S[1]);
        } else {
            const std::size_t qb = impl_->q_total[1] * sizeof(Real);
            check_cuda(cudaMemset(impl_->d_Wx[1], 0, qb), "memset Wx mid");
            check_cuda(cudaMemset(impl_->d_Wy[1], 0, qb), "memset Wy mid");
            check_cuda(cudaMemset(impl_->d_Wz[1], 0, qb), "memset Wz mid");
            check_cuda(cudaMemset(impl_->d_S[1], 0, qb), "memset S mid");
        }

        // Tier 0 (near)
        if (impl_->d_near_idx) {
            const std::size_t owned_q = n_owned_tris * static_cast<std::size_t>(impl_->n_pts[0]);
            const int blocks = static_cast<int>((owned_q + threads - 1) / threads);
            kernel_march_sparse<<<blocks, threads>>>(
                impl_->num_tris, impl_->obs_offset, impl_->obs_stride, n_owned_tris,
                impl_->n_pts[0], i, impl_->deg_count, impl_->scale_s,
                impl_->d_pos_x[0], impl_->d_pos_y[0], impl_->d_pos_z[0], impl_->d_aw[0],
                impl_->d_has_rwg, impl_->d_near_ptr, impl_->d_near_idx,
                impl_->d_Ex[0], impl_->d_Ey[0], impl_->d_Ez[0], impl_->d_D,
                impl_->d_inv_k, impl_->d_c1_k, impl_->d_c2_k,
                impl_->d_Wx[0], impl_->d_Wy[0], impl_->d_Wz[0], impl_->d_S[0]);
        } else {
            const std::size_t qb = impl_->q_total[0] * sizeof(Real);
            check_cuda(cudaMemset(impl_->d_Wx[0], 0, qb), "memset Wx near");
            check_cuda(cudaMemset(impl_->d_Wy[0], 0, qb), "memset Wy near");
            check_cuda(cudaMemset(impl_->d_Wz[0], 0, qb), "memset Wz near");
            check_cuda(cudaMemset(impl_->d_S[0], 0, qb), "memset S near");
        }
    }

    check_cuda(cudaDeviceSynchronize(), "march kernel sync");

    if (n_owned_tris > 0) {
        for (int t = 0; t < 3; ++t) {
            const std::size_t qb = impl_->q_total[t] * sizeof(Real);
            check_cuda(cudaMemcpy(out_wx[t], impl_->d_Wx[t], qb, cudaMemcpyDeviceToHost),
                       "eval_degree Wx D2H");
            check_cuda(cudaMemcpy(out_wy[t], impl_->d_Wy[t], qb, cudaMemcpyDeviceToHost),
                       "eval_degree Wy D2H");
            check_cuda(cudaMemcpy(out_wz[t], impl_->d_Wz[t], qb, cudaMemcpyDeviceToHost),
                       "eval_degree Wz D2H");
            check_cuda(cudaMemcpy(out_s[t], impl_->d_S[t], qb, cudaMemcpyDeviceToHost),
                       "eval_degree S D2H");
        }
    }
}

}  // namespace mod_em

#endif  // LINALG_HAVE_CUDA
