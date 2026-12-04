#ifdef EM_ENABLE_CUDA

#include "fd_em/fd_assemble_cuda.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace fd_em {

namespace {

constexpr int kMaxTriBases = 4;
constexpr int kAsmTile = 16;
constexpr int kMaxFarQ = 7;

template <typename T>
bool upload_to_device(T*& dptr, const T* hptr, std::size_t count) {
    const std::size_t bytes = count * sizeof(T);
    return cudaMalloc(&dptr, bytes) == cudaSuccess &&
           cudaMemcpy(dptr, hptr, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

}  // namespace

#if EM_USE_FLOAT
__device__ static __forceinline__ float fd_dev_sqrt(float x) { return sqrtf(x); }
__device__ static __forceinline__ void fd_dev_sincos(float x, float* s, float* c) {
    sincosf(x, s, c);
}
__device__ static __forceinline__ float fd_dev_sin(float x) { return sinf(x); }
__device__ static __forceinline__ float fd_dev_log(float x) { return logf(x); }
__device__ static __forceinline__ float fd_dev_fabs(float x) { return fabsf(x); }
__device__ static __forceinline__ float fd_dev_atan2(float y, float x) {
    return atan2f(y, x);
}
__device__ static __forceinline__ float fd_dev_fmax(float a, float b) {
    return fmaxf(a, b);
}
#else
__device__ static __forceinline__ double fd_dev_sqrt(double x) { return sqrt(x); }
__device__ static __forceinline__ void fd_dev_sincos(double x, double* s, double* c) {
    sincos(x, s, c);
}
__device__ static __forceinline__ double fd_dev_sin(double x) { return sin(x); }
__device__ static __forceinline__ double fd_dev_log(double x) { return log(x); }
__device__ static __forceinline__ double fd_dev_fabs(double x) { return fabs(x); }
__device__ static __forceinline__ double fd_dev_atan2(double y, double x) {
    return atan2(y, x);
}
__device__ static __forceinline__ double fd_dev_fmax(double a, double b) {
    return fmax(a, b);
}
#endif

__device__ static __forceinline__ void fd_dev_atomic_add(Real* addr, Real val) {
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

__device__ static __forceinline__ void fd_dev_add_z(
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ col_map,
    std::size_t lld,
    CplxPod* __restrict__ d_Z,
    int m, int n, Real dz_re, Real dz_im) {
    const int lr = row_map[m];
    const int lc = col_map[n];
    if (lr >= 0 && lc >= 0) {
        const std::size_t idx =
            static_cast<std::size_t>(lc) * lld + static_cast<std::size_t>(lr);
        fd_dev_atomic_add(&d_Z[idx].re, dz_re);
        fd_dev_atomic_add(&d_Z[idx].im, dz_im);
    }
}

__device__ static __forceinline__ void fd_dev_scatter_sym(
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ col_map,
    std::size_t lld,
    CplxPod* __restrict__ d_Z,
    int m, int n, Real dz_re, Real dz_im) {
    fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
    if (m != n) {
        fd_dev_add_z(row_map, col_map, lld, d_Z, n, m, dz_re, dz_im);
    }
}

__device__ static __forceinline__ void fd_dev_scatter_pair_both(
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ col_map,
    std::size_t lld,
    CplxPod* __restrict__ d_Z,
    int m, int n, Real dz_re, Real dz_im) {
    if (m == n) {
        fd_dev_add_z(row_map, col_map, lld, d_Z, m, m,
                     EM_R(2.0) * dz_re, EM_R(2.0) * dz_im);
    } else {
        fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
        fd_dev_add_z(row_map, col_map, lld, d_Z, n, m, dz_re, dz_im);
    }
}

__device__ static __forceinline__ void fd_dev_green_smooth(
    Real R, Real k, Real* out_re, Real* out_im) {
    const Real kr = k * R;
    if (kr < EM_R(1e-4)) {
        const Real k2 = k * k;
        *out_re = EM_R(-0.5) * k2 * R;
        *out_im = -k + (EM_R(1.0) / EM_R(6.0)) * k2 * k * R * R;
        return;
    }
    const Real s_half = fd_dev_sin(EM_R(0.5) * kr);
    *out_re = (EM_R(-2.0) * s_half * s_half) / R;
    *out_im = -fd_dev_sin(kr) / R;
}

__device__ static __forceinline__ Real fd_dev_safe_log_ratio(
    Real R0_sq, Real lm, Real lp, Real Rm, Real Rp) {
    if (lm >= EM_R(0.0)) return fd_dev_log((Rp + lp) / (Rm + lm));
    if (lp <= EM_R(0.0)) return fd_dev_log((Rm - lm) / (Rp - lp));
    return fd_dev_log(((Rp + lp) * (Rm - lm)) / R0_sq);
}

__device__ static void fd_dev_wilton_tri(
    Real rx, Real ry, Real rz,
    Real v0x, Real v0y, Real v0z,
    Real v1x, Real v1y, Real v1z,
    Real v2x, Real v2y, Real v2z,
    Real nx, Real ny, Real nz,
    Real* out_Ib,
    Real* out_Iax, Real* out_Iay, Real* out_Iaz) {
    const Real e01x = v1x - v0x, e01y = v1y - v0y, e01z = v1z - v0z;
    const Real e02x = v2x - v0x, e02y = v2y - v0y, e02z = v2z - v0z;
    const Real crx = e01y * e02z - e01z * e02y;
    const Real cry = e01z * e02x - e01x * e02z;
    const Real crz = e01x * e02y - e01y * e02x;
    if (crx * nx + cry * ny + crz * nz < EM_R(0.0)) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    const Real vx[3] = {v0x, v1x, v2x};
    const Real vy[3] = {v0y, v1y, v2y};
    const Real vz[3] = {v0z, v1z, v2z};

    const Real d = (rx - v0x) * nx + (ry - v0y) * ny + (rz - v0z) * nz;
    const Real ad = fd_dev_fabs(d);
    const Real rpx = rx - nx * d;
    const Real rpy = ry - ny * d;
    const Real rpz = rz - nz * d;

    Real Ib = EM_R(0.0);
    Real iax = EM_R(0.0), iay = EM_R(0.0), iaz = EM_R(0.0);

#if EM_USE_FLOAT
    const Real r0_tol_fac = EM_R(1e-12);
    const Real lin_tol_fac = EM_R(1e-6);
#else
    const Real r0_tol_fac = EM_R(1e-28);
    const Real lin_tol_fac = EM_R(1e-15);
#endif

    for (int e = 0; e < 3; ++e) {
        const int e2 = (e == 2) ? 0 : (e + 1);
        const Real vmx = vx[e], vmy = vy[e], vmz = vz[e];
        const Real vpx = vx[e2], vpy = vy[e2], vpz = vz[e2];
        const Real ex = vpx - vmx, ey = vpy - vmy, ez = vpz - vmz;
        const Real L = fd_dev_sqrt(ex * ex + ey * ey + ez * ez);
        if (L <= EM_R(0.0)) continue;

        const Real invL = EM_R(1.0) / L;
        const Real lx = ex * invL, ly = ey * invL, lz = ez * invL;
        const Real ux = ly * nz - lz * ny;
        const Real uy = lz * nx - lx * nz;
        const Real uz = lx * ny - ly * nx;

        const Real dmx = vmx - rpx, dmy = vmy - rpy, dmz = vmz - rpz;
        const Real dpx = vpx - rpx, dpy = vpy - rpy, dpz = vpz - rpz;
        const Real P0 = dmx * ux + dmy * uy + dmz * uz;
        const Real lm = dmx * lx + dmy * ly + dmz * lz;
        const Real lp = dpx * lx + dpy * ly + dpz * lz;

        const Real R0_sq = P0 * P0 + d * d;
        const Real Rm = fd_dev_sqrt(R0_sq + lm * lm);
        const Real Rp = fd_dev_sqrt(R0_sq + lp * lp);

        Real f2 = EM_R(0.0);
        Real f3 = EM_R(0.0);
        const Real tol_sq = r0_tol_fac * L * L;
        if (R0_sq > tol_sq) {
            f2 = fd_dev_safe_log_ratio(R0_sq, lm, lp, Rm, Rp);
            if (ad > lin_tol_fac * L && fd_dev_fabs(P0) > lin_tol_fac * L) {
                const Real t_p = fd_dev_atan2(P0 * lp, R0_sq + ad * Rp);
                const Real t_m = fd_dev_atan2(P0 * lm, R0_sq + ad * Rm);
                f3 = t_p - t_m;
            }
            Ib += P0 * f2 - ad * f3;
        }

        const Real coeff = EM_R(0.5) * (R0_sq * f2 + lp * Rp - lm * Rm);
        iax += coeff * ux;
        iay += coeff * uy;
        iaz += coeff * uz;
    }

    *out_Ib = Ib;
    *out_Iax = iax - nx * (d * Ib);
    *out_Iay = iay - ny * (d * Ib);
    *out_Iaz = iaz - nz * (d * Ib);
}

static __global__ void kernel_fd_far_tiled(
    const uint32_t* __restrict__ r_list, std::size_t n_r,
    const uint32_t* __restrict__ c_list, std::size_t n_c,
    int symmetric_upper,
    int nq,
    Real k_wave,
    Real inv_4pi,
    CplxPod c_a,
    CplxPod c_b,
    Real near_ratio,
    Real mid_ratio,
    const Real* __restrict__ cx,
    const Real* __restrict__ cy,
    const Real* __restrict__ cz,
    const Real* __restrict__ tri_h,
    const uint8_t* __restrict__ b_cnt,
    const int32_t* __restrict__ b_idx,
    const Real* __restrict__ b_div,
    const Real* __restrict__ px,
    const Real* __restrict__ py,
    const Real* __restrict__ pz,
    const Real* __restrict__ aw,
    const Real* __restrict__ fx,
    const Real* __restrict__ fy,
    const Real* __restrict__ fz,
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ col_map,
    std::size_t lld,
    CplxPod* __restrict__ d_Z,
    uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_near_p,
    uint32_t* __restrict__ d_near_q,
    std::size_t cap_near,
    uint32_t* __restrict__ d_mid_p,
    uint32_t* __restrict__ d_mid_q,
    std::size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;

    const int ty = static_cast<int>(threadIdx.y);
    const int tx = static_cast<int>(threadIdx.x);
    const std::size_t ri =
        static_cast<std::size_t>(blockIdx.y) * kAsmTile + static_cast<std::size_t>(ty);
    const std::size_t ci =
        static_cast<std::size_t>(blockIdx.x) * kAsmTile + static_cast<std::size_t>(tx);

    __shared__ uint32_t s_p[kAsmTile], s_q[kAsmTile];
    __shared__ Real s_pcx[kAsmTile], s_pcy[kAsmTile], s_pcz[kAsmTile], s_ph[kAsmTile];
    __shared__ Real s_qcx[kAsmTile], s_qcy[kAsmTile], s_qcz[kAsmTile], s_qh[kAsmTile];
    __shared__ uint8_t s_pcnt[kAsmTile], s_qcnt[kAsmTile];
    __shared__ int32_t s_pidx[kAsmTile][kMaxTriBases], s_qidx[kAsmTile][kMaxTriBases];
    __shared__ Real s_pdiv[kAsmTile][kMaxTriBases], s_qdiv[kAsmTile][kMaxTriBases];
    __shared__ Real s_ppx[kAsmTile][kMaxFarQ], s_ppy[kAsmTile][kMaxFarQ];
    __shared__ Real s_ppz[kAsmTile][kMaxFarQ], s_paw[kAsmTile][kMaxFarQ];
    __shared__ Real s_qpx[kAsmTile][kMaxFarQ], s_qpy[kAsmTile][kMaxFarQ];
    __shared__ Real s_qpz[kAsmTile][kMaxFarQ], s_qaw[kAsmTile][kMaxFarQ];
    __shared__ Real s_pfx[kAsmTile][kMaxTriBases][kMaxFarQ];
    __shared__ Real s_pfy[kAsmTile][kMaxTriBases][kMaxFarQ];
    __shared__ Real s_pfz[kAsmTile][kMaxTriBases][kMaxFarQ];
    __shared__ Real s_qfx[kAsmTile][kMaxTriBases][kMaxFarQ];
    __shared__ Real s_qfy[kAsmTile][kMaxTriBases][kMaxFarQ];
    __shared__ Real s_qfz[kAsmTile][kMaxTriBases][kMaxFarQ];

    if (tx == 0 && ri < n_r) {
        const uint32_t p = r_list[ri];
        s_p[ty] = p;
        s_pcx[ty] = cx[p];
        s_pcy[ty] = cy[p];
        s_pcz[ty] = cz[p];
        s_ph[ty] = tri_h[p];
        const uint8_t cnt = b_cnt[p];
        s_pcnt[ty] = cnt;
        for (int im = 0; im < static_cast<int>(cnt); ++im) {
            const std::size_t slot =
                static_cast<std::size_t>(p) * kMaxTriBases + static_cast<std::size_t>(im);
            s_pidx[ty][im] = b_idx[slot];
            s_pdiv[ty][im] = b_div[slot];
            const std::size_t fbase = slot * static_cast<std::size_t>(nq);
            for (int a = 0; a < nq; ++a) {
                s_pfx[ty][im][a] = fx[fbase + static_cast<std::size_t>(a)];
                s_pfy[ty][im][a] = fy[fbase + static_cast<std::size_t>(a)];
                s_pfz[ty][im][a] = fz[fbase + static_cast<std::size_t>(a)];
            }
        }
        const std::size_t pbase =
            static_cast<std::size_t>(p) * static_cast<std::size_t>(nq);
        for (int a = 0; a < nq; ++a) {
            s_ppx[ty][a] = px[pbase + static_cast<std::size_t>(a)];
            s_ppy[ty][a] = py[pbase + static_cast<std::size_t>(a)];
            s_ppz[ty][a] = pz[pbase + static_cast<std::size_t>(a)];
            s_paw[ty][a] = aw[pbase + static_cast<std::size_t>(a)];
        }
    }
    if (ty == 0 && ci < n_c) {
        const uint32_t q = c_list[ci];
        s_q[tx] = q;
        s_qcx[tx] = cx[q];
        s_qcy[tx] = cy[q];
        s_qcz[tx] = cz[q];
        s_qh[tx] = tri_h[q];
        const uint8_t cnt = b_cnt[q];
        s_qcnt[tx] = cnt;
        for (int in = 0; in < static_cast<int>(cnt); ++in) {
            const std::size_t slot =
                static_cast<std::size_t>(q) * kMaxTriBases + static_cast<std::size_t>(in);
            s_qidx[tx][in] = b_idx[slot];
            s_qdiv[tx][in] = b_div[slot];
            const std::size_t fbase = slot * static_cast<std::size_t>(nq);
            for (int b = 0; b < nq; ++b) {
                s_qfx[tx][in][b] = fx[fbase + static_cast<std::size_t>(b)];
                s_qfy[tx][in][b] = fy[fbase + static_cast<std::size_t>(b)];
                s_qfz[tx][in][b] = fz[fbase + static_cast<std::size_t>(b)];
            }
        }
        const std::size_t qbase =
            static_cast<std::size_t>(q) * static_cast<std::size_t>(nq);
        for (int b = 0; b < nq; ++b) {
            s_qpx[tx][b] = px[qbase + static_cast<std::size_t>(b)];
            s_qpy[tx][b] = py[qbase + static_cast<std::size_t>(b)];
            s_qpz[tx][b] = pz[qbase + static_cast<std::size_t>(b)];
            s_qaw[tx][b] = aw[qbase + static_cast<std::size_t>(b)];
        }
    }
    __syncthreads();

    if (ri >= n_r || ci >= n_c) return;
    if (symmetric_upper && ri > ci) return;

    const uint32_t p = s_p[ty];
    const uint32_t q = s_q[tx];
    const int np_b = static_cast<int>(s_pcnt[ty]);
    const int nq_b = static_cast<int>(s_qcnt[tx]);
    if (np_b == 0 || nq_b == 0) return;

    int tier = 2;
    if (p == q) {
        tier = 0;
    } else {
        const Real dx = s_pcx[ty] - s_qcx[tx];
        const Real dy = s_pcy[ty] - s_qcy[tx];
        const Real dz = s_pcz[ty] - s_qcz[tx];
        const Real d = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const Real h = fd_dev_fmax(s_ph[ty], s_qh[tx]);
        if (d < near_ratio * h) tier = 0;
        else if (d < mid_ratio * h) tier = 1;
    }

    if (tier == 0) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if (static_cast<std::size_t>(slot) < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
        return;
    }
    if (tier == 1) {
        const uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if (static_cast<std::size_t>(slot) < cap_mid) {
            d_mid_p[slot] = p;
            d_mid_q[slot] = q;
        }
        return;
    }

    Real pa_re[kMaxTriBases * kMaxTriBases];
    Real pa_im[kMaxTriBases * kMaxTriBases];
    #pragma unroll
    for (int k = 0; k < kMaxTriBases * kMaxTriBases; ++k) {
        pa_re[k] = EM_R(0.0);
        pa_im[k] = EM_R(0.0);
    }
    Real g_sum_re = EM_R(0.0), g_sum_im = EM_R(0.0);

    for (int a = 0; a < nq; ++a) {
        const Real rax = s_ppx[ty][a], ray = s_ppy[ty][a], raz = s_ppz[ty][a];
        const Real wa = s_paw[ty][a] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const Real dx = rax - s_qpx[tx][bp];
            const Real dy = ray - s_qpy[tx][bp];
            const Real dz = raz - s_qpz[tx][bp];
            const Real R = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const Real w_ab = (wa * s_qaw[tx][bp]) / R;
            Real s_kr = EM_R(0.0), c_kr = EM_R(0.0);
            fd_dev_sincos(k_wave * R, &s_kr, &c_kr);
            const Real g_re = w_ab * c_kr;
            const Real g_im = -w_ab * s_kr;
            g_sum_re += g_re;
            g_sum_im += g_im;
            for (int im = 0; im < np_b; ++im) {
                const Real fmx = s_pfx[ty][im][a];
                const Real fmy = s_pfy[ty][im][a];
                const Real fmz = s_pfz[ty][im][a];
                for (int in = 0; in < nq_b; ++in) {
                    const Real fdot = fmx * s_qfx[tx][in][bp] +
                                      fmy * s_qfy[tx][in][bp] +
                                      fmz * s_qfz[tx][in][bp];
                    const int kidx = im * kMaxTriBases + in;
                    pa_re[kidx] += g_re * fdot;
                    pa_im[kidx] += g_im * fdot;
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const int m = s_pidx[ty][im];
        const Real dm = s_pdiv[ty][im];
        for (int in = 0; in < nq_b; ++in) {
            const int n = s_qidx[tx][in];
            const int kidx = im * kMaxTriBases + in;
            const Real dprod = dm * s_qdiv[tx][in];
            const Real da_re = pa_re[kidx], da_im = pa_im[kidx];
            const Real db_re = g_sum_re * dprod, db_im = g_sum_im * dprod;
            const Real dz_re = (c_a.re * da_re - c_a.im * da_im) +
                               (c_b.re * db_re - c_b.im * db_im);
            const Real dz_im = (c_a.re * da_im + c_a.im * da_re) +
                               (c_b.re * db_im + c_b.im * db_re);
            if (symmetric_upper) {
                fd_dev_scatter_pair_both(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            } else {
                fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            }
        }
    }
}

static __global__ void kernel_fd_far_global(
    const uint32_t* __restrict__ r_list, std::size_t n_r,
    const uint32_t* __restrict__ c_list, std::size_t n_c,
    int symmetric_upper,
    int nq,
    Real k_wave,
    Real inv_4pi,
    CplxPod c_a,
    CplxPod c_b,
    Real near_ratio,
    Real mid_ratio,
    const Real* __restrict__ cx,
    const Real* __restrict__ cy,
    const Real* __restrict__ cz,
    const Real* __restrict__ tri_h,
    const uint8_t* __restrict__ b_cnt,
    const int32_t* __restrict__ b_idx,
    const Real* __restrict__ b_div,
    const Real* __restrict__ px,
    const Real* __restrict__ py,
    const Real* __restrict__ pz,
    const Real* __restrict__ aw,
    const Real* __restrict__ fx,
    const Real* __restrict__ fy,
    const Real* __restrict__ fz,
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ col_map,
    std::size_t lld,
    CplxPod* __restrict__ d_Z,
    uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_near_p,
    uint32_t* __restrict__ d_near_q,
    std::size_t cap_near,
    uint32_t* __restrict__ d_mid_p,
    uint32_t* __restrict__ d_mid_q,
    std::size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;
    const std::size_t ri =
        static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t ci =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ri >= n_r || ci >= n_c) return;
    if (symmetric_upper && ri > ci) return;

    const uint32_t p = r_list[ri];
    const uint32_t q = c_list[ci];
    const int np_b = static_cast<int>(b_cnt[p]);
    const int nq_b = static_cast<int>(b_cnt[q]);
    if (np_b == 0 || nq_b == 0) return;

    int tier = 2;
    if (p == q) {
        tier = 0;
    } else {
        const Real dx = cx[p] - cx[q], dy = cy[p] - cy[q], dz = cz[p] - cz[q];
        const Real d = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const Real h = fd_dev_fmax(tri_h[p], tri_h[q]);
        if (d < near_ratio * h) tier = 0;
        else if (d < mid_ratio * h) tier = 1;
    }

    if (tier == 0) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if (static_cast<std::size_t>(slot) < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
        return;
    }
    if (tier == 1) {
        const uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if (static_cast<std::size_t>(slot) < cap_mid) {
            d_mid_p[slot] = p;
            d_mid_q[slot] = q;
        }
        return;
    }

    Real pa_re[kMaxTriBases * kMaxTriBases];
    Real pa_im[kMaxTriBases * kMaxTriBases];
    #pragma unroll
    for (int k = 0; k < kMaxTriBases * kMaxTriBases; ++k) {
        pa_re[k] = EM_R(0.0);
        pa_im[k] = EM_R(0.0);
    }
    Real g_sum_re = EM_R(0.0), g_sum_im = EM_R(0.0);
    const std::size_t pbase =
        static_cast<std::size_t>(p) * static_cast<std::size_t>(nq);
    const std::size_t qbase =
        static_cast<std::size_t>(q) * static_cast<std::size_t>(nq);

    for (int a = 0; a < nq; ++a) {
        const Real rax = px[pbase + static_cast<std::size_t>(a)];
        const Real ray = py[pbase + static_cast<std::size_t>(a)];
        const Real raz = pz[pbase + static_cast<std::size_t>(a)];
        const Real wa = aw[pbase + static_cast<std::size_t>(a)] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const Real dx = rax - px[qbase + static_cast<std::size_t>(bp)];
            const Real dy = ray - py[qbase + static_cast<std::size_t>(bp)];
            const Real dz = raz - pz[qbase + static_cast<std::size_t>(bp)];
            const Real R = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const Real w_ab = (wa * aw[qbase + static_cast<std::size_t>(bp)]) / R;
            Real s_kr = EM_R(0.0), c_kr = EM_R(0.0);
            fd_dev_sincos(k_wave * R, &s_kr, &c_kr);
            const Real g_re = w_ab * c_kr, g_im = -w_ab * s_kr;
            g_sum_re += g_re;
            g_sum_im += g_im;
            for (int im = 0; im < np_b; ++im) {
                const std::size_t fp =
                    (static_cast<std::size_t>(p) * kMaxTriBases +
                     static_cast<std::size_t>(im)) *
                        static_cast<std::size_t>(nq) +
                    static_cast<std::size_t>(a);
                const Real fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const std::size_t fq =
                        (static_cast<std::size_t>(q) * kMaxTriBases +
                         static_cast<std::size_t>(in)) *
                            static_cast<std::size_t>(nq) +
                        static_cast<std::size_t>(bp);
                    const Real fdot =
                        fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq];
                    const int kidx = im * kMaxTriBases + in;
                    pa_re[kidx] += g_re * fdot;
                    pa_im[kidx] += g_im * fdot;
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const std::size_t pslot =
            static_cast<std::size_t>(p) * kMaxTriBases + static_cast<std::size_t>(im);
        const int m = b_idx[pslot];
        const Real dm = b_div[pslot];
        for (int in = 0; in < nq_b; ++in) {
            const std::size_t qslot =
                static_cast<std::size_t>(q) * kMaxTriBases + static_cast<std::size_t>(in);
            const int n = b_idx[qslot];
            const int kidx = im * kMaxTriBases + in;
            const Real dprod = dm * b_div[qslot];
            const Real da_re = pa_re[kidx], da_im = pa_im[kidx];
            const Real db_re = g_sum_re * dprod, db_im = g_sum_im * dprod;
            const Real dz_re = (c_a.re * da_re - c_a.im * da_im) +
                               (c_b.re * db_re - c_b.im * db_im);
            const Real dz_im = (c_a.re * da_im + c_a.im * da_re) +
                               (c_b.re * db_im + c_b.im * db_re);
            if (symmetric_upper) {
                fd_dev_scatter_pair_both(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            } else {
                fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            }
        }
    }
}

static __global__ void kernel_fd_collect_near_mid(
    const uint32_t* __restrict__ r_list, std::size_t n_r,
    const uint32_t* __restrict__ c_list, std::size_t n_c,
    int symmetric_upper,
    Real near_ratio, Real mid_ratio,
    const Real* __restrict__ cx,
    const Real* __restrict__ cy,
    const Real* __restrict__ cz,
    const Real* __restrict__ tri_h,
    const uint8_t* __restrict__ b_cnt,
    uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_near_p, uint32_t* __restrict__ d_near_q, std::size_t cap_near,
    uint32_t* __restrict__ d_mid_p, uint32_t* __restrict__ d_mid_q, std::size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;
    const std::size_t ri =
        static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t ci =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ri >= n_r || ci >= n_c) return;
    if (symmetric_upper && ri > ci) return;

    const uint32_t p = r_list[ri];
    const uint32_t q = c_list[ci];
    if (b_cnt[p] == 0 || b_cnt[q] == 0) return;

    if (p == q) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if (static_cast<std::size_t>(slot) < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
        return;
    }
    const Real dx = cx[p] - cx[q], dy = cy[p] - cy[q], dz = cz[p] - cz[q];
    const Real d = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
    const Real h = fd_dev_fmax(tri_h[p], tri_h[q]);
    if (d < near_ratio * h) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if (static_cast<std::size_t>(slot) < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
    } else if (d < mid_ratio * h) {
        const uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if (static_cast<std::size_t>(slot) < cap_mid) {
            d_mid_p[slot] = p;
            d_mid_q[slot] = q;
        }
    }
}

static __global__ void kernel_fd_mid_pairs(
    const uint32_t* __restrict__ pair_p,
    const uint32_t* __restrict__ pair_q,
    std::size_t n_pairs,
    int symmetric_upper,
    int nq,
    Real k_wave,
    Real inv_4pi,
    CplxPod c_a,
    CplxPod c_b,
    const uint8_t* __restrict__ b_cnt,
    const int32_t* __restrict__ b_idx,
    const Real* __restrict__ b_div,
    const Real* __restrict__ px,
    const Real* __restrict__ py,
    const Real* __restrict__ pz,
    const Real* __restrict__ aw,
    const Real* __restrict__ fx,
    const Real* __restrict__ fy,
    const Real* __restrict__ fz,
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ col_map,
    std::size_t lld,
    CplxPod* __restrict__ d_Z) {
    const std::size_t pid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pid >= n_pairs) return;

    const uint32_t p_orig = pair_p[pid];
    const uint32_t q_orig = pair_q[pid];
    // Canonical orientation (p_canon = min(p, q), q_canon = max(p, q)) guarantees
    // exact symmetry matching CPU p <= q assembly.
    const int swapped = (!symmetric_upper && p_orig > q_orig) ? 1 : 0;
    const uint32_t p = swapped ? q_orig : p_orig;
    const uint32_t q = swapped ? p_orig : q_orig;
    const int np_b = static_cast<int>(b_cnt[p]);
    const int nq_b = static_cast<int>(b_cnt[q]);

    Real pa_re[kMaxTriBases * kMaxTriBases];
    Real pa_im[kMaxTriBases * kMaxTriBases];
    #pragma unroll
    for (int k = 0; k < kMaxTriBases * kMaxTriBases; ++k) {
        pa_re[k] = EM_R(0.0);
        pa_im[k] = EM_R(0.0);
    }
    Real g_sum_re = EM_R(0.0), g_sum_im = EM_R(0.0);
    const std::size_t pbase =
        static_cast<std::size_t>(p) * static_cast<std::size_t>(nq);
    const std::size_t qbase =
        static_cast<std::size_t>(q) * static_cast<std::size_t>(nq);

    for (int a = 0; a < nq; ++a) {
        const Real rax = px[pbase + static_cast<std::size_t>(a)];
        const Real ray = py[pbase + static_cast<std::size_t>(a)];
        const Real raz = pz[pbase + static_cast<std::size_t>(a)];
        const Real wa = aw[pbase + static_cast<std::size_t>(a)] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const Real dx = rax - px[qbase + static_cast<std::size_t>(bp)];
            const Real dy = ray - py[qbase + static_cast<std::size_t>(bp)];
            const Real dz = raz - pz[qbase + static_cast<std::size_t>(bp)];
            const Real R = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const Real w_ab = (wa * aw[qbase + static_cast<std::size_t>(bp)]) / R;
            Real s_kr = EM_R(0.0), c_kr = EM_R(0.0);
            fd_dev_sincos(k_wave * R, &s_kr, &c_kr);
            const Real g_re = w_ab * c_kr, g_im = -w_ab * s_kr;
            g_sum_re += g_re;
            g_sum_im += g_im;
            for (int im = 0; im < np_b; ++im) {
                const std::size_t fp =
                    (static_cast<std::size_t>(p) * kMaxTriBases +
                     static_cast<std::size_t>(im)) *
                        static_cast<std::size_t>(nq) +
                    static_cast<std::size_t>(a);
                const Real fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const std::size_t fq =
                        (static_cast<std::size_t>(q) * kMaxTriBases +
                         static_cast<std::size_t>(in)) *
                            static_cast<std::size_t>(nq) +
                        static_cast<std::size_t>(bp);
                    const Real fdot =
                        fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq];
                    const int kidx = im * kMaxTriBases + in;
                    pa_re[kidx] += g_re * fdot;
                    pa_im[kidx] += g_im * fdot;
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const std::size_t pslot =
            static_cast<std::size_t>(p) * kMaxTriBases + static_cast<std::size_t>(im);
        const int m = b_idx[pslot];
        const Real dm = b_div[pslot];
        for (int in = 0; in < nq_b; ++in) {
            const std::size_t qslot =
                static_cast<std::size_t>(q) * kMaxTriBases + static_cast<std::size_t>(in);
            const int n = b_idx[qslot];
            const int kidx = im * kMaxTriBases + in;
            const Real dprod = dm * b_div[qslot];
            const Real da_re = pa_re[kidx], da_im = pa_im[kidx];
            const Real db_re = g_sum_re * dprod, db_im = g_sum_im * dprod;
            const Real dz_re = (c_a.re * da_re - c_a.im * da_im) +
                               (c_b.re * db_re - c_b.im * db_im);
            const Real dz_im = (c_a.re * da_im + c_a.im * da_re) +
                               (c_b.re * db_im + c_b.im * db_re);
            if (symmetric_upper) {
                fd_dev_scatter_pair_both(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            } else if (swapped) {
                fd_dev_add_z(row_map, col_map, lld, d_Z, n, m, dz_re, dz_im);
            } else {
                fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            }
        }
    }
}

static __global__ void kernel_fd_near_pairs(
    const uint32_t* __restrict__ pair_p,
    const uint32_t* __restrict__ pair_q,
    std::size_t n_pairs,
    int symmetric_upper,
    int nq,
    Real k_wave,
    Real inv_4pi,
    CplxPod c_a,
    CplxPod c_b,
    const Real* __restrict__ v0x, const Real* __restrict__ v0y, const Real* __restrict__ v0z,
    const Real* __restrict__ v1x, const Real* __restrict__ v1y, const Real* __restrict__ v1z,
    const Real* __restrict__ v2x, const Real* __restrict__ v2y, const Real* __restrict__ v2z,
    const Real* __restrict__ nx, const Real* __restrict__ ny, const Real* __restrict__ nz,
    const uint8_t* __restrict__ b_cnt,
    const int32_t* __restrict__ b_idx,
    const Real* __restrict__ b_div,
    const Real* __restrict__ b_coeff,
    const Real* __restrict__ b_vfx, const Real* __restrict__ b_vfy, const Real* __restrict__ b_vfz,
    const Real* __restrict__ px,
    const Real* __restrict__ py,
    const Real* __restrict__ pz,
    const Real* __restrict__ aw,
    const Real* __restrict__ fx,
    const Real* __restrict__ fy,
    const Real* __restrict__ fz,
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ col_map,
    std::size_t lld,
    CplxPod* __restrict__ d_Z) {
    const std::size_t pid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pid >= n_pairs) return;

    const uint32_t p_orig = pair_p[pid];
    const uint32_t q_orig = pair_q[pid];
    // Canonical Wilton orientation (outer on min(p,q), analytical on max(p,q))
    // guarantees exact symmetry matching CPU p <= q assembly.
    const int swapped = (!symmetric_upper && p_orig > q_orig) ? 1 : 0;
    const uint32_t p = swapped ? q_orig : p_orig;
    const uint32_t q = swapped ? p_orig : q_orig;
    const int np_b = static_cast<int>(b_cnt[p]);
    const int nq_b = static_cast<int>(b_cnt[q]);

    Real pa_re[kMaxTriBases * kMaxTriBases];
    Real pa_im[kMaxTriBases * kMaxTriBases];
    Real pb_re[kMaxTriBases * kMaxTriBases];
    Real pb_im[kMaxTriBases * kMaxTriBases];
    #pragma unroll
    for (int k = 0; k < kMaxTriBases * kMaxTriBases; ++k) {
        pa_re[k] = EM_R(0.0);
        pa_im[k] = EM_R(0.0);
        pb_re[k] = EM_R(0.0);
        pb_im[k] = EM_R(0.0);
    }

    const Real qv0x = v0x[q], qv0y = v0y[q], qv0z = v0z[q];
    const Real qv1x = v1x[q], qv1y = v1y[q], qv1z = v1z[q];
    const Real qv2x = v2x[q], qv2y = v2y[q], qv2z = v2z[q];
    const Real qnx = nx[q], qny = ny[q], qnz = nz[q];
    const std::size_t pbase =
        static_cast<std::size_t>(p) * static_cast<std::size_t>(nq);
    const std::size_t qbase =
        static_cast<std::size_t>(q) * static_cast<std::size_t>(nq);

    Real ib_w_sum = EM_R(0.0);
    Real gs_re_sum = EM_R(0.0), gs_im_sum = EM_R(0.0);

    for (int a = 0; a < nq; ++a) {
        const Real rax = px[pbase + static_cast<std::size_t>(a)];
        const Real ray = py[pbase + static_cast<std::size_t>(a)];
        const Real raz = pz[pbase + static_cast<std::size_t>(a)];
        const Real wa = aw[pbase + static_cast<std::size_t>(a)];

        Real Ib = EM_R(0.0), iax = EM_R(0.0), iay = EM_R(0.0), iaz = EM_R(0.0);
        fd_dev_wilton_tri(rax, ray, raz,
                          qv0x, qv0y, qv0z, qv1x, qv1y, qv1z, qv2x, qv2y, qv2z,
                          qnx, qny, qnz, &Ib, &iax, &iay, &iaz);
        Ib *= inv_4pi;
        iax *= inv_4pi;
        iay *= inv_4pi;
        iaz *= inv_4pi;
        ib_w_sum += wa * Ib;

        for (int im = 0; im < np_b; ++im) {
            const std::size_t fp =
                (static_cast<std::size_t>(p) * kMaxTriBases +
                 static_cast<std::size_t>(im)) *
                    static_cast<std::size_t>(nq) +
                static_cast<std::size_t>(a);
            const Real fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
            for (int in = 0; in < nq_b; ++in) {
                const std::size_t qb =
                    static_cast<std::size_t>(q) * kMaxTriBases +
                    static_cast<std::size_t>(in);
                const Real cn = b_coeff[qb];
                const Real ivx = (iax + (rax - b_vfx[qb]) * Ib) * cn;
                const Real ivy = (iay + (ray - b_vfy[qb]) * Ib) * cn;
                const Real ivz = (iaz + (raz - b_vfz[qb]) * Ib) * cn;
                pa_re[im * kMaxTriBases + in] +=
                    wa * (fmx * ivx + fmy * ivy + fmz * ivz);
            }
        }

        const Real wa_inv4pi = wa * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const Real dx = rax - px[qbase + static_cast<std::size_t>(bp)];
            const Real dy = ray - py[qbase + static_cast<std::size_t>(bp)];
            const Real dz = raz - pz[qbase + static_cast<std::size_t>(bp)];
            const Real R = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
            Real gvr = EM_R(0.0), gvi = EM_R(0.0);
            fd_dev_green_smooth(R, k_wave, &gvr, &gvi);
            const Real wab = wa_inv4pi * aw[qbase + static_cast<std::size_t>(bp)];
            const Real gwr = gvr * wab, gwi = gvi * wab;
            gs_re_sum += gwr;
            gs_im_sum += gwi;
            for (int im = 0; im < np_b; ++im) {
                const std::size_t fp =
                    (static_cast<std::size_t>(p) * kMaxTriBases +
                     static_cast<std::size_t>(im)) *
                        static_cast<std::size_t>(nq) +
                    static_cast<std::size_t>(a);
                const Real fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const std::size_t fq =
                        (static_cast<std::size_t>(q) * kMaxTriBases +
                         static_cast<std::size_t>(in)) *
                            static_cast<std::size_t>(nq) +
                        static_cast<std::size_t>(bp);
                    const Real fdot =
                        fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq];
                    const int kidx = im * kMaxTriBases + in;
                    pa_re[kidx] += gwr * fdot;
                    pa_im[kidx] += gwi * fdot;
                }
            }
        }
    }

    const Real b_re_tot = ib_w_sum + gs_re_sum;
    const Real b_im_tot = gs_im_sum;
    for (int im = 0; im < np_b; ++im) {
        const Real dm =
            b_div[static_cast<std::size_t>(p) * kMaxTriBases + static_cast<std::size_t>(im)];
        for (int in = 0; in < nq_b; ++in) {
            const Real dprod =
                dm * b_div[static_cast<std::size_t>(q) * kMaxTriBases +
                           static_cast<std::size_t>(in)];
            const int kidx = im * kMaxTriBases + in;
            pb_re[kidx] = b_re_tot * dprod;
            pb_im[kidx] = b_im_tot * dprod;
        }
    }

    if (p == q) {
        for (int im = 0; im < np_b; ++im) {
            const int m = b_idx[static_cast<std::size_t>(p) * kMaxTriBases +
                                static_cast<std::size_t>(im)];
            for (int in = im; in < nq_b; ++in) {
                const int n = b_idx[static_cast<std::size_t>(q) * kMaxTriBases +
                                    static_cast<std::size_t>(in)];
                const int k1 = im * kMaxTriBases + in;
                const int k2 = in * kMaxTriBases + im;
                const Real da_re = EM_R(0.5) * (pa_re[k1] + pa_re[k2]);
                const Real da_im = EM_R(0.5) * (pa_im[k1] + pa_im[k2]);
                const Real db_re = EM_R(0.5) * (pb_re[k1] + pb_re[k2]);
                const Real db_im = EM_R(0.5) * (pb_im[k1] + pb_im[k2]);
                const Real dz_re = (c_a.re * da_re - c_a.im * da_im) +
                                   (c_b.re * db_re - c_b.im * db_im);
                const Real dz_im = (c_a.re * da_im + c_a.im * da_re) +
                                   (c_b.re * db_im + c_b.im * db_re);
                fd_dev_scatter_sym(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            }
        }
    } else {
        for (int im = 0; im < np_b; ++im) {
            const int m = b_idx[static_cast<std::size_t>(p) * kMaxTriBases +
                                static_cast<std::size_t>(im)];
            for (int in = 0; in < nq_b; ++in) {
                const int n = b_idx[static_cast<std::size_t>(q) * kMaxTriBases +
                                    static_cast<std::size_t>(in)];
                const int k1 = im * kMaxTriBases + in;
                const Real da_re = pa_re[k1], da_im = pa_im[k1];
                const Real db_re = pb_re[k1], db_im = pb_im[k1];
                const Real dz_re = (c_a.re * da_re - c_a.im * da_im) +
                                   (c_b.re * db_re - c_b.im * db_im);
                const Real dz_im = (c_a.re * da_im + c_a.im * da_re) +
                                   (c_b.re * db_im + c_b.im * db_re);
                if (symmetric_upper) {
                    fd_dev_scatter_pair_both(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
                } else if (swapped) {
                    fd_dev_add_z(row_map, col_map, lld, d_Z, n, m, dz_re, dz_im);
                } else {
                    fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
                }
            }
        }
    }
}

static __global__ void kernel_fd_add_triplets(
    const MatrixTriplet* __restrict__ trips,
    std::size_t n_trips,
    CplxPod* __restrict__ d_Z) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_trips) return;
    const std::size_t idx = trips[i].idx;
    fd_dev_atomic_add(&d_Z[idx].re, trips[i].val.re);
    fd_dev_atomic_add(&d_Z[idx].im, trips[i].val.im);
}

struct TriTierDev {
    int n_pts = 0;
    Real* d_px = nullptr;
    Real* d_py = nullptr;
    Real* d_pz = nullptr;
    Real* d_aw = nullptr;
    Real* d_fx = nullptr;
    Real* d_fy = nullptr;
    Real* d_fz = nullptr;

    void release() noexcept {
        if (d_px) cudaFree(d_px);
        if (d_py) cudaFree(d_py);
        if (d_pz) cudaFree(d_pz);
        if (d_aw) cudaFree(d_aw);
        if (d_fx) cudaFree(d_fx);
        if (d_fy) cudaFree(d_fy);
        if (d_fz) cudaFree(d_fz);
        d_px = d_py = d_pz = d_aw = d_fx = d_fy = d_fz = nullptr;
        n_pts = 0;
    }
};

struct CudaRwgAssembler::Impl {
    std::size_t N = 0;
    std::size_t num_tris = 0;
    Real near_ratio = EM_R(2.0);
    Real mid_ratio = EM_R(5.0);
    cudaStream_t stream = nullptr;

    Real* d_cx = nullptr;
    Real* d_cy = nullptr;
    Real* d_cz = nullptr;
    Real* d_tri_h = nullptr;
    Real* d_v0x = nullptr;
    Real* d_v0y = nullptr;
    Real* d_v0z = nullptr;
    Real* d_v1x = nullptr;
    Real* d_v1y = nullptr;
    Real* d_v1z = nullptr;
    Real* d_v2x = nullptr;
    Real* d_v2y = nullptr;
    Real* d_v2z = nullptr;
    Real* d_nx = nullptr;
    Real* d_ny = nullptr;
    Real* d_nz = nullptr;

    uint8_t* d_b_cnt = nullptr;
    int32_t* d_b_idx = nullptr;
    Real* d_b_div = nullptr;
    Real* d_b_coeff = nullptr;
    Real* d_b_vfx = nullptr;
    Real* d_b_vfy = nullptr;
    Real* d_b_vfz = nullptr;

    TriTierDev tiers[3];

    int32_t* d_row_map = nullptr;
    int32_t* d_col_map = nullptr;
    uint32_t* d_r_list = nullptr;
    uint32_t* d_c_list = nullptr;

    uint32_t* d_counts = nullptr;
    uint32_t* d_near_p = nullptr;
    uint32_t* d_near_q = nullptr;
    std::size_t cap_near = 0;
    uint32_t* d_mid_p = nullptr;
    uint32_t* d_mid_q = nullptr;
    std::size_t cap_mid = 0;

    CplxPod* d_Z_int = nullptr;
    std::size_t d_Z_int_cap = 0;

    MatrixTriplet* d_trip = nullptr;
    std::size_t d_trip_cap = 0;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_trip) cudaFree(d_trip);
        if (d_Z_int) cudaFree(d_Z_int);
        if (d_counts) cudaFree(d_counts);
        if (d_near_p) cudaFree(d_near_p);
        if (d_near_q) cudaFree(d_near_q);
        if (d_mid_p) cudaFree(d_mid_p);
        if (d_mid_q) cudaFree(d_mid_q);
        if (d_row_map) cudaFree(d_row_map);
        if (d_col_map) cudaFree(d_col_map);
        if (d_r_list) cudaFree(d_r_list);
        if (d_c_list) cudaFree(d_c_list);
        for (int k = 0; k < 3; ++k) tiers[k].release();
        if (d_cx) cudaFree(d_cx);
        if (d_cy) cudaFree(d_cy);
        if (d_cz) cudaFree(d_cz);
        if (d_tri_h) cudaFree(d_tri_h);
        if (d_v0x) cudaFree(d_v0x);
        if (d_v0y) cudaFree(d_v0y);
        if (d_v0z) cudaFree(d_v0z);
        if (d_v1x) cudaFree(d_v1x);
        if (d_v1y) cudaFree(d_v1y);
        if (d_v1z) cudaFree(d_v1z);
        if (d_v2x) cudaFree(d_v2x);
        if (d_v2y) cudaFree(d_v2y);
        if (d_v2z) cudaFree(d_v2z);
        if (d_nx) cudaFree(d_nx);
        if (d_ny) cudaFree(d_ny);
        if (d_nz) cudaFree(d_nz);
        if (d_b_cnt) cudaFree(d_b_cnt);
        if (d_b_idx) cudaFree(d_b_idx);
        if (d_b_div) cudaFree(d_b_div);
        if (d_b_coeff) cudaFree(d_b_coeff);
        if (d_b_vfx) cudaFree(d_b_vfx);
        if (d_b_vfy) cudaFree(d_b_vfy);
        if (d_b_vfz) cudaFree(d_b_vfz);
        if (stream) cudaStreamDestroy(stream);
    }
};

CudaRwgAssembler::CudaRwgAssembler(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

CudaRwgAssembler::~CudaRwgAssembler() = default;
CudaRwgAssembler::CudaRwgAssembler(CudaRwgAssembler&&) noexcept = default;
CudaRwgAssembler& CudaRwgAssembler::operator=(CudaRwgAssembler&&) noexcept = default;

std::size_t CudaRwgAssembler::free_vram_bytes() noexcept {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 0;
    }
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

std::unique_ptr<CudaRwgAssembler> CudaRwgAssembler::create(
    const ConductorMesh& g,
    const BasisSpace& b,
    const TriTierView tiers[3],
    Real near_ratio,
    Real mid_ratio) {
    if (!tiers || g.num_tris() == 0 || b.num_rwg() == 0) return nullptr;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return nullptr;
    }

    const std::size_t nt = g.num_tris();
    for (std::size_t p = 0; p < nt; ++p) {
        if (b.tri_inc()[p].count() > kMaxTriBases) return nullptr;
    }

    auto ctx = std::make_unique<Impl>();
    ctx->N = b.num_total();
    ctx->num_tris = nt;
    ctx->near_ratio = near_ratio;
    ctx->mid_ratio = mid_ratio;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        return nullptr;
    }

    std::vector<Real> h_cx(nt), h_cy(nt), h_cz(nt);
    std::vector<Real> h_v0x(nt), h_v0y(nt), h_v0z(nt);
    std::vector<Real> h_v1x(nt), h_v1y(nt), h_v1z(nt);
    std::vector<Real> h_v2x(nt), h_v2y(nt), h_v2z(nt);
    std::vector<Real> h_nx(nt), h_ny(nt), h_nz(nt);
    std::vector<uint8_t> h_bcnt(nt, 0);
    std::vector<int32_t> h_bidx(nt * kMaxTriBases, 0);
    std::vector<Real> h_bdiv(nt * kMaxTriBases, EM_R(0.0));
    std::vector<Real> h_bcoef(nt * kMaxTriBases, EM_R(0.0));
    std::vector<Real> h_bvfx(nt * kMaxTriBases, EM_R(0.0));
    std::vector<Real> h_bvfy(nt * kMaxTriBases, EM_R(0.0));
    std::vector<Real> h_bvfz(nt * kMaxTriBases, EM_R(0.0));

    const auto& verts = g.verts();
    const auto& tris = g.tris();
    const auto& centroids = g.tri_centroids();
    const auto& normals = g.tri_normals();
    const auto& rwg = b.rwg();

    for (std::size_t p = 0; p < nt; ++p) {
        h_cx[p] = centroids[p].x;
        h_cy[p] = centroids[p].y;
        h_cz[p] = centroids[p].z;
        const Vec3& v0 = verts[static_cast<std::size_t>(tris[p][0])];
        const Vec3& v1 = verts[static_cast<std::size_t>(tris[p][1])];
        const Vec3& v2 = verts[static_cast<std::size_t>(tris[p][2])];
        h_v0x[p] = v0.x; h_v0y[p] = v0.y; h_v0z[p] = v0.z;
        h_v1x[p] = v1.x; h_v1y[p] = v1.y; h_v1z[p] = v1.z;
        h_v2x[p] = v2.x; h_v2y[p] = v2.y; h_v2z[p] = v2.z;
        h_nx[p] = normals[p].x;
        h_ny[p] = normals[p].y;
        h_nz[p] = normals[p].z;

        const ElemIncidence& inc = b.tri_inc()[p];
        h_bcnt[p] = static_cast<uint8_t>(inc.count());
        for (int im = 0; im < inc.count(); ++im) {
            const std::size_t slot = p * kMaxTriBases + static_cast<std::size_t>(im);
            const int m = inc.basis_idx[static_cast<std::size_t>(im)];
            const int8_t sm = inc.sign[static_cast<std::size_t>(im)];
            const RwgBasis& rm = rwg[static_cast<std::size_t>(m)];
            h_bidx[slot] = static_cast<int32_t>(m);
            h_bdiv[slot] = (sm > 0) ? rm.div_plus : rm.div_minus;
            h_bcoef[slot] = (sm > 0) ? rm.coeff_plus : -rm.coeff_minus;
            const Vec3& vf =
                verts[static_cast<std::size_t>((sm > 0) ? rm.v_free_plus
                                                        : rm.v_free_minus)];
            h_bvfx[slot] = vf.x;
            h_bvfy[slot] = vf.y;
            h_bvfz[slot] = vf.z;
        }
    }

    bool ok = true;
    ok = ok && upload_to_device(ctx->d_cx, h_cx.data(), nt);
    ok = ok && upload_to_device(ctx->d_cy, h_cy.data(), nt);
    ok = ok && upload_to_device(ctx->d_cz, h_cz.data(), nt);
    ok = ok && upload_to_device(ctx->d_tri_h, g.tri_h().data(), nt);
    ok = ok && upload_to_device(ctx->d_v0x, h_v0x.data(), nt);
    ok = ok && upload_to_device(ctx->d_v0y, h_v0y.data(), nt);
    ok = ok && upload_to_device(ctx->d_v0z, h_v0z.data(), nt);
    ok = ok && upload_to_device(ctx->d_v1x, h_v1x.data(), nt);
    ok = ok && upload_to_device(ctx->d_v1y, h_v1y.data(), nt);
    ok = ok && upload_to_device(ctx->d_v1z, h_v1z.data(), nt);
    ok = ok && upload_to_device(ctx->d_v2x, h_v2x.data(), nt);
    ok = ok && upload_to_device(ctx->d_v2y, h_v2y.data(), nt);
    ok = ok && upload_to_device(ctx->d_v2z, h_v2z.data(), nt);
    ok = ok && upload_to_device(ctx->d_nx, h_nx.data(), nt);
    ok = ok && upload_to_device(ctx->d_ny, h_ny.data(), nt);
    ok = ok && upload_to_device(ctx->d_nz, h_nz.data(), nt);
    ok = ok && upload_to_device(ctx->d_b_cnt, h_bcnt.data(), nt);
    ok = ok && upload_to_device(ctx->d_b_idx, h_bidx.data(), nt * kMaxTriBases);
    ok = ok && upload_to_device(ctx->d_b_div, h_bdiv.data(), nt * kMaxTriBases);
    ok = ok && upload_to_device(ctx->d_b_coeff, h_bcoef.data(), nt * kMaxTriBases);
    ok = ok && upload_to_device(ctx->d_b_vfx, h_bvfx.data(), nt * kMaxTriBases);
    ok = ok && upload_to_device(ctx->d_b_vfy, h_bvfy.data(), nt * kMaxTriBases);
    ok = ok && upload_to_device(ctx->d_b_vfz, h_bvfz.data(), nt * kMaxTriBases);

    for (int t = 0; t < 3 && ok; ++t) {
        const int nq = tiers[t].n_pts;
        ctx->tiers[t].n_pts = nq;
        const std::size_t n_pts_tot = nt * static_cast<std::size_t>(nq);
        const std::size_t n_f_tot =
            nt * kMaxTriBases * static_cast<std::size_t>(nq);
        std::vector<Real> h_px(n_pts_tot), h_py(n_pts_tot), h_pz(n_pts_tot);
        std::vector<Real> h_fx(n_f_tot, EM_R(0.0));
        std::vector<Real> h_fy(n_f_tot, EM_R(0.0));
        std::vector<Real> h_fz(n_f_tot, EM_R(0.0));

        for (std::size_t p = 0; p < nt; ++p) {
            const ElemIncidence& inc = b.tri_inc()[p];
            for (int a = 0; a < nq; ++a) {
                const std::size_t pidx =
                    p * static_cast<std::size_t>(nq) + static_cast<std::size_t>(a);
                const Vec3& rp = tiers[t].pos[pidx];
                h_px[pidx] = rp.x;
                h_py[pidx] = rp.y;
                h_pz[pidx] = rp.z;
                for (int im = 0; im < inc.count(); ++im) {
                    const int m = inc.basis_idx[static_cast<std::size_t>(im)];
                    const int8_t sm = inc.sign[static_cast<std::size_t>(im)];
                    const RwgBasis& rm = rwg[static_cast<std::size_t>(m)];
                    const Vec3& vf =
                        verts[static_cast<std::size_t>((sm > 0) ? rm.v_free_plus
                                                                : rm.v_free_minus)];
                    const Real c = (sm > 0) ? rm.coeff_plus : -rm.coeff_minus;
                    const std::size_t fidx =
                        (p * kMaxTriBases + static_cast<std::size_t>(im)) *
                            static_cast<std::size_t>(nq) +
                        static_cast<std::size_t>(a);
                    h_fx[fidx] = c * (rp.x - vf.x);
                    h_fy[fidx] = c * (rp.y - vf.y);
                    h_fz[fidx] = c * (rp.z - vf.z);
                }
            }
        }
        ok = ok && upload_to_device(ctx->tiers[t].d_px, h_px.data(), n_pts_tot);
        ok = ok && upload_to_device(ctx->tiers[t].d_py, h_py.data(), n_pts_tot);
        ok = ok && upload_to_device(ctx->tiers[t].d_pz, h_pz.data(), n_pts_tot);
        ok = ok && upload_to_device(ctx->tiers[t].d_aw, tiers[t].aw, n_pts_tot);
        ok = ok && upload_to_device(ctx->tiers[t].d_fx, h_fx.data(), n_f_tot);
        ok = ok && upload_to_device(ctx->tiers[t].d_fy, h_fy.data(), n_f_tot);
        ok = ok && upload_to_device(ctx->tiers[t].d_fz, h_fz.data(), n_f_tot);
    }

    if (ok) {
        std::size_t c_near = nt * 48u;
        if (c_near < 65536u) c_near = 65536u;
        std::size_t c_mid = nt * 192u;
        if (c_mid < 131072u) c_mid = 131072u;
        if (cudaMalloc(&ctx->d_row_map, ctx->N * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_col_map, ctx->N * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_r_list, nt * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_c_list, nt * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_counts, 2 * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_near_p, c_near * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_near_q, c_near * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_mid_p, c_mid * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_mid_q, c_mid * sizeof(uint32_t)) != cudaSuccess) {
            ok = false;
        } else {
            ctx->cap_near = c_near;
            ctx->cap_mid = c_mid;
        }
    }

    if (!ok) return nullptr;
    return std::unique_ptr<CudaRwgAssembler>(new CudaRwgAssembler(std::move(ctx)));
}

bool CudaRwgAssembler::assemble_tris(Real k_wave,
                                     Complex c_a,
                                     Complex c_b,
                                     std::size_t lld,
                                     std::size_t loc_n,
                                     const int32_t* h_row_map,
                                     const int32_t* h_col_map,
                                     const uint32_t* h_r_list,
                                     std::size_t n_r,
                                     const uint32_t* h_c_list,
                                     std::size_t n_c,
                                     bool symmetric_upper,
                                     Complex* d_Z_ext,
                                     Complex* h_Z_out) {
    if (!impl_ || !h_row_map || !h_col_map) return false;
    const std::size_t elems = lld * loc_n;
    if (elems == 0) return true;

    Impl* ctx = impl_.get();
    CplxPod* d_Z = reinterpret_cast<CplxPod*>(d_Z_ext);
    if (!d_Z) {
        if (elems > ctx->d_Z_int_cap) {
            if (ctx->d_Z_int) {
                cudaFree(ctx->d_Z_int);
                ctx->d_Z_int = nullptr;
            }
            ctx->d_Z_int_cap = 0;
            if (cudaMalloc(&ctx->d_Z_int, elems * sizeof(CplxPod)) != cudaSuccess) {
                return false;
            }
            ctx->d_Z_int_cap = elems;
        }
        d_Z = ctx->d_Z_int;
    }

    if (cudaMemsetAsync(d_Z, 0, elems * sizeof(CplxPod), ctx->stream) != cudaSuccess ||
        cudaMemsetAsync(ctx->d_counts, 0, 2 * sizeof(uint32_t), ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_row_map, h_row_map, ctx->N * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_col_map, h_col_map, ctx->N * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return false;
    }

    const int sym_flag = symmetric_upper ? 1 : 0;
    const CplxPod ca_pod = to_pod(c_a);
    const CplxPod cb_pod = to_pod(c_b);

    if (n_r > 0 && n_c > 0) {
        if (!h_r_list || !h_c_list) return false;
        if (cudaMemcpyAsync(ctx->d_r_list, h_r_list, n_r * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_c_list, h_c_list, n_c * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return false;
        }

        const Real inv_4pi = kInvFourPi;
        const dim3 block(static_cast<unsigned int>(kAsmTile),
                         static_cast<unsigned int>(kAsmTile));
        const dim3 grid(
            static_cast<unsigned int>((n_c + kAsmTile - 1u) / kAsmTile),
            static_cast<unsigned int>((n_r + kAsmTile - 1u) / kAsmTile));

        const TriTierDev& tf = ctx->tiers[2];
        if (tf.n_pts <= kMaxFarQ) {
            kernel_fd_far_tiled<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, sym_flag,
                tf.n_pts, k_wave, inv_4pi, ca_pod, cb_pod, ctx->near_ratio,
                ctx->mid_ratio, ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tf.d_px, tf.d_py, tf.d_pz, tf.d_aw, tf.d_fx, tf.d_fy, tf.d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_Z,
                ctx->d_counts, ctx->d_near_p, ctx->d_near_q, ctx->cap_near,
                ctx->d_mid_p, ctx->d_mid_q, ctx->cap_mid);
        } else {
            kernel_fd_far_global<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, sym_flag,
                tf.n_pts, k_wave, inv_4pi, ca_pod, cb_pod, ctx->near_ratio,
                ctx->mid_ratio, ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tf.d_px, tf.d_py, tf.d_pz, tf.d_aw, tf.d_fx, tf.d_fy, tf.d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_Z,
                ctx->d_counts, ctx->d_near_p, ctx->d_near_q, ctx->cap_near,
                ctx->d_mid_p, ctx->d_mid_q, ctx->cap_mid);
        }

        uint32_t h_counts[2] = {0u, 0u};
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_counts, ctx->d_counts, 2 * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
            cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            return false;
        }

        if (static_cast<std::size_t>(h_counts[0]) > ctx->cap_near ||
            static_cast<std::size_t>(h_counts[1]) > ctx->cap_mid) {
            if (static_cast<std::size_t>(h_counts[0]) > ctx->cap_near) {
                cudaFree(ctx->d_near_p);
                cudaFree(ctx->d_near_q);
                ctx->d_near_p = nullptr;
                ctx->d_near_q = nullptr;
                ctx->cap_near = 0;
                const std::size_t nc = static_cast<std::size_t>(h_counts[0]);
                if (cudaMalloc(&ctx->d_near_p, nc * sizeof(uint32_t)) != cudaSuccess ||
                    cudaMalloc(&ctx->d_near_q, nc * sizeof(uint32_t)) != cudaSuccess) {
                    return false;
                }
                ctx->cap_near = nc;
            }
            if (static_cast<std::size_t>(h_counts[1]) > ctx->cap_mid) {
                cudaFree(ctx->d_mid_p);
                cudaFree(ctx->d_mid_q);
                ctx->d_mid_p = nullptr;
                ctx->d_mid_q = nullptr;
                ctx->cap_mid = 0;
                const std::size_t mc = static_cast<std::size_t>(h_counts[1]);
                if (cudaMalloc(&ctx->d_mid_p, mc * sizeof(uint32_t)) != cudaSuccess ||
                    cudaMalloc(&ctx->d_mid_q, mc * sizeof(uint32_t)) != cudaSuccess) {
                    return false;
                }
                ctx->cap_mid = mc;
            }
            if (cudaMemsetAsync(ctx->d_counts, 0, 2 * sizeof(uint32_t),
                                ctx->stream) != cudaSuccess) {
                return false;
            }
            kernel_fd_collect_near_mid<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, sym_flag,
                ctx->near_ratio, ctx->mid_ratio,
                ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h, ctx->d_b_cnt,
                ctx->d_counts, ctx->d_near_p, ctx->d_near_q, ctx->cap_near,
                ctx->d_mid_p, ctx->d_mid_q, ctx->cap_mid);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        if (h_counts[1] > 0) {
            const TriTierDev& tm = ctx->tiers[1];
            const unsigned int thr = 256u;
            const unsigned int blk = static_cast<unsigned int>(
                (static_cast<std::size_t>(h_counts[1]) + thr - 1u) / thr);
            kernel_fd_mid_pairs<<<blk, thr, 0, ctx->stream>>>(
                ctx->d_mid_p, ctx->d_mid_q, static_cast<std::size_t>(h_counts[1]),
                sym_flag, tm.n_pts, k_wave, inv_4pi, ca_pod, cb_pod,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tm.d_px, tm.d_py, tm.d_pz, tm.d_aw, tm.d_fx, tm.d_fy, tm.d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_Z);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        if (h_counts[0] > 0) {
            const TriTierDev& tn = ctx->tiers[0];
            const unsigned int thr = 256u;
            const unsigned int blk = static_cast<unsigned int>(
                (static_cast<std::size_t>(h_counts[0]) + thr - 1u) / thr);
            kernel_fd_near_pairs<<<blk, thr, 0, ctx->stream>>>(
                ctx->d_near_p, ctx->d_near_q, static_cast<std::size_t>(h_counts[0]),
                sym_flag, tn.n_pts, k_wave, inv_4pi, ca_pod, cb_pod,
                ctx->d_v0x, ctx->d_v0y, ctx->d_v0z,
                ctx->d_v1x, ctx->d_v1y, ctx->d_v1z,
                ctx->d_v2x, ctx->d_v2y, ctx->d_v2z,
                ctx->d_nx, ctx->d_ny, ctx->d_nz,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div, ctx->d_b_coeff,
                ctx->d_b_vfx, ctx->d_b_vfy, ctx->d_b_vfz,
                tn.d_px, tn.d_py, tn.d_pz, tn.d_aw, tn.d_fx, tn.d_fy, tn.d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_Z);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }

    if (h_Z_out) {
        if (cudaMemcpyAsync(h_Z_out, d_Z, elems * sizeof(CplxPod),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(ctx->stream) == cudaSuccess;
}

bool CudaRwgAssembler::add_triplets(Complex* d_Z_ext,
                                    const MatrixTriplet* h_triplets,
                                    std::size_t n_triplets) {
    if (!impl_ || !d_Z_ext) return false;
    if (n_triplets == 0) return true;
    if (!h_triplets) return false;

    Impl* ctx = impl_.get();
    CplxPod* d_Z = reinterpret_cast<CplxPod*>(d_Z_ext);
    constexpr std::size_t kChunkCap = 262144u;
    const std::size_t want = (n_triplets < kChunkCap) ? n_triplets : kChunkCap;
    if (want > ctx->d_trip_cap) {
        if (ctx->d_trip) {
            cudaFree(ctx->d_trip);
            ctx->d_trip = nullptr;
            ctx->d_trip_cap = 0;
        }
        if (cudaMalloc(&ctx->d_trip, want * sizeof(MatrixTriplet)) != cudaSuccess) {
            return false;
        }
        ctx->d_trip_cap = want;
    }

    std::size_t off = 0;
    while (off < n_triplets) {
        std::size_t cnt = n_triplets - off;
        if (cnt > ctx->d_trip_cap) cnt = ctx->d_trip_cap;
        if (cudaMemcpyAsync(ctx->d_trip, h_triplets + off,
                            cnt * sizeof(MatrixTriplet),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return false;
        }
        const unsigned int thr = 256u;
        const unsigned int blk =
            static_cast<unsigned int>((cnt + thr - 1u) / thr);
        kernel_fd_add_triplets<<<blk, thr, 0, ctx->stream>>>(ctx->d_trip, cnt, d_Z);
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            return false;
        }
        off += cnt;
    }
    return true;
}

}  // namespace fd_em

#endif  // EM_ENABLE_CUDA
