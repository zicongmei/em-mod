#include "mod_em/assemble_cuda.hpp"

#ifdef LINALG_HAVE_CUDA

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mod_em {

namespace {

constexpr int kAsmMaxTriB = 4;
constexpr int kAsmTile = 16;
constexpr int kAsmMaxFarQ = 7;

__host__ __device__ constexpr Real R(double v) noexcept {
    return static_cast<Real>(v);
}

#if LINALG_USE_FLOAT
constexpr float kAsmPi = 3.14159265358979323846f;
__device__ static __forceinline__ float td_dev_sqrt(float x) { return sqrtf(x); }
__device__ static __forceinline__ float td_dev_exp(float x) { return expf(x); }
__device__ static __forceinline__ float td_dev_expm1(float x) { return expm1f(x); }
__device__ static __forceinline__ float td_dev_log(float x) { return logf(x); }
__device__ static __forceinline__ float td_dev_fabs(float x) { return fabsf(x); }
__device__ static __forceinline__ float td_dev_atan2(float y, float x) { return atan2f(y, x); }
__device__ static __forceinline__ float td_dev_fmax(float a, float b) { return fmaxf(a, b); }
#else
constexpr double kAsmPi = 3.14159265358979323846;
__device__ static __forceinline__ double td_dev_sqrt(double x) { return sqrt(x); }
__device__ static __forceinline__ double td_dev_exp(double x) { return exp(x); }
__device__ static __forceinline__ double td_dev_expm1(double x) { return expm1(x); }
__device__ static __forceinline__ double td_dev_log(double x) { return log(x); }
__device__ static __forceinline__ double td_dev_fabs(double x) { return fabs(x); }
__device__ static __forceinline__ double td_dev_atan2(double y, double x) { return atan2(y, x); }
__device__ static __forceinline__ double td_dev_fmax(double a, double b) { return fmax(a, b); }
#endif

__device__ static __forceinline__ void td_dev_atomic_add(Real* addr, Real val) {
#if !LINALG_USE_FLOAT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)
    auto* ull = reinterpret_cast<unsigned long long int*>(addr);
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

__device__ static __forceinline__ void td_dev_add_ab(
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ col_map,
    std::size_t lld,
    Real* __restrict__ d_A,
    Real* __restrict__ d_B,
    int m, int n, Real da, Real db) {
    const int lr = row_map[m];
    const int lc = col_map[n];
    if (lr >= 0 && lc >= 0) {
        const std::size_t idx =
            static_cast<std::size_t>(lc) * lld + static_cast<std::size_t>(lr);
        td_dev_atomic_add(d_A + idx, da);
        td_dev_atomic_add(d_B + idx, db);
    }
}

__device__ static __forceinline__ void td_dev_scatter_sym(
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ col_map,
    std::size_t lld,
    Real* __restrict__ d_A,
    Real* __restrict__ d_B,
    int m, int n, Real da, Real db) {
    td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
    if (m != n) {
        td_dev_add_ab(row_map, col_map, lld, d_A, d_B, n, m, da, db);
    }
}

__device__ static __forceinline__ void td_dev_scatter_pair_both(
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ col_map,
    std::size_t lld,
    Real* __restrict__ d_A,
    Real* __restrict__ d_B,
    int m, int n, Real da, Real db) {
    if (m == n) {
        td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, m,
                      R(2.0) * da, R(2.0) * db);
    } else {
        td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
        td_dev_add_ab(row_map, col_map, lld, d_A, d_B, n, m, da, db);
    }
}

__device__ static __forceinline__ Real td_dev_safe_log_ratio(
    Real R0_sq, Real lm, Real lp, Real Rm, Real Rp) {
    if (lm >= R(0.0)) {
        return td_dev_log((Rp + lp) / (Rm + lm));
    }
    if (lp <= R(0.0)) {
        return td_dev_log((Rm - lm) / (Rp - lp));
    }
    return td_dev_log(((Rp + lp) * (Rm - lm)) / R0_sq);
}

// Analytical Wilton 1/R triangle potential integrals:
//   *out_Ib  = int_T (1 / R) dS'
//   *out_Ia* = int_T (r' - r) / R dS'  (so Ia + (r - v_free) * Ib = int_T (r' - v_free) / R dS')
__device__ static void td_dev_wilton_tri(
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
    if (crx * nx + cry * ny + crz * nz < R(0.0)) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    const Real vx[3] = {v0x, v1x, v2x};
    const Real vy[3] = {v0y, v1y, v2y};
    const Real vz[3] = {v0z, v1z, v2z};

    const Real d = (rx - v0x) * nx + (ry - v0y) * ny + (rz - v0z) * nz;
    const Real ad = td_dev_fabs(d);
    const Real rpx = rx - nx * d;
    const Real rpy = ry - ny * d;
    const Real rpz = rz - nz * d;

    Real Ib = R(0.0);
    Real iax = R(0.0), iay = R(0.0), iaz = R(0.0);

#if LINALG_USE_FLOAT
    const Real r0_tol_fac = R(1e-12);
    const Real lin_tol_fac = R(1e-6);
#else
    const Real r0_tol_fac = R(1e-28);
    const Real lin_tol_fac = R(1e-15);
#endif

    for (int e = 0; e < 3; ++e) {
        const int e2 = (e == 2) ? 0 : (e + 1);
        const Real vmx = vx[e], vmy = vy[e], vmz = vz[e];
        const Real vpx = vx[e2], vpy = vy[e2], vpz = vz[e2];
        const Real ex = vpx - vmx, ey = vpy - vmy, ez = vpz - vmz;
        const Real L = td_dev_sqrt(ex * ex + ey * ey + ez * ez);
        if (L <= R(0.0)) continue;

        const Real invL = R(1.0) / L;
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
        const Real Rm = td_dev_sqrt(R0_sq + lm * lm);
        const Real Rp = td_dev_sqrt(R0_sq + lp * lp);

        Real f2 = R(0.0);
        Real f3 = R(0.0);
        const Real tol_sq = r0_tol_fac * L * L;
        if (R0_sq > tol_sq) {
            f2 = td_dev_safe_log_ratio(R0_sq, lm, lp, Rm, Rp);
            if (ad > lin_tol_fac * L && td_dev_fabs(P0) > lin_tol_fac * L) {
                const Real t_p = td_dev_atan2(P0 * lp, R0_sq + ad * Rp);
                const Real t_m = td_dev_atan2(P0 * lm, R0_sq + ad * Rm);
                f3 = t_p - t_m;
            }
            Ib += P0 * f2 - ad * f3;
        }

        const Real coeff = R(0.5) * (R0_sq * f2 + lp * Rp - lm * Rm);
        iax += coeff * ux;
        iay += coeff * uy;
        iaz += coeff * uz;
    }

    *out_Ib = Ib;
    *out_Iax = iax - nx * (d * Ib);
    *out_Iay = iay - ny * (d * Ib);
    *out_Iaz = iaz - nz * (d * Ib);
}

__device__ static __forceinline__ Real td_dev_yukawa_smooth(Real dist, Real kappa) {
    const Real x = kappa * dist;
#if LINALG_USE_FLOAT
    const Real x_tol = R(1e-2);
#else
    const Real x_tol = R(1e-4);
#endif
    if (x < x_tol) {
        const Real poly =
            R(1.0) +
            x * (R(-0.5) +
                 x * (R(1.0 / 6.0) +
                      x * (R(-1.0 / 24.0) + x * R(1.0 / 120.0))));
        return -kappa * poly;
    }
    return td_dev_expm1(-x) / dist;
}

struct TriTierDev {
    int n_pts = 0;
    Real* d_px = nullptr;
    Real* d_py = nullptr;
    Real* d_pz = nullptr;
    Real* d_aw = nullptr;
    Real* d_fx = nullptr;  // [nt * kAsmMaxTriB * n_pts]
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
        d_px = d_py = d_pz = d_aw = nullptr;
        d_fx = d_fy = d_fz = nullptr;
        n_pts = 0;
    }
};

// 16x16 shared-memory tiled far-tier kernel (nq_far <= kAsmMaxFarQ).
// Computes tier-2 (far) pairs immediately and collects tier-0 (near) and
// tier-1 (mid) pairs into compact GPU lists in a single pass.
__global__ void kernel_td_far_tiled(
    const std::uint32_t* __restrict__ r_list, std::size_t n_r,
    const std::uint32_t* __restrict__ c_list, std::size_t n_c,
    int symmetric_upper,
    int nq,
    Real kappa,
    Real inv_4pi,
    Real near_ratio,
    Real mid_ratio,
    const Real* __restrict__ cx,
    const Real* __restrict__ cy,
    const Real* __restrict__ cz,
    const Real* __restrict__ tri_h,
    const std::uint8_t* __restrict__ b_cnt,
    const std::int32_t* __restrict__ b_idx,
    const Real* __restrict__ b_div,
    const Real* __restrict__ px,
    const Real* __restrict__ py,
    const Real* __restrict__ pz,
    const Real* __restrict__ aw,
    const Real* __restrict__ fx,
    const Real* __restrict__ fy,
    const Real* __restrict__ fz,
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ col_map,
    std::size_t lld,
    Real* __restrict__ d_A,
    Real* __restrict__ d_B,
    std::uint32_t* __restrict__ d_counts,
    std::uint32_t* __restrict__ d_near_p,
    std::uint32_t* __restrict__ d_near_q,
    std::size_t cap_near,
    std::uint32_t* __restrict__ d_mid_p,
    std::uint32_t* __restrict__ d_mid_q,
    std::size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;

    const int ty = static_cast<int>(threadIdx.y);
    const int tx = static_cast<int>(threadIdx.x);
    const std::size_t ri =
        static_cast<std::size_t>(blockIdx.y) * kAsmTile + static_cast<std::size_t>(ty);
    const std::size_t ci =
        static_cast<std::size_t>(blockIdx.x) * kAsmTile + static_cast<std::size_t>(tx);

    __shared__ std::uint32_t s_p[kAsmTile];
    __shared__ std::uint32_t s_q[kAsmTile];
    __shared__ Real s_pcx[kAsmTile], s_pcy[kAsmTile], s_pcz[kAsmTile], s_ph[kAsmTile];
    __shared__ Real s_qcx[kAsmTile], s_qcy[kAsmTile], s_qcz[kAsmTile], s_qh[kAsmTile];
    __shared__ std::uint8_t s_pcnt[kAsmTile], s_qcnt[kAsmTile];
    __shared__ std::int32_t s_pidx[kAsmTile][kAsmMaxTriB];
    __shared__ std::int32_t s_qidx[kAsmTile][kAsmMaxTriB];
    __shared__ Real s_pdiv[kAsmTile][kAsmMaxTriB];
    __shared__ Real s_qdiv[kAsmTile][kAsmMaxTriB];
    __shared__ Real s_ppx[kAsmTile][kAsmMaxFarQ];
    __shared__ Real s_ppy[kAsmTile][kAsmMaxFarQ];
    __shared__ Real s_ppz[kAsmTile][kAsmMaxFarQ];
    __shared__ Real s_paw[kAsmTile][kAsmMaxFarQ];
    __shared__ Real s_qpx[kAsmTile][kAsmMaxFarQ];
    __shared__ Real s_qpy[kAsmTile][kAsmMaxFarQ];
    __shared__ Real s_qpz[kAsmTile][kAsmMaxFarQ];
    __shared__ Real s_qaw[kAsmTile][kAsmMaxFarQ];
    __shared__ Real s_pfx[kAsmTile][kAsmMaxTriB][kAsmMaxFarQ];
    __shared__ Real s_pfy[kAsmTile][kAsmMaxTriB][kAsmMaxFarQ];
    __shared__ Real s_pfz[kAsmTile][kAsmMaxTriB][kAsmMaxFarQ];
    __shared__ Real s_qfx[kAsmTile][kAsmMaxTriB][kAsmMaxFarQ];
    __shared__ Real s_qfy[kAsmTile][kAsmMaxTriB][kAsmMaxFarQ];
    __shared__ Real s_qfz[kAsmTile][kAsmMaxTriB][kAsmMaxFarQ];

    if (tx == 0 && ri < n_r) {
        const std::uint32_t p = r_list[ri];
        s_p[ty] = p;
        s_pcx[ty] = cx[p];
        s_pcy[ty] = cy[p];
        s_pcz[ty] = cz[p];
        s_ph[ty] = tri_h[p];
        const std::uint8_t cnt = b_cnt[p];
        s_pcnt[ty] = cnt;
        for (int im = 0; im < cnt; ++im) {
            const std::size_t slot =
                static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im);
            s_pidx[ty][im] = b_idx[slot];
            s_pdiv[ty][im] = b_div[slot];
            const std::size_t fbase = slot * static_cast<std::size_t>(nq);
            for (int a = 0; a < nq; ++a) {
                s_pfx[ty][im][a] = fx[fbase + static_cast<std::size_t>(a)];
                s_pfy[ty][im][a] = fy[fbase + static_cast<std::size_t>(a)];
                s_pfz[ty][im][a] = fz[fbase + static_cast<std::size_t>(a)];
            }
        }
        const std::size_t pbase = static_cast<std::size_t>(p) * static_cast<std::size_t>(nq);
        for (int a = 0; a < nq; ++a) {
            s_ppx[ty][a] = px[pbase + static_cast<std::size_t>(a)];
            s_ppy[ty][a] = py[pbase + static_cast<std::size_t>(a)];
            s_ppz[ty][a] = pz[pbase + static_cast<std::size_t>(a)];
            s_paw[ty][a] = aw[pbase + static_cast<std::size_t>(a)];
        }
    }
    if (ty == 0 && ci < n_c) {
        const std::uint32_t q = c_list[ci];
        s_q[tx] = q;
        s_qcx[tx] = cx[q];
        s_qcy[tx] = cy[q];
        s_qcz[tx] = cz[q];
        s_qh[tx] = tri_h[q];
        const std::uint8_t cnt = b_cnt[q];
        s_qcnt[tx] = cnt;
        for (int in = 0; in < cnt; ++in) {
            const std::size_t slot =
                static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in);
            s_qidx[tx][in] = b_idx[slot];
            s_qdiv[tx][in] = b_div[slot];
            const std::size_t fbase = slot * static_cast<std::size_t>(nq);
            for (int b = 0; b < nq; ++b) {
                s_qfx[tx][in][b] = fx[fbase + static_cast<std::size_t>(b)];
                s_qfy[tx][in][b] = fy[fbase + static_cast<std::size_t>(b)];
                s_qfz[tx][in][b] = fz[fbase + static_cast<std::size_t>(b)];
            }
        }
        const std::size_t qbase = static_cast<std::size_t>(q) * static_cast<std::size_t>(nq);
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

    const std::uint32_t p = s_p[ty];
    const std::uint32_t q = s_q[tx];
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
        const Real d = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const Real h = td_dev_fmax(s_ph[ty], s_qh[tx]);
        if (d < near_ratio * h) tier = 0;
        else if (d < mid_ratio * h) tier = 1;
    }

    if (tier == 0) {
        const std::uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if (static_cast<std::size_t>(slot) < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
        return;
    }
    if (tier == 1) {
        const std::uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if (static_cast<std::size_t>(slot) < cap_mid) {
            d_mid_p[slot] = p;
            d_mid_q[slot] = q;
        }
        return;
    }

    Real pa[kAsmMaxTriB * kAsmMaxTriB];
    #pragma unroll
    for (int k = 0; k < kAsmMaxTriB * kAsmMaxTriB; ++k) pa[k] = R(0.0);
    Real g_sum = R(0.0);

    for (int a = 0; a < nq; ++a) {
        const Real rax = s_ppx[ty][a];
        const Real ray = s_ppy[ty][a];
        const Real raz = s_ppz[ty][a];
        const Real wa = s_paw[ty][a] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const Real dx = rax - s_qpx[tx][bp];
            const Real dy = ray - s_qpy[tx][bp];
            const Real dz = raz - s_qpz[tx][bp];
            const Real dist = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const Real gw = wa * s_qaw[tx][bp] * td_dev_exp(-kappa * dist) / dist;
            g_sum += gw;
            for (int im = 0; im < np_b; ++im) {
                const Real fmx = s_pfx[ty][im][a];
                const Real fmy = s_pfy[ty][im][a];
                const Real fmz = s_pfz[ty][im][a];
                for (int in = 0; in < nq_b; ++in) {
                    const Real fdot = fmx * s_qfx[tx][in][bp] +
                                      fmy * s_qfy[tx][in][bp] +
                                      fmz * s_qfz[tx][in][bp];
                    pa[im * kAsmMaxTriB + in] += gw * fdot;
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const int m = s_pidx[ty][im];
        const Real dm = s_pdiv[ty][im];
        for (int in = 0; in < nq_b; ++in) {
            const int n = s_qidx[tx][in];
            const Real da = pa[im * kAsmMaxTriB + in];
            const Real db = g_sum * dm * s_qdiv[tx][in];
            if (symmetric_upper) {
                td_dev_scatter_pair_both(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            } else {
                td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            }
        }
    }
}

// Global-memory fallback for custom quad_tri_far > kAsmMaxFarQ.
__global__ void kernel_td_far_global(
    const std::uint32_t* __restrict__ r_list, std::size_t n_r,
    const std::uint32_t* __restrict__ c_list, std::size_t n_c,
    int symmetric_upper,
    int nq,
    Real kappa,
    Real inv_4pi,
    Real near_ratio,
    Real mid_ratio,
    const Real* __restrict__ cx,
    const Real* __restrict__ cy,
    const Real* __restrict__ cz,
    const Real* __restrict__ tri_h,
    const std::uint8_t* __restrict__ b_cnt,
    const std::int32_t* __restrict__ b_idx,
    const Real* __restrict__ b_div,
    const Real* __restrict__ px,
    const Real* __restrict__ py,
    const Real* __restrict__ pz,
    const Real* __restrict__ aw,
    const Real* __restrict__ fx,
    const Real* __restrict__ fy,
    const Real* __restrict__ fz,
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ col_map,
    std::size_t lld,
    Real* __restrict__ d_A,
    Real* __restrict__ d_B,
    std::uint32_t* __restrict__ d_counts,
    std::uint32_t* __restrict__ d_near_p,
    std::uint32_t* __restrict__ d_near_q,
    std::size_t cap_near,
    std::uint32_t* __restrict__ d_mid_p,
    std::uint32_t* __restrict__ d_mid_q,
    std::size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;
    const std::size_t ri =
        static_cast<std::size_t>(blockIdx.y) * blockDim.y + static_cast<std::size_t>(threadIdx.y);
    const std::size_t ci =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    if (ri >= n_r || ci >= n_c) return;
    if (symmetric_upper && ri > ci) return;

    const std::uint32_t p = r_list[ri];
    const std::uint32_t q = c_list[ci];
    const int np_b = static_cast<int>(b_cnt[p]);
    const int nq_b = static_cast<int>(b_cnt[q]);
    if (np_b == 0 || nq_b == 0) return;

    int tier = 2;
    if (p == q) {
        tier = 0;
    } else {
        const Real dx = cx[p] - cx[q];
        const Real dy = cy[p] - cy[q];
        const Real dz = cz[p] - cz[q];
        const Real d = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const Real h = td_dev_fmax(tri_h[p], tri_h[q]);
        if (d < near_ratio * h) tier = 0;
        else if (d < mid_ratio * h) tier = 1;
    }

    if (tier == 0) {
        const std::uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if (static_cast<std::size_t>(slot) < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
        return;
    }
    if (tier == 1) {
        const std::uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if (static_cast<std::size_t>(slot) < cap_mid) {
            d_mid_p[slot] = p;
            d_mid_q[slot] = q;
        }
        return;
    }

    Real pa[kAsmMaxTriB * kAsmMaxTriB];
    #pragma unroll
    for (int k = 0; k < kAsmMaxTriB * kAsmMaxTriB; ++k) pa[k] = R(0.0);
    Real g_sum = R(0.0);

    const std::size_t pbase = static_cast<std::size_t>(p) * static_cast<std::size_t>(nq);
    const std::size_t qbase = static_cast<std::size_t>(q) * static_cast<std::size_t>(nq);
    for (int a = 0; a < nq; ++a) {
        const Real rax = px[pbase + static_cast<std::size_t>(a)];
        const Real ray = py[pbase + static_cast<std::size_t>(a)];
        const Real raz = pz[pbase + static_cast<std::size_t>(a)];
        const Real wa = aw[pbase + static_cast<std::size_t>(a)] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const Real dx = rax - px[qbase + static_cast<std::size_t>(bp)];
            const Real dy = ray - py[qbase + static_cast<std::size_t>(bp)];
            const Real dz = raz - pz[qbase + static_cast<std::size_t>(bp)];
            const Real dist = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const Real gw =
                wa * aw[qbase + static_cast<std::size_t>(bp)] * td_dev_exp(-kappa * dist) / dist;
            g_sum += gw;
            for (int im = 0; im < np_b; ++im) {
                const std::size_t fp =
                    (static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im)) *
                        static_cast<std::size_t>(nq) +
                    static_cast<std::size_t>(a);
                const Real fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const std::size_t fq =
                        (static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in)) *
                            static_cast<std::size_t>(nq) +
                        static_cast<std::size_t>(bp);
                    pa[im * kAsmMaxTriB + in] += gw * (fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq]);
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const std::size_t ps =
            static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im);
        const int m = b_idx[ps];
        const Real dm = b_div[ps];
        for (int in = 0; in < nq_b; ++in) {
            const std::size_t qs =
                static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in);
            const int n = b_idx[qs];
            const Real da = pa[im * kAsmMaxTriB + in];
            const Real db = g_sum * dm * b_div[qs];
            if (symmetric_upper) {
                td_dev_scatter_pair_both(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            } else {
                td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            }
        }
    }
}

// Re-collection kernel triggered only if initial near/mid pair buffer overflowed.
__global__ void kernel_td_collect_near_mid(
    const std::uint32_t* __restrict__ r_list, std::size_t n_r,
    const std::uint32_t* __restrict__ c_list, std::size_t n_c,
    int symmetric_upper,
    Real near_ratio,
    Real mid_ratio,
    const Real* __restrict__ cx,
    const Real* __restrict__ cy,
    const Real* __restrict__ cz,
    const Real* __restrict__ tri_h,
    const std::uint8_t* __restrict__ b_cnt,
    std::uint32_t* __restrict__ d_counts,
    std::uint32_t* __restrict__ d_near_p,
    std::uint32_t* __restrict__ d_near_q,
    std::size_t cap_near,
    std::uint32_t* __restrict__ d_mid_p,
    std::uint32_t* __restrict__ d_mid_q,
    std::size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;
    const std::size_t ri =
        static_cast<std::size_t>(blockIdx.y) * blockDim.y + static_cast<std::size_t>(threadIdx.y);
    const std::size_t ci =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    if (ri >= n_r || ci >= n_c) return;
    if (symmetric_upper && ri > ci) return;

    const std::uint32_t p = r_list[ri];
    const std::uint32_t q = c_list[ci];
    if (b_cnt[p] == 0 || b_cnt[q] == 0) return;

    if (p == q) {
        const std::uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if (static_cast<std::size_t>(slot) < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
        return;
    }
    const Real dx = cx[p] - cx[q];
    const Real dy = cy[p] - cy[q];
    const Real dz = cz[p] - cz[q];
    const Real d = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
    const Real h = td_dev_fmax(tri_h[p], tri_h[q]);
    if (d < near_ratio * h) {
        const std::uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if (static_cast<std::size_t>(slot) < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
    } else if (d < mid_ratio * h) {
        const std::uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if (static_cast<std::size_t>(slot) < cap_mid) {
            d_mid_p[slot] = p;
            d_mid_q[slot] = q;
        }
    }
}

// Tier 1 (mid) homogeneous pair kernel with canonical orientation p_canon = min(p, q).
__global__ void kernel_td_mid_pairs(
    const std::uint32_t* __restrict__ pair_p,
    const std::uint32_t* __restrict__ pair_q,
    std::size_t n_pairs,
    int symmetric_upper,
    int nq,
    Real kappa,
    Real inv_4pi,
    const std::uint8_t* __restrict__ b_cnt,
    const std::int32_t* __restrict__ b_idx,
    const Real* __restrict__ b_div,
    const Real* __restrict__ px,
    const Real* __restrict__ py,
    const Real* __restrict__ pz,
    const Real* __restrict__ aw,
    const Real* __restrict__ fx,
    const Real* __restrict__ fy,
    const Real* __restrict__ fz,
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ col_map,
    std::size_t lld,
    Real* __restrict__ d_A,
    Real* __restrict__ d_B) {
    const std::size_t pid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (pid >= n_pairs) return;

    const std::uint32_t p_orig = pair_p[pid];
    const std::uint32_t q_orig = pair_q[pid];
    const int swapped = (!symmetric_upper && p_orig > q_orig) ? 1 : 0;
    const std::uint32_t p = swapped ? q_orig : p_orig;
    const std::uint32_t q = swapped ? p_orig : q_orig;
    const int np_b = static_cast<int>(b_cnt[p]);
    const int nq_b = static_cast<int>(b_cnt[q]);

    Real pa[kAsmMaxTriB * kAsmMaxTriB];
    #pragma unroll
    for (int k = 0; k < kAsmMaxTriB * kAsmMaxTriB; ++k) pa[k] = R(0.0);
    Real g_sum = R(0.0);

    const std::size_t pbase = static_cast<std::size_t>(p) * static_cast<std::size_t>(nq);
    const std::size_t qbase = static_cast<std::size_t>(q) * static_cast<std::size_t>(nq);
    for (int a = 0; a < nq; ++a) {
        const Real rax = px[pbase + static_cast<std::size_t>(a)];
        const Real ray = py[pbase + static_cast<std::size_t>(a)];
        const Real raz = pz[pbase + static_cast<std::size_t>(a)];
        const Real wa = aw[pbase + static_cast<std::size_t>(a)] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const Real dx = rax - px[qbase + static_cast<std::size_t>(bp)];
            const Real dy = ray - py[qbase + static_cast<std::size_t>(bp)];
            const Real dz = raz - pz[qbase + static_cast<std::size_t>(bp)];
            const Real dist = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const Real gw =
                wa * aw[qbase + static_cast<std::size_t>(bp)] * td_dev_exp(-kappa * dist) / dist;
            g_sum += gw;
            for (int im = 0; im < np_b; ++im) {
                const std::size_t fp =
                    (static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im)) *
                        static_cast<std::size_t>(nq) +
                    static_cast<std::size_t>(a);
                const Real fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const std::size_t fq =
                        (static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in)) *
                            static_cast<std::size_t>(nq) +
                        static_cast<std::size_t>(bp);
                    pa[im * kAsmMaxTriB + in] += gw * (fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq]);
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const std::size_t ps =
            static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im);
        const int m = b_idx[ps];
        const Real dm = b_div[ps];
        for (int in = 0; in < nq_b; ++in) {
            const std::size_t qs =
                static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in);
            const int n = b_idx[qs];
            const Real da = pa[im * kAsmMaxTriB + in];
            const Real db = g_sum * dm * b_div[qs];
            if (symmetric_upper) {
                td_dev_scatter_pair_both(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            } else if (swapped) {
                td_dev_add_ab(row_map, col_map, lld, d_A, d_B, n, m, da, db);
            } else {
                td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            }
        }
    }
}

// Tier 0 (near + self): analytical Wilton 1/R + smooth Yukawa remainder with
// canonical orientation p_canon = min(p, q), q_canon = max(p, q) for machine-exact symmetry.
__global__ void kernel_td_near_pairs(
    const std::uint32_t* __restrict__ pair_p,
    const std::uint32_t* __restrict__ pair_q,
    std::size_t n_pairs,
    int symmetric_upper,
    int nq,
    Real kappa,
    Real inv_4pi,
    const Real* __restrict__ v0x, const Real* __restrict__ v0y, const Real* __restrict__ v0z,
    const Real* __restrict__ v1x, const Real* __restrict__ v1y, const Real* __restrict__ v1z,
    const Real* __restrict__ v2x, const Real* __restrict__ v2y, const Real* __restrict__ v2z,
    const Real* __restrict__ nx,  const Real* __restrict__ ny,  const Real* __restrict__ nz,
    const std::uint8_t* __restrict__ b_cnt,
    const std::int32_t* __restrict__ b_idx,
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
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ col_map,
    std::size_t lld,
    Real* __restrict__ d_A,
    Real* __restrict__ d_B) {
    const std::size_t pid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (pid >= n_pairs) return;

    const std::uint32_t p_orig = pair_p[pid];
    const std::uint32_t q_orig = pair_q[pid];
    // Canonical Wilton orientation (outer on min(p,q), analytical on max(p,q))
    // guarantees exact symmetry matching CPU p <= q assembly.
    const int swapped = (!symmetric_upper && p_orig > q_orig) ? 1 : 0;
    const std::uint32_t p = swapped ? q_orig : p_orig;
    const std::uint32_t q = swapped ? p_orig : q_orig;
    const int np_b = static_cast<int>(b_cnt[p]);
    const int nq_b = static_cast<int>(b_cnt[q]);

    Real pa[kAsmMaxTriB * kAsmMaxTriB];
    Real pb[kAsmMaxTriB * kAsmMaxTriB];
    #pragma unroll
    for (int k = 0; k < kAsmMaxTriB * kAsmMaxTriB; ++k) {
        pa[k] = R(0.0);
        pb[k] = R(0.0);
    }

    const Real qv0x = v0x[q], qv0y = v0y[q], qv0z = v0z[q];
    const Real qv1x = v1x[q], qv1y = v1y[q], qv1z = v1z[q];
    const Real qv2x = v2x[q], qv2y = v2y[q], qv2z = v2z[q];
    const Real qnx = nx[q], qny = ny[q], qnz = nz[q];

    const std::size_t pbase = static_cast<std::size_t>(p) * static_cast<std::size_t>(nq);
    const std::size_t qbase = static_cast<std::size_t>(q) * static_cast<std::size_t>(nq);

    Real g_smooth_sum = R(0.0);
    Real ib_w_sum = R(0.0);

    for (int a = 0; a < nq; ++a) {
        const Real rax = px[pbase + static_cast<std::size_t>(a)];
        const Real ray = py[pbase + static_cast<std::size_t>(a)];
        const Real raz = pz[pbase + static_cast<std::size_t>(a)];
        const Real wa = aw[pbase + static_cast<std::size_t>(a)];

        Real Ib = R(0.0), iax = R(0.0), iay = R(0.0), iaz = R(0.0);
        td_dev_wilton_tri(rax, ray, raz,
                          qv0x, qv0y, qv0z, qv1x, qv1y, qv1z, qv2x, qv2y, qv2z,
                          qnx, qny, qnz, &Ib, &iax, &iay, &iaz);
        Ib *= inv_4pi;
        iax *= inv_4pi;
        iay *= inv_4pi;
        iaz *= inv_4pi;
        ib_w_sum += wa * Ib;

        for (int im = 0; im < np_b; ++im) {
            const std::size_t fp =
                (static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im)) *
                    static_cast<std::size_t>(nq) +
                static_cast<std::size_t>(a);
            const Real fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
            for (int in = 0; in < nq_b; ++in) {
                const std::size_t qb =
                    static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in);
                const Real cn = b_coeff[qb];
                const Real ivx = (iax + (rax - b_vfx[qb]) * Ib) * cn;
                const Real ivy = (iay + (ray - b_vfy[qb]) * Ib) * cn;
                const Real ivz = (iaz + (raz - b_vfz[qb]) * Ib) * cn;
                pa[im * kAsmMaxTriB + in] += wa * (fmx * ivx + fmy * ivy + fmz * ivz);
            }
        }

        const Real wa_inv4pi = wa * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const Real dx = rax - px[qbase + static_cast<std::size_t>(bp)];
            const Real dy = ray - py[qbase + static_cast<std::size_t>(bp)];
            const Real dz = raz - pz[qbase + static_cast<std::size_t>(bp)];
            const Real dist = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const Real gw = wa_inv4pi * aw[qbase + static_cast<std::size_t>(bp)] *
                            td_dev_yukawa_smooth(dist, kappa);
            g_smooth_sum += gw;
            for (int im = 0; im < np_b; ++im) {
                const std::size_t fp =
                    (static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im)) *
                        static_cast<std::size_t>(nq) +
                    static_cast<std::size_t>(a);
                const Real fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const std::size_t fq =
                        (static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in)) *
                            static_cast<std::size_t>(nq) +
                        static_cast<std::size_t>(bp);
                    pa[im * kAsmMaxTriB + in] += gw * (fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq]);
                }
            }
        }
    }

    const Real b_scalar = ib_w_sum + g_smooth_sum;
    for (int im = 0; im < np_b; ++im) {
        const Real dm =
            b_div[static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im)];
        for (int in = 0; in < nq_b; ++in) {
            const Real dn =
                b_div[static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in)];
            pb[im * kAsmMaxTriB + in] = b_scalar * dm * dn;
        }
    }

    if (p == q) {
        for (int im = 0; im < np_b; ++im) {
            const int m =
                b_idx[static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im)];
            for (int in = im; in < nq_b; ++in) {
                const int n =
                    b_idx[static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in)];
                const Real da =
                    R(0.5) * (pa[im * kAsmMaxTriB + in] + pa[in * kAsmMaxTriB + im]);
                const Real db =
                    R(0.5) * (pb[im * kAsmMaxTriB + in] + pb[in * kAsmMaxTriB + im]);
                td_dev_scatter_sym(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            }
        }
    } else {
        for (int im = 0; im < np_b; ++im) {
            const int m =
                b_idx[static_cast<std::size_t>(p) * kAsmMaxTriB + static_cast<std::size_t>(im)];
            for (int in = 0; in < nq_b; ++in) {
                const int n =
                    b_idx[static_cast<std::size_t>(q) * kAsmMaxTriB + static_cast<std::size_t>(in)];
                const Real da = pa[im * kAsmMaxTriB + in];
                const Real db = pb[im * kAsmMaxTriB + in];
                if (symmetric_upper) {
                    td_dev_scatter_pair_both(row_map, col_map, lld, d_A, d_B, m, n, da, db);
                } else if (swapped) {
                    td_dev_add_ab(row_map, col_map, lld, d_A, d_B, n, m, da, db);
                } else {
                    td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
                }
            }
        }
    }
}

__global__ void kernel_td_combine_z(Real* __restrict__ d_A,
                                           const Real* __restrict__ d_B,
                                           std::size_t count,
                                           Real c_a,
                                           Real c_b) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (i >= count) return;
    d_A[i] = c_a * d_A[i] + c_b * d_B[i];
}

template <typename T>
bool alloc_and_upload(T*& d_ptr, const T* h_ptr, std::size_t count) {
    const std::size_t bytes = count * sizeof(T);
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) {
        d_ptr = nullptr;
        return false;
    }
    if (cudaMemcpy(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    return true;
}

}  // namespace

struct CudaRwgAssembler::Impl {
    std::size_t N = 0;
    std::size_t num_tris = 0;
    Real near_ratio = R(2.0);
    Real mid_ratio = R(5.0);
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

    std::uint8_t* d_b_cnt = nullptr;
    std::int32_t* d_b_idx = nullptr;
    Real* d_b_div = nullptr;
    Real* d_b_coeff = nullptr;
    Real* d_b_vfx = nullptr;
    Real* d_b_vfy = nullptr;
    Real* d_b_vfz = nullptr;

    TriTierDev tiers[3];

    std::int32_t* d_row_map = nullptr;
    std::int32_t* d_col_map = nullptr;
    std::uint32_t* d_r_list = nullptr;
    std::uint32_t* d_c_list = nullptr;

    std::uint32_t* d_counts = nullptr;
    std::uint32_t* d_near_p = nullptr;
    std::uint32_t* d_near_q = nullptr;
    std::size_t cap_near = 0;
    std::uint32_t* d_mid_p = nullptr;
    std::uint32_t* d_mid_q = nullptr;
    std::size_t cap_mid = 0;

    Real* d_A_int = nullptr;
    Real* d_B_int = nullptr;
    std::size_t d_int_cap = 0;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_A_int) cudaFree(d_A_int);
        if (d_B_int) cudaFree(d_B_int);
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

CudaRwgAssembler::CudaRwgAssembler(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

CudaRwgAssembler::~CudaRwgAssembler() = default;

std::size_t CudaRwgAssembler::free_vram_bytes() noexcept {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 0;
    }
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return 0;
    }
    return free_b;
}

std::unique_ptr<CudaRwgAssembler> CudaRwgAssembler::try_create(
    const BasisSpace& space,
    const std::array<TriTierDesc, 3>& tiers,
    Real near_ratio,
    Real mid_ratio) {
    const auto& mesh = space.mesh();
    const std::size_t nt = mesh.num_triangles();
    if (nt == 0 || space.num_rwg() == 0) {
        return nullptr;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return nullptr;
    }

    for (std::size_t p = 0; p < nt; ++p) {
        if (space.rwgs_on_triangle(p).size() > static_cast<std::size_t>(kAsmMaxTriB)) {
            return nullptr;  // non-manifold >4 bases/tri: fall back to CPU
        }
    }

    auto impl = std::make_unique<Impl>();
    impl->N = space.size();
    impl->num_tris = nt;
    impl->near_ratio = near_ratio;
    impl->mid_ratio = mid_ratio;

    if (cudaStreamCreate(&impl->stream) != cudaSuccess) {
        return nullptr;
    }

    std::vector<Real> h_cx(nt), h_cy(nt), h_cz(nt), h_tri_h(nt);
    std::vector<Real> h_v0x(nt), h_v0y(nt), h_v0z(nt);
    std::vector<Real> h_v1x(nt), h_v1y(nt), h_v1z(nt);
    std::vector<Real> h_v2x(nt), h_v2y(nt), h_v2z(nt);
    std::vector<Real> h_nx(nt), h_ny(nt), h_nz(nt);
    std::vector<std::uint8_t> h_bcnt(nt, 0u);
    std::vector<std::int32_t> h_bidx(nt * kAsmMaxTriB, 0);
    std::vector<Real> h_bdiv(nt * kAsmMaxTriB, R(0.0));
    std::vector<Real> h_bcoef(nt * kAsmMaxTriB, R(0.0));
    std::vector<Real> h_bvfx(nt * kAsmMaxTriB, R(0.0));
    std::vector<Real> h_bvfy(nt * kAsmMaxTriB, R(0.0));
    std::vector<Real> h_bvfz(nt * kAsmMaxTriB, R(0.0));

    for (std::size_t p = 0; p < nt; ++p) {
        const auto& tri = mesh.triangles()[p];
        h_cx[p] = static_cast<Real>(tri.centroid().x);
        h_cy[p] = static_cast<Real>(tri.centroid().y);
        h_cz[p] = static_cast<Real>(tri.centroid().z);
        h_tri_h[p] = static_cast<Real>(tri.diameter());

        const Vec3& v0 = tri.vertex(0);
        const Vec3& v1 = tri.vertex(1);
        const Vec3& v2 = tri.vertex(2);
        h_v0x[p] = static_cast<Real>(v0.x);
        h_v0y[p] = static_cast<Real>(v0.y);
        h_v0z[p] = static_cast<Real>(v0.z);
        h_v1x[p] = static_cast<Real>(v1.x);
        h_v1y[p] = static_cast<Real>(v1.y);
        h_v1z[p] = static_cast<Real>(v1.z);
        h_v2x[p] = static_cast<Real>(v2.x);
        h_v2y[p] = static_cast<Real>(v2.y);
        h_v2z[p] = static_cast<Real>(v2.z);

        const Vec3& nrm = tri.unit_normal();
        h_nx[p] = static_cast<Real>(nrm.x);
        h_ny[p] = static_cast<Real>(nrm.y);
        h_nz[p] = static_cast<Real>(nrm.z);

        const auto& rwgs = space.rwgs_on_triangle(p);
        h_bcnt[p] = static_cast<std::uint8_t>(rwgs.size());
        for (std::size_t im = 0; im < rwgs.size(); ++im) {
            const std::size_t slot = p * kAsmMaxTriB + im;
            const auto& rwg = space.as_rwg(rwgs[im].basis_id);
            const bool is_plus = rwgs[im].is_plus;
            h_bidx[slot] = static_cast<std::int32_t>(rwgs[im].basis_id);
            h_bdiv[slot] = static_cast<Real>(rwg.divergence(is_plus));
            h_bcoef[slot] = static_cast<Real>(rwg.scale(is_plus));
            const Vec3& vf = rwg.free_vertex(is_plus);
            h_bvfx[slot] = static_cast<Real>(vf.x);
            h_bvfy[slot] = static_cast<Real>(vf.y);
            h_bvfz[slot] = static_cast<Real>(vf.z);
        }
    }

    bool ok =
        alloc_and_upload(impl->d_cx, h_cx.data(), nt) &&
        alloc_and_upload(impl->d_cy, h_cy.data(), nt) &&
        alloc_and_upload(impl->d_cz, h_cz.data(), nt) &&
        alloc_and_upload(impl->d_tri_h, h_tri_h.data(), nt) &&
        alloc_and_upload(impl->d_v0x, h_v0x.data(), nt) &&
        alloc_and_upload(impl->d_v0y, h_v0y.data(), nt) &&
        alloc_and_upload(impl->d_v0z, h_v0z.data(), nt) &&
        alloc_and_upload(impl->d_v1x, h_v1x.data(), nt) &&
        alloc_and_upload(impl->d_v1y, h_v1y.data(), nt) &&
        alloc_and_upload(impl->d_v1z, h_v1z.data(), nt) &&
        alloc_and_upload(impl->d_v2x, h_v2x.data(), nt) &&
        alloc_and_upload(impl->d_v2y, h_v2y.data(), nt) &&
        alloc_and_upload(impl->d_v2z, h_v2z.data(), nt) &&
        alloc_and_upload(impl->d_nx, h_nx.data(), nt) &&
        alloc_and_upload(impl->d_ny, h_ny.data(), nt) &&
        alloc_and_upload(impl->d_nz, h_nz.data(), nt) &&
        alloc_and_upload(impl->d_b_cnt, h_bcnt.data(), nt) &&
        alloc_and_upload(impl->d_b_idx, h_bidx.data(), nt * kAsmMaxTriB) &&
        alloc_and_upload(impl->d_b_div, h_bdiv.data(), nt * kAsmMaxTriB) &&
        alloc_and_upload(impl->d_b_coeff, h_bcoef.data(), nt * kAsmMaxTriB) &&
        alloc_and_upload(impl->d_b_vfx, h_bvfx.data(), nt * kAsmMaxTriB) &&
        alloc_and_upload(impl->d_b_vfy, h_bvfy.data(), nt * kAsmMaxTriB) &&
        alloc_and_upload(impl->d_b_vfz, h_bvfz.data(), nt * kAsmMaxTriB);

    for (int t = 0; t < 3 && ok; ++t) {
        const int nq = tiers[t].n_pts;
        if (nq <= 0 || !tiers[t].px || !tiers[t].py || !tiers[t].pz || !tiers[t].aw) {
            ok = false;
            break;
        }
        impl->tiers[t].n_pts = nq;
        const std::size_t n_pts_tot = nt * static_cast<std::size_t>(nq);
        const std::size_t n_f_tot = nt * kAsmMaxTriB * static_cast<std::size_t>(nq);

        std::vector<Real> h_fx(n_f_tot, R(0.0));
        std::vector<Real> h_fy(n_f_tot, R(0.0));
        std::vector<Real> h_fz(n_f_tot, R(0.0));
        for (std::size_t p = 0; p < nt; ++p) {
            const auto& rwgs = space.rwgs_on_triangle(p);
            for (int a = 0; a < nq; ++a) {
                const std::size_t pidx =
                    p * static_cast<std::size_t>(nq) + static_cast<std::size_t>(a);
                const Real rpx = tiers[t].px[pidx];
                const Real rpy = tiers[t].py[pidx];
                const Real rpz = tiers[t].pz[pidx];
                for (std::size_t im = 0; im < rwgs.size(); ++im) {
                    const std::size_t slot = p * kAsmMaxTriB + im;
                    const Real c = h_bcoef[slot];
                    const std::size_t fidx =
                        slot * static_cast<std::size_t>(nq) + static_cast<std::size_t>(a);
                    h_fx[fidx] = c * (rpx - h_bvfx[slot]);
                    h_fy[fidx] = c * (rpy - h_bvfy[slot]);
                    h_fz[fidx] = c * (rpz - h_bvfz[slot]);
                }
            }
        }

        ok = alloc_and_upload(impl->tiers[t].d_px, tiers[t].px, n_pts_tot) &&
             alloc_and_upload(impl->tiers[t].d_py, tiers[t].py, n_pts_tot) &&
             alloc_and_upload(impl->tiers[t].d_pz, tiers[t].pz, n_pts_tot) &&
             alloc_and_upload(impl->tiers[t].d_aw, tiers[t].aw, n_pts_tot) &&
             alloc_and_upload(impl->tiers[t].d_fx, h_fx.data(), n_f_tot) &&
             alloc_and_upload(impl->tiers[t].d_fy, h_fy.data(), n_f_tot) &&
             alloc_and_upload(impl->tiers[t].d_fz, h_fz.data(), n_f_tot);
    }

    if (ok) {
        std::size_t c_near = nt * 48u;
        if (c_near < 65536u) c_near = 65536u;
        std::size_t c_mid = nt * 192u;
        if (c_mid < 131072u) c_mid = 131072u;
        if (cudaMalloc(&impl->d_row_map, impl->N * sizeof(std::int32_t)) != cudaSuccess ||
            cudaMalloc(&impl->d_col_map, impl->N * sizeof(std::int32_t)) != cudaSuccess ||
            cudaMalloc(&impl->d_r_list, nt * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMalloc(&impl->d_c_list, nt * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMalloc(&impl->d_counts, 2u * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMalloc(&impl->d_near_p, c_near * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMalloc(&impl->d_near_q, c_near * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMalloc(&impl->d_mid_p, c_mid * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMalloc(&impl->d_mid_q, c_mid * sizeof(std::uint32_t)) != cudaSuccess) {
            ok = false;
        } else {
            impl->cap_near = c_near;
            impl->cap_mid = c_mid;
        }
    }

    if (!ok) {
        return nullptr;
    }
    return std::unique_ptr<CudaRwgAssembler>(new CudaRwgAssembler(std::move(impl)));
}

bool CudaRwgAssembler::assemble_tris(Real kappa,
                                     std::size_t lld,
                                     std::size_t loc_n,
                                     const std::int32_t* h_row_map,
                                     const std::int32_t* h_col_map,
                                     const std::uint32_t* h_r_list,
                                     std::size_t n_r,
                                     const std::uint32_t* h_c_list,
                                     std::size_t n_c,
                                     bool symmetric_upper,
                                     Real* d_A_ext,
                                     Real* d_B_ext,
                                     Real* h_A_out,
                                     Real* h_B_out) {
    if (!impl_ || !h_row_map || !h_col_map) return false;
    const std::size_t elems = lld * loc_n;
    if (elems == 0) return true;

    Real* d_A = nullptr;
    Real* d_B = nullptr;
    if (d_A_ext && d_B_ext) {
        d_A = d_A_ext;
        d_B = d_B_ext;
    } else {
        if (elems > impl_->d_int_cap) {
            if (impl_->d_A_int) {
                cudaFree(impl_->d_A_int);
                impl_->d_A_int = nullptr;
            }
            if (impl_->d_B_int) {
                cudaFree(impl_->d_B_int);
                impl_->d_B_int = nullptr;
            }
            impl_->d_int_cap = 0;
            if (cudaMalloc(&impl_->d_A_int, elems * sizeof(Real)) != cudaSuccess ||
                cudaMalloc(&impl_->d_B_int, elems * sizeof(Real)) != cudaSuccess) {
                if (impl_->d_A_int) {
                    cudaFree(impl_->d_A_int);
                    impl_->d_A_int = nullptr;
                }
                if (impl_->d_B_int) {
                    cudaFree(impl_->d_B_int);
                    impl_->d_B_int = nullptr;
                }
                return false;
            }
            impl_->d_int_cap = elems;
        }
        d_A = impl_->d_A_int;
        d_B = impl_->d_B_int;
    }

    if (cudaMemsetAsync(d_A, 0, elems * sizeof(Real), impl_->stream) != cudaSuccess ||
        cudaMemsetAsync(d_B, 0, elems * sizeof(Real), impl_->stream) != cudaSuccess ||
        cudaMemsetAsync(impl_->d_counts, 0, 2u * sizeof(std::uint32_t), impl_->stream) !=
            cudaSuccess ||
        cudaMemcpyAsync(impl_->d_row_map, h_row_map, impl_->N * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_col_map, h_col_map, impl_->N * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        return false;
    }

    const int sym_flag = symmetric_upper ? 1 : 0;

    if (n_r > 0 && n_c > 0) {
        if (!h_r_list || !h_c_list) return false;
        if (cudaMemcpyAsync(impl_->d_r_list, h_r_list, n_r * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
            cudaMemcpyAsync(impl_->d_c_list, h_c_list, n_c * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
            return false;
        }

        const Real inv_4pi = R(1.0) / (R(4.0) * kAsmPi);
        const dim3 block(kAsmTile, kAsmTile);
        const dim3 grid(static_cast<unsigned int>((n_c + kAsmTile - 1u) / kAsmTile),
                        static_cast<unsigned int>((n_r + kAsmTile - 1u) / kAsmTile));

        // 1. Far tier + on-the-fly near/mid pair collection
        const TriTierDev& tf = impl_->tiers[2];
        if (tf.n_pts <= kAsmMaxFarQ) {
            kernel_td_far_tiled<<<grid, block, 0, impl_->stream>>>(
                impl_->d_r_list, n_r, impl_->d_c_list, n_c, sym_flag,
                tf.n_pts, kappa, inv_4pi, impl_->near_ratio, impl_->mid_ratio,
                impl_->d_cx, impl_->d_cy, impl_->d_cz, impl_->d_tri_h,
                impl_->d_b_cnt, impl_->d_b_idx, impl_->d_b_div,
                tf.d_px, tf.d_py, tf.d_pz, tf.d_aw, tf.d_fx, tf.d_fy, tf.d_fz,
                impl_->d_row_map, impl_->d_col_map, lld, d_A, d_B,
                impl_->d_counts, impl_->d_near_p, impl_->d_near_q, impl_->cap_near,
                impl_->d_mid_p, impl_->d_mid_q, impl_->cap_mid);
        } else {
            kernel_td_far_global<<<grid, block, 0, impl_->stream>>>(
                impl_->d_r_list, n_r, impl_->d_c_list, n_c, sym_flag,
                tf.n_pts, kappa, inv_4pi, impl_->near_ratio, impl_->mid_ratio,
                impl_->d_cx, impl_->d_cy, impl_->d_cz, impl_->d_tri_h,
                impl_->d_b_cnt, impl_->d_b_idx, impl_->d_b_div,
                tf.d_px, tf.d_py, tf.d_pz, tf.d_aw, tf.d_fx, tf.d_fy, tf.d_fz,
                impl_->d_row_map, impl_->d_col_map, lld, d_A, d_B,
                impl_->d_counts, impl_->d_near_p, impl_->d_near_q, impl_->cap_near,
                impl_->d_mid_p, impl_->d_mid_q, impl_->cap_mid);
        }

        std::uint32_t h_counts[2] = {0u, 0u};
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_counts, impl_->d_counts, 2u * sizeof(std::uint32_t),
                            cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess ||
            cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
            return false;
        }

        // Handle rare pair-list buffer overflow cleanly
        if (static_cast<std::size_t>(h_counts[0]) > impl_->cap_near ||
            static_cast<std::size_t>(h_counts[1]) > impl_->cap_mid) {
            if (static_cast<std::size_t>(h_counts[0]) > impl_->cap_near) {
                cudaFree(impl_->d_near_p);
                cudaFree(impl_->d_near_q);
                impl_->d_near_p = nullptr;
                impl_->d_near_q = nullptr;
                impl_->cap_near = 0;
                const std::size_t nc = static_cast<std::size_t>(h_counts[0]);
                if (cudaMalloc(&impl_->d_near_p, nc * sizeof(std::uint32_t)) != cudaSuccess ||
                    cudaMalloc(&impl_->d_near_q, nc * sizeof(std::uint32_t)) != cudaSuccess) {
                    return false;
                }
                impl_->cap_near = nc;
            }
            if (static_cast<std::size_t>(h_counts[1]) > impl_->cap_mid) {
                cudaFree(impl_->d_mid_p);
                cudaFree(impl_->d_mid_q);
                impl_->d_mid_p = nullptr;
                impl_->d_mid_q = nullptr;
                impl_->cap_mid = 0;
                const std::size_t mc = static_cast<std::size_t>(h_counts[1]);
                if (cudaMalloc(&impl_->d_mid_p, mc * sizeof(std::uint32_t)) != cudaSuccess ||
                    cudaMalloc(&impl_->d_mid_q, mc * sizeof(std::uint32_t)) != cudaSuccess) {
                    return false;
                }
                impl_->cap_mid = mc;
            }
            if (cudaMemsetAsync(impl_->d_counts, 0, 2u * sizeof(std::uint32_t), impl_->stream) !=
                cudaSuccess) {
                return false;
            }
            kernel_td_collect_near_mid<<<grid, block, 0, impl_->stream>>>(
                impl_->d_r_list, n_r, impl_->d_c_list, n_c, sym_flag,
                impl_->near_ratio, impl_->mid_ratio,
                impl_->d_cx, impl_->d_cy, impl_->d_cz, impl_->d_tri_h, impl_->d_b_cnt,
                impl_->d_counts, impl_->d_near_p, impl_->d_near_q, impl_->cap_near,
                impl_->d_mid_p, impl_->d_mid_q, impl_->cap_mid);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        // 2. Mid tier (7-pt quadrature)
        if (h_counts[1] > 0) {
            const TriTierDev& tm = impl_->tiers[1];
            const unsigned int thr = 256u;
            const unsigned int blk =
                static_cast<unsigned int>((static_cast<std::size_t>(h_counts[1]) + thr - 1u) / thr);
            kernel_td_mid_pairs<<<blk, thr, 0, impl_->stream>>>(
                impl_->d_mid_p, impl_->d_mid_q, static_cast<std::size_t>(h_counts[1]), sym_flag,
                tm.n_pts, kappa, inv_4pi,
                impl_->d_b_cnt, impl_->d_b_idx, impl_->d_b_div,
                tm.d_px, tm.d_py, tm.d_pz, tm.d_aw, tm.d_fx, tm.d_fy, tm.d_fz,
                impl_->d_row_map, impl_->d_col_map, lld, d_A, d_B);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        // 3. Near + self tier (analytical Wilton 1/R + smooth Yukawa remainder)
        if (h_counts[0] > 0) {
            const TriTierDev& tn = impl_->tiers[0];
            const unsigned int thr = 256u;
            const unsigned int blk =
                static_cast<unsigned int>((static_cast<std::size_t>(h_counts[0]) + thr - 1u) / thr);
            kernel_td_near_pairs<<<blk, thr, 0, impl_->stream>>>(
                impl_->d_near_p, impl_->d_near_q, static_cast<std::size_t>(h_counts[0]), sym_flag,
                tn.n_pts, kappa, inv_4pi,
                impl_->d_v0x, impl_->d_v0y, impl_->d_v0z,
                impl_->d_v1x, impl_->d_v1y, impl_->d_v1z,
                impl_->d_v2x, impl_->d_v2y, impl_->d_v2z,
                impl_->d_nx, impl_->d_ny, impl_->d_nz,
                impl_->d_b_cnt, impl_->d_b_idx, impl_->d_b_div, impl_->d_b_coeff,
                impl_->d_b_vfx, impl_->d_b_vfy, impl_->d_b_vfz,
                tn.d_px, tn.d_py, tn.d_pz, tn.d_aw, tn.d_fx, tn.d_fy, tn.d_fz,
                impl_->d_row_map, impl_->d_col_map, lld, d_A, d_B);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }

    if (h_A_out) {
        if (cudaMemcpyAsync(h_A_out, d_A, elems * sizeof(Real),
                            cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess) {
            return false;
        }
    }
    if (h_B_out) {
        if (cudaMemcpyAsync(h_B_out, d_B, elems * sizeof(Real),
                            cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(impl_->stream) == cudaSuccess;
}

bool CudaRwgAssembler::assemble_ooc_direct(Real kappa,
                                           std::size_t lld,
                                           std::size_t loc_n,
                                           const std::int32_t* h_row_map,
                                           const std::int32_t* h_col_map,
                                           const std::uint32_t* h_r_list,
                                           std::size_t n_r,
                                           const std::uint32_t* h_c_list,
                                           std::size_t n_c,
                                           Real* d_slab,
                                           Real* h_A_out,
                                           Real* h_B_out,
                                           bool combine_z_flag,
                                           Real c_a,
                                           Real c_b,
                                           bool& out_used_direct) {
    out_used_direct = false;
    if (!impl_) return false;
    const std::size_t elems = lld * loc_n;
    if (elems == 0) {
        out_used_direct = true;
        return true;
    }
    if (!d_slab) return true;

    const std::size_t bytes = elems * sizeof(Real);
    const std::size_t free_b = free_vram_bytes();
    if (static_cast<double>(bytes) > 0.65 * static_cast<double>(free_b)) {
        return true;  // VRAM tight: caller falls back to strip-wise path
    }

    Real* d_B_tmp = nullptr;
    if (cudaMalloc(&d_B_tmp, bytes) != cudaSuccess) {
        return true;
    }

    bool ok = assemble_tris(kappa, lld, loc_n,
                            h_row_map, h_col_map,
                            h_r_list, n_r, h_c_list, n_c,
                            false, d_slab, d_B_tmp, h_A_out, h_B_out);
    if (ok && combine_z_flag) {
        ok = combine_z(d_slab, d_B_tmp, elems, c_a, c_b);
    }

    cudaFree(d_B_tmp);
    if (ok) out_used_direct = true;
    return ok;
}

bool CudaRwgAssembler::combine_z(Real* d_A,
                                 const Real* d_B,
                                 std::size_t count,
                                 Real c_a,
                                 Real c_b) {
    if (!impl_ || !d_A || !d_B) return false;
    if (count == 0) return true;
    const unsigned int thr = 256u;
    const unsigned int blk = static_cast<unsigned int>((count + thr - 1u) / thr);
    kernel_td_combine_z<<<blk, thr, 0, impl_->stream>>>(d_A, d_B, count, c_a, c_b);
    return (cudaGetLastError() == cudaSuccess) &&
           (cudaStreamSynchronize(impl_->stream) == cudaSuccess);
}

}  // namespace mod_em

#endif  // LINALG_HAVE_CUDA
