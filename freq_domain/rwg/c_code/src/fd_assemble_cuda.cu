#ifdef EM_ENABLE_CUDA

#include "fd_assemble_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FD_ASM_MAX_TRIB  4
#define FD_ASM_TILE      16
#define FD_ASM_MAX_FAR_Q 7

#if EM_USE_FLOAT
__device__ static __forceinline__ float fd_dev_sqrt(float x) { return sqrtf(x); }
__device__ static __forceinline__ void fd_dev_sincos(float x, float *s, float *c) {
    sincosf(x, s, c);
}
__device__ static __forceinline__ float fd_dev_sin(float x) { return sinf(x); }
__device__ static __forceinline__ float fd_dev_log(float x) { return logf(x); }
__device__ static __forceinline__ float fd_dev_fabs(float x) { return fabsf(x); }
__device__ static __forceinline__ float fd_dev_atan2(float y, float x) { return atan2f(y, x); }
__device__ static __forceinline__ float fd_dev_fmax(float a, float b) { return fmaxf(a, b); }
#else
__device__ static __forceinline__ double fd_dev_sqrt(double x) { return sqrt(x); }
__device__ static __forceinline__ void fd_dev_sincos(double x, double *s, double *c) {
    sincos(x, s, c);
}
__device__ static __forceinline__ double fd_dev_sin(double x) { return sin(x); }
__device__ static __forceinline__ double fd_dev_log(double x) { return log(x); }
__device__ static __forceinline__ double fd_dev_fabs(double x) { return fabs(x); }
__device__ static __forceinline__ double fd_dev_atan2(double y, double x) { return atan2(y, x); }
__device__ static __forceinline__ double fd_dev_fmax(double a, double b) { return fmax(a, b); }
#endif

__device__ static __forceinline__ void fd_dev_atomic_add(em_real_t *addr,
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

__device__ static __forceinline__ void fd_dev_add_z(
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_cplx_t *__restrict__ d_Z,
    int m, int n, em_real_t dz_re, em_real_t dz_im) {
    const int lr = row_map[m];
    const int lc = col_map[n];
    if (lr >= 0 && lc >= 0) {
        const size_t idx = (size_t)lc * lld + (size_t)lr;
        fd_dev_atomic_add(&d_Z[idx].re, dz_re);
        fd_dev_atomic_add(&d_Z[idx].im, dz_im);
    }
}

__device__ static __forceinline__ void fd_dev_scatter_sym(
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_cplx_t *__restrict__ d_Z,
    int m, int n, em_real_t dz_re, em_real_t dz_im) {
    fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
    if (m != n) {
        fd_dev_add_z(row_map, col_map, lld, d_Z, n, m, dz_re, dz_im);
    }
}

__device__ static __forceinline__ void fd_dev_scatter_pair_both(
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_cplx_t *__restrict__ d_Z,
    int m, int n, em_real_t dz_re, em_real_t dz_im) {
    if (m == n) {
        fd_dev_add_z(row_map, col_map, lld, d_Z, m, m,
                     EM_R(2.0) * dz_re, EM_R(2.0) * dz_im);
    } else {
        fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
        fd_dev_add_z(row_map, col_map, lld, d_Z, n, m, dz_re, dz_im);
    }
}

__device__ static __forceinline__ void fd_dev_green_smooth(
    em_real_t R, em_real_t k, em_real_t *out_re, em_real_t *out_im) {
    const em_real_t kr = k * R;
    if (kr < EM_R(1e-4)) {
        const em_real_t k2 = k * k;
        *out_re = EM_R(-0.5) * k2 * R;
        *out_im = -k + (EM_R(1.0) / EM_R(6.0)) * k2 * k * R * R;
        return;
    }
    const em_real_t s_half = fd_dev_sin(EM_R(0.5) * kr);
    *out_re = (EM_R(-2.0) * s_half * s_half) / R;
    *out_im = -fd_dev_sin(kr) / R;
}

__device__ static __forceinline__ em_real_t fd_dev_safe_log_ratio(
    em_real_t R0_sq, em_real_t lm, em_real_t lp, em_real_t Rm, em_real_t Rp) {
    if (lm >= EM_R(0.0)) return fd_dev_log((Rp + lp) / (Rm + lm));
    if (lp <= EM_R(0.0)) return fd_dev_log((Rm - lm) / (Rp - lp));
    return fd_dev_log(((Rp + lp) * (Rm - lm)) / R0_sq);
}

__device__ static void fd_dev_wilton_tri(
    em_real_t rx, em_real_t ry, em_real_t rz,
    em_real_t v0x, em_real_t v0y, em_real_t v0z,
    em_real_t v1x, em_real_t v1y, em_real_t v1z,
    em_real_t v2x, em_real_t v2y, em_real_t v2z,
    em_real_t nx, em_real_t ny, em_real_t nz,
    em_real_t *out_Ib,
    em_real_t *out_Iax, em_real_t *out_Iay, em_real_t *out_Iaz) {
    const em_real_t e01x = v1x - v0x, e01y = v1y - v0y, e01z = v1z - v0z;
    const em_real_t e02x = v2x - v0x, e02y = v2y - v0y, e02z = v2z - v0z;
    const em_real_t crx = e01y * e02z - e01z * e02y;
    const em_real_t cry = e01z * e02x - e01x * e02z;
    const em_real_t crz = e01x * e02y - e01y * e02x;
    if (crx * nx + cry * ny + crz * nz < EM_R(0.0)) {
        nx = -nx; ny = -ny; nz = -nz;
    }

    const em_real_t vx[3] = {v0x, v1x, v2x};
    const em_real_t vy[3] = {v0y, v1y, v2y};
    const em_real_t vz[3] = {v0z, v1z, v2z};

    const em_real_t d = (rx - v0x) * nx + (ry - v0y) * ny + (rz - v0z) * nz;
    const em_real_t ad = fd_dev_fabs(d);
    const em_real_t rpx = rx - nx * d;
    const em_real_t rpy = ry - ny * d;
    const em_real_t rpz = rz - nz * d;

    em_real_t Ib = EM_R(0.0);
    em_real_t iax = EM_R(0.0), iay = EM_R(0.0), iaz = EM_R(0.0);

#if EM_USE_FLOAT
    const em_real_t r0_tol_fac = EM_R(1e-12);
    const em_real_t lin_tol_fac = EM_R(1e-6);
#else
    const em_real_t r0_tol_fac = EM_R(1e-28);
    const em_real_t lin_tol_fac = EM_R(1e-15);
#endif

    for (int e = 0; e < 3; ++e) {
        const int e2 = (e == 2) ? 0 : (e + 1);
        const em_real_t vmx = vx[e], vmy = vy[e], vmz = vz[e];
        const em_real_t vpx = vx[e2], vpy = vy[e2], vpz = vz[e2];
        const em_real_t ex = vpx - vmx, ey = vpy - vmy, ez = vpz - vmz;
        const em_real_t L = fd_dev_sqrt(ex * ex + ey * ey + ez * ez);
        if (L <= EM_R(0.0)) continue;

        const em_real_t invL = EM_R(1.0) / L;
        const em_real_t lx = ex * invL, ly = ey * invL, lz = ez * invL;
        const em_real_t ux = ly * nz - lz * ny;
        const em_real_t uy = lz * nx - lx * nz;
        const em_real_t uz = lx * ny - ly * nx;

        const em_real_t dmx = vmx - rpx, dmy = vmy - rpy, dmz = vmz - rpz;
        const em_real_t dpx = vpx - rpx, dpy = vpy - rpy, dpz = vpz - rpz;
        const em_real_t P0 = dmx * ux + dmy * uy + dmz * uz;
        const em_real_t lm = dmx * lx + dmy * ly + dmz * lz;
        const em_real_t lp = dpx * lx + dpy * ly + dpz * lz;

        const em_real_t R0_sq = P0 * P0 + d * d;
        const em_real_t Rm = fd_dev_sqrt(R0_sq + lm * lm);
        const em_real_t Rp = fd_dev_sqrt(R0_sq + lp * lp);

        em_real_t f2 = EM_R(0.0);
        em_real_t f3 = EM_R(0.0);
        const em_real_t tol_sq = r0_tol_fac * L * L;
        if (R0_sq > tol_sq) {
            f2 = fd_dev_safe_log_ratio(R0_sq, lm, lp, Rm, Rp);
            if (ad > lin_tol_fac * L && fd_dev_fabs(P0) > lin_tol_fac * L) {
                const em_real_t t_p = fd_dev_atan2(P0 * lp, R0_sq + ad * Rp);
                const em_real_t t_m = fd_dev_atan2(P0 * lm, R0_sq + ad * Rm);
                f3 = t_p - t_m;
            }
            Ib += P0 * f2 - ad * f3;
        }

        const em_real_t coeff = EM_R(0.5) * (R0_sq * f2 + lp * Rp - lm * Rm);
        iax += coeff * ux;
        iay += coeff * uy;
        iaz += coeff * uz;
    }

    *out_Ib = Ib;
    *out_Iax = iax - nx * (d * Ib);
    *out_Iay = iay - ny * (d * Ib);
    *out_Iaz = iaz - nz * (d * Ib);
}

typedef struct {
    int n_pts;
    em_real_t *d_px, *d_py, *d_pz, *d_aw;
    em_real_t *d_fx, *d_fy, *d_fz;
} fd_tri_tier_dev_t;

struct fd_asm_cuda {
    size_t N;
    size_t num_tris;
    em_real_t near_ratio;
    em_real_t mid_ratio;
    cudaStream_t stream;

    em_real_t *d_cx, *d_cy, *d_cz, *d_tri_h;
    em_real_t *d_v0x, *d_v0y, *d_v0z;
    em_real_t *d_v1x, *d_v1y, *d_v1z;
    em_real_t *d_v2x, *d_v2y, *d_v2z;
    em_real_t *d_nx, *d_ny, *d_nz;

    uint8_t *d_b_cnt;
    int32_t *d_b_idx;
    em_real_t *d_b_div;
    em_real_t *d_b_coeff;
    em_real_t *d_b_vfx, *d_b_vfy, *d_b_vfz;

    fd_tri_tier_dev_t tiers[3];

    int32_t *d_row_map;
    int32_t *d_col_map;
    uint32_t *d_r_list;
    uint32_t *d_c_list;

    uint32_t *d_counts;
    uint32_t *d_near_p, *d_near_q;
    size_t cap_near;
    uint32_t *d_mid_p, *d_mid_q;
    size_t cap_mid;

    em_cplx_t *d_Z_int;
    size_t d_Z_int_cap;

    fd_asm_triplet_t *d_trip;
    size_t d_trip_cap;
};

__global__ static void kernel_fd_far_tiled(
    const uint32_t *__restrict__ r_list, size_t n_r,
    const uint32_t *__restrict__ c_list, size_t n_c,
    int symmetric_upper,
    int nq,
    em_real_t k_wave,
    em_real_t inv_4pi,
    em_cplx_t c_a,
    em_cplx_t c_b,
    em_real_t near_ratio,
    em_real_t mid_ratio,
    const em_real_t *__restrict__ cx,
    const em_real_t *__restrict__ cy,
    const em_real_t *__restrict__ cz,
    const em_real_t *__restrict__ tri_h,
    const uint8_t *__restrict__ b_cnt,
    const int32_t *__restrict__ b_idx,
    const em_real_t *__restrict__ b_div,
    const em_real_t *__restrict__ px,
    const em_real_t *__restrict__ py,
    const em_real_t *__restrict__ pz,
    const em_real_t *__restrict__ aw,
    const em_real_t *__restrict__ fx,
    const em_real_t *__restrict__ fy,
    const em_real_t *__restrict__ fz,
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_cplx_t *__restrict__ d_Z,
    uint32_t *__restrict__ d_counts,
    uint32_t *__restrict__ d_near_p,
    uint32_t *__restrict__ d_near_q,
    size_t cap_near,
    uint32_t *__restrict__ d_mid_p,
    uint32_t *__restrict__ d_mid_q,
    size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;

    const int ty = (int)threadIdx.y;
    const int tx = (int)threadIdx.x;
    const size_t ri = (size_t)blockIdx.y * FD_ASM_TILE + (size_t)ty;
    const size_t ci = (size_t)blockIdx.x * FD_ASM_TILE + (size_t)tx;

    __shared__ uint32_t s_p[FD_ASM_TILE], s_q[FD_ASM_TILE];
    __shared__ em_real_t s_pcx[FD_ASM_TILE], s_pcy[FD_ASM_TILE], s_pcz[FD_ASM_TILE], s_ph[FD_ASM_TILE];
    __shared__ em_real_t s_qcx[FD_ASM_TILE], s_qcy[FD_ASM_TILE], s_qcz[FD_ASM_TILE], s_qh[FD_ASM_TILE];
    __shared__ uint8_t s_pcnt[FD_ASM_TILE], s_qcnt[FD_ASM_TILE];
    __shared__ int32_t s_pidx[FD_ASM_TILE][FD_ASM_MAX_TRIB], s_qidx[FD_ASM_TILE][FD_ASM_MAX_TRIB];
    __shared__ em_real_t s_pdiv[FD_ASM_TILE][FD_ASM_MAX_TRIB], s_qdiv[FD_ASM_TILE][FD_ASM_MAX_TRIB];
    __shared__ em_real_t s_ppx[FD_ASM_TILE][FD_ASM_MAX_FAR_Q], s_ppy[FD_ASM_TILE][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_ppz[FD_ASM_TILE][FD_ASM_MAX_FAR_Q], s_paw[FD_ASM_TILE][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qpx[FD_ASM_TILE][FD_ASM_MAX_FAR_Q], s_qpy[FD_ASM_TILE][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qpz[FD_ASM_TILE][FD_ASM_MAX_FAR_Q], s_qaw[FD_ASM_TILE][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_pfx[FD_ASM_TILE][FD_ASM_MAX_TRIB][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_pfy[FD_ASM_TILE][FD_ASM_MAX_TRIB][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_pfz[FD_ASM_TILE][FD_ASM_MAX_TRIB][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qfx[FD_ASM_TILE][FD_ASM_MAX_TRIB][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qfy[FD_ASM_TILE][FD_ASM_MAX_TRIB][FD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qfz[FD_ASM_TILE][FD_ASM_MAX_TRIB][FD_ASM_MAX_FAR_Q];

    if (tx == 0 && ri < n_r) {
        const uint32_t p = r_list[ri];
        s_p[ty] = p;
        s_pcx[ty] = cx[p]; s_pcy[ty] = cy[p]; s_pcz[ty] = cz[p]; s_ph[ty] = tri_h[p];
        const uint8_t cnt = b_cnt[p];
        s_pcnt[ty] = cnt;
        for (int im = 0; im < cnt; ++im) {
            s_pidx[ty][im] = b_idx[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
            s_pdiv[ty][im] = b_div[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
            const size_t fbase = ((size_t)p * FD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq;
            for (int a = 0; a < nq; ++a) {
                s_pfx[ty][im][a] = fx[fbase + (size_t)a];
                s_pfy[ty][im][a] = fy[fbase + (size_t)a];
                s_pfz[ty][im][a] = fz[fbase + (size_t)a];
            }
        }
        const size_t pbase = (size_t)p * (size_t)nq;
        for (int a = 0; a < nq; ++a) {
            s_ppx[ty][a] = px[pbase + (size_t)a];
            s_ppy[ty][a] = py[pbase + (size_t)a];
            s_ppz[ty][a] = pz[pbase + (size_t)a];
            s_paw[ty][a] = aw[pbase + (size_t)a];
        }
    }
    if (ty == 0 && ci < n_c) {
        const uint32_t q = c_list[ci];
        s_q[tx] = q;
        s_qcx[tx] = cx[q]; s_qcy[tx] = cy[q]; s_qcz[tx] = cz[q]; s_qh[tx] = tri_h[q];
        const uint8_t cnt = b_cnt[q];
        s_qcnt[tx] = cnt;
        for (int in = 0; in < cnt; ++in) {
            s_qidx[tx][in] = b_idx[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
            s_qdiv[tx][in] = b_div[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
            const size_t fbase = ((size_t)q * FD_ASM_MAX_TRIB + (size_t)in) * (size_t)nq;
            for (int b = 0; b < nq; ++b) {
                s_qfx[tx][in][b] = fx[fbase + (size_t)b];
                s_qfy[tx][in][b] = fy[fbase + (size_t)b];
                s_qfz[tx][in][b] = fz[fbase + (size_t)b];
            }
        }
        const size_t qbase = (size_t)q * (size_t)nq;
        for (int b = 0; b < nq; ++b) {
            s_qpx[tx][b] = px[qbase + (size_t)b];
            s_qpy[tx][b] = py[qbase + (size_t)b];
            s_qpz[tx][b] = pz[qbase + (size_t)b];
            s_qaw[tx][b] = aw[qbase + (size_t)b];
        }
    }
    __syncthreads();

    if (ri >= n_r || ci >= n_c) return;
    if (symmetric_upper && ri > ci) return;

    const uint32_t p = s_p[ty];
    const uint32_t q = s_q[tx];
    const int np_b = (int)s_pcnt[ty];
    const int nq_b = (int)s_qcnt[tx];
    if (np_b == 0 || nq_b == 0) return;

    int tier = 2;
    if (p == q) {
        tier = 0;
    } else {
        const em_real_t dx = s_pcx[ty] - s_qcx[tx];
        const em_real_t dy = s_pcy[ty] - s_qcy[tx];
        const em_real_t dz = s_pcz[ty] - s_qcz[tx];
        const em_real_t d = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const em_real_t h = fd_dev_fmax(s_ph[ty], s_qh[tx]);
        if (d < near_ratio * h) tier = 0;
        else if (d < mid_ratio * h) tier = 1;
    }

    if (tier == 0) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if ((size_t)slot < cap_near) { d_near_p[slot] = p; d_near_q[slot] = q; }
        return;
    }
    if (tier == 1) {
        const uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if ((size_t)slot < cap_mid) { d_mid_p[slot] = p; d_mid_q[slot] = q; }
        return;
    }

    em_real_t pa_re[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    em_real_t pa_im[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    #pragma unroll
    for (int k = 0; k < FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB; ++k) {
        pa_re[k] = EM_R(0.0);
        pa_im[k] = EM_R(0.0);
    }
    em_real_t g_sum_re = EM_R(0.0), g_sum_im = EM_R(0.0);

    for (int a = 0; a < nq; ++a) {
        const em_real_t rax = s_ppx[ty][a], ray = s_ppy[ty][a], raz = s_ppz[ty][a];
        const em_real_t wa = s_paw[ty][a] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const em_real_t dx = rax - s_qpx[tx][bp];
            const em_real_t dy = ray - s_qpy[tx][bp];
            const em_real_t dz = raz - s_qpz[tx][bp];
            const em_real_t R = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const em_real_t w_ab = (wa * s_qaw[tx][bp]) / R;
            em_real_t s_kr, c_kr;
            fd_dev_sincos(k_wave * R, &s_kr, &c_kr);
            const em_real_t g_re = w_ab * c_kr;
            const em_real_t g_im = -w_ab * s_kr;
            g_sum_re += g_re;
            g_sum_im += g_im;
            for (int im = 0; im < np_b; ++im) {
                const em_real_t fmx = s_pfx[ty][im][a];
                const em_real_t fmy = s_pfy[ty][im][a];
                const em_real_t fmz = s_pfz[ty][im][a];
                for (int in = 0; in < nq_b; ++in) {
                    const em_real_t fdot = fmx * s_qfx[tx][in][bp] +
                                           fmy * s_qfy[tx][in][bp] +
                                           fmz * s_qfz[tx][in][bp];
                    const int kidx = im * FD_ASM_MAX_TRIB + in;
                    pa_re[kidx] += g_re * fdot;
                    pa_im[kidx] += g_im * fdot;
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const int m = s_pidx[ty][im];
        const em_real_t dm = s_pdiv[ty][im];
        for (int in = 0; in < nq_b; ++in) {
            const int n = s_qidx[tx][in];
            const int kidx = im * FD_ASM_MAX_TRIB + in;
            const em_real_t dprod = dm * s_qdiv[tx][in];
            const em_real_t da_re = pa_re[kidx], da_im = pa_im[kidx];
            const em_real_t db_re = g_sum_re * dprod, db_im = g_sum_im * dprod;
            const em_real_t dz_re = (c_a.re * da_re - c_a.im * da_im) +
                                    (c_b.re * db_re - c_b.im * db_im);
            const em_real_t dz_im = (c_a.re * da_im + c_a.im * da_re) +
                                    (c_b.re * db_im + c_b.im * db_re);
            if (symmetric_upper) {
                fd_dev_scatter_pair_both(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            } else {
                fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            }
        }
    }
}

__global__ static void kernel_fd_far_global(
    const uint32_t *__restrict__ r_list, size_t n_r,
    const uint32_t *__restrict__ c_list, size_t n_c,
    int symmetric_upper,
    int nq,
    em_real_t k_wave,
    em_real_t inv_4pi,
    em_cplx_t c_a,
    em_cplx_t c_b,
    em_real_t near_ratio,
    em_real_t mid_ratio,
    const em_real_t *__restrict__ cx,
    const em_real_t *__restrict__ cy,
    const em_real_t *__restrict__ cz,
    const em_real_t *__restrict__ tri_h,
    const uint8_t *__restrict__ b_cnt,
    const int32_t *__restrict__ b_idx,
    const em_real_t *__restrict__ b_div,
    const em_real_t *__restrict__ px,
    const em_real_t *__restrict__ py,
    const em_real_t *__restrict__ pz,
    const em_real_t *__restrict__ aw,
    const em_real_t *__restrict__ fx,
    const em_real_t *__restrict__ fy,
    const em_real_t *__restrict__ fz,
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_cplx_t *__restrict__ d_Z,
    uint32_t *__restrict__ d_counts,
    uint32_t *__restrict__ d_near_p,
    uint32_t *__restrict__ d_near_q,
    size_t cap_near,
    uint32_t *__restrict__ d_mid_p,
    uint32_t *__restrict__ d_mid_q,
    size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;
    const size_t ri = (size_t)blockIdx.y * blockDim.y + (size_t)threadIdx.y;
    const size_t ci = (size_t)blockIdx.x * blockDim.x + (size_t)threadIdx.x;
    if (ri >= n_r || ci >= n_c) return;
    if (symmetric_upper && ri > ci) return;

    const uint32_t p = r_list[ri];
    const uint32_t q = c_list[ci];
    const int np_b = (int)b_cnt[p];
    const int nq_b = (int)b_cnt[q];
    if (np_b == 0 || nq_b == 0) return;

    int tier = 2;
    if (p == q) {
        tier = 0;
    } else {
        const em_real_t dx = cx[p] - cx[q], dy = cy[p] - cy[q], dz = cz[p] - cz[q];
        const em_real_t d = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const em_real_t h = fd_dev_fmax(tri_h[p], tri_h[q]);
        if (d < near_ratio * h) tier = 0;
        else if (d < mid_ratio * h) tier = 1;
    }

    if (tier == 0) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if ((size_t)slot < cap_near) { d_near_p[slot] = p; d_near_q[slot] = q; }
        return;
    }
    if (tier == 1) {
        const uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if ((size_t)slot < cap_mid) { d_mid_p[slot] = p; d_mid_q[slot] = q; }
        return;
    }

    em_real_t pa_re[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    em_real_t pa_im[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    #pragma unroll
    for (int k = 0; k < FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB; ++k) {
        pa_re[k] = EM_R(0.0);
        pa_im[k] = EM_R(0.0);
    }
    em_real_t g_sum_re = EM_R(0.0), g_sum_im = EM_R(0.0);
    const size_t pbase = (size_t)p * (size_t)nq;
    const size_t qbase = (size_t)q * (size_t)nq;

    for (int a = 0; a < nq; ++a) {
        const em_real_t rax = px[pbase + (size_t)a];
        const em_real_t ray = py[pbase + (size_t)a];
        const em_real_t raz = pz[pbase + (size_t)a];
        const em_real_t wa = aw[pbase + (size_t)a] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const em_real_t dx = rax - px[qbase + (size_t)bp];
            const em_real_t dy = ray - py[qbase + (size_t)bp];
            const em_real_t dz = raz - pz[qbase + (size_t)bp];
            const em_real_t R = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const em_real_t w_ab = (wa * aw[qbase + (size_t)bp]) / R;
            em_real_t s_kr, c_kr;
            fd_dev_sincos(k_wave * R, &s_kr, &c_kr);
            const em_real_t g_re = w_ab * c_kr, g_im = -w_ab * s_kr;
            g_sum_re += g_re; g_sum_im += g_im;
            for (int im = 0; im < np_b; ++im) {
                const size_t fp = ((size_t)p * FD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
                const em_real_t fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const size_t fq = ((size_t)q * FD_ASM_MAX_TRIB + (size_t)in) * (size_t)nq + (size_t)bp;
                    const em_real_t fdot = fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq];
                    const int kidx = im * FD_ASM_MAX_TRIB + in;
                    pa_re[kidx] += g_re * fdot;
                    pa_im[kidx] += g_im * fdot;
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const int m = b_idx[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
        const em_real_t dm = b_div[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
        for (int in = 0; in < nq_b; ++in) {
            const int n = b_idx[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
            const int kidx = im * FD_ASM_MAX_TRIB + in;
            const em_real_t dprod = dm * b_div[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
            const em_real_t da_re = pa_re[kidx], da_im = pa_im[kidx];
            const em_real_t db_re = g_sum_re * dprod, db_im = g_sum_im * dprod;
            const em_real_t dz_re = (c_a.re * da_re - c_a.im * da_im) +
                                    (c_b.re * db_re - c_b.im * db_im);
            const em_real_t dz_im = (c_a.re * da_im + c_a.im * da_re) +
                                    (c_b.re * db_im + c_b.im * db_re);
            if (symmetric_upper) {
                fd_dev_scatter_pair_both(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            } else {
                fd_dev_add_z(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            }
        }
    }
}

__global__ static void kernel_fd_collect_near_mid(
    const uint32_t *__restrict__ r_list, size_t n_r,
    const uint32_t *__restrict__ c_list, size_t n_c,
    int symmetric_upper,
    em_real_t near_ratio, em_real_t mid_ratio,
    const em_real_t *__restrict__ cx,
    const em_real_t *__restrict__ cy,
    const em_real_t *__restrict__ cz,
    const em_real_t *__restrict__ tri_h,
    const uint8_t *__restrict__ b_cnt,
    uint32_t *__restrict__ d_counts,
    uint32_t *__restrict__ d_near_p, uint32_t *__restrict__ d_near_q, size_t cap_near,
    uint32_t *__restrict__ d_mid_p,  uint32_t *__restrict__ d_mid_q,  size_t cap_mid) {
    if (symmetric_upper && blockIdx.y > blockIdx.x) return;
    const size_t ri = (size_t)blockIdx.y * blockDim.y + (size_t)threadIdx.y;
    const size_t ci = (size_t)blockIdx.x * blockDim.x + (size_t)threadIdx.x;
    if (ri >= n_r || ci >= n_c) return;
    if (symmetric_upper && ri > ci) return;

    const uint32_t p = r_list[ri];
    const uint32_t q = c_list[ci];
    if (b_cnt[p] == 0 || b_cnt[q] == 0) return;

    if (p == q) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if ((size_t)slot < cap_near) { d_near_p[slot] = p; d_near_q[slot] = q; }
        return;
    }
    const em_real_t dx = cx[p] - cx[q], dy = cy[p] - cy[q], dz = cz[p] - cz[q];
    const em_real_t d = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
    const em_real_t h = fd_dev_fmax(tri_h[p], tri_h[q]);
    if (d < near_ratio * h) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if ((size_t)slot < cap_near) { d_near_p[slot] = p; d_near_q[slot] = q; }
    } else if (d < mid_ratio * h) {
        const uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if ((size_t)slot < cap_mid) { d_mid_p[slot] = p; d_mid_q[slot] = q; }
    }
}

__global__ static void kernel_fd_mid_pairs(
    const uint32_t *__restrict__ pair_p,
    const uint32_t *__restrict__ pair_q,
    size_t n_pairs,
    int symmetric_upper,
    int nq,
    em_real_t k_wave,
    em_real_t inv_4pi,
    em_cplx_t c_a,
    em_cplx_t c_b,
    const uint8_t *__restrict__ b_cnt,
    const int32_t *__restrict__ b_idx,
    const em_real_t *__restrict__ b_div,
    const em_real_t *__restrict__ px,
    const em_real_t *__restrict__ py,
    const em_real_t *__restrict__ pz,
    const em_real_t *__restrict__ aw,
    const em_real_t *__restrict__ fx,
    const em_real_t *__restrict__ fy,
    const em_real_t *__restrict__ fz,
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_cplx_t *__restrict__ d_Z) {
    const size_t pid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (pid >= n_pairs) return;

    const uint32_t p_orig = pair_p[pid];
    const uint32_t q_orig = pair_q[pid];
    /* Canonical Wilton orientation (outer on min(p,q), analytical on max(p,q))
     * guarantees exact symmetry matching CPU p <= q assembly. */
    const int swapped = (!symmetric_upper && p_orig > q_orig);
    const uint32_t p = swapped ? q_orig : p_orig;
    const uint32_t q = swapped ? p_orig : q_orig;
    const int np_b = (int)b_cnt[p];
    const int nq_b = (int)b_cnt[q];

    em_real_t pa_re[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    em_real_t pa_im[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    #pragma unroll
    for (int k = 0; k < FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB; ++k) {
        pa_re[k] = EM_R(0.0);
        pa_im[k] = EM_R(0.0);
    }
    em_real_t g_sum_re = EM_R(0.0), g_sum_im = EM_R(0.0);
    const size_t pbase = (size_t)p * (size_t)nq;
    const size_t qbase = (size_t)q * (size_t)nq;

    for (int a = 0; a < nq; ++a) {
        const em_real_t rax = px[pbase + (size_t)a];
        const em_real_t ray = py[pbase + (size_t)a];
        const em_real_t raz = pz[pbase + (size_t)a];
        const em_real_t wa = aw[pbase + (size_t)a] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const em_real_t dx = rax - px[qbase + (size_t)bp];
            const em_real_t dy = ray - py[qbase + (size_t)bp];
            const em_real_t dz = raz - pz[qbase + (size_t)bp];
            const em_real_t R = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const em_real_t w_ab = (wa * aw[qbase + (size_t)bp]) / R;
            em_real_t s_kr, c_kr;
            fd_dev_sincos(k_wave * R, &s_kr, &c_kr);
            const em_real_t g_re = w_ab * c_kr, g_im = -w_ab * s_kr;
            g_sum_re += g_re; g_sum_im += g_im;
            for (int im = 0; im < np_b; ++im) {
                const size_t fp = ((size_t)p * FD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
                const em_real_t fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const size_t fq = ((size_t)q * FD_ASM_MAX_TRIB + (size_t)in) * (size_t)nq + (size_t)bp;
                    const em_real_t fdot = fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq];
                    const int kidx = im * FD_ASM_MAX_TRIB + in;
                    pa_re[kidx] += g_re * fdot;
                    pa_im[kidx] += g_im * fdot;
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const int m = b_idx[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
        const em_real_t dm = b_div[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
        for (int in = 0; in < nq_b; ++in) {
            const int n = b_idx[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
            const int kidx = im * FD_ASM_MAX_TRIB + in;
            const em_real_t dprod = dm * b_div[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
            const em_real_t da_re = pa_re[kidx], da_im = pa_im[kidx];
            const em_real_t db_re = g_sum_re * dprod, db_im = g_sum_im * dprod;
            const em_real_t dz_re = (c_a.re * da_re - c_a.im * da_im) +
                                    (c_b.re * db_re - c_b.im * db_im);
            const em_real_t dz_im = (c_a.re * da_im + c_a.im * da_re) +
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

__global__ static void kernel_fd_near_pairs(
    const uint32_t *__restrict__ pair_p,
    const uint32_t *__restrict__ pair_q,
    size_t n_pairs,
    int symmetric_upper,
    int nq,
    em_real_t k_wave,
    em_real_t inv_4pi,
    em_cplx_t c_a,
    em_cplx_t c_b,
    const em_real_t *__restrict__ v0x, const em_real_t *__restrict__ v0y, const em_real_t *__restrict__ v0z,
    const em_real_t *__restrict__ v1x, const em_real_t *__restrict__ v1y, const em_real_t *__restrict__ v1z,
    const em_real_t *__restrict__ v2x, const em_real_t *__restrict__ v2y, const em_real_t *__restrict__ v2z,
    const em_real_t *__restrict__ nx,  const em_real_t *__restrict__ ny,  const em_real_t *__restrict__ nz,
    const uint8_t *__restrict__ b_cnt,
    const int32_t *__restrict__ b_idx,
    const em_real_t *__restrict__ b_div,
    const em_real_t *__restrict__ b_coeff,
    const em_real_t *__restrict__ b_vfx, const em_real_t *__restrict__ b_vfy, const em_real_t *__restrict__ b_vfz,
    const em_real_t *__restrict__ px,
    const em_real_t *__restrict__ py,
    const em_real_t *__restrict__ pz,
    const em_real_t *__restrict__ aw,
    const em_real_t *__restrict__ fx,
    const em_real_t *__restrict__ fy,
    const em_real_t *__restrict__ fz,
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_cplx_t *__restrict__ d_Z) {
    const size_t pid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (pid >= n_pairs) return;

    const uint32_t p_orig = pair_p[pid];
    const uint32_t q_orig = pair_q[pid];
    /* Canonical Wilton orientation (outer on min(p,q), analytical on max(p,q))
     * guarantees exact symmetry matching CPU p <= q assembly. */
    const int swapped = (!symmetric_upper && p_orig > q_orig);
    const uint32_t p = swapped ? q_orig : p_orig;
    const uint32_t q = swapped ? p_orig : q_orig;
    const int np_b = (int)b_cnt[p];
    const int nq_b = (int)b_cnt[q];

    em_real_t pa_re[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    em_real_t pa_im[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    em_real_t pb_re[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    em_real_t pb_im[FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB];
    #pragma unroll
    for (int k = 0; k < FD_ASM_MAX_TRIB * FD_ASM_MAX_TRIB; ++k) {
        pa_re[k] = EM_R(0.0); pa_im[k] = EM_R(0.0);
        pb_re[k] = EM_R(0.0); pb_im[k] = EM_R(0.0);
    }

    const em_real_t qv0x = v0x[q], qv0y = v0y[q], qv0z = v0z[q];
    const em_real_t qv1x = v1x[q], qv1y = v1y[q], qv1z = v1z[q];
    const em_real_t qv2x = v2x[q], qv2y = v2y[q], qv2z = v2z[q];
    const em_real_t qnx = nx[q], qny = ny[q], qnz = nz[q];
    const size_t pbase = (size_t)p * (size_t)nq;
    const size_t qbase = (size_t)q * (size_t)nq;

    em_real_t ib_w_sum = EM_R(0.0);
    em_real_t gs_re_sum = EM_R(0.0), gs_im_sum = EM_R(0.0);

    for (int a = 0; a < nq; ++a) {
        const em_real_t rax = px[pbase + (size_t)a];
        const em_real_t ray = py[pbase + (size_t)a];
        const em_real_t raz = pz[pbase + (size_t)a];
        const em_real_t wa = aw[pbase + (size_t)a];

        em_real_t Ib = EM_R(0.0), iax = EM_R(0.0), iay = EM_R(0.0), iaz = EM_R(0.0);
        fd_dev_wilton_tri(rax, ray, raz,
                          qv0x, qv0y, qv0z, qv1x, qv1y, qv1z, qv2x, qv2y, qv2z,
                          qnx, qny, qnz, &Ib, &iax, &iay, &iaz);
        Ib *= inv_4pi;
        iax *= inv_4pi; iay *= inv_4pi; iaz *= inv_4pi;
        ib_w_sum += wa * Ib;

        for (int im = 0; im < np_b; ++im) {
            const size_t fp = ((size_t)p * FD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
            const em_real_t fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
            for (int in = 0; in < nq_b; ++in) {
                const size_t qb = (size_t)q * FD_ASM_MAX_TRIB + (size_t)in;
                const em_real_t cn = b_coeff[qb];
                const em_real_t ivx = (iax + (rax - b_vfx[qb]) * Ib) * cn;
                const em_real_t ivy = (iay + (ray - b_vfy[qb]) * Ib) * cn;
                const em_real_t ivz = (iaz + (raz - b_vfz[qb]) * Ib) * cn;
                pa_re[im * FD_ASM_MAX_TRIB + in] += wa * (fmx * ivx + fmy * ivy + fmz * ivz);
            }
        }

        const em_real_t wa_inv4pi = wa * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const em_real_t dx = rax - px[qbase + (size_t)bp];
            const em_real_t dy = ray - py[qbase + (size_t)bp];
            const em_real_t dz = raz - pz[qbase + (size_t)bp];
            const em_real_t R = fd_dev_sqrt(dx * dx + dy * dy + dz * dz);
            em_real_t gvr, gvi;
            fd_dev_green_smooth(R, k_wave, &gvr, &gvi);
            const em_real_t wab = wa_inv4pi * aw[qbase + (size_t)bp];
            const em_real_t gwr = gvr * wab, gwi = gvi * wab;
            gs_re_sum += gwr;
            gs_im_sum += gwi;
            for (int im = 0; im < np_b; ++im) {
                const size_t fp = ((size_t)p * FD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
                const em_real_t fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const size_t fq = ((size_t)q * FD_ASM_MAX_TRIB + (size_t)in) * (size_t)nq + (size_t)bp;
                    const em_real_t fdot = fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq];
                    const int kidx = im * FD_ASM_MAX_TRIB + in;
                    pa_re[kidx] += gwr * fdot;
                    pa_im[kidx] += gwi * fdot;
                }
            }
        }
    }

    const em_real_t b_re_tot = ib_w_sum + gs_re_sum;
    const em_real_t b_im_tot = gs_im_sum;
    for (int im = 0; im < np_b; ++im) {
        const em_real_t dm = b_div[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
        for (int in = 0; in < nq_b; ++in) {
            const em_real_t dprod = dm * b_div[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
            const int kidx = im * FD_ASM_MAX_TRIB + in;
            pb_re[kidx] = b_re_tot * dprod;
            pb_im[kidx] = b_im_tot * dprod;
        }
    }

    if (p == q) {
        for (int im = 0; im < np_b; ++im) {
            const int m = b_idx[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
            for (int in = im; in < nq_b; ++in) {
                const int n = b_idx[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
                const int k1 = im * FD_ASM_MAX_TRIB + in;
                const int k2 = in * FD_ASM_MAX_TRIB + im;
                const em_real_t da_re = EM_R(0.5) * (pa_re[k1] + pa_re[k2]);
                const em_real_t da_im = EM_R(0.5) * (pa_im[k1] + pa_im[k2]);
                const em_real_t db_re = EM_R(0.5) * (pb_re[k1] + pb_re[k2]);
                const em_real_t db_im = EM_R(0.5) * (pb_im[k1] + pb_im[k2]);
                const em_real_t dz_re = (c_a.re * da_re - c_a.im * da_im) +
                                        (c_b.re * db_re - c_b.im * db_im);
                const em_real_t dz_im = (c_a.re * da_im + c_a.im * da_re) +
                                        (c_b.re * db_im + c_b.im * db_re);
                fd_dev_scatter_sym(row_map, col_map, lld, d_Z, m, n, dz_re, dz_im);
            }
        }
    } else {
        for (int im = 0; im < np_b; ++im) {
            const int m = b_idx[(size_t)p * FD_ASM_MAX_TRIB + (size_t)im];
            for (int in = 0; in < nq_b; ++in) {
                const int n = b_idx[(size_t)q * FD_ASM_MAX_TRIB + (size_t)in];
                const int k1 = im * FD_ASM_MAX_TRIB + in;
                const em_real_t da_re = pa_re[k1], da_im = pa_im[k1];
                const em_real_t db_re = pb_re[k1], db_im = pb_im[k1];
                const em_real_t dz_re = (c_a.re * da_re - c_a.im * da_im) +
                                        (c_b.re * db_re - c_b.im * db_im);
                const em_real_t dz_im = (c_a.re * da_im + c_a.im * da_re) +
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

__global__ static void kernel_fd_add_triplets(
    const fd_asm_triplet_t *__restrict__ trips,
    size_t n_trips,
    em_cplx_t *__restrict__ d_Z) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n_trips) return;
    const size_t idx = trips[i].idx;
    fd_dev_atomic_add(&d_Z[idx].re, trips[i].val.re);
    fd_dev_atomic_add(&d_Z[idx].im, trips[i].val.im);
}

static void free_fd_tier_dev(fd_tri_tier_dev_t *t) {
    if (!t) return;
    if (t->d_px) cudaFree(t->d_px);
    if (t->d_py) cudaFree(t->d_py);
    if (t->d_pz) cudaFree(t->d_pz);
    if (t->d_aw) cudaFree(t->d_aw);
    if (t->d_fx) cudaFree(t->d_fx);
    if (t->d_fy) cudaFree(t->d_fy);
    if (t->d_fz) cudaFree(t->d_fz);
    memset(t, 0, sizeof(*t));
}

extern "C" {

size_t fd_asm_cuda_free_vram(void) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) return 0;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

void fd_asm_cuda_destroy(fd_asm_cuda_t *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->d_trip) cudaFree(ctx->d_trip);
    if (ctx->d_Z_int) cudaFree(ctx->d_Z_int);
    if (ctx->d_counts) cudaFree(ctx->d_counts);
    if (ctx->d_near_p) cudaFree(ctx->d_near_p);
    if (ctx->d_near_q) cudaFree(ctx->d_near_q);
    if (ctx->d_mid_p) cudaFree(ctx->d_mid_p);
    if (ctx->d_mid_q) cudaFree(ctx->d_mid_q);
    if (ctx->d_row_map) cudaFree(ctx->d_row_map);
    if (ctx->d_col_map) cudaFree(ctx->d_col_map);
    if (ctx->d_r_list) cudaFree(ctx->d_r_list);
    if (ctx->d_c_list) cudaFree(ctx->d_c_list);
    for (int k = 0; k < 3; ++k) free_fd_tier_dev(&ctx->tiers[k]);
    if (ctx->d_cx) cudaFree(ctx->d_cx);
    if (ctx->d_cy) cudaFree(ctx->d_cy);
    if (ctx->d_cz) cudaFree(ctx->d_cz);
    if (ctx->d_tri_h) cudaFree(ctx->d_tri_h);
    if (ctx->d_v0x) cudaFree(ctx->d_v0x);
    if (ctx->d_v0y) cudaFree(ctx->d_v0y);
    if (ctx->d_v0z) cudaFree(ctx->d_v0z);
    if (ctx->d_v1x) cudaFree(ctx->d_v1x);
    if (ctx->d_v1y) cudaFree(ctx->d_v1y);
    if (ctx->d_v1z) cudaFree(ctx->d_v1z);
    if (ctx->d_v2x) cudaFree(ctx->d_v2x);
    if (ctx->d_v2y) cudaFree(ctx->d_v2y);
    if (ctx->d_v2z) cudaFree(ctx->d_v2z);
    if (ctx->d_nx) cudaFree(ctx->d_nx);
    if (ctx->d_ny) cudaFree(ctx->d_ny);
    if (ctx->d_nz) cudaFree(ctx->d_nz);
    if (ctx->d_b_cnt) cudaFree(ctx->d_b_cnt);
    if (ctx->d_b_idx) cudaFree(ctx->d_b_idx);
    if (ctx->d_b_div) cudaFree(ctx->d_b_div);
    if (ctx->d_b_coeff) cudaFree(ctx->d_b_coeff);
    if (ctx->d_b_vfx) cudaFree(ctx->d_b_vfx);
    if (ctx->d_b_vfy) cudaFree(ctx->d_b_vfy);
    if (ctx->d_b_vfz) cudaFree(ctx->d_b_vfz);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

int fd_asm_cuda_create(const em_geom_t *g,
                       const em_basis_set_t *b,
                       const fd_asm_tri_tier_desc_t tiers[3],
                       em_real_t near_ratio,
                       em_real_t mid_ratio,
                       fd_asm_cuda_t **out_ctx) {
    if (!g || !b || !tiers || !out_ctx || g->num_tris == 0 || b->num_rwg == 0) {
        return EM_ERR_INVALID_ARG;
    }
    *out_ctx = NULL;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return EM_ERR_SOLVER;
    }

    const size_t nt = g->num_tris;
    for (size_t p = 0; p < nt; ++p) {
        if (b->tri_inc[p].count > FD_ASM_MAX_TRIB) return EM_ERR_SOLVER;
    }

    fd_asm_cuda_t *ctx = (fd_asm_cuda_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return EM_ERR_ALLOC;
    ctx->N = b->num_total;
    ctx->num_tris = nt;
    ctx->near_ratio = near_ratio;
    ctx->mid_ratio = mid_ratio;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        fd_asm_cuda_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    em_real_t *h_cx = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_cy = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_cz = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v0x = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v0y = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v0z = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v1x = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v1y = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v1z = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v2x = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v2y = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_v2z = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_nx = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_ny = (em_real_t *)malloc(nt * sizeof(em_real_t));
    em_real_t *h_nz = (em_real_t *)malloc(nt * sizeof(em_real_t));
    uint8_t *h_bcnt = (uint8_t *)calloc(nt, sizeof(uint8_t));
    int32_t *h_bidx = (int32_t *)calloc(nt * FD_ASM_MAX_TRIB, sizeof(int32_t));
    em_real_t *h_bdiv = (em_real_t *)calloc(nt * FD_ASM_MAX_TRIB, sizeof(em_real_t));
    em_real_t *h_bcoef = (em_real_t *)calloc(nt * FD_ASM_MAX_TRIB, sizeof(em_real_t));
    em_real_t *h_bvfx = (em_real_t *)calloc(nt * FD_ASM_MAX_TRIB, sizeof(em_real_t));
    em_real_t *h_bvfy = (em_real_t *)calloc(nt * FD_ASM_MAX_TRIB, sizeof(em_real_t));
    em_real_t *h_bvfz = (em_real_t *)calloc(nt * FD_ASM_MAX_TRIB, sizeof(em_real_t));

    if (!h_cx || !h_cy || !h_cz || !h_v0x || !h_v0y || !h_v0z ||
        !h_v1x || !h_v1y || !h_v1z || !h_v2x || !h_v2y || !h_v2z ||
        !h_nx || !h_ny || !h_nz || !h_bcnt || !h_bidx || !h_bdiv ||
        !h_bcoef || !h_bvfx || !h_bvfy || !h_bvfz) {
        free(h_cx); free(h_cy); free(h_cz);
        free(h_v0x); free(h_v0y); free(h_v0z);
        free(h_v1x); free(h_v1y); free(h_v1z);
        free(h_v2x); free(h_v2y); free(h_v2z);
        free(h_nx); free(h_ny); free(h_nz);
        free(h_bcnt); free(h_bidx); free(h_bdiv); free(h_bcoef);
        free(h_bvfx); free(h_bvfy); free(h_bvfz);
        fd_asm_cuda_destroy(ctx);
        return EM_ERR_ALLOC;
    }

    for (size_t p = 0; p < nt; ++p) {
        h_cx[p] = g->tri_centroids[p].x;
        h_cy[p] = g->tri_centroids[p].y;
        h_cz[p] = g->tri_centroids[p].z;
        vec3_t v0 = g->verts[g->tris[p][0]];
        vec3_t v1 = g->verts[g->tris[p][1]];
        vec3_t v2 = g->verts[g->tris[p][2]];
        h_v0x[p] = v0.x; h_v0y[p] = v0.y; h_v0z[p] = v0.z;
        h_v1x[p] = v1.x; h_v1y[p] = v1.y; h_v1z[p] = v1.z;
        h_v2x[p] = v2.x; h_v2y[p] = v2.y; h_v2z[p] = v2.z;
        h_nx[p] = g->tri_normals[p].x;
        h_ny[p] = g->tri_normals[p].y;
        h_nz[p] = g->tri_normals[p].z;

        const em_tri_inc_t *inc = &b->tri_inc[p];
        h_bcnt[p] = (uint8_t)inc->count;
        for (int im = 0; im < inc->count; ++im) {
            size_t slot = p * FD_ASM_MAX_TRIB + (size_t)im;
            int m = inc->basis_idx[im];
            int8_t sm = inc->sign[im];
            const em_rwg_basis_t *rm = &b->rwg[m];
            h_bidx[slot] = (int32_t)m;
            h_bdiv[slot] = (sm > 0) ? rm->div_plus : rm->div_minus;
            h_bcoef[slot] = (sm > 0) ? rm->coeff_plus : -rm->coeff_minus;
            vec3_t vf = g->verts[(sm > 0) ? rm->v_free_plus : rm->v_free_minus];
            h_bvfx[slot] = vf.x; h_bvfy[slot] = vf.y; h_bvfz[slot] = vf.z;
        }
    }

    int ok = 1;
    #define FD_ALLOC_CPY(dptr, hptr, bytes) \
        do { \
            if (ok) { \
                if (cudaMalloc(&(dptr), (bytes)) != cudaSuccess || \
                    cudaMemcpy((dptr), (hptr), (bytes), cudaMemcpyHostToDevice) != cudaSuccess) { \
                    ok = 0; \
                } \
            } \
        } while (0)

    FD_ALLOC_CPY(ctx->d_cx, h_cx, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_cy, h_cy, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_cz, h_cz, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_tri_h, g->tri_h, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v0x, h_v0x, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v0y, h_v0y, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v0z, h_v0z, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v1x, h_v1x, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v1y, h_v1y, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v1z, h_v1z, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v2x, h_v2x, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v2y, h_v2y, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_v2z, h_v2z, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_nx, h_nx, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_ny, h_ny, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_nz, h_nz, nt * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_b_cnt, h_bcnt, nt * sizeof(uint8_t));
    FD_ALLOC_CPY(ctx->d_b_idx, h_bidx, nt * FD_ASM_MAX_TRIB * sizeof(int32_t));
    FD_ALLOC_CPY(ctx->d_b_div, h_bdiv, nt * FD_ASM_MAX_TRIB * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_b_coeff, h_bcoef, nt * FD_ASM_MAX_TRIB * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_b_vfx, h_bvfx, nt * FD_ASM_MAX_TRIB * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_b_vfy, h_bvfy, nt * FD_ASM_MAX_TRIB * sizeof(em_real_t));
    FD_ALLOC_CPY(ctx->d_b_vfz, h_bvfz, nt * FD_ASM_MAX_TRIB * sizeof(em_real_t));

    free(h_cx); free(h_cy); free(h_cz);
    free(h_v0x); free(h_v0y); free(h_v0z);
    free(h_v1x); free(h_v1y); free(h_v1z);
    free(h_v2x); free(h_v2y); free(h_v2z);
    free(h_nx); free(h_ny); free(h_nz);
    free(h_bcnt); free(h_bidx); free(h_bdiv); free(h_bcoef);
    free(h_bvfx); free(h_bvfy); free(h_bvfz);

    for (int t = 0; t < 3 && ok; ++t) {
        const int nq = tiers[t].n_pts;
        ctx->tiers[t].n_pts = nq;
        const size_t n_pts_tot = nt * (size_t)nq;
        const size_t n_f_tot = nt * FD_ASM_MAX_TRIB * (size_t)nq;
        em_real_t *h_px = (em_real_t *)malloc(n_pts_tot * sizeof(em_real_t));
        em_real_t *h_py = (em_real_t *)malloc(n_pts_tot * sizeof(em_real_t));
        em_real_t *h_pz = (em_real_t *)malloc(n_pts_tot * sizeof(em_real_t));
        em_real_t *h_fx = (em_real_t *)calloc(n_f_tot, sizeof(em_real_t));
        em_real_t *h_fy = (em_real_t *)calloc(n_f_tot, sizeof(em_real_t));
        em_real_t *h_fz = (em_real_t *)calloc(n_f_tot, sizeof(em_real_t));
        if (!h_px || !h_py || !h_pz || !h_fx || !h_fy || !h_fz) {
            free(h_px); free(h_py); free(h_pz);
            free(h_fx); free(h_fy); free(h_fz);
            ok = 0;
            break;
        }
        for (size_t p = 0; p < nt; ++p) {
            const em_tri_inc_t *inc = &b->tri_inc[p];
            for (int a = 0; a < nq; ++a) {
                size_t pidx = p * (size_t)nq + (size_t)a;
                vec3_t rp = tiers[t].pos[pidx];
                h_px[pidx] = rp.x; h_py[pidx] = rp.y; h_pz[pidx] = rp.z;
                for (int im = 0; im < inc->count; ++im) {
                    int m = inc->basis_idx[im];
                    int8_t sm = inc->sign[im];
                    const em_rwg_basis_t *rm = &b->rwg[m];
                    vec3_t vf = g->verts[(sm > 0) ? rm->v_free_plus : rm->v_free_minus];
                    em_real_t c = (sm > 0) ? rm->coeff_plus : -rm->coeff_minus;
                    size_t fidx = (p * FD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
                    h_fx[fidx] = c * (rp.x - vf.x);
                    h_fy[fidx] = c * (rp.y - vf.y);
                    h_fz[fidx] = c * (rp.z - vf.z);
                }
            }
        }
        FD_ALLOC_CPY(ctx->tiers[t].d_px, h_px, n_pts_tot * sizeof(em_real_t));
        FD_ALLOC_CPY(ctx->tiers[t].d_py, h_py, n_pts_tot * sizeof(em_real_t));
        FD_ALLOC_CPY(ctx->tiers[t].d_pz, h_pz, n_pts_tot * sizeof(em_real_t));
        FD_ALLOC_CPY(ctx->tiers[t].d_aw, tiers[t].aw, n_pts_tot * sizeof(em_real_t));
        FD_ALLOC_CPY(ctx->tiers[t].d_fx, h_fx, n_f_tot * sizeof(em_real_t));
        FD_ALLOC_CPY(ctx->tiers[t].d_fy, h_fy, n_f_tot * sizeof(em_real_t));
        FD_ALLOC_CPY(ctx->tiers[t].d_fz, h_fz, n_f_tot * sizeof(em_real_t));
        free(h_px); free(h_py); free(h_pz);
        free(h_fx); free(h_fy); free(h_fz);
    }

    #undef FD_ALLOC_CPY

    if (ok) {
        size_t c_near = nt * 48u;
        if (c_near < 65536u) c_near = 65536u;
        size_t c_mid = nt * 192u;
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
            ok = 0;
        } else {
            ctx->cap_near = c_near;
            ctx->cap_mid = c_mid;
        }
    }

    if (!ok) {
        fd_asm_cuda_destroy(ctx);
        return EM_ERR_ALLOC;
    }

    *out_ctx = ctx;
    return EM_OK;
}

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
                              em_cplx_t *h_Z_out) {
    if (!ctx || !h_row_map || !h_col_map) return EM_ERR_INVALID_ARG;
    const size_t elems = lld * loc_n;
    if (elems == 0) return EM_OK;

    em_cplx_t *d_Z = d_Z_ext;
    if (!d_Z) {
        if (elems > ctx->d_Z_int_cap) {
            if (ctx->d_Z_int) { cudaFree(ctx->d_Z_int); ctx->d_Z_int = NULL; }
            ctx->d_Z_int_cap = 0;
            if (cudaMalloc(&ctx->d_Z_int, elems * sizeof(em_cplx_t)) != cudaSuccess) {
                return EM_ERR_ALLOC;
            }
            ctx->d_Z_int_cap = elems;
        }
        d_Z = ctx->d_Z_int;
    }

    if (cudaMemsetAsync(d_Z, 0, elems * sizeof(em_cplx_t), ctx->stream) != cudaSuccess ||
        cudaMemsetAsync(ctx->d_counts, 0, 2 * sizeof(uint32_t), ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_row_map, h_row_map, ctx->N * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_col_map, h_col_map, ctx->N * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return EM_ERR_SOLVER;
    }

    if (n_r > 0 && n_c > 0) {
        if (!h_r_list || !h_c_list) return EM_ERR_INVALID_ARG;
        if (cudaMemcpyAsync(ctx->d_r_list, h_r_list, n_r * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_c_list, h_c_list, n_c * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }

        const em_real_t inv_4pi = EM_R(1.0) / (EM_R(4.0) * EM_PI);
        const dim3 block(FD_ASM_TILE, FD_ASM_TILE);
        const dim3 grid((unsigned int)((n_c + FD_ASM_TILE - 1u) / FD_ASM_TILE),
                        (unsigned int)((n_r + FD_ASM_TILE - 1u) / FD_ASM_TILE));

        const fd_tri_tier_dev_t *tf = &ctx->tiers[2];
        if (tf->n_pts <= FD_ASM_MAX_FAR_Q) {
            kernel_fd_far_tiled<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, symmetric_upper,
                tf->n_pts, k_wave, inv_4pi, c_a, c_b, ctx->near_ratio, ctx->mid_ratio,
                ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tf->d_px, tf->d_py, tf->d_pz, tf->d_aw, tf->d_fx, tf->d_fy, tf->d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_Z,
                ctx->d_counts, ctx->d_near_p, ctx->d_near_q, ctx->cap_near,
                ctx->d_mid_p, ctx->d_mid_q, ctx->cap_mid);
        } else {
            kernel_fd_far_global<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, symmetric_upper,
                tf->n_pts, k_wave, inv_4pi, c_a, c_b, ctx->near_ratio, ctx->mid_ratio,
                ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tf->d_px, tf->d_py, tf->d_pz, tf->d_aw, tf->d_fx, tf->d_fy, tf->d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_Z,
                ctx->d_counts, ctx->d_near_p, ctx->d_near_q, ctx->cap_near,
                ctx->d_mid_p, ctx->d_mid_q, ctx->cap_mid);
        }

        uint32_t h_counts[2] = {0u, 0u};
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_counts, ctx->d_counts, 2 * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
            cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }

        if ((size_t)h_counts[0] > ctx->cap_near || (size_t)h_counts[1] > ctx->cap_mid) {
            if ((size_t)h_counts[0] > ctx->cap_near) {
                cudaFree(ctx->d_near_p); cudaFree(ctx->d_near_q);
                ctx->d_near_p = NULL; ctx->d_near_q = NULL; ctx->cap_near = 0;
                size_t nc = (size_t)h_counts[0];
                if (cudaMalloc(&ctx->d_near_p, nc * sizeof(uint32_t)) != cudaSuccess ||
                    cudaMalloc(&ctx->d_near_q, nc * sizeof(uint32_t)) != cudaSuccess) {
                    return EM_ERR_ALLOC;
                }
                ctx->cap_near = nc;
            }
            if ((size_t)h_counts[1] > ctx->cap_mid) {
                cudaFree(ctx->d_mid_p); cudaFree(ctx->d_mid_q);
                ctx->d_mid_p = NULL; ctx->d_mid_q = NULL; ctx->cap_mid = 0;
                size_t mc = (size_t)h_counts[1];
                if (cudaMalloc(&ctx->d_mid_p, mc * sizeof(uint32_t)) != cudaSuccess ||
                    cudaMalloc(&ctx->d_mid_q, mc * sizeof(uint32_t)) != cudaSuccess) {
                    return EM_ERR_ALLOC;
                }
                ctx->cap_mid = mc;
            }
            if (cudaMemsetAsync(ctx->d_counts, 0, 2 * sizeof(uint32_t), ctx->stream) != cudaSuccess) {
                return EM_ERR_SOLVER;
            }
            kernel_fd_collect_near_mid<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, symmetric_upper,
                ctx->near_ratio, ctx->mid_ratio,
                ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h, ctx->d_b_cnt,
                ctx->d_counts, ctx->d_near_p, ctx->d_near_q, ctx->cap_near,
                ctx->d_mid_p, ctx->d_mid_q, ctx->cap_mid);
            if (cudaGetLastError() != cudaSuccess) return EM_ERR_SOLVER;
        }

        if (h_counts[1] > 0) {
            const fd_tri_tier_dev_t *tm = &ctx->tiers[1];
            unsigned int thr = 256u;
            unsigned int blk = (unsigned int)(((size_t)h_counts[1] + thr - 1u) / thr);
            kernel_fd_mid_pairs<<<blk, thr, 0, ctx->stream>>>(
                ctx->d_mid_p, ctx->d_mid_q, (size_t)h_counts[1], symmetric_upper,
                tm->n_pts, k_wave, inv_4pi, c_a, c_b,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tm->d_px, tm->d_py, tm->d_pz, tm->d_aw, tm->d_fx, tm->d_fy, tm->d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_Z);
            if (cudaGetLastError() != cudaSuccess) return EM_ERR_SOLVER;
        }

        if (h_counts[0] > 0) {
            const fd_tri_tier_dev_t *tn = &ctx->tiers[0];
            unsigned int thr = 256u;
            unsigned int blk = (unsigned int)(((size_t)h_counts[0] + thr - 1u) / thr);
            kernel_fd_near_pairs<<<blk, thr, 0, ctx->stream>>>(
                ctx->d_near_p, ctx->d_near_q, (size_t)h_counts[0], symmetric_upper,
                tn->n_pts, k_wave, inv_4pi, c_a, c_b,
                ctx->d_v0x, ctx->d_v0y, ctx->d_v0z,
                ctx->d_v1x, ctx->d_v1y, ctx->d_v1z,
                ctx->d_v2x, ctx->d_v2y, ctx->d_v2z,
                ctx->d_nx, ctx->d_ny, ctx->d_nz,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div, ctx->d_b_coeff,
                ctx->d_b_vfx, ctx->d_b_vfy, ctx->d_b_vfz,
                tn->d_px, tn->d_py, tn->d_pz, tn->d_aw, tn->d_fx, tn->d_fy, tn->d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_Z);
            if (cudaGetLastError() != cudaSuccess) return EM_ERR_SOLVER;
        }
    }

    if (h_Z_out) {
        if (cudaMemcpyAsync(h_Z_out, d_Z, elems * sizeof(em_cplx_t),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return EM_ERR_SOLVER;
    }
    return EM_OK;
}

int fd_asm_cuda_add_triplets(fd_asm_cuda_t *ctx,
                             em_cplx_t *d_Z_ext,
                             const fd_asm_triplet_t *h_triplets,
                             size_t n_triplets) {
    if (!ctx || !d_Z_ext) return EM_ERR_INVALID_ARG;
    if (n_triplets == 0) return EM_OK;
    if (!h_triplets) return EM_ERR_INVALID_ARG;

    const size_t chunk_cap = 262144u;
    size_t want = (n_triplets < chunk_cap) ? n_triplets : chunk_cap;
    if (want > ctx->d_trip_cap) {
        if (ctx->d_trip) { cudaFree(ctx->d_trip); ctx->d_trip = NULL; ctx->d_trip_cap = 0; }
        if (cudaMalloc(&ctx->d_trip, want * sizeof(fd_asm_triplet_t)) != cudaSuccess) {
            return EM_ERR_ALLOC;
        }
        ctx->d_trip_cap = want;
    }

    size_t off = 0;
    while (off < n_triplets) {
        size_t cnt = n_triplets - off;
        if (cnt > ctx->d_trip_cap) cnt = ctx->d_trip_cap;
        if (cudaMemcpyAsync(ctx->d_trip, h_triplets + off,
                            cnt * sizeof(fd_asm_triplet_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
        unsigned int thr = 256u;
        unsigned int blk = (unsigned int)((cnt + thr - 1u) / thr);
        kernel_fd_add_triplets<<<blk, thr, 0, ctx->stream>>>(ctx->d_trip, cnt, d_Z_ext);
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
        off += cnt;
    }
    return EM_OK;
}

} /* extern "C" */

#endif /* EM_ENABLE_CUDA */
