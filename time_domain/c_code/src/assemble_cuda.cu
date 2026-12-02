#ifdef EM_ENABLE_CUDA

#include "assemble_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TD_ASM_MAX_TRIB  4
#define TD_ASM_TILE      16
#define TD_ASM_MAX_FAR_Q 7

#if EM_USE_FLOAT
__device__ static __forceinline__ float td_dev_sqrt(float x) { return sqrtf(x); }
__device__ static __forceinline__ float td_dev_exp(float x) { return expf(x); }
__device__ static __forceinline__ float td_dev_expm1(float x) { return expm1f(x); }
__device__ static __forceinline__ float td_dev_log(float x) { return logf(x); }
__device__ static __forceinline__ float td_dev_fabs(float x) { return fabsf(x); }
__device__ static __forceinline__ float td_dev_atan2(float y, float x) { return atan2f(y, x); }
__device__ static __forceinline__ float td_dev_fmax(float a, float b) { return fmaxf(a, b); }
#else
__device__ static __forceinline__ double td_dev_sqrt(double x) { return sqrt(x); }
__device__ static __forceinline__ double td_dev_exp(double x) { return exp(x); }
__device__ static __forceinline__ double td_dev_expm1(double x) { return expm1(x); }
__device__ static __forceinline__ double td_dev_log(double x) { return log(x); }
__device__ static __forceinline__ double td_dev_fabs(double x) { return fabs(x); }
__device__ static __forceinline__ double td_dev_atan2(double y, double x) { return atan2(y, x); }
__device__ static __forceinline__ double td_dev_fmax(double a, double b) { return fmax(a, b); }
#endif

__device__ static __forceinline__ void td_dev_atomic_add(em_real_t *addr,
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

__device__ static __forceinline__ void td_dev_add_ab(
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_real_t *__restrict__ d_A,
    em_real_t *__restrict__ d_B,
    int m, int n, em_real_t da, em_real_t db) {
    const int lr = row_map[m];
    const int lc = col_map[n];
    if (lr >= 0 && lc >= 0) {
        const size_t idx = (size_t)lc * lld + (size_t)lr;
        td_dev_atomic_add(d_A + idx, da);
        td_dev_atomic_add(d_B + idx, db);
    }
}

__device__ static __forceinline__ void td_dev_scatter_sym(
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_real_t *__restrict__ d_A,
    em_real_t *__restrict__ d_B,
    int m, int n, em_real_t da, em_real_t db) {
    td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
    if (m != n) {
        td_dev_add_ab(row_map, col_map, lld, d_A, d_B, n, m, da, db);
    }
}

__device__ static __forceinline__ void td_dev_scatter_pair_both(
    const int32_t *__restrict__ row_map,
    const int32_t *__restrict__ col_map,
    size_t lld,
    em_real_t *__restrict__ d_A,
    em_real_t *__restrict__ d_B,
    int m, int n, em_real_t da, em_real_t db) {
    if (m == n) {
        td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, m,
                      EM_R(2.0) * da, EM_R(2.0) * db);
    } else {
        td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
        td_dev_add_ab(row_map, col_map, lld, d_A, d_B, n, m, da, db);
    }
}

/* Exact device port of singularity.c: safe_log_ratio & em_wilton_tri_integrals */
__device__ static __forceinline__ em_real_t td_dev_safe_log_ratio(
    em_real_t R0_sq, em_real_t lm, em_real_t lp, em_real_t Rm, em_real_t Rp) {
    if (lm >= EM_R(0.0)) {
        return td_dev_log((Rp + lp) / (Rm + lm));
    }
    if (lp <= EM_R(0.0)) {
        return td_dev_log((Rm - lm) / (Rp - lp));
    }
    return td_dev_log(((Rp + lp) * (Rm - lm)) / R0_sq);
}

__device__ static void td_dev_wilton_tri(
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
    const em_real_t ad = td_dev_fabs(d);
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
        const em_real_t L = td_dev_sqrt(ex * ex + ey * ey + ez * ez);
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
        const em_real_t Rm = td_dev_sqrt(R0_sq + lm * lm);
        const em_real_t Rp = td_dev_sqrt(R0_sq + lp * lp);

        em_real_t f2 = EM_R(0.0);
        em_real_t f3 = EM_R(0.0);
        const em_real_t tol_sq = r0_tol_fac * L * L;
        if (R0_sq > tol_sq) {
            f2 = td_dev_safe_log_ratio(R0_sq, lm, lp, Rm, Rp);
            if (ad > lin_tol_fac * L && td_dev_fabs(P0) > lin_tol_fac * L) {
                const em_real_t t_p = td_dev_atan2(P0 * lp, R0_sq + ad * Rp);
                const em_real_t t_m = td_dev_atan2(P0 * lm, R0_sq + ad * Rm);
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

__device__ static __forceinline__ em_real_t td_dev_yukawa_smooth(em_real_t R,
                                                                 em_real_t kappa) {
    const em_real_t x = kappa * R;
#if EM_USE_FLOAT
    const em_real_t x_tol = EM_R(1e-2);
#else
    const em_real_t x_tol = EM_R(1e-4);
#endif
    if (x < x_tol) {
        const em_real_t poly =
            EM_R(1.0) +
            x * (EM_R(-0.5) +
                 x * (EM_R(1.0 / 6.0) +
                      x * (EM_R(-1.0 / 24.0) + x * EM_R(1.0 / 120.0))));
        return -kappa * poly;
    }
    return td_dev_expm1(-x) / R;
}

typedef struct {
    int n_pts;
    em_real_t *d_px;
    em_real_t *d_py;
    em_real_t *d_pz;
    em_real_t *d_aw;
    em_real_t *d_fx; /* [nt * 4 * n_pts] */
    em_real_t *d_fy;
    em_real_t *d_fz;
} td_tri_tier_dev_t;

struct em_asm_cuda {
    size_t N;
    size_t num_tris;
    em_real_t near_ratio;
    em_real_t mid_ratio;
    cudaStream_t stream;

    /* Per-triangle geometry & RWG incidence */
    em_real_t *d_cx, *d_cy, *d_cz, *d_tri_h;
    em_real_t *d_v0x, *d_v0y, *d_v0z;
    em_real_t *d_v1x, *d_v1y, *d_v1z;
    em_real_t *d_v2x, *d_v2y, *d_v2z;
    em_real_t *d_nx, *d_ny, *d_nz;

    uint8_t *d_b_cnt;
    int32_t *d_b_idx;   /* [nt * 4] */
    em_real_t *d_b_div; /* [nt * 4] */
    em_real_t *d_b_coeff; /* [nt * 4] */
    em_real_t *d_b_vfx, *d_b_vfy, *d_b_vfz; /* [nt * 4] */

    td_tri_tier_dev_t tiers[3];

    /* Active target mappings and index lists */
    int32_t *d_row_map;
    int32_t *d_col_map;
    uint32_t *d_r_list;
    uint32_t *d_c_list;

    /* On-the-fly collected near/mid pair lists */
    uint32_t *d_counts; /* [2]: near, mid */
    uint32_t *d_near_p, *d_near_q;
    size_t cap_near;
    uint32_t *d_mid_p, *d_mid_q;
    size_t cap_mid;

    /* Internal target buffers when caller passes NULL d_A_ext / d_B_ext */
    em_real_t *d_A_int;
    em_real_t *d_B_int;
    size_t d_int_cap;
};

/*
 * 16x16 shared-memory tiled far-tier kernel (nq_far <= TD_ASM_MAX_FAR_Q).
 * Computes tier-2 (far) pairs immediately and collects tier-0 (near) and
 * tier-1 (mid) pairs into compact GPU lists in a single pass.
 */
__global__ static void kernel_td_far_tiled(
    const uint32_t *__restrict__ r_list, size_t n_r,
    const uint32_t *__restrict__ c_list, size_t n_c,
    int symmetric_upper,
    int nq,
    em_real_t kappa,
    em_real_t inv_4pi,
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
    em_real_t *__restrict__ d_A,
    em_real_t *__restrict__ d_B,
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
    const size_t ri = (size_t)blockIdx.y * TD_ASM_TILE + (size_t)ty;
    const size_t ci = (size_t)blockIdx.x * TD_ASM_TILE + (size_t)tx;

    __shared__ uint32_t s_p[TD_ASM_TILE];
    __shared__ uint32_t s_q[TD_ASM_TILE];
    __shared__ em_real_t s_pcx[TD_ASM_TILE], s_pcy[TD_ASM_TILE], s_pcz[TD_ASM_TILE], s_ph[TD_ASM_TILE];
    __shared__ em_real_t s_qcx[TD_ASM_TILE], s_qcy[TD_ASM_TILE], s_qcz[TD_ASM_TILE], s_qh[TD_ASM_TILE];
    __shared__ uint8_t s_pcnt[TD_ASM_TILE], s_qcnt[TD_ASM_TILE];
    __shared__ int32_t s_pidx[TD_ASM_TILE][TD_ASM_MAX_TRIB];
    __shared__ int32_t s_qidx[TD_ASM_TILE][TD_ASM_MAX_TRIB];
    __shared__ em_real_t s_pdiv[TD_ASM_TILE][TD_ASM_MAX_TRIB];
    __shared__ em_real_t s_qdiv[TD_ASM_TILE][TD_ASM_MAX_TRIB];
    __shared__ em_real_t s_ppx[TD_ASM_TILE][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_ppy[TD_ASM_TILE][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_ppz[TD_ASM_TILE][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_paw[TD_ASM_TILE][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qpx[TD_ASM_TILE][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qpy[TD_ASM_TILE][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qpz[TD_ASM_TILE][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qaw[TD_ASM_TILE][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_pfx[TD_ASM_TILE][TD_ASM_MAX_TRIB][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_pfy[TD_ASM_TILE][TD_ASM_MAX_TRIB][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_pfz[TD_ASM_TILE][TD_ASM_MAX_TRIB][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qfx[TD_ASM_TILE][TD_ASM_MAX_TRIB][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qfy[TD_ASM_TILE][TD_ASM_MAX_TRIB][TD_ASM_MAX_FAR_Q];
    __shared__ em_real_t s_qfz[TD_ASM_TILE][TD_ASM_MAX_TRIB][TD_ASM_MAX_FAR_Q];

    if (tx == 0 && ri < n_r) {
        const uint32_t p = r_list[ri];
        s_p[ty] = p;
        s_pcx[ty] = cx[p]; s_pcy[ty] = cy[p]; s_pcz[ty] = cz[p]; s_ph[ty] = tri_h[p];
        const uint8_t cnt = b_cnt[p];
        s_pcnt[ty] = cnt;
        for (int im = 0; im < cnt; ++im) {
            s_pidx[ty][im] = b_idx[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
            s_pdiv[ty][im] = b_div[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
            const size_t fbase = ((size_t)p * TD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq;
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
            s_qidx[tx][in] = b_idx[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
            s_qdiv[tx][in] = b_div[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
            const size_t fbase = ((size_t)q * TD_ASM_MAX_TRIB + (size_t)in) * (size_t)nq;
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
        const em_real_t d = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const em_real_t h = td_dev_fmax(s_ph[ty], s_qh[tx]);
        if (d < near_ratio * h) tier = 0;
        else if (d < mid_ratio * h) tier = 1;
    }

    if (tier == 0) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if ((size_t)slot < cap_near) {
            d_near_p[slot] = p;
            d_near_q[slot] = q;
        }
        return;
    }
    if (tier == 1) {
        const uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if ((size_t)slot < cap_mid) {
            d_mid_p[slot] = p;
            d_mid_q[slot] = q;
        }
        return;
    }

    em_real_t pa[TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB];
    #pragma unroll
    for (int k = 0; k < TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB; ++k) pa[k] = EM_R(0.0);
    em_real_t g_sum = EM_R(0.0);

    for (int a = 0; a < nq; ++a) {
        const em_real_t rax = s_ppx[ty][a];
        const em_real_t ray = s_ppy[ty][a];
        const em_real_t raz = s_ppz[ty][a];
        const em_real_t wa = s_paw[ty][a] * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const em_real_t dx = rax - s_qpx[tx][bp];
            const em_real_t dy = ray - s_qpy[tx][bp];
            const em_real_t dz = raz - s_qpz[tx][bp];
            const em_real_t R = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const em_real_t gw = wa * s_qaw[tx][bp] * td_dev_exp(-kappa * R) / R;
            g_sum += gw;
            for (int im = 0; im < np_b; ++im) {
                const em_real_t fmx = s_pfx[ty][im][a];
                const em_real_t fmy = s_pfy[ty][im][a];
                const em_real_t fmz = s_pfz[ty][im][a];
                for (int in = 0; in < nq_b; ++in) {
                    const em_real_t fdot = fmx * s_qfx[tx][in][bp] +
                                           fmy * s_qfy[tx][in][bp] +
                                           fmz * s_qfz[tx][in][bp];
                    pa[im * TD_ASM_MAX_TRIB + in] += gw * fdot;
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const int m = s_pidx[ty][im];
        const em_real_t dm = s_pdiv[ty][im];
        for (int in = 0; in < nq_b; ++in) {
            const int n = s_qidx[tx][in];
            const em_real_t da = pa[im * TD_ASM_MAX_TRIB + in];
            const em_real_t db = g_sum * dm * s_qdiv[tx][in];
            if (symmetric_upper) {
                td_dev_scatter_pair_both(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            } else {
                td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            }
        }
    }
}

/* Global-memory fallback for custom quad_tri_far > TD_ASM_MAX_FAR_Q */
__global__ static void kernel_td_far_global(
    const uint32_t *__restrict__ r_list, size_t n_r,
    const uint32_t *__restrict__ c_list, size_t n_c,
    int symmetric_upper,
    int nq,
    em_real_t kappa,
    em_real_t inv_4pi,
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
    em_real_t *__restrict__ d_A,
    em_real_t *__restrict__ d_B,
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
        const em_real_t dx = cx[p] - cx[q];
        const em_real_t dy = cy[p] - cy[q];
        const em_real_t dz = cz[p] - cz[q];
        const em_real_t d = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
        const em_real_t h = td_dev_fmax(tri_h[p], tri_h[q]);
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

    em_real_t pa[TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB];
    #pragma unroll
    for (int k = 0; k < TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB; ++k) pa[k] = EM_R(0.0);
    em_real_t g_sum = EM_R(0.0);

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
            const em_real_t R = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const em_real_t gw = wa * aw[qbase + (size_t)bp] * td_dev_exp(-kappa * R) / R;
            g_sum += gw;
            for (int im = 0; im < np_b; ++im) {
                const size_t fp = ((size_t)p * TD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
                const em_real_t fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const size_t fq = ((size_t)q * TD_ASM_MAX_TRIB + (size_t)in) * (size_t)nq + (size_t)bp;
                    pa[im * TD_ASM_MAX_TRIB + in] += gw * (fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq]);
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const int m = b_idx[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
        const em_real_t dm = b_div[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
        for (int in = 0; in < nq_b; ++in) {
            const int n = b_idx[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
            const em_real_t da = pa[im * TD_ASM_MAX_TRIB + in];
            const em_real_t db = g_sum * dm * b_div[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
            if (symmetric_upper) {
                td_dev_scatter_pair_both(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            } else {
                td_dev_add_ab(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            }
        }
    }
}

/* Re-collection kernel only triggered if initial near/mid pair buffer overflowed */
__global__ static void kernel_td_collect_near_mid(
    const uint32_t *__restrict__ r_list, size_t n_r,
    const uint32_t *__restrict__ c_list, size_t n_c,
    int symmetric_upper,
    em_real_t near_ratio,
    em_real_t mid_ratio,
    const em_real_t *__restrict__ cx,
    const em_real_t *__restrict__ cy,
    const em_real_t *__restrict__ cz,
    const em_real_t *__restrict__ tri_h,
    const uint8_t *__restrict__ b_cnt,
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
    if (b_cnt[p] == 0 || b_cnt[q] == 0) return;

    if (p == q) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if ((size_t)slot < cap_near) { d_near_p[slot] = p; d_near_q[slot] = q; }
        return;
    }
    const em_real_t dx = cx[p] - cx[q];
    const em_real_t dy = cy[p] - cy[q];
    const em_real_t dz = cz[p] - cz[q];
    const em_real_t d = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
    const em_real_t h = td_dev_fmax(tri_h[p], tri_h[q]);
    if (d < near_ratio * h) {
        const uint32_t slot = atomicAdd(&d_counts[0], 1u);
        if ((size_t)slot < cap_near) { d_near_p[slot] = p; d_near_q[slot] = q; }
    } else if (d < mid_ratio * h) {
        const uint32_t slot = atomicAdd(&d_counts[1], 1u);
        if ((size_t)slot < cap_mid) { d_mid_p[slot] = p; d_mid_q[slot] = q; }
    }
}

/* Tier 1 (mid) homogeneous pair kernel */
__global__ static void kernel_td_mid_pairs(
    const uint32_t *__restrict__ pair_p,
    const uint32_t *__restrict__ pair_q,
    size_t n_pairs,
    int symmetric_upper,
    int nq,
    em_real_t kappa,
    em_real_t inv_4pi,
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
    em_real_t *__restrict__ d_A,
    em_real_t *__restrict__ d_B) {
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

    em_real_t pa[TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB];
    #pragma unroll
    for (int k = 0; k < TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB; ++k) pa[k] = EM_R(0.0);
    em_real_t g_sum = EM_R(0.0);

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
            const em_real_t R = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const em_real_t gw = wa * aw[qbase + (size_t)bp] * td_dev_exp(-kappa * R) / R;
            g_sum += gw;
            for (int im = 0; im < np_b; ++im) {
                const size_t fp = ((size_t)p * TD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
                const em_real_t fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const size_t fq = ((size_t)q * TD_ASM_MAX_TRIB + (size_t)in) * (size_t)nq + (size_t)bp;
                    pa[im * TD_ASM_MAX_TRIB + in] += gw * (fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq]);
                }
            }
        }
    }

    for (int im = 0; im < np_b; ++im) {
        const int m = b_idx[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
        const em_real_t dm = b_div[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
        for (int in = 0; in < nq_b; ++in) {
            const int n = b_idx[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
            const em_real_t da = pa[im * TD_ASM_MAX_TRIB + in];
            const em_real_t db = g_sum * dm * b_div[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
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

/* Tier 0 (near + self): analytical Wilton 1/R + smooth Yukawa remainder */
__global__ static void kernel_td_near_pairs(
    const uint32_t *__restrict__ pair_p,
    const uint32_t *__restrict__ pair_q,
    size_t n_pairs,
    int symmetric_upper,
    int nq,
    em_real_t kappa,
    em_real_t inv_4pi,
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
    em_real_t *__restrict__ d_A,
    em_real_t *__restrict__ d_B) {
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

    em_real_t pa[TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB];
    em_real_t pb[TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB];
    #pragma unroll
    for (int k = 0; k < TD_ASM_MAX_TRIB * TD_ASM_MAX_TRIB; ++k) {
        pa[k] = EM_R(0.0);
        pb[k] = EM_R(0.0);
    }

    const em_real_t qv0x = v0x[q], qv0y = v0y[q], qv0z = v0z[q];
    const em_real_t qv1x = v1x[q], qv1y = v1y[q], qv1z = v1z[q];
    const em_real_t qv2x = v2x[q], qv2y = v2y[q], qv2z = v2z[q];
    const em_real_t qnx = nx[q], qny = ny[q], qnz = nz[q];

    const size_t pbase = (size_t)p * (size_t)nq;
    const size_t qbase = (size_t)q * (size_t)nq;

    em_real_t g_smooth_sum = EM_R(0.0);
    em_real_t ib_w_sum = EM_R(0.0);

    for (int a = 0; a < nq; ++a) {
        const em_real_t rax = px[pbase + (size_t)a];
        const em_real_t ray = py[pbase + (size_t)a];
        const em_real_t raz = pz[pbase + (size_t)a];
        const em_real_t wa = aw[pbase + (size_t)a];

        em_real_t Ib = EM_R(0.0), iax = EM_R(0.0), iay = EM_R(0.0), iaz = EM_R(0.0);
        td_dev_wilton_tri(rax, ray, raz,
                          qv0x, qv0y, qv0z, qv1x, qv1y, qv1z, qv2x, qv2y, qv2z,
                          qnx, qny, qnz, &Ib, &iax, &iay, &iaz);
        Ib *= inv_4pi;
        iax *= inv_4pi; iay *= inv_4pi; iaz *= inv_4pi;
        ib_w_sum += wa * Ib;

        for (int im = 0; im < np_b; ++im) {
            const size_t fp = ((size_t)p * TD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
            const em_real_t fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
            for (int in = 0; in < nq_b; ++in) {
                const size_t qb = (size_t)q * TD_ASM_MAX_TRIB + (size_t)in;
                const em_real_t cn = b_coeff[qb];
                const em_real_t ivx = (iax + (rax - b_vfx[qb]) * Ib) * cn;
                const em_real_t ivy = (iay + (ray - b_vfy[qb]) * Ib) * cn;
                const em_real_t ivz = (iaz + (raz - b_vfz[qb]) * Ib) * cn;
                pa[im * TD_ASM_MAX_TRIB + in] += wa * (fmx * ivx + fmy * ivy + fmz * ivz);
            }
        }

        const em_real_t wa_inv4pi = wa * inv_4pi;
        for (int bp = 0; bp < nq; ++bp) {
            const em_real_t dx = rax - px[qbase + (size_t)bp];
            const em_real_t dy = ray - py[qbase + (size_t)bp];
            const em_real_t dz = raz - pz[qbase + (size_t)bp];
            const em_real_t R = td_dev_sqrt(dx * dx + dy * dy + dz * dz);
            const em_real_t gw = wa_inv4pi * aw[qbase + (size_t)bp] *
                                 td_dev_yukawa_smooth(R, kappa);
            g_smooth_sum += gw;
            for (int im = 0; im < np_b; ++im) {
                const size_t fp = ((size_t)p * TD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
                const em_real_t fmx = fx[fp], fmy = fy[fp], fmz = fz[fp];
                for (int in = 0; in < nq_b; ++in) {
                    const size_t fq = ((size_t)q * TD_ASM_MAX_TRIB + (size_t)in) * (size_t)nq + (size_t)bp;
                    pa[im * TD_ASM_MAX_TRIB + in] += gw * (fmx * fx[fq] + fmy * fy[fq] + fmz * fz[fq]);
                }
            }
        }
    }

    const em_real_t b_scalar = ib_w_sum + g_smooth_sum;
    for (int im = 0; im < np_b; ++im) {
        const em_real_t dm = b_div[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
        for (int in = 0; in < nq_b; ++in) {
            const em_real_t dn = b_div[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
            pb[im * TD_ASM_MAX_TRIB + in] = b_scalar * dm * dn;
        }
    }

    if (p == q) {
        for (int im = 0; im < np_b; ++im) {
            const int m = b_idx[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
            for (int in = im; in < nq_b; ++in) {
                const int n = b_idx[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
                const em_real_t da = EM_R(0.5) * (pa[im * TD_ASM_MAX_TRIB + in] +
                                                  pa[in * TD_ASM_MAX_TRIB + im]);
                const em_real_t db = EM_R(0.5) * (pb[im * TD_ASM_MAX_TRIB + in] +
                                                  pb[in * TD_ASM_MAX_TRIB + im]);
                td_dev_scatter_sym(row_map, col_map, lld, d_A, d_B, m, n, da, db);
            }
        }
    } else {
        for (int im = 0; im < np_b; ++im) {
            const int m = b_idx[(size_t)p * TD_ASM_MAX_TRIB + (size_t)im];
            for (int in = 0; in < nq_b; ++in) {
                const int n = b_idx[(size_t)q * TD_ASM_MAX_TRIB + (size_t)in];
                const em_real_t da = pa[im * TD_ASM_MAX_TRIB + in];
                const em_real_t db = pb[im * TD_ASM_MAX_TRIB + in];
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

__global__ static void kernel_td_combine_z(em_real_t *__restrict__ d_A,
                                           const em_real_t *__restrict__ d_B,
                                           size_t count,
                                           em_real_t c_a,
                                           em_real_t c_b) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= count) return;
    d_A[i] = c_a * d_A[i] + c_b * d_B[i];
}

static void free_td_tier_dev(td_tri_tier_dev_t *t) {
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

size_t em_asm_cuda_free_vram(void) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

void em_asm_cuda_destroy(em_asm_cuda_t *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->d_A_int) cudaFree(ctx->d_A_int);
    if (ctx->d_B_int) cudaFree(ctx->d_B_int);
    if (ctx->d_counts) cudaFree(ctx->d_counts);
    if (ctx->d_near_p) cudaFree(ctx->d_near_p);
    if (ctx->d_near_q) cudaFree(ctx->d_near_q);
    if (ctx->d_mid_p) cudaFree(ctx->d_mid_p);
    if (ctx->d_mid_q) cudaFree(ctx->d_mid_q);
    if (ctx->d_row_map) cudaFree(ctx->d_row_map);
    if (ctx->d_col_map) cudaFree(ctx->d_col_map);
    if (ctx->d_r_list) cudaFree(ctx->d_r_list);
    if (ctx->d_c_list) cudaFree(ctx->d_c_list);
    for (int k = 0; k < 3; ++k) free_td_tier_dev(&ctx->tiers[k]);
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

int em_asm_cuda_create(const em_geom_t *g,
                       const em_basis_set_t *b,
                       const em_asm_tri_tier_desc_t tiers[3],
                       em_real_t near_ratio,
                       em_real_t mid_ratio,
                       em_asm_cuda_t **out_ctx) {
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
        if (b->tri_inc[p].count > TD_ASM_MAX_TRIB) {
            return EM_ERR_SOLVER; /* non-manifold >4 bases/tri: fallback to CPU */
        }
    }

    em_asm_cuda_t *ctx = (em_asm_cuda_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return EM_ERR_ALLOC;
    ctx->N = b->num_total;
    ctx->num_tris = nt;
    ctx->near_ratio = near_ratio;
    ctx->mid_ratio = mid_ratio;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        em_asm_cuda_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    /* Pack triangle geometry + basis incidence on host */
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
    int32_t *h_bidx = (int32_t *)calloc(nt * TD_ASM_MAX_TRIB, sizeof(int32_t));
    em_real_t *h_bdiv = (em_real_t *)calloc(nt * TD_ASM_MAX_TRIB, sizeof(em_real_t));
    em_real_t *h_bcoef = (em_real_t *)calloc(nt * TD_ASM_MAX_TRIB, sizeof(em_real_t));
    em_real_t *h_bvfx = (em_real_t *)calloc(nt * TD_ASM_MAX_TRIB, sizeof(em_real_t));
    em_real_t *h_bvfy = (em_real_t *)calloc(nt * TD_ASM_MAX_TRIB, sizeof(em_real_t));
    em_real_t *h_bvfz = (em_real_t *)calloc(nt * TD_ASM_MAX_TRIB, sizeof(em_real_t));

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
        em_asm_cuda_destroy(ctx);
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
            size_t slot = p * TD_ASM_MAX_TRIB + (size_t)im;
            int m = inc->basis_idx[im];
            int8_t sm = inc->sign[im];
            const em_rwg_basis_t *rm = &b->rwg[m];
            h_bidx[slot] = (int32_t)m;
            h_bdiv[slot] = (sm > 0) ? rm->div_plus : rm->div_minus;
            h_bcoef[slot] = (sm > 0) ? rm->coeff_plus : -rm->coeff_minus;
            vec3_t vf = g->verts[(sm > 0) ? rm->v_free_plus : rm->v_free_minus];
            h_bvfx[slot] = vf.x;
            h_bvfy[slot] = vf.y;
            h_bvfz[slot] = vf.z;
        }
    }

    int ok = 1;
    #define TD_ALLOC_CPY(dptr, hptr, bytes) \
        do { \
            if (ok) { \
                if (cudaMalloc(&(dptr), (bytes)) != cudaSuccess || \
                    cudaMemcpy((dptr), (hptr), (bytes), cudaMemcpyHostToDevice) != cudaSuccess) { \
                    ok = 0; \
                } \
            } \
        } while (0)

    TD_ALLOC_CPY(ctx->d_cx, h_cx, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_cy, h_cy, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_cz, h_cz, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_tri_h, g->tri_h, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v0x, h_v0x, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v0y, h_v0y, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v0z, h_v0z, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v1x, h_v1x, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v1y, h_v1y, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v1z, h_v1z, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v2x, h_v2x, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v2y, h_v2y, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_v2z, h_v2z, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_nx, h_nx, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_ny, h_ny, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_nz, h_nz, nt * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_b_cnt, h_bcnt, nt * sizeof(uint8_t));
    TD_ALLOC_CPY(ctx->d_b_idx, h_bidx, nt * TD_ASM_MAX_TRIB * sizeof(int32_t));
    TD_ALLOC_CPY(ctx->d_b_div, h_bdiv, nt * TD_ASM_MAX_TRIB * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_b_coeff, h_bcoef, nt * TD_ASM_MAX_TRIB * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_b_vfx, h_bvfx, nt * TD_ASM_MAX_TRIB * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_b_vfy, h_bvfy, nt * TD_ASM_MAX_TRIB * sizeof(em_real_t));
    TD_ALLOC_CPY(ctx->d_b_vfz, h_bvfz, nt * TD_ASM_MAX_TRIB * sizeof(em_real_t));

    free(h_cx); free(h_cy); free(h_cz);
    free(h_v0x); free(h_v0y); free(h_v0z);
    free(h_v1x); free(h_v1y); free(h_v1z);
    free(h_v2x); free(h_v2y); free(h_v2z);
    free(h_nx); free(h_ny); free(h_nz);
    free(h_bcnt); free(h_bidx); free(h_bdiv); free(h_bcoef);
    free(h_bvfx); free(h_bvfy); free(h_bvfz);

    /* Upload all 3 quadrature tiers with pre-evaluated RWG basis vectors */
    for (int t = 0; t < 3 && ok; ++t) {
        const int nq = tiers[t].n_pts;
        ctx->tiers[t].n_pts = nq;
        const size_t n_pts_tot = nt * (size_t)nq;
        const size_t n_f_tot = nt * TD_ASM_MAX_TRIB * (size_t)nq;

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
                h_px[pidx] = rp.x;
                h_py[pidx] = rp.y;
                h_pz[pidx] = rp.z;
                for (int im = 0; im < inc->count; ++im) {
                    int m = inc->basis_idx[im];
                    int8_t sm = inc->sign[im];
                    const em_rwg_basis_t *rm = &b->rwg[m];
                    vec3_t vf = g->verts[(sm > 0) ? rm->v_free_plus : rm->v_free_minus];
                    em_real_t c = (sm > 0) ? rm->coeff_plus : -rm->coeff_minus;
                    size_t fidx = (p * TD_ASM_MAX_TRIB + (size_t)im) * (size_t)nq + (size_t)a;
                    h_fx[fidx] = c * (rp.x - vf.x);
                    h_fy[fidx] = c * (rp.y - vf.y);
                    h_fz[fidx] = c * (rp.z - vf.z);
                }
            }
        }
        TD_ALLOC_CPY(ctx->tiers[t].d_px, h_px, n_pts_tot * sizeof(em_real_t));
        TD_ALLOC_CPY(ctx->tiers[t].d_py, h_py, n_pts_tot * sizeof(em_real_t));
        TD_ALLOC_CPY(ctx->tiers[t].d_pz, h_pz, n_pts_tot * sizeof(em_real_t));
        TD_ALLOC_CPY(ctx->tiers[t].d_aw, tiers[t].aw, n_pts_tot * sizeof(em_real_t));
        TD_ALLOC_CPY(ctx->tiers[t].d_fx, h_fx, n_f_tot * sizeof(em_real_t));
        TD_ALLOC_CPY(ctx->tiers[t].d_fy, h_fy, n_f_tot * sizeof(em_real_t));
        TD_ALLOC_CPY(ctx->tiers[t].d_fz, h_fz, n_f_tot * sizeof(em_real_t));
        free(h_px); free(h_py); free(h_pz);
        free(h_fx); free(h_fy); free(h_fz);
    }

    #undef TD_ALLOC_CPY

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
        em_asm_cuda_destroy(ctx);
        return EM_ERR_ALLOC;
    }

    *out_ctx = ctx;
    return EM_OK;
}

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
                              em_real_t *h_B_out) {
    if (!ctx || !h_row_map || !h_col_map) return EM_ERR_INVALID_ARG;
    const size_t elems = lld * loc_n;
    if (elems == 0) return EM_OK;

    em_real_t *d_A = NULL;
    em_real_t *d_B = NULL;
    if (d_A_ext && d_B_ext) {
        d_A = d_A_ext;
        d_B = d_B_ext;
    } else {
        if (elems > ctx->d_int_cap) {
            if (ctx->d_A_int) { cudaFree(ctx->d_A_int); ctx->d_A_int = NULL; }
            if (ctx->d_B_int) { cudaFree(ctx->d_B_int); ctx->d_B_int = NULL; }
            ctx->d_int_cap = 0;
            if (cudaMalloc(&ctx->d_A_int, elems * sizeof(em_real_t)) != cudaSuccess ||
                cudaMalloc(&ctx->d_B_int, elems * sizeof(em_real_t)) != cudaSuccess) {
                if (ctx->d_A_int) { cudaFree(ctx->d_A_int); ctx->d_A_int = NULL; }
                if (ctx->d_B_int) { cudaFree(ctx->d_B_int); ctx->d_B_int = NULL; }
                return EM_ERR_ALLOC;
            }
            ctx->d_int_cap = elems;
        }
        d_A = ctx->d_A_int;
        d_B = ctx->d_B_int;
    }

    if (cudaMemsetAsync(d_A, 0, elems * sizeof(em_real_t), ctx->stream) != cudaSuccess ||
        cudaMemsetAsync(d_B, 0, elems * sizeof(em_real_t), ctx->stream) != cudaSuccess ||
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
        const dim3 block(TD_ASM_TILE, TD_ASM_TILE);
        const dim3 grid((unsigned int)((n_c + TD_ASM_TILE - 1u) / TD_ASM_TILE),
                        (unsigned int)((n_r + TD_ASM_TILE - 1u) / TD_ASM_TILE));

        /* 1. Far tier + on-the-fly near/mid pair collection */
        const td_tri_tier_dev_t *tf = &ctx->tiers[2];
        if (tf->n_pts <= TD_ASM_MAX_FAR_Q) {
            kernel_td_far_tiled<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, symmetric_upper,
                tf->n_pts, kappa, inv_4pi, ctx->near_ratio, ctx->mid_ratio,
                ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tf->d_px, tf->d_py, tf->d_pz, tf->d_aw, tf->d_fx, tf->d_fy, tf->d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_A, d_B,
                ctx->d_counts, ctx->d_near_p, ctx->d_near_q, ctx->cap_near,
                ctx->d_mid_p, ctx->d_mid_q, ctx->cap_mid);
        } else {
            kernel_td_far_global<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, symmetric_upper,
                tf->n_pts, kappa, inv_4pi, ctx->near_ratio, ctx->mid_ratio,
                ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tf->d_px, tf->d_py, tf->d_pz, tf->d_aw, tf->d_fx, tf->d_fy, tf->d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_A, d_B,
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

        /* Handle rare pair-list buffer overflow cleanly */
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
            kernel_td_collect_near_mid<<<grid, block, 0, ctx->stream>>>(
                ctx->d_r_list, n_r, ctx->d_c_list, n_c, symmetric_upper,
                ctx->near_ratio, ctx->mid_ratio,
                ctx->d_cx, ctx->d_cy, ctx->d_cz, ctx->d_tri_h, ctx->d_b_cnt,
                ctx->d_counts, ctx->d_near_p, ctx->d_near_q, ctx->cap_near,
                ctx->d_mid_p, ctx->d_mid_q, ctx->cap_mid);
            if (cudaGetLastError() != cudaSuccess) return EM_ERR_SOLVER;
        }

        /* 2. Mid tier (7-pt quadrature) */
        if (h_counts[1] > 0) {
            const td_tri_tier_dev_t *tm = &ctx->tiers[1];
            unsigned int thr = 256u;
            unsigned int blk = (unsigned int)(((size_t)h_counts[1] + thr - 1u) / thr);
            kernel_td_mid_pairs<<<blk, thr, 0, ctx->stream>>>(
                ctx->d_mid_p, ctx->d_mid_q, (size_t)h_counts[1], symmetric_upper,
                tm->n_pts, kappa, inv_4pi,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div,
                tm->d_px, tm->d_py, tm->d_pz, tm->d_aw, tm->d_fx, tm->d_fy, tm->d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_A, d_B);
            if (cudaGetLastError() != cudaSuccess) return EM_ERR_SOLVER;
        }

        /* 3. Near + self tier (Wilton 1/R + smooth Yukawa remainder) */
        if (h_counts[0] > 0) {
            const td_tri_tier_dev_t *tn = &ctx->tiers[0];
            unsigned int thr = 256u;
            unsigned int blk = (unsigned int)(((size_t)h_counts[0] + thr - 1u) / thr);
            kernel_td_near_pairs<<<blk, thr, 0, ctx->stream>>>(
                ctx->d_near_p, ctx->d_near_q, (size_t)h_counts[0], symmetric_upper,
                tn->n_pts, kappa, inv_4pi,
                ctx->d_v0x, ctx->d_v0y, ctx->d_v0z,
                ctx->d_v1x, ctx->d_v1y, ctx->d_v1z,
                ctx->d_v2x, ctx->d_v2y, ctx->d_v2z,
                ctx->d_nx, ctx->d_ny, ctx->d_nz,
                ctx->d_b_cnt, ctx->d_b_idx, ctx->d_b_div, ctx->d_b_coeff,
                ctx->d_b_vfx, ctx->d_b_vfy, ctx->d_b_vfz,
                tn->d_px, tn->d_py, tn->d_pz, tn->d_aw, tn->d_fx, tn->d_fy, tn->d_fz,
                ctx->d_row_map, ctx->d_col_map, lld, d_A, d_B);
            if (cudaGetLastError() != cudaSuccess) return EM_ERR_SOLVER;
        }
    }

    if (h_A_out) {
        if (cudaMemcpyAsync(h_A_out, d_A, elems * sizeof(em_real_t),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
    }
    if (h_B_out) {
        if (cudaMemcpyAsync(h_B_out, d_B, elems * sizeof(em_real_t),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return EM_ERR_SOLVER;
    }

    return EM_OK;
}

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
                                    int *out_used_direct) {
    if (!ctx || !out_used_direct) return EM_ERR_INVALID_ARG;
    *out_used_direct = 0;
    const size_t elems = lld * loc_n;
    if (elems == 0) {
        *out_used_direct = 1;
        return EM_OK;
    }
    if (!d_slab) return EM_OK;

    const size_t bytes = elems * sizeof(em_real_t);
    const size_t free_b = em_asm_cuda_free_vram();
    if ((double)bytes > 0.65 * (double)free_b) {
        return EM_OK; /* VRAM tight: caller uses strip-wise path */
    }

    em_real_t *d_B_tmp = NULL;
    if (cudaMalloc(&d_B_tmp, bytes) != cudaSuccess) {
        return EM_OK;
    }

    int rc = em_asm_cuda_assemble_tris(ctx, kappa, lld, loc_n,
                                       h_row_map, h_col_map,
                                       h_r_list, n_r, h_c_list, n_c,
                                       0, d_slab, d_B_tmp, h_A_out, h_B_out);
    if (rc == EM_OK && combine_z) {
        rc = em_asm_cuda_combine_z(ctx, d_slab, d_B_tmp, elems, c_a, c_b);
    }

    cudaFree(d_B_tmp);
    if (rc == EM_OK) *out_used_direct = 1;
    return rc;
}

int em_asm_cuda_combine_z(em_asm_cuda_t *ctx,
                          em_real_t *d_A,
                          const em_real_t *d_B,
                          size_t count,
                          em_real_t c_a,
                          em_real_t c_b) {
    if (!ctx || !d_A || !d_B) return EM_ERR_INVALID_ARG;
    if (count == 0) return EM_OK;
    unsigned int thr = 256u;
    unsigned int blk = (unsigned int)((count + thr - 1u) / thr);
    kernel_td_combine_z<<<blk, thr, 0, ctx->stream>>>(d_A, d_B, count, c_a, c_b);
    if (cudaGetLastError() != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return EM_ERR_SOLVER;
    }
    return EM_OK;
}

} /* extern "C" */

#endif /* EM_ENABLE_CUDA */
