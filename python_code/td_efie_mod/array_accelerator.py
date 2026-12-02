"""Unified NumPy (CPU BLAS) & CuPy (GPU CUDA) accelerator for TD-EFIE Improved MOD.

Zero hard dependencies: imports numpy / cupy lazily so the solver seamlessly falls back
to pure-Python standard library execution when neither package is installed or when
`solver = python` is explicitly requested.

Accelerates all three performance-critical stages for triangular RWG meshes:
  1. 3-tier (near 16x16 Wilton + smooth Yukawa, mid 7x7, far 3x3) static alpha/beta/Z assembly.
  2. Vectorized Laguerre-tested plane-wave excitation assembly.
  3. 3-tier retarded Laguerre marching:
     - CuPy GPU: register-fused 3-tier CUDA RawKernel (q-major L1-optimal SoA, matching
       c_code/cpp_code CUDA kernels) with automatic fallback to tiled cuBLAS GEMM.
     - NumPy CPU: cache-tiled BLAS GEMM (xp.matmul) across all 3 tiers (far, mid, near).
"""

from __future__ import annotations

from array import array
import math
from typing import Any, List, Optional, Sequence, Tuple

from linalg import DenseMatrix, array_typecode, is_single_precision
from td_efie_mod.basis import BasisSpace, RwgEdgeBasis
from td_efie_mod.constants import C0, FOUR_PI, INV_FOUR_PI
from td_efie_mod.excitation import (
    ExcitationSource,
    GaussianDerivativePulse,
    GaussianPulse,
    LightMeterGaussianPulse,
    ModulatedGaussianPulse,
    PlaneWaveSource,
    TriangularPulse,
)
from td_efie_mod.kernels import GalerkinAssembler
from td_efie_mod.laguerre import ThreeTermLaguerreBasis
from td_efie_mod.quadrature import GaussLegendreRule

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None

try:
    import cupy as _cp
    import cupyx as _cupyx
except ImportError:  # pragma: no cover - optional GPU dependency
    _cp = None
    _cupyx = None


def array_accelerator_available(backend_name: str) -> bool:
    """Return True if NumPy or CuPy acceleration can be used for this backend."""
    if backend_name == "python":
        return False
    if backend_name == "cuda":
        return _cp is not None and _np is not None
    return _np is not None


def _scatter_add(xp: Any, target: Any, indices: Any, values: Any) -> None:
    if _cp is not None and xp is _cp:
        if hasattr(_cp.add, "at"):
            _cp.add.at(target, indices, values)
        else:
            _cupyx.scatter_add(target, indices, values)
    else:
        _np.add.at(target, indices, values)


def _to_numpy(xp: Any, arr: Any) -> Any:
    if _cp is not None and xp is _cp:
        return arr.get()
    return _np.asarray(arr)


def _dense_from_xp(xp: Any, arr: Any) -> DenseMatrix:
    """Zero-copy pack a 2D NumPy/CuPy array into a precision-typed DenseMatrix."""
    np_dt = _np.float32 if is_single_precision() else _np.float64
    h_arr = _np.ascontiguousarray(_to_numpy(xp, arr), dtype=np_dt)
    rows, cols = h_arr.shape
    mat = DenseMatrix.__new__(DenseMatrix)
    mat._rows = int(rows)
    mat._cols = int(cols)
    buf = array(array_typecode())
    buf.frombytes(h_arr.tobytes())
    mat._data = buf
    return mat


def _xp_from_dense(xp: Any, mat: DenseMatrix, dtype: Any) -> Any:
    np_dt = _np.float32 if is_single_precision() else _np.float64
    h_view = _np.frombuffer(mat.data, dtype=np_dt).reshape(mat.rows, mat.cols)
    if dtype != np_dt:
        h_view = h_view.astype(dtype, copy=False)
    return xp.asarray(h_view, dtype=dtype)


# ---------------------------------------------------------------------------
# CuPy CUDA RawKernel source (q-major L1-optimal 3-tier fused marching)
# ---------------------------------------------------------------------------

_CUDA_MARCH_KERNEL_TEMPLATE = r"""
typedef __REAL__ Real;

#define C0_VAL ((Real)299792458.0)
#define PI_VAL ((Real)3.14159265358979323846)
#define DIRECT_X_MAX ((Real)__DIRECT_X_MAX__)
#define LOG_UNDERFLOW ((Real)__LOG_UNDERFLOW__)
#define RESCALE_BIG ((Real)__RESCALE_BIG__)
#define RESCALE_SMALL ((Real)__RESCALE_SMALL__)
#define RESCALE_LOG ((Real)__RESCALE_LOG__)
#define CUTOFF_PAD ((Real)__CUTOFF_PAD__)
#define SMALL_X_TOL ((Real)__SMALL_X_TOL__)

__device__ static __forceinline__ Real d_exp(Real x) { return __EXP_FN__(x); }
__device__ static __forceinline__ Real d_sqrt(Real x) { return __SQRT_FN__(x); }
__device__ static __forceinline__ Real d_fabs(Real x) { return __FABS_FN__(x); }
__device__ static __forceinline__ Real d_fmax(Real a, Real b) { return __FMAX_FN__(a, b); }

extern "C" {

__global__ void kernel_scatter_vec3_degree(
    unsigned long long n_pts, unsigned long long deg_count, unsigned long long deg_j,
    const Real* __restrict__ sx,
    const Real* __restrict__ sy,
    const Real* __restrict__ sz,
    Real* __restrict__ Ex,
    Real* __restrict__ Ey,
    Real* __restrict__ Ez) {
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pts) return;
    const unsigned long long dst = idx * deg_count + deg_j;
    Ex[dst] = sx[idx];
    Ey[dst] = sy[idx];
    Ez[dst] = sz[idx];
}

__global__ void kernel_scatter_scalar_degree(
    unsigned long long n_elem, unsigned long long deg_count, unsigned long long deg_j,
    const Real* __restrict__ src,
    Real* __restrict__ dst) {
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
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
    const Real x = (s / C0_VAL) * R;
    Real wx = (Real)0.0, wy = (Real)0.0, wz = (Real)0.0, sc = (Real)0.0;

    if (x < SMALL_X_TOL) {
        const Real c = -s / ((Real)4.0 * PI_VAL * C0_VAL);
        Real r0 = d_exp((Real)-0.5 * x);
        {
            const Real g1 = c * r0;
            const int j = i - 1;
            wx += g1 * Ex_pt[j];
            wy += g1 * Ey_pt[j];
            wz += g1 * Ez_pt[j];
            sc += g1 * D_q[j];
        }
        if (i >= 2) {
            Real r1 = ((Real)2.0 - x) * r0;
            const Real g2 = c * ((Real)0.5 * r1);
            const int j2 = i - 2;
            wx += g2 * Ex_pt[j2];
            wy += g2 * Ey_pt[j2];
            wz += g2 * Ez_pt[j2];
            sc += g2 * D_q[j2];
            for (int k = 3; k <= i; ++k) {
                const Real r2 = ((Real)2.0 - x * inv_k[k - 1]) * r1 - r0;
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
    } else if (x <= (Real)4.0 * (Real)i + CUTOFF_PAD) {
        const Real inv_4piR = (Real)1.0 / ((Real)4.0 * PI_VAL * R);
        if (x <= DIRECT_X_MAX) {
            Real p0 = d_exp((Real)-0.5 * x);
            Real p1 = ((Real)1.0 - x) * p0;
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
            Real log_scale = (Real)-0.5 * x;
            Real p0 = (Real)1.0;
            Real p1 = (Real)1.0 - x;
            Real phi_prev = (log_scale > LOG_UNDERFLOW) ? p0 * d_exp(log_scale) : (Real)0.0;
            Real phi_curr = (log_scale > LOG_UNDERFLOW) ? p1 * d_exp(log_scale) : (Real)0.0;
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
                if (mag > RESCALE_BIG) {
                    p1 *= RESCALE_SMALL;
                    p2 *= RESCALE_SMALL;
                    log_scale += RESCALE_LOG;
                } else if (mag > (Real)0.0 && mag < RESCALE_SMALL) {
                    p1 *= RESCALE_BIG;
                    p2 *= RESCALE_BIG;
                    log_scale -= RESCALE_LOG;
                }
                const Real phi_next =
                    (log_scale > LOG_UNDERFLOW) ? p2 * d_exp(log_scale) : (Real)0.0;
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

#define FAR_TILE_TRIS 64

__global__ void kernel_march_far(
    unsigned long long num_tris, int nq, int deg_i, unsigned long long deg_count,
    Real s, Real far_ratio,
    const Real* __restrict__ pos_x,
    const Real* __restrict__ pos_y,
    const Real* __restrict__ pos_z,
    const Real* __restrict__ aw,
    const Real* __restrict__ tri_cx,
    const Real* __restrict__ tri_cy,
    const Real* __restrict__ tri_cz,
    const Real* __restrict__ tri_h,
    const unsigned char* __restrict__ has_rwg,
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
    const unsigned long long total_obs = num_tris * (unsigned long long)nq;
    const unsigned long long obs_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long p = obs_idx / (unsigned long long)nq;
    const bool valid = (obs_idx < total_obs) && (has_rwg[p] != 0);

    Real rax = (Real)0.0, ray = (Real)0.0, raz = (Real)0.0;
    Real pcx = (Real)0.0, pcy = (Real)0.0, pcz = (Real)0.0, ph = (Real)0.0;
    if (valid) {
        rax = pos_x[obs_idx];
        ray = pos_y[obs_idx];
        raz = pos_z[obs_idx];
        pcx = tri_cx[p];
        pcy = tri_cy[p];
        pcz = tri_cz[p];
        ph = tri_h[p];
    }

    Real Wa_x = (Real)0.0, Wa_y = (Real)0.0, Wa_z = (Real)0.0, Sa = (Real)0.0;

    __shared__ Real s_cx[FAR_TILE_TRIS];
    __shared__ Real s_cy[FAR_TILE_TRIS];
    __shared__ Real s_cz[FAR_TILE_TRIS];
    __shared__ Real s_h[FAR_TILE_TRIS];
    __shared__ unsigned char s_rwg[FAR_TILE_TRIS];

    for (unsigned long long q0 = 0; q0 < num_tris; q0 += FAR_TILE_TRIS) {
        const unsigned long long tile_n =
            (q0 + FAR_TILE_TRIS <= num_tris) ? FAR_TILE_TRIS : (num_tris - q0);
        if (threadIdx.x < tile_n) {
            const unsigned long long qt = q0 + threadIdx.x;
            s_cx[threadIdx.x] = tri_cx[qt];
            s_cy[threadIdx.x] = tri_cy[qt];
            s_cz[threadIdx.x] = tri_cz[qt];
            s_h[threadIdx.x] = tri_h[qt];
            s_rwg[threadIdx.x] = has_rwg[qt];
        }
        __syncthreads();

        if (valid) {
            for (unsigned long long t = 0; t < tile_n; ++t) {
                if (!s_rwg[t]) continue;
                const unsigned long long q = q0 + t;
                if (p == q) continue;
                const Real dcx = pcx - s_cx[t];
                const Real dcy = pcy - s_cy[t];
                const Real dcz = pcz - s_cz[t];
                const Real dist_c = d_sqrt(dcx * dcx + dcy * dcy + dcz * dcz);
                const Real hmax = d_fmax(ph, s_h[t]);
                if (dist_c < far_ratio * hmax) continue;

                const Real* Dq = D + q * deg_count;
                const unsigned long long q_base = q * (unsigned long long)nq;
                for (int b = 0; b < nq; ++b) {
                    const unsigned long long qb = q_base + (unsigned long long)b;
                    const Real dx = rax - pos_x[qb];
                    const Real dy = ray - pos_y[qb];
                    const Real dz = raz - pos_z[qb];
                    const Real R = d_sqrt(dx * dx + dy * dy + dz * dz);
                    const unsigned long long e_off = qb * deg_count;
                    dev_accum_lag_pair(R, s, deg_i, aw[qb],
                                       Ex + e_off, Ey + e_off, Ez + e_off, Dq,
                                       inv_k, c1_k, c2_k,
                                       Wa_x, Wa_y, Wa_z, Sa);
                }
            }
        }
        __syncthreads();
    }

    if (obs_idx < total_obs) {
        out_Wx[obs_idx] = Wa_x;
        out_Wy[obs_idx] = Wa_y;
        out_Wz[obs_idx] = Wa_z;
        out_S[obs_idx] = Sa;
    }
}

__global__ void kernel_march_sparse(
    unsigned long long num_tris, int nq, int deg_i, unsigned long long deg_count, Real s,
    const Real* __restrict__ pos_x,
    const Real* __restrict__ pos_y,
    const Real* __restrict__ pos_z,
    const Real* __restrict__ aw,
    const unsigned char* __restrict__ has_rwg,
    const unsigned int* __restrict__ row_ptr,
    const unsigned int* __restrict__ col_idx,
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
    const unsigned long long total_obs = num_tris * (unsigned long long)nq;
    const unsigned long long obs_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (obs_idx >= total_obs) return;

    const unsigned long long p = obs_idx / (unsigned long long)nq;
    if (!has_rwg[p]) {
        out_Wx[obs_idx] = (Real)0.0;
        out_Wy[obs_idx] = (Real)0.0;
        out_Wz[obs_idx] = (Real)0.0;
        out_S[obs_idx] = (Real)0.0;
        return;
    }

    const Real rax = pos_x[obs_idx];
    const Real ray = pos_y[obs_idx];
    const Real raz = pos_z[obs_idx];
    Real Wa_x = (Real)0.0, Wa_y = (Real)0.0, Wa_z = (Real)0.0, Sa = (Real)0.0;

    const unsigned int start = row_ptr[p];
    const unsigned int end = row_ptr[p + 1];
    for (unsigned int e = start; e < end; ++e) {
        const unsigned long long q = (unsigned long long)col_idx[e];
        const Real* Dq = D + q * deg_count;
        const unsigned long long q_base = q * (unsigned long long)nq;
        for (int b = 0; b < nq; ++b) {
            const unsigned long long qb = q_base + (unsigned long long)b;
            const Real dx = rax - pos_x[qb];
            const Real dy = ray - pos_y[qb];
            const Real dz = raz - pos_z[qb];
            const Real R = d_sqrt(dx * dx + dy * dy + dz * dz);
            const unsigned long long e_off = qb * deg_count;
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

}  // extern "C"
"""

_RAW_KERNEL_CACHE: dict[bool, Tuple[Any, Any, Any, Any]] = {}


def _get_cupy_march_kernels(single: bool) -> Optional[Tuple[Any, Any, Any, Any]]:
    if _cp is None:
        return None
    if single in _RAW_KERNEL_CACHE:
        return _RAW_KERNEL_CACHE[single]
    if single:
        subs = {
            "__REAL__": "float",
            "__DIRECT_X_MAX__": "140.0f",
            "__LOG_UNDERFLOW__": "-85.0f",
            "__RESCALE_BIG__": "1e25f",
            "__RESCALE_SMALL__": "1e-25f",
            "__RESCALE_LOG__": "57.56462732485114f",
            "__CUTOFF_PAD__": "60.0f",
            "__SMALL_X_TOL__": "1e-2f",
            "__EXP_FN__": "expf",
            "__SQRT_FN__": "sqrtf",
            "__FABS_FN__": "fabsf",
            "__FMAX_FN__": "fmaxf",
        }
    else:
        subs = {
            "__REAL__": "double",
            "__DIRECT_X_MAX__": "1200.0",
            "__LOG_UNDERFLOW__": "-745.0",
            "__RESCALE_BIG__": "1e150",
            "__RESCALE_SMALL__": "1e-150",
            "__RESCALE_LOG__": "345.38776394910684",
            "__CUTOFF_PAD__": "140.0",
            "__SMALL_X_TOL__": "1e-5",
            "__EXP_FN__": "exp",
            "__SQRT_FN__": "sqrt",
            "__FABS_FN__": "fabs",
            "__FMAX_FN__": "fmax",
        }
    src = _CUDA_MARCH_KERNEL_TEMPLATE
    for k, v in subs.items():
        src = src.replace(k, v)
    try:
        mod = _cp.RawModule(code=src, options=("--std=c++14",))
        kernels = (
            mod.get_function("kernel_scatter_vec3_degree"),
            mod.get_function("kernel_scatter_scalar_degree"),
            mod.get_function("kernel_march_far"),
            mod.get_function("kernel_march_sparse"),
        )
        _RAW_KERNEL_CACHE[single] = kernels
        return kernels
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Vectorized Wilton 1/R analytical triangle kernel (Wilton et al. 1984)
# ---------------------------------------------------------------------------

def _wilton_batch_xp(
    xp: Any,
    obs: Any,       # (B, nq, 3) float64
    verts: Any,     # (B, 3, 3) float64
    normals: Any,   # (B, 3) float64
) -> Tuple[Any, Any, Any]:
    """Compute (scalar_I (B, nq), vector_I (B, nq, 3), r_proj (B, nq, 3)) on xp."""
    n_hat = normals[:, None, :]  # (B, 1, 3)
    v0 = verts[:, 0:1, :]        # (B, 1, 3)
    signed_d = xp.sum((obs - v0) * n_hat, axis=-1)  # (B, nq)
    h = xp.abs(signed_d)
    r_proj = obs - signed_d[..., None] * n_hat      # (B, nq, 3)

    i_scalar = xp.zeros_like(h)
    i_vec = xp.zeros_like(obs)

    for e in range(3):
        pm = verts[:, e, :]             # (B, 3)
        pp = verts[:, (e + 1) % 3, :]   # (B, 3)
        edge = pp - pm                  # (B, 3)
        elen = xp.sqrt(xp.sum(edge * edge, axis=-1))  # (B,)
        valid_e = elen > 1e-15
        inv_e = xp.where(valid_e, 1.0 / xp.maximum(elen, 1e-300), 0.0)
        l_hat = edge * inv_e[:, None]   # (B, 3)
        # Outward in-plane unit normal u_hat = l_hat x n_hat
        u_hat = xp.cross(l_hat, normals)  # (B, 3)

        rel_m = pm[:, None, :] - r_proj
        rel_p = pp[:, None, :] - r_proj
        p0 = xp.sum(rel_m * u_hat[:, None, :], axis=-1)  # (B, nq)
        lm = xp.sum(rel_m * l_hat[:, None, :], axis=-1)
        lp = xp.sum(rel_p * l_hat[:, None, :], axis=-1)

        r0_sq = p0 * p0 + h * h
        r0 = xp.sqrt(r0_sq)
        rm = xp.sqrt(lm * lm + r0_sq)
        rp = xp.sqrt(lp * lp + r0_sq)

        tol_e = 1e-13 * elen[:, None]
        is_reg = r0 > tol_e

        pos_sum = (lm + lp) >= 0.0
        num_pos = rp + lp
        den_pos = rm + lm
        num_neg = rm - lm
        den_neg = rp - lp
        num = xp.where(pos_sum, num_pos, num_neg)
        den = xp.where(pos_sum, den_pos, den_neg)
        ok_log = (num > 0.0) & (den > 0.0)
        f2_reg = xp.where(
            ok_log,
            xp.log(xp.maximum(num, 1e-300) / xp.maximum(den, 1e-300)),
            0.0,
        )

        col_out = (~is_reg) & ((lm * lp) > 0.0)
        ratio_col = xp.where(
            lp > 0.0,
            xp.abs(lp) / xp.maximum(xp.abs(lm), 1e-300),
            xp.abs(lm) / xp.maximum(xp.abs(lp), 1e-300),
        )
        f2_col = xp.where(col_out, xp.log(xp.maximum(ratio_col, 1e-300)), 0.0)

        f2 = xp.where(is_reg, f2_reg, f2_col)
        r0sq_f2 = xp.where(is_reg, r0_sq * f2_reg, 0.0)

        need_beta = (h > tol_e) & (xp.abs(p0) > tol_e)
        beta_e = xp.where(
            need_beta,
            xp.arctan2(p0 * lp, r0_sq + h * rp) - xp.arctan2(p0 * lm, r0_sq + h * rm),
            0.0,
        )

        mask_e = valid_e[:, None]
        i_scalar = i_scalar + xp.where(mask_e, p0 * f2 - h * beta_e, 0.0)
        f3 = xp.where(mask_e, 0.5 * (r0sq_f2 + rp * lp - rm * lm), 0.0)
        i_vec = i_vec + f3[..., None] * u_hat[:, None, :]

    return i_scalar, i_vec, r_proj


# ---------------------------------------------------------------------------
# Unified NumPy / CuPy Accelerator for RWG Triangular Meshes
# ---------------------------------------------------------------------------

class ArrayModAccelerator:
    """Accelerated static assembly, plane-wave RHS, and 3-tier marching on NumPy or CuPy."""

    def __init__(
        self,
        space: BasisSpace,
        temporal: ThreeTermLaguerreBasis,
        assembler: GalerkinAssembler,
        backend_name: str,
        max_degree: int,
    ) -> None:
        self.space = space
        self.temporal = temporal
        self.assembler = assembler
        self.opts = assembler.opts
        self.max_degree = int(max_degree)
        self.deg_count = self.max_degree + 1
        self.single = is_single_precision()

        self.use_gpu = (backend_name == "cuda" and _cp is not None)
        self.xp = _cp if self.use_gpu else _np
        self.dt_np = _np.float32 if self.single else _np.float64
        self.dt_xp = self.xp.float32 if self.single else self.xp.float64

        self.nt = len(space.mesh.triangles)
        self.n_bases = len(space)
        self.has_tris = (
            self.nt > 0
            and len(space.rwg_ids) > 0
            and self.opts.tri_self_points == self.opts.tri_near_points
        )

        self.mode_name = "disabled"
        if not self.has_tris:
            return

        self._build_geometry_and_tiers()
        self._init_marching_state()

    def _build_geometry_and_tiers(self) -> None:
        xp = self.xp
        mesh = self.space.mesh
        nt = self.nt

        # Triangle metadata (float64 for static precision, cast to dt_xp for marching)
        h_verts = _np.zeros((nt, 3, 3), dtype=_np.float64)
        h_normals = _np.zeros((nt, 3), dtype=_np.float64)
        h_centroids = _np.zeros((nt, 3), dtype=_np.float64)
        h_diams = _np.zeros(nt, dtype=_np.float64)
        h_has_rwg = _np.zeros(nt, dtype=_np.uint8)

        max_rwg = 3
        for tid in range(nt):
            cnt = len(self.space.tri_to_rwgs[tid])
            if cnt > max_rwg:
                max_rwg = cnt
        self.max_rwg = max_rwg

        h_bid = _np.zeros((nt, max_rwg), dtype=_np.int32)
        h_bmask = _np.zeros((nt, max_rwg), dtype=_np.float64)
        h_bdiv = _np.zeros((nt, max_rwg), dtype=_np.float64)
        h_bscale = _np.zeros((nt, max_rwg), dtype=_np.float64)
        h_bfree = _np.zeros((nt, max_rwg, 3), dtype=_np.float64)

        bases = self.space.bases
        for tid, tri in enumerate(mesh.triangles):
            for k in range(3):
                v = tri.vertices[k]
                h_verts[tid, k, 0] = v.x
                h_verts[tid, k, 1] = v.y
                h_verts[tid, k, 2] = v.z
            h_normals[tid, 0] = tri.normal.x
            h_normals[tid, 1] = tri.normal.y
            h_normals[tid, 2] = tri.normal.z
            h_centroids[tid, 0] = tri.centroid.x
            h_centroids[tid, 1] = tri.centroid.y
            h_centroids[tid, 2] = tri.centroid.z
            h_diams[tid] = tri.diameter
            rwgs = self.space.tri_to_rwgs[tid]
            if rwgs:
                h_has_rwg[tid] = 1
            for slot, ref in enumerate(rwgs):
                rwg = bases[ref.basis_id]
                assert isinstance(rwg, RwgEdgeBasis)
                h_bid[tid, slot] = ref.basis_id
                h_bmask[tid, slot] = 1.0
                h_bdiv[tid, slot] = rwg.divergence_on(ref.is_plus)
                h_bscale[tid, slot] = rwg.scale_on(ref.is_plus)
                fv = rwg.free_vertex(ref.is_plus)
                h_bfree[tid, slot, 0] = fv.x
                h_bfree[tid, slot, 1] = fv.y
                h_bfree[tid, slot, 2] = fv.z

        self.verts64 = xp.asarray(h_verts)
        self.normals64 = xp.asarray(h_normals)
        self.centroids64 = xp.asarray(h_centroids)
        self.diams64 = xp.asarray(h_diams)
        self.has_rwg_u8 = xp.asarray(h_has_rwg)
        self.bid = xp.asarray(h_bid)
        self.bmask64 = xp.asarray(h_bmask)
        self.bdiv64 = xp.asarray(h_bdiv)
        self.bscale64 = xp.asarray(h_bscale)
        self.bfree64 = xp.asarray(h_bfree)

        # Build 3-tier quadrature point arrays (0=near, 1=mid, 2=far)
        tier_caches = (
            self.assembler._tri_near,
            self.assembler._tri_mid,
            self.assembler._tri_far,
        )
        self.nq: List[int] = []
        self.pos64: List[Any] = []
        self.aw64: List[Any] = []
        self.tri_f64: List[Any] = []   # (nt, max_rwg, nq, 3)
        self.tri_fw64: List[Any] = []  # (nt, max_rwg, nq, 3) = f * aw
        self.tri_dw64: List[Any] = []  # (nt, max_rwg, nq) = div * aw

        for cache in tier_caches:
            nq = len(cache[0])
            self.nq.append(nq)
            h_pos = _np.zeros((nt, nq, 3), dtype=_np.float64)
            h_aw = _np.zeros((nt, nq), dtype=_np.float64)
            h_f = _np.zeros((nt, max_rwg, nq, 3), dtype=_np.float64)
            h_fw = _np.zeros((nt, max_rwg, nq, 3), dtype=_np.float64)
            h_dw = _np.zeros((nt, max_rwg, nq), dtype=_np.float64)
            for tid in range(nt):
                pts_t = cache[tid]
                for a, (r, wa, bvals) in enumerate(pts_t):
                    h_pos[tid, a, 0] = r.x
                    h_pos[tid, a, 1] = r.y
                    h_pos[tid, a, 2] = r.z
                    h_aw[tid, a] = wa
                    for slot, bv in enumerate(bvals):
                        h_fw[tid, slot, a, 0] = bv[1]
                        h_fw[tid, slot, a, 1] = bv[2]
                        h_fw[tid, slot, a, 2] = bv[3]
                        h_dw[tid, slot, a] = bv[4]
                        h_f[tid, slot, a, 0] = bv[5]
                        h_f[tid, slot, a, 1] = bv[6]
                        h_f[tid, slot, a, 2] = bv[7]
            self.pos64.append(xp.asarray(h_pos))
            self.aw64.append(xp.asarray(h_aw))
            self.tri_f64.append(xp.asarray(h_f))
            self.tri_fw64.append(xp.asarray(h_fw))
            self.tri_dw64.append(xp.asarray(h_dw))

        # Classify triangle pairs in chunks (keeps temporary memory bounded for large meshes)
        near_ratio = float(self.opts.near_distance_ratio)
        mid_ratio = float(self.opts.mid_distance_ratio)
        self.far_ratio = max(near_ratio, mid_ratio)

        h_c = h_centroids
        h_d = h_diams
        h_rwg_bool = h_has_rwg.astype(bool)

        near_p_up_parts, near_q_up_parts = [], []
        mid_p_up_parts, mid_q_up_parts = [], []
        near_dp_parts, near_dq_parts = [], []
        mid_dp_parts, mid_dq_parts = [], []
        near_counts = _np.zeros(nt, dtype=_np.uint32)
        mid_counts = _np.zeros(nt, dtype=_np.uint32)

        chunk_p = 512
        for p0 in range(0, nt, chunk_p):
            p1 = min(nt, p0 + chunk_p)
            cp_blk = xp.asarray(h_c[p0:p1])  # (P, 3)
            dp_blk = xp.asarray(h_d[p0:p1])  # (P,)
            rp_blk = xp.asarray(h_rwg_bool[p0:p1])

            diff = cp_blk[:, None, :] - self.centroids64[None, :, :]  # (P, nt, 3)
            dist = xp.sqrt(xp.sum(diff * diff, axis=-1))
            hmax = xp.maximum(dp_blk[:, None], self.diams64[None, :])
            p_ids = xp.arange(p0, p1, dtype=xp.int32)[:, None]
            q_ids = xp.arange(nt, dtype=xp.int32)[None, :]
            both_rwg = rp_blk[:, None] & xp.asarray(h_rwg_bool)[None, :]

            is_near = both_rwg & ((p_ids == q_ids) | (dist < near_ratio * hmax))
            is_mid = both_rwg & (~is_near) & (dist < mid_ratio * hmax)

            h_near = _to_numpy(xp, is_near)
            h_mid = _to_numpy(xp, is_mid)
            near_counts[p0:p1] = h_near.sum(axis=1, dtype=_np.uint32)
            mid_counts[p0:p1] = h_mid.sum(axis=1, dtype=_np.uint32)

            np_idx, nq_idx = _np.nonzero(h_near)
            np_idx = (np_idx + p0).astype(_np.int32)
            nq_idx = nq_idx.astype(_np.int32)
            near_dp_parts.append(np_idx)
            near_dq_parts.append(nq_idx)
            up_m = np_idx <= nq_idx
            near_p_up_parts.append(np_idx[up_m])
            near_q_up_parts.append(nq_idx[up_m])

            mp_idx, mq_idx = _np.nonzero(h_mid)
            mp_idx = (mp_idx + p0).astype(_np.int32)
            mq_idx = mq_idx.astype(_np.int32)
            mid_dp_parts.append(mp_idx)
            mid_dq_parts.append(mq_idx)
            up_m = mp_idx < mq_idx
            mid_p_up_parts.append(mp_idx[up_m])
            mid_q_up_parts.append(mq_idx[up_m])

        self.near_p_up = _np.concatenate(near_p_up_parts) if near_p_up_parts else _np.empty(0, dtype=_np.int32)
        self.near_q_up = _np.concatenate(near_q_up_parts) if near_q_up_parts else _np.empty(0, dtype=_np.int32)
        self.mid_p_up = _np.concatenate(mid_p_up_parts) if mid_p_up_parts else _np.empty(0, dtype=_np.int32)
        self.mid_q_up = _np.concatenate(mid_q_up_parts) if mid_q_up_parts else _np.empty(0, dtype=_np.int32)

        self.near_dp = _np.concatenate(near_dp_parts) if near_dp_parts else _np.empty(0, dtype=_np.int32)
        self.near_dq = _np.concatenate(near_dq_parts) if near_dq_parts else _np.empty(0, dtype=_np.int32)
        self.mid_dp = _np.concatenate(mid_dp_parts) if mid_dp_parts else _np.empty(0, dtype=_np.int32)
        self.mid_dq = _np.concatenate(mid_dq_parts) if mid_dq_parts else _np.empty(0, dtype=_np.int32)

        h_near_ptr = _np.zeros(nt + 1, dtype=_np.uint32)
        h_mid_ptr = _np.zeros(nt + 1, dtype=_np.uint32)
        _np.cumsum(near_counts, out=h_near_ptr[1:])
        _np.cumsum(mid_counts, out=h_mid_ptr[1:])
        self.near_ptr = xp.asarray(h_near_ptr)
        self.near_idx = xp.asarray(self.near_dq.astype(_np.uint32))
        self.mid_ptr = xp.asarray(h_mid_ptr)
        self.mid_idx = xp.asarray(self.mid_dq.astype(_np.uint32))

    # ------------------------------------------------------------------
    # 1. Vectorized Static Matrix Assembly (alpha, beta, Z)
    # ------------------------------------------------------------------

    def assemble_static_matrices(
        self,
        coeff_a: float,
        coeff_b: float,
    ) -> Tuple[DenseMatrix, DenseMatrix, DenseMatrix]:
        """Assemble static alpha, beta, and Z = coeff_a*alpha + coeff_b*beta."""
        xp = self.xp
        n = self.n_bases
        alpha = xp.zeros((n, n), dtype=xp.float64)
        beta = xp.zeros((n, n), dtype=xp.float64)

        self._assemble_tri_tri_static_xp(alpha, beta)

        # Symmetrize triangle block before adding any non-triangle (wire/junction) contributions
        alpha = 0.5 * (alpha + alpha.T)
        beta = 0.5 * (beta + beta.T)

        if self.space.mesh.wires or self.space.junction_ids:
            h_a = [[0.0] * n for _ in range(n)]
            h_b = [[0.0] * n for _ in range(n)]
            self.assembler._static_wire_wire(h_a, h_b)
            self.assembler._static_tri_wire(h_a, h_b)
            self.assembler._static_junction_tri(h_a, h_b)
            self.assembler._static_junction_wire(h_a, h_b)
            self.assembler._static_junction_junction(h_a, h_b)
            ea = xp.asarray(h_a, dtype=xp.float64)
            eb = xp.asarray(h_b, dtype=xp.float64)
            alpha = alpha + 0.5 * (ea + ea.T)
            beta = beta + 0.5 * (eb + eb.T)

        z_xp = coeff_a * alpha + coeff_b * beta
        return _dense_from_xp(xp, alpha), _dense_from_xp(xp, beta), _dense_from_xp(xp, z_xp)

    def _assemble_tri_tri_static_xp(self, alpha: Any, beta: Any) -> None:
        xp = self.xp
        s_over_c = float(self.temporal.scale_s) / C0
        c0_yuk = -float(self.temporal.scale_s) / (2.0 * FOUR_PI * C0)
        R_slots = self.max_rwg

        # (a) Near tier (p <= q): vectorized Wilton 1/R + smooth Yukawa remainder
        n_near = len(self.near_p_up)
        nq_n = self.nq[0]
        batch_near = 512 if self.use_gpu else 128
        for start in range(0, n_near, batch_near):
            end = min(n_near, start + batch_near)
            pb = xp.asarray(self.near_p_up[start:end])
            qb = xp.asarray(self.near_q_up[start:end])
            B = end - start

            obs = self.pos64[0][pb]  # (B, nq, 3)
            src = self.pos64[0][qb]  # (B, nq, 3)
            aw_q = self.aw64[0][qb]  # (B, nq)

            s_w, v_w, r_proj = _wilton_batch_xp(
                xp, obs, self.verts64[qb], self.normals64[qb]
            )  # (B, nq), (B, nq, 3), (B, nq, 3)

            diff = obs[:, :, None, :] - src[:, None, :, :]  # (B, nq, nq, 3)
            R = xp.sqrt(xp.sum(diff * diff, axis=-1))       # (B, nq, nq)
            y = 0.5 * s_over_c * R
            gs = xp.where(
                y <= 1e-7,
                c0_yuk * (1.0 - y * (0.5 - y * (1.0 / 6.0 - y / 24.0))),
                xp.expm1(-y) * INV_FOUR_PI / xp.maximum(R, 1e-300),
            )  # (B, nq, nq)

            b_rem = xp.sum(gs * aw_q[:, None, :], axis=-1)  # (B, nq)
            inner_s = s_w * INV_FOUR_PI + b_rem             # (B, nq)

            # Vector remainder: (B, nq_p, nq_q) @ (B, nq_q, R*3) -> (B, nq_p, R, 3)
            fq_w = self.tri_fw64[0][qb]  # (B, R, nq, 3)
            fq_flat = xp.transpose(fq_w, (0, 2, 1, 3)).reshape(B, nq_n, R_slots * 3)
            vec_rem = xp.matmul(gs, fq_flat).reshape(B, nq_n, R_slots, 3)

            # Analytical linear/R term: (v_w + (r_proj - fv_q) * s_w) * (scale_q * INV_FOUR_PI)
            fv_q = self.bfree64[qb]    # (B, R, 3)
            sc_q = self.bscale64[qb] * INV_FOUR_PI  # (B, R)
            lin = (
                v_w[:, :, None, :]
                + (r_proj[:, :, None, :] - fv_q[:, None, :, :]) * s_w[:, :, None, None]
            ) * sc_q[:, None, :, None]
            inner_vec = lin + vec_rem  # (B, nq_p, R_q, 3)

            fp_w = self.tri_fw64[0][pb]  # (B, R_p, nq_p, 3)
            dp_w = self.tri_dw64[0][pb]  # (B, R_p, nq_p)
            dq = self.bdiv64[qb]         # (B, R_q)

            # loc_a[b, ip, iq] = sum_{a, c} fp_w[b, ip, a, c] * inner_vec[b, a, iq, c]
            loc_a = xp.einsum("bpac,baqc->bpq", fp_w, inner_vec)
            # loc_b[b, ip, iq] = (sum_a dp_w[b, ip, a] * inner_s[b, a]) * dq[b, iq]
            loc_b = xp.matmul(dp_w, inner_s[:, :, None]) * dq[:, None, :]

            m_mask = self.bmask64[pb][:, :, None] * self.bmask64[qb][:, None, :]
            loc_a = loc_a * m_mask
            loc_b = loc_b * m_mask

            bid_p = xp.broadcast_to(self.bid[pb][:, :, None], (B, R_slots, R_slots))
            bid_q = xp.broadcast_to(self.bid[qb][:, None, :], (B, R_slots, R_slots))
            _scatter_add(xp, alpha, (bid_p.ravel(), bid_q.ravel()), loc_a.ravel())
            _scatter_add(xp, beta, (bid_p.ravel(), bid_q.ravel()), loc_b.ravel())

            diff_pq = (pb != qb)[:, None, None]
            loc_a_off = xp.where(diff_pq, loc_a, 0.0)
            loc_b_off = xp.where(diff_pq, loc_b, 0.0)
            _scatter_add(xp, alpha, (bid_q.ravel(), bid_p.ravel()), loc_a_off.ravel())
            _scatter_add(xp, beta, (bid_q.ravel(), bid_p.ravel()), loc_b_off.ravel())

        # (b) Mid tier (p < q): smooth 7x7 double quadrature
        n_mid = len(self.mid_p_up)
        batch_mid = 2048 if self.use_gpu else 512
        for start in range(0, n_mid, batch_mid):
            end = min(n_mid, start + batch_mid)
            pb = xp.asarray(self.mid_p_up[start:end])
            qb = xp.asarray(self.mid_q_up[start:end])
            B = end - start

            obs = self.pos64[1][pb]  # (B, nq_m, 3)
            src = self.pos64[1][qb]  # (B, nq_m, 3)
            diff = obs[:, :, None, :] - src[:, None, :, :]
            R = xp.sqrt(xp.sum(diff * diff, axis=-1))
            y = 0.5 * s_over_c * R
            G = xp.where(y > 700.0, 0.0, xp.exp(-xp.minimum(y, 700.0)) * INV_FOUR_PI / xp.maximum(R, 1e-300))

            fp_w = self.tri_fw64[1][pb]  # (B, R, nq_m, 3)
            fq_w = self.tri_fw64[1][qb]
            dp_w = self.tri_dw64[1][pb]  # (B, R, nq_m)
            dq_w = self.tri_dw64[1][qb]

            loc_a = xp.zeros((B, R_slots, R_slots), dtype=xp.float64)
            for c in range(3):
                loc_a = loc_a + xp.matmul(xp.matmul(fp_w[..., c], G), xp.swapaxes(fq_w[..., c], 1, 2))
            loc_b = xp.matmul(xp.matmul(dp_w, G), xp.swapaxes(dq_w, 1, 2))

            m_mask = self.bmask64[pb][:, :, None] * self.bmask64[qb][:, None, :]
            loc_a = loc_a * m_mask
            loc_b = loc_b * m_mask
            bid_p = xp.broadcast_to(self.bid[pb][:, :, None], (B, R_slots, R_slots))
            bid_q = xp.broadcast_to(self.bid[qb][:, None, :], (B, R_slots, R_slots))
            _scatter_add(xp, alpha, (bid_p.ravel(), bid_q.ravel()), loc_a.ravel())
            _scatter_add(xp, beta, (bid_p.ravel(), bid_q.ravel()), loc_b.ravel())
            _scatter_add(xp, alpha, (bid_q.ravel(), bid_p.ravel()), loc_a.ravel())
            _scatter_add(xp, beta, (bid_q.ravel(), bid_p.ravel()), loc_b.ravel())

        # (c) Far tier (p < q): dense tiled 3x3 double quadrature via batched matmul
        nq_f = self.nq[2]
        nt = self.nt
        tile_t = 256 if self.use_gpu else 128
        rwg_bool = self.has_rwg_u8 != 0
        for p0 in range(0, nt, tile_t):
            p1 = min(nt, p0 + tile_t)
            P = p1 - p0
            cp_c = self.centroids64[p0:p1]
            dp_d = self.diams64[p0:p1]
            rp_r = rwg_bool[p0:p1]
            pos_p = self.pos64[2][p0:p1]      # (P, nq_f, 3)
            fp_w = self.tri_fw64[2][p0:p1]    # (P, R, nq_f, 3)
            dp_w = self.tri_dw64[2][p0:p1]    # (P, R, nq_f)
            bp_id = self.bid[p0:p1]           # (P, R)
            bp_mk = self.bmask64[p0:p1]       # (P, R)
            p_idx = xp.arange(p0, p1, dtype=xp.int32)[:, None]

            for q0 in range(p0, nt, tile_t):
                q1 = min(nt, q0 + tile_t)
                Q = q1 - q0
                cq_c = self.centroids64[q0:q1]
                dq_d = self.diams64[q0:q1]
                rq_r = rwg_bool[q0:q1]
                q_idx = xp.arange(q0, q1, dtype=xp.int32)[None, :]

                cdiff = cp_c[:, None, :] - cq_c[None, :, :]
                cdist = xp.sqrt(xp.sum(cdiff * cdiff, axis=-1))
                hmax = xp.maximum(dp_d[:, None], dq_d[None, :])
                far_mask = (rp_r[:, None] & rq_r[None, :]) & (p_idx < q_idx) & (cdist >= self.far_ratio * hmax)
                if not bool(xp.any(far_mask)):
                    continue

                pos_q = self.pos64[2][q0:q1]   # (Q, nq_f, 3)
                fq_w = self.tri_fw64[2][q0:q1]  # (Q, R, nq_f, 3)
                dq_w = self.tri_dw64[2][q0:q1]  # (Q, R, nq_f)
                bq_id = self.bid[q0:q1]         # (Q, R)
                bq_mk = self.bmask64[q0:q1]     # (Q, R)

                # Compute (P*nq_f, Q*nq_f) distance & instantaneous kernel
                pa = pos_p.reshape(P * nq_f, 3)
                qa = pos_q.reshape(Q * nq_f, 3)
                # Use ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b for fast BLAS distance
                p_sq = xp.sum(pa * pa, axis=1, keepdims=True)
                q_sq = xp.sum(qa * qa, axis=1, keepdims=True).T
                r2 = xp.maximum(p_sq + q_sq - 2.0 * xp.matmul(pa, qa.T), 0.0)
                R = xp.sqrt(r2)
                y = 0.5 * s_over_c * R
                G = xp.where(
                    y > 700.0,
                    0.0,
                    xp.exp(-xp.minimum(y, 700.0)) * INV_FOUR_PI / xp.maximum(R, 1e-300),
                )
                G = G.reshape(P, nq_f, Q, nq_f) * far_mask[:, None, :, None]
                G_p = G.reshape(P, nq_f, Q * nq_f)

                loc_a = xp.zeros((Q, P, R_slots, R_slots), dtype=xp.float64)
                for c in range(3):
                    # (P, R, nq_f) @ (P, nq_f, Q*nq_f) -> (P, R, Q, nq_f)
                    T = xp.matmul(fp_w[..., c], G_p).reshape(P, R_slots, Q, nq_f)
                    # (Q, P*R, nq_f) @ (Q, nq_f, R) -> (Q, P, R, R)
                    T_q = xp.transpose(T, (2, 0, 1, 3)).reshape(Q, P * R_slots, nq_f)
                    loc_a = loc_a + xp.matmul(T_q, xp.swapaxes(fq_w[..., c], 1, 2)).reshape(
                        Q, P, R_slots, R_slots
                    )
                Tb = xp.matmul(dp_w, G_p).reshape(P, R_slots, Q, nq_f)
                Tb_q = xp.transpose(Tb, (2, 0, 1, 3)).reshape(Q, P * R_slots, nq_f)
                loc_b = xp.matmul(Tb_q, xp.swapaxes(dq_w, 1, 2)).reshape(Q, P, R_slots, R_slots)

                # Apply RWG slot validity mask and scatter (p, q) and (q, p)
                m_mask = bp_mk[None, :, :, None] * bq_mk[:, None, None, :]
                loc_a = loc_a * m_mask
                loc_b = loc_b * m_mask

                bid_p = xp.broadcast_to(bp_id[None, :, :, None], (Q, P, R_slots, R_slots))
                bid_q = xp.broadcast_to(bq_id[:, None, None, :], (Q, P, R_slots, R_slots))
                _scatter_add(xp, alpha, (bid_p.ravel(), bid_q.ravel()), loc_a.ravel())
                _scatter_add(xp, beta, (bid_p.ravel(), bid_q.ravel()), loc_b.ravel())
                _scatter_add(xp, alpha, (bid_q.ravel(), bid_p.ravel()), loc_a.ravel())
                _scatter_add(xp, beta, (bid_q.ravel(), bid_p.ravel()), loc_b.ravel())

    # ------------------------------------------------------------------
    # 2. Vectorized Plane-Wave Laguerre Excitation Assembly
    # ------------------------------------------------------------------

    def assemble_tested_laguerre(
        self,
        source: ExcitationSource,
        tri_quad_points: int,
        wire_quad_points: int,
    ) -> Optional[DenseMatrix]:
        """Vectorized RHS V_{m,i} for standard PlaneWaveSource pulses; returns None to fall back."""
        if not isinstance(source, PlaneWaveSource):
            return None
        pulse = source.pulse
        if not isinstance(
            pulse,
            (
                GaussianPulse,
                LightMeterGaussianPulse,
                GaussianDerivativePulse,
                ModulatedGaussianPulse,
                TriangularPulse,
            ),
        ):
            return None
        if self.space.mesh.wires or self.space.junction_ids:
            # Hybrid meshes are small; let exact scalar path handle wire & junction excitation
            return None

        xp = self.xp
        # Match mid-tier quadrature if tri_quad_points == tri_mid_points, else build ad-hoc
        if tri_quad_points == self.opts.tri_mid_points:
            pos_t = self.pos64[1]      # (nt, nq, 3)
            fw_t = self.tri_fw64[1]    # (nt, R, nq, 3)
        elif tri_quad_points == self.opts.tri_far_points:
            pos_t = self.pos64[2]
            fw_t = self.tri_fw64[2]
        elif tri_quad_points == self.opts.tri_near_points:
            pos_t = self.pos64[0]
            fw_t = self.tri_fw64[0]
        else:
            return None

        nt = self.nt
        nq = pos_t.shape[1]
        n_deg = self.deg_count
        s = float(self.temporal.scale_s)
        base_dur = float(pulse.effective_duration())

        # Composite 64-panel x 16-pt Gauss-Legendre rule on [0, 1] (matches project_signal)
        num_panels = 64
        gl = GaussLegendreRule(16)
        h_u = _np.empty(num_panels * 16, dtype=_np.float64)
        h_w = _np.empty(num_panels * 16, dtype=_np.float64)
        inv_p = 1.0 / num_panels
        for p in range(num_panels):
            for q_idx in range(16):
                idx = p * 16 + q_idx
                h_u[idx] = (p + gl.nodes_01[q_idx]) * inv_p
                h_w[idx] = gl.weights_01[q_idx] * inv_p
        u_gl = xp.asarray(h_u)  # (1024,)
        w_gl = xp.asarray(h_w)  # (1024,)

        k_hat = xp.asarray([source.k_hat.x, source.k_hat.y, source.k_hat.z], dtype=xp.float64)
        r_ref = xp.asarray([source.r_ref.x, source.r_ref.y, source.r_ref.z], dtype=xp.float64)
        e0 = xp.asarray([source.e0.x, source.e0.y, source.e0.z], dtype=xp.float64)

        # Scalar basis coupling coeff[t, slot, a] = (f_m(r_a) . E0) * w_area
        coeff = xp.sum(fw_t * e0[None, None, None, :], axis=-1) * self.bmask64[:, :, None]  # (nt, R, nq)

        # Flatten all quadrature points (nt * nq, 3) and project in chunks
        pts_flat = pos_t.reshape(nt * nq, 3)
        delays = xp.matmul(pts_flat - r_ref[None, :], k_hat) / C0  # (Q,)
        t_ends = xp.maximum(base_dur, base_dur + delays)            # (Q,)
        Q_tot = nt * nq

        proj_all = xp.zeros((Q_tot, n_deg), dtype=xp.float64)
        chunk = 256 if self.use_gpu else 128

        for c0 in range(0, Q_tot, chunk):
            c1 = min(Q_tot, c0 + chunk)
            d_c = delays[c0:c1, None]      # (B, 1)
            te_c = t_ends[c0:c1, None]     # (B, 1)
            t_grid = te_c * u_gl[None, :]  # (B, 1024)
            tau = t_grid - d_c

            if isinstance(pulse, GaussianPulse):
                u_p = (tau - pulse.t0) * pulse._inv_sigma
                fv = xp.where(tau >= 0.0, pulse.amplitude * xp.exp(-0.5 * u_p * u_p), 0.0)
            elif isinstance(pulse, LightMeterGaussianPulse):
                g_p = pulse._inv_tau * (tau - pulse.t0_sec)
                fv = xp.where(tau >= 0.0, pulse.amplitude * pulse._scale * xp.exp(-g_p * g_p), 0.0)
            elif isinstance(pulse, GaussianDerivativePulse):
                u_p = (tau - pulse.t0) * pulse._inv_sigma
                fv = xp.where(tau >= 0.0, pulse.amplitude * (-u_p) * xp.exp(0.5 - 0.5 * u_p * u_p), 0.0)
            elif isinstance(pulse, ModulatedGaussianPulse):
                dt_p = tau - pulse.t0
                u_p = dt_p * pulse._inv_sigma
                fv = xp.where(
                    tau >= 0.0,
                    pulse.amplitude * xp.exp(-0.5 * u_p * u_p) * xp.sin(pulse.omega0 * dt_p),
                    0.0,
                )
            else:
                assert isinstance(pulse, TriangularPulse)
                u_p = (tau - pulse.t_start) / pulse.duration
                tri_v = xp.where(u_p <= 0.5, 2.0 * u_p, 2.0 * (1.0 - u_p))
                fv = xp.where((u_p > 0.0) & (u_p < 1.0), pulse.amplitude * tri_v, 0.0)

            w_st = (s * te_c * w_gl[None, :]) * fv  # (B, 1024)
            x = s * t_grid
            valid_x = (x >= 0.0) & (x <= 1400.0)
            x_safe = xp.where(valid_x, x, 0.0)
            p0 = xp.where(valid_x, xp.exp(-0.5 * x_safe), 0.0)
            proj_all[c0:c1, 0] = xp.sum(w_st * p0, axis=1)
            if n_deg > 1:
                p1 = (1.0 - x_safe) * p0
                proj_all[c0:c1, 1] = xp.sum(w_st * p1, axis=1)
                for k in range(2, n_deg):
                    dk = float(k)
                    p2 = ((2.0 * dk - 1.0 - x_safe) * p1 - (dk - 1.0) * p0) / dk
                    proj_all[c0:c1, k] = xp.sum(w_st * p2, axis=1)
                    p0, p1 = p1, p2

        # Contract per-triangle: (nt, R, nq) @ (nt, nq, n_deg) -> (nt, R, n_deg)
        proj_t = proj_all.reshape(nt, nq, n_deg)
        contrib = xp.matmul(coeff, proj_t)  # (nt, R, n_deg)
        v_xp = xp.zeros((self.n_bases, n_deg), dtype=xp.float64)
        _scatter_add(xp, v_xp, self.bid.ravel(), contrib.reshape(nt * self.max_rwg, n_deg))
        return _dense_from_xp(xp, v_xp)

    # ------------------------------------------------------------------
    # 3. 3-Tier Accelerated Triangle-Triangle Marching (CuPy CUDA & NumPy BLAS)
    # ------------------------------------------------------------------

    def _init_marching_state(self) -> None:
        xp = self.xp
        dt = self.dt_xp
        nt = self.nt

        # Cast geometry & RWG incidence arrays to marching precision dt_xp
        self.pos_m = [p.astype(dt, copy=False) for p in self.pos64]
        self.aw_m = [a.astype(dt, copy=False) for a in self.aw64]
        self.tri_f_m = [f.astype(dt, copy=False) for f in self.tri_f64]
        self.tri_fw_m = [fw.astype(dt, copy=False) for fw in self.tri_fw64]
        self.tri_dw_m = [dw.astype(dt, copy=False) for dw in self.tri_dw64]
        self.bdiv_m = self.bdiv64.astype(dt, copy=False)
        self.bmask_m = self.bmask64.astype(dt, copy=False)

        # Precompute division-free recurrence coefficients
        h_inv = _np.zeros(self.deg_count, dtype=self.dt_np)
        h_c1 = _np.zeros(self.deg_count, dtype=self.dt_np)
        h_c2 = _np.zeros(self.deg_count, dtype=self.dt_np)
        for k in range(1, self.deg_count):
            dk = float(k)
            h_inv[k] = self.dt_np(1.0 / dk)
            h_c1[k] = self.dt_np((2.0 * dk - 1.0) / dk)
            h_c2[k] = self.dt_np((dk - 1.0) / dk)
        self.h_inv_k = h_inv
        self.h_c1_k = h_c1
        self.h_c2_k = h_c2
        self.inv_k_s = [dt(float(v)) for v in h_inv]
        self.c1_k_s = [dt(float(v)) for v in h_c1]
        self.c2_k_s = [dt(float(v)) for v in h_c2]
        self.d_inv_k = xp.asarray(h_inv)
        self.d_c1_k = xp.asarray(h_c1)
        self.d_c2_k = xp.asarray(h_c2)

        self.kernels = _get_cupy_march_kernels(self.single) if self.use_gpu else None
        if self.kernels is not None:
            self.mode_name = "cupy_cuda_kernel"
            # SoA geometry & element-major (q-major) device history for RawKernel
            self.d_pos_x = [xp.ascontiguousarray(p[..., 0].ravel()) for p in self.pos_m]
            self.d_pos_y = [xp.ascontiguousarray(p[..., 1].ravel()) for p in self.pos_m]
            self.d_pos_z = [xp.ascontiguousarray(p[..., 2].ravel()) for p in self.pos_m]
            self.d_aw_flat = [xp.ascontiguousarray(a.ravel()) for a in self.aw_m]
            self.d_tri_cx = xp.ascontiguousarray(self.centroids64[:, 0].astype(dt))
            self.d_tri_cy = xp.ascontiguousarray(self.centroids64[:, 1].astype(dt))
            self.d_tri_cz = xp.ascontiguousarray(self.centroids64[:, 2].astype(dt))
            self.d_tri_h = xp.ascontiguousarray(self.diams64.astype(dt))

            self.d_Ex = [xp.zeros((nt * nq, self.deg_count), dtype=dt) for nq in self.nq]
            self.d_Ey = [xp.zeros((nt * nq, self.deg_count), dtype=dt) for nq in self.nq]
            self.d_Ez = [xp.zeros((nt * nq, self.deg_count), dtype=dt) for nq in self.nq]
            self.d_D = xp.zeros((nt, self.deg_count), dtype=dt)

            self.d_Wx = [xp.zeros(nt * nq, dtype=dt) for nq in self.nq]
            self.d_Wy = [xp.zeros(nt * nq, dtype=dt) for nq in self.nq]
            self.d_Wz = [xp.zeros(nt * nq, dtype=dt) for nq in self.nq]
            self.d_S = [xp.zeros(nt * nq, dtype=dt) for nq in self.nq]
        else:
            self.mode_name = "cupy_gemm" if self.use_gpu else "numpy_blas_gemm"
            # Unified xp tiled GEMM history: E_src[tier] has shape (deg_count, nt, nq, 4)
            # pre-weighted by aw (cols 0..2 = aw * E_xyz, col 3 = aw * D_tri).
            self.E_src = [xp.zeros((self.deg_count, nt, nq, 4), dtype=dt) for nq in self.nq]

    def push_degree(self, deg_j: int, e_cur: Sequence[float], d_cur: Sequence[float]) -> None:
        """Populate element-level triangle source history E_tri, D_tri for solved degree j."""
        if not self.has_tris:
            return
        xp = self.xp
        dt = self.dt_xp
        e_vec = xp.asarray(_np.asarray(e_cur, dtype=self.dt_np))
        d_vec = xp.asarray(_np.asarray(d_cur, dtype=self.dt_np))

        e_tri_slots = e_vec[self.bid] * self.bmask_m  # (nt, R)
        d_tri_slots = d_vec[self.bid] * self.bmask_m  # (nt, R)
        d_slice = xp.sum(d_tri_slots * self.bdiv_m, axis=1)  # (nt,)

        if self.kernels is not None:
            k_scat_v3, k_scat_s, _, _ = self.kernels
            threads = 256
            for tier in range(3):
                # (nt, R) @ (nt, R, nq, 3) -> (nt, nq, 3)
                e_pts = xp.einsum("tr,trqc->tqc", e_tri_slots, self.tri_f_m[tier])
                n_pts = self.nt * self.nq[tier]
                sx = xp.ascontiguousarray(e_pts[..., 0].ravel())
                sy = xp.ascontiguousarray(e_pts[..., 1].ravel())
                sz = xp.ascontiguousarray(e_pts[..., 2].ravel())
                blocks = (n_pts + threads - 1) // threads
                k_scat_v3(
                    (blocks,),
                    (threads,),
                    (
                        _np.uint64(n_pts),
                        _np.uint64(self.deg_count),
                        _np.uint64(deg_j),
                        sx,
                        sy,
                        sz,
                        self.d_Ex[tier],
                        self.d_Ey[tier],
                        self.d_Ez[tier],
                    ),
                )
            d_c = xp.ascontiguousarray(d_slice)
            blocks_d = (self.nt + threads - 1) // threads
            k_scat_s(
                (blocks_d,),
                (threads,),
                (
                    _np.uint64(self.nt),
                    _np.uint64(self.deg_count),
                    _np.uint64(deg_j),
                    d_c,
                    self.d_D,
                ),
            )
        else:
            for tier in range(3):
                e_pts = xp.einsum("tr,trqc->tqc", e_tri_slots, self.tri_f_m[tier])
                aw = self.aw_m[tier]  # (nt, nq)
                self.E_src[tier][deg_j, :, :, :3] = e_pts * aw[:, :, None]
                self.E_src[tier][deg_j, :, :, 3] = d_slice[:, None] * aw

    def evaluate_tri_history(self, deg_i: int) -> Tuple[List[float], List[float]]:
        """Evaluate triangle-triangle retarded history (hist_a, hist_b) at degree i >= 1."""
        if deg_i == 0 or not self.has_tris:
            return [0.0] * self.n_bases, [0.0] * self.n_bases

        if self.kernels is not None:
            return self._eval_degree_cuda_kernel(deg_i)
        return self._eval_degree_gemm(deg_i)

    def _eval_degree_cuda_kernel(self, deg_i: int) -> Tuple[List[float], List[float]]:
        xp = self.xp
        dt = self.dt_xp
        _, _, k_far, k_sparse = self.kernels
        threads = 128
        s_val = self.dt_np(self.temporal.scale_s)
        far_r = self.dt_np(self.far_ratio)

        # Tier 2 (far)
        q_far = self.nt * self.nq[2]
        k_far(
            ((q_far + threads - 1) // threads,),
            (threads,),
            (
                _np.uint64(self.nt),
                _np.int32(self.nq[2]),
                _np.int32(deg_i),
                _np.uint64(self.deg_count),
                s_val,
                far_r,
                self.d_pos_x[2],
                self.d_pos_y[2],
                self.d_pos_z[2],
                self.d_aw_flat[2],
                self.d_tri_cx,
                self.d_tri_cy,
                self.d_tri_cz,
                self.d_tri_h,
                self.has_rwg_u8,
                self.d_Ex[2],
                self.d_Ey[2],
                self.d_Ez[2],
                self.d_D,
                self.d_inv_k,
                self.d_c1_k,
                self.d_c2_k,
                self.d_Wx[2],
                self.d_Wy[2],
                self.d_Wz[2],
                self.d_S[2],
            ),
        )

        # Tier 1 (mid)
        if len(self.mid_dq) > 0:
            q_mid = self.nt * self.nq[1]
            k_sparse(
                ((q_mid + threads - 1) // threads,),
                (threads,),
                (
                    _np.uint64(self.nt),
                    _np.int32(self.nq[1]),
                    _np.int32(deg_i),
                    _np.uint64(self.deg_count),
                    s_val,
                    self.d_pos_x[1],
                    self.d_pos_y[1],
                    self.d_pos_z[1],
                    self.d_aw_flat[1],
                    self.has_rwg_u8,
                    self.mid_ptr,
                    self.mid_idx,
                    self.d_Ex[1],
                    self.d_Ey[1],
                    self.d_Ez[1],
                    self.d_D,
                    self.d_inv_k,
                    self.d_c1_k,
                    self.d_c2_k,
                    self.d_Wx[1],
                    self.d_Wy[1],
                    self.d_Wz[1],
                    self.d_S[1],
                ),
            )
        else:
            self.d_Wx[1].fill(0)
            self.d_Wy[1].fill(0)
            self.d_Wz[1].fill(0)
            self.d_S[1].fill(0)

        # Tier 0 (near)
        if len(self.near_dq) > 0:
            q_near = self.nt * self.nq[0]
            k_sparse(
                ((q_near + threads - 1) // threads,),
                (threads,),
                (
                    _np.uint64(self.nt),
                    _np.int32(self.nq[0]),
                    _np.int32(deg_i),
                    _np.uint64(self.deg_count),
                    s_val,
                    self.d_pos_x[0],
                    self.d_pos_y[0],
                    self.d_pos_z[0],
                    self.d_aw_flat[0],
                    self.has_rwg_u8,
                    self.near_ptr,
                    self.near_idx,
                    self.d_Ex[0],
                    self.d_Ey[0],
                    self.d_Ez[0],
                    self.d_D,
                    self.d_inv_k,
                    self.d_c1_k,
                    self.d_c2_k,
                    self.d_Wx[0],
                    self.d_Wy[0],
                    self.d_Wz[0],
                    self.d_S[0],
                ),
            )
        else:
            self.d_Wx[0].fill(0)
            self.d_Wy[0].fill(0)
            self.d_Wz[0].fill(0)
            self.d_S[0].fill(0)

        # Test all 3 tiers onto RWG bases directly on GPU
        hist_a = xp.zeros(self.n_bases, dtype=xp.float64)
        hist_b = xp.zeros(self.n_bases, dtype=xp.float64)
        bid_flat = self.bid.ravel()
        for tier in range(3):
            nq = self.nq[tier]
            wx = self.d_Wx[tier].reshape(self.nt, nq)
            wy = self.d_Wy[tier].reshape(self.nt, nq)
            wz = self.d_Wz[tier].reshape(self.nt, nq)
            sc = self.d_S[tier].reshape(self.nt, nq)
            fw = self.tri_fw_m[tier]  # (nt, R, nq, 3)
            dw = self.tri_dw_m[tier]  # (nt, R, nq)
            la = (
                xp.sum(fw[..., 0] * wx[:, None, :], axis=2)
                + xp.sum(fw[..., 1] * wy[:, None, :], axis=2)
                + xp.sum(fw[..., 2] * wz[:, None, :], axis=2)
            ).astype(xp.float64) * self.bmask64
            lb = xp.sum(dw * sc[:, None, :], axis=2).astype(xp.float64) * self.bmask64
            _scatter_add(xp, hist_a, bid_flat, la.ravel())
            _scatter_add(xp, hist_b, bid_flat, lb.ravel())

        return hist_a.get().tolist(), hist_b.get().tolist()

    def _contract_lag_block_gemm(
        self,
        R: Any,          # (..., M, K)
        mask: Any,       # bool (..., M, K) or None
        E_src: Any,      # (i, ..., K, 4)
        deg_i: int,
    ) -> Any:
        """Compute sum_{k=1}^i G^{(k)}(R) @ E_src[i - k] using BLAS/cuBLAS xp.matmul."""
        xp = self.xp
        dt = self.dt_xp
        s_over_c = dt(float(self.temporal.scale_s) / C0)
        small_tol = dt(1e-2 if self.single else 1e-5)
        direct_max = dt(140.0 if self.single else 1200.0)
        cutoff = dt(4.0 * deg_i + (60.0 if self.single else 140.0))
        small_pref = dt(-float(self.temporal.scale_s) / (FOUR_PI * C0))
        inv_4pi = dt(INV_FOUR_PI)

        x = s_over_c * R
        active = x <= cutoff
        if mask is not None:
            active = active & mask

        is_small = active & (x < small_tol)
        is_mod = active & (~is_small) & (x <= direct_max)
        is_large = active & (x > direct_max)

        any_small = bool(xp.any(is_small))
        any_mod = bool(xp.any(is_mod))
        any_large = bool(xp.any(is_large))

        out_shape = R.shape[:-1] + (4,)
        W = xp.zeros(out_shape, dtype=dt)

        # (1) Moderate-x branch (dominant path for almost all far/mid/near pairs)
        if any_mod:
            xm = xp.where(is_mod, x, dt(1.0))
            invR_m = xp.where(is_mod, inv_4pi / xp.maximum(R, dt(1e-30)), dt(0.0))
            p0 = xp.where(is_mod, xp.exp(dt(-0.5) * xm), dt(0.0))
            p1 = (dt(1.0) - xm) * p0
            g1 = (p1 - p0) * invR_m
            W = W + xp.matmul(g1, E_src[deg_i - 1])
            for k in range(2, deg_i + 1):
                a1 = self.c1_k_s[k]
                a2 = self.c2_k_s[k]
                ik = self.inv_k_s[k]
                p2 = (a1 - xm * ik) * p1 - a2 * p0
                gk = (p2 - p1) * invR_m
                W = W + xp.matmul(gk, E_src[deg_i - k])
                p0, p1 = p1, p2

        # (2) Small-x branch (exact cancellation-free L_{k-1}^{(1)}(x) / k recurrence)
        if any_small:
            xs = xp.where(is_small, x, dt(0.0))
            pref_s = xp.where(is_small, small_pref, dt(0.0))
            r0 = xp.where(is_small, xp.exp(dt(-0.5) * xs), dt(0.0))
            W = W + xp.matmul(pref_s * r0, E_src[deg_i - 1])
            if deg_i >= 2:
                r1 = (dt(2.0) - xs) * r0
                W = W + xp.matmul(pref_s * (dt(0.5) * r1), E_src[deg_i - 2])
                for k in range(3, deg_i + 1):
                    r2 = (dt(2.0) - xs * self.inv_k_s[k - 1]) * r1 - r0
                    gk = pref_s * (r2 * self.inv_k_s[k])
                    W = W + xp.matmul(gk, E_src[deg_i - k])
                    r0, r1 = r1, r2

        # (3) Large-x rescaled branch (only triggered when x > direct_x_max and x <= 4i + pad)
        if any_large:
            xl = xp.where(is_large, x, dt(1.0))
            invR_l = xp.where(is_large, inv_4pi / xp.maximum(R, dt(1e-30)), dt(0.0))
            log_under = dt(-85.0 if self.single else -745.0)
            res_big = dt(1e25 if self.single else 1e150)
            res_sm = dt(1e-25 if self.single else 1e-150)
            res_log = dt(57.56462732485114 if self.single else 345.38776394910684)

            log_sc = dt(-0.5) * xl
            p0 = xp.ones_like(xl)
            p1 = dt(1.0) - xl
            phi_prev = xp.where(log_sc > log_under, p0 * xp.exp(xp.maximum(log_sc, log_under)), dt(0.0))
            phi_curr = xp.where(log_sc > log_under, p1 * xp.exp(xp.maximum(log_sc, log_under)), dt(0.0))
            W = W + xp.matmul((phi_curr - phi_prev) * invR_l, E_src[deg_i - 1])
            for k in range(2, deg_i + 1):
                a1 = self.c1_k_s[k]
                a2 = self.c2_k_s[k]
                ik = self.inv_k_s[k]
                p2 = (a1 - xl * ik) * p1 - a2 * p0
                mag = xp.abs(p2)
                too_big = mag > res_big
                too_sm = (mag > dt(0.0)) & (mag < res_sm)
                p1 = xp.where(too_big, p1 * res_sm, xp.where(too_sm, p1 * res_big, p1))
                p2 = xp.where(too_big, p2 * res_sm, xp.where(too_sm, p2 * res_big, p2))
                log_sc = xp.where(too_big, log_sc + res_log, xp.where(too_sm, log_sc - res_log, log_sc))
                phi_next = xp.where(log_sc > log_under, p2 * xp.exp(xp.maximum(log_sc, log_under)), dt(0.0))
                W = W + xp.matmul((phi_next - phi_curr) * invR_l, E_src[deg_i - k])
                p0, p1 = p1, p2
                phi_prev, phi_curr = phi_curr, phi_next

        return W

    def _eval_degree_gemm(self, deg_i: int) -> Tuple[List[float], List[float]]:
        """Evaluate all 3 tiers using tiled BLAS/cuBLAS xp.matmul."""
        xp = self.xp
        dt = self.dt_xp
        nt = self.nt

        W_tiers = [xp.zeros((nt, nq, 4), dtype=dt) for nq in self.nq]

        # Tier 0 (near) and Tier 1 (mid): batched sparse (B, nq, nq) @ (B, nq, 4)
        for tier, dp_arr, dq_arr, batch_sz in (
            (0, self.near_dp, self.near_dq, 512 if self.use_gpu else 64),
            (1, self.mid_dp, self.mid_dq, 2048 if self.use_gpu else 256),
        ):
            n_pairs = len(dp_arr)
            if n_pairs == 0:
                continue
            pos_t = self.pos_m[tier]
            E_t = self.E_src[tier][:deg_i]  # (i, nt, nq, 4)
            W_out = W_tiers[tier]
            for s0 in range(0, n_pairs, batch_sz):
                s1 = min(n_pairs, s0 + batch_sz)
                pb = xp.asarray(dp_arr[s0:s1])
                qb = xp.asarray(dq_arr[s0:s1])
                obs = pos_t[pb]  # (B, nq, 3)
                src = pos_t[qb]  # (B, nq, 3)
                diff = obs[:, :, None, :] - src[:, None, :, :]
                R = xp.sqrt(xp.sum(diff * diff, axis=-1))
                E_blk = E_t[:, qb, :, :]  # (i, B, nq, 4)
                W_blk = self._contract_lag_block_gemm(R, None, E_blk, deg_i)  # (B, nq, 4)
                _scatter_add(xp, W_out, pb, W_blk)

        # Tier 2 (far): cache-tiled dense (BM, BK) @ (BK, 4) GEMM
        nq_f = self.nq[2]
        tile_t = 256 if self.use_gpu else 64
        rwg_bool = self.has_rwg_u8 != 0
        pos_f = self.pos_m[2]           # (nt, nq_f, 3)
        E_f = self.E_src[2][:deg_i]     # (i, nt, nq_f, 4)
        W_f = W_tiers[2]

        for p0 in range(0, nt, tile_t):
            p1 = min(nt, p0 + tile_t)
            P = p1 - p0
            rp = rwg_bool[p0:p1]
            if not bool(xp.any(rp)):
                continue
            cp_c = self.centroids64[p0:p1]
            dp_d = self.diams64[p0:p1]
            pa = pos_f[p0:p1].reshape(P * nq_f, 3)
            p_sq = xp.sum(pa * pa, axis=1, keepdims=True)
            p_ids = xp.arange(p0, p1, dtype=xp.int32)[:, None]
            W_acc = xp.zeros((P * nq_f, 4), dtype=dt)

            for q0 in range(0, nt, tile_t):
                q1 = min(nt, q0 + tile_t)
                Q = q1 - q0
                rq = rwg_bool[q0:q1]
                if not bool(xp.any(rq)):
                    continue
                cq_c = self.centroids64[q0:q1]
                dq_d = self.diams64[q0:q1]
                q_ids = xp.arange(q0, q1, dtype=xp.int32)[None, :]

                cdiff = cp_c[:, None, :] - cq_c[None, :, :]
                cdist = xp.sqrt(xp.sum(cdiff * cdiff, axis=-1))
                hmax = xp.maximum(dp_d[:, None], dq_d[None, :])
                far_tri = (rp[:, None] & rq[None, :]) & (p_ids != q_ids) & (cdist >= self.far_ratio * hmax)
                if not bool(xp.any(far_tri)):
                    continue

                qa = pos_f[q0:q1].reshape(Q * nq_f, 3)
                q_sq = xp.sum(qa * qa, axis=1, keepdims=True).T
                r2 = xp.maximum(p_sq + q_sq - dt(2.0) * xp.matmul(pa, qa.T), dt(0.0))
                R = xp.sqrt(r2)
                far_pt = xp.repeat(xp.repeat(far_tri, nq_f, axis=0), nq_f, axis=1)
                E_blk = E_f[:, q0:q1, :, :].reshape(deg_i, Q * nq_f, 4)
                W_acc = W_acc + self._contract_lag_block_gemm(R, far_pt, E_blk, deg_i)

            W_f[p0:p1] = W_acc.reshape(P, nq_f, 4)

        # Test all 3 tiers onto RWG bases
        hist_a = xp.zeros(self.n_bases, dtype=xp.float64)
        hist_b = xp.zeros(self.n_bases, dtype=xp.float64)
        bid_flat = self.bid.ravel()
        for tier in range(3):
            Wt = W_tiers[tier]  # (nt, nq, 4)
            fw = self.tri_fw_m[tier]  # (nt, R, nq, 3)
            dw = self.tri_dw_m[tier]  # (nt, R, nq)
            la = xp.einsum("trqc,tqc->tr", fw, Wt[..., :3]).astype(xp.float64) * self.bmask64
            lb = xp.einsum("trq,tq->tr", dw, Wt[..., 3]).astype(xp.float64) * self.bmask64
            _scatter_add(xp, hist_a, bid_flat, la.ravel())
            _scatter_add(xp, hist_b, bid_flat, lb.ravel())

        return _to_numpy(xp, hist_a).tolist(), _to_numpy(xp, hist_b).tolist()
