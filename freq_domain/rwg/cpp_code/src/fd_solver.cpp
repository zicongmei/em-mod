#include "fd_em/fd_solver.hpp"

#include "fd_em/fd_assemble_cuda.hpp"
#include "fd_em/fd_dist_solver.hpp"
#include "fd_em/quadrature.hpp"
#include "fd_em/singularity.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef EM_FD_ENABLE_LAPACK
extern "C" {
#if EM_USE_FLOAT
void cgetrf_(const int* m, const int* n, fd_em::Complex* a, const int* lda,
             int* ipiv, int* info);
void cgetrs_(const char* trans, const int* n, const int* nrhs,
             const fd_em::Complex* a, const int* lda, const int* ipiv,
             fd_em::Complex* b, const int* ldb, int* info);
#define FD_LAPACK_GETRF cgetrf_
#define FD_LAPACK_GETRS cgetrs_
#else
void zgetrf_(const int* m, const int* n, fd_em::Complex* a, const int* lda,
             int* ipiv, int* info);
void zgetrs_(const char* trans, const int* n, const int* nrhs,
             const fd_em::Complex* a, const int* lda, const int* ipiv,
             fd_em::Complex* b, const int* ldb, int* info);
#define FD_LAPACK_GETRF zgetrf_
#define FD_LAPACK_GETRS zgetrs_
#endif
}
#endif

namespace fd_em {

namespace {

double wall_time() noexcept {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
#endif
}

inline Complex cplx_div_smith(const Complex& a, const Complex& b) noexcept {
    const Real br = std::fabs(b.real());
    const Real bi = std::fabs(b.imag());
    if (br >= bi) {
        const Real r = b.imag() / b.real();
        const Real d = b.real() + b.imag() * r;
        return Complex{(a.real() + a.imag() * r) / d,
                       (a.imag() - a.real() * r) / d};
    }
    const Real r = b.real() / b.imag();
    const Real d = b.imag() + b.real() * r;
    return Complex{(a.real() * r + a.imag()) / d,
                   (a.imag() * r - a.real()) / d};
}

inline void atomic_add_complex(Complex* slot, const Complex& dz) noexcept {
    Real* raw = reinterpret_cast<Real*>(slot);
    #pragma omp atomic
    raw[0] += dz.real();
    #pragma omp atomic
    raw[1] += dz.imag();
}

// ---------------- Precomputed Quadrature Tiers ----------------

struct TriTier {
    int n_pts = 0;
    std::vector<Vec3> pos;  // [num_tris * n_pts]
    std::vector<Real> aw;   // [num_tris * n_pts]
};

struct SegTier {
    int n_pts = 0;
    std::vector<Vec3> pos;  // [num_segs * n_pts]
    std::vector<Real> lw;   // [num_segs * n_pts]
};

struct JuncRing {
    int n_pts = 0;
    std::vector<Vec3> pos;
    std::vector<Vec3> f_dS;
    std::vector<Real> div_dS;
};

TriTier build_tri_tier(const ConductorMesh& g, int order) {
    TriTier out;
    if (g.num_tris() == 0) return out;
    const TriangleQuadrature tq = TriangleQuadrature::create(order);
    out.n_pts = tq.num_points();
    const std::size_t tot = g.num_tris() * static_cast<std::size_t>(out.n_pts);
    out.pos.resize(tot);
    out.aw.resize(tot);

    const auto& verts = g.verts();
    const auto& tris = g.tris();
    const auto& areas = g.tri_areas();
    const auto& l0 = tq.l0();
    const auto& l1 = tq.l1();
    const auto& l2 = tq.l2();
    const auto& wt = tq.w();

    for (std::size_t t = 0; t < g.num_tris(); ++t) {
        const Vec3& v0 = verts[static_cast<std::size_t>(tris[t][0])];
        const Vec3& v1 = verts[static_cast<std::size_t>(tris[t][1])];
        const Vec3& v2 = verts[static_cast<std::size_t>(tris[t][2])];
        const Real area = areas[t];
        for (int q = 0; q < out.n_pts; ++q) {
            const auto qu = static_cast<std::size_t>(q);
            const std::size_t idx = t * static_cast<std::size_t>(out.n_pts) + qu;
            out.pos[idx] =
                TriangleQuadrature::bary_point(v0, v1, v2, l0[qu], l1[qu], l2[qu]);
            out.aw[idx] = area * wt[qu];
        }
    }
    return out;
}

SegTier build_seg_tier(const ConductorMesh& g, int order) {
    SegTier out;
    if (g.num_segs() == 0) return out;
    const LineQuadrature lq = LineQuadrature::create(order);
    out.n_pts = lq.num_points();
    const std::size_t tot = g.num_segs() * static_cast<std::size_t>(out.n_pts);
    out.pos.resize(tot);
    out.lw.resize(tot);

    const auto& verts = g.verts();
    const auto& segs = g.segs();
    const auto& lx = lq.x();
    const auto& lw = lq.w();

    for (std::size_t s = 0; s < g.num_segs(); ++s) {
        const Vec3& r0 = verts[static_cast<std::size_t>(segs[s].v[0])];
        const Vec3& r1 = verts[static_cast<std::size_t>(segs[s].v[1])];
        const Vec3 dr = r1 - r0;
        const Real len = segs[s].length;
        for (int q = 0; q < out.n_pts; ++q) {
            const auto qu = static_cast<std::size_t>(q);
            const std::size_t idx = s * static_cast<std::size_t>(out.n_pts) + qu;
            out.pos[idx] = axpy(lx[qu], dr, r0);
            out.lw[idx] = len * lw[qu];
        }
    }
    return out;
}

std::vector<JuncRing> build_junc_rings(const ConductorMesh& g,
                                       const BasisSpace& b,
                                       int duffy_order) {
    std::vector<JuncRing> rings;
    if (b.num_junc() == 0) return rings;
    const LineQuadrature gl =
        LineQuadrature::create(duffy_order > 0 ? duffy_order : 8);
    const int gln = gl.num_points();
    const auto& verts = g.verts();

    rings.resize(b.num_junc());
    for (std::size_t j = 0; j < b.num_junc(); ++j) {
        const JunctionBasis& jb = b.junc()[j];
        const int n_pts = static_cast<int>(jb.tris.size()) * gln * gln;
        rings[j].n_pts = n_pts;
        rings[j].pos.resize(static_cast<std::size_t>(n_pts));
        rings[j].f_dS.resize(static_cast<std::size_t>(n_pts));
        rings[j].div_dS.resize(static_cast<std::size_t>(n_pts));

        std::size_t idx = 0;
        const Vec3& vj = jb.junc_pos;
        for (const JuncTri& jt : jb.tris) {
            const Vec3 d1 = verts[static_cast<std::size_t>(jt.v_opp[0])] - vj;
            const Vec3 d2 = verts[static_cast<std::size_t>(jt.v_opp[1])] - vj;
            const Real c_vec = EM_R(-2.0) * jt.area / jb.theta_sum;
            const Real c_div = EM_R(4.0) * jt.area / jb.theta_sum;
            for (int it = 0; it < gln; ++it) {
                const auto itu = static_cast<std::size_t>(it);
                const Real tv = gl.x()[itu];
                const Vec3 qv = d1 * (EM_R(1.0) - tv) + d2 * tv;
                const Real inv_q2 = EM_R(1.0) / qv.norm_sq();
                for (int is = 0; is < gln; ++is) {
                    const auto isu = static_cast<std::size_t>(is);
                    const Real u = gl.x()[isu];
                    const Real sv = u * u;
                    const Real w2 = EM_R(2.0) * u * gl.w()[isu] * gl.w()[itu];
                    rings[j].pos[idx] = axpy(sv, qv, vj);
                    rings[j].f_dS[idx] =
                        qv * (w2 * c_vec * (EM_R(1.0) - sv * sv) * inv_q2);
                    rings[j].div_dS[idx] = w2 * c_div * sv * inv_q2;
                    ++idx;
                }
            }
        }
    }
    return rings;
}

inline int classify_tri_pair(const ConductorMesh& g, std::size_t p,
                             std::size_t q, Real near_ratio,
                             Real mid_ratio) noexcept {
    if (p == q) return 0;
    const Real d = dist(g.tri_centroids()[p], g.tri_centroids()[q]);
    const Real h = std::max(g.tri_h()[p], g.tri_h()[q]);
    if (d < near_ratio * h) return 0;
    if (d < mid_ratio * h) return 1;
    return 2;
}

inline bool is_seg_pair_near(const ConductorMesh& g, std::size_t u,
                             std::size_t v, Real near_ratio) noexcept {
    if (u == v) return true;
    const Real d = dist(g.segs()[u].midpoint, g.segs()[v].midpoint);
    const Real h = std::max(g.segs()[u].length, g.segs()[v].length);
    return d < near_ratio * h;
}

inline Vec3 seg_basis_wilton_vec(const ConductorMesh& g, const BasisSpace& b,
                                 std::size_t seg_idx, int n_global, int8_t sn,
                                 Real I0, Real I1) noexcept {
    const WireSegment& seg = g.segs()[seg_idx];
    const int v_free = b.seg_basis_free_vertex(n_global, sn);
    const Real L = b.seg_basis_len(n_global, sn);
    const Real coeff = (v_free == seg.v[0]) ? I1 : (I1 - seg.length * I0);
    return seg.tangent * ((static_cast<Real>(sn) / L) * coeff);
}

inline void junc_eval_ray_t2(const Vec3& ra, const Vec3& fa, Real da,
                             const Vec3& vj, const Vec3& d1b, const Vec3& d2b,
                             Real cv2, Real cd2, Real a_eff, Real inv_4pi,
                             Real t2, Real wt2, Complex& sum_a,
                             Complex& sum_b) noexcept {
    const Vec3 qb = d1b * (EM_R(1.0) - t2) + d2b * t2;
    const Real inv_qb2 = EM_R(1.0) / qb.norm_sq();
    Real j0 = EM_R(0.0), j1 = EM_R(0.0), j2 = EM_R(0.0);
    junc_ray_integrals_012(ra, vj, qb, a_eff, &j0, &j1, &j2);
    sum_a += Complex{
        inv_4pi * wt2 * cv2 * inv_qb2 * dot(fa, qb) * (j0 - j2), EM_R(0.0)};
    sum_b += Complex{inv_4pi * wt2 * cd2 * inv_qb2 * da * j1, EM_R(0.0)};
}

// ---------------- Complex Matrix Scatter Target ----------------

struct MatTarget {
    Complex* Z = nullptr;
    std::size_t N = 0;
    bool distributed = false;
    std::size_t mb = 0;
    std::size_t nb = 0;
    std::size_t nprow = 1;
    std::size_t npcol = 1;
    std::size_t myrow = 0;
    std::size_t mycol = 0;
    std::size_t lld = 0;
    std::size_t loc_n = 0;
    Complex c_a{EM_R(0.0), EM_R(0.0)};
    Complex c_b{EM_R(0.0), EM_R(0.0)};
#ifdef EM_ENABLE_CUDA
    std::vector<std::vector<MatrixTriplet>>* thr_trips = nullptr;
#endif
};

inline void target_add(const MatTarget& t, std::size_t m, std::size_t n,
                       const Complex& da, const Complex& db) {
    const Complex dz = t.c_a * da + t.c_b * db;
    std::size_t idx = 0;
    if (!t.distributed) {
        idx = n * t.N + m;
    } else {
        const std::size_t br = m / t.mb;
        if ((br % t.nprow) != t.myrow) return;
        const std::size_t bc = n / t.nb;
        if ((bc % t.npcol) != t.mycol) return;
        const std::size_t lr = (br / t.nprow) * t.mb + (m % t.mb);
        const std::size_t lc = (bc / t.npcol) * t.nb + (n % t.nb);
        idx = lc * t.lld + lr;
    }
#ifdef EM_ENABLE_CUDA
    if (t.thr_trips != nullptr) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        if (tid < 0 || static_cast<std::size_t>(tid) >= t.thr_trips->size()) {
            tid = 0;
        }
        (*t.thr_trips)[static_cast<std::size_t>(tid)].push_back(
            MatrixTriplet{idx, to_pod(dz)});
        return;
    }
#endif
    atomic_add_complex(t.Z + idx, dz);
}

inline void scatter_sym(const MatTarget& t, std::size_t m, std::size_t n,
                        const Complex& da, const Complex& db) {
    target_add(t, m, n, da, db);
    if (m != n) {
        target_add(t, n, m, da, db);
    }
}

inline void scatter_pair_both(const MatTarget& t, std::size_t m, std::size_t n,
                              const Complex& da, const Complex& db) {
    if (m == n) {
        target_add(t, m, m, da * EM_R(2.0), db * EM_R(2.0));
    } else {
        target_add(t, m, n, da, db);
        target_add(t, n, m, da, db);
    }
}

#ifdef EM_ENABLE_CUDA
bool assemble_tris_gpu(const ConductorMesh& g, const BasisSpace& b,
                       Real k_wave, const MatTarget& tgt,
                       CudaRwgAssembler& gpu_asm, Complex* d_Z_ext) {
    const std::size_t N = tgt.N;
    const std::size_t nt = g.num_tris();
    const std::size_t lld_eff = tgt.distributed ? tgt.lld : tgt.N;
    const std::size_t loc_n_eff = tgt.distributed ? tgt.loc_n : tgt.N;
    if (lld_eff == 0 || loc_n_eff == 0) return true;

    std::vector<int32_t> row_map(N, -1);
    std::vector<int32_t> col_map(N, -1);
    std::vector<uint32_t> r_list;
    std::vector<uint32_t> c_list;
    r_list.reserve(nt);
    c_list.reserve(nt);

    if (!tgt.distributed) {
        for (std::size_t i = 0; i < N; ++i) {
            row_map[i] = static_cast<int32_t>(i);
            col_map[i] = static_cast<int32_t>(i);
        }
    } else {
        for (std::size_t m = 0; m < N; ++m) {
            const std::size_t br = m / tgt.mb;
            row_map[m] =
                ((br % tgt.nprow) == tgt.myrow)
                    ? static_cast<int32_t>((br / tgt.nprow) * tgt.mb + (m % tgt.mb))
                    : -1;
        }
        for (std::size_t n = 0; n < N; ++n) {
            const std::size_t bc = n / tgt.nb;
            col_map[n] =
                ((bc % tgt.npcol) == tgt.mycol)
                    ? static_cast<int32_t>((bc / tgt.npcol) * tgt.nb + (n % tgt.nb))
                    : -1;
        }
    }

    for (std::size_t p = 0; p < nt; ++p) {
        const ElemIncidence& inc = b.tri_inc()[p];
        for (int im = 0; im < inc.count(); ++im) {
            if (row_map[static_cast<std::size_t>(
                    inc.basis_idx[static_cast<std::size_t>(im)])] >= 0) {
                r_list.push_back(static_cast<uint32_t>(p));
                break;
            }
        }
    }

    if (d_Z_ext != nullptr) {
        if (!tgt.distributed) {
            // Single-GPU direct-VRAM full matrix: exploit upper-triangle symmetry (2x faster).
            return gpu_asm.assemble_tris(
                k_wave, tgt.c_a, tgt.c_b, lld_eff, loc_n_eff, row_map.data(),
                col_map.data(), r_list.data(), r_list.size(), r_list.data(),
                r_list.size(), /*symmetric_upper=*/true, d_Z_ext, nullptr);
        }
        for (std::size_t q = 0; q < nt; ++q) {
            const ElemIncidence& inc = b.tri_inc()[q];
            for (int in = 0; in < inc.count(); ++in) {
                if (col_map[static_cast<std::size_t>(
                        inc.basis_idx[static_cast<std::size_t>(in)])] >= 0) {
                    c_list.push_back(static_cast<uint32_t>(q));
                    break;
                }
            }
        }
        return gpu_asm.assemble_tris(
            k_wave, tgt.c_a, tgt.c_b, lld_eff, loc_n_eff, row_map.data(),
            col_map.data(), r_list.data(), r_list.size(), c_list.data(),
            c_list.size(), /*symmetric_upper=*/false, d_Z_ext, nullptr);
    }

    // Host target with VRAM strip-mining fallback
    const std::size_t free_vram = CudaRwgAssembler::free_vram_bytes();
    const std::size_t bytes_per_col = lld_eff * sizeof(Complex);
    const std::size_t avail =
        static_cast<std::size_t>(0.55 * static_cast<double>(free_vram));
    std::size_t strip_cols =
        (bytes_per_col > 0) ? (avail / bytes_per_col) : 0;
    if (strip_cols > loc_n_eff) strip_cols = loc_n_eff;
    if (strip_cols == 0) return false;

    if (!tgt.distributed && strip_cols == loc_n_eff) {
        return gpu_asm.assemble_tris(
            k_wave, tgt.c_a, tgt.c_b, lld_eff, loc_n_eff, row_map.data(),
            col_map.data(), r_list.data(), r_list.size(), r_list.data(),
            r_list.size(), /*symmetric_upper=*/true, nullptr, tgt.Z);
    }

    std::vector<int32_t> strip_col_map(N, -1);
    for (std::size_t sc0 = 0; sc0 < loc_n_eff; sc0 += strip_cols) {
        const std::size_t sc_w = std::min(strip_cols, loc_n_eff - sc0);
        const std::size_t sc1 = sc0 + sc_w;
        for (std::size_t n = 0; n < N; ++n) {
            const int32_t lc = col_map[n];
            strip_col_map[n] =
                (lc >= 0 && static_cast<std::size_t>(lc) >= sc0 &&
                 static_cast<std::size_t>(lc) < sc1)
                    ? static_cast<int32_t>(static_cast<std::size_t>(lc) - sc0)
                    : -1;
        }
        c_list.clear();
        for (std::size_t q = 0; q < nt; ++q) {
            const ElemIncidence& inc = b.tri_inc()[q];
            for (int in = 0; in < inc.count(); ++in) {
                if (strip_col_map[static_cast<std::size_t>(
                        inc.basis_idx[static_cast<std::size_t>(in)])] >= 0) {
                    c_list.push_back(static_cast<uint32_t>(q));
                    break;
                }
            }
        }
        if (!gpu_asm.assemble_tris(
                k_wave, tgt.c_a, tgt.c_b, lld_eff, sc_w, row_map.data(),
                strip_col_map.data(), r_list.data(), r_list.size(),
                c_list.data(), c_list.size(), /*symmetric_upper=*/false,
                nullptr, tgt.Z + sc0 * lld_eff)) {
            return false;
        }
    }
    return true;
}
#endif

void assemble_fd_system(const ConductorMesh& g,
                        const BasisSpace& b,
                        const FdSource& src,
                        const FdSolverConfig& cfg,
                        double freq_hz,
                        const std::array<TriTier, 3>& tri_tiers,
                        const std::array<SegTier, 2>& seg_tiers,
                        const std::vector<JuncRing>& jrings,
                        const std::vector<uint8_t>& tri_r_act,
                        const std::vector<uint8_t>& tri_c_act,
                        const MatTarget& tgt_in,
                        std::vector<Complex>& V_out,
#ifdef EM_ENABLE_CUDA
                        CudaRwgAssembler* gpu_asm,
#else
                        void* gpu_asm,
#endif
                        Complex* d_Z_ext,
                        bool& out_z_on_device) {
    out_z_on_device = false;
    const std::size_t N = b.num_total();
    const std::size_t loc_elems =
        tgt_in.distributed ? (tgt_in.lld * tgt_in.loc_n) : (tgt_in.N * tgt_in.N);
    V_out.assign(N, Complex{EM_R(0.0), EM_R(0.0)});

    const Real omega = EM_R(2.0) * kPi * static_cast<Real>(freq_hz);
    const Real k = omega / kC0;
    const Real inv_4pi = kInvFourPi;

    MatTarget tgt = tgt_in;
    bool gpu_tris_done = false;

#ifdef EM_ENABLE_CUDA
    std::vector<std::vector<MatrixTriplet>> thr_trips;
    if (gpu_asm != nullptr && g.num_tris() > 0 && b.num_rwg() > 0) {
        if (assemble_tris_gpu(g, b, k, tgt, *gpu_asm, d_Z_ext)) {
            gpu_tris_done = true;
            if (d_Z_ext != nullptr) {
                out_z_on_device = true;
                if (g.num_segs() > 0 || b.num_junc() > 0) {
                    int n_thr = 1;
#ifdef _OPENMP
                    n_thr = omp_get_max_threads();
                    if (n_thr < 1) n_thr = 1;
#endif
                    thr_trips.resize(static_cast<std::size_t>(n_thr));
                    tgt.thr_trips = &thr_trips;
                }
            }
        }
    }
#else
    (void)gpu_asm;
    (void)d_Z_ext;
#endif

    if (!gpu_tris_done && loc_elems > 0 && tgt.Z != nullptr) {
        std::fill_n(tgt.Z, loc_elems, Complex{EM_R(0.0), EM_R(0.0)});
    }

    const auto& verts = g.verts();
    const auto& tris = g.tris();
    const auto& segs = g.segs();
    const auto& rwg = b.rwg();

    // 1. Triangle-Triangle (RWG-RWG) CPU path
    if (!gpu_tris_done && g.num_tris() > 0 && b.num_rwg() > 0) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (std::size_t p = 0; p < g.num_tris(); ++p) {
            const ElemIncidence& inc_p = b.tri_inc()[p];
            if (inc_p.empty()) continue;
            if (tgt.distributed && !tri_r_act[p] && !tri_c_act[p]) continue;

            for (std::size_t q = p; q < g.num_tris(); ++q) {
                const ElemIncidence& inc_q = b.tri_inc()[q];
                if (inc_q.empty()) continue;
                if (tgt.distributed) {
                    const bool want_pq = (tri_r_act[p] && tri_c_act[q]);
                    const bool want_qp =
                        (p != q) && (tri_r_act[q] && tri_c_act[p]);
                    if (!want_pq && !want_qp) continue;
                }

                const int tier =
                    classify_tri_pair(g, p, q, cfg.near_ratio, cfg.mid_ratio);
                const TriTier& tq = tri_tiers[static_cast<std::size_t>(tier)];
                const int nq = tq.n_pts;
                const Vec3* pos_p = tq.pos.data() + p * static_cast<std::size_t>(nq);
                const Real* aw_p = tq.aw.data() + p * static_cast<std::size_t>(nq);
                const Vec3* pos_q = tq.pos.data() + q * static_cast<std::size_t>(nq);
                const Real* aw_q = tq.aw.data() + q * static_cast<std::size_t>(nq);

                const int np_b = inc_p.count();
                const int nq_b = inc_q.count();
                const int max_sz = np_b * nq_b;
                std::array<Complex, 16> loc_a{};
                std::array<Complex, 16> loc_b{};
                std::vector<Complex> heap_a;
                std::vector<Complex> heap_b;
                Complex* pa = loc_a.data();
                Complex* pb = loc_b.data();
                if (max_sz > 16) {
                    heap_a.assign(static_cast<std::size_t>(max_sz), Complex{});
                    heap_b.assign(static_cast<std::size_t>(max_sz), Complex{});
                    pa = heap_a.data();
                    pb = heap_b.data();
                }

                if (tier == 0) {
                    const Vec3& qv0 = verts[static_cast<std::size_t>(tris[q][0])];
                    const Vec3& qv1 = verts[static_cast<std::size_t>(tris[q][1])];
                    const Vec3& qv2 = verts[static_cast<std::size_t>(tris[q][2])];
                    const Vec3& qn = g.tri_normals()[q];

                    for (int a = 0; a < nq; ++a) {
                        const Vec3& ra = pos_p[a];
                        const Real wa = aw_p[a];

                        Real Ib = EM_R(0.0);
                        Vec3 Ia{};
                        wilton_tri_integrals(ra, qv0, qv1, qv2, qn, &Ib, &Ia);
                        Ib *= inv_4pi;
                        Ia *= inv_4pi;

                        for (int im = 0; im < np_b; ++im) {
                            const auto imu = static_cast<std::size_t>(im);
                            const int m = inc_p.basis_idx[imu];
                            const int8_t sm = inc_p.sign[imu];
                            const Vec3 fm = b.eval_rwg(g, m, sm, ra);
                            const Real dm =
                                (sm > 0) ? rwg[static_cast<std::size_t>(m)].div_plus
                                         : rwg[static_cast<std::size_t>(m)].div_minus;
                            for (int in = 0; in < nq_b; ++in) {
                                const auto inu = static_cast<std::size_t>(in);
                                const int n = inc_q.basis_idx[inu];
                                const int8_t sn = inc_q.sign[inu];
                                const RwgBasis& rn = rwg[static_cast<std::size_t>(n)];
                                const Vec3& vf = verts[static_cast<std::size_t>(
                                    (sn > 0) ? rn.v_free_plus : rn.v_free_minus)];
                                const Real cn =
                                    (sn > 0) ? rn.coeff_plus : -rn.coeff_minus;
                                const Real dn =
                                    (sn > 0) ? rn.div_plus : rn.div_minus;
                                const Vec3 Ivec = (Ia + (ra - vf) * Ib) * cn;
                                pa[im * nq_b + in] +=
                                    Complex{wa * dot(fm, Ivec), EM_R(0.0)};
                                pb[im * nq_b + in] +=
                                    Complex{wa * dm * dn * Ib, EM_R(0.0)};
                            }
                        }

                        for (int bp = 0; bp < nq; ++bp) {
                            const Vec3& rb = pos_q[bp];
                            const Real R = dist(ra, rb);
                            const Complex gw =
                                green_smooth(R, k) * (wa * aw_q[bp] * inv_4pi);
                            for (int im = 0; im < np_b; ++im) {
                                const auto imu = static_cast<std::size_t>(im);
                                const int m = inc_p.basis_idx[imu];
                                const int8_t sm = inc_p.sign[imu];
                                const Vec3 fm = b.eval_rwg(g, m, sm, ra);
                                const Real dm =
                                    (sm > 0)
                                        ? rwg[static_cast<std::size_t>(m)].div_plus
                                        : rwg[static_cast<std::size_t>(m)].div_minus;
                                for (int in = 0; in < nq_b; ++in) {
                                    const auto inu = static_cast<std::size_t>(in);
                                    const int n = inc_q.basis_idx[inu];
                                    const int8_t sn = inc_q.sign[inu];
                                    const Vec3 fn = b.eval_rwg(g, n, sn, rb);
                                    const Real dn =
                                        (sn > 0)
                                            ? rwg[static_cast<std::size_t>(n)].div_plus
                                            : rwg[static_cast<std::size_t>(n)].div_minus;
                                    const Real fdot = dot(fm, fn);
                                    const Real dprod = dm * dn;
                                    pa[im * nq_b + in] += gw * fdot;
                                    pb[im * nq_b + in] += gw * dprod;
                                }
                            }
                        }
                    }
                } else {
                    Vec3 fm_tab[16][4];
                    Real dm_tab[4];
                    Vec3 fn_tab[16][4];
                    Real dn_tab[4];
                    const bool fast_tab = (np_b <= 4 && nq_b <= 4 && nq <= 16);
                    if (fast_tab) {
                        for (int im = 0; im < np_b; ++im) {
                            const auto imu = static_cast<std::size_t>(im);
                            const int m = inc_p.basis_idx[imu];
                            const int8_t sm = inc_p.sign[imu];
                            dm_tab[im] =
                                (sm > 0) ? rwg[static_cast<std::size_t>(m)].div_plus
                                         : rwg[static_cast<std::size_t>(m)].div_minus;
                            for (int a = 0; a < nq; ++a) {
                                fm_tab[a][im] = b.eval_rwg(g, m, sm, pos_p[a]);
                            }
                        }
                        for (int in = 0; in < nq_b; ++in) {
                            const auto inu = static_cast<std::size_t>(in);
                            const int n = inc_q.basis_idx[inu];
                            const int8_t sn = inc_q.sign[inu];
                            dn_tab[in] =
                                (sn > 0) ? rwg[static_cast<std::size_t>(n)].div_plus
                                         : rwg[static_cast<std::size_t>(n)].div_minus;
                            for (int bp = 0; bp < nq; ++bp) {
                                fn_tab[bp][in] = b.eval_rwg(g, n, sn, pos_q[bp]);
                            }
                        }
                    }

                    Real g_sum_re = EM_R(0.0);
                    Real g_sum_im = EM_R(0.0);

                    for (int a = 0; a < nq; ++a) {
                        const Vec3& ra = pos_p[a];
                        const Real wa = aw_p[a];
                        for (int bp = 0; bp < nq; ++bp) {
                            const Vec3& rb = pos_q[bp];
                            const Real R = dist(ra, rb);
                            const Real kr = k * R;
                            const Real w_ab = (wa * aw_q[bp] * inv_4pi) / R;
                            const Real g_re = w_ab * std::cos(kr);
                            const Real g_im = -w_ab * std::sin(kr);
                            g_sum_re += g_re;
                            g_sum_im += g_im;

                            if (fast_tab) {
                                for (int im = 0; im < np_b; ++im) {
                                    const Vec3& fm = fm_tab[a][im];
                                    for (int in = 0; in < nq_b; ++in) {
                                        const Real fdot = dot(fm, fn_tab[bp][in]);
                                        pa[im * nq_b + in] +=
                                            Complex{g_re * fdot, g_im * fdot};
                                    }
                                }
                            } else {
                                for (int im = 0; im < np_b; ++im) {
                                    const auto imu = static_cast<std::size_t>(im);
                                    const Vec3 fm = b.eval_rwg(
                                        g, inc_p.basis_idx[imu], inc_p.sign[imu],
                                        ra);
                                    for (int in = 0; in < nq_b; ++in) {
                                        const auto inu = static_cast<std::size_t>(in);
                                        const Vec3 fn = b.eval_rwg(
                                            g, inc_q.basis_idx[inu],
                                            inc_q.sign[inu], rb);
                                        const Real fdot = dot(fm, fn);
                                        pa[im * nq_b + in] +=
                                            Complex{g_re * fdot, g_im * fdot};
                                    }
                                }
                            }
                        }
                    }

                    if (fast_tab) {
                        for (int im = 0; im < np_b; ++im) {
                            const Real dm = dm_tab[im];
                            for (int in = 0; in < nq_b; ++in) {
                                const Real dprod = dm * dn_tab[in];
                                pb[im * nq_b + in] =
                                    Complex{g_sum_re * dprod, g_sum_im * dprod};
                            }
                        }
                    } else {
                        for (int im = 0; im < np_b; ++im) {
                            const auto imu = static_cast<std::size_t>(im);
                            const int m = inc_p.basis_idx[imu];
                            const int8_t sm = inc_p.sign[imu];
                            const Real dm =
                                (sm > 0) ? rwg[static_cast<std::size_t>(m)].div_plus
                                         : rwg[static_cast<std::size_t>(m)].div_minus;
                            for (int in = 0; in < nq_b; ++in) {
                                const auto inu = static_cast<std::size_t>(in);
                                const int n = inc_q.basis_idx[inu];
                                const int8_t sn = inc_q.sign[inu];
                                const Real dn =
                                    (sn > 0)
                                        ? rwg[static_cast<std::size_t>(n)].div_plus
                                        : rwg[static_cast<std::size_t>(n)].div_minus;
                                const Real dprod = dm * dn;
                                pb[im * nq_b + in] =
                                    Complex{g_sum_re * dprod, g_sum_im * dprod};
                            }
                        }
                    }
                }

                if (p == q) {
                    for (int im = 0; im < np_b; ++im) {
                        const int m = inc_p.basis_idx[static_cast<std::size_t>(im)];
                        for (int in = im; in < nq_b; ++in) {
                            const int n =
                                inc_q.basis_idx[static_cast<std::size_t>(in)];
                            const Complex da =
                                (pa[im * nq_b + in] + pa[in * nq_b + im]) *
                                EM_R(0.5);
                            const Complex db =
                                (pb[im * nq_b + in] + pb[in * nq_b + im]) *
                                EM_R(0.5);
                            scatter_sym(tgt, static_cast<std::size_t>(m),
                                        static_cast<std::size_t>(n), da, db);
                        }
                    }
                } else {
                    for (int im = 0; im < np_b; ++im) {
                        const int m = inc_p.basis_idx[static_cast<std::size_t>(im)];
                        for (int in = 0; in < nq_b; ++in) {
                            const int n =
                                inc_q.basis_idx[static_cast<std::size_t>(in)];
                            scatter_pair_both(tgt, static_cast<std::size_t>(m),
                                              static_cast<std::size_t>(n),
                                              pa[im * nq_b + in],
                                              pb[im * nq_b + in]);
                        }
                    }
                }
            }
        }
    }

    // 2. Segment-Segment (Wire + Junction wire halves)
    if (g.num_segs() > 0 && (b.num_wire() > 0 || b.num_junc() > 0)) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (std::size_t u = 0; u < g.num_segs(); ++u) {
            const ElemIncidence& inc_u = b.seg_inc()[u];
            if (inc_u.empty()) continue;
            for (std::size_t v = u; v < g.num_segs(); ++v) {
                const ElemIncidence& inc_v = b.seg_inc()[v];
                if (inc_v.empty()) continue;

                const bool near = is_seg_pair_near(g, u, v, cfg.near_ratio);
                const SegTier& st = seg_tiers[near ? 0u : 1u];
                const int nq = st.n_pts;
                const Vec3* pos_u = st.pos.data() + u * static_cast<std::size_t>(nq);
                const Real* lw_u = st.lw.data() + u * static_cast<std::size_t>(nq);
                const Vec3* pos_v = st.pos.data() + v * static_cast<std::size_t>(nq);
                const Real* lw_v = st.lw.data() + v * static_cast<std::size_t>(nq);
                const Real a_eff = std::sqrt(
                    EM_R(0.5) * (segs[u].radius * segs[u].radius +
                                 segs[v].radius * segs[v].radius));
                const Real a2 = a_eff * a_eff;

                const int nu_b = inc_u.count();
                const int nv_b = inc_v.count();
                const int max_sz = nu_b * nv_b;
                std::array<Complex, 16> loc_a{};
                std::array<Complex, 16> loc_b{};
                std::vector<Complex> heap_a;
                std::vector<Complex> heap_b;
                Complex* pa = loc_a.data();
                Complex* pb = loc_b.data();
                if (max_sz > 16) {
                    heap_a.assign(static_cast<std::size_t>(max_sz), Complex{});
                    heap_b.assign(static_cast<std::size_t>(max_sz), Complex{});
                    pa = heap_a.data();
                    pb = heap_b.data();
                }

                if (near) {
                    const Vec3& v0 = verts[static_cast<std::size_t>(segs[v].v[0])];
                    const Vec3& vt = segs[v].tangent;
                    const Real Lv = segs[v].length;

                    for (int a = 0; a < nq; ++a) {
                        const Vec3& ra = pos_u[a];
                        const Real wa = lw_u[a];
                        Real I0 = EM_R(0.0), I1 = EM_R(0.0);
                        wire_line_integrals(ra, v0, vt, Lv, a_eff, &I0, &I1);
                        I0 *= inv_4pi;
                        I1 *= inv_4pi;

                        for (int im = 0; im < nu_b; ++im) {
                            const auto imu = static_cast<std::size_t>(im);
                            const int m = inc_u.basis_idx[imu];
                            const int8_t sm = inc_u.sign[imu];
                            const Vec3 fm = b.eval_seg_basis(g, m, sm, ra);
                            const Real dm = b.seg_basis_div(m, sm);
                            for (int in = 0; in < nv_b; ++in) {
                                const auto inu = static_cast<std::size_t>(in);
                                const int n = inc_v.basis_idx[inu];
                                const int8_t sn = inc_v.sign[inu];
                                const Vec3 Ivec =
                                    seg_basis_wilton_vec(g, b, v, n, sn, I0, I1);
                                const Real dn = b.seg_basis_div(n, sn);
                                pa[im * nv_b + in] +=
                                    Complex{wa * dot(fm, Ivec), EM_R(0.0)};
                                pb[im * nv_b + in] +=
                                    Complex{wa * dm * dn * I0, EM_R(0.0)};
                            }
                        }

                        for (int bp = 0; bp < nq; ++bp) {
                            const Vec3& rb = pos_v[bp];
                            const Real R = std::sqrt(dist_sq(ra, rb) + a2);
                            const Complex gw =
                                green_smooth(R, k) * (wa * lw_v[bp] * inv_4pi);
                            for (int im = 0; im < nu_b; ++im) {
                                const auto imu = static_cast<std::size_t>(im);
                                const int m = inc_u.basis_idx[imu];
                                const int8_t sm = inc_u.sign[imu];
                                const Vec3 fm = b.eval_seg_basis(g, m, sm, ra);
                                const Real dm = b.seg_basis_div(m, sm);
                                for (int in = 0; in < nv_b; ++in) {
                                    const auto inu = static_cast<std::size_t>(in);
                                    const int n = inc_v.basis_idx[inu];
                                    const int8_t sn = inc_v.sign[inu];
                                    const Vec3 fn = b.eval_seg_basis(g, n, sn, rb);
                                    const Real dn = b.seg_basis_div(n, sn);
                                    pa[im * nv_b + in] += gw * dot(fm, fn);
                                    pb[im * nv_b + in] += gw * (dm * dn);
                                }
                            }
                        }
                    }
                } else {
                    for (int a = 0; a < nq; ++a) {
                        const Vec3& ra = pos_u[a];
                        const Real wa = lw_u[a];
                        for (int bp = 0; bp < nq; ++bp) {
                            const Vec3& rb = pos_v[bp];
                            const Real R = std::sqrt(dist_sq(ra, rb) + a2);
                            const Real w_ab = (wa * lw_v[bp] * inv_4pi) / R;
                            const Complex gw = exp_mi(k * R) * w_ab;
                            for (int im = 0; im < nu_b; ++im) {
                                const auto imu = static_cast<std::size_t>(im);
                                const int m = inc_u.basis_idx[imu];
                                const int8_t sm = inc_u.sign[imu];
                                const Vec3 fm = b.eval_seg_basis(g, m, sm, ra);
                                const Real dm = b.seg_basis_div(m, sm);
                                for (int in = 0; in < nv_b; ++in) {
                                    const auto inu = static_cast<std::size_t>(in);
                                    const int n = inc_v.basis_idx[inu];
                                    const int8_t sn = inc_v.sign[inu];
                                    const Vec3 fn = b.eval_seg_basis(g, n, sn, rb);
                                    const Real dn = b.seg_basis_div(n, sn);
                                    pa[im * nv_b + in] += gw * dot(fm, fn);
                                    pb[im * nv_b + in] += gw * (dm * dn);
                                }
                            }
                        }
                    }
                }

                if (u == v) {
                    for (int im = 0; im < nu_b; ++im) {
                        const int m = inc_u.basis_idx[static_cast<std::size_t>(im)];
                        for (int in = im; in < nv_b; ++in) {
                            const int n =
                                inc_v.basis_idx[static_cast<std::size_t>(in)];
                            const Complex da =
                                (pa[im * nv_b + in] + pa[in * nv_b + im]) *
                                EM_R(0.5);
                            const Complex db =
                                (pb[im * nv_b + in] + pb[in * nv_b + im]) *
                                EM_R(0.5);
                            scatter_sym(tgt, static_cast<std::size_t>(m),
                                        static_cast<std::size_t>(n), da, db);
                        }
                    }
                } else {
                    for (int im = 0; im < nu_b; ++im) {
                        const int m = inc_u.basis_idx[static_cast<std::size_t>(im)];
                        for (int in = 0; in < nv_b; ++in) {
                            const int n =
                                inc_v.basis_idx[static_cast<std::size_t>(in)];
                            scatter_pair_both(tgt, static_cast<std::size_t>(m),
                                              static_cast<std::size_t>(n),
                                              pa[im * nv_b + in],
                                              pb[im * nv_b + in]);
                        }
                    }
                }
            }
        }
    }

    // 3. Triangle-Segment (RWG <-> Wire & Junction wire halves)
    if (g.num_tris() > 0 && g.num_segs() > 0 && b.num_rwg() > 0 &&
        (b.num_wire() > 0 || b.num_junc() > 0)) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (std::size_t p = 0; p < g.num_tris(); ++p) {
            const ElemIncidence& inc_p = b.tri_inc()[p];
            if (inc_p.empty()) continue;
            for (std::size_t v = 0; v < g.num_segs(); ++v) {
                const ElemIncidence& inc_v = b.seg_inc()[v];
                if (inc_v.empty()) continue;

                const Real d = dist(g.tri_centroids()[p], segs[v].midpoint);
                const Real h = std::max(g.tri_h()[p], segs[v].length);
                const bool near = (d < cfg.near_ratio * h);

                const TriTier& tt = tri_tiers[near ? 0u : 2u];
                const SegTier& st = seg_tiers[near ? 0u : 1u];
                const int nqp = tt.n_pts;
                const int nqv = st.n_pts;
                const Vec3* pos_p = tt.pos.data() + p * static_cast<std::size_t>(nqp);
                const Real* aw_p = tt.aw.data() + p * static_cast<std::size_t>(nqp);
                const Vec3* pos_v = st.pos.data() + v * static_cast<std::size_t>(nqv);
                const Real* lw_v = st.lw.data() + v * static_cast<std::size_t>(nqv);
                const Real av2 = segs[v].radius * segs[v].radius;

                const int np_b = inc_p.count();
                const int nv_b = inc_v.count();
                const int max_sz = np_b * nv_b;
                std::array<Complex, 16> loc_a{};
                std::array<Complex, 16> loc_b{};
                std::vector<Complex> heap_a;
                std::vector<Complex> heap_b;
                Complex* pa = loc_a.data();
                Complex* pb = loc_b.data();
                if (max_sz > 16) {
                    heap_a.assign(static_cast<std::size_t>(max_sz), Complex{});
                    heap_b.assign(static_cast<std::size_t>(max_sz), Complex{});
                    pa = heap_a.data();
                    pb = heap_b.data();
                }

                for (int a = 0; a < nqp; ++a) {
                    const Vec3& ra = pos_p[a];
                    const Real wa = aw_p[a];
                    for (int bp = 0; bp < nqv; ++bp) {
                        const Vec3& rb = pos_v[bp];
                        const Real R = std::sqrt(dist_sq(ra, rb) + av2);
                        const Real w_ab = (wa * lw_v[bp] * inv_4pi) / R;
                        const Complex gw = exp_mi(k * R) * w_ab;
                        for (int im = 0; im < np_b; ++im) {
                            const auto imu = static_cast<std::size_t>(im);
                            const int m = inc_p.basis_idx[imu];
                            const int8_t sm = inc_p.sign[imu];
                            const Vec3 fm = b.eval_rwg(g, m, sm, ra);
                            const Real dm =
                                (sm > 0) ? rwg[static_cast<std::size_t>(m)].div_plus
                                         : rwg[static_cast<std::size_t>(m)].div_minus;
                            for (int in = 0; in < nv_b; ++in) {
                                const auto inu = static_cast<std::size_t>(in);
                                const int n = inc_v.basis_idx[inu];
                                const int8_t sn = inc_v.sign[inu];
                                const Vec3 fn = b.eval_seg_basis(g, n, sn, rb);
                                const Real dn = b.seg_basis_div(n, sn);
                                pa[im * nv_b + in] += gw * dot(fm, fn);
                                pb[im * nv_b + in] += gw * (dm * dn);
                            }
                        }
                    }
                }

                for (int im = 0; im < np_b; ++im) {
                    const int m = inc_p.basis_idx[static_cast<std::size_t>(im)];
                    for (int in = 0; in < nv_b; ++in) {
                        const int n = inc_v.basis_idx[static_cast<std::size_t>(in)];
                        scatter_sym(tgt, static_cast<std::size_t>(m),
                                    static_cast<std::size_t>(n),
                                    pa[im * nv_b + in], pb[im * nv_b + in]);
                    }
                }
            }
        }
    }

    // 4. Connected Wire-to-Surface Junction Surface Attachment Rings
    if (b.num_junc() > 0) {
        const std::size_t j_offset = b.num_rwg() + b.num_wire();

        // 4a. Jsurf <-> Tri (RWG)
        if (g.num_tris() > 0 && b.num_rwg() > 0) {
            for (std::size_t j = 0; j < b.num_junc(); ++j) {
                const std::size_t m_junc = j_offset + j;
                const JuncRing& jr = jrings[j];
                const Vec3& vj = b.junc()[j].junc_pos;

                #pragma omp parallel for schedule(dynamic, 4)
                for (std::size_t q = 0; q < g.num_tris(); ++q) {
                    const ElemIncidence& inc_q = b.tri_inc()[q];
                    if (inc_q.empty()) continue;
                    const Real d = dist(vj, g.tri_centroids()[q]);
                    const bool near =
                        (d < (cfg.near_ratio + EM_R(1.5)) * g.tri_h()[q]);
                    const TriTier& tq = tri_tiers[near ? 0u : 2u];
                    const int nq = tq.n_pts;
                    const Vec3* pos_q =
                        tq.pos.data() + q * static_cast<std::size_t>(nq);
                    const Real* aw_q =
                        tq.aw.data() + q * static_cast<std::size_t>(nq);

                    const int nq_b = inc_q.count();
                    std::array<Complex, 8> loc_a{};
                    std::array<Complex, 8> loc_b{};
                    std::vector<Complex> heap_a;
                    std::vector<Complex> heap_b;
                    Complex* pa = loc_a.data();
                    Complex* pb = loc_b.data();
                    if (nq_b > 8) {
                        heap_a.assign(static_cast<std::size_t>(nq_b), Complex{});
                        heap_b.assign(static_cast<std::size_t>(nq_b), Complex{});
                        pa = heap_a.data();
                        pb = heap_b.data();
                    }

                    if (near) {
                        const Vec3& qv0 = verts[static_cast<std::size_t>(tris[q][0])];
                        const Vec3& qv1 = verts[static_cast<std::size_t>(tris[q][1])];
                        const Vec3& qv2 = verts[static_cast<std::size_t>(tris[q][2])];
                        const Vec3& qn = g.tri_normals()[q];
                        for (int a = 0; a < jr.n_pts; ++a) {
                            const auto au = static_cast<std::size_t>(a);
                            const Vec3& ra = jr.pos[au];
                            const Vec3& fja = jr.f_dS[au];
                            const Real dja = jr.div_dS[au];

                            Real Ib = EM_R(0.0);
                            Vec3 Ia{};
                            wilton_tri_integrals(ra, qv0, qv1, qv2, qn, &Ib, &Ia);
                            Ib *= inv_4pi;
                            Ia *= inv_4pi;
                            for (int in = 0; in < nq_b; ++in) {
                                const auto inu = static_cast<std::size_t>(in);
                                const int n = inc_q.basis_idx[inu];
                                const int8_t sn = inc_q.sign[inu];
                                const RwgBasis& rn = rwg[static_cast<std::size_t>(n)];
                                const Vec3& vf = verts[static_cast<std::size_t>(
                                    (sn > 0) ? rn.v_free_plus : rn.v_free_minus)];
                                const Real cn =
                                    (sn > 0) ? rn.coeff_plus : -rn.coeff_minus;
                                const Real dn =
                                    (sn > 0) ? rn.div_plus : rn.div_minus;
                                const Vec3 Ivec = (Ia + (ra - vf) * Ib) * cn;
                                pa[in] += Complex{dot(fja, Ivec), EM_R(0.0)};
                                pb[in] += Complex{dja * dn * Ib, EM_R(0.0)};
                            }
                            for (int bp = 0; bp < nq; ++bp) {
                                const Vec3& rb = pos_q[bp];
                                const Real R = dist(ra, rb);
                                const Complex gw =
                                    green_smooth(R, k) * (aw_q[bp] * inv_4pi);
                                for (int in = 0; in < nq_b; ++in) {
                                    const auto inu = static_cast<std::size_t>(in);
                                    const int n = inc_q.basis_idx[inu];
                                    const int8_t sn = inc_q.sign[inu];
                                    const Vec3 fn = b.eval_rwg(g, n, sn, rb);
                                    const Real dn =
                                        (sn > 0)
                                            ? rwg[static_cast<std::size_t>(n)].div_plus
                                            : rwg[static_cast<std::size_t>(n)].div_minus;
                                    pa[in] += gw * dot(fja, fn);
                                    pb[in] += gw * (dja * dn);
                                }
                            }
                        }
                    } else {
                        for (int a = 0; a < jr.n_pts; ++a) {
                            const auto au = static_cast<std::size_t>(a);
                            const Vec3& ra = jr.pos[au];
                            const Vec3& fja = jr.f_dS[au];
                            const Real dja = jr.div_dS[au];
                            for (int bp = 0; bp < nq; ++bp) {
                                const Vec3& rb = pos_q[bp];
                                const Real R = dist(ra, rb);
                                const Complex gw =
                                    exp_mi(k * R) * ((aw_q[bp] * inv_4pi) / R);
                                for (int in = 0; in < nq_b; ++in) {
                                    const auto inu = static_cast<std::size_t>(in);
                                    const int n = inc_q.basis_idx[inu];
                                    const int8_t sn = inc_q.sign[inu];
                                    const Vec3 fn = b.eval_rwg(g, n, sn, rb);
                                    const Real dn =
                                        (sn > 0)
                                            ? rwg[static_cast<std::size_t>(n)].div_plus
                                            : rwg[static_cast<std::size_t>(n)].div_minus;
                                    pa[in] += gw * dot(fja, fn);
                                    pb[in] += gw * (dja * dn);
                                }
                            }
                        }
                    }

                    for (int in = 0; in < nq_b; ++in) {
                        scatter_sym(
                            tgt, m_junc,
                            static_cast<std::size_t>(
                                inc_q.basis_idx[static_cast<std::size_t>(in)]),
                            pa[in], pb[in]);
                    }
                }
            }
        }

        // 4b. Jsurf <-> Seg
        for (std::size_t j = 0; j < b.num_junc(); ++j) {
            const std::size_t m_junc = j_offset + j;
            const JuncRing& jr = jrings[j];
            const Vec3& vj = b.junc()[j].junc_pos;

            for (std::size_t v = 0; v < g.num_segs(); ++v) {
                const ElemIncidence& inc_v = b.seg_inc()[v];
                if (inc_v.empty()) continue;
                const Real d = dist(vj, segs[v].midpoint);
                const bool near =
                    (d < (cfg.near_ratio + EM_R(1.5)) * segs[v].length) ||
                    (static_cast<int>(v) == b.junc()[j].seg_idx);
                const SegTier& st = seg_tiers[near ? 0u : 1u];
                const int nq = st.n_pts;
                const Vec3* pos_v = st.pos.data() + v * static_cast<std::size_t>(nq);
                const Real* lw_v = st.lw.data() + v * static_cast<std::size_t>(nq);
                const Real av2 = segs[v].radius * segs[v].radius;

                const int nv_b = inc_v.count();
                std::vector<Complex> pa(static_cast<std::size_t>(nv_b), Complex{});
                std::vector<Complex> pb(static_cast<std::size_t>(nv_b), Complex{});

                for (int a = 0; a < jr.n_pts; ++a) {
                    const auto au = static_cast<std::size_t>(a);
                    const Vec3& ra = jr.pos[au];
                    const Vec3& fja = jr.f_dS[au];
                    const Real dja = jr.div_dS[au];
                    for (int bp = 0; bp < nq; ++bp) {
                        const Vec3& rb = pos_v[bp];
                        const Real R = std::sqrt(dist_sq(ra, rb) + av2);
                        const Complex gw =
                            exp_mi(k * R) * ((lw_v[bp] * inv_4pi) / R);
                        for (int in = 0; in < nv_b; ++in) {
                            const auto inu = static_cast<std::size_t>(in);
                            const int n = inc_v.basis_idx[inu];
                            const int8_t sn = inc_v.sign[inu];
                            const Vec3 fn = b.eval_seg_basis(g, n, sn, rb);
                            const Real dn = b.seg_basis_div(n, sn);
                            pa[inu] += gw * dot(fja, fn);
                            pb[inu] += gw * (dja * dn);
                        }
                    }
                }
                for (int in = 0; in < nv_b; ++in) {
                    const auto inu = static_cast<std::size_t>(in);
                    const std::size_t n = static_cast<std::size_t>(inc_v.basis_idx[inu]);
                    if (n == m_junc) {
                        scatter_pair_both(tgt, m_junc, m_junc, pa[inu], pb[inu]);
                    } else {
                        scatter_sym(tgt, m_junc, n, pa[inu], pb[inu]);
                    }
                }
            }
        }

        // 4c. Jsurf <-> Jsurf
        const LineQuadrature jgl = LineQuadrature::create(
            cfg.quad_junc_duffy > 0 ? cfg.quad_junc_duffy : 8);
        const int gln = jgl.num_points();

        for (std::size_t j1 = 0; j1 < b.num_junc(); ++j1) {
            const JuncRing& r1 = jrings[j1];
            const JunctionBasis& jb1 = b.junc()[j1];
            const Real a1 = jb1.wire_radius;

            {
                const Real reg2 = a1 * a1;
                const Vec3& vj = jb1.junc_pos;
                Complex sum_a{EM_R(0.0), EM_R(0.0)};
                Complex sum_b{EM_R(0.0), EM_R(0.0)};

                for (int a = 0; a < r1.n_pts; ++a) {
                    const auto au = static_cast<std::size_t>(a);
                    const int k1 = a / (gln * gln);
                    const int rem = a % (gln * gln);
                    const int it1 = rem / gln;
                    const Real t1 = jgl.x()[static_cast<std::size_t>(it1)];
                    const Vec3& ra = r1.pos[au];
                    const Vec3& fa = r1.f_dS[au];
                    const Real da = r1.div_dS[au];

                    for (int k2 = 0; k2 < static_cast<int>(jb1.tris.size()); ++k2) {
                        const JuncTri& jt2 = jb1.tris[static_cast<std::size_t>(k2)];
                        const Vec3 d1b =
                            verts[static_cast<std::size_t>(jt2.v_opp[0])] - vj;
                        const Vec3 d2b =
                            verts[static_cast<std::size_t>(jt2.v_opp[1])] - vj;
                        const Real cv2 = EM_R(-2.0) * jt2.area / jb1.theta_sum;
                        const Real cd2 = EM_R(4.0) * jt2.area / jb1.theta_sum;
                        if (k1 == k2) {
                            for (int q = 0; q < gln; ++q) {
                                const auto qu = static_cast<std::size_t>(q);
                                const Real v = jgl.x()[qu];
                                const Real dv = EM_R(2.0) * v * jgl.w()[qu];
                                junc_eval_ray_t2(
                                    ra, fa, da, vj, d1b, d2b, cv2, cd2, a1,
                                    inv_4pi, t1 * (EM_R(1.0) - v * v), t1 * dv,
                                    sum_a, sum_b);
                                junc_eval_ray_t2(
                                    ra, fa, da, vj, d1b, d2b, cv2, cd2, a1,
                                    inv_4pi, t1 + (EM_R(1.0) - t1) * v * v,
                                    (EM_R(1.0) - t1) * dv, sum_a, sum_b);
                            }
                        } else {
                            for (int it2 = 0; it2 < gln; ++it2) {
                                const auto it2u = static_cast<std::size_t>(it2);
                                junc_eval_ray_t2(
                                    ra, fa, da, vj, d1b, d2b, cv2, cd2, a1,
                                    inv_4pi, jgl.x()[it2u], jgl.w()[it2u], sum_a,
                                    sum_b);
                            }
                        }
                    }

                    for (int bp = 0; bp < r1.n_pts; ++bp) {
                        const auto bpu = static_cast<std::size_t>(bp);
                        const Real R = std::sqrt(dist_sq(ra, r1.pos[bpu]) + reg2);
                        const Complex gv = green_smooth(R, k) * inv_4pi;
                        sum_a += gv * dot(fa, r1.f_dS[bpu]);
                        sum_b += gv * (da * r1.div_dS[bpu]);
                    }
                }
                scatter_sym(tgt, j_offset + j1, j_offset + j1, sum_a, sum_b);
            }

            for (std::size_t j2 = j1 + 1; j2 < b.num_junc(); ++j2) {
                const JuncRing& r2 = jrings[j2];
                const Real a2 = b.junc()[j2].wire_radius;
                const Real reg2 = EM_R(0.5) * (a1 * a1 + a2 * a2);
                Complex sum_a{EM_R(0.0), EM_R(0.0)};
                Complex sum_b{EM_R(0.0), EM_R(0.0)};
                for (int a = 0; a < r1.n_pts; ++a) {
                    const auto au = static_cast<std::size_t>(a);
                    const Vec3& ra = r1.pos[au];
                    const Vec3& fa = r1.f_dS[au];
                    const Real da = r1.div_dS[au];
                    for (int bp = 0; bp < r2.n_pts; ++bp) {
                        const auto bpu = static_cast<std::size_t>(bp);
                        const Real R = std::sqrt(dist_sq(ra, r2.pos[bpu]) + reg2);
                        const Complex gv = exp_mi(k * R) * (inv_4pi / R);
                        sum_a += gv * dot(fa, r2.f_dS[bpu]);
                        sum_b += gv * (da * r2.div_dS[bpu]);
                    }
                }
                scatter_sym(tgt, j_offset + j1, j_offset + j2, sum_a, sum_b);
            }
        }
    }

#ifdef EM_ENABLE_CUDA
    if (tgt.thr_trips != nullptr) {
        for (const auto& tv : thr_trips) {
            if (!tv.empty()) {
                if (!gpu_asm->add_triplets(d_Z_ext, tv.data(), tv.size())) {
                    throw std::runtime_error(
                        "CUDA triplet scatter onto device Z failed");
                }
            }
        }
    }
#endif

    // 5. Assemble excitation RHS V(omega)
    const Complex spec = src.spectrum(freq_hz);
    if (src.type == SourceType::WireVoltage) {
        if (src.port_basis_idx < static_cast<int>(b.num_rwg()) ||
            static_cast<std::size_t>(src.port_basis_idx) >= N) {
            throw std::invalid_argument(
                "WireVoltage source requires valid wire/junction port_basis_idx");
        }
        V_out[static_cast<std::size_t>(src.port_basis_idx)] =
            spec * src.port_weight;
    } else {
        if (g.num_tris() > 0 && b.num_rwg() > 0) {
            const TriTier& tt = tri_tiers[1];
            const int nq = tt.n_pts;
            #pragma omp parallel for schedule(static)
            for (std::size_t t = 0; t < g.num_tris(); ++t) {
                const ElemIncidence& inc = b.tri_inc()[t];
                if (inc.empty()) continue;
                const Vec3* pos_t = tt.pos.data() + t * static_cast<std::size_t>(nq);
                const Real* aw_t = tt.aw.data() + t * static_cast<std::size_t>(nq);
                for (int q = 0; q < nq; ++q) {
                    const Real ph = k * dot(pos_t[q] - src.r_ref, src.k_hat);
                    const Complex ef = (spec * exp_mi(ph)) * aw_t[q];
                    for (int im = 0; im < inc.count(); ++im) {
                        const auto imu = static_cast<std::size_t>(im);
                        const int m = inc.basis_idx[imu];
                        const Vec3 fm = b.eval_rwg(g, m, inc.sign[imu], pos_t[q]);
                        const Real dp = dot(fm, src.E0);
                        atomic_add_complex(&V_out[static_cast<std::size_t>(m)],
                                           ef * dp);
                    }
                }
            }
        }
        if (g.num_segs() > 0 && (b.num_wire() > 0 || b.num_junc() > 0)) {
            const SegTier& st = seg_tiers[0];
            const int nq = st.n_pts;
            #pragma omp parallel for schedule(static)
            for (std::size_t s_idx = 0; s_idx < g.num_segs(); ++s_idx) {
                const ElemIncidence& inc = b.seg_inc()[s_idx];
                if (inc.empty()) continue;
                const Vec3* pos_s =
                    st.pos.data() + s_idx * static_cast<std::size_t>(nq);
                const Real* lw_s =
                    st.lw.data() + s_idx * static_cast<std::size_t>(nq);
                for (int q = 0; q < nq; ++q) {
                    const Real ph = k * dot(pos_s[q] - src.r_ref, src.k_hat);
                    const Complex ef = (spec * exp_mi(ph)) * lw_s[q];
                    for (int im = 0; im < inc.count(); ++im) {
                        const auto imu = static_cast<std::size_t>(im);
                        const int m = inc.basis_idx[imu];
                        const Vec3 fm =
                            b.eval_seg_basis(g, m, inc.sign[imu], pos_s[q]);
                        const Real dp = dot(fm, src.E0);
                        atomic_add_complex(&V_out[static_cast<std::size_t>(m)],
                                           ef * dp);
                    }
                }
            }
        }
        if (b.num_junc() > 0) {
            const std::size_t j_offset = b.num_rwg() + b.num_wire();
            for (std::size_t j = 0; j < b.num_junc(); ++j) {
                const JuncRing& jr = jrings[j];
                Complex acc{EM_R(0.0), EM_R(0.0)};
                for (int a = 0; a < jr.n_pts; ++a) {
                    const auto au = static_cast<std::size_t>(a);
                    const Real ph = k * dot(jr.pos[au] - src.r_ref, src.k_hat);
                    const Complex ef = spec * exp_mi(ph);
                    acc += ef * dot(jr.f_dS[au], src.E0);
                }
                V_out[j_offset + j] += acc;
            }
        }
    }
}

// ---------------- Single-Node Complex LU Solvers ----------------

// Column-major in-place complex LU with partial pivoting: A[col * n + row]
void cpu_cplx_lu_solve(std::size_t n, Complex* A, Complex* b) {
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        Real maxv = abs_sq(A[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const Real v = abs_sq(A[k * n + i]);
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > EM_R(0.0))) {
            throw std::runtime_error("CPU complex LU encountered singular matrix");
        }
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(A[j * n + k], A[j * n + p]);
            }
            std::swap(b[k], b[p]);
        }
        const Complex diag = A[k * n + k];
        for (std::size_t i = k + 1; i < n; ++i) {
            A[k * n + i] = cplx_div_smith(A[k * n + i], diag);
        }
        #pragma omp parallel for schedule(static) if (n - k > 64)
        for (std::size_t j = k + 1; j < n; ++j) {
            const Complex akj = A[j * n + k];
            Complex* col_j = A + j * n;
            const Complex* col_k = A + k * n;
            for (std::size_t i = k + 1; i < n; ++i) {
                col_j[i] -= col_k[i] * akj;
            }
        }
    }

    // Forward substitution L * y = P * b
    for (std::size_t k = 0; k < n; ++k) {
        const Complex bk = b[k];
        const Complex* col_k = A + k * n;
        for (std::size_t i = k + 1; i < n; ++i) {
            b[i] -= col_k[i] * bk;
        }
    }

    // Back substitution U * x = y
    for (std::size_t k = n; k-- > 0;) {
        const Complex xk = cplx_div_smith(b[k], A[k * n + k]);
        b[k] = xk;
        const Complex* col_k = A + k * n;
        for (std::size_t i = 0; i < k; ++i) {
            b[i] -= col_k[i] * xk;
        }
    }
}

void local_cplx_solve(SolverBackend backend, std::size_t n, Complex* A,
                      Complex* b, std::string& used_name) {
#ifdef EM_FD_ENABLE_LAPACK
    if (backend != SolverBackend::Cpu) {
        const int ni = static_cast<int>(n);
        const int nrhs = 1;
        int info = 0;
        std::vector<int> ipiv(n);
        const char trans = 'N';
        FD_LAPACK_GETRF(&ni, &ni, A, &ni, ipiv.data(), &info);
        if (info == 0) {
            FD_LAPACK_GETRS(&trans, &ni, &nrhs, A, &ni, ipiv.data(), b, &ni,
                            &info);
        }
        if (info != 0) {
            throw std::runtime_error("LAPACK complex LU failed (info=" +
                                     std::to_string(info) + ")");
        }
        used_name = "lapack";
        return;
    }
#else
    if (backend == SolverBackend::Lapack) {
        throw std::runtime_error(
            "LAPACK backend requested, but binary was built without LAPACK");
    }
#endif
    used_name = "cpu";
    cpu_cplx_lu_solve(n, A, b);
}

}  // namespace

Complex FdSource::spectrum(double freq_hz) const noexcept {
    if (wave_type == WaveType::Unit) {
        return Complex{amplitude, EM_R(0.0)};
    }
    const double w = 2.0 * 3.14159265358979323846 * freq_hz;
    const double sig = static_cast<double>(sigma);
    const double t0_d = static_cast<double>(t0);
    const double ws = w * sig;
    const double mag = static_cast<double>(amplitude) * sig *
                       std::sqrt(2.0 * 3.14159265358979323846) *
                       std::exp(-0.5 * ws * ws);
    const double ph = w * t0_d;
    return Complex{static_cast<Real>(mag * std::cos(ph)),
                   static_cast<Real>(-mag * std::sin(ph))};
}

FdSolution FdEfieSolver::solve_sweep(const ConductorMesh& g,
                                     const BasisSpace& b,
                                     const FdSource& src,
                                     const FdSolverConfig& cfg) {
    if (cfg.freqs_hz.empty()) {
        throw std::invalid_argument("FdEfieSolver::solve_sweep: empty frequency grid");
    }
    const std::size_t N = b.num_total();
    const std::size_t nf = cfg.freqs_hz.size();
    if (N == 0) {
        throw std::invalid_argument("FdEfieSolver::solve_sweep: 0 basis functions");
    }

#ifdef _OPENMP
    if (cfg.num_threads > 0) {
        omp_set_num_threads(cfg.num_threads);
    }
#endif

    int mpi_rank = 0;
    int mpi_size = 1;
    bool use_dist = false;
#ifdef EM_ENABLE_MPI
    DistributedCudaSolver::get_rank_size(mpi_rank, mpi_size);
    if (cfg.backend == SolverBackend::Auto ||
        cfg.backend == SolverBackend::Cuda) {
        use_dist = true;
    }
    DistLayout dist_lay{};
    std::unique_ptr<DistributedCudaSolver> dist_solver;
#endif

    // Precompute 3-tier quadrature geometry once across all frequencies
    const std::array<TriTier, 3> tri_tiers{
        build_tri_tier(g, cfg.quad_tri_near),
        build_tri_tier(g, cfg.quad_tri_mid),
        build_tri_tier(g, cfg.quad_tri_far),
    };
    const std::array<SegTier, 2> seg_tiers{
        build_seg_tier(g, cfg.quad_wire_near),
        build_seg_tier(g, cfg.quad_wire_far),
    };
    const std::vector<JuncRing> jrings =
        build_junc_rings(g, b, cfg.quad_junc_duffy);

    FdSolution sol;
    sol.num_basis = N;
    sol.num_freqs = nf;
    sol.freqs_hz = cfg.freqs_hz;
    sol.I_sol.assign(nf * N, Complex{EM_R(0.0), EM_R(0.0)});
    sol.precision_used = kPrecisionName;

    std::vector<Complex> V_buf(N);
    std::vector<Complex> Z_buf;
    std::vector<uint8_t> tri_r_act;
    std::vector<uint8_t> tri_c_act;

    MatTarget tgt{};
    tgt.N = N;

    const double t_start_all = wall_time();

#ifdef EM_ENABLE_CUDA
    std::unique_ptr<CudaLinearSolver> cuda_solver;
    std::unique_ptr<CudaRwgAssembler> gpu_asm;
#else
    void* gpu_asm_null = nullptr;
    if (cfg.backend == SolverBackend::Cuda) {
        throw std::runtime_error(
            "CUDA backend requested, but binary was built without USE_CUDA=1");
    }
#endif

    if (use_dist) {
#ifdef EM_ENABLE_MPI
        dist_lay = DistributedCudaSolver::choose_layout(N, mpi_rank, mpi_size);
        dist_solver = DistributedCudaSolver::create(dist_lay, cfg.verbose);
        if (!dist_solver) {
            throw std::runtime_error("Failed to initialize DistributedCudaSolver");
        }
        if (g.num_tris() > 0) {
            tri_r_act.assign(g.num_tris(), 0u);
            tri_c_act.assign(g.num_tris(), 0u);
            for (std::size_t p = 0; p < g.num_tris(); ++p) {
                const ElemIncidence& inc_p = b.tri_inc()[p];
                for (int im = 0; im < inc_p.count(); ++im) {
                    const std::size_t m = static_cast<std::size_t>(
                        inc_p.basis_idx[static_cast<std::size_t>(im)]);
                    if (((m / dist_lay.mb) %
                         static_cast<std::size_t>(dist_lay.nprow)) ==
                        static_cast<std::size_t>(dist_lay.myrow)) {
                        tri_r_act[p] = 1u;
                    }
                    if (((m / dist_lay.nb) %
                         static_cast<std::size_t>(dist_lay.npcol)) ==
                        static_cast<std::size_t>(dist_lay.mycol)) {
                        tri_c_act[p] = 1u;
                    }
                }
            }
        }
        tgt.distributed = true;
        tgt.mb = dist_lay.mb;
        tgt.nb = dist_lay.nb;
        tgt.nprow = static_cast<std::size_t>(dist_lay.nprow);
        tgt.npcol = static_cast<std::size_t>(dist_lay.npcol);
        tgt.myrow = static_cast<std::size_t>(dist_lay.myrow);
        tgt.mycol = static_cast<std::size_t>(dist_lay.mycol);
        tgt.lld = dist_lay.lld;
        tgt.loc_n = dist_lay.loc_n;
#endif
    } else {
        tgt.distributed = false;
#ifdef EM_ENABLE_CUDA
        if (cfg.backend == SolverBackend::Auto ||
            cfg.backend == SolverBackend::Cuda) {
            cuda_solver = CudaLinearSolver::create(N, cfg.verbose);
            if (cfg.backend == SolverBackend::Cuda && !cuda_solver) {
                throw std::runtime_error(
                    "CUDA single-GPU solver requested but unavailable or OOM");
            }
        }
#endif
    }

#ifdef EM_ENABLE_CUDA
    if (g.num_tris() > 0 && b.num_rwg() > 0 &&
        (cfg.backend == SolverBackend::Auto ||
         cfg.backend == SolverBackend::Cuda)) {
        TriTierView tdesc[3];
        for (int t = 0; t < 3; ++t) {
            const auto tu = static_cast<std::size_t>(t);
            tdesc[t].n_pts = tri_tiers[tu].n_pts;
            tdesc[t].pos = tri_tiers[tu].pos.data();
            tdesc[t].aw = tri_tiers[tu].aw.data();
        }
        gpu_asm = CudaRwgAssembler::create(g, b, tdesc, cfg.near_ratio,
                                           cfg.mid_ratio);
#ifdef EM_ENABLE_MPI
        if (use_dist) {
            const int local_ok = gpu_asm ? 1 : 0;
            int all_ok = 0;
            if (!DistributedCudaSolver::allreduce_min_int(local_ok, all_ok) ||
                !all_ok) {
                gpu_asm.reset();
            }
        }
#endif
        if (gpu_asm && cfg.verbose && mpi_rank == 0) {
            const bool direct_vram = use_dist || (cuda_solver != nullptr);
            std::printf("[em-fd] GPU RWG matrix filling enabled (direct_vram=%s)\n",
                        direct_vram ? "yes" : "strip");
            std::fflush(stdout);
        }
    }
#endif

    // Only allocate host Z_buf if matrix will not live directly in GPU VRAM
    bool need_host_z = true;
#ifdef EM_ENABLE_CUDA
    if (gpu_asm != nullptr) {
        if (use_dist) {
            need_host_z = false;
        } else if (cuda_solver != nullptr) {
            need_host_z = false;
        }
    }
#endif
    if (need_host_z) {
        const std::size_t alloc_elems =
            use_dist ? std::max<std::size_t>(tgt.lld * tgt.loc_n, 1u) : (N * N);
        Z_buf.resize(alloc_elems);
        tgt.Z = Z_buf.data();
    }

    std::string used_backend = "none";
    double t_asm_total = 0.0;
    double t_slv_total = 0.0;

    for (std::size_t fi = 0; fi < nf; ++fi) {
        const double f = sol.freqs_hz[fi];
        if (!(f > 0.0)) {
            throw std::invalid_argument("Frequency must be strictly positive");
        }
        const Real omega = EM_R(2.0) * kPi * static_cast<Real>(f);
        tgt.c_a = Complex{EM_R(0.0), omega * kMu0};
        tgt.c_b = Complex{EM_R(0.0), -EM_R(1.0) / (omega * kEps0)};

#ifdef EM_ENABLE_MPI
        if (use_dist) DistributedCudaSolver::barrier();
#endif
        const double ta0 = wall_time();
        Complex* d_z_ext = nullptr;
#ifdef EM_ENABLE_CUDA
        if (gpu_asm != nullptr) {
#ifdef EM_ENABLE_MPI
            if (use_dist && dist_solver) {
                d_z_ext = dist_solver->device_z();
            } else
#endif
            if (!use_dist && cuda_solver) {
                d_z_ext = cuda_solver->device_z();
            }
        }
#endif
        bool z_on_device = false;
        assemble_fd_system(g, b, src, cfg, f, tri_tiers, seg_tiers, jrings,
                           tri_r_act, tri_c_act, tgt, V_buf,
#ifdef EM_ENABLE_CUDA
                           gpu_asm.get(),
#else
                           gpu_asm_null,
#endif
                           d_z_ext, z_on_device);
#ifdef EM_ENABLE_MPI
        if (use_dist) DistributedCudaSolver::barrier();
#endif
        const double dt_asm = wall_time() - ta0;
        t_asm_total += dt_asm;

        Complex* I_fi = sol.I_sol.data() + fi * N;
        const double ts0 = wall_time();
        if (use_dist) {
#ifdef EM_ENABLE_MPI
            used_backend = dist_solver->backend_name();
            const bool ok = z_on_device
                                ? dist_solver->solve_device(V_buf.data(), I_fi)
                                : dist_solver->solve_host(Z_buf.data(),
                                                          V_buf.data(), I_fi);
            if (!ok) {
                throw std::runtime_error("Distributed cuSOLVERMp solve failed");
            }
            DistributedCudaSolver::barrier();
#endif
        } else {
#ifdef EM_ENABLE_CUDA
            if (cuda_solver) {
                used_backend = cuda_solver->backend_name();
                const bool ok =
                    z_on_device
                        ? cuda_solver->solve_device(V_buf.data(), I_fi)
                        : cuda_solver->solve_host(Z_buf.data(), V_buf.data(),
                                                  I_fi);
                if (!ok) {
                    throw std::runtime_error("Single-GPU cusolverDn solve failed");
                }
            } else
#endif
            {
                std::copy(V_buf.begin(), V_buf.end(), I_fi);
                local_cplx_solve(cfg.backend, N, Z_buf.data(), I_fi,
                                 used_backend);
            }
        }
        const double dt_slv = wall_time() - ts0;
        t_slv_total += dt_slv;

        if (cfg.verbose && mpi_rank == 0) {
            double max_i = 0.0;
            for (std::size_t n = 0; n < N; ++n) {
                const double v = static_cast<double>(std::abs(I_fi[n]));
                if (v > max_i) max_i = v;
            }
            std::printf("[em-fd] freq %zu/%zu: f=%.4f MHz | assemble=%.2fs, "
                        "solve=%.2fs, max|I|=%.4e\n",
                        fi + 1, nf, f * 1e-6, dt_asm, dt_slv, max_i);
            std::fflush(stdout);
        }
    }

    sol.backend_used = used_backend;
    sol.time_assemble = t_asm_total;
    sol.time_solve = t_slv_total;
    sol.time_total = wall_time() - t_start_all;

    if (cfg.verbose && mpi_rank == 0) {
        std::printf("[em-fd] DONE: N=%zu (rwg=%zu, wire=%zu, junc=%zu), freqs=%zu, "
                    "precision=%s, backend=%s",
                    N, b.num_rwg(), b.num_wire(), b.num_junc(), nf,
                    sol.precision_used.c_str(), sol.backend_used.c_str());
        if (use_dist) std::printf(" (ranks=%d)", mpi_size);
        std::printf("\n");
        std::printf("[em-fd] total timing (s): assemble=%.3f, solve=%.3f, wall=%.3f\n",
                    sol.time_assemble, sol.time_solve, sol.time_total);
        std::fflush(stdout);
    }

    return sol;
}

}  // namespace fd_em
