#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "hob_em/hob_solver.hpp"
#include "hob_em/hob_assemble_cuda.hpp"
#include "hob_em/hob_dist_solver.hpp"
#include "hob_em/hob_quad.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(EM_ENABLE_LAPACK) || defined(EM_FD_ENABLE_LAPACK)
#define HOB_HAVE_LAPACK 1
extern "C" {
#if EM_USE_FLOAT
void cgetrf_(const int* m, const int* n, hob_em::PodComplex* a, const int* lda,
             int* ipiv, int* info);
void cgetrs_(const char* trans, const int* n, const int* nrhs,
             const hob_em::PodComplex* a, const int* lda, const int* ipiv,
             hob_em::PodComplex* b, const int* ldb, int* info);
void ctrsm_(const char* side, const char* uplo, const char* transa,
            const char* diag, const int* m, const int* n,
            const hob_em::PodComplex* alpha, const hob_em::PodComplex* a,
            const int* lda, hob_em::PodComplex* b, const int* ldb);
void cgemm_(const char* transa, const char* transb, const int* m, const int* n,
            const int* k, const hob_em::PodComplex* alpha,
            const hob_em::PodComplex* a, const int* lda,
            const hob_em::PodComplex* b, const int* ldb,
            const hob_em::PodComplex* beta, hob_em::PodComplex* c,
            const int* ldc);
#define HOB_LAPACK_GETRF cgetrf_
#define HOB_LAPACK_GETRS cgetrs_
#define HOB_BLAS_TRSM    ctrsm_
#define HOB_BLAS_GEMM    cgemm_
#else
void zgetrf_(const int* m, const int* n, hob_em::PodComplex* a, const int* lda,
             int* ipiv, int* info);
void zgetrs_(const char* trans, const int* n, const int* nrhs,
             const hob_em::PodComplex* a, const int* lda, const int* ipiv,
             hob_em::PodComplex* b, const int* ldb, int* info);
void ztrsm_(const char* side, const char* uplo, const char* transa,
            const char* diag, const int* m, const int* n,
            const hob_em::PodComplex* alpha, const hob_em::PodComplex* a,
            const int* lda, hob_em::PodComplex* b, const int* ldb);
void zgemm_(const char* transa, const char* transb, const int* m, const int* n,
            const int* k, const hob_em::PodComplex* alpha,
            const hob_em::PodComplex* a, const int* lda,
            const hob_em::PodComplex* b, const int* ldb,
            const hob_em::PodComplex* beta, hob_em::PodComplex* c,
            const int* ldc);
#define HOB_LAPACK_GETRF zgetrf_
#define HOB_LAPACK_GETRS zgetrs_
#define HOB_BLAS_TRSM    ztrsm_
#define HOB_BLAS_GEMM    zgemm_
#endif
}
#endif

namespace hob_em {

namespace {

double hob_wall_time() noexcept {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
#endif
}

// ---------------- Precomputed Per-Patch Quadrature Tables ----------------

struct TierTable {
    int n1d = 0;
    int m_pts = 0;
    std::size_t num_quads = 0;
    std::vector<Vec3> pos;
    std::vector<std::size_t> dof_off;
    std::vector<Real> Fx;
    std::vector<Real> Fy;
    std::vector<Real> Fz;
    std::vector<Real> Div;
};

TierTable build_tier_table(const QuadMesh& mesh, const HobBasisSpace& basis,
                           int n1d) {
    const GaussLegendre1D gl = GaussLegendre1D::create(n1d);
    const std::size_t nq = mesh.num_quads();
    const int mp = n1d * n1d;

    TierTable out;
    out.n1d = n1d;
    out.m_pts = mp;
    out.num_quads = nq;
    out.dof_off.resize(nq + 1, 0);
    out.pos.resize(nq * static_cast<std::size_t>(mp));

    const auto& patch_dofs = basis.patch_dofs();
    std::size_t tot_mode_pts = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        out.dof_off[q] = tot_mode_pts;
        tot_mode_pts += patch_dofs[q].modes.size() * static_cast<std::size_t>(mp);
    }
    out.dof_off[nq] = tot_mode_pts;

    const std::size_t alloc_pts = (tot_mode_pts > 0) ? tot_mode_pts : 1;
    out.Fx.resize(alloc_pts);
    out.Fy.resize(alloc_pts);
    out.Fz.resize(alloc_pts);
    out.Div.resize(alloc_pts);

    const int max_ord = basis.max_order();
    std::vector<Real> f1d(static_cast<std::size_t>(n1d) *
                          static_cast<std::size_t>(max_ord + 1));
    std::vector<Real> df1d(static_cast<std::size_t>(n1d) *
                           static_cast<std::size_t>(max_ord + 1));
    std::vector<Real> P1d(static_cast<std::size_t>(n1d) *
                          static_cast<std::size_t>(max_ord));

    for (int a = 0; a < n1d; ++a) {
        const std::size_t au = static_cast<std::size_t>(a);
        eval_mod_legendre(max_ord, gl.x[au],
                          f1d.data() + au * static_cast<std::size_t>(max_ord + 1),
                          df1d.data() + au * static_cast<std::size_t>(max_ord + 1));
        eval_legendre_norm(max_ord, gl.x[au],
                           P1d.data() + au * static_cast<std::size_t>(max_ord));
    }

    const auto& quads = mesh.quads();

    #pragma omp parallel for schedule(static)
    for (std::size_t q = 0; q < nq; ++q) {
        const QuadPatch& qp = quads[q];
        const PatchDof& pd = patch_dofs[q];
        const int num_local = static_cast<int>(pd.modes.size());
        Vec3* qpos = out.pos.data() + q * static_cast<std::size_t>(mp);
        const std::size_t base = out.dof_off[q];

        for (int ip = 0; ip < n1d; ++ip) {
            const std::size_t ipu = static_cast<std::size_t>(ip);
            const Real pv = gl.x[ipu];
            const Real wp = gl.w[ipu];
            const Vec3 as_p = qp.as(pv);
            const Real* fp = f1d.data() + ipu * static_cast<std::size_t>(max_ord + 1);
            const Real* dfp = df1d.data() + ipu * static_cast<std::size_t>(max_ord + 1);
            const Real* Pp = P1d.data() + ipu * static_cast<std::size_t>(max_ord);

            for (int is = 0; is < n1d; ++is) {
                const std::size_t isu = static_cast<std::size_t>(is);
                const int pt = ip * n1d + is;
                const Real sv = gl.x[isu];
                const Real w2d = wp * gl.w[isu];
                qpos[pt] = qp.pos(pv, sv);

                const Vec3 ap_s = qp.ap(sv);
                const Real* fs = f1d.data() + isu * static_cast<std::size_t>(max_ord + 1);
                const Real* dfs = df1d.data() + isu * static_cast<std::size_t>(max_ord + 1);
                const Real* Ps = P1d.data() + isu * static_cast<std::size_t>(max_ord);

                for (int m = 0; m < num_local; ++m) {
                    const LocalMode& lm = pd.modes[static_cast<std::size_t>(m)];
                    const Real sgn_w = static_cast<Real>(lm.sign) * w2d;
                    const std::size_t idx =
                        base + static_cast<std::size_t>(m) * static_cast<std::size_t>(mp) +
                        static_cast<std::size_t>(pt);
                    if (lm.dir == 0) {
                        const Real sc = sgn_w * fp[lm.i_long] * Ps[lm.j_trans];
                        out.Fx[idx] = ap_s.x * sc;
                        out.Fy[idx] = ap_s.y * sc;
                        out.Fz[idx] = ap_s.z * sc;
                        out.Div[idx] = sgn_w * dfp[lm.i_long] * Ps[lm.j_trans];
                    } else {
                        const Real sc = sgn_w * Pp[lm.j_trans] * fs[lm.i_long];
                        out.Fx[idx] = as_p.x * sc;
                        out.Fy[idx] = as_p.y * sc;
                        out.Fz[idx] = as_p.z * sc;
                        out.Div[idx] = sgn_w * Pp[lm.j_trans] * dfs[lm.i_long];
                    }
                }
            }
        }
    }

    return out;
}

// ---------------- Complex Matrix Scatter Target ----------------

struct MatTarget {
    Complex* Z = nullptr;
    std::size_t N = 0;
    bool distributed = false;
    bool ooc_mode = false;
    std::size_t col0 = 0;
    std::size_t col1 = 0;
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
    std::vector<std::vector<CudaTriplet>>* thr_trips = nullptr;
#endif
};

inline void target_add(const MatTarget& t, std::size_t m, std::size_t n,
                       Complex dz) {
    std::size_t idx = 0;
    if (t.ooc_mode) {
        if (n < t.col0 || n >= t.col1) return;
        const std::size_t sn = n - t.col0;
        if (!t.distributed) {
            idx = sn * t.N + m;
        } else {
            const std::size_t bc = sn / t.nb;
            if ((bc % t.npcol) != t.mycol) return;
            const std::size_t lc = (bc / t.npcol) * t.nb + (sn % t.nb);
            idx = lc * t.N + m;
        }
    } else if (!t.distributed) {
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
    if (t.thr_trips) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        if (tid < 0 || static_cast<std::size_t>(tid) >= t.thr_trips->size()) {
            tid = 0;
        }
        (*t.thr_trips)[static_cast<std::size_t>(tid)].push_back(
            CudaTriplet{idx, to_pod(dz)});
        return;
    }
#endif
    Real* z_real = as_real_ptr(t.Z);
    #pragma omp atomic
    z_real[2 * idx] += dz.real();
    #pragma omp atomic
    z_real[2 * idx + 1] += dz.imag();
}

inline void scatter_pair_both(const MatTarget& t, std::size_t m, std::size_t n,
                              Complex dz) {
    if (m == n) {
        target_add(t, m, m, dz * EM_R(2.0));
    } else {
        target_add(t, m, n, dz);
        target_add(t, n, m, dz);
    }
}

// ---------------- Self-Patch 4-Subtriangle Duffy Integrator ----------------

void integrate_self_patch(const QuadMesh& mesh, const HobBasisSpace& basis,
                          std::size_t q, Real k, Real inv_4pi,
                          const GaussLegendre1D& gl_obs,
                          const GaussLegendre1D& gl_duf,
                          const MatTarget& tgt) {
    const QuadPatch& qp = mesh.quads()[q];
    const PatchDof& pd = basis.patch_dofs()[q];
    const int K = static_cast<int>(pd.modes.size());
    if (K == 0) return;

    const int max_ord = basis.max_order();
    const int no = gl_obs.n;
    const int nd = gl_duf.n;
    const std::size_t Ku = static_cast<std::size_t>(K);

    std::vector<Complex> acc_A(Ku * Ku, Complex{EM_R(0.0), EM_R(0.0)});
    std::vector<Complex> acc_B(Ku * Ku, Complex{EM_R(0.0), EM_R(0.0)});
    std::vector<Complex> Ix(Ku), Iy(Ku), Iz(Ku), Id(Ku);
    std::vector<Real> obs_fx(Ku), obs_fy(Ku), obs_fz(Ku), obs_dv(Ku);

    Real fp[kHobMaxOrder + 2], dfp[kHobMaxOrder + 2], Pp[kHobMaxOrder + 2];
    Real fs[kHobMaxOrder + 2], dfs[kHobMaxOrder + 2], Ps[kHobMaxOrder + 2];
    Real s_fp[kHobMaxOrder + 2], s_dfp[kHobMaxOrder + 2], s_Pp[kHobMaxOrder + 2];
    Real s_fs[kHobMaxOrder + 2], s_dfs[kHobMaxOrder + 2], s_Ps[kHobMaxOrder + 2];

    for (int ip = 0; ip < no; ++ip) {
        const Real pa = gl_obs.x[static_cast<std::size_t>(ip)];
        const Real wp = gl_obs.w[static_cast<std::size_t>(ip)];
        const Vec3 as_o = qp.as(pa);
        eval_mod_legendre(max_ord, pa, fp, dfp);
        eval_legendre_norm(max_ord, pa, Pp);

        for (int is = 0; is < no; ++is) {
            const Real sa = gl_obs.x[static_cast<std::size_t>(is)];
            const Real w_obs = wp * gl_obs.w[static_cast<std::size_t>(is)];
            const Vec3 ro = qp.pos(pa, sa);
            const Vec3 ap_o = qp.ap(sa);
            eval_mod_legendre(max_ord, sa, fs, dfs);
            eval_legendre_norm(max_ord, sa, Ps);

            for (int m = 0; m < K; ++m) {
                const std::size_t mu = static_cast<std::size_t>(m);
                const LocalMode& lm = pd.modes[mu];
                const Real sgn_w = static_cast<Real>(lm.sign) * w_obs;
                if (lm.dir == 0) {
                    const Real sc = sgn_w * fp[lm.i_long] * Ps[lm.j_trans];
                    obs_fx[mu] = ap_o.x * sc;
                    obs_fy[mu] = ap_o.y * sc;
                    obs_fz[mu] = ap_o.z * sc;
                    obs_dv[mu] = sgn_w * dfp[lm.i_long] * Ps[lm.j_trans];
                } else {
                    const Real sc = sgn_w * Pp[lm.j_trans] * fs[lm.i_long];
                    obs_fx[mu] = as_o.x * sc;
                    obs_fy[mu] = as_o.y * sc;
                    obs_fz[mu] = as_o.z * sc;
                    obs_dv[mu] = sgn_w * Pp[lm.j_trans] * dfs[lm.i_long];
                }
            }

            std::fill(Ix.begin(), Ix.end(), Complex{EM_R(0.0), EM_R(0.0)});
            std::fill(Iy.begin(), Iy.end(), Complex{EM_R(0.0), EM_R(0.0)});
            std::fill(Iz.begin(), Iz.end(), Complex{EM_R(0.0), EM_R(0.0)});
            std::fill(Id.begin(), Id.end(), Complex{EM_R(0.0), EM_R(0.0)});

            const auto areas = DuffyRule::sub_areas(pa, sa);

            for (std::size_t t = 0; t < 4; ++t) {
                const auto& tri = DuffyRule::kSubTriangles[t];
                const Real area2 = EM_R(2.0) * areas[t];
                const Real b_ax = tri.bx - pa;
                const Real b_ay = tri.by - sa;
                const Real c_ax = tri.cx - pa;
                const Real c_ay = tri.cy - sa;

                for (int iv = 0; iv < nd; ++iv) {
                    const Real v =
                        EM_R(0.5) *
                        (EM_R(1.0) + gl_duf.x[static_cast<std::size_t>(iv)]);
                    const Real dv =
                        EM_R(0.5) * gl_duf.w[static_cast<std::size_t>(iv)];
                    const Real rx = (EM_R(1.0) - v) * b_ax + v * c_ax;
                    const Real ry = (EM_R(1.0) - v) * b_ay + v * c_ay;

                    for (int iu = 0; iu < nd; ++iu) {
                        const Real u =
                            EM_R(0.5) *
                            (EM_R(1.0) + gl_duf.x[static_cast<std::size_t>(iu)]);
                        const Real du =
                            EM_R(0.5) * gl_duf.w[static_cast<std::size_t>(iu)];
                        const Real ps = pa + u * rx;
                        const Real ss = sa + u * ry;
                        const Real w_src = area2 * u * du * dv;

                        const Vec3 rs_pt = qp.pos(ps, ss);
                        const Real R = ro.dist(rs_pt);
                        if (!(R > EM_R(0.0))) continue;

                        const Real kr = k * R;
                        const Real mag = (w_src * inv_4pi) / R;
                        const Complex gval{mag * std::cos(kr),
                                           -mag * std::sin(kr)};

                        const Vec3 ap_s = qp.ap(ss);
                        const Vec3 as_s = qp.as(ps);
                        eval_mod_legendre(max_ord, ps, s_fp, s_dfp);
                        eval_legendre_norm(max_ord, ps, s_Pp);
                        eval_mod_legendre(max_ord, ss, s_fs, s_dfs);
                        eval_legendre_norm(max_ord, ss, s_Ps);

                        for (int n = 0; n < K; ++n) {
                            const std::size_t nu = static_cast<std::size_t>(n);
                            const LocalMode& ln = pd.modes[nu];
                            const Real sgn = static_cast<Real>(ln.sign);
                            Real fx, fy, fz, dv_n;
                            if (ln.dir == 0) {
                                const Real sc =
                                    sgn * s_fp[ln.i_long] * s_Ps[ln.j_trans];
                                fx = ap_s.x * sc;
                                fy = ap_s.y * sc;
                                fz = ap_s.z * sc;
                                dv_n =
                                    sgn * s_dfp[ln.i_long] * s_Ps[ln.j_trans];
                            } else {
                                const Real sc =
                                    sgn * s_Pp[ln.j_trans] * s_fs[ln.i_long];
                                fx = as_s.x * sc;
                                fy = as_s.y * sc;
                                fz = as_s.z * sc;
                                dv_n =
                                    sgn * s_Pp[ln.j_trans] * s_dfs[ln.i_long];
                            }
                            Ix[nu] += gval * fx;
                            Iy[nu] += gval * fy;
                            Iz[nu] += gval * fz;
                            Id[nu] += gval * dv_n;
                        }
                    }
                }
            }

            for (int m = 0; m < K; ++m) {
                const std::size_t mu = static_cast<std::size_t>(m);
                const Real fxm = obs_fx[mu];
                const Real fym = obs_fy[mu];
                const Real fzm = obs_fz[mu];
                const Real dvm = obs_dv[mu];
                Complex* row_A = acc_A.data() + mu * Ku;
                Complex* row_B = acc_B.data() + mu * Ku;
                for (int n = 0; n < K; ++n) {
                    const std::size_t nu = static_cast<std::size_t>(n);
                    row_A[nu] += fxm * Ix[nu] + fym * Iy[nu] + fzm * Iz[nu];
                    row_B[nu] += dvm * Id[nu];
                }
            }
        }
    }

    // Symmetrize self block slightly for numerical cleanliness and scatter
    for (int m = 0; m < K; ++m) {
        const std::size_t mu = static_cast<std::size_t>(m);
        const std::size_t gm = static_cast<std::size_t>(pd.modes[mu].global_idx);
        for (int n = m; n < K; ++n) {
            const std::size_t nu = static_cast<std::size_t>(n);
            const std::size_t gn =
                static_cast<std::size_t>(pd.modes[nu].global_idx);
            const Complex da =
                (acc_A[mu * Ku + nu] + acc_A[nu * Ku + mu]) * EM_R(0.5);
            const Complex db =
                (acc_B[mu * Ku + nu] + acc_B[nu * Ku + mu]) * EM_R(0.5);
            const Complex dz = tgt.c_a * da + tgt.c_b * db;
            if (m == n) {
                target_add(tgt, gm, gn, dz);
            } else {
                scatter_pair_both(tgt, gm, gn, dz);
            }
        }
    }
}

// ---------------- Factored Non-Singular Patch-Pair Assembly ----------------

void accumulate_factored(int KP, int KQ, int M,
                         const Real* FP, const Real* FQ,
                         const Real* G_re, const Real* G_im,
                         Real* T_re, Real* T_im,
                         Real* out_re, Real* out_im) noexcept {
    const std::size_t Mu = static_cast<std::size_t>(M);
    const std::size_t KQu = static_cast<std::size_t>(KQ);

    // T[KP x M] = FP[KP x M] * G[M x M]
    for (int m = 0; m < KP; ++m) {
        const Real* fp_m = FP + static_cast<std::size_t>(m) * Mu;
        Real* tr_m = T_re + static_cast<std::size_t>(m) * Mu;
        Real* ti_m = T_im + static_cast<std::size_t>(m) * Mu;
        for (int b = 0; b < M; ++b) {
            tr_m[b] = EM_R(0.0);
            ti_m[b] = EM_R(0.0);
        }
        for (int a = 0; a < M; ++a) {
            const Real fval = fp_m[a];
            const Real* gr_a = G_re + static_cast<std::size_t>(a) * Mu;
            const Real* gi_a = G_im + static_cast<std::size_t>(a) * Mu;
            for (int b = 0; b < M; ++b) {
                tr_m[b] += fval * gr_a[b];
                ti_m[b] += fval * gi_a[b];
            }
        }
    }

    // out[KP x KQ] += T[KP x M] * FQ^T[M x KQ]
    for (int m = 0; m < KP; ++m) {
        const Real* tr_m = T_re + static_cast<std::size_t>(m) * Mu;
        const Real* ti_m = T_im + static_cast<std::size_t>(m) * Mu;
        Real* or_m = out_re + static_cast<std::size_t>(m) * KQu;
        Real* oi_m = out_im + static_cast<std::size_t>(m) * KQu;
        for (int n = 0; n < KQ; ++n) {
            const Real* fq_n = FQ + static_cast<std::size_t>(n) * Mu;
            Real sr = EM_R(0.0);
            Real si = EM_R(0.0);
            for (int b = 0; b < M; ++b) {
                sr += tr_m[b] * fq_n[b];
                si += ti_m[b] * fq_n[b];
            }
            or_m[n] += sr;
            oi_m[n] += si;
        }
    }
}

void assemble_rhs(const QuadMesh& mesh, const HobBasisSpace& basis,
                  const HobSource& src, double freq_hz,
                  const TierTable& vt, Complex* V_out) {
    const std::size_t N = basis.num_total();
    const std::size_t nq = mesh.num_quads();
    std::fill_n(V_out, N, Complex{EM_R(0.0), EM_R(0.0)});

    const Real omega = EM_R(2.0) * kPi * static_cast<Real>(freq_hz);
    const Real k = omega / kC0;
    const Complex spec = src.spectrum(freq_hz);
    const int Mv = vt.m_pts;
    const auto& patch_dofs = basis.patch_dofs();
    Real* v_real = as_real_ptr(V_out);

    #pragma omp parallel for schedule(static)
    for (std::size_t q = 0; q < nq; ++q) {
        const PatchDof& dq = patch_dofs[q];
        const int KQ = static_cast<int>(dq.modes.size());
        if (KQ == 0) continue;
        const Vec3* pos_q = vt.pos.data() + q * static_cast<std::size_t>(Mv);
        const std::size_t off_q = vt.dof_off[q];

        for (int a = 0; a < Mv; ++a) {
            const Real ph = k * dot(pos_q[a] - src.r_ref, src.k_hat);
            const Complex ef = spec * exp_mi(ph);
            for (int m = 0; m < KQ; ++m) {
                const std::size_t idx =
                    off_q + static_cast<std::size_t>(m) * static_cast<std::size_t>(Mv) +
                    static_cast<std::size_t>(a);
                const Real d = vt.Fx[idx] * src.E0.x + vt.Fy[idx] * src.E0.y +
                               vt.Fz[idx] * src.E0.z;
                const std::size_t gm = static_cast<std::size_t>(
                    dq.modes[static_cast<std::size_t>(m)].global_idx);
                #pragma omp atomic
                v_real[2 * gm] += ef.real() * d;
                #pragma omp atomic
                v_real[2 * gm + 1] += ef.imag() * d;
            }
        }
    }
}

void assemble_hob_system(const QuadMesh& mesh, const HobBasisSpace& basis,
                         const HobSource& src, const HobConfig& cfg,
                         double freq_hz, const TierTable tiers[3],
                         const GaussLegendre1D& gl_self_obs,
                         const GaussLegendre1D& gl_self_duf,
                         const std::uint8_t* quad_r_act,
                         const std::uint8_t* quad_c_act,
                         const MatTarget& tgt, Complex* V_out) {
    const std::size_t nq = mesh.num_quads();
    const std::size_t loc_elems =
        (tgt.ooc_mode || tgt.distributed) ? (tgt.lld * tgt.loc_n)
                                          : (tgt.N * tgt.N);
    if (loc_elems > 0) {
        std::fill_n(tgt.Z, loc_elems, Complex{EM_R(0.0), EM_R(0.0)});
    }

    const Real omega = EM_R(2.0) * kPi * static_cast<Real>(freq_hz);
    const Real k = omega / kC0;
    const Real inv_4pi = EM_R(1.0) / (EM_R(4.0) * kPi);
    const bool use_filter = (quad_r_act != nullptr && quad_c_act != nullptr);
    const auto& quads = mesh.quads();
    const auto& patch_dofs = basis.patch_dofs();

    if (loc_elems > 0) {
        int max_K = 0;
        for (std::size_t q = 0; q < nq; ++q) {
            const int kl = static_cast<int>(patch_dofs[q].modes.size());
            if (kl > max_K) max_K = kl;
        }
        int max_M = tiers[0].m_pts;
        if (tiers[1].m_pts > max_M) max_M = tiers[1].m_pts;
        if (tiers[2].m_pts > max_M) max_M = tiers[2].m_pts;

        // 1. Self-patch diagonal blocks via exact 4-subtriangle Duffy quadrature
        #pragma omp parallel for schedule(dynamic, 4)
        for (std::size_t p = 0; p < nq; ++p) {
            if (use_filter && (!quad_r_act[p] || !quad_c_act[p])) continue;
            integrate_self_patch(mesh, basis, p, k, inv_4pi, gl_self_obs,
                                 gl_self_duf, tgt);
        }

        // 2. Off-diagonal patch pairs (p < q) via 3-tier factored matmul
        const std::size_t m2 =
            static_cast<std::size_t>(max_M) * static_cast<std::size_t>(max_M);
        const std::size_t km =
            static_cast<std::size_t>(max_K) * static_cast<std::size_t>(max_M);
        const std::size_t k2 =
            static_cast<std::size_t>(max_K) * static_cast<std::size_t>(max_K);

        #pragma omp parallel
        {
            std::vector<Real> G_re(m2), G_im(m2);
            std::vector<Real> T_re(km), T_im(km);
            std::vector<Real> A_re(k2), A_im(k2), B_re(k2), B_im(k2);

            #pragma omp for schedule(dynamic, 4)
            for (std::size_t p = 0; p < nq; ++p) {
                const PatchDof& dp = patch_dofs[p];
                const int KP = static_cast<int>(dp.modes.size());
                if (KP == 0) continue;
                if (use_filter && !quad_r_act[p] && !quad_c_act[p]) continue;

                const Vec3 cp = quads[p].centroid;
                const Real hp = quads[p].h_max;

                for (std::size_t q = p + 1; q < nq; ++q) {
                    const PatchDof& dq = patch_dofs[q];
                    const int KQ = static_cast<int>(dq.modes.size());
                    if (KQ == 0) continue;

                    if (use_filter) {
                        const bool want_pq = (quad_r_act[p] && quad_c_act[q]);
                        const bool want_qp = (quad_r_act[q] && quad_c_act[p]);
                        if (!want_pq && !want_qp) continue;
                    }

                    int tier = 2;
                    if (basis.quads_touch(p, q)) {
                        tier = 0;
                    } else {
                        const Real d = cp.dist(quads[q].centroid);
                        const Real h = (hp > quads[q].h_max) ? hp : quads[q].h_max;
                        if (d < cfg.near_ratio * h) tier = 1;
                    }

                    const TierTable& tt = tiers[tier];
                    const int M = tt.m_pts;
                    const std::size_t Mu = static_cast<std::size_t>(M);
                    const Vec3* pos_p = tt.pos.data() + p * Mu;
                    const Vec3* pos_q = tt.pos.data() + q * Mu;

                    for (int a = 0; a < M; ++a) {
                        const Vec3 ra = pos_p[a];
                        Real* gr_row = G_re.data() + static_cast<std::size_t>(a) * Mu;
                        Real* gi_row = G_im.data() + static_cast<std::size_t>(a) * Mu;
                        for (int bp = 0; bp < M; ++bp) {
                            const Real R = ra.dist(pos_q[bp]);
                            const Real kr = k * R;
                            const Real invR = inv_4pi / R;
                            gr_row[bp] = invR * std::cos(kr);
                            gi_row[bp] = -invR * std::sin(kr);
                        }
                    }

                    const std::size_t blk_sz =
                        static_cast<std::size_t>(KP) * static_cast<std::size_t>(KQ);
                    std::fill_n(A_re.data(), blk_sz, EM_R(0.0));
                    std::fill_n(A_im.data(), blk_sz, EM_R(0.0));
                    std::fill_n(B_re.data(), blk_sz, EM_R(0.0));
                    std::fill_n(B_im.data(), blk_sz, EM_R(0.0));

                    const std::size_t off_p = tt.dof_off[p];
                    const std::size_t off_q = tt.dof_off[q];

                    accumulate_factored(KP, KQ, M, tt.Fx.data() + off_p,
                                        tt.Fx.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Fy.data() + off_p,
                                        tt.Fy.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Fz.data() + off_p,
                                        tt.Fz.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Div.data() + off_p,
                                        tt.Div.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        B_re.data(), B_im.data());

                    for (int im = 0; im < KP; ++im) {
                        const std::size_t gm = static_cast<std::size_t>(
                            dp.modes[static_cast<std::size_t>(im)].global_idx);
                        for (int in = 0; in < KQ; ++in) {
                            const std::size_t gn = static_cast<std::size_t>(
                                dq.modes[static_cast<std::size_t>(in)].global_idx);
                            const std::size_t kidx =
                                static_cast<std::size_t>(im) *
                                    static_cast<std::size_t>(KQ) +
                                static_cast<std::size_t>(in);
                            const Complex da{A_re[kidx], A_im[kidx]};
                            const Complex db{B_re[kidx], B_im[kidx]};
                            const Complex dz = tgt.c_a * da + tgt.c_b * db;
                            scatter_pair_both(tgt, gm, gn, dz);
                        }
                    }
                }
            }
        }
    }

    if (V_out) {
        assemble_rhs(mesh, basis, src, freq_hz, tiers[1], V_out);
    }
}

#ifdef EM_ENABLE_CUDA
void build_index_maps(const MatTarget& tgt, std::int32_t* row_map,
                      std::int32_t* col_map) {
    const std::size_t N = tgt.N;
    if (tgt.ooc_mode) {
        for (std::size_t m = 0; m < N; ++m) {
            row_map[m] = static_cast<std::int32_t>(m);
        }
        for (std::size_t n = 0; n < N; ++n) {
            if (n < tgt.col0 || n >= tgt.col1) {
                col_map[n] = -1;
            } else {
                const std::size_t sn = n - tgt.col0;
                if (!tgt.distributed) {
                    col_map[n] = static_cast<std::int32_t>(sn);
                } else {
                    const std::size_t bc = sn / tgt.nb;
                    if ((bc % tgt.npcol) != tgt.mycol) {
                        col_map[n] = -1;
                    } else {
                        col_map[n] = static_cast<std::int32_t>(
                            (bc / tgt.npcol) * tgt.nb + (sn % tgt.nb));
                    }
                }
            }
        }
    } else if (!tgt.distributed) {
        for (std::size_t i = 0; i < N; ++i) {
            row_map[i] = static_cast<std::int32_t>(i);
            col_map[i] = static_cast<std::int32_t>(i);
        }
    } else {
        for (std::size_t m = 0; m < N; ++m) {
            const std::size_t br = m / tgt.mb;
            if ((br % tgt.nprow) != tgt.myrow) {
                row_map[m] = -1;
            } else {
                row_map[m] = static_cast<std::int32_t>(
                    (br / tgt.nprow) * tgt.mb + (m % tgt.mb));
            }
        }
        for (std::size_t n = 0; n < N; ++n) {
            const std::size_t bc = n / tgt.nb;
            if ((bc % tgt.npcol) != tgt.mycol) {
                col_map[n] = -1;
            } else {
                col_map[n] = static_cast<std::int32_t>(
                    (bc / tgt.npcol) * tgt.nb + (n % tgt.nb));
            }
        }
    }
}

void assemble_cpu_residual(const QuadMesh& mesh, const HobBasisSpace& basis,
                           const HobConfig& cfg, Real k, Real inv_4pi,
                           const TierTable tiers[3],
                           const GaussLegendre1D& gl_self_obs,
                           const GaussLegendre1D& gl_self_duf,
                           const std::uint8_t* quad_r_act,
                           const std::uint8_t* quad_c_act,
                           const int tier_gpu_ok[2],
                           const MatTarget& tgt) {
    const std::size_t nq = mesh.num_quads();
    const bool use_filter = (quad_r_act != nullptr && quad_c_act != nullptr);
    const auto& quads = mesh.quads();
    const auto& patch_dofs = basis.patch_dofs();
    const auto& touch_row_ptr = basis.touch_row_ptr();
    const auto& touch_col_idx = basis.touch_col_idx();

    int max_K = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        const int kl = static_cast<int>(patch_dofs[q].modes.size());
        if (kl > max_K) max_K = kl;
    }
    int max_M = tiers[0].m_pts;
    if (!tier_gpu_ok[0] && tiers[1].m_pts > max_M) max_M = tiers[1].m_pts;
    if (!tier_gpu_ok[1] && tiers[2].m_pts > max_M) max_M = tiers[2].m_pts;

    // 1. Self-patch diagonal blocks via exact 4-subtriangle Duffy quadrature
    #pragma omp parallel for schedule(dynamic, 4)
    for (std::size_t p = 0; p < nq; ++p) {
        if (use_filter && (!quad_r_act[p] || !quad_c_act[p])) continue;
        integrate_self_patch(mesh, basis, p, k, inv_4pi, gl_self_obs,
                             gl_self_duf, tgt);
    }

    // 2. Touching pairs (tier 0) + any tier not resident on GPU
    const bool need_full_scan = (!tier_gpu_ok[0] || !tier_gpu_ok[1]);
    const std::size_t m2 =
        static_cast<std::size_t>(max_M) * static_cast<std::size_t>(max_M);
    const std::size_t km =
        static_cast<std::size_t>(max_K) * static_cast<std::size_t>(max_M);
    const std::size_t k2 =
        static_cast<std::size_t>(max_K) * static_cast<std::size_t>(max_K);

    #pragma omp parallel
    {
        std::vector<Real> G_re(m2), G_im(m2);
        std::vector<Real> T_re(km), T_im(km);
        std::vector<Real> A_re(k2), A_im(k2), B_re(k2), B_im(k2);

        #pragma omp for schedule(dynamic, 4)
        for (std::size_t p = 0; p < nq; ++p) {
            const PatchDof& dp = patch_dofs[p];
            const int KP = static_cast<int>(dp.modes.size());
            if (KP == 0) continue;
            if (use_filter && !quad_r_act[p] && !quad_c_act[p]) continue;

            if (!need_full_scan) {
                const std::size_t t0 = touch_row_ptr[p];
                const std::size_t t1 = touch_row_ptr[p + 1];
                const TierTable& tt = tiers[0];
                const int M = tt.m_pts;
                const std::size_t Mu = static_cast<std::size_t>(M);
                const Vec3* pos_p = tt.pos.data() + p * Mu;
                const std::size_t off_p = tt.dof_off[p];

                for (std::size_t ti = t0; ti < t1; ++ti) {
                    const std::size_t q =
                        static_cast<std::size_t>(touch_col_idx[ti]);
                    if (q <= p) continue;
                    const PatchDof& dq = patch_dofs[q];
                    const int KQ = static_cast<int>(dq.modes.size());
                    if (KQ == 0) continue;
                    if (use_filter) {
                        const bool want_pq = (quad_r_act[p] && quad_c_act[q]);
                        const bool want_qp = (quad_r_act[q] && quad_c_act[p]);
                        if (!want_pq && !want_qp) continue;
                    }

                    const Vec3* pos_q = tt.pos.data() + q * Mu;
                    for (int a = 0; a < M; ++a) {
                        const Vec3 ra = pos_p[a];
                        Real* gr_row = G_re.data() + static_cast<std::size_t>(a) * Mu;
                        Real* gi_row = G_im.data() + static_cast<std::size_t>(a) * Mu;
                        for (int bp = 0; bp < M; ++bp) {
                            const Real R = ra.dist(pos_q[bp]);
                            const Real kr = k * R;
                            const Real invR = inv_4pi / R;
                            gr_row[bp] = invR * std::cos(kr);
                            gi_row[bp] = -invR * std::sin(kr);
                        }
                    }

                    const std::size_t blk_sz =
                        static_cast<std::size_t>(KP) * static_cast<std::size_t>(KQ);
                    std::fill_n(A_re.data(), blk_sz, EM_R(0.0));
                    std::fill_n(A_im.data(), blk_sz, EM_R(0.0));
                    std::fill_n(B_re.data(), blk_sz, EM_R(0.0));
                    std::fill_n(B_im.data(), blk_sz, EM_R(0.0));

                    const std::size_t off_q = tt.dof_off[q];
                    accumulate_factored(KP, KQ, M, tt.Fx.data() + off_p,
                                        tt.Fx.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Fy.data() + off_p,
                                        tt.Fy.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Fz.data() + off_p,
                                        tt.Fz.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Div.data() + off_p,
                                        tt.Div.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        B_re.data(), B_im.data());

                    for (int im = 0; im < KP; ++im) {
                        const std::size_t gm = static_cast<std::size_t>(
                            dp.modes[static_cast<std::size_t>(im)].global_idx);
                        for (int in = 0; in < KQ; ++in) {
                            const std::size_t gn = static_cast<std::size_t>(
                                dq.modes[static_cast<std::size_t>(in)].global_idx);
                            const std::size_t kidx =
                                static_cast<std::size_t>(im) *
                                    static_cast<std::size_t>(KQ) +
                                static_cast<std::size_t>(in);
                            const Complex da{A_re[kidx], A_im[kidx]};
                            const Complex db{B_re[kidx], B_im[kidx]};
                            const Complex dz = tgt.c_a * da + tgt.c_b * db;
                            scatter_pair_both(tgt, gm, gn, dz);
                        }
                    }
                }
            } else {
                const Vec3 cp = quads[p].centroid;
                const Real hp = quads[p].h_max;
                for (std::size_t q = p + 1; q < nq; ++q) {
                    const PatchDof& dq = patch_dofs[q];
                    const int KQ = static_cast<int>(dq.modes.size());
                    if (KQ == 0) continue;
                    if (use_filter) {
                        const bool want_pq = (quad_r_act[p] && quad_c_act[q]);
                        const bool want_qp = (quad_r_act[q] && quad_c_act[p]);
                        if (!want_pq && !want_qp) continue;
                    }
                    int tier = 2;
                    if (basis.quads_touch(p, q)) {
                        tier = 0;
                    } else {
                        const Real d = cp.dist(quads[q].centroid);
                        const Real h = (hp > quads[q].h_max) ? hp : quads[q].h_max;
                        if (d < cfg.near_ratio * h) tier = 1;
                    }
                    if (tier == 1 && tier_gpu_ok[0]) continue;
                    if (tier == 2 && tier_gpu_ok[1]) continue;

                    const TierTable& tt = tiers[tier];
                    const int M = tt.m_pts;
                    const std::size_t Mu = static_cast<std::size_t>(M);
                    const Vec3* pos_p = tt.pos.data() + p * Mu;
                    const Vec3* pos_q = tt.pos.data() + q * Mu;
                    for (int a = 0; a < M; ++a) {
                        const Vec3 ra = pos_p[a];
                        Real* gr_row = G_re.data() + static_cast<std::size_t>(a) * Mu;
                        Real* gi_row = G_im.data() + static_cast<std::size_t>(a) * Mu;
                        for (int bp = 0; bp < M; ++bp) {
                            const Real R = ra.dist(pos_q[bp]);
                            const Real kr = k * R;
                            const Real invR = inv_4pi / R;
                            gr_row[bp] = invR * std::cos(kr);
                            gi_row[bp] = -invR * std::sin(kr);
                        }
                    }

                    const std::size_t blk_sz =
                        static_cast<std::size_t>(KP) * static_cast<std::size_t>(KQ);
                    std::fill_n(A_re.data(), blk_sz, EM_R(0.0));
                    std::fill_n(A_im.data(), blk_sz, EM_R(0.0));
                    std::fill_n(B_re.data(), blk_sz, EM_R(0.0));
                    std::fill_n(B_im.data(), blk_sz, EM_R(0.0));

                    const std::size_t off_p = tt.dof_off[p];
                    const std::size_t off_q = tt.dof_off[q];
                    accumulate_factored(KP, KQ, M, tt.Fx.data() + off_p,
                                        tt.Fx.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Fy.data() + off_p,
                                        tt.Fy.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Fz.data() + off_p,
                                        tt.Fz.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        A_re.data(), A_im.data());
                    accumulate_factored(KP, KQ, M, tt.Div.data() + off_p,
                                        tt.Div.data() + off_q, G_re.data(),
                                        G_im.data(), T_re.data(), T_im.data(),
                                        B_re.data(), B_im.data());

                    for (int im = 0; im < KP; ++im) {
                        const std::size_t gm = static_cast<std::size_t>(
                            dp.modes[static_cast<std::size_t>(im)].global_idx);
                        for (int in = 0; in < KQ; ++in) {
                            const std::size_t gn = static_cast<std::size_t>(
                                dq.modes[static_cast<std::size_t>(in)].global_idx);
                            const std::size_t kidx =
                                static_cast<std::size_t>(im) *
                                    static_cast<std::size_t>(KQ) +
                                static_cast<std::size_t>(in);
                            const Complex da{A_re[kidx], A_im[kidx]};
                            const Complex db{B_re[kidx], B_im[kidx]};
                            const Complex dz = tgt.c_a * da + tgt.c_b * db;
                            scatter_pair_both(tgt, gm, gn, dz);
                        }
                    }
                }
            }
        }
    }
}

int stream_gpu_pairs(const QuadMesh& mesh, const HobBasisSpace& basis,
                     const HobConfig& cfg,
                     const std::uint8_t* quad_r_act,
                     const std::uint8_t* quad_c_act,
                     CudaHobAssembler& gpu_asm, const int tier_gpu_ok[2]) {
    const std::size_t nq = mesh.num_quads();
    const bool use_filter = (quad_r_act != nullptr && quad_c_act != nullptr);
    constexpr std::size_t kBatchCap = 262144u;
    const Real nr2 = cfg.near_ratio * cfg.near_ratio;
    const auto& quads = mesh.quads();
    const auto& patch_dofs = basis.patch_dofs();
    const auto& touch_row_ptr = basis.touch_row_ptr();
    const auto& touch_col_idx = basis.touch_col_idx();

    std::vector<std::uint32_t> bp[2], bq[2];
    for (int t = 0; t < 2; ++t) {
        if (tier_gpu_ok[t]) {
            bp[t].reserve(kBatchCap);
            bq[t].reserve(kBatchCap);
        }
    }

    int rc = 0;
    for (std::size_t p = 0; p < nq && rc == 0; ++p) {
        if (patch_dofs[p].modes.empty()) continue;
        if (use_filter && !quad_r_act[p] && !quad_c_act[p]) continue;

        const Vec3 cp = quads[p].centroid;
        const Real hp = quads[p].h_max;
        const bool rp = use_filter ? (quad_r_act[p] != 0) : true;
        const bool cp_act = use_filter ? (quad_c_act[p] != 0) : true;
        const std::size_t t0 = touch_row_ptr[p];
        const std::size_t t1 = touch_row_ptr[p + 1];
        std::size_t ti = t0;
        while (ti < t1 && static_cast<std::size_t>(touch_col_idx[ti]) <= p) {
            ++ti;
        }

        for (std::size_t q = p + 1; q < nq; ++q) {
            bool is_touch = false;
            if (ti < t1 && static_cast<std::size_t>(touch_col_idx[ti]) == q) {
                is_touch = true;
                ++ti;
            }
            if (is_touch) continue;
            if (patch_dofs[q].modes.empty()) continue;
            if (use_filter) {
                const bool want_pq = (rp && quad_c_act[q] != 0);
                const bool want_qp = (quad_r_act[q] != 0 && cp_act);
                if (!want_pq && !want_qp) continue;
            }

            const Real dx = cp.x - quads[q].centroid.x;
            const Real dy = cp.y - quads[q].centroid.y;
            const Real dz = cp.z - quads[q].centroid.z;
            const Real d2 = dx * dx + dy * dy + dz * dz;
            const Real h = (hp > quads[q].h_max) ? hp : quads[q].h_max;
            const int gt = (d2 < nr2 * h * h) ? 0 : 1;
            if (!tier_gpu_ok[gt]) continue;

            bp[gt].push_back(static_cast<std::uint32_t>(p));
            bq[gt].push_back(static_cast<std::uint32_t>(q));
            if (bp[gt].size() == kBatchCap) {
                rc = gpu_asm.add_pairs(gt, bp[gt].data(), bq[gt].data(),
                                       bp[gt].size());
                bp[gt].clear();
                bq[gt].clear();
                if (rc != 0) break;
            }
        }
    }

    for (int t = 0; t < 2 && rc == 0; ++t) {
        if (!bp[t].empty()) {
            rc = gpu_asm.add_pairs(t, bp[t].data(), bq[t].data(), bp[t].size());
        }
    }
    return rc;
}

int assemble_hob_system_gpu(const QuadMesh& mesh, const HobBasisSpace& basis,
                            const HobSource& src, const HobConfig& cfg,
                            double freq_hz, const TierTable tiers[3],
                            const GaussLegendre1D& gl_self_obs,
                            const GaussLegendre1D& gl_self_duf,
                            const std::uint8_t* quad_r_act,
                            const std::uint8_t* quad_c_act,
                            const MatTarget& tgt, Complex* V_out,
                            CudaHobAssembler& gpu_asm,
                            const int tier_gpu_ok[2],
                            Complex* d_Z_ext) {
    const std::size_t N = basis.num_total();
    const std::size_t nq = mesh.num_quads();
    const std::size_t lld_eff =
        (tgt.ooc_mode || tgt.distributed) ? tgt.lld : tgt.N;
    const std::size_t loc_n_eff =
        (tgt.ooc_mode || tgt.distributed) ? tgt.loc_n : tgt.N;
    const std::size_t loc_elems = lld_eff * loc_n_eff;

    const Real omega = EM_R(2.0) * kPi * static_cast<Real>(freq_hz);
    const Real k = omega / kC0;
    const Real inv_4pi = EM_R(1.0) / (EM_R(4.0) * kPi);

    int rc = 0;
    if (loc_elems > 0) {
        std::vector<std::int32_t> row_map(N);
        std::vector<std::int32_t> col_map(N);
        build_index_maps(tgt, row_map.data(), col_map.data());

        if (d_Z_ext != nullptr) {
            rc = gpu_asm.begin(d_Z_ext, lld_eff, loc_n_eff, row_map.data(),
                               col_map.data(), k, tgt.c_a, tgt.c_b);
            if (rc == 0) {
                rc = stream_gpu_pairs(mesh, basis, cfg, quad_r_act, quad_c_act,
                                      gpu_asm, tier_gpu_ok);
            }

            int n_thr = 1;
#ifdef _OPENMP
            n_thr = omp_get_max_threads();
            if (n_thr < 1) n_thr = 1;
#endif
            std::vector<std::vector<CudaTriplet>> thr_trips(
                static_cast<std::size_t>(n_thr));
            if (rc == 0) {
                MatTarget cpu_tgt = tgt;
                cpu_tgt.thr_trips = &thr_trips;
                assemble_cpu_residual(mesh, basis, cfg, k, inv_4pi, tiers,
                                      gl_self_obs, gl_self_duf, quad_r_act,
                                      quad_c_act, tier_gpu_ok, cpu_tgt);
                for (int t = 0; t < n_thr && rc == 0; ++t) {
                    const auto& tv = thr_trips[static_cast<std::size_t>(t)];
                    if (!tv.empty()) {
                        rc = gpu_asm.add_triplets(tv.data(), tv.size());
                    }
                }
            }
            if (rc == 0) {
                rc = gpu_asm.finish(nullptr, lld_eff, loc_n_eff);
            }
        } else {
            const std::size_t free_vram = CudaHobAssembler::free_vram_bytes();
            const std::size_t bytes_per_col = lld_eff * sizeof(Complex);
            const std::size_t avail =
                static_cast<std::size_t>(0.55 * static_cast<double>(free_vram));
            std::size_t strip_cols =
                (bytes_per_col > 0) ? (avail / bytes_per_col) : 0;
            if (strip_cols > loc_n_eff) strip_cols = loc_n_eff;

            if (strip_cols == 0) {
                assemble_hob_system(mesh, basis, src, cfg, freq_hz, tiers,
                                    gl_self_obs, gl_self_duf, quad_r_act,
                                    quad_c_act, tgt, V_out);
                return 0;
            }

            std::vector<std::int32_t> strip_col_map(N);
            std::vector<std::uint8_t> strip_c_act(nq);
            std::vector<std::uint8_t> strip_r_own;
            const std::uint8_t* strip_r_ptr = quad_r_act;
            if (!strip_r_ptr) {
                strip_r_own.assign(nq, 1u);
                strip_r_ptr = strip_r_own.data();
            }
            const auto& patch_dofs = basis.patch_dofs();

            for (std::size_t sc0 = 0; sc0 < loc_n_eff && rc == 0;
                 sc0 += strip_cols) {
                const std::size_t sc_w = (sc0 + strip_cols <= loc_n_eff)
                                             ? strip_cols
                                             : (loc_n_eff - sc0);
                const std::size_t sc1 = sc0 + sc_w;
                for (std::size_t n = 0; n < N; ++n) {
                    const std::int32_t lc = col_map[n];
                    if (lc >= 0 && static_cast<std::size_t>(lc) >= sc0 &&
                        static_cast<std::size_t>(lc) < sc1) {
                        strip_col_map[n] = static_cast<std::int32_t>(
                            static_cast<std::size_t>(lc) - sc0);
                    } else {
                        strip_col_map[n] = -1;
                    }
                }
                for (std::size_t q = 0; q < nq; ++q) {
                    std::uint8_t act = 0u;
                    for (const LocalMode& lm : patch_dofs[q].modes) {
                        if (strip_col_map[static_cast<std::size_t>(
                                lm.global_idx)] >= 0) {
                            act = 1u;
                            break;
                        }
                    }
                    strip_c_act[q] = act;
                }

                rc = gpu_asm.begin(nullptr, lld_eff, sc_w, row_map.data(),
                                   strip_col_map.data(), k, tgt.c_a, tgt.c_b);
                if (rc == 0) {
                    rc = stream_gpu_pairs(mesh, basis, cfg, strip_r_ptr,
                                          strip_c_act.data(), gpu_asm,
                                          tier_gpu_ok);
                }
                if (rc == 0) {
                    rc = gpu_asm.finish(tgt.Z + sc0 * lld_eff, lld_eff, sc_w);
                }
            }

            if (rc == 0) {
                assemble_cpu_residual(mesh, basis, cfg, k, inv_4pi, tiers,
                                      gl_self_obs, gl_self_duf, quad_r_act,
                                      quad_c_act, tier_gpu_ok, tgt);
            }
        }
        if (rc != 0) return rc;
    }

    if (V_out) {
        assemble_rhs(mesh, basis, src, freq_hz, tiers[1], V_out);
    }
    return 0;
}
#endif  // EM_ENABLE_CUDA

// ---------------- Single-Node Complex LU Solvers ----------------

int cpu_cplx_lu_solve(std::size_t n, Complex* A, Complex* b) {
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        Real maxv = abs2(A[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const Real v = abs2(A[k * n + i]);
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > EM_R(0.0))) {
            return -6;
        }
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(A[j * n + k], A[j * n + p]);
            }
            std::swap(b[k], b[p]);
        }
        const Complex diag = A[k * n + k];
        for (std::size_t i = k + 1; i < n; ++i) {
            A[k * n + i] /= diag;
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

    for (std::size_t k = 0; k < n; ++k) {
        const Complex bk = b[k];
        const Complex* col_k = A + k * n;
        for (std::size_t i = k + 1; i < n; ++i) {
            b[i] -= col_k[i] * bk;
        }
    }

    for (std::size_t k = n; k-- > 0;) {
        const Complex xk = b[k] / A[k * n + k];
        b[k] = xk;
        const Complex* col_k = A + k * n;
        for (std::size_t i = 0; i < k; ++i) {
            b[i] -= col_k[i] * xk;
        }
    }

    return 0;
}

int local_cplx_solve(HobBackend backend, std::size_t n, Complex* A, Complex* b,
                     const char*& used_name) {
#ifdef HOB_HAVE_LAPACK
    if (backend != HobBackend::Cpu) {
        const int ni = static_cast<int>(n);
        const int nrhs = 1;
        int info = 0;
        std::vector<int> ipiv(n);
        const char trans = 'N';
        HOB_LAPACK_GETRF(&ni, &ni, as_pod_ptr(A), &ni, ipiv.data(), &info);
        if (info == 0) {
            HOB_LAPACK_GETRS(&trans, &ni, &nrhs, as_pod_ptr(A), &ni,
                             ipiv.data(), as_pod_ptr(b), &ni, &info);
        }
        used_name = "lapack";
        return (info == 0) ? 0 : -6;
    }
#else
    (void)backend;
#endif
    used_name = "cpu";
    return cpu_cplx_lu_solve(n, A, b);
}

// ---------------- Out-of-Core Left-Looking Slab LU Engine ----------------

void cpu_cplx_laswp(Complex* A, std::size_t lda, std::size_t ncols,
                    std::size_t col_offset, std::size_t n_pivs,
                    const std::int64_t* ipiv_1based) {
    if (ncols == 0 || n_pivs == 0) return;
    #pragma omp parallel for schedule(static) if (ncols > 16)
    for (std::size_t j = 0; j < ncols; ++j) {
        Complex* col = A + j * lda;
        for (std::size_t c = 0; c < n_pivs; ++c) {
            const std::size_t r1 = col_offset + c;
            const std::size_t r2 =
                col_offset + static_cast<std::size_t>(ipiv_1based[c] - 1);
            if (r1 != r2) {
                std::swap(col[r1], col[r2]);
            }
        }
    }
}

void cpu_cplx_trsm_llnu(std::size_t m, std::size_t n,
                        const Complex* L, std::size_t ldL,
                        Complex* B, std::size_t ldB) {
    if (m == 0 || n == 0) return;
    #pragma omp parallel for schedule(static) if (n > 8)
    for (std::size_t j = 0; j < n; ++j) {
        Complex* bj = B + j * ldB;
        for (std::size_t k = 0; k < m; ++k) {
            const Complex bkj = bj[k];
            const Complex* lk = L + k * ldL;
            for (std::size_t i = k + 1; i < m; ++i) {
                bj[i] -= lk[i] * bkj;
            }
        }
    }
}

void cpu_cplx_gemm_nn_sub(std::size_t m, std::size_t n, std::size_t k,
                          const Complex* A, std::size_t ldA,
                          const Complex* B, std::size_t ldB,
                          Complex* C, std::size_t ldC) {
    if (m == 0 || n == 0 || k == 0) return;
    #pragma omp parallel for schedule(static) if (n > 4)
    for (std::size_t j = 0; j < n; ++j) {
        Complex* cj = C + j * ldC;
        const Complex* bj = B + j * ldB;
        for (std::size_t p = 0; p < k; ++p) {
            const Complex bpj = bj[p];
            const Complex* ap = A + p * ldA;
            for (std::size_t i = 0; i < m; ++i) {
                cj[i] -= ap[i] * bpj;
            }
        }
    }
}

int cpu_cplx_getrf_rect(std::size_t m, std::size_t n, Complex* A,
                        std::size_t lda, std::int64_t* ipiv_1based) {
    if (m < n) return -1;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        Real maxv = abs2(A[k * lda + k]);
        for (std::size_t i = k + 1; i < m; ++i) {
            const Real v = abs2(A[k * lda + i]);
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > EM_R(0.0))) return -6;
        ipiv_1based[k] = static_cast<std::int64_t>(p + 1);
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(A[j * lda + k], A[j * lda + p]);
            }
        }
        const Complex diag = A[k * lda + k];
        Complex* col_k = A + k * lda;
        for (std::size_t i = k + 1; i < m; ++i) {
            col_k[i] /= diag;
        }
        #pragma omp parallel for schedule(static) if (n - k > 32)
        for (std::size_t j = k + 1; j < n; ++j) {
            const Complex akj = A[j * lda + k];
            Complex* col_j = A + j * lda;
            for (std::size_t i = k + 1; i < m; ++i) {
                col_j[i] -= col_k[i] * akj;
            }
        }
    }
    return 0;
}

void local_ooc_update_panel(HobBackend backend, std::size_t N,
                            Complex* h_slab, std::size_t slab_cols,
                            std::size_t g_col0, std::size_t w,
                            const Complex* h_panel) {
    if (slab_cols == 0 || w == 0) return;
    const std::size_t rows = N - g_col0;
    const std::size_t rem_rows = rows - w;
#ifdef HOB_HAVE_LAPACK
    if (backend != HobBackend::Cpu) {
        const char side = 'L', uplo = 'L', trans = 'N', diag = 'U';
        const int wi = static_cast<int>(w);
        const int nci = static_cast<int>(slab_cols);
        const int ldL = static_cast<int>(rows);
        const int ldB = static_cast<int>(N);
        const PodComplex one = pod_make(EM_R(1.0), EM_R(0.0));
        const PodComplex neg_one = pod_make(EM_R(-1.0), EM_R(0.0));
        HOB_BLAS_TRSM(&side, &uplo, &trans, &diag, &wi, &nci, &one,
                      as_pod_ptr(h_panel), &ldL, as_pod_ptr(h_slab + g_col0),
                      &ldB);
        if (rem_rows > 0) {
            const int rmi = static_cast<int>(rem_rows);
            HOB_BLAS_GEMM(&trans, &trans, &rmi, &nci, &wi, &neg_one,
                          as_pod_ptr(h_panel + w), &ldL,
                          as_pod_ptr(h_slab + g_col0), &ldB, &one,
                          as_pod_ptr(h_slab + g_col0 + w), &ldB);
        }
        return;
    }
#else
    (void)backend;
#endif
    cpu_cplx_trsm_llnu(w, slab_cols, h_panel, rows, h_slab + g_col0, N);
    if (rem_rows > 0) {
        cpu_cplx_gemm_nn_sub(rem_rows, slab_cols, w, h_panel + w, rows,
                             h_slab + g_col0, N, h_slab + g_col0 + w, N);
    }
}

int local_ooc_factor_panel(HobBackend backend, std::size_t N,
                           Complex* h_slab, std::size_t col_offset,
                           std::size_t slab_cols, std::int64_t* ipiv_out,
                           const char*& used_name) {
    const std::size_t M_k = N - col_offset;
#ifdef HOB_HAVE_LAPACK
    if (backend != HobBackend::Cpu) {
        const int mi = static_cast<int>(M_k);
        const int ni = static_cast<int>(slab_cols);
        const int lda = static_cast<int>(N);
        int info = 0;
        std::vector<int> ipiv_i(slab_cols);
        HOB_LAPACK_GETRF(&mi, &ni, as_pod_ptr(h_slab + col_offset), &lda,
                         ipiv_i.data(), &info);
        if (info == 0) {
            for (std::size_t c = 0; c < slab_cols; ++c) {
                ipiv_out[c] = static_cast<std::int64_t>(ipiv_i[c]);
            }
        }
        used_name = "lapack+ooc";
        return (info == 0) ? 0 : -6;
    }
#else
    (void)backend;
#endif
    used_name = "cpu+ooc";
    return cpu_cplx_getrf_rect(M_k, slab_cols, h_slab + col_offset, N,
                               ipiv_out);
}

int ooc_mkdir_p(const std::string& path) {
    if (path.empty()) return -1;
    std::string tmp = path;
    while (tmp.size() > 1 && tmp.back() == '/') {
        tmp.pop_back();
    }
    for (std::size_t i = 1; i < tmp.size(); ++i) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp.c_str(), 0755) != 0 && errno != EEXIST) {
                return -3;
            }
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp.c_str(), 0755) != 0 && errno != EEXIST) {
        return -3;
    }
    return 0;
}

std::string ooc_slab_path(const std::string& dir, std::size_t fi,
                          std::size_t slab_idx, int rank) {
    char buf[640];
    std::snprintf(buf, sizeof(buf), "%s/hob_slab_f%zu_s%zu_r%d.bin",
                  dir.c_str(), fi, slab_idx, rank);
    return std::string(buf);
}

int ooc_write_all(FILE* fp, const void* buf, std::size_t nbytes) {
    const auto* p = static_cast<const unsigned char*>(buf);
    constexpr std::size_t kChunk = static_cast<std::size_t>(128) * 1024 * 1024;
    while (nbytes > 0) {
        const std::size_t n = (nbytes > kChunk) ? kChunk : nbytes;
        if (std::fwrite(p, 1, n, fp) != n) return -3;
        p += n;
        nbytes -= n;
    }
    return 0;
}

int ooc_read_all(FILE* fp, void* buf, std::size_t nbytes) {
    auto* p = static_cast<unsigned char*>(buf);
    constexpr std::size_t kChunk = static_cast<std::size_t>(128) * 1024 * 1024;
    while (nbytes > 0) {
        const std::size_t n = (nbytes > kChunk) ? kChunk : nbytes;
        if (std::fread(p, 1, n, fp) != n) return -3;
        p += n;
        nbytes -= n;
    }
    return 0;
}

int ooc_read_panel_compact(FILE* fp, std::size_t N, std::size_t loc_col0,
                           std::size_t w, std::size_t row0, Complex* buf) {
    const off_t byte_off =
        static_cast<off_t>(loc_col0 * N) * static_cast<off_t>(sizeof(Complex));
    if (fseeko(fp, byte_off, SEEK_SET) != 0) return -3;
    const int rc = ooc_read_all(fp, as_pod_ptr(buf), N * w * sizeof(Complex));
    if (rc != 0) return rc;
    if (row0 > 0) {
        const std::size_t rows = N - row0;
        for (std::size_t c = 0; c < w; ++c) {
            std::memmove(as_pod_ptr(buf + c * rows),
                         as_pod_ptr(buf + c * N + row0),
                         rows * sizeof(Complex));
        }
    }
    return 0;
}

void ooc_cleanup_freq_files(const std::string& dir, std::size_t fi,
                            std::size_t num_slabs, int rank) {
    for (std::size_t s = 0; s < num_slabs; ++s) {
        const std::string p = ooc_slab_path(dir, fi, s, rank);
        (void)unlink(p.c_str());
    }
}

std::size_t hob_ooc_local_cols(std::size_t slab_cols, std::size_t nb,
                               bool use_dist, int rank, int nranks) noexcept {
    if (!use_dist) return slab_cols;
#ifdef EM_ENABLE_MPI
    return dist_ooc_numroc(slab_cols, nb, rank, nranks);
#else
    (void)nb;
    (void)rank;
    (void)nranks;
    return slab_cols;
#endif
}

void hob_ooc_choose_params(std::size_t N, const HobConfig& cfg,
                           bool use_dist, int nranks,
                           std::size_t& out_nb, std::size_t& out_slab_cols,
                           std::size_t& out_num_slabs) noexcept {
    const std::size_t np =
        (use_dist && nranks > 0) ? static_cast<std::size_t>(nranks) : 1;
    std::size_t nb = 512;
    if (N < 512) {
        nb = 16;
    } else if (N < 4096) {
        nb = 128;
    } else if (N < 16384) {
        nb = 256;
    }
    if (nb > N) nb = N;

    std::size_t slab_cols = 0;
    if (cfg.ooc_slab_cols > 0) {
        slab_cols = cfg.ooc_slab_cols;
        if (slab_cols > N) slab_cols = N;
        while (nb > 16 && nb > slab_cols) nb /= 2;
        if (nb > slab_cols) nb = slab_cols;
    } else {
        const double budget_gib =
            (cfg.ooc_max_mem_gib > 0.0) ? cfg.ooc_max_mem_gib : 6.0;
        const double budget_bytes = budget_gib * 1024.0 * 1024.0 * 1024.0;
        const double bytes_per_col =
            static_cast<double>(N) * static_cast<double>(sizeof(Complex));
        std::size_t loc_target =
            static_cast<std::size_t>(std::floor(budget_bytes / bytes_per_col));
        if (loc_target < nb) loc_target = nb;
        const std::size_t step = nb * np;
        slab_cols = ((loc_target * np) / step) * step;
        if (slab_cols < step) slab_cols = step;
        if (slab_cols > N) slab_cols = N;
    }

    out_nb = nb;
    out_slab_cols = slab_cols;
    out_num_slabs = (N + slab_cols - 1) / slab_cols;
}

int solve_freq_out_of_core(
    const QuadMesh& mesh, const HobBasisSpace& basis, const HobSource& src,
    const HobConfig& cfg, std::size_t fi, double freq_hz,
    const TierTable tiers[3],
    const GaussLegendre1D& gl_self_obs, const GaussLegendre1D& gl_self_duf,
    std::size_t nb, std::size_t max_slab_cols, std::size_t num_slabs,
    bool use_dist, int mpi_rank, int mpi_size,
#ifdef EM_ENABLE_MPI
    DistOocSlabSolver* dist_ooc,
#endif
#ifdef EM_ENABLE_CUDA
    CudaOocSlabEngine* cuda_ooc,
    CudaHobAssembler* gpu_asm, const int tier_gpu_ok[2],
#endif
    Complex* h_slab, Complex* h_panel,
    std::uint8_t* quad_r_act, std::uint8_t* quad_c_act,
    Complex* V_buf, Complex* I_out,
    const char*& used_backend,
    double& out_dt_asm, double& out_dt_slv, double& out_dt_io) {
    const std::size_t N = basis.num_total();
    const std::string ooc_dir =
        cfg.ooc_dir.empty() ? std::string("/tmp/em_hob_ooc") : cfg.ooc_dir;

    int rc = ooc_mkdir_p(ooc_dir);
#ifdef EM_ENABLE_MPI
    if (use_dist && dist_ooc) rc = dist_ooc->sync_rc(rc);
#endif
    if (rc != 0) return rc;

    std::vector<std::size_t> slab_col0(num_slabs, 0);
    std::vector<std::size_t> slab_width(num_slabs, 0);
    std::vector<std::size_t> slab_loc_cols(num_slabs, 0);
    std::vector<std::vector<std::int64_t>> ipiv_all(num_slabs);

    for (std::size_t s = 0; s < num_slabs; ++s) {
        const std::size_t c0 = s * max_slab_cols;
        const std::size_t w =
            (c0 + max_slab_cols <= N) ? max_slab_cols : (N - c0);
        slab_col0[s] = c0;
        slab_width[s] = w;
        slab_loc_cols[s] =
            hob_ooc_local_cols(w, nb, use_dist, mpi_rank, mpi_size);
        ipiv_all[s].resize(w, 0);
    }

    const Real omega = EM_R(2.0) * kPi * static_cast<Real>(freq_hz);
    MatTarget tgt;
    tgt.Z = h_slab;
    tgt.N = N;
    tgt.distributed = use_dist;
    tgt.ooc_mode = true;
    tgt.nb = nb;
    tgt.npcol = use_dist ? static_cast<std::size_t>(mpi_size) : 1;
    tgt.mycol = use_dist ? static_cast<std::size_t>(mpi_rank) : 0;
    tgt.lld = N;
    tgt.c_a = Complex{EM_R(0.0), omega * kMu0};
    tgt.c_b = Complex{EM_R(0.0), -EM_R(1.0) / (omega * kEps0)};

    const std::size_t nq = mesh.num_quads();
    const auto& patch_dofs = basis.patch_dofs();
    std::fill_n(quad_r_act, nq, std::uint8_t{1});

    double dt_asm = 0.0;
    double dt_slv = 0.0;
    double dt_io = 0.0;

    // Phase 1: Fused Slab Assembly -> Left-Looking Updates -> Panel LU -> Single Disk Write
    for (std::size_t k = 0; k < num_slabs && rc == 0; ++k) {
        const std::size_t col_k = slab_col0[k];
        const std::size_t B_k = slab_width[k];
        const std::size_t loc_k = slab_loc_cols[k];

        tgt.col0 = col_k;
        tgt.col1 = col_k + B_k;
        tgt.loc_n = loc_k;

        std::fill_n(quad_c_act, nq, std::uint8_t{0});
        if (loc_k > 0) {
            for (std::size_t q = 0; q < nq; ++q) {
                for (const LocalMode& lm : patch_dofs[q].modes) {
                    const std::size_t gn =
                        static_cast<std::size_t>(lm.global_idx);
                    if (gn < col_k || gn >= col_k + B_k) continue;
                    const std::size_t sn = gn - col_k;
                    if (!use_dist ||
                        ((sn / nb) % static_cast<std::size_t>(mpi_size)) ==
                            static_cast<std::size_t>(mpi_rank)) {
                        quad_c_act[q] = 1u;
                        break;
                    }
                }
            }
        }

#ifdef EM_ENABLE_MPI
        if (use_dist) (void)dist_barrier();
#endif
        const double ta0 = hob_wall_time();
        bool slab_on_device = false;
#ifdef EM_ENABLE_CUDA
        if (gpu_asm) {
            Complex* d_slab_ext = nullptr;
#ifdef EM_ENABLE_MPI
            if (use_dist && dist_ooc) {
                d_slab_ext = dist_ooc->device_slab();
                slab_on_device = true;
            }
#endif
            if (!use_dist && cuda_ooc) {
                d_slab_ext = cuda_ooc->device_slab();
                slab_on_device = true;
            }
            rc = assemble_hob_system_gpu(
                mesh, basis, src, cfg, freq_hz, tiers, gl_self_obs, gl_self_duf,
                quad_r_act, quad_c_act, tgt, (k == 0) ? V_buf : nullptr,
                *gpu_asm, tier_gpu_ok, d_slab_ext);
        } else
#endif
        {
            assemble_hob_system(mesh, basis, src, cfg, freq_hz, tiers,
                                gl_self_obs, gl_self_duf, quad_r_act,
                                quad_c_act, tgt, (k == 0) ? V_buf : nullptr);
        }
#ifdef EM_ENABLE_MPI
        if (use_dist && dist_ooc) {
            rc = dist_ooc->sync_rc(rc);
            (void)dist_barrier();
        }
#endif
        const double ta_slab = hob_wall_time() - ta0;
        dt_asm += ta_slab;
        if (rc != 0) break;

        const double ts0 = hob_wall_time();
        double tio_slab = 0.0;

#ifdef EM_ENABLE_MPI
        if (use_dist && dist_ooc && !slab_on_device) {
            rc = dist_ooc->upload_slab(h_slab, loc_k);
            rc = dist_ooc->sync_rc(rc);
            if (rc != 0) break;
        }
#endif
#ifdef EM_ENABLE_CUDA
        if (!use_dist && cuda_ooc && !slab_on_device) {
            rc = cuda_ooc->upload_slab(h_slab, loc_k);
            if (rc != 0) break;
        }
#else
        (void)slab_on_device;
#endif

        // Left-looking updates from previously factored slabs j = 0 .. k-1
        for (std::size_t j = 0; j < k && rc == 0; ++j) {
            const std::size_t col_j = slab_col0[j];
            const std::size_t B_j = slab_width[j];
            const std::size_t loc_j = slab_loc_cols[j];

            if (use_dist) {
#ifdef EM_ENABLE_MPI
                rc = dist_ooc->apply_pivots(loc_k, col_j, B_j,
                                            ipiv_all[j].data());
                rc = dist_ooc->sync_rc(rc);
                if (rc != 0) break;
#endif
            } else {
#ifdef EM_ENABLE_CUDA
                if (cuda_ooc) {
                    rc = cuda_ooc->apply_pivots(loc_k, col_j, B_j,
                                                ipiv_all[j].data());
                    if (rc != 0) break;
                } else
#endif
                {
                    cpu_cplx_laswp(h_slab, N, loc_k, col_j, B_j,
                                   ipiv_all[j].data());
                }
            }

            FILE* fp_j = nullptr;
            if (loc_j > 0) {
                const std::string p = ooc_slab_path(ooc_dir, fi, j, mpi_rank);
                fp_j = std::fopen(p.c_str(), "rb");
                if (!fp_j) rc = -3;
            }
#ifdef EM_ENABLE_MPI
            if (use_dist && dist_ooc) rc = dist_ooc->sync_rc(rc);
#endif
            if (rc != 0) {
                if (fp_j) std::fclose(fp_j);
                break;
            }

            const std::size_t n_sub = (B_j + nb - 1) / nb;
            for (std::size_t t = 0; t < n_sub && rc == 0; ++t) {
                const std::size_t g_col0 = col_j + t * nb;
                const std::size_t w = (t * nb + nb <= B_j) ? nb : (B_j - t * nb);
                const int owner =
                    use_dist ? static_cast<int>(t % static_cast<std::size_t>(mpi_size))
                             : 0;

                if (mpi_rank == owner) {
                    const std::size_t loc_col0 =
                        (t / static_cast<std::size_t>(use_dist ? mpi_size : 1)) *
                        nb;
                    const double io0 = hob_wall_time();
                    rc = ooc_read_panel_compact(fp_j, N, loc_col0, w, g_col0,
                                                h_panel);
                    const double dio = hob_wall_time() - io0;
                    tio_slab += dio;
                    dt_io += dio;
                }
#ifdef EM_ENABLE_MPI
                if (use_dist && dist_ooc) rc = dist_ooc->sync_rc(rc);
#endif
                if (rc != 0) break;

                if (use_dist) {
#ifdef EM_ENABLE_MPI
                    rc = dist_ooc->update_panel(
                        loc_k, g_col0, w, owner,
                        (mpi_rank == owner) ? h_panel : nullptr);
                    rc = dist_ooc->sync_rc(rc);
#endif
                } else {
#ifdef EM_ENABLE_CUDA
                    if (cuda_ooc) {
                        rc = cuda_ooc->update_panel(loc_k, g_col0, w, h_panel);
                    } else
#endif
                    {
                        local_ooc_update_panel(cfg.backend, N, h_slab, loc_k,
                                               g_col0, w, h_panel);
                    }
                }
            }

            if (fp_j) std::fclose(fp_j);
        }
        if (rc != 0) break;

        // Rectangular LU factorization of active slab panel (N - col_k) x B_k
        if (use_dist) {
#ifdef EM_ENABLE_MPI
            rc = dist_ooc->factor_panel(col_k, B_k, loc_k, ipiv_all[k].data());
            used_backend = DistOocSlabSolver::backend_name();
#endif
        } else {
#ifdef EM_ENABLE_CUDA
            if (cuda_ooc) {
                rc = cuda_ooc->factor_panel(col_k, B_k, ipiv_all[k].data());
                used_backend = CudaOocSlabEngine::backend_name();
            } else
#endif
            {
                rc = local_ooc_factor_panel(cfg.backend, N, h_slab, col_k, B_k,
                                            ipiv_all[k].data(), used_backend);
            }
        }
        if (rc != 0) break;

        const std::size_t M_k = N - col_k;
        for (std::size_t c = 0; c < B_k; ++c) {
            if (ipiv_all[k][c] < 1 ||
                static_cast<std::size_t>(ipiv_all[k][c]) > M_k) {
                std::fprintf(
                    stderr,
                    "[em-hob-ooc rank %d] Error: invalid pivot ipiv[%zu]=%lld "
                    "(M_k=%zu)\n",
                    mpi_rank, c, static_cast<long long>(ipiv_all[k][c]), M_k);
                rc = -6;
                break;
            }
        }
#ifdef EM_ENABLE_MPI
        if (use_dist && dist_ooc) rc = dist_ooc->sync_rc(rc);
#endif
        if (rc != 0) break;

        // Download factored slab from GPU (if on device) and write to disk ONCE
#ifdef EM_ENABLE_MPI
        if (use_dist && dist_ooc) {
            rc = dist_ooc->download_slab(h_slab, loc_k);
            rc = dist_ooc->sync_rc(rc);
            if (rc != 0) break;
        }
#endif
#ifdef EM_ENABLE_CUDA
        if (!use_dist && cuda_ooc) {
            rc = cuda_ooc->download_slab(h_slab, loc_k);
            if (rc != 0) break;
        }
#endif

        if (loc_k > 0) {
            const double io0 = hob_wall_time();
            const std::string p = ooc_slab_path(ooc_dir, fi, k, mpi_rank);
            FILE* fp_w = std::fopen(p.c_str(), "wb");
            if (!fp_w) {
                rc = -3;
            } else {
                rc = ooc_write_all(fp_w, as_pod_ptr(h_slab),
                                   N * loc_k * sizeof(Complex));
                if (std::fclose(fp_w) != 0 && rc == 0) rc = -3;
            }
            const double dio = hob_wall_time() - io0;
            tio_slab += dio;
            dt_io += dio;
        }
#ifdef EM_ENABLE_MPI
        if (use_dist && dist_ooc) {
            rc = dist_ooc->sync_rc(rc);
            (void)dist_barrier();
        }
#endif
        const double ts_slab = hob_wall_time() - ts0;
        dt_slv += ts_slab;

        if (cfg.verbose && mpi_rank == 0 && rc == 0) {
            std::printf(
                "[em-hob-ooc] freq %zu slab %zu/%zu (cols [%zu,%zu)): "
                "asm=%.2fs, fact+upd+io=%.2fs (io=%.2fs)\n",
                fi + 1, k + 1, num_slabs, col_k, col_k + B_k, ta_slab, ts_slab,
                tio_slab);
            std::fflush(stdout);
        }
    }

    // Phase 2: Out-of-Core Forward & Back Substitution (streaming slabs from disk)
    if (rc == 0) {
        const double ts_tr0 = hob_wall_time();
        std::copy_n(V_buf, N, I_out);

        // Forward substitution: j = 0 .. num_slabs - 1
        for (std::size_t j = 0; j < num_slabs && rc == 0; ++j) {
            const std::size_t col_j = slab_col0[j];
            const std::size_t B_j = slab_width[j];
            const std::size_t loc_j = slab_loc_cols[j];

            for (std::size_t c = 0; c < B_j; ++c) {
                const std::size_t r1 = col_j + c;
                const std::size_t r2 =
                    col_j + static_cast<std::size_t>(ipiv_all[j][c] - 1);
                if (r1 != r2) {
                    std::swap(I_out[r1], I_out[r2]);
                }
            }

            FILE* fp_j = nullptr;
            if (loc_j > 0) {
                const std::string p = ooc_slab_path(ooc_dir, fi, j, mpi_rank);
                fp_j = std::fopen(p.c_str(), "rb");
                if (!fp_j) rc = -3;
            }
#ifdef EM_ENABLE_MPI
            if (use_dist && dist_ooc) rc = dist_ooc->sync_rc(rc);
#endif
            if (rc != 0) {
                if (fp_j) std::fclose(fp_j);
                break;
            }

            const std::size_t n_sub = (B_j + nb - 1) / nb;
            for (std::size_t t = 0; t < n_sub && rc == 0; ++t) {
                const std::size_t g_col0 = col_j + t * nb;
                const std::size_t w = (t * nb + nb <= B_j) ? nb : (B_j - t * nb);
                const int owner =
                    use_dist ? static_cast<int>(t % static_cast<std::size_t>(mpi_size))
                             : 0;

                if (mpi_rank == owner) {
                    const std::size_t loc_col0 =
                        (t / static_cast<std::size_t>(use_dist ? mpi_size : 1)) *
                        nb;
                    const double io0 = hob_wall_time();
                    rc = ooc_read_panel_compact(fp_j, N, loc_col0, w, 0,
                                                h_panel);
                    dt_io += (hob_wall_time() - io0);
                }
#ifdef EM_ENABLE_MPI
                if (use_dist && dist_ooc) rc = dist_ooc->sync_rc(rc);
#endif
                if (rc != 0) break;

                if (mpi_rank == owner) {
                    for (std::size_t c = 0; c < w; ++c) {
                        const std::size_t u = g_col0 + c;
                        const Complex yu = I_out[u];
                        const Complex* col_u = h_panel + c * N;
                        for (std::size_t r = u + 1; r < N; ++r) {
                            I_out[r] -= col_u[r] * yu;
                        }
                    }
                }
#ifdef EM_ENABLE_MPI
                if (use_dist && dist_ooc) {
                    rc = dist_ooc->bcast_vec(I_out + g_col0, N - g_col0, owner);
                }
#endif
            }
            if (fp_j) std::fclose(fp_j);
        }

        // Back substitution: k = num_slabs - 1 down to 0
        for (std::size_t k = num_slabs; k-- > 0 && rc == 0;) {
            const std::size_t col_k = slab_col0[k];
            const std::size_t B_k = slab_width[k];
            const std::size_t loc_k = slab_loc_cols[k];

            FILE* fp_k = nullptr;
            if (loc_k > 0) {
                const std::string p = ooc_slab_path(ooc_dir, fi, k, mpi_rank);
                fp_k = std::fopen(p.c_str(), "rb");
                if (!fp_k) rc = -3;
            }
#ifdef EM_ENABLE_MPI
            if (use_dist && dist_ooc) rc = dist_ooc->sync_rc(rc);
#endif
            if (rc != 0) {
                if (fp_k) std::fclose(fp_k);
                break;
            }

            const std::size_t n_sub = (B_k + nb - 1) / nb;
            for (std::size_t t = n_sub; t-- > 0 && rc == 0;) {
                const std::size_t g_col0 = col_k + t * nb;
                const std::size_t w = (t * nb + nb <= B_k) ? nb : (B_k - t * nb);
                const int owner =
                    use_dist ? static_cast<int>(t % static_cast<std::size_t>(mpi_size))
                             : 0;

                if (mpi_rank == owner) {
                    const std::size_t loc_col0 =
                        (t / static_cast<std::size_t>(use_dist ? mpi_size : 1)) *
                        nb;
                    const double io0 = hob_wall_time();
                    rc = ooc_read_panel_compact(fp_k, N, loc_col0, w, 0,
                                                h_panel);
                    dt_io += (hob_wall_time() - io0);
                }
#ifdef EM_ENABLE_MPI
                if (use_dist && dist_ooc) rc = dist_ooc->sync_rc(rc);
#endif
                if (rc != 0) break;

                if (mpi_rank == owner) {
                    for (std::size_t c = w; c-- > 0;) {
                        const std::size_t u = g_col0 + c;
                        const Complex* col_u = h_panel + c * N;
                        const Complex xu = I_out[u] / col_u[u];
                        I_out[u] = xu;
                        for (std::size_t r = 0; r < u; ++r) {
                            I_out[r] -= col_u[r] * xu;
                        }
                    }
                }
#ifdef EM_ENABLE_MPI
                if (use_dist && dist_ooc) {
                    rc = dist_ooc->bcast_vec(I_out, g_col0 + w, owner);
                }
#endif
            }
            if (fp_k) std::fclose(fp_k);
        }

        dt_slv += (hob_wall_time() - ts_tr0);
    }

    if (!cfg.ooc_keep_files || rc != 0) {
        ooc_cleanup_freq_files(ooc_dir, fi, num_slabs, mpi_rank);
    }

    out_dt_asm = dt_asm;
    out_dt_slv = dt_slv;
    out_dt_io = dt_io;
    return rc;
}

}  // namespace

// ======================= Public API =======================

Complex HobSource::spectrum(double freq_hz) const noexcept {
    if (wave_type == HobWaveType::Unit) {
        return Complex{amplitude, EM_R(0.0)};
    }
    const double w = 2.0 * 3.14159265358979323846 * freq_hz;
    const double sig = static_cast<double>(sigma);
    const double t0d = static_cast<double>(t0);
    const double ws = w * sig;
    const double mag = static_cast<double>(amplitude) * sig *
                       std::sqrt(2.0 * 3.14159265358979323846) *
                       std::exp(-0.5 * ws * ws);
    const double ph = w * t0d;
    return Complex{static_cast<Real>(mag * std::cos(ph)),
                   static_cast<Real>(-mag * std::sin(ph))};
}

HobEfieSolver::HobEfieSolver(const QuadMesh& mesh, const HobBasisSpace& basis)
    : mesh_(mesh), basis_(basis) {}

HobSolution HobEfieSolver::solve_sweep(const HobSource& src,
                                       const HobConfig& cfg) const {
    if (cfg.freqs_hz.empty() || basis_.num_total() == 0 ||
        mesh_.num_quads() == 0) {
        throw std::invalid_argument(
            "HobEfieSolver::solve_sweep requires non-empty mesh, basis, and "
            "frequencies");
    }

#ifdef _OPENMP
    if (cfg.num_threads > 0) omp_set_num_threads(cfg.num_threads);
#endif

    const int ord = basis_.max_order();
    const int n_self_o = (cfg.quad_self_outer > 0)
                             ? cfg.quad_self_outer
                             : std::max(ord + 2, 5);
    const int n_self_d = (cfg.quad_self_duffy > 0)
                             ? cfg.quad_self_duffy
                             : std::max(ord + 2, 5);
    const int n_touch =
        (cfg.quad_touch > 0) ? cfg.quad_touch : std::max(ord + 4, 7);
    const int n_near =
        (cfg.quad_near > 0) ? cfg.quad_near : std::max(ord + 2, 5);
    const int n_far = (cfg.quad_far > 0) ? cfg.quad_far : std::max(ord + 1, 3);

    const std::size_t N = basis_.num_total();
    const std::size_t nf = cfg.freqs_hz.size();
    const bool use_ooc = (cfg.storage == HobStorageMode::OutOfCore);

    int mpi_rank = 0;
    int mpi_size = 1;
    bool use_dist = false;
#ifdef EM_ENABLE_MPI
    dist_get_rank_size(mpi_rank, mpi_size);
    if (cfg.backend == HobBackend::Auto || cfg.backend == HobBackend::Cuda) {
        use_dist = true;
    }
    DistLayout dist_lay;
    std::unique_ptr<DistInCoreSolver> dist_solver;
    std::unique_ptr<DistOocSlabSolver> dist_ooc;
#endif
#ifdef EM_ENABLE_CUDA
    std::unique_ptr<CudaDenseSolver> cuda_dense;
    std::unique_ptr<CudaOocSlabEngine> cuda_ooc;
#endif

    TierTable tiers[3] = {
        build_tier_table(mesh_, basis_, n_touch),
        build_tier_table(mesh_, basis_, n_near),
        build_tier_table(mesh_, basis_, n_far),
    };
    const GaussLegendre1D gl_self_o = GaussLegendre1D::create(n_self_o);
    const GaussLegendre1D gl_self_d = GaussLegendre1D::create(n_self_d);

    std::vector<double> freqs_copy = cfg.freqs_hz;
    std::vector<Complex> I_all(nf * N, Complex{EM_R(0.0), EM_R(0.0)});
    std::vector<Complex> V_buf(N, Complex{EM_R(0.0), EM_R(0.0)});

    MatTarget tgt;
    tgt.N = N;

    std::vector<Complex> Z_buf;
    std::vector<Complex> h_panel_buf;
    std::vector<std::uint8_t> quad_r_act;
    std::vector<std::uint8_t> quad_c_act;
    std::size_t ooc_nb = 0;
    std::size_t ooc_slab_cols = 0;
    std::size_t ooc_num_slabs = 0;

    const double t_start_all = hob_wall_time();

    if (use_ooc) {
        hob_ooc_choose_params(N, cfg, use_dist, mpi_size, ooc_nb, ooc_slab_cols,
                              ooc_num_slabs);
        const std::size_t max_loc_cols = hob_ooc_local_cols(
            ooc_slab_cols, ooc_nb, use_dist, mpi_rank, mpi_size);
        const std::size_t slab_elems =
            N * (max_loc_cols > 0 ? max_loc_cols : 1);
        Z_buf.resize(slab_elems);
        h_panel_buf.resize(N * ooc_nb);
        quad_r_act.resize(mesh_.num_quads());
        quad_c_act.resize(mesh_.num_quads());

#ifdef EM_ENABLE_MPI
        if (use_dist) {
            dist_ooc = DistOocSlabSolver::create(N, ooc_slab_cols, ooc_nb,
                                                 cfg.verbose);
            if (!dist_ooc) {
                throw std::runtime_error(
                    "Failed to initialize MPI+cuSOLVERMp OOC slab solver");
            }
        }
#endif
#ifdef EM_ENABLE_CUDA
        if (!use_dist && (cfg.backend == HobBackend::Auto ||
                          cfg.backend == HobBackend::Cuda)) {
            cuda_ooc = CudaOocSlabEngine::create(N, ooc_slab_cols, ooc_nb,
                                                 cfg.verbose);
            if (!cuda_ooc && cfg.backend == HobBackend::Cuda) {
                throw std::runtime_error(
                    "Failed to initialize single-GPU CUDA OOC slab solver");
            }
        }
#endif
        if (cfg.verbose && mpi_rank == 0) {
            const std::string dir = cfg.ooc_dir.empty()
                                        ? std::string("/tmp/em_hob_ooc")
                                        : cfg.ooc_dir;
            const double full_gib = static_cast<double>(N) *
                                    static_cast<double>(N) *
                                    static_cast<double>(sizeof(Complex)) /
                                    (1024.0 * 1024.0 * 1024.0);
            const double slab_gib = static_cast<double>(N) *
                                    static_cast<double>(max_loc_cols) *
                                    static_cast<double>(sizeof(Complex)) /
                                    (1024.0 * 1024.0 * 1024.0);
            std::printf(
                "[em-hob-ooc] out-of-core left-looking slab LU: "
                "N=%zu (full Z=%.2f GiB), slabs=%zu, slab_cols=%zu, "
                "nb=%zu, rank_slab=%.2f GiB, dir='%s'\n",
                N, full_gib, ooc_num_slabs, ooc_slab_cols, ooc_nb, slab_gib,
                dir.c_str());
            std::fflush(stdout);
        }
    } else if (!use_dist) {
#ifdef EM_ENABLE_CUDA
        if (cfg.backend == HobBackend::Auto ||
            cfg.backend == HobBackend::Cuda) {
            cuda_dense = CudaDenseSolver::create(N, cfg.verbose);
            if (!cuda_dense && cfg.backend == HobBackend::Cuda) {
                throw std::runtime_error(
                    "Failed to initialize single-GPU cuSOLVER dense solver");
            }
        }
#endif
        tgt.distributed = false;
    } else {
#ifdef EM_ENABLE_MPI
        dist_lay = dist_choose_layout(N, mpi_rank, mpi_size);
        dist_solver = DistInCoreSolver::create(dist_lay, cfg.verbose);
        if (!dist_solver) {
            throw std::runtime_error(
                "Failed to initialize MPI+cuSOLVERMp in-core solver");
        }
        quad_r_act.assign(mesh_.num_quads(), 0u);
        quad_c_act.assign(mesh_.num_quads(), 0u);
        const auto& patch_dofs = basis_.patch_dofs();
        for (std::size_t q = 0; q < mesh_.num_quads(); ++q) {
            for (const LocalMode& lm : patch_dofs[q].modes) {
                const std::size_t gm = static_cast<std::size_t>(lm.global_idx);
                if (((gm / dist_lay.mb) %
                     static_cast<std::size_t>(dist_lay.nprow)) ==
                    static_cast<std::size_t>(dist_lay.myrow)) {
                    quad_r_act[q] = 1u;
                }
                if (((gm / dist_lay.nb) %
                     static_cast<std::size_t>(dist_lay.npcol)) ==
                    static_cast<std::size_t>(dist_lay.mycol)) {
                    quad_c_act[q] = 1u;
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
    }

#ifdef EM_ENABLE_CUDA
    std::unique_ptr<CudaHobAssembler> gpu_asm;
    int tier_gpu_ok[2] = {0, 0};
    if (cfg.backend == HobBackend::Auto || cfg.backend == HobBackend::Cuda) {
        const std::size_t nq = mesh_.num_quads();
        const auto& patch_dofs = basis_.patch_dofs();
        std::vector<std::uint32_t> q_dof_off(nq + 1, 0);
        std::size_t tot_modes = 0;
        int max_K = 0;
        for (std::size_t q = 0; q < nq; ++q) {
            q_dof_off[q] = static_cast<std::uint32_t>(tot_modes);
            const int kl = static_cast<int>(patch_dofs[q].modes.size());
            if (kl > max_K) max_K = kl;
            tot_modes += static_cast<std::size_t>(kl);
        }
        q_dof_off[nq] = static_cast<std::uint32_t>(tot_modes);
        std::vector<std::int32_t> q_gidx(tot_modes > 0 ? tot_modes : 1, 0);
        std::size_t pos = 0;
        for (std::size_t q = 0; q < nq; ++q) {
            for (const LocalMode& lm : patch_dofs[q].modes) {
                q_gidx[pos++] = static_cast<std::int32_t>(lm.global_idx);
            }
        }
        CudaTierDesc ctiers[2];
        for (int t = 0; t < 2; ++t) {
            const TierTable& src_t = tiers[t + 1];
            ctiers[t].m_pts = src_t.m_pts;
            ctiers[t].pos = src_t.pos.data();
            ctiers[t].dof_off = src_t.dof_off.data();
            ctiers[t].Fx = src_t.Fx.data();
            ctiers[t].Fy = src_t.Fy.data();
            ctiers[t].Fz = src_t.Fz.data();
            ctiers[t].Div = src_t.Div.data();
        }
        if (max_K > 0) {
            gpu_asm = CudaHobAssembler::create(
                N, nq, max_K, q_dof_off.data(), q_gidx.data(), ctiers,
                tier_gpu_ok);
        }
#ifdef EM_ENABLE_MPI
        if (use_dist) {
            const int local_ok = (gpu_asm != nullptr) ? 1 : 0;
            int all_ok = 0;
            if (dist_allreduce_min_int(local_ok, all_ok) != 0) all_ok = 0;
            int t0_min = 0, t1_min = 0;
            if (all_ok) {
                (void)dist_allreduce_min_int(tier_gpu_ok[0], t0_min);
                (void)dist_allreduce_min_int(tier_gpu_ok[1], t1_min);
                tier_gpu_ok[0] = t0_min;
                tier_gpu_ok[1] = t1_min;
            }
            if (!all_ok || (!tier_gpu_ok[0] && !tier_gpu_ok[1])) {
                gpu_asm.reset();
                tier_gpu_ok[0] = tier_gpu_ok[1] = 0;
            }
        }
#endif
        if (gpu_asm && cfg.verbose && mpi_rank == 0) {
            const bool direct_vram =
                use_dist || (use_ooc ? (cuda_ooc != nullptr)
                                     : (cuda_dense != nullptr));
            std::printf(
                "[em-hob-cpp] GPU matrix filling enabled (near=%s, far=%s, "
                "direct_vram=%s)\n",
                tier_gpu_ok[0] ? "GPU" : "CPU", tier_gpu_ok[1] ? "GPU" : "CPU",
                direct_vram ? "yes" : "strip");
            std::fflush(stdout);
        }
    }
#endif

    // Allocate host Z_buf for in-core only if NOT assembling directly into VRAM
    if (!use_ooc) {
        bool direct_vram_ic = false;
#ifdef EM_ENABLE_CUDA
        if (gpu_asm) {
            if (use_dist) {
                direct_vram_ic = true;
            } else if (cuda_dense) {
                direct_vram_ic = true;
            }
        }
#endif
        if (!direct_vram_ic) {
            const std::size_t z_elems =
                use_dist ? (tgt.lld * tgt.loc_n > 0 ? tgt.lld * tgt.loc_n : 1)
                         : (N * N);
            Z_buf.resize(z_elems);
            tgt.Z = Z_buf.data();
        }
    }

    const char* used_backend = "none";
    double t_asm_total = 0.0;
    double t_slv_total = 0.0;
    double t_io_total = 0.0;
    int rc = 0;

    for (std::size_t fi = 0; fi < nf && rc == 0; ++fi) {
        const double f = freqs_copy[fi];
        if (!(f > 0.0)) {
            rc = -1;
            break;
        }
        Complex* I_fi = I_all.data() + fi * N;
        double dt_asm = 0.0, dt_slv = 0.0, dt_io = 0.0;

        if (use_ooc) {
            rc = solve_freq_out_of_core(
                mesh_, basis_, src, cfg, fi, f, tiers, gl_self_o, gl_self_d,
                ooc_nb, ooc_slab_cols, ooc_num_slabs, use_dist, mpi_rank,
                mpi_size,
#ifdef EM_ENABLE_MPI
                dist_ooc.get(),
#endif
#ifdef EM_ENABLE_CUDA
                cuda_ooc.get(), gpu_asm.get(), tier_gpu_ok,
#endif
                Z_buf.data(), h_panel_buf.data(), quad_r_act.data(),
                quad_c_act.data(), V_buf.data(), I_fi, used_backend, dt_asm,
                dt_slv, dt_io);
            t_asm_total += dt_asm;
            t_slv_total += dt_slv;
            t_io_total += dt_io;
            if (rc != 0) break;
        } else {
            const Real omega = EM_R(2.0) * kPi * static_cast<Real>(f);
            tgt.c_a = Complex{EM_R(0.0), omega * kMu0};
            tgt.c_b = Complex{EM_R(0.0), -EM_R(1.0) / (omega * kEps0)};

#ifdef EM_ENABLE_MPI
            if (use_dist) (void)dist_barrier();
#endif
            const double ta0 = hob_wall_time();
            bool z_on_device = false;
            const std::uint8_t* r_act_ptr =
                quad_r_act.empty() ? nullptr : quad_r_act.data();
            const std::uint8_t* c_act_ptr =
                quad_c_act.empty() ? nullptr : quad_c_act.data();
#ifdef EM_ENABLE_CUDA
            if (gpu_asm) {
                Complex* d_z_ext = nullptr;
#ifdef EM_ENABLE_MPI
                if (use_dist && dist_solver) {
                    d_z_ext = dist_solver->device_z();
                    z_on_device = true;
                }
#endif
                if (!use_dist && cuda_dense) {
                    d_z_ext = cuda_dense->device_z();
                    z_on_device = true;
                }
                rc = assemble_hob_system_gpu(
                    mesh_, basis_, src, cfg, f, tiers, gl_self_o, gl_self_d,
                    r_act_ptr, c_act_ptr, tgt, V_buf.data(), *gpu_asm,
                    tier_gpu_ok, d_z_ext);
            } else
#endif
            {
                assemble_hob_system(mesh_, basis_, src, cfg, f, tiers,
                                    gl_self_o, gl_self_d, r_act_ptr, c_act_ptr,
                                    tgt, V_buf.data());
            }
#ifdef EM_ENABLE_MPI
            if (use_dist) (void)dist_barrier();
#endif
            dt_asm = hob_wall_time() - ta0;
            t_asm_total += dt_asm;
            if (rc != 0) break;

            const double ts0 = hob_wall_time();
            if (!use_dist) {
#ifdef EM_ENABLE_CUDA
                if (cuda_dense) {
                    if (z_on_device) {
                        rc = cuda_dense->solve_device(V_buf.data(), I_fi);
                    } else {
                        rc = cuda_dense->solve_host(Z_buf.data(), V_buf.data(),
                                                    I_fi);
                    }
                    used_backend = CudaDenseSolver::backend_name();
                } else
#endif
                {
                    (void)z_on_device;
                    std::copy_n(V_buf.data(), N, I_fi);
                    rc = local_cplx_solve(cfg.backend, N, Z_buf.data(), I_fi,
                                          used_backend);
                }
            } else {
#ifdef EM_ENABLE_MPI
                if (z_on_device) {
                    rc = dist_solver->solve_device(V_buf.data(), I_fi);
                } else {
                    rc = dist_solver->solve(Z_buf.data(), V_buf.data(), I_fi);
                }
                used_backend = DistInCoreSolver::backend_name();
#endif
            }
            dt_slv = hob_wall_time() - ts0;
            t_slv_total += dt_slv;
            if (rc != 0) break;
        }

        if (cfg.verbose && mpi_rank == 0) {
            double max_i = 0.0;
            for (std::size_t n = 0; n < N; ++n) {
                const double mag = static_cast<double>(std::abs(I_fi[n]));
                if (mag > max_i) max_i = mag;
            }
            if (use_ooc) {
                std::printf(
                    "[em-hob-cpp] freq %zu/%zu: f=%.4f MHz | assemble=%.2fs, "
                    "solve=%.2fs (ooc_io=%.2fs), max|I|=%.4e\n",
                    fi + 1, nf, f * 1e-6, dt_asm, dt_slv, dt_io, max_i);
            } else {
                std::printf(
                    "[em-hob-cpp] freq %zu/%zu: f=%.4f MHz | assemble=%.2fs, "
                    "solve=%.2fs, max|I|=%.4e\n",
                    fi + 1, nf, f * 1e-6, dt_asm, dt_slv, max_i);
            }
            std::fflush(stdout);
        }
    }

    const double t_wall = hob_wall_time() - t_start_all;
    if (rc != 0) {
        throw std::runtime_error("HOB EFIE solver failed (rc=" +
                                 std::to_string(rc) + ")");
    }

    HobSolution sol;
    sol.num_basis = N;
    sol.num_freqs = nf;
    sol.freqs_hz = std::move(freqs_copy);
    sol.I_sol = std::move(I_all);
    sol.backend_used = used_backend;
    sol.precision_used = kRealName;
    sol.storage_used = use_ooc ? "out_of_core" : "in_core";
    sol.ooc_num_slabs = ooc_num_slabs;
    sol.ooc_slab_cols = ooc_slab_cols;
    sol.time_assemble = t_asm_total;
    sol.time_solve = t_slv_total;
    sol.time_ooc_io = t_io_total;
    sol.time_total = t_wall;

    if (cfg.verbose && mpi_rank == 0) {
        std::printf(
            "[em-hob-cpp] DONE: quads=%zu, order=%d, N=%zu (edge=%zu, int=%zu), "
            "freqs=%zu, precision=%s, storage=%s, backend=%s",
            mesh_.num_quads(), basis_.max_order(), N, basis_.num_edge_basis(),
            basis_.num_interior_basis(), nf, sol.precision_used.c_str(),
            sol.storage_used.c_str(), sol.backend_used.c_str());
        if (use_dist) std::printf(" (ranks=%d)", mpi_size);
        if (use_ooc) {
            std::printf(" (slabs=%zu, B=%zu)", ooc_num_slabs, ooc_slab_cols);
        }
        std::printf("\n");
        if (use_ooc) {
            std::printf(
                "[em-hob-cpp] total timing (s): assemble=%.3f, solve=%.3f "
                "(ooc_io=%.3f), wall=%.3f\n",
                t_asm_total, t_slv_total, t_io_total, t_wall);
        } else {
            std::printf(
                "[em-hob-cpp] total timing (s): assemble=%.3f, solve=%.3f, "
                "wall=%.3f\n",
                t_asm_total, t_slv_total, t_wall);
        }
        std::fflush(stdout);
    }

    return sol;
}

std::vector<Complex> HobEfieSolver::eval_centroid_currents(
    const HobSolution& sol, std::size_t freq_idx) const {
    return eval_centroid_currents(mesh_, basis_, sol, freq_idx);
}

std::vector<Complex> HobEfieSolver::eval_centroid_currents(
    const QuadMesh& mesh, const HobBasisSpace& basis,
    const HobSolution& sol, std::size_t freq_idx) {
    if (sol.I_sol.empty() || freq_idx >= sol.num_freqs) {
        throw std::invalid_argument(
            "HobEfieSolver::eval_centroid_currents invalid freq_idx or empty "
            "solution");
    }

    const int max_ord = basis.max_order();
    Real f0[kHobMaxOrder + 2], df0[kHobMaxOrder + 2], P0[kHobMaxOrder + 2];
    eval_mod_legendre(max_ord, EM_R(0.0), f0, df0);
    eval_legendre_norm(max_ord, EM_R(0.0), P0);

    const std::size_t nq = mesh.num_quads();
    std::vector<Complex> out_J_xyz(3 * nq, Complex{EM_R(0.0), EM_R(0.0)});
    const Complex* I_fi = sol.weights_at(freq_idx);
    const auto& quads = mesh.quads();
    const auto& patch_dofs = basis.patch_dofs();

    for (std::size_t q = 0; q < nq; ++q) {
        const QuadPatch& qp = quads[q];
        const PatchDof& pd = patch_dofs[q];
        const Vec3 ap = qp.ap(EM_R(0.0));
        const Vec3 as = qp.as(EM_R(0.0));
        const Real inv_J = EM_R(1.0) / ap.cross(as).norm();

        Complex jx{EM_R(0.0), EM_R(0.0)};
        Complex jy{EM_R(0.0), EM_R(0.0)};
        Complex jz{EM_R(0.0), EM_R(0.0)};
        for (const LocalMode& lm : pd.modes) {
            const Complex w = I_fi[lm.global_idx];
            const Real sc = static_cast<Real>(lm.sign) * inv_J *
                            f0[lm.i_long] * P0[lm.j_trans];
            const Vec3 a = (lm.dir == 0) ? ap : as;
            jx += w * (a.x * sc);
            jy += w * (a.y * sc);
            jz += w * (a.z * sc);
        }
        out_J_xyz[3 * q + 0] = jx;
        out_J_xyz[3 * q + 1] = jy;
        out_J_xyz[3 * q + 2] = jz;
    }

    return out_J_xyz;
}

}  // namespace hob_em
