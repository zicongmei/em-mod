#include "mod_em/constants.hpp"
#include "mod_em/excitation.hpp"
#include "mod_em/geometry.hpp"
#include "mod_em/integrals.hpp"
#include "mod_em/mod_solver.hpp"
#include "mod_em/quadrature.hpp"
#include "mod_em/spatial_basis.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace mod_em;
using Complex = std::complex<double>;

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

// ============================================================================
// Independent Frequency-Domain MoM (FD-MoM) + Inverse DFT (IDFT) Reference
// ============================================================================
// Solves the EFIE at complex angular frequencies omega = 2*pi*f - j*sigma_B:
//   Z(omega) * I(omega) = V(omega)
//   Z_{mn}(omega) = j*omega*mu_0 * A_{mn}(k) + (1 / (j*omega*eps_0)) * B_{mn}(k), k = omega / c_0
// using completely independent complex dense Gaussian elimination and IDFT reconstruction.

std::vector<Complex> solve_complex_linear(std::vector<Complex> a, std::vector<Complex> b, std::size_t n) {
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t piv = k;
        double max_abs = std::abs(a[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            double c = std::abs(a[i * n + k]);
            if (c > max_abs) {
                max_abs = c;
                piv = i;
            }
        }
        if (max_abs == 0.0) throw std::runtime_error("FD-MoM singular matrix");
        if (piv != k) {
            std::swap(b[k], b[piv]);
            for (std::size_t j = k; j < n; ++j) std::swap(a[k * n + j], a[piv * n + j]);
        }
        const Complex diag = a[k * n + k];
        for (std::size_t i = k + 1; i < n; ++i) {
            const Complex mult = a[i * n + k] / diag;
            b[i] -= mult * b[k];
            for (std::size_t j = k + 1; j < n; ++j) {
                a[i * n + j] -= mult * a[k * n + j];
            }
        }
    }
    std::vector<Complex> x(n);
    for (std::size_t i = n; i-- > 0;) {
        Complex sum = b[i];
        for (std::size_t j = i + 1; j < n; ++j) sum -= a[i * n + j] * x[j];
        x[i] = sum / a[i * n + i];
    }
    return x;
}

inline Complex helmholtz_smooth(double r, Complex k) {
    const Complex kr = k * r;
    if (std::abs(kr) < 1e-6) {
        const Complex z = Complex(0.0, -1.0) * kr;
        return Complex(0.0, -1.0) * k * physics::kInvFourPi *
               (1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0)));
    }
    return (std::exp(Complex(0.0, -1.0) * kr) - 1.0) * physics::kInvFourPi / r;
}

inline Complex helmholtz_full(double r, Complex k) {
    return std::exp(Complex(0.0, -1.0) * k * r) * physics::kInvFourPi / r;
}

// Assemble complex FD-MoM impedance Z(omega) across RWG, Wire, and Junction bases.
std::vector<Complex> assemble_fd_impedance(const BasisSpace& space, Complex omega) {
    const std::size_t n = space.size();
    const auto& mesh = space.mesh();
    const Complex k = omega / physics::kSpeedOfLight;
    const Complex j_w_mu = Complex(0.0, 1.0) * omega * physics::kPermeability0;
    const Complex inv_j_w_eps = 1.0 / (Complex(0.0, 1.0) * omega * physics::kPermittivity0);

    std::vector<Complex> a_mat(n * n, Complex(0.0, 0.0));
    std::vector<Complex> b_mat(n * n, Complex(0.0, 0.0));

    const auto tri_far = TriangleQuadratureRule::create(7);
    const auto tri_near = TriangleQuadratureRule::create(16);
    const GaussLegendreRule wire_q(8);
    const GaussLegendreRule junc_q(8);

    auto eval_wire_ref = [&](const BasisSpace::WireBasisRef& ref, const Vec3& r,
                             Vec3& f_val, double& d_val) {
        if (ref.is_junction) {
            f_val = space.as_junction(ref.basis_id).eval_wire(r);
            d_val = space.as_junction(ref.basis_id).divergence_wire();
        } else {
            f_val = space.as_wire(ref.basis_id).eval(r, ref.is_plus);
            d_val = space.as_wire(ref.basis_id).divergence(ref.is_plus);
        }
    };

    // 1. Triangle x Triangle (RWG)
    const std::size_t nt = mesh.num_triangles();
    for (std::size_t p = 0; p < nt; ++p) {
        const auto& rp_list = space.rwgs_on_triangle(p);
        if (rp_list.empty()) continue;
        const auto& tp = mesh.triangles()[p];
        for (std::size_t q = p; q < nt; ++q) {
            const auto& rq_list = space.rwgs_on_triangle(q);
            if (rq_list.empty()) continue;
            const auto& tq = mesh.triangles()[q];
            const bool near = (p == q) ||
                              (tp.centroid().distance_to(tq.centroid()) <
                               2.0 * std::max(tp.diameter(), tq.diameter()));
            const auto& rule = near ? tri_near : tri_far;

            Complex la[3][3], lb[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) la[r][c] = lb[r][c] = 0.0;

            for (const auto& sp : rule.samples()) {
                const Vec3 r_obs = tp.point_at_bary(sp.bary);
                const double wp = sp.weight * tp.area();
                if (near) {
                    const auto wilton = WiltonTriangleKernel::integrate(r_obs, tq);
                    Complex b_rem = 0.0;
                    Complex vx[3] = {}, vy[3] = {}, vz[3] = {};
                    for (const auto& sq : rule.samples()) {
                        const Vec3 r_src = tq.point_at_bary(sq.bary);
                        const Complex gw = helmholtz_smooth(r_obs.distance_to(r_src), k) *
                                           (sq.weight * tq.area());
                        b_rem += gw;
                        for (std::size_t iq = 0; iq < rq_list.size(); ++iq) {
                            const Vec3 fn = space.as_rwg(rq_list[iq].basis_id)
                                                .eval(r_src, rq_list[iq].is_plus);
                            vx[iq] += fn.x * gw;
                            vy[iq] += fn.y * gw;
                            vz[iq] += fn.z * gw;
                        }
                    }
                    const Complex inner_s = wilton.scalar_1_over_r * physics::kInvFourPi + b_rem;
                    for (std::size_t ip = 0; ip < rp_list.size(); ++ip) {
                        const auto& bp = space.as_rwg(rp_list[ip].basis_id);
                        const Vec3 fm = bp.eval(r_obs, rp_list[ip].is_plus);
                        const double dm = bp.divergence(rp_list[ip].is_plus);
                        for (std::size_t iq = 0; iq < rq_list.size(); ++iq) {
                            const auto& bq = space.as_rwg(rq_list[iq].basis_id);
                            const double sc = rq_list[iq].is_plus
                                                  ? (+bq.edge_length() / (2.0 * tq.area()))
                                                  : (-bq.edge_length() / (2.0 * tq.area()));
                            const Vec3 lin =
                                wilton.vector_rho_over_r +
                                (wilton.r_proj - bq.free_vertex(rq_list[iq].is_plus)) *
                                    wilton.scalar_1_over_r;
                            const Complex dot_v =
                                fm.x * (lin.x * sc * physics::kInvFourPi + vx[iq]) +
                                fm.y * (lin.y * sc * physics::kInvFourPi + vy[iq]) +
                                fm.z * (lin.z * sc * physics::kInvFourPi + vz[iq]);
                            la[ip][iq] += wp * dot_v;
                            lb[ip][iq] += wp * dm * bq.divergence(rq_list[iq].is_plus) * inner_s;
                        }
                    }
                } else {
                    for (const auto& sq : rule.samples()) {
                        const Vec3 r_src = tq.point_at_bary(sq.bary);
                        const Complex gw =
                            helmholtz_full(r_obs.distance_to(r_src), k) * wp * sq.weight * tq.area();
                        for (std::size_t ip = 0; ip < rp_list.size(); ++ip) {
                            const auto& bp = space.as_rwg(rp_list[ip].basis_id);
                            const Vec3 fm = bp.eval(r_obs, rp_list[ip].is_plus);
                            const double dm = bp.divergence(rp_list[ip].is_plus);
                            for (std::size_t iq = 0; iq < rq_list.size(); ++iq) {
                                const auto& bq = space.as_rwg(rq_list[iq].basis_id);
                                const Vec3 fn = bq.eval(r_src, rq_list[iq].is_plus);
                                la[ip][iq] += gw * dot(fm, fn);
                                lb[ip][iq] += gw * dm * bq.divergence(rq_list[iq].is_plus);
                            }
                        }
                    }
                }
            }
            for (std::size_t ip = 0; ip < rp_list.size(); ++ip) {
                for (std::size_t iq = 0; iq < rq_list.size(); ++iq) {
                    const std::size_t m = rp_list[ip].basis_id;
                    const std::size_t col = rq_list[iq].basis_id;
                    a_mat[m * n + col] += la[ip][iq];
                    b_mat[m * n + col] += lb[ip][iq];
                    if (p != q) {
                        a_mat[col * n + m] += la[ip][iq];
                        b_mat[col * n + m] += lb[ip][iq];
                    }
                }
            }
        }
    }

    // 2. Wire x Wire
    const std::size_t nw = mesh.num_wires();
    for (std::size_t p = 0; p < nw; ++p) {
        const auto& rp_list = space.bases_on_wire(p);
        if (rp_list.empty()) continue;
        const auto& wp_seg = mesh.wires()[p];
        for (std::size_t q = p; q < nw; ++q) {
            const auto& rq_list = space.bases_on_wire(q);
            if (rq_list.empty()) continue;
            const auto& wq_seg = mesh.wires()[q];
            const double a_eff =
                (p == q) ? wp_seg.radius()
                         : std::sqrt(0.5 * (wp_seg.radius() * wp_seg.radius() +
                                            wq_seg.radius() * wq_seg.radius()));
            std::vector<Vec3> fq0(rq_list.size()), fq1(rq_list.size());
            std::vector<double> dq(rq_list.size());
            for (std::size_t iq = 0; iq < rq_list.size(); ++iq) {
                eval_wire_ref(rq_list[iq], wq_seg.start_point(), fq0[iq], dq[iq]);
                double dummy = 0.0;
                eval_wire_ref(rq_list[iq], wq_seg.end_point(), fq1[iq], dummy);
            }
            for (std::size_t a = 0; a < wire_q.size(); ++a) {
                const Vec3 r_obs = wp_seg.point_at_param(wire_q.nodes_01()[a]);
                const double w_p = wire_q.weights_01()[a] * wp_seg.length();
                const auto line =
                    ThinWireKernel::integrate(r_obs, wq_seg.start_point(), wq_seg.end_point(), a_eff);
                Complex b_rem = 0.0;
                std::vector<Complex> vx(rq_list.size()), vy(rq_list.size()), vz(rq_list.size());
                for (std::size_t b = 0; b < wire_q.size(); ++b) {
                    const double xi = wire_q.nodes_01()[b];
                    const Vec3 r_src = wq_seg.point_at_param(xi);
                    const double ra = std::sqrt((r_obs - r_src).norm_sq() + a_eff * a_eff);
                    const Complex gw = helmholtz_smooth(ra, k) * (wire_q.weights_01()[b] * wq_seg.length());
                    b_rem += gw;
                    for (std::size_t iq = 0; iq < rq_list.size(); ++iq) {
                        const Vec3 fn = fq0[iq] + xi * (fq1[iq] - fq0[iq]);
                        vx[iq] += fn.x * gw;
                        vy[iq] += fn.y * gw;
                        vz[iq] += fn.z * gw;
                    }
                }
                const Complex inner_s = wq_seg.length() * line.i0 * physics::kInvFourPi + b_rem;
                for (std::size_t ip = 0; ip < rp_list.size(); ++ip) {
                    Vec3 fm;
                    double dm = 0.0;
                    eval_wire_ref(rp_list[ip], r_obs, fm, dm);
                    for (std::size_t iq = 0; iq < rq_list.size(); ++iq) {
                        const Vec3 lin = (fq0[iq] * line.i0 + (fq1[iq] - fq0[iq]) * line.i1) *
                                         (wq_seg.length() * physics::kInvFourPi);
                        const Complex va = w_p * (fm.x * (lin.x + vx[iq]) +
                                                  fm.y * (lin.y + vy[iq]) +
                                                  fm.z * (lin.z + vz[iq]));
                        const Complex vb = w_p * dm * dq[iq] * inner_s;
                        const std::size_t m = rp_list[ip].basis_id;
                        const std::size_t col = rq_list[iq].basis_id;
                        a_mat[m * n + col] += va;
                        b_mat[m * n + col] += vb;
                        if (p != q) {
                            a_mat[col * n + m] += va;
                            b_mat[col * n + m] += vb;
                        }
                    }
                }
            }
        }
    }

    // 3. Triangle <-> Wire
    for (std::size_t t = 0; t < nt; ++t) {
        const auto& rwgs = space.rwgs_on_triangle(t);
        if (rwgs.empty()) continue;
        const auto& tri = mesh.triangles()[t];
        for (std::size_t w = 0; w < nw; ++w) {
            const auto& wrefs = space.bases_on_wire(w);
            if (wrefs.empty()) continue;
            const auto& wseg = mesh.wires()[w];
            const double a_w = wseg.radius();
            std::vector<Vec3> fw0(wrefs.size()), fw1(wrefs.size());
            std::vector<double> dw(wrefs.size());
            for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                eval_wire_ref(wrefs[iw], wseg.start_point(), fw0[iw], dw[iw]);
                double dummy = 0.0;
                eval_wire_ref(wrefs[iw], wseg.end_point(), fw1[iw], dummy);
            }
            for (const auto& sp : tri_near.samples()) {
                const Vec3 r_obs = tri.point_at_bary(sp.bary);
                const double wt = sp.weight * tri.area();
                const auto line =
                    ThinWireKernel::integrate(r_obs, wseg.start_point(), wseg.end_point(), a_w);
                Complex b_rem = 0.0;
                std::vector<Complex> vx(wrefs.size()), vy(wrefs.size()), vz(wrefs.size());
                for (std::size_t b = 0; b < wire_q.size(); ++b) {
                    const double xi = wire_q.nodes_01()[b];
                    const Vec3 r_src = wseg.point_at_param(xi);
                    const double ra = std::sqrt((r_obs - r_src).norm_sq() + a_w * a_w);
                    const Complex gw = helmholtz_smooth(ra, k) * (wire_q.weights_01()[b] * wseg.length());
                    b_rem += gw;
                    for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                        const Vec3 fn = fw0[iw] + xi * (fw1[iw] - fw0[iw]);
                        vx[iw] += fn.x * gw;
                        vy[iw] += fn.y * gw;
                        vz[iw] += fn.z * gw;
                    }
                }
                const Complex inner_s = wseg.length() * line.i0 * physics::kInvFourPi + b_rem;
                for (const auto& tref : rwgs) {
                    const auto& bp = space.as_rwg(tref.basis_id);
                    const Vec3 fm = bp.eval(r_obs, tref.is_plus);
                    const double dm = bp.divergence(tref.is_plus);
                    for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                        const Vec3 lin = (fw0[iw] * line.i0 + (fw1[iw] - fw0[iw]) * line.i1) *
                                         (wseg.length() * physics::kInvFourPi);
                        const Complex va = wt * (fm.x * (lin.x + vx[iw]) +
                                                 fm.y * (lin.y + vy[iw]) +
                                                 fm.z * (lin.z + vz[iw]));
                        const Complex vb = wt * dm * dw[iw] * inner_s;
                        const std::size_t m = tref.basis_id;
                        const std::size_t col = wrefs[iw].basis_id;
                        a_mat[m * n + col] += va;
                        b_mat[m * n + col] += vb;
                        a_mat[col * n + m] += va;
                        b_mat[col * n + m] += vb;
                    }
                }
            }
        }
    }

    // 4. Junction fans <-> Tri, Wire, and Junction self
    struct JSample {
        Vec3 pos;
        Vec3 f_dS;
        double div_dS;
    };
    const auto& jids = space.junction_ids();
    for (std::size_t ji = 0; ji < jids.size(); ++ji) {
        const std::size_t jb = jids[ji];
        const auto& junc = space.as_junction(jb);
        std::vector<JSample> jsamples;
        for (const auto& ft : junc.fan()) {
            for (std::size_t ir = 0; ir < junc_q.size(); ++ir) {
                const double u = junc_q.nodes_01()[ir];
                const double s = u * u;
                const double ds = 2.0 * u * junc_q.weights_01()[ir];
                for (std::size_t it = 0; it < junc_q.size(); ++it) {
                    const double t_ang = junc_q.nodes_01()[it];
                    const double w = ds * junc_q.weights_01()[it];
                    jsamples.push_back({junc.surface_point(ft, s, t_ang),
                                        junc.eval_surface_dS(ft, s, t_ang) * w,
                                        junc.divergence_surface_dS(ft, s, t_ang) * w});
                }
            }
        }

        // Jsurf <-> Tri
        for (std::size_t t = 0; t < nt; ++t) {
            const auto& rwgs = space.rwgs_on_triangle(t);
            if (rwgs.empty()) continue;
            const auto& tq = mesh.triangles()[t];
            for (const auto& js : jsamples) {
                const auto wilton = WiltonTriangleKernel::integrate(js.pos, tq);
                Complex b_rem = 0.0;
                Complex vx[3] = {}, vy[3] = {}, vz[3] = {};
                for (const auto& sq : tri_near.samples()) {
                    const Vec3 r_src = tq.point_at_bary(sq.bary);
                    const Complex gw =
                        helmholtz_smooth(js.pos.distance_to(r_src), k) * (sq.weight * tq.area());
                    b_rem += gw;
                    for (std::size_t iq = 0; iq < rwgs.size(); ++iq) {
                        const Vec3 fn = space.as_rwg(rwgs[iq].basis_id).eval(r_src, rwgs[iq].is_plus);
                        vx[iq] += fn.x * gw;
                        vy[iq] += fn.y * gw;
                        vz[iq] += fn.z * gw;
                    }
                }
                const Complex inner_s = wilton.scalar_1_over_r * physics::kInvFourPi + b_rem;
                for (std::size_t iq = 0; iq < rwgs.size(); ++iq) {
                    const auto& bq = space.as_rwg(rwgs[iq].basis_id);
                    const double sc = rwgs[iq].is_plus ? (+bq.edge_length() / (2.0 * tq.area()))
                                                       : (-bq.edge_length() / (2.0 * tq.area()));
                    const Vec3 lin =
                        wilton.vector_rho_over_r +
                        (wilton.r_proj - bq.free_vertex(rwgs[iq].is_plus)) * wilton.scalar_1_over_r;
                    const Complex va = js.f_dS.x * (lin.x * sc * physics::kInvFourPi + vx[iq]) +
                                       js.f_dS.y * (lin.y * sc * physics::kInvFourPi + vy[iq]) +
                                       js.f_dS.z * (lin.z * sc * physics::kInvFourPi + vz[iq]);
                    const Complex vb = js.div_dS * bq.divergence(rwgs[iq].is_plus) * inner_s;
                    const std::size_t col = rwgs[iq].basis_id;
                    a_mat[jb * n + col] += va;
                    b_mat[jb * n + col] += vb;
                    a_mat[col * n + jb] += va;
                    b_mat[col * n + jb] += vb;
                }
            }
        }

        // Jsurf <-> Wire
        for (std::size_t w = 0; w < nw; ++w) {
            const auto& wrefs = space.bases_on_wire(w);
            if (wrefs.empty()) continue;
            const auto& wseg = mesh.wires()[w];
            const double a_w = wseg.radius();
            std::vector<Vec3> fw0(wrefs.size()), fw1(wrefs.size());
            std::vector<double> dw(wrefs.size());
            for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                eval_wire_ref(wrefs[iw], wseg.start_point(), fw0[iw], dw[iw]);
                double dummy = 0.0;
                eval_wire_ref(wrefs[iw], wseg.end_point(), fw1[iw], dummy);
            }
            for (const auto& js : jsamples) {
                const auto line =
                    ThinWireKernel::integrate(js.pos, wseg.start_point(), wseg.end_point(), a_w);
                Complex b_rem = 0.0;
                std::vector<Complex> vx(wrefs.size()), vy(wrefs.size()), vz(wrefs.size());
                for (std::size_t b = 0; b < wire_q.size(); ++b) {
                    const double xi = wire_q.nodes_01()[b];
                    const Vec3 r_src = wseg.point_at_param(xi);
                    const double ra = std::sqrt((js.pos - r_src).norm_sq() + a_w * a_w);
                    const Complex gw = helmholtz_smooth(ra, k) * (wire_q.weights_01()[b] * wseg.length());
                    b_rem += gw;
                    for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                        const Vec3 fn = fw0[iw] + xi * (fw1[iw] - fw0[iw]);
                        vx[iw] += fn.x * gw;
                        vy[iw] += fn.y * gw;
                        vz[iw] += fn.z * gw;
                    }
                }
                const Complex inner_s = wseg.length() * line.i0 * physics::kInvFourPi + b_rem;
                for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                    const Vec3 lin = (fw0[iw] * line.i0 + (fw1[iw] - fw0[iw]) * line.i1) *
                                     (wseg.length() * physics::kInvFourPi);
                    const Complex va = js.f_dS.x * (lin.x + vx[iw]) +
                                       js.f_dS.y * (lin.y + vy[iw]) +
                                       js.f_dS.z * (lin.z + vz[iw]);
                    const Complex vb = js.div_dS * dw[iw] * inner_s;
                    const std::size_t col = wrefs[iw].basis_id;
                    a_mat[jb * n + col] += va;
                    b_mat[jb * n + col] += vb;
                    a_mat[col * n + jb] += va;
                    b_mat[col * n + jb] += vb;
                }
            }
        }

        // Jsurf self (single junction in benchmark)
        const double theta_q = junc.total_angle();
        double va_static = 0.0, vb_static = 0.0;
        for (const auto& ft1 : junc.fan()) {
            for (std::size_t ir1 = 0; ir1 < junc_q.size(); ++ir1) {
                const double u1 = junc_q.nodes_01()[ir1];
                const double s1 = u1 * u1;
                const double ds1 = 2.0 * u1 * junc_q.weights_01()[ir1];
                for (std::size_t it1 = 0; it1 < junc_q.size(); ++it1) {
                    const double t1 = junc_q.nodes_01()[it1];
                    const double dt1 = junc_q.weights_01()[it1];
                    const Vec3 r1 = junc.surface_point(ft1, s1, t1);
                    const Vec3 f1_dS = junc.eval_surface_dS(ft1, s1, t1) * (ds1 * dt1);
                    const double d1_dS = junc.divergence_surface_dS(ft1, s1, t1) * (ds1 * dt1);
                    for (const auto& ft2 : junc.fan()) {
                        auto accum = [&](double t2, double w2) {
                            const Vec3 q2 = junc.ray_vector(ft2, t2);
                            const double q2_sq = q2.norm_sq();
                            const auto rm = JunctionRayKernel::integrate(r1, junc.vertex_pos(), q2, 0.0);
                            const Vec3 v_int = q2 * (-(2.0 * ft2.area / theta_q) / q2_sq *
                                                     (rm.j0 - rm.j2) * physics::kInvFourPi);
                            const double d_int = (4.0 * ft2.area / theta_q) / q2_sq *
                                                 rm.j1 * physics::kInvFourPi;
                            va_static += w2 * dot(f1_dS, v_int);
                            vb_static += w2 * d1_dS * d_int;
                        };
                        if (ft1.tri_id == ft2.tri_id) {
                            for (std::size_t iv = 0; iv < junc_q.size(); ++iv) {
                                const double v = junc_q.nodes_01()[iv];
                                const double wv = junc_q.weights_01()[iv];
                                accum(t1 * (1.0 - v * v), 2.0 * t1 * v * wv);
                                accum(t1 + (1.0 - t1) * v * v, 2.0 * (1.0 - t1) * v * wv);
                            }
                        } else {
                            for (std::size_t it2 = 0; it2 < junc_q.size(); ++it2) {
                                accum(junc_q.nodes_01()[it2], junc_q.weights_01()[it2]);
                            }
                        }
                    }
                }
            }
        }
        Complex va_rem = 0.0, vb_rem = 0.0;
        for (const auto& a : jsamples) {
            for (const auto& b : jsamples) {
                const Complex gs = helmholtz_smooth(a.pos.distance_to(b.pos), k);
                va_rem += dot(a.f_dS, b.f_dS) * gs;
                vb_rem += a.div_dS * b.div_dS * gs;
            }
        }
        a_mat[jb * n + jb] += va_static + va_rem;
        b_mat[jb * n + jb] += vb_static + vb_rem;
    }

    std::vector<Complex> z_mat(n * n);
    for (std::size_t idx = 0; idx < n * n; ++idx) {
        z_mat[idx] = j_w_mu * a_mat[idx] + inv_j_w_eps * b_mat[idx];
    }
    return z_mat;
}

std::vector<Complex> assemble_fd_planewave_rhs(const BasisSpace& space,
                                               const PlaneWaveSource& pw,
                                               Complex omega,
                                               Complex pulse_spectrum) {
    const std::size_t n = space.size();
    const auto& mesh = space.mesh();
    const Complex k = omega / physics::kSpeedOfLight;
    std::vector<Complex> rhs(n, Complex(0.0, 0.0));
    const auto tri_rule = TriangleQuadratureRule::create(7);
    const GaussLegendreRule wire_rule(6);

    for (std::size_t t = 0; t < mesh.num_triangles(); ++t) {
        const auto& rwgs = space.rwgs_on_triangle(t);
        if (rwgs.empty()) continue;
        const auto& tri = mesh.triangles()[t];
        for (const auto& s : tri_rule.samples()) {
            const Vec3 r = tri.point_at_bary(s.bary);
            const double phase = dot(r - pw.reference_point(), pw.k_hat());
            const Complex e_fac = pulse_spectrum * std::exp(Complex(0.0, -1.0) * k * phase);
            const double wa = s.weight * tri.area();
            for (const auto& ref : rwgs) {
                const Vec3 f = space.as_rwg(ref.basis_id).eval(r, ref.is_plus);
                rhs[ref.basis_id] += wa * dot(f, pw.e0()) * e_fac;
            }
        }
    }
    for (std::size_t w = 0; w < mesh.num_wires(); ++w) {
        const auto& wrefs = space.bases_on_wire(w);
        if (wrefs.empty()) continue;
        const auto& seg = mesh.wires()[w];
        for (std::size_t q = 0; q < wire_rule.size(); ++q) {
            const Vec3 r = seg.point_at_param(wire_rule.nodes_01()[q]);
            const double phase = dot(r - pw.reference_point(), pw.k_hat());
            const Complex e_fac = pulse_spectrum * std::exp(Complex(0.0, -1.0) * k * phase);
            const double wl = wire_rule.weights_01()[q] * seg.length();
            for (const auto& ref : wrefs) {
                Vec3 f = ref.is_junction ? space.as_junction(ref.basis_id).eval_wire(r)
                                         : space.as_wire(ref.basis_id).eval(r, ref.is_plus);
                rhs[ref.basis_id] += wl * dot(f, pw.e0()) * e_fac;
            }
        }
    }
    return rhs;
}

// Analytical Fourier transform of GaussianPulse(A, t0, sigma) at complex omega = 2*pi*f - j*sigma_b:
//   F(omega) = int_{-\infty}^{\infty} A exp(-(t-t0)^2/(2 sigma^2)) exp(-j omega t) dt
//            = A * sigma * sqrt(2 pi) * exp(-j omega t0 - 0.5 * sigma^2 * omega^2)
Complex gaussian_spectrum(double amp, double t0, double sigma, Complex omega) {
    return amp * sigma * std::sqrt(2.0 * physics::kPi) *
           std::exp(Complex(0.0, -1.0) * omega * t0 - 0.5 * sigma * sigma * omega * omega);
}

// Analytical Fourier transform of LightMeterGaussianPulse(A, t0_lm, width_lm):
//   f(t) = A * (4 / (sqrt(pi) * width_lm)) * exp(-((t - t0) / tau)^2), tau = width_lm / (4 c_0)
//   F(omega) = (A / c_0) * exp(-j omega t0 - 0.25 * tau^2 * omega^2)
Complex lm_gaussian_spectrum(double amp, double t0_lm, double width_lm, Complex omega) {
    const double t0 = t0_lm / physics::kSpeedOfLight;
    const double tau = width_lm / (4.0 * physics::kSpeedOfLight);
    return (amp / physics::kSpeedOfLight) *
           std::exp(Complex(0.0, -1.0) * omega * t0 - 0.25 * tau * tau * omega * omega);
}

// Reconstruct real time waveform from non-negative frequency Bromwich contour samples
// omega_k = 2*pi*k*df - j*sigma_b for k = 0 .. n_freq (spec[k] = I(omega_k)):
//   i(t) = df * exp(sigma_b * t) * Re[ I(omega_0) + 2 * sum_{k=1}^{n_freq} I(omega_k) exp(j 2pi k df t) ].
std::vector<double> idft_waveform(const std::vector<Complex>& spec,
                                  double df,
                                  double sigma_b,
                                  const std::vector<double>& times) {
    std::vector<double> out(times.size(), 0.0);
    for (std::size_t it = 0; it < times.size(); ++it) {
        const double t = times[it];
        double acc = spec[0].real();
        for (std::size_t k = 1; k < spec.size(); ++k) {
            const double f = static_cast<double>(k) * df;
            acc += 2.0 * (spec[k] * std::exp(Complex(0.0, 2.0 * physics::kPi * f * t))).real();
        }
        out[it] = df * std::exp(sigma_b * t) * acc;
    }
    return out;
}

double waveform_rel_l2(const std::vector<double>& mod_w, const std::vector<double>& ref_w) {
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < mod_w.size(); ++i) {
        double d = mod_w[i] - ref_w[i];
        err2 += d * d;
        ref2 += ref_w[i] * ref_w[i];
    }
    return std::sqrt(err2 / (ref2 + 1e-30));
}

// ============================================================================
// Physics Benchmarks
// ============================================================================

void benchmark_wire_dipole() {
    // 1.0 m thin-wire half-wave dipole, radius 2 mm, 16 segments, center delta-gap voltage feed
    const ConductorMesh mesh = ConductorMesh::make_linear_dipole(1.0, 16, 0.002);
    ModSolverOptions opts;
    opts.max_degree = 90;
    opts.scale_s = 0.0;

    const double t0 = 12e-9, sigma = 1.6e-9;
    auto pulse = std::make_shared<GaussianPulse>(1.0, t0, sigma);
    auto src = WireDeltaGapSource::at_position(Vec3(0.0, 0.0, 0.0), pulse, 1.0);

    TdEfieModSolver solver(mesh, opts);
    const std::size_t feed_id = solver.basis_space().find_nearest_wire_port(Vec3(0.0, 0.0, 0.0));
    const auto res = solver.solve(src);

    // FD-MoM + IDFT reference + resonance & input impedance extraction
    const double df = 5.0e6;
    const std::size_t n_freq = 100;  // up to 500 MHz
    std::vector<Complex> i_spec(n_freq + 1, Complex(0.0, 0.0));
    double best_x_abs = 1e30, f_res = 0.0;
    Complex z_res(0.0, 0.0);

    for (std::size_t k = 1; k <= n_freq; ++k) {
        const double f = static_cast<double>(k) * df;
        const Complex omega(2.0 * physics::kPi * f, 0.0);
        auto z = assemble_fd_impedance(solver.basis_space(), omega);
        std::vector<Complex> rhs(solver.basis_space().size(), Complex(0.0, 0.0));
        const Complex v_spec = gaussian_spectrum(1.0, t0, sigma, omega);
        rhs[feed_id] = v_spec;
        auto sol = solve_complex_linear(std::move(z), std::move(rhs), solver.basis_space().size());
        i_spec[k] = sol[feed_id];
    }
    // Fine 1 MHz sweep around half-wave resonance (135..155 MHz)
    for (int f_mhz = 135; f_mhz <= 155; ++f_mhz) {
        const double f = static_cast<double>(f_mhz) * 1.0e6;
        const Complex omega(2.0 * physics::kPi * f, 0.0);
        auto z = assemble_fd_impedance(solver.basis_space(), omega);
        std::vector<Complex> rhs(solver.basis_space().size(), Complex(0.0, 0.0));
        rhs[feed_id] = Complex(1.0, 0.0);
        auto sol = solve_complex_linear(std::move(z), std::move(rhs), solver.basis_space().size());
        const Complex zin = Complex(1.0, 0.0) / sol[feed_id];
        if (std::abs(zin.imag()) < best_x_abs) {
            best_x_abs = std::abs(zin.imag());
            f_res = f;
            z_res = zin;
        }
    }

    std::vector<double> times(161);
    std::vector<double> mod_i(times.size());
    for (std::size_t it = 0; it < times.size(); ++it) {
        times[it] = 40e-9 * static_cast<double>(it) / static_cast<double>(times.size() - 1);
        mod_i[it] = res.evaluate_current(feed_id, times[it]);
    }
    const auto ref_i = idft_waveform(i_spec, df, 0.0, times);
    const double err = waveform_rel_l2(mod_i, ref_i);

    std::cout << "  [Benchmark 1] 1m Wire Dipole: rel_L2=" << err
              << ", f_res=" << (f_res * 1e-6) << " MHz, Z_in=" << z_res.real()
              << (z_res.imag() >= 0.0 ? "+" : "") << z_res.imag() << "j Ohm\n";
    check(err < 0.02, "Wire dipole MOD vs FD-MoM error too large: " + std::to_string(err));
    check(f_res > 130e6 && f_res < 160e6, "Wire dipole resonance out of physical range");
    check(z_res.real() > 60.0 && z_res.real() < 85.0, "Wire dipole R_in out of physical range");
}

void benchmark_rwg_plate() {
    // 0.6 m x 0.6 m PEC plate (3x3 grid), plane wave from +z polarized along +x
    const ConductorMesh mesh = ConductorMesh::make_rectangular_plate(0.6, 0.6, 3, 3);
    ModSolverOptions opts;
    opts.max_degree = 80;
    opts.scale_s = 0.0;

    const double t0 = 15e-9, sigma = 2.0e-9;
    auto pulse = std::make_shared<GaussianPulse>(1.0, t0, sigma);
    PlaneWaveSource pw(Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), pulse);

    TdEfieModSolver solver(mesh, opts);
    const auto res = solver.solve(pw);

    // Pick center RWG edge closest to (0, 0, 0)
    std::size_t obs_id = 0;
    double best_d = 1e30;
    for (std::size_t id : solver.basis_space().rwg_ids()) {
        double d = solver.basis_space().basis(id).reference_point().norm();
        if (d < best_d) {
            best_d = d;
            obs_id = id;
        }
    }

    const double df = 5.0e6;
    const std::size_t n_freq = 75;
    std::vector<Complex> i_spec(n_freq + 1, Complex(0.0, 0.0));
    for (std::size_t k = 1; k <= n_freq; ++k) {
        const Complex omega(2.0 * physics::kPi * static_cast<double>(k) * df, 0.0);
        auto z = assemble_fd_impedance(solver.basis_space(), omega);
        auto rhs = assemble_fd_planewave_rhs(
            solver.basis_space(), pw, omega, gaussian_spectrum(1.0, t0, sigma, omega));
        auto sol = solve_complex_linear(std::move(z), std::move(rhs), solver.basis_space().size());
        i_spec[k] = sol[obs_id];
    }

    std::vector<double> times(141), mod_i(141);
    for (std::size_t it = 0; it < times.size(); ++it) {
        times[it] = 35e-9 * static_cast<double>(it) / static_cast<double>(times.size() - 1);
        mod_i[it] = res.evaluate_current(obs_id, times[it]);
    }
    const auto ref_i = idft_waveform(i_spec, df, 0.0, times);
    const double err = waveform_rel_l2(mod_i, ref_i);

    std::cout << "  [Benchmark 2] RWG PEC Plate: rel_L2=" << err << "\n";
    check(err < 0.02, "RWG plate MOD vs FD-MoM error too large: " + std::to_string(err));
}

void benchmark_bent_plates_5deg() {
    // Dissertation Section 3.6.2 Example 3-1: pair of 0.6m x 0.6m PEC plates forming
    // a narrow 5-degree angle illuminated by the Dissertation's light-meter Gaussian pulse
    // (width = 8 lm, delay = 12 lm, bandwidth ~ 120 MHz).
    if (kIsSinglePrecision) {
        std::cout << "  [Benchmark 3] 5-deg Bent Plates: skipped in float32 (high-degree loop conditioning requires float64)\n";
        return;
    }

    const ConductorMesh mesh = ConductorMesh::make_bent_plates(0.6, 5.0, 3, 3);
    ModSolverOptions opts;
    opts.max_degree = 140;
    opts.scale_s = 0.0;
    opts.quadrature.tri_near_points = 16;
    opts.quadrature.tri_self_points = 16;

    const double t0_lm = 12.0, width_lm = 8.0;
    auto pulse = std::make_shared<LightMeterGaussianPulse>(1.0, t0_lm, width_lm);
    PlaneWaveSource pw(Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), pulse);

    TdEfieModSolver solver(mesh, opts);
    const auto res = solver.solve(pw);

    // Observe edge near the narrow hinge (0.3, 0, 0)
    std::size_t obs_id = 0;
    double best_d = 1e30;
    for (std::size_t id : solver.basis_space().rwg_ids()) {
        double d = solver.basis_space().basis(id).reference_point().distance_to(Vec3(0.3, 0.0, 0.0));
        if (d < best_d) {
            best_d = d;
            obs_id = id;
        }
    }

    // Bromwich-shifted FD-MoM + IDFT reference (includes k = 0!)
    const double df = 2.5e6;
    const double sigma_b = 1.5e7;
    const std::size_t n_freq = 80;
    std::vector<Complex> i_spec(n_freq + 1, Complex(0.0, 0.0));
    for (std::size_t k = 0; k <= n_freq; ++k) {
        const Complex omega(2.0 * physics::kPi * static_cast<double>(k) * df, -sigma_b);
        auto z = assemble_fd_impedance(solver.basis_space(), omega);
        auto rhs = assemble_fd_planewave_rhs(
            solver.basis_space(), pw, omega, lm_gaussian_spectrum(1.0, t0_lm, width_lm, omega));
        auto sol = solve_complex_linear(std::move(z), std::move(rhs), solver.basis_space().size());
        i_spec[k] = sol[obs_id];
    }

    std::vector<double> times(201), mod_i(201);
    double peak = 0.0, late_max = 0.0;
    for (std::size_t it = 0; it < times.size(); ++it) {
        times[it] = 100e-9 * static_cast<double>(it) / static_cast<double>(times.size() - 1);
        mod_i[it] = res.evaluate_current(obs_id, times[it]);
        peak = std::max(peak, std::abs(mod_i[it]));
    }
    // Verify long-term late-time stability out to 250..300 ns
    for (int k = 0; k <= 20; ++k) {
        double t_late = 250e-9 + 50e-9 * static_cast<double>(k) / 20.0;
        late_max = std::max(late_max, std::abs(res.evaluate_current(obs_id, t_late)));
    }
    const auto ref_i = idft_waveform(i_spec, df, sigma_b, times);
    const double err = waveform_rel_l2(mod_i, ref_i);
    const double late_ratio = late_max / (peak + 1e-30);

    std::cout << "  [Benchmark 3] 5-deg Bent Plates (Ex. 3-1): rel_L2=" << err
              << ", late/peak=" << late_ratio << "\n";
    check(err < 0.02, "5-deg bent plates MOD vs FD-MoM error too large: " + std::to_string(err));
    check(late_ratio < 0.01, "5-deg bent plates late-time instability detected");
}

void benchmark_monopole_on_plate() {
    // 0.5 m monopole attached to center of 1.0 m x 1.0 m PEC plate (connected junction basis!)
    const ConductorMesh mesh = ConductorMesh::make_monopole_on_plate(1.0, 2, 0.5, 6, 0.002);
    ModSolverOptions opts;
    opts.max_degree = 120;
    opts.scale_s = 0.0;

    const double t0 = 12e-9, sigma = 1.6e-9;
    auto pulse = std::make_shared<GaussianPulse>(1.0, t0, sigma);
    auto src = WireDeltaGapSource::at_position(Vec3(0.0, 0.0, 0.0), pulse, 1.0);

    TdEfieModSolver solver(mesh, opts);
    const std::size_t j_id = solver.basis_space().junction_ids().at(0);
    const auto res = solver.solve(src);

    const double df = 5.0e6;
    const std::size_t n_freq = 95;
    std::vector<Complex> i_spec(n_freq + 1, Complex(0.0, 0.0));
    double best_x_abs = 1e30, f_res = 0.0;
    Complex z_res(0.0, 0.0);

    for (std::size_t k = 1; k <= n_freq; ++k) {
        const double f = static_cast<double>(k) * df;
        const Complex omega(2.0 * physics::kPi * f, 0.0);
        auto z = assemble_fd_impedance(solver.basis_space(), omega);
        std::vector<Complex> rhs(solver.basis_space().size(), Complex(0.0, 0.0));
        const Complex v_spec = gaussian_spectrum(1.0, t0, sigma, omega);
        rhs[j_id] = v_spec;
        auto sol = solve_complex_linear(std::move(z), std::move(rhs), solver.basis_space().size());
        i_spec[k] = sol[j_id];
    }
    for (int f_mhz = 135; f_mhz <= 155; ++f_mhz) {
        const double f = static_cast<double>(f_mhz) * 1.0e6;
        const Complex omega(2.0 * physics::kPi * f, 0.0);
        auto z = assemble_fd_impedance(solver.basis_space(), omega);
        std::vector<Complex> rhs(solver.basis_space().size(), Complex(0.0, 0.0));
        rhs[j_id] = Complex(1.0, 0.0);
        auto sol = solve_complex_linear(std::move(z), std::move(rhs), solver.basis_space().size());
        const Complex zin = Complex(1.0, 0.0) / sol[j_id];
        if (std::abs(zin.imag()) < best_x_abs) {
            best_x_abs = std::abs(zin.imag());
            f_res = f;
            z_res = zin;
        }
    }

    std::vector<double> times(161), mod_i(161);
    for (std::size_t it = 0; it < times.size(); ++it) {
        times[it] = 40e-9 * static_cast<double>(it) / static_cast<double>(times.size() - 1);
        mod_i[it] = res.evaluate_current(j_id, times[it]);
    }
    const auto ref_i = idft_waveform(i_spec, df, 0.0, times);
    const double err = waveform_rel_l2(mod_i, ref_i);

    std::cout << "  [Benchmark 4] Monopole-on-Plate Junction: rel_L2=" << err
              << ", f_res=" << (f_res * 1e-6) << " MHz, R_in=" << z_res.real() << " Ohm\n";
    check(err < 0.02, "Monopole-on-plate MOD vs FD-MoM error too large: " + std::to_string(err));
    check(f_res > 120e6 && f_res < 165e6, "Monopole resonance out of physical range");
    check(z_res.real() > 12.0 && z_res.real() < 55.0, "Monopole input resistance out of physical range");
}

void benchmark_thin_wire_helix() {
    // 2-turn thin-wire helix illuminated by plane wave (Bromwich contour FD-MoM reference).
    const ConductorMesh mesh = ConductorMesh::make_thin_wire_helix(0.15, 0.20, 2.0, 28, 0.002);
    ModSolverOptions opts;
    opts.max_degree = 160;
    opts.scale_s = 0.0;

    const double t0 = 14e-9, sigma = 2.0e-9;
    auto pulse = std::make_shared<GaussianPulse>(1.0, t0, sigma);
    PlaneWaveSource pw(Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 0.0), pulse);

    TdEfieModSolver solver(mesh, opts);
    const auto res = solver.solve(pw);
    const std::size_t obs_id = solver.basis_space().wire_ids()[solver.basis_space().num_wire() / 2];

    const double df = 4.0e6;
    const double sigma_b = 3.0e7;  // Bromwich shift suppresses high-Q wrap-around aliasing
    const std::size_t n_freq = 100;
    std::vector<Complex> i_spec(n_freq + 1, Complex(0.0, 0.0));
    for (std::size_t k = 0; k <= n_freq; ++k) {
        const Complex omega(2.0 * physics::kPi * static_cast<double>(k) * df, -sigma_b);
        auto z = assemble_fd_impedance(solver.basis_space(), omega);
        auto rhs = assemble_fd_planewave_rhs(
            solver.basis_space(), pw, omega, gaussian_spectrum(1.0, t0, sigma, omega));
        auto sol = solve_complex_linear(std::move(z), std::move(rhs), solver.basis_space().size());
        i_spec[k] = sol[obs_id];
    }

    std::vector<double> times(161), mod_i(161);
    for (std::size_t it = 0; it < times.size(); ++it) {
        times[it] = 45e-9 * static_cast<double>(it) / static_cast<double>(times.size() - 1);
        mod_i[it] = res.evaluate_current(obs_id, times[it]);
    }
    const auto ref_i = idft_waveform(i_spec, df, sigma_b, times);
    const double err = waveform_rel_l2(mod_i, ref_i);

    std::cout << "  [Benchmark 5] Thin-Wire Helix: rel_L2=" << err << "\n";
    check(err < 0.02, "Thin-wire helix MOD vs FD-MoM error too large: " + std::to_string(err));
}

}  // namespace

int main() {
    std::cout << "Running cpp_code physics benchmarks (Real=" << sizeof(Real) * 8 << "-bit)...\n";
    benchmark_wire_dipole();
    benchmark_rwg_plate();
    benchmark_bent_plates_5deg();
    benchmark_monopole_on_plate();
    benchmark_thin_wire_helix();
    std::cout << "All cpp_code physics benchmarks PASSED.\n";
    return 0;
}
