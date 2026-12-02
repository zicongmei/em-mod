#include "mod_em/integrals.hpp"
#include "mod_em/march_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mod_em {

namespace {

// Cancellation-free evaluation of int_{s0}^{s1} du / sqrt(u^2 + rho_sq) for rho_sq >= 0.
inline double safe_asinh_diff(double s0, double s1, double r0, double r1) noexcept {
    if (s0 + s1 >= 0.0) {
        const double num = r1 + s1;
        const double den = r0 + s0;
        if (num > 0.0 && den > 0.0) return std::log(num / den);
    } else {
        const double num = r0 - s0;
        const double den = r1 - s1;
        if (num > 0.0 && den > 0.0) return std::log(num / den);
    }
    return 0.0;
}

}  // namespace

// ============================================================================
// WiltonTriangleKernel (Wilton et al., IEEE TAP 1984; Dissertation App. B)
// ============================================================================

WiltonTriangleKernel::PotentialPair WiltonTriangleKernel::integrate(const Vec3& obs_point,
                                                                    const TrianglePatch& tri) {
    PotentialPair out;
    const Vec3& n_hat = tri.unit_normal();
    const double signed_d = dot(obs_point - tri.vertex(0), n_hat);
    const double h = std::abs(signed_d);
    const Vec3 r_proj = obs_point - signed_d * n_hat;
    out.r_proj = r_proj;

    double i_scalar = 0.0;
    Vec3 i_vec(0.0, 0.0, 0.0);

    for (std::size_t e = 0; e < 3; ++e) {
        const Vec3& p_minus = tri.vertex(e);
        const Vec3& p_plus = tri.vertex((e + 1) % 3);
        const Vec3 edge = p_plus - p_minus;
        const double edge_len = edge.norm();
        if (edge_len <= 1e-15) continue;

        const Vec3 l_hat = edge / edge_len;
        const Vec3 u_hat = cross(l_hat, n_hat);  // Outward in-plane unit normal

        const Vec3 rel_m = p_minus - r_proj;
        const Vec3 rel_p = p_plus - r_proj;
        const double p0 = dot(rel_m, u_hat);
        const double lm = dot(rel_m, l_hat);
        const double lp = dot(rel_p, l_hat);

        const double r0_sq = p0 * p0 + h * h;
        const double r0 = std::sqrt(r0_sq);
        const double rm = std::sqrt(lm * lm + r0_sq);
        const double rp = std::sqrt(lp * lp + r0_sq);

        double f2 = 0.0;
        double r0sq_f2 = 0.0;
        if (r0 > 1e-13 * edge_len) {
            f2 = safe_asinh_diff(lm, lp, rm, rp);
            r0sq_f2 = r0_sq * f2;
        } else if (lm * lp > 0.0) {
            // Collinear with edge line and strictly outside segment: p0 == 0, h == 0.
            f2 = (lp > 0.0) ? std::log(lp / lm) : std::log(lm / lp);
        }

        double beta = 0.0;
        if (h > 1e-13 * edge_len && std::abs(p0) > 1e-13 * edge_len) {
            const double num_p = p0 * lp;
            const double den_p = r0_sq + h * rp;
            const double num_m = p0 * lm;
            const double den_m = r0_sq + h * rm;
            beta = std::atan2(num_p, den_p) - std::atan2(num_m, den_m);
        }

        i_scalar += p0 * f2 - h * beta;
        const double f3 = 0.5 * (r0sq_f2 + rp * lp - rm * lm);
        i_vec += f3 * u_hat;
    }

    out.scalar_1_over_r = i_scalar;
    out.vector_rho_over_r = i_vec;
    return out;
}

Vec3 WiltonTriangleKernel::integrate_linear_over_r(const Vec3& obs_point,
                                                   const TrianglePatch& tri,
                                                   const Vec3& v_free) {
    const auto pot = integrate(obs_point, tri);
    return pot.vector_rho_over_r + (pot.r_proj - v_free) * pot.scalar_1_over_r;
}

// ============================================================================
// ThinWireKernel (Reduced kernel R_a = sqrt(|r - r'|^2 + a^2))
// ============================================================================

ThinWireKernel::LineMoments ThinWireKernel::integrate(const Vec3& obs_point,
                                                      const Vec3& p0,
                                                      const Vec3& p1,
                                                      double wire_radius) {
    const Vec3 d = p1 - p0;
    const double len = d.norm();
    const Vec3 t_hat = d / len;
    const Vec3 w0 = p0 - obs_point;
    const double s0 = dot(w0, t_hat);
    const double s1 = s0 + len;
    const double perp_sq = std::max(0.0, w0.norm_sq() - s0 * s0);
    const double rho_sq = perp_sq + wire_radius * wire_radius;

    const double r0 = std::sqrt(s0 * s0 + rho_sq);
    const double r1 = std::sqrt(s1 * s1 + rho_sq);
    const double log_term = safe_asinh_diff(s0, s1, r0, r1);

    LineMoments out;
    out.i0 = log_term / len;
    out.i1 = (r1 - r0 - s0 * log_term) / (len * len);
    return out;
}

// ============================================================================
// JunctionRayKernel (Analytical 1/R ray moments J0, J1, J2 on s in [0, 1])
// ============================================================================

JunctionRayKernel::RayMoments JunctionRayKernel::integrate(const Vec3& obs_point,
                                                           const Vec3& vertex_pos,
                                                           const Vec3& ray_q,
                                                           double radius_eff) {
    const double q_len = ray_q.norm();
    const Vec3 q_hat = ray_q / q_len;
    const Vec3 w = vertex_pos - obs_point;
    const double u0 = dot(w, q_hat);
    const double u1 = u0 + q_len;
    const double perp_sq = std::max(0.0, w.norm_sq() - u0 * u0);
    const double rho_sq = perp_sq + radius_eff * radius_eff;

    const double r0 = std::sqrt(u0 * u0 + rho_sq);
    const double r1 = std::sqrt(u1 * u1 + rho_sq);
    const double k0 = safe_asinh_diff(u0, u1, r0, r1);
    const double k1 = r1 - r0;
    const double k2 = 0.5 * (u1 * r1 - u0 * r0 - rho_sq * k0);

    RayMoments out;
    out.j0 = k0 / q_len;
    out.j1 = (k1 - u0 * k0) / (q_len * q_len);
    out.j2 = (k2 - 2.0 * u0 * k1 + u0 * u0 * k0) / (q_len * q_len * q_len);
    return out;
}

// ============================================================================
// GalerkinInteractionEngine
// ============================================================================

GalerkinInteractionEngine::GalerkinInteractionEngine(const BasisSpace& space,
                                                     const ThreeTermLaguerreBasis& temporal,
                                                     QuadratureOptions quad_opts)
    : space_(space),
      temporal_(temporal),
      opts_(quad_opts),
      tri_far_(TriangleQuadratureRule::create(quad_opts.tri_far_points)),
      tri_mid_(TriangleQuadratureRule::create(quad_opts.tri_mid_points)),
      tri_near_(TriangleQuadratureRule::create(quad_opts.tri_near_points)),
      tri_self_(TriangleQuadratureRule::create(quad_opts.tri_self_points)),
      wire_far_(quad_opts.wire_quad_order),
      wire_near_(quad_opts.wire_near_order),
      junc_radial_(quad_opts.junction_radial_order),
      junc_angle_(quad_opts.junction_angle_order) {
    build_quadrature_caches();
}

void GalerkinInteractionEngine::build_quadrature_caches() {
    const auto& mesh = space_.mesh();
    const std::size_t nt = mesh.num_triangles();
    const std::size_t nw = mesh.num_wires();

    auto fill_tri_cache = [&](const TriangleQuadratureRule& rule, std::vector<TriQuadCache>& cache) {
        cache.resize(nt);
        for (std::size_t t = 0; t < nt; ++t) {
            const auto& tri = mesh.triangles()[t];
            cache[t].pts.reserve(rule.size());
            cache[t].w_area.reserve(rule.size());
            for (const auto& s : rule.samples()) {
                cache[t].pts.push_back(tri.point_at_bary(s.bary));
                cache[t].w_area.push_back(s.weight * tri.area());
            }
        }
    };
    fill_tri_cache(tri_far_, tri_far_cache_);
    fill_tri_cache(tri_mid_, tri_mid_cache_);
    fill_tri_cache(tri_near_, tri_near_cache_);
    fill_tri_cache(tri_self_, tri_self_cache_);

    auto fill_wire_cache = [&](const GaussLegendreRule& rule, std::vector<WireQuadCache>& cache) {
        cache.resize(nw);
        for (std::size_t w = 0; w < nw; ++w) {
            const auto& seg = mesh.wires()[w];
            cache[w].pts.reserve(rule.size());
            cache[w].xi.reserve(rule.size());
            cache[w].w_len.reserve(rule.size());
            for (std::size_t q = 0; q < rule.size(); ++q) {
                const double xi = rule.nodes_01()[q];
                cache[w].pts.push_back(seg.point_at_param(xi));
                cache[w].xi.push_back(xi);
                cache[w].w_len.push_back(rule.weights_01()[q] * seg.length());
            }
        }
    };
    fill_wire_cache(wire_far_, wire_far_cache_);
    fill_wire_cache(wire_near_, wire_near_cache_);

    // Precompute graded Duffy polar samples for every wire-to-surface junction fan.
    const auto& jids = space_.junction_ids();
    junction_fan_cache_.resize(jids.size());
    for (std::size_t ji = 0; ji < jids.size(); ++ji) {
        const auto& junc = space_.as_junction(jids[ji]);
        auto& samples = junction_fan_cache_[ji];
        samples.reserve(junc.fan().size() * junc_radial_.size() * junc_angle_.size());
        for (const auto& ft : junc.fan()) {
            for (std::size_t ir = 0; ir < junc_radial_.size(); ++ir) {
                const double u = junc_radial_.nodes_01()[ir];
                const double s = u * u;
                const double ds = 2.0 * u * junc_radial_.weights_01()[ir];
                for (std::size_t it = 0; it < junc_angle_.size(); ++it) {
                    const double t_ang = junc_angle_.nodes_01()[it];
                    const double dt = junc_angle_.weights_01()[it];
                    const double w = ds * dt;
                    samples.push_back(JunctionFanSample{
                        junc.surface_point(ft, s, t_ang),
                        junc.eval_surface_dS(ft, s, t_ang) * w,
                        junc.divergence_surface_dS(ft, s, t_ang) * w});
                }
            }
        }
    }
}

int GalerkinInteractionEngine::classify_tri_pair(std::size_t p, std::size_t q) const noexcept {
    if (p == q) return 0;
    const auto& tp = space_.mesh().triangles()[p];
    const auto& tq = space_.mesh().triangles()[q];
    const double d = tp.centroid().distance_to(tq.centroid());
    const double ref = std::max(tp.diameter(), tq.diameter());
    if (d < opts_.near_distance_ratio * ref) return 0;
    if (d < opts_.mid_distance_ratio * ref) return 1;
    return 2;
}

int GalerkinInteractionEngine::classify_tri_wire(std::size_t tri_id,
                                                 std::size_t wire_id) const noexcept {
    const auto& tp = space_.mesh().triangles()[tri_id];
    const auto& wq = space_.mesh().wires()[wire_id];
    const double d = tp.centroid().distance_to(wq.midpoint());
    const double ref = std::max(tp.diameter(), wq.length());
    if (d < opts_.near_distance_ratio * ref) return 0;
    if (d < opts_.mid_distance_ratio * ref) return 1;
    return 2;
}

const GalerkinInteractionEngine::TriQuadCache& GalerkinInteractionEngine::tri_cache_for_tier(
    int tier, std::size_t tri_id) const noexcept {
    if (tier == 0) return tri_near_cache_[tri_id];
    if (tier == 1) return tri_mid_cache_[tri_id];
    return tri_far_cache_[tri_id];
}

bool GalerkinInteractionEngine::triangles_are_near(std::size_t p, std::size_t q) const noexcept {
    return classify_tri_pair(p, q) == 0;
}

bool GalerkinInteractionEngine::wires_are_near(std::size_t p, std::size_t q) const noexcept {
    if (p == q) return true;
    const auto& wp = space_.mesh().wires()[p];
    const auto& wq = space_.mesh().wires()[q];
    const double d = wp.midpoint().distance_to(wq.midpoint());
    const double ref = std::max(wp.length(), wq.length());
    return d < opts_.near_distance_ratio * ref;
}

bool GalerkinInteractionEngine::tri_wire_are_near(std::size_t tri_id,
                                                  std::size_t wire_id) const noexcept {
    return classify_tri_wire(tri_id, wire_id) == 0;
}

// ----------------------------------------------------------------------------
// Static instantaneous matrices alpha and beta [Eqs. (3.13a)-(3.13b), App. B]
// ----------------------------------------------------------------------------

void GalerkinInteractionEngine::assemble_static_matrices(linalg::DenseMatrix<Real>& alpha_out,
                                                         linalg::DenseMatrix<Real>& beta_out) const {
    const std::size_t n = space_.size();
    std::vector<double> alpha_acc(n * n, 0.0);
    std::vector<double> beta_acc(n * n, 0.0);

    assemble_tri_tri_static(alpha_acc, beta_acc);
    assemble_wire_wire_static(alpha_acc, beta_acc);
    assemble_tri_wire_static(alpha_acc, beta_acc);
    assemble_junction_tri_static(alpha_acc, beta_acc);
    assemble_junction_wire_static(alpha_acc, beta_acc);
    assemble_junction_junction_static(alpha_acc, beta_acc);

    alpha_out.resize(n, n, Real{0});
    beta_out.resize(n, n, Real{0});
    for (std::size_t m = 0; m < n; ++m) {
        for (std::size_t k = 0; k < n; ++k) {
            alpha_out(m, k) = static_cast<Real>(alpha_acc[m * n + k]);
            beta_out(m, k) = static_cast<Real>(beta_acc[m * n + k]);
        }
    }
    alpha_out.symmetrize();
    beta_out.symmetrize();
}

void GalerkinInteractionEngine::assemble_tri_tri_static(std::vector<double>& alpha,
                                                        std::vector<double>& beta) const {
    const auto& mesh = space_.mesh();
    const std::size_t nt = mesh.num_triangles();
    const std::size_t n = space_.size();

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (nt >= 8)
#endif
    for (std::size_t p = 0; p < nt; ++p) {
        const auto& rwgs_p = space_.rwgs_on_triangle(p);
        if (rwgs_p.empty()) continue;

        for (std::size_t q = p; q < nt; ++q) {
            const auto& rwgs_q = space_.rwgs_on_triangle(q);
            if (rwgs_q.empty()) continue;

            const int tier = classify_tri_pair(p, q);
            const bool near = (tier == 0);
            const auto& cache_p = (p == q) ? tri_self_cache_[p] : tri_cache_for_tier(tier, p);
            const auto& cache_q = (p == q) ? tri_self_cache_[q] : tri_cache_for_tier(tier, q);
            const auto& tri_q = mesh.triangles()[q];

            double local_a[3][3] = {{0.0}};
            double local_b[3][3] = {{0.0}};

            if (near) {
                // Exact Appendix B singularity extraction:
                //   exp(-sR/(2c)) / (4 pi R) = 1 / (4 pi R) [Wilton analytic]
                //                            + (exp(-sR/(2c)) - 1) / (4 pi R) [smooth quadrature]
                for (std::size_t a = 0; a < cache_p.pts.size(); ++a) {
                    const Vec3& r_obs = cache_p.pts[a];
                    const double wp = cache_p.w_area[a];
                    const auto wilton = WiltonTriangleKernel::integrate(r_obs, tri_q);

                    // Smooth Yukawa remainder integrated numerically over tri_q
                    double b_rem = 0.0;
                    Vec3 vec_rem[3];
                    for (std::size_t b = 0; b < cache_q.pts.size(); ++b) {
                        const Vec3& r_src = cache_q.pts[b];
                        const double wq = cache_q.w_area[b];
                        const double g_smooth = temporal_.eval_yukawa_smooth(r_obs.distance_to(r_src));
                        const double gw = g_smooth * wq;
                        b_rem += gw;
                        for (std::size_t iq = 0; iq < rwgs_q.size(); ++iq) {
                            const auto& rq = space_.as_rwg(rwgs_q[iq].basis_id);
                            vec_rem[iq] += rq.eval(r_src, rwgs_q[iq].is_plus) * gw;
                        }
                    }

                    const double scalar_inner = wilton.scalar_1_over_r * physics::kInvFourPi + b_rem;
                    for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
                        const auto& rp = space_.as_rwg(rwgs_p[ip].basis_id);
                        const Vec3 fm = rp.eval(r_obs, rwgs_p[ip].is_plus);
                        const double dm = rp.divergence(rwgs_p[ip].is_plus);

                        for (std::size_t iq = 0; iq < rwgs_q.size(); ++iq) {
                            const auto& rq = space_.as_rwg(rwgs_q[iq].basis_id);
                            const double dn = rq.divergence(rwgs_q[iq].is_plus);
                            const double scale_q =
                                rwgs_q[iq].is_plus ? (+rq.edge_length() / (2.0 * tri_q.area()))
                                                   : (-rq.edge_length() / (2.0 * tri_q.area()));
                            const Vec3 linear_int =
                                wilton.vector_rho_over_r +
                                (wilton.r_proj - rq.free_vertex(rwgs_q[iq].is_plus)) *
                                    wilton.scalar_1_over_r;
                            const Vec3 inner_vec =
                                linear_int * (scale_q * physics::kInvFourPi) + vec_rem[iq];

                            local_a[ip][iq] += wp * dot(fm, inner_vec);
                            local_b[ip][iq] += wp * dm * dn * scalar_inner;
                        }
                    }
                }
            } else {
                // Well-separated triangles: direct symmetric double quadrature
                for (std::size_t a = 0; a < cache_p.pts.size(); ++a) {
                    const Vec3& r_obs = cache_p.pts[a];
                    const double wp = cache_p.w_area[a];
                    for (std::size_t b = 0; b < cache_q.pts.size(); ++b) {
                        const Vec3& r_src = cache_q.pts[b];
                        const double w_pq = wp * cache_q.w_area[b] *
                                            temporal_.eval_instantaneous_kernel(
                                                r_obs.distance_to(r_src));
                        for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
                            const auto& rp = space_.as_rwg(rwgs_p[ip].basis_id);
                            const Vec3 fm = rp.eval(r_obs, rwgs_p[ip].is_plus);
                            const double dm = rp.divergence(rwgs_p[ip].is_plus);
                            for (std::size_t iq = 0; iq < rwgs_q.size(); ++iq) {
                                const auto& rq = space_.as_rwg(rwgs_q[iq].basis_id);
                                const Vec3 fn = rq.eval(r_src, rwgs_q[iq].is_plus);
                                const double dn = rq.divergence(rwgs_q[iq].is_plus);
                                local_a[ip][iq] += w_pq * dot(fm, fn);
                                local_b[ip][iq] += w_pq * dm * dn;
                            }
                        }
                    }
                }
            }

            // Scatter into global symmetric matrices (note: when p < q and m == n, both
            // (p, q) and (q, p) contribute to diagonal (m, m), handled cleanly by two updates).
            for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
                const std::size_t m = rwgs_p[ip].basis_id;
                for (std::size_t iq = 0; iq < rwgs_q.size(); ++iq) {
                    const std::size_t k = rwgs_q[iq].basis_id;
                    const double va = local_a[ip][iq];
                    const double vb = local_b[ip][iq];
#ifdef _OPENMP
#pragma omp atomic
#endif
                    alpha[m * n + k] += va;
#ifdef _OPENMP
#pragma omp atomic
#endif
                    beta[m * n + k] += vb;
                    if (p != q) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                        alpha[k * n + m] += va;
#ifdef _OPENMP
#pragma omp atomic
#endif
                        beta[k * n + m] += vb;
                    }
                }
            }
        }
    }
}

void GalerkinInteractionEngine::assemble_wire_wire_static(std::vector<double>& alpha,
                                                          std::vector<double>& beta) const {
    const auto& mesh = space_.mesh();
    const std::size_t nw = mesh.num_wires();
    const std::size_t n = space_.size();

    auto eval_wire_ref = [&](const BasisSpace::WireBasisRef& ref, const Vec3& r,
                             Vec3& f_val, double& div_val) {
        if (ref.is_junction) {
            const auto& junc = space_.as_junction(ref.basis_id);
            f_val = junc.eval_wire(r);
            div_val = junc.divergence_wire();
        } else {
            const auto& wb = space_.as_wire(ref.basis_id);
            f_val = wb.eval(r, ref.is_plus);
            div_val = wb.divergence(ref.is_plus);
        }
    };

    for (std::size_t p = 0; p < nw; ++p) {
        const auto& refs_p = space_.bases_on_wire(p);
        if (refs_p.empty()) continue;
        const auto& wp_seg = mesh.wires()[p];

        for (std::size_t q = p; q < nw; ++q) {
            const auto& refs_q = space_.bases_on_wire(q);
            if (refs_q.empty()) continue;
            const auto& wq_seg = mesh.wires()[q];

            const bool near = wires_are_near(p, q);
            const auto& cp = near ? wire_near_cache_[p] : wire_far_cache_[p];
            const auto& cq = near ? wire_near_cache_[q] : wire_far_cache_[q];
            const double a_eff = (p == q)
                                     ? wp_seg.radius()
                                     : std::sqrt(0.5 * (wp_seg.radius() * wp_seg.radius() +
                                                        wq_seg.radius() * wq_seg.radius()));
            const double a_sq = a_eff * a_eff;

            // Precompute linear endpoints f_q(xi=0) and f_q(xi=1) for analytical 1/R_a integration
            std::vector<Vec3> fq0(refs_q.size()), fq1(refs_q.size());
            std::vector<double> dq(refs_q.size());
            for (std::size_t iq = 0; iq < refs_q.size(); ++iq) {
                eval_wire_ref(refs_q[iq], wq_seg.start_point(), fq0[iq], dq[iq]);
                double dummy = 0.0;
                eval_wire_ref(refs_q[iq], wq_seg.end_point(), fq1[iq], dummy);
            }

            std::vector<double> loc_a(refs_p.size() * refs_q.size(), 0.0);
            std::vector<double> loc_b(refs_p.size() * refs_q.size(), 0.0);

            if (near) {
                for (std::size_t a = 0; a < cp.pts.size(); ++a) {
                    const Vec3& r_obs = cp.pts[a];
                    const double w_p = cp.w_len[a];
                    const auto line = ThinWireKernel::integrate(
                        r_obs, wq_seg.start_point(), wq_seg.end_point(), a_eff);

                    double b_rem = 0.0;
                    std::vector<Vec3> vec_rem(refs_q.size());
                    for (std::size_t b = 0; b < cq.pts.size(); ++b) {
                        const Vec3& r_src = cq.pts[b];
                        const double r_a = std::sqrt((r_obs - r_src).norm_sq() + a_sq);
                        const double gw = temporal_.eval_yukawa_smooth(r_a) * cq.w_len[b];
                        b_rem += gw;
                        for (std::size_t iq = 0; iq < refs_q.size(); ++iq) {
                            const Vec3 fn = fq0[iq] + cq.xi[b] * (fq1[iq] - fq0[iq]);
                            vec_rem[iq] += fn * gw;
                        }
                    }

                    const double inner_scalar =
                        (wq_seg.length() * line.i0) * physics::kInvFourPi + b_rem;
                    for (std::size_t ip = 0; ip < refs_p.size(); ++ip) {
                        Vec3 fm;
                        double dm = 0.0;
                        eval_wire_ref(refs_p[ip], r_obs, fm, dm);
                        for (std::size_t iq = 0; iq < refs_q.size(); ++iq) {
                            const Vec3 inner_vec =
                                (fq0[iq] * line.i0 + (fq1[iq] - fq0[iq]) * line.i1) *
                                    (wq_seg.length() * physics::kInvFourPi) +
                                vec_rem[iq];
                            loc_a[ip * refs_q.size() + iq] += w_p * dot(fm, inner_vec);
                            loc_b[ip * refs_q.size() + iq] += w_p * dm * dq[iq] * inner_scalar;
                        }
                    }
                }
            } else {
                for (std::size_t a = 0; a < cp.pts.size(); ++a) {
                    const Vec3& r_obs = cp.pts[a];
                    const double w_p = cp.w_len[a];
                    for (std::size_t b = 0; b < cq.pts.size(); ++b) {
                        const Vec3& r_src = cq.pts[b];
                        const double r_a = std::sqrt((r_obs - r_src).norm_sq() + a_sq);
                        const double w_pq = w_p * cq.w_len[b] *
                                            temporal_.eval_instantaneous_kernel(r_a);
                        for (std::size_t ip = 0; ip < refs_p.size(); ++ip) {
                            Vec3 fm;
                            double dm = 0.0;
                            eval_wire_ref(refs_p[ip], r_obs, fm, dm);
                            for (std::size_t iq = 0; iq < refs_q.size(); ++iq) {
                                const Vec3 fn = fq0[iq] + cq.xi[b] * (fq1[iq] - fq0[iq]);
                                loc_a[ip * refs_q.size() + iq] += w_pq * dot(fm, fn);
                                loc_b[ip * refs_q.size() + iq] += w_pq * dm * dq[iq];
                            }
                        }
                    }
                }
            }

            for (std::size_t ip = 0; ip < refs_p.size(); ++ip) {
                const std::size_t m = refs_p[ip].basis_id;
                for (std::size_t iq = 0; iq < refs_q.size(); ++iq) {
                    const std::size_t k = refs_q[iq].basis_id;
                    const double va = loc_a[ip * refs_q.size() + iq];
                    const double vb = loc_b[ip * refs_q.size() + iq];
                    alpha[m * n + k] += va;
                    beta[m * n + k] += vb;
                    if (p != q) {
                        alpha[k * n + m] += va;
                        beta[k * n + m] += vb;
                    }
                }
            }
        }
    }
}

void GalerkinInteractionEngine::assemble_tri_wire_static(std::vector<double>& alpha,
                                                         std::vector<double>& beta) const {
    const auto& mesh = space_.mesh();
    const std::size_t nt = mesh.num_triangles();
    const std::size_t nw = mesh.num_wires();
    const std::size_t n = space_.size();
    if (nt == 0 || nw == 0) return;

    auto eval_wire_ref = [&](const BasisSpace::WireBasisRef& ref, const Vec3& r,
                             Vec3& f_val, double& div_val) {
        if (ref.is_junction) {
            const auto& junc = space_.as_junction(ref.basis_id);
            f_val = junc.eval_wire(r);
            div_val = junc.divergence_wire();
        } else {
            const auto& wb = space_.as_wire(ref.basis_id);
            f_val = wb.eval(r, ref.is_plus);
            div_val = wb.divergence(ref.is_plus);
        }
    };

    for (std::size_t t = 0; t < nt; ++t) {
        const auto& rwgs = space_.rwgs_on_triangle(t);
        if (rwgs.empty()) continue;

        for (std::size_t w = 0; w < nw; ++w) {
            const auto& wrefs = space_.bases_on_wire(w);
            if (wrefs.empty()) continue;

            const auto& wseg = mesh.wires()[w];
            const int tier = classify_tri_wire(t, w);
            const bool near = (tier == 0);
            const auto& ct = tri_cache_for_tier(tier, t);
            const auto& cw = near ? wire_near_cache_[w] : wire_far_cache_[w];
            const double a_w = wseg.radius();
            const double a_sq = a_w * a_w;

            std::vector<Vec3> fw0(wrefs.size()), fw1(wrefs.size());
            std::vector<double> dw(wrefs.size());
            for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                eval_wire_ref(wrefs[iw], wseg.start_point(), fw0[iw], dw[iw]);
                double dummy = 0.0;
                eval_wire_ref(wrefs[iw], wseg.end_point(), fw1[iw], dummy);
            }

            std::vector<double> loc_a(rwgs.size() * wrefs.size(), 0.0);
            std::vector<double> loc_b(rwgs.size() * wrefs.size(), 0.0);

            if (near) {
                for (std::size_t a = 0; a < ct.pts.size(); ++a) {
                    const Vec3& r_obs = ct.pts[a];
                    const double wt = ct.w_area[a];
                    const auto line = ThinWireKernel::integrate(
                        r_obs, wseg.start_point(), wseg.end_point(), a_w);

                    double b_rem = 0.0;
                    std::vector<Vec3> vec_rem(wrefs.size());
                    for (std::size_t b = 0; b < cw.pts.size(); ++b) {
                        const double r_a = std::sqrt((r_obs - cw.pts[b]).norm_sq() + a_sq);
                        const double gw = temporal_.eval_yukawa_smooth(r_a) * cw.w_len[b];
                        b_rem += gw;
                        for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                            const Vec3 fn = fw0[iw] + cw.xi[b] * (fw1[iw] - fw0[iw]);
                            vec_rem[iw] += fn * gw;
                        }
                    }

                    const double inner_scalar =
                        (wseg.length() * line.i0) * physics::kInvFourPi + b_rem;
                    for (std::size_t it = 0; it < rwgs.size(); ++it) {
                        const auto& rp = space_.as_rwg(rwgs[it].basis_id);
                        const Vec3 fm = rp.eval(r_obs, rwgs[it].is_plus);
                        const double dm = rp.divergence(rwgs[it].is_plus);
                        for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                            const Vec3 inner_vec =
                                (fw0[iw] * line.i0 + (fw1[iw] - fw0[iw]) * line.i1) *
                                    (wseg.length() * physics::kInvFourPi) +
                                vec_rem[iw];
                            loc_a[it * wrefs.size() + iw] += wt * dot(fm, inner_vec);
                            loc_b[it * wrefs.size() + iw] += wt * dm * dw[iw] * inner_scalar;
                        }
                    }
                }
            } else {
                for (std::size_t a = 0; a < ct.pts.size(); ++a) {
                    const Vec3& r_obs = ct.pts[a];
                    const double wt = ct.w_area[a];
                    for (std::size_t b = 0; b < cw.pts.size(); ++b) {
                        const double r_a = std::sqrt((r_obs - cw.pts[b]).norm_sq() + a_sq);
                        const double w_tw = wt * cw.w_len[b] *
                                            temporal_.eval_instantaneous_kernel(r_a);
                        for (std::size_t it = 0; it < rwgs.size(); ++it) {
                            const auto& rp = space_.as_rwg(rwgs[it].basis_id);
                            const Vec3 fm = rp.eval(r_obs, rwgs[it].is_plus);
                            const double dm = rp.divergence(rwgs[it].is_plus);
                            for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                                const Vec3 fn = fw0[iw] + cw.xi[b] * (fw1[iw] - fw0[iw]);
                                loc_a[it * wrefs.size() + iw] += w_tw * dot(fm, fn);
                                loc_b[it * wrefs.size() + iw] += w_tw * dm * dw[iw];
                            }
                        }
                    }
                }
            }

            for (std::size_t it = 0; it < rwgs.size(); ++it) {
                const std::size_t m = rwgs[it].basis_id;
                for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                    const std::size_t k = wrefs[iw].basis_id;
                    const double va = loc_a[it * wrefs.size() + iw];
                    const double vb = loc_b[it * wrefs.size() + iw];
                    alpha[m * n + k] += va;
                    beta[m * n + k] += vb;
                    alpha[k * n + m] += va;
                    beta[k * n + m] += vb;
                }
            }
        }
    }
}

void GalerkinInteractionEngine::assemble_junction_tri_static(std::vector<double>& alpha,
                                                             std::vector<double>& beta) const {
    const auto& mesh = space_.mesh();
    const auto& jids = space_.junction_ids();
    const std::size_t nt = mesh.num_triangles();
    const std::size_t n = space_.size();
    if (jids.empty() || nt == 0) return;

    for (std::size_t ji = 0; ji < jids.size(); ++ji) {
        const std::size_t j_basis = jids[ji];
        const auto& junc = space_.as_junction(j_basis);
        const auto& jsamples = junction_fan_cache_[ji];

        for (std::size_t t = 0; t < nt; ++t) {
            const auto& rwgs = space_.rwgs_on_triangle(t);
            if (rwgs.empty()) continue;

            const auto& tri_q = mesh.triangles()[t];
            // Check whether triangle t is part of or close to the junction fan.
            bool near = false;
            for (const auto& ft : junc.fan()) {
                if (ft.tri_id == t || triangles_are_near(ft.tri_id, t)) {
                    near = true;
                    break;
                }
            }
            const auto& cq = near ? tri_near_cache_[t] : tri_far_cache_[t];

            double loc_a[3] = {0.0, 0.0, 0.0};
            double loc_b[3] = {0.0, 0.0, 0.0};

            if (near) {
                // Analytical Wilton 1/R on target triangle + smooth Yukawa remainder
                for (const auto& js : jsamples) {
                    const auto wilton = WiltonTriangleKernel::integrate(js.pos, tri_q);
                    double b_rem = 0.0;
                    Vec3 vec_rem[3];
                    for (std::size_t b = 0; b < cq.pts.size(); ++b) {
                        const double gw =
                            temporal_.eval_yukawa_smooth(js.pos.distance_to(cq.pts[b])) *
                            cq.w_area[b];
                        b_rem += gw;
                        for (std::size_t ir = 0; ir < rwgs.size(); ++ir) {
                            const auto& rq = space_.as_rwg(rwgs[ir].basis_id);
                            vec_rem[ir] += rq.eval(cq.pts[b], rwgs[ir].is_plus) * gw;
                        }
                    }

                    const double inner_scalar =
                        wilton.scalar_1_over_r * physics::kInvFourPi + b_rem;
                    for (std::size_t ir = 0; ir < rwgs.size(); ++ir) {
                        const auto& rq = space_.as_rwg(rwgs[ir].basis_id);
                        const double scale_q =
                            rwgs[ir].is_plus ? (+rq.edge_length() / (2.0 * tri_q.area()))
                                             : (-rq.edge_length() / (2.0 * tri_q.area()));
                        const Vec3 lin_int =
                            wilton.vector_rho_over_r +
                            (wilton.r_proj - rq.free_vertex(rwgs[ir].is_plus)) *
                                wilton.scalar_1_over_r;
                        const Vec3 inner_vec =
                            lin_int * (scale_q * physics::kInvFourPi) + vec_rem[ir];

                        loc_a[ir] += dot(js.f_dS, inner_vec);
                        loc_b[ir] += js.div_dS * rq.divergence(rwgs[ir].is_plus) * inner_scalar;
                    }
                }
            } else {
                for (const auto& js : jsamples) {
                    for (std::size_t b = 0; b < cq.pts.size(); ++b) {
                        const double gw =
                            temporal_.eval_instantaneous_kernel(js.pos.distance_to(cq.pts[b])) *
                            cq.w_area[b];
                        for (std::size_t ir = 0; ir < rwgs.size(); ++ir) {
                            const auto& rq = space_.as_rwg(rwgs[ir].basis_id);
                            loc_a[ir] += dot(js.f_dS, rq.eval(cq.pts[b], rwgs[ir].is_plus)) * gw;
                            loc_b[ir] += js.div_dS * rq.divergence(rwgs[ir].is_plus) * gw;
                        }
                    }
                }
            }

            for (std::size_t ir = 0; ir < rwgs.size(); ++ir) {
                const std::size_t k = rwgs[ir].basis_id;
                alpha[j_basis * n + k] += loc_a[ir];
                beta[j_basis * n + k] += loc_b[ir];
                alpha[k * n + j_basis] += loc_a[ir];
                beta[k * n + j_basis] += loc_b[ir];
            }
        }
    }
}

void GalerkinInteractionEngine::assemble_junction_wire_static(std::vector<double>& alpha,
                                                              std::vector<double>& beta) const {
    const auto& mesh = space_.mesh();
    const auto& jids = space_.junction_ids();
    const std::size_t nw = mesh.num_wires();
    const std::size_t n = space_.size();
    if (jids.empty() || nw == 0) return;

    auto eval_wire_ref = [&](const BasisSpace::WireBasisRef& ref, const Vec3& r,
                             Vec3& f_val, double& div_val) {
        if (ref.is_junction) {
            const auto& junc = space_.as_junction(ref.basis_id);
            f_val = junc.eval_wire(r);
            div_val = junc.divergence_wire();
        } else {
            const auto& wb = space_.as_wire(ref.basis_id);
            f_val = wb.eval(r, ref.is_plus);
            div_val = wb.divergence(ref.is_plus);
        }
    };

    for (std::size_t ji = 0; ji < jids.size(); ++ji) {
        const std::size_t j_basis = jids[ji];
        const auto& jsamples = junction_fan_cache_[ji];

        for (std::size_t w = 0; w < nw; ++w) {
            const auto& wrefs = space_.bases_on_wire(w);
            if (wrefs.empty()) continue;
            const auto& wseg = mesh.wires()[w];
            const auto& cw = wire_near_cache_[w];
            const double a_w = wseg.radius();
            const double a_sq = a_w * a_w;

            std::vector<Vec3> fw0(wrefs.size()), fw1(wrefs.size());
            std::vector<double> dw(wrefs.size());
            for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                eval_wire_ref(wrefs[iw], wseg.start_point(), fw0[iw], dw[iw]);
                double dummy = 0.0;
                eval_wire_ref(wrefs[iw], wseg.end_point(), fw1[iw], dummy);
            }

            std::vector<double> loc_a(wrefs.size(), 0.0);
            std::vector<double> loc_b(wrefs.size(), 0.0);

            // Always use exact analytical thin-wire 1/R_a integration + smooth Yukawa remainder
            // so attached wires meeting right at v_J are resolved cleanly.
            for (const auto& js : jsamples) {
                const auto line = ThinWireKernel::integrate(
                    js.pos, wseg.start_point(), wseg.end_point(), a_w);
                double b_rem = 0.0;
                std::vector<Vec3> vec_rem(wrefs.size());
                for (std::size_t b = 0; b < cw.pts.size(); ++b) {
                    const double r_a = std::sqrt((js.pos - cw.pts[b]).norm_sq() + a_sq);
                    const double gw = temporal_.eval_yukawa_smooth(r_a) * cw.w_len[b];
                    b_rem += gw;
                    for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                        const Vec3 fn = fw0[iw] + cw.xi[b] * (fw1[iw] - fw0[iw]);
                        vec_rem[iw] += fn * gw;
                    }
                }
                const double inner_scalar =
                    (wseg.length() * line.i0) * physics::kInvFourPi + b_rem;
                for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                    const Vec3 inner_vec =
                        (fw0[iw] * line.i0 + (fw1[iw] - fw0[iw]) * line.i1) *
                            (wseg.length() * physics::kInvFourPi) +
                        vec_rem[iw];
                    loc_a[iw] += dot(js.f_dS, inner_vec);
                    loc_b[iw] += js.div_dS * dw[iw] * inner_scalar;
                }
            }

            for (std::size_t iw = 0; iw < wrefs.size(); ++iw) {
                const std::size_t k = wrefs[iw].basis_id;
                // Note: if k == j_basis (wire half-segment of the SAME junction!),
                // both (Jsurf, Jwire) and (Jwire, Jsurf) contribute to diagonal (j_basis, j_basis)!
                alpha[j_basis * n + k] += loc_a[iw];
                beta[j_basis * n + k] += loc_b[iw];
                alpha[k * n + j_basis] += loc_a[iw];
                beta[k * n + j_basis] += loc_b[iw];
            }
        }
    }
}

void GalerkinInteractionEngine::assemble_junction_junction_static(
    std::vector<double>& alpha,
    std::vector<double>& beta) const {
    const auto& jids = space_.junction_ids();
    const std::size_t n = space_.size();
    if (jids.empty()) return;

    for (std::size_t p = 0; p < jids.size(); ++p) {
        const std::size_t jp = jids[p];
        const auto& junc_p = space_.as_junction(jp);

        for (std::size_t q = p; q < jids.size(); ++q) {
            const std::size_t jq = jids[q];
            const auto& junc_q = space_.as_junction(jq);

            double va = 0.0;
            double vb = 0.0;

            if (junc_p.vertex_id() == junc_q.vertex_id()) {
                // Coincident attachment vertex (including self-interaction p == q):
                // Evaluate static 1/R analytically along every source Duffy ray s2 in [0, 1],
                // with quadratic split-angle grading around t2 = t1 on identical fan triangles
                // (k1 == k2) to eliminate the logarithmic ln|t2 - t1| singularity, plus
                // smooth Yukawa remainder quadrature.
                const double theta_q = junc_q.total_angle();

                for (std::size_t k1 = 0; k1 < junc_p.fan().size(); ++k1) {
                    const auto& ft1 = junc_p.fan()[k1];
                    for (std::size_t ir1 = 0; ir1 < junc_radial_.size(); ++ir1) {
                        const double u1 = junc_radial_.nodes_01()[ir1];
                        const double s1 = u1 * u1;
                        const double ds1 = 2.0 * u1 * junc_radial_.weights_01()[ir1];
                        for (std::size_t it1 = 0; it1 < junc_angle_.size(); ++it1) {
                            const double t1 = junc_angle_.nodes_01()[it1];
                            const double dt1 = junc_angle_.weights_01()[it1];
                            const Vec3 r1 = junc_p.surface_point(ft1, s1, t1);
                            const Vec3 f1_dS = junc_p.eval_surface_dS(ft1, s1, t1) * (ds1 * dt1);
                            const double d1_dS =
                                junc_p.divergence_surface_dS(ft1, s1, t1) * (ds1 * dt1);

                            for (std::size_t k2 = 0; k2 < junc_q.fan().size(); ++k2) {
                                const auto& ft2 = junc_q.fan()[k2];
                                const double c_vec = -(2.0 * ft2.area / theta_q);
                                const double c_div = +(4.0 * ft2.area / theta_q);

                                auto accum_ray = [&](double t2, double w_t2) {
                                    const Vec3 q2 = junc_q.ray_vector(ft2, t2);
                                    const double q2_sq = q2.norm_sq();
                                    const auto rm = JunctionRayKernel::integrate(
                                        r1, junc_q.vertex_pos(), q2, 0.0);
                                    // Analytical 1/(4 pi R) along ray s2 in [0, 1]
                                    const Vec3 vec_1r =
                                        q2 * (c_vec / q2_sq * (rm.j0 - rm.j2) * physics::kInvFourPi);
                                    const double div_1r =
                                        (c_div / q2_sq) * rm.j1 * physics::kInvFourPi;
                                    va += w_t2 * dot(f1_dS, vec_1r);
                                    vb += w_t2 * d1_dS * div_1r;
                                };

                                if (ft1.tri_id == ft2.tri_id) {
                                    // Split [0, 1] at t1 with quadratic grading t2 = t1 - t1*v^2
                                    // and t2 = t1 + (1 - t1)*v^2
                                    for (std::size_t iv = 0; iv < junc_angle_.size(); ++iv) {
                                        const double v = junc_angle_.nodes_01()[iv];
                                        const double wv = junc_angle_.weights_01()[iv];
                                        if (t1 > 0.0) {
                                            accum_ray(t1 * (1.0 - v * v), 2.0 * t1 * v * wv);
                                        }
                                        if (t1 < 1.0) {
                                            accum_ray(t1 + (1.0 - t1) * v * v,
                                                      2.0 * (1.0 - t1) * v * wv);
                                        }
                                    }
                                } else {
                                    for (std::size_t it2 = 0; it2 < junc_angle_.size(); ++it2) {
                                        accum_ray(junc_angle_.nodes_01()[it2],
                                                  junc_angle_.weights_01()[it2]);
                                    }
                                }
                            }
                        }
                    }
                }

                // Add smooth Yukawa remainder (exp(-sR/(2c)) - 1) / (4 pi R)
                const auto& sp = junction_fan_cache_[p];
                const auto& sq = junction_fan_cache_[q];
                for (const auto& a : sp) {
                    for (const auto& b : sq) {
                        const double g_sm = temporal_.eval_yukawa_smooth(a.pos.distance_to(b.pos));
                        va += dot(a.f_dS, b.f_dS) * g_sm;
                        vb += a.div_dS * b.div_dS * g_sm;
                    }
                }
            } else {
                // Distinct junction attachment vertices: smooth direct double quadrature
                // (or ray-analytic if their fans touch).
                const auto& sp = junction_fan_cache_[p];
                const auto& sq = junction_fan_cache_[q];
                for (const auto& a : sp) {
                    for (const auto& b : sq) {
                        const double dist = a.pos.distance_to(b.pos);
                        const double g = (dist > 1e-12) ? temporal_.eval_instantaneous_kernel(dist)
                                                        : temporal_.eval_yukawa_smooth(0.0);
                        va += dot(a.f_dS, b.f_dS) * g;
                        vb += a.div_dS * b.div_dS * g;
                    }
                }
            }

            alpha[jp * n + jq] += va;
            beta[jp * n + jq] += vb;
            if (p != q) {
                alpha[jq * n + jp] += va;
                beta[jq * n + jp] += vb;
            }
        }
    }
}

// ============================================================================
// Persistent 3-Tier Triangle-Triangle Marching Accelerator (CPU SIMD + CUDA)
// ============================================================================

namespace {

#if LINALG_USE_FLOAT
constexpr Real kMarchDirectXMax = 140.0f;
constexpr Real kMarchCutoffPad = 60.0f;
constexpr Real kMarchSmallXTol = 1e-2f;
constexpr Real kMarchLogUnderflow = -85.0f;
constexpr Real kMarchRescaleBig = 1e25f;
constexpr Real kMarchRescaleSmall = 1e-25f;
constexpr Real kMarchRescaleLog = 57.56462732485114f;
#else
constexpr Real kMarchDirectXMax = 1200.0;
constexpr Real kMarchCutoffPad = 140.0;
constexpr Real kMarchSmallXTol = 1e-5;
constexpr Real kMarchLogUnderflow = -745.0;
constexpr Real kMarchRescaleBig = 1e150;
constexpr Real kMarchRescaleSmall = 1e-150;
constexpr Real kMarchRescaleLog = 345.38776394910684;
#endif

inline void accum_lag_pair_qmaj(
    Real R, Real s, int i, Real weight,
    const Real* Ex_pt, const Real* Ey_pt, const Real* Ez_pt,
    const Real* D_q,
    const Real* inv_k, const Real* c1_k, const Real* c2_k,
    Real& Wx_acc, Real& Wy_acc, Real& Wz_acc, Real& S_acc) noexcept {
    const Real c0 = static_cast<Real>(physics::kSpeedOfLight);
    const Real four_pi = static_cast<Real>(physics::kFourPi);
    const Real x = (s / c0) * R;
    Real wx = Real{0}, wy = Real{0}, wz = Real{0}, sc = Real{0};

    if (x < kMarchSmallXTol) {
        const Real c = -s / (four_pi * c0);
        Real r0 = std::exp(Real{-0.5} * x);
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
    } else if (x <= Real{4} * static_cast<Real>(i) + kMarchCutoffPad) {
        const Real inv_4piR = Real{1} / (four_pi * R);
        if (x <= kMarchDirectXMax) {
            Real p0 = std::exp(Real{-0.5} * x);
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
            Real phi_prev = (log_scale > kMarchLogUnderflow) ? p0 * std::exp(log_scale) : Real{0};
            Real phi_curr = (log_scale > kMarchLogUnderflow) ? p1 * std::exp(log_scale) : Real{0};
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
                const Real mag = std::abs(p2);
                if (mag > kMarchRescaleBig) {
                    p1 *= kMarchRescaleSmall;
                    p2 *= kMarchRescaleSmall;
                    log_scale += kMarchRescaleLog;
                } else if (mag > Real{0} && mag < kMarchRescaleSmall) {
                    p1 *= kMarchRescaleBig;
                    p2 *= kMarchRescaleBig;
                    log_scale -= kMarchRescaleLog;
                }
                const Real phi_next =
                    (log_scale > kMarchLogUnderflow) ? p2 * std::exp(log_scale) : Real{0};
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

    Wx_acc += weight * wx;
    Wy_acc += weight * wy;
    Wz_acc += weight * wz;
    S_acc += weight * sc;
}

inline void accum_lag_8obs_1src(
    int i,
    const Real x_arr[8], const Real inv4piR_w[8],
    const Real* Ex_pt, const Real* Ey_pt, const Real* Ez_pt,
    const Real* D_q,
    const Real* inv_k, const Real* c1_k, const Real* c2_k,
    Real wx[8], Real wy[8], Real wz[8], Real sc[8]) noexcept {
    Real p0[8], p1[8];
    {
        const int j = i - 1;
        const Real e0x = Ex_pt[j], e0y = Ey_pt[j], e0z = Ez_pt[j], d0 = D_q[j];
        for (int l = 0; l < 8; ++l) {
            const Real xl = x_arr[l];
            const Real e0 = std::exp(Real{-0.5} * xl);
            const Real e1 = (Real{1} - xl) * e0;
            const Real g1 = (e1 - e0) * inv4piR_w[l];
            p0[l] = e0;
            p1[l] = e1;
            wx[l] += g1 * e0x;
            wy[l] += g1 * e0y;
            wz[l] += g1 * e0z;
            sc[l] += g1 * d0;
        }
    }

    for (int k = 2; k <= i; ++k) {
        const Real a1 = c1_k[k];
        const Real a2 = c2_k[k];
        const Real ik = inv_k[k];
        const int j = i - k;
        const Real exj = Ex_pt[j];
        const Real eyj = Ey_pt[j];
        const Real ezj = Ez_pt[j];
        const Real dj = D_q[j];

#ifdef _OPENMP
#pragma omp simd
#endif
        for (int l = 0; l < 8; ++l) {
            const Real p2 = (a1 - x_arr[l] * ik) * p1[l] - a2 * p0[l];
            const Real gk = (p2 - p1[l]) * inv4piR_w[l];
            wx[l] += gk * exj;
            wy[l] += gk * eyj;
            wz[l] += gk * ezj;
            sc[l] += gk * dj;
            p0[l] = p1[l];
            p1[l] = p2;
        }
    }
}

}  // namespace

GalerkinInteractionEngine::TriangleMarchState::TriangleMarchState(
    const GalerkinInteractionEngine& engine,
    std::size_t max_degree,
    bool use_cuda)
    : engine_(engine),
      num_tris_(engine.space_.mesh().num_triangles()),
      max_degree_(max_degree),
      deg_count_(max_degree + 1),
      scale_s_(static_cast<Real>(engine.temporal_.scale_s())),
      far_ratio_(static_cast<Real>(
          std::max(engine.opts_.mid_distance_ratio, engine.opts_.near_distance_ratio))) {
    if (num_tris_ == 0 || engine.space_.num_rwg() == 0) {
        return;
    }

    const auto& mesh = engine_.space_.mesh();
    tri_cx_.resize(num_tris_);
    tri_cy_.resize(num_tris_);
    tri_cz_.resize(num_tris_);
    tri_h_.resize(num_tris_);
    tri_has_rwg_.resize(num_tris_);
    for (std::size_t t = 0; t < num_tris_; ++t) {
        const auto& tri = mesh.triangles()[t];
        tri_cx_[t] = static_cast<Real>(tri.centroid().x);
        tri_cy_[t] = static_cast<Real>(tri.centroid().y);
        tri_cz_[t] = static_cast<Real>(tri.centroid().z);
        tri_h_[t] = static_cast<Real>(tri.diameter());
        tri_has_rwg_[t] = engine_.space_.rwgs_on_triangle(t).empty() ? 0u : 1u;
    }

    const std::array<const std::vector<TriQuadCache>*, 3> caches = {
        &engine_.tri_near_cache_, &engine_.tri_mid_cache_, &engine_.tri_far_cache_};
    for (int tier = 0; tier < 3; ++tier) {
        const auto& tc = *caches[tier];
        const int nq = static_cast<int>(tc[0].pts.size());
        n_pts_[tier] = nq;
        q_total_[tier] = num_tris_ * static_cast<std::size_t>(nq);
        pos_x_[tier].resize(q_total_[tier]);
        pos_y_[tier].resize(q_total_[tier]);
        pos_z_[tier].resize(q_total_[tier]);
        aw_[tier].resize(q_total_[tier]);
        for (std::size_t t = 0; t < num_tris_; ++t) {
            const std::size_t base = t * static_cast<std::size_t>(nq);
            for (int q = 0; q < nq; ++q) {
                const std::size_t idx = base + static_cast<std::size_t>(q);
                pos_x_[tier][idx] = static_cast<Real>(tc[t].pts[q].x);
                pos_y_[tier][idx] = static_cast<Real>(tc[t].pts[q].y);
                pos_z_[tier][idx] = static_cast<Real>(tc[t].pts[q].z);
                aw_[tier][idx] = static_cast<Real>(tc[t].w_area[q]);
            }
        }
        ex_[tier].assign(q_total_[tier] * deg_count_, Real{0});
        ey_[tier].assign(q_total_[tier] * deg_count_, Real{0});
        ez_[tier].assign(q_total_[tier] * deg_count_, Real{0});
    }
    d_tri_.assign(num_tris_ * deg_count_, Real{0});

    far_wx_.assign(q_total_[2], Real{0});
    far_wy_.assign(q_total_[2], Real{0});
    far_wz_.assign(q_total_[2], Real{0});
    far_s_.assign(q_total_[2], Real{0});

    // Build CSR neighbor lists for Tier 0 (near) and Tier 1 (mid).
    near_ptr_.assign(num_tris_ + 1, 0u);
    mid_ptr_.assign(num_tris_ + 1, 0u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (num_tris_ >= 16)
#endif
    for (std::size_t p = 0; p < num_tris_; ++p) {
        if (!tri_has_rwg_[p]) continue;
        std::uint32_t cn = 0, cm = 0;
        for (std::size_t q = 0; q < num_tris_; ++q) {
            if (!tri_has_rwg_[q]) continue;
            const int tier = engine_.classify_tri_pair(p, q);
            if (tier == 0) ++cn;
            else if (tier == 1) ++cm;
        }
        near_ptr_[p + 1] = cn;
        mid_ptr_[p + 1] = cm;
    }
    for (std::size_t p = 0; p < num_tris_; ++p) {
        near_ptr_[p + 1] += near_ptr_[p];
        mid_ptr_[p + 1] += mid_ptr_[p];
    }
    near_idx_.resize(near_ptr_[num_tris_]);
    mid_idx_.resize(mid_ptr_[num_tris_]);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (num_tris_ >= 16)
#endif
    for (std::size_t p = 0; p < num_tris_; ++p) {
        if (!tri_has_rwg_[p]) continue;
        std::uint32_t kn = near_ptr_[p];
        std::uint32_t km = mid_ptr_[p];
        for (std::size_t q = 0; q < num_tris_; ++q) {
            if (!tri_has_rwg_[q]) continue;
            const int tier = engine_.classify_tri_pair(p, q);
            if (tier == 0) near_idx_[kn++] = static_cast<std::uint32_t>(q);
            else if (tier == 1) mid_idx_[km++] = static_cast<std::uint32_t>(q);
        }
    }

    // Precompute division-free Laguerre recurrence coefficients.
    inv_k_.assign(deg_count_, Real{0});
    c1_k_.assign(deg_count_, Real{0});
    c2_k_.assign(deg_count_, Real{0});
    for (std::size_t k = 1; k <= max_degree_; ++k) {
        const double dk = static_cast<double>(k);
        inv_k_[k] = static_cast<Real>(1.0 / dk);
        c1_k_[k] = static_cast<Real>((2.0 * dk - 1.0) / dk);
        c2_k_[k] = static_cast<Real>((dk - 1.0) / dk);
    }

#ifdef LINALG_HAVE_CUDA
    if (use_cuda && max_degree_ > 0) {
        try {
            CudaTriangleMarcher::InitData init;
            init.num_tris = num_tris_;
            init.max_degree = max_degree_;
            init.scale_s = scale_s_;
            init.far_ratio = far_ratio_;
            init.n_pts = n_pts_;
            for (int t = 0; t < 3; ++t) {
                init.pos_x[t] = pos_x_[t].data();
                init.pos_y[t] = pos_y_[t].data();
                init.pos_z[t] = pos_z_[t].data();
                init.aw[t] = aw_[t].data();
            }
            init.tri_cx = tri_cx_.data();
            init.tri_cy = tri_cy_.data();
            init.tri_cz = tri_cz_.data();
            init.tri_h = tri_h_.data();
            init.tri_has_rwg = tri_has_rwg_.data();
            init.near_ptr = near_ptr_.data();
            init.near_idx = near_idx_.empty() ? nullptr : near_idx_.data();
            init.nnz_near = near_idx_.size();
            init.mid_ptr = mid_ptr_.data();
            init.mid_idx = mid_idx_.empty() ? nullptr : mid_idx_.data();
            init.nnz_mid = mid_idx_.size();

            cuda_marcher_ = std::make_unique<CudaTriangleMarcher>(init);
            slice_d_.assign(num_tris_, Real{0});
            for (int t = 0; t < 3; ++t) {
                slice_ex_[t].assign(q_total_[t], Real{0});
                slice_ey_[t].assign(q_total_[t], Real{0});
                slice_ez_[t].assign(q_total_[t], Real{0});
                gpu_wx_[t].assign(q_total_[t], Real{0});
                gpu_wy_[t].assign(q_total_[t], Real{0});
                gpu_wz_[t].assign(q_total_[t], Real{0});
                gpu_s_[t].assign(q_total_[t], Real{0});
            }
        } catch (...) {
            cuda_marcher_.reset();
        }
    }
#else
    (void)use_cuda;
#endif
}

GalerkinInteractionEngine::TriangleMarchState::~TriangleMarchState() = default;

void GalerkinInteractionEngine::TriangleMarchState::push_degree(
    std::size_t deg_j,
    const std::vector<double>& e_cur,
    const std::vector<double>& d_cur) {
    if (num_tris_ == 0 || engine_.space_.num_rwg() == 0) return;

    const std::array<const std::vector<TriQuadCache>*, 3> caches = {
        &engine_.tri_near_cache_, &engine_.tri_mid_cache_, &engine_.tri_far_cache_};
#ifdef LINALG_HAVE_CUDA
    const bool push_gpu = (cuda_marcher_ != nullptr && deg_j < max_degree_);
#endif

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (num_tris_ >= 16)
#endif
    for (std::size_t t = 0; t < num_tris_; ++t) {
        const auto& rwgs = engine_.space_.rwgs_on_triangle(t);
        if (rwgs.empty()) continue;

        double dt = 0.0;
        for (const auto& ref : rwgs) {
            dt += d_cur[ref.basis_id] * engine_.space_.as_rwg(ref.basis_id).divergence(ref.is_plus);
        }
        const Real dt_r = static_cast<Real>(dt);
        d_tri_[t * deg_count_ + deg_j] = dt_r;
#ifdef LINALG_HAVE_CUDA
        if (push_gpu) {
            slice_d_[t] = dt_r;
        }
#endif

        for (int tier = 0; tier < 3; ++tier) {
            const auto& pts = (*caches[tier])[t].pts;
            const int nq = n_pts_[tier];
            const std::size_t base = t * static_cast<std::size_t>(nq);
            for (int q = 0; q < nq; ++q) {
                Vec3 et(0.0, 0.0, 0.0);
                for (const auto& ref : rwgs) {
                    et += engine_.space_.as_rwg(ref.basis_id).eval(pts[q], ref.is_plus) *
                          e_cur[ref.basis_id];
                }
                const std::size_t pt = base + static_cast<std::size_t>(q);
                const std::size_t off = pt * deg_count_ + deg_j;
                const Real ex_r = static_cast<Real>(et.x);
                const Real ey_r = static_cast<Real>(et.y);
                const Real ez_r = static_cast<Real>(et.z);
                ex_[tier][off] = ex_r;
                ey_[tier][off] = ey_r;
                ez_[tier][off] = ez_r;
#ifdef LINALG_HAVE_CUDA
                if (push_gpu) {
                    slice_ex_[tier][pt] = ex_r;
                    slice_ey_[tier][pt] = ey_r;
                    slice_ez_[tier][pt] = ez_r;
                }
#endif
            }
        }
    }

#ifdef LINALG_HAVE_CUDA
    if (push_gpu) {
        const std::array<const Real*, 3> cx = {
            slice_ex_[0].data(), slice_ex_[1].data(), slice_ex_[2].data()};
        const std::array<const Real*, 3> cy = {
            slice_ey_[0].data(), slice_ey_[1].data(), slice_ey_[2].data()};
        const std::array<const Real*, 3> cz = {
            slice_ez_[0].data(), slice_ez_[1].data(), slice_ez_[2].data()};
        cuda_marcher_->push_degree(deg_j, cx, cy, cz, slice_d_.data());
    }
#endif
}

void GalerkinInteractionEngine::TriangleMarchState::accumulate_degree(
    std::size_t deg_i,
    std::vector<double>& hist_a_out,
    std::vector<double>& hist_b_out) const {
    if (deg_i == 0 || num_tris_ == 0 || engine_.space_.num_rwg() == 0) return;

    const int i = static_cast<int>(deg_i);
    const std::array<const std::vector<TriQuadCache>*, 3> caches = {
        &engine_.tri_near_cache_, &engine_.tri_mid_cache_, &engine_.tri_far_cache_};

    bool used_cuda = false;
#ifdef LINALG_HAVE_CUDA
    if (cuda_marcher_) {
        std::array<Real*, 3> owx = {gpu_wx_[0].data(), gpu_wx_[1].data(), gpu_wx_[2].data()};
        std::array<Real*, 3> owy = {gpu_wy_[0].data(), gpu_wy_[1].data(), gpu_wy_[2].data()};
        std::array<Real*, 3> owz = {gpu_wz_[0].data(), gpu_wz_[1].data(), gpu_wz_[2].data()};
        std::array<Real*, 3> os = {gpu_s_[0].data(), gpu_s_[1].data(), gpu_s_[2].data()};
        cuda_marcher_->eval_degree(deg_i, owx, owy, owz, os);
        used_cuda = true;
    }
#endif

    if (!used_cuda) {
        // Tier 2 (far) CPU pass: 8-obs x 1-src zero-gather broadcast SIMD.
        const int tier = 2;
        const int nq = n_pts_[tier];
        const std::size_t n_obs_tot = q_total_[tier];
        const std::size_t n_blocks = (n_obs_tot + 7u) / 8u;
        const Real s_over_c = scale_s_ / static_cast<Real>(physics::kSpeedOfLight);
        const Real x_cutoff = Real{4} * static_cast<Real>(i) + kMarchCutoffPad;
        const Real inv_4pi = static_cast<Real>(physics::kInvFourPi);
        const Real* px = pos_x_[tier].data();
        const Real* py = pos_y_[tier].data();
        const Real* pz = pos_z_[tier].data();
        const Real* paw = aw_[tier].data();
        const Real* ex_t = ex_[tier].data();
        const Real* ey_t = ey_[tier].data();
        const Real* ez_t = ez_[tier].data();
        const Real* d_t = d_tri_.data();
        const Real* invk = inv_k_.data();
        const Real* c1k = c1_k_.data();
        const Real* c2k = c2_k_.data();

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (n_blocks >= 8)
#endif
        for (std::size_t blk = 0; blk < n_blocks; ++blk) {
            const std::size_t obs0 = blk * 8u;
            std::size_t p_lane[8];
            std::uint8_t v_lane[8];
            Real ox[8], oy[8], oz[8];
            bool any_valid = false;
            for (int l = 0; l < 8; ++l) {
                const std::size_t idx = obs0 + static_cast<std::size_t>(l);
                if (idx < n_obs_tot) {
                    const std::size_t p = idx / static_cast<std::size_t>(nq);
                    p_lane[l] = p;
                    v_lane[l] = tri_has_rwg_[p];
                    ox[l] = px[idx];
                    oy[l] = py[idx];
                    oz[l] = pz[idx];
                    if (v_lane[l]) any_valid = true;
                } else {
                    p_lane[l] = 0;
                    v_lane[l] = 0;
                    ox[l] = oy[l] = oz[l] = Real{0};
                }
            }
            if (!any_valid) {
                for (int l = 0; l < 8 && obs0 + static_cast<std::size_t>(l) < n_obs_tot; ++l) {
                    const std::size_t idx = obs0 + static_cast<std::size_t>(l);
                    far_wx_[idx] = Real{0};
                    far_wy_[idx] = Real{0};
                    far_wz_[idx] = Real{0};
                    far_s_[idx] = Real{0};
                }
                continue;
            }

            std::size_t uniq_p[8];
            int lane_u[8];
            int n_uniq = 0;
            for (int l = 0; l < 8; ++l) {
                if (!v_lane[l]) {
                    lane_u[l] = -1;
                    continue;
                }
                int found = -1;
                for (int u = 0; u < n_uniq; ++u) {
                    if (uniq_p[u] == p_lane[l]) {
                        found = u;
                        break;
                    }
                }
                if (found < 0) {
                    found = n_uniq;
                    uniq_p[n_uniq++] = p_lane[l];
                }
                lane_u[l] = found;
            }
            Real ucx[8], ucy[8], ucz[8], uh[8];
            for (int u = 0; u < n_uniq; ++u) {
                const std::size_t p = uniq_p[u];
                ucx[u] = tri_cx_[p];
                ucy[u] = tri_cy_[p];
                ucz[u] = tri_cz_[p];
                uh[u] = tri_h_[p];
            }

            Real wx[8] = {0}, wy[8] = {0}, wz[8] = {0}, sc[8] = {0};

            for (std::size_t q = 0; q < num_tris_; ++q) {
                if (!tri_has_rwg_[q]) continue;
                const Real qcx = tri_cx_[q], qcy = tri_cy_[q], qcz = tri_cz_[q], qh = tri_h_[q];
                std::uint8_t u_far[8];
                int any_far = 0;
                for (int u = 0; u < n_uniq; ++u) {
                    if (uniq_p[u] == q) {
                        u_far[u] = 0;
                        continue;
                    }
                    const Real dcx = ucx[u] - qcx;
                    const Real dcy = ucy[u] - qcy;
                    const Real dcz = ucz[u] - qcz;
                    const Real dist_c = std::sqrt(dcx * dcx + dcy * dcy + dcz * dcz);
                    const Real hmax = (uh[u] > qh) ? uh[u] : qh;
                    u_far[u] = (dist_c >= far_ratio_ * hmax) ? 1u : 0u;
                    any_far |= u_far[u];
                }
                if (!any_far) continue;

                const Real* Dq = d_t + q * deg_count_;
                const std::size_t q_base = q * static_cast<std::size_t>(nq);
                for (int b_pt = 0; b_pt < nq; ++b_pt) {
                    const std::size_t qb = q_base + static_cast<std::size_t>(b_pt);
                    const Real sx = px[qb], sy = py[qb], sz = pz[qb], sw = paw[qb];
                    const Real* Exq = ex_t + qb * deg_count_;
                    const Real* Eyq = ey_t + qb * deg_count_;
                    const Real* Ezq = ez_t + qb * deg_count_;

                    Real x_arr[8], inv_w[8];
                    bool active_simd = false;
                    for (int l = 0; l < 8; ++l) {
                        const int u = lane_u[l];
                        if (u < 0 || !u_far[u]) {
                            x_arr[l] = Real{1};
                            inv_w[l] = Real{0};
                            continue;
                        }
                        const Real dx = ox[l] - sx;
                        const Real dy = oy[l] - sy;
                        const Real dz = oz[l] - sz;
                        const Real R = std::sqrt(dx * dx + dy * dy + dz * dz);
                        const Real x = s_over_c * R;
                        if (x >= kMarchSmallXTol && x <= kMarchDirectXMax && x <= x_cutoff) {
                            x_arr[l] = x;
                            inv_w[l] = (inv_4pi / R) * sw;
                            active_simd = true;
                        } else {
                            x_arr[l] = Real{1};
                            inv_w[l] = Real{0};
                            if (x <= x_cutoff) {
                                accum_lag_pair_qmaj(R, scale_s_, i, sw, Exq, Eyq, Ezq, Dq,
                                                    invk, c1k, c2k, wx[l], wy[l], wz[l], sc[l]);
                            }
                        }
                    }
                    if (active_simd) {
                        accum_lag_8obs_1src(i, x_arr, inv_w, Exq, Eyq, Ezq, Dq,
                                            invk, c1k, c2k, wx, wy, wz, sc);
                    }
                }
            }

            for (int l = 0; l < 8 && obs0 + static_cast<std::size_t>(l) < n_obs_tot; ++l) {
                const std::size_t idx = obs0 + static_cast<std::size_t>(l);
                far_wx_[idx] = wx[l];
                far_wy_[idx] = wy[l];
                far_wz_[idx] = wz[l];
                far_s_[idx] = sc[l];
            }
        }
    }

    // Per-triangle RWG testing + CPU Tier 0 (near) & Tier 1 (mid) CSR 8-obs SIMD.
    const Real s_over_c = scale_s_ / static_cast<Real>(physics::kSpeedOfLight);
    const Real x_cutoff = Real{4} * static_cast<Real>(i) + kMarchCutoffPad;
    const Real inv_4pi = static_cast<Real>(physics::kInvFourPi);
    const Real* d_t = d_tri_.data();
    const Real* invk = inv_k_.data();
    const Real* c1k = c1_k_.data();
    const Real* c2k = c2_k_.data();

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (num_tris_ >= 8)
#endif
    for (std::size_t p = 0; p < num_tris_; ++p) {
        const auto& rwgs_p = engine_.space_.rwgs_on_triangle(p);
        if (rwgs_p.empty()) continue;

        double loc_a[3] = {0.0, 0.0, 0.0};
        double loc_b[3] = {0.0, 0.0, 0.0};

        if (used_cuda) {
#ifdef LINALG_HAVE_CUDA
            for (int tier = 0; tier < 3; ++tier) {
                const auto& cp = (*caches[tier])[p];
                const int nq = n_pts_[tier];
                const std::size_t base = p * static_cast<std::size_t>(nq);
                for (int a = 0; a < nq; ++a) {
                    const std::size_t obs = base + static_cast<std::size_t>(a);
                    const Vec3 Wa(static_cast<double>(gpu_wx_[tier][obs]),
                                  static_cast<double>(gpu_wy_[tier][obs]),
                                  static_cast<double>(gpu_wz_[tier][obs]));
                    const double Sa = static_cast<double>(gpu_s_[tier][obs]);
                    const Vec3& r_obs = cp.pts[a];
                    const double wp = cp.w_area[a];
                    for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
                        const auto& rp = engine_.space_.as_rwg(rwgs_p[ip].basis_id);
                        loc_a[ip] += wp * dot(rp.eval(r_obs, rwgs_p[ip].is_plus), Wa);
                        loc_b[ip] += wp * rp.divergence(rwgs_p[ip].is_plus) * Sa;
                    }
                }
            }
#endif
        } else {
            // Test precomputed Tier 2 (far) potentials.
            {
                const auto& cp = (*caches[2])[p];
                const int nq = n_pts_[2];
                const std::size_t base = p * static_cast<std::size_t>(nq);
                for (int a = 0; a < nq; ++a) {
                    const std::size_t obs = base + static_cast<std::size_t>(a);
                    const Vec3 Wa(static_cast<double>(far_wx_[obs]),
                                  static_cast<double>(far_wy_[obs]),
                                  static_cast<double>(far_wz_[obs]));
                    const double Sa = static_cast<double>(far_s_[obs]);
                    const Vec3& r_obs = cp.pts[a];
                    const double wp = cp.w_area[a];
                    for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
                        const auto& rp = engine_.space_.as_rwg(rwgs_p[ip].basis_id);
                        loc_a[ip] += wp * dot(rp.eval(r_obs, rwgs_p[ip].is_plus), Wa);
                        loc_b[ip] += wp * rp.divergence(rwgs_p[ip].is_plus) * Sa;
                    }
                }
            }

            // Tier 0 (near) and Tier 1 (mid) via CSR + 8-obs broadcast SIMD.
            for (int tier = 0; tier < 2; ++tier) {
                const auto& rptr = (tier == 0) ? near_ptr_ : mid_ptr_;
                const auto& cidx = (tier == 0) ? near_idx_ : mid_idx_;
                const std::uint32_t e_start = rptr[p];
                const std::uint32_t e_end = rptr[p + 1];
                if (e_start == e_end) continue;

                const auto& cp = (*caches[tier])[p];
                const int nq = n_pts_[tier];
                const Real* px = pos_x_[tier].data();
                const Real* py = pos_y_[tier].data();
                const Real* pz = pos_z_[tier].data();
                const Real* paw = aw_[tier].data();
                const Real* ex_t = ex_[tier].data();
                const Real* ey_t = ey_[tier].data();
                const Real* ez_t = ez_[tier].data();
                const std::size_t p_base = p * static_cast<std::size_t>(nq);

                for (int a0 = 0; a0 < nq; a0 += 8) {
                    const int n_lanes = (a0 + 8 <= nq) ? 8 : (nq - a0);
                    Real ox[8], oy[8], oz[8];
                    for (int l = 0; l < 8; ++l) {
                        const std::size_t pidx = p_base + static_cast<std::size_t>(a0 + (l < n_lanes ? l : 0));
                        ox[l] = px[pidx];
                        oy[l] = py[pidx];
                        oz[l] = pz[pidx];
                    }
                    Real wx[8] = {0}, wy[8] = {0}, wz[8] = {0}, sc[8] = {0};

                    for (std::uint32_t ei = e_start; ei < e_end; ++ei) {
                        const std::size_t q = static_cast<std::size_t>(cidx[ei]);
                        const Real* Dq = d_t + q * deg_count_;
                        const std::size_t q_base = q * static_cast<std::size_t>(nq);
                        for (int b_pt = 0; b_pt < nq; ++b_pt) {
                            const std::size_t qb = q_base + static_cast<std::size_t>(b_pt);
                            const Real sx = px[qb], sy = py[qb], sz = pz[qb], sw = paw[qb];
                            const Real* Exq = ex_t + qb * deg_count_;
                            const Real* Eyq = ey_t + qb * deg_count_;
                            const Real* Ezq = ez_t + qb * deg_count_;

                            Real x_arr[8], inv_w[8];
                            bool active_simd = false;
                            for (int l = 0; l < 8; ++l) {
                                if (l >= n_lanes) {
                                    x_arr[l] = Real{1};
                                    inv_w[l] = Real{0};
                                    continue;
                                }
                                const Real dx = ox[l] - sx;
                                const Real dy = oy[l] - sy;
                                const Real dz = oz[l] - sz;
                                const Real R = std::sqrt(dx * dx + dy * dy + dz * dz);
                                const Real x = s_over_c * R;
                                if (x >= kMarchSmallXTol && x <= kMarchDirectXMax && x <= x_cutoff) {
                                    x_arr[l] = x;
                                    inv_w[l] = (inv_4pi / R) * sw;
                                    active_simd = true;
                                } else {
                                    x_arr[l] = Real{1};
                                    inv_w[l] = Real{0};
                                    if (x <= x_cutoff) {
                                        accum_lag_pair_qmaj(R, scale_s_, i, sw, Exq, Eyq, Ezq, Dq,
                                                            invk, c1k, c2k, wx[l], wy[l], wz[l],
                                                            sc[l]);
                                    }
                                }
                            }
                            if (active_simd) {
                                accum_lag_8obs_1src(i, x_arr, inv_w, Exq, Eyq, Ezq, Dq,
                                                    invk, c1k, c2k, wx, wy, wz, sc);
                            }
                        }
                    }

                    for (int l = 0; l < n_lanes; ++l) {
                        const int a = a0 + l;
                        const Vec3 Wa(static_cast<double>(wx[l]),
                                      static_cast<double>(wy[l]),
                                      static_cast<double>(wz[l]));
                        const double Sa = static_cast<double>(sc[l]);
                        const Vec3& r_obs = cp.pts[a];
                        const double wp = cp.w_area[a];
                        for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
                            const auto& rp = engine_.space_.as_rwg(rwgs_p[ip].basis_id);
                            loc_a[ip] += wp * dot(rp.eval(r_obs, rwgs_p[ip].is_plus), Wa);
                            loc_b[ip] += wp * rp.divergence(rwgs_p[ip].is_plus) * Sa;
                        }
                    }
                }
            }
        }

        for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
            const std::size_t m = rwgs_p[ip].basis_id;
#ifdef _OPENMP
#pragma omp atomic
#endif
            hist_a_out[m] += loc_a[ip];
#ifdef _OPENMP
#pragma omp atomic
#endif
            hist_b_out[m] += loc_b[ip];
        }
    }
}

std::unique_ptr<GalerkinInteractionEngine::TriangleMarchState>
GalerkinInteractionEngine::create_triangle_march_state(std::size_t max_degree,
                                                       bool use_cuda) const {
    if (space_.mesh().num_triangles() == 0 || space_.num_rwg() == 0 ||
        opts_.tri_self_points != opts_.tri_near_points) {
        return nullptr;
    }
    return std::make_unique<TriangleMarchState>(*this, max_degree, use_cuda);
}

// ----------------------------------------------------------------------------
// Fused retarded Green's history evaluation at degree i [Mei 2011 Eqs. 14-17;
// Dissertation Eqs. 3.19-3.24]
// ----------------------------------------------------------------------------

void GalerkinInteractionEngine::accumulate_non_tri_history(std::size_t degree_i,
                                                           const std::vector<double>& e_hist,
                                                           const std::vector<double>& d_hist,
                                                           std::size_t hist_stride,
                                                           std::vector<double>& hist_a_out,
                                                           std::vector<double>& hist_b_out) const {
    if (degree_i == 0) return;

    const auto& mesh = space_.mesh();
    const std::size_t nt = mesh.num_triangles();
    const std::size_t nw = mesh.num_wires();
    const auto& jids = space_.junction_ids();
    if (nw == 0 && jids.empty()) return;

    auto contract_basis_history = [&](std::size_t basis_n,
                                      const std::vector<double>& g_lags,
                                      double& ke_out,
                                      double& kd_out) {
        const double* e_row = &e_hist[basis_n * hist_stride];
        const double* d_row = &d_hist[basis_n * hist_stride];
        double se = 0.0;
        double sd = 0.0;
        for (std::size_t j = 0; j < degree_i; ++j) {
            const double gk = g_lags[degree_i - 1 - j];
            se += e_row[j] * gk;
            sd += d_row[j] * gk;
        }
        ke_out = se;
        kd_out = sd;
    };

    auto eval_wire_ref = [&](const BasisSpace::WireBasisRef& ref, const Vec3& r,
                             Vec3& f_val, double& div_val) {
        if (ref.is_junction) {
            const auto& junc = space_.as_junction(ref.basis_id);
            f_val = junc.eval_wire(r);
            div_val = junc.divergence_wire();
        } else {
            const auto& wb = space_.as_wire(ref.basis_id);
            f_val = wb.eval(r, ref.is_plus);
            div_val = wb.divergence(ref.is_plus);
        }
    };

    std::vector<double> g_lags(degree_i);

    // 2. Wire x Wire (Wire & Jwire <-> Wire & Jwire)
    for (std::size_t p = 0; p < nw; ++p) {
        const auto& refs_p = space_.bases_on_wire(p);
        if (refs_p.empty()) continue;
        const auto& wp_seg = mesh.wires()[p];

        for (std::size_t q = 0; q < nw; ++q) {
            const auto& refs_q = space_.bases_on_wire(q);
            if (refs_q.empty()) continue;
            const auto& wq_seg = mesh.wires()[q];
            const bool near = wires_are_near(p, q);
            const auto& cp = near ? wire_near_cache_[p] : wire_far_cache_[p];
            const auto& cq = near ? wire_near_cache_[q] : wire_far_cache_[q];
            const double a_sq = (p == q)
                                    ? (wp_seg.radius() * wp_seg.radius())
                                    : 0.5 * (wp_seg.radius() * wp_seg.radius() +
                                             wq_seg.radius() * wq_seg.radius());

            for (std::size_t a = 0; a < cp.pts.size(); ++a) {
                const Vec3& r_obs = cp.pts[a];
                const double w_p = cp.w_len[a];
                Vec3 src_vec_sum(0.0, 0.0, 0.0);
                double src_div_sum = 0.0;

                for (std::size_t b = 0; b < cq.pts.size(); ++b) {
                    const Vec3& r_src = cq.pts[b];
                    const double w_q = cq.w_len[b];
                    const double r_a = std::sqrt((r_obs - r_src).norm_sq() + a_sq);
                    temporal_.eval_retarded_greens(r_a, degree_i, g_lags);
                    for (std::size_t iq = 0; iq < refs_q.size(); ++iq) {
                        Vec3 fn;
                        double dn = 0.0;
                        eval_wire_ref(refs_q[iq], r_src, fn, dn);
                        double ke = 0.0, kd = 0.0;
                        contract_basis_history(refs_q[iq].basis_id, g_lags, ke, kd);
                        src_vec_sum += fn * (ke * w_q);
                        src_div_sum += dn * (kd * w_q);
                    }
                }

                for (std::size_t ip = 0; ip < refs_p.size(); ++ip) {
                    Vec3 fm;
                    double dm = 0.0;
                    eval_wire_ref(refs_p[ip], r_obs, fm, dm);
                    hist_a_out[refs_p[ip].basis_id] += w_p * dot(fm, src_vec_sum);
                    hist_b_out[refs_p[ip].basis_id] += w_p * dm * src_div_sum;
                }
            }
        }
    }

    // 3. Triangle <-> Wire (both RWG testing Wire/Jwire AND Wire/Jwire testing RWG in one pass)
    for (std::size_t t = 0; t < nt; ++t) {
        const auto& rwgs = space_.rwgs_on_triangle(t);
        if (rwgs.empty()) continue;

        for (std::size_t w = 0; w < nw; ++w) {
            const auto& wrefs = space_.bases_on_wire(w);
            if (wrefs.empty()) continue;
            const auto& wseg = mesh.wires()[w];
            const int tier = classify_tri_wire(t, w);
            const bool near = (tier == 0);
            const auto& ct = tri_cache_for_tier(tier, t);
            const auto& cw = near ? wire_near_cache_[w] : wire_far_cache_[w];
            const double a_sq = wseg.radius() * wseg.radius();

            for (std::size_t a = 0; a < ct.pts.size(); ++a) {
                const Vec3& r_t = ct.pts[a];
                const double wt = ct.w_area[a];
                for (std::size_t b = 0; b < cw.pts.size(); ++b) {
                    const Vec3& r_w = cw.pts[b];
                    const double ww = cw.w_len[b];
                    const double r_a = std::sqrt((r_t - r_w).norm_sq() + a_sq);
                    temporal_.eval_retarded_greens(r_a, degree_i, g_lags);

                    Vec3 w_vec_e(0.0, 0.0, 0.0);
                    double w_div_d = 0.0;
                    for (const auto& wref : wrefs) {
                        Vec3 fw;
                        double dw = 0.0;
                        eval_wire_ref(wref, r_w, fw, dw);
                        double ke = 0.0, kd = 0.0;
                        contract_basis_history(wref.basis_id, g_lags, ke, kd);
                        w_vec_e += fw * (ke * ww);
                        w_div_d += dw * (kd * ww);
                    }

                    Vec3 t_vec_e(0.0, 0.0, 0.0);
                    double t_div_d = 0.0;
                    for (const auto& tref : rwgs) {
                        const auto& rp = space_.as_rwg(tref.basis_id);
                        const Vec3 ft = rp.eval(r_t, tref.is_plus);
                        const double dt = rp.divergence(tref.is_plus);
                        hist_a_out[tref.basis_id] += wt * dot(ft, w_vec_e);
                        hist_b_out[tref.basis_id] += wt * dt * w_div_d;

                        double ke = 0.0, kd = 0.0;
                        contract_basis_history(tref.basis_id, g_lags, ke, kd);
                        t_vec_e += ft * (ke * wt);
                        t_div_d += dt * (kd * wt);
                    }

                    for (const auto& wref : wrefs) {
                        Vec3 fw;
                        double dw = 0.0;
                        eval_wire_ref(wref, r_w, fw, dw);
                        hist_a_out[wref.basis_id] += ww * dot(fw, t_vec_e);
                        hist_b_out[wref.basis_id] += ww * dw * t_div_d;
                    }
                }
            }
        }
    }

    // 4. Junction surface fans <-> Triangles (both directions in one pass)
    for (std::size_t ji = 0; ji < jids.size(); ++ji) {
        const std::size_t jb = jids[ji];
        const auto& junc = space_.as_junction(jb);
        const auto& jsamples = junction_fan_cache_[ji];

        for (std::size_t t = 0; t < nt; ++t) {
            const auto& rwgs = space_.rwgs_on_triangle(t);
            if (rwgs.empty()) continue;

            bool near = false;
            for (const auto& ft : junc.fan()) {
                if (ft.tri_id == t || triangles_are_near(ft.tri_id, t)) {
                    near = true;
                    break;
                }
            }
            const auto& ct = near ? tri_near_cache_[t] : tri_far_cache_[t];

            for (const auto& js : jsamples) {
                for (std::size_t b = 0; b < ct.pts.size(); ++b) {
                    const Vec3& r_t = ct.pts[b];
                    const double wt = ct.w_area[b];
                    temporal_.eval_retarded_greens(js.pos.distance_to(r_t), degree_i, g_lags);

                    double ke_j = 0.0, kd_j = 0.0;
                    contract_basis_history(jb, g_lags, ke_j, kd_j);

                    for (const auto& tref : rwgs) {
                        const auto& rq = space_.as_rwg(tref.basis_id);
                        const Vec3 ft = rq.eval(r_t, tref.is_plus);
                        const double dt = rq.divergence(tref.is_plus);
                        const double dot_jf = dot(js.f_dS, ft) * wt;
                        const double prod_d = js.div_dS * dt * wt;

                        double ke_r = 0.0, kd_r = 0.0;
                        contract_basis_history(tref.basis_id, g_lags, ke_r, kd_r);

                        hist_a_out[jb] += dot_jf * ke_r;
                        hist_b_out[jb] += prod_d * kd_r;
                        hist_a_out[tref.basis_id] += dot_jf * ke_j;
                        hist_b_out[tref.basis_id] += prod_d * kd_j;
                    }
                }
            }
        }
    }

    // 5. Junction surface fans <-> Wires (both directions, including Jsurf <-> Jwire)
    for (std::size_t ji = 0; ji < jids.size(); ++ji) {
        const std::size_t jb = jids[ji];
        const auto& jsamples = junction_fan_cache_[ji];

        for (std::size_t w = 0; w < nw; ++w) {
            const auto& wrefs = space_.bases_on_wire(w);
            if (wrefs.empty()) continue;
            const auto& wseg = mesh.wires()[w];
            const auto& cw = wire_near_cache_[w];
            const double a_sq = wseg.radius() * wseg.radius();

            for (const auto& js : jsamples) {
                for (std::size_t b = 0; b < cw.pts.size(); ++b) {
                    const Vec3& r_w = cw.pts[b];
                    const double ww = cw.w_len[b];
                    const double r_a = std::sqrt((js.pos - r_w).norm_sq() + a_sq);
                    temporal_.eval_retarded_greens(r_a, degree_i, g_lags);

                    double ke_j = 0.0, kd_j = 0.0;
                    contract_basis_history(jb, g_lags, ke_j, kd_j);

                    for (const auto& wref : wrefs) {
                        Vec3 fw;
                        double dw = 0.0;
                        eval_wire_ref(wref, r_w, fw, dw);
                        const double dot_jf = dot(js.f_dS, fw) * ww;
                        const double prod_d = js.div_dS * dw * ww;

                        double ke_w = 0.0, kd_w = 0.0;
                        contract_basis_history(wref.basis_id, g_lags, ke_w, kd_w);

                        hist_a_out[jb] += dot_jf * ke_w;
                        hist_b_out[jb] += prod_d * kd_w;
                        hist_a_out[wref.basis_id] += dot_jf * ke_j;
                        hist_b_out[wref.basis_id] += prod_d * kd_j;
                    }
                }
            }
        }
    }

    // 6. Junction surface fans <-> Junction surface fans
    for (std::size_t p = 0; p < jids.size(); ++p) {
        const std::size_t jp = jids[p];
        const auto& sp = junction_fan_cache_[p];
        for (std::size_t q = 0; q < jids.size(); ++q) {
            const std::size_t jq = jids[q];
            const auto& sq = junction_fan_cache_[q];
            for (const auto& a : sp) {
                for (const auto& b : sq) {
                    temporal_.eval_retarded_greens(a.pos.distance_to(b.pos), degree_i, g_lags);
                    double ke = 0.0, kd = 0.0;
                    contract_basis_history(jq, g_lags, ke, kd);
                    hist_a_out[jp] += dot(a.f_dS, b.f_dS) * ke;
                    hist_b_out[jp] += a.div_dS * b.div_dS * kd;
                }
            }
        }
    }
}

void GalerkinInteractionEngine::evaluate_fused_history(std::size_t degree_i,
                                                       const std::vector<double>& e_hist,
                                                       const std::vector<double>& d_hist,
                                                       std::size_t hist_stride,
                                                       std::vector<double>& hist_a_out,
                                                       std::vector<double>& hist_b_out) const {
    const std::size_t n = space_.size();
    hist_a_out.assign(n, 0.0);
    hist_b_out.assign(n, 0.0);
    if (degree_i == 0) return;

    const auto& mesh = space_.mesh();
    const std::size_t nt = mesh.num_triangles();

    auto contract_basis_history = [&](std::size_t basis_n,
                                      const std::vector<double>& g_lags,
                                      double& ke_out,
                                      double& kd_out) {
        const double* e_row = &e_hist[basis_n * hist_stride];
        const double* d_row = &d_hist[basis_n * hist_stride];
        double se = 0.0;
        double sd = 0.0;
        for (std::size_t j = 0; j < degree_i; ++j) {
            const double gk = g_lags[degree_i - 1 - j];
            se += e_row[j] * gk;
            sd += d_row[j] * gk;
        }
        ke_out = se;
        kd_out = sd;
    };

    // 1. Triangle x Triangle (RWG <-> RWG), 3-tier quadrature, parallelized over test triangles p.
    if (nt > 0) {
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            std::vector<double> g_lags(degree_i);
            std::vector<double> local_a(n, 0.0);
            std::vector<double> local_b(n, 0.0);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (std::size_t p = 0; p < nt; ++p) {
                const auto& rwgs_p = space_.rwgs_on_triangle(p);
                if (rwgs_p.empty()) continue;

                for (std::size_t q = 0; q < nt; ++q) {
                    const auto& rwgs_q = space_.rwgs_on_triangle(q);
                    if (rwgs_q.empty()) continue;

                    const int tier = classify_tri_pair(p, q);
                    const auto& cp = (p == q) ? tri_self_cache_[p] : tri_cache_for_tier(tier, p);
                    const auto& cq = (p == q) ? tri_self_cache_[q] : tri_cache_for_tier(tier, q);

                    for (std::size_t a = 0; a < cp.pts.size(); ++a) {
                        const Vec3& r_obs = cp.pts[a];
                        const double wp = cp.w_area[a];
                        Vec3 fm[3];
                        double dm[3];
                        for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
                            const auto& rp = space_.as_rwg(rwgs_p[ip].basis_id);
                            fm[ip] = rp.eval(r_obs, rwgs_p[ip].is_plus);
                            dm[ip] = rp.divergence(rwgs_p[ip].is_plus);
                        }

                        Vec3 src_vec_sum(0.0, 0.0, 0.0);
                        double src_div_sum = 0.0;
                        for (std::size_t b = 0; b < cq.pts.size(); ++b) {
                            const Vec3& r_src = cq.pts[b];
                            const double wq = cq.w_area[b];
                            temporal_.eval_retarded_greens(
                                r_obs.distance_to(r_src), degree_i, g_lags);

                            for (std::size_t iq = 0; iq < rwgs_q.size(); ++iq) {
                                const auto& rq = space_.as_rwg(rwgs_q[iq].basis_id);
                                double ke = 0.0, kd = 0.0;
                                contract_basis_history(rwgs_q[iq].basis_id, g_lags, ke, kd);
                                src_vec_sum += rq.eval(r_src, rwgs_q[iq].is_plus) * (ke * wq);
                                src_div_sum += rq.divergence(rwgs_q[iq].is_plus) * (kd * wq);
                            }
                        }

                        for (std::size_t ip = 0; ip < rwgs_p.size(); ++ip) {
                            const std::size_t m = rwgs_p[ip].basis_id;
                            local_a[m] += wp * dot(fm[ip], src_vec_sum);
                            local_b[m] += wp * dm[ip] * src_div_sum;
                        }
                    }
                }
            }

#ifdef _OPENMP
#pragma omp critical
#endif
            {
                for (std::size_t m = 0; m < n; ++m) {
                    hist_a_out[m] += local_a[m];
                    hist_b_out[m] += local_b[m];
                }
            }
        }
    }

    accumulate_non_tri_history(degree_i, e_hist, d_hist, hist_stride, hist_a_out, hist_b_out);
}

// ----------------------------------------------------------------------------
// Direct single-lag matrices A^{(k)}, B^{(k)} for Eq. (3.18) reference tests
// ----------------------------------------------------------------------------

void GalerkinInteractionEngine::eval_pair_lag_kernel(double dist_r,
                                                     std::size_t lag_k,
                                                     double& g_k) const {
    std::vector<double> g_seq;
    temporal_.eval_retarded_greens(dist_r, lag_k, g_seq);
    g_k = g_seq[lag_k - 1];
}

void GalerkinInteractionEngine::assemble_single_lag_matrices(
    std::size_t lag_k,
    linalg::DenseMatrix<Real>& a_lag_out,
    linalg::DenseMatrix<Real>& b_lag_out) const {
    if (lag_k == 0) {
        throw std::invalid_argument("assemble_single_lag_matrices requires lag_k >= 1");
    }
    const std::size_t n = space_.size();
    a_lag_out.resize(n, n, Real{0});
    b_lag_out.resize(n, n, Real{0});

    // Compute single-lag matrices explicitly via independent single-lag spatial loops:
    const auto& mesh = space_.mesh();
    const std::size_t nt = mesh.num_triangles();
    const std::size_t nw = mesh.num_wires();
    const auto& jids = space_.junction_ids();
    std::vector<double> acc_a(n * n, 0.0), acc_b(n * n, 0.0);

    auto eval_wire_ref = [&](const BasisSpace::WireBasisRef& ref, const Vec3& r,
                             Vec3& f_val, double& div_val) {
        if (ref.is_junction) {
            f_val = space_.as_junction(ref.basis_id).eval_wire(r);
            div_val = space_.as_junction(ref.basis_id).divergence_wire();
        } else {
            f_val = space_.as_wire(ref.basis_id).eval(r, ref.is_plus);
            div_val = space_.as_wire(ref.basis_id).divergence(ref.is_plus);
        }
    };

    // Tri x Tri
    for (std::size_t p = 0; p < nt; ++p) {
        const auto& rp_list = space_.rwgs_on_triangle(p);
        if (rp_list.empty()) continue;
        for (std::size_t q = 0; q < nt; ++q) {
            const auto& rq_list = space_.rwgs_on_triangle(q);
            if (rq_list.empty()) continue;
            const int tier = classify_tri_pair(p, q);
            const auto& cp = (p == q) ? tri_self_cache_[p] : tri_cache_for_tier(tier, p);
            const auto& cq = (p == q) ? tri_self_cache_[q] : tri_cache_for_tier(tier, q);
            for (std::size_t a = 0; a < cp.pts.size(); ++a) {
                for (std::size_t b = 0; b < cq.pts.size(); ++b) {
                    double gk = 0.0;
                    eval_pair_lag_kernel(cp.pts[a].distance_to(cq.pts[b]), lag_k, gk);
                    const double w = cp.w_area[a] * cq.w_area[b] * gk;
                    for (const auto& ip : rp_list) {
                        const auto& bp = space_.as_rwg(ip.basis_id);
                        const Vec3 fm = bp.eval(cp.pts[a], ip.is_plus);
                        const double dm = bp.divergence(ip.is_plus);
                        for (const auto& iq : rq_list) {
                            const auto& bq = space_.as_rwg(iq.basis_id);
                            acc_a[ip.basis_id * n + iq.basis_id] +=
                                w * dot(fm, bq.eval(cq.pts[b], iq.is_plus));
                            acc_b[ip.basis_id * n + iq.basis_id] +=
                                w * dm * bq.divergence(iq.is_plus);
                        }
                    }
                }
            }
        }
    }

    // Wire x Wire
    for (std::size_t p = 0; p < nw; ++p) {
        const auto& rp_list = space_.bases_on_wire(p);
        if (rp_list.empty()) continue;
        const auto& wp_seg = mesh.wires()[p];
        for (std::size_t q = 0; q < nw; ++q) {
            const auto& rq_list = space_.bases_on_wire(q);
            if (rq_list.empty()) continue;
            const auto& wq_seg = mesh.wires()[q];
            const bool near = wires_are_near(p, q);
            const auto& cp = near ? wire_near_cache_[p] : wire_far_cache_[p];
            const auto& cq = near ? wire_near_cache_[q] : wire_far_cache_[q];
            const double a_sq = (p == q)
                                    ? wp_seg.radius() * wp_seg.radius()
                                    : 0.5 * (wp_seg.radius() * wp_seg.radius() +
                                             wq_seg.radius() * wq_seg.radius());
            for (std::size_t a = 0; a < cp.pts.size(); ++a) {
                for (std::size_t b = 0; b < cq.pts.size(); ++b) {
                    double gk = 0.0;
                    eval_pair_lag_kernel(
                        std::sqrt((cp.pts[a] - cq.pts[b]).norm_sq() + a_sq), lag_k, gk);
                    const double w = cp.w_len[a] * cq.w_len[b] * gk;
                    for (const auto& ip : rp_list) {
                        Vec3 fm;
                        double dm = 0.0;
                        eval_wire_ref(ip, cp.pts[a], fm, dm);
                        for (const auto& iq : rq_list) {
                            Vec3 fn;
                            double dn = 0.0;
                            eval_wire_ref(iq, cq.pts[b], fn, dn);
                            acc_a[ip.basis_id * n + iq.basis_id] += w * dot(fm, fn);
                            acc_b[ip.basis_id * n + iq.basis_id] += w * dm * dn;
                        }
                    }
                }
            }
        }
    }

    // Tri <-> Wire
    for (std::size_t t = 0; t < nt; ++t) {
        const auto& rwgs = space_.rwgs_on_triangle(t);
        if (rwgs.empty()) continue;
        for (std::size_t w = 0; w < nw; ++w) {
            const auto& wrefs = space_.bases_on_wire(w);
            if (wrefs.empty()) continue;
            const int tier = classify_tri_wire(t, w);
            const bool near = (tier == 0);
            const auto& ct = tri_cache_for_tier(tier, t);
            const auto& cw = near ? wire_near_cache_[w] : wire_far_cache_[w];
            const double a_sq = mesh.wires()[w].radius() * mesh.wires()[w].radius();
            for (std::size_t a = 0; a < ct.pts.size(); ++a) {
                for (std::size_t b = 0; b < cw.pts.size(); ++b) {
                    double gk = 0.0;
                    eval_pair_lag_kernel(
                        std::sqrt((ct.pts[a] - cw.pts[b]).norm_sq() + a_sq), lag_k, gk);
                    const double wt_ww = ct.w_area[a] * cw.w_len[b] * gk;
                    for (const auto& tref : rwgs) {
                        const auto& bp = space_.as_rwg(tref.basis_id);
                        const Vec3 ft = bp.eval(ct.pts[a], tref.is_plus);
                        const double dt = bp.divergence(tref.is_plus);
                        for (const auto& wref : wrefs) {
                            Vec3 fw;
                            double dw = 0.0;
                            eval_wire_ref(wref, cw.pts[b], fw, dw);
                            const double va = wt_ww * dot(ft, fw);
                            const double vb = wt_ww * dt * dw;
                            acc_a[tref.basis_id * n + wref.basis_id] += va;
                            acc_b[tref.basis_id * n + wref.basis_id] += vb;
                            acc_a[wref.basis_id * n + tref.basis_id] += va;
                            acc_b[wref.basis_id * n + tref.basis_id] += vb;
                        }
                    }
                }
            }
        }
    }

    // Junction fan <-> Tri, Wire, Junction fan
    for (std::size_t ji = 0; ji < jids.size(); ++ji) {
        const std::size_t jb = jids[ji];
        const auto& junc = space_.as_junction(jb);
        const auto& jsamples = junction_fan_cache_[ji];

        for (std::size_t t = 0; t < nt; ++t) {
            const auto& rwgs = space_.rwgs_on_triangle(t);
            if (rwgs.empty()) continue;
            bool near = false;
            for (const auto& ft : junc.fan()) {
                if (ft.tri_id == t || triangles_are_near(ft.tri_id, t)) {
                    near = true;
                    break;
                }
            }
            const auto& ct = near ? tri_near_cache_[t] : tri_far_cache_[t];
            for (const auto& js : jsamples) {
                for (std::size_t b = 0; b < ct.pts.size(); ++b) {
                    double gk = 0.0;
                    eval_pair_lag_kernel(js.pos.distance_to(ct.pts[b]), lag_k, gk);
                    const double gw = gk * ct.w_area[b];
                    for (const auto& tref : rwgs) {
                        const auto& rq = space_.as_rwg(tref.basis_id);
                        const double va = dot(js.f_dS, rq.eval(ct.pts[b], tref.is_plus)) * gw;
                        const double vb = js.div_dS * rq.divergence(tref.is_plus) * gw;
                        acc_a[jb * n + tref.basis_id] += va;
                        acc_b[jb * n + tref.basis_id] += vb;
                        acc_a[tref.basis_id * n + jb] += va;
                        acc_b[tref.basis_id * n + jb] += vb;
                    }
                }
            }
        }

        for (std::size_t w = 0; w < nw; ++w) {
            const auto& wrefs = space_.bases_on_wire(w);
            if (wrefs.empty()) continue;
            const auto& cw = wire_near_cache_[w];
            const double a_sq = mesh.wires()[w].radius() * mesh.wires()[w].radius();
            for (const auto& js : jsamples) {
                for (std::size_t b = 0; b < cw.pts.size(); ++b) {
                    double gk = 0.0;
                    eval_pair_lag_kernel(
                        std::sqrt((js.pos - cw.pts[b]).norm_sq() + a_sq), lag_k, gk);
                    const double gw = gk * cw.w_len[b];
                    for (const auto& wref : wrefs) {
                        Vec3 fw;
                        double dw = 0.0;
                        eval_wire_ref(wref, cw.pts[b], fw, dw);
                        const double va = dot(js.f_dS, fw) * gw;
                        const double vb = js.div_dS * dw * gw;
                        acc_a[jb * n + wref.basis_id] += va;
                        acc_b[jb * n + wref.basis_id] += vb;
                        acc_a[wref.basis_id * n + jb] += va;
                        acc_b[wref.basis_id * n + jb] += vb;
                    }
                }
            }
        }

        for (std::size_t q = 0; q < jids.size(); ++q) {
            const std::size_t jq = jids[q];
            for (const auto& a : jsamples) {
                for (const auto& b : junction_fan_cache_[q]) {
                    double gk = 0.0;
                    eval_pair_lag_kernel(a.pos.distance_to(b.pos), lag_k, gk);
                    acc_a[jb * n + jq] += dot(a.f_dS, b.f_dS) * gk;
                    acc_b[jb * n + jq] += a.div_dS * b.div_dS * gk;
                }
            }
        }
    }

    for (std::size_t m = 0; m < n; ++m) {
        for (std::size_t k = 0; k < n; ++k) {
            a_lag_out(m, k) = static_cast<Real>(acc_a[m * n + k]);
            b_lag_out(m, k) = static_cast<Real>(acc_b[m * n + k]);
        }
    }
}

}  // namespace mod_em
