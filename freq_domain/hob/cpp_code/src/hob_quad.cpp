#include "hob_em/hob_quad.hpp"

#include <cmath>
#include <stdexcept>

namespace hob_em {

GaussLegendre1D GaussLegendre1D::create(int n) {
    if (n < 1) {
        throw std::invalid_argument("GaussLegendre1D::create requires n >= 1");
    }
    GaussLegendre1D out;
    out.n = n;
    out.x.resize(static_cast<std::size_t>(n));
    out.w.resize(static_cast<std::size_t>(n));

    constexpr double pi = 3.141592653589793238462643383279502884;
    const int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z =
            std::cos(pi * (static_cast<double>(i) + 0.75) /
                     (static_cast<double>(n) + 0.5));
        double pp = 1.0;
        for (int iter = 0; iter < 64; ++iter) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * static_cast<double>(j) - 1.0) * z * p2 -
                      (static_cast<double>(j) - 1.0) * p3) /
                     static_cast<double>(j);
            }
            pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (std::fabs(dz) < 1e-15) break;
        }
        const double w = 2.0 / ((1.0 - z * z) * pp * pp);
        out.x[static_cast<std::size_t>(i)] = EM_R(-z);
        out.x[static_cast<std::size_t>(n - 1 - i)] = EM_R(z);
        out.w[static_cast<std::size_t>(i)] = EM_R(w);
        out.w[static_cast<std::size_t>(n - 1 - i)] = EM_R(w);
    }
    return out;
}

GaussLegendre2D GaussLegendre2D::create(int n1d) {
    const GaussLegendre1D gl = GaussLegendre1D::create(n1d);
    GaussLegendre2D out;
    out.n1d = n1d;
    out.m_pts = n1d * n1d;
    const std::size_t m = static_cast<std::size_t>(out.m_pts);
    out.p.resize(m);
    out.s.resize(m);
    out.w.resize(m);
    for (int ip = 0; ip < n1d; ++ip) {
        for (int is = 0; is < n1d; ++is) {
            const std::size_t idx =
                static_cast<std::size_t>(ip) * static_cast<std::size_t>(n1d) +
                static_cast<std::size_t>(is);
            out.p[idx] = gl.x[static_cast<std::size_t>(ip)];
            out.s[idx] = gl.x[static_cast<std::size_t>(is)];
            out.w[idx] = gl.w[static_cast<std::size_t>(ip)] *
                         gl.w[static_cast<std::size_t>(is)];
        }
    }
    return out;
}

void eval_legendre_norm(int order, Real x, Real* p_out) noexcept {
    if (order <= 0) return;
    const double xd = static_cast<double>(x);
    double raw[kHobMaxOrder + 2];
    raw[0] = 1.0;
    if (order > 1) raw[1] = xd;
    for (int k = 2; k < order; ++k) {
        raw[k] = ((2.0 * static_cast<double>(k) - 1.0) * xd * raw[k - 1] -
                  (static_cast<double>(k) - 1.0) * raw[k - 2]) /
                 static_cast<double>(k);
    }
    for (int j = 0; j < order; ++j) {
        const double scale = std::sqrt(0.5 * (2.0 * static_cast<double>(j) + 1.0));
        p_out[j] = EM_R(scale * raw[j]);
    }
}

void eval_mod_legendre(int order, Real x, Real* f_out, Real* df_out) noexcept {
    const double xd = static_cast<double>(x);
    double raw[kHobMaxOrder + 2];
    raw[0] = 1.0;
    if (order >= 1) raw[1] = xd;
    for (int k = 2; k <= order; ++k) {
        raw[k] = ((2.0 * static_cast<double>(k) - 1.0) * xd * raw[k - 1] -
                  (static_cast<double>(k) - 1.0) * raw[k - 2]) /
                 static_cast<double>(k);
    }

    // Edge continuity modes i = 0, 1
    f_out[0] = EM_R(0.5 * (1.0 - xd));
    df_out[0] = EM_R(-0.5);
    if (order >= 1) {
        f_out[1] = EM_R(0.5 * (1.0 + xd));
        df_out[1] = EM_R(0.5);
    }

    // Interior bubble modes i >= 2 (vanish at x = +-1)
    for (int i = 2; i <= order; ++i) {
        const double twom1 = 2.0 * static_cast<double>(i) - 1.0;
        const double inv_norm = 1.0 / std::sqrt(2.0 * twom1);
        f_out[i] = EM_R((raw[i] - raw[i - 2]) * inv_norm);
        df_out[i] = EM_R(std::sqrt(0.5 * twom1) * raw[i - 1]);
    }
}

}  // namespace hob_em
