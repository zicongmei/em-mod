#include "fd_em/quadrature.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace fd_em {

namespace {

void gauss_legendre_m11(int n, std::vector<double>& x, std::vector<double>& w) {
    if (n <= 0) {
        throw std::invalid_argument("Gauss-Legendre requires n > 0");
    }
    x.resize(static_cast<std::size_t>(n));
    w.resize(static_cast<std::size_t>(n));
    constexpr double kPiD = 3.141592653589793238462643383279502884;
    const int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPiD * (static_cast<double>(i) + 0.75) /
                            (static_cast<double>(n) + 0.5));
        double pp = 0.0;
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
            if (std::fabs(dz) <= 1e-15 * (1.0 + std::fabs(z))) break;
        }
        x[static_cast<std::size_t>(i)] = -z;
        x[static_cast<std::size_t>(n - 1 - i)] = z;
        const double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[static_cast<std::size_t>(i)] = wi;
        w[static_cast<std::size_t>(n - 1 - i)] = wi;
    }
}

void gauss_jacobi_10_m11(int n, std::vector<double>& x, std::vector<double>& w) {
    if (n <= 0) {
        throw std::invalid_argument("Gauss-Jacobi(1,0) requires n > 0");
    }
    x.resize(static_cast<std::size_t>(n));
    w.resize(static_cast<std::size_t>(n));
    constexpr double kPiD = 3.141592653589793238462643383279502884;

    auto eval_poly_deriv = [n](double z, double& pk, double& pp) {
        double p0 = 1.0;
        double p1 = 0.5 * (1.0 + 3.0 * z);
        double pkm1 = p0;
        pk = (n == 1) ? p1 : p0;
        if (n > 1) {
            for (int k = 2; k <= n; ++k) {
                const double dk = static_cast<double>(k);
                const double a =
                    (2.0 * dk - 1.0) * (2.0 * dk + 1.0) * z + 1.0;
                const double b = (dk - 1.0) * (2.0 * dk + 1.0);
                const double c = (dk + 1.0) * (2.0 * dk - 1.0);
                const double p2 = (a * p1 - b * p0) / c;
                p0 = p1;
                p1 = p2;
            }
            pk = p1;
            pkm1 = p0;
        }
        const double dn = static_cast<double>(n);
        pp = (dn * (1.0 - (2.0 * dn + 1.0) * z) * pk +
              2.0 * dn * (dn + 1.0) * pkm1) /
             ((2.0 * dn + 1.0) * (1.0 - z * z));
    };

    for (int i = 0; i < n; ++i) {
        const double theta =
            kPiD * (4.0 * static_cast<double>(i) + 5.0) /
            (4.0 * static_cast<double>(n) + 4.0);
        double z = std::cos(theta);
        double pk = 0.0;
        double pp = 0.0;

        for (int iter = 0; iter < 100; ++iter) {
            eval_poly_deriv(z, pk, pp);
            double sum_inv = 0.0;
            for (int j = 0; j < i; ++j) {
                sum_inv += 1.0 / (z - x[static_cast<std::size_t>(j)]);
            }
            const double dz = pk / (pp - pk * sum_inv);
            z -= dz;
            if (std::fabs(dz) <= 1e-15 * (1.0 + std::fabs(z))) break;
        }
        eval_poly_deriv(z, pk, pp);
        x[static_cast<std::size_t>(i)] = z;
        w[static_cast<std::size_t>(i)] = 4.0 / ((1.0 - z * z) * pp * pp);
    }
}

void push_pt(std::vector<Real>& l0, std::vector<Real>& l1,
             std::vector<Real>& l2, std::vector<Real>& w,
             double a, double b, double c, double wt) {
    l0.push_back(EM_R(a));
    l1.push_back(EM_R(b));
    l2.push_back(EM_R(c));
    w.push_back(EM_R(wt));
}

void push_sym3(std::vector<Real>& l0, std::vector<Real>& l1,
               std::vector<Real>& l2, std::vector<Real>& w,
               double a, double b, double wt) {
    push_pt(l0, l1, l2, w, a, b, b, wt);
    push_pt(l0, l1, l2, w, b, a, b, wt);
    push_pt(l0, l1, l2, w, b, b, a, wt);
}

void push_sym6(std::vector<Real>& l0, std::vector<Real>& l1,
               std::vector<Real>& l2, std::vector<Real>& w,
               double a, double b, double c, double wt) {
    push_pt(l0, l1, l2, w, a, b, c, wt);
    push_pt(l0, l1, l2, w, a, c, b, wt);
    push_pt(l0, l1, l2, w, b, a, c, wt);
    push_pt(l0, l1, l2, w, b, c, a, wt);
    push_pt(l0, l1, l2, w, c, a, b, wt);
    push_pt(l0, l1, l2, w, c, b, a, wt);
}

}  // namespace

LineQuadrature LineQuadrature::create(int n) {
    if (n <= 0) {
        throw std::invalid_argument("LineQuadrature::create requires n > 0");
    }
    std::vector<double> xd, wd;
    gauss_legendre_m11(n, xd, wd);

    LineQuadrature q;
    q.x_.resize(static_cast<std::size_t>(n));
    q.w_.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        q.x_[idx] = EM_R(0.5 * (xd[idx] + 1.0));
        q.w_[idx] = EM_R(0.5 * wd[idx]);
    }
    return q;
}

TriangleQuadrature TriangleQuadrature::create(int requested_pts) {
    if (requested_pts <= 0) {
        throw std::invalid_argument(
            "TriangleQuadrature::create requires requested_pts > 0");
    }

    TriangleQuadrature q;

    if (requested_pts == 1) {
        push_pt(q.l0_, q.l1_, q.l2_, q.w_, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0);
        return q;
    }

    if (requested_pts <= 3) {
        push_sym3(q.l0_, q.l1_, q.l2_, q.w_, 2.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0);
        return q;
    }

    if (requested_pts == 4) {
        // Degree-3 symmetric Dunavant 4-point rule
        push_pt(q.l0_, q.l1_, q.l2_, q.w_, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0,
                -27.0 / 48.0);
        push_sym3(q.l0_, q.l1_, q.l2_, q.w_, 0.6, 0.2, 25.0 / 48.0);
        return q;
    }

    if (requested_pts == 7) {
        // Degree-5 symmetric Dunavant 7-point rule (exact sqrt(15) form, matching c_code)
        const double s15 = std::sqrt(15.0);
        const double a1 = (6.0 - s15) / 21.0;
        const double b1 = (9.0 + 2.0 * s15) / 21.0;
        const double w1 = (155.0 - s15) / 1200.0;
        const double a2 = (6.0 + s15) / 21.0;
        const double b2 = (9.0 - 2.0 * s15) / 21.0;
        const double w2 = (155.0 + s15) / 1200.0;

        push_pt(q.l0_, q.l1_, q.l2_, q.w_, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0,
                9.0 / 40.0);
        push_sym3(q.l0_, q.l1_, q.l2_, q.w_, b1, a1, w1);
        push_sym3(q.l0_, q.l1_, q.l2_, q.w_, b2, a2, w2);
        return q;
    }

    if (requested_pts == 13) {
        // Degree-7 symmetric Dunavant 13-point rule
        push_pt(q.l0_, q.l1_, q.l2_, q.w_, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0,
                -0.149570044467682);
        push_sym3(q.l0_, q.l1_, q.l2_, q.w_, 0.479308067841920,
                  0.260345966079040, 0.175615257433208);
        push_sym3(q.l0_, q.l1_, q.l2_, q.w_, 0.869739794195568,
                  0.065130102902216, 0.053347235608838);
        push_sym6(q.l0_, q.l1_, q.l2_, q.w_, 0.638444188569810,
                  0.312865496004874, 0.048690315425316, 0.077113760890257);
        return q;
    }

    // Stroud conical product rule: m x m Gauss-Jacobi(1,0) x Gauss-Legendre.
    // For requested_pts == 16 (default near tier), m = 4 (16 pts), matching c_code identically.
    int m = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(requested_pts))));
    if (m < 2) m = 2;
    const auto n = static_cast<std::size_t>(m * m);

    std::vector<double> uj, wj, vl, wl;
    gauss_jacobi_10_m11(m, uj, wj);
    gauss_legendre_m11(m, vl, wl);

    q.l0_.reserve(n);
    q.l1_.reserve(n);
    q.l2_.reserve(n);
    q.w_.reserve(n);

    for (int i = 0; i < m; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double s = 0.5 * (1.0 + uj[iu]);
        const double oms = 1.0 - s;
        for (int j = 0; j < m; ++j) {
            const auto jv = static_cast<std::size_t>(j);
            const double t = 0.5 * (1.0 + vl[jv]);
            q.l0_.push_back(EM_R(s));
            q.l1_.push_back(EM_R(oms * t));
            q.l2_.push_back(EM_R(oms * (1.0 - t)));
            q.w_.push_back(EM_R(0.25 * wj[iu] * wl[jv]));
        }
    }
    return q;
}

}  // namespace fd_em
