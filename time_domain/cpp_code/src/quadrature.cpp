#include "mod_em/quadrature.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mod_em/constants.hpp"

namespace mod_em {

GaussLegendreRule::GaussLegendreRule(std::size_t order) {
    if (order == 0) {
        throw std::invalid_argument("GaussLegendreRule requires order >= 1");
    }
    nodes_m11_.resize(order);
    weights_m11_.resize(order);
    nodes_01_.resize(order);
    weights_01_.resize(order);

    const std::size_t half = (order + 1) / 2;
    for (std::size_t i = 0; i < half; ++i) {
        double z = std::cos(physics::kPi * (static_cast<double>(i) + 0.75) /
                            (static_cast<double>(order) + 0.5));
        double dp = 0.0;
        for (int iter = 0; iter < 60; ++iter) {
            double p0 = 1.0;
            double p1 = z;
            for (std::size_t k = 2; k <= order; ++k) {
                double dk = static_cast<double>(k);
                double pk = ((2.0 * dk - 1.0) * z * p1 - (dk - 1.0) * p0) / dk;
                p0 = p1;
                p1 = pk;
            }
            dp = static_cast<double>(order) * (z * p1 - p0) / (z * z - 1.0);
            double step = p1 / dp;
            z -= step;
            if (std::abs(step) < 1e-15) {
                break;
            }
        }
        double w = 2.0 / ((1.0 - z * z) * dp * dp);
        nodes_m11_[i] = -z;
        nodes_m11_[order - 1 - i] = z;
        weights_m11_[i] = w;
        weights_m11_[order - 1 - i] = w;
    }

    for (std::size_t i = 0; i < order; ++i) {
        nodes_01_[i] = 0.5 * (nodes_m11_[i] + 1.0);
        weights_01_[i] = 0.5 * weights_m11_[i];
    }
}

namespace {

// Evaluate Jacobi polynomial P_n^{(alpha=1, beta=0)}(x) and its derivative dP_n/dx.
void eval_jacobi_10(std::size_t n, double x, double& pn, double& dpn) {
    if (n == 0) {
        pn = 1.0;
        dpn = 0.0;
        return;
    }
    double p_prev = 1.0;
    double p_curr = 0.5 + 1.5 * x;  // P_1^{(1,0)}(x) = (1 + 3x)/2
    for (std::size_t k = 2; k <= n; ++k) {
        double dk = static_cast<double>(k);
        // Standard 3-term recurrence for alpha=1, beta=0 (alpha+beta=1):
        //   2 k (k + 1) (2k - 1) P_k = (2k)[(2k-1)(2k+1) x + 1] P_{k-1} - 2 k (k - 1) (2k + 1) P_{k-2}
        double a = 2.0 * dk * (dk + 1.0) * (2.0 * dk - 1.0);
        double b = 2.0 * dk * ((2.0 * dk - 1.0) * (2.0 * dk + 1.0) * x + 1.0);
        double c = 2.0 * dk * (dk - 1.0) * (2.0 * dk + 1.0);
        double p_next = (b * p_curr - c * p_prev) / a;
        p_prev = p_curr;
        p_curr = p_next;
    }
    pn = p_curr;
    // Derivative identity for Jacobi(alpha=1, beta=0):
    //   (2n + 1)(1 - x^2) P_n'(x) = n [ 1 - (2n + 1) x ] P_n(x) + 2 n (n + 1) P_{n-1}(x)
    // Wait: let's verify standard formula:
    //   (2n+a+b)(1-x^2) P_n' = n [(a-b) - (2n+a+b) x] P_n + 2 (n+a)(n+b) P_{n-1}
    // For a=1, b=0: a+b=1, a-b=1, (n+a)(n+b) = (n+1)*n.
    double dn = static_cast<double>(n);
    dpn = (dn * (1.0 - (2.0 * dn + 1.0) * x) * p_curr + 2.0 * (dn + 1.0) * dn * p_prev) /
          ((2.0 * dn + 1.0) * (1.0 - x * x));
}

}  // namespace

GaussJacobi10Rule::GaussJacobi10Rule(std::size_t order) {
    if (order == 0) {
        throw std::invalid_argument("GaussJacobi10Rule requires order >= 1");
    }
    nodes_.resize(order);
    weights_.resize(order);

    const double dn = static_cast<double>(order);
    for (std::size_t i = 0; i < order; ++i) {
        // Initial guess from asymptotic Jacobi zero formula (descending order, then reverse).
        double theta = physics::kPi * (static_cast<double>(i) + 1.0) / (dn + 1.0);
        double x = std::cos(theta);
        for (int iter = 0; iter < 80; ++iter) {
            double pn = 0.0, dpn = 0.0;
            eval_jacobi_10(order, x, pn, dpn);
            // Deflate previously found roots to guarantee distinct roots.
            double sum_inv = 0.0;
            for (std::size_t j = 0; j < i; ++j) {
                sum_inv += 1.0 / (x - nodes_[j]);
            }
            double step = pn / (dpn - pn * sum_inv);
            x -= step;
            if (std::abs(step) < 1e-15) {
                break;
            }
        }
        double pn = 0.0, dpn = 0.0;
        eval_jacobi_10(order, x, pn, dpn);
        nodes_[i] = x;
        // Weight for alpha=1, beta=0:
        //   w_i = 2^(a+b+1) Gamma(n+a+1) Gamma(n+b+1) / [n! Gamma(n+a+b+1) (1-x^2) (P_n')^2]
        //   = 4 * (n+1)! * n! / [n! * (n+1)! * (1-x^2) * (P_n')^2]
        //   = 4 / ((1 - x^2) * (P_n'(x))^2)
        weights_[i] = 4.0 / ((1.0 - x * x) * dpn * dpn);
    }

    // Sort ascending by node coordinate for deterministic ordering.
    std::vector<std::size_t> perm(order);
    for (std::size_t i = 0; i < order; ++i) perm[i] = i;
    std::sort(perm.begin(), perm.end(),
              [&](std::size_t a, std::size_t b) { return nodes_[a] < nodes_[b]; });
    std::vector<double> sorted_x(order), sorted_w(order);
    for (std::size_t i = 0; i < order; ++i) {
        sorted_x[i] = nodes_[perm[i]];
        sorted_w[i] = weights_[perm[i]];
    }
    nodes_ = std::move(sorted_x);
    weights_ = std::move(sorted_w);
}

TriangleQuadratureRule TriangleQuadratureRule::stroud_conical(std::size_t order_1d) {
    GaussJacobi10Rule jac(order_1d);
    GaussLegendreRule leg(order_1d);

    // Reference triangle integral:
    //   2 * int_0^1 (1 - u) [ int_0^1 f(u, (1-u)v, (1-u)(1-v)) dv ] du
    // With u = (1 + x_j)/2, (1 - u) = (1 - x_j)/2, du = dx_j / 2:
    //   2 * (1 - u) du = 2 * ((1 - x_j)/2) * (dx_j/2) = 0.5 * (1 - x_j) dx_j.
    // And v = (1 + x_l)/2, dv = 0.5 * dx_l => total weight = 0.25 * w_j * w_l_m11
    // = 0.5 * w_j * w_l_01. Note sum(w_j) = int_{-1}^1 (1-x) dx = 2, so sum(0.5*w_j*w_l_01) = 1.0!
    std::vector<Sample> samples;
    samples.reserve(order_1d * order_1d);
    for (std::size_t i = 0; i < order_1d; ++i) {
        const double u = 0.5 * (1.0 + jac.nodes()[i]);
        const double w_u = 0.5 * jac.weights()[i];
        for (std::size_t j = 0; j < order_1d; ++j) {
            const double v = leg.nodes_01()[j];
            const double w = w_u * leg.weights_01()[j];
            samples.push_back(Sample{{u, (1.0 - u) * v, (1.0 - u) * (1.0 - v)}, w});
        }
    }
    return TriangleQuadratureRule(std::move(samples));
}

namespace {

void append_sym3(std::vector<TriangleQuadratureRule::Sample>& out,
                 double a, double b, double w) {
    out.push_back({{a, b, b}, w});
    out.push_back({{b, a, b}, w});
    out.push_back({{b, b, a}, w});
}

void append_sym6(std::vector<TriangleQuadratureRule::Sample>& out,
                 double a, double b, double c, double w) {
    out.push_back({{a, b, c}, w});
    out.push_back({{a, c, b}, w});
    out.push_back({{b, a, c}, w});
    out.push_back({{b, c, a}, w});
    out.push_back({{c, a, b}, w});
    out.push_back({{c, b, a}, w});
}

}  // namespace

TriangleQuadratureRule TriangleQuadratureRule::create(std::size_t min_points) {
    std::vector<Sample> samples;
    if (min_points <= 1) {
        samples.push_back({{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}, 1.0});
        return TriangleQuadratureRule(std::move(samples));
    }
    if (min_points <= 3) {
        // Degree-2 symmetric Dunavant 3-point rule (positive weights)
        append_sym3(samples, 2.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0);
        return TriangleQuadratureRule(std::move(samples));
    }
    if (min_points <= 4) {
        // Degree-3 symmetric 4-point Stroud/Dunavant rule (or 6-point positive-weight rule;
        // use 6-point Dunavant degree-4 rule with strictly positive weights for stability!)
        const double a1 = 0.816847572980459;
        const double b1 = 0.091576213509771;
        const double w1 = 0.109951743655322;
        const double a2 = 0.108103018168070;
        const double b2 = 0.445948490915965;
        const double w2 = 0.223381589678011;
        append_sym3(samples, a1, b1, w1);
        append_sym3(samples, a2, b2, w2);
        return TriangleQuadratureRule(std::move(samples));
    }
    if (min_points <= 7) {
        // Degree-5 symmetric Dunavant 7-point rule (all positive weights)
        samples.push_back({{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}, 0.225});
        const double a1 = 0.059715871789770;
        const double b1 = 0.470142064105115;
        const double w1 = 0.132394152788506;
        const double a2 = 0.797426985353087;
        const double b2 = 0.101286507323456;
        const double w2 = 0.125939180544827;
        append_sym3(samples, a1, b1, w1);
        append_sym3(samples, a2, b2, w2);
        return TriangleQuadratureRule(std::move(samples));
    }
    if (min_points <= 12) {
        // Degree-6 symmetric Dunavant 12-point rule (all positive weights)
        append_sym3(samples, 0.501426509658179, 0.249286745170910, 0.116786275726379);
        append_sym3(samples, 0.873821971016996, 0.063089014491502, 0.050844906370207);
        append_sym6(samples, 0.053145049844816, 0.310352451033785, 0.636502499121399,
                    0.082851075618374);
        return TriangleQuadratureRule(std::move(samples));
    }
    if (min_points <= 16) {
        // Degree-7 symmetric Dunavant 16-point rule (all positive weights)
        samples.push_back({{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}, 0.144315607677787});
        append_sym3(samples, 0.081414823414554, 0.459292588292723, 0.095091634267285);
        append_sym3(samples, 0.658861384496480, 0.170569307751760, 0.103217370534718);
        append_sym3(samples, 0.898905543365938, 0.050547228317031, 0.032458497623198);
        append_sym6(samples, 0.008394777409958, 0.263112829634638, 0.728492392955404,
                    0.027230314174435);
        return TriangleQuadratureRule(std::move(samples));
    }

    // For > 16 points (Appendix D high-order integration), build Stroud conical product rule.
    std::size_t order_1d = static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(min_points))));
    if (order_1d < 5) order_1d = 5;
    return stroud_conical(order_1d);
}

}  // namespace mod_em
