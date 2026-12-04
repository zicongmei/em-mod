#pragma once

#include <array>
#include <vector>

#include "hob_em/precision.hpp"

namespace hob_em {

inline constexpr int kHobMaxOrder = 8;

// 1D Gauss-Legendre quadrature rule on [-1, 1] (sum of weights = 2).
struct GaussLegendre1D {
    int n = 0;
    std::vector<Real> x;
    std::vector<Real> w;

    static GaussLegendre1D create(int n);
};

// Tensor-product 2D Gauss-Legendre quadrature rule on [-1, 1]^2.
struct GaussLegendre2D {
    int n1d = 0;
    int m_pts = 0;
    std::vector<Real> p;
    std::vector<Real> s;
    std::vector<Real> w;

    static GaussLegendre2D create(int n1d);
};

// Duffy 4-subtriangle decomposition of [-1, 1]^2 around singular apex (pa, sa).
struct DuffySubTriangle {
    Real bx;
    Real by;
    Real cx;
    Real cy;
};

struct DuffyRule {
    static constexpr std::array<DuffySubTriangle, 4> kSubTriangles = {{
        {EM_R(1.0), EM_R(-1.0), EM_R(1.0), EM_R(1.0)},
        {EM_R(1.0), EM_R(1.0), EM_R(-1.0), EM_R(1.0)},
        {EM_R(-1.0), EM_R(1.0), EM_R(-1.0), EM_R(-1.0)},
        {EM_R(-1.0), EM_R(-1.0), EM_R(1.0), EM_R(-1.0)},
    }};

    static constexpr std::array<Real, 4> sub_areas(Real pa, Real sa) noexcept {
        return {EM_R(1.0) - pa, EM_R(1.0) - sa, EM_R(1.0) + pa, EM_R(1.0) + sa};
    }
};

/*
 * Evaluate normalized Legendre polynomials P_hat_j(x) = sqrt((2j+1)/2) * P_j(x)
 * for j = 0 .. order-1 at x in [-1, 1].
 */
void eval_legendre_norm(int order, Real x, Real* p_out) noexcept;

/*
 * Evaluate Sarkar/Zhang Modified Legendre longitudinal basis functions and
 * their first derivatives for i = 0 .. order at x in [-1, 1]:
 *   i = 0:      f_0(x) = (1 - x) / 2,         f_0'(x) = -1/2
 *   i = 1:      f_1(x) = (1 + x) / 2,         f_1'(x) = +1/2
 *   i >= 2:     f_i(x) = (P_i(x) - P_{i-2}(x)) / sqrt(2*(2i-1))
 *               f_i'(x) = sqrt((2i-1)/2) * P_{i-1}(x)
 */
void eval_mod_legendre(int order, Real x, Real* f_out, Real* df_out) noexcept;

}  // namespace hob_em
