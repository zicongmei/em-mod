#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "mod_em/constants.hpp"

namespace mod_em {

// Models the three-term associated Laguerre temporal basis and retarded shift
// integrals from Mei et al. (IEEE TAP 2011) and Zicong Mei's Dissertation (Ch. 3, App. A-C):
//
//   phi_p(x) = exp(-x/2) * L_p(x)                                        [Eq. (2.17), (C.1)]
//   u_n(t)   = sum_{j=0}^{I} u_{n,j} * (phi_j - 2 phi_{j+1} + phi_{j+2}) [Eq. (3.1)]
//   I_n(t)   = (s/2) * sum_{j=0}^{I} u_{n,j} * (phi_j - phi_{j+2})       [Eq. (3.4)]
//   u_n''(t) = (s^2/4) * sum_{j} e_{n,j} phi_j(st)                       [Eq. (3.7)]
//   u_n(t)   = sum_{j} d_{n,j} phi_j(st)                                 [Eq. (3.8)]
class ThreeTermLaguerreBasis {
  public:
    ThreeTermLaguerreBasis(double scale_s, std::size_t max_degree);

    double scale_s() const noexcept { return scale_s_; }
    std::size_t max_degree() const noexcept { return max_degree_; }
    std::size_t num_degrees() const noexcept { return max_degree_ + 1; }

    // Evaluate associated Laguerre functions phi_0(x), ..., phi_{max_p}(x) for x >= 0.
    // Returns zero vector for x < 0 (causal support).
    static void eval_phi_sequence(double x, std::size_t max_p, std::vector<double>& phi_out);

    // Evaluate the shift integral I_{i,j}(x) = int_0^inf phi_i(u) phi_j(u - x) du [Eq. (A.15)]
    // for lag k = i - j >= 0. For k == 0 returns exp(-x/2); for k >= 1 returns phi_k(x) - phi_{k-1}(x).
    static double shift_integral(std::size_t lag, double x);

    // Evaluate the non-singular retarded Green's kernels G_k(R) = I_{i,i-k}(sR/c) / (4 pi R)
    // for k = 1, ..., max_lag using cancellation-free L^{(1)}_{k-1} form for small x = sR/c
    // (exact down to R = 0 where G_k(0) = -s / (4 pi c) [Eq. (B.6)]) and bounded recurrence
    // (phi_k(x) - phi_{k-1}(x)) / (4 pi R) for larger x.
    // Writes G_k(R) into g_out[k - 1] for k = 1 .. max_lag.
    void eval_retarded_greens(double distance_r,
                              std::size_t max_lag,
                              std::vector<double>& g_out) const;

    // Evaluate the static-extracted smooth Yukawa remainder:
    //   (exp(-s R / (2 c_0)) - 1) / (4 pi R)  [Appendix B, Eq. (B.7)]
    // Exact limit at R = 0 is -s / (8 pi c_0).
    double eval_yukawa_smooth(double distance_r) const noexcept;

    // Evaluate the full static-like j == i kernel exp(-s R / (2 c_0)) / (4 pi R) for R > 0.
    double eval_instantaneous_kernel(double distance_r) const noexcept;

    // Laguerre transform f_i = int_0^inf phi_i(s t) f(t) d(s t) for i = 0 .. max_degree [Eq. (A.7)].
    // Uses composite high-order Gauss-Legendre integration over [0, t_max].
    std::vector<double> project_signal(const std::function<double(double)>& f,
                                       double t_max,
                                       std::size_t num_panels = 64,
                                       std::size_t panel_order = 16) const;

    // Reconstruct time-domain electric current I(t) = du/dt [Eq. (3.4)] at a single time t >= 0
    // from Hertz vector potential expansion coefficients u_0 .. u_I.
    double reconstruct_current(const Real* u_coeffs, double time_t) const;

    // Reconstruct time-domain Hertz potential u(t) [Eq. (3.1)] at a single time t >= 0.
    double reconstruct_hertz(const Real* u_coeffs, double time_t) const;

    // Compute Appendix C optimum scaling factor s_opt = sqrt(4 m_2 / m_1) [Eq. (C.33)]
    // directly from signal f(t) and its derivative df/dt on [0, t_max].
    static double compute_optimal_scale(const std::function<double(double)>& f,
                                        const std::function<double(double)>& df_dt,
                                        double t_max,
                                        std::size_t num_panels = 64,
                                        std::size_t panel_order = 16);

    // Recombination coefficients from Eqs. (3.7)-(3.9):
    //   e_{n,j} = u_{n,j-2} + 2 u_{n,j-1} + u_{n,j}
    //   d_{n,j} = u_{n,j-2} - 2 u_{n,j-1} + u_{n,j}
    // Past-only parts (excluding unknown u_{n,i}):
    //   e_past = u_{n,i-2} + 2 u_{n,i-1}
    //   d_past = u_{n,i-2} - 2 u_{n,i-1}
    static double recombine_e_past(double u_im1, double u_im2) noexcept {
        return u_im2 + 2.0 * u_im1;
    }
    static double recombine_d_past(double u_im1, double u_im2) noexcept {
        return u_im2 - 2.0 * u_im1;
    }

  private:
    double scale_s_ = 1.0e9;
    std::size_t max_degree_ = 0;
};

}  // namespace mod_em
