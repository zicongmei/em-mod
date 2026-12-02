#include "mod_em/laguerre.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mod_em/quadrature.hpp"

namespace mod_em {

ThreeTermLaguerreBasis::ThreeTermLaguerreBasis(double scale_s, std::size_t max_degree)
    : scale_s_(scale_s), max_degree_(max_degree) {
    if (!(scale_s_ > 0.0) || !std::isfinite(scale_s_)) {
        throw std::invalid_argument("ThreeTermLaguerreBasis requires finite positive scale_s");
    }
}

void ThreeTermLaguerreBasis::eval_phi_sequence(double x,
                                               std::size_t max_p,
                                               std::vector<double>& phi_out) {
    phi_out.assign(max_p + 1, 0.0);
    if (x < 0.0 || x > 1400.0) {
        return;
    }
    const double e = std::exp(-0.5 * x);
    phi_out[0] = e;
    if (max_p == 0) return;

    phi_out[1] = (1.0 - x) * e;
    for (std::size_t k = 2; k <= max_p; ++k) {
        const double dk = static_cast<double>(k);
        phi_out[k] = ((2.0 * dk - 1.0 - x) * phi_out[k - 1] - (dk - 1.0) * phi_out[k - 2]) / dk;
    }
}

double ThreeTermLaguerreBasis::shift_integral(std::size_t lag, double x) {
    if (x < 0.0 || x > 1400.0) return 0.0;
    const double e = std::exp(-0.5 * x);
    if (lag == 0) return e;
    if (lag == 1) return -x * e;

    double p_prev = e;
    double p_curr = (1.0 - x) * e;
    for (std::size_t k = 2; k <= lag; ++k) {
        const double dk = static_cast<double>(k);
        double p_next = ((2.0 * dk - 1.0 - x) * p_curr - (dk - 1.0) * p_prev) / dk;
        p_prev = p_curr;
        p_curr = p_next;
    }
    return p_curr - p_prev;
}

void ThreeTermLaguerreBasis::eval_retarded_greens(double distance_r,
                                                  std::size_t max_lag,
                                                  std::vector<double>& g_out) const {
    g_out.assign(max_lag, 0.0);
    if (max_lag == 0) return;

    const double x = scale_s_ * distance_r / physics::kSpeedOfLight;
    if (x > 1400.0) return;

    const double e = std::exp(-0.5 * x);

    // For small dimensionless delay x = s R / c_0, evaluate using the exact
    // cancellation-free identity:
    //   (phi_k(x) - phi_{k-1}(x)) / (4 pi R) = -(s / (4 pi c_0)) * exp(-x/2) * L_{k-1}^{(1)}(x) / k
    // which smoothly recovers the L'Hopital limit -s / (4 pi c_0) at R = 0 [Eq. (B.6)].
    if (x < 0.05) {
        const double pref = -scale_s_ / (physics::kFourPi * physics::kSpeedOfLight);
        double q_prev = e;  // exp(-x/2) * L_0^{(1)}(x) = exp(-x/2)
        g_out[0] = pref * q_prev;
        if (max_lag == 1) return;

        double q_curr = (2.0 - x) * e;  // exp(-x/2) * L_1^{(1)}(x)
        g_out[1] = pref * (0.5 * q_curr);
        for (std::size_t m = 2; m < max_lag; ++m) {
            const double dm = static_cast<double>(m);
            double q_next = (2.0 - x / dm) * q_curr - q_prev;
            g_out[m] = pref * (q_next / (dm + 1.0));
            q_prev = q_curr;
            q_curr = q_next;
        }
        return;
    }

    // For moderate/large x, standard associated Laguerre recurrence stays bounded (|phi_k| <= 1).
    const double inv_4pir = physics::kInvFourPi / distance_r;
    double p_prev = e;
    double p_curr = (1.0 - x) * e;
    g_out[0] = (p_curr - p_prev) * inv_4pir;
    for (std::size_t k = 2; k <= max_lag; ++k) {
        const double dk = static_cast<double>(k);
        double p_next = ((2.0 * dk - 1.0 - x) * p_curr - (dk - 1.0) * p_prev) / dk;
        g_out[k - 1] = (p_next - p_curr) * inv_4pir;
        p_prev = p_curr;
        p_curr = p_next;
    }
}

double ThreeTermLaguerreBasis::eval_yukawa_smooth(double distance_r) const noexcept {
    const double y = 0.5 * scale_s_ * distance_r / physics::kSpeedOfLight;
    if (y <= 1e-7) {
        const double c0 = -scale_s_ / (2.0 * physics::kFourPi * physics::kSpeedOfLight);
        return c0 * (1.0 - y * (0.5 - y * (1.0 / 6.0 - y / 24.0)));
    }
    return std::expm1(-y) * physics::kInvFourPi / distance_r;
}

double ThreeTermLaguerreBasis::eval_instantaneous_kernel(double distance_r) const noexcept {
    const double y = 0.5 * scale_s_ * distance_r / physics::kSpeedOfLight;
    if (y > 700.0) return 0.0;
    return std::exp(-y) * physics::kInvFourPi / distance_r;
}

std::vector<double> ThreeTermLaguerreBasis::project_signal(
    const std::function<double(double)>& f,
    double t_max,
    std::size_t num_panels,
    std::size_t panel_order) const {
    std::vector<double> coeffs(num_degrees(), 0.0);
    if (t_max <= 0.0) return coeffs;

    const GaussLegendreRule gl(panel_order);
    const double dt = t_max / static_cast<double>(num_panels);
    std::vector<double> phi;

    for (std::size_t p = 0; p < num_panels; ++p) {
        const double t0 = static_cast<double>(p) * dt;
        for (std::size_t q = 0; q < gl.size(); ++q) {
            const double t = t0 + dt * gl.nodes_01()[q];
            const double f_val = f(t);
            if (f_val == 0.0) continue;
            const double w_st = scale_s_ * dt * gl.weights_01()[q] * f_val;
            eval_phi_sequence(scale_s_ * t, max_degree_, phi);
            for (std::size_t i = 0; i <= max_degree_; ++i) {
                coeffs[i] += w_st * phi[i];
            }
        }
    }
    return coeffs;
}

double ThreeTermLaguerreBasis::reconstruct_current(const Real* u_coeffs, double time_t) const {
    if (time_t < 0.0) return 0.0;
    std::vector<double> phi;
    eval_phi_sequence(scale_s_ * time_t, max_degree_ + 2, phi);

    // Eq. (3.4) reindexed with DC-loop alternating-tail cancellation:
    //   I(t) = (s / 2) * [ sum_{k=0}^{I} (u_k - u_{k-2}) phi_k(st)
    //                      - 0.5 * (u_{I-1} + u_I) * (phi_{I+1}(st) + phi_{I+2}(st)) ]
    // Preserves I(0) == 0 identically while annihilating the (-1)^k truncation ghost
    // produced when a unipolar pulse leaves a constant DC Hertz potential on closed PEC loops.
    double sum = 0.0;
    for (std::size_t k = 0; k <= max_degree_; ++k) {
        const double uk = static_cast<double>(u_coeffs[k]);
        const double ukm2 = (k >= 2) ? static_cast<double>(u_coeffs[k - 2]) : 0.0;
        sum += (uk - ukm2) * phi[k];
    }
    const double u_last = static_cast<double>(u_coeffs[max_degree_]);
    const double u_prev = (max_degree_ >= 1) ? static_cast<double>(u_coeffs[max_degree_ - 1]) : 0.0;
    sum -= 0.5 * (u_prev + u_last) * (phi[max_degree_ + 1] + phi[max_degree_ + 2]);
    return 0.5 * scale_s_ * sum;
}

double ThreeTermLaguerreBasis::reconstruct_hertz(const Real* u_coeffs, double time_t) const {
    if (time_t < 0.0) return 0.0;
    std::vector<double> phi;
    eval_phi_sequence(scale_s_ * time_t, max_degree_ + 2, phi);

    // Eq. (3.1): u(t) = sum_{j=0}^{I} u_j * (phi_j(st) - 2 phi_{j+1}(st) + phi_{j+2}(st))
    double sum = 0.0;
    for (std::size_t j = 0; j <= max_degree_; ++j) {
        sum += static_cast<double>(u_coeffs[j]) * (phi[j] - 2.0 * phi[j + 1] + phi[j + 2]);
    }
    return sum;
}

double ThreeTermLaguerreBasis::compute_optimal_scale(
    const std::function<double(double)>& f,
    const std::function<double(double)>& df_dt,
    double t_max,
    std::size_t num_panels,
    std::size_t panel_order) {
    if (!(t_max > 0.0)) {
        throw std::invalid_argument("compute_optimal_scale requires t_max > 0");
    }
    const GaussLegendreRule gl(panel_order);
    const double dt = t_max / static_cast<double>(num_panels);

    // Accumulate moments in double precision to avoid underflow on (ns)^2 scales [Eqs. (C.10)-(C.11)].
    double num_m1 = 0.0;  // int_0^inf t f(t)^2 dt
    double num_m2 = 0.0;  // int_0^inf t (df/dt)^2 dt
    for (std::size_t p = 0; p < num_panels; ++p) {
        const double t0 = static_cast<double>(p) * dt;
        for (std::size_t q = 0; q < gl.size(); ++q) {
            const double t = t0 + dt * gl.nodes_01()[q];
            const double w = dt * gl.weights_01()[q];
            const double fv = f(t);
            const double dfv = df_dt(t);
            num_m1 += w * t * fv * fv;
            num_m2 += w * t * dfv * dfv;
        }
    }
    if (!(num_m1 > 0.0) || !(num_m2 > 0.0)) {
        throw std::runtime_error("compute_optimal_scale: signal has zero energy or derivative");
    }
    // Eq. (C.33): s_opt = sqrt(4 m_2 / m_1)
    return std::sqrt(4.0 * num_m2 / num_m1);
}

}  // namespace mod_em
