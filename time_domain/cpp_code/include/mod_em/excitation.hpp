#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "linalg/dense_matrix.hpp"
#include "mod_em/constants.hpp"
#include "mod_em/laguerre.hpp"
#include "mod_em/spatial_basis.hpp"
#include "mod_em/vec3.hpp"

namespace mod_em {

// Abstract transient temporal waveform f(t) with analytical derivative df/dt
// and effective time window [0, effective_duration()] for Laguerre projection & App. C s_opt.
class TemporalPulse {
  public:
    virtual ~TemporalPulse() = default;

    virtual std::string name() const = 0;
    virtual double eval(double t) const noexcept = 0;
    virtual double eval_derivative(double t) const noexcept = 0;
    virtual double effective_duration() const noexcept = 0;

    // Convenience helper delegating to Appendix C Eq. (C.33).
    double optimal_laguerre_scale() const;
};

// Standard Gaussian pulse: A * exp(-(t - t0)^2 / (2 sigma^2)) [Dissertation Eq. (5.6), (C.34)].
class GaussianPulse final : public TemporalPulse {
  public:
    GaussianPulse(double amplitude, double t0, double sigma);

    std::string name() const override { return "gaussian"; }
    double eval(double t) const noexcept override;
    double eval_derivative(double t) const noexcept override;
    double effective_duration() const noexcept override;

  private:
    double amplitude_;
    double t0_;
    double sigma_;
};

// Light-meter Gaussian pulse [Dissertation Eqs. (3.34)-(3.35)]:
//   f(t) = A * (4 / (sqrt(pi) * T_lm)) * exp(-((4 / T_lm) * (c0 * (t - t0)))^2).
class LightMeterGaussianPulse final : public TemporalPulse {
  public:
    LightMeterGaussianPulse(double amplitude, double t0_lm, double width_lm);

    std::string name() const override { return "gaussian_lm"; }
    double eval(double t) const noexcept override;
    double eval_derivative(double t) const noexcept override;
    double effective_duration() const noexcept override;

  private:
    double amplitude_;
    double t0_sec_;
    double width_lm_;
    double scale_factor_;
    double inv_tau_;
};

// Differentiated Gaussian pulse (zero DC): A * (-(t - t0)/sigma) * exp(0.5 - (t - t0)^2 / (2 sigma^2))
// normalized to unit peak magnitude when amplitude == 1 (Jung, Mei, Sarkar, PIER 2011).
class GaussianDerivativePulse final : public TemporalPulse {
  public:
    GaussianDerivativePulse(double amplitude, double t0, double sigma);

    std::string name() const override { return "gaussian_deriv"; }
    double eval(double t) const noexcept override;
    double eval_derivative(double t) const noexcept override;
    double effective_duration() const noexcept override;

  private:
    double amplitude_;
    double t0_;
    double sigma_;
};

// Modulated Gaussian pulse: A * exp(-(t - t0)^2 / (2 sigma^2)) * sin(2 pi f0 (t - t0)).
class ModulatedGaussianPulse final : public TemporalPulse {
  public:
    ModulatedGaussianPulse(double amplitude, double t0, double sigma, double center_freq_hz);

    std::string name() const override { return "modulated_gaussian"; }
    double eval(double t) const noexcept override;
    double eval_derivative(double t) const noexcept override;
    double effective_duration() const noexcept override;

  private:
    double amplitude_;
    double t0_;
    double sigma_;
    double omega0_;
};

// Strictly time-limited smooth raised-cosine / triangular pulse.
class TriangularPulse final : public TemporalPulse {
  public:
    TriangularPulse(double amplitude, double t_start, double duration);

    std::string name() const override { return "triangular"; }
    double eval(double t) const noexcept override;
    double eval_derivative(double t) const noexcept override;
    double effective_duration() const noexcept override;

  private:
    double amplitude_;
    double t_start_;
    double duration_;
};

// Tabulated discrete pulse interpolated by natural cubic splines (supports T-pulse, Ch. 3.6.1).
class TabulatedSplinePulse final : public TemporalPulse {
  public:
    TabulatedSplinePulse(std::vector<double> times, std::vector<double> values);

    static TabulatedSplinePulse load_from_file(const std::string& path);

    std::string name() const override { return "tabulated_spline"; }
    double eval(double t) const noexcept override;
    double eval_derivative(double t) const noexcept override;
    double effective_duration() const noexcept override;

  private:
    std::vector<double> t_;
    std::vector<double> y_;
    std::vector<double> b_;
    std::vector<double> c_;
    std::vector<double> d_;
};

// Abstract electromagnetic excitation source (PEC solver supports ONLY PlaneWave or WireDeltaGap).
class ExcitationSource {
  public:
    virtual ~ExcitationSource() = default;

    virtual std::string description() const = 0;

    // Estimate recommended Appendix C Laguerre scaling factor s_opt for this excitation.
    virtual double estimate_optimal_scale(const BasisSpace& space) const = 0;

    // Assemble tested Laguerre excitation matrix V(m, i) of size N x (I + 1):
    //   V_{m,i} = int_S f_m(r) . [ int_0^inf phi_i(st) E^i(r, t) d(st) ] dS
    // (or delta-gap voltage projection on wire/junction port).
    virtual linalg::DenseMatrix<Real> assemble_tested_laguerre(
        const BasisSpace& space,
        const ThreeTermLaguerreBasis& temporal,
        std::size_t tri_quad_points = 7,
        std::size_t wire_quad_points = 6) const = 0;
};

// Transient uniform plane wave: E^i(r, t) = E0 * pulse(t - (r - r_ref) . k_hat / c_0).
class PlaneWaveSource final : public ExcitationSource {
  public:
    PlaneWaveSource(Vec3 propagation_dir,
                    Vec3 polarization_e0,
                    Vec3 reference_point,
                    std::shared_ptr<const TemporalPulse> pulse);

    std::string description() const override { return "plane_wave"; }
    double estimate_optimal_scale(const BasisSpace& space) const override;

    linalg::DenseMatrix<Real> assemble_tested_laguerre(
        const BasisSpace& space,
        const ThreeTermLaguerreBasis& temporal,
        std::size_t tri_quad_points = 7,
        std::size_t wire_quad_points = 6) const override;

    const Vec3& k_hat() const noexcept { return k_hat_; }
    const Vec3& e0() const noexcept { return e0_; }
    const Vec3& reference_point() const noexcept { return r_ref_; }
    const TemporalPulse& pulse() const noexcept { return *pulse_; }

  private:
    Vec3 k_hat_;
    Vec3 e0_;
    Vec3 r_ref_;
    std::shared_ptr<const TemporalPulse> pulse_;
};

// Delta-gap voltage generator placed strictly on one or more thin-wire interior nodes
// or wire-to-surface attachment junctions (RWG surface edges are strictly forbidden).
class WireDeltaGapSource final : public ExcitationSource {
  public:
    struct PortSpec {
        bool by_basis_id = false;
        std::size_t basis_id = 0;
        Vec3 position;
        double weight = 1.0;  // +1 or -1 orientation / scaling
    };

    WireDeltaGapSource(std::vector<PortSpec> ports,
                       std::shared_ptr<const TemporalPulse> pulse);

    static WireDeltaGapSource at_position(const Vec3& pos,
                                          std::shared_ptr<const TemporalPulse> pulse,
                                          double weight = 1.0);
    static WireDeltaGapSource at_basis(std::size_t basis_id,
                                       std::shared_ptr<const TemporalPulse> pulse,
                                       double weight = 1.0);

    std::string description() const override { return "wire_voltage"; }
    double estimate_optimal_scale(const BasisSpace& space) const override;

    linalg::DenseMatrix<Real> assemble_tested_laguerre(
        const BasisSpace& space,
        const ThreeTermLaguerreBasis& temporal,
        std::size_t tri_quad_points = 7,
        std::size_t wire_quad_points = 6) const override;

    // Resolve and validate all ports against `space`. Throws std::invalid_argument
    // if a port resolves to an RWG surface edge or out-of-range basis index.
    std::vector<std::pair<std::size_t, double>> resolve_ports(const BasisSpace& space) const;

  private:
    std::vector<PortSpec> ports_;
    std::shared_ptr<const TemporalPulse> pulse_;
};

}  // namespace mod_em
