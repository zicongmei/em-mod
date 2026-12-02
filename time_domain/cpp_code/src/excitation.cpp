#include "mod_em/excitation.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "mod_em/quadrature.hpp"

namespace mod_em {

double TemporalPulse::optimal_laguerre_scale() const {
    return ThreeTermLaguerreBasis::compute_optimal_scale(
        [this](double t) { return this->eval(t); },
        [this](double t) { return this->eval_derivative(t); },
        effective_duration());
}

// --- GaussianPulse ---

GaussianPulse::GaussianPulse(double amplitude, double t0, double sigma)
    : amplitude_(amplitude), t0_(t0), sigma_(sigma) {
    if (!(sigma_ > 0.0)) {
        throw std::invalid_argument("GaussianPulse requires sigma > 0");
    }
}

double GaussianPulse::eval(double t) const noexcept {
    if (t < 0.0) return 0.0;
    const double u = (t - t0_) / sigma_;
    return amplitude_ * std::exp(-0.5 * u * u);
}

double GaussianPulse::eval_derivative(double t) const noexcept {
    if (t < 0.0) return 0.0;
    const double u = (t - t0_) / sigma_;
    return -amplitude_ * (u / sigma_) * std::exp(-0.5 * u * u);
}

double GaussianPulse::effective_duration() const noexcept {
    return std::max(t0_ + 8.0 * sigma_, 12.0 * sigma_);
}

// --- LightMeterGaussianPulse [Dissertation Eqs. (3.34)-(3.35)] ---

LightMeterGaussianPulse::LightMeterGaussianPulse(double amplitude, double t0_lm, double width_lm)
    : amplitude_(amplitude),
      t0_sec_(t0_lm / physics::kSpeedOfLight),
      width_lm_(width_lm),
      scale_factor_(4.0 / (std::sqrt(physics::kPi) * width_lm)),
      inv_tau_(4.0 * physics::kSpeedOfLight / width_lm) {
    if (!(width_lm_ > 0.0)) {
        throw std::invalid_argument("LightMeterGaussianPulse requires width_lm > 0");
    }
}

double LightMeterGaussianPulse::eval(double t) const noexcept {
    if (t < 0.0) return 0.0;
    const double gamma = inv_tau_ * (t - t0_sec_);
    return amplitude_ * scale_factor_ * std::exp(-gamma * gamma);
}

double LightMeterGaussianPulse::eval_derivative(double t) const noexcept {
    if (t < 0.0) return 0.0;
    const double gamma = inv_tau_ * (t - t0_sec_);
    return amplitude_ * scale_factor_ * (-2.0 * gamma * inv_tau_) * std::exp(-gamma * gamma);
}

double LightMeterGaussianPulse::effective_duration() const noexcept {
    const double tau = 1.0 / inv_tau_;
    return std::max(t0_sec_ + 6.0 * tau, 10.0 * tau);
}

// --- GaussianDerivativePulse ---

GaussianDerivativePulse::GaussianDerivativePulse(double amplitude, double t0, double sigma)
    : amplitude_(amplitude), t0_(t0), sigma_(sigma) {
    if (!(sigma_ > 0.0)) {
        throw std::invalid_argument("GaussianDerivativePulse requires sigma > 0");
    }
}

double GaussianDerivativePulse::eval(double t) const noexcept {
    if (t < 0.0) return 0.0;
    const double u = (t - t0_) / sigma_;
    return amplitude_ * (-u) * std::exp(0.5 - 0.5 * u * u);
}

double GaussianDerivativePulse::eval_derivative(double t) const noexcept {
    if (t < 0.0) return 0.0;
    const double u = (t - t0_) / sigma_;
    return amplitude_ * ((u * u - 1.0) / sigma_) * std::exp(0.5 - 0.5 * u * u);
}

double GaussianDerivativePulse::effective_duration() const noexcept {
    return std::max(t0_ + 8.0 * sigma_, 12.0 * sigma_);
}

// --- ModulatedGaussianPulse ---

ModulatedGaussianPulse::ModulatedGaussianPulse(double amplitude,
                                               double t0,
                                               double sigma,
                                               double center_freq_hz)
    : amplitude_(amplitude),
      t0_(t0),
      sigma_(sigma),
      omega0_(2.0 * physics::kPi * center_freq_hz) {
    if (!(sigma_ > 0.0)) {
        throw std::invalid_argument("ModulatedGaussianPulse requires sigma > 0");
    }
}

double ModulatedGaussianPulse::eval(double t) const noexcept {
    if (t < 0.0) return 0.0;
    const double dt = t - t0_;
    const double u = dt / sigma_;
    return amplitude_ * std::exp(-0.5 * u * u) * std::sin(omega0_ * dt);
}

double ModulatedGaussianPulse::eval_derivative(double t) const noexcept {
    if (t < 0.0) return 0.0;
    const double dt = t - t0_;
    const double u = dt / sigma_;
    const double env = std::exp(-0.5 * u * u);
    return amplitude_ * env *
           (omega0_ * std::cos(omega0_ * dt) - (u / sigma_) * std::sin(omega0_ * dt));
}

double ModulatedGaussianPulse::effective_duration() const noexcept {
    return std::max(t0_ + 8.0 * sigma_, 12.0 * sigma_);
}

// --- TriangularPulse ---

TriangularPulse::TriangularPulse(double amplitude, double t_start, double duration)
    : amplitude_(amplitude), t_start_(t_start), duration_(duration) {
    if (!(duration_ > 0.0)) {
        throw std::invalid_argument("TriangularPulse requires duration > 0");
    }
}

double TriangularPulse::eval(double t) const noexcept {
    const double u = (t - t_start_) / duration_;
    if (u <= 0.0 || u >= 1.0) return 0.0;
    return amplitude_ * (u <= 0.5 ? 2.0 * u : 2.0 * (1.0 - u));
}

double TriangularPulse::eval_derivative(double t) const noexcept {
    const double u = (t - t_start_) / duration_;
    if (u <= 0.0 || u >= 1.0) return 0.0;
    return amplitude_ * (u <= 0.5 ? (2.0 / duration_) : (-2.0 / duration_));
}

double TriangularPulse::effective_duration() const noexcept {
    return t_start_ + duration_;
}

// --- TabulatedSplinePulse (natural cubic spline interpolation for T-pulse etc.) ---

TabulatedSplinePulse::TabulatedSplinePulse(std::vector<double> times, std::vector<double> values)
    : t_(std::move(times)), y_(std::move(values)) {
    if (t_.size() < 2 || t_.size() != y_.size()) {
        throw std::invalid_argument("TabulatedSplinePulse requires >= 2 matching (t, y) samples");
    }
    const std::size_t n = t_.size();
    for (std::size_t i = 1; i < n; ++i) {
        if (!(t_[i] > t_[i - 1])) {
            throw std::invalid_argument("TabulatedSplinePulse timestamps must be strictly increasing");
        }
    }

    b_.assign(n, 0.0);
    c_.assign(n, 0.0);
    d_.assign(n, 0.0);
    if (n == 2) {
        b_[0] = (y_[1] - y_[0]) / (t_[1] - t_[0]);
        return;
    }

    std::vector<double> h(n - 1), alpha(n, 0.0);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        h[i] = t_[i + 1] - t_[i];
    }
    for (std::size_t i = 1; i + 1 < n; ++i) {
        alpha[i] = 3.0 * ((y_[i + 1] - y_[i]) / h[i] - (y_[i] - y_[i - 1]) / h[i - 1]);
    }

    std::vector<double> l(n, 1.0), mu(n, 0.0), z(n, 0.0);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        l[i] = 2.0 * (t_[i + 1] - t_[i - 1]) - h[i - 1] * mu[i - 1];
        mu[i] = h[i] / l[i];
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
    }
    for (std::size_t j = n - 1; j-- > 0;) {
        c_[j] = z[j] - mu[j] * c_[j + 1];
        b_[j] = (y_[j + 1] - y_[j]) / h[j] - h[j] * (c_[j + 1] + 2.0 * c_[j]) / 3.0;
        d_[j] = (c_[j + 1] - c_[j]) / (3.0 * h[j]);
    }
}

TabulatedSplinePulse TabulatedSplinePulse::load_from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open tabulated pulse file: " + path);
    }
    std::vector<double> times, vals;
    std::string line;
    while (std::getline(ifs, line)) {
        std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream iss(line);
        double t = 0.0, v = 0.0;
        if (iss >> t >> v) {
            times.push_back(t);
            vals.push_back(v);
        }
    }
    return TabulatedSplinePulse(std::move(times), std::move(vals));
}

double TabulatedSplinePulse::eval(double t) const noexcept {
    if (t < t_.front() || t > t_.back()) return 0.0;
    auto it = std::upper_bound(t_.begin(), t_.end(), t);
    std::size_t idx = (it == t_.begin()) ? 0 : static_cast<std::size_t>((it - t_.begin()) - 1);
    if (idx + 1 >= t_.size()) idx = t_.size() - 2;
    const double dx = t - t_[idx];
    return y_[idx] + dx * (b_[idx] + dx * (c_[idx] + dx * d_[idx]));
}

double TabulatedSplinePulse::eval_derivative(double t) const noexcept {
    if (t < t_.front() || t > t_.back()) return 0.0;
    auto it = std::upper_bound(t_.begin(), t_.end(), t);
    std::size_t idx = (it == t_.begin()) ? 0 : static_cast<std::size_t>((it - t_.begin()) - 1);
    if (idx + 1 >= t_.size()) idx = t_.size() - 2;
    const double dx = t - t_[idx];
    return b_[idx] + dx * (2.0 * c_[idx] + 3.0 * dx * d_[idx]);
}

double TabulatedSplinePulse::effective_duration() const noexcept {
    return t_.back();
}

// --- PlaneWaveSource ---

PlaneWaveSource::PlaneWaveSource(Vec3 propagation_dir,
                                 Vec3 polarization_e0,
                                 Vec3 reference_point,
                                 std::shared_ptr<const TemporalPulse> pulse)
    : k_hat_(propagation_dir.normalized()),
      e0_(polarization_e0),
      r_ref_(reference_point),
      pulse_(std::move(pulse)) {
    if (!pulse_) {
        throw std::invalid_argument("PlaneWaveSource requires non-null TemporalPulse");
    }
}

double PlaneWaveSource::estimate_optimal_scale(const BasisSpace& space) const {
    // Use pulse evaluated at mesh centroid delay (or zero delay if no vertices).
    double delay = 0.0;
    const auto& verts = space.mesh().vertices();
    if (!verts.empty()) {
        Vec3 center;
        for (const auto& v : verts) center += v;
        center = center / static_cast<double>(verts.size());
        delay = dot(center - r_ref_, k_hat_) / physics::kSpeedOfLight;
    }
    const double t_end = std::max(pulse_->effective_duration(), pulse_->effective_duration() + delay);
    return ThreeTermLaguerreBasis::compute_optimal_scale(
        [&](double t) { return pulse_->eval(t - delay); },
        [&](double t) { return pulse_->eval_derivative(t - delay); },
        t_end);
}

linalg::DenseMatrix<Real> PlaneWaveSource::assemble_tested_laguerre(
    const BasisSpace& space,
    const ThreeTermLaguerreBasis& temporal,
    std::size_t tri_quad_points,
    std::size_t wire_quad_points) const {
    const std::size_t n_bases = space.size();
    const std::size_t n_deg = temporal.num_degrees();
    linalg::DenseMatrix<Real> v_mat(n_bases, n_deg, Real{0});

    const auto& mesh = space.mesh();
    const auto tri_rule = TriangleQuadratureRule::create(tri_quad_points);
    const GaussLegendreRule wire_rule(wire_quad_points);
    const GaussLegendreRule junc_rule(8);
    const double base_dur = pulse_->effective_duration();

    auto project_point = [&](const Vec3& r) {
        const double delay = dot(r - r_ref_, k_hat_) / physics::kSpeedOfLight;
        const double t_end = std::max(base_dur, base_dur + delay);
        return temporal.project_signal(
            [&](double t) { return pulse_->eval(t - delay); }, t_end);
    };

    // Accumulate in double precision for accuracy before casting to Real.
    std::vector<double> v_acc(n_bases * n_deg, 0.0);

    // 1. Triangle patches -> RWG bases
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) if (mesh.num_triangles() >= 16)
#endif
    for (std::size_t tid = 0; tid < mesh.num_triangles(); ++tid) {
        const auto& rwgs = space.rwgs_on_triangle(tid);
        if (rwgs.empty()) continue;
        const auto& tri = mesh.triangles()[tid];
        for (const auto& s : tri_rule.samples()) {
            const Vec3 r = tri.point_at_bary(s.bary);
            const double w_area = s.weight * tri.area();
            const auto lag_proj = project_point(r);
            for (const auto& ref : rwgs) {
                const auto& rwg = space.as_rwg(ref.basis_id);
                const double f_dot_e0 = dot(rwg.eval(r, ref.is_plus), e0_) * w_area;
                for (std::size_t i = 0; i < n_deg; ++i) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                    v_acc[ref.basis_id * n_deg + i] += f_dot_e0 * lag_proj[i];
                }
            }
        }
    }

    // 2. Wire segments -> WireTriangular bases AND wire half-segments of Junction bases
    for (std::size_t wid = 0; wid < mesh.num_wires(); ++wid) {
        const auto& wrefs = space.bases_on_wire(wid);
        if (wrefs.empty()) continue;
        const auto& seg = mesh.wires()[wid];
        for (std::size_t q = 0; q < wire_rule.size(); ++q) {
            const Vec3 r = seg.point_at_param(wire_rule.nodes_01()[q]);
            const double w_len = wire_rule.weights_01()[q] * seg.length();
            const auto lag_proj = project_point(r);
            for (const auto& ref : wrefs) {
                Vec3 f_val;
                if (ref.is_junction) {
                    f_val = space.as_junction(ref.basis_id).eval_wire(r);
                } else {
                    f_val = space.as_wire(ref.basis_id).eval(r, ref.is_plus);
                }
                const double f_dot_e0 = dot(f_val, e0_) * w_len;
                for (std::size_t i = 0; i < n_deg; ++i) {
                    v_acc[ref.basis_id * n_deg + i] += f_dot_e0 * lag_proj[i];
                }
            }
        }
    }

    // 3. Wire-to-surface junction surface fans
    for (std::size_t jid : space.junction_ids()) {
        const auto& junc = space.as_junction(jid);
        for (const auto& ft : junc.fan()) {
            for (std::size_t ir = 0; ir < junc_rule.size(); ++ir) {
                const double u = junc_rule.nodes_01()[ir];
                const double s = u * u;
                const double ds = 2.0 * u * junc_rule.weights_01()[ir];
                for (std::size_t it = 0; it < junc_rule.size(); ++it) {
                    const double t_ang = junc_rule.nodes_01()[it];
                    const double dt = junc_rule.weights_01()[it];
                    const Vec3 r = junc.surface_point(ft, s, t_ang);
                    const Vec3 f_dS = junc.eval_surface_dS(ft, s, t_ang) * (ds * dt);
                    const double f_dot_e0 = dot(f_dS, e0_);
                    const auto lag_proj = project_point(r);
                    for (std::size_t i = 0; i < n_deg; ++i) {
                        v_acc[jid * n_deg + i] += f_dot_e0 * lag_proj[i];
                    }
                }
            }
        }
    }

    for (std::size_t m = 0; m < n_bases; ++m) {
        for (std::size_t i = 0; i < n_deg; ++i) {
            v_mat(m, i) = static_cast<Real>(v_acc[m * n_deg + i]);
        }
    }
    return v_mat;
}

// --- WireDeltaGapSource ---

WireDeltaGapSource::WireDeltaGapSource(std::vector<PortSpec> ports,
                                       std::shared_ptr<const TemporalPulse> pulse)
    : ports_(std::move(ports)), pulse_(std::move(pulse)) {
    if (ports_.empty()) {
        throw std::invalid_argument("WireDeltaGapSource requires at least one wire/junction port");
    }
    if (!pulse_) {
        throw std::invalid_argument("WireDeltaGapSource requires non-null TemporalPulse");
    }
}

WireDeltaGapSource WireDeltaGapSource::at_position(const Vec3& pos,
                                                   std::shared_ptr<const TemporalPulse> pulse,
                                                   double weight) {
    PortSpec p;
    p.by_basis_id = false;
    p.position = pos;
    p.weight = weight;
    return WireDeltaGapSource({p}, std::move(pulse));
}

WireDeltaGapSource WireDeltaGapSource::at_basis(std::size_t basis_id,
                                                std::shared_ptr<const TemporalPulse> pulse,
                                                double weight) {
    PortSpec p;
    p.by_basis_id = true;
    p.basis_id = basis_id;
    p.weight = weight;
    return WireDeltaGapSource({p}, std::move(pulse));
}

std::vector<std::pair<std::size_t, double>> WireDeltaGapSource::resolve_ports(
    const BasisSpace& space) const {
    std::vector<std::pair<std::size_t, double>> resolved;
    resolved.reserve(ports_.size());
    for (const auto& port : ports_) {
        std::size_t bid = 0;
        if (port.by_basis_id) {
            if (port.basis_id >= space.size()) {
                throw std::out_of_range("WireDeltaGapSource basis_id out of range");
            }
            if (!space.basis(port.basis_id).is_wire_port_eligible()) {
                throw std::invalid_argument(
                    "WireDeltaGapSource cannot be applied to an RWG surface edge basis; "
                    "voltage sources are restricted to thin-wire nodes or wire-to-surface junctions");
            }
            bid = port.basis_id;
        } else {
            bid = space.find_nearest_wire_port(port.position);
        }
        resolved.emplace_back(bid, port.weight);
    }
    return resolved;
}

double WireDeltaGapSource::estimate_optimal_scale(const BasisSpace& /*space*/) const {
    return pulse_->optimal_laguerre_scale();
}

linalg::DenseMatrix<Real> WireDeltaGapSource::assemble_tested_laguerre(
    const BasisSpace& space,
    const ThreeTermLaguerreBasis& temporal,
    std::size_t /*tri_quad_points*/,
    std::size_t /*wire_quad_points*/) const {
    const auto resolved = resolve_ports(space);
    const auto lag_proj = temporal.project_signal(
        [&](double t) { return pulse_->eval(t); }, pulse_->effective_duration());

    const std::size_t n_bases = space.size();
    const std::size_t n_deg = temporal.num_degrees();
    linalg::DenseMatrix<Real> v_mat(n_bases, n_deg, Real{0});

    for (const auto& pw : resolved) {
        const std::size_t bid = pw.first;
        const double w = pw.second;
        for (std::size_t i = 0; i < n_deg; ++i) {
            v_mat(bid, i) = static_cast<Real>(static_cast<double>(v_mat(bid, i)) + w * lag_proj[i]);
        }
    }
    return v_mat;
}

}  // namespace mod_em
