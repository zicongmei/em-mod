#include "mod_em/mod_solver.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace mod_em {

// ============================================================================
// BasisWeightsResult
// ============================================================================

BasisWeightsResult::BasisWeightsResult(std::size_t num_bases,
                                       std::size_t max_degree,
                                       double scale_s,
                                       std::string backend_name,
                                       bool used_cholesky)
    : num_bases_(num_bases),
      max_degree_(max_degree),
      scale_s_(scale_s),
      backend_name_(std::move(backend_name)),
      used_cholesky_(used_cholesky),
      weights_(num_bases, max_degree + 1, Real{0}) {}

double BasisWeightsResult::evaluate_current(std::size_t basis_id, double time_t) const {
    if (basis_id >= num_bases_) {
        throw std::out_of_range("BasisWeightsResult::evaluate_current basis_id out of range");
    }
    ThreeTermLaguerreBasis temporal(scale_s_, max_degree_);
    return temporal.reconstruct_current(&weights_(basis_id, 0), time_t);
}

linalg::DenseMatrix<Real> BasisWeightsResult::reconstruct_current_series(
    const std::vector<double>& times) const {
    const std::size_t nt = times.size();
    linalg::DenseMatrix<Real> series(num_bases_, nt, Real{0});
    std::vector<double> phi;

    // Eq. (3.4) reindexed with DC-loop alternating-tail cancellation (I(0) == 0 identically).
    for (std::size_t it = 0; it < nt; ++it) {
        const double t = times[it];
        if (t < 0.0) continue;
        ThreeTermLaguerreBasis::eval_phi_sequence(scale_s_ * t, max_degree_ + 2, phi);
        const double tail_phi = phi[max_degree_ + 1] + phi[max_degree_ + 2];
        for (std::size_t n = 0; n < num_bases_; ++n) {
            double sum = 0.0;
            for (std::size_t k = 0; k <= max_degree_; ++k) {
                const double uk = static_cast<double>(weights_(n, k));
                const double ukm2 = (k >= 2) ? static_cast<double>(weights_(n, k - 2)) : 0.0;
                sum += (uk - ukm2) * phi[k];
            }
            const double u_last = static_cast<double>(weights_(n, max_degree_));
            const double u_prev =
                (max_degree_ >= 1) ? static_cast<double>(weights_(n, max_degree_ - 1)) : 0.0;
            sum -= 0.5 * (u_prev + u_last) * tail_phi;
            series(n, it) = static_cast<Real>(0.5 * scale_s_ * sum);
        }
    }
    return series;
}

// ============================================================================
// TdEfieModSolver
// ============================================================================

TdEfieModSolver::TdEfieModSolver(const ConductorMesh& mesh, ModSolverOptions options)
    : mesh_(mesh), space_(mesh), options_(std::move(options)) {
    if (space_.size() == 0) {
        throw std::invalid_argument("TdEfieModSolver: ConductorMesh produced 0 spatial basis functions");
    }
}

void TdEfieModSolver::set_linear_backend(std::unique_ptr<linalg::LinearSolver> solver,
                                         std::unique_ptr<linalg::MatrixOperator> mat_op) {
    if (!solver || !mat_op) {
        throw std::invalid_argument("set_linear_backend requires non-null solver and matrix operator");
    }
    custom_solver_ = std::move(solver);
    custom_op_ = std::move(mat_op);
}

double TdEfieModSolver::resolve_scale(const ExcitationSource& source) const {
    if (options_.scale_s > 0.0) {
        return options_.scale_s;
    }
    return source.estimate_optimal_scale(space_);
}

std::pair<std::unique_ptr<linalg::LinearSolver>, std::unique_ptr<linalg::MatrixOperator>>
TdEfieModSolver::acquire_backend() const {
    auto& reg = linalg::BackendRegistry::instance();
    return {reg.create_solver(options_.linear_backend),
            reg.create_operator(options_.linear_backend)};
}

BasisWeightsResult TdEfieModSolver::solve(const ExcitationSource& source) const {
    const std::size_t n = space_.size();
    const std::size_t max_deg = options_.max_degree;
    const std::size_t n_deg = max_deg + 1;
    const double s = resolve_scale(source);

    const ThreeTermLaguerreBasis temporal(s, max_deg);
    const GalerkinInteractionEngine engine(space_, temporal, options_.quadrature);

    if (options_.verbose) {
        std::cout << "[em_mod_cpp] bases=" << n
                  << " (RWG=" << space_.num_rwg()
                  << ", WIRE=" << space_.num_wire()
                  << ", JUNCTION=" << space_.num_junction() << ")"
                  << " max_degree=" << max_deg
                  << " scale_s=" << s
                  << " precision=" << (kIsSinglePrecision ? "float32" : "float64") << "\n";
    }

    // 1. Assemble time-invariant instantaneous matrices alpha and beta [Eqs. (3.13a)-(3.13b)].
    const auto t_asm0 = std::chrono::steady_clock::now();
    linalg::DenseMatrix<Real> alpha, beta;
    engine.assemble_static_matrices(alpha, beta);

    // 2. Form the SPD system matrix Z = (s^2 mu_0 / 4) * alpha + (1 / eps_0) * beta [Eq. (3.14)].
    const double coeff_a = 0.25 * s * s * physics::kPermeability0;
    const double coeff_b = 1.0 / physics::kPermittivity0;

    linalg::DenseMatrix<Real> z_mat(n, n, Real{0});
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            double val = coeff_a * static_cast<double>(alpha(r, c)) +
                         coeff_b * static_cast<double>(beta(r, c));
            z_mat(r, c) = static_cast<Real>(val);
        }
    }
    const double t_assemble =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_asm0).count();

    // 3. Acquire swappable linear solver backend, factorize Z once, and prepare alpha/beta.
    const auto t_fac0 = std::chrono::steady_clock::now();
    std::unique_ptr<linalg::LinearSolver> owned_solver;
    std::unique_ptr<linalg::MatrixOperator> owned_op;
    linalg::LinearSolver* solver = custom_solver_.get();
    linalg::MatrixOperator* mat_op = custom_op_.get();
    if (!solver || !mat_op) {
        auto pair = acquire_backend();
        owned_solver = std::move(pair.first);
        owned_op = std::move(pair.second);
        solver = owned_solver.get();
        mat_op = owned_op.get();
    }

    solver->factorize(z_mat, linalg::SymmetryHint::SymmetricPositiveDefinite);
    auto prep_alpha = mat_op->prepare_symmetric(alpha);
    auto prep_beta = mat_op->prepare_symmetric(beta);
    const double t_factorize =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fac0).count();

    // 4. Assemble Laguerre-tested incident excitation V(m, i) [Eq. (3.15)] using c_code orders.
    const auto t_omg0 = std::chrono::steady_clock::now();
    const linalg::DenseMatrix<Real> v_rhs = source.assemble_tested_laguerre(
        space_, temporal, options_.quadrature.tri_mid_points, options_.quadrature.wire_near_order);
    const double t_omega =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_omg0).count();

    // 5. Improved Marching-on-in-Degree loop for i = 0 .. I [Mei 2011 Eqs. 14-17; Ch. 3 Eqs. 3.16-3.24].
    const auto t_mar0 = std::chrono::steady_clock::now();
    BasisWeightsResult result(n, max_deg, s, solver->backend_name(), solver->used_cholesky());

    const bool use_cuda_march = (solver->backend_name() == "cuda");
    auto tri_march = engine.create_triangle_march_state(max_deg, use_cuda_march);

    // Store recombined history e_{n,j} and d_{n,j} in double for maximum marching stability.
    std::vector<double> e_hist(n * n_deg, 0.0);
    std::vector<double> d_hist(n * n_deg, 0.0);
    std::vector<double> e_cur(n, 0.0);
    std::vector<double> d_cur(n, 0.0);
    std::vector<Real> e_past_vec(n, Real{0});
    std::vector<Real> d_past_vec(n, Real{0});
    std::vector<Real> alpha_e(n, Real{0});
    std::vector<Real> beta_d(n, Real{0});
    std::vector<double> hist_a(n, 0.0);
    std::vector<double> hist_b(n, 0.0);
    std::vector<Real> gamma(n, Real{0});

    for (std::size_t i = 0; i <= max_deg; ++i) {
        // Known past parts of current degree's recombined weights:
        //   e_past[m] = u_{m, i-2} + 2 u_{m, i-1}
        //   d_past[m] = u_{m, i-2} - 2 u_{m, i-1}
        for (std::size_t m = 0; m < n; ++m) {
            const double u_im1 = (i >= 1) ? static_cast<double>(result.weight(m, i - 1)) : 0.0;
            const double u_im2 = (i >= 2) ? static_cast<double>(result.weight(m, i - 2)) : 0.0;
            e_past_vec[m] = static_cast<Real>(ThreeTermLaguerreBasis::recombine_e_past(u_im1, u_im2));
            d_past_vec[m] = static_cast<Real>(ThreeTermLaguerreBasis::recombine_d_past(u_im1, u_im2));
        }

        if (i >= 1) {
            if (prep_alpha) {
                mat_op->symv_prepared(*prep_alpha, alpha, e_past_vec, alpha_e, Real{1}, Real{0});
            } else {
                mat_op->symv(alpha, e_past_vec, alpha_e, Real{1}, Real{0});
            }
            if (prep_beta) {
                mat_op->symv_prepared(*prep_beta, beta, d_past_vec, beta_d, Real{1}, Real{0});
            } else {
                mat_op->symv(beta, d_past_vec, beta_d, Real{1}, Real{0});
            }

            if (tri_march) {
                std::fill(hist_a.begin(), hist_a.end(), 0.0);
                std::fill(hist_b.begin(), hist_b.end(), 0.0);
                tri_march->accumulate_degree(i, hist_a, hist_b);
                engine.accumulate_non_tri_history(i, e_hist, d_hist, n_deg, hist_a, hist_b);
            } else {
                engine.evaluate_fused_history(i, e_hist, d_hist, n_deg, hist_a, hist_b);
            }
        } else {
            std::fill(alpha_e.begin(), alpha_e.end(), Real{0});
            std::fill(beta_d.begin(), beta_d.end(), Real{0});
            std::fill(hist_a.begin(), hist_a.end(), 0.0);
            std::fill(hist_b.begin(), hist_b.end(), 0.0);
        }

        // Assemble right-hand side gamma_i [Eq. (3.16)]
        for (std::size_t m = 0; m < n; ++m) {
            double rhs_m = static_cast<double>(v_rhs(m, i)) -
                           coeff_a * (static_cast<double>(alpha_e[m]) + hist_a[m]) -
                           coeff_b * (static_cast<double>(beta_d[m]) + hist_b[m]);
            gamma[m] = static_cast<Real>(rhs_m);
        }

        // Solve Z * u_i = gamma_i using the precomputed factorization
        solver->solve_in_place(gamma);

        // Store u_{m, i} and finalize e_{m, i}, d_{m, i} for subsequent degrees
        for (std::size_t m = 0; m < n; ++m) {
            const double u_mi = static_cast<double>(gamma[m]);
            const double emi = static_cast<double>(e_past_vec[m]) + u_mi;
            const double dmi = static_cast<double>(d_past_vec[m]) + u_mi;
            result.weight(m, i) = gamma[m];
            e_hist[m * n_deg + i] = emi;
            d_hist[m * n_deg + i] = dmi;
            e_cur[m] = emi;
            d_cur[m] = dmi;
        }
        if (tri_march) {
            tri_march->push_degree(i, e_cur, d_cur);
        }
    }
    const double t_march =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_mar0).count();

    if (options_.verbose) {
        std::cout << "[em_mod_cpp] timing (s): assemble_Z=" << t_assemble
                  << ", factorize=" << t_factorize
                  << ", omega=" << t_omega
                  << ", march=" << t_march
                  << " (tri_march="
                  << (tri_march ? (tri_march->using_cuda() ? "cuda" : "cpu_simd") : "fallback")
                  << ")\n";
    }

    return result;
}

BasisWeightsResult TdEfieModSolver::solve_direct_reference(const ExcitationSource& source) const {
    const std::size_t n = space_.size();
    const std::size_t max_deg = options_.max_degree;
    const std::size_t n_deg = max_deg + 1;
    const double s = resolve_scale(source);

    const ThreeTermLaguerreBasis temporal(s, max_deg);
    const GalerkinInteractionEngine engine(space_, temporal, options_.quadrature);

    linalg::DenseMatrix<Real> alpha, beta;
    engine.assemble_static_matrices(alpha, beta);

    const double coeff_a = 0.25 * s * s * physics::kPermeability0;
    const double coeff_b = 1.0 / physics::kPermittivity0;

    linalg::DenseMatrix<Real> z_mat(n, n, Real{0});
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            z_mat(r, c) = static_cast<Real>(coeff_a * static_cast<double>(alpha(r, c)) +
                                            coeff_b * static_cast<double>(beta(r, c)));
        }
    }

    auto backend = acquire_backend();
    auto& solver = backend.first;
    auto& mat_op = backend.second;
    solver->factorize(z_mat, linalg::SymmetryHint::SymmetricPositiveDefinite);

    const linalg::DenseMatrix<Real> v_rhs = source.assemble_tested_laguerre(
        space_, temporal, options_.quadrature.tri_mid_points, options_.quadrature.wire_near_order);

    // Precompute explicit per-lag matrices A^{(k)}, B^{(k)} for k = 1 .. max_deg [Eq. (3.18)].
    std::vector<linalg::DenseMatrix<Real>> a_lags(max_deg), b_lags(max_deg);
    for (std::size_t k = 1; k <= max_deg; ++k) {
        engine.assemble_single_lag_matrices(k, a_lags[k - 1], b_lags[k - 1]);
    }

    BasisWeightsResult result(n, max_deg, s, solver->backend_name(), solver->used_cholesky());
    std::vector<std::vector<Real>> e_cols(n_deg, std::vector<Real>(n, Real{0}));
    std::vector<std::vector<Real>> d_cols(n_deg, std::vector<Real>(n, Real{0}));
    std::vector<Real> e_past(n, Real{0}), d_past(n, Real{0});
    std::vector<Real> tmp_a(n, Real{0}), tmp_b(n, Real{0}), gamma(n, Real{0});

    for (std::size_t i = 0; i <= max_deg; ++i) {
        std::vector<double> rhs_acc(n, 0.0);
        for (std::size_t m = 0; m < n; ++m) {
            rhs_acc[m] = static_cast<double>(v_rhs(m, i));
            const double u_im1 = (i >= 1) ? static_cast<double>(result.weight(m, i - 1)) : 0.0;
            const double u_im2 = (i >= 2) ? static_cast<double>(result.weight(m, i - 2)) : 0.0;
            e_past[m] = static_cast<Real>(ThreeTermLaguerreBasis::recombine_e_past(u_im1, u_im2));
            d_past[m] = static_cast<Real>(ThreeTermLaguerreBasis::recombine_d_past(u_im1, u_im2));
        }

        if (i >= 1) {
            mat_op->symv(alpha, e_past, tmp_a, Real{1}, Real{0});
            mat_op->symv(beta, d_past, tmp_b, Real{1}, Real{0});
            for (std::size_t m = 0; m < n; ++m) {
                rhs_acc[m] -= coeff_a * static_cast<double>(tmp_a[m]) +
                              coeff_b * static_cast<double>(tmp_b[m]);
            }
            for (std::size_t j = 0; j < i; ++j) {
                const std::size_t lag = i - j;
                mat_op->gemv(a_lags[lag - 1], e_cols[j], tmp_a, Real{1}, Real{0});
                mat_op->gemv(b_lags[lag - 1], d_cols[j], tmp_b, Real{1}, Real{0});
                for (std::size_t m = 0; m < n; ++m) {
                    rhs_acc[m] -= coeff_a * static_cast<double>(tmp_a[m]) +
                                  coeff_b * static_cast<double>(tmp_b[m]);
                }
            }
        }

        for (std::size_t m = 0; m < n; ++m) {
            gamma[m] = static_cast<Real>(rhs_acc[m]);
        }
        solver->solve_in_place(gamma);
        for (std::size_t m = 0; m < n; ++m) {
            result.weight(m, i) = gamma[m];
            e_cols[i][m] = static_cast<Real>(static_cast<double>(e_past[m]) +
                                             static_cast<double>(gamma[m]));
            d_cols[i][m] = static_cast<Real>(static_cast<double>(d_past[m]) +
                                             static_cast<double>(gamma[m]));
        }
    }

    return result;
}

}  // namespace mod_em
