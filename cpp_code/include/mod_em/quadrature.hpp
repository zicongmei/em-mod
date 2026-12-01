#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace mod_em {

// 1D Gauss-Legendre rule mapped onto [0, 1] (or [-1, 1] when requested).
class GaussLegendreRule {
  public:
    explicit GaussLegendreRule(std::size_t order);

    std::size_t size() const noexcept { return nodes_01_.size(); }
    const std::vector<double>& nodes_01() const noexcept { return nodes_01_; }
    const std::vector<double>& weights_01() const noexcept { return weights_01_; }
    const std::vector<double>& nodes_m11() const noexcept { return nodes_m11_; }
    const std::vector<double>& weights_m11() const noexcept { return weights_m11_; }

  private:
    std::vector<double> nodes_m11_;
    std::vector<double> weights_m11_;
    std::vector<double> nodes_01_;
    std::vector<double> weights_01_;
};

// 1D Gauss-Jacobi rule on [-1, 1] with weight w(x) = (1 - x)^alpha * (1 + x)^beta.
// Used with (alpha=1, beta=0) for Stroud conical quadrature on triangles.
class GaussJacobi10Rule {
  public:
    explicit GaussJacobi10Rule(std::size_t order);

    std::size_t size() const noexcept { return nodes_.size(); }
    const std::vector<double>& nodes() const noexcept { return nodes_; }
    const std::vector<double>& weights() const noexcept { return weights_; }

  private:
    std::vector<double> nodes_;
    std::vector<double> weights_;
};

// Quadrature rule over the reference triangle with barycentric coordinates (l0, l1, l2)
// and normalized area weights summing to 1.0 (multiply by triangle Area for dS integration).
class TriangleQuadratureRule {
  public:
    struct Sample {
        std::array<double, 3> bary;
        double weight;
    };

    // Builds an accurate symmetric Dunavant rule for small requested point counts
    // (1, 3, 4, 7, 13) or a Stroud conical product rule for arbitrary higher orders
    // (supporting Appendix D accuracy requirements for closely spaced patches / high Laguerre degrees).
    static TriangleQuadratureRule create(std::size_t min_points);

    // Explicit Stroud conical product rule of order p x p (p^2 points, exact to degree 2p-1).
    static TriangleQuadratureRule stroud_conical(std::size_t order_1d);

    std::size_t size() const noexcept { return samples_.size(); }
    const std::vector<Sample>& samples() const noexcept { return samples_; }

  private:
    explicit TriangleQuadratureRule(std::vector<Sample> samples) : samples_(std::move(samples)) {}
    std::vector<Sample> samples_;
};

}  // namespace mod_em
