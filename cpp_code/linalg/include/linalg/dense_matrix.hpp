#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "linalg/precision.hpp"

namespace linalg {

// Value-semantic dense matrix stored in contiguous row-major order.
template <typename T = Real>
class DenseMatrix {
  public:
    DenseMatrix() = default;

    DenseMatrix(std::size_t rows, std::size_t cols, T init_value = T{0})
        : rows_(rows), cols_(cols), data_(rows * cols, init_value) {}

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    bool empty() const noexcept { return data_.empty(); }
    bool is_square() const noexcept { return rows_ == cols_; }

    T& operator()(std::size_t r, std::size_t c) noexcept {
        return data_[r * cols_ + c];
    }

    const T& operator()(std::size_t r, std::size_t c) const noexcept {
        return data_[r * cols_ + c];
    }

    T& at(std::size_t r, std::size_t c) {
        if (r >= rows_ || c >= cols_) {
            throw std::out_of_range("DenseMatrix index out of bounds");
        }
        return data_[r * cols_ + c];
    }

    const T& at(std::size_t r, std::size_t c) const {
        if (r >= rows_ || c >= cols_) {
            throw std::out_of_range("DenseMatrix index out of bounds");
        }
        return data_[r * cols_ + c];
    }

    T* data() noexcept { return data_.data(); }
    const T* data() const noexcept { return data_.data(); }

    void fill(T value) { std::fill(data_.begin(), data_.end(), value); }

    void resize(std::size_t rows, std::size_t cols, T init_value = T{0}) {
        rows_ = rows;
        cols_ = cols;
        data_.assign(rows * cols, init_value);
    }

    // Symmetrize a square matrix by averaging A and A^T.
    void symmetrize() {
        if (!is_square()) {
            throw std::invalid_argument("Cannot symmetrize non-square matrix");
        }
        for (std::size_t i = 0; i < rows_; ++i) {
            for (std::size_t j = i + 1; j < cols_; ++j) {
                T avg = static_cast<T>(0.5) * ((*this)(i, j) + (*this)(j, i));
                (*this)(i, j) = avg;
                (*this)(j, i) = avg;
            }
        }
    }

    // Build column-major copy for Fortran/LAPACK/cuSOLVER interoperability.
    std::vector<T> to_column_major() const {
        std::vector<T> col_major(rows_ * cols_);
        for (std::size_t r = 0; r < rows_; ++r) {
            for (std::size_t c = 0; c < cols_; ++c) {
                col_major[c * rows_ + r] = (*this)(r, c);
            }
        }
        return col_major;
    }

    double frobenius_norm() const {
        double sum = 0.0;
        for (T v : data_) {
            double d = static_cast<double>(v);
            sum += d * d;
        }
        return std::sqrt(sum);
    }

  private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<T> data_;
};

// Utility L2 norm helper accumulated in double precision to avoid overflow/underflow.
template <typename T>
double vector_l2_norm(const std::vector<T>& v) {
    double sum = 0.0;
    for (T x : v) {
        double d = static_cast<double>(x);
        sum += d * d;
    }
    return std::sqrt(sum);
}

}  // namespace linalg
