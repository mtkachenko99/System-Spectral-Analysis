#pragma once

#include <cmath>
#include <complex>
#include <span>
#include <stdexcept>
#include <string>

namespace ssa::core {

/// Throw ``std::invalid_argument`` if any value is NaN or Inf.
inline void require_finite(std::span<const double> values, const std::string& ctx) {
    for (double v : values) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument(ctx + ": non-finite (NaN/Inf) value detected");
        }
    }
}

/// Throw if the complex span contains NaN/Inf in either component.
inline void require_finite(std::span<const std::complex<double>> values, const std::string& ctx) {
    for (const auto& v : values) {
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
            throw std::invalid_argument(ctx + ": non-finite (NaN/Inf) value detected");
        }
    }
}

/// Throw if a positive count/length requirement is violated.
inline void require_positive(std::size_t n, const std::string& ctx) {
    if (n == 0) throw std::invalid_argument(ctx + ": expected a non-empty signal");
}

}  // namespace ssa::core
