#pragma once

#include <complex>
#include <span>
#include <utility>

#include "ssa/core/complex_signal.hpp"
#include "ssa/core/sampling_info.hpp"

namespace ssa::core {

/// Canonical input for all time-frequency transforms.
///
/// For real input it is x_a(t) = x(t) + j*H{x(t)}; for I/Q input the complex
/// stream is wrapped directly after validation.
class AnalyticSignal {
public:
    explicit AnalyticSignal(ComplexSignal signal) : signal_(std::move(signal)) {}

    [[nodiscard]] const ComplexSignal& complex_signal() const noexcept { return signal_; }
    [[nodiscard]] std::span<const std::complex<double>> samples() const noexcept {
        return signal_.samples();
    }
    [[nodiscard]] const SamplingInfo& sampling() const noexcept { return signal_.sampling(); }
    [[nodiscard]] std::size_t size() const noexcept { return signal_.size(); }

private:
    ComplexSignal signal_;
};

}  // namespace ssa::core
