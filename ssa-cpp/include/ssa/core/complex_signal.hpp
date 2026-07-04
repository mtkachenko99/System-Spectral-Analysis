#pragma once

#include <complex>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ssa/core/sampling_info.hpp"

namespace ssa::core {

/// Complex-valued time series, typically built from interleaved I/Q streams.
class ComplexSignal {
public:
    ComplexSignal(std::vector<double> time, std::vector<std::complex<double>> samples,
                  SamplingInfo info)
        : time_(std::move(time)), samples_(std::move(samples)), info_(info) {
        if (time_.size() != samples_.size()) {
            throw std::invalid_argument("ComplexSignal: time and samples size mismatch");
        }
        info_.sample_count = samples_.size();
    }

    [[nodiscard]] std::span<const std::complex<double>> samples() const noexcept {
        return samples_;
    }
    [[nodiscard]] std::span<const double> time() const noexcept { return time_; }
    [[nodiscard]] const SamplingInfo& sampling() const noexcept { return info_; }
    [[nodiscard]] std::size_t size() const noexcept { return samples_.size(); }

private:
    std::vector<double> time_;
    std::vector<std::complex<double>> samples_;
    SamplingInfo info_;
};

}  // namespace ssa::core
