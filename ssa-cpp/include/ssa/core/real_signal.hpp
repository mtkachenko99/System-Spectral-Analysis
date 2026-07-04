#pragma once

#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ssa/core/sampling_info.hpp"

namespace ssa::core {

/// Real-valued time series with sampling metadata.
class RealSignal {
public:
    RealSignal(std::vector<double> time, std::vector<double> samples, SamplingInfo info)
        : time_(std::move(time)), samples_(std::move(samples)), info_(info) {
        if (time_.size() != samples_.size()) {
            throw std::invalid_argument("RealSignal: time and samples size mismatch");
        }
        info_.sample_count = samples_.size();
    }

    [[nodiscard]] std::span<const double> time() const noexcept { return time_; }
    [[nodiscard]] std::span<const double> samples() const noexcept { return samples_; }
    [[nodiscard]] const SamplingInfo& sampling() const noexcept { return info_; }
    [[nodiscard]] std::size_t size() const noexcept { return samples_.size(); }

private:
    std::vector<double> time_;
    std::vector<double> samples_;
    SamplingInfo info_;
};

}  // namespace ssa::core
