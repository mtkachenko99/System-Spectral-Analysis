#pragma once

#include <cstddef>

namespace ssa::core {

/// Sampling metadata shared by every signal object and transform result.
///
/// Parameters
/// ----------
/// sample_rate_hz : double
///     Sampling frequency in Hz.
/// dt_seconds : double
///     Sample period in seconds (1 / sample_rate_hz).
/// sample_count : std::size_t
///     Number of samples in the associated signal.
/// start_time_seconds : double
///     Absolute time of the first sample.
struct SamplingInfo {
    double sample_rate_hz{1.0};
    double dt_seconds{1.0};
    std::size_t sample_count{0};
    double start_time_seconds{0.0};

    /// Build a SamplingInfo from a sample rate and sample count.
    [[nodiscard]] static SamplingInfo from_rate(double fs_hz, std::size_t n,
                                                double start_s = 0.0) noexcept {
        return SamplingInfo{fs_hz, fs_hz > 0.0 ? 1.0 / fs_hz : 0.0, n, start_s};
    }
};

}  // namespace ssa::core
