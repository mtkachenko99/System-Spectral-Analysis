#pragma once

#include <cstdint>
#include <vector>

#include "ssa/core/real_signal.hpp"

namespace ssa::generation {

using core::RealSignal;

/// Primitive synthetic signal generators. Every method returns a RealSignal
/// with complete sampling metadata.
class SignalGenerator {
public:
    static RealSignal sine(double freq_hz, double amplitude, double duration_s, double fs_hz,
                           double phase_rad = 0.0);
    static RealSignal multi_tone(const std::vector<double>& freqs_hz,
                                 const std::vector<double>& amps, double duration_s, double fs_hz);
    static RealSignal linear_chirp(double f0_hz, double f1_hz, double duration_s, double fs_hz);
    static RealSignal quadratic_chirp(double f0_hz, double f1_hz, double duration_s, double fs_hz);
    static RealSignal exponential_chirp(double f0_hz, double f1_hz, double duration_s,
                                        double fs_hz);
    static RealSignal gaussian_pulse(double center_s, double sigma_s, double duration_s,
                                     double fs_hz, double carrier_hz = 0.0);
    static RealSignal white_noise(double stddev, double duration_s, double fs_hz,
                                  std::uint64_t seed = 0);
    static RealSignal uniform_noise(double amplitude, double duration_s, double fs_hz,
                                    std::uint64_t seed = 0);
};

/// Wavelet-shaped atoms used for validation and demonstrations.
class WaveletAtomGenerator {
public:
    static RealSignal morlet_atom(double freq_hz, double center_s, double sigma_s,
                                  double duration_s, double fs_hz);
    static RealSignal haar_atom(double center_s, double width_s, double duration_s, double fs_hz);
    static RealSignal mexican_hat_atom(double center_s, double scale_s, double duration_s,
                                       double fs_hz);
};

/// Kravchenko-Rvachev atomic functions (isolated from the core framework).
class KravchenkoRvachevGenerator {
public:
    static RealSignal up_function(double duration_s, double fs_hz);
    static RealSignal fup_function(double duration_s, double fs_hz);
    static RealSignal atomic_window(double center_s, double width_s, double duration_s,
                                    double fs_hz);
};

/// Compose multiple components on a shared time grid with gain and time shift.
class SignalComposer {
public:
    SignalComposer(double duration_s, double fs_hz);
    SignalComposer& add_signal(const RealSignal& signal, double gain = 1.0,
                               double time_shift_s = 0.0);
    SignalComposer& add_noise(double stddev, std::uint64_t seed = 0);
    [[nodiscard]] RealSignal build() const;

private:
    double duration_s_;
    double fs_hz_;
    std::size_t n_;
    std::vector<double> acc_;
};

}  // namespace ssa::generation
