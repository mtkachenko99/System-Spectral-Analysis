#include "ssa/generation/generators.hpp"

#include <cmath>
#include <numbers>
#include <random>
#include <stdexcept>

namespace ssa::generation {

using core::SamplingInfo;

namespace {

constexpr double kPi = std::numbers::pi;

/// Build a uniform time grid of ``n`` points for the given sample rate.
std::vector<double> time_grid(std::size_t n, double fs_hz) {
    std::vector<double> t(n);
    const double dt = 1.0 / fs_hz;
    for (std::size_t i = 0; i < n; ++i) t[i] = static_cast<double>(i) * dt;
    return t;
}

std::size_t sample_count(double duration_s, double fs_hz) {
    if (fs_hz <= 0.0 || duration_s <= 0.0) {
        throw std::invalid_argument("generator: duration and fs must be positive");
    }
    return static_cast<std::size_t>(std::llround(duration_s * fs_hz));
}

RealSignal make(std::vector<double> time, std::vector<double> samples, double fs_hz) {
    auto info = SamplingInfo::from_rate(fs_hz, samples.size());
    return RealSignal{std::move(time), std::move(samples), info};
}

}  // namespace

RealSignal SignalGenerator::sine(double freq_hz, double amplitude, double duration_s, double fs_hz,
                                 double phase_rad) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    std::vector<double> s(n);
    for (std::size_t i = 0; i < n; ++i)
        s[i] = amplitude * std::sin(2.0 * kPi * freq_hz * t[i] + phase_rad);
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal SignalGenerator::multi_tone(const std::vector<double>& freqs_hz,
                                       const std::vector<double>& amps, double duration_s,
                                       double fs_hz) {
    if (freqs_hz.size() != amps.size())
        throw std::invalid_argument("multi_tone: freqs and amps size mismatch");
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    std::vector<double> s(n, 0.0);
    for (std::size_t k = 0; k < freqs_hz.size(); ++k)
        for (std::size_t i = 0; i < n; ++i)
            s[i] += amps[k] * std::sin(2.0 * kPi * freqs_hz[k] * t[i]);
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal SignalGenerator::linear_chirp(double f0_hz, double f1_hz, double duration_s,
                                         double fs_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    const double k = (f1_hz - f0_hz) / duration_s;
    std::vector<double> s(n);
    for (std::size_t i = 0; i < n; ++i)
        s[i] = std::sin(2.0 * kPi * (f0_hz * t[i] + 0.5 * k * t[i] * t[i]));
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal SignalGenerator::quadratic_chirp(double f0_hz, double f1_hz, double duration_s,
                                            double fs_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    const double k = (f1_hz - f0_hz) / (duration_s * duration_s);
    std::vector<double> s(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double ph = f0_hz * t[i] + k * t[i] * t[i] * t[i] / 3.0;
        s[i] = std::sin(2.0 * kPi * ph);
    }
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal SignalGenerator::exponential_chirp(double f0_hz, double f1_hz, double duration_s,
                                              double fs_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    if (f0_hz <= 0.0) throw std::invalid_argument("exponential_chirp: f0 must be > 0");
    const double r = std::pow(f1_hz / f0_hz, 1.0 / duration_s);
    std::vector<double> s(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double ph = f0_hz * (std::pow(r, t[i]) - 1.0) / std::log(r);
        s[i] = std::sin(2.0 * kPi * ph);
    }
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal SignalGenerator::gaussian_pulse(double center_s, double sigma_s, double duration_s,
                                           double fs_hz, double carrier_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    std::vector<double> s(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double g = std::exp(-0.5 * std::pow((t[i] - center_s) / sigma_s, 2.0));
        s[i] = carrier_hz > 0.0 ? g * std::cos(2.0 * kPi * carrier_hz * (t[i] - center_s)) : g;
    }
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal SignalGenerator::white_noise(double stddev, double duration_s, double fs_hz,
                                        std::uint64_t seed) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, stddev);
    std::vector<double> s(n);
    for (auto& v : s) v = dist(rng);
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal SignalGenerator::uniform_noise(double amplitude, double duration_s, double fs_hz,
                                          std::uint64_t seed) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-amplitude, amplitude);
    std::vector<double> s(n);
    for (auto& v : s) v = dist(rng);
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal WaveletAtomGenerator::morlet_atom(double freq_hz, double center_s, double sigma_s,
                                             double duration_s, double fs_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    std::vector<double> s(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double env = std::exp(-0.5 * std::pow((t[i] - center_s) / sigma_s, 2.0));
        s[i] = env * std::cos(2.0 * kPi * freq_hz * (t[i] - center_s));
    }
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal WaveletAtomGenerator::haar_atom(double center_s, double width_s, double duration_s,
                                           double fs_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    std::vector<double> s(n, 0.0);
    const double half = width_s / 2.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = t[i] - center_s;
        if (d >= -half && d < 0.0) s[i] = 1.0;
        else if (d >= 0.0 && d < half) s[i] = -1.0;
    }
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal WaveletAtomGenerator::mexican_hat_atom(double center_s, double scale_s,
                                                  double duration_s, double fs_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    std::vector<double> s(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = (t[i] - center_s) / scale_s;
        s[i] = (1.0 - x * x) * std::exp(-0.5 * x * x);
    }
    return make(std::move(t), std::move(s), fs_hz);
}

namespace {

/// Iterative approximation of the Fabius/up(x) atomic function on [-1, 1].
/// up(x) satisfies up'(x) = 2*up(2x+1) - 2*up(2x-1); we build it by repeated
/// self-convolution of the indicator of [-1/2, 1/2], which converges to up.
std::vector<double> up_kernel(std::size_t n) {
    std::vector<double> f(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) f[i] = 1.0;  // start from a box
    for (int iter = 0; iter < 8; ++iter) {
        std::vector<double> g(n, 0.0);
        const std::size_t half = std::max<std::size_t>(1, n / (std::size_t(2) << iter));
        double acc = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            acc += f[i];
            if (i >= half) acc -= f[i - half];
            g[i] = acc / static_cast<double>(half);
        }
        f.swap(g);
    }
    double mx = 0.0;
    for (double v : f) mx = std::max(mx, v);
    if (mx > 0.0)
        for (double& v : f) v /= mx;
    return f;
}

}  // namespace

RealSignal KravchenkoRvachevGenerator::up_function(double duration_s, double fs_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    auto s = up_kernel(n);
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal KravchenkoRvachevGenerator::fup_function(double duration_s, double fs_hz) {
    // fup1 approximated as the integral of up(x), rescaled to [0, 1].
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    auto up = up_kernel(n);
    std::vector<double> s(n, 0.0);
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += up[i];
        s[i] = acc;
    }
    if (acc > 0.0)
        for (double& v : s) v /= acc;
    return make(std::move(t), std::move(s), fs_hz);
}

RealSignal KravchenkoRvachevGenerator::atomic_window(double center_s, double width_s,
                                                     double duration_s, double fs_hz) {
    const std::size_t n = sample_count(duration_s, fs_hz);
    auto t = time_grid(n, fs_hz);
    const std::size_t wlen = std::max<std::size_t>(2, static_cast<std::size_t>(width_s * fs_hz));
    auto kernel = up_kernel(wlen);
    std::vector<double> s(n, 0.0);
    const double start = center_s - width_s / 2.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double rel = (t[i] - start) / width_s;  // 0..1 inside window
        if (rel >= 0.0 && rel < 1.0) {
            const auto idx = static_cast<std::size_t>(rel * static_cast<double>(wlen - 1));
            s[i] = kernel[idx];
        }
    }
    return make(std::move(t), std::move(s), fs_hz);
}

SignalComposer::SignalComposer(double duration_s, double fs_hz)
    : duration_s_(duration_s), fs_hz_(fs_hz), n_(sample_count(duration_s, fs_hz)), acc_(n_, 0.0) {}

SignalComposer& SignalComposer::add_signal(const RealSignal& signal, double gain,
                                           double time_shift_s) {
    const auto shift = static_cast<std::ptrdiff_t>(std::llround(time_shift_s * fs_hz_));
    const auto src = signal.samples();
    for (std::size_t i = 0; i < n_; ++i) {
        const std::ptrdiff_t j = static_cast<std::ptrdiff_t>(i) - shift;
        if (j >= 0 && static_cast<std::size_t>(j) < src.size()) acc_[i] += gain * src[j];
    }
    return *this;
}

SignalComposer& SignalComposer::add_noise(double stddev, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, stddev);
    for (auto& v : acc_) v += dist(rng);
    return *this;
}

RealSignal SignalComposer::build() const {
    auto t = time_grid(n_, fs_hz_);
    return make(std::move(t), acc_, fs_hz_);
}

}  // namespace ssa::generation
