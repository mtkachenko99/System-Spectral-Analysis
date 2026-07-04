#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "ssa/core/analytic_signal.hpp"
#include "ssa/core/time_frequency_matrix.hpp"
#include "ssa/windows/windows.hpp"

namespace ssa::transforms {

using core::AnalyticSignal;
using core::TimeFrequencyMatrix;
using windows::WindowType;

/// Common interface for all time-frequency transforms.
class ITimeFrequencyTransform {
public:
    virtual ~ITimeFrequencyTransform() = default;
    [[nodiscard]] virtual TimeFrequencyMatrix compute(const AnalyticSignal& signal) const = 0;
    [[nodiscard]] virtual std::string name() const = 0;
};

// --------------------------------------------------------------------------
// Gabor / STFT
// --------------------------------------------------------------------------
struct GaborConfig {
    std::size_t window_size = 256;
    std::size_t hop_size = 64;
    std::size_t fft_size = 512;
    WindowType window = WindowType::Hann;
    bool normalize_window_energy = true;
    bool synchrosqueeze = false;  ///< reassign frequencies (FSST) to sharpen ridges
    double sst_threshold = 1e-2;  ///< relative magnitude gate for reassignment
};

class GaborTransform final : public ITimeFrequencyTransform {
public:
    explicit GaborTransform(GaborConfig config) : config_(config) {}
    [[nodiscard]] TimeFrequencyMatrix compute(const AnalyticSignal& signal) const override;
    [[nodiscard]] std::string name() const override { return "gabor"; }

private:
    GaborConfig config_;
};

// --------------------------------------------------------------------------
// Adaptive Fourier (Chernogor formalization)
// --------------------------------------------------------------------------
struct AdaptiveFourierConfig {
    std::size_t min_window_size = 64;
    std::size_t max_window_size = 512;
    std::size_t window_step = 64;
    std::size_t hop_size = 64;
    std::size_t fft_size = 512;
    double frequency_resolution_target = 0.0;
    double time_resolution_target = 0.0;
    bool normalize_energy = true;
    bool synchrosqueeze = false;  ///< reassign frequencies (FSST) to sharpen ridges
    double sst_threshold = 1e-2;  ///< relative magnitude gate for reassignment
};

class AdaptiveFourierTransform final : public ITimeFrequencyTransform {
public:
    explicit AdaptiveFourierTransform(AdaptiveFourierConfig config) : config_(config) {}
    [[nodiscard]] TimeFrequencyMatrix compute(const AnalyticSignal& signal) const override;
    [[nodiscard]] std::string name() const override { return "adaptive_fourier"; }

private:
    AdaptiveFourierConfig config_;
};

// --------------------------------------------------------------------------
// Continuous Wavelet Transform
// --------------------------------------------------------------------------
enum class WaveletKind { Morlet, Haar, MexicanHat };

[[nodiscard]] WaveletKind wavelet_from_string(const std::string& name);
[[nodiscard]] std::string to_string(WaveletKind kind);

struct WaveletTransformConfig {
    WaveletKind wavelet = WaveletKind::Morlet;
    std::vector<double> scales;  // if empty, a default geometric set is used
    bool convert_scale_to_frequency = true;
    bool normalize_by_scale = true;
    bool synchrosqueeze = false;  ///< reassign scales to frequency (WSST) to sharpen ridges
    double sst_threshold = 1e-2;  ///< relative magnitude gate for reassignment
};

class WaveletTransform final : public ITimeFrequencyTransform {
public:
    explicit WaveletTransform(WaveletTransformConfig config) : config_(std::move(config)) {}
    [[nodiscard]] TimeFrequencyMatrix compute(const AnalyticSignal& signal) const override;
    [[nodiscard]] std::string name() const override {
        return "wavelet_" + to_string(config_.wavelet);
    }

private:
    WaveletTransformConfig config_;
};

// --------------------------------------------------------------------------
// Wigner-Ville distribution
// --------------------------------------------------------------------------
struct WignerVilleConfig {
    std::size_t fft_size = 256;
    bool suppress_negative_frequencies = true;
    bool normalize_energy = true;
};

class WignerVilleTransform final : public ITimeFrequencyTransform {
public:
    explicit WignerVilleTransform(WignerVilleConfig config) : config_(config) {}
    [[nodiscard]] TimeFrequencyMatrix compute(const AnalyticSignal& signal) const override;
    [[nodiscard]] std::string name() const override { return "wigner_ville"; }

private:
    WignerVilleConfig config_;
};

// --------------------------------------------------------------------------
// Cohen-class framework (Choi-Williams, Born-Jordan)
// --------------------------------------------------------------------------
class ICohenKernel {
public:
    virtual ~ICohenKernel() = default;
    [[nodiscard]] virtual double value(double theta, double tau) const = 0;
    [[nodiscard]] virtual std::string name() const = 0;
};

class ChoiWilliamsKernel final : public ICohenKernel {
public:
    explicit ChoiWilliamsKernel(double sigma) : sigma_(sigma) {}
    [[nodiscard]] double value(double theta, double tau) const override;
    [[nodiscard]] std::string name() const override { return "choi_williams"; }

private:
    double sigma_;
};

class BornJordanKernel final : public ICohenKernel {
public:
    [[nodiscard]] double value(double theta, double tau) const override;
    [[nodiscard]] std::string name() const override { return "born_jordan"; }
};

/// Generic Cohen-class distribution computed through the ambiguity domain.
class CohenClassDistribution {
public:
    explicit CohenClassDistribution(std::unique_ptr<ICohenKernel> kernel, std::size_t fft_size,
                                    bool normalize_kernel = true)
        : kernel_(std::move(kernel)), fft_size_(fft_size), normalize_kernel_(normalize_kernel) {}
    [[nodiscard]] TimeFrequencyMatrix compute(const AnalyticSignal& signal) const;

private:
    std::unique_ptr<ICohenKernel> kernel_;
    std::size_t fft_size_;
    bool normalize_kernel_;
};

struct ChoiWilliamsConfig {
    std::size_t fft_size = 256;
    double sigma = 1.0;
    bool normalize_kernel = true;
};

class ChoiWilliamsTransform final : public ITimeFrequencyTransform {
public:
    explicit ChoiWilliamsTransform(ChoiWilliamsConfig config) : config_(config) {}
    [[nodiscard]] TimeFrequencyMatrix compute(const AnalyticSignal& signal) const override;
    [[nodiscard]] std::string name() const override { return "choi_williams"; }

private:
    ChoiWilliamsConfig config_;
};

struct BornJordanConfig {
    std::size_t fft_size = 256;
    bool normalize_kernel = true;
};

class BornJordanTransform final : public ITimeFrequencyTransform {
public:
    explicit BornJordanTransform(BornJordanConfig config) : config_(config) {}
    [[nodiscard]] TimeFrequencyMatrix compute(const AnalyticSignal& signal) const override;
    [[nodiscard]] std::string name() const override { return "born_jordan"; }

private:
    BornJordanConfig config_;
};

}  // namespace ssa::transforms
