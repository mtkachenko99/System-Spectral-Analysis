#pragma once

#include <string>
#include <unordered_map>

#include "ssa/core/analytic_signal.hpp"
#include "ssa/core/time_frequency_matrix.hpp"
#include "ssa/features/parameter_extractor.hpp"
#include "ssa/transforms/transforms.hpp"

namespace ssa::pipeline {

/// Switches selecting which transforms the pipeline computes.
struct AnalysisConfig {
    bool compute_gabor = true;
    bool compute_adaptive_fourier = true;
    bool compute_wavelet_morlet = true;
    bool compute_wavelet_haar = true;
    bool compute_wavelet_mexican_hat = true;
    bool compute_wigner_ville = true;
    bool compute_choi_williams = true;
    bool compute_born_jordan = true;

    /// Enable synchrosqueezing for the STFT/adaptive-Fourier/wavelet transforms.
    bool synchrosqueeze = false;

    // Transform parameters (sensible defaults; overridable by CLI/JSON).
    transforms::GaborConfig gabor{};
    transforms::AdaptiveFourierConfig adaptive_fourier{};
    transforms::WignerVilleConfig wigner_ville{};
    transforms::ChoiWilliamsConfig choi_williams{};
    transforms::BornJordanConfig born_jordan{};
};

/// Aggregated outputs of an analysis run, keyed by transform name.
struct AnalysisResult {
    std::unordered_map<std::string, core::TimeFrequencyMatrix> transforms;
    std::unordered_map<std::string, features::EnergyDistribution> energy;
    std::unordered_map<std::string, features::RidgeMap> ridges;
    std::unordered_map<std::string, double> entropy;
    std::unordered_map<std::string, double> sparsity;
};

/// Orchestration layer: owns transforms, runs them and extracts features.
class AnalysisPipeline {
public:
    explicit AnalysisPipeline(AnalysisConfig config) : config_(std::move(config)) {}
    [[nodiscard]] AnalysisResult run(const core::AnalyticSignal& signal) const;

private:
    AnalysisConfig config_;
};

}  // namespace ssa::pipeline
