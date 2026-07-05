#include "ssa/pipeline/pipeline.hpp"

#include <memory>
#include <vector>

namespace ssa::pipeline {

using core::AnalyticSignal;
using core::TimeFrequencyMatrix;
using features::ParameterExtractor;
using transforms::ITimeFrequencyTransform;

AnalysisResult AnalysisPipeline::run(const AnalyticSignal& signal) const {
    std::vector<std::unique_ptr<ITimeFrequencyTransform>> active;
    const bool sst = config_.synchrosqueeze;

    // Wavelet config factory applying the synchrosqueezing switch.
    const auto wavelet_cfg = [sst](transforms::WaveletKind kind) {
        transforms::WaveletTransformConfig c{kind, {}, true, true};
        c.synchrosqueeze = sst;
        return c;
    };

    if (config_.compute_gabor) {
        auto cfg = config_.gabor;
        cfg.synchrosqueeze = sst;
        active.push_back(std::make_unique<transforms::GaborTransform>(cfg));
    }
    if (config_.compute_adaptive_fourier) {
        auto cfg = config_.adaptive_fourier;
        cfg.synchrosqueeze = sst;
        active.push_back(std::make_unique<transforms::AdaptiveFourierTransform>(cfg));
    }
    if (config_.compute_wavelet_morlet)
        active.push_back(std::make_unique<transforms::WaveletTransform>(
            wavelet_cfg(transforms::WaveletKind::Morlet)));
    if (config_.compute_wavelet_haar)
        active.push_back(std::make_unique<transforms::WaveletTransform>(
            wavelet_cfg(transforms::WaveletKind::Haar)));
    if (config_.compute_wavelet_mexican_hat)
        active.push_back(std::make_unique<transforms::WaveletTransform>(
            wavelet_cfg(transforms::WaveletKind::MexicanHat)));
    if (config_.compute_wigner_ville)
        active.push_back(std::make_unique<transforms::WignerVilleTransform>(config_.wigner_ville));
    if (config_.compute_choi_williams)
        active.push_back(std::make_unique<transforms::ChoiWilliamsTransform>(config_.choi_williams));
    if (config_.compute_born_jordan)
        active.push_back(std::make_unique<transforms::BornJordanTransform>(config_.born_jordan));

    AnalysisResult result;
    ParameterExtractor extractor;
    for (const auto& tr : active) {
        auto tf = tr->compute(signal);
        const std::string key = tf.name;
        result.energy[key] = extractor.energy_distribution(tf);
        result.ridges[key] = extractor.ridge_map(tf);
        result.entropy[key] = extractor.time_frequency_entropy(tf);
        result.sparsity[key] = extractor.time_frequency_sparsity(tf);
        result.transforms[key] = std::move(tf);
    }
    return result;
}

}  // namespace ssa::pipeline
