#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

#include "ssa/core/time_frequency_matrix.hpp"
#include "ssa/generation/generators.hpp"
#include "ssa/preprocessing/preprocessing.hpp"
#include "ssa/transforms/transforms.hpp"

using namespace ssa;

namespace {

constexpr double kFs = 2000.0;
constexpr double kTone = 200.0;
constexpr double kDuration = 1.0;

core::AnalyticSignal tone_signal() {
    auto s = generation::SignalGenerator::sine(kTone, 1.0, kDuration, kFs);
    return preprocessing::AnalyticSignalBuilder::from_real(s);
}

/// Peak-frequency and energy-concentration ratio of one time slice.
struct RowStat {
    double peak_freq_hz;
    double peak_ratio;  // dominant-bin energy / total row energy in [0, 1]
};

RowStat row_stat(const core::TimeFrequencyMatrix& tf, std::size_t row) {
    double total = 0.0, peak = 0.0;
    std::size_t peak_bin = 0;
    for (std::size_t f = 0; f < tf.cols(); ++f) {
        const double e = tf.at(row, f) * tf.at(row, f);
        total += e;
        if (e > peak) {
            peak = e;
            peak_bin = f;
        }
    }
    return {tf.frequency_axis()[peak_bin], total > 0.0 ? peak / total : 0.0};
}

bool all_finite_nonneg(const core::TimeFrequencyMatrix& tf) {
    for (double v : tf.values())
        if (!std::isfinite(v) || v < 0.0) return false;
    return true;
}

}  // namespace

// ===========================================================================
// Gabor / STFT synchrosqueezing
// ===========================================================================
TEST(SynchrosqueezeStft, ConcentratesToneAtTrueFrequency) {
    const auto sig = tone_signal();
    transforms::GaborConfig plain;
    transforms::GaborConfig sst = plain;
    sst.synchrosqueeze = true;

    const auto tf_plain = transforms::GaborTransform{plain}.compute(sig);
    const auto tf_sst = transforms::GaborTransform{sst}.compute(sig);

    ASSERT_EQ(tf_sst.metadata.at("synchrosqueezed"), "true");
    EXPECT_TRUE(all_finite_nonneg(tf_sst));

    const std::size_t mid = tf_sst.rows() / 2;
    const auto ps = row_stat(tf_sst, mid);
    const auto pp = row_stat(tf_plain, mid);

    EXPECT_NEAR(ps.peak_freq_hz, kTone, 8.0);        // correct reassignment (sign!)
    EXPECT_GT(ps.peak_ratio, pp.peak_ratio * 1.05);  // sharper than plain STFT
}

// ===========================================================================
// Adaptive Fourier synchrosqueezing
// ===========================================================================
TEST(SynchrosqueezeAdaptiveFourier, ConcentratesTone) {
    const auto sig = tone_signal();
    transforms::AdaptiveFourierConfig plain;
    transforms::AdaptiveFourierConfig sst = plain;
    sst.synchrosqueeze = true;

    const auto tf_plain = transforms::AdaptiveFourierTransform{plain}.compute(sig);
    const auto tf_sst = transforms::AdaptiveFourierTransform{sst}.compute(sig);

    EXPECT_TRUE(all_finite_nonneg(tf_sst));
    const std::size_t mid = tf_sst.rows() / 2;
    const auto ps = row_stat(tf_sst, mid);
    const auto pp = row_stat(tf_plain, mid);

    EXPECT_NEAR(ps.peak_freq_hz, kTone, 10.0);
    EXPECT_GE(ps.peak_ratio, pp.peak_ratio);
}

// ===========================================================================
// Wavelet synchrosqueezing
// ===========================================================================
TEST(SynchrosqueezeWavelet, ConcentratesToneAtTrueFrequency) {
    const auto sig = tone_signal();
    transforms::WaveletTransformConfig plain{transforms::WaveletKind::Morlet, {}, true, true};
    transforms::WaveletTransformConfig sst = plain;
    sst.synchrosqueeze = true;

    const auto tf_plain = transforms::WaveletTransform{plain}.compute(sig);
    const auto tf_sst = transforms::WaveletTransform{sst}.compute(sig);

    ASSERT_EQ(tf_sst.metadata.at("synchrosqueezed"), "true");
    EXPECT_TRUE(all_finite_nonneg(tf_sst));

    const std::size_t mid = tf_sst.rows() / 2;
    const auto ps = row_stat(tf_sst, mid);
    const auto pp = row_stat(tf_plain, mid);

    // Geometric scale grid -> looser absolute tolerance (relative ~10%).
    EXPECT_NEAR(ps.peak_freq_hz, kTone, 0.12 * kTone);
    EXPECT_GT(ps.peak_ratio, pp.peak_ratio);
}
