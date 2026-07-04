#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include "ssa/core/fft.hpp"
#include "ssa/features/parameter_extractor.hpp"
#include "ssa/generation/generators.hpp"
#include "ssa/preprocessing/preprocessing.hpp"
#include "ssa/transforms/transforms.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << '\n';
        ++g_failures;
    } else {
        std::cout << "[ ok ] " << msg << '\n';
    }
}

using namespace ssa;

void test_fft_roundtrip() {
    std::vector<std::complex<double>> x(8);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = {static_cast<double>(i), 0.0};
    auto y = x;
    core::Fft::forward(y);
    core::Fft::inverse(y);
    double err = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) err += std::abs(y[i] - x[i]);
    check(err < 1e-9, "FFT forward/inverse round-trip");
}

void test_hilbert_envelope() {
    const double fs = 1000.0;
    auto s = generation::SignalGenerator::sine(50.0, 1.0, 1.0, fs);
    auto cx = preprocessing::HilbertTransform{}.analytic(s);
    // Analytic envelope of a unit sine should be ~1 in the interior.
    const auto samp = cx.samples();
    double mean_env = 0.0;
    std::size_t lo = samp.size() / 4, hi = 3 * samp.size() / 4;
    for (std::size_t i = lo; i < hi; ++i) mean_env += std::abs(samp[i]);
    mean_env /= static_cast<double>(hi - lo);
    check(std::abs(mean_env - 1.0) < 0.1, "Hilbert analytic envelope ~ 1");
}

void test_gabor_tone_ridge() {
    const double fs = 2000.0;
    auto s = generation::SignalGenerator::sine(200.0, 1.0, 1.0, fs);
    auto a = preprocessing::AnalyticSignalBuilder::from_real(s);
    transforms::GaborConfig cfg;
    cfg.window_size = 256;
    cfg.hop_size = 128;
    cfg.fft_size = 512;
    auto tf = transforms::GaborTransform{cfg}.compute(a);
    auto ridge = features::ParameterExtractor{}.ridge_map(tf).global_ridge;
    double mid = ridge[ridge.size() / 2].frequency_hz;
    check(std::abs(mid - 200.0) < 20.0, "Gabor ridge near 200 Hz tone");
}

void test_features_finite() {
    const double fs = 2000.0;
    auto s = generation::SignalGenerator::linear_chirp(50.0, 400.0, 1.0, fs);
    auto a = preprocessing::AnalyticSignalBuilder::from_real(s);
    auto tf = transforms::WignerVilleTransform{{256, true, true}}.compute(a);
    features::ParameterExtractor ex;
    bool finite = true;
    for (double v : ex.spectral_centroid(tf)) finite = finite && std::isfinite(v);
    for (double v : ex.bandwidth(tf)) finite = finite && std::isfinite(v);
    finite = finite && std::isfinite(ex.time_frequency_entropy(tf));
    check(finite, "Feature extraction produces finite values");
}

}  // namespace

int main() {
    test_fft_roundtrip();
    test_hilbert_envelope();
    test_gabor_tone_ridge();
    test_features_finite();
    if (g_failures == 0) {
        std::cout << "\nAll tests passed.\n";
        return EXIT_SUCCESS;
    }
    std::cerr << "\n" << g_failures << " test(s) failed.\n";
    return EXIT_FAILURE;
}
