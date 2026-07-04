#include "ssa/preprocessing/preprocessing.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "ssa/core/fft.hpp"
#include "ssa/core/validation.hpp"

namespace ssa::preprocessing {

using core::Fft;
using core::SamplingInfo;

RealSignal Normalizer::apply(const RealSignal& signal) const {
    const auto src = signal.samples();
    std::vector<double> out(src.begin(), src.end());
    const std::size_t n = out.size();
    if (n == 0 || mode_ == NormalizationMode::None) {
        return RealSignal{{signal.time().begin(), signal.time().end()}, std::move(out),
                          signal.sampling()};
    }
    switch (mode_) {
        case NormalizationMode::Peak: {
            double peak = 0.0;
            for (double v : out) peak = std::max(peak, std::abs(v));
            if (peak > 0.0)
                for (double& v : out) v /= peak;
            break;
        }
        case NormalizationMode::Rms: {
            double e = 0.0;
            for (double v : out) e += v * v;
            const double rms = std::sqrt(e / static_cast<double>(n));
            if (rms > 0.0)
                for (double& v : out) v /= rms;
            break;
        }
        case NormalizationMode::ZScore: {
            const double mean = std::accumulate(out.begin(), out.end(), 0.0) /
                                static_cast<double>(n);
            double var = 0.0;
            for (double v : out) var += (v - mean) * (v - mean);
            const double sd = std::sqrt(var / static_cast<double>(n));
            for (double& v : out) v = sd > 0.0 ? (v - mean) / sd : 0.0;
            break;
        }
        case NormalizationMode::None:
            break;
    }
    return RealSignal{{signal.time().begin(), signal.time().end()}, std::move(out),
                      signal.sampling()};
}

RealSignal DcRemoval::apply(const RealSignal& signal) {
    const auto src = signal.samples();
    std::vector<double> out(src.begin(), src.end());
    if (!out.empty()) {
        const double mean = std::accumulate(out.begin(), out.end(), 0.0) /
                            static_cast<double>(out.size());
        for (double& v : out) v -= mean;
    }
    return RealSignal{{signal.time().begin(), signal.time().end()}, std::move(out),
                      signal.sampling()};
}

ComplexSignal DcRemoval::apply(const ComplexSignal& signal) {
    const auto src = signal.samples();
    std::vector<std::complex<double>> out(src.begin(), src.end());
    if (!out.empty()) {
        std::complex<double> mean{0.0, 0.0};
        for (const auto& v : out) mean += v;
        mean /= static_cast<double>(out.size());
        for (auto& v : out) v -= mean;
    }
    return ComplexSignal{{signal.time().begin(), signal.time().end()}, std::move(out),
                         signal.sampling()};
}

RealSignal Detrender::apply(const RealSignal& signal) const {
    const auto src = signal.samples();
    const std::size_t n = src.size();
    std::vector<double> out(src.begin(), src.end());
    if (n < 2 || order_ < 1) {
        return RealSignal{{signal.time().begin(), signal.time().end()}, std::move(out),
                          signal.sampling()};
    }
    // Least-squares polynomial fit via normal equations (order_ small).
    const int m = order_ + 1;
    std::vector<std::vector<double>> a(m, std::vector<double>(m, 0.0));
    std::vector<double> b(m, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i) / static_cast<double>(n - 1);
        std::vector<double> p(m, 1.0);
        for (int k = 1; k < m; ++k) p[k] = p[k - 1] * x;
        for (int r = 0; r < m; ++r) {
            b[r] += p[r] * src[i];
            for (int c = 0; c < m; ++c) a[r][c] += p[r] * p[c];
        }
    }
    // Gaussian elimination.
    for (int c = 0; c < m; ++c) {
        int piv = c;
        for (int r = c + 1; r < m; ++r)
            if (std::abs(a[r][c]) > std::abs(a[piv][c])) piv = r;
        std::swap(a[c], a[piv]);
        std::swap(b[c], b[piv]);
        const double d = a[c][c];
        if (std::abs(d) < 1e-15) continue;
        for (int r = 0; r < m; ++r) {
            if (r == c) continue;
            const double f = a[r][c] / d;
            for (int k = c; k < m; ++k) a[r][k] -= f * a[c][k];
            b[r] -= f * b[c];
        }
    }
    std::vector<double> coef(m, 0.0);
    for (int r = 0; r < m; ++r) coef[r] = std::abs(a[r][r]) > 1e-15 ? b[r] / a[r][r] : 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i) / static_cast<double>(n - 1);
        double trend = 0.0, xp = 1.0;
        for (int k = 0; k < m; ++k) {
            trend += coef[k] * xp;
            xp *= x;
        }
        out[i] -= trend;
    }
    return RealSignal{{signal.time().begin(), signal.time().end()}, std::move(out),
                      signal.sampling()};
}

ComplexSignal HilbertTransform::analytic(const RealSignal& signal) const {
    const auto src = signal.samples();
    core::require_finite(src, "HilbertTransform");
    const std::size_t n = src.size();
    const std::size_t nfft = Fft::next_pow2(n);
    std::vector<std::complex<double>> spec(nfft, {0.0, 0.0});
    for (std::size_t i = 0; i < n; ++i) spec[i] = {src[i], 0.0};
    Fft::forward(spec);
    // Apply the analytic filter h[k].
    const std::size_t half = nfft / 2;
    for (std::size_t k = 0; k < nfft; ++k) {
        double h = 0.0;
        if (k == 0 || k == half)
            h = 1.0;
        else if (k < half)
            h = 2.0;
        spec[k] *= h;
    }
    Fft::inverse(spec);
    std::vector<std::complex<double>> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = spec[i];
    return ComplexSignal{{signal.time().begin(), signal.time().end()}, std::move(out),
                         signal.sampling()};
}

AnalyticSignal AnalyticSignalBuilder::from_real(const RealSignal& signal) {
    HilbertTransform h;
    return AnalyticSignal{h.analytic(signal)};
}

AnalyticSignal AnalyticSignalBuilder::from_complex_iq(const ComplexSignal& signal) {
    core::require_finite(signal.samples(), "AnalyticSignalBuilder::from_complex_iq");
    return AnalyticSignal{signal};
}

}  // namespace ssa::preprocessing
