#pragma once

#include "ssa/core/analytic_signal.hpp"
#include "ssa/core/complex_signal.hpp"
#include "ssa/core/real_signal.hpp"

namespace ssa::preprocessing {

using core::AnalyticSignal;
using core::ComplexSignal;
using core::RealSignal;

/// Amplitude scaling policy.
enum class NormalizationMode { None, Peak, Rms, ZScore };

/// Amplitude normalizer for real signals.
class Normalizer {
public:
    explicit Normalizer(NormalizationMode mode) : mode_(mode) {}
    [[nodiscard]] RealSignal apply(const RealSignal& signal) const;

private:
    NormalizationMode mode_;
};

/// Remove the mean (DC) component from a real or complex signal.
class DcRemoval {
public:
    [[nodiscard]] static RealSignal apply(const RealSignal& signal);
    [[nodiscard]] static ComplexSignal apply(const ComplexSignal& signal);
};

/// Remove a low-order polynomial trend from a real signal.
class Detrender {
public:
    explicit Detrender(int order = 1) : order_(order) {}
    [[nodiscard]] RealSignal apply(const RealSignal& signal) const;

private:
    int order_;
};

/// FFT-based Hilbert transform: real signal -> analytic complex signal.
class HilbertTransform {
public:
    [[nodiscard]] ComplexSignal analytic(const RealSignal& signal) const;
};

/// Factory producing the canonical AnalyticSignal for transforms.
class AnalyticSignalBuilder {
public:
    [[nodiscard]] static AnalyticSignal from_real(const RealSignal& signal);
    [[nodiscard]] static AnalyticSignal from_complex_iq(const ComplexSignal& signal);
};

}  // namespace ssa::preprocessing
