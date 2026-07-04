#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "ssa/filters/filters.hpp"

using namespace ssa::filters;

namespace {

/// Deterministic uniform pseudo-random source in [-1, 1) for reproducible tests.
class Lcg {
public:
    explicit Lcg(std::uint64_t seed) : s_(seed) {}
    double next() {
        s_ = s_ * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(s_ >> 11) / static_cast<double>(1ULL << 53) * 2.0 - 1.0;
    }
    std::vector<double> sequence(std::size_t n) {
        std::vector<double> v(n);
        for (double& x : v) x = next();
        return v;
    }

private:
    std::uint64_t s_;
};

/// Reference FIR convolution y[n] = sum_k b[k] x[n-k] (used to build targets).
std::vector<double> convolve(const std::vector<double>& b, const std::vector<double>& x) {
    return FirFilter{b}.process(x);
}

}  // namespace

// ===========================================================================
// FIR
// ===========================================================================
TEST(FirFilter, ImpulseResponseEqualsCoefficients) {
    const std::vector<double> b{0.25, 0.5, -0.75, 0.1};
    FirFilter flt{b};
    std::vector<double> impulse(8, 0.0);
    impulse[0] = 1.0;
    const auto y = flt.process(impulse);
    for (std::size_t k = 0; k < b.size(); ++k) EXPECT_NEAR(y[k], b[k], 1e-12);
    for (std::size_t k = b.size(); k < y.size(); ++k) EXPECT_NEAR(y[k], 0.0, 1e-12);
}

TEST(FirFilter, IdentityPassesSignalThrough) {
    FirFilter flt{{1.0}};
    const std::vector<double> x{3.0, -1.0, 2.5, 0.0, 7.0};
    const auto y = flt.process(x);
    ASSERT_EQ(y.size(), x.size());
    for (std::size_t i = 0; i < x.size(); ++i) EXPECT_DOUBLE_EQ(y[i], x[i]);
}

TEST(FirFilter, MovingAverageSmoothsConstant) {
    FirFilter flt{{0.5, 0.5}};
    const std::vector<double> x(6, 4.0);
    const auto y = flt.process(x);
    EXPECT_NEAR(y[0], 2.0, 1e-12);  // half of the first sample (zero history)
    for (std::size_t i = 1; i < y.size(); ++i) EXPECT_NEAR(y[i], 4.0, 1e-12);
}

TEST(FirFilter, RejectsEmptyCoefficients) {
    EXPECT_THROW(FirFilter{std::vector<double>{}}, std::invalid_argument);
}

// ===========================================================================
// IIR
// ===========================================================================
TEST(IirFilter, OnePoleImpulseResponseIsGeometric) {
    // y[n] = x[n] + alpha y[n-1]  ->  b = {1}, a = {1, -alpha}
    const double alpha = 0.8;
    IirFilter flt{{1.0}, {1.0, -alpha}};
    std::vector<double> impulse(10, 0.0);
    impulse[0] = 1.0;
    const auto y = flt.process(impulse);
    for (std::size_t n = 0; n < y.size(); ++n) EXPECT_NEAR(y[n], std::pow(alpha, n), 1e-10);
}

TEST(IirFilter, OnePoleStepConvergesToDcGain) {
    const double alpha = 0.9;
    IirFilter flt{{1.0}, {1.0, -alpha}};
    const std::vector<double> step(400, 1.0);
    const auto y = flt.process(step);
    EXPECT_NEAR(y.back(), 1.0 / (1.0 - alpha), 1e-3);  // DC gain = 1/(1-alpha)
}

TEST(IirFilter, NormalisesByLeadingDenominator) {
    // b = {2}, a = {2}  =>  unity gain identity filter.
    IirFilter flt{{2.0}, {2.0}};
    const std::vector<double> x{1.0, -2.0, 3.5};
    const auto y = flt.process(x);
    for (std::size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(y[i], x[i], 1e-12);
}

TEST(IirFilter, MatchesFirWhenNoFeedback) {
    const std::vector<double> b{0.2, 0.3, 0.5};
    IirFilter iir{b, {1.0}};
    FirFilter fir{b};
    const std::vector<double> x{1.0, 2.0, -1.0, 0.5, 3.0, -2.0};
    const auto yi = iir.process(x);
    const auto yf = fir.process(x);
    for (std::size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(yi[i], yf[i], 1e-12);
}

TEST(IirFilter, RejectsZeroLeadingDenominator) {
    EXPECT_THROW((IirFilter{{1.0}, {0.0, 0.5}}), std::invalid_argument);
}

// ===========================================================================
// LMS
// ===========================================================================
TEST(LmsFilter, IdentifiesUnknownFirSystem) {
    const std::vector<double> h{0.5, -0.3, 0.2};
    Lcg rng{12345};
    const auto x = rng.sequence(8000);
    const auto d = convolve(h, x);

    LmsFilter flt{h.size(), 0.5, /*normalized=*/true};
    const auto r = flt.run(x, d);

    ASSERT_EQ(r.weights.size(), h.size());
    for (std::size_t k = 0; k < h.size(); ++k) EXPECT_NEAR(r.weights[k], h[k], 2e-2);

    // Steady-state error should be far smaller than the initial transient.
    const double tail = std::abs(r.error[r.error.size() - 1]);
    EXPECT_LT(tail, 1e-2);
}

TEST(LmsFilter, RejectsInvalidParameters) {
    EXPECT_THROW((LmsFilter{0, 0.1}), std::invalid_argument);
    EXPECT_THROW((LmsFilter{4, 0.0}), std::invalid_argument);
}

// ===========================================================================
// RLS
// ===========================================================================
TEST(RlsFilter, ConvergesFasterAndAccurately) {
    const std::vector<double> h{0.9, -0.4, 0.1, 0.25};
    Lcg rng{2024};
    const auto x = rng.sequence(2000);
    const auto d = convolve(h, x);

    RlsFilter flt{h.size(), 0.999, 100.0};
    const auto r = flt.run(x, d);

    for (std::size_t k = 0; k < h.size(); ++k) EXPECT_NEAR(r.weights[k], h[k], 1e-3);
    EXPECT_LT(std::abs(r.error.back()), 1e-4);
}

TEST(RlsFilter, RejectsInvalidParameters) {
    EXPECT_THROW((RlsFilter{4, 1.5}), std::invalid_argument);
    EXPECT_THROW((RlsFilter{4, 0.99, 0.0}), std::invalid_argument);
}

// ===========================================================================
// Kalman
// ===========================================================================
TEST(KalmanFilter1D, DenoisesConstantSignal) {
    const double truth = 2.0;
    Lcg rng{7};
    std::vector<double> z(1000);
    double meas_sq = 0.0;
    for (auto& m : z) {
        const double noise = 0.5 * rng.next();
        m = truth + noise;
        meas_sq += (m - truth) * (m - truth);
    }
    meas_sq /= static_cast<double>(z.size());

    KalmanFilter1D::Config cfg;
    cfg.process_noise = 1e-5;
    cfg.measurement_noise = 0.25;  // ~ variance of the uniform noise
    cfg.initial_estimate = z.front();
    KalmanFilter1D flt{cfg};
    const auto est = flt.run(z);

    EXPECT_NEAR(est.back(), truth, 0.1);

    // Estimation error variance over the tail must beat the raw measurement noise.
    double est_sq = 0.0;
    const std::size_t lo = est.size() / 2;
    for (std::size_t i = lo; i < est.size(); ++i) est_sq += (est[i] - truth) * (est[i] - truth);
    est_sq /= static_cast<double>(est.size() - lo);
    EXPECT_LT(est_sq, meas_sq);
    EXPECT_LT(flt.covariance(), cfg.initial_covariance);
}

TEST(KalmanFilter1D, TracksStepAndRejectsBadNoise) {
    KalmanFilter1D::Config cfg;
    cfg.process_noise = 1e-2;
    cfg.measurement_noise = 1e-3;
    KalmanFilter1D flt{cfg};
    for (int i = 0; i < 200; ++i) flt.update(5.0);
    EXPECT_NEAR(flt.estimate(), 5.0, 1e-2);

    cfg.measurement_noise = 0.0;  // R must be strictly positive
    EXPECT_THROW(KalmanFilter1D{cfg}, std::invalid_argument);
}
