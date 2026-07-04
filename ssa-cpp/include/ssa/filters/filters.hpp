#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace ssa::filters {

/// Per-sample trace produced by an adaptive filter over a batch run.
///
/// Members
/// -------
/// output : std::vector<double>
///     A-priori filter output y[n] at every step.
/// error : std::vector<double>
///     Instantaneous error e[n] = d[n] - y[n].
/// weights : std::vector<double>
///     Final tap-weight vector after the last update.
struct AdaptiveResult {
    std::vector<double> output;
    std::vector<double> error;
    std::vector<double> weights;
};

/// Finite Impulse Response filter, direct form: y[n] = sum_k b[k] x[n-k].
///
/// Uses a circular delay line so each sample costs O(N) multiply-adds and no
/// per-sample allocation.
class FirFilter {
public:
    /// Construct from feed-forward coefficients ``b`` (must be non-empty).
    explicit FirFilter(std::vector<double> b);

    /// Filter a single sample and advance the delay line.
    double process(double x);

    /// Filter a whole block, returning one output per input sample.
    [[nodiscard]] std::vector<double> process(std::span<const double> x);

    /// Clear the internal delay line (weights are preserved).
    void reset() noexcept;

    [[nodiscard]] const std::vector<double>& coefficients() const noexcept { return b_; }
    [[nodiscard]] std::size_t order() const noexcept { return b_.size() - 1; }

private:
    std::vector<double> b_;      ///< feed-forward taps
    std::vector<double> state_;  ///< circular delay line, size == b_.size()
    std::size_t pos_ = 0;        ///< write cursor into state_
};

/// Infinite Impulse Response filter (rational transfer function).
///
/// Implements the numerically favourable transposed Direct-Form II recursion
///     a0 y[n] = sum_k b[k] x[n-k] - sum_{k>=1} a[k] y[n-k].
/// Coefficients are normalised by ``a[0]`` at construction, so ``a[0] != 0``.
class IirFilter {
public:
    /// Construct from feed-forward ``b`` and feedback ``a`` coefficients.
    /// ``a`` may be omitted as {1} to obtain a pure FIR response.
    IirFilter(std::vector<double> b, std::vector<double> a);

    double process(double x);
    [[nodiscard]] std::vector<double> process(std::span<const double> x);
    void reset() noexcept;

    [[nodiscard]] const std::vector<double>& feedforward() const noexcept { return b_; }
    [[nodiscard]] const std::vector<double>& feedback() const noexcept { return a_; }

private:
    std::vector<double> b_;  ///< feed-forward, padded to filter order
    std::vector<double> a_;  ///< feedback, normalised (a_[0] == 1), padded
    std::vector<double> z_;  ///< transposed-form state, size order-1
};

/// Least-Mean-Squares adaptive FIR filter.
///
/// Optionally normalised (NLMS): the step is scaled by 1/(eps + ||x||^2),
/// which decouples convergence speed from the input power.
class LmsFilter {
public:
    /// Parameters
    /// ----------
    /// num_taps : std::size_t
    ///     Adaptive FIR length N (> 0).
    /// mu : double
    ///     Step size. Stable LMS needs 0 < mu < 2/(N * input_power).
    /// normalized : bool
    ///     Use the NLMS update when true.
    /// eps : double
    ///     Regularisation added to the NLMS denominator.
    LmsFilter(std::size_t num_taps, double mu, bool normalized = false, double eps = 1e-6);

    /// One adaptation step: predict ``d`` from the delay line fed by ``x`` and
    /// update the weights. Returns the a-priori output y[n].
    double update(double x, double d);

    /// Run over reference ``x`` and desired ``d`` (equal length required).
    [[nodiscard]] AdaptiveResult run(std::span<const double> x, std::span<const double> d);

    void reset() noexcept;
    [[nodiscard]] const std::vector<double>& weights() const noexcept { return w_; }

private:
    std::vector<double> w_;  ///< tap weights
    std::vector<double> x_;  ///< delay line, most-recent-first
    double mu_;
    double eps_;
    bool normalized_;
};

/// Recursive-Least-Squares adaptive FIR filter.
///
/// Tracks the inverse input-autocorrelation estimate ``P`` (N x N) and yields
/// far faster convergence than LMS at O(N^2) cost per sample.
class RlsFilter {
public:
    /// Parameters
    /// ----------
    /// num_taps : std::size_t
    ///     Adaptive FIR length N (> 0).
    /// lambda : double
    ///     Forgetting factor in (0, 1]; 1 == growing memory.
    /// delta : double
    ///     Initial P = delta * I (large for low input SNR).
    RlsFilter(std::size_t num_taps, double lambda = 0.99, double delta = 100.0);

    double update(double x, double d);
    [[nodiscard]] AdaptiveResult run(std::span<const double> x, std::span<const double> d);

    void reset() noexcept;
    [[nodiscard]] const std::vector<double>& weights() const noexcept { return w_; }

private:
    std::size_t n_;
    double lambda_;
    double delta_;
    std::vector<double> w_;  ///< tap weights (N)
    std::vector<double> x_;  ///< delay line, most-recent-first (N)
    std::vector<double> p_;  ///< inverse-correlation estimate (N*N, row-major)
    std::vector<double> pi_;  ///< scratch P*x (N)
    std::vector<double> k_;   ///< scratch gain (N)
};

/// Scalar linear Kalman filter for 1-D signal estimation / de-noising.
///
/// State-space model (all scalars):
///     x[k] = A x[k-1] + w,   w ~ N(0, Q)
///     z[k] = H x[k]   + v,   v ~ N(0, R)
/// Defaults A = H = 1 give the classic random-walk smoother.
class KalmanFilter1D {
public:
    struct Config {
        double process_noise = 1e-4;      ///< Q
        double measurement_noise = 1e-2;  ///< R
        double transition = 1.0;          ///< A
        double observation = 1.0;         ///< H
        double initial_estimate = 0.0;    ///< x0
        double initial_covariance = 1.0;  ///< P0
    };

    explicit KalmanFilter1D(Config cfg);

    /// Predict + correct with measurement ``z``; returns the posterior estimate.
    double update(double z);

    /// Filter a whole measurement sequence, returning one estimate per sample.
    [[nodiscard]] std::vector<double> run(std::span<const double> z);

    void reset() noexcept;
    [[nodiscard]] double estimate() const noexcept { return x_; }
    [[nodiscard]] double covariance() const noexcept { return p_; }

private:
    Config cfg_;
    double x_;  ///< current state estimate
    double p_;  ///< current error covariance
};

}  // namespace ssa::filters
