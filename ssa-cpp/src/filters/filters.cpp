#include "ssa/filters/filters.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ssa::filters {

// ===========================================================================
// FIR
// ===========================================================================
FirFilter::FirFilter(std::vector<double> b) : b_(std::move(b)), state_(b_.size(), 0.0) {
    if (b_.empty()) throw std::invalid_argument("FirFilter: coefficient vector must be non-empty");
}

double FirFilter::process(double x) {
    const std::size_t n = b_.size();
    state_[pos_] = x;
    double y = 0.0;
    std::size_t idx = pos_;
    for (std::size_t k = 0; k < n; ++k) {
        y += b_[k] * state_[idx];
        idx = (idx == 0) ? n - 1 : idx - 1;
    }
    pos_ = (pos_ + 1) % n;
    return y;
}

std::vector<double> FirFilter::process(std::span<const double> x) {
    std::vector<double> y;
    y.reserve(x.size());
    for (double s : x) y.push_back(process(s));
    return y;
}

void FirFilter::reset() noexcept {
    std::fill(state_.begin(), state_.end(), 0.0);
    pos_ = 0;
}

// ===========================================================================
// IIR (transposed Direct-Form II)
// ===========================================================================
IirFilter::IirFilter(std::vector<double> b, std::vector<double> a) : b_(std::move(b)), a_(std::move(a)) {
    if (b_.empty()) throw std::invalid_argument("IirFilter: feed-forward vector must be non-empty");
    if (a_.empty()) a_ = {1.0};
    if (a_[0] == 0.0) throw std::invalid_argument("IirFilter: a[0] must be non-zero");

    const double a0 = a_[0];
    for (double& c : b_) c /= a0;
    for (double& c : a_) c /= a0;

    const std::size_t order = std::max(b_.size(), a_.size());
    b_.resize(order, 0.0);
    a_.resize(order, 0.0);
    z_.assign(order - 1, 0.0);
}

double IirFilter::process(double x) {
    const std::size_t order = b_.size();
    const double y = b_[0] * x + (z_.empty() ? 0.0 : z_[0]);
    for (std::size_t i = 0; i + 1 < order; ++i) {
        const double next = (i + 2 < order) ? z_[i + 1] : 0.0;
        z_[i] = b_[i + 1] * x - a_[i + 1] * y + next;
    }
    return y;
}

std::vector<double> IirFilter::process(std::span<const double> x) {
    std::vector<double> y;
    y.reserve(x.size());
    for (double s : x) y.push_back(process(s));
    return y;
}

void IirFilter::reset() noexcept { std::fill(z_.begin(), z_.end(), 0.0); }

// ===========================================================================
// Shared helpers for adaptive FIR filters
// ===========================================================================
namespace {

/// Shift a most-recent-first delay line and insert the new sample at front.
inline void push_front(std::vector<double>& line, double x) {
    for (std::size_t i = line.size(); i-- > 1;) line[i] = line[i - 1];
    line[0] = x;
}

/// Dot product of two equal-length vectors.
inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

}  // namespace

// ===========================================================================
// LMS / NLMS
// ===========================================================================
LmsFilter::LmsFilter(std::size_t num_taps, double mu, bool normalized, double eps)
    : w_(num_taps, 0.0), x_(num_taps, 0.0), mu_(mu), eps_(eps), normalized_(normalized) {
    if (num_taps == 0) throw std::invalid_argument("LmsFilter: num_taps must be > 0");
    if (mu <= 0.0) throw std::invalid_argument("LmsFilter: mu must be positive");
}

double LmsFilter::update(double x, double d) {
    push_front(x_, x);
    const double y = dot(w_, x_);
    const double e = d - y;
    double step = mu_;
    if (normalized_) step = mu_ / (eps_ + dot(x_, x_));
    const double ge = step * e;
    for (std::size_t i = 0; i < w_.size(); ++i) w_[i] += ge * x_[i];
    return y;
}

AdaptiveResult LmsFilter::run(std::span<const double> x, std::span<const double> d) {
    if (x.size() != d.size()) throw std::invalid_argument("LmsFilter::run: size mismatch");
    AdaptiveResult r;
    r.output.reserve(x.size());
    r.error.reserve(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double y = update(x[i], d[i]);
        r.output.push_back(y);
        r.error.push_back(d[i] - y);
    }
    r.weights = w_;
    return r;
}

void LmsFilter::reset() noexcept {
    std::fill(w_.begin(), w_.end(), 0.0);
    std::fill(x_.begin(), x_.end(), 0.0);
}

// ===========================================================================
// RLS
// ===========================================================================
RlsFilter::RlsFilter(std::size_t num_taps, double lambda, double delta)
    : n_(num_taps),
      lambda_(lambda),
      delta_(delta),
      w_(num_taps, 0.0),
      x_(num_taps, 0.0),
      p_(num_taps * num_taps, 0.0),
      pi_(num_taps, 0.0),
      k_(num_taps, 0.0) {
    if (num_taps == 0) throw std::invalid_argument("RlsFilter: num_taps must be > 0");
    if (lambda <= 0.0 || lambda > 1.0) throw std::invalid_argument("RlsFilter: lambda in (0,1]");
    if (delta <= 0.0) throw std::invalid_argument("RlsFilter: delta must be positive");
    for (std::size_t i = 0; i < n_; ++i) p_[i * n_ + i] = delta;
}

double RlsFilter::update(double x, double d) {
    push_front(x_, x);

    // pi = P * x
    for (std::size_t i = 0; i < n_; ++i) {
        double s = 0.0;
        const std::size_t row = i * n_;
        for (std::size_t j = 0; j < n_; ++j) s += p_[row + j] * x_[j];
        pi_[i] = s;
    }

    // gain k = pi / (lambda + x^T pi)
    const double denom = lambda_ + dot(x_, pi_);
    for (std::size_t i = 0; i < n_; ++i) k_[i] = pi_[i] / denom;

    // a-priori error and weight update
    const double y = dot(w_, x_);
    const double e = d - y;
    for (std::size_t i = 0; i < n_; ++i) w_[i] += k_[i] * e;

    // P = (P - k pi^T) / lambda   (uses the symmetric pi as k pi^T row scaling)
    const double inv_lambda = 1.0 / lambda_;
    for (std::size_t i = 0; i < n_; ++i) {
        const std::size_t row = i * n_;
        const double ki = k_[i];
        for (std::size_t j = 0; j < n_; ++j) p_[row + j] = (p_[row + j] - ki * pi_[j]) * inv_lambda;
    }
    return y;
}

AdaptiveResult RlsFilter::run(std::span<const double> x, std::span<const double> d) {
    if (x.size() != d.size()) throw std::invalid_argument("RlsFilter::run: size mismatch");
    AdaptiveResult r;
    r.output.reserve(x.size());
    r.error.reserve(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double y = update(x[i], d[i]);
        r.output.push_back(y);
        r.error.push_back(d[i] - y);
    }
    r.weights = w_;
    return r;
}

void RlsFilter::reset() noexcept {
    std::fill(w_.begin(), w_.end(), 0.0);
    std::fill(x_.begin(), x_.end(), 0.0);
    std::fill(p_.begin(), p_.end(), 0.0);
    for (std::size_t i = 0; i < n_; ++i) p_[i * n_ + i] = delta_;
}

// ===========================================================================
// Kalman (scalar)
// ===========================================================================
KalmanFilter1D::KalmanFilter1D(Config cfg)
    : cfg_(cfg), x_(cfg.initial_estimate), p_(cfg.initial_covariance) {
    if (cfg_.process_noise < 0.0 || cfg_.measurement_noise <= 0.0)
        throw std::invalid_argument("KalmanFilter1D: need Q >= 0 and R > 0");
}

double KalmanFilter1D::update(double z) {
    // Predict.
    const double x_pred = cfg_.transition * x_;
    const double p_pred = cfg_.transition * cfg_.transition * p_ + cfg_.process_noise;

    // Update (correct).
    const double h = cfg_.observation;
    const double s = h * h * p_pred + cfg_.measurement_noise;
    const double gain = p_pred * h / s;
    x_ = x_pred + gain * (z - h * x_pred);
    p_ = (1.0 - gain * h) * p_pred;
    return x_;
}

std::vector<double> KalmanFilter1D::run(std::span<const double> z) {
    std::vector<double> out;
    out.reserve(z.size());
    for (double m : z) out.push_back(update(m));
    return out;
}

void KalmanFilter1D::reset() noexcept {
    x_ = cfg_.initial_estimate;
    p_ = cfg_.initial_covariance;
}

}  // namespace ssa::filters
