#include "ssa/features/parameter_extractor.hpp"

#include <cmath>

namespace ssa::features {

namespace {
/// Energy density at a cell (magnitude squared of the stored value).
inline double cell_energy(double v) { return v * v; }
}  // namespace

EnergyDistribution ParameterExtractor::energy_distribution(const TimeFrequencyMatrix& tf) const {
    EnergyDistribution d;
    d.energy_by_time.assign(tf.rows(), 0.0);
    d.energy_by_frequency.assign(tf.cols(), 0.0);
    for (std::size_t t = 0; t < tf.rows(); ++t) {
        for (std::size_t f = 0; f < tf.cols(); ++f) {
            const double e = cell_energy(tf.at(t, f));
            d.energy_by_time[t] += e;
            d.energy_by_frequency[f] += e;
            d.total_energy += e;
        }
    }
    return d;
}

double ParameterExtractor::total_energy(const TimeFrequencyMatrix& tf) const {
    double e = 0.0;
    for (double v : tf.values()) e += cell_energy(v);
    return e;
}

RidgeMap ParameterExtractor::ridge_map(const TimeFrequencyMatrix& tf,
                                       double local_max_rel_threshold) const {
    RidgeMap map;
    const auto& freq = tf.frequency_axis();
    const auto& time = tf.time_axis();

    double global_peak = 0.0;
    for (double v : tf.values()) global_peak = std::max(global_peak, std::abs(v));
    const double thr = global_peak * local_max_rel_threshold;

    map.global_ridge.reserve(tf.rows());
    for (std::size_t t = 0; t < tf.rows(); ++t) {
        std::size_t best_f = 0;
        double best_v = -1.0;
        for (std::size_t f = 0; f < tf.cols(); ++f) {
            const double v = std::abs(tf.at(t, f));
            if (v > best_v) {
                best_v = v;
                best_f = f;
            }
            // 2-D local maximum (>= all 4 neighbours) above threshold.
            if (v >= thr && t > 0 && t + 1 < tf.rows() && f > 0 && f + 1 < tf.cols() &&
                v >= std::abs(tf.at(t, f - 1)) && v >= std::abs(tf.at(t, f + 1)) &&
                v >= std::abs(tf.at(t - 1, f)) && v >= std::abs(tf.at(t + 1, f))) {
                map.local_maxima.push_back({time[t], freq[f], v});
            }
        }
        map.global_ridge.push_back({time[t], freq[best_f], best_v});
    }
    return map;
}

std::vector<double> ParameterExtractor::instantaneous_frequency(
    const TimeFrequencyMatrix& tf) const {
    // Ridge frequency per time bin is the instantaneous-frequency estimate.
    auto ridge = ridge_map(tf).global_ridge;
    std::vector<double> out(ridge.size());
    for (std::size_t i = 0; i < ridge.size(); ++i) out[i] = ridge[i].frequency_hz;
    return out;
}

std::vector<double> ParameterExtractor::spectral_centroid(const TimeFrequencyMatrix& tf) const {
    const auto& freq = tf.frequency_axis();
    std::vector<double> out(tf.rows(), 0.0);
    for (std::size_t t = 0; t < tf.rows(); ++t) {
        double num = 0.0, den = 0.0;
        for (std::size_t f = 0; f < tf.cols(); ++f) {
            const double e = cell_energy(tf.at(t, f));
            num += freq[f] * e;
            den += e;
        }
        out[t] = den > 0.0 ? num / den : 0.0;
    }
    return out;
}

std::vector<double> ParameterExtractor::bandwidth(const TimeFrequencyMatrix& tf) const {
    const auto& freq = tf.frequency_axis();
    const auto centroid = spectral_centroid(tf);
    std::vector<double> out(tf.rows(), 0.0);
    for (std::size_t t = 0; t < tf.rows(); ++t) {
        double num = 0.0, den = 0.0;
        for (std::size_t f = 0; f < tf.cols(); ++f) {
            const double e = cell_energy(tf.at(t, f));
            const double d = freq[f] - centroid[t];
            num += d * d * e;
            den += e;
        }
        out[t] = den > 0.0 ? std::sqrt(num / den) : 0.0;
    }
    return out;
}

double ParameterExtractor::time_frequency_entropy(const TimeFrequencyMatrix& tf) const {
    const double total = total_energy(tf);
    if (total <= 0.0) return 0.0;
    double h = 0.0;
    for (double v : tf.values()) {
        const double p = cell_energy(v) / total;
        if (p > 0.0) h -= p * std::log2(p);
    }
    return h;
}

double ParameterExtractor::time_frequency_sparsity(const TimeFrequencyMatrix& tf) const {
    // Gini-like sparsity proxy: 1 - (L1^2)/(N * L2^2).
    double l1 = 0.0, l2 = 0.0;
    const double n = static_cast<double>(tf.values().size());
    for (double v : tf.values()) {
        const double a = std::abs(v);
        l1 += a;
        l2 += a * a;
    }
    if (l2 <= 0.0 || n <= 0.0) return 0.0;
    return 1.0 - (l1 * l1) / (n * l2);
}

}  // namespace ssa::features
