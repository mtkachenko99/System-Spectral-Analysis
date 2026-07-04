#pragma once

#include <vector>

#include "ssa/core/time_frequency_matrix.hpp"

namespace ssa::features {

using core::TimeFrequencyMatrix;

/// Energy marginals and total energy of a time-frequency representation.
struct EnergyDistribution {
    std::vector<double> energy_by_time;
    std::vector<double> energy_by_frequency;
    double total_energy = 0.0;
};

/// A single point on a ridge / local maximum.
struct RidgePoint {
    double time_s = 0.0;
    double frequency_hz = 0.0;
    double amplitude = 0.0;
};

/// Global ridge trajectory plus detected local maxima.
struct RidgeMap {
    std::vector<RidgePoint> global_ridge;
    std::vector<RidgePoint> local_maxima;
};

/// Extracts physical parameters from a TimeFrequencyMatrix. All methods are
/// transform-agnostic: they operate purely on the dense matrix and its axes.
class ParameterExtractor {
public:
    [[nodiscard]] EnergyDistribution energy_distribution(const TimeFrequencyMatrix& tf) const;
    [[nodiscard]] RidgeMap ridge_map(const TimeFrequencyMatrix& tf,
                                     double local_max_rel_threshold = 0.5) const;
    [[nodiscard]] std::vector<double> instantaneous_frequency(const TimeFrequencyMatrix& tf) const;
    [[nodiscard]] std::vector<double> spectral_centroid(const TimeFrequencyMatrix& tf) const;
    [[nodiscard]] std::vector<double> bandwidth(const TimeFrequencyMatrix& tf) const;
    [[nodiscard]] double total_energy(const TimeFrequencyMatrix& tf) const;
    [[nodiscard]] double time_frequency_entropy(const TimeFrequencyMatrix& tf) const;
    [[nodiscard]] double time_frequency_sparsity(const TimeFrequencyMatrix& tf) const;
};

}  // namespace ssa::features
