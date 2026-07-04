#pragma once

#include <filesystem>
#include <string>

#include "ssa/core/time_frequency_matrix.hpp"
#include "ssa/features/parameter_extractor.hpp"

namespace ssa::io {

/// Result-export utilities (CSV / JSON / binary).
class Exporter {
public:
    /// Write a TF matrix as CSV: header row of frequencies, then time-prefixed rows.
    static void tf_to_csv(const core::TimeFrequencyMatrix& tf, const std::filesystem::path& path);

    /// Write a TF matrix as a compact binary blob (rows, cols, axes, values).
    static void tf_to_binary(const core::TimeFrequencyMatrix& tf,
                             const std::filesystem::path& path);

    /// Write energy distribution as CSV (two sections).
    static void energy_to_csv(const features::EnergyDistribution& e,
                              const std::filesystem::path& path);

    /// Write a JSON summary of features for one transform.
    static void features_to_json(const std::string& transform_name,
                                 const features::EnergyDistribution& energy,
                                 const features::RidgeMap& ridges, double entropy, double sparsity,
                                 const std::filesystem::path& path);
};

}  // namespace ssa::io
