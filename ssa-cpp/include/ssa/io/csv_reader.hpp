#pragma once

#include <filesystem>
#include <string>

#include "ssa/core/real_signal.hpp"

namespace ssa::io {

/// Configuration for the CSV real-signal reader.
struct CsvSignalReaderConfig {
    char delimiter = ',';
    bool has_header = true;
    std::string time_column = "time";
    std::string value_column = "value";
    bool infer_sample_rate = true;
    double fallback_sample_rate_hz = 1.0;  ///< used when inference is disabled/impossible
};

/// Reads a real-valued time series from a CSV file (time, value columns).
class CsvSignalReader {
public:
    explicit CsvSignalReader(CsvSignalReaderConfig config) : config_(std::move(config)) {}
    [[nodiscard]] core::RealSignal read(const std::filesystem::path& path) const;

private:
    CsvSignalReaderConfig config_;
};

}  // namespace ssa::io
