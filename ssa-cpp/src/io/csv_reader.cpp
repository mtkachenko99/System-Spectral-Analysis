#include "ssa/io/csv_reader.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "ssa/core/validation.hpp"

namespace ssa::io {

using core::RealSignal;
using core::SamplingInfo;

namespace {

std::vector<std::string> split(const std::string& line, char delim) {
    std::vector<std::string> out;
    std::string cell;
    std::istringstream ss(line);
    while (std::getline(ss, cell, delim)) out.push_back(cell);
    return out;
}

double parse_double(const std::string& s, const std::string& ctx) {
    try {
        return std::stod(s);
    } catch (const std::exception&) {
        throw std::runtime_error(ctx + ": malformed numeric value '" + s + "'");
    }
}

}  // namespace

RealSignal CsvSignalReader::read(const std::filesystem::path& path) const {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("CsvSignalReader: cannot open " + path.string());

    std::string line;
    std::size_t time_idx = 0, value_idx = 1;
    if (config_.has_header) {
        if (!std::getline(f, line)) throw std::runtime_error("CsvSignalReader: empty file");
        const auto cols = split(line, config_.delimiter);
        const auto find = [&](const std::string& name) -> std::optional<std::size_t> {
            auto it = std::find(cols.begin(), cols.end(), name);
            if (it == cols.end()) return std::nullopt;
            return static_cast<std::size_t>(std::distance(cols.begin(), it));
        };
        if (auto t = find(config_.time_column)) time_idx = *t;
        if (auto v = find(config_.value_column)) value_idx = *v;
    }

    std::vector<double> time, value;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        const auto cells = split(line, config_.delimiter);
        if (cells.size() <= std::max(time_idx, value_idx)) continue;
        time.push_back(parse_double(cells[time_idx], "CsvSignalReader[time]"));
        value.push_back(parse_double(cells[value_idx], "CsvSignalReader[value]"));
    }
    core::require_positive(value.size(), "CsvSignalReader");
    core::require_finite(value, "CsvSignalReader");

    double fs = config_.fallback_sample_rate_hz;
    if (config_.infer_sample_rate && time.size() >= 2) {
        const double dt = time[1] - time[0];
        if (dt > 0.0) fs = 1.0 / dt;
    }
    auto info = SamplingInfo::from_rate(fs, value.size(), time.empty() ? 0.0 : time.front());
    return RealSignal{std::move(time), std::move(value), info};
}

}  // namespace ssa::io
