#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

#include "ssa/core/complex_signal.hpp"

namespace ssa::io {

/// Binary I/Q sample encodings.
enum class IqSampleFormat { U8, I8, I16, F32, F64 };

/// Parse an I/Q format string (e.g. "u8", "i16", "f32").
[[nodiscard]] IqSampleFormat iq_format_from_string(const std::string& name);

/// Configuration for the binary I/Q stream reader.
struct IqStreamReaderConfig {
    IqSampleFormat sample_format = IqSampleFormat::U8;
    double sample_rate_hz = 1.0;
    bool interleaved_iq = true;
    bool normalize = true;
    bool remove_dc = true;
    std::optional<std::size_t> limit_samples;
};

/// Converts a binary interleaved I/Q file into a ComplexSignal.
class IqStreamReader {
public:
    explicit IqStreamReader(IqStreamReaderConfig config) : config_(std::move(config)) {}
    [[nodiscard]] core::ComplexSignal read(const std::filesystem::path& path) const;

private:
    IqStreamReaderConfig config_;
};

}  // namespace ssa::io
