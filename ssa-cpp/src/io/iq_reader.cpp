#include "ssa/io/iq_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "ssa/core/validation.hpp"

namespace ssa::io {

using core::ComplexSignal;
using core::SamplingInfo;

IqSampleFormat iq_format_from_string(const std::string& name) {
    std::string s;
    std::transform(name.begin(), name.end(), std::back_inserter(s),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "u8") return IqSampleFormat::U8;
    if (s == "i8") return IqSampleFormat::I8;
    if (s == "i16") return IqSampleFormat::I16;
    if (s == "f32") return IqSampleFormat::F32;
    if (s == "f64") return IqSampleFormat::F64;
    throw std::invalid_argument("Unknown I/Q format: " + name);
}

namespace {

std::size_t bytes_per_component(IqSampleFormat f) {
    switch (f) {
        case IqSampleFormat::U8:
        case IqSampleFormat::I8: return 1;
        case IqSampleFormat::I16: return 2;
        case IqSampleFormat::F32: return 4;
        case IqSampleFormat::F64: return 8;
    }
    return 1;
}

double decode(const unsigned char* p, IqSampleFormat f) {
    switch (f) {
        case IqSampleFormat::U8: return (static_cast<double>(*p) - 127.5) / 127.5;
        case IqSampleFormat::I8: return static_cast<double>(static_cast<std::int8_t>(*p)) / 128.0;
        case IqSampleFormat::I16: {
            std::int16_t v;
            std::memcpy(&v, p, sizeof(v));
            return static_cast<double>(v) / 32768.0;
        }
        case IqSampleFormat::F32: {
            float v;
            std::memcpy(&v, p, sizeof(v));
            return static_cast<double>(v);
        }
        case IqSampleFormat::F64: {
            double v;
            std::memcpy(&v, p, sizeof(v));
            return v;
        }
    }
    return 0.0;
}

}  // namespace

ComplexSignal IqStreamReader::read(const std::filesystem::path& path) const {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("IqStreamReader: cannot open " + path.string());

    const std::size_t comp = bytes_per_component(config_.sample_format);
    const std::size_t frame = comp * 2;  // I + Q
    std::vector<unsigned char> raw((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
    std::size_t n = raw.size() / frame;
    if (config_.limit_samples) n = std::min(n, *config_.limit_samples);
    core::require_positive(n, "IqStreamReader");

    std::vector<std::complex<double>> samples(n);
    for (std::size_t i = 0; i < n; ++i) {
        const unsigned char* base = raw.data() + i * frame;
        const double a = decode(base, config_.sample_format);
        const double b = decode(base + comp, config_.sample_format);
        samples[i] = config_.interleaved_iq ? std::complex<double>{a, b}
                                            : std::complex<double>{b, a};
    }

    if (config_.remove_dc) {
        std::complex<double> mean{0.0, 0.0};
        for (const auto& v : samples) mean += v;
        mean /= static_cast<double>(n);
        for (auto& v : samples) v -= mean;
    }
    if (config_.normalize) {
        double peak = 0.0;
        for (const auto& v : samples) peak = std::max(peak, std::abs(v));
        if (peak > 0.0)
            for (auto& v : samples) v /= peak;
    }
    core::require_finite(samples, "IqStreamReader");

    std::vector<double> time(n);
    const double dt = config_.sample_rate_hz > 0.0 ? 1.0 / config_.sample_rate_hz : 1.0;
    for (std::size_t i = 0; i < n; ++i) time[i] = static_cast<double>(i) * dt;
    auto info = SamplingInfo::from_rate(config_.sample_rate_hz, n);
    return ComplexSignal{std::move(time), std::move(samples), info};
}

}  // namespace ssa::io
