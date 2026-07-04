#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace ssa::io {

/// Minimal, dependency-free PNG encoder.
///
/// Uses stored (uncompressed) DEFLATE blocks so that no external compression
/// library is required; output is a fully valid 8-bit RGB PNG.
class PngWriter {
public:
    /// Write an 8-bit RGB image. ``rgb`` must contain ``width * height * 3`` bytes
    /// in row-major order (R, G, B per pixel).
    static void write_rgb(const std::filesystem::path& path, std::size_t width, std::size_t height,
                          const std::vector<std::uint8_t>& rgb);
};

}  // namespace ssa::io
