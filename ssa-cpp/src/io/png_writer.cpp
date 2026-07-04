#include "ssa/io/png_writer.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ssa::io {

namespace {

/// CRC-32 (ISO 3309) used by PNG chunks.
std::uint32_t crc32(const std::uint8_t* data, std::size_t len, std::uint32_t crc = 0xFFFFFFFFu) {
    static std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t n = 0; n < 256; ++n) {
            std::uint32_t c = n;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[n] = c;
        }
        return t;
    }();
    for (std::size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc;
}

/// Adler-32 checksum used by the zlib wrapper.
std::uint32_t adler32(const std::uint8_t* data, std::size_t len) {
    std::uint32_t a = 1, b = 0;
    for (std::size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

void put_u32(std::vector<std::uint8_t>& v, std::uint32_t x) {
    v.push_back(static_cast<std::uint8_t>(x >> 24));
    v.push_back(static_cast<std::uint8_t>(x >> 16));
    v.push_back(static_cast<std::uint8_t>(x >> 8));
    v.push_back(static_cast<std::uint8_t>(x));
}

void write_chunk(std::vector<std::uint8_t>& out, const char tag[4],
                 const std::vector<std::uint8_t>& data) {
    put_u32(out, static_cast<std::uint32_t>(data.size()));
    const std::size_t crc_start = out.size();
    out.insert(out.end(), tag, tag + 4);
    out.insert(out.end(), data.begin(), data.end());
    const std::uint32_t crc =
        crc32(out.data() + crc_start, out.size() - crc_start) ^ 0xFFFFFFFFu;
    put_u32(out, crc);
}

/// Wrap raw bytes in a zlib stream of stored (uncompressed) DEFLATE blocks.
std::vector<std::uint8_t> zlib_store(const std::vector<std::uint8_t>& raw) {
    std::vector<std::uint8_t> z;
    z.push_back(0x78);  // CMF
    z.push_back(0x01);  // FLG (no compression preset)
    std::size_t pos = 0;
    const std::size_t n = raw.size();
    while (pos < n || n == 0) {
        const std::size_t block = std::min<std::size_t>(65535, n - pos);
        const bool last = (pos + block >= n);
        z.push_back(last ? 0x01 : 0x00);
        const auto len = static_cast<std::uint16_t>(block);
        const std::uint16_t nlen = static_cast<std::uint16_t>(~len);
        z.push_back(static_cast<std::uint8_t>(len & 0xFF));
        z.push_back(static_cast<std::uint8_t>(len >> 8));
        z.push_back(static_cast<std::uint8_t>(nlen & 0xFF));
        z.push_back(static_cast<std::uint8_t>(nlen >> 8));
        z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + block);
        pos += block;
        if (last) break;
    }
    put_u32(z, adler32(raw.data(), raw.size()));
    return z;
}

}  // namespace

void PngWriter::write_rgb(const std::filesystem::path& path, std::size_t width, std::size_t height,
                          const std::vector<std::uint8_t>& rgb) {
    if (rgb.size() != width * height * 3) {
        throw std::invalid_argument("PngWriter: rgb buffer size != width*height*3");
    }
    // Add a leading filter byte (0 = None) to every scanline.
    std::vector<std::uint8_t> raw;
    raw.reserve(height * (1 + width * 3));
    for (std::size_t y = 0; y < height; ++y) {
        raw.push_back(0);
        const std::size_t row = y * width * 3;
        raw.insert(raw.end(), rgb.begin() + row, rgb.begin() + row + width * 3);
    }

    std::vector<std::uint8_t> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};

    std::vector<std::uint8_t> ihdr;
    put_u32(ihdr, static_cast<std::uint32_t>(width));
    put_u32(ihdr, static_cast<std::uint32_t>(height));
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // color type RGB
    ihdr.push_back(0);  // compression
    ihdr.push_back(0);  // filter
    ihdr.push_back(0);  // interlace
    write_chunk(out, "IHDR", ihdr);

    write_chunk(out, "IDAT", zlib_store(raw));
    write_chunk(out, "IEND", {});

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("PngWriter: cannot open " + path.string());
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

}  // namespace ssa::io
