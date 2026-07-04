#include "ssa/core/fft.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ssa::core {

std::size_t Fft::next_pow2(std::size_t n) noexcept {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

namespace {

/// Bit-reversal permutation used by the iterative FFT.
void bit_reverse(std::vector<std::complex<double>>& a) noexcept {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
}

void transform(std::vector<std::complex<double>>& a, bool invert) {
    const std::size_t n = a.size();
    if (n == 0 || (n & (n - 1)) != 0) {
        throw std::invalid_argument("Fft: size must be a power of two");
    }
    bit_reverse(a);
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * std::numbers::pi / static_cast<double>(len) * (invert ? 1.0 : -1.0);
        const std::complex<double> wlen{std::cos(ang), std::sin(ang)};
        for (std::size_t i = 0; i < n; i += len) {
            std::complex<double> w{1.0, 0.0};
            for (std::size_t k = 0; k < len / 2; ++k) {
                const std::complex<double> u = a[i + k];
                const std::complex<double> v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (invert) {
        for (auto& x : a) x /= static_cast<double>(n);
    }
}

}  // namespace

void Fft::forward(std::vector<std::complex<double>>& data) { transform(data, false); }

void Fft::inverse(std::vector<std::complex<double>>& data) { transform(data, true); }

std::vector<std::complex<double>> Fft::forward_padded(
    const std::vector<std::complex<double>>& in, std::size_t fft_size) {
    const std::size_t n = fft_size == 0 ? next_pow2(in.size()) : next_pow2(fft_size);
    std::vector<std::complex<double>> buf(n, {0.0, 0.0});
    const std::size_t m = std::min(n, in.size());
    for (std::size_t i = 0; i < m; ++i) buf[i] = in[i];
    forward(buf);
    return buf;
}

}  // namespace ssa::core
