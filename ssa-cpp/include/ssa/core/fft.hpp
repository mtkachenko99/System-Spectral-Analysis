#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace ssa::core {

/// Minimal, dependency-free FFT backend (iterative radix-2 Cooley-Tukey).
///
/// All routines operate on ``std::complex<double>``. Sizes that are not powers
/// of two are zero-padded to the next power of two by the convenience helpers.
class Fft {
public:
    /// Smallest power of two >= ``n`` (returns 1 for n == 0).
    [[nodiscard]] static std::size_t next_pow2(std::size_t n) noexcept;

    /// In-place forward FFT. ``data.size()`` must be a power of two.
    static void forward(std::vector<std::complex<double>>& data);

    /// In-place inverse FFT (normalized by 1/N). Size must be a power of two.
    static void inverse(std::vector<std::complex<double>>& data);

    /// Forward FFT of a zero-padded copy to ``fft_size`` (next pow2 if 0).
    [[nodiscard]] static std::vector<std::complex<double>> forward_padded(
        const std::vector<std::complex<double>>& in, std::size_t fft_size = 0);
};

}  // namespace ssa::core
