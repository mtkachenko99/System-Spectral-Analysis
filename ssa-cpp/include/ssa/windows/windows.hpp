#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace ssa::windows {

/// Supported analysis window types.
enum class WindowType { Rectangular, Hann, Hamming, Blackman, Gaussian };

/// Parse a window name (case-insensitive). Throws on unknown names.
[[nodiscard]] WindowType window_from_string(const std::string& name);

/// Human-readable window name.
[[nodiscard]] std::string to_string(WindowType type);

/// Generate a window of length ``size``.
///
/// Parameters
/// ----------
/// type : WindowType
///     Window family.
/// size : std::size_t
///     Number of taps.
/// normalize_energy : bool
///     When true the window is scaled so that sum(w^2) == size.
/// gaussian_sigma : double
///     Relative std-dev for the Gaussian window (ignored otherwise).
[[nodiscard]] std::vector<double> make_window(WindowType type, std::size_t size,
                                              bool normalize_energy = true,
                                              double gaussian_sigma = 0.4);

}  // namespace ssa::windows
