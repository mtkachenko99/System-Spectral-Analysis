#include "ssa/windows/windows.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ssa::windows {

namespace {
double pi() { return std::numbers::pi; }
}  // namespace

WindowType window_from_string(const std::string& name) {
    std::string s;
    s.reserve(name.size());
    std::transform(name.begin(), name.end(), std::back_inserter(s),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "rectangular" || s == "rect" || s == "boxcar") return WindowType::Rectangular;
    if (s == "hann" || s == "hanning") return WindowType::Hann;
    if (s == "hamming") return WindowType::Hamming;
    if (s == "blackman") return WindowType::Blackman;
    if (s == "gaussian" || s == "gauss") return WindowType::Gaussian;
    throw std::invalid_argument("Unknown window type: " + name);
}

std::string to_string(WindowType type) {
    switch (type) {
        case WindowType::Rectangular: return "rectangular";
        case WindowType::Hann: return "hann";
        case WindowType::Hamming: return "hamming";
        case WindowType::Blackman: return "blackman";
        case WindowType::Gaussian: return "gaussian";
    }
    return "unknown";
}

std::vector<double> make_window(WindowType type, std::size_t size, bool normalize_energy,
                                double gaussian_sigma) {
    if (size == 0) throw std::invalid_argument("make_window: size must be > 0");
    std::vector<double> w(size, 1.0);
    const double n1 = static_cast<double>(size - 1);
    for (std::size_t i = 0; i < size; ++i) {
        const double x = static_cast<double>(i);
        switch (type) {
            case WindowType::Rectangular:
                w[i] = 1.0;
                break;
            case WindowType::Hann:
                w[i] = 0.5 - 0.5 * std::cos(2.0 * pi() * x / n1);
                break;
            case WindowType::Hamming:
                w[i] = 0.54 - 0.46 * std::cos(2.0 * pi() * x / n1);
                break;
            case WindowType::Blackman:
                w[i] = 0.42 - 0.5 * std::cos(2.0 * pi() * x / n1) +
                       0.08 * std::cos(4.0 * pi() * x / n1);
                break;
            case WindowType::Gaussian: {
                const double t = (x - n1 / 2.0) / (gaussian_sigma * n1 / 2.0);
                w[i] = std::exp(-0.5 * t * t);
                break;
            }
        }
    }
    if (normalize_energy) {
        double e = 0.0;
        for (double v : w) e += v * v;
        if (e > 0.0) {
            const double scale = std::sqrt(static_cast<double>(size) / e);
            for (double& v : w) v *= scale;
        }
    }
    return w;
}

}  // namespace ssa::windows
