#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "ssa/core/time_frequency_matrix.hpp"

namespace ssa::io {

/// Quantity displayed on the Y axis.
enum class YQuantity { Frequency, Period };

/// Unit selection for the frequency axis.
enum class FreqUnit { Auto, Hz, KHz, MHz };

/// Rendering options for time-frequency heatmaps and feature plots.
struct FigureOptions {
    bool log_scale = true;  ///< log-compress magnitudes for the colour map
    double gamma = 1.0;     ///< optional gamma correction after normalization

    YQuantity y_quantity = YQuantity::Frequency;  ///< frequency or period on Y
    bool y_log = false;                           ///< logarithmic Y axis
    FreqUnit freq_unit = FreqUnit::Auto;          ///< tick unit for frequency mode
    bool colorbar = true;                         ///< draw a per-panel colour bar
};

/// RGB colour triple.
struct Rgb {
    std::uint8_t r = 0, g = 0, b = 0;
};

/// A single labelled curve for a line panel (time on X, value on Y).
struct Curve {
    std::string label;
    std::vector<double> x;  ///< time (s)
    std::vector<double> y;  ///< value
    Rgb color;
};

/// Rendering style for a heatmap panel.
enum class HeatStyle {
    Filled,   ///< filled colour map (spectrogram)
    Contour,  ///< level lines coloured by magnitude (ridge / contour map)
};

/// One heatmap panel referencing a transform matrix (OX=time, OY=frequency).
struct HeatPanel {
    const core::TimeFrequencyMatrix* tf = nullptr;
    std::string title;
    HeatStyle style = HeatStyle::Filled;
};

/// One line-plot panel with one or more curves.
struct LinePanel {
    std::string title;
    std::string x_label = "TIME, S";
    std::string y_label = "VALUE";
    std::vector<Curve> curves;
    /// When true the Y values are frequencies (Hz) and obey the period/log/unit
    /// options; when false they are plotted verbatim (e.g. amplitude, energy).
    bool y_is_frequency = true;
    /// When true the X values are frequencies (Hz) and the X axis uses the
    /// frequency unit (Hz/kHz/MHz); when false X is plotted verbatim (time).
    bool x_is_frequency = false;
};

/// Render a grid of heatmap panels into a single PNG "block" figure.
void save_heatmap_block(const std::string& block_title, const std::vector<HeatPanel>& panels,
                        std::size_t cols, const std::filesystem::path& path,
                        const FigureOptions& opts = {});

/// Render a grid of line panels into a single PNG "block" figure.
void save_line_block(const std::string& block_title, const std::vector<LinePanel>& panels,
                     std::size_t cols, const std::filesystem::path& path,
                     const FigureOptions& opts = {});

/// Render a single labelled time-frequency heatmap (OX=time, OY=frequency).
void save_heatmap_png(const core::TimeFrequencyMatrix& tf, const std::filesystem::path& path,
                      const FigureOptions& opts = {});

/// Render a 1-D real signal as a labelled line plot (OX=time index, OY=amplitude).
void save_signal_png(std::span<const double> samples, const std::filesystem::path& path,
                     double sample_rate_hz = 0.0);

}  // namespace ssa::io
