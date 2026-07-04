#include "ssa/io/figures.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "ssa/io/bitmap_font.hpp"
#include "ssa/io/png_writer.hpp"

namespace ssa::io {

namespace {

// ---------------------------------------------------------------------------
// Layout constants (pixels)
// ---------------------------------------------------------------------------
constexpr int kMarginLeft = 66;
constexpr int kMarginBottom = 46;
constexpr int kMarginTop = 26;
constexpr int kMarginRightPlain = 16;
constexpr int kDataW = 360;
constexpr int kDataH = 240;
constexpr int kTick = 4;

constexpr int kCbarGap = 12;
constexpr int kCbarW = 12;
constexpr int kCbarLabelW = 52;
constexpr int kMarginRightCbar = kCbarGap + kCbarW + kCbarLabelW;

constexpr int kContourLevels = 10;
constexpr int kContourMinLevel = 2;  // suppress noise-floor isolines

const Rgb kBg{255, 255, 255};
const Rgb kInk{30, 30, 30};
const Rgb kGrid{210, 210, 210};

Rgb viridis(double t) {
    t = std::clamp(t, 0.0, 1.0);
    static const std::array<std::array<double, 3>, 6> c = {{{0.267, 0.005, 0.329},
                                                            {0.283, 0.141, 0.458},
                                                            {0.254, 0.265, 0.530},
                                                            {0.207, 0.372, 0.553},
                                                            {0.164, 0.471, 0.558},
                                                            {0.993, 0.906, 0.144}}};
    const double x = t * static_cast<double>(c.size() - 1);
    const auto i = static_cast<std::size_t>(x);
    const std::size_t j = std::min(i + 1, c.size() - 1);
    const double f = x - static_cast<double>(i);
    Rgb out;
    out.r = static_cast<std::uint8_t>(std::clamp(c[i][0] + f * (c[j][0] - c[i][0]), 0.0, 1.0) * 255);
    out.g = static_cast<std::uint8_t>(std::clamp(c[i][1] + f * (c[j][1] - c[i][1]), 0.0, 1.0) * 255);
    out.b = static_cast<std::uint8_t>(std::clamp(c[i][2] + f * (c[j][2] - c[i][2]), 0.0, 1.0) * 255);
    return out;
}

std::string fmt_tick(double v) {
    if (std::abs(v) < 1e-12) return "0";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3g", v);
    return buf;
}

std::vector<double> nice_ticks(double lo, double hi, int count) {
    std::vector<double> ticks;
    const double range = hi - lo;
    if (!(range > 0.0) || count < 2) {
        ticks.push_back(lo);
        return ticks;
    }
    const double raw = range / (count - 1);
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double norm = raw / mag;
    const double step = (norm < 1.5 ? 1.0 : norm < 3.0 ? 2.0 : norm < 7.0 ? 5.0 : 10.0) * mag;
    const double start = std::ceil(lo / step) * step;
    for (double v = start; v <= hi + step * 1e-6; v += step) ticks.push_back(v);
    return ticks;
}

/// Frequency unit divisor + label suffix for a given peak frequency.
std::pair<double, std::string> freq_unit(double f_max, FreqUnit u) {
    if (u == FreqUnit::Auto)
        u = f_max >= 1e6 ? FreqUnit::MHz : f_max >= 1e3 ? FreqUnit::KHz : FreqUnit::Hz;
    switch (u) {
        case FreqUnit::MHz: return {1e6, "MHZ"};
        case FreqUnit::KHz: return {1e3, "KHZ"};
        default: return {1.0, "HZ"};
    }
}

// ---------------------------------------------------------------------------
// Y-axis specification (frequency or period, optional log, unit scaling)
// ---------------------------------------------------------------------------
struct YAxis {
    bool period = false;
    bool logscale = false;
    double q_lo = 0.0, q_hi = 1.0;
    double divisor = 1.0;
    std::string unit = "HZ";

    [[nodiscard]] double q_of_freq(double f) const {
        return period ? (f > 0.0 ? 1.0 / f : -1.0) : f;
    }
    [[nodiscard]] double coord(double q) const { return logscale ? std::log10(q) : q; }
    [[nodiscard]] double c_lo() const { return coord(q_lo > 0.0 || !logscale ? q_lo : q_hi); }
    [[nodiscard]] double c_hi() const { return coord(q_hi); }
    [[nodiscard]] std::string axis_label() const {
        return std::string(period ? "PERIOD, " : "FREQUENCY, ") + unit + (logscale ? " (LOG)" : "");
    }
    [[nodiscard]] std::string tick_text(double q) const { return fmt_tick(q / divisor); }
    [[nodiscard]] std::vector<double> tick_values() const {
        std::vector<double> out;
        if (logscale) {
            const int e0 = static_cast<int>(std::floor(std::log10(q_lo)));
            const int e1 = static_cast<int>(std::ceil(std::log10(q_hi)));
            for (int e = e0; e <= e1; ++e) {
                const double base = std::pow(10.0, e);
                for (double m : {1.0, 2.0, 5.0}) {
                    const double v = m * base;
                    if (v >= q_lo * (1 - 1e-9) && v <= q_hi * (1 + 1e-9)) out.push_back(v);
                }
            }
            if (out.empty()) out.push_back(q_hi);
        } else {
            out = nice_ticks(q_lo, q_hi, 6);
        }
        return out;
    }
};

YAxis build_yaxis(double f_min_pos, double f_max, const FigureOptions& o) {
    YAxis y;
    y.period = (o.y_quantity == YQuantity::Period);
    y.logscale = o.y_log;
    if (!(f_max > 0.0)) f_max = 1.0;
    if (!(f_min_pos > 0.0) || f_min_pos >= f_max) f_min_pos = f_max / 1000.0;

    if (y.period) {
        y.q_lo = 1.0 / f_max;
        y.q_hi = 1.0 / f_min_pos;
        const double ref = y.q_hi;
        if (ref >= 1.0) { y.unit = "S"; y.divisor = 1.0; }
        else if (ref >= 1e-3) { y.unit = "MS"; y.divisor = 1e-3; }
        else { y.unit = "US"; y.divisor = 1e-6; }
    } else {
        y.q_hi = f_max;
        y.q_lo = y.logscale ? f_min_pos : 0.0;
        std::tie(y.divisor, y.unit) = freq_unit(f_max, o.freq_unit);
    }
    return y;
}

// ---------------------------------------------------------------------------
// Generic axis view (already in plot-coordinate space) for the frame renderer.
// ---------------------------------------------------------------------------
struct AxisView {
    double lo = 0.0, hi = 1.0;
    std::string label;
    std::vector<std::pair<double, std::string>> ticks;  // (coordinate, text)
};

AxisView axis_from_yaxis(const YAxis& ya) {
    AxisView v;
    v.lo = ya.c_lo();
    v.hi = ya.c_hi();
    v.label = ya.axis_label();
    for (double q : ya.tick_values()) v.ticks.emplace_back(ya.coord(q), ya.tick_text(q));
    return v;
}

AxisView axis_linear(double lo, double hi, const std::string& label) {
    AxisView v;
    v.lo = lo;
    v.hi = hi;
    v.label = label;
    for (double t : nice_ticks(lo, hi, 6))
        if (t >= lo && t <= hi) v.ticks.emplace_back(t, fmt_tick(t));
    return v;
}

AxisView axis_freq_linear(double f_max, const FigureOptions& opts) {
    const auto [div, unit] = freq_unit(f_max, opts.freq_unit);
    AxisView v;
    v.lo = 0.0;
    v.hi = f_max > 0.0 ? f_max : 1.0;
    v.label = "FREQUENCY, " + unit;
    for (double t : nice_ticks(0.0, v.hi, 6))
        if (t >= 0.0 && t <= v.hi) v.ticks.emplace_back(t, fmt_tick(t / div));
    return v;
}

// ---------------------------------------------------------------------------
// Drawing canvas
// ---------------------------------------------------------------------------
struct Canvas {
    int w, h;
    std::vector<std::uint8_t> px;

    Canvas(int width, int height, Rgb fill)
        : w(width), h(height), px(static_cast<std::size_t>(w) * h * 3) {
        for (int i = 0; i < w * h; ++i) {
            px[static_cast<std::size_t>(i) * 3] = fill.r;
            px[static_cast<std::size_t>(i) * 3 + 1] = fill.g;
            px[static_cast<std::size_t>(i) * 3 + 2] = fill.b;
        }
    }
    void set(int x, int y, Rgb c) {
        if (x < 0 || y < 0 || x >= w || y >= h) return;
        const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 3;
        px[i] = c.r;
        px[i + 1] = c.g;
        px[i + 2] = c.b;
    }
    void fill_rect(int x0, int y0, int rw, int rh, Rgb c) {
        for (int y = y0; y < y0 + rh; ++y)
            for (int x = x0; x < x0 + rw; ++x) set(x, y, c);
    }
    void hline(int x0, int x1, int y, Rgb c) {
        if (x1 < x0) std::swap(x0, x1);
        for (int x = x0; x <= x1; ++x) set(x, y, c);
    }
    void vline(int x, int y0, int y1, Rgb c) {
        if (y1 < y0) std::swap(y0, y1);
        for (int y = y0; y <= y1; ++y) set(x, y, c);
    }
    void line(int x0, int y0, int x1, int y1, Rgb c) {
        int dx = std::abs(x1 - x0), dy = -std::abs(y1 - y0);
        int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1, err = dx + dy;
        while (true) {
            set(x0, y0, c);
            if (x0 == x1 && y0 == y1) break;
            const int e2 = 2 * err;
            if (e2 >= dy) { err += dy; x0 += sx; }
            if (e2 <= dx) { err += dx; y0 += sy; }
        }
    }
    void glyph(int x, int y, char ch, Rgb c, int scale) {
        const auto& g = font::glyph_for(ch);
        for (int r = 0; r < font::kGlyphH; ++r)
            for (int k = 0; k < font::kGlyphW; ++k)
                if (g[static_cast<std::size_t>(r)] & (1u << (font::kGlyphW - 1 - k)))
                    fill_rect(x + k * scale, y + r * scale, scale, scale, c);
    }
    void text(int x, int y, const std::string& s, Rgb c, int scale = 1) {
        for (char ch : s) {
            glyph(x, y, ch, c, scale);
            x += (font::kGlyphW + 1) * scale;
        }
    }
    void text_vertical(int x, int y_bottom, const std::string& s, Rgb c, int scale = 1) {
        int y = y_bottom;
        for (char ch : s) {
            const auto& g = font::glyph_for(ch);
            for (int r = 0; r < font::kGlyphH; ++r)
                for (int k = 0; k < font::kGlyphW; ++k)
                    if (g[static_cast<std::size_t>(r)] & (1u << (font::kGlyphW - 1 - k)))
                        fill_rect(x + r * scale, y - k * scale, scale, scale, c);
            y -= (font::kGlyphW + 1) * scale;
        }
    }
    static int text_width(const std::string& s, int scale = 1) {
        return static_cast<int>(s.size()) * (font::kGlyphW + 1) * scale;
    }
};

void draw_frame(Canvas& cv, int rx, int ry, const std::string& title, const AxisView& xv,
                const AxisView& yv) {
    const double xr = (xv.hi - xv.lo) != 0.0 ? (xv.hi - xv.lo) : 1.0;
    const double yr = (yv.hi - yv.lo) != 0.0 ? (yv.hi - yv.lo) : 1.0;

    for (const auto& [c, txt] : xv.ticks) {
        const int x = rx + static_cast<int>((c - xv.lo) / xr * kDataW);
        cv.vline(x, ry, ry + kDataH, kGrid);
    }
    for (const auto& [c, txt] : yv.ticks) {
        const int yy = ry + kDataH - static_cast<int>((c - yv.lo) / yr * kDataH);
        cv.hline(rx, rx + kDataW, yy, kGrid);
    }

    cv.hline(rx, rx + kDataW, ry, kInk);
    cv.hline(rx, rx + kDataW, ry + kDataH, kInk);
    cv.vline(rx, ry, ry + kDataH, kInk);
    cv.vline(rx + kDataW, ry, ry + kDataH, kInk);

    const int tw = Canvas::text_width(title, 1);
    cv.text(rx + (kDataW - tw) / 2, ry - kMarginTop + 6, title, kInk, 1);

    for (const auto& [c, txt] : xv.ticks) {
        const int x = rx + static_cast<int>((c - xv.lo) / xr * kDataW);
        cv.vline(x, ry + kDataH, ry + kDataH + kTick, kInk);
        cv.text(x - Canvas::text_width(txt, 1) / 2, ry + kDataH + kTick + 3, txt, kInk, 1);
    }
    for (const auto& [c, txt] : yv.ticks) {
        const int yy = ry + kDataH - static_cast<int>((c - yv.lo) / yr * kDataH);
        if (yy < ry - 1 || yy > ry + kDataH + 1) continue;
        cv.hline(rx - kTick, rx, yy, kInk);
        cv.text(rx - kTick - 3 - Canvas::text_width(txt, 1), yy - 3, txt, kInk, 1);
    }

    const int xlw = Canvas::text_width(xv.label, 1);
    cv.text(rx + (kDataW - xlw) / 2, ry + kDataH + kMarginBottom - 12, xv.label, kInk, 1);
    const int ylw = Canvas::text_width(yv.label, 1);
    cv.text_vertical(rx - kMarginLeft + 6, ry + (kDataH + ylw) / 2, yv.label, kInk, 1);
}

/// Render a heatmap (filled or contour); returns (vmin, vmax) of the displayed
/// magnitude for the colour bar.
std::pair<double, double> draw_heatmap(Canvas& cv, int rx, int ry,
                                       const core::TimeFrequencyMatrix& tf,
                                       const FigureOptions& opts, const YAxis& ya,
                                       HeatStyle style) {
    const std::size_t rows = tf.rows();
    const std::size_t cols = tf.cols();
    if (rows == 0 || cols == 0) return {0.0, 1.0};

    const auto& freq = tf.frequency_axis();
    std::vector<std::pair<double, std::size_t>> bins;
    bins.reserve(cols);
    for (std::size_t k = 0; k < cols; ++k) {
        const double q = ya.q_of_freq(freq[k]);
        if (q <= 0.0) continue;
        bins.emplace_back(ya.coord(q), k);
    }
    if (bins.empty())
        for (std::size_t k = 0; k < cols; ++k) bins.emplace_back(static_cast<double>(k), k);
    std::sort(bins.begin(), bins.end());

    const double c_lo = ya.c_lo(), c_hi = ya.c_hi();
    const double crange = (c_hi - c_lo) != 0.0 ? (c_hi - c_lo) : 1.0;
    const auto bin_at = [&](double c) -> std::size_t {
        auto it = std::lower_bound(bins.begin(), bins.end(), std::make_pair(c, std::size_t{0}));
        if (it == bins.begin()) return bins.front().second;
        if (it == bins.end()) return bins.back().second;
        const auto prev = std::prev(it);
        return (c - prev->first) <= (it->first - c) ? prev->second : it->second;
    };

    const auto mag = [&](double m) { return opts.log_scale ? std::log10(1.0 + m) : m; };
    std::vector<double> img(static_cast<std::size_t>(kDataW) * kDataH);
    std::vector<std::size_t> row_bin(static_cast<std::size_t>(kDataH));
    for (int yy = 0; yy < kDataH; ++yy) {
        const double c = c_hi - static_cast<double>(yy) / (kDataH - 1) * crange;
        row_bin[static_cast<std::size_t>(yy)] = bin_at(c);
    }
    double vmin = 1e300, vmax = -1e300;
    for (int yy = 0; yy < kDataH; ++yy) {
        const std::size_t fi = row_bin[static_cast<std::size_t>(yy)];
        for (int xx = 0; xx < kDataW; ++xx) {
            const double fx = static_cast<double>(xx) / (kDataW - 1);
            const auto ti = std::min(rows - 1, static_cast<std::size_t>(fx * (rows - 1) + 0.5));
            const double v = mag(std::abs(tf.at(ti, fi)));
            img[static_cast<std::size_t>(yy) * kDataW + xx] = v;
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
    }
    const double r = (vmax - vmin) > 1e-30 ? vmax - vmin : 1.0;

    if (style == HeatStyle::Filled) {
        for (int yy = 0; yy < kDataH; ++yy)
            for (int xx = 0; xx < kDataW; ++xx) {
                double t = (img[static_cast<std::size_t>(yy) * kDataW + xx] - vmin) / r;
                if (opts.gamma != 1.0) t = std::pow(t, opts.gamma);
                cv.set(rx + xx, ry + yy, viridis(t));
            }
        return {vmin, vmax};
    }

    // Contour: smooth the field (reduces noise-floor speckle), then draw level
    // lines coloured by magnitude on a white background.
    std::vector<double> fld = img;
    std::vector<double> tmp(fld.size());
    constexpr int kIdx = kDataW;
    for (int pass = 0; pass < 2; ++pass) {
        for (int yy = 0; yy < kDataH; ++yy)
            for (int xx = 0; xx < kDataW; ++xx) {
                double s = 0.0;
                int n = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = xx + dx, ny = yy + dy;
                        if (nx < 0 || ny < 0 || nx >= kDataW || ny >= kDataH) continue;
                        s += fld[static_cast<std::size_t>(ny) * kIdx + nx];
                        ++n;
                    }
                tmp[static_cast<std::size_t>(yy) * kIdx + xx] = s / n;
            }
        fld.swap(tmp);
    }
    const auto level = [&](int xx, int yy) {
        const double t = (fld[static_cast<std::size_t>(yy) * kIdx + xx] - vmin) / r;
        return std::min(kContourLevels - 1, static_cast<int>(t * kContourLevels));
    };

    cv.fill_rect(rx, ry, kDataW, kDataH, kBg);
    for (int yy = 0; yy < kDataH; ++yy)
        for (int xx = 0; xx < kDataW; ++xx) {
            const int lv = level(xx, yy);
            int hi_lv = lv;
            bool edge = false;
            if (xx + 1 < kDataW) {
                const int b = level(xx + 1, yy);
                if (b != lv) { edge = true; hi_lv = std::max(hi_lv, b); }
            }
            if (yy + 1 < kDataH) {
                const int b = level(xx, yy + 1);
                if (b != lv) { edge = true; hi_lv = std::max(hi_lv, b); }
            }
            if (edge && hi_lv >= kContourMinLevel)
                cv.set(rx + xx, ry + yy, viridis(static_cast<double>(hi_lv) / (kContourLevels - 1)));
        }
    return {vmin, vmax};
}

void draw_colorbar(Canvas& cv, int x, int ytop, int height, double vmin, double vmax,
                   bool log_scale) {
    for (int j = 0; j < height; ++j) {
        const double t = 1.0 - static_cast<double>(j) / (height - 1);
        cv.fill_rect(x, ytop + j, kCbarW, 1, viridis(t));
    }
    cv.hline(x, x + kCbarW, ytop, kInk);
    cv.hline(x, x + kCbarW, ytop + height, kInk);
    cv.vline(x, ytop, ytop + height, kInk);
    cv.vline(x + kCbarW, ytop, ytop + height, kInk);
    cv.text(x - 4, ytop - 14, "|TF|", kInk, 1);

    const double range = (vmax - vmin);
    for (int i = 0; i <= 4; ++i) {
        const double frac = static_cast<double>(i) / 4.0;
        const double c = vmin + frac * range;
        const double m = log_scale ? std::pow(10.0, c) - 1.0 : c;
        const int y = ytop + height - static_cast<int>(frac * height);
        cv.hline(x + kCbarW, x + kCbarW + kTick, y, kInk);
        cv.text(x + kCbarW + kTick + 2, y - 3, fmt_tick(m), kInk, 1);
    }
}

void draw_lines(Canvas& cv, int rx, int ry, const LinePanel& p, double x_lo, double x_hi,
                double c_lo, double c_hi, const std::function<double(double)>& coord_x,
                const std::function<double(double)>& coord_y) {
    const double xr = (x_hi - x_lo) != 0.0 ? (x_hi - x_lo) : 1.0;
    const double yr = (c_hi - c_lo) != 0.0 ? (c_hi - c_lo) : 1.0;
    const auto mapx = [&](double xc) { return rx + static_cast<int>((xc - x_lo) / xr * kDataW); };
    const auto mapy = [&](double yc) {
        return ry + kDataH - static_cast<int>((yc - c_lo) / yr * kDataH);
    };
    int legend_y = ry + 4;
    for (const auto& cu : p.curves) {
        bool have_prev = false;
        int px = 0, py = 0;
        for (std::size_t i = 0; i < cu.x.size() && i < cu.y.size(); ++i) {
            const double xc = coord_x(cu.x[i]);
            const double yc = coord_y(cu.y[i]);
            if (!std::isfinite(xc) || !std::isfinite(yc)) {
                have_prev = false;
                continue;
            }
            const int x = mapx(xc), yv = mapy(yc);
            if (have_prev) cv.line(px, py, x, yv, cu.color);
            px = x;
            py = yv;
            have_prev = true;
        }
        if (p.curves.size() > 1) {
            cv.fill_rect(rx + kDataW - 92, legend_y, 8, 8, cu.color);
            cv.text(rx + kDataW - 80, legend_y, cu.label, kInk, 1);
            legend_y += 12;
        }
    }
}

void write_canvas(const Canvas& cv, const std::filesystem::path& path) {
    PngWriter::write_rgb(path, static_cast<std::size_t>(cv.w), static_cast<std::size_t>(cv.h),
                         cv.px);
}

std::pair<int, int> grid_dims(std::size_t n, std::size_t cols) {
    const int c = static_cast<int>(std::max<std::size_t>(1, cols));
    const int r =
        static_cast<int>((n + static_cast<std::size_t>(c) - 1) / static_cast<std::size_t>(c));
    return {r, c};
}

std::pair<double, double> freq_range(const std::vector<double>& axis) {
    double f_min_pos = std::numeric_limits<double>::infinity(), f_max = 0.0;
    for (double f : axis) {
        f_max = std::max(f_max, f);
        if (f > 0.0) f_min_pos = std::min(f_min_pos, f);
    }
    if (!std::isfinite(f_min_pos)) f_min_pos = f_max > 0.0 ? f_max / 1000.0 : 1.0;
    return {f_min_pos, f_max};
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
void save_heatmap_block([[maybe_unused]] const std::string& block_title,
                        const std::vector<HeatPanel>& panels, std::size_t cols,
                        const std::filesystem::path& path, const FigureOptions& opts) {
    if (panels.empty()) return;
    const auto [rows, ncol] = grid_dims(panels.size(), cols);
    const int right = opts.colorbar ? kMarginRightCbar : kMarginRightPlain;
    const int cell_w = kMarginLeft + kDataW + right;
    const int cell_h = kMarginTop + kDataH + kMarginBottom;
    Canvas cv{ncol * cell_w, rows * cell_h, kBg};

    for (std::size_t i = 0; i < panels.size(); ++i) {
        const int gr = static_cast<int>(i) / ncol, gc = static_cast<int>(i) % ncol;
        const int rx = gc * cell_w + kMarginLeft;
        const int ry = gr * cell_h + kMarginTop;
        const auto& tf = *panels[i].tf;

        const auto [f_min_pos, f_max] = freq_range(tf.frequency_axis());
        const YAxis ya = build_yaxis(f_min_pos, f_max, opts);
        const double x_lo = tf.time_axis().empty() ? 0.0 : tf.time_axis().front();
        const double x_hi = tf.time_axis().empty() ? 1.0 : tf.time_axis().back();

        const auto [vmin, vmax] = draw_heatmap(cv, rx, ry, tf, opts, ya, panels[i].style);
        draw_frame(cv, rx, ry, panels[i].title, axis_linear(x_lo, x_hi, "TIME, S"),
                   axis_from_yaxis(ya));
        if (opts.colorbar)
            draw_colorbar(cv, rx + kDataW + kCbarGap, ry, kDataH, vmin, vmax, opts.log_scale);
    }
    write_canvas(cv, path);
}

void save_line_block([[maybe_unused]] const std::string& block_title,
                     const std::vector<LinePanel>& panels, std::size_t cols,
                     const std::filesystem::path& path, const FigureOptions& opts) {
    if (panels.empty()) return;
    const auto [rows, ncol] = grid_dims(panels.size(), cols);
    const int cell_w = kMarginLeft + kDataW + kMarginRightPlain;
    const int cell_h = kMarginTop + kDataH + kMarginBottom;
    Canvas cv{ncol * cell_w, rows * cell_h, kBg};

    for (std::size_t i = 0; i < panels.size(); ++i) {
        const int gr = static_cast<int>(i) / ncol, gc = static_cast<int>(i) % ncol;
        const int rx = gc * cell_w + kMarginLeft;
        const int ry = gr * cell_h + kMarginTop;
        const auto& p = panels[i];

        double x_min = 1e300, x_max = -1e300, x_min_pos = std::numeric_limits<double>::infinity();
        double f_min_pos = std::numeric_limits<double>::infinity(), f_max = 0.0, v_lo = 1e300,
               v_hi = -1e300;
        for (const auto& c : p.curves) {
            for (double v : c.x) {
                x_min = std::min(x_min, v);
                x_max = std::max(x_max, v);
                if (v > 0.0) x_min_pos = std::min(x_min_pos, v);
            }
            for (double v : c.y) {
                v_lo = std::min(v_lo, v);
                v_hi = std::max(v_hi, v);
                f_max = std::max(f_max, v);
                if (v > 0.0) f_min_pos = std::min(f_min_pos, v);
            }
        }
        if (x_max <= x_min) { x_min = 0.0; x_max = 1.0; }

        // X axis.
        AxisView xv;
        std::function<double(double)> coord_x = [](double v) { return v; };
        if (p.x_is_frequency) {
            xv = axis_freq_linear(x_max, opts);
        } else {
            xv = axis_linear(x_min, x_max, p.x_label);
        }
        const double xlo = xv.lo, xhi = xv.hi;

        // Y axis.
        AxisView yv;
        std::function<double(double)> coord_y;
        if (p.y_is_frequency) {
            if (!std::isfinite(f_min_pos)) f_min_pos = f_max > 0.0 ? f_max / 1000.0 : 1.0;
            const YAxis ya = build_yaxis(f_min_pos, f_max, opts);
            yv = axis_from_yaxis(ya);
            coord_y = [ya](double f) {
                const double q = ya.q_of_freq(f);
                return q > 0.0 ? ya.coord(q) : std::numeric_limits<double>::quiet_NaN();
            };
        } else {
            if (v_hi <= v_lo) { v_lo = 0.0; v_hi = 1.0; }
            const double lo = std::min(0.0, v_lo);
            const double pad = (v_hi - lo) * 0.05;
            yv = axis_linear(lo, v_hi + pad, p.y_label);
            coord_y = [](double v) { return v; };
        }
        (void)x_min_pos;

        draw_frame(cv, rx, ry, p.title, xv, yv);
        draw_lines(cv, rx, ry, p, xlo, xhi, yv.lo, yv.hi, coord_x, coord_y);
    }
    write_canvas(cv, path);
}

void save_heatmap_png(const core::TimeFrequencyMatrix& tf, const std::filesystem::path& path,
                      const FigureOptions& opts) {
    save_heatmap_block(tf.name, {HeatPanel{&tf, tf.name, HeatStyle::Filled}}, 1, path, opts);
}

void save_signal_png(std::span<const double> samples, const std::filesystem::path& path,
                     double sample_rate_hz) {
    if (samples.empty()) return;
    LinePanel p;
    p.title = "SIGNAL";
    p.x_label = "TIME, S";
    p.y_label = "AMPLITUDE";
    p.y_is_frequency = false;
    Curve c;
    c.label = "x(t)";
    c.color = Rgb{40, 110, 200};
    const double fs = sample_rate_hz > 0.0 ? sample_rate_hz : 1.0;
    c.x.reserve(samples.size());
    c.y.reserve(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        c.x.push_back(static_cast<double>(i) / fs);
        c.y.push_back(samples[i]);
    }
    p.curves.push_back(std::move(c));
    save_line_block("SIGNAL", {p}, 1, path);
}

}  // namespace ssa::io
