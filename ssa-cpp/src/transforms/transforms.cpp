#include "ssa/transforms/transforms.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>

#include "ssa/core/fft.hpp"

namespace ssa::transforms {

using core::Fft;
using cd = std::complex<double>;

namespace {

constexpr double kPi = std::numbers::pi;

/// Number of STFT frames for a signal of length n given window and hop.
std::size_t frame_count(std::size_t n, std::size_t win, std::size_t hop) {
    if (n < win || hop == 0) return n >= win ? 1 : 0;
    return (n - win) / hop + 1;
}

/// One-sided STFT magnitude column for a single frame using a given window.
/// Writes |X[k]| for k = 0..fft/2 into ``out`` (size fft/2+1).
void stft_frame(const std::span<const cd> z, std::size_t start, const std::vector<double>& win,
                std::size_t fft_size, std::vector<double>& out) {
    std::vector<cd> buf(fft_size, cd{0.0, 0.0});
    const std::size_t w = win.size();
    for (std::size_t i = 0; i < w; ++i) {
        const std::size_t idx = start + i;
        if (idx < z.size()) buf[i] = z[idx] * win[i];
    }
    Fft::forward(buf);
    const std::size_t half = fft_size / 2;
    out.resize(half + 1);
    for (std::size_t k = 0; k <= half; ++k) out[k] = std::abs(buf[k]);
}

/// Build a one-sided frequency axis (0..fs/2) of length fft/2+1.
std::vector<double> onesided_freq_axis(std::size_t fft_size, double fs) {
    const std::size_t half = fft_size / 2;
    std::vector<double> f(half + 1);
    for (std::size_t k = 0; k <= half; ++k)
        f[k] = static_cast<double>(k) * fs / static_cast<double>(fft_size);
    return f;
}

// --------------------------------------------------------------------------
// Synchrosqueezing helpers
// --------------------------------------------------------------------------
/// One-sided complex STFT column for a frame (k = 0..fft/2).
void stft_frame_cx(std::span<const cd> z, std::size_t start, const std::vector<double>& win,
                   std::size_t fft_size, std::vector<cd>& out) {
    std::vector<cd> buf(fft_size, cd{0.0, 0.0});
    const std::size_t w = win.size();
    for (std::size_t i = 0; i < w; ++i) {
        const std::size_t idx = start + i;
        if (idx < z.size()) buf[i] = z[idx] * win[i];
    }
    Fft::forward(buf);
    const std::size_t half = fft_size / 2;
    out.resize(half + 1);
    for (std::size_t k = 0; k <= half; ++k) out[k] = buf[k];
}

/// Time derivative dg/dt of a window sampled at rate ``fs`` (central difference).
std::vector<double> derivative_window(const std::vector<double>& w, double fs) {
    const std::size_t n = w.size();
    std::vector<double> d(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double prev = i > 0 ? w[i - 1] : 0.0;
        const double next = i + 1 < n ? w[i + 1] : 0.0;
        d[i] = fs * (next - prev) / 2.0;
    }
    return d;
}

/// Reassign one STFT frame in frequency (Auger-Flandrin channelised IF estimate
/// omega_hat = omega_k - Im(S_{dg}/S_g)) and accumulate the complex coefficients
/// into ``out_row`` (uniform frequency grid of spacing ``df``).
void sst_reassign_frame(const std::vector<cd>& sg, const std::vector<cd>& sdg, double df,
                        double gate, std::vector<cd>& out_row) {
    const std::size_t cols = sg.size();
    for (std::size_t k = 0; k < cols; ++k) {
        const cd s = sg[k];
        if (std::abs(s) <= gate) continue;
        const double fk = static_cast<double>(k) * df;
        const double f_inst = fk - std::imag(sdg[k] / s) / (2.0 * kPi);
        const long l = std::lround(f_inst / df);
        if (l >= 0 && static_cast<std::size_t>(l) < cols) out_row[static_cast<std::size_t>(l)] += s;
    }
}

/// Index of the frequency in the ascending axis ``f`` closest to ``v``.
std::size_t nearest_freq_index(const std::vector<double>& f, double v) {
    auto it = std::lower_bound(f.begin(), f.end(), v);
    if (it == f.begin()) return 0;
    if (it == f.end()) return f.size() - 1;
    const std::size_t hi = static_cast<std::size_t>(it - f.begin());
    const std::size_t lo = hi - 1;
    return (v - f[lo] <= f[hi] - v) ? lo : hi;
}

}  // namespace

// ---------------------------------------------------------------------------
// Gabor
// ---------------------------------------------------------------------------
TimeFrequencyMatrix GaborTransform::compute(const AnalyticSignal& signal) const {
    const auto z = signal.samples();
    const double fs = signal.sampling().sample_rate_hz;
    const std::size_t fft = Fft::next_pow2(std::max(config_.fft_size, config_.window_size));
    const auto win = windows::make_window(config_.window, config_.window_size,
                                          config_.normalize_window_energy);
    const std::size_t frames = frame_count(z.size(), config_.window_size, config_.hop_size);
    if (frames == 0) throw std::invalid_argument("GaborTransform: signal shorter than window");

    const auto freq = onesided_freq_axis(fft, fs);
    const std::size_t cols = freq.size();
    std::vector<double> time(frames), values(frames * cols, 0.0);

    if (config_.synchrosqueeze) {
        const auto dwin = derivative_window(win, fs);
        const double df = fs / static_cast<double>(fft);
        std::vector<std::vector<cd>> sg(frames), sdg(frames);
        std::vector<cd> cg, cdg;
        double max_mag = 0.0;
        for (std::size_t fr = 0; fr < frames; ++fr) {
            const std::size_t start = fr * config_.hop_size;
            time[fr] = (static_cast<double>(start) + config_.window_size / 2.0) / fs;
            stft_frame_cx(z, start, win, fft, cg);
            stft_frame_cx(z, start, dwin, fft, cdg);
            for (const cd& v : cg) max_mag = std::max(max_mag, std::abs(v));
            sg[fr] = cg;
            sdg[fr] = cdg;
        }
        const double gate = config_.sst_threshold * max_mag;
        std::vector<cd> row(cols);
        for (std::size_t fr = 0; fr < frames; ++fr) {
            std::fill(row.begin(), row.end(), cd{0.0, 0.0});
            sst_reassign_frame(sg[fr], sdg[fr], df, gate, row);
            for (std::size_t k = 0; k < cols; ++k) values[fr * cols + k] = std::abs(row[k]);
        }
    } else {
        std::vector<double> col;
        for (std::size_t fr = 0; fr < frames; ++fr) {
            const std::size_t start = fr * config_.hop_size;
            time[fr] = (static_cast<double>(start) + config_.window_size / 2.0) / fs;
            stft_frame(z, start, win, fft, col);
            for (std::size_t k = 0; k < cols; ++k) values[fr * cols + k] = col[k];
        }
    }
    TimeFrequencyMatrix tf{std::move(time), freq, std::move(values), frames, cols};
    tf.name = "gabor";
    tf.metadata["window"] = windows::to_string(config_.window);
    tf.metadata["fft_size"] = std::to_string(fft);
    if (config_.synchrosqueeze) tf.metadata["synchrosqueezed"] = "true";
    return tf;
}

// ---------------------------------------------------------------------------
// Adaptive Fourier (Chernogor): per-frame window length chosen to maximize
// local spectral concentration (minimum Shannon entropy of the local spectrum).
// This realises the adaptive-resolution idea rather than a fixed-window STFT.
// ---------------------------------------------------------------------------
TimeFrequencyMatrix AdaptiveFourierTransform::compute(const AnalyticSignal& signal) const {
    const auto z = signal.samples();
    const double fs = signal.sampling().sample_rate_hz;
    const std::size_t fft = Fft::next_pow2(std::max(config_.fft_size, config_.max_window_size));
    const std::size_t hop = std::max<std::size_t>(1, config_.hop_size);
    const std::size_t frames = frame_count(z.size(), config_.max_window_size, hop);
    if (frames == 0) throw std::invalid_argument("AdaptiveFourierTransform: signal too short");

    const auto freq = onesided_freq_axis(fft, fs);
    const std::size_t cols = freq.size();
    const double df = fs / static_cast<double>(fft);
    std::vector<double> time(frames), values(frames * cols, 0.0);
    std::vector<cd> cg, cdg;

    // Shannon entropy of a spectrum's normalised energy (lower = concentrated).
    const auto entropy = [](const std::vector<cd>& s) {
        double total = 0.0;
        for (const cd& v : s) total += std::norm(v);
        if (total <= 0.0) return 0.0;
        double h = 0.0;
        for (const cd& v : s) {
            const double p = std::norm(v) / total;
            if (p > 0.0) h -= p * std::log(p);
        }
        return h;
    };

    std::vector<std::vector<cd>> best_sg, best_sdg;
    if (config_.synchrosqueeze) {
        best_sg.resize(frames);
        best_sdg.resize(frames);
    }
    double max_mag = 0.0;

    for (std::size_t fr = 0; fr < frames; ++fr) {
        const std::size_t center = fr * hop + config_.max_window_size / 2;
        time[fr] = static_cast<double>(center) / fs;
        double best_entropy = 1e300;
        std::vector<cd> best_cg, best_cdg;
        for (std::size_t w = config_.min_window_size; w <= config_.max_window_size;
             w += std::max<std::size_t>(1, config_.window_step)) {
            const std::size_t start = center >= w / 2 ? center - w / 2 : 0;
            if (start + w > z.size()) continue;
            const auto win = windows::make_window(WindowType::Hann, w, true);
            stft_frame_cx(z, start, win, fft, cg);
            const double e = entropy(cg);
            if (e < best_entropy) {
                best_entropy = e;
                best_cg = cg;
                if (config_.synchrosqueeze) {
                    stft_frame_cx(z, start, derivative_window(win, fs), fft, cdg);
                    best_cdg = cdg;
                }
            }
        }
        if (best_cg.empty()) continue;
        if (config_.synchrosqueeze) {
            for (const cd& v : best_cg) max_mag = std::max(max_mag, std::abs(v));
            best_sg[fr] = std::move(best_cg);
            best_sdg[fr] = std::move(best_cdg);
        } else {
            for (std::size_t k = 0; k < cols; ++k) values[fr * cols + k] = std::abs(best_cg[k]);
        }
    }

    if (config_.synchrosqueeze) {
        const double gate = config_.sst_threshold * max_mag;
        std::vector<cd> row(cols);
        for (std::size_t fr = 0; fr < frames; ++fr) {
            if (best_sg[fr].empty()) continue;
            std::fill(row.begin(), row.end(), cd{0.0, 0.0});
            sst_reassign_frame(best_sg[fr], best_sdg[fr], df, gate, row);
            for (std::size_t k = 0; k < cols; ++k) values[fr * cols + k] = std::abs(row[k]);
        }
    }

    TimeFrequencyMatrix tf{std::move(time), freq, std::move(values), frames, cols};
    tf.name = "adaptive_fourier";
    tf.metadata["method"] = "chernogor_min_entropy_window";
    tf.metadata["fft_size"] = std::to_string(fft);
    if (config_.synchrosqueeze) tf.metadata["synchrosqueezed"] = "true";
    return tf;
}

// ---------------------------------------------------------------------------
// Continuous Wavelet Transform (FFT-based convolution)
// ---------------------------------------------------------------------------
WaveletKind wavelet_from_string(const std::string& name) {
    std::string s;
    std::transform(name.begin(), name.end(), std::back_inserter(s),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "morlet") return WaveletKind::Morlet;
    if (s == "haar") return WaveletKind::Haar;
    if (s == "mexican_hat" || s == "mexicanhat" || s == "mexican-hat") return WaveletKind::MexicanHat;
    throw std::invalid_argument("Unknown wavelet: " + name);
}

std::string to_string(WaveletKind kind) {
    switch (kind) {
        case WaveletKind::Morlet: return "morlet";
        case WaveletKind::Haar: return "haar";
        case WaveletKind::MexicanHat: return "mexican_hat";
    }
    return "unknown";
}

namespace {

constexpr double kMorletW0 = 6.0;  // Morlet central (angular) frequency

/// Fourier transform of the mother wavelet evaluated at W = scale * omega.
/// Frequency-domain definitions (Torrence & Compo, 1998) give a numerically
/// well-behaved convolution and avoid time-domain truncation artefacts.
cd psihat(WaveletKind kind, double W) {
    switch (kind) {
        case WaveletKind::Morlet:  // analytic: only positive frequencies
            if (W <= 0.0) return cd{0.0, 0.0};
            return cd{std::pow(kPi, -0.25) * std::exp(-0.5 * (W - kMorletW0) * (W - kMorletW0)),
                      0.0};
        case WaveletKind::MexicanHat: {  // DOG, m = 2; 1/sqrt(Gamma(2.5)) = 0.867325
            constexpr double norm = 0.8673250705840776;
            return cd{norm * W * W * std::exp(-0.5 * W * W), 0.0};
        }
        case WaveletKind::Haar: {  // closed-form FT of the Haar mother wavelet
            if (std::abs(W) < 1e-12) return cd{0.0, 0.0};
            const double u = W / 4.0;
            const double mag = std::sin(u) * std::sin(u) / u;
            return cd{0.0, 1.0} * std::exp(cd{0.0, -W / 2.0}) * mag;
        }
    }
    return cd{0.0, 0.0};
}

/// Scale->frequency factor fc such that frequency = fc / scale (scale in s).
double wavelet_center_freq(WaveletKind kind) {
    switch (kind) {
        case WaveletKind::Morlet:
            return (kMorletW0 + std::sqrt(2.0 + kMorletW0 * kMorletW0)) / (4.0 * kPi);  // ~0.968
        case WaveletKind::MexicanHat: return std::sqrt(2.5) / (2.0 * kPi);              // ~0.252
        case WaveletKind::Haar: return 4.6627 / (2.0 * kPi);                            // ~0.742
    }
    return 1.0;
}

}  // namespace

TimeFrequencyMatrix WaveletTransform::compute(const AnalyticSignal& signal) const {
    const auto z = signal.samples();
    const std::size_t n = z.size();
    const double fs = signal.sampling().sample_rate_hz;
    const double dt = fs > 0.0 ? 1.0 / fs : 1.0;

    // Scales in seconds: geometric grid from ~2 samples to a quarter of the
    // record length. ``config_.scales`` (if given) is interpreted in seconds.
    std::vector<double> scales = config_.scales;
    if (scales.empty()) {
        const std::size_t num = 64;
        const double s0 = 2.0 * dt;
        const double s1 = std::max(s0 * 4.0, static_cast<double>(n) * dt / 4.0);
        for (std::size_t i = 0; i < num; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(num - 1);
            scales.push_back(s0 * std::pow(s1 / s0, t));
        }
    }
    // Descending scale -> ascending frequency along the columns.
    std::sort(scales.begin(), scales.end(), std::greater<>());

    const std::size_t nfft = Fft::next_pow2(n);
    std::vector<cd> xhat(nfft, cd{0.0, 0.0});
    for (std::size_t i = 0; i < n; ++i) xhat[i] = z[i];
    Fft::forward(xhat);

    // Angular frequency per FFT bin (rad/s), with negative branch for k > N/2.
    std::vector<double> omega(nfft);
    for (std::size_t k = 0; k < nfft; ++k) {
        const double kk = k <= nfft / 2 ? static_cast<double>(k)
                                        : static_cast<double>(k) - static_cast<double>(nfft);
        omega[k] = 2.0 * kPi * fs * kk / static_cast<double>(nfft);
    }

    const double fc = wavelet_center_freq(config_.wavelet);
    const std::size_t cols = scales.size();
    std::vector<double> freq(cols), time(n);
    for (std::size_t i = 0; i < n; ++i) time[i] = static_cast<double>(i) / fs;
    for (std::size_t s = 0; s < cols; ++s)
        freq[s] = config_.convert_scale_to_frequency ? fc / scales[s] : 1.0 / scales[s];

    std::vector<double> values(n * cols, 0.0);
    std::vector<cd> prod(nfft);
    // Complex CWT retained only when synchrosqueezing (row-major n x cols).
    std::vector<cd> cwt;
    if (config_.synchrosqueeze) cwt.assign(n * cols, cd{0.0, 0.0});

    for (std::size_t s = 0; s < cols; ++s) {
        const double a = scales[s];
        const double norm = config_.normalize_by_scale ? std::sqrt(2.0 * kPi * a / dt) : 1.0;
        for (std::size_t k = 0; k < nfft; ++k) {
            const cd daughter = norm * psihat(config_.wavelet, a * omega[k]);
            prod[k] = xhat[k] * std::conj(daughter);
        }
        Fft::inverse(prod);
        if (config_.synchrosqueeze)
            for (std::size_t i = 0; i < n; ++i) cwt[i * cols + s] = prod[i];
        else
            for (std::size_t i = 0; i < n; ++i) values[i * cols + s] = std::abs(prod[i]);
    }

    if (config_.synchrosqueeze) {
        double max_mag = 0.0;
        for (const cd& v : cwt) max_mag = std::max(max_mag, std::abs(v));
        const double gate = config_.sst_threshold * max_mag;
        // Reassign each (time, scale) to the instantaneous frequency obtained
        // from the time-derivative of the phase: f = Im(dW/db / W) / (2 pi).
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t ip = (i + 1 < n) ? i + 1 : i;
            const std::size_t im = (i > 0) ? i - 1 : i;
            const double span = static_cast<double>(ip - im) * dt;
            for (std::size_t s = 0; s < cols; ++s) {
                const cd w = cwt[i * cols + s];
                if (std::abs(w) <= gate || span <= 0.0) continue;
                const cd dw = (cwt[ip * cols + s] - cwt[im * cols + s]) / span;
                const double f_inst = std::imag(dw / w) / (2.0 * kPi);
                if (!(f_inst > 0.0)) continue;
                const std::size_t l = nearest_freq_index(freq, f_inst);
                values[i * cols + l] += std::abs(w);
            }
        }
    }

    TimeFrequencyMatrix tf{std::move(time), std::move(freq), std::move(values), n, cols};
    tf.name = name();
    tf.metadata["wavelet"] = to_string(config_.wavelet);
    tf.metadata["num_scales"] = std::to_string(cols);
    if (config_.synchrosqueeze) tf.metadata["synchrosqueezed"] = "true";
    return tf;
}

// ---------------------------------------------------------------------------
// Wigner-Ville distribution (analytic-signal pseudo-WVD)
// ---------------------------------------------------------------------------
namespace {

/// Compute output time indices, decimating to keep at most ``max_rows`` rows.
std::vector<std::size_t> decimated_times(std::size_t n, std::size_t max_rows) {
    const std::size_t step = std::max<std::size_t>(1, n / max_rows);
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < n; i += step) idx.push_back(i);
    return idx;
}

}  // namespace

TimeFrequencyMatrix WignerVilleTransform::compute(const AnalyticSignal& signal) const {
    const auto z = signal.samples();
    const std::size_t n = z.size();
    const double fs = signal.sampling().sample_rate_hz;
    const std::size_t Ntau = Fft::next_pow2(config_.fft_size);
    const std::size_t half = Ntau / 2;

    const auto rows_idx = decimated_times(n, 1024);
    const std::size_t rows = rows_idx.size();
    const std::size_t cols = half;  // 0..fs/2

    std::vector<double> time(rows), freq(cols), values(rows * cols, 0.0);
    for (std::size_t k = 0; k < cols; ++k)
        freq[k] = static_cast<double>(k) * fs / (2.0 * static_cast<double>(Ntau));

    std::vector<cd> kern(Ntau);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t nidx = rows_idx[r];
        time[r] = static_cast<double>(nidx) / fs;
        std::fill(kern.begin(), kern.end(), cd{0.0, 0.0});
        kern[0] = z[nidx] * std::conj(z[nidx]);
        for (std::size_t tau = 1; tau < half; ++tau) {
            const std::ptrdiff_t a = static_cast<std::ptrdiff_t>(nidx) + static_cast<std::ptrdiff_t>(tau);
            const std::ptrdiff_t b = static_cast<std::ptrdiff_t>(nidx) - static_cast<std::ptrdiff_t>(tau);
            cd v{0.0, 0.0};
            if (a >= 0 && static_cast<std::size_t>(a) < n && b >= 0 && static_cast<std::size_t>(b) < n)
                v = z[a] * std::conj(z[b]);
            kern[tau] = v;
            kern[Ntau - tau] = std::conj(v);
        }
        Fft::forward(kern);
        for (std::size_t k = 0; k < cols; ++k) values[r * cols + k] = kern[k].real();
    }
    TimeFrequencyMatrix tf{std::move(time), std::move(freq), std::move(values), rows, cols};
    tf.name = "wigner_ville";
    tf.metadata["fft_size"] = std::to_string(Ntau);
    return tf;
}

// ---------------------------------------------------------------------------
// Cohen-class kernels
// ---------------------------------------------------------------------------
double ChoiWilliamsKernel::value(double theta, double tau) const {
    const double s = sigma_ > 0.0 ? sigma_ : 1.0;
    return std::exp(-(theta * theta * tau * tau) / s);
}

double BornJordanKernel::value(double theta, double tau) const {
    const double x = theta * tau / 2.0;
    if (std::abs(x) < 1e-12) return 1.0;
    return std::sin(x) / x;  // sinc
}

// Generic Cohen-class via ambiguity domain:
//   K[n,tau]  -> A[theta,tau] (FFT over n) -> *Phi -> (IFFT over theta)
//   -> K'[n,tau] -> (FFT over tau) -> TFD[n,f].
TimeFrequencyMatrix CohenClassDistribution::compute(const AnalyticSignal& signal) const {
    const auto z = signal.samples();
    const std::size_t n = z.size();
    const double fs = signal.sampling().sample_rate_hz;
    const std::size_t Ntau = Fft::next_pow2(fft_size_);
    const std::size_t half = Ntau / 2;
    const std::size_t Nt = Fft::next_pow2(n);

    // 1) instantaneous autocorrelation K[n, tau] (tau index 0..Ntau-1, signed)
    // store column-major per tau for cheap FFT over n.
    std::vector<std::vector<cd>> K(Ntau, std::vector<cd>(Nt, cd{0.0, 0.0}));
    for (std::size_t m = 0; m < n; ++m) {
        for (std::size_t tau = 0; tau < half; ++tau) {
            const std::ptrdiff_t a = static_cast<std::ptrdiff_t>(m) + static_cast<std::ptrdiff_t>(tau);
            const std::ptrdiff_t b = static_cast<std::ptrdiff_t>(m) - static_cast<std::ptrdiff_t>(tau);
            if (a >= 0 && static_cast<std::size_t>(a) < n && b >= 0 &&
                static_cast<std::size_t>(b) < n) {
                const cd v = z[a] * std::conj(z[b]);
                K[tau][m] = v;
                if (tau != 0) K[Ntau - tau][m] = std::conj(v);
            }
        }
    }

    // 2) ambiguity A[theta, tau] = FFT_n K, 3) multiply kernel, 4) IFFT_theta.
    const double dtau = 1.0 / fs;  // lag spacing (s)
    for (std::size_t tau = 0; tau < Ntau; ++tau) {
        std::ptrdiff_t stau = static_cast<std::ptrdiff_t>(tau);
        if (stau > static_cast<std::ptrdiff_t>(half)) stau -= static_cast<std::ptrdiff_t>(Ntau);
        const double tau_s = static_cast<double>(stau) * dtau;
        Fft::forward(K[tau]);
        for (std::size_t th = 0; th < Nt; ++th) {
            std::ptrdiff_t sth = static_cast<std::ptrdiff_t>(th);
            if (sth > static_cast<std::ptrdiff_t>(Nt / 2)) sth -= static_cast<std::ptrdiff_t>(Nt);
            const double theta = 2.0 * kPi * static_cast<double>(sth) * fs / static_cast<double>(Nt);
            K[tau][th] *= kernel_->value(theta, tau_s);
        }
        Fft::inverse(K[tau]);
    }

    // 5) FFT over tau for each output time (decimated), take real part.
    const auto rows_idx = decimated_times(n, 1024);
    const std::size_t rows = rows_idx.size();
    const std::size_t cols = half;
    std::vector<double> time(rows), freq(cols), values(rows * cols, 0.0);
    for (std::size_t k = 0; k < cols; ++k)
        freq[k] = static_cast<double>(k) * fs / (2.0 * static_cast<double>(Ntau));

    std::vector<cd> line(Ntau);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t m = rows_idx[r];
        time[r] = static_cast<double>(m) / fs;
        for (std::size_t tau = 0; tau < Ntau; ++tau) line[tau] = K[tau][m];
        Fft::forward(line);
        for (std::size_t k = 0; k < cols; ++k) values[r * cols + k] = line[k].real();
    }
    TimeFrequencyMatrix tf{std::move(time), std::move(freq), std::move(values), rows, cols};
    tf.name = kernel_->name();
    tf.metadata["kernel"] = kernel_->name();
    tf.metadata["fft_size"] = std::to_string(Ntau);
    return tf;
}

TimeFrequencyMatrix ChoiWilliamsTransform::compute(const AnalyticSignal& signal) const {
    CohenClassDistribution dist{std::make_unique<ChoiWilliamsKernel>(config_.sigma),
                                config_.fft_size, config_.normalize_kernel};
    auto tf = dist.compute(signal);
    tf.metadata["sigma"] = std::to_string(config_.sigma);
    return tf;
}

TimeFrequencyMatrix BornJordanTransform::compute(const AnalyticSignal& signal) const {
    CohenClassDistribution dist{std::make_unique<BornJordanKernel>(), config_.fft_size,
                                config_.normalize_kernel};
    return dist.compute(signal);
}

}  // namespace ssa::transforms
