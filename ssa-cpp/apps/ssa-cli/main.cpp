#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "cli_args.hpp"
#include "ssa/features/parameter_extractor.hpp"
#include "ssa/filters/filters.hpp"
#include "ssa/generation/generators.hpp"
#include "ssa/io/csv_reader.hpp"
#include "ssa/io/exporters.hpp"
#include "ssa/io/figures.hpp"
#include "ssa/io/iq_reader.hpp"
#include "ssa/pipeline/pipeline.hpp"
#include "ssa/preprocessing/preprocessing.hpp"
#include "ssa/transforms/transforms.hpp"
#include "ssa/util/json.hpp"

namespace fs = std::filesystem;
using namespace ssa;
using ssa::cli::CliArgs;

namespace {

constexpr char kUsage[] =
    "SSA-CPP : System Spectral Analysis Toolkit\n"
    "\n"
    "Usage: ssa-cli <command> [options]\n"
    "\n"
    "Commands:\n"
    "  generate    Generate a synthetic signal to CSV.\n"
    "  analyze     Run the full transform/feature pipeline on an input signal.\n"
    "  transform   Run a single transform and export its matrix.\n"
    "  filter      Apply a digital filter (FIR/IIR/LMS/RLS/Kalman) to a signal.\n"
    "  batch       Run an analysis described by a JSON config file.\n"
    "  demo        Run the reference demonstration scenario.\n"
    "  help        Show this message.\n"
    "\n"
    "generate options:\n"
    "  --type <sine|multitone|linear-chirp|quadratic-chirp|exp-chirp|gaussian|\n"
    "          morlet|haar|mexhat|kr-up|kr-fup|kr-window|white-noise|composite>\n"
    "  --f0 --f1 --freq --amp --duration --fs --center --sigma --width --scale --stddev\n"
    "  --out <file.csv>\n"
    "\n"
    "analyze options:\n"
    "  --input <path> --input-type <csv-real|iq> [--fs auto|<hz>]\n"
    "  [--iq-format <u8|i8|i16|f32|f64>] [--all | --transforms a,b,c]\n"
    "  [--normalize <none|peak|rms|zscore>] [--sst] [--no-figures] --out <dir>\n"
    "\n"
    "transform options:\n"
    "  --input <path> --input-type <csv-real|iq> --method <gabor|adaptive-fourier|\n"
    "          wavelet-morlet|wavelet-haar|wavelet-mexhat|wigner-ville|choi-williams|\n"
    "          born-jordan> [--fs <hz>] [--sst] [--no-figures] --out <file.csv>\n"
    "\n"
    "  --sst  Synchrosqueeze the STFT/adaptive-Fourier/wavelet transform (sharper\n"
    "         ridges via frequency reassignment). Ignored by other methods.\n"
    "\n"
    "filter options:\n"
    "  --input <file.csv> [--fs auto|<hz>] --type <fir|iir|lms|rls|kalman>\n"
    "  --out <file.csv> [--no-figures]\n"
    "    fir     : --b b0,b1,...                 (feed-forward coefficients)\n"
    "    iir     : --b b0,b1,... --a a0,a1,...   (a normalised by a0)\n"
    "    lms     : --taps N --mu <val> [--nlms] [--desired <file.csv>]\n"
    "    rls     : --taps N [--lambda 0.99] [--delta 100] [--desired <file.csv>]\n"
    "    kalman  : [--q 1e-4] [--r 1e-2] [--kalman-a 1] [--kalman-h 1]\n"
    "  (adaptive filters default the desired signal to the input if omitted)\n"
    "\n"
    "batch options:\n"
    "  --config <config.json> --out <dir>\n"
    "\n"
    "Figure options (analyze / transform / batch / demo):\n"
    "  --y-axis <frequency|period>   Y axis quantity (period = 1/frequency).\n"
    "  --y-scale <linear|log>        Linear or logarithmic Y axis.\n"
    "  --freq-unit <auto|hz|khz|mhz> Frequency tick unit (auto-selected by default).\n"
    "  --no-colorbar                 Disable the per-panel colour bar.\n"
    "\n"
    "Figures are always written as PNG heatmaps into a 'Figures' folder created\n"
    "inside the output directory specified on the command line.\n";

/// Create a directory (and parents) if missing; returns the path.
fs::path ensure_dir(const fs::path& dir) {
    if (!dir.empty() && !fs::exists(dir)) fs::create_directories(dir);
    return dir;
}

/// Resolve and create the Figures directory inside ``base_dir``.
fs::path figures_dir(const fs::path& base_dir) {
    const fs::path fig = base_dir / "Figures";
    ensure_dir(fig);
    return fig;
}

/// Build figure options from CLI flags (Y-axis quantity/scale, unit, colorbar).
io::FigureOptions parse_fig_options(const CliArgs& a) {
    io::FigureOptions o;
    const std::string yaxis = a.get("y-axis", "frequency");
    o.y_quantity = (yaxis == "period") ? io::YQuantity::Period : io::YQuantity::Frequency;
    o.y_log = (a.get("y-scale", "linear") == "log");
    const std::string unit = a.get("freq-unit", "auto");
    if (unit == "hz") o.freq_unit = io::FreqUnit::Hz;
    else if (unit == "khz") o.freq_unit = io::FreqUnit::KHz;
    else if (unit == "mhz") o.freq_unit = io::FreqUnit::MHz;
    else o.freq_unit = io::FreqUnit::Auto;
    o.colorbar = !a.flag("no-colorbar");
    return o;
}

// ---------------------------------------------------------------------------
// Signal loading
// ---------------------------------------------------------------------------
core::RealSignal write_csv(const core::RealSignal& sig, const fs::path& path) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot write " + path.string());
    f << "time,value\n";
    const auto t = sig.time();
    const auto s = sig.samples();
    for (std::size_t i = 0; i < sig.size(); ++i) f << t[i] << ',' << s[i] << '\n';
    return sig;
}

core::AnalyticSignal load_analytic(const CliArgs& args) {
    const std::string input = args.require("input");
    const std::string type = args.get("input-type", "csv-real");
    if (type == "csv-real") {
        io::CsvSignalReaderConfig cfg;
        const std::string fs_opt = args.get("fs", "auto");
        cfg.infer_sample_rate = (fs_opt == "auto");
        if (fs_opt != "auto") cfg.fallback_sample_rate_hz = std::stod(fs_opt);
        io::CsvSignalReader reader{cfg};
        auto real = reader.read(input);
        const std::string norm = args.get("normalize", "none");
        using preprocessing::NormalizationMode;
        NormalizationMode mode = NormalizationMode::None;
        if (norm == "peak") mode = NormalizationMode::Peak;
        else if (norm == "rms") mode = NormalizationMode::Rms;
        else if (norm == "zscore") mode = NormalizationMode::ZScore;
        real = preprocessing::Normalizer{mode}.apply(real);
        return preprocessing::AnalyticSignalBuilder::from_real(real);
    }
    if (type == "iq") {
        io::IqStreamReaderConfig cfg;
        cfg.sample_format = io::iq_format_from_string(args.get("iq-format", "u8"));
        cfg.sample_rate_hz = args.get_double("fs", 1.0);
        if (args.has("limit")) cfg.limit_samples = args.get_size("limit", 0);
        io::IqStreamReader reader{cfg};
        auto cx = reader.read(input);
        return preprocessing::AnalyticSignalBuilder::from_complex_iq(cx);
    }
    throw std::runtime_error("Unknown --input-type: " + type);
}

// ---------------------------------------------------------------------------
// generate
// ---------------------------------------------------------------------------
core::RealSignal build_signal(const CliArgs& a) {
    using generation::KravchenkoRvachevGenerator;
    using generation::SignalComposer;
    using generation::SignalGenerator;
    using generation::WaveletAtomGenerator;

    const std::string type = a.require("type");
    const double fs = a.get_double("fs", 2000.0);
    const double dur = a.get_double("duration", 2.0);
    const double amp = a.get_double("amp", 1.0);

    if (type == "sine") return SignalGenerator::sine(a.get_double("freq", 50.0), amp, dur, fs);
    if (type == "multitone")
        return SignalGenerator::multi_tone({50.0, 120.0, 300.0}, {1.0, 0.6, 0.3}, dur, fs);
    if (type == "linear-chirp")
        return SignalGenerator::linear_chirp(a.get_double("f0", 20.0), a.get_double("f1", 400.0),
                                             dur, fs);
    if (type == "quadratic-chirp")
        return SignalGenerator::quadratic_chirp(a.get_double("f0", 20.0), a.get_double("f1", 400.0),
                                                dur, fs);
    if (type == "exp-chirp")
        return SignalGenerator::exponential_chirp(a.get_double("f0", 20.0),
                                                  a.get_double("f1", 400.0), dur, fs);
    if (type == "gaussian")
        return SignalGenerator::gaussian_pulse(a.get_double("center", dur / 2.0),
                                               a.get_double("sigma", 0.05), dur, fs,
                                               a.get_double("freq", 0.0));
    if (type == "morlet")
        return WaveletAtomGenerator::morlet_atom(a.get_double("freq", 100.0),
                                                 a.get_double("center", dur / 2.0),
                                                 a.get_double("sigma", 0.1), dur, fs);
    if (type == "haar")
        return WaveletAtomGenerator::haar_atom(a.get_double("center", dur / 2.0),
                                               a.get_double("width", 0.1), dur, fs);
    if (type == "mexhat")
        return WaveletAtomGenerator::mexican_hat_atom(a.get_double("center", dur / 2.0),
                                                      a.get_double("scale", 0.05), dur, fs);
    if (type == "kr-up") return KravchenkoRvachevGenerator::up_function(dur, fs);
    if (type == "kr-fup") return KravchenkoRvachevGenerator::fup_function(dur, fs);
    if (type == "kr-window")
        return KravchenkoRvachevGenerator::atomic_window(a.get_double("center", dur / 2.0),
                                                         a.get_double("width", 0.5), dur, fs);
    if (type == "white-noise")
        return SignalGenerator::white_noise(a.get_double("stddev", 0.1), dur, fs);
    if (type == "composite") {
        // Reference composite from the SRAD demonstration scenario.
        SignalComposer c{dur, fs};
        c.add_signal(SignalGenerator::sine(50.0, 1.0, dur, fs), 1.0);
        c.add_signal(SignalGenerator::linear_chirp(100.0, 500.0, dur, fs), 0.8);
        c.add_signal(WaveletAtomGenerator::morlet_atom(250.0, dur * 0.3, 0.08, dur, fs), 0.7);
        c.add_signal(WaveletAtomGenerator::haar_atom(dur * 0.7, 0.05, dur, fs), 0.5);
        c.add_signal(KravchenkoRvachevGenerator::atomic_window(dur * 0.5, 0.2, dur, fs), 0.4);
        c.add_noise(0.05);
        return c.build();
    }
    throw std::runtime_error("Unknown --type: " + type);
}

int cmd_generate(const CliArgs& a) {
    auto sig = build_signal(a);
    const fs::path out = a.require("out");
    if (out.has_parent_path()) ensure_dir(out.parent_path());
    write_csv(sig, out);
    if (!a.flag("no-figures")) {
        const fs::path fig = figures_dir(out.has_parent_path() ? out.parent_path() : fs::path("."));
        io::save_signal_png(sig.samples(), fig / (out.stem().string() + "_signal.png"),
                            sig.sampling().sample_rate_hz);
        std::cout << "Figure: " << (fig / (out.stem().string() + "_signal.png")).string() << '\n';
    }
    std::cout << "Generated " << sig.size() << " samples -> " << out.string() << '\n';
    return 0;
}

// ---------------------------------------------------------------------------
// export helpers
// ---------------------------------------------------------------------------
// Transforms grouped into the two display blocks.
const std::vector<std::string> kBlock1 = {"gabor", "adaptive_fourier", "wavelet_morlet"};
const std::vector<std::string> kBlock2 = {"wigner_ville", "choi_williams", "born_jordan"};

/// Filled spectrogram panels for the transforms of one block that are present.
std::vector<io::HeatPanel> heat_panels(const pipeline::AnalysisResult& res,
                                       const std::vector<std::string>& names) {
    std::vector<io::HeatPanel> panels;
    for (const auto& n : names)
        if (auto it = res.transforms.find(n); it != res.transforms.end())
            panels.push_back(io::HeatPanel{&it->second, n, io::HeatStyle::Filled});
    return panels;
}

/// Contour (level-line) ridge maps for the transforms of one block.
std::vector<io::HeatPanel> contour_panels(const pipeline::AnalysisResult& res,
                                          const std::vector<std::string>& names) {
    std::vector<io::HeatPanel> panels;
    for (const auto& n : names)
        if (auto it = res.transforms.find(n); it != res.transforms.end())
            panels.push_back(io::HeatPanel{&it->second, n + " CONTOUR", io::HeatStyle::Contour});
    return panels;
}

/// Energy-vs-frequency line panels (OX=frequency, OY=energy) for one block.
std::vector<io::LinePanel> energy_panels(const pipeline::AnalysisResult& res,
                                         const std::vector<std::string>& names) {
    std::vector<io::LinePanel> panels;
    for (const auto& n : names) {
        auto it = res.transforms.find(n);
        if (it == res.transforms.end()) continue;
        const auto& tf = it->second;
        const auto& e = res.energy.at(n).energy_by_frequency;
        io::LinePanel p;
        p.title = n + " ENERGY";
        p.x_label = "FREQUENCY, HZ";
        p.y_label = "ENERGY";
        p.x_is_frequency = true;
        p.y_is_frequency = false;
        io::Curve c;
        c.label = "E(f)";
        c.color = io::Rgb{40, 110, 200};
        const auto& f = tf.frequency_axis();
        const std::size_t m = std::min(f.size(), e.size());
        c.x.assign(f.begin(), f.begin() + static_cast<std::ptrdiff_t>(m));
        c.y.assign(e.begin(), e.begin() + static_cast<std::ptrdiff_t>(m));
        p.curves.push_back(std::move(c));
        panels.push_back(std::move(p));
    }
    return panels;
}

/// Per-frequency standard deviation of the time-varying energy |TF|^2.
std::vector<io::LinePanel> energy_std_panels(const pipeline::AnalysisResult& res,
                                             const std::vector<std::string>& names) {
    std::vector<io::LinePanel> panels;
    for (const auto& n : names) {
        auto it = res.transforms.find(n);
        if (it == res.transforms.end()) continue;
        const auto& tf = it->second;
        const std::size_t rows = tf.rows(), cols = tf.cols();
        const auto& f = tf.frequency_axis();
        std::vector<double> sd(cols, 0.0);
        if (rows > 0) {
            const double inv = 1.0 / static_cast<double>(rows);
            for (std::size_t c = 0; c < cols; ++c) {
                double s = 0.0, s2 = 0.0;
                for (std::size_t t = 0; t < rows; ++t) {
                    const double v = tf.at(t, c);
                    const double e = v * v;  // instantaneous energy density
                    s += e;
                    s2 += e * e;
                }
                const double mean = s * inv;
                sd[c] = std::sqrt(std::max(0.0, s2 * inv - mean * mean));
            }
        }
        io::LinePanel p;
        p.title = n + " ENERGY STD";
        p.x_label = "FREQUENCY, HZ";
        p.y_label = "ENERGY STD";
        p.x_is_frequency = true;
        p.y_is_frequency = false;
        io::Curve c;
        c.label = "std E(f)";
        c.color = io::Rgb{200, 80, 40};
        const std::size_t m = std::min(f.size(), sd.size());
        c.x.assign(f.begin(), f.begin() + static_cast<std::ptrdiff_t>(m));
        c.y.assign(sd.begin(), sd.begin() + static_cast<std::ptrdiff_t>(m));
        p.curves.push_back(std::move(c));
        panels.push_back(std::move(p));
    }
    return panels;
}

void export_result(const pipeline::AnalysisResult& res, const fs::path& out_dir, bool figures,
                   const io::FigureOptions& opts = {}) {
    ensure_dir(out_dir);
    const fs::path fig = figures ? figures_dir(out_dir) : fs::path{};

    std::ostringstream report;
    report << "# SSA-CPP Analysis Report\n\n";
    report << "| Transform | Total energy | TF entropy | Sparsity | Local maxima |\n";
    report << "|---|---|---|---|---|\n";

    for (const auto& [name, tf] : res.transforms) {
        io::Exporter::tf_to_csv(tf, out_dir / (name + ".csv"));
        io::Exporter::tf_to_binary(tf, out_dir / (name + ".bin"));
        io::Exporter::energy_to_csv(res.energy.at(name), out_dir / (name + "_energy.csv"));
        io::Exporter::features_to_json(name, res.energy.at(name), res.ridges.at(name),
                                       res.entropy.at(name), res.sparsity.at(name),
                                       out_dir / (name + "_features.json"));
        report << "| " << name << " | " << res.energy.at(name).total_energy << " | "
               << res.entropy.at(name) << " | " << res.sparsity.at(name) << " | "
               << res.ridges.at(name).local_maxima.size() << " |\n";
    }
    std::ofstream(out_dir / "report.md") << report.str();

    if (figures) {
        const auto b1 = heat_panels(res, kBlock1);
        const auto b2 = heat_panels(res, kBlock2);
        if (!b1.empty())
            io::save_heatmap_block("", b1, 1, fig / "block1_transforms.png", opts);
        if (!b2.empty())
            io::save_heatmap_block("", b2, 1, fig / "block2_transforms.png", opts);
        const auto f1 = contour_panels(res, kBlock1);
        const auto f2 = contour_panels(res, kBlock2);
        if (!f1.empty())
            io::save_heatmap_block("", f1, 1, fig / "block3_features.png", opts);
        if (!f2.empty())
            io::save_heatmap_block("", f2, 1, fig / "block4_features.png", opts);
        const auto e1 = energy_panels(res, kBlock1);
        const auto e2 = energy_panels(res, kBlock2);
        if (!e1.empty())
            io::save_line_block("", e1, 1, fig / "block5_energy.png", opts);
        if (!e2.empty())
            io::save_line_block("", e2, 1, fig / "block6_energy.png", opts);
        const auto s1 = energy_std_panels(res, kBlock1);
        const auto s2 = energy_std_panels(res, kBlock2);
        if (!s1.empty())
            io::save_line_block("", s1, 1, fig / "block7_energy_std.png", opts);
        if (!s2.empty())
            io::save_line_block("", s2, 1, fig / "block8_energy_std.png", opts);
    }

    std::cout << "Wrote results for " << res.transforms.size() << " transforms -> "
              << out_dir.string() << '\n';
    if (figures) std::cout << "Figures (blocks) -> " << fig.string() << '\n';
}

pipeline::AnalysisConfig config_from_transform_list(const std::string& list) {
    pipeline::AnalysisConfig cfg;
    cfg.compute_gabor = cfg.compute_adaptive_fourier = cfg.compute_wavelet_morlet =
        cfg.compute_wavelet_haar = cfg.compute_wavelet_mexican_hat = cfg.compute_wigner_ville =
            cfg.compute_choi_williams = cfg.compute_born_jordan = false;
    std::stringstream ss(list);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item == "gabor") cfg.compute_gabor = true;
        else if (item == "adaptive-fourier") cfg.compute_adaptive_fourier = true;
        else if (item == "wavelet-morlet") cfg.compute_wavelet_morlet = true;
        else if (item == "wavelet-haar") cfg.compute_wavelet_haar = true;
        else if (item == "wavelet-mexhat") cfg.compute_wavelet_mexican_hat = true;
        else if (item == "wigner-ville") cfg.compute_wigner_ville = true;
        else if (item == "choi-williams") cfg.compute_choi_williams = true;
        else if (item == "born-jordan") cfg.compute_born_jordan = true;
    }
    return cfg;
}

int cmd_analyze(const CliArgs& a) {
    auto signal = load_analytic(a);
    pipeline::AnalysisConfig cfg;
    if (a.has("transforms") && !a.flag("all"))
        cfg = config_from_transform_list(a.get("transforms"));
    cfg.synchrosqueeze = a.flag("sst");
    pipeline::AnalysisPipeline pipe{cfg};
    auto res = pipe.run(signal);
    export_result(res, a.require("out"), !a.flag("no-figures"), parse_fig_options(a));
    return 0;
}

// ---------------------------------------------------------------------------
// single transform
// ---------------------------------------------------------------------------
std::unique_ptr<transforms::ITimeFrequencyTransform> make_transform(const std::string& method,
                                                                    bool sst = false) {
    using namespace transforms;
    if (method == "gabor") {
        GaborConfig c;
        c.synchrosqueeze = sst;
        return std::make_unique<GaborTransform>(c);
    }
    if (method == "adaptive-fourier") {
        AdaptiveFourierConfig c;
        c.synchrosqueeze = sst;
        return std::make_unique<AdaptiveFourierTransform>(c);
    }
    if (method == "wavelet-morlet")
        return std::make_unique<WaveletTransform>(
            WaveletTransformConfig{WaveletKind::Morlet, {}, true, true, sst});
    if (method == "wavelet-haar")
        return std::make_unique<WaveletTransform>(
            WaveletTransformConfig{WaveletKind::Haar, {}, true, true, sst});
    if (method == "wavelet-mexhat")
        return std::make_unique<WaveletTransform>(
            WaveletTransformConfig{WaveletKind::MexicanHat, {}, true, true, sst});
    if (method == "wigner-ville")
        return std::make_unique<WignerVilleTransform>(WignerVilleConfig{});
    if (method == "choi-williams")
        return std::make_unique<ChoiWilliamsTransform>(ChoiWilliamsConfig{});
    if (method == "born-jordan") return std::make_unique<BornJordanTransform>(BornJordanConfig{});
    throw std::runtime_error("Unknown --method: " + method);
}

int cmd_transform(const CliArgs& a) {
    auto signal = load_analytic(a);
    auto tr = make_transform(a.require("method"), a.flag("sst"));
    auto tf = tr->compute(signal);
    const fs::path out = a.require("out");
    if (out.has_parent_path()) ensure_dir(out.parent_path());
    io::Exporter::tf_to_csv(tf, out);
    if (!a.flag("no-figures")) {
        const fs::path base = out.has_parent_path() ? out.parent_path() : fs::path(".");
        const fs::path fig = figures_dir(base);
        io::save_heatmap_png(tf, fig / (tf.name + ".png"), parse_fig_options(a));
        std::cout << "Figure: " << (fig / (tf.name + ".png")).string() << '\n';
    }
    std::cout << "Transform '" << tf.name << "' (" << tf.rows() << "x" << tf.cols() << ") -> "
              << out.string() << '\n';
    return 0;
}

// ---------------------------------------------------------------------------
// filter (FIR / IIR / LMS / RLS / Kalman)
// ---------------------------------------------------------------------------
/// Parse a comma-separated list of doubles ("0.5,0.5,-0.1").
std::vector<double> parse_doubles(const std::string& csv) {
    std::vector<double> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        // Trim surrounding whitespace.
        const auto b = tok.find_first_not_of(" \t");
        const auto e = tok.find_last_not_of(" \t");
        if (b == std::string::npos) continue;
        out.push_back(std::stod(tok.substr(b, e - b + 1)));
    }
    if (out.empty()) throw std::runtime_error("Empty coefficient list");
    return out;
}

/// Read the value column of a CSV signal (sample rate inferred when possible).
core::RealSignal read_real_csv(const std::string& path, const std::string& fs_opt) {
    io::CsvSignalReaderConfig cfg;
    cfg.infer_sample_rate = (fs_opt == "auto");
    if (fs_opt != "auto") cfg.fallback_sample_rate_hz = std::stod(fs_opt);
    return io::CsvSignalReader{cfg}.read(path);
}

void write_filter_csv(const fs::path& path, double fs, std::span<const double> input,
                      std::span<const double> output, const std::string& out_label,
                      std::span<const double> extra = {}, const std::string& extra_label = "") {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot write " + path.string());
    f << "time,input," << out_label;
    if (!extra.empty()) f << ',' << extra_label;
    f << '\n';
    const double dt = fs > 0.0 ? 1.0 / fs : 1.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        f << static_cast<double>(i) * dt << ',' << input[i] << ',' << output[i];
        if (!extra.empty()) f << ',' << extra[i];
        f << '\n';
    }
}

int cmd_filter(const CliArgs& a) {
    const std::string type = a.require("type");
    const auto sig = read_real_csv(a.require("input"), a.get("fs", "auto"));
    const double fs = sig.sampling().sample_rate_hz;
    const auto x = sig.samples();

    std::vector<double> output;
    std::vector<double> extra;  // optional error / desired trace
    std::string out_label = "output";
    std::string extra_label;

    if (type == "fir") {
        filters::FirFilter flt{parse_doubles(a.require("b"))};
        output = flt.process(x);
    } else if (type == "iir") {
        filters::IirFilter flt{parse_doubles(a.require("b")),
                               a.has("a") ? parse_doubles(a.get("a")) : std::vector<double>{1.0}};
        output = flt.process(x);
    } else if (type == "lms" || type == "rls") {
        // Desired signal: explicit CSV or the input itself (self-prediction).
        std::vector<double> desired;
        if (a.has("desired")) {
            auto d = read_real_csv(a.get("desired"), a.get("fs", "auto"));
            desired.assign(d.samples().begin(), d.samples().end());
            desired.resize(x.size(), 0.0);
        } else {
            desired.assign(x.begin(), x.end());
        }
        filters::AdaptiveResult r;
        if (type == "lms") {
            filters::LmsFilter flt{a.get_size("taps", 16), a.get_double("mu", 0.01),
                                   a.flag("nlms")};
            r = flt.run(x, desired);
        } else {
            filters::RlsFilter flt{a.get_size("taps", 16), a.get_double("lambda", 0.99),
                                   a.get_double("delta", 100.0)};
            r = flt.run(x, desired);
        }
        output = std::move(r.output);
        extra = std::move(r.error);
        extra_label = "error";
    } else if (type == "kalman") {
        filters::KalmanFilter1D::Config cfg;
        cfg.process_noise = a.get_double("q", 1e-4);
        cfg.measurement_noise = a.get_double("r", 1e-2);
        cfg.transition = a.get_double("kalman-a", 1.0);
        cfg.observation = a.get_double("kalman-h", 1.0);
        cfg.initial_estimate = x.empty() ? 0.0 : x[0];
        filters::KalmanFilter1D flt{cfg};
        output = flt.run(x);
        out_label = "estimate";
    } else {
        throw std::runtime_error("Unknown --type: " + type);
    }

    const fs::path out = a.require("out");
    if (out.has_parent_path()) ensure_dir(out.parent_path());
    write_filter_csv(out, fs, x, output, out_label, extra, extra_label);

    if (!a.flag("no-figures")) {
        const fs::path fig = figures_dir(out.has_parent_path() ? out.parent_path() : fs::path("."));
        io::LinePanel p;
        p.title = type + " FILTER";
        p.x_label = "TIME, S";
        p.y_label = "AMPLITUDE";
        p.y_is_frequency = false;
        const double dt = fs > 0.0 ? 1.0 / fs : 1.0;
        std::vector<double> t(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) t[i] = static_cast<double>(i) * dt;
        io::Curve ci{"input", {}, {}, io::Rgb{170, 170, 170}};
        ci.x = t;
        ci.y.assign(x.begin(), x.end());
        io::Curve co{out_label, {}, {}, io::Rgb{40, 110, 200}};
        co.x = t;
        co.y = output;
        p.curves.push_back(std::move(ci));
        p.curves.push_back(std::move(co));
        const fs::path fp = fig / (out.stem().string() + "_filter.png");
        io::save_line_block("", {p}, 1, fp, parse_fig_options(a));
        std::cout << "Figure: " << fp.string() << '\n';
    }

    std::cout << "Filtered " << x.size() << " samples (" << type << ") -> " << out.string() << '\n';
    return 0;
}

// ---------------------------------------------------------------------------
// batch (JSON config)
// ---------------------------------------------------------------------------
int cmd_batch(const CliArgs& a) {
    const fs::path config_path = a.require("config");
    std::ifstream f(config_path);
    if (!f) throw std::runtime_error("Cannot open config " + config_path.string());
    std::stringstream buf;
    buf << f.rdbuf();
    const util::Json root = util::Json::parse(buf.str());

    // --- input ---
    if (!root.contains("input")) throw std::runtime_error("config: missing 'input'");
    const auto& in = root.at("input");
    const std::string itype = in.get_string("type", "csv-real");
    const std::string path = in.get_string("path", "");

    core::AnalyticSignal signal = [&] {
        if (itype == "iq") {
            io::IqStreamReaderConfig cfg;
            cfg.sample_format = io::iq_format_from_string(in.get_string("iq_format", "u8"));
            cfg.sample_rate_hz = in.get_number("sample_rate", 1.0);
            cfg.normalize = in.get_bool("normalize", true);
            cfg.remove_dc = in.get_bool("remove_dc", true);
            return preprocessing::AnalyticSignalBuilder::from_complex_iq(
                io::IqStreamReader{cfg}.read(path));
        }
        io::CsvSignalReaderConfig cfg;
        cfg.infer_sample_rate = true;
        auto real = io::CsvSignalReader{cfg}.read(path);
        return preprocessing::AnalyticSignalBuilder::from_real(real);
    }();

    // --- transforms ---
    pipeline::AnalysisConfig cfg;
    if (root.contains("transforms")) {
        const auto& tr = root.at("transforms");
        const auto on = [&](const char* k, bool def) {
            return tr.contains(k) ? tr.at(k).get_bool("enabled", def) : def;
        };
        cfg.compute_gabor = on("gabor", false);
        cfg.compute_adaptive_fourier = on("adaptive_fourier", false);
        cfg.compute_wigner_ville = on("wigner_ville", false);
        cfg.compute_choi_williams = on("choi_williams", false);
        cfg.compute_born_jordan = on("born_jordan", false);
        bool wav = tr.contains("wavelet") && tr.at("wavelet").get_bool("enabled", false);
        cfg.compute_wavelet_morlet = cfg.compute_wavelet_haar = cfg.compute_wavelet_mexican_hat =
            wav;
        if (cfg.compute_gabor && tr.at("gabor").contains("fft_size"))
            cfg.gabor.fft_size = static_cast<std::size_t>(tr.at("gabor").get_number("fft_size", 512));
        if (cfg.compute_choi_williams)
            cfg.choi_williams.sigma = tr.at("choi_williams").get_number("sigma", 1.0);
    }

    cfg.synchrosqueeze = a.flag("sst");
    pipeline::AnalysisPipeline pipe{cfg};
    auto res = pipe.run(signal);
    export_result(res, a.require("out"), true, parse_fig_options(a));
    return 0;
}

int cmd_demo(const CliArgs& a) {
    const fs::path out = a.has("out") ? fs::path(a.get("out")) : fs::path("results_demo");
    const double fs = 2000.0, dur = 2.0;
    generation::SignalComposer c{dur, fs};
    c.add_signal(generation::SignalGenerator::sine(50.0, 1.0, dur, fs), 1.0);
    c.add_signal(generation::SignalGenerator::linear_chirp(100.0, 500.0, dur, fs), 0.8);
    c.add_signal(generation::WaveletAtomGenerator::morlet_atom(250.0, dur * 0.3, 0.08, dur, fs),
                 0.7);
    c.add_signal(generation::WaveletAtomGenerator::haar_atom(dur * 0.7, 0.05, dur, fs), 0.5);
    c.add_signal(generation::KravchenkoRvachevGenerator::atomic_window(dur * 0.5, 0.2, dur, fs),
                 0.4);
    c.add_noise(0.05);
    auto composite = c.build();

    ensure_dir(out);
    write_csv(composite, out / "composite.csv");
    const fs::path fig = figures_dir(out);
    io::save_signal_png(composite.samples(), fig / "composite_signal.png", fs);

    auto signal = preprocessing::AnalyticSignalBuilder::from_real(composite);
    pipeline::AnalysisConfig cfg;
    cfg.synchrosqueeze = a.flag("sst");
    pipeline::AnalysisPipeline pipe{cfg};
    auto res = pipe.run(signal);
    export_result(res, out, true, parse_fig_options(a));
    std::cout << "Demonstration scenario complete.\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << kUsage;
        return 1;
    }
    const std::string command = argv[1];
    const std::set<std::string> flags = {"all", "no-figures", "no-colorbar", "nlms", "sst"};
    try {
        const CliArgs args{argc, argv, 2, flags};
        if (command == "help" || command == "--help" || command == "-h") {
            std::cout << kUsage;
            return 0;
        }
        if (command == "generate") return cmd_generate(args);
        if (command == "analyze") return cmd_analyze(args);
        if (command == "transform") return cmd_transform(args);
        if (command == "filter") return cmd_filter(args);
        if (command == "batch") return cmd_batch(args);
        if (command == "demo") return cmd_demo(args);
        std::cerr << "Unknown command: " << command << "\n\n" << kUsage;
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 2;
    }
}
