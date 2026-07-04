#include "ssa/io/exporters.hpp"

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace ssa::io {

using core::TimeFrequencyMatrix;

namespace {
std::ofstream open_out(const std::filesystem::path& path, bool binary = false) {
    std::ofstream f(path, binary ? std::ios::binary : std::ios::out);
    if (!f) throw std::runtime_error("Exporter: cannot open " + path.string());
    return f;
}
}  // namespace

void Exporter::tf_to_csv(const TimeFrequencyMatrix& tf, const std::filesystem::path& path) {
    auto f = open_out(path);
    f << std::setprecision(8);
    f << "time\\freq";
    for (double fr : tf.frequency_axis()) f << ',' << fr;
    f << '\n';
    for (std::size_t t = 0; t < tf.rows(); ++t) {
        f << tf.time_axis()[t];
        for (std::size_t k = 0; k < tf.cols(); ++k) f << ',' << tf.at(t, k);
        f << '\n';
    }
}

void Exporter::tf_to_binary(const TimeFrequencyMatrix& tf, const std::filesystem::path& path) {
    auto f = open_out(path, true);
    const char magic[4] = {'S', 'S', 'A', '1'};
    f.write(magic, 4);
    const std::uint64_t rows = tf.rows(), cols = tf.cols();
    f.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    f.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    f.write(reinterpret_cast<const char*>(tf.time_axis().data()),
            static_cast<std::streamsize>(rows * sizeof(double)));
    f.write(reinterpret_cast<const char*>(tf.frequency_axis().data()),
            static_cast<std::streamsize>(cols * sizeof(double)));
    f.write(reinterpret_cast<const char*>(tf.values().data()),
            static_cast<std::streamsize>(rows * cols * sizeof(double)));
}

void Exporter::energy_to_csv(const features::EnergyDistribution& e,
                             const std::filesystem::path& path) {
    auto f = open_out(path);
    f << std::setprecision(8);
    f << "index,energy_by_time\n";
    for (std::size_t i = 0; i < e.energy_by_time.size(); ++i)
        f << i << ',' << e.energy_by_time[i] << '\n';
    f << "index,energy_by_frequency\n";
    for (std::size_t i = 0; i < e.energy_by_frequency.size(); ++i)
        f << i << ',' << e.energy_by_frequency[i] << '\n';
    f << "total_energy," << e.total_energy << '\n';
}

void Exporter::features_to_json(const std::string& transform_name,
                                const features::EnergyDistribution& energy,
                                const features::RidgeMap& ridges, double entropy, double sparsity,
                                const std::filesystem::path& path) {
    auto f = open_out(path);
    f << std::setprecision(8);
    f << "{\n";
    f << "  \"transform\": \"" << transform_name << "\",\n";
    f << "  \"total_energy\": " << energy.total_energy << ",\n";
    f << "  \"time_frequency_entropy\": " << entropy << ",\n";
    f << "  \"time_frequency_sparsity\": " << sparsity << ",\n";
    f << "  \"num_local_maxima\": " << ridges.local_maxima.size() << ",\n";
    f << "  \"global_ridge\": [\n";
    for (std::size_t i = 0; i < ridges.global_ridge.size(); ++i) {
        const auto& p = ridges.global_ridge[i];
        f << "    {\"t\": " << p.time_s << ", \"f\": " << p.frequency_hz
          << ", \"a\": " << p.amplitude << "}";
        f << (i + 1 < ridges.global_ridge.size() ? ",\n" : "\n");
    }
    f << "  ]\n";
    f << "}\n";
}

}  // namespace ssa::io
