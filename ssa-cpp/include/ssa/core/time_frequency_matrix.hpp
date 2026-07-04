#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ssa::core {

/// Dense time-frequency representation stored in row-major order.
///
/// Rows index time bins, columns index frequency bins. Values are stored as a
/// flat ``rows * cols`` vector to keep memory contiguous and cache friendly.
class TimeFrequencyMatrix {
public:
    TimeFrequencyMatrix() = default;

    TimeFrequencyMatrix(std::vector<double> time_axis, std::vector<double> frequency_axis,
                        std::vector<double> values, std::size_t rows, std::size_t cols)
        : time_axis_(std::move(time_axis)),
          frequency_axis_(std::move(frequency_axis)),
          values_(std::move(values)),
          rows_(rows),
          cols_(cols) {
        if (values_.size() != rows_ * cols_) {
            throw std::invalid_argument("TimeFrequencyMatrix: value count != rows*cols");
        }
        if (time_axis_.size() != rows_ || frequency_axis_.size() != cols_) {
            throw std::invalid_argument("TimeFrequencyMatrix: axis length mismatch");
        }
    }

    [[nodiscard]] double at(std::size_t t, std::size_t f) const {
        return values_[t * cols_ + f];
    }
    [[nodiscard]] double& at(std::size_t t, std::size_t f) { return values_[t * cols_ + f]; }

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] const std::vector<double>& values() const noexcept { return values_; }
    [[nodiscard]] const std::vector<double>& time_axis() const noexcept { return time_axis_; }
    [[nodiscard]] const std::vector<double>& frequency_axis() const noexcept {
        return frequency_axis_;
    }

    std::string name;
    std::unordered_map<std::string, std::string> metadata;

private:
    std::vector<double> time_axis_;
    std::vector<double> frequency_axis_;
    std::vector<double> values_;
    std::size_t rows_{0};
    std::size_t cols_{0};
};

}  // namespace ssa::core
