#pragma once

#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ssa::cli {

/// Tiny command-line parser supporting "--key value" pairs and "--flag" toggles.
class CliArgs {
public:
    /// Parse argv starting at ``begin`` (boolean flags listed in ``flags``).
    CliArgs(int argc, char** argv, int begin, const std::set<std::string>& flags) {
        for (int i = begin; i < argc; ++i) {
            std::string tok = argv[i];
            if (tok.rfind("--", 0) != 0) continue;
            const std::string key = tok.substr(2);
            if (flags.count(key)) {
                values_[key] = "true";
                continue;
            }
            if (i + 1 < argc) {
                values_[key] = argv[++i];
            } else {
                values_[key] = "true";
            }
        }
    }

    [[nodiscard]] bool has(const std::string& key) const { return values_.count(key) > 0; }

    [[nodiscard]] std::string get(const std::string& key, const std::string& def = "") const {
        auto it = values_.find(key);
        return it == values_.end() ? def : it->second;
    }

    [[nodiscard]] std::string require(const std::string& key) const {
        auto it = values_.find(key);
        if (it == values_.end()) throw std::runtime_error("Missing required argument --" + key);
        return it->second;
    }

    [[nodiscard]] double get_double(const std::string& key, double def) const {
        auto it = values_.find(key);
        return it == values_.end() ? def : std::stod(it->second);
    }

    [[nodiscard]] std::size_t get_size(const std::string& key, std::size_t def) const {
        auto it = values_.find(key);
        return it == values_.end() ? def : static_cast<std::size_t>(std::stoull(it->second));
    }

    [[nodiscard]] bool flag(const std::string& key) const { return has(key) && get(key) == "true"; }

private:
    std::unordered_map<std::string, std::string> values_;
};

}  // namespace ssa::cli
