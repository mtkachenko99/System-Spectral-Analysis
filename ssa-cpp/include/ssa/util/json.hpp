#pragma once

#include <cctype>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ssa::util {

/// Minimal recursive-descent JSON value (sufficient for configuration files).
class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> array;
    std::map<std::string, Json> object;

    [[nodiscard]] bool is_object() const { return type == Type::Object; }
    [[nodiscard]] bool contains(const std::string& key) const {
        return type == Type::Object && object.find(key) != object.end();
    }
    [[nodiscard]] const Json& at(const std::string& key) const { return object.at(key); }

    /// Typed accessor with default fallback.
    [[nodiscard]] bool get_bool(const std::string& key, bool def) const {
        return contains(key) && at(key).type == Type::Bool ? at(key).boolean : def;
    }
    [[nodiscard]] double get_number(const std::string& key, double def) const {
        return contains(key) && at(key).type == Type::Number ? at(key).number : def;
    }
    [[nodiscard]] std::string get_string(const std::string& key, const std::string& def) const {
        return contains(key) && at(key).type == Type::String ? at(key).str : def;
    }

    /// Parse a JSON document from text. Throws std::runtime_error on error.
    [[nodiscard]] static Json parse(const std::string& text) {
        std::size_t pos = 0;
        Json v = parse_value(text, pos);
        skip_ws(text, pos);
        return v;
    }

private:
    static void skip_ws(const std::string& s, std::size_t& p) {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    }

    static Json parse_value(const std::string& s, std::size_t& p) {
        skip_ws(s, p);
        if (p >= s.size()) throw std::runtime_error("JSON: unexpected end");
        const char c = s[p];
        if (c == '{') return parse_object(s, p);
        if (c == '[') return parse_array(s, p);
        if (c == '"') {
            Json j;
            j.type = Type::String;
            j.str = parse_string(s, p);
            return j;
        }
        if (c == 't' || c == 'f') return parse_bool(s, p);
        if (c == 'n') {
            p += 4;  // null
            return Json{};
        }
        return parse_number(s, p);
    }

    static Json parse_object(const std::string& s, std::size_t& p) {
        Json j;
        j.type = Type::Object;
        ++p;  // {
        skip_ws(s, p);
        if (p < s.size() && s[p] == '}') {
            ++p;
            return j;
        }
        while (true) {
            skip_ws(s, p);
            const std::string key = parse_string(s, p);
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') throw std::runtime_error("JSON: expected ':'");
            ++p;
            j.object[key] = parse_value(s, p);
            skip_ws(s, p);
            if (p >= s.size()) throw std::runtime_error("JSON: unterminated object");
            if (s[p] == ',') {
                ++p;
                continue;
            }
            if (s[p] == '}') {
                ++p;
                break;
            }
            throw std::runtime_error("JSON: expected ',' or '}'");
        }
        return j;
    }

    static Json parse_array(const std::string& s, std::size_t& p) {
        Json j;
        j.type = Type::Array;
        ++p;  // [
        skip_ws(s, p);
        if (p < s.size() && s[p] == ']') {
            ++p;
            return j;
        }
        while (true) {
            j.array.push_back(parse_value(s, p));
            skip_ws(s, p);
            if (p >= s.size()) throw std::runtime_error("JSON: unterminated array");
            if (s[p] == ',') {
                ++p;
                continue;
            }
            if (s[p] == ']') {
                ++p;
                break;
            }
            throw std::runtime_error("JSON: expected ',' or ']'");
        }
        return j;
    }

    static std::string parse_string(const std::string& s, std::size_t& p) {
        if (p >= s.size() || s[p] != '"') throw std::runtime_error("JSON: expected string");
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                ++p;
                switch (s[p]) {
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case 'r': out.push_back('\r'); break;
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    default: out.push_back(s[p]); break;
                }
            } else {
                out.push_back(s[p]);
            }
            ++p;
        }
        if (p >= s.size()) throw std::runtime_error("JSON: unterminated string");
        ++p;  // closing quote
        return out;
    }

    static Json parse_bool(const std::string& s, std::size_t& p) {
        Json j;
        j.type = Type::Bool;
        if (s.compare(p, 4, "true") == 0) {
            j.boolean = true;
            p += 4;
        } else if (s.compare(p, 5, "false") == 0) {
            j.boolean = false;
            p += 5;
        } else {
            throw std::runtime_error("JSON: invalid literal");
        }
        return j;
    }

    static Json parse_number(const std::string& s, std::size_t& p) {
        const std::size_t start = p;
        while (p < s.size() && (std::isdigit(static_cast<unsigned char>(s[p])) || s[p] == '-' ||
                                s[p] == '+' || s[p] == '.' || s[p] == 'e' || s[p] == 'E')) {
            ++p;
        }
        Json j;
        j.type = Type::Number;
        j.number = std::stod(s.substr(start, p - start));
        return j;
    }
};

}  // namespace ssa::util
