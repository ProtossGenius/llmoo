#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace llmoo {

// 轻量零依赖 RFC-8259 JSON 解析器（用于 config.json / safetensors header / tokenizer_config.json）
class JsonValue {
public:
    using Object = std::map<std::string, JsonValue>;
    using Array  = std::vector<JsonValue>;
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    JsonValue() : data_(nullptr) {}
    JsonValue(std::nullptr_t) : data_(nullptr) {}
    JsonValue(bool b) : data_(b) {}
    JsonValue(int64_t i) : data_(i) {}
    JsonValue(double d) : data_(d) {}
    JsonValue(std::string s) : data_(std::move(s)) {}
    JsonValue(Array a) : data_(std::move(a)) {}
    JsonValue(Object o) : data_(std::move(o)) {}

    bool is_null()   const { return std::holds_alternative<std::nullptr_t>(data_); }
    bool is_bool()   const { return std::holds_alternative<bool>(data_); }
    bool is_int()    const { return std::holds_alternative<int64_t>(data_); }
    bool is_double() const { return std::holds_alternative<double>(data_); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(data_); }
    bool is_array()  const { return std::holds_alternative<Array>(data_); }
    bool is_object() const { return std::holds_alternative<Object>(data_); }

    bool as_bool(bool def = false) const {
        return is_bool() ? std::get<bool>(data_) : def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (is_int()) return std::get<int64_t>(data_);
        if (is_double()) return static_cast<int64_t>(std::get<double>(data_));
        return def;
    }
    double as_double(double def = 0.0) const {
        if (is_double()) return std::get<double>(data_);
        if (is_int()) return static_cast<double>(std::get<int64_t>(data_));
        return def;
    }
    const std::string& as_string() const {
        static const std::string kEmpty;
        return is_string() ? std::get<std::string>(data_) : kEmpty;
    }
    const Array& as_array() const {
        static const Array kEmpty;
        return is_array() ? std::get<Array>(data_) : kEmpty;
    }
    const Object& as_object() const {
        static const Object kEmpty;
        return is_object() ? std::get<Object>(data_) : kEmpty;
    }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        return std::get<Object>(data_).count(key) > 0;
    }

    const JsonValue& operator[](const std::string& key) const {
        static const JsonValue kNull;
        if (!is_object()) return kNull;
        const auto& obj = std::get<Object>(data_);
        auto it = obj.find(key);
        return it != obj.end() ? it->second : kNull;
    }

    static JsonValue parse(std::string_view text) {
        Parser p(text);
        JsonValue v = p.parse_value();
        p.skip_ws();
        return v;
    }

    static JsonValue parse_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open JSON file: " + path);
        std::ostringstream ss;
        ss << f.rdbuf();
        return parse(ss.str());
    }

private:
    struct Parser {
        std::string_view s;
        size_t           pos = 0;

        explicit Parser(std::string_view sv) : s(sv) {}

        void skip_ws() {
            while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
                ++pos;
            }
        }

        char peek() const { return pos < s.size() ? s[pos] : '\0'; }
        char get() { return pos < s.size() ? s[pos++] : '\0'; }

        JsonValue parse_value() {
            skip_ws();
            char c = peek();
            if (c == '{') return parse_object();
            if (c == '[') return parse_array();
            if (c == '"') return JsonValue(parse_string());
            if (c == 't') { expect("true");  return JsonValue(true); }
            if (c == 'f') { expect("false"); return JsonValue(false); }
            if (c == 'n') { expect("null");  return JsonValue(nullptr); }
            if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
            throw std::runtime_error("Invalid JSON token at offset " + std::to_string(pos));
        }

        void expect(std::string_view kw) {
            if (s.substr(pos, kw.size()) != kw) {
                throw std::runtime_error("Unexpected JSON keyword at offset " + std::to_string(pos));
            }
            pos += kw.size();
        }

        static void append_utf8(std::string& out, uint32_t cp) {
            if (cp <= 0x7F) {
                out.push_back(static_cast<char>(cp));
            } else if (cp <= 0x7FF) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp <= 0xFFFF) {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }

        uint32_t parse_hex4() {
            if (pos + 4 > s.size()) throw std::runtime_error("Truncated \\u escape");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                char c = s[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
                else throw std::runtime_error("Bad hex digit in \\u escape");
            }
            return v;
        }

        std::string parse_string() {
            if (get() != '"') throw std::runtime_error("Expected '\"'");
            std::string out;
            while (pos < s.size()) {
                char c = get();
                if (c == '"') return out;
                if (c == '\\') {
                    char esc = get();
                    switch (esc) {
                        case '"':  out.push_back('"');  break;
                        case '\\': out.push_back('\\'); break;
                        case '/':  out.push_back('/');  break;
                        case 'b':  out.push_back('\b'); break;
                        case 'f':  out.push_back('\f'); break;
                        case 'n':  out.push_back('\n'); break;
                        case 'r':  out.push_back('\r'); break;
                        case 't':  out.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = parse_hex4();
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 2 <= s.size() &&
                                s[pos] == '\\' && s[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = parse_hex4();
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                }
                            }
                            append_utf8(out, cp);
                            break;
                        }
                        default:
                            out.push_back(esc);
                            break;
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw std::runtime_error("Unterminated JSON string");
        }

        JsonValue parse_number() {
            size_t start = pos;
            bool is_float = false;
            if (peek() == '-') ++pos;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            if (pos < s.size() && s[pos] == '.') {
                is_float = true;
                ++pos;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            }
            if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
                is_float = true;
                ++pos;
                if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            }
            std::string num_str(s.substr(start, pos - start));
            if (is_float) {
                return JsonValue(std::strtod(num_str.c_str(), nullptr));
            }
            return JsonValue(static_cast<int64_t>(std::strtoll(num_str.c_str(), nullptr, 10)));
        }

        JsonValue parse_array() {
            get(); // '['
            Array arr;
            skip_ws();
            if (peek() == ']') { get(); return JsonValue(std::move(arr)); }
            while (true) {
                arr.push_back(parse_value());
                skip_ws();
                char c = get();
                if (c == ']') break;
                if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
            return JsonValue(std::move(arr));
        }

        JsonValue parse_object() {
            get(); // '{'
            Object obj;
            skip_ws();
            if (peek() == '}') { get(); return JsonValue(std::move(obj)); }
            while (true) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
                obj.emplace(std::move(key), parse_value());
                skip_ws();
                char c = get();
                if (c == '}') break;
                if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
            return JsonValue(std::move(obj));
        }
    };

    Storage data_;
};

// RFC-8259 JSON 字符串转义工具（供 OpenAI HTTP API 与 SSE 序列化复用）
inline std::string json_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char c : sv) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0F]);
                    out.push_back(kHex[c & 0x0F]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string json_quote(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 10);
    out.push_back('"');
    out += json_escape(sv);
    out.push_back('"');
    return out;
}

} // namespace llmoo
