#include "llmoo/oom/compiler.hpp"
#include "llmoo/ir/pass.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace llmoo::oom {

// ============================================================================
// TrainAttrValue & CompiledTrainSpec Helpers
// ============================================================================

std::string TrainAttrValue::get_string(const std::string& def) const {
    if (auto* s = std::get_if<std::string>(this)) return *s;
    return def;
}

int64_t TrainAttrValue::get_int(int64_t def) const {
    if (auto* i = std::get_if<int64_t>(this)) return *i;
    if (auto* d = std::get_if<double>(this)) return static_cast<int64_t>(*d);
    if (auto* b = std::get_if<bool>(this)) return *b ? 1 : 0;
    if (auto* s = std::get_if<std::string>(this)) {
        char* endp = nullptr;
        long long v = std::strtoll(s->c_str(), &endp, 10);
        if (endp && endp != s->c_str() && *endp == '\0') return static_cast<int64_t>(v);
    }
    return def;
}

double TrainAttrValue::get_double(double def) const {
    if (auto* d = std::get_if<double>(this)) return *d;
    if (auto* i = std::get_if<int64_t>(this)) return static_cast<double>(*i);
    if (auto* b = std::get_if<bool>(this)) return *b ? 1.0 : 0.0;
    if (auto* s = std::get_if<std::string>(this)) {
        char* endp = nullptr;
        double v = std::strtod(s->c_str(), &endp);
        if (endp && endp != s->c_str() && *endp == '\0') return v;
    }
    return def;
}

bool TrainAttrValue::get_bool(bool def) const {
    if (auto* b = std::get_if<bool>(this)) return *b;
    if (auto* i = std::get_if<int64_t>(this)) return *i != 0;
    if (auto* s = std::get_if<std::string>(this)) {
        if (*s == "true" || *s == "1") return true;
        if (*s == "false" || *s == "0") return false;
    }
    return def;
}

std::vector<std::string> TrainAttrValue::get_string_list() const {
    if (auto* v = std::get_if<std::vector<std::string>>(this)) return *v;
    if (auto* s = std::get_if<std::string>(this)) return {*s};
    return {};
}

std::vector<double> TrainAttrValue::get_double_list() const {
    std::vector<double> out;
    if (auto* v = std::get_if<std::vector<std::string>>(this)) {
        out.reserve(v->size());
        for (const auto& item : *v) {
            char* endp = nullptr;
            double d = std::strtod(item.c_str(), &endp);
            if (endp && endp != item.c_str() && *endp == '\0') out.push_back(d);
        }
    } else if (auto* d = std::get_if<double>(this)) {
        out.push_back(*d);
    } else if (auto* i = std::get_if<int64_t>(this)) {
        out.push_back(static_cast<double>(*i));
    }
    return out;
}

std::vector<int64_t> TrainAttrValue::get_int_list() const {
    std::vector<int64_t> out;
    if (auto* v = std::get_if<std::vector<std::string>>(this)) {
        out.reserve(v->size());
        for (const auto& item : *v) {
            char* endp = nullptr;
            long long n = std::strtoll(item.c_str(), &endp, 10);
            if (endp && endp != item.c_str() && *endp == '\0') {
                out.push_back(static_cast<int64_t>(n));
            } else {
                double d = std::strtod(item.c_str(), &endp);
                if (endp && endp != item.c_str() && *endp == '\0') {
                    out.push_back(static_cast<int64_t>(d));
                }
            }
        }
    } else if (auto* i = std::get_if<int64_t>(this)) {
        out.push_back(*i);
    }
    return out;
}

bool CompiledTrainSpec::has_dataset_attr(const std::string& key) const {
    return dataset_attrs.find(key) != dataset_attrs.end();
}

std::string CompiledTrainSpec::get_string(const std::string& key, const std::string& def) const {
    auto it = dataset_attrs.find(key);
    return (it != dataset_attrs.end()) ? it->second.get_string(def) : def;
}

int64_t CompiledTrainSpec::get_int(const std::string& key, int64_t def) const {
    auto it = dataset_attrs.find(key);
    return (it != dataset_attrs.end()) ? it->second.get_int(def) : def;
}

double CompiledTrainSpec::get_double(const std::string& key, double def) const {
    auto it = dataset_attrs.find(key);
    return (it != dataset_attrs.end()) ? it->second.get_double(def) : def;
}

bool CompiledTrainSpec::get_bool(const std::string& key, bool def) const {
    auto it = dataset_attrs.find(key);
    return (it != dataset_attrs.end()) ? it->second.get_bool(def) : def;
}

std::vector<std::string> CompiledTrainSpec::get_string_list(const std::string& key) const {
    auto it = dataset_attrs.find(key);
    return (it != dataset_attrs.end()) ? it->second.get_string_list() : std::vector<std::string>{};
}

// ============================================================================
// Rust/Clang-Style Human-Readable Diagnostics Formatter
// ============================================================================

std::string format_oom_diagnostics_human(const std::string&             source,
                                         const std::vector<Diagnostic>& diags,
                                         const std::string&             filename) {
    if (diags.empty()) return "";

    std::vector<std::string> lines;
    {
        std::string cur;
        for (char c : source) {
            if (c == '\r') continue;
            if (c == '\n') {
                lines.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
        lines.push_back(cur);
    }

    const std::string fname = filename.empty() ? "<script.oom>" : filename;
    std::ostringstream oss;

    for (size_t i = 0; i < diags.size(); ++i) {
        if (i > 0) oss << "\n\n";
        const auto& d = diags[i];

        const char* sev = "error";
        if (d.severity == Diagnostic::Severity::Warning) sev = "warning";
        else if (d.severity == Diagnostic::Severity::Info) sev = "info";

        oss << sev;
        if (!d.code.empty()) oss << "[" << d.code << "]";
        oss << ": " << d.message << "\n";

        const int line_0 = std::max(0, d.span.line);
        const int col_0  = std::max(0, d.span.col);
        const int line_1 = line_0 + 1;
        const int col_1  = col_0 + 1;
        const std::string line_num_str = std::to_string(line_1);
        const size_t gw = std::max<size_t>(2, line_num_str.size());
        const std::string blank_gutter(gw, ' ');

        oss << std::string(gw, ' ') << "--> " << fname << ":" << line_1 << ":" << col_1 << "\n";
        oss << blank_gutter << " |\n";

        if (static_cast<size_t>(line_0) < lines.size()) {
            const std::string& src_line = lines[static_cast<size_t>(line_0)];
            oss << std::setw(static_cast<int>(gw)) << line_1 << " | " << src_line << "\n";

            const size_t clamped_col = std::min(static_cast<size_t>(col_0), src_line.size());
            size_t span_len = 1;
            if (d.span.end_line == d.span.line && d.span.end_col > d.span.col) {
                span_len = static_cast<size_t>(d.span.end_col - d.span.col);
                if (clamped_col < src_line.size()) {
                    span_len = std::min(span_len, std::max<size_t>(1, src_line.size() - clamped_col));
                }
            } else if (d.span.end_line > d.span.line && clamped_col < src_line.size()) {
                span_len = std::max<size_t>(1, src_line.size() - clamped_col);
            }

            std::string pad;
            pad.reserve(clamped_col);
            for (size_t k = 0; k < clamped_col; ++k) {
                pad.push_back(src_line[k] == '\t' ? '\t' : ' ');
            }

            oss << blank_gutter << " | " << pad << std::string(span_len, '^');
            if (!d.detail.empty()) {
                oss << " " << d.detail;
            }
            oss << "\n";
        }

        if (!d.hint.empty()) {
            oss << blank_gutter << " |\n";
            oss << blank_gutter << " = hint: " << d.hint;
        }
    }

    return oss.str();
}

bool oom_has_train_fn(const std::string& source) {
    OomModule mod;
    std::vector<Diagnostic> diags;
    (void)parse_oom(source, mod, diags);
    return mod.train_fn.present;
}

namespace {

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string strip_vfs_scheme(const std::string& p) {
    if (p.rfind("vfs:///", 0) == 0) return p.substr(7);
    if (p.rfind("vfs://", 0) == 0) return p.substr(6);
    return p;
}

std::string format_double_compact(double v) {
    std::ostringstream oss;
    oss << std::setprecision(12) << v;
    return oss.str();
}

std::string format_oom_float_lit(double v) {
    if (std::isfinite(v) && std::abs(v) >= 1.0 && std::abs(v) < 1e12 && std::abs(v - std::round(v)) < 1e-6) {
        return std::to_string(static_cast<int64_t>(std::llround(v))) + ".0";
    }
    std::ostringstream oss;
    oss << std::setprecision(6) << v;
    std::string s = oss.str();
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

std::string escape_oom_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

std::string expand_tilde_path(const std::string& p) {
    if (p.empty() || p[0] != '~') return p;
    if (p.size() > 1 && p[1] != '/' && p[1] != '\\') return p;
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') home = std::getenv("USERPROFILE");
    if (!home || home[0] == '\0') return p;
    return std::string(home) + p.substr(1);
}

std::string sanitize_oom_ident(const std::string&               raw,
                               std::unordered_set<std::string>& used,
                               bool                             strip_weight_suffix = true) {
    std::string s = raw;
    if (strip_weight_suffix && s.size() > 7 && s.compare(s.size() - 7, 7, ".weight") == 0) {
        s.erase(s.size() - 7);
    }
    std::string clean;
    clean.reserve(s.size() + 4);
    bool prev_us = false;
    for (unsigned char ch : s) {
        if (std::isalnum(ch) || ch == '_') {
            if (ch == '_') {
                if (!prev_us) clean.push_back('_');
                prev_us = true;
            } else {
                clean.push_back(static_cast<char>(ch));
                prev_us = false;
            }
        } else {
            if (!clean.empty() && !prev_us) {
                clean.push_back('_');
                prev_us = true;
            }
        }
    }
    while (!clean.empty() && clean.front() == '_') clean.erase(clean.begin());
    while (!clean.empty() && clean.back() == '_') clean.pop_back();

    if (clean.empty() || std::isdigit(static_cast<unsigned char>(clean.front()))) {
        clean = "w_" + clean;
    }
    if (!is_valid_oom_ident(clean)) {
        clean = "w_" + clean;
    }

    std::string cand = clean;
    if (!used.count(cand) && is_valid_oom_ident(cand)) {
        used.insert(cand);
        return cand;
    }
    for (int idx = 2; ; ++idx) {
        cand = clean + "_" + std::to_string(idx);
        if (!used.count(cand) && is_valid_oom_ident(cand)) {
            used.insert(cand);
            return cand;
        }
    }
}

struct ParsedLayerName {
    std::string prefix; // e.g. "blk.", "model.layers.", "encoder.blocks.", "dit.blk."
    int         index = -1;
    std::string suffix; // e.g. "attn_q.weight", "self_attn.q_proj.weight"
};

bool split_numbered_layer_tensor(const std::string& name, ParsedLayerName& out) {
    // Match `<prefix><digits>.<suffix>` where `<prefix>` is empty or ends with '.' (or alpha before digits).
    // Prefer standard dot-delimited numeric segments like `blk.0.x`, `model.layers.0.x`, `encoder.blocks.0.x`, `dit.blk.0.x`.
    size_t pos = 0;
    while (pos < name.size()) {
        size_t seg_start = pos;
        size_t dot = name.find('.', seg_start);
        if (dot == std::string::npos) break;
        size_t seg_len = dot - seg_start;
        if (seg_len >= 1 && seg_len <= 4 && dot + 1 < name.size()) {
            bool all_digits = true;
            for (size_t k = seg_start; k < dot; ++k) {
                if (!std::isdigit(static_cast<unsigned char>(name[k]))) {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits && (seg_len == 1 || name[seg_start] != '0')) {
                int idx = std::atoi(name.substr(seg_start, seg_len).c_str());
                if (idx >= 0 && idx < 4096) {
                    out.prefix = name.substr(0, seg_start);
                    out.index  = idx;
                    out.suffix = name.substr(dot + 1);
                    return !out.suffix.empty();
                }
            }
        }
        pos = dot + 1;
    }
    return false;
}

size_t line_col_to_byte_offset(const std::string& src, int target_line, int target_col) {
    int line = 0;
    int col  = 0;
    const size_t n = src.size();
    for (size_t i = 0; i < n; ++i) {
        if (line == target_line && col == target_col) return i;
        if (line > target_line) return i;
        if (src[i] == '\n') {
            if (line == target_line) return i;
            ++line;
            col = 0;
        } else {
            ++col;
        }
    }
    return n;
}

enum class ModelInspectOutcome : uint8_t {
    Ok = 0,
    Missing,
    Error,
};

bool is_missing_error_text(const std::string& s) {
    if (s.empty()) return true;
    std::string low = s;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return low.find("not found") != std::string::npos ||
           low.find("no such file") != std::string::npos ||
           low.find("does not exist") != std::string::npos ||
           low.find("cannot locate") != std::string::npos ||
           low.find("cannot open") != std::string::npos ||
           low.find("failed to open") != std::string::npos;
}

std::vector<std::string> split_env_path_list(const char* env_name) {
    std::vector<std::string> out;
    const char* env = std::getenv(env_name);
    if (!env || env[0] == '\0') return out;
#ifdef _WIN32
    constexpr char kSep = ';';
#else
    constexpr char kSep = ':';
#endif
    std::string raw(env);
    size_t start = 0;
    while (start <= raw.size()) {
        size_t sep = raw.find(kSep, start);
        std::string item = (sep == std::string::npos) ? raw.substr(start) : raw.substr(start, sep - start);
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        item = item.substr(a, b - a);
        if (!item.empty()) {
            item = expand_tilde_path(item);
            if (std::find(out.begin(), out.end(), item) == out.end()) {
                out.push_back(std::move(item));
            }
        }
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return out;
}

std::vector<std::string> build_use_model_candidates(const std::string& raw_path,
                                                    const std::string& base_dir) {
    namespace fs = std::filesystem;
    std::vector<std::string> candidates;
    if (raw_path.empty()) return candidates;

    auto push_unique = [&](const std::string& c) {
        if (c.empty()) return;
        if (std::find(candidates.begin(), candidates.end(), c) == candidates.end()) {
            candidates.push_back(c);
        }
    };

    const std::string expanded_raw = expand_tilde_path(raw_path);
    const fs::path p(expanded_raw);

    std::string norm_rel = expanded_raw;
    for (char& ch : norm_rel) {
        if (ch == '\\') ch = '/';
    }
    while (norm_rel.rfind("./", 0) == 0) norm_rel.erase(0, 2);
    const std::string sub_without_models =
        (norm_rel.rfind("models/", 0) == 0) ? norm_rel.substr(7) : norm_rel;
    const std::string fname_only = fs::path(norm_rel).filename().string();

    // 1. Exact / tilde path
    if (p.is_absolute()) {
        push_unique(p.lexically_normal().string());
    } else {
        // 2. Relative to oom file dir (and its parent dir for `arch/*.oom` -> `models/...`)
        if (!base_dir.empty()) {
            push_unique((fs::path(base_dir) / p).lexically_normal().string());
            fs::path parent = fs::path(base_dir).parent_path();
            if (!parent.empty()) {
                push_unique((parent / p).lexically_normal().string());
            }
        }
        // 3. Relative to CWD
        push_unique(expanded_raw);
        std::error_code ec;
        fs::path cwd = fs::current_path(ec);
        if (!ec) {
            push_unique((cwd / p).lexically_normal().string());
        }

        // 4. $LLMOO_MODELS
        for (const auto& mdir : split_env_path_list("LLMOO_MODELS")) {
            const fs::path mp(mdir);
            push_unique((mp / sub_without_models).lexically_normal().string());
            push_unique((mp / norm_rel).lexically_normal().string());
            if (!fname_only.empty()) {
                push_unique((mp / fname_only).lexically_normal().string());
            }
        }

        // 5. $LLMOO_HOME/models & ~/.llmoo/models
        std::vector<fs::path> home_model_dirs;
        if (const char* lh = std::getenv("LLMOO_HOME"); lh && lh[0] != '\0') {
            home_model_dirs.push_back(fs::path(expand_tilde_path(lh)) / "models");
        }
        const std::string tilde_models = expand_tilde_path("~/.llmoo/models");
        if (tilde_models != "~/.llmoo/models") {
            home_model_dirs.push_back(fs::path(tilde_models));
        }
        for (const auto& hmd : home_model_dirs) {
            push_unique((hmd / sub_without_models).lexically_normal().string());
            push_unique((hmd / norm_rel).lexically_normal().string());
            if (!fname_only.empty()) {
                push_unique((hmd / fname_only).lexically_normal().string());
            }
        }

        // 6. web/assets (bundled Web Studio VFS convention: `models/<subpath>` -> `web/assets/<subpath>`)
        const fs::path asset_rel = fs::path("web") / "assets" / sub_without_models;
        if (!base_dir.empty()) {
            fs::path parent = fs::path(base_dir).parent_path();
            if (!parent.empty()) {
                push_unique((parent / asset_rel).lexically_normal().string());
            }
            push_unique((fs::path(base_dir) / asset_rel).lexically_normal().string());
        }
        push_unique(asset_rel.lexically_normal().string());
        if (!ec) {
            push_unique((cwd / asset_rel).lexically_normal().string());
        }
        for (const auto& adir : get_llmoo_arch_dirs()) {
            fs::path ap(adir);
            fs::path aparent = ap.parent_path();
            if (!aparent.empty()) {
                push_unique((aparent / p).lexically_normal().string());
                push_unique((aparent / asset_rel).lexically_normal().string());
            }
            push_unique((ap / asset_rel).lexically_normal().string());
        }
    }
    return candidates;
}

ModelInspectOutcome resolve_and_inspect_model_header_status(const std::string&       raw_path,
                                                            const std::string&       base_dir,
                                                            const ModelHeaderReadFn& custom_reader,
                                                            io::ParsedModel&         out_meta,
                                                            std::string*             out_error) {
    namespace fs = std::filesystem;
    if (raw_path.empty()) {
        if (out_error) *out_error = "@use(...) path is empty";
        return ModelInspectOutcome::Missing;
    }

    const std::vector<std::string> candidates = build_use_model_candidates(raw_path, base_dir);

    std::string inspect_err;
    if (custom_reader) {
        std::string r_err;
        if (custom_reader(raw_path, out_meta, &r_err)) return ModelInspectOutcome::Ok;
        if (!r_err.empty() && !is_missing_error_text(r_err)) inspect_err = r_err;
        for (const auto& c : candidates) {
            if (c == raw_path) continue;
            r_err.clear();
            if (custom_reader(c, out_meta, &r_err)) return ModelInspectOutcome::Ok;
            if (!r_err.empty() && !is_missing_error_text(r_err)) inspect_err = r_err;
        }
    }

    // Standard disk inspection: distinguish non-existent paths (`Missing`) from existing corrupted files (`Error`)
    bool found_any_on_disk = false;
    std::error_code ec;
    for (const auto& c : candidates) {
        if (fs::exists(c, ec)) {
            found_any_on_disk = true;
            std::string d_err;
            if (io::inspect_model_metadata_file(c, out_meta, &d_err)) {
                return ModelInspectOutcome::Ok;
            }
            if (!d_err.empty()) inspect_err = d_err;
        }
    }

    if (found_any_on_disk || !inspect_err.empty()) {
        if (out_error) {
            *out_error = inspect_err.empty()
                             ? ("Failed to inspect model header for @use(\"" + raw_path + "\")")
                             : inspect_err;
        }
        return ModelInspectOutcome::Error;
    }

    if (out_error) {
        *out_error = "Model target not found for @use(\"" + raw_path + "\")";
    }
    return ModelInspectOutcome::Missing;
}

std::vector<std::string> split_lines_lf(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == '\r') continue;
        if (c == '\n') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty() || out.empty()) out.push_back(cur);
    return out;
}

std::string build_unified_diff(const std::string& old_text,
                               const std::string& new_text,
                               const std::string& use_path) {
    const auto a = split_lines_lf(old_text);
    const auto b = split_lines_lf(new_text);
    const size_t n = a.size();
    const size_t m = b.size();

    // LCS DP table (fn arch blocks are typically 10-80 lines)
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(m + 1, 0));
    for (size_t i = n; i > 0; --i) {
        for (size_t j = m; j > 0; --j) {
            if (a[i - 1] == b[j - 1]) {
                dp[i - 1][j - 1] = dp[i][j] + 1;
            } else {
                dp[i - 1][j - 1] = std::max(dp[i][j - 1], dp[i - 1][j]);
            }
        }
    }

    struct DiffLine {
        char        tag; // ' ', '-', '+'
        std::string text;
    };
    std::vector<DiffLine> ops;
    size_t i = 0, j = 0;
    while (i < n || j < m) {
        if (i < n && j < m && a[i] == b[j]) {
            ops.push_back({' ', a[i]});
            ++i;
            ++j;
        } else if (i < n && (j == m || dp[i + 1][j] >= dp[i][j + 1])) {
            ops.push_back({'-', a[i]});
            ++i;
        } else {
            ops.push_back({'+', b[j]});
            ++j;
        }
    }

    std::ostringstream oss;
    oss << "--- current fn arch\n"
        << "+++ @use(\"" << use_path << "\") fn arch\n"
        << "@@ -1," << n << " +1," << m << " @@\n";
    for (const auto& op : ops) {
        oss << op.tag << op.text << "\n";
    }
    return oss.str();
}

bool canonical_arch_tokens_equal(const std::string& a, const std::string& b) {
    std::vector<Diagnostic> da, db;
    auto ta = tokenize(a, da);
    auto tb = tokenize(b, db);
    if (ta.size() != tb.size()) return false;
    for (size_t i = 0; i < ta.size(); ++i) {
        if (ta[i].kind != tb[i].kind) return false;
        if (ta[i].text != tb[i].text) return false;
    }
    return true;
}

struct DatasetSpecVal {
    std::string                                     format;
    std::unordered_map<std::string, TrainAttrValue> attrs;
};

struct OptimizerSpecVal {
    std::string type         = "adamw";
    double      lr           = 0.001;
    double      weight_decay = 0.0;
    double      beta1        = 0.9;
    double      beta2        = 0.999;
    double      grad_clip    = 1.0;
    std::string schedule     = "constant";
    int         warmup_steps = 0;
};

struct CheckpointSpecVal {
    std::string path;
    std::string format            = "auto";
    bool        save_best         = true;
    int         save_every_epochs = 1;
};

struct RtVal {
    enum class Kind : uint8_t {
        Null,
        Int,
        Float,
        Bool,
        String,
        IntList,
        FloatList,
        StrList,
        Config,
        Arch,
        Weight,
        Prefix,
        Cache,
        BlockInst,
        LayerGroup,
        LayerInst,
        Slot,
        Tuple,
        DatasetSpec,
        OptimizerSpec,
        CheckpointSpec,
        TrainSpec,
        MoeSchedule,
        ServingSchedule,
    };

    Kind                       kind        = Kind::Null;
    int64_t                    i_val       = 0;
    double                     f_val       = 0.0;
    bool                       b_val       = false;
    std::string                s_val;
    DType                      slot_dtype  = DType::F32;
    std::vector<int64_t>       ilist;
    std::vector<double>        flist;
    std::vector<std::string>   slist;
    // Weight metadata
    bool                       is_optional = false;
    std::string                fallback_tensor_name;
    // Cache metadata
    CacheMode                  cache_mode  = CacheMode::Append;
    DType                      cache_dtype = DType::F16;
    int                        cache_len   = 0;
    // Layer metadata
    const LayerDecl*           layer_decl  = nullptr;
    int                        layer_idx   = -1;
    std::string                layer_prefix;
    // Block instance metadata
    const BlockDecl*           block_decl  = nullptr;
    std::string                block_sub_prefix;
    // Tuple slots
    std::vector<RtVal>         tuple_vals;
    // Training spec values
    std::shared_ptr<DatasetSpecVal>    dataset_spec;
    std::shared_ptr<OptimizerSpecVal>  optimizer_spec;
    std::shared_ptr<CheckpointSpecVal> checkpoint_spec;
    std::shared_ptr<CompiledTrainSpec> train_spec;

    static RtVal make_int(int64_t v)     { RtVal r; r.kind = Kind::Int; r.i_val = v; return r; }
    static RtVal make_float(double v)    { RtVal r; r.kind = Kind::Float; r.f_val = v; return r; }
    static RtVal make_bool(bool v)       { RtVal r; r.kind = Kind::Bool; r.b_val = v; return r; }
    static RtVal make_str(std::string v) { RtVal r; r.kind = Kind::String; r.s_val = std::move(v); return r; }
    static RtVal make_slot(std::string s, DType dt = DType::F32) {
        RtVal r;
        r.kind       = Kind::Slot;
        r.s_val      = std::move(s);
        r.slot_dtype = dt;
        return r;
    }

    double as_double() const {
        if (kind == Kind::Float) return f_val;
        if (kind == Kind::Int)   return static_cast<double>(i_val);
        return 0.0;
    }

    int64_t as_int() const {
        if (kind == Kind::Int)   return i_val;
        if (kind == Kind::Float) return static_cast<int64_t>(f_val);
        if (kind == Kind::Bool)  return b_val ? 1 : 0;
        return 0;
    }
};

struct ImportedModuleEntry {
    ImportDecl  decl;
    OomModule   mod;
    std::string base_dir;
    std::string resolved_id;
};

using LoopVarStack = std::vector<std::pair<std::string, int64_t>>;

std::string substitute_loop_vars(std::string         s,
                                 const LoopVarStack& active_loop_vars,
                                 int                 current_layer,
                                 bool*               out_did_subst = nullptr) {
    if (out_did_subst) *out_did_subst = false;
    if (s.find('{') == std::string::npos) return s;

    std::unordered_set<std::string> seen;
    for (auto it = active_loop_vars.rbegin(); it != active_loop_vars.rend(); ++it) {
        if (!seen.insert(it->first).second) continue;
        const std::string ph = "{" + it->first + "}";
        if (s.find(ph) != std::string::npos) {
            s = replace_all(std::move(s), ph, std::to_string(it->second));
            if (out_did_subst) *out_did_subst = true;
        }
    }
    // Backwards-compatible `{l}` expands to the innermost active loop variable (or current_layer >= 0)
    if (s.find("{l}") != std::string::npos) {
        if (!active_loop_vars.empty()) {
            s = replace_all(std::move(s), "{l}", std::to_string(active_loop_vars.back().second));
            if (out_did_subst) *out_did_subst = true;
        } else if (current_layer >= 0) {
            s = replace_all(std::move(s), "{l}", std::to_string(current_layer));
            if (out_did_subst) *out_did_subst = true;
        }
    }
    return s;
}

struct BlockRemapContext {
    std::string                 inst_name;    // block instance name (or import alias)
    std::string                 import_alias;
    std::string                 layer_prefix; // evaluated layer prefix (e.g. "blk.0.") or template
    std::string                 sub_prefix;   // evaluated block sub-prefix (if any)
    std::vector<WeightMapEntry> mapping;      // block's mapping entries
};

std::string remap_block_member_name(const std::string&       raw,
                                    const std::string&       member_ident,
                                    const BlockRemapContext* ctx,
                                    const LoopVarStack&      active_loop_vars,
                                    int                      current_layer,
                                    const std::string&       call_prefix,
                                    bool                     is_cache) {
    if (!ctx) return raw;
    std::string out = raw;
    bool matched = false;

    for (const auto& m : ctx->mapping) {
        if (m.from == raw || (!member_ident.empty() && m.from == member_ident)) {
            out     = m.to;
            matched = true;
            break;
        }
    }
    if (!matched) {
        for (const auto& m : ctx->mapping) {
            if (!m.from.empty() && m.from.back() == '*') {
                const std::string pfx = m.from.substr(0, m.from.size() - 1);
                if (out.rfind(pfx, 0) == 0) {
                    const std::string rep = (!m.to.empty() && m.to.back() == '*')
                                                ? m.to.substr(0, m.to.size() - 1)
                                                : m.to;
                    out     = rep + out.substr(pfx.size());
                    matched = true;
                    break;
                }
            } else if (!m.from.empty() && m.from.back() == '.') {
                if (out.rfind(m.from, 0) == 0) {
                    out     = m.to + out.substr(m.from.size());
                    matched = true;
                    break;
                }
            }
        }
    }

    // Namespace unmapped caches by block instance name so sibling instances never collide
    if (is_cache && !matched && !ctx->inst_name.empty()) {
        out = ctx->inst_name + "." + out;
    }

    const std::string eff_sub_pfx   = substitute_loop_vars(ctx->sub_prefix, active_loop_vars, current_layer);
    const std::string eff_layer_pfx = substitute_loop_vars(ctx->layer_prefix, active_loop_vars, current_layer);
    const std::string eff_call_pfx  = substitute_loop_vars(call_prefix, active_loop_vars, current_layer);

    const bool used_prefix_placeholder = (out.find("{prefix}") != std::string::npos);
    if (used_prefix_placeholder) {
        const std::string comb = !eff_layer_pfx.empty()
                                     ? (eff_layer_pfx + eff_sub_pfx)
                                     : (!eff_sub_pfx.empty() ? eff_sub_pfx : eff_call_pfx);
        out = replace_all(std::move(out), "{prefix}", comb);
        out = substitute_loop_vars(std::move(out), active_loop_vars, current_layer);
        return out;
    }

    bool expanded_loop_var = false;
    out = substitute_loop_vars(std::move(out), active_loop_vars, current_layer, &expanded_loop_var);

    const bool is_abs_path = (matched && !out.empty() && out.front() == '/');

    // Step 2: Prepend `sub_prefix` if provided
    if (!eff_sub_pfx.empty() && !is_abs_path && !(matched && expanded_loop_var) &&
        out.rfind(eff_sub_pfx, 0) != 0) {
        out = eff_sub_pfx + out;
    }

    // Step 3: If declared inside `layer L[N]("layer_prefix")`, prepend `layer_prefix`
    //         (unless k2 already starts with `layer_prefix`)
    if (!eff_layer_pfx.empty() && !is_abs_path && out.rfind(eff_layer_pfx, 0) != 0) {
        out = eff_layer_pfx + out;
    }

    // Step 4: Optional runtime `call_prefix` on top-level blocks (e.g. `a.ffn(l)` or `ffn("res.{b}.")`)
    if (eff_layer_pfx.empty() && !eff_call_pfx.empty() && !is_abs_path &&
        !(matched && expanded_loop_var) && out.rfind(eff_call_pfx, 0) != 0) {
        out = eff_call_pfx + out;
    }

    return out;
}

class OomEvaluator {
public:
    OomEvaluator(const OomModule&         mod,
                 const ModelConfig&       cfg,
                 const TensorShapeMap&    shapes,
                 std::string              base_dir     = "",
                 std::vector<std::string> import_stack = {})
        : mod_(mod), cfg_(cfg), shapes_(shapes),
          base_dir_(std::move(base_dir)),
          import_stack_(std::move(import_stack)),
          owned_builder_(cfg.arch.empty()
                             ? (mod.arch_names.empty() ? "oom_model" : mod.arch_names.front())
                             : cfg.arch),
          builder_(owned_builder_),
          declared_caches_(owned_caches_) {}

    OomEvaluator(const OomModule&                       mod,
                 const ModelConfig&                     cfg,
                 const TensorShapeMap&                  shapes,
                 GraphBuilder&                          shared_builder,
                 std::vector<CachedVarDecl>&            shared_caches,
                 std::string                            base_dir,
                 std::vector<std::string>               import_stack,
                 const BlockRemapContext*               block_remap,
                 int                                    parent_layer_idx,
                 std::string                            call_prefix,
                 std::vector<ParamSpec>*                collect_params,
                 std::unordered_set<std::string>*       seen_params,
                 LoopVarStack                           active_loop_vars      = {},
                 std::unordered_map<std::string, RtVal> parent_arch_scalars   = {},
                 std::unordered_map<std::string, RtVal> call_scalar_overrides = {})
        : mod_(mod), cfg_(cfg), shapes_(shapes),
          base_dir_(std::move(base_dir)),
          import_stack_(std::move(import_stack)),
          owned_builder_("sub"),
          builder_(shared_builder),
          declared_caches_(shared_caches),
          is_sub_module_(true),
          block_remap_(block_remap),
          parent_layer_idx_(parent_layer_idx),
          call_prefix_(std::move(call_prefix)),
          active_loop_vars_(std::move(active_loop_vars)),
          parent_arch_scalars_(std::move(parent_arch_scalars)),
          call_scalar_overrides_(std::move(call_scalar_overrides)),
          collect_param_specs_(collect_params),
          seen_param_names_(seen_params) {}

    void set_param_collector(std::vector<ParamSpec>* out_params, std::unordered_set<std::string>* seen) {
        collect_param_specs_ = out_params;
        seen_param_names_    = seen;
    }

    std::string remap_weight_name(const std::string& raw, const std::string& member_ident = "") const {
        return remap_block_member_name(raw, member_ident, block_remap_, active_loop_vars_,
                                       parent_layer_idx_, call_prefix_, /*is_cache=*/false);
    }

    std::string remap_cache_name(const std::string& raw) const {
        return remap_block_member_name(raw, raw, block_remap_, active_loop_vars_,
                                       parent_layer_idx_, call_prefix_, /*is_cache=*/true);
    }

    bool load_imports(std::string& err) {
        namespace fs = std::filesystem;
        for (const auto& imp : mod_.imports) {
            std::string sub_src, resolved_id, disk_path;
            if (!resolve_oom_import(imp.path, base_dir_, sub_src, resolved_id, &disk_path)) {
                err = "Cannot resolve imported .oom file '" + imp.path + "'";
                return false;
            }
            if (std::find(import_stack_.begin(), import_stack_.end(), resolved_id) != import_stack_.end()) {
                err = "Circular import detected involving '" + imp.path + "'";
                return false;
            }
            OomModule sub_mod;
            std::vector<Diagnostic> pdiags;
            if (!parse_oom(sub_src, sub_mod, pdiags)) {
                err = "Failed to parse imported .oom file '" + imp.path + "':\n" +
                      format_oom_diagnostics_human(sub_src, pdiags, imp.path);
                return false;
            }
            ImportedModuleEntry entry;
            entry.decl        = imp;
            entry.mod         = std::move(sub_mod);
            entry.base_dir    = (disk_path.empty() || disk_path.rfind("virtual://", 0) == 0)
                                    ? base_dir_
                                    : fs::path(strip_vfs_scheme(disk_path)).parent_path().string();
            entry.resolved_id = std::move(resolved_id);
            imported_modules_[imp.alias] = std::move(entry);
        }
        return true;
    }

    bool eval_arch(std::vector<ParamSpec>* out_param_specs, std::string& err) {
        if (!load_imports(err)) return false;

        push_scope();
        RtVal cfg_v;
        cfg_v.kind = RtVal::Kind::Config;
        set_var(mod_.arch_fn.cfg_param, cfg_v);

        std::vector<const WeightDecl*> top_weights;
        for (const auto& st : mod_.arch_fn.body) {
            if (!st) continue;
            switch (st->kind) {
                case Stmt::Kind::Let: {
                    RtVal v = eval_expr(st->expr, err);
                    if (!err.empty()) return false;
                    set_var(st->name, v);
                    arch_members_[st->name] = v;
                    break;
                }
                case Stmt::Kind::Weight: {
                    const auto& wd = st->weight_decl;
                    RtVal tn = eval_expr(wd.tensor_name_expr, err);
                    if (!err.empty()) return false;
                    RtVal wv;
                    wv.kind        = RtVal::Kind::Weight;
                    wv.s_val       = remap_weight_name(tn.s_val, wd.name);
                    wv.is_optional = wd.is_optional;
                    set_var(wd.name, wv);
                    arch_members_[wd.name] = wv;
                    top_weights.push_back(&wd);
                    break;
                }
                case Stmt::Kind::Prefix: {
                    const auto& pd = st->prefix_decl;
                    RtVal pv = eval_expr(pd.prefix_expr, err);
                    if (!err.empty()) return false;
                    RtVal r;
                    r.kind  = RtVal::Kind::Prefix;
                    r.s_val = remap_weight_name(pv.s_val, pd.name);
                    set_var(pd.name, r);
                    arch_members_[pd.name] = r;
                    break;
                }
                case Stmt::Kind::Block: {
                    const auto& bd = st->block_decl;
                    std::string sub_pfx;
                    if (bd.prefix_expr) {
                        RtVal pv = eval_expr(bd.prefix_expr, err);
                        if (!err.empty()) return false;
                        sub_pfx = pv.s_val;
                    }
                    RtVal bv;
                    bv.kind             = RtVal::Kind::BlockInst;
                    bv.s_val            = bd.import_alias;
                    bv.block_decl       = &bd;
                    bv.block_sub_prefix = sub_pfx;
                    set_var(bd.name, bv);
                    arch_members_[bd.name] = bv;
                    arch_blocks_[bd.name]  = {&bd, sub_pfx, ""};
                    alias_to_blocks_[bd.import_alias].push_back({&bd, sub_pfx, ""});
                    break;
                }
                case Stmt::Kind::Cache: {
                    const auto& cd = st->cache_decl;
                    RtVal lv = eval_expr(cd.len_expr, err);
                    if (!err.empty()) return false;
                    const std::string resolved_cname = remap_cache_name(cd.name);
                    RtVal cv;
                    cv.kind        = RtVal::Kind::Cache;
                    cv.s_val       = resolved_cname;
                    cv.cache_mode  = cd.mode;
                    cv.cache_dtype = cd.dtype;
                    cv.cache_len   = static_cast<int>(lv.as_int());
                    set_var(cd.name, cv);
                    arch_members_[cd.name] = cv;
                    bool exists_cache = false;
                    for (const auto& dc : declared_caches_) {
                        if (dc.name == resolved_cname) { exists_cache = true; break; }
                    }
                    if (!exists_cache) {
                        declared_caches_.push_back(CachedVarDecl{resolved_cname, cv.cache_len, cd.dtype});
                    }
                    break;
                }
                case Stmt::Kind::Layer: {
                    const auto& ld = st->layer_decl;
                    RtVal cnt_v = eval_expr(ld.count_expr, err);
                    RtVal pfx_v = eval_expr(ld.prefix_expr, err);
                    if (!err.empty()) return false;
                    RtVal lg;
                    lg.kind         = RtVal::Kind::LayerGroup;
                    lg.layer_decl   = &ld;
                    lg.i_val        = cnt_v.as_int();
                    lg.layer_prefix = pfx_v.s_val;
                    set_var(ld.name, lg);
                    arch_members_[ld.name] = lg;
                    layer_groups_.push_back({&ld, static_cast<int>(cnt_v.as_int()), pfx_v.s_val});
                    for (const auto& bd : ld.blocks) {
                        std::string sub_pfx;
                        if (bd.prefix_expr) {
                            RtVal pv = eval_expr(bd.prefix_expr, err);
                            if (!err.empty()) return false;
                            sub_pfx = pv.s_val;
                        }
                        alias_to_blocks_[bd.import_alias].push_back({&bd, sub_pfx, pfx_v.s_val});
                    }
                    break;
                }
                default:
                    break;
            }
        }

        for (const WeightDecl* wd : top_weights) {
            if (!wd->fallback_weight.empty()) {
                auto fit = arch_members_.find(wd->fallback_weight);
                if (fit != arch_members_.end() && fit->second.kind == RtVal::Kind::Weight) {
                    arch_members_[wd->name].fallback_tensor_name = fit->second.s_val;
                    if (auto* v = lookup_var(wd->name)) {
                        v->fallback_tensor_name = fit->second.s_val;
                    }
                }
            }
        }

        std::vector<ParamSpec>* target_params = out_param_specs ? out_param_specs : collect_param_specs_;
        if (target_params) {
            if (out_param_specs && !is_sub_module_) {
                out_param_specs->clear();
            }
            auto emit_weight_spec = [&](const WeightDecl& wd, const std::string& resolved_name) -> bool {
                if (seen_param_names_ && seen_param_names_->count(resolved_name)) {
                    return true;
                }
                std::vector<int64_t> dims;
                for (const auto& de : wd.type.dims) {
                    int64_t d = 0;
                    if (de.is_wildcard) {
                        if (de.default_expr) {
                            RtVal dv = eval_expr(de.default_expr, err);
                            if (!err.empty()) return false;
                            d = dv.as_int();
                        }
                    } else if (de.expr) {
                        RtVal dv = eval_expr(de.expr, err);
                        if (!err.empty()) return false;
                        d = dv.as_int();
                    }
                    if (d <= 0) {
                        if (wd.is_optional) return true;
                        err = "Cannot resolve positive dimension for weight '" + resolved_name + "'";
                        return false;
                    }
                    dims.push_back(d);
                }
                ParamSpec ps;
                ps.name      = resolved_name;
                ps.shape     = std::move(dims);
                ps.dtype     = wd.type.dtype;
                if (wd.has_init) {
                    ps.init = wd.init_type;
                } else if (ps.shape.size() == 1) {
                    std::string low_n = resolved_name;
                    for (char& ch : low_n) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    if (low_n.size() >= 5 && low_n.compare(low_n.size() - 5, 5, ".bias") == 0) {
                        ps.init = InitType::Zeros;
                    } else if (low_n.find("norm") != std::string::npos || low_n.find("_ln") != std::string::npos ||
                               low_n.find(".ln") != std::string::npos || low_n == "ln1.weight" ||
                               low_n == "ln2.weight" || low_n.find("scale") != std::string::npos) {
                        ps.init = InitType::Ones;
                    } else {
                        ps.init = InitType::HeNormal;
                    }
                } else {
                    ps.init = InitType::HeNormal;
                }
                ps.trainable = !wd.is_frozen;
                if (seen_param_names_) seen_param_names_->insert(ps.name);
                target_params->push_back(std::move(ps));
                return true;
            };

            for (const WeightDecl* wd : top_weights) {
                if (!emit_weight_spec(*wd, arch_members_[wd->name].s_val)) return false;
            }
            for (const auto& lg : layer_groups_) {
                for (int l = 0; l < lg.count; ++l) {
                    const std::string pfx = replace_all(lg.prefix_pat, "{l}", std::to_string(l));
                    for (const auto& wd : lg.decl->weights) {
                        RtVal tn = eval_expr(wd.tensor_name_expr, err);
                        if (!err.empty()) return false;
                        if (!emit_weight_spec(wd, remap_weight_name(pfx + tn.s_val))) return false;
                    }
                }
            }
        }

        pop_scope();
        return true;
    }

    bool eval_train(CompiledTrainSpec& out_spec, std::string& err) {
        out_spec = CompiledTrainSpec{};
        if (!mod_.train_fn.present) {
            return true;
        }

        in_train_eval_ = true;
        push_scope();
        for (const auto& p : mod_.train_fn.params) {
            if (p.is_arch) {
                RtVal av;
                av.kind = RtVal::Kind::Arch;
                set_var(p.name, av);
            } else if (p.is_config) {
                RtVal cv;
                cv.kind = RtVal::Kind::Config;
                set_var(p.name, cv);
            }
        }

        returned_ = false;
        train_return_val_ = RtVal{};
        for (const auto& st : mod_.train_fn.body) {
            if (!eval_fwd_stmt(st, err)) {
                pop_scope();
                in_train_eval_ = false;
                return false;
            }
            if (returned_) break;
        }
        pop_scope();
        in_train_eval_ = false;

        if (!returned_ || train_return_val_.kind != RtVal::Kind::TrainSpec || !train_return_val_.train_spec) {
            err = "'fn train' finished without returning a TrainSpec";
            return false;
        }

        out_spec = *train_return_val_.train_spec;
        out_spec.present = true;

        // Validate runtime-evaluated fields (e.g. derived from cfg.int/cfg.str)
        if (out_spec.dataset_format.empty()) {
            err = "dataset() 'format' evaluated to an empty string";
            return false;
        }
        if (out_spec.epochs <= 0) {
            err = "train_spec() 'epochs' must be > 0, got " + std::to_string(out_spec.epochs);
            return false;
        }
        if (out_spec.batch_size <= 0) {
            err = "train_spec() 'batch_size' must be > 0, got " + std::to_string(out_spec.batch_size);
            return false;
        }
        if (out_spec.lr <= 0.0) {
            err = "optimizer() 'lr' must be > 0, got " + std::to_string(out_spec.lr);
            return false;
        }
        if (out_spec.optimizer_type != "adamw" && out_spec.optimizer_type != "sgd") {
            err = "Unknown optimizer type '" + out_spec.optimizer_type + "' (supported: \"adamw\", \"sgd\")";
            return false;
        }
        if (out_spec.loss_type != "cross_entropy" && out_spec.loss_type != "causal_lm" && out_spec.loss_type != "mse") {
            err = "Unknown loss type '" + out_spec.loss_type + "' (supported: \"cross_entropy\", \"causal_lm\", \"mse\")";
            return false;
        }
        return true;
    }

    bool eval_sub_forward(const std::string&                                  primary_slot,
                          const std::vector<std::string>&                     extra_slots,
                          const std::unordered_map<std::string, std::string>& named_slots,
                          RtVal&                                              out_val,
                          std::string&                                        err) {
        push_scope();
        size_t tensor_idx = 0;
        for (const auto& p : mod_.forward_fn.params) {
            if (p.is_arch) {
                RtVal av;
                av.kind = RtVal::Kind::Arch;
                set_var(p.name, av);
            } else {
                if (tensor_idx == 0) {
                    set_var(p.name, RtVal::make_slot(primary_slot));
                } else {
                    auto nit = named_slots.find(p.name);
                    if (nit != named_slots.end()) {
                        set_var(p.name, RtVal::make_slot(nit->second));
                    } else if (tensor_idx - 1 < extra_slots.size()) {
                        set_var(p.name, RtVal::make_slot(extra_slots[tensor_idx - 1]));
                    } else {
                        err = "Missing argument '" + p.name + "' for imported block '" +
                              (block_remap_ ? block_remap_->inst_name : "") + "'";
                        pop_scope();
                        return false;
                    }
                }
                ++tensor_idx;
            }
        }

        returned_ = false;
        sub_return_val_ = RtVal{};
        for (const auto& st : mod_.forward_fn.body) {
            if (!eval_fwd_stmt(st, err)) {
                pop_scope();
                return false;
            }
            if (returned_) break;
        }
        pop_scope();
        if (!returned_) {
            err = "Imported block '" + (block_remap_ ? block_remap_->inst_name : "") +
                  "' finished without returning a tensor";
            return false;
        }
        out_val = std::move(sub_return_val_);
        return true;
    }

    bool eval_optimize_fns(std::string& err) {
        moe_schedules_.clear();
        serving_schedule_ = LocalServingSchedule{};

        for (const auto& opt : mod_.optimize_fns) {
            push_scope();
            if (opt.schedule_kind == ScheduleKind::Moe) {
                active_moe_sched_ = LocalMoeSchedule{};
                active_moe_sched_->target_fn = opt.target_fn;
                for (const auto& p : opt.params) {
                    if (p.kind == OptimizeParam::Kind::MoeSchedule) {
                        RtVal sv;
                        sv.kind = RtVal::Kind::MoeSchedule;
                        set_var(p.name, sv);
                    } else if (p.kind == OptimizeParam::Kind::Arch) {
                        RtVal av;
                        av.kind = RtVal::Kind::Arch;
                        set_var(p.name, av);
                    }
                }
                for (const auto& st : opt.body) {
                    if (!eval_fwd_stmt(st, err)) {
                        active_moe_sched_.reset();
                        pop_scope();
                        return false;
                    }
                }
                moe_schedules_[opt.target_fn] = *active_moe_sched_;
                moe_schedule_list_.push_back(*active_moe_sched_);
                active_moe_sched_.reset();
            } else {
                serving_schedule_.enabled = true;
                active_serving_sched_ = &serving_schedule_;
                for (const auto& p : opt.params) {
                    if (p.kind == OptimizeParam::Kind::ServingSchedule) {
                        RtVal sv;
                        sv.kind = RtVal::Kind::ServingSchedule;
                        set_var(p.name, sv);
                    } else if (p.kind == OptimizeParam::Kind::Arch) {
                        RtVal av;
                        av.kind = RtVal::Kind::Arch;
                        set_var(p.name, av);
                    }
                }
                for (const auto& st : opt.body) {
                    if (!eval_fwd_stmt(st, err)) {
                        active_serving_sched_ = nullptr;
                        pop_scope();
                        return false;
                    }
                }
                active_serving_sched_ = nullptr;
            }
            pop_scope();
        }
        return true;
    }

    bool eval_forward(ModelIR& out_ir, std::string& err) {
        if (!mod_.optimize_fns.empty()) {
            if (!eval_optimize_fns(err)) return false;
        }

        push_scope();
        for (const auto& p : mod_.forward_fn.params) {
            if (p.is_arch) {
                RtVal av;
                av.kind = RtVal::Kind::Arch;
                set_var(p.name, av);
            }
        }

        auto try_eval_concrete_dim = [&](const DimExpr& de) -> int {
            if (de.is_ellipsis) return 0;
            const ExprPtr& expr = de.is_wildcard ? de.default_expr : de.expr;
            if (!expr) return 0;
            std::string tmp_err;
            RtVal v = eval_expr(expr, tmp_err);
            if (!tmp_err.empty()) return 0;
            if (v.kind == RtVal::Kind::Int || v.kind == RtVal::Kind::Float) {
                const int64_t iv = v.as_int();
                if (iv > 0 && iv <= 2147483647LL) return static_cast<int>(iv);
            }
            return 0;
        };

        bool bound_primary_input = false;
        for (const auto& p : mod_.forward_fn.params) {
            if (p.is_arch) continue;
            std::string slot_name = p.name;
            DType slot_dt = p.tensor_type.has_value() ? p.tensor_type->dtype : DType::F32;
            if (!bound_primary_input && p.tensor_type.has_value()) {
                bound_primary_input = true;
                const bool is_token = (slot_dt == DType::I32 || slot_dt == DType::I64);
                slot_name = is_token ? "tokens" : "inputs";
                if (!is_token && !p.tensor_type->dims.empty()) {
                    const int concrete_in = try_eval_concrete_dim(p.tensor_type->dims.back());
                    if (concrete_in > 0) {
                        builder_.ir.input_feature_dim = concrete_in;
                    }
                }
            }
            set_var(p.name, RtVal::make_slot(slot_name, slot_dt));
        }

        if (mod_.forward_fn.has_return_type && !mod_.forward_fn.return_type.dims.empty()) {
            const int concrete_out = try_eval_concrete_dim(mod_.forward_fn.return_type.dims.back());
            if (concrete_out > 0) {
                builder_.ir.output_feature_dim = concrete_out;
            }
        }

        returned_ = false;
        for (const auto& st : mod_.forward_fn.body) {
            if (!eval_fwd_stmt(st, err)) return false;
            if (returned_) break;
        }
        pop_scope();

        std::unordered_set<std::string> used_caches;
        for (const auto& op : builder_.ir.ops) {
            if (op.op == OpType::CACHE_APPEND || op.op == OpType::CACHE_RING || op.op == OpType::CACHE_SET) {
                if (!op.weight.empty()) used_caches.insert(op.weight);
            }
            for (const auto& cr : op.cache_refs) {
                if (!cr.empty()) used_caches.insert(cr);
            }
        }
        builder_.ir.cached_vars.clear();
        for (const auto& cd : declared_caches_) {
            if (used_caches.count(cd.name)) {
                builder_.ir.cached_vars.push_back(cd);
            }
        }

#ifdef LLMOO_HAS_SERVING_SCHEDULE
        for (const auto& ls : moe_schedule_list_) {
            MoeScheduleSpec ms;
            ms.target_fn        = ls.target_fn;
            ms.strategy         = ls.strategy;
            ms.block_m          = ls.block_m;
            ms.fuse_router_topk = ls.fuse_router_topk;
            ms.fuse_gate_up_act = ls.fuse_gate_up_act;
            ms.combine_epilogue = ls.combine_epilogue;
            builder_.ir.moe_schedules.push_back(std::move(ms));
        }
        if (serving_schedule_.enabled) {
            ServingScheduleSpec ss;
            ss.enabled            = true;
            ss.ragged_batch       = serving_schedule_.ragged_batch;
            ss.max_total_tokens   = serving_schedule_.max_total_tokens;
            ss.explicit_pos_ids   = serving_schedule_.explicit_pos_ids;
            ss.prefill_kernel     = serving_schedule_.prefill_kernel;
            ss.decode_kernel      = serving_schedule_.decode_kernel;
            ss.radix_prefix_cache = serving_schedule_.radix_prefix_cache;
            for (const auto& cs : serving_schedule_.cache_specs) {
                CacheVirtualSpec cvs;
                cvs.cache_name = cs.cache_name;
                if (cs.kind == 1)      cvs.kind = VirtualCacheKind::PagedAppend;
                else if (cs.kind == 2) cvs.kind = VirtualCacheKind::PagedRing;
                else if (cs.kind == 3) cvs.kind = VirtualCacheKind::SlotState;
                else                   cvs.kind = VirtualCacheKind::Direct;
                cvs.page_size           = cs.page_size;
                cvs.window              = cs.window;
                cvs.max_concurrent_seqs = cs.max_concurrent_seqs;
                ss.cache_specs.push_back(std::move(cvs));
            }
            builder_.ir.serving_schedule = std::move(ss);
        }
#endif

        out_ir = builder_.build();
        return true;
    }

private:
    struct LayerGroupMeta {
        const LayerDecl* decl = nullptr;
        int              count = 0;
        std::string      prefix_pat;
    };

    void push_scope() { scopes_.emplace_back(); }
    void pop_scope()  { if (!scopes_.empty()) scopes_.pop_back(); }

    void set_var(const std::string& name, RtVal val) {
        if (scopes_.empty()) push_scope();
        scopes_.back()[name] = std::move(val);
    }

    RtVal* lookup_var(const std::string& name) {
        for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
            auto f = it->find(name);
            if (f != it->end()) return &f->second;
        }
        return nullptr;
    }

    int count_slot_refs(const std::string& slot) const {
        if (slot.empty()) return 0;
        int cnt = 0;
        for (const auto& sc : scopes_) {
            for (const auto& kv : sc) {
                if (kv.second.kind == RtVal::Kind::Slot && kv.second.s_val == slot) ++cnt;
            }
        }
        return cnt;
    }

    std::string resolve_weight_for_op(const RtVal& wv, bool optional_empty_ok) const {
        if (wv.kind == RtVal::Kind::String) return wv.s_val;
        if (wv.kind != RtVal::Kind::Weight) return "";
        if (!shapes_.empty() && shapes_.count(wv.s_val) == 0) {
            if (!wv.fallback_tensor_name.empty() && shapes_.count(wv.fallback_tensor_name) > 0) {
                return wv.fallback_tensor_name;
            }
            if (optional_empty_ok && wv.is_optional) return "";
            if (!wv.fallback_tensor_name.empty()) return wv.fallback_tensor_name;
        }
        return wv.s_val;
    }

    bool eval_fwd_stmt(const StmtPtr& st, std::string& err) {
        if (!st) return true;
        switch (st->kind) {
            case Stmt::Kind::Let: {
                if (st->expr && st->expr->kind == Expr::Kind::Call && st->expr->str_val == "uninit") {
                    set_var(st->name, RtVal::make_slot(""));
                    return true;
                }
                RtVal v = eval_expr(st->expr, err);
                if (!err.empty()) return false;
                set_var(st->name, std::move(v));
                return true;
            }
            case Stmt::Kind::TupleLet: {
                RtVal v = eval_expr(st->expr, err);
                if (!err.empty()) return false;
                if (v.kind != RtVal::Kind::Tuple || v.tuple_vals.size() != st->tuple_names.size()) {
                    err = "Tuple destructuring mismatch at line " + std::to_string(st->span.line + 1);
                    return false;
                }
                for (size_t i = 0; i < st->tuple_names.size(); ++i) {
                    set_var(st->tuple_names[i], v.tuple_vals[i]);
                }
                return true;
            }
            case Stmt::Kind::Assign: {
                RtVal* existing = lookup_var(st->name);
                if (!existing) {
                    err = "Assignment to undeclared variable '" + st->name + "'";
                    return false;
                }

                if (!in_train_eval_ &&
                    existing->kind == RtVal::Kind::Slot && !existing->s_val.empty() &&
                    existing->s_val != "tokens" && existing->s_val != "inputs" &&
                    count_slot_refs(existing->s_val) == 1 &&
                    st->expr && st->expr->kind == Expr::Kind::Pipe &&
                    st->expr->rhs && st->expr->rhs->kind == Expr::Kind::Call &&
                    st->expr->rhs->str_val == "add" && st->expr->rhs->args.size() == 1) {
                    const std::string target_slot = existing->s_val;
                    RtVal lhs_v = eval_expr(st->expr->lhs, err);
                    if (!err.empty()) return false;
                    RtVal arg_v = eval_expr(st->expr->rhs->args[0].value, err);
                    if (!err.empty()) return false;

                    if (arg_v.kind == RtVal::Kind::Slot && arg_v.s_val == target_slot &&
                        lhs_v.kind == RtVal::Kind::Slot) {
                        builder_.emit({OpType::RESIDUAL_ADD, -1, target_slot, lhs_v.s_val, "", target_slot, "", "", "", {}});
                        return true;
                    }
                    if (lhs_v.kind == RtVal::Kind::Slot && lhs_v.s_val == target_slot &&
                        arg_v.kind == RtVal::Kind::Slot) {
                        builder_.emit({OpType::RESIDUAL_ADD, -1, target_slot, arg_v.s_val, "", target_slot, "", "", "", {}});
                        return true;
                    }
                    Slot out = builder_.temp_var();
                    builder_.emit({OpType::EW_ADD, -1, lhs_v.s_val, arg_v.s_val, "", out.name, "", "", "", {}});
                    *existing = RtVal::make_slot(out.name);
                    return true;
                }

                RtVal rhs = eval_expr(st->expr, err);
                if (!err.empty()) return false;

                if (!in_train_eval_ &&
                    existing->kind == RtVal::Kind::Slot && !existing->s_val.empty() &&
                    existing->s_val != "tokens" && existing->s_val != "inputs" &&
                    count_slot_refs(existing->s_val) == 1 &&
                    rhs.kind == RtVal::Kind::Slot && !builder_.ir.ops.empty()) {
                    auto& last_op = builder_.ir.ops.back();
                    const std::string target_slot = existing->s_val;
                    if (last_op.op == OpType::EW_ADD && last_op.out == rhs.s_val &&
                        (last_op.in0 == target_slot || last_op.in1 == target_slot)) {
                        const std::string branch_slot = (last_op.in0 == target_slot) ? last_op.in1 : last_op.in0;
                        last_op.op  = OpType::RESIDUAL_ADD;
                        last_op.in0 = target_slot;
                        last_op.in1 = branch_slot;
                        last_op.out = target_slot;
                        return true;
                    }
                }

                *existing = std::move(rhs);
                return true;
            }
            case Stmt::Kind::For: {
                RtVal sv = eval_expr(st->range_start, err);
                RtVal ev = eval_expr(st->range_end, err);
                if (!err.empty()) return false;
                const int64_t start = sv.as_int();
                const int64_t end   = ev.as_int();
                const int prev_layer = builder_.current_layer;
                for (int64_t i = start; i < end; ++i) {
                    if (!in_train_eval_) builder_.current_layer = static_cast<int>(i);
                    push_scope();
                    set_var(st->name, RtVal::make_int(i));
                    active_loop_vars_.push_back({st->name, i});
                    for (const auto& sub : st->body) {
                        if (!eval_fwd_stmt(sub, err)) {
                            active_loop_vars_.pop_back();
                            pop_scope();
                            builder_.current_layer = prev_layer;
                            return false;
                        }
                        if (returned_) break;
                    }
                    active_loop_vars_.pop_back();
                    pop_scope();
                    if (returned_) break;
                }
                builder_.current_layer = prev_layer;
                return true;
            }
            case Stmt::Kind::If: {
                RtVal cv = eval_expr(st->expr, err);
                if (!err.empty()) return false;
                const auto& branch = cv.b_val ? st->body : st->else_body;
                push_scope();
                for (const auto& sub : branch) {
                    if (!eval_fwd_stmt(sub, err)) {
                        pop_scope();
                        return false;
                    }
                    if (returned_) break;
                }
                pop_scope();
                return true;
            }
            case Stmt::Kind::Return: {
                RtVal rv = eval_expr(st->expr, err);
                if (!err.empty()) return false;
                if (in_train_eval_) {
                    train_return_val_ = std::move(rv);
                    returned_ = true;
                    return true;
                }
                if (rv.kind != RtVal::Kind::Slot || rv.s_val.empty()) {
                    err = "Return value of 'fn forward' must be an initialized tensor";
                    return false;
                }
                if (in_helper_call_) {
                    helper_return_val_ = std::move(rv);
                    returned_ = true;
                    return true;
                }
                if (is_sub_module_) {
                    sub_return_val_ = std::move(rv);
                    returned_ = true;
                    return true;
                }
                if (rv.s_val != "logits") {
                    if (!builder_.ir.ops.empty() &&
                        builder_.ir.ops.back().out == rv.s_val &&
                        builder_.ir.ops.back().op != OpType::RESIDUAL_ADD &&
                        builder_.ir.ops.back().op != OpType::HC_INJECT) {
                        builder_.ir.ops.back().out = "logits";
                    } else {
                        OpNode cp{OpType::SCALE, -1, rv.s_val, "", "", "logits", "", "", "", {}};
                        cp.attr.scale = 1.0f;
                        builder_.emit(std::move(cp));
                    }
                }
                returned_ = true;
                return true;
            }
            case Stmt::Kind::ExprStmt: {
                (void)eval_expr(st->expr, err);
                return err.empty();
            }
            default:
                return true;
        }
    }

    RtVal eval_expr(const ExprPtr& e, std::string& err) {
        if (!e) return {};
        switch (e->kind) {
            case Expr::Kind::IntLit:    return RtVal::make_int(e->int_val);
            case Expr::Kind::FloatLit:  return RtVal::make_float(e->float_val);
            case Expr::Kind::BoolLit:   return RtVal::make_bool(e->bool_val);
            case Expr::Kind::StringLit: return RtVal::make_str(e->str_val);
            case Expr::Kind::ListLit: {
                RtVal r;
                if (e->elements.empty()) {
                    r.kind = RtVal::Kind::StrList;
                    return r;
                }
                std::vector<RtVal> elems;
                elems.reserve(e->elements.size());
                bool any_str = false, any_flt = false;
                for (const auto& el : e->elements) {
                    RtVal ev = eval_expr(el, err);
                    if (!err.empty()) return {};
                    if (ev.kind == RtVal::Kind::String) any_str = true;
                    if (ev.kind == RtVal::Kind::Float) any_flt = true;
                    elems.push_back(std::move(ev));
                }
                if (any_str) {
                    r.kind = RtVal::Kind::StrList;
                    for (const auto& ev : elems) r.slist.push_back(ev.s_val);
                } else if (any_flt) {
                    r.kind = RtVal::Kind::FloatList;
                    for (const auto& ev : elems) r.flist.push_back(ev.as_double());
                } else {
                    r.kind = RtVal::Kind::IntList;
                    for (const auto& ev : elems) r.ilist.push_back(ev.as_int());
                }
                return r;
            }
            case Expr::Kind::Ident: {
                if (auto* v = lookup_var(e->str_val)) return *v;
                err = "Undefined variable '" + e->str_val + "'";
                return {};
            }
            case Expr::Kind::Member: {
                RtVal base = eval_expr(e->lhs, err);
                if (!err.empty()) return {};
                if (base.kind == RtVal::Kind::Arch) {
                    auto it = arch_members_.find(e->str_val);
                    if (it == arch_members_.end()) {
                        err = "Unknown arch member '" + e->str_val + "'";
                        return {};
                    }
                    return it->second;
                }
                if (base.kind == RtVal::Kind::LayerInst && base.layer_decl) {
                    for (const auto& wd : base.layer_decl->weights) {
                        if (wd.name == e->str_val) {
                            RtVal tn = eval_expr(wd.tensor_name_expr, err);
                            if (!err.empty()) return {};
                            RtVal wv;
                            wv.kind        = RtVal::Kind::Weight;
                            wv.s_val       = remap_weight_name(base.layer_prefix + tn.s_val);
                            wv.is_optional = wd.is_optional;
                            if (!wd.fallback_weight.empty()) {
                                bool found_fb = false;
                                for (const auto& fb_w : base.layer_decl->weights) {
                                    if (fb_w.name == wd.fallback_weight) {
                                        RtVal ftn = eval_expr(fb_w.tensor_name_expr, err);
                                        if (!err.empty()) return {};
                                        wv.fallback_tensor_name = remap_weight_name(base.layer_prefix + ftn.s_val);
                                        found_fb = true;
                                        break;
                                    }
                                }
                                if (!found_fb) {
                                    auto ait = arch_members_.find(wd.fallback_weight);
                                    if (ait != arch_members_.end() && ait->second.kind == RtVal::Kind::Weight) {
                                        wv.fallback_tensor_name = ait->second.s_val;
                                    }
                                }
                            }
                            return wv;
                        }
                    }
                    for (const auto& pd : base.layer_decl->prefixes) {
                        if (pd.name == e->str_val) {
                            RtVal pv = eval_expr(pd.prefix_expr, err);
                            if (!err.empty()) return {};
                            RtVal r;
                            r.kind  = RtVal::Kind::Prefix;
                            r.s_val = remap_weight_name(base.layer_prefix + pv.s_val, pd.name);
                            return r;
                        }
                    }
                    for (const auto& bd : base.layer_decl->blocks) {
                        if (bd.name == e->str_val) {
                            std::string sub_pfx;
                            if (bd.prefix_expr) {
                                RtVal pv = eval_expr(bd.prefix_expr, err);
                                if (!err.empty()) return {};
                                sub_pfx = pv.s_val;
                            }
                            RtVal bv;
                            bv.kind             = RtVal::Kind::BlockInst;
                            bv.s_val            = bd.import_alias;
                            bv.block_decl       = &bd;
                            bv.block_sub_prefix = sub_pfx;
                            bv.layer_prefix     = base.layer_prefix;
                            bv.layer_idx        = base.layer_idx;
                            return bv;
                        }
                    }
                    err = "Layer '" + base.layer_decl->name + "' has no member '" + e->str_val + "'";
                    return {};
                }
                err = "Cannot access member '." + e->str_val + "'";
                return {};
            }
            case Expr::Kind::Index: {
                RtVal base = eval_expr(e->lhs, err);
                RtVal idx  = eval_expr(e->rhs, err);
                if (!err.empty()) return {};
                const int64_t i = idx.as_int();
                if (base.kind == RtVal::Kind::LayerGroup) {
                    RtVal li;
                    li.kind         = RtVal::Kind::LayerInst;
                    li.layer_decl   = base.layer_decl;
                    li.layer_idx    = static_cast<int>(i);
                    li.layer_prefix = replace_all(base.layer_prefix, "{l}", std::to_string(i));
                    return li;
                }
                if (base.kind == RtVal::Kind::IntList) {
                    if (i < 0 || static_cast<size_t>(i) >= base.ilist.size()) return RtVal::make_int(0);
                    return RtVal::make_int(base.ilist[static_cast<size_t>(i)]);
                }
                if (base.kind == RtVal::Kind::FloatList) {
                    if (i < 0 || static_cast<size_t>(i) >= base.flist.size()) return RtVal::make_float(0.0);
                    return RtVal::make_float(base.flist[static_cast<size_t>(i)]);
                }
                if (base.kind == RtVal::Kind::StrList) {
                    if (i < 0 || static_cast<size_t>(i) >= base.slist.size()) return RtVal::make_str("");
                    return RtVal::make_str(base.slist[static_cast<size_t>(i)]);
                }
                err = "Indexing unsupported value";
                return {};
            }
            case Expr::Kind::Unary: {
                RtVal sub = eval_expr(e->lhs, err);
                if (!err.empty()) return {};
                if (e->op == TokenKind::Bang)  return RtVal::make_bool(!sub.b_val);
                if (e->op == TokenKind::Minus) {
                    if (sub.kind == RtVal::Kind::Slot) {
                        Slot out = builder_.temp_var();
#ifdef LLMOO_HAS_EXTENDED_OPS
                        builder_.emit({OpType::NEG, -1, sub.s_val, "", "", out.name, "", "", "", {}});
#else
                        OpNode n{OpType::SCALE, -1, sub.s_val, "", "", out.name, "", "", "", {}};
                        n.attr.scale = -1.0f;
                        builder_.emit(std::move(n));
#endif
                        return RtVal::make_slot(out.name);
                    }
                    if (sub.kind == RtVal::Kind::Float) return RtVal::make_float(-sub.f_val);
                    return RtVal::make_int(-sub.i_val);
                }
                return sub;
            }
            case Expr::Kind::Binary: {
                if (e->op == TokenKind::AmpAmp) {
                    RtVal l = eval_expr(e->lhs, err);
                    if (!err.empty() || !l.b_val) return RtVal::make_bool(false);
                    RtVal r = eval_expr(e->rhs, err);
                    return RtVal::make_bool(r.b_val);
                }
                if (e->op == TokenKind::BarBar) {
                    RtVal l = eval_expr(e->lhs, err);
                    if (!err.empty() || l.b_val) return RtVal::make_bool(true);
                    RtVal r = eval_expr(e->rhs, err);
                    return RtVal::make_bool(r.b_val);
                }
                RtVal l = eval_expr(e->lhs, err);
                RtVal r = eval_expr(e->rhs, err);
                if (!err.empty()) return {};
                // Infix tensor arithmetic (`+`, `-`, `*`, `/`)
                if ((e->op == TokenKind::Plus || e->op == TokenKind::Minus ||
                     e->op == TokenKind::Star || e->op == TokenKind::Slash) &&
                    (l.kind == RtVal::Kind::Slot || r.kind == RtVal::Kind::Slot)) {
                    auto is_scalar_v = [](const RtVal& v) {
                        return v.kind == RtVal::Kind::Int || v.kind == RtVal::Kind::Float;
                    };
                    if (l.kind == RtVal::Kind::Slot && r.kind == RtVal::Kind::Slot) {
                        Slot out = builder_.temp_var();
                        if (e->op == TokenKind::Plus) {
                            builder_.emit({OpType::EW_ADD, -1, l.s_val, r.s_val, "", out.name, "", "", "", {}});
                            return RtVal::make_slot(out.name);
                        }
                        if (e->op == TokenKind::Star) {
                            builder_.emit({OpType::EW_MUL, -1, l.s_val, r.s_val, "", out.name, "", "", "", {}});
                            return RtVal::make_slot(out.name);
                        }
#ifdef LLMOO_HAS_EXTENDED_OPS
                        if (e->op == TokenKind::Minus) {
                            builder_.emit({OpType::EW_SUB, -1, l.s_val, r.s_val, "", out.name, "", "", "", {}});
                            return RtVal::make_slot(out.name);
                        }
                        if (e->op == TokenKind::Slash) {
                            builder_.emit({OpType::EW_DIV, -1, l.s_val, r.s_val, "", out.name, "", "", "", {}});
                            return RtVal::make_slot(out.name);
                        }
#else
                        err = "Infix tensor '-' / '/' requires LLMOO_HAS_EXTENDED_OPS";
                        return {};
#endif
                    }
                    // Tensor op 1D Weight (either operand order)
                    if ((l.kind == RtVal::Kind::Slot && r.kind == RtVal::Kind::Weight) ||
                        (l.kind == RtVal::Kind::Weight && r.kind == RtVal::Kind::Slot)) {
                        const bool w_on_rhs = (r.kind == RtVal::Kind::Weight);
                        const std::string t_slot = w_on_rhs ? l.s_val : r.s_val;
                        const std::string w_name = resolve_weight_for_op(w_on_rhs ? r : l, false);
                        Slot out = builder_.temp_var();
                        if (e->op == TokenKind::Plus) {
                            builder_.emit({OpType::EW_ADD, -1, t_slot, "", "", out.name, w_name, "", "", {}});
                            return RtVal::make_slot(out.name);
                        }
                        if (e->op == TokenKind::Star) {
                            builder_.emit({OpType::EW_MUL, -1, t_slot, "", "", out.name, w_name, "", "", {}});
                            return RtVal::make_slot(out.name);
                        }
#ifdef LLMOO_HAS_EXTENDED_OPS
                        if (e->op == TokenKind::Minus) {
                            if (w_on_rhs) {
                                builder_.emit({OpType::EW_SUB, -1, t_slot, "", "", out.name, w_name, "", "", {}});
                            } else {
                                Slot neg_s = builder_.temp_var();
                                builder_.emit({OpType::NEG, -1, t_slot, "", "", neg_s.name, "", "", "", {}});
                                builder_.emit({OpType::EW_ADD, -1, neg_s.name, "", "", out.name, w_name, "", "", {}});
                            }
                            return RtVal::make_slot(out.name);
                        }
                        if (e->op == TokenKind::Slash && w_on_rhs) {
                            builder_.emit({OpType::EW_DIV, -1, t_slot, "", "", out.name, w_name, "", "", {}});
                            return RtVal::make_slot(out.name);
                        }
#endif
                        err = "Unsupported tensor/weight binary operator";
                        return {};
                    }
                    // Tensor op scalar (either operand order)
                    if ((l.kind == RtVal::Kind::Slot && is_scalar_v(r)) ||
                        (is_scalar_v(l) && r.kind == RtVal::Kind::Slot)) {
                        const bool s_on_rhs = is_scalar_v(r);
                        const std::string t_slot = s_on_rhs ? l.s_val : r.s_val;
                        const double sval = s_on_rhs ? r.as_double() : l.as_double();
                        Slot out = builder_.temp_var();
                        if (e->op == TokenKind::Star) {
                            OpNode n{OpType::SCALE, -1, t_slot, "", "", out.name, "", "", "", {}};
                            n.attr.scale = static_cast<float>(sval);
                            builder_.emit(std::move(n));
                            return RtVal::make_slot(out.name);
                        }
                        if (e->op == TokenKind::Slash && s_on_rhs) {
                            OpNode n{OpType::SCALE, -1, t_slot, "", "", out.name, "", "", "", {}};
                            n.attr.scale = (sval != 0.0) ? static_cast<float>(1.0 / sval) : 0.0f;
                            builder_.emit(std::move(n));
                            return RtVal::make_slot(out.name);
                        }
#ifdef LLMOO_HAS_EXTENDED_OPS
                        if (e->op == TokenKind::Plus) {
                            OpNode n{OpType::ADD_SCALAR, -1, t_slot, "", "", out.name, "", "", "", {}};
                            n.attr.scalar = static_cast<float>(sval);
                            builder_.emit(std::move(n));
                            return RtVal::make_slot(out.name);
                        }
                        if (e->op == TokenKind::Minus) {
                            if (s_on_rhs) {
                                OpNode n{OpType::ADD_SCALAR, -1, t_slot, "", "", out.name, "", "", "", {}};
                                n.attr.scalar = static_cast<float>(-sval);
                                builder_.emit(std::move(n));
                            } else {
                                Slot neg_s = builder_.temp_var();
                                builder_.emit({OpType::NEG, -1, t_slot, "", "", neg_s.name, "", "", "", {}});
                                OpNode n{OpType::ADD_SCALAR, -1, neg_s.name, "", "", out.name, "", "", "", {}};
                                n.attr.scalar = static_cast<float>(sval);
                                builder_.emit(std::move(n));
                            }
                            return RtVal::make_slot(out.name);
                        }
#else
                        err = "Tensor + scalar / - scalar requires LLMOO_HAS_EXTENDED_OPS";
                        return {};
#endif
                    }
                }
                if (e->op == TokenKind::EqEq || e->op == TokenKind::BangEq) {
                    bool eq = false;
                    if (l.kind == RtVal::Kind::String && r.kind == RtVal::Kind::String) eq = (l.s_val == r.s_val);
                    else if (l.kind == RtVal::Kind::Bool && r.kind == RtVal::Kind::Bool) eq = (l.b_val == r.b_val);
                    else eq = (l.as_double() == r.as_double());
                    return RtVal::make_bool(e->op == TokenKind::EqEq ? eq : !eq);
                }
                if (e->op == TokenKind::Lt)   return RtVal::make_bool(l.as_double() < r.as_double());
                if (e->op == TokenKind::LtEq) return RtVal::make_bool(l.as_double() <= r.as_double());
                if (e->op == TokenKind::Gt)   return RtVal::make_bool(l.as_double() > r.as_double());
                if (e->op == TokenKind::GtEq) return RtVal::make_bool(l.as_double() >= r.as_double());
                if (e->op == TokenKind::Plus && l.kind == RtVal::Kind::String && r.kind == RtVal::Kind::String) {
                    return RtVal::make_str(l.s_val + r.s_val);
                }
                const bool is_flt = (l.kind == RtVal::Kind::Float || r.kind == RtVal::Kind::Float);
                if (is_flt) {
                    double a = l.as_double(), b = r.as_double();
                    switch (e->op) {
                        case TokenKind::Plus:  return RtVal::make_float(a + b);
                        case TokenKind::Minus: return RtVal::make_float(a - b);
                        case TokenKind::Star:  return RtVal::make_float(a * b);
                        case TokenKind::Slash: return RtVal::make_float(b != 0.0 ? a / b : 0.0);
                        default: break;
                    }
                } else {
                    int64_t a = l.as_int(), b = r.as_int();
                    switch (e->op) {
                        case TokenKind::Plus:    return RtVal::make_int(a + b);
                        case TokenKind::Minus:   return RtVal::make_int(a - b);
                        case TokenKind::Star:    return RtVal::make_int(a * b);
                        case TokenKind::Slash:   return RtVal::make_int(b != 0 ? a / b : 0);
                        case TokenKind::Percent: return RtVal::make_int(b != 0 ? a % b : 0);
                        default: break;
                    }
                }
                return {};
            }
            case Expr::Kind::Ternary: {
                RtVal cv = eval_expr(e->cond, err);
                if (!err.empty()) return {};
                return cv.b_val ? eval_expr(e->lhs, err) : eval_expr(e->rhs, err);
            }
            case Expr::Kind::Call: {
                return eval_call(e, err);
            }
            case Expr::Kind::Pipe: {
                RtVal lhs_v = eval_expr(e->lhs, err);
                if (!err.empty()) return {};
                return eval_pipe_op(lhs_v, e->rhs, err);
            }
        }
        return {};
    }

    static TrainAttrValue rtval_to_train_attr(const RtVal& v) {
        switch (v.kind) {
            case RtVal::Kind::String: return TrainAttrValue(v.s_val);
            case RtVal::Kind::Int:    return TrainAttrValue(v.i_val);
            case RtVal::Kind::Float:  return TrainAttrValue(v.f_val);
            case RtVal::Kind::Bool:   return TrainAttrValue(v.b_val);
            case RtVal::Kind::StrList:
                return TrainAttrValue(v.slist);
            case RtVal::Kind::IntList: {
                std::vector<std::string> out;
                out.reserve(v.ilist.size());
                for (int64_t x : v.ilist) out.push_back(std::to_string(x));
                return TrainAttrValue(std::move(out));
            }
            case RtVal::Kind::FloatList: {
                std::vector<std::string> out;
                out.reserve(v.flist.size());
                for (double x : v.flist) out.push_back(format_double_compact(x));
                return TrainAttrValue(std::move(out));
            }
            default:
                return TrainAttrValue(std::string{});
        }
    }

    RtVal eval_call(const ExprPtr& call, std::string& err) {
        if (call->lhs && call->lhs->kind == Expr::Kind::Member) {
            RtVal obj = eval_expr(call->lhs->lhs, err);
            if (!err.empty()) return {};
            const std::string& m = call->lhs->str_val;

            if (obj.kind == RtVal::Kind::Config) {
                RtVal key = call->args.empty() ? RtVal::make_str("") : eval_expr(call->args[0].value, err);
                if (!err.empty()) return {};

                // Priority order for imported submodules:
                // 1) Call-site named scalar overrides
                // 2) Parent `fn arch` `let` scalar bindings
                // 3) Model metadata `Config` (`cfg_`)
                // 4) Submodule fallback default
                auto lookup_scoped = [&](const std::string& k) -> const RtVal* {
                    if (auto it = call_scalar_overrides_.find(k); it != call_scalar_overrides_.end()) {
                        return &it->second;
                    }
                    if (auto it = parent_arch_scalars_.find(k); it != parent_arch_scalars_.end()) {
                        return &it->second;
                    }
                    return nullptr;
                };

                if (m == "has") {
                    return RtVal::make_bool(lookup_scoped(key.s_val) != nullptr || cfg_.has(key.s_val));
                }
                if (m == "int") {
                    int64_t def = (call->args.size() >= 2) ? eval_expr(call->args[1].value, err).as_int() : 0;
                    if (!err.empty()) return {};
                    if (const RtVal* ov = lookup_scoped(key.s_val);
                        ov && (ov->kind == RtVal::Kind::Int || ov->kind == RtVal::Kind::Bool)) {
                        return RtVal::make_int(ov->as_int());
                    }
                    int64_t val = cfg_.get_i64(key.s_val, def);
                    return RtVal::make_int(val);
                }
                if (m == "float") {
                    double def = (call->args.size() >= 2) ? eval_expr(call->args[1].value, err).as_double() : 0.0;
                    if (!err.empty()) return {};
                    if (const RtVal* ov = lookup_scoped(key.s_val);
                        ov && (ov->kind == RtVal::Kind::Float || ov->kind == RtVal::Kind::Int)) {
                        return RtVal::make_float(ov->as_double());
                    }
                    return RtVal::make_float(cfg_.get_double(key.s_val, def));
                }
                if (m == "bool") {
                    bool def = (call->args.size() >= 2) ? eval_expr(call->args[1].value, err).b_val : false;
                    if (!err.empty()) return {};
                    if (const RtVal* ov = lookup_scoped(key.s_val); ov && ov->kind == RtVal::Kind::Bool) {
                        return RtVal::make_bool(ov->b_val);
                    }
                    return RtVal::make_bool(cfg_.get_bool(key.s_val, def));
                }
                if (m == "str") {
                    std::string def = (call->args.size() >= 2) ? eval_expr(call->args[1].value, err).s_val : "";
                    if (!err.empty()) return {};
                    if (const RtVal* ov = lookup_scoped(key.s_val); ov && ov->kind == RtVal::Kind::String) {
                        return RtVal::make_str(ov->s_val);
                    }
                    return RtVal::make_str(cfg_.get_str(key.s_val, def));
                }
                if (m == "int_list") {
                    if (const RtVal* ov = lookup_scoped(key.s_val); ov && ov->kind == RtVal::Kind::IntList) {
                        return *ov;
                    }
                    RtVal r;
                    r.kind = RtVal::Kind::IntList;
                    for (int x : cfg_.get_int_vec(key.s_val)) r.ilist.push_back(x);
                    return r;
                }
                if (m == "str_list") {
                    if (const RtVal* ov = lookup_scoped(key.s_val); ov && ov->kind == RtVal::Kind::StrList) {
                        return *ov;
                    }
                    RtVal r;
                    r.kind = RtVal::Kind::StrList;
                    r.slist = cfg_.get_str_vec(key.s_val);
                    return r;
                }
            }
            if (obj.kind == RtVal::Kind::IntList) {
                if (m == "len") return RtVal::make_int(static_cast<int64_t>(obj.ilist.size()));
                if (m == "contains" && !call->args.empty()) {
                    int64_t needle = eval_expr(call->args[0].value, err).as_int();
                    return RtVal::make_bool(std::find(obj.ilist.begin(), obj.ilist.end(), needle) != obj.ilist.end());
                }
            }
            if (obj.kind == RtVal::Kind::FloatList) {
                if (m == "len") return RtVal::make_int(static_cast<int64_t>(obj.flist.size()));
                if (m == "contains" && !call->args.empty()) {
                    double needle = eval_expr(call->args[0].value, err).as_double();
                    return RtVal::make_bool(std::find(obj.flist.begin(), obj.flist.end(), needle) != obj.flist.end());
                }
            }
            if (obj.kind == RtVal::Kind::MoeSchedule && active_moe_sched_.has_value()) {
                if (m == "strategy" && !call->args.empty()) {
                    RtVal v = eval_expr(call->args[0].value, err);
                    if (!err.empty()) return {};
                    active_moe_sched_->strategy = v.s_val;
                    return {};
                }
                if (m == "tile_align" && !call->args.empty()) {
                    RtVal v = eval_expr(call->args[0].value, err);
                    if (!err.empty()) return {};
                    active_moe_sched_->block_m = std::max(1, static_cast<int>(v.as_int()));
                    return {};
                }
                if (m == "fuse_router_topk") {
                    bool en = true;
                    if (!call->args.empty()) {
                        RtVal v = eval_expr(call->args[0].value, err);
                        if (!err.empty()) return {};
                        en = v.b_val;
                    }
                    active_moe_sched_->fuse_router_topk = en;
                    return {};
                }
                if (m == "fuse_gate_up_act") {
                    bool en = true;
                    if (!call->args.empty()) {
                        RtVal v = eval_expr(call->args[0].value, err);
                        if (!err.empty()) return {};
                        en = v.b_val;
                    }
                    active_moe_sched_->fuse_gate_up_act = en;
                    return {};
                }
                if (m == "combine_epilogue" && !call->args.empty()) {
                    RtVal v = eval_expr(call->args[0].value, err);
                    if (!err.empty()) return {};
                    active_moe_sched_->combine_epilogue = v.s_val;
                    return {};
                }
                err = "Unsupported MoeSchedule method '." + m + "()'";
                return {};
            }
            if (obj.kind == RtVal::Kind::ServingSchedule && active_serving_sched_ != nullptr) {
                if (m == "ragged_batch") {
                    active_serving_sched_->ragged_batch = true;
                    for (const auto& a : call->args) {
                        RtVal av = eval_expr(a.value, err);
                        if (!err.empty()) return {};
                        if (a.name == "flatten")               active_serving_sched_->ragged_batch     = av.b_val;
                        else if (a.name == "max_total_tokens") active_serving_sched_->max_total_tokens = std::max(1, static_cast<int>(av.as_int()));
                        else if (a.name == "explicit_pos_ids") active_serving_sched_->explicit_pos_ids = av.b_val;
                    }
                    return {};
                }
                if (m == "page_cache") {
                    int page_size = 16;
                    std::vector<RtVal> caches;
                    for (const auto& a : call->args) {
                        RtVal av = eval_expr(a.value, err);
                        if (!err.empty()) return {};
                        if (a.name == "page_size") page_size = std::max(1, static_cast<int>(av.as_int()));
                        else if (a.name.empty())   caches.push_back(std::move(av));
                    }
                    for (const auto& c : caches) {
                        if (c.kind != RtVal::Kind::Cache || c.cache_mode != CacheMode::Append) {
                            err = "E060: s.page_cache() requires an Append cache";
                            return {};
                        }
                        active_serving_sched_->cache_specs.push_back({c.s_val, 1 /*PagedAppend*/, page_size, 0, 256});
                    }
                    return {};
                }
                if (m == "page_ring_cache") {
                    int page_size = 16;
                    int window    = 0;
                    std::vector<RtVal> caches;
                    for (const auto& a : call->args) {
                        RtVal av = eval_expr(a.value, err);
                        if (!err.empty()) return {};
                        if (a.name == "page_size")   page_size = std::max(1, static_cast<int>(av.as_int()));
                        else if (a.name == "window") window    = static_cast<int>(av.as_int());
                        else if (a.name.empty())     caches.push_back(std::move(av));
                    }
                    for (const auto& c : caches) {
                        if (c.kind != RtVal::Kind::Cache || c.cache_mode != CacheMode::Ring) {
                            err = "E060: s.page_ring_cache() requires a Ring cache";
                            return {};
                        }
                        int eff_win = (window > 0) ? window : c.cache_len;
                        active_serving_sched_->cache_specs.push_back({c.s_val, 2 /*PagedRing*/, page_size, eff_win, 256});
                    }
                    return {};
                }
                if (m == "slot_state_cache") {
                    int max_seqs = 256;
                    std::vector<RtVal> caches;
                    for (const auto& a : call->args) {
                        RtVal av = eval_expr(a.value, err);
                        if (!err.empty()) return {};
                        if (a.name == "max_concurrent_seqs") max_seqs = std::max(1, static_cast<int>(av.as_int()));
                        else if (a.name.empty())             caches.push_back(std::move(av));
                    }
                    for (const auto& c : caches) {
                        if (c.kind != RtVal::Kind::Cache ||
                            (c.cache_mode != CacheMode::Set && c.cache_mode != CacheMode::Ring)) {
                            err = "E060: s.slot_state_cache() requires a Set or Ring cache";
                            return {};
                        }
                        active_serving_sched_->cache_specs.push_back({c.s_val, 3 /*SlotState*/, 16, c.cache_len, max_seqs});
                    }
                    return {};
                }
                if (m == "attention_kernel") {
                    for (const auto& a : call->args) {
                        RtVal av = eval_expr(a.value, err);
                        if (!err.empty()) return {};
                        if (a.name == "prefill")                 active_serving_sched_->prefill_kernel     = av.s_val;
                        else if (a.name == "decode")             active_serving_sched_->decode_kernel      = av.s_val;
                        else if (a.name == "radix_prefix_cache") active_serving_sched_->radix_prefix_cache = av.b_val;
                    }
                    return {};
                }
                err = "Unsupported ServingSchedule method '." + m + "()'";
                return {};
            }
            if (obj.kind == RtVal::Kind::StrList) {
                if (m == "len") return RtVal::make_int(static_cast<int64_t>(obj.slist.size()));
                if (m == "contains" && !call->args.empty()) {
                    std::string needle = eval_expr(call->args[0].value, err).s_val;
                    return RtVal::make_bool(std::find(obj.slist.begin(), obj.slist.end(), needle) != obj.slist.end());
                }
            }
            err = "Unsupported method call '." + m + "()'";
            return {};
        }

        const std::string& fn = call->str_val;

        // Training specification constructors inside `fn train`
        if (fn == "dataset") {
            auto ds = std::make_shared<DatasetSpecVal>();
            size_t pos_idx = 0;
            for (const auto& a : call->args) {
                RtVal av = eval_expr(a.value, err);
                if (!err.empty()) return {};
                std::string key = a.name;
                if (key.empty() && pos_idx == 0) key = "format";
                ++pos_idx;
                if (key == "format") {
                    ds->format = av.s_val;
                } else if (!key.empty()) {
                    ds->attrs[key] = rtval_to_train_attr(av);
                }
            }
            RtVal r;
            r.kind = RtVal::Kind::DatasetSpec;
            r.dataset_spec = std::move(ds);
            return r;
        }
        if (fn == "optimizer") {
            auto opt = std::make_shared<OptimizerSpecVal>();
            size_t pos_idx = 0;
            for (const auto& a : call->args) {
                RtVal av = eval_expr(a.value, err);
                if (!err.empty()) return {};
                std::string key = a.name;
                if (key.empty() && pos_idx == 0) key = "type";
                ++pos_idx;
                if (key == "type")              opt->type         = av.s_val;
                else if (key == "lr")           opt->lr           = av.as_double();
                else if (key == "weight_decay") opt->weight_decay = av.as_double();
                else if (key == "beta1")        opt->beta1        = av.as_double();
                else if (key == "beta2")        opt->beta2        = av.as_double();
                else if (key == "grad_clip")    opt->grad_clip    = av.as_double();
                else if (key == "schedule")     opt->schedule     = av.s_val;
                else if (key == "warmup_steps") opt->warmup_steps = static_cast<int>(av.as_int());
            }
            RtVal r;
            r.kind = RtVal::Kind::OptimizerSpec;
            r.optimizer_spec = std::move(opt);
            return r;
        }
        if (fn == "checkpoint") {
            auto ckpt = std::make_shared<CheckpointSpecVal>();
            size_t pos_idx = 0;
            for (const auto& a : call->args) {
                RtVal av = eval_expr(a.value, err);
                if (!err.empty()) return {};
                std::string key = a.name;
                if (key.empty() && pos_idx == 0) key = "path";
                ++pos_idx;
                if (key == "path")                   ckpt->path              = av.s_val;
                else if (key == "format")            ckpt->format            = av.s_val;
                else if (key == "save_best")         ckpt->save_best         = av.b_val;
                else if (key == "save_every_epochs") ckpt->save_every_epochs = static_cast<int>(av.as_int());
            }
            RtVal r;
            r.kind = RtVal::Kind::CheckpointSpec;
            r.checkpoint_spec = std::move(ckpt);
            return r;
        }
        if (fn == "train_spec") {
            auto ts = std::make_shared<CompiledTrainSpec>();
            ts->present = true;
            ts->metrics = {"loss", "accuracy"};
            for (const auto& a : call->args) {
                RtVal av = eval_expr(a.value, err);
                if (!err.empty()) return {};
                const std::string& key = a.name;
                if (key == "data" && av.dataset_spec) {
                    ts->dataset_format = av.dataset_spec->format;
                    ts->dataset_attrs  = av.dataset_spec->attrs;
                } else if (key == "optimizer" && av.optimizer_spec) {
                    ts->optimizer_type = av.optimizer_spec->type;
                    ts->lr             = av.optimizer_spec->lr;
                    ts->weight_decay   = av.optimizer_spec->weight_decay;
                    ts->beta1          = av.optimizer_spec->beta1;
                    ts->beta2          = av.optimizer_spec->beta2;
                    ts->grad_clip      = av.optimizer_spec->grad_clip;
                    ts->lr_schedule    = av.optimizer_spec->schedule;
                    ts->warmup_steps   = av.optimizer_spec->warmup_steps;
                } else if (key == "checkpoint" && av.checkpoint_spec) {
                    ts->checkpoint_path   = av.checkpoint_spec->path;
                    ts->checkpoint_format = av.checkpoint_spec->format;
                    ts->save_best         = av.checkpoint_spec->save_best;
                    ts->save_every_epochs = av.checkpoint_spec->save_every_epochs;
                } else if (key == "loss") {
                    ts->loss_type = av.s_val;
                } else if (key == "epochs") {
                    ts->epochs = static_cast<int>(av.as_int());
                } else if (key == "batch_size") {
                    ts->batch_size = static_cast<int>(av.as_int());
                } else if (key == "seed") {
                    ts->seed = static_cast<int>(av.as_int());
                } else if (key == "log_every") {
                    ts->log_every = static_cast<int>(av.as_int());
                } else if (key == "log_format") {
                    ts->log_format = av.s_val;
                } else if (key == "metrics") {
                    ts->metrics = av.slist;
                }
            }
            RtVal r;
            r.kind = RtVal::Kind::TrainSpec;
            r.train_spec = std::move(ts);
            return r;
        }

        if (fn == "exists" && !call->args.empty()) {
            RtVal v = eval_expr(call->args[0].value, err);
            if (!err.empty()) return {};
            if (v.kind == RtVal::Kind::Slot) return RtVal::make_bool(!v.s_val.empty());
            if (v.kind == RtVal::Kind::Weight || v.kind == RtVal::Kind::String) {
                return RtVal::make_bool(shapes_.count(v.s_val) > 0);
            }
            if (v.kind == RtVal::Kind::Prefix) {
                for (const auto& kv : shapes_) {
                    if (kv.first.rfind(v.s_val, 0) == 0) return RtVal::make_bool(true);
                }
                return RtVal::make_bool(false);
            }
            if (v.kind == RtVal::Kind::BlockInst) {
                return RtVal::make_bool(true);
            }
            return RtVal::make_bool(false);
        }
        if (fn == "dim" && call->args.size() >= 2) {
            RtVal w  = eval_expr(call->args[0].value, err);
            RtVal ax = eval_expr(call->args[1].value, err);
            int64_t fb = (call->args.size() >= 3) ? eval_expr(call->args[2].value, err).as_int() : 0;
            if (!err.empty()) return {};
            auto it = shapes_.find(w.s_val);
            if (it == shapes_.end() && !w.fallback_tensor_name.empty()) {
                it = shapes_.find(w.fallback_tensor_name);
            }
            if (it != shapes_.end()) {
                int64_t idx = ax.as_int();
                if (idx >= 0 && static_cast<size_t>(idx) < it->second.dims.size()) {
                    return RtVal::make_int(it->second.dims[static_cast<size_t>(idx)]);
                }
            }
            return RtVal::make_int(fb);
        }
        if (fn == "sqrt" && !call->args.empty()) {
            RtVal v = eval_expr(call->args[0].value, err);
            return RtVal::make_float(std::sqrt(std::max(0.0, v.as_double())));
        }
        if ((fn == "max" || fn == "min") && call->args.size() == 2) {
            RtVal a = eval_expr(call->args[0].value, err);
            RtVal b = eval_expr(call->args[1].value, err);
            if (a.kind == RtVal::Kind::Float || b.kind == RtVal::Kind::Float) {
                double r = (fn == "max") ? std::max(a.as_double(), b.as_double()) : std::min(a.as_double(), b.as_double());
                return RtVal::make_float(r);
            }
            int64_t r = (fn == "max") ? std::max(a.as_int(), b.as_int()) : std::min(a.as_int(), b.as_int());
            return RtVal::make_int(r);
        }
        if (fn == "float" && !call->args.empty()) {
            return RtVal::make_float(eval_expr(call->args[0].value, err).as_double());
        }
        if (fn == "int" && !call->args.empty()) {
            return RtVal::make_int(eval_expr(call->args[0].value, err).as_int());
        }
        err = "Unknown function call '" + fn + "'";
        return {};
    }

    const NamedArg* find_arg(const ExprPtr& call, size_t pos, const std::string& name) const {
        for (const auto& a : call->args) {
            if (!a.name.empty() && a.name == name) return &a;
        }
        size_t p = 0;
        for (const auto& a : call->args) {
            if (a.name.empty()) {
                if (p == pos) return &a;
                ++p;
            }
        }
        return nullptr;
    }

    RtVal eval_imported_block_call(const RtVal&                lhs,
                                   const ExprPtr&              call,
                                   const std::vector<RtVal>&   arg_vals,
                                   const ImportedModuleEntry&  entry,
                                   const BlockRemapContext&    remap_ctx,
                                   const std::string&          explicit_call_prefix,
                                   std::string&                err) {
        std::string call_prefix = explicit_call_prefix;
        std::vector<std::string> extra_slots;
        std::unordered_map<std::string, std::string> named_slots;
        std::unordered_map<std::string, RtVal> call_overrides;
        bool saw_prefix = !call_prefix.empty() || !remap_ctx.layer_prefix.empty();

        auto is_extra_tensor_param = [&](const std::string& name) -> bool {
            size_t tidx = 0;
            for (const auto& p : entry.mod.forward_fn.params) {
                if (p.is_arch) continue;
                if (tidx > 0 && p.name == name) return true;
                ++tidx;
            }
            return false;
        };
        auto is_scalar_rtval = [](RtVal::Kind k) -> bool {
            return k == RtVal::Kind::Int || k == RtVal::Kind::Float || k == RtVal::Kind::Bool ||
                   k == RtVal::Kind::String || k == RtVal::Kind::IntList ||
                   k == RtVal::Kind::FloatList || k == RtVal::Kind::StrList;
        };
        auto prefix_from_rtval = [](const RtVal& av) -> std::string {
            if (av.kind == RtVal::Kind::LayerInst) return av.layer_prefix;
            if (av.kind == RtVal::Kind::Int)       return "blk." + std::to_string(av.as_int()) + ".";
            return av.s_val;
        };

        for (size_t i = 0; i < call->args.size(); ++i) {
            const auto& a  = call->args[i];
            const auto& av = arg_vals[i];
            if (av.kind == RtVal::Kind::BlockInst) {
                saw_prefix = true;
                continue;
            }
            if (a.name == "prefix" || a.name == "layer") {
                saw_prefix  = true;
                if (remap_ctx.layer_prefix.empty()) call_prefix = prefix_from_rtval(av);
            } else if (a.name.empty() && !saw_prefix &&
                       (av.kind == RtVal::Kind::LayerInst || av.kind == RtVal::Kind::Prefix ||
                        av.kind == RtVal::Kind::String || av.kind == RtVal::Kind::Int)) {
                saw_prefix  = true;
                if (remap_ctx.layer_prefix.empty()) call_prefix = prefix_from_rtval(av);
            } else if (a.name.empty() &&
                       (av.kind == RtVal::Kind::LayerInst || av.kind == RtVal::Kind::Int) &&
                       !remap_ctx.layer_prefix.empty()) {
                // Layer/index argument already consumed to instantiate layer-scoped block
                continue;
            } else if (a.name.empty()) {
                extra_slots.push_back(av.s_val);
            } else if (is_extra_tensor_param(a.name)) {
                named_slots[a.name] = av.s_val;
            } else if (is_scalar_rtval(av.kind)) {
                call_overrides[a.name] = av;
            } else {
                named_slots[a.name] = av.s_val;
            }
        }

        call_prefix = substitute_loop_vars(std::move(call_prefix), active_loop_vars_, builder_.current_layer);

        // If we are inside an enclosing submodule, compose parent's prefix into nested block's context
        BlockRemapContext eff_remap = remap_ctx;
        if (is_sub_module_) {
            const std::string outer_pfx = remap_weight_name("");
            if (!outer_pfx.empty()) {
                if (!eff_remap.layer_prefix.empty()) {
                    eff_remap.layer_prefix = outer_pfx + eff_remap.layer_prefix;
                } else {
                    eff_remap.layer_prefix = outer_pfx;
                }
            }
        }

        // Propagate parent `fn arch` `let` scalar bindings (overlaid on any ancestor bindings)
        std::unordered_map<std::string, RtVal> child_parent_scalars = parent_arch_scalars_;
        for (const auto& [k, v] : arch_members_) {
            if (is_scalar_rtval(v.kind)) {
                child_parent_scalars[k] = v;
            }
        }

        auto next_stack = import_stack_;
        next_stack.push_back(entry.resolved_id);

        OomEvaluator sub_eval(entry.mod, cfg_, shapes_, builder_, declared_caches_,
                              entry.base_dir, std::move(next_stack),
                              &eff_remap, builder_.current_layer, call_prefix,
                              collect_param_specs_, seen_param_names_,
                              active_loop_vars_, std::move(child_parent_scalars), std::move(call_overrides));
        if (!sub_eval.eval_arch(nullptr, err)) return {};
        RtVal sub_out;
        if (!sub_eval.eval_sub_forward(lhs.s_val, extra_slots, named_slots, sub_out, err)) return {};
        return sub_out;
    }

    RtVal eval_pipe_op(const RtVal& lhs, const ExprPtr& call, std::string& err) {
        if (lhs.kind != RtVal::Kind::Slot || lhs.s_val.empty()) {
            err = "Pipeline LHS for '" + call->str_val + "' is not an initialized tensor slot";
            return {};
        }

        // Member pipe call: `x >> b.swiglu_ffn(...)` / `x >> b.ffn(...)` / `x >> a.ffn(...)`
        if (call->lhs && call->lhs->kind == Expr::Kind::Member) {
            RtVal target = eval_expr(call->lhs, err);
            if (!err.empty()) return {};
            if (target.kind != RtVal::Kind::BlockInst || !target.block_decl) {
                err = "Member '" + call->lhs->str_val + "' is not a callable block";
                return {};
            }
            auto mit = imported_modules_.find(target.s_val);
            if (mit == imported_modules_.end()) {
                err = "Unknown imported block alias '" + target.s_val + "'";
                return {};
            }
            std::vector<RtVal> arg_vals;
            arg_vals.reserve(call->args.size());
            for (const auto& a : call->args) {
                arg_vals.push_back(eval_expr(a.value, err));
                if (!err.empty()) return {};
            }
            BlockRemapContext remap_ctx;
            remap_ctx.inst_name    = target.block_decl->name;
            remap_ctx.import_alias = target.s_val;
            remap_ctx.layer_prefix = target.layer_prefix;
            remap_ctx.sub_prefix   = target.block_sub_prefix;
            remap_ctx.mapping      = target.block_decl->mapping;
            return eval_imported_block_call(lhs, call, arg_vals, mit->second, remap_ctx, "", err);
        }

        const std::string& op = call->str_val;

        auto eval_named = [&](size_t pos, const std::string& name, bool& present) -> RtVal {
            const NamedArg* a = find_arg(call, pos, name);
            if (!a) { present = false; return {}; }
            present = true;
            return eval_expr(a->value, err);
        };

        auto eval_kw = [&](const std::string& name, bool& present) -> RtVal {
            for (const auto& a : call->args) {
                if (a.name == name) {
                    present = true;
                    return eval_expr(a.value, err);
                }
            }
            present = false;
            return {};
        };

        if (op == "embedding") {
            bool has_w = false;
            RtVal wv = eval_named(0, "weight", has_w);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            builder_.emit({OpType::EMBEDDING, -1, lhs.s_val, "", "", out.name,
                           resolve_weight_for_op(wv, false), "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "linear") {
            bool has_w = false, has_b = false;
            RtVal wv = eval_named(0, "weight", has_w);
            RtVal bv = eval_named(1, "bias", has_b);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            const std::string wname = resolve_weight_for_op(wv, false);
            const std::string bname = has_b ? resolve_weight_for_op(bv, true) : "";
            builder_.emit({OpType::LINEAR, -1, lhs.s_val, "", "", out.name, wname, bname, "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "rmsnorm") {
            bool has_w = false, has_eps = false, has_add1 = false, has_hd = false;
            RtVal wv = eval_named(0, "weight", has_w);
            RtVal ev = eval_kw("eps", has_eps);
            RtVal a1 = eval_kw("add_one", has_add1);
            RtVal hd = eval_kw("head_dim", has_hd);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::RMS_NORM, -1, lhs.s_val, "", "", out.name,
                     has_w ? resolve_weight_for_op(wv, true) : "", "", "", {}};
            if (has_eps)  n.attr.eps            = static_cast<float>(ev.as_double());
            if (has_add1) n.attr.add_one_weight = a1.b_val;
            if (has_hd)   n.attr.head_dim       = static_cast<int>(hd.as_int());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "layernorm") {
            bool has_w = false, has_b = false, has_eps = false;
            RtVal wv = eval_named(0, "weight", has_w);
            RtVal bv = eval_named(1, "bias", has_b);
            RtVal ev = eval_kw("eps", has_eps);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::LAYER_NORM, -1, lhs.s_val, "", "", out.name,
                     resolve_weight_for_op(wv, false),
                     has_b ? resolve_weight_for_op(bv, true) : "", "", {}};
            if (has_eps) n.attr.eps = static_cast<float>(ev.as_double());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "rope_neox" || op == "rope_2d") {
            bool has_f = false, has_nh = false, has_hd = false, has_rb = false, has_rf = false, has_il = false;
            bool has_r2d = false, has_ih = false, has_iw = false;
            RtVal fv  = eval_named(0, "freqs", has_f);
            RtVal nh  = eval_kw("n_head", has_nh);
            RtVal hd  = eval_kw("head_dim", has_hd);
            RtVal rb  = eval_kw("rope_base", has_rb);
            RtVal rf  = eval_kw("rotary_factor", has_rf);
            RtVal il  = eval_kw("interleaved", has_il);
            RtVal r2d = eval_kw("rope_2d", has_r2d);
            RtVal ih  = eval_kw("in_h", has_ih);
            RtVal iw  = eval_kw("in_w", has_iw);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::ROPE_NEOX, -1, lhs.s_val, "", "", out.name,
                     has_f ? resolve_weight_for_op(fv, true) : "", "", "", {}};
            if (has_nh) n.attr.n_head           = static_cast<int>(nh.as_int());
            if (has_hd) n.attr.head_dim         = static_cast<int>(hd.as_int());
            if (has_rb) n.attr.rope_base        = static_cast<float>(rb.as_double());
            if (has_rf) n.attr.rope_rotary      = static_cast<float>(rf.as_double());
            if (has_il) n.attr.rope_interleaved = il.b_val;
#ifdef LLMOO_HAS_EXTENDED_OPS
            if (op == "rope_2d") n.attr.rope_2d = true;
            else if (has_r2d)    n.attr.rope_2d = r2d.b_val;
            if (has_ih)          n.attr.in_h    = static_cast<int>(ih.as_int());
            if (has_iw)          n.attr.in_w    = static_cast<int>(iw.as_int());
#else
            (void)r2d; (void)ih; (void)iw;
#endif
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "cache_append" || op == "cache_ring" || op == "cache_set") {
            bool has_c = false, has_rl = false;
            RtVal cv = eval_named(0, "cache", has_c);
            RtVal rl = eval_named(1, "ring_len", has_rl);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpType ot = (op == "cache_append") ? OpType::CACHE_APPEND
                      : (op == "cache_ring")   ? OpType::CACHE_RING
                                               : OpType::CACHE_SET;
            OpNode n{ot, -1, lhs.s_val, "", "", out.name, cv.s_val, "", "", {}};
            if (ot == OpType::CACHE_RING && has_rl) {
                n.attr.ring_len = static_cast<int>(rl.as_int());
            }
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "gqa_attention" || op == "bidir_attention") {
            bool has_k = false, has_v = false, has_nh = false, has_nkv = false, has_hd = false, has_sc = false, has_rl = false;
            RtVal kv  = eval_named(0, "k", has_k);
            RtVal vv  = eval_named(1, "v", has_v);
            RtVal nh  = eval_kw("n_head", has_nh);
            RtVal nkv = eval_kw("n_head_kv", has_nkv);
            RtVal hd  = eval_kw("head_dim", has_hd);
            RtVal sc  = eval_kw("scale", has_sc);
            RtVal rl  = eval_kw("ring_len", has_rl);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpType ot = (op == "gqa_attention") ? OpType::GQA_ATTENTION : OpType::BIDIR_ATTENTION;
            OpNode n{ot, -1, lhs.s_val, kv.s_val, vv.s_val, out.name, "", "", "", {}};
            if (has_nh)  n.attr.n_head    = static_cast<int>(nh.as_int());
            if (has_nkv) n.attr.n_head_kv = static_cast<int>(nkv.as_int());
            if (has_hd)  n.attr.head_dim  = static_cast<int>(hd.as_int());
            if (has_sc)  n.attr.scale     = static_cast<float>(sc.as_double());
            if (has_rl)  n.attr.ring_len  = static_cast<int>(rl.as_int());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "cascade_gqa_attention") {
            bool p0 = false, p1 = false, p2 = false, p3 = false;
            RtVal pk = eval_named(0, "prefix_k", p0);
            RtVal pv = eval_named(1, "prefix_v", p1);
            RtVal sk = eval_named(2, "suffix_k", p2);
            RtVal sv = eval_named(3, "suffix_v", p3);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            builder_.emit({OpType::CASCADE_GQA_ATTENTION, -1, lhs.s_val, sk.s_val, sv.s_val, out.name,
                           "", "", "", {pk.s_val, pv.s_val}});
            return RtVal::make_slot(out.name);
        }

        if (op == "swiglu" || op == "geglu") {
            bool has_g = false;
            RtVal gv = eval_named(0, "gate", has_g);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpType ot = (op == "swiglu") ? OpType::SWIGLU : OpType::GEGLU;
            builder_.emit({ot, -1, gv.s_val, lhs.s_val, "", out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "add" || op == "mul" || op == "sub" || op == "div" || op == "maximum" || op == "minimum") {
            bool has_o = false;
            RtVal ov = eval_named(0, "other", has_o);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            if (op == "add" || op == "mul") {
                if (ov.kind == RtVal::Kind::Weight || ov.kind == RtVal::Kind::String) {
                    OpType ot = (op == "add") ? OpType::EW_ADD : OpType::EW_MUL;
                    builder_.emit({ot, -1, lhs.s_val, "", "", out.name, resolve_weight_for_op(ov, false), "", "", {}});
                    return RtVal::make_slot(out.name);
                }
                if (ov.kind == RtVal::Kind::Int || ov.kind == RtVal::Kind::Float) {
                    if (op == "mul") {
                        OpNode n{OpType::SCALE, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
                        n.attr.scale = static_cast<float>(ov.as_double());
                        builder_.emit(std::move(n));
                        return RtVal::make_slot(out.name);
                    }
#ifdef LLMOO_HAS_EXTENDED_OPS
                    OpNode n{OpType::ADD_SCALAR, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
                    n.attr.scalar = static_cast<float>(ov.as_double());
                    builder_.emit(std::move(n));
                    return RtVal::make_slot(out.name);
#else
                    err = "add(scalar) requires LLMOO_HAS_EXTENDED_OPS";
                    return {};
#endif
                }
                OpType ot = (op == "add") ? OpType::EW_ADD : OpType::EW_MUL;
                builder_.emit({ot, -1, lhs.s_val, ov.s_val, "", out.name, "", "", "", {}});
                return RtVal::make_slot(out.name);
            }
            if (op == "div" && (ov.kind == RtVal::Kind::Int || ov.kind == RtVal::Kind::Float)) {
                OpNode n{OpType::SCALE, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
                const double dv = ov.as_double();
                n.attr.scale = (dv != 0.0) ? static_cast<float>(1.0 / dv) : 0.0f;
                builder_.emit(std::move(n));
                return RtVal::make_slot(out.name);
            }
#ifdef LLMOO_HAS_EXTENDED_OPS
            if (op == "sub" && (ov.kind == RtVal::Kind::Int || ov.kind == RtVal::Kind::Float)) {
                OpNode n{OpType::ADD_SCALAR, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
                n.attr.scalar = static_cast<float>(-ov.as_double());
                builder_.emit(std::move(n));
                return RtVal::make_slot(out.name);
            }
            OpType ot = (op == "sub") ? OpType::EW_SUB
                      : (op == "div") ? OpType::EW_DIV
                                      : OpType::EW_MINMAX;
            OpNode n{ot, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            if (ov.kind == RtVal::Kind::Weight || ov.kind == RtVal::Kind::String) {
                n.weight = resolve_weight_for_op(ov, false);
            } else {
                n.in1 = ov.s_val;
            }
            if (ot == OpType::EW_MINMAX) {
                n.attr.is_min = (op == "minimum");
            }
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            err = "Operator '" + op + "' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "relu" || op == "gelu" || op == "silu" || op == "sigmoid") {
            Slot out = builder_.temp_var();
            OpType ot = (op == "relu") ? OpType::RELU
                      : (op == "gelu" ? OpType::GELU
                                      : (op == "silu" ? OpType::SILU : OpType::SIGMOID));
            builder_.emit({ot, -1, lhs.s_val, "", "", out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "tanh" || op == "exp" || op == "log" || op == "sqrt" || op == "rsqrt" ||
            op == "sqr" || op == "square" || op == "abs" || op == "neg" ||
            op == "cos" || op == "sin" || op == "softplus") {
            Slot out = builder_.temp_var();
#ifdef LLMOO_HAS_EXTENDED_OPS
            OpType ot = OpType::TANH;
            if (op == "tanh")          ot = OpType::TANH;
            else if (op == "exp")      ot = OpType::EXP;
            else if (op == "log")      ot = OpType::LOG;
            else if (op == "sqrt")     ot = OpType::SQRT;
            else if (op == "rsqrt")    ot = OpType::RSQRT;
            else if (op == "sqr" || op == "square") ot = OpType::SQR;
            else if (op == "abs")      ot = OpType::ABS;
            else if (op == "neg")      ot = OpType::NEG;
            else if (op == "cos")      ot = OpType::COS;
            else if (op == "sin")      ot = OpType::SIN;
            else if (op == "softplus") ot = OpType::SOFTPLUS;
            builder_.emit({ot, -1, lhs.s_val, "", "", out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
#else
            if (op == "neg") {
                OpNode n{OpType::SCALE, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
                n.attr.scale = -1.0f;
                builder_.emit(std::move(n));
                return RtVal::make_slot(out.name);
            }
            err = "Operator '" + op + "' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "clamp") {
            bool hmin = false, hmax = false;
            RtVal vmn = eval_named(0, "min", hmin);
            RtVal vmx = eval_named(1, "max", hmax);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::CLAMP, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            if (hmin) n.attr.clamp_min = static_cast<float>(vmn.as_double());
            if (hmax) n.attr.clamp_max = static_cast<float>(vmx.as_double());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)vmn; (void)vmx;
            err = "Operator 'clamp' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "add_scalar") {
            bool hv = false;
            RtVal vv = eval_named(0, "val", hv);
            if (!hv) vv = eval_named(0, "scalar", hv);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::ADD_SCALAR, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            n.attr.scalar = static_cast<float>(vv.as_double());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)vv;
            err = "Operator 'add_scalar' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "reduce_mean" || op == "reduce_sum" || op == "reduce_max") {
            bool ha = false, hk = false;
            RtVal av = eval_named(0, "axis", ha);
            RtVal kv = eval_named(1, "keepdim", hk);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpType ot = (op == "reduce_mean") ? OpType::REDUCE_MEAN
                      : (op == "reduce_sum")  ? OpType::REDUCE_SUM
                                              : OpType::REDUCE_MAX;
            OpNode n{ot, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            if (ha) n.attr.axis    = static_cast<int>(av.as_int());
            if (hk) n.attr.keepdim = kv.b_val;
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)av; (void)kv;
            err = "Operator '" + op + "' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "softmax") {
            bool ha = false;
            RtVal av = eval_named(0, "axis", ha);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::SOFTMAX, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            if (ha) n.attr.axis = static_cast<int>(av.as_int());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)av;
            err = "Operator 'softmax' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "matmul") {
            bool ho = false, htb = false;
            RtVal ov  = eval_named(0, "other", ho);
            RtVal tbv = eval_named(1, "transpose_b", htb);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::MATMUL, -1, lhs.s_val, ov.s_val, "", out.name, "", "", "", {}};
            if (htb) n.attr.transpose_b = tbv.b_val;
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)ov; (void)tbv;
            err = "Operator 'matmul' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "concat") {
            bool ho = false, ha = false;
            RtVal ov = eval_named(0, "other", ho);
            RtVal av = eval_named(1, "axis", ha);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::CONCAT, -1, lhs.s_val, ov.s_val, "", out.name, "", "", "", {}};
            if (ha) n.attr.axis = static_cast<int>(av.as_int());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)ov; (void)av;
            err = "Operator 'concat' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "reshape" || op == "repeat") {
            bool h0 = false, ha = false;
            RtVal v0 = (op == "reshape") ? eval_named(0, "dim", h0) : eval_named(0, "times", h0);
            if (!h0 && op == "repeat") v0 = eval_named(0, "repeats", h0);
            RtVal av = eval_named(1, "axis", ha);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::REPEAT, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            if (op == "reshape") {
                n.attr.repeats     = 0;
                n.attr.reshape_dim = static_cast<int>(v0.as_int());
            } else {
                n.attr.repeats = std::max(1, static_cast<int>(v0.as_int()));
                if (ha) n.attr.axis = static_cast<int>(av.as_int());
            }
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)v0; (void)av;
            err = "Operator '" + op + "' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "where_cond") {
            bool h0 = false, h1 = false;
            RtVal tv = eval_named(0, "then_val", h0);
            if (!h0) tv = eval_named(0, "x", h0);
            RtVal ev = eval_named(1, "else_val", h1);
            if (!h1) ev = eval_named(1, "y", h1);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            builder_.emit({OpType::WHERE, -1, lhs.s_val, tv.s_val, ev.s_val, out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
#else
            (void)tv; (void)ev;
            err = "Operator 'where_cond' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "conv2d") {
            bool hw = false, hb = false, hs = false, hp = false, hd = false, hg = false;
            bool hih = false, hiw = false, hkh = false, hkw = false;
            RtVal wv  = eval_named(0, "weight", hw);
            RtVal bv  = eval_named(1, "bias", hb);
            RtVal sv  = eval_kw("stride", hs);
            RtVal pv  = eval_kw("padding", hp);
            RtVal dv  = eval_kw("dilation", hd);
            RtVal gv  = eval_kw("groups", hg);
            RtVal ihv = eval_kw("in_h", hih);
            RtVal iwv = eval_kw("in_w", hiw);
            RtVal khv = eval_kw("kernel_h", hkh);
            RtVal kwv = eval_kw("kernel_w", hkw);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::CONV2D, -1, lhs.s_val, "", "", out.name,
                     resolve_weight_for_op(wv, false),
                     hb ? resolve_weight_for_op(bv, true) : "", "", {}};
            if (hs)  n.attr.stride   = std::max(1, static_cast<int>(sv.as_int()));
            if (hp)  n.attr.padding  = std::max(0, static_cast<int>(pv.as_int()));
            if (hd)  n.attr.dilation = std::max(1, static_cast<int>(dv.as_int()));
            if (hg)  n.attr.groups   = std::max(1, static_cast<int>(gv.as_int()));
            if (hih) n.attr.in_h     = static_cast<int>(ihv.as_int());
            if (hiw) n.attr.in_w     = static_cast<int>(iwv.as_int());
            if (hkh) n.attr.kernel_h = static_cast<int>(khv.as_int());
            if (hkw) n.attr.kernel_w = static_cast<int>(kwv.as_int());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)wv; (void)bv; (void)sv; (void)pv; (void)dv; (void)gv;
            (void)ihv; (void)iwv; (void)khv; (void)kwv;
            err = "Operator 'conv2d' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "groupnorm") {
            bool hw = false, hb = false, hg = false, he = false;
            RtVal wv = eval_named(0, "weight", hw);
            RtVal bv = eval_named(1, "bias", hb);
            RtVal gv = eval_kw("groups", hg);
            RtVal ev = eval_kw("eps", he);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::GROUP_NORM, -1, lhs.s_val, "", "", out.name,
                     hw ? resolve_weight_for_op(wv, true) : "",
                     hb ? resolve_weight_for_op(bv, true) : "", "", {}};
            n.attr.groups = hg ? std::max(1, static_cast<int>(gv.as_int())) : 32;
            if (he) n.attr.eps = static_cast<float>(ev.as_double());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)wv; (void)bv; (void)gv; (void)ev;
            err = "Operator 'groupnorm' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "avg_pool2d" || op == "max_pool2d" || op == "upsample2d") {
            bool hk = false, hkh = false, hkw = false, hs = false, hp = false, hsc = false, hih = false, hiw = false;
            RtVal kv  = eval_kw("kernel", hk);
            RtVal khv = eval_kw("kernel_h", hkh);
            RtVal kwv = eval_kw("kernel_w", hkw);
            RtVal sv  = eval_kw("stride", hs);
            RtVal pv  = eval_kw("padding", hp);
            RtVal scv = (op == "upsample2d") ? eval_named(0, "scale", hsc) : eval_kw("scale_factor", hsc);
            if (!hsc && op == "upsample2d") scv = eval_kw("scale_factor", hsc);
            RtVal ihv = eval_kw("in_h", hih);
            RtVal iwv = eval_kw("in_w", hiw);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_EXTENDED_OPS
            Slot out = builder_.temp_var();
            OpNode n{OpType::SPATIAL_2D, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            n.attr.spatial_mode = (op == "avg_pool2d") ? 0 : (op == "max_pool2d" ? 1 : 2);
            if (hk) {
                n.attr.kernel_h = std::max(1, static_cast<int>(kv.as_int()));
                n.attr.kernel_w = n.attr.kernel_h;
            }
            if (hkh) n.attr.kernel_h     = std::max(1, static_cast<int>(khv.as_int()));
            if (hkw) n.attr.kernel_w     = std::max(1, static_cast<int>(kwv.as_int()));
            if (hs)  n.attr.stride       = std::max(1, static_cast<int>(sv.as_int()));
            if (hp)  n.attr.padding      = std::max(0, static_cast<int>(pv.as_int()));
            if (hsc) n.attr.scale_factor = std::max(1, static_cast<int>(scv.as_int()));
            if (hih) n.attr.in_h         = static_cast<int>(ihv.as_int());
            if (hiw) n.attr.in_w         = static_cast<int>(iwv.as_int());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
#else
            (void)kv; (void)khv; (void)kwv; (void)sv; (void)pv; (void)scv; (void)ihv; (void)iwv;
            err = "Operator '" + op + "' requires LLMOO_HAS_EXTENDED_OPS";
            return {};
#endif
        }

        if (op == "scale") {
            bool has_f = false;
            RtVal fv = eval_named(0, "factor", has_f);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::SCALE, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            if (fv.kind == RtVal::Kind::Weight || fv.kind == RtVal::Kind::String) {
                n.weight     = resolve_weight_for_op(fv, false);
                n.attr.scale = 1.0f;
            } else {
                n.attr.scale = static_cast<float>(fv.as_double());
            }
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "logit_softcap") {
            bool has_c = false;
            RtVal cv = eval_named(0, "cap", has_c);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::LOGIT_SOFTCAP, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            n.attr.softcap = static_cast<float>(cv.as_double());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "slice") {
            bool has_o = false, has_l = false;
            RtVal ov = eval_named(0, "offset", has_o);
            RtVal lv = eval_named(1, "len", has_l);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::SLICE, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            n.attr.slice_offset = static_cast<int>(ov.as_int());
            n.attr.slice_len    = static_cast<int>(lv.as_int());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "slice_qkv" || op == "split") {
            int n_parts = 3;
            if (op == "split") {
                bool has_n = false;
                RtVal nv = eval_named(0, "n", has_n);
                if (!err.empty()) return {};
                n_parts = static_cast<int>(nv.as_int());
            }
            if (n_parts == 3) {
                Slot q = builder_.temp_var();
                Slot k = builder_.temp_var();
                Slot v = builder_.temp_var();
                OpNode n{OpType::SLICE_QKV, -1, lhs.s_val, "", "", q.name, "", "", "", {}};
                n.extra_outs = {k.name, v.name};
                builder_.emit(std::move(n));
                RtVal tup;
                tup.kind = RtVal::Kind::Tuple;
                tup.tuple_vals = {RtVal::make_slot(q.name), RtVal::make_slot(k.name), RtVal::make_slot(v.name)};
                return tup;
            }
            err = "split(n) with n != 3 requires explicit slice(offset, len) until general SPLIT op is lowered";
            return {};
        }

        if (op == "spatial_merge") {
            Slot out = builder_.temp_var();
            builder_.emit({OpType::SPATIAL_MERGE, -1, lhs.s_val, "", "", out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "conv1d") {
            bool hw = false, hb = false, hs = false, hp = false, hd = false, hg = false;
            RtVal wv = eval_named(0, "weight", hw);
            RtVal bv = eval_named(1, "bias", hb);
            RtVal sv = eval_named(-1, "stride", hs);
            RtVal pv = eval_named(-1, "padding", hp);
            RtVal dv = eval_named(-1, "dilation", hd);
            RtVal gv = eval_named(-1, "groups", hg);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::CONV1D, -1, lhs.s_val, "", "", out.name,
                     resolve_weight_for_op(wv, false),
                     hb ? resolve_weight_for_op(bv, true) : "", "", {}};
            if (hs) n.attr.stride   = std::max(1, static_cast<int>(sv.as_int()));
            if (hp) n.attr.padding  = std::max(0, static_cast<int>(pv.as_int()));
            if (hd) n.attr.dilation = std::max(1, static_cast<int>(dv.as_int()));
            if (hg) n.attr.groups   = std::max(1, static_cast<int>(gv.as_int()));
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "cross_attention") {
            bool hk = false, hv = false, hnh = false, hkv = false, hhd = false, hsc = false;
            RtVal kv  = eval_named(0, "k", hk);
            RtVal vv  = eval_named(1, "v", hv);
            RtVal nhv = eval_named(-1, "n_head", hnh);
            RtVal nkv = eval_named(-1, "n_head_kv", hkv);
            RtVal hdv = eval_named(-1, "head_dim", hhd);
            RtVal scv = eval_named(-1, "scale", hsc);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::CROSS_ATTENTION, -1, lhs.s_val, kv.s_val, vv.s_val, out.name, "", "", "", {}};
            if (hnh) n.attr.n_head    = static_cast<int>(nhv.as_int());
            if (hkv) n.attr.n_head_kv = static_cast<int>(nkv.as_int());
            if (hhd) n.attr.head_dim  = static_cast<int>(hdv.as_int());
            if (hsc) n.attr.scale     = static_cast<float>(scv.as_double());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "mean_pool") {
            Slot out = builder_.temp_var();
            builder_.emit({OpType::MEAN_POOL, -1, lhs.s_val, "", "", out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "l2_norm") {
            bool he = false;
            RtVal ev = eval_named(0, "eps", he);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::L2_NORM, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            if (he) n.attr.eps = static_cast<float>(ev.as_double());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "transpose") {
            bool h0 = false, h1 = false;
            RtVal a0 = eval_named(0, "dim0", h0);
            RtVal a1 = eval_named(1, "dim1", h1);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::TRANSPOSE, -1, lhs.s_val, "", "", out.name, "", "", "", {}};
            if (h0) n.attr.axis0 = static_cast<int>(a0.as_int());
            if (h1) n.attr.axis1 = static_cast<int>(a1.as_int());
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name);
        }

        if (op == "hc_expand") {
            Slot out = builder_.temp_var();
            builder_.emit({OpType::HC_EXPAND, -1, lhs.s_val, "", "", out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "hc_pre_mix") {
            bool has_p = false;
            RtVal pv = eval_named(0, "prefix", has_p);
            if (!err.empty()) return {};
            Slot mixed = builder_.temp_var();
            Slot inj_w = builder_.temp_var();
            builder_.emit({OpType::HC_PRE_MIX, -1, lhs.s_val, "", "", mixed.name, pv.s_val, "", inj_w.name, {}});
            RtVal tup;
            tup.kind = RtVal::Kind::Tuple;
            tup.tuple_vals = {RtVal::make_slot(mixed.name), RtVal::make_slot(inj_w.name)};
            return tup;
        }

        if (op == "hc_final_mix") {
            bool has_p = false;
            RtVal pv = eval_named(0, "prefix", has_p);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            builder_.emit({OpType::HC_PRE_MIX, -1, lhs.s_val, "", "", out.name, pv.s_val, "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "hc_inject") {
            bool h0 = false, h1 = false;
            RtVal tgt = eval_named(0, "target", h0);
            RtVal iw  = eval_named(1, "inject_w", h1);
            if (!err.empty()) return {};
            builder_.emit({OpType::HC_INJECT, -1, tgt.s_val, lhs.s_val, iw.s_val, tgt.s_val, "", "", "", {}});
            return RtVal::make_slot(tgt.s_val);
        }

        if (op == "ple_layer") {
            bool h0 = false, h1 = false, h2 = false, h3 = false;
            RtVal pfx = eval_named(0, "prefix", h0);
            RtVal tok = eval_named(1, "tokens", h1);
            RtVal c0  = eval_named(2, "tok_hist", h2);
            RtVal c1  = eval_named(3, "conv_state", h3);
            if (!err.empty()) return {};
            builder_.emit({OpType::PLE_LAYER, -1, lhs.s_val, tok.s_val, "", lhs.s_val,
                           pfx.s_val, "", "", {c0.s_val, c1.s_val}});
            return RtVal::make_slot(lhs.s_val);
        }

        if (op == "gated_deltanet") {
            bool h0 = false, h1 = false, h2 = false;
            RtVal pfx = eval_named(0, "prefix", h0);
            RtVal c0  = eval_named(1, "conv_state", h1);
            RtVal c1  = eval_named(2, "ssm_state", h2);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            builder_.emit({OpType::GATED_DELTANET, -1, lhs.s_val, "", "", out.name,
                           pfx.s_val, "", "", {c0.s_val, c1.s_val}});
            return RtVal::make_slot(out.name);
        }

        if (op == "qsa_attention") {
            bool h0 = false, h1 = false, h2 = false, h3 = false;
            RtVal pfx = eval_named(0, "prefix", h0);
            RtVal c0  = eval_named(1, "k_cache", h1);
            RtVal c1  = eval_named(2, "v_cache", h2);
            RtVal c2  = eval_named(3, "idx_k_cache", h3);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            builder_.emit({OpType::QSA_ATTENTION, -1, lhs.s_val, "", "", out.name,
                           pfx.s_val, "", "", {c0.s_val, c1.s_val, c2.s_val}});
            return RtVal::make_slot(out.name);
        }

        if (op == "sparse_moe") {
            bool h0 = false;
            RtVal pfx = eval_named(0, "prefix", h0);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            builder_.emit({OpType::SPARSE_MOE, -1, lhs.s_val, "", "", out.name, pfx.s_val, "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "topk") {
            bool hk = false, hn = false, hs = false;
            RtVal kv = eval_named(0, "k", hk);
            RtVal nv = eval_named(1, "normalize", hn);
            if (!hn) nv = eval_kw("norm_topk", hn);
            RtVal sv = eval_named(2, "scale", hs);
            if (!hs) sv = eval_kw("routed_scale", hs);
            if (!err.empty()) return {};
#ifdef LLMOO_HAS_OPTIMIZE_OPS
            Slot probs = builder_.temp_var();
            Slot idx   = builder_.temp_var();
            OpNode n{OpType::TOPK, -1, lhs.s_val, "", "", probs.name, "", "", idx.name, {}};
            n.attr.top_k        = std::max(1, static_cast<int>(kv.as_int()));
            n.attr.norm_topk    = hn ? nv.b_val : true;
            n.attr.routed_scale = hs ? static_cast<float>(sv.as_double()) : 1.0f;
            builder_.emit(std::move(n));
            RtVal tup;
            tup.kind = RtVal::Kind::Tuple;
            tup.tuple_vals = {
                RtVal::make_slot(probs.name, DType::F32),
                RtVal::make_slot(idx.name, DType::I32),
            };
            return tup;
#else
            (void)kv; (void)nv; (void)sv;
            err = "Operator 'topk' requires LLMOO_HAS_OPTIMIZE_OPS";
            return {};
#endif
        }

        if (op == "dispatch_experts") {
            std::vector<RtVal> pos_vals;
            RtVal idx_v, probs_v, prefix_v, gate_v, up_v, down_v;
            bool has_idx = false, has_probs = false, has_prefix = false;
            bool has_gate = false, has_up = false, has_down = false;
            int act_id = 0;
            int n_experts = 0;
            int block_m = 64;
            bool capacity_drop = false;
            if (!current_helper_fn_.empty()) {
                if (auto mit = moe_schedules_.find(current_helper_fn_); mit != moe_schedules_.end()) {
                    block_m = mit->second.block_m;
                }
            }
            for (const auto& a : call->args) {
                RtVal av = eval_expr(a.value, err);
                if (!err.empty()) return {};
                if (a.name.empty()) {
                    pos_vals.push_back(std::move(av));
                } else if (a.name == "idx" || a.name == "indices") {
                    idx_v = std::move(av); has_idx = true;
                } else if (a.name == "probs" || a.name == "weights") {
                    probs_v = std::move(av); has_probs = true;
                } else if (a.name == "prefix") {
                    prefix_v = std::move(av); has_prefix = true;
                } else if (a.name == "gate_w" || a.name == "gate") {
                    gate_v = std::move(av); has_gate = true;
                } else if (a.name == "up_w" || a.name == "up") {
                    up_v = std::move(av); has_up = true;
                } else if (a.name == "down_w" || a.name == "down") {
                    down_v = std::move(av); has_down = true;
                } else if (a.name == "act") {
                    if (av.s_val == "swiglu")      act_id = 0;
                    else if (av.s_val == "geglu")  act_id = 1;
                    else if (av.s_val == "gelu")   act_id = 2;
                    else if (av.s_val == "relu")   act_id = 3;
                } else if (a.name == "n_experts") {
                    n_experts = static_cast<int>(av.as_int());
                } else if (a.name == "block_m") {
                    block_m = std::max(1, static_cast<int>(av.as_int()));
                } else if (a.name == "capacity_drop") {
                    capacity_drop = av.b_val;
                }
            }
            size_t pc = 0;
            if (!has_idx && !has_probs && pos_vals.size() >= 2) {
                const bool p0_int = (pos_vals[0].slot_dtype == DType::I32 || pos_vals[0].slot_dtype == DType::I64);
                const bool p1_int = (pos_vals[1].slot_dtype == DType::I32 || pos_vals[1].slot_dtype == DType::I64);
                if (!p0_int && p1_int) {
                    probs_v = pos_vals[0];
                    idx_v   = pos_vals[1];
                } else {
                    idx_v   = pos_vals[0];
                    probs_v = pos_vals[1];
                }
                has_idx = has_probs = true;
                pc = 2;
            } else {
                if (!has_idx && pc < pos_vals.size())   { idx_v = pos_vals[pc++]; has_idx = true; }
                if (!has_probs && pc < pos_vals.size()) { probs_v = pos_vals[pc++]; has_probs = true; }
            }
            const size_t rem = pos_vals.size() - pc;
            if (!has_prefix && !has_gate) {
                if (rem == 1) {
                    prefix_v = pos_vals[pc]; has_prefix = true;
                } else if (rem == 3) {
                    gate_v = pos_vals[pc];     has_gate = true;
                    up_v   = pos_vals[pc + 1]; has_up   = true;
                    down_v = pos_vals[pc + 2]; has_down = true;
                }
            }
#ifdef LLMOO_HAS_OPTIMIZE_OPS
            Slot out = builder_.temp_var();
            std::string main_w;
            std::vector<std::string> extra_w;
            if (has_gate && has_up && has_down) {
                main_w  = resolve_weight_for_op(gate_v, false);
                extra_w = {resolve_weight_for_op(up_v, false), resolve_weight_for_op(down_v, false)};
            } else {
                main_w = prefix_v.s_val;
            }
            OpNode n{OpType::MOE_DISPATCH, -1, lhs.s_val, probs_v.s_val, idx_v.s_val, out.name,
                     main_w, "", "", std::move(extra_w)};
            n.attr.n_experts         = n_experts;
            n.attr.moe_block_m       = block_m;
            n.attr.moe_act           = act_id;
            n.attr.moe_capacity_drop = capacity_drop;
            builder_.emit(std::move(n));
            return RtVal::make_slot(out.name, DType::F32);
#else
            (void)idx_v; (void)probs_v; (void)prefix_v; (void)gate_v; (void)up_v; (void)down_v;
            (void)has_idx; (void)has_probs; (void)has_prefix; (void)has_gate; (void)has_up; (void)has_down;
            (void)act_id; (void)n_experts; (void)block_m; (void)capacity_drop;
            err = "Operator 'dispatch_experts' requires LLMOO_HAS_OPTIMIZE_OPS";
            return {};
#endif
        }

        // User-defined helper sub-function (zero-cost inline into current GraphBuilder!)
        for (const auto& hfn : mod_.helper_fns) {
            if (hfn.name != op) continue;

            int primary_tensor_idx = -1;
            std::vector<size_t> non_primary;
            std::vector<size_t> non_primary_no_arch;
            for (size_t pi = 0; pi < hfn.params.size(); ++pi) {
                if (hfn.params[pi].kind == HelperParam::Kind::Tensor && primary_tensor_idx < 0) {
                    primary_tensor_idx = static_cast<int>(pi);
                    continue;
                }
                non_primary.push_back(pi);
                if (hfn.params[pi].kind != HelperParam::Kind::Arch) {
                    non_primary_no_arch.push_back(pi);
                }
            }

            std::vector<RtVal> arg_vals;
            arg_vals.reserve(call->args.size());
            for (const auto& a : call->args) {
                arg_vals.push_back(eval_expr(a.value, err));
                if (!err.empty()) return {};
            }

            bool omit_arch = false;
            if (non_primary_no_arch.size() < non_primary.size()) {
                bool first_pos_arch = false;
                for (size_t i = 0; i < call->args.size(); ++i) {
                    if (call->args[i].name.empty()) {
                        first_pos_arch = (arg_vals[i].kind == RtVal::Kind::Arch);
                        break;
                    }
                }
                bool any_named_arch = false;
                for (size_t i = 0; i < call->args.size(); ++i) {
                    if (!call->args[i].name.empty() && arg_vals[i].kind == RtVal::Kind::Arch) {
                        any_named_arch = true;
                        break;
                    }
                }
                if (!first_pos_arch && !any_named_arch) omit_arch = true;
            }
            const auto& pos_params = omit_arch ? non_primary_no_arch : non_primary;

            const bool        prev_in_helper   = in_helper_call_;
            const bool        prev_returned    = returned_;
            const RtVal       prev_helper_ret  = helper_return_val_;
            const std::string prev_helper_name = current_helper_fn_;

            push_scope();
            // Always bind Arch parameters implicitly first (can be overwritten by explicit arg)
            for (const auto& p : hfn.params) {
                if (p.kind == HelperParam::Kind::Arch) {
                    RtVal av;
                    av.kind = RtVal::Kind::Arch;
                    set_var(p.name, av);
                }
            }
            if (primary_tensor_idx >= 0) {
                set_var(hfn.params[static_cast<size_t>(primary_tensor_idx)].name, lhs);
            }
            size_t pos_i = 0;
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a = call->args[i];
                if (!a.name.empty()) {
                    set_var(a.name, arg_vals[i]);
                } else if (pos_i < pos_params.size()) {
                    set_var(hfn.params[pos_params[pos_i++]].name, arg_vals[i]);
                }
            }

            in_helper_call_    = true;
            returned_          = false;
            helper_return_val_ = RtVal{};
            current_helper_fn_ = hfn.name;

            for (const auto& st : hfn.body) {
                if (!eval_fwd_stmt(st, err)) {
                    pop_scope();
                    in_helper_call_    = prev_in_helper;
                    returned_          = prev_returned;
                    helper_return_val_ = prev_helper_ret;
                    current_helper_fn_ = prev_helper_name;
                    return {};
                }
                if (returned_) break;
            }

            RtVal result = std::move(helper_return_val_);
            const bool did_ret = returned_;
            pop_scope();
            in_helper_call_    = prev_in_helper;
            returned_          = prev_returned;
            helper_return_val_ = prev_helper_ret;
            current_helper_fn_ = prev_helper_name;

            if (!did_ret) {
                err = "Helper function '" + hfn.name + "' finished without returning a tensor";
                return {};
            }
            return result;
        }

        if (arch_blocks_.count(op) || imported_modules_.count(op)) {
            std::vector<RtVal> arg_vals;
            arg_vals.reserve(call->args.size());
            for (const auto& a : call->args) {
                arg_vals.push_back(eval_expr(a.value, err));
                if (!err.empty()) return {};
            }

            // Detect explicit BlockInst arg (`swiglu_ffn(b.ffn)`), LayerInst arg (`swiglu_ffn(b)`), or int index (`swiglu_ffn(l)`)
            const RtVal* block_arg = nullptr;
            const RtVal* layer_arg = nullptr;
            const RtVal* int_arg   = nullptr;
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a  = call->args[i];
                const auto& av = arg_vals[i];
                if (av.kind == RtVal::Kind::BlockInst && !block_arg) {
                    block_arg = &av;
                } else if (av.kind == RtVal::Kind::LayerInst && !layer_arg) {
                    layer_arg = &av;
                } else if ((a.name.empty() || a.name == "layer" || a.name == "prefix") &&
                           av.kind == RtVal::Kind::Int && !int_arg) {
                    int_arg = &av;
                }
            }

            BlockRemapContext remap_ctx;
            std::string imp_alias;

            if (block_arg && block_arg->block_decl) {
                imp_alias              = block_arg->s_val;
                remap_ctx.inst_name    = block_arg->block_decl->name;
                remap_ctx.import_alias = imp_alias;
                remap_ctx.layer_prefix = block_arg->layer_prefix;
                remap_ctx.sub_prefix   = block_arg->block_sub_prefix;
                remap_ctx.mapping      = block_arg->block_decl->mapping;
            } else if (layer_arg && layer_arg->layer_decl) {
                const BlockDecl* matched_bd = nullptr;
                for (const auto& bd : layer_arg->layer_decl->blocks) {
                    if (bd.import_alias == op || bd.name == op) {
                        matched_bd = &bd;
                        break;
                    }
                }
                if (matched_bd) {
                    std::string sub_pfx;
                    if (matched_bd->prefix_expr) {
                        RtVal pv = eval_expr(matched_bd->prefix_expr, err);
                        if (!err.empty()) return {};
                        sub_pfx = pv.s_val;
                    }
                    imp_alias              = matched_bd->import_alias;
                    remap_ctx.inst_name    = matched_bd->name;
                    remap_ctx.import_alias = imp_alias;
                    remap_ctx.layer_prefix = layer_arg->layer_prefix;
                    remap_ctx.sub_prefix   = sub_pfx;
                    remap_ctx.mapping      = matched_bd->mapping;
                } else if (auto abit = arch_blocks_.find(op); abit != arch_blocks_.end()) {
                    imp_alias              = abit->second.decl->import_alias;
                    remap_ctx.inst_name    = abit->second.decl->name;
                    remap_ctx.import_alias = imp_alias;
                    remap_ctx.sub_prefix   = abit->second.sub_prefix;
                    remap_ctx.mapping      = abit->second.decl->mapping;
                } else {
                    imp_alias              = op;
                    remap_ctx.inst_name    = op;
                    remap_ctx.import_alias = op;
                }
            } else if (auto abit = arch_blocks_.find(op); abit != arch_blocks_.end()) {
                imp_alias              = abit->second.decl->import_alias;
                remap_ctx.inst_name    = abit->second.decl->name;
                remap_ctx.import_alias = imp_alias;
                remap_ctx.sub_prefix   = abit->second.sub_prefix;
                remap_ctx.mapping      = abit->second.decl->mapping;
            } else {
                imp_alias              = op;
                remap_ctx.inst_name    = op;
                remap_ctx.import_alias = op;
                if (auto bit = alias_to_blocks_.find(op); bit != alias_to_blocks_.end() && bit->second.size() == 1) {
                    const auto& only = bit->second[0];
                    remap_ctx.inst_name  = only.decl->name;
                    remap_ctx.sub_prefix = only.sub_prefix;
                    remap_ctx.mapping    = only.decl->mapping;
                    if (!only.layer_prefix_pat.empty() && int_arg) {
                        remap_ctx.layer_prefix =
                            replace_all(only.layer_prefix_pat, "{l}", std::to_string(int_arg->as_int()));
                    } else if (!only.layer_prefix_pat.empty()) {
                        remap_ctx.layer_prefix = only.layer_prefix_pat;
                    }
                }
            }

            auto mit = imported_modules_.find(imp_alias);
            if (mit == imported_modules_.end()) {
                err = "Unknown imported block alias '" + imp_alias + "'";
                return {};
            }
            return eval_imported_block_call(lhs, call, arg_vals, mit->second, remap_ctx, "", err);
        }

        err = "Operator '" + op + "' is not yet wired to an IR OpType";
        return {};
    }

    struct LocalMoeSchedule {
        std::string target_fn;
        std::string strategy         = "dropless_grouped_gemm";
        int         block_m          = 64;
        bool        fuse_router_topk = true;
        bool        fuse_gate_up_act = true;
        std::string combine_epilogue = "weighted_reduce";
    };
    struct LocalCacheVirtualSpec {
        std::string cache_name;
        int         kind                = 0; // 0=Direct, 1=PagedAppend, 2=PagedRing, 3=SlotState
        int         page_size           = 16;
        int         window              = 0;
        int         max_concurrent_seqs = 256;
    };
    struct LocalServingSchedule {
        bool                               enabled            = false;
        bool                               ragged_batch       = false;
        int                                max_total_tokens   = 8192;
        bool                               explicit_pos_ids   = true;
        std::string                        prefill_kernel     = "ragged_flash_varlen";
        std::string                        decode_kernel      = "paged_split_kv";
        bool                               radix_prefix_cache = true;
        std::vector<LocalCacheVirtualSpec> cache_specs;
    };

    struct RegisteredBlockMeta {
        const BlockDecl* decl = nullptr;
        std::string      sub_prefix;
        std::string      layer_prefix_pat; // empty for top-level arch block
    };

    const OomModule&                                     mod_;
    const ModelConfig&                                   cfg_;
    const TensorShapeMap&                                shapes_;
    std::string                                          base_dir_;
    std::vector<std::string>                             import_stack_;
    std::unordered_map<std::string, ImportedModuleEntry> imported_modules_;
    std::unordered_map<std::string, RegisteredBlockMeta> arch_blocks_;
    std::unordered_map<std::string, std::vector<RegisteredBlockMeta>> alias_to_blocks_;
    GraphBuilder                                         owned_builder_;
    GraphBuilder&                                        builder_;
    std::vector<CachedVarDecl>                           owned_caches_;
    std::vector<CachedVarDecl>&                          declared_caches_;
    std::vector<std::unordered_map<std::string, RtVal>>  scopes_;
    std::unordered_map<std::string, RtVal>               arch_members_;
    std::vector<LayerGroupMeta>                          layer_groups_;
    bool                                                 returned_         = false;
    bool                                                 is_sub_module_    = false;
    bool                                                 in_helper_call_   = false;
    bool                                                 in_train_eval_    = false;
    const BlockRemapContext*                             block_remap_      = nullptr;
    int                                                  parent_layer_idx_ = -1;
    std::string                                          call_prefix_;
    std::string                                          current_helper_fn_;
    LoopVarStack                                         active_loop_vars_;
    std::unordered_map<std::string, RtVal>               parent_arch_scalars_;
    std::unordered_map<std::string, RtVal>               call_scalar_overrides_;
    RtVal                                                sub_return_val_;
    RtVal                                                helper_return_val_;
    RtVal                                                train_return_val_;
    std::optional<LocalMoeSchedule>                      active_moe_sched_;
    LocalServingSchedule*                                active_serving_sched_ = nullptr;
    std::unordered_map<std::string, LocalMoeSchedule>    moe_schedules_;
    std::vector<LocalMoeSchedule>                        moe_schedule_list_;
    LocalServingSchedule                                 serving_schedule_;
    std::vector<ParamSpec>*                              collect_param_specs_ = nullptr;
    std::unordered_set<std::string>*                     seen_param_names_    = nullptr;
};

bool compile_oom_to_ir_named(const std::string&    source,
                             const ModelConfig&    cfg,
                             const TensorShapeMap& weight_shapes,
                             ModelIR&              out_ir,
                             std::string*          out_error,
                             const std::string&    base_dir,
                             const std::string&    filename) {
    OomModule mod;
    std::vector<Diagnostic> diags;
    if (!parse_oom(source, mod, diags)) {
        if (out_error) *out_error = format_oom_diagnostics_human(source, diags, filename);
        return false;
    }

    TypeCheckResult tc = typecheck_oom(mod, base_dir);
    if (!tc.ok) {
        if (out_error) *out_error = format_oom_diagnostics_human(source, tc.diagnostics, filename);
        return false;
    }

    OomEvaluator eval(mod, cfg, weight_shapes, base_dir);
    std::string err;
    if (!eval.eval_arch(nullptr, err)) {
        if (out_error) *out_error = err;
        return false;
    }
    if (!eval.eval_forward(out_ir, err)) {
        if (out_error) *out_error = err;
        return false;
    }
    return true;
}

struct ImportBlockPattern {
    std::string              alias;
    std::vector<std::string> weight_keys;
};

std::vector<ImportBlockPattern> extract_import_block_patterns(const OomModule&   mod,
                                                              const std::string& base_dir) {
    std::vector<ImportBlockPattern> out;
    for (const auto& imp : mod.imports) {
        if (imp.alias.empty()) continue;
        std::string sub_src, resolved_id, disk_path;
        if (!resolve_oom_import(imp.path, base_dir, sub_src, resolved_id, &disk_path)) continue;
        OomModule sub_mod;
        std::vector<Diagnostic> sdiags;
        if (!parse_oom(sub_src, sub_mod, sdiags) || !sub_mod.arch_fn.present) continue;

        bool eligible = true;
        std::vector<std::string> keys;
        for (const auto& st : sub_mod.arch_fn.body) {
            if (!st) continue;
            if (st->kind == Stmt::Kind::Weight) {
                if (!st->weight_decl.tensor_name_expr ||
                    st->weight_decl.tensor_name_expr->kind != Expr::Kind::StringLit) {
                    eligible = false;
                    break;
                }
                keys.push_back(st->weight_decl.tensor_name_expr->str_val);
            } else if (st->kind == Stmt::Kind::Cache || st->kind == Stmt::Kind::Layer ||
                       st->kind == Stmt::Kind::Prefix || st->kind == Stmt::Kind::Block) {
                eligible = false;
                break;
            }
        }
        if (eligible && !keys.empty()) {
            out.push_back({imp.alias, std::move(keys)});
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const ImportBlockPattern& a, const ImportBlockPattern& b) {
        return a.weight_keys.size() > b.weight_keys.size();
    });
    return out;
}

bool arch_fn_contains_block(const ArchFn& fn) {
    if (!fn.present) return false;
    for (const auto& st : fn.body) {
        if (!st) continue;
        if (st->kind == Stmt::Kind::Block) return true;
        if (st->kind == Stmt::Kind::Layer && !st->layer_decl.blocks.empty()) return true;
    }
    return false;
}

std::string canonical_ast_expr(const ExprPtr& e) {
    if (!e) return "";
    switch (e->kind) {
        case Expr::Kind::IntLit:    return std::to_string(e->int_val);
        case Expr::Kind::FloatLit:  return e->str_val.empty() ? std::to_string(e->float_val) : e->str_val;
        case Expr::Kind::BoolLit:   return e->bool_val ? "true" : "false";
        case Expr::Kind::StringLit: return "\"" + e->str_val + "\"";
        case Expr::Kind::Ident:     return e->str_val;
        case Expr::Kind::Member:    return canonical_ast_expr(e->lhs) + "." + e->str_val;
        case Expr::Kind::Index:     return canonical_ast_expr(e->lhs) + "[" + canonical_ast_expr(e->rhs) + "]";
        case Expr::Kind::Unary:     return std::string(token_kind_name(e->op)) + "(" + canonical_ast_expr(e->lhs) + ")";
        case Expr::Kind::Binary:
            return "(" + canonical_ast_expr(e->lhs) + " " + token_kind_name(e->op) + " " + canonical_ast_expr(e->rhs) + ")";
        case Expr::Kind::Ternary:
            return "(" + canonical_ast_expr(e->cond) + " ? " + canonical_ast_expr(e->lhs) + " : " + canonical_ast_expr(e->rhs) + ")";
        case Expr::Kind::Call: {
            std::string s = e->lhs ? canonical_ast_expr(e->lhs) : e->str_val;
            s += "(";
            for (size_t i = 0; i < e->args.size(); ++i) {
                if (i > 0) s += ",";
                if (!e->args[i].name.empty()) s += e->args[i].name + "=";
                s += canonical_ast_expr(e->args[i].value);
            }
            s += ")";
            return s;
        }
        case Expr::Kind::Pipe:
            return "(" + canonical_ast_expr(e->lhs) + " >> " + canonical_ast_expr(e->rhs) + ")";
        case Expr::Kind::ListLit: {
            std::string s = "[";
            for (size_t i = 0; i < e->elements.size(); ++i) {
                if (i > 0) s += ",";
                s += canonical_ast_expr(e->elements[i]);
            }
            s += "]";
            return s;
        }
    }
    return "";
}

std::string canonical_dim_expr(const DimExpr& de,
                               const std::unordered_map<std::string, std::string>* ident_remap = nullptr) {
    if (de.is_ellipsis) return "..";
    if (de.is_wildcard) {
        return de.default_expr ? ("_(" + canonical_ast_expr(de.default_expr) + ")") : "_";
    }
    if (de.expr && de.expr->kind == Expr::Kind::Ident && ident_remap) {
        auto it = ident_remap->find(de.expr->str_val);
        if (it != ident_remap->end()) return it->second;
    }
    return canonical_ast_expr(de.expr);
}

struct CanonicalArchWeight {
    DType                    dtype       = DType::F32;
    std::vector<std::string> dims;
    bool                     is_optional = false;
    bool                     is_frozen   = false;
    std::string              fallback_key;
    bool                     from_block  = false;
};

struct CanonicalArchCache {
    CacheMode   mode  = CacheMode::Append;
    DType       dtype = DType::F16;
    std::string len_expr;
    std::string dim_expr;
    bool operator==(const CanonicalArchCache& o) const {
        return mode == o.mode && dtype == o.dtype && len_expr == o.len_expr && dim_expr == o.dim_expr;
    }
};

struct CanonicalArchLayer {
    std::string count_expr;
    std::string prefix_str;
    bool operator==(const CanonicalArchLayer& o) const {
        return count_expr == o.count_expr && prefix_str == o.prefix_str;
    }
};

struct CanonicalArchData {
    std::unordered_map<std::string, std::string>         lets;
    std::unordered_map<std::string, CanonicalArchCache>  caches;
    std::unordered_map<std::string, CanonicalArchLayer>  layers;
    std::set<std::string>                                prefixes;
    std::unordered_map<std::string, CanonicalArchWeight> weights;
};

bool expand_arch_to_canonical(const ArchFn&                  arch_fn,
                              const std::vector<ImportDecl>& imports,
                              const std::string&             base_dir,
                              CanonicalArchData&             out) {
    if (!arch_fn.present) return false;

    std::unordered_map<std::string, std::string> top_weight_keys;
    std::unordered_map<std::string, const ImportDecl*> imp_map;
    for (const auto& imp : imports) imp_map[imp.alias] = &imp;

    auto str_lit_val = [](const ExprPtr& e) -> std::string {
        return (e && e->kind == Expr::Kind::StringLit) ? e->str_val : canonical_ast_expr(e);
    };

    auto expand_block = [&](const BlockDecl& bd, const std::string& layer_pfx) -> bool {
        auto iit = imp_map.find(bd.import_alias);
        if (iit == imp_map.end()) return false;
        std::string sub_src, resolved_id, disk_path;
        if (!resolve_oom_import(iit->second->path, base_dir, sub_src, resolved_id, &disk_path)) return false;
        OomModule sub_mod;
        std::vector<Diagnostic> sdiags;
        if (!parse_oom(sub_src, sub_mod, sdiags) || !sub_mod.arch_fn.present) return false;

        // Map sub-module `let` variables to parent `let` names when cfg.int("key", ...) matches a parent `let`
        std::unordered_map<std::string, std::string> ident_remap;
        for (const auto& sst : sub_mod.arch_fn.body) {
            if (!sst || sst->kind != Stmt::Kind::Let || sst->name.empty()) continue;
            if (out.lets.count(sst->name)) {
                ident_remap[sst->name] = sst->name;
            } else if (sst->expr && sst->expr->kind == Expr::Kind::Call &&
                       sst->expr->lhs && sst->expr->lhs->kind == Expr::Kind::Member &&
                       sst->expr->lhs->str_val == "int" && !sst->expr->args.empty() &&
                       sst->expr->args[0].value && sst->expr->args[0].value->kind == Expr::Kind::StringLit) {
                const std::string& ckey = sst->expr->args[0].value->str_val;
                if (out.lets.count(ckey)) ident_remap[sst->name] = ckey;
            }
        }

        BlockRemapContext ctx;
        ctx.inst_name    = bd.name;
        ctx.import_alias = bd.import_alias;
        ctx.layer_prefix = layer_pfx;
        ctx.sub_prefix   = bd.prefix_expr ? str_lit_val(bd.prefix_expr) : "";
        ctx.mapping      = bd.mapping;

        for (const auto& sst : sub_mod.arch_fn.body) {
            if (!sst) continue;
            if (sst->kind == Stmt::Kind::Weight) {
                const auto& wd = sst->weight_decl;
                const std::string k0 = str_lit_val(wd.tensor_name_expr);
                const std::string k_final = remap_block_member_name(k0, wd.name, &ctx, {}, -1, "", false);
                CanonicalArchWeight cw;
                cw.dtype       = wd.type.dtype;
                cw.is_optional = wd.is_optional;
                cw.is_frozen   = wd.is_frozen;
                cw.from_block  = true;
                for (const auto& d : wd.type.dims) {
                    cw.dims.push_back(canonical_dim_expr(d, &ident_remap));
                }
                out.weights[k_final] = std::move(cw);
            }
        }
        return true;
    };

    // Pass 1: collect lets, caches, layers, explicit weights, prefixes
    std::vector<std::pair<const WeightDecl*, std::string>> top_w_decls;
    std::vector<const BlockDecl*> top_blocks;
    std::vector<std::pair<const LayerDecl*, std::string>> layer_decls;

    for (const auto& st : arch_fn.body) {
        if (!st) continue;
        switch (st->kind) {
            case Stmt::Kind::Let:
                out.lets[st->name] = canonical_ast_expr(st->expr);
                break;
            case Stmt::Kind::Cache: {
                const auto& cd = st->cache_decl;
                out.caches[cd.name] = {cd.mode, cd.dtype, canonical_ast_expr(cd.len_expr), canonical_dim_expr(cd.dim_expr)};
                break;
            }
            case Stmt::Kind::Prefix:
                out.prefixes.insert(str_lit_val(st->prefix_decl.prefix_expr));
                break;
            case Stmt::Kind::Weight: {
                const auto& wd = st->weight_decl;
                std::string k = str_lit_val(wd.tensor_name_expr);
                top_weight_keys[wd.name] = k;
                top_w_decls.push_back({&wd, k});
                break;
            }
            case Stmt::Kind::Block:
                top_blocks.push_back(&st->block_decl);
                break;
            case Stmt::Kind::Layer: {
                const auto& ld = st->layer_decl;
                std::string lpfx = str_lit_val(ld.prefix_expr);
                out.layers[ld.name] = {canonical_ast_expr(ld.count_expr), lpfx};
                layer_decls.push_back({&ld, lpfx});
                break;
            }
            default:
                break;
        }
    }

    for (const auto& [wd, k] : top_w_decls) {
        CanonicalArchWeight cw;
        cw.dtype       = wd->type.dtype;
        cw.is_optional = wd->is_optional;
        cw.is_frozen   = wd->is_frozen;
        if (!wd->fallback_weight.empty()) {
            auto fit = top_weight_keys.find(wd->fallback_weight);
            cw.fallback_key = (fit != top_weight_keys.end()) ? fit->second : wd->fallback_weight;
        }
        for (const auto& d : wd->type.dims) cw.dims.push_back(canonical_dim_expr(d));
        out.weights[k] = std::move(cw);
    }

    for (const BlockDecl* bd : top_blocks) {
        if (!expand_block(*bd, "")) return false;
    }

    for (const auto& [ld, lpfx] : layer_decls) {
        for (const auto& wd : ld->weights) {
            std::string k = lpfx + str_lit_val(wd.tensor_name_expr);
            CanonicalArchWeight cw;
            cw.dtype       = wd.type.dtype;
            cw.is_optional = wd.is_optional;
            cw.is_frozen   = wd.is_frozen;
            for (const auto& d : wd.type.dims) cw.dims.push_back(canonical_dim_expr(d));
            out.weights[k] = std::move(cw);
        }
        for (const auto& pd : ld->prefixes) {
            out.prefixes.insert(lpfx + str_lit_val(pd.prefix_expr));
        }
        for (const auto& bd : ld->blocks) {
            if (!expand_block(bd, lpfx)) return false;
        }
    }
    return true;
}

bool arch_fns_semantically_equal(const OomModule&   current_mod,
                                 const OomModule&   synth_mod,
                                 const std::string& base_dir) {
    if (!arch_fn_contains_block(current_mod.arch_fn) && !arch_fn_contains_block(synth_mod.arch_fn)) {
        return false;
    }
    CanonicalArchData cur_data, syn_data;
    if (!expand_arch_to_canonical(current_mod.arch_fn, current_mod.imports, base_dir, cur_data)) return false;
    if (!expand_arch_to_canonical(synth_mod.arch_fn, current_mod.imports, base_dir, syn_data))   return false;

    if (cur_data.lets != syn_data.lets) return false;
    if (cur_data.caches != syn_data.caches) return false;
    if (cur_data.layers != syn_data.layers) return false;
    if (cur_data.prefixes != syn_data.prefixes) return false;
    if (cur_data.weights.size() != syn_data.weights.size()) return false;

    for (const auto& [k, cw] : cur_data.weights) {
        auto it = syn_data.weights.find(k);
        if (it == syn_data.weights.end()) return false;
        const auto& sw = it->second;
        if (cw.dims != sw.dims) return false;
        if (!cw.from_block && !sw.from_block) {
            if (cw.dtype != sw.dtype || cw.is_optional != sw.is_optional ||
                cw.is_frozen != sw.is_frozen || cw.fallback_key != sw.fallback_key) {
                return false;
            }
        }
    }
    return true;
}

std::string synthesize_arch_fn_from_model_ex(const io::ParsedModel&                 meta,
                                             const std::vector<ImportBlockPattern>& import_blocks) {
    const ModelConfig& cfg = meta.cfg;

    auto to_low = [](std::string s) {
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    auto ends_with = [](const std::string& s, const std::string& sfx) {
        return s.size() >= sfx.size() && s.compare(s.size() - sfx.size(), sfx.size(), sfx) == 0;
    };
    auto starts_with = [](const std::string& s, const std::string& pfx) {
        return s.rfind(pfx, 0) == 0;
    };

    // 1. Collect tensor dimensions, detect numbered layer groups & composite sub-module prefixes
    struct LayerSuffixAgg {
        std::string          suffix;
        DType                dtype = DType::F32;
        std::vector<int64_t> unified_dims; // -1 means wildcard `_` (differs across layers)
        bool                 dims_inited = false;
        std::set<int>        present_layers;
    };
    struct LayerGroupAgg {
        std::string                                     prefix;
        std::set<int>                                   indices;
        std::vector<std::string>                        suffix_order;
        std::unordered_map<std::string, LayerSuffixAgg> suffixes;
        // Composite prefix subtrees detected inside this layer stack (preserving first-seen order)
        std::vector<std::pair<std::string, std::string>> prefix_order; // {ident_hint, sub_prefix}
        std::unordered_set<std::string>                  prefix_seen;
    };

    // Detect whether a layer suffix belongs to a known composite operator subtree
    auto detect_layer_composite_prefix = [&](const std::string& suffix,
                                             std::string&       out_ident_hint,
                                             std::string&       out_prefix_str) -> bool {
        if (starts_with(suffix, "linear_attn.")) {
            out_ident_hint = "linear_attn";
            out_prefix_str = "linear_attn";
            return true;
        }
        if (starts_with(suffix, "ple.")) {
            out_ident_hint = "ple";
            out_prefix_str = "ple";
            return true;
        }
        if (starts_with(suffix, "attn_hyper_connection.")) {
            out_ident_hint = "attn_hc";
            out_prefix_str = "attn_hyper_connection";
            return true;
        }
        if (starts_with(suffix, "mlp_hyper_connection.")) {
            out_ident_hint = "mlp_hc";
            out_prefix_str = "mlp_hyper_connection";
            return true;
        }
        if (starts_with(suffix, "mlp.experts.") || starts_with(suffix, "mlp.shared_expert.") ||
            starts_with(suffix, "mlp.router.") || starts_with(suffix, "mlp.gate.weight")) {
            out_ident_hint = "mlp";
            out_prefix_str = "mlp";
            return true;
        }
        if (starts_with(suffix, "self_attn.indexer.")) {
            out_ident_hint = "self_attn";
            out_prefix_str = "self_attn";
            return true;
        }
        return false;
    };

    // Pre-scan to see if a layer group has QSA (`self_attn.indexer.`) or Sparse MoE (`mlp.experts.`)
    // so sibling `self_attn.*` / `mlp.*` tensors collapse cleanly under those composite prefixes too.
    std::unordered_set<std::string> groups_with_qsa;
    std::unordered_set<std::string> groups_with_moe;
    for (const auto& t : meta.tensors) {
        ParsedLayerName pl;
        if (split_numbered_layer_tensor(t.name, pl)) {
            if (starts_with(pl.suffix, "self_attn.indexer.")) groups_with_qsa.insert(pl.prefix);
            if (starts_with(pl.suffix, "mlp.experts."))       groups_with_moe.insert(pl.prefix);
        }
    }

    std::vector<std::string>                       group_order;
    std::unordered_map<std::string, LayerGroupAgg> candidate_groups;
    std::unordered_set<int64_t>                    all_tensor_dims;

    bool has_linear_attn_prefix = false;
    bool has_ple_prefix         = false;
    bool has_qsa_prefix         = false;
    bool has_hc_mixer_prefix    = false;
    bool has_mla_weights        = false;
    bool has_per_layer_embd     = false;
    bool any_bf16_layer_weight  = false;

    for (const auto& t : meta.tensors) {
        for (int64_t d : t.dims) {
            if (d > 0) all_tensor_dims.insert(d);
        }
        if (starts_with(t.name, "language_model.model.hyper_connection_mixer.")) {
            has_hc_mixer_prefix = true;
        }
        if (t.name.find("attn_kv_a") != std::string::npos) {
            has_mla_weights = true;
        }
        if (starts_with(t.name, "per_layer_")) {
            has_per_layer_embd = true;
        }
        ParsedLayerName pl;
        if (split_numbered_layer_tensor(t.name, pl)) {
            if (t.dtype == DType::BF16) any_bf16_layer_weight = true;
            if (!candidate_groups.count(pl.prefix)) {
                group_order.push_back(pl.prefix);
                candidate_groups[pl.prefix].prefix = pl.prefix;
            }
            auto& g = candidate_groups[pl.prefix];
            g.indices.insert(pl.index);

            std::string p_hint, p_str;
            bool is_comp = detect_layer_composite_prefix(pl.suffix, p_hint, p_str);
            if (!is_comp && groups_with_qsa.count(pl.prefix) && starts_with(pl.suffix, "self_attn.")) {
                is_comp = true;
                p_hint  = "self_attn";
                p_str   = "self_attn";
            }
            if (!is_comp && groups_with_moe.count(pl.prefix) && starts_with(pl.suffix, "mlp.")) {
                is_comp = true;
                p_hint  = "mlp";
                p_str   = "mlp";
            }
            if (is_comp) {
                if (p_str == "linear_attn") has_linear_attn_prefix = true;
                if (p_str == "ple")         has_ple_prefix         = true;
                if (p_str == "self_attn")   has_qsa_prefix         = true;
                if (g.prefix_seen.insert(p_str).second) {
                    g.prefix_order.push_back({p_hint, p_str});
                }
                continue;
            }

            auto& agg = g.suffixes[pl.suffix];
            if (!agg.dims_inited) {
                g.suffix_order.push_back(pl.suffix);
                agg.suffix       = pl.suffix;
                agg.dtype        = (t.dtype == DType::UNKNOWN) ? DType::F32 : t.dtype;
                agg.unified_dims = t.dims.empty() ? std::vector<int64_t>{1} : t.dims;
                agg.dims_inited  = true;
            } else {
                const std::vector<int64_t> cur = t.dims.empty() ? std::vector<int64_t>{1} : t.dims;
                if (cur.size() != agg.unified_dims.size()) {
                    if (cur.size() > agg.unified_dims.size()) agg.unified_dims.resize(cur.size(), -1);
                    for (auto& d : agg.unified_dims) d = -1;
                } else {
                    for (size_t k = 0; k < cur.size(); ++k) {
                        if (agg.unified_dims[k] != cur[k]) agg.unified_dims[k] = -1;
                    }
                }
            }
            agg.present_layers.insert(pl.index);
        }
    }

    int64_t n_embd       = cfg.get_any_or<int64_t>({"n_embd", "embedding_length", "hidden_size"}, 0);
    int64_t n_layer      = cfg.get_any_or<int64_t>({"n_layer", "block_count", "num_hidden_layers"}, 0);
    int64_t n_head       = cfg.get_any_or<int64_t>({"n_head", "attention.head_count", "num_attention_heads"}, 0);
    int64_t n_head_kv    = cfg.get_any_or<int64_t>({"n_head_kv", "attention.head_count_kv", "num_key_value_heads"}, 0);
    int64_t head_dim     = cfg.get_any_or<int64_t>({"head_dim", "attention.key_length"}, 0);
    int64_t n_ff         = cfg.get_any_or<int64_t>({"n_ff", "feed_forward_length", "intermediate_size"}, 0);
    int64_t n_vocab      = cfg.get_any_or<int64_t>({"n_vocab", "vocab_size"}, 0);
    int64_t kv_lora_rank = cfg.get_any_or<int64_t>({"attention.kv_lora_rank", "kv_lora_rank"}, 0);
    int64_t q_lora_rank  = cfg.get_any_or<int64_t>({"attention.q_lora_rank", "q_lora_rank"}, -1);
    int64_t qk_nope_dim  = cfg.get_any_or<int64_t>({"attention.key_length_mla", "qk_nope_dim"}, 0);
    int64_t qk_rope_dim  = cfg.get_any_or<int64_t>({"rope.dimension_count", "qk_rope_dim"}, 0);

    const bool is_mla = (kv_lora_rank > 0 || has_mla_weights);
    bool head_dim_from_mla = false;
    bool head_dim_derived  = false;
    if (head_dim <= 0 && is_mla && qk_nope_dim > 0 && qk_rope_dim > 0) {
        head_dim = qk_nope_dim + qk_rope_dim;
        head_dim_from_mla = true;
    } else if (head_dim <= 0 && n_embd > 0 && n_head > 0 && (n_embd % n_head) == 0) {
        head_dim = n_embd / n_head;
        head_dim_derived = true;
    }
    if (n_vocab <= 0) {
        for (const char* k : {"token_embd.weight", "model.embed_tokens.weight",
                              "language_model.model.embed_tokens.weight", "decoder.proj_out.weight"}) {
            if (auto it = meta.weight_shapes.find(k);
                it != meta.weight_shapes.end() && it->second.dims.size() >= 2 && it->second.dims[1] > 0) {
                n_vocab = it->second.dims[1];
                break;
            }
        }
    }

    // Decide which candidate groups are genuine repeated layer stacks
    std::unordered_set<std::string> promoted_prefixes;
    for (const auto& pfx : group_order) {
        const auto& g = candidate_groups[pfx];
        if (g.indices.empty()) continue;
        const int min_idx = *g.indices.begin();
        const int max_idx = *g.indices.rbegin();
        const bool multi_layer = g.indices.size() >= 2;
        const bool single_known_layer = (g.indices.size() == 1 && min_idx == 0 && n_layer == 1);
        const bool contiguous = (g.indices.size() == static_cast<size_t>(max_idx + 1));
        if ((multi_layer || single_known_layer) && min_idx == 0 && contiguous && max_idx < 4096) {
            promoted_prefixes.insert(pfx);
        }
    }

    // Top-level non-layer tensors (preserving file order), collapsing top-level `hc_mixer` subtree
    std::vector<const io::RawTensorData*> top_tensors;
    bool has_attn_kv_weights = false;
    bool has_qkv_weights     = false;
    bool attn_k_varies       = false;
    const io::RawTensorData* embd_tensor = nullptr;
    const io::RawTensorData* out_head_tensor = nullptr;

    for (const auto& t : meta.tensors) {
        const std::string low = to_low(t.name);
        if (low.find("attn_qkv") != std::string::npos || low.find("attn.qkv") != std::string::npos) {
            has_qkv_weights = true;
        }
        if ((low.find("attn_k.") != std::string::npos || low.find("k_proj.") != std::string::npos) &&
            low.find("norm") == std::string::npos) {
            has_attn_kv_weights = true;
        }
        if (t.name == "token_embd.weight" || t.name == "model.embed_tokens.weight" ||
            t.name == "language_model.model.embed_tokens.weight") {
            embd_tensor = &t;
        }
        if (t.name == "output.weight" || t.name == "lm_head.weight" ||
            t.name == "language_model.lm_head.weight") {
            out_head_tensor = &t;
        }
        if (has_hc_mixer_prefix && starts_with(t.name, "language_model.model.hyper_connection_mixer.")) {
            continue;
        }
        ParsedLayerName pl;
        if (split_numbered_layer_tensor(t.name, pl) && promoted_prefixes.count(pl.prefix)) {
            continue;
        }
        top_tensors.push_back(&t);
    }

    for (const auto& pfx : group_order) {
        if (!promoted_prefixes.count(pfx)) continue;
        const auto& g = candidate_groups[pfx];
        for (const auto& [sfx, agg] : g.suffixes) {
            if ((sfx == "attn_k.weight" || sfx == "self_attn.k_proj.weight") &&
                agg.unified_dims.size() == 2 && agg.unified_dims[1] < 0) {
                attn_k_varies = true;
            }
        }
    }

    // 2. Collect `let` hyperparameter bindings & symbolic dimension table
    struct LetBinding {
        std::string name;
        std::string rhs_expr;
        int64_t     dim_val = 0; // > 0 if usable as symbolic tensor feature dimension
    };
    std::vector<LetBinding> let_bindings;
    std::unordered_set<std::string> top_used_idents;
    std::unordered_map<std::string, int64_t> sym_dim_vals;

    auto add_let = [&](const std::string& name, const std::string& rhs, int64_t sym_dim_val = 0) {
        if (top_used_idents.count(name)) return;
        top_used_idents.insert(name);
        let_bindings.push_back({name, rhs, sym_dim_val});
        if (sym_dim_val > 0) sym_dim_vals[name] = sym_dim_val;
    };

    if (n_embd > 0)    add_let("n_embd",    "cfg.int(\"n_embd\", " + std::to_string(n_embd) + ")", n_embd);
    if (n_layer > 0)   add_let("n_layer",   "cfg.int(\"n_layer\", " + std::to_string(n_layer) + ")", 0);
    if (n_head > 0)    add_let("n_head",    "cfg.int(\"n_head\", " + std::to_string(n_head) + ")", 0);
    if (n_head_kv > 0) add_let("n_head_kv", "cfg.int(\"n_head_kv\", " + std::to_string(n_head_kv) + ")", 0);

    if (is_mla) {
        if (kv_lora_rank > 0) {
            add_let("kv_lora_rank", "cfg.int(\"attention.kv_lora_rank\", " + std::to_string(kv_lora_rank) + ")", kv_lora_rank);
        }
        if (q_lora_rank >= 0) {
            add_let("q_lora_rank", "cfg.int(\"attention.q_lora_rank\", " + std::to_string(q_lora_rank) + ")", q_lora_rank > 0 ? q_lora_rank : 0);
        }
        if (qk_nope_dim > 0) {
            add_let("qk_nope_dim", "cfg.int(\"attention.key_length_mla\", " + std::to_string(qk_nope_dim) + ")", 0);
        }
        if (qk_rope_dim > 0) {
            add_let("qk_rope_dim", "cfg.int(\"rope.dimension_count\", " + std::to_string(qk_rope_dim) + ")", 0);
        }
    }

    if (head_dim > 0) {
        if (head_dim_from_mla) {
            add_let("head_dim", "qk_nope_dim + qk_rope_dim", head_dim);
        } else if (head_dim_derived) {
            add_let("head_dim", "cfg.int(\"head_dim\", n_embd / max(1, n_head))", head_dim);
        } else {
            add_let("head_dim", "cfg.int(\"head_dim\", " + std::to_string(head_dim) + ")", head_dim);
        }
    }

    // ALWAYS emit `q_dim` and `kv_dim` when `n_head > 0 && head_dim > 0` (`n_head_kv > 0`)
    const int64_t q_dim  = (n_head > 0 && head_dim > 0) ? (n_head * head_dim) : 0;
    const int64_t kv_dim = (n_head_kv > 0 && head_dim > 0) ? (n_head_kv * head_dim) : 0;
    if (q_dim > 0) {
        add_let("q_dim", "n_head * head_dim", q_dim);
    }
    if (kv_dim > 0) {
        add_let("kv_dim", "n_head_kv * head_dim", kv_dim);
    }
    if (n_ff > 0)    add_let("n_ff",    "cfg.int(\"n_ff\", " + std::to_string(n_ff) + ")", n_ff);
    if (n_vocab > 0) add_let("n_vocab", "cfg.int(\"n_vocab\", " + std::to_string(n_vocab) + ")", n_vocab);

    // Custom non-transformer integer shape keys in `meta.cfg` (e.g. `in_dim`, `hidden1`, `n_mels`, `input_dim`, `patch_dim`)
    static const std::unordered_set<std::string> kSkipCustomKeys = {
        "n_ctx", "seq_len", "context_length", "bos_id", "eos_id", "file_type",
        "quantization_version", "sliding_window", "tie_word_embeddings",
        "full_attention_interval", "linear_conv_kernel_dim", "hc_count",
        "ngram_size", "ple_conv_kernel_size", "kv_lora_rank", "q_lora_rank",
        "qk_nope_dim", "qk_rope_dim",
        "n_embd", "n_layer", "n_head", "n_head_kv", "head_dim", "q_dim", "kv_dim",
        "n_ff", "n_vocab", "vocab_size", "block_count", "embedding_length",
        "feed_forward_length", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads"
    };
    if (cfg.raw().is_object()) {
        std::map<std::string, int64_t> custom_int_dims;
        for (auto it = cfg.raw().begin(); it != cfg.raw().end(); ++it) {
            const std::string& k = it.key();
            if (k.find('.') != std::string::npos) continue;
            if (kSkipCustomKeys.count(k) || !is_valid_oom_ident(k)) continue;
            if (!it.value().is_number_integer()) continue;
            const int64_t val = it.value().get<int64_t>();
            if (val > 0 && all_tensor_dims.count(val)) {
                custom_int_dims[k] = val;
            }
        }
        for (const auto& [k, val] : custom_int_dims) {
            add_let(k, "cfg.int(\"" + escape_oom_string(k) + "\", " + std::to_string(val) + ")", val);
        }
    }

    // Rich architecture control hyperparameters (sliding_window, GDN/SSM, HC/PLE, floats, bools, lists)
    const int64_t sliding_window = cfg.get_any_or<int64_t>({"sliding_window", "attention.sliding_window"}, 0);
    if (sliding_window > 0) {
        add_let("sliding_window", "cfg.int(\"sliding_window\", " + std::to_string(sliding_window) + ")", 0);
    }
    if (cfg.has("full_attention_interval")) {
        add_let("full_attention_interval",
                "cfg.int(\"full_attention_interval\", " + std::to_string(cfg.get_i64("full_attention_interval", 4)) + ")", 0);
    }
    const int64_t linear_conv_k = cfg.get_i64("linear_conv_kernel_dim", 0);
    if (linear_conv_k > 0 || has_linear_attn_prefix) {
        add_let("linear_conv_kernel_dim",
                "cfg.int(\"linear_conv_kernel_dim\", " + std::to_string(linear_conv_k > 0 ? linear_conv_k : 4) + ")", 0);
    }
    const int64_t hc_count = cfg.get_i64("hc_count", 0);
    if (hc_count > 0 || has_hc_mixer_prefix) {
        add_let("hc_count", "cfg.int(\"hc_count\", " + std::to_string(hc_count > 0 ? hc_count : 4) + ")", 0);
    }
    const int64_t ngram_size = cfg.get_i64("ngram_size", 0);
    const int64_t ple_conv_k = cfg.get_i64("ple_conv_kernel_size", 0);
    if (ngram_size > 0 || has_ple_prefix) {
        add_let("ngram_size", "cfg.int(\"ngram_size\", " + std::to_string(ngram_size > 0 ? ngram_size : 3) + ")", 0);
        add_let("ple_conv_kernel_size",
                "cfg.int(\"ple_conv_kernel_size\", " + std::to_string(ple_conv_k > 0 ? ple_conv_k : 4) + ")", 0);
    }

    const double rms_eps = cfg.get_any_or<double>({"rms_norm_eps", "rms_eps", "attention.layer_norm_rms_epsilon"}, 0.0);
    const double post_norm_eps = cfg.get_double("post_norm_eps", 0.0);
    const double rope_base = cfg.get_any_or<double>({"rope_freq_base", "rope_base", "rope.freq_base", "rope_theta"}, 0.0);
    const double swa_rope_base = cfg.get_double("swa_rope_base", 0.0);
    const double global_rope_base = cfg.get_double("global_rope_base", 0.0);
    const double partial_rotary = cfg.get_double("partial_rotary_factor", 0.0);
    const double logit_scale = cfg.get_any_or<double>({"logit_scale", "output_multiplier"}, 0.0);
    const double softcap = cfg.get_any_or<double>({"final_logit_softcapping", "attn_logit_softcapping"}, 0.0);
    const bool has_transformer_meta = (n_layer > 0 || n_head > 0 || has_attn_kv_weights);

    if (rms_eps > 0.0 && (has_transformer_meta || cfg.has("attention.layer_norm_rms_epsilon") || cfg.has("rms_norm_eps"))) {
        add_let("rms_norm_eps", "cfg.float(\"rms_eps\", " + format_oom_float_lit(rms_eps) + ")", 0);
    }
    if (post_norm_eps > 0.0) {
        add_let("post_norm_eps", "cfg.float(\"post_norm_eps\", " + format_oom_float_lit(post_norm_eps) + ")", 0);
    }
    if (swa_rope_base > 0.0) {
        add_let("swa_rope_base", "cfg.float(\"swa_rope_base\", " + format_oom_float_lit(swa_rope_base) + ")", 0);
    }
    if (global_rope_base > 0.0) {
        add_let("global_rope_base", "cfg.float(\"global_rope_base\", " + format_oom_float_lit(global_rope_base) + ")", 0);
    }
    if (rope_base > 0.0 && swa_rope_base <= 0.0 &&
        (has_transformer_meta || cfg.has("rope.freq_base") || cfg.has("rope_theta") || cfg.has("rope_freq_base"))) {
        add_let("rope_freq_base", "cfg.float(\"rope_base\", " + format_oom_float_lit(rope_base) + ")", 0);
    }
    if (partial_rotary > 0.0) {
        add_let("partial_rotary_factor", "cfg.float(\"partial_rotary_factor\", " + format_oom_float_lit(partial_rotary) + ")", 0);
    }
    if (logit_scale > 0.0) {
        add_let("logit_scale", "cfg.float(\"logit_scale\", " + format_oom_float_lit(logit_scale) + ")", 0);
    }
    if (softcap > 0.0) {
        add_let("softcap", "cfg.float(\"final_logit_softcapping\", " + format_oom_float_lit(softcap) + ")", 0);
    }
    if (cfg.has("attn_output_gate")) {
        add_let("attn_output_gate",
                std::string("cfg.bool(\"attn_output_gate\", ") + (cfg.get_bool("attn_output_gate", true) ? "true)" : "false)"), 0);
    }
    if (cfg.has("rms_norm_add_one")) {
        add_let("norm_add_one",
                std::string("cfg.bool(\"rms_norm_add_one\", ") + (cfg.get_bool("rms_norm_add_one", false) ? "true)" : "false)"), 0);
    }
    if (has_hc_mixer_prefix || (hc_count > 0 && cfg.has("tie_word_embeddings"))) {
        add_let("tie_word_embeddings",
                std::string("cfg.bool(\"tie_word_embeddings\", ") + (cfg.get_bool("tie_word_embeddings", false) ? "true)" : "false)"), 0);
    }
    if (cfg.has("ple_layer_ids") || has_ple_prefix) {
        add_let("ple_layer_ids", "cfg.int_list(\"ple_layer_ids\")", 0);
    }
    if (cfg.has("layer_types") || has_linear_attn_prefix) {
        add_let("layer_types", "cfg.str_list(\"layer_types\")", 0);
    }

    // Build unambiguous value -> symbolic name map (fallback when tensor role rule doesn't apply)
    std::unordered_map<int64_t, int> dim_value_counts;
    std::unordered_map<int64_t, std::string> dim_value_name;
    for (const auto& lb : let_bindings) {
        if (lb.dim_val > 0) {
            dim_value_counts[lb.dim_val]++;
            dim_value_name[lb.dim_val] = lb.name;
        }
    }

    auto sym_matches = [&](const std::string& sym, int64_t d) -> bool {
        auto it = sym_dim_vals.find(sym);
        return it != sym_dim_vals.end() && it->second == d;
    };
    auto sym_scaled_matches = [&](int64_t mult, const std::string& sym, int64_t d) -> std::string {
        auto it = sym_dim_vals.find(sym);
        if (it != sym_dim_vals.end() && it->second > 0 && it->second * mult == d) {
            return std::to_string(mult) + " * " + sym;
        }
        return "";
    };

    const bool use_separate_qkv_dims = (has_attn_kv_weights || is_mla) && !has_qkv_weights;

    auto format_dim_fallback = [&](int64_t d) -> std::string {
        if (d <= 0) return "_";
        auto cit = dim_value_counts.find(d);
        if (cit != dim_value_counts.end() && cit->second == 1) {
            return dim_value_name[d];
        }
        return std::to_string(d);
    };

    auto format_role_dim = [&](const std::string& tensor_name,
                               const std::vector<int64_t>& dims,
                               size_t axis) -> std::string {
        const int64_t d = dims[axis];
        if (d <= 0) return "_";
        const std::string low = to_low(tensor_name);
        const size_t rank = dims.size();

        // 3D Conv1D: [Cin, K, Cout]
        if (rank == 3) {
            if (axis == 1) return std::to_string(d); // kernel width stays concrete integer (e.g. 3)
            if (axis == 0) {
                if (low.find("conv1") != std::string::npos && sym_matches("n_mels", d)) return "n_mels";
                if (sym_matches("n_embd", d)) return "n_embd";
            }
            if (axis == 2) {
                if (sym_matches("n_embd", d)) return "n_embd";
            }
            return format_dim_fallback(d);
        }

        // 2D Linear / Embedding weights: [In, Out]
        if (rank == 2) {
            if (low.find("token_embd") != std::string::npos || low.find("embed_tokens") != std::string::npos ||
                low == "output.weight" || low == "lm_head.weight" || low == "language_model.lm_head.weight" ||
                low.find("proj_out") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d))  return "n_embd";
                if (axis == 1 && sym_matches("n_vocab", d)) return "n_vocab";
            }
            if (low.find("per_layer_token_embd") != std::string::npos) {
                if (axis == 0) return "_";
                if (axis == 1 && sym_matches("n_vocab", d)) return "n_vocab";
            }
            if (low.find("per_layer_model_proj") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1) return "_";
            }
            if (low.find("qkv") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1) {
                    if (auto s = sym_scaled_matches(3, "n_embd", d); !s.empty()) return s;
                    if (auto s = sym_scaled_matches(3, "q_dim", d);  !s.empty()) return s;
                }
            }
            if (low.find("attn_q_a") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1) return sym_matches("q_lora_rank", d) ? "q_lora_rank" : "_";
            }
            if (low.find("attn_kv_a") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1) return sym_matches("kv_lora_rank", d) ? "kv_lora_rank" : "_";
            }
            if (low.find("attn_q_b") != std::string::npos) {
                if (axis == 0) return sym_matches("q_lora_rank", d) ? "q_lora_rank" : "_";
                if (axis == 1 && sym_matches("q_dim", d)) return "q_dim";
            }
            if (low.find("attn_k_b") != std::string::npos || low.find("attn_v_b") != std::string::npos) {
                if (axis == 0) return sym_matches("kv_lora_rank", d) ? "kv_lora_rank" : "_";
                if (axis == 1 && sym_matches("q_dim", d)) return "q_dim";
            }
            if (low.find("attn_q.") != std::string::npos || low.find("q_proj.") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1) {
                    if (use_separate_qkv_dims && sym_matches("q_dim", d)) return "q_dim";
                    if (auto s = sym_scaled_matches(2, "q_dim", d); !s.empty()) return s;
                    if (sym_matches("n_embd", d)) return "n_embd";
                }
            }
            if (low.find("attn_gate.") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1) {
                    if (use_separate_qkv_dims && sym_matches("q_dim", d)) return "q_dim";
                    if (sym_matches("n_embd", d)) return "n_embd";
                }
            }
            if (low.find("attn_k.") != std::string::npos || low.find("attn_v.") != std::string::npos ||
                low.find("k_proj.") != std::string::npos || low.find("v_proj.") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1) {
                    if (attn_k_varies) return "_";
                    if (sym_matches("kv_dim", d)) return "kv_dim";
                    if (use_separate_qkv_dims && sym_matches("q_dim", d)) return "q_dim";
                    if (sym_matches("n_embd", d)) return "n_embd";
                }
            }
            if (low.find("cross_attn.") != std::string::npos) {
                if (sym_matches("n_embd", d)) return "n_embd";
            }
            if (low.find("attn_output.") != std::string::npos || low.find("attn_out.") != std::string::npos ||
                low.find("attn.out.") != std::string::npos || low.find("o_proj.") != std::string::npos) {
                if (axis == 0) {
                    if (use_separate_qkv_dims && sym_matches("q_dim", d)) return "q_dim";
                    if (sym_matches("n_embd", d)) return "n_embd";
                }
                if (axis == 1 && sym_matches("n_embd", d)) return "n_embd";
            }
            if (low.find("ffn_gate") != std::string::npos || low.find("ffn_up") != std::string::npos ||
                low.find("gate_proj") != std::string::npos || low.find("up_proj") != std::string::npos ||
                low.find("mlp.0") != std::string::npos || low.find("mlp.fc1") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1 && sym_matches("n_ff", d))   return "n_ff";
            }
            if (low.find("ffn_down") != std::string::npos || low.find("down_proj") != std::string::npos ||
                low.find("mlp.2") != std::string::npos || low.find("mlp.fc2") != std::string::npos) {
                if (axis == 0 && sym_matches("n_ff", d))   return "n_ff";
                if (axis == 1 && sym_matches("n_embd", d)) return "n_embd";
            }
            if (low.find("mel_head") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1 && sym_matches("n_mels", d)) return "n_mels";
            }
            if (low.find("patch_embed") != std::string::npos || low.find("patch_embd") != std::string::npos) {
                if (axis == 0 && sym_matches("input_dim", d)) return "input_dim";
                if (axis == 0 && sym_matches("n_embd", d))    return "n_embd";
                if (axis == 1 && sym_matches("n_embd", d))    return "n_embd";
            }
            if (low.find("unpatch") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d))    return "n_embd";
                if (axis == 1 && sym_matches("patch_dim", d)) return "patch_dim";
            }
            if (low.find("mm.0") != std::string::npos) {
                if (auto s = sym_scaled_matches(4, "n_embd", d); !s.empty()) return s;
            }
            if (low.find("mm.2") != std::string::npos) {
                if (axis == 0) {
                    if (auto s = sym_scaled_matches(4, "n_embd", d); !s.empty()) return s;
                }
                if (axis == 1 && sym_matches("n_vocab", d)) return "n_vocab";
            }
            if (low == "fc1.weight") {
                if (axis == 0 && sym_matches("in_dim", d))  return "in_dim";
                if (axis == 1 && sym_matches("hidden1", d)) return "hidden1";
            }
            if (low == "fc2.weight") {
                if (axis == 0 && sym_matches("hidden1", d)) return "hidden1";
                if (axis == 1 && sym_matches("hidden2", d)) return "hidden2";
                if (axis == 1 && sym_matches("out_dim", d)) return "out_dim";
            }
            if (low == "fc3.weight") {
                if (axis == 0 && sym_matches("hidden2", d)) return "hidden2";
                if (axis == 1 && sym_matches("out_dim", d)) return "out_dim";
            }
            if (low.find("inp_gate") != std::string::npos) {
                if (axis == 0 && sym_matches("n_embd", d)) return "n_embd";
                if (axis == 1 && has_per_layer_embd) return "_";
            }
            if (low == "proj.weight") {
                if (axis == 0 && has_per_layer_embd) return "_";
                if (axis == 1 && sym_matches("n_embd", d)) return "n_embd";
            }
            return format_dim_fallback(d);
        }

        // 1D Bias / Norm / Scale weights: [D]
        if (rank == 1) {
            if (low == "rope_freqs.weight" || low == "per_layer_proj_norm.weight") return "_";
            if (low.find("q_norm") != std::string::npos || low.find("k_norm") != std::string::npos ||
                low.find("query_layernorm") != std::string::npos || low.find("key_layernorm") != std::string::npos) {
                if (sym_matches("head_dim", d)) return "head_dim";
            }
            if (low.find("attn_kv_a_norm") != std::string::npos) {
                return sym_matches("kv_lora_rank", d) ? "kv_lora_rank" : "_";
            }
            if (low.find("attn_q_a_norm") != std::string::npos) {
                return sym_matches("q_lora_rank", d) ? "q_lora_rank" : "_";
            }
            if (low.find("qkv") != std::string::npos) {
                if (auto s = sym_scaled_matches(3, "n_embd", d); !s.empty()) return s;
            }
            if (low.find("attn_q.bias") != std::string::npos || low.find("q_proj.bias") != std::string::npos) {
                if (use_separate_qkv_dims && sym_matches("q_dim", d)) return "q_dim";
            }
            if (low.find("attn_k.bias") != std::string::npos || low.find("attn_v.bias") != std::string::npos ||
                low.find("k_proj.bias") != std::string::npos || low.find("v_proj.bias") != std::string::npos) {
                if (sym_matches("kv_dim", d)) return "kv_dim";
            }
            if (low.find("ffn_up.bias") != std::string::npos || low.find("ffn_gate.bias") != std::string::npos) {
                if (sym_matches("n_ff", d)) return "n_ff";
            }
            if (low.find("mel_head.bias") != std::string::npos && sym_matches("n_mels", d))    return "n_mels";
            if (low.find("unpatch.bias") != std::string::npos && sym_matches("patch_dim", d))  return "patch_dim";
            if (low.find("mm.0.bias") != std::string::npos) {
                if (auto s = sym_scaled_matches(4, "n_embd", d); !s.empty()) return s;
            }
            if (low.find("mm.2.bias") != std::string::npos && sym_matches("n_vocab", d)) return "n_vocab";
            if (low == "fc1.bias" && sym_matches("hidden1", d)) return "hidden1";
            if (low == "fc2.bias" && sym_matches("hidden2", d)) return "hidden2";
            if (low == "fc3.bias" && sym_matches("out_dim", d)) return "out_dim";
            if (low.find("layer_output_scale") != std::string::npos && d == 1) return "1";
            if (low.find("norm") != std::string::npos || low.find("ln") != std::string::npos ||
                low.find("conv") != std::string::npos || low.find("patch_embed") != std::string::npos ||
                low.find("patch_embd") != std::string::npos || low.find("attn_out") != std::string::npos ||
                low.find("ffn_down") != std::string::npos) {
                if (sym_matches("n_embd", d)) return "n_embd";
            }
            return format_dim_fallback(d);
        }

        return format_dim_fallback(d);
    };

    auto format_dims_for_tensor = [&](const std::string& tensor_name, const std::vector<int64_t>& dims) -> std::string {
        std::string s = "[";
        if (dims.empty()) {
            s += "1";
        } else {
            for (size_t i = 0; i < dims.size(); ++i) {
                if (i > 0) s += ", ";
                s += format_role_dim(tensor_name, dims, i);
            }
        }
        s += "]";
        return s;
    };

    auto dtype_text = [](DType dt) -> std::string {
        if (dt == DType::UNKNOWN) return "f32";
        return oom_dtype_str(dt);
    };

    // Determine cache list before naming top-level weights so identifiers never collide
    struct CacheLine {
        std::string name;
        std::string decl_rhs;
    };
    std::vector<CacheLine> cache_lines;
    const std::string kv_dt = (has_linear_attn_prefix || has_qsa_prefix || any_bf16_layer_weight) ? "bf16" : "f16";

    if (sliding_window > 0 && has_attn_kv_weights) {
        const std::string dim_s = (attn_k_varies || kv_dim <= 0) ? "_" : "kv_dim";
        cache_lines.push_back({"k_swa_cache",    "Ring<" + kv_dt + ">[sliding_window, " + dim_s + "];"});
        cache_lines.push_back({"v_swa_cache",    "Ring<" + kv_dt + ">[sliding_window, " + dim_s + "];"});
        cache_lines.push_back({"k_global_cache", "Append<" + kv_dt + ">[0, " + dim_s + "];"});
        cache_lines.push_back({"v_global_cache", "Append<" + kv_dt + ">[0, " + dim_s + "];"});
    } else if (has_qsa_prefix) {
        cache_lines.push_back({"k_cache",     "Append<bf16>[0, _];"});
        cache_lines.push_back({"v_cache",     "Append<bf16>[0, _];"});
        cache_lines.push_back({"idx_k_cache", "Append<bf16>[0, _];"});
    } else if (is_mla && q_dim > 0) {
        cache_lines.push_back({"k_cache", "Append<" + kv_dt + ">[0, q_dim];"});
        cache_lines.push_back({"v_cache", "Append<" + kv_dt + ">[0, q_dim];"});
    } else if (kv_dim > 0 && has_attn_kv_weights) {
        cache_lines.push_back({"k_cache", "Append<" + kv_dt + ">[0, kv_dim];"});
        cache_lines.push_back({"v_cache", "Append<" + kv_dt + ">[0, kv_dim];"});
    }
    if (has_linear_attn_prefix) {
        cache_lines.push_back({"ssm_conv",  "Ring<bf16>[max(1, linear_conv_kernel_dim - 1), _];"});
        cache_lines.push_back({"ssm_state", "Set<f32>[1, _];"});
    }
    if (has_ple_prefix) {
        cache_lines.push_back({"ple_tok_hist", "Ring<i64>[max(1, ngram_size - 1), 1];"});
        cache_lines.push_back({"ple_conv",     "Ring<bf16>[max(1, (ple_conv_kernel_size - 1) * ngram_size), _];"});
    }
    for (const auto& cl : cache_lines) top_used_idents.insert(cl.name);
    if (has_hc_mixer_prefix) top_used_idents.insert("hc_mixer");

    std::unordered_map<std::string, std::string> group_idents;
    for (const auto& pfx : group_order) {
        if (!promoted_prefixes.count(pfx)) continue;
        std::string raw_grp = pfx;
        while (!raw_grp.empty() && raw_grp.back() == '.') raw_grp.pop_back();
        if (raw_grp.empty()) raw_grp = "blk";
        group_idents[pfx] = sanitize_oom_ident(raw_grp, top_used_idents, /*strip_weight_suffix=*/false);
    }

    // Build top-level weight entries (with tied output / `fallback(...)` synthesis)
    struct WeightLine {
        std::string header; // `weight ident("name"):`
        std::string type;   // `f32[...]`
        std::string mods;   // `optional`, `fallback(...)`, etc.
    };
    std::vector<WeightLine> top_weight_lines;
    std::string embd_ident;

    for (const auto* t : top_tensors) {
        const std::string ident = sanitize_oom_ident(t->name, top_used_idents, /*strip_weight_suffix=*/true);
        if (t == embd_tensor) embd_ident = ident;
        std::string mods;
        if (t == out_head_tensor && !embd_ident.empty()) {
            mods = "fallback(" + embd_ident + ")";
        } else if (t->name == "rope_freqs.weight" || starts_with(t->name, "per_layer_") ||
                   ((starts_with(t->name, "v.") || starts_with(t->name, "mm.")) && ends_with(t->name, ".bias"))) {
            mods = "optional";
        }
        top_weight_lines.push_back({
            "weight " + ident + "(\"" + escape_oom_string(t->name) + "\"):",
            dtype_text(t->dtype) + format_dims_for_tensor(t->name, t->dims),
            std::move(mods)
        });
    }

    // Synthesize tied output head with `fallback(<embd_ident>)` when checkpoint shares embed/output weights
    const bool is_causal_lm_tied =
        (embd_tensor != nullptr && out_head_tensor == nullptr && !embd_ident.empty() && n_embd > 0 && n_vocab > 0 &&
         (cfg.get_bool("tie_word_embeddings", false) || has_attn_kv_weights || is_mla || has_qsa_prefix));
    if (is_causal_lm_tied) {
        std::string out_tensor_name = "output.weight";
        std::string out_raw_ident   = "output";
        if (embd_tensor->name == "language_model.model.embed_tokens.weight") {
            out_tensor_name = "language_model.lm_head.weight";
            out_raw_ident   = "language_model_lm_head";
        } else if (embd_tensor->name == "model.embed_tokens.weight") {
            out_tensor_name = "lm_head.weight";
            out_raw_ident   = "lm_head";
        }
        const std::string out_ident = sanitize_oom_ident(out_raw_ident, top_used_idents, /*strip_weight_suffix=*/true);
        top_weight_lines.push_back({
            "weight " + out_ident + "(\"" + escape_oom_string(out_tensor_name) + "\"):",
            dtype_text(embd_tensor->dtype) + "[n_embd, n_vocab]",
            "fallback(" + embd_ident + ")"
        });
    }

    // Emit aligned weight lines matching `format_oom_source` rules identically
    auto emit_aligned_weights = [&](std::ostringstream& oss, const std::string& indent,
                                    const std::vector<WeightLine>& wlines) {
        constexpr size_t kMaxWeightHeader = 72;
        constexpr size_t kMaxWeightType   = 40;
        size_t max_hdr = 0;
        size_t max_mod_type = 0;
        if (wlines.size() >= 2) {
            for (const auto& wl : wlines) {
                if (wl.header.size() <= kMaxWeightHeader) max_hdr = std::max(max_hdr, wl.header.size());
                if (!wl.mods.empty() && wl.type.size() <= kMaxWeightType) {
                    max_mod_type = std::max(max_mod_type, wl.type.size());
                }
            }
        }
        for (const auto& wl : wlines) {
            const size_t pad1 = (wlines.size() >= 2 && wl.header.size() <= max_hdr)
                                    ? (max_hdr - wl.header.size() + 1)
                                    : 1;
            oss << indent << wl.header << std::string(pad1, ' ') << wl.type;
            if (!wl.mods.empty()) {
                const size_t pad2 = (wlines.size() >= 2 && wl.type.size() <= max_mod_type)
                                        ? (max_mod_type - wl.type.size() + 1)
                                        : 1;
                oss << std::string(pad2, ' ') << wl.mods;
            }
            oss << ";\n";
        }
    };

    // 3. Render `fn arch(cfg: Config) -> Arch { ... }` with mandatory English comment & clean alignment
    std::ostringstream out;
    out << "fn arch(cfg: Config) -> Arch {\n";
    out << "    // The following code is generated from @use; please do not modify.\n";

    if (!let_bindings.empty()) {
        size_t max_lhs = 0;
        if (let_bindings.size() >= 2) {
            for (const auto& lb : let_bindings) {
                const size_t l = 4 + lb.name.size(); // `let <name>`
                if (l <= 32) max_lhs = std::max(max_lhs, l);
            }
        }
        for (const auto& lb : let_bindings) {
            const std::string lhs = "let " + lb.name;
            size_t pad = (let_bindings.size() >= 2 && lhs.size() <= max_lhs) ? (max_lhs - lhs.size() + 1) : 1;
            if (pad > 29) pad = 1;
            out << "    " << lhs << std::string(pad, ' ') << "= " << lb.rhs_expr << ";\n";
        }
    }

    if (!top_weight_lines.empty() || has_hc_mixer_prefix) {
        if (!let_bindings.empty()) out << "\n";
        emit_aligned_weights(out, "    ", top_weight_lines);
        if (has_hc_mixer_prefix) {
            out << "    prefix hc_mixer(\"language_model.model.hyper_connection_mixer\");\n";
        }
    }

    if (!cache_lines.empty()) {
        out << "\n";
        size_t max_ch = 0;
        if (cache_lines.size() >= 2) {
            for (const auto& cl : cache_lines) {
                const size_t l = 6 + cl.name.size() + 1; // `cache <name>:`
                if (l <= 36) max_ch = std::max(max_ch, l);
            }
        }
        for (const auto& cl : cache_lines) {
            const std::string hdr = "cache " + cl.name + ":";
            size_t pad = (cache_lines.size() >= 2 && hdr.size() <= max_ch) ? (max_ch - hdr.size() + 1) : 1;
            if (pad > 29) pad = 1;
            out << "    " << hdr << std::string(pad, ' ') << cl.decl_rhs << "\n";
        }
    }

    for (const auto& pfx : group_order) {
        if (!promoted_prefixes.count(pfx)) continue;
        const auto& g = candidate_groups[pfx];
        const int count = *g.indices.rbegin() + 1;
        const std::string count_expr = (n_layer > 0 && count == n_layer) ? "n_layer" : std::to_string(count);
        const std::string grp_ident  = group_idents[pfx];
        const std::string pat        = escape_oom_string(pfx) + "{l}.";

        out << "\n";
        out << "    layer " << grp_ident << "[" << count_expr << "](\"" << pat << "\") {\n";
        std::unordered_set<std::string> layer_used_idents;

        // Fold matching imported block weight subsets into `block <alias>;`
        std::unordered_set<std::string> folded_suffixes;
        std::vector<std::string> folded_blocks;
        for (const auto& bp : import_blocks) {
            bool all_present = !bp.weight_keys.empty();
            for (const auto& wk : bp.weight_keys) {
                if (g.suffixes.find(wk) == g.suffixes.end() || folded_suffixes.count(wk)) {
                    all_present = false;
                    break;
                }
            }
            if (all_present) {
                for (const auto& wk : bp.weight_keys) folded_suffixes.insert(wk);
                folded_blocks.push_back(bp.alias);
                layer_used_idents.insert(bp.alias);
            }
        }

        std::vector<WeightLine> layer_wlines;
        for (const auto& sfx : g.suffix_order) {
            if (folded_suffixes.count(sfx)) continue;
            const auto& agg = g.suffixes.at(sfx);
            const std::string w_ident = sanitize_oom_ident(sfx, layer_used_idents, /*strip_weight_suffix=*/true);
            const bool is_opt = (static_cast<int>(agg.present_layers.size()) < count) ||
                                (pfx == "v.blk." && ends_with(sfx, ".bias")) ||
                                (has_per_layer_embd && (sfx == "inp_gate.weight" || sfx == "proj.weight" ||
                                                        sfx == "post_norm.weight" || sfx == "layer_output_scale.weight"));
            layer_wlines.push_back({
                "weight " + w_ident + "(\"" + escape_oom_string(sfx) + "\"):",
                dtype_text(agg.dtype) + format_dims_for_tensor(sfx, agg.unified_dims),
                is_opt ? "optional" : ""
            });
        }
        emit_aligned_weights(out, "        ", layer_wlines);
        for (const auto& [phint, pstr] : g.prefix_order) {
            const std::string p_ident = sanitize_oom_ident(phint, layer_used_idents, /*strip_weight_suffix=*/false);
            out << "        prefix " << p_ident << "(\"" << escape_oom_string(pstr) << "\");\n";
        }
        for (const auto& balias : folded_blocks) {
            out << "        block " << balias << ";\n";
        }
        out << "    }\n";
    }

    out << "}";
    return out.str();
}

} // namespace

std::string synthesize_arch_fn_from_model(const io::ParsedModel& meta) {
    return synthesize_arch_fn_from_model_ex(meta, {});
}

OomUseSyncResult sync_oom_use_directive(const std::string&       source,
                                        bool                     apply_conflict,
                                        const std::string&       base_dir,
                                        const ModelHeaderReadFn& custom_reader) {
    OomUseSyncResult res;
    res.new_source = source;

    OomModule mod;
    std::vector<Diagnostic> pdiags;
    (void)parse_oom(source, mod, pdiags);

    if (!mod.has_use_directive) {
        res.status = OomUseSyncStatus::NoUse;
        res.ok     = true;
        return res;
    }

    res.use_path = mod.use_model_path;

    if (!mod.use_valid_placement) {
        res.status        = OomUseSyncStatus::InvalidPlacement;
        res.ok            = false;
        res.error_message = mod.use_placement_error.empty()
                                ? "E055: '@use(...)' must be placed directly above 'fn arch'"
                                : ("E055: " + mod.use_placement_error);
        return res;
    }

    io::ParsedModel meta;
    std::string inspect_err;
    const ModelInspectOutcome outcome = resolve_and_inspect_model_header_status(
        mod.use_model_path, base_dir, custom_reader, meta, &inspect_err);

    if (outcome == ModelInspectOutcome::Missing) {
        res.status = OomUseSyncStatus::MissingTarget;
        res.ok     = true;
        res.changed = false;
        return res;
    }
    if (outcome == ModelInspectOutcome::Error) {
        res.status        = OomUseSyncStatus::InspectError;
        res.ok            = false;
        res.error_message = inspect_err;
        return res;
    }

    const auto import_patterns = extract_import_block_patterns(mod, base_dir);
    res.synthesized_arch = synthesize_arch_fn_from_model_ex(meta, import_patterns);

    // Build full rewritten source with `@use("...")` ALWAYS preserved directly above `fn arch`!
    auto build_updated_source = [&]() -> std::string {
        std::string rewritten = source;
        const size_t u_end = line_col_to_byte_offset(rewritten, mod.use_attr_span.end_line, mod.use_attr_span.end_col);

        if (mod.arch_fn.present) {
            const size_t a_beg = line_col_to_byte_offset(rewritten, mod.arch_fn.span.line, mod.arch_fn.span.col);
            const size_t a_end = line_col_to_byte_offset(rewritten, mod.arch_fn.span.end_line, mod.arch_fn.span.end_col);
            if (u_end <= a_beg && a_beg <= a_end && a_end <= rewritten.size()) {
                // Keep everything up to end of @use(...) intact, place synthesized fn arch directly on the next line
                rewritten.replace(u_end, a_end - u_end, "\n" + res.synthesized_arch);
            } else if (a_beg <= a_end && a_end <= rewritten.size()) {
                rewritten.replace(a_beg, a_end - a_beg, res.synthesized_arch);
            }
        } else {
            // `fn arch` was absent: insert synthesized `fn arch` directly below `@use(...)` (keeping `@use`!)
            size_t insert_at = u_end;
            while (insert_at < rewritten.size() && (rewritten[insert_at] == ' ' || rewritten[insert_at] == '\t' || rewritten[insert_at] == '\r')) {
                ++insert_at;
            }
            const bool has_following = (insert_at < rewritten.size());
            std::string insertion = "\n" + res.synthesized_arch;
            if (has_following && rewritten[insert_at] == '\n') {
                // Check if another non-whitespace token follows
                size_t look = insert_at + 1;
                while (look < rewritten.size() && (rewritten[look] == ' ' || rewritten[look] == '\t' || rewritten[look] == '\r' || rewritten[look] == '\n')) {
                    ++look;
                }
                if (look < rewritten.size()) {
                    insertion += "\n";
                }
            } else if (has_following) {
                insertion += "\n\n";
            } else {
                insertion += "\n";
            }
            rewritten.replace(u_end, insert_at - u_end, insertion);
        }

        // If `@arch(...)` is absent and `meta.cfg.arch` is known, prepend `@arch("<arch>")\n\n` ABOVE `@use`
        // (while ALWAYS preserving a line-1 `#!` shebang at line 0 col 0!)
        if (mod.arch_names.empty() && !meta.cfg.arch.empty()) {
            const std::string arch_hdr = "@arch(\"" + escape_oom_string(meta.cfg.arch) + "\")\n\n";
            if (rewritten.rfind("#!", 0) == 0) {
                size_t nl = rewritten.find('\n');
                if (nl != std::string::npos) {
                    size_t rest = nl + 1;
                    while (rest < rewritten.size() && (rewritten[rest] == '\n' || rewritten[rest] == '\r')) {
                        ++rest;
                    }
                    rewritten = rewritten.substr(0, nl + 1) + "\n" + arch_hdr + rewritten.substr(rest);
                } else {
                    rewritten = rewritten + "\n\n" + arch_hdr;
                }
            } else {
                rewritten = arch_hdr + rewritten;
            }
        }
        return rewritten;
    };

    // Case 1: `fn arch` is absent or empty -> auto-synthesize right below `@use` (`Inserted`)
    if (!mod.arch_fn.present || mod.arch_fn.body.empty()) {
        res.status     = OomUseSyncStatus::Inserted;
        res.ok         = true;
        res.changed    = true;
        res.new_source = build_updated_source();
        res.unified_diff = build_unified_diff(res.current_arch, res.synthesized_arch, res.use_path);
        return res;
    }

    // Extract existing `fn arch` slice
    const size_t a_beg = line_col_to_byte_offset(source, mod.arch_fn.span.line, mod.arch_fn.span.col);
    const size_t a_end = line_col_to_byte_offset(source, mod.arch_fn.span.end_line, mod.arch_fn.span.end_col);
    if (a_beg <= a_end && a_end <= source.size()) {
        res.current_arch = source.substr(a_beg, a_end - a_beg);
    }

    // Case 2: Compare canonical token streams (ignoring comments/whitespace),
    //         and expand `block` declarations semantically so `block` never causes false E056 mismatches
    if (canonical_arch_tokens_equal(res.current_arch, res.synthesized_arch)) {
        res.status     = OomUseSyncStatus::InSync;
        res.ok         = true;
        res.changed    = false;
        res.new_source = source;
        return res;
    }
    {
        OomModule synth_mod;
        std::vector<Diagnostic> sdiags;
        if (parse_oom(res.synthesized_arch, synth_mod, sdiags) &&
            arch_fns_semantically_equal(mod, synth_mod, base_dir)) {
            res.status     = OomUseSyncStatus::InSync;
            res.ok         = true;
            res.changed    = false;
            res.new_source = source;
            return res;
        }
    }

    // Case 3: Conflict detected between current `fn arch` and `@use` model header
    res.unified_diff = build_unified_diff(res.current_arch, res.synthesized_arch, res.use_path);
    res.new_source   = build_updated_source();

    if (apply_conflict) {
        res.status  = OomUseSyncStatus::Applied;
        res.ok      = true;
        res.changed = true;
        return res;
    }

    res.status  = OomUseSyncStatus::Conflict;
    res.ok      = false;
    res.changed = false;
    res.error_message =
        "E056: 'fn arch' conflicts with @use(\"" + res.use_path + "\"):\n" +
        res.unified_diff +
        "= hint: pass '--apply-use' to ignore this conflict and apply latest @use";
    return res;
}

bool expand_oom_use_directives(const std::string&       source,
                               std::string&             out_rewritten_source,
                               bool*                    out_changed,
                               std::string*             out_error,
                               const std::string&       base_dir,
                               const ModelHeaderReadFn& custom_reader) {
    if (out_changed) *out_changed = false;
    OomUseSyncResult sync = sync_oom_use_directive(source, /*apply_conflict=*/true, base_dir, custom_reader);

    if (sync.status == OomUseSyncStatus::NoUse || sync.status == OomUseSyncStatus::InSync) {
        out_rewritten_source = source;
        return true;
    }
    if (sync.status == OomUseSyncStatus::MissingTarget) {
        OomModule mod;
        std::vector<Diagnostic> pdiags;
        (void)parse_oom(source, mod, pdiags);
        if (!mod.arch_fn.present || mod.arch_fn.body.empty()) {
            if (out_error) {
                *out_error = "E057: @use(\"" + sync.use_path +
                             "\") target not found and no 'fn arch' is defined";
            }
            return false;
        }
        out_rewritten_source = source;
        return true;
    }
    if (!sync.ok) {
        if (out_error) *out_error = sync.error_message;
        return false;
    }
    out_rewritten_source = std::move(sync.new_source);
    if (out_changed) *out_changed = sync.changed;
    return true;
}

std::string resolve_oom_script_use_model_path(const std::string& oom_file_path,
                                              const std::string& oom_source) {
    namespace fs = std::filesystem;
    std::string src = oom_source;
    if (src.empty()) {
        if (oom_file_path.empty()) return "";
        std::ifstream ifs(oom_file_path);
        if (!ifs.is_open()) return "";
        std::ostringstream oss;
        oss << ifs.rdbuf();
        src = oss.str();
    }

    OomModule mod;
    std::vector<Diagnostic> pdiags;
    (void)parse_oom(src, mod, pdiags);
    if (!mod.has_use_directive || mod.use_model_path.empty()) {
        return "";
    }

    const std::string base_dir =
        oom_file_path.empty() ? "" : fs::path(oom_file_path).parent_path().string();
    const std::vector<std::string> candidates = build_use_model_candidates(mod.use_model_path, base_dir);
    std::error_code ec;
    for (const auto& c : candidates) {
        fs::path cp(c);
        if (fs::is_regular_file(cp, ec) || fs::is_directory(cp, ec)) {
            std::string canon = fs::weakly_canonical(cp, ec).string();
            return canon.empty() ? cp.lexically_normal().string() : canon;
        }
    }
    return "";
}

std::string default_oom_skeleton(const std::string& arch_name) {
    const std::string clean_arch = arch_name.empty() ? "custom_model" : escape_oom_string(arch_name);
    std::ostringstream oss;
    oss << "@arch(\"" << clean_arch << "\")\n\n"
        << "fn arch(cfg: Config) -> Arch {\n"
        << "    let in_dim  = cfg.int(\"in_dim\", 128);\n"
        << "    let hidden  = cfg.int(\"hidden\", 256);\n"
        << "    let out_dim = cfg.int(\"out_dim\", 10);\n\n"
        << "    weight w1(\"fc1.weight\"): f32[in_dim, hidden]  init(he_normal);\n"
        << "    weight b1(\"fc1.bias\"):   f32[hidden]          init(zeros);\n"
        << "    weight w2(\"fc2.weight\"): f32[hidden, out_dim] init(xavier_uniform);\n"
        << "    weight b2(\"fc2.bias\"):   f32[out_dim]         init(zeros);\n"
        << "}\n\n"
        << "fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n"
        << "    let h = x >> linear(a.w1, a.b1) >> relu();\n"
        << "    return h >> linear(a.w2, a.b2);\n"
        << "}\n\n"
        << "fn train(a: Arch, cfg: Config) -> TrainSpec {\n"
        << "    let data = dataset(\n"
        << "        format=\"csv\",\n"
        << "        path=\"data/train.csv\",\n"
        << "        num_classes=a.out_dim\n"
        << "    );\n"
        << "    let opt = optimizer(\n"
        << "        type=\"adamw\",\n"
        << "        lr=0.001,\n"
        << "        weight_decay=0.0001\n"
        << "    );\n"
        << "    let ckpt = checkpoint(\n"
        << "        path=\"" << clean_arch << ".gguf\",\n"
        << "        format=\"gguf\",\n"
        << "        save_best=true\n"
        << "    );\n"
        << "    return train_spec(\n"
        << "        data=data,\n"
        << "        optimizer=opt,\n"
        << "        checkpoint=ckpt,\n"
        << "        loss=\"cross_entropy\",\n"
        << "        epochs=5,\n"
        << "        batch_size=32,\n"
        << "        metrics=[\"loss\", \"accuracy\"]\n"
        << "    );\n"
        << "}\n";
    return oss.str();
}

namespace {

bool prepare_source_with_use_sync(const std::string&       source,
                                  const OomCompileOptions& opts,
                                  std::string&             out_effective_source,
                                  std::string*             out_error) {
    const std::string fname = opts.source_name.empty() ? "<script.oom>" : opts.source_name;
    OomUseSyncResult sync = sync_oom_use_directive(source, opts.apply_use, opts.base_dir, opts.header_reader);

    if (sync.status == OomUseSyncStatus::InvalidPlacement) {
        OomModule mod;
        std::vector<Diagnostic> pdiags;
        (void)parse_oom(source, mod, pdiags);
        if (out_error) {
            *out_error = pdiags.empty()
                             ? sync.error_message
                             : format_oom_diagnostics_human(source, pdiags, fname);
        }
        return false;
    }

    if (sync.status == OomUseSyncStatus::InspectError) {
        OomModule mod;
        std::vector<Diagnostic> pdiags;
        (void)parse_oom(source, mod, pdiags);
        Diagnostic d{
            Diagnostic::Severity::Error,
            mod.use_path_span,
            "Failed to inspect model header for @use(\"" + sync.use_path + "\"): " + sync.error_message,
            "E020",
            "corrupted or unsupported model file",
            "verify that '" + sync.use_path + "' is a valid GGUF, Safetensors, Llama2C, or LlmooNative file"
        };
        if (out_error) *out_error = format_oom_diagnostics_human(source, {d}, fname);
        return false;
    }

    if (sync.status == OomUseSyncStatus::Conflict) {
        OomModule mod;
        std::vector<Diagnostic> pdiags;
        (void)parse_oom(source, mod, pdiags);
        Diagnostic d{
            Diagnostic::Severity::Error,
            mod.arch_fn.present ? mod.arch_fn.name_span : mod.use_attr_span,
            "'fn arch' conflicts with @use(\"" + sync.use_path + "\"):\n" + sync.unified_diff,
            "E056",
            "fn arch differs from @use target",
            "pass '--apply-use' to ignore this conflict and apply latest @use"
        };
        if (out_error) *out_error = format_oom_diagnostics_human(source, {d}, fname);
        return false;
    }

    if (sync.status == OomUseSyncStatus::MissingTarget) {
        OomModule mod;
        std::vector<Diagnostic> pdiags;
        (void)parse_oom(source, mod, pdiags);
        if (!mod.arch_fn.present) {
            Diagnostic d{
                Diagnostic::Severity::Error,
                mod.use_path_span,
                "@use(\"" + sync.use_path + "\") target does not exist and 'fn arch' is missing",
                "E057",
                "missing @use target and missing fn arch",
                "provide a valid model path for @use(...) or define 'fn arch(cfg: Config) -> Arch { ... }'"
            };
            if (out_error) *out_error = format_oom_diagnostics_human(source, {d}, fname);
            return false;
        }
        // Target missing on disk/VFS -> ignore @use cleanly and compile using existing fn arch!
        out_effective_source = source;
        return true;
    }

    if (sync.changed) {
        out_effective_source = sync.new_source;
        if (opts.out_applied_source) *opts.out_applied_source = sync.new_source;
        return true;
    }

    out_effective_source = source;
    return true;
}

} // namespace

bool compile_oom_to_ir_ex(const std::string&       source,
                          const ModelConfig&       cfg,
                          const TensorShapeMap&    weight_shapes,
                          ModelIR&                 out_ir,
                          const OomCompileOptions& opts,
                          std::string*             out_error) {
    std::string eff_src;
    if (!prepare_source_with_use_sync(source, opts, eff_src, out_error)) {
        return false;
    }
    const std::string fname = opts.source_name.empty() ? "<script.oom>" : opts.source_name;
    return compile_oom_to_ir_named(eff_src, cfg, weight_shapes, out_ir, out_error, opts.base_dir, fname);
}

bool compile_oom_file_to_ir_ex(const std::string&    file_path,
                               const ModelConfig&    cfg,
                               const TensorShapeMap& weight_shapes,
                               ModelIR&              out_ir,
                               bool                  apply_use,
                               std::string*          out_error) {
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Failed to open .oom file: " + file_path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ifs.close();
    const std::string raw_src  = oss.str();
    const std::string base_dir = std::filesystem::path(file_path).parent_path().string();

    std::string applied_src;
    OomCompileOptions opts;
    opts.apply_use          = apply_use;
    opts.base_dir           = base_dir;
    opts.source_name        = file_path;
    opts.out_applied_source = &applied_src;

    std::string eff_src;
    if (!prepare_source_with_use_sync(raw_src, opts, eff_src, out_error)) {
        return false;
    }
    if (!applied_src.empty() && applied_src != raw_src) {
        std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (out_error) *out_error = "Failed to rewrite .oom file after syncing @use(...): " + file_path;
            return false;
        }
        ofs.write(applied_src.data(), static_cast<std::streamsize>(applied_src.size()));
        if (!ofs.good()) {
            if (out_error) *out_error = "Failed writing synced @use(...) source to: " + file_path;
            return false;
        }
    }
    return compile_oom_to_ir_named(eff_src, cfg, weight_shapes, out_ir, out_error, base_dir, file_path);
}

bool compile_oom_to_ir(const std::string&    source,
                       const ModelConfig&    cfg,
                       const TensorShapeMap& weight_shapes,
                       ModelIR&              out_ir,
                       std::string*          out_error,
                       const std::string&    base_dir) {
    OomCompileOptions opts;
    opts.apply_use   = false;
    opts.base_dir    = base_dir;
    opts.source_name = "<script.oom>";
    return compile_oom_to_ir_ex(source, cfg, weight_shapes, out_ir, opts, out_error);
}

bool compile_oom_file_to_ir(const std::string&    file_path,
                            const ModelConfig&    cfg,
                            const TensorShapeMap& weight_shapes,
                            ModelIR&              out_ir,
                            std::string*          out_error) {
    return compile_oom_file_to_ir_ex(file_path, cfg, weight_shapes, out_ir, /*apply_use=*/false, out_error);
}

bool extract_oom_param_specs(const std::string&      source,
                             const ModelConfig&      cfg,
                             std::vector<ParamSpec>& out_params,
                             std::string*            out_error,
                             const std::string&      base_dir) {
    OomCompileOptions opts;
    opts.apply_use = false;
    opts.base_dir  = base_dir;
    std::string eff_src;
    if (!prepare_source_with_use_sync(source, opts, eff_src, out_error)) {
        return false;
    }

    OomModule mod;
    std::vector<Diagnostic> diags;
    if (!parse_oom(eff_src, mod, diags)) {
        if (out_error) *out_error = format_oom_diagnostics_human(eff_src, diags);
        return false;
    }

    TypeCheckResult tc = typecheck_oom(mod, base_dir);
    if (!tc.ok) {
        if (out_error) *out_error = format_oom_diagnostics_human(eff_src, tc.diagnostics);
        return false;
    }

    TensorShapeMap empty_shapes;
    OomEvaluator eval(mod, cfg, empty_shapes, base_dir);
    std::unordered_set<std::string> seen_names;
    eval.set_param_collector(&out_params, &seen_names);
    std::string err;
    if (!eval.eval_arch(&out_params, err)) {
        if (out_error) *out_error = err;
        return false;
    }
    if (!mod.imports.empty()) {
        ModelIR dummy_ir;
        if (!eval.eval_forward(dummy_ir, err)) {
            if (out_error) *out_error = err;
            return false;
        }
    }
    return true;
}

bool extract_oom_train_spec(const std::string& source,
                            const ModelConfig& cfg,
                            CompiledTrainSpec& out_spec,
                            std::string*       out_error,
                            const std::string& base_dir) {
    out_spec = CompiledTrainSpec{};

    OomCompileOptions opts;
    opts.apply_use = false;
    opts.base_dir  = base_dir;
    std::string eff_src;
    if (!prepare_source_with_use_sync(source, opts, eff_src, out_error)) {
        return false;
    }

    OomModule mod;
    std::vector<Diagnostic> diags;
    if (!parse_oom(eff_src, mod, diags)) {
        if (out_error) *out_error = format_oom_diagnostics_human(eff_src, diags);
        return false;
    }

    TypeCheckResult tc = typecheck_oom(mod, base_dir);
    if (!tc.ok) {
        if (out_error) *out_error = format_oom_diagnostics_human(eff_src, tc.diagnostics);
        return false;
    }

    if (!mod.train_fn.present) {
        out_spec.present = false;
        return true;
    }

    TensorShapeMap empty_shapes;
    OomEvaluator eval(mod, cfg, empty_shapes, base_dir);
    std::string err;
    if (!eval.eval_arch(nullptr, err)) {
        if (out_error) *out_error = err;
        return false;
    }
    if (!eval.eval_train(out_spec, err)) {
        if (out_error) {
            Diagnostic d{Diagnostic::Severity::Error, mod.train_fn.name_span, err, "E055",
                         "invalid training specification", "check runtime ModelConfig overrides and fn train() values"};
            *out_error = format_oom_diagnostics_human(eff_src, {d});
        }
        return false;
    }
    return true;
}

} // namespace llmoo::oom
