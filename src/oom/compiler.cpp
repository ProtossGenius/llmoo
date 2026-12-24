#include "llmoo/oom/compiler.hpp"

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

std::pair<size_t, size_t> expand_to_full_line_if_solo(const std::string& src, size_t start_off, size_t end_off) {
    size_t line_start = start_off;
    while (line_start > 0 && src[line_start - 1] != '\n') {
        if (src[line_start - 1] != ' ' && src[line_start - 1] != '\t') {
            return {start_off, end_off};
        }
        --line_start;
    }
    size_t line_end = end_off;
    while (line_end < src.size() && src[line_end] != '\n') {
        if (src[line_end] != ' ' && src[line_end] != '\t' && src[line_end] != '\r') {
            return {start_off, end_off};
        }
        ++line_end;
    }
    if (line_end < src.size() && src[line_end] == '\n') {
        ++line_end;
    }
    return {line_start, line_end};
}

bool resolve_and_inspect_model_header(const std::string&       raw_path,
                                      const std::string&       base_dir,
                                      const ModelHeaderReadFn& custom_reader,
                                      io::ParsedModel&         out_meta,
                                      std::string*             out_error) {
    namespace fs = std::filesystem;
    if (raw_path.empty()) {
        if (out_error) *out_error = "@use(...) path is empty";
        return false;
    }

    const std::string expanded_raw = expand_tilde_path(raw_path);
    std::vector<std::string> candidates;
    auto push_unique = [&](const std::string& c) {
        if (c.empty()) return;
        if (std::find(candidates.begin(), candidates.end(), c) == candidates.end()) {
            candidates.push_back(c);
        }
    };

    const fs::path p(expanded_raw);
    if (p.is_absolute()) {
        push_unique(p.lexically_normal().string());
    } else {
        if (!base_dir.empty()) {
            push_unique((fs::path(base_dir) / p).lexically_normal().string());
            fs::path parent = fs::path(base_dir).parent_path();
            if (!parent.empty()) {
                push_unique((parent / p).lexically_normal().string());
            }
        }
        push_unique(expanded_raw);
        std::error_code ec;
        fs::path cwd = fs::current_path(ec);
        if (!ec) {
            push_unique((cwd / p).lexically_normal().string());
        }
    }

    std::string last_err;
    if (custom_reader) {
        // Try raw path first for VFS keys (e.g. "models/foo.gguf"), then resolved candidates
        if (custom_reader(raw_path, out_meta, &last_err)) return true;
        for (const auto& c : candidates) {
            if (c == raw_path) continue;
            if (custom_reader(c, out_meta, &last_err)) return true;
        }
    }

    // Standard disk inspection
    std::error_code ec;
    for (const auto& c : candidates) {
        if (fs::exists(c, ec)) {
            if (io::inspect_model_metadata_file(c, out_meta, &last_err)) {
                return true;
            }
        }
    }

    if (out_error) {
        *out_error = last_err.empty()
                         ? ("Cannot locate or inspect model file for @use(\"" + raw_path + "\")")
                         : last_err;
    }
    return false;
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
        LayerGroup,
        LayerInst,
        Slot,
        Tuple,
        DatasetSpec,
        OptimizerSpec,
        CheckpointSpec,
        TrainSpec,
    };

    Kind                       kind        = Kind::Null;
    int64_t                    i_val       = 0;
    double                     f_val       = 0.0;
    bool                       b_val       = false;
    std::string                s_val;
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
    static RtVal make_slot(std::string s){ RtVal r; r.kind = Kind::Slot; r.s_val = std::move(s); return r; }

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

std::string remap_imported_name(const std::string&  raw,
                                const ImportDecl*   imp,
                                const LoopVarStack& active_loop_vars,
                                int                 current_layer,
                                const std::string&  call_prefix,
                                bool                is_cache) {
    if (!imp) return raw;
    std::string out = raw;
    bool matched = false;

    for (const auto& m : imp->mapping) {
        if (m.from == out) {
            out     = m.to;
            matched = true;
            break;
        }
    }
    if (!matched) {
        for (const auto& m : imp->mapping) {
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

    // Namespace unmapped caches by alias so sibling imported modules never collide
    if (is_cache && !matched) {
        out = imp->alias + "." + out;
    }

    const std::string eff_prefix = substitute_loop_vars(call_prefix, active_loop_vars, current_layer);

    const bool used_prefix_placeholder = (out.find("{prefix}") != std::string::npos);
    if (used_prefix_placeholder) {
        out = replace_all(std::move(out), "{prefix}", eff_prefix);
    }

    bool expanded_loop_var = false;
    out = substitute_loop_vars(std::move(out), active_loop_vars, current_layer, &expanded_loop_var);

    if (!eff_prefix.empty()) {
        const bool already_prefixed = (out.rfind(eff_prefix, 0) == 0);
        const bool is_abs_path      = (matched && !out.empty() && out.front() == '/');
        if (!used_prefix_placeholder && !(matched && expanded_loop_var) && !already_prefixed && !is_abs_path) {
            out = eff_prefix + out;
        }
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
                 const ImportDecl*                      import_decl,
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
          import_decl_(import_decl),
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

    std::string remap_weight_name(const std::string& raw) const {
        return remap_imported_name(raw, import_decl_, active_loop_vars_, parent_layer_idx_, call_prefix_, /*is_cache=*/false);
    }

    std::string remap_cache_name(const std::string& raw) const {
        return remap_imported_name(raw, import_decl_, active_loop_vars_, parent_layer_idx_, call_prefix_, /*is_cache=*/true);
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
                    wv.s_val       = remap_weight_name(tn.s_val);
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
                    r.s_val = remap_weight_name(pv.s_val);
                    set_var(pd.name, r);
                    arch_members_[pd.name] = r;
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
                ps.init      = wd.has_init ? wd.init_type : InitType::HeNormal;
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
                        err = "Missing argument '" + p.name + "' for imported operator '" +
                              (import_decl_ ? import_decl_->alias : "") + "'";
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
            err = "Imported operator '" + (import_decl_ ? import_decl_->alias : "") +
                  "' finished without returning a tensor";
            return false;
        }
        out_val = std::move(sub_return_val_);
        return true;
    }

    bool eval_forward(ModelIR& out_ir, std::string& err) {
        push_scope();
        bool bound_primary_input = false;
        for (const auto& p : mod_.forward_fn.params) {
            if (p.is_arch) {
                RtVal av;
                av.kind = RtVal::Kind::Arch;
                set_var(p.name, av);
            } else {
                std::string slot_name = p.name;
                if (!bound_primary_input && p.tensor_type.has_value()) {
                    bound_primary_input = true;
                    const DType dt = p.tensor_type->dtype;
                    slot_name = (dt == DType::I32 || dt == DType::I64) ? "tokens" : "inputs";
                }
                set_var(p.name, RtVal::make_slot(slot_name));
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
                            r.s_val = remap_weight_name(base.layer_prefix + pv.s_val);
                            return r;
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

    RtVal eval_pipe_op(const RtVal& lhs, const ExprPtr& call, std::string& err) {
        if (lhs.kind != RtVal::Kind::Slot || lhs.s_val.empty()) {
            err = "Pipeline LHS for '" + call->str_val + "' is not an initialized tensor slot";
            return {};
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

        if (op == "rope_neox") {
            bool has_f = false, has_nh = false, has_hd = false, has_rb = false, has_rf = false, has_il = false;
            RtVal fv = eval_named(0, "freqs", has_f);
            RtVal nh = eval_kw("n_head", has_nh);
            RtVal hd = eval_kw("head_dim", has_hd);
            RtVal rb = eval_kw("rope_base", has_rb);
            RtVal rf = eval_kw("rotary_factor", has_rf);
            RtVal il = eval_kw("interleaved", has_il);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpNode n{OpType::ROPE_NEOX, -1, lhs.s_val, "", "", out.name,
                     has_f ? resolve_weight_for_op(fv, true) : "", "", "", {}};
            if (has_nh) n.attr.n_head           = static_cast<int>(nh.as_int());
            if (has_hd) n.attr.head_dim         = static_cast<int>(hd.as_int());
            if (has_rb) n.attr.rope_base        = static_cast<float>(rb.as_double());
            if (has_rf) n.attr.rope_rotary      = static_cast<float>(rf.as_double());
            if (has_il) n.attr.rope_interleaved = il.b_val;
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

        if (op == "add" || op == "mul") {
            bool has_o = false;
            RtVal ov = eval_named(0, "other", has_o);
            if (!err.empty()) return {};
            Slot out = builder_.temp_var();
            OpType ot = (op == "add") ? OpType::EW_ADD : OpType::EW_MUL;
            builder_.emit({ot, -1, lhs.s_val, ov.s_val, "", out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
        }

        if (op == "relu" || op == "gelu" || op == "silu" || op == "sigmoid") {
            Slot out = builder_.temp_var();
            OpType ot = (op == "relu") ? OpType::RELU
                      : (op == "gelu" ? OpType::GELU
                                      : (op == "silu" ? OpType::SILU : OpType::SIGMOID));
            builder_.emit({ot, -1, lhs.s_val, "", "", out.name, "", "", "", {}});
            return RtVal::make_slot(out.name);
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

        if (auto mit = imported_modules_.find(op); mit != imported_modules_.end()) {
            const auto& entry = mit->second;
            std::string call_prefix;
            std::vector<std::string> extra_slots;
            std::unordered_map<std::string, std::string> named_slots;
            std::unordered_map<std::string, RtVal> call_overrides;
            bool saw_prefix = false;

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

            for (const auto& a : call->args) {
                RtVal av = eval_expr(a.value, err);
                if (!err.empty()) return {};
                if (a.name == "prefix" || a.name == "layer") {
                    saw_prefix  = true;
                    call_prefix = prefix_from_rtval(av);
                } else if (a.name.empty() && !saw_prefix &&
                           (av.kind == RtVal::Kind::LayerInst || av.kind == RtVal::Kind::Prefix ||
                            av.kind == RtVal::Kind::String || av.kind == RtVal::Kind::Int)) {
                    saw_prefix  = true;
                    call_prefix = prefix_from_rtval(av);
                } else if (a.name.empty()) {
                    extra_slots.push_back(av.s_val);
                } else if (is_extra_tensor_param(a.name)) {
                    named_slots[a.name] = av.s_val;
                } else if (is_scalar_rtval(av.kind)) {
                    call_overrides[a.name] = std::move(av);
                } else {
                    named_slots[a.name] = av.s_val;
                }
            }

            call_prefix = substitute_loop_vars(std::move(call_prefix), active_loop_vars_, builder_.current_layer);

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
                                  &entry.decl, builder_.current_layer, call_prefix,
                                  collect_param_specs_, seen_param_names_,
                                  active_loop_vars_, std::move(child_parent_scalars), std::move(call_overrides));
            if (!sub_eval.eval_arch(nullptr, err)) return {};
            RtVal sub_out;
            if (!sub_eval.eval_sub_forward(lhs.s_val, extra_slots, named_slots, sub_out, err)) return {};
            return sub_out;
        }

        err = "Operator '" + op + "' is not yet wired to an IR OpType";
        return {};
    }

    const OomModule&                                     mod_;
    const ModelConfig&                                   cfg_;
    const TensorShapeMap&                                shapes_;
    std::string                                          base_dir_;
    std::vector<std::string>                             import_stack_;
    std::unordered_map<std::string, ImportedModuleEntry> imported_modules_;
    GraphBuilder                                         owned_builder_;
    GraphBuilder&                                        builder_;
    std::vector<CachedVarDecl>                           owned_caches_;
    std::vector<CachedVarDecl>&                          declared_caches_;
    std::vector<std::unordered_map<std::string, RtVal>>  scopes_;
    std::unordered_map<std::string, RtVal>               arch_members_;
    std::vector<LayerGroupMeta>                          layer_groups_;
    bool                                                 returned_         = false;
    bool                                                 is_sub_module_    = false;
    bool                                                 in_train_eval_    = false;
    const ImportDecl*                                    import_decl_      = nullptr;
    int                                                  parent_layer_idx_ = -1;
    std::string                                          call_prefix_;
    LoopVarStack                                         active_loop_vars_;
    std::unordered_map<std::string, RtVal>               parent_arch_scalars_;
    std::unordered_map<std::string, RtVal>               call_scalar_overrides_;
    RtVal                                                sub_return_val_;
    RtVal                                                train_return_val_;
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

} // namespace

std::string synthesize_arch_fn_from_model(const io::ParsedModel& meta) {
    const ModelConfig& cfg = meta.cfg;

    // 1. Collect tensor dimensions and detect numbered layer groups
    struct LayerSuffixAgg {
        std::string          suffix;
        DType                dtype = DType::F32;
        std::vector<int64_t> unified_dims; // -1 means wildcard `_` (differs across layers)
        bool                 dims_inited = false;
        std::set<int>        present_layers;
    };
    struct LayerGroupAgg {
        std::string                                    prefix;
        std::set<int>                                  indices;
        std::vector<std::string>                       suffix_order;
        std::unordered_map<std::string, LayerSuffixAgg> suffixes;
    };

    std::vector<std::string>                      group_order;
    std::unordered_map<std::string, LayerGroupAgg> candidate_groups;
    std::unordered_set<int64_t>                   all_tensor_dims;

    for (const auto& t : meta.tensors) {
        for (int64_t d : t.dims) {
            if (d > 0) all_tensor_dims.insert(d);
        }
        ParsedLayerName pl;
        if (split_numbered_layer_tensor(t.name, pl)) {
            if (!candidate_groups.count(pl.prefix)) {
                group_order.push_back(pl.prefix);
                candidate_groups[pl.prefix].prefix = pl.prefix;
            }
            auto& g = candidate_groups[pl.prefix];
            g.indices.insert(pl.index);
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
                    // Preserve common rank with wildcards if shapes diverge across layers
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

    int64_t n_embd    = cfg.get_any_or<int64_t>({"n_embd", "embedding_length", "hidden_size"}, 0);
    int64_t n_layer   = cfg.get_any_or<int64_t>({"n_layer", "block_count", "num_hidden_layers"}, 0);
    int64_t n_head    = cfg.get_any_or<int64_t>({"n_head", "attention.head_count", "num_attention_heads"}, 0);
    int64_t n_head_kv = cfg.get_any_or<int64_t>({"n_head_kv", "attention.head_count_kv", "num_key_value_heads"}, 0);
    int64_t head_dim  = cfg.get_any_or<int64_t>({"head_dim", "attention.key_length"}, 0);
    int64_t n_ff      = cfg.get_any_or<int64_t>({"n_ff", "feed_forward_length", "intermediate_size"}, 0);
    int64_t n_vocab   = cfg.get_any_or<int64_t>({"n_vocab", "vocab_size"}, 0);

    bool head_dim_derived = false;
    if (head_dim <= 0 && n_embd > 0 && n_head > 0 && (n_embd % n_head) == 0) {
        head_dim = n_embd / n_head;
        head_dim_derived = true;
    }
    if (n_vocab <= 0) {
        if (auto it = meta.weight_shapes.find("token_embd.weight");
            it != meta.weight_shapes.end() && it->second.dims.size() >= 2 && it->second.dims[1] > 0) {
            n_vocab = it->second.dims[1];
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
        if ((multi_layer || single_known_layer) && min_idx == 0 && max_idx < 4096) {
            promoted_prefixes.insert(pfx);
        }
    }

    // Top-level non-layer tensors (preserving file order)
    std::vector<const io::RawTensorData*> top_tensors;
    bool has_attn_kv_weights = false;
    for (const auto& t : meta.tensors) {
        if (t.name.find("attn_k") != std::string::npos || t.name.find("k_proj") != std::string::npos) {
            has_attn_kv_weights = true;
        }
        ParsedLayerName pl;
        if (split_numbered_layer_tensor(t.name, pl) && promoted_prefixes.count(pl.prefix)) {
            continue;
        }
        top_tensors.push_back(&t);
    }

    // 2. Collect `let` hyperparameter bindings & unambiguous symbolic dimension table
    struct LetBinding {
        std::string name;
        std::string rhs_expr;
        int64_t     dim_val = 0; // > 0 if usable as symbolic tensor feature dimension
    };
    std::vector<LetBinding> let_bindings;
    std::unordered_set<std::string> top_used_idents;

    auto add_let = [&](const std::string& name, const std::string& rhs, int64_t sym_dim_val = 0) {
        if (top_used_idents.count(name)) return;
        top_used_idents.insert(name);
        let_bindings.push_back({name, rhs, sym_dim_val});
    };

    if (n_embd > 0)    add_let("n_embd",    "cfg.int(\"n_embd\", " + std::to_string(n_embd) + ")", n_embd);
    if (n_layer > 0)   add_let("n_layer",   "cfg.int(\"n_layer\", " + std::to_string(n_layer) + ")", 0);
    if (n_head > 0)    add_let("n_head",    "cfg.int(\"n_head\", " + std::to_string(n_head) + ")", 0);
    if (n_head_kv > 0) add_let("n_head_kv", "cfg.int(\"n_head_kv\", " + std::to_string(n_head_kv) + ")", 0);
    if (head_dim > 0) {
        if (head_dim_derived) {
            add_let("head_dim", "cfg.int(\"head_dim\", n_embd / max(1, n_head))", head_dim);
        } else {
            add_let("head_dim", "cfg.int(\"head_dim\", " + std::to_string(head_dim) + ")", head_dim);
        }
    }

    const int64_t q_dim  = (n_head > 0 && head_dim > 0) ? (n_head * head_dim) : 0;
    const int64_t kv_dim = (n_head_kv > 0 && head_dim > 0) ? (n_head_kv * head_dim) : 0;
    if (q_dim > 0 && q_dim != n_embd) {
        add_let("q_dim", "n_head * head_dim", q_dim);
    }
    if (kv_dim > 0 && kv_dim != n_embd && kv_dim != q_dim) {
        add_let("kv_dim", "n_head_kv * head_dim", kv_dim);
    }
    if (n_ff > 0)    add_let("n_ff",    "cfg.int(\"n_ff\", " + std::to_string(n_ff) + ")", n_ff);
    if (n_vocab > 0) add_let("n_vocab", "cfg.int(\"n_vocab\", " + std::to_string(n_vocab) + ")", n_vocab);

    // Custom non-transformer integer shape keys in `meta.cfg` (e.g. `in_dim`, `hidden1`, `out_dim` for MLPs)
    static const std::unordered_set<std::string> kSkipCustomKeys = {
        "n_ctx", "seq_len", "context_length", "bos_id", "eos_id", "file_type",
        "quantization_version", "sliding_window", "tie_word_embeddings",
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

    // Meaningful float hyperparameters (only when relevant to the model)
    const double rms_eps = cfg.get_any_or<double>({"rms_norm_eps", "rms_eps", "attention.layer_norm_rms_epsilon"}, 0.0);
    const double rope_base = cfg.get_any_or<double>({"rope_freq_base", "rope_base", "rope.freq_base", "rope_theta"}, 0.0);
    const bool has_transformer_meta = (n_layer > 0 || n_head > 0 || has_attn_kv_weights);
    if (rms_eps > 0.0 && (has_transformer_meta || cfg.has("attention.layer_norm_rms_epsilon") || cfg.has("rms_norm_eps"))) {
        add_let("rms_norm_eps", "cfg.float(\"rms_eps\", " + format_oom_float_lit(rms_eps) + ")", 0);
    }
    if (rope_base > 0.0 && (has_transformer_meta || cfg.has("rope.freq_base") || cfg.has("rope_theta") || cfg.has("rope_freq_base"))) {
        add_let("rope_freq_base", "cfg.float(\"rope_base\", " + format_oom_float_lit(rope_base) + ")", 0);
    }

    // Build unambiguous value -> symbolic name map
    std::unordered_map<int64_t, int> dim_value_counts;
    std::unordered_map<int64_t, std::string> dim_value_name;
    for (const auto& lb : let_bindings) {
        if (lb.dim_val > 0) {
            dim_value_counts[lb.dim_val]++;
            dim_value_name[lb.dim_val] = lb.name;
        }
    }

    auto format_dim = [&](int64_t d) -> std::string {
        if (d <= 0) return "_";
        auto cit = dim_value_counts.find(d);
        if (cit != dim_value_counts.end() && cit->second == 1) {
            return dim_value_name[d];
        }
        return std::to_string(d);
    };

    auto format_dims_list = [&](const std::vector<int64_t>& dims) -> std::string {
        std::string s = "[";
        if (dims.empty()) {
            s += "1";
        } else {
            for (size_t i = 0; i < dims.size(); ++i) {
                if (i > 0) s += ", ";
                s += format_dim(dims[i]);
            }
        }
        s += "]";
        return s;
    };

    auto dtype_text = [](DType dt) -> std::string {
        if (dt == DType::UNKNOWN) return "f32";
        return oom_dtype_str(dt);
    };

    // Reserve KV cache names and layer group names before top-level weight naming
    const bool emit_kv_caches = (kv_dim > 0 && has_attn_kv_weights);
    if (emit_kv_caches) {
        top_used_idents.insert("k_cache");
        top_used_idents.insert("v_cache");
    }

    std::unordered_map<std::string, std::string> group_idents;
    for (const auto& pfx : group_order) {
        if (!promoted_prefixes.count(pfx)) continue;
        std::string raw_grp = pfx;
        while (!raw_grp.empty() && raw_grp.back() == '.') raw_grp.pop_back();
        if (raw_grp.empty()) raw_grp = "blk";
        group_idents[pfx] = sanitize_oom_ident(raw_grp, top_used_idents, /*strip_weight_suffix=*/false);
    }

    // 3. Render `fn arch(cfg: Config) -> Arch { ... }`
    std::ostringstream out;
    out << "fn arch(cfg: Config) -> Arch {\n";

    if (!let_bindings.empty()) {
        for (const auto& lb : let_bindings) {
            out << "    let " << lb.name << " = " << lb.rhs_expr << ";\n";
        }
    }

    if (!top_tensors.empty()) {
        if (!let_bindings.empty()) out << "\n";
        for (const auto* t : top_tensors) {
            const std::string ident = sanitize_oom_ident(t->name, top_used_idents, /*strip_weight_suffix=*/true);
            out << "    weight " << ident << "(\"" << escape_oom_string(t->name) << "\"): "
                << dtype_text(t->dtype) << format_dims_list(t->dims) << ";\n";
        }
    }

    if (emit_kv_caches) {
        out << "\n";
        const std::string kv_s = format_dim(kv_dim);
        out << "    cache k_cache: Append<f16>[0, " << kv_s << "];\n";
        out << "    cache v_cache: Append<f16>[0, " << kv_s << "];\n";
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
        for (const auto& sfx : g.suffix_order) {
            const auto& agg = g.suffixes.at(sfx);
            const std::string w_ident = sanitize_oom_ident(sfx, layer_used_idents, /*strip_weight_suffix=*/true);
            const bool is_opt = (static_cast<int>(agg.present_layers.size()) < count);
            out << "        weight " << w_ident << "(\"" << escape_oom_string(sfx) << "\"): "
                << dtype_text(agg.dtype) << format_dims_list(agg.unified_dims)
                << (is_opt ? " optional;" : ";") << "\n";
        }
        out << "    }\n";
    }

    out << "}";
    return out.str();
}

bool expand_oom_use_directives(const std::string&       source,
                               std::string&             out_rewritten_source,
                               bool*                    out_changed,
                               std::string*             out_error,
                               const std::string&       base_dir,
                               const ModelHeaderReadFn& custom_reader) {
    if (out_changed) *out_changed = false;

    OomModule mod;
    std::vector<Diagnostic> pdiags;
    (void)parse_oom(source, mod, pdiags);

    if (!mod.has_use_directive) {
        out_rewritten_source = source;
        return true;
    }

    io::ParsedModel meta;
    std::string inspect_err;
    if (!resolve_and_inspect_model_header(mod.use_model_path, base_dir, custom_reader, meta, &inspect_err)) {
        if (out_error) *out_error = inspect_err;
        return false;
    }

    const std::string synthesized_arch = synthesize_arch_fn_from_model(meta);
    std::string rewritten = source;

    if (mod.use_inside_arch && mod.arch_fn.present) {
        // Case (c): @use("...") inside `fn arch { ... }` -> replace entire `fn arch` block
        const size_t a_beg = line_col_to_byte_offset(rewritten, mod.arch_fn.span.line, mod.arch_fn.span.col);
        const size_t a_end = line_col_to_byte_offset(rewritten, mod.arch_fn.span.end_line, mod.arch_fn.span.end_col);
        if (a_beg <= a_end && a_end <= rewritten.size()) {
            rewritten.replace(a_beg, a_end - a_beg, synthesized_arch);
        }
    } else if (mod.arch_fn.present) {
        // Case (a): @use("...") above (or outside) `fn arch` -> remove @use line and replace `fn arch`
        const size_t u_beg_raw = line_col_to_byte_offset(rewritten, mod.use_attr_span.line, mod.use_attr_span.col);
        const size_t u_end_raw = line_col_to_byte_offset(rewritten, mod.use_attr_span.end_line, mod.use_attr_span.end_col);
        const auto [u_beg, u_end] = expand_to_full_line_if_solo(rewritten, u_beg_raw, u_end_raw);
        const size_t a_beg = line_col_to_byte_offset(rewritten, mod.arch_fn.span.line, mod.arch_fn.span.col);
        const size_t a_end = line_col_to_byte_offset(rewritten, mod.arch_fn.span.end_line, mod.arch_fn.span.end_col);

        // Apply edits back-to-front so earlier offsets stay valid
        if (u_end <= a_beg) {
            rewritten.replace(a_beg, a_end - a_beg, synthesized_arch);
            rewritten.erase(u_beg, u_end - u_beg);
        } else if (a_end <= u_beg) {
            rewritten.erase(u_beg, u_end - u_beg);
            rewritten.replace(a_beg, a_end - a_beg, synthesized_arch);
        } else {
            const size_t lo = std::min(u_beg, a_beg);
            const size_t hi = std::max(u_end, a_end);
            rewritten.replace(lo, hi - lo, synthesized_arch);
        }
    } else {
        // Case (b): standalone top-level @use("...") without `fn arch` -> replace @use with synthesized `fn arch`
        const size_t u_beg = line_col_to_byte_offset(rewritten, mod.use_attr_span.line, mod.use_attr_span.col);
        const size_t u_end = line_col_to_byte_offset(rewritten, mod.use_attr_span.end_line, mod.use_attr_span.end_col);
        if (u_beg <= u_end && u_end <= rewritten.size()) {
            rewritten.replace(u_beg, u_end - u_beg, synthesized_arch);
        }
    }

    // If `@arch(...)` is absent at top of file and `meta.cfg.arch` is non-empty, prepend `@arch("<arch>")\n\n`
    if (mod.arch_names.empty() && !meta.cfg.arch.empty()) {
        rewritten = "@arch(\"" + escape_oom_string(meta.cfg.arch) + "\")\n\n" + rewritten;
    }

    out_rewritten_source = std::move(rewritten);
    if (out_changed) *out_changed = true;
    return true;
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

bool compile_oom_to_ir(const std::string&    source,
                       const ModelConfig&    cfg,
                       const TensorShapeMap& weight_shapes,
                       ModelIR&              out_ir,
                       std::string*          out_error,
                       const std::string&    base_dir) {
    std::string expanded;
    bool changed = false;
    std::string use_err;
    if (!expand_oom_use_directives(source, expanded, &changed, &use_err, base_dir)) {
        if (out_error) *out_error = use_err;
        return false;
    }
    const std::string& eff_src = changed ? expanded : source;
    return compile_oom_to_ir_named(eff_src, cfg, weight_shapes, out_ir, out_error, base_dir, "<script.oom>");
}

bool compile_oom_file_to_ir(const std::string&    file_path,
                            const ModelConfig&    cfg,
                            const TensorShapeMap& weight_shapes,
                            ModelIR&              out_ir,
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

    std::string expanded;
    bool changed = false;
    std::string use_err;
    if (!expand_oom_use_directives(raw_src, expanded, &changed, &use_err, base_dir)) {
        if (out_error) *out_error = use_err;
        return false;
    }
    if (changed) {
        std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (out_error) *out_error = "Failed to rewrite .oom file after expanding @use(...): " + file_path;
            return false;
        }
        ofs.write(expanded.data(), static_cast<std::streamsize>(expanded.size()));
        if (!ofs.good()) {
            if (out_error) *out_error = "Failed writing expanded @use(...) source to: " + file_path;
            return false;
        }
    }
    const std::string& eff_src = changed ? expanded : raw_src;
    return compile_oom_to_ir_named(eff_src, cfg, weight_shapes, out_ir, out_error, base_dir, file_path);
}

bool extract_oom_param_specs(const std::string&      source,
                             const ModelConfig&      cfg,
                             std::vector<ParamSpec>& out_params,
                             std::string*            out_error,
                             const std::string&      base_dir) {
    std::string expanded;
    bool changed = false;
    std::string use_err;
    if (!expand_oom_use_directives(source, expanded, &changed, &use_err, base_dir)) {
        if (out_error) *out_error = use_err;
        return false;
    }
    const std::string& eff_src = changed ? expanded : source;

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

    std::string expanded;
    bool changed = false;
    std::string use_err;
    if (!expand_oom_use_directives(source, expanded, &changed, &use_err, base_dir)) {
        if (out_error) *out_error = use_err;
        return false;
    }
    const std::string& eff_src = changed ? expanded : source;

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
