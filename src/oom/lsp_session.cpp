#include "llmoo/oom/lsp_session.hpp"
#include "llmoo/io/model_io.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <set>
#include <sstream>
#include <unordered_set>

namespace llmoo::oom {

namespace {

using json = nlohmann::json;

json span_to_range(const SourceSpan& sp) {
    return {
        {"start", {{"line", std::max(0, sp.line)},     {"character", std::max(0, sp.col)}}},
        {"end",   {{"line", std::max(0, sp.end_line)}, {"character", std::max(0, sp.end_col)}}},
    };
}

std::string normalize_vpath(std::string p) {
    for (char& c : p) {
        if (c == '\\') c = '/';
    }
    while (p.rfind("./", 0) == 0) {
        p.erase(0, 2);
    }
    return p;
}

std::string canonical_vkey(std::string p) {
    p = normalize_vpath(std::move(p));
    while (!p.empty() && p.front() == '/') p.erase(0, 1);
    return p;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string expand_tilde(const std::string& p) {
    if (p.empty() || p[0] != '~') return p;
    if (p.size() > 1 && p[1] != '/' && p[1] != '\\') return p;
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') home = std::getenv("USERPROFILE");
    if (!home || home[0] == '\0') return p;
    return std::string(home) + p.substr(1);
}

std::string format_human_size(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1);
    if (bytes >= 1024ULL * 1024ULL * 1024ULL) {
        oss << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GB";
    } else if (bytes >= 1024ULL * 1024ULL) {
        oss << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MB";
    } else if (bytes >= 1024ULL) {
        oss << (static_cast<double>(bytes) / 1024.0) << " KB";
    } else {
        return std::to_string(bytes) + " B";
    }
    return oss.str();
}

bool is_model_file_ext(const std::string& ext_lower) {
    return ext_lower == ".gguf" || ext_lower == ".safetensors" ||
           ext_lower == ".bin"  || ext_lower == ".llmoo";
}

std::string model_format_label_from_ext(const std::string& ext_lower) {
    if (ext_lower == ".gguf")        return "GGUF";
    if (ext_lower == ".safetensors") return "Safetensors";
    if (ext_lower == ".bin")         return "Llama2C";
    if (ext_lower == ".llmoo")       return "LlmooNative";
    return "Model";
}

bool starts_with_icase(const std::string& s, const std::string& prefix) {
    if (prefix.size() > s.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

void remap_expr_spans(const ExprPtr& e, const SourceSpan& sp) {
    if (!e) return;
    e->span = sp;
    remap_expr_spans(e->lhs, sp);
    remap_expr_spans(e->rhs, sp);
    remap_expr_spans(e->cond, sp);
    for (auto& a : e->args) {
        a.name_span = sp;
        remap_expr_spans(a.value, sp);
    }
    for (auto& el : e->elements) {
        remap_expr_spans(el, sp);
    }
}

void remap_tensor_type_spans(TensorTypeNode& tt, const SourceSpan& sp) {
    tt.span = sp;
    for (auto& d : tt.dims) {
        d.span = sp;
        remap_expr_spans(d.expr, sp);
        remap_expr_spans(d.default_expr, sp);
    }
}

void remap_weight_spans(WeightDecl& wd, const SourceSpan& sp) {
    wd.name_span     = sp;
    wd.fallback_span = sp;
    wd.span          = sp;
    remap_expr_spans(wd.tensor_name_expr, sp);
    remap_tensor_type_spans(wd.type, sp);
}

void remap_stmt_spans(const StmtPtr& st, const SourceSpan& sp) {
    if (!st) return;
    st->span             = sp;
    st->name_span        = sp;
    st->scalar_type_span = sp;
    if (st->type_ann.has_value()) remap_tensor_type_spans(*st->type_ann, sp);
    for (auto& ts : st->tuple_spans) ts = sp;
    remap_expr_spans(st->expr, sp);
    remap_expr_spans(st->range_start, sp);
    remap_expr_spans(st->range_end, sp);
    for (auto& sub : st->body) remap_stmt_spans(sub, sp);
    for (auto& sub : st->else_body) remap_stmt_spans(sub, sp);
    if (st->kind == Stmt::Kind::Weight) {
        remap_weight_spans(st->weight_decl, sp);
    } else if (st->kind == Stmt::Kind::Prefix) {
        st->prefix_decl.name_span = sp;
        st->prefix_decl.span      = sp;
        remap_expr_spans(st->prefix_decl.prefix_expr, sp);
    } else if (st->kind == Stmt::Kind::Cache) {
        st->cache_decl.name_span = sp;
        st->cache_decl.span      = sp;
        remap_expr_spans(st->cache_decl.len_expr, sp);
        st->cache_decl.dim_expr.span = sp;
        remap_expr_spans(st->cache_decl.dim_expr.expr, sp);
        remap_expr_spans(st->cache_decl.dim_expr.default_expr, sp);
    } else if (st->kind == Stmt::Kind::Layer) {
        st->layer_decl.name_span = sp;
        st->layer_decl.span      = sp;
        remap_expr_spans(st->layer_decl.count_expr, sp);
        remap_expr_spans(st->layer_decl.prefix_expr, sp);
        for (auto& w : st->layer_decl.weights) remap_weight_spans(w, sp);
        for (auto& p : st->layer_decl.prefixes) {
            p.name_span = sp;
            p.span      = sp;
            remap_expr_spans(p.prefix_expr, sp);
        }
    }
}

void remap_arch_fn_spans(ArchFn& fn, const SourceSpan& sp) {
    fn.cfg_param_span = sp;
    fn.name_span      = sp;
    fn.span           = sp;
    for (auto& st : fn.body) remap_stmt_spans(st, sp);
}

bool spans_equal(const SourceSpan& a, const SourceSpan& b) {
    return a.line == b.line && a.col == b.col && a.end_line == b.end_line && a.end_col == b.end_col;
}

bool cursor_inside_init_call(const std::string& prefix) {
    size_t i = prefix.size();
    while (i > 0 && (std::isalnum(static_cast<unsigned char>(prefix[i - 1])) || prefix[i - 1] == '_')) --i;
    while (i > 0 && std::isspace(static_cast<unsigned char>(prefix[i - 1]))) --i;
    if (i == 0 || prefix[i - 1] != '(') return false;
    --i;
    while (i > 0 && std::isspace(static_cast<unsigned char>(prefix[i - 1]))) --i;
    if (i < 4) return false;
    if (prefix.compare(i - 4, 4, "init") != 0) return false;
    if (i > 4 && (std::isalnum(static_cast<unsigned char>(prefix[i - 5])) || prefix[i - 5] == '_')) {
        return false;
    }
    return true;
}

struct StringPathContext {
    enum class Kind : uint8_t { None, UseModel, ImportOom };
    Kind        kind = Kind::None;
    size_t      quote_col = 0; // column of opening `"`
    std::string typed;         // text between opening `"` and cursor
};

StringPathContext detect_string_path_context(const std::string& prefix) {
    StringPathContext ctx;
    bool in_str = false;
    size_t open_q = std::string::npos;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (prefix[i] == '"' && (i == 0 || prefix[i - 1] != '\\')) {
            if (!in_str) {
                in_str = true;
                open_q = i;
            } else {
                in_str = false;
                open_q = std::string::npos;
            }
        }
    }
    if (!in_str || open_q == std::string::npos) return ctx;

    std::string before = prefix.substr(0, open_q);
    while (!before.empty() && std::isspace(static_cast<unsigned char>(before.back()))) before.pop_back();

    // Check `@use(`
    if (!before.empty() && before.back() == '(') {
        size_t j = before.size() - 1;
        while (j > 0 && std::isspace(static_cast<unsigned char>(before[j - 1]))) --j;
        if (j >= 3 && before.compare(j - 3, 3, "use") == 0) {
            size_t k = j - 3;
            while (k > 0 && std::isspace(static_cast<unsigned char>(before[k - 1]))) --k;
            if (k > 0 && before[k - 1] == '@') {
                ctx.kind      = StringPathContext::Kind::UseModel;
                ctx.quote_col = open_q;
                ctx.typed     = prefix.substr(open_q + 1);
                return ctx;
            }
        }
    }

    // Check `import`
    if (before.size() >= 6 && before.compare(before.size() - 6, 6, "import") == 0) {
        if (before.size() == 6 ||
            (!std::isalnum(static_cast<unsigned char>(before[before.size() - 7])) &&
             before[before.size() - 7] != '_')) {
            ctx.kind      = StringPathContext::Kind::ImportOom;
            ctx.quote_col = open_q;
            ctx.typed     = prefix.substr(open_q + 1);
            return ctx;
        }
    }

    return ctx;
}

std::string uri_to_file_path(const std::string& uri) {
    const std::string file_pfx = "file://";
    const std::string vfs_pfx  = "vfs://";
    std::string raw;
    if (uri.rfind(file_pfx, 0) == 0) {
        raw = uri.substr(file_pfx.size());
    } else if (uri.rfind(vfs_pfx, 0) == 0) {
        raw = uri.substr(vfs_pfx.size());
    } else {
        return "";
    }
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '%' && i + 2 < raw.size() &&
            std::isxdigit(static_cast<unsigned char>(raw[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(raw[i + 2]))) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                return 10 + (c - 'A');
            };
            out.push_back(static_cast<char>((hex(raw[i + 1]) << 4) | hex(raw[i + 2])));
            i += 2;
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

std::string file_path_to_uri(const std::string& path) {
    if (path.empty()) return "";
    if (path.rfind("file://", 0) == 0 || path.rfind("vfs://", 0) == 0) return path;
    std::string norm = path;
    for (char& c : norm) {
        if (c == '\\') c = '/';
    }
    if (norm[0] != '/') return "file:///" + norm;
    return "file://" + norm;
}

int span_size(const SourceSpan& sp) {
    return (sp.end_line - sp.line) * 10000 + std::max(0, sp.end_col - sp.col);
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::string cur;
    for (char c : text) {
        if (c == '\r') continue;
        if (c == '\n') {
            lines.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    lines.push_back(cur);
    return lines;
}

// LSP 3.17 SymbolKind — used ONLY for `textDocument/documentSymbol`
int symbol_kind_to_lsp(SymbolInfo::Kind k) {
    using K = SymbolInfo::Kind;
    switch (k) {
        case K::Function: return 12; // SymbolKind::Function
        case K::Param:    return 13; // SymbolKind::Variable
        case K::Variable: return 13; // SymbolKind::Variable
        case K::Weight:   return 8;  // SymbolKind::Field
        case K::Prefix:   return 14; // SymbolKind::Constant
        case K::Cache:    return 23; // SymbolKind::Struct
        case K::Layer:    return 5;  // SymbolKind::Class
        case K::LoopVar:  return 13; // SymbolKind::Variable
    }
    return 13;
}

// LSP 3.17 CompletionItemKind — NEVER returns 8 (Interface) or 13 (Enum)
int completion_kind_for_symbol(const SymbolInfo& sym) {
    using K = SymbolInfo::Kind;
    switch (sym.kind) {
        case K::Function: return 3;  // Function
        case K::Weight:   return 5;  // Field
        case K::Param:    return 6;  // Variable
        case K::Variable:
            if (sym.container == "arch" &&
                (sym.type.kind == OomType::Kind::Int || sym.type.kind == OomType::Kind::Float ||
                 sym.type.kind == OomType::Kind::Bool || sym.type.kind == OomType::Kind::String)) {
                return 10; // Property
            }
            return 6; // Variable
        case K::Prefix:   return 21; // Constant
        case K::Cache:    return 22; // Struct
        case K::Layer:    return 7;  // Class
        case K::LoopVar:  return 6;  // Variable
    }
    return 6;
}

json make_symbol_completion(const SymbolInfo& sym) {
    const std::string type_label = sym.type.human_type_label();
    return {
        {"label",  sym.name},
        {"kind",   completion_kind_for_symbol(sym)},
        {"detail", sym.type.human_detail()},
        {"labelDetails", {
            {"detail",      " " + sym.type.to_string()},
            {"description", type_label},
        }},
        {"data", {{"oomTypeLabel", type_label}}},
    };
}

struct InitializerDoc {
    const char* name;
    const char* formula;
    const char* description;
};

const std::vector<InitializerDoc>& oom_initializer_docs() {
    static const std::vector<InitializerDoc> kInits = {
        {"he_normal",      "N(0, sqrt(2 / fan_in))",
         "Kaiming 正态初始化 N(0, √(2/fan_in))，最适合 ReLU / SiLU / SwiGLU 隐藏层权重"},
        {"he_uniform",     "U(-sqrt(6 / fan_in), sqrt(6 / fan_in))",
         "Kaiming 均匀初始化 U(-√(6/fan_in), √(6/fan_in))，适合 ReLU / SiLU 隐藏层权重"},
        {"xavier_uniform", "U(-sqrt(6 / (fan_in + fan_out)), +lim)",
         "Glorot 均匀初始化 U(-√(6/(fan_in+fan_out)), √(6/(fan_in+fan_out)))，适合线性输出层、注意力投影与 Tanh/Sigmoid"},
        {"xavier_normal",  "N(0, sqrt(2 / (fan_in + fan_out)))",
         "Glorot 正态初始化 N(0, √(2/(fan_in+fan_out)))，平衡前向激活与反向梯度方差"},
        {"zeros",          "0.0",
         "全零初始化 0.0，常用于 bias 偏置项或残差门控零起点"},
        {"ones",           "1.0",
         "全一初始化 1.0，常用于 RMSNorm / LayerNorm 缩放权重"},
        {"normal",         "N(0, 0.02)",
         "小方差正态初始化 N(0, 0.02)，常用于 Embedding 词嵌入与 Transformer 权重"},
        {"uniform",        "U(-0.05, 0.05)",
         "小区间均匀初始化 U(-0.05, 0.05)，用于对称小范围均匀随机权重初始化"},
    };
    return kInits;
}

std::string format_oom_source(const std::string& src) {
    auto lines = split_lines(src);
    std::ostringstream out;
    int indent = 0;
    bool prev_blank = false;

    for (size_t i = 0; i < lines.size(); ++i) {
        std::string raw = lines[i];
        size_t a = 0;
        while (a < raw.size() && (raw[a] == ' ' || raw[a] == '\t')) ++a;
        size_t b = raw.size();
        while (b > a && (raw[b - 1] == ' ' || raw[b - 1] == '\t')) --b;
        std::string trimmed = raw.substr(a, b - a);

        if (trimmed.empty()) {
            if (!prev_blank && i + 1 < lines.size()) {
                out << "\n";
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        int cur_indent = indent;
        if (!trimmed.empty() && trimmed[0] == '}') {
            cur_indent = std::max(0, indent - 1);
        }
        int extra = (trimmed.rfind(">>", 0) == 0 || trimmed[0] == '?' || trimmed[0] == ':') ? 1 : 0;

        for (int k = 0; k < (cur_indent + extra) * 4; ++k) out << ' ';
        out << trimmed << "\n";

        bool in_str = false;
        for (size_t j = 0; j < trimmed.size(); ++j) {
            char c = trimmed[j];
            if (!in_str && c == '/' && j + 1 < trimmed.size() && trimmed[j + 1] == '/') break;
            if (c == '"' && (j == 0 || trimmed[j - 1] != '\\')) in_str = !in_str;
            if (in_str) continue;
            if (c == '{') ++indent;
            else if (c == '}') indent = std::max(0, indent - 1);
        }
    }
    return out.str();
}

json make_lsp_diag_json(const Diagnostic& d) {
    std::string full_msg = d.message;
    if (!d.hint.empty()) {
        full_msg += "\nhint: " + d.hint;
    }
    json j = {
        {"range",    span_to_range(d.span)},
        {"severity", static_cast<int>(d.severity)},
        {"source",   "oom-lsp"},
        {"message",  full_msg},
    };
    if (!d.code.empty()) {
        j["code"] = d.code;
    }
    return j;
}

} // namespace

void OomLspSession::set_virtual_file(const std::string& path, const std::string& content) {
    std::string norm = normalize_vpath(path);
    virtual_files_[norm] = content;
    if (!norm.empty() && norm.front() == '/') {
        virtual_files_[norm.substr(1)] = content;
    }
}

void OomLspSession::remove_virtual_file(const std::string& path) {
    std::string norm = normalize_vpath(path);
    virtual_files_.erase(norm);
    if (!norm.empty() && norm.front() == '/') {
        virtual_files_.erase(norm.substr(1));
    }
}

void OomLspSession::clear_virtual_files() {
    virtual_files_.clear();
}

void OomLspSession::set_virtual_binary_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    const std::string key = canonical_vkey(path);
    if (!key.empty()) {
        virtual_binary_files_[key] = bytes;
    }
}

void OomLspSession::remove_virtual_binary_file(const std::string& path) {
    const std::string key = canonical_vkey(path);
    virtual_binary_files_.erase(key);
}

void OomLspSession::clear_virtual_binary_files() {
    virtual_binary_files_.clear();
}

void OomLspSession::set_model_header_reader(ModelHeaderReadFn reader) {
    model_header_reader_ = std::move(reader);
}

ModelHeaderReadFn OomLspSession::make_session_model_reader(const std::string& base_dir) const {
    return [this, base_dir](const std::string& path, io::ParsedModel& out_meta, std::string* err) -> bool {
        if (model_header_reader_) {
            if (model_header_reader_(path, out_meta, err)) return true;
        }
        // Check virtual binary files (Browser VFS / tests)
        const std::string key = canonical_vkey(path);
        std::vector<std::string> vkeys = {key};
        if (!base_dir.empty()) {
            std::string joined = canonical_vkey((std::filesystem::path(base_dir) / path).lexically_normal().string());
            if (!joined.empty() && joined != key) vkeys.push_back(joined);
        }
        if (key.rfind("models/", 0) != 0) vkeys.push_back("models/" + key);
        for (const auto& vk : vkeys) {
            auto it = virtual_binary_files_.find(vk);
            if (it != virtual_binary_files_.end()) {
                return io::inspect_model_metadata_memory(it->second.data(), it->second.size(), out_meta, err, vk);
            }
        }
        return false;
    };
}

LspAnalysisResult OomLspSession::analyze_internal(const std::string& uri, const std::string& text) {
    DocState st;
    st.uri   = uri;
    st.text  = text;
    st.lines = split_lines(text);

    std::string base_dir;
    std::string path_str = uri_to_file_path(uri);
    if (!path_str.empty()) {
        base_dir = std::filesystem::path(path_str).parent_path().string();
    } else if (!uri.empty()) {
        base_dir = std::filesystem::path(normalize_vpath(uri)).parent_path().string();
    }

    // Build merged virtual overlay from registered virtual files + other open docs
    std::unordered_map<std::string, std::string> merged_vfs = virtual_files_;
    for (const auto& [doc_uri, doc_st] : docs_) {
        if (doc_uri == uri) continue;
        std::string dp = uri_to_file_path(doc_uri);
        if (!dp.empty()) {
            std::string norm = normalize_vpath(dp);
            merged_vfs.emplace(norm, doc_st.text);
            if (!norm.empty() && norm.front() == '/') {
                merged_vfs.emplace(norm.substr(1), doc_st.text);
            }
        }
    }

    ScopedVirtualOomOverlay overlay(&merged_vfs);
    const bool parsed_ok = parse_oom(text, st.mod, st.parse_diags);

    // Live virtual `@use("...")` synthesis so `a.` and `b.` completion/hover/typecheck work BEFORE saving
    bool synthesized_live_use = false;
    std::string use_hover_md;
    std::optional<Diagnostic> use_error_diag;

    if (st.mod.has_use_directive) {
        io::ParsedModel meta;
        std::string use_err;
        auto reader = make_session_model_reader(base_dir);
        bool inspected = false;
        if (!st.mod.use_model_path.empty()) {
            // Try virtual reader first, then filesystem
            if (reader(st.mod.use_model_path, meta, &use_err)) {
                inspected = true;
            } else {
                // Delegate path resolution to expand_oom_use_directives-compatible lookup
                namespace fs = std::filesystem;
                const std::string exp = expand_tilde(st.mod.use_model_path);
                std::vector<std::string> cands;
                fs::path p(exp);
                if (p.is_absolute()) {
                    cands.push_back(p.lexically_normal().string());
                } else {
                    if (!base_dir.empty()) {
                        cands.push_back((fs::path(base_dir) / p).lexically_normal().string());
                        fs::path par = fs::path(base_dir).parent_path();
                        if (!par.empty()) cands.push_back((par / p).lexically_normal().string());
                    }
                    cands.push_back(exp);
                }
                std::error_code ec;
                for (const auto& c : cands) {
                    if (reader(c, meta, &use_err)) {
                        inspected = true;
                        break;
                    }
                    if (fs::exists(c, ec) && io::inspect_model_metadata_file(c, meta, &use_err)) {
                        inspected = true;
                        break;
                    }
                }
            }
        } else {
            use_err = "@use(...) model path is empty";
        }

        if (inspected) {
            const bool       orig_arch_present   = st.mod.arch_fn.present;
            const SourceSpan orig_arch_span      = st.mod.arch_fn.span;
            const SourceSpan orig_arch_name_span = st.mod.arch_fn.name_span;

            const std::string synth_arch_src = synthesize_arch_fn_from_model(meta);
            OomModule synth_mod;
            std::vector<Diagnostic> synth_diags;
            if (parse_oom(synth_arch_src, synth_mod, synth_diags) && synth_mod.arch_fn.present) {
                remap_arch_fn_spans(synth_mod.arch_fn, st.mod.use_attr_span);
                st.mod.arch_fn           = std::move(synth_mod.arch_fn);
                st.mod.arch_fn.span      = orig_arch_present ? orig_arch_span : st.mod.use_attr_span;
                st.mod.arch_fn.name_span = orig_arch_present ? orig_arch_name_span : st.mod.use_attr_span;
                synthesized_live_use     = true;

                std::ostringstream md;
                md << "```oom\n@use(\"" << st.mod.use_model_path << "\")\n```\n"
                   << "**Model Header Inspected** (" << io::model_format_name(meta.format);
                if (!meta.cfg.arch.empty()) md << ", arch `" << meta.cfg.arch << "`";
                md << ", " << meta.tensors.size() << " tensors)";
                if (meta.cfg.get_int("n_layer", 0) > 0 || meta.cfg.get_int("n_embd", 0) > 0) {
                    md << "\n- `n_layer=" << meta.cfg.get_int("n_layer", 0)
                       << "`, `n_embd=" << meta.cfg.get_int("n_embd", 0)
                       << "`, `n_vocab=" << meta.cfg.get_int("n_vocab", 0) << "`";
                }
                md << "\n\nUse Code Action or Save/Compile to materialize `fn arch` and remove `@use`.";
                use_hover_md = md.str();
            }
        } else {
            use_error_diag = Diagnostic{
                Diagnostic::Severity::Error,
                st.mod.use_path_span,
                "Cannot inspect model header for @use(\"" + st.mod.use_model_path + "\"): " +
                    (use_err.empty() ? "file not found or unrecognized format" : use_err),
                "E020",
                "model file could not be inspected",
                "check the relative/absolute path to a .gguf, .safetensors, .bin, or .llmoo model file"
            };
        }
    }

    st.tc = typecheck_oom(st.mod, base_dir);

    if (synthesized_live_use) {
        // Strip phantom inlay hints / overlapping hovers mapped onto `@use(...)`
        st.tc.inlay_hints.erase(
            std::remove_if(st.tc.inlay_hints.begin(), st.tc.inlay_hints.end(),
                           [&](const InlayHintEntry& ih) {
                               return ih.line == st.mod.use_attr_span.end_line &&
                                      ih.col == st.mod.use_attr_span.end_col;
                           }),
            st.tc.inlay_hints.end());
        st.tc.hovers.erase(
            std::remove_if(st.tc.hovers.begin(), st.tc.hovers.end(),
                           [&](const HoverEntry& h) {
                               return spans_equal(h.span, st.mod.use_attr_span);
                           }),
            st.tc.hovers.end());
        if (!use_hover_md.empty()) {
            st.tc.hovers.push_back({st.mod.use_attr_span, use_hover_md});
        }
    }
    if (use_error_diag.has_value()) {
        st.tc.diagnostics.push_back(*use_error_diag);
        st.tc.ok = false;
    }

    LspAnalysisResult out;
    out.has_train_fn = st.mod.train_fn.present;
    out.diagnostics.reserve(st.parse_diags.size() + st.tc.diagnostics.size());
    for (const auto& d : st.parse_diags) out.diagnostics.push_back(d);
    for (const auto& d : st.tc.diagnostics) out.diagnostics.push_back(d);

    out.ok = parsed_ok && st.tc.ok;
    const std::string display_name = path_str.empty() ? (uri.empty() ? "<script.oom>" : uri) : path_str;
    out.formatted_diagnostics = format_oom_diagnostics_human(text, out.diagnostics, display_name);
    out.symbols               = st.tc.symbols;
    out.hovers                = st.tc.hovers;
    out.inlay_hints           = st.tc.inlay_hints;

    docs_[uri] = std::move(st);
    return out;
}

LspAnalysisResult OomLspSession::analyze_document(const std::string& uri, const std::string& source) {
    return analyze_internal(uri, source);
}

std::optional<size_t> OomLspSession::find_symbol_at(const DocState& doc, int line, int col) const {
    for (const auto& r : doc.tc.references) {
        if (r.span.contains(line, col)) return r.symbol_idx;
    }
    for (size_t i = 0; i < doc.tc.symbols.size(); ++i) {
        if (doc.tc.symbols[i].def_span.contains(line, col)) return i;
    }
    return std::nullopt;
}

std::optional<std::string> OomLspSession::handle_message(const std::string&        jsonrpc_msg,
                                                         std::vector<std::string>& out_notifications) {
    json msg;
    try {
        msg = json::parse(jsonrpc_msg);
    } catch (...) {
        return std::nullopt;
    }

    const std::string method = msg.value("method", "");
    const bool has_id = msg.contains("id") && !msg["id"].is_null();
    const json id     = has_id ? msg["id"] : json();
    const json params = msg.contains("params") ? msg["params"] : json::object();

    auto make_resp = [&](const json& result) -> std::string {
        return json{{"jsonrpc", "2.0"}, {"id", id}, {"result", result}}.dump();
    };
    auto push_notif = [&](const std::string& m, const json& p) {
        out_notifications.push_back(json{{"jsonrpc", "2.0"}, {"method", m}, {"params", p}}.dump());
    };
    auto publish_analysis = [&](const std::string& uri, const std::string& text) {
        LspAnalysisResult res = analyze_internal(uri, text);
        json diags = json::array();
        for (const auto& d : res.diagnostics) {
            diags.push_back(make_lsp_diag_json(d));
        }
        push_notif("textDocument/publishDiagnostics", {{"uri", uri}, {"diagnostics", diags}});
    };

    if (method == "initialize") {
        json caps = {
            {"textDocumentSync", 1},
            {"hoverProvider", true},
            {"inlayHintProvider", true},
            {"definitionProvider", true},
            {"referencesProvider", true},
            {"documentSymbolProvider", true},
            {"documentFormattingProvider", true},
            {"codeActionProvider", true},
            {"completionProvider", {
                {"resolveProvider", false},
                {"triggerCharacters", {".", ">", ":", "@", "(", "\"", "/"}},
            }},
            {"signatureHelpProvider", {
                {"triggerCharacters", {"(", ","}},
            }},
        };
        return make_resp({
            {"capabilities", caps},
            {"serverInfo", {{"name", "oom-lsp"}, {"version", "0.3.0"}}},
        });
    }

    if (method == "initialized") return std::nullopt;

    if (method == "shutdown") {
        shutdown_requested_ = true;
        return make_resp(nullptr);
    }

    if (method == "exit") {
        should_exit_ = true;
        return std::nullopt;
    }

    if (method == "textDocument/didOpen") {
        const auto& td = params["textDocument"];
        publish_analysis(td.value("uri", ""), td.value("text", ""));
        return std::nullopt;
    }

    if (method == "textDocument/didChange") {
        const std::string uri = params["textDocument"].value("uri", "");
        if (params.contains("contentChanges") && !params["contentChanges"].empty()) {
            publish_analysis(uri, params["contentChanges"].back().value("text", ""));
        }
        return std::nullopt;
    }

    if (method == "textDocument/didSave") {
        const std::string uri = params["textDocument"].value("uri", "");
        if (params.contains("text") && params["text"].is_string()) {
            publish_analysis(uri, params["text"].get<std::string>());
        } else if (auto it = docs_.find(uri); it != docs_.end()) {
            publish_analysis(uri, it->second.text);
        }
        return std::nullopt;
    }

    if (method == "textDocument/didClose") {
        const std::string uri = params["textDocument"].value("uri", "");
        docs_.erase(uri);
        push_notif("textDocument/publishDiagnostics", {{"uri", uri}, {"diagnostics", json::array()}});
        return std::nullopt;
    }

    if (method == "textDocument/hover") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(nullptr);
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);

        const HoverEntry* best = nullptr;
        int best_sz = 1000000000;
        for (const auto& h : it->second.tc.hovers) {
            if (h.span.contains(line, col)) {
                int sz = span_size(h.span);
                if (sz <= best_sz) {
                    best_sz = sz;
                    best    = &h;
                }
            }
        }
        if (!best) return make_resp(nullptr);
        return make_resp({
            {"contents", {{"kind", "markdown"}, {"value", best->markdown}}},
            {"range",    span_to_range(best->span)},
        });
    }

    if (method == "textDocument/inlayHint") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(json::array());

        int start_line = 0, end_line = 1000000000;
        if (params.contains("range")) {
            start_line = params["range"]["start"].value("line", 0);
            end_line   = params["range"]["end"].value("line", 1000000000);
        }

        json hints = json::array();
        for (const auto& ih : it->second.tc.inlay_hints) {
            if (ih.line < start_line || ih.line > end_line) continue;
            hints.push_back({
                {"position",    {{"line", ih.line}, {"character", ih.col}}},
                {"label",       ih.label},
                {"kind",        1}, // Type
                {"paddingLeft", false},
            });
        }
        return make_resp(hints);
    }

    if (method == "textDocument/completion") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        json items = json::array();
        if (it == docs_.end()) return make_resp(items);

        const auto& doc = it->second;
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);
        std::string prefix;
        if (line >= 0 && static_cast<size_t>(line) < doc.lines.size()) {
            const auto& ln = doc.lines[static_cast<size_t>(line)];
            prefix = ln.substr(0, std::min(static_cast<size_t>(std::max(0, col)), ln.size()));
        }

        // 0a. Path completion inside `@use("...")` or `import "..."`
        const StringPathContext path_ctx = detect_string_path_context(prefix);
        if (path_ctx.kind != StringPathContext::Kind::None) {
            namespace fs = std::filesystem;
            const bool is_use = (path_ctx.kind == StringPathContext::Kind::UseModel);

            const std::string typed = path_ctx.typed;
            const size_t slash = typed.find_last_of("/\\");
            const std::string dir_part    = (slash == std::string::npos) ? "" : typed.substr(0, slash + 1);
            const std::string name_prefix = (slash == std::string::npos) ? typed : typed.substr(slash + 1);
            const int edit_start_col = static_cast<int>(path_ctx.quote_col + 1 + dir_part.size());

            std::string base_dir;
            std::string doc_path = uri_to_file_path(uri);
            if (!doc_path.empty()) base_dir = fs::path(doc_path).parent_path().string();

            std::unordered_set<std::string> seen_labels;
            auto push_folder = [&](const std::string& folder_name) {
                const std::string label = folder_name + "/";
                if (!seen_labels.insert(label).second) return;
                items.push_back({
                    {"label",      label},
                    {"kind",       19}, // CompletionItemKind::Folder
                    {"detail",     "Folder"},
                    {"filterText", folder_name},
                    {"insertText", label},
                    {"textEdit", {
                        {"range", {
                            {"start", {{"line", line}, {"character", edit_start_col}}},
                            {"end",   {{"line", line}, {"character", col}}},
                        }},
                        {"newText", label},
                    }},
                    {"labelDetails", {{"description", "Folder"}}},
                    {"data", {{"oomTypeLabel", "Folder"}}},
                });
            };

            auto push_file = [&](const std::string& file_name,
                                 const std::string& detail_text,
                                 const std::string& type_label,
                                 int                replace_col_override = -1) {
                if (!seen_labels.insert(file_name).second) return;
                const int start_c = (replace_col_override >= 0) ? replace_col_override : edit_start_col;
                items.push_back({
                    {"label",      file_name},
                    {"kind",       17}, // CompletionItemKind::File
                    {"detail",     detail_text},
                    {"filterText", file_name},
                    {"insertText", file_name},
                    {"textEdit", {
                        {"range", {
                            {"start", {{"line", line}, {"character", start_c}}},
                            {"end",   {{"line", line}, {"character", col}}},
                        }},
                        {"newText", file_name},
                    }},
                    {"labelDetails", {
                        {"detail",      detail_text.empty() ? "" : (" " + detail_text)},
                        {"description", type_label},
                    }},
                    {"data", {{"oomTypeLabel", type_label}}},
                });
            };

            // (i) Virtual files (VFS binary models for @use, VFS .oom files for import)
            const std::string norm_dir = canonical_vkey(dir_part);
            if (is_use) {
                for (const auto& [vpath, bytes] : virtual_binary_files_) {
                    const std::string ext_low = to_lower_ascii(fs::path(vpath).extension().string());
                    if (!is_model_file_ext(ext_low)) continue;
                    const std::string detail = model_format_label_from_ext(ext_low) + " · " + format_human_size(bytes.size());

                    if (norm_dir.empty()) {
                        size_t first_sl = vpath.find('/');
                        if (first_sl == std::string::npos) {
                            if (starts_with_icase(vpath, name_prefix)) {
                                push_file(vpath, detail, "Model File");
                            }
                        } else {
                            std::string top_dir = vpath.substr(0, first_sl);
                            if (starts_with_icase(top_dir, name_prefix)) {
                                push_folder(top_dir);
                            }
                            if (starts_with_icase(vpath, name_prefix)) {
                                push_file(vpath, detail, "Model File", static_cast<int>(path_ctx.quote_col + 1));
                            }
                        }
                    } else if (vpath.rfind(norm_dir, 0) == 0) {
                        std::string rem = vpath.substr(norm_dir.size());
                        size_t next_sl = rem.find('/');
                        if (next_sl == std::string::npos) {
                            if (starts_with_icase(rem, name_prefix)) {
                                push_file(rem, detail, "Model File");
                            }
                        } else {
                            std::string sub_dir = rem.substr(0, next_sl);
                            if (starts_with_icase(sub_dir, name_prefix)) {
                                push_folder(sub_dir);
                            }
                        }
                    }
                }
            } else {
                // Virtual `.oom` files for `import "..."`
                for (const auto& [vpath_raw, content] : virtual_files_) {
                    const std::string vpath = canonical_vkey(vpath_raw);
                    if (to_lower_ascii(fs::path(vpath).extension().string()) != ".oom") continue;
                    const std::string detail = "OOM · " + format_human_size(content.size());
                    if (norm_dir.empty()) {
                        size_t first_sl = vpath.find('/');
                        if (first_sl == std::string::npos) {
                            if (starts_with_icase(vpath, name_prefix)) push_file(vpath, detail, "OOM Module");
                        } else {
                            std::string top_dir = vpath.substr(0, first_sl);
                            if (starts_with_icase(top_dir, name_prefix)) push_folder(top_dir);
                            if (starts_with_icase(vpath, name_prefix)) {
                                push_file(vpath, detail, "OOM Module", static_cast<int>(path_ctx.quote_col + 1));
                            }
                        }
                    } else if (vpath.rfind(norm_dir, 0) == 0) {
                        std::string rem = vpath.substr(norm_dir.size());
                        size_t next_sl = rem.find('/');
                        if (next_sl == std::string::npos) {
                            if (starts_with_icase(rem, name_prefix)) push_file(rem, detail, "OOM Module");
                        } else {
                            std::string sub_dir = rem.substr(0, next_sl);
                            if (starts_with_icase(sub_dir, name_prefix)) push_folder(sub_dir);
                        }
                    }
                }
            }

            // (ii) Filesystem directories & model / .oom files
            std::vector<fs::path> search_dirs;
            auto add_search_dir = [&](const fs::path& d) {
                std::error_code ec;
                if (d.empty() || !fs::is_directory(d, ec)) return;
                fs::path canon = fs::weakly_canonical(d, ec);
                if (canon.empty()) canon = d.lexically_normal();
                if (std::find(search_dirs.begin(), search_dirs.end(), canon) == search_dirs.end()) {
                    search_dirs.push_back(canon);
                }
            };

            const std::string exp_dir = expand_tilde(dir_part);
            if (!exp_dir.empty() && fs::path(exp_dir).is_absolute()) {
                add_search_dir(fs::path(exp_dir));
            } else {
                if (!base_dir.empty()) {
                    add_search_dir(fs::path(base_dir) / exp_dir);
                }
                std::error_code ec;
                fs::path cwd = fs::current_path(ec);
                if (!ec) {
                    add_search_dir(cwd / exp_dir);
                }
                if (!is_use) {
                    add_search_dir(fs::path("arch") / exp_dir);
                }
            }

            for (const auto& sdir : search_dirs) {
                std::error_code ec;
                std::vector<fs::directory_entry> entries;
                for (const auto& ent : fs::directory_iterator(sdir, ec)) {
                    if (ec) break;
                    entries.push_back(ent);
                }
                std::sort(entries.begin(), entries.end(), [](const fs::directory_entry& a, const fs::directory_entry& b) {
                    return a.path().filename().string() < b.path().filename().string();
                });

                for (const auto& ent : entries) {
                    const std::string fname = ent.path().filename().string();
                    if (fname.empty()) continue;
                    if (fname[0] == '.' && (name_prefix.empty() || name_prefix[0] != '.')) continue;
                    if (!starts_with_icase(fname, name_prefix)) continue;

                    std::error_code dec;
                    if (ent.is_directory(dec)) {
                        push_folder(fname);
                    } else if (ent.is_regular_file(dec)) {
                        const std::string ext_low = to_lower_ascii(ent.path().extension().string());
                        if (is_use) {
                            if (!is_model_file_ext(ext_low)) continue;
                            uint64_t fsz = ent.file_size(dec);
                            std::string detail = model_format_label_from_ext(ext_low) + " · " + format_human_size(fsz);
                            push_file(fname, detail, "Model File");
                        } else {
                            if (ext_low != ".oom") continue;
                            uint64_t fsz = ent.file_size(dec);
                            std::string detail = "OOM · " + format_human_size(fsz);
                            push_file(fname, detail, "OOM Module");
                        }
                    }
                }
            }

            return make_resp(items);
        }

        // 0b. Initializer completion inside `init(...)` (triggered immediately on `(`!)
        if (cursor_inside_init_call(prefix)) {
            for (const auto& init_doc : oom_initializer_docs()) {
                items.push_back({
                    {"label",         init_doc.name},
                    {"kind",          12}, // CompletionItemKind::Value
                    {"detail",        init_doc.formula},
                    {"documentation", init_doc.description},
                    {"labelDetails", {
                        {"detail",      std::string(" ") + init_doc.formula},
                        {"description", "Initializer"},
                    }},
                    {"data", {{"oomTypeLabel", "Initializer"}}},
                });
            }
            return make_resp(items);
        }

        size_t id_start = prefix.size();
        while (id_start > 0 && (std::isalnum(static_cast<unsigned char>(prefix[id_start - 1])) || prefix[id_start - 1] == '_')) {
            --id_start;
        }
        std::string before = prefix.substr(0, id_start);
        while (!before.empty() && std::isspace(static_cast<unsigned char>(before.back()))) before.pop_back();

        // 0c. Attribute completion right after `@`
        if (!before.empty() && before.back() == '@') {
            items.push_back({
                {"label",            "arch"},
                {"kind",             14}, // Keyword
                {"detail",           "@arch(\"name\")"},
                {"documentation",    "Declare architecture registration name(s) for this .oom module."},
                {"insertText",       "arch(\"${1:custom_model}\")"},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", "(\"name\")"}, {"description", "Attribute"}}},
                {"data",             {{"oomTypeLabel", "Attribute"}}},
            });
            items.push_back({
                {"label",            "use"},
                {"kind",             14}, // Keyword
                {"detail",           "@use(\"path/to/model.gguf\")"},
                {"documentation",    "Inspect a model file header (.gguf/.safetensors/.bin/.llmoo) to auto-synthesize fn arch and remove @use."},
                {"insertText",       "use(\"${1:models/model.gguf}\")"},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", "(\"model_path\")"}, {"description", "Attribute"}}},
                {"data",             {{"oomTypeLabel", "Attribute"}}},
            });
            return make_resp(items);
        }

        // 1. Member completion after `.`
        if (!before.empty() && before.back() == '.') {
            std::string obj;
            size_t end_obj = before.size() - 1;
            // Support indexed layer expression like `a.blk[l].`
            if (end_obj > 0 && before[end_obj - 1] == ']') {
                int depth = 1;
                size_t k = end_obj - 1;
                while (k > 0 && depth > 0) {
                    --k;
                    if (before[k] == ']') ++depth;
                    else if (before[k] == '[') --depth;
                }
                if (depth == 0) {
                    size_t id_e = k;
                    while (id_e > 0 && std::isspace(static_cast<unsigned char>(before[id_e - 1]))) --id_e;
                    size_t id_s = id_e;
                    while (id_s > 0 && (std::isalnum(static_cast<unsigned char>(before[id_s - 1])) || before[id_s - 1] == '_')) --id_s;
                    const std::string layer_name = before.substr(id_s, id_e - id_s);
                    auto lit = doc.tc.layer_members.find(layer_name);
                    if (lit != doc.tc.layer_members.end()) {
                        for (const auto& m : lit->second) {
                            items.push_back(make_symbol_completion(m));
                        }
                        return make_resp(items);
                    }
                }
            }

            size_t p = end_obj;
            while (p > 0 && (std::isalnum(static_cast<unsigned char>(before[p - 1])) || before[p - 1] == '_')) --p;
            obj = before.substr(p, end_obj - p);

            bool is_cfg = (obj == "cfg" || obj == doc.mod.arch_fn.cfg_param);
            for (const auto& tp : doc.mod.train_fn.params) {
                if (tp.is_config && tp.name == obj) is_cfg = true;
            }
            if (is_cfg) {
                const std::vector<std::pair<const char*, const char*>> kCfgMethods = {
                    {"int",      "int(\"key\", default) -> int"},
                    {"float",    "float(\"key\", default) -> float"},
                    {"bool",     "bool(\"key\", default) -> bool"},
                    {"str",      "str(\"key\", default) -> string"},
                    {"int_list", "int_list(\"key\") -> int[]"},
                    {"str_list", "str_list(\"key\") -> string[]"},
                    {"has",      "has(\"key\") -> bool"},
                };
                for (const auto& [m, sig] : kCfgMethods) {
                    items.push_back({
                        {"label",  m},
                        {"kind",   2}, // CompletionItemKind::Method
                        {"detail", sig},
                        {"labelDetails", {{"detail", std::string(" ") + sig}, {"description", "Config Method"}}},
                        {"data", {{"oomTypeLabel", "Config Method"}}},
                    });
                }
                return make_resp(items);
            }

            bool is_arch = (obj == "a");
            for (const auto& fp : doc.mod.forward_fn.params) {
                if (fp.is_arch && fp.name == obj) is_arch = true;
            }
            for (const auto& tp : doc.mod.train_fn.params) {
                if (tp.is_arch && tp.name == obj) is_arch = true;
            }
            if (is_arch) {
                for (const auto& [name, sym] : doc.tc.arch_members) {
                    items.push_back(make_symbol_completion(sym));
                }
                return make_resp(items);
            }

            for (const auto& sym : doc.tc.symbols) {
                if (sym.name == obj && sym.type.kind == OomType::Kind::LayerRef) {
                    auto lit = doc.tc.layer_members.find(sym.type.ref_name);
                    if (lit != doc.tc.layer_members.end()) {
                        for (const auto& m : lit->second) {
                            items.push_back(make_symbol_completion(m));
                        }
                        return make_resp(items);
                    }
                }
            }
            return make_resp(items);
        }

        // 2. Pipeline operator completion after `>>`
        if (before.size() >= 2 && before.substr(before.size() - 2) == ">>") {
            for (const auto& op : oom_builtin_op_docs()) {
                if (op.name == "exists" || op.name == "dim" || op.name == "uninit" ||
                    op.name == "sqrt" || op.name == "max" || op.name == "min") continue;
                items.push_back({
                    {"label",            op.name},
                    {"kind",             3}, // Function
                    {"detail",           op.signature},
                    {"documentation",    op.summary},
                    {"insertText",       op.snippet},
                    {"insertTextFormat", 2}, // Snippet
                    {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Operator"}}},
                    {"data",             {{"oomTypeLabel", "Operator"}}},
                });
            }
            for (const auto& op : doc.tc.imported_op_docs) {
                items.push_back({
                    {"label",            op.name},
                    {"kind",             3},
                    {"detail",           op.signature},
                    {"documentation",    op.summary},
                    {"insertText",       op.snippet},
                    {"insertTextFormat", 2},
                    {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Imported Op"}}},
                    {"data",             {{"oomTypeLabel", "Imported Op"}}},
                });
            }
            return make_resp(items);
        }

        // 3. Type annotation completion after `:` or `->`
        if (!before.empty() && (before.back() == ':' || (before.size() >= 2 && before.substr(before.size() - 2) == "->"))) {
            const char* kTypes[] = {
                "f32", "f16", "bf16", "i32", "i64", "q8_0", "q4_0", "q4_k", "q6_k",
                "Config", "Arch", "Append", "Ring", "Set",
                "TrainSpec", "DatasetSpec", "OptimizerSpec", "CheckpointSpec"
            };
            for (const char* t : kTypes) {
                items.push_back({
                    {"label",        t},
                    {"kind",         25}, // TypeParameter
                    {"detail",       "Type"},
                    {"labelDetails", {{"description", "Type"}}},
                    {"data",         {{"oomTypeLabel", "Type"}}},
                });
            }
            return make_resp(items);
        }

        // 4. General completion: keywords + built-in ops + train spec constructors + imported ops + symbols
        const char* kKeywords[] = {"import", "as", "mapping", "fn", "let", "mut", "for", "in", "if", "else", "return",
                                   "weight", "cache", "layer", "prefix", "optional", "fallback",
                                   "init", "frozen", "true", "false"};
        for (const char* kw : kKeywords) {
            items.push_back({
                {"label",        kw},
                {"kind",         14}, // Keyword
                {"detail",       "Keyword"},
                {"labelDetails", {{"description", "Keyword"}}},
                {"data",         {{"oomTypeLabel", "Keyword"}}},
            });
        }
        for (const auto& op : oom_train_builtin_docs()) {
            items.push_back({
                {"label",            op.name},
                {"kind",             3},
                {"detail",           op.signature},
                {"documentation",    op.summary},
                {"insertText",       op.snippet},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Train Spec"}}},
                {"data",             {{"oomTypeLabel", "Train Spec"}}},
            });
        }
        for (const auto& op : oom_builtin_op_docs()) {
            items.push_back({
                {"label",            op.name},
                {"kind",             3},
                {"detail",           op.signature},
                {"documentation",    op.summary},
                {"insertText",       op.snippet},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Operator"}}},
                {"data",             {{"oomTypeLabel", "Operator"}}},
            });
        }
        for (const auto& op : doc.tc.imported_op_docs) {
            items.push_back({
                {"label",            op.name},
                {"kind",             3},
                {"detail",           op.signature},
                {"documentation",    op.summary},
                {"insertText",       op.snippet},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Imported Op"}}},
                {"data",             {{"oomTypeLabel", "Imported Op"}}},
            });
        }
        std::unordered_map<std::string, bool> seen;
        for (const auto& sym : doc.tc.symbols) {
            if (seen.count(sym.name)) continue;
            seen[sym.name] = true;
            items.push_back(make_symbol_completion(sym));
        }
        return make_resp(items);
    }

    if (method == "textDocument/signatureHelp") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(nullptr);
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);
        if (line < 0 || static_cast<size_t>(line) >= it->second.lines.size()) return make_resp(nullptr);

        const std::string& ln = it->second.lines[static_cast<size_t>(line)];
        int pos = std::min(std::max(0, col), static_cast<int>(ln.size()));
        int depth = 0;
        int commas = 0;
        int open_paren = -1;
        for (int i = pos - 1; i >= 0; --i) {
            if (ln[static_cast<size_t>(i)] == ')') ++depth;
            else if (ln[static_cast<size_t>(i)] == '(') {
                if (depth == 0) { open_paren = i; break; }
                --depth;
            } else if (ln[static_cast<size_t>(i)] == ',' && depth == 0) {
                ++commas;
            }
        }
        if (open_paren <= 0) return make_resp(nullptr);

        int end_id = open_paren;
        while (end_id > 0 && std::isspace(static_cast<unsigned char>(ln[static_cast<size_t>(end_id - 1)]))) --end_id;
        int start_id = end_id;
        while (start_id > 0 && (std::isalnum(static_cast<unsigned char>(ln[static_cast<size_t>(start_id - 1)])) ||
                                ln[static_cast<size_t>(start_id - 1)] == '_')) {
            --start_id;
        }
        std::string callee = ln.substr(static_cast<size_t>(start_id), static_cast<size_t>(end_id - start_id));
        auto make_sig_resp = [&](const BuiltinOpDoc& doc) -> json {
            json p_arr = json::array();
            for (const auto& p : doc.params) {
                p_arr.push_back({{"label", p}});
            }
            return {
                {"signatures", {{
                    {"label",         doc.signature},
                    {"documentation", doc.summary},
                    {"parameters",    p_arr},
                }}},
                {"activeSignature", 0},
                {"activeParameter", std::min(commas, std::max(0, static_cast<int>(doc.params.size()) - 1))},
            };
        };
        if (callee == "init") {
            return make_resp({
                {"signatures", {{
                    {"label", "init(initializer: he_normal|he_uniform|xavier_uniform|xavier_normal|zeros|ones|normal|uniform)"},
                    {"documentation", "Specify weight tensor random/constant initializer for training from scratch."},
                    {"parameters", {{{"label", "initializer"}}}},
                }}},
                {"activeSignature", 0},
                {"activeParameter", 0},
            });
        }
        for (const auto& doc : oom_train_builtin_docs()) {
            if (doc.name == callee) return make_resp(make_sig_resp(doc));
        }
        for (const auto& doc : oom_builtin_op_docs()) {
            if (doc.name == callee) return make_resp(make_sig_resp(doc));
        }
        for (const auto& doc : it->second.tc.imported_op_docs) {
            if (doc.name == callee) return make_resp(make_sig_resp(doc));
        }
        return make_resp(nullptr);
    }

    if (method == "textDocument/definition") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(nullptr);
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);
        for (const auto& link : it->second.tc.import_links) {
            if (link.span.contains(line, col) && !link.target_path.empty()) {
                return make_resp({
                    {"uri",   file_path_to_uri(link.target_path)},
                    {"range", span_to_range({0, 0, 0, 0})},
                });
            }
        }
        auto sym_idx = find_symbol_at(it->second, line, col);
        if (!sym_idx.has_value()) return make_resp(nullptr);
        return make_resp({
            {"uri",   uri},
            {"range", span_to_range(it->second.tc.symbols[*sym_idx].def_span)},
        });
    }

    if (method == "textDocument/references") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(json::array());
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);
        auto sym_idx = find_symbol_at(it->second, line, col);
        if (!sym_idx.has_value()) return make_resp(json::array());

        bool inc_decl = true;
        if (params.contains("context")) inc_decl = params["context"].value("includeDeclaration", true);
        json locs = json::array();
        if (inc_decl) {
            locs.push_back({{"uri", uri}, {"range", span_to_range(it->second.tc.symbols[*sym_idx].def_span)}});
        }
        for (const auto& r : it->second.tc.references) {
            if (r.symbol_idx == *sym_idx) {
                locs.push_back({{"uri", uri}, {"range", span_to_range(r.span)}});
            }
        }
        return make_resp(locs);
    }

    if (method == "textDocument/documentSymbol") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(json::array());

        const auto& doc = it->second;
        json out = json::array();

        auto make_sym = [&](const SymbolInfo& s) {
            return json{
                {"name",           s.name},
                {"detail",         s.type.human_detail()},
                {"kind",           symbol_kind_to_lsp(s.kind)},
                {"range",          span_to_range(s.def_span)},
                {"selectionRange", span_to_range(s.def_span)},
            };
        };

        if (doc.mod.arch_fn.present) {
            json arch_children = json::array();
            for (const auto& s : doc.tc.symbols) {
                if (s.container == "arch") {
                    json js = make_sym(s);
                    if (s.kind == SymbolInfo::Kind::Layer) {
                        json lch = json::array();
                        for (const auto& ls : doc.tc.symbols) {
                            if (ls.container == s.name) lch.push_back(make_sym(ls));
                        }
                        js["children"] = lch;
                    }
                    arch_children.push_back(std::move(js));
                }
            }
            out.push_back({
                {"name",           "arch"},
                {"detail",         "fn arch(cfg: Config) -> Arch"},
                {"kind",           12},
                {"range",          span_to_range(doc.mod.arch_fn.span)},
                {"selectionRange", span_to_range(doc.mod.arch_fn.name_span)},
                {"children",       arch_children},
            });
        }

        if (doc.mod.forward_fn.present) {
            json fwd_children = json::array();
            for (const auto& s : doc.tc.symbols) {
                if (s.container == "forward") fwd_children.push_back(make_sym(s));
            }
            out.push_back({
                {"name",           "forward"},
                {"detail",         "fn forward(...)"},
                {"kind",           12},
                {"range",          span_to_range(doc.mod.forward_fn.span)},
                {"selectionRange", span_to_range(doc.mod.forward_fn.name_span)},
                {"children",       fwd_children},
            });
        }

        if (doc.mod.train_fn.present) {
            json train_children = json::array();
            for (const auto& s : doc.tc.symbols) {
                if (s.container == "train") train_children.push_back(make_sym(s));
            }
            out.push_back({
                {"name",           "train"},
                {"detail",         "fn train(a: Arch, cfg: Config) -> TrainSpec"},
                {"kind",           12},
                {"range",          span_to_range(doc.mod.train_fn.span)},
                {"selectionRange", span_to_range(doc.mod.train_fn.name_span)},
                {"children",       train_children},
            });
        }

        return make_resp(out);
    }

    if (method == "textDocument/codeAction") {
        const std::string uri = params.contains("textDocument") ? params["textDocument"].value("uri", "") : "";
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(json::array());
        const auto& doc = it->second;
        if (!doc.mod.has_use_directive) return make_resp(json::array());

        std::string base_dir;
        std::string path_str = uri_to_file_path(uri);
        if (!path_str.empty()) base_dir = std::filesystem::path(path_str).parent_path().string();

        std::string new_text, err;
        bool changed = false;
        auto reader = make_session_model_reader(base_dir);
        if (!expand_oom_use_directives(doc.text, new_text, &changed, &err, base_dir, reader) || !changed) {
            return make_resp(json::array());
        }

        const int last_line = std::max(0, static_cast<int>(doc.lines.size()) - 1);
        const int last_col  = doc.lines.empty() ? 0 : static_cast<int>(doc.lines.back().size());
        return make_resp(json::array({{
            {"title",       "Expand @use(...) into fn arch and remove @use"},
            {"kind",        "refactor.rewrite"},
            {"isPreferred", true},
            {"edit", {
                {"changes", {
                    {uri, json::array({{
                        {"range", {
                            {"start", {{"line", 0}, {"character", 0}}},
                            {"end",   {{"line", last_line}, {"character", last_col}}},
                        }},
                        {"newText", new_text},
                    }})}
                }}
            }},
        }}));
    }

    if (method == "oom/expandUse") {
        std::string uri;
        if (params.contains("textDocument") && params["textDocument"].is_object()) {
            uri = params["textDocument"].value("uri", "");
        } else if (params.contains("uri") && params["uri"].is_string()) {
            uri = params["uri"].get<std::string>();
        }

        std::string src;
        if (params.contains("text") && params["text"].is_string()) {
            src = params["text"].get<std::string>();
        } else if (auto it = docs_.find(uri); it != docs_.end()) {
            src = it->second.text;
        }

        std::string base_dir;
        std::string path_str = uri_to_file_path(uri);
        if (!path_str.empty()) base_dir = std::filesystem::path(path_str).parent_path().string();

        std::string new_text, err;
        bool changed = false;
        auto reader = make_session_model_reader(base_dir);
        const bool ok = expand_oom_use_directives(src, new_text, &changed, &err, base_dir, reader);
        return make_resp({
            {"ok",      ok},
            {"changed", changed},
            {"newText", ok ? new_text : src},
            {"error",   err},
        });
    }

    if (method == "textDocument/formatting") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(json::array());

        std::string formatted = format_oom_source(it->second.text);
        if (formatted == it->second.text) return make_resp(json::array());

        int last_line = static_cast<int>(it->second.lines.size());
        return make_resp(json::array({{
            {"range", {
                {"start", {{"line", 0}, {"character", 0}}},
                {"end",   {{"line", last_line}, {"character", 0}}},
            }},
            {"newText", formatted},
        }}));
    }

    if (has_id) {
        return make_resp(nullptr);
    }
    return std::nullopt;
}

} // namespace llmoo::oom
