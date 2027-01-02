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
    } else if (st->kind == Stmt::Kind::Block) {
        st->block_decl.name_span  = sp;
        st->block_decl.alias_span = sp;
        st->block_decl.span       = sp;
        remap_expr_spans(st->block_decl.prefix_expr, sp);
        for (auto& m : st->block_decl.mapping) {
            m.from_span = sp;
            m.to_span   = sp;
        }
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
        for (auto& b : st->layer_decl.blocks) {
            b.name_span  = sp;
            b.alias_span = sp;
            b.span       = sp;
            remap_expr_spans(b.prefix_expr, sp);
            for (auto& m : b.mapping) {
                m.from_span = sp;
                m.to_span   = sp;
            }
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
    enum class Kind : uint8_t { None, UseModel, ImportOom, ImportCpp };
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

    // Check `importcpp`
    if (before.size() >= 9 && before.compare(before.size() - 9, 9, "importcpp") == 0) {
        if (before.size() == 9 ||
            (!std::isalnum(static_cast<unsigned char>(before[before.size() - 10])) &&
             before[before.size() - 10] != '_')) {
            ctx.kind      = StringPathContext::Kind::ImportCpp;
            ctx.quote_col = open_q;
            ctx.typed     = prefix.substr(open_q + 1);
            return ctx;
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

struct BlockMappingKeyContext {
    bool        active    = false;
    std::string alias;
    size_t      quote_col = 0;
    std::string typed;
};

BlockMappingKeyContext detect_block_mapping_key_context(const std::vector<std::string>& lines,
                                                        int                             line,
                                                        int                             col) {
    BlockMappingKeyContext ctx;
    if (line < 0 || static_cast<size_t>(line) >= lines.size()) return ctx;
    const auto& cur_ln = lines[static_cast<size_t>(line)];
    const std::string prefix = cur_ln.substr(0, std::min(static_cast<size_t>(std::max(0, col)), cur_ln.size()));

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

    // Build flattened text from preceding lines up to `open_q`
    std::string flat;
    const int start_line = std::max(0, line - 40);
    for (int l = start_line; l < line; ++l) {
        flat += lines[static_cast<size_t>(l)];
        flat.push_back('\n');
    }
    flat += prefix.substr(0, open_q);

    // Trim trailing whitespace before opening quote -> must follow `{` or `,` (not `:`)
    size_t pos = flat.size();
    while (pos > 0 && std::isspace(static_cast<unsigned char>(flat[pos - 1]))) --pos;
    if (pos == 0 || (flat[pos - 1] != '{' && flat[pos - 1] != ',')) return ctx;

    // Walk backwards to find the enclosing `{`
    int brace_d = 0;
    bool in_q = false;
    size_t map_lbrace = std::string::npos;
    for (size_t i = pos; i > 0; --i) {
        char c = flat[i - 1];
        if (c == '"' && (i < 2 || flat[i - 2] != '\\')) {
            in_q = !in_q;
            continue;
        }
        if (in_q) continue;
        if (c == '}') {
            ++brace_d;
        } else if (c == '{') {
            if (brace_d == 0) {
                map_lbrace = i - 1;
                break;
            }
            --brace_d;
        }
    }
    if (map_lbrace == std::string::npos) return ctx;

    // Check keyword `mapping` immediately before `{`
    size_t j = map_lbrace;
    while (j > 0 && std::isspace(static_cast<unsigned char>(flat[j - 1]))) --j;
    if (j < 7 || flat.compare(j - 7, 7, "mapping") != 0) return ctx;
    if (j > 7 && (std::isalnum(static_cast<unsigned char>(flat[j - 8])) || flat[j - 8] == '_')) return ctx;

    // Find the start of the `block` statement before `mapping`
    size_t stmt_start = j - 7;
    while (stmt_start > 0 && flat[stmt_start - 1] != ';' && flat[stmt_start - 1] != '{' && flat[stmt_start - 1] != '}') {
        --stmt_start;
    }
    std::string header = flat.substr(stmt_start, (j - 7) - stmt_start);

    // Tokenize identifiers and `:` in `header` (expect `... block <name> [: <alias>] [("<pfx>")]`)
    // Skip balanced `(...)` and `"..."` literals so preceding incomplete lines or `("prefix")` don't confuse token indexing.
    std::vector<std::string> htoks;
    for (size_t i = 0; i < header.size();) {
        if (std::isspace(static_cast<unsigned char>(header[i]))) { ++i; continue; }
        if (header[i] == '"') {
            ++i;
            while (i < header.size()) {
                if (header[i] == '\\' && i + 1 < header.size()) { i += 2; continue; }
                if (header[i] == '"') { ++i; break; }
                ++i;
            }
            continue;
        }
        if (header[i] == '(') {
            int pd = 1;
            ++i;
            while (i < header.size() && pd > 0) {
                if (header[i] == '(') ++pd;
                else if (header[i] == ')') --pd;
                ++i;
            }
            continue;
        }
        if (header[i] == ':') { htoks.push_back(":"); ++i; continue; }
        if (std::isalpha(static_cast<unsigned char>(header[i])) || header[i] == '_') {
            size_t s = i;
            while (i < header.size() && (std::isalnum(static_cast<unsigned char>(header[i])) || header[i] == '_')) ++i;
            htoks.push_back(header.substr(s, i - s));
            continue;
        }
        ++i;
    }
    // Use the LAST `block` keyword so incomplete earlier `block` lines don't shadow the active one.
    size_t blk_idx = htoks.size();
    for (size_t i = htoks.size(); i > 0; --i) {
        if (htoks[i - 1] == "block") { blk_idx = i - 1; break; }
    }
    if (blk_idx < htoks.size() && blk_idx + 1 < htoks.size()) {
        if (blk_idx + 3 < htoks.size() && htoks[blk_idx + 2] == ":") {
            ctx.alias = htoks[blk_idx + 3];
        } else {
            ctx.alias = htoks[blk_idx + 1];
        }
        ctx.active    = true;
        ctx.quote_col = open_q;
        ctx.typed     = prefix.substr(open_q + 1);
    }
    return ctx;
}

bool detect_block_alias_context(const std::string& before) {
    size_t a = 0;
    while (a < before.size() && std::isspace(static_cast<unsigned char>(before[a]))) ++a;
    size_t b = before.size();
    while (b > a && std::isspace(static_cast<unsigned char>(before[b - 1]))) --b;
    const std::string s = before.substr(a, b - a);
    if (s == "block") return true;
    // `block <name>:`
    if (s.rfind("block", 0) == 0 && s.size() > 6 && std::isspace(static_cast<unsigned char>(s[5])) && s.back() == ':') {
        size_t i = 5;
        while (i < s.size() - 1 && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        size_t id_s = i;
        while (i < s.size() - 1 && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_')) ++i;
        while (i < s.size() - 1 && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i == s.size() - 1 && i > id_s) return true;
    }
    return false;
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

std::string resolve_import_target_uri(const std::string& doc_uri, const ImportLink& link) {
    if (link.target_path.empty()) return "";

    const bool doc_is_vfs      = (doc_uri.rfind("vfs://", 0) == 0);
    const bool doc_is_file     = (doc_uri.rfind("file://", 0) == 0);
    const bool doc_is_bare_abs = (!doc_is_vfs && !doc_is_file && !doc_uri.empty() && doc_uri.front() == '/');

    std::string doc_path = uri_to_file_path(doc_uri);
    if (doc_path.empty()) doc_path = doc_uri;
    const std::string ws_prefix =
        (doc_path.rfind("/workspace/", 0) == 0) ? "/workspace/" : "";

    auto format_virtual_rel = [&](std::string vrel) -> std::string {
        vrel = canonical_vkey(std::move(vrel));
        if (doc_is_vfs) {
            return "vfs:///" + vrel;
        }
        if (doc_is_file) {
            if (!ws_prefix.empty() && vrel.rfind("workspace/", 0) != 0) {
                return "file://" + ws_prefix + vrel;
            }
            return "file:///" + vrel;
        }
        if (doc_is_bare_abs) {
            if (!ws_prefix.empty() && vrel.rfind("workspace/", 0) != 0) {
                return ws_prefix + vrel;
            }
            return "/" + vrel;
        }
        return file_path_to_uri(vrel);
    };

    // 1. Virtual overlay target (`vfs:///...` or `vfs://...`)
    if (link.target_path.rfind("vfs://", 0) == 0) {
        std::string vrel = link.target_path.substr(6);
        return format_virtual_rel(std::move(vrel));
    }

    // 2. Embedded virtual registry target (`virtual://...`)
    if (link.target_path.rfind("virtual://", 0) == 0) {
        std::string vrel = canonical_vkey(link.target_path.substr(10));
        const std::string raw_norm = canonical_vkey(link.raw_import_path);
        if (raw_norm.rfind("arch/", 0) == 0 && vrel.rfind("arch/", 0) != 0) {
            vrel = "arch/" + vrel;
        }
        return format_virtual_rel(std::move(vrel));
    }

    // 3. Real filesystem target path
    if (doc_is_vfs) {
        std::string raw_rel = canonical_vkey(link.raw_import_path);
        if (!raw_rel.empty()) return "vfs:///" + raw_rel;
    }
    if (doc_is_file && !ws_prefix.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(doc_path, ec) && link.target_path.rfind("/workspace/", 0) != 0) {
            std::string raw_rel = canonical_vkey(link.raw_import_path);
            if (!raw_rel.empty()) return format_virtual_rel(std::move(raw_rel));
        }
    }
    if (doc_is_bare_abs) {
        std::error_code ec;
        if (!std::filesystem::exists(doc_path, ec)) {
            std::string raw_rel = canonical_vkey(link.raw_import_path);
            if (!raw_rel.empty()) return "/" + raw_rel;
        }
        return link.target_path;
    }
    return file_path_to_uri(link.target_path);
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
        case K::Block:    return 2;  // SymbolKind::Module
        case K::LoopVar:  return 13; // SymbolKind::Variable
        case K::Weights:  return 23; // SymbolKind::Struct
        case K::Module:   return 2;  // SymbolKind::Module
        case K::CppCodec: return 12; // SymbolKind::Function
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
        case K::Block:    return 9;  // Module
        case K::LoopVar:  return 6;  // Variable
        case K::Weights:  return 22; // Struct
        case K::Module:   return 9;  // Module
        case K::CppCodec: return 3;  // Function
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

enum class FmtTokKind : uint8_t {
    Ident,
    Number,
    String,
    LineComment,
    BlockComment,
    Op,
    Other,
};

struct FmtToken {
    FmtTokKind  kind = FmtTokKind::Other;
    std::string text;
};

struct ScannedLine {
    std::vector<FmtToken> tokens;
    bool                  starts_in_block_comment = false;
    bool                  ends_in_block_comment   = false;
};

std::string rtrim_spaces(const std::string& s) {
    size_t b = s.size();
    while (b > 0 && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(0, b);
}

ScannedLine scan_oom_fmt_line(const std::string& line, bool& in_block_comment) {
    ScannedLine sl;
    sl.starts_in_block_comment = in_block_comment;
    const size_t n = line.size();
    size_t i = 0;

    if (in_block_comment) {
        while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
        size_t close = line.find("*/", i);
        if (close == std::string::npos) {
            std::string body = rtrim_spaces(line.substr(i));
            if (!body.empty()) {
                sl.tokens.push_back({FmtTokKind::BlockComment, std::move(body)});
            }
            sl.ends_in_block_comment = true;
            return sl;
        }
        sl.tokens.push_back({FmtTokKind::BlockComment, line.substr(i, (close + 2) - i)});
        i = close + 2;
        in_block_comment = false;
    }

    while (i < n) {
        char c = line[i];
        if (c == ' ' || c == '\t') {
            ++i;
            continue;
        }
        // Line comment: // ...
        if (c == '/' && i + 1 < n && line[i + 1] == '/') {
            sl.tokens.push_back({FmtTokKind::LineComment, rtrim_spaces(line.substr(i))});
            break;
        }
        // Hash line comment or shebang: # ...
        if (c == '#') {
            sl.tokens.push_back({FmtTokKind::LineComment, rtrim_spaces(line.substr(i))});
            break;
        }
        // Block comment
        if (c == '/' && i + 1 < n && line[i + 1] == '*') {
            size_t close = line.find("*/", i + 2);
            if (close == std::string::npos) {
                sl.tokens.push_back({FmtTokKind::BlockComment, rtrim_spaces(line.substr(i))});
                in_block_comment = true;
                sl.ends_in_block_comment = true;
                break;
            }
            sl.tokens.push_back({FmtTokKind::BlockComment, line.substr(i, (close + 2) - i)});
            i = close + 2;
            continue;
        }
        // String literal (preserve raw escapes verbatim)
        if (c == '"') {
            size_t start = i++;
            while (i < n) {
                if (line[i] == '\\' && i + 1 < n) {
                    i += 2;
                    continue;
                }
                if (line[i] == '"') {
                    ++i;
                    break;
                }
                ++i;
            }
            sl.tokens.push_back({FmtTokKind::String, line.substr(start, i - start)});
            continue;
        }
        // Number literal (preserving 1e-5, 0.001, and NOT swallowing `..` in `0..a.n_layer`)
        if (std::isdigit(static_cast<unsigned char>(c))) {
            size_t start = i;
            while (i < n && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
            if (i < n && line[i] == '.' && (i + 1 < n && line[i + 1] != '.')) {
                ++i;
                while (i < n && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
            }
            if (i < n && (line[i] == 'e' || line[i] == 'E')) {
                size_t exp_pos = i + 1;
                if (exp_pos < n && (line[exp_pos] == '+' || line[exp_pos] == '-')) ++exp_pos;
                if (exp_pos < n && std::isdigit(static_cast<unsigned char>(line[exp_pos]))) {
                    i = exp_pos;
                    while (i < n && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
                }
            }
            sl.tokens.push_back({FmtTokKind::Number, line.substr(start, i - start)});
            continue;
        }
        // Identifier or keyword
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t start = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(line[i])) || line[i] == '_')) ++i;
            sl.tokens.push_back({FmtTokKind::Ident, line.substr(start, i - start)});
            continue;
        }
        // Two-character operators
        if (i + 1 < n) {
            char nxt = line[i + 1];
            if ((c == '>' && nxt == '>') || (c == '-' && nxt == '>') || (c == '.' && nxt == '.') ||
                (c == '=' && nxt == '=') || (c == '!' && nxt == '=') || (c == '<' && nxt == '=') ||
                (c == '>' && nxt == '=') || (c == '&' && nxt == '&') || (c == '|' && nxt == '|')) {
                sl.tokens.push_back({FmtTokKind::Op, line.substr(i, 2)});
                i += 2;
                continue;
            }
        }
        // Single-character operators/punctuation
        switch (c) {
            case '@': case '.': case ',': case ':': case ';': case '?':
            case '(': case ')': case '{': case '}': case '[': case ']':
            case '+': case '-': case '*': case '/': case '%': case '=':
            case '<': case '>': case '!':
                sl.tokens.push_back({FmtTokKind::Op, std::string(1, c)});
                ++i;
                continue;
            default:
                sl.tokens.push_back({FmtTokKind::Other, std::string(1, c)});
                ++i;
                continue;
        }
    }

    sl.ends_in_block_comment = in_block_comment;
    return sl;
}

bool is_comment_tok(const FmtToken& t) {
    return t.kind == FmtTokKind::LineComment || t.kind == FmtTokKind::BlockComment;
}

bool is_op(const FmtToken& t, const char* s) {
    return t.kind == FmtTokKind::Op && t.text == s;
}

bool is_ident(const FmtToken& t, const char* s) {
    return t.kind == FmtTokKind::Ident && t.text == s;
}

bool is_space_before_lparen_kw(const FmtToken& t) {
    if (t.kind != FmtTokKind::Ident) return false;
    return t.text == "let" || t.text == "return" || t.text == "if" || t.text == "else" ||
           t.text == "in" || t.text == "as" || t.text == "for";
}

bool is_space_before_lbracket_kw(const FmtToken& t) {
    if (t.kind != FmtTokKind::Ident) return false;
    return t.text == "let" || t.text == "return" || t.text == "if" || t.text == "else" ||
           t.text == "in";
}

bool is_unary_prev_token(const FmtToken& prev) {
    if (prev.kind == FmtTokKind::Ident) {
        return prev.text == "return" || prev.text == "if" || prev.text == "else" || prev.text == "in";
    }
    if (prev.kind != FmtTokKind::Op) return false;
    const std::string& s = prev.text;
    return s == "(" || s == "[" || s == "{" || s == "," || s == ";" || s == ":" || s == "?" ||
           s == "=" || s == "==" || s == "!=" || s == "<" || s == "<=" || s == ">" || s == ">=" ||
           s == "&&" || s == "||" || s == "+" || s == "-" || s == "*" || s == "/" || s == "%" ||
           s == ">>" || s == "->" || s == ".." || s == "!";
}

struct TokenRenderFlags {
    bool is_unary         = false;
    bool is_named_eq      = false;
    bool is_ternary_colon = false;
    bool is_generic_lt    = false;
    bool is_generic_gt    = false;
};

std::string render_token_slice(const std::vector<FmtToken>&         toks,
                               size_t                               begin_idx,
                               size_t                               end_idx,
                               const std::vector<TokenRenderFlags>& flags) {
    auto is_binary = [&](size_t idx) -> bool {
        const FmtToken& t = toks[idx];
        const auto& f = flags[idx];
        if (t.kind != FmtTokKind::Op) return false;
        const std::string& s = t.text;
        if (s == ">>" || s == "->" || s == "==" || s == "!=" || s == "<=" || s == ">=" ||
            s == "&&" || s == "||" || s == "*" || s == "/" || s == "%" || s == "?") {
            return true;
        }
        if (s == "+" || s == "-") return !f.is_unary;
        if (s == "=") return !f.is_named_eq;
        if (s == "<") return !f.is_generic_lt;
        if (s == ">") return !f.is_generic_gt;
        if (s == ":") return f.is_ternary_colon;
        return false;
    };

    auto needs_space = [&](size_t pi, size_t ci) -> bool {
        const FmtToken& prev = toks[pi];
        const FmtToken& cur  = toks[ci];
        const auto& pf = flags[pi];
        const auto& cf = flags[ci];

        // Comments
        if (is_comment_tok(cur)) {
            if (is_op(prev, "(") || is_op(prev, "[")) return false;
            return true;
        }
        if (is_comment_tok(prev)) {
            if (is_op(cur, ",") || is_op(cur, ";") || is_op(cur, ")") || is_op(cur, "]")) return false;
            return true;
        }

        // Tightly bound AFTER prev
        if (is_op(prev, "@") || is_op(prev, ".") || is_op(prev, "..") ||
            is_op(prev, "(") || is_op(prev, "[") || is_op(prev, "!")) {
            return false;
        }
        if (is_op(prev, "{")) {
            if (is_op(cur, "}") || cur.kind == FmtTokKind::String) return false;
            return true;
        }
        if (pf.is_unary && (is_op(prev, "+") || is_op(prev, "-"))) return false;
        if (pf.is_named_eq) return false;
        if (pf.is_generic_lt) return false;
        if (pf.is_generic_gt) {
            if (is_op(cur, "[") || is_op(cur, ",") || is_op(cur, ";") || is_op(cur, ")") || is_op(cur, "]")) {
                return false;
            }
            return true;
        }

        // Tightly bound BEFORE cur
        if (is_op(cur, ".") || is_op(cur, "..") || is_op(cur, ",") || is_op(cur, ";") ||
            is_op(cur, ")") || is_op(cur, "]")) {
            return false;
        }
        if (is_op(cur, "}")) {
            if (is_op(prev, "{") || prev.kind == FmtTokKind::String) return false;
            return true;
        }
        if (cf.is_named_eq) return false;
        if (is_op(cur, ":") && !cf.is_ternary_colon) return false;
        if (cf.is_generic_lt || cf.is_generic_gt) return false;

        if (is_op(cur, "(")) {
            if (prev.kind == FmtTokKind::Ident && !is_space_before_lparen_kw(prev)) return false;
            if (is_op(prev, "]") || is_op(prev, ")")) return false;
            return true;
        }
        if (is_op(cur, "[")) {
            if (prev.kind == FmtTokKind::Ident && !is_space_before_lbracket_kw(prev)) return false;
            if (is_op(prev, ")") || is_op(prev, "]") || pf.is_generic_gt) return false;
            return true;
        }

        // Spaces after punctuation / binary ops
        if (is_op(prev, ",") || is_op(prev, ";") || is_op(prev, ":")) return true;
        if (is_binary(pi)) return true;

        // Spaces before `{` / binary ops / unary prefix ops
        if (is_op(cur, "{")) return true;
        if (is_binary(ci)) return true;
        if (is_op(cur, "!") || (cf.is_unary && (is_op(cur, "+") || is_op(cur, "-")))) return true;

        // Word-like / closing delimiters followed by word-like / `@`
        const bool prev_atom = (prev.kind == FmtTokKind::Ident || prev.kind == FmtTokKind::Number ||
                                prev.kind == FmtTokKind::String || is_op(prev, ")") ||
                                is_op(prev, "]") || is_op(prev, "}"));
        const bool cur_atom  = (cur.kind == FmtTokKind::Ident || cur.kind == FmtTokKind::Number ||
                                cur.kind == FmtTokKind::String || is_op(cur, "@"));
        if (prev_atom && cur_atom) return true;

        return false;
    };

    std::string out;
    for (size_t i = begin_idx; i < end_idx; ++i) {
        if (i > begin_idx && needs_space(i - 1, i)) {
            out.push_back(' ');
        }
        out += toks[i].text;
    }
    return out;
}

std::vector<TokenRenderFlags> compute_line_token_flags(const std::vector<FmtToken>& toks,
                                                       int                          enter_paren_depth,
                                                       int&                         ternary_depth) {
    const size_t n = toks.size();
    std::vector<TokenRenderFlags> flags(n);

    // 1. Tag cache/layer generic angle brackets: Append<dtype>, Ring<dtype>, Set<dtype>, Layer<grp>
    for (size_t i = 0; i < n; ++i) {
        if (is_op(toks[i], "<") && i > 0 && toks[i - 1].kind == FmtTokKind::Ident &&
            (toks[i - 1].text == "Append" || toks[i - 1].text == "Ring" ||
             toks[i - 1].text == "Set" || toks[i - 1].text == "Layer")) {
            if (i + 2 < n && toks[i + 1].kind == FmtTokKind::Ident && is_op(toks[i + 2], ">")) {
                flags[i].is_generic_lt     = true;
                flags[i + 2].is_generic_gt = true;
            }
        }
    }

    // 2. Track paren depth, unary +/-, named-arg `=`, and ternary `:`
    int paren_d = enter_paren_depth;
    bool seen_code_on_line = false;
    int last_code_idx = -1;

    for (size_t i = 0; i < n; ++i) {
        const FmtToken& t = toks[i];
        if (is_comment_tok(t)) continue;

        if (is_op(t, "(")) {
            ++paren_d;
        } else if (is_op(t, ")")) {
            paren_d = std::max(0, paren_d - 1);
        } else if (is_op(t, "=")) {
            if (paren_d > 0) {
                flags[i].is_named_eq = true;
            }
        } else if (is_op(t, "+") || is_op(t, "-")) {
            if (last_code_idx < 0 || is_unary_prev_token(toks[static_cast<size_t>(last_code_idx)])) {
                flags[i].is_unary = true;
            }
        } else if (is_op(t, "?")) {
            ++ternary_depth;
        } else if (is_op(t, ":")) {
            if (!seen_code_on_line || ternary_depth > 0) {
                flags[i].is_ternary_colon = true;
                if (ternary_depth > 0) --ternary_depth;
            }
        } else if (is_op(t, ";") || is_op(t, "{") || is_op(t, "}")) {
            ternary_depth = 0;
        }

        seen_code_on_line = true;
        last_code_idx = static_cast<int>(i);
    }

    return flags;
}

int find_top_level_pipe_offset(const std::string& rendered) {
    int paren_d = 0;
    int bracket_d = 0;
    int brace_d = 0;
    const size_t n = rendered.size();
    for (size_t i = 0; i < n; ++i) {
        char c = rendered[i];
        if (c == '"') {
            ++i;
            while (i < n) {
                if (rendered[i] == '\\' && i + 1 < n) { i += 2; continue; }
                if (rendered[i] == '"') break;
                ++i;
            }
            continue;
        }
        if (c == '/' && i + 1 < n && rendered[i + 1] == '/') break;
        if (c == '#') break;
        if (c == '/' && i + 1 < n && rendered[i + 1] == '*') {
            size_t end = rendered.find("*/", i + 2);
            if (end == std::string::npos) break;
            i = end + 1;
            continue;
        }
        if (c == '(') ++paren_d;
        else if (c == ')') paren_d = std::max(0, paren_d - 1);
        else if (c == '[') ++bracket_d;
        else if (c == ']') bracket_d = std::max(0, bracket_d - 1);
        else if (c == '{') ++brace_d;
        else if (c == '}') brace_d = std::max(0, brace_d - 1);
        else if (c == '>' && i + 1 < n && rendered[i + 1] == '>' &&
                 paren_d == 0 && bracket_d == 0 && brace_d == 0) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

enum class FmtAlignKind : uint8_t {
    None,
    LetSimple,
    LetTyped,
    Weight,
    Cache,
    SimpleAssign,
    MappingEntry,
};

struct FmtLine {
    bool                          is_blank                = false;
    bool                          is_shebang              = false;
    bool                          is_comment_only         = false;
    bool                          starts_in_block_comment = false;
    bool                          ends_in_block_comment   = false;
    std::vector<FmtToken>         tokens;
    std::vector<TokenRenderFlags> flags;
    std::string                   rendered;

    int                           enter_brace_depth   = 0;
    int                           enter_paren_depth   = 0;
    int                           enter_bracket_depth = 0;
    int                           indent              = 0;

    // Alignment decomposition (populated in Pass 1b, applied in Pass 2)
    FmtAlignKind                  align_kind = FmtAlignKind::None;
    std::string                   align_p1;
    std::string                   align_p2;
    std::string                   align_p3;
    std::string                   align_p4;
};

int first_code_tok_idx(const std::vector<FmtToken>& toks) {
    for (size_t i = 0; i < toks.size(); ++i) {
        if (!is_comment_tok(toks[i])) return static_cast<int>(i);
    }
    return -1;
}

int last_code_tok_idx(const std::vector<FmtToken>& toks) {
    for (int i = static_cast<int>(toks.size()) - 1; i >= 0; --i) {
        if (!is_comment_tok(toks[static_cast<size_t>(i)])) return i;
    }
    return -1;
}

bool is_stmt_starter_token(const FmtToken& t) {
    if (is_op(t, "@") || is_op(t, "}")) return true;
    if (t.kind != FmtTokKind::Ident) return false;
    return t.text == "let" || t.text == "return" || t.text == "for" || t.text == "if" ||
           t.text == "weight" || t.text == "cache" || t.text == "layer" || t.text == "prefix" ||
           t.text == "block" || t.text == "fn" || t.text == "import";
}

void classify_line_for_alignment(FmtLine& fl) {
    fl.align_kind = FmtAlignKind::None;
    if (fl.is_blank || fl.is_comment_only || fl.starts_in_block_comment) return;
    if (fl.enter_brace_depth < 1 || fl.enter_paren_depth != 0 || fl.enter_bracket_depth != 0) return;

    const auto& toks = fl.tokens;
    const size_t n = toks.size();
    if (n < 3) return;
    if (is_comment_tok(toks[0])) return;

    // 1. `weight <ident>(<name_expr>): <dtype>[<dims...>][ <modifiers>];[ // comment]`
    if (is_ident(toks[0], "weight") && n >= 8 && toks[1].kind == FmtTokKind::Ident && is_op(toks[2], "(")) {
        int pd = 0;
        size_t rp = n;
        for (size_t i = 2; i < n; ++i) {
            if (is_op(toks[i], "(")) ++pd;
            else if (is_op(toks[i], ")")) {
                --pd;
                if (pd == 0) { rp = i; break; }
            }
        }
        if (rp + 3 < n && is_op(toks[rp + 1], ":") &&
            toks[rp + 2].kind == FmtTokKind::Ident && is_op(toks[rp + 3], "[")) {
            int bd = 0;
            size_t rb = n;
            for (size_t i = rp + 3; i < n; ++i) {
                if (is_op(toks[i], "[")) ++bd;
                else if (is_op(toks[i], "]")) {
                    --bd;
                    if (bd == 0) { rb = i; break; }
                }
            }
            if (rb < n) {
                size_t semi = n;
                int mp = 0;
                for (size_t i = rb + 1; i < n; ++i) {
                    if (is_comment_tok(toks[i])) break;
                    if (is_op(toks[i], "(")) ++mp;
                    else if (is_op(toks[i], ")")) mp = std::max(0, mp - 1);
                    else if (is_op(toks[i], ";") && mp == 0) { semi = i; break; }
                }
                if (semi < n) {
                    fl.align_p1 = render_token_slice(toks, 0, rp + 2, fl.flags);          // `weight name("..."):`
                    fl.align_p2 = render_token_slice(toks, rp + 2, rb + 1, fl.flags);     // `f32[...]`
                    fl.align_p3 = (rb + 1 < semi)
                                      ? render_token_slice(toks, rb + 1, semi, fl.flags)  // modifiers
                                      : "";
                    fl.align_p4 = render_token_slice(toks, semi, n, fl.flags);            // `;` + optional comment
                    fl.align_kind = FmtAlignKind::Weight;
                    return;
                }
            }
        }
    }

    // 2. `cache <ident>: <rest>`
    if (is_ident(toks[0], "cache") && n >= 4 && toks[1].kind == FmtTokKind::Ident && is_op(toks[2], ":")) {
        std::string hdr = render_token_slice(toks, 0, 3, fl.flags);
        if (hdr.size() <= 36) {
            fl.align_p1   = std::move(hdr);
            fl.align_p2   = render_token_slice(toks, 3, n, fl.flags);
            fl.align_kind = FmtAlignKind::Cache;
            return;
        }
    }

    // 3. `let [mut] <ident> = <rhs>` OR `let [mut] <ident>: <type> = <rhs>`
    if (is_ident(toks[0], "let")) {
        size_t idx = 1;
        if (idx < n && is_ident(toks[idx], "mut")) ++idx;
        if (idx + 2 < n && toks[idx].kind == FmtTokKind::Ident) {
            if (is_op(toks[idx + 1], "=")) {
                std::string lhs = render_token_slice(toks, 0, idx + 1, fl.flags);
                if (lhs.size() <= 32) {
                    fl.align_p1   = std::move(lhs);
                    fl.align_p2   = render_token_slice(toks, idx + 1, n, fl.flags);
                    fl.align_kind = FmtAlignKind::LetSimple;
                    return;
                }
            } else if (is_op(toks[idx + 1], ":") && !fl.flags[idx + 1].is_ternary_colon) {
                // Find top-level `=`
                int bd = 0, pd = 0;
                size_t eq_pos = n;
                for (size_t i = idx + 2; i < n; ++i) {
                    if (is_comment_tok(toks[i])) break;
                    if (is_op(toks[i], "[")) ++bd;
                    else if (is_op(toks[i], "]")) bd = std::max(0, bd - 1);
                    else if (is_op(toks[i], "(")) ++pd;
                    else if (is_op(toks[i], ")")) pd = std::max(0, pd - 1);
                    else if (is_op(toks[i], "=") && bd == 0 && pd == 0) { eq_pos = i; break; }
                }
                if (eq_pos < n && eq_pos > idx + 2) {
                    std::string p1 = render_token_slice(toks, 0, idx + 2, fl.flags);      // `let mut x:`
                    std::string p2 = render_token_slice(toks, idx + 2, eq_pos, fl.flags); // `f32[...]`
                    if (p1.size() <= 32 && p2.size() <= 36) {
                        fl.align_p1   = std::move(p1);
                        fl.align_p2   = std::move(p2);
                        fl.align_p3   = render_token_slice(toks, eq_pos, n, fl.flags);    // `= ...`
                        fl.align_kind = FmtAlignKind::LetTyped;
                        return;
                    }
                }
            }
        }
    }

    // 4. `<ident> = <rhs>` (simple assignment statement)
    if (toks[0].kind == FmtTokKind::Ident && !is_stmt_starter_token(toks[0]) &&
        is_op(toks[1], "=") && !fl.flags[1].is_named_eq) {
        if (toks[0].text.size() <= 24) {
            fl.align_p1   = toks[0].text;
            fl.align_p2   = render_token_slice(toks, 1, n, fl.flags);
            fl.align_kind = FmtAlignKind::SimpleAssign;
            return;
        }
    }

    // 5. `"source.weight": "target.weight",` inside multi-line `block ... mapping { ... };`
    if (fl.enter_brace_depth >= 2 && toks[0].kind == FmtTokKind::String &&
        is_op(toks[1], ":") && toks[2].kind == FmtTokKind::String) {
        std::string key_hdr = render_token_slice(toks, 0, 2, fl.flags);
        if (key_hdr.size() <= 48) {
            fl.align_p1   = std::move(key_hdr);
            fl.align_p2   = render_token_slice(toks, 2, n, fl.flags);
            fl.align_kind = FmtAlignKind::MappingEntry;
            return;
        }
    }
}

void apply_alignment_blocks(std::vector<FmtLine>& lines) {
    const size_t n = lines.size();
    size_t i = 0;
    while (i < n) {
        const FmtAlignKind kind = lines[i].align_kind;
        if (kind == FmtAlignKind::None) {
            ++i;
            continue;
        }
        const int bdepth = lines[i].enter_brace_depth;
        size_t j = i + 1;
        while (j < n && lines[j].align_kind == kind && lines[j].enter_brace_depth == bdepth) {
            ++j;
        }

        if (j - i >= 2) {
            if (kind == FmtAlignKind::LetSimple || kind == FmtAlignKind::SimpleAssign ||
                kind == FmtAlignKind::Cache || kind == FmtAlignKind::MappingEntry) {
                size_t max_p1 = 0;
                for (size_t k = i; k < j; ++k) max_p1 = std::max(max_p1, lines[k].align_p1.size());
                for (size_t k = i; k < j; ++k) {
                    size_t pad = (max_p1 >= lines[k].align_p1.size()) ? (max_p1 - lines[k].align_p1.size() + 1) : 1;
                    if (pad > 29) pad = 1;
                    lines[k].rendered = lines[k].align_p1 + std::string(pad, ' ') + lines[k].align_p2;
                }
            } else if (kind == FmtAlignKind::LetTyped) {
                size_t max_p1 = 0, max_p2 = 0;
                for (size_t k = i; k < j; ++k) {
                    max_p1 = std::max(max_p1, lines[k].align_p1.size());
                    max_p2 = std::max(max_p2, lines[k].align_p2.size());
                }
                for (size_t k = i; k < j; ++k) {
                    size_t pad1 = max_p1 - lines[k].align_p1.size() + 1;
                    size_t pad2 = max_p2 - lines[k].align_p2.size() + 1;
                    lines[k].rendered = lines[k].align_p1 + std::string(pad1, ' ') +
                                        lines[k].align_p2 + std::string(pad2, ' ') +
                                        lines[k].align_p3;
                }
            } else if (kind == FmtAlignKind::Weight) {
                constexpr size_t kMaxWeightHeader = 72;
                constexpr size_t kMaxWeightType   = 40;
                size_t max_hdr = 0;
                size_t max_mod_type = 0;
                for (size_t k = i; k < j; ++k) {
                    if (lines[k].align_p1.size() <= kMaxWeightHeader) {
                        max_hdr = std::max(max_hdr, lines[k].align_p1.size());
                    }
                    if (!lines[k].align_p3.empty() && lines[k].align_p2.size() <= kMaxWeightType) {
                        max_mod_type = std::max(max_mod_type, lines[k].align_p2.size());
                    }
                }
                for (size_t k = i; k < j; ++k) {
                    const size_t pad1 = (lines[k].align_p1.size() <= max_hdr)
                                            ? (max_hdr - lines[k].align_p1.size() + 1)
                                            : 1;
                    if (lines[k].align_p3.empty()) {
                        lines[k].rendered = lines[k].align_p1 + std::string(pad1, ' ') +
                                            lines[k].align_p2 + lines[k].align_p4;
                    } else {
                        const size_t pad2 = (lines[k].align_p2.size() <= max_mod_type)
                                                ? (max_mod_type - lines[k].align_p2.size() + 1)
                                                : 1;
                        lines[k].rendered = lines[k].align_p1 + std::string(pad1, ' ') +
                                            lines[k].align_p2 + std::string(pad2, ' ') +
                                            lines[k].align_p3 + lines[k].align_p4;
                    }
                }
            }
        }
        i = j;
    }
}

std::string format_oom_source(const std::string& src) {
    auto raw_lines = split_lines(src);

    // ------------------------------------------------------------------------
    // Pass 1: Lossless lexical scan, blank-line / top-level section spacing,
    //         and normalized intra-line token spacing
    // ------------------------------------------------------------------------
    std::vector<ScannedLine> scanned;
    scanned.reserve(raw_lines.size());
    bool in_block_comment = false;
    for (const auto& ln : raw_lines) {
        scanned.push_back(scan_oom_fmt_line(ln, in_block_comment));
    }

    // Find first and last non-blank lines
    size_t first_nonblank = scanned.size();
    size_t last_nonblank  = 0;
    for (size_t i = 0; i < scanned.size(); ++i) {
        if (!scanned[i].tokens.empty()) {
            if (first_nonblank == scanned.size()) first_nonblank = i;
            last_nonblank = i;
        }
    }
    if (first_nonblank == scanned.size()) return "";

    enum class TopKind : uint8_t { None, Shebang, Comment, ArchAttr, ConfigAttr, UseAttr, OptimizeAttr, Import, FnEnd };

    std::vector<FmtLine> lines;
    lines.reserve(last_nonblank - first_nonblank + 16);

    int brace_d   = 0;
    int paren_d   = 0;
    int bracket_d = 0;
    int ternary_d = 0;
    TopKind prev_top_kind = TopKind::None;
    bool in_multiline_import = false;
    bool prev_ended_with_lbrace = false;
    bool prev_was_blank = false;

    for (size_t idx = first_nonblank; idx <= last_nonblank; ++idx) {
        const auto& sl = scanned[idx];
        if (sl.tokens.empty()) {
            if (!prev_was_blank && !prev_ended_with_lbrace) {
                FmtLine bl;
                bl.is_blank = true;
                lines.push_back(std::move(bl));
                prev_was_blank = true;
            }
            continue;
        }

        const int first_code = first_code_tok_idx(sl.tokens);
        const int last_code  = last_code_tok_idx(sl.tokens);
        const bool comment_only = (first_code < 0);
        const bool is_line0_shebang =
            lines.empty() && comment_only && !sl.starts_in_block_comment &&
            sl.tokens.size() == 1 && sl.tokens[0].kind == FmtTokKind::LineComment &&
            sl.tokens[0].text.rfind("#!", 0) == 0;

        // Strip blank line immediately before a closing `}`
        if (!comment_only && is_op(sl.tokens[static_cast<size_t>(first_code)], "}")) {
            if (!lines.empty() && lines.back().is_blank) {
                lines.pop_back();
            }
        }

        // Enforce clean top-level section spacing:
        // - Line-1 `#!` shebang stays pinned at line 0 col 0 followed by 1 blank line
        // - `@arch(...)` / `@config(...)` stay grouped cleanly in the module header, with 1 blank line before `import`, `@use`, `@optimize`, `fn`, or comments
        // - `@use(...)` sits on the line DIRECTLY above `fn arch(...)` (0 blank lines between them)
        // - `@optimize(...)` sits on the line DIRECTLY above its `fn ...` (0 blank lines between them)
        if (brace_d == 0 && paren_d == 0 && bracket_d == 0 && !sl.starts_in_block_comment) {
            bool need_blank = false;
            const size_t fc_u = comment_only ? 0 : static_cast<size_t>(first_code);
            const bool is_attr = (!comment_only && is_op(sl.tokens[fc_u], "@"));
            const bool is_config_attr = (is_attr && fc_u + 1 < sl.tokens.size() && is_ident(sl.tokens[fc_u + 1], "config"));
            const bool is_use_attr = (is_attr && fc_u + 1 < sl.tokens.size() && is_ident(sl.tokens[fc_u + 1], "use"));
            const bool is_opt_attr = (is_attr && fc_u + 1 < sl.tokens.size() && is_ident(sl.tokens[fc_u + 1], "optimize"));
            const bool is_import = (!comment_only && is_ident(sl.tokens[fc_u], "import"));
            const bool is_fn     = (!comment_only && is_ident(sl.tokens[fc_u], "fn"));
            const bool is_fn_arch = (is_fn && fc_u + 1 < sl.tokens.size() && is_ident(sl.tokens[fc_u + 1], "arch"));

            if (prev_top_kind == TopKind::UseAttr && is_fn_arch) {
                // Keep @use("...") directly above `fn arch(cfg: Config) -> Arch {` with zero blank lines
                while (!lines.empty() && lines.back().is_blank) {
                    lines.pop_back();
                }
            } else if (prev_top_kind == TopKind::OptimizeAttr && is_fn) {
                // Keep @optimize(...) directly above its schedule function with zero blank lines
                while (!lines.empty() && lines.back().is_blank) {
                    lines.pop_back();
                }
            } else if (prev_top_kind == TopKind::Shebang) {
                need_blank = true;
            } else if (prev_top_kind == TopKind::FnEnd) {
                need_blank = true;
            } else if (prev_top_kind == TopKind::ArchAttr || prev_top_kind == TopKind::ConfigAttr) {
                if (is_import || is_fn || is_use_attr || is_opt_attr || comment_only) need_blank = true;
            } else if (prev_top_kind == TopKind::UseAttr || prev_top_kind == TopKind::OptimizeAttr) {
                if (is_fn || is_import || is_attr) need_blank = true;
            } else if (prev_top_kind == TopKind::Import) {
                if (is_fn || is_attr) need_blank = true;
            }
            (void)is_config_attr;

            if (need_blank && !lines.empty() && !lines.back().is_blank) {
                FmtLine bl;
                bl.is_blank = true;
                lines.push_back(std::move(bl));
            }
        }

        FmtLine fl;
        fl.is_blank                = false;
        fl.is_shebang              = is_line0_shebang;
        fl.is_comment_only         = comment_only;
        fl.starts_in_block_comment = sl.starts_in_block_comment;
        fl.ends_in_block_comment   = sl.ends_in_block_comment;
        fl.tokens                  = sl.tokens;
        fl.enter_brace_depth       = brace_d;
        fl.enter_paren_depth       = paren_d;
        fl.enter_bracket_depth     = bracket_d;

        if (comment_only) {
            // Preserve comment token(s) verbatim with single space if multiple block comments
            for (size_t k = 0; k < fl.tokens.size(); ++k) {
                if (k > 0) fl.rendered.push_back(' ');
                fl.rendered += fl.tokens[k].text;
            }
        } else {
            fl.flags    = compute_line_token_flags(fl.tokens, paren_d, ternary_d);
            fl.rendered = render_token_slice(fl.tokens, 0, fl.tokens.size(), fl.flags);
        }

        // Track entering top-level `import ... mapping {`, `@arch`, `@config`, `@use`, `@optimize`, `fn`
        const size_t fc_u = comment_only ? 0 : static_cast<size_t>(first_code);
        const bool starts_top_import = (brace_d == 0 && paren_d == 0 && bracket_d == 0 && !comment_only &&
                                        is_ident(fl.tokens[fc_u], "import"));
        const bool starts_top_attr   = (brace_d == 0 && paren_d == 0 && bracket_d == 0 && !comment_only &&
                                        is_op(fl.tokens[fc_u], "@"));
        const bool starts_top_config = (starts_top_attr && fc_u + 1 < fl.tokens.size() &&
                                        is_ident(fl.tokens[fc_u + 1], "config"));
        const bool starts_top_use    = (starts_top_attr && fc_u + 1 < fl.tokens.size() &&
                                        is_ident(fl.tokens[fc_u + 1], "use"));
        const bool starts_top_opt    = (starts_top_attr && fc_u + 1 < fl.tokens.size() &&
                                        is_ident(fl.tokens[fc_u + 1], "optimize"));
        const bool starts_top_fn     = (brace_d == 0 && paren_d == 0 && bracket_d == 0 && !comment_only &&
                                        is_ident(fl.tokens[fc_u], "fn"));

        // Update brace / paren / bracket nesting across the line
        for (const auto& t : fl.tokens) {
            if (is_comment_tok(t)) continue;
            if (is_op(t, "{"))      ++brace_d;
            else if (is_op(t, "}")) brace_d = std::max(0, brace_d - 1);
            else if (is_op(t, "(")) ++paren_d;
            else if (is_op(t, ")")) paren_d = std::max(0, paren_d - 1);
            else if (is_op(t, "[")) ++bracket_d;
            else if (is_op(t, "]")) bracket_d = std::max(0, bracket_d - 1);
        }

        if (starts_top_import && brace_d > 0) {
            in_multiline_import = true;
        }

        // Update top-level section state when back at depth 0
        if (brace_d == 0 && paren_d == 0 && bracket_d == 0) {
            if (is_line0_shebang) {
                prev_top_kind = TopKind::Shebang;
            } else if (in_multiline_import) {
                prev_top_kind = TopKind::Import;
                in_multiline_import = false;
            } else if (starts_top_config) {
                prev_top_kind = TopKind::ConfigAttr;
            } else if (starts_top_use) {
                prev_top_kind = TopKind::UseAttr;
            } else if (starts_top_opt) {
                prev_top_kind = TopKind::OptimizeAttr;
            } else if (starts_top_attr) {
                prev_top_kind = TopKind::ArchAttr;
            } else if (starts_top_import) {
                prev_top_kind = TopKind::Import;
            } else if (starts_top_fn) {
                // Single-line `fn arch(cfg: Config) -> Arch {}`
                prev_top_kind = TopKind::FnEnd;
            } else if (!comment_only && is_op(fl.tokens[static_cast<size_t>(last_code)], "}")) {
                prev_top_kind = TopKind::FnEnd;
            } else if (comment_only && fl.enter_brace_depth == 0) {
                prev_top_kind = TopKind::Comment;
            }
        }

        prev_ended_with_lbrace = (!comment_only && is_op(fl.tokens[static_cast<size_t>(last_code)], "{"));
        prev_was_blank         = false;

        classify_line_for_alignment(fl);
        lines.push_back(std::move(fl));
    }

    // ------------------------------------------------------------------------
    // Pass 2: Column alignment for contiguous declaration blocks
    // ------------------------------------------------------------------------
    apply_alignment_blocks(lines);

    // ------------------------------------------------------------------------
    // Pass 3: Final structural indentation (`{}`, `()`, `[]`, `>>`, `?`/`:`)
    // ------------------------------------------------------------------------
    struct DelimFrame {
        char   kind            = '{';
        int    base_indent     = 0;
        int    inner_indent    = 4;
        int    stmt_header_idx = -1;
        size_t open_line_idx   = 0;
    };

    std::vector<DelimFrame> stack;
    int top_stmt_header_idx  = -1;
    int block_comment_indent = 0;

    auto current_inner_indent = [&]() -> int {
        return stack.empty() ? 0 : stack.back().inner_indent;
    };
    auto current_stmt_header = [&]() -> int& {
        return stack.empty() ? top_stmt_header_idx : stack.back().stmt_header_idx;
    };
    auto matching_open = [](char close_ch) -> char {
        if (close_ch == '}') return '{';
        if (close_ch == ')') return '(';
        return '[';
    };
    auto pop_matching = [&](char close_ch, int& out_base_indent) -> bool {
        const char want = matching_open(close_ch);
        for (int k = static_cast<int>(stack.size()) - 1; k >= 0; --k) {
            if (stack[static_cast<size_t>(k)].kind == want) {
                out_base_indent = stack[static_cast<size_t>(k)].base_indent;
                stack.resize(static_cast<size_t>(k));
                return true;
            }
        }
        return false;
    };

    for (size_t i = 0; i < lines.size(); ++i) {
        FmtLine& fl = lines[i];
        if (fl.is_blank) continue;

        // Pin line-1 `#!` shebang strictly at line 0 col 0
        if (fl.is_shebang) {
            fl.indent = 0;
            continue;
        }

        // Continuation line inside a multi-line `/* ... */` block comment
        if (fl.starts_in_block_comment && fl.is_comment_only) {
            fl.indent = (!fl.rendered.empty() && fl.rendered[0] == '*')
                            ? (block_comment_indent + 1)
                            : block_comment_indent;
            continue;
        }

        if (fl.is_comment_only) {
            fl.indent = current_inner_indent();
            if (fl.ends_in_block_comment) {
                block_comment_indent = fl.indent;
            }
            continue;
        }

        const int first_code = first_code_tok_idx(fl.tokens);
        const int last_code  = last_code_tok_idx(fl.tokens);
        const size_t fc      = static_cast<size_t>(first_code);

        // Step 3a: Pop any leading closing delimiters (`}`, `)`, `]`) to determine outdented column
        size_t scan_pos = fc;
        int popped_base = -1;
        while (scan_pos < fl.tokens.size()) {
            const auto& t = fl.tokens[scan_pos];
            if (is_comment_tok(t)) break;
            if (is_op(t, "}") || is_op(t, ")") || is_op(t, "]")) {
                int base = 0;
                if (pop_matching(t.text[0], base)) {
                    popped_base = base;
                }
                ++scan_pos;
            } else {
                break;
            }
        }

        int cur_indent = (popped_base >= 0) ? popped_base : current_inner_indent();

        // Step 3b: Handle continuation lines (`>>`, `?`, `:`, leading binary ops) when not a leading closer
        const bool starts_pipe    = (popped_base < 0 && is_op(fl.tokens[fc], ">>"));
        const bool starts_ternary = (popped_base < 0 && (is_op(fl.tokens[fc], "?") || is_op(fl.tokens[fc], ":")));
        const bool starts_bincont = (popped_base < 0 && (is_op(fl.tokens[fc], "&&") || is_op(fl.tokens[fc], "||")));

        if (starts_pipe) {
            const int hdr_idx = current_stmt_header();
            if (hdr_idx >= 0) {
                const FmtLine& hdr = lines[static_cast<size_t>(hdr_idx)];
                const int pipe_off = find_top_level_pipe_offset(hdr.rendered);
                if (pipe_off >= 0 && hdr.indent + pipe_off <= 36) {
                    cur_indent = hdr.indent + pipe_off;
                } else {
                    cur_indent = hdr.indent + 4;
                }
            } else {
                cur_indent = current_inner_indent() + 4;
            }
        } else if (starts_ternary || starts_bincont) {
            const bool inside_paren_or_bracket = (!stack.empty() && stack.back().kind != '{');
            if (inside_paren_or_bracket && starts_bincont) {
                cur_indent = current_inner_indent();
            } else {
                const int hdr_idx = current_stmt_header();
                cur_indent = (hdr_idx >= 0) ? (lines[static_cast<size_t>(hdr_idx)].indent + 4)
                                            : (current_inner_indent() + 4);
            }
        } else if (popped_base < 0) {
            // Non-continuation line at current block level: start a new statement header if needed
            if (current_stmt_header() < 0 || is_stmt_starter_token(fl.tokens[fc])) {
                current_stmt_header() = static_cast<int>(i);
            }
        }

        fl.indent = cur_indent;
        if (fl.ends_in_block_comment) {
            block_comment_indent = fl.indent;
        }

        // Step 3c: Process remaining delimiters on this line
        int line_block_base = cur_indent;
        for (size_t k = scan_pos; k < fl.tokens.size(); ++k) {
            const auto& t = fl.tokens[k];
            if (is_comment_tok(t)) continue;
            if (is_op(t, "{") || is_op(t, "(") || is_op(t, "[")) {
                const bool same_line_parent = (!stack.empty() && stack.back().open_line_idx == i);
                const int  opener_base      = is_op(t, "{") ? line_block_base : cur_indent;
                const int  next_inner       = same_line_parent ? (stack.back().inner_indent + 4) : (opener_base + 4);
                stack.push_back({t.text[0], opener_base, next_inner, -1, i});
            } else if (is_op(t, "}") || is_op(t, ")") || is_op(t, "]")) {
                int closed_base = 0;
                if (pop_matching(t.text[0], closed_base)) {
                    line_block_base = std::min(line_block_base, closed_base);
                }
            }
        }

        // Reset statement header if statement clearly ended on this line
        const auto& last_tok = fl.tokens[static_cast<size_t>(last_code)];
        if (is_op(last_tok, ";") || is_op(last_tok, "{") || is_op(last_tok, "}")) {
            current_stmt_header() = -1;
        }
    }

    // ------------------------------------------------------------------------
    // Emit final formatted text (single trailing newline)
    // ------------------------------------------------------------------------
    std::ostringstream out;
    for (const auto& fl : lines) {
        if (fl.is_blank) {
            out << '\n';
        } else {
            for (int s = 0; s < fl.indent; ++s) out << ' ';
            out << fl.rendered << '\n';
        }
    }
    return out.str();
}

const char* use_sync_status_str(OomUseSyncStatus s) noexcept {
    switch (s) {
        case OomUseSyncStatus::NoUse:            return "no_use";
        case OomUseSyncStatus::InvalidPlacement: return "invalid_placement";
        case OomUseSyncStatus::MissingTarget:    return "missing_target";
        case OomUseSyncStatus::InspectError:     return "inspect_error";
        case OomUseSyncStatus::InSync:           return "in_sync";
        case OomUseSyncStatus::Inserted:         return "inserted";
        case OomUseSyncStatus::Conflict:         return "conflict";
        case OomUseSyncStatus::Applied:          return "applied";
    }
    return "no_use";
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

json arch_highlights_to_json_array(const std::vector<ArchHighlightSymbol>& syms) {
    json arr = json::array();
    for (const auto& s : syms) {
        json ranges = json::array();
        for (const auto& sp : s.ranges) ranges.push_back(span_to_range(sp));
        json trig = json::array();
        for (const auto& sp : s.trigger_ranges) trig.push_back(span_to_range(sp));
        arr.push_back({
            {"id",            s.id},
            {"name",          s.name},
            {"kind",          s.kind},
            {"darkBg",        s.dark_bg},
            {"brightBg",      s.bright_bg},
            {"brightBorder",  s.bright_border},
            {"brightFg",      s.bright_fg},
            {"relatedIds",    s.related_ids},
            {"ranges",        std::move(ranges)},
            {"triggerRanges", std::move(trig)},
        });
    }
    return arr;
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
        if (dp.empty() && !doc_uri.empty()) dp = doc_uri;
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

    // Persistent `@use("...")` live sync check:
    // - MissingTarget -> ignored cleanly when `fn arch` exists (`E057` only if `fn arch` is also missing)
    // - Inserted (`fn arch` absent/empty) -> virtually splice synthesized `fn arch` for live completions/hover/typecheck
    // - InSync -> 0 diagnostics
    // - Conflict -> emit diagnostic error `E056` + offer CodeAction to apply latest `@use` (keeping `@use`)
    // - InspectError -> emit `E020`
    // - InvalidPlacement -> `parse_oom` already emitted `E055`
    bool synthesized_live_use = false;
    std::string use_hover_md;
    std::optional<Diagnostic> use_error_diag;

    if (st.mod.has_use_directive && st.mod.use_valid_placement) {
        auto reader = make_session_model_reader(base_dir);
        OomUseSyncResult sync = sync_oom_use_directive(text, /*apply_conflict=*/false, base_dir, reader);
        const std::string use_code = st.mod.use_from_forward
                                         ? "@use(forward)"
                                         : ("@use(\"" + st.mod.use_model_path + "\")");

        if (sync.status == OomUseSyncStatus::Inserted) {
            const bool       orig_arch_present   = st.mod.arch_fn.present;
            const SourceSpan orig_arch_span      = st.mod.arch_fn.span;
            const SourceSpan orig_arch_name_span = st.mod.arch_fn.name_span;

            OomModule synth_mod;
            std::vector<Diagnostic> synth_diags;
            if (parse_oom(sync.synthesized_arch, synth_mod, synth_diags) && synth_mod.arch_fn.present) {
                remap_arch_fn_spans(synth_mod.arch_fn, st.mod.use_attr_span);
                st.mod.arch_fn           = std::move(synth_mod.arch_fn);
                st.mod.arch_fn.span      = orig_arch_present ? orig_arch_span : st.mod.use_attr_span;
                st.mod.arch_fn.name_span = orig_arch_present ? orig_arch_name_span : st.mod.use_attr_span;
                synthesized_live_use     = true;

                use_hover_md = "```oom\n" + use_code + "\n```\n" +
                               (st.mod.use_from_forward
                                    ? "**Reverse-Inferred from `fn forward`** — `fn arch` will be synthesized directly below `@use(forward)` (keeping `@use(forward)`)."
                                    : "**Model Header Inspected** — `fn arch` will be synthesized directly below `@use` (keeping `@use`).");
            }
        } else if (sync.status == OomUseSyncStatus::InSync) {
            use_hover_md = "```oom\n" + use_code + "\n```\n" +
                           (st.mod.use_from_forward
                                ? "**In Sync** — `fn arch` matches reverse-inferred declarations from `fn forward`."
                                : ("**In Sync** — `fn arch` matches `" + use_code + "`."));
        } else if (sync.status == OomUseSyncStatus::Conflict) {
            use_hover_md = "```oom\n" + use_code + "\n```\n" +
                           (st.mod.use_from_forward
                                ? "**Conflict (`E056`)** — `fn arch` structurally differs from `fn forward`.\n\n"
                                : "**Conflict (`E056`)** — `fn arch` differs from `@use` model header.\n\n") +
                           "Use Code Action (`Apply latest @use(...) to fn arch (keep @use)`) or pass `--apply-use`.";
            use_error_diag = Diagnostic{
                Diagnostic::Severity::Error,
                st.mod.arch_fn.present ? st.mod.arch_fn.name_span : st.mod.use_attr_span,
                "'fn arch' conflicts with " + use_code + ":\n" + sync.unified_diff,
                "E056",
                "fn arch differs from @use target",
                "apply latest @use via Code Action / :OomSyncUse or pass '--apply-use' to ignore this conflict and apply latest @use"
            };
        } else if (sync.status == OomUseSyncStatus::MissingTarget) {
            if (!st.mod.arch_fn.present) {
                use_error_diag = Diagnostic{
                    Diagnostic::Severity::Error,
                    st.mod.use_path_span,
                    use_code + " target does not exist and 'fn arch' is missing",
                    "E057",
                    "missing @use target and missing fn arch",
                    "provide a valid model path for @use(...) or define 'fn arch(cfg: Config) -> Arch { ... }'"
                };
            } else {
                use_hover_md = "```oom\n" + use_code + "\n```\n"
                               "Model target not present locally — ignored cleanly (using existing `fn arch`).";
            }
        } else if (sync.status == OomUseSyncStatus::InspectError) {
            use_error_diag = Diagnostic{
                Diagnostic::Severity::Error,
                st.mod.use_path_span,
                st.mod.use_from_forward
                    ? ("Cannot reverse-infer fn arch for @use(forward): " +
                       (sync.error_message.empty() ? "missing fn forward" : sync.error_message))
                    : ("Cannot inspect model header for " + use_code + ": " +
                       (sync.error_message.empty() ? "corrupted or unrecognized model format" : sync.error_message)),
                "E020",
                st.mod.use_from_forward ? "cannot reverse-infer fn arch" : "model file could not be inspected",
                st.mod.use_from_forward
                    ? "define `fn forward(a: Arch, ...) -> ... { ... }` below `@use(forward)`"
                    : "check that the target is a valid .gguf, .safetensors, .bin, or .llmoo model file"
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
        for (auto& ah : st.tc.arch_highlights) {
            ah.ranges.erase(
                std::remove_if(ah.ranges.begin(), ah.ranges.end(),
                               [&](const SourceSpan& sp) { return spans_equal(sp, st.mod.use_attr_span); }),
                ah.ranges.end());
            ah.trigger_ranges.erase(
                std::remove_if(ah.trigger_ranges.begin(), ah.trigger_ranges.end(),
                               [&](const SourceSpan& sp) { return spans_equal(sp, st.mod.use_attr_span); }),
                ah.trigger_ranges.end());
        }
    }
    if (!use_hover_md.empty()) {
        st.tc.hovers.push_back({st.mod.use_attr_span, use_hover_md});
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
    out.arch_highlights       = st.tc.arch_highlights;

    docs_[uri] = std::move(st);
    return out;
}

LspAnalysisResult OomLspSession::analyze_document(const std::string& uri, const std::string& source) {
    return analyze_internal(uri, source);
}

std::optional<size_t> OomLspSession::find_symbol_at(const DocState& doc, int line, int col) const {
    std::optional<size_t> best_ref;
    int best_ref_sz = 1000000000;
    for (const auto& r : doc.tc.references) {
        if (r.span.contains(line, col)) {
            int sz = span_size(r.span);
            if (sz < best_ref_sz) {
                best_ref_sz = sz;
                best_ref    = r.symbol_idx;
            }
        }
    }
    if (best_ref.has_value()) return best_ref;

    std::optional<size_t> best_def;
    int best_def_sz = 1000000000;
    for (size_t i = 0; i < doc.tc.symbols.size(); ++i) {
        if (doc.tc.symbols[i].def_span.contains(line, col)) {
            int sz = span_size(doc.tc.symbols[i].def_span);
            if (sz < best_def_sz) {
                best_def_sz = sz;
                best_def    = i;
            }
        }
    }
    return best_def;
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

        // 0a. Path completion inside `@use("...")`, `import "..."`, or `importcpp "..."`
        const StringPathContext path_ctx = detect_string_path_context(prefix);
        if (path_ctx.kind == StringPathContext::Kind::ImportCpp) {
            const int edit_start_col = static_cast<int>(path_ctx.quote_col + 1);
            static const std::vector<std::pair<std::string, std::string>> kBuiltinCodecs = {
                {"tokenizer",   "Built-in C++ Tokenizer (HF tokenizer.json / vocab+merges / GGUF / embedded U8)"},
                {"video_muxer", "Built-in C++ Video/Audio MP4 Muxer (RGB F32 + optional PCM -> MP4 bytes)"},
                {"image_codec", "Built-in C++ PNG Image Encoder/Decoder"},
                {"audio_codec", "Built-in C++ WAV PCM16 & Log-Mel Audio Codec"},
            };
            for (const auto& [cid, desc] : kBuiltinCodecs) {
                if (starts_with_icase(cid, path_ctx.typed)) {
                    items.push_back({
                        {"label",      cid},
                        {"kind",       9}, // Module
                        {"detail",     desc},
                        {"insertText", cid},
                        {"textEdit", {
                            {"range", {
                                {"start", {{"line", line}, {"character", edit_start_col}}},
                                {"end",   {{"line", line}, {"character", col}}},
                            }},
                            {"newText", cid},
                        }},
                        {"labelDetails", {{"description", "C++ Codec"}}},
                    });
                }
            }
            return make_resp(items);
        }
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
                    for (const auto& arch_dir : get_llmoo_arch_dirs()) {
                        const fs::path adir(arch_dir);
                        add_search_dir(adir / exp_dir);
                        if (norm_dir.rfind("arch/", 0) == 0) {
                            add_search_dir(adir / norm_dir.substr(5));
                        } else if (!exp_dir.empty()) {
                            add_search_dir(adir / "arch" / exp_dir);
                        }
                    }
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

        // 0a2. Source weight/cache key completion inside `block ... mapping { "`
        const BlockMappingKeyContext map_ctx = detect_block_mapping_key_context(doc.lines, line, col);
        if (map_ctx.active) {
            auto kit = doc.tc.imported_block_keys.find(map_ctx.alias);
            if (kit != doc.tc.imported_block_keys.end()) {
                const int edit_start_col = static_cast<int>(map_ctx.quote_col + 1);
                for (const auto& kw : kit->second) {
                    if (!starts_with_icase(kw.key, map_ctx.typed)) continue;
                    const std::string tlabel = kw.is_cache ? "Block Cache Key" : "Block Weight Key";
                    items.push_back({
                        {"label",      kw.key},
                        {"kind",       kw.is_cache ? 22 : 5}, // Struct or Field
                        {"detail",     kw.shape_str + " (" + kw.name + ")"},
                        {"filterText", kw.key},
                        {"insertText", kw.key},
                        {"textEdit", {
                            {"range", {
                                {"start", {{"line", line}, {"character", edit_start_col}}},
                                {"end",   {{"line", line}, {"character", col}}},
                            }},
                            {"newText", kw.key},
                        }},
                        {"labelDetails", {
                            {"detail",      " " + kw.shape_str},
                            {"description", tlabel},
                        }},
                        {"data", {{"oomTypeLabel", tlabel}}},
                    });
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

        // 0b2. `@use(forward)` and `@config(llm_end_flag, ...)` completion right inside `(`
        if (!before.empty() && before.back() == '(') {
            size_t j = before.size() - 1;
            while (j > 0 && std::isspace(static_cast<unsigned char>(before[j - 1]))) --j;
            if (j >= 3 && before.compare(j - 3, 3, "use") == 0) {
                size_t k = j - 3;
                while (k > 0 && std::isspace(static_cast<unsigned char>(before[k - 1]))) --k;
                if (k > 0 && before[k - 1] == '@') {
                    items.push_back({
                        {"label",         "forward"},
                        {"kind",          14}, // CompletionItemKind::Keyword
                        {"detail",        "@use(forward)"},
                        {"documentation", "Reverse-infer fn arch declarations from fn forward"},
                        {"insertText",    "forward"},
                        {"labelDetails",  {{"detail", " (infer fn arch from fn forward)"}, {"description", "Use Source"}}},
                        {"data",          {{"oomTypeLabel", "Use Source"}}},
                    });
                    return make_resp(items);
                }
            }
            if (j >= 6 && before.compare(j - 6, 6, "config") == 0) {
                size_t k = j - 6;
                while (k > 0 && std::isspace(static_cast<unsigned char>(before[k - 1]))) --k;
                if (k > 0 && before[k - 1] == '@') {
                    items.push_back({
                        {"label",            "llm_end_flag"},
                        {"kind",             14}, // CompletionItemKind::Keyword
                        {"detail",           "@config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")"},
                        {"documentation",    "Declare default LLM stop tokens / text end sequences. Single-token vocab matches are promoted to eos_ids; multi-token text sequences are enforced as default stop_sequences."},
                        {"insertText",       "llm_end_flag, \"${1:<end_of_turn>}\""},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", ", \"<end_of_turn>\", ..."}, {"description", "Config Key"}}},
                        {"data",             {{"oomTypeLabel", "Config Key"}}},
                    });
                    items.push_back({
                        {"label",            "encoder_plugin"},
                        {"kind",             14},
                        {"detail",           "@config(encoder_plugin, \"plugin_id_or_path\")"},
                        {"documentation",    "Bind a static or dynamic (.so/.dylib) encoder codec plugin to this architecture."},
                        {"insertText",       "encoder_plugin, \"${1:builtin_ltx_t5_encoder}\""},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", ", \"...\""}, {"description", "Config Key"}}},
                        {"data",             {{"oomTypeLabel", "Config Key"}}},
                    });
                    items.push_back({
                        {"label",            "decoder_plugin"},
                        {"kind",             14},
                        {"detail",           "@config(decoder_plugin, \"plugin_id_or_path\")"},
                        {"documentation",    "Bind a static or dynamic (.so/.dylib) decoder codec plugin to this architecture."},
                        {"insertText",       "decoder_plugin, \"${1:builtin_ltx_vae_decoder}\""},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", ", \"...\""}, {"description", "Config Key"}}},
                        {"data",             {{"oomTypeLabel", "Config Key"}}},
                    });
                    return make_resp(items);
                }
            }
        }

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
                {"label",            "config"},
                {"kind",             14}, // Keyword
                {"detail",           "@config(llm_end_flag, \"<end_of_turn>\", ...)"},
                {"documentation",    "Configure model-level metadata such as LLM end/stop flags (`llm_end_flag`). Single-token flags are promoted to `eos_ids`; multi-token flags are enforced as default `stop_sequences`."},
                {"insertText",       "config(llm_end_flag, \"${1:<end_of_turn>}\")"},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", "(llm_end_flag, \"...\")"}, {"description", "Attribute"}}},
                {"data",             {{"oomTypeLabel", "Attribute"}}},
            });
            items.push_back({
                {"label",            "use"},
                {"kind",             14}, // Keyword
                {"detail",           "@use(\"path/to/model.gguf\") | @use(forward)"},
                {"documentation",    "Bind a model file header (.gguf/.safetensors/.bin/.llmoo) or `forward` directly above fn arch to auto-synthesize and keep fn arch in sync."},
                {"insertText",       "use(\"${1:models/}\")"},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", "(\"model_path\" | forward)"}, {"description", "Attribute"}}},
                {"data",             {{"oomTypeLabel", "Attribute"}}},
            });
            items.push_back({
                {"label",            "optimize"},
                {"kind",             14}, // Keyword
                {"detail",           "@optimize(target_fn)"},
                {"documentation",    "Attach an optimization schedule function (`ComputeSchedule` or `ServingSchedule` for `forward`, or `MoeSchedule` for custom MoE sub-functions)."},
                {"insertText",       "optimize(${1:forward})"},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", "(target_fn)"}, {"description", "Attribute"}}},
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
                struct CfgMethodSpec {
                    const char* name;
                    const char* sig;
                    const char* snippet;
                };
                const std::vector<CfgMethodSpec> kCfgMethods = {
                    {"int",      "int(\"key\", default) -> int",       "int(\"${1:key}\", ${2:0})"},
                    {"float",    "float(\"key\", default) -> float",   "float(\"${1:key}\", ${2:0.0})"},
                    {"bool",     "bool(\"key\", default) -> bool",     "bool(\"${1:key}\", ${2:false})"},
                    {"str",      "str(\"key\", default) -> string",    "str(\"${1:key}\", \"${2:}\")"},
                    {"int_list", "int_list(\"key\") -> int[]",         "int_list(\"${1:key}\")"},
                    {"str_list", "str_list(\"key\") -> string[]",      "str_list(\"${1:key}\")"},
                    {"has",      "has(\"key\") -> bool",               "has(\"${1:key}\")"},
                };
                for (const auto& cm : kCfgMethods) {
                    items.push_back({
                        {"label",            cm.name},
                        {"kind",             2}, // CompletionItemKind::Method
                        {"detail",           cm.sig},
                        {"insertText",       cm.snippet},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", std::string(" ") + cm.sig}, {"description", "Config Method"}}},
                        {"data",             {{"oomTypeLabel", "Config Method"}}},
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
            for (const auto& hfn : doc.mod.helper_fns) {
                for (const auto& hp : hfn.params) {
                    if (hp.kind == HelperParam::Kind::Arch && hp.name == obj) is_arch = true;
                }
            }
            for (const auto& ofn : doc.mod.optimize_fns) {
                for (const auto& op : ofn.params) {
                    if (op.kind == OptimizeParam::Kind::Arch && op.name == obj) is_arch = true;
                }
            }
            if (is_arch) {
                for (const auto& [name, sym] : doc.tc.arch_members) {
                    items.push_back(make_symbol_completion(sym));
                }
                return make_resp(items);
            }

            // Check MoeSchedule / ComputeSchedule / ServingSchedule parameter & variable completions
            bool is_moe_sched = false;
            bool is_cmp_sched = false;
            bool is_srv_sched = false;
            for (const auto& ofn : doc.mod.optimize_fns) {
                if (line >= ofn.span.line && line <= ofn.span.end_line) {
                    for (const auto& op : ofn.params) {
                        if (op.name == obj) {
                            if (op.kind == OptimizeParam::Kind::MoeSchedule)     is_moe_sched = true;
                            if (op.kind == OptimizeParam::Kind::ComputeSchedule) is_cmp_sched = true;
                            if (op.kind == OptimizeParam::Kind::ServingSchedule) is_srv_sched = true;
                        }
                    }
                }
            }
            if (!is_moe_sched && !is_cmp_sched && !is_srv_sched) {
                for (const auto& sym : doc.tc.symbols) {
                    if (sym.name == obj) {
                        if (sym.type.kind == OomType::Kind::MoeSchedule)     is_moe_sched = true;
                        if (sym.type.kind == OomType::Kind::ComputeSchedule) is_cmp_sched = true;
                        if (sym.type.kind == OomType::Kind::ServingSchedule) is_srv_sched = true;
                    }
                }
            }
            if (is_moe_sched) {
                for (const auto& sm : oom_moe_schedule_method_docs()) {
                    items.push_back({
                        {"label",            sm.name},
                        {"kind",             2}, // CompletionItemKind::Method
                        {"detail",           sm.signature},
                        {"documentation",    sm.summary},
                        {"insertText",       sm.snippet},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", " " + sm.signature}, {"description", "MoeSchedule Method"}}},
                        {"data",             {{"oomTypeLabel", "MoeSchedule Method"}}},
                    });
                }
                return make_resp(items);
            }
            if (is_cmp_sched) {
                for (const auto& sm : oom_compute_schedule_method_docs()) {
                    items.push_back({
                        {"label",            sm.name},
                        {"kind",             2}, // CompletionItemKind::Method
                        {"detail",           sm.signature},
                        {"documentation",    sm.summary},
                        {"insertText",       sm.snippet},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", " " + sm.signature}, {"description", "ComputeSchedule Method"}}},
                        {"data",             {{"oomTypeLabel", "ComputeSchedule Method"}}},
                    });
                }
                return make_resp(items);
            }
            if (is_srv_sched) {
                for (const auto& sm : oom_serving_schedule_method_docs()) {
                    items.push_back({
                        {"label",            sm.name},
                        {"kind",             2}, // CompletionItemKind::Method
                        {"detail",           sm.signature},
                        {"documentation",    sm.summary},
                        {"insertText",       sm.snippet},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", " " + sm.signature}, {"description", "ServingSchedule Method"}}},
                        {"data",             {{"oomTypeLabel", "ServingSchedule Method"}}},
                    });
                }
                for (const auto& sm : oom_compute_schedule_method_docs()) {
                    items.push_back({
                        {"label",            sm.name},
                        {"kind",             2}, // CompletionItemKind::Method
                        {"detail",           sm.signature},
                        {"documentation",    sm.summary},
                        {"insertText",       sm.snippet},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", " " + sm.signature}, {"description", "ComputeSchedule Method"}}},
                        {"data",             {{"oomTypeLabel", "ComputeSchedule Method"}}},
                    });
                }
                return make_resp(items);
            }

            for (const auto& sym : doc.tc.symbols) {
                if (sym.name == obj && sym.type.kind == OomType::Kind::LayerRef) {
                    if (sym.type.ref_name.empty()) {
                        for (const auto& [lname, members] : doc.tc.layer_members) {
                            for (const auto& m : members) items.push_back(make_symbol_completion(m));
                        }
                        return make_resp(items);
                    }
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
                    op.name == "max" || op.name == "min") continue;
                if (op.name == "sqrt") {
                    items.push_back({
                        {"label",            "sqrt"},
                        {"kind",             3}, // Function
                        {"detail",           "T[..S] >> sqrt() -> T[..S]"},
                        {"documentation",    "Elementwise square root: sqrt(x)."},
                        {"insertText",       "sqrt()"},
                        {"insertTextFormat", 2},
                        {"labelDetails",     {{"detail", " T[..S] >> sqrt() -> T[..S]"}, {"description", "Operator"}}},
                        {"data",             {{"oomTypeLabel", "Operator"}}},
                    });
                    continue;
                }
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
            for (const auto& op : doc.tc.arch_block_docs) {
                items.push_back({
                    {"label",            op.name},
                    {"kind",             3},
                    {"detail",           op.signature},
                    {"documentation",    op.summary},
                    {"insertText",       op.snippet},
                    {"insertTextFormat", 2},
                    {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Arch Block"}}},
                    {"data",             {{"oomTypeLabel", "Arch Block"}}},
                });
            }
            for (const auto& op : doc.tc.helper_fn_docs) {
                items.push_back({
                    {"label",            op.name},
                    {"kind",             3},
                    {"detail",           op.signature},
                    {"documentation",    op.summary},
                    {"insertText",       op.snippet},
                    {"insertTextFormat", 2},
                    {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Helper Fn"}}},
                    {"data",             {{"oomTypeLabel", "Helper Fn"}}},
                });
            }
            for (const auto& op : doc.tc.pipeline_module_docs) {
                items.push_back({
                    {"label",            op.name},
                    {"kind",             9},
                    {"detail",           op.signature},
                    {"documentation",    op.summary},
                    {"insertText",       op.snippet},
                    {"insertTextFormat", 2},
                    {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Sub-OOM Module"}}},
                    {"data",             {{"oomTypeLabel", "Sub-OOM Module"}}},
                });
            }
            for (const auto& op : doc.tc.cpp_codec_docs) {
                items.push_back({
                    {"label",            op.name},
                    {"kind",             3},
                    {"detail",           op.signature},
                    {"documentation",    op.summary},
                    {"insertText",       op.snippet},
                    {"insertTextFormat", 2},
                    {"labelDetails",     {{"detail", " " + op.signature}, {"description", "C++ Codec"}}},
                    {"data",             {{"oomTypeLabel", "C++ Codec"}}},
                });
            }
            return make_resp(items);
        }

        // 2b. Imported alias completion after `block ` or `block <name>: `
        if (detect_block_alias_context(before)) {
            std::unordered_set<std::string> seen_aliases;
            for (const auto& imp : doc.mod.imports) {
                if (imp.alias.empty() || !seen_aliases.insert(imp.alias).second) continue;
                std::string sig = "from \"" + imp.path + "\"";
                std::string doc_txt = "Imported block module \"" + imp.path + "\"";
                for (const auto& od : doc.tc.imported_op_docs) {
                    if (od.name == imp.alias) {
                        sig     = od.signature;
                        doc_txt = od.summary;
                        break;
                    }
                }
                items.push_back({
                    {"label",         imp.alias},
                    {"kind",          9}, // CompletionItemKind::Module
                    {"detail",        sig},
                    {"documentation", doc_txt},
                    {"labelDetails", {
                        {"detail",      " from \"" + imp.path + "\""},
                        {"description", "Imported Block"},
                    }},
                    {"data", {{"oomTypeLabel", "Imported Block"}}},
                });
            }
            return make_resp(items);
        }

        // 3. Type annotation completion after `:` or `->`
        if (!before.empty() && (before.back() == ':' || (before.size() >= 2 && before.substr(before.size() - 2) == "->"))) {
            const char* kTypes[] = {
                "f32", "f16", "bf16", "i32", "i64", "q8_0", "q4_0", "q4_k", "q6_k",
                "Config", "Arch", "Layer", "Append", "Ring", "Set",
                "TrainSpec", "DatasetSpec", "OptimizerSpec", "CheckpointSpec",
                "MoeSchedule", "ComputeSchedule", "ServingSchedule"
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

        // 4. General completion: keywords + attributes + built-in ops + train spec constructors + imported ops + symbols
        const char* kKeywords[] = {"import", "as", "mapping", "fn", "let", "mut", "for", "in", "if", "else", "return",
                                   "weight", "cache", "layer", "prefix", "block", "optional", "fallback",
                                   "init", "frozen", "true", "false"};
        for (const char* kw : kKeywords) {
            if (std::string(kw) == "init") {
                items.push_back({
                    {"label",            "init"},
                    {"kind",             14}, // Keyword
                    {"detail",           "init(initializer)"},
                    {"documentation",    "Weight tensor initializer modifier (he_normal, xavier_uniform, zeros, ones, etc.)."},
                    {"insertText",       "init(${1:he_normal})"},
                    {"insertTextFormat", 2},
                    {"labelDetails",     {{"detail", "(initializer)"}, {"description", "Keyword"}}},
                    {"data",             {{"oomTypeLabel", "Keyword"}}},
                });
            } else if (std::string(kw) == "fallback") {
                items.push_back({
                    {"label",            "fallback"},
                    {"kind",             14}, // Keyword
                    {"detail",           "fallback(weight)"},
                    {"documentation",    "Fallback weight identifier to tie/reuse if this tensor is absent from the checkpoint."},
                    {"insertText",       "fallback(${1:token_embd})"},
                    {"insertTextFormat", 2},
                    {"labelDetails",     {{"detail", "(weight)"}, {"description", "Keyword"}}},
                    {"data",             {{"oomTypeLabel", "Keyword"}}},
                });
            } else {
                items.push_back({
                    {"label",        kw},
                    {"kind",         14}, // Keyword
                    {"detail",       "Keyword"},
                    {"labelDetails", {{"description", "Keyword"}}},
                    {"data",         {{"oomTypeLabel", "Keyword"}}},
                });
            }
        }
        items.push_back({
            {"label",            "@arch"},
            {"kind",             14}, // Keyword
            {"detail",           "@arch(\"name\")"},
            {"documentation",    "Declare architecture registration name(s) for this .oom module."},
            {"insertText",       "@arch(\"${1:custom_model}\")"},
            {"insertTextFormat", 2},
            {"labelDetails",     {{"detail", "(\"name\")"}, {"description", "Attribute"}}},
            {"data",             {{"oomTypeLabel", "Attribute"}}},
        });
        items.push_back({
            {"label",            "@config"},
            {"kind",             14}, // Keyword
            {"detail",           "@config(llm_end_flag, \"<end_of_turn>\", ...)"},
            {"documentation",    "Configure model-level metadata such as LLM end/stop flags (`llm_end_flag`). Single-token flags are promoted to `eos_ids`; multi-token flags are enforced as default `stop_sequences`."},
            {"insertText",       "@config(llm_end_flag, \"${1:<end_of_turn>}\")"},
            {"insertTextFormat", 2},
            {"labelDetails",     {{"detail", "(llm_end_flag, \"...\")"}, {"description", "Attribute"}}},
            {"data",             {{"oomTypeLabel", "Attribute"}}},
        });
        items.push_back({
            {"label",            "@use"},
            {"kind",             14}, // Keyword
            {"detail",           "@use(\"path/to/model.gguf\")"},
            {"documentation",    "Bind a model file header (.gguf/.safetensors/.bin/.llmoo) directly above fn arch to auto-synthesize and keep fn arch in sync."},
            {"insertText",       "@use(\"${1:models/}\")"},
            {"insertTextFormat", 2},
            {"labelDetails",     {{"detail", "(\"model_path\")"}, {"description", "Attribute"}}},
            {"data",             {{"oomTypeLabel", "Attribute"}}},
        });
        items.push_back({
            {"label",            "@optimize"},
            {"kind",             14}, // Keyword
            {"detail",           "@optimize(target_fn)"},
            {"documentation",    "Attach an optimization schedule function (`ComputeSchedule` or `ServingSchedule` for `forward`, or `MoeSchedule` for custom MoE sub-functions)."},
            {"insertText",       "@optimize(${1:forward})"},
            {"insertTextFormat", 2},
            {"labelDetails",     {{"detail", "(target_fn)"}, {"description", "Attribute"}}},
            {"data",             {{"oomTypeLabel", "Attribute"}}},
        });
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
        for (const auto& op : doc.tc.arch_block_docs) {
            items.push_back({
                {"label",            op.name},
                {"kind",             3},
                {"detail",           op.signature},
                {"documentation",    op.summary},
                {"insertText",       op.snippet},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Arch Block"}}},
                {"data",             {{"oomTypeLabel", "Arch Block"}}},
            });
        }
        for (const auto& op : doc.tc.helper_fn_docs) {
            items.push_back({
                {"label",            op.name},
                {"kind",             3},
                {"detail",           op.signature},
                {"documentation",    op.summary},
                {"insertText",       op.snippet},
                {"insertTextFormat", 2},
                {"labelDetails",     {{"detail", " " + op.signature}, {"description", "Helper Fn"}}},
                {"data",             {{"oomTypeLabel", "Helper Fn"}}},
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
        for (const auto& doc : it->second.tc.arch_block_docs) {
            if (doc.name == callee) return make_resp(make_sig_resp(doc));
        }
        for (const auto& doc : it->second.tc.helper_fn_docs) {
            if (doc.name == callee) return make_resp(make_sig_resp(doc));
        }
        for (const auto& doc : oom_moe_schedule_method_docs()) {
            if (doc.name == callee) return make_resp(make_sig_resp(doc));
        }
        for (const auto& doc : oom_compute_schedule_method_docs()) {
            if (doc.name == callee) return make_resp(make_sig_resp(doc));
        }
        for (const auto& doc : oom_serving_schedule_method_docs()) {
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

        const ImportLink* best_link = nullptr;
        int best_link_sz = 1000000000;
        for (const auto& link : it->second.tc.import_links) {
            if (link.span.contains(line, col) && !link.target_path.empty()) {
                int sz = span_size(link.span);
                if (sz < best_link_sz) {
                    best_link_sz = sz;
                    best_link    = &link;
                }
            }
        }
        if (best_link) {
            return make_resp({
                {"uri",   resolve_import_target_uri(uri, *best_link)},
                {"range", span_to_range(best_link->target_span)},
            });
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

        for (const auto& hfn : doc.mod.helper_fns) {
            json hchildren = json::array();
            for (const auto& s : doc.tc.symbols) {
                if (s.container == hfn.name) hchildren.push_back(make_sym(s));
            }
            out.push_back({
                {"name",           hfn.name},
                {"detail",         "fn " + hfn.name + "(...)"},
                {"kind",           12},
                {"range",          span_to_range(hfn.span)},
                {"selectionRange", span_to_range(hfn.name_span)},
                {"children",       hchildren},
            });
        }

        for (const auto& ofn : doc.mod.optimize_fns) {
            json ochildren = json::array();
            for (const auto& s : doc.tc.symbols) {
                if (s.container == ofn.name) ochildren.push_back(make_sym(s));
            }
            out.push_back({
                {"name",           ofn.name},
                {"detail",         "@optimize(" + ofn.target_fn + ")"},
                {"kind",           12},
                {"range",          span_to_range(ofn.span)},
                {"selectionRange", span_to_range(ofn.name_span)},
                {"children",       ochildren},
            });
        }

        return make_resp(out);
    }

    if (method == "textDocument/codeAction") {
        const std::string uri = params.contains("textDocument") ? params["textDocument"].value("uri", "") : "";
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(json::array());
        const auto& doc = it->second;
        if (!doc.mod.has_use_directive || !doc.mod.use_valid_placement) return make_resp(json::array());

        std::string base_dir;
        std::string path_str = uri_to_file_path(uri);
        if (!path_str.empty()) base_dir = std::filesystem::path(path_str).parent_path().string();

        auto reader = make_session_model_reader(base_dir);
        OomUseSyncResult sync = sync_oom_use_directive(doc.text, /*apply_conflict=*/false, base_dir, reader);
        if (sync.status != OomUseSyncStatus::Conflict && sync.status != OomUseSyncStatus::Inserted) {
            return make_resp(json::array());
        }

        const std::string title = (sync.status == OomUseSyncStatus::Conflict)
                                      ? "Apply latest @use(...) to fn arch (keep @use)"
                                      : "Insert synthesized fn arch below @use(...) (keep @use)";
        const std::string kind  = (sync.status == OomUseSyncStatus::Conflict)
                                      ? "quickfix"
                                      : "refactor.rewrite";

        const int last_line = std::max(0, static_cast<int>(doc.lines.size()) - 1);
        const int last_col  = doc.lines.empty() ? 0 : static_cast<int>(doc.lines.back().size());
        return make_resp(json::array({{
            {"title",       title},
            {"kind",        kind},
            {"isPreferred", true},
            {"edit", {
                {"changes", {
                    {uri, json::array({{
                        {"range", {
                            {"start", {{"line", 0}, {"character", 0}}},
                            {"end",   {{"line", last_line}, {"character", last_col}}},
                        }},
                        {"newText", sync.new_source},
                    }})}
                }}
            }},
        }}));
    }

    if (method == "oom/archHighlights") {
        std::string uri;
        if (params.contains("textDocument") && params["textDocument"].is_object()) {
            uri = params["textDocument"].value("uri", "");
        } else if (params.contains("uri") && params["uri"].is_string()) {
            uri = params["uri"].get<std::string>();
        }

        if (params.contains("text") && params["text"].is_string()) {
            const std::string src = params["text"].get<std::string>();
            auto it = docs_.find(uri);
            if (it != docs_.end() && it->second.text == src) {
                return make_resp({{"symbols", arch_highlights_to_json_array(it->second.tc.arch_highlights)}});
            }
            LspAnalysisResult res = analyze_internal(uri, src);
            return make_resp({{"symbols", arch_highlights_to_json_array(res.arch_highlights)}});
        }

        auto it = docs_.find(uri);
        if (it == docs_.end()) {
            return make_resp({{"symbols", json::array()}});
        }
        return make_resp({{"symbols", arch_highlights_to_json_array(it->second.tc.arch_highlights)}});
    }

    if (method == "oom/syncUse" || method == "oom/expandUse") {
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

        bool apply_conflict = (method == "oom/expandUse");
        if (params.contains("applyConflict") && params["applyConflict"].is_boolean()) {
            apply_conflict = params["applyConflict"].get<bool>();
        } else if (params.contains("apply_conflict") && params["apply_conflict"].is_boolean()) {
            apply_conflict = params["apply_conflict"].get<bool>();
        } else if (params.contains("applyUse") && params["applyUse"].is_boolean()) {
            apply_conflict = params["applyUse"].get<bool>();
        }

        std::string base_dir;
        std::string path_str = uri_to_file_path(uri);
        if (!path_str.empty()) base_dir = std::filesystem::path(path_str).parent_path().string();

        auto reader = make_session_model_reader(base_dir);
        OomUseSyncResult sync = sync_oom_use_directive(src, apply_conflict, base_dir, reader);
        return make_resp({
            {"ok",              sync.ok},
            {"status",          use_sync_status_str(sync.status)},
            {"changed",         sync.changed},
            {"usePath",         sync.use_path},
            {"currentArch",     sync.current_arch},
            {"synthesizedArch", sync.synthesized_arch},
            {"newText",         sync.changed ? sync.new_source : src},
            {"proposedText",    sync.new_source},
            {"unifiedDiff",     sync.unified_diff},
            {"error",           sync.error_message},
        });
    }

    if (method == "textDocument/formatting") {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return make_resp(json::array());

        std::string formatted = format_oom_source(it->second.text);
        if (formatted == it->second.text) return make_resp(json::array());

        const int last_line = std::max(0, static_cast<int>(it->second.lines.size()) - 1);
        const int last_col  = it->second.lines.empty() ? 0 : static_cast<int>(it->second.lines.back().size());
        return make_resp(json::array({{
            {"range", {
                {"start", {{"line", 0}, {"character", 0}}},
                {"end",   {{"line", last_line}, {"character", last_col}}},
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
