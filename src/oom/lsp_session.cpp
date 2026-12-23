#include "llmoo/oom/lsp_session.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <sstream>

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

int symbol_kind_to_lsp(SymbolInfo::Kind k) {
    using K = SymbolInfo::Kind;
    switch (k) {
        case K::Function: return 12; // Function
        case K::Param:    return 13; // Variable
        case K::Variable: return 13; // Variable
        case K::Weight:   return 8;  // Field
        case K::Prefix:   return 14; // Constant
        case K::Cache:    return 23; // Struct
        case K::Layer:    return 5;  // Class
        case K::LoopVar:  return 13; // Variable
    }
    return 13;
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
    st.tc = typecheck_oom(st.mod, base_dir);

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
            {"completionProvider", {
                {"resolveProvider", false},
                {"triggerCharacters", {".", ">", ":", "@"}},
            }},
            {"signatureHelpProvider", {
                {"triggerCharacters", {"(", ","}},
            }},
        };
        return make_resp({
            {"capabilities", caps},
            {"serverInfo", {{"name", "oom-lsp"}, {"version", "0.2.0"}}},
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

        size_t id_start = prefix.size();
        while (id_start > 0 && (std::isalnum(static_cast<unsigned char>(prefix[id_start - 1])) || prefix[id_start - 1] == '_')) {
            --id_start;
        }
        std::string before = prefix.substr(0, id_start);
        while (!before.empty() && std::isspace(static_cast<unsigned char>(before.back()))) before.pop_back();

        // 1. Member completion after `.`
        if (!before.empty() && before.back() == '.') {
            std::string obj;
            size_t p = before.size() - 1;
            while (p > 0 && (std::isalnum(static_cast<unsigned char>(before[p - 1])) || before[p - 1] == '_')) --p;
            obj = before.substr(p, before.size() - 1 - p);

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
                    items.push_back({{"label", m}, {"kind", 2}, {"detail", sig}});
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
                    items.push_back({
                        {"label",  name},
                        {"kind",   symbol_kind_to_lsp(sym.kind)},
                        {"detail", sym.type.to_string()},
                    });
                }
                return make_resp(items);
            }

            for (const auto& sym : doc.tc.symbols) {
                if (sym.name == obj && sym.type.kind == OomType::Kind::LayerRef) {
                    auto lit = doc.tc.layer_members.find(sym.type.ref_name);
                    if (lit != doc.tc.layer_members.end()) {
                        for (const auto& m : lit->second) {
                            items.push_back({
                                {"label",  m.name},
                                {"kind",   symbol_kind_to_lsp(m.kind)},
                                {"detail", m.type.to_string()},
                            });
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
                items.push_back({{"label", t}, {"kind", 25}}); // TypeParameter
            }
            return make_resp(items);
        }

        // 4. General completion: keywords + built-in ops + train spec constructors + imported ops + symbols
        const char* kKeywords[] = {"import", "as", "mapping", "fn", "let", "mut", "for", "in", "if", "else", "return",
                                   "weight", "cache", "layer", "prefix", "optional", "fallback",
                                   "init", "frozen", "true", "false"};
        for (const char* kw : kKeywords) {
            items.push_back({{"label", kw}, {"kind", 14}}); // Keyword
        }
        for (const auto& op : oom_train_builtin_docs()) {
            items.push_back({
                {"label",            op.name},
                {"kind",             3},
                {"detail",           op.signature},
                {"documentation",    op.summary},
                {"insertText",       op.snippet},
                {"insertTextFormat", 2},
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
            });
        }
        std::unordered_map<std::string, bool> seen;
        for (const auto& sym : doc.tc.symbols) {
            if (seen.count(sym.name)) continue;
            seen[sym.name] = true;
            items.push_back({
                {"label",  sym.name},
                {"kind",   symbol_kind_to_lsp(sym.kind)},
                {"detail", sym.type.to_string()},
            });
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
                {"detail",         s.type.to_string()},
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
