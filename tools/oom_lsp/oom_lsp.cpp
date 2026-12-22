#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/typechecker.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

namespace {

json span_to_range(const llmoo::oom::SourceSpan& sp) {
    return {
        {"start", {{"line", std::max(0, sp.line)},     {"character", std::max(0, sp.col)}}},
        {"end",   {{"line", std::max(0, sp.end_line)}, {"character", std::max(0, sp.end_col)}}},
    };
}

std::string uri_to_file_path(const std::string& uri) {
    const std::string pfx = "file://";
    if (uri.rfind(pfx, 0) != 0) return "";
    std::string raw = uri.substr(pfx.size());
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
    if (path.rfind("file://", 0) == 0) return path;
    std::string norm = path;
    for (char& c : norm) {
        if (c == '\\') c = '/';
    }
    if (norm[0] != '/') return "file:///" + norm;
    return "file://" + norm;
}

int span_size(const llmoo::oom::SourceSpan& sp) {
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

struct DocState {
    std::string                        uri;
    std::string                        text;
    std::vector<std::string>           lines;
    llmoo::oom::OomModule              mod;
    std::vector<llmoo::oom::Diagnostic> parse_diags;
    llmoo::oom::TypeCheckResult        tc;
};

int symbol_kind_to_lsp(llmoo::oom::SymbolInfo::Kind k) {
    using K = llmoo::oom::SymbolInfo::Kind;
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
        // Continuation pipe `>>` indented by +1 level
        int extra = (trimmed.rfind(">>", 0) == 0 || trimmed[0] == '?' || trimmed[0] == ':') ? 1 : 0;

        for (int k = 0; k < (cur_indent + extra) * 4; ++k) out << ' ';
        out << trimmed << "\n";

        // Update brace depth ignoring strings & line comments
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

class OomLspServer {
public:
    int run() {
        while (true) {
            std::string body;
            if (!read_message(body)) break;
            if (body.empty()) continue;

            json msg;
            try {
                msg = json::parse(body);
            } catch (...) {
                continue;
            }
            handle_message(msg);
            if (should_exit_) break;
        }
        return shutdown_requested_ ? 0 : 0;
    }

private:
    bool read_message(std::string& out_body) {
        size_t content_length = 0;
        std::string header_line;
        while (std::getline(std::cin, header_line)) {
            if (!header_line.empty() && header_line.back() == '\r') {
                header_line.pop_back();
            }
            if (header_line.empty()) break;
            const std::string key = "Content-Length:";
            if (header_line.size() >= key.size() &&
                std::equal(key.begin(), key.end(), header_line.begin(),
                           [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b)); })) {
                content_length = static_cast<size_t>(std::strtoull(header_line.c_str() + key.size(), nullptr, 10));
            }
        }
        if (std::cin.eof() && content_length == 0) return false;
        if (content_length == 0) return !std::cin.eof();

        out_body.resize(content_length);
        std::cin.read(out_body.data(), static_cast<std::streamsize>(content_length));
        return static_cast<size_t>(std::cin.gcount()) == content_length;
    }

    void send_json(const json& payload) {
        std::string body = payload.dump();
        std::cout << "Content-Length: " << body.size() << "\r\n\r\n" << body << std::flush;
    }

    void send_response(const json& id, const json& result) {
        send_json({{"jsonrpc", "2.0"}, {"id", id}, {"result", result}});
    }

    void send_notification(const std::string& method, const json& params) {
        send_json({{"jsonrpc", "2.0"}, {"method", method}, {"params", params}});
    }

    void analyze_and_publish(const std::string& uri, const std::string& text) {
        DocState st;
        st.uri   = uri;
        st.text  = text;
        st.lines = split_lines(text);

        std::string base_dir;
        std::string disk_path = uri_to_file_path(uri);
        if (!disk_path.empty()) {
            base_dir = std::filesystem::path(disk_path).parent_path().string();
        }

        llmoo::oom::parse_oom(text, st.mod, st.parse_diags);
        st.tc = llmoo::oom::typecheck_oom(st.mod, base_dir);

        json diags = json::array();
        auto push_diag = [&](const llmoo::oom::Diagnostic& d) {
            diags.push_back({
                {"range",    span_to_range(d.span)},
                {"severity", static_cast<int>(d.severity)},
                {"source",   "oom-lsp"},
                {"message",  d.message},
            });
        };
        for (const auto& d : st.parse_diags) push_diag(d);
        for (const auto& d : st.tc.diagnostics) push_diag(d);

        docs_[uri] = std::move(st);
        send_notification("textDocument/publishDiagnostics", {{"uri", uri}, {"diagnostics", diags}});
    }

    void handle_message(const json& msg) {
        const std::string method = msg.value("method", "");
        const bool has_id = msg.contains("id") && !msg["id"].is_null();
        const json id     = has_id ? msg["id"] : json();
        const json params = msg.contains("params") ? msg["params"] : json::object();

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
            send_response(id, {
                {"capabilities", caps},
                {"serverInfo", {{"name", "oom-lsp"}, {"version", "0.1.0"}}},
            });
            return;
        }

        if (method == "initialized") return;

        if (method == "shutdown") {
            shutdown_requested_ = true;
            send_response(id, nullptr);
            return;
        }

        if (method == "exit") {
            should_exit_ = true;
            return;
        }

        if (method == "textDocument/didOpen") {
            const auto& td = params["textDocument"];
            analyze_and_publish(td.value("uri", ""), td.value("text", ""));
            return;
        }

        if (method == "textDocument/didChange") {
            const std::string uri = params["textDocument"].value("uri", "");
            if (params.contains("contentChanges") && !params["contentChanges"].empty()) {
                analyze_and_publish(uri, params["contentChanges"].back().value("text", ""));
            }
            return;
        }

        if (method == "textDocument/didSave") {
            const std::string uri = params["textDocument"].value("uri", "");
            if (params.contains("text") && params["text"].is_string()) {
                analyze_and_publish(uri, params["text"].get<std::string>());
            } else if (auto it = docs_.find(uri); it != docs_.end()) {
                analyze_and_publish(uri, it->second.text);
            }
            return;
        }

        if (method == "textDocument/didClose") {
            const std::string uri = params["textDocument"].value("uri", "");
            docs_.erase(uri);
            send_notification("textDocument/publishDiagnostics", {{"uri", uri}, {"diagnostics", json::array()}});
            return;
        }

        if (method == "textDocument/hover") {
            send_response(id, handle_hover(params));
            return;
        }

        if (method == "textDocument/inlayHint") {
            send_response(id, handle_inlay_hints(params));
            return;
        }

        if (method == "textDocument/completion") {
            send_response(id, handle_completion(params));
            return;
        }

        if (method == "textDocument/signatureHelp") {
            send_response(id, handle_signature_help(params));
            return;
        }

        if (method == "textDocument/definition") {
            send_response(id, handle_definition(params));
            return;
        }

        if (method == "textDocument/references") {
            send_response(id, handle_references(params));
            return;
        }

        if (method == "textDocument/documentSymbol") {
            send_response(id, handle_document_symbols(params));
            return;
        }

        if (method == "textDocument/formatting") {
            send_response(id, handle_formatting(params));
            return;
        }

        if (has_id) {
            send_response(id, nullptr);
        }
    }

    json handle_hover(const json& params) {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return nullptr;
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);

        const llmoo::oom::HoverEntry* best = nullptr;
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
        if (!best) return nullptr;
        return {
            {"contents", {{"kind", "markdown"}, {"value", best->markdown}}},
            {"range",    span_to_range(best->span)},
        };
    }

    json handle_inlay_hints(const json& params) {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return json::array();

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
        return hints;
    }

    json handle_completion(const json& params) {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        json items = json::array();
        if (it == docs_.end()) return items;

        const auto& doc = it->second;
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);
        std::string prefix;
        if (line >= 0 && static_cast<size_t>(line) < doc.lines.size()) {
            const auto& ln = doc.lines[static_cast<size_t>(line)];
            prefix = ln.substr(0, std::min(static_cast<size_t>(std::max(0, col)), ln.size()));
        }

        // Trim trailing partial identifier to inspect trigger context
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

            if (obj == "cfg" || obj == doc.mod.arch_fn.cfg_param) {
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
                return items;
            }

            // Check if `obj` is Arch parameter
            bool is_arch = false;
            for (const auto& fp : doc.mod.forward_fn.params) {
                if (fp.is_arch && fp.name == obj) is_arch = true;
            }
            if (is_arch || obj == "a") {
                for (const auto& [name, sym] : doc.tc.arch_members) {
                    items.push_back({
                        {"label",  name},
                        {"kind",   symbol_kind_to_lsp(sym.kind)},
                        {"detail", sym.type.to_string()},
                    });
                }
                return items;
            }

            // Check if `obj` is a LayerRef variable (e.g. `b = a.blk[l]`)
            for (const auto& sym : doc.tc.symbols) {
                if (sym.name == obj && sym.type.kind == llmoo::oom::OomType::Kind::LayerRef) {
                    auto lit = doc.tc.layer_members.find(sym.type.ref_name);
                    if (lit != doc.tc.layer_members.end()) {
                        for (const auto& m : lit->second) {
                            items.push_back({
                                {"label",  m.name},
                                {"kind",   symbol_kind_to_lsp(m.kind)},
                                {"detail", m.type.to_string()},
                            });
                        }
                        return items;
                    }
                }
            }
            return items;
        }

        // 2. Pipeline operator completion after `>>`
        if (before.size() >= 2 && before.substr(before.size() - 2) == ">>") {
            for (const auto& op : llmoo::oom::oom_builtin_op_docs()) {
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
                    {"kind",             3}, // Function
                    {"detail",           op.signature},
                    {"documentation",    op.summary},
                    {"insertText",       op.snippet},
                    {"insertTextFormat", 2}, // Snippet
                });
            }
            return items;
        }

        // 3. Type annotation completion after `:` or `->`
        if (!before.empty() && (before.back() == ':' || (before.size() >= 2 && before.substr(before.size() - 2) == "->"))) {
            const char* kTypes[] = {"f32", "f16", "bf16", "i32", "i64", "q8_0", "q4_0", "q4_k", "q6_k",
                                    "Config", "Arch", "Append", "Ring", "Set"};
            for (const char* t : kTypes) {
                items.push_back({{"label", t}, {"kind", 25}}); // TypeParameter
            }
            return items;
        }

        // 4. General completion: keywords + operators + imported operators + document symbols
        const char* kKeywords[] = {"import", "as", "mapping", "fn", "let", "mut", "for", "in", "if", "else", "return",
                                   "weight", "cache", "layer", "prefix", "optional", "fallback",
                                   "init", "frozen", "true", "false"};
        for (const char* kw : kKeywords) {
            items.push_back({{"label", kw}, {"kind", 14}}); // Keyword
        }
        for (const auto& op : llmoo::oom::oom_builtin_op_docs()) {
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
        return items;
    }

    json handle_signature_help(const json& params) {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return nullptr;
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);
        if (line < 0 || static_cast<size_t>(line) >= it->second.lines.size()) return nullptr;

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
        if (open_paren <= 0) return nullptr;

        int end_id = open_paren;
        while (end_id > 0 && std::isspace(static_cast<unsigned char>(ln[static_cast<size_t>(end_id - 1)]))) --end_id;
        int start_id = end_id;
        while (start_id > 0 && (std::isalnum(static_cast<unsigned char>(ln[static_cast<size_t>(start_id - 1)])) ||
                                ln[static_cast<size_t>(start_id - 1)] == '_')) {
            --start_id;
        }
        std::string callee = ln.substr(static_cast<size_t>(start_id), static_cast<size_t>(end_id - start_id));
        auto make_sig_resp = [&](const llmoo::oom::BuiltinOpDoc& doc) -> json {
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
        for (const auto& doc : llmoo::oom::oom_builtin_op_docs()) {
            if (doc.name == callee) return make_sig_resp(doc);
        }
        for (const auto& doc : it->second.tc.imported_op_docs) {
            if (doc.name == callee) return make_sig_resp(doc);
        }
        return nullptr;
    }

    std::optional<size_t> find_symbol_at(const DocState& doc, int line, int col) const {
        for (const auto& r : doc.tc.references) {
            if (r.span.contains(line, col)) return r.symbol_idx;
        }
        for (size_t i = 0; i < doc.tc.symbols.size(); ++i) {
            if (doc.tc.symbols[i].def_span.contains(line, col)) return i;
        }
        return std::nullopt;
    }

    json handle_definition(const json& params) {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return nullptr;
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);
        for (const auto& link : it->second.tc.import_links) {
            if (link.span.contains(line, col) && !link.target_path.empty()) {
                return {
                    {"uri",   file_path_to_uri(link.target_path)},
                    {"range", span_to_range({0, 0, 0, 0})},
                };
            }
        }
        auto sym_idx = find_symbol_at(it->second, line, col);
        if (!sym_idx.has_value()) return nullptr;
        return {
            {"uri",   uri},
            {"range", span_to_range(it->second.tc.symbols[*sym_idx].def_span)},
        };
    }

    json handle_references(const json& params) {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return json::array();
        const int line = params["position"].value("line", 0);
        const int col  = params["position"].value("character", 0);
        auto sym_idx = find_symbol_at(it->second, line, col);
        if (!sym_idx.has_value()) return json::array();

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
        return locs;
    }

    json handle_document_symbols(const json& params) {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return json::array();

        const auto& doc = it->second;
        json out = json::array();

        auto make_sym = [&](const llmoo::oom::SymbolInfo& s) {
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
                    if (s.kind == llmoo::oom::SymbolInfo::Kind::Layer) {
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
        return out;
    }

    json handle_formatting(const json& params) {
        const std::string uri = params["textDocument"].value("uri", "");
        auto it = docs_.find(uri);
        if (it == docs_.end()) return json::array();

        std::string formatted = format_oom_source(it->second.text);
        if (formatted == it->second.text) return json::array();

        int last_line = static_cast<int>(it->second.lines.size());
        return json::array({{
            {"range", {
                {"start", {{"line", 0}, {"character", 0}}},
                {"end",   {{"line", last_line}, {"character", 0}}},
            }},
            {"newText", formatted},
        }});
    }

    std::unordered_map<std::string, DocState> docs_;
    bool                                      shutdown_requested_ = false;
    bool                                      should_exit_        = false;
};

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    OomLspServer server;
    return server.run();
}
