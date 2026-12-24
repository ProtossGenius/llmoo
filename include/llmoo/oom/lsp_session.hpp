#pragma once

#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/compiler.hpp"
#include "llmoo/oom/typechecker.hpp"

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::oom {

struct LspAnalysisResult {
    bool                             ok           = false;
    bool                             has_train_fn = false;
    std::vector<Diagnostic>          diagnostics;
    std::string                      formatted_diagnostics;
    std::vector<SymbolInfo>          symbols;
    std::vector<HoverEntry>          hovers;
    std::vector<InlayHintEntry>      inlay_hints;
    std::vector<ArchHighlightSymbol> arch_highlights;
};

// Reusable in-memory `.oom` LSP 3.17 session (shared by native `oom-lsp`, tests, and Browser WASM Studio)
class OomLspSession {
public:
    OomLspSession() = default;

    // Handle one JSON-RPC 2.0 message string (no Content-Length framing).
    // Returns serialized JSON-RPC response if the request carried an "id", and appends
    // any outbound notifications (e.g. `textDocument/publishDiagnostics`) to `out_notifications`.
    std::optional<std::string> handle_message(const std::string&        jsonrpc_msg,
                                              std::vector<std::string>& out_notifications);

    // Virtual file overlay for in-memory / Browser VFS `import "..."` resolution without filesystem I/O
    void set_virtual_file(const std::string& path, const std::string& content);
    void remove_virtual_file(const std::string& path);
    void clear_virtual_files();

    // Virtual binary model overlay for in-memory / Browser VFS `@use("...")` path completion & live header inspection
    void set_virtual_binary_file(const std::string& path, const std::vector<uint8_t>& bytes);
    void remove_virtual_binary_file(const std::string& path);
    void clear_virtual_binary_files();
    void set_model_header_reader(ModelHeaderReadFn reader);

    // Direct in-memory document analysis helper (updates open document state & returns rich results)
    LspAnalysisResult analyze_document(const std::string& uri, const std::string& source);

    bool should_exit() const noexcept { return should_exit_; }
    bool shutdown_requested() const noexcept { return shutdown_requested_; }

private:
    struct DocState {
        std::string              uri;
        std::string              text;
        std::vector<std::string> lines;
        OomModule                mod;
        std::vector<Diagnostic>  parse_diags;
        TypeCheckResult          tc;
    };

    LspAnalysisResult analyze_internal(const std::string& uri, const std::string& text);
    ModelHeaderReadFn make_session_model_reader(const std::string& base_dir) const;
    std::optional<size_t> find_symbol_at(const DocState& doc, int line, int col) const;

    std::unordered_map<std::string, DocState>             docs_;
    std::unordered_map<std::string, std::string>          virtual_files_;
    std::unordered_map<std::string, std::vector<uint8_t>> virtual_binary_files_;
    ModelHeaderReadFn                                     model_header_reader_;
    bool                                                  shutdown_requested_ = false;
    bool                                                  should_exit_        = false;
};

} // namespace llmoo::oom
