#include "llmoo/oom/ast.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace llmoo::oom {

std::optional<DType> parse_oom_dtype(const std::string& s) {
    static const std::unordered_map<std::string, DType> kMap = {
        {"f32",    DType::F32},
        {"f16",    DType::F16},
        {"bf16",   DType::BF16},
        {"i32",    DType::I32},
        {"i64",    DType::I64},
        {"q8_0",   DType::Q8_0},
        {"q4_0",   DType::Q4_0},
        {"q4_1",   DType::Q4_1},
        {"q5_0",   DType::Q5_0},
        {"q4_k",   DType::Q4_K},
        {"q6_k",   DType::Q6_K},
        {"iq4_xs", DType::IQ4_XS},
    };
    auto it = kMap.find(s);
    if (it == kMap.end()) return std::nullopt;
    return it->second;
}

std::string oom_dtype_str(DType dt) {
    switch (dt) {
        case DType::F32:    return "f32";
        case DType::F16:    return "f16";
        case DType::BF16:   return "bf16";
        case DType::I32:    return "i32";
        case DType::I64:    return "i64";
        case DType::Q8_0:   return "q8_0";
        case DType::Q4_0:   return "q4_0";
        case DType::Q4_1:   return "q4_1";
        case DType::Q5_0:   return "q5_0";
        case DType::Q4_K:   return "q4_k";
        case DType::Q6_K:   return "q6_k";
        case DType::IQ4_XS: return "iq4_xs";
        default:            return "unknown";
    }
}

namespace {

SourceSpan merge_span(const SourceSpan& a, const SourceSpan& b) {
    return {a.line, a.col, b.end_line, b.end_col};
}

std::string normalize_virtual_path(std::string p) {
    for (char& c : p) {
        if (c == '\\') c = '/';
    }
    while (p.rfind("./", 0) == 0) {
        p.erase(0, 2);
    }
    return p;
}

std::string strip_leading_slashes(std::string p) {
    while (!p.empty() && p.front() == '/') p.erase(0, 1);
    return p;
}

std::string extract_import_stem(const std::string& path) {
    std::string norm = normalize_virtual_path(path);
    size_t slash = norm.find_last_of('/');
    std::string base = (slash == std::string::npos) ? norm : norm.substr(slash + 1);
    if (base.size() >= 4 && base.compare(base.size() - 4, 4, ".oom") == 0) {
        base.erase(base.size() - 4);
    } else {
        size_t dot = base.find_last_of('.');
        if (dot != std::string::npos) base.erase(dot);
    }
    return base;
}

std::string describe_token(const Token& tok) {
    if (tok.kind == TokenKind::Eof) return "end of file";
    if (tok.kind == TokenKind::StringLit) return "string \"" + tok.text + "\"";
    if (tok.text.empty()) return token_kind_name(tok.kind);
    return "'" + tok.text + "'";
}

bool is_scalar_or_spec_type_name(const std::string& s) {
    return s == "DatasetSpec" || s == "OptimizerSpec" || s == "CheckpointSpec" || s == "TrainSpec" ||
           s == "int" || s == "float" || s == "bool" || s == "string" || s == "Config" || s == "Arch";
}

std::mutex& virtual_oom_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<std::string, std::string>& virtual_oom_files() {
    static std::unordered_map<std::string, std::string> files;
    return files;
}

thread_local const std::unordered_map<std::string, std::string>* g_scoped_virtual_overlay = nullptr;

bool read_disk_file(const std::filesystem::path& p, std::string& out) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return false;
    std::ifstream ifs(p);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

class Parser {
public:
    Parser(const std::vector<Token>& toks, std::vector<Diagnostic>& diags)
        : toks_(toks), diags_(diags) {}

    bool parse_module(OomModule& mod) {
        int top_item_idx        = 0;
        int use_item_idx        = -1;
        int arch_fn_item_idx    = -1;
        int forward_fn_item_idx = -1;
        int train_fn_item_idx   = -1;

        while (!check(TokenKind::Eof)) {
            if (check(TokenKind::At)) {
                const bool was_use = mod.has_use_directive;
                parse_top_attr(mod);
                if (!was_use && mod.has_use_directive && !mod.use_inside_arch) {
                    use_item_idx = top_item_idx;
                }
                ++top_item_idx;
            } else if (check(TokenKind::KwImport)) {
                parse_import_decl(mod);
                ++top_item_idx;
            } else if (check(TokenKind::KwFn)) {
                const bool had_arch    = mod.arch_fn.present;
                const bool had_forward = mod.forward_fn.present;
                const bool had_train   = mod.train_fn.present;
                parse_top_fn(mod);
                if (!had_arch && mod.arch_fn.present) arch_fn_item_idx = top_item_idx;
                if (!had_forward && mod.forward_fn.present) forward_fn_item_idx = top_item_idx;
                if (!had_train && mod.train_fn.present) train_fn_item_idx = top_item_idx;
                ++top_item_idx;
            } else {
                error(peek().span,
                      "Expected '@arch(...)', '@use(...)', 'import', 'fn arch(...)', 'fn forward(...)', or 'fn train(...)' at top level, got " +
                          describe_token(peek()),
                      "E011",
                      "unexpected top-level item",
                      "top-level declarations in .oom must be @arch(\"...\"), @use(\"...\"), import \"...\", fn arch, fn forward, or optional fn train");
                advance();
            }
        }

        // Strict @use("...") placement validation (E055):
        // ONLY permitted directly above `fn arch`, or at top-level right before `fn forward`/`fn train`/EOF
        // when `fn arch` hasn't been written yet (no `import` or `@arch` allowed after `@use`).
        if (mod.has_use_directive) {
            if (mod.use_inside_arch) {
                mod.use_valid_placement = false;
                mod.use_placement_error =
                    "'@use(...)' is not allowed inside 'fn arch { ... }'; place it directly above 'fn arch'";
                error(mod.use_attr_span,
                      mod.use_placement_error,
                      "E055",
                      "invalid @use placement inside fn arch",
                      "move `@use(\"" + mod.use_model_path + "\")` to the line directly above `fn arch(cfg: Config) -> Arch {`");
            } else if (mod.arch_fn.present) {
                if (use_item_idx < 0 || use_item_idx + 1 != arch_fn_item_idx) {
                    mod.use_valid_placement = false;
                    mod.use_placement_error =
                        "'@use(...)' must be placed directly above 'fn arch' (with no 'import', '@arch', or other function in between)";
                    error(mod.use_attr_span,
                          mod.use_placement_error,
                          "E055",
                          "@use must be immediately above fn arch",
                          "move `@use(\"" + mod.use_model_path + "\")` to the line directly above `fn arch(cfg: Config) -> Arch {`");
                }
            } else {
                const bool after_fn =
                    (forward_fn_item_idx >= 0 && forward_fn_item_idx < use_item_idx) ||
                    (train_fn_item_idx >= 0 && train_fn_item_idx < use_item_idx);
                const bool ok_no_arch =
                    (use_item_idx >= 0) && !after_fn &&
                    ((use_item_idx + 1 == top_item_idx) ||
                     (forward_fn_item_idx >= 0 && use_item_idx + 1 == forward_fn_item_idx) ||
                     (forward_fn_item_idx < 0 && train_fn_item_idx >= 0 && use_item_idx + 1 == train_fn_item_idx));
                if (!ok_no_arch) {
                    mod.use_valid_placement = false;
                    mod.use_placement_error =
                        "'@use(...)' must be placed directly above 'fn arch' (or right before 'fn forward' / EOF when 'fn arch' is omitted, with no 'import' or '@arch' after it)";
                    error(mod.use_attr_span,
                          mod.use_placement_error,
                          "E055",
                          "invalid @use placement",
                          "place `@use(\"" + mod.use_model_path + "\")` after `@arch(...)` and `import` declarations, directly above `fn arch` or `fn forward`");
                }
            }
        }
        return !has_error_;
    }

private:
    void parse_use_attr_args(OomModule& mod, const SourceSpan& start, bool inside_arch) {
        expect(TokenKind::LParen, "Expected '(' after '@use'", "E010",
               "example: @use(\"models/qwen2.5-0.5b-instruct-q8_0.gguf\")");
        Token path_tok = expect(TokenKind::StringLit, "Expected model path string inside @use(...)", "E010",
                                "pass a quoted model file path, e.g. @use(\"models/model.gguf\")");
        Token rp = expect(TokenKind::RParen, "Expected ')' to close @use(...)", "E010",
                          "add closing ')' after the model path string");
        SourceSpan end = (rp.kind == TokenKind::RParen) ? rp.span : path_tok.span;
        if (check(TokenKind::Semi)) {
            end = advance().span;
        }
        if (mod.has_use_directive) {
            error(merge_span(start, end),
                  "Duplicate '@use(...)' directive (only one '@use' directive is supported per .oom file)",
                  "E012",
                  "duplicate @use directive",
                  "keep a single '@use(\"...\")' directive to synthesize 'fn arch'");
            return;
        }
        mod.has_use_directive = true;
        mod.use_inside_arch   = inside_arch;
        mod.use_model_path    = path_tok.text;
        mod.use_attr_span     = merge_span(start, end);
        mod.use_path_span     = path_tok.span;
    }

    void parse_top_attr(OomModule& mod) {
        SourceSpan start = advance().span;
        Token attr_name = expect(TokenKind::Ident, "Expected attribute name after '@'", "E011",
                                 "write @arch(\"model_name\") or @use(\"path/to/model.gguf\")");
        if (attr_name.kind == TokenKind::Ident && attr_name.text == "use") {
            parse_use_attr_args(mod, start, /*inside_arch=*/false);
            return;
        }
        if (attr_name.kind == TokenKind::Ident && attr_name.text != "arch") {
            error(attr_name.span,
                  "Unknown top-level attribute '@" + attr_name.text + "' (expected '@arch' or '@use')",
                  "E011",
                  "unrecognized attribute",
                  "replace '@" + attr_name.text + "' with '@arch(\"your_model_name\")' or '@use(\"path/to/model.gguf\")'");
        }
        expect(TokenKind::LParen, "Expected '(' after '@arch'", "E010",
               "example: @arch(\"my_model\")");
        if (!check(TokenKind::RParen)) {
            do {
                if (check(TokenKind::RParen)) break;
                Token s = expect(TokenKind::StringLit, "Expected architecture name string inside @arch(...)", "E010",
                                 "wrap the architecture name in double quotes, e.g. @arch(\"mnist_mlp\")");
                if (!s.text.empty()) mod.arch_names.push_back(s.text);
            } while (match(TokenKind::Comma));
        }
        Token rp = expect(TokenKind::RParen, "Expected ')' to close @arch(...)", "E010",
                          "add closing ')' after the @arch name list");
        mod.arch_attr_span = merge_span(start, rp.span);
    }

    void parse_import_decl(OomModule& mod) {
        ImportDecl imp;
        SourceSpan start = expect(TokenKind::KwImport, "Expected 'import'", "E013").span;
        Token path_tok   = expect(TokenKind::StringLit, "Expected .oom file path string after 'import'", "E013",
                                  "example: import \"blocks/swiglu_ffn.oom\"");
        imp.path         = path_tok.text;
        imp.path_span    = path_tok.span;
        SourceSpan end   = path_tok.span;

        if (match(TokenKind::KwAs)) {
            Token alias_tok        = expect(TokenKind::Ident, "Expected valid identifier after 'as'", "E013",
                                            "alias must start with a letter or '_', e.g. import \"my-block.oom\" as my_block");
            imp.alias              = alias_tok.text;
            imp.alias_span         = alias_tok.span;
            imp.has_explicit_alias = true;
            end                    = alias_tok.span;
        } else {
            const std::string stem = extract_import_stem(imp.path);
            imp.alias      = stem;
            imp.alias_span = path_tok.span;
            if (!is_valid_oom_ident(stem)) {
                error(path_tok.span,
                      "Imported file '" + imp.path + "' stem '" + stem +
                      "' is not a valid .oom identifier; specify 'as <alias>' explicitly",
                      "E013",
                      "cannot derive a valid operator identifier from filename",
                      "add an explicit alias, e.g. `import \"" + imp.path + "\" as my_block`");
            }
        }

        if (match(TokenKind::KwMapping)) {
            imp.has_mapping = true;
            expect(TokenKind::LBrace, "Expected '{' after 'mapping'", "E013",
                   "example: mapping { \"old.weight\": \"new.weight\" }");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                Token from_tok = expect(TokenKind::StringLit, "Expected source weight name string in mapping", "E013",
                                        "mapping keys must be quoted weight names, e.g. \"ffn_gate.weight\": \"blk.{l}.gate.weight\"");
                expect(TokenKind::Colon, "Expected ':' between source and target weight names in mapping", "E013",
                       "separate source and target weight names with ':'");
                Token to_tok   = expect(TokenKind::StringLit, "Expected target weight name string in mapping", "E013",
                                        "mapping values must be quoted weight names");
                imp.mapping.push_back({from_tok.text, from_tok.span, to_tok.text, to_tok.span});
                if (!match(TokenKind::Comma)) break;
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close mapping block", "E013",
                              "add closing '}' after mapping entries");
            end      = rb.span;
        }

        if (check(TokenKind::Semi)) {
            end = advance().span;
        }
        imp.span = merge_span(start, end);
        mod.imports.push_back(std::move(imp));
    }

    const Token& peek(size_t offset = 0) const {
        size_t idx = std::min(pos_ + offset, toks_.size() - 1);
        return toks_[idx];
    }

    bool check(TokenKind k, size_t offset = 0) const {
        return peek(offset).kind == k;
    }

    const Token& advance() {
        const Token& t = peek();
        if (pos_ + 1 < toks_.size()) ++pos_;
        return t;
    }

    bool match(TokenKind k) {
        if (check(k)) {
            advance();
            return true;
        }
        return false;
    }

    Token expect(TokenKind k, const std::string& msg,
                 const std::string& code = "E010",
                 const std::string& hint = "") {
        if (check(k)) return advance();
        std::string resolved_hint = hint;
        if (resolved_hint.empty()) {
            if (k == TokenKind::Semi) {
                resolved_hint = "add ';' at the end of this statement";
            } else if (k == TokenKind::RParen) {
                resolved_hint = "check for a missing ')' or an extra comma/token inside parentheses";
            } else if (k == TokenKind::RBrace) {
                resolved_hint = "check for an unclosed '{' block";
            } else if (k == TokenKind::RBracket) {
                resolved_hint = "add closing ']' after the dimension or index list";
            }
        }
        error(peek().span,
              msg + " (found " + describe_token(peek()) + ")",
              code,
              std::string("expected ") + token_kind_name(k) + ", found " + describe_token(peek()),
              resolved_hint);
        return Token{TokenKind::Invalid, "", peek().span};
    }

    void error(const SourceSpan& sp, const std::string& msg,
               const std::string& code = "E010",
               const std::string& detail = "",
               const std::string& hint = "") {
        has_error_ = true;
        diags_.push_back({Diagnostic::Severity::Error, sp, msg, code, detail, hint});
    }

    void sync_stmt() {
        while (!check(TokenKind::Eof) && !check(TokenKind::Semi) && !check(TokenKind::RBrace)) {
            advance();
        }
        if (check(TokenKind::Semi)) advance();
    }

    void parse_top_fn(OomModule& mod) {
        SourceSpan fn_start = expect(TokenKind::KwFn, "Expected 'fn'", "E011").span;
        Token fn_name = expect(TokenKind::Ident, "Expected function name ('arch', 'forward', or 'train')", "E011",
                               "valid top-level functions are 'fn arch', 'fn forward', and optional 'fn train'");

        if (fn_name.text == "arch") {
            if (mod.arch_fn.present) {
                error(fn_name.span, "Duplicate 'fn arch' definition", "E012",
                      "second 'fn arch' declared here",
                      "keep only one 'fn arch(cfg: Config) -> Arch' per .oom file");
            }
            mod.arch_fn.present   = true;
            mod.arch_fn.name_span = fn_name.span;
            expect(TokenKind::LParen, "Expected '(' after 'fn arch'", "E016",
                   "example: fn arch(cfg: Config) -> Arch { ... }");
            if (!check(TokenKind::RParen)) {
                Token p = expect(TokenKind::Ident, "Expected config parameter name in 'fn arch'", "E016",
                                 "example: fn arch(cfg: Config) -> Arch");
                mod.arch_fn.cfg_param      = p.text;
                mod.arch_fn.cfg_param_span = p.span;
                if (match(TokenKind::Colon)) {
                    Token ty = expect(TokenKind::Ident, "Expected 'Config' type annotation", "E016",
                                      "the parameter of 'fn arch' must have type 'Config'");
                    if (ty.kind == TokenKind::Ident && ty.text != "Config") {
                        error(ty.span,
                              "Expected parameter type 'Config' in 'fn arch', got '" + ty.text + "'",
                              "E016",
                              "expected 'Config'",
                              "change parameter annotation to '" + p.text + ": Config'");
                    }
                }
            }
            expect(TokenKind::RParen, "Expected ')' after 'fn arch' parameters", "E016");
            if (match(TokenKind::Arrow)) {
                Token ret = expect(TokenKind::Ident, "Expected return type 'Arch'", "E016",
                                   "use '-> Arch' as the return type of 'fn arch'");
                if (ret.kind == TokenKind::Ident && ret.text != "Arch") {
                    error(ret.span,
                          "Expected return type 'Arch' for 'fn arch', got '" + ret.text + "'",
                          "E016",
                          "expected 'Arch'",
                          "change the return type to '-> Arch'");
                }
            }
            expect(TokenKind::LBrace, "Expected '{' to start 'fn arch' body", "E010");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (check(TokenKind::At)) {
                    SourceSpan at_sp = advance().span;
                    Token an = expect(TokenKind::Ident, "Expected 'use' after '@' inside 'fn arch'", "E011",
                                      "example: @use(\"models/model.gguf\")");
                    if (an.kind == TokenKind::Ident && an.text == "use") {
                        parse_use_attr_args(mod, at_sp, /*inside_arch=*/true);
                    } else {
                        error(an.span,
                              "Unknown attribute '@" + an.text + "' inside 'fn arch' (expected '@use')",
                              "E011",
                              "unrecognized attribute in 'fn arch'",
                              "use '@use(\"path/to/model.gguf\")' inside 'fn arch' to auto-synthesize weights");
                        sync_stmt();
                    }
                    continue;
                }
                if (auto st = parse_arch_stmt()) {
                    mod.arch_fn.body.push_back(std::move(st));
                }
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close 'fn arch'", "E010");
            mod.arch_fn.span = merge_span(fn_start, rb.span);
            return;
        }

        if (fn_name.text == "forward") {
            if (mod.forward_fn.present) {
                error(fn_name.span, "Duplicate 'fn forward' definition", "E012",
                      "second 'fn forward' declared here",
                      "keep only one 'fn forward(a: Arch, ...) -> dtype[dims...]' per .oom file");
            }
            mod.forward_fn.present   = true;
            mod.forward_fn.name_span = fn_name.span;
            expect(TokenKind::LParen, "Expected '(' after 'fn forward'", "E016",
                   "example: fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim]");
            if (!check(TokenKind::RParen)) {
                do {
                    if (check(TokenKind::RParen)) break;
                    ForwardParam fp;
                    Token pn = expect(TokenKind::Ident, "Expected parameter name in 'fn forward'", "E016");
                    fp.name      = pn.text;
                    fp.name_span = pn.span;
                    expect(TokenKind::Colon,
                           "Expected ':' and strong type annotation on 'fn forward' parameter '" + pn.text + "'",
                           "E016",
                           "annotate every 'fn forward' parameter with ': Arch' or ': dtype[dims...]'");
                    if (check(TokenKind::Ident) && peek().text == "Arch") {
                        Token at = advance();
                        fp.is_arch        = true;
                        fp.arch_type_span = at.span;
                        fp.span           = merge_span(pn.span, at.span);
                    } else {
                        TensorTypeNode tt;
                        if (parse_tensor_type(tt)) {
                            fp.tensor_type = tt;
                            fp.span        = merge_span(pn.span, tt.span);
                        } else {
                            fp.span = pn.span;
                        }
                    }
                    mod.forward_fn.params.push_back(std::move(fp));
                } while (match(TokenKind::Comma));
            }
            expect(TokenKind::RParen, "Expected ')' after 'fn forward' parameters", "E016");
            if (match(TokenKind::Arrow)) {
                TensorTypeNode rt;
                if (parse_tensor_type(rt)) {
                    mod.forward_fn.return_type     = std::move(rt);
                    mod.forward_fn.has_return_type = true;
                }
            } else {
                error(peek().span,
                      "'fn forward' must specify an explicit output tensor type (`-> dtype[dims...]`)",
                      "E016",
                      "missing return type annotation",
                      "add '-> f32[B, a.out_dim]' (or appropriate dtype/shape) before '{'");
            }
            expect(TokenKind::LBrace, "Expected '{' to start 'fn forward' body", "E010");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (auto st = parse_fwd_stmt()) {
                    mod.forward_fn.body.push_back(std::move(st));
                }
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close 'fn forward'", "E010");
            mod.forward_fn.span = merge_span(fn_start, rb.span);
            return;
        }

        if (fn_name.text == "train") {
            if (mod.train_fn.present) {
                error(fn_name.span, "Duplicate 'fn train' definition", "E012",
                      "second 'fn train' declared here",
                      "keep only one 'fn train(a: Arch, cfg: Config) -> TrainSpec' per .oom file");
            }
            mod.train_fn.present   = true;
            mod.train_fn.name_span = fn_name.span;
            expect(TokenKind::LParen, "Expected '(' after 'fn train'", "E016",
                   "example: fn train(a: Arch, cfg: Config) -> TrainSpec { ... }");
            if (!check(TokenKind::RParen)) {
                do {
                    if (check(TokenKind::RParen)) break;
                    TrainParam tp;
                    Token pn = expect(TokenKind::Ident, "Expected parameter name in 'fn train'", "E016");
                    tp.name      = pn.text;
                    tp.name_span = pn.span;
                    expect(TokenKind::Colon,
                           "Expected ':' and type annotation ('Arch' or 'Config') on 'fn train' parameter '" + pn.text + "'",
                           "E016",
                           "example: fn train(a: Arch, cfg: Config) -> TrainSpec");
                    Token ty = expect(TokenKind::Ident, "Expected parameter type 'Arch' or 'Config' in 'fn train'", "E016",
                                      "valid parameter types for 'fn train' are 'Arch' and 'Config'");
                    tp.type_name = ty.text;
                    tp.type_span = ty.span;
                    if (ty.text == "Arch") {
                        tp.is_arch = true;
                    } else if (ty.text == "Config") {
                        tp.is_config = true;
                    } else if (ty.kind == TokenKind::Ident) {
                        error(ty.span,
                              "Invalid parameter type '" + ty.text + "' in 'fn train' (expected 'Arch' or 'Config')",
                              "E050",
                              "unsupported parameter type",
                              "use 'a: Arch' and/or 'cfg: Config': fn train(a: Arch, cfg: Config) -> TrainSpec");
                    }
                    tp.span = merge_span(pn.span, ty.span);
                    mod.train_fn.params.push_back(std::move(tp));
                } while (match(TokenKind::Comma));
            }
            expect(TokenKind::RParen, "Expected ')' after 'fn train' parameters", "E016");
            if (match(TokenKind::Arrow)) {
                Token ret = expect(TokenKind::Ident, "Expected return type 'TrainSpec' for 'fn train'", "E050",
                                   "use '-> TrainSpec' as the return type of 'fn train'");
                mod.train_fn.has_return_type  = true;
                mod.train_fn.return_type_name = ret.text;
                mod.train_fn.return_type_span = ret.span;
                if (ret.kind == TokenKind::Ident && ret.text != "TrainSpec") {
                    error(ret.span,
                          "Expected return type 'TrainSpec' for 'fn train', got '" + ret.text + "'",
                          "E050",
                          "expected 'TrainSpec'",
                          "change the return type to '-> TrainSpec'");
                }
            } else {
                error(peek().span,
                      "'fn train' must specify return type '-> TrainSpec'",
                      "E050",
                      "missing return type annotation",
                      "add '-> TrainSpec' before '{', e.g. fn train(a: Arch, cfg: Config) -> TrainSpec { ... }");
            }
            expect(TokenKind::LBrace, "Expected '{' to start 'fn train' body", "E010");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (auto st = parse_fwd_stmt()) {
                    mod.train_fn.body.push_back(std::move(st));
                }
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close 'fn train'", "E010");
            mod.train_fn.span = merge_span(fn_start, rb.span);
            return;
        }

        error(fn_name.span,
              "Only 'fn arch', 'fn forward', and optional 'fn train' are permitted at top level (found 'fn " +
                  fn_name.text + "')",
              "E011",
              "unknown top-level function name",
              "rename to 'fn arch', 'fn forward', or 'fn train', or extract reusable sub-graphs into an imported .oom file");
        // Skip function body cleanly for recovery
        while (!check(TokenKind::LBrace) && !check(TokenKind::Eof)) advance();
        if (match(TokenKind::LBrace)) {
            int depth = 1;
            while (depth > 0 && !check(TokenKind::Eof)) {
                if (match(TokenKind::LBrace)) ++depth;
                else if (match(TokenKind::RBrace)) --depth;
                else advance();
            }
        }
    }

    bool parse_dim_expr(DimExpr& out) {
        SourceSpan start = peek().span;
        if (check(TokenKind::Ident) && peek().text == "_") {
            Token u = advance();
            out.is_wildcard = true;
            out.span        = u.span;
            if (match(TokenKind::LParen)) {
                out.default_expr = parse_expr();
                Token rp = expect(TokenKind::RParen, "Expected ')' after wildcard default dimension", "E010");
                out.span = merge_span(u.span, rp.span);
            }
            return true;
        }
        out.is_wildcard = false;
        out.expr        = parse_expr();
        out.span        = out.expr ? out.expr->span : start;
        return out.expr != nullptr;
    }

    bool parse_tensor_type(TensorTypeNode& out) {
        Token dt = expect(TokenKind::Ident, "Expected tensor element dtype (e.g. f32, f16, bf16, i32)", "E014",
                          "valid tensor dtypes are: f32, f16, bf16, i32, i64, q8_0, q4_0, q4_1, q5_0, q4_k, q6_k, iq4_xs");
        auto parsed_dt = parse_oom_dtype(dt.text);
        if (!parsed_dt.has_value()) {
            std::string hint = "use a valid dtype such as f32, f16, bf16, i32, i64, q8_0, q4_0, q4_k, or q6_k";
            if (dt.text == "float" || dt.text == "float32" || dt.text == "fp32") {
                hint = "use 'f32' instead of '" + dt.text + "' (e.g. f32[B, D])";
            } else if (dt.text == "float16" || dt.text == "fp16" || dt.text == "half") {
                hint = "use 'f16' instead of '" + dt.text + "'";
            } else if (dt.text == "int" || dt.text == "int32") {
                hint = "use 'i32' instead of '" + dt.text + "' (e.g. i32[B, L])";
            } else if (dt.text == "Tensor") {
                hint = ".oom writes tensor types directly as 'dtype[dims...]', e.g. 'f32[B, L, a.n_embd]'";
            }
            error(dt.span,
                  "Unknown tensor dtype '" + dt.text + "' (expected f32/f16/bf16/i32/i64/q8_0/q4_0/q4_k/q6_k)",
                  "E014",
                  "invalid dtype",
                  hint);
            out.dtype = DType::F32;
        } else {
            out.dtype = *parsed_dt;
        }
        out.dtype_text = dt.text;
        expect(TokenKind::LBracket, "Expected '[' for tensor shape dimensions after dtype '" + dt.text + "'", "E010",
               "specify tensor shape in brackets, e.g. " + dt.text + "[B, L, D]");
        if (!check(TokenKind::RBracket)) {
            do {
                if (check(TokenKind::RBracket)) break;
                if (check(TokenKind::DotDot)) {
                    Token dd = advance();
                    if (!out.dims.empty()) {
                        error(dd.span,
                              "Rank ellipsis '..' may only appear as the first dimension in a tensor type",
                              "E014",
                              "invalid '..' position",
                              "place '..' first to match zero or more leading dimensions, e.g. `" + dt.text + "[.., a.n_embd]`");
                    } else {
                        DimExpr de;
                        de.is_ellipsis = true;
                        de.span        = dd.span;
                        out.dims.push_back(std::move(de));
                    }
                } else {
                    DimExpr de;
                    if (parse_dim_expr(de)) {
                        out.dims.push_back(std::move(de));
                    }
                }
            } while (match(TokenKind::Comma));
        }
        Token rb = expect(TokenKind::RBracket, "Expected ']' to close tensor shape", "E010");
        out.span = merge_span(dt.span, rb.span);
        if (out.dims.empty()) {
            error(out.span,
                  "Tensor type '" + dt.text + "[]' must specify at least one dimension",
                  "E014",
                  "empty shape list",
                  "provide one or more dimensions (or '_' wildcard), e.g. " + dt.text + "[B, D]");
        }
        return !out.dims.empty();
    }

    WeightDecl parse_weight_decl() {
        WeightDecl wd;
        SourceSpan start = expect(TokenKind::KwWeight, "Expected 'weight'", "E010").span;
        Token nm = expect(TokenKind::Ident, "Expected weight identifier", "E010",
                          "example: weight w1(\"fc1.weight\"): f32[in_dim, hidden1];");
        wd.name      = nm.text;
        wd.name_span = nm.span;
        expect(TokenKind::LParen, "Expected '(' with tensor name expression after weight '" + wd.name + "'", "E010",
               "pass the checkpoint tensor name in parentheses, e.g. weight " + wd.name + "(\"fc1.weight\"): f32[...];");
        wd.tensor_name_expr = parse_expr();
        expect(TokenKind::RParen, "Expected ')' after tensor name", "E010");
        expect(TokenKind::Colon, "Expected ':' and tensor type after weight '" + wd.name + "'", "E010",
               "example: weight " + wd.name + "(\"...\"): f32[in_dim, out_dim];");
        parse_tensor_type(wd.type);

        while (true) {
            if (match(TokenKind::KwOptional)) {
                wd.is_optional = true;
            } else if (match(TokenKind::KwFrozen)) {
                wd.is_frozen = true;
            } else if (match(TokenKind::KwFallback)) {
                expect(TokenKind::LParen, "Expected '(' after 'fallback'", "E010",
                       "example: fallback(token_embd)");
                Token fb = expect(TokenKind::Ident, "Expected fallback weight identifier", "E010",
                                  "pass the identifier of another weight declared in 'fn arch'");
                wd.fallback_weight = fb.text;
                wd.fallback_span   = fb.span;
                expect(TokenKind::RParen, "Expected ')' after fallback weight", "E010");
            } else if (match(TokenKind::KwInit)) {
                expect(TokenKind::LParen, "Expected '(' after 'init'", "E015",
                       "example: init(he_normal)");
                Token in = expect(TokenKind::Ident,
                                  "Expected initializer name (he_normal|he_uniform|xavier_uniform|xavier_normal|zeros|ones|normal|uniform)", "E015");
                wd.has_init = true;
                if (in.text == "zeros")               wd.init_type = InitType::Zeros;
                else if (in.text == "ones")           wd.init_type = InitType::Ones;
                else if (in.text == "he_normal")      wd.init_type = InitType::HeNormal;
                else if (in.text == "he_uniform")     wd.init_type = InitType::HeUniform;
                else if (in.text == "xavier_uniform") wd.init_type = InitType::XavierUniform;
                else if (in.text == "xavier_normal")  wd.init_type = InitType::XavierNormal;
                else if (in.text == "normal")         wd.init_type = InitType::Normal;
                else if (in.text == "uniform")        wd.init_type = InitType::Uniform;
                else error(in.span,
                           "Unknown weight initializer '" + in.text + "'",
                           "E015",
                           "unrecognized initializer",
                           "use one of: he_normal, he_uniform, xavier_uniform, xavier_normal, zeros, ones, normal, uniform");
                expect(TokenKind::RParen, "Expected ')' after initializer", "E015");
            } else {
                break;
            }
        }
        Token sm = expect(TokenKind::Semi, "Expected ';' after weight declaration", "E010");
        wd.span = merge_span(start, sm.span);
        return wd;
    }

    PrefixDecl parse_prefix_decl() {
        PrefixDecl pd;
        SourceSpan start = expect(TokenKind::KwPrefix, "Expected 'prefix'", "E010").span;
        Token nm = expect(TokenKind::Ident, "Expected prefix identifier", "E010",
                          "example: prefix mlp(\"mlp.\");");
        pd.name      = nm.text;
        pd.name_span = nm.span;
        expect(TokenKind::LParen, "Expected '(' after prefix identifier", "E010");
        pd.prefix_expr = parse_expr();
        expect(TokenKind::RParen, "Expected ')' after prefix string", "E010");
        Token sm = expect(TokenKind::Semi, "Expected ';' after prefix declaration", "E010");
        pd.span = merge_span(start, sm.span);
        return pd;
    }

    StmtPtr parse_arch_stmt() {
        if (check(TokenKind::KwLet)) {
            return parse_let_stmt();
        }
        if (check(TokenKind::KwWeight)) {
            auto st = std::make_shared<Stmt>();
            st->kind        = Stmt::Kind::Weight;
            st->weight_decl = parse_weight_decl();
            st->span        = st->weight_decl.span;
            return st;
        }
        if (check(TokenKind::KwPrefix)) {
            auto st = std::make_shared<Stmt>();
            st->kind        = Stmt::Kind::Prefix;
            st->prefix_decl = parse_prefix_decl();
            st->span        = st->prefix_decl.span;
            return st;
        }
        if (check(TokenKind::KwCache)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::Cache;
            SourceSpan start = advance().span;
            Token nm = expect(TokenKind::Ident, "Expected cache identifier", "E010",
                              "example: cache k_cache: Append<f16>[0, kv_dim];");
            st->cache_decl.name      = nm.text;
            st->cache_decl.name_span = nm.span;
            expect(TokenKind::Colon, "Expected ':' after cache name", "E010");
            Token mode_tok = expect(TokenKind::Ident, "Expected cache mode ('Append', 'Ring', or 'Set')", "E015",
                                    "valid cache modes are Append (KV cache), Ring (sliding window), or Set (SSM state)");
            if (mode_tok.text == "Append")      st->cache_decl.mode = CacheMode::Append;
            else if (mode_tok.text == "Ring")   st->cache_decl.mode = CacheMode::Ring;
            else if (mode_tok.text == "Set")    st->cache_decl.mode = CacheMode::Set;
            else if (mode_tok.kind == TokenKind::Ident) {
                error(mode_tok.span,
                      "Unknown cache mode '" + mode_tok.text + "' (expected Append, Ring, or Set)",
                      "E015",
                      "invalid cache mode",
                      "use Append<f16>[0, dim], Ring<f16>[window, dim], or Set<f32>[1, dim]");
            }

            expect(TokenKind::Lt, "Expected '<dtype>' after cache mode", "E010",
                   "example: Append<f16>[0, kv_dim]");
            Token dt_tok = expect(TokenKind::Ident, "Expected cache dtype", "E014");
            auto dt = parse_oom_dtype(dt_tok.text);
            if (!dt.has_value()) {
                error(dt_tok.span,
                      "Unknown cache dtype '" + dt_tok.text + "'",
                      "E014",
                      "invalid cache dtype",
                      "use f16, bf16, f32, or i32 inside '<...>'");
            } else {
                st->cache_decl.dtype = *dt;
            }
            expect(TokenKind::Gt, "Expected '>' after cache dtype", "E010");
            expect(TokenKind::LBracket, "Expected '[length, feature_dim]' for cache declaration", "E010");
            st->cache_decl.len_expr = parse_expr();
            expect(TokenKind::Comma, "Expected ',' between cache length and feature_dim", "E010");
            parse_dim_expr(st->cache_decl.dim_expr);
            expect(TokenKind::RBracket, "Expected ']' after cache shape", "E010");
            Token sm = expect(TokenKind::Semi, "Expected ';' after cache declaration", "E010");
            st->cache_decl.span = merge_span(start, sm.span);
            st->span            = st->cache_decl.span;
            return st;
        }
        if (check(TokenKind::KwLayer)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::Layer;
            SourceSpan start = advance().span;
            Token nm = expect(TokenKind::Ident, "Expected layer group identifier", "E010",
                              "example: layer blk[n_layer](\"blk.{l}.\") { ... }");
            st->layer_decl.name      = nm.text;
            st->layer_decl.name_span = nm.span;
            expect(TokenKind::LBracket, "Expected '[count]' after layer identifier", "E010");
            st->layer_decl.count_expr = parse_expr();
            expect(TokenKind::RBracket, "Expected ']' after layer count", "E010");
            expect(TokenKind::LParen, "Expected '(prefix_pattern)' after layer count", "E010",
                   "pass the weight prefix template, e.g. (\"blk.{l}.\")");
            st->layer_decl.prefix_expr = parse_expr();
            expect(TokenKind::RParen, "Expected ')' after layer prefix pattern", "E010");
            expect(TokenKind::LBrace, "Expected '{' for layer block body", "E010");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (check(TokenKind::KwWeight)) {
                    st->layer_decl.weights.push_back(parse_weight_decl());
                } else if (check(TokenKind::KwPrefix)) {
                    st->layer_decl.prefixes.push_back(parse_prefix_decl());
                } else {
                    error(peek().span,
                          "Expected 'weight' or 'prefix' inside layer block, got " + describe_token(peek()),
                          "E010",
                          "only 'weight' and 'prefix' are allowed inside 'layer'",
                          "move 'let' or 'cache' declarations outside the 'layer { ... }' block");
                    sync_stmt();
                }
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close layer block", "E010");
            st->layer_decl.span = merge_span(start, rb.span);
            st->span            = st->layer_decl.span;
            return st;
        }
        error(peek().span,
              "Unexpected token " + describe_token(peek()) + " inside 'fn arch'",
              "E010",
              "invalid statement in 'fn arch'",
              "allowed statements in 'fn arch' are: let, weight, prefix, cache, and layer");
        sync_stmt();
        return nullptr;
    }

    StmtPtr parse_let_stmt() {
        auto st = std::make_shared<Stmt>();
        SourceSpan start = expect(TokenKind::KwLet, "Expected 'let'", "E010").span;

        // Multi-output tuple destructuring: let (a, b, ...) = expr;
        if (match(TokenKind::LParen)) {
            st->kind = Stmt::Kind::TupleLet;
            do {
                Token tn = expect(TokenKind::Ident, "Expected identifier in tuple binding", "E010");
                st->tuple_names.push_back(tn.text);
                st->tuple_spans.push_back(tn.span);
            } while (match(TokenKind::Comma));
            expect(TokenKind::RParen, "Expected ')' in tuple binding", "E010");
            expect(TokenKind::Eq, "Expected '=' in tuple binding", "E010");
            st->expr = parse_expr();
            Token sm = expect(TokenKind::Semi, "Expected ';' after tuple let statement", "E010");
            st->span = merge_span(start, sm.span);
            return st;
        }

        st->kind   = Stmt::Kind::Let;
        st->is_mut = match(TokenKind::KwMut);
        Token nm   = expect(TokenKind::Ident, "Expected variable name after 'let'", "E010");
        st->name      = nm.text;
        st->name_span = nm.span;
        if (match(TokenKind::Colon)) {
            if (check(TokenKind::Ident) && is_scalar_or_spec_type_name(peek().text) && !check(TokenKind::LBracket, 1)) {
                Token ty = advance();
                st->scalar_type_ann  = ty.text;
                st->scalar_type_span = ty.span;
            } else {
                TensorTypeNode tt;
                if (parse_tensor_type(tt)) {
                    st->type_ann = std::move(tt);
                }
            }
        }
        expect(TokenKind::Eq, "Expected '=' in let binding", "E010");
        st->expr = parse_expr();
        Token sm = expect(TokenKind::Semi, "Expected ';' after let statement", "E010");
        st->span = merge_span(start, sm.span);
        return st;
    }

    StmtPtr parse_fwd_stmt() {
        if (check(TokenKind::KwLet)) return parse_let_stmt();

        if (check(TokenKind::KwReturn)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::Return;
            SourceSpan start = advance().span;
            st->expr = parse_expr();
            Token sm = expect(TokenKind::Semi, "Expected ';' after return expression", "E010");
            st->span = merge_span(start, sm.span);
            return st;
        }

        if (check(TokenKind::KwFor)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::For;
            SourceSpan start = advance().span;
            Token var = expect(TokenKind::Ident, "Expected loop variable after 'for'", "E010",
                               "example: for l in 0..a.n_layer { ... }");
            st->name      = var.text;
            st->name_span = var.span;
            expect(TokenKind::KwIn, "Expected 'in' after loop variable", "E010",
                   "example: for l in 0..a.n_layer { ... }");
            st->range_start = parse_expr();
            expect(TokenKind::DotDot, "Expected '..' range operator in for loop", "E010",
                   "use half-open range 'start..end', e.g. 0..a.n_layer");
            st->range_end = parse_expr();
            expect(TokenKind::LBrace, "Expected '{' to open for loop body", "E010");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (auto sub = parse_fwd_stmt()) st->body.push_back(std::move(sub));
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close for loop", "E010");
            st->span = merge_span(start, rb.span);
            return st;
        }

        if (check(TokenKind::KwIf)) {
            return parse_if_stmt();
        }

        if (check(TokenKind::KwWeight) || check(TokenKind::KwCache) ||
            check(TokenKind::KwLayer) || check(TokenKind::KwPrefix)) {
            Token kw = peek();
            error(kw.span,
                  "Declaration '" + kw.text + "' is only allowed inside 'fn arch', not here",
                  "E028",
                  "arch-only declaration",
                  "move this '" + kw.text + "' declaration into 'fn arch(cfg: Config) -> Arch'");
            sync_stmt();
            return nullptr;
        }

        // Assignment `x = expr;`
        if (check(TokenKind::Ident) && check(TokenKind::Eq, 1)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::Assign;
            Token nm = advance();
            st->name      = nm.text;
            st->name_span = nm.span;
            advance(); // '='
            st->expr = parse_expr();
            Token sm = expect(TokenKind::Semi, "Expected ';' after assignment", "E010");
            st->span = merge_span(nm.span, sm.span);
            return st;
        }

        // Expression statement (e.g. `branch >> hc_inject(hyper, inj_w);`)
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::ExprStmt;
        SourceSpan start = peek().span;
        st->expr = parse_expr();
        Token sm = expect(TokenKind::Semi, "Expected ';' after expression", "E010");
        st->span = merge_span(start, sm.span);
        return st;
    }

    StmtPtr parse_if_stmt() {
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::If;
        SourceSpan start = expect(TokenKind::KwIf, "Expected 'if'", "E010").span;
        st->expr = parse_expr();
        expect(TokenKind::LBrace, "Expected '{' after if condition", "E010");
        while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
            if (auto sub = parse_fwd_stmt()) st->body.push_back(std::move(sub));
        }
        Token end_tok = expect(TokenKind::RBrace, "Expected '}' to close if block", "E010");
        if (match(TokenKind::KwElse)) {
            if (check(TokenKind::KwIf)) {
                auto elif = parse_if_stmt();
                end_tok.span = elif->span;
                st->else_body.push_back(std::move(elif));
            } else {
                expect(TokenKind::LBrace, "Expected '{' after 'else'", "E010");
                while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                    if (auto sub = parse_fwd_stmt()) st->else_body.push_back(std::move(sub));
                }
                end_tok = expect(TokenKind::RBrace, "Expected '}' to close else block", "E010");
            }
        }
        st->span = merge_span(start, end_tok.span);
        return st;
    }

    // Precedence hierarchy:
    // ternary (? :) -> or (||) -> and (&&) -> eq (== !=) -> cmp (< <= > >=)
    // -> add (+ -) -> mul (* / %) -> pipe (>>) -> unary (! -) -> postfix (. () []) -> primary
    ExprPtr parse_expr() {
        return parse_ternary();
    }

    ExprPtr parse_pipe() {
        ExprPtr lhs = parse_unary();
        while (match(TokenKind::Pipe)) {
            ExprPtr rhs = parse_postfix();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Pipe;
            node->op   = TokenKind::Pipe;
            node->lhs  = std::move(lhs);
            node->rhs  = std::move(rhs);
            node->span = (node->lhs && node->rhs) ? merge_span(node->lhs->span, node->rhs->span) : peek().span;
            lhs = std::move(node);
        }
        return lhs;
    }

    ExprPtr parse_ternary() {
        ExprPtr c = parse_or();
        if (match(TokenKind::Question)) {
            ExprPtr t = parse_expr();
            expect(TokenKind::Colon, "Expected ':' in ternary expression", "E010",
                   "ternary syntax is 'cond ? then_expr : else_expr'");
            ExprPtr f = parse_ternary();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Ternary;
            node->cond = std::move(c);
            node->lhs  = std::move(t);
            node->rhs  = std::move(f);
            node->span = (node->cond && node->rhs) ? merge_span(node->cond->span, node->rhs->span) : peek().span;
            return node;
        }
        return c;
    }

    ExprPtr parse_or() {
        ExprPtr lhs = parse_and();
        while (check(TokenKind::BarBar)) {
            Token op = advance();
            ExprPtr rhs = parse_and();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op   = op.kind;
            node->lhs  = std::move(lhs);
            node->rhs  = std::move(rhs);
            node->span = (node->lhs && node->rhs) ? merge_span(node->lhs->span, node->rhs->span) : op.span;
            lhs = std::move(node);
        }
        return lhs;
    }

    ExprPtr parse_and() {
        ExprPtr lhs = parse_eq();
        while (check(TokenKind::AmpAmp)) {
            Token op = advance();
            ExprPtr rhs = parse_eq();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op   = op.kind;
            node->lhs  = std::move(lhs);
            node->rhs  = std::move(rhs);
            node->span = (node->lhs && node->rhs) ? merge_span(node->lhs->span, node->rhs->span) : op.span;
            lhs = std::move(node);
        }
        return lhs;
    }

    ExprPtr parse_eq() {
        ExprPtr lhs = parse_cmp();
        while (check(TokenKind::EqEq) || check(TokenKind::BangEq)) {
            Token op = advance();
            ExprPtr rhs = parse_cmp();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op   = op.kind;
            node->lhs  = std::move(lhs);
            node->rhs  = std::move(rhs);
            node->span = (node->lhs && node->rhs) ? merge_span(node->lhs->span, node->rhs->span) : op.span;
            lhs = std::move(node);
        }
        return lhs;
    }

    ExprPtr parse_cmp() {
        ExprPtr lhs = parse_add();
        while (check(TokenKind::Lt) || check(TokenKind::LtEq) || check(TokenKind::Gt) || check(TokenKind::GtEq)) {
            Token op = advance();
            ExprPtr rhs = parse_add();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op   = op.kind;
            node->lhs  = std::move(lhs);
            node->rhs  = std::move(rhs);
            node->span = (node->lhs && node->rhs) ? merge_span(node->lhs->span, node->rhs->span) : op.span;
            lhs = std::move(node);
        }
        return lhs;
    }

    ExprPtr parse_add() {
        ExprPtr lhs = parse_mul();
        while (check(TokenKind::Plus) || check(TokenKind::Minus)) {
            Token op = advance();
            ExprPtr rhs = parse_mul();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op   = op.kind;
            node->lhs  = std::move(lhs);
            node->rhs  = std::move(rhs);
            node->span = (node->lhs && node->rhs) ? merge_span(node->lhs->span, node->rhs->span) : op.span;
            lhs = std::move(node);
        }
        return lhs;
    }

    ExprPtr parse_mul() {
        ExprPtr lhs = parse_pipe();
        while (check(TokenKind::Star) || check(TokenKind::Slash) || check(TokenKind::Percent)) {
            Token op = advance();
            ExprPtr rhs = parse_pipe();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op   = op.kind;
            node->lhs  = std::move(lhs);
            node->rhs  = std::move(rhs);
            node->span = (node->lhs && node->rhs) ? merge_span(node->lhs->span, node->rhs->span) : op.span;
            lhs = std::move(node);
        }
        return lhs;
    }

    ExprPtr parse_unary() {
        if (check(TokenKind::Minus) || check(TokenKind::Bang)) {
            Token op = advance();
            ExprPtr sub = parse_unary();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Unary;
            node->op   = op.kind;
            node->lhs  = std::move(sub);
            node->span = node->lhs ? merge_span(op.span, node->lhs->span) : op.span;
            return node;
        }
        return parse_postfix();
    }

    ExprPtr parse_postfix() {
        ExprPtr cur = parse_primary();
        while (cur) {
            if (check(TokenKind::Dot)) {
                Token dot = advance();
                if (check(TokenKind::Ident) && peek().span.line == dot.span.end_line) {
                    Token field = advance();
                    auto node = std::make_shared<Expr>();
                    node->kind    = Expr::Kind::Member;
                    node->lhs     = std::move(cur);
                    node->str_val = field.text;
                    node->span    = merge_span(node->lhs->span, field.span);
                    cur = std::move(node);
                } else {
                    error(dot.span,
                          "Expected member name after '.'",
                          "E010",
                          "incomplete member access",
                          "type a member identifier after '.'");
                    auto node = std::make_shared<Expr>();
                    node->kind    = Expr::Kind::Member;
                    node->lhs     = std::move(cur);
                    node->str_val = "";
                    node->span    = merge_span(node->lhs->span, dot.span);
                    cur = std::move(node);
                    break;
                }
            } else if (match(TokenKind::LBracket)) {
                ExprPtr idx = parse_expr();
                Token rb = expect(TokenKind::RBracket, "Expected ']' after index expression", "E010");
                auto node = std::make_shared<Expr>();
                node->kind = Expr::Kind::Index;
                node->lhs  = std::move(cur);
                node->rhs  = std::move(idx);
                node->span = merge_span(node->lhs->span, rb.span);
                cur = std::move(node);
            } else if (match(TokenKind::LParen)) {
                auto node = std::make_shared<Expr>();
                node->kind = Expr::Kind::Call;
                if (cur->kind == Expr::Kind::Ident) {
                    node->str_val = cur->str_val;
                    node->lhs     = std::move(cur);
                } else {
                    node->lhs = std::move(cur);
                }
                if (!check(TokenKind::RParen)) {
                    do {
                        if (check(TokenKind::RParen)) break; // allow trailing comma in multi-line calls
                        NamedArg arg;
                        const TokenKind k0 = peek().kind;
                        const bool is_arg_key =
                            (k0 == TokenKind::Ident || k0 == TokenKind::KwPrefix || k0 == TokenKind::KwLayer ||
                             k0 == TokenKind::KwWeight || k0 == TokenKind::KwCache || k0 == TokenKind::KwInit ||
                             k0 == TokenKind::KwFallback || k0 == TokenKind::KwOptional || k0 == TokenKind::KwFrozen);
                        if (is_arg_key && check(TokenKind::Eq, 1)) {
                            Token kn = advance();
                            advance(); // '='
                            arg.name      = kn.text;
                            arg.name_span = kn.span;
                            arg.value     = parse_expr();
                        } else {
                            arg.value = parse_expr();
                        }
                        node->args.push_back(std::move(arg));
                    } while (match(TokenKind::Comma));
                }
                Token rp = expect(TokenKind::RParen, "Expected ')' after call arguments", "E010");
                node->span = merge_span(node->lhs->span, rp.span);
                cur = std::move(node);
            } else {
                break;
            }
        }
        return cur;
    }

    ExprPtr parse_primary() {
        const Token& t = peek();
        if (t.kind == TokenKind::IntLit) {
            advance();
            auto node = std::make_shared<Expr>();
            node->kind    = Expr::Kind::IntLit;
            node->int_val = std::strtoll(t.text.c_str(), nullptr, 10);
            node->str_val = t.text;
            node->span    = t.span;
            return node;
        }
        if (t.kind == TokenKind::FloatLit) {
            advance();
            auto node = std::make_shared<Expr>();
            node->kind      = Expr::Kind::FloatLit;
            node->float_val = std::strtod(t.text.c_str(), nullptr);
            node->str_val   = t.text;
            node->span      = t.span;
            return node;
        }
        if (t.kind == TokenKind::KwTrue || t.kind == TokenKind::KwFalse) {
            advance();
            auto node = std::make_shared<Expr>();
            node->kind     = Expr::Kind::BoolLit;
            node->bool_val = (t.kind == TokenKind::KwTrue);
            node->str_val  = t.text;
            node->span     = t.span;
            return node;
        }
        if (t.kind == TokenKind::StringLit) {
            advance();
            auto node = std::make_shared<Expr>();
            node->kind    = Expr::Kind::StringLit;
            node->str_val = t.text;
            node->span    = t.span;
            return node;
        }
        if (t.kind == TokenKind::Ident) {
            advance();
            auto node = std::make_shared<Expr>();
            node->kind    = Expr::Kind::Ident;
            node->str_val = t.text;
            node->span    = t.span;
            return node;
        }
        if (match(TokenKind::LParen)) {
            ExprPtr inner = parse_expr();
            expect(TokenKind::RParen, "Expected ')' after parenthesized expression", "E010");
            return inner;
        }
        if (match(TokenKind::LBracket)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::ListLit;
            SourceSpan start = t.span;
            if (!check(TokenKind::RBracket)) {
                do {
                    if (check(TokenKind::RBracket)) break; // allow trailing comma
                    node->elements.push_back(parse_expr());
                } while (match(TokenKind::Comma));
            }
            Token rb = expect(TokenKind::RBracket, "Expected ']' after list literal", "E010");
            node->span = merge_span(start, rb.span);
            return node;
        }

        error(t.span,
              "Unexpected token " + describe_token(t) + " where an expression was expected",
              "E010",
              "expected an expression",
              "provide a variable, literal, parenthesized expression, or function call here");
        advance();
        return nullptr;
    }

    const std::vector<Token>& toks_;
    std::vector<Diagnostic>&  diags_;
    size_t                    pos_       = 0;
    bool                      has_error_ = false;
};

} // namespace

bool parse_oom(const std::string& source, OomModule& out_mod, std::vector<Diagnostic>& out_diags) {
    out_mod = OomModule{};
    auto toks = tokenize(source, out_diags);
    const size_t lex_errs = out_diags.size();
    Parser p(toks, out_diags);
    bool ok = p.parse_module(out_mod);
    return ok && lex_errs == 0;
}

void register_virtual_oom_file(const std::string& virtual_path, std::string source) {
    std::lock_guard<std::mutex> lk(virtual_oom_mutex());
    virtual_oom_files()[normalize_virtual_path(virtual_path)] = std::move(source);
}

void unregister_virtual_oom_file(const std::string& virtual_path) {
    std::lock_guard<std::mutex> lk(virtual_oom_mutex());
    virtual_oom_files().erase(normalize_virtual_path(virtual_path));
}

ScopedVirtualOomOverlay::ScopedVirtualOomOverlay(const std::unordered_map<std::string, std::string>* files)
    : prev_(g_scoped_virtual_overlay) {
    g_scoped_virtual_overlay = files;
}

ScopedVirtualOomOverlay::~ScopedVirtualOomOverlay() {
    g_scoped_virtual_overlay = prev_;
}

bool resolve_oom_import(const std::string& import_path,
                        const std::string& base_dir,
                        std::string&       out_source,
                        std::string&       out_resolved_id,
                        std::string*       out_disk_path) {
    namespace fs = std::filesystem;
    if (import_path.empty()) return false;

    const fs::path raw_p(import_path);
    const std::string norm_virt = normalize_virtual_path(import_path);

    // 0. Session-scoped virtual file overlay (used by OomLspSession / Browser WASM VFS)
    if (g_scoped_virtual_overlay && !g_scoped_virtual_overlay->empty()) {
        std::vector<std::string> candidates;
        if (!base_dir.empty()) {
            std::string rel = normalize_virtual_path((fs::path(base_dir) / raw_p).lexically_normal().string());
            candidates.push_back(rel);
            candidates.push_back(strip_leading_slashes(rel));
        }
        // If base_dir is under a `/workspace` root, also try resolving relative to `/workspace`
        if (base_dir == "/workspace" || base_dir.rfind("/workspace/", 0) == 0 ||
            base_dir == "workspace" || base_dir.rfind("workspace/", 0) == 0) {
            std::string ws_rel = normalize_virtual_path((fs::path("/workspace") / raw_p).lexically_normal().string());
            candidates.push_back(ws_rel);
            candidates.push_back(strip_leading_slashes(ws_rel));
        }
        candidates.push_back(norm_virt);
        candidates.push_back(strip_leading_slashes(norm_virt));
        if (!norm_virt.empty() && norm_virt.front() != '/') {
            candidates.push_back("/" + norm_virt);
            candidates.push_back("arch/" + norm_virt);
            candidates.push_back("/arch/" + norm_virt);
        }
        if (norm_virt.rfind("arch/", 0) == 0) {
            std::string no_arch = norm_virt.substr(5);
            candidates.push_back(no_arch);
            candidates.push_back("/" + no_arch);
        }
        for (const auto& cand : candidates) {
            auto it = g_scoped_virtual_overlay->find(cand);
            if (it != g_scoped_virtual_overlay->end()) {
                out_source      = it->second;
                out_resolved_id = "vfs://" + strip_leading_slashes(cand);
                if (out_disk_path) *out_disk_path = "vfs:///" + strip_leading_slashes(cand);
                return true;
            }
        }
    }

    // 1. Absolute path on disk
    if (raw_p.is_absolute()) {
        std::string src;
        if (read_disk_file(raw_p, src)) {
            std::string norm = raw_p.lexically_normal().string();
            out_source      = std::move(src);
            out_resolved_id = norm;
            if (out_disk_path) *out_disk_path = norm;
            return true;
        }
    }

    // 2. Relative to importing file's base_dir on disk
    if (!base_dir.empty()) {
        fs::path cand = (fs::path(base_dir) / raw_p).lexically_normal();
        std::string src;
        if (read_disk_file(cand, src)) {
            std::string norm = cand.string();
            out_source      = std::move(src);
            out_resolved_id = norm;
            if (out_disk_path) *out_disk_path = norm;
            return true;
        }
    }

    // 3. Embedded / test virtual .oom file registry
    {
        std::lock_guard<std::mutex> lk(virtual_oom_mutex());
        auto& vfiles = virtual_oom_files();
        std::string matched_key;
        auto it = vfiles.find(norm_virt);
        if (it != vfiles.end()) {
            matched_key = norm_virt;
        } else if (norm_virt.rfind("arch/", 0) == 0) {
            std::string stripped = norm_virt.substr(5);
            it = vfiles.find(stripped);
            if (it != vfiles.end()) matched_key = stripped;
        }
        if (it != vfiles.end()) {
            out_source      = it->second;
            out_resolved_id = "virtual://" + matched_key;
            if (out_disk_path) {
                std::error_code ec;
                fs::path arch_cand = fs::path("arch") / matched_key;
                fs::path direct_cand(norm_virt);
                if (fs::is_regular_file(arch_cand, ec)) {
                    *out_disk_path = fs::weakly_canonical(arch_cand, ec).string();
                } else if (fs::is_regular_file(direct_cand, ec)) {
                    *out_disk_path = fs::weakly_canonical(direct_cand, ec).string();
                } else {
                    *out_disk_path = "virtual://" + matched_key;
                }
            }
            return true;
        }
    }

    // 4. Fallback to workspace-relative path or local `arch/<import_path>` on disk
    {
        std::vector<fs::path> disk_cands = {
            raw_p.lexically_normal(),
            (fs::path("arch") / raw_p).lexically_normal(),
        };
        if (norm_virt.rfind("arch/", 0) == 0) {
            disk_cands.push_back((fs::path("arch") / norm_virt.substr(5)).lexically_normal());
        }
        for (const auto& cand : disk_cands) {
            std::string src;
            if (read_disk_file(cand, src)) {
                std::error_code ec;
                std::string norm = fs::weakly_canonical(cand, ec).string();
                if (norm.empty()) norm = cand.string();
                out_source      = std::move(src);
                out_resolved_id = norm;
                if (out_disk_path) *out_disk_path = norm;
                return true;
            }
        }
    }

    return false;
}

} // namespace llmoo::oom
