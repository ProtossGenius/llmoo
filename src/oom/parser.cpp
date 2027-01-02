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
           s == "MoeSchedule" || s == "ServingSchedule" || s == "ComputeSchedule" ||
           s == "Request" || s == "State" || s == "Response" || s == "bytes" || s == "dict" || s == "tensor" ||
           s == "int" || s == "float" || s == "bool" || s == "string" || s == "Config" || s == "Arch";
}

std::string expand_tilde_env(const std::string& p) {
    if (p.empty() || p[0] != '~') return p;
    if (p.size() > 1 && p[1] != '/' && p[1] != '\\') return p;
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') home = std::getenv("USERPROFILE");
    if (!home || home[0] == '\0') return p;
    return std::string(home) + p.substr(1);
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
        int top_item_idx       = 0;
        int use_item_idx       = -1;
        int arch_fn_item_idx   = -1;
        int first_other_fn_idx = -1;

        while (!check(TokenKind::Eof)) {
            if (check(TokenKind::At)) {
                const bool was_use = mod.has_use_directive;
                const size_t prev_opt_cnt = mod.optimize_fns.size();
                parse_top_attr(mod);
                if (!was_use && mod.has_use_directive && !mod.use_inside_arch) {
                    use_item_idx = top_item_idx;
                }
                if (mod.optimize_fns.size() > prev_opt_cnt && first_other_fn_idx < 0) {
                    first_other_fn_idx = top_item_idx;
                }
                ++top_item_idx;
            } else if (check(TokenKind::KwImport)) {
                parse_import_decl(mod);
                ++top_item_idx;
            } else if (check(TokenKind::KwImportCpp)) {
                parse_importcpp_decl(mod);
                ++top_item_idx;
            } else if (check(TokenKind::Ident) && peek().text == "weights") {
                parse_weights_bind_decl(mod);
                ++top_item_idx;
            } else if (check(TokenKind::Ident) && peek().text == "module") {
                parse_module_inst_decl(mod);
                ++top_item_idx;
            } else if (check(TokenKind::KwFn)) {
                const bool had_arch = mod.arch_fn.present;
                parse_top_fn(mod);
                if (!had_arch && mod.arch_fn.present) {
                    arch_fn_item_idx = top_item_idx;
                } else if (first_other_fn_idx < 0) {
                    first_other_fn_idx = top_item_idx;
                }
                ++top_item_idx;
            } else {
                error(peek().span,
                      "Expected '@arch(...)', '@pipeline(...)', '@service(...)', '@bundle(...)', '@config(...)', '@use(...)', '@optimize(...)', 'import', 'importcpp', 'weights', 'module', or 'fn ...' at top level, got " +
                          describe_token(peek()),
                      "E011",
                      "unexpected top-level item",
                      "top-level declarations in .oom must be @arch/@pipeline/@service/@bundle/@config/@use/@optimize, import, importcpp, weights, module, or fn declarations");
                advance();
            }
        }

        // Strict @use(...) placement validation (E055):
        // ONLY permitted directly above `fn arch`, or at top-level right before `fn forward`/`fn train`/helper/EOF
        // when `fn arch` hasn't been written yet (no `import`, `@arch`, or `@config` allowed after `@use`).
        if (mod.has_use_directive) {
            const std::string use_repr = mod.use_from_forward
                                             ? "@use(forward)"
                                             : ("@use(\"" + mod.use_model_path + "\")");
            if (mod.use_inside_arch) {
                mod.use_valid_placement = false;
                mod.use_placement_error =
                    "'@use(...)' is not allowed inside 'fn arch { ... }'; place it directly above 'fn arch'";
                error(mod.use_attr_span,
                      mod.use_placement_error,
                      "E055",
                      "invalid @use placement inside fn arch",
                      "move `" + use_repr + "` to the line directly above `fn arch(cfg: Config) -> Arch {`");
            } else if (mod.arch_fn.present) {
                if (use_item_idx < 0 || use_item_idx + 1 != arch_fn_item_idx) {
                    mod.use_valid_placement = false;
                    mod.use_placement_error =
                        "'@use(...)' must be placed directly above 'fn arch' (with no 'import', '@arch', '@config', or other function in between)";
                    error(mod.use_attr_span,
                          mod.use_placement_error,
                          "E055",
                          "@use must be immediately above fn arch",
                          "move `" + use_repr + "` to the line directly above `fn arch(cfg: Config) -> Arch {`");
                }
            } else {
                const bool after_fn = (first_other_fn_idx >= 0 && first_other_fn_idx < use_item_idx);
                const bool ok_no_arch =
                    (use_item_idx >= 0) && !after_fn &&
                    ((use_item_idx + 1 == top_item_idx) ||
                     (first_other_fn_idx >= 0 && use_item_idx + 1 == first_other_fn_idx));
                if (!ok_no_arch) {
                    mod.use_valid_placement = false;
                    mod.use_placement_error =
                        "'@use(...)' must be placed directly above 'fn arch' (or right before 'fn forward' / EOF when 'fn arch' is omitted, with no 'import', '@arch', or '@config' after it)";
                    error(mod.use_attr_span,
                          mod.use_placement_error,
                          "E055",
                          "invalid @use placement",
                          "place `" + use_repr + "` after `@arch(...)`, `@config(...)`, and `import` declarations, directly above `fn arch` or `fn forward`");
                }
            }
        }
        return !has_error_;
    }

private:
    void parse_use_attr_args(OomModule& mod, const SourceSpan& start, bool inside_arch) {
        expect(TokenKind::LParen, "Expected '(' after '@use'", "E010",
               "example: @use(\"models/qwen2.5-0.5b-instruct-q8_0.gguf\") or @use(forward)");
        bool  is_forward = false;
        Token path_tok;
        if (check(TokenKind::Ident) && peek().text == "forward") {
            path_tok   = advance();
            is_forward = true;
        } else {
            path_tok = expect(TokenKind::StringLit,
                              "Expected model path string or 'forward' inside @use(...)",
                              "E010",
                              "pass a quoted model file path (e.g. @use(\"models/model.gguf\")) or @use(forward)");
        }
        Token rp = expect(TokenKind::RParen, "Expected ')' to close @use(...)", "E010",
                          "add closing ')' after the @use argument");
        SourceSpan end = (rp.kind == TokenKind::RParen) ? rp.span : path_tok.span;
        if (check(TokenKind::Semi)) {
            end = advance().span;
        }
        if (mod.has_use_directive) {
            error(merge_span(start, end),
                  "Duplicate '@use(...)' directive (only one '@use' directive is supported per .oom file)",
                  "E012",
                  "duplicate @use directive",
                  "keep a single '@use(\"...\")' or '@use(forward)' directive to synthesize 'fn arch'");
            return;
        }
        mod.has_use_directive = true;
        mod.use_from_forward  = is_forward;
        mod.use_inside_arch   = inside_arch;
        mod.use_model_path    = is_forward ? "forward" : path_tok.text;
        mod.use_attr_span     = merge_span(start, end);
        mod.use_path_span     = path_tok.span;
    }

    void parse_optimize_fn(OomModule& mod, const SourceSpan& at_start) {
        OptimizeFn opt;
        expect(TokenKind::LParen, "Expected '(' after '@optimize'", "E010",
               "example: @optimize(custom_moe) or @optimize(forward)");
        Token tgt;
        if (check(TokenKind::Ident) || check(TokenKind::StringLit)) {
            tgt = advance();
        } else {
            tgt = expect(TokenKind::Ident, "Expected target function name inside @optimize(...)", "E010",
                         "pass 'forward' or a helper function name, e.g. @optimize(custom_moe)");
        }
        opt.target_fn      = tgt.text;
        opt.target_fn_span = tgt.span;
        Token rp = expect(TokenKind::RParen, "Expected ')' to close @optimize(...)", "E010",
                          "add closing ')' after target function name");
        opt.attr_span = merge_span(at_start, (rp.kind == TokenKind::RParen) ? rp.span : tgt.span);

        if (!check(TokenKind::KwFn)) {
            error(peek().span,
                  "'@optimize(" + opt.target_fn + ")' must be placed directly above an optimization schedule function 'fn ...'",
                  "E011",
                  "expected 'fn' after '@optimize(...)'",
                  "write `fn opt_" + opt.target_fn + "(s: " +
                      (opt.target_fn == "forward" ? "ServingSchedule, a: Arch" : "MoeSchedule") + ") { ... }` directly below");
            return;
        }

        advance(); // consume 'fn'
        Token fn_name = expect(TokenKind::Ident, "Expected schedule function name after 'fn'", "E011",
                               "example: fn opt_moe(s: MoeSchedule) { ... }");
        opt.name      = fn_name.text;
        opt.name_span = fn_name.span;

        expect(TokenKind::LParen, "Expected '(' after schedule function name", "E016");
        bool saw_moe_sched     = false;
        bool saw_serving_sched = false;
        bool saw_compute_sched = false;
        if (!check(TokenKind::RParen)) {
            do {
                if (check(TokenKind::RParen)) break;
                OptimizeParam op;
                Token pn = expect(TokenKind::Ident, "Expected parameter name in '@optimize' function", "E016");
                op.name      = pn.text;
                op.name_span = pn.span;
                expect(TokenKind::Colon,
                       "Expected ':' and schedule type ('MoeSchedule', 'ComputeSchedule', 'ServingSchedule', or 'Arch') on parameter '" + pn.text + "'",
                       "E016",
                       "example: fn tune_local(s: ComputeSchedule, a: Arch) { ... }");
                Token ty = expect(TokenKind::Ident,
                                  "Expected parameter type 'MoeSchedule', 'ComputeSchedule', 'ServingSchedule', or 'Arch'", "E016");
                op.type_name = ty.text;
                op.type_span = ty.span;
                if (ty.text == "MoeSchedule") {
                    op.kind       = OptimizeParam::Kind::MoeSchedule;
                    saw_moe_sched = true;
                } else if (ty.text == "ServingSchedule") {
                    op.kind           = OptimizeParam::Kind::ServingSchedule;
                    saw_serving_sched = true;
                } else if (ty.text == "ComputeSchedule") {
                    op.kind           = OptimizeParam::Kind::ComputeSchedule;
                    saw_compute_sched = true;
                } else if (ty.text == "Arch") {
                    op.kind = OptimizeParam::Kind::Arch;
                } else {
                    op.kind = OptimizeParam::Kind::Unknown;
                }
                op.span = merge_span(pn.span, ty.span);
                opt.params.push_back(std::move(op));
            } while (match(TokenKind::Comma));
        }
        expect(TokenKind::RParen, "Expected ')' after '@optimize' function parameters", "E016");

        if (saw_compute_sched) {
            opt.schedule_kind = ScheduleKind::Compute;
        } else if (saw_serving_sched) {
            opt.schedule_kind = ScheduleKind::Serving;
        } else if (saw_moe_sched) {
            opt.schedule_kind = ScheduleKind::Moe;
        } else {
            opt.schedule_kind = (opt.target_fn == "forward") ? ScheduleKind::Compute : ScheduleKind::Moe;
        }

        expect(TokenKind::LBrace, "Expected '{' to start '@optimize' function body", "E010");
        while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
            if (auto st = parse_fwd_stmt()) {
                opt.body.push_back(std::move(st));
            }
        }
        Token rb = expect(TokenKind::RBrace, "Expected '}' to close '@optimize' function", "E010");
        opt.span = merge_span(at_start, rb.span);
        mod.optimize_fns.push_back(std::move(opt));
    }

    void parse_config_attr(OomModule& mod, const SourceSpan& start) {
        Token lp = expect(TokenKind::LParen, "Expected '(' after '@config'", "E010",
                          "example: @config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")");
        if (lp.kind != TokenKind::LParen) return;

        if (check(TokenKind::RParen)) {
            Token rp = advance();
            SourceSpan end = rp.span;
            if (check(TokenKind::Semi)) end = advance().span;
            error(merge_span(start, end),
                  "Missing arguments in '@config(...)' (expected key 'llm_end_flag' and at least one string literal)",
                  "E010",
                  "missing @config key and values",
                  "example: @config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")");
            return;
        }

        ConfigDirective cd;
        Token key_tok;
        if (check(TokenKind::Ident) || check(TokenKind::StringLit)) {
            key_tok     = advance();
            cd.key      = key_tok.text;
            cd.key_span = key_tok.span;
        } else {
            Token bad = advance();
            error(bad.span,
                  "Expected config key identifier (e.g. 'llm_end_flag') as first argument to '@config(...)', got " +
                      describe_token(bad),
                  "E010",
                  "invalid @config key",
                  "example: @config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")");
            while (!check(TokenKind::RParen) && !check(TokenKind::Eof)) advance();
            if (check(TokenKind::RParen)) advance();
            if (check(TokenKind::Semi)) advance();
            return;
        }

        const bool known_key = (cd.key == "llm_end_flag" ||
                                cd.key == "encoder_plugin" ||
                                cd.key == "decoder_plugin");
        if (!known_key) {
            error(cd.key_span,
                  "Unknown @config key '" + cd.key +
                      "' (supported keys: 'llm_end_flag', 'encoder_plugin', 'decoder_plugin')",
                  "E011",
                  "unrecognized @config key",
                  "replace '" + cd.key + "' with 'llm_end_flag', 'encoder_plugin', or 'decoder_plugin'");
        }

        if (!match(TokenKind::Comma)) {
            if (check(TokenKind::RParen)) {
                Token rp = advance();
                SourceSpan end = rp.span;
                if (check(TokenKind::Semi)) end = advance().span;
                if (known_key) {
                    error(merge_span(start, end),
                          "Missing value(s) in '@config(" + cd.key + ")' (expected at least one string literal)",
                          "E010",
                          "expected ',' and at least one string literal value",
                          "example: @config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")");
                }
                return;
            }
            expect(TokenKind::Comma,
                   "Expected ',' after @config key '" + cd.key + "'",
                   "E010",
                   "example: @config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")");
        }

        bool saw_any_value_tok = false;
        while (!check(TokenKind::RParen) && !check(TokenKind::Eof)) {
            saw_any_value_tok = true;
            if (check(TokenKind::StringLit)) {
                Token v = advance();
                if (v.text.empty()) {
                    error(v.span,
                          "Empty string literal is not allowed in '@config(" + cd.key + ", ...)'",
                          "E010",
                          "empty stop flag string",
                          "provide a non-empty stop token or sequence, e.g. \"<end_of_turn>\"");
                } else {
                    cd.str_values.push_back(v.text);
                    cd.value_spans.push_back(v.span);
                }
            } else {
                Token bad = advance();
                error(bad.span,
                      "Expected string literal value inside '@config(" + cd.key + ", ...)', got " +
                          describe_token(bad),
                      "E010",
                      "non-string @config value",
                      "wrap each end/stop flag in double quotes, e.g. @config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")");
            }
            if (!match(TokenKind::Comma)) {
                break;
            }
            // Allow optional trailing comma before ')'
            if (check(TokenKind::RParen)) {
                break;
            }
        }

        Token rp = expect(TokenKind::RParen, "Expected ')' to close @config(...)", "E010",
                          "add closing ')' after the @config value list");
        SourceSpan end = (rp.kind == TokenKind::RParen) ? rp.span : cd.key_span;
        if (check(TokenKind::Semi)) {
            end = advance().span;
        }
        cd.span = merge_span(start, end);

        if (!saw_any_value_tok && known_key) {
            error(cd.span,
                  "Expected at least one string literal value in '@config(" + cd.key + ", ...)'",
                  "E010",
                  "missing @config values",
                  "example: @config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")");
            return;
        }

        if (known_key) {
            if (cd.key == "llm_end_flag") {
                for (const auto& s : cd.str_values) {
                    if (std::find(mod.llm_end_flags.begin(), mod.llm_end_flags.end(), s) == mod.llm_end_flags.end()) {
                        mod.llm_end_flags.push_back(s);
                    }
                }
            } else if (cd.key == "encoder_plugin" && !cd.str_values.empty()) {
                mod.encoder_plugin = cd.str_values.back();
            } else if (cd.key == "decoder_plugin" && !cd.str_values.empty()) {
                mod.decoder_plugin = cd.str_values.back();
            }
        }
        mod.config_directives.push_back(std::move(cd));
    }

    void parse_top_attr(OomModule& mod) {
        SourceSpan start = advance().span;
        Token attr_name = expect(TokenKind::Ident, "Expected attribute name after '@'", "E011",
                                 "write @arch(\"model_name\"), @config(llm_end_flag, \"...\"), @use(\"path/to/model.gguf\"), or @optimize(target_fn)");
        if (attr_name.kind == TokenKind::Ident && attr_name.text == "config") {
            parse_config_attr(mod, start);
            return;
        }
        if (attr_name.kind == TokenKind::Ident && attr_name.text == "use") {
            parse_use_attr_args(mod, start, /*inside_arch=*/false);
            return;
        }
        if (attr_name.kind == TokenKind::Ident && attr_name.text == "optimize") {
            parse_optimize_fn(mod, start);
            return;
        }
        if (attr_name.kind == TokenKind::Ident && attr_name.text == "pipeline") {
            expect(TokenKind::LParen, "Expected '(' after '@pipeline'", "E010",
                   "example: @pipeline(\"ltx-2.5\", \"ltx2_5\")");
            if (!check(TokenKind::RParen)) {
                do {
                    if (check(TokenKind::RParen)) break;
                    Token s = expect(TokenKind::StringLit, "Expected pipeline name string inside @pipeline(...)", "E010",
                                     "wrap the pipeline name in double quotes, e.g. @pipeline(\"ltx-2.5\")");
                    if (!s.text.empty()) mod.pipeline_names.push_back(s.text);
                } while (match(TokenKind::Comma));
            }
            Token rp = expect(TokenKind::RParen, "Expected ')' to close @pipeline(...)", "E010");
            SourceSpan end = rp.span;
            if (check(TokenKind::Semi)) end = advance().span;
            mod.pipeline_attr_span = merge_span(start, end);
            return;
        }
        if (attr_name.kind == TokenKind::Ident && attr_name.text == "service") {
            mod.service_decl.present = true;
            expect(TokenKind::LParen, "Expected '(' after '@service'", "E010",
                   "example: @service(\"video\", endpoint=\"/v1/videos/generations\")");
            if (!check(TokenKind::RParen)) {
                bool first_pos = true;
                do {
                    if (check(TokenKind::RParen)) break;
                    NamedArg arg;
                    if (check(TokenKind::Ident) && check(TokenKind::Eq, 1)) {
                        Token kn = advance();
                        advance(); // '='
                        arg.name      = kn.text;
                        arg.name_span = kn.span;
                        arg.value     = parse_expr();
                        if (arg.name == "endpoint" && arg.value && arg.value->kind == Expr::Kind::StringLit) {
                            mod.service_decl.endpoint = arg.value->str_val;
                        } else if (arg.name == "kind" && arg.value && arg.value->kind == Expr::Kind::StringLit) {
                            mod.service_decl.kind      = arg.value->str_val;
                            mod.service_decl.kind_span = arg.value->span;
                        }
                        mod.service_decl.args.push_back(std::move(arg));
                    } else if (first_pos && check(TokenKind::StringLit)) {
                        Token ks = advance();
                        mod.service_decl.kind      = ks.text;
                        mod.service_decl.kind_span = ks.span;
                    } else {
                        arg.value = parse_expr();
                        mod.service_decl.args.push_back(std::move(arg));
                    }
                    first_pos = false;
                } while (match(TokenKind::Comma));
            }
            Token rp = expect(TokenKind::RParen, "Expected ')' to close @service(...)", "E010");
            SourceSpan end = rp.span;
            if (check(TokenKind::Semi)) end = advance().span;
            mod.service_decl.span = merge_span(start, end);
            return;
        }
        if (attr_name.kind == TokenKind::Ident && attr_name.text == "bundle") {
            mod.bundle_decl.present = true;
            expect(TokenKind::LParen, "Expected '(' after '@bundle'", "E010",
                   "example: @bundle(match=[\"diffusion_models/*ltx*2.5*.safetensors\"])");
            if (!check(TokenKind::RParen)) {
                do {
                    if (check(TokenKind::RParen)) break;
                    if (check(TokenKind::Ident) && check(TokenKind::Eq, 1)) {
                        Token kn = advance();
                        advance(); // '='
                        ExprPtr val = parse_expr();
                        if (kn.text == "match" && val) {
                            if (val->kind == Expr::Kind::ListLit) {
                                for (const auto& el : val->elements) {
                                    if (el && el->kind == Expr::Kind::StringLit) {
                                        mod.bundle_decl.match_globs.push_back(el->str_val);
                                        mod.bundle_decl.match_spans.push_back(el->span);
                                    }
                                }
                            } else if (val->kind == Expr::Kind::StringLit) {
                                mod.bundle_decl.match_globs.push_back(val->str_val);
                                mod.bundle_decl.match_spans.push_back(val->span);
                            }
                        }
                    } else if (check(TokenKind::StringLit)) {
                        Token ms = advance();
                        mod.bundle_decl.match_globs.push_back(ms.text);
                        mod.bundle_decl.match_spans.push_back(ms.span);
                    } else {
                        (void)parse_expr();
                    }
                } while (match(TokenKind::Comma));
            }
            Token rp = expect(TokenKind::RParen, "Expected ')' to close @bundle(...)", "E010");
            SourceSpan end = rp.span;
            if (check(TokenKind::Semi)) end = advance().span;
            mod.bundle_decl.span = merge_span(start, end);
            return;
        }
        if (attr_name.kind == TokenKind::Ident && attr_name.text != "arch") {
            error(attr_name.span,
                  "Unknown top-level attribute '@" + attr_name.text + "' (expected '@arch', '@pipeline', '@service', '@bundle', '@config', '@use', or '@optimize')",
                  "E011",
                  "unrecognized attribute",
                  "replace '@" + attr_name.text + "' with '@arch', '@pipeline', '@service', '@bundle', '@config', '@use', or '@optimize'");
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

        if (check(TokenKind::KwMapping)) {
            Token map_tok = advance();
            imp.has_mapping = true;
            SourceSpan map_end = map_tok.span;
            if (check(TokenKind::LBrace)) {
                advance();
                int depth = 1;
                while (!check(TokenKind::Eof) && depth > 0) {
                    Token skipped = advance();
                    map_end = skipped.span;
                    if (skipped.kind == TokenKind::LBrace) ++depth;
                    else if (skipped.kind == TokenKind::RBrace) --depth;
                }
            }
            const std::string ex_alias = imp.alias.empty() ? "alias" : imp.alias;
            error(merge_span(map_tok.span, map_end),
                  "Weight 'mapping' is not allowed on 'import'; declare 'block <name>: <alias> mapping { ... };' inside 'fn arch'",
                  "E013",
                  "'mapping' is only allowed on 'block' declarations inside 'fn arch'",
                  "remove 'mapping { ... }' from 'import' and declare `block " + ex_alias + ": " + ex_alias +
                      " mapping { ... };` inside `fn arch`");
            end = map_end;
        }

        if (check(TokenKind::Semi)) {
            end = advance().span;
        }
        imp.span = merge_span(start, end);
        mod.imports.push_back(std::move(imp));
    }

    void parse_importcpp_decl(OomModule& mod) {
        ImportCppDecl imp;
        SourceSpan start = expect(TokenKind::KwImportCpp, "Expected 'importcpp'", "E013").span;
        Token spec_tok   = expect(TokenKind::StringLit, "Expected C++ codec ID or path string after 'importcpp'", "E013",
                                  "example: importcpp \"tokenizer\"; or importcpp \"./my_codec.dylib\" as my_codec;");
        imp.spec         = spec_tok.text;
        imp.spec_span    = spec_tok.span;
        SourceSpan end   = spec_tok.span;

        if (match(TokenKind::KwAs)) {
            Token alias_tok        = expect(TokenKind::Ident, "Expected valid identifier after 'as'", "E013",
                                            "example: importcpp \"video_muxer\" as muxer;");
            imp.alias              = alias_tok.text;
            imp.alias_span         = alias_tok.span;
            imp.has_explicit_alias = true;
            end                    = alias_tok.span;
        } else {
            const std::string stem = extract_import_stem(imp.spec);
            imp.alias      = stem;
            imp.alias_span = spec_tok.span;
            if (!is_valid_oom_ident(stem)) {
                error(spec_tok.span,
                      "Imported C++ codec '" + imp.spec + "' stem '" + stem +
                      "' is not a valid .oom identifier; specify 'as <alias>' explicitly",
                      "E013",
                      "cannot derive a valid operator identifier from codec spec",
                      "add an explicit alias, e.g. `importcpp \"" + imp.spec + "\" as my_codec;`");
            }
        }

        if (check(TokenKind::Semi)) {
            end = advance().span;
        }
        imp.span = merge_span(start, end);
        mod.cpp_imports.push_back(std::move(imp));
    }

    void parse_weights_bind_decl(OomModule& mod) {
        WeightsBindDecl wd;
        SourceSpan start = advance().span; // 'weights'
        Token nm = expect(TokenKind::Ident, "Expected weights handle identifier after 'weights'", "E010",
                          "example: weights dit_ckpt(\"diffusion_models/*.safetensors\", residency=\"resident\");");
        wd.name      = nm.text;
        wd.name_span = nm.span;
        expect(TokenKind::LParen, "Expected '(' after weights handle '" + wd.name + "'", "E010");
        if (!check(TokenKind::RParen)) {
            bool first = true;
            do {
                if (check(TokenKind::RParen)) break;
                const TokenKind k0 = peek().kind;
                const bool is_kw_arg =
                    (k0 == TokenKind::Ident || k0 == TokenKind::KwOptional || k0 == TokenKind::KwPrefix ||
                     k0 == TokenKind::KwLayer || k0 == TokenKind::KwWeight || k0 == TokenKind::KwCache);
                if (is_kw_arg && check(TokenKind::Eq, 1)) {
                    Token kn = advance();
                    advance(); // '='
                    NamedArg arg;
                    arg.name      = kn.text;
                    arg.name_span = kn.span;
                    arg.value     = parse_expr();
                    if (arg.name == "path" && !wd.path_expr) {
                        wd.path_expr = arg.value;
                    }
                    wd.args.push_back(std::move(arg));
                } else if (first) {
                    wd.path_expr = parse_expr();
                } else {
                    NamedArg arg;
                    arg.value = parse_expr();
                    wd.args.push_back(std::move(arg));
                }
                first = false;
            } while (match(TokenKind::Comma));
        }
        Token rp = expect(TokenKind::RParen, "Expected ')' after weights binding arguments", "E010");
        SourceSpan end = rp.span;
        if (check(TokenKind::Semi)) end = advance().span;
        wd.span = merge_span(start, end);
        mod.weights_decls.push_back(std::move(wd));
    }

    void parse_module_inst_decl(OomModule& mod) {
        ModuleInstDecl md;
        SourceSpan start = advance().span; // 'module'
        Token nm = expect(TokenKind::Ident, "Expected module instance name after 'module'", "E010",
                          "example: module av_dit = dit(weights=dit_ckpt);");
        md.name      = nm.text;
        md.name_span = nm.span;
        expect(TokenKind::Eq, "Expected '=' after module instance name '" + md.name + "'", "E010",
               "example: module " + md.name + " = imported_oom(weights=ckpt);");
        Token alias = expect(TokenKind::Ident, "Expected imported .oom alias after '='", "E010");
        md.import_alias = alias.text;
        md.alias_span   = alias.span;
        SourceSpan end  = alias.span;
        if (match(TokenKind::LParen)) {
            if (!check(TokenKind::RParen)) {
                do {
                    if (check(TokenKind::RParen)) break;
                    NamedArg arg;
                    const TokenKind k0 = peek().kind;
                    const bool is_kw_arg =
                        (k0 == TokenKind::Ident || k0 == TokenKind::KwOptional || k0 == TokenKind::KwPrefix ||
                         k0 == TokenKind::KwLayer || k0 == TokenKind::KwWeight || k0 == TokenKind::KwCache);
                    if (is_kw_arg && check(TokenKind::Eq, 1)) {
                        Token kn = advance();
                        advance(); // '='
                        arg.name      = kn.text;
                        arg.name_span = kn.span;
                        arg.value     = parse_expr();
                    } else {
                        arg.value = parse_expr();
                    }
                    md.args.push_back(std::move(arg));
                } while (match(TokenKind::Comma));
            }
            end = expect(TokenKind::RParen, "Expected ')' after module instantiation arguments", "E010").span;
        }
        if (check(TokenKind::Semi)) end = advance().span;
        md.span = merge_span(start, end);
        mod.module_decls.push_back(std::move(md));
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
                    } else if (an.kind == TokenKind::Ident && an.text == "config") {
                        error(an.span,
                              "'@config(...)' is a top-level header directive and is not allowed inside 'fn arch'",
                              "E011",
                              "@config is not allowed inside fn arch",
                              "move `@config(llm_end_flag, \"...\")` to the top-level module header above `@use(...)` / `fn arch`");
                        sync_stmt();
                    } else {
                        error(an.span,
                              "Unknown attribute '@" + an.text + "' inside 'fn arch' (expected '@use')",
                              "E011",
                              "unrecognized attribute in 'fn arch'",
                              "place top-level directives like `@arch(...)`, `@config(...)`, and `@use(...)` outside `fn arch`");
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
                if (match(TokenKind::LParen)) {
                    if (!check(TokenKind::RParen)) {
                        do {
                            if (check(TokenKind::RParen)) break;
                            TensorTypeNode rt;
                            if (parse_tensor_type(rt)) {
                                mod.forward_fn.tuple_return_types.push_back(std::move(rt));
                            }
                        } while (match(TokenKind::Comma));
                    }
                    expect(TokenKind::RParen, "Expected ')' after tuple return type in 'fn forward'", "E016");
                    if (!mod.forward_fn.tuple_return_types.empty()) {
                        mod.forward_fn.return_type     = mod.forward_fn.tuple_return_types[0];
                        mod.forward_fn.has_return_type = true;
                    }
                } else {
                    TensorTypeNode rt;
                    if (parse_tensor_type(rt)) {
                        mod.forward_fn.return_type     = std::move(rt);
                        mod.forward_fn.has_return_type = true;
                    }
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

        if (fn_name.text == "main") {
            if (mod.main_fn.present) {
                error(fn_name.span, "Duplicate 'fn main' definition", "E012",
                      "second 'fn main' declared here",
                      "keep only one 'fn main(...)' per executable .oom file");
            }
            mod.main_fn.present   = true;
            mod.main_fn.name_span = fn_name.span;
            expect(TokenKind::LParen, "Expected '(' after 'fn main'", "E016",
                   "example: fn main(req: Request, state: State) -> Response { ... }");
            if (!check(TokenKind::RParen)) {
                do {
                    if (check(TokenKind::RParen)) break;
                    MainParam mp;
                    Token pn = expect(TokenKind::Ident, "Expected parameter name in 'fn main'", "E016");
                    mp.name      = pn.text;
                    mp.name_span = pn.span;
                    SourceSpan end_sp = pn.span;
                    if (match(TokenKind::Colon)) {
                        if (check(TokenKind::Ident) && is_scalar_or_spec_type_name(peek().text) &&
                            !check(TokenKind::LBracket, 1)) {
                            Token ty = advance();
                            mp.type_name = ty.text;
                            mp.type_span = ty.span;
                            end_sp       = ty.span;
                        } else if (check(TokenKind::Ident) && check(TokenKind::LBracket, 1)) {
                            TensorTypeNode tt;
                            if (parse_tensor_type(tt)) {
                                mp.type_name   = "tensor";
                                mp.type_span   = tt.span;
                                end_sp         = tt.span;
                                mp.tensor_type = std::move(tt);
                            }
                        } else {
                            Token ty = expect(TokenKind::Ident, "Expected parameter type in 'fn main'", "E016");
                            mp.type_name = ty.text;
                            mp.type_span = ty.span;
                            end_sp       = ty.span;
                        }
                    }
                    if (match(TokenKind::Eq)) {
                        mp.default_expr = parse_expr();
                        if (mp.default_expr) end_sp = mp.default_expr->span;
                    }
                    mp.span = merge_span(pn.span, end_sp);
                    mod.main_fn.params.push_back(std::move(mp));
                } while (match(TokenKind::Comma));
            }
            expect(TokenKind::RParen, "Expected ')' after 'fn main' parameters", "E016");
            if (match(TokenKind::Arrow)) {
                mod.main_fn.has_return_type = true;
                if (check(TokenKind::Ident) && is_scalar_or_spec_type_name(peek().text) &&
                    !check(TokenKind::LBracket, 1)) {
                    Token rt = advance();
                    mod.main_fn.return_type_name = rt.text;
                    mod.main_fn.return_type_span = rt.span;
                } else if (check(TokenKind::Ident) && check(TokenKind::LBracket, 1)) {
                    TensorTypeNode tt;
                    if (parse_tensor_type(tt)) {
                        mod.main_fn.return_type_name   = "tensor";
                        mod.main_fn.return_type_span   = tt.span;
                        mod.main_fn.return_tensor_type = std::move(tt);
                    }
                } else {
                    Token rt = expect(TokenKind::Ident, "Expected return type for 'fn main'", "E016");
                    mod.main_fn.return_type_name = rt.text;
                    mod.main_fn.return_type_span = rt.span;
                }
            }
            expect(TokenKind::LBrace, "Expected '{' to start 'fn main' body", "E010");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (auto st = parse_fwd_stmt()) {
                    mod.main_fn.body.push_back(std::move(st));
                }
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close 'fn main'", "E010");
            mod.main_fn.span = merge_span(fn_start, rb.span);
            return;
        }

        // User-defined top-level helper sub-function:
        // e.g. `fn custom_moe(a: Arch, b: Layer<blk>, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] { ... }`
        HelperFn hfn;
        hfn.name      = fn_name.text;
        hfn.name_span = fn_name.span;
        expect(TokenKind::LParen, "Expected '(' after helper function name '" + hfn.name + "'", "E016",
               "example: fn " + hfn.name + "(a: Arch, b: Layer<blk>, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] { ... }");
        if (!check(TokenKind::RParen)) {
            do {
                if (check(TokenKind::RParen)) break;
                HelperParam hp;
                Token pn = expect(TokenKind::Ident, "Expected parameter name in 'fn " + hfn.name + "'", "E016");
                hp.name      = pn.text;
                hp.name_span = pn.span;
                expect(TokenKind::Colon,
                       "Expected ':' and type annotation on parameter '" + pn.text + "' in 'fn " + hfn.name + "'",
                       "E016",
                       "annotate each parameter with ': Arch', ': Layer<blk>', ': Layer', or ': dtype[dims...]'");
                if (check(TokenKind::Ident) && peek().text == "Arch") {
                    Token at = advance();
                    hp.kind      = HelperParam::Kind::Arch;
                    hp.type_name = "Arch";
                    hp.type_span = at.span;
                    hp.span      = merge_span(pn.span, at.span);
                } else if (check(TokenKind::Ident) && peek().text == "Layer") {
                    Token lt = advance();
                    hp.kind      = HelperParam::Kind::Layer;
                    hp.type_name = "Layer";
                    hp.type_span = lt.span;
                    SourceSpan end_sp = lt.span;
                    if (match(TokenKind::Lt)) {
                        Token lg = expect(TokenKind::Ident, "Expected layer group identifier inside 'Layer<...>'", "E016",
                                          "example: b: Layer<blk>");
                        hp.layer_group      = lg.text;
                        hp.layer_group_span = lg.span;
                        Token gt = expect(TokenKind::Gt, "Expected '>' after layer group name", "E016");
                        end_sp = (gt.kind == TokenKind::Gt) ? gt.span : lg.span;
                    }
                    hp.span = merge_span(pn.span, end_sp);
                } else if (check(TokenKind::KwPrefix) ||
                           (check(TokenKind::Ident) && (peek().text == "Prefix" || peek().text == "prefix"))) {
                    Token pt = advance();
                    hp.kind      = HelperParam::Kind::Prefix;
                    hp.type_name = "prefix";
                    hp.type_span = pt.span;
                    hp.span      = merge_span(pn.span, pt.span);
                } else if (check(TokenKind::Ident) && !check(TokenKind::LBracket, 1) &&
                           (peek().text == "int" || peek().text == "float" ||
                            peek().text == "bool" || peek().text == "string" ||
                            peek().text == "bytes" || peek().text == "dict" ||
                            peek().text == "Request" || peek().text == "State" ||
                            peek().text == "Response" || peek().text == "tensor")) {
                    Token st = advance();
                    hp.kind      = HelperParam::Kind::Scalar;
                    hp.type_name = st.text;
                    hp.type_span = st.span;
                    hp.span      = merge_span(pn.span, st.span);
                } else {
                    TensorTypeNode tt;
                    hp.kind = HelperParam::Kind::Tensor;
                    if (parse_tensor_type(tt)) {
                        hp.tensor_type = tt;
                        hp.type_span   = tt.span;
                        hp.span        = merge_span(pn.span, tt.span);
                    } else {
                        hp.span = pn.span;
                    }
                }
                hfn.params.push_back(std::move(hp));
            } while (match(TokenKind::Comma));
        }
        expect(TokenKind::RParen, "Expected ')' after helper function parameters", "E016");
        if (match(TokenKind::Arrow)) {
            if (match(TokenKind::LParen)) {
                if (!check(TokenKind::RParen)) {
                    do {
                        if (check(TokenKind::RParen)) break;
                        TensorTypeNode rt;
                        if (parse_tensor_type(rt)) {
                            hfn.tuple_return_types.push_back(std::move(rt));
                        }
                    } while (match(TokenKind::Comma));
                }
                expect(TokenKind::RParen, "Expected ')' after tuple return type in helper function", "E016");
                if (!hfn.tuple_return_types.empty()) {
                    hfn.return_type     = hfn.tuple_return_types[0];
                    hfn.has_return_type = true;
                }
            } else if (check(TokenKind::Ident) && is_scalar_or_spec_type_name(peek().text) &&
                       !check(TokenKind::LBracket, 1)) {
                Token rt = advance();
                hfn.return_type.dtype_text = rt.text;
                hfn.return_type.span       = rt.span;
                hfn.has_return_type        = true;
            } else {
                TensorTypeNode rt;
                if (parse_tensor_type(rt)) {
                    hfn.return_type     = std::move(rt);
                    hfn.has_return_type = true;
                }
            }
        } else {
            error(peek().span,
                  "Helper function 'fn " + hfn.name + "' must specify an explicit output tensor type (`-> dtype[dims...]`)",
                  "E016",
                  "missing return type annotation",
                  "add '-> f32[.., a.n_embd]' (or appropriate dtype/shape) before '{'");
        }
        expect(TokenKind::LBrace, "Expected '{' to start 'fn " + hfn.name + "' body", "E010");
        while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
            if (auto st = parse_fwd_stmt()) {
                hfn.body.push_back(std::move(st));
            }
        }
        Token rb = expect(TokenKind::RBrace, "Expected '}' to close 'fn " + hfn.name + "'", "E010");
        hfn.span = merge_span(fn_start, rb.span);
        mod.helper_fns.push_back(std::move(hfn));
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

    BlockDecl parse_block_decl() {
        BlockDecl bd;
        SourceSpan start = expect(TokenKind::KwBlock, "Expected 'block'", "E010").span;
        Token first = expect(TokenKind::Ident, "Expected block instance or imported alias identifier", "E010",
                             "example: block swiglu_ffn; or block ffn: swiglu_ffn mapping { ... };");
        if (match(TokenKind::Colon)) {
            bd.name         = first.text;
            bd.name_span    = first.span;
            Token alias_tok = expect(TokenKind::Ident, "Expected imported block alias after ':'", "E010",
                                     "example: block " + bd.name + ": swiglu_ffn;");
            bd.import_alias = alias_tok.text;
            bd.alias_span   = alias_tok.span;
            bd.is_shorthand = false;
        } else {
            bd.name         = first.text;
            bd.name_span    = first.span;
            bd.import_alias = first.text;
            bd.alias_span   = first.span;
            bd.is_shorthand = true;
        }

        if (match(TokenKind::LParen)) {
            bd.prefix_expr = parse_expr();
            expect(TokenKind::RParen, "Expected ')' after block sub-prefix string", "E010",
                   "example: block ffn: swiglu_ffn(\"mlp.\");");
        }

        if (match(TokenKind::KwMapping)) {
            bd.has_mapping = true;
            expect(TokenKind::LBrace, "Expected '{' after 'mapping'", "E013",
                   "example: mapping { \"ffn_norm.weight\": \"res.{b}.norm.weight\" }");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                Token from_tok = expect(TokenKind::StringLit, "Expected source weight key string in block mapping", "E013",
                                        "mapping keys must be quoted weight/cache keys, e.g. \"ffn_gate.weight\": \"res.{b}.gate.weight\"");
                if (from_tok.kind != TokenKind::StringLit) {
                    while (!check(TokenKind::Comma) && !check(TokenKind::RBrace) && !check(TokenKind::Eof)) advance();
                    if (!match(TokenKind::Comma)) break;
                    continue;
                }
                expect(TokenKind::Colon, "Expected ':' between source and target weight keys in block mapping", "E013",
                       "separate source and target weight keys with ':'");
                Token to_tok = expect(TokenKind::StringLit, "Expected target weight key string in block mapping", "E013",
                                      "mapping values must be quoted target weight/cache keys");
                bd.mapping.push_back({from_tok.text, from_tok.span, to_tok.text, to_tok.span});
                if (!match(TokenKind::Comma)) break;
            }
            expect(TokenKind::RBrace, "Expected '}' to close block mapping", "E013",
                   "add closing '}' after mapping entries");
        }

        Token sm = expect(TokenKind::Semi, "Expected ';' after block declaration", "E010");
        bd.span = merge_span(start, sm.span);
        return bd;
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
        if (check(TokenKind::KwBlock)) {
            auto st = std::make_shared<Stmt>();
            st->kind       = Stmt::Kind::Block;
            st->block_decl = parse_block_decl();
            st->span       = st->block_decl.span;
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
                } else if (check(TokenKind::KwBlock)) {
                    st->layer_decl.blocks.push_back(parse_block_decl());
                } else {
                    error(peek().span,
                          "Expected 'weight', 'prefix', or 'block' inside layer block, got " + describe_token(peek()),
                          "E010",
                          "only 'weight', 'prefix', and 'block' are allowed inside 'layer'",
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
              "allowed statements in 'fn arch' are: let, weight, prefix, cache, block, and layer");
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

        if (check(TokenKind::KwWhile)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::While;
            SourceSpan start = advance().span;
            st->expr = parse_expr();
            expect(TokenKind::LBrace, "Expected '{' to open while loop body", "E010");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (auto sub = parse_fwd_stmt()) st->body.push_back(std::move(sub));
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close while loop", "E010");
            st->span = merge_span(start, rb.span);
            return st;
        }

        if (check(TokenKind::KwIf)) {
            return parse_if_stmt();
        }

        if (check(TokenKind::KwWeight) || check(TokenKind::KwCache) ||
            check(TokenKind::KwLayer) || check(TokenKind::KwPrefix) ||
            check(TokenKind::KwBlock)) {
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
                             k0 == TokenKind::KwWeight || k0 == TokenKind::KwCache || k0 == TokenKind::KwBlock ||
                             k0 == TokenKind::KwInit || k0 == TokenKind::KwFallback ||
                             k0 == TokenKind::KwOptional || k0 == TokenKind::KwFrozen);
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
            SourceSpan start = t.span;
            ExprPtr first = parse_expr();
            if (match(TokenKind::Comma)) {
                auto tup = std::make_shared<Expr>();
                tup->kind = Expr::Kind::TupleLit;
                if (first) tup->elements.push_back(std::move(first));
                if (!check(TokenKind::RParen)) {
                    do {
                        if (check(TokenKind::RParen)) break;
                        tup->elements.push_back(parse_expr());
                    } while (match(TokenKind::Comma));
                }
                Token rp = expect(TokenKind::RParen, "Expected ')' after tuple expression", "E010");
                tup->span = merge_span(start, rp.span);
                return tup;
            }
            expect(TokenKind::RParen, "Expected ')' after parenthesized expression", "E010");
            return first;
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

        if (match(TokenKind::LBrace)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::DictLit;
            SourceSpan start = t.span;
            if (!check(TokenKind::RBrace)) {
                do {
                    if (check(TokenKind::RBrace)) break; // allow trailing comma
                    Token kt;
                    if (check(TokenKind::StringLit) || check(TokenKind::Ident)) {
                        kt = advance();
                    } else {
                        kt = expect(TokenKind::StringLit, "Expected key string or identifier in dict literal", "E010");
                    }
                    expect(TokenKind::Colon, "Expected ':' after dict key", "E010");
                    ExprPtr val = parse_expr();
                    node->dict_entries.emplace_back(kt.text, std::move(val));
                    node->dict_key_spans.push_back(kt.span);
                } while (match(TokenKind::Comma));
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' after dict literal", "E010");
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

std::vector<std::string> get_llmoo_arch_dirs() {
    std::vector<std::string> dirs;
    const char* env = std::getenv("LLMOO_ARCH");
    if (!env || env[0] == '\0') return dirs;

#ifdef _WIN32
    constexpr char kPathSep = ';';
#else
    constexpr char kPathSep = ':';
#endif
    std::string raw(env);
    size_t start = 0;
    while (start <= raw.size()) {
        size_t sep = raw.find(kPathSep, start);
        std::string item = (sep == std::string::npos) ? raw.substr(start) : raw.substr(start, sep - start);
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        item = item.substr(a, b - a);
        if (!item.empty()) {
            item = expand_tilde_env(item);
            std::string norm = std::filesystem::path(item).lexically_normal().string();
            if (!norm.empty() && std::find(dirs.begin(), dirs.end(), norm) == dirs.end()) {
                dirs.push_back(std::move(norm));
            }
        }
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return dirs;
}

bool resolve_oom_import(const std::string& import_path,
                        const std::string& base_dir,
                        std::string&       out_source,
                        std::string&       out_resolved_id,
                        std::string*       out_disk_path) {
    namespace fs = std::filesystem;
    if (import_path.empty()) return false;

    const fs::path raw_p(expand_tilde_env(import_path));
    const std::string norm_virt = normalize_virtual_path(import_path);

    auto try_disk = [&](const fs::path& cand) -> bool {
        std::string src;
        if (!read_disk_file(cand, src)) return false;
        std::error_code ec;
        std::string norm = fs::weakly_canonical(cand, ec).string();
        if (norm.empty()) norm = cand.lexically_normal().string();
        out_source      = std::move(src);
        out_resolved_id = norm;
        if (out_disk_path) *out_disk_path = norm;
        return true;
    };

    // 1. Virtual session overlay (LSP / Browser VFS)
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

    // 2. Absolute path, importing `.oom` file's directory (`base_dir/<path>`), and current working directory (`./<path>`)
    if (raw_p.is_absolute()) {
        if (try_disk(raw_p)) return true;
    }
    if (!base_dir.empty()) {
        if (try_disk((fs::path(base_dir) / raw_p).lexically_normal())) return true;
    }
    if (!raw_p.is_absolute()) {
        if (try_disk(raw_p.lexically_normal())) return true;
    }

    // 3. `$LLMOO_ARCH` colon-separated directories:
    //    try `<arch_dir>/<path>` AND if `<path>` starts with `"arch/"`, also try `<arch_dir>/<stripped>`
    for (const auto& arch_dir : get_llmoo_arch_dirs()) {
        const fs::path adir(arch_dir);
        if (try_disk((adir / raw_p).lexically_normal())) return true;
        if (norm_virt.rfind("arch/", 0) == 0) {
            if (try_disk((adir / norm_virt.substr(5)).lexically_normal())) return true;
        } else {
            if (try_disk((adir / "arch" / raw_p).lexically_normal())) return true;
        }
    }

    // 4. Embedded / test virtual `.oom` fallback registry, then local `arch/<path>` fallback on disk
    {
        std::lock_guard<std::mutex> lk(virtual_oom_mutex());
        auto& vfiles = virtual_oom_files();
        std::vector<std::string> v_cands;
        auto push_vcand = [&](std::string c) {
            c = strip_leading_slashes(normalize_virtual_path(c));
            if (c.empty()) return;
            v_cands.push_back(c);
            if (c.rfind("arch/", 0) == 0) {
                v_cands.push_back(c.substr(5));
            }
            // Strip leading "../" segments when resolving relative imports into virtual root
            std::string stripped = c;
            while (stripped.rfind("../", 0) == 0) stripped = stripped.substr(3);
            if (stripped != c && !stripped.empty()) {
                v_cands.push_back(stripped);
                if (stripped.rfind("arch/", 0) == 0) v_cands.push_back(stripped.substr(5));
            }
        };
        if (!base_dir.empty()) {
            std::string bd = base_dir;
            if (bd.rfind("virtual://", 0) == 0) bd = bd.substr(10);
            else if (bd.rfind("vfs:///", 0) == 0) bd = bd.substr(7);
            else if (bd.rfind("vfs://", 0) == 0) bd = bd.substr(6);
            push_vcand((fs::path(bd) / raw_p).lexically_normal().string());
            // If base_dir is an absolute disk path containing "/arch/", also resolve relative to "/arch/"
            std::string bd_norm = normalize_virtual_path(bd);
            const size_t arch_pos = bd_norm.rfind("/arch/");
            if (arch_pos != std::string::npos) {
                const std::string sub_bd = bd_norm.substr(arch_pos + 6);
                push_vcand((fs::path(sub_bd) / raw_p).lexically_normal().string());
            } else if (bd_norm.size() >= 5 && bd_norm.compare(bd_norm.size() - 5, 5, "/arch") == 0) {
                push_vcand(raw_p.lexically_normal().string());
            }
        }
        push_vcand(norm_virt);

        std::string matched_key;
        auto it = vfiles.end();
        for (const auto& vc : v_cands) {
            it = vfiles.find(vc);
            if (it != vfiles.end()) {
                matched_key = vc;
                break;
            }
        }
        if (it != vfiles.end()) {
            out_source      = it->second;
            out_resolved_id = "virtual://" + matched_key;
            if (out_disk_path) {
                std::error_code ec;
                fs::path arch_cand = fs::path("arch") / matched_key;
                fs::path direct_cand(matched_key);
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

    {
        std::vector<fs::path> disk_cands = {
            (fs::path("arch") / raw_p).lexically_normal(),
        };
        if (norm_virt.rfind("arch/", 0) == 0) {
            disk_cands.push_back((fs::path("arch") / norm_virt.substr(5)).lexically_normal());
        }
        for (const auto& cand : disk_cands) {
            if (try_disk(cand)) return true;
        }
    }

    return false;
}

} // namespace llmoo::oom
