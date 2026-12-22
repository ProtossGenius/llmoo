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

std::mutex& virtual_oom_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<std::string, std::string>& virtual_oom_files() {
    static std::unordered_map<std::string, std::string> files;
    return files;
}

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
        while (!check(TokenKind::Eof)) {
            if (check(TokenKind::At)) {
                parse_arch_attr(mod);
            } else if (check(TokenKind::KwImport)) {
                parse_import_decl(mod);
            } else if (check(TokenKind::KwFn)) {
                parse_top_fn(mod);
            } else {
                error(peek().span, "Expected '@arch(...)', 'import', 'fn arch(...)', or 'fn forward(...)' at top level, got '" + peek().text + "'");
                advance();
            }
        }
        return !has_error_;
    }

private:
    void parse_arch_attr(OomModule& mod) {
        SourceSpan start = advance().span;
        Token attr_name = expect(TokenKind::Ident, "Expected attribute name after '@'");
        if (attr_name.text != "arch") {
            error(attr_name.span, "Unknown top-level attribute '@" + attr_name.text + "' (expected '@arch')");
        }
        expect(TokenKind::LParen, "Expected '(' after '@arch'");
        if (!check(TokenKind::RParen)) {
            do {
                Token s = expect(TokenKind::StringLit, "Expected architecture name string inside @arch(...)");
                if (!s.text.empty()) mod.arch_names.push_back(s.text);
            } while (match(TokenKind::Comma));
        }
        Token rp = expect(TokenKind::RParen, "Expected ')' after @arch(...)");
        mod.arch_attr_span = merge_span(start, rp.span);
    }

    void parse_import_decl(OomModule& mod) {
        ImportDecl imp;
        SourceSpan start = expect(TokenKind::KwImport, "Expected 'import'").span;
        Token path_tok   = expect(TokenKind::StringLit, "Expected .oom file path string after 'import'");
        imp.path         = path_tok.text;
        imp.path_span    = path_tok.span;
        SourceSpan end   = path_tok.span;

        if (match(TokenKind::KwAs)) {
            Token alias_tok        = expect(TokenKind::Ident, "Expected valid identifier after 'as'");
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
                      "' is not a valid .oom identifier; specify 'as <alias>' explicitly");
            }
        }

        if (match(TokenKind::KwMapping)) {
            imp.has_mapping = true;
            expect(TokenKind::LBrace, "Expected '{' after 'mapping'");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                Token from_tok = expect(TokenKind::StringLit, "Expected source weight name string in mapping");
                expect(TokenKind::Colon, "Expected ':' between source and target weight names in mapping");
                Token to_tok   = expect(TokenKind::StringLit, "Expected target weight name string in mapping");
                imp.mapping.push_back({from_tok.text, from_tok.span, to_tok.text, to_tok.span});
                if (!match(TokenKind::Comma)) break;
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close mapping block");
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

    Token expect(TokenKind k, const std::string& msg) {
        if (check(k)) return advance();
        error(peek().span, msg + " (found '" + peek().text + "')");
        return Token{TokenKind::Invalid, "", peek().span};
    }

    void error(const SourceSpan& sp, const std::string& msg) {
        has_error_ = true;
        diags_.push_back({Diagnostic::Severity::Error, sp, msg});
    }

    void sync_stmt() {
        while (!check(TokenKind::Eof) && !check(TokenKind::Semi) && !check(TokenKind::RBrace)) {
            advance();
        }
        if (check(TokenKind::Semi)) advance();
    }

    void parse_top_fn(OomModule& mod) {
        SourceSpan fn_start = expect(TokenKind::KwFn, "Expected 'fn'").span;
        Token fn_name = expect(TokenKind::Ident, "Expected function name ('arch' or 'forward')");

        if (fn_name.text == "arch") {
            if (mod.arch_fn.present) {
                error(fn_name.span, "Duplicate 'fn arch' definition");
            }
            mod.arch_fn.present   = true;
            mod.arch_fn.name_span = fn_name.span;
            expect(TokenKind::LParen, "Expected '(' after 'fn arch'");
            if (!check(TokenKind::RParen)) {
                Token p = expect(TokenKind::Ident, "Expected config parameter name in 'fn arch'");
                mod.arch_fn.cfg_param      = p.text;
                mod.arch_fn.cfg_param_span = p.span;
                if (match(TokenKind::Colon)) {
                    Token ty = expect(TokenKind::Ident, "Expected 'Config' type annotation");
                    if (ty.text != "Config") {
                        error(ty.span, "Expected parameter type 'Config' in 'fn arch', got '" + ty.text + "'");
                    }
                }
            }
            expect(TokenKind::RParen, "Expected ')' after 'fn arch' parameters");
            if (match(TokenKind::Arrow)) {
                Token ret = expect(TokenKind::Ident, "Expected return type 'Arch'");
                if (ret.text != "Arch") {
                    error(ret.span, "Expected return type 'Arch' for 'fn arch', got '" + ret.text + "'");
                }
            }
            expect(TokenKind::LBrace, "Expected '{' to start 'fn arch' body");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (auto st = parse_arch_stmt()) {
                    mod.arch_fn.body.push_back(std::move(st));
                }
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close 'fn arch'");
            mod.arch_fn.span = merge_span(fn_start, rb.span);
            return;
        }

        if (fn_name.text == "forward") {
            if (mod.forward_fn.present) {
                error(fn_name.span, "Duplicate 'fn forward' definition");
            }
            mod.forward_fn.present   = true;
            mod.forward_fn.name_span = fn_name.span;
            expect(TokenKind::LParen, "Expected '(' after 'fn forward'");
            if (!check(TokenKind::RParen)) {
                do {
                    ForwardParam fp;
                    Token pn = expect(TokenKind::Ident, "Expected parameter name in 'fn forward'");
                    fp.name      = pn.text;
                    fp.name_span = pn.span;
                    expect(TokenKind::Colon, "Expected ':' and strong type annotation on 'fn forward' parameter '" + pn.text + "'");
                    if (check(TokenKind::Ident) && peek().text == "Arch") {
                        Token at = advance();
                        fp.is_arch = true;
                        fp.span    = merge_span(pn.span, at.span);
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
            expect(TokenKind::RParen, "Expected ')' after 'fn forward' parameters");
            if (match(TokenKind::Arrow)) {
                TensorTypeNode rt;
                if (parse_tensor_type(rt)) {
                    mod.forward_fn.return_type     = std::move(rt);
                    mod.forward_fn.has_return_type = true;
                }
            } else {
                error(peek().span, "'fn forward' must specify an explicit output tensor type (`-> dtype[dims...]`)");
            }
            expect(TokenKind::LBrace, "Expected '{' to start 'fn forward' body");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (auto st = parse_fwd_stmt()) {
                    mod.forward_fn.body.push_back(std::move(st));
                }
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close 'fn forward'");
            mod.forward_fn.span = merge_span(fn_start, rb.span);
            return;
        }

        error(fn_name.span, "Only 'fn arch' and 'fn forward' are permitted at top level (found 'fn " + fn_name.text + "')");
        // Skip function body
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
                Token rp = expect(TokenKind::RParen, "Expected ')' after wildcard default dimension");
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
        Token dt = expect(TokenKind::Ident, "Expected tensor element dtype (e.g. f32, f16, bf16, i32)");
        auto parsed_dt = parse_oom_dtype(dt.text);
        if (!parsed_dt.has_value()) {
            error(dt.span, "Unknown tensor dtype '" + dt.text + "' (expected f32/f16/bf16/i32/i64/q8_0/q4_0/q4_k/q6_k)");
            out.dtype = DType::F32;
        } else {
            out.dtype = *parsed_dt;
        }
        out.dtype_text = dt.text;
        expect(TokenKind::LBracket, "Expected '[' for tensor shape dimensions after dtype '" + dt.text + "'");
        if (!check(TokenKind::RBracket)) {
            do {
                DimExpr de;
                if (parse_dim_expr(de)) {
                    out.dims.push_back(std::move(de));
                }
            } while (match(TokenKind::Comma));
        }
        Token rb = expect(TokenKind::RBracket, "Expected ']' to close tensor shape");
        out.span = merge_span(dt.span, rb.span);
        return !out.dims.empty();
    }

    WeightDecl parse_weight_decl() {
        WeightDecl wd;
        SourceSpan start = expect(TokenKind::KwWeight, "Expected 'weight'").span;
        Token nm = expect(TokenKind::Ident, "Expected weight identifier");
        wd.name      = nm.text;
        wd.name_span = nm.span;
        expect(TokenKind::LParen, "Expected '(' with tensor name expression after weight '" + wd.name + "'");
        wd.tensor_name_expr = parse_expr();
        expect(TokenKind::RParen, "Expected ')' after tensor name");
        expect(TokenKind::Colon, "Expected ':' and tensor type after weight '" + wd.name + "'");
        parse_tensor_type(wd.type);

        while (true) {
            if (match(TokenKind::KwOptional)) {
                wd.is_optional = true;
            } else if (match(TokenKind::KwFrozen)) {
                wd.is_frozen = true;
            } else if (match(TokenKind::KwFallback)) {
                expect(TokenKind::LParen, "Expected '(' after 'fallback'");
                Token fb = expect(TokenKind::Ident, "Expected fallback weight identifier");
                wd.fallback_weight = fb.text;
                wd.fallback_span   = fb.span;
                expect(TokenKind::RParen, "Expected ')' after fallback weight");
            } else if (match(TokenKind::KwInit)) {
                expect(TokenKind::LParen, "Expected '(' after 'init'");
                Token in = expect(TokenKind::Ident, "Expected initializer name (he_normal|xavier_uniform|zeros|ones|normal)");
                wd.has_init = true;
                if (in.text == "zeros")               wd.init_type = InitType::Zeros;
                else if (in.text == "ones")           wd.init_type = InitType::Ones;
                else if (in.text == "he_normal")      wd.init_type = InitType::HeNormal;
                else if (in.text == "xavier_uniform") wd.init_type = InitType::XavierUniform;
                else if (in.text == "normal")         wd.init_type = InitType::Normal;
                else error(in.span, "Unknown initializer '" + in.text + "'");
                expect(TokenKind::RParen, "Expected ')' after initializer");
            } else {
                break;
            }
        }
        Token sm = expect(TokenKind::Semi, "Expected ';' after weight declaration");
        wd.span = merge_span(start, sm.span);
        return wd;
    }

    PrefixDecl parse_prefix_decl() {
        PrefixDecl pd;
        SourceSpan start = expect(TokenKind::KwPrefix, "Expected 'prefix'").span;
        Token nm = expect(TokenKind::Ident, "Expected prefix identifier");
        pd.name      = nm.text;
        pd.name_span = nm.span;
        expect(TokenKind::LParen, "Expected '(' after prefix identifier");
        pd.prefix_expr = parse_expr();
        expect(TokenKind::RParen, "Expected ')' after prefix string");
        Token sm = expect(TokenKind::Semi, "Expected ';' after prefix declaration");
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
            Token nm = expect(TokenKind::Ident, "Expected cache identifier");
            st->cache_decl.name      = nm.text;
            st->cache_decl.name_span = nm.span;
            expect(TokenKind::Colon, "Expected ':' after cache name");
            Token mode_tok = expect(TokenKind::Ident, "Expected cache mode ('Append', 'Ring', or 'Set')");
            if (mode_tok.text == "Append")      st->cache_decl.mode = CacheMode::Append;
            else if (mode_tok.text == "Ring")   st->cache_decl.mode = CacheMode::Ring;
            else if (mode_tok.text == "Set")    st->cache_decl.mode = CacheMode::Set;
            else error(mode_tok.span, "Unknown cache mode '" + mode_tok.text + "' (expected Append, Ring, or Set)");

            expect(TokenKind::Lt, "Expected '<dtype>' after cache mode");
            Token dt_tok = expect(TokenKind::Ident, "Expected cache dtype");
            auto dt = parse_oom_dtype(dt_tok.text);
            if (!dt.has_value()) {
                error(dt_tok.span, "Unknown cache dtype '" + dt_tok.text + "'");
            } else {
                st->cache_decl.dtype = *dt;
            }
            expect(TokenKind::Gt, "Expected '>' after cache dtype");
            expect(TokenKind::LBracket, "Expected '[length, feature_dim]' for cache declaration");
            st->cache_decl.len_expr = parse_expr();
            expect(TokenKind::Comma, "Expected ',' between cache length and feature_dim");
            parse_dim_expr(st->cache_decl.dim_expr);
            expect(TokenKind::RBracket, "Expected ']' after cache shape");
            Token sm = expect(TokenKind::Semi, "Expected ';' after cache declaration");
            st->cache_decl.span = merge_span(start, sm.span);
            st->span            = st->cache_decl.span;
            return st;
        }
        if (check(TokenKind::KwLayer)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::Layer;
            SourceSpan start = advance().span;
            Token nm = expect(TokenKind::Ident, "Expected layer group identifier");
            st->layer_decl.name      = nm.text;
            st->layer_decl.name_span = nm.span;
            expect(TokenKind::LBracket, "Expected '[count]' after layer identifier");
            st->layer_decl.count_expr = parse_expr();
            expect(TokenKind::RBracket, "Expected ']' after layer count");
            expect(TokenKind::LParen, "Expected '(prefix_pattern)' after layer count");
            st->layer_decl.prefix_expr = parse_expr();
            expect(TokenKind::RParen, "Expected ')' after layer prefix pattern");
            expect(TokenKind::LBrace, "Expected '{' for layer block body");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (check(TokenKind::KwWeight)) {
                    st->layer_decl.weights.push_back(parse_weight_decl());
                } else if (check(TokenKind::KwPrefix)) {
                    st->layer_decl.prefixes.push_back(parse_prefix_decl());
                } else {
                    error(peek().span, "Expected 'weight' or 'prefix' inside layer block");
                    sync_stmt();
                }
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close layer block");
            st->layer_decl.span = merge_span(start, rb.span);
            st->span            = st->layer_decl.span;
            return st;
        }
        error(peek().span, "Unexpected token '" + peek().text + "' inside 'fn arch'");
        sync_stmt();
        return nullptr;
    }

    StmtPtr parse_let_stmt() {
        auto st = std::make_shared<Stmt>();
        SourceSpan start = expect(TokenKind::KwLet, "Expected 'let'").span;

        // Multi-output tuple destructuring: let (a, b, ...) = expr;
        if (match(TokenKind::LParen)) {
            st->kind = Stmt::Kind::TupleLet;
            do {
                Token tn = expect(TokenKind::Ident, "Expected identifier in tuple binding");
                st->tuple_names.push_back(tn.text);
                st->tuple_spans.push_back(tn.span);
            } while (match(TokenKind::Comma));
            expect(TokenKind::RParen, "Expected ')' in tuple binding");
            expect(TokenKind::Eq, "Expected '=' in tuple binding");
            st->expr = parse_expr();
            Token sm = expect(TokenKind::Semi, "Expected ';' after tuple let statement");
            st->span = merge_span(start, sm.span);
            return st;
        }

        st->kind   = Stmt::Kind::Let;
        st->is_mut = match(TokenKind::KwMut);
        Token nm   = expect(TokenKind::Ident, "Expected variable name after 'let'");
        st->name      = nm.text;
        st->name_span = nm.span;
        if (match(TokenKind::Colon)) {
            TensorTypeNode tt;
            if (parse_tensor_type(tt)) {
                st->type_ann = std::move(tt);
            }
        }
        expect(TokenKind::Eq, "Expected '=' in let binding");
        st->expr = parse_expr();
        Token sm = expect(TokenKind::Semi, "Expected ';' after let statement");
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
            Token sm = expect(TokenKind::Semi, "Expected ';' after return expression");
            st->span = merge_span(start, sm.span);
            return st;
        }

        if (check(TokenKind::KwFor)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::For;
            SourceSpan start = advance().span;
            Token var = expect(TokenKind::Ident, "Expected loop variable after 'for'");
            st->name      = var.text;
            st->name_span = var.span;
            expect(TokenKind::KwIn, "Expected 'in' after loop variable");
            st->range_start = parse_expr();
            expect(TokenKind::DotDot, "Expected '..' range operator in for loop");
            st->range_end = parse_expr();
            expect(TokenKind::LBrace, "Expected '{' to open for loop body");
            while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                if (auto sub = parse_fwd_stmt()) st->body.push_back(std::move(sub));
            }
            Token rb = expect(TokenKind::RBrace, "Expected '}' to close for loop");
            st->span = merge_span(start, rb.span);
            return st;
        }

        if (check(TokenKind::KwIf)) {
            return parse_if_stmt();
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
            Token sm = expect(TokenKind::Semi, "Expected ';' after assignment");
            st->span = merge_span(nm.span, sm.span);
            return st;
        }

        // Expression statement (e.g. `branch >> hc_inject(hyper, inj_w);`)
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::ExprStmt;
        SourceSpan start = peek().span;
        st->expr = parse_expr();
        Token sm = expect(TokenKind::Semi, "Expected ';' after expression");
        st->span = merge_span(start, sm.span);
        return st;
    }

    StmtPtr parse_if_stmt() {
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::If;
        SourceSpan start = expect(TokenKind::KwIf, "Expected 'if'").span;
        st->expr = parse_expr();
        expect(TokenKind::LBrace, "Expected '{' after if condition");
        while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
            if (auto sub = parse_fwd_stmt()) st->body.push_back(std::move(sub));
        }
        Token end_tok = expect(TokenKind::RBrace, "Expected '}' to close if block");
        if (match(TokenKind::KwElse)) {
            if (check(TokenKind::KwIf)) {
                auto elif = parse_if_stmt();
                end_tok.span = elif->span;
                st->else_body.push_back(std::move(elif));
            } else {
                expect(TokenKind::LBrace, "Expected '{' after 'else'");
                while (!check(TokenKind::RBrace) && !check(TokenKind::Eof)) {
                    if (auto sub = parse_fwd_stmt()) st->else_body.push_back(std::move(sub));
                }
                end_tok = expect(TokenKind::RBrace, "Expected '}' to close else block");
            }
        }
        st->span = merge_span(start, end_tok.span);
        return st;
    }

    // Precedence hierarchy:
    // pipe (>>) -> ternary (? :) -> or (||) -> and (&&) -> eq (== !=) -> cmp (< <= > >=)
    // -> add (+ -) -> mul (* / %) -> unary (! -) -> postfix (. () []) -> primary
    ExprPtr parse_expr() {
        return parse_pipe();
    }

    ExprPtr parse_pipe() {
        ExprPtr lhs = parse_ternary();
        while (match(TokenKind::Pipe)) {
            ExprPtr rhs = parse_ternary();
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
            expect(TokenKind::Colon, "Expected ':' in ternary expression");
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
            node->span = merge_span(node->lhs->span, node->rhs->span);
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
            node->span = merge_span(node->lhs->span, node->rhs->span);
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
            node->span = merge_span(node->lhs->span, node->rhs->span);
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
            node->span = merge_span(node->lhs->span, node->rhs->span);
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
            node->span = merge_span(node->lhs->span, node->rhs->span);
            lhs = std::move(node);
        }
        return lhs;
    }

    ExprPtr parse_mul() {
        ExprPtr lhs = parse_unary();
        while (check(TokenKind::Star) || check(TokenKind::Slash) || check(TokenKind::Percent)) {
            Token op = advance();
            ExprPtr rhs = parse_unary();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op   = op.kind;
            node->lhs  = std::move(lhs);
            node->rhs  = std::move(rhs);
            node->span = merge_span(node->lhs->span, node->rhs->span);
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
            if (match(TokenKind::Dot)) {
                Token field = expect(TokenKind::Ident, "Expected member name after '.'");
                auto node = std::make_shared<Expr>();
                node->kind    = Expr::Kind::Member;
                node->lhs     = std::move(cur);
                node->str_val = field.text;
                node->span    = merge_span(node->lhs->span, field.span);
                cur = std::move(node);
            } else if (match(TokenKind::LBracket)) {
                ExprPtr idx = parse_expr();
                Token rb = expect(TokenKind::RBracket, "Expected ']' after index expression");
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
                        NamedArg arg;
                        if (check(TokenKind::Ident) && check(TokenKind::Eq, 1)) {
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
                Token rp = expect(TokenKind::RParen, "Expected ')' after call arguments");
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
            expect(TokenKind::RParen, "Expected ')' after parenthesized expression");
            return inner;
        }
        if (match(TokenKind::LBracket)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::ListLit;
            SourceSpan start = t.span;
            if (!check(TokenKind::RBracket)) {
                do {
                    node->elements.push_back(parse_expr());
                } while (match(TokenKind::Comma));
            }
            Token rb = expect(TokenKind::RBracket, "Expected ']' after list literal");
            node->span = merge_span(start, rb.span);
            return node;
        }

        error(t.span, "Unexpected token '" + t.text + "' in expression");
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

bool resolve_oom_import(const std::string& import_path,
                        const std::string& base_dir,
                        std::string&       out_source,
                        std::string&       out_resolved_id,
                        std::string*       out_disk_path) {
    namespace fs = std::filesystem;
    if (import_path.empty()) return false;

    const fs::path raw_p(import_path);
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
    const std::string norm_virt = normalize_virtual_path(import_path);
    {
        std::lock_guard<std::mutex> lk(virtual_oom_mutex());
        auto it = virtual_oom_files().find(norm_virt);
        if (it != virtual_oom_files().end()) {
            out_source      = it->second;
            out_resolved_id = "virtual://" + norm_virt;
            if (out_disk_path) {
                std::error_code ec;
                fs::path arch_cand = fs::path("arch") / norm_virt;
                if (fs::is_regular_file(arch_cand, ec)) {
                    *out_disk_path = fs::weakly_canonical(arch_cand, ec).string();
                } else {
                    out_disk_path->clear();
                }
            }
            return true;
        }
    }

    // 4. Fallback to local `arch/<import_path>` on disk
    {
        fs::path arch_cand = (fs::path("arch") / raw_p).lexically_normal();
        std::string src;
        if (read_disk_file(arch_cand, src)) {
            std::error_code ec;
            std::string norm = fs::weakly_canonical(arch_cand, ec).string();
            if (norm.empty()) norm = arch_cand.string();
            out_source      = std::move(src);
            out_resolved_id = norm;
            if (out_disk_path) *out_disk_path = norm;
            return true;
        }
    }

    return false;
}

} // namespace llmoo::oom
