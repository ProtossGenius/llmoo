#include "llmoo/oom/token.hpp"

#include <cctype>
#include <cstdio>
#include <unordered_map>

namespace llmoo::oom {

const char* token_kind_name(TokenKind k) noexcept {
    switch (k) {
        case TokenKind::Eof:        return "end of file";
        case TokenKind::Invalid:    return "invalid token";
        case TokenKind::Ident:      return "identifier";
        case TokenKind::IntLit:     return "integer literal";
        case TokenKind::FloatLit:   return "float literal";
        case TokenKind::StringLit:  return "string literal";
        case TokenKind::KwFn:       return "'fn'";
        case TokenKind::KwLet:      return "'let'";
        case TokenKind::KwMut:      return "'mut'";
        case TokenKind::KwFor:      return "'for'";
        case TokenKind::KwIn:       return "'in'";
        case TokenKind::KwIf:       return "'if'";
        case TokenKind::KwElse:     return "'else'";
        case TokenKind::KwReturn:   return "'return'";
        case TokenKind::KwWeight:   return "'weight'";
        case TokenKind::KwCache:    return "'cache'";
        case TokenKind::KwLayer:    return "'layer'";
        case TokenKind::KwPrefix:   return "'prefix'";
        case TokenKind::KwBlock:    return "'block'";
        case TokenKind::KwOptional: return "'optional'";
        case TokenKind::KwFallback: return "'fallback'";
        case TokenKind::KwInit:     return "'init'";
        case TokenKind::KwFrozen:   return "'frozen'";
        case TokenKind::KwTrue:     return "'true'";
        case TokenKind::KwFalse:    return "'false'";
        case TokenKind::KwImport:    return "'import'";
        case TokenKind::KwImportCpp: return "'importcpp'";
        case TokenKind::KwWhile:     return "'while'";
        case TokenKind::KwAs:        return "'as'";
        case TokenKind::KwMapping:  return "'mapping'";
        case TokenKind::At:         return "'@'";
        case TokenKind::Pipe:       return "'>>'";
        case TokenKind::Arrow:      return "'->'";
        case TokenKind::DotDot:     return "'..'";
        case TokenKind::Dot:        return "'.'";
        case TokenKind::Comma:      return "','";
        case TokenKind::Colon:      return "':'";
        case TokenKind::Semi:       return "';'";
        case TokenKind::Question:   return "'?'";
        case TokenKind::LParen:     return "'('";
        case TokenKind::RParen:     return "')'";
        case TokenKind::LBrace:     return "'{'";
        case TokenKind::RBrace:     return "'}'";
        case TokenKind::LBracket:   return "'['";
        case TokenKind::RBracket:   return "']'";
        case TokenKind::Plus:       return "'+'";
        case TokenKind::Minus:      return "'-'";
        case TokenKind::Star:       return "'*'";
        case TokenKind::Slash:      return "'/'";
        case TokenKind::Percent:    return "'%'";
        case TokenKind::Eq:         return "'='";
        case TokenKind::EqEq:       return "'=='";
        case TokenKind::BangEq:     return "'!='";
        case TokenKind::Lt:         return "'<'";
        case TokenKind::LtEq:       return "'<='";
        case TokenKind::Gt:         return "'>'";
        case TokenKind::GtEq:       return "'>='";
        case TokenKind::AmpAmp:     return "'&&'";
        case TokenKind::BarBar:     return "'||'";
        case TokenKind::Bang:       return "'!'";
    }
    return "unknown token";
}

namespace {

const std::unordered_map<std::string, TokenKind>& oom_keywords() {
    static const std::unordered_map<std::string, TokenKind> kKeywords = {
        {"fn",       TokenKind::KwFn},
        {"let",      TokenKind::KwLet},
        {"mut",      TokenKind::KwMut},
        {"for",      TokenKind::KwFor},
        {"in",       TokenKind::KwIn},
        {"if",       TokenKind::KwIf},
        {"else",     TokenKind::KwElse},
        {"return",   TokenKind::KwReturn},
        {"weight",   TokenKind::KwWeight},
        {"cache",    TokenKind::KwCache},
        {"layer",    TokenKind::KwLayer},
        {"prefix",   TokenKind::KwPrefix},
        {"block",    TokenKind::KwBlock},
        {"optional", TokenKind::KwOptional},
        {"fallback", TokenKind::KwFallback},
        {"init",     TokenKind::KwInit},
        {"frozen",   TokenKind::KwFrozen},
        {"true",     TokenKind::KwTrue},
        {"false",    TokenKind::KwFalse},
        {"import",    TokenKind::KwImport},
        {"importcpp", TokenKind::KwImportCpp},
        {"while",     TokenKind::KwWhile},
        {"as",        TokenKind::KwAs},
        {"mapping",  TokenKind::KwMapping},
    };
    return kKeywords;
}

bool is_oom_dtype_keyword(const std::string& s) noexcept {
    return s == "f32" || s == "f16" || s == "bf16" || s == "i32" || s == "i64" ||
           s == "q8_0" || s == "q4_0" || s == "q4_1" || s == "q5_0" ||
           s == "q4_k" || s == "q6_k" || s == "iq4_xs";
}

} // namespace

bool is_valid_oom_ident(const std::string& s) noexcept {
    if (s.empty()) return false;
    unsigned char first = static_cast<unsigned char>(s[0]);
    if (!std::isalpha(first) && first != '_') return false;
    for (size_t i = 1; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (!std::isalnum(c) && c != '_') return false;
    }
    if (oom_keywords().count(s) > 0) return false;
    if (is_oom_dtype_keyword(s)) return false;
    return true;
}

std::vector<Token> tokenize(const std::string& source, std::vector<Diagnostic>& out_diags) {
    const auto& kKeywords = oom_keywords();

    std::vector<Token> tokens;
    const size_t n = source.size();
    size_t i = 0;
    int line = 0;
    int col  = 0;

    auto advance = [&]() -> char {
        char c = source[i++];
        if (c == '\n') {
            ++line;
            col = 0;
        } else {
            ++col;
        }
        return c;
    };

    while (i < n) {
        char c = source[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            advance();
            continue;
        }
        // Line comment: // ...
        if (c == '/' && i + 1 < n && source[i + 1] == '/') {
            while (i < n && source[i] != '\n') advance();
            continue;
        }
        // Hash line comment or shebang: # ... (including line-1 #!llmoo / #!/usr/bin/env llmoo)
        if (c == '#') {
            while (i < n && source[i] != '\n') advance();
            continue;
        }
        // Block comment: /* ... */
        if (c == '/' && i + 1 < n && source[i + 1] == '*') {
            int sl = line, sc = col;
            advance();
            advance();
            bool closed = false;
            while (i + 1 < n) {
                if (source[i] == '*' && source[i + 1] == '/') {
                    advance();
                    advance();
                    closed = true;
                    break;
                }
                advance();
            }
            if (!closed) {
                out_diags.push_back({
                    Diagnostic::Severity::Error,
                    {sl, sc, sl, sc + 2},
                    "Unterminated block comment: reached end of file before finding closing '*/'",
                    "E001",
                    "block comment starts here",
                    "close the comment with '*/' or switch to '//' single-line comments"
                });
                break;
            }
            continue;
        }

        int sl = line, sc = col;

        // String literal
        if (c == '"') {
            advance();
            std::string val;
            bool closed = false;
            while (i < n) {
                char ch = advance();
                if (ch == '"') {
                    closed = true;
                    break;
                }
                if (ch == '\\' && i < n) {
                    char esc = advance();
                    switch (esc) {
                        case 'n':  val.push_back('\n'); break;
                        case 't':  val.push_back('\t'); break;
                        case 'r':  val.push_back('\r'); break;
                        case '\\': val.push_back('\\'); break;
                        case '"':  val.push_back('"');  break;
                        default:   val.push_back(esc);  break;
                    }
                } else {
                    val.push_back(ch);
                }
            }
            if (!closed) {
                out_diags.push_back({
                    Diagnostic::Severity::Error,
                    {sl, sc, line, col},
                    "Unterminated string literal: missing closing double quote '\"'",
                    "E002",
                    "string starts here but never closes",
                    "add a closing '\"' at the end of the string literal"
                });
            }
            tokens.push_back({TokenKind::StringLit, std::move(val), {sl, sc, line, col}});
            continue;
        }

        // Number literal (integer or float with optional scientific notation)
        if (std::isdigit(static_cast<unsigned char>(c))) {
            std::string num;
            bool is_float = false;
            while (i < n && std::isdigit(static_cast<unsigned char>(source[i]))) {
                num.push_back(advance());
            }
            if (i < n && source[i] == '.' && (i + 1 < n && source[i + 1] != '.')) {
                is_float = true;
                num.push_back(advance());
                while (i < n && std::isdigit(static_cast<unsigned char>(source[i]))) {
                    num.push_back(advance());
                }
            }
            if (i < n && (source[i] == 'e' || source[i] == 'E')) {
                is_float = true;
                num.push_back(advance());
                if (i < n && (source[i] == '+' || source[i] == '-')) {
                    num.push_back(advance());
                }
                size_t exp_digits = 0;
                while (i < n && std::isdigit(static_cast<unsigned char>(source[i]))) {
                    num.push_back(advance());
                    ++exp_digits;
                }
                if (exp_digits == 0) {
                    out_diags.push_back({
                        Diagnostic::Severity::Error,
                        {sl, sc, line, col},
                        "Malformed float literal '" + num + "': missing exponent digits after 'e'/'E'",
                        "E004",
                        "incomplete scientific notation",
                        "provide integer exponent digits, e.g. '1e-5' or '2.5e3'"
                    });
                }
            }
            tokens.push_back({is_float ? TokenKind::FloatLit : TokenKind::IntLit, std::move(num), {sl, sc, line, col}});
            continue;
        }

        // Identifier or keyword
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            std::string id;
            while (i < n && (std::isalnum(static_cast<unsigned char>(source[i])) || source[i] == '_')) {
                id.push_back(advance());
            }
            auto kit = kKeywords.find(id);
            TokenKind kind = (kit != kKeywords.end()) ? kit->second : TokenKind::Ident;
            tokens.push_back({kind, std::move(id), {sl, sc, line, col}});
            continue;
        }

        // Two-character tokens
        char nxt = (i + 1 < n) ? source[i + 1] : '\0';
        auto emit2 = [&](TokenKind k, const char* txt) {
            advance();
            advance();
            tokens.push_back({k, txt, {sl, sc, line, col}});
        };
        if (c == '>' && nxt == '>') { emit2(TokenKind::Pipe, ">>"); continue; }
        if (c == '-' && nxt == '>') { emit2(TokenKind::Arrow, "->"); continue; }
        if (c == '.' && nxt == '.') { emit2(TokenKind::DotDot, ".."); continue; }
        if (c == '=' && nxt == '=') { emit2(TokenKind::EqEq, "=="); continue; }
        if (c == '!' && nxt == '=') { emit2(TokenKind::BangEq, "!="); continue; }
        if (c == '<' && nxt == '=') { emit2(TokenKind::LtEq, "<="); continue; }
        if (c == '>' && nxt == '=') { emit2(TokenKind::GtEq, ">="); continue; }
        if (c == '&' && nxt == '&') { emit2(TokenKind::AmpAmp, "&&"); continue; }
        if (c == '|' && nxt == '|') { emit2(TokenKind::BarBar, "||"); continue; }

        // Single-character tokens
        advance();
        std::string s1(1, c);
        TokenKind k1 = TokenKind::Invalid;
        switch (c) {
            case '@': k1 = TokenKind::At;       break;
            case '.': k1 = TokenKind::Dot;      break;
            case ',': k1 = TokenKind::Comma;    break;
            case ':': k1 = TokenKind::Colon;    break;
            case ';': k1 = TokenKind::Semi;     break;
            case '?': k1 = TokenKind::Question; break;
            case '(': k1 = TokenKind::LParen;   break;
            case ')': k1 = TokenKind::RParen;   break;
            case '{': k1 = TokenKind::LBrace;   break;
            case '}': k1 = TokenKind::RBrace;   break;
            case '[': k1 = TokenKind::LBracket; break;
            case ']': k1 = TokenKind::RBracket; break;
            case '+': k1 = TokenKind::Plus;     break;
            case '-': k1 = TokenKind::Minus;    break;
            case '*': k1 = TokenKind::Star;     break;
            case '/': k1 = TokenKind::Slash;    break;
            case '%': k1 = TokenKind::Percent;  break;
            case '=': k1 = TokenKind::Eq;       break;
            case '<': k1 = TokenKind::Lt;       break;
            case '>': k1 = TokenKind::Gt;       break;
            case '!': k1 = TokenKind::Bang;     break;
            default: {
                std::string hint;
                if (c == '\'') {
                    hint = ".oom string literals use double quotes '\"...\"', not single quotes";
                } else if (c == '&') {
                    hint = "use '&&' for logical AND";
                } else if (c == '|') {
                    hint = "use '||' for logical OR, or '>>' for tensor pipelines";
                } else {
                    hint = "remove this unexpected character or check for non-ASCII punctuation";
                }
                char hex_buf[16];
                std::snprintf(hex_buf, sizeof(hex_buf), "0x%02X", static_cast<unsigned char>(c));
                std::string shown = std::isprint(static_cast<unsigned char>(c))
                                        ? ("'" + s1 + "'")
                                        : (std::string("byte ") + hex_buf);
                out_diags.push_back({
                    Diagnostic::Severity::Error,
                    {sl, sc, line, col},
                    "Unexpected character " + shown + " in .oom source",
                    "E003",
                    "unrecognized character",
                    std::move(hint)
                });
                break;
            }
        }
        if (k1 != TokenKind::Invalid) {
            tokens.push_back({k1, std::move(s1), {sl, sc, line, col}});
        }
    }

    tokens.push_back({TokenKind::Eof, "", {line, col, line, col}});
    return tokens;
}

} // namespace llmoo::oom
