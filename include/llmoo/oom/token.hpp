#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llmoo::oom {

// 0-indexed line/column span (matches LSP Position directly)
struct SourceSpan {
    int line     = 0;
    int col      = 0;
    int end_line = 0;
    int end_col  = 0;

    bool contains(int l, int c) const noexcept {
        if (l < line || l > end_line) return false;
        if (l == line && c < col) return false;
        if (l == end_line && c > end_col) return false;
        return true;
    }
};

enum class TokenKind : uint8_t {
    Eof,
    Invalid,
    // Literals & Identifiers
    Ident,
    IntLit,
    FloatLit,
    StringLit,
    // Keywords
    KwFn,
    KwLet,
    KwMut,
    KwFor,
    KwIn,
    KwIf,
    KwElse,
    KwReturn,
    KwWeight,
    KwCache,
    KwLayer,
    KwPrefix,
    KwBlock,
    KwOptional,
    KwFallback,
    KwInit,
    KwFrozen,
    KwTrue,
    KwFalse,
    KwImport,
    KwImportCpp,
    KwWhile,
    KwAs,
    KwMapping,
    // Symbols & Operators
    At,         // @
    Pipe,       // >>
    Arrow,      // ->
    DotDot,     // ..
    Dot,        // .
    Comma,      // ,
    Colon,      // :
    Semi,       // ;
    Question,   // ?
    LParen,     // (
    RParen,     // )
    LBrace,     // {
    RBrace,     // }
    LBracket,   // [
    RBracket,   // ]
    Plus,       // +
    Minus,      // -
    Star,       // *
    Slash,      // /
    Percent,    // %
    Eq,         // =
    EqEq,       // ==
    BangEq,     // !=
    Lt,         // <
    LtEq,       // <=
    Gt,         // >
    GtEq,       // >=
    AmpAmp,     // &&
    BarBar,     // ||
    Bang,       // !
};

struct Token {
    TokenKind   kind = TokenKind::Eof;
    std::string text;
    SourceSpan  span;
};

struct Diagnostic {
    enum class Severity : uint8_t { Error = 1, Warning = 2, Info = 3 };
    Severity    severity = Severity::Error;
    SourceSpan  span;
    std::string message;
    std::string code;   // Machine-readable diagnostic code (e.g. "E012", "W001")
    std::string detail; // Short inline annotation shown next to the caret underline
    std::string hint;   // Actionable fix suggestion ("= hint: ...")
};

std::vector<Token> tokenize(const std::string& source, std::vector<Diagnostic>& out_diags);
const char*        token_kind_name(TokenKind k) noexcept;
bool               is_valid_oom_ident(const std::string& s) noexcept;

} // namespace llmoo::oom
