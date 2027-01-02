#include "llmoo/model/tokenizer.hpp"
#include "llmoo/core/json.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cctype>
#include <climits>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>

namespace llmoo {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

size_t utf8_char_len(unsigned char lead) {
    if ((lead & 0x80) == 0) return 1;
    if ((lead & 0xE0) == 0xC0) return 2;
    if ((lead & 0xF0) == 0xE0) return 3;
    if ((lead & 0xF8) == 0xF0) return 4;
    return 1;
}

uint32_t decode_utf8_cp(const std::string& s, size_t pos, size_t& out_len) {
    unsigned char c0 = static_cast<unsigned char>(s[pos]);
    out_len = utf8_char_len(c0);
    if (pos + out_len > s.size()) {
        out_len = 1;
        return c0;
    }
    if (out_len == 1) return c0;
    if (out_len == 2) return ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
    if (out_len == 3) {
        return ((c0 & 0x0F) << 12) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
               (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
    }
    return ((c0 & 0x07) << 18) |
           ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
}

// 轻量 Unicode 类别判定（精确覆盖 ASCII、拉丁扩展、CJK 统一表意文字、中日韩标点与空白）
bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0 || cp == 0x3000 || (cp >= 0x2000 && cp <= 0x200A);
}

bool is_unicode_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
}

bool is_unicode_letter_or_mark(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) return true; // Latin Extended
    if (cp >= 0x0300 && cp <= 0x036F) return true; // Combining Marks
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek & Cyrillic
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana / Katakana
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat
    if (cp >= 0x20000 && cp <= 0x2CEAF) return true; // CJK Ext B-F
    return false;
}

bool base64_decode(const std::string& in, std::string& out) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        int8_t d = kDec[c];
        if (d == -2) break; // '='
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

// 精确实现 Qwen4 / GPT-4 / Tiktoken pat_str 预分词规则：
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> pretokenize_qwen4(const std::string& text) {
    std::vector<std::string> chunks;
    const size_t n = text.size();
    size_t i = 0;

    auto match_contraction = [&](size_t pos) -> size_t {
        if (pos + 1 >= n || text[pos] != '\'') return 0;
        char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos + 1])));
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (pos + 2 < n) {
            char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos + 2])));
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        return 0;
    };

    while (i < n) {
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (size_t clen = match_contraction(i); clen > 0) {
            chunks.push_back(text.substr(i, clen));
            i += clen;
            continue;
        }

        size_t l0 = 0;
        uint32_t cp0 = decode_utf8_cp(text, i, l0);

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter_or_mark(cp0)) {
            size_t start = i;
            i += l0;
            while (i < n) {
                size_t lk = 0;
                uint32_t cpk = decode_utf8_cp(text, i, lk);
                if (!is_unicode_letter_or_mark(cpk)) break;
                i += lk;
            }
            chunks.push_back(text.substr(start, i - start));
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_unicode_digit(cp0) && i + l0 < n) {
            size_t l1 = 0;
            uint32_t cp1 = decode_utf8_cp(text, i + l0, l1);
            if (is_unicode_letter_or_mark(cp1)) {
                size_t start = i;
                i += l0 + l1;
                while (i < n) {
                    size_t lk = 0;
                    uint32_t cpk = decode_utf8_cp(text, i, lk);
                    if (!is_unicode_letter_or_mark(cpk)) break;
                    i += lk;
                }
                chunks.push_back(text.substr(start, i - start));
                continue;
            }
        }

        // 3. \p{N} (单个数字)
        if (is_unicode_digit(cp0)) {
            chunks.push_back(text.substr(i, l0));
            i += l0;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        auto is_punct_or_sym = [](uint32_t cp) {
            return !is_unicode_space(cp) && !is_unicode_letter_or_mark(cp) && !is_unicode_digit(cp);
        };
        if (is_punct_or_sym(cp0) || (cp0 == ' ' && i + 1 < n && [&]() {
                size_t l1 = 0;
                uint32_t cp1 = decode_utf8_cp(text, i + 1, l1);
                return is_punct_or_sym(cp1);
            }())) {
            size_t start = i;
            if (cp0 == ' ') i += 1;
            while (i < n) {
                size_t lk = 0;
                uint32_t cpk = decode_utf8_cp(text, i, lk);
                if (!is_punct_or_sym(cpk)) break;
                i += lk;
            }
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(cp0)) {
            size_t start = i;
            size_t last_nl = std::string::npos;
            size_t scan = i;
            while (scan < n) {
                size_t lk = 0;
                uint32_t cpk = decode_utf8_cp(text, scan, lk);
                if (!is_unicode_space(cpk)) break;
                if (cpk == '\r' || cpk == '\n') last_nl = scan + lk;
                scan += lk;
            }
            if (last_nl != std::string::npos) {
                chunks.push_back(text.substr(start, last_nl - start));
                i = last_nl;
                continue;
            }
            // \s+(?!\S)（保留最后一个空格给后续词）或末尾 \s+
            if (scan < n && scan - start > l0) {
                // 回退最后一个空白字符
                size_t prev = start;
                while (prev < scan) {
                    size_t lk = 0;
                    decode_utf8_cp(text, prev, lk);
                    if (prev + lk == scan) break;
                    prev += lk;
                }
                if (prev > start) {
                    chunks.push_back(text.substr(start, prev - start));
                    i = prev;
                    continue;
                }
            }
            chunks.push_back(text.substr(start, scan - start));
            i = scan;
            continue;
        }

        chunks.push_back(text.substr(i, l0));
        i += l0;
    }

    return chunks;
}

// Tiktoken 字节级 BPE 合并（严格按 mergeable_ranks 中最小 rank 迭代合并相邻字节片段）
void tiktoken_bpe_encode_piece(const std::string& piece,
                               const std::unordered_map<std::string, int32_t>& ranks,
                               std::vector<int32_t>& out_ids) {
    if (piece.empty()) return;
    if (auto it = ranks.find(piece); it != ranks.end()) {
        out_ids.push_back(it->second);
        return;
    }

    // parts[i] = 片段起止偏移（[parts[i], parts[i+1])）
    std::vector<size_t> parts;
    parts.reserve(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) parts.push_back(i);

    auto get_rank = [&](size_t idx) -> int32_t {
        if (idx + 2 >= parts.size()) return std::numeric_limits<int32_t>::max();
        std::string merged(piece.data() + parts[idx], parts[idx + 2] - parts[idx]);
        auto it = ranks.find(merged);
        return (it != ranks.end()) ? it->second : std::numeric_limits<int32_t>::max();
    };

    while (parts.size() > 2) {
        int32_t min_rank = std::numeric_limits<int32_t>::max();
        size_t  min_idx  = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            int32_t r = get_rank(i);
            if (r < min_rank) {
                min_rank = r;
                min_idx  = i;
            }
        }
        if (min_idx == std::numeric_limits<size_t>::max()) break;
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(min_idx + 1));
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        std::string tok(piece.data() + parts[i], parts[i + 1] - parts[i]);
        auto it = ranks.find(tok);
        if (it != ranks.end()) {
            out_ids.push_back(it->second);
        }
    }
}

// 轻量 GPT-2/Qwen2 GGUF 预分词器
std::vector<std::string> pretokenize_utf8(const std::string& text) {
    std::vector<std::string> chunks;
    const size_t n = text.size();
    size_t i = 0;

    auto is_ascii_letter = [](unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    auto is_ascii_digit = [](unsigned char c) {
        return (c >= '0' && c <= '9');
    };
    auto is_ascii_space = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };

    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '\r' || c == '\n') {
            size_t start = i;
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }
        if (is_ascii_digit(c)) {
            chunks.push_back(text.substr(i, 1));
            ++i;
            continue;
        }
        if (c == ' ' && i + 1 < n) {
            unsigned char nxt = static_cast<unsigned char>(text[i + 1]);
            if (is_ascii_letter(nxt)) {
                size_t start = i;
                i += 1;
                while (i < n && is_ascii_letter(static_cast<unsigned char>(text[i]))) ++i;
                chunks.push_back(text.substr(start, i - start));
                continue;
            }
            if (!is_ascii_space(nxt) && !is_ascii_digit(nxt) && nxt < 0x80) {
                size_t start = i;
                i += 1;
                while (i < n) {
                    unsigned char k = static_cast<unsigned char>(text[i]);
                    if (is_ascii_space(k) || is_ascii_letter(k) || is_ascii_digit(k) || k >= 0x80) break;
                    ++i;
                }
                chunks.push_back(text.substr(start, i - start));
                continue;
            }
        }
        if (is_ascii_letter(c)) {
            size_t start = i;
            while (i < n && is_ascii_letter(static_cast<unsigned char>(text[i]))) ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }
        if (is_ascii_space(c)) {
            size_t start = i;
            while (i < n && text[i] == ' ') ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }
        if (c >= 0x80) {
            size_t start = i;
            while (i < n && static_cast<unsigned char>(text[i]) >= 0x80) {
                size_t clen = utf8_char_len(static_cast<unsigned char>(text[i]));
                i = std::min(n, i + clen);
            }
            chunks.push_back(text.substr(start, i - start));
            continue;
        }
        chunks.push_back(text.substr(i, 1));
        ++i;
    }
    return chunks;
}

} // namespace

void ByteBpeTokenizer::init(const VocabData& vocab) {
    is_tiktoken_      = false;
    vocab_tokens_     = vocab.tokens;
    vocab_scores_     = vocab.scores;
    is_spm_score_bpe_ = (!vocab.scores.empty() && vocab.merges.empty() && vocab.scores.size() == vocab.tokens.size());
    tok_to_id_.clear();
    special_to_id_.clear();
    special_list_.clear();
    special_lead_.fill(false);
    tok_to_id_.reserve(vocab.tokens.size());
    for (size_t i = 0; i < vocab.tokens.size(); ++i) {
        const std::string& tok = vocab.tokens[i];
        tok_to_id_[tok] = static_cast<int32_t>(i);
        const bool is_ctrl = (i < vocab.token_types.size() && vocab.token_types[i] == 3);
        const bool is_angle_special =
            (tok.size() >= 4 && tok.compare(0, 2, "<|") == 0 && tok.compare(tok.size() - 2, 2, "|>") == 0);
        if ((is_ctrl || is_angle_special) && !tok.empty()) {
            special_to_id_[tok] = static_cast<int32_t>(i);
            special_list_.push_back(tok);
            special_lead_[static_cast<unsigned char>(tok[0])] = true;
        }
    }
    std::sort(special_list_.begin(), special_list_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(vocab.merges.size());
    for (size_t i = 0; i < vocab.merges.size(); ++i) {
        merge_ranks_[vocab.merges[i]] = static_cast<int32_t>(i);
    }

    unicode_to_byte_.clear();
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b)  is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_cp++;
        std::string u8 = codepoint_to_utf8(cp);
        byte_to_unicode_[static_cast<size_t>(b)] = u8;
        unicode_to_byte_[u8] = static_cast<uint8_t>(b);
    }

    // Store VocabData tokenizer control flags & bos_id in non-UTF8 >4-byte sentinel keys inside
    // unicode_to_byte_ (never collides with 1..4-byte UTF-8 lookups, copy/move/thread safe).
    uint8_t flags = 0;
    if (vocab.has_add_bos)          flags |= 1u << 0;
    if (vocab.add_bos)              flags |= 1u << 1;
    if (vocab.has_add_space_prefix) flags |= 1u << 2;
    if (vocab.add_space_prefix)     flags |= 1u << 3;
    unicode_to_byte_["\xff__llmoo_tok_flags"] = flags;
    const uint32_t bos_u32 = static_cast<uint32_t>(vocab.bos_id);
    unicode_to_byte_["\xff__llmoo_tok_bos0"] = static_cast<uint8_t>(bos_u32 & 0xFFu);
    unicode_to_byte_["\xff__llmoo_tok_bos1"] = static_cast<uint8_t>((bos_u32 >> 8) & 0xFFu);
    unicode_to_byte_["\xff__llmoo_tok_bos2"] = static_cast<uint8_t>((bos_u32 >> 16) & 0xFFu);
    unicode_to_byte_["\xff__llmoo_tok_bos3"] = static_cast<uint8_t>((bos_u32 >> 24) & 0xFFu);
}

bool ByteBpeTokenizer::load_hf_tokenizer_json(const std::string& model_dir_or_file) {
    namespace fs = std::filesystem;
    fs::path p(model_dir_or_file);
    fs::path tok_path = fs::is_directory(p) ? (p / "tokenizer.json") : p;
    if (!fs::exists(tok_path)) return false;

    std::ifstream ifs(tok_path);
    if (!ifs.is_open()) return false;

    nlohmann::json root;
    try {
        root = nlohmann::json::parse(ifs);
    } catch (...) {
        return false;
    }
    if (!root.is_object() || !root.contains("model") || !root["model"].is_object()) {
        return false;
    }

    const auto& model = root["model"];
    if (!model.contains("vocab") || !model["vocab"].is_object()) {
        return false;
    }

    VocabData vd;
    int32_t max_id = -1;
    const auto& vocab_obj = model["vocab"];
    for (auto it = vocab_obj.begin(); it != vocab_obj.end(); ++it) {
        if (it.value().is_number_integer()) {
            max_id = std::max(max_id, it.value().get<int32_t>());
        }
    }
    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& at : root["added_tokens"]) {
            if (at.is_object() && at.contains("id") && at["id"].is_number_integer()) {
                max_id = std::max(max_id, at["id"].get<int32_t>());
            }
        }
    }
    if (max_id < 0) return false;

    vd.tokens.assign(static_cast<size_t>(max_id) + 1, "");
    vd.token_types.assign(static_cast<size_t>(max_id) + 1, 1);

    for (auto it = vocab_obj.begin(); it != vocab_obj.end(); ++it) {
        if (!it.value().is_number_integer()) continue;
        int32_t id = it.value().get<int32_t>();
        if (id >= 0 && static_cast<size_t>(id) < vd.tokens.size()) {
            vd.tokens[static_cast<size_t>(id)] = it.key();
        }
    }

    std::vector<std::pair<std::string, int32_t>> added_specials;
    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& at : root["added_tokens"]) {
            if (!at.is_object() || !at.contains("id") || !at.contains("content")) continue;
            int32_t id = at["id"].get<int32_t>();
            std::string content = at["content"].get<std::string>();
            bool is_sp = at.value("special", false);
            if (id >= 0 && static_cast<size_t>(id) < vd.tokens.size()) {
                vd.tokens[static_cast<size_t>(id)] = content;
                if (is_sp) vd.token_types[static_cast<size_t>(id)] = 3;
            }
            if (!content.empty()) {
                added_specials.emplace_back(std::move(content), id);
            }
        }
    }

    if (model.contains("merges") && model["merges"].is_array()) {
        const auto& merges = model["merges"];
        vd.merges.reserve(merges.size());
        for (const auto& m : merges) {
            if (m.is_string()) {
                vd.merges.push_back(m.get<std::string>());
            } else if (m.is_array() && m.size() == 2 && m[0].is_string() && m[1].is_string()) {
                vd.merges.push_back(m[0].get<std::string>() + " " + m[1].get<std::string>());
            }
        }
    }

    init(vd);

    for (const auto& [content, id] : added_specials) {
        if (special_to_id_.find(content) == special_to_id_.end()) {
            special_to_id_[content] = id;
            special_list_.push_back(content);
            special_lead_[static_cast<unsigned char>(content[0])] = true;
        }
    }
    std::sort(special_list_.begin(), special_list_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
    return !vocab_tokens_.empty();
}

bool ByteBpeTokenizer::load_hf_vocab_merges(const std::string& model_dir) {
    namespace fs = std::filesystem;
    fs::path dir(model_dir);
    if (!fs::is_directory(dir)) dir = dir.parent_path();
    fs::path vocab_path  = dir / "vocab.json";
    fs::path merges_path = dir / "merges.txt";
    if (!fs::exists(vocab_path) || !fs::exists(merges_path)) return false;

    std::ifstream vifs(vocab_path);
    if (!vifs.is_open()) return false;
    nlohmann::json vocab_obj;
    try {
        vocab_obj = nlohmann::json::parse(vifs);
    } catch (...) {
        return false;
    }
    if (!vocab_obj.is_object()) return false;

    VocabData vd;
    int32_t max_id = -1;
    for (auto it = vocab_obj.begin(); it != vocab_obj.end(); ++it) {
        if (it.value().is_number_integer()) {
            max_id = std::max(max_id, it.value().get<int32_t>());
        }
    }

    std::vector<std::pair<std::string, int32_t>> added_specials;
    fs::path tcfg_path = dir / "tokenizer_config.json";
    if (fs::exists(tcfg_path)) {
        std::ifstream tifs(tcfg_path);
        if (tifs.is_open()) {
            try {
                nlohmann::json tcfg = nlohmann::json::parse(tifs);
                if (tcfg.is_object() && tcfg.contains("added_tokens_decoder") &&
                    tcfg["added_tokens_decoder"].is_object()) {
                    for (auto it = tcfg["added_tokens_decoder"].begin();
                         it != tcfg["added_tokens_decoder"].end(); ++it) {
                        int32_t id = static_cast<int32_t>(std::strtol(it.key().c_str(), nullptr, 10));
                        if (id < 0 || !it.value().is_object() || !it.value().contains("content")) continue;
                        std::string content = it.value()["content"].get<std::string>();
                        if (!content.empty()) {
                            max_id = std::max(max_id, id);
                            added_specials.emplace_back(std::move(content), id);
                        }
                    }
                }
            } catch (...) {
            }
        }
    }
    if (max_id < 0) return false;

    // Register MiniMax-H3 extra tokens if Qwen2.5/Qwen3-VL vocab (>= 151643)
    if (max_id >= 151643) {
        static const std::pair<const char*, int32_t> kMiniMaxExtra[] = {
            {"<d>", 151669},
            {"</d>", 151670},
            {"<|cutoff|>", 151671},
            {"<|lyrics_start|>", 151672},
            {"<|lyrics_end|>", 151673},
            {"<|caption_start|>", 151674},
            {"<|caption_end|>", 151675},
        };
        for (const auto& [tok, tid] : kMiniMaxExtra) {
            max_id = std::max(max_id, tid);
            added_specials.emplace_back(tok, tid);
        }
    }

    vd.tokens.assign(static_cast<size_t>(max_id) + 1, "");
    vd.token_types.assign(static_cast<size_t>(max_id) + 1, 1);

    for (auto it = vocab_obj.begin(); it != vocab_obj.end(); ++it) {
        if (!it.value().is_number_integer()) continue;
        int32_t id = it.value().get<int32_t>();
        if (id >= 0 && static_cast<size_t>(id) < vd.tokens.size()) {
            vd.tokens[static_cast<size_t>(id)] = it.key();
        }
    }
    for (const auto& [content, id] : added_specials) {
        if (id >= 0 && static_cast<size_t>(id) < vd.tokens.size()) {
            vd.tokens[static_cast<size_t>(id)]      = content;
            vd.token_types[static_cast<size_t>(id)] = 3;
        }
    }

    std::ifstream mifs(merges_path);
    std::string line;
    while (std::getline(mifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        if (line.find(' ') != std::string::npos) {
            vd.merges.push_back(std::move(line));
        }
    }

    init(vd);

    for (const auto& [content, id] : added_specials) {
        if (special_to_id_.find(content) == special_to_id_.end()) {
            special_to_id_[content] = id;
            special_list_.push_back(content);
            special_lead_[static_cast<unsigned char>(content[0])] = true;
        }
    }
    std::sort(special_list_.begin(), special_list_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
    return !vocab_tokens_.empty();
}

bool ByteBpeTokenizer::load_tiktoken(const std::string& model_dir) {
    namespace fs = std::filesystem;
    fs::path dir(model_dir);
    fs::path tik_path = dir / "tiktoken.model";
    if (!fs::exists(tik_path)) return false;

    std::ifstream fin(tik_path);
    if (!fin) return false;

    tiktoken_id_to_bytes_.clear();
    tiktoken_bytes_to_rank_.clear();
    special_to_id_.clear();
    special_list_.clear();
    tiktoken_bytes_to_rank_.reserve(260000);

    std::string line;
    int32_t max_rank = -1;
    std::vector<std::pair<int32_t, std::string>> entries;
    entries.reserve(250000);

    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string b64 = line.substr(0, sp);
        int32_t rank = static_cast<int32_t>(std::strtol(line.c_str() + sp + 1, nullptr, 10));
        std::string raw;
        if (!base64_decode(b64, raw)) continue;
        max_rank = std::max(max_rank, rank);
        entries.emplace_back(rank, std::move(raw));
    }

    if (entries.empty()) return false;
    const size_t base_count = static_cast<size_t>(max_rank + 1);
    const size_t total_vocab = std::max<size_t>(base_count, 248320);
    tiktoken_id_to_bytes_.resize(total_vocab);

    for (auto& [rank, raw] : entries) {
        tiktoken_bytes_to_rank_[raw] = rank;
        tiktoken_id_to_bytes_[static_cast<size_t>(rank)] = std::move(raw);
    }

    // 加载 tokenizer_config.json 中的 special tokens
    fs::path tcfg_path = dir / "tokenizer_config.json";
    if (fs::exists(tcfg_path)) {
        try {
            JsonValue root = JsonValue::parse_file(tcfg_path.string());
            const auto& dec = root["added_tokens_decoder"];
            if (dec.is_object()) {
                for (const auto& [id_str, info] : dec.as_object()) {
                    int32_t tid = static_cast<int32_t>(std::strtol(id_str.c_str(), nullptr, 10));
                    const std::string& content = info["content"].as_string();
                    if (tid >= 0 && !content.empty()) {
                        if (static_cast<size_t>(tid) >= tiktoken_id_to_bytes_.size()) {
                            tiktoken_id_to_bytes_.resize(static_cast<size_t>(tid) + 1);
                        }
                        tiktoken_id_to_bytes_[static_cast<size_t>(tid)] = content;
                        special_to_id_[content] = tid;
                        special_list_.push_back(content);
                    }
                }
            }
        } catch (...) {
        }
    }

    // 按长度降序排列 special tokens 以便最长前缀匹配
    std::sort(special_list_.begin(), special_list_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    is_tiktoken_ = true;
    return true;
}

int32_t ByteBpeTokenizer::find_exact_token_id(const std::string& token) const {
    if (token.empty()) return -1;
    if (auto it = special_to_id_.find(token); it != special_to_id_.end()) {
        return it->second;
    }
    if (is_tiktoken_) {
        if (auto it = tiktoken_bytes_to_rank_.find(token); it != tiktoken_bytes_to_rank_.end()) {
            return it->second;
        }
        return -1;
    }
    if (auto it = tok_to_id_.find(token); it != tok_to_id_.end()) {
        return it->second;
    }
    return -1;
}

std::vector<int32_t> ByteBpeTokenizer::encode(const String& text, bool allow_bos) const {
    std::vector<int32_t> ids;
    if (text.empty()) return ids;

    if (is_tiktoken_) {
        std::string raw(text.c_str(), text.size());
        size_t pos = 0;
        std::string plain_buf;

        auto flush_plain = [&]() {
            if (plain_buf.empty()) return;
            for (const auto& piece : pretokenize_qwen4(plain_buf)) {
                tiktoken_bpe_encode_piece(piece, tiktoken_bytes_to_rank_, ids);
            }
            plain_buf.clear();
        };

        while (pos < raw.size()) {
            bool matched_special = false;
            if (raw[pos] == '<') {
                for (const auto& sp : special_list_) {
                    if (pos + sp.size() <= raw.size() && raw.compare(pos, sp.size(), sp) == 0) {
                        flush_plain();
                        ids.push_back(special_to_id_.at(sp));
                        pos += sp.size();
                        matched_special = true;
                        break;
                    }
                }
            }
            if (!matched_special) {
                plain_buf.push_back(raw[pos++]);
            }
        }
        flush_plain();
        return ids;
    }

    if (tok_to_id_.empty()) return ids;
    std::string raw(text.c_str(), text.size());

    // SentencePiece score-based BPE（llama2.c tokenizer.bin / Llama-2 / Gemma3 GGUF：无 merges 列表，按 vocab.scores 最大值迭代合并）
    if (is_spm_score_bpe_) {
        uint8_t flags = 0;
        if (auto fit = unicode_to_byte_.find("\xff__llmoo_tok_flags"); fit != unicode_to_byte_.end()) {
            flags = fit->second;
        }
        const bool has_add_bos          = (flags & (1u << 0)) != 0;
        const bool add_bos              = (flags & (1u << 1)) != 0;
        const bool has_add_space_prefix = (flags & (1u << 2)) != 0;
        const bool add_space_prefix     = (flags & (1u << 3)) != 0;
        int32_t bos_id = -1;
        {
            auto b0 = unicode_to_byte_.find("\xff__llmoo_tok_bos0");
            auto b1 = unicode_to_byte_.find("\xff__llmoo_tok_bos1");
            auto b2 = unicode_to_byte_.find("\xff__llmoo_tok_bos2");
            auto b3 = unicode_to_byte_.find("\xff__llmoo_tok_bos3");
            if (b0 != unicode_to_byte_.end() && b1 != unicode_to_byte_.end() &&
                b2 != unicode_to_byte_.end() && b3 != unicode_to_byte_.end()) {
                const uint32_t bu = static_cast<uint32_t>(b0->second) |
                                    (static_cast<uint32_t>(b1->second) << 8) |
                                    (static_cast<uint32_t>(b2->second) << 16) |
                                    (static_cast<uint32_t>(b3->second) << 24);
                bos_id = static_cast<int32_t>(bu);
            }
        }
        if (allow_bos && has_add_bos && add_bos && bos_id >= 0) {
            bool starts_with_bos = (raw.compare(0, 5, "<bos>") == 0);
            if (!starts_with_bos && static_cast<size_t>(bos_id) < vocab_tokens_.size()) {
                const std::string& btok = vocab_tokens_[static_cast<size_t>(bos_id)];
                if (!btok.empty() && raw.size() >= btok.size() && raw.compare(0, btok.size(), btok) == 0) {
                    starts_with_bos = true;
                }
            }
            if (!starts_with_bos) {
                ids.push_back(bos_id);
            }
        }

        const bool want_space_prefix = (!has_add_space_prefix || add_space_prefix);
        bool first_plain = true;
        auto encode_plain_spm_score = [&](const std::string& plain) {
            if (plain.empty()) return;
            std::string norm;
            norm.reserve(plain.size() + 16);
            // SentencePiece add_dummy_prefix: honor GGUF add_space_prefix when explicitly provided (e.g. Gemma3=false),
            // otherwise default to prepending ▁ (matching llama2.c run.c).
            const bool has_u2581 = (tok_to_id_.find("\xe2\x96\x81") != tok_to_id_.end());
            if (first_plain && want_space_prefix && has_u2581 &&
                plain.compare(0, 3, "\xe2\x96\x81") != 0 &&
                plain[0] != ' ') {
                norm.append("\xe2\x96\x81");
            }
            first_plain = false;
            for (char c : plain) {
                if (c == ' ') norm.append("\xe2\x96\x81");
                else          norm.push_back(c);
            }

            std::vector<int32_t> cur;
            cur.reserve(norm.size());
            static const char kHex[] = "0123456789ABCDEF";
            for (size_t i = 0; i < norm.size();) {
                const size_t clen = std::min(norm.size() - i, utf8_char_len(static_cast<unsigned char>(norm[i])));
                std::string ch = norm.substr(i, clen);
                auto it = tok_to_id_.find(ch);
                if (it != tok_to_id_.end()) {
                    cur.push_back(it->second);
                } else {
                    for (unsigned char b : ch) {
                        char buf[7] = {'<', '0', 'x', kHex[b >> 4], kHex[b & 0xF], '>', '\0'};
                        auto bit = tok_to_id_.find(buf);
                        if (bit != tok_to_id_.end()) cur.push_back(bit->second);
                    }
                }
                i += clen;
            }

            while (cur.size() >= 2) {
                float   best_score = -std::numeric_limits<float>::infinity();
                int32_t best_id    = -1;
                size_t  best_idx   = std::numeric_limits<size_t>::max();
                for (size_t i = 0; i + 1 < cur.size(); ++i) {
                    const std::string merged = vocab_tokens_[static_cast<size_t>(cur[i])] +
                                               vocab_tokens_[static_cast<size_t>(cur[i + 1])];
                    auto it = tok_to_id_.find(merged);
                    if (it != tok_to_id_.end()) {
                        const float sc = vocab_scores_[static_cast<size_t>(it->second)];
                        if (sc > best_score) {
                            best_score = sc;
                            best_id    = it->second;
                            best_idx   = i;
                        }
                    }
                }
                if (best_idx == std::numeric_limits<size_t>::max()) break;
                cur[best_idx] = best_id;
                cur.erase(cur.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
            }
            ids.insert(ids.end(), cur.begin(), cur.end());
        };

        if (special_list_.empty()) {
            encode_plain_spm_score(raw);
            return ids;
        }
        size_t pos = 0;
        std::string plain_buf;
        while (pos < raw.size()) {
            bool matched_special = false;
            if (special_lead_[static_cast<unsigned char>(raw[pos])]) {
                for (const auto& sp : special_list_) {
                    if (pos + sp.size() <= raw.size() && raw.compare(pos, sp.size(), sp) == 0) {
                        encode_plain_spm_score(plain_buf);
                        plain_buf.clear();
                        ids.push_back(special_to_id_.at(sp));
                        pos += sp.size();
                        matched_special = true;
                        break;
                    }
                }
            }
            if (!matched_special) plain_buf.push_back(raw[pos++]);
        }
        encode_plain_spm_score(plain_buf);
        return ids;
    }

    // 自动识别 Gemma / SentencePiece 风格词表（含 "▁the" 且不含 "Ġthe"）
    const bool is_spm_bpe = is_spm_score_bpe_ ||
                            (tok_to_id_.find("\xe2\x96\x81the") != tok_to_id_.end() &&
                             tok_to_id_.find("\xc4\xa0the") == tok_to_id_.end());

    auto encode_plain_spm = [&](const std::string& plain) {
        if (plain.empty()) return;
        std::string norm;
        norm.reserve(plain.size() + 16);
        for (char c : plain) {
            if (c == ' ') norm.append("\xe2\x96\x81");
            else          norm.push_back(c);
        }
        std::vector<std::string> syms;
        for (size_t i = 0; i < norm.size();) {
            size_t clen = std::min(norm.size() - i, utf8_char_len(static_cast<unsigned char>(norm[i])));
            syms.push_back(norm.substr(i, clen));
            i += clen;
        }
        if (!merge_ranks_.empty()) {
            while (syms.size() >= 2) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                size_t  best_idx  = std::numeric_limits<size_t>::max();
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    std::string pair = syms[i] + " " + syms[i + 1];
                    auto it = merge_ranks_.find(pair);
                    if (it != merge_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx  = i;
                    }
                }
                if (best_idx == std::numeric_limits<size_t>::max()) break;
                syms[best_idx] += syms[best_idx + 1];
                syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
            }
        }
        for (const auto& s : syms) {
            auto it = tok_to_id_.find(s);
            if (it != tok_to_id_.end()) {
                ids.push_back(it->second);
            } else {
                static const char kHex[] = "0123456789ABCDEF";
                for (unsigned char b : s) {
                    char buf[7] = {'<', '0', 'x', kHex[b >> 4], kHex[b & 0xF], '>', '\0'};
                    auto bit = tok_to_id_.find(buf);
                    if (bit != tok_to_id_.end()) ids.push_back(bit->second);
                }
            }
        }
    };

    if (allow_bos && is_spm_bpe) {
        auto bos_it = tok_to_id_.find("<bos>");
        if (bos_it != tok_to_id_.end() && raw.compare(0, 5, "<bos>") != 0) {
            ids.push_back(bos_it->second);
        }
    }

    auto encode_plain_gpt2 = [&](const std::string& plain) {
        if (is_spm_bpe) {
            encode_plain_spm(plain);
            return;
        }
        if (plain.empty()) return;
        // 200k+ modern GPT-4 / Inkling2 / Muse-Glimmer byte-level BPE vocabularies preserve multi-space/tab/CJK chunks
        std::vector<std::string> chunks = (vocab_tokens_.size() >= 190000)
                                              ? pretokenize_qwen4(plain)
                                              : pretokenize_utf8(plain);
        for (const auto& chunk : chunks) {
            if (!merge_ranks_.empty()) {
                std::vector<std::string> syms;
                syms.reserve(chunk.size());
                for (unsigned char b : chunk) {
                    syms.push_back(byte_to_unicode_[b]);
                }
                while (syms.size() >= 2) {
                    int32_t best_rank = std::numeric_limits<int32_t>::max();
                    size_t  best_idx  = std::numeric_limits<size_t>::max();
                    for (size_t i = 0; i + 1 < syms.size(); ++i) {
                        std::string pair = syms[i] + " " + syms[i + 1];
                        auto it = merge_ranks_.find(pair);
                        if (it != merge_ranks_.end() && it->second < best_rank) {
                            best_rank = it->second;
                            best_idx  = i;
                        }
                    }
                    if (best_idx == std::numeric_limits<size_t>::max()) break;
                    syms[best_idx] += syms[best_idx + 1];
                    syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
                }
                for (const auto& s : syms) {
                    auto it = tok_to_id_.find(s);
                    if (it != tok_to_id_.end()) ids.push_back(it->second);
                }
            } else {
                std::string mapped;
                mapped.reserve(chunk.size() * 2);
                for (unsigned char b : chunk) mapped += byte_to_unicode_[b];
                size_t pos = 0;
                while (pos < mapped.size()) {
                    int32_t best_id = -1;
                    size_t  best_len = 0;
                    size_t  max_try = std::min<size_t>(48, mapped.size() - pos);
                    for (size_t len = max_try; len >= 1; --len) {
                        auto it = tok_to_id_.find(mapped.substr(pos, len));
                        if (it != tok_to_id_.end()) {
                            best_id  = it->second;
                            best_len = len;
                            break;
                        }
                    }
                    if (best_id >= 0) {
                        ids.push_back(best_id);
                        pos += best_len;
                    } else {
                        pos += 1;
                    }
                }
            }
        }
    };

    if (special_list_.empty()) {
        encode_plain_gpt2(raw);
        return ids;
    }

    size_t pos = 0;
    std::string plain_buf;
    while (pos < raw.size()) {
        bool matched_special = false;
        if (special_lead_[static_cast<unsigned char>(raw[pos])]) {
            for (const auto& sp : special_list_) {
                if (pos + sp.size() <= raw.size() && raw.compare(pos, sp.size(), sp) == 0) {
                    encode_plain_gpt2(plain_buf);
                    plain_buf.clear();
                    ids.push_back(special_to_id_.at(sp));
                    pos += sp.size();
                    matched_special = true;
                    break;
                }
            }
        }
        if (!matched_special) {
            plain_buf.push_back(raw[pos++]);
        }
    }
    encode_plain_gpt2(plain_buf);
    return ids;
}

String ByteBpeTokenizer::decode_token(int32_t token_id) const {
    if (is_tiktoken_) {
        if (token_id < 0 || static_cast<size_t>(token_id) >= tiktoken_id_to_bytes_.size()) {
            return String("");
        }
        const std::string& raw = tiktoken_id_to_bytes_[static_cast<size_t>(token_id)];
        return String(raw);
    }

    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_tokens_.size()) {
        return String("");
    }
    const std::string& s = vocab_tokens_[static_cast<size_t>(token_id)];

    const bool is_spm_bpe = is_spm_score_bpe_ ||
                            (tok_to_id_.find("\xe2\x96\x81the") != tok_to_id_.end() &&
                             tok_to_id_.find("\xc4\xa0the") == tok_to_id_.end());
    if (is_spm_bpe) {
        if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            auto hex_val = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return -1;
            };
            int hi = hex_val(s[3]), lo = hex_val(s[4]);
            if (hi >= 0 && lo >= 0) {
                char ch = static_cast<char>((hi << 4) | lo);
                return String(std::string_view(&ch, 1));
            }
        }
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            if (i + 3 <= s.size() &&
                static_cast<unsigned char>(s[i]) == 0xE2 &&
                static_cast<unsigned char>(s[i + 1]) == 0x96 &&
                static_cast<unsigned char>(s[i + 2]) == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(s[i++]);
            }
        }
        return String(out);
    }

    std::string bytes;
    bytes.reserve(s.size());

    for (size_t i = 0; i < s.size();) {
        const size_t clen = std::min(s.size() - i, utf8_char_len(static_cast<unsigned char>(s[i])));
        std::string ch = s.substr(i, clen);
        auto it = unicode_to_byte_.find(ch);
        if (it != unicode_to_byte_.end()) {
            bytes.push_back(static_cast<char>(it->second));
        } else {
            bytes.append(ch);
        }
        i += clen;
    }

    return String(bytes);
}

} // namespace llmoo
