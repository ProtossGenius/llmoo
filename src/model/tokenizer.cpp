#include "llmoo/model/tokenizer.hpp"
#include <algorithm>
#include <climits>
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

// 轻量预分词器：与 GPT-2/Qwen2 常见规则一致（拆出前导空格+词、数字、标点与非 ASCII 字符块）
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

        // 换行单独成块
        if (c == '\r' || c == '\n') {
            size_t start = i;
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        // 数字：Qwen2 规则单数字成块
        if (is_ascii_digit(c)) {
            chunks.push_back(text.substr(i, 1));
            ++i;
            continue;
        }

        // 可选单个前导空格 + 连续字母（例如 " capital"）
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
                // 空格 + 标点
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

        // 连续字母
        if (is_ascii_letter(c)) {
            size_t start = i;
            while (i < n && is_ascii_letter(static_cast<unsigned char>(text[i]))) ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        // 连续空白
        if (is_ascii_space(c)) {
            size_t start = i;
            while (i < n && text[i] == ' ') ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        // 非 ASCII UTF-8（如中文句子）：连续合并交给 BPE merges 按 rank 精确切分
        if (c >= 0x80) {
            size_t start = i;
            while (i < n && static_cast<unsigned char>(text[i]) >= 0x80) {
                size_t clen = utf8_char_len(static_cast<unsigned char>(text[i]));
                i = std::min(n, i + clen);
            }
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        // ASCII 标点/符号
        chunks.push_back(text.substr(i, 1));
        ++i;
    }
    return chunks;
}

} // namespace

void ByteBpeTokenizer::init(const VocabData& vocab) {
    vocab_tokens_ = vocab.tokens;
    tok_to_id_.clear();
    tok_to_id_.reserve(vocab.tokens.size());
    for (size_t i = 0; i < vocab.tokens.size(); ++i) {
        tok_to_id_[vocab.tokens[i]] = static_cast<int32_t>(i);
    }

    merge_ranks_.clear();
    merge_ranks_.reserve(vocab.merges.size());
    for (size_t i = 0; i < vocab.merges.size(); ++i) {
        merge_ranks_[vocab.merges[i]] = static_cast<int32_t>(i);
    }

    // 构建标准 GPT-2 byte <-> unicode 双向映射表（256 字节无损可逆）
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
}

std::vector<int32_t> ByteBpeTokenizer::encode(const String& text) const {
    std::vector<int32_t> ids;
    if (text.empty() || tok_to_id_.empty()) return ids;

    std::string raw(text.c_str(), text.size());
    std::vector<std::string> chunks = pretokenize_utf8(raw);

    for (const auto& chunk : chunks) {
        if (!merge_ranks_.empty()) {
            // 1. 将每个原始字节映射为对应的 GPT-2 unicode 字符
            std::vector<std::string> syms;
            syms.reserve(chunk.size());
            for (unsigned char b : chunk) {
                syms.push_back(byte_to_unicode_[b]);
            }

            // 2. 标准 BPE 迭代合并最小 rank 字节对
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
                if (it != tok_to_id_.end()) {
                    ids.push_back(it->second);
                }
            }
        } else {
            // 回退：当 GGUF 不含 merges 表时，在 byte-unicode 空间做最长前缀贪心匹配
            std::string mapped;
            mapped.reserve(chunk.size() * 2);
            for (unsigned char b : chunk) {
                mapped += byte_to_unicode_[b];
            }
            size_t pos = 0;
            while (pos < mapped.size()) {
                int32_t best_id  = -1;
                size_t  best_len = 0;
                size_t  max_try  = std::min<size_t>(48, mapped.size() - pos);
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

    return ids;
}

String ByteBpeTokenizer::decode_token(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_tokens_.size()) {
        return String("");
    }
    const std::string& s = vocab_tokens_[static_cast<size_t>(token_id)];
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
