#pragma once

#include "llmoo/core/string.hpp"
#include "llmoo/core/types.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

// 兼容 Qwen2 / GPT-2 byte-level BPE 的编码/解码器（完整支持 ASCII、标点与 UTF-8 中文）
class ByteBpeTokenizer {
public:
    void init(const VocabData& vocab);

    std::vector<int32_t> encode(const String& text) const;
    String               decode_token(int32_t token_id) const;

    bool empty() const noexcept { return vocab_tokens_.empty(); }

private:
    std::vector<std::string>                         vocab_tokens_;
    std::unordered_map<std::string, int32_t>         tok_to_id_;
    std::unordered_map<std::string, int32_t>         merge_ranks_;
    std::array<std::string, 256>                     byte_to_unicode_;
    std::unordered_map<std::string, uint8_t>         unicode_to_byte_;
};

} // namespace llmoo
