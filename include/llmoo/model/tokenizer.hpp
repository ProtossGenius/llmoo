#pragma once

#include "llmoo/core/string.hpp"
#include "llmoo/core/types.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

// 兼容三类主流字节级 BPE 词表：
// 1. GGUF GPT-2 / SPM byte-level BPE（Qwen2 / Llama / Gemma 等）
// 2. Tiktoken 原生字节 BPE（Qwen4 等，使用 tiktoken.model + tokenizer_config.json）
// 3. HuggingFace `tokenizer.json`（HY-MT1.5 / Qwen3 / Qwen3.5 / DeepSeek / Llama 3+ 等）
class ByteBpeTokenizer {
public:
    void init(const VocabData& vocab);
    bool load_tiktoken(const std::string& model_dir);
    bool load_hf_tokenizer_json(const std::string& model_dir_or_file);
    bool load_hf_vocab_merges(const std::string& model_dir);

    std::vector<int32_t> encode(const String& text, bool add_bos = true) const;
    String               decode_token(int32_t token_id) const;
    int32_t              find_exact_token_id(const std::string& token) const;

    bool empty() const noexcept { return vocab_tokens_.empty() && tiktoken_id_to_bytes_.empty(); }

private:
    bool is_tiktoken_      = false;
    bool is_spm_score_bpe_ = false;

    // GPT-2 / GGUF / SentencePiece 模式
    std::vector<std::string>                 vocab_tokens_;
    std::vector<float>                       vocab_scores_;
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::array<std::string, 256>             byte_to_unicode_;
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    // Tiktoken 模式（直接存储原始字节序列与 rank/ID）
    std::vector<std::string>                 tiktoken_id_to_bytes_;
    std::unordered_map<std::string, int32_t> tiktoken_bytes_to_rank_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::string>                 special_list_; // 按长度降序便于贪心匹配
    std::array<bool, 256>                    special_lead_{};
};

} // namespace llmoo
