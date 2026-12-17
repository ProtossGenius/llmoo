// FILE_PATH: include/llmoo/edit/constrained_decoder.hpp
#pragma once

#include "llmoo/edit/protocol.hpp"
#include "llmoo/model/model.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::edit {

// 抽象模型接口：既可直连真实 llmoo::Model，也可在单测中注入确定性 Mock 模型
class IEditModel {
public:
    virtual ~IEditModel() = default;

    virtual std::vector<int32_t> encode(const std::string& text) const = 0;
    virtual std::string          decode_token(int32_t token_id) const  = 0;
    virtual int                  vocab_size() const                    = 0;
    virtual bool                 is_stop_token(int32_t token_id) const = 0;

    virtual void reset_caches()              = 0;
    virtual void truncate_caches(int n_past) = 0;
    virtual bool supports_prefix_truncate() const { return true; }

    virtual bool forward_tokens(const std::vector<int32_t>& tokens,
                                int                         n_past,
                                std::vector<float>&         out_logits) = 0;

    // 自由文本段快速贪心前向（GPU 端 argmax，仅回传 4 字节 token_id，避免大词表 logits D2H 拷贝）
    virtual bool forward_tokens_greedy(const std::vector<int32_t>& tokens,
                                       int                         n_past,
                                       int32_t&                    out_next_token) = 0;

    virtual bool prefill_fast_forward(const std::vector<int32_t>& forced_tokens,
                                      int                         n_past,
                                      std::vector<float>&         out_logits) = 0;

    virtual bool verify_draft_tokens(int32_t                     anchor_token,
                                     const std::vector<int32_t>& draft_tokens,
                                     int                         n_past,
                                     int&                        out_accepted,
                                     int32_t&                    out_next_token,
                                     std::vector<float>*         out_next_logits = nullptr) = 0;
};

// 真实 llmoo::Model 适配器（零侵入包装）
class LlmooEditModelAdapter final : public IEditModel {
public:
    explicit LlmooEditModelAdapter(Model& model) : model_(model) {}

    std::vector<int32_t> encode(const std::string& text) const override;
    std::string          decode_token(int32_t token_id) const override;
    int                  vocab_size() const override;
    bool                 is_stop_token(int32_t token_id) const override;

    void reset_caches() override;
    void truncate_caches(int n_past) override;
    bool supports_prefix_truncate() const override { return model_.supports_prefix_truncate(); }

    bool forward_tokens(const std::vector<int32_t>& tokens,
                        int                         n_past,
                        std::vector<float>&         out_logits) override;

    bool forward_tokens_greedy(const std::vector<int32_t>& tokens,
                               int                         n_past,
                               int32_t&                    out_next_token) override;

    bool prefill_fast_forward(const std::vector<int32_t>& forced_tokens,
                              int                         n_past,
                              std::vector<float>&         out_logits) override;

    bool verify_draft_tokens(int32_t                     anchor_token,
                             const std::vector<int32_t>& draft_tokens,
                             int                         n_past,
                             int&                        out_accepted,
                             int32_t&                    out_next_token,
                             std::vector<float>*         out_next_logits = nullptr) override;

private:
    Model& model_;
};

// 动态 Token Trie：支持 Logit Mask 与单分支确定性 Fast-Forward
class TokenTrie {
public:
    TokenTrie();

    void clear();
    void insert(const std::vector<int32_t>& tokens);
    bool empty() const noexcept { return nodes_.size() <= 1; }

    int  root() const noexcept { return 0; }
    bool is_terminal(int node_id) const;
    int  step(int node_id, int32_t token_id) const;

    std::vector<int32_t> allowed_next_tokens(int node_id) const;

    // 若从 node_id 出发在遇到分支或终止前存在唯一确定性路径，返回完整强制 token 序列与目标节点
    std::vector<int32_t> unique_forced_suffix(int node_id, int* out_end_node = nullptr) const;

private:
    struct Node {
        std::unordered_map<int32_t, int> children;
        bool                             terminal = false;
    };
    std::vector<Node> nodes_;
};

// <@@SEARCH> 原文滑窗投机草案器
class SearchWindowSpeculator {
public:
    void set_source_tokens(std::vector<int32_t> tokens);
    void clear() { source_tokens_.clear(); }
    bool empty() const noexcept { return source_tokens_.empty(); }

    // 根据已生成的 search_tokens 尾部锚点在原文中定位，返回最多 max_draft 个候选后续 token
    std::vector<int32_t> propose(const std::vector<int32_t>& search_tokens,
                                 int                         max_draft = 8) const;

private:
    std::vector<int32_t> source_tokens_;
};

// <@@TO> 原文 Diff 投机草案器（N-gram Prompt Lookup）
class DiffLookupSpeculator {
public:
    void build_from_tokens(const std::vector<int32_t>& source_tokens);
    void clear();
    bool empty() const noexcept { return source_tokens_.empty(); }

    // 根据已生成的 to_tokens 尾部 N-gram 提出后续草案（require_3gram=true 时仅用 3-gram 避免误触发）
    std::vector<int32_t> propose(const std::vector<int32_t>& to_tokens,
                                 int                         max_draft     = 8,
                                 bool                        require_3gram = false) const;

private:
    std::vector<int32_t>                                source_tokens_;
    std::unordered_map<uint64_t, std::vector<size_t>>   ngram2_;
    std::unordered_map<uint64_t, std::vector<size_t>>   ngram3_;
};

// 双口径速度与加速归因统计
struct EditSpeedStats {
    int    prompt_tokens          = 0;
    int    prefix_reused_tokens   = 0;
    int    prefill_tokens         = 0;
    int    generated_tokens       = 0;
    double prefill_ms             = 0.0;
    double decode_ms              = 0.0;
    int    fast_forward_steps     = 0;
    int    fast_forward_tokens    = 0;
    int    search_draft_tokens    = 0;
    int    search_accepted_tokens = 0;
    int    diff_draft_tokens      = 0;
    int    diff_accepted_tokens   = 0;

    // 不含 Prefill 的纯解码速度 (tok/s)
    double decode_tok_s() const noexcept {
        return (decode_ms > 0.0) ? (static_cast<double>(generated_tokens) * 1000.0 / decode_ms) : 0.0;
    }

    // 含 Prefill 的端到端速度 (tok/s)
    double e2e_tok_s() const noexcept {
        double total = prefill_ms + decode_ms;
        return (total > 0.0) ? (static_cast<double>(generated_tokens) * 1000.0 / total) : 0.0;
    }

    double search_accept_rate() const noexcept {
        return (search_draft_tokens > 0)
                   ? (static_cast<double>(search_accepted_tokens) / static_cast<double>(search_draft_tokens))
                   : 0.0;
    }

    double diff_accept_rate() const noexcept {
        return (diff_draft_tokens > 0)
                   ? (static_cast<double>(diff_accepted_tokens) / static_cast<double>(diff_draft_tokens))
                   : 0.0;
    }

    std::string format_summary() const;
};

struct EditDecoderOptions {
    int      max_new_tokens     = 1024;
    int      max_ctx            = 0;   // >0 时严格保护 n_past < max_ctx，防止 KV 越界
    int      max_draft_tokens   = 32;
    int      prefill_chunk_size = 256; // 0 = 不分块整段 Prefill（macOS/大显存推荐）
    float    temperature        = 0.0f;
    float    top_p              = 0.9f;
    int      top_k              = 40;
    float    repetition_penalty = 1.0f;
    int      repeat_last_n      = 64;
    uint32_t seed               = 0;
    bool     enable_fsm         = true;
    bool     enable_fast_fwd    = true;
    bool     enable_spec_edit   = true;
};

struct EditConstraintsContext {
    std::vector<std::string>                              workspace_files;
    std::vector<std::string>                              loaded_refs;
    std::vector<std::string>                              task_ids;
    std::function<bool(const std::string&, std::string&)> file_loader;
    bool                                                  disallow_create = false; // 上一轮触发重复 CREATE 拦截后临时禁用 <@@CREATE>
};

using EditStreamCallback = std::function<void(const std::string& delta)>;

class ConstrainedEditDecoder {
public:
    explicit ConstrainedEditDecoder(IEditModel& model);

    void reset_prefix_cache();

    bool generate_turn(const std::string&            prompt,
                       const EditConstraintsContext& ctx,
                       const EditDecoderOptions&     opts,
                       std::string&                  out_text,
                       EditSpeedStats&               out_stats,
                       const EditStreamCallback&     on_delta = nullptr);

private:
    IEditModel&          model_;
    std::vector<int32_t> cached_prompt_tokens_;
};

} // namespace llmoo::edit
