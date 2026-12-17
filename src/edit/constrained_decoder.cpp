// FILE_PATH: src/edit/constrained_decoder.cpp
#include "llmoo/edit/constrained_decoder.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string_view>

namespace llmoo::edit {

namespace {

uint64_t hash_ngram2(int32_t a, int32_t b) {
    uint64_t ua = static_cast<uint32_t>(a);
    uint64_t ub = static_cast<uint32_t>(b);
    return (ua << 32) ^ (ub * 0x9e3779b97f4a7c15ULL);
}

uint64_t hash_ngram3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = hash_ngram2(a, b);
    uint64_t uc = static_cast<uint32_t>(c);
    return (h * 0xbf58476d1ce4e5b9ULL) ^ (uc + 0x94d049bb133111ebULL);
}

int32_t argmax_logits(const std::vector<float>& logits) {
    if (logits.empty()) return 0;
    int32_t best = 0;
    float   bv   = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > bv) {
            bv   = logits[i];
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

int32_t argmax_constrained(const std::vector<float>&   logits,
                           const std::vector<int32_t>& allowed,
                           bool                        allow_stop,
                           const IEditModel&           model) {
    if (logits.empty()) return 0;
    int32_t best   = -1;
    float   best_v = -std::numeric_limits<float>::infinity();
    const int vocab = static_cast<int>(logits.size());
    for (int32_t tid : allowed) {
        if (tid >= 0 && tid < vocab && logits[static_cast<size_t>(tid)] > best_v) {
            best_v = logits[static_cast<size_t>(tid)];
            best   = tid;
        }
    }
    if (allow_stop) {
        // 若允许结束且模型原始 argmax 就是停止 token，保留结束选择
        int32_t raw_best = argmax_logits(logits);
        if (model.is_stop_token(raw_best) && logits[static_cast<size_t>(raw_best)] > best_v) {
            best = raw_best;
        }
    }
    if (best < 0) {
        return argmax_logits(logits);
    }
    return best;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::vector<int32_t> encode_fragment(const IEditModel& model, const std::string& text) {
    auto toks = model.encode(text);
    while (!toks.empty() && model.is_stop_token(toks.front())) {
        toks.erase(toks.begin());
    }
    return toks;
}

std::string ltrim_copy(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return s.substr(i);
}

TokenTrie build_trie_from_strings(const IEditModel& model, const std::vector<std::string>& items) {
    TokenTrie trie;
    for (const auto& s : items) {
        if (s.empty()) continue;
        auto toks = encode_fragment(model, s);
        if (!toks.empty()) trie.insert(toks);
    }
    return trie;
}

enum class FsmState {
    TOP_LEVEL,
    IN_DESC,
    IN_EXEC,
    IN_CREATE_FILE,
    IN_CREATE_CONTENT,
    IN_READ_FILE,
    IN_READ_AFTER_FILE,
    IN_DROP_REF,
    IN_REPLACE_FILE,
    IN_REPLACE_SEARCH,
    IN_REPLACE_TO,
    IN_TASK_OP,
    IN_TASK_BODY,
    IN_TASK_PARENT,
    IN_SELECT_BODY,
};

} // namespace

// ----------------------------------------------------------------------------
// LlmooEditModelAdapter
// ----------------------------------------------------------------------------

std::vector<int32_t> LlmooEditModelAdapter::encode(const std::string& text) const {
    return model_.encode(String(std::string_view(text)));
}

std::string LlmooEditModelAdapter::decode_token(int32_t token_id) const {
    String s = model_.decode_token(token_id);
    return std::string(s.c_str(), s.size());
}

int LlmooEditModelAdapter::vocab_size() const {
    return model_.vocab_size();
}

bool LlmooEditModelAdapter::is_stop_token(int32_t token_id) const {
    return model_.is_stop_token(token_id);
}

void LlmooEditModelAdapter::reset_caches() {
    model_.reset_caches();
}

void LlmooEditModelAdapter::truncate_caches(int n_past) {
    model_.truncate_caches(n_past);
}

bool LlmooEditModelAdapter::forward_tokens(const std::vector<int32_t>& tokens,
                                           int                         n_past,
                                           std::vector<float>&         out_logits) {
    return model_.forward_tokens(tokens, n_past, out_logits);
}

bool LlmooEditModelAdapter::forward_tokens_greedy(const std::vector<int32_t>& tokens,
                                                  int                         n_past,
                                                  int32_t&                    out_next_token) {
    return model_.forward_tokens_greedy(tokens, n_past, out_next_token);
}

bool LlmooEditModelAdapter::prefill_fast_forward(const std::vector<int32_t>& forced_tokens,
                                                 int                         n_past,
                                                 std::vector<float>&         out_logits) {
    return model_.prefill_fast_forward(forced_tokens, n_past, out_logits);
}

bool LlmooEditModelAdapter::verify_draft_tokens(int32_t                     anchor_token,
                                                const std::vector<int32_t>& draft_tokens,
                                                int                         n_past,
                                                int&                        out_accepted,
                                                int32_t&                    out_next_token,
                                                std::vector<float>*         out_next_logits) {
    return model_.verify_draft_tokens(anchor_token, draft_tokens, n_past,
                                      out_accepted, out_next_token, out_next_logits);
}

// ----------------------------------------------------------------------------
// TokenTrie
// ----------------------------------------------------------------------------

TokenTrie::TokenTrie() {
    nodes_.emplace_back();
}

void TokenTrie::clear() {
    nodes_.clear();
    nodes_.emplace_back();
}

void TokenTrie::insert(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return;
    int cur = 0;
    for (int32_t tid : tokens) {
        auto it = nodes_[static_cast<size_t>(cur)].children.find(tid);
        if (it == nodes_[static_cast<size_t>(cur)].children.end()) {
            int next_id = static_cast<int>(nodes_.size());
            nodes_[static_cast<size_t>(cur)].children[tid] = next_id;
            nodes_.emplace_back();
            cur = next_id;
        } else {
            cur = it->second;
        }
    }
    nodes_[static_cast<size_t>(cur)].terminal = true;
}

bool TokenTrie::is_terminal(int node_id) const {
    if (node_id < 0 || static_cast<size_t>(node_id) >= nodes_.size()) return false;
    return nodes_[static_cast<size_t>(node_id)].terminal;
}

int TokenTrie::step(int node_id, int32_t token_id) const {
    if (node_id < 0 || static_cast<size_t>(node_id) >= nodes_.size()) return -1;
    const auto& ch = nodes_[static_cast<size_t>(node_id)].children;
    auto it = ch.find(token_id);
    return (it == ch.end()) ? -1 : it->second;
}

std::vector<int32_t> TokenTrie::allowed_next_tokens(int node_id) const {
    std::vector<int32_t> out;
    if (node_id < 0 || static_cast<size_t>(node_id) >= nodes_.size()) return out;
    const auto& ch = nodes_[static_cast<size_t>(node_id)].children;
    out.reserve(ch.size());
    for (const auto& kv : ch) {
        out.push_back(kv.first);
    }
    return out;
}

std::vector<int32_t> TokenTrie::unique_forced_suffix(int node_id, int* out_end_node) const {
    std::vector<int32_t> forced;
    int cur = node_id;
    while (cur >= 0 && static_cast<size_t>(cur) < nodes_.size()) {
        const auto& node = nodes_[static_cast<size_t>(cur)];
        if (node.terminal || node.children.size() != 1) break;
        auto it = node.children.begin();
        forced.push_back(it->first);
        cur = it->second;
    }
    if (out_end_node) *out_end_node = cur;
    return forced;
}

// ----------------------------------------------------------------------------
// SearchWindowSpeculator
// ----------------------------------------------------------------------------

void SearchWindowSpeculator::set_source_tokens(std::vector<int32_t> tokens) {
    source_tokens_ = std::move(tokens);
}

std::vector<int32_t> SearchWindowSpeculator::propose(const std::vector<int32_t>& search_tokens,
                                                     int                         max_draft) const {
    std::vector<int32_t> draft;
    if (source_tokens_.empty() || search_tokens.size() < 2 || max_draft <= 0) return draft;

    // 尝试从最长锚点（最多 6 token）向下匹配到 2 token，优先唯一命中
    const size_t max_anchor = std::min<size_t>(6, search_tokens.size());
    for (size_t alen = max_anchor; alen >= 2; --alen) {
        const size_t start_off = search_tokens.size() - alen;
        size_t match_pos = std::string::npos;
        for (size_t i = 0; i + alen < source_tokens_.size(); ++i) {
            bool eq = true;
            for (size_t k = 0; k < alen; ++k) {
                if (source_tokens_[i + k] != search_tokens[start_off + k]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                match_pos = i + alen;
                break;
            }
        }
        if (match_pos != std::string::npos) {
            const size_t avail = std::min<size_t>(static_cast<size_t>(max_draft),
                                                  source_tokens_.size() - match_pos);
            draft.assign(source_tokens_.begin() + static_cast<std::ptrdiff_t>(match_pos),
                         source_tokens_.begin() + static_cast<std::ptrdiff_t>(match_pos + avail));
            return draft;
        }
    }
    return draft;
}

// ----------------------------------------------------------------------------
// DiffLookupSpeculator
// ----------------------------------------------------------------------------

void DiffLookupSpeculator::clear() {
    source_tokens_.clear();
    ngram2_.clear();
    ngram3_.clear();
}

void DiffLookupSpeculator::build_from_tokens(const std::vector<int32_t>& source_tokens) {
    clear();
    source_tokens_ = source_tokens;
    for (size_t i = 0; i + 2 < source_tokens_.size(); ++i) {
        ngram2_[hash_ngram2(source_tokens_[i], source_tokens_[i + 1])].push_back(i + 2);
    }
    for (size_t i = 0; i + 3 < source_tokens_.size(); ++i) {
        ngram3_[hash_ngram3(source_tokens_[i], source_tokens_[i + 1], source_tokens_[i + 2])].push_back(i + 3);
    }
}

std::vector<int32_t> DiffLookupSpeculator::propose(const std::vector<int32_t>& to_tokens,
                                                   int                         max_draft,
                                                   bool                        require_3gram) const {
    std::vector<int32_t> draft;
    const size_t min_len = require_3gram ? 3 : 2;
    if (source_tokens_.empty() || to_tokens.size() < min_len || max_draft <= 0) return draft;

    auto extract_from = [&](size_t pos) {
        const size_t avail = std::min<size_t>(static_cast<size_t>(max_draft),
                                              source_tokens_.size() - pos);
        draft.assign(source_tokens_.begin() + static_cast<std::ptrdiff_t>(pos),
                     source_tokens_.begin() + static_cast<std::ptrdiff_t>(pos + avail));
    };

    if (to_tokens.size() >= 3) {
        const size_t n = to_tokens.size();
        auto it = ngram3_.find(hash_ngram3(to_tokens[n - 3], to_tokens[n - 2], to_tokens[n - 1]));
        if (it != ngram3_.end() && !it->second.empty()) {
            extract_from(it->second.back());
            return draft;
        }
    }
    if (require_3gram) return draft;
    const size_t n = to_tokens.size();
    auto it2 = ngram2_.find(hash_ngram2(to_tokens[n - 2], to_tokens[n - 1]));
    if (it2 != ngram2_.end() && !it2->second.empty()) {
        extract_from(it2->second.back());
    }
    return draft;
}

// ----------------------------------------------------------------------------
// EditSpeedStats
// ----------------------------------------------------------------------------

std::string EditSpeedStats::format_summary() const {
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "[Speed] gen=%d tok | prefill=%d/%d tok (reused=%d) | "
        "Decode-only: %.2f tok/s (%.1f ms) | E2E(+prefill): %.2f tok/s (%.1f ms) | "
        "FF: %d steps (%d tok) | Spec SEARCH: %d/%d (%.1f%%) | Spec DIFF: %d/%d (%.1f%%)",
        generated_tokens,
        prefill_tokens, prompt_tokens, prefix_reused_tokens,
        decode_tok_s(), decode_ms,
        e2e_tok_s(), prefill_ms + decode_ms,
        fast_forward_steps, fast_forward_tokens,
        search_accepted_tokens, search_draft_tokens, search_accept_rate() * 100.0,
        diff_accepted_tokens, diff_draft_tokens, diff_accept_rate() * 100.0);
    return std::string(buf);
}

// ----------------------------------------------------------------------------
// ConstrainedEditDecoder
// ----------------------------------------------------------------------------

ConstrainedEditDecoder::ConstrainedEditDecoder(IEditModel& model) : model_(model) {}

void ConstrainedEditDecoder::reset_prefix_cache() {
    cached_prompt_tokens_.clear();
    model_.reset_caches();
}

bool ConstrainedEditDecoder::generate_turn(const std::string&            prompt,
                                           const EditConstraintsContext& ctx,
                                           const EditDecoderOptions&     opts,
                                           std::string&                  out_text,
                                           EditSpeedStats&               out_stats,
                                           const EditStreamCallback&     on_delta) {
    out_text.clear();
    out_stats = EditSpeedStats{};

    std::vector<int32_t> prompt_tokens = model_.encode(prompt);
    if (prompt_tokens.empty()) return false;
    out_stats.prompt_tokens = static_cast<int>(prompt_tokens.size());

    // 1. 计算跨轮次公共前缀，复用 Layer 1 / Layer 2 KV Cache
    size_t lcp = 0;
    while (lcp < cached_prompt_tokens_.size() &&
           lcp < prompt_tokens.size() &&
           cached_prompt_tokens_[lcp] == prompt_tokens[lcp]) {
        ++lcp;
    }
    // 至少保留 1 个待 prefill token 以获得初始 logits
    if (lcp >= prompt_tokens.size() && lcp > 0) {
        lcp = prompt_tokens.size() - 1;
    }

    if (lcp == 0) {
        model_.reset_caches();
    } else {
        model_.truncate_caches(static_cast<int>(lcp));
    }

    std::vector<int32_t> delta_prompt(prompt_tokens.begin() + static_cast<std::ptrdiff_t>(lcp),
                                      prompt_tokens.end());
    out_stats.prefix_reused_tokens = static_cast<int>(lcp);
    out_stats.prefill_tokens       = static_cast<int>(delta_prompt.size());

    std::vector<float> logits;
    int32_t            greedy_tok  = 0;
    bool               have_logits = false;

    // 分块 Prefill（每块上限 256 token），防止长上下文在 6GB 显存卡上激活缓冲 OOM
    constexpr size_t kPrefillChunk = 256;
    auto tp0 = std::chrono::steady_clock::now();
    size_t off = 0;
    while (off < delta_prompt.size()) {
        const size_t chunk_len = std::min(kPrefillChunk, delta_prompt.size() - off);
        const bool   is_last   = (off + chunk_len == delta_prompt.size());
        std::vector<int32_t> chunk(delta_prompt.begin() + static_cast<std::ptrdiff_t>(off),
                                   delta_prompt.begin() + static_cast<std::ptrdiff_t>(off + chunk_len));
        const int cur_past = static_cast<int>(lcp + off);
        if (is_last && opts.enable_fsm) {
            if (!model_.forward_tokens(chunk, cur_past, logits) || logits.empty()) {
                return false;
            }
            have_logits = true;
        } else {
            if (!model_.forward_tokens_greedy(chunk, cur_past, greedy_tok)) {
                return false;
            }
            have_logits = false;
        }
        off += chunk_len;
    }
    auto tp1 = std::chrono::steady_clock::now();
    out_stats.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    cached_prompt_tokens_ = prompt_tokens;

    int n_past = static_cast<int>(prompt_tokens.size());

    // 2. 构建动态 Trie（顶层标签、工作区文件、上下文 REF、任务 OP、任务 PARENT）
    TokenTrie top_trie;
    if (opts.enable_fsm) {
        std::vector<std::string> top_cands = Protocol::top_level_open_tags();
        for (const auto& t : Protocol::top_level_open_tags()) {
            top_cands.push_back("\n" + t);
        }
        top_trie = build_trie_from_strings(model_, top_cands);
    }
    TokenTrie file_trie   = opts.enable_fsm ? build_trie_from_strings(model_, ctx.workspace_files) : TokenTrie{};
    TokenTrie ref_trie    = opts.enable_fsm ? build_trie_from_strings(model_, ctx.loaded_refs)     : TokenTrie{};
    TokenTrie op_trie     = opts.enable_fsm ? build_trie_from_strings(model_, Protocol::task_op_values()) : TokenTrie{};
    TokenTrie parent_trie = opts.enable_fsm ? build_trie_from_strings(model_, ctx.task_ids)        : TokenTrie{};

    FsmState         state             = FsmState::TOP_LEVEL;
    const TokenTrie* active_trie       = opts.enable_fsm ? &top_trie : nullptr;
    int              trie_node         = 0;
    int              completed_blocks  = 0;

    std::string          active_file;
    std::string          field_buf;
    std::vector<int32_t> search_tokens;
    std::vector<int32_t> to_tokens;

    SearchWindowSpeculator search_spec;
    DiffLookupSpeculator   diff_spec;
    DiffLookupSpeculator   prompt_spec;
    if (opts.enable_spec_edit) {
        prompt_spec.build_from_tokens(prompt_tokens);
    }
    std::vector<int32_t>   create_tokens;
    int                    cur_draft_len = std::clamp(opts.max_draft_tokens / 4, 4, std::max(4, opts.max_draft_tokens));

    auto emit_token_text = [&](int32_t tid) {
        std::string piece = model_.decode_token(tid);
        out_text += piece;
        if (on_delta && !piece.empty()) on_delta(piece);
        return piece;
    };

    // 仅当后续处于 Trie 约束状态时才拉取全量 logits；自由文本段直走 GPU greedy（4 字节回传）
    auto forward_step_adaptive = [&](const std::vector<int32_t>& toks, bool need_logits) -> bool {
        if (need_logits) {
            if (!model_.forward_tokens(toks, n_past, logits) || logits.empty()) return false;
            have_logits = true;
        } else {
            if (!model_.forward_tokens_greedy(toks, n_past, greedy_tok)) return false;
            have_logits = false;
        }
        n_past += static_cast<int>(toks.size());
        return true;
    };

    // 单分支确定性 Fast-Forward：一次性批量更新 KV Cache，跳过多步自回归采样
    auto run_fast_forward_tokens = [&](const std::vector<int32_t>& forced, bool need_logits_after) -> bool {
        if (forced.empty()) return true;
        if (out_stats.generated_tokens + static_cast<int>(forced.size()) > opts.max_new_tokens) {
            return false;
        }
        if (need_logits_after) {
            if (!model_.prefill_fast_forward(forced, n_past, logits) || logits.empty()) return false;
            have_logits = true;
        } else {
            if (!model_.forward_tokens_greedy(forced, n_past, greedy_tok)) return false;
            have_logits = false;
        }
        n_past += static_cast<int>(forced.size());
        out_stats.generated_tokens    += static_cast<int>(forced.size());
        out_stats.fast_forward_steps  += 1;
        out_stats.fast_forward_tokens += static_cast<int>(forced.size());
        for (int32_t ft : forced) {
            emit_token_text(ft);
        }
        return true;
    };

    auto run_fast_forward_str = [&](const std::string& literal, bool need_logits_after) -> bool {
        if (!opts.enable_fast_fwd || literal.empty()) return true;
        auto toks = encode_fragment(model_, literal);
        return run_fast_forward_tokens(toks, need_logits_after);
    };

    auto enter_top_level = [&]() {
        state       = FsmState::TOP_LEVEL;
        active_trie = opts.enable_fsm ? &top_trie : nullptr;
        trie_node   = 0;
        field_buf.clear();
        active_file.clear();
        search_tokens.clear();
        to_tokens.clear();
        create_tokens.clear();
        search_spec.clear();
        diff_spec.clear();
    };

    // 仅更新状态并返回待 Fast-Forward 的确定性字面量（由调用方把前向与 Fast-Forward 合并）
    auto on_trie_terminal = [&](std::string& out_ff_literal) -> void {
        out_ff_literal.clear();
        if (state == FsmState::TOP_LEVEL) {
            const std::string tag = ltrim_copy(field_buf);
            field_buf.clear();
            if (tag == "<@@DESC>") {
                state = FsmState::IN_DESC;
                active_trie = nullptr;
            } else if (tag == "<@@EXEC>") {
                state = FsmState::IN_EXEC;
                active_trie = nullptr;
            } else if (tag == "<@@CREATE>") {
                state = FsmState::IN_CREATE_FILE;
                active_trie = nullptr;
                out_ff_literal = "<@@FILE>";
            } else if (tag == "<@@READ>") {
                state = FsmState::IN_READ_FILE;
                out_ff_literal = "<@@FILE>";
                active_trie = (!file_trie.empty()) ? &file_trie : nullptr;
                trie_node = 0;
            } else if (tag == "<@@DROP>") {
                state = FsmState::IN_DROP_REF;
                out_ff_literal = "<@@REF>";
                active_trie = (!ref_trie.empty()) ? &ref_trie : nullptr;
                trie_node = 0;
            } else if (tag == "<@@REPLACE>") {
                state = FsmState::IN_REPLACE_FILE;
                out_ff_literal = "<@@FILE>";
                active_trie = (!file_trie.empty()) ? &file_trie : nullptr;
                trie_node = 0;
            } else if (tag == "<@@TASK>") {
                state = FsmState::IN_TASK_OP;
                out_ff_literal = "<@@OP>";
                active_trie = (!op_trie.empty()) ? &op_trie : nullptr;
                trie_node = 0;
            } else if (tag == "<@@SELECT>") {
                state = FsmState::IN_SELECT_BODY;
                active_trie = nullptr;
                out_ff_literal = "<@@QUESTION>";
            } else {
                active_trie = nullptr;
            }
            return;
        }
        if (state == FsmState::IN_REPLACE_FILE) {
            active_file = field_buf;
            field_buf.clear();
            active_trie = nullptr;
            state = FsmState::IN_REPLACE_SEARCH;
            search_tokens.clear();
            if (opts.enable_spec_edit && ctx.file_loader) {
                std::string file_content;
                if (ctx.file_loader(active_file, file_content)) {
                    search_spec.set_source_tokens(encode_fragment(model_, file_content));
                }
            }
            out_ff_literal = "</@@FILE><@@SEARCH>\n";
            return;
        }
        if (state == FsmState::IN_READ_FILE) {
            field_buf.clear();
            active_trie = nullptr;
            state = FsmState::IN_READ_AFTER_FILE;
            out_ff_literal = "</@@FILE>";
            return;
        }
        if (state == FsmState::IN_DROP_REF) {
            field_buf.clear();
            completed_blocks += 1;
            out_ff_literal = "</@@REF></@@DROP>\n";
            enter_top_level();
            return;
        }
        if (state == FsmState::IN_TASK_OP) {
            field_buf.clear();
            active_trie = nullptr;
            state = FsmState::IN_TASK_BODY;
            out_ff_literal = "</@@OP><@@ID>";
            return;
        }
        if (state == FsmState::IN_TASK_PARENT) {
            field_buf.clear();
            active_trie = nullptr;
            state = FsmState::IN_TASK_BODY;
            out_ff_literal = "</@@PARENT>";
            return;
        }
    };

    auto td0 = std::chrono::steady_clock::now();

    while (out_stats.generated_tokens < opts.max_new_tokens) {
        const bool allow_stop = (state == FsmState::TOP_LEVEL && trie_node == 0 && completed_blocks > 0);

        // 3a. 仅当不存在 EOS 分支且 Trie 存在唯一确定性路径时，才执行 Fast-Forward
        if (opts.enable_fsm && opts.enable_fast_fwd && active_trie != nullptr && !allow_stop) {
            int end_node = trie_node;
            auto forced = active_trie->unique_forced_suffix(trie_node, &end_node);
            if (!forced.empty()) {
                for (int32_t ft : forced) {
                    field_buf += model_.decode_token(ft);
                }
                trie_node = end_node;
                std::string extra_ff;
                if (active_trie->is_terminal(trie_node)) {
                    on_trie_terminal(extra_ff);
                }
                if (!extra_ff.empty()) {
                    auto extra_toks = encode_fragment(model_, extra_ff);
                    forced.insert(forced.end(), extra_toks.begin(), extra_toks.end());
                }
                const bool need_logits_next = (opts.enable_fsm && active_trie != nullptr);
                if (!run_fast_forward_tokens(forced, need_logits_next)) break;
                continue;
            }
        }

        // 3b. 选择下一个 token（受限 Trie Mask 或 GPU greedy 直出）
        int32_t next_tok = 0;
        if (opts.enable_fsm && active_trie != nullptr && have_logits) {
            auto allowed = active_trie->allowed_next_tokens(trie_node);
            next_tok = argmax_constrained(logits, allowed, allow_stop, model_);
        } else if (have_logits) {
            next_tok = argmax_logits(logits);
        } else {
            next_tok = greedy_tok;
        }

        if (model_.is_stop_token(next_tok)) {
            break;
        }

        // 3c. 自适应窗口批量投机验证路径：
        //     - <@@SEARCH> 优先走目标文件滑窗投机
        //     - <@@TO> 优先走 <@@SEARCH> 原文 Diff 投机
        //     - <@@CONTENT> 走 3-gram Prompt Lookup 投机（避免在非代码标签段误触发）
        std::vector<int32_t> draft;
        const bool in_search_spec = opts.enable_spec_edit && state == FsmState::IN_REPLACE_SEARCH && !search_spec.empty();
        const bool in_diff_spec   = opts.enable_spec_edit && state == FsmState::IN_REPLACE_TO && !diff_spec.empty();
        const bool in_prompt_spec = opts.enable_spec_edit && state == FsmState::IN_CREATE_CONTENT && !prompt_spec.empty();

        if (in_search_spec) {
            std::vector<int32_t> probe = search_tokens;
            probe.push_back(next_tok);
            draft = search_spec.propose(probe, cur_draft_len);
        } else if (in_diff_spec) {
            std::vector<int32_t> probe = to_tokens;
            probe.push_back(next_tok);
            draft = diff_spec.propose(probe, cur_draft_len, /*require_3gram=*/false);
        } else if (in_prompt_spec) {
            std::vector<int32_t> probe = create_tokens;
            probe.push_back(next_tok);
            draft = prompt_spec.propose(probe, cur_draft_len, /*require_3gram=*/true);
        }

        if (!draft.empty()) {
            const int rem = opts.max_new_tokens - out_stats.generated_tokens - 1;
            if (rem <= 0) {
                draft.clear();
            } else if (static_cast<int>(draft.size()) > rem) {
                draft.resize(static_cast<size_t>(rem));
            }
        }

        if (!draft.empty()) {
            emit_token_text(next_tok);
            out_stats.generated_tokens += 1;
            if (in_search_spec) {
                search_tokens.push_back(next_tok);
                out_stats.search_draft_tokens += static_cast<int>(draft.size());
            } else if (in_diff_spec) {
                to_tokens.push_back(next_tok);
                out_stats.diff_draft_tokens += static_cast<int>(draft.size());
            } else {
                create_tokens.push_back(next_tok);
                out_stats.diff_draft_tokens += static_cast<int>(draft.size());
            }

            int     accepted  = 0;
            int32_t bonus_tok = 0;
            if (!model_.verify_draft_tokens(next_tok, draft, n_past, accepted, bonus_tok, nullptr)) {
                break;
            }
            n_past     += 1 + accepted;
            greedy_tok  = bonus_tok;
            have_logits = false;

            if (in_search_spec) {
                out_stats.search_accepted_tokens += accepted;
            } else {
                out_stats.diff_accepted_tokens += accepted;
            }

            // 自适应调整下一轮草案长度：高命中倍增至 max_draft_tokens，低命中折半退回 4
            if (accepted * 2 >= static_cast<int>(draft.size())) {
                cur_draft_len = std::min(opts.max_draft_tokens, cur_draft_len * 2);
            } else if (accepted < 2) {
                cur_draft_len = std::max(4, cur_draft_len / 2);
            }

            for (int i = 0; i < accepted; ++i) {
                int32_t dt = draft[static_cast<size_t>(i)];
                emit_token_text(dt);
                out_stats.generated_tokens += 1;
                if (in_search_spec)      search_tokens.push_back(dt);
                else if (in_diff_spec)   to_tokens.push_back(dt);
                else                     create_tokens.push_back(dt);
            }

            if (state == FsmState::IN_CREATE_CONTENT && ends_with(out_text, "</@@CREATE>")) {
                completed_blocks += 1;
                enter_top_level();
                continue;
            }

            if (state == FsmState::IN_REPLACE_SEARCH && ends_with(out_text, "</@@SEARCH>")) {
                diff_spec.build_from_tokens(search_tokens);
                to_tokens.clear();
                state = FsmState::IN_REPLACE_TO;
                if (!run_fast_forward_str("<@@TO>\n", /*need_logits_after=*/false)) break;
                continue;
            }
            if (state == FsmState::IN_REPLACE_TO && ends_with(out_text, "</@@TO>")) {
                completed_blocks += 1;
                enter_top_level();
                if (!run_fast_forward_str("</@@REPLACE>\n", /*need_logits_after=*/opts.enable_fsm)) break;
                continue;
            }
            continue;
        }

        // 3d. 先发射 next_tok 并更新 FSM 状态，再按新状态决定走 GPU greedy 还是拉取 logits
        std::string piece = emit_token_text(next_tok);
        out_stats.generated_tokens += 1;

        if (state == FsmState::IN_REPLACE_SEARCH) {
            search_tokens.push_back(next_tok);
        } else if (state == FsmState::IN_REPLACE_TO) {
            to_tokens.push_back(next_tok);
        }
        if (active_trie == nullptr) {
            create_tokens.push_back(next_tok);
        }

        std::string pending_ff;
        if (opts.enable_fsm && active_trie != nullptr) {
            field_buf += piece;
            int next_node = active_trie->step(trie_node, next_tok);
            if (next_node < 0) {
                active_trie = nullptr;
            } else {
                trie_node = next_node;
                if (active_trie->is_terminal(trie_node)) {
                    on_trie_terminal(pending_ff);
                }
            }
        } else {
            if (state == FsmState::IN_DESC && ends_with(out_text, "</@@DESC>")) {
                completed_blocks += 1;
                enter_top_level();
            } else if (state == FsmState::IN_EXEC && ends_with(out_text, "</@@EXEC>")) {
                completed_blocks += 1;
                enter_top_level();
            } else if (state == FsmState::IN_CREATE_FILE &&
                       (ends_with(out_text, "</@@FILE>") || ends_with(out_text, "<@@CONTENT>"))) {
                state = FsmState::IN_CREATE_CONTENT;
                if (ends_with(out_text, "</@@FILE>")) pending_ff = "<@@CONTENT>\n";
            } else if (state == FsmState::IN_CREATE_CONTENT && ends_with(out_text, "</@@CREATE>")) {
                completed_blocks += 1;
                enter_top_level();
            } else if (state == FsmState::IN_READ_AFTER_FILE && ends_with(out_text, "</@@READ>")) {
                completed_blocks += 1;
                enter_top_level();
            } else if (state == FsmState::IN_REPLACE_FILE && ends_with(out_text, "</@@FILE>")) {
                size_t p1 = out_text.rfind("<@@FILE>");
                size_t p2 = out_text.rfind("</@@FILE>");
                if (p1 != std::string::npos && p2 != std::string::npos && p2 > p1 + 8) {
                    active_file = out_text.substr(p1 + 8, p2 - (p1 + 8));
                    if (opts.enable_spec_edit && ctx.file_loader) {
                        std::string file_content;
                        if (ctx.file_loader(active_file, file_content)) {
                            search_spec.set_source_tokens(encode_fragment(model_, file_content));
                        }
                    }
                }
                state = FsmState::IN_REPLACE_SEARCH;
                search_tokens.clear();
                pending_ff = "<@@SEARCH>\n";
            } else if (state == FsmState::IN_REPLACE_SEARCH && ends_with(out_text, "</@@SEARCH>")) {
                diff_spec.build_from_tokens(search_tokens);
                to_tokens.clear();
                state = FsmState::IN_REPLACE_TO;
                pending_ff = "<@@TO>\n";
            } else if (state == FsmState::IN_REPLACE_TO && ends_with(out_text, "</@@TO>")) {
                completed_blocks += 1;
                enter_top_level();
                pending_ff = "</@@REPLACE>\n";
            } else if (state == FsmState::IN_TASK_BODY) {
                if (ends_with(out_text, "<@@PARENT>") && opts.enable_fsm && !parent_trie.empty()) {
                    state = FsmState::IN_TASK_PARENT;
                    active_trie = &parent_trie;
                    trie_node = 0;
                    field_buf.clear();
                } else if (ends_with(out_text, "</@@TASK>")) {
                    completed_blocks += 1;
                    enter_top_level();
                }
            } else if (state == FsmState::IN_SELECT_BODY && ends_with(out_text, "</@@SELECT>")) {
                completed_blocks += 1;
                enter_top_level();
            }
        }

        // 若有紧随其后的确定性字面量，与 next_tok 合并成一次批量 Prefill！
        const bool need_logits_next = (opts.enable_fsm && active_trie != nullptr);
        if (opts.enable_fast_fwd && !pending_ff.empty()) {
            auto ff_toks = encode_fragment(model_, pending_ff);
            if (!ff_toks.empty() &&
                out_stats.generated_tokens + static_cast<int>(ff_toks.size()) <= opts.max_new_tokens) {
                std::vector<int32_t> batch;
                batch.reserve(1 + ff_toks.size());
                batch.push_back(next_tok);
                batch.insert(batch.end(), ff_toks.begin(), ff_toks.end());
                if (!forward_step_adaptive(batch, need_logits_next)) break;
                out_stats.generated_tokens    += static_cast<int>(ff_toks.size());
                out_stats.fast_forward_steps  += 1;
                out_stats.fast_forward_tokens += static_cast<int>(ff_toks.size());
                for (int32_t ft : ff_toks) emit_token_text(ft);
                continue;
            }
        }

        if (!forward_step_adaptive({next_tok}, need_logits_next)) {
            break;
        }
    }

    auto td1 = std::chrono::steady_clock::now();
    out_stats.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return true;
}

} // namespace llmoo::edit
