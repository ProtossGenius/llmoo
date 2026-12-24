#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/core/roofline.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/ir/shared_prefix.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

// ============================================================================
// Phase 3B: Continuous Ragged Batching & PagedAttention / Hybrid Slot-State Pool
// ============================================================================
struct RaggedBatchEnvelope {
    std::vector<int32_t>          tokens_flat;   // [T_total]
    std::vector<int32_t>          pos_ids;       // [T_total] explicit position ID for each token
    std::vector<int32_t>          seq_ids;       // [T_total] sequence index in [0..B-1]
    std::vector<int32_t>          cu_seqlens;    // [B + 1] cumulative token offsets
    std::vector<int32_t>          context_lens;  // [B] total context length AFTER appending this batch
    std::vector<std::vector<int>> page_tables;   // [B][num_pages] logical page -> physical page ID
    std::vector<int32_t>          state_slots;   // [B] physical slot index for Set/SSM state caches
};

class PagedKvPool {
public:
    struct PagedBank {
        std::string                     name;
        VirtualCacheKind                kind        = VirtualCacheKind::PagedAppend;
        int                             n_layers    = 1;
        int                             feature_dim = 0;
        int                             page_size   = 16;
        int                             num_pages   = 0;
        int                             window      = 0; // PagedRing sliding window (0 => full Append)
        std::vector<std::vector<float>> layers;          // [n_layers][num_pages * page_size * feature_dim]
    };

    struct SlotStateBank {
        std::string                     name;
        int                             n_layers            = 1;
        int                             feature_dim         = 0;
        int                             state_len           = 1;
        int                             max_concurrent_seqs = 256;
        std::vector<std::vector<float>> layers;             // [n_layers][max_concurrent_seqs * state_len * feature_dim]
    };

    PagedKvPool() : pool_id_(next_pool_id()) {}

    bool init(const CompiledIR& compiled,
              int               num_pages           = 256,
              int               default_page_size   = 16,
              int               max_concurrent_seqs = 256) {
        if (num_pages <= 0 || default_page_size <= 0 || max_concurrent_seqs <= 0) return false;
        num_pages_           = num_pages;
        page_size_           = default_page_size;
        max_concurrent_seqs_ = max_concurrent_seqs;

        // Apply ServingSchedule page_size / max_concurrent_seqs overrides if present
        std::unordered_map<std::string, CacheVirtualSpec> spec_map;
        for (const auto& cs : compiled.serving_schedule.cache_specs) {
            spec_map[cs.cache_name] = cs;
            if ((cs.kind == VirtualCacheKind::PagedAppend || cs.kind == VirtualCacheKind::PagedRing) &&
                cs.page_size > 0) {
                page_size_ = cs.page_size;
            }
            if (cs.kind == VirtualCacheKind::SlotState && cs.max_concurrent_seqs > 0) {
                max_concurrent_seqs_ = std::max(max_concurrent_seqs_, cs.max_concurrent_seqs);
            }
        }

        paged_banks_.clear();
        slot_banks_.clear();
        for (const auto& rc : compiled.caches) {
            VirtualCacheKind kind = VirtualCacheKind::PagedAppend;
            int p_sz   = page_size_;
            int window = (rc.mode == CacheMode::Ring) ? rc.length : 0;
            int m_seqs = max_concurrent_seqs_;
            if (auto it = spec_map.find(rc.name); it != spec_map.end()) {
                kind = it->second.kind;
                if (it->second.page_size > 0) p_sz = it->second.page_size;
                if (it->second.window > 0) window = it->second.window;
                if (it->second.max_concurrent_seqs > 0) m_seqs = it->second.max_concurrent_seqs;
            } else {
                if (rc.mode == CacheMode::Ring) kind = VirtualCacheKind::PagedRing;
                else if (rc.mode == CacheMode::Set) kind = VirtualCacheKind::SlotState;
                else kind = VirtualCacheKind::PagedAppend;
            }

            if (kind == VirtualCacheKind::SlotState) {
                SlotStateBank sb;
                sb.name                = rc.name;
                sb.n_layers            = std::max(1, rc.n_layers);
                sb.feature_dim         = rc.feature_dim;
                sb.state_len           = std::max(1, rc.length);
                sb.max_concurrent_seqs = m_seqs;
                const size_t elems = static_cast<size_t>(sb.max_concurrent_seqs) *
                                     static_cast<size_t>(sb.state_len) *
                                     static_cast<size_t>(sb.feature_dim);
                sb.layers.assign(static_cast<size_t>(sb.n_layers), std::vector<float>(elems, 0.0f));
                slot_banks_.emplace(rc.name, std::move(sb));
            } else {
                PagedBank pb;
                pb.name        = rc.name;
                pb.kind        = kind;
                pb.n_layers    = std::max(1, rc.n_layers);
                pb.feature_dim = rc.feature_dim;
                pb.page_size   = p_sz;
                pb.num_pages   = num_pages_;
                pb.window      = (kind == VirtualCacheKind::PagedRing) ? window : 0;
                const size_t elems = static_cast<size_t>(pb.num_pages) *
                                     static_cast<size_t>(pb.page_size) *
                                     static_cast<size_t>(pb.feature_dim);
                pb.layers.assign(static_cast<size_t>(pb.n_layers), std::vector<float>(elems, 0.0f));
                paged_banks_.emplace(rc.name, std::move(pb));
            }
        }

        reset();
        return true;
    }

    void reset() {
        free_pages_.clear();
        free_pages_.reserve(static_cast<size_t>(num_pages_));
        for (int p = num_pages_ - 1; p >= 0; --p) free_pages_.push_back(p);
        page_ref_count_.assign(static_cast<size_t>(num_pages_), 0);
        radix_pinned_.assign(static_cast<size_t>(num_pages_), false);
        radix_root_ = std::make_unique<RadixNode>();

        free_state_slots_.clear();
        free_state_slots_.reserve(static_cast<size_t>(max_concurrent_seqs_));
        for (int s = max_concurrent_seqs_ - 1; s >= 0; --s) free_state_slots_.push_back(s);

        for (auto& [_, pb] : paged_banks_) {
            for (auto& buf : pb.layers) std::fill(buf.begin(), buf.end(), 0.0f);
        }
        for (auto& [_, sb] : slot_banks_) {
            for (auto& buf : sb.layers) std::fill(buf.begin(), buf.end(), 0.0f);
        }
        ++reset_generation_;
    }

    uint64_t pool_id() const noexcept { return pool_id_; }
    uint64_t reset_generation() const noexcept { return reset_generation_; }
    int      page_size() const noexcept { return page_size_; }
    int      num_pages() const noexcept { return num_pages_; }
    int      max_concurrent_seqs() const noexcept { return max_concurrent_seqs_; }
    int      num_free_pages() const noexcept { return static_cast<int>(free_pages_.size()); }
    int      num_free_state_slots() const noexcept { return static_cast<int>(free_state_slots_.size()); }

    int page_ref_count(int phys_page) const noexcept {
        if (phys_page < 0 || phys_page >= num_pages_) return 0;
        return page_ref_count_[static_cast<size_t>(phys_page)];
    }

    // Radix Prefix Tree: match full page_size blocks from the start of token_ids.
    // Shares matching physical pages zero-copy (increments refcount) and returns out_matched_tokens.
    void acquire_prefix_pages(const std::vector<int32_t>& token_ids,
                              std::vector<int>&           out_page_table,
                              int&                        out_matched_tokens) {
        out_page_table.clear();
        out_matched_tokens = 0;
        if (!radix_root_ || page_size_ <= 0) return;

        RadixNode* cur = radix_root_.get();
        const int n_full_blocks = static_cast<int>(token_ids.size()) / page_size_;
        for (int b = 0; b < n_full_blocks; ++b) {
            std::vector<int32_t> key(
                token_ids.begin() + static_cast<std::ptrdiff_t>(b * page_size_),
                token_ids.begin() + static_cast<std::ptrdiff_t>((b + 1) * page_size_));
            auto it = cur->children.find(key);
            if (it == cur->children.end() || it->second->phys_page < 0) break;
            const int phys = it->second->phys_page;
            if (phys >= num_pages_ || page_ref_count_[static_cast<size_t>(phys)] <= 0) break;
            page_ref_count_[static_cast<size_t>(phys)] += 1;
            out_page_table.push_back(phys);
            out_matched_tokens += page_size_;
            cur = it->second.get();
        }
    }

    // Register all complete page_size blocks of token_ids into the Radix Prefix Tree for future zero-copy sharing.
    void register_prefix_pages(const std::vector<int32_t>& token_ids,
                               const std::vector<int>&     page_table) {
        if (!radix_root_ || page_size_ <= 0) return;
        RadixNode* cur = radix_root_.get();
        const int n_full_blocks = std::min(static_cast<int>(token_ids.size()) / page_size_,
                                           static_cast<int>(page_table.size()));
        for (int b = 0; b < n_full_blocks; ++b) {
            const int phys = page_table[static_cast<size_t>(b)];
            if (phys < 0 || phys >= num_pages_) break;
            std::vector<int32_t> key(
                token_ids.begin() + static_cast<std::ptrdiff_t>(b * page_size_),
                token_ids.begin() + static_cast<std::ptrdiff_t>((b + 1) * page_size_));
            auto& child = cur->children[key];
            if (!child) {
                child = std::make_unique<RadixNode>();
                child->phys_page = phys;
                if (!radix_pinned_[static_cast<size_t>(phys)]) {
                    radix_pinned_[static_cast<size_t>(phys)] = true;
                    page_ref_count_[static_cast<size_t>(phys)] += 1;
                }
            }
            cur = child.get();
        }
    }

    // Allocate fresh physical pages until page_table covers required_context_len tokens.
    bool ensure_seq_pages(std::vector<int>& page_table, int required_context_len) {
        if (required_context_len <= 0) return true;
        const int needed = (required_context_len + page_size_ - 1) / page_size_;
        while (static_cast<int>(page_table.size()) < needed) {
            if (free_pages_.empty()) {
                evict_unused_radix_pages();
                if (free_pages_.empty()) return false;
            }
            const int phys = free_pages_.back();
            free_pages_.pop_back();
            page_ref_count_[static_cast<size_t>(phys)] = 1;
            page_table.push_back(phys);
        }
        return true;
    }

    // Acquire a dedicated physical state slot for Set/SSM caches.
    int32_t acquire_state_slot() {
        if (free_state_slots_.empty()) return -1;
        const int32_t slot = free_state_slots_.back();
        free_state_slots_.pop_back();
        // Zero host state buffers for the freshly acquired slot
        for (auto& [_, sb] : slot_banks_) {
            const size_t stride = static_cast<size_t>(sb.state_len) * static_cast<size_t>(sb.feature_dim);
            for (auto& buf : sb.layers) {
                std::fill_n(buf.data() + static_cast<size_t>(slot) * stride, stride, 0.0f);
            }
        }
        return slot;
    }

    void release_state_slot(int32_t slot) {
        if (slot < 0 || slot >= max_concurrent_seqs_) return;
        free_state_slots_.push_back(slot);
    }

    // Release a sequence's page references (and optional SlotState slot).
    void release_seq(const std::vector<int>& page_table, int32_t state_slot = -1) {
        for (int phys : page_table) {
            if (phys < 0 || phys >= num_pages_) continue;
            auto& rc = page_ref_count_[static_cast<size_t>(phys)];
            if (rc > 0) --rc;
            if (rc == 0) {
                radix_pinned_[static_cast<size_t>(phys)] = false;
                free_pages_.push_back(phys);
            }
        }
        if (state_slot >= 0) release_state_slot(state_slot);
    }

    // Unpin and reclaim any Radix-cached pages that have no active sequence references (refcount == 1).
    void evict_unused_radix_pages() {
        if (!radix_root_) return;
        evict_radix_dfs(radix_root_.get());
    }

    PagedBank*       find_paged_bank(const std::string& name)       { auto it = paged_banks_.find(name); return it == paged_banks_.end() ? nullptr : &it->second; }
    const PagedBank* find_paged_bank(const std::string& name) const { auto it = paged_banks_.find(name); return it == paged_banks_.end() ? nullptr : &it->second; }

    SlotStateBank*       find_slot_bank(const std::string& name)       { auto it = slot_banks_.find(name); return it == slot_banks_.end() ? nullptr : &it->second; }
    const SlotStateBank* find_slot_bank(const std::string& name) const { auto it = slot_banks_.find(name); return it == slot_banks_.end() ? nullptr : &it->second; }

    const std::unordered_map<std::string, PagedBank>&     paged_banks() const noexcept { return paged_banks_; }
    const std::unordered_map<std::string, SlotStateBank>& slot_banks()  const noexcept { return slot_banks_; }

    // Inspect a sequence's isolated SlotState buffer (host copy, synced by backends)
    std::vector<float> read_slot_state(const std::string& cache_name, int layer_idx, int32_t slot) const {
        const auto* sb = find_slot_bank(cache_name);
        if (!sb || slot < 0 || slot >= sb->max_concurrent_seqs) return {};
        const int l = std::clamp(layer_idx, 0, sb->n_layers - 1);
        const size_t stride = static_cast<size_t>(sb->state_len) * static_cast<size_t>(sb->feature_dim);
        const auto& buf = sb->layers[static_cast<size_t>(l)];
        return std::vector<float>(buf.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(slot) * stride),
                                  buf.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(slot + 1) * stride));
    }

private:
    struct RadixNode {
        int                                                      phys_page = -1;
        std::map<std::vector<int32_t>, std::unique_ptr<RadixNode>> children;
    };

    bool evict_radix_dfs(RadixNode* node) {
        for (auto it = node->children.begin(); it != node->children.end(); ) {
            if (evict_radix_dfs(it->second.get())) {
                it = node->children.erase(it);
            } else {
                ++it;
            }
        }
        if (node != radix_root_.get() && node->children.empty() && node->phys_page >= 0) {
            const int phys = node->phys_page;
            if (radix_pinned_[static_cast<size_t>(phys)] && page_ref_count_[static_cast<size_t>(phys)] == 1) {
                radix_pinned_[static_cast<size_t>(phys)] = false;
                page_ref_count_[static_cast<size_t>(phys)] = 0;
                free_pages_.push_back(phys);
                node->phys_page = -1;
                return true;
            }
        }
        return false;
    }

    static uint64_t next_pool_id() noexcept {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    uint64_t                                       pool_id_             = 0;
    uint64_t                                       reset_generation_    = 0;
    int                                            num_pages_           = 0;
    int                                            page_size_           = 16;
    int                                            max_concurrent_seqs_ = 256;
    std::vector<int>                               free_pages_;
    std::vector<int>                               page_ref_count_;
    std::vector<bool>                              radix_pinned_;
    std::unique_ptr<RadixNode>                     radix_root_;
    std::vector<int32_t>                           free_state_slots_;
    std::unordered_map<std::string, PagedBank>     paged_banks_;
    std::unordered_map<std::string, SlotStateBank> slot_banks_;
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual const char* name() const = 0;

    // 0. 报告当前后端（及运行时检测到的 GPU）所支持的算子与图融合能力
    virtual TargetCapabilities capabilities() const {
        TargetCapabilities caps;
        caps.target_name = name();
        return caps;
    }

    // 0b. 报告目标设备物理带宽与算力规格（用于 Roofline 物理墙参考计算）
    virtual HardwareSpec hardware_spec() const {
        HardwareSpec hw;
        hw.device_name = name();
        return hw;
    }

    // 1. 从 GGUF/模型路径加载权重、超参数、词表和权重形状表（用于 IR Pass 自动推导）
    virtual bool load_gguf(const char*     gguf_path,
                           int             max_ctx,
                           ModelConfig&    out_cfg,
                           VocabData&      out_vocab,
                           TensorShapeMap& out_weight_shapes) = 0;

    // 1b. 从统一解析后的 ParsedModel（支持内存零 POSIX I/O 及多格式）加载权重
    virtual bool load_parsed_model(const io::ParsedModel& /*parsed*/,
                                   ModelConfig&           /*out_cfg*/,
                                   VocabData&             /*out_vocab*/,
                                   TensorShapeMap&        /*out_weight_shapes*/) {
        return false;
    }

    // 1c. 零重复拷贝流式 pread 加载（支持浏览器 File.slice / VFS 零拷贝逐张量直传 GPU）
    virtual bool load_pread_streaming(const io::PreadFn& pread,
                                      size_t             total_size,
                                      int                max_ctx,
                                      ModelConfig&       out_cfg,
                                      VocabData&         out_vocab,
                                      TensorShapeMap&    out_weight_shapes,
                                      const uint8_t*     tok_data  = nullptr,
                                      size_t             tok_size  = 0,
                                      const std::string& hint_path = "") {
        io::ParsedModel parsed;
        std::string err;
        if (!io::load_model_pread(pread, total_size, max_ctx, parsed, &err, tok_data, tok_size, hint_path)) {
            return false;
        }
        return load_parsed_model(parsed, out_cfg, out_vocab, out_weight_shapes);
    }

    // 2. 从 0 初始化空模型参数（依据 cfg 与外部解析后的 params，支持随机初始化与训练）
    virtual bool init_empty(const ModelConfig&            cfg,
                            const std::vector<ParamSpec>& params,
                            uint64_t                      seed,
                            TensorShapeMap&               out_weight_shapes) = 0;

    // 3. 按 IR 编译阶段推导出的 ResolvedCacheSpec 分配全部通用缓存（KV / Ring / State 等）
    virtual bool init_caches(const CompiledIR& compiled) = 0;

    // 4. 清空全部持久化缓存
    virtual void reset_caches() = 0;

    // 4b. 将持久化缓存逻辑截断/回滚到指定 n_past（用于投机回退与多轮前缀复用）
    virtual void truncate_caches(int /*n_past*/) {}

    // 4c. 是否支持任意历史位置 n_past 的无损前缀截断（纯 KV 模型为 true，含循环 SSM/PLE 状态的模型为 false）
    virtual bool supports_prefix_truncate() const { return true; }

    // 5. LLM 推理前向传播（离散 token IDs -> 最后一个 token 的 logits）
    virtual bool execute(const CompiledIR&           compiled,
                         const std::vector<int32_t>& tokens,
                         int                         n_past,
                         std::vector<float>&         out_logits) = 0;

    // 5b. 快速贪心前向传播（可选：在 GPU 上直接完成 argmax，仅回传 4 字节 token_id）
    virtual bool execute_greedy(const CompiledIR&           compiled,
                                const std::vector<int32_t>& tokens,
                                int                         n_past,
                                int32_t&                    out_next_token) {
        std::vector<float> logits;
        if (!execute(compiled, tokens, n_past, logits) || logits.empty()) return false;
        int32_t best = 0;
        for (size_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > logits[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
        }
        out_next_token = best;
        return true;
    }

    // 5c. 连续贪心自回归解码（允许 MLX 等异步执行后端做 1-step async_eval 流水线隐藏 CPU 构图开销）
    // 从 (first_token, n_past) 起连续前向 n_steps 次，每次产出的 token 写入 out_tokens
    virtual bool decode_greedy_steps(const CompiledIR&     compiled,
                                     int32_t               first_token,
                                     int                   n_past,
                                     int                   n_steps,
                                     int                   eos_id,
                                     int                   bos_id,
                                     bool                  stop_on_eos,
                                     std::vector<int32_t>& out_tokens) {
        out_tokens.clear();
        if (n_steps <= 0) return true;
        auto is_eos_tok = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            for (int32_t e : compiled.eos_ids) {
                if (tid == e) return true;
            }
            return false;
        };
        out_tokens.reserve(static_cast<size_t>(n_steps));
        int32_t cur = first_token;
        for (int s = 0; s < n_steps; ++s) {
            if (!execute_greedy(compiled, {cur}, n_past + s, cur)) return false;
            out_tokens.push_back(cur);
            if (stop_on_eos && is_eos_tok(cur)) break;
        }
        return true;
    }

    // 5d. 流式连续贪心自回归解码（每产出 1 个已验证 token 立刻回调 on_token；回调返回 false 时提前终止）
    virtual bool decode_greedy_steps_stream(const CompiledIR&                   compiled,
                                            int32_t                             first_token,
                                            int                                 n_past,
                                            int                                 n_steps,
                                            int                                 eos_id,
                                            int                                 bos_id,
                                            bool                                stop_on_eos,
                                            const std::function<bool(int32_t)>& on_token) {
        if (n_steps <= 0) return true;
        auto is_eos_tok = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            for (int32_t e : compiled.eos_ids) {
                if (tid == e) return true;
            }
            return false;
        };
        int32_t cur = first_token;
        for (int s = 0; s < n_steps; ++s) {
            if (!execute_greedy(compiled, {cur}, n_past + s, cur)) return false;
            if (stop_on_eos && is_eos_tok(cur)) break;
            if (on_token && !on_token(cur)) break;
        }
        return true;
    }

    // 5e. 投机草案验证：从 n_past 开始以 anchor_token 为锚点验证 draft_tokens[0..K-1]，
    //     返回连续通过的 draft 数量 out_accepted、紧随其后的模型预测 token out_next_token，
    //     以及可选的该位置完整 logits（供受限解码使用）。
    virtual bool verify_draft_tokens(const CompiledIR&           compiled,
                                     int32_t                     anchor_token,
                                     const std::vector<int32_t>& draft_tokens,
                                     int                         n_past,
                                     int&                        out_accepted,
                                     int32_t&                    out_next_token,
                                     std::vector<float>*         out_next_logits = nullptr) {
        out_accepted   = 0;
        out_next_token = 0;
        std::vector<float> logits;
        const int K = static_cast<int>(draft_tokens.size());
        for (int i = 0; i <= K; ++i) {
            const int32_t tok = (i == 0) ? anchor_token : draft_tokens[static_cast<size_t>(i - 1)];
            int32_t pred = 0;
            if (out_next_logits != nullptr) {
                if (!execute(compiled, {tok}, n_past + i, logits) || logits.empty()) return false;
                pred = 0;
                for (size_t v = 1; v < logits.size(); ++v) {
                    if (logits[v] > logits[static_cast<size_t>(pred)]) pred = static_cast<int32_t>(v);
                }
            } else {
                if (!execute_greedy(compiled, {tok}, n_past + i, pred)) return false;
            }
            if (i < K && pred == draft_tokens[static_cast<size_t>(i)]) {
                out_accepted += 1;
                continue;
            }
            out_next_token = pred;
            if (out_next_logits != nullptr) {
                *out_next_logits = std::move(logits);
            }
            truncate_caches(n_past + out_accepted + 1);
            return true;
        }
        return true;
    }

    // 6. 连续浮点特征批前向传播（例如 MNIST：[batch_size, input_dim] -> [batch_size, n_vocab]）
    virtual bool forward_batch(const CompiledIR&         compiled,
                               const std::vector<float>& inputs,
                               int                       batch_size,
                               std::vector<float>&       out_logits) = 0;

    // 7. 单步训练（前向 + 交叉熵 Loss + 反向传播 + AdamW/SGD 参数更新）
    virtual bool train_step(const CompiledIR&           compiled,
                            const std::vector<float>&   inputs,
                            const std::vector<int32_t>& labels,
                            int                         batch_size,
                            const TrainConfig&          train_cfg,
                            TrainMetrics&               out_metrics) = 0;

    // 7b. 可选：离散 token 序列 Causal LM 单步训练（WGPU 全 GPU 反向传播 + AdamW/SGD）
    virtual bool train_step_tokens(const CompiledIR&           /*compiled*/,
                                   const std::vector<int32_t>& /*tokens*/,
                                   const std::vector<int32_t>& /*targets*/,
                                   const TrainConfig&          /*train_cfg*/,
                                   TrainMetrics&               /*out_metrics*/,
                                   float                       /*max_grad_norm*/ = 0.0f) {
        return false;
    }

    // 7c. 可选：MSE 回归单步训练
    virtual bool train_step_mse(const CompiledIR&         /*compiled*/,
                                const std::vector<float>& /*inputs*/,
                                const std::vector<float>& /*targets*/,
                                int                       /*batch_size*/,
                                const TrainConfig&        /*train_cfg*/,
                                TrainMetrics&             /*out_metrics*/,
                                float                     /*max_grad_norm*/ = 0.0f) {
        return false;
    }

    // 8. 导出当前权重与配置到标准 GGUF 文件
    virtual bool save_gguf(const char*        gguf_path,
                           const ModelConfig& cfg) const = 0;

    // 8b. 导出当前全部权重为连续 F32 张量列表（供多格式文件与内存导出复用）
    virtual bool export_weights_f32(std::vector<io::ExportTensorF32>& /*out_tensors*/) const {
        return false;
    }

    // 9. 可选 MTP (Multi-Token Prediction) 投机解码支持（如 Qwen4 内置 MTP 草案头）
    struct MtpStats {
        int total_rounds   = 0;
        int total_drafts   = 0;
        int total_accepted = 0;
        int total_emitted  = 0;
    };

    virtual void     set_mtp_config(bool /*enabled*/, int /*n_drafts*/) {}
    virtual bool     has_mtp() const noexcept { return false; }
    virtual MtpStats mtp_stats() const noexcept { return {}; }
    virtual void     reset_mtp_stats() noexcept {}

    // 9b. 释放后端空闲临时内存池（如 MLX Metal 缓存池）
    virtual void release_unused_cache() {}

    // 9c. 持久化/恢复完整前缀推理状态（KV + GDN/PLE + MTP）
    virtual bool save_prefix_state(const std::string& /*path*/, const std::vector<int32_t>& /*tokens*/) {
        return false;
    }
    virtual bool load_prefix_state(const std::string& /*path*/, std::vector<int32_t>& /*out_tokens*/) {
        return false;
    }

    // 10. 同头多请求（Shared-Prefix Multi-Request）批执行接口：
    //     Phase 1 仅计算 1 次共同前缀并常驻单份共享 KV；Phase 2 对 B 个不同后缀共享该前缀 KV 执行解码
    struct SharedPrefixResult {
        std::vector<std::vector<int32_t>> token_ids;
        std::vector<std::string>          finish_reasons;
        int    prefix_tokens           = 0;
        int    suffix_tokens_total     = 0;
        int    completion_tokens_total = 0;
        double prefix_prefill_ms       = 0.0;
        double suffix_prefill_ms       = 0.0;
        double decode_ms               = 0.0;
        size_t shared_kv_bytes         = 0;
        size_t independent_kv_bytes    = 0;
        size_t saved_kv_bytes          = 0;
        double kv_savings_pct          = 0.0;
        bool   used_cascade_batch      = false;
    };

    virtual bool execute_shared_prefix_batch(const CompiledIR&                        base_compiled,
                                             const CompiledSharedPrefixIR&            sp_compiled,
                                             const std::vector<int32_t>&              prefix_tokens,
                                             const std::vector<std::vector<int32_t>>& suffixes,
                                             int                                      max_new_tokens,
                                             int                                      eos_id,
                                             int                                      bos_id,
                                             const std::vector<int>&                  eos_ids,
                                             SharedPrefixResult&                      out_result) {
        // 通用回退路径（WGPU/CPU）：单次 Prefill 前缀写入 KV[0..P)，逐后缀从 n_past=P 复用前缀 KV
        // 依然 100% 节省 (B-1)*P 前缀计算与 (B-1)*P 前缀 KV 内存！
        out_result = SharedPrefixResult{};
        if (prefix_tokens.empty() || suffixes.empty()) return false;

        const size_t B = suffixes.size();
        const int    P = static_cast<int>(prefix_tokens.size());
        out_result.token_ids.resize(B);
        out_result.finish_reasons.assign(B, "stop");
        out_result.prefix_tokens        = P;
        out_result.shared_kv_bytes      = sp_compiled.total_shared_kv_bytes;
        out_result.independent_kv_bytes = sp_compiled.independent_kv_bytes;
        out_result.saved_kv_bytes       = sp_compiled.saved_kv_bytes;
        out_result.kv_savings_pct       = sp_compiled.kv_savings_pct;
        out_result.used_cascade_batch   = false;

        auto is_stop = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            for (int e : eos_ids) if (tid == e) return true;
            for (int32_t e : base_compiled.eos_ids) if (tid == e) return true;
            return false;
        };

        reset_caches();
        int32_t prefix_next = 0;
        auto t0 = std::chrono::steady_clock::now();
        if (!execute_greedy(base_compiled, prefix_tokens, 0, prefix_next)) return false;
        auto t1 = std::chrono::steady_clock::now();
        out_result.prefix_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        double sum_suf_ms = 0.0;
        double sum_dec_ms = 0.0;
        for (size_t b = 0; b < B; ++b) {
            const auto& suf = suffixes[b];
            out_result.suffix_tokens_total += static_cast<int>(suf.size());
            int32_t first_tok = prefix_next;
            int     n_past    = P;
            if (!suf.empty()) {
                auto ts0 = std::chrono::steady_clock::now();
                if (!execute_greedy(base_compiled, suf, P, first_tok)) return false;
                auto ts1 = std::chrono::steady_clock::now();
                sum_suf_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                n_past = P + static_cast<int>(suf.size());
            }
            if (max_new_tokens <= 0 || is_stop(first_tok)) {
                out_result.finish_reasons[b] = (max_new_tokens <= 0) ? "length" : "stop";
                continue;
            }
            out_result.token_ids[b].push_back(first_tok);
            out_result.completion_tokens_total += 1;

            if (max_new_tokens > 1) {
                std::vector<int32_t> rest;
                auto td0 = std::chrono::steady_clock::now();
                if (!decode_greedy_steps(base_compiled, first_tok, n_past, max_new_tokens - 1,
                                         eos_id, bos_id, true, rest)) {
                    return false;
                }
                auto td1 = std::chrono::steady_clock::now();
                sum_dec_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
                bool hit_stop = false;
                for (int32_t tid : rest) {
                    if (is_stop(tid)) { hit_stop = true; break; }
                    out_result.token_ids[b].push_back(tid);
                    out_result.completion_tokens_total += 1;
                }
                out_result.finish_reasons[b] = hit_stop ? "stop" : "length";
            } else {
                out_result.finish_reasons[b] = "length";
            }
        }
        out_result.suffix_prefill_ms = sum_suf_ms;
        out_result.decode_ms         = sum_dec_ms;
        return true;
    }

    // 11. Phase 3B: Continuous Ragged Batching + PagedAttention / Hybrid Set Slot-State Execution
    //     Flattens B variable-length mixed prefill/decode sequences into [T_total, D], scatters KV into
    //     PagedKvPool physical pages, runs varlen paged GQA (Append + Ring) & isolated Set SlotStates,
    //     and outputs out_seq_last_logits of shape [B, n_vocab].
    virtual bool execute_ragged_paged(const CompiledIR&          /*compiled*/,
                                      const RaggedBatchEnvelope& /*env*/,
                                      PagedKvPool&               /*pool*/,
                                      std::vector<float>&        /*out_seq_last_logits*/) {
        return false;
    }
};

#define LLMOO_HAS_MULTI_BACKEND_SWITCH 1

// 编译期由 CMake 宏（LLMOO_BACKEND_WGPU / LLMOO_BACKEND_MLX / LLMOO_BACKEND_CUDA / LLMOO_BACKEND_ROCM / LLMOO_BACKEND_CPU）决定后端实现
std::unique_ptr<Backend> create_backend();

// 始终可用的纯 CPU 参考与训练后端工厂（可与 WGPU 等 GPU 后端共存于同一二进制中，支持运行时无缝切换）
std::unique_ptr<Backend> create_cpu_backend();

} // namespace llmoo
