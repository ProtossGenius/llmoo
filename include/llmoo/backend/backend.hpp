#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/pass.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace llmoo {

class Backend {
public:
    virtual ~Backend() = default;

    virtual const char* name() const = 0;

    // 1. 从 GGUF 加载权重、超参数、词表和权重形状表（用于 IR Pass 自动推导）
    virtual bool load_gguf(const char*     gguf_path,
                           int             max_ctx,
                           ModelConfig&    out_cfg,
                           VocabData&      out_vocab,
                           TensorShapeMap& out_weight_shapes) = 0;

    // 2. 从 0 初始化空模型参数（依据 cfg 与 ir.params，支持随机初始化与训练）
    virtual bool init_empty(const ModelConfig& cfg,
                            const ModelIR&     ir,
                            uint64_t           seed,
                            TensorShapeMap&    out_weight_shapes) = 0;

    // 3. 按 IR 编译阶段推导出的 ResolvedCacheSpec 分配全部通用缓存（KV / Ring / State 等）
    virtual bool init_caches(const CompiledIR& compiled) = 0;

    // 4. 清空全部持久化缓存
    virtual void reset_caches() = 0;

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
        out_tokens.reserve(static_cast<size_t>(n_steps));
        int32_t cur = first_token;
        for (int s = 0; s < n_steps; ++s) {
            if (!execute_greedy(compiled, {cur}, n_past + s, cur)) return false;
            out_tokens.push_back(cur);
            if (stop_on_eos && (cur == eos_id || cur == bos_id)) break;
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
        int32_t cur = first_token;
        for (int s = 0; s < n_steps; ++s) {
            if (!execute_greedy(compiled, {cur}, n_past + s, cur)) return false;
            if (stop_on_eos && (cur == eos_id || cur == bos_id)) break;
            if (on_token && !on_token(cur)) break;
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

    // 8. 导出当前权重与配置到标准 GGUF 文件
    virtual bool save_gguf(const char*        gguf_path,
                           const ModelConfig& cfg) const = 0;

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
};

// 编译期由 CMake 宏（LLMOO_BACKEND_GGML / LLMOO_BACKEND_MLX / LLMOO_BACKEND_CPU）决定后端实现
std::unique_ptr<Backend> create_backend();

} // namespace llmoo
