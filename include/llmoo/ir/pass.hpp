#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/graph.hpp"
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

// IR 编译/形状推导 Pass 为每个 cached_var 计算出的完整缓存规格
struct ResolvedCacheSpec {
    std::string name;
    CacheMode   mode          = CacheMode::Append;
    DType       dtype         = DType::F16;
    int         feature_dim   = 0;     // 由上游算子/权重形状自动推导
    int         length        = 0;     // 由 max_len (0 -> cfg.n_ctx) 解析得到
    int         n_layers      = 1;     // 按 layer_idx 使用情况自动统计
    bool        per_layer     = false; // true: 在 for_each_layer 内使用；false: 全局共享
    size_t      total_elems   = 0;
    size_t      total_bytes   = 0;
};

struct CompiledIR {
    ModelIR                                          ir;
    std::vector<ResolvedCacheSpec>                   caches;
    std::unordered_map<std::string, size_t>          cache_index;
    std::unordered_map<std::string, int>             slot_feature_dims;
    size_t                                           total_cache_bytes = 0;

    // 自动优化点：在 Prefill（n_tokens > 1）仅需要最后一个 token 的 logits 时，
    // 从该 op_index 起之后所有算子均逐 token 独立且不再写入任何缓存，可在该位置之前切片到最后一个 token。
    // -1 表示不可提前切片（例如无缓存或最后一个算子之前存在跨 token 依赖）。
    int                                              prefill_last_token_slice_op = -1;
    std::vector<std::string>                         slice_live_slots;

    const ResolvedCacheSpec* find_cache(const std::string& name) const {
        auto it = cache_index.find(name);
        return it == cache_index.end() ? nullptr : &caches[it->second];
    }
};

// 对 ModelIR 执行完整性校验、形状推导、cached_var 长度/维度/层数计算，以及 Prefill 尾部切片分析
bool compile_ir(const ModelIR&        ir,
                const ModelConfig&    cfg,
                const TensorShapeMap& weight_shapes,
                CompiledIR&           out_compiled,
                std::string*          out_error = nullptr);

} // namespace llmoo
