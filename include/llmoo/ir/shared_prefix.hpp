#pragma once

#include "llmoo/ir/pass.hpp"
#include <cstddef>
#include <string>
#include <vector>

namespace llmoo {

// ============================================================================
// 同头多请求（Shared-Prefix Multi-Request）两阶段编译产物：
//   Phase 1 (`prefix_compiled`): 仅批大小 B=1，计算共同前缀 [0..P) 并写入单份共享 KV
//   Phase 2 (`suffix_compiled`): 批大小 B，仅分配私有后缀 KV [B, S_cap]，
//            通过 CASCADE_GQA_ATTENTION 算子以 Hydragen/Cascade Online-Softmax LSE
//            合并单份只读共享前缀 KV 与私有后缀 KV，省去 (B-1)*P 份 KV 内存并复用权重访存！
// ============================================================================
struct CompiledSharedPrefixIR {
    CompiledIR prefix_compiled; // Phase 1: B=1, prefix KV 长度 = prefix_len
    CompiledIR suffix_compiled; // Phase 2: B=batch_size, 私有后缀 KV 长度 = suffix_capacity

    int    batch_size             = 1;
    int    prefix_len             = 0;
    int    suffix_capacity        = 0;
    bool   uses_cascade_attention = false;

    // 编译期自动推导的精确 KV Cache 内存统计（单位：字节）
    size_t shared_prefix_kv_bytes  = 0; // 1 * P * kv_per_tok（所有 B 请求共享 1 份！）
    size_t private_suffix_kv_bytes = 0; // B * S_cap * kv_per_tok（每个请求仅存各自后缀+生成）
    size_t total_shared_kv_bytes   = 0; // shared_prefix_kv_bytes + private_suffix_kv_bytes
    size_t independent_kv_bytes    = 0; // B * (P + S_cap) * kv_per_tok（传统独立请求基线）
    size_t saved_kv_bytes          = 0; // (B - 1) * P * kv_per_tok
    double kv_savings_pct          = 0.0;
};

// 自动 IR-to-IR 编译 Pass：将任意标准 GQA Transformer ModelIR 自动改写为同头多请求两阶段图
bool compile_shared_prefix_ir(const ModelIR&            base_ir,
                              const ModelConfig&        cfg,
                              const TensorShapeMap&     weight_shapes,
                              const TargetCapabilities& caps,
                              int                       batch_size,
                              int                       prefix_len,
                              int                       suffix_capacity,
                              CompiledSharedPrefixIR&   out_compiled,
                              std::string*              out_error = nullptr);

// 向后兼容重载（使用默认通用能力集）
bool compile_shared_prefix_ir(const ModelIR&          base_ir,
                              const ModelConfig&      cfg,
                              const TensorShapeMap&   weight_shapes,
                              int                     batch_size,
                              int                     prefix_len,
                              int                     suffix_capacity,
                              CompiledSharedPrefixIR& out_compiled,
                              std::string*            out_error = nullptr);

} // namespace llmoo
