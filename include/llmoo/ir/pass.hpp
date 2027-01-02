#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/kernel_catalog.hpp"
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

#define LLMOO_HAS_IR_XRAY 1
#ifndef LLMOO_HAS_SERVING_SCHEDULE
#define LLMOO_HAS_SERVING_SCHEDULE 1
#endif

// 目标后端硬件与算子能力描述：模型侧保持朴素 IR，由 compile_ir 依据此能力集校验、降级与融合
struct TargetCapabilities {
    std::string target_name          = "generic";
    OpMask      supported_ops_mask   = all_ops_mask();
    int         compute_major        = 0;
    int         compute_minor        = 0;
    bool        has_int8_dp4a        = false;
    bool        has_fp16_tensor_core = false;
    bool        supports_cuda_graph  = false;
    bool        fuse_qkv                 = false;
    bool        fuse_parallel_linear     = false; // 通用 N>=2 路同源 LINEAR 融合（N=3 时优先发 FusedQKV）
    bool        fuse_gate_up_swiglu      = false;
    bool        fuse_gate_up_geglu       = false;
    bool        fuse_residual_norm       = false;
    bool        fuse_rope_cache          = false;
    bool        fuse_linear_residual     = false; // LINEAR + (RESIDUAL_ADD | EW_ADD) 尾融合 epilogue
    bool        fuse_elem_chain          = true;  // 连续单输入逐元素算子链融合为单次 FusedElemChain 核
    bool        fuse_moe_router_topk     = true;  // @optimize(moe) 路由打分链 + TOPK 融合为 FusedMoeRouterTopK
    bool        fuse_norm_adaln          = false; // (RMS_NORM | LAYER_NORM) + ADALN_MODULATE 融合为 FusedNormAdaLN
    bool        fuse_gate_residual       = false; // ADALN_MODULATE(gate) + (EW_ADD | RESIDUAL_ADD) 融合为 FusedGateResidual
    bool        allow_mixed_quant_fusion = false; // 若为 false，仅当参与融合的权重具有相同量化格式时才合并
    uint32_t    fast_quant_mask          = 0u;    // 后端具备专用高速核函数（如 DP4A/TensorCore/MMQ）的量化格式位掩码
    DType       preferred_kv_dtype       = DType::F16;

    // 后端声明的底层算子目录（同一逻辑运算的多种实现）；编译期由实测调优缓存为每个 step 选择最优实现。
    // 为空表示后端不支持编译期选择（完全沿用后端默认启发式）。
    std::vector<KernelVariantDesc> kernel_catalog;

    constexpr bool supports_op(OpType op) const noexcept {
        return (supported_ops_mask & op_bit(op)) != 0;
    }

    constexpr bool has_fast_quant(DType dt) const noexcept {
        return (fast_quant_mask & dtype_bit(dt)) != 0;
    }

    constexpr bool can_fuse_quant(DType a, DType b) const noexcept {
        if (allow_mixed_quant_fusion) return true;
        return a == b;
    }

    void allow_op(OpType op) noexcept {
        supported_ops_mask |= op_bit(op);
    }

    void disallow_op(OpType op) noexcept {
        supported_ops_mask &= ~op_bit(op);
    }
};

enum class FusedStepKind : uint8_t {
    SingleOp,            // 执行 ir.ops[op_begin]
    FusedQKV,            // 共享同一 in0 的 3 路 LINEAR (q, k, v): [op_begin, op_begin + 3)
    FusedParallelLinear, // 通用共享同一 in0 的 N 路 LINEAR (N=2 或 N>=4): [op_begin, op_end)
    FusedGateUpSwiGLU,   // 顺序无关的 LINEAR(gate) + LINEAR(up) + SWIGLU: [op_begin, op_begin + 3)
    FusedGateUpGeGLU,    // 顺序无关的 LINEAR(gate) + LINEAR(up) + GEGLU:  [op_begin, op_begin + 3)
    FusedRopeCache,      // ROPE_NEOX + (CACHE_APPEND | CACHE_RING): [op_begin, op_begin + 2)
    FusedResidualNorm,   // (RESIDUAL_ADD | EW_ADD) + RMS_NORM (含 add_one_weight): [op_begin, op_begin + 2)
    FusedLinearResidual, // LINEAR + (RESIDUAL_ADD | EW_ADD) epilogue: [op_begin, op_begin + 2)
    FusedElemChain,      // 连续单输入逐元素算子链（含 1D 权重广播）寄存器级融合: [op_begin, op_end)
    FusedMoeRouterTopK,  // @optimize(moe) 路由打分链 + TOPK 单核融合: [op_begin, op_end)
    FusedNormAdaLN,      // (RMS_NORM | LAYER_NORM) + ADALN_MODULATE (scale/shift): [op_begin, op_begin + 2)
    FusedGateResidual,   // ADALN_MODULATE (gate) + (EW_ADD | RESIDUAL_ADD): [op_begin, op_begin + 2)
};

struct FusedExecStep {
    FusedStepKind kind         = FusedStepKind::SingleOp;
    int           op_begin     = 0;
    int           op_end       = 0;
    DType         weight_dtype = DType::UNKNOWN; // 编译期解析出的权重存储/量化格式（混合格式记为 UNKNOWN）
    int           gate_op_idx  = -1;             // FusedGateUp* 顺序无关时的 gate LINEAR 索引
    int           up_op_idx    = -1;             // FusedGateUp* 顺序无关时的 up LINEAR 索引
    // 编译期依据实测数据选出的底层算子（按 token 行数 M 分桶）；为空时后端使用默认启发式
    std::vector<KernelChoice> kernel_choices;

    const std::string* kernel_for(int M) const noexcept {
        return kernel_choices.empty() ? nullptr : select_kernel_choice(kernel_choices, M);
    }
};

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

// IR v2：每条 Op 实例在编译期解析并校验后的精确静态形状与运行参数（后端零猜测）
struct OpShapeInfo {
    int              in0_dim      = 0;
    int              in1_dim      = 0;
    int              in2_dim      = 0;
    int              out_dim      = 0;
    std::vector<int> extra_out_dims;
    int              n_head       = 0;
    int              n_head_kv    = 0;
    int              head_dim     = 0;
    int              ring_len     = 0;
    float            rope_base    = 0.0f;
    float            eps          = 0.0f;
    float            softcap      = 0.0f;
    float            scale        = 0.0f;
    DType            weight_dtype = DType::UNKNOWN;
};

struct CompiledIR {
    ModelIR                                          ir;
    std::vector<ResolvedCacheSpec>                   caches;
    std::unordered_map<std::string, size_t>          cache_index;
    std::unordered_map<std::string, int>             slot_feature_dims;
    std::vector<OpShapeInfo>                         op_shapes;                   // 与 ir.ops 1-to-1 对应
    std::unordered_map<std::string, int>             slot_to_phys_buf;            // Liveness 区间着色后的物理显存池 ID
    std::vector<int>                                 phys_buf_dims;               // 每个物理显存池的最大特征维
    size_t                                           total_phys_buf_elems_per_tok = 0;
    size_t                                           total_cache_bytes = 0;

    // 自动优化点：在 Prefill（n_tokens > 1）仅需要最后一个 token 的 logits 时，
    // 从该 op_index 起之后所有算子均逐 token 独立且不再写入任何缓存，可在该位置之前切片到最后一个 token。
    // -1 表示不可提前切片（例如无缓存或最后一个算子之前存在跨 token 依赖）。
    int                                              prefill_last_token_slice_op = -1;
    std::vector<std::string>                         slice_live_slots;

    // 目标感知优化结果：根据后端 TargetCapabilities 生成的融合执行计划
    TargetCapabilities                               target_caps;
    std::vector<FusedExecStep>                       exec_plan;
    std::vector<MoeScheduleSpec>                     moe_schedules;
    ServingScheduleSpec                              serving_schedule;
    ComputeScheduleSpec                              compute_schedule;

    // 编译期合并的额外停止 token ID 列表（来自 ModelConfig `eos_ids` + `.oom` `@config(llm_end_flag, ...)` 单 token 提升）
    std::vector<int32_t>                             eos_ids;

    // 代数折叠与 IR X-Ray 诊断信息
    int                                              raw_ops_before_opt = 0;
    std::vector<std::string>                         folded_custom_blocks;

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

// 目标感知版本：额外执行后端算子支持校验、自动降级与融合执行计划生成
bool compile_ir(const ModelIR&            ir,
                const ModelConfig&        cfg,
                const TensorShapeMap&     weight_shapes,
                const TargetCapabilities& caps,
                CompiledIR&               out_compiled,
                std::string*              out_error = nullptr);

// 导出编译后 IR 的结构化 X-Ray JSON 报告（折叠统计、融合计划、显存池复用与中英双语摘要）
std::string format_compiled_ir_xray_json(const CompiledIR& compiled);

// 生成面向开发者的人类可读 IR 优化摘要（覆盖融合步、Prefill 末 Token 切片、ComputeSchedule / MoeSchedule / ServingSchedule）
std::string explain_ir_optimization(const CompiledIR& compiled);

} // namespace llmoo
