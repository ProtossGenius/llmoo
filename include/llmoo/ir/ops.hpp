#pragma once

#include "llmoo/core/types.hpp"
#include <cstdint>
#include <string>

namespace llmoo {

// ============================================================================
// 算子统一清单（X-Macro：所有后端必须实现每个 op_*，编译期强制完备性）
// ============================================================================
#define LLMOO_OP_LIST(X) \
    X(EMBEDDING)         \
    X(RMS_NORM)          \
    X(LINEAR)            \
    X(ROPE_NEOX)         \
    X(CACHE_APPEND)      \
    X(CACHE_RING)        \
    X(CACHE_SET)         \
    X(GQA_ATTENTION)     \
    X(BIDIR_ATTENTION)   \
    X(SWIGLU)            \
    X(GEGLU)             \
    X(LAYER_NORM)        \
    X(SLICE_QKV)         \
    X(SPATIAL_MERGE)     \
    X(LOGIT_SOFTCAP)     \
    X(RELU)              \
    X(GELU)              \
    X(SILU)              \
    X(RESIDUAL_ADD)      \
    X(HC_EXPAND)         \
    X(HC_PRE_MIX)        \
    X(HC_INJECT)         \
    X(PLE_LAYER)         \
    X(GATED_DELTANET)    \
    X(QSA_ATTENTION)     \
    X(SPARSE_MOE)        \
    X(CASCADE_GQA_ATTENTION)

enum class OpType : uint8_t {
#define LLMOO_ENUM_ITEM(NAME) NAME,
    LLMOO_OP_LIST(LLMOO_ENUM_ITEM)
#undef LLMOO_ENUM_ITEM
};

constexpr size_t kOpTypeCount = 0
#define LLMOO_OP_COUNT(NAME) + 1
    LLMOO_OP_LIST(LLMOO_OP_COUNT)
#undef LLMOO_OP_COUNT
    ;

constexpr uint64_t op_bit(OpType op) noexcept {
    return uint64_t{1} << static_cast<uint8_t>(op);
}

constexpr uint64_t all_ops_mask() noexcept {
    return (kOpTypeCount >= 64) ? ~uint64_t{0} : ((uint64_t{1} << kOpTypeCount) - 1);
}

constexpr const char* op_type_name(OpType op) noexcept {
    switch (op) {
#define LLMOO_OP_NAME_CASE(NAME) case OpType::NAME: return #NAME;
        LLMOO_OP_LIST(LLMOO_OP_NAME_CASE)
#undef LLMOO_OP_NAME_CASE
    }
    return "UNKNOWN";
}

enum class CacheMode : uint8_t {
    Append, // 按时间步追加（默认，如 Transformer KV Cache）
    Ring,   // 定长环形滑窗覆盖（如 SWA / Conv1D 历史缓冲）
    Set,    // 覆写最新状态（如 RNN / SSM / RWKV 单步递推状态）
};

constexpr const char* cache_mode_name(CacheMode mode) noexcept {
    switch (mode) {
        case CacheMode::Append: return "Append";
        case CacheMode::Ring:   return "Ring";
        case CacheMode::Set:    return "Set";
    }
    return "UNKNOWN";
}

// 构图期声明的通用缓存变量（不限于 KV，长度 0 表示自动绑定 cfg.n_ctx）
struct CachedVarDecl {
    std::string name;
    int         max_len = 0; // 0 => 由 IR 编译阶段解析为 cfg.n_ctx
    DType       dtype   = DType::F16;
};

struct OpNode {
    OpType                   op;
    int                      layer_idx = -1;
    std::string              in0;
    std::string              in1;
    std::string              in2;
    std::string              out;
    std::string              weight;     // LINEAR/RMS_NORM/EMBEDDING 权重名；CACHE_* 对应 cached_var 名；复合算子对应模块前缀
    std::string              bias;
    std::string              out2;       // 多输出算子第二输出槽位（如 HC_PRE_MIX 的 injection_weights）
    std::vector<std::string> cache_refs; // 复合有状态算子绑定的 cached_var 名称列表（由 compile_ir 自动解析尺寸）
};

template <typename Handler, typename ExecCtx>
inline void dispatch_op(Handler& handler, const OpNode& node, ExecCtx& ctx) {
    switch (node.op) {
#define LLMOO_DISPATCH_CASE(NAME)      \
    case OpType::NAME:                 \
        handler.op_##NAME(node, ctx);  \
        break;
        LLMOO_OP_LIST(LLMOO_DISPATCH_CASE)
#undef LLMOO_DISPATCH_CASE
    }
}

} // namespace llmoo
