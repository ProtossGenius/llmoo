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
    X(SIGMOID)           \
    X(EW_MUL)            \
    X(EW_ADD)            \
    X(SCALE)             \
    X(SLICE)             \
    X(CONV1D)            \
    X(CROSS_ATTENTION)   \
    X(MEAN_POOL)         \
    X(L2_NORM)           \
    X(TRANSPOSE)         \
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

// 声明式算子代数与数据流特性表（驱动规范化、DAG 提升、Prefill 切片与 Liveness 原地合并）
struct OpTraits {
    bool is_commutative    = false; // in0 与 in1 可交换（如 EW_ADD / EW_MUL）
    bool is_elementwise    = false; // 逐元素无跨通道依赖
    bool is_cross_token    = false; // 跨 token 依赖或写持久状态（阻断 Prefill 末 token 切片）
    bool is_stateful_cache = false; // 读写持久化缓存状态
    bool supports_inplace  = false; // 输出缓冲可安全与死亡输入 in0 原地合并
};

constexpr OpTraits op_traits(OpType op) noexcept {
    switch (op) {
        case OpType::EMBEDDING:
            return {false, false, true,  false, false};
        case OpType::CACHE_APPEND:
        case OpType::CACHE_RING:
        case OpType::CACHE_SET:
            return {false, false, true,  true,  false};
        case OpType::PLE_LAYER:
        case OpType::GATED_DELTANET:
        case OpType::QSA_ATTENTION:
            return {false, false, true,  true,  false};
        case OpType::BIDIR_ATTENTION:
        case OpType::SPATIAL_MERGE:
        case OpType::CONV1D:
        case OpType::CROSS_ATTENTION:
        case OpType::MEAN_POOL:
        case OpType::TRANSPOSE:
            return {false, false, true,  false, false};
        case OpType::L2_NORM:
            return {false, false, false, false, true};
        case OpType::EW_ADD:
        case OpType::EW_MUL:
            return {true,  true,  false, false, true};
        case OpType::RESIDUAL_ADD:
            return {true,  true,  false, false, true};
        case OpType::RELU:
        case OpType::GELU:
        case OpType::SILU:
        case OpType::SIGMOID:
        case OpType::SCALE:
        case OpType::LOGIT_SOFTCAP:
            return {false, true,  false, false, true};
        case OpType::SWIGLU:
        case OpType::GEGLU:
            return {false, true,  false, false, false};
        default:
            return {false, false, false, false, false};
    }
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

// 强类型算子属性（消除后端硬编码与运行期维度猜测）
struct OpAttr {
    float rope_base      = 0.0f;  // 0 => 继承 cfg.rope_base（如 Gemma 4 SWA=10000.0, Global=1000000.0）
    float rope_rotary    = 1.0f;  // partial rotary factor
    float eps            = 0.0f;  // 0 => 继承 cfg.rms_eps
    float softcap        = 0.0f;  // Logit softcapping（如 Gemma 4 = 30.0）
    float scale          = 0.0f;  // 显式缩放因子（SCALE 或自定义注意力缩放）
    int   n_head         = 0;     // 显式 Query 头数（0 => cfg.n_head）
    int   n_head_kv      = 0;     // 显式 KV 头数（0 => cfg.n_head_kv）
    int   head_dim       = 0;     // 显式每层 head_dim（0 => 编译期自动推导）
    int   ring_len       = 0;     // CACHE_RING 显式滑窗长度（0 => cache.length）
    int   slice_offset   = 0;     // SLICE 特征维偏移
    int   slice_len      = 0;     // SLICE 特征维长度
    int   shared_layer   = -1;    // 跨层 KV 共享源层号（>=0 表示复用源层 cache）
    bool  add_one_weight   = false; // Gemma 系列 RMSNorm (1 + weight) 语义
    bool  rope_interleaved = false; // Llama/Mistral 传统相邻对 (2i, 2i+1) RoPE 布局
    int   kernel_size    = 0;     // CONV1D 卷积核宽（0 => 由权重 shape 自动推导）
    int   stride         = 1;     // CONV1D 步长
    int   padding        = 0;     // CONV1D 对称填充
    int   dilation       = 1;     // CONV1D 空洞率
    int   groups         = 1;     // CONV1D 分组数
    int   axis0          = -2;    // TRANSPOSE 第一交换轴
    int   axis1          = -1;    // TRANSPOSE 第二交换轴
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
    std::string              out2;       // 兼容旧多输出算子第二输出槽位
    std::vector<std::string> cache_refs; // 复合有状态算子绑定的 cached_var 名称列表（由 compile_ir 自动解析尺寸）
    std::vector<std::string> extra_outs; // IR v2 显式多输出槽位列表（如 SLICE_QKV -> {k, v}）
    OpAttr                   attr;       // IR v2 强类型算子属性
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
