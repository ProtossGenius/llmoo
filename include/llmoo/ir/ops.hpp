#pragma once

#include "llmoo/core/types.hpp"
#include <cstdint>
#include <string>

namespace llmoo {

#define LLMOO_HAS_EXTENDED_OPS 1
#define LLMOO_HAS_OPTIMIZE_OPS 1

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
    X(CASCADE_GQA_ATTENTION) \
    X(TANH)              \
    X(EXP)               \
    X(LOG)               \
    X(SQRT)              \
    X(RSQRT)             \
    X(SQR)               \
    X(ABS)               \
    X(NEG)               \
    X(COS)               \
    X(SIN)               \
    X(CLAMP)             \
    X(SOFTPLUS)          \
    X(ADD_SCALAR)        \
    X(EW_SUB)            \
    X(EW_DIV)            \
    X(EW_MINMAX)         \
    X(REDUCE_MEAN)       \
    X(REDUCE_SUM)        \
    X(REDUCE_MAX)        \
    X(SOFTMAX)           \
    X(MATMUL)            \
    X(CONCAT)            \
    X(REPEAT)            \
    X(WHERE)             \
    X(CONV2D)            \
    X(GROUP_NORM)        \
    X(SPATIAL_2D)        \
    X(TOPK)              \
    X(MOE_DISPATCH)      \
    X(CONV3D)            \
    X(DEPTH_TO_SPACE_3D) \
    X(CONV_TRANSPOSE_1D) \
    X(SNAKE_BETA)        \
    X(APPLY_ROPE)        \
    X(ADALN_MODULATE)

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

static_assert(kOpTypeCount <= 128, "OpType must fit in 128-bit OpMask");

// Backwards-compatible 128-bit operator bitmask (supports legacy `= 0`, `= ~0ULL`, `&= ~(1ULL << ...)`).
struct OpMask {
    uint64_t lo = 0;
    uint64_t hi = 0;

    constexpr OpMask() noexcept = default;
    constexpr OpMask(uint64_t l, uint64_t h) noexcept : lo(l), hi(h) {}
    constexpr OpMask(uint64_t v) noexcept
        : lo(v), hi((v == ~uint64_t{0}) ? ~uint64_t{0} : uint64_t{0}) {}

    constexpr bool any() const noexcept { return (lo | hi) != 0; }
    constexpr explicit operator bool() const noexcept { return any(); }

    constexpr OpMask operator~() const noexcept { return OpMask{~lo, ~hi}; }
    constexpr OpMask operator|(const OpMask& rhs) const noexcept { return OpMask{lo | rhs.lo, hi | rhs.hi}; }
    constexpr OpMask operator&(const OpMask& rhs) const noexcept { return OpMask{lo & rhs.lo, hi & rhs.hi}; }
    constexpr OpMask operator^(const OpMask& rhs) const noexcept { return OpMask{lo ^ rhs.lo, hi ^ rhs.hi}; }

    constexpr OpMask& operator|=(const OpMask& rhs) noexcept { lo |= rhs.lo; hi |= rhs.hi; return *this; }
    constexpr OpMask& operator&=(const OpMask& rhs) noexcept { lo &= rhs.lo; hi &= rhs.hi; return *this; }
    constexpr OpMask& operator^=(const OpMask& rhs) noexcept { lo ^= rhs.lo; hi ^= rhs.hi; return *this; }

    constexpr bool operator==(const OpMask& rhs) const noexcept { return lo == rhs.lo && hi == rhs.hi; }
    constexpr bool operator!=(const OpMask& rhs) const noexcept { return !(*this == rhs); }
    constexpr bool operator==(uint64_t v) const noexcept { return *this == OpMask(v); }
    constexpr bool operator!=(uint64_t v) const noexcept { return !(*this == OpMask(v)); }
};

constexpr OpMask op_bit(OpType op) noexcept {
    const uint8_t idx = static_cast<uint8_t>(op);
    if (idx < 64u)  return OpMask{uint64_t{1} << idx, uint64_t{0}};
    if (idx < 128u) return OpMask{uint64_t{0}, uint64_t{1} << (idx - 64u)};
    return OpMask{};
}

constexpr OpMask all_ops_mask() noexcept {
    return OpMask{~uint64_t{0}, ~uint64_t{0}};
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
        case OpType::MATMUL:
        case OpType::CONV2D:
        case OpType::GROUP_NORM:
        case OpType::SPATIAL_2D:
        case OpType::CONV3D:
        case OpType::DEPTH_TO_SPACE_3D:
        case OpType::CONV_TRANSPOSE_1D:
        case OpType::SNAKE_BETA:
            return {false, false, true,  false, false};
        case OpType::APPLY_ROPE:
        case OpType::ADALN_MODULATE:
            return {false, false, false, false, false};
        case OpType::REDUCE_MEAN:
        case OpType::REDUCE_SUM:
        case OpType::REDUCE_MAX:
        case OpType::CONCAT:
        case OpType::REPEAT:
        case OpType::TOPK:
        case OpType::MOE_DISPATCH:
            return {false, false, false, false, false};
        case OpType::SOFTMAX:
        case OpType::L2_NORM:
            return {false, false, false, false, true};
        case OpType::EW_ADD:
        case OpType::EW_MUL:
        case OpType::EW_MINMAX:
            return {true,  true,  false, false, true};
        case OpType::EW_SUB:
        case OpType::EW_DIV:
        case OpType::WHERE:
            return {false, true,  false, false, true};
        case OpType::RESIDUAL_ADD:
            return {true,  true,  false, false, true};
        case OpType::RELU:
        case OpType::GELU:
        case OpType::SILU:
        case OpType::SIGMOID:
        case OpType::SCALE:
        case OpType::LOGIT_SOFTCAP:
        case OpType::TANH:
        case OpType::EXP:
        case OpType::LOG:
        case OpType::SQRT:
        case OpType::RSQRT:
        case OpType::SQR:
        case OpType::ABS:
        case OpType::NEG:
        case OpType::COS:
        case OpType::SIN:
        case OpType::CLAMP:
        case OpType::SOFTPLUS:
        case OpType::ADD_SCALAR:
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
    float scalar         = 0.0f;   // ADD_SCALAR constant
    float clamp_min      = -1e30f; // CLAMP min
    float clamp_max      = 1e30f;  // CLAMP max
    int   axis           = -1;     // REDUCE_*, SOFTMAX, CONCAT, REPEAT
    bool  keepdim        = true;   // REDUCE_*
    bool  is_min         = false;  // EW_MINMAX: false => maximum, true => minimum
    bool  transpose_b    = false;  // MATMUL: [M,K]@[N,K]^T if true else [M,K]@[K,N]
    int   repeats        = 1;      // REPEAT count (0 with reshape_dim > 0 => pure feature reshape)
    int   reshape_dim    = 0;      // REPEAT/reshape target trailing feature dim
    int   in_h           = 0;      // CONV2D / SPATIAL_2D / 2D RoPE spatial H (0 => auto floor(sqrt(rows/batch)))
    int   in_w           = 0;      // CONV2D / SPATIAL_2D / 2D RoPE spatial W
    int   kernel_h       = 0;      // CONV2D / SPATIAL_2D (0 => kernel_size or weight shape)
    int   kernel_w       = 0;      // CONV2D / SPATIAL_2D (0 => kernel_size or weight shape)
    int   scale_factor   = 2;      // SPATIAL_2D upsample factor
    int   spatial_mode   = 0;      // SPATIAL_2D: 0 = avg_pool2d, 1 = max_pool2d, 2 = upsample2d_nearest
    bool  rope_2d        = false;  // ROPE_NEOX: 2D spatial (H, W) rotary embedding mode
    bool  rope_3d        = false;  // ROPE_NEOX: 3D spatiotemporal axial (T, H, W) rotary embedding mode
    int   in_t           = 0;      // 3D RoPE temporal grid T (0 => auto/1)
    int   rope_dim_t     = 0;      // 3D RoPE temporal rotary dims (0 => auto Wan2.1 partition)
    int   rope_dim_h     = 0;      // 3D RoPE height rotary dims   (0 => auto Wan2.1 partition)
    int   rope_dim_w     = 0;      // 3D RoPE width rotary dims    (0 => auto Wan2.1 partition)
    float rope_scale_t   = 1.0f;   // 3D RoPE temporal fractional coord scale (1.0=integer; LTX=stride_t/fps)
    float rope_scale_h   = 1.0f;   // 3D RoPE height fractional coord scale   (1.0=integer; LTX fractional)
    float rope_scale_w   = 1.0f;   // 3D RoPE width fractional coord scale    (1.0=integer; LTX fractional)
    int   top_k             = 2;     // TOPK: number of selected experts K
    bool  norm_topk         = true;  // TOPK: normalize selected weights to sum to 1
    float routed_scale      = 1.0f;  // TOPK: scaling multiplier on selected weights
    int   n_experts         = 0;     // MOE_DISPATCH: expert count E (0 => infer from weight shape)
    int   moe_block_m       = 64;    // MOE_DISPATCH: tile alignment for bucketed grouped GEMM
    int   moe_act           = 0;     // MOE_DISPATCH: 0 = swiglu, 1 = geglu, 2 = gelu, 3 = relu
    bool  moe_capacity_drop = false;
    bool  moe_grouped_gemm  = false; // MOE_DISPATCH: true when scheduled via MoeScheduleSpec grouped GEMM
    bool  moe_fuse_gate_up  = false; // MOE_DISPATCH: true when scheduled with fuse_gate_up_act
    int   kernel_t          = 0;     // CONV3D temporal kernel size (0 => infer from weight shape)
    int   stride_t          = 1;     // CONV3D temporal stride
    int   stride_h          = 1;     // CONV3D/CONV2D height stride
    int   stride_w          = 1;     // CONV3D/CONV2D width stride
    int   pad_t             = 0;     // CONV3D temporal pad
    int   pad_h             = 0;     // CONV3D/CONV2D height pad
    int   pad_w             = 0;     // CONV3D/CONV2D width pad
    int   pad_mode          = 0;     // CONV3D/CONV2D: 0=zeros, 1=replicate_t, 2=causal_reflect_hw, 3=asym_down2_hw
    int   up_t              = 1;     // DEPTH_TO_SPACE_3D temporal upsample factor
    int   up_h              = 1;     // DEPTH_TO_SPACE_3D height upsample factor
    int   up_w              = 1;     // DEPTH_TO_SPACE_3D width upsample factor
    int   drop_t            = 0;     // DEPTH_TO_SPACE_3D leading frames to drop after temporal upsample
    int   mod_scale_off     = -1;    // ADALN_MODULATE scale (or gate) slot offset
    int   mod_shift_off     = -1;    // ADALN_MODULATE shift slot offset (-2 => gate_scale mode: x * gate)
    bool  gelu_tanh         = false; // GELU: true => tanh approximation (PyTorch approximate="tanh")
    int   cast_dtype        = -1;    // SCALE: -1 = none, 0 = F32, 1 = F16, 2 = BF16
};

struct OpNode {
    OpType                   op;
    int                      layer_idx = -1;
    std::string              in0;
    std::string              in1;
    std::string              in2;
    std::string              out;
    std::string              weight;      // LINEAR/RMS_NORM/EMBEDDING 权重名；CACHE_* 对应 cached_var 名；复合算子对应模块前缀
    std::string              bias;
    std::string              out2;        // 兼容旧多输出算子第二输出槽位
    std::vector<std::string> cache_refs;  // 复合有状态算子绑定的 cached_var 名称列表（由 compile_ir 自动解析尺寸）
    std::vector<std::string> extra_outs;  // IR v2 显式多输出槽位列表（如 SLICE_QKV -> {k, v}）
    OpAttr                   attr;        // IR v2 强类型算子属性
    std::string              aux_weight;  // 辅助权重名（如 SNAKE_BETA upsample.filter）
    std::string              aux_weight2; // 第二辅助权重名（如 SNAKE_BETA downsample.lowpass.filter）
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
