#pragma once

#include "llmoo/ir/ops.hpp"
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llmoo {

#define LLMOO_HAS_SERVING_SCHEDULE 1
#define LLMOO_HAS_COMPUTE_SCHEDULE 1

struct MoeScheduleSpec {
    std::string target_fn;
    std::string strategy         = "dropless_grouped_gemm";
    int         block_m          = 64;
    bool        fuse_router_topk = true;
    bool        fuse_gate_up_act = true;
    std::string combine_epilogue = "weighted_reduce";
};

enum class VirtualCacheKind : uint8_t {
    Direct      = 0,
    PagedAppend = 1,
    PagedRing   = 2,
    SlotState   = 3,
};

constexpr const char* virtual_cache_kind_name(VirtualCacheKind kind) noexcept {
    switch (kind) {
        case VirtualCacheKind::Direct:      return "Direct";
        case VirtualCacheKind::PagedAppend: return "PagedAppend";
        case VirtualCacheKind::PagedRing:   return "PagedRing";
        case VirtualCacheKind::SlotState:   return "SlotState";
    }
    return "UNKNOWN";
}

struct CacheVirtualSpec {
    std::string      cache_name;
    VirtualCacheKind kind                = VirtualCacheKind::Direct;
    int              page_size           = 16;
    int              window              = 0;
    int              max_concurrent_seqs = 256;
};

struct ServingScheduleSpec {
    bool                          enabled            = false;
    bool                          ragged_batch       = false;
    int                           max_total_tokens   = 8192;
    bool                          explicit_pos_ids   = true;
    std::string                   prefill_kernel     = "ragged_flash_varlen";
    std::string                   decode_kernel      = "paged_split_kv";
    bool                          radix_prefix_cache = true;
    std::vector<CacheVirtualSpec> cache_specs;
};

struct ComputeScheduleSpec {
    bool                 enabled                 = false;
    std::optional<DType> kv_precision;                 // F16 | BF16 | F32 override for Append/Ring KV caches
    std::optional<bool>  prefill_last_token_only;      // controls prefill_last_token_slice_op during L > 1 prefill
    std::optional<bool>  fuse_projections;             // toggles fuse_qkv, fuse_parallel_linear, fuse_gate_up_swiglu, fuse_gate_up_geglu
    std::optional<bool>  fuse_epilogues;               // toggles fuse_residual_norm, fuse_rope_cache, fuse_linear_residual, fuse_elem_chain
    std::optional<bool>  flash_attention;              // records flash attention preference
    int                  attn_block_k            = 64; // KV tile block size for flash attention
    int                  ffn_chunk_tokens        = 0;  // >0: chunk large DiT FFN matmuls along token axis to cap peak activation RAM
    int                  periodic_eval_layers    = 0;  // >0: lazily flush / materialize every N transformer layers (MLX)
    bool                 keep_fp32_weights       = false; // true: keep F32 weights & FP32 input slots in IEEE-754 F32 (disables TF32/BF16 downcast)
    std::vector<std::string> cache_inputs;             // loop-invariant conditioning input slots eligible for pure subgraph memoization across steps
};

struct ModelIR {
    std::string                             arch_name;
    int                                     input_feature_dim  = 0;
    int                                     output_feature_dim = 0;
    std::unordered_map<std::string, int>    input_slot_dims;
    std::unordered_map<std::string, DType>  input_slot_dtypes;
    std::vector<std::string>                input_param_names;
    std::vector<std::string>                output_slots;
    std::vector<CachedVarDecl>              cached_vars;
    std::vector<OpNode>                     ops;
    std::vector<MoeScheduleSpec>            moe_schedules;
    ServingScheduleSpec                     serving_schedule;
    ComputeScheduleSpec                     compute_schedule;
    std::vector<std::string>                llm_end_flags;
    std::string                             encoder_plugin;
    std::string                             decoder_plugin;
};

struct GraphBuilder;

struct Slot {
    GraphBuilder* graph = nullptr;
    std::string   name;
};

struct CachedVar {
    GraphBuilder* graph = nullptr;
    std::string   name;
};

// ============================================================================
// 算子描述符（配合 >> 流式构图 DSL）
// ============================================================================
struct EmbeddingDesc    { std::string weight; };
struct RmsNormDesc      { std::string weight; OpAttr attr{}; };
struct LinearDesc       { std::string weight; std::string bias; };
struct RopeNeoxDesc     { OpAttr attr{}; std::string rope_freqs_w; };
struct CacheAppendDesc  { std::string cache_name; };
struct CacheRingDesc    { std::string cache_name; int ring_len = 0; };
struct CacheSetDesc     { std::string cache_name; };
struct GqaAttnDesc      { std::string k_slot; std::string v_slot; OpAttr attr{}; };
struct SwiGLUDesc       { std::string gate_slot; };
struct ReluDesc         {};
struct GeluDesc         { bool tanh_approx = false; };
struct SiluDesc         {};
struct SigmoidDesc      {};
struct ResidualDesc     { std::string target_slot; };
struct HcExpandDesc     {};
struct HcPreMixDesc     { std::string prefix; std::string inject_out_slot; };
struct HcInjectDesc     { std::string target_slot; std::string inject_weight_slot; };
struct PleLayerDesc     { std::string prefix; std::string tokens_slot; std::string tok_cache; std::string conv_cache; };
struct GatedDeltaDesc   { std::string prefix; std::string conv_cache; std::string state_cache; };
struct QsaAttnDesc      { std::string prefix; std::string k_cache; std::string v_cache; std::string idx_k_cache; };
struct SparseMoeDesc    { std::string prefix; };
struct CascadeGqaDesc   { std::string prefix_k_cache; std::string prefix_v_cache; std::string suffix_k_slot; std::string suffix_v_slot; };
struct GegluDesc        { std::string gate_slot; };
struct LayerNormDesc    { std::string weight; std::string bias; OpAttr attr{}; };
struct SliceQkvDesc     { std::string k_slot; std::string v_slot; OpAttr attr{}; };
struct SpatialMergeDesc {};
struct BidirAttnDesc    { std::string k_slot; std::string v_slot; OpAttr attr{}; };
struct LogitSoftcapDesc { float softcap = 0.0f; };
struct EwAddDesc        { std::string other_slot; std::string weight; };
struct EwMulDesc        { std::string other_slot; std::string weight; };
struct EwSubDesc        { std::string other_slot; std::string weight; };
struct EwDivDesc        { std::string other_slot; std::string weight; };
struct EwMinMaxDesc     { std::string other_slot; std::string weight; bool is_min = false; };
struct ScaleDesc        { float factor = 1.0f; std::string weight_scalar; };
struct SliceFeatDesc    { int offset = 0; int len = 0; int axis = -1; std::string range_slot; };
struct Conv1dDesc       { std::string weight; std::string bias; OpAttr attr{}; };
struct CrossAttnDesc    { std::string k_slot; std::string v_slot; OpAttr attr{}; };
struct MeanPoolDesc     {};
struct L2NormDesc       { float eps = 1e-6f; };
struct TransposeDesc    { int axis0 = -2; int axis1 = -1; };
struct TanhDesc         {};
struct ExpDesc          {};
struct LogDesc          {};
struct SqrtDesc         {};
struct RsqrtDesc        {};
struct SqrDesc          {};
struct AbsDesc          {};
struct NegDesc          {};
struct CosDesc          {};
struct SinDesc          {};
struct ClampDesc        { float min_val = -1e30f; float max_val = 1e30f; };
struct SoftplusDesc     {};
struct AddScalarDesc    { float scalar = 0.0f; };
struct ReduceMeanDesc   { int axis = -1; bool keepdim = true; };
struct ReduceSumDesc    { int axis = -1; bool keepdim = true; };
struct ReduceMaxDesc    { int axis = -1; bool keepdim = true; };
struct SoftmaxDesc      { int axis = -1; };
struct MatmulDesc       { std::string other_slot; bool transpose_b = false; };
struct ConcatDesc       { std::string other_slot; int axis = -1; std::string third_slot; };
struct RepeatDesc       { int repeats = 1; int axis = -1; int reshape_dim = 0; };
struct WhereDesc        { std::string true_slot; std::string false_slot; float scalar_fallback = 0.0f; };
struct Conv2dDesc       { std::string weight; std::string bias; OpAttr attr{}; };
struct GroupNormDesc    { std::string weight; std::string bias; OpAttr attr{}; };
struct Spatial2dDesc    { OpAttr attr{}; };
struct TopkDesc         { std::string idx_out_slot; OpAttr attr{}; };
struct MoeDispatchDesc  {
    std::string probs_slot;
    std::string idx_slot;
    std::string weight;
    std::string up_weight;
    std::string down_weight;
    OpAttr      attr{};
};
struct Conv3dDesc          { std::string weight; std::string bias; OpAttr attr{}; };
struct DepthToSpace3dDesc  { OpAttr attr{}; };
struct ConvTranspose1dDesc { std::string weight; std::string bias; OpAttr attr{}; };
struct SnakeBetaDesc       { std::string alpha_w; std::string beta_w; std::string up_filt; std::string down_filt; OpAttr attr{}; };
struct ApplyRopeDesc       { std::string cos_slot; std::string sin_slot; OpAttr attr{}; };
struct AdaLnModulateDesc   { std::string mod_slot; std::string idx_slot; std::string table_w; OpAttr attr{}; };

inline EmbeddingDesc    embedding(std::string w) { return {std::move(w)}; }
inline RmsNormDesc      rmsnorm(std::string w, OpAttr attr = {}) { return {std::move(w), attr}; }
inline LinearDesc       linear(std::string w, std::string b = "") { return {std::move(w), std::move(b)}; }
inline RopeNeoxDesc     rope_neox(OpAttr attr = {}, std::string rope_freqs_w = "") { return {attr, std::move(rope_freqs_w)}; }
inline CacheAppendDesc  cache_append(const CachedVar& c) { return {c.name}; }
inline CacheRingDesc    cache_ring(const CachedVar& c, int ring_len = 0) { return {c.name, ring_len}; }
inline CacheSetDesc     cache_set(const CachedVar& c) { return {c.name}; }
inline GqaAttnDesc      gqa_attention(const Slot& k, const Slot& v, OpAttr attr = {}) { return {k.name, v.name, attr}; }
inline SwiGLUDesc       swiglu(const Slot& gate) { return {gate.name}; }
inline ReluDesc         relu() { return {}; }
inline GeluDesc         gelu(bool tanh_approx = false) { return {tanh_approx}; }
inline SiluDesc         silu() { return {}; }
inline SigmoidDesc      sigmoid() { return {}; }
inline ResidualDesc     residual_add(const Slot& target) { return {target.name}; }
inline HcExpandDesc     hc_expand() { return {}; }
inline HcPreMixDesc     hc_pre_mix(std::string prefix, const Slot& inject_out) {
    return {std::move(prefix), inject_out.name};
}
inline HcPreMixDesc     hc_final_mix(std::string prefix) {
    return {std::move(prefix), ""};
}
inline HcInjectDesc     hc_inject(const Slot& target, const Slot& inject_w) {
    return {target.name, inject_w.name};
}
inline PleLayerDesc     ple_layer(std::string prefix,
                                  const Slot& tokens,
                                  const CachedVar& tok_hist,
                                  const CachedVar& conv_state) {
    return {std::move(prefix), tokens.name, tok_hist.name, conv_state.name};
}
inline GatedDeltaDesc   gated_deltanet(std::string prefix,
                                       const CachedVar& conv_state,
                                       const CachedVar& ssm_state) {
    return {std::move(prefix), conv_state.name, ssm_state.name};
}
inline QsaAttnDesc      qsa_attention(std::string prefix,
                                      const CachedVar& k_cache,
                                      const CachedVar& v_cache,
                                      const CachedVar& idx_k_cache) {
    return {std::move(prefix), k_cache.name, v_cache.name, idx_k_cache.name};
}
inline SparseMoeDesc    sparse_moe(std::string prefix) { return {std::move(prefix)}; }
inline CascadeGqaDesc   cascade_gqa_attention(const CachedVar& prefix_k_cache,
                                              const CachedVar& prefix_v_cache,
                                              const Slot&      suffix_k,
                                              const Slot&      suffix_v) {
    return {prefix_k_cache.name, prefix_v_cache.name, suffix_k.name, suffix_v.name};
}
inline GegluDesc        geglu(const Slot& gate) { return {gate.name}; }
inline LayerNormDesc    layernorm(std::string w, std::string b = "", OpAttr attr = {}) { return {std::move(w), std::move(b), attr}; }
inline SliceQkvDesc     slice_qkv(const Slot& k_out, const Slot& v_out, OpAttr attr = {}) { return {k_out.name, v_out.name, attr}; }
inline SpatialMergeDesc spatial_merge() { return {}; }
inline BidirAttnDesc    bidir_attention(const Slot& k, const Slot& v, OpAttr attr = {}) { return {k.name, v.name, attr}; }
inline LogitSoftcapDesc logit_softcap(float cap = 0.0f) { return {cap}; }
inline EwAddDesc        ew_add(const Slot& other) { return {other.name, ""}; }
inline EwAddDesc        ew_add_weight(std::string weight) { return {"", std::move(weight)}; }
inline EwMulDesc        ew_mul(const Slot& other) { return {other.name, ""}; }
inline EwMulDesc        ew_mul_weight(std::string weight) { return {"", std::move(weight)}; }
inline EwSubDesc        ew_sub(const Slot& other) { return {other.name, ""}; }
inline EwSubDesc        ew_sub_weight(std::string weight) { return {"", std::move(weight)}; }
inline EwDivDesc        ew_div(const Slot& other) { return {other.name, ""}; }
inline EwDivDesc        ew_div_weight(std::string weight) { return {"", std::move(weight)}; }
inline EwMinMaxDesc     ew_minmax(const Slot& other, bool is_min = false) { return {other.name, "", is_min}; }
inline EwMinMaxDesc     ew_minmax_weight(std::string weight, bool is_min = false) { return {"", std::move(weight), is_min}; }
inline EwMinMaxDesc     ew_max(const Slot& other) { return {other.name, "", false}; }
inline EwMinMaxDesc     ew_min(const Slot& other) { return {other.name, "", true}; }
inline ScaleDesc        scale(float factor) { return {factor, ""}; }
inline ScaleDesc        scale_weight(std::string weight_scalar) { return {1.0f, std::move(weight_scalar)}; }
inline SliceFeatDesc    slice_feat(int offset, int len) { return {offset, len, -1, ""}; }
inline SliceFeatDesc    slice_rows(int offset, int len = 0) { return {offset, len, 0, ""}; }
inline SliceFeatDesc    slice_rows_dyn(const Slot& range_slot) { return {0, 0, 0, range_slot.name}; }
inline Conv1dDesc       conv1d(std::string w, std::string b = "", OpAttr attr = {}) { return {std::move(w), std::move(b), attr}; }
inline CrossAttnDesc    cross_attention(const Slot& k, const Slot& v, OpAttr attr = {}) { return {k.name, v.name, attr}; }
inline MeanPoolDesc     mean_pool() { return {}; }
inline L2NormDesc       l2_norm(float eps = 1e-6f) { return {eps}; }
inline TransposeDesc    transpose(int axis0 = -2, int axis1 = -1) { return {axis0, axis1}; }
inline TanhDesc         tanh() { return {}; }
inline ExpDesc          exp() { return {}; }
inline LogDesc          log() { return {}; }
inline SqrtDesc         sqrt() { return {}; }
inline RsqrtDesc        rsqrt() { return {}; }
inline SqrDesc          sqr() { return {}; }
inline AbsDesc          abs() { return {}; }
inline NegDesc          neg() { return {}; }
inline CosDesc          cos() { return {}; }
inline SinDesc          sin() { return {}; }
inline ClampDesc        clamp(float min_val, float max_val) { return {min_val, max_val}; }
inline SoftplusDesc     softplus() { return {}; }
inline AddScalarDesc    add_scalar(float val) { return {val}; }
inline ReduceMeanDesc   reduce_mean(int axis = -1, bool keepdim = true) { return {axis, keepdim}; }
inline ReduceSumDesc    reduce_sum(int axis = -1, bool keepdim = true) { return {axis, keepdim}; }
inline ReduceMaxDesc    reduce_max(int axis = -1, bool keepdim = true) { return {axis, keepdim}; }
inline SoftmaxDesc      softmax(int axis = -1) { return {axis}; }
inline MatmulDesc       matmul(const Slot& other, bool transpose_b = false) { return {other.name, transpose_b}; }
inline ConcatDesc       concat(const Slot& other, int axis = -1) { return {other.name, axis, ""}; }
inline ConcatDesc       concat(const Slot& b, const Slot& c, int axis = -1) { return {b.name, axis, c.name}; }
inline RepeatDesc       repeat(int repeats, int axis = -1, int reshape_dim = 0) { return {repeats, axis, reshape_dim}; }
inline RepeatDesc       reshape(int reshape_dim) { return {0, -1, reshape_dim}; }
inline WhereDesc        where(const Slot& t_slot, const Slot& f_slot) { return {t_slot.name, f_slot.name, 0.0f}; }
inline WhereDesc        where_scalar(const Slot& t_slot, float false_val) { return {t_slot.name, "", false_val}; }
inline Conv2dDesc       conv2d(std::string w, std::string b = "", OpAttr attr = {}) { return {std::move(w), std::move(b), attr}; }
inline GroupNormDesc    group_norm(std::string w = "", std::string b = "", int groups = 32, float eps = 1e-5f, OpAttr attr = {}) {
    attr.groups = groups;
    attr.eps    = eps;
    return {std::move(w), std::move(b), attr};
}
inline Spatial2dDesc    spatial_2d(OpAttr attr = {}) { return {attr}; }
inline Spatial2dDesc    avg_pool2d(int kh = 2, int kw = 2, int stride = 2, int padding = 0, int in_h = 0, int in_w = 0) {
    OpAttr a{};
    a.spatial_mode = 0; a.kernel_h = kh; a.kernel_w = kw; a.stride = stride; a.padding = padding; a.in_h = in_h; a.in_w = in_w;
    return {a};
}
inline Spatial2dDesc    max_pool2d(int kh = 2, int kw = 2, int stride = 2, int padding = 0, int in_h = 0, int in_w = 0) {
    OpAttr a{};
    a.spatial_mode = 1; a.kernel_h = kh; a.kernel_w = kw; a.stride = stride; a.padding = padding; a.in_h = in_h; a.in_w = in_w;
    return {a};
}
inline Spatial2dDesc    upsample2d(int scale_factor = 2, int in_h = 0, int in_w = 0) {
    OpAttr a{};
    a.spatial_mode = 2; a.scale_factor = scale_factor; a.in_h = in_h; a.in_w = in_w;
    return {a};
}
inline TopkDesc         topk(const Slot& idx_out, int k = 2, bool normalize = true, float routed_scale = 1.0f) {
    OpAttr a{};
    a.top_k        = k;
    a.norm_topk    = normalize;
    a.routed_scale = routed_scale;
    return {idx_out.name, a};
}
inline MoeDispatchDesc  moe_dispatch_packed(const Slot& probs,
                                            const Slot& idx,
                                            std::string gate_w,
                                            std::string up_w,
                                            std::string down_w,
                                            int         moe_act   = 0,
                                            int         n_experts = 0,
                                            int         block_m   = 64) {
    OpAttr a{};
    a.moe_act     = moe_act;
    a.n_experts   = n_experts;
    a.moe_block_m = block_m;
    return {probs.name, idx.name, std::move(gate_w), std::move(up_w), std::move(down_w), a};
}
inline MoeDispatchDesc  moe_dispatch_prefix(const Slot& probs,
                                            const Slot& idx,
                                            std::string prefix,
                                            int         moe_act   = 0,
                                            int         n_experts = 0,
                                            int         block_m   = 64) {
    OpAttr a{};
    a.moe_act     = moe_act;
    a.n_experts   = n_experts;
    a.moe_block_m = block_m;
    return {probs.name, idx.name, std::move(prefix), "", "", a};
}
inline Conv3dDesc conv3d(std::string w, std::string b = "", OpAttr attr = {}) {
    return {std::move(w), std::move(b), attr};
}
inline DepthToSpace3dDesc depth_to_space_3d(int up_t = 1, int up_h = 1, int up_w = 1, int drop_t = 0, int mode = 0) {
    OpAttr a{};
    a.up_t = up_t; a.up_h = up_h; a.up_w = up_w; a.drop_t = drop_t; a.spatial_mode = mode;
    return {a};
}
inline ConvTranspose1dDesc conv_transpose1d(std::string w, std::string b = "", OpAttr attr = {}) {
    return {std::move(w), std::move(b), attr};
}
inline SnakeBetaDesc snake_beta(std::string alpha_w, std::string beta_w,
                                std::string up_filt = "", std::string down_filt = "", OpAttr attr = {}) {
    return {std::move(alpha_w), std::move(beta_w), std::move(up_filt), std::move(down_filt), attr};
}
inline ApplyRopeDesc apply_rope(const Slot& cos_s, const Slot& sin_s, OpAttr attr = {}) {
    return {cos_s.name, sin_s.name, attr};
}
inline AdaLnModulateDesc adaln_modulate(const Slot& mod_s, std::string table_w = "",
                                        int scale_off = 0, int shift_off = 1, const std::string& idx_slot = "") {
    OpAttr a{};
    a.mod_scale_off = scale_off;
    a.mod_shift_off = shift_off;
    return {mod_s.name, idx_slot, std::move(table_w), a};
}
inline AdaLnModulateDesc gate_scale(const Slot& mod_s, std::string table_w = "",
                                    int gate_off = 0, const std::string& idx_slot = "") {
    OpAttr a{};
    a.mod_scale_off = gate_off;
    a.mod_shift_off = -2;
    return {mod_s.name, idx_slot, std::move(table_w), a};
}

// ============================================================================
// GraphBuilder：声明式构图器
// ============================================================================
struct GraphBuilder {
    ModelIR ir;
    int     current_layer = -1;
    int     tmp_counter   = 0;

    Slot tokens{this, "tokens"};
    Slot inputs{this, "inputs"};
    Slot logits{this, "logits"};

    explicit GraphBuilder(std::string arch) {
        ir.arch_name = std::move(arch);
    }

    Slot var(std::string name) {
        return Slot{this, std::move(name)};
    }

    Slot temp_var() {
        return Slot{this, "__tmp_" + std::to_string(tmp_counter++)};
    }

    // 声明通用持久化缓存变量：
    // - max_len == 0（默认）：由 IR 编译阶段自动解析为 cfg.n_ctx
    // - max_len > 0：显式固定缓存长度（如滑窗长度 4、递推状态长度 1 等）
    CachedVar cached_var(std::string name, int max_len = 0, DType dtype = DType::F16) {
        ir.cached_vars.push_back(CachedVarDecl{name, max_len, dtype});
        return CachedVar{this, std::move(name)};
    }

    void emit(OpNode node) {
        node.layer_idx = current_layer;
        ir.ops.push_back(std::move(node));
    }

    void for_each_layer(int n_layers, const std::function<void(int)>& fn) {
        for (int i = 0; i < n_layers; ++i) {
            current_layer = i;
            fn(i);
        }
        current_layer = -1;
    }

    void add_moe_schedule(MoeScheduleSpec spec) {
        ir.moe_schedules.push_back(std::move(spec));
    }

    void set_serving_schedule(ServingScheduleSpec spec) {
        ir.serving_schedule = std::move(spec);
    }

    void set_compute_schedule(ComputeScheduleSpec spec) {
        ir.compute_schedule = std::move(spec);
    }

    void set_llm_end_flags(std::vector<std::string> flags) {
        ir.llm_end_flags = std::move(flags);
    }

    ModelIR build() const { return ir; }

    static std::string layer_name(int idx, const char* suffix) {
        return "blk." + std::to_string(idx) + "." + suffix;
    }
};

// ============================================================================
// >> 链式流式构图运算符
// ============================================================================
template <typename Desc>
struct [[nodiscard]] PendingOp {
    Slot in;
    Desc desc;

    // 隐式物化为唯一不可变 SSA Slot：支持 `Slot h = x >> rmsnorm(...) >> linear(...);`
    operator Slot() const;
};

template <typename Desc,
          typename = std::enable_if_t<
              !std::is_same_v<std::decay_t<Desc>, Slot> &&
              !std::is_same_v<std::decay_t<Desc>, ResidualDesc> &&
              !std::is_same_v<std::decay_t<Desc>, HcInjectDesc>>>
inline PendingOp<std::decay_t<Desc>> operator>>(const Slot& in, Desc&& desc) {
    return PendingOp<std::decay_t<Desc>>{in, std::forward<Desc>(desc)};
}

inline Slot operator>>(const PendingOp<EmbeddingDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::EMBEDDING, -1, p.in.name, "", "", out.name, p.desc.weight, "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<GegluDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::GEGLU, -1, p.desc.gate_slot, p.in.name, "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<LayerNormDesc>& p, const Slot& out) {
    OpNode n{OpType::LAYER_NORM, -1, p.in.name, "", "", out.name, p.desc.weight, p.desc.bias, "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<SliceQkvDesc>& p, const Slot& q_out) {
    OpNode n{OpType::SLICE_QKV, -1, p.in.name, "", "", q_out.name, "", "", "", {}};
    n.extra_outs = {p.desc.k_slot, p.desc.v_slot};
    n.attr       = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return q_out;
}

inline Slot operator>>(const PendingOp<SpatialMergeDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SPATIAL_MERGE, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<BidirAttnDesc>& p, const Slot& out) {
    OpNode n{OpType::BIDIR_ATTENTION, -1, p.in.name, p.desc.k_slot, p.desc.v_slot, out.name, "", "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<LogitSoftcapDesc>& p, const Slot& out) {
    OpNode n{OpType::LOGIT_SOFTCAP, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.softcap = p.desc.softcap;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<EwAddDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::EW_ADD, -1, p.in.name, p.desc.other_slot, "", out.name, p.desc.weight, "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<EwMulDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::EW_MUL, -1, p.in.name, p.desc.other_slot, "", out.name, p.desc.weight, "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<EwSubDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::EW_SUB, -1, p.in.name, p.desc.other_slot, "", out.name, p.desc.weight, "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<EwDivDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::EW_DIV, -1, p.in.name, p.desc.other_slot, "", out.name, p.desc.weight, "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<EwMinMaxDesc>& p, const Slot& out) {
    OpNode n{OpType::EW_MINMAX, -1, p.in.name, p.desc.other_slot, "", out.name, p.desc.weight, "", "", {}};
    n.attr.is_min = p.desc.is_min;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<TanhDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::TANH, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<ExpDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::EXP, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<LogDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::LOG, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<SqrtDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SQRT, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<RsqrtDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::RSQRT, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<SqrDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SQR, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<AbsDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::ABS, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<NegDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::NEG, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<CosDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::COS, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<SinDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SIN, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<ClampDesc>& p, const Slot& out) {
    OpNode n{OpType::CLAMP, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.clamp_min = p.desc.min_val;
    n.attr.clamp_max = p.desc.max_val;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<SoftplusDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SOFTPLUS, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<AddScalarDesc>& p, const Slot& out) {
    OpNode n{OpType::ADD_SCALAR, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.scalar = p.desc.scalar;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<ReduceMeanDesc>& p, const Slot& out) {
    OpNode n{OpType::REDUCE_MEAN, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.axis    = p.desc.axis;
    n.attr.keepdim = p.desc.keepdim;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<ReduceSumDesc>& p, const Slot& out) {
    OpNode n{OpType::REDUCE_SUM, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.axis    = p.desc.axis;
    n.attr.keepdim = p.desc.keepdim;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<ReduceMaxDesc>& p, const Slot& out) {
    OpNode n{OpType::REDUCE_MAX, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.axis    = p.desc.axis;
    n.attr.keepdim = p.desc.keepdim;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<SoftmaxDesc>& p, const Slot& out) {
    OpNode n{OpType::SOFTMAX, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.axis = p.desc.axis;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<MatmulDesc>& p, const Slot& out) {
    OpNode n{OpType::MATMUL, -1, p.in.name, p.desc.other_slot, "", out.name, "", "", "", {}};
    n.attr.transpose_b = p.desc.transpose_b;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<ConcatDesc>& p, const Slot& out) {
    OpNode n{OpType::CONCAT, -1, p.in.name, p.desc.other_slot, p.desc.third_slot, out.name, "", "", "", {}};
    n.attr.axis = p.desc.axis;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<RepeatDesc>& p, const Slot& out) {
    OpNode n{OpType::REPEAT, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.repeats     = p.desc.repeats;
    n.attr.axis        = p.desc.axis;
    n.attr.reshape_dim = p.desc.reshape_dim;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<WhereDesc>& p, const Slot& out) {
    OpNode n{OpType::WHERE, -1, p.in.name, p.desc.true_slot, p.desc.false_slot, out.name, "", "", "", {}};
    n.attr.scalar = p.desc.scalar_fallback;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<Conv2dDesc>& p, const Slot& out) {
    OpNode n{OpType::CONV2D, -1, p.in.name, "", "", out.name, p.desc.weight, p.desc.bias, "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<GroupNormDesc>& p, const Slot& out) {
    OpNode n{OpType::GROUP_NORM, -1, p.in.name, "", "", out.name, p.desc.weight, p.desc.bias, "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<Spatial2dDesc>& p, const Slot& out) {
    OpNode n{OpType::SPATIAL_2D, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<TopkDesc>& p, const Slot& probs_out) {
    OpNode n{OpType::TOPK, -1, p.in.name, "", "", probs_out.name, "", "", p.desc.idx_out_slot, {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return probs_out;
}

inline Slot operator>>(const PendingOp<MoeDispatchDesc>& p, const Slot& out) {
    OpNode n{OpType::MOE_DISPATCH, -1, p.in.name, p.desc.probs_slot, p.desc.idx_slot, out.name,
             p.desc.weight, "", "", {}};
    if (!p.desc.up_weight.empty() || !p.desc.down_weight.empty()) {
        n.cache_refs = {p.desc.up_weight, p.desc.down_weight};
    }
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<ScaleDesc>& p, const Slot& out) {
    OpNode n{OpType::SCALE, -1, p.in.name, "", "", out.name, p.desc.weight_scalar, "", "", {}};
    n.attr.scale = p.desc.factor;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<SliceFeatDesc>& p, const Slot& out) {
    OpNode n{OpType::SLICE, -1, p.in.name, p.desc.range_slot, "", out.name, "", "", "", {}};
    n.attr.slice_offset = p.desc.offset;
    n.attr.slice_len    = p.desc.len;
    n.attr.axis         = p.desc.axis;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<Conv1dDesc>& p, const Slot& out) {
    OpNode n{OpType::CONV1D, -1, p.in.name, "", "", out.name, p.desc.weight, p.desc.bias, "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<CrossAttnDesc>& p, const Slot& out) {
    OpNode n{OpType::CROSS_ATTENTION, -1, p.in.name, p.desc.k_slot, p.desc.v_slot, out.name, "", "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<MeanPoolDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::MEAN_POOL, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<L2NormDesc>& p, const Slot& out) {
    OpNode n{OpType::L2_NORM, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.eps = p.desc.eps;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<TransposeDesc>& p, const Slot& out) {
    OpNode n{OpType::TRANSPOSE, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.axis0 = p.desc.axis0;
    n.attr.axis1 = p.desc.axis1;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<RmsNormDesc>& p, const Slot& out) {
    OpNode n{OpType::RMS_NORM, -1, p.in.name, "", "", out.name, p.desc.weight, "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<LinearDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::LINEAR, -1, p.in.name, "", "", out.name, p.desc.weight, p.desc.bias, "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<RopeNeoxDesc>& p, const Slot& out) {
    OpNode n{OpType::ROPE_NEOX, -1, p.in.name, "", "", out.name, p.desc.rope_freqs_w, "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<CacheAppendDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::CACHE_APPEND, -1, p.in.name, "", "", out.name, p.desc.cache_name, "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<CacheRingDesc>& p, const Slot& out) {
    OpNode n{OpType::CACHE_RING, -1, p.in.name, "", "", out.name, p.desc.cache_name, "", "", {}};
    n.attr.ring_len = p.desc.ring_len;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<CacheSetDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::CACHE_SET, -1, p.in.name, "", "", out.name, p.desc.cache_name, "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<GqaAttnDesc>& p, const Slot& out) {
    OpNode n{OpType::GQA_ATTENTION, -1, p.in.name, p.desc.k_slot, p.desc.v_slot, out.name, "", "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<SwiGLUDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SWIGLU, -1, p.desc.gate_slot, p.in.name, "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<ReluDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::RELU, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<GeluDesc>& p, const Slot& out) {
    OpNode n{OpType::GELU, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.gelu_tanh = p.desc.tanh_approx;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<SiluDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SILU, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<SigmoidDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SIGMOID, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<HcExpandDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::HC_EXPAND, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<HcPreMixDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::HC_PRE_MIX, -1, p.in.name, "", "", out.name, p.desc.prefix, "", p.desc.inject_out_slot, {}});
    return out;
}

inline Slot operator>>(const PendingOp<PleLayerDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::PLE_LAYER, -1, p.in.name, p.desc.tokens_slot, "", out.name, p.desc.prefix, "", "",
                      {p.desc.tok_cache, p.desc.conv_cache}});
    return out;
}

inline Slot operator>>(const PendingOp<GatedDeltaDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::GATED_DELTANET, -1, p.in.name, "", "", out.name, p.desc.prefix, "", "",
                      {p.desc.conv_cache, p.desc.state_cache}});
    return out;
}

inline Slot operator>>(const PendingOp<QsaAttnDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::QSA_ATTENTION, -1, p.in.name, "", "", out.name, p.desc.prefix, "", "",
                      {p.desc.k_cache, p.desc.v_cache, p.desc.idx_k_cache}});
    return out;
}

inline Slot operator>>(const PendingOp<SparseMoeDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SPARSE_MOE, -1, p.in.name, "", "", out.name, p.desc.prefix, "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<CascadeGqaDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::CASCADE_GQA_ATTENTION, -1, p.in.name, p.desc.suffix_k_slot, p.desc.suffix_v_slot,
                      out.name, "", "", "", {p.desc.prefix_k_cache, p.desc.prefix_v_cache}});
    return out;
}

inline Slot operator>>(const PendingOp<Conv3dDesc>& p, const Slot& out) {
    OpNode n{OpType::CONV3D, -1, p.in.name, "", "", out.name, p.desc.weight, p.desc.bias, "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<DepthToSpace3dDesc>& p, const Slot& out) {
    OpNode n{OpType::DEPTH_TO_SPACE_3D, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<ConvTranspose1dDesc>& p, const Slot& out) {
    OpNode n{OpType::CONV_TRANSPOSE_1D, -1, p.in.name, "", "", out.name, p.desc.weight, p.desc.bias, "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<SnakeBetaDesc>& p, const Slot& out) {
    OpNode n{OpType::SNAKE_BETA, -1, p.in.name, "", "", out.name, p.desc.alpha_w, p.desc.beta_w, "", {}};
    n.attr        = p.desc.attr;
    n.aux_weight  = p.desc.up_filt;
    n.aux_weight2 = p.desc.down_filt;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<ApplyRopeDesc>& p, const Slot& out) {
    OpNode n{OpType::APPLY_ROPE, -1, p.in.name, p.desc.cos_slot, p.desc.sin_slot, out.name, "", "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<AdaLnModulateDesc>& p, const Slot& out) {
    OpNode n{OpType::ADALN_MODULATE, -1, p.in.name, p.desc.mod_slot, p.desc.idx_slot, out.name, p.desc.table_w, "", "", {}};
    n.attr = p.desc.attr;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const Slot& src, const ResidualDesc& desc) {
    src.graph->emit({OpType::RESIDUAL_ADD, -1, desc.target_slot, src.name, "", desc.target_slot, "", "", "", {}});
    return Slot{src.graph, desc.target_slot};
}

inline Slot operator>>(const Slot& src, const HcInjectDesc& desc) {
    src.graph->emit({OpType::HC_INJECT, -1, desc.target_slot, src.name, desc.inject_weight_slot, desc.target_slot, "", "", "", {}});
    return Slot{src.graph, desc.target_slot};
}

// 链式组合：允许 `k >> rope_neox() >> cache_append(k_cache) >> k_all` 与 `x >> linear(...) >> relu() >> h1`
template <typename Desc1,
          typename Desc2,
          typename = std::enable_if_t<
              !std::is_same_v<std::decay_t<Desc2>, Slot> &&
              !std::is_same_v<std::decay_t<Desc2>, ResidualDesc> &&
              !std::is_same_v<std::decay_t<Desc2>, HcInjectDesc>>>
inline PendingOp<std::decay_t<Desc2>> operator>>(const PendingOp<Desc1>& prev, Desc2&& next) {
    Slot tmp = prev.in.graph->temp_var();
    prev >> tmp;
    return PendingOp<std::decay_t<Desc2>>{tmp, std::forward<Desc2>(next)};
}

template <typename Desc1>
inline Slot operator>>(const PendingOp<Desc1>& prev, const ResidualDesc& desc) {
    Slot tmp = prev.in.graph->temp_var();
    prev >> tmp;
    return tmp >> desc;
}

template <typename Desc1>
inline Slot operator>>(const PendingOp<Desc1>& prev, const HcInjectDesc& desc) {
    Slot tmp = prev.in.graph->temp_var();
    prev >> tmp;
    return tmp >> desc;
}

template <typename Desc>
inline PendingOp<Desc>::operator Slot() const {
    Slot tmp = in.graph->temp_var();
    return (*this) >> tmp;
}

} // namespace llmoo
