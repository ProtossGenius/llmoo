#pragma once

#include "llmoo/ir/ops.hpp"
#include <array>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace llmoo {

struct ModelIR {
    std::string                arch_name;
    std::vector<CachedVarDecl> cached_vars;
    std::vector<ParamSpec>     params;
    std::vector<OpNode>        ops;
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
struct GeluDesc         {};
struct SiluDesc         {};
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
struct SliceQkvDesc     { std::string k_slot; std::string v_slot; };
struct SpatialMergeDesc {};
struct BidirAttnDesc    { std::string k_slot; std::string v_slot; OpAttr attr{}; };
struct LogitSoftcapDesc { float softcap = 0.0f; };
struct EwAddDesc        { std::string other_slot; };
struct EwMulDesc        { std::string other_slot; };
struct ScaleDesc        { float factor = 1.0f; std::string weight_scalar; };
struct SliceFeatDesc    { int offset = 0; int len = 0; };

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
inline GeluDesc         gelu() { return {}; }
inline SiluDesc         silu() { return {}; }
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
inline SliceQkvDesc     slice_qkv(const Slot& k_out, const Slot& v_out) { return {k_out.name, v_out.name}; }
inline SpatialMergeDesc spatial_merge() { return {}; }
inline BidirAttnDesc    bidir_attention(const Slot& k, const Slot& v, OpAttr attr = {}) { return {k.name, v.name, attr}; }
inline LogitSoftcapDesc logit_softcap(float cap = 0.0f) { return {cap}; }
inline EwAddDesc        ew_add(const Slot& other) { return {other.name}; }
inline EwMulDesc        ew_mul(const Slot& other) { return {other.name}; }
inline ScaleDesc        scale(float factor) { return {factor, ""}; }
inline ScaleDesc        scale_weight(std::string weight_scalar) { return {1.0f, std::move(weight_scalar)}; }
inline SliceFeatDesc    slice_feat(int offset, int len) { return {offset, len}; }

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

    // 声明可训练参数（用于从 0 初始化空模型训练）
    void param(std::string name,
               std::vector<int64_t> shape,
               InitType init = InitType::HeNormal,
               DType dtype = DType::F32,
               bool trainable = true) {
        ir.params.push_back(ParamSpec{std::move(name), std::move(shape), dtype, init, trainable});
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
    OpNode n{OpType::SLICE_QKV, -1, p.in.name, "", "", q_out.name, "", p.desc.v_slot, p.desc.k_slot, {}};
    n.extra_outs = {p.desc.k_slot, p.desc.v_slot};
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
    p.in.graph->emit({OpType::EW_ADD, -1, p.in.name, p.desc.other_slot, "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<EwMulDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::EW_MUL, -1, p.in.name, p.desc.other_slot, "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<ScaleDesc>& p, const Slot& out) {
    OpNode n{OpType::SCALE, -1, p.in.name, "", "", out.name, p.desc.weight_scalar, "", "", {}};
    n.attr.scale = p.desc.factor;
    p.in.graph->emit(std::move(n));
    return out;
}

inline Slot operator>>(const PendingOp<SliceFeatDesc>& p, const Slot& out) {
    OpNode n{OpType::SLICE, -1, p.in.name, "", "", out.name, "", "", "", {}};
    n.attr.slice_offset = p.desc.offset;
    n.attr.slice_len    = p.desc.len;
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
    p.in.graph->emit({OpType::GELU, -1, p.in.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot operator>>(const PendingOp<SiluDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SILU, -1, p.in.name, "", "", out.name, "", "", "", {}});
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

// ============================================================================
// IR v2 Clean SSA 函数式构造 API
// 每个算子产出唯一不可变 SSA Slot，彻底隔离异构层形状；物理显存复用交由
// compile_ir 的 Liveness Buffer Aliasing Pass 自动完成。
// ============================================================================
inline Slot ssa_embedding(const Slot& tokens, std::string w) {
    Slot out = tokens.graph->temp_var();
    tokens.graph->emit({OpType::EMBEDDING, -1, tokens.name, "", "", out.name, std::move(w), "", "", {}});
    return out;
}

inline Slot ssa_rmsnorm(const Slot& x, std::string w, OpAttr attr = {}) {
    Slot out = x.graph->temp_var();
    OpNode n{OpType::RMS_NORM, -1, x.name, "", "", out.name, std::move(w), "", "", {}};
    n.attr = attr;
    x.graph->emit(std::move(n));
    return out;
}

inline Slot ssa_layernorm(const Slot& x, std::string w, std::string b = "", OpAttr attr = {}) {
    Slot out = x.graph->temp_var();
    OpNode n{OpType::LAYER_NORM, -1, x.name, "", "", out.name, std::move(w), std::move(b), "", {}};
    n.attr = attr;
    x.graph->emit(std::move(n));
    return out;
}

inline Slot ssa_linear(const Slot& x, std::string w, std::string b = "") {
    Slot out = x.graph->temp_var();
    x.graph->emit({OpType::LINEAR, -1, x.name, "", "", out.name, std::move(w), std::move(b), "", {}});
    return out;
}

inline Slot ssa_rope_neox(const Slot& x, OpAttr attr = {}, std::string rope_freqs_w = "") {
    Slot out = x.graph->temp_var();
    OpNode n{OpType::ROPE_NEOX, -1, x.name, "", "", out.name, std::move(rope_freqs_w), "", "", {}};
    n.attr = attr;
    x.graph->emit(std::move(n));
    return out;
}

inline Slot ssa_cache_append(const Slot& x, const CachedVar& c) {
    Slot out = x.graph->temp_var();
    x.graph->emit({OpType::CACHE_APPEND, -1, x.name, "", "", out.name, c.name, "", "", {}});
    return out;
}

inline Slot ssa_cache_ring(const Slot& x, const CachedVar& c, int ring_len = 0) {
    Slot out = x.graph->temp_var();
    OpNode n{OpType::CACHE_RING, -1, x.name, "", "", out.name, c.name, "", "", {}};
    n.attr.ring_len = ring_len;
    x.graph->emit(std::move(n));
    return out;
}

inline Slot ssa_gqa_attention(const Slot& q, const Slot& k_all, const Slot& v_all, OpAttr attr = {}) {
    Slot out = q.graph->temp_var();
    OpNode n{OpType::GQA_ATTENTION, -1, q.name, k_all.name, v_all.name, out.name, "", "", "", {}};
    n.attr = attr;
    q.graph->emit(std::move(n));
    return out;
}

inline Slot ssa_bidir_attention(const Slot& q, const Slot& k, const Slot& v, OpAttr attr = {}) {
    Slot out = q.graph->temp_var();
    OpNode n{OpType::BIDIR_ATTENTION, -1, q.name, k.name, v.name, out.name, "", "", "", {}};
    n.attr = attr;
    q.graph->emit(std::move(n));
    return out;
}

inline std::array<Slot, 3> ssa_slice_qkv(const Slot& qkv) {
    Slot q = qkv.graph->temp_var();
    Slot k = qkv.graph->temp_var();
    Slot v = qkv.graph->temp_var();
    OpNode n{OpType::SLICE_QKV, -1, qkv.name, "", "", q.name, "", v.name, k.name, {}};
    n.extra_outs = {k.name, v.name};
    qkv.graph->emit(std::move(n));
    return {q, k, v};
}

inline Slot ssa_geglu(const Slot& gate, const Slot& up) {
    Slot out = gate.graph->temp_var();
    gate.graph->emit({OpType::GEGLU, -1, gate.name, up.name, "", out.name, "", "", "", {}});
    return out;
}

inline Slot ssa_swiglu(const Slot& gate, const Slot& up) {
    Slot out = gate.graph->temp_var();
    gate.graph->emit({OpType::SWIGLU, -1, gate.name, up.name, "", out.name, "", "", "", {}});
    return out;
}

inline Slot ssa_gelu(const Slot& x) {
    Slot out = x.graph->temp_var();
    x.graph->emit({OpType::GELU, -1, x.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot ssa_spatial_merge(const Slot& x) {
    Slot out = x.graph->temp_var();
    x.graph->emit({OpType::SPATIAL_MERGE, -1, x.name, "", "", out.name, "", "", "", {}});
    return out;
}

inline Slot ssa_logit_softcap(const Slot& x, float cap, const Slot* explicit_out = nullptr) {
    Slot out = explicit_out ? *explicit_out : x.graph->temp_var();
    OpNode n{OpType::LOGIT_SOFTCAP, -1, x.name, "", "", out.name, "", "", "", {}};
    n.attr.softcap = cap;
    x.graph->emit(std::move(n));
    return out;
}

inline Slot ssa_ew_mul(const Slot& a, const Slot& b) {
    Slot out = a.graph->temp_var();
    a.graph->emit({OpType::EW_MUL, -1, a.name, b.name, "", out.name, "", "", "", {}});
    return out;
}

inline Slot ssa_ew_add(const Slot& a, const Slot& b) {
    Slot out = a.graph->temp_var();
    a.graph->emit({OpType::EW_ADD, -1, a.name, b.name, "", out.name, "", "", "", {}});
    return out;
}

inline Slot ssa_scale(const Slot& x, float factor) {
    Slot out = x.graph->temp_var();
    OpNode n{OpType::SCALE, -1, x.name, "", "", out.name, "", "", "", {}};
    n.attr.scale = factor;
    x.graph->emit(std::move(n));
    return out;
}

inline Slot ssa_scale_weight(const Slot& x, std::string weight_scalar) {
    Slot out = x.graph->temp_var();
    OpNode n{OpType::SCALE, -1, x.name, "", "", out.name, std::move(weight_scalar), "", "", {}};
    x.graph->emit(std::move(n));
    return out;
}

inline Slot ssa_slice_feat(const Slot& x, int offset, int len) {
    Slot out = x.graph->temp_var();
    OpNode n{OpType::SLICE, -1, x.name, "", "", out.name, "", "", "", {}};
    n.attr.slice_offset = offset;
    n.attr.slice_len    = len;
    x.graph->emit(std::move(n));
    return out;
}

} // namespace llmoo
