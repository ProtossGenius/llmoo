// FILE_PATH: /home/fakename/workspace/llmoo/src/arch/gemma4.cpp
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace llmoo {
namespace {

int shape_dim0(const TensorShapeMap& shapes, const std::string& name, int fallback = 0) {
    auto it = shapes.find(name);
    if (it == shapes.end() || it->second.dims.empty()) return fallback;
    return static_cast<int>(it->second.dims[0]);
}

// ============================================================================
// Gemma 4 (E2B / E4B / 12B / 31B) 数据驱动 IR v2 SSA 架构定义
//
// 1. 4:1 (SWA=512, head_dim=256, rope_base=10000) + Global (head_dim=512, rope_base=1000000)
// 2. 异构 n_ff（E2B 前 15 层 6144，后 20 层 12288），由权重形状自动感知
// 3. shared_kv_layers（E2B 后 20 层复用最近同类型层 KV cache，零冗余投影与写入）
// 4. Per-Layer Embeddings (PLE=256) + layer_output_scale + tied token_embd + softcap=30.0
// ============================================================================
ModelIR build_gemma4(const ModelConfig& cfg, const TensorShapeMap& weight_shapes) {
    GraphBuilder g("gemma4");

    const int n_layer = (cfg.n_layer > 0) ? cfg.n_layer : 35;
    const int n_head  = (cfg.n_head > 0) ? cfg.n_head : 8;
    const int n_kv    = (cfg.n_head_kv > 0) ? cfg.n_head_kv : 1;

    auto layer_is_global = [&](int l) {
        const int qn_dim = shape_dim0(weight_shapes, GraphBuilder::layer_name(l, "attn_q_norm.weight"), 0);
        return (qn_dim > 0) ? (qn_dim >= 512) : (((l + 1) % 5 == 0) || (l == n_layer - 1));
    };
    bool any_swa = false, any_global = false;
    for (int l = 0; l < n_layer; ++l) {
        if (layer_is_global(l)) any_global = true;
        else                    any_swa    = true;
    }

    CachedVar k_swa_cache{&g, ""}, v_swa_cache{&g, ""};
    CachedVar k_global_cache{&g, ""}, v_global_cache{&g, ""};
    if (any_swa) {
        k_swa_cache = g.cached_var("k_swa_cache", 512, DType::F16);
        v_swa_cache = g.cached_var("v_swa_cache", 512, DType::F16);
    }
    if (any_global) {
        k_global_cache = g.cached_var("k_global_cache", 0, DType::F16);
        v_global_cache = g.cached_var("v_global_cache", 0, DType::F16);
    }

    const bool has_ple = weight_shapes.count("per_layer_token_embd.weight") &&
                         weight_shapes.count("per_layer_model_proj.weight") &&
                         weight_shapes.count("per_layer_proj_norm.weight");
    const int ple_total_dim = has_ple ? shape_dim0(weight_shapes, "per_layer_token_embd.weight", 0) : 0;
    const int ple_dim       = (has_ple && n_layer > 0 && ple_total_dim > 0 && (ple_total_dim % n_layer) == 0)
                                  ? (ple_total_dim / n_layer)
                                  : 0;

    // Gemma 4 E2B: shared_kv_layers = 20 (后 20 层共享前序同类型层 KV)
    const int shared_kv_layers = (n_layer >= 35 && has_ple) ? 20 : 0;
    const int first_shared     = n_layer - shared_kv_layers;

    const int n_embd = (cfg.n_embd > 0) ? cfg.n_embd : shape_dim0(weight_shapes, "token_embd.weight", 1536);
    const float embd_scale = std::sqrt(static_cast<float>(n_embd));
    const float inv_embd_scale = 1.0f / embd_scale;

    Slot x = ssa_scale(ssa_embedding(g.tokens, "token_embd.weight"), embd_scale);

    Slot ple_tok{&g, ""};
    Slot ple_mod{&g, ""};
    if (ple_dim > 0) {
        ple_tok = ssa_scale(ssa_embedding(g.tokens, "per_layer_token_embd.weight"),
                            std::sqrt(static_cast<float>(ple_dim)));
        ple_mod = ssa_scale(ssa_linear(x, "per_layer_model_proj.weight"), inv_embd_scale);
    }
    const bool has_rope_freqs = weight_shapes.count("rope_freqs.weight") > 0;

    Slot last_swa_k{&g, ""}, last_swa_v{&g, ""};
    Slot last_glo_k{&g, ""}, last_glo_v{&g, ""};
    const float inv_sqrt2 = 0.70710678f;

    g.for_each_layer(n_layer, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };

        // 数据驱动判定 SWA vs Global 与精确每层 head_dim / rope_base
        const int qn_dim = shape_dim0(weight_shapes, L("attn_q_norm.weight"), 0);
        const bool is_global = (qn_dim > 0)
                                   ? (qn_dim >= 512)
                                   : (((l + 1) % 5 == 0) || (l == n_layer - 1));
        const int layer_hd = (qn_dim > 0) ? qn_dim : (is_global ? 512 : 256);
        const float layer_rope_base = is_global ? 1000000.0f : 10000.0f;

        OpAttr q_rope_attr;
        q_rope_attr.n_head    = n_head;
        q_rope_attr.head_dim  = layer_hd;
        q_rope_attr.rope_base = layer_rope_base;

        OpAttr k_rope_attr;
        k_rope_attr.n_head    = n_kv;
        k_rope_attr.head_dim  = layer_hd;
        k_rope_attr.rope_base = layer_rope_base;

        OpAttr attn_attr;
        attn_attr.n_head    = n_head;
        attn_attr.n_head_kv = n_kv;
        attn_attr.head_dim  = layer_hd;
        attn_attr.scale     = 1.0f;
        attn_attr.ring_len  = is_global ? 0 : 512;

        const std::string rope_w = (is_global && has_rope_freqs) ? "rope_freqs.weight" : "";

        // 1. Attention Block
        Slot h = ssa_rmsnorm(x, L("attn_norm.weight"));
        Slot q = ssa_linear(h, L("attn_q.weight"));
        q      = ssa_rmsnorm(q, L("attn_q_norm.weight"));
        q      = ssa_rope_neox(q, q_rope_attr, rope_w);

        const bool can_reuse_kv = (l >= first_shared) &&
                                  (is_global ? !last_glo_k.name.empty() : !last_swa_k.name.empty());
        Slot k_all = is_global ? last_glo_k : last_swa_k;
        Slot v_all = is_global ? last_glo_v : last_swa_v;

        if (!can_reuse_kv) {
            Slot k = ssa_linear(h, L("attn_k.weight"));
            Slot v = weight_shapes.count(L("attn_v.weight")) ? ssa_linear(h, L("attn_v.weight")) : k;
            k      = ssa_rmsnorm(k, L("attn_k_norm.weight"));
            k      = ssa_rope_neox(k, k_rope_attr, rope_w);
            OpAttr v_norm_attr;
            v_norm_attr.head_dim = layer_hd;
            v      = ssa_rmsnorm(v, "", v_norm_attr);
            if (is_global) {
                k_all      = ssa_cache_append(k, k_global_cache);
                v_all      = ssa_cache_append(v, v_global_cache);
                last_glo_k = k_all;
                last_glo_v = v_all;
            } else {
                k_all      = ssa_cache_ring(k, k_swa_cache, 512);
                v_all      = ssa_cache_ring(v, v_swa_cache, 512);
                last_swa_k = k_all;
                last_swa_v = v_all;
            }
        }

        Slot attn_out = ssa_gqa_attention(q, k_all, v_all, attn_attr);
        attn_out      = ssa_linear(attn_out, L("attn_output.weight"));
        attn_out      = ssa_rmsnorm(attn_out, L("post_attention_norm.weight"));
        x             = ssa_ew_add(x, attn_out);

        // 2. GeGLU FFN Block
        Slot ffn_in  = ssa_rmsnorm(x, L("ffn_norm.weight"));
        Slot gate    = ssa_linear(ffn_in, L("ffn_gate.weight"));
        Slot up      = ssa_linear(ffn_in, L("ffn_up.weight"));
        Slot geglu   = ssa_geglu(gate, up);
        Slot ffn_out = ssa_linear(geglu, L("ffn_down.weight"));
        ffn_out      = ssa_rmsnorm(ffn_out, L("post_ffw_norm.weight"));
        x            = ssa_ew_add(x, ffn_out);

        // 3. Per-Layer Embeddings (PLE) Residual Gate
        if (ple_dim > 0 && weight_shapes.count(L("inp_gate.weight")) &&
            weight_shapes.count(L("proj.weight")) && weight_shapes.count(L("post_norm.weight"))) {
            Slot p_tok  = ssa_slice_feat(ple_tok, l * ple_dim, ple_dim);
            Slot p_mod  = ssa_slice_feat(ple_mod, l * ple_dim, ple_dim);
            p_mod       = ssa_rmsnorm(p_mod, "per_layer_proj_norm.weight");
            Slot ple_in = ssa_scale(ssa_ew_add(p_tok, p_mod), inv_sqrt2);

            Slot pg = ssa_gelu(ssa_linear(x, L("inp_gate.weight")));
            Slot pm = ssa_ew_mul(pg, ple_in);
            Slot po = ssa_rmsnorm(ssa_linear(pm, L("proj.weight")), L("post_norm.weight"));
            x       = ssa_ew_add(x, po);
        }

        // 4. Layer Output Scale
        if (weight_shapes.count(L("layer_output_scale.weight"))) {
            x = ssa_scale_weight(x, L("layer_output_scale.weight"));
        }
    });

    const std::string out_w = weight_shapes.count("output.weight") ? "output.weight" : "token_embd.weight";
    x = ssa_rmsnorm(x, "output_norm.weight");
    Slot logits_raw = ssa_linear(x, out_w);
    ssa_logit_softcap(logits_raw, 30.0f, &g.logits);

    return g.build();
}

LLMOO_REGISTER_ARCH_WITH_SHAPES("gemma4", build_gemma4);

} // namespace
} // namespace llmoo
