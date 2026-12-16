// FILE_PATH: src/arch/gemma4.cpp
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"
#include <string>

namespace llmoo {
namespace {

// ============================================================================
// Gemma 4 (E2B / E4B / 12B / 31B) 声明式架构定义
//
// 基于 gemma-4-E2B-it-Q8_0.gguf 实测元数据：
// - block_count = 35, embedding_length = 1536, head_count = 8, head_count_kv = 1
// - 混合注意力：滑动窗口 (SWA=512, head_dim=256) + 全局注意力 (head_dim=512)
// - 最后 20 层共享 KV (shared_kv_layers = 20)、Per-Layer Embeddings (PLE=256)
// - QK-Norm + Post-Attention/Post-FFN Norm + GeGLU FFN + Logit Softcapping (30.0)
// ============================================================================
ModelIR build_gemma4(const ModelConfig& cfg) {
    GraphBuilder g("gemma4");

    const int n_layer = (cfg.n_layer > 0) ? cfg.n_layer : 35;

    auto k_swa_cache    = g.cached_var("k_swa_cache", 512, DType::F16);
    auto v_swa_cache    = g.cached_var("v_swa_cache", 512, DType::F16);
    auto k_global_cache = g.cached_var("k_global_cache", 0, DType::F16);
    auto v_global_cache = g.cached_var("v_global_cache", 0, DType::F16);

    auto x     = g.var("x");
    auto xb    = g.var("xb");
    auto xb2   = g.var("xb2");
    auto q     = g.var("q");
    auto k     = g.var("k");
    auto v     = g.var("v");
    auto k_all = g.var("k_all");
    auto v_all = g.var("v_all");
    auto hb    = g.var("hb");
    auto hb2   = g.var("hb2");

    g.tokens >> embedding("token_embd.weight") >> x;

    g.for_each_layer(n_layer, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };
        // Gemma 4 E2B 实测 4:1 (SWA : Global) 模式：Layer 4, 9, 14, 19, 24, 29, 34 为 Global (head_dim=512)
        const bool is_global = ((l + 1) % 5 == 0) || (l == n_layer - 1);

        x   >> rmsnorm(L("attn_norm.weight"))    >> xb;
        xb  >> linear(L("attn_q.weight"))        >> q;
        xb  >> linear(L("attn_k.weight"))        >> k;
        xb  >> linear(L("attn_v.weight"))        >> v;
        q   >> rmsnorm(L("attn_q_norm.weight"))  >> q;
        k   >> rmsnorm(L("attn_k_norm.weight"))  >> k;
        q   >> rope_neox()                       >> q;
        if (is_global) {
            k >> rope_neox() >> cache_append(k_global_cache) >> k_all;
            v >> cache_append(v_global_cache)                >> v_all;
        } else {
            k >> rope_neox() >> cache_ring(k_swa_cache)      >> k_all;
            v >> cache_ring(v_swa_cache)                     >> v_all;
        }
        q   >> gqa_attention(k_all, v_all)       >> xb;
        xb  >> linear(L("attn_output.weight"))   >> xb2;
        xb2 >> rmsnorm(L("post_attention_norm.weight")) >> xb2;
        xb2 >> residual_add(x);

        x   >> rmsnorm(L("ffn_norm.weight"))     >> xb;
        xb  >> linear(L("ffn_gate.weight"))      >> hb;
        xb  >> linear(L("ffn_up.weight"))        >> hb2;
        hb2 >> geglu(hb)                         >> hb;
        hb  >> linear(L("ffn_down.weight"))      >> xb;
        xb  >> rmsnorm(L("post_ffw_norm.weight")) >> xb;
        xb  >> residual_add(x);
    });

    x >> rmsnorm("output_norm.weight") >> x;
    x >> linear("output.weight")       >> g.logits;
    g.logits >> logit_softcap()        >> g.logits;

    return g.build();
}

LLMOO_REGISTER_ARCH("gemma4", build_gemma4);

} // namespace
} // namespace llmoo
