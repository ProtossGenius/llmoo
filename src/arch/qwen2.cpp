#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"

namespace llmoo {
namespace {

ModelIR build_qwen2(const ModelConfig& cfg) {
    GraphBuilder g("qwen2");

    // 通用 cached_var 声明：省略长度 => IR 编译阶段自动绑定为 cfg.n_ctx，
    // 特征维度 (kv_dim) 与层数 (n_layer) 亦由 IR Pass 根据上游权重形状自动推导。
    auto k_cache = g.cached_var("k_cache");
    auto v_cache = g.cached_var("v_cache");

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

    g.for_each_layer(cfg.n_layer, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };

        x   >> rmsnorm(L("attn_norm.weight"))              >> xb;
        xb  >> linear(L("attn_q.weight"), L("attn_q.bias")) >> q;
        xb  >> linear(L("attn_k.weight"), L("attn_k.bias")) >> k;
        xb  >> linear(L("attn_v.weight"), L("attn_v.bias")) >> v;
        q   >> rope_neox()                                  >> q;
        k   >> rope_neox() >> cache_append(k_cache)         >> k_all;
        v   >> cache_append(v_cache)                        >> v_all;
        q   >> gqa_attention(k_all, v_all)                  >> xb;
        xb  >> linear(L("attn_output.weight"))              >> xb2;
        xb2 >> residual_add(x);

        x   >> rmsnorm(L("ffn_norm.weight"))               >> xb;
        xb  >> linear(L("ffn_gate.weight"))                 >> hb;
        xb  >> linear(L("ffn_up.weight"))                   >> hb2;
        hb2 >> swiglu(hb)                                   >> hb;
        hb  >> linear(L("ffn_down.weight"))                 >> xb;
        xb  >> residual_add(x);
    });

    x >> rmsnorm("output_norm.weight") >> x;
    x >> linear("output.weight")       >> g.logits;

    return g.build();
}

LLMOO_REGISTER_ARCH("qwen2", build_qwen2);

} // namespace
} // namespace llmoo
