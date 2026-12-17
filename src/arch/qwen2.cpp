// FILE_PATH: /home/fakename/workspace/llmoo/src/arch/qwen2.cpp
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"

namespace llmoo {
namespace {

ModelIR build_qwen2(const ModelConfig& cfg) {
    GraphBuilder g("qwen2");

    // 通用 cached_var 必须显式声明为变量：省略长度 => IR 编译阶段自动绑定为 cfg.n_ctx，
    // 特征维度 (kv_dim) 与层数 (n_layer) 亦由 IR Pass 根据上游权重形状自动推导。
    auto k_cache = g.cached_var("k_cache");
    auto v_cache = g.cached_var("v_cache");

    auto x  = g.var("x");
    auto xb = g.var("xb");
    auto q  = g.var("q");
    auto hb = g.var("hb");

    g.tokens >> embedding("token_embd.weight") >> x;

    const int n_layer = cfg.get_int("n_layer", 0);
    g.for_each_layer(n_layer, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };

        x  >> rmsnorm(L("attn_norm.weight"))              >> xb;
        xb >> linear(L("attn_q.weight"), L("attn_q.bias")) >> q;
        xb >> linear(L("attn_k.weight"), L("attn_k.bias")) >> g.var("k");
        xb >> linear(L("attn_v.weight"), L("attn_v.bias")) >> g.var("v");
        q           >> rope_neox()                                  >> q;
        g.var("k")  >> rope_neox() >> cache_append(k_cache)         >> g.var("k_all");
        g.var("v")  >> cache_append(v_cache)                        >> g.var("v_all");
        q           >> gqa_attention(g.var("k_all"), g.var("v_all")) >> xb;
        xb          >> linear(L("attn_output.weight"))              >> residual_add(x);

        x  >> rmsnorm(L("ffn_norm.weight"))               >> xb;
        xb >> linear(L("ffn_gate.weight"))                 >> hb;
        xb >> linear(L("ffn_up.weight"))                   >> g.var("hb2");
        g.var("hb2") >> swiglu(hb) >> linear(L("ffn_down.weight")) >> residual_add(x);
    });

    x >> rmsnorm("output_norm.weight") >> x;
    x >> linear("output.weight")       >> g.logits;

    return g.build();
}

LLMOO_REGISTER_ARCH("qwen2", build_qwen2);

} // namespace
} // namespace llmoo
