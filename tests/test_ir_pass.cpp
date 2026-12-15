#include "llmoo/llmoo.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>

#define LLMOO_CHECK(cond)                                                                         \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

static void test_qwen2_kv_cache_resolution() {
    llmoo::ModelConfig cfg;
    cfg.arch      = "qwen2";
    cfg.n_embd    = 896;
    cfg.n_ff      = 4864;
    cfg.n_layer   = 24;
    cfg.n_head    = 14;
    cfg.n_head_kv = 2;
    cfg.n_vocab   = 151936;
    cfg.n_ctx     = 1024;

    llmoo::ModelIR ir;
    LLMOO_CHECK(llmoo::ArchRegistry::instance().build("qwen2", cfg, ir));

    // 模拟 GGUF 权重形状表
    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]  = {{896, 151936}};
    shapes["output_norm.weight"] = {{896}};
    shapes["output.weight"]      = {{896, 151936}};
    for (int l = 0; l < cfg.n_layer; ++l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        shapes[L("attn_norm.weight")]   = {{896}};
        shapes[L("attn_q.weight")]      = {{896, 896}};
        shapes[L("attn_k.weight")]      = {{896, 128}};
        shapes[L("attn_v.weight")]      = {{896, 128}};
        shapes[L("attn_output.weight")] = {{896, 896}};
        shapes[L("ffn_norm.weight")]    = {{896}};
        shapes[L("ffn_gate.weight")]    = {{896, 4864}};
        shapes[L("ffn_up.weight")]      = {{896, 4864}};
        shapes[L("ffn_down.weight")]    = {{4864, 896}};
    }

    llmoo::CompiledIR compiled;
    std::string err;
    LLMOO_CHECK(llmoo::compile_ir(ir, cfg, shapes, compiled, &err));
    LLMOO_CHECK(compiled.caches.size() == 2);

    const auto* kc = compiled.find_cache("k_cache");
    const auto* vc = compiled.find_cache("v_cache");
    LLMOO_CHECK(kc && vc);
    LLMOO_CHECK(kc->mode == llmoo::CacheMode::Append);
    LLMOO_CHECK(kc->feature_dim == 128);
    LLMOO_CHECK(kc->length == 1024); // max_len=0 自动绑定 cfg.n_ctx
    LLMOO_CHECK(kc->n_layers == 24);
    LLMOO_CHECK(kc->per_layer == true);
    LLMOO_CHECK(kc->total_bytes == static_cast<size_t>(24) * 128 * 1024 * 2);
    LLMOO_CHECK(vc->total_bytes == kc->total_bytes);
    LLMOO_CHECK(compiled.total_cache_bytes == kc->total_bytes * 2);

    // 验证 Prefill 自动尾部单 token 切片分析生效
    LLMOO_CHECK(compiled.prefill_last_token_slice_op > 0);
    LLMOO_CHECK(!compiled.slice_live_slots.empty());
    std::printf("[PASS] test_qwen2_kv_cache_resolution (total_cache=%zu bytes, slice_op=%d)\n",
                compiled.total_cache_bytes, compiled.prefill_last_token_slice_op);
}

static void test_generic_non_kv_caches() {
    // 测试非 KV 通用缓存：滑窗 Ring(len=4, F16, per-layer) + 递推状态 Set(len=1, F32, global)
    llmoo::ModelConfig cfg;
    cfg.arch    = "hybrid_ssm";
    cfg.n_embd  = 64;
    cfg.n_layer = 6;
    cfg.n_vocab = 32;
    cfg.n_ctx   = 512;

    llmoo::GraphBuilder g("hybrid_ssm");
    auto conv_ring = g.cached_var("conv_ring", 4, llmoo::DType::F16);
    auto ssm_state = g.cached_var("ssm_state", 1, llmoo::DType::F32);
    auto x         = g.var("x");
    auto h         = g.var("h");

    g.tokens >> llmoo::embedding("emb.weight") >> x;
    g.for_each_layer(cfg.n_layer, [&](int l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        x >> llmoo::linear(L("proj.weight")) >> llmoo::cache_ring(conv_ring) >> h;
        h >> llmoo::linear(L("out.weight")) >> llmoo::residual_add(x);
    });
    // 全局跨层单步状态（不在 for_each_layer 内）
    x >> llmoo::linear("state_proj.weight") >> llmoo::cache_set(ssm_state) >> h;
    h >> llmoo::linear("head.weight") >> g.logits;

    llmoo::TensorShapeMap shapes;
    shapes["emb.weight"]        = {{64, 32}};
    shapes["state_proj.weight"] = {{64, 48}};
    shapes["head.weight"]       = {{48, 32}};
    for (int l = 0; l < cfg.n_layer; ++l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        shapes[L("proj.weight")] = {{64, 96}};
        shapes[L("out.weight")]  = {{96, 64}};
    }

    llmoo::CompiledIR compiled;
    std::string err;
    LLMOO_CHECK(llmoo::compile_ir(g.build(), cfg, shapes, compiled, &err));

    const auto* r = compiled.find_cache("conv_ring");
    const auto* s = compiled.find_cache("ssm_state");
    LLMOO_CHECK(r && s);
    LLMOO_CHECK(r->mode == llmoo::CacheMode::Ring);
    LLMOO_CHECK(r->per_layer == true && r->n_layers == 6);
    LLMOO_CHECK(r->feature_dim == 96 && r->length == 4);
    LLMOO_CHECK(r->total_bytes == static_cast<size_t>(6) * 96 * 4 * 2);

    LLMOO_CHECK(s->mode == llmoo::CacheMode::Set);
    LLMOO_CHECK(s->per_layer == false && s->n_layers == 1);
    LLMOO_CHECK(s->feature_dim == 48 && s->length == 1 && s->dtype == llmoo::DType::F32);
    LLMOO_CHECK(s->total_bytes == static_cast<size_t>(1) * 48 * 1 * 4);
    std::printf("[PASS] test_generic_non_kv_caches\n");
}

static void test_undeclared_cache_rejected() {
    llmoo::ModelConfig cfg;
    cfg.input_dim = 8;
    cfg.n_ctx     = 64;
    llmoo::GraphBuilder g("bad");
    llmoo::CachedVar ghost{&g, "ghost_cache"};
    auto h = g.var("h");
    g.inputs >> llmoo::cache_append(ghost) >> h;

    llmoo::CompiledIR compiled;
    std::string err;
    LLMOO_CHECK(!llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
    LLMOO_CHECK(err.find("undeclared") != std::string::npos);
    std::printf("[PASS] test_undeclared_cache_rejected (%s)\n", err.c_str());
}

int main() {
    test_qwen2_kv_cache_resolution();
    test_generic_non_kv_caches();
    test_undeclared_cache_rejected();
    std::printf("All IR pass tests passed!\n");
    return 0;
}
