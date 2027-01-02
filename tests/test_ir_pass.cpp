// FILE_PATH: /home/fakename/workspace/llmoo/tests/test_ir_pass.cpp
#include "llmoo/llmoo.hpp"
#include <gtest/gtest.h>
#include <string>
#include <vector>

TEST(IrPassTest, Qwen2KvCacheResolution) {
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen2";
    cfg.set("n_embd", 896);
    cfg.set("n_ff", 4864);
    cfg.set("n_layer", 24);
    cfg.set("n_head", 14);
    cfg.set("n_head_kv", 2);
    cfg.set("n_vocab", 151936);
    cfg.set("n_ctx", 1024);

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen2", cfg, ir));

    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]  = {{896, 151936}};
    shapes["output_norm.weight"] = {{896}};
    shapes["output.weight"]      = {{896, 151936}};
    const int n_layer = cfg.get_int("n_layer");
    for (int l = 0; l < n_layer; ++l) {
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
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, compiled, &err)) << err;
    ASSERT_EQ(compiled.caches.size(), 2u);

    const auto* kc = compiled.find_cache("k_cache");
    const auto* vc = compiled.find_cache("v_cache");
    ASSERT_NE(kc, nullptr);
    ASSERT_NE(vc, nullptr);
    EXPECT_EQ(kc->mode, llmoo::CacheMode::Append);
    EXPECT_EQ(kc->feature_dim, 128);
    EXPECT_EQ(kc->length, 1024);
    EXPECT_EQ(kc->n_layers, 24);
    EXPECT_TRUE(kc->per_layer);
    EXPECT_EQ(kc->total_bytes, static_cast<size_t>(24) * 128 * 1024 * 2);
    EXPECT_EQ(vc->total_bytes, kc->total_bytes);
    EXPECT_EQ(compiled.total_cache_bytes, kc->total_bytes * 2);

    EXPECT_GT(compiled.prefill_last_token_slice_op, 0);
    EXPECT_FALSE(compiled.slice_live_slots.empty());
}

TEST(IrPassTest, GenericNonKvCaches) {
    llmoo::ModelConfig cfg;
    cfg.arch = "hybrid_ssm";
    cfg.set("n_embd", 64);
    cfg.set("n_layer", 6);
    cfg.set("n_vocab", 32);
    cfg.set("n_ctx", 512);

    const int n_layer = cfg.get_int("n_layer");
    llmoo::GraphBuilder g("hybrid_ssm");
    auto conv_ring = g.cached_var("conv_ring", 4, llmoo::DType::F16);
    auto ssm_state = g.cached_var("ssm_state", 1, llmoo::DType::F32);
    auto x         = g.var("x");
    auto h         = g.var("h");

    g.tokens >> llmoo::embedding("emb.weight") >> x;
    g.for_each_layer(n_layer, [&](int l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        x >> llmoo::linear(L("proj.weight")) >> llmoo::cache_ring(conv_ring) >> h;
        h >> llmoo::linear(L("out.weight")) >> llmoo::residual_add(x);
    });
    x >> llmoo::linear("state_proj.weight") >> llmoo::cache_set(ssm_state) >> h;
    h >> llmoo::linear("head.weight") >> g.logits;

    llmoo::TensorShapeMap shapes;
    shapes["emb.weight"]        = {{64, 32}};
    shapes["state_proj.weight"] = {{64, 48}};
    shapes["head.weight"]       = {{48, 32}};
    for (int l = 0; l < n_layer; ++l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        shapes[L("proj.weight")] = {{64, 96}};
        shapes[L("out.weight")]  = {{96, 64}};
    }

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, compiled, &err)) << err;

    const auto* r = compiled.find_cache("conv_ring");
    const auto* s = compiled.find_cache("ssm_state");
    ASSERT_NE(r, nullptr);
    ASSERT_NE(s, nullptr);
    EXPECT_EQ(r->mode, llmoo::CacheMode::Ring);
    EXPECT_TRUE(r->per_layer);
    EXPECT_EQ(r->n_layers, 6);
    EXPECT_EQ(r->feature_dim, 96);
    EXPECT_EQ(r->length, 4);
    EXPECT_EQ(r->total_bytes, static_cast<size_t>(6) * 96 * 4 * 2);

    EXPECT_EQ(s->mode, llmoo::CacheMode::Set);
    EXPECT_FALSE(s->per_layer);
    EXPECT_EQ(s->n_layers, 1);
    EXPECT_EQ(s->feature_dim, 48);
    EXPECT_EQ(s->length, 1);
    EXPECT_EQ(s->dtype, llmoo::DType::F32);
    EXPECT_EQ(s->total_bytes, static_cast<size_t>(1) * 48 * 1 * 4);
}

TEST(IrPassTest, UndeclaredCacheRejected) {
    llmoo::ModelConfig cfg;
    cfg.set("input_dim", 8);
    cfg.set("n_ctx", 64);
    llmoo::GraphBuilder g("bad");
    llmoo::CachedVar ghost{&g, "ghost_cache"};
    auto h = g.var("h");
    g.inputs >> llmoo::cache_append(ghost) >> h;

    llmoo::CompiledIR compiled;
    std::string err;
    EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
    EXPECT_NE(err.find("undeclared"), std::string::npos) << err;
}

TEST(IrPassTest, Qwen4MoeIrAndTiktoken) {
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen4_moe";
    cfg.set("n_embd", 2048);
    cfg.set("n_layer", 40);
    cfg.set("n_head", 16);
    cfg.set("n_head_kv", 2);
    cfg.set("head_dim", 256);
    cfg.set("n_vocab", 248320);
    cfg.set("n_ctx", 1024);
    cfg.set("full_attention_interval", 4);
    cfg.set("linear_conv_kernel_dim", 4);
    cfg.set("linear_num_key_heads", 16);
    cfg.set("linear_key_head_dim", 128);
    cfg.set("linear_num_value_heads", 32);
    cfg.set("linear_value_head_dim", 128);
    cfg.set("indexer_budget", 2048);
    cfg.set("indexer_compress_ratio", 4);
    cfg.set("indexer_head_dim", 128);
    cfg.set("indexer_n_heads", 4);
    cfg.set("indexer_kv_heads", 1);
    cfg.set("hc_count", 4);
    cfg.set("hc_lowrank", 256);
    cfg.set("num_experts", 256);
    cfg.set("num_experts_per_tok", 8);
    cfg.set("moe_intermediate_size", 512);
    cfg.set("shared_expert_intermediate_size", 512);
    cfg.set("ple_layer_ids", std::vector<int>{2});
    cfg.set("ple_embed_dim", 2048);
    cfg.set("ple_conv_kernel_size", 4);
    cfg.set("ngram_size", 3);

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen4_moe", cfg, ir));

    llmoo::TensorShapeMap shapes;
    shapes["language_model.model.embed_tokens.weight"] = {{2048, 248320}};
    shapes["language_model.lm_head.weight"]            = {{2048, 248320}};

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, compiled, &err)) << err;
    ASSERT_EQ(compiled.caches.size(), 7u);

    const auto* kc   = compiled.find_cache("k_cache");
    const auto* ssm  = compiled.find_cache("ssm_state");
    const auto* conv = compiled.find_cache("ssm_conv");
    const auto* plec = compiled.find_cache("ple_conv");
    ASSERT_NE(kc, nullptr);
    ASSERT_NE(ssm, nullptr);
    ASSERT_NE(conv, nullptr);
    ASSERT_NE(plec, nullptr);
    EXPECT_EQ(kc->length, 1024);
    EXPECT_EQ(kc->feature_dim, 512);
    EXPECT_EQ(kc->dtype, llmoo::DType::BF16);
    EXPECT_EQ(ssm->length, 1);
    EXPECT_EQ(ssm->feature_dim, 32 * 128 * 128);
    EXPECT_EQ(ssm->dtype, llmoo::DType::F32);
    EXPECT_EQ(conv->length, 3);
    EXPECT_EQ(conv->feature_dim, 8192);
    EXPECT_EQ(plec->length, 9);
    EXPECT_EQ(plec->feature_dim, 8192);
    EXPECT_GT(compiled.prefill_last_token_slice_op, 0);

    const std::string q4_dir = "/Users/suremoon/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp";
    llmoo::ByteBpeTokenizer tok;
    if (tok.load_tiktoken(q4_dir)) {
        auto ids_en = tok.encode(llmoo::String("The capital of France is"));
        auto ids_zh = tok.encode(llmoo::String("你好，请介绍一下北京"));
        auto ids_sp = tok.encode(llmoo::String("<|im_start|>user\nHi<|im_end|>\n"));
        const std::vector<int32_t> exp_en = {760, 6511, 314, 9338, 369};
        const std::vector<int32_t> exp_zh = {109266, 3709, 96220, 113552, 98116};
        const std::vector<int32_t> exp_sp = {248045, 846, 198, 12675, 248046, 198};
        EXPECT_EQ(ids_en, exp_en);
        EXPECT_EQ(ids_zh, exp_zh);
        EXPECT_EQ(ids_sp, exp_sp);
    }
}

TEST(IrPassTest, SharedPrefixIrCompilation) {
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen2";
    cfg.set("n_embd", 896);
    cfg.set("n_ff", 4864);
    cfg.set("n_layer", 24);
    cfg.set("n_head", 14);
    cfg.set("n_head_kv", 2);
    cfg.set("n_vocab", 151936);
    cfg.set("n_ctx", 4096);

    const int n_layer = cfg.get_int("n_layer");
    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen2", cfg, ir));

    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]  = {{896, 151936}};
    shapes["output_norm.weight"] = {{896}};
    shapes["output.weight"]      = {{896, 151936}};
    for (int l = 0; l < n_layer; ++l) {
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

    llmoo::CompiledSharedPrefixIR sp;
    std::string err;
    ASSERT_TRUE(llmoo::compile_shared_prefix_ir(ir, cfg, shapes, 8, 1024, 128, sp, &err)) << err;
    EXPECT_TRUE(sp.uses_cascade_attention);
    ASSERT_NE(sp.prefix_compiled.find_cache("k_cache"), nullptr);
    ASSERT_NE(sp.suffix_compiled.find_cache("suffix_k_cache"), nullptr);
    EXPECT_EQ(sp.prefix_compiled.find_cache("k_cache")->length, 1024);
    EXPECT_EQ(sp.suffix_compiled.find_cache("suffix_k_cache")->length, 128);

    int cascade_ops = 0;
    for (const auto& op : sp.suffix_compiled.ir.ops) {
        if (op.op == llmoo::OpType::CASCADE_GQA_ATTENTION) {
            ++cascade_ops;
            ASSERT_EQ(op.cache_refs.size(), 2u);
            EXPECT_EQ(op.cache_refs[0], "k_cache");
            EXPECT_EQ(op.cache_refs[1], "v_cache");
        }
    }
    EXPECT_EQ(cascade_ops, n_layer);

    const size_t kv_per_tok = static_cast<size_t>(n_layer) * 2u * 128u * 2u;
    EXPECT_EQ(sp.shared_prefix_kv_bytes, 1024u * kv_per_tok);
    EXPECT_EQ(sp.private_suffix_kv_bytes, 8u * 128u * kv_per_tok);
    EXPECT_EQ(sp.independent_kv_bytes, 8u * (1024u + 128u) * kv_per_tok);
    EXPECT_EQ(sp.saved_kv_bytes, 7u * 1024u * kv_per_tok);
    EXPECT_GT(sp.kv_savings_pct, 77.7);
    EXPECT_LT(sp.kv_savings_pct, 77.8);

    llmoo::ModelConfig q4;
    q4.arch = "qwen4_moe";
    q4.set("n_embd", 2048); q4.set("n_layer", 40); q4.set("n_head", 16); q4.set("n_head_kv", 2);
    q4.set("head_dim", 256); q4.set("n_vocab", 248320); q4.set("n_ctx", 4096); q4.set("hc_count", 4);
    q4.set("full_attention_interval", 4); q4.set("linear_conv_kernel_dim", 4);
    q4.set("linear_num_key_heads", 16); q4.set("linear_key_head_dim", 128);
    q4.set("linear_num_value_heads", 32); q4.set("linear_value_head_dim", 128);
    q4.set("indexer_head_dim", 128); q4.set("indexer_kv_heads", 1);
    q4.set("ple_layer_ids", std::vector<int>{2}); q4.set("ple_conv_kernel_size", 4); q4.set("ngram_size", 3);
    llmoo::ModelIR q4_ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen4_moe", q4, q4_ir));
    llmoo::TensorShapeMap q4_shapes;
    q4_shapes["language_model.model.embed_tokens.weight"] = {{2048, 248320}};
    q4_shapes["language_model.lm_head.weight"]            = {{2048, 248320}};
    llmoo::CompiledSharedPrefixIR q4_sp;
    ASSERT_TRUE(llmoo::compile_shared_prefix_ir(q4_ir, q4, q4_shapes, 8, 2048, 128, q4_sp, &err)) << err;
    EXPECT_FALSE(q4_sp.uses_cascade_attention);
    EXPECT_GT(q4_sp.saved_kv_bytes, 0u);
}

TEST(IrPassTest, TargetCapabilitiesAndFusionPass) {
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen2";
    cfg.set("n_embd", 896);
    cfg.set("n_ff", 4864);
    cfg.set("n_layer", 24);
    cfg.set("n_head", 14);
    cfg.set("n_head_kv", 2);
    cfg.set("n_vocab", 151936);
    cfg.set("n_ctx", 512);

    const int n_layer = cfg.get_int("n_layer");
    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen2", cfg, ir));

    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]  = {{896, 151936}};
    shapes["output_norm.weight"] = {{896}};
    shapes["output.weight"]      = {{896, 151936}};
    for (int l = 0; l < n_layer; ++l) {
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

    llmoo::TargetCapabilities cuda_caps;
    cuda_caps.target_name        = "CUDA(sm_61)";
    cuda_caps.supported_ops_mask = 0;
    cuda_caps.allow_op(llmoo::OpType::EMBEDDING);
    cuda_caps.allow_op(llmoo::OpType::RMS_NORM);
    cuda_caps.allow_op(llmoo::OpType::LINEAR);
    cuda_caps.allow_op(llmoo::OpType::ROPE_NEOX);
    cuda_caps.allow_op(llmoo::OpType::CACHE_APPEND);
    cuda_caps.allow_op(llmoo::OpType::GQA_ATTENTION);
    cuda_caps.allow_op(llmoo::OpType::SWIGLU);
    cuda_caps.allow_op(llmoo::OpType::RESIDUAL_ADD);
    cuda_caps.fuse_qkv            = true;
    cuda_caps.fuse_gate_up_swiglu = true;
    cuda_caps.fuse_rope_cache     = true;
    cuda_caps.fuse_residual_norm  = true;

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, cuda_caps, compiled, &err)) << err;

    int n_qkv = 0, n_gu = 0, n_rc = 0, n_rn = 0;
    for (const auto& st : compiled.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedQKV)          ++n_qkv;
        if (st.kind == llmoo::FusedStepKind::FusedGateUpSwiGLU) ++n_gu;
        if (st.kind == llmoo::FusedStepKind::FusedRopeCache)    ++n_rc;
        if (st.kind == llmoo::FusedStepKind::FusedResidualNorm) ++n_rn;
    }
    EXPECT_EQ(n_qkv, 24);
    EXPECT_EQ(n_gu, 24);
    EXPECT_EQ(n_rc, 24);
    EXPECT_EQ(n_rn, 48); // Pure SSA qwen2.oom also fuses final residual + output_norm!
    EXPECT_LT(compiled.exec_plan.size(), compiled.ir.ops.size());

    llmoo::ModelConfig q4;
    q4.arch = "qwen4_moe";
    q4.set("n_embd", 2048); q4.set("n_layer", 4); q4.set("n_head", 16); q4.set("n_head_kv", 2);
    q4.set("head_dim", 256); q4.set("n_vocab", 248320); q4.set("n_ctx", 512); q4.set("hc_count", 4);
    q4.set("full_attention_interval", 4); q4.set("linear_conv_kernel_dim", 4);
    q4.set("linear_num_key_heads", 16); q4.set("linear_key_head_dim", 128);
    q4.set("linear_num_value_heads", 32); q4.set("linear_value_head_dim", 128);
    q4.set("indexer_head_dim", 128); q4.set("indexer_kv_heads", 1);
    q4.set("ple_layer_ids", std::vector<int>{2}); q4.set("ple_conv_kernel_size", 4); q4.set("ngram_size", 3);
    llmoo::ModelIR q4_ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen4_moe", q4, q4_ir));
    llmoo::CompiledIR bad_compiled;
    err.clear();
    EXPECT_FALSE(llmoo::compile_ir(q4_ir, q4, {}, cuda_caps, bad_compiled, &err));
    EXPECT_NE(err.find("does not support op"), std::string::npos) << err;

    llmoo::GraphBuilder g("cascade_fallback");
    auto pk = g.cached_var("pk");
    auto pv = g.cached_var("pv");
    auto x  = g.var("x");
    auto k  = g.var("k");
    auto v  = g.var("v");
    auto o  = g.var("o");
    g.tokens >> llmoo::embedding("emb.weight") >> x;
    x >> llmoo::cache_append(pk) >> k;
    x >> llmoo::cache_append(pv) >> v;
    x >> llmoo::cascade_gqa_attention(pk, pv, k, v) >> o;
    o >> llmoo::linear("out.weight") >> g.logits;

    llmoo::ModelConfig scfg;
    scfg.arch = "cascade_fallback";
    scfg.set("n_embd", 64); scfg.set("n_vocab", 32); scfg.set("n_ctx", 128);
    llmoo::TensorShapeMap sshapes;
    sshapes["emb.weight"] = {{64, 32}};
    sshapes["out.weight"] = {{64, 32}};

    llmoo::CompiledIR lowered;
    err.clear();
    ASSERT_TRUE(llmoo::compile_ir(g.build(), scfg, sshapes, cuda_caps, lowered, &err)) << err;
    bool found_gqa = false, found_cascade = false;
    for (const auto& op : lowered.ir.ops) {
        if (op.op == llmoo::OpType::GQA_ATTENTION)         found_gqa = true;
        if (op.op == llmoo::OpType::CASCADE_GQA_ATTENTION) found_cascade = true;
    }
    EXPECT_TRUE(found_gqa);
    EXPECT_FALSE(found_cascade);
}

TEST(IrPassTest, VisionAndGemma4IrAndGeGluFusion) {
    llmoo::TargetCapabilities caps;
    caps.target_name        = "CUDA(sm_61+vision+gemma4)";
    caps.supported_ops_mask = 0;
    caps.allow_op(llmoo::OpType::EMBEDDING);
    caps.allow_op(llmoo::OpType::RMS_NORM);
    caps.allow_op(llmoo::OpType::LAYER_NORM);
    caps.allow_op(llmoo::OpType::LINEAR);
    caps.allow_op(llmoo::OpType::ROPE_NEOX);
    caps.allow_op(llmoo::OpType::CACHE_APPEND);
    caps.allow_op(llmoo::OpType::CACHE_RING);
    caps.allow_op(llmoo::OpType::GQA_ATTENTION);
    caps.allow_op(llmoo::OpType::BIDIR_ATTENTION);
    caps.allow_op(llmoo::OpType::SLICE_QKV);
    caps.allow_op(llmoo::OpType::REPEAT);
    caps.allow_op(llmoo::OpType::TANH);
    caps.allow_op(llmoo::OpType::SWIGLU);
    caps.allow_op(llmoo::OpType::GEGLU);
    caps.allow_op(llmoo::OpType::GELU);
    caps.allow_op(llmoo::OpType::RESIDUAL_ADD);
    caps.allow_op(llmoo::OpType::EW_MUL);
    caps.allow_op(llmoo::OpType::EW_ADD);
    caps.allow_op(llmoo::OpType::SCALE);
    caps.allow_op(llmoo::OpType::SLICE);
    caps.fuse_qkv            = true;
    caps.fuse_gate_up_swiglu = true;
    caps.fuse_gate_up_geglu  = true;
    caps.fuse_rope_cache     = true;
    caps.fuse_residual_norm  = true;

    llmoo::ModelConfig gcfg;
    gcfg.arch = "gemma4";
    gcfg.set("n_embd", 1536);
    gcfg.set("n_ff", 6144);
    gcfg.set("n_layer", 6);
    gcfg.set("n_head", 8);
    gcfg.set("n_head_kv", 1);
    gcfg.set("head_dim", 256);
    gcfg.set("n_vocab", 262144);
    gcfg.set("n_ctx", 1024);

    const int g_n_layer = gcfg.get_int("n_layer");
    llmoo::TensorShapeMap g4_shapes;
    g4_shapes["token_embd.weight"]  = {{1536, 262144}};
    g4_shapes["output_norm.weight"] = {{1536}};
    g4_shapes["output.weight"]      = {{1536, 262144}};
    for (int l = 0; l < g_n_layer; ++l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        g4_shapes[L("attn_norm.weight")]           = {{1536}};
        g4_shapes[L("attn_q.weight")]              = {{1536, 2048}};
        g4_shapes[L("attn_k.weight")]              = {{1536, 256}};
        g4_shapes[L("attn_v.weight")]              = {{1536, 256}};
        g4_shapes[L("attn_q_norm.weight")]         = {{256}};
        g4_shapes[L("attn_k_norm.weight")]         = {{256}};
        g4_shapes[L("attn_output.weight")]         = {{2048, 1536}};
        g4_shapes[L("post_attention_norm.weight")] = {{1536}};
        g4_shapes[L("ffn_norm.weight")]            = {{1536}};
        g4_shapes[L("ffn_gate.weight")]            = {{1536, 6144}};
        g4_shapes[L("ffn_up.weight")]              = {{1536, 6144}};
        g4_shapes[L("ffn_down.weight")]            = {{6144, 1536}};
        g4_shapes[L("post_ffw_norm.weight")]       = {{1536}};
    }

    llmoo::ModelIR g4_ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("gemma4", gcfg, g4_shapes, g4_ir));
    llmoo::CompiledIR g4_compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(g4_ir, gcfg, g4_shapes, caps, g4_compiled, &err)) << err;

    int n_geglu = 0, n_ring = 0, n_softcap = 0;
    for (const auto& st : g4_compiled.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedGateUpGeGLU) ++n_geglu;
    }
    for (const auto& op : g4_compiled.ir.ops) {
        if (op.op == llmoo::OpType::CACHE_RING) ++n_ring;
        if (op.op == llmoo::OpType::TANH)       ++n_softcap;
    }
    EXPECT_EQ(n_geglu, g_n_layer);
    EXPECT_GT(n_ring, 0);
    EXPECT_EQ(n_softcap, 1);
    EXPECT_LT(g4_compiled.exec_plan.size(), g4_compiled.ir.ops.size());

    llmoo::ModelConfig vcfg;
    vcfg.arch = "qwen_vision";
    vcfg.set("n_embd", 1152);
    vcfg.set("n_ff", 4304);
    vcfg.set("n_layer", 2);
    vcfg.set("n_head", 16);
    vcfg.set("head_dim", 72);
    vcfg.set("n_vocab", 2048);
    vcfg.set("n_ctx", 256);

    const int v_n_layer = vcfg.get_int("n_layer");
    llmoo::TensorShapeMap vis_shapes;
    vis_shapes["patch_embd.weight"]   = {{1152, 1152}};
    vis_shapes["v.patch_embd.weight"] = {{1152, 1152}};
    vis_shapes["v.post_ln.weight"]    = {{1152}};
    vis_shapes["mm.0.weight"]         = {{4608, 4608}};
    vis_shapes["mm.2.weight"]         = {{4608, 2048}};
    for (int l = 0; l < v_n_layer; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        vis_shapes[p + "ln1.weight"]      = {{1152}};
        vis_shapes[p + "attn_qkv.weight"] = {{1152, 3456}};
        vis_shapes[p + "attn_out.weight"] = {{1152, 1152}};
        vis_shapes[p + "ln2.weight"]      = {{1152}};
        vis_shapes[p + "ffn_up.weight"]   = {{1152, 4304}};
        vis_shapes[p + "ffn_down.weight"] = {{4304, 1152}};
    }

    llmoo::ModelIR vis_ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen_vision", vcfg, vis_shapes, vis_ir));
    llmoo::CompiledIR vis_compiled;
    err.clear();
    ASSERT_TRUE(llmoo::compile_ir(vis_ir, vcfg, vis_shapes, caps, vis_compiled, &err)) << err;

    llmoo::TargetCapabilities no_bidir = caps;
    no_bidir.supported_ops_mask &= ~(1ULL << static_cast<int>(llmoo::OpType::BIDIR_ATTENTION));
    llmoo::CompiledIR vis_bad;
    err.clear();
    EXPECT_FALSE(llmoo::compile_ir(vis_ir, vcfg, vis_shapes, no_bidir, vis_bad, &err));
    EXPECT_NE(err.find("does not support op"), std::string::npos) << err;
}

TEST(IrPassTest, IrV2SsaLivenessAndValidation) {
    llmoo::ModelConfig cfg;
    cfg.arch = "test_v2";
    cfg.set("n_embd", 64);
    cfg.set("n_vocab", 128);
    cfg.set("n_ctx", 32);

    llmoo::GraphBuilder g("test_v2");
    llmoo::Slot x = g.tokens >> llmoo::embedding("tok.weight");
    for (int i = 0; i < 6; ++i) {
        llmoo::Slot y = x >> llmoo::rmsnorm("norm.weight") >> llmoo::linear("proj.weight");
        x = x >> llmoo::ew_add(y);
    }
    x >> llmoo::linear("head.weight") >> llmoo::scale(1.0f / 30.0f) >> llmoo::tanh() >> llmoo::scale(30.0f) >> g.logits;

    llmoo::TensorShapeMap shapes;
    shapes["tok.weight"]  = {{64, 128}};
    shapes["norm.weight"] = {{64}};
    shapes["proj.weight"] = {{64, 64}};
    shapes["head.weight"] = {{64, 128}};

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, compiled, &err)) << err;
    EXPECT_EQ(compiled.op_shapes.size(), compiled.ir.ops.size());
    EXPECT_FALSE(compiled.phys_buf_dims.empty());
    EXPECT_LT(compiled.phys_buf_dims.size(), compiled.slot_feature_dims.size());

    llmoo::TensorShapeMap bad_shapes = shapes;
    bad_shapes["proj.weight"] = {{32, 64}};
    llmoo::CompiledIR bad_compiled;
    err.clear();
    EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, bad_shapes, bad_compiled, &err));
    EXPECT_NE(err.find("mismatch"), std::string::npos) << err;
}

TEST(IrPassTest, StrategyDrivenOptimizerPassesAndPostFusionLiveness) {
    llmoo::ModelConfig cfg;
    cfg.arch = "opt_test";
    cfg.set("n_embd", 64);
    cfg.set("n_ff", 128);
    cfg.set("n_head", 2);
    cfg.set("n_head_kv", 1);
    cfg.set("head_dim", 32);
    cfg.set("n_vocab", 32);
    cfg.set("n_ctx", 64);

    // 1. Test:
    //    - 4-way same-input LINEAR hoisting -> FusedParallelLinear (N=4)
    //    - Reversed up-before-gate FusedGateUpSwiGLU (order-independent!)
    //    - FusedRopeCache on CACHE_RING (SWA)
    //    - FusedResidualNorm on SSA EW_ADD + RMS_NORM (with add_one_weight=true)
    //    - Identity SCALE(1.0) elimination
    //    - Post-fusion Liveness allocates ZERO buffers for fused-away gate/up/rope temps
    llmoo::GraphBuilder g("opt_test");
    auto k_ring = g.cached_var("k_ring", 16, llmoo::DType::F16);
    auto v_ring = g.cached_var("v_ring", 16, llmoo::DType::F16);

    llmoo::Slot x = g.tokens >> llmoo::embedding("emb.weight") >> llmoo::scale(1.0f);
    g.for_each_layer(1, [&](int) {
        llmoo::Slot h  = x >> llmoo::rmsnorm("n0.weight");
        // 4 independent projections from h, separated by non-conflicting ops
        llmoo::Slot p0 = h >> llmoo::linear("p0.weight");
        llmoo::Slot p1 = h >> llmoo::linear("p1.weight");
        llmoo::Slot k  = p1 >> llmoo::rope_neox() >> llmoo::cache_ring(k_ring, 16);
        llmoo::Slot p2 = h >> llmoo::linear("p2.weight");
        llmoo::Slot p3 = h >> llmoo::linear("p3.weight");
        llmoo::Slot v  = p2 >> llmoo::cache_ring(v_ring, 16);
        llmoo::Slot o  = p0 >> llmoo::gqa_attention(k, v) >> llmoo::linear("wo.weight");
        llmoo::Slot o2 = o >> llmoo::ew_add(p3);
        // Pure SSA EW_ADD followed by add_one_weight RMSNorm
        x = x >> llmoo::ew_add(o2);
        llmoo::OpAttr add1;
        add1.add_one_weight = true;
        llmoo::Slot fh   = x >> llmoo::rmsnorm("n1.weight", add1);
        // Intentionally emit UP *before* GATE to test order-independent FusedGateUpSwiGLU!
        llmoo::Slot up   = fh >> llmoo::linear("up.weight");
        llmoo::Slot gate = fh >> llmoo::linear("gate.weight");
        llmoo::Slot ff   = up >> llmoo::swiglu(gate) >> llmoo::linear("down.weight");
        x = x >> llmoo::ew_add(ff);
    });
    x >> llmoo::linear("head.weight") >> g.logits;

    llmoo::TensorShapeMap shapes;
    shapes["emb.weight"]  = {{64, 32}};
    shapes["n0.weight"]   = {{64}};
    shapes["n1.weight"]   = {{64}};
    shapes["p0.weight"]   = {{64, 64}};
    shapes["p1.weight"]   = {{64, 32}};
    shapes["p2.weight"]   = {{64, 32}};
    shapes["p3.weight"]   = {{64, 64}};
    shapes["wo.weight"]   = {{64, 64}};
    shapes["up.weight"]   = {{64, 128}};
    shapes["gate.weight"] = {{64, 128}};
    shapes["down.weight"] = {{128, 64}};
    shapes["head.weight"] = {{64, 32}};

    llmoo::TargetCapabilities caps;
    caps.fuse_qkv             = true;
    caps.fuse_parallel_linear = true;
    caps.fuse_gate_up_swiglu  = true;
    caps.fuse_rope_cache      = true;
    caps.fuse_residual_norm   = true;
    caps.fuse_linear_residual = true;

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, caps, compiled, &err)) << err;

    int n_par4 = 0, n_gu = 0, n_rc_ring = 0, n_rn_ew = 0, n_lin_res = 0, n_scale = 0;
    for (const auto& op : compiled.ir.ops) {
        if (op.op == llmoo::OpType::SCALE) ++n_scale;
    }
    EXPECT_EQ(n_scale, 0); // Identity SCALE(1.0) eliminated!

    for (const auto& st : compiled.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedParallelLinear && (st.op_end - st.op_begin) == 4) {
            ++n_par4;
        }
        if (st.kind == llmoo::FusedStepKind::FusedGateUpSwiGLU) {
            ++n_gu;
            // Verify gate_op_idx and up_op_idx point to the exact reversed weights!
            ASSERT_GE(st.gate_op_idx, 0);
            ASSERT_GE(st.up_op_idx, 0);
            EXPECT_EQ(compiled.ir.ops[static_cast<size_t>(st.gate_op_idx)].weight, "gate.weight");
            EXPECT_EQ(compiled.ir.ops[static_cast<size_t>(st.up_op_idx)].weight, "up.weight");
            // Post-fusion Liveness: fused-away gate and up outputs must NOT be allocated in slot_to_phys_buf!
            const auto& g_out = compiled.ir.ops[static_cast<size_t>(st.gate_op_idx)].out;
            const auto& u_out = compiled.ir.ops[static_cast<size_t>(st.up_op_idx)].out;
            EXPECT_EQ(compiled.slot_to_phys_buf.count(g_out), 0u);
            EXPECT_EQ(compiled.slot_to_phys_buf.count(u_out), 0u);
        }
        if (st.kind == llmoo::FusedStepKind::FusedRopeCache &&
            compiled.ir.ops[static_cast<size_t>(st.op_begin + 1)].op == llmoo::OpType::CACHE_RING) {
            ++n_rc_ring;
            // Fused-away rope temp must NOT be allocated in slot_to_phys_buf!
            const auto& r_out = compiled.ir.ops[static_cast<size_t>(st.op_begin)].out;
            EXPECT_EQ(compiled.slot_to_phys_buf.count(r_out), 0u);
        }
        if (st.kind == llmoo::FusedStepKind::FusedResidualNorm &&
            compiled.ir.ops[static_cast<size_t>(st.op_begin)].op == llmoo::OpType::EW_ADD) {
            ++n_rn_ew;
            // In-place coalescing: EW_ADD out shares exact physical buffer ID with dying in0!
            const auto& r = compiled.ir.ops[static_cast<size_t>(st.op_begin)];
            ASSERT_TRUE(compiled.slot_to_phys_buf.count(r.in0));
            ASSERT_TRUE(compiled.slot_to_phys_buf.count(r.out));
            EXPECT_EQ(compiled.slot_to_phys_buf.at(r.in0), compiled.slot_to_phys_buf.at(r.out));
        }
        if (st.kind == llmoo::FusedStepKind::FusedLinearResidual) {
            ++n_lin_res;
        }
    }
    EXPECT_EQ(n_par4, 1);
    EXPECT_EQ(n_gu, 1);
    EXPECT_EQ(n_rc_ring, 1);
    EXPECT_EQ(n_rn_ew, 1);
    EXPECT_GE(n_lin_res, 1);
}

TEST(IrPassTest, ComputeScheduleControlsInCompileIr) {
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen2";
    cfg.set("n_embd", 64);
    cfg.set("n_ff", 128);
    cfg.set("n_layer", 2);
    cfg.set("n_head", 4);
    cfg.set("n_head_kv", 2);
    cfg.set("head_dim", 16);
    cfg.set("n_vocab", 32);
    cfg.set("n_ctx", 64);

    llmoo::ModelIR base_ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen2", cfg, base_ir));

    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]  = {{64, 32}};
    shapes["output_norm.weight"] = {{64}};
    shapes["output.weight"]      = {{64, 32}};
    for (int l = 0; l < 2; ++l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        shapes[L("attn_norm.weight")]   = {{64}};
        shapes[L("attn_q.weight")]      = {{64, 64}};
        shapes[L("attn_k.weight")]      = {{64, 32}};
        shapes[L("attn_v.weight")]      = {{64, 32}};
        shapes[L("attn_output.weight")] = {{64, 64}};
        shapes[L("ffn_norm.weight")]    = {{64}};
        shapes[L("ffn_gate.weight")]    = {{64, 128}};
        shapes[L("ffn_up.weight")]      = {{64, 128}};
        shapes[L("ffn_down.weight")]    = {{128, 64}};
    }

    llmoo::TargetCapabilities full_caps;
    full_caps.fuse_qkv             = true;
    full_caps.fuse_parallel_linear = true;
    full_caps.fuse_gate_up_swiglu  = true;
    full_caps.fuse_gate_up_geglu   = true;
    full_caps.fuse_residual_norm   = true;
    full_caps.fuse_rope_cache      = true;
    full_caps.fuse_linear_residual = true;
    full_caps.fuse_elem_chain      = true;

    // 1. Default baseline (F16 KV, prefill slice enabled, all fusions enabled)
    llmoo::CompiledIR comp_base;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(base_ir, cfg, shapes, full_caps, comp_base, &err)) << err;
    ASSERT_NE(comp_base.find_cache("k_cache"), nullptr);
    EXPECT_EQ(comp_base.find_cache("k_cache")->dtype, llmoo::DType::F16);
    EXPECT_GT(comp_base.prefill_last_token_slice_op, 0);

    auto count_proj_epilogue = [](const llmoo::CompiledIR& c, int& proj, int& epi) {
        proj = 0;
        epi  = 0;
        for (const auto& st : c.exec_plan) {
            if (st.kind == llmoo::FusedStepKind::FusedQKV ||
                st.kind == llmoo::FusedStepKind::FusedParallelLinear ||
                st.kind == llmoo::FusedStepKind::FusedGateUpSwiGLU ||
                st.kind == llmoo::FusedStepKind::FusedGateUpGeGLU) {
                ++proj;
            }
            if (st.kind == llmoo::FusedStepKind::FusedResidualNorm ||
                st.kind == llmoo::FusedStepKind::FusedRopeCache ||
                st.kind == llmoo::FusedStepKind::FusedLinearResidual ||
                st.kind == llmoo::FusedStepKind::FusedElemChain) {
                ++epi;
            }
        }
    };
    int base_proj = 0, base_epi = 0;
    count_proj_epilogue(comp_base, base_proj, base_epi);
    EXPECT_GT(base_proj, 0);
    EXPECT_GT(base_epi, 0);

    // 2. ComputeSchedule: kv_precision=F32, prefill_last_token_only=false,
    //    fuse_projections=false, fuse_epilogues=false, flash_attention=true(block_k=128)
    llmoo::ModelIR ir_sched = base_ir;
    ir_sched.compute_schedule.enabled                 = true;
    ir_sched.compute_schedule.kv_precision            = llmoo::DType::F32;
    ir_sched.compute_schedule.prefill_last_token_only = false;
    ir_sched.compute_schedule.fuse_projections        = false;
    ir_sched.compute_schedule.fuse_epilogues          = false;
    ir_sched.compute_schedule.flash_attention         = true;
    ir_sched.compute_schedule.attn_block_k            = 128;

    llmoo::CompiledIR comp_sched;
    ASSERT_TRUE(llmoo::compile_ir(ir_sched, cfg, shapes, full_caps, comp_sched, &err)) << err;
    ASSERT_NE(comp_sched.find_cache("k_cache"), nullptr);
    ASSERT_NE(comp_sched.find_cache("v_cache"), nullptr);
    EXPECT_EQ(comp_sched.find_cache("k_cache")->dtype, llmoo::DType::F32);
    EXPECT_EQ(comp_sched.find_cache("v_cache")->dtype, llmoo::DType::F32);
    EXPECT_EQ(comp_sched.total_cache_bytes, comp_base.total_cache_bytes * 2u);
    EXPECT_EQ(comp_sched.prefill_last_token_slice_op, -1);
    EXPECT_TRUE(comp_sched.slice_live_slots.empty());
    EXPECT_TRUE(comp_sched.compute_schedule.enabled);
    ASSERT_TRUE(comp_sched.compute_schedule.flash_attention.has_value());
    EXPECT_TRUE(*comp_sched.compute_schedule.flash_attention);
    EXPECT_EQ(comp_sched.compute_schedule.attn_block_k, 128);

    int sched_proj = 0, sched_epi = 0;
    count_proj_epilogue(comp_sched, sched_proj, sched_epi);
    EXPECT_EQ(sched_proj, 0);
    EXPECT_EQ(sched_epi, 0);

    // Verify X-Ray JSON and explain_ir_optimization report ComputeSchedule fields
    const std::string xray_str = llmoo::format_compiled_ir_xray_json(comp_sched);
    EXPECT_NE(xray_str.find("\"compute_schedule\""), std::string::npos) << xray_str;
    EXPECT_NE(xray_str.find("\"kv_precision\":\"f32\""), std::string::npos) << xray_str;
    EXPECT_NE(xray_str.find("\"attn_block_k\":128"), std::string::npos) << xray_str;

    const std::string explain = llmoo::explain_ir_optimization(comp_sched);
    EXPECT_NE(explain.find("Compute Schedule"), std::string::npos) << explain;
    EXPECT_NE(explain.find("kv_precision=f32"), std::string::npos) << explain;
    EXPECT_NE(explain.find("flash_attention=true (block_k=128)"), std::string::npos) << explain;

    // 3. ComputeSchedule can also ENABLE projections & epilogues on default (unfused) TargetCapabilities
    llmoo::ModelIR ir_enable = base_ir;
    ir_enable.compute_schedule.enabled          = true;
    ir_enable.compute_schedule.kv_precision     = llmoo::DType::BF16;
    ir_enable.compute_schedule.fuse_projections = true;
    ir_enable.compute_schedule.fuse_epilogues   = true;
    llmoo::TargetCapabilities minimal_caps; // fuse_qkv etc. default to false
    llmoo::CompiledIR comp_enable;
    ASSERT_TRUE(llmoo::compile_ir(ir_enable, cfg, shapes, minimal_caps, comp_enable, &err)) << err;
    EXPECT_EQ(comp_enable.find_cache("k_cache")->dtype, llmoo::DType::BF16);
    int en_proj = 0, en_epi = 0;
    count_proj_epilogue(comp_enable, en_proj, en_epi);
    EXPECT_GT(en_proj, 0);
    EXPECT_GT(en_epi, 0);
}
