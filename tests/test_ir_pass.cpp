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

static void test_qwen4_moe_ir_and_tiktoken() {
    llmoo::ModelConfig cfg;
    cfg.arch                         = "qwen4_moe";
    cfg.n_embd                       = 2048;
    cfg.n_layer                      = 40;
    cfg.n_head                       = 16;
    cfg.n_head_kv                    = 2;
    cfg.head_dim                     = 256;
    cfg.n_vocab                      = 248320;
    cfg.n_ctx                        = 1024;
    cfg.full_attention_interval      = 4;
    cfg.linear_conv_kernel_dim       = 4;
    cfg.linear_num_key_heads         = 16;
    cfg.linear_key_head_dim          = 128;
    cfg.linear_num_value_heads       = 32;
    cfg.linear_value_head_dim        = 128;
    cfg.indexer_budget               = 2048;
    cfg.indexer_compress_ratio       = 4;
    cfg.indexer_head_dim             = 128;
    cfg.indexer_n_heads              = 4;
    cfg.indexer_kv_heads             = 1;
    cfg.hc_count                     = 4;
    cfg.hc_lowrank                   = 256;
    cfg.num_experts                  = 256;
    cfg.num_experts_per_tok          = 8;
    cfg.moe_intermediate_size        = 512;
    cfg.shared_expert_intermediate_size = 512;
    cfg.ple_layer_ids                = {2};
    cfg.ple_embed_dim                = 2048;
    cfg.ple_conv_kernel_size         = 4;
    cfg.ngram_size                   = 3;

    llmoo::ModelIR ir;
    LLMOO_CHECK(llmoo::ArchRegistry::instance().build("qwen4_moe", cfg, ir));

    llmoo::TensorShapeMap shapes;
    shapes["language_model.model.embed_tokens.weight"] = {{2048, 248320}};
    shapes["language_model.lm_head.weight"]            = {{2048, 248320}};

    llmoo::CompiledIR compiled;
    std::string err;
    LLMOO_CHECK(llmoo::compile_ir(ir, cfg, shapes, compiled, &err));
    LLMOO_CHECK(compiled.caches.size() == 7);

    const auto* kc   = compiled.find_cache("k_cache");
    const auto* ssm  = compiled.find_cache("ssm_state");
    const auto* conv = compiled.find_cache("ssm_conv");
    const auto* plec = compiled.find_cache("ple_conv");
    LLMOO_CHECK(kc && ssm && conv && plec);
    LLMOO_CHECK(kc->length == 1024 && kc->feature_dim == 512 && kc->dtype == llmoo::DType::BF16);
    LLMOO_CHECK(ssm->length == 1 && ssm->feature_dim == 32 * 128 * 128 && ssm->dtype == llmoo::DType::F32);
    LLMOO_CHECK(conv->length == 3 && conv->feature_dim == 8192);
    LLMOO_CHECK(plec->length == 9 && plec->feature_dim == 8192);
    LLMOO_CHECK(compiled.prefill_last_token_slice_op > 0);
    std::printf("[PASS] test_qwen4_moe_ir_and_tiktoken (caches=%zu, slice_op=%d)\n",
                compiled.caches.size(), compiled.prefill_last_token_slice_op);

    // 若本机存在 Qwen4 tiktoken.model，同时校验与官方 tiktoken 逐 token 精确一致
    const std::string q4_dir = "/Users/suremoon/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp";
    llmoo::ByteBpeTokenizer tok;
    if (tok.load_tiktoken(q4_dir)) {
        auto ids_en = tok.encode(llmoo::String("The capital of France is"));
        auto ids_zh = tok.encode(llmoo::String("你好，请介绍一下北京"));
        auto ids_sp = tok.encode(llmoo::String("<|im_start|>user\nHi<|im_end|>\n"));
        const std::vector<int32_t> exp_en = {760, 6511, 314, 9338, 369};
        const std::vector<int32_t> exp_zh = {109266, 3709, 96220, 113552, 98116};
        const std::vector<int32_t> exp_sp = {248045, 846, 198, 12675, 248046, 198};
        LLMOO_CHECK(ids_en == exp_en);
        LLMOO_CHECK(ids_zh == exp_zh);
        LLMOO_CHECK(ids_sp == exp_sp);
        std::printf("[PASS] test_qwen4_tiktoken_exact_parity (EN + ZH + Special tokens 100%% match)\n");
    }
}

static void test_shared_prefix_ir_compilation() {
    llmoo::ModelConfig cfg;
    cfg.arch      = "qwen2";
    cfg.n_embd    = 896;
    cfg.n_ff      = 4864;
    cfg.n_layer   = 24;
    cfg.n_head    = 14;
    cfg.n_head_kv = 2;
    cfg.n_vocab   = 151936;
    cfg.n_ctx     = 4096;

    llmoo::ModelIR ir;
    LLMOO_CHECK(llmoo::ArchRegistry::instance().build("qwen2", cfg, ir));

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

    // B=8 请求共享 P=1024 前缀、各自 S_cap=128 后缀容量：
    // 传统独立 KV = 8 * (1024 + 128) = 9216 token-slots
    // 同头共享 KV = 1 * 1024 + 8 * 128 = 2048 token-slots -> 精确节省 7168/9216 = 77.78%！
    llmoo::CompiledSharedPrefixIR sp;
    std::string err;
    LLMOO_CHECK(llmoo::compile_shared_prefix_ir(ir, cfg, shapes, 8, 1024, 128, sp, &err));
    LLMOO_CHECK(sp.uses_cascade_attention);
    LLMOO_CHECK(sp.prefix_compiled.find_cache("k_cache")->length == 1024);
    LLMOO_CHECK(sp.suffix_compiled.find_cache("suffix_k_cache")->length == 128);

    int cascade_ops = 0;
    for (const auto& op : sp.suffix_compiled.ir.ops) {
        if (op.op == llmoo::OpType::CASCADE_GQA_ATTENTION) {
            ++cascade_ops;
            LLMOO_CHECK(op.cache_refs.size() == 2);
            LLMOO_CHECK(op.cache_refs[0] == "k_cache" && op.cache_refs[1] == "v_cache");
        }
    }
    LLMOO_CHECK(cascade_ops == cfg.n_layer);

    const size_t kv_per_tok = static_cast<size_t>(cfg.n_layer) * 2u * 128u * 2u; // 24 layers * (K+V) * 128 * F16
    LLMOO_CHECK(sp.shared_prefix_kv_bytes == 1024u * kv_per_tok);
    LLMOO_CHECK(sp.private_suffix_kv_bytes == 8u * 128u * kv_per_tok);
    LLMOO_CHECK(sp.independent_kv_bytes == 8u * (1024u + 128u) * kv_per_tok);
    LLMOO_CHECK(sp.saved_kv_bytes == 7u * 1024u * kv_per_tok);
    LLMOO_CHECK(sp.kv_savings_pct > 77.7 && sp.kv_savings_pct < 77.8);

    std::printf("[PASS] test_shared_prefix_ir_compilation (cascade_ops=%d, saved=%.2f%% = %.2f MB)\n",
                cascade_ops, sp.kv_savings_pct,
                static_cast<double>(sp.saved_kv_bytes) / (1024.0 * 1024.0));

    // 同时验证混合 SSM+QSA 架构 (Qwen4) 的同头多请求 IR 推导：
    // Append 类 QSA KV 共享 1 份，Ring/Set 类 GDN/PLE 固定状态自动按 B 份独立计入
    llmoo::ModelConfig q4;
    q4.arch = "qwen4_moe";
    q4.n_embd = 2048; q4.n_layer = 40; q4.n_head = 16; q4.n_head_kv = 2; q4.head_dim = 256; q4.n_vocab = 248320;
    q4.n_ctx = 4096; q4.hc_count = 4; q4.full_attention_interval = 4;
    q4.linear_conv_kernel_dim = 4; q4.linear_num_key_heads = 16; q4.linear_key_head_dim = 128;
    q4.linear_num_value_heads = 32; q4.linear_value_head_dim = 128;
    q4.indexer_head_dim = 128; q4.indexer_kv_heads = 1;
    q4.ple_layer_ids = {2}; q4.ple_conv_kernel_size = 4; q4.ngram_size = 3;
    llmoo::ModelIR q4_ir;
    LLMOO_CHECK(llmoo::ArchRegistry::instance().build("qwen4_moe", q4, q4_ir));
    llmoo::TensorShapeMap q4_shapes;
    q4_shapes["language_model.model.embed_tokens.weight"] = {{2048, 248320}};
    q4_shapes["language_model.lm_head.weight"]            = {{2048, 248320}};
    llmoo::CompiledSharedPrefixIR q4_sp;
    LLMOO_CHECK(llmoo::compile_shared_prefix_ir(q4_ir, q4, q4_shapes, 8, 2048, 128, q4_sp, &err));
    LLMOO_CHECK(!q4_sp.uses_cascade_attention);
    LLMOO_CHECK(q4_sp.saved_kv_bytes > 0);
    std::printf("[PASS] test_qwen4_hybrid_shared_prefix_ir (saved=%.2f%% = %.2f MB)\n",
                q4_sp.kv_savings_pct,
                static_cast<double>(q4_sp.saved_kv_bytes) / (1024.0 * 1024.0));
}

static void test_target_capabilities_and_fusion_pass() {
    // 1. 验证朴素 qwen2 IR 在开启融合能力的目标上自动生成 FusedQKV / FusedGateUpSwiGLU / FusedRopeCache / FusedResidualNorm
    llmoo::ModelConfig cfg;
    cfg.arch      = "qwen2";
    cfg.n_embd    = 896;
    cfg.n_ff      = 4864;
    cfg.n_layer   = 24;
    cfg.n_head    = 14;
    cfg.n_head_kv = 2;
    cfg.n_vocab   = 151936;
    cfg.n_ctx     = 512;

    llmoo::ModelIR ir;
    LLMOO_CHECK(llmoo::ArchRegistry::instance().build("qwen2", cfg, ir));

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

    llmoo::TargetCapabilities cuda_caps;
    cuda_caps.target_name         = "CUDA(sm_61)";
    cuda_caps.supported_ops_mask  = 0;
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
    LLMOO_CHECK(llmoo::compile_ir(ir, cfg, shapes, cuda_caps, compiled, &err));

    int n_qkv = 0, n_gu = 0, n_rc = 0, n_rn = 0;
    for (const auto& st : compiled.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedQKV)          ++n_qkv;
        if (st.kind == llmoo::FusedStepKind::FusedGateUpSwiGLU) ++n_gu;
        if (st.kind == llmoo::FusedStepKind::FusedRopeCache)    ++n_rc;
        if (st.kind == llmoo::FusedStepKind::FusedResidualNorm) ++n_rn;
    }
    LLMOO_CHECK(n_qkv == 24);
    LLMOO_CHECK(n_gu  == 24);
    LLMOO_CHECK(n_rc  == 24);
    LLMOO_CHECK(n_rn  == 47); // 24 处 attn_out+ffn_norm + 23 处跨层 ffn_down+next_attn_norm（末层 output_norm 为原地写 x 不融合）
    LLMOO_CHECK(compiled.exec_plan.size() < compiled.ir.ops.size());

    // 2. 验证不支持算子在编译期即被拦截（如在仅支持 Qwen2 的 CUDA 能力集上编译 Qwen4）
    llmoo::ModelConfig q4;
    q4.arch = "qwen4_moe";
    q4.n_embd = 2048; q4.n_layer = 4; q4.n_head = 16; q4.n_head_kv = 2; q4.head_dim = 256;
    q4.n_vocab = 248320; q4.n_ctx = 512; q4.hc_count = 4; q4.full_attention_interval = 4;
    q4.linear_conv_kernel_dim = 4; q4.linear_num_key_heads = 16; q4.linear_key_head_dim = 128;
    q4.linear_num_value_heads = 32; q4.linear_value_head_dim = 128;
    q4.indexer_head_dim = 128; q4.indexer_kv_heads = 1;
    q4.ple_layer_ids = {2}; q4.ple_conv_kernel_size = 4; q4.ngram_size = 3;
    llmoo::ModelIR q4_ir;
    LLMOO_CHECK(llmoo::ArchRegistry::instance().build("qwen4_moe", q4, q4_ir));
    llmoo::CompiledIR bad_compiled;
    err.clear();
    LLMOO_CHECK(!llmoo::compile_ir(q4_ir, q4, {}, cuda_caps, bad_compiled, &err));
    LLMOO_CHECK(err.find("does not support op") != std::string::npos);

    // 3. 验证 CASCADE_GQA_ATTENTION 在不支持级联注意力但支持 GQA_ATTENTION 的目标上自动降级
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
    scfg.arch = "cascade_fallback"; scfg.n_embd = 64; scfg.n_vocab = 32; scfg.n_ctx = 128;
    llmoo::TensorShapeMap sshapes;
    sshapes["emb.weight"] = {{64, 32}};
    sshapes["out.weight"] = {{64, 32}};

    llmoo::CompiledIR lowered;
    LLMOO_CHECK(llmoo::compile_ir(g.build(), scfg, sshapes, cuda_caps, lowered, &err));
    bool found_gqa = false, found_cascade = false;
    for (const auto& op : lowered.ir.ops) {
        if (op.op == llmoo::OpType::GQA_ATTENTION)         found_gqa = true;
        if (op.op == llmoo::OpType::CASCADE_GQA_ATTENTION) found_cascade = true;
    }
    LLMOO_CHECK(found_gqa && !found_cascade);

    std::printf("[PASS] test_target_capabilities_and_fusion_pass (ops %zu -> %zu fused steps: QKV=%d, GU=%d, RC=%d, RN=%d)\n",
                compiled.ir.ops.size(), compiled.exec_plan.size(), n_qkv, n_gu, n_rc, n_rn);
}

static void test_vision_and_gemma4_ir_and_geglu_fusion() {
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
    caps.allow_op(llmoo::OpType::SPATIAL_MERGE);
    caps.allow_op(llmoo::OpType::LOGIT_SOFTCAP);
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

    // 1. 验证 Gemma 4 IR 编译与 FusedGateUpGeGLU + CACHE_RING + LOGIT_SOFTCAP
    llmoo::ModelConfig gcfg;
    gcfg.arch      = "gemma4";
    gcfg.n_embd    = 1536;
    gcfg.n_ff      = 6144;
    gcfg.n_layer   = 6;
    gcfg.n_head    = 8;
    gcfg.n_head_kv = 1;
    gcfg.head_dim  = 256;
    gcfg.n_vocab   = 262144;
    gcfg.n_ctx     = 1024;

    llmoo::TensorShapeMap g4_shapes;
    g4_shapes["token_embd.weight"]  = {{1536, 262144}};
    g4_shapes["output_norm.weight"] = {{1536}};
    g4_shapes["output.weight"]      = {{1536, 262144}};
    for (int l = 0; l < gcfg.n_layer; ++l) {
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
    LLMOO_CHECK(llmoo::ArchRegistry::instance().build("gemma4", gcfg, g4_shapes, g4_ir));
    llmoo::CompiledIR g4_compiled;
    std::string err;
    if (!llmoo::compile_ir(g4_ir, gcfg, g4_shapes, caps, g4_compiled, &err)) {
        std::fprintf(stderr, "[DEBUG] gemma4 compile_ir failed: %s\n", err.c_str());
    }
    LLMOO_CHECK(err.empty());

    int n_geglu = 0, n_ring = 0, n_softcap = 0;
    for (const auto& st : g4_compiled.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedGateUpGeGLU) ++n_geglu;
    }
    for (const auto& op : g4_compiled.ir.ops) {
        if (op.op == llmoo::OpType::CACHE_RING)    ++n_ring;
        if (op.op == llmoo::OpType::LOGIT_SOFTCAP) ++n_softcap;
    }
    LLMOO_CHECK(n_geglu == gcfg.n_layer);
    LLMOO_CHECK(n_ring > 0);
    LLMOO_CHECK(n_softcap == 1);
    LLMOO_CHECK(g4_compiled.exec_plan.size() < g4_compiled.ir.ops.size());

    // 2. 验证 Qwen Vision IR 编译与缺少 BIDIR_ATTENTION 时的编译期拦截
    llmoo::ModelConfig vcfg;
    vcfg.arch     = "qwen_vision";
    vcfg.n_embd   = 1152;
    vcfg.n_ff     = 4304;
    vcfg.n_layer  = 2;
    vcfg.n_head   = 16;
    vcfg.head_dim = 72;
    vcfg.n_vocab  = 2048;
    vcfg.n_ctx    = 256;

    llmoo::TensorShapeMap vis_shapes;
    vis_shapes["patch_embd.weight"]   = {{1152, 1152}};
    vis_shapes["v.patch_embd.weight"] = {{1152, 1152}};
    vis_shapes["v.post_ln.weight"]    = {{1152}};
    vis_shapes["mm.0.weight"]         = {{4608, 4608}};
    vis_shapes["mm.2.weight"]         = {{4608, 2048}};
    for (int l = 0; l < vcfg.n_layer; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        vis_shapes[p + "ln1.weight"]      = {{1152}};
        vis_shapes[p + "attn_qkv.weight"] = {{1152, 3456}};
        vis_shapes[p + "attn_out.weight"] = {{1152, 1152}};
        vis_shapes[p + "ln2.weight"]      = {{1152}};
        vis_shapes[p + "ffn_up.weight"]   = {{1152, 4304}};
        vis_shapes[p + "ffn_down.weight"] = {{4304, 1152}};
    }

    llmoo::ModelIR vis_ir;
    LLMOO_CHECK(llmoo::ArchRegistry::instance().build("qwen_vision", vcfg, vis_shapes, vis_ir));
    llmoo::CompiledIR vis_compiled;
    err.clear();
    if (!llmoo::compile_ir(vis_ir, vcfg, vis_shapes, caps, vis_compiled, &err)) {
        std::fprintf(stderr, "[DEBUG] qwen_vision compile_ir failed: %s\n", err.c_str());
    }
    LLMOO_CHECK(err.empty());

    llmoo::TargetCapabilities no_bidir = caps;
    no_bidir.supported_ops_mask &= ~(1ULL << static_cast<int>(llmoo::OpType::BIDIR_ATTENTION));
    llmoo::CompiledIR vis_bad;
    err.clear();
    LLMOO_CHECK(!llmoo::compile_ir(vis_ir, vcfg, vis_shapes, no_bidir, vis_bad, &err));
    LLMOO_CHECK(err.find("does not support op") != std::string::npos);

    std::printf("[PASS] test_vision_and_gemma4_ir_and_geglu_fusion (gemma4 ops %zu -> %zu steps, FusedGeGLU=%d, ring=%d; vision ops %zu)\n",
                g4_compiled.ir.ops.size(), g4_compiled.exec_plan.size(), n_geglu, n_ring, vis_compiled.ir.ops.size());
}

static void test_ir_v2_ssa_liveness_and_validation() {
    llmoo::ModelConfig cfg;
    cfg.arch   = "test_v2";
    cfg.n_embd = 64;
    cfg.n_vocab = 128;
    cfg.n_ctx   = 32;

    llmoo::GraphBuilder g("test_v2");
    llmoo::Slot x = llmoo::ssa_embedding(g.tokens, "tok.weight");
    for (int i = 0; i < 6; ++i) {
        llmoo::Slot h = llmoo::ssa_rmsnorm(x, "norm.weight");
        llmoo::Slot y = llmoo::ssa_linear(h, "proj.weight");
        x = llmoo::ssa_ew_add(x, y);
    }
    llmoo::ssa_logit_softcap(llmoo::ssa_linear(x, "head.weight"), 30.0f, &g.logits);

    llmoo::TensorShapeMap shapes;
    shapes["tok.weight"]  = {{64, 128}};
    shapes["norm.weight"] = {{64}};
    shapes["proj.weight"] = {{64, 64}};
    shapes["head.weight"] = {{64, 128}};

    llmoo::CompiledIR compiled;
    std::string err;
    LLMOO_CHECK(llmoo::compile_ir(g.build(), cfg, shapes, compiled, &err));
    LLMOO_CHECK(err.empty());
    LLMOO_CHECK(compiled.op_shapes.size() == compiled.ir.ops.size());
    LLMOO_CHECK(!compiled.phys_buf_dims.empty());
    LLMOO_CHECK(compiled.phys_buf_dims.size() < compiled.slot_feature_dims.size());

    // 编译期拦截维度错配
    llmoo::TensorShapeMap bad_shapes = shapes;
    bad_shapes["proj.weight"] = {{32, 64}};
    llmoo::CompiledIR bad_compiled;
    err.clear();
    LLMOO_CHECK(!llmoo::compile_ir(g.build(), cfg, bad_shapes, bad_compiled, &err));
    LLMOO_CHECK(err.find("mismatch") != std::string::npos);

    std::printf("[PASS] test_ir_v2_ssa_liveness_and_validation (slots=%zu -> phys_bufs=%zu)\n",
                compiled.slot_feature_dims.size(), compiled.phys_buf_dims.size());
}

int main() {
    test_qwen2_kv_cache_resolution();
    test_generic_non_kv_caches();
    test_undeclared_cache_rejected();
    test_qwen4_moe_ir_and_tiktoken();
    test_shared_prefix_ir_compilation();
    test_target_capabilities_and_fusion_pass();
    test_vision_and_gemma4_ir_and_geglu_fusion();
    test_ir_v2_ssa_liveness_and_validation();
    std::printf("All IR pass tests passed!\n");
    return 0;
}
