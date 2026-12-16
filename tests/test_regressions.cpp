// FILE_PATH: /home/fakename/workspace/llmoo/tests/test_regressions.cpp
#include "llmoo/llmoo.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <string>
#include <vector>

namespace {

llmoo::TargetCapabilities make_full_caps() {
    llmoo::TargetCapabilities caps;
    caps.target_name        = "TestFullCaps";
    caps.supported_ops_mask = ~0ULL;
    caps.fuse_qkv            = true;
    caps.fuse_gate_up_swiglu = true;
    caps.fuse_gate_up_geglu  = true;
    caps.fuse_rope_cache     = true;
    caps.fuse_residual_norm  = true;
    return caps;
}

} // namespace

// 1. 回归：BIDIR_ATTENTION / SPATIAL_MERGE 必须阻断 prefill_last_token_slice，且 qwen_vision 末尾直连 logits 无冗余 SCALE 1.0
TEST(IrRegressionTest, VisionOpsBlockPrefillLastTokenSlice) {
    llmoo::ModelConfig vcfg;
    vcfg.arch     = "qwen_vision";
    vcfg.n_embd   = 1152;
    vcfg.n_ff     = 4304;
    vcfg.n_layer  = 2;
    vcfg.n_head   = 16;
    vcfg.head_dim = 72;
    vcfg.n_vocab  = 2048;
    vcfg.n_ctx    = 256;

    llmoo::TensorShapeMap shapes;
    shapes["v.patch_embd.weight"] = {{1152, 1152}};
    shapes["v.post_ln.weight"]    = {{1152}};
    shapes["mm.0.weight"]         = {{4608, 4608}};
    shapes["mm.2.weight"]         = {{4608, 2048}};
    for (int l = 0; l < vcfg.n_layer; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        shapes[p + "ln1.weight"]      = {{1152}};
        shapes[p + "attn_qkv.weight"] = {{1152, 3456}};
        shapes[p + "attn_out.weight"] = {{1152, 1152}};
        shapes[p + "ln2.weight"]      = {{1152}};
        shapes[p + "ffn_up.weight"]   = {{1152, 4304}};
        shapes[p + "ffn_down.weight"] = {{4304, 1152}};
    }

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen_vision", vcfg, shapes, ir));
    ASSERT_FALSE(ir.ops.empty());
    // 末算子应直接输出到 logits，而非通过 SCALE 1.0 重命名
    EXPECT_EQ(ir.ops.back().op, llmoo::OpType::LINEAR);
    EXPECT_EQ(ir.ops.back().out, "logits");

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(ir, vcfg, shapes, make_full_caps(), compiled, &err)) << err;
    // SPATIAL_MERGE 之后的 mm.0 / mm.2 属于后段，但 SPATIAL_MERGE 本身与之前的 BIDIR_ATTENTION 均不得被截断
    int spatial_merge_idx = -1;
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        if (compiled.ir.ops[i].op == llmoo::OpType::SPATIAL_MERGE) {
            spatial_merge_idx = static_cast<int>(i);
        }
    }
    ASSERT_GE(spatial_merge_idx, 0);
    if (compiled.prefill_last_token_slice_op >= 0) {
        EXPECT_GT(compiled.prefill_last_token_slice_op, spatial_merge_idx);
    }
}

// 2. 回归：FusedRopeCache 仅在 ROPE_NEOX 输出没有其他下游消费者时才可融合
TEST(IrRegressionTest, FusedRopeCacheRespectsExtraConsumers) {
    llmoo::ModelConfig cfg;
    cfg.arch      = "rope_test";
    cfg.n_embd    = 64;
    cfg.n_head    = 2;
    cfg.n_head_kv = 2;
    cfg.head_dim  = 32;
    cfg.n_vocab   = 32;
    cfg.n_ctx     = 64;

    llmoo::TensorShapeMap shapes;
    shapes["emb.weight"]  = {{64, 32}};
    shapes["head.weight"] = {{64, 32}};

    // Case A: 单消费者（仅被 CACHE_APPEND 消费）-> 应当融合为 FusedRopeCache
    {
        llmoo::GraphBuilder g("single_consumer");
        auto kc = g.cached_var("k_cache");
        auto x  = llmoo::ssa_embedding(g.tokens, "emb.weight");
        llmoo::OpAttr ra;
        ra.n_head   = 2;
        ra.head_dim = 32;
        auto rk = llmoo::ssa_rope_neox(x, ra);
        auto ka = llmoo::ssa_cache_append(rk, kc);
        auto out = llmoo::ssa_linear(ka, "head.weight");
        llmoo::ssa_logit_softcap(out, 30.0f, &g.logits);

        llmoo::CompiledIR compiled;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, make_full_caps(), compiled, &err)) << err;
        int fused_rc = 0;
        for (const auto& st : compiled.exec_plan) {
            if (st.kind == llmoo::FusedStepKind::FusedRopeCache) ++fused_rc;
        }
        EXPECT_EQ(fused_rc, 1);
    }

    // Case B: 多消费者（rk 同时被 CACHE_APPEND 与 EW_ADD 消费）-> 不得融合为 FusedRopeCache
    {
        llmoo::GraphBuilder g("multi_consumer");
        auto kc = g.cached_var("k_cache");
        auto x  = llmoo::ssa_embedding(g.tokens, "emb.weight");
        llmoo::OpAttr ra;
        ra.n_head   = 2;
        ra.head_dim = 32;
        auto rk  = llmoo::ssa_rope_neox(x, ra);
        auto ka  = llmoo::ssa_cache_append(rk, kc);
        auto mix = llmoo::ssa_ew_add(rk, ka);
        auto out = llmoo::ssa_linear(mix, "head.weight");
        llmoo::ssa_logit_softcap(out, 30.0f, &g.logits);

        llmoo::CompiledIR compiled;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, make_full_caps(), compiled, &err)) << err;
        int fused_rc = 0;
        for (const auto& st : compiled.exec_plan) {
            if (st.kind == llmoo::FusedStepKind::FusedRopeCache) ++fused_rc;
        }
        EXPECT_EQ(fused_rc, 0);
    }
}

// 3. 回归：FusedResidualNorm 必须跳过无权重参数的 RMS_NORM（如 Gemma 4 V-Norm）
TEST(IrRegressionTest, FusedResidualNormSkipsParameterlessRmsNorm) {
    llmoo::ModelConfig cfg;
    cfg.arch    = "paramless_norm";
    cfg.n_embd  = 64;
    cfg.n_vocab = 32;
    cfg.n_ctx   = 32;

    llmoo::GraphBuilder g("paramless_norm");
    auto x = g.var("x");
    auto h = g.var("h");
    auto y = g.var("y");
    g.tokens >> llmoo::embedding("emb.weight") >> x;
    x >> llmoo::linear("proj.weight") >> llmoo::residual_add(x);
    // 无权重 RMS_NORM，不应与上一条 RESIDUAL_ADD 融合成 FusedResidualNorm
    x >> llmoo::rmsnorm("") >> h;
    h >> llmoo::linear("head.weight") >> y;
    y >> llmoo::linear("out.weight") >> g.logits;

    llmoo::TensorShapeMap shapes;
    shapes["emb.weight"]  = {{64, 32}};
    shapes["proj.weight"] = {{64, 64}};
    shapes["head.weight"] = {{64, 64}};
    shapes["out.weight"]  = {{64, 32}};

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, make_full_caps(), compiled, &err)) << err;
    int fused_rn = 0;
    for (const auto& st : compiled.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedResidualNorm) ++fused_rn;
    }
    EXPECT_EQ(fused_rn, 0);
}

// 4. 回归：SLICE_QKV 必须校验输入维可被 3 整除，并正确推导 out 与 extra_outs 形状
TEST(IrRegressionTest, SliceQkvShapesAndDivisibleBy3Validation) {
    llmoo::ModelConfig cfg;
    cfg.arch      = "slice_qkv_test";
    cfg.input_dim = 96;
    cfg.n_embd    = 32;
    cfg.n_vocab   = 32;
    cfg.n_ctx     = 16;

    // 合法：96 / 3 = 32
    {
        llmoo::GraphBuilder g("ok_qkv");
        auto qkv = llmoo::ssa_slice_qkv(g.inputs);
        auto sum = llmoo::ssa_ew_add(llmoo::ssa_ew_add(qkv[0], qkv[1]), qkv[2]);
        llmoo::ssa_logit_softcap(sum, 10.0f, &g.logits);

        llmoo::CompiledIR compiled;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err)) << err;
        EXPECT_EQ(compiled.slot_feature_dims.at(qkv[0].name), 32);
        EXPECT_EQ(compiled.slot_feature_dims.at(qkv[1].name), 32);
        EXPECT_EQ(compiled.slot_feature_dims.at(qkv[2].name), 32);
    }

    // 非法：input_dim = 95 不能被 3 整除
    {
        llmoo::ModelConfig bad_cfg = cfg;
        bad_cfg.input_dim = 95;
        llmoo::GraphBuilder g("bad_qkv");
        auto qkv = llmoo::ssa_slice_qkv(g.inputs);
        llmoo::ssa_logit_softcap(qkv[0], 10.0f, &g.logits);

        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), bad_cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }
}

// 5. 回归：静态形状与缓存合法性校验拦截非法图
TEST(IrRegressionTest, StaticShapeValidationRejectsInvalidGraphs) {
    llmoo::ModelConfig cfg;
    cfg.arch      = "invalid_graphs";
    cfg.input_dim = 16;
    cfg.n_embd    = 16;
    cfg.n_vocab   = 16;
    cfg.n_ctx     = 32;

    // A. SLICE 越界
    {
        llmoo::GraphBuilder g("slice_oob");
        auto s = llmoo::ssa_slice_feat(g.inputs, 12, 8);
        llmoo::ssa_logit_softcap(s, 10.0f, &g.logits);
        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }

    // B. ROPE_NEOX 奇数 head_dim
    {
        llmoo::GraphBuilder g("odd_rope");
        llmoo::OpAttr ra;
        ra.n_head   = 2;
        ra.head_dim = 7;
        auto r = llmoo::ssa_rope_neox(g.inputs, ra);
        llmoo::ssa_logit_softcap(r, 10.0f, &g.logits);
        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }

    // C. 声明了却未使用的缓存
    {
        llmoo::GraphBuilder g("unused_cache");
        (void)g.cached_var("orphan_cache");
        llmoo::ssa_logit_softcap(g.inputs, 10.0f, &g.logits);
        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }
}

// 6. 回归：Gemma 4 E2B 完整 35 层拓扑（4:1 SWA/Global、15 独立 + 20 共享 KV、PLE、无参 V-Norm、attn_scale=1.0、rope_freqs.weight）
TEST(Gemma4RegressionTest, Full35LayerE2BTopologyAndScaling) {
    llmoo::ModelConfig cfg;
    cfg.arch                  = "gemma4";
    cfg.n_embd                = 1536;
    cfg.n_ff                  = 6144;
    cfg.n_layer               = 35;
    cfg.n_head                = 8;
    cfg.n_head_kv             = 1;
    cfg.head_dim              = 256;
    cfg.n_vocab               = 262144;
    cfg.n_ctx                 = 1024;
    cfg.ple_embed_dim         = 256;

    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]           = {{1536, 262144}};
    shapes["output_norm.weight"]          = {{1536}};
    shapes["rope_freqs.weight"]           = {{256}};
    shapes["per_layer_token_embd.weight"] = {{35 * 256, 262144}};
    shapes["per_layer_model_proj.weight"] = {{1536, 35 * 256}};
    shapes["per_layer_proj_norm.weight"]  = {{256}};

    for (int l = 0; l < cfg.n_layer; ++l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        const bool is_global = ((l + 1) % 5 == 0);
        const int hd         = is_global ? 512 : 256;
        const int q_dim      = cfg.n_head * hd;
        const int kv_dim     = cfg.n_head_kv * hd;
        const bool is_shared = (l >= 15);

        shapes[L("attn_norm.weight")]           = {{1536}};
        shapes[L("attn_q.weight")]              = {{1536, q_dim}};
        shapes[L("attn_q_norm.weight")]         = {{hd}};
        if (!is_shared) {
            shapes[L("attn_k.weight")]      = {{1536, kv_dim}};
            shapes[L("attn_k_norm.weight")] = {{hd}};
            if (!is_global) {
                shapes[L("attn_v.weight")] = {{1536, kv_dim}};
            }
        }
        shapes[L("attn_output.weight")]         = {{q_dim, 1536}};
        shapes[L("post_attention_norm.weight")] = {{1536}};
        shapes[L("ffn_norm.weight")]            = {{1536}};
        shapes[L("ffn_gate.weight")]            = {{1536, 6144}};
        shapes[L("ffn_up.weight")]              = {{1536, 6144}};
        shapes[L("ffn_down.weight")]            = {{6144, 1536}};
        shapes[L("post_ffw_norm.weight")]       = {{1536}};
        shapes[L("inp_gate.weight")]            = {{1536, 256}};
        shapes[L("proj.weight")]                = {{256, 1536}};
        shapes[L("post_norm.weight")]           = {{1536}};
        shapes[L("layer_output_scale.weight")]  = {{1}};
    }

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("gemma4", cfg, shapes, ir));

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, make_full_caps(), compiled, &err)) << err;

    int n_geglu = 0;
    for (const auto& st : compiled.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedGateUpGeGLU) ++n_geglu;
    }
    EXPECT_EQ(n_geglu, 35);

    int n_paramless_vnorm = 0;
    int n_global_rope_freqs = 0;
    int n_gqa_scale_1 = 0;
    int n_softcap = 0;
    bool found_embd_sqrt_scale = false;
    const float expected_embd_scale = std::sqrt(1536.0f);

    for (const auto& op : compiled.ir.ops) {
        if (op.op == llmoo::OpType::RMS_NORM && op.weight.empty()) {
            ++n_paramless_vnorm;
        }
        if (op.op == llmoo::OpType::ROPE_NEOX && !op.weight.empty() &&
            op.weight.find("rope_freqs.weight") != std::string::npos) {
            ++n_global_rope_freqs;
        }
        if (op.op == llmoo::OpType::GQA_ATTENTION) {
            if (std::fabs(op.attr.scale - 1.0f) < 1e-6f) ++n_gqa_scale_1;
        }
        if (op.op == llmoo::OpType::LOGIT_SOFTCAP) {
            ++n_softcap;
            EXPECT_NEAR(op.attr.softcap, 30.0f, 1e-5f);
        }
        if (op.op == llmoo::OpType::SCALE && std::fabs(op.attr.scale - expected_embd_scale) < 1e-3f) {
            found_embd_sqrt_scale = true;
        }
    }

    EXPECT_EQ(n_paramless_vnorm, 15);    // 15 层非共享 KV 层各 1 次无参 V-Norm
    EXPECT_GT(n_global_rope_freqs, 0);   // Global 层携带 rope_freqs.weight
    EXPECT_EQ(n_gqa_scale_1, 35);        // Gemma 4 注意力 scale 固定为 1.0f
    EXPECT_EQ(n_softcap, 1);
    EXPECT_TRUE(found_embd_sqrt_scale);
}

// 7. 回归：Gemma 4 SPM-style BPE 分词（即便词表含单字符 Ġ 也正确识别为 SPM、自动加 <bos> 且不重复、支持 ▁ 合并与 <0xXX> 字节回退）
TEST(TokenizerRegressionTest, Gemma4SpmBpeWithU2581AndByteFallback) {
    llmoo::VocabData vocab;
    vocab.bos_id = 2;
    vocab.eos_id = 106;
    // 构造小型 Gemma 4 SPM 词表，特意包含单字符 Ġ ("\xc4\xa0") 检验识别不被干扰
    vocab.tokens = {
        "<pad>",           // 0
        "<eos>",           // 1
        "<bos>",           // 2 (ctrl)
        "\xe2\x96\x81",    // 3: ▁
        "T",               // 4
        "h",               // 5
        "e",               // 6
        "Th",              // 7
        "The",             // 8
        "\xe2\x96\x81the", // 9: ▁the (SPM 标志)
        "\xc4\xa0",        // 10: Ġ (Gemma 4 262k 词表里确实存在该字符)
        "<0xFE>",          // 11: 字节回退 token
        "\xe2\x96\x81The"  // 12: ▁The
    };
    vocab.token_types = {3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 6, 1};
    vocab.merges = {
        "T h",
        "Th e",
        "\xe2\x96\x81 The"
    };

    llmoo::ByteBpeTokenizer tok;
    tok.init(vocab);

    // A. 普通文本自动添加 <bos> 且不丢空格，▁ 正常合并
    auto ids = tok.encode(llmoo::String("The"));
    ASSERT_FALSE(ids.empty());
    EXPECT_EQ(ids.front(), 2); // <bos>
    // "The" 经合并后为 [2, 8]
    EXPECT_EQ(ids, (std::vector<int32_t>{2, 8}));

    // B. 显式以 <bos> 开头时不重复添加 <bos>
    auto ids_with_bos = tok.encode(llmoo::String("<bos>The"));
    EXPECT_EQ(ids_with_bos, (std::vector<int32_t>{2, 8}));

    // C. 前导空格映射为 ▁ 并参与合并，解码后还原为空格
    auto ids_space = tok.encode(llmoo::String(" The"));
    EXPECT_EQ(ids_space, (std::vector<int32_t>{2, 12}));
    EXPECT_EQ(std::string(tok.decode_token(12).c_str()), " The");

    // D. 未知字节通过 <0xFE> 回退编码并能无损解码
    std::string raw_byte(1, static_cast<char>(0xFE));
    auto ids_fb = tok.encode(llmoo::String(raw_byte));
    EXPECT_EQ(ids_fb, (std::vector<int32_t>{2, 11}));
    EXPECT_EQ(std::string(tok.decode_token(11).c_str()), raw_byte);
}

// 8. 回归：GPT-2 / Qwen2 字节级 BPE 路径不受 Gemma 4 SPM 改动影响
TEST(TokenizerRegressionTest, Gpt2Qwen2ByteBpeUnaffected) {
    llmoo::VocabData vocab;
    vocab.bos_id = 0;
    vocab.eos_id = 1;
    vocab.tokens = {
        "<|endoftext|>", // 0
        "<|im_end|>",    // 1
        "<|im_start|>",  // 2
        "\xc4\xa0the",   // 3: Ġthe (GPT-2/Qwen2 标志)
        "h",             // 4
        "i",             // 5
        "hi"             // 6
    };
    vocab.token_types = {3, 3, 3, 1, 1, 1, 1};
    vocab.merges      = {"h i"};

    llmoo::ByteBpeTokenizer tok;
    tok.init(vocab);

    auto ids = tok.encode(llmoo::String("<|im_start|>hi<|im_end|>"));
    EXPECT_EQ(ids, (std::vector<int32_t>{2, 6, 1}));
}

#if defined(LLMOO_BACKEND_CPU) || defined(LLMOO_BACKEND_CUDA)
// 9. 回归：CPU / CUDA 后端 GEGLU / EW_MUL / EW_ADD / SCALE / SLICE / LOGIT_SOFTCAP 数值精度 + 同后端切换 CompiledIR
TEST(BackendRegressionTest, ElemwiseGeGluSoftcapSliceAndIrSwitch) {
    auto backend = llmoo::create_backend();
    ASSERT_NE(backend, nullptr);

    // IR #1: inputs(8) -> slice(0,4) as gate, slice(4,4) as up -> GEGLU -> scale(2.0) -> ew_add(gate) -> ew_mul(up) -> softcap(30.0)
    llmoo::ModelConfig cfg;
    cfg.arch      = "reg_ops_1";
    cfg.input_dim = 8;
    cfg.n_embd    = 8;
    cfg.n_vocab   = 4;
    cfg.n_ctx     = 8;

    llmoo::GraphBuilder g1("reg_ops_1");
    auto gate = llmoo::ssa_slice_feat(g1.inputs, 0, 4);
    auto up   = llmoo::ssa_slice_feat(g1.inputs, 4, 4);
    auto act  = llmoo::ssa_geglu(gate, up);
    auto sc   = llmoo::ssa_scale(act, 2.0f);
    auto add  = llmoo::ssa_ew_add(sc, gate);
    auto mul  = llmoo::ssa_ew_mul(add, up);
    llmoo::ssa_logit_softcap(mul, 30.0f, &g1.logits);

    llmoo::ModelIR ir1 = g1.build();
    llmoo::TensorShapeMap shapes1;
    ASSERT_TRUE(backend->init_empty(cfg, ir1, 42, shapes1));

    llmoo::CompiledIR comp1;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(ir1, cfg, shapes1, comp1, &err)) << err;

    const std::vector<float> input = {
        0.5f, -1.0f, 1.5f, 0.0f,   // gate
        2.0f,  0.5f, -1.0f, 3.0f   // up
    };
    std::vector<float> out1;
    ASSERT_TRUE(backend->forward_batch(comp1, input, 1, out1));
    ASSERT_EQ(out1.size(), 4u);

    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (int i = 0; i < 4; ++i) {
        const float g = input[static_cast<size_t>(i)];
        const float u = input[static_cast<size_t>(i + 4)];
        const float gelu = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g)));
        const float ref  = 30.0f * std::tanh(((gelu * u * 2.0f + g) * u) / 30.0f);
        EXPECT_NEAR(out1[static_cast<size_t>(i)], ref, 1e-4f) << "idx=" << i;
    }

    // IR #2: 同一 backend 实例切换至不同 slot 布局的新 CompiledIR（验证 CUDA slot_bufs 缓存失效修复）
    llmoo::GraphBuilder g2("reg_ops_2");
    auto sl2 = llmoo::ssa_slice_feat(g2.inputs, 2, 4);
    auto sc2 = llmoo::ssa_scale(sl2, 3.0f);
    llmoo::ssa_logit_softcap(sc2, 10.0f, &g2.logits);

    llmoo::CompiledIR comp2;
    err.clear();
    ASSERT_TRUE(llmoo::compile_ir(g2.build(), cfg, shapes1, comp2, &err)) << err;

    std::vector<float> out2;
    ASSERT_TRUE(backend->forward_batch(comp2, input, 1, out2));
    ASSERT_EQ(out2.size(), 4u);
    for (int i = 0; i < 4; ++i) {
        const float v   = input[static_cast<size_t>(i + 2)];
        const float ref = 10.0f * std::tanh((v * 3.0f) / 10.0f);
        EXPECT_NEAR(out2[static_cast<size_t>(i)], ref, 1e-4f) << "idx=" << i;
    }
}
#endif
