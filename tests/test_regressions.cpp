// FILE_PATH: /home/fakename/workspace/llmoo/tests/test_regressions.cpp
#include "llmoo/llmoo.hpp"
#include "llmoo/server/chat_template.hpp"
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
    vcfg.arch = "qwen_vision";
    vcfg.set("n_embd", 1152);
    vcfg.set("n_ff", 4304);
    vcfg.set("n_layer", 2);
    vcfg.set("n_head", 16);
    vcfg.set("head_dim", 72);
    vcfg.set("n_vocab", 2048);
    vcfg.set("n_ctx", 256);

    const int n_layer = vcfg.get_int("n_layer");
    llmoo::TensorShapeMap shapes;
    shapes["v.patch_embd.weight"] = {{1152, 1152}};
    shapes["v.post_ln.weight"]    = {{1152}};
    shapes["mm.0.weight"]         = {{4608, 4608}};
    shapes["mm.2.weight"]         = {{4608, 2048}};
    for (int l = 0; l < n_layer; ++l) {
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
    EXPECT_EQ(ir.ops.back().op, llmoo::OpType::LINEAR);
    EXPECT_EQ(ir.ops.back().out, "logits");

    llmoo::CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(ir, vcfg, shapes, make_full_caps(), compiled, &err)) << err;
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
    cfg.arch = "rope_test";
    cfg.set("n_embd", 64);
    cfg.set("n_head", 2);
    cfg.set("n_head_kv", 2);
    cfg.set("head_dim", 32);
    cfg.set("n_vocab", 32);
    cfg.set("n_ctx", 64);

    llmoo::TensorShapeMap shapes;
    shapes["emb.weight"]  = {{64, 32}};
    shapes["head.weight"] = {{64, 32}};

    {
        llmoo::GraphBuilder g("single_consumer");
        auto kc = g.cached_var("k_cache");
        llmoo::OpAttr ra;
        ra.n_head   = 2;
        ra.head_dim = 32;
        g.tokens >> llmoo::embedding("emb.weight") >> llmoo::rope_neox(ra)
                 >> llmoo::cache_append(kc) >> llmoo::linear("head.weight")
                 >> llmoo::logit_softcap(30.0f) >> g.logits;

        llmoo::CompiledIR compiled;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, make_full_caps(), compiled, &err)) << err;
        int fused_rc = 0;
        for (const auto& st : compiled.exec_plan) {
            if (st.kind == llmoo::FusedStepKind::FusedRopeCache) ++fused_rc;
        }
        EXPECT_EQ(fused_rc, 1);
    }

    {
        llmoo::GraphBuilder g("multi_consumer");
        auto kc = g.cached_var("k_cache");
        llmoo::OpAttr ra;
        ra.n_head   = 2;
        ra.head_dim = 32;
        llmoo::Slot rk = g.tokens >> llmoo::embedding("emb.weight") >> llmoo::rope_neox(ra);
        llmoo::Slot ka = rk >> llmoo::cache_append(kc);
        rk >> llmoo::ew_add(ka) >> llmoo::linear("head.weight")
           >> llmoo::logit_softcap(30.0f) >> g.logits;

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
    cfg.arch = "paramless_norm";
    cfg.set("n_embd", 64);
    cfg.set("n_vocab", 32);
    cfg.set("n_ctx", 32);

    llmoo::GraphBuilder g("paramless_norm");
    auto x = g.var("x");
    auto h = g.var("h");
    auto y = g.var("y");
    g.tokens >> llmoo::embedding("emb.weight") >> x;
    x >> llmoo::linear("proj.weight") >> llmoo::residual_add(x);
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
    cfg.arch = "slice_qkv_test";
    cfg.set("input_dim", 96);
    cfg.set("n_embd", 32);
    cfg.set("n_vocab", 32);
    cfg.set("n_ctx", 16);

    {
        llmoo::GraphBuilder g("ok_qkv");
        llmoo::Slot k = g.temp_var(), v = g.temp_var();
        llmoo::Slot q = g.inputs >> llmoo::slice_qkv(k, v);
        q >> llmoo::ew_add(k) >> llmoo::ew_add(v) >> llmoo::logit_softcap(10.0f) >> g.logits;

        llmoo::CompiledIR compiled;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err)) << err;
        EXPECT_EQ(compiled.slot_feature_dims.at(q.name), 32);
        EXPECT_EQ(compiled.slot_feature_dims.at(k.name), 32);
        EXPECT_EQ(compiled.slot_feature_dims.at(v.name), 32);
    }

    {
        llmoo::ModelConfig bad_cfg = cfg;
        bad_cfg.set("input_dim", 95);
        llmoo::GraphBuilder g("bad_qkv");
        llmoo::Slot k = g.temp_var(), v = g.temp_var();
        g.inputs >> llmoo::slice_qkv(k, v) >> llmoo::logit_softcap(10.0f) >> g.logits;

        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), bad_cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }
}

// 5. 回归：静态形状与缓存合法性校验拦截非法图
TEST(IrRegressionTest, StaticShapeValidationRejectsInvalidGraphs) {
    llmoo::ModelConfig cfg;
    cfg.arch = "invalid_graphs";
    cfg.set("input_dim", 16);
    cfg.set("n_embd", 16);
    cfg.set("n_vocab", 16);
    cfg.set("n_ctx", 32);

    {
        llmoo::GraphBuilder g("slice_oob");
        g.inputs >> llmoo::slice_feat(12, 8) >> llmoo::logit_softcap(10.0f) >> g.logits;
        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }

    {
        llmoo::GraphBuilder g("odd_rope");
        llmoo::OpAttr ra;
        ra.n_head   = 2;
        ra.head_dim = 7;
        g.inputs >> llmoo::rope_neox(ra) >> llmoo::logit_softcap(10.0f) >> g.logits;
        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }

    {
        llmoo::GraphBuilder g("unused_cache");
        (void)g.cached_var("orphan_cache");
        g.inputs >> llmoo::logit_softcap(10.0f) >> g.logits;
        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }
}

// 6. 回归：Gemma 4 E2B 完整 35 层拓扑
TEST(Gemma4RegressionTest, Full35LayerE2BTopologyAndScaling) {
    llmoo::ModelConfig cfg;
    cfg.arch = "gemma4";
    cfg.set("n_embd", 1536);
    cfg.set("n_ff", 6144);
    cfg.set("n_layer", 35);
    cfg.set("n_head", 8);
    cfg.set("n_head_kv", 1);
    cfg.set("head_dim", 256);
    cfg.set("n_vocab", 262144);
    cfg.set("n_ctx", 1024);
    cfg.set("ple_embed_dim", 256);

    const int n_layer   = cfg.get_int("n_layer");
    const int n_head    = cfg.get_int("n_head");
    const int n_head_kv = cfg.get_int("n_head_kv");

    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]           = {{1536, 262144}};
    shapes["output_norm.weight"]          = {{1536}};
    shapes["rope_freqs.weight"]           = {{256}};
    shapes["per_layer_token_embd.weight"] = {{35 * 256, 262144}};
    shapes["per_layer_model_proj.weight"] = {{1536, 35 * 256}};
    shapes["per_layer_proj_norm.weight"]  = {{256}};

    for (int l = 0; l < n_layer; ++l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        const bool is_global = ((l + 1) % 5 == 0);
        const int hd         = is_global ? 512 : 256;
        const int q_dim      = n_head * hd;
        const int kv_dim     = n_head_kv * hd;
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

    EXPECT_EQ(n_paramless_vnorm, 15);
    EXPECT_GT(n_global_rope_freqs, 0);
    EXPECT_EQ(n_gqa_scale_1, 35);
    EXPECT_EQ(n_softcap, 1);
    EXPECT_TRUE(found_embd_sqrt_scale);
}

// 7. 回归：Gemma 4 SPM-style BPE 分词
TEST(TokenizerRegressionTest, Gemma4SpmBpeWithU2581AndByteFallback) {
    llmoo::VocabData vocab;
    vocab.bos_id = 2;
    vocab.eos_id = 106;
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
        "\xc4\xa0",        // 10: Ġ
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

    auto ids = tok.encode(llmoo::String("The"));
    ASSERT_FALSE(ids.empty());
    EXPECT_EQ(ids.front(), 2);
    EXPECT_EQ(ids, (std::vector<int32_t>{2, 8}));

    auto ids_with_bos = tok.encode(llmoo::String("<bos>The"));
    EXPECT_EQ(ids_with_bos, (std::vector<int32_t>{2, 8}));

    auto ids_space = tok.encode(llmoo::String(" The"));
    EXPECT_EQ(ids_space, (std::vector<int32_t>{2, 12}));
    EXPECT_EQ(std::string(tok.decode_token(12).c_str()), " The");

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
        "\xc4\xa0the",   // 3: Ġthe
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

#if defined(LLMOO_BACKEND_CPU) || defined(LLMOO_BACKEND_CUDA) || defined(LLMOO_BACKEND_WGPU)
// 9. 回归：CPU / CUDA 后端 GEGLU / EW_MUL / EW_ADD / SCALE / SLICE / LOGIT_SOFTCAP 数值精度 + 同后端切换 CompiledIR
TEST(BackendRegressionTest, ElemwiseGeGluSoftcapSliceAndIrSwitch) {
    auto backend = llmoo::create_backend();
    ASSERT_NE(backend, nullptr);

    llmoo::ModelConfig cfg;
    cfg.arch = "reg_ops_1";
    cfg.set("input_dim", 8);
    cfg.set("n_embd", 8);
    cfg.set("n_vocab", 4);
    cfg.set("n_ctx", 8);

    llmoo::GraphBuilder g1("reg_ops_1");
    llmoo::Slot gate = g1.inputs >> llmoo::slice_feat(0, 4);
    llmoo::Slot up   = g1.inputs >> llmoo::slice_feat(4, 4);
    up >> llmoo::geglu(gate) >> llmoo::scale(2.0f) >> llmoo::ew_add(gate) >> llmoo::ew_mul(up)
       >> llmoo::logit_softcap(30.0f) >> g1.logits;

    llmoo::ModelIR ir1 = g1.build();
    llmoo::TensorShapeMap shapes1;
    ASSERT_TRUE(backend->init_empty(cfg, {}, 42, shapes1));

    llmoo::CompiledIR comp1;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(ir1, cfg, shapes1, comp1, &err)) << err;

    const std::vector<float> input = {
        0.5f, -1.0f, 1.5f, 0.0f,
        2.0f,  0.5f, -1.0f, 3.0f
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

    llmoo::GraphBuilder g2("reg_ops_2");
    g2.inputs >> llmoo::slice_feat(2, 4) >> llmoo::scale(3.0f)
              >> llmoo::logit_softcap(10.0f) >> g2.logits;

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

// 10. 回归：量化 dtype 精确字节核算、无偏配置归一化与物理墙 Roofline 计算
TEST(CoreRooflineTest, ExactQuantBytesUnbiasedConfigAndPhysicalWall) {
    EXPECT_EQ(llmoo::dtype_nbytes(llmoo::DType::Q8_0, 32), 34u);
    EXPECT_EQ(llmoo::dtype_nbytes(llmoo::DType::Q4_0, 32), 18u);
    EXPECT_EQ(llmoo::dtype_nbytes(llmoo::DType::Q4_K, 256), 144u);
    EXPECT_EQ(llmoo::dtype_nbytes(llmoo::DType::Q6_K, 256), 210u);
    EXPECT_EQ(llmoo::dtype_nbytes(llmoo::DType::F16, 128), 256u);

    // 非 Qwen 模型缺失 rope_base/bos/eos 时不得硬编码为 Qwen2 的 1000000 / 151643 / 151645
    llmoo::ModelConfig lcfg;
    lcfg.set("general.architecture", "llama");
    lcfg.set("llama.vocab_size", 32000);
    llmoo::normalize_gguf_config(lcfg, 512);
    EXPECT_NEAR(lcfg.get_float("rope_base"), 10000.0f, 1e-3f);
    EXPECT_EQ(lcfg.get_int("bos_id"), -1);
    EXPECT_EQ(lcfg.get_int("eos_id"), -1);

    // 物理墙计算：Qwen2.5-0.5B Q8_0 on NVIDIA L4 (265 GB/s sustained, 485 TOP/s)
    llmoo::ModelConfig qcfg;
    qcfg.arch = "qwen2";
    qcfg.set("n_embd", 896); qcfg.set("n_ff", 4864); qcfg.set("n_layer", 24);
    qcfg.set("n_head", 14);  qcfg.set("n_head_kv", 2); qcfg.set("n_vocab", 151936); qcfg.set("n_ctx", 1024);

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen2", qcfg, ir));
    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]  = {{896, 151936}, llmoo::DType::Q8_0};
    shapes["output_norm.weight"] = {{896}, llmoo::DType::F32};
    shapes["output.weight"]      = {{896, 151936}, llmoo::DType::Q8_0};
    for (int l = 0; l < 24; ++l) {
        auto L = [&](const char* s) { return llmoo::GraphBuilder::layer_name(l, s); };
        shapes[L("attn_norm.weight")]   = {{896}, llmoo::DType::F32};
        shapes[L("attn_q.weight")]      = {{896, 896}, llmoo::DType::Q8_0};
        shapes[L("attn_k.weight")]      = {{896, 128}, llmoo::DType::Q8_0};
        shapes[L("attn_v.weight")]      = {{896, 128}, llmoo::DType::Q8_0};
        shapes[L("attn_output.weight")] = {{896, 896}, llmoo::DType::Q8_0};
        shapes[L("ffn_norm.weight")]    = {{896}, llmoo::DType::F32};
        shapes[L("ffn_gate.weight")]    = {{896, 4864}, llmoo::DType::Q8_0};
        shapes[L("ffn_up.weight")]      = {{896, 4864}, llmoo::DType::Q8_0};
        shapes[L("ffn_down.weight")]    = {{4864, 896}, llmoo::DType::Q8_0};
    }
    llmoo::CompiledIR comp;
    ASSERT_TRUE(llmoo::compile_ir(ir, qcfg, shapes, comp));
    llmoo::HardwareSpec l4{"NVIDIA L4", 300.0, 265.0, 485.0, 58, 24ULL << 30};
    auto rf = llmoo::compute_physical_wall(comp, qcfg, shapes, l4, 512, 64);
    EXPECT_GT(rf.active_weight_bytes_per_tok, 500u * 1024u * 1024u);
    EXPECT_LT(rf.active_weight_bytes_per_tok, 560u * 1024u * 1024u);
    EXPECT_GT(rf.decode_bw_wall_tps, 470.0);
    EXPECT_LT(rf.decode_bw_wall_tps, 540.0);
    EXPECT_GT(rf.prefill_roofline_tps, 50000.0);
}

TEST(TokenizerRegressionTest, HfTokenizerJsonAndDynamicChatTemplates) {
    // 1. Dynamic model-family chat templates across all 6 families
    std::vector<llmoo::ChatMessage> msgs = {{"system", "Be concise."}, {"user", "Hello!"}};
    EXPECT_NE(llmoo::format_model_chat_prompt("qwen3", msgs).find("<|im_start|>assistant\n"), std::string::npos);
    EXPECT_NE(llmoo::format_model_chat_prompt("gemma4", msgs).find("<start_of_turn>model\n"), std::string::npos);
    EXPECT_NE(llmoo::format_model_chat_prompt("llama4", msgs).find("<|start_header_id|>assistant<|end_header_id|>"), std::string::npos);
    EXPECT_NE(llmoo::format_model_chat_prompt("mistral", msgs).find("[INST]"), std::string::npos);
    EXPECT_NE(llmoo::format_model_chat_prompt("deepseek_v3", msgs).find("Assistant"), std::string::npos);
    EXPECT_NE(llmoo::format_model_chat_prompt("hunyuan_v1_dense", msgs).find("<|startoftext|>"), std::string::npos);

    // 2. Real local HF tokenizer.json round-trip tests (HY-MT1.5-7B-8bit & Qwen3.5-27B-6bit)
    const char* kLocalDirs[] = {
        "/Users/suremoon/.omlx/models/mlx-community/HY-MT1.5-7B-8bit",
        "/Users/suremoon/.omlx/models/mlx-community/Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit",
    };
    for (const char* dir : kLocalDirs) {
        llmoo::ByteBpeTokenizer tok;
        if (tok.load_hf_tokenizer_json(dir)) {
            const std::string sample = "Hello world, 你好世界 2026!";
            auto ids = tok.encode(llmoo::String(sample));
            EXPECT_FALSE(ids.empty()) << dir;
            std::string decoded;
            for (int32_t id : ids) decoded += tok.decode_token(id).c_str();
            EXPECT_EQ(decoded, sample) << "Round-trip mismatch for " << dir;
        }
    }
}

// 11. 回归：全后端 (CPU / GGML / MLX) 统一支持 Transformer 推理与 Vision 算子 (EMBEDDING/RMS_NORM+add_one/ROPE/CACHE/GQA/SWIGLU/SLICE_QKV/BIDIR/SPATIAL_MERGE)
TEST(BackendRegressionTest, UnifiedBackendsExecuteTransformerAndVisionOps) {
    // 1) Tiny Qwen2 Transformer prefill + decode via embedded qwen2.oom on active backend
    {
        llmoo::ModelConfig qcfg;
        qcfg.arch = "qwen2";
        qcfg.set("n_embd", 32);
        qcfg.set("n_ff", 64);
        qcfg.set("n_layer", 2);
        qcfg.set("n_head", 4);
        qcfg.set("n_head_kv", 2);
        qcfg.set("head_dim", 8);
        qcfg.set("n_vocab", 16);
        qcfg.set("n_ctx", 32);

        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(qcfg, 42));
        std::vector<float> logits;
        ASSERT_TRUE(m.forward_tokens({1, 2, 3}, 0, logits));
        ASSERT_EQ(logits.size(), 16u);
        for (float v : logits) {
            ASSERT_TRUE(std::isfinite(v));
        }
        std::vector<float> logits_dec;
        ASSERT_TRUE(m.forward_tokens({4}, 3, logits_dec));
        ASSERT_EQ(logits_dec.size(), 16u);
        for (float v : logits_dec) {
            ASSERT_TRUE(std::isfinite(v));
        }
    }

    // 2) Tiny Vision block (LAYER_NORM + SLICE_QKV + BIDIR_ATTENTION + SPATIAL_MERGE + add_one RMS_NORM)
    {
        auto backend = llmoo::create_backend();
        ASSERT_NE(backend, nullptr);

        llmoo::ModelConfig vcfg;
        vcfg.arch = "tiny_vision_ops";
        vcfg.set("input_dim", 16);
        vcfg.set("n_embd", 16);
        vcfg.set("n_head", 2);
        vcfg.set("head_dim", 8);
        vcfg.set("n_vocab", 8);
        vcfg.set("n_ctx", 16);

        llmoo::GraphBuilder g("tiny_vision_ops");
        llmoo::OpAttr ln_a;
        ln_a.eps = 1e-5f;
        llmoo::Slot h = g.inputs >> llmoo::layernorm("ln.weight", "ln.bias", ln_a);
        llmoo::Slot qkv = h >> llmoo::linear("qkv.weight");
        llmoo::Slot k = g.temp_var(), v = g.temp_var();
        llmoo::Slot q = qkv >> llmoo::slice_qkv(k, v);
        llmoo::OpAttr ba;
        ba.n_head = 2; ba.head_dim = 8;
        llmoo::Slot ao = q >> llmoo::bidir_attention(k, v, ba);
        llmoo::OpAttr rn_a;
        rn_a.add_one_weight = true;
        rn_a.eps = 1e-6f;
        ao >> llmoo::ew_add(h)
           >> llmoo::sigmoid()
           >> llmoo::rmsnorm("rn.weight", rn_a)
           >> llmoo::spatial_merge()
           >> llmoo::linear("head.weight")
           >> g.logits;

        std::vector<llmoo::ParamSpec> specs = {
            {"ln.weight",   {16},     llmoo::DType::F32, llmoo::InitType::Ones},
            {"ln.bias",     {16},     llmoo::DType::F32, llmoo::InitType::Zeros},
            {"qkv.weight",  {16, 48}, llmoo::DType::F32, llmoo::InitType::HeNormal},
            {"rn.weight",   {16},     llmoo::DType::F32, llmoo::InitType::Zeros},
            {"head.weight", {64, 8},  llmoo::DType::F32, llmoo::InitType::HeNormal},
        };
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend->init_empty(vcfg, specs, 7, shapes));

        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), vcfg, shapes, backend->capabilities(), comp, &err)) << err;
        ASSERT_TRUE(backend->init_caches(comp));

        std::vector<float> inp(4 * 16, 0.25f);
        for (size_t i = 0; i < inp.size(); ++i) inp[i] = 0.1f * static_cast<float>((i % 7) - 3);
        std::vector<float> out;
        ASSERT_TRUE(backend->forward_batch(comp, inp, 4, out));
        ASSERT_EQ(out.size(), 8u);
        for (float val : out) {
            ASSERT_TRUE(std::isfinite(val));
        }
    }
}
