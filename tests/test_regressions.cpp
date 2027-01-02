// FILE_PATH: /home/fakename/workspace/llmoo/tests/test_regressions.cpp
#include "llmoo/llmoo.hpp"
#include "llmoo/backend/safetensors_quant_pack.hpp"
#include "llmoo/core/json.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/ir/dp_compiler.hpp"
#include "llmoo/model/compiled_runner.hpp"
#include "llmoo/model/model.hpp"
#include "llmoo/server/chat_template.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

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
        if (compiled.ir.ops[i].op == llmoo::OpType::REPEAT &&
            compiled.ir.ops[i].attr.reshape_dim == 4 * 1152) {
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
                 >> llmoo::scale(1.0f / 30.0f) >> llmoo::tanh() >> llmoo::scale(30.0f) >> g.logits;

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
           >> llmoo::scale(1.0f / 30.0f) >> llmoo::tanh() >> llmoo::scale(30.0f) >> g.logits;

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
        q >> llmoo::ew_add(k) >> llmoo::ew_add(v) >> llmoo::tanh() >> g.logits;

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
        g.inputs >> llmoo::slice_qkv(k, v) >> llmoo::tanh() >> g.logits;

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
        g.inputs >> llmoo::slice_feat(12, 8) >> llmoo::tanh() >> g.logits;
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
        g.inputs >> llmoo::rope_neox(ra) >> llmoo::tanh() >> g.logits;
        llmoo::CompiledIR compiled;
        std::string err;
        EXPECT_FALSE(llmoo::compile_ir(g.build(), cfg, {}, compiled, &err));
        EXPECT_FALSE(err.empty());
    }

    {
        llmoo::GraphBuilder g("unused_cache");
        (void)g.cached_var("orphan_cache");
        g.inputs >> llmoo::tanh() >> g.logits;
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
    bool found_softcap_inv = false;
    bool found_softcap_mul = false;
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
        if (op.op == llmoo::OpType::TANH) {
            ++n_softcap;
        }
        if (op.op == llmoo::OpType::SCALE && std::fabs(op.attr.scale - (1.0f / 30.0f)) < 1e-5f) {
            found_softcap_inv = true;
        }
        if (op.op == llmoo::OpType::SCALE && std::fabs(op.attr.scale - 30.0f) < 1e-5f) {
            found_softcap_mul = true;
        }
        if (op.op == llmoo::OpType::SCALE && std::fabs(op.attr.scale - expected_embd_scale) < 1e-3f) {
            found_embd_sqrt_scale = true;
        }
    }

    EXPECT_EQ(n_paramless_vnorm, 15);
    EXPECT_GT(n_global_rope_freqs, 0);
    EXPECT_EQ(n_gqa_scale_1, 35);
    EXPECT_EQ(n_softcap, 1);
    EXPECT_TRUE(found_softcap_inv);
    EXPECT_TRUE(found_softcap_mul);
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
       >> llmoo::scale(1.0f / 30.0f) >> llmoo::tanh() >> llmoo::scale(30.0f) >> g1.logits;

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
              >> llmoo::scale(0.1f) >> llmoo::tanh() >> llmoo::scale(10.0f) >> g2.logits;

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

// 11. 回归：全后端 (WGPU / MLX / CPU) 统一支持 Transformer 推理与 Vision 算子 (EMBEDDING/RMS_NORM+add_one/ROPE/CACHE/GQA/SWIGLU/SLICE_QKV/BIDIR/SPATIAL_MERGE)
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
           >> llmoo::reshape(4 * 16)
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

// 13. 回归：Gemma-4 跨层共享 KV（layers 0..2 写 SWA+Global KV，layers 3..5 仅读共享 KV + PLE）
// 必须在 layer 3 之前触发 prefill_last_token_slice_op，且在 L < sliding_window 与 L > sliding_window
// 两种场景下，跨 CPU / MLX / WebGPU 后端与 prefill_last_token_only=false 的预填充末 token logits 及
// 下一步自回归 decode logits 误差均 < 1e-4！
TEST(IrRegressionTest, Gemma4SharedKvPrefillLastTokenSliceParity) {
    auto build_gemma4_shared_kv_model = [](int sliding_window, uint32_t seed) -> llmoo::io::ParsedModel {
        constexpr int D       = 32;
        constexpr int FF      = 64;
        constexpr int NL      = 6;
        constexpr int NH      = 2;
        constexpr int NKV     = 1;
        constexpr int HD_SWA  = 16;  // < 512 => SWA layer in arch/gemma4.oom
        constexpr int HD_GLO  = 512; // >= 512 => Global layer in arch/gemma4.oom
        constexpr int VOCAB   = 64;
        constexpr int PLE_DIM = 8;

        llmoo::io::ParsedModel pm;
        pm.format   = llmoo::io::ModelFileFormat::Safetensors;
        pm.cfg.arch = "gemma4";
        pm.cfg.set("arch", "gemma4");
        pm.cfg.set("n_embd", D);
        pm.cfg.set("n_ff", FF);
        pm.cfg.set("n_layer", NL);
        pm.cfg.set("n_head", NH);
        pm.cfg.set("n_head_kv", NKV);
        pm.cfg.set("head_dim", HD_SWA);
        pm.cfg.set("n_vocab", VOCAB);
        pm.cfg.set("n_ctx", 64);
        pm.cfg.set("sliding_window", sliding_window);
        pm.cfg.set("swa_rope_base", 10000.0);
        pm.cfg.set("global_rope_base", 1000000.0);
        pm.cfg.set("final_logit_softcapping", 30.0);
        pm.cfg.set("rms_eps", 1e-6);

        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.04f);

        auto add_tensor = [&](const std::string& name, std::vector<int64_t> dims, float const_val, bool use_rand) {
            int64_t nel = 1;
            for (int64_t d : dims) nel *= d;
            llmoo::io::RawTensorData td;
            td.name  = name;
            td.dims  = dims;
            td.dtype = llmoo::DType::F32;
            td.bytes.resize(static_cast<size_t>(nel) * 4u);
            auto* fp = reinterpret_cast<float*>(td.bytes.data());
            for (int64_t i = 0; i < nel; ++i) {
                fp[i] = use_rand ? nd(rng) : const_val;
            }
            pm.weight_shapes[name] = llmoo::TensorShape{dims, llmoo::DType::F32, td.bytes.size()};
            pm.tensors.push_back(std::move(td));
        };

        add_tensor("token_embd.weight",           {D, VOCAB},            0.0f, true);
        add_tensor("output_norm.weight",          {D},                   1.0f, false);
        add_tensor("per_layer_token_embd.weight", {NL * PLE_DIM, VOCAB}, 0.0f, true);
        add_tensor("per_layer_model_proj.weight", {D, NL * PLE_DIM},     0.0f, true);
        add_tensor("per_layer_proj_norm.weight",  {PLE_DIM},             1.0f, false);

        for (int l = 0; l < NL; ++l) {
            const bool is_glo    = (l == 2 || l == 5);
            const bool shares_kv = (l >= 3); // layers 0..2 write KV; layers 3..5 reuse shared SWA/Global KV!
            const int  hd        = is_glo ? HD_GLO : HD_SWA;
            const int  q_dim     = NH * hd;
            const int  kv_dim    = NKV * hd;
            const std::string p  = "blk." + std::to_string(l) + ".";

            add_tensor(p + "attn_norm.weight",           {D},          1.0f, false);
            add_tensor(p + "attn_q.weight",              {D, q_dim},   0.0f, true);
            add_tensor(p + "attn_q_norm.weight",         {hd},         1.0f, false);
            if (!shares_kv) {
                add_tensor(p + "attn_k.weight",          {D, kv_dim},  0.0f, true);
                add_tensor(p + "attn_v.weight",          {D, kv_dim},  0.0f, true);
                add_tensor(p + "attn_k_norm.weight",     {hd},         1.0f, false);
            }
            add_tensor(p + "attn_output.weight",         {q_dim, D},   0.0f, true);
            add_tensor(p + "post_attention_norm.weight", {D},          1.0f, false);
            add_tensor(p + "ffn_norm.weight",            {D},          1.0f, false);
            add_tensor(p + "ffn_gate.weight",            {D, FF},      0.0f, true);
            add_tensor(p + "ffn_up.weight",              {D, FF},      0.0f, true);
            add_tensor(p + "ffn_down.weight",            {FF, D},      0.0f, true);
            add_tensor(p + "post_ffw_norm.weight",       {D},          1.0f, false);
            add_tensor(p + "inp_gate.weight",            {D, PLE_DIM}, 0.0f, true);
            add_tensor(p + "proj.weight",                {PLE_DIM, D}, 0.0f, true);
            add_tensor(p + "post_norm.weight",           {D},          1.0f, false);
            add_tensor(p + "layer_output_scale.weight",  {1},          0.9f, false);
        }
        return pm;
    };

    struct CaseSpec {
        const char* label;
        int         sliding_window;
        int         prompt_len;
    };
    const CaseSpec cases[] = {
        {"L12_lt_SW16", 16, 12},
        {"L20_gt_SW8",   8, 20},
    };

    std::vector<std::string> backend_names = {"cpu"};
    if (auto mlx = llmoo::create_backend("mlx"))   backend_names.push_back("mlx");
    if (auto wgpu = llmoo::create_backend("wgpu")) backend_names.push_back("wgpu");

    for (const auto& cs : cases) {
        auto pm = build_gemma4_shared_kv_model(cs.sliding_window, 7700u + static_cast<uint32_t>(cs.prompt_len));

        llmoo::ModelIR ir_base;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("gemma4", pm.cfg, pm.weight_shapes, ir_base)) << cs.label;

        llmoo::ModelIR ir_noslice = ir_base;
        ir_noslice.compute_schedule.enabled                 = true;
        ir_noslice.compute_schedule.prefill_last_token_only = false;

        std::string err;
        llmoo::CompiledIR comp_sliced, comp_full;
        ASSERT_TRUE(llmoo::compile_ir(ir_base, pm.cfg, pm.weight_shapes, make_full_caps(), comp_sliced, &err))
            << cs.label << ": " << err;
        ASSERT_TRUE(llmoo::compile_ir(ir_noslice, pm.cfg, pm.weight_shapes, make_full_caps(), comp_full, &err))
            << cs.label << ": " << err;

        // 1. Verify slice_op is placed strictly BEFORE layer 3 (the first shared-KV layer!)
        int first_l3_op = -1;
        std::unordered_set<std::string> cache_out_slots;
        for (size_t i = 0; i < comp_sliced.ir.ops.size(); ++i) {
            const auto& op = comp_sliced.ir.ops[i];
            if (first_l3_op < 0 && op.layer_idx == 3) first_l3_op = static_cast<int>(i);
            if (op.op == llmoo::OpType::CACHE_APPEND || op.op == llmoo::OpType::CACHE_RING ||
                op.op == llmoo::OpType::CACHE_SET) {
                cache_out_slots.insert(op.out);
            }
        }
        ASSERT_GT(first_l3_op, 0) << cs.label;
        EXPECT_GT(comp_sliced.prefill_last_token_slice_op, 0) << cs.label;
        EXPECT_LT(comp_sliced.prefill_last_token_slice_op, first_l3_op)
            << cs.label << ": expected slice_op before layer 3 (" << first_l3_op
            << "), got " << comp_sliced.prefill_last_token_slice_op;
        EXPECT_EQ(comp_full.prefill_last_token_slice_op, -1) << cs.label;
        for (const auto& s : comp_sliced.slice_live_slots) {
            EXPECT_EQ(cache_out_slots.count(s), 0u)
                << cs.label << ": cache view slot '" << s << "' must never be sliced!";
        }

        // Build deterministic prompt + next decode token
        std::vector<int32_t> prompt(static_cast<size_t>(cs.prompt_len));
        for (int i = 0; i < cs.prompt_len; ++i) prompt[static_cast<size_t>(i)] = (i * 7 + 3) % 64;
        const std::vector<int32_t> next_tok = {19};

        // 2. Verify < 1e-4 parity on prefill last-token logits AND next decode step across CPU, MLX, and WebGPU!
        for (const std::string& bname : backend_names) {
            auto run_one = [&](const llmoo::ModelIR& ir_in,
                               std::vector<float>& out_pre_last,
                               std::vector<float>& out_dec) {
                auto b = llmoo::create_backend(bname);
                ASSERT_NE(b, nullptr) << bname;
                llmoo::ModelConfig bcfg;
                llmoo::VocabData bvoc;
                llmoo::TensorShapeMap bws;
                ASSERT_TRUE(b->load_parsed_model(pm, bcfg, bvoc, bws)) << bname;
                llmoo::CompiledIR bc;
                std::string cerr;
                ASSERT_TRUE(llmoo::compile_ir(ir_in, bcfg, bws, b->capabilities(), bc, &cerr))
                    << bname << ": " << cerr;
                ASSERT_TRUE(b->init_caches(bc)) << bname;

                std::vector<float> pre_logits;
                ASSERT_TRUE(b->execute(bc, prompt, /*n_past=*/0, pre_logits))
                    << bname << " " << cs.label;
                ASSERT_GE(pre_logits.size(), 64u);
                out_pre_last.assign(pre_logits.end() - 64, pre_logits.end());

                ASSERT_TRUE(b->execute(bc, next_tok, /*n_past=*/cs.prompt_len, out_dec))
                    << bname << " " << cs.label;
                ASSERT_EQ(out_dec.size(), 64u);
            };

            std::vector<float> pre_s, dec_s, pre_f, dec_f;
            run_one(ir_base, pre_s, dec_s);
            run_one(ir_noslice, pre_f, dec_f);

            float max_pre_err = 0.0f, max_dec_err = 0.0f;
            for (size_t i = 0; i < 64u; ++i) {
                ASSERT_TRUE(std::isfinite(pre_s[i])) << bname << " " << cs.label;
                ASSERT_TRUE(std::isfinite(dec_s[i])) << bname << " " << cs.label;
                max_pre_err = std::max(max_pre_err, std::fabs(pre_s[i] - pre_f[i]));
                max_dec_err = std::max(max_dec_err, std::fabs(dec_s[i] - dec_f[i]));
            }
            EXPECT_LT(max_pre_err, 1e-4f)
                << "Prefill last-token parity failed on backend=" << bname << " case=" << cs.label;
            EXPECT_LT(max_dec_err, 1e-4f)
                << "Next-step decode parity failed on backend=" << bname << " case=" << cs.label;
        }
    }
}

// Regression: gpu-cpu DP budgeting on a 6.0 GiB discrete GPU with a 4.36 GiB 7B model + 1.75 GiB 32K KV
// MUST reserve realistic L=512 prefill workspace + activation/attention/dequant headroom (>= 384 MiB
// unallocated below physical VRAM) so L=512 prefill never hits scratch OOM, while short context still fits 100% on GPU.
TEST(IrRegressionTest, GpuCpuDiscrete6Gb7B32kLeavesL512WorkspaceHeadroom) {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kGiB = 1024ULL * kMiB;

    // Exact Qwen2.5-7B-Q4_K_M geometry: 28L, n_embd=3584, n_ff=18944, n_head=28, n_head_kv=4, head_dim=128, n_vocab=152064
    // Total weights = 4.36 GiB (embd+lmhead ~632 MiB + 28 layers * ~136.9 MiB = 4,465 MiB)
    // KV cache at max_ctx=32768, concurrency=1, FP16: 28 * 2 * 32768 * (4 * 128) * 2 B = 1,792 MiB (1.75 GiB exact!)
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen2";
    cfg.set("arch", "qwen2")
        .set("n_layer", 28)
        .set("n_embd", 3584)
        .set("n_head", 28)
        .set("n_head_kv", 4)
        .set("head_dim", 128)
        .set("n_ff", 18944)
        .set("n_vocab", 152064)
        .set("n_ctx", 32768)
        .set("rms_eps", 1e-6f)
        .set("rope_base", 1000000.0f);

    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]  = llmoo::TensorShape{{3584, 152064}, llmoo::DType::Q4_K, 293ULL * kMiB};
    shapes["output_norm.weight"] = llmoo::TensorShape{{3584},         llmoo::DType::F32,  14336ULL};
    shapes["output.weight"]      = llmoo::TensorShape{{3584, 152064}, llmoo::DType::Q6_K, 425ULL * kMiB};
    for (int l = 0; l < 28; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        shapes[p + "attn_norm.weight"]   = llmoo::TensorShape{{3584},        llmoo::DType::F32,  14336ULL};
        shapes[p + "attn_q.weight"]      = llmoo::TensorShape{{3584, 3584},  llmoo::DType::Q4_K, 7ULL * kMiB};
        shapes[p + "attn_k.weight"]      = llmoo::TensorShape{{3584, 512},   llmoo::DType::Q4_K, 1ULL * kMiB};
        shapes[p + "attn_v.weight"]      = llmoo::TensorShape{{3584, 512},   llmoo::DType::Q6_K, 1536ULL * 1024ULL};
        shapes[p + "attn_output.weight"] = llmoo::TensorShape{{3584, 3584},  llmoo::DType::Q4_K, 7ULL * kMiB};
        shapes[p + "ffn_norm.weight"]    = llmoo::TensorShape{{3584},        llmoo::DType::F32,  14336ULL};
        shapes[p + "ffn_gate.weight"]    = llmoo::TensorShape{{3584, 18944}, llmoo::DType::Q4_K, 37ULL * kMiB};
        shapes[p + "ffn_up.weight"]      = llmoo::TensorShape{{3584, 18944}, llmoo::DType::Q4_K, 37ULL * kMiB};
        shapes[p + "ffn_down.weight"]    = llmoo::TensorShape{{18944, 3584}, llmoo::DType::Q6_K, 44ULL * kMiB};
    }

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen2", cfg, shapes, ir));

    // Discrete 6.0 GiB GPU (GTX 1060 6GB class) + host CPU
    llmoo::ProbedHardwareProfile hw;
    hw.primary.backend_id            = "cuda";
    hw.primary.device_name           = "Discrete-6GB-GPU";
    hw.primary.is_unified_memory     = false;
    hw.primary.free_vram_bytes       = 6ULL * kGiB;
    hw.primary.total_vram_bytes      = 6ULL * kGiB;
    hw.primary.total_ram_bytes       = 32ULL * kGiB;
    hw.primary.measured_read_bw_gbps = 192.0;
    hw.primary.measured_gemm_tflops  = 4.4;
    hw.primary.hw_spec               = {"Discrete-6GB-GPU", 192.0, 175.0, 4.4, 10, 6ULL * kGiB};

    hw.cpu.backend_id            = "cpu";
    hw.cpu.device_name           = "HostCPU-6C";
    hw.cpu.is_unified_memory     = true;
    hw.cpu.measured_read_bw_gbps = 34.0;
    hw.cpu.measured_gemm_tflops  = 0.4;
    hw.cpu.hw_spec               = {"HostCPU-6C", 38.0, 34.0, 0.4, 6, 0};
    hw.gpu_cpu_link              = {"gpu-slave", "cpu-slave", "pinned_thread_shm", 5.0, 12.0, {}};

    // Case 1: 32K context, concurrency=1, default options (no manual --vram-budget), even with prefill_len=128 hint!
    llmoo::AotCompileOptions opts;
    opts.mode               = llmoo::CompileMode::GpuCpu;
    opts.max_ctx            = 32768;
    opts.server_concurrency = 1;
    opts.kv_dtype           = llmoo::DType::F16;
    opts.prefill_len        = 128; // Must STILL guard L=512 prefill workspace!

    llmoo::AotCompileResult res;
    std::string err;
    ASSERT_TRUE(llmoo::compile_aot_graph(ir, cfg, shapes, hw, opts, res, nullptr, nullptr, &err)) << err;

    const auto& art = res.primary_artifact;
    // Verify model (~4.36 GiB) + 32K KV (1.75 GiB exact) > 6.0 GiB
    EXPECT_NEAR(static_cast<double>(art.theoretical.total_weight_bytes) / static_cast<double>(kGiB), 4.36, 0.15);
    EXPECT_EQ(art.theoretical.total_kv_bytes, 1792ULL * kMiB);
    EXPECT_TRUE(art.topology.is_split_active);
    EXPECT_LE(art.theoretical.vram_used_bytes, art.platform.usable_vram_bytes);

    // Crucial invariant: BOTH usable_vram and actual GPU allocation MUST leave >= 384 MiB unallocated below 6.0 GiB!
    const size_t headroom_from_usable = hw.primary.total_vram_bytes - art.platform.usable_vram_bytes;
    const size_t headroom_from_used   = hw.primary.total_vram_bytes - art.theoretical.vram_used_bytes;
    EXPECT_GE(headroom_from_usable, 384ULL * kMiB)
        << "usable_vram left insufficient L=512 prefill reserve: " << (headroom_from_usable / kMiB) << " MiB";
    EXPECT_GE(headroom_from_used, 384ULL * kMiB)
        << "vram_used left insufficient headroom below 6 GiB physical VRAM: " << (headroom_from_used / kMiB) << " MiB";

    // Also verify GPU slave weights + KV alone leave >= 512 MiB below physical VRAM so L=512 scratch never OOMs!
    ASSERT_EQ(res.slave_artifacts.size(), 2u);
    const auto& gpu_slave = res.slave_artifacts[0].self_slave;
    const size_t gpu_weights_plus_kv = gpu_slave.weight_bytes + gpu_slave.kv_cache_bytes;
    EXPECT_LE(gpu_weights_plus_kv + 384ULL * kMiB, hw.primary.total_vram_bytes);
    EXPECT_GT(art.topology.gpu_layers, 20);
    EXPECT_LT(art.topology.gpu_layers, 28); // Must spill at least 1 transformer block to avoid L=512 scratch OOM!

    // Case 2: Short context (max_ctx=2048) -> 4.36 GiB + 112 MiB KV fits comfortably inside usable_vram -> 100% GPU!
    opts.max_ctx = 2048;
    cfg.set("n_ctx", 2048);
    llmoo::AotCompileResult res_short;
    ASSERT_TRUE(llmoo::compile_aot_graph(ir, cfg, shapes, hw, opts, res_short, nullptr, nullptr, &err)) << err;
    EXPECT_FALSE(res_short.primary_artifact.topology.is_split_active);
    EXPECT_EQ(res_short.primary_artifact.topology.gpu_layers, 28);
    EXPECT_EQ(res_short.primary_artifact.topology.cpu_layers, 0);
}

namespace {

struct StRawEntry {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> build_safetensors_blob(const nlohmann::json&          meta,
                                            const std::vector<StRawEntry>& entries) {
    nlohmann::json hdr = nlohmann::json::object();
    if (meta.is_object() && !meta.empty()) {
        hdr["__metadata__"] = meta;
    }
    size_t off = 0;
    for (const auto& e : entries) {
        hdr[e.name] = {{"dtype", e.dtype}, {"shape", e.shape}, {"data_offsets", {off, off + e.bytes.size()}}};
        off += e.bytes.size();
    }
    const std::string hs = hdr.dump();
    std::vector<uint8_t> out(8u + hs.size() + off, 0u);
    const uint64_t hl = hs.size();
    std::memcpy(out.data(), &hl, 8u);
    std::memcpy(out.data() + 8u, hs.data(), hs.size());
    size_t pos = 8u + hs.size();
    for (const auto& e : entries) {
        if (!e.bytes.empty()) std::memcpy(out.data() + pos, e.bytes.data(), e.bytes.size());
        pos += e.bytes.size();
    }
    return out;
}

template <typename T>
std::vector<uint8_t> vec_to_raw_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::filesystem::path make_regression_temp_dir(const std::string& tag) {
    unsigned long pid = 0;
#if !defined(_WIN32)
    pid = static_cast<unsigned long>(::getpid());
#endif
    const auto p = std::filesystem::temp_directory_path() /
                   ("llmoo_reg_" + tag + "_" + std::to_string(pid));
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p;
}

void write_binary_file(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
    std::ofstream ofs(path, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << path.string();
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    ASSERT_TRUE(ofs.good());
}

void write_text_file(const std::filesystem::path& path, const std::string& text) {
    std::ofstream ofs(path);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << path.string();
    ofs << text;
    ASSERT_TRUE(ofs.good());
}

} // namespace

// Regression: Zero-Inflation Quantized Safetensors E2E load + decode_tensor_f32 + st_quant repack/dequant
// + live multi-backend (CPU vs CUDA/ROCm/MLX/WGPU) Prefill & Decode parity for GPTQ-4, AWQ-4, MLX-Affine-4/8,
// FP8 E4M3 (2D block scale), and FP8 E5M2 (per-row scale).
TEST(QuantizedSafetensorsE2eTest, ZeroInflationGptqAwqMlxAffineFp8LoadDecodeAndBackendParity) {
    using namespace llmoo;
    using namespace llmoo::io;
    using namespace llmoo::st_quant;

    enum class QMode { Gptq4, Awq4, MlxAffine4, MlxAffine8, Fp8E4M3Block, Fp8E5M2Row };
    const std::vector<std::pair<QMode, const char*>> modes = {
        {QMode::Gptq4,        "gptq4"},
        {QMode::Awq4,         "awq4"},
        {QMode::MlxAffine4,   "mlx_affine4"},
        {QMode::MlxAffine8,   "mlx_affine8"},
        {QMode::Fp8E4M3Block, "fp8_e4m3_block"},
        {QMode::Fp8E5M2Row,   "fp8_e5m2_row"},
    };

    const auto root_dir = make_regression_temp_dir("st_quant_e2e");

    // Detect all available backends in this build/machine (CPU always; CUDA/ROCm/MLX/WGPU when present)
    std::vector<std::string> gpu_backends;
    for (const char* bname : {"cuda", "rocm", "mlx", "wgpu"}) {
        if (auto b = create_backend(bname)) {
            gpu_backends.push_back(bname);
        }
    }

    constexpr int D      = 64;
    constexpr int NH     = 2;
    constexpr int NKV    = 2;
    constexpr int HD     = 32;
    constexpr int FF     = 128;
    constexpr int VOCAB  = 64;
    constexpr int MAXCTX = 96;

    for (size_t mi = 0; mi < modes.size(); ++mi) {
        const QMode       mode  = modes[mi].first;
        const std::string label = modes[mi].second;
        std::mt19937 rng(4200u + static_cast<uint32_t>(mi) * 97u);

        std::vector<StRawEntry> entries;
        nlohmann::json st_meta = nlohmann::json::object();
        nlohmann::json quant_cfg = nlohmann::json::object();

        if (mode == QMode::Gptq4) {
            quant_cfg = {{"quant_method", "gptq"}, {"bits", 4}, {"group_size", 64}};
            st_meta["quantization"] = quant_cfg.dump();
        } else if (mode == QMode::Awq4) {
            quant_cfg = {{"quant_method", "awq"}, {"bits", 4}, {"group_size", 64}, {"version", "gemm"}};
            st_meta["quantization"] = quant_cfg.dump();
        } else if (mode == QMode::MlxAffine4) {
            quant_cfg = {{"bits", 4}, {"group_size", 64}};
            st_meta["quantization"] = quant_cfg.dump();
        } else if (mode == QMode::MlxAffine8) {
            quant_cfg = {{"bits", 8}, {"group_size", 64}};
            st_meta["quantization"] = quant_cfg.dump();
        } else if (mode == QMode::Fp8E4M3Block) {
            quant_cfg = {{"quant_method", "fp8"}, {"weight_block_size", {32, 64}}};
            st_meta["quantization"] = quant_cfg.dump();
        } else if (mode == QMode::Fp8E5M2Row) {
            quant_cfg = {{"quant_method", "fp8"}};
            st_meta["quantization"] = quant_cfg.dump();
        }

        // Track reference float values per llmoo canonical tensor name for exact decode & repack checks
        std::unordered_map<std::string, std::vector<float>> ref_weights;

        auto add_f32_1d = [&](const std::string& hf_name, int n, float val) {
            std::vector<float> v(static_cast<size_t>(n), val);
            entries.push_back({hf_name, "F32", {n}, vec_to_raw_bytes(v)});
        };

        auto add_f16_2d = [&](const std::string& hf_name, int out_f, int in_f) {
            std::normal_distribution<float> nd(0.0f, 0.08f);
            std::vector<uint16_t> v(static_cast<size_t>(out_f) * static_cast<size_t>(in_f));
            for (auto& h : v) h = st_quant::detail::f32_to_fp16_bits(nd(rng));
            entries.push_back({hf_name, "F16", {out_f, in_f}, vec_to_raw_bytes(v)});
        };

        auto add_quant_linear = [&](const std::string& hf_prefix,
                                    const std::string& llmoo_name,
                                    int out_f, int in_f) {
            const int gs = 64;
            const int n_groups = in_f / gs;
            std::vector<float> ref(static_cast<size_t>(out_f) * static_cast<size_t>(in_f), 0.0f);

            if (mode == QMode::Gptq4) {
                const int pf = 8;
                std::vector<uint32_t> qweight(static_cast<size_t>((in_f / pf) * out_f), 0u);
                std::vector<uint32_t> qzeros(static_cast<size_t>(n_groups * (out_f / pf)), 0u);
                std::vector<uint16_t> scales(static_cast<size_t>(n_groups * out_f), 0u);
                std::vector<uint32_t> raw_z(static_cast<size_t>(n_groups * out_f), 0u);
                for (int g = 0; g < n_groups; ++g) {
                    for (int o = 0; o < out_f; ++o) {
                        const uint16_t sh = st_quant::detail::f32_to_fp16_bits(0.010f + 0.002f * static_cast<float>((g + o) % 5));
                        scales[static_cast<size_t>(g * out_f + o)] = sh;
                        const uint32_t rz = static_cast<uint32_t>(rng() % 14u); // v1 stores z-1
                        raw_z[static_cast<size_t>(g * out_f + o)] = rz;
                        qzeros[static_cast<size_t>(g * (out_f / pf) + o / pf)] |= (rz << static_cast<uint32_t>((o % pf) * 4));
                    }
                }
                for (int k = 0; k < in_f; ++k) {
                    for (int o = 0; o < out_f; ++o) {
                        const uint32_t qv = static_cast<uint32_t>(rng() & 15u);
                        qweight[static_cast<size_t>((k / pf) * out_f + o)] |= (qv << static_cast<uint32_t>((k % pf) * 4));
                        const int g = k / gs;
                        const float sc = st_quant::detail::fp16_bits_to_f32(scales[static_cast<size_t>(g * out_f + o)]);
                        const float zv = static_cast<float>(raw_z[static_cast<size_t>(g * out_f + o)] + 1u);
                        ref[static_cast<size_t>(o * in_f + k)] = sc * (static_cast<float>(qv) - zv);
                    }
                }
                entries.push_back({hf_prefix + ".qweight", "I32", {in_f / pf, out_f},     vec_to_raw_bytes(qweight)});
                entries.push_back({hf_prefix + ".qzeros",  "I32", {n_groups, out_f / pf}, vec_to_raw_bytes(qzeros)});
                entries.push_back({hf_prefix + ".scales",  "F16", {n_groups, out_f},      vec_to_raw_bytes(scales)});
            } else if (mode == QMode::Awq4) {
                static constexpr int kAwqOrder[8] = {0, 2, 4, 6, 1, 3, 5, 7};
                std::vector<uint32_t> qweight(static_cast<size_t>(in_f * (out_f / 8)), 0u);
                std::vector<uint32_t> qzeros(static_cast<size_t>(n_groups * (out_f / 8)), 0u);
                std::vector<uint16_t> scales(static_cast<size_t>(n_groups * out_f), 0u);
                std::vector<uint32_t> z_tbl(static_cast<size_t>(n_groups * out_f), 0u);
                for (int g = 0; g < n_groups; ++g) {
                    for (int o = 0; o < out_f; ++o) {
                        scales[static_cast<size_t>(g * out_f + o)] =
                            st_quant::detail::f32_to_fp16_bits(0.008f + 0.002f * static_cast<float>(o % 4));
                        z_tbl[static_cast<size_t>(g * out_f + o)] = static_cast<uint32_t>(rng() & 15u);
                    }
                    for (int ow = 0; ow < out_f / 8; ++ow) {
                        uint32_t packed = 0u;
                        for (int j = 0; j < 8; ++j) {
                            const int o = ow * 8 + kAwqOrder[j];
                            packed |= (z_tbl[static_cast<size_t>(g * out_f + o)] << static_cast<uint32_t>(j * 4));
                        }
                        qzeros[static_cast<size_t>(g * (out_f / 8) + ow)] = packed;
                    }
                }
                for (int k = 0; k < in_f; ++k) {
                    const int g = k / gs;
                    for (int ow = 0; ow < out_f / 8; ++ow) {
                        uint32_t packed = 0u;
                        for (int j = 0; j < 8; ++j) {
                            const int o = ow * 8 + kAwqOrder[j];
                            const uint32_t qv = static_cast<uint32_t>(rng() & 15u);
                            packed |= (qv << static_cast<uint32_t>(j * 4));
                            const float sc = st_quant::detail::fp16_bits_to_f32(scales[static_cast<size_t>(g * out_f + o)]);
                            const float zv = static_cast<float>(z_tbl[static_cast<size_t>(g * out_f + o)]);
                            ref[static_cast<size_t>(o * in_f + k)] = sc * (static_cast<float>(qv) - zv);
                        }
                        qweight[static_cast<size_t>(k * (out_f / 8) + ow)] = packed;
                    }
                }
                entries.push_back({hf_prefix + ".qweight", "I32", {in_f, out_f / 8},     vec_to_raw_bytes(qweight)});
                entries.push_back({hf_prefix + ".qzeros",  "I32", {n_groups, out_f / 8}, vec_to_raw_bytes(qzeros)});
                entries.push_back({hf_prefix + ".scales",  "F16", {n_groups, out_f},     vec_to_raw_bytes(scales)});
            } else if (mode == QMode::MlxAffine4 || mode == QMode::MlxAffine8) {
                const int bits = (mode == QMode::MlxAffine4) ? 4 : 8;
                const int pf   = 32 / bits;
                const uint32_t qmask = (bits == 4) ? 0x0Fu : 0xFFu;
                std::vector<uint32_t> weight(static_cast<size_t>(out_f * (in_f / pf)), 0u);
                std::vector<uint16_t> scales(static_cast<size_t>(out_f * n_groups), 0u);
                std::vector<uint16_t> biases(static_cast<size_t>(out_f * n_groups), 0u);
                for (int o = 0; o < out_f; ++o) {
                    for (int g = 0; g < n_groups; ++g) {
                        const float sc_raw = (bits == 4) ? (0.010f + 0.002f * static_cast<float>((o + g) % 5))
                                                         : (0.0008f + 0.0002f * static_cast<float>((o + g) % 5));
                        const float bi_raw = (bits == 4) ? (-7.5f * sc_raw) : (-127.5f * sc_raw);
                        scales[static_cast<size_t>(o * n_groups + g)] = st_quant::detail::f32_to_fp16_bits(sc_raw);
                        biases[static_cast<size_t>(o * n_groups + g)] = st_quant::detail::f32_to_fp16_bits(bi_raw);
                    }
                    for (int k = 0; k < in_f; ++k) {
                        const uint32_t qv = static_cast<uint32_t>(rng() & qmask);
                        weight[static_cast<size_t>(o * (in_f / pf) + k / pf)] |= (qv << static_cast<uint32_t>((k % pf) * bits));
                        const int g = k / gs;
                        const float sc = st_quant::detail::fp16_bits_to_f32(scales[static_cast<size_t>(o * n_groups + g)]);
                        const float bi = st_quant::detail::fp16_bits_to_f32(biases[static_cast<size_t>(o * n_groups + g)]);
                        ref[static_cast<size_t>(o * in_f + k)] = sc * static_cast<float>(qv) + bi;
                    }
                }
                entries.push_back({hf_prefix + ".weight", "U32", {out_f, in_f / pf}, vec_to_raw_bytes(weight)});
                entries.push_back({hf_prefix + ".scales", "F16", {out_f, n_groups},  vec_to_raw_bytes(scales)});
                entries.push_back({hf_prefix + ".biases", "F16", {out_f, n_groups},  vec_to_raw_bytes(biases)});
            } else if (mode == QMode::Fp8E4M3Block) {
                const int blk_r = 32, blk_c = 64;
                const int sr = (out_f + blk_r - 1) / blk_r;
                const int sc = (in_f  + blk_c - 1) / blk_c;
                std::vector<uint8_t> w_fp8(static_cast<size_t>(out_f) * static_cast<size_t>(in_f));
                std::vector<float>   scales_f32(static_cast<size_t>(sr * sc));
                for (int i = 0; i < sr * sc; ++i) {
                    scales_f32[static_cast<size_t>(i)] =
                        st_quant::detail::fp16_bits_to_f32(st_quant::detail::f32_to_fp16_bits(0.05f + 0.02f * static_cast<float>(i % 5)));
                }
                std::normal_distribution<float> nd(0.0f, 1.2f);
                for (int r = 0; r < out_f; ++r) {
                    for (int c = 0; c < in_f; ++c) {
                        const uint8_t b = st_quant::detail::f32_to_fp8_e4m3(nd(rng));
                        w_fp8[static_cast<size_t>(r * in_f + c)] = b;
                        const float sval = scales_f32[static_cast<size_t>((r / blk_r) * sc + (c / blk_c))];
                        ref[static_cast<size_t>(r * in_f + c)] = st_quant::detail::fp8_e4m3_to_f32(b) * sval;
                    }
                }
                entries.push_back({hf_prefix + ".weight",           "F8_E4M3", {out_f, in_f}, w_fp8});
                entries.push_back({hf_prefix + ".weight_scale_inv", "F32",     {sr, sc},      vec_to_raw_bytes(scales_f32)});
            } else if (mode == QMode::Fp8E5M2Row) {
                std::vector<uint8_t> w_fp8(static_cast<size_t>(out_f) * static_cast<size_t>(in_f));
                std::vector<float>   scales_f32(static_cast<size_t>(out_f));
                for (int r = 0; r < out_f; ++r) {
                    scales_f32[static_cast<size_t>(r)] =
                        st_quant::detail::fp16_bits_to_f32(st_quant::detail::f32_to_fp16_bits(0.04f + 0.01f * static_cast<float>(r % 6)));
                }
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (int r = 0; r < out_f; ++r) {
                    for (int c = 0; c < in_f; ++c) {
                        const uint8_t b = st_quant::detail::f32_to_fp8_e5m2(nd(rng));
                        w_fp8[static_cast<size_t>(r * in_f + c)] = b;
                        ref[static_cast<size_t>(r * in_f + c)] = st_quant::detail::fp8_e5m2_to_f32(b) * scales_f32[static_cast<size_t>(r)];
                    }
                }
                entries.push_back({hf_prefix + ".weight",           "F8_E5M2", {out_f, in_f}, w_fp8});
                entries.push_back({hf_prefix + ".weight_scale_inv", "F32",     {out_f, 1},    vec_to_raw_bytes(scales_f32)});
            }
            ref_weights[llmoo_name] = std::move(ref);
        };

        // Construct a complete 1-layer Llama-family model in this quantized Safetensors format
        add_f16_2d("model.embed_tokens.weight", VOCAB, D);
        add_f32_1d("model.layers.0.input_layernorm.weight", D, 1.0f);
        add_quant_linear("model.layers.0.self_attn.q_proj", "blk.0.attn_q.weight",      D,  D);
        add_quant_linear("model.layers.0.self_attn.k_proj", "blk.0.attn_k.weight",      D,  D);
        add_quant_linear("model.layers.0.self_attn.v_proj", "blk.0.attn_v.weight",      D,  D);
        add_quant_linear("model.layers.0.self_attn.o_proj", "blk.0.attn_output.weight", D,  D);
        add_f32_1d("model.layers.0.post_attention_layernorm.weight", D, 1.0f);
        add_quant_linear("model.layers.0.mlp.gate_proj",    "blk.0.ffn_gate.weight",    FF, D);
        add_quant_linear("model.layers.0.mlp.up_proj",      "blk.0.ffn_up.weight",      FF, D);
        add_quant_linear("model.layers.0.mlp.down_proj",    "blk.0.ffn_down.weight",    D,  FF);
        add_f32_1d("model.norm.weight", D, 1.0f);
        add_quant_linear("lm_head",                         "output.weight",            VOCAB, D);

        const auto st_dir = root_dir / label;
        std::filesystem::create_directories(st_dir);
        const auto st_path = st_dir / "model.safetensors";
        write_binary_file(st_path, build_safetensors_blob(st_meta, entries));

        nlohmann::json cfg_json = {
            {"model_type", "llama"},
            {"architectures", {"LlamaForCausalLM"}},
            {"hidden_size", D},
            {"intermediate_size", FF},
            {"num_hidden_layers", 1},
            {"num_attention_heads", NH},
            {"num_key_value_heads", NKV},
            {"head_dim", HD},
            {"vocab_size", VOCAB},
            {"max_position_embeddings", MAXCTX},
            {"rms_norm_eps", 1e-5},
            {"rope_theta", 10000.0},
            {"bos_token_id", 1},
            {"eos_token_id", 2},
            {"tie_word_embeddings", false},
            {"quantization_config", quant_cfg},
        };
        write_text_file(st_dir / "config.json", cfg_json.dump(2));

        // 1. Load via io::load_model_file and verify ZERO host RAM FP16 inflation + exact decode & st_quant repack parity
        ParsedModel pm;
        std::string err;
        ASSERT_TRUE(load_model_file(st_path.string(), MAXCTX, pm, &err)) << label << ": " << err;
        ASSERT_EQ(pm.format, ModelFileFormat::Safetensors);

        size_t checked_quant = 0;
        for (const auto& t : pm.tensors) {
            auto rit = ref_weights.find(t.name);
            if (rit == ref_weights.end()) continue;
            ++checked_quant;

            const size_t nel = static_cast<size_t>(t.dims[0]) * static_cast<size_t>(t.dims[1]);
            const auto&  ws  = pm.weight_shapes.at(t.name);

            if (mode == QMode::Fp8E4M3Block || mode == QMode::Fp8E5M2Row) {
                EXPECT_TRUE(t.fp8_quant.enabled) << label << " " << t.name;
                EXPECT_EQ(t.fp8_quant.is_e5m2, mode == QMode::Fp8E5M2Row) << label << " " << t.name;
                // Zero-inflation check: raw 1 byte/element payload + compact FP16 scales (NOT 2 bytes/elem!)
                EXPECT_EQ(t.bytes.size(), nel) << label << " " << t.name;
                EXPECT_EQ(ws.storage_bytes, nel + t.fp8_quant.scale_f16.size() * sizeof(uint16_t))
                    << label << " " << t.name;
                EXPECT_LT(ws.storage_bytes, nel * 2u) << "FP8 inflated to FP16 on host for " << label;

                // Verify st_quant pack + dequant parity
                StQuantHostPayload sq;
                ASSERT_TRUE(pack_fp8_buffers_to_st_quant(
                    t.name, t.bytes.data(), t.bytes.size(), t.fp8_quant.is_e5m2,
                    static_cast<int>(t.dims[1]), static_cast<int>(t.dims[0]),
                    reinterpret_cast<const uint8_t*>(t.fp8_quant.scale_f16.data()),
                    t.fp8_quant.scale_f16.size() * sizeof(uint16_t),
                    StScaleDType::F16,
                    t.fp8_quant.scale_rows, t.fp8_quant.scale_cols,
                    t.fp8_quant.blk_r, t.fp8_quant.blk_c, sq, &err))
                    << label << ": " << err;
                std::vector<float> sq_f32;
                ASSERT_TRUE(dequant_st_quant_to_f32(sq, sq_f32, &err)) << err;
                ASSERT_EQ(sq_f32.size(), rit->second.size());
                float max_sq_err = 0.0f;
                for (size_t i = 0; i < sq_f32.size(); ++i) {
                    max_sq_err = std::max(max_sq_err, std::fabs(sq_f32[i] - rit->second[i]));
                }
                EXPECT_LE(max_sq_err, 1e-3f) << "st_quant FP8 dequant mismatch for " << label << " " << t.name;
            } else {
                const int expected_bits = (mode == QMode::MlxAffine8) ? 8 : 4;
                EXPECT_TRUE(t.mlx_affine.enabled) << label << " " << t.name;
                EXPECT_EQ(t.mlx_affine.bits, expected_bits) << label << " " << t.name;
                EXPECT_EQ(t.mlx_affine.group_size, 64) << label << " " << t.name;
                EXPECT_EQ(t.bytes.size(), (expected_bits == 4) ? (nel / 2u) : nel) << label << " " << t.name;

                StQuantHostPayload sq;
                ASSERT_TRUE(repack_mlx_affine_to_st_quant(t, sq, &err)) << label << ": " << err;
                std::vector<float> sq_f32;
                ASSERT_TRUE(dequant_st_quant_to_f32(sq, sq_f32, &err)) << err;
                ASSERT_EQ(sq_f32.size(), rit->second.size());
                float max_sq_err = 0.0f;
                for (size_t i = 0; i < sq_f32.size(); ++i) {
                    max_sq_err = std::max(max_sq_err, std::fabs(sq_f32[i] - rit->second[i]));
                }
                EXPECT_LE(max_sq_err, 5e-3f) << "st_quant affine dequant mismatch for " << label << " " << t.name;
            }

            // decode_tensor_f32 parity (CPU/MLX/WGPU fallback)
            std::vector<float> dec;
            ASSERT_TRUE(decode_tensor_f32(t, dec, &err)) << label << " " << t.name << ": " << err;
            ASSERT_EQ(dec.size(), rit->second.size());
            float max_dec_err = 0.0f;
            for (size_t i = 0; i < dec.size(); ++i) {
                max_dec_err = std::max(max_dec_err, std::fabs(dec[i] - rit->second[i]));
            }
            EXPECT_LE(max_dec_err, 5e-3f) << "decode_tensor_f32 mismatch for " << label << " " << t.name;
        }
        EXPECT_EQ(checked_quant, ref_weights.size()) << label;

        // 2. End-to-end live backend parity: CPU reference vs every available GPU backend (CUDA / ROCm / MLX / WGPU)
        // Tests BOTH short prefill (L=8 -> MMQ path on GPU), long prefill (L=72 -> FP16 TC dequant GEMM path),
        // AND decode (L=1 -> GEMV + FusedQKV + FusedGateUpSwiGLU + FusedLmHeadArgmax)!
        if (!gpu_backends.empty()) {
            Model cpu_model(create_cpu_backend());
            ASSERT_TRUE(cpu_model.init(st_path.string().c_str(), MAXCTX))
                << label << " CPU init failed: " << cpu_model.last_error();

            std::vector<int32_t> short_prompt = {1, 5, 11, 17, 23, 29, 35, 41};
            std::vector<int32_t> long_prompt(72);
            for (int i = 0; i < 72; ++i) long_prompt[static_cast<size_t>(i)] = (i * 7 + 3) % VOCAB;
            const std::vector<int32_t> dec_tok = {13};

            std::vector<float> ref_short_pre, ref_short_dec, ref_long_pre, ref_long_dec;
            ASSERT_TRUE(cpu_model.forward_tokens(short_prompt, 0, ref_short_pre));
            ASSERT_TRUE(cpu_model.forward_tokens(dec_tok, static_cast<int>(short_prompt.size()), ref_short_dec));
            cpu_model.reset_caches();
            ASSERT_TRUE(cpu_model.forward_tokens(long_prompt, 0, ref_long_pre));
            ASSERT_TRUE(cpu_model.forward_tokens(dec_tok, static_cast<int>(long_prompt.size()), ref_long_dec));

            auto check_vec = [&](const std::vector<float>& ref_v,
                                 const std::vector<float>& got_v,
                                 const std::string& tag,
                                 float tol) {
                ASSERT_EQ(got_v.size(), ref_v.size()) << tag;
                float  max_d = 0.0f;
                double dot = 0.0, n_ref = 0.0, n_got = 0.0;
                for (size_t i = 0; i < ref_v.size(); ++i) {
                    ASSERT_TRUE(std::isfinite(got_v[i])) << tag << " non-finite at " << i;
                    max_d  = std::max(max_d, std::fabs(got_v[i] - ref_v[i]));
                    dot   += static_cast<double>(ref_v[i]) * static_cast<double>(got_v[i]);
                    n_ref += static_cast<double>(ref_v[i]) * static_cast<double>(ref_v[i]);
                    n_got += static_cast<double>(got_v[i]) * static_cast<double>(got_v[i]);
                }
                const double cos_sim = (n_ref > 1e-12 && n_got > 1e-12)
                                           ? (dot / std::sqrt(n_ref * n_got))
                                           : 1.0;
                EXPECT_LE(max_d, tol) << tag << " max_abs_diff=" << max_d << " cos_sim=" << cos_sim;
                EXPECT_GE(cos_sim, 0.999) << tag << " max_abs_diff=" << max_d << " cos_sim=" << cos_sim;
            };

            for (const std::string& bname : gpu_backends) {
                // (a) Direct file load path (exercises streaming Safetensors load_gguf on CUDA/ROCm!)
                Model gpu_model(create_backend(bname));
                ASSERT_TRUE(gpu_model.init(st_path.string().c_str(), MAXCTX))
                    << label << " " << bname << " file init failed: " << gpu_model.last_error();

                std::vector<float> g_sp, g_sd, g_lp, g_ld;
                ASSERT_TRUE(gpu_model.forward_tokens(short_prompt, 0, g_sp)) << label << " " << bname;
                ASSERT_TRUE(gpu_model.forward_tokens(dec_tok, static_cast<int>(short_prompt.size()), g_sd))
                    << label << " " << bname;
                gpu_model.reset_caches();
                ASSERT_TRUE(gpu_model.forward_tokens(long_prompt, 0, g_lp)) << label << " " << bname;
                ASSERT_TRUE(gpu_model.forward_tokens(dec_tok, static_cast<int>(long_prompt.size()), g_ld))
                    << label << " " << bname;

                // GPU quantized activations (Q8_1 / FP16 TC) vs CPU FP32 reference
                const float tol = 0.08f;
                check_vec(ref_short_pre, g_sp, label + "/" + bname + "/file/short_pre", tol);
                check_vec(ref_short_dec, g_sd, label + "/" + bname + "/file/short_dec", tol);
                check_vec(ref_long_pre,  g_lp, label + "/" + bname + "/file/long_pre",  tol);
                check_vec(ref_long_dec,  g_ld, label + "/" + bname + "/file/long_dec",  tol);

                // (b) ParsedModel load path (exercises zero-copy plugin_abi load_parsed_views on CUDA/ROCm!)
                auto b = create_backend(bname);
                ASSERT_NE(b, nullptr);
                ModelConfig bcfg;
                VocabData   bvoc;
                TensorShapeMap bws;
                ASSERT_TRUE(b->load_parsed_model(pm, bcfg, bvoc, bws)) << label << " " << bname << " load_parsed_model";
                ModelIR ir;
                ASSERT_TRUE(ArchRegistry::instance().build("llama", bcfg, bws, ir));
                CompiledIR comp;
                ASSERT_TRUE(compile_ir(ir, bcfg, bws, b->capabilities(), comp, &err)) << err;
                ASSERT_TRUE(b->init_caches(comp));
                std::vector<float> v_sp, v_sd;
                ASSERT_TRUE(b->execute(comp, short_prompt, 0, v_sp)) << label << " " << bname << " views_pre";
                ASSERT_TRUE(b->execute(comp, dec_tok, static_cast<int>(short_prompt.size()), v_sd))
                    << label << " " << bname << " views_dec";
                std::vector<float> v_sp_last(v_sp.end() - VOCAB, v_sp.end());
                check_vec(ref_short_pre, v_sp_last, label + "/" + bname + "/views/short_pre", tol);
                check_vec(ref_short_dec, v_sd,      label + "/" + bname + "/views/short_dec", tol);
            }
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(root_dir, ec);
}

// Regression: CompiledModelRunner GpuCpu Master split low-RAM streaming load (inspect_model_metadata_file +
// sequential stream_filtered_model_file per local worker) produces exact parity on BOTH GGUF and FP8 Safetensors
// without loading 100% of weights simultaneously into host RAM.
TEST(CompiledRunnerRegressionTest, LowRamGpuCpuPerSlaveStreamingLoadMatchesUnsplit) {
    using namespace llmoo;
    using namespace llmoo::io;

    const auto dir = make_regression_temp_dir("gpucpu_stream");

    constexpr int NL     = 4;
    constexpr int D      = 64;
    constexpr int NH     = 2;
    constexpr int NKV    = 2;
    constexpr int HD     = 32;
    constexpr int FF     = 128;
    constexpr int VOCAB  = 64;
    constexpr int MAXCTX = 64;

    // 1. Build a 4-layer Llama model stored as FP8 E4M3 Safetensors (tests both GpuCpu streaming & fp8_quant filtering!)
    std::mt19937 rng(9001u);
    std::vector<StRawEntry> entries;
    nlohmann::json quant_cfg = {{"quant_method", "fp8"}, {"weight_block_size", {32, 64}}};
    nlohmann::json st_meta   = {{"quantization", quant_cfg.dump()}};

    auto add_f32_1d = [&](const std::string& hf_name, int n, float val) {
        std::vector<float> v(static_cast<size_t>(n), val);
        entries.push_back({hf_name, "F32", {n}, vec_to_raw_bytes(v)});
    };
    auto add_f16_2d = [&](const std::string& hf_name, int out_f, int in_f) {
        std::normal_distribution<float> nd(0.0f, 0.06f);
        std::vector<uint16_t> v(static_cast<size_t>(out_f) * static_cast<size_t>(in_f));
        for (auto& h : v) h = st_quant::detail::f32_to_fp16_bits(nd(rng));
        entries.push_back({hf_name, "F16", {out_f, in_f}, vec_to_raw_bytes(v)});
    };
    auto add_fp8_2d = [&](const std::string& hf_prefix, int out_f, int in_f) {
        const int sr = (out_f + 31) / 32;
        const int sc = (in_f  + 63) / 64;
        std::vector<uint8_t> w_fp8(static_cast<size_t>(out_f) * static_cast<size_t>(in_f));
        std::vector<float>   scales(static_cast<size_t>(sr * sc), 0.05f);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& b : w_fp8) b = st_quant::detail::f32_to_fp8_e4m3(nd(rng));
        entries.push_back({hf_prefix + ".weight",           "F8_E4M3", {out_f, in_f}, w_fp8});
        entries.push_back({hf_prefix + ".weight_scale_inv", "F32",     {sr, sc},      vec_to_raw_bytes(scales)});
    };

    add_f16_2d("model.embed_tokens.weight", VOCAB, D);
    for (int l = 0; l < NL; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_f32_1d(p + "input_layernorm.weight", D, 1.0f);
        add_fp8_2d(p + "self_attn.q_proj", D, D);
        add_fp8_2d(p + "self_attn.k_proj", D, D);
        add_fp8_2d(p + "self_attn.v_proj", D, D);
        add_fp8_2d(p + "self_attn.o_proj", D, D);
        add_f32_1d(p + "post_attention_layernorm.weight", D, 1.0f);
        add_fp8_2d(p + "mlp.gate_proj", FF, D);
        add_fp8_2d(p + "mlp.up_proj",   FF, D);
        add_fp8_2d(p + "mlp.down_proj", D,  FF);
    }
    add_f32_1d("model.norm.weight", D, 1.0f);
    add_fp8_2d("lm_head", VOCAB, D);

    const auto st_dir  = dir / "fp8_4l";
    std::filesystem::create_directories(st_dir);
    const auto st_path = st_dir / "model.safetensors";
    write_binary_file(st_path, build_safetensors_blob(st_meta, entries));
    nlohmann::json cfg_json = {
        {"model_type", "llama"},
        {"architectures", {"LlamaForCausalLM"}},
        {"hidden_size", D},
        {"intermediate_size", FF},
        {"num_hidden_layers", NL},
        {"num_attention_heads", NH},
        {"num_key_value_heads", NKV},
        {"head_dim", HD},
        {"vocab_size", VOCAB},
        {"max_position_embeddings", MAXCTX},
        {"rms_norm_eps", 1e-5},
        {"rope_theta", 10000.0},
        {"bos_token_id", 1},
        {"eos_token_id", 2},
        {"tie_word_embeddings", false},
        {"quantization_config", quant_cfg},
    };
    write_text_file(st_dir / "config.json", cfg_json.dump(2));

    // Reference unsplit CPU model
    Model ref_model(create_cpu_backend());
    ASSERT_TRUE(ref_model.init(st_path.string().c_str(), MAXCTX)) << ref_model.last_error();

    const std::vector<int32_t> prompt = {1, 4, 9, 15, 22};
    const std::vector<int32_t> decs   = {7, 13, 27};
    std::vector<float> ref_pre;
    ASSERT_TRUE(ref_model.forward_tokens(prompt, 0, ref_pre));
    std::vector<std::vector<float>> ref_dec(decs.size());
    for (size_t s = 0; s < decs.size(); ++s) {
        ASSERT_TRUE(ref_model.forward_tokens({decs[s]}, static_cast<int>(prompt.size() + s), ref_dec[s]));
    }

    // Compile GpuCpu split artifact (2 layers on slave-0, 2 layers on slave-1, external weights!)
    AotCompileOptions opts;
    opts.mode                             = CompileMode::GpuCpu;
    opts.force_split                      = true;
    opts.overrides.forced_gpu_layer_count = 2;
    opts.max_ctx                          = MAXCTX;
    opts.prefill_len                      = 16;
    opts.decode_ctx                       = 16;
    opts.preferred_backend                = "cpu";
    opts.output_path                      = (dir / "fp8_split").string();

    AotCompileResult res;
    std::string err;
    auto cpu_probe = create_cpu_backend();
    ASSERT_TRUE(compile_aot_model(st_path.string(), opts, res, "", nullptr, cpu_probe.get(), &err)) << err;
    ASSERT_TRUE(res.primary_artifact.topology.is_split_active);
    ASSERT_TRUE(res.primary_artifact.bundled_weights_blob.empty());
    ASSERT_EQ(res.written_paths.size(), 3u);

    // Initialize CompiledModelRunner via low-RAM per-slave streaming path!
    CompiledRunnerOptions run_opts;
    run_opts.preferred_backend = "cpu";
    CompiledModelRunner runner;
    ASSERT_TRUE(runner.init(res.written_paths[0], "", run_opts)) << runner.last_error();

    const auto stats = runner.slave_runtime_stats();
    ASSERT_EQ(stats.size(), 2u);
    EXPECT_GT(stats[0].loaded_weight_count, 0u);
    EXPECT_GT(stats[1].loaded_weight_count, 0u);
    EXPECT_LT(stats[0].loaded_weight_count, 39u);
    EXPECT_LT(stats[1].loaded_weight_count, 39u);
    EXPECT_EQ(stats[0].loaded_weight_count + stats[1].loaded_weight_count, 39u);

    std::vector<float> got_pre;
    ASSERT_TRUE(runner.forward_tokens(prompt, 0, got_pre)) << runner.last_error();
    ASSERT_EQ(got_pre.size(), ref_pre.size());
    float max_pre_diff = 0.0f;
    for (size_t i = 0; i < ref_pre.size(); ++i) {
        max_pre_diff = std::max(max_pre_diff, std::fabs(got_pre[i] - ref_pre[i]));
    }
    EXPECT_LT(max_pre_diff, 1e-4f);

    for (size_t s = 0; s < decs.size(); ++s) {
        std::vector<float> got_dec;
        ASSERT_TRUE(runner.forward_tokens({decs[s]}, static_cast<int>(prompt.size() + s), got_dec))
            << runner.last_error();
        ASSERT_EQ(got_dec.size(), ref_dec[s].size());
        float max_d = 0.0f;
        for (size_t i = 0; i < ref_dec[s].size(); ++i) {
            max_d = std::max(max_d, std::fabs(got_dec[i] - ref_dec[s][i]));
        }
        EXPECT_LT(max_d, 1e-4f) << "Decode mismatch at step " << s;
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
