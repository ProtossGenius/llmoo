#include <gtest/gtest.h>

#include "llmoo/backend/backend.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/ops.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/oom/compiler.hpp"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace llmoo;

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

std::vector<float> make_random_vec(size_t n, uint64_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

// ============================================================================
// Phase 3A Tests: 128-Bit OpMask, TOPK, FusedMoeRouterTopK & MOE_DISPATCH
// ============================================================================

TEST(OptimizeMoeAndPagedTest, Step0_OpMask128BitBackwardsCompatibility) {
#ifndef LLMOO_HAS_OPTIMIZE_OPS
    FAIL() << "LLMOO_HAS_OPTIMIZE_OPS must be defined";
#endif
    static_assert(kOpTypeCount <= 128, "OpType must fit in 128-bit OpMask");
    EXPECT_EQ(kOpTypeCount, 68u);

    // Backwards-compatible legacy operations on OpMask
    TargetCapabilities caps;
    caps.supported_ops_mask = 0;
    EXPECT_FALSE(caps.supports_op(OpType::LINEAR));
    EXPECT_FALSE(caps.supports_op(OpType::TOPK));
    EXPECT_FALSE(caps.supports_op(OpType::MOE_DISPATCH));
    EXPECT_FALSE(caps.supports_op(OpType::PAD));
    EXPECT_FALSE(caps.supports_op(OpType::GATHER));
    EXPECT_FALSE(static_cast<bool>(caps.supported_ops_mask));

    caps.supported_ops_mask = ~0ULL;
    EXPECT_TRUE(caps.supports_op(OpType::LINEAR));
    EXPECT_TRUE(caps.supports_op(OpType::SPATIAL_2D));
    EXPECT_TRUE(caps.supports_op(OpType::TOPK));
    EXPECT_TRUE(caps.supports_op(OpType::MOE_DISPATCH));
    EXPECT_TRUE(caps.supports_op(OpType::PAD));
    EXPECT_TRUE(caps.supports_op(OpType::GATHER));
    EXPECT_TRUE(static_cast<bool>(caps.supported_ops_mask));

    // Legacy 64-bit mask &= ~(1ULL << idx) compiles and disables low ops cleanly
    caps.supported_ops_mask &= ~(1ULL << static_cast<int>(OpType::BIDIR_ATTENTION));
    EXPECT_FALSE(caps.supports_op(OpType::BIDIR_ATTENTION));
    EXPECT_TRUE(caps.supports_op(OpType::LINEAR));

    // High-bit (>=64) allow/disallow
    caps.supported_ops_mask = 0;
    caps.allow_op(OpType::PAD);
    EXPECT_TRUE(caps.supports_op(OpType::PAD));
    EXPECT_FALSE(caps.supports_op(OpType::GATHER));
    caps.allow_op(OpType::GATHER);
    EXPECT_TRUE(caps.supports_op(OpType::GATHER));
    caps.disallow_op(OpType::PAD);
    EXPECT_FALSE(caps.supports_op(OpType::PAD));
    EXPECT_TRUE(caps.supports_op(OpType::GATHER));

    EXPECT_EQ(op_bit(OpType::MOE_DISPATCH), uint64_t{1} << 63);
    EXPECT_EQ(op_bit(OpType::CONV3D), OpMask(0ULL, 1ULL << 0));
    EXPECT_EQ(op_bit(OpType::CONV_TRANSPOSE_1D), OpMask(0ULL, 1ULL << 1));
    EXPECT_EQ(op_bit(OpType::PAD), OpMask(0ULL, 1ULL << 2));
    EXPECT_EQ(op_bit(OpType::GATHER), OpMask(0ULL, 1ULL << 3));
    EXPECT_EQ(all_ops_mask(), ~uint64_t{0});
}

TEST(OptimizeMoeAndPagedTest, Phase3A_TopKNumericalAndTieBreak) {
    constexpr int T = 4, E = 6, K = 2;
    // Includes exact tie on row 2 (experts 1 and 4 both equal 0.75 -> expert 1 must win first)
    const std::vector<float> scores = {
        0.10f, 0.90f, 0.20f, 0.60f, 0.30f, 0.05f,
        1.50f, 0.25f, 0.75f, 0.10f, 0.05f, 0.50f,
        0.10f, 0.75f, 0.20f, 0.30f, 0.75f, 0.05f,
        0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f,
    };

    ModelConfig cfg;
    cfg.arch = "topk_test";
    cfg.set("input_dim", E);

    auto backend = create_backend();
    if (!backend || !backend->capabilities().supports_op(OpType::TOPK)) backend = create_cpu_backend();
    ASSERT_NE(backend, nullptr);
    TensorShapeMap shapes;
    ASSERT_TRUE(backend->init_empty(cfg, {}, 42, shapes));

    // Concat probs and indices along last dim so we inspect both outputs cleanly!
    GraphBuilder g("topk_test");
    Slot idx   = g.var("idx");
    Slot probs = g.var("probs");
    g.inputs >> topk(idx, K, /*normalize=*/true, /*routed_scale=*/2.5f) >> probs;
    probs >> concat(idx, -1) >> g.logits;

    CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(compile_ir(g.build(), cfg, shapes, backend->capabilities(), compiled, &err)) << err;

    std::vector<float> out;
    ASSERT_TRUE(backend->forward_batch(compiled, scores, T, out));
    ASSERT_EQ(out.size(), static_cast<size_t>(T * 2 * K));

    // Row 0: top2 = (0.90 @ 1, 0.60 @ 3), norm = (0.6, 0.4), scaled * 2.5 = (1.5, 1.0)
    EXPECT_NEAR(out[0], 1.5f, 1e-4f);
    EXPECT_NEAR(out[1], 1.0f, 1e-4f);
    EXPECT_NEAR(out[2], 1.0f, 1e-4f);
    EXPECT_NEAR(out[3], 3.0f, 1e-4f);

    // Row 1: top2 = (1.50 @ 0, 0.75 @ 2), norm = (2/3, 1/3), scaled * 2.5 = (5/3, 5/6)
    EXPECT_NEAR(out[4], 2.5f * (2.0f / 3.0f), 1e-4f);
    EXPECT_NEAR(out[5], 2.5f * (1.0f / 3.0f), 1e-4f);
    EXPECT_NEAR(out[6], 0.0f, 1e-4f);
    EXPECT_NEAR(out[7], 2.0f, 1e-4f);

    // Row 2: tie 0.75 at expert 1 and 4 -> deterministic smaller index first: idx=(1, 4), probs=(1.25, 1.25)
    EXPECT_NEAR(out[8],  1.25f, 1e-4f);
    EXPECT_NEAR(out[9],  1.25f, 1e-4f);
    EXPECT_NEAR(out[10], 1.0f,  1e-4f);
    EXPECT_NEAR(out[11], 4.0f,  1e-4f);

    // Row 3: all zeros -> fallback uniform 0.5 * 2.5 = 1.25, idx = (0, 1)
    EXPECT_NEAR(out[12], 1.25f, 1e-4f);
    EXPECT_NEAR(out[13], 1.25f, 1e-4f);
    EXPECT_NEAR(out[14], 0.0f,  1e-4f);
    EXPECT_NEAR(out[15], 1.0f,  1e-4f);
}

TEST(OptimizeMoeAndPagedTest, Phase3A_DeepSeekSigmoidBiasRouterAndBucketedGemmParity) {
    constexpr int T  = 19; // intentionally non-multiple of block_m to exercise tile_align padding!
    constexpr int D  = 24;
    constexpr int FF = 32;
    constexpr int E  = 8;
    constexpr int K  = 2;

    for (bool use_leading_e_layout : {false, true}) {
        ModelConfig cfg;
        cfg.arch = "deepseek_moe_test";
        cfg.set("input_dim", D);
        cfg.set("n_embd", D);

        std::vector<ParamSpec> params = {
            {"router.weight",       {D, E},  DType::F32, InitType::XavierUniform},
            {"router.e_score_bias", {E},     DType::F32, InitType::Uniform},
        };
        if (use_leading_e_layout) {
            params.push_back({"moe.experts_gate", {E, D, FF}, DType::F32, InitType::HeNormal});
            params.push_back({"moe.experts_up",   {E, D, FF}, DType::F32, InitType::HeNormal});
            params.push_back({"moe.experts_down", {E, FF, D}, DType::F32, InitType::XavierUniform});
        } else {
            params.push_back({"moe.experts_gate", {D, FF, E}, DType::F32, InitType::HeNormal});
            params.push_back({"moe.experts_up",   {D, FF, E}, DType::F32, InitType::HeNormal});
            params.push_back({"moe.experts_down", {FF, D, E}, DType::F32, InitType::XavierUniform});
        }

        auto backend = create_backend();
        if (!backend || !backend->capabilities().supports_op(OpType::TOPK)) backend = create_cpu_backend();
        ASSERT_NE(backend, nullptr);
        TensorShapeMap shapes;
        ASSERT_TRUE(backend->init_empty(cfg, params, 202603, shapes));

        auto build_graph = [&](bool with_optimize) {
            GraphBuilder g("deepseek_moe");
            Slot probs = g.var("probs");
            Slot idx   = g.var("idx");
            g.inputs >> linear("router.weight")
                     >> sigmoid()
                     >> ew_add_weight("router.e_score_bias")
                     >> topk(idx, K, /*normalize=*/true, /*routed_scale=*/1.5f)
                     >> probs;
            g.inputs >> moe_dispatch_packed(probs, idx, "moe.experts_gate", "moe.experts_up",
                                            "moe.experts_down", /*moe_act=*/0, E, 64)
                     >> g.logits;
            if (with_optimize) {
                MoeScheduleSpec sched;
                sched.target_fn        = "custom_moe";
                sched.strategy         = "dropless_grouped_gemm";
                sched.block_m          = 16;
                sched.fuse_router_topk = true;
                sched.fuse_gate_up_act = true;
                sched.combine_epilogue = "weighted_reduce";
                g.add_moe_schedule(sched);
            }
            return g.build();
        };

        CompiledIR comp_ref, comp_opt;
        std::string err;
        ASSERT_TRUE(compile_ir(build_graph(false), cfg, shapes, backend->capabilities(), comp_ref, &err)) << err;
        ASSERT_TRUE(compile_ir(build_graph(true),  cfg, shapes, backend->capabilities(), comp_opt, &err)) << err;

        // Verify FusedMoeRouterTopK & MoeScheduleSpec propagation
        int ref_fused_rt = 0, opt_fused_rt = 0;
        for (const auto& st : comp_ref.exec_plan) if (st.kind == FusedStepKind::FusedMoeRouterTopK) ++ref_fused_rt;
        for (const auto& st : comp_opt.exec_plan) if (st.kind == FusedStepKind::FusedMoeRouterTopK) ++opt_fused_rt;
        EXPECT_EQ(ref_fused_rt, 0);
        EXPECT_EQ(opt_fused_rt, 1);

        bool found_opt_moe = false;
        for (const auto& op : comp_opt.ir.ops) {
            if (op.op == OpType::MOE_DISPATCH) {
                EXPECT_TRUE(op.attr.moe_grouped_gemm);
                EXPECT_TRUE(op.attr.moe_fuse_gate_up);
                EXPECT_EQ(op.attr.moe_block_m, 16);
                found_opt_moe = true;
            }
        }
        EXPECT_TRUE(found_opt_moe);

        // Verify X-Ray JSON reports @optimize(moe) stats
        auto xray = nlohmann::json::parse(format_compiled_ir_xray_json(comp_opt));
        EXPECT_EQ(xray["fused_counts"]["FusedMoeRouterTopK"].get<int>(), 1);
        ASSERT_TRUE(xray.contains("moe_schedules"));
        ASSERT_EQ(xray["moe_schedules"].size(), 1u);
        EXPECT_EQ(xray["moe_schedules"][0]["block_m"].get<int>(), 16);

        const std::vector<float> x = make_random_vec(static_cast<size_t>(T * D), 777);
        std::vector<float> out_ref, out_opt;
        ASSERT_TRUE(backend->forward_batch(comp_ref, x, T, out_ref));
        ASSERT_TRUE(backend->forward_batch(comp_opt, x, T, out_opt));
        ASSERT_EQ(out_ref.size(), static_cast<size_t>(T * D));
        ASSERT_EQ(out_opt.size(), static_cast<size_t>(T * D));

        const float diff = max_abs_diff(out_ref, out_opt);
        std::printf("[Phase3A %s layout=%s] DeepSeek Sigmoid+Bias Router + Bucketed Grouped GEMM max_diff=%.3e\n",
                    backend->name(), use_leading_e_layout ? "E_D_FF" : "D_FF_E", diff);
        EXPECT_LT(diff, 1e-4f);
        // Ensure non-trivial non-zero output
        float l2 = 0.0f;
        for (float v : out_opt) l2 += v * v;
        EXPECT_GT(l2, 1e-3f);
    }
}

TEST(OptimizeMoeAndPagedTest, Phase3A_SoftmaxRouterPrefixExpertsAndTokenExecutePath) {
    constexpr int V  = 32;
    constexpr int T  = 11;
    constexpr int D  = 16;
    constexpr int FF = 24;
    constexpr int E  = 6;
    constexpr int K  = 2;

    ModelConfig cfg;
    cfg.arch = "moe_lm_test";
    cfg.set("n_vocab", V);
    cfg.set("n_embd", D);
    cfg.set("n_ctx", 64);

    std::vector<ParamSpec> params = {
        {"token_embd.weight", {D, V}, DType::F32, InitType::Normal},
        {"blk.0.norm.weight", {D},    DType::F32, InitType::Ones},
        {"blk.0.gate.weight", {D, E}, DType::F32, InitType::XavierUniform},
        {"output.weight",     {D, V}, DType::F32, InitType::XavierUniform},
    };
    for (int e = 0; e < E; ++e) {
        const std::string p = "blk.0.mlp.experts." + std::to_string(e);
        params.push_back({p + ".gate_proj.weight", {D, FF}, DType::F32, InitType::HeNormal});
        params.push_back({p + ".up_proj.weight",   {D, FF}, DType::F32, InitType::HeNormal});
        params.push_back({p + ".down_proj.weight", {FF, D}, DType::F32, InitType::XavierUniform});
    }

    auto backend = create_backend();
    if (!backend || !backend->capabilities().supports_op(OpType::SOFTMAX) ||
        !backend->capabilities().supports_op(OpType::TOPK)) {
        backend = create_cpu_backend();
    }
    ASSERT_NE(backend, nullptr);
    TensorShapeMap shapes;
    ASSERT_TRUE(backend->init_empty(cfg, params, 1337, shapes));

    // Test SwiGLU (0), GeGLU (1), GELU (2), ReLU (3) on token execute() path!
    const std::vector<int32_t> tokens = {1, 5, 12, 3, 27, 8, 19, 2, 14, 7, 30};
    ASSERT_EQ(static_cast<int>(tokens.size()), T);

    for (int act_mode : {0, 1, 2, 3}) {
        auto build_lm = [&](bool with_opt) {
            GraphBuilder g("moe_lm");
            Slot h = g.var("h");
            g.tokens >> embedding("token_embd.weight") >> h;
            g.for_each_layer(1, [&](int) {
                Slot hn    = g.var("hn");
                Slot probs = g.var("probs");
                Slot idx   = g.var("idx");
                Slot moe_y = g.var("moe_y");
                h >> rmsnorm("blk.0.norm.weight") >> hn;
                hn >> linear("blk.0.gate.weight") >> softmax(-1) >> topk(idx, K, true, 1.0f) >> probs;
                hn >> moe_dispatch_prefix(probs, idx, "blk.0.mlp", act_mode, E, 64) >> moe_y;
                moe_y >> residual_add(h);
            });
            h >> linear("output.weight") >> g.logits;
            if (with_opt) {
                MoeScheduleSpec sched;
                sched.target_fn        = "blk.0.mlp";
                sched.strategy         = "dropless_grouped_gemm";
                sched.block_m          = 64;
                sched.fuse_router_topk = true;
                sched.fuse_gate_up_act = true;
                g.add_moe_schedule(sched);
            }
            return g.build();
        };

        CompiledIR comp_ref, comp_opt;
        std::string err;
        ASSERT_TRUE(compile_ir(build_lm(false), cfg, shapes, backend->capabilities(), comp_ref, &err)) << err;
        ASSERT_TRUE(compile_ir(build_lm(true),  cfg, shapes, backend->capabilities(), comp_opt, &err)) << err;

        int fused_rt = 0;
        for (const auto& st : comp_opt.exec_plan) if (st.kind == FusedStepKind::FusedMoeRouterTopK) ++fused_rt;
        EXPECT_EQ(fused_rt, 1);

        ASSERT_TRUE(backend->init_caches(comp_ref));
        std::vector<float> logits_ref, logits_opt;
        ASSERT_TRUE(backend->execute(comp_ref, tokens, 0, logits_ref));
        ASSERT_TRUE(backend->init_caches(comp_opt));
        ASSERT_TRUE(backend->execute(comp_opt, tokens, 0, logits_opt));
        ASSERT_EQ(logits_ref.size(), static_cast<size_t>(V));
        ASSERT_EQ(logits_opt.size(), static_cast<size_t>(V));

        const float diff = max_abs_diff(logits_ref, logits_opt);
        std::printf("[Phase3A %s act=%d] Softmax Router + Prefix Experts execute() max_diff=%.3e\n",
                    backend->name(), act_mode, diff);
        EXPECT_LT(diff, 1e-4f);
    }
}

// ============================================================================
// Phase 3B Tests: ServingSchedule Soundness, PagedKvPool Radix/SlotState,
//                 and Mixed Prefill+Decode Continuous Ragged Batching Parity
// ============================================================================

struct HybridTestModel {
    ModelConfig            cfg;
    std::vector<ParamSpec> params;
    ModelIR                ir;
};

HybridTestModel build_hybrid_moe_paged_model(int page_size = 16, int swa_window = 8) {
    constexpr int V   = 48;
    constexpr int D   = 32;
    constexpr int NH  = 4;
    constexpr int NKV = 2;
    constexpr int HD  = 8;
    constexpr int KVD = NKV * HD; // 16
    constexpr int FF  = 48;
    constexpr int E   = 4;
    constexpr int K   = 2;

    HybridTestModel m;
    m.cfg.arch = "hybrid_moe_paged_test";
    m.cfg.set("n_vocab",   V);
    m.cfg.set("n_embd",    D);
    m.cfg.set("n_head",    NH);
    m.cfg.set("n_head_kv", NKV);
    m.cfg.set("head_dim",  HD);
    m.cfg.set("n_ctx",     128);
    m.cfg.set("rms_eps",   1e-6f);
    m.cfg.set("rope_base", 10000.0f);

    m.params = {
        {"token_embd.weight",     {D, V},      DType::F32, InitType::Normal},
        // Layer 0: Append KV Attention + @optimize(moe)
        {"blk.0.attn_norm.weight",{D},         DType::F32, InitType::Ones},
        {"blk.0.attn_q.weight",   {D, D},      DType::F32, InitType::XavierUniform},
        {"blk.0.attn_k.weight",   {D, KVD},    DType::F32, InitType::XavierUniform},
        {"blk.0.attn_v.weight",   {D, KVD},    DType::F32, InitType::XavierUniform},
        {"blk.0.attn_o.weight",   {D, D},      DType::F32, InitType::XavierUniform},
        {"blk.0.ffn_norm.weight", {D},         DType::F32, InitType::Ones},
        {"blk.0.moe_gate.weight", {D, E},      DType::F32, InitType::XavierUniform},
        {"blk.0.moe_bias",        {E},         DType::F32, InitType::Uniform},
        {"blk.0.experts_gate",    {D, FF, E},  DType::F32, InitType::HeNormal},
        {"blk.0.experts_up",      {D, FF, E},  DType::F32, InitType::HeNormal},
        {"blk.0.experts_down",    {FF, D, E},  DType::F32, InitType::XavierUniform},
        // Layer 1: Ring SWA Attention + SwiGLU FFN
        {"blk.1.attn_norm.weight",{D},         DType::F32, InitType::Ones},
        {"blk.1.attn_q.weight",   {D, D},      DType::F32, InitType::XavierUniform},
        {"blk.1.attn_k.weight",   {D, KVD},    DType::F32, InitType::XavierUniform},
        {"blk.1.attn_v.weight",   {D, KVD},    DType::F32, InitType::XavierUniform},
        {"blk.1.attn_o.weight",   {D, D},      DType::F32, InitType::XavierUniform},
        {"blk.1.ffn_norm.weight", {D},         DType::F32, InitType::Ones},
        {"blk.1.ffn_gate.weight", {D, FF},     DType::F32, InitType::HeNormal},
        {"blk.1.ffn_up.weight",   {D, FF},     DType::F32, InitType::HeNormal},
        {"blk.1.ffn_down.weight", {FF, D},     DType::F32, InitType::XavierUniform},
        // Hybrid Set SlotState projection + Output head
        {"ssm_state_proj.weight", {D, D},      DType::F32, InitType::XavierUniform},
        {"output_norm.weight",    {D},         DType::F32, InitType::Ones},
        {"output.weight",         {D, V},      DType::F32, InitType::XavierUniform},
    };

    GraphBuilder g("hybrid_moe_paged");
    auto k_cache     = g.cached_var("k_cache",     128,        DType::F32);
    auto v_cache     = g.cached_var("v_cache",     128,        DType::F32);
    auto k_swa_cache = g.cached_var("k_swa_cache", swa_window, DType::F32);
    auto v_swa_cache = g.cached_var("v_swa_cache", swa_window, DType::F32);
    auto ssm_state   = g.cached_var("ssm_state",   1,          DType::F32);

    Slot h = g.var("h");
    g.tokens >> embedding("token_embd.weight") >> h;

    // Layer 0: Append KV + Custom MoE
    g.current_layer = 0;
    {
        Slot hn = g.var("l0_hn");
        Slot q  = g.var("l0_q");
        Slot k  = g.var("l0_k");
        Slot v  = g.var("l0_v");
        Slot ao = g.var("l0_ao");
        h >> rmsnorm("blk.0.attn_norm.weight") >> hn;
        hn >> linear("blk.0.attn_q.weight") >> rope_neox() >> q;
        hn >> linear("blk.0.attn_k.weight") >> rope_neox() >> cache_append(k_cache) >> k;
        hn >> linear("blk.0.attn_v.weight") >> cache_append(v_cache) >> v;
        q  >> gqa_attention(k, v) >> linear("blk.0.attn_o.weight") >> ao;
        ao >> residual_add(h);

        Slot fn    = g.var("l0_fn");
        Slot probs = g.var("l0_probs");
        Slot idx   = g.var("l0_idx");
        Slot mo    = g.var("l0_mo");
        h >> rmsnorm("blk.0.ffn_norm.weight") >> fn;
        fn >> linear("blk.0.moe_gate.weight") >> sigmoid() >> ew_add_weight("blk.0.moe_bias")
           >> topk(idx, K, true, 1.25f) >> probs;
        fn >> moe_dispatch_packed(probs, idx, "blk.0.experts_gate", "blk.0.experts_up",
                                  "blk.0.experts_down", 0, E, 16) >> mo;
        mo >> residual_add(h);
    }

    // Layer 1: Ring SWA KV (window = swa_window) + SwiGLU FFN
    g.current_layer = 1;
    {
        Slot hn = g.var("l1_hn");
        Slot q  = g.var("l1_q");
        Slot k  = g.var("l1_k");
        Slot v  = g.var("l1_v");
        Slot ao = g.var("l1_ao");
        h >> rmsnorm("blk.1.attn_norm.weight") >> hn;
        hn >> linear("blk.1.attn_q.weight") >> rope_neox() >> q;
        hn >> linear("blk.1.attn_k.weight") >> rope_neox() >> cache_ring(k_swa_cache, swa_window) >> k;
        hn >> linear("blk.1.attn_v.weight") >> cache_ring(v_swa_cache, swa_window) >> v;
        OpAttr swa_attr{};
        swa_attr.ring_len = swa_window;
        q  >> gqa_attention(k, v, swa_attr) >> linear("blk.1.attn_o.weight") >> ao;
        ao >> residual_add(h);

        Slot fn   = g.var("l1_fn");
        Slot gate = g.var("l1_gate");
        Slot up   = g.var("l1_up");
        Slot fo   = g.var("l1_fo");
        h  >> rmsnorm("blk.1.ffn_norm.weight") >> fn;
        fn >> linear("blk.1.ffn_gate.weight") >> gate;
        fn >> linear("blk.1.ffn_up.weight") >> up;
        up >> swiglu(gate) >> linear("blk.1.ffn_down.weight") >> fo;
        fo >> residual_add(h);
    }
    g.current_layer = -1;

    // Hybrid Set SlotState cache write + residual + LM head
    Slot st = g.var("st_out");
    h >> linear("ssm_state_proj.weight") >> cache_set(ssm_state) >> st;
    st >> residual_add(h);
    h >> rmsnorm("output_norm.weight") >> linear("output.weight") >> g.logits;

    MoeScheduleSpec moe_sched;
    moe_sched.target_fn        = "custom_moe";
    moe_sched.strategy         = "dropless_grouped_gemm";
    moe_sched.block_m          = 16;
    moe_sched.fuse_router_topk = true;
    moe_sched.fuse_gate_up_act = true;
    g.add_moe_schedule(moe_sched);

    ServingScheduleSpec srv;
    srv.enabled            = true;
    srv.ragged_batch       = true;
    srv.max_total_tokens   = 2048;
    srv.explicit_pos_ids   = true;
    srv.prefill_kernel     = "ragged_flash_varlen";
    srv.decode_kernel      = "paged_split_kv";
    srv.radix_prefix_cache = true;
    srv.cache_specs = {
        {"k_cache",     VirtualCacheKind::PagedAppend, page_size, 0,          256},
        {"v_cache",     VirtualCacheKind::PagedAppend, page_size, 0,          256},
        {"k_swa_cache", VirtualCacheKind::PagedRing,   page_size, swa_window, 256},
        {"v_swa_cache", VirtualCacheKind::PagedRing,   page_size, swa_window, 256},
        {"ssm_state",   VirtualCacheKind::SlotState,   0,         0,          64},
    };
    g.set_serving_schedule(srv);

    m.ir = g.build();
    return m;
}

TEST(OptimizeMoeAndPagedTest, Phase3B_ServingScheduleCacheAlgebraSoundness) {
#ifndef LLMOO_HAS_SERVING_SCHEDULE
    FAIL() << "LLMOO_HAS_SERVING_SCHEDULE must be defined";
#endif
    auto m = build_hybrid_moe_paged_model(16, 8);
    TensorShapeMap shapes;
    for (const auto& p : m.params) shapes[p.name] = TensorShape{p.shape, p.dtype, 0};

    // 1. Valid hybrid schedule compiles cleanly and populates X-Ray JSON
    CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(compile_ir(m.ir, m.cfg, shapes, compiled, &err)) << err;
    EXPECT_TRUE(compiled.serving_schedule.enabled);
    EXPECT_TRUE(compiled.serving_schedule.ragged_batch);
    EXPECT_EQ(compiled.serving_schedule.cache_specs.size(), 5u);

    auto xray = nlohmann::json::parse(format_compiled_ir_xray_json(compiled));
    EXPECT_TRUE(xray["serving_schedule"]["enabled"].get<bool>());
    EXPECT_TRUE(xray["serving_schedule"]["ragged_batch"].get<bool>());
    EXPECT_TRUE(xray["serving_schedule"]["radix_prefix_cache"].get<bool>());
    EXPECT_EQ(xray["serving_schedule"]["cache_specs"].size(), 5u);

    // 2. Soundness rejection: PagedAppend on a Set cache MUST be rejected!
    {
        ModelIR bad = m.ir;
        bad.serving_schedule.cache_specs.back() = {"ssm_state", VirtualCacheKind::PagedAppend, 16, 0, 64};
        CompiledIR tmp;
        std::string berr;
        EXPECT_FALSE(compile_ir(bad, m.cfg, shapes, tmp, &berr));
        EXPECT_NE(berr.find("PagedAppend"), std::string::npos) << berr;
        EXPECT_NE(berr.find("Set"), std::string::npos) << berr;
    }

    // 3. Soundness rejection: PagedAppend on a Ring cache MUST be rejected!
    {
        ModelIR bad = m.ir;
        bad.serving_schedule.cache_specs[2] = {"k_swa_cache", VirtualCacheKind::PagedAppend, 16, 0, 64};
        CompiledIR tmp;
        std::string berr;
        EXPECT_FALSE(compile_ir(bad, m.cfg, shapes, tmp, &berr));
        EXPECT_NE(berr.find("Ring"), std::string::npos) << berr;
    }

    // 4. Soundness rejection: PagedRing on an Append cache MUST be rejected!
    {
        ModelIR bad = m.ir;
        bad.serving_schedule.cache_specs[0] = {"k_cache", VirtualCacheKind::PagedRing, 16, 8, 64};
        CompiledIR tmp;
        std::string berr;
        EXPECT_FALSE(compile_ir(bad, m.cfg, shapes, tmp, &berr));
        EXPECT_NE(berr.find("PagedRing"), std::string::npos) << berr;
    }

    // 5. Soundness rejection: SlotState on an Append cache MUST be rejected!
    {
        ModelIR bad = m.ir;
        bad.serving_schedule.cache_specs[0] = {"k_cache", VirtualCacheKind::SlotState, 0, 0, 64};
        CompiledIR tmp;
        std::string berr;
        EXPECT_FALSE(compile_ir(bad, m.cfg, shapes, tmp, &berr));
        EXPECT_NE(berr.find("SlotState"), std::string::npos) << berr;
    }
}

TEST(OptimizeMoeAndPagedTest, Phase3B_PagedKvPoolRadixPrefixAndSlotStateLifecycle) {
    auto m = build_hybrid_moe_paged_model(16, 8);
    TensorShapeMap shapes;
    for (const auto& p : m.params) shapes[p.name] = TensorShape{p.shape, p.dtype, 0};

    CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(compile_ir(m.ir, m.cfg, shapes, compiled, &err)) << err;

    PagedKvPool pool;
    ASSERT_TRUE(pool.init(compiled, /*num_pages=*/32, /*page_size=*/16, /*max_concurrent_seqs=*/16));
    EXPECT_EQ(pool.num_free_pages(), 32);
    EXPECT_EQ(pool.num_free_state_slots(), 64); // ServingSchedule requested 64 for ssm_state

    const std::vector<int32_t> prefix = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    std::vector<int32_t> seq0 = prefix;
    seq0.insert(seq0.end(), {20, 21, 22, 23});

    std::vector<int> pt0;
    int matched0 = -1;
    pool.acquire_prefix_pages(seq0, pt0, matched0);
    EXPECT_EQ(matched0, 0);
    ASSERT_TRUE(pool.ensure_seq_pages(pt0, static_cast<int>(seq0.size())));
    ASSERT_EQ(pt0.size(), 2u);
    int32_t slot0 = pool.acquire_state_slot();
    EXPECT_GE(slot0, 0);
    pool.register_prefix_pages(seq0, pt0);
    EXPECT_EQ(pool.page_ref_count(pt0[0]), 2); // seq0 + radix pin
    EXPECT_EQ(pool.page_ref_count(pt0[1]), 1); // partial page, not radix-pinned

    // Seq 1 shares exact 16-token prefix -> zero-copy hit on physical page pt0[0]!
    std::vector<int32_t> seq1 = prefix;
    seq1.insert(seq1.end(), {30, 31, 32});
    std::vector<int> pt1;
    int matched1 = -1;
    pool.acquire_prefix_pages(seq1, pt1, matched1);
    EXPECT_EQ(matched1, 16);
    ASSERT_EQ(pt1.size(), 1u);
    EXPECT_EQ(pt1[0], pt0[0]);
    EXPECT_EQ(pool.page_ref_count(pt0[0]), 3); // seq0 + seq1 + radix pin
    ASSERT_TRUE(pool.ensure_seq_pages(pt1, static_cast<int>(seq1.size())));
    ASSERT_EQ(pt1.size(), 2u);
    EXPECT_NE(pt1[1], pt0[1]);
    int32_t slot1 = pool.acquire_state_slot();
    EXPECT_NE(slot1, slot0);

    // Release both sequences & evict unused radix pages -> zero leaks!
    pool.release_seq(pt0, slot0);
    pool.release_seq(pt1, slot1);
    EXPECT_EQ(pool.page_ref_count(pt0[0]), 1); // still cached by Radix tree until evicted
    pool.evict_unused_radix_pages();
    EXPECT_EQ(pool.num_free_pages(), 32);
    EXPECT_EQ(pool.num_free_state_slots(), 64);
}

TEST(OptimizeMoeAndPagedTest, Phase3B_MixedPrefillDecodeRaggedPagedHybridAndRadixParity) {
    constexpr int kPageSize  = 16;
    constexpr int kSwaWindow = 8;

    auto m = build_hybrid_moe_paged_model(kPageSize, kSwaWindow);
    auto backend = create_backend();
    if (!backend || !backend->capabilities().supports_op(OpType::TOPK)) backend = create_cpu_backend();
    ASSERT_NE(backend, nullptr);

    TensorShapeMap shapes;
    ASSERT_TRUE(backend->init_empty(m.cfg, m.params, 202604, shapes));

    CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(compile_ir(m.ir, m.cfg, shapes, backend->capabilities(), compiled, &err)) << err;
    ASSERT_TRUE(backend->init_caches(compiled));

    // Shared 16-token system prefix (1 exact page for Radix zero-copy sharing!)
    const std::vector<int32_t> shared_prefix = {
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 2, 6, 10, 14
    };
    ASSERT_EQ(static_cast<int>(shared_prefix.size()), kPageSize);

    // 3 variable-length sequences:
    //   Seq 0: shared_prefix (16) + 4 suffix tokens + 2 decode tokens = 22 tokens
    //   Seq 1: shared_prefix (16) + 3 suffix tokens + 2 decode tokens = 21 tokens (Radix prefix hit!)
    //   Seq 2: 7 unique prompt tokens + 2 decode tokens               = 9 tokens  (no shared prefix)
    std::vector<int32_t> seq0_prompt = shared_prefix;
    seq0_prompt.insert(seq0_prompt.end(), {5, 9, 13, 17});
    const int32_t seq0_dec1 = 21, seq0_dec2 = 25;

    std::vector<int32_t> seq1_prompt = shared_prefix;
    seq1_prompt.insert(seq1_prompt.end(), {4, 8, 12});
    const int32_t seq1_dec1 = 16, seq1_dec2 = 20;

    const std::vector<int32_t> seq2_prompt = {41, 37, 33, 29, 25, 21, 18};
    const int32_t seq2_dec1 = 1, seq2_dec2 = 44;

    // 1. Ground-Truth Sequential B=1 Reference Execution (token-by-token so Ring(W=8) is exact!)
    auto run_b1_sequence = [&](const std::vector<int32_t>& prompt,
                               int32_t dec1,
                               int32_t dec2,
                               std::vector<float>& out_after_prompt,
                               std::vector<float>& out_after_dec1,
                               std::vector<float>& out_after_dec2) {
        backend->reset_caches();
        std::vector<float> logits;
        for (size_t i = 0; i < prompt.size(); ++i) {
            ASSERT_TRUE(backend->execute(compiled, {prompt[i]}, static_cast<int>(i), logits));
        }
        out_after_prompt = logits;
        ASSERT_TRUE(backend->execute(compiled, {dec1}, static_cast<int>(prompt.size()), out_after_dec1));
        ASSERT_TRUE(backend->execute(compiled, {dec2}, static_cast<int>(prompt.size()) + 1, out_after_dec2));
    };

    std::vector<float> ref_s0_p, ref_s0_d1, ref_s0_d2;
    std::vector<float> ref_s1_p, ref_s1_d1, ref_s1_d2;
    std::vector<float> ref_s2_p, ref_s2_d1, ref_s2_d2;
    run_b1_sequence(seq0_prompt, seq0_dec1, seq0_dec2, ref_s0_p, ref_s0_d1, ref_s0_d2);
    run_b1_sequence(seq1_prompt, seq1_dec1, seq1_dec2, ref_s1_p, ref_s1_d1, ref_s1_d2);
    run_b1_sequence(seq2_prompt, seq2_dec1, seq2_dec2, ref_s2_p, ref_s2_d1, ref_s2_d2);
    const int V = static_cast<int>(ref_s0_p.size());
    ASSERT_EQ(V, m.cfg.get_int("n_vocab"));

    // 2. Continuous Ragged Batching + PagedAttention + Radix Prefix Tree + Hybrid Set SlotState!
    PagedKvPool pool;
    ASSERT_TRUE(pool.init(compiled, /*num_pages=*/32, kPageSize, /*max_concurrent_seqs=*/16));

    // ---- Ragged Step 1: Prefill Seq 0 (20 tokens) & register shared 16-token prefix in Radix tree ----
    std::vector<int> pt0;
    int matched0 = 0;
    pool.acquire_prefix_pages(seq0_prompt, pt0, matched0);
    EXPECT_EQ(matched0, 0);
    ASSERT_TRUE(pool.ensure_seq_pages(pt0, static_cast<int>(seq0_prompt.size())));
    int32_t slot0 = pool.acquire_state_slot();
    ASSERT_GE(slot0, 0);

    RaggedBatchEnvelope env1;
    env1.tokens_flat = seq0_prompt;
    env1.pos_ids.resize(seq0_prompt.size());
    env1.seq_ids.assign(seq0_prompt.size(), 0);
    for (size_t i = 0; i < seq0_prompt.size(); ++i) env1.pos_ids[i] = static_cast<int32_t>(i);
    env1.cu_seqlens   = {0, static_cast<int32_t>(seq0_prompt.size())};
    env1.context_lens = {static_cast<int32_t>(seq0_prompt.size())};
    env1.page_tables  = {pt0};
    env1.state_slots  = {slot0};

    std::vector<float> step1_logits;
    ASSERT_TRUE(backend->execute_ragged_paged(compiled, env1, pool, step1_logits));
    ASSERT_EQ(step1_logits.size(), static_cast<size_t>(V));
    const float diff_s0_p = max_abs_diff(step1_logits, ref_s0_p);
    EXPECT_LT(diff_s0_p, 1e-4f);

    // Register Seq 0's complete page 0 (shared_prefix) in Radix Prefix Tree
    pool.register_prefix_pages(seq0_prompt, pt0);

    // ---- Ragged Step 2: MIXED Decode(Seq 0) + Radix-Shared Suffix Prefill(Seq 1) + Fresh Prefill(Seq 2) ----
    // Seq 0 decodes 1 token at pos=20
    ASSERT_TRUE(pool.ensure_seq_pages(pt0, static_cast<int>(seq0_prompt.size()) + 1));

    // Seq 1 hits Radix Prefix Tree for the first 16 tokens -> ZERO-COPY shares physical page pt0[0]!
    std::vector<int> pt1;
    int matched1 = 0;
    pool.acquire_prefix_pages(seq1_prompt, pt1, matched1);
    EXPECT_EQ(matched1, kPageSize);
    ASSERT_EQ(pt1.size(), 1u);
    EXPECT_EQ(pt1[0], pt0[0]); // Verified zero-copy Radix prefix page sharing!
    ASSERT_TRUE(pool.ensure_seq_pages(pt1, static_cast<int>(seq1_prompt.size())));
    int32_t slot1 = pool.acquire_state_slot();
    ASSERT_GE(slot1, 0);
    EXPECT_NE(slot1, slot0);

    // Seq 2 prefills 7 fresh tokens (no Radix hit)
    std::vector<int> pt2;
    int matched2 = 0;
    pool.acquire_prefix_pages(seq2_prompt, pt2, matched2);
    EXPECT_EQ(matched2, 0);
    ASSERT_TRUE(pool.ensure_seq_pages(pt2, static_cast<int>(seq2_prompt.size())));
    int32_t slot2 = pool.acquire_state_slot();
    ASSERT_GE(slot2, 0);
    EXPECT_NE(slot2, slot0);
    EXPECT_NE(slot2, slot1);

    RaggedBatchEnvelope env2;
    env2.cu_seqlens.push_back(0);
    // Seq 0: 1 decode token at pos = 20
    env2.tokens_flat.push_back(seq0_dec1);
    env2.pos_ids.push_back(static_cast<int32_t>(seq0_prompt.size()));
    env2.seq_ids.push_back(0);
    env2.cu_seqlens.push_back(static_cast<int32_t>(env2.tokens_flat.size()));
    // Seq 1: 3 suffix prefill tokens at pos = 16, 17, 18 (reusing shared Radix page 0!)
    for (size_t i = static_cast<size_t>(matched1); i < seq1_prompt.size(); ++i) {
        env2.tokens_flat.push_back(seq1_prompt[i]);
        env2.pos_ids.push_back(static_cast<int32_t>(i));
        env2.seq_ids.push_back(1);
    }
    env2.cu_seqlens.push_back(static_cast<int32_t>(env2.tokens_flat.size()));
    // Seq 2: 7 fresh prefill tokens at pos = 0..6
    for (size_t i = 0; i < seq2_prompt.size(); ++i) {
        env2.tokens_flat.push_back(seq2_prompt[i]);
        env2.pos_ids.push_back(static_cast<int32_t>(i));
        env2.seq_ids.push_back(2);
    }
    env2.cu_seqlens.push_back(static_cast<int32_t>(env2.tokens_flat.size()));
    env2.context_lens = {
        static_cast<int32_t>(seq0_prompt.size()) + 1,
        static_cast<int32_t>(seq1_prompt.size()),
        static_cast<int32_t>(seq2_prompt.size()),
    };
    env2.page_tables = {pt0, pt1, pt2};
    env2.state_slots = {slot0, slot1, slot2};
    ASSERT_EQ(static_cast<int>(env2.tokens_flat.size()), 1 + 3 + 7);

    std::vector<float> step2_logits;
    ASSERT_TRUE(backend->execute_ragged_paged(compiled, env2, pool, step2_logits));
    ASSERT_EQ(step2_logits.size(), static_cast<size_t>(3 * V));

    std::vector<float> got_s0_d1(step2_logits.begin() + 0 * V, step2_logits.begin() + 1 * V);
    std::vector<float> got_s1_p (step2_logits.begin() + 1 * V, step2_logits.begin() + 2 * V);
    std::vector<float> got_s2_p (step2_logits.begin() + 2 * V, step2_logits.begin() + 3 * V);

    const float diff_s0_d1 = max_abs_diff(got_s0_d1, ref_s0_d1);
    const float diff_s1_p  = max_abs_diff(got_s1_p,  ref_s1_p);
    const float diff_s2_p  = max_abs_diff(got_s2_p,  ref_s2_p);
    EXPECT_LT(diff_s0_d1, 1e-4f);
    EXPECT_LT(diff_s1_p,  1e-4f);
    EXPECT_LT(diff_s2_p,  1e-4f);

    // Verify isolated Set SlotState slots hold distinct per-sequence states (zero contamination!)
    auto st0 = pool.read_slot_state("ssm_state", 0, slot0);
    auto st1 = pool.read_slot_state("ssm_state", 0, slot1);
    auto st2 = pool.read_slot_state("ssm_state", 0, slot2);
    ASSERT_EQ(st0.size(), static_cast<size_t>(m.cfg.get_int("n_embd")));
    EXPECT_GT(max_abs_diff(st0, st1), 1e-4f);
    EXPECT_GT(max_abs_diff(st0, st2), 1e-4f);
    EXPECT_GT(max_abs_diff(st1, st2), 1e-4f);

    // ---- Ragged Step 3: Batched Continuous Decode of ALL 3 Sequences at Heterogeneous Context Lengths ----
    ASSERT_TRUE(pool.ensure_seq_pages(pt0, static_cast<int>(seq0_prompt.size()) + 2));
    ASSERT_TRUE(pool.ensure_seq_pages(pt1, static_cast<int>(seq1_prompt.size()) + 1));
    ASSERT_TRUE(pool.ensure_seq_pages(pt2, static_cast<int>(seq2_prompt.size()) + 1));

    RaggedBatchEnvelope env3;
    env3.tokens_flat  = {seq0_dec2, seq1_dec1, seq2_dec1};
    env3.pos_ids      = {
        static_cast<int32_t>(seq0_prompt.size()) + 1,
        static_cast<int32_t>(seq1_prompt.size()),
        static_cast<int32_t>(seq2_prompt.size()),
    };
    env3.seq_ids      = {0, 1, 2};
    env3.cu_seqlens   = {0, 1, 2, 3};
    env3.context_lens = {
        static_cast<int32_t>(seq0_prompt.size()) + 2,
        static_cast<int32_t>(seq1_prompt.size()) + 1,
        static_cast<int32_t>(seq2_prompt.size()) + 1,
    };
    env3.page_tables  = {pt0, pt1, pt2};
    env3.state_slots  = {slot0, slot1, slot2};

    std::vector<float> step3_logits;
    ASSERT_TRUE(backend->execute_ragged_paged(compiled, env3, pool, step3_logits));
    ASSERT_EQ(step3_logits.size(), static_cast<size_t>(3 * V));

    std::vector<float> got_s0_d2(step3_logits.begin() + 0 * V, step3_logits.begin() + 1 * V);
    std::vector<float> got_s1_d1(step3_logits.begin() + 1 * V, step3_logits.begin() + 2 * V);
    std::vector<float> got_s2_d1(step3_logits.begin() + 2 * V, step3_logits.begin() + 3 * V);

    const float diff_s0_d2 = max_abs_diff(got_s0_d2, ref_s0_d2);
    const float diff_s1_d1 = max_abs_diff(got_s1_d1, ref_s1_d1);
    const float diff_s2_d1 = max_abs_diff(got_s2_d1, ref_s2_d1);
    EXPECT_LT(diff_s0_d2, 1e-4f);
    EXPECT_LT(diff_s1_d1, 1e-4f);
    EXPECT_LT(diff_s2_d1, 1e-4f);

    const float worst_diff = std::max({diff_s0_p, diff_s0_d1, diff_s1_p, diff_s2_p, diff_s0_d2, diff_s1_d1, diff_s2_d1});
    std::printf("[Phase3B %s] Mixed Prefill+Decode Ragged Paged (Append+Ring+Set+MoE+Radix) worst_max_diff=%.3e\n",
                backend->name(), worst_diff);

    // Cleanly reclaim all pages & state slots
    pool.release_seq(pt0, slot0);
    pool.release_seq(pt1, slot1);
    pool.release_seq(pt2, slot2);
    pool.evict_unused_radix_pages();
    EXPECT_EQ(pool.num_free_pages(), pool.num_pages());
    EXPECT_EQ(pool.num_free_state_slots(), pool.max_concurrent_seqs());
}

TEST(OptimizeMoeAndPagedTest, EndToEndOomOptimizeCustomMoeAndPagedServing) {
    const std::string repo_root =
#ifdef LLMOO_SOURCE_DIR
        std::string(LLMOO_SOURCE_DIR);
#else
        std::string(".");
#endif

    // 1. Compile inline inference-only custom MoE `.oom` with @optimize(custom_moe) -> compile_ir -> execute
    //    (Non-differentiable custom MoE blocks are NOT placed in arch/blocks/*.oom; MoE training uses native ops.)
    {
        const std::string oom_src = R"oom(
fn arch(cfg: Config) -> Arch {
    let n_embd         = cfg.int("n_embd", 2048);
    let n_ff           = cfg.int("n_ff", 1024);
    let n_experts      = cfg.int("n_experts", 64);
    let n_experts_used = cfg.int("n_experts_used", 6);
    let routed_scale   = cfg.float("routed_scaling_factor", 1.0);

    weight ffn_norm("ffn_norm.weight"):         f32[n_embd]                  init(ones);
    weight router_w("mlp.gate.weight"):         f32[n_embd, n_experts]       init(xavier_uniform);
    weight router_bias("mlp.e_score_bias"):     f32[n_experts]               init(zeros);
    weight exp_gate("mlp.experts_gate.weight"): f32[n_experts, n_embd, n_ff] init(he_normal);
    weight exp_up("mlp.experts_up.weight"):     f32[n_experts, n_embd, n_ff] init(he_normal);
    weight exp_down("mlp.experts_down.weight"): f32[n_experts, n_ff, n_embd] init(xavier_uniform);
}

fn custom_moe(a: Arch, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] {
    let h = x >> rmsnorm(a.ffn_norm);
    let scores = (h >> linear(a.router_w) >> sigmoid()) + a.router_bias;
    let (probs, idx) = scores >> topk(k=a.n_experts_used, normalize=true, scale=a.routed_scale);
    return h >> dispatch_experts(idx, probs, a.exp_gate, a.exp_up, a.exp_down, act="swiglu") >> add(x);
}

@optimize(custom_moe)
fn opt_moe(s: MoeSchedule) {
    s.strategy("dropless_grouped_gemm");
    s.tile_align(block_m=64);
    s.fuse_router_topk(true);
    s.fuse_gate_up_act(true);
    s.combine_epilogue("weighted_reduce");
}

fn forward(a: Arch, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] {
    return x >> custom_moe(a);
}
)oom";

        ModelConfig cfg;
        cfg.arch = "custom_moe";
        cfg.set("n_embd", 32);
        cfg.set("n_ff", 48);
        cfg.set("n_experts", 6);
        cfg.set("n_experts_used", 2);
        cfg.set("routed_scaling_factor", 1.25f);
        cfg.set("input_dim", 32);

        std::vector<ParamSpec> params;
        std::string err;
        ASSERT_TRUE(oom::extract_oom_param_specs(oom_src, cfg, params, &err, repo_root + "/arch")) << err;
        ASSERT_GE(params.size(), 6u);

        auto backend = create_backend();
        if (!backend || !backend->capabilities().supports_op(OpType::TOPK)) backend = create_cpu_backend();
        ASSERT_NE(backend, nullptr);
        TensorShapeMap shapes;
        ASSERT_TRUE(backend->init_empty(cfg, params, 7771, shapes));

        ModelIR ir;
        ASSERT_TRUE(oom::compile_oom_to_ir(oom_src, cfg, shapes, ir, &err, repo_root + "/arch")) << err;
        ASSERT_EQ(ir.moe_schedules.size(), 1u);
        EXPECT_EQ(ir.moe_schedules[0].target_fn, "custom_moe");
        EXPECT_EQ(ir.moe_schedules[0].strategy, "dropless_grouped_gemm");
        EXPECT_EQ(ir.moe_schedules[0].block_m, 64);
        EXPECT_TRUE(ir.moe_schedules[0].fuse_router_topk);
        EXPECT_TRUE(ir.moe_schedules[0].fuse_gate_up_act);

        CompiledIR comp_opt;
        ASSERT_TRUE(compile_ir(ir, cfg, shapes, backend->capabilities(), comp_opt, &err)) << err;
        int fused_rt = 0;
        for (const auto& st : comp_opt.exec_plan) {
            if (st.kind == FusedStepKind::FusedMoeRouterTopK) ++fused_rt;
        }
        EXPECT_EQ(fused_rt, 1);

        // Compare @optimize schedule vs reference (schedule cleared)
        ModelIR ir_ref = ir;
        ir_ref.moe_schedules.clear();
        CompiledIR comp_ref;
        ASSERT_TRUE(compile_ir(ir_ref, cfg, shapes, backend->capabilities(), comp_ref, &err)) << err;

        constexpr int T = 7;
        const auto x_in = make_random_vec(static_cast<size_t>(T * 32), 9901, -0.75f, 0.75f);
        std::vector<float> out_ref, out_opt;
        ASSERT_TRUE(backend->forward_batch(comp_ref, x_in, T, out_ref));
        ASSERT_TRUE(backend->forward_batch(comp_opt, x_in, T, out_opt));
        ASSERT_EQ(out_opt.size(), static_cast<size_t>(T * 32));
        for (float v : out_opt) ASSERT_TRUE(std::isfinite(v));
        const float diff = max_abs_diff(out_ref, out_opt);
        EXPECT_LT(diff, 1e-4f);
        std::printf("[E2E .oom custom_moe %s] max_diff=%.3e\n", backend->name(), diff);
    }

    // 2. End-to-end .oom with @optimize(forward) ServingSchedule + @optimize(moe_layer) -> execute_ragged_paged
    {
        const std::string oom_src = R"(
fn arch(cfg: Config) -> Arch {
    let n_vocab  = cfg.int("n_vocab", 48);
    let n_embd   = cfg.int("n_embd", 32);
    let n_head   = cfg.int("n_head", 4);
    let n_kv     = cfg.int("n_kv", 2);
    let head_dim = cfg.int("head_dim", 8);
    let kv_dim   = cfg.int("kv_dim", 16);
    let n_ff     = cfg.int("n_ff", 48);
    let n_exp    = cfg.int("n_experts", 4);
    let n_used   = cfg.int("n_experts_used", 2);
    let n_ctx    = cfg.int("n_ctx", 64);
    let swa_win  = cfg.int("swa_window", 8);

    weight emb("token_embd.weight"):          f32[n_embd, n_vocab]       init(normal);
    weight norm0("blk.0.norm.weight"):        f32[n_embd]                init(ones);
    weight wq0("blk.0.wq.weight"):            f32[n_embd, n_embd]        init(xavier_uniform);
    weight wk0("blk.0.wk.weight"):            f32[n_embd, kv_dim]        init(xavier_uniform);
    weight wv0("blk.0.wv.weight"):            f32[n_embd, kv_dim]        init(xavier_uniform);
    weight wo0("blk.0.wo.weight"):            f32[n_embd, n_embd]        init(xavier_uniform);
    weight swa_n("blk.0.swa_norm.weight"):    f32[n_embd]                init(ones);
    weight swq("blk.0.swa_wq.weight"):        f32[n_embd, n_embd]        init(xavier_uniform);
    weight swk("blk.0.swa_wk.weight"):        f32[n_embd, kv_dim]        init(xavier_uniform);
    weight swv("blk.0.swa_wv.weight"):        f32[n_embd, kv_dim]        init(xavier_uniform);
    weight swo("blk.0.swa_wo.weight"):        f32[n_embd, n_embd]        init(xavier_uniform);
    weight ssm_w("blk.0.ssm.weight"):         f32[n_embd, n_embd]        init(xavier_uniform);
    weight ffn_n("blk.0.ffn_norm.weight"):    f32[n_embd]                init(ones);
    weight gate("blk.0.router.weight"):       f32[n_embd, n_exp]         init(xavier_uniform);
    weight egate("blk.0.exp_gate.weight"):    f32[n_exp, n_embd, n_ff]   init(he_normal);
    weight eup("blk.0.exp_up.weight"):        f32[n_exp, n_embd, n_ff]   init(he_normal);
    weight edown("blk.0.exp_down.weight"):    f32[n_exp, n_ff, n_embd]   init(xavier_uniform);
    weight out_n("output_norm.weight"):       f32[n_embd]                init(ones);
    weight lm_head("output.weight"):          f32[n_embd, n_vocab]       init(xavier_uniform);

    cache k_cache:   Append<f32>[n_ctx, kv_dim];
    cache v_cache:   Append<f32>[n_ctx, kv_dim];
    cache swa_k:     Ring<f32>[swa_win, kv_dim];
    cache swa_v:     Ring<f32>[swa_win, kv_dim];
    cache ssm_state: Set<f32>[1, n_embd];
}

fn moe_blk(a: Arch, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] {
    let h = x >> rmsnorm(a.ffn_n);
    let scores = h >> linear(a.gate) >> softmax(-1);
    let (probs, idx) = scores >> topk(k=a.n_used, normalize=true, scale=1.0);
    return h >> dispatch_experts(idx, probs, a.egate, a.eup, a.edown, act="swiglu") >> add(x);
}

@optimize(moe_blk)
fn opt_moe(s: MoeSchedule) {
    s.strategy("dropless_grouped_gemm");
    s.tile_align(block_m=32);
    s.fuse_router_topk(true);
    s.fuse_gate_up_act(true);
}

fn forward(a: Arch, tokens: i32[.., L]) -> f32[.., L, a.n_vocab] {
    let h = tokens >> embedding(a.emb);
    let n0 = h >> rmsnorm(a.norm0);
    let q = n0 >> linear(a.wq0) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim);
    let k = n0 >> linear(a.wk0) >> rope_neox(n_head=a.n_kv, head_dim=a.head_dim) >> cache_append(a.k_cache);
    let v = n0 >> linear(a.wv0) >> cache_append(a.v_cache);
    let h = (q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_kv, head_dim=a.head_dim) >> linear(a.wo0)) + h;

    let sn = h >> rmsnorm(a.swa_n);
    let sq = sn >> linear(a.swq) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim);
    let sk = sn >> linear(a.swk) >> rope_neox(n_head=a.n_kv, head_dim=a.head_dim) >> cache_ring(a.swa_k);
    let sv = sn >> linear(a.swv) >> cache_ring(a.swa_v);
    let h = (sq >> gqa_attention(sk, sv, n_head=a.n_head, n_head_kv=a.n_kv, head_dim=a.head_dim) >> linear(a.swo)) + h;

    let _st = h >> linear(a.ssm_w) >> cache_set(a.ssm_state);
    let h = h >> moe_blk(a);
    return h >> rmsnorm(a.out_n) >> linear(a.lm_head);
}

@optimize(forward)
fn opt_serving(s: ServingSchedule, a: Arch) {
    s.ragged_batch(flatten=true, max_total_tokens=256, explicit_pos_ids=true);
    s.page_cache(a.k_cache, a.v_cache, page_size=16);
    s.page_ring_cache(a.swa_k, a.swa_v, page_size=16, window=a.swa_win);
    s.slot_state_cache(a.ssm_state, max_concurrent_seqs=32);
    s.attention_kernel(prefill="ragged_flash_varlen", decode="paged_split_kv", radix_prefix_cache=true);
}
)";

        ModelConfig cfg;
        cfg.arch = "e2e_serving_oom";
        cfg.set("n_vocab", 48);
        cfg.set("n_embd", 32);
        cfg.set("n_head", 4);
        cfg.set("n_kv", 2);
        cfg.set("head_dim", 8);
        cfg.set("kv_dim", 16);
        cfg.set("n_ff", 48);
        cfg.set("n_experts", 4);
        cfg.set("n_experts_used", 2);
        cfg.set("n_ctx", 64);
        cfg.set("swa_window", 8);

        std::vector<ParamSpec> params;
        std::string err;
        ASSERT_TRUE(oom::extract_oom_param_specs(oom_src, cfg, params, &err, repo_root + "/arch")) << err;

        auto backend = create_backend();
        if (!backend || !backend->capabilities().supports_op(OpType::SOFTMAX) ||
            !backend->capabilities().supports_op(OpType::TOPK)) {
            backend = create_cpu_backend();
        }
        ASSERT_NE(backend, nullptr);
        TensorShapeMap shapes;
        ASSERT_TRUE(backend->init_empty(cfg, params, 202605, shapes));

        ModelIR ir;
        ASSERT_TRUE(oom::compile_oom_to_ir(oom_src, cfg, shapes, ir, &err, repo_root + "/arch")) << err;
        ASSERT_TRUE(ir.serving_schedule.enabled);
        EXPECT_TRUE(ir.serving_schedule.ragged_batch);
        EXPECT_TRUE(ir.serving_schedule.radix_prefix_cache);
        EXPECT_EQ(ir.serving_schedule.cache_specs.size(), 5u);

        CompiledIR compiled;
        ASSERT_TRUE(compile_ir(ir, cfg, shapes, backend->capabilities(), compiled, &err)) << err;
        ASSERT_TRUE(compiled.serving_schedule.enabled);
        ASSERT_TRUE(backend->init_caches(compiled));

        const std::vector<int32_t> s0 = {3, 7, 11, 15, 19, 23};
        const std::vector<int32_t> s1 = {2, 4, 6, 8};

        // Sequential B=1 reference
        auto run_ref = [&](const std::vector<int32_t>& toks) {
            backend->reset_caches();
            std::vector<float> logits;
            for (size_t i = 0; i < toks.size(); ++i) {
                EXPECT_TRUE(backend->execute(compiled, {toks[i]}, static_cast<int>(i), logits));
            }
            return logits;
        };
        const auto ref0 = run_ref(s0);
        const auto ref1 = run_ref(s1);

        // Ragged paged execution from .oom-compiled ServingSchedule
        PagedKvPool pool;
        ASSERT_TRUE(pool.init(compiled, 16, 16, 32));
        std::vector<int> pt0, pt1;
        ASSERT_TRUE(pool.ensure_seq_pages(pt0, static_cast<int>(s0.size())));
        ASSERT_TRUE(pool.ensure_seq_pages(pt1, static_cast<int>(s1.size())));
        int32_t sl0 = pool.acquire_state_slot();
        int32_t sl1 = pool.acquire_state_slot();
        ASSERT_GE(sl0, 0);
        ASSERT_GE(sl1, 0);

        RaggedBatchEnvelope env;
        env.cu_seqlens = {0};
        for (size_t i = 0; i < s0.size(); ++i) {
            env.tokens_flat.push_back(s0[i]);
            env.pos_ids.push_back(static_cast<int32_t>(i));
            env.seq_ids.push_back(0);
        }
        env.cu_seqlens.push_back(static_cast<int32_t>(env.tokens_flat.size()));
        for (size_t i = 0; i < s1.size(); ++i) {
            env.tokens_flat.push_back(s1[i]);
            env.pos_ids.push_back(static_cast<int32_t>(i));
            env.seq_ids.push_back(1);
        }
        env.cu_seqlens.push_back(static_cast<int32_t>(env.tokens_flat.size()));
        env.context_lens = {static_cast<int32_t>(s0.size()), static_cast<int32_t>(s1.size())};
        env.page_tables  = {pt0, pt1};
        env.state_slots  = {sl0, sl1};

        std::vector<float> ragged_logits;
        ASSERT_TRUE(backend->execute_ragged_paged(compiled, env, pool, ragged_logits));
        ASSERT_EQ(ragged_logits.size(), static_cast<size_t>(2 * 48));
        std::vector<float> got0(ragged_logits.begin(), ragged_logits.begin() + 48);
        std::vector<float> got1(ragged_logits.begin() + 48, ragged_logits.end());
        const float d0 = max_abs_diff(got0, ref0);
        const float d1 = max_abs_diff(got1, ref1);
        EXPECT_LT(d0, 1e-4f);
        EXPECT_LT(d1, 1e-4f);
        std::printf("[E2E .oom @optimize(forward) %s] d0=%.3e d1=%.3e\n", backend->name(), d0, d1);

        pool.release_seq(pt0, sl0);
        pool.release_seq(pt1, sl1);
    }
}

TEST(OptimizeMoeAndPagedTest, ComputeScheduleEndToEndAndSafeServingScheduleMethods) {
    const std::string base_body = R"oom(
fn arch(cfg: Config) -> Arch {
    let n_vocab  = cfg.int("n_vocab", 32);
    let n_embd   = cfg.int("n_embd", 32);
    let n_head   = cfg.int("n_head", 4);
    let n_kv     = cfg.int("n_kv", 2);
    let head_dim = cfg.int("head_dim", 8);
    let kv_dim   = n_kv * head_dim;
    let n_ff     = cfg.int("n_ff", 48);
    let n_ctx    = cfg.int("n_ctx", 32);

    weight emb("token_embd.weight"):      f32[n_embd, n_vocab] init(normal);
    weight norm0("blk.0.norm.weight"):    f32[n_embd]          init(ones);
    weight wq0("blk.0.wq.weight"):        f32[n_embd, n_embd]  init(xavier_uniform);
    weight wk0("blk.0.wk.weight"):        f32[n_embd, kv_dim]  init(xavier_uniform);
    weight wv0("blk.0.wv.weight"):        f32[n_embd, kv_dim]  init(xavier_uniform);
    weight wo0("blk.0.wo.weight"):        f32[n_embd, n_embd]  init(xavier_uniform);
    weight fn0("blk.0.fnorm.weight"):     f32[n_embd]          init(ones);
    weight fg0("blk.0.fgate.weight"):     f32[n_embd, n_ff]    init(he_normal);
    weight fu0("blk.0.fup.weight"):       f32[n_embd, n_ff]    init(he_normal);
    weight fd0("blk.0.fdown.weight"):     f32[n_ff, n_embd]    init(xavier_uniform);
    weight out_n("output_norm.weight"):   f32[n_embd]          init(ones);
    weight lm_head("output.weight"):      f32[n_embd, n_vocab] init(xavier_uniform);

    cache k_cache: Append<f16>[n_ctx, kv_dim];
    cache v_cache: Append<f16>[n_ctx, kv_dim];
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.emb);
    let h = x >> rmsnorm(a.norm0);
    let q = h >> linear(a.wq0) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim);
    let k = h >> linear(a.wk0) >> rope_neox(n_head=a.n_kv, head_dim=a.head_dim) >> cache_append(a.k_cache);
    let v = h >> linear(a.wv0) >> cache_append(a.v_cache);
    x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_kv, head_dim=a.head_dim)
          >> linear(a.wo0)
          >> add(x);
    let fh = x >> rmsnorm(a.fn0);
    let gate = fh >> linear(a.fg0);
    let up   = fh >> linear(a.fu0);
    x = up >> swiglu(gate) >> linear(a.fd0) >> add(x);
    return x >> rmsnorm(a.out_n) >> linear(a.lm_head);
}
)oom";

    const std::string compute_sched_src = base_body + R"oom(
@optimize(forward)
fn tune_local(s: ComputeSchedule, a: Arch) {
    s.kv_precision("f32");
    s.prefill_last_token_only(false);
    s.fuse_projections(false);
    s.fuse_epilogues(false);
    s.flash_attention(true, block_k=96);
}
)oom";

    const std::string safe_serving_src = base_body + R"oom(
@optimize(forward)
fn tune_safe_srv(s: ServingSchedule, a: Arch) {
    s.kv_precision("bf16");
    s.prefill_last_token_only(true);
    s.fuse_projections(true);
    s.fuse_epilogues(true);
    s.flash_attention(true, block_k=64);
}
)oom";

    ModelConfig cfg;
    cfg.arch = "compute_sched_test";
    cfg.set("n_vocab", 32); cfg.set("n_embd", 32); cfg.set("n_head", 4);
    cfg.set("n_kv", 2); cfg.set("head_dim", 8); cfg.set("n_ff", 48); cfg.set("n_ctx", 32);

    std::vector<ParamSpec> params;
    std::string err;
    ASSERT_TRUE(oom::extract_oom_param_specs(base_body, cfg, params, &err)) << err;

    auto backend = create_backend();
    ASSERT_NE(backend, nullptr);
    TensorShapeMap shapes;
    ASSERT_TRUE(backend->init_empty(cfg, params, 4242, shapes));

    // 1. Compile reference vs ComputeSchedule
    ModelIR ir_ref, ir_cmp;
    ASSERT_TRUE(oom::compile_oom_to_ir(base_body,         cfg, shapes, ir_ref, &err)) << err;
    ASSERT_TRUE(oom::compile_oom_to_ir(compute_sched_src, cfg, shapes, ir_cmp, &err)) << err;
    EXPECT_FALSE(ir_cmp.serving_schedule.enabled);
    EXPECT_FALSE(ir_cmp.serving_schedule.ragged_batch);
    EXPECT_TRUE(ir_cmp.compute_schedule.enabled);
    ASSERT_TRUE(ir_cmp.compute_schedule.kv_precision.has_value());
    EXPECT_EQ(*ir_cmp.compute_schedule.kv_precision, DType::F32);
    EXPECT_EQ(ir_cmp.compute_schedule.attn_block_k, 96);

    TargetCapabilities caps = backend->capabilities();
    caps.fuse_qkv            = true;
    caps.fuse_gate_up_swiglu = true;
    caps.fuse_residual_norm  = true;

    CompiledIR comp_ref, comp_cmp;
    ASSERT_TRUE(compile_ir(ir_ref, cfg, shapes, caps, comp_ref, &err)) << err;
    ASSERT_TRUE(compile_ir(ir_cmp, cfg, shapes, caps, comp_cmp, &err)) << err;

    EXPECT_EQ(comp_ref.find_cache("k_cache")->dtype, DType::F16);
    EXPECT_EQ(comp_cmp.find_cache("k_cache")->dtype, DType::F32);
    EXPECT_GT(comp_ref.prefill_last_token_slice_op, 0);
    EXPECT_EQ(comp_cmp.prefill_last_token_slice_op, -1);

    for (const auto& st : comp_cmp.exec_plan) {
        EXPECT_EQ(st.kind, FusedStepKind::SingleOp) << "fuse_projections/epilogues(false) should prevent fusion";
    }

    const std::string explain = explain_ir_optimization(comp_cmp);
    EXPECT_NE(explain.find("flash_attention=true (block_k=96)"), std::string::npos) << explain;

    // Execute both and verify strict numerical parity!
    const std::vector<int32_t> prompt = {1, 5, 9, 13, 17};
    ASSERT_TRUE(backend->init_caches(comp_ref));
    std::vector<float> logits_ref, logits_cmp;
    ASSERT_TRUE(backend->execute(comp_ref, prompt, 0, logits_ref));
    ASSERT_TRUE(backend->init_caches(comp_cmp));
    ASSERT_TRUE(backend->execute(comp_cmp, prompt, 0, logits_cmp));
    ASSERT_EQ(logits_ref.size(), logits_cmp.size());
    EXPECT_LT(max_abs_diff(logits_ref, logits_cmp), 5e-3f);

    // 2. ServingSchedule invoking safe ComputeSchedule methods WITHOUT enabling ragged_batch
    ModelIR ir_srv;
    ASSERT_TRUE(oom::compile_oom_to_ir(safe_serving_src, cfg, shapes, ir_srv, &err)) << err;
    EXPECT_FALSE(ir_srv.serving_schedule.ragged_batch);
    EXPECT_TRUE(ir_srv.compute_schedule.enabled);
    ASSERT_TRUE(ir_srv.compute_schedule.kv_precision.has_value());
    EXPECT_EQ(*ir_srv.compute_schedule.kv_precision, DType::BF16);

    CompiledIR comp_srv;
    ASSERT_TRUE(compile_ir(ir_srv, cfg, shapes, TargetCapabilities{}, comp_srv, &err)) << err;
    EXPECT_EQ(comp_srv.find_cache("k_cache")->dtype, DType::BF16);
    EXPECT_GT(comp_srv.prefill_last_token_slice_op, 0);
    int fused_steps = 0;
    for (const auto& st : comp_srv.exec_plan) {
        if (st.kind != FusedStepKind::SingleOp) ++fused_steps;
    }
    EXPECT_GT(fused_steps, 0);
}

} // namespace
