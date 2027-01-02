#include "llmoo/llmoo.hpp"
#include "llmoo/oom/compiler.hpp"
#include "llmoo/oom/typechecker.hpp"
#include <gtest/gtest.h>
#include <filesystem>
#include <string>
#include <vector>

namespace {

const char* kMnistMlpOom = R"oom(
@arch("mnist_mlp")

fn arch(cfg: Config) -> Arch {
    let in_dim  = cfg.int("in_dim", 784);
    let hidden1 = cfg.int("hidden1", 128);
    let hidden2 = cfg.int("hidden2", 64);
    let out_dim = cfg.int("out_dim", 10);

    weight w1("fc1.weight"): f32[in_dim, hidden1]  init(he_normal);
    weight b1("fc1.bias"):   f32[hidden1]          init(zeros);
    weight w2("fc2.weight"): f32[hidden1, hidden2] init(he_normal);
    weight b2("fc2.bias"):   f32[hidden2]          init(zeros);
    weight w3("fc3.weight"): f32[hidden2, out_dim] init(xavier_uniform);
    weight b3("fc3.bias"):   f32[out_dim]          init(zeros);
}

fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {
    let h1 = x >> linear(a.w1, a.b1) >> relu();
    let h2 = h1 >> linear(a.w2, a.b2) >> relu();
    return h2 >> linear(a.w3, a.b3);
}
)oom";

const char* kQwen2Oom = R"oom(
@arch("qwen2")

fn arch(cfg: Config) -> Arch {
    let n_embd    = cfg.int("n_embd", 896);
    let n_ff      = cfg.int("n_ff", 4864);
    let n_layer   = cfg.int("n_layer", 24);
    let n_head    = cfg.int("n_head", 14);
    let n_head_kv = cfg.int("n_head_kv", 2);
    let head_dim  = cfg.int("head_dim", n_embd / n_head);
    let q_dim     = n_head * head_dim;
    let kv_dim    = n_head_kv * head_dim;
    let n_vocab   = cfg.int("n_vocab", 151936);

    weight token_embd("token_embd.weight"):   f32[n_embd, n_vocab];
    weight output_norm("output_norm.weight"): f32[n_embd];
    weight output("output.weight"):           f32[n_embd, n_vocab] fallback(token_embd);

    cache k_cache: Append<f16>[0, kv_dim];
    cache v_cache: Append<f16>[0, kv_dim];

    layer blk[n_layer]("blk.{l}.") {
        weight attn_norm("attn_norm.weight"):     f32[n_embd];
        weight attn_q("attn_q.weight"):           f32[n_embd, q_dim];
        weight attn_q_b("attn_q.bias"):           f32[q_dim] optional;
        weight attn_k("attn_k.weight"):           f32[n_embd, kv_dim];
        weight attn_k_b("attn_k.bias"):           f32[kv_dim] optional;
        weight attn_v("attn_v.weight"):           f32[n_embd, kv_dim];
        weight attn_v_b("attn_v.bias"):           f32[kv_dim] optional;
        weight attn_out("attn_output.weight"):    f32[q_dim, n_embd];
        weight ffn_norm("ffn_norm.weight"):       f32[n_embd];
        weight ffn_gate("ffn_gate.weight"):       f32[n_embd, n_ff];
        weight ffn_up("ffn_up.weight"):           f32[n_embd, n_ff];
        weight ffn_down("ffn_down.weight"):       f32[n_ff, n_embd];
    }
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.token_embd);

    for l in 0..a.n_layer {
        let b = a.blk[l];
        let h = x >> rmsnorm(b.attn_norm);

        let q = h >> linear(b.attn_q, b.attn_q_b) >> rope_neox();
        let k = h >> linear(b.attn_k, b.attn_k_b) >> rope_neox() >> cache_append(a.k_cache);
        let v = h >> linear(b.attn_v, b.attn_v_b) >> cache_append(a.v_cache);

        x = q >> gqa_attention(k, v) >> linear(b.attn_out) >> add(x);

        let fh   = x >> rmsnorm(b.ffn_norm);
        let gate = fh >> linear(b.ffn_gate);
        let up   = fh >> linear(b.ffn_up);
        x = up >> swiglu(gate) >> linear(b.ffn_down) >> add(x);
    }

    return x >> rmsnorm(a.output_norm) >> linear(a.output);
}
)oom";

const char* kSplitAndUninitOom = R"oom(
@arch("split_demo")

fn arch(cfg: Config) -> Arch {
    let d       = cfg.int("n_embd", 64);
    let n_layer = cfg.int("n_layer", 2);
    let n_vocab = cfg.int("n_vocab", 32);

    weight emb("emb.weight"):   f32[d, n_vocab];
    weight head("head.weight"): f32[d, n_vocab];

    cache k_swa: Ring<f16>[16, d];
    cache v_swa: Ring<f16>[16, d];
    cache k_glo: Append<f16>[0, d];
    cache v_glo: Append<f16>[0, d];

    layer blk[n_layer]("blk.{l}.") {
        weight qkv("qkv.weight"): f32[d, 3 * d];
        weight out("out.weight"): f32[d, d];
    }
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.emb);
    let mut last_k: f32[B, _, a.d] = uninit();

    for l in 0..a.n_layer {
        let b = a.blk[l];
        let (q, k, v) = x >> linear(b.qkv) >> split(3);
        let ka = k >> cache_ring(a.k_swa);
        let va = v >> cache_ring(a.v_swa);
        last_k = ka;
        x = q >> gqa_attention(last_k, va, n_head=2, n_head_kv=2, head_dim=32) >> linear(b.out) >> add(x);
    }

    return x >> linear(a.head);
}
)oom";

} // namespace

TEST(OomDslTest, MnistMlpLoweringAndParamSpecExtraction) {
    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 784);
    cfg.set("hidden1", 128);
    cfg.set("hidden2", 64);
    cfg.set("out_dim", 10);

    std::vector<llmoo::ParamSpec> specs;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(kMnistMlpOom, cfg, specs, &err)) << err;
    ASSERT_EQ(specs.size(), 6u);
    EXPECT_EQ(specs[0].name, "fc1.weight");
    EXPECT_EQ(specs[0].shape, (std::vector<int64_t>{784, 128}));
    EXPECT_EQ(specs[0].init, llmoo::InitType::HeNormal);
    EXPECT_EQ(specs[1].name, "fc1.bias");
    EXPECT_EQ(specs[1].init, llmoo::InitType::Zeros);
    EXPECT_EQ(specs[4].name, "fc3.weight");
    EXPECT_EQ(specs[4].shape, (std::vector<int64_t>{64, 10}));
    EXPECT_EQ(specs[4].init, llmoo::InitType::XavierUniform);

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(kMnistMlpOom, cfg, {}, ir, &err)) << err;
    ASSERT_EQ(ir.ops.size(), 5u);
    EXPECT_EQ(ir.ops[0].op, llmoo::OpType::LINEAR);
    EXPECT_EQ(ir.ops[0].in0, "inputs");
    EXPECT_EQ(ir.ops[0].weight, "fc1.weight");
    EXPECT_EQ(ir.ops[0].bias, "fc1.bias");
    EXPECT_EQ(ir.ops[1].op, llmoo::OpType::RELU);
    EXPECT_EQ(ir.ops[4].op, llmoo::OpType::LINEAR);
    EXPECT_EQ(ir.ops[4].out, "logits");
}

TEST(OomDslTest, Qwen2OomCompilesAndFusesIdentically) {
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen2";
    cfg.set("n_embd", 896);
    cfg.set("n_ff", 4864);
    cfg.set("n_layer", 4);
    cfg.set("n_head", 14);
    cfg.set("n_head_kv", 2);
    cfg.set("n_vocab", 151936);
    cfg.set("n_ctx", 512);

    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"]  = {{896, 151936}};
    shapes["output_norm.weight"] = {{896}};
    // Intentionally omit output.weight to test fallback(token_embd)!
    for (int l = 0; l < 4; ++l) {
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

    llmoo::ModelIR ir;
    std::string err;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(kQwen2Oom, cfg, shapes, ir, &err)) << err;
    EXPECT_EQ(ir.ops.back().weight, "token_embd.weight"); // fallback resolved!
    EXPECT_EQ(ir.ops.back().out, "logits");

    llmoo::CompiledIR compiled;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, compiled, &err)) << err;
    ASSERT_EQ(compiled.caches.size(), 2u);
    EXPECT_EQ(compiled.find_cache("k_cache")->feature_dim, 128);
    EXPECT_EQ(compiled.find_cache("k_cache")->n_layers, 4);
}

TEST(OomDslTest, SplitAndUnusedCachePruning) {
    llmoo::ModelConfig cfg;
    cfg.arch = "split_demo";
    cfg.set("n_embd", 64);
    cfg.set("n_layer", 2);
    cfg.set("n_vocab", 32);
    cfg.set("n_ctx", 64);

    llmoo::TensorShapeMap shapes;
    shapes["emb.weight"]  = {{64, 32}};
    shapes["head.weight"] = {{64, 32}};
    for (int l = 0; l < 2; ++l) {
        shapes["blk." + std::to_string(l) + ".qkv.weight"] = {{64, 192}};
        shapes["blk." + std::to_string(l) + ".out.weight"] = {{64, 64}};
    }

    llmoo::ModelIR ir;
    std::string err;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(kSplitAndUninitOom, cfg, shapes, ir, &err)) << err;
    // Unused k_glo/v_glo caches pruned automatically so compile_ir passes!
    EXPECT_EQ(ir.cached_vars.size(), 2u);

    llmoo::CompiledIR compiled;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, compiled, &err)) << err;
    EXPECT_NE(compiled.find_cache("k_swa"), nullptr);
    EXPECT_EQ(compiled.find_cache("k_glo"), nullptr);
}

TEST(OomDslTest, TypeCheckerInlayHintsAndHoverPopulated) {
    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> pdiags;
    ASSERT_TRUE(llmoo::oom::parse_oom(kQwen2Oom, mod, pdiags));
    auto tc = llmoo::oom::typecheck_oom(mod);
    EXPECT_TRUE(tc.ok);
    EXPECT_FALSE(tc.symbols.empty());
    EXPECT_FALSE(tc.references.empty());
    EXPECT_FALSE(tc.hovers.empty());
    EXPECT_FALSE(tc.inlay_hints.empty());

    bool found_x_hint = false;
    for (const auto& ih : tc.inlay_hints) {
        if (ih.label.find("f32[B, L, n_embd]") != std::string::npos) {
            found_x_hint = true;
            break;
        }
    }
    EXPECT_TRUE(found_x_hint);
}

TEST(OomDslTest, RejectsStaticTypeAndShapeErrors) {
    auto expect_err = [](const char* src, const std::string& expected_substr) {
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> diags;
        bool parsed = llmoo::oom::parse_oom(src, mod, diags);
        std::string all;
        for (const auto& d : diags) all += d.message + "\n";
        if (parsed) {
            auto tc = llmoo::oom::typecheck_oom(mod);
            EXPECT_FALSE(tc.ok) << "Expected type error containing '" << expected_substr << "'";
            for (const auto& d : tc.diagnostics) all += d.message + "\n";
        }
        EXPECT_NE(all.find(expected_substr), std::string::npos) << "Actual diagnostics:\n" << all;
    };

    // 1. Missing forward return type
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch { weight w("w"): f32[8, 4]; }
        fn forward(a: Arch, x: f32[B, 8]) { return x >> linear(a.w); }
    )oom", "output tensor type");

    // 2. Linear input dimension mismatch
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch {
            let d1 = cfg.int("d1", 8);
            let d2 = cfg.int("d2", 16);
            weight w("w"): f32[d2, 4];
        }
        fn forward(a: Arch, x: f32[B, a.d1]) -> f32[B, 4] {
            return x >> linear(a.w);
        }
    )oom", "linear() input feature dim mismatch");

    // 3. Add dimension mismatch
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch {
            weight w("w"): f32[8, 16];
        }
        fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 16] {
            let y = x >> linear(a.w);
            return y >> add(x);
        }
    )oom", "dimension 1 mismatch");

    // 4. Immutable variable reassignment
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch { weight w("w"): f32[8, 8]; }
        fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 8] {
            let h = x >> linear(a.w);
            h = h >> relu();
            return h;
        }
    )oom", "immutable variable");

    // 5. Undeclared weight member
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch { weight w("w"): f32[8, 8]; }
        fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 8] {
            return x >> linear(a.missing_w);
        }
    )oom", "has no member 'missing_w'");

    // 6. Wrong tuple arity on split(3)
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch { weight w("w"): f32[8, 24]; }
        fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 8] {
            let (q, k) = x >> linear(a.w) >> split(3);
            return q;
        }
    )oom", "arity mismatch");

    // 7. Non-integer tensor passed to embedding()
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch { weight emb("e"): f32[16, 32]; }
        fn forward(a: Arch, x: f32[B, L]) -> f32[B, L, 16] {
            return x >> embedding(a.emb);
        }
    )oom", "integer token tensor");

    // 8. Return tensor shape mismatch
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch { weight w("w"): f32[8, 12]; }
        fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 4] {
            return x >> linear(a.w);
        }
    )oom", "Return value of 'fn forward'");

    // 9. Cache mode mismatch (Ring cache used with cache_append)
    expect_err(R"oom(
        fn arch(cfg: Config) -> Arch {
            weight emb("e"): f32[8, 16];
            cache k_ring: Ring<f16>[32, 8];
        }
        fn forward(a: Arch, t: i32[B, L]) -> f32[B, _, 8] {
            return t >> embedding(a.emb) >> cache_append(a.k_ring);
        }
    )oom", "declared with mode Ring");
}

TEST(OomDslTest, ModelInitEmptyDirectlyFromEmbeddedOomWithoutModelSpec) {
    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 16);
    cfg.set("hidden1", 12);
    cfg.set("hidden2", 8);
    cfg.set("out_dim", 4);

    llmoo::Model model;
    ASSERT_TRUE(model.init_empty(cfg, /*seed=*/123));
    std::vector<float> inp(16, 0.25f);
    std::vector<float> logits;
    ASSERT_TRUE(model.forward_batch(inp, 1, logits));
    ASSERT_EQ(logits.size(), 4u);
}

TEST(OomDslTest, Recent2025To2026ModelArchitecturesCompileCleanly) {
    // 1. Qwen3 (QK-Norm + independent head_dim)
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "qwen3";
        cfg.set("n_embd", 256); cfg.set("n_ff", 512); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 128);
        cfg.set("n_vocab", 128); cfg.set("n_ctx", 64);

        llmoo::TensorShapeMap sh;
        sh["token_embd.weight"] = {{256, 128}};
        sh["output_norm.weight"] = {{256}};
        for (int l = 0; l < 2; ++l) {
            auto L = [&](const char* s) { return "blk." + std::to_string(l) + "." + s; };
            sh[L("attn_norm.weight")]   = {{256}};
            sh[L("attn_q.weight")]      = {{256, 512}};
            sh[L("attn_k.weight")]      = {{256, 256}};
            sh[L("attn_v.weight")]      = {{256, 256}};
            sh[L("attn_q_norm.weight")] = {{128}};
            sh[L("attn_k_norm.weight")] = {{128}};
            sh[L("attn_output.weight")] = {{512, 256}};
            sh[L("ffn_norm.weight")]    = {{256}};
            sh[L("ffn_gate.weight")]    = {{256, 512}};
            sh[L("ffn_up.weight")]      = {{256, 512}};
            sh[L("ffn_down.weight")]    = {{512, 256}};
        }
        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen3", cfg, sh, ir));
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, sh, comp, &err)) << err;
        EXPECT_EQ(comp.find_cache("k_cache")->feature_dim, 256);
    }

    // 2. Qwen3.5 (3:1 Gated DeltaNet + QK-Norm Gated Full Attention + partial rotary + add_one RMSNorm)
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "qwen3_5";
        cfg.set("n_embd", 256); cfg.set("n_ff", 512); cfg.set("n_layer", 4);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 64);
        cfg.set("n_vocab", 128); cfg.set("n_ctx", 64);
        cfg.set("full_attention_interval", 4);
        cfg.set("linear_conv_kernel_dim", 4);
        cfg.set("linear_num_key_heads", 4); cfg.set("linear_key_head_dim", 32);
        cfg.set("linear_num_value_heads", 8); cfg.set("linear_value_head_dim", 32);
        cfg.set("partial_rotary_factor", 0.25f);
        cfg.set("attn_output_gate", true);

        llmoo::TensorShapeMap sh;
        sh["language_model.model.embed_tokens.weight"] = {{256, 128}};
        sh["language_model.model.norm.weight"]         = {{256}};
        sh["language_model.lm_head.weight"]            = {{256, 128}};
        for (int l = 0; l < 4; ++l) {
            std::string p = "language_model.model.layers." + std::to_string(l) + ".";
            sh[p + "input_layernorm.weight"]          = {{256}};
            sh[p + "post_attention_layernorm.weight"] = {{256}};
            sh[p + "mlp.gate_proj.weight"]            = {{256, 512}};
            sh[p + "mlp.up_proj.weight"]              = {{256, 512}};
            sh[p + "mlp.down_proj.weight"]            = {{512, 256}};
            if (l == 3) {
                sh[p + "self_attn.q_proj.weight"] = {{256, 512}}; // 2 * q_dim (gated)
                sh[p + "self_attn.k_proj.weight"] = {{256, 128}};
                sh[p + "self_attn.v_proj.weight"] = {{256, 128}};
                sh[p + "self_attn.q_norm.weight"] = {{64}};
                sh[p + "self_attn.k_norm.weight"] = {{64}};
                sh[p + "self_attn.o_proj.weight"] = {{256, 256}};
            }
        }
        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen3_5", cfg, sh, ir));
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, sh, comp, &err)) << err;
        ASSERT_NE(comp.find_cache("ssm_conv"), nullptr);
        ASSERT_NE(comp.find_cache("ssm_state"), nullptr);
        ASSERT_NE(comp.find_cache("k_cache"), nullptr);
        EXPECT_EQ(comp.find_cache("k_cache")->feature_dim, 128);
    }

    // 3. HunYuan v1 Dense (HY-MT1.5-7B layout)
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "hunyuan_v1_dense";
        cfg.set("n_embd", 256); cfg.set("n_ff", 512); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 64);
        cfg.set("n_vocab", 128); cfg.set("n_ctx", 64);
        llmoo::TensorShapeMap sh;
        sh["model.embed_tokens.weight"] = {{256, 128}};
        sh["model.norm.weight"]         = {{256}};
        for (int l = 0; l < 2; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            sh[p + "input_layernorm.weight"]          = {{256}};
            sh[p + "self_attn.q_proj.weight"]         = {{256, 256}};
            sh[p + "self_attn.k_proj.weight"]         = {{256, 128}};
            sh[p + "self_attn.v_proj.weight"]         = {{256, 128}};
            sh[p + "self_attn.query_layernorm.weight"]= {{64}};
            sh[p + "self_attn.key_layernorm.weight"]  = {{64}};
            sh[p + "self_attn.o_proj.weight"]         = {{256, 256}};
            sh[p + "post_attention_layernorm.weight"] = {{256}};
            sh[p + "mlp.gate_proj.weight"]            = {{256, 512}};
            sh[p + "mlp.up_proj.weight"]              = {{256, 512}};
            sh[p + "mlp.down_proj.weight"]            = {{512, 256}};
        }
        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("hunyuan_v1_dense", cfg, sh, ir));
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, sh, comp, &err)) << err;
        EXPECT_EQ(ir.ops.back().weight, "model.embed_tokens.weight"); // tied embedding fallback
    }

    // 4. Llama / Mistral & DeepSeek MLA
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "deepseek_v3";
        cfg.set("n_embd", 128); cfg.set("n_ff", 256); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("attention.kv_lora_rank", 64);
        cfg.set("attention.key_length_mla", 32); cfg.set("rope.dimension_count", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 32);
        llmoo::TensorShapeMap sh;
        sh["token_embd.weight"]  = {{128, 64}};
        sh["output_norm.weight"] = {{128}};
        sh["output.weight"]      = {{128, 64}};
        for (int l = 0; l < 2; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            sh[p + "attn_norm.weight"]      = {{128}};
            sh[p + "attn_q.weight"]         = {{128, 192}};
            sh[p + "attn_kv_a_mqa.weight"]  = {{128, 80}};
            sh[p + "attn_kv_a_norm.weight"] = {{64}};
            sh[p + "attn_k_b.weight"]       = {{64, 192}};
            sh[p + "attn_v_b.weight"]       = {{64, 192}};
            sh[p + "attn_output.weight"]    = {{192, 128}};
            sh[p + "ffn_norm.weight"]       = {{128}};
            sh[p + "ffn_gate.weight"]       = {{128, 256}};
            sh[p + "ffn_up.weight"]         = {{128, 256}};
            sh[p + "ffn_down.weight"]       = {{256, 128}};
        }
        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("deepseek_v3", cfg, sh, ir));
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, sh, comp, &err)) << err;
        EXPECT_EQ(comp.find_cache("k_cache")->feature_dim, 192);
    }

    // 5. Meta Muse-Glimmer 1.5 (3:1 SWA+RoPE / Global NoPE, Gated Attention, QK-Norm, 4x RMSNorm, Softcap)
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "muse-glimmer";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 4);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 32);
        cfg.set("sliding_window", 16); cfg.set("rope_base", 500000.0f);
        cfg.set("rms_eps", 1e-5f); cfg.set("post_norm_eps", 1e-8f);
        cfg.set("logit_scale", 0.196116f); cfg.set("final_logit_softcapping", 20.0f);

        llmoo::Model model;
        ASSERT_TRUE(model.init_empty(cfg, /*seed=*/99));
        std::vector<float> logits;
        ASSERT_TRUE(model.forward_tokens({1, 2, 3, 4}, 0, logits));
        ASSERT_EQ(logits.size(), 64u);
        for (float v : logits) {
            EXPECT_TRUE(std::isfinite(v));
            EXPECT_LE(std::fabs(v), 20.01f); // final_logit_softcapping=20.0
        }
        // Single-token decode step (exercises both Ring SWA + Append NoPE global caches)
        std::vector<float> dec_logits;
        ASSERT_TRUE(model.forward_tokens({5}, 4, dec_logits));
        ASSERT_EQ(dec_logits.size(), 64u);

        // Verify sparse per-cache layer compaction: 4 layers (3:1 SWA+Global) -> 3 SWA + 1 Global
        ASSERT_NE(model.compiled_ir().find_cache("k_swa_cache"), nullptr);
        ASSERT_NE(model.compiled_ir().find_cache("k_global_cache"), nullptr);
        EXPECT_EQ(model.compiled_ir().find_cache("k_swa_cache")->n_layers, 3);
        EXPECT_EQ(model.compiled_ir().find_cache("k_global_cache")->n_layers, 1);

        // Verify 52-layer Muse-Glimmer compacts 51 -> 39 SWA layers and 52 -> 13 Global layers (4x Global KV savings)
        llmoo::ModelConfig cfg52 = cfg;
        cfg52.set("n_layer", 52);
        llmoo::TensorShapeMap sh52;
        std::vector<llmoo::ParamSpec> pspecs;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("muse-glimmer", cfg52, pspecs));
        for (const auto& ps : pspecs) sh52[ps.name] = {ps.shape};
        llmoo::ModelIR ir52;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("muse-glimmer", cfg52, sh52, ir52));
        llmoo::CompiledIR comp52;
        std::string err52;
        ASSERT_TRUE(llmoo::compile_ir(ir52, cfg52, sh52, comp52, &err52)) << err52;
        EXPECT_EQ(comp52.find_cache("k_swa_cache")->n_layers, 39);
        EXPECT_EQ(comp52.find_cache("v_swa_cache")->n_layers, 39);
        EXPECT_EQ(comp52.find_cache("k_global_cache")->n_layers, 13);
        EXPECT_EQ(comp52.find_cache("v_global_cache")->n_layers, 13);
    }

    EXPECT_TRUE(llmoo::ArchRegistry::instance().has_arch("llama"));
    EXPECT_TRUE(llmoo::ArchRegistry::instance().has_arch("llama4"));
    EXPECT_TRUE(llmoo::ArchRegistry::instance().has_arch("mistral"));
    EXPECT_TRUE(llmoo::ArchRegistry::instance().has_arch("muse-glimmer"));
}

TEST(OomDslTest, ImportSubGraphAllSyntaxFormsMappingAndFusion) {
    // Register a reusable virtual sub-module representing a linear+relu projection block
    const std::string kSubBlock = R"oom(
        fn arch(cfg: Config) -> Arch {
            let d = cfg.int("d", 8);
            weight w("proj.weight"): f32[d, d] init(he_normal);
            weight b("proj.bias"):   f32[d]    init(zeros);
        }
        fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {
            return x >> linear(a.w, a.b) >> relu() >> add(x);
        }
    )oom";
    llmoo::oom::register_virtual_oom_file("test_proj_block.oom", kSubBlock);
    llmoo::oom::register_virtual_oom_file("hyphen-block.oom", kSubBlock);

    // 1. Top-level `import` (no mapping!) + first-class `block` declarations inside `fn arch`:
    //    named with mapping (`block stage1: proj mapping { ... };`),
    //    named with sub_prefix (`block stage2: hyphen_proj("s2.");`),
    //    shorthand (`block test_proj_block;`).
    const std::string kParentOom = R"oom(
        @arch("import_combo_demo")
        import "test_proj_block.oom" as proj
        import "hyphen-block.oom" as hyphen_proj;
        import "test_proj_block.oom"

        fn arch(cfg: Config) -> Arch {
            let d   = cfg.int("d", 8);
            let out = cfg.int("out", 4);
            block stage1: proj mapping {
                "proj.weight": "s1.weight",
                "proj.bias":   "s1.bias"
            };
            block stage2: hyphen_proj mapping {
                "proj.weight": "s2.weight",
                "proj.bias":   "s2.bias"
            };
            block test_proj_block;
            weight head("head.weight"): f32[d, out] init(xavier_uniform);
        }

        fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.out] {
            let mut h = x >> a.stage1();
            h = h >> stage2();
            h = h >> a.test_proj_block();
            return h >> linear(a.head);
        }
    )oom";

    llmoo::ModelConfig cfg;
    cfg.arch = "import_combo_demo";
    cfg.set("d", 8);
    cfg.set("out", 4);

    // Verify ParamSpec auto-collection from imported sub-modules (no weight duplication in parent!)
    std::vector<llmoo::ParamSpec> specs;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(kParentOom, cfg, specs, &err)) << err;
    std::vector<std::string> spec_names;
    for (const auto& s : specs) spec_names.push_back(s.name);
    auto has_name = [&](const std::string& n) {
        return std::find(spec_names.begin(), spec_names.end(), n) != spec_names.end();
    };
    EXPECT_TRUE(has_name("head.weight"));
    EXPECT_TRUE(has_name("s1.weight"));
    EXPECT_TRUE(has_name("s1.bias"));
    EXPECT_TRUE(has_name("s2.weight"));
    EXPECT_TRUE(has_name("s2.bias"));
    EXPECT_TRUE(has_name("proj.weight"));
    EXPECT_TRUE(has_name("proj.bias"));

    // Verify lowered IR contains remapped weights and in-place residual promotion
    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(kParentOom, cfg, {}, ir, &err)) << err;
    bool found_s1 = false, found_s2 = false, found_default = false, found_res_add = false;
    for (const auto& op : ir.ops) {
        if (op.op == llmoo::OpType::LINEAR && op.weight == "s1.weight" && op.bias == "s1.bias") found_s1 = true;
        if (op.op == llmoo::OpType::LINEAR && op.weight == "s2.weight" && op.bias == "s2.bias") found_s2 = true;
        if (op.op == llmoo::OpType::LINEAR && op.weight == "proj.weight" && op.bias == "proj.bias") found_default = true;
        if (op.op == llmoo::OpType::RESIDUAL_ADD) found_res_add = true;
    }
    EXPECT_TRUE(found_s1);
    EXPECT_TRUE(found_s2);
    EXPECT_TRUE(found_default);
    EXPECT_TRUE(found_res_add);

    // End-to-end Model::init_empty + forward_batch on imported .oom architecture!
    llmoo::ArchRegistry::instance().register_oom_arch("import_combo_demo", kParentOom);
    llmoo::Model model;
    ASSERT_TRUE(model.init_empty(cfg, /*seed=*/42));
    std::vector<float> inp(8, 0.5f), out_logits;
    ASSERT_TRUE(model.forward_batch(inp, 1, out_logits));
    ASSERT_EQ(out_logits.size(), 4u);
    for (float v : out_logits) EXPECT_TRUE(std::isfinite(v));

    // 2. Verify embedded `arch/qwen3.oom` (which uses `import "blocks/swiglu_ffn.oom"`) preserves
    //    exact cross-boundary FusedGateUpSwiGLU + FusedResidualNorm fusion!
    {
        llmoo::ModelConfig qcfg;
        qcfg.arch = "qwen3";
        qcfg.set("n_embd", 64); qcfg.set("n_ff", 128); qcfg.set("n_layer", 2);
        qcfg.set("n_head", 4); qcfg.set("n_head_kv", 2); qcfg.set("head_dim", 16);
        qcfg.set("n_vocab", 32); qcfg.set("n_ctx", 32);

        llmoo::Model qmodel;
        ASSERT_TRUE(qmodel.init_empty(qcfg, /*seed=*/7));
        std::vector<float> qlogits;
        ASSERT_TRUE(qmodel.forward_tokens({1, 2, 3}, 0, qlogits));
        ASSERT_EQ(qlogits.size(), 32u);

        llmoo::ModelIR qir;
        llmoo::TensorShapeMap qsh;
        std::vector<llmoo::ParamSpec> qspecs;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("qwen3", qcfg, qspecs, &err)) << err;
        for (const auto& ps : qspecs) qsh[ps.name] = {ps.shape, ps.dtype};
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen3", qcfg, qsh, qir));
        llmoo::CompiledIR qcomp;
        llmoo::TargetCapabilities caps;
        caps.target_name         = "test_gpu";
        caps.fuse_gate_up_swiglu = true;
        caps.fuse_residual_norm  = true;
        ASSERT_TRUE(llmoo::compile_ir(qir, qcfg, qsh, caps, qcomp, &err)) << err;
        int fused_swiglu = 0, fused_res_norm = 0;
        for (const auto& step : qcomp.exec_plan) {
            if (step.kind == llmoo::FusedStepKind::FusedGateUpSwiGLU) ++fused_swiglu;
            if (step.kind == llmoo::FusedStepKind::FusedResidualNorm) ++fused_res_norm;
        }
        EXPECT_EQ(fused_swiglu, 2);   // Both layers fused inside imported `swiglu_ffn`!
        EXPECT_GE(fused_res_norm, 3); // Cross-boundary ResidualAdd + RMSNorm fusion preserved!
    }

    // 3. Verify layer-loop `{l}` mapping template expansion on `block` inside `fn arch`
    {
        const std::string kLoopMapOom = R"oom(
            import "blocks/swiglu_ffn.oom" as swiglu_ffn
            fn arch(cfg: Config) -> Arch {
                let n_embd = cfg.int("n_embd", 16);
                let n_ff   = cfg.int("n_ff", 32);
                let n_layer = cfg.int("n_layer", 2);
                block my_ffn: swiglu_ffn mapping {
                    "ffn_norm.weight": "layers.{l}.norm.weight",
                    "ffn_gate.weight": "layers.{l}.gate.weight",
                    "ffn_up.weight":   "layers.{l}.up.weight",
                    "ffn_down.weight": "layers.{l}.down.weight"
                };
                weight emb("emb.weight"): f32[n_embd, 16];
                weight head("head.weight"): f32[n_embd, 16];
            }
            fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, 16] {
                let mut x = tokens >> embedding(a.emb);
                for l in 0..a.n_layer {
                    x = x >> a.my_ffn();
                }
                return x >> linear(a.head);
            }
        )oom";
        llmoo::ModelConfig lcfg;
        lcfg.set("n_embd", 16); lcfg.set("n_ff", 32); lcfg.set("n_layer", 2);
        llmoo::ModelIR lir;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(kLoopMapOom, lcfg, {}, lir, &err)) << err;
        bool saw_l0 = false, saw_l1 = false;
        for (const auto& op : lir.ops) {
            if (op.weight == "layers.0.gate.weight") saw_l0 = true;
            if (op.weight == "layers.1.gate.weight") saw_l1 = true;
        }
        EXPECT_TRUE(saw_l0);
        EXPECT_TRUE(saw_l1);
    }

    // 3b. Verify `E013` rejects `mapping` on top-level `import` with clean parser recovery,
    //     `E062` rejects stateful import missing `block` / unknown alias / duplicate block name,
    //     `E044` rejects unknown mapping source key anchored at bad key span,
    //     and layer block 3-step resolution (`mapping` -> `sub_prefix` -> `layer_prefix`, no double prefix)
    //     plus all operator-style calls (`b.ffn()`, `swiglu_ffn(b)`, `swiglu_ffn(l)`, `swiglu_ffn(b.ffn)`).
    {
        // E013: mapping on top-level import + clean recovery of fn arch & fn forward
        const std::string bad_import_map = R"oom(
            import "blocks/swiglu_ffn.oom" as ffn mapping {
                "ffn_norm.weight": "blk.{l}.ffn_norm.weight"
            }
            fn arch(cfg: Config) -> Arch {
                let n_embd = cfg.int("n_embd", 16);
                let n_ff   = cfg.int("n_ff", 32);
            }
            fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
                return x;
            }
        )oom";
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        EXPECT_FALSE(llmoo::oom::parse_oom(bad_import_map, mod, pdiags));
        ASSERT_FALSE(pdiags.empty());
        EXPECT_EQ(pdiags[0].code, "E013");
        EXPECT_NE(pdiags[0].message.find("Weight 'mapping' is not allowed on 'import'"), std::string::npos)
            << pdiags[0].message;
        EXPECT_TRUE(mod.arch_fn.present) << "Parser should recover cleanly after skipping import mapping { ... }";
        EXPECT_TRUE(mod.forward_fn.present);

        // E062: stateful import called in fn forward without `block` in fn arch
        const std::string missing_block = R"oom(
            import "blocks/swiglu_ffn.oom" as swiglu_ffn
            fn arch(cfg: Config) -> Arch {
                let n_embd = cfg.int("n_embd", 16);
                let n_ff   = cfg.int("n_ff", 32);
            }
            fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
                return x >> swiglu_ffn();
            }
        )oom";
        pdiags.clear();
        ASSERT_TRUE(llmoo::oom::parse_oom(missing_block, mod, pdiags));
        auto tc_missing = llmoo::oom::typecheck_oom(mod);
        EXPECT_FALSE(tc_missing.ok);
        bool saw_e062_missing = false;
        for (const auto& d : tc_missing.diagnostics) {
            if (d.code == "E062" && d.message.find("must be instantiated in 'fn arch'") != std::string::npos) {
                saw_e062_missing = true;
            }
        }
        EXPECT_TRUE(saw_e062_missing) << llmoo::oom::format_oom_diagnostics_human(missing_block, tc_missing.diagnostics);

        // E062: unknown alias & duplicate name in fn arch and layer
        const std::string bad_alias_dup = R"oom(
            import "blocks/swiglu_ffn.oom" as swiglu_ffn
            fn arch(cfg: Config) -> Arch {
                let n_embd  = cfg.int("n_embd", 16);
                let n_ff    = cfg.int("n_ff", 32);
                let n_layer = cfg.int("n_layer", 2);
                block nope: nonexistent_alias;
                weight dup("dup.weight"): f32[n_embd];
                block dup: swiglu_ffn;
                layer blk[n_layer]("blk.{l}.") {
                    block swiglu_ffn;
                    block swiglu_ffn;
                }
            }
            fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] { return x; }
        )oom";
        pdiags.clear();
        ASSERT_TRUE(llmoo::oom::parse_oom(bad_alias_dup, mod, pdiags));
        auto tc_bad = llmoo::oom::typecheck_oom(mod);
        EXPECT_FALSE(tc_bad.ok);
        int e062_cnt = 0;
        for (const auto& d : tc_bad.diagnostics) {
            if (d.code == "E062") ++e062_cnt;
        }
        EXPECT_EQ(e062_cnt, 3) << llmoo::oom::format_oom_diagnostics_human(bad_alias_dup, tc_bad.diagnostics);

        // E044: bad source key in `block ... mapping { "bad": "..." }` anchored at bad key span
        const std::string bad_map_key =
            "import \"blocks/swiglu_ffn.oom\" as swiglu_ffn\n"
            "fn arch(cfg: Config) -> Arch {\n"
            "    let n_embd = cfg.int(\"n_embd\", 16);\n"
            "    let n_ff   = cfg.int(\"n_ff\", 32);\n"
            "    block ffn: swiglu_ffn mapping {\n"
            "        \"bad_source.weight\": \"res.norm.weight\"\n"
            "    };\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {\n"
            "    return x >> a.ffn();\n"
            "}\n";
        pdiags.clear();
        ASSERT_TRUE(llmoo::oom::parse_oom(bad_map_key, mod, pdiags));
        auto tc_e044 = llmoo::oom::typecheck_oom(mod);
        EXPECT_FALSE(tc_e044.ok);
        bool saw_e044_anchored = false;
        for (const auto& d : tc_e044.diagnostics) {
            if (d.code == "E044" && d.span.line == 5 && d.span.col == 8) {
                saw_e044_anchored = true;
            }
        }
        EXPECT_TRUE(saw_e044_anchored) << llmoo::oom::format_oom_diagnostics_human(bad_map_key, tc_e044.diagnostics);

        // Layer block 3-step key resolution (`mapping` -> `sub_prefix` -> `layer_prefix`, no double prefix)
        // + all operator-style calls: `b.ffn()`, `swiglu_ffn(b)`, `swiglu_ffn(l)`, `swiglu_ffn(b.ffn)`!
        const std::string layer_block_calls = R"oom(
            import "blocks/swiglu_ffn.oom" as swiglu_ffn
            fn arch(cfg: Config) -> Arch {
                let n_embd  = cfg.int("n_embd", 16);
                let n_ff    = cfg.int("n_ff", 32);
                let n_layer = cfg.int("n_layer", 2);
                layer blk[n_layer]("blk.{l}.") {
                    block ffn: swiglu_ffn("mlp.") mapping {
                        "ffn_norm.weight": "norm.weight",
                        "ffn_down.weight": "blk.{l}.mlp.down_custom.weight"
                    };
                }
            }
            fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
                let mut h = x;
                for l in 0..a.n_layer {
                    let b = a.blk[l];
                    h = h >> b.ffn();
                    h = h >> swiglu_ffn(b);
                    h = h >> swiglu_ffn(l);
                    h = h >> swiglu_ffn(b.ffn);
                }
                return h;
            }
        )oom";
        std::vector<llmoo::ParamSpec> lspecs;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(layer_block_calls, {}, lspecs, &err)) << err;
        std::set<std::string> lnames;
        for (const auto& sp : lspecs) lnames.insert(sp.name);
        EXPECT_TRUE(lnames.count("blk.0.mlp.norm.weight"));
        EXPECT_TRUE(lnames.count("blk.1.mlp.norm.weight"));
        EXPECT_TRUE(lnames.count("blk.0.mlp.ffn_gate.weight"));
        EXPECT_TRUE(lnames.count("blk.1.mlp.ffn_gate.weight"));
        EXPECT_TRUE(lnames.count("blk.0.mlp.down_custom.weight"));
        EXPECT_TRUE(lnames.count("blk.1.mlp.down_custom.weight"));
        EXPECT_FALSE(lnames.count("blk.0.blk.0.mlp.down_custom.weight")) << "Must not double-prefix layer_prefix";
        EXPECT_FALSE(lnames.count("blk.0.mlp.blk.0.mlp.down_custom.weight")) << "Must not double-prefix sub_prefix+layer_prefix";
    }

    // 4. Reject invalid filename stems when `as` is omitted
    {
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> diags;
        const std::string bad_hyphen = R"oom(
            import "hyphen-block.oom"
            fn arch(cfg: Config) -> Arch { let d = cfg.int("d", 8); }
            fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x; }
        )oom";
        EXPECT_FALSE(llmoo::oom::parse_oom(bad_hyphen, mod, diags));
        ASSERT_FALSE(diags.empty());
        EXPECT_NE(diags[0].message.find("not a valid .oom identifier"), std::string::npos) << diags[0].message;

        diags.clear();
        const std::string bad_digit = R"oom(
            import "2layer.oom"
            fn arch(cfg: Config) -> Arch { let d = cfg.int("d", 8); }
            fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x; }
        )oom";
        EXPECT_FALSE(llmoo::oom::parse_oom(bad_digit, mod, diags));
        ASSERT_FALSE(diags.empty());
        EXPECT_NE(diags[0].message.find("specify 'as <alias>'"), std::string::npos) << diags[0].message;
    }

    // 5. Reject circular imports cleanly
    {
        llmoo::oom::register_virtual_oom_file("cyc_a.oom", R"oom(
            import "cyc_b.oom"
            fn arch(cfg: Config) -> Arch { let d = cfg.int("d", 8); }
            fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> cyc_b(); }
        )oom");
        llmoo::oom::register_virtual_oom_file("cyc_b.oom", R"oom(
            import "cyc_a.oom"
            fn arch(cfg: Config) -> Arch { let d = cfg.int("d", 8); }
            fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> cyc_a(); }
        )oom");
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(R"oom(
            import "cyc_a.oom"
            fn arch(cfg: Config) -> Arch { let d = cfg.int("d", 8); }
            fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> cyc_a(); }
        )oom", mod, pdiags));
        auto tc = llmoo::oom::typecheck_oom(mod);
        EXPECT_FALSE(tc.ok);
        std::string all;
        for (const auto& d : tc.diagnostics) all += d.message + "\n";
        EXPECT_NE(all.find("Circular import"), std::string::npos) << all;
        llmoo::oom::unregister_virtual_oom_file("cyc_a.oom");
        llmoo::oom::unregister_virtual_oom_file("cyc_b.oom");
    }

    llmoo::oom::unregister_virtual_oom_file("test_proj_block.oom");
    llmoo::oom::unregister_virtual_oom_file("hyphen-block.oom");
}

TEST(OomDslTest, UseForwardEndToEndCompileConflictAndExecution) {
    // 1. Absent `fn arch` with `@use(forward)` compiles directly via compile_oom_to_ir_ex & executes!
    const std::string mlp_no_arch = R"oom(
@arch("use_fwd_mlp")

@use(forward)
fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {
    let h = x >> linear(a.w1, a.b1) >> relu();
    return h >> linear(a.w2, a.b2);
}

fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(format="csv", path="train.csv", num_classes=a.out_dim);
    let opt  = optimizer(type="adamw", lr=0.001);
    let ckpt = checkpoint(path="mlp.gguf", format="gguf");
    return train_spec(data=data, optimizer=opt, checkpoint=ckpt, loss="cross_entropy", epochs=2, batch_size=8);
}
)oom";

    llmoo::ModelConfig cfg;
    cfg.arch = "use_fwd_mlp";
    cfg.set("in_dim", 12);
    cfg.set("hidden1", 16);
    cfg.set("out_dim", 4);

    std::vector<llmoo::ParamSpec> specs;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(mlp_no_arch, cfg, specs, &err)) << err;
    ASSERT_EQ(specs.size(), 4u);

    llmoo::TensorShapeMap shapes;
    for (const auto& ps : specs) shapes[ps.name] = {ps.shape, ps.dtype};

    std::string applied_src;
    llmoo::oom::OomCompileOptions opts;
    opts.out_applied_source = &applied_src;
    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir_ex(mlp_no_arch, cfg, shapes, ir, opts, &err)) << err;
    EXPECT_FALSE(ir.ops.empty());
    EXPECT_NE(applied_src.find("@use(forward)\nfn arch("), std::string::npos) << applied_src;
    EXPECT_NE(applied_src.find("let hidden1"), std::string::npos) << applied_src;

    // 2. Structural drift triggers E056 without --apply-use and succeeds with apply_use=true (keeping @use(forward))
    const std::string stale_src = R"oom(
@use(forward)
fn arch(cfg: Config) -> Arch {
    let in_dim  = cfg.int("in_dim", 12);
    let out_dim = cfg.int("out_dim", 4);
    weight w1("fc1.weight"): f32[in_dim, out_dim];
}
fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {
    let h = x >> linear(a.w1, a.b1) >> relu();
    return h >> linear(a.w2, a.b2);
}
)oom";
    llmoo::oom::OomCompileOptions no_apply;
    no_apply.apply_use = false;
    EXPECT_FALSE(llmoo::oom::compile_oom_to_ir_ex(stale_src, cfg, shapes, ir, no_apply, &err));
    EXPECT_NE(err.find("E056"), std::string::npos) << err;

    std::string fixed_src;
    llmoo::oom::OomCompileOptions do_apply;
    do_apply.apply_use          = true;
    do_apply.out_applied_source = &fixed_src;
    // Update shapes map to include preserved custom key `fc1.weight`
    shapes["fc1.weight"] = {{12, 16}, llmoo::DType::F32};
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir_ex(stale_src, cfg, shapes, ir, do_apply, &err)) << err;
    EXPECT_NE(fixed_src.find("@use(forward)\nfn arch("), std::string::npos) << fixed_src;
    EXPECT_NE(fixed_src.find("weight w1(\"fc1.weight\")"), std::string::npos) << fixed_src;

    // 3. Embedded `arch/qwen3_moe.oom` and `arch/outetts.oom` extract params, lower schedules & compile cleanly
    {
        llmoo::ModelConfig mcfg;
        mcfg.arch = "qwen3_moe";
        mcfg.set("n_embd", 32); mcfg.set("n_layer", 2); mcfg.set("n_head", 4);
        mcfg.set("n_head_kv", 2); mcfg.set("head_dim", 8); mcfg.set("n_ff", 48);
        mcfg.set("n_experts", 4); mcfg.set("n_experts_used", 2); mcfg.set("n_vocab", 32);
        mcfg.set("n_ctx", 32);
        std::vector<llmoo::ParamSpec> mspecs;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("qwen3_moe", mcfg, mspecs, &err)) << err;
        llmoo::TensorShapeMap mshapes;
        for (const auto& ps : mspecs) mshapes[ps.name] = {ps.shape, ps.dtype};
        llmoo::ModelIR mir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen3_moe", mcfg, mshapes, mir));
        EXPECT_EQ(mir.moe_schedules.size(), 1u);
        EXPECT_TRUE(mir.compute_schedule.enabled);
        EXPECT_EQ(mir.compute_schedule.attn_block_k, 64);
        llmoo::CompiledIR mcomp;
        ASSERT_TRUE(llmoo::compile_ir(mir, mcfg, mshapes, mcomp, &err)) << err;
        EXPECT_TRUE(mcomp.compute_schedule.enabled);
    }
    {
        llmoo::ModelConfig ocfg;
        ocfg.arch = "outetts";
        ocfg.set("n_embd", 32); ocfg.set("n_layer", 2); ocfg.set("n_head", 4);
        ocfg.set("n_head_kv", 2); ocfg.set("head_dim", 8); ocfg.set("n_ff", 48);
        ocfg.set("n_vocab", 64); ocfg.set("n_ctx", 32);
        std::vector<llmoo::ParamSpec> ospecs;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("outetts", ocfg, ospecs, &err)) << err;
        llmoo::TensorShapeMap oshapes;
        for (const auto& ps : ospecs) oshapes[ps.name] = {ps.shape, ps.dtype};
        llmoo::ModelIR oir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("outetts", ocfg, oshapes, oir));
        llmoo::CompiledIR ocomp;
        ASSERT_TRUE(llmoo::compile_ir(oir, ocfg, oshapes, ocomp, &err)) << err;
        EXPECT_FALSE(ocomp.ir.ops.empty());
    }
}

namespace {

class ScriptedTokenBackend final : public llmoo::Backend {
public:
    explicit ScriptedTokenBackend(int n_vocab) : n_vocab_(n_vocab) {}

    void set_script(std::vector<int32_t> seq) {
        script_ = std::move(seq);
        cursor_ = 0;
        exec_calls_ = 0;
    }

    int exec_calls() const noexcept { return exec_calls_; }

    const char* name() const override { return "SCRIPTED_TEST"; }

    bool load_gguf(const char*, int, llmoo::ModelConfig&, llmoo::VocabData&, llmoo::TensorShapeMap&) override {
        return false;
    }

    bool load_parsed_model(const llmoo::io::ParsedModel& parsed,
                           llmoo::ModelConfig&           out_cfg,
                           llmoo::VocabData&             out_vocab,
                           llmoo::TensorShapeMap&        out_weight_shapes) override {
        out_cfg           = parsed.cfg;
        out_vocab         = parsed.vocab;
        out_weight_shapes = parsed.weight_shapes;
        if (out_cfg.has("n_vocab")) n_vocab_ = out_cfg.get_int("n_vocab", n_vocab_);
        return true;
    }

    bool init_empty(const llmoo::ModelConfig&, const std::vector<llmoo::ParamSpec>&, uint64_t, llmoo::TensorShapeMap&) override {
        return true;
    }

    bool init_caches(const llmoo::CompiledIR&) override { return true; }

    void reset_caches() override {
        cursor_ = 0;
        exec_calls_ = 0;
    }

    bool execute(const llmoo::CompiledIR&,
                 const std::vector<int32_t>&,
                 int,
                 std::vector<float>& out_logits) override {
        ++exec_calls_;
        out_logits.assign(static_cast<size_t>(n_vocab_), -100.0f);
        int32_t tok = 1;
        if (cursor_ < script_.size()) {
            tok = script_[cursor_++];
        }
        if (tok >= 0 && tok < n_vocab_) {
            out_logits[static_cast<size_t>(tok)] = 100.0f;
        }
        return true;
    }

    bool forward_batch(const llmoo::CompiledIR&, const std::vector<float>&, int, std::vector<float>&) override {
        return false;
    }

    bool train_step(const llmoo::CompiledIR&, const std::vector<float>&, const std::vector<int32_t>&, int,
                    const llmoo::TrainConfig&, llmoo::TrainMetrics&) override {
        return false;
    }

    bool save_gguf(const char*, const llmoo::ModelConfig&) const override { return false; }

private:
    int                  n_vocab_ = 16;
    std::vector<int32_t> script_;
    size_t               cursor_     = 0;
    int                  exec_calls_ = 0;
};

} // namespace

TEST(OomDslTest, ConfigLlmEndFlagParserDiagnosticsAndIrPropagation) {
    // 1. Valid single + multiple @config(llm_end_flag, ...), string-literal key, trailing comma, deduplication, header ordering with @use
    const std::string valid_src = R"oom(
@config(llm_end_flag, "<end_of_turn>", "<eos>",)
@arch("cfg_test_llm")
@config("llm_end_flag", "<eos>", "###", "\nUser:")

@use("models/nonexistent_cfg_test.gguf")
fn arch(cfg: Config) -> Arch {
    let n_embd  = cfg.int("n_embd", 16);
    let n_vocab = cfg.int("n_vocab", 32);
    weight token_embd("token_embd.weight"): f32[n_embd, n_vocab];
    weight output("output.weight"):         f32[n_embd, n_vocab];
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    return tokens >> embedding(a.token_embd) >> linear(a.output);
}
)oom";

    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> pdiags;
    ASSERT_TRUE(llmoo::oom::parse_oom(valid_src, mod, pdiags))
        << llmoo::oom::format_oom_diagnostics_human(valid_src, pdiags);
    EXPECT_TRUE(pdiags.empty());
    EXPECT_TRUE(mod.use_valid_placement);
    ASSERT_EQ(mod.config_directives.size(), 2u);
    EXPECT_EQ(mod.config_directives[0].key, "llm_end_flag");
    EXPECT_EQ(mod.config_directives[1].key, "llm_end_flag");
    const std::vector<std::string> expected_flags = {"<end_of_turn>", "<eos>", "###", "\nUser:"};
    EXPECT_EQ(mod.llm_end_flags, expected_flags);

    auto tc = llmoo::oom::typecheck_oom(mod);
    EXPECT_TRUE(tc.ok) << llmoo::oom::format_oom_diagnostics_human(valid_src, tc.diagnostics);
    EXPECT_TRUE(tc.diagnostics.empty());

    llmoo::ModelConfig cfg;
    cfg.arch = "cfg_test_llm";
    cfg.set("n_embd", 16);
    cfg.set("n_vocab", 32);
    llmoo::TensorShapeMap shapes;
    shapes["token_embd.weight"] = {{16, 32}, llmoo::DType::F32};
    shapes["output.weight"]     = {{16, 32}, llmoo::DType::F32};

    llmoo::ModelIR ir;
    std::string err;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(valid_src, cfg, shapes, ir, &err)) << err;
    EXPECT_EQ(ir.llm_end_flags, expected_flags);
    llmoo::ArchRegistry::apply_ir_config(ir, cfg);
    EXPECT_EQ(cfg.get_str_vec("llm_end_flags"), expected_flags);

    // 2. Placement between @use(...) and fn arch MUST still be rejected with E055
    const std::string bad_between_use = R"oom(
@arch("bad_order")
@use("models/nonexistent.gguf")
@config(llm_end_flag, "<eos>")
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 16);
    weight w("w.weight"): f32[n_embd, n_embd];
}
fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] { return x >> linear(a.w); }
)oom";
    {
        llmoo::oom::OomModule bmod;
        std::vector<llmoo::oom::Diagnostic> bdiags;
        EXPECT_FALSE(llmoo::oom::parse_oom(bad_between_use, bmod, bdiags));
        EXPECT_FALSE(bmod.use_valid_placement);
        bool saw_e055 = false;
        for (const auto& d : bdiags) if (d.code == "E055") saw_e055 = true;
        EXPECT_TRUE(saw_e055) << llmoo::oom::format_oom_diagnostics_human(bad_between_use, bdiags);
    }

    // 3. Diagnostics with fix hints for missing args, non-string values, empty string, unknown key, inside fn arch
    const std::vector<std::pair<std::string, std::string>> bad_cases = {
        {"@config()\n", "Missing arguments"},
        {"@config(llm_end_flag)\n", "Missing value"},
        {"@config(llm_end_flag, )\n", "at least one string"},
        {"@config(llm_end_flag, 42)\n", "Expected string literal"},
        {"@config(llm_end_flag, \"\")\n", "Empty string literal"},
        {"@config(unknown_opt, \"<eos>\")\n", "Unknown @config key"},
        {"fn arch(cfg: Config) -> Arch { @config(llm_end_flag, \"<eos>\") }\n", "not allowed inside"},
    };
    for (const auto& [src, expect_substr] : bad_cases) {
        llmoo::oom::OomModule bm;
        std::vector<llmoo::oom::Diagnostic> bds;
        EXPECT_FALSE(llmoo::oom::parse_oom(src, bm, bds)) << "Expected failure for: " << src;
        ASSERT_FALSE(bds.empty()) << "Expected diagnostic for: " << src;
        EXPECT_NE(bds.front().message.find(expect_substr), std::string::npos)
            << "Actual: " << bds.front().message << " for: " << src;
        EXPECT_FALSE(bds.front().hint.empty()) << "Missing fix hint for: " << src;
    }

    // 4. Built-in arch/*.oom causal LLM architectures expose expected llm_end_flags
    const auto& reg = llmoo::ArchRegistry::instance();
    EXPECT_EQ(reg.get_llm_end_flags("gemma3"), (std::vector<std::string>{"<end_of_turn>", "<eos>"}));
    EXPECT_EQ(reg.get_llm_end_flags("gemma4"), (std::vector<std::string>{"<end_of_turn>", "<eos>"}));
    EXPECT_EQ(reg.get_llm_end_flags("qwen2"), (std::vector<std::string>{"<|im_end|>", "<|endoftext|>"}));
    EXPECT_EQ(reg.get_llm_end_flags("qwen3"), (std::vector<std::string>{"<|im_end|>", "<|endoftext|>"}));
    EXPECT_EQ(reg.get_llm_end_flags("qwen3_moe"), (std::vector<std::string>{"<|im_end|>", "<|endoftext|>"}));
    EXPECT_EQ(reg.get_llm_end_flags("qwen3_5"), (std::vector<std::string>{"<|im_end|>", "<|endoftext|>"}));
    EXPECT_EQ(reg.get_llm_end_flags("qwen4_moe"), (std::vector<std::string>{"<|im_end|>", "<|endoftext|>"}));
    EXPECT_EQ(reg.get_llm_end_flags("llama"), (std::vector<std::string>{"<|eot_id|>", "<|end_of_text|>", "</s>"}));
    EXPECT_EQ(reg.get_llm_end_flags("deepseek_v3"),
              (std::vector<std::string>{"<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>", "<|eos|>", "</s>"}));
    EXPECT_EQ(reg.get_llm_end_flags("hunyuan"), (std::vector<std::string>{"<|eos|>", "<|im_end|>", "</s>"}));
    EXPECT_EQ(reg.get_llm_end_flags("muse-glimmer"), (std::vector<std::string>{"<|eot|>", "<|im_end|>", "<|endoftext|>"}));
}

TEST(OomDslTest, RuntimeLlmEndFlagSingleTokenPromotionAndMultiTokenTruncation) {
    const std::string oom_src = R"oom(
@arch("tiny_stop_lm")
@config(llm_end_flag, "<end_of_turn>", "!", "###", "\nUser:")

fn arch(cfg: Config) -> Arch {
    let n_embd  = cfg.int("n_embd", 8);
    let n_vocab = cfg.int("n_vocab", 14);
    weight token_embd("token_embd.weight"): f32[n_embd, n_vocab];
    weight output("output.weight"):         f32[n_embd, n_vocab];
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    return tokens >> embedding(a.token_embd) >> linear(a.output);
}
)oom";

    llmoo::ModelConfig mcfg;
    mcfg.arch = "tiny_stop_lm";
    mcfg.set("n_embd", 8);
    mcfg.set("n_vocab", 14);
    mcfg.set("n_ctx", 64);
    mcfg.set("bos_id", 0);
    mcfg.set("eos_id", 1);

    llmoo::VocabData vocab;
    vocab.bos_id = 0;
    vocab.eos_id = 1;
    // Notice GPT-2 space glyph Ġ (\xc4\xa0) decodes to ' ', Ċ (\xc4\x8a) decodes to '\n'
    vocab.tokens = {
        "<bos>",         // 0
        "<eos>",         // 1
        "Hello",         // 2
        "\xc4\xa0" "world", // 3 -> " world"
        "<end_of_turn>",    // 4 (exact raw vocab match -> promoted to eos_ids!)
        "#",                // 5 (part of multi-token "###")
        "\xc4\x8a",         // 6 -> "\n" (part of multi-token "\nUser:")
        "User",             // 7
        ":",                // 8
        "\xc4\xa0" "extra", // 9 -> " extra"
        "A",             // 10
        "B",             // 11
        "!",             // 12 (exact single-token -> promoted to eos_ids!)
        "Hi",            // 13
    };

    std::vector<llmoo::io::ExportTensorF32> tensors;
    tensors.push_back({"token_embd.weight", {8, 14}, std::vector<float>(8 * 14, 0.0f)});
    tensors.push_back({"output.weight",     {8, 14}, std::vector<float>(8 * 14, 0.0f)});

    std::vector<uint8_t> mem_bytes;
    std::string io_err;
    ASSERT_TRUE(llmoo::io::save_model_memory(llmoo::io::ModelFileFormat::LlmooNative,
                                             mcfg, vocab, tensors, mem_bytes, &io_err))
        << io_err;

    auto be_ptr = std::make_unique<ScriptedTokenBackend>(14);
    auto* be    = be_ptr.get();

    llmoo::Model model(std::move(be_ptr));
    ASSERT_TRUE(model.init_from_memory(mem_bytes.data(), mem_bytes.size(), oom_src, 64))
        << model.last_error();

    // 1. Config propagation & single-token exact promotion
    EXPECT_EQ(model.config().get_str_vec("llm_end_flags"),
              (std::vector<std::string>{"<end_of_turn>", "!", "###", "\nUser:"}));
    EXPECT_EQ(model.llm_end_flags(),
              (std::vector<std::string>{"<end_of_turn>", "!", "###", "\nUser:"}));
    EXPECT_TRUE(model.is_stop_token(1));  // base eos_id
    EXPECT_TRUE(model.is_stop_token(4));  // promoted "<end_of_turn>"
    EXPECT_TRUE(model.is_stop_token(12)); // promoted "!"
    EXPECT_FALSE(model.is_stop_token(5)); // "#" is NOT a stop token by itself
    EXPECT_FALSE(model.is_stop_token(6)); // "\n" is NOT a stop token by itself

    const auto& comp_eos = model.compiled_ir().eos_ids;
    EXPECT_NE(std::find(comp_eos.begin(), comp_eos.end(), 4), comp_eos.end());
    EXPECT_NE(std::find(comp_eos.begin(), comp_eos.end(), 12), comp_eos.end());

    // 2. GPU/backend greedy decode loop stops immediately on promoted token 4 ("<end_of_turn>")
    be->set_script({2, 3, 4, 9, 9});
    std::vector<int32_t> greedy_ids;
    ASSERT_TRUE(model.decode_greedy_steps(13, 1, 10, /*stop_on_eos=*/true, greedy_ids));
    EXPECT_EQ(greedy_ids, (std::vector<int32_t>{2, 3, 4}));
    EXPECT_EQ(be->exec_calls(), 3); // stopped immediately at token 4 without executing step 4/5!

    // 3. Model::generate (greedy & sampled) stops on single-token "<end_of_turn>" with zero leak
    for (float temp : {0.0f, 0.25f}) {
        model.set_generation_params(temp, 16);
        be->set_script({2, 3, 4, 9, 9});
        llmoo::String out;
        std::vector<int32_t> toks;
        model.generate(llmoo::String("Hi"), out, &toks);
        EXPECT_EQ(std::string(out.c_str(), out.size()), "Hello world") << "temp=" << temp;
        EXPECT_EQ(toks, (std::vector<int32_t>{2, 3})) << "temp=" << temp;
    }

    // 4. Model::generate (greedy & sampled) stops on multi-token "###" with zero leak & trimmed tokens
    for (float temp : {0.0f, 0.25f}) {
        model.set_generation_params(temp, 16);
        be->set_script({2, 3, 5, 5, 5, 9, 9});
        llmoo::String out;
        std::vector<int32_t> toks;
        model.generate(llmoo::String("Hi"), out, &toks);
        EXPECT_EQ(std::string(out.c_str(), out.size()), "Hello world") << "temp=" << temp;
        EXPECT_EQ(toks, (std::vector<int32_t>{2, 3})) << "temp=" << temp;
        EXPECT_EQ(be->exec_calls(), 5) << "temp=" << temp; // stopped right when 3rd '#' completed "###"
    }

    // 5. Model::generate_stream (greedy & sampled) enforces multi-token "\nUser:" with zero holdback leak
    for (float temp : {0.0f, 0.25f}) {
        be->set_script({2, 3, 6, 7, 8, 9, 9});
        llmoo::GenerateOptions opts;
        opts.temperature    = temp;
        opts.max_new_tokens = 16;
        opts.seed           = 7;
        std::string streamed;
        auto stats = model.generate_stream(
            llmoo::String("Hi"), opts,
            [&](const std::string& delta, int32_t) -> bool {
                streamed += delta;
                return true;
            });
        EXPECT_EQ(streamed, "Hello world") << "temp=" << temp;
        EXPECT_EQ(stats.finish_reason, "stop") << "temp=" << temp;
        EXPECT_EQ(streamed.find("User"), std::string::npos) << "Leaked stop sequence! temp=" << temp;
        EXPECT_EQ(streamed.find('\n'), std::string::npos) << "Leaked stop prefix! temp=" << temp;
    }

    // 6. Partial prefix "##" followed by non-stop " world" + "<end_of_turn>" flushes cleanly without losing "##"
    {
        be->set_script({2, 5, 5, 3, 4, 9});
        llmoo::GenerateOptions opts;
        opts.temperature    = 0.0f;
        opts.max_new_tokens = 16;
        std::string streamed;
        auto stats = model.generate_stream(
            llmoo::String("Hi"), opts,
            [&](const std::string& delta, int32_t) -> bool {
                streamed += delta;
                return true;
            });
        EXPECT_EQ(streamed, "Hello## world");
        EXPECT_EQ(stats.finish_reason, "stop");
    }
}

TEST(OomDslTest, TupleReturnAndNewVideoAudioOpsParityCpuVsMlx) {
    auto fill_seq = [](size_t n, float scale, float bias) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = std::sin(static_cast<float>(i + 1) * 0.37f) * scale + bias;
        }
        return v;
    };
    auto add_tensor = [&](llmoo::io::ParsedModel& pm,
                          const std::string& name,
                          const std::vector<int64_t>& dims,
                          float sc,
                          float bias) {
        size_t tot = 1;
        for (int64_t d : dims) tot *= static_cast<size_t>(d);
        auto data = fill_seq(tot, sc, bias);
        llmoo::io::RawTensorData rt;
        rt.name  = name;
        rt.dims  = dims;
        rt.dtype = llmoo::DType::F32;
        rt.bytes.resize(data.size() * sizeof(float));
        std::memcpy(rt.bytes.data(), data.data(), rt.bytes.size());
        pm.weight_shapes[name] = {dims, llmoo::DType::F32};
        pm.tensors.push_back(std::move(rt));
    };

    const std::string arch_dir = []() -> std::string {
#ifdef LLMOO_SOURCE_DIR
        return (std::filesystem::path(LLMOO_SOURCE_DIR) / "arch").string();
#else
        return "arch";
#endif
    }();

    // 1. Multi-output tuple return + @optimize(forward) schedule + pure-.oom blocks (adaln_modulate / apply_rope) /
    //    slice_qkv(head_dim) / weight_tensor / slice_rows / 3-way concat / repeat(block=1) / gelu(tanh=true) / weightless layernorm
    const char* kTupleAndDiTOpsOom = R"oom(
@arch("test_tuple_dit_ops")

import "blocks/adaln_modulate.oom" as adaln;
import "blocks/apply_rope.oom" as rope_apply;

fn arch(cfg: Config) -> Arch {
    let n_head = cfg.int("n_head", 2);
    let head_dim = cfg.int("head_dim", 4);
    let d = n_head * head_dim;
    let d2 = cfg.int("d2", 4);

    weight reg("reg"):          f32[d, 2];
    weight qkv_w("qkv.weight"): f32[d, 3 * d];
    weight gate_w("gate.weight"): f32[d, n_head];
    weight proj1("proj1.weight"): f32[d, d2];
    weight proj2("proj2.weight"): f32[d, d2];

    block ada_t:     adaln("") mapping { "scale_shift_table": "table" };
    block ada_notab: adaln("__none__.");
}

@optimize(forward)
fn opt(s: ComputeSchedule) {
    s.ffn_chunk_tokens(4);
    s.periodic_eval_layers(1);
    s.keep_fp32_weights(true);
}

fn forward(
    a: Arch,
    x: f32[.., a.d],
    y: f32[.., a.d],
    mod_v: f32[.., 3 * a.d],
    idx_s: f32[.., 1],
    idx_1: f32[1, 1],
    cos_t: f32[.., 2],
    sin_t: f32[.., 2],
    row_rng: f32[2]
) -> (f32[.., a.d2], f32[.., a.d2]) {
    let reg_t = weight_tensor(a.reg, reshape_dim=a.d);
    let cat = reg_t >> concat(x, y, axis=-2);
    let x_only = cat >> slice_rows(2, 4);
    let y_only = cat >> slice_rows(row_rng);

    let xn = x_only >> layernorm(eps=1e-6)
                    >> a.ada_t(mod_v, idx_s, dim=a.d, scale_off=0, shift_off=1);
    let (q, k, v) = (xn >> linear(a.qkv_w)) >> slice_qkv(head_dim=a.head_dim);
    let qr = q >> rope_apply(cos_t, sin_t, head_dim=a.head_dim, n_head=a.n_head, rotary=1.0);
    let kr = k >> rope_apply(cos_t, sin_t, head_dim=a.head_dim, n_head=a.n_head, rotary=1.0);
    let g = (xn >> linear(a.gate_w) >> sigmoid() >> scale(2.0)) >> repeat(a.head_dim, block=1);
    let h1 = ((qr + kr + v) * g) >> gelu(tanh=true)
                                 >> a.ada_t(mod_v, idx_s, dim=a.d, scale_off=2, gate_only=true);
    let out1 = (x_only + h1) >> linear(a.proj1);

    let yn = y_only >> layernorm(eps=1e-6)
                    >> a.ada_notab(mod_v, idx_1, dim=a.d, scale_off=0, shift_off=1);
    let out2 = yn >> linear(a.proj2);
    return (out1, out2);
}
)oom";

    {
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "test_tuple_dit_ops";
        add_tensor(pm, "reg",          {8, 2},  0.3f, 0.1f);
        add_tensor(pm, "qkv.weight",   {8, 24}, 0.2f, 0.0f);
        add_tensor(pm, "gate.weight",  {8, 2},  0.3f, 0.0f);
        add_tensor(pm, "table",        {24},    0.1f, 0.0f);
        add_tensor(pm, "proj1.weight", {8, 4},  0.25f, 0.0f);
        add_tensor(pm, "proj2.weight", {8, 4},  0.25f, 0.0f);

        llmoo::ModelIR ir;
        std::string err;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(kTupleAndDiTOpsOom, pm.cfg, pm.weight_shapes, ir, &err, arch_dir)) << err;
        ASSERT_EQ(ir.output_slots.size(), 2u);
        EXPECT_EQ(ir.output_slots[0], "logits");
        EXPECT_EQ(ir.output_slots[1], "logits_1");
        ASSERT_TRUE(ir.compute_schedule.enabled);
        EXPECT_EQ(ir.compute_schedule.ffn_chunk_tokens, 4);
        EXPECT_EQ(ir.compute_schedule.periodic_eval_layers, 1);
        EXPECT_TRUE(ir.compute_schedule.keep_fp32_weights);

        auto run_backend = [&](const std::string& bname,
                               std::vector<float>& o0,
                               std::vector<float>& o1) -> bool {
            auto be = llmoo::create_backend(bname);
            if (!be) return false;
            llmoo::ModelConfig ocfg;
            llmoo::VocabData ovocab;
            llmoo::TensorShapeMap oshapes;
            EXPECT_TRUE(be->load_parsed_model(pm, ocfg, ovocab, oshapes));
            llmoo::CompiledIR cir;
            std::string cerr;
            EXPECT_TRUE(llmoo::compile_ir(ir, ocfg, oshapes, be->capabilities(), cir, &cerr)) << cerr;
            EXPECT_TRUE(be->init_caches(cir));

            std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
            in_slots["inputs"]  = fill_seq(4 * 8, 0.5f, 0.1f);
            in_slots["y"]       = fill_seq(3 * 8, 0.4f, -0.1f);
            in_slots["mod_v"]   = fill_seq(2 * 24, 0.15f, 0.05f);
            in_slots["idx_s"]   = {0.0f, 1.0f, 0.0f, 1.0f};
            in_slots["idx_1"]   = {1.0f};
            in_slots["cos_t"]   = fill_seq(4 * 2, 0.5f, 0.5f);
            in_slots["sin_t"]   = fill_seq(4 * 2, 0.5f, 0.0f);
            in_slots["row_rng"] = {6.0f, 3.0f};

            EXPECT_TRUE(be->execute_subgraph(cir, 0, static_cast<int>(cir.ir.ops.size()),
                                             {}, 0, in_slots, out_slots));
            o0 = out_slots["logits"];
            o1 = out_slots["logits_1"];
            return true;
        };

        std::vector<float> cpu0, cpu1, mlx0, mlx1;
        ASSERT_TRUE(run_backend("cpu", cpu0, cpu1));
        ASSERT_EQ(cpu0.size(), 16u);
        ASSERT_EQ(cpu1.size(), 12u);
        if (run_backend("mlx", mlx0, mlx1)) {
            ASSERT_EQ(mlx0.size(), cpu0.size());
            ASSERT_EQ(mlx1.size(), cpu1.size());
            float max_d0 = 0.0f, max_d1 = 0.0f;
            for (size_t i = 0; i < cpu0.size(); ++i) max_d0 = std::max(max_d0, std::fabs(cpu0[i] - mlx0[i]));
            for (size_t i = 0; i < cpu1.size(); ++i) max_d1 = std::max(max_d1, std::fabs(cpu1[i] - mlx1[i]));
            EXPECT_LT(max_d0, 1e-3f);
            EXPECT_LT(max_d1, 1e-3f);
        }
    }

    // 2. Explicit pad + Conv3D + pure-.oom DepthToSpace3D (drop_t & ltx_unpatchify)
    const char* kConv3dD2sOom = R"oom(
@arch("test_conv3d_d2s")

import "blocks/depth_to_space_3d.oom" as d2s3d;

fn arch(cfg: Config) -> Arch {
    let cin = cfg.int("cin", 4);
    let cmid = cfg.int("cmid", 16);
    weight c1_w("c1.weight"): f32[cin, 3, 3, 3, cmid];
    weight c1_b("c1.bias"):   f32[cmid];
    weight c2_w("c2.weight"): f32[2, 3, 3, 3, 8];
    weight c2_b("c2.bias"):   f32[8];
    weight c3_w("c3.weight"): f32[2, 3, 3, 3, 4];
    weight c3_b("c3.bias"):   f32[4];
}

fn forward(a: Arch, x: f32[.., a.cin]) -> f32[.., 4] {
    let h1 = x >> pad(t=[1, 1], mode="replicate")
               >> conv3d(a.c1_w, a.c1_b, pad_t=0, pad_h=1, pad_w=1)
               >> d2s3d(c_out=2, up_t=2, up_h=2, up_w=2, drop_t=1);
    let h2 = h1 >> pad(t=[2, 0], mode="constant")
                >> pad(h=[1, 1], w=[1, 1], mode="reflect")
                >> conv3d(a.c2_w, a.c2_b)
                >> d2s3d(c_out=2, up_t=1, up_h=2, up_w=2, mode="ltx_unpatchify");
    let h3 = h2 >> pad(t=[2, 0], mode="constant")
                >> pad(h=[0, 1], w=[0, 1], mode="reflect")
                >> conv3d(a.c3_w, a.c3_b, stride_t=1, stride_h=2, stride_w=2);
    return h3;
}
)oom";

    {
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "test_conv3d_d2s";
        add_tensor(pm, "c1.weight", {4, 3, 3, 3, 16}, 0.1f, 0.0f);
        add_tensor(pm, "c1.bias",   {16}, 0.05f, 0.0f);
        add_tensor(pm, "c2.weight", {2, 3, 3, 3, 8}, 0.1f, 0.0f);
        add_tensor(pm, "c2.bias",   {8}, 0.05f, 0.0f);
        add_tensor(pm, "c3.weight", {2, 3, 3, 3, 4}, 0.1f, 0.0f);
        add_tensor(pm, "c3.bias",   {4}, 0.05f, 0.0f);

        llmoo::ModelIR ir;
        std::string err;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(kConv3dD2sOom, pm.cfg, pm.weight_shapes, ir, &err, arch_dir)) << err;

        auto run_backend = [&](const std::string& bname, std::vector<float>& out) -> bool {
            auto be = llmoo::create_backend(bname);
            if (!be) return false;
            llmoo::ModelConfig ocfg;
            llmoo::VocabData ovocab;
            llmoo::TensorShapeMap oshapes;
            EXPECT_TRUE(be->load_parsed_model(pm, ocfg, ovocab, oshapes));
            llmoo::CompiledIR cir;
            std::string cerr;
            EXPECT_TRUE(llmoo::compile_ir(ir, ocfg, oshapes, be->capabilities(), cir, &cerr)) << cerr;
            EXPECT_TRUE(be->init_caches(cir));

            std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
            // Grid: T=2, H=2, W=2 -> after d2s(2,2,2,drop_t=1): T=3, H=4, W=4 -> after d2s(1,2,2): T=3, H=8, W=8 -> after stride2: T=3, H=4, W=4
            in_slots["inputs"]     = fill_seq(2 * 2 * 2 * 4, 0.5f, 0.0f);
            in_slots["__grid_thw"] = {2.0f, 2.0f, 2.0f};
            EXPECT_TRUE(be->execute_subgraph(cir, 0, static_cast<int>(cir.ir.ops.size()),
                                             {}, 0, in_slots, out_slots));
            out = out_slots["logits"];
            return true;
        };

        std::vector<float> cpu_out, mlx_out;
        ASSERT_TRUE(run_backend("cpu", cpu_out));
        ASSERT_EQ(cpu_out.size(), static_cast<size_t>(3 * 4 * 4 * 4));
        if (run_backend("mlx", mlx_out)) {
            ASSERT_EQ(mlx_out.size(), cpu_out.size());
            float max_d = 0.0f;
            for (size_t i = 0; i < cpu_out.size(); ++i) max_d = std::max(max_d, std::fabs(cpu_out[i] - mlx_out[i]));
            EXPECT_LT(max_d, 1e-3f);
        }
    }

    // 3. ConvTranspose1D + pure-.oom SnakeBeta1d (with & without anti-aliased 12-tap filters)
    const char* kAudioOpsOom = R"oom(
@arch("test_audio_ops")

import "blocks/snake_beta1d.oom" as snake_beta1d;

fn arch(cfg: Config) -> Arch {
    let cin = cfg.int("cin", 4);
    let cout = cfg.int("cout", 4);
    weight up_w("up.weight"):       f32[cin, 4, cout];
    weight up_b("up.bias"):         f32[cout];
    block s1: snake_beta1d("s1.") mapping {
        "act.alpha": "alpha",
        "act.beta": "beta",
        "upsample.filter": "up_filter",
        "downsample.lowpass.filter": "down_filter"
    };
    block s2: snake_beta1d("s2.") mapping {
        "act.alpha": "alpha",
        "act.beta": "beta"
    };
}

fn forward(a: Arch, x: f32[.., a.cin]) -> f32[.., a.cout] {
    let h = x >> conv_transpose1d(a.up_w, a.up_b, stride=2, padding=1)
              >> a.s1(channels=a.cout)
              >> a.s2(channels=a.cout);
    return h;
}
)oom";

    {
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "test_audio_ops";
        add_tensor(pm, "up.weight",      {4, 4, 4}, 0.15f, 0.0f);
        add_tensor(pm, "up.bias",        {4}, 0.05f, 0.0f);
        add_tensor(pm, "s1.alpha",       {4}, 0.2f, 0.0f);
        add_tensor(pm, "s1.beta",        {4}, 0.2f, 0.0f);
        add_tensor(pm, "s1.up_filter",   {12, 1, 1}, 0.05f, 0.08f);
        add_tensor(pm, "s1.down_filter", {12, 1, 1}, 0.05f, 0.08f);
        add_tensor(pm, "s2.alpha",       {4}, 0.2f, 0.0f);
        add_tensor(pm, "s2.beta",        {4}, 0.2f, 0.0f);

        llmoo::ModelIR ir;
        std::string err;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(kAudioOpsOom, pm.cfg, pm.weight_shapes, ir, &err, arch_dir)) << err;

        auto run_backend = [&](const std::string& bname, std::vector<float>& out) -> bool {
            auto be = llmoo::create_backend(bname);
            if (!be) return false;
            llmoo::ModelConfig ocfg;
            llmoo::VocabData ovocab;
            llmoo::TensorShapeMap oshapes;
            EXPECT_TRUE(be->load_parsed_model(pm, ocfg, ovocab, oshapes));
            llmoo::CompiledIR cir;
            std::string cerr;
            EXPECT_TRUE(llmoo::compile_ir(ir, ocfg, oshapes, be->capabilities(), cir, &cerr)) << cerr;
            EXPECT_TRUE(be->init_caches(cir));

            std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
            in_slots["inputs"] = fill_seq(8 * 4, 0.5f, 0.0f);
            EXPECT_TRUE(be->execute_subgraph(cir, 0, static_cast<int>(cir.ir.ops.size()),
                                             {}, 0, in_slots, out_slots));
            out = out_slots["logits"];
            return true;
        };

        std::vector<float> cpu_out, mlx_out;
        ASSERT_TRUE(run_backend("cpu", cpu_out));
        ASSERT_EQ(cpu_out.size(), static_cast<size_t>(16 * 4));
        if (run_backend("mlx", mlx_out)) {
            ASSERT_EQ(mlx_out.size(), cpu_out.size());
            float max_d = 0.0f;
            for (size_t i = 0; i < cpu_out.size(); ++i) max_d = std::max(max_d, std::fabs(cpu_out[i] - mlx_out[i]));
            EXPECT_LT(max_d, 1e-3f);
        }
    }
}
