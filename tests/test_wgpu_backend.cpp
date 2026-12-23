#include "llmoo/llmoo.hpp"
#include "../src/backend/wgpu/wgpu_backend.hpp"
#include "../src/backend/wgpu/wgpu_shaders.hpp"
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

uint16_t f32_to_bf16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    return static_cast<uint16_t>(x >> 16);
}

void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& src) {
    const size_t n_blk = src.size() / 32;
    std::vector<uint8_t> out(n_blk * 34, 0);
    for (size_t b = 0; b < n_blk; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float d  = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = out.data() + b * 34;
        write_u16_le(bp, f32_to_f16(d));
        for (size_t i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::lround(src[b * 32 + i] * id));
            q = std::clamp(q, -127, 127);
            bp[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
    return out;
}

std::vector<uint8_t> quantize_q4_0(const std::vector<float>& src) {
    const size_t n_blk = src.size() / 32;
    std::vector<uint8_t> out(n_blk * 18, 0);
    for (size_t b = 0; b < n_blk; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float d  = amax / 7.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = out.data() + b * 18;
        write_u16_le(bp, f32_to_f16(d));
        for (size_t j = 0; j < 16; ++j) {
            int q0 = std::clamp(static_cast<int>(std::lround(src[b * 32 + j] * id)) + 8, 0, 15);
            int q1 = std::clamp(static_cast<int>(std::lround(src[b * 32 + j + 16] * id)) + 8, 0, 15);
            bp[2 + j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
    return out;
}

// Pack synthetic Q4_K super-block (256 elems -> 144 bytes) with known scales/mins
std::vector<uint8_t> make_q4_k_weights(size_t rows, size_t cols, std::vector<float>& out_ref) {
    const size_t n_sb = (rows * cols) / 256;
    std::vector<uint8_t> raw(n_sb * 144, 0);
    out_ref.assign(rows * cols, 0.0f);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* bp = raw.data() + sb * 144;
        const float d = 0.05f;
        const float dmin = 0.02f;
        write_u16_le(bp, f32_to_f16(d));
        write_u16_le(bp + 2, f32_to_f16(dmin));
        for (int j = 0; j < 4; ++j) {
            bp[4 + j]     = static_cast<uint8_t>((j + 2) & 63);
            bp[4 + j + 4] = static_cast<uint8_t>((j + 1) & 63);
            bp[4 + j + 8] = static_cast<uint8_t>(((j + 3) & 0xF) | (((j + 2) & 0xF) << 4));
        }
        for (int i = 0; i < 128; ++i) {
            uint8_t lo = static_cast<uint8_t>((sb + i) % 16);
            uint8_t hi = static_cast<uint8_t>((sb + i * 3 + 5) % 16);
            bp[16 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        // Compute exact reference
        auto get_sm = [&](int j, uint8_t& sc, uint8_t& m) {
            if (j < 4) { sc = bp[4 + j] & 63; m = bp[4 + j + 4] & 63; }
            else {
                sc = static_cast<uint8_t>((bp[4 + j + 4] & 0xF) | ((bp[4 + j - 4] >> 6) << 4));
                m  = static_cast<uint8_t>((bp[4 + j + 4] >> 4) | ((bp[4 + j] >> 6) << 4));
            }
        };
        // Decode actual fp16 rounded d, dmin
        float d_f = 0.0f, dm_f = 0.0f;
        {
            uint16_t h0 = f32_to_f16(d), h1 = f32_to_f16(dmin);
            auto h2f = [](uint16_t h) {
                uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
                uint32_t e = ((h >> 10) & 0x1F) + 112;
                uint32_t m = (h & 0x3FF) << 13;
                uint32_t b = s | (e << 23) | m;
                float f = 0.0f; std::memcpy(&f, &b, 4); return f;
            };
            d_f = h2f(h0); dm_f = h2f(h1);
        }
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            get_sm(2 * g, sc0, m0);
            get_sm(2 * g + 1, sc1, m1);
            for (int l = 0; l < 32; ++l) {
                uint8_t q = bp[16 + g * 32 + l];
                out_ref[sb * 256 + (2 * g) * 32 + l]     = d_f * sc0 * (q & 0xF) - dm_f * m0;
                out_ref[sb * 256 + (2 * g + 1) * 32 + l] = d_f * sc1 * (q >> 4)  - dm_f * m1;
            }
        }
    }
    return raw;
}

// Pack synthetic Q6_K super-block (256 elems -> 210 bytes)
std::vector<uint8_t> make_q6_k_weights(size_t rows, size_t cols, std::vector<float>& out_ref) {
    const size_t n_sb = (rows * cols) / 256;
    std::vector<uint8_t> raw(n_sb * 210, 0);
    out_ref.assign(rows * cols, 0.0f);
    const float d = 0.025f;
    uint16_t dh = f32_to_f16(d);
    auto h2f = [](uint16_t h) {
        uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
        uint32_t e = ((h >> 10) & 0x1F) + 112;
        uint32_t m = (h & 0x3FF) << 13;
        uint32_t b = s | (e << 23) | m;
        float f = 0.0f; std::memcpy(&f, &b, 4); return f;
    };
    const float d_f = h2f(dh);

    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* bp = raw.data() + sb * 210;
        for (int i = 0; i < 128; ++i) bp[i] = static_cast<uint8_t>((sb * 7 + i * 13) & 0xFF);
        for (int i = 0; i < 64; ++i)  bp[128 + i] = static_cast<uint8_t>((sb * 3 + i * 5) & 0xFF);
        for (int i = 0; i < 16; ++i)  bp[192 + i] = static_cast<uint8_t>(static_cast<int8_t>((i % 7) - 3));
        write_u16_le(bp + 208, dh);

        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql_p = ql + n * 64;
            const uint8_t* qh_p = qh + n * 32;
            const int8_t*  sc_p = sc + n * 8;
            float* on = out_ref.data() + sb * 256 + n * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const uint8_t qlo0 = ql_p[l], qlo1 = ql_p[l + 32], qhi = qh_p[l];
                const int q1 = static_cast<int>((qlo0 & 0xF) | (((qhi >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((qlo1 & 0xF) | (((qhi >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((qlo0 >> 4)  | (((qhi >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((qlo1 >> 4)  | (((qhi >> 6) & 3) << 4)) - 32;
                on[l +  0] = d_f * sc_p[is + 0] * q1;
                on[l + 32] = d_f * sc_p[is + 2] * q2;
                on[l + 64] = d_f * sc_p[is + 4] * q3;
                on[l + 96] = d_f * sc_p[is + 6] * q4;
            }
        }
    }
    return raw;
}

} // namespace

TEST(WgpuBackendTest, QuantizedLinearAndEmbeddingAllFormats) {
    const int K = 256;
    const int N = 16;
    const int M = 3;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(M * K));
    std::vector<float> w_f32(static_cast<size_t>(N * K));
    for (float& v : x) v = dist(rng);
    for (float& v : w_f32) v = dist(rng);

    auto run_format = [&](llmoo::DType dt, const void* raw_w, size_t raw_bytes,
                          const std::vector<float>& ref_w, float tol) {
        llmoo::WgpuBackend backend;
        llmoo::ModelConfig cfg;
        cfg.arch = "quant_test";
        cfg.set("input_dim", K);
        cfg.set("n_embd", K);
        cfg.set("n_vocab", N);

        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend.load_raw_tensors(
            cfg, {{"w.weight", {K, N}, dt, raw_w, raw_bytes}}, shapes));

        // 1. Verify Linear [M, K] @ [N, K]^T
        {
            llmoo::GraphBuilder g("quant_lin");
            g.inputs >> llmoo::linear("w.weight") >> g.logits;
            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, backend.capabilities(), comp, &err)) << err;
            std::vector<float> out;
            ASSERT_TRUE(backend.forward_batch(comp, x, M, out));
            ASSERT_EQ(out.size(), static_cast<size_t>(M * N));
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) ref += x[m * K + k] * ref_w[n * K + k];
                    EXPECT_NEAR(out[m * N + n], ref, tol)
                        << "Linear dtype=" << llmoo::dtype_name(dt) << " m=" << m << " n=" << n;
                }
            }
        }

        // 2. Verify Embedding lookup + read_all_weights_f32 round-trip
        {
            llmoo::GraphBuilder g("quant_emb");
            g.tokens >> llmoo::embedding("w.weight") >> g.logits;
            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, backend.capabilities(), comp, &err)) << err;
            std::vector<float> out;
            ASSERT_TRUE(backend.execute(comp, {2, 7}, 0, out));
            ASSERT_EQ(out.size(), static_cast<size_t>(K));
            for (int k = 0; k < K; ++k) {
                EXPECT_NEAR(out[k], ref_w[7 * K + k], tol)
                    << "Embedding dtype=" << llmoo::dtype_name(dt) << " k=" << k;
            }

            std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>> exported;
            ASSERT_TRUE(backend.read_all_weights_f32(exported));
            ASSERT_EQ(exported.size(), 1u);
            EXPECT_EQ(std::get<0>(exported[0]), "w.weight");
            ASSERT_EQ(std::get<2>(exported[0]).size(), static_cast<size_t>(N * K));
            EXPECT_NEAR(std::get<2>(exported[0])[7 * K + 13], ref_w[7 * K + 13], tol);
        }
    };

    // F32
    run_format(llmoo::DType::F32, w_f32.data(), w_f32.size() * 4, w_f32, 1e-3f);

    // F16
    {
        std::vector<uint16_t> w_f16(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) w_f16[i] = f32_to_f16(w_f32[i]);
        run_format(llmoo::DType::F16, w_f16.data(), w_f16.size() * 2, w_f32, 5e-2f);
    }

    // BF16
    {
        std::vector<uint16_t> w_bf16(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) w_bf16[i] = f32_to_bf16(w_f32[i]);
        run_format(llmoo::DType::BF16, w_bf16.data(), w_bf16.size() * 2, w_f32, 1.5e-1f);
    }

    // Q8_0
    {
        auto raw = quantize_q8_0(w_f32);
        run_format(llmoo::DType::Q8_0, raw.data(), raw.size(), w_f32, 2e-1f);
    }

    // Q4_0
    {
        auto raw = quantize_q4_0(w_f32);
        // Compare against exact Q4_0 dequantized reference
        std::vector<float> ref_q4(w_f32.size(), 0.0f);
        for (size_t b = 0; b < w_f32.size() / 32; ++b) {
            const uint8_t* bp = raw.data() + b * 18;
            uint16_t h = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
            uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
            uint32_t e = ((h >> 10) & 0x1F) + 112;
            uint32_t m = (h & 0x3FF) << 13;
            uint32_t bits = s | (e << 23) | m;
            float d = 0.0f; std::memcpy(&d, &bits, 4);
            for (size_t j = 0; j < 16; ++j) {
                ref_q4[b * 32 + j]      = d * static_cast<float>(static_cast<int>(bp[2 + j] & 0xF) - 8);
                ref_q4[b * 32 + j + 16] = d * static_cast<float>(static_cast<int>(bp[2 + j] >> 4) - 8);
            }
        }
        run_format(llmoo::DType::Q4_0, raw.data(), raw.size(), ref_q4, 1e-3f);
    }

    // Q4_K
    {
        std::vector<float> ref_q4k;
        auto raw = make_q4_k_weights(N, K, ref_q4k);
        run_format(llmoo::DType::Q4_K, raw.data(), raw.size(), ref_q4k, 1e-3f);
    }

    // Q6_K
    {
        std::vector<float> ref_q6k;
        auto raw = make_q6_k_weights(N, K, ref_q6k);
        run_format(llmoo::DType::Q6_K, raw.data(), raw.size(), ref_q6k, 1e-3f);
    }
}

TEST(WgpuBackendTest, RopeBothModesAndExecuteGreedy) {
    llmoo::WgpuBackend backend;
    llmoo::ModelConfig cfg;
    cfg.arch = "rope_modes";
    cfg.set("input_dim", 16);
    cfg.set("n_head", 2);
    cfg.set("head_dim", 8);
    cfg.set("rope_base", 10000.0f);

    std::vector<float> inp(2 * 16);
    for (size_t i = 0; i < inp.size(); ++i) inp[i] = std::sin(static_cast<float>(i + 1) * 0.37f);

    for (bool interleaved : {false, true}) {
        llmoo::GraphBuilder g("rope_check");
        llmoo::OpAttr ra;
        ra.n_head = 2; ra.head_dim = 8; ra.rope_interleaved = interleaved; ra.rope_base = 10000.0f;
        g.inputs >> llmoo::rope_neox(ra) >> g.logits;

        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend.init_empty(cfg, {}, 1, shapes));
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, backend.capabilities(), comp, &err)) << err;

        std::vector<float> out;
        ASSERT_TRUE(backend.forward_batch(comp, inp, 2, out));
        ASSERT_EQ(out.size(), inp.size());

        // Verify against exact math
        for (int t = 0; t < 2; ++t) {
            for (int h = 0; h < 2; ++h) {
                const float* xr = inp.data() + t * 16 + h * 8;
                const float* yr = out.data() + t * 16 + h * 8;
                for (int i = 0; i < 4; ++i) {
                    double freq = std::pow(10000.0, -2.0 * i / 8.0);
                    double ang  = static_cast<double>(t) * freq;
                    float cs = static_cast<float>(std::cos(ang));
                    float sn = static_cast<float>(std::sin(ang));
                    if (interleaved) {
                        EXPECT_NEAR(yr[2 * i],     xr[2 * i] * cs - xr[2 * i + 1] * sn, 1e-4f);
                        EXPECT_NEAR(yr[2 * i + 1], xr[2 * i] * sn + xr[2 * i + 1] * cs, 1e-4f);
                    } else {
                        EXPECT_NEAR(yr[i],     xr[i] * cs - xr[i + 4] * sn, 1e-4f);
                        EXPECT_NEAR(yr[i + 4], xr[i] * sn + xr[i + 4] * cs, 1e-4f);
                    }
                }
            }
        }
    }
}

TEST(WgpuBackendTest, CausalLmTransformerGpuTrainingConvergence) {
    // Tiny Llama-style Causal LM (EMBEDDING + RMSNorm + RoPE(interleaved=true) + GQA + SwiGLU + Residual)
    // Verify full GPU backprop + AdamW + grad clipping drives sequence cross-entropy loss down cleanly!
    llmoo::WgpuBackend backend;
    llmoo::ModelConfig cfg;
    cfg.arch = "llama";
    cfg.set("n_embd", 32);
    cfg.set("n_ff", 64);
    cfg.set("n_layer", 2);
    cfg.set("n_head", 4);
    cfg.set("n_head_kv", 2);
    cfg.set("head_dim", 8);
    cfg.set("n_vocab", 16);
    cfg.set("n_ctx", 32);

    std::vector<llmoo::ParamSpec> specs;
    std::string err;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("llama", cfg, specs, &err)) << err;

    llmoo::TensorShapeMap shapes;
    ASSERT_TRUE(backend.init_empty(cfg, specs, 42, shapes));

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("llama", cfg, shapes, ir));
    llmoo::CompiledIR comp;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, backend.capabilities(), comp, &err)) << err;
    ASSERT_TRUE(backend.init_caches(comp));

    // Simple repeating token pattern: 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 1 ...
    const std::vector<int32_t> tokens  = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<int32_t> targets = {2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 1};

    llmoo::TrainConfig tcfg;
    tcfg.lr           = 2e-2f;
    tcfg.weight_decay = 1e-4f;
    tcfg.optimizer    = llmoo::OptimizerType::AdamW;

    llmoo::TrainMetrics first_m{}, last_m{};
    for (int step = 0; step < 30; ++step) {
        llmoo::TrainMetrics m{};
        ASSERT_TRUE(backend.train_step_tokens(comp, tokens, targets, tcfg, m, /*max_grad_norm=*/1.0f));
        ASSERT_TRUE(std::isfinite(m.loss));
        if (step == 0) first_m = m;
        last_m = m;
    }

    EXPECT_LT(last_m.loss, first_m.loss * 0.25);
    EXPECT_GE(last_m.accuracy, 0.90);

    // Also verify execute_greedy matches execute argmax after training
    backend.reset_caches();
    std::vector<float> logits;
    ASSERT_TRUE(backend.execute(comp, {1, 2, 3}, 0, logits));
    int32_t cpu_best = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());

    backend.reset_caches();
    int32_t gpu_best = -1;
    ASSERT_TRUE(backend.execute_greedy(comp, {1, 2, 3}, 0, gpu_best));
    EXPECT_EQ(gpu_best, cpu_best);
    EXPECT_EQ(gpu_best, 4);
}

TEST(WgpuBackendTest, AllWgslShadersValidateCleanlyAndMseSgdConverges) {
    llmoo::WgpuBackend backend;
    auto& hal = backend.hal();
    ASSERT_TRUE(hal.is_ready());
    hal.clear_error();

    const std::pair<const char*, const char*> all_shaders[] = {
        {"emb_f32",             llmoo::wgpu_shaders::kEmbeddingF32},
        {"emb_f16",             llmoo::wgpu_shaders::kEmbeddingF16},
        {"emb_bf16",            llmoo::wgpu_shaders::kEmbeddingBF16},
        {"emb_q8_0",            llmoo::wgpu_shaders::kEmbeddingQ8_0},
        {"emb_q4_0",            llmoo::wgpu_shaders::kEmbeddingQ4_0},
        {"emb_q4_k",            llmoo::wgpu_shaders::kEmbeddingQ4_K},
        {"emb_q6_k",            llmoo::wgpu_shaders::kEmbeddingQ6_K},
        {"matmul_f32_tiled",    llmoo::wgpu_shaders::kMatmulF32Tiled},
        {"gemv_f32",            llmoo::wgpu_shaders::kGemvF32},
        {"linear_f16",          llmoo::wgpu_shaders::kLinearF16},
        {"linear_bf16",         llmoo::wgpu_shaders::kLinearBF16},
        {"linear_q8_0",         llmoo::wgpu_shaders::kLinearQ8_0},
        {"linear_q4_0",         llmoo::wgpu_shaders::kLinearQ4_0},
        {"linear_q4_k",         llmoo::wgpu_shaders::kLinearQ4_K},
        {"linear_q6_k",         llmoo::wgpu_shaders::kLinearQ6_K},
        {"rms_norm",            llmoo::wgpu_shaders::kRmsNorm},
        {"layer_norm",          llmoo::wgpu_shaders::kLayerNorm},
        {"group_norm",          llmoo::wgpu_shaders::kGroupNorm},
        {"l2_norm",             llmoo::wgpu_shaders::kL2Norm},
        {"rope",                llmoo::wgpu_shaders::kRope},
        {"cache_write",         llmoo::wgpu_shaders::kCacheWrite},
        {"attention",           llmoo::wgpu_shaders::kAttention},
        {"unary",               llmoo::wgpu_shaders::kUnary},
        {"binary",              llmoo::wgpu_shaders::kBinary},
        {"add_inplace",         llmoo::wgpu_shaders::kAddInplace},
        {"softmax",             llmoo::wgpu_shaders::kSoftmax},
        {"slice_feat",          llmoo::wgpu_shaders::kSliceFeat},
        {"slice_qkv",           llmoo::wgpu_shaders::kSliceQkv},
        {"transpose_2d",        llmoo::wgpu_shaders::kTranspose2D},
        {"mean_pool",           llmoo::wgpu_shaders::kMeanPool},
        {"concat_last",         llmoo::wgpu_shaders::kConcatLast},
        {"repeat_kv",           llmoo::wgpu_shaders::kRepeatKv},
        {"pad_2d",              llmoo::wgpu_shaders::kPad2D},
        {"conv1d",              llmoo::wgpu_shaders::kConv1D},
        {"conv2d",              llmoo::wgpu_shaders::kConv2D},
        {"argmax",              llmoo::wgpu_shaders::kArgmax},
        {"cross_entropy_fb",    llmoo::wgpu_shaders::kCrossEntropyFwdBwd},
        {"mse_loss_fb",         llmoo::wgpu_shaders::kMseLossFwdBwd},
        {"linear_bwd_dw",       llmoo::wgpu_shaders::kLinearBwdDw},
        {"linear_bwd_dbias",    llmoo::wgpu_shaders::kLinearBwdDbias},
        {"act_bwd",             llmoo::wgpu_shaders::kActBwd},
        {"glu_bwd",             llmoo::wgpu_shaders::kGluBwd},
        {"ew_mul_bwd",          llmoo::wgpu_shaders::kEwMulBwd},
        {"rms_norm_bwd_dx",     llmoo::wgpu_shaders::kRmsNormBwdDx},
        {"rms_norm_bwd_dw",     llmoo::wgpu_shaders::kRmsNormBwdDw},
        {"ln_bwd_dx",           llmoo::wgpu_shaders::kLayerNormBwdDx},
        {"ln_bwd_dwdb",         llmoo::wgpu_shaders::kLayerNormBwdDwDb},
        {"emb_bwd",             llmoo::wgpu_shaders::kEmbeddingBwd},
        {"attn_bwd_dq",         llmoo::wgpu_shaders::kAttentionBwdDq},
        {"attn_bwd_dkv",        llmoo::wgpu_shaders::kAttentionBwdDkv},
        {"grad_norm_sq",        llmoo::wgpu_shaders::kGradNormSq},
        {"adamw_step",          llmoo::wgpu_shaders::kAdamW},
        {"sgd_step",            llmoo::wgpu_shaders::kSgd},
    };

    for (const auto& [key, src] : all_shaders) {
        auto p = hal.get_or_create_pipeline(key, src, "main");
        EXPECT_TRUE(p.valid()) << "Pipeline failed for shader: " << key;
        EXPECT_FALSE(hal.has_error()) << "WGSL validation error in shader: " << key;
    }

    // Verify Conv1D + MeanPool + L2Norm forward
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "conv_pool";
        cfg.set("input_dim", 4);
        llmoo::GraphBuilder g("conv_pool");
        llmoo::OpAttr ca; ca.kernel_size = 3; ca.padding = 1; ca.stride = 1;
        g.inputs >> llmoo::conv1d("c.weight", "c.bias", ca) >> llmoo::mean_pool() >> llmoo::l2_norm() >> g.logits;
        std::vector<llmoo::ParamSpec> ps = {
            {"c.weight", {4, 3, 6}, llmoo::DType::F32, llmoo::InitType::HeNormal},
            {"c.bias",   {6},       llmoo::DType::F32, llmoo::InitType::Zeros},
        };
        llmoo::TensorShapeMap sh;
        ASSERT_TRUE(backend.init_empty(cfg, ps, 7, sh));
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, sh, backend.capabilities(), comp, &err)) << err;
        std::vector<float> inp(5 * 4, 0.5f), out;
        ASSERT_TRUE(backend.forward_batch(comp, inp, 5, out));
        ASSERT_EQ(out.size(), 6u);
        float norm_sq = 0.0f;
        for (float v : out) norm_sq += v * v;
        EXPECT_NEAR(norm_sq, 1.0f, 1e-3f);
    }

    // Verify MSE regression + SGD optimizer convergence on GPU
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "mse_reg";
        cfg.set("input_dim", 4);
        llmoo::GraphBuilder g("mse_reg");
        g.inputs >> llmoo::linear("w1", "b1") >> llmoo::gelu() >> llmoo::linear("w2", "b2") >> g.logits;
        std::vector<llmoo::ParamSpec> ps = {
            {"w1", {4, 16}, llmoo::DType::F32, llmoo::InitType::HeNormal},
            {"b1", {16},    llmoo::DType::F32, llmoo::InitType::Zeros},
            {"w2", {16, 2}, llmoo::DType::F32, llmoo::InitType::XavierUniform},
            {"b2", {2},     llmoo::DType::F32, llmoo::InitType::Zeros},
        };
        llmoo::TensorShapeMap sh;
        ASSERT_TRUE(backend.init_empty(cfg, ps, 11, sh));
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, sh, backend.capabilities(), comp, &err)) << err;

        std::vector<float> xs = {
            1, 0, 0, 0,   0, 1, 0, 0,   0, 0, 1, 0,   0, 0, 0, 1,
            1, 1, 0, 0,   0, 1, 1, 0,   0, 0, 1, 1,   1, 0, 0, 1,
        };
        std::vector<float> ys = {
            1, 0,   0, 1,   1, 0,   0, 1,
            1, 1,   1, 1,   1, 1,   1, 1,
        };
        llmoo::TrainConfig tcfg;
        tcfg.lr = 0.1f;
        tcfg.optimizer = llmoo::OptimizerType::SGD;
        llmoo::TrainMetrics m0{}, mN{};
        for (int s = 0; s < 40; ++s) {
            llmoo::TrainMetrics m{};
            ASSERT_TRUE(backend.train_step_mse(comp, xs, ys, 8, tcfg, m));
            if (s == 0) m0 = m;
            mN = m;
        }
        EXPECT_LT(mN.loss, m0.loss * 0.1);
    }
}
