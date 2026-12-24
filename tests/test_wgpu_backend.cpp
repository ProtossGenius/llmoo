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
        // New optimized core WGSL 1.0 kernels (all <= 8 storage bindings, <= 16 KB shared mem)
        {"emb_q8_0_split",           llmoo::wgpu_shaders::kEmbeddingQ8_0Split},
        {"emb_q4_0_split",           llmoo::wgpu_shaders::kEmbeddingQ4_0Split},
        {"emb_q6_k_split",           llmoo::wgpu_shaders::kEmbeddingQ6_KSplit},
        {"emb_mlx_affine",           llmoo::wgpu_shaders::kEmbeddingMlxAffine},
        {"fused_residual_rmsnorm",   llmoo::wgpu_shaders::kFusedResidualRmsNorm},
        {"cache_write_f16",          llmoo::wgpu_shaders::kCacheWriteF16},
        {"rope_cache_f32",           llmoo::wgpu_shaders::kRopeCacheF32},
        {"rope_cache_f16",           llmoo::wgpu_shaders::kRopeCacheF16},
        {"attention_fast_f32",       llmoo::wgpu_shaders::kAttentionFastF32},
        {"attention_fast_f16",       llmoo::wgpu_shaders::kAttentionFastF16},
        {"argmax_stage1",            llmoo::wgpu_shaders::kArgmaxStage1},
        {"argmax_stage2",            llmoo::wgpu_shaders::kArgmaxStage2},
        {"split3",                   llmoo::wgpu_shaders::kSplit3},
        {"gemv_f32_vec4",            llmoo::wgpu_shaders::kGemvF32Vec4},
        {"gemv_f16_vec4",            llmoo::wgpu_shaders::kGemvF16Vec4},
        {"gemv_bf16_vec4",           llmoo::wgpu_shaders::kGemvBF16Vec4},
        {"gemv_q8_0_vec4",           llmoo::wgpu_shaders::kGemvQ8_0Vec4},
        {"gemv_q4_0_vec4",           llmoo::wgpu_shaders::kGemvQ4_0Vec4},
        {"gemv_q4_k_vec4",           llmoo::wgpu_shaders::kGemvQ4_KVec4},
        {"gemv_q6_k_vec4",           llmoo::wgpu_shaders::kGemvQ6_KVec4},
        {"gemv_mlx8_vec4",           llmoo::wgpu_shaders::kGemvMlx8Vec4},
        {"gemv_mlx4_vec4",           llmoo::wgpu_shaders::kGemvMlx4Vec4},
        {"gemv_qkv_q8_0_vec4",       llmoo::wgpu_shaders::kGemvQkvQ8_0Vec4},
        {"gemv_qkv_mlx8_vec4",       llmoo::wgpu_shaders::kGemvQkvMlx8Vec4},
        {"gemv_qkv_mlx4_vec4",       llmoo::wgpu_shaders::kGemvQkvMlx4Vec4},
        {"gemm_f32_tiled32x64",      llmoo::wgpu_shaders::kGemmF32Tiled32x64},
        {"gemm_f16_tiled32x64",      llmoo::wgpu_shaders::kGemmF16Tiled32x64},
        {"gemm_bf16_tiled32x64",     llmoo::wgpu_shaders::kGemmBF16Tiled32x64},
        {"gemm_q8_0_tiled32x64",     llmoo::wgpu_shaders::kGemmQ8_0Tiled32x64},
        {"gemm_q4_0_tiled32x64",     llmoo::wgpu_shaders::kGemmQ4_0Tiled32x64},
        {"gemm_q4_k_tiled32x64",     llmoo::wgpu_shaders::kGemmQ4_KTiled32x64},
        {"gemm_q6_k_tiled32x64",     llmoo::wgpu_shaders::kGemmQ6_KTiled32x64},
        {"gemm_mlx8_tiled32x64",     llmoo::wgpu_shaders::kGemmMlx8Tiled32x64},
        {"gemm_mlx4_tiled32x64",     llmoo::wgpu_shaders::kGemmMlx4Tiled32x64},
        {"gemm_q8_0_tiled64x64",     llmoo::wgpu_shaders::kGemmQ8_0Tiled64x64},
        {"gemm_mlx8_tiled64x64",     llmoo::wgpu_shaders::kGemmMlx8Tiled64x64},
        {"gemm_mlx4_tiled64x64",     llmoo::wgpu_shaders::kGemmMlx4Tiled64x64},
        {"gemm_f16_tiled64x64",      llmoo::wgpu_shaders::kGemmF16Tiled64x64},
        {"gemm_f32_tiled64x64",      llmoo::wgpu_shaders::kGemmF32Tiled64x64},
        {"fused_gu_gemv_f32",        llmoo::wgpu_shaders::kFusedGateUpGemvF32},
        {"fused_gu_gemv_f16",        llmoo::wgpu_shaders::kFusedGateUpGemvF16},
        {"fused_gu_gemv_bf16",       llmoo::wgpu_shaders::kFusedGateUpGemvBF16},
        {"fused_gu_gemv_q8_0",       llmoo::wgpu_shaders::kFusedGateUpGemvQ8_0},
        {"fused_gu_gemv_q4_0",       llmoo::wgpu_shaders::kFusedGateUpGemvQ4_0},
        {"fused_gu_gemv_q4_k",       llmoo::wgpu_shaders::kFusedGateUpGemvQ4_K},
        {"fused_gu_gemv_q6_k",       llmoo::wgpu_shaders::kFusedGateUpGemvQ6_K},
        {"fused_gu_gemv_mlx8",       llmoo::wgpu_shaders::kFusedGateUpGemvMlx8},
        {"fused_gu_gemv_mlx4",       llmoo::wgpu_shaders::kFusedGateUpGemvMlx4},
        {"fused_gu_gemm_f32",        llmoo::wgpu_shaders::kFusedGateUpGemmF32},
        {"fused_gu_gemm_f16",        llmoo::wgpu_shaders::kFusedGateUpGemmF16},
        {"fused_gu_gemm_bf16",       llmoo::wgpu_shaders::kFusedGateUpGemmBF16},
        {"fused_gu_gemm_q8_0",       llmoo::wgpu_shaders::kFusedGateUpGemmQ8_0},
        {"fused_gu_gemm_q4_0",       llmoo::wgpu_shaders::kFusedGateUpGemmQ4_0},
        {"fused_gu_gemm_q4_k",       llmoo::wgpu_shaders::kFusedGateUpGemmQ4_K},
        {"fused_gu_gemm_q6_k",       llmoo::wgpu_shaders::kFusedGateUpGemmQ6_K},
        {"fused_gu_gemm_mlx8",       llmoo::wgpu_shaders::kFusedGateUpGemmMlx8},
        {"fused_gu_gemm_mlx4",       llmoo::wgpu_shaders::kFusedGateUpGemmMlx4},
        {"fused_gu_gemm64x32_q8_0",  llmoo::wgpu_shaders::kFusedGateUpGemm64x32Q8_0},
        {"fused_gu_gemm64x32_mlx8",  llmoo::wgpu_shaders::kFusedGateUpGemm64x32Mlx8},
        {"fused_gu_gemm64x32_mlx4",  llmoo::wgpu_shaders::kFusedGateUpGemm64x32Mlx4},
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

TEST(WgpuBackendTest, TiledGemmAndMultiRowGemvAllFormatsParity) {
    // Exercises Multi-Row GEMV (M=1, 3), 32x64 Tiled GEMM (M=5, 35), AND 64x64 vec4-LDS GEMM (M=128)
    // with odd non-multiple-of-8/64 N=67 across F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K!
    const int K = 256;
    const int N = 67;

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> w_f32(static_cast<size_t>(N * K));
    std::vector<float> bias(static_cast<size_t>(N));
    for (float& v : w_f32) v = dist(rng);
    for (float& v : bias)  v = dist(rng);

    auto run_all_m = [&](llmoo::DType dt, const void* raw_w, size_t raw_bytes) {
        llmoo::WgpuBackend backend;
        llmoo::ModelConfig cfg;
        cfg.arch = "gemm_parity";
        cfg.set("input_dim", K);
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend.load_raw_tensors(
            cfg,
            {
                {"w.weight", {K, N}, dt, raw_w, raw_bytes},
                {"w.bias",   {N},    llmoo::DType::F32, bias.data(), bias.size() * sizeof(float)},
            },
            shapes));

        // Use backend's lossless host dequantization as exact reference weight matrix
        std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>> exported;
        ASSERT_TRUE(backend.read_all_weights_f32(exported));
        ASSERT_EQ(exported.size(), 2u);
        const auto& ref_w = std::get<2>(exported[0]);
        ASSERT_EQ(ref_w.size(), static_cast<size_t>(N * K));

        llmoo::GraphBuilder g("gemm_parity");
        g.inputs >> llmoo::linear("w.weight", "w.bias") >> g.logits;
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, backend.capabilities(), comp, &err)) << err;

        for (int M : {1, 3, 5, 35, 128}) {
            std::vector<float> x(static_cast<size_t>(M * K));
            for (float& v : x) v = dist(rng);
            std::vector<float> out;
            ASSERT_TRUE(backend.forward_batch(comp, x, M, out));
            ASSERT_EQ(out.size(), static_cast<size_t>(M * N));
            float max_err = 0.0f;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref = bias[static_cast<size_t>(n)];
                    for (int k = 0; k < K; ++k) {
                        ref += x[static_cast<size_t>(m * K + k)] * ref_w[static_cast<size_t>(n * K + k)];
                    }
                    max_err = std::max(max_err, std::fabs(out[static_cast<size_t>(m * N + n)] - ref));
                }
            }
            EXPECT_LT(max_err, 1e-3f) << "dtype=" << llmoo::dtype_name(dt) << " M=" << M;
        }
    };

    run_all_m(llmoo::DType::F32, w_f32.data(), w_f32.size() * sizeof(float));
    {
        std::vector<uint16_t> w16(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) w16[i] = f32_to_f16(w_f32[i]);
        run_all_m(llmoo::DType::F16, w16.data(), w16.size() * sizeof(uint16_t));
    }
    {
        std::vector<uint16_t> wbf(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) wbf[i] = f32_to_bf16(w_f32[i]);
        run_all_m(llmoo::DType::BF16, wbf.data(), wbf.size() * sizeof(uint16_t));
    }
    {
        auto raw = quantize_q8_0(w_f32);
        run_all_m(llmoo::DType::Q8_0, raw.data(), raw.size());
    }
    {
        auto raw = quantize_q4_0(w_f32);
        run_all_m(llmoo::DType::Q4_0, raw.data(), raw.size());
    }
    {
        std::vector<float> ref;
        auto raw = make_q4_k_weights(N, K, ref);
        run_all_m(llmoo::DType::Q4_K, raw.data(), raw.size());
    }
    {
        std::vector<float> ref;
        auto raw = make_q6_k_weights(N, K, ref);
        run_all_m(llmoo::DType::Q6_K, raw.data(), raw.size());
    }
}

TEST(WgpuBackendTest, MlxAffine4BitAnd8BitNativeExecutionAndParity) {
    // Verify native MLX Affine 8-bit (BF16 scales/biases, gs=64) and 4-bit (F16 scales/biases, gs=32)
    // across Embedding, Multi-Row GEMV (M=1, 3), 32x64 GEMM (M=5), 64x64 GEMM (M=128), and read_all_weights_f32!
    const int K = 256;
    const int N = 71; // intentionally non-multiple-of-8/64

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    for (int bits : {8, 4}) {
        const int gs = (bits == 8) ? 64 : 32;
        const bool is_bf16 = (bits == 8);
        const int n_groups = K / gs;
        const int vals_per_u32 = 32 / bits;
        const int packed_k = K / vals_per_u32;

        std::vector<uint32_t> q_words(static_cast<size_t>(N * packed_k), 0u);
        std::vector<uint16_t> sc_h(static_cast<size_t>(N * n_groups), 0u);
        std::vector<uint16_t> bi_h(static_cast<size_t>(N * n_groups), 0u);
        std::vector<float> ref_w(static_cast<size_t>(N * K), 0.0f);

        auto h_to_f = [&](uint16_t h) -> float {
            if (is_bf16) {
                uint32_t u = static_cast<uint32_t>(h) << 16;
                float f = 0.0f; std::memcpy(&f, &u, 4); return f;
            }
            uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
            uint32_t e = ((h >> 10) & 0x1Fu);
            uint32_t m = h & 0x3FFu;
            uint32_t u = (e == 0) ? s : (s | ((e + 112u) << 23) | (m << 13));
            float f = 0.0f; std::memcpy(&f, &u, 4); return f;
        };

        for (int r = 0; r < N; ++r) {
            for (int g = 0; g < n_groups; ++g) {
                const float sc_raw = 0.01f + 0.005f * static_cast<float>((r + g) % 7);
                const float bi_raw = -0.3f + 0.08f * static_cast<float>((r * 3 + g) % 9);
                const uint16_t s16 = is_bf16 ? f32_to_bf16(sc_raw) : f32_to_f16(sc_raw);
                const uint16_t b16 = is_bf16 ? f32_to_bf16(bi_raw) : f32_to_f16(bi_raw);
                sc_h[static_cast<size_t>(r * n_groups + g)] = s16;
                bi_h[static_cast<size_t>(r * n_groups + g)] = b16;
                const float sc_f = h_to_f(s16);
                const float bi_f = h_to_f(b16);
                const uint32_t qmax = (bits == 4) ? 15u : 255u;
                for (int i = 0; i < gs; ++i) {
                    const int c = g * gs + i;
                    const uint32_t q = static_cast<uint32_t>((r * 17 + c * 13 + 5) % (qmax + 1u));
                    q_words[static_cast<size_t>(r * packed_k + c / vals_per_u32)] |= (q << static_cast<uint32_t>((c % vals_per_u32) * bits));
                    ref_w[static_cast<size_t>(r * K + c)] = static_cast<float>(q) * sc_f + bi_f;
                }
            }
        }

        llmoo::io::ParsedModel parsed;
        parsed.cfg.arch = "mlx_test";
        parsed.cfg.set("input_dim", K);
        parsed.cfg.set("n_embd", K);
        parsed.cfg.set("n_vocab", N);

        llmoo::io::RawTensorData td;
        td.name  = "w.weight";
        td.dims  = {K, N};
        td.dtype = (bits <= 4) ? llmoo::DType::Q4_0 : llmoo::DType::Q8_0;
        td.bytes.resize(q_words.size() * sizeof(uint32_t));
        std::memcpy(td.bytes.data(), q_words.data(), td.bytes.size());
        td.mlx_affine.enabled     = true;
        td.mlx_affine.bits        = bits;
        td.mlx_affine.group_size  = gs;
        td.mlx_affine.scale_dtype = is_bf16 ? llmoo::DType::BF16 : llmoo::DType::F16;
        td.mlx_affine.scales.resize(sc_h.size() * sizeof(uint16_t));
        td.mlx_affine.biases.resize(bi_h.size() * sizeof(uint16_t));
        std::memcpy(td.mlx_affine.scales.data(), sc_h.data(), td.mlx_affine.scales.size());
        std::memcpy(td.mlx_affine.biases.data(), bi_h.data(), td.mlx_affine.biases.size());
        parsed.tensors.push_back(std::move(td));

        llmoo::WgpuBackend backend;
        llmoo::ModelConfig out_cfg;
        llmoo::VocabData out_vocab;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend.load_parsed_model(parsed, out_cfg, out_vocab, shapes));

        // 1. read_all_weights_f32 round-trip
        std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>> exported;
        ASSERT_TRUE(backend.read_all_weights_f32(exported));
        ASSERT_EQ(exported.size(), 1u);
        float w_err = 0.0f;
        for (size_t i = 0; i < ref_w.size(); ++i) {
            w_err = std::max(w_err, std::fabs(std::get<2>(exported[0])[i] - ref_w[i]));
        }
        EXPECT_LT(w_err, 1e-4f) << "MLX bits=" << bits;

        // 2. Embedding lookup
        {
            llmoo::GraphBuilder g("mlx_emb");
            g.tokens >> llmoo::embedding("w.weight") >> g.logits;
            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), out_cfg, shapes, backend.capabilities(), comp, &err)) << err;
            std::vector<float> out;
            ASSERT_TRUE(backend.execute(comp, {3, 69}, 0, out));
            ASSERT_EQ(out.size(), static_cast<size_t>(K));
            for (int k = 0; k < K; ++k) {
                EXPECT_NEAR(out[static_cast<size_t>(k)], ref_w[static_cast<size_t>(69 * K + k)], 1e-4f);
            }
        }

        // 3. Linear across M = 1, 3, 5, 128
        {
            llmoo::GraphBuilder g("mlx_lin");
            g.inputs >> llmoo::linear("w.weight") >> g.logits;
            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), out_cfg, shapes, backend.capabilities(), comp, &err)) << err;
            for (int M : {1, 3, 5, 128}) {
                std::vector<float> x(static_cast<size_t>(M * K));
                for (float& v : x) v = dist(rng);
                std::vector<float> out;
                ASSERT_TRUE(backend.forward_batch(comp, x, M, out));
                ASSERT_EQ(out.size(), static_cast<size_t>(M * N));
                float max_err = 0.0f;
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        float ref = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            ref += x[static_cast<size_t>(m * K + k)] * ref_w[static_cast<size_t>(n * K + k)];
                        }
                        max_err = std::max(max_err, std::fabs(out[static_cast<size_t>(m * N + n)] - ref));
                    }
                }
                EXPECT_LT(max_err, 1e-3f) << "MLX bits=" << bits << " M=" << M;
            }
        }
    }
}

TEST(WgpuBackendTest, F16KvCacheAllSixFusionsAndDecodeStepsParity) {
    // Full 2-layer Transformer (Layer 0: SwiGLU + Append F16 KV, Layer 1: GeGLU + Ring F16 KV)
    // Verifies ALL enabled IR fusions (FusedQKV, FusedRopeCache, FusedResidualNorm, FusedLinearResidual,
    // FusedGateUpSwiGLU, FusedGateUpGeGLU) + F16 KV Cache + Cached-Q Fast Attention vs CPU reference,
    // AND bit-exact parity of pipelined decode_greedy_steps vs single-step execute_greedy!
    const int D   = 64;
    const int FF  = 128;
    const int NH  = 4;
    const int NKV = 2;
    const int HD  = 16;
    const int KVD = NKV * HD;
    const int V   = 48;

    llmoo::ModelConfig cfg;
    cfg.arch = "fused_transformer_test";
    cfg.set("n_embd", D);
    cfg.set("n_ff", FF);
    cfg.set("n_layer", 2);
    cfg.set("n_head", NH);
    cfg.set("n_head_kv", NKV);
    cfg.set("head_dim", HD);
    cfg.set("n_vocab", V);
    cfg.set("n_ctx", 64);
    cfg.set("rms_eps", 1e-5f);
    cfg.set("rope_base", 10000.0f);

    std::vector<llmoo::ParamSpec> specs = {
        {"token_embd.weight",  {D, V}, llmoo::DType::F32, llmoo::InitType::Normal},
        {"output_norm.weight", {D},    llmoo::DType::F32, llmoo::InitType::Ones},
        {"output.weight",      {D, V}, llmoo::DType::F32, llmoo::InitType::Normal},
    };
    for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        specs.push_back({p + "attn_norm.weight",   {D},      llmoo::DType::F32, llmoo::InitType::Ones});
        specs.push_back({p + "attn_q.weight",      {D, D},   llmoo::DType::F32, llmoo::InitType::XavierNormal});
        specs.push_back({p + "attn_k.weight",      {D, KVD}, llmoo::DType::F32, llmoo::InitType::XavierNormal});
        specs.push_back({p + "attn_v.weight",      {D, KVD}, llmoo::DType::F32, llmoo::InitType::XavierNormal});
        specs.push_back({p + "attn_output.weight", {D, D},   llmoo::DType::F32, llmoo::InitType::XavierNormal});
        specs.push_back({p + "ffn_norm.weight",    {D},      llmoo::DType::F32, llmoo::InitType::Ones});
        specs.push_back({p + "ffn_gate.weight",    {D, FF},  llmoo::DType::F32, llmoo::InitType::XavierNormal});
        specs.push_back({p + "ffn_up.weight",      {D, FF},  llmoo::DType::F32, llmoo::InitType::XavierNormal});
        specs.push_back({p + "ffn_down.weight",    {FF, D},  llmoo::DType::F32, llmoo::InitType::XavierNormal});
    }

    llmoo::GraphBuilder g("fused_transformer_test");
    auto k_cache = g.cached_var("k_cache", 0, llmoo::DType::F16);
    auto v_cache = g.cached_var("v_cache", 0, llmoo::DType::F16);
    auto k_ring  = g.cached_var("k_ring",  8, llmoo::DType::F16);
    auto v_ring  = g.cached_var("v_ring",  8, llmoo::DType::F16);

    llmoo::OpAttr norm_a;
    norm_a.eps = 1e-5f;
    llmoo::Slot h = g.tokens >> llmoo::embedding("token_embd.weight");
    g.for_each_layer(2, [&](int l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        llmoo::Slot xn = h >> llmoo::rmsnorm(p + "attn_norm.weight", norm_a);
        llmoo::Slot q  = xn >> llmoo::linear(p + "attn_q.weight");
        llmoo::Slot k  = xn >> llmoo::linear(p + "attn_k.weight");
        llmoo::Slot v  = xn >> llmoo::linear(p + "attn_v.weight");
        llmoo::OpAttr ra; ra.head_dim = HD; ra.rope_base = 10000.0f;
        llmoo::Slot qr = q >> llmoo::rope_neox(ra);
        llmoo::Slot kc = (l == 0)
                             ? llmoo::Slot(k >> llmoo::rope_neox(ra) >> llmoo::cache_append(k_cache))
                             : llmoo::Slot(k >> llmoo::rope_neox(ra) >> llmoo::cache_ring(k_ring, 8));
        llmoo::Slot vc = (l == 0)
                             ? llmoo::Slot(v >> llmoo::cache_append(v_cache))
                             : llmoo::Slot(v >> llmoo::cache_ring(v_ring, 8));
        llmoo::OpAttr aa; aa.n_head = NH; aa.n_head_kv = NKV; aa.head_dim = HD;
        if (l == 1) aa.ring_len = 8;
        llmoo::Slot attn = qr >> llmoo::gqa_attention(kc, vc, aa);
        llmoo::Slot o    = attn >> llmoo::linear(p + "attn_output.weight");
        if (l == 1) {
            // Interpose a non-identity scale(0.9f) on layer 1 so RESIDUAL_ADD + RMS_NORM fuses into FusedResidualNorm
            // while layer 0 and both ffn_down projections fuse into FusedLinearResidual!
            llmoo::Slot os = o >> llmoo::scale(0.9f);
            os >> llmoo::residual_add(h);
        } else {
            o >> llmoo::residual_add(h);
        }
        llmoo::Slot fn   = h >> llmoo::rmsnorm(p + "ffn_norm.weight", norm_a);
        llmoo::Slot gate = fn >> llmoo::linear(p + "ffn_gate.weight");
        llmoo::Slot up   = fn >> llmoo::linear(p + "ffn_up.weight");
        llmoo::Slot act  = (l == 0) ? llmoo::Slot(up >> llmoo::swiglu(gate))
                                    : llmoo::Slot(up >> llmoo::geglu(gate));
        llmoo::Slot dn   = act >> llmoo::linear(p + "ffn_down.weight");
        dn >> llmoo::residual_add(h);
    });
    h >> llmoo::rmsnorm("output_norm.weight", norm_a) >> llmoo::linear("output.weight") >> g.logits;
    const llmoo::ModelIR ir = g.build();

    llmoo::WgpuBackend wgpu;
    auto cpu = llmoo::create_cpu_backend();
    llmoo::TensorShapeMap wgpu_shapes, cpu_shapes;
    ASSERT_TRUE(wgpu.init_empty(cfg, specs, 99, wgpu_shapes));
    ASSERT_TRUE(cpu->init_empty(cfg, specs, 99, cpu_shapes));

    // Verify capabilities report F16 KV cache and all fusions ON
    const auto caps = wgpu.capabilities();
    EXPECT_TRUE(caps.fuse_qkv);
    EXPECT_TRUE(caps.fuse_parallel_linear);
    EXPECT_TRUE(caps.fuse_gate_up_swiglu);
    EXPECT_TRUE(caps.fuse_gate_up_geglu);
    EXPECT_TRUE(caps.fuse_residual_norm);
    EXPECT_TRUE(caps.fuse_rope_cache);
    EXPECT_TRUE(caps.fuse_linear_residual);
    EXPECT_EQ(caps.preferred_kv_dtype, llmoo::DType::F16);

    llmoo::CompiledIR wgpu_comp, cpu_comp;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, wgpu_shapes, caps, wgpu_comp, &err)) << err;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, cpu_shapes, cpu->capabilities(), cpu_comp, &err)) << err;

    // Verify all key fused step kinds were actually planned!
    int cnt_qkv = 0, cnt_rc = 0, cnt_rn = 0, cnt_lr = 0, cnt_swi = 0, cnt_ge = 0;
    for (const auto& st : wgpu_comp.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedQKV)            ++cnt_qkv;
        if (st.kind == llmoo::FusedStepKind::FusedRopeCache)      ++cnt_rc;
        if (st.kind == llmoo::FusedStepKind::FusedResidualNorm)   ++cnt_rn;
        if (st.kind == llmoo::FusedStepKind::FusedLinearResidual) ++cnt_lr;
        if (st.kind == llmoo::FusedStepKind::FusedGateUpSwiGLU)   ++cnt_swi;
        if (st.kind == llmoo::FusedStepKind::FusedGateUpGeGLU)    ++cnt_ge;
    }
    EXPECT_EQ(cnt_qkv, 2);
    EXPECT_EQ(cnt_rc,  2);
    EXPECT_GE(cnt_rn,  1);
    EXPECT_GE(cnt_lr + cnt_rn, 4);
    EXPECT_EQ(cnt_swi, 1);
    EXPECT_EQ(cnt_ge,  1);

    ASSERT_TRUE(wgpu.init_caches(wgpu_comp));
    ASSERT_TRUE(cpu->init_caches(cpu_comp));

    // 1. Prefill (M = 12, testing tiled GEMM + ring wrap > 8!) vs CPU
    const std::vector<int32_t> prompt = {1, 5, 12, 3, 19, 27, 8, 4, 33, 2, 11, 6};
    std::vector<float> wgpu_logits, cpu_logits;
    ASSERT_TRUE(wgpu.execute(wgpu_comp, prompt, 0, wgpu_logits));
    ASSERT_TRUE(cpu->execute(cpu_comp, prompt, 0, cpu_logits));
    ASSERT_EQ(wgpu_logits.size(), cpu_logits.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < wgpu_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(wgpu_logits[i] - cpu_logits[i]));
    }
    EXPECT_LT(max_diff, 5e-3f);

    // 2. Autoregressive Decode steps (n_past = 12..17) vs CPU
    int32_t tok = 9;
    for (int s = 0; s < 6; ++s) {
        ASSERT_TRUE(wgpu.execute(wgpu_comp, {tok}, 12 + s, wgpu_logits));
        ASSERT_TRUE(cpu->execute(cpu_comp, {tok}, 12 + s, cpu_logits));
        float step_diff = 0.0f;
        for (size_t i = 0; i < wgpu_logits.size(); ++i) {
            step_diff = std::max(step_diff, std::fabs(wgpu_logits[i] - cpu_logits[i]));
        }
        EXPECT_LT(step_diff, 5e-3f) << "Decode step " << s;
        tok = static_cast<int32_t>(std::max_element(wgpu_logits.begin(), wgpu_logits.end()) - wgpu_logits.begin());
    }

    // 3. Bit-exact parity: pipelined GPU-chained decode_greedy_steps vs single-step execute_greedy
    wgpu.reset_caches();
    std::vector<int32_t> single_step_toks;
    int32_t cur = 4;
    for (int s = 0; s < 16; ++s) {
        ASSERT_TRUE(wgpu.execute_greedy(wgpu_comp, {cur}, s, cur));
        single_step_toks.push_back(cur);
    }

    wgpu.reset_caches();
    std::vector<int32_t> pipelined_toks;
    ASSERT_TRUE(wgpu.decode_greedy_steps(wgpu_comp, 4, 0, 16, -1, -1, false, pipelined_toks));
    EXPECT_EQ(pipelined_toks, single_step_toks);
}
