#include "llmoo/backend/backend.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/media/codec_plugin_abi.hpp"
#include "llmoo/media/codec_registry.hpp"
#include "llmoo/media/outetts_pipeline.hpp"
#include "llmoo/model/video_pipeline.hpp"
#include "llmoo/oom/compiler.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

std::string custom_codec_so_path() {
#ifdef LLMOO_CODEC_CUSTOM_TEST_PATH
    return std::string(LLMOO_CODEC_CUSTOM_TEST_PATH);
#else
    return "";
#endif
}

struct ScopedEnvVar {
    std::string key;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_prev = true;
            prev_val = cur;
        }
        if (v) ::setenv(k, v, 1);
        else   ::unsetenv(k);
    }

    ~ScopedEnvVar() {
        if (had_prev) ::setenv(key.c_str(), prev_val.c_str(), 1);
        else          ::unsetenv(key.c_str());
    }
};

} // namespace

TEST(CodecPluginTest, PureC99AbiLayoutAndStaticArchDefaultResolution) {
    static_assert(std::is_standard_layout_v<llmoo_codec_host_api_v1>);
    static_assert(std::is_standard_layout_v<llmoo_codec_plugin_v1>);
    EXPECT_EQ(LLMOO_CODEC_PLUGIN_ABI_VERSION, 1u);
    EXPECT_STREQ(LLMOO_CODEC_PLUGIN_ENTRY_SYMBOL, "llmoo_codec_plugin_entry");

    llmoo::reset_codec_plugin_cache();
    ScopedEnvVar clear_env("LLMOO_CODEC_PATH", nullptr);

    // 1. Built-in static defaults resolve automatically by arch for ltx_video, wan_t2v, outetts
    llmoo::CodecPluginInfo info;
    std::string err;

    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "ltx_video", LLMOO_CODEC_ROLE_ENCODER, LLMOO_CODEC_MODALITY_TEXT_COND, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "builtin_ltx_t5_encoder");
    EXPECT_TRUE(info.is_static);
    EXPECT_EQ(info.priority, LLMOO_CODEC_PRIORITY_STATIC_DEFAULT);

    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "ltxv", LLMOO_CODEC_ROLE_DECODER, LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "builtin_ltx_vae_decoder");
    EXPECT_TRUE(info.is_static);
    EXPECT_EQ(info.priority, LLMOO_CODEC_PRIORITY_STATIC_DEFAULT);

    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "wan_t2v", LLMOO_CODEC_ROLE_DECODER, LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "builtin_wan_vae_decoder");
    EXPECT_TRUE(info.is_static);

    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "outetts", LLMOO_CODEC_ROLE_ENCODER, LLMOO_CODEC_MODALITY_AUDIO_TEXT_PROC, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "builtin_outetts_text_encoder");
    EXPECT_TRUE(info.is_static);

    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "outetts", LLMOO_CODEC_ROLE_DECODER, LLMOO_CODEC_MODALITY_AUDIO_VOCODER, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "builtin_outetts_wavtokenizer_decoder");
    EXPECT_TRUE(info.is_static);
}

TEST(CodecPluginTest, DynamicDsoOverridesStaticHostMatmulAndResetFallback) {
    const std::string so_path = custom_codec_so_path();
    ASSERT_FALSE(so_path.empty());
    ASSERT_TRUE(std::filesystem::exists(so_path)) << "Missing built codec plugin: " << so_path;

    llmoo::reset_codec_plugin_cache();
    ScopedEnvVar clear_env("LLMOO_CODEC_PATH", nullptr);

    // 1. Before loading dynamic .so, ltx_video resolves to built-in static decoder (priority 50)
    llmoo::CodecPluginInfo info;
    std::string err;
    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "ltx_video", LLMOO_CODEC_ROLE_DECODER, LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "builtin_ltx_vae_decoder");
    EXPECT_TRUE(info.is_static);

    // 2. Load standalone dynamic .so/.dylib bound to "ltx_video,ltxv,ltx" (priority 100)
    llmoo::CodecPluginInfo loaded_info;
    ASSERT_TRUE(llmoo::load_codec_plugin_from_path(so_path, &loaded_info, &err)) << err;
    EXPECT_EQ(loaded_info.plugin_id, "custom_ltx_vae_override");
    EXPECT_FALSE(loaded_info.is_static);
    EXPECT_EQ(loaded_info.priority, LLMOO_CODEC_PRIORITY_DYNAMIC_DEFAULT);

    // 3. Resolution for "ltx_video" and alias "ltx" now picks dynamic override automatically!
    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "ltx_video", LLMOO_CODEC_ROLE_DECODER, LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "custom_ltx_vae_override");
    EXPECT_FALSE(info.is_static);

    // Meanwhile wan_t2v stays on its built-in static default
    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "wan_t2v", LLMOO_CODEC_ROLE_DECODER, LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "builtin_wan_vae_decoder");
    EXPECT_TRUE(info.is_static);

    // 4. Verify host_api->matmul_f32 works cleanly across DSO boundary with exact numerical parity
    {
        auto inst = llmoo::create_codec_instance(loaded_info, "", nullptr, &err);
        ASSERT_NE(inst, nullptr) << err;
        ASSERT_TRUE(inst->load_weights("virtual_weights.safetensors", {}, &err)) << err;

        constexpr int M = 17, K = 31, N = 23;
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> A(static_cast<size_t>(M) * K);
        std::vector<float> B(static_cast<size_t>(N) * K); // b_transposed = 1
        std::vector<float> bias(static_cast<size_t>(N));
        for (float& v : A) v = dist(rng);
        for (float& v : B) v = dist(rng);
        for (float& v : bias) v = dist(rng);

        std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = bias[static_cast<size_t>(n)];
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(A[static_cast<size_t>(m) * K + k]) *
                           static_cast<double>(B[static_cast<size_t>(n) * K + k]);
                }
                ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
            }
        }

        llmoo_c_tensor_view_t views[3] = {};
        views[0].name = "A"; views[0].data = reinterpret_cast<const uint8_t*>(A.data());
        views[0].byte_size = A.size() * sizeof(float); views[0].dims[0] = M; views[0].dims[1] = K; views[0].n_dims = 2;
        views[1].name = "B"; views[1].data = reinterpret_cast<const uint8_t*>(B.data());
        views[1].byte_size = B.size() * sizeof(float); views[1].dims[0] = N; views[1].dims[1] = K; views[1].n_dims = 2;
        views[2].name = "bias"; views[2].data = reinterpret_cast<const uint8_t*>(bias.data());
        views[2].byte_size = bias.size() * sizeof(float); views[2].dims[0] = N; views[2].n_dims = 1;

        std::vector<llmoo::CodecTensor> outs;
        ASSERT_TRUE(inst->process({views[0], views[1], views[2]}, "{}", outs, &err)) << err;
        ASSERT_EQ(outs.size(), 1u);
        EXPECT_EQ(outs[0].name, "matmul_out");
        auto got = outs[0].to_f32_vec();
        ASSERT_EQ(got.size(), ref.size());
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        }
        EXPECT_LT(max_err, 1e-4f);
    }

    // 5. Reset/unload dynamic cache -> resolution cleanly falls back to built-in static default!
    llmoo::reset_codec_plugin_cache();
    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "ltx_video", LLMOO_CODEC_ROLE_DECODER, LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE, "", info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "builtin_ltx_vae_decoder");
    EXPECT_TRUE(info.is_static);

    // 6. Explicit path override resolves dynamic plugin on demand without global pollution
    ASSERT_TRUE(llmoo::resolve_codec_for_arch(
        "ltx_video", LLMOO_CODEC_ROLE_DECODER, LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE, so_path, info, &err)) << err;
    EXPECT_EQ(info.plugin_id, "custom_ltx_vae_override");
    EXPECT_FALSE(info.is_static);
    llmoo::reset_codec_plugin_cache();
}

TEST(CodecPluginTest, OomConfigEncoderDecoderPluginHintsPropagateToModelConfig) {
    const std::string src = R"(
@arch("codec_hint_test_arch")
@config(encoder_plugin, "custom_text_enc_v2")
@config(decoder_plugin, "/opt/codecs/custom_vae.so")

fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 8);
    weight proj("proj.weight"): f32[d, d];
}

fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, L, a.d] {
    return x >> linear(a.proj);
}
)";
    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> diags;
    ASSERT_TRUE(llmoo::oom::parse_oom(src, mod, diags));
    EXPECT_EQ(mod.encoder_plugin, "custom_text_enc_v2");
    EXPECT_EQ(mod.decoder_plugin, "/opt/codecs/custom_vae.so");

    llmoo::ModelConfig cfg;
    cfg.arch = "codec_hint_test_arch";
    cfg.set("n_embd", 8);
    llmoo::ModelIR ir;
    std::string err;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(src, cfg, {}, ir, &err)) << err;
    EXPECT_EQ(ir.encoder_plugin, "custom_text_enc_v2");
    EXPECT_EQ(ir.decoder_plugin, "/opt/codecs/custom_vae.so");

    llmoo::ArchRegistry::apply_ir_config(ir, cfg);
    EXPECT_EQ(cfg.get_str("encoder_plugin", ""), "custom_text_enc_v2");
    EXPECT_EQ(cfg.get_str("decoder_plugin", ""), "/opt/codecs/custom_vae.so");
}

TEST(CodecPluginTest, OuteTtsRunawayTailTokenCapAndSilenceHissTrimmer) {
    using llmoo::media::OuteTtsPipeline;

    // 1. Short-line token cap formula: min(req_max, max(220, n_words_or_chars * 32 + 96))
    EXPECT_EQ(OuteTtsPipeline::compute_effective_max_audio_tokens(1500, 1), 220);
    EXPECT_EQ(OuteTtsPipeline::compute_effective_max_audio_tokens(1500, 3), 220);
    EXPECT_EQ(OuteTtsPipeline::compute_effective_max_audio_tokens(1500, 6), 288);
    EXPECT_EQ(OuteTtsPipeline::compute_effective_max_audio_tokens(1500, 12), 480);
    EXPECT_EQ(OuteTtsPipeline::compute_effective_max_audio_tokens(180, 10), 180);

    // 2. Trailing low-energy silence/hiss trimmer (> 220ms below 0.012 RMS -> keep 100ms fade-out)
    constexpr int kSr = 24000;
    const size_t active_samples = static_cast<size_t>(kSr * 1.2); // 1.2s active speech
    const size_t hiss_samples   = static_cast<size_t>(kSr * 2.5); // 2.5s runaway hiss tail
    std::vector<float> pcm(active_samples + hiss_samples, 0.0f);
    for (size_t i = 0; i < active_samples; ++i) {
        pcm[i] = 0.25f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / static_cast<float>(kSr));
    }
    // Add 0.004 amplitude low-level hiss (< 0.012 RMS) to tail
    for (size_t i = active_samples; i < pcm.size(); ++i) {
        pcm[i] = 0.004f * std::sin(static_cast<float>(i) * 1.73f);
    }

    EXPECT_TRUE(OuteTtsPipeline::trim_trailing_low_energy_tail(pcm, kSr, 0.012f, 220, 100));
    const double trimmed_sec = static_cast<double>(pcm.size()) / static_cast<double>(kSr);
    EXPECT_GE(trimmed_sec, 1.28);
    EXPECT_LE(trimmed_sec, 1.35); // 1.2s active + 0.1s smooth fade-out
    EXPECT_LT(std::fabs(pcm.back()), 1e-4f); // smooth fade-out ends at zero

    // 3. Short clean tail (<= 220ms) is NOT trimmed
    std::vector<float> short_pcm(active_samples + static_cast<size_t>(kSr * 0.15), 0.0f);
    for (size_t i = 0; i < active_samples; ++i) {
        short_pcm[i] = 0.25f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / static_cast<float>(kSr));
    }
    const size_t orig_sz = short_pcm.size();
    EXPECT_FALSE(OuteTtsPipeline::trim_trailing_low_energy_tail(short_pcm, kSr, 0.012f, 220, 100));
    EXPECT_EQ(short_pcm.size(), orig_sz);
}

TEST(CodecPluginTest, LtxInnerDimCenteredRope3DExactParityCpuAndMlx) {
    // Verify exact Lightricks LTX-Video inner-dim centered 3D RoPE (rope_dim_t = -1)
    const int B = 2, T = 2, H = 3, W = 4;
    const int L = T * H * W;
    const int nh = 4, hd = 16;
    const int C = nh * hd; // inner_dim = 64 -> n_freqs = 10, pad_pairs = 2
    const float sc_t = 8.0f / (24.0f * 20.0f);
    const float sc_h = 32.0f / 2048.0f;
    const float sc_w = 32.0f / 2048.0f;
    const float theta = 10000.0f;

    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x_in(static_cast<size_t>(B * L) * C);
    for (float& v : x_in) v = dist(rng);
    std::vector<float> cond_t(static_cast<size_t>(B) * 4, 1.0f);

    // Exact ComfyUI Lightricks formula reference
    const int total_pairs = C / 2;
    const int n_freqs     = C / 6;
    const int pad_pairs   = total_pairs - 3 * n_freqs;
    std::vector<float> ref = x_in;
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < L; ++i) {
            const int it = i / (H * W);
            const int rem = i % (H * W);
            const int ih = rem / W;
            const int iw = rem % W;
            const double s[3] = {2.0 * it * sc_t - 1.0, 2.0 * ih * sc_h - 1.0, 2.0 * iw * sc_w - 1.0};
            const float* xr = x_in.data() + static_cast<size_t>(b * L + i) * C;
            float*       yr = ref.data()  + static_cast<size_t>(b * L + i) * C;
            for (int k = 0; k < n_freqs; ++k) {
                const double idx = std::pow(static_cast<double>(theta),
                                            static_cast<double>(k) / static_cast<double>(n_freqs - 1)) * (M_PI * 0.5);
                for (int a = 0; a < 3; ++a) {
                    const int p = pad_pairs + 3 * k + a;
                    const float c0 = static_cast<float>(std::cos(idx * s[a]));
                    const float s0 = static_cast<float>(std::sin(idx * s[a]));
                    yr[2 * p]     = xr[2 * p] * c0 - xr[2 * p + 1] * s0;
                    yr[2 * p + 1] = xr[2 * p] * s0 + xr[2 * p + 1] * c0;
                }
            }
        }
    }

    llmoo::GraphBuilder g("ltx_inner_rope3d");
    llmoo::OpAttr attr;
    attr.rope_3d          = true;
    attr.rope_interleaved = true;
    attr.n_head           = nh;
    attr.head_dim         = hd;
    attr.rope_base        = theta;
    attr.in_t             = T;
    attr.in_h             = H;
    attr.in_w             = W;
    attr.rope_dim_t       = -1;
    attr.rope_dim_h       = -1;
    attr.rope_dim_w       = -1;
    attr.rope_scale_t     = sc_t;
    attr.rope_scale_h     = sc_h;
    attr.rope_scale_w     = sc_w;
    g.inputs >> llmoo::rope_neox(attr) >> g.logits;
    llmoo::ModelIR ir = g.build();
    ir.input_feature_dim = C; ir.output_feature_dim = C;

    llmoo::ModelConfig cfg;
    cfg.arch = "ltx_inner_rope3d";
    cfg.set("input_dim", C);
    cfg.set("n_embd", C);
    cfg.set("n_head", nh);
    cfg.set("head_dim", hd);
    cfg.set("rope_base", static_cast<double>(theta));
    llmoo::CompiledIR compiled;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, {}, compiled));
    compiled.slot_feature_dims["cond_t"] = 4;

    std::vector<std::unique_ptr<llmoo::Backend>> backends;
    backends.push_back(llmoo::create_cpu_backend());
    if (auto mlx = llmoo::create_backend("mlx")) backends.push_back(std::move(mlx));

    for (auto& b : backends) {
        llmoo::TensorShapeMap ws;
        ASSERT_TRUE(b->init_empty(cfg, {}, 1, ws));
        std::unordered_map<std::string, std::vector<float>> ins = {{"inputs", x_in}, {"cond_t", cond_t}};
        std::unordered_map<std::string, std::vector<float>> outs = {{"logits", {}}};
        ASSERT_TRUE(b->execute_subgraph(compiled, 0, static_cast<int>(compiled.ir.ops.size()), {}, 0, ins, outs))
            << b->name();
        const auto& got = outs["logits"];
        ASSERT_EQ(got.size(), ref.size());
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        }
        EXPECT_LT(max_err, 2e-4f) << "LTX inner-dim 3D RoPE mismatch on backend=" << b->name();
        // Verify prepended pad_pairs (dims 0..3) are strictly unrotated
        for (int r = 0; r < B * L; ++r) {
            for (int d = 0; d < pad_pairs * 2; ++d) {
                EXPECT_NEAR(got[static_cast<size_t>(r) * C + d], x_in[static_cast<size_t>(r) * C + d], 1e-6f);
            }
        }
    }
}
