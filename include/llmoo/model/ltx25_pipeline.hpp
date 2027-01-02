#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/model/tokenizer.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llmoo {

struct Ltx25ModelPaths {
    std::string dit_path;
    std::string video_vae_path;
    std::string upsampler_path;
    std::string audio_vae_path;
    std::string text_encoder_path;
};

struct Ltx25StepParams {
    // Video latent tokens [L_vid, 128] float32 (patchified: T_lat * H_lat * W_lat)
    const float* v_lat            = nullptr;
    const float* v_timesteps      = nullptr; // [L_vid] float32 (sigma * denoise_mask, unscaled in [0, 1])
    float        v_sigma          = 0.0f;    // scalar sigma in [0, 1]
    int32_t      l_vid            = 0;
    int32_t      first_frame_toks = 0;       // H_lat * W_lat (for keyframes_abs_pos_embedding if present)

    // Precomputed Video 3D SPLIT RoPE [32, L_vid, 64] (cos, sin)
    const float* v_cos            = nullptr;
    const float* v_sin            = nullptr;
    // Precomputed Video 1D temporal cross-modal SPLIT RoPE [32, L_vid, 32] (cos, sin)
    const float* v_cross_cos      = nullptr;
    const float* v_cross_sin      = nullptr;

    // Video text context [L_txt, 4096] float32
    const float* v_ctx            = nullptr;
    int32_t      l_txt            = 0;

    // Audio latent tokens [L_aud, 128] float32 (T_aud tokens, 8*16=128 channels)
    const float* a_lat            = nullptr;
    const float* a_timesteps      = nullptr; // [L_aud] float32 (sigma * denoise_mask, unscaled in [0, 1])
    float        a_sigma          = 0.0f;    // scalar sigma in [0, 1]
    int32_t      l_aud            = 0;

    // Precomputed Audio 1D SPLIT RoPE [32, L_aud, 32] (cos, sin)
    const float* a_cos            = nullptr;
    const float* a_sin            = nullptr;
    // Precomputed Audio 1D temporal cross-modal SPLIT RoPE [32, L_aud, 32] (cos, sin)
    const float* a_cross_cos      = nullptr;
    const float* a_cross_sin      = nullptr;

    // Audio text context [L_txt, 2048] float32
    const float* a_ctx            = nullptr;

    // Outputs (velocities): v_vel [L_vid, 128], a_vel [L_aud, 128]
    float*       out_v_vel        = nullptr;
    float*       out_a_vel        = nullptr;

    uint64_t     prompt_cache_id  = 0;
};

struct Ltx25LoopParams {
    float*       v_lat            = nullptr; // [L_vid, 128] in/out float32
    const float* v_clean          = nullptr; // [L_vid, 128] float32
    const float* v_mask           = nullptr; // [L_vid] float32 (0.0 = frozen carry, 1.0 = denoise)
    int32_t      l_vid            = 0;
    int32_t      first_frame_toks = 0;
    const float* v_cos            = nullptr; // [32, L_vid, 64]
    const float* v_sin            = nullptr; // [32, L_vid, 64]
    const float* v_cross_cos      = nullptr; // [32, L_vid, 32]
    const float* v_cross_sin      = nullptr; // [32, L_vid, 32]
    const float* v_ctx            = nullptr; // [L_txt, 4096]
    int32_t      l_txt            = 0;

    float*       a_lat            = nullptr; // [L_aud, 128] in/out float32
    const float* a_clean          = nullptr; // [L_aud, 128] float32
    const float* a_mask           = nullptr; // [L_aud] float32
    int32_t      l_aud            = 0;
    const float* a_cos            = nullptr; // [32, L_aud, 32]
    const float* a_sin            = nullptr; // [32, L_aud, 32]
    const float* a_cross_cos      = nullptr; // [32, L_aud, 32]
    const float* a_cross_sin      = nullptr; // [32, L_aud, 32]
    const float* a_ctx            = nullptr; // [L_txt, 2048]

    const float* sigmas           = nullptr; // length num_steps + 1, final sigma = 0.0
    int32_t      num_steps        = 0;
    uint64_t     prompt_cache_id  = 0;

    // Optional Classifier-Free Guidance (negative / unconditional context)
    const float* neg_v_ctx        = nullptr; // [neg_l_txt, 4096]
    const float* neg_a_ctx        = nullptr; // [neg_l_txt, 2048]
    int32_t      neg_l_txt        = 0;
    float        cfg_scale        = 1.0f;    // <= 1.0 => single-pass distilled mode; > 1.0 => CFG enabled
    float        cfg_rescale      = 0.7f;    // LTX-2.5 MultiModalGuider std rescale factor
};

struct Ltx25ClipConfig {
    std::string clip_name;
    std::string prompt;
    std::string negative_prompt;
    float       cfg_scale   = 1.0f;
    float       cfg_rescale = 0.7f;
    uint64_t    seed        = 1017;
    int         width       = 768;
    int         height      = 448;
    int         num_frames  = 209;
    float       fps         = 24.0f;
    bool        two_stage   = true;
    float       temperature = 0.0f; // 0.0 => deterministic Euler ODE (eta=0)

    // Optional parity input files (when non-empty, loads exact tensors for 1:1 Python parity)
    std::string video_context_f32;
    std::string audio_context_f32;
    int         l_txt = 1024;
    std::string stage1_zT_video_ncthw_f32;
    std::string stage1_zT_audio_f32;
    std::string stage2_zT_video_ncthw_f32;
    std::string stage2_zT_audio_f32;
    std::string stage2_eps_video_ncthw_f32;
    std::string stage2_eps_audio_f32;

    // Optional output directory for parity dumps + MP4s
    std::string out_dir;
    std::string out_mp4;
    bool        dump_stage1_mp4 = true;
    bool        dump_latents    = true;
};

struct Ltx25ClipTimings {
    double stage1_sec = 0.0;
    double upsample_sec = 0.0;
    double stage2_sec = 0.0;
    double vae_decode_sec = 0.0;
    double encode_mp4_sec = 0.0;
    double total_sec = 0.0;
    double vram_alloc_gb = 0.0;
    double vram_free_gb = 0.0;
};

struct Ltx25ClipOutput {
    std::vector<float> s1_video_ncthw;    // [128, T, H1, W1]
    std::vector<float> s1_audio_nctm;     // [8, T_aud, 16]
    std::vector<float> final_video_ncthw; // [128, T, H2, W2]
    std::vector<float> final_audio_nctm;  // [8, T_aud, 16]
    std::vector<float> rgb_fhwc;          // [F, H_px, W_px, 3] in [0, 1]
    int                num_frames = 0;
    int                height     = 0;
    int                width      = 0;
    Ltx25ClipTimings   timings;
};

class Ltx25Pipeline {
public:
    Ltx25Pipeline() = default;
    ~Ltx25Pipeline();

    Ltx25Pipeline(const Ltx25Pipeline&)            = delete;
    Ltx25Pipeline& operator=(const Ltx25Pipeline&) = delete;

    // Initialize via unified llmoo Backend plugins + .oom architectures (ltx2_5, ltx2_5_vae, ltx2_5_upsampler)
    bool init(const Ltx25ModelPaths& paths,
              const std::string&     preferred_backend = "",
              std::string*           out_err           = nullptr);

    bool load_dit(const std::string& dit_path,
                  const std::string& preferred_backend = "",
                  std::string*       out_err           = nullptr);
    bool load_video_vae(const std::string& vae_path,
                        const std::string& preferred_backend = "",
                        std::string*       out_err           = nullptr);
    bool load_upsampler(const std::string& up_path,
                        const std::string& preferred_backend = "",
                        std::string*       out_err           = nullptr);
    bool load_text_encoder(const std::string& te_path,
                           const std::string& preferred_backend = "",
                           std::string*       out_err           = nullptr);

    void release();
    bool is_ready() const noexcept { return dit_be_ != nullptr || vae_be_ != nullptr || up_be_ != nullptr || te_be_ != nullptr; }
    bool has_text_encoder() const noexcept { return has_te_; }
    bool has_upsampler() const noexcept { return has_up_; }
    bool has_video_vae() const noexcept { return has_vae_; }
    std::string backend_name() const;

    // Sub-module execution entrypoints (all backed 100% by .oom -> ModelIR -> Backend::execute_subgraph)
    bool encode_prompt(const std::string&  prompt,
                       std::vector<float>& out_v_ctx,
                       std::vector<float>& out_a_ctx,
                       std::string*        out_err = nullptr);
    bool dit_step(const Ltx25StepParams& p, std::string* out_err = nullptr);
    bool dit_euler_loop(const Ltx25LoopParams& p, std::string* out_err = nullptr);
    bool upsample_video_latent(const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                               float* out_ncthw, std::string* out_err = nullptr);
    bool decode_video_vae(const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                          float* out_rgb_fhwc, std::string* out_err = nullptr);
    bool run_connectors(const float* v_feat_in, const float* a_feat_in,
                        int32_t seq_len,
                        float* out_v_ctx, float* out_a_ctx,
                        std::string* out_err = nullptr);

    // Generate a single clip (optionally conditioned on incoming Stage 1 & Stage 2 latent carries)
    bool generate_clip(const Ltx25ClipConfig&    cfg,
                       const std::vector<float>* carry_v_s1_ncthw,
                       int                       carry_v_frames,
                       const std::vector<float>* carry_a_s1_nctm,
                       int                       carry_a_frames,
                       const std::vector<float>* carry_v_s2_ncthw,
                       const std::vector<float>* carry_a_s2_nctm,
                       Ltx25ClipOutput&          out,
                       std::string*              out_err = nullptr);

    // Run a continuous latent-chained sequence of N clips (e.g. 3 consecutive T=0 clips)
    // with exact LTX-2.5 17-frame overlap video blending and seam-free combined MP4 output!
    bool generate_chain(const std::vector<Ltx25ClipConfig>& clips,
                        int                                 carry_video_px,
                        int                                 blend_frames,
                        const std::string&                  combined_mp4_path,
                        std::vector<Ltx25ClipTimings>&      out_timings,
                        std::string*                        out_err = nullptr);

    // Exact LTX-2.5 double-precision SPLIT RoPE table generators (exposed for unit testing)
    static void compute_video_split_rope(int T, int H, int W, float fps,
                                         std::vector<float>& out_cos,
                                         std::vector<float>& out_sin,
                                         std::vector<float>& out_cross_cos,
                                         std::vector<float>& out_cross_sin);

    static void compute_audio_split_rope(int T_aud,
                                         std::vector<float>& out_cos,
                                         std::vector<float>& out_sin);

    static int audio_latent_frames_for_duration(double duration_sec) noexcept;

    // Helper: write [F, H, W, 3] float32 [0,1] RGB frames to MP4 via ffmpeg
    static bool write_rgb_f32_mp4(const float*       rgb_fhwc,
                                  int                F,
                                  int                H,
                                  int                W,
                                  float              fps,
                                  const std::string& out_mp4,
                                  std::string*       out_err = nullptr);

private:
    std::string              preferred_backend_;

    // DiT + optional video/audio connectors sharing the same loaded Backend
    std::unique_ptr<Backend> dit_be_;
    ModelConfig              dit_cfg_;
    TensorShapeMap           dit_shapes_;
    CompiledIR               dit_cir_;
    CompiledIR               vconn_cir_;
    CompiledIR               aconn_cir_;
    std::vector<float>       vconn_registers_; // [128 * 4096] learnable_registers
    std::vector<float>       aconn_registers_; // [128 * 2048] learnable_registers
    bool                     has_vconn_     = false;
    bool                     has_aconn_     = false;
    float                    av_ca_ts_mult_ = 1000.0f;

    // Native Gemma4-12B + FeatureExtractorV2 text encoder (arch/ltx2_5_text_encoder.oom)
    std::unique_ptr<Backend> te_be_;
    ModelConfig              te_cfg_;
    TensorShapeMap           te_shapes_;
    CompiledIR               te_cir_;
    ByteBpeTokenizer         te_tok_;
    int32_t                  te_bos_id_ = 2;
    bool                     has_te_    = false;
    struct PromptCacheEntry {
        std::string        prompt;
        std::vector<float> v_ctx;
        std::vector<float> a_ctx;
    };
    std::vector<PromptCacheEntry> prompt_cache_;

    // Conv3D Video VAE decoder
    std::unique_ptr<Backend> vae_be_;
    ModelConfig              vae_cfg_;
    TensorShapeMap           vae_shapes_;
    CompiledIR               vae_cir_;
    std::vector<float>       vae_mean_; // [128] per_channel_statistics.mean-of-means
    std::vector<float>       vae_std_;  // [128] per_channel_statistics.std-of-means
    bool                     has_vae_ = false;

    // 2x Spatial Latent Upsampler
    std::unique_ptr<Backend> up_be_;
    ModelConfig              up_cfg_;
    TensorShapeMap           up_shapes_;
    CompiledIR               up_cir_;
    bool                     has_up_ = false;

    uint64_t                 prompt_id_ = 1;
};

} // namespace llmoo
