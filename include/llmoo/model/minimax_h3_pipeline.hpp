#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/ir/pass.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llmoo {

struct MiniMaxH3ModelPaths {
    std::string dit_path;
    std::string lora_path;
    float       lora_strength = 1.0f;
    std::string text_encoder_path;
    std::string video_vae_path;
    std::string audio_vae_path;
};

struct MiniMaxH3SampleParams {
    // Raw Qwen3-VL-32B conditioning [l_txt, 5120] float32 + optional per-token modality tags [l_txt] int32
    const float*   cond_raw              = nullptr;
    const int32_t* token_tags            = nullptr; // nullable (defaults all to tag=1 text)
    int32_t        l_txt                 = 0;
    int32_t        text_dim              = 5120;

    // Optional Classifier-Free Guidance (negative / unconditional conditioning)
    const float*   neg_cond_raw          = nullptr; // [neg_l_txt, 5120]
    int32_t        neg_l_txt             = 0;
    float          cfg_scale             = 1.0f;    // <= 1.0 => single-pass; > 1.0 => CFG enabled

    // Optional first-frame keyframe latent [24, 1, lat_h, lat_w] float32 (nullptr if T2VA)
    const float*   keyframe_latent       = nullptr;
    int32_t        keyframe_frame_idx    = 0;
    float          visual_cond_noise_aug = 0.999f;

    // Initial noise (or input/output denoised latents in-place):
    //   video: [24, lat_t, lat_h, lat_w] float32
    //   audio: [32, 2, aud_t] float32
    float*         video_latent          = nullptr;
    float*         audio_latent          = nullptr;
    int32_t        lat_t                 = 0;
    int32_t        lat_h                 = 0;
    int32_t        lat_w                 = 0;
    int32_t        aud_t                 = 0;

    // Schedule & sampler
    const float*   sigmas                = nullptr; // length num_steps + 1 (decreasing, ends at 0.0)
    int32_t        num_steps             = 0;
    int32_t        sampler_kind          = 0;       // 0 = res_multistep (eta=0), 1 = euler
    float          sigma_shift_video     = 12.0f;
    float          sigma_shift_audio     = 3.0f;
    float          audio_scale           = 4.0f;
    uint64_t       seed                  = 42;

    // Optional parity diagnostic outputs (nullable)
    float*         out_cond_refined      = nullptr; // [l_txt, 5376]
    float*         out_step0_vel_video   = nullptr; // [24, lat_t, lat_h, lat_w]
    float*         out_step0_vel_audio   = nullptr; // [32, 2, aud_t]
};

struct MiniMaxH3ClipConfig {
    std::string clip_name;
    std::string out_dir;

    int         width      = 768;
    int         height     = 448;
    int         num_frames = 124; // snapped to 17k + 5
    int         fps        = 24;
    int         steps      = 4;
    std::string sampler    = "res_multistep"; // res_multistep | euler
    uint64_t    seed       = 1017;

    float       sigma_shift_video     = 12.0f;
    float       sigma_shift_audio     = 3.0f;
    float       audio_scale           = 4.0f;
    float       visual_cond_noise_aug = 0.999f;

    std::vector<float> sigmas; // optional explicit sigma schedule

    // Pre-encoded Qwen3-VL-32B conditioning inputs
    std::string cond_raw_f32;   // [L_txt, 5120]
    std::string token_tags_i32; // [L_txt] optional

    // Optional exact parity noise injection
    std::string init_noise_video_f32; // [24, T_lat, H/16, W/16]
    std::string init_noise_audio_f32; // [32, 2, T_aud]

    // Optional explicit pre-encoded keyframe latent (if empty on chained clip > 0, encodes previous clip's last frame!)
    std::string keyframe_latent_f32;
    bool        chain_from_prev_tail = false;

    bool        dump_latents = true;
};

struct MiniMaxH3ClipTimings {
    double dit_load_sec         = 0.0;
    double dit_sample_sec       = 0.0;
    double video_vae_decode_sec = 0.0;
    double audio_vae_decode_sec = 0.0;
    double keyframe_encode_sec  = 0.0;
    double encode_mp4_sec       = 0.0;
    double total_sec            = 0.0;
    double mem_peak_gb          = 0.0;
};

struct MiniMaxH3ClipOutput {
    std::vector<float>   denoised_video_latent; // [24, T_lat, H_lat, W_lat]
    std::vector<float>   denoised_audio_latent; // [32, 2, T_aud]
    std::vector<float>   rgb_fhwc;              // [F, H, W, 3] in [0, 1]
    std::vector<float>   audio_2l;              // [2, L_wav] in [-1, 1] @ 32kHz
    int                  out_frames = 0;
    int                  out_h      = 0;
    int                  out_w      = 0;
    MiniMaxH3ClipTimings timings;
};

class MiniMaxH3Pipeline {
public:
    MiniMaxH3Pipeline() = default;
    ~MiniMaxH3Pipeline();

    MiniMaxH3Pipeline(const MiniMaxH3Pipeline&)            = delete;
    MiniMaxH3Pipeline& operator=(const MiniMaxH3Pipeline&) = delete;

    bool init(const MiniMaxH3ModelPaths& paths,
              const std::string&         preferred_backend = "",
              std::string*               out_err           = nullptr);
    void release();

    bool is_ready() const { return initialized_; }
    std::string backend_name() const { return active_backend_name_.empty() ? "none" : active_backend_name_; }

    // Explicit sub-module lifecycle (supports sequential DiT -> Video VAE -> Audio VAE swapping on 128GB unified RAM!)
    bool load_dit(const std::string& dit_path,
                  const std::string& lora_path     = "",
                  float              lora_strength = 1.0f,
                  std::string*       out_err       = nullptr);
    void unload_dit();

    bool load_video_vae(const std::string& vae_path, std::string* out_err = nullptr);
    void unload_video_vae();

    bool load_audio_vae(const std::string& audio_vae_path, std::string* out_err = nullptr);
    void unload_audio_vae();

    // Sub-module execution entrypoints (100% backed by .oom -> ModelIR -> Backend::execute_subgraph)
    bool dit_sample_loop(const MiniMaxH3SampleParams& params, std::string* out_err = nullptr);
    bool encode_video_keyframe(const float* rgb_hwc_01, int32_t H, int32_t W,
                               float* out_latent_24hw, std::string* out_err = nullptr);
    bool decode_video_vae(const float* latent_24thw, int32_t T, int32_t H_lat, int32_t W_lat,
                          float* out_rgb_fhwc, int32_t* out_num_frames, std::string* out_err = nullptr);
    bool decode_audio_vae(const float* latent_32_2_t, int32_t T_aud,
                          float* out_wave_2l, std::string* out_err = nullptr);

    // Native Qwen3-VL-32B 50-layer prompt encoding (arch/minimax_h3_text_encoder.oom, sequential load/unload)
    static std::string format_context_ir_prompt(const std::string& raw_prompt);
    bool encode_prompt(const std::string&  prompt,
                       std::vector<float>& out_cond_raw,
                       int32_t&            out_l_txt,
                       std::string*        out_err = nullptr);
    bool encode_prompt_pair(const std::string&  pos_prompt,
                            const std::string&  neg_prompt,
                            bool                want_neg,
                            std::vector<float>& out_pos_cond,
                            int32_t&            out_pos_l_txt,
                            std::vector<float>& out_neg_cond,
                            int32_t&            out_neg_l_txt,
                            std::string*        out_err = nullptr);

    // Interactive single-clip generation (prompt -> TE -> DiT -> Video VAE + tail keyframe encode -> Audio VAE -> MP4)
    bool generate_interactive_clip(const std::string&        prompt,
                                   int                       width,
                                   int                       height,
                                   int                       num_frames,
                                   int                       fps,
                                   int                       steps,
                                   uint64_t                  seed,
                                   const std::vector<float>* incoming_keyframe_latent,
                                   const std::string&        out_mp4_path,
                                   MiniMaxH3ClipOutput&      out,
                                   std::vector<float>&       out_tail_keyframe_latent,
                                   std::string*              out_err         = nullptr,
                                   const std::string&        negative_prompt = "",
                                   float                     cfg_scale       = 1.0f);

    // Run a manifest of 1..N consecutive continuous MiniMax-H3 clips (FL2VA tail-frame chaining)
    bool generate_chain(const std::vector<MiniMaxH3ClipConfig>& clips,
                        const std::string&                      combined_out_mp4,
                        const std::string&                      timings_json_path,
                        std::string*                            out_err = nullptr);

    static int align_frame_count(int n);
    static int video_latent_t(int frame_count);
    static int audio_latent_t(int frame_count, int fps = 24);
    static std::vector<float> compute_simple_sigmas(int steps, float shift = 12.0f);

    static bool write_wav_pcm16(const float*       wave_2l,
                                size_t             n_samples,
                                int                sample_rate,
                                const std::string& out_wav,
                                std::string*       out_err = nullptr);

    static bool write_rgb_wav_mp4(const float*       rgb_fhwc,
                                  int                F,
                                  int                H,
                                  int                W,
                                  int                fps,
                                  const std::string& wav_path,
                                  const std::string& out_mp4,
                                  std::string*       out_err = nullptr);

private:
    bool                     initialized_ = false;
    std::string              preferred_backend_;
    std::string              active_backend_name_;
    MiniMaxH3ModelPaths      paths_;

    // DiT + TokenRefiner sharing ONE loaded 33B Backend
    std::unique_ptr<Backend> dit_be_;
    ModelConfig              dit_cfg_;
    TensorShapeMap           dit_shapes_;
    CompiledIR               refiner_cir_;
    CompiledIR               dit_cir_;
    std::vector<float>       rope_inv_freq_; // [16] float32

    // Video VAE (ViT3D Decoder + Single-Frame EncoderFCN3D) sharing ONE loaded Backend
    std::unique_ptr<Backend> vvae_be_;
    ModelConfig              vvae_cfg_;
    TensorShapeMap           vvae_shapes_;
    CompiledIR               vdec_cir_;
    CompiledIR               venc_cir_;

    // Audio VAE (BigVGAN 32kHz Stereo Decoder)
    std::unique_ptr<Backend> avae_be_;
    ModelConfig              avae_cfg_;
    TensorShapeMap           avae_shapes_;
    CompiledIR               avae_cir_;

    // Multi-entry prompt cache for Qwen3-VL-32B conditioning (keeps pos & neg cached simultaneously)
    struct H3PromptCacheEntry {
        std::string        prompt;
        std::vector<float> cond_raw;
        int32_t            l_txt = 0;
    };
    std::vector<H3PromptCacheEntry> prompt_cache_;
};

} // namespace llmoo
