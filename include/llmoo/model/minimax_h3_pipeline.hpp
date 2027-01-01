#pragma once

#include "llmoo/model/minimax_h3_ops_abi.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace llmoo {

struct MiniMaxH3ModelPaths {
    std::string dit_path;
    std::string lora_path;
    float       lora_strength = 1.0f;
    std::string video_vae_path;
    std::string audio_vae_path;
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

    bool is_ready() const { return ops_ != nullptr && ctx_ != nullptr; }
    std::string backend_name() const { return ops_ ? std::string(ops_->backend_name) : "none"; }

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
    void*                           dl_handle_ = nullptr;
    const llmoo_minimax_h3_ops_v1*  ops_       = nullptr;
    llmoo_minimax_h3_ctx_t          ctx_       = nullptr;
    MiniMaxH3ModelPaths             paths_;
};

} // namespace llmoo
