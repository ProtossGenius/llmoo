#pragma once

#include "llmoo/model/ltx25_ops_abi.hpp"

#include <cstdint>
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

struct Ltx25ClipConfig {
    std::string clip_name;
    std::string prompt;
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
    std::vector<float> s1_video_ncthw;   // [128, T, H1, W1]
    std::vector<float> s1_audio_nctm;    // [8, T_aud, 16]
    std::vector<float> final_video_ncthw;// [128, T, H2, W2]
    std::vector<float> final_audio_nctm; // [8, T_aud, 16]
    std::vector<float> rgb_fhwc;         // [F, H_px, W_px, 3] in [0, 1]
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

    // Discover and load the GPU backend plugin exporting `llmoo_ltx25_ops_entry` (CUDA on Linux, MLX on macOS)
    bool init(const Ltx25ModelPaths& paths,
              const std::string&     preferred_backend = "",
              std::string*           out_err           = nullptr);

    void release();
    bool is_ready() const noexcept { return ops_ != nullptr && ctx_ != nullptr; }
    std::string backend_name() const { return ops_ && ops_->backend_name ? ops_->backend_name : "none"; }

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

    // Helper: write [F, H, W, 3] float32 [0,1] RGB frames to MP4 via ffmpeg (optional audio wav)
    static bool write_rgb_f32_mp4(const float*       rgb_fhwc,
                                  int                F,
                                  int                H,
                                  int                W,
                                  float              fps,
                                  const std::string& out_mp4,
                                  std::string*       out_err = nullptr);

private:
    void*                    dl_handle_ = nullptr;
    const llmoo_ltx25_ops_v1* ops_      = nullptr;
    llmoo_ltx25_ctx_t        ctx_       = nullptr;
    bool                     has_vae_   = false;
    bool                     has_up_    = false;
    uint64_t                 prompt_id_ = 1;
};

} // namespace llmoo
