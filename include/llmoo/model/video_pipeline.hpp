#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/core/types.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/model/tokenizer.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

#define LLMOO_HAS_VIDEO_PIPELINE 1

// Modular architecture registry for Video DiT backbones
enum class VideoArchKind : uint8_t {
    Wan21_T2V    = 0, // 16ch latent, 4x8x8 Causal 3D VAE, 1x2x2 patch, UMT5-XXL 4096
    LtxVideo     = 1, // LTX-Video-2B: 128ch latent, 8x32x32 VAE, 1x1x1 patch, T5-XXL 4096
    Ltx2_5       = 2, // LTX-2 / LTX-2.5 ~22B Dual-Stream Audio-Video DiT: 128ch, 8x32x32 VAE, Gemma-12B 3840
    MiniMaxH3    = 3, // MiniMax H3 / Hailuo ~33B Omni-DiT: 24ch, 4x8x8 VAE, 1x2x2 patch, Qwen3-VL-32B 5120
    HunyuanVideo = 4, // Tencent HunyuanVideo: 16ch, 4x8x8 VAE, 1x2x2 patch, LLM 4096
    CogVideoX    = 5, // CogVideoX-5B / Mochi-1: 16ch, 4x8x8 VAE, 1x2x2 patch, T5-XXL 4096
};

enum class FlowSchedulerKind : uint8_t {
    UniPC        = 0, // 2nd-order multistep Flow-Matching UniPC-BH2 predictor-corrector
    Euler        = 1, // 1st-order Rectified Flow Euler ODE solver
    LtxDistilled = 2, // Official Lightricks LTX-Video-2B 8-step distilled sigma schedule
};

struct VideoArchSpec {
    VideoArchKind kind                = VideoArchKind::Wan21_T2V;
    std::string   oom_arch            = "wan_t2v";
    int           latent_channels     = 16;
    int           patch_t             = 1;
    int           patch_h             = 2;
    int           patch_w             = 2;
    int           vae_stride_t        = 4;
    int           vae_stride_h        = 8;
    int           vae_stride_w        = 8;
    int           time_dim            = 256;
    int           text_dim            = 4096;
    float         default_shift       = 5.0f;
    float         default_cfg         = 5.0f;
    int           default_fps         = 16;
    bool          use_fractional_rope = false;

    bool is_ltx_family() const noexcept {
        return kind == VideoArchKind::LtxVideo || kind == VideoArchKind::Ltx2_5;
    }

    static VideoArchSpec wan21_t2v() { return VideoArchSpec{}; }
    static VideoArchSpec ltx_video() {
        VideoArchSpec s;
        s.kind                = VideoArchKind::LtxVideo;
        s.oom_arch            = "ltx_video";
        s.latent_channels     = 128;
        s.patch_t             = 1;
        s.patch_h             = 1;
        s.patch_w             = 1;
        s.vae_stride_t        = 8;
        s.vae_stride_h        = 32;
        s.vae_stride_w        = 32;
        s.time_dim            = 256;
        s.text_dim            = 4096;
        s.default_shift       = 2.05f;
        s.default_cfg         = 3.0f;
        s.default_fps         = 24;
        s.use_fractional_rope = true;
        return s;
    }
    static VideoArchSpec ltx2_5() {
        VideoArchSpec s       = ltx_video();
        s.kind                = VideoArchKind::Ltx2_5;
        s.oom_arch            = "ltx2_5";
        s.text_dim            = 3840; // Gemma-12B default; auto-inferred from caption_projection.linear_1.weight
        return s;
    }
    static VideoArchSpec minimax_h3() {
        VideoArchSpec s;
        s.kind                = VideoArchKind::MiniMaxH3;
        s.oom_arch            = "minimax_h3";
        s.latent_channels     = 24;
        s.patch_t             = 1;
        s.patch_h             = 2;
        s.patch_w             = 2;
        s.vae_stride_t        = 4;  // 17k+5 -> latent_t = (F-1)/4 + 1? Exact: 1 + 5*k? Actually ViT3D: 37 for 124f
        s.vae_stride_h        = 16; // ViT3D Video VAE spatial stride = 16
        s.vae_stride_w        = 16;
        s.time_dim            = 256;
        s.text_dim            = 5120; // Qwen3-VL-32B hidden_size = 5120
        s.default_shift       = 12.0f;
        s.default_cfg         = 1.0f;
        s.default_fps         = 24;
        s.use_fractional_rope = false;
        return s;
    }
    static VideoArchSpec hunyuan_video() {
        VideoArchSpec s;
        s.kind                = VideoArchKind::HunyuanVideo;
        s.oom_arch            = "hunyuan_video";
        s.latent_channels     = 16;
        s.patch_t             = 1;
        s.patch_h             = 2;
        s.patch_w             = 2;
        s.vae_stride_t        = 4;
        s.vae_stride_h        = 8;
        s.vae_stride_w        = 8;
        s.time_dim            = 256;
        s.text_dim            = 4096;
        s.default_shift       = 7.0f;
        s.default_cfg         = 6.0f;
        s.default_fps         = 24;
        s.use_fractional_rope = false;
        return s;
    }
    static VideoArchSpec cogvideox() {
        VideoArchSpec s;
        s.kind                = VideoArchKind::CogVideoX;
        s.oom_arch            = "cogvideox";
        s.latent_channels     = 16;
        s.patch_t             = 1;
        s.patch_h             = 2;
        s.patch_w             = 2;
        s.vae_stride_t        = 4;
        s.vae_stride_h        = 8;
        s.vae_stride_w        = 8;
        s.time_dim            = 256;
        s.text_dim            = 4096;
        s.default_shift       = 3.0f;
        s.default_cfg         = 6.0f;
        s.default_fps         = 16;
        s.use_fractional_rope = false;
        return s;
    }

    static bool is_ltx2_5_arch_name(const std::string& name) noexcept {
        return name == "ltx2_5" || name == "ltx_2_5" || name == "ltx2" ||
               name == "ltx_2" || name == "ltx-2.5" || name == "ltx-2" ||
               name.find("ltx2_5") != std::string::npos || name.find("ltx-2.5") != std::string::npos ||
               name.find("ltx_2_5") != std::string::npos || name.find("LTX-2") != std::string::npos ||
               name.find("ltx-2") != std::string::npos;
    }

    static bool is_ltx_arch_name(const std::string& name) noexcept {
        if (is_ltx2_5_arch_name(name)) return false;
        return name == "ltx_video" || name == "ltxv" || name == "ltx" ||
               name == "ltx-video" || name == "ltx-video-2b" || name == "ltx2b" ||
               name.find("ltx") != std::string::npos || name.find("LTX") != std::string::npos;
    }

    static bool is_minimax_h3_arch_name(const std::string& name) noexcept {
        return name == "minimax_h3" || name == "hailuo_h3" || name == "minimax_video" ||
               name == "h3_video" || name.find("minimax_h3") != std::string::npos ||
               name.find("hailuo") != std::string::npos || name.find("Hailuo") != std::string::npos ||
               name.find("MiniMax-H3") != std::string::npos;
    }

    static bool is_hunyuan_video_arch_name(const std::string& name) noexcept {
        return name == "hunyuan_video" || name == "hunyuan_t2v" ||
               name.find("hunyuan_video") != std::string::npos ||
               name.find("HunyuanVideo") != std::string::npos;
    }

    static bool is_cogvideox_arch_name(const std::string& name) noexcept {
        return name == "cogvideox" || name == "cogvideox_5b" ||
               name == "mochi" || name == "mochi_1" ||
               name.find("cogvideo") != std::string::npos || name.find("CogVideo") != std::string::npos ||
               name.find("mochi") != std::string::npos || name.find("Mochi") != std::string::npos;
    }

    static VideoArchSpec from_arch_name(const std::string& name) {
        if (is_ltx2_5_arch_name(name))        return ltx2_5();
        if (is_ltx_arch_name(name))           return ltx_video();
        if (is_minimax_h3_arch_name(name))    return minimax_h3();
        if (is_hunyuan_video_arch_name(name)) return hunyuan_video();
        if (is_cogvideox_arch_name(name))     return cogvideox();
        return wan21_t2v();
    }
};

// ============================================================================
// Modular TeaCache Adaptive Step-Skipping Controller (1.8-2.2x DiT Speedup)
// ============================================================================
class TeaCacheController {
public:
    void reset(float threshold, int total_steps, bool use_wan21_poly = true, bool is_14b = false, bool use_ltx_cal = false);

    bool enabled() const noexcept { return threshold_ > 0.0f; }
    float threshold() const noexcept { return threshold_; }
    int skipped_steps() const noexcept { return skipped_steps_; }
    int executed_steps() const noexcept { return executed_steps_; }
    float last_rescaled_dist() const noexcept { return last_rescaled_dist_; }

    // Evaluate whether transformer blocks can be skipped at `step` given current modulated timestep embedding.
    // Always returns false on warmup steps (0, 1) and final refinement step (total_steps - 1).
    bool should_skip(int step, const std::vector<float>& modulated_inp);

    // Record freshly computed DiT transformer residual (`x_after_blocks - x_before_blocks`).
    void record_executed(const std::vector<float>& modulated_inp,
                         std::vector<float>        residual);

    void record_skipped() noexcept { ++skipped_steps_; ++consecutive_skips_; }

    const std::vector<float>& cached_residual() const noexcept { return cached_residual_; }

private:
    float rescale_distance(float rel_l1) const noexcept;

    float              threshold_          = 0.15f;
    int                total_steps_        = 20;
    bool               use_wan21_poly_     = true;
    bool               use_ltx_cal_        = false;
    bool               is_14b_             = false;
    float              accumulated_dist_   = 0.0f;
    float              last_rescaled_dist_ = 0.0f;
    int                skipped_steps_      = 0;
    int                executed_steps_     = 0;
    int                consecutive_skips_  = 0;
    bool               has_prev_           = false;
    std::vector<float> prev_modulated_;
    std::vector<float> cached_residual_;
};

// ============================================================================
// Shifted Flow-Matching Scheduler (Wan2.1 / SD3 / LTX-Video UniPC & Euler)
// ============================================================================
class FlowMatchingScheduler {
public:
    void configure(int num_steps, float flow_shift = 5.0f, FlowSchedulerKind kind = FlowSchedulerKind::UniPC);
    void configure_ltx_stretched(int               num_steps,
                                 int               num_tokens,
                                 float             override_shift = 0.0f,
                                 float             terminal       = 0.1f,
                                 FlowSchedulerKind kind           = FlowSchedulerKind::Euler);

    int   num_steps() const noexcept { return static_cast<int>(sigmas_.size()) - 1; }
    float sigma_at(int step) const noexcept;
    float timestep_at(int step) const noexcept { return sigma_at(step) * 1000.0f; }
    const std::vector<float>& sigmas() const noexcept { return sigmas_; }

    // Wan2.1 / LTX-Video sinusoidal timestep embedding [cos(t * f), sin(t * f)] of length `dim`
    static std::vector<float> sinusoidal_embedding(float timestep, int dim);

    // LTX-Video token-count-dependent flow shift: exp(lerp(0.95, 2.05, clamp((L-1024)/3072, 0, 1)))
    static float ltx_dynamic_shift(int num_tokens) noexcept;

    // Advance noisy latent `sample` from step `step` -> `step + 1` using predicted velocity `v_pred`.
    void step(int step_idx, const std::vector<float>& v_pred, std::vector<float>& sample);

private:
    FlowSchedulerKind  kind_       = FlowSchedulerKind::UniPC;
    float              flow_shift_ = 5.0f;
    std::vector<float> sigmas_;
    bool               has_prev_x0_ = false;
    float              prev_sigma_  = 1.0f;
    std::vector<float> prev_x0_;
};

// ============================================================================
// UMT5-XXL Text Encoder (GGUF/Safetensors + Embedding Cache + Unloadable)
// ============================================================================
class Umt5TextEncoder {
public:
    bool load(const std::string& model_path, std::string* out_err = nullptr);
    void unload();
    bool is_loaded() const noexcept { return loaded_; }

    // Load a HuggingFace Unigram tokenizer.json explicitly (also auto-discovered in load() when GGUF has no vocab)
    bool load_tokenizer_json(const std::string& json_path, std::string* out_err = nullptr);

    size_t             tokenizer_vocab_size() const noexcept { return vocab_.tokens.size(); }
    int32_t            unk_token_id() const noexcept { return unk_id_; }
    int32_t            eos_token_id() const noexcept { return eos_id_; }
    int32_t            pad_token_id() const noexcept { return pad_id_; }
    int                hard_max_positions() const noexcept { return hard_max_positions_; }
    const std::string& loaded_tokenizer_path() const noexcept { return tokenizer_path_; }

    // Count active prompt tokens (including trailing </s>) up to max_len for dynamic L_txt sizing
    int count_tokens(const std::string& prompt, int max_len = 4096) const;

    // Exact SentencePiece Unigram Viterbi DP tokenization (padded with pad_id_ to seq_len, trailing eos_id_)
    std::vector<int32_t> tokenize(const std::string& prompt,
                                  int                seq_len,
                                  int*               out_unk_count  = nullptr,
                                  int*               out_real_count = nullptr) const;

    // Encode prompt -> [seq_len, target_dim] float32 conditioning tensor (cached per prompt).
    // Falls back to deterministic semantic-hash projection when weights are unloaded or dim differs.
    std::vector<float> encode(const std::string& prompt,
                              int                seq_len,
                              int                target_dim,
                              bool*              out_used_synthetic = nullptr);

    void clear_cache() { cache_.clear(); }

private:
    struct UnigramEntry {
        int32_t id    = -1;
        double  score = 0.0;
    };

    void rebuild_tokenizer_index();
    bool auto_discover_tokenizer(const std::string& model_path);

    bool                                               loaded_     = false;
    int                                                d_model_    = 4096;
    int                                                n_layers_   = 0;
    int                                                n_heads_    = 64;
    int                                                d_kv_       = 64;
    int                                                d_ff_       = 10240;
    int                                                vocab_size_ = 0;
    int                                                hard_max_positions_ = 0; // 0 => relative bias (no fixed cap)
    int32_t                                            pad_id_     = 0;
    int32_t                                            eos_id_     = 1;
    int32_t                                            unk_id_     = 2;
    bool                                               has_precompiled_normalizer_ = false;
    bool                                               strip_right_normalizer_     = false;
    bool                                               has_unigram_scores_         = false;
    double                                             unk_score_                  = -25.0;
    size_t                                             max_piece_bytes_            = 0;
    std::string                                        loaded_path_;
    std::string                                        tokenizer_path_;
    VocabData                                          vocab_;
    std::unordered_map<std::string, UnigramEntry>      unigram_map_;
    std::unordered_map<std::string, std::vector<float>> f32_weights_;
    std::unordered_map<std::string, std::vector<int64_t>> shapes_;
    std::unordered_map<std::string, std::vector<float>> cache_;

    std::vector<int32_t> tokenize_prompt(const std::string& prompt, int seq_len) const;
    std::vector<float>   encode_deterministic_fallback(const std::string& prompt, int seq_len, int target_dim) const;
};

// ============================================================================
// Decoder LLM / VLM Hidden-State Conditioner (Qwen3-VL-32B / Gemma-12B / Llama)
// Extracts pre-LM-head normalized hidden states [seq_len, hidden_dim] on MLX/GPU/CPU
// ============================================================================
class LlmHiddenStateConditioner {
public:
    bool load(const std::string& model_path,
              const std::string& preferred_backend = "",
              int                extract_layer     = -1,
              std::string*       out_err           = nullptr);

    bool init_synthetic(const ModelConfig& cfg,
                        uint64_t           seed              = 42,
                        const std::string& preferred_backend = "",
                        int                extract_layer     = -1,
                        std::string*       out_err           = nullptr);

    void unload();
    bool is_loaded() const noexcept { return loaded_; }
    int  hidden_dim() const noexcept { return hidden_dim_; }
    const ModelConfig& config() const noexcept { return cfg_; }

    int count_tokens(const std::string& prompt, int max_len = 4096) const;

    std::vector<float> encode(const std::string& prompt,
                              int                seq_len,
                              int                target_dim,
                              int*               out_active_tokens = nullptr);

private:
    bool compile_hidden_ir(int extract_layer, std::string* out_err);
    std::vector<int32_t> tokenize_ids(const std::string& prompt, int max_tokens) const;

    bool                     loaded_          = false;
    int                      hidden_dim_      = 0;
    int                      hidden_op_end_   = 0;
    std::string              hidden_out_slot_;
    std::unique_ptr<Backend> backend_;
    ModelConfig              cfg_;
    VocabData                vocab_;
    ByteBpeTokenizer         tokenizer_;
    TensorShapeMap           weight_shapes_;
    CompiledIR               compiled_;
    std::unordered_map<std::string, std::pair<std::vector<float>, int>> cache_;
};

// ============================================================================
// Binary Conditioning Bundle ("LMC1") for Split Local-Encoder <-> Remote-GPU
// ============================================================================
struct VideoConditioningBundle {
    int                             text_dim = 0;
    int                             l_txt    = 0;
    bool                            use_cfg  = false;
    bool                            use_fp16 = true; // Compact FP16 wire format (~10-20 MB for Qwen3-VL-32B)
    std::vector<float>              ctx_pos;         // [l_txt * text_dim]
    std::vector<float>              ctx_neg;         // [l_txt * text_dim] when use_cfg
    std::vector<std::vector<float>> hop_ctx_pos;     // Per-hop beat conditioning [n_hops][l_txt * text_dim]
    std::vector<std::vector<float>> hop_valid_lens;  // Optional active key lengths per hop
    int                             latent_h = 0;
    int                             latent_w = 0;
    int                             latent_c = 0;
    std::vector<float>              first_latent;    // Optional pre-encoded t=0..P-1 keyframe latent
    std::vector<float>              last_latent;     // Optional pre-encoded t=T-1 keyframe latent
};

// ============================================================================
// Wan2.1 4x8x8 Causal 3D Video VAE Decoder (Temporal Chunking -> Bounded RAM)
// ============================================================================
class Causal3DVaeDecoder {
public:
    bool load(const std::string& vae_path, std::string* out_err = nullptr);
    void unload();
    bool is_loaded() const noexcept { return loaded_; }

    // Compute exact output frame count for Wan2.1 4x temporal stride: T_out = 1 + 4 * (T_lat - 1)
    static int output_frames_for_latent_t(int t_lat, int stride_t = 4) noexcept {
        return (t_lat <= 1) ? 1 : (1 + stride_t * (t_lat - 1));
    }
    static int latent_t_for_output_frames(int n_frames, int stride_t = 4) noexcept {
        return (n_frames <= 1) ? 1 : (1 + (n_frames - 1 + stride_t - 1) / stride_t);
    }

    // Decode latent tensor `z` of shape [T_lat, H_lat, W_lat, C_lat] -> [T_out] RGB uint8 frames
    // each of size [out_h * out_w * 3]. Processes latent frames chunk-by-chunk with a causal
    // temporal cache for O(1) peak memory independent of video duration.
    bool decode(const std::vector<float>&          latents,
                int                                t_lat,
                int                                h_lat,
                int                                w_lat,
                int                                c_lat,
                int                                target_frames,
                int                                out_w,
                int                                out_h,
                std::vector<std::vector<uint8_t>>& out_frames_rgb,
                bool*                              out_used_synthetic = nullptr) const;

    // Reusable causal 3D building blocks (exposed for direct unit testing & Phase 2 reuse)
    static void rms_channel_norm(std::vector<float>&       x,
                                 int                       t,
                                 int                       h,
                                 int                       w,
                                 int                       c,
                                 const std::vector<float>* gamma = nullptr,
                                 float                     eps   = 1e-6f);

    static std::vector<float> causal_conv3d_chunk(const std::vector<float>& x_cur,
                                                  int                       t_cur,
                                                  int                       h,
                                                  int                       w,
                                                  int                       c_in,
                                                  int                       c_out,
                                                  int                       kt,
                                                  int                       kh,
                                                  int                       kw,
                                                  const std::vector<float>& weight,
                                                  const std::vector<float>* bias,
                                                  std::vector<float>&       causal_cache);

private:
    bool                                                  loaded_ = false;
    std::string                                           loaded_path_;
    std::unordered_map<std::string, std::vector<float>>   weights_;
    std::unordered_map<std::string, std::vector<int64_t>> shapes_;
};

// ============================================================================
// LTX-Video 32x32x8 Causal 3D Video VAE Decoder (Depth-to-Space + Chunked RAM)
// ============================================================================
class LtxCausal3DVaeDecoder {
public:
    LtxCausal3DVaeDecoder() = default;
    ~LtxCausal3DVaeDecoder();

    LtxCausal3DVaeDecoder(const LtxCausal3DVaeDecoder&)            = delete;
    LtxCausal3DVaeDecoder& operator=(const LtxCausal3DVaeDecoder&) = delete;

    bool load(const std::string& vae_path, std::string* out_err = nullptr);
    void unload();
    bool is_loaded() const noexcept { return loaded_; }
    bool has_full_weights() const noexcept { return has_full_ltx_weights_; }
    bool has_latent_stats() const noexcept { return !latents_mean_.empty() && !latents_std_.empty(); }

    // Set explicit per-channel latent un-normalization stats (128ch mean & std)
    void set_latent_stats(std::vector<float> mean, std::vector<float> std_dev);

    // Exact LTX-Video 8x temporal compression: T_out = 1 + 8 * (T_lat - 1)
    static int output_frames_for_latent_t(int t_lat, int stride_t = 8) noexcept {
        return (t_lat <= 1) ? 1 : (1 + stride_t * (t_lat - 1));
    }
    static int latent_t_for_output_frames(int n_frames, int stride_t = 8) noexcept {
        return (n_frames <= 1) ? 1 : (1 + (n_frames - 1 + stride_t - 1) / stride_t);
    }

    // 3D Spatiotemporal Depth-to-Space (Pixel-Shuffle) upsampling primitive:
    // Input:  [t_in, h_in, w_in, c_out * pt * ph * pw]
    // Output: [(trim_first_causal ? t_in*pt - (pt-1) : t_in*pt), h_in * ph, w_in * pw, c_out]
    static std::vector<float> depth_to_space_3d(const std::vector<float>& x,
                                                int                       t_in,
                                                int                       h_in,
                                                int                       w_in,
                                                int                       c_out,
                                                int                       pt,
                                                int                       ph,
                                                int                       pw,
                                                bool                      trim_first_causal = false);

    // Decode latent tensor `z` of shape [T_lat, H_lat, W_lat, C_lat=128] -> [T_out] RGB uint8 frames
    // via 3x (2x2x2) causal spatiotemporal depth-to-space + 1x4x4 spatial unpatchify (32x32x8 total).
    // Processes 1 latent frame chunk at a time with rolling causal caches for bounded peak RAM.
    bool decode(const std::vector<float>&          latents,
                int                                t_lat,
                int                                h_lat,
                int                                w_lat,
                int                                c_lat,
                int                                target_frames,
                int                                out_w,
                int                                out_h,
                std::vector<std::vector<uint8_t>>& out_frames_rgb,
                bool*                              out_used_synthetic = nullptr) const;

    // Decode full 99-tensor LTX-Video VAE directly to float32 RGB in [-1, 1] layout [T, H, W, 3]
    bool decode_f32(const std::vector<float>& latents,
                    int                       t_lat,
                    int                       h_lat,
                    int                       w_lat,
                    int                       c_lat,
                    std::vector<float>&       out_rgb_f32,
                    int&                      out_t,
                    int&                      out_h,
                    int&                      out_w) const;

private:
    struct PackedConv3d {
        int                c_out     = 0;
        int                c_in      = 0;
        int                kt        = 3;
        int                kh        = 3;
        int                kw        = 3;
        uint64_t           cache_key = 0;
        std::vector<float> w_taps; // 3x3x3: [27, c_out, c_in]; 1x1x1: [c_out, c_in]
        std::vector<float> bias;   // [c_out]
    };

    bool decode_full_ltx_f32(const std::vector<float>& latents,
                             int                       t_lat,
                             int                       h_lat,
                             int                       w_lat,
                             int                       c_lat,
                             std::vector<float>&       out_rgb_f32,
                             int&                      out_t,
                             int&                      out_h,
                             int&                      out_w) const;

    bool                                                  loaded_               = false;
    bool                                                  has_full_ltx_weights_ = false;
    uint64_t                                              gpu_owner_id_         = 0;
    std::string                                           loaded_path_;
    std::vector<float>                                    latents_mean_;
    std::vector<float>                                    latents_std_;
    std::unordered_map<std::string, PackedConv3d>         packed_convs_;
    std::unordered_map<std::string, std::vector<float>>   norm_weights_;
    std::unordered_map<std::string, std::vector<float>>   weights_;
    std::unordered_map<std::string, std::vector<int64_t>> shapes_;
};

// ============================================================================
// LTX-Video 32x32x8 Real 94-Tensor Causal 3D Video VAE Encoder
// ============================================================================
class LtxCausal3DVaeEncoder {
public:
    LtxCausal3DVaeEncoder() = default;
    ~LtxCausal3DVaeEncoder();

    LtxCausal3DVaeEncoder(const LtxCausal3DVaeEncoder&)            = delete;
    LtxCausal3DVaeEncoder& operator=(const LtxCausal3DVaeEncoder&) = delete;

    bool load(const std::string& vae_path, std::string* out_err = nullptr);
    void unload();
    bool is_loaded() const noexcept { return loaded_; }
    bool has_full_weights() const noexcept { return has_full_ltx_weights_; }
    bool has_latent_stats() const noexcept { return !latents_mean_.empty() && !latents_std_.empty(); }

    void set_latent_stats(std::vector<float> mean, std::vector<float> std_dev);

    // Exact Lightricks spatial 4x4 patchify (inverse of decoder unpatchify):
    // Input:  [T, H, W, 3] float32 in [-1, 1] (H, W multiples of 4)
    // Output: [T, H/4, W/4, 48] with channel index (c * 4 + dx) * 4 + dy
    static std::vector<float> patchify_spatial_4x4(const std::vector<float>& rgb_f32,
                                                   int T, int H, int W);

    // Encode float32 RGB frames in [-1, 1] layout [T, H, W, 3] -> normalized LTX latents [t_lat, h_lat, w_lat, 128]
    bool encode_f32(const std::vector<float>& rgb_f32,
                    int                       T,
                    int                       H,
                    int                       W,
                    std::vector<float>&       out_latents,
                    int&                      out_t_lat,
                    int&                      out_h_lat,
                    int&                      out_w_lat) const;

    // Encode uint8 RGB frames (each src_h * src_w * 3 bytes) -> normalized LTX latents [t_lat, h_lat, w_lat, 128].
    // Aspect-preserving center-crops & resizes to (target_w, target_h) aligned to 32x32.
    // Falls back cleanly to analytic spatial patch projection when full 94-tensor weights are unloaded.
    bool encode_rgb_frames(const std::vector<std::vector<uint8_t>>& frames_rgb,
                           int                                      src_w,
                           int                                      src_h,
                           int                                      target_w,
                           int                                      target_h,
                           std::vector<float>&                      out_latents,
                           int&                                     out_t_lat,
                           int&                                     out_h_lat,
                           int&                                     out_w_lat,
                           bool*                                    out_used_synthetic = nullptr) const;

private:
    struct PackedEncConv3d {
        int                c_out     = 0;
        int                c_in      = 0;
        int                kt        = 3;
        int                kh        = 3;
        int                kw        = 3;
        bool               is_stride2 = false;
        uint64_t           cache_key = 0;
        std::vector<float> w_taps;   // stride-1 3x3x3: [27, c_out, c_in]; 1x1x1: [c_out, c_in]
        std::vector<float> w_im2col; // stride-2 3x3x3: [c_out, 27 * c_in]
        std::vector<float> bias;     // [c_out]
    };

    bool                                                  loaded_               = false;
    bool                                                  has_full_ltx_weights_ = false;
    uint64_t                                              gpu_owner_id_         = 0;
    std::string                                           loaded_path_;
    std::vector<float>                                    latents_mean_;
    std::vector<float>                                    latents_std_;
    std::unordered_map<std::string, PackedEncConv3d>      packed_convs_;
    std::unordered_map<std::string, std::vector<float>>   norm_weights_;
};

// ============================================================================
// High-Level Unified Text-to-Video (+ Single-Frame Text-to-Image) Pipeline
// ============================================================================
struct VideoGenerationRequest {
    std::string       prompt;
    std::string       negative_prompt;
    int               frames                 = 17; // frames == 1 => unified Text-to-Image mode
    int               width                  = 832;
    int               height                 = 480;
    int               steps                  = 20;
    int               fps                    = 16;
    float             cfg_scale              = 5.0f;
    float             flow_shift             = 0.0f; // <=0 => arch default (Wan2.1=5.0, LTX=dynamic shift)
    float             teacache_threshold     = 0.15f;
    FlowSchedulerKind scheduler              = FlowSchedulerKind::UniPC;
    bool              distilled              = false; // true => LTX-Video 8-step distilled schedule
    int               text_seq_len           = 0;     // 0 => auto/dynamic model-adaptive sizing; >0 => fixed override
    int               max_text_seq_len       = 4096;  // configurable prompt truncation ceiling (default 4096)
    uint64_t          seed                   = 42;
    bool              unload_t5_after_encode = true;

    // Mathematical First/Last-Frame Boundary-Latent Continuity (Lightricks Per-Token denoise_mask / Rectified-Flow)
    std::vector<float> init_first_latent;                 // [P * H_lat * W_lat * C_lat] (P>=1), pins t_lat = 0..P-1
    std::vector<float> init_last_latent;                  // [H_lat * W_lat * C_lat], pins t_lat = T_lat - 1
    std::vector<float> init_noise_latent;                 // Optional full [T_lat * H_lat * W_lat * C_lat] deterministic z_T
    float              boundary_lock_strength    = 0.92f; // [0, 1] strength at t=0 / t=T_lat-1 (exact z0 pin when > 0)
    float              boundary_feather_strength = 0.25f; // [0, 1] smooth temporal feather onto t=1 / t=T_lat-2 (Wan2.1)

    // Rolling Latent-Prefix Sliding-Window Extension (24fps multi-second continuity with per-beat prompts)
    std::vector<std::string> chunk_prompts;               // Optional per-hop beat prompts (falls back to prompt)
    int                      rolling_init_latents   = 0;  // >0 enables multi-hop rolling (e.g. 5 => 33f @ 24fps)
    int                      rolling_prefix_latents = 4;  // Previous latent frames reused as clean prefix (~1.33s @ 24fps)
    int                      rolling_extend_latents = 4;  // New latent frames generated per hop (+1.33s @ 24fps)
    float                    prefix_noise_aug       = 0.05f; // Per-token denoise_mask on multi-frame prefix [0..0.45]
    int                      tail_latent_frames     = 1;  // Trailing latent slices exported to last_latent_slice

    // Multi-Reference Image Guide Conditioning (appended clean guide latent frames with denoise_mask = 0)
    std::vector<std::string>        reference_image_paths;
    std::vector<std::vector<float>> reference_latents;
    float                           ref_guide_strength = 1.0f;

    // Split Local-Encoder (Apple M5 Max) <-> Remote-GPU (G4 Blackwell) Pre-Computed Conditioning
    std::vector<float>              precomputed_ctx_pos;
    std::vector<float>              precomputed_ctx_neg;
    std::vector<std::vector<float>> precomputed_hop_ctx_pos;
    std::string                     export_cond_path;
    std::string                     import_cond_path;
    bool                            encode_only      = false;
    bool                            export_cond_fp16 = true;

    std::function<void(int step, int total_steps, bool skipped, double step_ms)> on_progress;
};

struct VideoGenStats {
    double      t5_encode_ms           = 0.0;
    double      dit_denoise_ms         = 0.0;
    double      vae_decode_ms          = 0.0;
    double      total_ms               = 0.0;
    int         total_steps            = 0;
    int         executed_steps         = 0;
    int         teacache_skipped_steps = 0;
    double      vid_steps_per_sec      = 0.0;
    double      vid_fps                = 0.0;
    std::string arch_name;
    std::string backend_name;
    bool        used_cfg_batch2        = false;
    bool        used_distilled_sched   = false;
    bool        used_synthetic_t5      = false;
    bool        used_synthetic_vae     = false;
    bool        used_first_latent_lock = false;
    bool        used_last_latent_lock  = false;
    bool        used_per_token_cond_t  = false;
    bool        used_llm_conditioner   = false;
    bool        used_precomputed_cond  = false;
    bool        exported_cond_bundle   = false;
    bool        encode_only            = false;
    int         num_reference_guides   = 0;
    int         resolved_text_seq_len  = 0;
};

struct VideoGenerationResult {
    std::vector<std::vector<uint8_t>> frames_rgb;
    int                               width      = 0;
    int                               height     = 0;
    int                               fps        = 16;
    int                               num_frames = 0;
    int                               latent_t   = 0;
    int                               latent_h   = 0;
    int                               latent_w   = 0;
    int                               latent_c   = 0;
    std::vector<float>                first_latent_slice; // [H_lat * W_lat * C_lat] at t_lat = 0
    std::vector<float>                last_latent_slice;  // [H_lat * W_lat * C_lat] at t_lat = T_lat - 1
    std::vector<float>                final_latents;      // Full denoised [T_lat * H_lat * W_lat * C_lat] pre-VAE latents
    std::vector<float>                audio_latents;      // Optional denoised audio stream latents (LTX-2.5 / MiniMax H3)
    std::vector<float>                exported_ctx_pos;
    std::vector<float>                exported_ctx_neg;
    std::vector<std::vector<float>>   exported_hop_ctx_pos;
    VideoGenStats                     stats;
};

class VideoPipeline {
public:
    explicit VideoPipeline(VideoArchSpec spec = VideoArchSpec::wan21_t2v());

    // Initialize DiT backbone from real GGUF / Safetensors / LlmooNative file
    bool init_dit(const std::string& dit_path,
                  const std::string& preferred_backend = "",
                  std::string*       out_err           = nullptr);

    // Initialize DiT backbone with empty/random weights (fast unit tests & synthetic throughput benchmarks)
    bool init_dit_synthetic(const ModelConfig& cfg,
                            uint64_t           seed              = 42,
                            const std::string& preferred_backend = "",
                            std::string*       out_err           = nullptr);

    // Optional real UMT5-XXL / LLM / VLM text encoder & Wan2.1/LTX 3D Causal VAE weights
    bool init_t5(const std::string& t5_path, std::string* out_err = nullptr);
    bool init_llm_conditioner_synthetic(const ModelConfig& llm_cfg,
                                        uint64_t           seed              = 42,
                                        const std::string& preferred_backend = "",
                                        std::string*       out_err           = nullptr);
    bool has_llm_conditioner() const noexcept { return llm_cond_.is_loaded(); }
    const LlmHiddenStateConditioner& llm_conditioner() const noexcept { return llm_cond_; }
    bool init_vae(const std::string& vae_path, std::string* out_err = nullptr);
    bool init_vae_encoder(const std::string& vae_path, std::string* out_err = nullptr);
    const LtxCausal3DVaeEncoder& ltx_vae_encoder() const noexcept { return ltx_vae_enc_; }

    // Encode a single uint8 RGB image -> latent slice [h_lat * w_lat * c_lat]
    // Uses real 94-tensor LtxCausal3DVaeEncoder when loaded for LTX-Video, else approx fallback.
    bool encode_image_to_latent(const std::vector<uint8_t>& rgb,
                                int src_w, int src_h,
                                int out_w, int out_h,
                                std::vector<float>& out_latent_slice,
                                std::string*        out_err = nullptr);

    // Aspect-preserving center-crop & bilinear resize of uint8 RGB image
    static std::vector<uint8_t> center_crop_resize_rgb(const std::vector<uint8_t>& src_rgb,
                                                       int src_w, int src_h,
                                                       int dst_w, int dst_h);

    // Optional explicit codec plugin overrides (plugin_id or path to .so/.dylib)
    void set_encoder_plugin(const std::string& plugin_id_or_path) { encoder_plugin_override_ = plugin_id_or_path; }
    void set_decoder_plugin(const std::string& plugin_id_or_path) { decoder_plugin_override_ = plugin_id_or_path; }
    const std::string& resolved_encoder_plugin_id() const noexcept { return resolved_encoder_plugin_id_; }
    const std::string& resolved_decoder_plugin_id() const noexcept { return resolved_decoder_plugin_id_; }

    // Run full Text-to-Video (or single-frame Text-to-Image when req.frames == 1) generation
    bool generate(const VideoGenerationRequest& req,
                  VideoGenerationResult&        out_result,
                  std::string*                  out_err = nullptr);

    const ModelConfig&   dit_config() const noexcept { return dit_cfg_; }
    const CompiledIR&    compiled_ir() const noexcept { return compiled_ir_; }
    const VideoArchSpec& arch_spec() const noexcept { return spec_; }
    bool                 has_teacache_split() const noexcept { return split_info_.valid; }
    std::string          backend_name() const { return backend_ ? backend_->name() : "none"; }

    // Expose patchify / unpatchify helpers for unit testing
    static std::vector<float> patchify_3d(const std::vector<float>& latents,
                                          int t_lat, int h_lat, int w_lat, int c_lat,
                                          int pt, int ph, int pw);
    static std::vector<float> unpatchify_3d(const std::vector<float>& patches,
                                            int t_lat, int h_lat, int w_lat, int c_lat,
                                            int pt, int ph, int pw);

    // Lightweight RGB image -> latent spatial patch fallback projector (for --init-first-frame / --init-last-frame PNG)
    static std::vector<float> encode_rgb_frame_to_latent_approx(const std::vector<uint8_t>& rgb,
                                                                int src_w, int src_h,
                                                                int h_lat, int w_lat, int c_lat);

    // Decode RGB image file (zero-dep stored PNG / PPM P6, with ffmpeg fallback for compressed PNG/JPEG)
    static bool load_rgb_image_file(const std::string&    path,
                                    std::vector<uint8_t>& out_rgb,
                                    int&                  out_w,
                                    int&                  out_h,
                                    std::string*          out_err = nullptr);

    // Binary .lat boundary latent slice persistence (magic "LLAT" v1 header + raw float32 fallback on load)
    static bool save_latent_slice_file(const std::string&        path,
                                       const std::vector<float>& slice,
                                       int h_lat, int w_lat, int c_lat,
                                       std::string* out_err = nullptr);
    static bool load_latent_slice_file(const std::string&  path,
                                       std::vector<float>& out_slice,
                                       int* out_h = nullptr,
                                       int* out_w = nullptr,
                                       int* out_c = nullptr,
                                       std::string* out_err = nullptr);

    // Compact "LMC1" conditioning bundle persistence (FP16/FP32 text/VLM hidden states + optional boundary latents)
    static bool save_conditioning_bundle(const std::string&             path,
                                         const VideoConditioningBundle& bundle,
                                         std::string*                   out_err = nullptr);
    static bool save_conditioning_bundle(const std::string&                     path,
                                         int                                    text_dim,
                                         int                                    l_txt,
                                         bool                                   use_cfg,
                                         const std::vector<float>&              ctx_pos,
                                         const std::vector<float>&              ctx_neg      = {},
                                         const std::vector<std::vector<float>>& hop_ctx_pos  = {},
                                         const std::vector<float>&              first_latent = {},
                                         const std::vector<float>&              last_latent  = {},
                                         bool                                   store_fp16   = true,
                                         std::string*                           out_err      = nullptr);
    static bool load_conditioning_bundle(const std::string&       path,
                                         VideoConditioningBundle& out_bundle,
                                         std::string*             out_err = nullptr);

    // Euclidean (L2) distance between two latent slices (returns +inf on size mismatch)
    static double latent_l2_distance(const std::vector<float>& a, const std::vector<float>& b) noexcept;

private:
    struct IrSplitInfo {
        bool        valid         = false;
        int         blocks_begin  = -1;
        int         blocks_end    = -1;
        std::string x_before_slot;
        std::string x_after_slot;
        std::string e_proj_slot;
        std::string t_emb_slot;
        std::string ctx_slot;
    };

    bool compile_dit_ir(std::string* out_err);
    void discover_ir_splits();
    CompiledIR make_grid_compiled_ir(int grid_t, int grid_h, int grid_w, int fps, int out_h, int out_w) const;

    VideoArchSpec            spec_;
    std::unique_ptr<Backend> backend_;
    ModelConfig              dit_cfg_;
    VocabData                dit_vocab_;
    TensorShapeMap           dit_weight_shapes_;
    CompiledIR               compiled_ir_;
    IrSplitInfo              split_info_;
    Umt5TextEncoder           t5_;
    LlmHiddenStateConditioner llm_cond_;
    Causal3DVaeDecoder        vae_;
    LtxCausal3DVaeDecoder    ltx_vae_;
    LtxCausal3DVaeEncoder    ltx_vae_enc_;
    std::string              t5_path_;
    std::string              vae_path_;
    std::string              encoder_plugin_override_;
    std::string              decoder_plugin_override_;
    std::string              resolved_encoder_plugin_id_;
    std::string              resolved_decoder_plugin_id_;
    bool                     dit_ready_     = false;
    bool                     dit_synthetic_ = false;
};

} // namespace llmoo
