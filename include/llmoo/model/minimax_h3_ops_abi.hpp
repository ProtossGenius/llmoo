#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLMOO_MINIMAX_H3_OPS_ABI_VERSION 1u

typedef struct llmoo_minimax_h3_ctx* llmoo_minimax_h3_ctx_t;

typedef struct llmoo_minimax_h3_sample_params {
    // Raw Qwen3-VL-32B conditioning [l_txt, 5120] float32 + optional per-token modality tags [l_txt] int32
    const float*   cond_raw;
    const int32_t* token_tags;   // nullable (defaults all to tag=1 text)
    int32_t        l_txt;
    int32_t        text_dim;     // 5120

    // Optional first-frame keyframe latent [24, 1, lat_h, lat_w] float32 (nullptr if T2VA)
    const float*   keyframe_latent;
    int32_t        keyframe_frame_idx; // usually 0
    float          visual_cond_noise_aug; // 0.999f

    // Initial noise (or input/output denoised latents in-place):
    //   video: [24, lat_t, lat_h, lat_w] float32
    //   audio: [32, 2, aud_t] float32
    float*         video_latent;
    float*         audio_latent;
    int32_t        lat_t;
    int32_t        lat_h;
    int32_t        lat_w;
    int32_t        aud_t;

    // Schedule & sampler
    const float*   sigmas;       // length num_steps + 1 (decreasing, ends at 0.0)
    int32_t        num_steps;
    int32_t        sampler_kind; // 0 = res_multistep (eta=0), 1 = euler
    float          sigma_shift_video; // 12.0f
    float          sigma_shift_audio; // 3.0f
    float          audio_scale;       // 4.0f (shift_v / shift_a)
    uint64_t       seed;

    // Optional parity diagnostic outputs (nullable)
    float*         out_cond_refined;    // [l_txt, 5376]
    float*         out_step0_vel_video; // [24, lat_t, lat_h, lat_w]
    float*         out_step0_vel_audio; // [32, 2, aud_t]
} llmoo_minimax_h3_sample_params_t;

typedef struct llmoo_minimax_h3_ops_v1 {
    uint32_t    abi_version;
    const char* backend_name;

    llmoo_minimax_h3_ctx_t (*create)(int32_t device_id, char* err_buf, size_t err_cap);
    void                   (*destroy)(llmoo_minimax_h3_ctx_t ctx);

    int32_t (*load_dit)(llmoo_minimax_h3_ctx_t ctx,
                        const char* dit_path,
                        const char* lora_path,      // nullable
                        float       lora_strength,
                        char*       err_buf,
                        size_t      err_cap);
    void    (*unload_dit)(llmoo_minimax_h3_ctx_t ctx);

    int32_t (*load_video_vae)(llmoo_minimax_h3_ctx_t ctx,
                              const char* vae_path,
                              char*       err_buf,
                              size_t      err_cap);
    void    (*unload_video_vae)(llmoo_minimax_h3_ctx_t ctx);

    int32_t (*load_audio_vae)(llmoo_minimax_h3_ctx_t ctx,
                              const char* audio_vae_path,
                              char*       err_buf,
                              size_t      err_cap);
    void    (*unload_audio_vae)(llmoo_minimax_h3_ctx_t ctx);

    int32_t (*dit_sample_loop)(llmoo_minimax_h3_ctx_t                 ctx,
                               const llmoo_minimax_h3_sample_params_t* params,
                               char*                                   err_buf,
                               size_t                                  err_cap);

    // Encode a single RGB frame [H, W, 3] float32 in [0, 1] -> normalized latent [24, 1, H/16, W/16] float32
    int32_t (*encode_video_keyframe)(llmoo_minimax_h3_ctx_t ctx,
                                     const float*           rgb_hwc_01,
                                     int32_t                H,
                                     int32_t                W,
                                     float*                 out_latent_24hw,
                                     char*                  err_buf,
                                     size_t                 err_cap);

    // Decode normalized video latent [24, T, H_lat, W_lat] float32 -> RGB [F, H_lat*16, W_lat*16, 3] float32 in [0, 1]
    // out_num_frames receives actual decoded frame count F (e.g., 124 for T=37).
    int32_t (*decode_video_vae)(llmoo_minimax_h3_ctx_t ctx,
                                const float*           latent_24thw,
                                int32_t                T,
                                int32_t                H_lat,
                                int32_t                W_lat,
                                float*                 out_rgb_fhwc,
                                int32_t*               out_num_frames,
                                char*                  err_buf,
                                size_t                 err_cap);

    // Decode normalized audio latent [32, 2, T_aud] float32 -> stereo PCM [2, T_aud * 800] float32 in [-1, 1] @ 32kHz
    int32_t (*decode_audio_vae)(llmoo_minimax_h3_ctx_t ctx,
                                const float*           latent_32_2_t,
                                int32_t                T_aud,
                                float*                 out_wave_2l,
                                char*                  err_buf,
                                size_t                 err_cap);

    void (*memory_stats)(llmoo_minimax_h3_ctx_t ctx, double* out_alloc_gb, double* out_free_gb);
} llmoo_minimax_h3_ops_v1;

typedef const llmoo_minimax_h3_ops_v1* (*llmoo_minimax_h3_ops_entry_fn)(void);

#ifdef __cplusplus
}
#endif
