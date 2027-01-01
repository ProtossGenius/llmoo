#pragma once

#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

#define LLMOO_LTX25_OPS_ABI_VERSION 1

typedef struct llmoo_ltx25_ctx* llmoo_ltx25_ctx_t;

typedef struct llmoo_ltx25_step_params_t {
    // Video latent tokens [L_vid, 128] float32 (patchified: T_lat * H_lat * W_lat)
    const float* v_lat;
    const float* v_timesteps;     // [L_vid] float32 (sigma * denoise_mask, unscaled in [0, 1])
    float        v_sigma;         // scalar sigma in [0, 1]
    int32_t      l_vid;
    int32_t      first_frame_toks;// H_lat * W_lat (for keyframes_abs_pos_embedding if present)

    // Precomputed Video 3D SPLIT RoPE [32, L_vid, 64] (cos, sin)
    const float* v_cos;
    const float* v_sin;
    // Precomputed Video 1D temporal cross-modal SPLIT RoPE [32, L_vid, 32] (cos, sin)
    const float* v_cross_cos;
    const float* v_cross_sin;

    // Video text context [L_txt, 4096] float32
    const float* v_ctx;
    int32_t      l_txt;

    // Audio latent tokens [L_aud, 128] float32 (T_aud tokens, 8*16=128 channels)
    const float* a_lat;
    const float* a_timesteps;     // [L_aud] float32 (sigma * denoise_mask, unscaled in [0, 1])
    float        a_sigma;         // scalar sigma in [0, 1]
    int32_t      l_aud;

    // Precomputed Audio 1D SPLIT RoPE [32, L_aud, 32] (cos, sin)
    const float* a_cos;
    const float* a_sin;
    // Precomputed Audio 1D temporal cross-modal SPLIT RoPE [32, L_aud, 32] (cos, sin)
    const float* a_cross_cos;
    const float* a_cross_sin;

    // Audio text context [L_txt, 2048] float32
    const float* a_ctx;

    // Outputs (velocities): v_vel [L_vid, 128], a_vel [L_aud, 128]
    float*       out_v_vel;
    float*       out_a_vel;

    // Optional prompt cache generation tag (incremented when v_ctx/a_ctx changes)
    uint64_t     prompt_cache_id;
} llmoo_ltx25_step_params_t;

typedef struct llmoo_ltx25_loop_params_t {
    // Initial noisy latents (patchified) + clean carry latents + per-token denoise_mask
    float*       v_lat;           // [L_vid, 128] in/out float32
    const float* v_clean;         // [L_vid, 128] float32
    const float* v_mask;          // [L_vid] float32 (0.0 = frozen carry, 1.0 = denoise)
    int32_t      l_vid;
    int32_t      first_frame_toks;
    const float* v_cos;           // [32, L_vid, 64]
    const float* v_sin;           // [32, L_vid, 64]
    const float* v_cross_cos;     // [32, L_vid, 32]
    const float* v_cross_sin;     // [32, L_vid, 32]
    const float* v_ctx;           // [L_txt, 4096]
    int32_t      l_txt;

    float*       a_lat;           // [L_aud, 128] in/out float32
    const float* a_clean;         // [L_aud, 128] float32
    const float* a_mask;          // [L_aud] float32
    int32_t      l_aud;
    const float* a_cos;           // [32, L_aud, 32]
    const float* a_sin;           // [32, L_aud, 32]
    const float* a_cross_cos;     // [32, L_aud, 32]
    const float* a_cross_sin;     // [32, L_aud, 32]
    const float* a_ctx;           // [L_txt, 2048]

    // Schedule: sigmas[0..num_steps] (length = num_steps + 1, final sigma = 0.0)
    const float* sigmas;
    int32_t      num_steps;
    uint64_t     prompt_cache_id;
} llmoo_ltx25_loop_params_t;

typedef struct llmoo_ltx25_ops_v1 {
    uint32_t    abi_version;
    const char* backend_name;

    llmoo_ltx25_ctx_t (*create)(int32_t device_id, char* err_buf, size_t err_cap);
    void (*destroy)(llmoo_ltx25_ctx_t ctx);

    int32_t (*load_dit)(llmoo_ltx25_ctx_t ctx, const char* dit_path, char* err_buf, size_t err_cap);
    int32_t (*load_video_vae)(llmoo_ltx25_ctx_t ctx, const char* vae_path, char* err_buf, size_t err_cap);
    int32_t (*load_upsampler)(llmoo_ltx25_ctx_t ctx, const char* up_path, char* err_buf, size_t err_cap);
    int32_t (*load_audio_vae)(llmoo_ltx25_ctx_t ctx, const char* avae_path, char* err_buf, size_t err_cap);
    int32_t (*load_text_encoder)(llmoo_ltx25_ctx_t ctx, const char* te_path, char* err_buf, size_t err_cap);

    // Single DiT velocity prediction step
    int32_t (*dit_step)(llmoo_ltx25_ctx_t ctx, const llmoo_ltx25_step_params_t* p,
                        char* err_buf, size_t err_cap);

    // Full GPU-resident deterministic Euler X0 ODE denoising loop (zero per-step H2D/D2H!)
    int32_t (*dit_euler_loop)(llmoo_ltx25_ctx_t ctx, const llmoo_ltx25_loop_params_t* p,
                              char* err_buf, size_t err_cap);

    // 2x spatial latent upsampler wrapped with video VAE per_channel_statistics un_norm/norm
    // Input:  in_ncthw  [128, T, H, W] float32
    // Output: out_ncthw [128, T, 2*H, 2*W] float32
    int32_t (*upsample_video_latent)(llmoo_ltx25_ctx_t ctx,
                                     const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                                     float* out_ncthw,
                                     char* err_buf, size_t err_cap);

    // 170-tensor LTX-2.5 Conv3D Video VAE decoder (causal=false, replicate-T, zero-HW, PixelNorm)
    // Input:  in_ncthw [128, T, H, W] float32
    // Output: out_rgb_fhwc [(8*(T-1)+1), 32*H, 32*W, 3] float32 in [0, 1]
    int32_t (*decode_video_vae)(llmoo_ltx25_ctx_t ctx,
                                const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                                float* out_rgb_fhwc,
                                char* err_buf, size_t err_cap);

    // Optional: 8-layer Video & Audio 1D Connectors (takes Gemma4 FeatureExtractor output -> DiT context)
    int32_t (*run_connectors)(llmoo_ltx25_ctx_t ctx,
                              const float* v_feat_in, const float* a_feat_in,
                              const int32_t* attn_mask, int32_t seq_len,
                              float* out_v_ctx, float* out_a_ctx,
                              char* err_buf, size_t err_cap);

    // Optional: Query GPU memory stats (MB)
    void (*memory_stats)(llmoo_ltx25_ctx_t ctx, double* out_alloc_gb, double* out_free_gb);
} llmoo_ltx25_ops_v1;

typedef const llmoo_ltx25_ops_v1* (*llmoo_ltx25_ops_entry_fn)(void);

#ifdef __cplusplus
}
#endif
