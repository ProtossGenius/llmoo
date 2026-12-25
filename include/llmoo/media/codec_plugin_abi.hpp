#ifndef LLMOO_MEDIA_CODEC_PLUGIN_ABI_HPP
#define LLMOO_MEDIA_CODEC_PLUGIN_ABI_HPP

/*
 * Pure C99 Stable Static + Dynamic Encoder/Decoder Codec Plugin ABI v1 for llmoo.
 *
 * STRICT ABI CONTRACT:
 *   - Compiles cleanly under pure C99 (-std=c99) and C++17/C++20.
 *   - ZERO C++ STL types (std::string, std::vector, nlohmann::json, virtual
 *     interfaces, exceptions) may cross any function pointer in this header.
 *   - Weight & activation buffers cross zero-copy via llmoo_c_tensor_view_t.
 *   - Compute-heavy ops (Linear, im2col+GEMM Conv3d/Conv1d) run at full host
 *     GPU/BLAS/SIMD speed through llmoo_codec_host_api_v1 without linking
 *     HIP/CUDA/MLX into third-party codec .so/.dylib plugins.
 *   - Variable-size outputs are delivered via caller-owned sink callbacks so
 *     heap allocations never cross DSO allocator boundaries.
 */

#include "llmoo/backend/plugin_abi.hpp"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLMOO_CODEC_PLUGIN_ABI_VERSION  1u
#define LLMOO_CODEC_PLUGIN_ENTRY_SYMBOL "llmoo_codec_plugin_entry"
#define LLMOO_CODEC_PLUGIN_EXPORT       LLMOO_PLUGIN_EXPORT

/* Codec plugin roles (bitmask compatible so BOTH = ENCODER | DECODER) */
#define LLMOO_CODEC_ROLE_ENCODER 1
#define LLMOO_CODEC_ROLE_DECODER 2
#define LLMOO_CODEC_ROLE_BOTH    3

/* Codec modalities */
#define LLMOO_CODEC_MODALITY_TEXT_COND        1
#define LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE 2
#define LLMOO_CODEC_MODALITY_IMAGE_LATENT_VAE 3
#define LLMOO_CODEC_MODALITY_AUDIO_VOCODER    4
#define LLMOO_CODEC_MODALITY_AUDIO_TEXT_PROC  5

/* Default priorities: dynamic user plugins override built-in static defaults */
#define LLMOO_CODEC_PRIORITY_STATIC_DEFAULT  50
#define LLMOO_CODEC_PRIORITY_DYNAMIC_DEFAULT 100

/* Host log levels */
#define LLMOO_CODEC_LOG_DEBUG 0
#define LLMOO_CODEC_LOG_INFO  1
#define LLMOO_CODEC_LOG_WARN  2
#define LLMOO_CODEC_LOG_ERROR 3

/* Opaque plugin instance handle and opaque host compute context */
typedef struct llmoo_codec_handle   llmoo_codec_handle_t;
typedef struct llmoo_codec_host_ctx llmoo_codec_host_ctx_t;

/*
 * Caller-owned output tensor sink callback.
 * Return 1 on success/continue, 0 on failure/abort.
 * `dims` has `n_dims` entries; `dtype` is llmoo::DType cast to int32_t (e.g. F32=0, U8=13, I32=8).
 */
typedef int32_t (*llmoo_codec_tensor_sink_fn)(void*          user_ctx,
                                              const char*    name,
                                              const int64_t* dims,
                                              int32_t        n_dims,
                                              int32_t        dtype,
                                              const void*    data,
                                              size_t         byte_size);

/*
 * Host compute callbacks provided by llmoo core to every static or dynamic codec plugin.
 * Backed by the active GPU/BLAS runtime (ROCm hipBLAS, Apple Accelerate AMX, or
 * multi-threaded SIMD CPU fallback).
 *
 * matmul_f32 computes row-major C[M, N] = A[M, K] * op(B)[K, N] (+ optional bias[N]):
 *   - b_transposed == 0: B is row-major [K, N]
 *   - b_transposed != 0: B is row-major [N, K]
 *   - bias may be NULL; when non-NULL, bias[n] is added to every row m of column n.
 * Returns 1 on success, 0 on invalid arguments or error.
 */
typedef struct llmoo_codec_host_api_v1 {
    uint32_t                abi_version; /* MUST equal LLMOO_CODEC_PLUGIN_ABI_VERSION (1) */
    size_t                  struct_size; /* MUST equal sizeof(llmoo_codec_host_api_v1) */
    llmoo_codec_host_ctx_t* host_ctx;

    int32_t (*matmul_f32)(llmoo_codec_host_ctx_t* ctx,
                          const float*            A,
                          const float*            B,
                          const float*            bias,
                          int32_t                 M,
                          int32_t                 N,
                          int32_t                 K,
                          int32_t                 b_transposed,
                          float*                  C);

    void (*log_msg)(llmoo_codec_host_ctx_t* ctx,
                    int32_t                 level,
                    const char*             msg);
} llmoo_codec_host_api_v1;

/*
 * Codec Plugin v1 descriptor and complete pure C99 vtable.
 *
 * Every dynamic codec shared library (.so / .dylib / .dll) exports:
 *   LLMOO_CODEC_PLUGIN_EXPORT const llmoo_codec_plugin_v1* llmoo_codec_plugin_entry(void);
 */
typedef struct llmoo_codec_plugin_v1 {
    uint32_t    abi_version;     /* MUST equal LLMOO_CODEC_PLUGIN_ABI_VERSION (1) */
    size_t      struct_size;     /* MUST equal sizeof(llmoo_codec_plugin_v1) */
    const char* plugin_id;       /* unique lowercase id, e.g. "builtin_ltx_vae_decoder" */
    const char* display_name;    /* human-readable name */
    int32_t     role;            /* LLMOO_CODEC_ROLE_ENCODER | DECODER | BOTH */
    int32_t     modality;        /* LLMOO_CODEC_MODALITY_* */
    const char* bound_archs_csv; /* comma-separated arch aliases, e.g. "ltx_video,ltxv,ltx" or "*" */
    int32_t     priority;        /* static built-in = 50; user dynamic .so/.dylib default = 100 */

    /* Lifecycle */
    llmoo_codec_handle_t* (*create)(const char*                    options_json,
                                    size_t                         options_len,
                                    const llmoo_codec_host_api_v1* host_api);
    void (*destroy)(llmoo_codec_handle_t* handle);

    /* Optional weight loading via file path and/or zero-copy tensor views (return 1 on success, 0 on error) */
    int32_t (*load_weights_c)(llmoo_codec_handle_t*        handle,
                              const char*                  model_path,
                              const llmoo_c_tensor_view_t* tensors,
                              size_t                       n_tensors,
                              llmoo_c_bytes_sink_fn        err_sink,
                              void*                        err_ctx);

    /* Zero-copy encode/decode execution (return 1 on success, 0 on error) */
    int32_t (*process_c)(llmoo_codec_handle_t*          handle,
                         const llmoo_c_tensor_view_t*   inputs,
                         size_t                         n_inputs,
                         const char*                    params_json,
                         size_t                         params_len,
                         const llmoo_codec_host_api_v1* host_api,
                         llmoo_codec_tensor_sink_fn     out_sink,
                         void*                          out_ctx,
                         llmoo_c_bytes_sink_fn          err_sink,
                         void*                          err_ctx);
} llmoo_codec_plugin_v1;

/* Standard entry point signature exported by dynamic codec plugin libraries */
typedef const llmoo_codec_plugin_v1* (*llmoo_codec_plugin_entry_fn)(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LLMOO_MEDIA_CODEC_PLUGIN_ABI_HPP */
