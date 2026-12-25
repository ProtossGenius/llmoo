#ifndef LLMOO_BACKEND_PLUGIN_ABI_HPP
#define LLMOO_BACKEND_PLUGIN_ABI_HPP

/*
 * Pure C99 Stable Dynamic Backend Plugin ABI v1 for llmoo.
 *
 * STRICT ABI CONTRACT:
 *   - Compiles cleanly under pure C99 (-std=c99) and C++17/C++20.
 *   - ZERO C++ STL types (std::string, std::vector, nlohmann::json, virtual
 *     interfaces, exceptions) may cross any function pointer in this header.
 *   - Weight buffers cross zero-copy via llmoo_c_tensor_view_t raw pointers.
 *   - Structured metadata (ModelConfig, VocabData, CompiledIR, TargetCapabilities,
 *     HardwareSpec, OpTelemetryEntry[], SharedPrefixResult) crosses as UTF-8 JSON.
 *   - Variable-size outputs are delivered via caller-owned sink callbacks so heap
 *     allocations never cross DSO allocator boundaries.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLMOO_PLUGIN_ABI_VERSION 1u
#define LLMOO_PLUGIN_ENTRY_SYMBOL "llmoo_backend_plugin_entry"

#if defined(_WIN32) || defined(__CYGWIN__)
  #define LLMOO_PLUGIN_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
  #define LLMOO_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
  #define LLMOO_PLUGIN_EXPORT
#endif

/* Opaque backend instance handle owned by the plugin */
typedef struct llmoo_backend_handle llmoo_backend_handle_t;

/* Zero-copy tensor descriptor pointing directly into caller-owned weight bytes */
typedef struct llmoo_c_tensor_view_t {
    const char*    name;
    const uint8_t* data;
    size_t         byte_size;
    int64_t        dims[4];
    int32_t        n_dims;
    int32_t        dtype;              /* llmoo::DType cast to int32_t */
    /* Optional MLX affine quantization sidecar (zero-copy; 0/NULL when unused) */
    int32_t        mlx_affine_enabled;
    int32_t        mlx_bits;
    int32_t        mlx_group_size;
    int32_t        mlx_scale_dtype;    /* llmoo::DType cast to int32_t */
    const uint8_t* mlx_scales_data;
    size_t         mlx_scales_bytes;
    const uint8_t* mlx_biases_data;
    size_t         mlx_biases_bytes;
    /* Optional FP8 quantization sidecar (zero-copy; 0/NULL when unused) */
    int32_t         fp8_quant_enabled;
    int32_t         fp8_is_e5m2;
    int32_t         fp8_scale_rows;
    int32_t         fp8_scale_cols;
    int32_t         fp8_blk_r;
    int32_t         fp8_blk_c;
    const uint16_t* fp8_scales_f16_data;
    size_t          fp8_scales_f16_count;
} llmoo_c_tensor_view_t;

/* POD training metrics */
typedef struct llmoo_c_train_metrics_t {
    double  loss;
    double  accuracy;
    int32_t correct;
    int32_t total;
} llmoo_c_train_metrics_t;

/* POD MTP speculative decoding stats */
typedef struct llmoo_c_mtp_stats_t {
    int32_t total_rounds;
    int32_t total_drafts;
    int32_t total_accepted;
    int32_t total_emitted;
} llmoo_c_mtp_stats_t;

/* Zero-copy named float activation slot view (input to execute_subgraph_c) */
typedef struct llmoo_c_slot_view_t {
    const char*  name;
    const float* data;
    size_t       count;
} llmoo_c_slot_view_t;

/* Continuous ragged batch envelope (zero-copy flat arrays) */
typedef struct llmoo_c_ragged_envelope_t {
    const int32_t* tokens_flat;
    size_t         n_tokens;
    const int32_t* pos_ids;
    const int32_t* seq_ids;
    const int32_t* cu_seqlens;         /* length: n_seqs + 1 */
    const int32_t* context_lens;       /* length: n_seqs */
    size_t         n_seqs;
    const int32_t* page_tables_flat;   /* concatenated logical->physical page IDs */
    const int32_t* page_table_offsets; /* length: n_seqs + 1 */
    const int32_t* state_slots;        /* length: n_state_slots (0 or n_seqs) */
    size_t         n_state_slots;
} llmoo_c_ragged_envelope_t;

/* Paged KV cache bank view pointing directly into caller-owned layer float buffers */
typedef struct llmoo_c_paged_bank_view_t {
    const char*   name;
    int32_t       kind;        /* llmoo::VirtualCacheKind cast to int32_t */
    int32_t       n_layers;
    int32_t       feature_dim;
    int32_t       page_size;
    int32_t       num_pages;
    int32_t       window;
    float* const* layer_ptrs;  /* [n_layers], each float[layer_elems] */
    size_t        layer_elems;
} llmoo_c_paged_bank_view_t;

/* Isolated per-sequence SlotState bank view pointing directly into caller-owned layer float buffers */
typedef struct llmoo_c_slot_bank_view_t {
    const char*   name;
    int32_t       n_layers;
    int32_t       feature_dim;
    int32_t       state_len;
    int32_t       max_concurrent_seqs;
    float* const* layer_ptrs;  /* [n_layers], each float[layer_elems] */
    size_t        layer_elems;
} llmoo_c_slot_bank_view_t;

/* Complete PagedKvPool C99 view */
typedef struct llmoo_c_paged_pool_view_t {
    uint64_t                         pool_id;
    uint64_t                         reset_generation;
    int32_t                          num_pages;
    int32_t                          page_size;
    int32_t                          max_concurrent_seqs;
    const llmoo_c_paged_bank_view_t* paged_banks;
    size_t                           n_paged_banks;
    const llmoo_c_slot_bank_view_t*  slot_banks;
    size_t                           n_slot_banks;
} llmoo_c_paged_pool_view_t;

/* Caller-owned output / streaming callbacks (return 1 on success/continue, 0 on failure/stop) */
typedef int32_t (*llmoo_c_bytes_sink_fn)(void* user_ctx, const void* data, size_t nbytes);
typedef int32_t (*llmoo_c_float_sink_fn)(void* user_ctx, const float* data, size_t count);
typedef int32_t (*llmoo_c_i32_sink_fn)(void* user_ctx, const int32_t* data, size_t count);
typedef int32_t (*llmoo_c_token_cb_fn)(void* user_ctx, int32_t token_id);
typedef int32_t (*llmoo_c_pread_fn)(void* user_ctx, size_t offset, uint8_t* dst, size_t nbytes);
typedef int32_t (*llmoo_c_slot_sink_fn)(void* user_ctx, const char* name, const float* data, size_t count);
typedef int32_t (*llmoo_c_export_tensor_sink_fn)(void*          user_ctx,
                                                 const char*    name,
                                                 const int64_t* dims,
                                                 int32_t        n_dims,
                                                 const float*   data,
                                                 size_t         n_floats);

/*
 * Plugin v1 descriptor and complete C99 vtable.
 *
 * NOTE on compiled_ir_key + compiled_ir_json:
 *   Callers may pass a non-zero 64-bit structural key `ir_key` along with UTF-8
 *   JSON on the first call for a given CompiledIR, then pass `(ir_key, NULL, 0)`
 *   on subsequent hot-loop calls (e.g. decode steps) so the plugin resolves the
 *   already-parsed CompiledIR in O(1) without per-token JSON overhead. Passing
 *   `(0, json, len)` always parses `json` directly.
 */
typedef struct llmoo_backend_plugin_v1 {
    uint32_t    abi_version;        /* MUST equal LLMOO_PLUGIN_ABI_VERSION (1) */
    size_t      struct_size;        /* MUST equal sizeof(llmoo_backend_plugin_v1) */
    const char* plugin_id;          /* lowercase id: "mlx", "cuda", "rocm", "tpu", "wgpu", "cpu" */
    const char* display_name;       /* human-readable name */
    int32_t     priority;           /* MLX=100, CUDA=100, ROCM=95, TPU=95, WGPU=80, CPU=10 */
    int32_t     is_unified_memory;  /* 1 for unified memory (e.g. Apple Silicon), 0 otherwise */

    /* Hardware availability & discovery probe (safe without creating full execution state) */
    int32_t (*probe_available)(void);
    int32_t (*probe_hardware_spec_json)(llmoo_c_bytes_sink_fn out_sink, void* sink_ctx);

    /* Lifecycle */
    llmoo_backend_handle_t* (*create)(const char* options_json, size_t options_len);
    void (*destroy)(llmoo_backend_handle_t* handle);

    /* Identity & capabilities */
    const char* (*name)(const llmoo_backend_handle_t* handle);
    int32_t (*hardware_spec_json)(const llmoo_backend_handle_t* handle,
                                  llmoo_c_bytes_sink_fn         out_sink,
                                  void*                         sink_ctx);
    int32_t (*target_capabilities_json)(const llmoo_backend_handle_t* handle,
                                        llmoo_c_bytes_sink_fn         out_sink,
                                        void*                         sink_ctx);
    int32_t (*is_unified_memory_c)(const llmoo_backend_handle_t* handle);

    /* Weight loading & initialization */
    int32_t (*load_parsed_model_c)(llmoo_backend_handle_t*      handle,
                                   int32_t                      format,
                                   const char*                  cfg_json,
                                   size_t                       cfg_json_len,
                                   const char*                  vocab_json,
                                   size_t                       vocab_json_len,
                                   const llmoo_c_tensor_view_t* tensors,
                                   size_t                       n_tensors,
                                   const char* const*           allowed_weights,
                                   size_t                       n_allowed_weights,
                                   int32_t                      max_ctx,
                                   llmoo_c_bytes_sink_fn        out_cfg_sink,
                                   void*                        out_cfg_ctx,
                                   llmoo_c_bytes_sink_fn        out_vocab_sink,
                                   void*                        out_vocab_ctx,
                                   llmoo_c_bytes_sink_fn        out_shapes_sink,
                                   void*                        out_shapes_ctx);

    int32_t (*load_gguf_c)(llmoo_backend_handle_t* handle,
                           const char*             gguf_path,
                           int32_t                 max_ctx,
                           llmoo_c_bytes_sink_fn   out_cfg_sink,
                           void*                   out_cfg_ctx,
                           llmoo_c_bytes_sink_fn   out_vocab_sink,
                           void*                   out_vocab_ctx,
                           llmoo_c_bytes_sink_fn   out_shapes_sink,
                           void*                   out_shapes_ctx);

    int32_t (*load_pread_streaming_c)(llmoo_backend_handle_t* handle,
                                      llmoo_c_pread_fn        pread_fn,
                                      void*                   pread_ctx,
                                      size_t                  total_size,
                                      int32_t                 max_ctx,
                                      const uint8_t*          tok_data,
                                      size_t                  tok_size,
                                      const char*             hint_path,
                                      llmoo_c_bytes_sink_fn   out_cfg_sink,
                                      void*                   out_cfg_ctx,
                                      llmoo_c_bytes_sink_fn   out_vocab_sink,
                                      void*                   out_vocab_ctx,
                                      llmoo_c_bytes_sink_fn   out_shapes_sink,
                                      void*                   out_shapes_ctx);

    int32_t (*init_empty_c)(llmoo_backend_handle_t* handle,
                            const char*             cfg_json,
                            size_t                  cfg_json_len,
                            const char*             params_json,
                            size_t                  params_json_len,
                            uint64_t                seed,
                            llmoo_c_bytes_sink_fn   out_shapes_sink,
                            void*                   out_shapes_ctx);

    /* Cache lifecycle */
    int32_t (*init_caches_c)(llmoo_backend_handle_t* handle,
                             uint64_t                ir_key,
                             const char*             compiled_ir_json,
                             size_t                  compiled_ir_json_len);
    void (*reset_caches_c)(llmoo_backend_handle_t* handle);
    void (*truncate_caches_c)(llmoo_backend_handle_t* handle, int32_t n_past);
    int32_t (*supports_prefix_truncate_c)(const llmoo_backend_handle_t* handle);

    /* Inference execution */
    int32_t (*execute_c)(llmoo_backend_handle_t* handle,
                         uint64_t                ir_key,
                         const char*             compiled_ir_json,
                         size_t                  compiled_ir_json_len,
                         const int32_t*          tokens,
                         size_t                  n_tokens,
                         int32_t                 n_past,
                         llmoo_c_float_sink_fn   out_logits_sink,
                         void*                   out_logits_ctx);

    int32_t (*execute_greedy_c)(llmoo_backend_handle_t* handle,
                                uint64_t                ir_key,
                                const char*             compiled_ir_json,
                                size_t                  compiled_ir_json_len,
                                const int32_t*          tokens,
                                size_t                  n_tokens,
                                int32_t                 n_past,
                                int32_t*                out_next_token);

    int32_t (*decode_greedy_steps_c)(llmoo_backend_handle_t* handle,
                                     uint64_t                ir_key,
                                     const char*             compiled_ir_json,
                                     size_t                  compiled_ir_json_len,
                                     int32_t                 first_token,
                                     int32_t                 n_past,
                                     int32_t                 n_steps,
                                     int32_t                 eos_id,
                                     int32_t                 bos_id,
                                     int32_t                 stop_on_eos,
                                     llmoo_c_i32_sink_fn     out_tokens_sink,
                                     void*                   out_tokens_ctx);

    int32_t (*decode_greedy_steps_stream_c)(llmoo_backend_handle_t* handle,
                                            uint64_t                ir_key,
                                            const char*             compiled_ir_json,
                                            size_t                  compiled_ir_json_len,
                                            int32_t                 first_token,
                                            int32_t                 n_past,
                                            int32_t                 n_steps,
                                            int32_t                 eos_id,
                                            int32_t                 bos_id,
                                            int32_t                 stop_on_eos,
                                            llmoo_c_token_cb_fn     on_token,
                                            void*                   on_token_ctx);

    int32_t (*verify_draft_tokens_c)(llmoo_backend_handle_t* handle,
                                     uint64_t                ir_key,
                                     const char*             compiled_ir_json,
                                     size_t                  compiled_ir_json_len,
                                     int32_t                 anchor_token,
                                     const int32_t*          draft_tokens,
                                     size_t                  n_drafts,
                                     int32_t                 n_past,
                                     int32_t*                out_accepted,
                                     int32_t*                out_next_token,
                                     llmoo_c_float_sink_fn   out_next_logits_sink,
                                     void*                   out_next_logits_ctx);

    int32_t (*execute_subgraph_c)(llmoo_backend_handle_t*   handle,
                                  uint64_t                  ir_key,
                                  const char*               compiled_ir_json,
                                  size_t                    compiled_ir_json_len,
                                  int32_t                   op_begin,
                                  int32_t                   op_end,
                                  const int32_t*            tokens,
                                  size_t                    n_tokens,
                                  int32_t                   n_past,
                                  const llmoo_c_slot_view_t* in_slots,
                                  size_t                    n_in_slots,
                                  llmoo_c_slot_sink_fn      out_slot_sink,
                                  void*                     out_slot_ctx);

    int32_t (*forward_batch_c)(llmoo_backend_handle_t* handle,
                               uint64_t                ir_key,
                               const char*             compiled_ir_json,
                               size_t                  compiled_ir_json_len,
                               const float*            inputs,
                               size_t                  n_inputs,
                               int32_t                 batch_size,
                               llmoo_c_float_sink_fn   out_logits_sink,
                               void*                   out_logits_ctx);

    /* Training */
    int32_t (*train_step_c)(llmoo_backend_handle_t*  handle,
                            uint64_t                 ir_key,
                            const char*              compiled_ir_json,
                            size_t                   compiled_ir_json_len,
                            const float*             inputs,
                            size_t                   n_inputs,
                            const int32_t*           labels,
                            size_t                   n_labels,
                            int32_t                  batch_size,
                            const char*              train_cfg_json,
                            size_t                   train_cfg_json_len,
                            llmoo_c_train_metrics_t* out_metrics);

    int32_t (*train_step_tokens_c)(llmoo_backend_handle_t*  handle,
                                   uint64_t                 ir_key,
                                   const char*              compiled_ir_json,
                                   size_t                   compiled_ir_json_len,
                                   const int32_t*           tokens,
                                   size_t                   n_tokens,
                                   const int32_t*           targets,
                                   size_t                   n_targets,
                                   const char*              train_cfg_json,
                                   size_t                   train_cfg_json_len,
                                   float                    max_grad_norm,
                                   llmoo_c_train_metrics_t* out_metrics);

    int32_t (*train_step_mse_c)(llmoo_backend_handle_t*  handle,
                                uint64_t                 ir_key,
                                const char*              compiled_ir_json,
                                size_t                   compiled_ir_json_len,
                                const float*             inputs,
                                size_t                   n_inputs,
                                const float*             targets,
                                size_t                   n_targets,
                                int32_t                  batch_size,
                                const char*              train_cfg_json,
                                size_t                   train_cfg_json_len,
                                float                    max_grad_norm,
                                llmoo_c_train_metrics_t* out_metrics);

    /* Weight export */
    int32_t (*save_gguf_c)(const llmoo_backend_handle_t* handle,
                           const char*                   gguf_path,
                           const char*                   cfg_json,
                           size_t                        cfg_json_len);

    int32_t (*export_weights_f32_c)(const llmoo_backend_handle_t* handle,
                                    llmoo_c_export_tensor_sink_fn tensor_sink,
                                    void*                         tensor_sink_ctx);

    /* Profiling, telemetry & runtime schedule overrides */
    void (*set_profiling_c)(llmoo_backend_handle_t* handle, int32_t enabled);
    int32_t (*take_telemetry_json_c)(llmoo_backend_handle_t* handle,
                                     llmoo_c_bytes_sink_fn   out_sink,
                                     void*                   sink_ctx);
    void (*set_runtime_schedule_json_c)(llmoo_backend_handle_t* handle,
                                        const char*             json,
                                        size_t                  json_len);

    /* MTP speculative decoding & memory pool */
    void (*set_mtp_config_c)(llmoo_backend_handle_t* handle, int32_t enabled, int32_t n_drafts);
    int32_t (*has_mtp_c)(const llmoo_backend_handle_t* handle);
    void (*mtp_stats_c)(const llmoo_backend_handle_t* handle, llmoo_c_mtp_stats_t* out_stats);
    void (*reset_mtp_stats_c)(llmoo_backend_handle_t* handle);
    void (*release_unused_cache_c)(llmoo_backend_handle_t* handle);

    /* Persistent prefix state */
    int32_t (*save_prefix_state_c)(llmoo_backend_handle_t* handle,
                                   const char*             path,
                                   const int32_t*          tokens,
                                   size_t                  n_tokens);
    int32_t (*load_prefix_state_c)(llmoo_backend_handle_t* handle,
                                   const char*             path,
                                   llmoo_c_i32_sink_fn     out_tokens_sink,
                                   void*                   out_tokens_ctx);

    /* Shared-prefix multi-request batch execution */
    int32_t (*execute_shared_prefix_c)(llmoo_backend_handle_t* handle,
                                       uint64_t                base_ir_key,
                                       const char*             base_ir_json,
                                       size_t                  base_ir_json_len,
                                       uint64_t                sp_ir_key,
                                       const char*             sp_ir_json,
                                       size_t                  sp_ir_json_len,
                                       const int32_t*          prefix_tokens,
                                       size_t                  n_prefix_tokens,
                                       const int32_t*          suffix_tokens_flat,
                                       const int32_t*          suffix_offsets,
                                       size_t                  n_suffixes,
                                       int32_t                 max_new_tokens,
                                       int32_t                 eos_id,
                                       int32_t                 bos_id,
                                       const int32_t*          eos_ids,
                                       size_t                  n_eos_ids,
                                       llmoo_c_bytes_sink_fn   out_result_json_sink,
                                       void*                   out_result_json_ctx);

    /* Continuous ragged batching + PagedAttention / Hybrid SlotState execution */
    int32_t (*execute_ragged_paged_c)(llmoo_backend_handle_t*          handle,
                                      uint64_t                         ir_key,
                                      const char*                      compiled_ir_json,
                                      size_t                           compiled_ir_json_len,
                                      const llmoo_c_ragged_envelope_t* env,
                                      const llmoo_c_paged_pool_view_t* pool_view,
                                      llmoo_c_float_sink_fn            out_logits_sink,
                                      void*                            out_logits_ctx);
} llmoo_backend_plugin_v1;

typedef const llmoo_backend_plugin_v1* (*llmoo_backend_plugin_entry_fn)(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LLMOO_BACKEND_PLUGIN_ABI_HPP */
