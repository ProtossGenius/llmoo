#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/backend/pjrt_c_api_minimal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

namespace tpu {

// Validation summary produced by parsing an emitted StableHLO MLIR module.
struct StableHloValidationReport {
    bool                     valid                      = false;
    std::string              error;
    std::string              module_name;
    std::string              entry_func;
    size_t                   num_args                   = 0;
    size_t                   num_results                = 0;
    size_t                   ssa_def_count              = 0;
    size_t                   dot_general_count          = 0;
    size_t                   rsqrt_count                = 0;
    size_t                   dynamic_update_slice_count = 0;
    size_t                   reduce_count               = 0;
    size_t                   convolution_count          = 0;
    size_t                   gather_count               = 0;
    size_t                   aliasing_output_count      = 0;
    size_t                   while_count                = 0;
    std::vector<std::string> ops_seen;
};

// Reference device tensor used by the built-in and test Reference PJRT C API plugins.
struct RefTensor {
    PJRT_Buffer_Type     dtype = PJRT_Buffer_Type_F32;
    std::vector<int64_t> dims;
    std::vector<uint8_t> bytes;

    size_t numel() const noexcept {
        size_t n = 1;
        for (int64_t d : dims) n *= static_cast<size_t>(d > 0 ? d : 0);
        return n;
    }

    size_t elem_bytes() const noexcept {
        return pjrt_buffer_type_size(dtype);
    }
};

struct RefStableHloProgram;

// Validate textual StableHLO MLIR grammar, SSA defs/uses, and op presence.
StableHloValidationReport validate_stablehlo_mlir(const std::string& mlir);

// Compile StableHLO MLIR text into an executable reference bytecode program.
std::shared_ptr<RefStableHloProgram> compile_ref_stablehlo(const std::string&         mlir,
                                                           StableHloValidationReport* out_report = nullptr);

// Execute a compiled reference StableHLO program over host-mirrored PJRT device buffers.
bool execute_ref_stablehlo(const RefStableHloProgram&           prog,
                           const std::vector<const RefTensor*>& inputs,
                           std::vector<RefTensor>&              outputs,
                           std::string*                         out_error = nullptr);

// Compute physical Roofline HardwareSpec for a PJRT_DeviceDescription_Kind string
// ("TPU v6e", "TPU v5e", "TPU v5 lite", "TPU v4", "TPU v3", "TPU v2", etc.).
HardwareSpec hardware_spec_for_tpu_kind(const std::string& device_kind);

// Built-in in-process Reference PJRT C API plugin (automatic local fallback when no
// hardware libtpu.so exists and LLMOO_TPU_STRICT != "1").
const PJRT_Api* get_builtin_reference_pjrt_api();

} // namespace tpu

// ============================================================================
// Google Cloud TPU Backend via OpenXLA PJRT C API + Whole-Graph StableHLO MLIR
// ============================================================================
class TpuBackend final : public Backend {
public:
    struct RawTensorView {
        std::string          name;
        std::vector<int64_t> dims; // llmoo convention: [in, out] for 2D linear, [dim] for 1D
        DType                dtype = DType::F32;
        const void*          data  = nullptr;
        size_t               bytes = 0;
    };

    TpuBackend();
    ~TpuBackend() override;

    TpuBackend(const TpuBackend&)            = delete;
    TpuBackend& operator=(const TpuBackend&) = delete;

    const char*        name() const override { return "TPU"; }
    TargetCapabilities capabilities() const override;
    HardwareSpec       hardware_spec() const override;

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override;

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override;

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override;

    bool init_caches(const CompiledIR& compiled) override;
    void reset_caches() override;
    void truncate_caches(int n_past) override;
    bool supports_prefix_truncate() const override;

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override;

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override;

    bool decode_greedy_steps(const CompiledIR&     compiled,
                             int32_t               first_token,
                             int                   n_past,
                             int                   n_steps,
                             int                   eos_id,
                             int                   bos_id,
                             bool                  stop_on_eos,
                             std::vector<int32_t>& out_tokens) override;

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override;

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override;

    bool train_step_tokens(const CompiledIR&           compiled,
                           const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& targets,
                           const TrainConfig&          train_cfg,
                           TrainMetrics&               out_metrics,
                           float                       max_grad_norm = 0.0f) override;

    bool train_step_mse(const CompiledIR&         compiled,
                        const std::vector<float>& inputs,
                        const std::vector<float>& targets,
                        int                       batch_size,
                        const TrainConfig&        train_cfg,
                        TrainMetrics&             out_metrics,
                        float                     max_grad_norm = 0.0f) override;

    bool save_gguf(const char*        gguf_path,
                   const ModelConfig& cfg) const override;

    bool export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const override;

    void release_unused_cache() override;

#ifdef LLMOO_HAS_SERVING_SCHEDULE
    bool execute_ragged_paged(const CompiledIR&          compiled,
                              const RaggedBatchEnvelope& env,
                              PagedKvPool&               pool,
                              std::vector<float>&        out_seq_last_logits) override;
#endif

    // Direct raw tensor upload helper (supports F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q4_K/Q6_K)
    bool load_raw_tensors(const ModelConfig&                cfg,
                          const std::vector<RawTensorView>& tensors,
                          TensorShapeMap&                   out_weight_shapes);

    // Introspection & configuration helpers
    bool               is_ready() const noexcept { return pjrt_ready_; }
    bool               using_hardware_pjrt() const noexcept { return using_hardware_pjrt_; }
    const std::string& device_kind() const noexcept { return device_kind_; }
    const std::string& platform_name() const noexcept { return platform_name_; }
    const std::string& loaded_plugin_path() const noexcept { return loaded_plugin_path_; }
    const std::string& last_emitted_mlir() const noexcept { return last_emitted_mlir_; }
    size_t             compiled_executable_cache_size() const noexcept { return exec_cache_.size(); }

    void set_prefer_bf16_weights(bool v) noexcept {
        prefer_bf16_weights_ = v;
        if (v) force_f32_weights_ = false;
    }
    bool prefer_bf16_weights() const noexcept { return prefer_bf16_weights_; }
    bool use_bf16_kv_cache() const noexcept { return use_bf16_kv_; }

    size_t           weight_buffer_device_bytes(const std::string& name) const;
    PJRT_Buffer_Type weight_buffer_type(const std::string& name) const;

private:
    struct WeightBuffer {
        std::string          name;
        std::vector<int64_t> logical_dims; // llmoo dims (e.g. [in, out] or [dim] or 3D/4D)
        int                  rows          = 1; // row-major matrix rows (out_features)
        int                  cols          = 1; // row-major matrix cols (in_features)
        int                  q_group_size  = 0; // 32 for on-device Q8_0 (S8 weights + BF16 block scales)
        bool                 q8_transposed = false; // true: S8 [cols, rows] + BF16 [cols/32, rows] (TPU 8x128 tile-optimal)
        DType                orig_dtype    = DType::F32;
        PJRT_Buffer_Type     pjrt_dtype   = PJRT_Buffer_Type_F32;
        PJRT_Buffer*         device_buf   = nullptr;
        PJRT_Buffer*         scale_buf    = nullptr; // BF16 [rows, cols/q_group_size] when q_group_size > 0
        PJRT_Buffer*         adam_m_buf   = nullptr;
        PJRT_Buffer*         adam_v_buf   = nullptr;
    };

    struct WeightArgRef {
        std::string name;
        bool        is_scale = false;
    };

    struct CacheBank {
        ResolvedCacheSpec         spec;
        PJRT_Buffer_Type          pjrt_dtype = PJRT_Buffer_Type_F32;
        std::vector<PJRT_Buffer*> layer_bufs; // each [length, feature_dim] in HBM
        std::vector<int>          filled;
    };

    struct CacheSlotRef {
        std::string name;
        int         layer_idx = 0;
    };

    struct CompiledExecEntry {
        PJRT_LoadedExecutable*    executable = nullptr;
        std::string               mlir_source;
        std::vector<WeightArgRef> weight_args;
        std::vector<CacheSlotRef> cache_slots;
        int                       padded_seq_len    = 1;
        bool                      uses_last_idx_arg = false;
        int                       output_rows = 1;
        int                       output_cols = 0;
        bool                      output_is_dynamic_cache_rows = false;
        int                       dynamic_cache_cap            = 0;
    };

    struct CompiledDecodeLoopEntry {
        PJRT_LoadedExecutable*    executable = nullptr;
        std::string               mlir_source;
        std::vector<WeightArgRef> weight_args;
        std::vector<CacheSlotRef> cache_slots;
        int                       chunk_size = 64;
    };

    struct CompiledTrainEntry {
        PJRT_LoadedExecutable*   executable = nullptr;
        std::string              mlir_source;
        std::vector<std::string> weight_arg_names;     // all referenced weights
        std::vector<std::string> trainable_param_names; // subset actually updated
    };

    bool init_pjrt();
    void shutdown_pjrt();
    void clear_weights();
    void clear_caches();
    void clear_exec_cache();

    bool check_pjrt_error(PJRT_Error* err, const char* context) const;
    bool await_and_destroy_event(PJRT_Event* ev, const char* context) const;

    PJRT_Buffer* upload_buffer(const void*                 data,
                               PJRT_Buffer_Type            dtype,
                               const std::vector<int64_t>& dims) const;
    bool         download_buffer(PJRT_Buffer* buf, void* dst, size_t dst_bytes) const;
    bool         download_buffer_row_major(PJRT_Buffer*     buf,
                                           PJRT_Buffer_Type dtype,
                                           int64_t          rows,
                                           int64_t          cols,
                                           void*            dst,
                                           size_t           dst_bytes) const;
    void         destroy_buffer(PJRT_Buffer*& buf) const;
    size_t       buffer_on_device_bytes(PJRT_Buffer* buf) const;

    bool upload_weight_from_f32(const std::string&          name,
                                const std::vector<int64_t>& dims,
                                int                         rows,
                                int                         cols,
                                DType                       orig_dtype,
                                const std::vector<float>&   f32_data,
                                bool                        store_bf16);

    const WeightBuffer* find_weight(const std::string& name) const;
    int                 resolve_input_dim(const CompiledIR& compiled) const;

    CompiledExecEntry* get_or_compile_forward(const CompiledIR& compiled,
                                              int               seq_len,
                                              bool              is_token_mode,
                                              bool              greedy_argmax,
                                              bool              return_all_rows,
                                              bool              use_dynamic_last_idx = false);

    CompiledDecodeLoopEntry* get_or_compile_decode_loop(const CompiledIR& compiled,
                                                        int               chunk_size);

    CompiledTrainEntry* get_or_compile_train(const CompiledIR&  compiled,
                                             int                batch_or_seq,
                                             int                loss_mode, // 0=CE_batch, 1=CE_tokens, 2=MSE
                                             const TrainConfig& train_cfg,
                                             float              max_grad_norm);

    bool run_train_common(const CompiledIR&           compiled,
                          const void*                 x_data,
                          PJRT_Buffer_Type            x_dtype,
                          const std::vector<int64_t>& x_dims,
                          const void*                 y_data,
                          PJRT_Buffer_Type            y_dtype,
                          const std::vector<int64_t>& y_dims,
                          int                         n_items,
                          int                         loss_mode,
                          const TrainConfig&          train_cfg,
                          float                       max_grad_norm,
                          TrainMetrics&               out_metrics);

    bool sync_cpu_train_fallback(const CompiledIR& compiled);
    bool upload_updated_weights_from_cpu();

    void*           dl_handle_           = nullptr;
    const PJRT_Api* api_                 = nullptr;
    PJRT_Client*    client_              = nullptr;
    PJRT_Device*    device_              = nullptr;
    size_t          num_devices_         = 0;
    bool            pjrt_ready_             = false;
    bool            using_hardware_pjrt_    = false;
    bool            prefer_bf16_weights_    = false;
    bool            force_f32_weights_      = false;
    bool            use_bf16_kv_            = false;
    bool            q8_on_device_           = false;
    int             q8_transpose_mode_      = -1; // -1=auto (cols%256==0 on hw), 0=off, 1=force on
    bool            enable_prefill_buckets_ = false;
    bool            concat_parallel_weights_= false;
    int             decode_chunk_size_      = 64;
    std::string     loaded_plugin_path_;
    std::string     platform_name_;
    std::string     device_kind_;
    std::string     last_emitted_mlir_;

    ModelConfig                                           cfg_;
    std::unordered_map<std::string, WeightBuffer>         weights_;
    std::vector<std::string>                              weight_order_;
    std::unordered_map<std::string, CacheBank>            caches_;
    std::unordered_map<uint64_t, CompiledExecEntry>       exec_cache_;
    std::unordered_map<uint64_t, CompiledDecodeLoopEntry> decode_loop_cache_;
    std::unordered_map<uint64_t, CompiledTrainEntry>      train_cache_;
    uint64_t                                     weight_generation_ = 1;
    int                                          adam_step_         = 0;
    std::unique_ptr<Backend>                     cpu_train_fallback_;
    uint64_t                                     cpu_fallback_gen_  = 0;
};

} // namespace llmoo
