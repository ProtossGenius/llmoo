#pragma once

#include "llmoo/backend/backend.hpp"
#include "wgpu_hal.hpp"

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace llmoo {

// Raw in-memory tensor descriptor for zero-file-IO weight loading
// (ready for format-io ParsedModel wiring in Wave 2 / integrator).
struct WgpuRawTensorDesc {
    std::string          name;
    std::vector<int64_t> dims;
    DType                dtype  = DType::F32;
    const void*          data   = nullptr;
    size_t               nbytes = 0;
};

class WgpuBackend final : public Backend {
public:
    WgpuBackend();
    ~WgpuBackend() override;

    const char*        name() const override;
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

    bool load_pread_streaming(const io::PreadFn& pread,
                              size_t             total_size,
                              int                max_ctx,
                              ModelConfig&       out_cfg,
                              VocabData&         out_vocab,
                              TensorShapeMap&    out_weight_shapes,
                              const uint8_t*     tok_data  = nullptr,
                              size_t             tok_size  = 0,
                              const std::string& hint_path = "") override;

    // Configure max per-GPUBuffer weight shard byte limit (default 64 MiB, clamped to <= maxStorageBufferBindingSize/2)
    void   set_max_weight_shard_bytes(size_t max_bytes);
    size_t max_weight_shard_bytes() const noexcept;

    // Configure GPU-chained burst size for decode_greedy_steps_stream (0 = platform default: 1 native, 3 WASM)
    void   set_stream_burst_size(int k);

    // Upload raw in-memory tensor descriptors (F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K) to GPU
    bool load_raw_tensors(const ModelConfig&                    cfg,
                          const std::vector<WgpuRawTensorDesc>& tensors,
                          TensorShapeMap&                       out_weight_shapes);

    // Export all weights from GPU back to host F32 (dequantizing quantized weights if needed)
    bool read_all_weights_f32(
        std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>>& out) const;

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override;

    bool init_caches(const CompiledIR& compiled) override;
    void reset_caches() override;
    void truncate_caches(int n_past) override;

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

    bool decode_greedy_steps_stream(const CompiledIR&                   compiled,
                                    int32_t                             first_token,
                                    int                                 n_past,
                                    int                                 n_steps,
                                    int                                 eos_id,
                                    int                                 bos_id,
                                    bool                                stop_on_eos,
                                    const std::function<bool(int32_t)>& on_token) override;

    bool execute_ragged_paged(const CompiledIR&          compiled,
                              const RaggedBatchEnvelope& env,
                              PagedKvPool&               pool,
                              std::vector<float>&        out_seq_last_logits) override;

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override;

    bool execute_subgraph(const CompiledIR&                                          compiled,
                          int                                                        op_begin,
                          int                                                        op_end,
                          const std::vector<int32_t>&                                tokens,
                          int                                                        n_past,
                          const std::unordered_map<std::string, std::vector<float>>& in_slots,
                          std::unordered_map<std::string, std::vector<float>>&       out_slots) override;

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override;

    // Causal LM token-sequence training step on GPU (forward + cross-entropy + full backprop + AdamW/SGD)
    bool train_step_tokens(const CompiledIR&           compiled,
                           const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& targets,
                           const TrainConfig&          train_cfg,
                           TrainMetrics&               out_metrics,
                           float                       max_grad_norm = 0.0f) override;

    // MSE regression training step on GPU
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

    // Direct access to underlying HAL (useful for testing/diagnostics)
    wgpu_hal::WgpuHal&       hal() noexcept;
    const wgpu_hal::WgpuHal& hal() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llmoo
