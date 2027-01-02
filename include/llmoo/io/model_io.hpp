#pragma once

#include "llmoo/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace llmoo::io {

#define LLMOO_HAS_STREAM_PREAD 1

enum class ModelFileFormat : uint8_t { Auto = 0, GGUF, Safetensors, Llama2C, LlmooNative };

ModelFileFormat parse_model_format(const std::string& s); // "auto"|"gguf"|"safetensors"|"llama2c"|"bin"|"llmoo"
const char*     model_format_name(ModelFileFormat fmt);
const char*     model_format_extension(ModelFileFormat fmt);
ModelFileFormat detect_model_format_from_bytes(const uint8_t* data, size_t size, const std::string& hint_path = "");
ModelFileFormat detect_model_format_from_path(const std::string& path);

struct MlxAffineQuantMeta {
    bool                 enabled     = false;
    int                  bits        = 8;           // 4 or 8
    int                  group_size  = 64;          // e.g. 32, 64, 128
    DType                scale_dtype = DType::BF16; // F16, BF16, or F32
    std::vector<uint8_t> scales;                    // [out_features, in_features / group_size]
    std::vector<uint8_t> biases;                    // [out_features, in_features / group_size]
};

struct Fp8QuantMeta {
    bool                  enabled    = false;
    bool                  is_e5m2    = false;
    int                   scale_rows = 1;
    int                   scale_cols = 1;
    int                   blk_r      = 1;
    int                   blk_c      = 1;
    std::vector<uint16_t> scale_f16; // compact FP16 weight_scale_inv table
};

struct RawTensorData {
    std::string          name;
    std::vector<int64_t> dims;  // llmoo convention: 2D linear [in_features, out_features], 1D [dim]
    DType                dtype = DType::F32;
    std::vector<uint8_t> bytes; // raw encoded payload matching dtype (for MLX affine: packed U32 qs; for FP8: raw 1B FP8)
    MlxAffineQuantMeta   mlx_affine;
    Fp8QuantMeta         fp8_quant;
};

struct ParsedModel {
    ModelFileFormat            format = ModelFileFormat::GGUF;
    ModelConfig                cfg;
    VocabData                  vocab;
    TensorShapeMap             weight_shapes;
    std::vector<RawTensorData> tensors;
};

using TensorStreamCallback = std::function<bool(RawTensorData&&)>;

struct LoraLoadSpec {
    std::string path;
    float       strength = 1.0f;
};

// ============================================================================
// .oom-Schema-Driven Weight Load Hints (Zero Hardcoded Model/Tensor Heuristics)
// ============================================================================
enum class WeightLayoutHint : uint8_t {
    Auto = 0,
    Plain,            // Keep Safetensors shape (reversed to llmoo dims) with no conv transpose / flatten
    Rank1Flatten,     // 1D weight in .oom: if Safetensors is >= 2D (e.g. [1,6,D]), flatten to 1D
    Rank2FlattenND,   // 2D weight in .oom: if Safetensors is >= 3D (e.g. patchify conv), flatten [O, C*...] -> [C*..., O]
    Conv1D,           // PyTorch Conv1d [O, I, K] -> llmoo channels-last [I, K, O]
    ConvTranspose1D,  // PyTorch ConvTranspose1d [I, O, K] -> llmoo channels-last [I, K, O]
    Conv2D,           // PyTorch Conv2d [O, I, kH, kW] -> llmoo channels-last [I, kW, kH, O]
    Conv3D,           // PyTorch Conv3d [O, I, kT, kH, kW] -> llmoo channels-last [I, kW, kH, kT, O]
};

struct WeightPatternRule {
    std::string              pattern;         // e.g. "decoder.ups.{l}.0.weight" ({ident} matches [0-9]+)
    WeightLayoutHint         layout         = WeightLayoutHint::Auto;
    int                      declared_rank  = 0;
    bool                     is_optional    = false;
    std::vector<std::string> dim_cfg_keys;    // optional cfg key per llmoo dim ("" if none)
};

struct LayerCountRule {
    std::string prefix_before_idx; // e.g. "decoder.transformer_blocks."
    std::string cfg_key;           // e.g. "n_layer"
};

struct WeightLoadHints {
    std::string                    arch_name;
    bool                           preserve_raw_names = false;
    std::vector<WeightPatternRule> rules;
    std::vector<LayerCountRule>    layer_rules;

    bool           empty() const noexcept { return rules.empty() && layer_rules.empty() && arch_name.empty(); }
    nlohmann::json to_json() const;
    static WeightLoadHints from_json(const nlohmann::json& j);
    void           merge_from(const WeightLoadHints& other);
};

// Low-peak-RAM streaming loader: reads and emits one tensor (or MLX affine triplet) at a time.
bool load_model_file_streaming(const std::string&          path,
                               int                         max_ctx,
                               ModelConfig&                out_cfg,
                               VocabData&                  out_vocab,
                               TensorShapeMap&             out_weight_shapes,
                               const TensorStreamCallback& on_tensor,
                               std::string*                err            = nullptr,
                               const std::string&          tokenizer_path = "",
                               const WeightLoadHints*      hints          = nullptr);

// Streaming loader with on-the-fly IEEE-754 FP32 LoRA weight merging (W += strength * (alpha / rank) * B @ A)
bool load_model_file_streaming_with_lora(const std::string&               path,
                                         int                              max_ctx,
                                         const std::vector<LoraLoadSpec>& loras,
                                         ModelConfig&                     out_cfg,
                                         VocabData&                       out_vocab,
                                         TensorShapeMap&                  out_weight_shapes,
                                         const TensorStreamCallback&      on_tensor,
                                         std::string*                     err            = nullptr,
                                         const std::string&               tokenizer_path = "",
                                         const WeightLoadHints*           hints          = nullptr);

bool load_model_file(const std::string&     path,
                     int                    max_ctx,
                     ParsedModel&           out,
                     std::string*           err            = nullptr,
                     const std::string&     tokenizer_path = "",
                     const WeightLoadHints* hints          = nullptr);

bool load_model_file_with_lora(const std::string&               path,
                               int                              max_ctx,
                               const std::vector<LoraLoadSpec>& loras,
                               ParsedModel&                     out,
                               std::string*                     err            = nullptr,
                               const std::string&               tokenizer_path = "",
                               const WeightLoadHints*           hints          = nullptr);

bool load_model_memory(const uint8_t*         data,
                       size_t                 size,
                       int                    max_ctx,
                       ParsedModel&           out,
                       std::string*           err       = nullptr,
                       const uint8_t*         tok_data  = nullptr,
                       size_t                 tok_size  = 0,
                       const std::string&     hint_path = "",
                       const WeightLoadHints* hints     = nullptr);

// Fast header-only metadata & tensor directory inspection (reads only header + metadata + tensor descriptors,
// leaving RawTensorData::bytes empty so inspecting 500MB+ GGUF/Safetensors/Llama2C/LlmooNative takes < 5ms and ~0 MB RAM)
bool inspect_model_metadata_file(const std::string& path,
                                 ParsedModel&       out_meta,
                                 std::string*       err           = nullptr,
                                 bool               include_vocab = false);

bool inspect_model_metadata_memory(const uint8_t*     data,
                                   size_t             size,
                                   ParsedModel&       out_meta,
                                   std::string*       err       = nullptr,
                                   const std::string& hint_path = "");

// Random-access streaming pread callback (for browser File.slice / HTTP Range / virtual FS without full RAM buffering)
using PreadFn = std::function<bool(size_t offset, uint8_t* dst, size_t nbytes)>;

bool inspect_model_metadata_pread(const PreadFn&     pread,
                                  size_t             total_size,
                                  ParsedModel&       out_meta,
                                  std::string*       err       = nullptr,
                                  const std::string& hint_path = "");

bool load_model_pread(const PreadFn&         pread,
                      size_t                 total_size,
                      int                    max_ctx,
                      ParsedModel&           out,
                      std::string*           err       = nullptr,
                      const uint8_t*         tok_data  = nullptr,
                      size_t                 tok_size  = 0,
                      const std::string&     hint_path = "",
                      const WeightLoadHints* hints     = nullptr);

// Zero-duplicate-copy streaming pread loader: reads and emits one tensor at a time directly to consumer.
bool load_model_pread_streaming(const PreadFn&              pread,
                                size_t                      total_size,
                                int                         max_ctx,
                                ModelConfig&                out_cfg,
                                VocabData&                  out_vocab,
                                TensorShapeMap&             out_weight_shapes,
                                const TensorStreamCallback& on_tensor,
                                std::string*                err       = nullptr,
                                const uint8_t*              tok_data  = nullptr,
                                size_t                      tok_size  = 0,
                                const std::string&          hint_path = "",
                                const WeightLoadHints*      hints     = nullptr);

struct ExportTensorF32 {
    std::string          name;
    std::vector<int64_t> dims;
    std::vector<float>   data;
};

bool save_model_memory(ModelFileFormat                     fmt,
                       const ModelConfig&                  cfg,
                       const VocabData&                    vocab,
                       const std::vector<ExportTensorF32>& tensors,
                       std::vector<uint8_t>&               out_bytes,
                       std::string*                        err = nullptr);

bool save_model_file(const std::string&                  path,
                     ModelFileFormat                     fmt,
                     const ModelConfig&                  cfg,
                     const VocabData&                    vocab,
                     const std::vector<ExportTensorF32>& tensors,
                     std::string*                        err = nullptr);

// Decode any supported RawTensorData (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q4_K/Q6_K) into contiguous F32 floats
bool decode_tensor_f32(const RawTensorData& t, std::vector<float>& out, std::string* err = nullptr);

} // namespace llmoo::io
