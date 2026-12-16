#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

enum class DType : uint8_t {
    F32,
    F16,
    BF16,
    I64,
    Q8_0,
    Q4_0,
    Q4_K,
    Q6_K,
    IQ4_XS,
    UNKNOWN,
};

constexpr uint32_t dtype_bit(DType dtype) noexcept {
    return 1u << static_cast<uint32_t>(dtype);
}

constexpr bool dtype_is_quantized(DType dtype) noexcept {
    return dtype == DType::Q8_0 || dtype == DType::Q4_0 ||
           dtype == DType::Q4_K || dtype == DType::Q6_K ||
           dtype == DType::IQ4_XS;
}

constexpr size_t dtype_size_bytes(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:     return 4;
        case DType::F16:     return 2;
        case DType::BF16:    return 2;
        case DType::I64:     return 8;
        case DType::Q8_0:    return 1; // 约 1.0625 B/elem (34B / 32)
        case DType::Q4_0:    return 1; // 约 0.5625 B/elem (18B / 32)
        case DType::Q4_K:    return 1;
        case DType::Q6_K:    return 1;
        case DType::IQ4_XS:  return 1;
        case DType::UNKNOWN: return 4;
    }
    return 4;
}

constexpr const char* dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:     return "F32";
        case DType::F16:     return "F16";
        case DType::BF16:    return "BF16";
        case DType::I64:     return "I64";
        case DType::Q8_0:    return "Q8_0";
        case DType::Q4_0:    return "Q4_0";
        case DType::Q4_K:    return "Q4_K";
        case DType::Q6_K:    return "Q6_K";
        case DType::IQ4_XS:  return "IQ4_XS";
        case DType::UNKNOWN: return "UNKNOWN";
    }
    return "UNKNOWN";
}

enum class InitType : uint8_t {
    Zeros,
    Ones,
    HeNormal,
    XavierUniform,
    Normal,
};

enum class OptimizerType : uint8_t {
    AdamW,
    SGD,
};

struct TensorShape {
    // GGML / llmoo convention for 2D linear weights: [in_features, out_features]
    // For 1D tensors (bias / norm): [dim, 1]
    std::vector<int64_t> dims;
    DType                dtype = DType::F32; // 权重实际存储/量化格式（供 IR 量化感知融合与后端路由使用）

    int64_t in_features() const noexcept {
        return dims.empty() ? 0 : dims[0];
    }

    int64_t out_features() const noexcept {
        if (dims.size() >= 2) return dims[1];
        if (dims.size() == 1) return dims[0];
        return 0;
    }

    int64_t numel() const noexcept {
        if (dims.empty()) return 0;
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        return n;
    }
};

using TensorShapeMap = std::unordered_map<std::string, TensorShape>;

struct ParamSpec {
    std::string          name;
    std::vector<int64_t> shape; // [in_features, out_features] or [dim]
    DType                dtype     = DType::F32;
    InitType             init      = InitType::HeNormal;
    bool                 trainable = true;
};

struct ModelConfig {
    std::string arch;
    int         input_dim = 0; // For continuous feature models (e.g. MNIST: 784)
    int         n_embd    = 0;
    int         n_ff      = 0;
    int         n_layer   = 0;
    int         n_head    = 0;
    int         n_head_kv = 0;
    int         n_vocab   = 0; // Vocab size for LLM, or num_classes for classifiers
    int         n_ctx     = 512;
    float       rms_eps   = 1e-6f;
    float       rope_base = 1000000.0f;
    int         bos_id    = 151643;
    int         eos_id    = 151645;
    std::vector<int> eos_ids;

    // 混合架构 / Qwen4 (Gated DeltaNet + QSA + Hyper-Connection + PLE + Sparse MoE) 扩展配置
    int                      head_dim                        = 0;     // 显式 head_dim（0 => n_embd / n_head）
    float                    partial_rotary_factor           = 1.0f;  // Qwen4 = 0.25 (64/256)
    int                      full_attention_interval         = 0;     // Qwen4 = 4
    std::vector<std::string> layer_types;                             // "linear_attention" | "full_attention"
    int                      linear_conv_kernel_dim          = 4;
    int                      linear_num_key_heads            = 0;
    int                      linear_key_head_dim             = 0;
    int                      linear_num_value_heads          = 0;
    int                      linear_value_head_dim           = 0;
    int                      indexer_budget                  = 0;     // QSA 稀疏预算（2048）
    int                      indexer_compress_ratio          = 4;     // QSA 压缩块大小（4）
    int                      indexer_head_dim                = 0;     // 128
    int                      indexer_n_heads                 = 0;     // 4
    int                      indexer_kv_heads                = 0;     // 1
    int                      hc_count                        = 1;     // Hyper-Connection 流数（4）
    int                      hc_lowrank                      = 0;     // 256
    int                      num_experts                     = 0;     // 256
    int                      num_experts_per_tok             = 0;     // 8
    int                      moe_intermediate_size           = 0;     // 512
    int                      shared_expert_intermediate_size = 0;     // 512
    bool                     norm_topk_prob                  = true;
    std::vector<int>         ple_layer_ids;                           // 1-indexed，如 [2] => layer_idx=1
    int                      ple_embed_dim                   = 0;     // 2048
    int                      ple_conv_kernel_size            = 4;
    int                      ngram_size                      = 3;
    int                      heads_per_ngram                 = 8;
    int                      ngram_vocab_size_base           = 10000000;
    int                      make_ngram_vocab_size_divisible_by = 512;
    int                      split_ngram_parts               = 128;
    int                      ple_seed                        = 1234;
    bool                     tie_word_embeddings             = false;
    std::string              output_gate_type                = "sigmoid";
};

struct VocabData {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<float>       scores;
    std::vector<int32_t>     token_types;
    int                      bos_id = 151643;
    int                      eos_id = 151645;
};

struct TrainConfig {
    int           epochs       = 10;
    int           batch_size   = 64;
    float         lr           = 1e-3f;
    float         weight_decay = 1e-4f;
    float         beta1        = 0.9f;
    float         beta2        = 0.999f;
    float         eps          = 1e-8f;
    OptimizerType optimizer    = OptimizerType::AdamW;
    bool          shuffle      = true;
    uint64_t      seed         = 42;
};

struct TrainMetrics {
    double loss     = 0.0;
    double accuracy = 0.0;
    int    correct  = 0;
    int    total    = 0;
};

struct DatasetView {
    const float*   features    = nullptr; // row-major [n_samples, feature_dim]
    const int32_t* labels      = nullptr; // [n_samples], class index in [0, n_classes)
    int            n_samples   = 0;
    int            feature_dim = 0;
};

using EpochCallback = std::function<void(int epoch, const TrainMetrics& train_m, const TrainMetrics* val_m, double elapsed_ms)>;

} // namespace llmoo
