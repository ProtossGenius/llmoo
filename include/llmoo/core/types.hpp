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
};

constexpr size_t dtype_size_bytes(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32: return 4;
        case DType::F16: return 2;
    }
    return 4;
}

constexpr const char* dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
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
