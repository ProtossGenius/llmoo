// FILE_PATH: /home/fakename/workspace/llmoo/include/llmoo/core/types.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <regex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace llmoo {

enum class DType : uint8_t {
    F32,
    F16,
    BF16,
    I32,
    I64,
    Q8_0,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_XS,
    Q2_K,
    Q3_K,
    IQ4_NL,
    UNKNOWN,
};

constexpr uint32_t dtype_bit(DType dtype) noexcept {
    return 1u << static_cast<uint32_t>(dtype);
}

constexpr bool dtype_is_quantized(DType dtype) noexcept {
    return dtype == DType::Q8_0 || dtype == DType::Q4_0 ||
           dtype == DType::Q4_1 || dtype == DType::Q5_0 ||
           dtype == DType::Q5_1 || dtype == DType::Q2_K ||
           dtype == DType::Q3_K || dtype == DType::Q4_K ||
           dtype == DType::Q5_K || dtype == DType::Q6_K ||
           dtype == DType::IQ4_NL || dtype == DType::IQ4_XS;
}

constexpr size_t dtype_block_elems(DType dtype) noexcept {
    switch (dtype) {
        case DType::Q8_0:
        case DType::Q4_0:
        case DType::Q4_1:
        case DType::Q5_0:
        case DType::Q5_1:
        case DType::IQ4_NL: return 32;
        case DType::Q2_K:
        case DType::Q3_K:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::IQ4_XS: return 256;
        default:            return 1;
    }
}

constexpr size_t dtype_block_bytes(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:     return 4;
        case DType::F16:     return 2;
        case DType::BF16:    return 2;
        case DType::I32:     return 4;
        case DType::I64:     return 8;
        case DType::Q8_0:    return 34;  // 2B f16 scale + 32B int8
        case DType::Q4_0:    return 18;  // 2B f16 scale + 16B 4-bit
        case DType::Q4_1:    return 20;  // 4B (d, m) + 16B 4-bit
        case DType::Q5_0:    return 22;  // 2B scale + 4B qh + 16B qs
        case DType::Q5_1:    return 24;  // 4B (d, m) + 4B qh + 16B qs
        case DType::Q2_K:    return 84;  // 256-elem Q2_K super-block (16B scales + 64B qs + 4B d/dmin)
        case DType::Q3_K:    return 110; // 256-elem Q3_K super-block (32B hmask + 64B qs + 12B scales + 2B d)
        case DType::Q4_K:    return 144; // 256-elem Q4_K super-block
        case DType::Q5_K:    return 176; // 256-elem Q5_K super-block
        case DType::Q6_K:    return 210; // 256-elem Q6_K super-block
        case DType::IQ4_NL:  return 18;  // 2B f16 scale + 16B non-linear 4-bit
        case DType::IQ4_XS:  return 136; // 256-elem IQ4_XS super-block
        case DType::UNKNOWN: return 4;
    }
    return 4;
}

constexpr size_t dtype_nbytes(DType dtype, size_t n_elems) noexcept {
    if (n_elems == 0) return 0;
    const size_t blk_e = dtype_block_elems(dtype);
    const size_t blk_b = dtype_block_bytes(dtype);
    return ((n_elems + blk_e - 1) / blk_e) * blk_b;
}

constexpr size_t dtype_size_bytes(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:     return 4;
        case DType::F16:     return 2;
        case DType::BF16:    return 2;
        case DType::I32:     return 4;
        case DType::I64:     return 8;
        case DType::Q8_0:    return 1;
        case DType::Q4_0:    return 1;
        case DType::Q4_1:    return 1;
        case DType::Q5_0:    return 1;
        case DType::Q5_1:    return 1;
        case DType::Q2_K:    return 1;
        case DType::Q3_K:    return 1;
        case DType::Q4_K:    return 1;
        case DType::Q5_K:    return 1;
        case DType::Q6_K:    return 1;
        case DType::IQ4_NL:  return 1;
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
        case DType::I32:     return "I32";
        case DType::I64:     return "I64";
        case DType::Q8_0:    return "Q8_0";
        case DType::Q4_0:    return "Q4_0";
        case DType::Q4_1:    return "Q4_1";
        case DType::Q5_0:    return "Q5_0";
        case DType::Q5_1:    return "Q5_1";
        case DType::Q2_K:    return "Q2_K";
        case DType::Q3_K:    return "Q3_K";
        case DType::Q4_K:    return "Q4_K";
        case DType::Q5_K:    return "Q5_K";
        case DType::Q6_K:    return "Q6_K";
        case DType::IQ4_NL:  return "IQ4_NL";
        case DType::IQ4_XS:  return "IQ4_XS";
        case DType::UNKNOWN: return "UNKNOWN";
    }
    return "UNKNOWN";
}

enum class InitType : uint8_t {
    Zeros,
    Ones,
    HeNormal,
    HeUniform,
    XavierUniform,
    XavierNormal,
    Normal,
    Uniform,
};

enum class OptimizerType : uint8_t {
    AdamW,
    SGD,
};

// 模型文件备份策略（初始化加载已有模型、保存覆盖以及训练节点 checkpoint 时生效）
struct BackupPolicy {
    bool                               save_latest      = false; // 训练结束时保存最新节点数据
    bool                               save_best        = false; // 验证集（无验证集时取训练集）loss 最优时保存最优节点数据
    bool                               save_every_epoch = false; // 每轮结束时备份该轮节点数据
    std::function<std::string(int)>    filename_fn;              // 自定义备份文件名规则：入参为轮次数（0 表示 init 预备份），出参为文件名/路径

    static BackupPolicy none() noexcept { return BackupPolicy{}; }
    static BackupPolicy latest() {
        BackupPolicy p;
        p.save_latest = true;
        return p;
    }
    static BackupPolicy best_and_latest() {
        BackupPolicy p;
        p.save_best   = true;
        p.save_latest = true;
        return p;
    }
    static BackupPolicy every_epoch(std::function<std::string(int)> fn = nullptr) {
        BackupPolicy p;
        p.save_every_epoch = true;
        p.filename_fn      = std::move(fn);
        return p;
    }

    bool enabled() const noexcept {
        return save_latest || save_best || save_every_epoch || static_cast<bool>(filename_fn);
    }
};

struct TensorShape {
    // GGUF / llmoo convention for 2D linear weights: [in_features, out_features]
    // For 1D tensors (bias / norm): [dim, 1]
    std::vector<int64_t> dims;
    DType                dtype         = DType::F32; // 权重实际存储/量化格式（供 IR 量化感知融合与后端路由使用）
    size_t               storage_bytes = 0;          // 精确实际字节占用（含 scales/biases；0 时按 dtype_nbytes 推导）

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

    size_t byte_size() const noexcept {
        if (storage_bytes > 0) return storage_bytes;
        const int64_t n = numel();
        return (n > 0) ? dtype_nbytes(dtype, static_cast<size_t>(n)) : 0;
    }
};

using TensorShapeMap = std::unordered_map<std::string, TensorShape>;

// 已解析具体维度的参数规格（供后端 init_empty 分配与初始化权重）
struct ParamSpec {
    std::string          name;
    std::vector<int64_t> shape; // [in_features, out_features] or [dim]
    DType                dtype     = DType::F32;
    InitType             init      = InitType::HeNormal;
    bool                 trainable = true;
};

// 外部传入的声明式参数描述（不硬编码维度，而是引用 ModelConfig 中的配置键名）
struct ParamDesc {
    std::string              name;
    std::vector<std::string> shape_keys; // 例如 {"in_dim", "hidden1"} 或 {"hidden1"}
    InitType                 init      = InitType::HeNormal;
    DType                    dtype     = DType::F32;
    bool                     trainable = true;
};

using ModelSpec = std::vector<ParamDesc>;

// 动态模型配置：基于 nlohmann::json 管理全部超参数，彻底去除硬编码字段
struct ModelConfig {
    std::string    arch;
    nlohmann::json data = nlohmann::json::object();

    template <typename T>
    ModelConfig& set(const std::string& key, const T& value) {
        if (!data.is_object()) data = nlohmann::json::object();
        if (key == "arch" || key == "general.architecture") {
            if constexpr (std::is_convertible_v<T, std::string>) {
                arch = std::string(value);
            }
        }
        data[key] = value;
        return *this;
    }

    bool has(const std::string& key) const {
        if (key == "arch") {
            return !arch.empty() || (data.is_object() && data.contains(key) && !data.at(key).is_null());
        }
        return data.is_object() && data.contains(key) && !data.at(key).is_null();
    }

    bool contains(const std::string& key) const { return has(key); }

    template <typename T>
    bool try_get(const std::string& key, T& out) const {
        if (!data.is_object()) return false;
        auto it = data.find(key);
        if (it == data.end() || it->is_null()) return false;
        try {
            out = it->get<T>();
            return true;
        } catch (...) {
            return false;
        }
    }

    // 严格读取：缺少键或类型不兼容时抛出异常
    template <typename T>
    T get(const std::string& key) const {
        T out{};
        if (!try_get<T>(key, out)) {
            throw std::runtime_error("ModelConfig missing or invalid key: '" + key + "'");
        }
        return out;
    }

    template <typename T>
    T get_or(const std::string& key, const T& default_value) const {
        T out{};
        return try_get<T>(key, out) ? out : default_value;
    }

    template <typename T>
    T get_any_or(std::initializer_list<const char*> keys, const T& default_value) const {
        T out{};
        for (const char* k : keys) {
            if (k && try_get<T>(k, out)) return out;
        }
        return default_value;
    }

    int         get_int(const std::string& key, int def = 0) const { return get_or<int>(key, def); }
    int64_t     get_i64(const std::string& key, int64_t def = 0) const { return get_or<int64_t>(key, def); }
    float       get_float(const std::string& key, float def = 0.0f) const { return get_or<float>(key, def); }
    double      get_double(const std::string& key, double def = 0.0) const { return get_or<double>(key, def); }
    bool        get_bool(const std::string& key, bool def = false) const { return get_or<bool>(key, def); }
    std::string get_str(const std::string& key, const std::string& def = "") const { return get_or<std::string>(key, def); }

    std::vector<int> get_int_vec(const std::string& key) const {
        std::vector<int> out;
        try_get<std::vector<int>>(key, out);
        return out;
    }

    std::vector<std::string> get_str_vec(const std::string& key) const {
        std::vector<std::string> out;
        try_get<std::vector<std::string>>(key, out);
        return out;
    }

    void erase(const std::string& key) {
        if (data.is_object()) data.erase(key);
    }

    void clear() {
        arch.clear();
        data = nlohmann::json::object();
    }

    void merge_from(const ModelConfig& other, bool overwrite = true) {
        if (!other.arch.empty() && (overwrite || arch.empty())) {
            arch = other.arch;
        }
        merge_json(other.data, overwrite);
    }

    void merge_json(const nlohmann::json& j, bool overwrite = true) {
        if (!j.is_object()) return;
        if (!data.is_object()) data = nlohmann::json::object();
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (overwrite || !data.contains(it.key()) || data.at(it.key()).is_null()) {
                data[it.key()] = it.value();
            }
        }
        if (arch.empty() && data.contains("arch") && data.at("arch").is_string()) {
            arch = data.at("arch").get<std::string>();
        }
    }

    std::string to_json(int indent = -1) const {
        nlohmann::json out = data.is_object() ? data : nlohmann::json::object();
        if (!arch.empty()) out["arch"] = arch;
        return out.dump(indent);
    }

    static ModelConfig from_json(const nlohmann::json& j) {
        ModelConfig cfg;
        if (j.is_object()) {
            cfg.data = j;
            if (j.contains("arch") && j.at("arch").is_string()) {
                cfg.arch = j.at("arch").get<std::string>();
            } else if (j.contains("general.architecture") && j.at("general.architecture").is_string()) {
                cfg.arch = j.at("general.architecture").get<std::string>();
            }
        }
        return cfg;
    }

    static ModelConfig parse_json(const std::string& text) {
        return from_json(nlohmann::json::parse(text));
    }

    const nlohmann::json& raw() const noexcept { return data; }
    nlohmann::json&       raw() noexcept { return data; }
};

// 将 GGUF 原始 KV 键名动态归一化到 ModelConfig 常用短键（保留全部原始自定义键）
inline void normalize_gguf_config(ModelConfig& cfg, int max_ctx_padded = 0) {
    if (!cfg.data.is_object()) cfg.data = nlohmann::json::object();
    if (cfg.arch.empty()) {
        cfg.arch = cfg.get_str("general.architecture", "qwen2");
    }
    cfg.data["arch"] = cfg.arch;

    // 1. 剥离 "<arch>." 前缀写入短键（例如 "mnist_mlp.in_dim" -> "in_dim"）
    const std::string prefix = cfg.arch + ".";
    nlohmann::json extra = nlohmann::json::object();
    for (auto it = cfg.data.begin(); it != cfg.data.end(); ++it) {
        if (it.key().rfind(prefix, 0) == 0) {
            std::string short_k = it.key().substr(prefix.size());
            if (!short_k.empty() && !cfg.data.contains(short_k)) {
                extra[short_k] = it.value();
            }
        }
    }
    for (auto it = extra.begin(); it != extra.end(); ++it) {
        cfg.data[it.key()] = it.value();
    }

    // 2. 若 GGUF 内嵌了完整 JSON 配置（由 llmoo::save_gguf 写入），先合并展开
    if (cfg.data.contains("llmoo.config_json") && cfg.data.at("llmoo.config_json").is_string()) {
        try {
            auto parsed = nlohmann::json::parse(cfg.data.at("llmoo.config_json").get<std::string>());
            cfg.merge_json(parsed, /*overwrite=*/false);
        } catch (...) {
        }
    }

    // 3. 标准 GGUF 键 -> llmoo 通用短键映射（仅在目标短键尚不存在时填充）
    auto alias = [&](const char* canonical, std::initializer_list<const char*> candidates) {
        if (cfg.has(canonical)) return;
        for (const char* k : candidates) {
            if (cfg.data.contains(k) && !cfg.data.at(k).is_null()) {
                cfg.data[canonical] = cfg.data.at(k);
                return;
            }
        }
    };
    alias("n_embd",         {"embedding_length"});
    alias("n_ff",           {"feed_forward_length"});
    alias("n_layer",        {"block_count"});
    alias("n_head",         {"attention.head_count"});
    alias("n_head_kv",      {"attention.head_count_kv"});
    alias("head_dim",       {"attention.key_length"});
    alias("n_vocab",        {"vocab_size"});
    alias("rms_eps",        {"attention.layer_norm_rms_epsilon"});
    alias("rope_base",      {"rope.freq_base"});
    alias("sliding_window", {"attention.sliding_window"});
    alias("bos_id",         {"tokenizer.ggml.bos_token_id"});
    alias("eos_id",         {"tokenizer.ggml.eos_token_id"});

    if (max_ctx_padded > 0) {
        cfg.set("n_ctx", max_ctx_padded);
    } else if (!cfg.has("n_ctx")) {
        cfg.set("n_ctx", 512);
    }
    if (!cfg.has("rms_eps"))   cfg.set("rms_eps", 1e-6f);
    if (!cfg.has("rope_base")) cfg.set("rope_base", 10000.0f);
    const int n_vocab_val = cfg.get_int("n_vocab", 0);
    if (!cfg.has("bos_id")) {
        cfg.set("bos_id", -1);
    } else if (n_vocab_val > 0 && cfg.get_int("bos_id", -1) >= n_vocab_val) {
        cfg.set("bos_id", -1);
    }
    if (!cfg.has("eos_id")) {
        cfg.set("eos_id", -1);
    } else if (n_vocab_val > 0 && cfg.get_int("eos_id", -1) >= n_vocab_val) {
        cfg.set("eos_id", -1);
    }

    // Populate eos_ids with eos_id + eot_token_id (e.g., Muse-Glimmer <|eot|>=200008, Llama <|eot_id|>)
    if (!cfg.has("eos_ids")) {
        std::vector<int> eos_ids;
        const int eid = cfg.get_int("eos_id", -1);
        if (eid >= 0) eos_ids.push_back(eid);
        const int eot = cfg.get_int("tokenizer.ggml.eot_token_id", -1);
        if (eot >= 0 && (n_vocab_val <= 0 || eot < n_vocab_val) &&
            std::find(eos_ids.begin(), eos_ids.end(), eot) == eos_ids.end()) {
            eos_ids.push_back(eot);
        }
        if (!eos_ids.empty()) {
            cfg.set("eos_ids", eos_ids);
        }
    }
}

// 将 HuggingFace config.json 动态载入并归一化到 ModelConfig
inline void normalize_hf_config(ModelConfig& cfg, const nlohmann::json& root, int max_ctx_padded = 0) {
    cfg.clear();
    if (!root.is_object()) return;

    const nlohmann::json& tc = (root.contains("text_config") && root.at("text_config").is_object())
                                   ? root.at("text_config")
                                   : root;

    // 保留全部原始字段（先 root 后 text_config 覆盖）
    cfg.merge_json(root, true);
    if (&tc != &root) {
        cfg.merge_json(tc, true);
    }

    std::string arch;
    if (root.contains("model_type") && root.at("model_type").is_string()) {
        arch = root.at("model_type").get<std::string>();
    }
    if (arch.empty() && tc.contains("model_type") && tc.at("model_type").is_string()) {
        arch = tc.at("model_type").get<std::string>();
    }
    if (arch == "qwen4_moe_text") arch = "qwen4_moe";
    cfg.arch = arch;
    cfg.data["arch"] = arch;

    auto alias = [&](const char* canonical, std::initializer_list<const char*> candidates) {
        if (cfg.has(canonical)) return;
        for (const char* k : candidates) {
            if (tc.contains(k) && !tc.at(k).is_null()) {
                cfg.data[canonical] = tc.at(k);
                return;
            }
            if (root.contains(k) && !root.at(k).is_null()) {
                cfg.data[canonical] = root.at(k);
                return;
            }
        }
    };
    alias("n_embd",    {"hidden_size"});
    alias("n_ff",      {"intermediate_size"});
    alias("n_layer",   {"num_hidden_layers"});
    alias("n_head",    {"num_attention_heads"});
    alias("n_head_kv", {"num_key_value_heads"});
    alias("head_dim",  {"head_dim"});
    alias("n_vocab",   {"vocab_size"});
    alias("rms_eps",   {"rms_norm_eps"});
    alias("bos_id",    {"bos_token_id"});
    alias("eos_id",    {"eos_token_id"});
    alias("ple_seed",  {"seed"});

    if (tc.contains("rope_parameters") && tc.at("rope_parameters").is_object()) {
        const auto& rp = tc.at("rope_parameters");
        if (rp.contains("rope_theta") && !rp.at("rope_theta").is_null()) {
            cfg.data["rope_base"] = rp.at("rope_theta");
        }
        if (rp.contains("partial_rotary_factor") && !rp.at("partial_rotary_factor").is_null()) {
            cfg.data["partial_rotary_factor"] = rp.at("partial_rotary_factor");
        }
    }
    alias("rope_base", {"rope_theta"});

    // eos_ids 兼容标量或数组
    std::vector<int> eos_ids;
    if (root.contains("eos_token_id")) {
        const auto& e = root.at("eos_token_id");
        if (e.is_array()) {
            for (const auto& v : e) {
                if (v.is_number_integer()) eos_ids.push_back(v.get<int>());
            }
        } else if (e.is_number_integer()) {
            eos_ids.push_back(e.get<int>());
        }
    }
    if (eos_ids.empty() && cfg.has("eos_id")) {
        eos_ids.push_back(cfg.get_int("eos_id"));
    }
    cfg.set("eos_ids", eos_ids);

    if (max_ctx_padded > 0) {
        cfg.set("n_ctx", max_ctx_padded);
    } else if (!cfg.has("n_ctx")) {
        cfg.set("n_ctx", 512);
    }
}

struct VocabData {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<float>       scores;
    std::vector<int32_t>     token_types;
    int                      bos_id               = 151643;
    int                      eos_id               = 151645;
    bool                     add_bos              = false;
    bool                     has_add_bos          = false;
    bool                     add_space_prefix     = true;
    bool                     has_add_space_prefix = false;
};

// 权重冻结规则：支持多个正则表达式与反选（invert=true 时仅训练匹配项）
struct WeightFreezeConfig {
    std::vector<std::string> patterns;       // 正则表达式列表，任一命中即视为 matched
    bool                     invert = false; // false: 命中即冻结；true: 未命中即冻结

    bool empty() const noexcept { return patterns.empty(); }
};

inline bool is_weight_frozen(const std::string& name, const WeightFreezeConfig& cfg) {
    if (cfg.patterns.empty()) return false;
    bool matched = false;
    for (const auto& pat : cfg.patterns) {
        if (pat.empty()) continue;
        try {
            if (std::regex_search(name, std::regex(pat))) {
                matched = true;
                break;
            }
        } catch (const std::regex_error&) {
            // 忽略无效正则，避免运行时崩溃
        }
    }
    return cfg.invert ? !matched : matched;
}

struct TrainConfig {
    int                epochs         = 10;
    int                batch_size     = 64;
    float              lr             = 1e-3f;
    float              weight_decay   = 1e-4f;
    float              beta1          = 0.9f;
    float              beta2          = 0.999f;
    float              eps            = 1e-8f;
    OptimizerType      optimizer      = OptimizerType::AdamW;
    bool               shuffle        = true;
    uint64_t           seed           = 42;
    WeightFreezeConfig frozen_weights; // 锁定不参与训练的权重（支持多正则 + 反选）
    std::string        save_format    = "auto"; // checkpoint 保存格式: auto|gguf|safetensors|llama2c|llmoo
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
