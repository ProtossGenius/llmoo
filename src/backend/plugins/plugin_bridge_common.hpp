#pragma once

/*
 * Header-only C++17-compatible bridge & JSON codec shared by:
 *   - All backend dynamic plugins (src/backend/plugins/<name>_plugin.{cpp,cu,hip})
 *   - The host dynamic plugin loader (src/backend/plugin_loader.cpp)
 *
 * Strictly uses ONLY C++17 features so nvcc (CUDA 17) and hipcc (HIP 17)
 * compile it cleanly alongside clang/gcc C++20.
 */

#include "llmoo/backend/backend.hpp"
#include "llmoo/backend/plugin_abi.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llmoo {
namespace plugin_codec {

// ============================================================================
// Binary-safe Base64 codec (used for VocabData raw byte tokens / floats / i32s
// so invalid UTF-8 BPE byte tokens round-trip losslessly and 262K vocabs encode
// in ~2 ms instead of 150 ms of JSON string escaping).
// ============================================================================
inline std::string base64_encode(const uint8_t* data, size_t len) {
    static const char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!data || len == 0) return {};
    std::string out;
    out.resize(((len + 2u) / 3u) * 4u);
    size_t i = 0, o = 0;
    while (i + 3u <= len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16u) |
                           (static_cast<uint32_t>(data[i + 1u]) << 8u) |
                           static_cast<uint32_t>(data[i + 2u]);
        out[o++] = kTbl[(v >> 18u) & 63u];
        out[o++] = kTbl[(v >> 12u) & 63u];
        out[o++] = kTbl[(v >> 6u) & 63u];
        out[o++] = kTbl[v & 63u];
        i += 3u;
    }
    const size_t rem = len - i;
    if (rem == 1u) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16u;
        out[o++] = kTbl[(v >> 18u) & 63u];
        out[o++] = kTbl[(v >> 12u) & 63u];
        out[o++] = '=';
        out[o++] = '=';
    } else if (rem == 2u) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16u) |
                           (static_cast<uint32_t>(data[i + 1u]) << 8u);
        out[o++] = kTbl[(v >> 18u) & 63u];
        out[o++] = kTbl[(v >> 12u) & 63u];
        out[o++] = kTbl[(v >> 6u) & 63u];
        out[o++] = '=';
    }
    return out;
}

inline std::vector<uint8_t> base64_decode(const std::string& s) {
    if (s.empty()) return {};
    auto dec_char = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<uint8_t> out;
    out.reserve((s.size() / 4u) * 3u);
    uint32_t val  = 0;
    int      bits = -8;
    for (unsigned char c : s) {
        if (c == '=') break;
        const int d = dec_char(c);
        if (d < 0) continue;
        val = (val << 6u) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> static_cast<uint32_t>(bits)) & 0xFFu));
            bits -= 8;
        }
    }
    return out;
}

inline std::string pack_string_vec_b64(const std::vector<std::string>& v) {
    if (v.empty()) return {};
    size_t total = 4u;
    for (const auto& s : v) total += 4u + s.size();
    std::vector<uint8_t> buf(total);
    uint8_t* p = buf.data();
    const uint32_t cnt = static_cast<uint32_t>(v.size());
    std::memcpy(p, &cnt, 4u);
    p += 4u;
    for (const auto& s : v) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        std::memcpy(p, &len, 4u);
        p += 4u;
        if (len > 0) {
            std::memcpy(p, s.data(), len);
            p += len;
        }
    }
    return base64_encode(buf.data(), buf.size());
}

inline std::vector<std::string> unpack_string_vec_b64(const std::string& b64) {
    std::vector<std::string> out;
    if (b64.empty()) return out;
    auto buf = base64_decode(b64);
    if (buf.size() < 4u) return out;
    const uint8_t* p   = buf.data();
    const uint8_t* end = buf.data() + buf.size();
    uint32_t cnt = 0;
    std::memcpy(&cnt, p, 4u);
    p += 4u;
    out.reserve(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        if (static_cast<size_t>(end - p) < 4u) break;
        uint32_t len = 0;
        std::memcpy(&len, p, 4u);
        p += 4u;
        if (static_cast<size_t>(end - p) < len) break;
        out.emplace_back(reinterpret_cast<const char*>(p), len);
        p += len;
    }
    return out;
}

template <typename T>
inline std::string pack_pod_vec_b64(const std::vector<T>& v) {
    if (v.empty()) return {};
    return base64_encode(reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(T));
}

template <typename T>
inline std::vector<T> unpack_pod_vec_b64(const std::string& b64) {
    std::vector<T> out;
    if (b64.empty()) return out;
    auto buf = base64_decode(b64);
    const size_t n = buf.size() / sizeof(T);
    out.resize(n);
    if (n > 0) std::memcpy(out.data(), buf.data(), n * sizeof(T));
    return out;
}

inline double finite_or_zero(double v) {
    return std::isfinite(v) ? v : 0.0;
}

inline float finite_or_zero_f(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

// ============================================================================
// HardwareSpec <-> JSON
// ============================================================================
inline nlohmann::json to_json_hw_spec(const HardwareSpec& hw) {
    return nlohmann::json{
        {"device_name", hw.device_name},
        {"peak_bw_gbps", finite_or_zero(hw.peak_bw_gbps)},
        {"sustained_bw_gbps", finite_or_zero(hw.sustained_bw_gbps)},
        {"peak_compute_tflops", finite_or_zero(hw.peak_compute_tflops)},
        {"compute_units", hw.compute_units},
        {"vram_bytes", static_cast<uint64_t>(hw.vram_bytes)},
    };
}

inline HardwareSpec from_json_hw_spec(const nlohmann::json& j) {
    HardwareSpec hw;
    if (!j.is_object()) return hw;
    hw.device_name         = j.value("device_name", std::string{});
    hw.peak_bw_gbps        = j.value("peak_bw_gbps", 0.0);
    hw.sustained_bw_gbps   = j.value("sustained_bw_gbps", 0.0);
    hw.peak_compute_tflops = j.value("peak_compute_tflops", 0.0);
    hw.compute_units       = j.value("compute_units", 0);
    hw.vram_bytes          = static_cast<size_t>(j.value("vram_bytes", uint64_t{0}));
    return hw;
}

// ============================================================================
// TargetCapabilities <-> JSON
// ============================================================================
// 底层算子目录与编译期选择结果（header-only：插件不链接 libllmoo）
inline nlohmann::json to_json_kernel_catalog(const std::vector<KernelVariantDesc>& catalog) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& d : catalog) {
        arr.push_back(nlohmann::json{
            {"id", d.id},
            {"op_class_mask", d.op_class_mask},
            {"dtype_mask", d.dtype_mask},
            {"m_min", d.m_min},
            {"m_max", d.m_max},
            {"k_align", d.k_align},
        });
    }
    return arr;
}

inline std::vector<KernelVariantDesc> from_json_kernel_catalog(const nlohmann::json& j) {
    std::vector<KernelVariantDesc> out;
    if (!j.is_array()) return out;
    for (const auto& e : j) {
        if (!e.is_object()) continue;
        KernelVariantDesc d;
        d.id            = e.value("id", std::string());
        d.op_class_mask = e.value("op_class_mask", kernel_op_class_bit(KernelOpClass::Linear));
        d.dtype_mask    = e.value("dtype_mask", uint32_t{0});
        d.m_min         = e.value("m_min", 1);
        d.m_max         = e.value("m_max", INT_MAX);
        d.k_align       = e.value("k_align", 1);
        if (!d.id.empty()) out.push_back(std::move(d));
    }
    return out;
}

inline nlohmann::json to_json_kernel_choices(const std::vector<KernelChoice>& choices) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& c : choices) arr.push_back(nlohmann::json{{"m_max", c.m_max}, {"id", c.id}});
    return arr;
}

inline std::vector<KernelChoice> from_json_kernel_choices(const nlohmann::json& j) {
    std::vector<KernelChoice> out;
    if (!j.is_array()) return out;
    for (const auto& e : j) {
        if (!e.is_object()) continue;
        out.push_back(KernelChoice{e.value("m_max", INT_MAX), e.value("id", std::string())});
    }
    return out;
}

inline nlohmann::json to_json_target_caps(const TargetCapabilities& c) {
    return nlohmann::json{
        {"target_name", c.target_name},
        {"supported_ops_lo", c.supported_ops_mask.lo},
        {"supported_ops_hi", c.supported_ops_mask.hi},
        {"compute_major", c.compute_major},
        {"compute_minor", c.compute_minor},
        {"has_int8_dp4a", c.has_int8_dp4a},
        {"has_fp16_tensor_core", c.has_fp16_tensor_core},
        {"supports_cuda_graph", c.supports_cuda_graph},
        {"fuse_qkv", c.fuse_qkv},
        {"fuse_parallel_linear", c.fuse_parallel_linear},
        {"fuse_gate_up_swiglu", c.fuse_gate_up_swiglu},
        {"fuse_gate_up_geglu", c.fuse_gate_up_geglu},
        {"fuse_residual_norm", c.fuse_residual_norm},
        {"fuse_rope_cache", c.fuse_rope_cache},
        {"fuse_linear_residual", c.fuse_linear_residual},
        {"fuse_elem_chain", c.fuse_elem_chain},
        {"fuse_moe_router_topk", c.fuse_moe_router_topk},
        {"fuse_norm_adaln", c.fuse_norm_adaln},
        {"fuse_gate_residual", c.fuse_gate_residual},
        {"allow_mixed_quant_fusion", c.allow_mixed_quant_fusion},
        {"fast_quant_mask", c.fast_quant_mask},
        {"preferred_kv_dtype", static_cast<int>(c.preferred_kv_dtype)},
        {"kernel_catalog", to_json_kernel_catalog(c.kernel_catalog)},
    };
}

inline TargetCapabilities from_json_target_caps(const nlohmann::json& j) {
    TargetCapabilities c;
    if (!j.is_object()) return c;
    c.target_name              = j.value("target_name", std::string{"generic"});
    c.supported_ops_mask.lo    = j.value("supported_ops_lo", ~uint64_t{0});
    c.supported_ops_mask.hi    = j.value("supported_ops_hi", ~uint64_t{0});
    c.compute_major            = j.value("compute_major", 0);
    c.compute_minor            = j.value("compute_minor", 0);
    c.has_int8_dp4a            = j.value("has_int8_dp4a", false);
    c.has_fp16_tensor_core     = j.value("has_fp16_tensor_core", false);
    c.supports_cuda_graph      = j.value("supports_cuda_graph", false);
    c.fuse_qkv                 = j.value("fuse_qkv", false);
    c.fuse_parallel_linear     = j.value("fuse_parallel_linear", false);
    c.fuse_gate_up_swiglu      = j.value("fuse_gate_up_swiglu", false);
    c.fuse_gate_up_geglu       = j.value("fuse_gate_up_geglu", false);
    c.fuse_residual_norm       = j.value("fuse_residual_norm", false);
    c.fuse_rope_cache          = j.value("fuse_rope_cache", false);
    c.fuse_linear_residual     = j.value("fuse_linear_residual", false);
    c.fuse_elem_chain          = j.value("fuse_elem_chain", true);
    c.fuse_moe_router_topk     = j.value("fuse_moe_router_topk", true);
    c.fuse_norm_adaln          = j.value("fuse_norm_adaln", false);
    c.fuse_gate_residual       = j.value("fuse_gate_residual", false);
    c.allow_mixed_quant_fusion = j.value("allow_mixed_quant_fusion", false);
    c.fast_quant_mask          = j.value("fast_quant_mask", uint32_t{0});
    c.preferred_kv_dtype       = static_cast<DType>(j.value("preferred_kv_dtype", static_cast<int>(DType::F16)));
    if (j.find("kernel_catalog") != j.end()) c.kernel_catalog = from_json_kernel_catalog(j["kernel_catalog"]);
    return c;
}

// ============================================================================
// ModelConfig <-> JSON
// ============================================================================
inline std::string serialize_model_config(const ModelConfig& cfg) {
    nlohmann::json j = nlohmann::json::object();
    j["arch"] = cfg.arch;
    j["data"] = cfg.data.is_object() ? cfg.data : nlohmann::json::object();
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

inline ModelConfig deserialize_model_config(const char* data, size_t len) {
    ModelConfig cfg;
    if (!data || len == 0) return cfg;
    try {
        auto j = nlohmann::json::parse(data, data + len);
        if (j.is_object()) {
            if (j.find("data") != j.end() && j["data"].is_object()) {
                cfg.arch = j.value("arch", std::string{});
                cfg.data = j["data"];
            } else {
                cfg = ModelConfig::from_json(j);
            }
        }
    } catch (...) {
    }
    return cfg;
}

// ============================================================================
// VocabData <-> JSON (binary-safe Base64 encoding for raw byte BPE tokens)
// ============================================================================
inline std::string serialize_vocab(const VocabData& v) {
    nlohmann::json j = nlohmann::json::object();
    j["tokens_b64"]           = pack_string_vec_b64(v.tokens);
    j["merges_b64"]           = pack_string_vec_b64(v.merges);
    j["scores_b64"]           = pack_pod_vec_b64(v.scores);
    j["token_types_b64"]      = pack_pod_vec_b64(v.token_types);
    j["bos_id"]               = v.bos_id;
    j["eos_id"]               = v.eos_id;
    j["add_bos"]              = v.add_bos;
    j["has_add_bos"]          = v.has_add_bos;
    j["add_space_prefix"]     = v.add_space_prefix;
    j["has_add_space_prefix"] = v.has_add_space_prefix;
    return j.dump();
}

inline VocabData deserialize_vocab(const char* data, size_t len) {
    VocabData v;
    if (!data || len == 0) return v;
    try {
        auto j = nlohmann::json::parse(data, data + len);
        if (!j.is_object()) return v;
        if (j.find("tokens_b64") != j.end() && j["tokens_b64"].is_string()) {
            v.tokens = unpack_string_vec_b64(j["tokens_b64"].get<std::string>());
        }
        if (j.find("merges_b64") != j.end() && j["merges_b64"].is_string()) {
            v.merges = unpack_string_vec_b64(j["merges_b64"].get<std::string>());
        }
        if (j.find("scores_b64") != j.end() && j["scores_b64"].is_string()) {
            v.scores = unpack_pod_vec_b64<float>(j["scores_b64"].get<std::string>());
        }
        if (j.find("token_types_b64") != j.end() && j["token_types_b64"].is_string()) {
            v.token_types = unpack_pod_vec_b64<int32_t>(j["token_types_b64"].get<std::string>());
        }
        v.bos_id               = j.value("bos_id", 151643);
        v.eos_id               = j.value("eos_id", 151645);
        v.add_bos              = j.value("add_bos", false);
        v.has_add_bos          = j.value("has_add_bos", false);
        v.add_space_prefix     = j.value("add_space_prefix", true);
        v.has_add_space_prefix = j.value("has_add_space_prefix", false);
    } catch (...) {
    }
    return v;
}

// ============================================================================
// TensorShapeMap <-> JSON
// ============================================================================
inline std::string serialize_tensor_shapes(const TensorShapeMap& m) {
    nlohmann::json j = nlohmann::json::object();
    for (const auto& kv : m) {
        j[kv.first] = nlohmann::json{
            {"dims", kv.second.dims},
            {"dtype", static_cast<int>(kv.second.dtype)},
            {"storage_bytes", static_cast<uint64_t>(kv.second.storage_bytes)},
        };
    }
    return j.dump();
}

inline TensorShapeMap deserialize_tensor_shapes(const char* data, size_t len) {
    TensorShapeMap m;
    if (!data || len == 0) return m;
    try {
        auto j = nlohmann::json::parse(data, data + len);
        if (!j.is_object()) return m;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!it.value().is_object()) continue;
            TensorShape ts;
            ts.dims          = it.value().value("dims", std::vector<int64_t>{});
            ts.dtype         = static_cast<DType>(it.value().value("dtype", static_cast<int>(DType::F32)));
            ts.storage_bytes = static_cast<size_t>(it.value().value("storage_bytes", uint64_t{0}));
            m.emplace(it.key(), std::move(ts));
        }
    } catch (...) {
    }
    return m;
}

// ============================================================================
// ParamSpec[] <-> JSON
// ============================================================================
inline std::string serialize_param_specs(const std::vector<ParamSpec>& params) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& p : params) {
        arr.push_back(nlohmann::json{
            {"name", p.name},
            {"shape", p.shape},
            {"dtype", static_cast<int>(p.dtype)},
            {"init", static_cast<int>(p.init)},
            {"trainable", p.trainable},
        });
    }
    return arr.dump();
}

inline std::vector<ParamSpec> deserialize_param_specs(const char* data, size_t len) {
    std::vector<ParamSpec> out;
    if (!data || len == 0) return out;
    try {
        auto arr = nlohmann::json::parse(data, data + len);
        if (!arr.is_array()) return out;
        out.reserve(arr.size());
        for (const auto& item : arr) {
            if (!item.is_object()) continue;
            ParamSpec p;
            p.name      = item.value("name", std::string{});
            p.shape     = item.value("shape", std::vector<int64_t>{});
            p.dtype     = static_cast<DType>(item.value("dtype", static_cast<int>(DType::F32)));
            p.init      = static_cast<InitType>(item.value("init", static_cast<int>(InitType::HeNormal)));
            p.trainable = item.value("trainable", true);
            out.push_back(std::move(p));
        }
    } catch (...) {
    }
    return out;
}

// ============================================================================
// TrainConfig <-> JSON
// ============================================================================
inline std::string serialize_train_config(const TrainConfig& cfg) {
    return nlohmann::json{
        {"epochs", cfg.epochs},
        {"batch_size", cfg.batch_size},
        {"lr", finite_or_zero_f(cfg.lr)},
        {"weight_decay", finite_or_zero_f(cfg.weight_decay)},
        {"beta1", finite_or_zero_f(cfg.beta1)},
        {"beta2", finite_or_zero_f(cfg.beta2)},
        {"eps", finite_or_zero_f(cfg.eps)},
        {"optimizer", static_cast<int>(cfg.optimizer)},
        {"shuffle", cfg.shuffle},
        {"seed", cfg.seed},
        {"frozen_patterns", cfg.frozen_weights.patterns},
        {"frozen_invert", cfg.frozen_weights.invert},
        {"save_format", cfg.save_format},
    }.dump();
}

inline TrainConfig deserialize_train_config(const char* data, size_t len) {
    TrainConfig cfg;
    if (!data || len == 0) return cfg;
    try {
        auto j = nlohmann::json::parse(data, data + len);
        if (!j.is_object()) return cfg;
        cfg.epochs                  = j.value("epochs", 10);
        cfg.batch_size              = j.value("batch_size", 64);
        cfg.lr                      = j.value("lr", 1e-3f);
        cfg.weight_decay            = j.value("weight_decay", 1e-4f);
        cfg.beta1                   = j.value("beta1", 0.9f);
        cfg.beta2                   = j.value("beta2", 0.999f);
        cfg.eps                     = j.value("eps", 1e-8f);
        cfg.optimizer               = static_cast<OptimizerType>(j.value("optimizer", static_cast<int>(OptimizerType::AdamW)));
        cfg.shuffle                 = j.value("shuffle", true);
        cfg.seed                    = j.value("seed", uint64_t{42});
        cfg.frozen_weights.patterns = j.value("frozen_patterns", std::vector<std::string>{});
        cfg.frozen_weights.invert   = j.value("frozen_invert", false);
        cfg.save_format             = j.value("save_format", std::string{"auto"});
    } catch (...) {
    }
    return cfg;
}

// ============================================================================
// OpTelemetryEntry[] <-> JSON
// ============================================================================
inline std::string serialize_telemetry(const std::vector<OpTelemetryEntry>& entries) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& e : entries) {
        arr.push_back(nlohmann::json{
            {"step_idx", e.step_idx},
            {"op_begin", e.op_begin},
            {"op_end", e.op_end},
            {"step_kind", e.step_kind},
            {"weight_name", e.weight_name},
            {"planned_dtype", static_cast<int>(e.planned_dtype)},
            {"executed_dtype", static_cast<int>(e.executed_dtype)},
            {"used_fast_path", e.used_fast_path},
            {"latency_us", finite_or_zero(e.latency_us)},
            {"bytes_read", static_cast<uint64_t>(e.bytes_read)},
        });
    }
    return arr.dump();
}

inline std::vector<OpTelemetryEntry> deserialize_telemetry(const char* data, size_t len) {
    std::vector<OpTelemetryEntry> out;
    if (!data || len == 0) return out;
    try {
        auto arr = nlohmann::json::parse(data, data + len);
        if (!arr.is_array()) return out;
        out.reserve(arr.size());
        for (const auto& item : arr) {
            if (!item.is_object()) continue;
            OpTelemetryEntry e;
            e.step_idx       = item.value("step_idx", 0);
            e.op_begin       = item.value("op_begin", 0);
            e.op_end         = item.value("op_end", 0);
            e.step_kind      = item.value("step_kind", std::string{});
            e.weight_name    = item.value("weight_name", std::string{});
            e.planned_dtype  = static_cast<DType>(item.value("planned_dtype", static_cast<int>(DType::UNKNOWN)));
            e.executed_dtype = static_cast<DType>(item.value("executed_dtype", static_cast<int>(DType::UNKNOWN)));
            e.used_fast_path = item.value("used_fast_path", true);
            e.latency_us     = item.value("latency_us", 0.0);
            e.bytes_read     = static_cast<size_t>(item.value("bytes_read", uint64_t{0}));
            out.push_back(std::move(e));
        }
    } catch (...) {
    }
    return out;
}

// ============================================================================
// CompiledIR <-> JSON (Lossless serialization of ALL fields)
// ============================================================================
inline nlohmann::json to_json_op_attr(const OpAttr& a) {
    return nlohmann::json{
        {"rope_base", finite_or_zero_f(a.rope_base)},
        {"rope_rotary", finite_or_zero_f(a.rope_rotary)},
        {"eps", finite_or_zero_f(a.eps)},
        {"softcap", finite_or_zero_f(a.softcap)},
        {"scale", finite_or_zero_f(a.scale)},
        {"n_head", a.n_head},
        {"n_head_kv", a.n_head_kv},
        {"head_dim", a.head_dim},
        {"ring_len", a.ring_len},
        {"slice_offset", a.slice_offset},
        {"slice_len", a.slice_len},
        {"shared_layer", a.shared_layer},
        {"add_one_weight", a.add_one_weight},
        {"rope_interleaved", a.rope_interleaved},
        {"kernel_size", a.kernel_size},
        {"stride", a.stride},
        {"padding", a.padding},
        {"dilation", a.dilation},
        {"groups", a.groups},
        {"axis0", a.axis0},
        {"axis1", a.axis1},
        {"scalar", finite_or_zero_f(a.scalar)},
        {"clamp_min", finite_or_zero_f(a.clamp_min)},
        {"clamp_max", finite_or_zero_f(a.clamp_max)},
        {"axis", a.axis},
        {"keepdim", a.keepdim},
        {"is_min", a.is_min},
        {"transpose_b", a.transpose_b},
        {"repeats", a.repeats},
        {"reshape_dim", a.reshape_dim},
        {"in_h", a.in_h},
        {"in_w", a.in_w},
        {"kernel_h", a.kernel_h},
        {"kernel_w", a.kernel_w},
        {"scale_factor", a.scale_factor},
        {"spatial_mode", a.spatial_mode},
        {"rope_2d", a.rope_2d},
        {"rope_3d", a.rope_3d},
        {"in_t", a.in_t},
        {"rope_dim_t", a.rope_dim_t},
        {"rope_dim_h", a.rope_dim_h},
        {"rope_dim_w", a.rope_dim_w},
        {"rope_scale_t", finite_or_zero_f(a.rope_scale_t)},
        {"rope_scale_h", finite_or_zero_f(a.rope_scale_h)},
        {"rope_scale_w", finite_or_zero_f(a.rope_scale_w)},
        {"top_k", a.top_k},
        {"norm_topk", a.norm_topk},
        {"routed_scale", finite_or_zero_f(a.routed_scale)},
        {"n_experts", a.n_experts},
        {"moe_block_m", a.moe_block_m},
        {"moe_act", a.moe_act},
        {"moe_capacity_drop", a.moe_capacity_drop},
        {"moe_grouped_gemm", a.moe_grouped_gemm},
        {"moe_fuse_gate_up", a.moe_fuse_gate_up},
        {"kernel_t", a.kernel_t},
        {"stride_t", a.stride_t},
        {"stride_h", a.stride_h},
        {"stride_w", a.stride_w},
        {"pad_t", a.pad_t},
        {"pad_h", a.pad_h},
        {"pad_w", a.pad_w},
        {"pad_mode", a.pad_mode},
        {"gelu_tanh", a.gelu_tanh},
        {"cast_dtype", a.cast_dtype},
        {"nd_rank", a.nd_rank},
        {"nd_dims", std::vector<int32_t>(a.nd_dims, a.nd_dims + 8)},
        {"pad_rank", a.pad_rank},
        {"pad_pairs", std::vector<int32_t>(a.pad_pairs, a.pad_pairs + 8)},
    };
}

inline OpAttr from_json_op_attr(const nlohmann::json& j) {
    OpAttr a;
    if (!j.is_object()) return a;
    a.rope_base         = j.value("rope_base", 0.0f);
    a.rope_rotary       = j.value("rope_rotary", 1.0f);
    a.eps               = j.value("eps", 0.0f);
    a.softcap           = j.value("softcap", 0.0f);
    a.scale             = j.value("scale", 0.0f);
    a.n_head            = j.value("n_head", 0);
    a.n_head_kv         = j.value("n_head_kv", 0);
    a.head_dim          = j.value("head_dim", 0);
    a.ring_len          = j.value("ring_len", 0);
    a.slice_offset      = j.value("slice_offset", 0);
    a.slice_len         = j.value("slice_len", 0);
    a.shared_layer      = j.value("shared_layer", -1);
    a.add_one_weight    = j.value("add_one_weight", false);
    a.rope_interleaved  = j.value("rope_interleaved", false);
    a.kernel_size       = j.value("kernel_size", 0);
    a.stride            = j.value("stride", 1);
    a.padding           = j.value("padding", 0);
    a.dilation          = j.value("dilation", 1);
    a.groups            = j.value("groups", 1);
    a.axis0             = j.value("axis0", -2);
    a.axis1             = j.value("axis1", -1);
    a.scalar            = j.value("scalar", 0.0f);
    a.clamp_min         = j.value("clamp_min", -1e30f);
    a.clamp_max         = j.value("clamp_max", 1e30f);
    a.axis              = j.value("axis", -1);
    a.keepdim           = j.value("keepdim", true);
    a.is_min            = j.value("is_min", false);
    a.transpose_b       = j.value("transpose_b", false);
    a.repeats           = j.value("repeats", 1);
    a.reshape_dim       = j.value("reshape_dim", 0);
    a.in_h              = j.value("in_h", 0);
    a.in_w              = j.value("in_w", 0);
    a.kernel_h          = j.value("kernel_h", 0);
    a.kernel_w          = j.value("kernel_w", 0);
    a.scale_factor      = j.value("scale_factor", 2);
    a.spatial_mode      = j.value("spatial_mode", 0);
    a.rope_2d           = j.value("rope_2d", false);
    a.rope_3d           = j.value("rope_3d", false);
    a.in_t              = j.value("in_t", 0);
    a.rope_dim_t        = j.value("rope_dim_t", 0);
    a.rope_dim_h        = j.value("rope_dim_h", 0);
    a.rope_dim_w        = j.value("rope_dim_w", 0);
    a.rope_scale_t      = j.value("rope_scale_t", 1.0f);
    a.rope_scale_h      = j.value("rope_scale_h", 1.0f);
    a.rope_scale_w      = j.value("rope_scale_w", 1.0f);
    a.top_k             = j.value("top_k", 2);
    a.norm_topk         = j.value("norm_topk", true);
    a.routed_scale      = j.value("routed_scale", 1.0f);
    a.n_experts         = j.value("n_experts", 0);
    a.moe_block_m       = j.value("moe_block_m", 64);
    a.moe_act           = j.value("moe_act", 0);
    a.moe_capacity_drop = j.value("moe_capacity_drop", false);
    a.moe_grouped_gemm  = j.value("moe_grouped_gemm", false);
    a.moe_fuse_gate_up  = j.value("moe_fuse_gate_up", false);
    a.kernel_t          = j.value("kernel_t", 0);
    a.stride_t          = j.value("stride_t", 1);
    a.stride_h          = j.value("stride_h", 1);
    a.stride_w          = j.value("stride_w", 1);
    a.pad_t             = j.value("pad_t", 0);
    a.pad_h             = j.value("pad_h", 0);
    a.pad_w             = j.value("pad_w", 0);
    a.pad_mode          = j.value("pad_mode", 0);
    a.gelu_tanh         = j.value("gelu_tanh", false);
    a.cast_dtype        = j.value("cast_dtype", -1);
    a.nd_rank           = j.value("nd_rank", 0);
    if (j.contains("nd_dims") && j["nd_dims"].is_array()) {
        const auto& arr = j["nd_dims"];
        for (size_t i = 0; i < 8u && i < arr.size(); ++i) a.nd_dims[i] = arr[i].get<int32_t>();
    }
    a.pad_rank          = j.value("pad_rank", 0);
    if (j.contains("pad_pairs") && j["pad_pairs"].is_array()) {
        const auto& arr = j["pad_pairs"];
        for (size_t i = 0; i < 8u && i < arr.size(); ++i) a.pad_pairs[i] = arr[i].get<int32_t>();
    }
    return a;
}

inline nlohmann::json to_json_moe_schedules(const std::vector<MoeScheduleSpec>& v) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& s : v) {
        arr.push_back(nlohmann::json{
            {"target_fn", s.target_fn},
            {"strategy", s.strategy},
            {"block_m", s.block_m},
            {"fuse_router_topk", s.fuse_router_topk},
            {"fuse_gate_up_act", s.fuse_gate_up_act},
            {"combine_epilogue", s.combine_epilogue},
        });
    }
    return arr;
}

inline std::vector<MoeScheduleSpec> from_json_moe_schedules(const nlohmann::json& arr) {
    std::vector<MoeScheduleSpec> out;
    if (!arr.is_array()) return out;
    out.reserve(arr.size());
    for (const auto& item : arr) {
        if (!item.is_object()) continue;
        MoeScheduleSpec s;
        s.target_fn        = item.value("target_fn", std::string{});
        s.strategy         = item.value("strategy", std::string{"dropless_grouped_gemm"});
        s.block_m          = item.value("block_m", 64);
        s.fuse_router_topk = item.value("fuse_router_topk", true);
        s.fuse_gate_up_act = item.value("fuse_gate_up_act", true);
        s.combine_epilogue = item.value("combine_epilogue", std::string{"weighted_reduce"});
        out.push_back(std::move(s));
    }
    return out;
}

inline nlohmann::json to_json_serving_schedule(const ServingScheduleSpec& s) {
    nlohmann::json cs = nlohmann::json::array();
    for (const auto& c : s.cache_specs) {
        cs.push_back(nlohmann::json{
            {"cache_name", c.cache_name},
            {"kind", static_cast<int>(c.kind)},
            {"page_size", c.page_size},
            {"window", c.window},
            {"max_concurrent_seqs", c.max_concurrent_seqs},
        });
    }
    return nlohmann::json{
        {"enabled", s.enabled},
        {"ragged_batch", s.ragged_batch},
        {"max_total_tokens", s.max_total_tokens},
        {"explicit_pos_ids", s.explicit_pos_ids},
        {"prefill_kernel", s.prefill_kernel},
        {"decode_kernel", s.decode_kernel},
        {"radix_prefix_cache", s.radix_prefix_cache},
        {"cache_specs", std::move(cs)},
    };
}

inline ServingScheduleSpec from_json_serving_schedule(const nlohmann::json& j) {
    ServingScheduleSpec s;
    if (!j.is_object()) return s;
    s.enabled            = j.value("enabled", false);
    s.ragged_batch       = j.value("ragged_batch", false);
    s.max_total_tokens   = j.value("max_total_tokens", 8192);
    s.explicit_pos_ids   = j.value("explicit_pos_ids", true);
    s.prefill_kernel     = j.value("prefill_kernel", std::string{"ragged_flash_varlen"});
    s.decode_kernel      = j.value("decode_kernel", std::string{"paged_split_kv"});
    s.radix_prefix_cache = j.value("radix_prefix_cache", true);
    if (j.find("cache_specs") != j.end() && j["cache_specs"].is_array()) {
        for (const auto& c : j["cache_specs"]) {
            if (!c.is_object()) continue;
            CacheVirtualSpec spec;
            spec.cache_name          = c.value("cache_name", std::string{});
            spec.kind                = static_cast<VirtualCacheKind>(c.value("kind", 0));
            spec.page_size           = c.value("page_size", 16);
            spec.window              = c.value("window", 0);
            spec.max_concurrent_seqs = c.value("max_concurrent_seqs", 256);
            s.cache_specs.push_back(std::move(spec));
        }
    }
    return s;
}

inline nlohmann::json to_json_compute_schedule(const ComputeScheduleSpec& s) {
    nlohmann::json j = nlohmann::json{
        {"enabled", s.enabled},
        {"attn_block_k", s.attn_block_k},
        {"ffn_chunk_tokens", s.ffn_chunk_tokens},
        {"periodic_eval_layers", s.periodic_eval_layers},
        {"keep_fp32_weights", s.keep_fp32_weights},
        {"cache_inputs", s.cache_inputs},
    };
    if (s.kv_precision.has_value())            j["kv_precision"]            = static_cast<int>(*s.kv_precision);
    if (s.prefill_last_token_only.has_value()) j["prefill_last_token_only"] = *s.prefill_last_token_only;
    if (s.fuse_projections.has_value())        j["fuse_projections"]        = *s.fuse_projections;
    if (s.fuse_epilogues.has_value())          j["fuse_epilogues"]          = *s.fuse_epilogues;
    if (s.flash_attention.has_value())         j["flash_attention"]         = *s.flash_attention;
    return j;
}

inline ComputeScheduleSpec from_json_compute_schedule(const nlohmann::json& j) {
    ComputeScheduleSpec s;
    if (!j.is_object()) return s;
    s.enabled              = j.value("enabled", false);
    s.attn_block_k         = j.value("attn_block_k", 64);
    s.ffn_chunk_tokens     = j.value("ffn_chunk_tokens", 0);
    s.periodic_eval_layers = j.value("periodic_eval_layers", 0);
    s.keep_fp32_weights    = j.value("keep_fp32_weights", false);
    s.cache_inputs.clear();
    if (j.find("cache_inputs") != j.end() && j["cache_inputs"].is_array()) {
        for (const auto& item : j["cache_inputs"]) {
            if (item.is_string()) s.cache_inputs.push_back(item.get<std::string>());
        }
    }
    if (j.find("kv_precision") != j.end() && j["kv_precision"].is_number_integer()) {
        s.kv_precision = static_cast<DType>(j["kv_precision"].get<int>());
    }
    if (j.find("prefill_last_token_only") != j.end() && j["prefill_last_token_only"].is_boolean()) {
        s.prefill_last_token_only = j["prefill_last_token_only"].get<bool>();
    }
    if (j.find("fuse_projections") != j.end() && j["fuse_projections"].is_boolean()) {
        s.fuse_projections = j["fuse_projections"].get<bool>();
    }
    if (j.find("fuse_epilogues") != j.end() && j["fuse_epilogues"].is_boolean()) {
        s.fuse_epilogues = j["fuse_epilogues"].get<bool>();
    }
    if (j.find("flash_attention") != j.end() && j["flash_attention"].is_boolean()) {
        s.flash_attention = j["flash_attention"].get<bool>();
    }
    return s;
}

inline nlohmann::json to_json_compiled_ir(const CompiledIR& c) {
    nlohmann::json j = nlohmann::json::object();

    nlohmann::json cv_arr = nlohmann::json::array();
    for (const auto& cv : c.ir.cached_vars) {
        cv_arr.push_back(nlohmann::json{
            {"name", cv.name},
            {"max_len", cv.max_len},
            {"dtype", static_cast<int>(cv.dtype)},
        });
    }

    nlohmann::json ops_arr = nlohmann::json::array();
    for (const auto& n : c.ir.ops) {
        ops_arr.push_back(nlohmann::json{
            {"op", static_cast<int>(n.op)},
            {"layer_idx", n.layer_idx},
            {"in0", n.in0},
            {"in1", n.in1},
            {"in2", n.in2},
            {"out", n.out},
            {"weight", n.weight},
            {"bias", n.bias},
            {"out2", n.out2},
            {"cache_refs", n.cache_refs},
            {"extra_outs", n.extra_outs},
            {"attr", to_json_op_attr(n.attr)},
        });
    }

    nlohmann::json in_dtypes_j = nlohmann::json::object();
    for (std::unordered_map<std::string, DType>::const_iterator it = c.ir.input_slot_dtypes.begin();
         it != c.ir.input_slot_dtypes.end(); ++it) {
        in_dtypes_j[it->first] = static_cast<int>(it->second);
    }

    j["ir"] = nlohmann::json{
        {"arch_name", c.ir.arch_name},
        {"input_feature_dim", c.ir.input_feature_dim},
        {"output_feature_dim", c.ir.output_feature_dim},
        {"input_slot_dims", c.ir.input_slot_dims},
        {"input_slot_dtypes", std::move(in_dtypes_j)},
        {"input_param_names", c.ir.input_param_names},
        {"output_slots", c.ir.output_slots},
        {"cached_vars", std::move(cv_arr)},
        {"ops", std::move(ops_arr)},
        {"moe_schedules", to_json_moe_schedules(c.ir.moe_schedules)},
        {"serving_schedule", to_json_serving_schedule(c.ir.serving_schedule)},
        {"compute_schedule", to_json_compute_schedule(c.ir.compute_schedule)},
        {"llm_end_flags", c.ir.llm_end_flags},
        {"encoder_plugin", c.ir.encoder_plugin},
        {"decoder_plugin", c.ir.decoder_plugin},
    };

    nlohmann::json caches_arr = nlohmann::json::array();
    for (const auto& rc : c.caches) {
        caches_arr.push_back(nlohmann::json{
            {"name", rc.name},
            {"mode", static_cast<int>(rc.mode)},
            {"dtype", static_cast<int>(rc.dtype)},
            {"feature_dim", rc.feature_dim},
            {"length", rc.length},
            {"n_layers", rc.n_layers},
            {"per_layer", rc.per_layer},
            {"total_elems", static_cast<uint64_t>(rc.total_elems)},
            {"total_bytes", static_cast<uint64_t>(rc.total_bytes)},
        });
    }
    j["caches"]            = std::move(caches_arr);
    j["slot_feature_dims"] = c.slot_feature_dims;

    nlohmann::json shapes_arr = nlohmann::json::array();
    for (const auto& s : c.op_shapes) {
        shapes_arr.push_back(nlohmann::json{
            {"in0_dim", s.in0_dim},
            {"in1_dim", s.in1_dim},
            {"in2_dim", s.in2_dim},
            {"out_dim", s.out_dim},
            {"extra_out_dims", s.extra_out_dims},
            {"n_head", s.n_head},
            {"n_head_kv", s.n_head_kv},
            {"head_dim", s.head_dim},
            {"ring_len", s.ring_len},
            {"rope_base", finite_or_zero_f(s.rope_base)},
            {"eps", finite_or_zero_f(s.eps)},
            {"softcap", finite_or_zero_f(s.softcap)},
            {"scale", finite_or_zero_f(s.scale)},
            {"weight_dtype", static_cast<int>(s.weight_dtype)},
        });
    }
    j["op_shapes"]                    = std::move(shapes_arr);
    j["slot_to_phys_buf"]             = c.slot_to_phys_buf;
    j["phys_buf_dims"]                = c.phys_buf_dims;
    j["total_phys_buf_elems_per_tok"] = static_cast<uint64_t>(c.total_phys_buf_elems_per_tok);
    j["total_cache_bytes"]            = static_cast<uint64_t>(c.total_cache_bytes);
    j["prefill_last_token_slice_op"]  = c.prefill_last_token_slice_op;
    j["slice_live_slots"]             = c.slice_live_slots;
    j["target_caps"]                  = to_json_target_caps(c.target_caps);

    nlohmann::json plan_arr = nlohmann::json::array();
    for (const auto& st : c.exec_plan) {
        nlohmann::json sj{
            {"kind", static_cast<int>(st.kind)},
            {"op_begin", st.op_begin},
            {"op_end", st.op_end},
            {"weight_dtype", static_cast<int>(st.weight_dtype)},
            {"gate_op_idx", st.gate_op_idx},
            {"up_op_idx", st.up_op_idx},
        };
        if (!st.kernel_choices.empty()) sj["kernel_choices"] = to_json_kernel_choices(st.kernel_choices);
        plan_arr.push_back(std::move(sj));
    }
    j["exec_plan"]           = std::move(plan_arr);
    j["moe_schedules"]       = to_json_moe_schedules(c.moe_schedules);
    j["serving_schedule"]    = to_json_serving_schedule(c.serving_schedule);
    j["compute_schedule"]    = to_json_compute_schedule(c.compute_schedule);
    j["eos_ids"]             = c.eos_ids;
    j["raw_ops_before_opt"]  = c.raw_ops_before_opt;
    j["folded_custom_blocks"] = c.folded_custom_blocks;
    return j;
}

inline CompiledIR from_json_compiled_ir(const nlohmann::json& j) {
    CompiledIR c;
    if (!j.is_object()) return c;
    if (j.find("ir") != j.end() && j["ir"].is_object()) {
        const auto& irj        = j["ir"];
        c.ir.arch_name          = irj.value("arch_name", std::string{});
        c.ir.input_feature_dim  = irj.value("input_feature_dim", 0);
        c.ir.output_feature_dim = irj.value("output_feature_dim", 0);
        if (irj.find("input_slot_dims") != irj.end() && irj["input_slot_dims"].is_object()) {
            c.ir.input_slot_dims = irj["input_slot_dims"].get<std::unordered_map<std::string, int>>();
        }
        if (irj.find("input_slot_dtypes") != irj.end() && irj["input_slot_dtypes"].is_object()) {
            for (nlohmann::json::const_iterator dit = irj["input_slot_dtypes"].begin();
                 dit != irj["input_slot_dtypes"].end(); ++dit) {
                c.ir.input_slot_dtypes[dit.key()] = static_cast<DType>(dit.value().get<int>());
            }
        }
        c.ir.input_param_names = irj.value("input_param_names", std::vector<std::string>{});
        c.ir.output_slots      = irj.value("output_slots", std::vector<std::string>{});
        if (irj.find("cached_vars") != irj.end() && irj["cached_vars"].is_array()) {
            for (const auto& cv : irj["cached_vars"]) {
                CachedVarDecl d;
                d.name    = cv.value("name", std::string{});
                d.max_len = cv.value("max_len", 0);
                d.dtype   = static_cast<DType>(cv.value("dtype", static_cast<int>(DType::F16)));
                c.ir.cached_vars.push_back(std::move(d));
            }
        }
        if (irj.find("ops") != irj.end() && irj["ops"].is_array()) {
            c.ir.ops.reserve(irj["ops"].size());
            for (const auto& nj : irj["ops"]) {
                OpNode n;
                n.op         = static_cast<OpType>(nj.value("op", 0));
                n.layer_idx  = nj.value("layer_idx", -1);
                n.in0        = nj.value("in0", std::string{});
                n.in1        = nj.value("in1", std::string{});
                n.in2        = nj.value("in2", std::string{});
                n.out        = nj.value("out", std::string{});
                n.weight     = nj.value("weight", std::string{});
                n.bias       = nj.value("bias", std::string{});
                n.out2       = nj.value("out2", std::string{});
                n.cache_refs = nj.value("cache_refs", std::vector<std::string>{});
                n.extra_outs = nj.value("extra_outs", std::vector<std::string>{});
                if (nj.find("attr") != nj.end()) n.attr = from_json_op_attr(nj["attr"]);
                c.ir.ops.push_back(std::move(n));
            }
        }
        if (irj.find("moe_schedules") != irj.end())    c.ir.moe_schedules    = from_json_moe_schedules(irj["moe_schedules"]);
        if (irj.find("serving_schedule") != irj.end()) c.ir.serving_schedule = from_json_serving_schedule(irj["serving_schedule"]);
        if (irj.find("compute_schedule") != irj.end()) c.ir.compute_schedule = from_json_compute_schedule(irj["compute_schedule"]);
        c.ir.llm_end_flags  = irj.value("llm_end_flags", std::vector<std::string>{});
        c.ir.encoder_plugin = irj.value("encoder_plugin", std::string{});
        c.ir.decoder_plugin = irj.value("decoder_plugin", std::string{});
    }

    if (j.find("caches") != j.end() && j["caches"].is_array()) {
        c.caches.reserve(j["caches"].size());
        for (const auto& rcj : j["caches"]) {
            ResolvedCacheSpec rc;
            rc.name        = rcj.value("name", std::string{});
            rc.mode        = static_cast<CacheMode>(rcj.value("mode", 0));
            rc.dtype       = static_cast<DType>(rcj.value("dtype", static_cast<int>(DType::F16)));
            rc.feature_dim = rcj.value("feature_dim", 0);
            rc.length      = rcj.value("length", 0);
            rc.n_layers    = rcj.value("n_layers", 1);
            rc.per_layer   = rcj.value("per_layer", false);
            rc.total_elems = static_cast<size_t>(rcj.value("total_elems", uint64_t{0}));
            rc.total_bytes = static_cast<size_t>(rcj.value("total_bytes", uint64_t{0}));
            c.cache_index[rc.name] = c.caches.size();
            c.caches.push_back(std::move(rc));
        }
    }

    if (j.find("slot_feature_dims") != j.end() && j["slot_feature_dims"].is_object()) {
        c.slot_feature_dims = j["slot_feature_dims"].get<std::unordered_map<std::string, int>>();
    }

    if (j.find("op_shapes") != j.end() && j["op_shapes"].is_array()) {
        c.op_shapes.reserve(j["op_shapes"].size());
        for (const auto& sj : j["op_shapes"]) {
            OpShapeInfo s;
            s.in0_dim        = sj.value("in0_dim", 0);
            s.in1_dim        = sj.value("in1_dim", 0);
            s.in2_dim        = sj.value("in2_dim", 0);
            s.out_dim        = sj.value("out_dim", 0);
            s.extra_out_dims = sj.value("extra_out_dims", std::vector<int>{});
            s.n_head         = sj.value("n_head", 0);
            s.n_head_kv      = sj.value("n_head_kv", 0);
            s.head_dim       = sj.value("head_dim", 0);
            s.ring_len       = sj.value("ring_len", 0);
            s.rope_base      = sj.value("rope_base", 0.0f);
            s.eps            = sj.value("eps", 0.0f);
            s.softcap        = sj.value("softcap", 0.0f);
            s.scale          = sj.value("scale", 0.0f);
            s.weight_dtype   = static_cast<DType>(sj.value("weight_dtype", static_cast<int>(DType::UNKNOWN)));
            c.op_shapes.push_back(std::move(s));
        }
    }

    if (j.find("slot_to_phys_buf") != j.end() && j["slot_to_phys_buf"].is_object()) {
        c.slot_to_phys_buf = j["slot_to_phys_buf"].get<std::unordered_map<std::string, int>>();
    }
    c.phys_buf_dims                = j.value("phys_buf_dims", std::vector<int>{});
    c.total_phys_buf_elems_per_tok = static_cast<size_t>(j.value("total_phys_buf_elems_per_tok", uint64_t{0}));
    c.total_cache_bytes            = static_cast<size_t>(j.value("total_cache_bytes", uint64_t{0}));
    c.prefill_last_token_slice_op  = j.value("prefill_last_token_slice_op", -1);
    c.slice_live_slots             = j.value("slice_live_slots", std::vector<std::string>{});
    if (j.find("target_caps") != j.end()) c.target_caps = from_json_target_caps(j["target_caps"]);

    if (j.find("exec_plan") != j.end() && j["exec_plan"].is_array()) {
        c.exec_plan.reserve(j["exec_plan"].size());
        for (const auto& stj : j["exec_plan"]) {
            FusedExecStep st;
            st.kind         = static_cast<FusedStepKind>(stj.value("kind", 0));
            st.op_begin     = stj.value("op_begin", 0);
            st.op_end       = stj.value("op_end", 0);
            st.weight_dtype = static_cast<DType>(stj.value("weight_dtype", static_cast<int>(DType::UNKNOWN)));
            st.gate_op_idx  = stj.value("gate_op_idx", -1);
            st.up_op_idx    = stj.value("up_op_idx", -1);
            if (stj.find("kernel_choices") != stj.end()) st.kernel_choices = from_json_kernel_choices(stj["kernel_choices"]);
            c.exec_plan.push_back(st);
        }
    }
    if (j.find("moe_schedules") != j.end())    c.moe_schedules    = from_json_moe_schedules(j["moe_schedules"]);
    if (j.find("serving_schedule") != j.end()) c.serving_schedule = from_json_serving_schedule(j["serving_schedule"]);
    if (j.find("compute_schedule") != j.end()) c.compute_schedule = from_json_compute_schedule(j["compute_schedule"]);
    c.eos_ids              = j.value("eos_ids", std::vector<int32_t>{});
    c.raw_ops_before_opt   = j.value("raw_ops_before_opt", 0);
    c.folded_custom_blocks = j.value("folded_custom_blocks", std::vector<std::string>{});
    return c;
}

inline std::string serialize_compiled_ir(const CompiledIR& c) {
    return to_json_compiled_ir(c).dump();
}

inline CompiledIR deserialize_compiled_ir(const char* data, size_t len) {
    if (!data || len == 0) return CompiledIR{};
    try {
        return from_json_compiled_ir(nlohmann::json::parse(data, data + len));
    } catch (...) {
        return CompiledIR{};
    }
}

// ============================================================================
// CompiledSharedPrefixIR & SharedPrefixResult <-> JSON
// ============================================================================
inline std::string serialize_shared_prefix_ir(const CompiledSharedPrefixIR& sp) {
    return nlohmann::json{
        {"prefix_compiled", to_json_compiled_ir(sp.prefix_compiled)},
        {"suffix_compiled", to_json_compiled_ir(sp.suffix_compiled)},
        {"batch_size", sp.batch_size},
        {"prefix_len", sp.prefix_len},
        {"suffix_capacity", sp.suffix_capacity},
        {"uses_cascade_attention", sp.uses_cascade_attention},
        {"shared_prefix_kv_bytes", static_cast<uint64_t>(sp.shared_prefix_kv_bytes)},
        {"private_suffix_kv_bytes", static_cast<uint64_t>(sp.private_suffix_kv_bytes)},
        {"total_shared_kv_bytes", static_cast<uint64_t>(sp.total_shared_kv_bytes)},
        {"independent_kv_bytes", static_cast<uint64_t>(sp.independent_kv_bytes)},
        {"saved_kv_bytes", static_cast<uint64_t>(sp.saved_kv_bytes)},
        {"kv_savings_pct", finite_or_zero(sp.kv_savings_pct)},
    }.dump();
}

inline CompiledSharedPrefixIR deserialize_shared_prefix_ir(const char* data, size_t len) {
    CompiledSharedPrefixIR sp;
    if (!data || len == 0) return sp;
    try {
        auto j = nlohmann::json::parse(data, data + len);
        if (!j.is_object()) return sp;
        if (j.find("prefix_compiled") != j.end()) sp.prefix_compiled = from_json_compiled_ir(j["prefix_compiled"]);
        if (j.find("suffix_compiled") != j.end()) sp.suffix_compiled = from_json_compiled_ir(j["suffix_compiled"]);
        sp.batch_size              = j.value("batch_size", 1);
        sp.prefix_len              = j.value("prefix_len", 0);
        sp.suffix_capacity         = j.value("suffix_capacity", 0);
        sp.uses_cascade_attention  = j.value("uses_cascade_attention", false);
        sp.shared_prefix_kv_bytes  = static_cast<size_t>(j.value("shared_prefix_kv_bytes", uint64_t{0}));
        sp.private_suffix_kv_bytes = static_cast<size_t>(j.value("private_suffix_kv_bytes", uint64_t{0}));
        sp.total_shared_kv_bytes   = static_cast<size_t>(j.value("total_shared_kv_bytes", uint64_t{0}));
        sp.independent_kv_bytes    = static_cast<size_t>(j.value("independent_kv_bytes", uint64_t{0}));
        sp.saved_kv_bytes          = static_cast<size_t>(j.value("saved_kv_bytes", uint64_t{0}));
        sp.kv_savings_pct          = j.value("kv_savings_pct", 0.0);
    } catch (...) {
    }
    return sp;
}

inline std::string serialize_shared_prefix_result(const Backend::SharedPrefixResult& r) {
    return nlohmann::json{
        {"token_ids", r.token_ids},
        {"finish_reasons", r.finish_reasons},
        {"prefix_tokens", r.prefix_tokens},
        {"suffix_tokens_total", r.suffix_tokens_total},
        {"completion_tokens_total", r.completion_tokens_total},
        {"prefix_prefill_ms", finite_or_zero(r.prefix_prefill_ms)},
        {"suffix_prefill_ms", finite_or_zero(r.suffix_prefill_ms)},
        {"decode_ms", finite_or_zero(r.decode_ms)},
        {"shared_kv_bytes", static_cast<uint64_t>(r.shared_kv_bytes)},
        {"independent_kv_bytes", static_cast<uint64_t>(r.independent_kv_bytes)},
        {"saved_kv_bytes", static_cast<uint64_t>(r.saved_kv_bytes)},
        {"kv_savings_pct", finite_or_zero(r.kv_savings_pct)},
        {"used_cascade_batch", r.used_cascade_batch},
    }.dump();
}

inline Backend::SharedPrefixResult deserialize_shared_prefix_result(const char* data, size_t len) {
    Backend::SharedPrefixResult r;
    if (!data || len == 0) return r;
    try {
        auto j = nlohmann::json::parse(data, data + len);
        if (!j.is_object()) return r;
        r.token_ids               = j.value("token_ids", std::vector<std::vector<int32_t>>{});
        r.finish_reasons          = j.value("finish_reasons", std::vector<std::string>{});
        r.prefix_tokens           = j.value("prefix_tokens", 0);
        r.suffix_tokens_total     = j.value("suffix_tokens_total", 0);
        r.completion_tokens_total = j.value("completion_tokens_total", 0);
        r.prefix_prefill_ms       = j.value("prefix_prefill_ms", 0.0);
        r.suffix_prefill_ms       = j.value("suffix_prefill_ms", 0.0);
        r.decode_ms               = j.value("decode_ms", 0.0);
        r.shared_kv_bytes         = static_cast<size_t>(j.value("shared_kv_bytes", uint64_t{0}));
        r.independent_kv_bytes    = static_cast<size_t>(j.value("independent_kv_bytes", uint64_t{0}));
        r.saved_kv_bytes          = static_cast<size_t>(j.value("saved_kv_bytes", uint64_t{0}));
        r.kv_savings_pct          = j.value("kv_savings_pct", 0.0);
        r.used_cascade_batch      = j.value("used_cascade_batch", false);
    } catch (...) {
    }
    return r;
}

// ============================================================================
// Fast Structural 64-bit Fingerprint for CompiledIR / CompiledSharedPrefixIR
// ============================================================================
inline void fnv1a_mix_u64(uint64_t& h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
}

inline void fnv1a_mix_str(uint64_t& h, const std::string& s) noexcept {
    fnv1a_mix_u64(h, static_cast<uint64_t>(s.size()));
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
}

inline void fnv1a_mix_f32(uint64_t& h, float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    fnv1a_mix_u64(h, bits);
}

inline uint64_t hash_compiled_ir(const CompiledIR& c) noexcept {
    uint64_t h = 14695981039346656037ULL;
    fnv1a_mix_str(h, c.ir.arch_name);
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.ir.input_feature_dim));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.ir.output_feature_dim));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.ir.ops.size()));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.exec_plan.size()));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.caches.size()));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.prefill_last_token_slice_op));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.total_cache_bytes));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.total_phys_buf_elems_per_tok));
    fnv1a_mix_str(h, c.target_caps.target_name);
    fnv1a_mix_u64(h, c.target_caps.supported_ops_mask.lo);
    fnv1a_mix_u64(h, c.target_caps.supported_ops_mask.hi);
    fnv1a_mix_u64(h, c.target_caps.fast_quant_mask);
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.serving_schedule.enabled ? 1 : 0));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.serving_schedule.ragged_batch ? 1 : 0));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.compute_schedule.enabled ? 1 : 0));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.compute_schedule.attn_block_k));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.compute_schedule.ffn_chunk_tokens));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.compute_schedule.periodic_eval_layers));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.compute_schedule.keep_fp32_weights ? 1 : 0));
    for (size_t i = 0; i < c.compute_schedule.cache_inputs.size(); ++i) {
        fnv1a_mix_str(h, c.compute_schedule.cache_inputs[i]);
    }
    for (size_t i = 0; i < c.ir.input_param_names.size(); ++i) fnv1a_mix_str(h, c.ir.input_param_names[i]);
    for (size_t i = 0; i < c.ir.output_slots.size(); ++i) fnv1a_mix_str(h, c.ir.output_slots[i]);
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.ir.input_slot_dims.size()));
    fnv1a_mix_u64(h, static_cast<uint64_t>(c.ir.input_slot_dtypes.size()));

    for (const auto& op : c.ir.ops) {
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.op));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.layer_idx));
        fnv1a_mix_str(h, op.in0);
        fnv1a_mix_str(h, op.in1);
        fnv1a_mix_str(h, op.in2);
        fnv1a_mix_str(h, op.out);
        fnv1a_mix_str(h, op.weight);
        fnv1a_mix_str(h, op.bias);
        fnv1a_mix_str(h, op.out2);
        for (const auto& cr : op.cache_refs) fnv1a_mix_str(h, cr);
        for (const auto& eo : op.extra_outs) fnv1a_mix_str(h, eo);
        fnv1a_mix_f32(h, op.attr.rope_base);
        fnv1a_mix_f32(h, op.attr.rope_rotary);
        fnv1a_mix_f32(h, op.attr.eps);
        fnv1a_mix_f32(h, op.attr.softcap);
        fnv1a_mix_f32(h, op.attr.scale);
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.n_head));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.n_head_kv));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.head_dim));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.ring_len));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.slice_offset));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.slice_len));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.shared_layer));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.add_one_weight ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.rope_interleaved ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.kernel_size));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.stride));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.padding));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.dilation));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.groups));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.axis0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.axis1));
        fnv1a_mix_f32(h, op.attr.scalar);
        fnv1a_mix_f32(h, op.attr.clamp_min);
        fnv1a_mix_f32(h, op.attr.clamp_max);
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.axis));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.keepdim ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.is_min ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.transpose_b ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.repeats));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.reshape_dim));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.in_h));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.in_w));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.kernel_h));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.kernel_w));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.scale_factor));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.spatial_mode));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.rope_2d ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.rope_3d ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.in_t));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.rope_dim_t));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.rope_dim_h));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.rope_dim_w));
        fnv1a_mix_f32(h, op.attr.rope_scale_t);
        fnv1a_mix_f32(h, op.attr.rope_scale_h);
        fnv1a_mix_f32(h, op.attr.rope_scale_w);
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.top_k));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.norm_topk ? 1 : 0));
        fnv1a_mix_f32(h, op.attr.routed_scale);
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.n_experts));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.moe_block_m));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.moe_act));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.moe_capacity_drop ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.moe_grouped_gemm ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.moe_fuse_gate_up ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.kernel_t));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.stride_t));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.stride_h));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.stride_w));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.pad_t));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.pad_h));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.pad_w));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.pad_mode));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.gelu_tanh ? 1 : 0));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.cast_dtype + 2));
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.nd_rank));
        for (int ni = 0; ni < std::min(8, std::max(0, op.attr.nd_rank)); ++ni) {
            fnv1a_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(op.attr.nd_dims[ni])));
        }
        fnv1a_mix_u64(h, static_cast<uint64_t>(op.attr.pad_rank));
        for (int pi = 0; pi < std::min(8, std::max(0, op.attr.pad_rank * 2)); ++pi) {
            fnv1a_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(op.attr.pad_pairs[pi])));
        }
    }
    for (const auto& sh : c.op_shapes) {
        fnv1a_mix_u64(h, static_cast<uint64_t>(sh.in0_dim));
        fnv1a_mix_u64(h, static_cast<uint64_t>(sh.in1_dim));
        fnv1a_mix_u64(h, static_cast<uint64_t>(sh.in2_dim));
        fnv1a_mix_u64(h, static_cast<uint64_t>(sh.out_dim));
        for (int ed : sh.extra_out_dims) fnv1a_mix_u64(h, static_cast<uint64_t>(ed));
        fnv1a_mix_u64(h, static_cast<uint64_t>(sh.n_head));
        fnv1a_mix_u64(h, static_cast<uint64_t>(sh.n_head_kv));
        fnv1a_mix_u64(h, static_cast<uint64_t>(sh.head_dim));
        fnv1a_mix_u64(h, static_cast<uint64_t>(sh.ring_len));
        fnv1a_mix_f32(h, sh.rope_base);
        fnv1a_mix_f32(h, sh.eps);
        fnv1a_mix_f32(h, sh.softcap);
        fnv1a_mix_f32(h, sh.scale);
    }
    for (const auto& st : c.exec_plan) {
        fnv1a_mix_u64(h, static_cast<uint64_t>(st.kind));
        fnv1a_mix_u64(h, static_cast<uint64_t>(st.op_begin));
        fnv1a_mix_u64(h, static_cast<uint64_t>(st.op_end));
        fnv1a_mix_u64(h, static_cast<uint64_t>(st.weight_dtype));
        fnv1a_mix_u64(h, static_cast<uint64_t>(st.gate_op_idx));
        fnv1a_mix_u64(h, static_cast<uint64_t>(st.up_op_idx));
        for (const auto& kc : st.kernel_choices) {
            fnv1a_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(kc.m_max)));
            fnv1a_mix_str(h, kc.id);
        }
    }
    for (const auto& rc : c.caches) {
        fnv1a_mix_str(h, rc.name);
        fnv1a_mix_u64(h, static_cast<uint64_t>(rc.mode));
        fnv1a_mix_u64(h, static_cast<uint64_t>(rc.dtype));
        fnv1a_mix_u64(h, static_cast<uint64_t>(rc.feature_dim));
        fnv1a_mix_u64(h, static_cast<uint64_t>(rc.length));
        fnv1a_mix_u64(h, static_cast<uint64_t>(rc.n_layers));
        fnv1a_mix_u64(h, static_cast<uint64_t>(rc.per_layer ? 1 : 0));
    }
    for (int pd : c.phys_buf_dims) fnv1a_mix_u64(h, static_cast<uint64_t>(pd));
    for (const auto& sl : c.slice_live_slots) fnv1a_mix_str(h, sl);
    for (int32_t e : c.eos_ids) {
        fnv1a_mix_u64(h, static_cast<uint64_t>(e));
    }
    h ^= (h >> 33u);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33u);
    return (h == 0ULL) ? 1ULL : h;
}

inline uint64_t hash_shared_prefix_ir(const CompiledSharedPrefixIR& sp) noexcept {
    uint64_t h = hash_compiled_ir(sp.prefix_compiled);
    fnv1a_mix_u64(h, hash_compiled_ir(sp.suffix_compiled));
    fnv1a_mix_u64(h, static_cast<uint64_t>(sp.batch_size));
    fnv1a_mix_u64(h, static_cast<uint64_t>(sp.prefix_len));
    fnv1a_mix_u64(h, static_cast<uint64_t>(sp.suffix_capacity));
    fnv1a_mix_u64(h, static_cast<uint64_t>(sp.uses_cascade_attention ? 1 : 0));
    return (h == 0ULL) ? 1ULL : h;
}

} // namespace plugin_codec

// ============================================================================
// Generic C99 Plugin Bridge: turns any llmoo::Backend into a pure C99 vtable
// in ~15 lines of wrapper code!
// ============================================================================
namespace plugin_bridge {

struct CachedPluginPagedPool {
    PagedKvPool pool;
    bool        initialized         = false;
    uint64_t    last_reset_gen      = 0;
    int         num_pages           = 0;
    int         page_size           = 0;
    int         max_concurrent_seqs = 0;
};

struct HandleImpl {
    std::unique_ptr<Backend>                              backend;
    bool                                                  default_unified = false;
    std::unordered_map<uint64_t, CompiledIR>              ir_cache;
    std::deque<uint64_t>                                  ir_order;
    std::unordered_map<uint64_t, CompiledSharedPrefixIR>  sp_cache;
    std::deque<uint64_t>                                  sp_order;
    std::unordered_map<uint64_t, CachedPluginPagedPool>   paged_pools;
};

inline const CompiledIR* resolve_ir(HandleImpl* h,
                                    uint64_t    ir_key,
                                    const char* ir_json,
                                    size_t      ir_json_len,
                                    CompiledIR& scratch) {
    if (!h) return nullptr;
    if (ir_key != 0ULL) {
        auto it = h->ir_cache.find(ir_key);
        if (it != h->ir_cache.end() && (!ir_json || ir_json_len == 0)) {
            return &it->second;
        }
        if (ir_json && ir_json_len > 0) {
            CompiledIR parsed = plugin_codec::deserialize_compiled_ir(ir_json, ir_json_len);
            if (it == h->ir_cache.end()) {
                constexpr size_t kMaxCached = 64u;
                while (h->ir_order.size() >= kMaxCached) {
                    h->ir_cache.erase(h->ir_order.front());
                    h->ir_order.pop_front();
                }
                h->ir_order.push_back(ir_key);
            }
            h->ir_cache[ir_key] = std::move(parsed);
            return &h->ir_cache[ir_key];
        }
        return nullptr;
    }
    if (!ir_json || ir_json_len == 0) return nullptr;
    scratch = plugin_codec::deserialize_compiled_ir(ir_json, ir_json_len);
    return &scratch;
}

inline const CompiledSharedPrefixIR* resolve_sp_ir(HandleImpl*             h,
                                                   uint64_t                sp_key,
                                                   const char*             sp_json,
                                                   size_t                  sp_json_len,
                                                   CompiledSharedPrefixIR& scratch) {
    if (!h) return nullptr;
    if (sp_key != 0ULL) {
        auto it = h->sp_cache.find(sp_key);
        if (it != h->sp_cache.end() && (!sp_json || sp_json_len == 0)) {
            return &it->second;
        }
        if (sp_json && sp_json_len > 0) {
            CompiledSharedPrefixIR parsed = plugin_codec::deserialize_shared_prefix_ir(sp_json, sp_json_len);
            if (it == h->sp_cache.end()) {
                constexpr size_t kMaxCached = 32u;
                while (h->sp_order.size() >= kMaxCached) {
                    h->sp_cache.erase(h->sp_order.front());
                    h->sp_order.pop_front();
                }
                h->sp_order.push_back(sp_key);
            }
            h->sp_cache[sp_key] = std::move(parsed);
            return &h->sp_cache[sp_key];
        }
        return nullptr;
    }
    if (!sp_json || sp_json_len == 0) return nullptr;
    scratch = plugin_codec::deserialize_shared_prefix_ir(sp_json, sp_json_len);
    return &scratch;
}

inline int32_t emit_string(const std::string& s, llmoo_c_bytes_sink_fn sink, void* ctx) {
    if (!sink) return 1;
    return sink(ctx, s.data(), s.size());
}

// Optional fast-path hook for backends with direct zero-copy view upload (e.g. WgpuBackend)
template <typename Traits, typename = void>
struct HasDirectViewLoader : std::false_type {};

template <typename Traits>
struct HasDirectViewLoader<
    Traits,
    std::void_t<decltype(Traits::load_parsed_views(
        std::declval<Backend&>(),
        std::declval<const ModelConfig&>(),
        std::declval<const VocabData&>(),
        std::declval<const llmoo_c_tensor_view_t*>(),
        std::declval<size_t>(),
        std::declval<const std::unordered_set<std::string>&>(),
        std::declval<ModelConfig&>(),
        std::declval<VocabData&>(),
        std::declval<TensorShapeMap&>()))>> : std::true_type {};

template <typename Traits>
struct PluginVtableBuilder {
    static HandleImpl* unwrap(llmoo_backend_handle_t* h) noexcept {
        return reinterpret_cast<HandleImpl*>(h);
    }
    static const HandleImpl* unwrap_c(const llmoo_backend_handle_t* h) noexcept {
        return reinterpret_cast<const HandleImpl*>(h);
    }

    static int32_t probe_available() {
        try {
            return Traits::probe_available() ? 1 : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t probe_hardware_spec_json(llmoo_c_bytes_sink_fn out_sink, void* sink_ctx) {
        try {
            static std::mutex  s_mu;
            static bool        s_cached = false;
            static std::string s_json;
            std::string json;
            {
                std::lock_guard<std::mutex> lk(s_mu);
                if (!s_cached) {
                    if (Traits::probe_available()) {
                        auto b = Traits::create_instance();
                        if (b) {
                            s_json = plugin_codec::to_json_hw_spec(b->hardware_spec()).dump();
                        }
                    }
                    if (s_json.empty()) {
                        HardwareSpec hw;
                        hw.device_name = Traits::kDisplayName;
                        s_json = plugin_codec::to_json_hw_spec(hw).dump();
                    }
                    s_cached = true;
                }
                json = s_json;
            }
            return emit_string(json, out_sink, sink_ctx);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static llmoo_backend_handle_t* create(const char* options_json, size_t options_len) {
        try {
            auto inst = Traits::create_instance();
            if (!inst) return nullptr;
            if (options_json && options_len > 0) {
                inst->set_runtime_schedule_json(std::string(options_json, options_len));
            }
            auto* h = new HandleImpl();
            h->backend         = std::move(inst);
            h->default_unified = Traits::kIsUnifiedMemory;
            return reinterpret_cast<llmoo_backend_handle_t*>(h);
        } catch (...) {
            return nullptr;
        }
    }

    static void destroy(llmoo_backend_handle_t* handle) {
        delete unwrap(handle);
    }

    static const char* name(const llmoo_backend_handle_t* handle) {
        const auto* h = unwrap_c(handle);
        if (!h || !h->backend) return Traits::kPluginId;
        return h->backend->name();
    }

    static int32_t hardware_spec_json(const llmoo_backend_handle_t* handle,
                                      llmoo_c_bytes_sink_fn         out_sink,
                                      void*                         sink_ctx) {
        const auto* h = unwrap_c(handle);
        if (!h || !h->backend) return 0;
        try {
            const std::string s = plugin_codec::to_json_hw_spec(h->backend->hardware_spec()).dump();
            return emit_string(s, out_sink, sink_ctx);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t target_capabilities_json(const llmoo_backend_handle_t* handle,
                                            llmoo_c_bytes_sink_fn         out_sink,
                                            void*                         sink_ctx) {
        const auto* h = unwrap_c(handle);
        if (!h || !h->backend) return 0;
        try {
            const std::string s = plugin_codec::to_json_target_caps(h->backend->capabilities()).dump();
            return emit_string(s, out_sink, sink_ctx);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t is_unified_memory_c(const llmoo_backend_handle_t* handle) {
        const auto* h = unwrap_c(handle);
        if (!h || !h->backend) return Traits::kIsUnifiedMemory ? 1 : 0;
        return (h->backend->is_unified_memory() || h->default_unified) ? 1 : 0;
    }

    static int32_t load_parsed_model_c(llmoo_backend_handle_t*      handle,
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
                                       void*                        out_shapes_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            ModelConfig cfg   = plugin_codec::deserialize_model_config(cfg_json, cfg_json_len);
            VocabData   vocab = plugin_codec::deserialize_vocab(vocab_json, vocab_json_len);
            if (max_ctx > 0) cfg.set("n_ctx", max_ctx);

            std::unordered_set<std::string> allow_set;
            if (allowed_weights && n_allowed_weights > 0) {
                allow_set.reserve(n_allowed_weights * 2u);
                for (size_t i = 0; i < n_allowed_weights; ++i) {
                    if (allowed_weights[i]) allow_set.insert(allowed_weights[i]);
                }
            }

            ModelConfig    out_cfg;
            VocabData      out_vocab;
            TensorShapeMap out_shapes;
            bool ok = false;

            if constexpr (HasDirectViewLoader<Traits>::value) {
                ok = Traits::load_parsed_views(*h->backend, cfg, vocab, tensors, n_tensors, allow_set,
                                               out_cfg, out_vocab, out_shapes);
            }
            if (!ok) {
                io::ParsedModel pm;
                pm.format = static_cast<io::ModelFileFormat>(format);
                pm.cfg    = std::move(cfg);
                pm.vocab  = std::move(vocab);
                pm.tensors.reserve(n_tensors);
                for (size_t i = 0; i < n_tensors; ++i) {
                    const auto& tv = tensors[i];
                    if (!tv.name) continue;
                    if (!allow_set.empty() && allow_set.find(tv.name) == allow_set.end()) continue;
                    io::RawTensorData rt;
                    rt.name  = tv.name;
                    rt.dtype = static_cast<DType>(tv.dtype);
                    const int nd = std::clamp(static_cast<int>(tv.n_dims), 0, 8);
                    rt.dims.assign(tv.dims, tv.dims + nd);
                    if (tv.data && tv.byte_size > 0) {
                        rt.bytes.assign(tv.data, tv.data + tv.byte_size);
                    }
                    if (tv.mlx_affine_enabled != 0) {
                        rt.mlx_affine.enabled     = true;
                        rt.mlx_affine.bits        = tv.mlx_bits;
                        rt.mlx_affine.group_size  = tv.mlx_group_size;
                        rt.mlx_affine.scale_dtype = static_cast<DType>(tv.mlx_scale_dtype);
                        if (tv.mlx_scales_data && tv.mlx_scales_bytes > 0) {
                            rt.mlx_affine.scales.assign(tv.mlx_scales_data, tv.mlx_scales_data + tv.mlx_scales_bytes);
                        }
                        if (tv.mlx_biases_data && tv.mlx_biases_bytes > 0) {
                            rt.mlx_affine.biases.assign(tv.mlx_biases_data, tv.mlx_biases_data + tv.mlx_biases_bytes);
                        }
                    }
                    if (tv.fp8_quant_enabled != 0) {
                        rt.fp8_quant.enabled    = true;
                        rt.fp8_quant.is_e5m2    = (tv.fp8_is_e5m2 != 0);
                        rt.fp8_quant.scale_rows = tv.fp8_scale_rows;
                        rt.fp8_quant.scale_cols = tv.fp8_scale_cols;
                        rt.fp8_quant.blk_r      = tv.fp8_blk_r;
                        rt.fp8_quant.blk_c      = tv.fp8_blk_c;
                        if (tv.fp8_scales_f16_data && tv.fp8_scales_f16_count > 0) {
                            rt.fp8_quant.scale_f16.assign(tv.fp8_scales_f16_data,
                                                          tv.fp8_scales_f16_data + tv.fp8_scales_f16_count);
                        }
                    }
                    pm.tensors.push_back(std::move(rt));
                }
                ok = h->backend->load_parsed_model(pm, out_cfg, out_vocab, out_shapes);
            }

            if (!ok) return 0;
            if (!emit_string(plugin_codec::serialize_model_config(out_cfg), out_cfg_sink, out_cfg_ctx)) return 0;
            if (!emit_string(plugin_codec::serialize_vocab(out_vocab), out_vocab_sink, out_vocab_ctx)) return 0;
            if (!emit_string(plugin_codec::serialize_tensor_shapes(out_shapes), out_shapes_sink, out_shapes_ctx)) return 0;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t load_gguf_c(llmoo_backend_handle_t* handle,
                               const char*             gguf_path,
                               int32_t                 max_ctx,
                               llmoo_c_bytes_sink_fn   out_cfg_sink,
                               void*                   out_cfg_ctx,
                               llmoo_c_bytes_sink_fn   out_vocab_sink,
                               void*                   out_vocab_ctx,
                               llmoo_c_bytes_sink_fn   out_shapes_sink,
                               void*                   out_shapes_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend || !gguf_path) return 0;
        try {
            ModelConfig    out_cfg;
            VocabData      out_vocab;
            TensorShapeMap out_shapes;
            if (!h->backend->load_gguf(gguf_path, max_ctx, out_cfg, out_vocab, out_shapes)) return 0;
            if (!emit_string(plugin_codec::serialize_model_config(out_cfg), out_cfg_sink, out_cfg_ctx)) return 0;
            if (!emit_string(plugin_codec::serialize_vocab(out_vocab), out_vocab_sink, out_vocab_ctx)) return 0;
            if (!emit_string(plugin_codec::serialize_tensor_shapes(out_shapes), out_shapes_sink, out_shapes_ctx)) return 0;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t load_pread_streaming_c(llmoo_backend_handle_t* handle,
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
                                          void*                   out_shapes_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend || !pread_fn) return 0;
        try {
            io::PreadFn pread = [pread_fn, pread_ctx](size_t offset, uint8_t* dst, size_t nbytes) -> bool {
                return pread_fn(pread_ctx, offset, dst, nbytes) != 0;
            };
            ModelConfig    out_cfg;
            VocabData      out_vocab;
            TensorShapeMap out_shapes;
            const std::string hint = hint_path ? std::string(hint_path) : std::string();
            if (!h->backend->load_pread_streaming(pread, total_size, max_ctx,
                                                  out_cfg, out_vocab, out_shapes,
                                                  tok_data, tok_size, hint)) {
                return 0;
            }
            if (!emit_string(plugin_codec::serialize_model_config(out_cfg), out_cfg_sink, out_cfg_ctx)) return 0;
            if (!emit_string(plugin_codec::serialize_vocab(out_vocab), out_vocab_sink, out_vocab_ctx)) return 0;
            if (!emit_string(plugin_codec::serialize_tensor_shapes(out_shapes), out_shapes_sink, out_shapes_ctx)) return 0;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t init_empty_c(llmoo_backend_handle_t* handle,
                                const char*             cfg_json,
                                size_t                  cfg_json_len,
                                const char*             params_json,
                                size_t                  params_json_len,
                                uint64_t                seed,
                                llmoo_c_bytes_sink_fn   out_shapes_sink,
                                void*                   out_shapes_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            ModelConfig            cfg    = plugin_codec::deserialize_model_config(cfg_json, cfg_json_len);
            std::vector<ParamSpec> params = plugin_codec::deserialize_param_specs(params_json, params_json_len);
            TensorShapeMap         out_shapes;
            if (!h->backend->init_empty(cfg, params, seed, out_shapes)) return 0;
            return emit_string(plugin_codec::serialize_tensor_shapes(out_shapes), out_shapes_sink, out_shapes_ctx);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t init_caches_c(llmoo_backend_handle_t* handle,
                                 uint64_t                ir_key,
                                 const char*             compiled_ir_json,
                                 size_t                  compiled_ir_json_len) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            return h->backend->init_caches(*ir) ? 1 : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static void reset_caches_c(llmoo_backend_handle_t* handle) {
        auto* h = unwrap(handle);
        if (h && h->backend) h->backend->reset_caches();
    }

    static void truncate_caches_c(llmoo_backend_handle_t* handle, int32_t n_past) {
        auto* h = unwrap(handle);
        if (h && h->backend) h->backend->truncate_caches(n_past);
    }

    static int32_t supports_prefix_truncate_c(const llmoo_backend_handle_t* handle) {
        const auto* h = unwrap_c(handle);
        return (h && h->backend && h->backend->supports_prefix_truncate()) ? 1 : 0;
    }

    static int32_t execute_c(llmoo_backend_handle_t* handle,
                             uint64_t                ir_key,
                             const char*             compiled_ir_json,
                             size_t                  compiled_ir_json_len,
                             const int32_t*          tokens,
                             size_t                  n_tokens,
                             int32_t                 n_past,
                             llmoo_c_float_sink_fn   out_logits_sink,
                             void*                   out_logits_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<int32_t> tok_vec;
            if (tokens && n_tokens > 0) tok_vec.assign(tokens, tokens + n_tokens);
            std::vector<float> logits;
            if (!h->backend->execute(*ir, tok_vec, n_past, logits)) return 0;
            if (out_logits_sink && !out_logits_sink(out_logits_ctx, logits.data(), logits.size())) return 0;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t execute_greedy_c(llmoo_backend_handle_t* handle,
                                    uint64_t                ir_key,
                                    const char*             compiled_ir_json,
                                    size_t                  compiled_ir_json_len,
                                    const int32_t*          tokens,
                                    size_t                  n_tokens,
                                    int32_t                 n_past,
                                    int32_t*                out_next_token) {
        auto* h = unwrap(handle);
        if (!h || !h->backend || !out_next_token) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<int32_t> tok_vec;
            if (tokens && n_tokens > 0) tok_vec.assign(tokens, tokens + n_tokens);
            int32_t next_tok = 0;
            if (!h->backend->execute_greedy(*ir, tok_vec, n_past, next_tok)) return 0;
            *out_next_token = next_tok;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t decode_greedy_steps_c(llmoo_backend_handle_t* handle,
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
                                         void*                   out_tokens_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<int32_t> out_toks;
            if (!h->backend->decode_greedy_steps(*ir, first_token, n_past, n_steps,
                                                 eos_id, bos_id, stop_on_eos != 0, out_toks)) {
                return 0;
            }
            if (out_tokens_sink && !out_tokens_sink(out_tokens_ctx, out_toks.data(), out_toks.size())) return 0;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t decode_greedy_steps_stream_c(llmoo_backend_handle_t* handle,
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
                                                void*                   on_token_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::function<bool(int32_t)> cb;
            if (on_token) {
                cb = [on_token, on_token_ctx](int32_t tid) -> bool {
                    return on_token(on_token_ctx, tid) != 0;
                };
            }
            return h->backend->decode_greedy_steps_stream(*ir, first_token, n_past, n_steps,
                                                          eos_id, bos_id, stop_on_eos != 0, cb) ? 1 : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t verify_draft_tokens_c(llmoo_backend_handle_t* handle,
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
                                         void*                   out_next_logits_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend || !out_accepted || !out_next_token) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<int32_t> drafts;
            if (draft_tokens && n_drafts > 0) drafts.assign(draft_tokens, draft_tokens + n_drafts);
            int accepted = 0;
            int32_t next_tok = 0;
            std::vector<float> logits;
            std::vector<float>* logits_ptr = out_next_logits_sink ? &logits : nullptr;
            if (!h->backend->verify_draft_tokens(*ir, anchor_token, drafts, n_past,
                                                 accepted, next_tok, logits_ptr)) {
                return 0;
            }
            *out_accepted   = accepted;
            *out_next_token = next_tok;
            if (out_next_logits_sink && !out_next_logits_sink(out_next_logits_ctx, logits.data(), logits.size())) {
                return 0;
            }
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t execute_subgraph_c(llmoo_backend_handle_t*    handle,
                                      uint64_t                   ir_key,
                                      const char*                compiled_ir_json,
                                      size_t                     compiled_ir_json_len,
                                      int32_t                    op_begin,
                                      int32_t                    op_end,
                                      const int32_t*             tokens,
                                      size_t                     n_tokens,
                                      int32_t                    n_past,
                                      const llmoo_c_slot_view_t* in_slots,
                                      size_t                     n_in_slots,
                                      llmoo_c_slot_sink_fn       out_slot_sink,
                                      void*                      out_slot_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<int32_t> tok_vec;
            if (tokens && n_tokens > 0) tok_vec.assign(tokens, tokens + n_tokens);
            std::unordered_map<std::string, std::vector<float>> in_map;
            for (size_t i = 0; i < n_in_slots; ++i) {
                if (in_slots[i].name) {
                    std::vector<float> vals;
                    if (in_slots[i].data && in_slots[i].count > 0) {
                        vals.assign(in_slots[i].data, in_slots[i].data + in_slots[i].count);
                    }
                    in_map.emplace(in_slots[i].name, std::move(vals));
                }
            }
            std::unordered_map<std::string, std::vector<float>> out_map;
            if (!h->backend->execute_subgraph(*ir, op_begin, op_end, tok_vec, n_past, in_map, out_map)) {
                return 0;
            }
            if (out_slot_sink) {
                for (const auto& kv : out_map) {
                    if (!out_slot_sink(out_slot_ctx, kv.first.c_str(), kv.second.data(), kv.second.size())) {
                        return 0;
                    }
                }
            }
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t forward_batch_c(llmoo_backend_handle_t* handle,
                                   uint64_t                ir_key,
                                   const char*             compiled_ir_json,
                                   size_t                  compiled_ir_json_len,
                                   const float*            inputs,
                                   size_t                  n_inputs,
                                   int32_t                 batch_size,
                                   llmoo_c_float_sink_fn   out_logits_sink,
                                   void*                   out_logits_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<float> in_vec;
            if (inputs && n_inputs > 0) in_vec.assign(inputs, inputs + n_inputs);
            std::vector<float> out_logits;
            if (!h->backend->forward_batch(*ir, in_vec, batch_size, out_logits)) return 0;
            if (out_logits_sink && !out_logits_sink(out_logits_ctx, out_logits.data(), out_logits.size())) return 0;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t train_step_c(llmoo_backend_handle_t*  handle,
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
                                llmoo_c_train_metrics_t* out_metrics) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<float>   in_vec(inputs && n_inputs ? inputs : nullptr,
                                        inputs && n_inputs ? inputs + n_inputs : nullptr);
            std::vector<int32_t> lab_vec(labels && n_labels ? labels : nullptr,
                                         labels && n_labels ? labels + n_labels : nullptr);
            TrainConfig  tcfg = plugin_codec::deserialize_train_config(train_cfg_json, train_cfg_json_len);
            TrainMetrics m{};
            if (!h->backend->train_step(*ir, in_vec, lab_vec, batch_size, tcfg, m)) return 0;
            if (out_metrics) {
                out_metrics->loss     = m.loss;
                out_metrics->accuracy = m.accuracy;
                out_metrics->correct  = m.correct;
                out_metrics->total    = m.total;
            }
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t train_step_tokens_c(llmoo_backend_handle_t*  handle,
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
                                       llmoo_c_train_metrics_t* out_metrics) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<int32_t> tok_vec(tokens && n_tokens ? tokens : nullptr,
                                         tokens && n_tokens ? tokens + n_tokens : nullptr);
            std::vector<int32_t> tgt_vec(targets && n_targets ? targets : nullptr,
                                         targets && n_targets ? targets + n_targets : nullptr);
            TrainConfig  tcfg = plugin_codec::deserialize_train_config(train_cfg_json, train_cfg_json_len);
            TrainMetrics m{};
            if (!h->backend->train_step_tokens(*ir, tok_vec, tgt_vec, tcfg, m, max_grad_norm)) return 0;
            if (out_metrics) {
                out_metrics->loss     = m.loss;
                out_metrics->accuracy = m.accuracy;
                out_metrics->correct  = m.correct;
                out_metrics->total    = m.total;
            }
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t train_step_mse_c(llmoo_backend_handle_t*  handle,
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
                                    llmoo_c_train_metrics_t* out_metrics) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;
            std::vector<float> in_vec(inputs && n_inputs ? inputs : nullptr,
                                      inputs && n_inputs ? inputs + n_inputs : nullptr);
            std::vector<float> tgt_vec(targets && n_targets ? targets : nullptr,
                                       targets && n_targets ? targets + n_targets : nullptr);
            TrainConfig  tcfg = plugin_codec::deserialize_train_config(train_cfg_json, train_cfg_json_len);
            TrainMetrics m{};
            if (!h->backend->train_step_mse(*ir, in_vec, tgt_vec, batch_size, tcfg, m, max_grad_norm)) return 0;
            if (out_metrics) {
                out_metrics->loss     = m.loss;
                out_metrics->accuracy = m.accuracy;
                out_metrics->correct  = m.correct;
                out_metrics->total    = m.total;
            }
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t save_gguf_c(const llmoo_backend_handle_t* handle,
                               const char*                   gguf_path,
                               const char*                   cfg_json,
                               size_t                        cfg_json_len) {
        const auto* h = unwrap_c(handle);
        if (!h || !h->backend || !gguf_path) return 0;
        try {
            ModelConfig cfg = plugin_codec::deserialize_model_config(cfg_json, cfg_json_len);
            return h->backend->save_gguf(gguf_path, cfg) ? 1 : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t export_weights_f32_c(const llmoo_backend_handle_t* handle,
                                        llmoo_c_export_tensor_sink_fn tensor_sink,
                                        void*                         tensor_sink_ctx) {
        const auto* h = unwrap_c(handle);
        if (!h || !h->backend) return 0;
        try {
            std::vector<io::ExportTensorF32> tensors;
            if (!h->backend->export_weights_f32(tensors)) return 0;
            if (tensor_sink) {
                for (const auto& t : tensors) {
                    if (!tensor_sink(tensor_sink_ctx,
                                     t.name.c_str(),
                                     t.dims.data(),
                                     static_cast<int32_t>(t.dims.size()),
                                     t.data.data(),
                                     t.data.size())) {
                        return 0;
                    }
                }
            }
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static void set_profiling_c(llmoo_backend_handle_t* handle, int32_t enabled) {
        auto* h = unwrap(handle);
        if (h && h->backend) h->backend->set_profiling_enabled(enabled != 0);
    }

    static int32_t take_telemetry_json_c(llmoo_backend_handle_t* handle,
                                         llmoo_c_bytes_sink_fn   out_sink,
                                         void*                   sink_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            auto entries = h->backend->take_step_telemetry();
            return emit_string(plugin_codec::serialize_telemetry(entries), out_sink, sink_ctx);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static void set_runtime_schedule_json_c(llmoo_backend_handle_t* handle,
                                            const char*             json,
                                            size_t                  json_len) {
        auto* h = unwrap(handle);
        if (h && h->backend) {
            h->backend->set_runtime_schedule_json(json && json_len > 0 ? std::string(json, json_len) : std::string());
        }
    }

    static void set_mtp_config_c(llmoo_backend_handle_t* handle, int32_t enabled, int32_t n_drafts) {
        auto* h = unwrap(handle);
        if (h && h->backend) h->backend->set_mtp_config(enabled != 0, n_drafts);
    }

    static int32_t has_mtp_c(const llmoo_backend_handle_t* handle) {
        const auto* h = unwrap_c(handle);
        return (h && h->backend && h->backend->has_mtp()) ? 1 : 0;
    }

    static void mtp_stats_c(const llmoo_backend_handle_t* handle, llmoo_c_mtp_stats_t* out_stats) {
        const auto* h = unwrap_c(handle);
        if (!out_stats) return;
        if (!h || !h->backend) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            return;
        }
        const auto st = h->backend->mtp_stats();
        out_stats->total_rounds   = st.total_rounds;
        out_stats->total_drafts   = st.total_drafts;
        out_stats->total_accepted = st.total_accepted;
        out_stats->total_emitted  = st.total_emitted;
    }

    static void reset_mtp_stats_c(llmoo_backend_handle_t* handle) {
        auto* h = unwrap(handle);
        if (h && h->backend) h->backend->reset_mtp_stats();
    }

    static void release_unused_cache_c(llmoo_backend_handle_t* handle) {
        auto* h = unwrap(handle);
        if (h && h->backend) h->backend->release_unused_cache();
    }

    static int32_t save_prefix_state_c(llmoo_backend_handle_t* handle,
                                       const char*             path,
                                       const int32_t*          tokens,
                                       size_t                  n_tokens) {
        auto* h = unwrap(handle);
        if (!h || !h->backend || !path) return 0;
        try {
            std::vector<int32_t> tok_vec;
            if (tokens && n_tokens > 0) tok_vec.assign(tokens, tokens + n_tokens);
            return h->backend->save_prefix_state(std::string(path), tok_vec) ? 1 : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t load_prefix_state_c(llmoo_backend_handle_t* handle,
                                       const char*             path,
                                       llmoo_c_i32_sink_fn     out_tokens_sink,
                                       void*                   out_tokens_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend || !path) return 0;
        try {
            std::vector<int32_t> out_toks;
            if (!h->backend->load_prefix_state(std::string(path), out_toks)) return 0;
            if (out_tokens_sink && !out_tokens_sink(out_tokens_ctx, out_toks.data(), out_toks.size())) return 0;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t execute_shared_prefix_c(llmoo_backend_handle_t* handle,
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
                                           void*                   out_result_json_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend) return 0;
        try {
            CompiledIR base_scratch;
            const CompiledIR* base_ir = resolve_ir(h, base_ir_key, base_ir_json, base_ir_json_len, base_scratch);
            CompiledSharedPrefixIR sp_scratch;
            const CompiledSharedPrefixIR* sp_ir = resolve_sp_ir(h, sp_ir_key, sp_ir_json, sp_ir_json_len, sp_scratch);
            if (!base_ir || !sp_ir) return 0;

            std::vector<int32_t> pref;
            if (prefix_tokens && n_prefix_tokens > 0) pref.assign(prefix_tokens, prefix_tokens + n_prefix_tokens);

            std::vector<std::vector<int32_t>> suffixes(n_suffixes);
            if (suffix_offsets && n_suffixes > 0) {
                for (size_t i = 0; i < n_suffixes; ++i) {
                    const int32_t b = suffix_offsets[i];
                    const int32_t e = suffix_offsets[i + 1u];
                    if (suffix_tokens_flat && e > b) {
                        suffixes[i].assign(suffix_tokens_flat + b, suffix_tokens_flat + e);
                    }
                }
            }

            std::vector<int> eos_vec;
            if (eos_ids && n_eos_ids > 0) {
                eos_vec.reserve(n_eos_ids);
                for (size_t i = 0; i < n_eos_ids; ++i) eos_vec.push_back(static_cast<int>(eos_ids[i]));
            }

            Backend::SharedPrefixResult res;
            if (!h->backend->execute_shared_prefix_batch(*base_ir, *sp_ir, pref, suffixes,
                                                         max_new_tokens, eos_id, bos_id, eos_vec, res)) {
                return 0;
            }
            return emit_string(plugin_codec::serialize_shared_prefix_result(res),
                               out_result_json_sink, out_result_json_ctx);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static int32_t execute_ragged_paged_c(llmoo_backend_handle_t*          handle,
                                          uint64_t                         ir_key,
                                          const char*                      compiled_ir_json,
                                          size_t                           compiled_ir_json_len,
                                          const llmoo_c_ragged_envelope_t* env_c,
                                          const llmoo_c_paged_pool_view_t* pool_view,
                                          llmoo_c_float_sink_fn            out_logits_sink,
                                          void*                            out_logits_ctx) {
        auto* h = unwrap(handle);
        if (!h || !h->backend || !env_c || !pool_view) return 0;
        try {
            CompiledIR scratch;
            const CompiledIR* ir = resolve_ir(h, ir_key, compiled_ir_json, compiled_ir_json_len, scratch);
            if (!ir) return 0;

            RaggedBatchEnvelope env;
            if (env_c->tokens_flat && env_c->n_tokens > 0) {
                env.tokens_flat.assign(env_c->tokens_flat, env_c->tokens_flat + env_c->n_tokens);
            }
            if (env_c->pos_ids && env_c->n_tokens > 0) {
                env.pos_ids.assign(env_c->pos_ids, env_c->pos_ids + env_c->n_tokens);
            }
            if (env_c->seq_ids && env_c->n_tokens > 0) {
                env.seq_ids.assign(env_c->seq_ids, env_c->seq_ids + env_c->n_tokens);
            }
            if (env_c->cu_seqlens && env_c->n_seqs > 0) {
                env.cu_seqlens.assign(env_c->cu_seqlens, env_c->cu_seqlens + env_c->n_seqs + 1u);
            }
            if (env_c->context_lens && env_c->n_seqs > 0) {
                env.context_lens.assign(env_c->context_lens, env_c->context_lens + env_c->n_seqs);
            }
            if (env_c->page_table_offsets && env_c->n_seqs > 0) {
                env.page_tables.resize(env_c->n_seqs);
                for (size_t b = 0; b < env_c->n_seqs; ++b) {
                    const int32_t pb = env_c->page_table_offsets[b];
                    const int32_t pe = env_c->page_table_offsets[b + 1u];
                    if (env_c->page_tables_flat && pe > pb) {
                        env.page_tables[b].assign(env_c->page_tables_flat + pb, env_c->page_tables_flat + pe);
                    }
                }
            }
            if (env_c->state_slots && env_c->n_state_slots > 0) {
                env.state_slots.assign(env_c->state_slots, env_c->state_slots + env_c->n_state_slots);
            }

            // Maintain a stable per-pool_id mirror so GPU backends preserve their device-resident KV pool
            auto& cp = h->paged_pools[pool_view->pool_id];
            const bool shape_changed = !cp.initialized ||
                                       cp.num_pages != pool_view->num_pages ||
                                       cp.page_size != pool_view->page_size ||
                                       cp.max_concurrent_seqs != pool_view->max_concurrent_seqs;
            if (shape_changed) {
                if (!cp.pool.init(*ir, pool_view->num_pages, pool_view->page_size, pool_view->max_concurrent_seqs)) {
                    return 0;
                }
                cp.initialized         = true;
                cp.last_reset_gen      = pool_view->reset_generation;
                cp.num_pages           = pool_view->num_pages;
                cp.page_size           = pool_view->page_size;
                cp.max_concurrent_seqs = pool_view->max_concurrent_seqs;
            } else if (cp.last_reset_gen != pool_view->reset_generation) {
                cp.pool.reset();
                cp.last_reset_gen = pool_view->reset_generation;
            }

            // Sync active SlotState rows in from caller-owned PagedKvPool (captures fresh zeroed slots)
            auto sync_slot_banks = [&](bool host_to_plugin) {
                if (!pool_view->slot_banks || pool_view->n_slot_banks == 0) return;
                for (size_t i = 0; i < pool_view->n_slot_banks; ++i) {
                    const auto& sv = pool_view->slot_banks[i];
                    if (!sv.name || !sv.layer_ptrs) continue;
                    auto* sb = cp.pool.find_slot_bank(sv.name);
                    if (!sb) continue;
                    const size_t stride = static_cast<size_t>(sb->state_len) * static_cast<size_t>(sb->feature_dim);
                    const size_t n_lay  = std::min<size_t>(sb->layers.size(), static_cast<size_t>(sv.n_layers));
                    for (size_t l = 0; l < n_lay; ++l) {
                        float* host_buf = sv.layer_ptrs[l];
                        if (!host_buf) continue;
                        if (env.state_slots.empty()) {
                            const size_t cnt = std::min(sb->layers[l].size(), sv.layer_elems);
                            if (host_to_plugin) std::copy_n(host_buf, cnt, sb->layers[l].data());
                            else                std::copy_n(sb->layers[l].data(), cnt, host_buf);
                        } else {
                            for (int32_t slot : env.state_slots) {
                                if (slot < 0 || slot >= sb->max_concurrent_seqs) continue;
                                const size_t off = static_cast<size_t>(slot) * stride;
                                if (off + stride > sv.layer_elems || off + stride > sb->layers[l].size()) continue;
                                if (host_to_plugin) {
                                    std::copy_n(host_buf + off, stride, sb->layers[l].data() + off);
                                } else {
                                    std::copy_n(sb->layers[l].data() + off, stride, host_buf + off);
                                }
                            }
                        }
                    }
                }
            };

            sync_slot_banks(/*host_to_plugin=*/true);

            std::vector<float> out_logits;
            if (!h->backend->execute_ragged_paged(*ir, env, cp.pool, out_logits)) return 0;

            sync_slot_banks(/*host_to_plugin=*/false);

            if (out_logits_sink && !out_logits_sink(out_logits_ctx, out_logits.data(), out_logits.size())) return 0;
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/plugin] bridge exception: %s\n", e.what());
            return 0;
        } catch (...) {
            std::fprintf(stderr, "[llmoo/plugin] bridge unknown exception\n");
            return 0;
        }
    }

    static const llmoo_backend_plugin_v1* get_vtable() noexcept {
        static const llmoo_backend_plugin_v1 kVtable = {
            LLMOO_PLUGIN_ABI_VERSION,
            sizeof(llmoo_backend_plugin_v1),
            Traits::kPluginId,
            Traits::kDisplayName,
            Traits::kPriority,
            Traits::kIsUnifiedMemory ? 1 : 0,
            &probe_available,
            &probe_hardware_spec_json,
            &create,
            &destroy,
            &name,
            &hardware_spec_json,
            &target_capabilities_json,
            &is_unified_memory_c,
            &load_parsed_model_c,
            &load_gguf_c,
            &load_pread_streaming_c,
            &init_empty_c,
            &init_caches_c,
            &reset_caches_c,
            &truncate_caches_c,
            &supports_prefix_truncate_c,
            &execute_c,
            &execute_greedy_c,
            &decode_greedy_steps_c,
            &decode_greedy_steps_stream_c,
            &verify_draft_tokens_c,
            &execute_subgraph_c,
            &forward_batch_c,
            &train_step_c,
            &train_step_tokens_c,
            &train_step_mse_c,
            &save_gguf_c,
            &export_weights_f32_c,
            &set_profiling_c,
            &take_telemetry_json_c,
            &set_runtime_schedule_json_c,
            &set_mtp_config_c,
            &has_mtp_c,
            &mtp_stats_c,
            &reset_mtp_stats_c,
            &release_unused_cache_c,
            &save_prefix_state_c,
            &load_prefix_state_c,
            &execute_shared_prefix_c,
            &execute_ragged_paged_c,
        };
        return &kVtable;
    }
};

} // namespace plugin_bridge
} // namespace llmoo
