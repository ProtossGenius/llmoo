// FILE_PATH: src/backend/cuda/gguf_loader.hpp
#pragma once

#include "llmoo/core/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::cuda_detail {

enum class GgufValueType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

enum class GgmlTensorType : uint32_t {
    F32    = 0,
    F16    = 1,
    Q4_0   = 2,
    Q4_1   = 3,
    Q5_0   = 6,
    Q5_1   = 7,
    Q8_0   = 8,
    Q2_K   = 10,
    Q3_K   = 11,
    Q4_K   = 12,
    Q5_K   = 13,
    Q6_K   = 14,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16   = 30,
};

inline DType ggml_tensor_type_to_dtype(GgmlTensorType t) noexcept {
    switch (t) {
        case GgmlTensorType::F32:    return DType::F32;
        case GgmlTensorType::F16:    return DType::F16;
        case GgmlTensorType::BF16:   return DType::BF16;
        case GgmlTensorType::Q4_0:   return DType::Q4_0;
        case GgmlTensorType::Q4_1:   return DType::Q4_1;
        case GgmlTensorType::Q5_0:   return DType::Q5_0;
        case GgmlTensorType::Q5_1:   return DType::Q5_1;
        case GgmlTensorType::Q8_0:   return DType::Q8_0;
        case GgmlTensorType::Q2_K:   return DType::Q2_K;
        case GgmlTensorType::Q3_K:   return DType::Q3_K;
        case GgmlTensorType::Q4_K:   return DType::Q4_K;
        case GgmlTensorType::Q5_K:   return DType::Q5_K;
        case GgmlTensorType::Q6_K:   return DType::Q6_K;
        case GgmlTensorType::IQ4_NL: return DType::IQ4_NL;
        case GgmlTensorType::IQ4_XS: return DType::IQ4_XS;
    }
    return DType::UNKNOWN;
}

struct GgufTensorInfo {
    std::string          name;
    std::vector<int64_t> dims; // GGML order: [ne0 (in), ne1 (out), ...]
    GgmlTensorType       type   = GgmlTensorType::F32;
    uint64_t             offset = 0; // relative to data_offset

    int64_t numel() const {
        if (dims.empty()) return 0;
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        return n;
    }

    size_t nbytes() const {
        const size_t n = static_cast<size_t>(numel());
        switch (type) {
            case GgmlTensorType::F32:    return n * 4;
            case GgmlTensorType::F16:    return n * 2;
            case GgmlTensorType::BF16:   return n * 2;
            case GgmlTensorType::Q8_0:   return (n / 32)  * 34;
            case GgmlTensorType::Q4_0:   return (n / 32)  * 18;
            case GgmlTensorType::Q4_1:   return (n / 32)  * 20;
            case GgmlTensorType::Q5_0:   return (n / 32)  * 22;
            case GgmlTensorType::Q5_1:   return (n / 32)  * 24;
            case GgmlTensorType::Q2_K:   return (n / 256) * 84;
            case GgmlTensorType::Q3_K:   return (n / 256) * 110;
            case GgmlTensorType::Q4_K:   return (n / 256) * 144;
            case GgmlTensorType::Q5_K:   return (n / 256) * 176;
            case GgmlTensorType::Q6_K:   return (n / 256) * 210;
            case GgmlTensorType::IQ4_NL: return (n / 32)  * 18;
            case GgmlTensorType::IQ4_XS: return (n / 256) * 136;
        }
        return 0;
    }
};

struct GgufFile {
    uint32_t version     = 3;
    uint64_t alignment   = 32;
    uint64_t data_offset = 0;

    std::unordered_map<std::string, int64_t>                  kv_int;
    std::unordered_map<std::string, double>                   kv_float;
    std::unordered_map<std::string, std::string>              kv_str;
    std::unordered_map<std::string, std::vector<std::string>> kv_str_arr;
    std::unordered_map<std::string, std::vector<float>>       kv_f32_arr;
    std::unordered_map<std::string, std::vector<int32_t>>     kv_i32_arr;

    std::vector<GgufTensorInfo> tensors;

    int get_int(const std::string& key, int def_val) const {
        auto it = kv_int.find(key);
        return (it == kv_int.end()) ? def_val : static_cast<int>(it->second);
    }

    float get_float(const std::string& key, float def_val) const {
        auto it = kv_float.find(key);
        return (it == kv_float.end()) ? def_val : static_cast<float>(it->second);
    }

    std::string get_str(const std::string& key, const std::string& def_val) const {
        auto it = kv_str.find(key);
        return (it == kv_str.end()) ? def_val : it->second;
    }
};

// 将解析到的全部 GGUF KV 动态填充到 ModelConfig 并执行标准键归一化
inline void populate_model_config(const GgufFile& gf, ModelConfig& out_cfg, int max_ctx_padded = 0) {
    out_cfg.clear();
    for (const auto& [k, v] : gf.kv_int)   out_cfg.set(k, v);
    for (const auto& [k, v] : gf.kv_float) out_cfg.set(k, v);
    for (const auto& [k, v] : gf.kv_str)   out_cfg.set(k, v);
    normalize_gguf_config(out_cfg, max_ctx_padded);
}

inline bool read_exact(FILE* fp, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, fp) == n;
}

template <typename T>
inline bool read_pod(FILE* fp, T& out) {
    return read_exact(fp, &out, sizeof(T));
}

inline bool read_gguf_string(FILE* fp, std::string& out) {
    uint64_t len = 0;
    if (!read_pod(fp, len)) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0 && !read_exact(fp, out.data(), static_cast<size_t>(len))) return false;
    return true;
}

inline bool skip_gguf_value(FILE* fp, GgufValueType vtype) {
    switch (vtype) {
        case GgufValueType::UINT8:
        case GgufValueType::INT8:
        case GgufValueType::BOOL:
            return std::fseek(fp, 1, SEEK_CUR) == 0;
        case GgufValueType::UINT16:
        case GgufValueType::INT16:
            return std::fseek(fp, 2, SEEK_CUR) == 0;
        case GgufValueType::UINT32:
        case GgufValueType::INT32:
        case GgufValueType::FLOAT32:
            return std::fseek(fp, 4, SEEK_CUR) == 0;
        case GgufValueType::UINT64:
        case GgufValueType::INT64:
        case GgufValueType::FLOAT64:
            return std::fseek(fp, 8, SEEK_CUR) == 0;
        case GgufValueType::STRING: {
            uint64_t len = 0;
            if (!read_pod(fp, len)) return false;
            return std::fseek(fp, static_cast<long>(len), SEEK_CUR) == 0;
        }
        case GgufValueType::ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count     = 0;
            if (!read_pod(fp, elem_type) || !read_pod(fp, count)) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_value(fp, static_cast<GgufValueType>(elem_type))) return false;
            }
            return true;
        }
    }
    return false;
}

inline bool parse_gguf_header(const char* path, GgufFile& out) {
    out = GgufFile{};
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;

    char magic[4] = {};
    if (!read_exact(fp, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fclose(fp);
        return false;
    }

    uint64_t n_tensors = 0;
    uint64_t n_kv      = 0;
    if (!read_pod(fp, out.version) || !read_pod(fp, n_tensors) || !read_pod(fp, n_kv)) {
        std::fclose(fp);
        return false;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t    raw_type = 0;
        if (!read_gguf_string(fp, key) || !read_pod(fp, raw_type)) {
            std::fclose(fp);
            return false;
        }
        const auto vtype = static_cast<GgufValueType>(raw_type);
        switch (vtype) {
            case GgufValueType::UINT8:   { uint8_t  v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = v; break; }
            case GgufValueType::INT8:    { int8_t   v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = v; break; }
            case GgufValueType::UINT16:  { uint16_t v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = v; break; }
            case GgufValueType::INT16:   { int16_t  v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = v; break; }
            case GgufValueType::UINT32:  { uint32_t v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = v; break; }
            case GgufValueType::INT32:   { int32_t  v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = v; break; }
            case GgufValueType::UINT64:  { uint64_t v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = static_cast<int64_t>(v); break; }
            case GgufValueType::INT64:   { int64_t  v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = v; break; }
            case GgufValueType::BOOL:    { uint8_t  v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_int[key] = v; break; }
            case GgufValueType::FLOAT32: { float    v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_float[key] = v; break; }
            case GgufValueType::FLOAT64: { double   v; if (!read_pod(fp, v)) { std::fclose(fp); return false; } out.kv_float[key] = v; break; }
            case GgufValueType::STRING:  { std::string v; if (!read_gguf_string(fp, v)) { std::fclose(fp); return false; } out.kv_str[key] = std::move(v); break; }
            case GgufValueType::ARRAY: {
                uint32_t elem_type_raw = 0;
                uint64_t count         = 0;
                if (!read_pod(fp, elem_type_raw) || !read_pod(fp, count)) {
                    std::fclose(fp);
                    return false;
                }
                const auto etype = static_cast<GgufValueType>(elem_type_raw);
                if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") {
                    auto& arr = out.kv_str_arr[key];
                    arr.resize(static_cast<size_t>(count));
                    for (uint64_t j = 0; j < count; ++j) {
                        if (!read_gguf_string(fp, arr[static_cast<size_t>(j)])) { std::fclose(fp); return false; }
                    }
                } else if (key == "tokenizer.ggml.scores" && etype == GgufValueType::FLOAT32) {
                    auto& arr = out.kv_f32_arr[key];
                    arr.resize(static_cast<size_t>(count));
                    if (count > 0 && !read_exact(fp, arr.data(), static_cast<size_t>(count) * sizeof(float))) {
                        std::fclose(fp);
                        return false;
                    }
                } else if (key == "tokenizer.ggml.token_type" && etype == GgufValueType::INT32) {
                    auto& arr = out.kv_i32_arr[key];
                    arr.resize(static_cast<size_t>(count));
                    if (count > 0 && !read_exact(fp, arr.data(), static_cast<size_t>(count) * sizeof(int32_t))) {
                        std::fclose(fp);
                        return false;
                    }
                } else {
                    for (uint64_t j = 0; j < count; ++j) {
                        if (!skip_gguf_value(fp, etype)) { std::fclose(fp); return false; }
                    }
                }
                break;
            }
        }
    }

    auto ait = out.kv_int.find("general.alignment");
    if (ait != out.kv_int.end() && ait->second > 0) {
        out.alignment = static_cast<uint64_t>(ait->second);
    }

    out.tensors.resize(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto& ti = out.tensors[static_cast<size_t>(i)];
        uint32_t n_dims = 0;
        uint32_t raw_t  = 0;
        if (!read_gguf_string(fp, ti.name) || !read_pod(fp, n_dims)) {
            std::fclose(fp);
            return false;
        }
        ti.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!read_pod(fp, dim)) { std::fclose(fp); return false; }
            ti.dims[d] = static_cast<int64_t>(dim);
        }
        if (!read_pod(fp, raw_t) || !read_pod(fp, ti.offset)) {
            std::fclose(fp);
            return false;
        }
        ti.type = static_cast<GgmlTensorType>(raw_t);
    }

    const long pos = std::ftell(fp);
    std::fclose(fp);
    if (pos < 0) return false;
    const uint64_t upos = static_cast<uint64_t>(pos);
    const uint64_t rem  = upos % out.alignment;
    out.data_offset     = (rem == 0) ? upos : (upos + out.alignment - rem);
    return true;
}

// 将 GGUF 原始 Q8_0 (每块 34 字节: uint16_t d + int8_t qs[32]) 拆分为 16-byte 对齐的 SoA 布局：
//   qs_out: [n_blocks * 32] int8_t（供 GPU 128-bit int4 向量化加载 + __dp4a）
//   d_out:  [n_blocks]      uint16_t (FP16 scale)
inline void repack_q8_0_to_soa(const uint8_t*         raw_bytes,
                               size_t                 n_blocks,
                               std::vector<int8_t>&   qs_out,
                               std::vector<uint16_t>& d_out) {
    qs_out.resize(n_blocks * 32);
    d_out.resize(n_blocks);
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* src = raw_bytes + b * 34;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, src, 2);
        d_out[b] = d_bits;
        std::memcpy(qs_out.data() + b * 32, src + 2, 32);
    }
}

// 轻量 GGUF v3 F32 导出器（用于训练权重保存与单元测试验证）
struct GgufWriteTensor {
    std::string          name;
    std::vector<int64_t> dims;
    const float*         data = nullptr;
    size_t               numel = 0;
};

inline bool write_gguf_f32(const char*                        path,
                           const ModelConfig&                 cfg,
                           const std::vector<GgufWriteTensor>& tensors) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;

    auto write_bytes = [&](const void* p, size_t n) -> bool {
        return n == 0 || std::fwrite(p, 1, n, fp) == n;
    };
    auto write_u32 = [&](uint32_t v) { return write_bytes(&v, 4); };
    auto write_i32 = [&](int32_t  v) { return write_bytes(&v, 4); };
    auto write_u64 = [&](uint64_t v) { return write_bytes(&v, 8); };
    auto write_str = [&](const std::string& s) {
        return write_u64(s.size()) && write_bytes(s.data(), s.size());
    };
    auto write_kv_str = [&](const std::string& k, const std::string& v) {
        return write_str(k) && write_u32(static_cast<uint32_t>(GgufValueType::STRING)) && write_str(v);
    };
    auto write_i64 = [&](int64_t v) { return write_bytes(&v, 8); };
    auto write_f32 = [&](float v)   { return write_bytes(&v, 4); };
    auto write_u8  = [&](uint8_t v) { return write_bytes(&v, 1); };
    auto write_kv_i64 = [&](const std::string& k, int64_t v) {
        return write_str(k) && write_u32(static_cast<uint32_t>(GgufValueType::INT64)) && write_i64(v);
    };
    auto write_kv_f32 = [&](const std::string& k, float v) {
        return write_str(k) && write_u32(static_cast<uint32_t>(GgufValueType::FLOAT32)) && write_f32(v);
    };
    auto write_kv_bool = [&](const std::string& k, bool v) {
        return write_str(k) && write_u32(static_cast<uint32_t>(GgufValueType::BOOL)) && write_u8(v ? 1 : 0);
    };

    const std::string arch = cfg.arch.empty() ? "mlp" : cfg.arch;
    const std::string arch_prefix = arch + ".";

    struct KvEntry {
        std::string   key;
        GgufValueType type;
        int64_t       i64 = 0;
        float         f32 = 0.0f;
        bool          b   = false;
        std::string   str;
    };
    std::vector<KvEntry> kvs;
    kvs.push_back({"general.architecture", GgufValueType::STRING, 0, 0.0f, false, arch});
    kvs.push_back({"llmoo.config_json",    GgufValueType::STRING, 0, 0.0f, false, cfg.to_json()});

    if (cfg.raw().is_object()) {
        for (auto it = cfg.raw().begin(); it != cfg.raw().end(); ++it) {
            const std::string& k = it.key();
            if (k == "arch" || k == "general.architecture" || k == "llmoo.config_json") continue;
            const std::string full_k = (k.find('.') != std::string::npos) ? k : (arch_prefix + k);
            const auto& v = it.value();
            if (v.is_boolean()) {
                kvs.push_back({full_k, GgufValueType::BOOL, 0, 0.0f, v.get<bool>(), ""});
            } else if (v.is_number_integer()) {
                kvs.push_back({full_k, GgufValueType::INT64, v.get<int64_t>(), 0.0f, false, ""});
            } else if (v.is_number_float()) {
                kvs.push_back({full_k, GgufValueType::FLOAT32, 0, v.get<float>(), false, ""});
            } else if (v.is_string()) {
                kvs.push_back({full_k, GgufValueType::STRING, 0, 0.0f, false, v.get<std::string>()});
            }
        }
    }

    if (!write_bytes("GGUF", 4) || !write_u32(3) ||
        !write_u64(tensors.size()) || !write_u64(kvs.size())) {
        std::fclose(fp);
        return false;
    }

    for (const auto& kv : kvs) {
        bool ok = false;
        switch (kv.type) {
            case GgufValueType::STRING:  ok = write_kv_str(kv.key, kv.str); break;
            case GgufValueType::INT64:   ok = write_kv_i64(kv.key, kv.i64); break;
            case GgufValueType::FLOAT32: ok = write_kv_f32(kv.key, kv.f32); break;
            case GgufValueType::BOOL:    ok = write_kv_bool(kv.key, kv.b);  break;
            default:                     ok = true; break;
        }
        if (!ok) {
            std::fclose(fp);
            return false;
        }
    }

    constexpr uint64_t kAlign = 32;
    auto align_up = [](uint64_t x) { return ((x + kAlign - 1) / kAlign) * kAlign; };

    uint64_t cur_off = 0;
    for (const auto& t : tensors) {
        if (!write_str(t.name) || !write_u32(static_cast<uint32_t>(t.dims.size()))) {
            std::fclose(fp);
            return false;
        }
        for (int64_t d : t.dims) {
            if (!write_u64(static_cast<uint64_t>(d))) { std::fclose(fp); return false; }
        }
        if (!write_u32(static_cast<uint32_t>(GgmlTensorType::F32)) || !write_u64(cur_off)) {
            std::fclose(fp);
            return false;
        }
        cur_off = align_up(cur_off + t.numel * sizeof(float));
    }

    const long pos = std::ftell(fp);
    if (pos < 0) { std::fclose(fp); return false; }
    const uint64_t pad0 = align_up(static_cast<uint64_t>(pos)) - static_cast<uint64_t>(pos);
    std::vector<uint8_t> zeros(kAlign, 0);
    if (pad0 > 0 && !write_bytes(zeros.data(), static_cast<size_t>(pad0))) {
        std::fclose(fp);
        return false;
    }

    for (const auto& t : tensors) {
        const size_t nbytes = t.numel * sizeof(float);
        if (!write_bytes(t.data, nbytes)) { std::fclose(fp); return false; }
        const size_t pad = static_cast<size_t>(align_up(nbytes) - nbytes);
        if (pad > 0 && !write_bytes(zeros.data(), pad)) { std::fclose(fp); return false; }
    }

    std::fclose(fp);
    return true;
}

} // namespace llmoo::cuda_detail
