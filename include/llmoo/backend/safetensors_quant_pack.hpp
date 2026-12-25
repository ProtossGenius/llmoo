// FILE_PATH: include/llmoo/backend/safetensors_quant_pack.hpp
// Zero-Inflation Quantized Safetensors GPU Payload Packing & Low-RAM Streaming pread Reader
// Supports: GPTQ-4/8, AWQ-4/8, MLX-Affine-4/8 (gs in {32, 64, 128}), and FP8 E4M3/E5M2 + weight_scale_inv.
// Compatible with C++17/C++20, CUDA 12/13 (nvcc), and ROCm 7.1 (hipcc / clang 21).
#pragma once

#include "llmoo/core/json.hpp"

#if !defined(LLMOO_ST_QUANT_NO_MODEL_IO) && __has_include(<nlohmann/json.hpp>) && __has_include("llmoo/io/model_io.hpp")
#include "llmoo/io/model_io.hpp"
#define LLMOO_ST_QUANT_HAS_MODEL_IO 1
#else
#define LLMOO_ST_QUANT_HAS_MODEL_IO 0
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace llmoo::st_quant {

// ============================================================================
// 1. Unified Zero-Inflation Quantized Safetensors GPU Payload Descriptors
// ============================================================================
enum class StQuantFormat : uint8_t {
    None     = 0, // Dense / passthrough tensor (F32 / F16 / BF16 / I32)
    AffineQ4 = 1, // 4-bit half-split coalesced nibbles (16B/32w) + per-group half2(sc, bi' = bi + 8*sc)
    AffineQ8 = 2, // 8-bit signed int8 (s_q = u_q ^ 0x80) (1B/w)  + per-group half2(sc, bi' = bi + 128*sc)
    Fp8E4M3  = 3, // Raw OCP FP8 E4M3FN uint8 (1B/w) + compact FP16 weight_scale_inv table
    Fp8E5M2  = 4, // Raw IEEE/OCP FP8 E5M2 uint8 (1B/w) + compact FP16 weight_scale_inv table
};

enum class StScaleDType : uint8_t {
    F16  = 0,
    BF16 = 1,
    F32  = 2,
};

constexpr const char* st_quant_format_name(StQuantFormat fmt) noexcept {
    switch (fmt) {
        case StQuantFormat::None:     return "None";
        case StQuantFormat::AffineQ4: return "ST_AFFINE_Q4";
        case StQuantFormat::AffineQ8: return "ST_AFFINE_Q8";
        case StQuantFormat::Fp8E4M3:  return "ST_FP8_E4M3";
        case StQuantFormat::Fp8E5M2:  return "ST_FP8_E5M2";
    }
    return "Unknown";
}

constexpr bool st_quant_is_affine(StQuantFormat fmt) noexcept {
    return fmt == StQuantFormat::AffineQ4 || fmt == StQuantFormat::AffineQ8;
}

constexpr bool st_quant_is_fp8(StQuantFormat fmt) noexcept {
    return fmt == StQuantFormat::Fp8E4M3 || fmt == StQuantFormat::Fp8E5M2;
}

// Compact POD descriptor embeddable directly inside CUDA/ROCm DeviceWeight structs
struct StQuantDesc {
    StQuantFormat format     = StQuantFormat::None;
    int           out_dim    = 0;
    int           in_dim     = 0;
    int           group_size = 0; // AffineQ4 / AffineQ8: 32, 64, or 128
    int           scale_rows = 1; // FP8: rows in scale table (1 for per-tensor)
    int           scale_cols = 1; // FP8: cols in scale table (1 for per-tensor/per-row)
    int           blk_r      = 1; // FP8: output-row block size per scale entry
    int           blk_c      = 1; // FP8: input-col block size per scale entry

    size_t weight_bytes() const noexcept {
        if (out_dim <= 0 || in_dim <= 0) return 0;
        const size_t nel = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
        switch (format) {
            case StQuantFormat::AffineQ4: return nel / 2u;
            case StQuantFormat::AffineQ8:
            case StQuantFormat::Fp8E4M3:
            case StQuantFormat::Fp8E5M2:  return nel;
            case StQuantFormat::None:     return 0;
        }
        return 0;
    }

    size_t scale_bytes() const noexcept {
        if (out_dim <= 0 || in_dim <= 0) return 0;
        switch (format) {
            case StQuantFormat::AffineQ4:
            case StQuantFormat::AffineQ8: {
                if (group_size <= 0) return 0;
                const size_t n_groups = static_cast<size_t>(in_dim) / static_cast<size_t>(group_size);
                return static_cast<size_t>(out_dim) * n_groups * 4u; // half2(sc, bi')
            }
            case StQuantFormat::Fp8E4M3:
            case StQuantFormat::Fp8E5M2:
                return static_cast<size_t>(std::max(1, scale_rows)) *
                       static_cast<size_t>(std::max(1, scale_cols)) * 2u; // half scale
            case StQuantFormat::None:
                return 0;
        }
        return 0;
    }

    size_t total_bytes() const noexcept {
        return weight_bytes() + scale_bytes();
    }

    double bytes_per_weight() const noexcept {
        if (out_dim <= 0 || in_dim <= 0) return 0.0;
        const double nel = static_cast<double>(out_dim) * static_cast<double>(in_dim);
        return static_cast<double>(total_bytes()) / nel;
    }

    double bits_per_weight() const noexcept {
        return bytes_per_weight() * 8.0;
    }
};

// Host-side zero-inflation packed payload ready for direct cudaMemcpy / hipMemcpy upload.
// - AffineQ4: w_data = uint8_t[out_dim * (in_dim / 2)] (16B half-split per 32-elem sub-block),
//             sb_f16 = uint16_t[out_dim * (in_dim / gs) * 2] = half2(sc, bi' = bi + 8*sc).
// - AffineQ8: w_data = int8_t[out_dim * in_dim] (s_q = u_q ^ 0x80),
//             sb_f16 = uint16_t[out_dim * (in_dim / gs) * 2] = half2(sc, bi' = bi + 128*sc).
// - Fp8E4M3 / Fp8E5M2:
//             w_data = uint8_t[out_dim * in_dim] (raw FP8 payload),
//             sb_f16 = uint16_t[scale_rows * scale_cols] = half(weight_scale_inv).
// - None (passthrough dense tensor from streaming reader):
//             w_data = raw bytes matching dense_dtype ("F32", "F16", "BF16", "I32", ...).
struct StQuantHostPayload {
    std::string          name;
    std::vector<int64_t> dims;        // llmoo convention: 2D linear [in_dim, out_dim], 1D [dim]
    StQuantDesc          desc;
    std::string          dense_dtype; // populated when desc.format == StQuantFormat::None
    std::vector<uint8_t> w_data;
    std::vector<uint16_t> sb_f16;

    size_t gpu_bytes() const noexcept {
        if (desc.format != StQuantFormat::None) {
            return w_data.size() + sb_f16.size() * sizeof(uint16_t);
        }
        return w_data.size();
    }
};

// ============================================================================
// 2. IEEE-754 Half / BF16 / OCP FP8 Bit Conversion Helpers (Zero External Deps)
// ============================================================================
namespace detail {

inline uint16_t rd_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t rd_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int32_t rd_i32_le(const uint8_t* p) noexcept {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t rd_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            float v = 0.0f;
            std::memcpy(&v, &sign, sizeof(float));
            return v;
        }
        const float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    const uint32_t bits = (exp == 31u)
                              ? (sign | 0x7F800000u | (mant << 13))
                              : (sign | ((exp + 112u) << 23) | (mant << 13));
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - new_exp);
        return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13));
    }
    // Round-to-nearest-even for exact half precision
    const uint32_t half_lsb = (mant >> 13) & 1u;
    const uint32_t rounded  = mant + 0x00000FFFu + half_lsb;
    if (rounded & 0x00800000u) {
        const uint32_t bumped_exp = static_cast<uint32_t>(new_exp + 1);
        if (bumped_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (bumped_exp << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (rounded >> 13));
}

inline uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t exp = (x >> 23) & 0xFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>((x >> 16) | ((x & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

// OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant, no Inf; 0x7F/0xFF = NaN, max = +/-448.0)
inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            float v = 0.0f;
            std::memcpy(&v, &sign, 4);
            return v;
        }
        const float v = std::ldexp(static_cast<float>(mant), -9);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

// IEEE/OCP FP8 E5M2 (1 sign, 5 exp bias=15, 2 mant)
inline float fp8_e5m2_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t exp  = (b >> 2) & 0x1Fu;
    const uint32_t mant = b & 0x03u;
    if (exp == 0u) {
        if (mant == 0u) {
            float v = 0.0f;
            std::memcpy(&v, &sign, 4);
            return v;
        }
        const float v = std::ldexp(static_cast<float>(mant), -16);
        return sign ? -v : v;
    }
    const uint32_t bits = (exp == 31u)
                              ? (sign | 0x7F800000u | (mant << 21))
                              : (sign | ((exp + 112u) << 23) | (mant << 21));
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

// Round float32 -> OCP FP8 E4M3FN (handy for tests and quantizers)
inline uint8_t f32_to_fp8_e4m3(float f) noexcept {
    if (std::isnan(f)) return 0x7Fu;
    const uint8_t sign = std::signbit(f) ? 0x80u : 0x00u;
    float ax = std::fabs(f);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu); // max finite = 448.0
    if (ax == 0.0f)   return sign;
    // Subnormal range: < 2^-6 = 0.015625
    if (ax < 0.015625f) {
        int m = static_cast<int>(std::nearbyint(ax * 512.0f)); // 2^9
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u); // smallest normal 2^-6
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int e = 0;
    float frac = std::frexp(ax, &e); // ax = frac * 2^e, frac in [0.5, 1.0)
    // Convert to 1.xxx * 2^(e-1)
    int exp4 = (e - 1) + 7;
    int mant = static_cast<int>(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
    if (mant >= 8) {
        mant = 0;
        ++exp4;
    }
    if (exp4 > 15 || (exp4 == 15 && mant >= 7)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (exp4 <= 0) return sign;
    return static_cast<uint8_t>(sign | ((exp4 & 0x0F) << 3) | (mant & 0x07));
}

// Round float32 -> IEEE/OCP FP8 E5M2
inline uint8_t f32_to_fp8_e5m2(float f) noexcept {
    const uint16_t h = f32_to_fp16_bits(f);
    const uint32_t exp = (h >> 10) & 0x1Fu;
    if (exp == 31u) {
        const uint8_t mant = (h & 0x03FFu) ? 0x01u : 0x00u;
        return static_cast<uint8_t>(((h >> 8) & 0xFCu) | mant);
    }
    // Round bits [7:0] into bits [15:8] (round-to-nearest-even)
    const uint32_t lsb = (h >> 8) & 1u;
    const uint32_t rounded = static_cast<uint32_t>(h & 0x7FFFu) + 0x7Fu + lsb;
    if (rounded >= 0x7C00u) return static_cast<uint8_t>(((h >> 8) & 0x80u) | 0x7Bu); // clamp max finite 57344
    return static_cast<uint8_t>(((h >> 8) & 0x80u) | ((rounded >> 8) & 0x7Fu));
}

inline float read_scale_scalar(const uint8_t* ptr, size_t idx, StScaleDType sdt) noexcept {
    if (sdt == StScaleDType::F16)  return fp16_bits_to_f32(rd_u16_le(ptr + idx * 2u));
    if (sdt == StScaleDType::BF16) return bf16_bits_to_f32(rd_u16_le(ptr + idx * 2u));
    float v = 0.0f;
    std::memcpy(&v, ptr + idx * 4u, 4u);
    return v;
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

inline std::string strip_suffix(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    if (s.size() > n && s.compare(s.size() - n, n, suf) == 0) {
        return s.substr(0, s.size() - n);
    }
    return s;
}

inline std::string normalize_hf_name(const std::string& name) {
    if (name == "model.embed_tokens.weight") return "token_embd.weight";
    if (name == "model.norm.weight")         return "output_norm.weight";
    if (name == "lm_head.weight")            return "output.weight";

    const std::string prefix = "model.layers.";
    if (name.compare(0, prefix.size(), prefix) == 0) {
        const size_t dot = name.find('.', prefix.size());
        if (dot != std::string::npos) {
            const std::string layer = name.substr(prefix.size(), dot - prefix.size());
            const std::string rest  = name.substr(dot + 1);
            const std::string blk   = "blk." + layer + ".";
            if (rest == "input_layernorm.weight")          return blk + "attn_norm.weight";
            if (rest == "post_attention_layernorm.weight") return blk + "ffn_norm.weight";
            if (rest == "self_attn.q_proj.weight")         return blk + "attn_q.weight";
            if (rest == "self_attn.q_proj.bias")           return blk + "attn_q.bias";
            if (rest == "self_attn.k_proj.weight")         return blk + "attn_k.weight";
            if (rest == "self_attn.k_proj.bias")           return blk + "attn_k.bias";
            if (rest == "self_attn.v_proj.weight")         return blk + "attn_v.weight";
            if (rest == "self_attn.v_proj.bias")           return blk + "attn_v.bias";
            if (rest == "self_attn.o_proj.weight")         return blk + "attn_output.weight";
            if (rest == "self_attn.o_proj.bias")           return blk + "attn_output.bias";
            if (rest == "self_attn.q_norm.weight")         return blk + "attn_q_norm.weight";
            if (rest == "self_attn.k_norm.weight")         return blk + "attn_k_norm.weight";
            if (rest == "mlp.gate_proj.weight")            return blk + "ffn_gate.weight";
            if (rest == "mlp.up_proj.weight")              return blk + "ffn_up.weight";
            if (rest == "mlp.down_proj.weight")            return blk + "ffn_down.weight";
        }
    }
    return name;
}

// Low-RAM random-access pread file handle (POSIX pread on Unix/macOS; FILE* fseek fallback on Windows)
struct PreadFile {
#if !defined(_WIN32)
    int fd = -1;
#else
    FILE* fp = nullptr;
#endif
    uint64_t size = 0;

    PreadFile() = default;
    PreadFile(const PreadFile&) = delete;
    PreadFile& operator=(const PreadFile&) = delete;
    PreadFile(PreadFile&& o) noexcept {
#if !defined(_WIN32)
        fd = o.fd; o.fd = -1;
#else
        fp = o.fp; o.fp = nullptr;
#endif
        size = o.size; o.size = 0;
    }
    ~PreadFile() { close(); }

    void close() noexcept {
#if !defined(_WIN32)
        if (fd >= 0) { ::close(fd); fd = -1; }
#else
        if (fp) { std::fclose(fp); fp = nullptr; }
#endif
        size = 0;
    }

    bool open(const std::string& path, std::string* err = nullptr) {
        close();
#if !defined(_WIN32)
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            set_err(err, "Failed to open safetensors file: " + path);
            return false;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            close();
            set_err(err, "Failed to stat safetensors file: " + path);
            return false;
        }
        size = static_cast<uint64_t>(st.st_size);
        return true;
#else
        fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            set_err(err, "Failed to open safetensors file: " + path);
            return false;
        }
        if (std::fseek(fp, 0, SEEK_END) != 0) { close(); return false; }
        const long long sz = std::ftell(fp);
        if (sz < 0) { close(); return false; }
        size = static_cast<uint64_t>(sz);
        return true;
#endif
    }

    bool read_at(uint64_t offset, void* dst, size_t nbytes) const noexcept {
        if (nbytes == 0) return true;
        if (offset > size || nbytes > size - offset) return false;
        auto* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
#if !defined(_WIN32)
        while (done < nbytes) {
            const ssize_t r = ::pread(fd, out + done, nbytes - done,
                                      static_cast<off_t>(offset + done));
            if (r <= 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
#else
        if (std::fseek(fp, static_cast<long>(offset), SEEK_SET) != 0) return false;
        return std::fread(out, 1, nbytes, fp) == nbytes;
#endif
    }
};

} // namespace detail

// ============================================================================
// 3. Host Pack Helpers: MLX-Affine / GPTQ / AWQ / FP8 -> Zero-Inflation GPU Layout
// ============================================================================

// Pack MLX-Affine (4-bit or 8-bit) raw buffers into zero-inflation GPU layout:
// - AffineQ4 (gs in {32, 64, 128}, in_dim % gs == 0):
//     Each 32-elem sub-block packed into 16 bytes (u_q[j] | (u_q[j+16] << 4)),
//     plus per-group half2(sc, bi' = bi + 8.0f * sc).
// - AffineQ8 (gs in {32, 64, 128}, in_dim % gs == 0):
//     Signed int8 s_q = u_q ^ 0x80 (1B/w),
//     plus per-group half2(sc, bi' = bi + 128.0f * sc).
inline bool repack_mlx_affine_buffers_to_st_quant(const std::string&   name,
                                                  const uint8_t*       packed_u32_bytes,
                                                  size_t               packed_bytes,
                                                  const uint8_t*       scales_bytes,
                                                  size_t               scales_nbytes,
                                                  const uint8_t*       biases_bytes,
                                                  size_t               biases_nbytes,
                                                  StScaleDType         scale_dtype,
                                                  int                  bits,
                                                  int                  group_size,
                                                  int                  out_dim,
                                                  int                  in_dim,
                                                  StQuantHostPayload&  out,
                                                  std::string*         err = nullptr) {
    if (out_dim <= 0 || in_dim <= 0) {
        detail::set_err(err, "repack_mlx_affine: invalid dimensions");
        return false;
    }
    if (bits != 4 && bits != 8) {
        detail::set_err(err, "repack_mlx_affine: only 4-bit and 8-bit are supported");
        return false;
    }
    if (group_size != 32 && group_size != 64 && group_size != 128) {
        detail::set_err(err, "repack_mlx_affine: group_size must be 32, 64, or 128");
        return false;
    }
    if ((in_dim % group_size) != 0 || (in_dim & 31) != 0) {
        detail::set_err(err, "repack_mlx_affine: in_dim must be a multiple of group_size and 32");
        return false;
    }

    const int    pf          = 32 / bits;
    const size_t u32_per_row = static_cast<size_t>(in_dim / pf);
    const size_t need_w      = static_cast<size_t>(out_dim) * u32_per_row * sizeof(uint32_t);
    const size_t n_groups    = static_cast<size_t>(in_dim / group_size);
    const size_t sc_elem_b   = (scale_dtype == StScaleDType::F32) ? 4u : 2u;
    const size_t need_sc     = static_cast<size_t>(out_dim) * n_groups * sc_elem_b;

    if (!packed_u32_bytes || packed_bytes < need_w ||
        !scales_bytes || scales_nbytes < need_sc ||
        !biases_bytes || biases_nbytes < need_sc) {
        detail::set_err(err, "repack_mlx_affine: truncated input buffers for '" + name + "'");
        return false;
    }

    out = StQuantHostPayload{};
    out.name            = name;
    out.dims            = {static_cast<int64_t>(in_dim), static_cast<int64_t>(out_dim)};
    out.desc.format     = (bits == 4) ? StQuantFormat::AffineQ4 : StQuantFormat::AffineQ8;
    out.desc.out_dim    = out_dim;
    out.desc.in_dim     = in_dim;
    out.desc.group_size = group_size;

    const float bias_shift = (bits == 4) ? 8.0f : 128.0f;
    out.sb_f16.resize(static_cast<size_t>(out_dim) * n_groups * 2u);
    for (size_t idx = 0; idx < static_cast<size_t>(out_dim) * n_groups; ++idx) {
        const float sc        = detail::read_scale_scalar(scales_bytes, idx, scale_dtype);
        const float bi        = detail::read_scale_scalar(biases_bytes, idx, scale_dtype);
        const float bi_prime  = bi + bias_shift * sc;
        out.sb_f16[idx * 2u + 0u] = detail::f32_to_fp16_bits(sc);
        out.sb_f16[idx * 2u + 1u] = detail::f32_to_fp16_bits(bi_prime);
    }

    if (bits == 4) {
        const size_t n_blocks = static_cast<size_t>(in_dim) >> 5;
        out.w_data.resize(static_cast<size_t>(out_dim) * n_blocks * 16u);
        for (int r = 0; r < out_dim; ++r) {
            const uint8_t* src_row = packed_u32_bytes + static_cast<size_t>(r) * u32_per_row * 4u;
            uint8_t*       dst_row = out.w_data.data() + static_cast<size_t>(r) * n_blocks * 16u;
            for (size_t b = 0; b < n_blocks; ++b) {
                // 32 4-bit weights = 4 uint32 words in MLX layout:
                //   word 0: elems 0..7,  word 1: elems 8..15
                //   word 2: elems 16..23, word 3: elems 24..31
                const uint32_t w0 = detail::rd_u32_le(src_row + (b * 4u + 0u) * 4u);
                const uint32_t w1 = detail::rd_u32_le(src_row + (b * 4u + 1u) * 4u);
                const uint32_t w2 = detail::rd_u32_le(src_row + (b * 4u + 2u) * 4u);
                const uint32_t w3 = detail::rd_u32_le(src_row + (b * 4u + 3u) * 4u);
                uint8_t* dp = dst_row + b * 16u;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>((w0 >> (j * 4)) & 0x0Fu);
                    const uint8_t hi = static_cast<uint8_t>((w2 >> (j * 4)) & 0x0Fu);
                    dp[j] = static_cast<uint8_t>(lo | (hi << 4));
                }
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>((w1 >> (j * 4)) & 0x0Fu);
                    const uint8_t hi = static_cast<uint8_t>((w3 >> (j * 4)) & 0x0Fu);
                    dp[8 + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    } else {
        // 8-bit: MLX stores 4 contiguous uint8 weights per uint32 LE word -> XOR 0x80 gives exact int8 s_q = u_q - 128!
        const size_t nbytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
        out.w_data.resize(nbytes);
        const size_t n_u32 = nbytes / 4u;
        for (size_t i = 0; i < n_u32; ++i) {
            const uint32_t v = detail::rd_u32_le(packed_u32_bytes + i * 4u) ^ 0x80808080u;
            std::memcpy(out.w_data.data() + i * 4u, &v, 4u);
        }
    }
    return true;
}

#if LLMOO_ST_QUANT_HAS_MODEL_IO
// Drop-in overload consuming llmoo::io::RawTensorData (which ALREADY normalizes GPTQ, AWQ, and MLX-Affine!)
inline bool repack_mlx_affine_to_st_quant(const llmoo::io::RawTensorData& raw,
                                          StQuantHostPayload&             out,
                                          std::string*                    err = nullptr) {
    if (!raw.mlx_affine.enabled) {
        detail::set_err(err, "repack_mlx_affine_to_st_quant: RawTensorData does not have mlx_affine enabled");
        return false;
    }
    if (raw.dims.size() != 2) {
        detail::set_err(err, "repack_mlx_affine_to_st_quant: only 2D linear weights are supported");
        return false;
    }
    StScaleDType sdt = StScaleDType::F16;
    if (raw.mlx_affine.scale_dtype == llmoo::DType::BF16)     sdt = StScaleDType::BF16;
    else if (raw.mlx_affine.scale_dtype == llmoo::DType::F32) sdt = StScaleDType::F32;
    else if (raw.mlx_affine.scale_dtype != llmoo::DType::F16) {
        detail::set_err(err, "repack_mlx_affine_to_st_quant: unsupported scale_dtype");
        return false;
    }
    const int in_dim  = static_cast<int>(raw.dims[0]);
    const int out_dim = static_cast<int>(raw.dims[1]);
    return repack_mlx_affine_buffers_to_st_quant(
        raw.name,
        raw.bytes.data(), raw.bytes.size(),
        raw.mlx_affine.scales.data(), raw.mlx_affine.scales.size(),
        raw.mlx_affine.biases.data(), raw.mlx_affine.biases.size(),
        sdt, raw.mlx_affine.bits, raw.mlx_affine.group_size,
        out_dim, in_dim, out, err);
}
#endif

// Direct zero-intermediate repack from raw GPTQ / AWQ tensors -> zero-inflation GPU layout
inline bool repack_gptq_awq_buffers_to_st_quant(const std::string&  name,
                                                const uint8_t*      qweight_bytes,
                                                size_t              qweight_nbytes,
                                                const uint8_t*      scales_bytes,
                                                size_t              scales_nbytes,
                                                const uint8_t*      qzeros_bytes, // nullable (defaults to 2^(bits-1))
                                                size_t              qzeros_nbytes,
                                                StScaleDType        scale_dtype,
                                                int                 bits,
                                                int                 group_size,
                                                int                 out_dim,
                                                int                 in_dim,
                                                bool                is_awq,
                                                bool                gptq_plus_one,
                                                StQuantHostPayload& out,
                                                std::string*        err = nullptr) {
    if (out_dim <= 0 || in_dim <= 0 || (bits != 4 && bits != 8)) {
        detail::set_err(err, "repack_gptq_awq: invalid dims or bits");
        return false;
    }
    if (group_size != 32 && group_size != 64 && group_size != 128) {
        detail::set_err(err, "repack_gptq_awq: group_size must be 32, 64, or 128");
        return false;
    }
    if ((in_dim % group_size) != 0 || (in_dim & 31) != 0) {
        detail::set_err(err, "repack_gptq_awq: in_dim must be a multiple of group_size and 32");
        return false;
    }

    const int      pf        = 32 / bits;
    const uint32_t qmask     = (bits == 4) ? 0x0Fu : 0xFFu;
    const size_t   n_groups  = static_cast<size_t>(in_dim / group_size);
    const size_t   sc_elem_b = (scale_dtype == StScaleDType::F32) ? 4u : 2u;
    const size_t   need_qw   = is_awq
        ? (static_cast<size_t>(in_dim) * static_cast<size_t>(out_dim / pf) * 4u)
        : (static_cast<size_t>(in_dim / pf) * static_cast<size_t>(out_dim) * 4u);
    const size_t   need_sc   = n_groups * static_cast<size_t>(out_dim) * sc_elem_b;
    const size_t   need_qz   = n_groups * static_cast<size_t>(out_dim / pf) * 4u;

    if (!qweight_bytes || qweight_nbytes < need_qw ||
        !scales_bytes || scales_nbytes < need_sc ||
        (qzeros_bytes && qzeros_nbytes < need_qz) ||
        (is_awq && (out_dim % pf) != 0) ||
        (qzeros_bytes && (out_dim % pf) != 0)) {
        detail::set_err(err, "repack_gptq_awq: truncated or misaligned buffers for '" + name + "'");
        return false;
    }

    static constexpr int kAwqUnpack4[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    auto unpack_q = [&](int o, int k) -> uint8_t {
        if (is_awq) {
            const size_t idx  = static_cast<size_t>(k) * static_cast<size_t>(out_dim / pf) + static_cast<size_t>(o / pf);
            const uint32_t w  = detail::rd_u32_le(qweight_bytes + idx * 4u);
            const int sub     = o % pf;
            const int sh      = (bits == 4) ? (kAwqUnpack4[sub] * 4) : (sub * 8);
            return static_cast<uint8_t>((w >> static_cast<uint32_t>(sh)) & qmask);
        }
        const size_t idx  = static_cast<size_t>(k / pf) * static_cast<size_t>(out_dim) + static_cast<size_t>(o);
        const uint32_t w  = detail::rd_u32_le(qweight_bytes + idx * 4u);
        const int sh      = (k % pf) * bits;
        return static_cast<uint8_t>((w >> static_cast<uint32_t>(sh)) & qmask);
    };
    auto unpack_z = [&](size_t g, int o) -> uint32_t {
        if (!qzeros_bytes) return static_cast<uint32_t>(1u << (bits - 1));
        const size_t idx  = g * static_cast<size_t>(out_dim / pf) + static_cast<size_t>(o / pf);
        const uint32_t w  = detail::rd_u32_le(qzeros_bytes + idx * 4u);
        const int sub     = o % pf;
        const int sh      = (is_awq && bits == 4) ? (kAwqUnpack4[sub] * 4) : (sub * bits);
        const uint32_t rz = (w >> static_cast<uint32_t>(sh)) & qmask;
        return rz + (gptq_plus_one ? 1u : 0u);
    };

    out = StQuantHostPayload{};
    out.name            = name;
    out.dims            = {static_cast<int64_t>(in_dim), static_cast<int64_t>(out_dim)};
    out.desc.format     = (bits == 4) ? StQuantFormat::AffineQ4 : StQuantFormat::AffineQ8;
    out.desc.out_dim    = out_dim;
    out.desc.in_dim     = in_dim;
    out.desc.group_size = group_size;

    const float shift_val = (bits == 4) ? 8.0f : 128.0f;
    out.sb_f16.resize(static_cast<size_t>(out_dim) * n_groups * 2u);
    for (int o = 0; o < out_dim; ++o) {
        for (size_t g = 0; g < n_groups; ++g) {
            const size_t src_idx = g * static_cast<size_t>(out_dim) + static_cast<size_t>(o);
            const size_t dst_idx = static_cast<size_t>(o) * n_groups + g;
            const float  sc      = detail::read_scale_scalar(scales_bytes, src_idx, scale_dtype);
            const float  zv      = static_cast<float>(unpack_z(g, o));
            // bi = -sc * zv => bi' = bi + shift * sc = sc * (shift - zv)
            const float  bi_prime = sc * (shift_val - zv);
            out.sb_f16[dst_idx * 2u + 0u] = detail::f32_to_fp16_bits(sc);
            out.sb_f16[dst_idx * 2u + 1u] = detail::f32_to_fp16_bits(bi_prime);
        }
    }

    if (bits == 4) {
        const size_t n_blocks = static_cast<size_t>(in_dim) >> 5;
        out.w_data.resize(static_cast<size_t>(out_dim) * n_blocks * 16u);
        for (int o = 0; o < out_dim; ++o) {
            uint8_t* dst_row = out.w_data.data() + static_cast<size_t>(o) * n_blocks * 16u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const int kbase = static_cast<int>(b << 5);
                uint8_t* dp = dst_row + b * 16u;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t lo = unpack_q(o, kbase + j);
                    const uint8_t hi = unpack_q(o, kbase + j + 16);
                    dp[j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    } else {
        out.w_data.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim));
        for (int o = 0; o < out_dim; ++o) {
            uint8_t* dst_row = out.w_data.data() + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
            for (int k = 0; k < in_dim; ++k) {
                dst_row[k] = static_cast<uint8_t>(unpack_q(o, k) ^ 0x80u);
            }
        }
    }
    return true;
}

// Pack raw FP8 (E4M3FN or E5M2) + optional scale tensor (per-tensor / per-row / 2D block) -> zero-inflation GPU layout
inline bool pack_fp8_buffers_to_st_quant(const std::string&   name,
                                         const uint8_t*       fp8_bytes,
                                         size_t               fp8_nbytes,
                                         bool                 is_e5m2,
                                         int                  out_dim,
                                         int                  in_dim,
                                         const uint8_t*       scale_bytes, // nullable (defaults to 1.0)
                                         size_t               scale_nbytes,
                                         StScaleDType         scale_dtype,
                                         int                  scale_rows,
                                         int                  scale_cols,
                                         int                  blk_r,
                                         int                  blk_c,
                                         StQuantHostPayload&  out,
                                         std::string*         err = nullptr) {
    if (out_dim <= 0 || in_dim <= 0) {
        detail::set_err(err, "pack_fp8: invalid dimensions");
        return false;
    }
    const size_t nel = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    if (!fp8_bytes || fp8_nbytes < nel) {
        detail::set_err(err, "pack_fp8: truncated FP8 payload for '" + name + "'");
        return false;
    }

    out = StQuantHostPayload{};
    out.name            = name;
    out.dims            = {static_cast<int64_t>(in_dim), static_cast<int64_t>(out_dim)};
    out.desc.format     = is_e5m2 ? StQuantFormat::Fp8E5M2 : StQuantFormat::Fp8E4M3;
    out.desc.out_dim    = out_dim;
    out.desc.in_dim     = in_dim;
    out.w_data.assign(fp8_bytes, fp8_bytes + nel);

    if (!scale_bytes || scale_nbytes == 0u) {
        out.desc.scale_rows = 1;
        out.desc.scale_cols = 1;
        out.desc.blk_r      = out_dim;
        out.desc.blk_c      = in_dim;
        out.sb_f16.assign(1u, detail::f32_to_fp16_bits(1.0f));
        return true;
    }

    const int sr = std::max(1, scale_rows);
    const int sc = std::max(1, scale_cols);
    const int br = (blk_r > 0) ? blk_r : ((out_dim + sr - 1) / sr);
    const int bc = (blk_c > 0) ? blk_c : ((in_dim + sc - 1) / sc);
    const size_t s_nel   = static_cast<size_t>(sr) * static_cast<size_t>(sc);
    const size_t s_elemb = (scale_dtype == StScaleDType::F32) ? 4u : 2u;
    if (scale_nbytes < s_nel * s_elemb) {
        detail::set_err(err, "pack_fp8: truncated scale buffer for '" + name + "'");
        return false;
    }

    out.desc.scale_rows = sr;
    out.desc.scale_cols = sc;
    out.desc.blk_r      = br;
    out.desc.blk_c      = bc;
    out.sb_f16.resize(s_nel);
    for (size_t i = 0; i < s_nel; ++i) {
        const float sv = detail::read_scale_scalar(scale_bytes, i, scale_dtype);
        out.sb_f16[i] = detail::f32_to_fp16_bits(sv);
    }
    return true;
}

// Reference CPU FP32 dequantizer for any StQuantHostPayload (used for verification & fallback)
inline bool dequant_st_quant_to_f32(const StQuantHostPayload& p,
                                    std::vector<float>&       out_f32,
                                    std::string*              err = nullptr) {
    const int out_dim = p.desc.out_dim;
    const int in_dim  = p.desc.in_dim;
    if (out_dim <= 0 || in_dim <= 0) {
        detail::set_err(err, "dequant_st_quant_to_f32: invalid dims");
        return false;
    }
    const size_t nel = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    out_f32.resize(nel);

    if (p.desc.format == StQuantFormat::AffineQ4) {
        const int    gs       = p.desc.group_size;
        const size_t n_groups = static_cast<size_t>(in_dim / gs);
        const size_t n_blocks = static_cast<size_t>(in_dim) >> 5;
        for (int r = 0; r < out_dim; ++r) {
            const uint8_t*  wrow  = p.w_data.data() + static_cast<size_t>(r) * n_blocks * 16u;
            const uint16_t* sbrow = p.sb_f16.data() + static_cast<size_t>(r) * n_groups * 2u;
            float*          dst   = out_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t g  = (b * 32u) / static_cast<size_t>(gs);
                const float  sc = detail::fp16_bits_to_f32(sbrow[g * 2u + 0u]);
                const float  bp = detail::fp16_bits_to_f32(sbrow[g * 2u + 1u]);
                const uint8_t* bp16 = wrow + b * 16u;
                for (int j = 0; j < 16; ++j) {
                    const int s_lo = static_cast<int>(bp16[j] & 0x0Fu) - 8;
                    const int s_hi = static_cast<int>(bp16[j] >> 4) - 8;
                    dst[b * 32u + static_cast<size_t>(j)]      = sc * static_cast<float>(s_lo) + bp;
                    dst[b * 32u + static_cast<size_t>(j + 16)] = sc * static_cast<float>(s_hi) + bp;
                }
            }
        }
        return true;
    }

    if (p.desc.format == StQuantFormat::AffineQ8) {
        const int    gs       = p.desc.group_size;
        const size_t n_groups = static_cast<size_t>(in_dim / gs);
        for (int r = 0; r < out_dim; ++r) {
            const int8_t*   wrow  = reinterpret_cast<const int8_t*>(p.w_data.data()) + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
            const uint16_t* sbrow = p.sb_f16.data() + static_cast<size_t>(r) * n_groups * 2u;
            float*          dst   = out_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
            for (int c = 0; c < in_dim; ++c) {
                const size_t g  = static_cast<size_t>(c / gs);
                const float  sc = detail::fp16_bits_to_f32(sbrow[g * 2u + 0u]);
                const float  bp = detail::fp16_bits_to_f32(sbrow[g * 2u + 1u]);
                dst[c] = sc * static_cast<float>(wrow[c]) + bp;
            }
        }
        return true;
    }

    if (p.desc.format == StQuantFormat::Fp8E4M3 || p.desc.format == StQuantFormat::Fp8E5M2) {
        const bool is_e5m2 = (p.desc.format == StQuantFormat::Fp8E5M2);
        const int sr = std::max(1, p.desc.scale_rows);
        const int sc = std::max(1, p.desc.scale_cols);
        const int br = std::max(1, p.desc.blk_r);
        const int bc = std::max(1, p.desc.blk_c);
        for (int r = 0; r < out_dim; ++r) {
            const int s_r = (sr <= 1) ? 0 : std::min(sr - 1, r / br);
            for (int c = 0; c < in_dim; ++c) {
                const int s_c = (sc <= 1) ? 0 : std::min(sc - 1, c / bc);
                const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(in_dim) + static_cast<size_t>(c);
                const float  v   = is_e5m2 ? detail::fp8_e5m2_to_f32(p.w_data[idx])
                                           : detail::fp8_e4m3_to_f32(p.w_data[idx]);
                const float  sv  = detail::fp16_bits_to_f32(p.sb_f16[static_cast<size_t>(s_r * sc + s_c)]);
                out_f32[idx] = v * sv;
            }
        }
        return true;
    }

    detail::set_err(err, "dequant_st_quant_to_f32: unsupported format");
    return false;
}

// ============================================================================
// 4. Low-RAM Streaming pread Single / Sharded .safetensors Zero-Inflation Reader
//    - Supports single .safetensors file, directory with model.safetensors, or
//      sharded directory / model.safetensors.index.json.
//    - Peak host RAM stays strictly < 512 MB (streams one tensor/triplet at a time
//      via POSIX ::pread, matching load_gguf!).
//    - Directly emits zero-inflation AffineQ4, AffineQ8, Fp8E4M3, Fp8E5M2, and
//      passthrough dense tensors (norms/biases/embeddings).
// ============================================================================
struct StQuantReadStats {
    size_t n_shards          = 0;
    size_t n_affine_q4       = 0;
    size_t n_affine_q8       = 0;
    size_t n_fp8_e4m3        = 0;
    size_t n_fp8_e5m2        = 0;
    size_t n_dense           = 0;
    size_t total_file_bytes  = 0; // Sum of raw file tensor payload bytes read
    size_t total_gpu_bytes   = 0; // Sum of emitted GPU payload bytes (w_data + sb_f16)
    size_t peak_temp_bytes   = 0; // Peak in-flight host RAM held for any single tensor/triplet

    double vram_inflation_ratio() const noexcept {
        return (total_file_bytes > 0u)
                   ? (static_cast<double>(total_gpu_bytes) / static_cast<double>(total_file_bytes))
                   : 1.0;
    }
};

using StQuantTensorCallback = std::function<bool(StQuantHostPayload&&)>;

inline bool stream_safetensors_quant_tensors(const std::string&           path,
                                             const StQuantTensorCallback& on_tensor,
                                             StQuantReadStats*            stats              = nullptr,
                                             std::string*                 err                = nullptr,
                                             bool                         normalize_hf_names = true) {
    namespace fs = std::filesystem;
    if (!on_tensor) {
        detail::set_err(err, "stream_safetensors_quant_tensors: null callback");
        return false;
    }
    if (stats) *stats = StQuantReadStats{};

    std::error_code ec;
    fs::path p(path);
    std::vector<fs::path> shard_paths;
    fs::path model_dir;

    if (fs::is_directory(p, ec)) {
        model_dir = p;
        fs::path index_p  = p / "model.safetensors.index.json";
        fs::path single_p = p / "model.safetensors";
        if (fs::exists(index_p, ec)) {
            p = index_p;
        } else if (fs::exists(single_p, ec)) {
            shard_paths.push_back(single_p);
        } else {
            detail::set_err(err, "Directory has neither model.safetensors nor model.safetensors.index.json: " + path);
            return false;
        }
    } else {
        model_dir = p.parent_path();
    }

    if (shard_paths.empty()) {
        if (detail::ends_with(p.filename().string(), ".index.json")) {
            JsonValue idx_json;
            try {
                idx_json = JsonValue::parse_file(p.string());
            } catch (const std::exception& ex) {
                detail::set_err(err, std::string("Invalid safetensors index JSON: ") + ex.what());
                return false;
            }
            const auto& wm = idx_json["weight_map"];
            if (!wm.is_object() || wm.as_object().empty()) {
                detail::set_err(err, "Empty or invalid weight_map in " + p.string());
                return false;
            }
            std::unordered_set<std::string> seen;
            for (const auto& kv : wm.as_object()) {
                if (!kv.second.is_string()) continue;
                const std::string& fn = kv.second.as_string();
                if (seen.insert(fn).second) {
                    shard_paths.push_back(model_dir / fn);
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        } else {
            shard_paths.push_back(p);
        }
    }

    if (shard_paths.empty()) {
        detail::set_err(err, "No safetensors shards resolved for: " + path);
        return false;
    }

    // Optional sibling config.json quantization metadata
    JsonValue quant_cfg;
    if (!model_dir.empty()) {
        fs::path cfg_p = model_dir / "config.json";
        if (fs::exists(cfg_p, ec)) {
            try {
                JsonValue cfg = JsonValue::parse_file(cfg_p.string());
                if (cfg.contains("quantization") && cfg["quantization"].is_object()) {
                    quant_cfg = cfg["quantization"];
                } else if (cfg.contains("quantization_config") && cfg["quantization_config"].is_object()) {
                    quant_cfg = cfg["quantization_config"];
                }
            } catch (...) {
            }
        }
    }

    // Phase 1: Parse lightweight JSON headers across all shards (~100 KB each) and build global directory
    struct ShardMeta {
        fs::path path;
        uint64_t data_base = 0;
        uint64_t file_size = 0;
    };
    struct Entry {
        size_t               shard_idx   = 0;
        std::string          raw_name;
        std::string          norm_name;
        std::string          dt_str;
        bool                 is_u32      = false;
        bool                 is_i32      = false;
        bool                 is_f16      = false;
        bool                 is_bf16     = false;
        bool                 is_f32      = false;
        bool                 is_fp8_e4m3 = false;
        bool                 is_fp8_e5m2 = false;
        std::vector<int64_t> st_shape;
        uint64_t             begin       = 0;
        uint64_t             end         = 0;

        StScaleDType as_scale_dtype() const noexcept {
            if (is_bf16) return StScaleDType::BF16;
            if (is_f32)  return StScaleDType::F32;
            return StScaleDType::F16;
        }
        bool is_float_scale() const noexcept { return is_f16 || is_bf16 || is_f32; }
    };

    std::vector<ShardMeta> shards(shard_paths.size());
    std::vector<Entry>     entries;
    std::unordered_map<std::string, size_t> raw_to_idx;

    for (size_t si = 0; si < shard_paths.size(); ++si) {
        detail::PreadFile pf;
        if (!pf.open(shard_paths[si].string(), err)) return false;
        if (pf.size < 10u) {
            detail::set_err(err, "Truncated safetensors file: " + shard_paths[si].string());
            return false;
        }
        uint8_t len_buf[8];
        if (!pf.read_at(0, len_buf, 8u)) {
            detail::set_err(err, "Failed to read safetensors header length: " + shard_paths[si].string());
            return false;
        }
        const uint64_t hdr_len = detail::rd_u64_le(len_buf);
        if (hdr_len < 2u || hdr_len > 256ULL * 1024ULL * 1024ULL || 8ULL + hdr_len > pf.size) {
            detail::set_err(err, "Invalid safetensors header length in: " + shard_paths[si].string());
            return false;
        }
        std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
        if (!pf.read_at(8u, hdr_str.data(), static_cast<size_t>(hdr_len))) {
            detail::set_err(err, "Failed to read safetensors header JSON: " + shard_paths[si].string());
            return false;
        }
        JsonValue hdr;
        try {
            hdr = JsonValue::parse(hdr_str);
        } catch (const std::exception& ex) {
            detail::set_err(err, std::string("Invalid safetensors JSON header: ") + ex.what());
            return false;
        }
        if (!hdr.is_object()) {
            detail::set_err(err, "Safetensors header is not a JSON object");
            return false;
        }

        // Check embedded __metadata__.quantization when config.json was absent
        if (quant_cfg.is_null() && hdr.contains("__metadata__") && hdr["__metadata__"].is_object()) {
            const auto& meta = hdr["__metadata__"];
            if (meta.contains("quantization") && meta["quantization"].is_string()) {
                try {
                    quant_cfg = JsonValue::parse(meta["quantization"].as_string());
                } catch (...) {
                }
            }
        }

        shards[si].path      = shard_paths[si];
        shards[si].data_base = 8ULL + hdr_len;
        shards[si].file_size = pf.size;

        for (const auto& kv : hdr.as_object()) {
            if (kv.first == "__metadata__") continue;
            const auto& obj = kv.second;
            if (!obj.is_object() || !obj.contains("dtype") || !obj.contains("shape") || !obj.contains("data_offsets")) {
                detail::set_err(err, "Malformed safetensors entry for '" + kv.first + "'");
                return false;
            }
            const auto& offs = obj["data_offsets"].as_array();
            if (offs.size() != 2) {
                detail::set_err(err, "Invalid data_offsets for '" + kv.first + "'");
                return false;
            }
            const uint64_t beg = static_cast<uint64_t>(offs[0].as_int());
            const uint64_t end = static_cast<uint64_t>(offs[1].as_int());
            if (end < beg || shards[si].data_base + end > pf.size) {
                detail::set_err(err, "Out-of-bounds data_offsets for '" + kv.first + "'");
                return false;
            }
            Entry e;
            e.shard_idx   = si;
            e.raw_name    = kv.first;
            e.norm_name   = normalize_hf_names ? detail::normalize_hf_name(kv.first) : kv.first;
            e.dt_str      = obj["dtype"].as_string();
            e.is_u32      = (e.dt_str == "U32" || e.dt_str == "uint32");
            e.is_i32      = (e.dt_str == "I32" || e.dt_str == "int32");
            e.is_f16      = (e.dt_str == "F16" || e.dt_str == "float16");
            e.is_bf16     = (e.dt_str == "BF16" || e.dt_str == "bfloat16");
            e.is_f32      = (e.dt_str == "F32" || e.dt_str == "float32");
            e.is_fp8_e4m3 = (e.dt_str == "F8_E4M3" || e.dt_str == "F8_E4M3FN" || e.dt_str == "float8_e4m3fn");
            e.is_fp8_e5m2 = (e.dt_str == "F8_E5M2" || e.dt_str == "float8_e5m2");
            for (const auto& d : obj["shape"].as_array()) e.st_shape.push_back(d.as_int());
            e.begin = beg;
            e.end   = end;
            raw_to_idx[e.raw_name] = entries.size();
            entries.push_back(std::move(e));
        }
    }

    if (stats) stats->n_shards = shards.size();

    // Helper: resolve MLX-Affine bits & group_size from quant_cfg + tensor shapes
    auto resolve_mlx_params = [&](const std::string& base,
                                  const std::vector<int64_t>& ws,
                                  const std::vector<int64_t>& ss,
                                  int& out_bits,
                                  int& out_gs) -> bool {
        int def_bits = 0, def_gs = 0;
        std::string mode = "affine";
        if (quant_cfg.is_object()) {
            if (quant_cfg.contains("bits"))       def_bits = static_cast<int>(quant_cfg["bits"].as_int());
            if (quant_cfg.contains("group_size")) def_gs   = static_cast<int>(quant_cfg["group_size"].as_int());
            if (quant_cfg.contains("mode") && quant_cfg["mode"].is_string()) mode = quant_cfg["mode"].as_string();
            if (quant_cfg.contains(base) && quant_cfg[base].is_object()) {
                const auto& tq = quant_cfg[base];
                if (tq.contains("bits"))       def_bits = static_cast<int>(tq["bits"].as_int());
                if (tq.contains("group_size")) def_gs   = static_cast<int>(tq["group_size"].as_int());
                if (tq.contains("mode") && tq["mode"].is_string()) mode = tq["mode"].as_string();
            }
        }
        if (mode != "affine") return false;
        if (ws.size() != 2 || ss.size() != 2 || ws[0] != ss[0]) return false;
        const int64_t packed_cols = ws[1];
        const int64_t n_groups    = ss[1];
        if (packed_cols <= 0 || n_groups <= 0) return false;
        int gs = def_gs, bits = def_bits;
        if (gs <= 0) {
            if (bits == 4 || bits == 8) {
                const int64_t num = packed_cols * 32;
                const int64_t den = n_groups * bits;
                if (den > 0 && (num % den) == 0) gs = static_cast<int>(num / den);
            } else {
                for (int cand_gs : {64, 128, 32}) {
                    const int64_t in_f = n_groups * cand_gs;
                    if (in_f > 0 && ((packed_cols * 32) % in_f) == 0) {
                        const int cb = static_cast<int>((packed_cols * 32) / in_f);
                        if (cb == 4 || cb == 8) { gs = cand_gs; bits = cb; break; }
                    }
                }
            }
        }
        if (gs <= 0) gs = 64;
        const int64_t in_f = n_groups * gs;
        if (bits <= 0 && in_f > 0 && ((packed_cols * 32) % in_f) == 0) {
            bits = static_cast<int>((packed_cols * 32) / in_f);
        }
        if ((bits != 4 && bits != 8) || (gs != 32 && gs != 64 && gs != 128) || (packed_cols * 32 != in_f * bits)) {
            return false;
        }
        out_bits = bits;
        out_gs   = gs;
        return true;
    };

    // Phase 2: Pair quantized triplets/tuples across all shards
    struct WorkItem {
        enum class Kind : uint8_t { Dense, MlxAffine, GptqAwq, Fp8 };
        Kind        kind          = Kind::Dense;
        size_t      w_idx         = 0;
        size_t      s_idx         = 0;
        size_t      b_idx         = 0;
        int         z_idx         = -1;
        int         g_idx         = -1;
        std::string out_name;
        int         bits          = 0;
        int         group_size    = 0;
        bool        is_awq        = false;
        bool        gptq_plus_one = true;
    };

    std::vector<bool>     consumed(entries.size(), false);
    std::vector<WorkItem> work;
    work.reserve(entries.size());

    // 2a. MLX-Affine triplets: (base.weight [U32], base.scales, base.biases)
    for (size_t i = 0; i < entries.size(); ++i) {
        if (consumed[i]) continue;
        const auto& e = entries[i];
        if (!e.is_u32 || !detail::ends_with(e.raw_name, ".weight")) continue;
        const std::string base = detail::strip_suffix(e.raw_name, ".weight");
        auto sit = raw_to_idx.find(base + ".scales");
        auto bit = raw_to_idx.find(base + ".biases");
        if (sit == raw_to_idx.end() || bit == raw_to_idx.end()) continue;
        if (consumed[sit->second] || consumed[bit->second]) continue;
        const auto& se = entries[sit->second];
        const auto& be = entries[bit->second];
        if (!se.is_float_scale() || se.dt_str != be.dt_str) continue;
        int bits = 0, gs = 0;
        if (!resolve_mlx_params(base, e.st_shape, se.st_shape, bits, gs)) continue;

        consumed[i] = consumed[sit->second] = consumed[bit->second] = true;
        WorkItem wi;
        wi.kind       = WorkItem::Kind::MlxAffine;
        wi.w_idx      = i;
        wi.s_idx      = sit->second;
        wi.b_idx      = bit->second;
        wi.out_name   = e.norm_name;
        wi.bits       = bits;
        wi.group_size = gs;
        work.push_back(std::move(wi));
    }

    // 2b. GPTQ / AWQ packed weights: (base.qweight [I32/U32], base.scales, optional base.qzeros, optional base.g_idx)
    {
        std::string q_method;
        int  cfg_bits    = 0;
        int  cfg_gs      = 0;
        bool cfg_gptq_v2 = false;
        if (quant_cfg.is_object()) {
            if (quant_cfg.contains("quant_method") && quant_cfg["quant_method"].is_string()) {
                q_method = detail::to_lower_ascii(quant_cfg["quant_method"].as_string());
            }
            if (quant_cfg.contains("bits"))            cfg_bits = static_cast<int>(quant_cfg["bits"].as_int());
            else if (quant_cfg.contains("w_bit"))      cfg_bits = static_cast<int>(quant_cfg["w_bit"].as_int());
            if (quant_cfg.contains("group_size"))      cfg_gs   = static_cast<int>(quant_cfg["group_size"].as_int());
            else if (quant_cfg.contains("q_group_size")) cfg_gs = static_cast<int>(quant_cfg["q_group_size"].as_int());
            if (quant_cfg.contains("checkpoint_format") && quant_cfg["checkpoint_format"].is_string()) {
                cfg_gptq_v2 = (detail::to_lower_ascii(quant_cfg["checkpoint_format"].as_string()) == "gptq_v2");
            }
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            if (consumed[i]) continue;
            const auto& e = entries[i];
            if (!(e.is_i32 || e.is_u32) || e.st_shape.size() != 2 || !detail::ends_with(e.raw_name, ".qweight")) continue;
            const std::string base = detail::strip_suffix(e.raw_name, ".qweight");
            auto sit = raw_to_idx.find(base + ".scales");
            if (sit == raw_to_idx.end() || consumed[sit->second]) continue;
            const auto& se = entries[sit->second];
            if (se.st_shape.size() != 2 || !se.is_float_scale()) continue;

            const int64_t n_groups = se.st_shape[0];
            const int64_t out_f    = se.st_shape[1];
            const int64_t qw0      = e.st_shape[0];
            const int64_t qw1      = e.st_shape[1];
            if (n_groups <= 0 || out_f <= 0 || qw0 <= 0 || qw1 <= 0) continue;

            auto zit = raw_to_idx.find(base + ".qzeros");
            const bool has_z = (zit != raw_to_idx.end() && !consumed[zit->second] &&
                                (entries[zit->second].is_i32 || entries[zit->second].is_u32) &&
                                entries[zit->second].st_shape.size() == 2 &&
                                entries[zit->second].st_shape[0] == n_groups);
            auto git = raw_to_idx.find(base + ".g_idx");
            const bool has_g = (git != raw_to_idx.end() && !consumed[git->second] &&
                                (entries[git->second].is_i32 || entries[git->second].is_u32) &&
                                entries[git->second].st_shape.size() == 1);

            bool    is_awq = false;
            int     bits   = cfg_bits;
            int64_t in_f   = 0;
            if (qw1 == out_f && q_method != "awq") {
                is_awq = false;
                if (bits != 4 && bits != 8) {
                    if (has_z && entries[zit->second].st_shape[1] > 0 &&
                        (out_f % entries[zit->second].st_shape[1]) == 0) {
                        const int64_t pf = out_f / entries[zit->second].st_shape[1];
                        if (pf == 8) bits = 4; else if (pf == 4) bits = 8;
                    }
                    if (bits != 4 && bits != 8) bits = 4;
                }
                in_f = qw0 * (32 / bits);
            } else if ((out_f % qw1) == 0 && (out_f / qw1 == 8 || out_f / qw1 == 4)) {
                is_awq = true;
                const int64_t pf = out_f / qw1;
                bits = static_cast<int>(32 / pf);
                in_f = qw0;
            } else {
                continue;
            }

            if ((bits != 4 && bits != 8) || in_f <= 0 || (in_f % n_groups) != 0) continue;
            const int gs = static_cast<int>(in_f / n_groups);
            if (cfg_gs > 0 && cfg_gs != gs) continue;
            if (gs != 32 && gs != 64 && gs != 128) continue;

            consumed[i] = consumed[sit->second] = true;
            if (has_z) consumed[zit->second] = true;
            if (has_g) consumed[git->second] = true;

            const std::string raw_w = base + ".weight";
            WorkItem wi;
            wi.kind          = WorkItem::Kind::GptqAwq;
            wi.w_idx         = i;
            wi.s_idx         = sit->second;
            wi.z_idx         = has_z ? static_cast<int>(zit->second) : -1;
            wi.g_idx         = has_g ? static_cast<int>(git->second) : -1;
            wi.out_name      = normalize_hf_names ? detail::normalize_hf_name(raw_w) : raw_w;
            wi.bits          = bits;
            wi.group_size    = gs;
            wi.is_awq        = is_awq;
            wi.gptq_plus_one = (!is_awq && !cfg_gptq_v2);
            work.push_back(std::move(wi));
        }
    }

    // 2c. FP8 (F8_E4M3 / F8_E5M2) + optional weight_scale_inv / weight_scale / scale_inv (ZERO inflation!)
    for (size_t i = 0; i < entries.size(); ++i) {
        if (consumed[i]) continue;
        const auto& e = entries[i];
        if (!e.is_fp8_e4m3 && !e.is_fp8_e5m2) continue;

        int sc_idx = -1;
        if (detail::ends_with(e.raw_name, ".weight")) {
            const std::string base = detail::strip_suffix(e.raw_name, ".weight");
            for (const char* suf : {".weight_scale_inv", ".weight_scale", ".scale_inv"}) {
                auto sit = raw_to_idx.find(base + suf);
                if (sit != raw_to_idx.end() && !consumed[sit->second] &&
                    entries[sit->second].is_float_scale()) {
                    sc_idx = static_cast<int>(sit->second);
                    break;
                }
            }
        }
        consumed[i] = true;
        if (sc_idx >= 0) consumed[static_cast<size_t>(sc_idx)] = true;

        WorkItem wi;
        wi.kind     = WorkItem::Kind::Fp8;
        wi.w_idx    = i;
        wi.z_idx    = sc_idx;
        wi.out_name = e.norm_name;
        work.push_back(std::move(wi));
    }

    // 2d. Remaining passthrough dense tensors
    for (size_t i = 0; i < entries.size(); ++i) {
        if (consumed[i]) continue;
        WorkItem wi;
        wi.kind     = WorkItem::Kind::Dense;
        wi.w_idx    = i;
        wi.out_name = entries[i].norm_name;
        work.push_back(std::move(wi));
    }

    // Sort by (shard_idx, file_offset) for sequential page-cache-friendly pread I/O
    std::sort(work.begin(), work.end(), [&](const WorkItem& a, const WorkItem& b) {
        const auto& ea = entries[a.w_idx];
        const auto& eb = entries[b.w_idx];
        if (ea.shard_idx != eb.shard_idx) return ea.shard_idx < eb.shard_idx;
        return ea.begin < eb.begin;
    });

    // Phase 3: Open shard FDs lazily (at most a tiny LRU cache of open FDs) and stream one tensor at a time!
    std::vector<detail::PreadFile> open_files(shards.size());
    auto pread_entry = [&](const Entry& e, std::vector<uint8_t>& dst) -> bool {
        auto& pf = open_files[e.shard_idx];
        if (
#if !defined(_WIN32)
            pf.fd < 0
#else
            pf.fp == nullptr
#endif
        ) {
            if (!pf.open(shards[e.shard_idx].path.string(), err)) return false;
        }
        const size_t nbytes = static_cast<size_t>(e.end - e.begin);
        dst.resize(nbytes);
        if (nbytes == 0) return true;
        if (!pf.read_at(shards[e.shard_idx].data_base + e.begin, dst.data(), nbytes)) {
            detail::set_err(err, "pread failed for tensor '" + e.raw_name + "'");
            return false;
        }
        return true;
    };

    for (const auto& wi : work) {
        StQuantHostPayload payload;
        size_t file_b = 0;
        size_t temp_b = 0;

        if (wi.kind == WorkItem::Kind::MlxAffine) {
            const auto& we = entries[wi.w_idx];
            const auto& se = entries[wi.s_idx];
            const auto& be = entries[wi.b_idx];
            std::vector<uint8_t> w_raw, s_raw, b_raw;
            if (!pread_entry(we, w_raw) || !pread_entry(se, s_raw) || !pread_entry(be, b_raw)) return false;
            file_b = w_raw.size() + s_raw.size() + b_raw.size();

            const int out_dim = static_cast<int>(we.st_shape[0]);
            const int in_dim  = static_cast<int>(se.st_shape[1] * wi.group_size);
            if (!repack_mlx_affine_buffers_to_st_quant(
                    wi.out_name, w_raw.data(), w_raw.size(),
                    s_raw.data(), s_raw.size(), b_raw.data(), b_raw.size(),
                    se.as_scale_dtype(), wi.bits, wi.group_size, out_dim, in_dim,
                    payload, err)) {
                return false;
            }
            temp_b = file_b + payload.gpu_bytes();
            if (stats) {
                if (wi.bits == 4) ++stats->n_affine_q4;
                else              ++stats->n_affine_q8;
            }
        } else if (wi.kind == WorkItem::Kind::GptqAwq) {
            const auto& we = entries[wi.w_idx];
            const auto& se = entries[wi.s_idx];
            std::vector<uint8_t> qw_raw, sc_raw, qz_raw, gidx_raw;
            if (!pread_entry(we, qw_raw) || !pread_entry(se, sc_raw)) return false;
            if (wi.z_idx >= 0 && !pread_entry(entries[static_cast<size_t>(wi.z_idx)], qz_raw)) return false;
            if (wi.g_idx >= 0 && !pread_entry(entries[static_cast<size_t>(wi.g_idx)], gidx_raw)) return false;
            file_b = qw_raw.size() + sc_raw.size() + qz_raw.size();

            const int out_dim = static_cast<int>(se.st_shape[1]);
            const int in_dim  = static_cast<int>(se.st_shape[0] * wi.group_size);

            bool non_trivial_gidx = false;
            if (!gidx_raw.empty() && gidx_raw.size() >= static_cast<size_t>(in_dim) * 4u) {
                for (int k = 0; k < in_dim; ++k) {
                    if (detail::rd_i32_le(gidx_raw.data() + static_cast<size_t>(k) * 4u) != k / wi.group_size) {
                        non_trivial_gidx = true;
                        break;
                    }
                }
            }
            if (non_trivial_gidx) {
                // GPTQ desc_act=true permutation: emit clean dense F16 fallback
                const int pf = 32 / wi.bits;
                const uint32_t qmask = (wi.bits == 4) ? 0x0Fu : 0xFFu;
                const size_t n_groups = static_cast<size_t>(se.st_shape[0]);
                payload.name        = wi.out_name;
                payload.dims        = {static_cast<int64_t>(in_dim), static_cast<int64_t>(out_dim)};
                payload.desc.format = StQuantFormat::None;
                payload.dense_dtype = "F16";
                payload.w_data.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) * 2u);
                auto* dst_f16 = reinterpret_cast<uint16_t*>(payload.w_data.data());
                for (int o = 0; o < out_dim; ++o) {
                    for (int k = 0; k < in_dim; ++k) {
                        int g = std::clamp<int>(detail::rd_i32_le(gidx_raw.data() + static_cast<size_t>(k) * 4u),
                                                0, static_cast<int>(n_groups) - 1);
                        const float sc = detail::read_scale_scalar(
                            sc_raw.data(), static_cast<size_t>(g) * static_cast<size_t>(out_dim) + static_cast<size_t>(o),
                            se.as_scale_dtype());
                        const uint32_t w = detail::rd_u32_le(
                            qw_raw.data() + (static_cast<size_t>(k / pf) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)) * 4u);
                        const uint32_t qv = (w >> static_cast<uint32_t>((k % pf) * wi.bits)) & qmask;
                        uint32_t zv = static_cast<uint32_t>(1u << (wi.bits - 1));
                        if (!qz_raw.empty()) {
                            const uint32_t zw = detail::rd_u32_le(
                                qz_raw.data() + (static_cast<size_t>(g) * static_cast<size_t>(out_dim / pf) + static_cast<size_t>(o / pf)) * 4u);
                            zv = ((zw >> static_cast<uint32_t>((o % pf) * wi.bits)) & qmask) + (wi.gptq_plus_one ? 1u : 0u);
                        }
                        dst_f16[static_cast<size_t>(o) * static_cast<size_t>(in_dim) + static_cast<size_t>(k)] =
                            detail::f32_to_fp16_bits(sc * (static_cast<float>(qv) - static_cast<float>(zv)));
                    }
                }
                if (stats) ++stats->n_dense;
            } else {
                if (!repack_gptq_awq_buffers_to_st_quant(
                        wi.out_name,
                        qw_raw.data(), qw_raw.size(),
                        sc_raw.data(), sc_raw.size(),
                        qz_raw.empty() ? nullptr : qz_raw.data(), qz_raw.size(),
                        se.as_scale_dtype(), wi.bits, wi.group_size, out_dim, in_dim,
                        wi.is_awq, wi.gptq_plus_one, payload, err)) {
                    return false;
                }
                if (stats) {
                    if (wi.bits == 4) ++stats->n_affine_q4;
                    else              ++stats->n_affine_q8;
                }
            }
            temp_b = file_b + gidx_raw.size() + payload.gpu_bytes();
        } else if (wi.kind == WorkItem::Kind::Fp8) {
            const auto& we = entries[wi.w_idx];
            std::vector<uint8_t> w_raw, s_raw;
            if (!pread_entry(we, w_raw)) return false;
            if (wi.z_idx >= 0 && !pread_entry(entries[static_cast<size_t>(wi.z_idx)], s_raw)) return false;
            file_b = w_raw.size() + s_raw.size();

            int64_t nel = 1;
            for (int64_t d : we.st_shape) nel *= std::max<int64_t>(1, d);
            const int out_dim = (we.st_shape.size() >= 2) ? static_cast<int>(we.st_shape[0]) : 1;
            const int in_dim  = (we.st_shape.size() >= 2) ? static_cast<int>(nel / std::max(1, out_dim))
                                                          : static_cast<int>(nel);
            int sr = 1, sc = 1, br = out_dim, bc = in_dim;
            StScaleDType sdt = StScaleDType::F32;
            if (wi.z_idx >= 0) {
                const auto& se = entries[static_cast<size_t>(wi.z_idx)];
                sdt = se.as_scale_dtype();
                if (se.st_shape.size() >= 2) {
                    sr = std::max(1, static_cast<int>(se.st_shape[0]));
                    sc = std::max(1, static_cast<int>(se.st_shape[1]));
                } else if (se.st_shape.size() == 1 && se.st_shape[0] > 1) {
                    if (se.st_shape[0] == out_dim) { sr = out_dim; sc = 1; }
                    else                           { sr = 1; sc = static_cast<int>(se.st_shape[0]); }
                }
                br = (out_dim + sr - 1) / sr;
                bc = (in_dim  + sc - 1) / sc;
                if (quant_cfg.is_object() && quant_cfg.contains("weight_block_size") &&
                    quant_cfg["weight_block_size"].is_array() &&
                    quant_cfg["weight_block_size"].as_array().size() == 2) {
                    const int cfg_br = static_cast<int>(quant_cfg["weight_block_size"].as_array()[0].as_int());
                    const int cfg_bc = static_cast<int>(quant_cfg["weight_block_size"].as_array()[1].as_int());
                    if (cfg_br > 0 && (out_dim + cfg_br - 1) / cfg_br == sr) br = cfg_br;
                    if (cfg_bc > 0 && (in_dim  + cfg_bc - 1) / cfg_bc == sc) bc = cfg_bc;
                }
            }
            if (!pack_fp8_buffers_to_st_quant(
                    wi.out_name, w_raw.data(), w_raw.size(), we.is_fp8_e5m2,
                    out_dim, in_dim,
                    s_raw.empty() ? nullptr : s_raw.data(), s_raw.size(), sdt,
                    sr, sc, br, bc, payload, err)) {
                return false;
            }
            temp_b = file_b + payload.sb_f16.size() * sizeof(uint16_t);
            w_raw.clear(); w_raw.shrink_to_fit();
            s_raw.clear(); s_raw.shrink_to_fit();
            if (stats) {
                if (we.is_fp8_e5m2) ++stats->n_fp8_e5m2;
                else                ++stats->n_fp8_e4m3;
            }
        } else {
            const auto& we = entries[wi.w_idx];
            payload.name        = wi.out_name;
            payload.desc.format = StQuantFormat::None;
            payload.dense_dtype = we.dt_str;
            payload.dims        = we.st_shape;
            if (payload.dims.empty()) payload.dims.push_back(1);
            else if (payload.dims.size() >= 2) std::reverse(payload.dims.begin(), payload.dims.end());
            if (!pread_entry(we, payload.w_data)) return false;
            file_b = payload.w_data.size();
            temp_b = payload.w_data.size();
            if (stats) ++stats->n_dense;
        }

        if (stats) {
            stats->total_file_bytes += file_b;
            stats->total_gpu_bytes  += payload.gpu_bytes();
            stats->peak_temp_bytes   = std::max(stats->peak_temp_bytes, temp_b);
        }

        if (!on_tensor(std::move(payload))) {
            detail::set_err(err, "Consumer stopped streaming at tensor '" + wi.out_name + "'");
            return false;
        }
    }

    return true;
}

} // namespace llmoo::st_quant
