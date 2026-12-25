#include "llmoo/backend/backend.hpp"
#include "llmoo/core/json.hpp"
#include "qwen4_ple.hpp"

#ifdef LLMOO_HAS_BACKEND_PLUGINS
#define LLMOO_MLX_PLUGIN_OVERRIDE override
#else
#define LLMOO_MLX_PLUGIN_OVERRIDE
#endif

#include <mlx/mlx.h>

#if __has_include("mlx/backend/metal/device.h") && __has_include("mlx/primitives.h")
#define LLMOO_MLX_DIRECT_METAL 1
#include "mlx/primitives.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#else
#define LLMOO_MLX_DIRECT_METAL 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mx = mlx::core;

namespace llmoo {

namespace {

int get_meta_int(const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
                 const std::string& key,
                 int def_val) {
    auto it = meta.find(key);
    if (it == meta.end()) return def_val;
    if (const auto* arr = std::get_if<mx::array>(&it->second)) {
        mx::array a = *arr;
        mx::eval(a);
        if (a.size() < 1) return def_val;
        switch (a.dtype().val()) {
            case mx::Dtype::Val::uint32: return static_cast<int>(a.item<uint32_t>());
            case mx::Dtype::Val::int32:  return static_cast<int>(a.item<int32_t>());
            case mx::Dtype::Val::uint64: return static_cast<int>(a.item<uint64_t>());
            case mx::Dtype::Val::int64:  return static_cast<int>(a.item<int64_t>());
            default:                     return def_val;
        }
    }
    return def_val;
}

float get_meta_float(const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
                     const std::string& key,
                     float def_val) {
    auto it = meta.find(key);
    if (it == meta.end()) return def_val;
    if (const auto* arr = std::get_if<mx::array>(&it->second)) {
        mx::array a = *arr;
        mx::eval(a);
        if (a.size() < 1) return def_val;
        if (a.dtype() == mx::float32) return a.item<float>();
        if (a.dtype() == mx::float16) return static_cast<float>(a.item<mx::float16_t>());
    }
    return def_val;
}

std::string get_meta_str(const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
                         const std::string& key,
                         const std::string& def_val) {
    auto it = meta.find(key);
    if (it == meta.end()) return def_val;
    if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
    return def_val;
}

std::string strip_weight_suffix(const std::string& name) {
    const std::string suffix = ".weight";
    if (name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return name.substr(0, name.size() - suffix.size());
    }
    return name;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

bool starts_with(const std::string& s, const char* prefix) {
    const size_t plen = std::strlen(prefix);
    return s.size() >= plen && s.compare(0, plen, prefix) == 0;
}

int pad_up(int value, int align) {
    return ((value + align - 1) / align) * align;
}

inline void get_scale_min_k4_mlx(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

mx::Dtype to_mlx_dtype(DType dt) {
    switch (dt) {
        case DType::F16:  return mx::float16;
        case DType::BF16: return mx::bfloat16;
        case DType::I64:  return mx::int64;
        default:          return mx::float32;
    }
}

void init_host_weights(std::vector<float>& buf,
                       const ParamSpec&    spec,
                       std::mt19937_64&    rng) {
    const int64_t fan_in  = spec.shape.empty() ? 1 : spec.shape[0];
    const int64_t fan_out = (spec.shape.size() >= 2) ? spec.shape[1] : fan_in;
    switch (spec.init) {
        case InitType::Zeros:
            std::fill(buf.begin(), buf.end(), 0.0f);
            break;
        case InitType::Ones:
            std::fill(buf.begin(), buf.end(), 1.0f);
            break;
        case InitType::HeNormal: {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / static_cast<float>(std::max<int64_t>(1, fan_in))));
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::HeUniform: {
            float lim = std::sqrt(6.0f / static_cast<float>(std::max<int64_t>(1, fan_in)));
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::XavierUniform: {
            float lim = std::sqrt(6.0f / static_cast<float>(std::max<int64_t>(1, fan_in + fan_out)));
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::XavierNormal: {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / static_cast<float>(std::max<int64_t>(1, fan_in + fan_out))));
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::Normal: {
            std::normal_distribution<float> dist(0.0f, 0.02f);
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::Uniform: {
            std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
            for (float& v : buf) v = dist(rng);
            break;
        }
    }
}

constexpr int gguf_fmt_id(DType dt) noexcept {
    switch (dt) {
        case DType::Q8_0:   return 0;
        case DType::Q5_0:   return 1;
        case DType::Q5_1:   return 2;
        case DType::Q4_0:   return 3;
        case DType::Q4_1:   return 4;
        case DType::Q4_K:   return 5;
        case DType::Q5_K:   return 6;
        case DType::Q6_K:   return 7;
        case DType::IQ4_XS: return 8;
        // Clean hooks reserved for Q2_K(9), Q3_K(10), IQ4_NL(11) once added to DType
        default:            return -1;
    }
}

constexpr bool gguf_fmt_is_32(int fmt) noexcept {
    return fmt >= 0 && fmt <= 4;
}

constexpr const char* kGgufMetalHeader = R"METAL(
constant int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float gguf_geglu(float g, float u) {
    float c = 0.7978845608f * (g + 0.044715f * g * g * g);
    float tc = metal::tanh(metal::clamp(c, -15.0f, 15.0f));
    return (0.5f * g * (1.0f + tc)) * u;
}

inline float gguf_swiglu(float g, float u) {
    return (g / (1.0f + metal::exp(-g))) * u;
}

inline void gguf_k4_scale_min(uint j, uint32_t s0, uint32_t s1, uint32_t s2,
                              thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = (s0 >> (8u * j)) & 63u;
        mn = (s1 >> (8u * j)) & 63u;
    } else {
        uint k = j - 4u;
        sc = ((s2 >> (8u * k)) & 0xFu) | (((s0 >> (8u * k + 6u)) & 3u) << 4);
        mn = ((s2 >> (8u * k + 4u)) & 0xFu) | (((s1 >> (8u * k + 6u)) & 3u) << 4);
    }
}

// 32-elem block dot helpers (4 lanes/block: sub = lane & 3u, covers 8 elems/lane)
inline float gguf_dot_q8_0(const device char4* qs_row,
                           const device half*  d_row,
                           float4 x0, float4 x1,
                           uint blk, uint sub) {
    ulong q8 = ((const device ulong*)qs_row)[blk * 4u + sub];
    char4 c0 = as_type<char4>(uint(q8));
    char4 c1 = as_type<char4>(uint(q8 >> 32));
    float dv = float(d_row[blk]);
    return dv * (metal::dot(x0, float4(c0)) + metal::dot(x1, float4(c1)));
}

inline float gguf_dot_q5_0(const device uint32_t* w_row,
                           float4 xl, float4 xh, float xsum,
                           uint blk, uint sub) {
    const device uint32_t* bp = w_row + (blk >> 1) * 11u;
    uint hp      = blk & 1u;
    uint32_t q4  = bp[hp * 4u + sub];
    uint32_t qhb = bp[8u + hp];
    half2 dd     = as_type<half2>(bp[10u]);
    float dv     = float(hp == 0u ? dd.x : dd.y);
    uint hb_lo   = qhb >> (sub * 4u);
    uint hb_hi   = qhb >> (16u + sub * 4u);
    float4 ql = float4(
        float(((q4 >>  0u) & 0xFu) | ((hb_lo & 1u) << 4)),
        float(((q4 >>  8u) & 0xFu) | ((hb_lo & 2u) << 3)),
        float(((q4 >> 16u) & 0xFu) | ((hb_lo & 4u) << 2)),
        float(((q4 >> 24u) & 0xFu) | ((hb_lo & 8u) << 1)));
    float4 qh_v = float4(
        float(((q4 >>  4u) & 0xFu) | ((hb_hi & 1u) << 4)),
        float(((q4 >> 12u) & 0xFu) | ((hb_hi & 2u) << 3)),
        float(((q4 >> 20u) & 0xFu) | ((hb_hi & 4u) << 2)),
        float(((q4 >> 28u) & 0xFu) | ((hb_hi & 8u) << 1)));
    return dv * (metal::dot(xl, ql) + metal::dot(xh, qh_v) - 16.0f * xsum);
}

inline float gguf_dot_q5_1(const device uint32_t* qs_row,
                           const device uint32_t* qh_row,
                           const device half2*    dm_row,
                           float4 xl, float4 xh, float xsum,
                           uint blk, uint sub) {
    uint32_t q4  = qs_row[blk * 4u + sub];
    uint32_t qhb = qh_row[blk];
    uint hb_lo   = qhb >> (sub * 4u);
    uint hb_hi   = qhb >> (16u + sub * 4u);
    float4 ql = float4(
        float(((q4 >>  0u) & 0xFu) | ((hb_lo & 1u) << 4)),
        float(((q4 >>  8u) & 0xFu) | ((hb_lo & 2u) << 3)),
        float(((q4 >> 16u) & 0xFu) | ((hb_lo & 4u) << 2)),
        float(((q4 >> 24u) & 0xFu) | ((hb_lo & 8u) << 1)));
    float4 qh_v = float4(
        float(((q4 >>  4u) & 0xFu) | ((hb_hi & 1u) << 4)),
        float(((q4 >> 12u) & 0xFu) | ((hb_hi & 2u) << 3)),
        float(((q4 >> 20u) & 0xFu) | ((hb_hi & 4u) << 2)),
        float(((q4 >> 28u) & 0xFu) | ((hb_hi & 8u) << 1)));
    half2 dm = dm_row[blk];
    return float(dm.x) * (metal::dot(xl, ql) + metal::dot(xh, qh_v)) + float(dm.y) * xsum;
}

inline float gguf_dot_q4_0(const device uint32_t* qs_row,
                           const device half*     d_row,
                           float4 xl, float4 xh, float xsum,
                           uint blk, uint sub) {
    uint32_t q4 = qs_row[blk * 4u + sub];
    float4 ql = float4(
        float((q4 >>  0u) & 0xFu), float((q4 >>  8u) & 0xFu),
        float((q4 >> 16u) & 0xFu), float((q4 >> 24u) & 0xFu));
    float4 qh_v = float4(
        float((q4 >>  4u) & 0xFu), float((q4 >> 12u) & 0xFu),
        float((q4 >> 20u) & 0xFu), float((q4 >> 28u) & 0xFu));
    return float(d_row[blk]) * (metal::dot(xl, ql) + metal::dot(xh, qh_v) - 8.0f * xsum);
}

inline float gguf_dot_q4_1(const device uint32_t* qs_row,
                           const device half2*    dm_row,
                           float4 xl, float4 xh, float xsum,
                           uint blk, uint sub) {
    uint32_t q4 = qs_row[blk * 4u + sub];
    float4 ql = float4(
        float((q4 >>  0u) & 0xFu), float((q4 >>  8u) & 0xFu),
        float((q4 >> 16u) & 0xFu), float((q4 >> 24u) & 0xFu));
    float4 qh_v = float4(
        float((q4 >>  4u) & 0xFu), float((q4 >> 12u) & 0xFu),
        float((q4 >> 20u) & 0xFu), float((q4 >> 28u) & 0xFu));
    half2 dm = dm_row[blk];
    return float(dm.x) * (metal::dot(xl, ql) + metal::dot(xh, qh_v)) + float(dm.y) * xsum;
}

// 256-elem super-block dot helpers (32 lanes/super-block = 8 elems/lane, 128B coalesced!)
inline float gguf_dot_q4_k(const device uint32_t* sb,
                           float4 xl, float4 xh, float xl_sum, float xh_sum,
                           uint lane) {
    half2 dm = as_type<half2>(sb[0]);
    uint32_t s0 = sb[1], s1 = sb[2], s2 = sb[3];
    uint g = lane >> 3;
    uint sc0, m0, sc1, m1;
    gguf_k4_scale_min(2u * g,      s0, s1, s2, sc0, m0);
    gguf_k4_scale_min(2u * g + 1u, s0, s1, s2, sc1, m1);
    uint32_t q4 = sb[4u + lane];
    float4 ql = float4(
        float((q4 >>  0u) & 0xFu), float((q4 >>  8u) & 0xFu),
        float((q4 >> 16u) & 0xFu), float((q4 >> 24u) & 0xFu));
    float4 qh_v = float4(
        float((q4 >>  4u) & 0xFu), float((q4 >> 12u) & 0xFu),
        float((q4 >> 20u) & 0xFu), float((q4 >> 28u) & 0xFu));
    return float(dm.x) * (float(sc0) * metal::dot(xl, ql) + float(sc1) * metal::dot(xh, qh_v))
         - float(dm.y) * (float(m0) * xl_sum + float(m1) * xh_sum);
}

inline float gguf_dot_q5_k(const device uint32_t* sb,
                           float4 xl, float4 xh, float xl_sum, float xh_sum,
                           uint lane) {
    half2 dm = as_type<half2>(sb[0]);
    uint32_t s0 = sb[1], s1 = sb[2], s2 = sb[3];
    uint g   = lane >> 3;
    uint sub = lane & 7u;
    uint sc0, m0, sc1, m1;
    gguf_k4_scale_min(2u * g,      s0, s1, s2, sc0, m0);
    gguf_k4_scale_min(2u * g + 1u, s0, s1, s2, sc1, m1);
    uint32_t qh4 = sb[4u + sub];
    uint32_t q4  = sb[12u + lane];
    uint sh0 = 2u * g;
    uint sh1 = sh0 + 1u;
    float4 ql = float4(
        float(((q4 >>  0u) & 0xFu) | (((qh4 >> ( 0u + sh0)) & 1u) << 4)),
        float(((q4 >>  8u) & 0xFu) | (((qh4 >> ( 8u + sh0)) & 1u) << 4)),
        float(((q4 >> 16u) & 0xFu) | (((qh4 >> (16u + sh0)) & 1u) << 4)),
        float(((q4 >> 24u) & 0xFu) | (((qh4 >> (24u + sh0)) & 1u) << 4)));
    float4 qh_v = float4(
        float(((q4 >>  4u) & 0xFu) | (((qh4 >> ( 0u + sh1)) & 1u) << 4)),
        float(((q4 >> 12u) & 0xFu) | (((qh4 >> ( 8u + sh1)) & 1u) << 4)),
        float(((q4 >> 20u) & 0xFu) | (((qh4 >> (16u + sh1)) & 1u) << 4)),
        float(((q4 >> 28u) & 0xFu) | (((qh4 >> (24u + sh1)) & 1u) << 4)));
    return float(dm.x) * (float(sc0) * metal::dot(xl, ql) + float(sc1) * metal::dot(xh, qh_v))
         - float(dm.y) * (float(m0) * xl_sum + float(m1) * xh_sum);
}

inline float gguf_dot_q6_k(const device uint32_t* sb,
                           half d_val,
                           float4 xl, float4 xh, float xl_sum, float xh_sum,
                           uint lane) {
    uint blk   = lane >> 4;
    uint qpair = (lane >> 3) & 1u;
    uint sub   = lane & 7u;
    uint is    = sub >> 2;
    uint qh_sh = qpair * 2u;
    uint32_t ql4 = sb[lane];
    uint32_t qh4 = sb[32u + blk * 8u + sub];
    const device int8_t* sc_ptr = (const device int8_t*)(sb + 48u);
    float sc_lo = float(sc_ptr[blk * 8u + qpair * 2u + is]);
    float sc_hi = float(sc_ptr[blk * 8u + qpair * 2u + 4u + is]);
    uint32_t qh_lo_b = qh4 >> qh_sh;
    uint32_t qh_hi_b = qh4 >> (qh_sh + 4u);
    float4 q_lo = float4(
        float(((ql4 >>  0u) & 0xFu) | (((qh_lo_b >>  0u) & 3u) << 4)),
        float(((ql4 >>  8u) & 0xFu) | (((qh_lo_b >>  8u) & 3u) << 4)),
        float(((ql4 >> 16u) & 0xFu) | (((qh_lo_b >> 16u) & 3u) << 4)),
        float(((ql4 >> 24u) & 0xFu) | (((qh_lo_b >> 24u) & 3u) << 4)));
    float4 q_hi = float4(
        float(((ql4 >>  4u) & 0xFu) | (((qh_hi_b >>  0u) & 3u) << 4)),
        float(((ql4 >> 12u) & 0xFu) | (((qh_hi_b >>  8u) & 3u) << 4)),
        float(((ql4 >> 20u) & 0xFu) | (((qh_hi_b >> 16u) & 3u) << 4)),
        float(((ql4 >> 28u) & 0xFu) | (((qh_hi_b >> 24u) & 3u) << 4)));
    return float(d_val) * (
        sc_lo * (metal::dot(xl, q_lo) - 32.0f * xl_sum) +
        sc_hi * (metal::dot(xh, q_hi) - 32.0f * xh_sum));
}

inline float gguf_dot_iq4_xs(const device uint32_t* sb,
                             float4 xl, float4 xh,
                             uint lane) {
    uint ib = lane >> 2;
    uint32_t hdr0 = sb[0];
    uint32_t sl   = sb[1];
    float d_val = float(as_type<half>(ushort(hdr0 & 0xFFFFu)));
    uint sh     = hdr0 >> 16;
    uint ls     = ((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
    float dl    = d_val * float(int(ls) - 32);
    uint32_t q4 = sb[2u + lane];
    float4 ql = float4(
        float(kvalues_iq4nl[(q4 >>  0u) & 0xFu]),
        float(kvalues_iq4nl[(q4 >>  8u) & 0xFu]),
        float(kvalues_iq4nl[(q4 >> 16u) & 0xFu]),
        float(kvalues_iq4nl[(q4 >> 24u) & 0xFu]));
    float4 qh_v = float4(
        float(kvalues_iq4nl[(q4 >>  4u) & 0xFu]),
        float(kvalues_iq4nl[(q4 >> 12u) & 0xFu]),
        float(kvalues_iq4nl[(q4 >> 20u) & 0xFu]),
        float(kvalues_iq4nl[(q4 >> 28u) & 0xFu]));
    return dl * (metal::dot(xl, ql) + metal::dot(xh, qh_v));
}
)METAL";

#if LLMOO_MLX_DIRECT_METAL

struct FdEmbedParams {
    uint32_t fmt;
    uint32_t K;
    uint32_t has_norm;
    uint32_t pad0;
    float    scale;
    float    eps;
};

struct FdGemvParams {
    uint32_t fmt;
    uint32_t K;
    uint32_t N;
    uint32_t has_bias;
    uint32_t rows_per_tg;
    uint32_t act_mode;
    uint32_t n_q;
    uint32_t n_k;
    uint32_t n_v;
    uint32_t het_q50_q80;
    uint32_t n_sq;
    float    eps;
};

struct FdNormParams {
    uint32_t D;
    uint32_t pad0;
    float    eps;
    float    softcap;
};

struct FdAttnParams {
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t gqa_group;
    uint32_t rope_dim;
    uint32_t has_qk_norm;
    uint32_t interleaved;
    uint32_t is_ring;
    uint32_t ring_len;
    uint32_t kv_cap;
    uint32_t pos;
    float    eps;
    float    attn_scale;
};

struct FdDequantParams {
    uint32_t fmt;
    uint32_t N;
    uint32_t K;
    uint32_t row_off;
    uint32_t k_tiles;
    uint32_t pad0;
};

struct FdQmmParams {
    uint32_t fmt;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
    uint32_t pad0;
};

struct FdGateUpQmmParams {
    uint32_t fmt;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t act_mode; // 0 = SwiGLU, 1 = GeGLU
    uint32_t has_bias; // bit 0 = gate_b, bit 1 = up_b
};

struct FdQkvQmmParams {
    uint32_t fmt;
    uint32_t M;
    uint32_t K;
    uint32_t n_q;
    uint32_t n_k;
    uint32_t n_v;
    uint32_t het_q50_q80;
    uint32_t has_bias;
};

struct FdQmmSplitKParams {
    uint32_t fmt;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t k_per_split;
    uint32_t n_splits;
};

struct FdSplitKReduceParams {
    uint32_t M;
    uint32_t N;
    uint32_t n_splits;
    uint32_t has_bias;
};

struct FdPrefillGqaParams {
    uint32_t L_q;
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t gqa_group;
    uint32_t eff_n_past;
    uint32_t rlen;
    uint32_t k_buf_len;
    uint32_t q_h_stride;
    uint32_t k_h_stride;
    uint32_t v_h_stride;
    uint32_t q_l_stride;
    uint32_t k_l_stride;
    uint32_t v_l_stride;
    uint32_t pad0;
    float    attn_scale;
    float    softcap;
};

struct FdBatchNormParams {
    uint32_t D;
    uint32_t n_rows;
    float    eps;
    uint32_t pad0;
};

static const char* const kLlmooDirectMetalKernels = R"METAL(
constant uint kFmt [[function_constant(0)]];
constant uint kAux [[function_constant(1)]];

struct FdEmbedParams {
    uint fmt;
    uint K;
    uint has_norm;
    uint pad0;
    float scale;
    float eps;
};

struct FdGemvParams {
    uint fmt;
    uint K;
    uint N;
    uint has_bias;
    uint rows_per_tg;
    uint act_mode;
    uint n_q;
    uint n_k;
    uint n_v;
    uint het_q50_q80;
    uint n_sq;
    float eps;
};

struct FdNormParams {
    uint D;
    uint pad0;
    float eps;
    float softcap;
};

struct FdAttnParams {
    uint n_head;
    uint n_kv;
    uint gqa_group;
    uint rope_dim;
    uint has_qk_norm;
    uint interleaved;
    uint is_ring;
    uint ring_len;
    uint kv_cap;
    uint pos;
    float eps;
    float attn_scale;
};

struct FdDequantParams {
    uint fmt;
    uint N;
    uint K;
    uint row_off;
    uint k_tiles;
    uint pad0;
};

struct FdQmmParams {
    uint fmt;
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint pad0;
};

struct FdGateUpQmmParams {
    uint fmt;
    uint M;
    uint N;
    uint K;
    uint act_mode;
    uint has_bias;
};

struct FdQkvQmmParams {
    uint fmt;
    uint M;
    uint K;
    uint n_q;
    uint n_k;
    uint n_v;
    uint het_q50_q80;
    uint has_bias;
};

struct FdQmmSplitKParams {
    uint fmt;
    uint M;
    uint N;
    uint K;
    uint k_per_split;
    uint n_splits;
};

struct FdSplitKReduceParams {
    uint M;
    uint N;
    uint n_splits;
    uint has_bias;
};

struct FdPrefillGqaParams {
    uint  L_q;
    uint  n_head;
    uint  n_kv;
    uint  gqa_group;
    uint  eff_n_past;
    uint  rlen;
    uint  k_buf_len;
    uint  q_h_stride;
    uint  k_h_stride;
    uint  v_h_stride;
    uint  q_l_stride;
    uint  k_l_stride;
    uint  v_l_stride;
    uint  pad0;
    float attn_scale;
    float softcap;
};

struct FdBatchNormParams {
    uint  D;
    uint  n_rows;
    float eps;
    uint  pad0;
};

// ============================================================================
// 1. Fused Embed + Scale + Optional First RMSNorm (1 TG of 256 threads)
// ============================================================================
kernel void llmoo_fd_embed_scale_norm(
    const device int*       ids    [[buffer(0)]],
    const device uint32_t*  buf0   [[buffer(1)]],
    const device uint32_t*  buf1   [[buffer(2)]],
    const device uint32_t*  buf2   [[buffer(3)]],
    const device half*      w_norm [[buffer(4)]],
    device half*            x_out  [[buffer(5)]],
    device half*            h_out  [[buffer(6)]],
    constant FdEmbedParams& p      [[buffer(7)]],
    uint lid                       [[thread_position_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint row = uint(ids[0]);
    uint K   = p.K;
    uint fmt = p.fmt;
    threadgroup float sg_sums[8];
    float acc_sq = 0.0f;

    if (fmt == 99u) {
        const device half* src = (const device half*)buf0 + size_t(row) * K;
        for (uint c = lid; c < K; c += 256u) {
            half xv = half(float(src[c]) * p.scale);
            x_out[c] = xv;
            float xf = float(xv);
            acc_sq += xf * xf;
        }
    } else {
        uint n_g8 = K >> 3;
        for (uint tid_x = lid; tid_x < n_g8; tid_x += 256u) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            uint ol = 0u, oh = 0u;
            if (fmt == 0u) {
                uint n_blk = K >> 5;
                uint blk   = tid_x >> 2;
                uint sub   = tid_x & 3u;
                float dv   = float(((const device half*)buf1)[size_t(row) * n_blk + blk]);
                const device char4* qs = (const device char4*)buf0 + size_t(row) * (K >> 2);
                char4 c0 = qs[blk * 8u + sub * 2u];
                char4 c1 = qs[blk * 8u + sub * 2u + 1u];
                ol = blk * 32u + sub * 8u;
                oh = ol + 4u;
                v0 = float(c0.x)*dv; v1 = float(c0.y)*dv; v2 = float(c0.z)*dv; v3 = float(c0.w)*dv;
                v4 = float(c1.x)*dv; v5 = float(c1.y)*dv; v6 = float(c1.z)*dv; v7 = float(c1.w)*dv;
            } else if (fmt == 1u) {
                uint blk = tid_x >> 2;
                uint sub = tid_x & 3u;
                const device uint32_t* bp = buf0 + (size_t(row) * (K >> 6) + (blk >> 1)) * 11u;
                uint hp      = blk & 1u;
                uint32_t q4  = bp[hp * 4u + sub];
                uint32_t qhb = bp[8u + hp];
                half2 dd     = as_type<half2>(bp[10u]);
                float dv     = float(hp == 0u ? dd.x : dd.y);
                float mv     = -16.0f * dv;
                uint hb_lo   = qhb >> (sub * 4u);
                uint hb_hi   = qhb >> (16u + sub * 4u);
                ol = blk * 32u + sub * 4u; oh = ol + 16u;
                v0 = float(((q4>> 0u)&0xFu)|((hb_lo&1u)<<4))*dv+mv;
                v1 = float(((q4>> 8u)&0xFu)|((hb_lo&2u)<<3))*dv+mv;
                v2 = float(((q4>>16u)&0xFu)|((hb_lo&4u)<<2))*dv+mv;
                v3 = float(((q4>>24u)&0xFu)|((hb_lo&8u)<<1))*dv+mv;
                v4 = float(((q4>> 4u)&0xFu)|((hb_hi&1u)<<4))*dv+mv;
                v5 = float(((q4>>12u)&0xFu)|((hb_hi&2u)<<3))*dv+mv;
                v6 = float(((q4>>20u)&0xFu)|((hb_hi&4u)<<2))*dv+mv;
                v7 = float(((q4>>28u)&0xFu)|((hb_hi&8u)<<1))*dv+mv;
            } else if (fmt == 2u) {
                uint n_blk = K >> 5;
                uint blk   = tid_x >> 2;
                uint sub   = tid_x & 3u;
                const device uint32_t* qs = buf0 + size_t(row) * (K >> 3);
                const device uint32_t* qh = buf1 + size_t(row) * n_blk;
                uint32_t q4  = qs[blk * 4u + sub];
                uint32_t qhb = qh[blk];
                uint hb_lo   = qhb >> (sub * 4u);
                uint hb_hi   = qhb >> (16u + sub * 4u);
                half2 dm = ((const device half2*)buf2)[size_t(row) * n_blk + blk];
                float dv = float(dm.x), mv = float(dm.y);
                ol = blk * 32u + sub * 4u; oh = ol + 16u;
                v0 = float(((q4>> 0u)&0xFu)|((hb_lo&1u)<<4))*dv+mv;
                v1 = float(((q4>> 8u)&0xFu)|((hb_lo&2u)<<3))*dv+mv;
                v2 = float(((q4>>16u)&0xFu)|((hb_lo&4u)<<2))*dv+mv;
                v3 = float(((q4>>24u)&0xFu)|((hb_lo&8u)<<1))*dv+mv;
                v4 = float(((q4>> 4u)&0xFu)|((hb_hi&1u)<<4))*dv+mv;
                v5 = float(((q4>>12u)&0xFu)|((hb_hi&2u)<<3))*dv+mv;
                v6 = float(((q4>>20u)&0xFu)|((hb_hi&4u)<<2))*dv+mv;
                v7 = float(((q4>>28u)&0xFu)|((hb_hi&8u)<<1))*dv+mv;
            } else if (fmt == 3u || fmt == 4u) {
                uint n_blk = K >> 5;
                uint blk   = tid_x >> 2;
                uint sub   = tid_x & 3u;
                const device uint32_t* qs = buf0 + size_t(row) * (K >> 3);
                uint32_t q4 = qs[blk * 4u + sub];
                float dv, mv;
                if (fmt == 3u) {
                    dv = float(((const device half*)buf1)[size_t(row) * n_blk + blk]);
                    mv = -8.0f * dv;
                } else {
                    half2 dm = ((const device half2*)buf1)[size_t(row) * n_blk + blk];
                    dv = float(dm.x); mv = float(dm.y);
                }
                ol = blk * 32u + sub * 4u; oh = ol + 16u;
                v0 = float((q4>> 0u)&0xFu)*dv+mv; v1 = float((q4>> 8u)&0xFu)*dv+mv;
                v2 = float((q4>>16u)&0xFu)*dv+mv; v3 = float((q4>>24u)&0xFu)*dv+mv;
                v4 = float((q4>> 4u)&0xFu)*dv+mv; v5 = float((q4>>12u)&0xFu)*dv+mv;
                v6 = float((q4>>20u)&0xFu)*dv+mv; v7 = float((q4>>28u)&0xFu)*dv+mv;
            } else if (fmt == 5u) {
                uint n_sb = K >> 8;
                uint sbi  = tid_x >> 5;
                uint ln   = tid_x & 31u;
                uint g    = ln >> 3;
                uint sub  = ln & 7u;
                const device uint32_t* sb = buf0 + (size_t(row) * n_sb + sbi) * 36u;
                half2 dm = as_type<half2>(sb[0]);
                uint sc0, m0, sc1, m1;
                gguf_k4_scale_min(2u*g,      sb[1], sb[2], sb[3], sc0, m0);
                gguf_k4_scale_min(2u*g + 1u, sb[1], sb[2], sb[3], sc1, m1);
                float d0 = float(dm.x)*float(sc0), mn0 = float(dm.y)*float(m0);
                float d1 = float(dm.x)*float(sc1), mn1 = float(dm.y)*float(m1);
                uint32_t q4 = sb[4u + ln];
                ol = sbi*256u + (2u*g)*32u + sub*4u; oh = ol + 32u;
                v0 = d0*float((q4>> 0u)&0xFu)-mn0; v1 = d0*float((q4>> 8u)&0xFu)-mn0;
                v2 = d0*float((q4>>16u)&0xFu)-mn0; v3 = d0*float((q4>>24u)&0xFu)-mn0;
                v4 = d1*float((q4>> 4u)&0xFu)-mn1; v5 = d1*float((q4>>12u)&0xFu)-mn1;
                v6 = d1*float((q4>>20u)&0xFu)-mn1; v7 = d1*float((q4>>28u)&0xFu)-mn1;
            } else if (fmt == 6u) {
                uint n_sb = K >> 8;
                uint sbi  = tid_x >> 5;
                uint ln   = tid_x & 31u;
                uint g    = ln >> 3;
                uint sub  = ln & 7u;
                const device uint32_t* sb = buf0 + (size_t(row) * n_sb + sbi) * 44u;
                half2 dm = as_type<half2>(sb[0]);
                uint sc0, m0, sc1, m1;
                gguf_k4_scale_min(2u*g,      sb[1], sb[2], sb[3], sc0, m0);
                gguf_k4_scale_min(2u*g + 1u, sb[1], sb[2], sb[3], sc1, m1);
                float d0 = float(dm.x)*float(sc0), mn0 = float(dm.y)*float(m0);
                float d1 = float(dm.x)*float(sc1), mn1 = float(dm.y)*float(m1);
                uint32_t qh4 = sb[4u + sub];
                uint32_t q4  = sb[12u + ln];
                uint sh0 = 2u*g, sh1 = sh0 + 1u;
                ol = sbi*256u + (2u*g)*32u + sub*4u; oh = ol + 32u;
                v0 = d0*float(((q4>> 0u)&0xFu)|(((qh4>>( 0u+sh0))&1u)<<4))-mn0;
                v1 = d0*float(((q4>> 8u)&0xFu)|(((qh4>>( 8u+sh0))&1u)<<4))-mn0;
                v2 = d0*float(((q4>>16u)&0xFu)|(((qh4>>(16u+sh0))&1u)<<4))-mn0;
                v3 = d0*float(((q4>>24u)&0xFu)|(((qh4>>(24u+sh0))&1u)<<4))-mn0;
                v4 = d1*float(((q4>> 4u)&0xFu)|(((qh4>>( 0u+sh1))&1u)<<4))-mn1;
                v5 = d1*float(((q4>>12u)&0xFu)|(((qh4>>( 8u+sh1))&1u)<<4))-mn1;
                v6 = d1*float(((q4>>20u)&0xFu)|(((qh4>>(16u+sh1))&1u)<<4))-mn1;
                v7 = d1*float(((q4>>28u)&0xFu)|(((qh4>>(24u+sh1))&1u)<<4))-mn1;
            } else if (fmt == 7u) {
                uint n_sb  = K >> 8;
                uint sbi   = tid_x >> 5;
                uint ln    = tid_x & 31u;
                uint blk   = ln >> 4;
                uint qpair = (ln >> 3) & 1u;
                uint sub   = ln & 7u;
                uint is    = sub >> 2;
                uint qh_sh = qpair * 2u;
                const device uint32_t* sb = buf0 + (size_t(row) * n_sb + sbi) * 52u;
                float dv = float(((const device half*)buf1)[size_t(row) * n_sb + sbi]);
                uint32_t ql4 = sb[ln];
                uint32_t qh4 = sb[32u + blk*8u + sub];
                const device int8_t* sc_ptr = (const device int8_t*)(sb + 48u);
                float d_lo = dv * float(sc_ptr[blk*8u + qpair*2u + is]);
                float d_hi = dv * float(sc_ptr[blk*8u + qpair*2u + 4u + is]);
                uint32_t qh_lo_b = qh4 >> qh_sh;
                uint32_t qh_hi_b = qh4 >> (qh_sh + 4u);
                ol = sbi*256u + blk*128u + qpair*32u + sub*4u; oh = ol + 64u;
                v0 = d_lo*(float(((ql4>> 0u)&0xFu)|(((qh_lo_b>> 0u)&3u)<<4))-32.0f);
                v1 = d_lo*(float(((ql4>> 8u)&0xFu)|(((qh_lo_b>> 8u)&3u)<<4))-32.0f);
                v2 = d_lo*(float(((ql4>>16u)&0xFu)|(((qh_lo_b>>16u)&3u)<<4))-32.0f);
                v3 = d_lo*(float(((ql4>>24u)&0xFu)|(((qh_lo_b>>24u)&3u)<<4))-32.0f);
                v4 = d_hi*(float(((ql4>> 4u)&0xFu)|(((qh_hi_b>> 0u)&3u)<<4))-32.0f);
                v5 = d_hi*(float(((ql4>>12u)&0xFu)|(((qh_hi_b>> 8u)&3u)<<4))-32.0f);
                v6 = d_hi*(float(((ql4>>20u)&0xFu)|(((qh_hi_b>>16u)&3u)<<4))-32.0f);
                v7 = d_hi*(float(((ql4>>28u)&0xFu)|(((qh_hi_b>>24u)&3u)<<4))-32.0f);
            } else {
                uint n_sb = K >> 8;
                uint sbi  = tid_x >> 5;
                uint ln   = tid_x & 31u;
                uint ib   = ln >> 2;
                uint sub  = ln & 3u;
                const device uint32_t* sb = buf0 + (size_t(row) * n_sb + sbi) * 34u;
                uint32_t hdr0 = sb[0], sl = sb[1];
                float d_val = float(as_type<half>(ushort(hdr0 & 0xFFFFu)));
                uint sh = hdr0 >> 16;
                uint ls = ((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
                float dl = d_val * float(int(ls) - 32);
                uint32_t q4 = sb[2u + ln];
                ol = sbi*256u + ib*32u + sub*4u; oh = ol + 16u;
                v0 = dl*float(kvalues_iq4nl[(q4>> 0u)&0xFu]); v1 = dl*float(kvalues_iq4nl[(q4>> 8u)&0xFu]);
                v2 = dl*float(kvalues_iq4nl[(q4>>16u)&0xFu]); v3 = dl*float(kvalues_iq4nl[(q4>>24u)&0xFu]);
                v4 = dl*float(kvalues_iq4nl[(q4>> 4u)&0xFu]); v5 = dl*float(kvalues_iq4nl[(q4>>12u)&0xFu]);
                v6 = dl*float(kvalues_iq4nl[(q4>>20u)&0xFu]); v7 = dl*float(kvalues_iq4nl[(q4>>28u)&0xFu]);
            }
            half4 hlo = half4(half(half(v0)*half(p.scale)), half(half(v1)*half(p.scale)),
                              half(half(v2)*half(p.scale)), half(half(v3)*half(p.scale)));
            half4 hhi = half4(half(half(v4)*half(p.scale)), half(half(v5)*half(p.scale)),
                              half(half(v6)*half(p.scale)), half(half(v7)*half(p.scale)));
            if (p.scale == 1.0f) {
                hlo = half4(half(v0), half(v1), half(v2), half(v3));
                hhi = half4(half(v4), half(v5), half(v6), half(v7));
            }
            ((device half4*)x_out)[ol >> 2] = hlo;
            ((device half4*)x_out)[oh >> 2] = hhi;
            float4 flo = float4(hlo), fhi = float4(hhi);
            acc_sq += metal::dot(flo, flo) + metal::dot(fhi, fhi);
        }
    }

    if (p.has_norm != 0u) {
        acc_sq = simd_sum(acc_sq);
        if (lane == 0u) sg_sums[sg] = acc_sq;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        float inv = metal::precise::rsqrt(tot / float(K) + p.eps);
        for (uint c = lid; c < K; c += 256u) {
            h_out[c] = half(float(x_out[c]) * inv * float(w_norm[c]));
        }
    }
}

// ============================================================================
// 2. High-Occupancy Split-K=2 & NR0=2 GEMV for 32-elem GGUF (compile-time kFmt/kAux!)
// ============================================================================
kernel void llmoo_fd_gemv_32_sk2(
    const device half*     x       [[buffer(0)]],
    const device uint32_t* buf0    [[buffer(1)]],
    const device uint32_t* buf1    [[buffer(2)]],
    const device uint32_t* buf2    [[buffer(3)]],
    const device half*     bias    [[buffer(4)]],
    const device half*     x_res   [[buffer(5)]],
    const device half*     w_post  [[buffer(6)]],
    device half*           y       [[buffer(7)]],
    device float4*         part_sq [[buffer(8)]],
    constant FdGemvParams& p       [[buffer(9)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const bool has_bias = ((kAux & 1u) != 0u);
    const uint sq_mode  = (kAux >> 1);
    uint pair   = sg >> 1;
    uint k_half = sg & 1u;
    uint r0     = tg_id * 8u + pair * 2u;
    uint r1     = r0 + 1u;
    bool valid0 = (r0 < p.N);
    bool valid1 = (r1 < p.N);
    uint r1_c   = metal::min(r1, p.N - 1u);

    uint n_blk  = p.K >> 5;
    uint mid    = n_blk >> 1;
    uint b_beg  = (k_half == 0u) ? 0u : mid;
    uint b_end  = (k_half == 0u) ? mid : n_blk;
    uint blk_in = lane >> 2;
    uint sub    = lane & 3u;

    const device half4* xv4 = (const device half4*)x;
    float a0 = 0.0f, a1 = 0.0f;

    if (valid0) {
        if (kFmt == 0u) {
            const device char4* q0 = (const device char4*)buf0 + size_t(r0) * (p.K >> 2);
            const device char4* q1 = (const device char4*)buf0 + size_t(r1_c) * (p.K >> 2);
            const device half*  d0 = (const device half*)buf1  + size_t(r0) * n_blk;
            const device half*  d1 = (const device half*)buf1  + size_t(r1_c) * n_blk;
            for (uint b0 = b_beg; b0 < b_end; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < b_end) {
                    uint xi = blk * 8u + sub * 2u;
                    float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                    a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                    a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                }
            }
        } else if (kFmt == 1u) {
            size_t rw = size_t(p.K >> 6) * 11u;
            const device uint32_t* w0 = buf0 + size_t(r0) * rw;
            const device uint32_t* w1 = buf0 + size_t(r1_c) * rw;
            for (uint b0 = b_beg; b0 < b_end; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < b_end) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q5_0(w0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q5_0(w1, xl, xh, xs, blk, sub);
                }
            }
        } else if (kFmt == 2u) {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1_c) * (p.K >> 3);
            const device uint32_t* h0 = buf1 + size_t(r0) * n_blk;
            const device uint32_t* h1 = buf1 + size_t(r1_c) * n_blk;
            const device half2*    m0 = (const device half2*)buf2 + size_t(r0) * n_blk;
            const device half2*    m1 = (const device half2*)buf2 + size_t(r1_c) * n_blk;
            for (uint b0 = b_beg; b0 < b_end; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < b_end) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q5_1(q0, h0, m0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q5_1(q1, h1, m1, xl, xh, xs, blk, sub);
                }
            }
        } else if (kFmt == 3u) {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1_c) * (p.K >> 3);
            const device half*     d0 = (const device half*)buf1 + size_t(r0) * n_blk;
            const device half*     d1 = (const device half*)buf1 + size_t(r1_c) * n_blk;
            for (uint b0 = b_beg; b0 < b_end; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < b_end) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q4_0(q0, d0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q4_0(q1, d1, xl, xh, xs, blk, sub);
                }
            }
        } else {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1_c) * (p.K >> 3);
            const device half2*    m0 = (const device half2*)buf1 + size_t(r0) * n_blk;
            const device half2*    m1 = (const device half2*)buf1 + size_t(r1_c) * n_blk;
            for (uint b0 = b_beg; b0 < b_end; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < b_end) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q4_1(q0, m0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q4_1(q1, m1, xl, xh, xs, blk, sub);
                }
            }
        }
    }

    float s0 = simd_sum(a0);
    float s1 = simd_sum(a1);
    threadgroup float2 tg_part[8];
    threadgroup float4 tg_sq[4];
    if (lane == 0u) tg_part[sg] = float2(s0, s1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_half == 0u && lane == 0u) {
        float4 sq_p = float4(0.0f);
        float2 tot  = tg_part[sg] + tg_part[sg + 1u];
        if (valid0) {
            half bv0 = half(has_bias ? (tot.x + float(bias[r0])) : tot.x);
            half ov0 = (sq_mode == 1u) ? half(float(x_res[r0]) + float(bv0)) : bv0;
            y[r0] = ov0;
            if (sq_mode == 1u) {
                float f0 = float(ov0);
                sq_p.x += f0 * f0;
            } else if (sq_mode == 2u) {
                float brf = float(ov0), xrf = float(x_res[r0]), bwf = brf * float(w_post[r0]);
                sq_p += float4(brf * brf, xrf * xrf, xrf * bwf, bwf * bwf);
            }
        }
        if (valid1) {
            half bv1 = half(has_bias ? (tot.y + float(bias[r1])) : tot.y);
            half ov1 = (sq_mode == 1u) ? half(float(x_res[r1]) + float(bv1)) : bv1;
            y[r1] = ov1;
            if (sq_mode == 1u) {
                float f1 = float(ov1);
                sq_p.x += f1 * f1;
            } else if (sq_mode == 2u) {
                float brf = float(ov1), xrf = float(x_res[r1]), bwf = brf * float(w_post[r1]);
                sq_p += float4(brf * brf, xrf * xrf, xrf * bwf, bwf * bwf);
            }
        }
        if (sq_mode != 0u) tg_sq[pair] = sq_p;
    }
    if (sq_mode != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) {
            part_sq[tg_id] = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
        }
    }
}

kernel void llmoo_fd_gemv_32_nr2(
    const device half*     x       [[buffer(0)]],
    const device uint32_t* buf0    [[buffer(1)]],
    const device uint32_t* buf1    [[buffer(2)]],
    const device uint32_t* buf2    [[buffer(3)]],
    const device half*     bias    [[buffer(4)]],
    const device half*     x_res   [[buffer(5)]],
    const device half*     w_post  [[buffer(6)]],
    device half*           y       [[buffer(7)]],
    device float4*         part_sq [[buffer(8)]],
    constant FdGemvParams& p       [[buffer(9)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const bool has_bias = ((kAux & 1u) != 0u);
    const uint sq_mode  = (kAux >> 1);
    uint out_row = (tg_id * 2u + sg) * 2u;
    bool valid0  = (out_row < p.N);
    bool valid1  = (out_row + 1u < p.N);
    uint r0 = valid0 ? out_row : (p.N - 1u);
    uint r1 = metal::min(out_row + 1u, p.N - 1u);

    uint n_blk       = p.K >> 5;
    uint aligned_blk = n_blk & ~7u;
    uint blk_in      = lane >> 2;
    uint sub         = lane & 3u;
    const device half4* xv4 = (const device half4*)x;
    float a0 = 0.0f, a1 = 0.0f;

    if (valid0) {
        if (kFmt == 0u) {
            const device char4* q0 = (const device char4*)buf0 + size_t(r0) * (p.K >> 2);
            const device char4* q1 = (const device char4*)buf0 + size_t(r1) * (p.K >> 2);
            const device half*  d0 = (const device half*)buf1  + size_t(r0) * n_blk;
            const device half*  d1 = (const device half*)buf1  + size_t(r1) * n_blk;
            for (uint b0 = 0u; b0 < aligned_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                uint xi  = blk * 8u + sub * 2u;
                float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
            }
            if (aligned_blk + blk_in < n_blk) {
                uint blk = aligned_blk + blk_in;
                uint xi  = blk * 8u + sub * 2u;
                float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
            }
        } else if (kFmt == 1u) {
            size_t rw = size_t(p.K >> 6) * 11u;
            const device uint32_t* w0 = buf0 + size_t(r0) * rw;
            const device uint32_t* w1 = buf0 + size_t(r1) * rw;
            for (uint b0 = 0u; b0 < aligned_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                float4 xl = float4(xv4[blk * 8u + sub]);
                float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q5_0(w0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q5_0(w1, xl, xh, xs, blk, sub);
            }
            if (aligned_blk + blk_in < n_blk) {
                uint blk = aligned_blk + blk_in;
                float4 xl = float4(xv4[blk * 8u + sub]);
                float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q5_0(w0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q5_0(w1, xl, xh, xs, blk, sub);
            }
        } else if (kFmt == 2u) {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
            const device uint32_t* h0 = buf1 + size_t(r0) * n_blk;
            const device uint32_t* h1 = buf1 + size_t(r1) * n_blk;
            const device half2*    m0 = (const device half2*)buf2 + size_t(r0) * n_blk;
            const device half2*    m1 = (const device half2*)buf2 + size_t(r1) * n_blk;
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q5_1(q0, h0, m0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q5_1(q1, h1, m1, xl, xh, xs, blk, sub);
                }
            }
        } else if (kFmt == 3u) {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
            const device half*     d0 = (const device half*)buf1 + size_t(r0) * n_blk;
            const device half*     d1 = (const device half*)buf1 + size_t(r1) * n_blk;
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q4_0(q0, d0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q4_0(q1, d1, xl, xh, xs, blk, sub);
                }
            }
        } else {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
            const device half2*    m0 = (const device half2*)buf1 + size_t(r0) * n_blk;
            const device half2*    m1 = (const device half2*)buf1 + size_t(r1) * n_blk;
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q4_1(q0, m0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q4_1(q1, m1, xl, xh, xs, blk, sub);
                }
            }
        }
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1);
    threadgroup float4 tg_sq[2];
    if (lane == 0u) {
        float4 sq_sg = float4(0.0f);
        if (valid0) {
            half bv0 = half(has_bias ? (t0 + float(bias[r0])) : t0);
            half ov0 = (sq_mode == 1u) ? half(float(x_res[r0]) + float(bv0)) : bv0;
            y[r0] = ov0;
            if (sq_mode == 1u) {
                float f0 = float(ov0);
                sq_sg.x += f0 * f0;
            } else if (sq_mode == 2u) {
                float brf = float(ov0), xrf = float(x_res[r0]), bwf = brf * float(w_post[r0]);
                sq_sg += float4(brf * brf, xrf * xrf, xrf * bwf, bwf * bwf);
            }
        }
        if (valid1) {
            uint r1_w = out_row + 1u;
            half bv1 = half(has_bias ? (t1 + float(bias[r1_w])) : t1);
            half ov1 = (sq_mode == 1u) ? half(float(x_res[r1_w]) + float(bv1)) : bv1;
            y[r1_w] = ov1;
            if (sq_mode == 1u) {
                float f1 = float(ov1);
                sq_sg.x += f1 * f1;
            } else if (sq_mode == 2u) {
                float brf = float(ov1), xrf = float(x_res[r1_w]), bwf = brf * float(w_post[r1_w]);
                sq_sg += float4(brf * brf, xrf * xrf, xrf * bwf, bwf * bwf);
            }
        }
        if (sq_mode != 0u) tg_sq[sg] = sq_sg;
    }
    if (sq_mode != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) part_sq[tg_id] = tg_sq[0] + tg_sq[1];
    }
}

// ============================================================================
// 3. Large-N 4-Row/SG GEMV for 32-elem GGUF (2 SGs/TG = 8 rows/TG -> 576+ GB/s!)
// ============================================================================
kernel void llmoo_fd_gemv_32_nr4(
    const device half*     x    [[buffer(0)]],
    const device uint32_t* buf0 [[buffer(1)]],
    const device uint32_t* buf1 [[buffer(2)]],
    const device uint32_t* buf2 [[buffer(3)]],
    const device half*     bias [[buffer(4)]],
    device half*           y    [[buffer(5)]],
    constant FdGemvParams& p    [[buffer(6)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint out_row = (tg_id * 2u + sg) * 4u;
    if (out_row >= p.N) return;
    uint r0 = out_row;
    uint r1 = metal::min(out_row + 1u, p.N - 1u);
    uint r2 = metal::min(out_row + 2u, p.N - 1u);
    uint r3 = metal::min(out_row + 3u, p.N - 1u);

    uint n_blk       = p.K >> 5;
    uint aligned_blk = n_blk & ~7u;
    uint blk_in      = lane >> 2;
    uint sub         = lane & 3u;
    const device half4* xv4 = (const device half4*)x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (kFmt == 0u) {
        const device char4* q0 = (const device char4*)buf0 + size_t(r0) * (p.K >> 2);
        const device char4* q1 = (const device char4*)buf0 + size_t(r1) * (p.K >> 2);
        const device char4* q2 = (const device char4*)buf0 + size_t(r2) * (p.K >> 2);
        const device char4* q3 = (const device char4*)buf0 + size_t(r3) * (p.K >> 2);
        const device half*  d0 = (const device half*)buf1  + size_t(r0) * n_blk;
        const device half*  d1 = (const device half*)buf1  + size_t(r1) * n_blk;
        const device half*  d2 = (const device half*)buf1  + size_t(r2) * n_blk;
        const device half*  d3 = (const device half*)buf1  + size_t(r3) * n_blk;
        for (uint b0 = 0u; b0 < aligned_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            uint xi  = blk * 8u + sub * 2u;
            float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
            a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
            a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
            a2 += gguf_dot_q8_0(q2, d2, x0, x1, blk, sub);
            a3 += gguf_dot_q8_0(q3, d3, x0, x1, blk, sub);
        }
        if (aligned_blk + blk_in < n_blk) {
            uint blk = aligned_blk + blk_in;
            uint xi  = blk * 8u + sub * 2u;
            float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
            a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
            a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
            a2 += gguf_dot_q8_0(q2, d2, x0, x1, blk, sub);
            a3 += gguf_dot_q8_0(q3, d3, x0, x1, blk, sub);
        }
    } else if (kFmt == 1u) {
        size_t rw = size_t(p.K >> 6) * 11u;
        const device uint32_t* w0 = buf0 + size_t(r0) * rw;
        const device uint32_t* w1 = buf0 + size_t(r1) * rw;
        const device uint32_t* w2 = buf0 + size_t(r2) * rw;
        const device uint32_t* w3 = buf0 + size_t(r3) * rw;
        for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            if (blk < n_blk) {
                float4 xl = float4(xv4[blk * 8u + sub]);
                float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q5_0(w0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q5_0(w1, xl, xh, xs, blk, sub);
                a2 += gguf_dot_q5_0(w2, xl, xh, xs, blk, sub);
                a3 += gguf_dot_q5_0(w3, xl, xh, xs, blk, sub);
            }
        }
    } else if (kFmt == 2u) {
        const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
        const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
        const device uint32_t* q2 = buf0 + size_t(r2) * (p.K >> 3);
        const device uint32_t* q3 = buf0 + size_t(r3) * (p.K >> 3);
        const device uint32_t* h0 = buf1 + size_t(r0) * n_blk;
        const device uint32_t* h1 = buf1 + size_t(r1) * n_blk;
        const device uint32_t* h2 = buf1 + size_t(r2) * n_blk;
        const device uint32_t* h3 = buf1 + size_t(r3) * n_blk;
        const device half2*    m0 = (const device half2*)buf2 + size_t(r0) * n_blk;
        const device half2*    m1 = (const device half2*)buf2 + size_t(r1) * n_blk;
        const device half2*    m2 = (const device half2*)buf2 + size_t(r2) * n_blk;
        const device half2*    m3 = (const device half2*)buf2 + size_t(r3) * n_blk;
        for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            if (blk < n_blk) {
                float4 xl = float4(xv4[blk * 8u + sub]);
                float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q5_1(q0, h0, m0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q5_1(q1, h1, m1, xl, xh, xs, blk, sub);
                a2 += gguf_dot_q5_1(q2, h2, m2, xl, xh, xs, blk, sub);
                a3 += gguf_dot_q5_1(q3, h3, m3, xl, xh, xs, blk, sub);
            }
        }
    } else if (kFmt == 3u) {
        const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
        const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
        const device uint32_t* q2 = buf0 + size_t(r2) * (p.K >> 3);
        const device uint32_t* q3 = buf0 + size_t(r3) * (p.K >> 3);
        const device half*     d0 = (const device half*)buf1 + size_t(r0) * n_blk;
        const device half*     d1 = (const device half*)buf1 + size_t(r1) * n_blk;
        const device half*     d2 = (const device half*)buf1 + size_t(r2) * n_blk;
        const device half*     d3 = (const device half*)buf1 + size_t(r3) * n_blk;
        for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            if (blk < n_blk) {
                float4 xl = float4(xv4[blk * 8u + sub]);
                float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q4_0(q0, d0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q4_0(q1, d1, xl, xh, xs, blk, sub);
                a2 += gguf_dot_q4_0(q2, d2, xl, xh, xs, blk, sub);
                a3 += gguf_dot_q4_0(q3, d3, xl, xh, xs, blk, sub);
            }
        }
    } else {
        const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
        const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
        const device uint32_t* q2 = buf0 + size_t(r2) * (p.K >> 3);
        const device uint32_t* q3 = buf0 + size_t(r3) * (p.K >> 3);
        const device half2*    m0 = (const device half2*)buf1 + size_t(r0) * n_blk;
        const device half2*    m1 = (const device half2*)buf1 + size_t(r1) * n_blk;
        const device half2*    m2 = (const device half2*)buf1 + size_t(r2) * n_blk;
        const device half2*    m3 = (const device half2*)buf1 + size_t(r3) * n_blk;
        for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            if (blk < n_blk) {
                float4 xl = float4(xv4[blk * 8u + sub]);
                float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q4_1(q0, m0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q4_1(q1, m1, xl, xh, xs, blk, sub);
                a2 += gguf_dot_q4_1(q2, m2, xl, xh, xs, blk, sub);
                a3 += gguf_dot_q4_1(q3, m3, xl, xh, xs, blk, sub);
            }
        }
    }

    float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
    if (lane == 0u) {
        y[r0] = half((kAux != 0u) ? (t0 + float(bias[r0])) : t0);
        if (out_row + 1u < p.N) y[out_row + 1u] = half((kAux != 0u) ? (t1 + float(bias[out_row + 1u])) : t1);
        if (out_row + 2u < p.N) y[out_row + 2u] = half((kAux != 0u) ? (t2 + float(bias[out_row + 2u])) : t2);
        if (out_row + 3u < p.N) y[out_row + 3u] = half((kAux != 0u) ? (t3 + float(bias[out_row + 3u])) : t3);
    }
}

// ============================================================================
// 4. High-Occupancy Split-K=2 & NR0=2 GEMV for 256-elem GGUF (compile-time kFmt!)
// ============================================================================
kernel void llmoo_fd_gemv_256_sk2(
    const device half*     x       [[buffer(0)]],
    const device uint32_t* buf0    [[buffer(1)]],
    const device uint32_t* buf1    [[buffer(2)]],
    const device half*     bias    [[buffer(3)]],
    const device half*     x_res   [[buffer(4)]],
    const device half*     w_post  [[buffer(5)]],
    device half*           y       [[buffer(6)]],
    device float4*         part_sq [[buffer(7)]],
    constant FdGemvParams& p       [[buffer(8)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const bool has_bias = ((kAux & 1u) != 0u);
    const uint sq_mode  = (kAux >> 1);
    uint pair   = sg >> 1;
    uint k_half = sg & 1u;
    uint r0     = tg_id * 8u + pair * 2u;
    uint r1     = r0 + 1u;
    bool valid0 = (r0 < p.N);
    bool valid1 = (r1 < p.N);
    uint r1_c   = metal::min(r1, p.N - 1u);

    uint n_sb   = p.K >> 8;
    uint sb_u32 = (kFmt == 5u) ? 36u : ((kFmt == 6u) ? 44u : ((kFmt == 7u) ? 52u : 34u));
    uint x_lo_v4, x_hi_v4;
    if (kFmt == 5u || kFmt == 6u) {
        uint g = lane >> 3, sub = lane & 7u;
        x_lo_v4 = (2u * g) * 8u + sub; x_hi_v4 = x_lo_v4 + 8u;
    } else if (kFmt == 7u) {
        uint blk = lane >> 4, qpair = (lane >> 3) & 1u, sub = lane & 7u;
        x_lo_v4 = blk * 32u + qpair * 8u + sub; x_hi_v4 = x_lo_v4 + 16u;
    } else {
        uint ib = lane >> 2, sub = lane & 3u;
        x_lo_v4 = ib * 8u + sub; x_hi_v4 = x_lo_v4 + 4u;
    }

    const device half4* xv4 = (const device half4*)x;
    float a0 = 0.0f, a1 = 0.0f;
    if (valid0) {
        uint mid   = n_sb >> 1;
        uint b_beg = (k_half == 0u) ? 0u : mid;
        uint b_end = (k_half == 0u) ? mid : n_sb;
        const device uint32_t* w0 = buf0 + size_t(r0) * n_sb * sb_u32;
        const device uint32_t* w1 = buf0 + size_t(r1_c) * n_sb * sb_u32;
        const device half*     d0 = (const device half*)buf1 + size_t(r0) * n_sb;
        const device half*     d1 = (const device half*)buf1 + size_t(r1_c) * n_sb;
        for (uint sbi = b_beg; sbi < b_end; ++sbi) {
            float4 xl = float4(xv4[sbi * 64u + x_lo_v4]);
            float4 xh = float4(xv4[sbi * 64u + x_hi_v4]);
            float xl_s = xl.x + xl.y + xl.z + xl.w;
            float xh_s = xh.x + xh.y + xh.z + xh.w;
            if (kFmt == 5u) {
                a0 += gguf_dot_q4_k(w0 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q4_k(w1 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
            } else if (kFmt == 6u) {
                a0 += gguf_dot_q5_k(w0 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q5_k(w1 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
            } else if (kFmt == 7u) {
                a0 += gguf_dot_q6_k(w0 + sbi * 52u, d0[sbi], xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q6_k(w1 + sbi * 52u, d1[sbi], xl, xh, xl_s, xh_s, lane);
            } else {
                a0 += gguf_dot_iq4_xs(w0 + sbi * 34u, xl, xh, lane);
                a1 += gguf_dot_iq4_xs(w1 + sbi * 34u, xl, xh, lane);
            }
        }
    }

    float s0 = simd_sum(a0);
    float s1 = simd_sum(a1);
    threadgroup float2 tg_part[8];
    threadgroup float4 tg_sq[4];
    if (lane == 0u) tg_part[sg] = float2(s0, s1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_half == 0u && lane == 0u) {
        float4 sq_p = float4(0.0f);
        float2 tot  = tg_part[sg] + tg_part[sg + 1u];
        if (valid0) {
            half bv0 = half(has_bias ? (tot.x + float(bias[r0])) : tot.x);
            half ov0 = (sq_mode == 1u) ? half(float(x_res[r0]) + float(bv0)) : bv0;
            y[r0] = ov0;
            if (sq_mode == 1u) {
                float f0 = float(ov0);
                sq_p.x += f0 * f0;
            } else if (sq_mode == 2u) {
                float brf = float(ov0), xrf = float(x_res[r0]), bwf = brf * float(w_post[r0]);
                sq_p += float4(brf * brf, xrf * xrf, xrf * bwf, bwf * bwf);
            }
        }
        if (valid1) {
            half bv1 = half(has_bias ? (tot.y + float(bias[r1])) : tot.y);
            half ov1 = (sq_mode == 1u) ? half(float(x_res[r1]) + float(bv1)) : bv1;
            y[r1] = ov1;
            if (sq_mode == 1u) {
                float f1 = float(ov1);
                sq_p.x += f1 * f1;
            } else if (sq_mode == 2u) {
                float brf = float(ov1), xrf = float(x_res[r1]), bwf = brf * float(w_post[r1]);
                sq_p += float4(brf * brf, xrf * xrf, xrf * bwf, bwf * bwf);
            }
        }
        if (sq_mode != 0u) tg_sq[pair] = sq_p;
    }
    if (sq_mode != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) {
            part_sq[tg_id] = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
        }
    }
}

kernel void llmoo_fd_gemv_256_nr2(
    const device half*     x       [[buffer(0)]],
    const device uint32_t* buf0    [[buffer(1)]],
    const device uint32_t* buf1    [[buffer(2)]],
    const device half*     bias    [[buffer(3)]],
    const device half*     x_res   [[buffer(4)]],
    const device half*     w_post  [[buffer(5)]],
    device half*           y       [[buffer(6)]],
    device float4*         part_sq [[buffer(7)]],
    constant FdGemvParams& p       [[buffer(8)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const bool has_bias = ((kAux & 1u) != 0u);
    const uint sq_mode  = (kAux >> 1);
    uint out_row = (tg_id * 2u + sg) * 2u;
    bool valid0  = (out_row < p.N);
    bool valid1  = (out_row + 1u < p.N);
    uint r0 = valid0 ? out_row : (p.N - 1u);
    uint r1 = metal::min(out_row + 1u, p.N - 1u);

    uint n_sb   = p.K >> 8;
    uint sb_u32 = (kFmt == 5u) ? 36u : ((kFmt == 6u) ? 44u : ((kFmt == 7u) ? 52u : 34u));
    uint x_lo_v4, x_hi_v4;
    if (kFmt == 5u || kFmt == 6u) {
        uint g = lane >> 3, sub = lane & 7u;
        x_lo_v4 = (2u * g) * 8u + sub; x_hi_v4 = x_lo_v4 + 8u;
    } else if (kFmt == 7u) {
        uint blk = lane >> 4, qpair = (lane >> 3) & 1u, sub = lane & 7u;
        x_lo_v4 = blk * 32u + qpair * 8u + sub; x_hi_v4 = x_lo_v4 + 16u;
    } else {
        uint ib = lane >> 2, sub = lane & 3u;
        x_lo_v4 = ib * 8u + sub; x_hi_v4 = x_lo_v4 + 4u;
    }

    const device half4* xv4 = (const device half4*)x;
    float a0 = 0.0f, a1 = 0.0f;
    if (valid0) {
        const device uint32_t* w0 = buf0 + size_t(r0) * n_sb * sb_u32;
        const device uint32_t* w1 = buf0 + size_t(r1) * n_sb * sb_u32;
        const device half*     d0 = (const device half*)buf1 + size_t(r0) * n_sb;
        const device half*     d1 = (const device half*)buf1 + size_t(r1) * n_sb;
        for (uint sbi = 0u; sbi < n_sb; ++sbi) {
            float4 xl = float4(xv4[sbi * 64u + x_lo_v4]);
            float4 xh = float4(xv4[sbi * 64u + x_hi_v4]);
            float xl_s = xl.x + xl.y + xl.z + xl.w;
            float xh_s = xh.x + xh.y + xh.z + xh.w;
            if (kFmt == 5u) {
                a0 += gguf_dot_q4_k(w0 + sbi*36u, xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q4_k(w1 + sbi*36u, xl, xh, xl_s, xh_s, lane);
            } else if (kFmt == 6u) {
                a0 += gguf_dot_q5_k(w0 + sbi*44u, xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q5_k(w1 + sbi*44u, xl, xh, xl_s, xh_s, lane);
            } else if (kFmt == 7u) {
                a0 += gguf_dot_q6_k(w0 + sbi*52u, d0[sbi], xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q6_k(w1 + sbi*52u, d1[sbi], xl, xh, xl_s, xh_s, lane);
            } else {
                a0 += gguf_dot_iq4_xs(w0 + sbi*34u, xl, xh, lane);
                a1 += gguf_dot_iq4_xs(w1 + sbi*34u, xl, xh, lane);
            }
        }
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1);
    threadgroup float4 tg_sq[2];
    if (lane == 0u) {
        float4 sq_sg = float4(0.0f);
        if (valid0) {
            half bv0 = half(has_bias ? (t0 + float(bias[r0])) : t0);
            half ov0 = (sq_mode == 1u) ? half(float(x_res[r0]) + float(bv0)) : bv0;
            y[r0] = ov0;
            if (sq_mode == 1u) {
                float f0 = float(ov0);
                sq_sg.x += f0 * f0;
            } else if (sq_mode == 2u) {
                float brf = float(ov0), xrf = float(x_res[r0]), bwf = brf * float(w_post[r0]);
                sq_sg += float4(brf * brf, xrf * xrf, xrf * bwf, bwf * bwf);
            }
        }
        if (valid1) {
            uint r1_w = out_row + 1u;
            half bv1 = half(has_bias ? (t1 + float(bias[r1_w])) : t1);
            half ov1 = (sq_mode == 1u) ? half(float(x_res[r1_w]) + float(bv1)) : bv1;
            y[r1_w] = ov1;
            if (sq_mode == 1u) {
                float f1 = float(ov1);
                sq_sg.x += f1 * f1;
            } else if (sq_mode == 2u) {
                float brf = float(ov1), xrf = float(x_res[r1_w]), bwf = brf * float(w_post[r1_w]);
                sq_sg += float4(brf * brf, xrf * xrf, xrf * bwf, bwf * bwf);
            }
        }
        if (sq_mode != 0u) tg_sq[sg] = sq_sg;
    }
    if (sq_mode != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) part_sq[tg_id] = tg_sq[0] + tg_sq[1];
    }
}

// ============================================================================
// 5. Large-N 4-Row/SG GEMV for 256-elem GGUF (2 SGs/TG = 8 rows/TG)
// ============================================================================
kernel void llmoo_fd_gemv_256_nr4(
    const device half*     x    [[buffer(0)]],
    const device uint32_t* buf0 [[buffer(1)]],
    const device uint32_t* buf1 [[buffer(2)]],
    const device half*     bias [[buffer(3)]],
    device half*           y    [[buffer(4)]],
    constant FdGemvParams& p    [[buffer(5)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint out_row = (tg_id * 2u + sg) * 4u;
    if (out_row >= p.N) return;
    uint r0 = out_row;
    uint r1 = metal::min(out_row + 1u, p.N - 1u);
    uint r2 = metal::min(out_row + 2u, p.N - 1u);
    uint r3 = metal::min(out_row + 3u, p.N - 1u);

    uint n_sb   = p.K >> 8;
    uint sb_u32 = (kFmt == 5u) ? 36u : ((kFmt == 6u) ? 44u : ((kFmt == 7u) ? 52u : 34u));
    uint x_lo_v4, x_hi_v4;
    if (kFmt == 5u || kFmt == 6u) {
        uint g = lane >> 3, sub = lane & 7u;
        x_lo_v4 = (2u * g) * 8u + sub; x_hi_v4 = x_lo_v4 + 8u;
    } else if (kFmt == 7u) {
        uint blk = lane >> 4, qpair = (lane >> 3) & 1u, sub = lane & 7u;
        x_lo_v4 = blk * 32u + qpair * 8u + sub; x_hi_v4 = x_lo_v4 + 16u;
    } else {
        uint ib = lane >> 2, sub = lane & 3u;
        x_lo_v4 = ib * 8u + sub; x_hi_v4 = x_lo_v4 + 4u;
    }

    const device half4*    xv4 = (const device half4*)x;
    const device uint32_t* w0  = buf0 + size_t(r0) * n_sb * sb_u32;
    const device uint32_t* w1  = buf0 + size_t(r1) * n_sb * sb_u32;
    const device uint32_t* w2  = buf0 + size_t(r2) * n_sb * sb_u32;
    const device uint32_t* w3  = buf0 + size_t(r3) * n_sb * sb_u32;
    const device half*     d0  = (const device half*)buf1 + size_t(r0) * n_sb;
    const device half*     d1  = (const device half*)buf1 + size_t(r1) * n_sb;
    const device half*     d2  = (const device half*)buf1 + size_t(r2) * n_sb;
    const device half*     d3  = (const device half*)buf1 + size_t(r3) * n_sb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint sbi = 0u; sbi < n_sb; ++sbi) {
        float4 xl = float4(xv4[sbi * 64u + x_lo_v4]);
        float4 xh = float4(xv4[sbi * 64u + x_hi_v4]);
        float xl_s = xl.x + xl.y + xl.z + xl.w;
        float xh_s = xh.x + xh.y + xh.z + xh.w;
        if (kFmt == 5u) {
            a0 += gguf_dot_q4_k(w0 + sbi*36u, xl, xh, xl_s, xh_s, lane);
            a1 += gguf_dot_q4_k(w1 + sbi*36u, xl, xh, xl_s, xh_s, lane);
            a2 += gguf_dot_q4_k(w2 + sbi*36u, xl, xh, xl_s, xh_s, lane);
            a3 += gguf_dot_q4_k(w3 + sbi*36u, xl, xh, xl_s, xh_s, lane);
        } else if (kFmt == 6u) {
            a0 += gguf_dot_q5_k(w0 + sbi*44u, xl, xh, xl_s, xh_s, lane);
            a1 += gguf_dot_q5_k(w1 + sbi*44u, xl, xh, xl_s, xh_s, lane);
            a2 += gguf_dot_q5_k(w2 + sbi*44u, xl, xh, xl_s, xh_s, lane);
            a3 += gguf_dot_q5_k(w3 + sbi*44u, xl, xh, xl_s, xh_s, lane);
        } else if (kFmt == 7u) {
            a0 += gguf_dot_q6_k(w0 + sbi*52u, d0[sbi], xl, xh, xl_s, xh_s, lane);
            a1 += gguf_dot_q6_k(w1 + sbi*52u, d1[sbi], xl, xh, xl_s, xh_s, lane);
            a2 += gguf_dot_q6_k(w2 + sbi*52u, d2[sbi], xl, xh, xl_s, xh_s, lane);
            a3 += gguf_dot_q6_k(w3 + sbi*52u, d3[sbi], xl, xh, xl_s, xh_s, lane);
        } else {
            a0 += gguf_dot_iq4_xs(w0 + sbi*34u, xl, xh, lane);
            a1 += gguf_dot_iq4_xs(w1 + sbi*34u, xl, xh, lane);
            a2 += gguf_dot_iq4_xs(w2 + sbi*34u, xl, xh, lane);
            a3 += gguf_dot_iq4_xs(w3 + sbi*34u, xl, xh, lane);
        }
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
    if (lane == 0u) {
        y[r0] = half((kAux != 0u) ? (t0 + float(bias[r0])) : t0);
        if (out_row + 1u < p.N) y[out_row + 1u] = half((kAux != 0u) ? (t1 + float(bias[out_row + 1u])) : t1);
        if (out_row + 2u < p.N) y[out_row + 2u] = half((kAux != 0u) ? (t2 + float(bias[out_row + 2u])) : t2);
        if (out_row + 3u < p.N) y[out_row + 3u] = half((kAux != 0u) ? (t3 + float(bias[out_row + 3u])) : t3);
    }
}

// ============================================================================
// 6. Zero-TG-Blocker On-The-Fly Norm Prologue Helper (16B TG mem, 0 bank conflicts!)
// ============================================================================
inline float4 fd_load_h4(uint prologue_mode, uint idx,
                         const device half4* xv4,
                         const device half4* xr_in4,
                         const device half4* wpo4,
                         const device half4* wpr4,
                         float inv_post, float inv_pre) {
    if (prologue_mode == 0u) {
        return float4(xv4[idx]);
    } else if (prologue_mode == 1u) {
        return float4(xv4[idx]) * (float4(wpr4[idx]) * inv_pre);
    } else {
        float4 x_new4 = metal::fma(float4(xv4[idx]) * inv_post, float4(wpo4[idx]), float4(xr_in4[idx]));
        return x_new4 * (float4(wpr4[idx]) * inv_pre);
    }
}

// ============================================================================
// 6b. Fused Gate + Up + (SwiGLU | GeGLU) + On-The-Fly Norm Prologue (N_SG=2, 4 rows/TG, 16B TG mem!)
//    kAux bit 0 = act_mode (0=SwiGLU, 1=GeGLU), bits 1..2 = prologue_mode (0=none, 1=ResRmsNorm, 2=PostNormResPreNorm)
// ============================================================================
kernel void llmoo_fd_gateup_32(
    const device half*     x         [[buffer(0)]],
    const device uint32_t* g0        [[buffer(1)]],
    const device uint32_t* g1        [[buffer(2)]],
    const device uint32_t* g2        [[buffer(3)]],
    const device uint32_t* u0        [[buffer(4)]],
    const device uint32_t* u1        [[buffer(5)]],
    const device uint32_t* u2        [[buffer(6)]],
    const device half*     x_res_in  [[buffer(7)]],
    const device half*     w_post    [[buffer(8)]],
    const device half*     w_pre     [[buffer(9)]],
    const device float4*   part_sq   [[buffer(10)]],
    device half*           x_res_out [[buffer(11)]],
    device half*           y         [[buffer(12)]],
    constant FdGemvParams& p         [[buffer(13)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint act_mode      = kAux & 1u;
    const uint prologue_mode = kAux >> 1;

    threadgroup float4 tg_red4[4];
    float inv_post = 1.0f;
    float inv_pre  = 1.0f;

    const device half4* xv4    = (const device half4*)x;
    const device half4* xr_in4 = (const device half4*)x_res_in;
    const device half4* wpo4   = (const device half4*)w_post;
    const device half4* wpr4   = (const device half4*)w_pre;

    if (prologue_mode == 1u) {
        uint lid = sg * 32u + lane;
        float acc = 0.0f;
        for (uint i = lid; i < p.n_sq; i += 128u) acc += part_sq[i].x;
        acc = simd_sum(acc);
        if (lane == 0u) tg_red4[sg].x = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tg_red4[0].x + tg_red4[1].x) + (tg_red4[2].x + tg_red4[3].x);
        inv_pre = metal::precise::rsqrt(tot / float(p.K) + p.eps);
    } else if (prologue_mode == 2u) {
        uint lid = sg * 32u + lane;
        float4 acc4 = float4(0.0f);
        for (uint i = lid; i < p.n_sq; i += 128u) acc4 += part_sq[i];
        acc4 = float4(simd_sum(acc4.x), simd_sum(acc4.y), simd_sum(acc4.z), simd_sum(acc4.w));
        if (lane == 0u) tg_red4[sg] = acc4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 tot4 = (tg_red4[0] + tg_red4[1]) + (tg_red4[2] + tg_red4[3]);
        inv_post = metal::precise::rsqrt(tot4.x / float(p.K) + p.eps);
        float tot_pre = metal::max(tot4.y + 2.0f * inv_post * tot4.z + (inv_post * inv_post) * tot4.w, 0.0f);
        inv_pre  = metal::precise::rsqrt(tot_pre / float(p.K) + p.eps);
        if (tg_id == 0u) {
            uint k4 = p.K >> 2;
            device half4* xr_o4 = (device half4*)x_res_out;
            for (uint c4 = lid; c4 < k4; c4 += 128u) {
                half4 post4 = half4(float4(xv4[c4]) * inv_post * float4(wpo4[c4]));
                xr_o4[c4] = half4(float4(xr_in4[c4]) + float4(post4));
            }
        }
    }

    uint out_row = (tg_id * 4u + sg) * 2u;
    if (out_row >= p.N) return;

    uint n_blk       = p.K >> 5;
    uint aligned_blk = n_blk & ~7u;
    uint blk_in      = lane >> 2;
    uint sub         = lane & 3u;

    {
        uint r0 = out_row;
        uint r1 = metal::min(out_row + 1u, p.N - 1u);
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

        if (kFmt == 0u) {
            size_t s4 = size_t(p.K >> 2);
            const device char4* gq0 = (const device char4*)g0 + size_t(r0) * s4;
            const device char4* gq1 = (const device char4*)g0 + size_t(r1) * s4;
            const device half*  gd0 = (const device half*)g1  + size_t(r0) * n_blk;
            const device half*  gd1 = (const device half*)g1  + size_t(r1) * n_blk;
            const device char4* uq0 = (const device char4*)u0 + size_t(r0) * s4;
            const device char4* uq1 = (const device char4*)u0 + size_t(r1) * s4;
            const device half*  ud0 = (const device half*)u1  + size_t(r0) * n_blk;
            const device half*  ud1 = (const device half*)u1  + size_t(r1) * n_blk;
            for (uint b0 = 0u; b0 < aligned_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                uint xi  = blk * 8u + sub * 2u;
                float4 x0 = fd_load_h4(prologue_mode, xi,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float4 x1 = fd_load_h4(prologue_mode, xi + 1u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                ag0 += gguf_dot_q8_0(gq0, gd0, x0, x1, blk, sub);
                au0 += gguf_dot_q8_0(uq0, ud0, x0, x1, blk, sub);
                ag1 += gguf_dot_q8_0(gq1, gd1, x0, x1, blk, sub);
                au1 += gguf_dot_q8_0(uq1, ud1, x0, x1, blk, sub);
            }
            if (aligned_blk + blk_in < n_blk) {
                uint blk = aligned_blk + blk_in;
                uint xi  = blk * 8u + sub * 2u;
                float4 x0 = fd_load_h4(prologue_mode, xi,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float4 x1 = fd_load_h4(prologue_mode, xi + 1u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                ag0 += gguf_dot_q8_0(gq0, gd0, x0, x1, blk, sub);
                au0 += gguf_dot_q8_0(uq0, ud0, x0, x1, blk, sub);
                ag1 += gguf_dot_q8_0(gq1, gd1, x0, x1, blk, sub);
                au1 += gguf_dot_q8_0(uq1, ud1, x0, x1, blk, sub);
            }
        } else if (kFmt == 1u) {
            size_t rw = size_t(p.K >> 6) * 11u;
            const device uint32_t* gw0 = g0 + size_t(r0) * rw;
            const device uint32_t* gw1 = g0 + size_t(r1) * rw;
            const device uint32_t* uw0 = u0 + size_t(r0) * rw;
            const device uint32_t* uw1 = u0 + size_t(r1) * rw;
            for (uint b0 = 0u; b0 < aligned_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                uint il  = blk * 8u + sub;
                float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                ag0 += gguf_dot_q5_0(gw0, xl, xh, xs, blk, sub);
                au0 += gguf_dot_q5_0(uw0, xl, xh, xs, blk, sub);
                ag1 += gguf_dot_q5_0(gw1, xl, xh, xs, blk, sub);
                au1 += gguf_dot_q5_0(uw1, xl, xh, xs, blk, sub);
            }
            if (aligned_blk + blk_in < n_blk) {
                uint blk = aligned_blk + blk_in;
                uint il  = blk * 8u + sub;
                float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                ag0 += gguf_dot_q5_0(gw0, xl, xh, xs, blk, sub);
                au0 += gguf_dot_q5_0(uw0, xl, xh, xs, blk, sub);
                ag1 += gguf_dot_q5_0(gw1, xl, xh, xs, blk, sub);
                au1 += gguf_dot_q5_0(uw1, xl, xh, xs, blk, sub);
            }
        } else if (kFmt == 2u) {
            size_t s8 = size_t(p.K >> 3);
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    uint il = blk * 8u + sub;
                    float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                    float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    ag0 += gguf_dot_q5_1(g0+size_t(r0)*s8, g1+size_t(r0)*n_blk, (const device half2*)g2+size_t(r0)*n_blk, xl, xh, xs, blk, sub);
                    au0 += gguf_dot_q5_1(u0+size_t(r0)*s8, u1+size_t(r0)*n_blk, (const device half2*)u2+size_t(r0)*n_blk, xl, xh, xs, blk, sub);
                    ag1 += gguf_dot_q5_1(g0+size_t(r1)*s8, g1+size_t(r1)*n_blk, (const device half2*)g2+size_t(r1)*n_blk, xl, xh, xs, blk, sub);
                    au1 += gguf_dot_q5_1(u0+size_t(r1)*s8, u1+size_t(r1)*n_blk, (const device half2*)u2+size_t(r1)*n_blk, xl, xh, xs, blk, sub);
                }
            }
        } else if (kFmt == 3u) {
            size_t s8 = size_t(p.K >> 3);
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    uint il = blk * 8u + sub;
                    float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                    float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    ag0 += gguf_dot_q4_0(g0+size_t(r0)*s8, (const device half*)g1+size_t(r0)*n_blk, xl, xh, xs, blk, sub);
                    au0 += gguf_dot_q4_0(u0+size_t(r0)*s8, (const device half*)u1+size_t(r0)*n_blk, xl, xh, xs, blk, sub);
                    ag1 += gguf_dot_q4_0(g0+size_t(r1)*s8, (const device half*)g1+size_t(r1)*n_blk, xl, xh, xs, blk, sub);
                    au1 += gguf_dot_q4_0(u0+size_t(r1)*s8, (const device half*)u1+size_t(r1)*n_blk, xl, xh, xs, blk, sub);
                }
            }
        } else {
            size_t s8 = size_t(p.K >> 3);
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    uint il = blk * 8u + sub;
                    float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                    float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    ag0 += gguf_dot_q4_1(g0+size_t(r0)*s8, (const device half2*)g1+size_t(r0)*n_blk, xl, xh, xs, blk, sub);
                    au0 += gguf_dot_q4_1(u0+size_t(r0)*s8, (const device half2*)u1+size_t(r0)*n_blk, xl, xh, xs, blk, sub);
                    ag1 += gguf_dot_q4_1(g0+size_t(r1)*s8, (const device half2*)g1+size_t(r1)*n_blk, xl, xh, xs, blk, sub);
                    au1 += gguf_dot_q4_1(u0+size_t(r1)*s8, (const device half2*)u1+size_t(r1)*n_blk, xl, xh, xs, blk, sub);
                }
            }
        }

        float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            y[r0] = half((act_mode == 1u) ? gguf_geglu(gv0, uv0) : gguf_swiglu(gv0, uv0));
            if (out_row + 1u < p.N) y[out_row + 1u] = half((act_mode == 1u) ? gguf_geglu(gv1, uv1) : gguf_swiglu(gv1, uv1));
        }
    }
}

// ============================================================================
// 7. Fused Gate + Up + (SwiGLU | GeGLU) + On-The-Fly Norm Prologue for 256-elem GGUF (N_SG=2, 16B TG mem!)
// ============================================================================
kernel void llmoo_fd_gateup_256(
    const device half*     x         [[buffer(0)]],
    const device uint32_t* g0        [[buffer(1)]],
    const device uint32_t* g1        [[buffer(2)]],
    const device uint32_t* u0        [[buffer(3)]],
    const device uint32_t* u1        [[buffer(4)]],
    const device half*     x_res_in  [[buffer(5)]],
    const device half*     w_post    [[buffer(6)]],
    const device half*     w_pre     [[buffer(7)]],
    const device float4*   part_sq   [[buffer(8)]],
    device half*           x_res_out [[buffer(9)]],
    device half*           y         [[buffer(10)]],
    constant FdGemvParams& p         [[buffer(11)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint act_mode      = kAux & 1u;
    const uint prologue_mode = kAux >> 1;

    threadgroup float4 tg_red4[4];
    float inv_post = 1.0f;
    float inv_pre  = 1.0f;

    const device half4* xv4    = (const device half4*)x;
    const device half4* xr_in4 = (const device half4*)x_res_in;
    const device half4* wpo4   = (const device half4*)w_post;
    const device half4* wpr4   = (const device half4*)w_pre;

    if (prologue_mode == 1u) {
        uint lid = sg * 32u + lane;
        float acc = 0.0f;
        for (uint i = lid; i < p.n_sq; i += 128u) acc += part_sq[i].x;
        acc = simd_sum(acc);
        if (lane == 0u) tg_red4[sg].x = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tg_red4[0].x + tg_red4[1].x) + (tg_red4[2].x + tg_red4[3].x);
        inv_pre = metal::precise::rsqrt(tot / float(p.K) + p.eps);
    } else if (prologue_mode == 2u) {
        uint lid = sg * 32u + lane;
        float4 acc4 = float4(0.0f);
        for (uint i = lid; i < p.n_sq; i += 128u) acc4 += part_sq[i];
        acc4 = float4(simd_sum(acc4.x), simd_sum(acc4.y), simd_sum(acc4.z), simd_sum(acc4.w));
        if (lane == 0u) tg_red4[sg] = acc4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 tot4 = (tg_red4[0] + tg_red4[1]) + (tg_red4[2] + tg_red4[3]);
        inv_post = metal::precise::rsqrt(tot4.x / float(p.K) + p.eps);
        float tot_pre = metal::max(tot4.y + 2.0f * inv_post * tot4.z + (inv_post * inv_post) * tot4.w, 0.0f);
        inv_pre  = metal::precise::rsqrt(tot_pre / float(p.K) + p.eps);
        if (tg_id == 0u) {
            uint k4 = p.K >> 2;
            device half4* xr_o4 = (device half4*)x_res_out;
            for (uint c4 = lid; c4 < k4; c4 += 128u) {
                half4 post4 = half4(float4(xv4[c4]) * inv_post * float4(wpo4[c4]));
                xr_o4[c4] = half4(float4(xr_in4[c4]) + float4(post4));
            }
        }
    }

    uint out_row = (tg_id * 4u + sg) * 2u;
    if (out_row >= p.N) return;

    uint n_sb   = p.K >> 8;
    uint sb_u32 = (kFmt == 5u) ? 36u : ((kFmt == 6u) ? 44u : ((kFmt == 7u) ? 52u : 34u));
    uint x_lo_v4, x_hi_v4;
    if (kFmt == 5u || kFmt == 6u) {
        uint g = lane >> 3, sub = lane & 7u;
        x_lo_v4 = (2u * g) * 8u + sub; x_hi_v4 = x_lo_v4 + 8u;
    } else if (kFmt == 7u) {
        uint blk = lane >> 4, qpair = (lane >> 3) & 1u, sub = lane & 7u;
        x_lo_v4 = blk * 32u + qpair * 8u + sub; x_hi_v4 = x_lo_v4 + 16u;
    } else {
        uint ib = lane >> 2, sub = lane & 3u;
        x_lo_v4 = ib * 8u + sub; x_hi_v4 = x_lo_v4 + 4u;
    }
    {
        uint r0 = out_row;
        uint r1 = metal::min(out_row + 1u, p.N - 1u);
        const device uint32_t* gw0 = g0 + size_t(r0) * n_sb * sb_u32;
        const device uint32_t* gw1 = g0 + size_t(r1) * n_sb * sb_u32;
        const device uint32_t* uw0 = u0 + size_t(r0) * n_sb * sb_u32;
        const device uint32_t* uw1 = u0 + size_t(r1) * n_sb * sb_u32;
        const device half*     gd0 = (const device half*)g1 + size_t(r0) * n_sb;
        const device half*     gd1 = (const device half*)g1 + size_t(r1) * n_sb;
        const device half*     ud0 = (const device half*)u1 + size_t(r0) * n_sb;
        const device half*     ud1 = (const device half*)u1 + size_t(r1) * n_sb;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (uint sbi = 0u; sbi < n_sb; ++sbi) {
            uint il = sbi * 64u + x_lo_v4;
            uint ih = sbi * 64u + x_hi_v4;
            float4 xl = fd_load_h4(prologue_mode, il, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            float4 xh = fd_load_h4(prologue_mode, ih, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            float xl_s = xl.x + xl.y + xl.z + xl.w;
            float xh_s = xh.x + xh.y + xh.z + xh.w;
            if (kFmt == 5u) {
                ag0 += gguf_dot_q4_k(gw0 + sbi*36u, xl, xh, xl_s, xh_s, lane);
                au0 += gguf_dot_q4_k(uw0 + sbi*36u, xl, xh, xl_s, xh_s, lane);
                ag1 += gguf_dot_q4_k(gw1 + sbi*36u, xl, xh, xl_s, xh_s, lane);
                au1 += gguf_dot_q4_k(uw1 + sbi*36u, xl, xh, xl_s, xh_s, lane);
            } else if (kFmt == 6u) {
                ag0 += gguf_dot_q5_k(gw0 + sbi*44u, xl, xh, xl_s, xh_s, lane);
                au0 += gguf_dot_q5_k(uw0 + sbi*44u, xl, xh, xl_s, xh_s, lane);
                ag1 += gguf_dot_q5_k(gw1 + sbi*44u, xl, xh, xl_s, xh_s, lane);
                au1 += gguf_dot_q5_k(uw1 + sbi*44u, xl, xh, xl_s, xh_s, lane);
            } else if (kFmt == 7u) {
                ag0 += gguf_dot_q6_k(gw0 + sbi*52u, gd0[sbi], xl, xh, xl_s, xh_s, lane);
                au0 += gguf_dot_q6_k(uw0 + sbi*52u, ud0[sbi], xl, xh, xl_s, xh_s, lane);
                ag1 += gguf_dot_q6_k(gw1 + sbi*52u, gd1[sbi], xl, xh, xl_s, xh_s, lane);
                au1 += gguf_dot_q6_k(uw1 + sbi*52u, ud1[sbi], xl, xh, xl_s, xh_s, lane);
            } else {
                ag0 += gguf_dot_iq4_xs(gw0 + sbi*34u, xl, xh, lane);
                au0 += gguf_dot_iq4_xs(uw0 + sbi*34u, xl, xh, lane);
                ag1 += gguf_dot_iq4_xs(gw1 + sbi*34u, xl, xh, lane);
                au1 += gguf_dot_iq4_xs(uw1 + sbi*34u, xl, xh, lane);
            }
        }
        float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            y[r0] = half((act_mode == 1u) ? gguf_geglu(gv0, uv0) : gguf_swiglu(gv0, uv0));
            if (out_row + 1u < p.N) {
                y[out_row + 1u] = half((act_mode == 1u) ? gguf_geglu(gv1, uv1) : gguf_swiglu(gv1, uv1));
            }
        }
    }
}

// ============================================================================
// 8. High-Occupancy Fused QKV GEMV + On-The-Fly Norm Prologue (N_SG=2, 4 rows/TG, 16B TG mem!)
//    kAux bit 0 = het_q50_q80, bits 1..2 = prologue_mode (0=none, 1=ResRmsNorm, 2=PostNormResPreNorm)
// ============================================================================
kernel void llmoo_fd_qkv_32(
    const device half*     x         [[buffer(0)]],
    const device uint32_t* qk0       [[buffer(1)]],
    const device uint32_t* qk1       [[buffer(2)]],
    const device uint32_t* qk2       [[buffer(3)]],
    const device uint32_t* v0        [[buffer(4)]],
    const device uint32_t* v1        [[buffer(5)]],
    const device half*     bias      [[buffer(6)]],
    const device half*     x_res_in  [[buffer(7)]],
    const device half*     w_post    [[buffer(8)]],
    const device half*     w_pre     [[buffer(9)]],
    const device float4*   part_sq   [[buffer(10)]],
    device half*           x_res_out [[buffer(11)]],
    device half*           q_out     [[buffer(12)]],
    device half*           k_out     [[buffer(13)]],
    device half*           v_out     [[buffer(14)]],
    constant FdGemvParams& p         [[buffer(15)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint het_v         = kAux & 1u;
    const uint prologue_mode = kAux >> 1;

    threadgroup float4 tg_red4[4];
    float inv_post = 1.0f;
    float inv_pre  = 1.0f;

    const device half4* xv4    = (const device half4*)x;
    const device half4* xr_in4 = (const device half4*)x_res_in;
    const device half4* wpo4   = (const device half4*)w_post;
    const device half4* wpr4   = (const device half4*)w_pre;

    if (prologue_mode == 1u) {
        uint lid = sg * 32u + lane;
        float acc = 0.0f;
        for (uint i = lid; i < p.n_sq; i += 128u) acc += part_sq[i].x;
        acc = simd_sum(acc);
        if (lane == 0u) tg_red4[sg].x = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tg_red4[0].x + tg_red4[1].x) + (tg_red4[2].x + tg_red4[3].x);
        inv_pre = metal::precise::rsqrt(tot / float(p.K) + p.eps);
    } else if (prologue_mode == 2u) {
        uint lid = sg * 32u + lane;
        float4 acc4 = float4(0.0f);
        for (uint i = lid; i < p.n_sq; i += 128u) acc4 += part_sq[i];
        acc4 = float4(simd_sum(acc4.x), simd_sum(acc4.y), simd_sum(acc4.z), simd_sum(acc4.w));
        if (lane == 0u) tg_red4[sg] = acc4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 tot4 = (tg_red4[0] + tg_red4[1]) + (tg_red4[2] + tg_red4[3]);
        inv_post = metal::precise::rsqrt(tot4.x / float(p.K) + p.eps);
        float tot_pre = metal::max(tot4.y + 2.0f * inv_post * tot4.z + (inv_post * inv_post) * tot4.w, 0.0f);
        inv_pre  = metal::precise::rsqrt(tot_pre / float(p.K) + p.eps);
        if (tg_id == 0u) {
            uint k4 = p.K >> 2;
            device half4* xr_o4 = (device half4*)x_res_out;
            for (uint c4 = lid; c4 < k4; c4 += 128u) {
                half4 post4 = half4(float4(xv4[c4]) * inv_post * float4(wpo4[c4]));
                xr_o4[c4] = half4(float4(xr_in4[c4]) + float4(post4));
            }
        }
    }

    uint out_row = (tg_id * 4u + sg) * 2u;
    uint n_qk    = p.n_q + p.n_k;
    uint n_tot   = n_qk + p.n_v;
    if (out_row >= n_tot) return;

    uint n_blk       = p.K >> 5;
    uint aligned_blk = n_blk & ~7u;
    uint blk_in      = lane >> 2;
    uint sub         = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;

    const bool use_het_v = (het_v != 0u && out_row >= n_qk);
    if (use_het_v || (het_v == 0u && kFmt == 0u)) {
        uint vr0 = use_het_v ? (out_row - n_qk) : out_row;
        uint vr1 = use_het_v ? metal::min(vr0 + 1u, p.n_v - 1u) : metal::min(vr0 + 1u, n_tot - 1u);
        const device char4* q0 = (use_het_v ? (const device char4*)v0 : (const device char4*)qk0) + size_t(vr0) * (p.K >> 2);
        const device char4* q1 = (use_het_v ? (const device char4*)v0 : (const device char4*)qk0) + size_t(vr1) * (p.K >> 2);
        const device half*  d0 = (use_het_v ? (const device half*)v1  : (const device half*)qk1)  + size_t(vr0) * n_blk;
        const device half*  d1 = (use_het_v ? (const device half*)v1  : (const device half*)qk1)  + size_t(vr1) * n_blk;
        for (uint b0 = 0u; b0 < aligned_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            uint xi  = blk * 8u + sub * 2u;
            float4 x0 = fd_load_h4(prologue_mode, xi,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            float4 x1 = fd_load_h4(prologue_mode, xi + 1u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
            a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
        }
        if (aligned_blk + blk_in < n_blk) {
            uint blk = aligned_blk + blk_in;
            uint xi  = blk * 8u + sub * 2u;
            float4 x0 = fd_load_h4(prologue_mode, xi,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            float4 x1 = fd_load_h4(prologue_mode, xi + 1u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
            a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
        }
    } else if (kFmt == 1u) {
        uint max_r = (het_v != 0u) ? (n_qk - 1u) : (n_tot - 1u);
        uint r0 = out_row;
        uint r1 = metal::min(out_row + 1u, max_r);
        size_t rw = size_t(p.K >> 6) * 11u;
        const device uint32_t* w0 = qk0 + size_t(r0) * rw;
        const device uint32_t* w1 = qk0 + size_t(r1) * rw;
        for (uint b0 = 0u; b0 < aligned_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            uint il  = blk * 8u + sub;
            float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
            a0 += gguf_dot_q5_0(w0, xl, xh, xs, blk, sub);
            a1 += gguf_dot_q5_0(w1, xl, xh, xs, blk, sub);
        }
        if (aligned_blk + blk_in < n_blk) {
            uint blk = aligned_blk + blk_in;
            uint il  = blk * 8u + sub;
            float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
            float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
            a0 += gguf_dot_q5_0(w0, xl, xh, xs, blk, sub);
            a1 += gguf_dot_q5_0(w1, xl, xh, xs, blk, sub);
        }
    } else if (kFmt == 2u) {
        uint r0 = out_row, r1 = metal::min(out_row + 1u, n_tot - 1u);
        const device uint32_t* q0 = qk0 + size_t(r0) * (p.K >> 3);
        const device uint32_t* q1 = qk0 + size_t(r1) * (p.K >> 3);
        const device uint32_t* h0 = qk1 + size_t(r0) * n_blk;
        const device uint32_t* h1 = qk1 + size_t(r1) * n_blk;
        const device half2*    m0 = (const device half2*)qk2 + size_t(r0) * n_blk;
        const device half2*    m1 = (const device half2*)qk2 + size_t(r1) * n_blk;
        for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            if (blk < n_blk) {
                uint il = blk * 8u + sub;
                float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q5_1(q0, h0, m0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q5_1(q1, h1, m1, xl, xh, xs, blk, sub);
            }
        }
    } else if (kFmt == 3u) {
        uint r0 = out_row, r1 = metal::min(out_row + 1u, n_tot - 1u);
        const device uint32_t* q0 = qk0 + size_t(r0) * (p.K >> 3);
        const device uint32_t* q1 = qk0 + size_t(r1) * (p.K >> 3);
        const device half*     d0 = (const device half*)qk1 + size_t(r0) * n_blk;
        const device half*     d1 = (const device half*)qk1 + size_t(r1) * n_blk;
        for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            if (blk < n_blk) {
                uint il = blk * 8u + sub;
                float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q4_0(q0, d0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q4_0(q1, d1, xl, xh, xs, blk, sub);
            }
        }
    } else {
        uint r0 = out_row, r1 = metal::min(out_row + 1u, n_tot - 1u);
        const device uint32_t* q0 = qk0 + size_t(r0) * (p.K >> 3);
        const device uint32_t* q1 = qk0 + size_t(r1) * (p.K >> 3);
        const device half2*    m0 = (const device half2*)qk1 + size_t(r0) * n_blk;
        const device half2*    m1 = (const device half2*)qk1 + size_t(r1) * n_blk;
        for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
            uint blk = b0 + blk_in;
            if (blk < n_blk) {
                uint il = blk * 8u + sub;
                float4 xl = fd_load_h4(prologue_mode, il,      xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float4 xh = fd_load_h4(prologue_mode, il + 4u, xv4, xr_in4, wpo4, wpr4, inv_post, inv_pre);
                float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                a0 += gguf_dot_q4_1(q0, m0, xl, xh, xs, blk, sub);
                a1 += gguf_dot_q4_1(q1, m1, xl, xh, xs, blk, sub);
            }
        }
    }

    float t0 = simd_sum(a0), t1 = simd_sum(a1);
    if (lane == 0u) {
        half ov0 = half((p.has_bias != 0u) ? (t0 + float(bias[out_row])) : t0);
        if (out_row < p.n_q)      q_out[out_row] = ov0;
        else if (out_row < n_qk)  k_out[out_row - p.n_q] = ov0;
        else                      v_out[out_row - n_qk]  = ov0;
        uint r1 = out_row + 1u;
        if (r1 < n_tot) {
            half ov1 = half((p.has_bias != 0u) ? (t1 + float(bias[r1])) : t1);
            if (r1 < p.n_q)      q_out[r1] = ov1;
            else if (r1 < n_qk)  k_out[r1 - p.n_q] = ov1;
            else                 v_out[r1 - n_qk]  = ov1;
        }
    }
}

// ============================================================================
// 9. MEGA-KERNEL: Fused Q-RMSNorm + K-RMSNorm + RoPE + In-Place KV Write + Flash-GQA
//    Replaces 8 separate ops & eliminates 100% of KV buffer copies (512KB x 26)!
// ============================================================================
template <uint HD>
[[kernel]] void fd_qk_rope_kv_gqa_tmpl(
    const device half*     q_raw    [[buffer(0)]],
    const device half*     k_raw    [[buffer(1)]],
    const device half*     v_raw    [[buffer(2)]],
    const device half*     q_w      [[buffer(3)]],
    const device half*     k_w      [[buffer(4)]],
    const device float*    inv_freq [[buffer(5)]],
    device half*           kv_cache [[buffer(6)]],
    device half*           attn_out [[buffer(7)]],
    constant FdAttnParams& p        [[buffer(8)]],
    uint qh                         [[threadgroup_position_in_grid]],
    uint lid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    constexpr uint E       = HD / 32u;
    constexpr uint N_SG_HD = HD / 32u;

    threadgroup float tg_q[HD];
    threadgroup float tg_k[HD];
    threadgroup float tg_v[HD];
    threadgroup float tg_q_rot[HD];
    threadgroup float tg_k_rot[HD];
    threadgroup float sg_sum_q[8];
    threadgroup float sg_sum_k[8];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8u * HD];

    uint kv_h      = qh / p.gqa_group;
    uint write_pos = (p.is_ring != 0u) ? (p.pos % p.ring_len) : p.pos;
    bool active    = (lid < HD);

    float qv = active ? float(q_raw[qh * HD + lid]) : 0.0f;
    float kv = active ? float(k_raw[kv_h * HD + lid]) : 0.0f;
    float vv = active ? float(v_raw[kv_h * HD + lid]) : 0.0f;

    if (p.has_qk_norm != 0u) {
        float qs = simd_sum(qv * qv);
        float ks = simd_sum(kv * kv);
        if (lane == 0u && sg < N_SG_HD) {
            sg_sum_q[sg] = qs;
            sg_sum_k[sg] = ks;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_q = simd_sum((lane < N_SG_HD) ? sg_sum_q[lane] : 0.0f);
        float tot_k = simd_sum((lane < N_SG_HD) ? sg_sum_k[lane] : 0.0f);
        float inv_q = metal::precise::rsqrt(tot_q / float(HD) + p.eps);
        float inv_k = metal::precise::rsqrt(tot_k / float(HD) + p.eps);
        if (active) {
            qv = float(half(qv * inv_q * float(q_w[lid])));
            kv = float(half(kv * inv_k * float(k_w[lid])));
        }
    }

    if (active) {
        tg_q[lid] = qv;
        tg_k[lid] = kv;
        tg_v[lid] = float(half(vv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        uint rope_dim = p.rope_dim;
        uint half_r   = rope_dim >> 1;
        float q_rot = qv, k_rot = kv;
        if (lid < rope_dim) {
            if (p.interleaved != 0u) {
                uint pair = lid >> 1;
                float theta = float(p.pos) * inv_freq[pair];
                float cs = metal::cos(theta);
                float sn = metal::sin(theta);
                float qa = tg_q[pair * 2u], qb = tg_q[pair * 2u + 1u];
                float ka = tg_k[pair * 2u], kb = tg_k[pair * 2u + 1u];
                q_rot = ((lid & 1u) == 0u) ? (qa * cs - qb * sn) : (qa * sn + qb * cs);
                k_rot = ((lid & 1u) == 0u) ? (ka * cs - kb * sn) : (ka * sn + kb * cs);
            } else {
                uint pair = (lid < half_r) ? lid : (lid - half_r);
                float theta = float(p.pos) * inv_freq[pair];
                float cs = metal::cos(theta);
                float sn = metal::sin(theta);
                float qa = tg_q[pair], qb = tg_q[pair + half_r];
                float ka = tg_k[pair], kb = tg_k[pair + half_r];
                q_rot = (lid < half_r) ? (qa * cs - qb * sn) : (qb * cs + qa * sn);
                k_rot = (lid < half_r) ? (ka * cs - kb * sn) : (kb * cs + ka * sn);
            }
        }
        half q_h = half(q_rot);
        half k_h = half(k_rot);
        half v_h = half(vv);
        tg_q_rot[lid] = float(q_h) * (p.attn_scale * 1.4426950408889634f);
        tg_k_rot[lid] = float(k_h);
        // Race-free direct in-place KV cache write by the first query head of each KV group!
        if (qh == kv_h * p.gqa_group) {
            size_t k_off = (size_t(kv_h) * p.kv_cap + write_pos) * HD + lid;
            size_t v_off = (size_t(p.n_kv + kv_h) * p.kv_cap + write_pos) * HD + lid;
            kv_cache[k_off] = k_h;
            kv_cache[v_off] = v_h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Online Flash-GQA across all 8 simdgroups (256 threads, hardware exp2 + float4 FMA!)
    uint kv_len = (p.is_ring != 0u) ? metal::min(p.pos + 1u, p.ring_len) : (p.pos + 1u);
    const device half* k_base = kv_cache + size_t(kv_h) * p.kv_cap * HD;
    const device half* v_base = kv_cache + size_t(p.n_kv + kv_h) * p.kv_cap * HD;

    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    if (E == 8u) {
        const threadgroup float4* qr4 = (const threadgroup float4*)tg_q_rot;
        const threadgroup float4* kr4 = (const threadgroup float4*)tg_k_rot;
        const threadgroup float4* vr4 = (const threadgroup float4*)tg_v;
        float4 q0 = qr4[lane * 2u], q1 = qr4[lane * 2u + 1u];
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint t = sg; t < kv_len; t += 8u) {
            float4 k0, k1, v0, v1;
            if (t == write_pos) {
                k0 = kr4[lane * 2u]; k1 = kr4[lane * 2u + 1u];
                v0 = vr4[lane * 2u]; v1 = vr4[lane * 2u + 1u];
            } else {
                const device half4* kr = (const device half4*)(k_base + size_t(t) * HD + lane * 8u);
                const device half4* vr = (const device half4*)(v_base + size_t(t) * HD + lane * 8u);
                k0 = float4(kr[0]); k1 = float4(kr[1]);
                v0 = float4(vr[0]); v1 = float4(vr[1]);
            }
            float dot   = simd_sum(metal::dot(q0, k0) + metal::dot(q1, k1));
            float m_new = metal::max(m_sg, dot);
            float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp2(m_sg - m_new);
            float w     = metal::exp2(dot - m_new);
            l_sg = l_sg * alpha + w;
            m_sg = m_new;
            o0 = metal::fma(float4(w), v0, o0 * alpha);
            o1 = metal::fma(float4(w), v1, o1 * alpha);
        }
        threadgroup float4* to4 = (threadgroup float4*)(tg_o + sg * HD);
        to4[lane * 2u]      = o0;
        to4[lane * 2u + 1u] = o1;
    } else if (E == 4u) {
        const threadgroup float4* qr4 = (const threadgroup float4*)tg_q_rot;
        const threadgroup float4* kr4 = (const threadgroup float4*)tg_k_rot;
        const threadgroup float4* vr4 = (const threadgroup float4*)tg_v;
        float4 q0 = qr4[lane];
        float4 o0 = float4(0.0f);
        for (uint t = sg; t < kv_len; t += 8u) {
            float4 k0, v0;
            if (t == write_pos) {
                k0 = kr4[lane]; v0 = vr4[lane];
            } else {
                k0 = float4(((const device half4*)(k_base + size_t(t) * HD + lane * 4u))[0]);
                v0 = float4(((const device half4*)(v_base + size_t(t) * HD + lane * 4u))[0]);
            }
            float dot   = simd_sum(metal::dot(q0, k0));
            float m_new = metal::max(m_sg, dot);
            float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp2(m_sg - m_new);
            float w     = metal::exp2(dot - m_new);
            l_sg = l_sg * alpha + w;
            m_sg = m_new;
            o0 = metal::fma(float4(w), v0, o0 * alpha);
        }
        ((threadgroup float4*)(tg_o + sg * HD))[lane] = o0;
    } else {
        float2 q0 = float2(tg_q_rot[lane * 2u], tg_q_rot[lane * 2u + 1u]);
        float2 o0 = float2(0.0f);
        for (uint t = sg; t < kv_len; t += 8u) {
            float2 k0, v0;
            if (t == write_pos) {
                k0 = float2(tg_k_rot[lane * 2u], tg_k_rot[lane * 2u + 1u]);
                v0 = float2(tg_v[lane * 2u],     tg_v[lane * 2u + 1u]);
            } else {
                k0 = float2(((const device half2*)(k_base + size_t(t) * HD + lane * 2u))[0]);
                v0 = float2(((const device half2*)(v_base + size_t(t) * HD + lane * 2u))[0]);
            }
            float dot   = simd_sum(metal::dot(q0, k0));
            float m_new = metal::max(m_sg, dot);
            float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp2(m_sg - m_new);
            float w     = metal::exp2(dot - m_new);
            l_sg = l_sg * alpha + w;
            m_sg = m_new;
            o0 = metal::fma(float2(w), v0, o0 * alpha);
        }
        tg_o[sg * HD + lane * 2u]      = o0.x;
        tg_o[sg * HD + lane * 2u + 1u] = o0.y;
    }

    if (lane == 0u) {
        tg_m[sg] = m_sg;
        tg_l[sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        float m_glob = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) m_glob = metal::max(m_glob, tg_m[s]);
        float l_glob = 0.0f;
        float acc    = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_l[s] > 0.0f) {
                float sc = metal::exp2(tg_m[s] - m_glob);
                l_glob += tg_l[s] * sc;
                acc    += tg_o[s * HD + lid] * sc;
            }
        }
        attn_out[qh * HD + lid] = half(acc / l_glob);
    }
}

template [[host_name("llmoo_fd_qk_rope_kv_gqa_hd64")]]  [[kernel]] decltype(fd_qk_rope_kv_gqa_tmpl<64u>)  fd_qk_rope_kv_gqa_tmpl<64u>;
template [[host_name("llmoo_fd_qk_rope_kv_gqa_hd128")]] [[kernel]] decltype(fd_qk_rope_kv_gqa_tmpl<128u>) fd_qk_rope_kv_gqa_tmpl<128u>;
template [[host_name("llmoo_fd_qk_rope_kv_gqa_hd256")]] [[kernel]] decltype(fd_qk_rope_kv_gqa_tmpl<256u>) fd_qk_rope_kv_gqa_tmpl<256u>;

// ============================================================================
// 10. Fused Norms: Sandwich Norm, Residual+RMSNorm, Standalone RMSNorm, Softcap
// ============================================================================
kernel void llmoo_fd_postnorm_res_prenorm(
    const device half*     x      [[buffer(0)]],
    const device half*     branch [[buffer(1)]],
    const device half*     w_post [[buffer(2)]],
    const device half*     w_pre  [[buffer(3)]],
    device half*           x_out  [[buffer(4)]],
    device half*           h_out  [[buffer(5)]],
    constant FdNormParams& p      [[buffer(6)]],
    uint lid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sum_post[8];
    threadgroup float sg_sum_pre[8];
    uint D = p.D;

    float acc_post = 0.0f;
    for (uint c = lid; c < D; c += 256u) {
        float bv = float(branch[c]);
        acc_post += bv * bv;
    }
    acc_post = simd_sum(acc_post);
    if (lane == 0u) sg_sum_post[sg] = acc_post;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_post = simd_sum((lane < 8u) ? sg_sum_post[lane] : 0.0f);
    float inv_post = metal::precise::rsqrt(tot_post / float(D) + p.eps);

    float acc_pre = 0.0f;
    for (uint c = lid; c < D; c += 256u) {
        float post_v = float(half(float(branch[c]) * inv_post * float(w_post[c])));
        half x_new   = half(float(x[c]) + post_v);
        x_out[c]     = x_new;
        float xf     = float(x_new);
        acc_pre     += xf * xf;
    }
    acc_pre = simd_sum(acc_pre);
    if (lane == 0u) sg_sum_pre[sg] = acc_pre;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_pre = simd_sum((lane < 8u) ? sg_sum_pre[lane] : 0.0f);
    float inv_pre = metal::precise::rsqrt(tot_pre / float(D) + p.eps);

    for (uint c = lid; c < D; c += 256u) {
        h_out[c] = half(float(x_out[c]) * inv_pre * float(w_pre[c]));
    }
}

kernel void llmoo_fd_res_rmsnorm(
    const device half*     x      [[buffer(0)]],
    const device half*     branch [[buffer(1)]],
    const device half*     w_pre  [[buffer(2)]],
    device half*           x_out  [[buffer(3)]],
    device half*           h_out  [[buffer(4)]],
    constant FdNormParams& p      [[buffer(5)]],
    uint lid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    uint D = p.D;
    float acc = 0.0f;
    for (uint c = lid; c < D; c += 256u) {
        half x_new = half(float(x[c]) + float(branch[c]));
        x_out[c]   = x_new;
        float xf   = float(x_new);
        acc       += xf * xf;
    }
    acc = simd_sum(acc);
    if (lane == 0u) sg_sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
    float inv = metal::precise::rsqrt(tot / float(D) + p.eps);
    for (uint c = lid; c < D; c += 256u) {
        h_out[c] = half(float(x_out[c]) * inv * float(w_pre[c]));
    }
}

kernel void llmoo_fd_rmsnorm(
    const device half*     x     [[buffer(0)]],
    const device half*     w_pre [[buffer(1)]],
    device half*           h_out [[buffer(2)]],
    constant FdNormParams& p     [[buffer(3)]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    uint D = p.D;
    float acc = 0.0f;
    for (uint c = lid; c < D; c += 256u) {
        float xf = float(x[c]);
        acc += xf * xf;
    }
    acc = simd_sum(acc);
    if (lane == 0u) sg_sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
    float inv = metal::precise::rsqrt(tot / float(D) + p.eps);
    for (uint c = lid; c < D; c += 256u) {
        h_out[c] = half(float(x[c]) * inv * float(w_pre[c]));
    }
}

kernel void llmoo_fd_logit_softcap(
    device half*           logits [[buffer(0)]],
    constant FdNormParams& p      [[buffer(1)]],
    uint gid                      [[thread_position_in_grid]])
{
    if (gid < p.D) {
        float v = float(logits[gid]);
        logits[gid] = half(p.softcap * metal::tanh(v / p.softcap));
    }
}

// ============================================================================
// 11. Tuned LMHead + Partial Argmax (compile-time kFmt/kAux, N_SG=2, NR0=4 -> 576+ GB/s!)
// ============================================================================
kernel void llmoo_fd_lmhead_argmax_32(
    const device half*     x        [[buffer(0)]],
    const device uint32_t* buf0     [[buffer(1)]],
    const device uint32_t* buf1     [[buffer(2)]],
    const device uint32_t* buf2     [[buffer(3)]],
    const device half*     bias     [[buffer(4)]],
    device float*          part_val [[buffer(5)]],
    device uint*           part_idx [[buffer(6)]],
    constant FdGemvParams& p        [[buffer(7)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_val[2];
    threadgroup uint  tg_idx[2];

    uint n_blk       = p.K >> 5;
    uint aligned_blk = n_blk & ~7u;
    uint blk_in      = lane >> 2;
    uint sub         = lane & 3u;
    const device half4* xv4 = (const device half4*)x;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    uint chunk_start = tg_id * p.rows_per_tg + sg * 4u;
    uint chunk_end   = metal::min((tg_id + 1u) * p.rows_per_tg, p.N);

    for (uint out_row = chunk_start; out_row < chunk_end; out_row += 8u) {
        uint r0 = out_row;
        uint r1 = metal::min(out_row + 1u, p.N - 1u);
        uint r2 = metal::min(out_row + 2u, p.N - 1u);
        uint r3 = metal::min(out_row + 3u, p.N - 1u);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        if (kFmt == 0u) {
            const device char4* q0 = (const device char4*)buf0 + size_t(r0) * (p.K >> 2);
            const device char4* q1 = (const device char4*)buf0 + size_t(r1) * (p.K >> 2);
            const device char4* q2 = (const device char4*)buf0 + size_t(r2) * (p.K >> 2);
            const device char4* q3 = (const device char4*)buf0 + size_t(r3) * (p.K >> 2);
            const device half*  d0 = (const device half*)buf1  + size_t(r0) * n_blk;
            const device half*  d1 = (const device half*)buf1  + size_t(r1) * n_blk;
            const device half*  d2 = (const device half*)buf1  + size_t(r2) * n_blk;
            const device half*  d3 = (const device half*)buf1  + size_t(r3) * n_blk;
            for (uint b0 = 0u; b0 < aligned_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                uint xi  = blk * 8u + sub * 2u;
                float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                a2 += gguf_dot_q8_0(q2, d2, x0, x1, blk, sub);
                a3 += gguf_dot_q8_0(q3, d3, x0, x1, blk, sub);
            }
            if (aligned_blk + blk_in < n_blk) {
                uint blk = aligned_blk + blk_in;
                uint xi  = blk * 8u + sub * 2u;
                float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                a2 += gguf_dot_q8_0(q2, d2, x0, x1, blk, sub);
                a3 += gguf_dot_q8_0(q3, d3, x0, x1, blk, sub);
            }
        } else if (kFmt == 1u) {
            size_t rw = size_t(p.K >> 6) * 11u;
            const device uint32_t* w0 = buf0 + size_t(r0) * rw;
            const device uint32_t* w1 = buf0 + size_t(r1) * rw;
            const device uint32_t* w2 = buf0 + size_t(r2) * rw;
            const device uint32_t* w3 = buf0 + size_t(r3) * rw;
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q5_0(w0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q5_0(w1, xl, xh, xs, blk, sub);
                    a2 += gguf_dot_q5_0(w2, xl, xh, xs, blk, sub);
                    a3 += gguf_dot_q5_0(w3, xl, xh, xs, blk, sub);
                }
            }
        } else if (kFmt == 2u) {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
            const device uint32_t* q2 = buf0 + size_t(r2) * (p.K >> 3);
            const device uint32_t* q3 = buf0 + size_t(r3) * (p.K >> 3);
            const device uint32_t* h0 = buf1 + size_t(r0) * n_blk;
            const device uint32_t* h1 = buf1 + size_t(r1) * n_blk;
            const device uint32_t* h2 = buf1 + size_t(r2) * n_blk;
            const device uint32_t* h3 = buf1 + size_t(r3) * n_blk;
            const device half2*    m0 = (const device half2*)buf2 + size_t(r0) * n_blk;
            const device half2*    m1 = (const device half2*)buf2 + size_t(r1) * n_blk;
            const device half2*    m2 = (const device half2*)buf2 + size_t(r2) * n_blk;
            const device half2*    m3 = (const device half2*)buf2 + size_t(r3) * n_blk;
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q5_1(q0, h0, m0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q5_1(q1, h1, m1, xl, xh, xs, blk, sub);
                    a2 += gguf_dot_q5_1(q2, h2, m2, xl, xh, xs, blk, sub);
                    a3 += gguf_dot_q5_1(q3, h3, m3, xl, xh, xs, blk, sub);
                }
            }
        } else if (kFmt == 3u) {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
            const device uint32_t* q2 = buf0 + size_t(r2) * (p.K >> 3);
            const device uint32_t* q3 = buf0 + size_t(r3) * (p.K >> 3);
            const device half*     d0 = (const device half*)buf1 + size_t(r0) * n_blk;
            const device half*     d1 = (const device half*)buf1 + size_t(r1) * n_blk;
            const device half*     d2 = (const device half*)buf1 + size_t(r2) * n_blk;
            const device half*     d3 = (const device half*)buf1 + size_t(r3) * n_blk;
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q4_0(q0, d0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q4_0(q1, d1, xl, xh, xs, blk, sub);
                    a2 += gguf_dot_q4_0(q2, d2, xl, xh, xs, blk, sub);
                    a3 += gguf_dot_q4_0(q3, d3, xl, xh, xs, blk, sub);
                }
            }
        } else {
            const device uint32_t* q0 = buf0 + size_t(r0) * (p.K >> 3);
            const device uint32_t* q1 = buf0 + size_t(r1) * (p.K >> 3);
            const device uint32_t* q2 = buf0 + size_t(r2) * (p.K >> 3);
            const device uint32_t* q3 = buf0 + size_t(r3) * (p.K >> 3);
            const device half2*    m0 = (const device half2*)buf1 + size_t(r0) * n_blk;
            const device half2*    m1 = (const device half2*)buf1 + size_t(r1) * n_blk;
            const device half2*    m2 = (const device half2*)buf1 + size_t(r2) * n_blk;
            const device half2*    m3 = (const device half2*)buf1 + size_t(r3) * n_blk;
            for (uint b0 = 0u; b0 < n_blk; b0 += 8u) {
                uint blk = b0 + blk_in;
                if (blk < n_blk) {
                    float4 xl = float4(xv4[blk * 8u + sub]);
                    float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                    float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                    a0 += gguf_dot_q4_1(q0, m0, xl, xh, xs, blk, sub);
                    a1 += gguf_dot_q4_1(q1, m1, xl, xh, xs, blk, sub);
                    a2 += gguf_dot_q4_1(q2, m2, xl, xh, xs, blk, sub);
                    a3 += gguf_dot_q4_1(q3, m3, xl, xh, xs, blk, sub);
                }
            }
        }
        float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
        if (lane == 0u) {
            float v0 = float(half((kAux != 0u) ? (t0 + float(bias[r0])) : t0));
            if (v0 > best_v || (v0 == best_v && r0 < best_i)) { best_v = v0; best_i = r0; }
            if (out_row + 1u < chunk_end) {
                float v1 = float(half((kAux != 0u) ? (t1 + float(bias[out_row + 1u])) : t1));
                if (v1 > best_v || (v1 == best_v && (out_row + 1u) < best_i)) { best_v = v1; best_i = out_row + 1u; }
            }
            if (out_row + 2u < chunk_end) {
                float v2 = float(half((kAux != 0u) ? (t2 + float(bias[out_row + 2u])) : t2));
                if (v2 > best_v || (v2 == best_v && (out_row + 2u) < best_i)) { best_v = v2; best_i = out_row + 2u; }
            }
            if (out_row + 3u < chunk_end) {
                float v3 = float(half((kAux != 0u) ? (t3 + float(bias[out_row + 3u])) : t3));
                if (v3 > best_v || (v3 == best_v && (out_row + 3u) < best_i)) { best_v = v3; best_i = out_row + 3u; }
            }
        }
    }

    if (lane == 0u) {
        tg_val[sg] = best_v;
        tg_idx[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float v0 = tg_val[0], v1 = tg_val[1];
        uint  i0 = tg_idx[0], i1 = tg_idx[1];
        bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
        part_val[tg_id] = pick1 ? v1 : v0;
        part_idx[tg_id] = pick1 ? i1 : i0;
    }
}

kernel void llmoo_fd_lmhead_argmax_256(
    const device half*     x        [[buffer(0)]],
    const device uint32_t* buf0     [[buffer(1)]],
    const device uint32_t* buf1     [[buffer(2)]],
    const device half*     bias     [[buffer(3)]],
    device float*          part_val [[buffer(4)]],
    device uint*           part_idx [[buffer(5)]],
    constant FdGemvParams& p        [[buffer(6)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_val[2];
    threadgroup uint  tg_idx[2];

    uint n_sb   = p.K >> 8;
    uint sb_u32 = (kFmt == 5u) ? 36u : ((kFmt == 6u) ? 44u : ((kFmt == 7u) ? 52u : 34u));
    uint x_lo_v4, x_hi_v4;
    if (kFmt == 5u || kFmt == 6u) {
        uint g = lane >> 3, sub = lane & 7u;
        x_lo_v4 = (2u * g) * 8u + sub; x_hi_v4 = x_lo_v4 + 8u;
    } else if (kFmt == 7u) {
        uint blk = lane >> 4, qpair = (lane >> 3) & 1u, sub = lane & 7u;
        x_lo_v4 = blk * 32u + qpair * 8u + sub; x_hi_v4 = x_lo_v4 + 16u;
    } else {
        uint ib = lane >> 2, sub = lane & 3u;
        x_lo_v4 = ib * 8u + sub; x_hi_v4 = x_lo_v4 + 4u;
    }
    const device half4* xv4 = (const device half4*)x;
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    uint chunk_start = tg_id * p.rows_per_tg + sg * 4u;
    uint chunk_end   = metal::min((tg_id + 1u) * p.rows_per_tg, p.N);

    for (uint out_row = chunk_start; out_row < chunk_end; out_row += 8u) {
        uint r0 = out_row;
        uint r1 = metal::min(out_row + 1u, p.N - 1u);
        uint r2 = metal::min(out_row + 2u, p.N - 1u);
        uint r3 = metal::min(out_row + 3u, p.N - 1u);
        const device uint32_t* w0 = buf0 + size_t(r0) * n_sb * sb_u32;
        const device uint32_t* w1 = buf0 + size_t(r1) * n_sb * sb_u32;
        const device uint32_t* w2 = buf0 + size_t(r2) * n_sb * sb_u32;
        const device uint32_t* w3 = buf0 + size_t(r3) * n_sb * sb_u32;
        const device half*     d0 = (const device half*)buf1 + size_t(r0) * n_sb;
        const device half*     d1 = (const device half*)buf1 + size_t(r1) * n_sb;
        const device half*     d2 = (const device half*)buf1 + size_t(r2) * n_sb;
        const device half*     d3 = (const device half*)buf1 + size_t(r3) * n_sb;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint sbi = 0u; sbi < n_sb; ++sbi) {
            float4 xl = float4(xv4[sbi * 64u + x_lo_v4]);
            float4 xh = float4(xv4[sbi * 64u + x_hi_v4]);
            float xl_s = xl.x + xl.y + xl.z + xl.w;
            float xh_s = xh.x + xh.y + xh.z + xh.w;
            if (kFmt == 5u) {
                a0 += gguf_dot_q4_k(w0 + sbi*36u, xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q4_k(w1 + sbi*36u, xl, xh, xl_s, xh_s, lane);
                a2 += gguf_dot_q4_k(w2 + sbi*36u, xl, xh, xl_s, xh_s, lane);
                a3 += gguf_dot_q4_k(w3 + sbi*36u, xl, xh, xl_s, xh_s, lane);
            } else if (kFmt == 6u) {
                a0 += gguf_dot_q5_k(w0 + sbi*44u, xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q5_k(w1 + sbi*44u, xl, xh, xl_s, xh_s, lane);
                a2 += gguf_dot_q5_k(w2 + sbi*44u, xl, xh, xl_s, xh_s, lane);
                a3 += gguf_dot_q5_k(w3 + sbi*44u, xl, xh, xl_s, xh_s, lane);
            } else if (kFmt == 7u) {
                a0 += gguf_dot_q6_k(w0 + sbi*52u, d0[sbi], xl, xh, xl_s, xh_s, lane);
                a1 += gguf_dot_q6_k(w1 + sbi*52u, d1[sbi], xl, xh, xl_s, xh_s, lane);
                a2 += gguf_dot_q6_k(w2 + sbi*52u, d2[sbi], xl, xh, xl_s, xh_s, lane);
                a3 += gguf_dot_q6_k(w3 + sbi*52u, d3[sbi], xl, xh, xl_s, xh_s, lane);
            } else {
                a0 += gguf_dot_iq4_xs(w0 + sbi*34u, xl, xh, lane);
                a1 += gguf_dot_iq4_xs(w1 + sbi*34u, xl, xh, lane);
                a2 += gguf_dot_iq4_xs(w2 + sbi*34u, xl, xh, lane);
                a3 += gguf_dot_iq4_xs(w3 + sbi*34u, xl, xh, lane);
            }
        }
        float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
        if (lane == 0u) {
            float v0 = float(half((kAux != 0u) ? (t0 + float(bias[r0])) : t0));
            if (v0 > best_v || (v0 == best_v && r0 < best_i)) { best_v = v0; best_i = r0; }
            if (out_row + 1u < chunk_end) {
                float v1 = float(half((kAux != 0u) ? (t1 + float(bias[out_row + 1u])) : t1));
                if (v1 > best_v || (v1 == best_v && (out_row + 1u) < best_i)) { best_v = v1; best_i = out_row + 1u; }
            }
            if (out_row + 2u < chunk_end) {
                float v2 = float(half((kAux != 0u) ? (t2 + float(bias[out_row + 2u])) : t2));
                if (v2 > best_v || (v2 == best_v && (out_row + 2u) < best_i)) { best_v = v2; best_i = out_row + 2u; }
            }
            if (out_row + 3u < chunk_end) {
                float v3 = float(half((kAux != 0u) ? (t3 + float(bias[out_row + 3u])) : t3));
                if (v3 > best_v || (v3 == best_v && (out_row + 3u) < best_i)) { best_v = v3; best_i = out_row + 3u; }
            }
        }
    }

    if (lane == 0u) {
        tg_val[sg] = best_v;
        tg_idx[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float v0 = tg_val[0], v1 = tg_val[1];
        uint  i0 = tg_idx[0], i1 = tg_idx[1];
        bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
        part_val[tg_id] = pick1 ? v1 : v0;
        part_idx[tg_id] = pick1 ? i1 : i0;
    }
}

kernel void llmoo_fd_argmax_final(
    const device float* part_val [[buffer(0)]],
    const device uint*  part_idx [[buffer(1)]],
    device int*         out_tok  [[buffer(2)]],
    constant uint&      n_part   [[buffer(3)]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = lid; i < n_part; i += 256u) {
        float v = part_val[i];
        uint  idx = part_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    float sm = simd_max(best_v);
    uint  si = simd_min((best_v == sm) ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) { sg_val[sg] = sm; sg_idx[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gv = (lane < 8u) ? sg_val[lane] : -INFINITY;
        uint  gi = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
        float gm = simd_max(gv);
        uint  wi = simd_min((gv == gm) ? gi : 0xFFFFFFFFu);
        if (lane == 0u) out_tok[0] = int(wi);
    }
}

// ============================================================================
// 12. 550+ GB/s Vectorized half4 Direct Metal Dequant (Prefill M > 1 -> Apple M5 NAX mx::matmul!)
//     4 SGs/TG = 128 threads = 4 rows/TG, compile-time kFmt, 100% coalesced reads + half4 writes!
// ============================================================================
kernel void llmoo_gguf_dequant_f16_fast(
    const device uint32_t*  buf0 [[buffer(0)]],
    const device uint32_t*  buf1 [[buffer(1)]],
    const device uint32_t*  buf2 [[buffer(2)]],
    device half*            Y    [[buffer(3)]],
    constant FdDequantParams& p  [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint local_row = tgid.y * 4u + sg;
    if (local_row >= p.N) return;
    uint row    = p.row_off + local_row;
    uint K      = p.K;
    uint n_g8   = K >> 3;
    uint tile_g8 = ((n_g8 + p.k_tiles - 1u) / p.k_tiles + 31u) & ~31u;
    uint t_beg  = tgid.x * tile_g8;
    uint t_end  = metal::min(t_beg + tile_g8, n_g8);
    if (t_beg >= t_end) return;

    device half4* y4 = (device half4*)(Y + size_t(local_row) * K);

    if (kFmt == 0u) {
        uint n_blk = K >> 5;
        const device char4* qs = (const device char4*)buf0 + size_t(row) * (K >> 2);
        const device half*  ds = (const device half*)buf1  + size_t(row) * n_blk;
        for (uint tid_x = t_beg + lane; tid_x < t_end; tid_x += 32u) {
            uint blk = tid_x >> 2;
            uint sub = tid_x & 3u;
            float dv = float(ds[blk]);
            char4 c0 = qs[blk * 8u + sub * 2u];
            char4 c1 = qs[blk * 8u + sub * 2u + 1u];
            uint o4  = blk * 8u + sub * 2u;
            y4[o4]      = half4(float4(c0) * dv);
            y4[o4 + 1u] = half4(float4(c1) * dv);
        }
    } else if (kFmt == 1u) {
        const device uint32_t* w_row = buf0 + size_t(row) * (K >> 6) * 11u;
        for (uint tid_x = t_beg + lane; tid_x < t_end; tid_x += 32u) {
            uint blk = tid_x >> 2;
            uint sub = tid_x & 3u;
            const device uint32_t* bp = w_row + (blk >> 1) * 11u;
            uint hp      = blk & 1u;
            uint32_t q4  = bp[hp * 4u + sub];
            uint32_t qhb = bp[8u + hp];
            half2 dd     = as_type<half2>(bp[10u]);
            float dv     = float(hp == 0u ? dd.x : dd.y);
            float mv     = -16.0f * dv;
            uint hb_lo = qhb >> (sub * 4u);
            uint hb_hi = qhb >> (16u + sub * 4u);
            float4 vlo = float4(
                float(((q4>> 0u)&0xFu)|((hb_lo&1u)<<4)),
                float(((q4>> 8u)&0xFu)|((hb_lo&2u)<<3)),
                float(((q4>>16u)&0xFu)|((hb_lo&4u)<<2)),
                float(((q4>>24u)&0xFu)|((hb_lo&8u)<<1))) * dv + mv;
            float4 vhi = float4(
                float(((q4>> 4u)&0xFu)|((hb_hi&1u)<<4)),
                float(((q4>>12u)&0xFu)|((hb_hi&2u)<<3)),
                float(((q4>>20u)&0xFu)|((hb_hi&4u)<<2)),
                float(((q4>>28u)&0xFu)|((hb_hi&8u)<<1))) * dv + mv;
            uint o4 = blk * 8u + sub;
            y4[o4]      = half4(vlo);
            y4[o4 + 4u] = half4(vhi);
        }
    } else if (kFmt == 2u) {
        uint n_blk = K >> 5;
        const device uint32_t* qs = buf0 + size_t(row) * (K >> 3);
        const device uint32_t* qh = buf1 + size_t(row) * n_blk;
        for (uint tid_x = t_beg + lane; tid_x < t_end; tid_x += 32u) {
            uint blk = tid_x >> 2;
            uint sub = tid_x & 3u;
            uint32_t q4  = qs[blk * 4u + sub];
            uint32_t qhb = qh[blk];
            uint hb_lo = qhb >> (sub * 4u);
            uint hb_hi = qhb >> (16u + sub * 4u);
            half2 dm = ((const device half2*)buf2)[size_t(row) * n_blk + blk];
            float dv = float(dm.x), mv = float(dm.y);
            float4 vlo = float4(
                float(((q4>> 0u)&0xFu)|((hb_lo&1u)<<4)),
                float(((q4>> 8u)&0xFu)|((hb_lo&2u)<<3)),
                float(((q4>>16u)&0xFu)|((hb_lo&4u)<<2)),
                float(((q4>>24u)&0xFu)|((hb_lo&8u)<<1))) * dv + mv;
            float4 vhi = float4(
                float(((q4>> 4u)&0xFu)|((hb_hi&1u)<<4)),
                float(((q4>>12u)&0xFu)|((hb_hi&2u)<<3)),
                float(((q4>>20u)&0xFu)|((hb_hi&4u)<<2)),
                float(((q4>>28u)&0xFu)|((hb_hi&8u)<<1))) * dv + mv;
            uint o4 = blk * 8u + sub;
            y4[o4]      = half4(vlo);
            y4[o4 + 4u] = half4(vhi);
        }
    } else if (kFmt == 3u || kFmt == 4u) {
        uint n_blk = K >> 5;
        const device uint32_t* qs = buf0 + size_t(row) * (K >> 3);
        for (uint tid_x = t_beg + lane; tid_x < t_end; tid_x += 32u) {
            uint blk = tid_x >> 2;
            uint sub = tid_x & 3u;
            uint32_t q4 = qs[blk * 4u + sub];
            float dv, mv;
            if (kFmt == 3u) {
                dv = float(((const device half*)buf1)[size_t(row) * n_blk + blk]);
                mv = -8.0f * dv;
            } else {
                half2 dm = ((const device half2*)buf1)[size_t(row) * n_blk + blk];
                dv = float(dm.x); mv = float(dm.y);
            }
            float4 vlo = float4(float((q4>>0u)&0xFu), float((q4>>8u)&0xFu),
                                float((q4>>16u)&0xFu), float((q4>>24u)&0xFu)) * dv + mv;
            float4 vhi = float4(float((q4>>4u)&0xFu), float((q4>>12u)&0xFu),
                                float((q4>>20u)&0xFu), float((q4>>28u)&0xFu)) * dv + mv;
            uint o4 = blk * 8u + sub;
            y4[o4]      = half4(vlo);
            y4[o4 + 4u] = half4(vhi);
        }
    } else if (kFmt == 5u) {
        uint n_sb = K >> 8;
        const device uint32_t* w0 = buf0 + size_t(row) * n_sb * 36u;
        uint g = lane >> 3, sub = lane & 7u;
        for (uint tid_x = t_beg + lane; tid_x < t_end; tid_x += 32u) {
            uint sbi = tid_x >> 5;
            const device uint32_t* sb = w0 + sbi * 36u;
            half2 dm = as_type<half2>(sb[0]);
            uint sc0, m0, sc1, m1;
            gguf_k4_scale_min(2u * g,      sb[1], sb[2], sb[3], sc0, m0);
            gguf_k4_scale_min(2u * g + 1u, sb[1], sb[2], sb[3], sc1, m1);
            float d0 = float(dm.x) * float(sc0), mn0 = float(dm.y) * float(m0);
            float d1 = float(dm.x) * float(sc1), mn1 = float(dm.y) * float(m1);
            uint32_t q4 = sb[4u + lane];
            float4 vlo = float4(float((q4>>0u)&0xFu), float((q4>>8u)&0xFu),
                                float((q4>>16u)&0xFu), float((q4>>24u)&0xFu)) * d0 - mn0;
            float4 vhi = float4(float((q4>>4u)&0xFu), float((q4>>12u)&0xFu),
                                float((q4>>20u)&0xFu), float((q4>>28u)&0xFu)) * d1 - mn1;
            uint o4 = sbi * 64u + (2u * g) * 8u + sub;
            y4[o4]      = half4(vlo);
            y4[o4 + 8u] = half4(vhi);
        }
    } else if (kFmt == 6u) {
        uint n_sb = K >> 8;
        const device uint32_t* w0 = buf0 + size_t(row) * n_sb * 44u;
        uint g = lane >> 3, sub = lane & 7u;
        uint sh0 = 2u * g, sh1 = sh0 + 1u;
        for (uint tid_x = t_beg + lane; tid_x < t_end; tid_x += 32u) {
            uint sbi = tid_x >> 5;
            const device uint32_t* sb = w0 + sbi * 44u;
            half2 dm = as_type<half2>(sb[0]);
            uint sc0, m0, sc1, m1;
            gguf_k4_scale_min(sh0, sb[1], sb[2], sb[3], sc0, m0);
            gguf_k4_scale_min(sh1, sb[1], sb[2], sb[3], sc1, m1);
            float d0 = float(dm.x) * float(sc0), mn0 = float(dm.y) * float(m0);
            float d1 = float(dm.x) * float(sc1), mn1 = float(dm.y) * float(m1);
            uint32_t qh4 = sb[4u + sub];
            uint32_t q4  = sb[12u + lane];
            float4 vlo = float4(
                float(((q4>> 0u)&0xFu)|(((qh4>>( 0u+sh0))&1u)<<4)),
                float(((q4>> 8u)&0xFu)|(((qh4>>( 8u+sh0))&1u)<<4)),
                float(((q4>>16u)&0xFu)|(((qh4>>(16u+sh0))&1u)<<4)),
                float(((q4>>24u)&0xFu)|(((qh4>>(24u+sh0))&1u)<<4))) * d0 - mn0;
            float4 vhi = float4(
                float(((q4>> 4u)&0xFu)|(((qh4>>( 0u+sh1))&1u)<<4)),
                float(((q4>>12u)&0xFu)|(((qh4>>( 8u+sh1))&1u)<<4)),
                float(((q4>>20u)&0xFu)|(((qh4>>(16u+sh1))&1u)<<4)),
                float(((q4>>28u)&0xFu)|(((qh4>>(24u+sh1))&1u)<<4))) * d1 - mn1;
            uint o4 = sbi * 64u + sh0 * 8u + sub;
            y4[o4]      = half4(vlo);
            y4[o4 + 8u] = half4(vhi);
        }
    } else if (kFmt == 7u) {
        uint n_sb  = K >> 8;
        const device uint32_t* w0 = buf0 + size_t(row) * n_sb * 52u;
        const device half*     ds = (const device half*)buf1 + size_t(row) * n_sb;
        uint blk   = lane >> 4;
        uint qpair = (lane >> 3) & 1u;
        uint sub   = lane & 7u;
        uint is    = sub >> 2;
        uint qh_sh = qpair * 2u;
        for (uint tid_x = t_beg + lane; tid_x < t_end; tid_x += 32u) {
            uint sbi = tid_x >> 5;
            const device uint32_t* sb = w0 + sbi * 52u;
            float dv = float(ds[sbi]);
            uint32_t ql4 = sb[lane];
            uint32_t qh4 = sb[32u + blk * 8u + sub];
            const device int8_t* sc_ptr = (const device int8_t*)(sb + 48u);
            float d_lo = dv * float(sc_ptr[blk * 8u + qpair * 2u + is]);
            float d_hi = dv * float(sc_ptr[blk * 8u + qpair * 2u + 4u + is]);
            uint32_t qh_lo_b = qh4 >> qh_sh;
            uint32_t qh_hi_b = qh4 >> (qh_sh + 4u);
            float4 vlo = (float4(
                float(((ql4>> 0u)&0xFu)|(((qh_lo_b>> 0u)&3u)<<4)),
                float(((ql4>> 8u)&0xFu)|(((qh_lo_b>> 8u)&3u)<<4)),
                float(((ql4>>16u)&0xFu)|(((qh_lo_b>>16u)&3u)<<4)),
                float(((ql4>>24u)&0xFu)|(((qh_lo_b>>24u)&3u)<<4))) - 32.0f) * d_lo;
            float4 vhi = (float4(
                float(((ql4>> 4u)&0xFu)|(((qh_hi_b>> 0u)&3u)<<4)),
                float(((ql4>>12u)&0xFu)|(((qh_hi_b>> 8u)&3u)<<4)),
                float(((ql4>>20u)&0xFu)|(((qh_hi_b>>16u)&3u)<<4)),
                float(((ql4>>28u)&0xFu)|(((qh_hi_b>>24u)&3u)<<4))) - 32.0f) * d_hi;
            uint o4 = sbi * 64u + blk * 32u + qpair * 8u + sub;
            y4[o4]       = half4(vlo);
            y4[o4 + 16u] = half4(vhi);
        }
    } else {
        uint n_sb = K >> 8;
        const device uint32_t* w0 = buf0 + size_t(row) * n_sb * 34u;
        uint ib = lane >> 2, sub = lane & 3u;
        for (uint tid_x = t_beg + lane; tid_x < t_end; tid_x += 32u) {
            uint sbi = tid_x >> 5;
            const device uint32_t* sb = w0 + sbi * 34u;
            uint32_t hdr0 = sb[0], sl = sb[1];
            float d_val = float(as_type<half>(ushort(hdr0 & 0xFFFFu)));
            uint sh = hdr0 >> 16;
            uint ls = ((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
            float dl = d_val * float(int(ls) - 32);
            uint32_t q4 = sb[2u + lane];
            float4 vlo = float4(
                float(kvalues_iq4nl[(q4>> 0u)&0xFu]),
                float(kvalues_iq4nl[(q4>> 8u)&0xFu]),
                float(kvalues_iq4nl[(q4>>16u)&0xFu]),
                float(kvalues_iq4nl[(q4>>24u)&0xFu])) * dl;
            float4 vhi = float4(
                float(kvalues_iq4nl[(q4>> 4u)&0xFu]),
                float(kvalues_iq4nl[(q4>>12u)&0xFu]),
                float(kvalues_iq4nl[(q4>>20u)&0xFu]),
                float(kvalues_iq4nl[(q4>>28u)&0xFu])) * dl;
            uint o4 = sbi * 64u + ib * 8u + sub;
            y4[o4]      = half4(vlo);
            y4[o4 + 4u] = half4(vhi);
        }
    }
}

// ============================================================================
// 13. Native Apple M5 Metal 4.0 NAX 64x64x32 Quantized Matmul (128 TFLOPS NAX, 0 DRAM FP16 writes!)
//     4 SGs/TG = 128 threads, 16x64 per SG (4 NAX frags), ONLY 5 KB TG mem (Ws4[64][10]), 0 epilogue barriers!
// ============================================================================
#if __METAL_VERSION__ >= 400
inline void llmoo_nax_mma_16x32x16(
    thread metal::vec<float, 8>& Cn0,
    thread metal::vec<float, 8>& Cn1,
    const thread metal::vec<half, 8>& A,
    const thread metal::vec<half, 8>& Bn0,
    const thread metal::vec<half, 8>& Bn1)
{
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    for (short i = 0; i < 8; ++i) ct_a[i] = A[i];
    for (short i = 0; i < 8; ++i) { ct_b[i] = Bn0[i]; ct_b[8 + i] = Bn1[i]; }
    for (short i = 0; i < 8; ++i) { ct_c[i] = Cn0[i]; ct_c[8 + i] = Cn1[i]; }
    gemm_op.run(ct_a, ct_b, ct_c);
    for (short i = 0; i < 8; ++i) { Cn0[i] = ct_c[i]; Cn1[i] = ct_c[8 + i]; }
}

// ============================================================================
// Staged Double-Buffered GGUF K64 Loader (fetch into regs -> overlap w/ NAX MMA -> store to TG!)
// Eliminates 1 of 2 barriers per K-tile and hides DRAM latency behind 128 TFLOPS NAX compute!
// ============================================================================
struct GgufK64Raw {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
};

inline void llmoo_fetch_k64(
    uint                   fmt,
    uint                   row_w,
    uint                   k0,
    uint                   K,
    uint                   sub,
    const device uint32_t* buf0,
    const device uint32_t* buf1,
    const device uint32_t* buf2,
    thread GgufK64Raw&     r)
{
    uint blk0 = k0 >> 5;
    if (fmt == 5u) {
        uint n_sb = K >> 8;
        uint sbi  = k0 >> 8;
        uint g    = (blk0 & 7u) >> 1;
        const device uint32_t* sb = buf0 + (size_t(row_w) * n_sb + sbi) * 36u;
        r.w0 = sb[0];
        r.w1 = sb[1];
        r.w2 = sb[2];
        r.w3 = sb[3];
        r.w4 = sb[4u + g * 8u + sub * 2u];
        r.w5 = sb[4u + g * 8u + sub * 2u + 1u];
    } else if (fmt == 1u) {
        const device uint32_t* bp = buf0 + (size_t(row_w) * (K >> 6) + (k0 >> 6)) * 11u;
        r.w0 = bp[sub];
        r.w1 = bp[4u + sub];
        r.w2 = bp[8u];
        r.w3 = bp[9u];
        r.w4 = bp[10u];
    } else if (fmt == 0u) {
        const device ulong* qs8 = (const device ulong*)buf0 + size_t(row_w) * (K >> 3) + (k0 >> 3);
        ulong q8a = qs8[sub];
        ulong q8b = qs8[4u + sub];
        r.w0 = uint(q8a);
        r.w1 = uint(q8a >> 32);
        r.w2 = uint(q8b);
        r.w3 = uint(q8b >> 32);
        r.w4 = as_type<uint>(((const device half2*)buf1)[size_t(row_w) * (K >> 6) + (k0 >> 6)]);
    } else if (fmt == 7u) {
        uint n_sb    = K >> 8;
        uint sbi     = k0 >> 8;
        uint sb_sub0 = blk0 & 7u;
        uint half_b  = sb_sub0 >> 2;
        uint ql_row0 = half_b * 16u;
        const device uint32_t* sb = buf0 + (size_t(row_w) * n_sb + sbi) * 52u;
        const device int8_t* sc_ptr = (const device int8_t*)(sb + 48u);
        r.w0 = sb[ql_row0 + sub * 2u];
        r.w1 = sb[ql_row0 + sub * 2u + 1u];
        r.w2 = sb[ql_row0 + 8u + sub * 2u];
        r.w3 = sb[ql_row0 + 8u + sub * 2u + 1u];
        r.w4 = sb[32u + half_b * 8u + sub * 2u];
        r.w5 = sb[32u + half_b * 8u + sub * 2u + 1u];
        r.w6 = uint(as_type<ushort>(((const device half*)buf1)[size_t(row_w) * n_sb + sbi]));
        uint sc0 = uint(uchar(sc_ptr[sb_sub0 * 2u + (sub >> 1)]));
        uint sc1 = uint(uchar(sc_ptr[(sb_sub0 + 1u) * 2u + (sub >> 1)]));
        r.w7 = sc0 | (sc1 << 8);
    } else if (fmt == 6u) {
        uint n_sb = K >> 8;
        uint sbi  = k0 >> 8;
        uint g    = (blk0 & 7u) >> 1;
        const device uint32_t* sb = buf0 + (size_t(row_w) * n_sb + sbi) * 44u;
        r.w0 = sb[0];
        r.w1 = sb[1];
        r.w2 = sb[2];
        r.w3 = sb[3];
        r.w4 = sb[4u  + sub * 2u];
        r.w5 = sb[4u  + sub * 2u + 1u];
        r.w6 = sb[12u + g * 8u + sub * 2u];
        r.w7 = sb[12u + g * 8u + sub * 2u + 1u];
    } else if (fmt == 2u) {
        uint n_blk  = K >> 5;
        size_t base_q = size_t(row_w) * (K >> 3) + blk0 * 4u;
        size_t base_b = size_t(row_w) * n_blk + blk0;
        r.w0 = buf0[base_q + sub];
        r.w1 = buf0[base_q + 4u + sub];
        r.w2 = buf1[base_b];
        r.w3 = buf1[base_b + 1u];
        r.w4 = as_type<uint>(((const device half2*)buf2)[base_b]);
        r.w5 = as_type<uint>(((const device half2*)buf2)[base_b + 1u]);
    } else if (fmt == 3u) {
        size_t base_q = size_t(row_w) * (K >> 3) + blk0 * 4u;
        r.w0 = buf0[base_q + sub];
        r.w1 = buf0[base_q + 4u + sub];
        r.w2 = as_type<uint>(((const device half2*)buf1)[size_t(row_w) * (K >> 6) + (k0 >> 6)]);
    } else if (fmt == 4u) {
        uint n_blk  = K >> 5;
        size_t base_q = size_t(row_w) * (K >> 3) + blk0 * 4u;
        size_t base_b = size_t(row_w) * n_blk + blk0;
        r.w0 = buf0[base_q + sub];
        r.w1 = buf0[base_q + 4u + sub];
        r.w2 = as_type<uint>(((const device half2*)buf1)[base_b]);
        r.w3 = as_type<uint>(((const device half2*)buf1)[base_b + 1u]);
    } else {
        uint n_sb = K >> 8;
        uint sbi  = k0 >> 8;
        uint ib0  = blk0 & 7u;
        const device uint32_t* sb = buf0 + (size_t(row_w) * n_sb + sbi) * 34u;
        r.w0 = sb[0];
        r.w1 = sb[1];
        r.w2 = sb[2u + ib0 * 4u + sub];
        r.w3 = sb[2u + (ib0 + 1u) * 4u + sub];
    }
}

inline void llmoo_store_k64(
    uint                   fmt,
    uint                   k0,
    uint                   sub,
    const thread GgufK64Raw& r,
    threadgroup half4*     dst)
{
    uint blk0 = k0 >> 5;
    if (fmt == 5u) {
        uint g = (blk0 & 7u) >> 1;
        half2 dm = as_type<half2>(r.w0);
        uint sc0, mn0, sc1, mn1;
        gguf_k4_scale_min(2u * g,      r.w1, r.w2, r.w3, sc0, mn0);
        gguf_k4_scale_min(2u * g + 1u, r.w1, r.w2, r.w3, sc1, mn1);
        float d0 = float(dm.x) * float(sc0), m0v = float(dm.y) * float(mn0);
        float d1 = float(dm.x) * float(sc1), m1v = float(dm.y) * float(mn1);
        uint32_t q0 = r.w4, q1 = r.w5;
        dst[sub * 2u]      = half4(float4(float((q0>>0u)&0xFu), float((q0>>8u)&0xFu), float((q0>>16u)&0xFu), float((q0>>24u)&0xFu)) * d0 - m0v);
        dst[sub * 2u + 1u] = half4(float4(float((q1>>0u)&0xFu), float((q1>>8u)&0xFu), float((q1>>16u)&0xFu), float((q1>>24u)&0xFu)) * d0 - m0v);
        dst[8u + sub * 2u] = half4(float4(float((q0>>4u)&0xFu), float((q0>>12u)&0xFu), float((q0>>20u)&0xFu), float((q0>>28u)&0xFu)) * d1 - m1v);
        dst[9u + sub * 2u] = half4(float4(float((q1>>4u)&0xFu), float((q1>>12u)&0xFu), float((q1>>20u)&0xFu), float((q1>>28u)&0xFu)) * d1 - m1v);
    } else if (fmt == 1u) {
        half2 dd  = as_type<half2>(r.w4);
        float dv0 = float(dd.x), mv0 = -16.0f * dv0;
        float dv1 = float(dd.y), mv1 = -16.0f * dv1;
        uint32_t q4a = r.w0, q4b = r.w1, qha = r.w2, qhb = r.w3;
        uint ha_lo = qha >> (sub * 4u);
        uint ha_hi = qha >> (16u + sub * 4u);
        uint hb_lo = qhb >> (sub * 4u);
        uint hb_hi = qhb >> (16u + sub * 4u);
        dst[sub] = half4(float4(
            float(((q4a>> 0u)&0xFu)|((ha_lo&1u)<<4)),
            float(((q4a>> 8u)&0xFu)|((ha_lo&2u)<<3)),
            float(((q4a>>16u)&0xFu)|((ha_lo&4u)<<2)),
            float(((q4a>>24u)&0xFu)|((ha_lo&8u)<<1))) * dv0 + mv0);
        dst[sub + 4u] = half4(float4(
            float(((q4a>> 4u)&0xFu)|((ha_hi&1u)<<4)),
            float(((q4a>>12u)&0xFu)|((ha_hi&2u)<<3)),
            float(((q4a>>20u)&0xFu)|((ha_hi&4u)<<2)),
            float(((q4a>>28u)&0xFu)|((ha_hi&8u)<<1))) * dv0 + mv0);
        dst[8u + sub] = half4(float4(
            float(((q4b>> 0u)&0xFu)|((hb_lo&1u)<<4)),
            float(((q4b>> 8u)&0xFu)|((hb_lo&2u)<<3)),
            float(((q4b>>16u)&0xFu)|((hb_lo&4u)<<2)),
            float(((q4b>>24u)&0xFu)|((hb_lo&8u)<<1))) * dv1 + mv1);
        dst[12u + sub] = half4(float4(
            float(((q4b>> 4u)&0xFu)|((hb_hi&1u)<<4)),
            float(((q4b>>12u)&0xFu)|((hb_hi&2u)<<3)),
            float(((q4b>>20u)&0xFu)|((hb_hi&4u)<<2)),
            float(((q4b>>28u)&0xFu)|((hb_hi&8u)<<1))) * dv1 + mv1);
    } else if (fmt == 0u) {
        half2 dd  = as_type<half2>(r.w4);
        float dv0 = float(dd.x), dv1 = float(dd.y);
        dst[sub * 2u]      = half4(float4(as_type<char4>(r.w0)) * dv0);
        dst[sub * 2u + 1u] = half4(float4(as_type<char4>(r.w1)) * dv0);
        dst[8u + sub * 2u] = half4(float4(as_type<char4>(r.w2)) * dv1);
        dst[9u + sub * 2u] = half4(float4(as_type<char4>(r.w3)) * dv1);
    } else if (fmt == 7u) {
        uint sb_sub0 = blk0 & 7u;
        uint qpart0  = sb_sub0 & 3u;
        uint ql_sh   = (qpart0 >> 1) * 4u;
        uint qh_sh0  = qpart0 * 2u;
        uint qh_sh1  = qh_sh0 + 2u;
        float dv     = float(as_type<half>(ushort(r.w6)));
        int8_t sc0   = as_type<char>(uchar(r.w7 & 0xFFu));
        int8_t sc1   = as_type<char>(uchar((r.w7 >> 8) & 0xFFu));
        float d_sc0  = dv * float(sc0);
        float d_sc1  = dv * float(sc1);
        uint32_t ql0a = r.w0, ql1a = r.w1, ql0b = r.w2, ql1b = r.w3;
        uint32_t qh0a = r.w4 >> qh_sh0, qh1a = r.w5 >> qh_sh0;
        uint32_t qh0b = r.w4 >> qh_sh1, qh1b = r.w5 >> qh_sh1;
        dst[sub * 2u] = half4((float4(
            float(((ql0a>>( 0u+ql_sh))&0xFu)|(((qh0a>> 0u)&3u)<<4)),
            float(((ql0a>>( 8u+ql_sh))&0xFu)|(((qh0a>> 8u)&3u)<<4)),
            float(((ql0a>>(16u+ql_sh))&0xFu)|(((qh0a>>16u)&3u)<<4)),
            float(((ql0a>>(24u+ql_sh))&0xFu)|(((qh0a>>24u)&3u)<<4))) - 32.0f) * d_sc0);
        dst[sub * 2u + 1u] = half4((float4(
            float(((ql1a>>( 0u+ql_sh))&0xFu)|(((qh1a>> 0u)&3u)<<4)),
            float(((ql1a>>( 8u+ql_sh))&0xFu)|(((qh1a>> 8u)&3u)<<4)),
            float(((ql1a>>(16u+ql_sh))&0xFu)|(((qh1a>>16u)&3u)<<4)),
            float(((ql1a>>(24u+ql_sh))&0xFu)|(((qh1a>>24u)&3u)<<4))) - 32.0f) * d_sc0);
        dst[8u + sub * 2u] = half4((float4(
            float(((ql0b>>( 0u+ql_sh))&0xFu)|(((qh0b>> 0u)&3u)<<4)),
            float(((ql0b>>( 8u+ql_sh))&0xFu)|(((qh0b>> 8u)&3u)<<4)),
            float(((ql0b>>(16u+ql_sh))&0xFu)|(((qh0b>>16u)&3u)<<4)),
            float(((ql0b>>(24u+ql_sh))&0xFu)|(((qh0b>>24u)&3u)<<4))) - 32.0f) * d_sc1);
        dst[9u + sub * 2u] = half4((float4(
            float(((ql1b>>( 0u+ql_sh))&0xFu)|(((qh1b>> 0u)&3u)<<4)),
            float(((ql1b>>( 8u+ql_sh))&0xFu)|(((qh1b>> 8u)&3u)<<4)),
            float(((ql1b>>(16u+ql_sh))&0xFu)|(((qh1b>>16u)&3u)<<4)),
            float(((ql1b>>(24u+ql_sh))&0xFu)|(((qh1b>>24u)&3u)<<4))) - 32.0f) * d_sc1);
    } else if (fmt == 6u) {
        uint g   = (blk0 & 7u) >> 1;
        uint sh0 = 2u * g, sh1 = sh0 + 1u;
        half2 dm = as_type<half2>(r.w0);
        uint sc0, mn0, sc1, mn1;
        gguf_k4_scale_min(sh0, r.w1, r.w2, r.w3, sc0, mn0);
        gguf_k4_scale_min(sh1, r.w1, r.w2, r.w3, sc1, mn1);
        float d0 = float(dm.x) * float(sc0), m0v = float(dm.y) * float(mn0);
        float d1 = float(dm.x) * float(sc1), m1v = float(dm.y) * float(mn1);
        uint32_t qh0 = r.w4, qh1 = r.w5, q0 = r.w6, q1 = r.w7;
        dst[sub * 2u] = half4(float4(
            float(((q0>> 0u)&0xFu)|(((qh0>>( 0u+sh0))&1u)<<4)),
            float(((q0>> 8u)&0xFu)|(((qh0>>( 8u+sh0))&1u)<<4)),
            float(((q0>>16u)&0xFu)|(((qh0>>(16u+sh0))&1u)<<4)),
            float(((q0>>24u)&0xFu)|(((qh0>>(24u+sh0))&1u)<<4))) * d0 - m0v);
        dst[sub * 2u + 1u] = half4(float4(
            float(((q1>> 0u)&0xFu)|(((qh1>>( 0u+sh0))&1u)<<4)),
            float(((q1>> 8u)&0xFu)|(((qh1>>( 8u+sh0))&1u)<<4)),
            float(((q1>>16u)&0xFu)|(((qh1>>(16u+sh0))&1u)<<4)),
            float(((q1>>24u)&0xFu)|(((qh1>>(24u+sh0))&1u)<<4))) * d0 - m0v);
        dst[8u + sub * 2u] = half4(float4(
            float(((q0>> 4u)&0xFu)|(((qh0>>( 0u+sh1))&1u)<<4)),
            float(((q0>>12u)&0xFu)|(((qh0>>( 8u+sh1))&1u)<<4)),
            float(((q0>>20u)&0xFu)|(((qh0>>(16u+sh1))&1u)<<4)),
            float(((q0>>28u)&0xFu)|(((qh0>>(24u+sh1))&1u)<<4))) * d1 - m1v);
        dst[9u + sub * 2u] = half4(float4(
            float(((q1>> 4u)&0xFu)|(((qh1>>( 0u+sh1))&1u)<<4)),
            float(((q1>>12u)&0xFu)|(((qh1>>( 8u+sh1))&1u)<<4)),
            float(((q1>>20u)&0xFu)|(((qh1>>(16u+sh1))&1u)<<4)),
            float(((q1>>28u)&0xFu)|(((qh1>>(24u+sh1))&1u)<<4))) * d1 - m1v);
    } else if (fmt == 2u) {
        half2 dm0 = as_type<half2>(r.w4), dm1 = as_type<half2>(r.w5);
        float dv0 = float(dm0.x), mv0 = float(dm0.y);
        float dv1 = float(dm1.x), mv1 = float(dm1.y);
        uint ha_lo = r.w2 >> (sub * 4u), ha_hi = r.w2 >> (16u + sub * 4u);
        uint hb_lo = r.w3 >> (sub * 4u), hb_hi = r.w3 >> (16u + sub * 4u);
        dst[sub] = half4(float4(
            float(((r.w0>> 0u)&0xFu)|((ha_lo&1u)<<4)),
            float(((r.w0>> 8u)&0xFu)|((ha_lo&2u)<<3)),
            float(((r.w0>>16u)&0xFu)|((ha_lo&4u)<<2)),
            float(((r.w0>>24u)&0xFu)|((ha_lo&8u)<<1))) * dv0 + mv0);
        dst[sub + 4u] = half4(float4(
            float(((r.w0>> 4u)&0xFu)|((ha_hi&1u)<<4)),
            float(((r.w0>>12u)&0xFu)|((ha_hi&2u)<<3)),
            float(((r.w0>>20u)&0xFu)|((ha_hi&4u)<<2)),
            float(((r.w0>>28u)&0xFu)|((ha_hi&8u)<<1))) * dv0 + mv0);
        dst[8u + sub] = half4(float4(
            float(((r.w1>> 0u)&0xFu)|((hb_lo&1u)<<4)),
            float(((r.w1>> 8u)&0xFu)|((hb_lo&2u)<<3)),
            float(((r.w1>>16u)&0xFu)|((hb_lo&4u)<<2)),
            float(((r.w1>>24u)&0xFu)|((hb_lo&8u)<<1))) * dv1 + mv1);
        dst[12u + sub] = half4(float4(
            float(((r.w1>> 4u)&0xFu)|((hb_hi&1u)<<4)),
            float(((r.w1>>12u)&0xFu)|((hb_hi&2u)<<3)),
            float(((r.w1>>20u)&0xFu)|((hb_hi&4u)<<2)),
            float(((r.w1>>28u)&0xFu)|((hb_hi&8u)<<1))) * dv1 + mv1);
    } else if (fmt == 3u || fmt == 4u) {
        float dv0, mv0, dv1, mv1;
        if (fmt == 3u) {
            half2 dd = as_type<half2>(r.w2);
            dv0 = float(dd.x); mv0 = -8.0f * dv0;
            dv1 = float(dd.y); mv1 = -8.0f * dv1;
        } else {
            half2 dm0 = as_type<half2>(r.w2), dm1 = as_type<half2>(r.w3);
            dv0 = float(dm0.x); mv0 = float(dm0.y);
            dv1 = float(dm1.x); mv1 = float(dm1.y);
        }
        dst[sub]       = half4(float4(float((r.w0>> 0u)&0xFu), float((r.w0>> 8u)&0xFu), float((r.w0>>16u)&0xFu), float((r.w0>>24u)&0xFu)) * dv0 + mv0);
        dst[sub + 4u]  = half4(float4(float((r.w0>> 4u)&0xFu), float((r.w0>>12u)&0xFu), float((r.w0>>20u)&0xFu), float((r.w0>>28u)&0xFu)) * dv0 + mv0);
        dst[8u + sub]  = half4(float4(float((r.w1>> 0u)&0xFu), float((r.w1>> 8u)&0xFu), float((r.w1>>16u)&0xFu), float((r.w1>>24u)&0xFu)) * dv1 + mv1);
        dst[12u + sub] = half4(float4(float((r.w1>> 4u)&0xFu), float((r.w1>>12u)&0xFu), float((r.w1>>20u)&0xFu), float((r.w1>>28u)&0xFu)) * dv1 + mv1);
    } else {
        uint ib0 = blk0 & 7u;
        float d_val = float(as_type<half>(ushort(r.w0 & 0xFFFFu)));
        uint sh = r.w0 >> 16;
        uint ls0 = ((r.w1 >> (4u * ib0)) & 0xFu) | (((sh >> (2u * ib0)) & 3u) << 4);
        uint ls1 = ((r.w1 >> (4u * (ib0 + 1u))) & 0xFu) | (((sh >> (2u * (ib0 + 1u))) & 3u) << 4);
        float dl0 = d_val * float(int(ls0) - 32);
        float dl1 = d_val * float(int(ls1) - 32);
        dst[sub] = half4(float4(
            float(kvalues_iq4nl[(r.w2>> 0u)&0xFu]), float(kvalues_iq4nl[(r.w2>> 8u)&0xFu]),
            float(kvalues_iq4nl[(r.w2>>16u)&0xFu]), float(kvalues_iq4nl[(r.w2>>24u)&0xFu])) * dl0);
        dst[sub + 4u] = half4(float4(
            float(kvalues_iq4nl[(r.w2>> 4u)&0xFu]), float(kvalues_iq4nl[(r.w2>>12u)&0xFu]),
            float(kvalues_iq4nl[(r.w2>>20u)&0xFu]), float(kvalues_iq4nl[(r.w2>>28u)&0xFu])) * dl0);
        dst[8u + sub] = half4(float4(
            float(kvalues_iq4nl[(r.w3>> 0u)&0xFu]), float(kvalues_iq4nl[(r.w3>> 8u)&0xFu]),
            float(kvalues_iq4nl[(r.w3>>16u)&0xFu]), float(kvalues_iq4nl[(r.w3>>24u)&0xFu])) * dl1);
        dst[12u + sub] = half4(float4(
            float(kvalues_iq4nl[(r.w3>> 4u)&0xFu]), float(kvalues_iq4nl[(r.w3>>12u)&0xFu]),
            float(kvalues_iq4nl[(r.w3>>20u)&0xFu]), float(kvalues_iq4nl[(r.w3>>28u)&0xFu])) * dl1);
    }
}

inline float llmoo_act_gateup(float g, float u, uint act_mode) {
    if (act_mode == 1u) {
        float arg = 0.7978845608f * (g + 0.044715f * g * g * g);
        return (0.5f * g * (1.0f + metal::tanh(metal::clamp(arg, -15.0f, 15.0f)))) * u;
    }
    return (g / (1.0f + metal::exp(-metal::clamp(g, -80.0f, 80.0f)))) * u;
}
#endif

kernel void llmoo_gguf_qmm_64x64(
    const device half*     X    [[buffer(0)]],
    const device uint32_t* buf0 [[buffer(1)]],
    const device uint32_t* buf1 [[buffer(2)]],
    const device uint32_t* buf2 [[buffer(3)]],
    const device half*     bias [[buffer(4)]],
    device half*           Y    [[buffer(5)]],
    constant FdQmmParams&  p    [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lid                   [[thread_index_in_threadgroup]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]])
{
#if __METAL_VERSION__ >= 400
    const bool has_bias  = ((kAux & 1u) != 0u);
    const bool use_bm128 = ((kAux & 2u) != 0u);
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * (use_bm128 ? 128u : 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    // Double-buffered Ws4[2][64][18] = 18,432 bytes -> 1 barrier per K-tile + full DRAM/NAX overlap!
    threadgroup half4 Ws4[2][64][18];

    metal::vec<float, 8> C00(0.0f), C01(0.0f), C02(0.0f), C03(0.0f);
    metal::vec<float, 8> C10(0.0f), C11(0.0f), C12(0.0f), C13(0.0f);

    uint qid    = lane >> 2;
    uint fm     = ((qid & 4u) | ((lane >> 1) & 3u));
    uint fn     = ((qid & 2u) | (lane & 1u)) * 4u;
    uint fn4    = fn >> 2;
    uint sg_off = sg * (use_bm128 ? 32u : 16u);
    uint r0_m   = m0 + sg_off + fm;
    uint r1_m   = r0_m + 8u;
    uint r2_m   = r0_m + 16u;
    uint r3_m   = r0_m + 24u;
    bool v_r0   = (r0_m < p.M);
    bool v_r1   = (r1_m < p.M);
    bool v_r2   = use_bm128 && (r2_m < p.M);
    bool v_r3   = use_bm128 && (r3_m < p.M);

    uint r_b    = lid >> 2;
    uint sub    = lid & 3u;
    uint row_w0 = metal::min(n0 + r_b, p.N - 1u);
    uint row_w1 = metal::min(n0 + r_b + 32u, p.N - 1u);
    uint K      = p.K;

    const device half4* x_row0 = (const device half4*)(X + size_t(v_r0 ? r0_m : 0u) * K);
    const device half4* x_row1 = (const device half4*)(X + size_t(v_r1 ? r1_m : 0u) * K);
    const device half4* x_row2 = (const device half4*)(X + size_t(v_r2 ? r2_m : 0u) * K);
    const device half4* x_row3 = (const device half4*)(X + size_t(v_r3 ? r3_m : 0u) * K);

    GgufK64Raw raw0, raw1;
    llmoo_fetch_k64(kFmt, row_w0, 0u, K, sub, buf0, buf1, buf2, raw0);
    llmoo_fetch_k64(kFmt, row_w1, 0u, K, sub, buf0, buf1, buf2, raw1);
    llmoo_store_k64(kFmt, 0u, sub, raw0, &Ws4[0][r_b][0]);
    llmoo_store_k64(kFmt, 0u, sub, raw1, &Ws4[0][r_b + 32u][0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u, it = 0u; k0 < K; k0 += 64u, ++it) {
        const bool more = (k0 + 64u < K);
        if (more) {
            llmoo_fetch_k64(kFmt, row_w0, k0 + 64u, K, sub, buf0, buf1, buf2, raw0);
            llmoo_fetch_k64(kFmt, row_w1, k0 + 64u, K, sub, buf0, buf1, buf2, raw1);
        }

        if (m0 + sg_off < p.M) {
            uint k4 = k0 >> 2;
            uint cur_b = it & 1u;
            for (uint s = 0u; s < 4u; ++s) {
                uint ks4 = s * 4u + fn4;
                half4 a0 = v_r0 ? x_row0[k4 + ks4] : half4(0.0h);
                half4 a1 = v_r1 ? x_row1[k4 + ks4] : half4(0.0h);
                metal::vec<half, 8> A0;
                A0[0]=a0.x; A0[1]=a0.y; A0[2]=a0.z; A0[3]=a0.w;
                A0[4]=a1.x; A0[5]=a1.y; A0[6]=a1.z; A0[7]=a1.w;

                metal::vec<half, 8> A1;
                if (use_bm128) {
                    half4 a2 = v_r2 ? x_row2[k4 + ks4] : half4(0.0h);
                    half4 a3 = v_r3 ? x_row3[k4 + ks4] : half4(0.0h);
                    A1[0]=a2.x; A1[1]=a2.y; A1[2]=a2.z; A1[3]=a2.w;
                    A1[4]=a3.x; A1[5]=a3.y; A1[6]=a3.z; A1[7]=a3.w;
                }

                half4 b00 = Ws4[cur_b][ 0u + fm][ks4], b01 = Ws4[cur_b][ 8u + fm][ks4];
                half4 b10 = Ws4[cur_b][16u + fm][ks4], b11 = Ws4[cur_b][24u + fm][ks4];
                metal::vec<half, 8> B0, B1;
                B0[0]=b00.x; B0[1]=b00.y; B0[2]=b00.z; B0[3]=b00.w;
                B0[4]=b01.x; B0[5]=b01.y; B0[6]=b01.z; B0[7]=b01.w;
                B1[0]=b10.x; B1[1]=b10.y; B1[2]=b10.z; B1[3]=b10.w;
                B1[4]=b11.x; B1[5]=b11.y; B1[6]=b11.z; B1[7]=b11.w;
                llmoo_nax_mma_16x32x16(C00, C01, A0, B0, B1);
                if (use_bm128) llmoo_nax_mma_16x32x16(C10, C11, A1, B0, B1);

                half4 b20 = Ws4[cur_b][32u + fm][ks4], b21 = Ws4[cur_b][40u + fm][ks4];
                half4 b30 = Ws4[cur_b][48u + fm][ks4], b31 = Ws4[cur_b][56u + fm][ks4];
                metal::vec<half, 8> B2, B3;
                B2[0]=b20.x; B2[1]=b20.y; B2[2]=b20.z; B2[3]=b20.w;
                B2[4]=b21.x; B2[5]=b21.y; B2[6]=b21.z; B2[7]=b21.w;
                B3[0]=b30.x; B3[1]=b30.y; B3[2]=b30.z; B3[3]=b30.w;
                B3[4]=b31.x; B3[5]=b31.y; B3[6]=b31.z; B3[7]=b31.w;
                llmoo_nax_mma_16x32x16(C02, C03, A0, B2, B3);
                if (use_bm128) llmoo_nax_mma_16x32x16(C12, C13, A1, B2, B3);
            }
        }

        if (more) {
            uint nxt_b = (it + 1u) & 1u;
            llmoo_store_k64(kFmt, k0 + 64u, sub, raw0, &Ws4[nxt_b][r_b][0]);
            llmoo_store_k64(kFmt, k0 + 64u, sub, raw1, &Ws4[nxt_b][r_b + 32u][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #define LLMOO_NAX_STORE(CFRAG, JIDX, RM0, VR0, RM1, VR1) do { \
        uint c_base = n0 + (JIDX) * 16u + fn; \
        for (uint c = 0u; c < 4u; ++c) { \
            uint gn = c_base + c; \
            if (gn < p.N) { \
                float bv = has_bias ? float(bias[gn]) : 0.0f; \
                if (VR0) Y[size_t(RM0) * p.N + gn] = half((CFRAG)[c] + bv); \
                if (VR1) Y[size_t(RM1) * p.N + gn] = half((CFRAG)[4u + c] + bv); \
            } \
        } \
    } while (0)

    LLMOO_NAX_STORE(C00, 0u, r0_m, v_r0, r1_m, v_r1);
    LLMOO_NAX_STORE(C01, 1u, r0_m, v_r0, r1_m, v_r1);
    LLMOO_NAX_STORE(C02, 2u, r0_m, v_r0, r1_m, v_r1);
    LLMOO_NAX_STORE(C03, 3u, r0_m, v_r0, r1_m, v_r1);
    if (use_bm128) {
        LLMOO_NAX_STORE(C10, 0u, r2_m, v_r2, r3_m, v_r3);
        LLMOO_NAX_STORE(C11, 1u, r2_m, v_r2, r3_m, v_r3);
        LLMOO_NAX_STORE(C12, 2u, r2_m, v_r2, r3_m, v_r3);
        LLMOO_NAX_STORE(C13, 3u, r2_m, v_r2, r3_m, v_r3);
    }
    #undef LLMOO_NAX_STORE
#else
    (void)X; (void)buf0; (void)buf1; (void)buf2; (void)bias; (void)Y;
    (void)p; (void)tgid; (void)lid; (void)sg; (void)lane;
#endif
}

// High-occupancy double-buffered staged BM=64/128, BN=32, BK=64 NAX QMM for N <= 2048!
kernel void llmoo_gguf_qmm_64x32(
    const device half*     X    [[buffer(0)]],
    const device uint32_t* buf0 [[buffer(1)]],
    const device uint32_t* buf1 [[buffer(2)]],
    const device uint32_t* buf2 [[buffer(3)]],
    const device half*     bias [[buffer(4)]],
    device half*           Y    [[buffer(5)]],
    constant FdQmmParams&  p    [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lid                   [[thread_index_in_threadgroup]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]])
{
#if __METAL_VERSION__ >= 400
    const bool has_bias  = ((kAux & 1u) != 0u);
    const bool use_bm128 = ((kAux & 2u) != 0u);
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * (use_bm128 ? 128u : 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    // Double-buffered Ws4[2][32][18] (16B-aligned stride 144B, matches MLX BK_padded=72) -> 1 barrier/K-tile!
    threadgroup half4 Ws4[2][32][18];
    metal::vec<float, 8> C00(0.0f), C01(0.0f);
    metal::vec<float, 8> C10(0.0f), C11(0.0f);

    uint qid    = lane >> 2;
    uint fm     = ((qid & 4u) | ((lane >> 1) & 3u));
    uint fn     = ((qid & 2u) | (lane & 1u)) * 4u;
    uint fn4    = fn >> 2;
    uint sg_off = sg * (use_bm128 ? 32u : 16u);
    uint r0_m   = m0 + sg_off + fm;
    uint r1_m   = r0_m + 8u;
    uint r2_m   = r0_m + 16u;
    uint r3_m   = r0_m + 24u;
    bool v_r0   = (r0_m < p.M);
    bool v_r1   = (r1_m < p.M);
    bool v_r2   = use_bm128 && (r2_m < p.M);
    bool v_r3   = use_bm128 && (r3_m < p.M);

    uint n_loc  = lid >> 2;
    uint sub    = lid & 3u;
    uint row_w  = metal::min(n0 + n_loc, p.N - 1u);
    uint K      = p.K;

    const device half4* x_row0 = (const device half4*)(X + size_t(v_r0 ? r0_m : 0u) * K);
    const device half4* x_row1 = (const device half4*)(X + size_t(v_r1 ? r1_m : 0u) * K);
    const device half4* x_row2 = (const device half4*)(X + size_t(v_r2 ? r2_m : 0u) * K);
    const device half4* x_row3 = (const device half4*)(X + size_t(v_r3 ? r3_m : 0u) * K);

    GgufK64Raw raw0;
    llmoo_fetch_k64(kFmt, row_w, 0u, K, sub, buf0, buf1, buf2, raw0);
    llmoo_store_k64(kFmt, 0u, sub, raw0, &Ws4[0][n_loc][0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u, it = 0u; k0 < K; k0 += 64u, ++it) {
        const bool more = (k0 + 64u < K);
        if (more) {
            llmoo_fetch_k64(kFmt, row_w, k0 + 64u, K, sub, buf0, buf1, buf2, raw0);
        }

        if (m0 + sg_off < p.M) {
            uint k4 = k0 >> 2;
            uint cur_b = it & 1u;
            for (uint s = 0u; s < 4u; ++s) {
                uint ks4 = s * 4u + fn4;
                half4 a0 = v_r0 ? x_row0[k4 + ks4] : half4(0.0h);
                half4 a1 = v_r1 ? x_row1[k4 + ks4] : half4(0.0h);
                metal::vec<half, 8> A0;
                A0[0]=a0.x; A0[1]=a0.y; A0[2]=a0.z; A0[3]=a0.w;
                A0[4]=a1.x; A0[5]=a1.y; A0[6]=a1.z; A0[7]=a1.w;

                half4 b00 = Ws4[cur_b][ 0u + fm][ks4], b01 = Ws4[cur_b][ 8u + fm][ks4];
                half4 b10 = Ws4[cur_b][16u + fm][ks4], b11 = Ws4[cur_b][24u + fm][ks4];
                metal::vec<half, 8> B0, B1;
                B0[0]=b00.x; B0[1]=b00.y; B0[2]=b00.z; B0[3]=b00.w;
                B0[4]=b01.x; B0[5]=b01.y; B0[6]=b01.z; B0[7]=b01.w;
                B1[0]=b10.x; B1[1]=b10.y; B1[2]=b10.z; B1[3]=b10.w;
                B1[4]=b11.x; B1[5]=b11.y; B1[6]=b11.z; B1[7]=b11.w;
                llmoo_nax_mma_16x32x16(C00, C01, A0, B0, B1);

                if (use_bm128) {
                    half4 a2 = v_r2 ? x_row2[k4 + ks4] : half4(0.0h);
                    half4 a3 = v_r3 ? x_row3[k4 + ks4] : half4(0.0h);
                    metal::vec<half, 8> A1;
                    A1[0]=a2.x; A1[1]=a2.y; A1[2]=a2.z; A1[3]=a2.w;
                    A1[4]=a3.x; A1[5]=a3.y; A1[6]=a3.z; A1[7]=a3.w;
                    llmoo_nax_mma_16x32x16(C10, C11, A1, B0, B1);
                }
            }
        }

        if (more) {
            llmoo_store_k64(kFmt, k0 + 64u, sub, raw0, &Ws4[(it + 1u) & 1u][n_loc][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #define LLMOO_NAX32_STORE(CFRAG, JIDX, RM0, VR0, RM1, VR1) do { \
        uint c_base = n0 + (JIDX) * 16u + fn; \
        for (uint c = 0u; c < 4u; ++c) { \
            uint gn = c_base + c; \
            if (gn < p.N) { \
                float bv = has_bias ? float(bias[gn]) : 0.0f; \
                if (VR0) Y[size_t(RM0) * p.N + gn] = half((CFRAG)[c] + bv); \
                if (VR1) Y[size_t(RM1) * p.N + gn] = half((CFRAG)[4u + c] + bv); \
            } \
        } \
    } while (0)

    LLMOO_NAX32_STORE(C00, 0u, r0_m, v_r0, r1_m, v_r1);
    LLMOO_NAX32_STORE(C01, 1u, r0_m, v_r0, r1_m, v_r1);
    if (use_bm128) {
        LLMOO_NAX32_STORE(C10, 0u, r2_m, v_r2, r3_m, v_r3);
        LLMOO_NAX32_STORE(C11, 1u, r2_m, v_r2, r3_m, v_r3);
    }
    #undef LLMOO_NAX32_STORE
#else
    (void)X; (void)buf0; (void)buf1; (void)buf2; (void)bias; (void)Y;
    (void)p; (void)tgid; (void)lid; (void)sg; (void)lane;
#endif
}

// ============================================================================
// 13b. Split-K Double-Buffered Staged BM=64, BN=32, BK=64 NAX QMM + FP16 Reduce
//      Eliminates wave tail under-utilization for large-K, small-N projections (e.g. 6912->1152)!
// ============================================================================
kernel void llmoo_gguf_qmm_64x32_splitk(
    const device half*          X       [[buffer(0)]],
    const device uint32_t*      buf0    [[buffer(1)]],
    const device uint32_t*      buf1    [[buffer(2)]],
    const device uint32_t*      buf2    [[buffer(3)]],
    device float*               partial [[buffer(4)]],
    constant FdQmmSplitKParams& p       [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  lid                           [[thread_index_in_threadgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]])
{
#if __METAL_VERSION__ >= 400
    uint n0    = tgid.x * 32u;
    uint m0    = tgid.y * 64u;
    uint sp    = tgid.z;
    uint k_beg = sp * p.k_per_split;
    uint k_end = metal::min(k_beg + p.k_per_split, p.K);
    if (m0 >= p.M || n0 >= p.N || k_beg >= k_end) return;

    threadgroup half4 Ws4[2][32][18];
    metal::vec<float, 8> C00(0.0f), C01(0.0f);

    uint qid    = lane >> 2;
    uint fm     = ((qid & 4u) | ((lane >> 1) & 3u));
    uint fn     = ((qid & 2u) | (lane & 1u)) * 4u;
    uint fn4    = fn >> 2;
    uint sg_off = sg * 16u;
    uint r0_m   = m0 + sg_off + fm;
    uint r1_m   = r0_m + 8u;
    bool v_r0   = (r0_m < p.M);
    bool v_r1   = (r1_m < p.M);

    uint n_loc  = lid >> 2;
    uint sub    = lid & 3u;
    uint row_w  = metal::min(n0 + n_loc, p.N - 1u);
    uint K      = p.K;

    const device half4* x_row0 = (const device half4*)(X + size_t(v_r0 ? r0_m : 0u) * K);
    const device half4* x_row1 = (const device half4*)(X + size_t(v_r1 ? r1_m : 0u) * K);

    GgufK64Raw raw0;
    llmoo_fetch_k64(kFmt, row_w, k_beg, K, sub, buf0, buf1, buf2, raw0);
    llmoo_store_k64(kFmt, k_beg, sub, raw0, &Ws4[0][n_loc][0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_beg, it = 0u; k0 < k_end; k0 += 64u, ++it) {
        const bool more = (k0 + 64u < k_end);
        if (more) {
            llmoo_fetch_k64(kFmt, row_w, k0 + 64u, K, sub, buf0, buf1, buf2, raw0);
        }

        if (m0 + sg_off < p.M) {
            uint k4 = k0 >> 2;
            uint cur_b = it & 1u;
            for (uint s = 0u; s < 4u; ++s) {
                uint ks4 = s * 4u + fn4;
                half4 a0 = v_r0 ? x_row0[k4 + ks4] : half4(0.0h);
                half4 a1 = v_r1 ? x_row1[k4 + ks4] : half4(0.0h);
                metal::vec<half, 8> A0;
                A0[0]=a0.x; A0[1]=a0.y; A0[2]=a0.z; A0[3]=a0.w;
                A0[4]=a1.x; A0[5]=a1.y; A0[6]=a1.z; A0[7]=a1.w;

                half4 b00 = Ws4[cur_b][ 0u + fm][ks4], b01 = Ws4[cur_b][ 8u + fm][ks4];
                half4 b10 = Ws4[cur_b][16u + fm][ks4], b11 = Ws4[cur_b][24u + fm][ks4];
                metal::vec<half, 8> B0, B1;
                B0[0]=b00.x; B0[1]=b00.y; B0[2]=b00.z; B0[3]=b00.w;
                B0[4]=b01.x; B0[5]=b01.y; B0[6]=b01.z; B0[7]=b01.w;
                B1[0]=b10.x; B1[1]=b10.y; B1[2]=b10.z; B1[3]=b10.w;
                B1[4]=b11.x; B1[5]=b11.y; B1[6]=b11.z; B1[7]=b11.w;
                llmoo_nax_mma_16x32x16(C00, C01, A0, B0, B1);
            }
        }

        if (more) {
            llmoo_store_k64(kFmt, k0 + 64u, sub, raw0, &Ws4[(it + 1u) & 1u][n_loc][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* dst = partial + size_t(sp) * size_t(p.M) * size_t(p.N);
    for (uint c = 0u; c < 4u; ++c) {
        uint gn0 = n0 + fn + c;
        if (gn0 < p.N) {
            if (v_r0) dst[size_t(r0_m) * p.N + gn0] = C00[c];
            if (v_r1) dst[size_t(r1_m) * p.N + gn0] = C00[4u + c];
        }
        uint gn1 = n0 + 16u + fn + c;
        if (gn1 < p.N) {
            if (v_r0) dst[size_t(r0_m) * p.N + gn1] = C01[c];
            if (v_r1) dst[size_t(r1_m) * p.N + gn1] = C01[4u + c];
        }
    }
#else
    (void)X; (void)buf0; (void)buf1; (void)buf2; (void)partial;
    (void)p; (void)tgid; (void)lid; (void)sg; (void)lane;
#endif
}

kernel void llmoo_splitk_reduce_f16(
    const device float*            partial [[buffer(0)]],
    const device half*             bias    [[buffer(1)]],
    device half*                   Y       [[buffer(2)]],
    constant FdSplitKReduceParams& p       [[buffer(3)]],
    uint gid                               [[thread_position_in_grid]])
{
    uint total = p.M * p.N;
    if (gid >= total) return;
    float acc = 0.0f;
    for (uint s = 0u; s < p.n_splits; ++s) {
        acc += partial[size_t(s) * total + gid];
    }
    if (p.has_bias != 0u) {
        acc += float(bias[gid % p.N]);
    }
    Y[gid] = half(acc);
}

// ============================================================================
// 14. Double-Buffered Staged 32-Col Fused Prefill Gate + Up + GeGLU/SwiGLU NAX QMM
//     1 launch instead of 3, 1 barrier per K-tile, DRAM fetch overlapped w/ NAX MMA,
//     2x X-reuse vs 16-col, applies GeGLU/SwiGLU directly in registers, writes [M, N] FP16 once!
//     kAux: bit 0 = act_mode (0=SwiGLU, 1=GeGLU), bit 1 = has_gb, bit 2 = has_ub, bit 3 = use_bm128
// ============================================================================
kernel void llmoo_gguf_gateup_qmm(
    const device half*          X      [[buffer(0)]],
    const device uint32_t*      g_buf0 [[buffer(1)]],
    const device uint32_t*      g_buf1 [[buffer(2)]],
    const device uint32_t*      g_buf2 [[buffer(3)]],
    const device uint32_t*      u_buf0 [[buffer(4)]],
    const device uint32_t*      u_buf1 [[buffer(5)]],
    const device uint32_t*      u_buf2 [[buffer(6)]],
    const device half*          gate_b [[buffer(7)]],
    const device half*          up_b   [[buffer(8)]],
    device half*                Y      [[buffer(9)]],
    constant FdGateUpQmmParams& p      [[buffer(10)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]])
{
#if __METAL_VERSION__ >= 400
    const uint act_mode  = (kAux & 1u);
    const bool has_gb    = ((kAux & 2u) != 0u);
    const bool has_ub    = ((kAux & 4u) != 0u);
    const bool use_bm128 = ((kAux & 8u) != 0u);

    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * (use_bm128 ? 128u : 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half4 Wg4[2][32][18];
    threadgroup half4 Wu4[2][32][18];

    metal::vec<float, 8> CG00(0.0f), CG01(0.0f), CG10(0.0f), CG11(0.0f);
    metal::vec<float, 8> CU00(0.0f), CU01(0.0f), CU10(0.0f), CU11(0.0f);

    uint qid    = lane >> 2;
    uint fm     = ((qid & 4u) | ((lane >> 1) & 3u));
    uint fn     = ((qid & 2u) | (lane & 1u)) * 4u;
    uint fn4    = fn >> 2;
    uint sg_off = sg * (use_bm128 ? 32u : 16u);
    uint r0_m   = m0 + sg_off + fm;
    uint r1_m   = r0_m + 8u;
    uint r2_m   = r0_m + 16u;
    uint r3_m   = r0_m + 24u;
    bool v_r0   = (r0_m < p.M);
    bool v_r1   = (r1_m < p.M);
    bool v_r2   = use_bm128 && (r2_m < p.M);
    bool v_r3   = use_bm128 && (r3_m < p.M);

    uint n_loc  = lid >> 2;
    uint sub    = lid & 3u;
    uint row_w  = metal::min(n0 + n_loc, p.N - 1u);
    uint K      = p.K;

    const device half4* x_row0 = (const device half4*)(X + size_t(v_r0 ? r0_m : 0u) * K);
    const device half4* x_row1 = (const device half4*)(X + size_t(v_r1 ? r1_m : 0u) * K);
    const device half4* x_row2 = (const device half4*)(X + size_t(v_r2 ? r2_m : 0u) * K);
    const device half4* x_row3 = (const device half4*)(X + size_t(v_r3 ? r3_m : 0u) * K);

    GgufK64Raw raw_g, raw_u;
    llmoo_fetch_k64(kFmt, row_w, 0u, K, sub, g_buf0, g_buf1, g_buf2, raw_g);
    llmoo_fetch_k64(kFmt, row_w, 0u, K, sub, u_buf0, u_buf1, u_buf2, raw_u);
    llmoo_store_k64(kFmt, 0u, sub, raw_g, &Wg4[0][n_loc][0]);
    llmoo_store_k64(kFmt, 0u, sub, raw_u, &Wu4[0][n_loc][0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u, it = 0u; k0 < K; k0 += 64u, ++it) {
        const bool more = (k0 + 64u < K);
        if (more) {
            llmoo_fetch_k64(kFmt, row_w, k0 + 64u, K, sub, g_buf0, g_buf1, g_buf2, raw_g);
            llmoo_fetch_k64(kFmt, row_w, k0 + 64u, K, sub, u_buf0, u_buf1, u_buf2, raw_u);
        }

        if (m0 + sg_off < p.M) {
            uint k4 = k0 >> 2;
            uint cur_b = it & 1u;
            for (uint s = 0u; s < 4u; ++s) {
                uint ks4 = s * 4u + fn4;
                half4 a0 = v_r0 ? x_row0[k4 + ks4] : half4(0.0h);
                half4 a1 = v_r1 ? x_row1[k4 + ks4] : half4(0.0h);
                metal::vec<half, 8> A0;
                A0[0]=a0.x; A0[1]=a0.y; A0[2]=a0.z; A0[3]=a0.w;
                A0[4]=a1.x; A0[5]=a1.y; A0[6]=a1.z; A0[7]=a1.w;

                metal::vec<half, 8> A1;
                if (use_bm128) {
                    half4 a2 = v_r2 ? x_row2[k4 + ks4] : half4(0.0h);
                    half4 a3 = v_r3 ? x_row3[k4 + ks4] : half4(0.0h);
                    A1[0]=a2.x; A1[1]=a2.y; A1[2]=a2.z; A1[3]=a2.w;
                    A1[4]=a3.x; A1[5]=a3.y; A1[6]=a3.z; A1[7]=a3.w;
                }

                half4 bg00 = Wg4[cur_b][ 0u + fm][ks4], bg01 = Wg4[cur_b][ 8u + fm][ks4];
                half4 bg10 = Wg4[cur_b][16u + fm][ks4], bg11 = Wg4[cur_b][24u + fm][ks4];
                metal::vec<half, 8> BG0, BG1;
                BG0[0]=bg00.x; BG0[1]=bg00.y; BG0[2]=bg00.z; BG0[3]=bg00.w;
                BG0[4]=bg01.x; BG0[5]=bg01.y; BG0[6]=bg01.z; BG0[7]=bg01.w;
                BG1[0]=bg10.x; BG1[1]=bg10.y; BG1[2]=bg10.z; BG1[3]=bg10.w;
                BG1[4]=bg11.x; BG1[5]=bg11.y; BG1[6]=bg11.z; BG1[7]=bg11.w;
                llmoo_nax_mma_16x32x16(CG00, CG01, A0, BG0, BG1);
                if (use_bm128) llmoo_nax_mma_16x32x16(CG10, CG11, A1, BG0, BG1);

                half4 bu00 = Wu4[cur_b][ 0u + fm][ks4], bu01 = Wu4[cur_b][ 8u + fm][ks4];
                half4 bu10 = Wu4[cur_b][16u + fm][ks4], bu11 = Wu4[cur_b][24u + fm][ks4];
                metal::vec<half, 8> BU0, BU1;
                BU0[0]=bu00.x; BU0[1]=bu00.y; BU0[2]=bu00.z; BU0[3]=bu00.w;
                BU0[4]=bu01.x; BU0[5]=bu01.y; BU0[6]=bu01.z; BU0[7]=bu01.w;
                BU1[0]=bu10.x; BU1[1]=bu10.y; BU1[2]=bu10.z; BU1[3]=bu10.w;
                BU1[4]=bu11.x; BU1[5]=bu11.y; BU1[6]=bu11.z; BU1[7]=bu11.w;
                llmoo_nax_mma_16x32x16(CU00, CU01, A0, BU0, BU1);
                if (use_bm128) llmoo_nax_mma_16x32x16(CU10, CU11, A1, BU0, BU1);
            }
        }

        if (more) {
            uint nxt_b = (it + 1u) & 1u;
            llmoo_store_k64(kFmt, k0 + 64u, sub, raw_g, &Wg4[nxt_b][n_loc][0]);
            llmoo_store_k64(kFmt, k0 + 64u, sub, raw_u, &Wu4[nxt_b][n_loc][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #define LLMOO_NAX_GU_STORE(CGF, CUF, JIDX, RM0, VR0, RM1, VR1) do { \
        uint c_base = n0 + (JIDX) * 16u + fn; \
        for (uint c = 0u; c < 4u; ++c) { \
            uint gn = c_base + c; \
            if (gn < p.N) { \
                float gb = has_gb ? float(gate_b[gn]) : 0.0f; \
                float ub = has_ub ? float(up_b[gn])   : 0.0f; \
                if (VR0) Y[size_t(RM0) * p.N + gn] = half(llmoo_act_gateup((CGF)[c] + gb, (CUF)[c] + ub, act_mode)); \
                if (VR1) Y[size_t(RM1) * p.N + gn] = half(llmoo_act_gateup((CGF)[4u + c] + gb, (CUF)[4u + c] + ub, act_mode)); \
            } \
        } \
    } while (0)

    LLMOO_NAX_GU_STORE(CG00, CU00, 0u, r0_m, v_r0, r1_m, v_r1);
    LLMOO_NAX_GU_STORE(CG01, CU01, 1u, r0_m, v_r0, r1_m, v_r1);
    if (use_bm128) {
        LLMOO_NAX_GU_STORE(CG10, CU10, 0u, r2_m, v_r2, r3_m, v_r3);
        LLMOO_NAX_GU_STORE(CG11, CU11, 1u, r2_m, v_r2, r3_m, v_r3);
    }
    #undef LLMOO_NAX_GU_STORE
#else
    (void)X; (void)g_buf0; (void)g_buf1; (void)g_buf2; (void)u_buf0; (void)u_buf1; (void)u_buf2;
    (void)gate_b; (void)up_b; (void)Y; (void)p; (void)tgid; (void)lid; (void)sg; (void)lane;
#endif
}

// ============================================================================
// 15. Double-Buffered Staged Fused Prefill QKV NAX QMM (homogeneous OR het_q50_q80!)
//     kAux: bit 0 = het_q50_q80, bit 1 = has_bias, bit 2 = use_bm128
// ============================================================================
kernel void llmoo_gguf_qkv_qmm(
    const device half*       X      [[buffer(0)]],
    const device uint32_t*   qk0    [[buffer(1)]],
    const device uint32_t*   qk1    [[buffer(2)]],
    const device uint32_t*   qk2    [[buffer(3)]],
    const device uint32_t*   v0     [[buffer(4)]],
    const device uint32_t*   v1     [[buffer(5)]],
    const device half*       bias   [[buffer(6)]],
    device half*             Y_q    [[buffer(7)]],
    device half*             Y_k    [[buffer(8)]],
    device half*             Y_v    [[buffer(9)]],
    constant FdQkvQmmParams& p      [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lid                       [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
#if __METAL_VERSION__ >= 400
    const bool is_het    = ((kAux & 1u) != 0u);
    const bool has_bias  = ((kAux & 2u) != 0u);
    const bool use_bm128 = ((kAux & 4u) != 0u);

    const uint n_qk  = p.n_q + p.n_k;
    const uint n_tot = n_qk + p.n_v;
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * (use_bm128 ? 128u : 64u);
    if (m0 >= p.M || n0 >= n_tot) return;

    const bool use_het_v = is_het && (n0 >= n_qk);

    threadgroup half4 Ws4[2][32][18];
    metal::vec<float, 8> C00(0.0f), C01(0.0f);
    metal::vec<float, 8> C10(0.0f), C11(0.0f);

    uint qid    = lane >> 2;
    uint fm     = ((qid & 4u) | ((lane >> 1) & 3u));
    uint fn     = ((qid & 2u) | (lane & 1u)) * 4u;
    uint fn4    = fn >> 2;
    uint sg_off = sg * (use_bm128 ? 32u : 16u);
    uint r0_m   = m0 + sg_off + fm;
    uint r1_m   = r0_m + 8u;
    uint r2_m   = r0_m + 16u;
    uint r3_m   = r0_m + 24u;
    bool v_r0   = (r0_m < p.M);
    bool v_r1   = (r1_m < p.M);
    bool v_r2   = use_bm128 && (r2_m < p.M);
    bool v_r3   = use_bm128 && (r3_m < p.M);

    uint n_loc  = lid >> 2;
    uint sub    = lid & 3u;
    uint row_w  = use_het_v ? metal::min((n0 - n_qk) + n_loc, p.n_v - 1u)
                            : metal::min(n0 + n_loc, (is_het ? n_qk : n_tot) - 1u);
    uint K      = p.K;

    const device half4* x_row0 = (const device half4*)(X + size_t(v_r0 ? r0_m : 0u) * K);
    const device half4* x_row1 = (const device half4*)(X + size_t(v_r1 ? r1_m : 0u) * K);
    const device half4* x_row2 = (const device half4*)(X + size_t(v_r2 ? r2_m : 0u) * K);
    const device half4* x_row3 = (const device half4*)(X + size_t(v_r3 ? r3_m : 0u) * K);

    GgufK64Raw raw0;
    if (use_het_v) {
        llmoo_fetch_k64(0u, row_w, 0u, K, sub, v0, v1, qk2, raw0);
        llmoo_store_k64(0u, 0u, sub, raw0, &Ws4[0][n_loc][0]);
    } else {
        llmoo_fetch_k64(kFmt, row_w, 0u, K, sub, qk0, qk1, qk2, raw0);
        llmoo_store_k64(kFmt, 0u, sub, raw0, &Ws4[0][n_loc][0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u, it = 0u; k0 < K; k0 += 64u, ++it) {
        const bool more = (k0 + 64u < K);
        if (more) {
            if (use_het_v) llmoo_fetch_k64(0u, row_w, k0 + 64u, K, sub, v0, v1, qk2, raw0);
            else           llmoo_fetch_k64(kFmt, row_w, k0 + 64u, K, sub, qk0, qk1, qk2, raw0);
        }

        if (m0 + sg_off < p.M) {
            uint k4 = k0 >> 2;
            uint cur_b = it & 1u;
            for (uint s = 0u; s < 4u; ++s) {
                uint ks4 = s * 4u + fn4;
                half4 a0 = v_r0 ? x_row0[k4 + ks4] : half4(0.0h);
                half4 a1 = v_r1 ? x_row1[k4 + ks4] : half4(0.0h);
                metal::vec<half, 8> A0;
                A0[0]=a0.x; A0[1]=a0.y; A0[2]=a0.z; A0[3]=a0.w;
                A0[4]=a1.x; A0[5]=a1.y; A0[6]=a1.z; A0[7]=a1.w;

                half4 b00 = Ws4[cur_b][ 0u + fm][ks4], b01 = Ws4[cur_b][ 8u + fm][ks4];
                half4 b10 = Ws4[cur_b][16u + fm][ks4], b11 = Ws4[cur_b][24u + fm][ks4];
                metal::vec<half, 8> B0, B1;
                B0[0]=b00.x; B0[1]=b00.y; B0[2]=b00.z; B0[3]=b00.w;
                B0[4]=b01.x; B0[5]=b01.y; B0[6]=b01.z; B0[7]=b01.w;
                B1[0]=b10.x; B1[1]=b10.y; B1[2]=b10.z; B1[3]=b10.w;
                B1[4]=b11.x; B1[5]=b11.y; B1[6]=b11.z; B1[7]=b11.w;
                llmoo_nax_mma_16x32x16(C00, C01, A0, B0, B1);

                if (use_bm128) {
                    half4 a2 = v_r2 ? x_row2[k4 + ks4] : half4(0.0h);
                    half4 a3 = v_r3 ? x_row3[k4 + ks4] : half4(0.0h);
                    metal::vec<half, 8> A1;
                    A1[0]=a2.x; A1[1]=a2.y; A1[2]=a2.z; A1[3]=a2.w;
                    A1[4]=a3.x; A1[5]=a3.y; A1[6]=a3.z; A1[7]=a3.w;
                    llmoo_nax_mma_16x32x16(C10, C11, A1, B0, B1);
                }
            }
        }

        if (more) {
            uint nxt_b = (it + 1u) & 1u;
            if (use_het_v) llmoo_store_k64(0u, k0 + 64u, sub, raw0, &Ws4[nxt_b][n_loc][0]);
            else           llmoo_store_k64(kFmt, k0 + 64u, sub, raw0, &Ws4[nxt_b][n_loc][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device half* dst_buf;
    uint         dst_stride;
    uint         dst_col0;
    if (n0 < p.n_q) {
        dst_buf    = Y_q;
        dst_stride = p.n_q;
        dst_col0   = n0;
    } else if (n0 < n_qk) {
        dst_buf    = Y_k;
        dst_stride = p.n_k;
        dst_col0   = n0 - p.n_q;
    } else {
        dst_buf    = Y_v;
        dst_stride = p.n_v;
        dst_col0   = n0 - n_qk;
    }

    #define LLMOO_NAX_QKV_STORE(CFRAG, JIDX, RM0, VR0, RM1, VR1) do { \
        uint loc_base = dst_col0 + (JIDX) * 16u + fn; \
        uint glb_base = n0       + (JIDX) * 16u + fn; \
        for (uint c = 0u; c < 4u; ++c) { \
            uint lc = loc_base + c; \
            if (lc < dst_stride) { \
                float bv = has_bias ? float(bias[glb_base + c]) : 0.0f; \
                if (VR0) dst_buf[size_t(RM0) * dst_stride + lc] = half((CFRAG)[c] + bv); \
                if (VR1) dst_buf[size_t(RM1) * dst_stride + lc] = half((CFRAG)[4u + c] + bv); \
            } \
        } \
    } while (0)

    LLMOO_NAX_QKV_STORE(C00, 0u, r0_m, v_r0, r1_m, v_r1);
    LLMOO_NAX_QKV_STORE(C01, 1u, r0_m, v_r0, r1_m, v_r1);
    if (use_bm128) {
        LLMOO_NAX_QKV_STORE(C10, 0u, r2_m, v_r2, r3_m, v_r3);
        LLMOO_NAX_QKV_STORE(C11, 1u, r2_m, v_r2, r3_m, v_r3);
    }
    #undef LLMOO_NAX_QKV_STORE
#else
    (void)X; (void)qk0; (void)qk1; (void)qk2; (void)v0; (void)v1; (void)bias;
    (void)Y_q; (void)Y_k; (void)Y_v; (void)p; (void)tgid; (void)lid; (void)sg; (void)lane;
#endif
}

// ============================================================================
// 16. High-Parallelism Direct Metal Prefill Causal Online Flash-GQA (HD=64/128/256)
//     Grid = (L_q, n_head, 1), TG = (128, 1, 1) [4 SGs] -> 512+ TGs on 40-core GPU!
//     Reads Q[1,H,L,HD] & KV[1,Hkv,Cap,HD] zero-copy, writes Out[1,L,H*HD] directly (no transpose!)
//     Supports sliding-window ring buffers (rlen > 0) AND logit softcap (> 0) natively!
// ============================================================================
template <uint HD>
kernel void fd_prefill_gqa_tmpl(
    const device half*          Q   [[buffer(0)]],
    const device half*          K   [[buffer(1)]],
    const device half*          V   [[buffer(2)]],
    device half*                Out [[buffer(3)]],
    constant FdPrefillGqaParams& p  [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lid                       [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    constexpr uint E = HD / 32u;
    uint qi = tgid.x;
    uint qh = tgid.y;
    if (qi >= p.L_q || qh >= p.n_head) return;

    uint kv_h  = qh / p.gqa_group;
    uint q_pos = p.eff_n_past + qi;
    uint k_lo  = (p.rlen > 0u && (q_pos + 1u) > p.rlen) ? (q_pos + 1u - p.rlen) : 0u;
    uint k_hi  = q_pos;
    bool use_ring_mod = (p.rlen > 0u && p.k_buf_len == p.rlen);
    bool has_cap = (p.softcap > 0.0f);
    float inv_cap = has_cap ? (1.0f / p.softcap) : 0.0f;
    float q_mult  = has_cap ? p.attn_scale : (p.attn_scale * 1.4426950408889634f);

    const device half* q_ptr  = Q + size_t(qh) * p.q_h_stride + size_t(qi) * p.q_l_stride;
    const device half* k_base = K + size_t(kv_h) * p.k_h_stride;
    const device half* v_base = V + size_t(kv_h) * p.v_h_stride;

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4u * HD];

    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    if (E == 8u) {
        const device half4* q4p = (const device half4*)(q_ptr + lane * 8u);
        float4 q0 = float4(q4p[0]) * q_mult;
        float4 q1 = float4(q4p[1]) * q_mult;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint j = k_lo + sg; j <= k_hi; j += 4u) {
            uint ks = use_ring_mod ? (j % p.rlen) : j;
            const device half4* kr = (const device half4*)(k_base + size_t(ks) * p.k_l_stride + lane * 8u);
            const device half4* vr = (const device half4*)(v_base + size_t(ks) * p.v_l_stride + lane * 8u);
            float4 k0 = float4(kr[0]), k1 = float4(kr[1]);
            float4 v0 = float4(vr[0]), v1 = float4(vr[1]);
            float dot = simd_sum(metal::dot(q0, k0) + metal::dot(q1, k1));
            if (has_cap) dot = p.softcap * metal::tanh(dot * inv_cap) * 1.4426950408889634f;
            float m_new = metal::max(m_sg, dot);
            float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp2(m_sg - m_new);
            float w     = metal::exp2(dot - m_new);
            l_sg = l_sg * alpha + w;
            m_sg = m_new;
            o0 = metal::fma(float4(w), v0, o0 * alpha);
            o1 = metal::fma(float4(w), v1, o1 * alpha);
        }
        threadgroup float4* to4 = (threadgroup float4*)(tg_o + sg * HD);
        to4[lane * 2u]      = o0;
        to4[lane * 2u + 1u] = o1;
    } else if (E == 4u) {
        float4 q0 = float4(((const device half4*)(q_ptr + lane * 4u))[0]) * q_mult;
        float4 o0 = float4(0.0f);
        for (uint j = k_lo + sg; j <= k_hi; j += 4u) {
            uint ks = use_ring_mod ? (j % p.rlen) : j;
            float4 k0 = float4(((const device half4*)(k_base + size_t(ks) * p.k_l_stride + lane * 4u))[0]);
            float4 v0 = float4(((const device half4*)(v_base + size_t(ks) * p.v_l_stride + lane * 4u))[0]);
            float dot = simd_sum(metal::dot(q0, k0));
            if (has_cap) dot = p.softcap * metal::tanh(dot * inv_cap) * 1.4426950408889634f;
            float m_new = metal::max(m_sg, dot);
            float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp2(m_sg - m_new);
            float w     = metal::exp2(dot - m_new);
            l_sg = l_sg * alpha + w;
            m_sg = m_new;
            o0 = metal::fma(float4(w), v0, o0 * alpha);
        }
        ((threadgroup float4*)(tg_o + sg * HD))[lane] = o0;
    } else {
        float2 q0 = float2(((const device half2*)(q_ptr + lane * 2u))[0]) * q_mult;
        float2 o0 = float2(0.0f);
        for (uint j = k_lo + sg; j <= k_hi; j += 4u) {
            uint ks = use_ring_mod ? (j % p.rlen) : j;
            float2 k0 = float2(((const device half2*)(k_base + size_t(ks) * p.k_l_stride + lane * 2u))[0]);
            float2 v0 = float2(((const device half2*)(v_base + size_t(ks) * p.v_l_stride + lane * 2u))[0]);
            float dot = simd_sum(metal::dot(q0, k0));
            if (has_cap) dot = p.softcap * metal::tanh(dot * inv_cap) * 1.4426950408889634f;
            float m_new = metal::max(m_sg, dot);
            float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp2(m_sg - m_new);
            float w     = metal::exp2(dot - m_new);
            l_sg = l_sg * alpha + w;
            m_sg = m_new;
            o0 = metal::fma(float2(w), v0, o0 * alpha);
        }
        tg_o[sg * HD + lane * 2u]      = o0.x;
        tg_o[sg * HD + lane * 2u + 1u] = o0.y;
    }

    if (lane == 0u) {
        tg_m[sg] = m_sg;
        tg_l[sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = metal::max(metal::max(tg_m[0], tg_m[1]), metal::max(tg_m[2], tg_m[3]));
    float w0 = (tg_l[0] > 0.0f) ? metal::exp2(tg_m[0] - m_glob) : 0.0f;
    float w1 = (tg_l[1] > 0.0f) ? metal::exp2(tg_m[1] - m_glob) : 0.0f;
    float w2 = (tg_l[2] > 0.0f) ? metal::exp2(tg_m[2] - m_glob) : 0.0f;
    float w3 = (tg_l[3] > 0.0f) ? metal::exp2(tg_m[3] - m_glob) : 0.0f;
    float inv_l = 1.0f / (tg_l[0] * w0 + tg_l[1] * w1 + tg_l[2] * w2 + tg_l[3] * w3);

    device half* dst = Out + size_t(qi) * size_t(p.n_head) * HD + size_t(qh) * HD;
    for (uint c = lid; c < HD; c += 128u) {
        float acc = tg_o[0u * HD + c] * w0 + tg_o[1u * HD + c] * w1
                  + tg_o[2u * HD + c] * w2 + tg_o[3u * HD + c] * w3;
        dst[c] = half(acc * inv_l);
    }
}

template [[host_name("llmoo_prefill_gqa_hd64")]]  [[kernel]] decltype(fd_prefill_gqa_tmpl<64u>)  fd_prefill_gqa_tmpl<64u>;
template [[host_name("llmoo_prefill_gqa_hd128")]] [[kernel]] decltype(fd_prefill_gqa_tmpl<128u>) fd_prefill_gqa_tmpl<128u>;
template [[host_name("llmoo_prefill_gqa_hd256")]] [[kernel]] decltype(fd_prefill_gqa_tmpl<256u>) fd_prefill_gqa_tmpl<256u>;

// ============================================================================
// 17. Direct Metal Multi-Row Vectorized half4 Sandwich Norm & Residual+RMSNorm
//     Register-cached for D <= 4096 (0 DRAM re-reads of branch or x_out!)
//     Replaces 52+ mx::fast::metal_kernel CustomKernel calls per prefill!
// ============================================================================
kernel void llmoo_postnorm_res_prenorm_batch(
    const device half*          x      [[buffer(0)]],
    const device half*          branch [[buffer(1)]],
    const device half*          w_post [[buffer(2)]],
    const device half*          w_pre  [[buffer(3)]],
    device half*                x_out  [[buffer(4)]],
    device half*                h_out  [[buffer(5)]],
    constant FdBatchNormParams& p      [[buffer(6)]],
    uint  tgid                         [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]])
{
    if (tgid >= p.n_rows) return;
    threadgroup float sg_sum_post[4];
    threadgroup float sg_sum_pre[4];
    uint D = p.D;
    size_t row_off = size_t(tgid) * D;

    if (((D & 3u) == 0u) && (D <= 4096u)) {
        uint D4 = D >> 2;
        const device half4* x4  = (const device half4*)(x      + row_off);
        const device half4* br4 = (const device half4*)(branch + row_off);
        const device half4* wp4 = (const device half4*)(w_post);
        const device half4* wn4 = (const device half4*)(w_pre);
        device half4*       xo4 = (device half4*)(x_out + row_off);
        device half4*       ho4 = (device half4*)(h_out + row_off);

        float4 br_reg[8];
        float acc_post = 0.0f;
        uint n_it = 0u;
        for (uint c = lid; c < D4; c += 128u, ++n_it) {
            float4 bv = float4(br4[c]);
            br_reg[n_it] = bv;
            acc_post += metal::dot(bv, bv);
        }
        acc_post = simd_sum(acc_post);
        if (lane == 0u) sg_sum_post[sg] = acc_post;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_post = simd_sum((lane < 4u) ? sg_sum_post[lane] : 0.0f);
        float inv_post = metal::precise::rsqrt(tot_post / float(D) + p.eps);

        float4 x_reg[8];
        float acc_pre = 0.0f;
        uint i = 0u;
        for (uint c = lid; c < D4; c += 128u, ++i) {
            float4 post_v = float4(half4(br_reg[i] * inv_post * float4(wp4[c])));
            half4  xn     = half4(float4(x4[c]) + post_v);
            xo4[c]        = xn;
            float4 xf     = float4(xn);
            x_reg[i]      = xf;
            acc_pre      += metal::dot(xf, xf);
        }
        acc_pre = simd_sum(acc_pre);
        if (lane == 0u) sg_sum_pre[sg] = acc_pre;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_pre = simd_sum((lane < 4u) ? sg_sum_pre[lane] : 0.0f);
        float inv_pre = metal::precise::rsqrt(tot_pre / float(D) + p.eps);

        i = 0u;
        for (uint c = lid; c < D4; c += 128u, ++i) {
            ho4[c] = half4(x_reg[i] * inv_pre * float4(wn4[c]));
        }
        return;
    }

    const device half* xr  = x + row_off;
    const device half* brr = branch + row_off;
    device half*       xor_ = x_out + row_off;
    device half*       hor_ = h_out + row_off;

    float acc_post = 0.0f;
    for (uint c = lid; c < D; c += 128u) {
        float bv = float(brr[c]);
        acc_post += bv * bv;
    }
    acc_post = simd_sum(acc_post);
    if (lane == 0u) sg_sum_post[sg] = acc_post;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_post = simd_sum((lane < 4u) ? sg_sum_post[lane] : 0.0f);
    float inv_post = metal::precise::rsqrt(tot_post / float(D) + p.eps);

    float acc_pre = 0.0f;
    for (uint c = lid; c < D; c += 128u) {
        float post_v = float(half(float(brr[c]) * inv_post * float(w_post[c])));
        half  xn     = half(float(xr[c]) + post_v);
        xor_[c]      = xn;
        float xf     = float(xn);
        acc_pre     += xf * xf;
    }
    acc_pre = simd_sum(acc_pre);
    if (lane == 0u) sg_sum_pre[sg] = acc_pre;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_pre = simd_sum((lane < 4u) ? sg_sum_pre[lane] : 0.0f);
    float inv_pre = metal::precise::rsqrt(tot_pre / float(D) + p.eps);

    for (uint c = lid; c < D; c += 128u) {
        hor_[c] = half(float(xor_[c]) * inv_pre * float(w_pre[c]));
    }
}

kernel void llmoo_res_rmsnorm_batch(
    const device half*          x      [[buffer(0)]],
    const device half*          branch [[buffer(1)]],
    const device half*          w_pre  [[buffer(2)]],
    device half*                x_out  [[buffer(3)]],
    device half*                h_out  [[buffer(4)]],
    constant FdBatchNormParams& p      [[buffer(5)]],
    uint  tgid                         [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]])
{
    if (tgid >= p.n_rows) return;
    threadgroup float sg_sums[4];
    uint D = p.D;
    size_t row_off = size_t(tgid) * D;

    if (((D & 3u) == 0u) && (D <= 4096u)) {
        uint D4 = D >> 2;
        const device half4* x4  = (const device half4*)(x      + row_off);
        const device half4* br4 = (const device half4*)(branch + row_off);
        const device half4* wn4 = (const device half4*)(w_pre);
        device half4*       xo4 = (device half4*)(x_out + row_off);
        device half4*       ho4 = (device half4*)(h_out + row_off);

        float4 x_reg[8];
        float acc = 0.0f;
        uint n_it = 0u;
        for (uint c = lid; c < D4; c += 128u, ++n_it) {
            half4  xn = half4(float4(x4[c]) + float4(br4[c]));
            xo4[c]    = xn;
            float4 xf = float4(xn);
            x_reg[n_it] = xf;
            acc += metal::dot(xf, xf);
        }
        acc = simd_sum(acc);
        if (lane == 0u) sg_sums[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = simd_sum((lane < 4u) ? sg_sums[lane] : 0.0f);
        float inv = metal::precise::rsqrt(tot / float(D) + p.eps);

        uint i = 0u;
        for (uint c = lid; c < D4; c += 128u, ++i) {
            ho4[c] = half4(x_reg[i] * inv * float4(wn4[c]));
        }
        return;
    }

    const device half* xr  = x + row_off;
    const device half* brr = branch + row_off;
    device half*       xor_ = x_out + row_off;
    device half*       hor_ = h_out + row_off;

    float acc = 0.0f;
    for (uint c = lid; c < D; c += 128u) {
        half  xn = half(float(xr[c]) + float(brr[c]));
        xor_[c]  = xn;
        float xf = float(xn);
        acc     += xf * xf;
    }
    acc = simd_sum(acc);
    if (lane == 0u) sg_sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lane < 4u) ? sg_sums[lane] : 0.0f);
    float inv = metal::precise::rsqrt(tot / float(D) + p.eps);

    for (uint c = lid; c < D; c += 128u) {
        hor_[c] = half(float(xor_[c]) * inv * float(w_pre[c]));
    }
}
)METAL";

struct LlmooDirectMetalPipelines {
    MTL::Library*              lib                 = nullptr;
    MTL::ComputePipelineState* embed_scale_norm    = nullptr;
    MTL::ComputePipelineState* qk_rope_kv_gqa_64   = nullptr;
    MTL::ComputePipelineState* qk_rope_kv_gqa_128  = nullptr;
    MTL::ComputePipelineState* qk_rope_kv_gqa_256  = nullptr;
    MTL::ComputePipelineState* postnorm_res_prenorm = nullptr;
    MTL::ComputePipelineState* res_rmsnorm         = nullptr;
    MTL::ComputePipelineState* rmsnorm             = nullptr;
    MTL::ComputePipelineState* logit_softcap       = nullptr;
    MTL::ComputePipelineState* argmax_final        = nullptr;
    MTL::ComputePipelineState* splitk_reduce_f16   = nullptr;
    MTL::ComputePipelineState* prefill_gqa_64      = nullptr;
    MTL::ComputePipelineState* prefill_gqa_128     = nullptr;
    MTL::ComputePipelineState* prefill_gqa_256     = nullptr;
    MTL::ComputePipelineState* postnorm_res_batch  = nullptr;
    MTL::ComputePipelineState* res_rmsnorm_batch   = nullptr;

    mutable std::mutex mtx_;
    mutable std::unordered_map<uint64_t, MTL::ComputePipelineState*> spec_cache_;

    MTL::ComputePipelineState* get_spec(mx::Stream s, const char* base, uint32_t kind_tag, uint32_t fmt, uint32_t aux) const {
        const uint64_t key = (static_cast<uint64_t>(kind_tag) << 16) | (static_cast<uint64_t>(fmt) << 8) | aux;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = spec_cache_.find(key);
            if (it != spec_cache_.end()) return it->second;
        }
        auto& d = mx::metal::device(s.device);
        std::string hname = std::string(base) + "_f" + std::to_string(fmt) + "_a" + std::to_string(aux);
        mx::metal::MTLFCList fc = {
            {&fmt, MTL::DataType::DataTypeUInt, 0},
            {&aux, MTL::DataType::DataTypeUInt, 1}
        };
        MTL::ComputePipelineState* pso = d.get_kernel(base, lib, hname, fc);
        std::lock_guard<std::mutex> lk(mtx_);
        spec_cache_[key] = pso;
        return pso;
    }

    MTL::ComputePipelineState* get_gemv_sk2(mx::Stream s, uint32_t fmt, uint32_t has_bias, uint32_t sq_mode = 0u) const {
        return get_spec(s, (fmt <= 4u) ? "llmoo_fd_gemv_32_sk2" : "llmoo_fd_gemv_256_sk2", 1u, fmt, (sq_mode << 1) | has_bias);
    }
    MTL::ComputePipelineState* get_gemv_nr2(mx::Stream s, uint32_t fmt, uint32_t has_bias, uint32_t sq_mode = 0u) const {
        return get_spec(s, (fmt <= 4u) ? "llmoo_fd_gemv_32_nr2" : "llmoo_fd_gemv_256_nr2", 2u, fmt, (sq_mode << 1) | has_bias);
    }
    MTL::ComputePipelineState* get_gemv_nr4(mx::Stream s, uint32_t fmt, uint32_t has_bias) const {
        return get_spec(s, (fmt <= 4u) ? "llmoo_fd_gemv_32_nr4" : "llmoo_fd_gemv_256_nr4", 3u, fmt, has_bias);
    }
    MTL::ComputePipelineState* get_gateup(mx::Stream s, uint32_t fmt, uint32_t act_mode, uint32_t prologue_mode = 0u) const {
        return get_spec(s, (fmt <= 4u) ? "llmoo_fd_gateup_32" : "llmoo_fd_gateup_256", 4u, fmt, (prologue_mode << 1) | act_mode);
    }
    MTL::ComputePipelineState* get_qkv_32(mx::Stream s, uint32_t fmt, uint32_t het, uint32_t prologue_mode = 0u) const {
        return get_spec(s, "llmoo_fd_qkv_32", 5u, fmt, (prologue_mode << 1) | het);
    }
    MTL::ComputePipelineState* get_lmhead_argmax(mx::Stream s, uint32_t fmt, uint32_t has_bias) const {
        return get_spec(s, (fmt <= 4u) ? "llmoo_fd_lmhead_argmax_32" : "llmoo_fd_lmhead_argmax_256", 6u, fmt, has_bias);
    }
    MTL::ComputePipelineState* get_dequant_f16(mx::Stream s, uint32_t fmt) const {
        return get_spec(s, "llmoo_gguf_dequant_f16_fast", 7u, fmt, 0u);
    }
    MTL::ComputePipelineState* get_qmm_64x64(mx::Stream s, uint32_t fmt, uint32_t has_bias, uint32_t use_bm128 = 0u) const {
        return get_spec(s, "llmoo_gguf_qmm_64x64", 8u, fmt, (use_bm128 << 1) | has_bias);
    }
    MTL::ComputePipelineState* get_qmm_64x32(mx::Stream s, uint32_t fmt, uint32_t has_bias, uint32_t use_bm128 = 0u) const {
        return get_spec(s, "llmoo_gguf_qmm_64x32", 9u, fmt, (use_bm128 << 1) | has_bias);
    }
    MTL::ComputePipelineState* get_gateup_qmm(mx::Stream s, uint32_t fmt, uint32_t act_mode, uint32_t has_bias, uint32_t use_bm128 = 0u) const {
        return get_spec(s, "llmoo_gguf_gateup_qmm", 10u, fmt, (use_bm128 << 3) | ((has_bias & 3u) << 1) | (act_mode & 1u));
    }
    MTL::ComputePipelineState* get_qkv_qmm(mx::Stream s, uint32_t fmt, uint32_t het, uint32_t has_bias, uint32_t use_bm128 = 0u) const {
        return get_spec(s, "llmoo_gguf_qkv_qmm", 11u, fmt, (use_bm128 << 2) | ((has_bias & 1u) << 1) | (het & 1u));
    }
    MTL::ComputePipelineState* get_qmm_64x32_splitk(mx::Stream s, uint32_t fmt) const {
        return get_spec(s, "llmoo_gguf_qmm_64x32_splitk", 12u, fmt, 0u);
    }

    static const LlmooDirectMetalPipelines& get(mx::Stream s) {
        static LlmooDirectMetalPipelines p;
        static std::once_flag once;
        std::call_once(once, [&]() {
            auto& d = mx::metal::device(s.device);
            p.lib = d.get_library("llmoo_fast_decode_v20", []() {
                std::string src;
                src.reserve(128000);
                src += "#include <metal_stdlib>\n#include <metal_simdgroup>\n";
                src += "#if __METAL_VERSION__ >= 400\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n#endif\n";
                src += "using namespace metal;\n";
                src += kGgufMetalHeader;
                src += kLlmooDirectMetalKernels;
                return src;
            });
            p.embed_scale_norm     = d.get_kernel("llmoo_fd_embed_scale_norm", p.lib);
            p.qk_rope_kv_gqa_64    = d.get_kernel("llmoo_fd_qk_rope_kv_gqa_hd64", p.lib);
            p.qk_rope_kv_gqa_128   = d.get_kernel("llmoo_fd_qk_rope_kv_gqa_hd128", p.lib);
            p.qk_rope_kv_gqa_256   = d.get_kernel("llmoo_fd_qk_rope_kv_gqa_hd256", p.lib);
            p.postnorm_res_prenorm = d.get_kernel("llmoo_fd_postnorm_res_prenorm", p.lib);
            p.res_rmsnorm          = d.get_kernel("llmoo_fd_res_rmsnorm", p.lib);
            p.rmsnorm              = d.get_kernel("llmoo_fd_rmsnorm", p.lib);
            p.logit_softcap        = d.get_kernel("llmoo_fd_logit_softcap", p.lib);
            p.argmax_final         = d.get_kernel("llmoo_fd_argmax_final", p.lib);
            p.splitk_reduce_f16    = d.get_kernel("llmoo_splitk_reduce_f16", p.lib);
            p.prefill_gqa_64       = d.get_kernel("llmoo_prefill_gqa_hd64", p.lib);
            p.prefill_gqa_128      = d.get_kernel("llmoo_prefill_gqa_hd128", p.lib);
            p.prefill_gqa_256      = d.get_kernel("llmoo_prefill_gqa_hd256", p.lib);
            p.postnorm_res_batch   = d.get_kernel("llmoo_postnorm_res_prenorm_batch", p.lib);
            p.res_rmsnorm_batch    = d.get_kernel("llmoo_res_rmsnorm_batch", p.lib);
        });
        return p;
    }
};

class LlmooGgufDequantPrimitive final : public mx::Primitive {
public:
    LlmooGgufDequantPrimitive(mx::Stream s, FdDequantParams params)
        : mx::Primitive(s), params_(params) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("LlmooGgufDequantPrimitive is GPU-only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
        const auto& pipes = LlmooDirectMetalPipelines::get(stream());
        auto& enc = mx::metal::get_command_encoder(stream());
        enc.set_compute_pipeline_state(pipes.get_dequant_f16(stream(), params_.fmt));
        enc.set_input_array(inputs[0], 0); // buf0
        enc.set_input_array(inputs[1], 1); // buf1
        enc.set_input_array(inputs[2], 2); // buf2
        enc.set_output_array(out, 3);
        enc.set_bytes(params_, 4);
        const uint32_t gn = (params_.N + 3u) / 4u;
        enc.dispatch_threadgroups(MTL::Size(params_.k_tiles, gn, 1), MTL::Size(128, 1, 1));
    }

    const char* name() const override { return "LlmooGgufDequantF16"; }

private:
    FdDequantParams params_;
};

class LlmooGgufQmmPrimitive final : public mx::Primitive {
public:
    LlmooGgufQmmPrimitive(mx::Stream s, FdQmmParams params, uint32_t splitk_override = 0u)
        : mx::Primitive(s), params_(params), splitk_override_(splitk_override) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("LlmooGgufQmmPrimitive is GPU-only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
        const auto& pipes = LlmooDirectMetalPipelines::get(stream());
        auto& enc = mx::metal::get_command_encoder(stream());
        const bool use_64x32 = (params_.N <= 2048u);
        if (use_64x32) {
            uint32_t n_splits = 1u;
            if (splitk_override_ > 0u) {
                n_splits = splitk_override_;
            } else if (params_.K >= 2048u && params_.M >= 32u && params_.M <= 256u && (params_.K % 64u == 0u)) {
                n_splits = 4u;
            }
            const uint32_t total_k_tiles = params_.K / 64u;
            if (n_splits > 1u && total_k_tiles >= n_splits * 2u) {
                const uint32_t tiles_per_split = (total_k_tiles + n_splits - 1u) / n_splits;
                const uint32_t k_per_split     = tiles_per_split * 64u;
                const uint32_t eff_splits      = (params_.K + k_per_split - 1u) / k_per_split;
                mx::array partial(
                    {static_cast<int>(eff_splits), static_cast<int>(params_.M), static_cast<int>(params_.N)},
                    mx::float32, nullptr, {});
                partial.set_data(mx::allocator::malloc(partial.nbytes()));
                enc.add_temporary(partial);

                FdQmmSplitKParams skp{
                    params_.fmt, params_.M, params_.N, params_.K, k_per_split, eff_splits
                };
                enc.set_compute_pipeline_state(pipes.get_qmm_64x32_splitk(stream(), params_.fmt));
                enc.set_input_array(inputs[0], 0);
                enc.set_input_array(inputs[1], 1);
                enc.set_input_array(inputs[2], 2);
                enc.set_input_array(inputs[3], 3);
                enc.set_output_array(partial, 4);
                enc.set_bytes(skp, 5);
                const uint32_t gn = (params_.N + 31u) / 32u;
                const uint32_t gm = (params_.M + 63u) / 64u;
                enc.dispatch_threadgroups(MTL::Size(gn, gm, eff_splits), MTL::Size(128, 1, 1));

                FdSplitKReduceParams rp{params_.M, params_.N, eff_splits, params_.has_bias};
                enc.set_compute_pipeline_state(pipes.splitk_reduce_f16);
                enc.set_input_array(partial, 0);
                enc.set_input_array(inputs[4], 1);
                enc.set_output_array(out, 2);
                enc.set_bytes(rp, 3);
                const uint32_t total = params_.M * params_.N;
                enc.dispatch_threads(MTL::Size(total, 1, 1), MTL::Size(256, 1, 1));
                return;
            }

            const uint32_t use_bm128 = (params_.pad0 != 0u)
                                           ? (params_.pad0 == 2u ? 1u : 0u)
                                           : ((params_.M > 128u && params_.N >= 1024u) ? 1u : 0u);
            enc.set_compute_pipeline_state(pipes.get_qmm_64x32(stream(), params_.fmt, params_.has_bias, use_bm128));
            enc.set_input_array(inputs[0], 0);
            enc.set_input_array(inputs[1], 1);
            enc.set_input_array(inputs[2], 2);
            enc.set_input_array(inputs[3], 3);
            enc.set_input_array(inputs[4], 4);
            enc.set_output_array(out, 5);
            enc.set_bytes(params_, 6);
            const uint32_t gn = (params_.N + 31u) / 32u;
            const uint32_t gm = use_bm128 ? ((params_.M + 127u) / 128u) : ((params_.M + 63u) / 64u);
            enc.dispatch_threadgroups(MTL::Size(gn, gm, 1), MTL::Size(128, 1, 1));
        } else {
            const uint32_t use_bm128 = (params_.pad0 != 0u)
                                           ? (params_.pad0 == 2u ? 1u : 0u)
                                           : ((params_.M > 128u && params_.N >= 2560u) ? 1u : 0u);
            enc.set_compute_pipeline_state(pipes.get_qmm_64x64(stream(), params_.fmt, params_.has_bias, use_bm128));
            enc.set_input_array(inputs[0], 0);
            enc.set_input_array(inputs[1], 1);
            enc.set_input_array(inputs[2], 2);
            enc.set_input_array(inputs[3], 3);
            enc.set_input_array(inputs[4], 4);
            enc.set_output_array(out, 5);
            enc.set_bytes(params_, 6);
            const uint32_t gn = (params_.N + 63u) / 64u;
            const uint32_t gm = use_bm128 ? ((params_.M + 127u) / 128u) : ((params_.M + 63u) / 64u);
            enc.dispatch_threadgroups(MTL::Size(gn, gm, 1), MTL::Size(128, 1, 1));
        }
    }

    const char* name() const override { return "LlmooGgufQmm64x64"; }

private:
    FdQmmParams params_;
    uint32_t    splitk_override_ = 0u;
};

class LlmooGgufGateUpQmmPrimitive final : public mx::Primitive {
public:
    LlmooGgufGateUpQmmPrimitive(mx::Stream s, FdGateUpQmmParams params, uint32_t bm128_override = 0u)
        : mx::Primitive(s), params_(params), bm128_override_(bm128_override) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("LlmooGgufGateUpQmmPrimitive is GPU-only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
        const auto& pipes = LlmooDirectMetalPipelines::get(stream());
        auto& enc = mx::metal::get_command_encoder(stream());
        const uint32_t use_bm128 = (bm128_override_ != 0u)
                                       ? (bm128_override_ == 2u ? 1u : 0u)
                                       : ((params_.M > 128u && params_.N >= 1280u) ? 1u : 0u);
        enc.set_compute_pipeline_state(
            pipes.get_gateup_qmm(stream(), params_.fmt, params_.act_mode, params_.has_bias, use_bm128));
        enc.set_input_array(inputs[0], 0); // X
        enc.set_input_array(inputs[1], 1); // g_buf0
        enc.set_input_array(inputs[2], 2); // g_buf1
        enc.set_input_array(inputs[3], 3); // g_buf2
        enc.set_input_array(inputs[4], 4); // u_buf0
        enc.set_input_array(inputs[5], 5); // u_buf1
        enc.set_input_array(inputs[6], 6); // u_buf2
        enc.set_input_array(inputs[7], 7); // gate_b
        enc.set_input_array(inputs[8], 8); // up_b
        enc.set_output_array(out, 9);
        enc.set_bytes(params_, 10);
        const uint32_t gn = (params_.N + 31u) / 32u;
        const uint32_t gm = use_bm128 ? ((params_.M + 127u) / 128u) : ((params_.M + 63u) / 64u);
        enc.dispatch_threadgroups(MTL::Size(gn, gm, 1), MTL::Size(128, 1, 1));
    }

    const char* name() const override { return "LlmooGgufGateUpQmm"; }

private:
    FdGateUpQmmParams params_;
    uint32_t          bm128_override_ = 0u;
};

class LlmooGgufQkvQmmPrimitive final : public mx::Primitive {
public:
    LlmooGgufQkvQmmPrimitive(mx::Stream s, FdQkvQmmParams params, uint32_t bm128_override = 0u)
        : mx::Primitive(s), params_(params), bm128_override_(bm128_override) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("LlmooGgufQkvQmmPrimitive is GPU-only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        for (size_t i = 0; i < 3; ++i) {
            outputs[i].set_data(mx::allocator::malloc(outputs[i].nbytes()));
        }
        const auto& pipes = LlmooDirectMetalPipelines::get(stream());
        auto& enc = mx::metal::get_command_encoder(stream());
        const uint32_t n_tot = params_.n_q + params_.n_k + params_.n_v;
        const uint32_t use_bm128 = (bm128_override_ != 0u)
                                       ? (bm128_override_ == 2u ? 1u : 0u)
                                       : ((params_.M > 128u && n_tot >= 1024u) ? 1u : 0u);
        enc.set_compute_pipeline_state(
            pipes.get_qkv_qmm(stream(), params_.fmt, params_.het_q50_q80, params_.has_bias, use_bm128));
        enc.set_input_array(inputs[0], 0); // X
        enc.set_input_array(inputs[1], 1); // qk0
        enc.set_input_array(inputs[2], 2); // qk1
        enc.set_input_array(inputs[3], 3); // qk2
        enc.set_input_array(inputs[4], 4); // v0
        enc.set_input_array(inputs[5], 5); // v1
        enc.set_input_array(inputs[6], 6); // bias
        enc.set_output_array(outputs[0], 7); // Y_q
        enc.set_output_array(outputs[1], 8); // Y_k
        enc.set_output_array(outputs[2], 9); // Y_v
        enc.set_bytes(params_, 10);
        const uint32_t gn = (n_tot + 31u) / 32u;
        const uint32_t gm = use_bm128 ? ((params_.M + 127u) / 128u) : ((params_.M + 63u) / 64u);
        enc.dispatch_threadgroups(MTL::Size(gn, gm, 1), MTL::Size(128, 1, 1));
    }

    const char* name() const override { return "LlmooGgufQkvQmm"; }

private:
    FdQkvQmmParams params_;
    uint32_t       bm128_override_ = 0u;
};

class LlmooPrefillGqaPrimitive final : public mx::Primitive {
public:
    LlmooPrefillGqaPrimitive(mx::Stream s, FdPrefillGqaParams params, uint32_t head_dim)
        : mx::Primitive(s), params_(params), head_dim_(head_dim) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("LlmooPrefillGqaPrimitive is GPU-only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
        const auto& pipes = LlmooDirectMetalPipelines::get(stream());
        auto& enc = mx::metal::get_command_encoder(stream());
        // Read actual post-eval strides directly from realized inputs (slice/transpose views!)
        FdPrefillGqaParams p = params_;
        p.q_h_stride = static_cast<uint32_t>(inputs[0].strides(1));
        p.k_h_stride = static_cast<uint32_t>(inputs[1].strides(1));
        p.v_h_stride = static_cast<uint32_t>(inputs[2].strides(1));
        p.q_l_stride = static_cast<uint32_t>(inputs[0].strides(2));
        p.k_l_stride = static_cast<uint32_t>(inputs[1].strides(2));
        p.v_l_stride = static_cast<uint32_t>(inputs[2].strides(2));
        MTL::ComputePipelineState* pso = (head_dim_ == 256u)
                                             ? pipes.prefill_gqa_256
                                             : ((head_dim_ == 128u) ? pipes.prefill_gqa_128 : pipes.prefill_gqa_64);
        enc.set_compute_pipeline_state(pso);
        enc.set_input_array(inputs[0], 0); // Q
        enc.set_input_array(inputs[1], 1); // K
        enc.set_input_array(inputs[2], 2); // V
        enc.set_output_array(out, 3);
        enc.set_bytes(p, 4);
        enc.dispatch_threadgroups(MTL::Size(p.L_q, p.n_head, 1), MTL::Size(128, 1, 1));
    }

    const char* name() const override { return "LlmooPrefillGqa"; }

private:
    FdPrefillGqaParams params_;
    uint32_t           head_dim_ = 128u;
};

class LlmooBatchNormPrimitive final : public mx::Primitive {
public:
    LlmooBatchNormPrimitive(mx::Stream s, FdBatchNormParams params, bool is_sandwich)
        : mx::Primitive(s), params_(params), is_sandwich_(is_sandwich) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("LlmooBatchNormPrimitive is GPU-only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
        outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
        const auto& pipes = LlmooDirectMetalPipelines::get(stream());
        auto& enc = mx::metal::get_command_encoder(stream());
        if (is_sandwich_) {
            enc.set_compute_pipeline_state(pipes.postnorm_res_batch);
            enc.set_input_array(inputs[0], 0);  // x
            enc.set_input_array(inputs[1], 1);  // branch
            enc.set_input_array(inputs[2], 2);  // w_post
            enc.set_input_array(inputs[3], 3);  // w_pre
            enc.set_output_array(outputs[0], 4); // x_out
            enc.set_output_array(outputs[1], 5); // h_out
            enc.set_bytes(params_, 6);
        } else {
            enc.set_compute_pipeline_state(pipes.res_rmsnorm_batch);
            enc.set_input_array(inputs[0], 0);  // x
            enc.set_input_array(inputs[1], 1);  // branch
            enc.set_input_array(inputs[2], 2);  // w_pre
            enc.set_output_array(outputs[0], 3); // x_out
            enc.set_output_array(outputs[1], 4); // h_out
            enc.set_bytes(params_, 5);
        }
        enc.dispatch_threadgroups(MTL::Size(params_.n_rows, 1, 1), MTL::Size(128, 1, 1));
    }

    const char* name() const override { return is_sandwich_ ? "LlmooPostNormResPreNormBatch" : "LlmooResRmsNormBatch"; }

private:
    FdBatchNormParams params_;
    bool              is_sandwich_ = true;
};

// Direct Single-Command-Encoder L=1 Decode Primitive: encodes ALL layers + LMHead in ONE MTLComputeCommandEncoder!
enum class FdOpKind : uint8_t {
    EmbedScaleNorm,
    RmsNorm,
    QKV32,
    QKNormRopeKVGQA,
    Linear,
    PostNormResPreNorm,
    ResRmsNorm,
    GateUp,
    LMHeadArgmax,
    LogitSoftcap,
};

struct FdCompiledOp {
    FdOpKind                   kind          = FdOpKind::Linear;
    MTL::ComputePipelineState* pso           = nullptr;
    MTL::ComputePipelineState* pso_alt       = nullptr; // full-logits PSO for LMHeadArgmax
    uint32_t                   use_sk2       = 0;
    uint32_t                   sq_mode       = 0;       // 0=none, 1=ResRmsNorm epilogue, 2=PostNormResPreNorm epilogue
    uint32_t                   prologue_mode = 0;       // 0=none, 1=ResRmsNorm prologue, 2=PostNormResPreNorm prologue
    uint32_t                   n_sq          = 0;
    int                        in0           = -1;
    int                        in1           = -1;
    int                        out0          = -1;
    int                        out1          = -1;
    int                        out2          = -1;
    int                        x_res_in      = -1;
    int                        x_res_out     = -1;
    const mx::array*           w0            = nullptr;
    const mx::array*           w1            = nullptr;
    const mx::array*           w2            = nullptr;
    const mx::array*           w3            = nullptr;
    const mx::array*           w4            = nullptr;
    const mx::array*           w5            = nullptr;
    const mx::array*           w_post        = nullptr;
    const mx::array*           w_pre         = nullptr;
    const mx::array*           bias          = nullptr;
    const mx::array*           inv_freq      = nullptr;
    mx::array*                 kv_layer_ptr  = nullptr;
    uint32_t                   fmt           = 0;
    uint32_t                   K             = 0;
    uint32_t                   N             = 0;
    uint32_t                   n_q           = 0;
    uint32_t                   n_k           = 0;
    uint32_t                   n_v           = 0;
    uint32_t                   act_mode      = 0;
    uint32_t                   het_q50_q80   = 0;
    uint32_t                   n_head        = 0;
    uint32_t                   n_kv          = 0;
    uint32_t                   head_dim      = 0;
    uint32_t                   rope_dim      = 0;
    uint32_t                   has_qk_norm   = 0;
    uint32_t                   interleaved   = 0;
    uint32_t                   is_ring       = 0;
    uint32_t                   ring_len      = 0;
    float                      scale         = 1.0f;
    float                      eps           = 1e-6f;
    float                      softcap       = 0.0f;
};

struct FdGraphState {
    std::vector<FdCompiledOp> ops;
    std::vector<mx::array>    slot_bufs; // indexed by slot id
    mx::array                 part_val = mx::array(0.0f);
    mx::array                 part_idx = mx::array(0u);
    mx::array                 part_sq  = mx::array(0.0f);
    const mx::array*          dummy_f16 = nullptr;
    int                       logits_slot_id = -1;
    NS::SharedPtr<MTL::Event> sync_ev;
    uint64_t                  sync_val = 0;
};

class LlmooFastDecodePrimitive final : public mx::Primitive {
public:
    LlmooFastDecodePrimitive(mx::Stream s, std::shared_ptr<FdGraphState> state, uint32_t pos, bool greedy)
        : mx::Primitive(s), state_(std::move(state)), pos_(pos), greedy_(greedy) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("LlmooFastDecodePrimitive is GPU-only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));

        const auto& pipes = LlmooDirectMetalPipelines::get(stream());
        auto& enc = mx::metal::get_command_encoder(stream());
        const mx::array& tok_ids = inputs[0];
        const mx::array& dummy   = *state_->dummy_f16;
        auto& bufs               = state_->slot_bufs;

        const bool use_raw_enc = greedy_ &&
                                 state_->ops.size() >= 3 && state_->sync_ev.get() != nullptr &&
                                 state_->ops.front().kind == FdOpKind::EmbedScaleNorm &&
                                 (state_->ops.back().kind == FdOpKind::LMHeadArgmax ||
                                  (state_->ops.size() >= 4 && state_->ops.back().kind == FdOpKind::LogitSoftcap &&
                                   state_->ops[state_->ops.size() - 2].kind == FdOpKind::LMHeadArgmax));

        if (use_raw_enc) {
            // 1. Op 0 (EmbedScaleNorm) on MLX CommandEncoder so MLX waits on prior token & prefill fences!
            {
                const auto& op = state_->ops[0];
                FdEmbedParams ep{op.fmt, op.K, (op.out1 >= 0) ? 1u : 0u, 0u, op.scale, op.eps};
                enc.set_compute_pipeline_state(op.pso);
                enc.set_input_array(tok_ids, 0);
                enc.set_input_array(*op.w0, 1);
                enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                enc.set_input_array(op.w3 ? *op.w3 : dummy, 4);
                enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 5);
                enc.set_output_array((op.out1 >= 0) ? bufs[static_cast<size_t>(op.out1)] : bufs[static_cast<size_t>(op.out0)], 6);
                enc.set_bytes(ep, 7);
                enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
            }
            enc.end_encoding(/*wait_in_flight=*/true);

            MTL::CommandBuffer* cb = enc.get_command_buffer();
            const uint64_t ev1 = ++state_->sync_val;
            cb->encodeSignalEvent(state_->sync_ev.get(), ev1);
            cb->encodeWait(state_->sync_ev.get(), ev1);

            MTL::ComputeCommandEncoder* renc = cb->computeCommandEncoder(MTL::DispatchTypeSerial);

            auto set_buf = [&](const mx::array& a, NS::UInteger idx) {
                renc->setBuffer(static_cast<const MTL::Buffer*>(a.buffer().ptr()), a.offset(), idx);
            };

            uint32_t final_n_tg = 1u;
            for (size_t oi = 1; oi < state_->ops.size(); ++oi) {
                const auto& op = state_->ops[oi];
                if (op.kind == FdOpKind::LogitSoftcap) continue;
                switch (op.kind) {
                    case FdOpKind::RmsNorm: {
                        FdNormParams np{op.K, 0u, op.eps, 0.0f};
                        renc->setComputePipelineState(op.pso);
                        set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                        set_buf(*op.w0, 1);
                        set_buf(bufs[static_cast<size_t>(op.out0)], 2);
                        renc->setBytes(&np, sizeof(np), 3);
                        renc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                        break;
                    }
                    case FdOpKind::QKV32: {
                        FdGemvParams gp{op.fmt, op.K, op.n_q + op.n_k + op.n_v,
                                        op.bias ? 1u : 0u, 8u, 0u, op.n_q, op.n_k, op.n_v, op.het_q50_q80,
                                        op.n_sq, op.eps};
                        renc->setComputePipelineState(op.pso);
                        set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                        set_buf(*op.w0, 1);
                        set_buf(op.w1 ? *op.w1 : dummy, 2);
                        set_buf(op.w2 ? *op.w2 : dummy, 3);
                        set_buf(op.w3 ? *op.w3 : *op.w0, 4);
                        set_buf(op.w4 ? *op.w4 : (op.w1 ? *op.w1 : dummy), 5);
                        set_buf(op.bias ? *op.bias : dummy, 6);
                        set_buf((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 7);
                        set_buf((op.prologue_mode == 2u) ? *op.w_post : dummy, 8);
                        set_buf((op.prologue_mode != 0u) ? *op.w_pre : dummy, 9);
                        set_buf((op.prologue_mode != 0u) ? state_->part_sq : dummy, 10);
                        set_buf((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_out)] : dummy, 11);
                        set_buf(bufs[static_cast<size_t>(op.out0)], 12);
                        set_buf(bufs[static_cast<size_t>(op.out1)], 13);
                        set_buf(bufs[static_cast<size_t>(op.out2)], 14);
                        renc->setBytes(&gp, sizeof(gp), 15);
                        renc->dispatchThreadgroups(MTL::Size((gp.N + 7u) / 8u, 1, 1), MTL::Size(128, 1, 1));
                        break;
                    }
                    case FdOpKind::QKNormRopeKVGQA: {
                        mx::array& kv_arr = *op.kv_layer_ptr;
                        FdAttnParams ap{
                            op.n_head, op.n_kv, std::max(1u, op.n_head / std::max(1u, op.n_kv)),
                            op.rope_dim, op.has_qk_norm, op.interleaved, op.is_ring, op.ring_len,
                            static_cast<uint32_t>(kv_arr.shape(2)), pos_, op.eps, op.scale
                        };
                        renc->setComputePipelineState(op.pso);
                        set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                        set_buf(bufs[static_cast<size_t>(op.in1)], 1);
                        set_buf(bufs[static_cast<size_t>(op.out1)], 2);
                        set_buf(op.w0 ? *op.w0 : dummy, 3);
                        set_buf(op.w1 ? *op.w1 : dummy, 4);
                        set_buf(*op.inv_freq, 5);
                        set_buf(kv_arr, 6);
                        set_buf(bufs[static_cast<size_t>(op.out0)], 7);
                        renc->setBytes(&ap, sizeof(ap), 8);
                        renc->dispatchThreadgroups(MTL::Size(op.n_head, 1, 1), MTL::Size(256, 1, 1));
                        break;
                    }
                    case FdOpKind::Linear: {
                        mx::array& y_dst = bufs[static_cast<size_t>(op.out0)];
                        const bool is_32 = (op.fmt <= 4u);
                        FdGemvParams gp{op.fmt, op.K, op.N, op.bias ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f};
                        renc->setComputePipelineState(op.pso);
                        if (op.use_sk2 == 1u) {
                            if (is_32) {
                                set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                                set_buf(*op.w0, 1);
                                set_buf(op.w1 ? *op.w1 : dummy, 2);
                                set_buf(op.w2 ? *op.w2 : dummy, 3);
                                set_buf(op.bias ? *op.bias : dummy, 4);
                                set_buf((op.sq_mode != 0u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 5);
                                set_buf((op.sq_mode == 2u) ? *op.w_post : dummy, 6);
                                set_buf(y_dst, 7);
                                set_buf((op.sq_mode != 0u) ? state_->part_sq : dummy, 8);
                                renc->setBytes(&gp, sizeof(gp), 9);
                            } else {
                                set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                                set_buf(*op.w0, 1);
                                set_buf(op.w1 ? *op.w1 : dummy, 2);
                                set_buf(op.bias ? *op.bias : dummy, 3);
                                set_buf((op.sq_mode != 0u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 4);
                                set_buf((op.sq_mode == 2u) ? *op.w_post : dummy, 5);
                                set_buf(y_dst, 6);
                                set_buf((op.sq_mode != 0u) ? state_->part_sq : dummy, 7);
                                renc->setBytes(&gp, sizeof(gp), 8);
                            }
                            renc->dispatchThreadgroups(MTL::Size((op.N + 7u) / 8u, 1, 1), MTL::Size(256, 1, 1));
                        } else if (op.N <= 2048u) {
                            if (is_32) {
                                set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                                set_buf(*op.w0, 1);
                                set_buf(op.w1 ? *op.w1 : dummy, 2);
                                set_buf(op.w2 ? *op.w2 : dummy, 3);
                                set_buf(op.bias ? *op.bias : dummy, 4);
                                set_buf((op.sq_mode != 0u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 5);
                                set_buf((op.sq_mode == 2u) ? *op.w_post : dummy, 6);
                                set_buf(y_dst, 7);
                                set_buf((op.sq_mode != 0u) ? state_->part_sq : dummy, 8);
                                renc->setBytes(&gp, sizeof(gp), 9);
                            } else {
                                set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                                set_buf(*op.w0, 1);
                                set_buf(op.w1 ? *op.w1 : dummy, 2);
                                set_buf(op.bias ? *op.bias : dummy, 3);
                                set_buf((op.sq_mode != 0u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 4);
                                set_buf((op.sq_mode == 2u) ? *op.w_post : dummy, 5);
                                set_buf(y_dst, 6);
                                set_buf((op.sq_mode != 0u) ? state_->part_sq : dummy, 7);
                                renc->setBytes(&gp, sizeof(gp), 8);
                            }
                            renc->dispatchThreadgroups(MTL::Size((op.N + 3u) / 4u, 1, 1), MTL::Size(64, 1, 1));
                        } else {
                            if (is_32) {
                                set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                                set_buf(*op.w0, 1);
                                set_buf(op.w1 ? *op.w1 : dummy, 2);
                                set_buf(op.w2 ? *op.w2 : dummy, 3);
                                set_buf(op.bias ? *op.bias : dummy, 4);
                                set_buf(y_dst, 5);
                                renc->setBytes(&gp, sizeof(gp), 6);
                            } else {
                                set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                                set_buf(*op.w0, 1);
                                set_buf(op.w1 ? *op.w1 : dummy, 2);
                                set_buf(op.bias ? *op.bias : dummy, 3);
                                set_buf(y_dst, 4);
                                renc->setBytes(&gp, sizeof(gp), 5);
                            }
                            renc->dispatchThreadgroups(MTL::Size((op.N + 7u) / 8u, 1, 1), MTL::Size(64, 1, 1));
                        }
                        break;
                    }
                    case FdOpKind::PostNormResPreNorm: {
                        FdNormParams np{op.K, 0u, op.eps, 0.0f};
                        renc->setComputePipelineState(op.pso);
                        set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                        set_buf(bufs[static_cast<size_t>(op.in1)], 1);
                        set_buf(*op.w0, 2);
                        set_buf(*op.w1, 3);
                        set_buf(bufs[static_cast<size_t>(op.out0)], 4);
                        set_buf(bufs[static_cast<size_t>(op.out1)], 5);
                        renc->setBytes(&np, sizeof(np), 6);
                        renc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                        break;
                    }
                    case FdOpKind::ResRmsNorm: {
                        FdNormParams np{op.K, 0u, op.eps, 0.0f};
                        renc->setComputePipelineState(op.pso);
                        set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                        set_buf(bufs[static_cast<size_t>(op.in1)], 1);
                        set_buf(*op.w0, 2);
                        set_buf(bufs[static_cast<size_t>(op.out0)], 3);
                        set_buf(bufs[static_cast<size_t>(op.out1)], 4);
                        renc->setBytes(&np, sizeof(np), 5);
                        renc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                        break;
                    }
                    case FdOpKind::GateUp: {
                        const bool is_32 = (op.fmt <= 4u);
                        const uint32_t n_tg = (op.N + 7u) / 8u;
                        FdGemvParams gp{op.fmt, op.K, op.N, 0u, 8u, op.act_mode, 0u, 0u, 0u, 0u, op.n_sq, op.eps};
                        renc->setComputePipelineState(op.pso);
                        if (is_32) {
                            set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                            set_buf(*op.w0, 1);
                            set_buf(op.w1 ? *op.w1 : dummy, 2);
                            set_buf(op.w2 ? *op.w2 : dummy, 3);
                            set_buf(*op.w3, 4);
                            set_buf(op.w4 ? *op.w4 : dummy, 5);
                            set_buf(op.w5 ? *op.w5 : dummy, 6);
                            set_buf((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 7);
                            set_buf((op.prologue_mode == 2u) ? *op.w_post : dummy, 8);
                            set_buf((op.prologue_mode != 0u) ? *op.w_pre : dummy, 9);
                            set_buf((op.prologue_mode != 0u) ? state_->part_sq : dummy, 10);
                            set_buf((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_out)] : dummy, 11);
                            set_buf(bufs[static_cast<size_t>(op.out0)], 12);
                            renc->setBytes(&gp, sizeof(gp), 13);
                        } else {
                            set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                            set_buf(*op.w0, 1);
                            set_buf(op.w1 ? *op.w1 : dummy, 2);
                            set_buf(*op.w3, 3);
                            set_buf(op.w4 ? *op.w4 : dummy, 4);
                            set_buf((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 5);
                            set_buf((op.prologue_mode == 2u) ? *op.w_post : dummy, 6);
                            set_buf((op.prologue_mode != 0u) ? *op.w_pre : dummy, 7);
                            set_buf((op.prologue_mode != 0u) ? state_->part_sq : dummy, 8);
                            set_buf((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_out)] : dummy, 9);
                            set_buf(bufs[static_cast<size_t>(op.out0)], 10);
                            renc->setBytes(&gp, sizeof(gp), 11);
                        }
                        renc->dispatchThreadgroups(MTL::Size(n_tg, 1, 1), MTL::Size(128, 1, 1));
                        break;
                    }
                    case FdOpKind::LMHeadArgmax: {
                        const uint32_t rows_per_tg = (op.N >= 16384u) ? 32u : 16u;
                        final_n_tg = (op.N + rows_per_tg - 1u) / rows_per_tg;
                        FdGemvParams gp{op.fmt, op.K, op.N, op.bias ? 1u : 0u, rows_per_tg, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f};
                        renc->setComputePipelineState(op.pso);
                        if (op.fmt <= 4u) {
                            set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                            set_buf(*op.w0, 1);
                            set_buf(op.w1 ? *op.w1 : dummy, 2);
                            set_buf(op.w2 ? *op.w2 : dummy, 3);
                            set_buf(op.bias ? *op.bias : dummy, 4);
                            set_buf(state_->part_val, 5);
                            set_buf(state_->part_idx, 6);
                            renc->setBytes(&gp, sizeof(gp), 7);
                        } else {
                            set_buf(bufs[static_cast<size_t>(op.in0)], 0);
                            set_buf(*op.w0, 1);
                            set_buf(op.w1 ? *op.w1 : dummy, 2);
                            set_buf(op.bias ? *op.bias : dummy, 3);
                            set_buf(state_->part_val, 4);
                            set_buf(state_->part_idx, 5);
                            renc->setBytes(&gp, sizeof(gp), 6);
                        }
                        renc->dispatchThreadgroups(MTL::Size(final_n_tg, 1, 1), MTL::Size(64, 1, 1));
                        break;
                    }
                    default: break;
                }
            }
            renc->endEncoding();

            const uint64_t ev2 = ++state_->sync_val;
            cb->encodeSignalEvent(state_->sync_ev.get(), ev2);
            cb->encodeWait(state_->sync_ev.get(), ev2);

            // Final argmax_final on MLX CommandEncoder so MLX tracks `out` and KV outputs via its fence!
            enc.set_compute_pipeline_state(pipes.argmax_final);
            enc.set_input_array(state_->part_val, 0);
            enc.set_input_array(state_->part_idx, 1);
            enc.set_output_array(out, 2);
            enc.set_bytes(final_n_tg, 3);
            for (const auto& op : state_->ops) {
                if (op.kind == FdOpKind::QKNormRopeKVGQA && op.kv_layer_ptr) {
                    enc.register_output_array(*op.kv_layer_ptr);
                }
            }
            enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
            return;
        }

        for (const auto& op : state_->ops) {
            switch (op.kind) {
                case FdOpKind::EmbedScaleNorm: {
                    FdEmbedParams ep{op.fmt, op.K, (op.out1 >= 0) ? 1u : 0u, 0u, op.scale, op.eps};
                    enc.set_compute_pipeline_state(op.pso);
                    enc.set_input_array(tok_ids, 0);
                    enc.set_input_array(*op.w0, 1);
                    enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                    enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                    enc.set_input_array(op.w3 ? *op.w3 : dummy, 4);
                    enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 5);
                    enc.set_output_array((op.out1 >= 0) ? bufs[static_cast<size_t>(op.out1)] : bufs[static_cast<size_t>(op.out0)], 6);
                    enc.set_bytes(ep, 7);
                    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                    break;
                }
                case FdOpKind::RmsNorm: {
                    FdNormParams np{op.K, 0u, op.eps, 0.0f};
                    enc.set_compute_pipeline_state(op.pso);
                    enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                    enc.set_input_array(*op.w0, 1);
                    enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 2);
                    enc.set_bytes(np, 3);
                    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                    break;
                }
                case FdOpKind::QKV32: {
                    FdGemvParams gp{op.fmt, op.K, op.n_q + op.n_k + op.n_v,
                                    op.bias ? 1u : 0u, 8u, 0u, op.n_q, op.n_k, op.n_v, op.het_q50_q80,
                                    op.n_sq, op.eps};
                    enc.set_compute_pipeline_state(op.pso);
                    enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                    enc.set_input_array(*op.w0, 1);
                    enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                    enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                    enc.set_input_array(op.w3 ? *op.w3 : *op.w0, 4);
                    enc.set_input_array(op.w4 ? *op.w4 : (op.w1 ? *op.w1 : dummy), 5);
                    enc.set_input_array(op.bias ? *op.bias : dummy, 6);
                    enc.set_input_array((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 7);
                    enc.set_input_array((op.prologue_mode == 2u) ? *op.w_post : dummy, 8);
                    enc.set_input_array((op.prologue_mode != 0u) ? *op.w_pre : dummy, 9);
                    enc.set_input_array((op.prologue_mode != 0u) ? state_->part_sq : dummy, 10);
                    if (op.prologue_mode == 2u) {
                        enc.set_output_array(bufs[static_cast<size_t>(op.x_res_out)], 11);
                    } else {
                        enc.set_input_array(dummy, 11);
                    }
                    enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 12);
                    enc.set_output_array(bufs[static_cast<size_t>(op.out1)], 13);
                    enc.set_output_array(bufs[static_cast<size_t>(op.out2)], 14);
                    enc.set_bytes(gp, 15);
                    enc.dispatch_threadgroups(MTL::Size((gp.N + 7u) / 8u, 1, 1), MTL::Size(128, 1, 1));
                    break;
                }
                case FdOpKind::QKNormRopeKVGQA: {
                    mx::array& kv_arr = *op.kv_layer_ptr;
                    FdAttnParams ap{
                        op.n_head, op.n_kv, std::max(1u, op.n_head / std::max(1u, op.n_kv)),
                        op.rope_dim, op.has_qk_norm, op.interleaved, op.is_ring, op.ring_len,
                        static_cast<uint32_t>(kv_arr.shape(2)), pos_, op.eps, op.scale
                    };
                    enc.set_compute_pipeline_state(op.pso);
                    enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                    enc.set_input_array(bufs[static_cast<size_t>(op.in1)], 1);
                    enc.set_input_array(bufs[static_cast<size_t>(op.out1)], 2);
                    enc.set_input_array(op.w0 ? *op.w0 : dummy, 3);
                    enc.set_input_array(op.w1 ? *op.w1 : dummy, 4);
                    enc.set_input_array(*op.inv_freq, 5);
                    enc.set_output_array(kv_arr, 6);
                    enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 7);
                    enc.set_bytes(ap, 8);
                    enc.dispatch_threadgroups(MTL::Size(op.n_head, 1, 1), MTL::Size(256, 1, 1));
                    break;
                }
                case FdOpKind::Linear: {
                    const bool is_final_logits = (!greedy_ && op.out0 == state_->logits_slot_id);
                    mx::array& y_dst = is_final_logits ? out : bufs[static_cast<size_t>(op.out0)];
                    const bool is_32 = (op.fmt <= 4u);
                    FdGemvParams gp{op.fmt, op.K, op.N, op.bias ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f};
                    enc.set_compute_pipeline_state(op.pso);
                    if (op.use_sk2 == 1u) {
                        if (is_32) {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 4);
                            enc.set_input_array((op.sq_mode != 0u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 5);
                            enc.set_input_array((op.sq_mode == 2u) ? *op.w_post : dummy, 6);
                            enc.set_output_array(y_dst, 7);
                            if (op.sq_mode != 0u) enc.set_output_array(state_->part_sq, 8);
                            else                  enc.set_input_array(dummy, 8);
                            enc.set_bytes(gp, 9);
                        } else {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 3);
                            enc.set_input_array((op.sq_mode != 0u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 4);
                            enc.set_input_array((op.sq_mode == 2u) ? *op.w_post : dummy, 5);
                            enc.set_output_array(y_dst, 6);
                            if (op.sq_mode != 0u) enc.set_output_array(state_->part_sq, 7);
                            else                  enc.set_input_array(dummy, 7);
                            enc.set_bytes(gp, 8);
                        }
                        enc.dispatch_threadgroups(MTL::Size((op.N + 7u) / 8u, 1, 1), MTL::Size(256, 1, 1));
                    } else if (op.N <= 2048u) {
                        if (is_32) {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 4);
                            enc.set_input_array((op.sq_mode != 0u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 5);
                            enc.set_input_array((op.sq_mode == 2u) ? *op.w_post : dummy, 6);
                            enc.set_output_array(y_dst, 7);
                            if (op.sq_mode != 0u) enc.set_output_array(state_->part_sq, 8);
                            else                  enc.set_input_array(dummy, 8);
                            enc.set_bytes(gp, 9);
                        } else {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 3);
                            enc.set_input_array((op.sq_mode != 0u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 4);
                            enc.set_input_array((op.sq_mode == 2u) ? *op.w_post : dummy, 5);
                            enc.set_output_array(y_dst, 6);
                            if (op.sq_mode != 0u) enc.set_output_array(state_->part_sq, 7);
                            else                  enc.set_input_array(dummy, 7);
                            enc.set_bytes(gp, 8);
                        }
                        enc.dispatch_threadgroups(MTL::Size((op.N + 3u) / 4u, 1, 1), MTL::Size(64, 1, 1));
                    } else {
                        if (is_32) {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 4);
                            enc.set_output_array(y_dst, 5);
                            enc.set_bytes(gp, 6);
                        } else {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 3);
                            enc.set_output_array(y_dst, 4);
                            enc.set_bytes(gp, 5);
                        }
                        enc.dispatch_threadgroups(MTL::Size((op.N + 7u) / 8u, 1, 1), MTL::Size(64, 1, 1));
                    }
                    break;
                }
                case FdOpKind::PostNormResPreNorm: {
                    FdNormParams np{op.K, 0u, op.eps, 0.0f};
                    enc.set_compute_pipeline_state(op.pso);
                    if (op.in0 == op.out0) {
                        enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 0);
                        enc.set_input_array(bufs[static_cast<size_t>(op.in1)], 1);
                        enc.set_input_array(*op.w0, 2);
                        enc.set_input_array(*op.w1, 3);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 4);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out1)], 5);
                    } else {
                        enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                        enc.set_input_array(bufs[static_cast<size_t>(op.in1)], 1);
                        enc.set_input_array(*op.w0, 2);
                        enc.set_input_array(*op.w1, 3);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 4);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out1)], 5);
                    }
                    enc.set_bytes(np, 6);
                    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                    break;
                }
                case FdOpKind::ResRmsNorm: {
                    FdNormParams np{op.K, 0u, op.eps, 0.0f};
                    enc.set_compute_pipeline_state(op.pso);
                    if (op.in0 == op.out0) {
                        enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 0);
                        enc.set_input_array(bufs[static_cast<size_t>(op.in1)], 1);
                        enc.set_input_array(*op.w0, 2);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 3);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out1)], 4);
                    } else {
                        enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                        enc.set_input_array(bufs[static_cast<size_t>(op.in1)], 1);
                        enc.set_input_array(*op.w0, 2);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 3);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out1)], 4);
                    }
                    enc.set_bytes(np, 5);
                    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                    break;
                }
                case FdOpKind::GateUp: {
                    const bool is_32 = (op.fmt <= 4u);
                    const uint32_t n_tg = (op.N + 7u) / 8u;
                    FdGemvParams gp{op.fmt, op.K, op.N, 0u, 8u, op.act_mode, 0u, 0u, 0u, 0u, op.n_sq, op.eps};
                    enc.set_compute_pipeline_state(op.pso);
                    if (is_32) {
                        enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                        enc.set_input_array(*op.w0, 1);
                        enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                        enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                        enc.set_input_array(*op.w3, 4);
                        enc.set_input_array(op.w4 ? *op.w4 : dummy, 5);
                        enc.set_input_array(op.w5 ? *op.w5 : dummy, 6);
                        enc.set_input_array((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 7);
                        enc.set_input_array((op.prologue_mode == 2u) ? *op.w_post : dummy, 8);
                        enc.set_input_array((op.prologue_mode != 0u) ? *op.w_pre : dummy, 9);
                        enc.set_input_array((op.prologue_mode != 0u) ? state_->part_sq : dummy, 10);
                        if (op.prologue_mode == 2u) enc.set_output_array(bufs[static_cast<size_t>(op.x_res_out)], 11);
                        else                        enc.set_input_array(dummy, 11);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 12);
                        enc.set_bytes(gp, 13);
                    } else {
                        enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                        enc.set_input_array(*op.w0, 1);
                        enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                        enc.set_input_array(*op.w3, 3);
                        enc.set_input_array(op.w4 ? *op.w4 : dummy, 4);
                        enc.set_input_array((op.prologue_mode == 2u) ? bufs[static_cast<size_t>(op.x_res_in)] : dummy, 5);
                        enc.set_input_array((op.prologue_mode == 2u) ? *op.w_post : dummy, 6);
                        enc.set_input_array((op.prologue_mode != 0u) ? *op.w_pre : dummy, 7);
                        enc.set_input_array((op.prologue_mode != 0u) ? state_->part_sq : dummy, 8);
                        if (op.prologue_mode == 2u) enc.set_output_array(bufs[static_cast<size_t>(op.x_res_out)], 9);
                        else                        enc.set_input_array(dummy, 9);
                        enc.set_output_array(bufs[static_cast<size_t>(op.out0)], 10);
                        enc.set_bytes(gp, 11);
                    }
                    enc.dispatch_threadgroups(MTL::Size(n_tg, 1, 1), MTL::Size(128, 1, 1));
                    break;
                }
                case FdOpKind::LMHeadArgmax: {
                    if (!greedy_) {
                        FdGemvParams gp{op.fmt, op.K, op.N, op.bias ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f};
                        enc.set_compute_pipeline_state(op.pso_alt);
                        if (op.fmt <= 4u) {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 4);
                            enc.set_output_array(out, 5);
                            enc.set_bytes(gp, 6);
                        } else {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 3);
                            enc.set_output_array(out, 4);
                            enc.set_bytes(gp, 5);
                        }
                        enc.dispatch_threadgroups(MTL::Size((op.N + 7u) / 8u, 1, 1), MTL::Size(64, 1, 1));
                    } else {
                        const uint32_t rows_per_tg = (op.N >= 16384u) ? 32u : 16u;
                        const uint32_t n_tg = (op.N + rows_per_tg - 1u) / rows_per_tg;
                        FdGemvParams gp{op.fmt, op.K, op.N, op.bias ? 1u : 0u, rows_per_tg, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f};
                        enc.set_compute_pipeline_state(op.pso);
                        if (op.fmt <= 4u) {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.w2 ? *op.w2 : dummy, 3);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 4);
                            enc.set_output_array(state_->part_val, 5);
                            enc.set_output_array(state_->part_idx, 6);
                            enc.set_bytes(gp, 7);
                        } else {
                            enc.set_input_array(bufs[static_cast<size_t>(op.in0)], 0);
                            enc.set_input_array(*op.w0, 1);
                            enc.set_input_array(op.w1 ? *op.w1 : dummy, 2);
                            enc.set_input_array(op.bias ? *op.bias : dummy, 3);
                            enc.set_output_array(state_->part_val, 4);
                            enc.set_output_array(state_->part_idx, 5);
                            enc.set_bytes(gp, 6);
                        }
                        enc.dispatch_threadgroups(MTL::Size(n_tg, 1, 1), MTL::Size(64, 1, 1));

                        enc.set_compute_pipeline_state(pipes.argmax_final);
                        enc.set_input_array(state_->part_val, 0);
                        enc.set_input_array(state_->part_idx, 1);
                        enc.set_output_array(out, 2);
                        enc.set_bytes(n_tg, 3);
                        enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                    }
                    break;
                }
                case FdOpKind::LogitSoftcap: {
                    if (!greedy_) {
                        FdNormParams np{op.N, 0u, 0.0f, op.softcap};
                        enc.set_compute_pipeline_state(op.pso);
                        enc.set_output_array(out, 0);
                        enc.set_bytes(np, 1);
                        enc.dispatch_threadgroups(MTL::Size((op.N + 255u) / 256u, 1, 1), MTL::Size(256, 1, 1));
                    }
                    break;
                }
            }
        }
    }

    const char* name() const override { return "LlmooFastDecode"; }

private:
    std::shared_ptr<FdGraphState> state_;
    uint32_t                      pos_;
    bool                          greedy_;
};

#endif // LLMOO_MLX_DIRECT_METAL

} // namespace

class MlxBackend final : public Backend {
public:
    struct QuantWeight {
        mx::array   w;      // [..., out_features, packed_in] (uint32)
        mx::array   scales; // [..., out_features, n_groups]  (float16 / bfloat16)
        mx::array   biases; // [..., out_features, n_groups]  (float16 / bfloat16)
        int         group_size   = 32;
        int         bits         = 8;
        int         out_features = 0;
        int         in_features  = 0;
        std::string mode         = "affine";
    };

    // Zero-inflation native packed GGUF GPU storage (exact GGUF byte count, 100% natural alignment)
    struct NativeGgufWeight {
        DType     dtype         = DType::UNKNOWN;
        int       fmt           = -1;
        int       out_features  = 0;
        int       in_features   = 0;
        size_t    storage_bytes = 0;
        mx::array buf0          = mx::array(0u);
        mx::array buf1          = mx::array(0u);
        mx::array buf2          = mx::array(0u);
    };

    struct FusedGgufGateUp {
        int                     in_slot  = -1;
        int                     out_slot = -1;
        int                     act_mode = 0; // 0 = SwiGLU, 1 = GeGLU
        const NativeGgufWeight* gate_w   = nullptr;
        const NativeGgufWeight* up_w     = nullptr;
        const mx::array*        gate_b   = nullptr;
        const mx::array*        up_b     = nullptr;
    };

    struct FusedGgufQKV {
        int                     in_slot      = -1;
        int                     q_slot       = -1;
        int                     k_slot       = -1;
        int                     v_slot       = -1;
        int                     n_q          = 0;
        int                     n_k          = 0;
        int                     n_v          = 0;
        bool                    homogeneous  = false;
        bool                    het_q50_q80  = false; // Q/K = Q5_0, V = Q8_0 (Gemma-3 13 layers!)
        NativeGgufWeight        merged_w;             // homogeneous: Q+K+V; het_q50_q80: Q+K
        const NativeGgufWeight* v_w          = nullptr;
        std::optional<mx::array> merged_bias;
        const mx::array*        q_b          = nullptr;
        const mx::array*        k_b          = nullptr;
        const mx::array*        v_b          = nullptr;
    };

    struct CacheBank;

    struct PairedKvBank {
        CacheBank*             k_bank    = nullptr;
        CacheBank*             v_bank    = nullptr;
        bool                   is_ring   = false;
        int                    n_head_kv = 0;
        int                    head_dim  = 0;
        int                    max_len   = 0;
        mx::Dtype              dtype     = mx::float16;
        std::vector<mx::array> layers;         // each [2, n_head_kv, cap, head_dim]
        std::vector<int>       layer_capacity;
    };

    struct FusedQKNormRopeKV {
        int              q_in_slot  = -1;
        int              k_in_slot  = -1;
        int              v_in_slot  = -1;
        int              q_out_slot = -1;
        int              k_out_slot = -1;
        int              v_out_slot = -1;
        int              layer_idx  = 0;
        int              n_head     = 0;
        int              n_head_kv  = 0;
        int              head_dim   = 0;
        int              rope_dim   = 0;
        bool             has_qk_norm = false;
        bool             interleaved = false;
        float            rope_base   = 10000.0f;
        float            eps         = 1e-6f;
        const mx::array* q_norm_w    = nullptr;
        const mx::array* k_norm_w    = nullptr;
        const mx::array* inv_freq    = nullptr;
        const mx::array* eps_arr     = nullptr;
        size_t           paired_bank_idx = 0;
        CacheBank*       k_bank      = nullptr;
        CacheBank*       v_bank      = nullptr;
        bool             use_paired  = false;
    };

    struct FusedPostNormResPreNorm {
        int              x_in_slot    = -1;
        int              br_in_slot   = -1;
        int              x_out_slot   = -1;
        int              h_out_slot   = -1;
        float            eps          = 1e-6f;
        const mx::array* w_post       = nullptr;
        const mx::array* w_pre        = nullptr;
        const mx::array* eps_arr      = nullptr;
    };

    struct LinearRef {
        const QuantWeight* qw   = nullptr;
        const mx::array*   dw   = nullptr;
        const mx::array*   bias = nullptr;

        bool valid() const noexcept { return qw != nullptr || dw != nullptr; }

        mx::array apply(const mx::array& x) const {
            mx::array y = qw
                ? mx::quantized_matmul(x, qw->w, qw->scales, qw->biases,
                                       true, qw->group_size, qw->bits, qw->mode)
                : mx::matmul(x, mx::transpose(*dw));
            if (bias) y = mx::add(y, *bias);
            return y;
        }
    };

    struct FusedLinear {
        int                      in_slot  = -1;
        std::vector<int>         out_slots;
        mx::Shape                split_indices;
        int                      uniform_splits = 0;
        QuantWeight              qw;
        std::optional<mx::array> bias;
    };

    struct FusedDenseLinear {
        int                      in_slot  = -1;
        std::vector<int>         out_slots;
        mx::Shape                split_indices;
        int                      uniform_splits = 0;
        mx::array                w = mx::array(0.0f); // [N_total, K]
        std::optional<mx::array> bias;
    };

    // 供复合算子内部使用的多输出融合量化投影（如 QKV+Idx、DeltaNet in_proj、SharedExpert gate+up+gate_s）
    struct FusedProj {
        bool                     fused = false;
        std::optional<QuantWeight> fused_qw;
        mx::Shape                split_indices;
        std::vector<LinearRef>   fallback;

        std::vector<mx::array> apply(const mx::array& x) const {
            if (fused && fused_qw.has_value()) {
                mx::array merged = mx::quantized_matmul(
                    x, fused_qw->w, fused_qw->scales, fused_qw->biases,
                    true, fused_qw->group_size, fused_qw->bits, fused_qw->mode);
                return mx::split(merged, split_indices, -1);
            }
            std::vector<mx::array> outs;
            outs.reserve(fallback.size());
            for (const auto& lr : fallback) outs.push_back(lr.apply(x));
            return outs;
        }
    };

    struct HcPreMixPlan {
        mx::array                norm_w1;      // [hc_count, hidden_size] float32 (1 + weight)
        LinearRef                down;
        LinearRef                up;
        std::optional<mx::array> inject_w_bf16; // [hc_count, hc_hidden] bf16（小矩阵预先反量化以走高并行融合核）
        LinearRef                inject;        // 回退引用
    };

    struct PlePlan {
        size_t    table_idx = 0;
        FusedProj kv_proj;         // key_proj + value_proj
        mx::array norm_key_w1;     // [1, 1, hc_count, hidden_size] float32
        mx::array norm_query_w1;   // [1, 1, hc_count, hidden_size] float32
        mx::array norm_conv_w1;    // [1, 1, hc_count, hidden_size] float32
        mx::array conv1d_w;        // [hc_hidden, kernel, 1] bf16
        mx::array conv_w_decode;   // [kernel, hc_hidden] f32（用于单 token 快速点积）
        int       dilation  = 3;
        int       state_len = 9;
        mx::array conv_state;      // [1, state_len, hc_hidden] bf16
        std::optional<mx::array> verify_conv_in; // MTP 验证回滚用 [1, state_len + L, hc_hidden]
    };

    struct GatedDeltaPlan {
        FusedProj in_proj;         // qkv + z + b + a
        mx::array conv1d_w;        // [conv_dim, 4, 1] bf16
        mx::array conv_w_decode;   // [4, conv_dim] f32
        mx::array neg_exp_a_log;   // [num_v_heads] f32 (-exp(A_log))
        mx::array dt_bias_f32;     // [num_v_heads] f32
        mx::array norm_w;          // [head_v_dim] bf16
        LinearRef out_proj;
        int       conv_dim  = 8192;
        int       state_len = 3;
        mx::array conv_state;      // [1, 3, conv_dim] bf16
        mx::array ssm_state;       // [1, Hv, Dv, Dk] f32
        std::optional<mx::array> verify_conv_in;    // MTP 验证回滚用 [1, 3 + L, conv_dim]
        std::optional<mx::array> verify_ssm_states; // MTP 验证回滚用 [L, 1, Hv, Dv, Dk] f32
    };

    struct QsaAttnPlan {
        FusedProj qkv_idx_proj;    // q_proj + k_proj + v_proj + indexer.index_qk_proj
        mx::array q_norm_w1;       // [head_dim] bf16 (1 + weight)
        mx::array k_norm_w1;       // [head_dim] bf16 (1 + weight)
        mx::array idx_q_norm_w1;   // [idx_head_dim] bf16 (1 + weight)
        mx::array idx_k_norm_w1;   // [idx_head_dim] bf16 (1 + weight)
        LinearRef o_proj;
        int       layer_idx = -1;
        CacheBank* k_cache     = nullptr;
        CacheBank* v_cache     = nullptr;
        CacheBank* idx_k_cache = nullptr;
        std::optional<mx::array> cached_block_keys; // [1, 1, n_blocks, idx_head_dim]
    };

    struct SparseMoePlan {
        LinearRef                  gate;
        bool                       fused_switch_gu = false;
        std::optional<QuantWeight> switch_gu_fused; // [E, 2*inter, D]
        const QuantWeight*         switch_gate = nullptr;
        const QuantWeight*         switch_up   = nullptr;
        const QuantWeight*         switch_down = nullptr;
        FusedProj                  shared_gu;       // shared_gate + shared_up (N=1024, 64-aligned!)
        std::optional<mx::array>   shared_gate_bf16; // [1, D] bf16（单行小权重预先反量化）
        LinearRef                  shared_gate_ref;  // 回退引用
        LinearRef                  shared_down;
    };

    struct CacheBank {
        ResolvedCacheSpec      spec;
        bool                   sdpa_layout = false; // [1, n_head_kv, len, head_dim]
        int                    n_head_kv   = 0;
        int                    head_dim    = 0;
        mx::Dtype              dtype       = mx::float16;
        std::vector<mx::array> layers;
        std::vector<int>       layer_capacity;
    };

    struct MtpPlan {
        bool                         ready                 = false;
        mx::array                    pre_fc_norm_emb_w1    = mx::array(0.0f); // [D] f32
        mx::array                    pre_fc_norm_hidden_w1 = mx::array(0.0f); // [hc*D] f32（全局 8192 RMSNorm）
        LinearRef                    fc_embedding;
        LinearRef                    fc_hidden;
        std::optional<HcPreMixPlan>  attn_hc;
        std::optional<QsaAttnPlan>   qsa;
        std::optional<HcPreMixPlan>  mlp_hc;
        std::optional<SparseMoePlan> moe;
        std::optional<HcPreMixPlan>  final_hc;
        CacheBank                    k_cache;
        CacheBank                    v_cache;
        CacheBank                    idx_k_cache;
        int                          next_pos       = 0;
        int                          round_appended = 0;
        bool                         seeded         = false;
        std::optional<mx::array>     seed_tok;    // [1] int32
        std::optional<mx::array>     seed_hidden; // [1, 1, hc*D] bf16
    };

    enum class StepKind : uint8_t {
        Op,
        FusedLinear,
        FusedDenseLinear,
        FusedResidualRmsNorm,
        FusedPostNormResPreNorm,
        FusedGgufGateUp,
        FusedGgufQKV,
        FusedQKNormRopeKV,
        FusedHcInjectPreMix,
        FusedElemChain,
        FusedMoeRouterTopK,
    };

    struct FusedElemChainPlan {
        int                           op_begin = 0;
        int                           op_end   = 0;
        int                           in_slot  = -1;
        int                           out_slot = -1;
        std::vector<const mx::array*> weights;
    };

    struct FusedRouterTopKPlan {
        int                           op_begin   = 0;
        int                           op_end     = 0;
        int                           in_slot    = -1;
        int                           probs_slot = -1;
        int                           idx_slot   = -1;
        std::vector<const mx::array*> weights;
    };

    struct CompiledStep {
        StepKind           kind             = StepKind::Op;
        size_t             orig_op_idx      = 0;
        size_t             orig_op_end      = 0;
        OpType             op               = OpType::LINEAR;
        int                layer_idx        = -1;
        int                in0              = -1;
        int                in1              = -1;
        int                in2              = -1;
        int                out              = -1;
        int                out2             = -1;
        int                out3             = -1; // FusedHcInjectPreMix 写回更新后的 hyper 槽位
        // Decode 跨模块尾融合：将后继 HC_INJECT (+ partial sum_sq) 融合进 GDN out_proj / QSA o_proj / MoE down_combine
        bool               hc_inject_next   = false;
        bool               hc_from_part_sq  = false;
        int                hc_hyper_in      = -1;
        int                hc_inj_w_in      = -1;
        int                hc_hyper_out     = -1;
        const QuantWeight*      qw               = nullptr;
        const NativeGgufWeight* gw               = nullptr;
        const mx::array*        dw               = nullptr;
        const mx::array*        dbias            = nullptr;
        CacheBank*              cache            = nullptr;
        size_t                  fused_idx        = 0;
    };

    struct MlxPagedBank {
        std::vector<mx::array> layers; // each [num_pages * page_size, feature_dim]
        int                    page_size   = 16;
        int                    num_pages   = 0;
        int                    feature_dim = 0;
        int                    window      = 0;
    };

    struct MlxSlotBank {
        std::vector<mx::array> layers; // each [max_concurrent_seqs, state_len, feature_dim]
        int                    max_concurrent_seqs = 256;
        int                    state_len           = 1;
        int                    feature_dim         = 0;
    };

    struct MlxPagedPoolState {
        uint64_t                                     reset_generation = 0;
        std::unordered_map<std::string, MlxPagedBank> paged_banks;
        std::unordered_map<std::string, MlxSlotBank>  slot_banks;
    };

    struct MlxPagedCacheRef {
        std::string cache_name;
        int         layer_idx = 0;
        int         window    = 0;
    };

    struct ExecCtx {
        int                                        n_tokens = 1;
        int                                        n_past   = 0;
        int                                        head_dim = 64;
        std::unordered_map<std::string, mx::array> slots;
        const std::unordered_map<std::string, mx::array>* param_override = nullptr;
    };

    MlxBackend() {
        // 保持 1B-3B 单步 Decode 权重完整落在单 Metal 命令缓冲内消除中段同步空泡（长 Prefill 已按 512 tok 分块保障安全）
        setenv("MLX_MAX_MB_PER_BUFFER", "2048", /*overwrite=*/0);
        // 保证 F32 算子严格遵循 IEEE FP32 精度（BF16/FP16/量化推理仍 100% 走 Apple Silicon NAX 加速）
        setenv("MLX_ENABLE_TF32", "0", /*overwrite=*/0);
        mx::set_default_device(mx::Device::gpu);
        const auto& info = mx::device_info();
        size_t max_ws = 0;
        if (auto it = info.find("max_recommended_working_set_size"); it != info.end()) {
            if (const auto* sz = std::get_if<size_t>(&it->second); sz && *sz > 0) {
                max_ws = *sz;
            }
        }
        if (max_ws > 0) {
            size_t wired_lim = (max_ws / 100) * 78;
            if (const char* env = std::getenv("LLMOO_MLX_WIRED_LIMIT_GB")) {
                const double gb = std::atof(env);
                if (gb > 0.0) wired_lim = static_cast<size_t>(gb * 1024.0 * 1024.0 * 1024.0);
            }
            size_t mem_lim = (max_ws / 100) * 86;
            if (const char* env = std::getenv("LLMOO_MLX_MEMORY_LIMIT_GB")) {
                const double gb = std::atof(env);
                if (gb > 0.0) mem_lim = static_cast<size_t>(gb * 1024.0 * 1024.0 * 1024.0);
            }
            wired_lim = std::min(wired_lim, max_ws);
            mem_lim   = std::min(mem_lim, max_ws);
            mx::set_wired_limit(wired_lim);
            mx::set_memory_limit(mem_lim);
            size_t cache_lim = static_cast<size_t>(4ULL) << 30;
            if (const char* env = std::getenv("LLMOO_MLX_CACHE_LIMIT_MB")) {
                const double mb = std::atof(env);
                if (mb >= 0.0) cache_lim = static_cast<size_t>(mb * 1024.0 * 1024.0);
            }
            mx::set_cache_limit(cache_lim);
            std::fprintf(stderr, "[llmoo/mlx] Memory limits: max_ws=%.1fGB, wired=%.1fGB, mem=%.1fGB, cache=%.1fGB\n",
                        max_ws / (1024.0 * 1024.0 * 1024.0),
                        wired_lim / (1024.0 * 1024.0 * 1024.0),
                        mem_lim / (1024.0 * 1024.0 * 1024.0),
                        cache_lim / (1024.0 * 1024.0 * 1024.0));
        }
        if (auto it = info.find("device_name"); it != info.end()) {
            if (const auto* s = std::get_if<std::string>(&it->second)) {
                device_name_ = "MLX(" + *s + ")";
            }
        }
        if (device_name_.empty()) device_name_ = "MLX_GPU";

        if (const char* env = std::getenv("LLMOO_MTP")) {
            mtp_requested_ = (std::strcmp(env, "0") != 0);
        }
        if (const char* env = std::getenv("LLMOO_MTP_DRAFTS")) {
            const int v = std::atoi(env);
            mtp_n_drafts_ = (v <= 0) ? 0 : std::clamp(v, 1, 8);
        }

        init_runtime_schedule_from_env();
        init_compiled_kernels();
    }

    struct MlxRuntimeSchedule {
        int      prefill_variant        = 0;    // 0=auto, 1=nax_qmm, 2=dequant_matmul
        bool     prefill_fuse_gate_up   = true;
        bool     prefill_fuse_qkv       = true;
        bool     prefill_direct_gqa     = true;
        uint32_t qmm_bm128_override     = 0u;   // 0=auto, 1=force_bm64, 2=force_bm128
        uint32_t qmm_splitk_override    = 0u;   // 0=auto, 1=off, 2/4=force splitk
        int      prefill_chunk_size     = 512;
        bool     decode_use_fast_decode = true;
        bool     profile_print_prefill  = false;
    };

    struct MlxTelemetryRecord {
        int         step_idx       = 0;
        int         op_begin       = 0;
        int         op_end         = 0;
        std::string step_kind;
        std::string weight_name;
        DType       planned_dtype  = DType::UNKNOWN;
        DType       executed_dtype = DType::UNKNOWN;
        bool        used_fast_path = true;
        double      latency_us     = 0.0;
        size_t      bytes_read     = 0;
    };

    void init_runtime_schedule_from_env() {
        if (const char* env = std::getenv("LLMOO_MLX_PREFILL_VARIANT")) {
            std::string v(env);
            if (v == "nax" || v == "nax_qmm" || v == "1") sched_.prefill_variant = 1;
            else if (v == "dequant_matmul" || v == "dequant" || v == "matmul" || v == "2") sched_.prefill_variant = 2;
            else sched_.prefill_variant = 0;
        }
        if (const char* env = std::getenv("LLMOO_MLX_PREFILL_GATEUP")) {
            sched_.prefill_fuse_gate_up = (std::strcmp(env, "0") != 0);
        }
        if (const char* env = std::getenv("LLMOO_MLX_PREFILL_QKV")) {
            sched_.prefill_fuse_qkv = (std::strcmp(env, "0") != 0);
        }
        if (const char* env = std::getenv("LLMOO_MLX_QMM_BM128")) {
            int v = std::atoi(env);
            if (v == 1) sched_.qmm_bm128_override = 1u;
            else if (v == 2) sched_.qmm_bm128_override = 2u;
            else sched_.qmm_bm128_override = 0u;
        }
        if (const char* env = std::getenv("LLMOO_MLX_QMM_SPLITK")) {
            int v = std::atoi(env);
            sched_.qmm_splitk_override = (v >= 1 && v <= 8) ? static_cast<uint32_t>(v) : 0u;
        }
        if (const char* env = std::getenv("LLMOO_MLX_PREFILL_GQA")) {
            sched_.prefill_direct_gqa = (std::strcmp(env, "0") != 0);
        }
        if (const char* env = std::getenv("LLMOO_PREFILL_CHUNK")) {
            sched_.prefill_chunk_size = std::atoi(env);
        }
        if (const char* env = std::getenv("LLMOO_MLX_DECODE_VARIANT")) {
            std::string v(env);
            if (v == "plan" || v == "no_fast_decode") sched_.decode_use_fast_decode = false;
            else sched_.decode_use_fast_decode = true;
        }
        if (const char* env = std::getenv("LLMOO_MLX_PROFILE_PREFILL")) {
            sched_.profile_print_prefill = (std::strcmp(env, "0") != 0 && env[0] != '\0');
        }
    }

    bool is_unified_memory() const noexcept LLMOO_MLX_PLUGIN_OVERRIDE { return true; }

    void set_profiling_enabled(bool enabled) LLMOO_MLX_PLUGIN_OVERRIDE {
        profiling_enabled_ = enabled;
        if (!enabled) telemetry_records_.clear();
    }

#ifdef LLMOO_HAS_OP_TELEMETRY
    std::vector<OpTelemetryEntry> take_step_telemetry() override {
        std::vector<OpTelemetryEntry> out;
        out.reserve(telemetry_records_.size());
        for (const auto& r : telemetry_records_) {
            OpTelemetryEntry e;
            e.step_idx       = r.step_idx;
            e.op_begin       = r.op_begin;
            e.op_end         = r.op_end;
            e.step_kind      = r.step_kind;
            e.weight_name    = r.weight_name;
            e.planned_dtype  = r.planned_dtype;
            e.executed_dtype = r.executed_dtype;
            e.used_fast_path = r.used_fast_path;
            e.latency_us     = r.latency_us;
            e.bytes_read     = r.bytes_read;
            out.push_back(std::move(e));
        }
        telemetry_records_.clear();
        return out;
    }
#endif

    std::vector<MlxTelemetryRecord> take_mlx_telemetry() {
        auto out = std::move(telemetry_records_);
        telemetry_records_.clear();
        return out;
    }

    void set_runtime_schedule_json(const std::string& json_str) LLMOO_MLX_PLUGIN_OVERRIDE {
        if (json_str.empty()) return;
        try {
            auto j = nlohmann::json::parse(json_str);
            if (!j.is_object()) return;
            if (j.contains("prefill_fuse_gate_up") && j["prefill_fuse_gate_up"].is_boolean()) {
                sched_.prefill_fuse_gate_up = j["prefill_fuse_gate_up"].get<bool>();
            }
            if (j.contains("prefill_fuse_qkv") && j["prefill_fuse_qkv"].is_boolean()) {
                sched_.prefill_fuse_qkv = j["prefill_fuse_qkv"].get<bool>();
            }
            if (j.contains("prefill_chunk_size") && j["prefill_chunk_size"].is_number_integer()) {
                sched_.prefill_chunk_size = j["prefill_chunk_size"].get<int>();
            }
            if (j.contains("prefill_qmm_bm128") && j["prefill_qmm_bm128"].is_number_integer()) {
                int v = j["prefill_qmm_bm128"].get<int>();
                sched_.qmm_bm128_override = (v == 1) ? 1u : ((v == 2) ? 2u : 0u);
            }
            if (j.contains("prefill_qmm_splitk") && j["prefill_qmm_splitk"].is_number_integer()) {
                int v = j["prefill_qmm_splitk"].get<int>();
                sched_.qmm_splitk_override = (v >= 1 && v <= 8) ? static_cast<uint32_t>(v) : 0u;
            }
            if (j.contains("prefill_direct_gqa") && j["prefill_direct_gqa"].is_boolean()) {
                sched_.prefill_direct_gqa = j["prefill_direct_gqa"].get<bool>();
            }
            if (j.contains("prefill_kernel_variant") && j["prefill_kernel_variant"].is_string()) {
                const std::string v = j["prefill_kernel_variant"].get<std::string>();
                if (v == "nax" || v == "nax_qmm") sched_.prefill_variant = 1;
                else if (v == "dequant_matmul" || v == "dequant") sched_.prefill_variant = 2;
                else sched_.prefill_variant = 0;
            }
            if (j.contains("decode_kernel_variant") && j["decode_kernel_variant"].is_string()) {
                const std::string v = j["decode_kernel_variant"].get<std::string>();
                sched_.decode_use_fast_decode = (v != "plan" && v != "no_fast_decode");
            }
        } catch (...) {
        }
    }

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx,
                                    ModelConfig&                    out_cfg,
                                    VocabData&                      out_vocab,
                                    TensorShapeMap&                 out_weight_shapes) LLMOO_MLX_PLUGIN_OVERRIDE {
        if (allowed_weights.empty()) {
            return load_parsed_model(parsed, out_cfg, out_vocab, out_weight_shapes);
        }
        std::unordered_set<std::string> keep(allowed_weights.begin(), allowed_weights.end());
        if (keep.count("output.weight")) keep.insert("token_embd.weight");

        reset_all();
        cfg_ = parsed.cfg;
        if (max_ctx > 0) cfg_.set("n_ctx", max_ctx);
        out_cfg   = cfg_;
        out_vocab = parsed.vocab;
        out_weight_shapes.clear();

        std::vector<mx::array> to_eval;
        to_eval.reserve(keep.size());
        for (const auto& raw_t : parsed.tensors) {
            if (!keep.count(raw_t.name)) continue;
            if (!upload_raw_tensor_mlx(raw_t, to_eval, out_weight_shapes)) {
                reset_all();
                return false;
            }
        }
        finalize_loaded_weights_mlx(to_eval);
        return true;
    }

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx) LLMOO_MLX_PLUGIN_OVERRIDE {
        ModelConfig    tmp_cfg;
        VocabData      tmp_vocab;
        TensorShapeMap tmp_shapes;
        return load_parsed_model_filtered(parsed, allowed_weights, max_ctx, tmp_cfg, tmp_vocab, tmp_shapes);
    }

    bool execute_subgraph(const CompiledIR&                                          compiled,
                          int                                                        op_begin,
                          int                                                        op_end,
                          const std::vector<int32_t>&                                tokens,
                          int                                                        n_past,
                          const std::unordered_map<std::string, std::vector<float>>& in_slots,
                          std::unordered_map<std::string, std::vector<float>>&       out_slots) LLMOO_MLX_PLUGIN_OVERRIDE {
        const int total_ops = static_cast<int>(compiled.ir.ops.size());
        if (op_begin < 0 || op_end > total_ops || op_begin >= op_end) return false;

        int n_tokens = static_cast<int>(tokens.size());
        if (n_tokens <= 0) {
            for (const auto& [sname, vec] : in_slots) {
                auto dit = compiled.slot_feature_dims.find(sname);
                if (dit != compiled.slot_feature_dims.end() && dit->second > 0 && !vec.empty()) {
                    n_tokens = static_cast<int>(vec.size() / static_cast<size_t>(dit->second));
                    break;
                }
            }
        }
        if (n_tokens <= 0) n_tokens = 1;

        std::vector<std::string> wanted_outs;
        if (!out_slots.empty()) {
            wanted_outs.reserve(out_slots.size());
            for (const auto& [k, _] : out_slots) wanted_outs.push_back(k);
        } else {
            std::unordered_set<std::string> written;
            for (int oi = op_begin; oi < op_end; ++oi) {
                const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                if (!nd.out.empty()) written.insert(nd.out);
                if (!nd.out2.empty()) written.insert(nd.out2);
                for (const auto& eo : nd.extra_outs) {
                    if (!eo.empty()) written.insert(eo);
                }
            }
            std::unordered_set<std::string> needed_after;
            for (int oi = op_end; oi < total_ops; ++oi) {
                const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                if (!nd.in0.empty()) needed_after.insert(nd.in0);
                if (!nd.in1.empty()) needed_after.insert(nd.in1);
                if (!nd.in2.empty()) needed_after.insert(nd.in2);
            }
            if (written.count("logits")) needed_after.insert("logits");
            for (const auto& s : written) {
                if (needed_after.count(s)) wanted_outs.push_back(s);
            }
            if (wanted_outs.empty() && op_end > op_begin) {
                const auto& last_nd = compiled.ir.ops[static_cast<size_t>(op_end - 1)];
                if (!last_nd.out.empty()) wanted_outs.push_back(last_nd.out);
            }
        }

        if (!plan_built_ || plan_built_ops_count_ != compiled.ir.ops.size()) {
            build_exec_plan(compiled);
        }
        int start_sidx = -1, end_sidx = -1;
        for (size_t si = 0; si < plan_.size(); ++si) {
            if (static_cast<int>(plan_[si].orig_op_idx) == op_begin) start_sidx = static_cast<int>(si);
            if (static_cast<int>(plan_[si].orig_op_end) == op_end)   end_sidx   = static_cast<int>(si + 1);
        }

        if (start_sidx >= 0 && end_sidx > start_sidx) {
            std::vector<std::optional<mx::array>> slots(num_slots_);
            if (!tokens.empty() && tokens_slot_id_ >= 0) {
                slots[static_cast<size_t>(tokens_slot_id_)] =
                    mx::array(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
            }
            for (const auto& [sname, vec] : in_slots) {
                auto sit = slot_ids_.find(sname);
                if (sit == slot_ids_.end() || vec.empty()) continue;
                int feat = 0;
                if (auto dit = compiled.slot_feature_dims.find(sname); dit != compiled.slot_feature_dims.end()) {
                    feat = dit->second;
                }
                if (feat <= 0) feat = static_cast<int>(vec.size() / static_cast<size_t>(n_tokens));
                const int rows = std::max(1, static_cast<int>(vec.size() / static_cast<size_t>(std::max(1, feat))));
                mx::array arr(vec.data(), {1, rows, feat}, mx::float32);
                if (plan_compute_dtype_ != mx::float32) arr = mx::astype(arr, plan_compute_dtype_);
                slots[static_cast<size_t>(sit->second)] = std::move(arr);
            }

            int nt = n_tokens;
            run_llm_plan_range(compiled, slots,
                               static_cast<size_t>(start_sidx), static_cast<size_t>(end_sidx),
                               tokens.empty() ? nullptr : &tokens, n_past, nt, /*can_slice_tail=*/false);

            std::vector<mx::array> eval_outs;
            std::vector<std::string> eval_names;
            eval_outs.reserve(wanted_outs.size());
            eval_names.reserve(wanted_outs.size());
            for (const auto& sname : wanted_outs) {
                auto sit = slot_ids_.find(sname);
                if (sit == slot_ids_.end()) continue;
                auto& opt = slots[static_cast<size_t>(sit->second)];
                if (!opt.has_value()) continue;
                mx::array f32 = (*opt).dtype() == mx::float32 ? mx::reshape(*opt, {-1})
                                                              : mx::astype(mx::reshape(*opt, {-1}), mx::float32);
                eval_outs.push_back(std::move(f32));
                eval_names.push_back(sname);
            }
            if (!eval_outs.empty()) {
                mx::eval(eval_outs);
                for (size_t k = 0; k < eval_outs.size(); ++k) {
                    const size_t n = eval_outs[k].size();
                    auto& dst = out_slots[eval_names[k]];
                    dst.resize(n);
                    std::memcpy(dst.data(), eval_outs[k].data<float>(), n * sizeof(float));
                }
            }
            return true;
        }

        ExecCtx ctx;
        ctx.n_tokens = n_tokens;
        ctx.n_past   = n_past;
        ctx.head_dim = resolve_head_dim();
        if (!tokens.empty()) {
            ctx.slots.insert_or_assign("tokens", mx::array(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32));
        }
        for (const auto& [sname, vec] : in_slots) {
            if (vec.empty()) continue;
            int feat = 0;
            if (auto dit = compiled.slot_feature_dims.find(sname); dit != compiled.slot_feature_dims.end()) {
                feat = dit->second;
            }
            if (feat <= 0) feat = static_cast<int>(vec.size() / static_cast<size_t>(n_tokens));
            const int rows = std::max(1, static_cast<int>(vec.size() / static_cast<size_t>(std::max(1, feat))));
            ctx.slots.insert_or_assign(sname, mx::array(vec.data(), {1, rows, feat}, mx::float32));
        }
        for (int oi = op_begin; oi < op_end; ++oi) {
            dispatch_op(*this, compiled.ir.ops[static_cast<size_t>(oi)], ctx);
        }
        std::vector<mx::array> eval_outs;
        std::vector<std::string> eval_names;
        for (const auto& sname : wanted_outs) {
            auto it = ctx.slots.find(sname);
            if (it == ctx.slots.end()) continue;
            mx::array f32 = (it->second.dtype() == mx::float32) ? mx::reshape(it->second, {-1})
                                                                : mx::astype(mx::reshape(it->second, {-1}), mx::float32);
            eval_outs.push_back(std::move(f32));
            eval_names.push_back(sname);
        }
        if (!eval_outs.empty()) {
            mx::eval(eval_outs);
            for (size_t k = 0; k < eval_outs.size(); ++k) {
                const size_t n = eval_outs[k].size();
                auto& dst = out_slots[eval_names[k]];
                dst.resize(n);
                std::memcpy(dst.data(), eval_outs[k].data<float>(), n * sizeof(float));
            }
        }
        return true;
    }

    bool execute_op_range(const CompiledIR&                                          compiled,
                          int                                                        op_begin,
                          int                                                        op_end,
                          const std::vector<int32_t>&                                tokens,
                          int                                                        n_past,
                          const std::unordered_map<std::string, std::vector<float>>& in_slots,
                          std::unordered_map<std::string, std::vector<float>>&       out_slots) {
        return execute_subgraph(compiled, op_begin, op_end, tokens, n_past, in_slots, out_slots);
    }

    const char* name() const override { return device_name_.c_str(); }

    TargetCapabilities capabilities() const override {
        TargetCapabilities caps;
        caps.target_name              = device_name_;
        caps.has_fp16_tensor_core     = true;
        caps.fuse_qkv                 = true;
        caps.fuse_parallel_linear     = true;
        caps.fuse_gate_up_swiglu      = true;
        caps.fuse_gate_up_geglu       = true;
        caps.fuse_residual_norm       = true;
        caps.fuse_rope_cache          = true;
        caps.fuse_linear_residual     = true;
        caps.fuse_elem_chain          = true;
        caps.fuse_moe_router_topk     = true;
        caps.allow_mixed_quant_fusion = true;
        caps.preferred_kv_dtype       = DType::F16;
        caps.fast_quant_mask          = dtype_bit(DType::F32)  | dtype_bit(DType::F16)  | dtype_bit(DType::BF16) |
                                        dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) | dtype_bit(DType::Q4_1) |
                                        dtype_bit(DType::Q5_0) | dtype_bit(DType::Q5_1) |
                                        dtype_bit(DType::Q2_K) | dtype_bit(DType::Q3_K) | dtype_bit(DType::Q4_K) |
                                        dtype_bit(DType::Q5_K) | dtype_bit(DType::Q6_K) |
                                        dtype_bit(DType::IQ4_NL) | dtype_bit(DType::IQ4_XS);
        return caps;
    }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name = device_name_;
        const auto& info = mx::device_info();
        if (auto it = info.find("max_recommended_working_set_size"); it != info.end()) {
            if (const auto* sz = std::get_if<size_t>(&it->second)) hw.vram_bytes = *sz;
        }
        // Apple Silicon 芯片物理规格映射（优先精确匹配 M5/M4/M3/M2/M1 系列）
        if (device_name_.find("M5 Max") != std::string::npos) {
            hw.peak_bw_gbps = 614.4; hw.sustained_bw_gbps = 553.6; hw.peak_compute_tflops = 128.0; hw.compute_units = 40;
        } else if (device_name_.find("M5 Pro") != std::string::npos) {
            hw.peak_bw_gbps = 307.2; hw.sustained_bw_gbps = 275.0; hw.peak_compute_tflops = 64.0;  hw.compute_units = 20;
        } else if (device_name_.find("M4 Max") != std::string::npos) {
            hw.peak_bw_gbps = 546.0; hw.sustained_bw_gbps = 490.0; hw.peak_compute_tflops = 56.0;  hw.compute_units = 40;
        } else if (device_name_.find("M4 Pro") != std::string::npos) {
            hw.peak_bw_gbps = 273.0; hw.sustained_bw_gbps = 245.0; hw.peak_compute_tflops = 28.0;  hw.compute_units = 20;
        } else if (device_name_.find("M3 Max") != std::string::npos) {
            hw.peak_bw_gbps = 400.0; hw.sustained_bw_gbps = 360.0; hw.peak_compute_tflops = 40.0;  hw.compute_units = 40;
        } else if (device_name_.find("M2 Ultra") != std::string::npos || device_name_.find("M1 Ultra") != std::string::npos) {
            hw.peak_bw_gbps = 800.0; hw.sustained_bw_gbps = 700.0; hw.peak_compute_tflops = 54.0;  hw.compute_units = 64;
        } else if (device_name_.find("Ultra") != std::string::npos) {
            hw.peak_bw_gbps = 800.0; hw.sustained_bw_gbps = 720.0; hw.peak_compute_tflops = 112.0; hw.compute_units = 64;
        } else if (device_name_.find("Max") != std::string::npos) {
            hw.peak_bw_gbps = 400.0; hw.sustained_bw_gbps = 360.0; hw.peak_compute_tflops = 40.0;  hw.compute_units = 32;
        } else {
            hw.peak_bw_gbps = 150.0; hw.sustained_bw_gbps = 130.0; hw.peak_compute_tflops = 16.0;  hw.compute_units = 10;
        }
        return hw;
    }

    void set_mtp_config(bool enabled, int n_drafts) override {
        mtp_requested_ = enabled;
        mtp_n_drafts_  = (n_drafts <= 0) ? 0 : std::clamp(n_drafts, 1, 8);
    }

    bool     has_mtp() const noexcept override { return mtp_.ready; }
    MtpStats mtp_stats() const noexcept override { return mtp_stats_; }
    void     reset_mtp_stats() noexcept override { mtp_stats_ = {}; }

    bool upload_raw_tensor_mlx(const io::RawTensorData& raw_t,
                               std::vector<mx::array>&  to_eval,
                               TensorShapeMap&          out_weight_shapes) {
        if (raw_t.dims.empty()) return true;

        const size_t nd = raw_t.dims.size();
        const int64_t in_f  = raw_t.dims[0];
        const int64_t out_f = (nd >= 2) ? raw_t.dims[1] : 1;
        int64_t outer_rows  = 1;
        for (size_t d = 2; d < nd; ++d) outer_rows *= raw_t.dims[d];
        const int64_t total_rows = out_f * outer_rows;

        auto make_leading_shape = [&]() -> mx::Shape {
            mx::Shape s;
            s.reserve(nd);
            for (size_t d = nd; d-- > 1; ) {
                s.push_back(static_cast<int>(raw_t.dims[d]));
            }
            return s;
        };

        auto commit_quant = [&](mx::array qw_w, mx::array qw_s, mx::array qw_b,
                                int gs, int bits, const std::string& mode,
                                size_t storage_bytes) {
            if (nd == 2 && cfg_.get_bool("attn_output_gate", false) &&
                ends_with(raw_t.name, "self_attn.q_proj.weight")) {
                const int nh = cfg_.get_int("n_head", 0);
                const int hd = cfg_.get_int("head_dim", 0);
                if (nh > 0 && hd > 0 && out_f == 2 * static_cast<int64_t>(nh) * hd) {
                    auto deinterleave = [&](const mx::array& m) {
                        const int cols = m.shape(1);
                        return mx::reshape(
                            mx::transpose(mx::reshape(m, {nh, 2, hd, cols}), {1, 0, 2, 3}),
                            {static_cast<int>(out_f), cols});
                    };
                    qw_w = deinterleave(qw_w);
                    qw_s = deinterleave(qw_s);
                    qw_b = deinterleave(qw_b);
                }
            }
            QuantWeight qw{
                std::move(qw_w),
                std::move(qw_s),
                std::move(qw_b),
                gs,
                bits,
                static_cast<int>(out_f),
                static_cast<int>(in_f),
                mode
            };
            to_eval.push_back(qw.w);
            to_eval.push_back(qw.scales);
            to_eval.push_back(qw.biases);
            out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, raw_t.dtype, storage_bytes};
            qweights_.emplace(raw_t.name, std::move(qw));
        };

        // 1. Native lossless MLX affine quantized weights (2D/3D+)
        if (nd >= 2 && raw_t.mlx_affine.enabled) {
            const int bits = raw_t.mlx_affine.bits;
            const int gs   = raw_t.mlx_affine.group_size;
            if (bits > 0 && gs > 0 && in_f > 0 && total_rows > 0 &&
                (in_f % gs) == 0 && ((in_f * bits) % 32) == 0) {
                const int64_t packed_in = (in_f * bits) / 32;
                const int64_t n_groups  = in_f / gs;
                const size_t  need_w    = static_cast<size_t>(total_rows * packed_in) * sizeof(uint32_t);
                const size_t  sb_esz    = (raw_t.mlx_affine.scale_dtype == DType::F32) ? 4u : 2u;
                const size_t  need_sb   = static_cast<size_t>(total_rows * n_groups) * sb_esz;
                if (raw_t.bytes.size() >= need_w &&
                    raw_t.mlx_affine.scales.size() >= need_sb &&
                    raw_t.mlx_affine.biases.size() >= need_sb) {
                    mx::Shape w_shape  = make_leading_shape();
                    mx::Shape sb_shape = w_shape;
                    w_shape.push_back(static_cast<int>(packed_in));
                    sb_shape.push_back(static_cast<int>(n_groups));

                    mx::array w_arr(reinterpret_cast<const uint32_t*>(raw_t.bytes.data()), w_shape, mx::uint32);
                    mx::array s_arr = [&]() -> mx::array {
                        if (raw_t.mlx_affine.scale_dtype == DType::BF16) {
                            return mx::array(reinterpret_cast<const mx::bfloat16_t*>(raw_t.mlx_affine.scales.data()), sb_shape, mx::bfloat16);
                        }
                        if (raw_t.mlx_affine.scale_dtype == DType::F16) {
                            return mx::array(reinterpret_cast<const mx::float16_t*>(raw_t.mlx_affine.scales.data()), sb_shape, mx::float16);
                        }
                        return mx::array(reinterpret_cast<const float*>(raw_t.mlx_affine.scales.data()), sb_shape, mx::float32);
                    }();
                    mx::array b_arr = [&]() -> mx::array {
                        if (raw_t.mlx_affine.scale_dtype == DType::BF16) {
                            return mx::array(reinterpret_cast<const mx::bfloat16_t*>(raw_t.mlx_affine.biases.data()), sb_shape, mx::bfloat16);
                        }
                        if (raw_t.mlx_affine.scale_dtype == DType::F16) {
                            return mx::array(reinterpret_cast<const mx::float16_t*>(raw_t.mlx_affine.biases.data()), sb_shape, mx::float16);
                        }
                        return mx::array(reinterpret_cast<const float*>(raw_t.mlx_affine.biases.data()), sb_shape, mx::float32);
                    }();
                    const size_t storage_bytes = raw_t.bytes.size() + raw_t.mlx_affine.scales.size() + raw_t.mlx_affine.biases.size();
                    commit_quant(std::move(w_arr), std::move(s_arr), std::move(b_arr), gs, bits, "affine", storage_bytes);
                    return true;
                }
            }
        }

        // 2. Zero-inflation Native Packed GGUF GPU storage (0% memory bloat, 100% aligned vector loads!)
        //    Supports Q8_0, Q5_0, Q5_1, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, IQ4_XS (clean hooks for Q2_K/Q3_K/IQ4_NL).
        if (nd == 2 && in_f > 0 && out_f > 0 && dtype_is_quantized(raw_t.dtype)) {
            const int fmt = gguf_fmt_id(raw_t.dtype);
            const size_t blk_e = dtype_block_elems(raw_t.dtype);
            const size_t blk_b = dtype_block_bytes(raw_t.dtype);
            const bool ok_q50 = (raw_t.dtype != DType::Q5_0 || (static_cast<size_t>(in_f) % 64u) == 0u);
            if (fmt >= 0 && blk_e > 0 && ok_q50 && (static_cast<size_t>(in_f) % blk_e) == 0) {
                const size_t n_blk_row = static_cast<size_t>(in_f) / blk_e;
                const size_t n_blocks  = static_cast<size_t>(out_f) * n_blk_row;
                const size_t need_bytes = n_blocks * blk_b;
                if (raw_t.bytes.size() >= need_bytes) {
                    const uint8_t* src = raw_t.bytes.data();
                    mx::array b0 = mx::array(0u);
                    mx::array b1 = mx::array(0u);
                    mx::array b2 = mx::array(0u);

                    if (raw_t.dtype == DType::Q8_0) {
                        // 34B/32 -> qs [N, K/4] uint32 (32B/blk, 32B aligned) + d [N, K/32] f16 (2B/blk) = 34B
                        std::vector<uint32_t>      qs(n_blocks * 8u);
                        std::vector<mx::float16_t> ds(n_blocks);
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const uint8_t* bp = src + b * 34u;
                            std::memcpy(&ds[b], bp, 2);
                            std::memcpy(qs.data() + b * 8u, bp + 2, 32);
                        }
                        b0 = mx::array(qs.data(), {static_cast<int>(out_f), static_cast<int>(in_f / 4)}, mx::uint32);
                        b1 = mx::array(ds.data(), {static_cast<int>(out_f), static_cast<int>(n_blk_row)}, mx::float16);
                    } else if (raw_t.dtype == DType::Q5_0) {
                        // 22B/32 -> single contiguous 4-byte aligned pair-interleaved buffer [N, (K/64)*11] uint32 (0% inflation!)
                        // Pair layout (44B/64 elems = 11 u32): qs0[0..3], qs1[4..7], qh0[8], qh1[9], half2(d0,d1)[10]
                        const size_t n_pairs = n_blocks / 2u;
                        std::vector<uint32_t> packed(n_pairs * 11u);
                        for (size_t p = 0; p < n_pairs; ++p) {
                            const uint8_t* bp0 = src + (2u * p) * 22u;
                            const uint8_t* bp1 = src + (2u * p + 1u) * 22u;
                            uint32_t* dst = packed.data() + p * 11u;
                            std::memcpy(dst + 0, bp0 + 6, 16);
                            std::memcpy(dst + 4, bp1 + 6, 16);
                            std::memcpy(dst + 8, bp0 + 2, 4);
                            std::memcpy(dst + 9, bp1 + 2, 4);
                            uint16_t d01[2];
                            std::memcpy(&d01[0], bp0, 2);
                            std::memcpy(&d01[1], bp1, 2);
                            std::memcpy(dst + 10, d01, 4);
                        }
                        b0 = mx::array(packed.data(), {static_cast<int>(out_f), static_cast<int>((in_f / 64) * 11)}, mx::uint32);
                    } else if (raw_t.dtype == DType::Q5_1) {
                        // 24B/32 -> qs [N, K/8] uint32 (16B) + qh [N, K/32] uint32 (4B) + dm [N, n_blk*2] f16 (4B) = 24B
                        std::vector<uint32_t>      qs(n_blocks * 4u);
                        std::vector<uint32_t>      qh(n_blocks);
                        std::vector<mx::float16_t> dm(n_blocks * 2u);
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const uint8_t* bp = src + b * 24u;
                            std::memcpy(&dm[b * 2u], bp, 4);
                            std::memcpy(&qh[b], bp + 4, 4);
                            std::memcpy(qs.data() + b * 4u, bp + 8, 16);
                        }
                        b0 = mx::array(qs.data(), {static_cast<int>(out_f), static_cast<int>(in_f / 8)}, mx::uint32);
                        b1 = mx::array(qh.data(), {static_cast<int>(out_f), static_cast<int>(n_blk_row)}, mx::uint32);
                        b2 = mx::array(dm.data(), {static_cast<int>(out_f), static_cast<int>(n_blk_row * 2u)}, mx::float16);
                    } else if (raw_t.dtype == DType::Q4_0) {
                        // 18B/32 -> qs [N, K/8] uint32 (16B) + d [N, K/32] f16 (2B) = 18B
                        std::vector<uint32_t>      qs(n_blocks * 4u);
                        std::vector<mx::float16_t> ds(n_blocks);
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const uint8_t* bp = src + b * 18u;
                            std::memcpy(&ds[b], bp, 2);
                            std::memcpy(qs.data() + b * 4u, bp + 2, 16);
                        }
                        b0 = mx::array(qs.data(), {static_cast<int>(out_f), static_cast<int>(in_f / 8)}, mx::uint32);
                        b1 = mx::array(ds.data(), {static_cast<int>(out_f), static_cast<int>(n_blk_row)}, mx::float16);
                    } else if (raw_t.dtype == DType::Q4_1) {
                        // 20B/32 -> qs [N, K/8] uint32 (16B) + dm [N, n_blk*2] f16 (4B) = 20B
                        std::vector<uint32_t>      qs(n_blocks * 4u);
                        std::vector<mx::float16_t> dm(n_blocks * 2u);
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const uint8_t* bp = src + b * 20u;
                            std::memcpy(&dm[b * 2u], bp, 4);
                            std::memcpy(qs.data() + b * 4u, bp + 4, 16);
                        }
                        b0 = mx::array(qs.data(), {static_cast<int>(out_f), static_cast<int>(in_f / 8)}, mx::uint32);
                        b1 = mx::array(dm.data(), {static_cast<int>(out_f), static_cast<int>(n_blk_row * 2u)}, mx::float16);
                    } else if (raw_t.dtype == DType::Q4_K) {
                        // 144B/256 -> raw [N, n_sb * 36] uint32 (16B aligned, zero CPU repacking!)
                        b0 = mx::array(reinterpret_cast<const uint32_t*>(src),
                                       {static_cast<int>(out_f), static_cast<int>(n_blk_row * 36u)}, mx::uint32);
                    } else if (raw_t.dtype == DType::Q5_K) {
                        // 176B/256 -> raw [N, n_sb * 44] uint32 (16B aligned, zero CPU repacking!)
                        b0 = mx::array(reinterpret_cast<const uint32_t*>(src),
                                       {static_cast<int>(out_f), static_cast<int>(n_blk_row * 44u)}, mx::uint32);
                    } else if (raw_t.dtype == DType::Q6_K) {
                        // 210B/256 -> body [N, n_sb * 52] uint32 (208B, 16B aligned) + d [N, n_sb] f16 (2B) = 210B
                        std::vector<uint32_t>      body(n_blocks * 52u);
                        std::vector<mx::float16_t> ds(n_blocks);
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const uint8_t* bp = src + b * 210u;
                            std::memcpy(body.data() + b * 52u, bp, 208);
                            std::memcpy(&ds[b], bp + 208, 2);
                        }
                        b0 = mx::array(body.data(), {static_cast<int>(out_f), static_cast<int>(n_blk_row * 52u)}, mx::uint32);
                        b1 = mx::array(ds.data(), {static_cast<int>(out_f), static_cast<int>(n_blk_row)}, mx::float16);
                    } else if (raw_t.dtype == DType::IQ4_XS) {
                        // 136B/256 -> raw [N, n_sb * 34] uint32 (8B aligned, zero CPU repacking!)
                        b0 = mx::array(reinterpret_cast<const uint32_t*>(src),
                                       {static_cast<int>(out_f), static_cast<int>(n_blk_row * 34u)}, mx::uint32);
                    }

                    // Support Qwen3.5 attn_output_gate row deinterleaving if present
                    if (cfg_.get_bool("attn_output_gate", false) &&
                        ends_with(raw_t.name, "self_attn.q_proj.weight")) {
                        const int nh = cfg_.get_int("n_head", 0);
                        const int hd = cfg_.get_int("head_dim", 0);
                        if (nh > 0 && hd > 0 && out_f == 2 * static_cast<int64_t>(nh) * hd) {
                            auto deinterleave = [&](mx::array& m) {
                                if (m.ndim() != 2 || m.shape(0) != static_cast<int>(out_f)) return;
                                const int cols = m.shape(1);
                                m = mx::reshape(
                                    mx::transpose(mx::reshape(m, {nh, 2, hd, cols}), {1, 0, 2, 3}),
                                    {static_cast<int>(out_f), cols});
                            };
                            deinterleave(b0);
                            deinterleave(b1);
                            deinterleave(b2);
                        }
                    }

                    NativeGgufWeight gw{
                        raw_t.dtype, fmt,
                        static_cast<int>(out_f), static_cast<int>(in_f),
                        need_bytes,
                        std::move(b0), std::move(b1), std::move(b2)
                    };
                    to_eval.push_back(gw.buf0);
                    if (gw.buf1.ndim() > 0) to_eval.push_back(gw.buf1);
                    if (gw.buf2.ndim() > 0) to_eval.push_back(gw.buf2);
                    out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, raw_t.dtype, need_bytes};
                    gguf_weights_.emplace(raw_t.name, std::move(gw));
                    return true;
                }
            }
        }

        // 3. Dense / fallback path (F32/F16/BF16 direct; Q6_K or non-divisible quant -> F16 dense)
        mx::Shape mlx_shape;
        mlx_shape.reserve(nd);
        if (nd == 1) {
            mlx_shape.push_back(static_cast<int>(raw_t.dims[0]));
        } else if (nd == 4) {
            // [Cin_g, Kh, Kw, Cout] -> MLX conv2d OHWI [Cout, Kh, Kw, Cin_g]
            mlx_shape = {
                static_cast<int>(raw_t.dims[3]),
                static_cast<int>(raw_t.dims[1]),
                static_cast<int>(raw_t.dims[2]),
                static_cast<int>(raw_t.dims[0]),
            };
        } else {
            for (auto it = raw_t.dims.rbegin(); it != raw_t.dims.rend(); ++it) {
                mlx_shape.push_back(static_cast<int>(*it));
            }
        }

        mx::array arr = [&]() -> mx::array {
            if (raw_t.dtype == DType::F32) {
                return mx::array(reinterpret_cast<const float*>(raw_t.bytes.data()), mlx_shape, mx::float32);
            }
            if (raw_t.dtype == DType::F16) {
                return mx::array(reinterpret_cast<const mx::float16_t*>(raw_t.bytes.data()), mlx_shape, mx::float16);
            }
            if (raw_t.dtype == DType::BF16) {
                return mx::array(reinterpret_cast<const mx::bfloat16_t*>(raw_t.bytes.data()), mlx_shape, mx::bfloat16);
            }
            std::vector<float> f32;
            std::string dec_err;
            if (!io::decode_tensor_f32(raw_t, f32, &dec_err)) {
                std::fprintf(stderr, "[llmoo/mlx] Failed to decode tensor '%s': %s\n",
                             raw_t.name.c_str(), dec_err.c_str());
                return mx::zeros(mlx_shape, mx::float32);
            }
            mx::array a(f32.data(), mlx_shape, mx::float32);
            if (dtype_is_quantized(raw_t.dtype) && nd >= 2) {
                a = mx::astype(a, mx::float16);
            }
            return a;
        }();

        to_eval.push_back(arr);
        const DType stored_dt = (arr.dtype() == mx::bfloat16) ? DType::BF16
                              : (arr.dtype() == mx::float16 ? DType::F16 : DType::F32);
        const size_t nbytes = arr.nbytes();
        dense_weights_.emplace(raw_t.name, std::move(arr));
        param_order_.push_back(raw_t.name);
        out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, stored_dt, nbytes};
        return true;
    }

    void finalize_loaded_weights_mlx(std::vector<mx::array>& to_eval) {
        is_quantized_llm_ = !qweights_.empty() || !gguf_weights_.empty();
        if (!to_eval.empty()) {
            mx::eval(to_eval);
            to_eval.clear();
        }
    }

    bool load_file_streaming_mlx(const char*     path,
                                 int             max_ctx,
                                 ModelConfig&    out_cfg,
                                 VocabData&      out_vocab,
                                 TensorShapeMap& out_weight_shapes) {
        reset_all();
        out_weight_shapes.clear();

        TensorShapeMap uploaded_shapes;
        std::vector<mx::array> to_eval;
        std::string err;
        auto on_tensor = [&](io::RawTensorData&& raw_t) -> bool {
            if (!upload_raw_tensor_mlx(raw_t, to_eval, uploaded_shapes)) return false;
            if (to_eval.size() >= 64) {
                mx::eval(to_eval);
                to_eval.clear();
            }
            return true;
        };

        if (!io::load_model_file_streaming(path ? std::string(path) : std::string(),
                                           max_ctx, out_cfg, out_vocab, out_weight_shapes,
                                           on_tensor, &err)) {
            std::fprintf(stderr, "[llmoo/mlx] Streaming load failed for '%s': %s\n",
                         path ? path : "", err.c_str());
            reset_all();
            return false;
        }

        cfg_ = out_cfg;
        for (auto& [k, v] : uploaded_shapes) {
            out_weight_shapes[k] = std::move(v);
        }
        finalize_loaded_weights_mlx(to_eval);
        return true;
    }

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override {
        reset_all();
        cfg_      = parsed.cfg;
        out_cfg   = cfg_;
        out_vocab = parsed.vocab;
        out_weight_shapes.clear();

        std::vector<mx::array> to_eval;
        to_eval.reserve(parsed.tensors.size());

        for (const auto& raw_t : parsed.tensors) {
            if (!upload_raw_tensor_mlx(raw_t, to_eval, out_weight_shapes)) {
                reset_all();
                return false;
            }
        }

        finalize_loaded_weights_mlx(to_eval);
        return true;
    }

    bool load_gguf(const char*     path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        if (!path || path[0] == '\0') return false;
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            if (load_safetensors_dir(path, max_ctx, out_cfg, out_vocab, out_weight_shapes) &&
                (!qweights_.empty() || !dense_weights_.empty())) {
                return true;
            }
            return load_file_streaming_mlx(path, max_ctx, out_cfg, out_vocab, out_weight_shapes);
        }
        return load_file_streaming_mlx(path, max_ctx, out_cfg, out_vocab, out_weight_shapes);
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        reset_all();
        cfg_              = cfg;
        is_quantized_llm_ = false;
        out_weight_shapes.clear();

        std::mt19937_64 rng(seed);
        std::vector<mx::array> to_eval;

        for (const auto& p : params) {
            mx::Shape mlx_shape;
            size_t numel = 1;
            if (p.shape.size() == 1) {
                mlx_shape = {static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]);
            } else if (p.shape.size() == 2) {
                mlx_shape = {static_cast<int>(p.shape[1]), static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]) * static_cast<size_t>(p.shape[1]);
            } else if (p.shape.size() == 3) {
                mlx_shape = {static_cast<int>(p.shape[2]), static_cast<int>(p.shape[1]), static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]) * static_cast<size_t>(p.shape[1]) * static_cast<size_t>(p.shape[2]);
            } else if (p.shape.size() == 4) {
                // [Cin_g, Kh, Kw, Cout] -> MLX conv2d OHWI [Cout, Kh, Kw, Cin_g]
                mlx_shape = {static_cast<int>(p.shape[3]), static_cast<int>(p.shape[1]),
                             static_cast<int>(p.shape[2]), static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]) * static_cast<size_t>(p.shape[1]) *
                            static_cast<size_t>(p.shape[2]) * static_cast<size_t>(p.shape[3]);
            } else {
                return false;
            }

            std::vector<float> host(numel);
            init_host_weights(host, p, rng);
            mx::array arr(host.data(), mlx_shape, mx::float32);
            if (p.dtype == DType::F16) arr = mx::astype(arr, mx::float16);
            to_eval.push_back(arr);
            dense_weights_.emplace(p.name, arr);
            param_order_.push_back(p.name);
            adam_m_.emplace(p.name, mx::zeros_like(arr));
            adam_v_.emplace(p.name, mx::zeros_like(arr));
            out_weight_shapes[p.name] = TensorShape{p.shape};
        }

        mx::eval(to_eval);
        return true;
    }

    bool init_caches(const CompiledIR& compiled) override {
        cache_banks_.clear();
        clear_plans();

        const int head_dim = resolve_head_dim();
        for (const auto& spec : compiled.caches) {
            CacheBank bank;
            bank.spec  = spec;
            const int n_head_kv = cfg_.get_int("n_head_kv", 0);
            bank.dtype = to_mlx_dtype(spec.dtype);
            bank.sdpa_layout = ((spec.mode == CacheMode::Append || spec.mode == CacheMode::Ring) &&
                                n_head_kv > 0 && head_dim > 0 &&
                                spec.feature_dim == n_head_kv * head_dim);
            bank.n_head_kv = n_head_kv;
            bank.head_dim  = head_dim;
            bank.layers.reserve(static_cast<size_t>(spec.n_layers));
            bank.layer_capacity.assign(static_cast<size_t>(spec.n_layers), 0);

            for (int l = 0; l < spec.n_layers; ++l) {
                if (bank.sdpa_layout && spec.mode == CacheMode::Append) {
                    bank.layers.push_back(mx::zeros({1, bank.n_head_kv, 0, bank.head_dim}, bank.dtype));
                } else if (bank.sdpa_layout && spec.mode == CacheMode::Ring) {
                    bank.layers.push_back(mx::zeros({1, bank.n_head_kv, spec.length, bank.head_dim}, bank.dtype));
                    bank.layer_capacity[static_cast<size_t>(l)] = spec.length;
                } else if (spec.mode == CacheMode::Append) {
                    // 动态 Append 非 SDPA 缓存（例如 QSA idx_k_cache）：按需增长
                    bank.layers.push_back(mx::zeros({1, 0, spec.feature_dim}, bank.dtype));
                } else {
                    bank.layers.push_back(mx::zeros({1, spec.length, spec.feature_dim}, bank.dtype));
                    bank.layer_capacity[static_cast<size_t>(l)] = spec.length;
                }
            }
            cache_banks_.emplace(spec.name, std::move(bank));
        }

        build_exec_plan(compiled);
        reset_caches();
        return true;
    }

    void reset_caches() override {
        std::vector<mx::array> to_eval;
        for (auto& [_, bank] : cache_banks_) {
            for (size_t l = 0; l < bank.layers.size(); ++l) {
                if (bank.sdpa_layout && bank.spec.mode == CacheMode::Append) {
                    bank.layers[l]         = mx::zeros({1, bank.n_head_kv, 0, bank.head_dim}, bank.dtype);
                    bank.layer_capacity[l] = 0;
                } else if (bank.sdpa_layout && bank.spec.mode == CacheMode::Ring) {
                    bank.layers[l]         = mx::zeros({1, bank.n_head_kv, bank.spec.length, bank.head_dim}, bank.dtype);
                    bank.layer_capacity[l] = bank.spec.length;
                    to_eval.push_back(bank.layers[l]);
                } else if (bank.spec.mode == CacheMode::Append) {
                    bank.layers[l]         = mx::zeros({1, 0, bank.spec.feature_dim}, bank.dtype);
                    bank.layer_capacity[l] = 0;
                } else {
                    bank.layers[l]         = mx::zeros({1, bank.spec.length, bank.spec.feature_dim}, bank.dtype);
                    bank.layer_capacity[l] = bank.spec.length;
                    to_eval.push_back(bank.layers[l]);
                }
            }
        }
        for (auto& pb : paired_kv_banks_) {
            for (size_t l = 0; l < pb.layers.size(); ++l) {
                if (pb.is_ring) {
                    pb.layers[l]         = mx::zeros({2, pb.n_head_kv, pb.max_len, pb.head_dim}, pb.dtype);
                    pb.layer_capacity[l] = pb.max_len;
                    to_eval.push_back(pb.layers[l]);
                } else {
                    pb.layers[l]         = mx::zeros({2, pb.n_head_kv, 0, pb.head_dim}, pb.dtype);
                    pb.layer_capacity[l] = 0;
                }
            }
        }
        for (auto& tbl : ple_tables_) tbl.reset();
        for (auto& p : ple_plans_) {
            p.conv_state = mx::zeros({1, p.state_len, cfg_.get_int("n_embd", 0) * std::max(1, cfg_.get_int("hc_count", 1))}, mx::bfloat16);
            p.verify_conv_in.reset();
            to_eval.push_back(p.conv_state);
        }
        for (auto& g : gdn_plans_) {
            g.conv_state = mx::zeros({1, g.state_len, g.conv_dim}, mx::bfloat16);
            g.ssm_state  = mx::zeros({1, cfg_.get_int("linear_num_value_heads", 32), cfg_.get_int("linear_value_head_dim", 128), cfg_.get_int("linear_key_head_dim", 128)}, mx::float32);
            g.verify_conv_in.reset();
            g.verify_ssm_states.reset();
            to_eval.push_back(g.conv_state);
            to_eval.push_back(g.ssm_state);
        }
        for (auto& q : qsa_plans_) {
            q.cached_block_keys.reset();
        }
        if (mtp_.ready) {
            reset_mtp_state();
        }
        if (!to_eval.empty()) mx::eval(to_eval);
        mx::clear_cache();
    }

    void release_unused_cache() override {
        mx::clear_cache();
    }

    bool save_prefix_state(const std::string& path, const std::vector<int32_t>& tokens) override {
        if (tokens.empty()) return false;
        std::unordered_map<std::string, mx::array> tensors;
        std::unordered_map<std::string, std::string> meta;
        std::vector<mx::array> to_eval;

        mx::array tok_arr(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
        tensors.emplace("meta:tokens", tok_arr);
        to_eval.push_back(tok_arr);

        sync_paired_kv_to_banks();
        for (const auto& [name, bank] : cache_banks_) {
            for (size_t l = 0; l < bank.layers.size(); ++l) {
                std::string k = "bank:" + name + ":" + std::to_string(l);
                tensors.emplace(k, bank.layers[l]);
                to_eval.push_back(bank.layers[l]);
            }
        }
        for (size_t i = 0; i < gdn_plans_.size(); ++i) {
            tensors.emplace("gdn:" + std::to_string(i) + ":conv", gdn_plans_[i].conv_state);
            tensors.emplace("gdn:" + std::to_string(i) + ":ssm", gdn_plans_[i].ssm_state);
            to_eval.push_back(gdn_plans_[i].conv_state);
            to_eval.push_back(gdn_plans_[i].ssm_state);
        }
        for (size_t i = 0; i < ple_plans_.size(); ++i) {
            tensors.emplace("ple:" + std::to_string(i) + ":conv", ple_plans_[i].conv_state);
            to_eval.push_back(ple_plans_[i].conv_state);
        }
        if (mtp_.ready) {
            meta["mtp_next_pos"] = std::to_string(mtp_.next_pos);
            meta["mtp_seeded"]   = mtp_.seeded ? "1" : "0";
            if (!mtp_.k_cache.layers.empty()) {
                tensors.emplace("mtp:k", mtp_.k_cache.layers[0]);
                to_eval.push_back(mtp_.k_cache.layers[0]);
            }
            if (!mtp_.v_cache.layers.empty()) {
                tensors.emplace("mtp:v", mtp_.v_cache.layers[0]);
                to_eval.push_back(mtp_.v_cache.layers[0]);
            }
            if (!mtp_.idx_k_cache.layers.empty()) {
                tensors.emplace("mtp:idx_k", mtp_.idx_k_cache.layers[0]);
                to_eval.push_back(mtp_.idx_k_cache.layers[0]);
            }
            if (mtp_.seed_tok.has_value()) {
                tensors.emplace("mtp:seed_tok", *mtp_.seed_tok);
                to_eval.push_back(*mtp_.seed_tok);
            }
            if (mtp_.seed_hidden.has_value()) {
                tensors.emplace("mtp:seed_hidden", *mtp_.seed_hidden);
                to_eval.push_back(*mtp_.seed_hidden);
            }
        }
        try {
            mx::eval(to_eval);
            std::filesystem::path p(path);
            if (!p.parent_path().empty()) {
                std::filesystem::create_directories(p.parent_path());
            }
            std::string tmp_path = path + ".tmp.safetensors";
            mx::save_safetensors(tmp_path, tensors, meta);
            std::filesystem::rename(tmp_path, path);
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/kv] save_prefix_state failed (%s): %s\n", path.c_str(), e.what());
            return false;
        }
    }

    bool load_prefix_state(const std::string& path, std::vector<int32_t>& out_tokens) override {
        out_tokens.clear();
        try {
            auto [tensors, meta] = mx::load_safetensors(path);
            auto tok_it = tensors.find("meta:tokens");
            if (tok_it == tensors.end()) return false;
            mx::array tok_arr = tok_it->second;
            mx::eval(tok_arr);
            const int n_tok = tok_arr.shape(0);
            if (n_tok <= 0) return false;
            out_tokens.resize(static_cast<size_t>(n_tok));
            std::memcpy(out_tokens.data(), tok_arr.data<int32_t>(), static_cast<size_t>(n_tok) * sizeof(int32_t));

            std::vector<mx::array> to_eval;
            for (auto& [name, bank] : cache_banks_) {
                for (size_t l = 0; l < bank.layers.size(); ++l) {
                    auto it = tensors.find("bank:" + name + ":" + std::to_string(l));
                    if (it == tensors.end()) return false;
                    bank.layers[l] = it->second;
                    if (bank.sdpa_layout) {
                        bank.layer_capacity[l] = bank.layers[l].shape(2);
                    } else {
                        bank.layer_capacity[l] = bank.layers[l].shape(1);
                    }
                    to_eval.push_back(bank.layers[l]);
                }
            }
            for (size_t i = 0; i < gdn_plans_.size(); ++i) {
                auto cit = tensors.find("gdn:" + std::to_string(i) + ":conv");
                auto sit = tensors.find("gdn:" + std::to_string(i) + ":ssm");
                if (cit == tensors.end() || sit == tensors.end()) return false;
                gdn_plans_[i].conv_state = cit->second;
                gdn_plans_[i].ssm_state  = sit->second;
                gdn_plans_[i].verify_conv_in.reset();
                gdn_plans_[i].verify_ssm_states.reset();
                to_eval.push_back(gdn_plans_[i].conv_state);
                to_eval.push_back(gdn_plans_[i].ssm_state);
            }
            for (size_t i = 0; i < ple_plans_.size(); ++i) {
                auto cit = tensors.find("ple:" + std::to_string(i) + ":conv");
                if (cit == tensors.end()) return false;
                ple_plans_[i].conv_state = cit->second;
                ple_plans_[i].verify_conv_in.reset();
                to_eval.push_back(ple_plans_[i].conv_state);
            }
            for (auto& q : qsa_plans_) {
                q.cached_block_keys.reset();
            }
            if (mtp_.ready) {
                auto np_it = meta.find("mtp_next_pos");
                auto sd_it = meta.find("mtp_seeded");
                mtp_.next_pos       = (np_it != meta.end()) ? std::atoi(np_it->second.c_str()) : 0;
                mtp_.round_appended = 0;
                mtp_.seeded         = (sd_it != meta.end() && sd_it->second == "1");
                if (auto it = tensors.find("mtp:k"); it != tensors.end() && !mtp_.k_cache.layers.empty()) {
                    mtp_.k_cache.layers[0]         = it->second;
                    mtp_.k_cache.layer_capacity[0] = it->second.shape(2);
                    to_eval.push_back(mtp_.k_cache.layers[0]);
                }
                if (auto it = tensors.find("mtp:v"); it != tensors.end() && !mtp_.v_cache.layers.empty()) {
                    mtp_.v_cache.layers[0]         = it->second;
                    mtp_.v_cache.layer_capacity[0] = it->second.shape(2);
                    to_eval.push_back(mtp_.v_cache.layers[0]);
                }
                if (auto it = tensors.find("mtp:idx_k"); it != tensors.end() && !mtp_.idx_k_cache.layers.empty()) {
                    mtp_.idx_k_cache.layers[0]         = it->second;
                    mtp_.idx_k_cache.layer_capacity[0] = it->second.shape(1);
                    to_eval.push_back(mtp_.idx_k_cache.layers[0]);
                }
                if (auto it = tensors.find("mtp:seed_tok"); it != tensors.end()) {
                    mtp_.seed_tok = it->second;
                    to_eval.push_back(*mtp_.seed_tok);
                } else {
                    mtp_.seed_tok.reset();
                }
                if (auto it = tensors.find("mtp:seed_hidden"); it != tensors.end()) {
                    mtp_.seed_hidden = it->second;
                    to_eval.push_back(*mtp_.seed_hidden);
                } else {
                    mtp_.seed_hidden.reset();
                }
                if (mtp_.qsa.has_value()) mtp_.qsa->cached_block_keys.reset();
            }
            if (!to_eval.empty()) mx::eval(to_eval);
            sync_banks_to_paired_kv();
            mx::clear_cache();
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/kv] load_prefix_state failed (%s): %s\n", path.c_str(), e.what());
            return false;
        }
    }

    bool supports_prefix_truncate() const override {
        return gdn_plans_.empty() && ple_plans_.empty();
    }

    void truncate_caches(int n_past) override {
        if (n_past <= 0) {
            reset_caches();
            return;
        }
        for (auto& qp : qsa_plans_) {
            trim_qsa_block_cache(qp, n_past);
        }
        if (mtp_.ready) {
            mtp_.seeded = false;
        }
    }

    bool verify_draft_tokens(const CompiledIR&           compiled,
                             int32_t                     anchor_token,
                             const std::vector<int32_t>& draft_tokens,
                             int                         n_past,
                             int&                        out_accepted,
                             int32_t&                    out_next_token,
                             std::vector<float>*         out_next_logits = nullptr) override {
        out_accepted   = 0;
        out_next_token = 0;
        if (!plan_built_) build_exec_plan(compiled);
        if (draft_tokens.empty()) {
            if (out_next_logits != nullptr) {
                if (!execute(compiled, {anchor_token}, n_past, *out_next_logits) || out_next_logits->empty()) {
                    return false;
                }
                int32_t best = 0;
                for (size_t i = 1; i < out_next_logits->size(); ++i) {
                    if ((*out_next_logits)[i] > (*out_next_logits)[static_cast<size_t>(best)]) {
                        best = static_cast<int32_t>(i);
                    }
                }
                out_next_token = best;
                return true;
            }
            return execute_greedy(compiled, {anchor_token}, n_past, out_next_token);
        }

        const int K = static_cast<int>(draft_tokens.size());
        const int L = K + 1;
        std::vector<int32_t> verify_host;
        verify_host.reserve(static_cast<size_t>(L));
        verify_host.push_back(anchor_token);
        verify_host.insert(verify_host.end(), draft_tokens.begin(), draft_tokens.end());

        std::vector<std::vector<int64_t>> saved_ple_hists;
        saved_ple_hists.reserve(ple_tables_.size());
        for (const auto& tbl : ple_tables_) saved_ple_hists.push_back(tbl.save_history());

        mx::array verify_ids_gpu(verify_host.data(), {L}, mx::int32);
        int nt = L;
        std::vector<std::optional<mx::array>> slots(num_slots_);
        slots[static_cast<size_t>(tokens_slot_id_)] = verify_ids_gpu;
        run_llm_plan_range(compiled, slots, 0, plan_.size(), &verify_host, n_past, nt,
                           /*can_slice_tail=*/false, /*save_verify=*/true);

        mx::array verify_logits = *slots[static_cast<size_t>(logits_slot_id_)]; // [1, L, V]
        mx::array target_toks   = mx::reshape(
            mx::astype(mx::argmax(verify_logits, -1), mx::int32), {L});
        mx::eval(target_toks);

        const int32_t* tptr = target_toks.data<int32_t>();
        int accepted = 0;
        while (accepted < K && tptr[accepted] == draft_tokens[static_cast<size_t>(accepted)]) {
            ++accepted;
        }
        out_accepted   = accepted;
        out_next_token = tptr[accepted];

        if (out_next_logits != nullptr) {
            const int n_vocab = cfg_.get_int("n_vocab", 0);
            mx::array row     = mx::slice(verify_logits, {0, accepted, 0}, {1, accepted + 1, n_vocab});
            mx::array row_f32 = mx::astype(mx::reshape(row, {n_vocab}), mx::float32);
            mx::eval(row_f32);
            out_next_logits->resize(static_cast<size_t>(n_vocab));
            std::memcpy(out_next_logits->data(), row_f32.data<float>(),
                        static_cast<size_t>(n_vocab) * sizeof(float));
        }

        // O(1) 精确状态回滚至 keep = accepted + 1（兼容 Qwen4 GDN/PLE/QSA 与标准 GQA）
        const int keep = accepted + 1;
        const int hv   = cfg_.get_int("linear_num_value_heads", 32);
        const int dv   = cfg_.get_int("linear_value_head_dim", 128);
        const int dk   = cfg_.get_int("linear_key_head_dim", 128);
        for (size_t pi = 0; pi < ple_tables_.size(); ++pi) {
            ple_tables_[pi].restore_history(saved_ple_hists[pi]);
            ple_tables_[pi].advance_history(verify_host.data(), static_cast<size_t>(keep));
        }
        for (auto& pp : ple_plans_) {
            if (pp.verify_conv_in.has_value()) {
                pp.conv_state = mx::slice(*pp.verify_conv_in,
                                          {0, keep, 0},
                                          {1, keep + pp.state_len, pp.verify_conv_in->shape(2)});
                pp.verify_conv_in.reset();
            }
        }
        for (auto& gp : gdn_plans_) {
            if (gp.verify_conv_in.has_value()) {
                gp.conv_state = mx::slice(*gp.verify_conv_in,
                                          {0, keep, 0},
                                          {1, keep + gp.state_len, gp.conv_dim});
                gp.verify_conv_in.reset();
            }
            if (gp.verify_ssm_states.has_value()) {
                gp.ssm_state = mx::squeeze(
                    mx::slice(*gp.verify_ssm_states,
                              {accepted, 0, 0, 0, 0},
                              {accepted + 1, 1, hv, dv, dk}),
                    0);
                gp.verify_ssm_states.reset();
            }
        }
        for (auto& qp : qsa_plans_) {
            trim_qsa_block_cache(qp, n_past + keep);
        }
        if (mtp_.ready) mtp_.seeded = false;
        return true;
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        mx::array ids(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
        mx::array logits = run_llm_plan(compiled, ids, &tokens, n_past);
        if (logits.ndim() == 3 && logits.shape(1) > 1) {
            const int lt = logits.shape(1);
            logits = mx::slice(logits, {0, lt - 1, 0}, {1, lt, logits.shape(2)});
        }
        mx::array logits_f32 = mx::astype(mx::reshape(logits, {-1}), mx::float32);
        mx::eval(logits_f32);

        out_logits.resize(static_cast<size_t>(logits_f32.size()));
        std::memcpy(out_logits.data(), logits_f32.data<float>(),
                    out_logits.size() * sizeof(float));
        return true;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        if (tokens.empty()) return false;
        if (!plan_built_) build_exec_plan(compiled);

        int prefill_chunk = sched_.prefill_chunk_size;
        const int n_total = static_cast<int>(tokens.size());
        const bool use_chunked = (prefill_chunk > 0 && n_total > prefill_chunk);

        if (use_chunked) {
            const bool do_mtp = (mtp_.ready && n_past == 0 && lm_head_step_idx_ >= 0 && final_hyper_slot_id_ >= 0);
            if (do_mtp) {
                reset_mtp_state();
            } else if (mtp_.ready) {
                mtp_.seeded = false;
            }
            const int hc_d = std::max(1, cfg_.get_int("hc_count", 1)) * cfg_.get_int("n_embd", 0);
            const int d    = cfg_.get_int("n_embd", 0);
            mx::array last_next_tok(0);
            for (int pos = 0; pos < n_total; pos += prefill_chunk) {
                const int end = std::min(pos + prefill_chunk, n_total);
                int len = end - pos;
                const bool is_last = (end == n_total);
                std::vector<int32_t> chunk_toks(tokens.begin() + pos, tokens.begin() + end);
                mx::array cids(chunk_toks.data(), {len}, mx::int32);
                std::vector<std::optional<mx::array>> slots(num_slots_);
                slots[static_cast<size_t>(tokens_slot_id_)] = cids;

                const size_t stop_step = (lm_head_step_idx_ >= 0) ? static_cast<size_t>(lm_head_step_idx_) : plan_.size();
                run_llm_plan_range(compiled, slots, 0, stop_step,
                                   &chunk_toks, n_past + pos, len,
                                   /*can_slice_tail=*/(!do_mtp), /*save_verify=*/false);

                std::vector<mx::array> eval_list;
                for (const auto& [_, bank] : cache_banks_) {
                    for (const auto& arr : bank.layers) eval_list.push_back(arr);
                }
                for (const auto& g : gdn_plans_) {
                    eval_list.push_back(g.conv_state);
                    eval_list.push_back(g.ssm_state);
                }
                for (const auto& p : ple_plans_) {
                    eval_list.push_back(p.conv_state);
                }

                if (do_mtp) {
                    mx::array hyper_final = *slots[static_cast<size_t>(final_hyper_slot_id_)];
                    if (!is_last) {
                        std::vector<int32_t> shifted_vec(tokens.begin() + pos + 1, tokens.begin() + end + 1);
                        mx::array shifted(shifted_vec.data(), {len}, mx::int32);
                        auto [lh, ph] = run_mtp_forward(shifted, hyper_final, mtp_.next_pos);
                        eval_list.push_back(lh);
                        eval_list.push_back(ph);
                        mx::eval(eval_list);
                    } else {
                        const CompiledStep& lm_st = plan_[static_cast<size_t>(lm_head_step_idx_)];
                        mx::array final_h = *slots[static_cast<size_t>(lm_st.in0)];
                        if (len > 1) {
                            final_h = mx::slice(final_h, {0, len - 1, 0}, {1, len, final_h.shape(2)});
                        }
                        mx::array logits   = apply_target_lm_head(final_h);
                        mx::array next_tok = mx::reshape(
                            mx::astype(mx::argmax(mx::reshape(logits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
                        mx::eval(next_tok);
                        mx::array shifted = (len > 1)
                                                ? mx::concatenate({mx::slice(cids, {1}, {len}), next_tok}, 0)
                                                : next_tok;
                        auto [lh, ph] = run_mtp_forward(shifted, hyper_final, mtp_.next_pos);
                        mx::array lh_last = (len > 1) ? mx::slice(lh, {0, len - 1, 0}, {1, len, d}) : lh;
                        mx::array ph_last = (len > 1) ? mx::slice(ph, {0, len - 1, 0}, {1, len, hc_d}) : ph;
                        mx::array slogits = apply_target_lm_head(lh_last);
                        mtp_.seed_tok = mx::reshape(
                            mx::astype(mx::argmax(mx::reshape(slogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
                        mtp_.seed_hidden = std::move(ph_last);
                        mtp_.seeded      = true;
                        mx::async_eval({*mtp_.seed_tok, *mtp_.seed_hidden});
                        last_next_tok = next_tok;
                    }
                } else if (!is_last) {
                    mx::eval(eval_list);
                } else {
                    const CompiledStep& lm_st = plan_[static_cast<size_t>(lm_head_step_idx_)];
                    mx::array final_h = *slots[static_cast<size_t>(lm_st.in0)];
                    if (final_h.shape(1) > 1) {
                        final_h = mx::slice(final_h, {0, final_h.shape(1) - 1, 0}, {1, final_h.shape(1), final_h.shape(2)});
                    }
                    mx::array logits = apply_target_lm_head(final_h);
                    last_next_tok = mx::reshape(
                        mx::astype(mx::argmax(mx::reshape(logits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
                    mx::eval(last_next_tok);
                }
                mx::clear_cache();
            }
            out_next_token = last_next_tok.item<int32_t>();
            return true;
        }

        mx::array ids(tokens.data(), {n_total}, mx::int32);

        // 启用 MTP 时：在 Prefill (n_past==0) 同步保留全部 P 个位置的目标 hyper_final 并完成 MTP KV 预填充
        if (mtp_.ready && n_past == 0 && lm_head_step_idx_ >= 0 && final_hyper_slot_id_ >= 0) {
            int n_tokens = ids.shape(0);
            std::vector<std::optional<mx::array>> slots(num_slots_);
            slots[static_cast<size_t>(tokens_slot_id_)] = ids;

            run_llm_plan_range(compiled, slots, 0, static_cast<size_t>(lm_head_step_idx_),
                               &tokens, 0, n_tokens, /*can_slice_tail=*/false, /*save_verify=*/false);
            mx::array hyper_final = *slots[static_cast<size_t>(final_hyper_slot_id_)]; // [1, P, 8192]
            const CompiledStep& lm_st = plan_[static_cast<size_t>(lm_head_step_idx_)];
            mx::array final_h = *slots[static_cast<size_t>(lm_st.in0)]; // [1, P, D]
            if (n_tokens > 1) {
                final_h = mx::slice(final_h, {0, n_tokens - 1, 0}, {1, n_tokens, final_h.shape(2)});
            }
            mx::array logits   = apply_target_lm_head(final_h);
            mx::array next_tok = mx::reshape(
                mx::astype(mx::argmax(mx::reshape(logits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});

            reset_mtp_state();
            mtp_prefill_from_target(ids, hyper_final, next_tok);
            mx::async_eval({*mtp_.seed_tok, *mtp_.seed_hidden});
            mx::eval(next_tok);
            out_next_token = next_tok.item<int32_t>();
            return true;
        }

        if (mtp_.ready) mtp_.seeded = false;
        mx::array next_tok = run_llm_greedy_array(compiled, ids, &tokens, n_past);
        mx::eval(next_tok);
        out_next_token = next_tok.item<int32_t>();
        return true;
    }

    bool decode_greedy_steps(const CompiledIR&     compiled,
                             int32_t               first_token,
                             int                   n_past,
                             int                   n_steps,
                             int                   eos_id,
                             int                   bos_id,
                             bool                  stop_on_eos,
                             std::vector<int32_t>& out_tokens) override {
        out_tokens.clear();
        if (n_steps <= 0) return true;
        out_tokens.reserve(static_cast<size_t>(n_steps));
        return decode_greedy_impl(compiled, first_token, n_past, n_steps, eos_id, bos_id, stop_on_eos, &out_tokens, nullptr);
    }

    bool decode_greedy_steps_stream(const CompiledIR&                   compiled,
                                    int32_t                             first_token,
                                    int                                 n_past,
                                    int                                 n_steps,
                                    int                                 eos_id,
                                    int                                 bos_id,
                                    bool                                stop_on_eos,
                                    const std::function<bool(int32_t)>& on_token) override {
        if (n_steps <= 0) return true;
        return decode_greedy_impl(compiled, first_token, n_past, n_steps, eos_id, bos_id, stop_on_eos, nullptr, &on_token);
    }

    bool decode_greedy_impl(const CompiledIR&                   compiled,
                            int32_t                             first_token,
                            int                                 n_past,
                            int                                 n_steps,
                            int                                 eos_id,
                            int                                 bos_id,
                            bool                                stop_on_eos,
                            std::vector<int32_t>*               out_tokens,
                            const std::function<bool(int32_t)>* on_token) {
        std::vector<int32_t> merged_eos = compiled.eos_ids;
        for (int e : cfg_.get_int_vec("eos_ids")) {
            if (e >= 0 && std::find(merged_eos.begin(), merged_eos.end(), e) == merged_eos.end()) {
                merged_eos.push_back(static_cast<int32_t>(e));
            }
        }
        auto is_stop = [&](int32_t tid) {
            if (!stop_on_eos) return false;
            if (tid == eos_id || tid == bos_id) return true;
            return std::find(merged_eos.begin(), merged_eos.end(), tid) != merged_eos.end();
        };

        auto emit = [&](int32_t tid) -> bool {
            if (out_tokens) out_tokens->push_back(tid);
            if (is_stop(tid)) return false;
            if (on_token && *on_token && !(*on_token)(tid)) return false;
            return true;
        };

        if (!plan_built_) build_exec_plan(compiled);

        // MTP (Multi-Token Prediction) 投机解码主循环：
        // 自回归草案 K_draft 个 token -> 单次目标模型 L=K_draft+1 批量验证 -> O(1) 精确状态回滚 (GDN/PLE/QSA/MTP)
        if (mtp_.ready) {
            return decode_greedy_steps_mtp(compiled, first_token, n_past, n_steps, is_stop, out_tokens, on_token);
        }

        // 含 PLE N-gram CPU 查表的模型（如 Qwen4）：跨步 Layer-0 async_eval 流水线！
        if (!ple_tables_.empty()) {
            const bool can_pipe_l0 = can_pipe_l0_;
            std::vector<int32_t> one_tok(1);
            one_tok[0] = first_token;

            if (!can_pipe_l0) {
                int32_t cur_in = first_token;
                for (int s = 0; s < n_steps; ++s) {
                    one_tok[0] = cur_in;
                    mx::array ids(one_tok.data(), {1}, mx::int32);
                    mx::array nxt = run_llm_greedy_array(compiled, ids, &one_tok, n_past + s);
                    mx::eval(nxt);
                    const int32_t tid = nxt.item<int32_t>();
                    if (!emit(tid)) return true;
                    cur_in = tid;
                }
                return true;
            }

            mx::array cur_tok = run_llm_greedy_array(compiled, mx::array(one_tok.data(), {1}, mx::int32), &one_tok, n_past);
            mx::async_eval(cur_tok);

            for (int s = 1; s < n_steps; ++s) {
                mx::array saved_conv = gdn_plans_[0].conv_state;
                mx::array saved_ssm  = gdn_plans_[0].ssm_state;

                std::vector<std::optional<mx::array>> next_slots(num_slots_);
                next_slots[static_cast<size_t>(tokens_slot_id_)] = cur_tok;
                int nt_next = 1;
                run_llm_plan_range(compiled, next_slots, 0, static_cast<size_t>(ple_step_idx_),
                                   nullptr, n_past + s, nt_next, /*can_slice_tail=*/false);
                mx::async_eval(*next_slots[static_cast<size_t>(ple_input_slot_)]);

                const int32_t tid = cur_tok.item<int32_t>();
                if (!emit(tid)) {
                    mx::eval(*next_slots[static_cast<size_t>(ple_input_slot_)]);
                    gdn_plans_[0].conv_state = std::move(saved_conv);
                    gdn_plans_[0].ssm_state  = std::move(saved_ssm);
                    return true;
                }

                one_tok[0] = tid;
                run_llm_plan_range(compiled, next_slots, static_cast<size_t>(ple_step_idx_), plan_.size(),
                                   &one_tok, n_past + s, nt_next, /*can_slice_tail=*/false);
                mx::array logits = *next_slots[static_cast<size_t>(logits_slot_id_)];
                mx::array nxt_tok = mx::reshape(
                    mx::astype(mx::argmax(mx::reshape(logits, {-1}), -1), mx::int32), {1});
                mx::async_eval(nxt_tok);
                cur_tok = std::move(nxt_tok);
            }

            const int32_t last_tid = cur_tok.item<int32_t>();
            emit(last_tid);
            return true;
        }

        // 标准 LLM（如 Qwen2 / Gemma-3）：1-step async_eval GPU 流水线，彻底消除 CPU 构图与 GPU 计算空泡
        ensure_paired_kv_capacity(n_past + n_steps + 2);
        mx::array cur_tok = run_llm_greedy_array(compiled, mx::array(&first_token, {1}, mx::int32), nullptr, n_past);
        mx::async_eval(cur_tok);

        for (int s = 1; s < n_steps; ++s) {
            mx::array nxt_tok = run_llm_greedy_array(compiled, cur_tok, nullptr, n_past + s);
            mx::async_eval(nxt_tok);

            const int32_t tid = cur_tok.item<int32_t>();
            if (!emit(tid)) {
                mx::eval(nxt_tok);
                return true;
            }
            cur_tok = std::move(nxt_tok);
        }

        const int32_t last_tid = cur_tok.item<int32_t>();
        emit(last_tid);
        return true;
    }

    // 10. 同头多请求（Shared-Prefix Multi-Request）批执行：
    //     - 标准 GQA 架构 (Qwen2/Llama): Phase 1 单份前缀 KV [1, Hkv, P, D] + Phase 2 批量 Hydragen/Cascade Split Attention
    //     - 混合 SSM+QSA 架构 (Qwen4): Phase 1 单次前缀 + GDN/PLE 状态快照 + QSA 前缀 KV 零复制复用
    bool execute_shared_prefix_batch(const CompiledIR&                        base_compiled,
                                     const CompiledSharedPrefixIR&            sp_compiled,
                                     const std::vector<int32_t>&              prefix_tokens,
                                     const std::vector<std::vector<int32_t>>& suffixes,
                                     int                                      max_new_tokens,
                                     int                                      eos_id,
                                     int                                      bos_id,
                                     const std::vector<int>&                  eos_ids,
                                     SharedPrefixResult&                      out_result) override {
        out_result = SharedPrefixResult{};
        if (prefix_tokens.empty() || suffixes.empty()) return false;
        if (!plan_built_) build_exec_plan(base_compiled);

        const int B = static_cast<int>(suffixes.size());
        const int P_orig = static_cast<int>(prefix_tokens.size());
        out_result.token_ids.resize(static_cast<size_t>(B));
        out_result.finish_reasons.assign(static_cast<size_t>(B), "stop");
        out_result.prefix_tokens        = P_orig;
        out_result.shared_kv_bytes      = sp_compiled.total_shared_kv_bytes;
        out_result.independent_kv_bytes = sp_compiled.independent_kv_bytes;
        out_result.saved_kv_bytes       = sp_compiled.saved_kv_bytes;
        out_result.kv_savings_pct       = sp_compiled.kv_savings_pct;

        std::vector<int32_t> merged_eos = base_compiled.eos_ids;
        for (int e : eos_ids) {
            if (e >= 0 && std::find(merged_eos.begin(), merged_eos.end(), e) == merged_eos.end()) {
                merged_eos.push_back(static_cast<int32_t>(e));
            }
        }
        for (int e : cfg_.get_int_vec("eos_ids")) {
            if (e >= 0 && std::find(merged_eos.begin(), merged_eos.end(), e) == merged_eos.end()) {
                merged_eos.push_back(static_cast<int32_t>(e));
            }
        }
        auto is_stop = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            return std::find(merged_eos.begin(), merged_eos.end(), tid) != merged_eos.end();
        };

        // ---- 路径 B：混合架构（如 Qwen4 GDN+PLE+QSA）：单次前缀 Prefill + GDN/PLE 状态快照 + QSA KV 复用 ----
        if (!sp_compiled.uses_cascade_attention || !ple_tables_.empty() || !gdn_plans_.empty()) {
            out_result.used_cascade_batch = false;
            reset_caches();
            const bool saved_mtp_ready = mtp_.ready;
            mtp_.ready = false; // 保证快照与复用的确定性

            int32_t prefix_next = 0;
            auto t0 = std::chrono::steady_clock::now();
            if (!execute_greedy(base_compiled, prefix_tokens, 0, prefix_next)) {
                mtp_.ready = saved_mtp_ready;
                return false;
            }
            auto t1 = std::chrono::steady_clock::now();
            out_result.prefix_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // 快照前缀结束时的 GDN/PLE 状态（QSA KV[0..P) 保持单份原位共享）
            std::vector<mx::array> saved_gdn_conv, saved_gdn_ssm, saved_ple_conv;
            std::vector<std::vector<int64_t>> saved_ple_hist;
            saved_gdn_conv.reserve(gdn_plans_.size());
            saved_gdn_ssm.reserve(gdn_plans_.size());
            for (const auto& g : gdn_plans_) {
                saved_gdn_conv.push_back(g.conv_state);
                saved_gdn_ssm.push_back(g.ssm_state);
            }
            saved_ple_conv.reserve(ple_plans_.size());
            for (const auto& p : ple_plans_) saved_ple_conv.push_back(p.conv_state);
            saved_ple_hist.reserve(ple_tables_.size());
            for (const auto& tbl : ple_tables_) saved_ple_hist.push_back(tbl.save_history());

            double sum_suf_ms = 0.0, sum_dec_ms = 0.0;
            for (int b = 0; b < B; ++b) {
                for (size_t i = 0; i < gdn_plans_.size(); ++i) {
                    gdn_plans_[i].conv_state = saved_gdn_conv[i];
                    gdn_plans_[i].ssm_state  = saved_gdn_ssm[i];
                }
                for (size_t i = 0; i < ple_plans_.size(); ++i) ple_plans_[i].conv_state = saved_ple_conv[i];
                for (size_t i = 0; i < ple_tables_.size(); ++i) ple_tables_[i].restore_history(saved_ple_hist[i]);
                for (auto& q : qsa_plans_) trim_qsa_block_cache(q, P_orig);

                const auto& suf = suffixes[static_cast<size_t>(b)];
                out_result.suffix_tokens_total += static_cast<int>(suf.size());
                int32_t first_tok = prefix_next;
                int     n_past    = P_orig;
                if (!suf.empty()) {
                    auto ts0 = std::chrono::steady_clock::now();
                    if (!execute_greedy(base_compiled, suf, P_orig, first_tok)) {
                        mtp_.ready = saved_mtp_ready;
                        return false;
                    }
                    auto ts1 = std::chrono::steady_clock::now();
                    sum_suf_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                    n_past = P_orig + static_cast<int>(suf.size());
                }
                if (max_new_tokens <= 0 || is_stop(first_tok)) {
                    out_result.finish_reasons[static_cast<size_t>(b)] = (max_new_tokens <= 0) ? "length" : "stop";
                    continue;
                }
                out_result.token_ids[static_cast<size_t>(b)].push_back(first_tok);
                out_result.completion_tokens_total += 1;
                if (max_new_tokens > 1) {
                    std::vector<int32_t> rest;
                    auto td0 = std::chrono::steady_clock::now();
                    if (!decode_greedy_steps(base_compiled, first_tok, n_past, max_new_tokens - 1,
                                             eos_id, bos_id, true, rest)) {
                        mtp_.ready = saved_mtp_ready;
                        return false;
                    }
                    auto td1 = std::chrono::steady_clock::now();
                    sum_dec_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
                    bool hit_stop = false;
                    for (int32_t tid : rest) {
                        if (is_stop(tid)) { hit_stop = true; break; }
                        out_result.token_ids[static_cast<size_t>(b)].push_back(tid);
                        out_result.completion_tokens_total += 1;
                    }
                    out_result.finish_reasons[static_cast<size_t>(b)] = hit_stop ? "stop" : "length";
                } else {
                    out_result.finish_reasons[static_cast<size_t>(b)] = "length";
                }
            }
            mtp_.ready = saved_mtp_ready;
            out_result.suffix_prefill_ms = sum_suf_ms;
            out_result.decode_ms         = sum_dec_ms;
            return true;
        }

        // ---- 路径 A：标准 GQA Transformer — 完整 Hydragen / Cascade Split Attention 批量执行 ----
        // 查找 CASCADE_GQA_ATTENTION 绑定的共享前缀 K/V 缓存名
        std::string k_cache_name, v_cache_name;
        for (const auto& op : sp_compiled.suffix_compiled.ir.ops) {
            if (op.op == OpType::CASCADE_GQA_ATTENTION && op.cache_refs.size() >= 2) {
                k_cache_name = op.cache_refs[0];
                v_cache_name = op.cache_refs[1];
                break;
            }
        }
        auto kit = cache_banks_.find(k_cache_name);
        auto vit = cache_banks_.find(v_cache_name);
        const int hdim = resolve_head_dim();
        if (kit == cache_banks_.end() || vit == cache_banks_.end() || (hdim % 32 != 0) || hdim > 256) {
            return Backend::execute_shared_prefix_batch(
                base_compiled, sp_compiled, prefix_tokens, suffixes,
                max_new_tokens, eos_id, bos_id, eos_ids, out_result);
        }

        // 若存在空后缀且前缀长度 >= 2，将前缀末 token 移入所有后缀头部，确保每个后缀长度 S_b >= 1
        std::vector<int32_t> eff_prefix = prefix_tokens;
        std::vector<std::vector<int32_t>> eff_suffixes = suffixes;
        bool has_empty_suf = false;
        for (const auto& s : eff_suffixes) {
            if (s.empty()) { has_empty_suf = true; break; }
        }
        if (has_empty_suf) {
            if (eff_prefix.size() < 2) {
                return Backend::execute_shared_prefix_batch(
                    base_compiled, sp_compiled, prefix_tokens, suffixes,
                    max_new_tokens, eos_id, bos_id, eos_ids, out_result);
            }
            int32_t pivot = eff_prefix.back();
            eff_prefix.pop_back();
            for (auto& s : eff_suffixes) {
                s.insert(s.begin(), pivot);
            }
        }

        const int P_eff = static_cast<int>(eff_prefix.size());
        int S_max = 0;
        std::vector<int32_t> suf_lens_host(static_cast<size_t>(B), 0);
        for (int b = 0; b < B; ++b) {
            int sb = static_cast<int>(eff_suffixes[static_cast<size_t>(b)].size());
            suf_lens_host[static_cast<size_t>(b)] = sb;
            S_max = std::max(S_max, sb);
            out_result.suffix_tokens_total += static_cast<int>(suffixes[static_cast<size_t>(b)].size());
        }

        CacheBank* k_bank = &kit->second;
        CacheBank* v_bank = &vit->second;
        const int  n_layers = cfg_.get_int("n_layer", 0);
        const int  n_kv     = cfg_.get_int("n_head_kv", 0);
        const mx::Dtype kv_dtype = k_bank->dtype;

        // 1. Phase 1 (B=1): 单次执行共同前缀图，仅在显存中生成 1 份共享 prefix_k / prefix_v [1, Hkv, P_eff, D]
        reset_caches();
        auto tp0 = std::chrono::steady_clock::now();
        {
            mx::array p_ids(eff_prefix.data(), {P_eff}, mx::int32);
            mx::array p_logits = run_llm_plan(base_compiled, p_ids, &eff_prefix, 0);
            sync_paired_kv_to_banks();
            std::vector<mx::array> eval_p;
            eval_p.reserve(static_cast<size_t>(n_layers) * 2 + 1);
            eval_p.push_back(p_logits);
            for (int l = 0; l < n_layers; ++l) {
                eval_p.push_back(k_bank->layers[static_cast<size_t>(l)]);
                eval_p.push_back(v_bank->layers[static_cast<size_t>(l)]);
            }
            mx::eval(eval_p);
        }
        auto tp1 = std::chrono::steady_clock::now();
        out_result.prefix_prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        std::vector<mx::array> prefix_k, prefix_v;
        prefix_k.reserve(static_cast<size_t>(n_layers));
        prefix_v.reserve(static_cast<size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            prefix_k.push_back(mx::slice(k_bank->layers[static_cast<size_t>(l)],
                                         {0, 0, 0, 0}, {1, n_kv, P_eff, hdim}));
            prefix_v.push_back(mx::slice(v_bank->layers[static_cast<size_t>(l)],
                                         {0, 0, 0, 0}, {1, n_kv, P_eff, hdim}));
        }

        // 2. Phase 2 私有后缀 KV 分配：每层仅分配 [B, Hkv, S_cap, D]，绝不复制 P_eff 前缀！
        const int S_cap = S_max + std::max(1, max_new_tokens);
        std::vector<mx::array> priv_k, priv_v;
        priv_k.reserve(static_cast<size_t>(n_layers));
        priv_v.reserve(static_cast<size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            priv_k.push_back(mx::zeros({B, n_kv, S_cap, hdim}, kv_dtype));
            priv_v.push_back(mx::zeros({B, n_kv, S_cap, hdim}, kv_dtype));
        }

        // 精确回填实际 GPU KV 内存占用
        const size_t el_bytes = mx::size_of(kv_dtype);
        const size_t kv_per_tok_all_layers =
            static_cast<size_t>(n_layers) * 2u * static_cast<size_t>(n_kv) * static_cast<size_t>(hdim) * el_bytes;
        out_result.shared_kv_bytes      = (static_cast<size_t>(P_eff) + static_cast<size_t>(B) * static_cast<size_t>(S_cap)) * kv_per_tok_all_layers;
        out_result.independent_kv_bytes = static_cast<size_t>(B) * (static_cast<size_t>(P_eff) + static_cast<size_t>(S_cap)) * kv_per_tok_all_layers;
        out_result.saved_kv_bytes       = (out_result.independent_kv_bytes > out_result.shared_kv_bytes)
                                              ? (out_result.independent_kv_bytes - out_result.shared_kv_bytes)
                                              : 0;
        out_result.kv_savings_pct       = (out_result.independent_kv_bytes > 0)
                                              ? (100.0 * static_cast<double>(out_result.saved_kv_bytes) /
                                                 static_cast<double>(out_result.independent_kv_bytes))
                                              : 0.0;
        out_result.used_cascade_batch   = true;

        // 3. Phase 2a: B 路并发后缀 Prefill ([B, S_max])，右填充并按 S_b-1 精准提取各自末 token logits
        std::vector<int32_t> suf_mat(static_cast<size_t>(B) * static_cast<size_t>(S_max), 0);
        std::vector<int32_t> last_idx_host(static_cast<size_t>(B), 0);
        for (int b = 0; b < B; ++b) {
            const auto& s = eff_suffixes[static_cast<size_t>(b)];
            for (size_t t = 0; t < s.size(); ++t) {
                suf_mat[static_cast<size_t>(b) * static_cast<size_t>(S_max) + t] = s[t];
            }
            last_idx_host[static_cast<size_t>(b)] = static_cast<int32_t>(s.size() - 1);
        }

        mx::array suf_ids_gpu(suf_mat.data(), {B, S_max}, mx::int32);
        mx::array suf_lens_gpu(suf_lens_host.data(), {B}, mx::int32);
        mx::array last_idx_gpu(last_idx_host.data(), {B, 1, 1}, mx::int32);
        mx::array prefill_pos_gpu = mx::full({B}, P_eff, mx::int32);

        auto ts0 = std::chrono::steady_clock::now();
        mx::array suf_logits = run_shared_prefix_phase2_step(
            suf_ids_gpu, B, S_max, /*write_pos=*/0, /*s_cur=*/S_max,
            S_max, S_cap, /*is_decode=*/false, prefill_pos_gpu, suf_lens_gpu,
            &last_idx_gpu, k_bank, v_bank, prefix_k, prefix_v, priv_k, priv_v);
        mx::array cur_toks = mx::reshape(
            mx::astype(mx::argmax(mx::reshape(suf_logits, {B, cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {B});
        mx::eval(cur_toks);
        auto ts1 = std::chrono::steady_clock::now();
        out_result.suffix_prefill_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        std::vector<bool> finished(static_cast<size_t>(B), false);
        int active_cnt = 0;
        {
            const int32_t* p = cur_toks.data<int32_t>();
            for (int b = 0; b < B; ++b) {
                if (max_new_tokens <= 0) {
                    finished[static_cast<size_t>(b)] = true;
                    out_result.finish_reasons[static_cast<size_t>(b)] = "length";
                } else if (is_stop(p[b])) {
                    finished[static_cast<size_t>(b)] = true;
                    out_result.finish_reasons[static_cast<size_t>(b)] = "stop";
                } else {
                    out_result.token_ids[static_cast<size_t>(b)].push_back(p[b]);
                    out_result.completion_tokens_total += 1;
                    if (max_new_tokens == 1) {
                        finished[static_cast<size_t>(b)] = true;
                        out_result.finish_reasons[static_cast<size_t>(b)] = "length";
                    } else {
                        ++active_cnt;
                    }
                }
            }
        }
        if (active_cnt == 0 || max_new_tokens <= 1) {
            return true;
        }

        // 4. Phase 2b: B 路并发异步流水线 Decode（模型权重仅读 1 次 + 单份共享前缀 KV 经 Cascade 核读 1 次！）
        std::vector<int32_t> pos_host(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            pos_host[static_cast<size_t>(b)] = P_eff + suf_lens_host[static_cast<size_t>(b)];
        }

        auto submit_decode = [&](const mx::array& in_toks_1d, int step) -> mx::array {
            std::vector<int32_t> step_pos(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) step_pos[static_cast<size_t>(b)] = pos_host[static_cast<size_t>(b)] + step;
            mx::array pos_gpu(step_pos.data(), {B}, mx::int32);
            mx::array ids_2d = mx::reshape(in_toks_1d, {B, 1});
            mx::array logits = run_shared_prefix_phase2_step(
                ids_2d, B, 1, /*write_pos=*/S_max + step, /*s_cur=*/S_max + step + 1,
                S_max, S_cap, /*is_decode=*/true, pos_gpu, suf_lens_gpu,
                nullptr, k_bank, v_bank, prefix_k, prefix_v, priv_k, priv_v);
            return mx::reshape(mx::astype(mx::argmax(mx::reshape(logits, {B, cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {B});
        };

        auto td0 = std::chrono::steady_clock::now();
        const int dec_steps = max_new_tokens - 1;
        mx::array pending_toks = submit_decode(cur_toks, 0);
        mx::async_eval(pending_toks);

        for (int step = 1; step < dec_steps; ++step) {
            mx::array next_pending = submit_decode(pending_toks, step);
            mx::async_eval(next_pending);

            mx::eval(pending_toks);
            const int32_t* p = pending_toks.data<int32_t>();
            active_cnt = 0;
            for (int b = 0; b < B; ++b) {
                if (finished[static_cast<size_t>(b)]) continue;
                if (is_stop(p[b])) {
                    finished[static_cast<size_t>(b)] = true;
                    out_result.finish_reasons[static_cast<size_t>(b)] = "stop";
                } else {
                    out_result.token_ids[static_cast<size_t>(b)].push_back(p[b]);
                    out_result.completion_tokens_total += 1;
                    ++active_cnt;
                }
            }
            if (active_cnt == 0) {
                mx::eval(next_pending);
                auto td1 = std::chrono::steady_clock::now();
                out_result.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                return true;
            }
            pending_toks = std::move(next_pending);
        }

        // 读回最后一步
        mx::eval(pending_toks);
        const int32_t* p = pending_toks.data<int32_t>();
        for (int b = 0; b < B; ++b) {
            if (finished[static_cast<size_t>(b)]) continue;
            if (is_stop(p[b])) {
                out_result.finish_reasons[static_cast<size_t>(b)] = "stop";
            } else {
                out_result.token_ids[static_cast<size_t>(b)].push_back(p[b]);
                out_result.completion_tokens_total += 1;
                out_result.finish_reasons[static_cast<size_t>(b)] = "length";
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        out_result.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        return true;
    }

    // Phase 2 批量执行单步（Suffix Prefill [B, S_max] 或 Batched Decode [B, 1]）：
    // 复用扁平化融合计划 + Hydragen/Cascade Split Attention（单份只读 prefix_k/v + 私有 priv_k/v）
    mx::array run_shared_prefix_phase2_step(const mx::array&          ids_2d,
                                            int                       B,
                                            int                       L,
                                            int                       write_pos,
                                            int                       s_cur,
                                            int                       s_max,
                                            int                       s_cap,
                                            bool                      is_decode,
                                            const mx::array&          pos_offsets_1d,
                                            const mx::array&          suf_lens_gpu,
                                            const mx::array*          last_idx_gpu,
                                            const CacheBank*          k_bank,
                                            const CacheBank*          v_bank,
                                            const std::vector<mx::array>& prefix_k,
                                            const std::vector<mx::array>& prefix_v,
                                            std::vector<mx::array>&   priv_k,
                                            std::vector<mx::array>&   priv_v) {
        const int hdim     = cached_head_dim_;
        const int n_head   = cached_n_head_;
        const int n_kv     = cached_n_head_kv_;
        const int gqa      = n_head / std::max(1, n_kv);
        const int tile_p   = (hdim <= 128) ? 16 : 8;
        const int p_len    = prefix_k[0].shape(2);
        const int n_splits = (p_len >= 128) ? std::clamp((p_len + 63) / 64, 1, 16) : 1;
        const mx::Dtype kv_dtype = k_bank->dtype;

        // 提前在循环外构造一次共享维参缓冲（避免 24 层重复分配）
        const int32_t pre_dims_host[4] = {B, L, p_len, n_splits};
        mx::array pre_dims_gpu(pre_dims_host, {4}, mx::int32);
        const int32_t suf_dims_host[6] = {L, s_cur, s_max, s_cap, n_splits, B};
        mx::array suf_dims_gpu(suf_dims_host, {6}, mx::int32);

        std::vector<std::optional<mx::array>> slots(num_slots_);
        slots[static_cast<size_t>(tokens_slot_id_)] = ids_2d;
        int cur_L = L;

        for (size_t sidx = 0; sidx < plan_.size(); ++sidx) {
            if (last_idx_gpu && cur_L > 1 && static_cast<int>(sidx) == plan_slice_step_idx_) {
                for (int sid : slice_live_slot_ids_) {
                    auto& opt = slots[static_cast<size_t>(sid)];
                    if (opt.has_value() && opt->ndim() == 3 && opt->shape(1) == cur_L) {
                        opt = mx::take_along_axis(*opt, *last_idx_gpu, 1); // [B, 1, D]
                    }
                }
                cur_L = 1;
            }

            const CompiledStep& st = plan_[sidx];
            if (st.kind == StepKind::FusedLinear) {
                const auto& fl = fused_linears_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fl.in_slot)];
                mx::array merged = mx::quantized_matmul(
                    x, fl.qw.w, fl.qw.scales, fl.qw.biases,
                    true, fl.qw.group_size, fl.qw.bits, fl.qw.mode);
                if (fl.bias.has_value()) merged = mx::add(merged, *fl.bias);
                auto parts = (fl.uniform_splits > 0)
                                 ? mx::split(merged, fl.uniform_splits, -1)
                                 : mx::split(merged, fl.split_indices, -1);
                for (size_t k = 0; k < fl.out_slots.size(); ++k) {
                    slots[static_cast<size_t>(fl.out_slots[k])] = std::move(parts[k]);
                }
                continue;
            }

            if (st.kind == StepKind::FusedDenseLinear) {
                const auto& fl = fused_dense_linears_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fl.in_slot)];
                mx::array merged = mx::matmul(x, mx::transpose(fl.w));
                if (fl.bias.has_value()) merged = mx::add(merged, *fl.bias);
                auto parts = (fl.uniform_splits > 0)
                                 ? mx::split(merged, fl.uniform_splits, -1)
                                 : mx::split(merged, fl.split_indices, -1);
                for (size_t k = 0; k < fl.out_slots.size(); ++k) {
                    slots[static_cast<size_t>(fl.out_slots[k])] = std::move(parts[k]);
                }
                continue;
            }

            if (st.kind == StepKind::FusedResidualRmsNorm) {
                const mx::array& x0 = *slots[static_cast<size_t>(st.in0)];
                const mx::array& x1 = *slots[static_cast<size_t>(st.in1)];
                if (st.dbias && x0.dtype() != mx::float32 && x0.shape(-1) <= 8192) {
                    auto res = run_res_rmsnorm(x0, x1, *st.dw, *st.dbias, cached_rms_eps_);
                    slots[static_cast<size_t>(st.out)]  = std::move(res[0]);
                    slots[static_cast<size_t>(st.out2)] = std::move(res[1]);
                } else {
                    auto res = compiled_add_rmsnorm_({x0, x1, *st.dw});
                    slots[static_cast<size_t>(st.out)]  = std::move(res[0]);
                    slots[static_cast<size_t>(st.out2)] = std::move(res[1]);
                }
                continue;
            }

            if (st.kind == StepKind::FusedPostNormResPreNorm) {
                const auto& fp = fused_postnorm_res_prenorms_[st.fused_idx];
                const mx::array& x_in  = *slots[static_cast<size_t>(fp.x_in_slot)];
                const mx::array& br_in = *slots[static_cast<size_t>(fp.br_in_slot)];
                auto res = run_postnorm_res_prenorm(x_in, br_in, *fp.w_post, *fp.w_pre, *fp.eps_arr, fp.eps);
                slots[static_cast<size_t>(fp.x_out_slot)] = std::move(res[0]);
                slots[static_cast<size_t>(fp.h_out_slot)] = std::move(res[1]);
                continue;
            }

            if (st.kind == StepKind::FusedGgufQKV) {
                const auto& fq = fused_gguf_qkvs_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fq.in_slot)];
                if (fq.homogeneous) {
                    mx::array merged = apply_gguf_linear(fq.merged_w, x, fq.merged_bias ? &(*fq.merged_bias) : nullptr);
                    auto parts = mx::split(merged, {fq.n_q, fq.n_q + fq.n_k}, -1);
                    slots[static_cast<size_t>(fq.q_slot)] = std::move(parts[0]);
                    slots[static_cast<size_t>(fq.k_slot)] = std::move(parts[1]);
                    slots[static_cast<size_t>(fq.v_slot)] = std::move(parts[2]);
                } else {
                    mx::array qk = apply_gguf_linear(fq.merged_w, x, nullptr);
                    auto parts = mx::split(qk, mx::Shape{fq.n_q}, -1);
                    slots[static_cast<size_t>(fq.q_slot)] = fq.q_b ? mx::add(parts[0], *fq.q_b) : std::move(parts[0]);
                    slots[static_cast<size_t>(fq.k_slot)] = fq.k_b ? mx::add(parts[1], *fq.k_b) : std::move(parts[1]);
                    slots[static_cast<size_t>(fq.v_slot)] = apply_gguf_linear(*fq.v_w, x, fq.v_b);
                }
                continue;
            }

            if (st.kind == StepKind::FusedGgufGateUp) {
                const auto& fg = fused_gguf_gateups_[st.fused_idx];
                slots[static_cast<size_t>(fg.out_slot)] =
                    apply_gguf_gateup(fg, *slots[static_cast<size_t>(fg.in_slot)]);
                continue;
            }

            if (st.kind == StepKind::FusedQKNormRopeKV) {
                const auto& fr = fused_qk_norm_rope_kvs_[st.fused_idx];
                mx::array q_in = *slots[static_cast<size_t>(fr.q_in_slot)];
                mx::array k_in = *slots[static_cast<size_t>(fr.k_in_slot)];
                mx::array v_in = *slots[static_cast<size_t>(fr.v_in_slot)];
                if (fr.has_qk_norm) {
                    q_in = mx::reshape(mx::fast::rms_norm(mx::reshape(q_in, {B, cur_L, fr.n_head, fr.head_dim}), *fr.q_norm_w, fr.eps), {B, cur_L, fr.n_head * fr.head_dim});
                    k_in = mx::reshape(mx::fast::rms_norm(mx::reshape(k_in, {B, cur_L, fr.n_head_kv, fr.head_dim}), *fr.k_norm_w, fr.eps), {B, cur_L, fr.n_head_kv * fr.head_dim});
                }
                mx::array q4 = mx::transpose(mx::reshape(q_in, {B, cur_L, fr.n_head, fr.head_dim}), {0, 2, 1, 3});
                mx::array k4 = mx::transpose(mx::reshape(k_in, {B, cur_L, fr.n_head_kv, fr.head_dim}), {0, 2, 1, 3});
                mx::array v4 = mx::transpose(mx::reshape(v_in, {B, cur_L, fr.n_head_kv, fr.head_dim}), {0, 2, 1, 3});
                q4 = mx::fast::rope(q4, fr.rope_dim, fr.interleaved, fr.rope_base, 1.0f, pos_offsets_1d);
                k4 = mx::fast::rope(k4, fr.rope_dim, fr.interleaved, fr.rope_base, 1.0f, pos_offsets_1d);
                if (k4.dtype() != kv_dtype) k4 = mx::astype(k4, kv_dtype);
                if (v4.dtype() != kv_dtype) v4 = mx::astype(v4, kv_dtype);
                const size_t l = static_cast<size_t>(fr.layer_idx);
                priv_k[l] = mx::slice_update(priv_k[l], k4, {0, 0, write_pos, 0}, {B, n_kv, write_pos + cur_L, hdim});
                priv_v[l] = mx::slice_update(priv_v[l], v4, {0, 0, write_pos, 0}, {B, n_kv, write_pos + cur_L, hdim});
                slots[static_cast<size_t>(fr.q_out_slot)] = std::move(q4);
                slots[static_cast<size_t>(fr.k_out_slot)] = priv_k[l];
                slots[static_cast<size_t>(fr.v_out_slot)] = priv_v[l];
                continue;
            }

            switch (st.op) {
                case OpType::EMBEDDING: {
                    const mx::array& ids = *slots[static_cast<size_t>(st.in0)];
                    if (st.gw) {
                        slots[static_cast<size_t>(st.out)] = apply_gguf_embed(*st.gw, ids);
                    } else if (st.qw) {
                        slots[static_cast<size_t>(st.out)] = mx::dequantize(
                            mx::take(st.qw->w, ids, 0),
                            mx::take(st.qw->scales, ids, 0),
                            mx::take(st.qw->biases, ids, 0),
                            st.qw->group_size, st.qw->bits, st.qw->mode);
                    } else {
                        slots[static_cast<size_t>(st.out)] = mx::take(*st.dw, ids, 0);
                    }
                    break;
                }
                case OpType::RMS_NORM: {
                    const float eps = cached_rms_eps_;
                    std::optional<mx::array> w_opt = st.dw ? std::optional<mx::array>(*st.dw) : std::nullopt;
                    slots[static_cast<size_t>(st.out)] =
                        mx::fast::rms_norm(*slots[static_cast<size_t>(st.in0)], w_opt, eps);
                    break;
                }
                case OpType::LINEAR: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    mx::array out = st.gw
                        ? apply_gguf_linear(*st.gw, x, st.dbias)
                        : (st.qw
                               ? mx::quantized_matmul(x, st.qw->w, st.qw->scales, st.qw->biases,
                                                      true, st.qw->group_size, st.qw->bits, st.qw->mode)
                               : mx::matmul(x, mx::transpose(*st.dw)));
                    if (!st.gw && st.dbias) out = mx::add(out, *st.dbias);
                    slots[static_cast<size_t>(st.out)] = std::move(out);
                    break;
                }
                case OpType::ROPE_NEOX: {
                    const mx::array& in = *slots[static_cast<size_t>(st.in0)];
                    const int n_h = in.shape(2) / hdim;
                    mx::array x4  = mx::transpose(mx::reshape(in, {B, cur_L, n_h, hdim}), {0, 2, 1, 3});
                    slots[static_cast<size_t>(st.out)] =
                        mx::fast::rope(x4, hdim, false, cached_rope_base_, 1.0f, pos_offsets_1d);
                    break;
                }
                case OpType::CACHE_APPEND: {
                    mx::array src = *slots[static_cast<size_t>(st.in0)];
                    if (src.dtype() != kv_dtype) src = mx::astype(src, kv_dtype);
                    if (src.ndim() == 3) {
                        src = mx::transpose(mx::reshape(src, {B, cur_L, n_kv, hdim}), {0, 2, 1, 3});
                    }
                    const size_t l = static_cast<size_t>(st.layer_idx);
                    if (st.cache == k_bank) {
                        priv_k[l] = mx::slice_update(priv_k[l], src,
                                                     {0, 0, write_pos, 0},
                                                     {B, n_kv, write_pos + cur_L, hdim});
                        slots[static_cast<size_t>(st.out)] = priv_k[l];
                    } else if (st.cache == v_bank) {
                        priv_v[l] = mx::slice_update(priv_v[l], src,
                                                     {0, 0, write_pos, 0},
                                                     {B, n_kv, write_pos + cur_L, hdim});
                        slots[static_cast<size_t>(st.out)] = priv_v[l];
                    }
                    break;
                }
                case OpType::GQA_ATTENTION:
                case OpType::CASCADE_GQA_ATTENTION: {
                    const size_t l = static_cast<size_t>(st.layer_idx);
                    mx::array q = *slots[static_cast<size_t>(st.in0)];
                    if (q.dtype() != kv_dtype) q = mx::astype(q, kv_dtype);
                    const mx::array& kp = prefix_k[l]; // [1, Hkv, P_eff, D] — 全批次共享 1 份！
                    const mx::array& vp = prefix_v[l];
                    const int p_len = kp.shape(2);

                    // Stage 1: Split-P Hydragen 共享前缀注意力（满载 M5 Max 全 GPU 核心 + 8 SG/TG 共享 SRAM 加载）
                    const int total_q = B * gqa * cur_L;
                    const int z_grid  = (total_q + 7) / 8;
                    auto pre_out = kernel_cascade_prefix_attn_(
                        {q, kp, vp, pre_dims_gpu},
                        {{n_splits, B, n_head, cur_L, hdim}, {n_splits, B, n_head, cur_L}},
                        {mx::float32, mx::float32},
                        {256, n_kv * n_splits, z_grid},
                        {256, 1, 1},
                        {{"T", kv_dtype}, {"HQ", n_head}, {"HKV", n_kv},
                         {"HDIM", hdim}, {"TILE_P", tile_p}},
                        std::nullopt, false, {});

                    // Stage 2: Split-P LSE 归约 + 私有后缀注意力合并（直接输出 [B, cur_L, n_embd]，零动态重编译）
                    slots[static_cast<size_t>(st.out)] = kernel_cascade_suffix_merge_(
                        {q, priv_k[l], priv_v[l], pre_out[0], pre_out[1], suf_lens_gpu, suf_dims_gpu},
                        {{B, cur_L, n_head * hdim}},
                        {kv_dtype},
                        {32, n_head, B * cur_L},
                        {32, 1, 1},
                        {{"T", kv_dtype}, {"HQ", n_head}, {"HKV", n_kv},
                         {"HDIM", hdim}, {"IS_DECODE", is_decode}},
                        std::nullopt, false, {})[0];
                    break;
                }
                case OpType::SWIGLU: {
                    slots[static_cast<size_t>(st.out)] = compiled_swiglu_({
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)]
                    })[0];
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    slots[static_cast<size_t>(st.out)] =
                        mx::add(*slots[static_cast<size_t>(st.in0)], *slots[static_cast<size_t>(st.in1)]);
                    break;
                }
                default:
                    break;
            }
        }

        mx::array logits = *slots[static_cast<size_t>(logits_slot_id_)];
        if (logits.ndim() == 3 && logits.shape(1) > 1 && last_idx_gpu) {
            logits = mx::take_along_axis(logits, *last_idx_gpu, 1);
        }
        return logits;
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        int in_dim = cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
        if (auto it = compiled.slot_feature_dims.find("inputs"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            in_dim = it->second;
        }
        int out_dim = cfg_.get_any_or<int>({"n_cls", "n_vocab"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            out_dim = it->second;
        }
        if (batch_size <= 0 || in_dim <= 0 || out_dim <= 0) return false;
        mx::array x(inputs.data(), {batch_size, in_dim}, mx::float32);
        mx::array logits = mx::astype(run_dense_forward(compiled, x, nullptr), mx::float32);
        mx::eval(logits);

        const size_t n = static_cast<size_t>(logits.size());
        out_logits.resize(n);
        std::memcpy(out_logits.data(), logits.data<float>(), n * sizeof(float));
        return true;
    }

    static bool check_differentiable_ir(const CompiledIR& compiled) {
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            const auto op = compiled.ir.ops[i].op;
            switch (op) {
                case OpType::WHERE:
                case OpType::TOPK:
                case OpType::MOE_DISPATCH:
                case OpType::SPARSE_MOE:
                case OpType::QSA_ATTENTION:
                case OpType::GATED_DELTANET:
                case OpType::PLE_LAYER:
                case OpType::HC_EXPAND:
                case OpType::HC_PRE_MIX:
                case OpType::HC_INJECT:
                case OpType::CASCADE_GQA_ATTENTION:
                    std::fprintf(stderr, "[llmoo/mlx] Backward error: operator '%s' (op #%zu) is non-differentiable or unsupported in autograd\n",
                                 op_type_name(op), i);
                    return false;
                default:
                    break;
            }
        }
        return true;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        if (!check_differentiable_ir(compiled)) return false;
        int in_dim = cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
        if (auto it = compiled.slot_feature_dims.find("inputs"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            in_dim = it->second;
        }
        if (batch_size <= 0 || in_dim <= 0 || param_order_.empty()) return false;

        mx::array x(inputs.data(), {batch_size, in_dim}, mx::float32);
        mx::array y(labels.data(), {batch_size}, mx::int32);

        std::vector<mx::array> pvals;
        std::vector<int> argnums;
        pvals.reserve(param_order_.size());
        argnums.reserve(param_order_.size());
        for (size_t i = 0; i < param_order_.size(); ++i) {
            pvals.push_back(dense_weights_.at(param_order_[i]));
            argnums.push_back(static_cast<int>(i));
        }

        auto loss_fn = [&](const std::vector<mx::array>& params) -> std::vector<mx::array> {
            std::unordered_map<std::string, mx::array> ov;
            ov.reserve(param_order_.size());
            for (size_t i = 0; i < param_order_.size(); ++i) {
                ov.emplace(param_order_[i], params[i]);
            }
            mx::array logits = run_dense_forward(compiled, x, &ov);
            mx::array loss   = mx::mean(mx::fast::cross_entropy(logits, y));
            return {loss, logits};
        };

        auto vg = mx::value_and_grad(loss_fn, argnums);
        auto [outputs, grads] = vg(pvals);
        mx::array loss   = outputs[0];
        mx::array logits = outputs[1];
        mx::array preds  = mx::argmax(logits, -1);
        mx::array corr   = mx::sum(mx::equal(preds, mx::astype(y, preds.dtype())));

        adam_step_ += 1;
        const float lr  = train_cfg.lr;
        const float wd  = train_cfg.weight_decay;
        const float b1  = train_cfg.beta1;
        const float b2  = train_cfg.beta2;
        const float eps = train_cfg.eps;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(adam_step_));

        std::vector<mx::array> eval_list;
        eval_list.reserve(param_order_.size() * 3 + 2);
        eval_list.push_back(loss);
        eval_list.push_back(corr);

        for (size_t i = 0; i < param_order_.size(); ++i) {
            const std::string& pname = param_order_[i];
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            mx::array& w = dense_weights_.at(pname);
            const mx::array& g = grads[i];

            if (train_cfg.optimizer == OptimizerType::SGD) {
                w = mx::subtract(w, mx::multiply(mx::array(lr), mx::add(g, mx::multiply(mx::array(wd), w))));
                eval_list.push_back(w);
            } else {
                auto [mit, _m] = adam_m_.try_emplace(pname, mx::zeros_like(w));
                auto [vit, _v] = adam_v_.try_emplace(pname, mx::zeros_like(w));
                mx::array& m = mit->second;
                mx::array& v = vit->second;
                m = mx::add(mx::multiply(mx::array(b1), m), mx::multiply(mx::array(1.0f - b1), g));
                v = mx::add(mx::multiply(mx::array(b2), v), mx::multiply(mx::array(1.0f - b2), mx::square(g)));
                mx::array mhat    = mx::divide(m, mx::array(bc1));
                mx::array vhat    = mx::divide(v, mx::array(bc2));
                mx::array decayed = mx::multiply(w, mx::array(1.0f - lr * wd));
                w = mx::subtract(decayed, mx::divide(mx::multiply(mx::array(lr), mhat),
                                                     mx::add(mx::sqrt(vhat), mx::array(eps))));
                eval_list.push_back(w);
                eval_list.push_back(m);
                eval_list.push_back(v);
            }
        }

        mx::eval(eval_list);
        plan_built_ = false;
        out_metrics.total    = batch_size;
        out_metrics.loss     = static_cast<double>(loss.item<float>());
        out_metrics.correct  = static_cast<int>(corr.item<uint32_t>());
        out_metrics.accuracy = static_cast<double>(out_metrics.correct) / static_cast<double>(batch_size);
        return true;
    }

    bool train_step_mse(const CompiledIR&         compiled,
                        const std::vector<float>& inputs,
                        const std::vector<float>& targets,
                        int                       batch_size,
                        const TrainConfig&        train_cfg,
                        TrainMetrics&             out_metrics,
                        float                     max_grad_norm = 0.0f) override {
        if (!check_differentiable_ir(compiled)) return false;
        int in_dim = cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
        if (auto it = compiled.slot_feature_dims.find("inputs"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            in_dim = it->second;
        }
        if (batch_size <= 0 || in_dim <= 0 || param_order_.empty() || targets.empty()) return false;

        mx::array x(inputs.data(), {batch_size, in_dim}, mx::float32);
        mx::array y_flat(targets.data(), {static_cast<int>(targets.size())}, mx::float32);

        std::vector<mx::array> pvals;
        std::vector<int> argnums;
        pvals.reserve(param_order_.size());
        argnums.reserve(param_order_.size());
        for (size_t i = 0; i < param_order_.size(); ++i) {
            pvals.push_back(dense_weights_.at(param_order_[i]));
            argnums.push_back(static_cast<int>(i));
        }

        auto loss_fn = [&](const std::vector<mx::array>& params) -> std::vector<mx::array> {
            std::unordered_map<std::string, mx::array> ov;
            ov.reserve(param_order_.size());
            for (size_t i = 0; i < param_order_.size(); ++i) {
                ov.emplace(param_order_[i], params[i]);
            }
            mx::array pred = mx::astype(run_dense_forward(compiled, x, &ov), mx::float32);
            mx::array y    = mx::reshape(y_flat, pred.shape());
            mx::array diff = mx::subtract(pred, y);
            mx::array loss = mx::mean(mx::multiply(diff, diff));
            return {loss};
        };

        auto vg = mx::value_and_grad(loss_fn, argnums);
        auto [outputs, grads] = vg(pvals);
        mx::array loss = outputs[0];

        mx::array grad_scale = mx::array(1.0f);
        if (max_grad_norm > 0.0f) {
            mx::array sum_sq = mx::array(0.0f);
            for (size_t i = 0; i < param_order_.size(); ++i) {
                if (is_weight_frozen(param_order_[i], train_cfg.frozen_weights)) continue;
                sum_sq = mx::add(sum_sq, mx::sum(mx::square(grads[i])));
            }
            mx::array gnorm = mx::sqrt(mx::add(sum_sq, mx::array(1e-12f)));
            grad_scale = mx::minimum(mx::array(1.0f), mx::divide(mx::array(max_grad_norm), gnorm));
        }

        adam_step_ += 1;
        const float lr  = train_cfg.lr;
        const float wd  = train_cfg.weight_decay;
        const float b1  = train_cfg.beta1;
        const float b2  = train_cfg.beta2;
        const float eps = train_cfg.eps;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(adam_step_));

        std::vector<mx::array> eval_list;
        eval_list.reserve(param_order_.size() * 3 + 1);
        eval_list.push_back(loss);

        for (size_t i = 0; i < param_order_.size(); ++i) {
            const std::string& pname = param_order_[i];
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            mx::array& w = dense_weights_.at(pname);
            mx::array g  = (max_grad_norm > 0.0f) ? mx::multiply(grads[i], grad_scale) : grads[i];

            if (train_cfg.optimizer == OptimizerType::SGD) {
                w = mx::subtract(w, mx::multiply(mx::array(lr), mx::add(g, mx::multiply(mx::array(wd), w))));
                eval_list.push_back(w);
            } else {
                auto [mit, _m] = adam_m_.try_emplace(pname, mx::zeros_like(w));
                auto [vit, _v] = adam_v_.try_emplace(pname, mx::zeros_like(w));
                mx::array& m = mit->second;
                mx::array& v = vit->second;
                m = mx::add(mx::multiply(mx::array(b1), m), mx::multiply(mx::array(1.0f - b1), g));
                v = mx::add(mx::multiply(mx::array(b2), v), mx::multiply(mx::array(1.0f - b2), mx::square(g)));
                mx::array mhat    = mx::divide(m, mx::array(bc1));
                mx::array vhat    = mx::divide(v, mx::array(bc2));
                mx::array decayed = mx::multiply(w, mx::array(1.0f - lr * wd));
                w = mx::subtract(decayed, mx::divide(mx::multiply(mx::array(lr), mhat),
                                                     mx::add(mx::sqrt(vhat), mx::array(eps))));
                eval_list.push_back(w);
                eval_list.push_back(m);
                eval_list.push_back(v);
            }
        }

        mx::eval(eval_list);
        plan_built_ = false;
        out_metrics.total    = batch_size;
        out_metrics.loss     = static_cast<double>(loss.item<float>());
        out_metrics.correct  = 0;
        out_metrics.accuracy = 0.0;
        return true;
    }

    bool train_step_tokens(const CompiledIR&           compiled,
                           const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& targets,
                           const TrainConfig&          train_cfg,
                           TrainMetrics&               out_metrics,
                           float                       max_grad_norm = 0.0f) override {
        if (!check_differentiable_ir(compiled)) return false;
        const int seq_len = static_cast<int>(tokens.size());
        if (seq_len <= 0 || targets.size() != tokens.size() || param_order_.empty()) return false;

        mx::array tok_arr(tokens.data(), {seq_len}, mx::int32);
        mx::array tgt_arr(targets.data(), {seq_len}, mx::int32);

        std::vector<mx::array> pvals;
        std::vector<int> argnums;
        pvals.reserve(param_order_.size());
        argnums.reserve(param_order_.size());
        for (size_t i = 0; i < param_order_.size(); ++i) {
            pvals.push_back(dense_weights_.at(param_order_[i]));
            argnums.push_back(static_cast<int>(i));
        }

        auto loss_fn = [&](const std::vector<mx::array>& params) -> std::vector<mx::array> {
            std::unordered_map<std::string, mx::array> ov;
            ov.reserve(param_order_.size());
            for (size_t i = 0; i < param_order_.size(); ++i) {
                ov.emplace(param_order_[i], params[i]);
            }
            ExecCtx ectx;
            ectx.n_tokens       = seq_len;
            ectx.n_past         = 0;
            ectx.head_dim       = resolve_head_dim();
            ectx.param_override = &ov;
            ectx.slots.emplace("tokens", tok_arr);
            for (const auto& node : compiled.ir.ops) {
                if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING || node.op == OpType::CACHE_SET) {
                    mx::array src = ectx.slots.at(node.in0);
                    if (src.ndim() == 3 && ectx.head_dim > 0) {
                        auto cit = cache_banks_.find(node.weight);
                        if (cit != cache_banks_.end() && cit->second.sdpa_layout) {
                            src = mx::transpose(mx::reshape(src, {1, seq_len, cit->second.n_head_kv, cit->second.head_dim}), {0, 2, 1, 3});
                        } else if (node.op != OpType::CACHE_SET && src.shape(2) % ectx.head_dim == 0) {
                            const int n_kv = src.shape(2) / ectx.head_dim;
                            src = mx::transpose(mx::reshape(src, {1, seq_len, n_kv, ectx.head_dim}), {0, 2, 1, 3});
                        }
                    }
                    ectx.slots.insert_or_assign(node.out, std::move(src));
                    continue;
                }
                dispatch_op(*this, node, ectx);
            }
            mx::array logits_raw = mx::astype(ectx.slots.at("logits"), mx::float32);
            mx::array logits     = (logits_raw.ndim() != 2)
                                       ? mx::reshape(logits_raw, {seq_len, logits_raw.shape(-1)})
                                       : logits_raw;
            mx::array loss       = mx::mean(mx::fast::cross_entropy(logits, tgt_arr));
            return {loss, logits};
        };

        auto vg = mx::value_and_grad(loss_fn, argnums);
        auto [outputs, grads] = vg(pvals);
        mx::array loss   = outputs[0];
        mx::array logits = outputs[1];
        mx::array preds  = mx::argmax(logits, -1);
        mx::array corr   = mx::sum(mx::equal(preds, mx::astype(tgt_arr, preds.dtype())));

        mx::array grad_scale = mx::array(1.0f);
        if (max_grad_norm > 0.0f) {
            mx::array sum_sq = mx::array(0.0f);
            for (size_t i = 0; i < param_order_.size(); ++i) {
                if (is_weight_frozen(param_order_[i], train_cfg.frozen_weights)) continue;
                sum_sq = mx::add(sum_sq, mx::sum(mx::square(grads[i])));
            }
            mx::array gnorm = mx::sqrt(mx::add(sum_sq, mx::array(1e-12f)));
            grad_scale = mx::minimum(mx::array(1.0f), mx::divide(mx::array(max_grad_norm), gnorm));
        }

        adam_step_ += 1;
        const float lr  = train_cfg.lr;
        const float wd  = train_cfg.weight_decay;
        const float b1  = train_cfg.beta1;
        const float b2  = train_cfg.beta2;
        const float eps = train_cfg.eps;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(adam_step_));

        std::vector<mx::array> eval_list;
        eval_list.reserve(param_order_.size() * 3 + 2);
        eval_list.push_back(loss);
        eval_list.push_back(corr);

        for (size_t i = 0; i < param_order_.size(); ++i) {
            const std::string& pname = param_order_[i];
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            mx::array& w = dense_weights_.at(pname);
            mx::array g  = (max_grad_norm > 0.0f) ? mx::multiply(grads[i], grad_scale) : grads[i];

            if (train_cfg.optimizer == OptimizerType::SGD) {
                w = mx::subtract(w, mx::multiply(mx::array(lr), mx::add(g, mx::multiply(mx::array(wd), w))));
                eval_list.push_back(w);
            } else {
                auto [mit, _m] = adam_m_.try_emplace(pname, mx::zeros_like(w));
                auto [vit, _v] = adam_v_.try_emplace(pname, mx::zeros_like(w));
                mx::array& m = mit->second;
                mx::array& v = vit->second;
                m = mx::add(mx::multiply(mx::array(b1), m), mx::multiply(mx::array(1.0f - b1), g));
                v = mx::add(mx::multiply(mx::array(b2), v), mx::multiply(mx::array(1.0f - b2), mx::square(g)));
                mx::array mhat    = mx::divide(m, mx::array(bc1));
                mx::array vhat    = mx::divide(v, mx::array(bc2));
                mx::array decayed = mx::multiply(w, mx::array(1.0f - lr * wd));
                w = mx::subtract(decayed, mx::divide(mx::multiply(mx::array(lr), mhat),
                                                     mx::add(mx::sqrt(vhat), mx::array(eps))));
                eval_list.push_back(w);
                eval_list.push_back(m);
                eval_list.push_back(v);
            }
        }

        mx::eval(eval_list);
        plan_built_ = false;
        out_metrics.total    = seq_len;
        out_metrics.loss     = static_cast<double>(loss.item<float>());
        out_metrics.correct  = static_cast<int>(corr.item<uint32_t>());
        out_metrics.accuracy = static_cast<double>(out_metrics.correct) / static_cast<double>(seq_len);
        return true;
    }

    bool export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const override {
        if (dense_weights_.empty() && qweights_.empty() && gguf_weights_.empty()) return false;
        out_tensors.clear();
        out_tensors.reserve(dense_weights_.size() + qweights_.size() + gguf_weights_.size());

        std::unordered_set<std::string> emitted;
        auto push_array = [&](const std::string& name, const mx::array& src) {
            if (!emitted.insert(name).second) return;
            mx::array a = mx::contiguous(mx::astype(src, mx::float32));
            mx::eval(a);
            std::vector<int64_t> llmoo_dims;
            llmoo_dims.reserve(static_cast<size_t>(a.ndim()));
            if (a.ndim() <= 1) {
                llmoo_dims.push_back(a.ndim() == 1 ? a.shape(0) : 1);
            } else if (a.ndim() == 4) {
                llmoo_dims = {a.shape(3), a.shape(1), a.shape(2), a.shape(0)};
            } else {
                for (int d = a.ndim() - 1; d >= 0; --d) {
                    llmoo_dims.push_back(a.shape(d));
                }
            }
            const size_t n = a.size();
            std::vector<float> host(n);
            if (n > 0) std::memcpy(host.data(), a.data<float>(), n * sizeof(float));
            out_tensors.push_back(io::ExportTensorF32{name, std::move(llmoo_dims), std::move(host)});
        };

        for (const auto& name : param_order_) {
            auto it = dense_weights_.find(name);
            if (it != dense_weights_.end()) push_array(name, it->second);
        }
        for (const auto& [name, arr] : dense_weights_) {
            push_array(name, arr);
        }
        for (const auto& [name, qw] : qweights_) {
            if (emitted.count(name)) continue;
            mx::array dq = mx::dequantize(qw.w, qw.scales, qw.biases, qw.group_size, qw.bits, qw.mode);
            push_array(name, dq);
        }
        for (const auto& [name, gw] : gguf_weights_) {
            if (emitted.count(name)) continue;
            mx::array dq = dequant_gguf_f16(gw);
            push_array(name, dq);
        }
        return !out_tensors.empty();
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        if (dense_weights_.empty()) return false;
        std::unordered_map<std::string, mx::array> out_arrs;
        for (const auto& name : param_order_) {
            out_arrs.emplace(name, mx::contiguous(dense_weights_.at(name)));
        }
        std::unordered_map<std::string, mx::GGUFMetaData> meta;
        meta["general.architecture"] = cfg.arch;
        meta["llmoo.config_json"]    = cfg.to_json();
        for (const auto& [k, v] : cfg.raw().items()) {
            if (k == "n_ctx" || k == "llmoo.config_json") continue;
            const std::string full_key = (k.find('.') != std::string::npos) ? k : (cfg.arch + "." + k);
            if (v.is_boolean()) {
                meta[full_key] = mx::array(v.get<bool>());
            } else if (v.is_number_integer()) {
                meta[full_key] = mx::array(static_cast<int32_t>(v.get<int64_t>()));
            } else if (v.is_number_float()) {
                meta[full_key] = mx::array(static_cast<float>(v.get<double>()));
            } else if (v.is_string()) {
                meta[full_key] = v.get<std::string>();
            }
        }
        if (cfg.get_int("n_embd", 0) > 0)  meta[cfg.arch + ".embedding_length"]    = mx::array(static_cast<uint32_t>(cfg.get_int("n_embd")));
        if (cfg.get_int("n_ff", 0) > 0)    meta[cfg.arch + ".feed_forward_length"] = mx::array(static_cast<uint32_t>(cfg.get_int("n_ff")));
        if (cfg.get_int("n_layer", 0) > 0) meta[cfg.arch + ".block_count"]         = mx::array(static_cast<uint32_t>(cfg.get_int("n_layer")));
        if (cfg.get_int("n_vocab", 0) > 0) meta[cfg.arch + ".vocab_size"]          = mx::array(static_cast<uint32_t>(cfg.get_int("n_vocab")));
        try {
            mx::save_gguf(gguf_path, std::move(out_arrs), std::move(meta));
            return true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[llmoo/mlx] mx::save_gguf failed: %s\n", ex.what());
            return false;
        }
    }

    // ========================================================================
    // 编译期算子完备性分发接口（供密集训练图 / 通用路径使用）
    // ========================================================================
    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        const mx::array& ids = c.slots.at(node.in0);
        if (const NativeGgufWeight* gw = lookup_gguf(node.weight)) {
            c.slots.insert_or_assign(node.out, mx::expand_dims(apply_gguf_embed(*gw, ids), 0));
        } else if (const QuantWeight* qw = lookup_quant(node.weight)) {
            mx::array emb = mx::dequantize(mx::take(qw->w, ids, 0),
                                           mx::take(qw->scales, ids, 0),
                                           mx::take(qw->biases, ids, 0),
                                           qw->group_size, qw->bits, qw->mode);
            c.slots.insert_or_assign(node.out, mx::expand_dims(emb, 0));
        } else {
            c.slots.insert_or_assign(node.out, mx::expand_dims(mx::take(lookup_dense(node.weight, c), ids, 0), 0));
        }
    }

    void op_RMS_NORM(const OpNode& node, ExecCtx& c) {
        const mx::array& in = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : cfg_.get_float("rms_eps", 1e-6f);
        std::optional<mx::array> w_opt;
        if (!node.weight.empty()) {
            mx::array w = lookup_dense(node.weight, c);
            if (node.attr.add_one_weight) w = mx::add(mx::array(1.0f, w.dtype()), w);
            w_opt = std::move(w);
        }
        const int last_d = in.shape(-1);
        const int ndim_w = w_opt ? w_opt->shape(0)
                                 : ((node.attr.head_dim > 0) ? node.attr.head_dim : last_d);
        if (ndim_w > 0 && last_d > ndim_w && (last_d % ndim_w) == 0) {
            mx::Shape rsh = in.shape();
            rsh.back() = last_d / ndim_w;
            rsh.push_back(ndim_w);
            mx::array y = mx::fast::rms_norm(mx::reshape(in, rsh), w_opt, eps);
            c.slots.insert_or_assign(node.out, mx::reshape(y, in.shape()));
        } else {
            c.slots.insert_or_assign(node.out, mx::fast::rms_norm(in, w_opt, eps));
        }
    }

    void op_LINEAR(const OpNode& node, ExecCtx& c) {
        const mx::array& x    = c.slots.at(node.in0);
        const mx::array* b    = node.bias.empty() ? nullptr : try_lookup_dense(node.bias, c);
        if (const NativeGgufWeight* gw = lookup_gguf(node.weight)) {
            c.slots.insert_or_assign(node.out, apply_gguf_linear(*gw, x, b));
            return;
        }
        const QuantWeight* qw = lookup_quant(node.weight);
        mx::array out = qw
            ? mx::quantized_matmul(x, qw->w, qw->scales, qw->biases, true, qw->group_size, qw->bits, qw->mode)
            : mx::matmul(x, mx::transpose(lookup_dense(node.weight, c)));
        if (b) out = mx::add(out, *b);
        c.slots.insert_or_assign(node.out, std::move(out));
    }

    // Shared MLX primitive helpers (used identically by dense/training op_* & LLM plan execution)
    static mx::array apply_pointwise_mlx(const mx::array& v, const OpNode& node, const mx::array* w) {
        auto cast_w = [&]() -> mx::array {
            return (w->dtype() == v.dtype()) ? *w : mx::astype(*w, v.dtype());
        };
        switch (node.op) {
            case OpType::RELU:
                return mx::maximum(v, mx::array(0.0f, v.dtype()));
            case OpType::GELU: {
                mx::array c = mx::multiply(mx::array(0.7978845608f, v.dtype()),
                                           mx::add(v, mx::multiply(mx::array(0.044715f, v.dtype()),
                                                                   mx::multiply(mx::multiply(v, v), v))));
                return mx::multiply(mx::multiply(mx::array(0.5f, v.dtype()), v),
                                    mx::add(mx::array(1.0f, v.dtype()), mx::tanh(mx::clip(c, mx::array(-15.0f, v.dtype()), mx::array(15.0f, v.dtype())))));
            }
            case OpType::SILU:
                return mx::multiply(v, mx::sigmoid(v));
            case OpType::SIGMOID:
                return mx::sigmoid(v);
            case OpType::TANH:
                return mx::tanh(mx::clip(v, mx::array(-15.0f, v.dtype()), mx::array(15.0f, v.dtype())));
            case OpType::EXP:
                return mx::exp(v);
            case OpType::LOG:
                return mx::log(mx::maximum(v, mx::array(1e-20f, v.dtype())));
            case OpType::SQRT:
                return mx::sqrt(mx::maximum(v, mx::array(0.0f, v.dtype())));
            case OpType::RSQRT:
                return mx::rsqrt(mx::maximum(v, mx::array(1e-20f, v.dtype())));
            case OpType::SQR:
                return mx::multiply(v, v);
            case OpType::ABS:
                return mx::abs(v);
            case OpType::NEG:
                return mx::negative(v);
            case OpType::COS:
                return mx::cos(v);
            case OpType::SIN:
                return mx::sin(v);
            case OpType::CLAMP:
                return mx::clip(v, mx::array(node.attr.clamp_min, v.dtype()), mx::array(node.attr.clamp_max, v.dtype()));
            case OpType::SOFTPLUS: {
                mx::array thr = mx::array(20.0f, v.dtype());
                mx::array sp  = mx::log1p(mx::exp(mx::minimum(v, thr)));
                return mx::where(mx::greater(v, thr), v, sp);
            }
            case OpType::ADD_SCALAR:
                return mx::add(v, mx::array(node.attr.scalar, v.dtype()));
            case OpType::SCALE:
                return w ? mx::multiply(v, cast_w()) : mx::multiply(v, mx::array(node.attr.scale, v.dtype()));
            case OpType::EW_ADD:
                return w ? mx::add(v, cast_w()) : v;
            case OpType::EW_SUB:
                return w ? mx::subtract(v, cast_w()) : v;
            case OpType::EW_MUL:
                return w ? mx::multiply(v, cast_w()) : v;
            case OpType::EW_DIV:
                return w ? mx::divide(v, cast_w()) : v;
            default:
                return v;
        }
    }

    static mx::array apply_binary_mlx(const mx::array& a, const mx::array& b_raw, OpType op, bool is_min) {
        mx::array b = (b_raw.dtype() == a.dtype()) ? b_raw : mx::astype(b_raw, a.dtype());
        switch (op) {
            case OpType::EW_ADD:    return mx::add(a, b);
            case OpType::EW_SUB:    return mx::subtract(a, b);
            case OpType::EW_MUL:    return mx::multiply(a, b);
            case OpType::EW_DIV:    return mx::divide(a, b);
            case OpType::EW_MINMAX: return is_min ? mx::minimum(a, b) : mx::maximum(a, b);
            default:                return mx::add(a, b);
        }
    }

    static mx::array apply_rope_2d_mlx(const mx::array& in,
                                       const OpNode&    node,
                                       int              hd,
                                       int              nh,
                                       float            rbase,
                                       const mx::array* freqs) {
        const bool was2d = (in.ndim() == 2);
        const int  L     = in.shape(in.ndim() - 2);
        const int  C     = in.shape(-1);
        const int  rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        const int  quarter   = rope_dims / 4;
        const int  axis_dims = quarter * 2;
        if (quarter <= 0) return in;

        int H = node.attr.in_h;
        int W = node.attr.in_w;
        if (H <= 0 && W <= 0) {
            H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(L)))));
            W = std::max(1, L / H);
        } else if (H <= 0) {
            H = std::max(1, L / W);
        } else if (W <= 0) {
            W = std::max(1, L / H);
        }
        const int hw = std::max(1, H * W);

        std::vector<float> freq_h(static_cast<size_t>(quarter));
        for (int j = 0; j < quarter; ++j) {
            freq_h[static_cast<size_t>(j)] =
                static_cast<float>(std::pow(static_cast<double>(rbase), -2.0 * j / axis_dims));
        }
        mx::array freq_arr(freq_h.data(), {1, 1, quarter}, mx::float32);
        if (freqs) {
            mx::array f32 = mx::astype(*freqs, mx::float32);
            if (f32.size() >= static_cast<size_t>(quarter)) {
                mx::array fsub = mx::reshape(mx::slice(mx::reshape(f32, {-1}), {0}, {quarter}), {1, 1, quarter});
                freq_arr = mx::where(mx::not_equal(fsub, mx::array(0.0f, mx::float32)),
                                     mx::divide(freq_arr, fsub), freq_arr);
            }
        }

        std::vector<float> py_h(static_cast<size_t>(L)), px_h(static_cast<size_t>(L));
        for (int t = 0; t < L; ++t) {
            const int pf = t % hw;
            py_h[static_cast<size_t>(t)] = static_cast<float>(pf / W);
            px_h[static_cast<size_t>(t)] = static_cast<float>(pf % W);
        }
        mx::array ang_y = mx::multiply(mx::array(py_h.data(), {L, 1, 1}, mx::float32), freq_arr);
        mx::array ang_x = mx::multiply(mx::array(px_h.data(), {L, 1, 1}, mx::float32), freq_arr);
        mx::array cy = mx::astype(mx::cos(ang_y), in.dtype());
        mx::array sy = mx::astype(mx::sin(ang_y), in.dtype());
        mx::array cx = mx::astype(mx::cos(ang_x), in.dtype());
        mx::array sx = mx::astype(mx::sin(ang_x), in.dtype());

        mx::array x3 = mx::reshape(in, {L, nh, hd});
        auto rot_axis = [&](const mx::array& part, const mx::array& cs, const mx::array& sn) -> mx::array {
            if (node.attr.rope_interleaved) {
                mx::array p2 = mx::reshape(part, {L, nh, quarter, 2});
                mx::array a  = mx::squeeze(mx::slice(p2, {0, 0, 0, 0}, {L, nh, quarter, 1}), -1);
                mx::array b  = mx::squeeze(mx::slice(p2, {0, 0, 0, 1}, {L, nh, quarter, 2}), -1);
                mx::array o0 = mx::subtract(mx::multiply(a, cs), mx::multiply(b, sn));
                mx::array o1 = mx::add(mx::multiply(a, sn), mx::multiply(b, cs));
                return mx::reshape(mx::stack({o0, o1}, -1), {L, nh, axis_dims});
            }
            mx::array a  = mx::slice(part, {0, 0, 0}, {L, nh, quarter});
            mx::array b  = mx::slice(part, {0, 0, quarter}, {L, nh, axis_dims});
            mx::array o0 = mx::subtract(mx::multiply(a, cs), mx::multiply(b, sn));
            mx::array o1 = mx::add(mx::multiply(a, sn), mx::multiply(b, cs));
            return mx::concatenate({o0, o1}, -1);
        };

        mx::array y_part = rot_axis(mx::slice(x3, {0, 0, 0}, {L, nh, axis_dims}), cy, sy);
        mx::array x_part = rot_axis(mx::slice(x3, {0, 0, axis_dims}, {L, nh, 2 * axis_dims}), cx, sx);
        std::vector<mx::array> pieces = {y_part, x_part};
        if (2 * axis_dims < hd) {
            pieces.push_back(mx::slice(x3, {0, 0, 2 * axis_dims}, {L, nh, hd}));
        }
        mx::array out = mx::concatenate(pieces, -1);
        return was2d ? mx::reshape(out, {L, C}) : mx::reshape(out, {1, L, C});
    }

    static mx::array apply_reduce_mlx(const mx::array& x, OpType op, int axis) {
        const int ax = (axis == 0 || axis == -2) ? -2 : -1;
        if (op == OpType::REDUCE_MEAN) return mx::mean(x, ax, true);
        if (op == OpType::REDUCE_SUM)  return mx::sum(x, ax, true);
        return mx::max(x, ax, true);
    }

    static mx::array apply_softmax_mlx(const mx::array& x, int axis) {
        const int ax = (axis == 0 || axis == -2) ? -2 : -1;
        return mx::softmax(x, ax);
    }

    static mx::array apply_matmul_mlx(const mx::array& a, const mx::array& b_raw, bool transpose_b) {
        mx::array b = (b_raw.dtype() == a.dtype()) ? b_raw : mx::astype(b_raw, a.dtype());
        if (transpose_b) b = mx::swapaxes(b, -1, -2);
        return mx::matmul(a, b);
    }

    static mx::array apply_concat_mlx(const std::vector<mx::array>& ins, int axis) {
        const int ax = (axis == 0 || axis == -2) ? -2 : -1;
        return mx::concatenate(ins, ax);
    }

    static mx::array apply_repeat_mlx(const mx::array& x, const OpNode& node) {
        const bool was2d = (x.ndim() == 2);
        const int  rows  = x.shape(x.ndim() - 2);
        const int  cols  = x.shape(-1);
        const int  rep   = node.attr.repeats;
        const int  rdim  = node.attr.reshape_dim;
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);

        if ((rep <= 0 && rdim > 0) || (rep == 1 && rdim > 0 && rdim != cols)) {
            return was2d ? mx::reshape(x, {-1, rdim}) : mx::reshape(x, {1, -1, rdim});
        }
        const int k = std::max(1, rep);
        if (axis0) {
            return was2d ? mx::tile(x, {k, 1}) : mx::tile(x, {1, k, 1});
        }
        if (rdim > 0 && k > 1 && (cols % rdim) == 0) {
            const int nb = cols / rdim;
            mx::array x4 = mx::reshape(x, {rows, nb, 1, rdim});
            mx::array y4 = mx::broadcast_to(x4, {rows, nb, k, rdim});
            return was2d ? mx::reshape(y4, {rows, cols * k}) : mx::reshape(y4, {1, rows, cols * k});
        }
        return was2d ? mx::tile(x, {1, k}) : mx::tile(x, {1, 1, k});
    }

    static mx::array apply_where_mlx(const mx::array& cond,
                                     const mx::array* tv,
                                     const mx::array* fv,
                                     float            scalar) {
        mx::Dtype dt = tv ? tv->dtype() : (fv ? fv->dtype() : cond.dtype());
        mx::array a  = tv ? (tv->dtype() == dt ? *tv : mx::astype(*tv, dt)) : mx::array(scalar, dt);
        mx::array b  = fv ? (fv->dtype() == dt ? *fv : mx::astype(*fv, dt)) : mx::array(scalar, dt);
        return mx::where(mx::greater(cond, mx::array(0.0f, cond.dtype())), a, b);
    }

    static mx::array apply_conv2d_mlx(const mx::array& x,
                                      const mx::array& w_raw,
                                      const mx::array* bias,
                                      const OpNode&    node) {
        const bool was2d = (x.ndim() == 2);
        const int  rows  = x.shape(x.ndim() - 2);
        const int  C_in  = x.shape(-1);
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(rows)))));
            W_in = std::max(1, rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, rows / H_in);
        }
        const int N      = std::max(1, rows / std::max(1, H_in * W_in));
        const int groups = std::max(1, node.attr.groups);
        const int cin_g  = std::max(1, C_in / groups);

        mx::array w = (w_raw.dtype() == x.dtype()) ? w_raw : mx::astype(w_raw, x.dtype());
        if (w.ndim() != 4) {
            const int C_out = w.shape(0);
            int KH = node.attr.kernel_h;
            int KW = node.attr.kernel_w;
            const int w_cin = (w.ndim() == 3) ? w.shape(2) : cin_g;
            const int kk = (w.ndim() == 3) ? w.shape(1) : std::max(1, w.shape(1) / std::max(1, w_cin));
            if (KH <= 0 && KW <= 0) {
                KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                 : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                KW = std::max(1, kk / KH);
            } else if (KH <= 0) KH = std::max(1, kk / KW);
            else if (KW <= 0) KW = std::max(1, kk / KH);
            w = mx::reshape(w, {C_out, KH, KW, w_cin});
        }
        const int st  = std::max(1, node.attr.stride);
        const int pad = std::max(0, node.attr.padding);
        const int dil = std::max(1, node.attr.dilation);
        mx::array x4  = mx::reshape(x, {N, H_in, W_in, C_in});
        mx::array y4  = mx::conv2d(x4, w, {st, st}, {pad, pad}, {dil, dil}, groups);
        if (bias) {
            mx::array b = (bias->dtype() == y4.dtype()) ? *bias : mx::astype(*bias, y4.dtype());
            y4 = mx::add(y4, b);
        }
        const int out_rows = y4.shape(0) * y4.shape(1) * y4.shape(2);
        const int C_out    = y4.shape(3);
        return was2d ? mx::reshape(y4, {out_rows, C_out}) : mx::reshape(y4, {1, out_rows, C_out});
    }

    static mx::array apply_group_norm_mlx(const mx::array& x,
                                          const mx::array* w,
                                          const mx::array* b,
                                          const OpNode&    node) {
        const bool was2d = (x.ndim() == 2);
        const int  rows  = x.shape(x.ndim() - 2);
        const int  C     = x.shape(-1);
        const float eps  = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
        int G = (node.attr.groups > 0) ? node.attr.groups : 32;
        if (G > C || (C % G) != 0) {
            G = std::min(G, C);
            while (G > 1 && (C % G) != 0) --G;
        }
        const int cpg = std::max(1, C / G);
        int spatial = 1;
        if (node.attr.in_h > 0 || node.attr.in_w > 0) {
            const int H  = (node.attr.in_h > 0) ? node.attr.in_h : std::max(1, rows / node.attr.in_w);
            const int W  = (node.attr.in_w > 0) ? node.attr.in_w : std::max(1, rows / node.attr.in_h);
            const int sp = H * W;
            if (sp > 0 && (rows % sp) == 0) spatial = sp;
        }
        const int N = std::max(1, rows / spatial);

        mx::array xf   = mx::reshape(mx::astype(x, mx::float32), {N, spatial, G, cpg});
        mx::array mean = mx::mean(xf, {1, 3}, true);
        mx::array diff = mx::subtract(xf, mean);
        mx::array var  = mx::mean(mx::multiply(diff, diff), {1, 3}, true);
        mx::array yf   = mx::multiply(diff, mx::rsqrt(mx::add(var, mx::array(eps, mx::float32))));
        mx::array y    = mx::astype(was2d ? mx::reshape(yf, {rows, C}) : mx::reshape(yf, {1, rows, C}), x.dtype());
        if (w) y = mx::multiply(y, (w->dtype() == y.dtype()) ? *w : mx::astype(*w, y.dtype()));
        if (b) y = mx::add(y,      (b->dtype() == y.dtype()) ? *b : mx::astype(*b, y.dtype()));
        return y;
    }

    static mx::array apply_spatial_2d_mlx(const mx::array& x, const OpNode& node) {
        const bool was2d = (x.ndim() == 2);
        const int  rows  = x.shape(x.ndim() - 2);
        const int  C     = x.shape(-1);
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(rows)))));
            W_in = std::max(1, rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, rows / H_in);
        }
        const int N = std::max(1, rows / std::max(1, H_in * W_in));

        if (node.attr.spatial_mode == 2) {
            const int sf = std::max(1, node.attr.scale_factor);
            mx::array x6 = mx::reshape(x, {N, H_in, 1, W_in, 1, C});
            mx::array y6 = mx::broadcast_to(x6, {N, H_in, sf, W_in, sf, C});
            const int out_rows = N * H_in * sf * W_in * sf;
            return was2d ? mx::reshape(y6, {out_rows, C}) : mx::reshape(y6, {1, out_rows, C});
        }

        const int kh  = (node.attr.kernel_h > 0) ? node.attr.kernel_h : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : 2);
        const int kw  = (node.attr.kernel_w > 0) ? node.attr.kernel_w : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : kh);
        const int st  = std::max(1, node.attr.stride);
        const int pad = std::max(0, node.attr.padding);
        const int H_out = std::max(1, (H_in + 2 * pad - kh) / st + 1);
        const int W_out = std::max(1, (W_in + 2 * pad - kw) / st + 1);
        const bool is_max = (node.attr.spatial_mode == 1);

        mx::array x4 = mx::reshape(x, {N, H_in, W_in, C});
        mx::array mask4 = mx::ones({1, H_in, W_in, 1}, x.dtype());
        if (pad > 0) {
            const float pval = is_max ? -1e30f : 0.0f;
            x4    = mx::pad(x4,    {{0, 0}, {pad, pad}, {pad, pad}, {0, 0}}, mx::array(pval, x.dtype()));
            mask4 = mx::pad(mask4, {{0, 0}, {pad, pad}, {pad, pad}, {0, 0}}, mx::array(0.0f, x.dtype()));
        }
        std::optional<mx::array> acc;
        std::optional<mx::array> cnt;
        for (int dy = 0; dy < kh; ++dy) {
            const int h_end = dy + H_out * st;
            for (int dx = 0; dx < kw; ++dx) {
                const int w_end = dx + W_out * st;
                mx::array sl = mx::slice(x4, {0, dy, dx, 0}, {N, h_end, w_end, C}, {1, st, st, 1});
                if (!acc.has_value()) {
                    acc = sl;
                } else {
                    acc = is_max ? mx::maximum(*acc, sl) : mx::add(*acc, sl);
                }
                if (!is_max && pad > 0) {
                    mx::array msl = mx::slice(mask4, {0, dy, dx, 0}, {1, h_end, w_end, 1}, {1, st, st, 1});
                    cnt = cnt.has_value() ? mx::add(*cnt, msl) : msl;
                }
            }
        }
        mx::array y4 = *acc;
        if (!is_max) {
            if (pad > 0) {
                y4 = mx::divide(y4, mx::maximum(*cnt, mx::array(1.0f, y4.dtype())));
            } else {
                y4 = mx::divide(y4, mx::array(static_cast<float>(kh * kw), y4.dtype()));
            }
        }
        const int out_rows = N * H_out * W_out;
        return was2d ? mx::reshape(y4, {out_rows, C}) : mx::reshape(y4, {1, out_rows, C});
    }

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        const mx::array& in = c.slots.at(node.in0);
        const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim : c.head_dim;
        const int n_h = in.shape(-1) / std::max(1, hd);
        const float rbase = (node.attr.rope_base > 0.0f) ? node.attr.rope_base : cfg_.get_float("rope_base", 10000.0f);
        const mx::array* freqs = node.weight.empty() ? nullptr : try_lookup_dense(node.weight, c);
        if (node.attr.rope_2d) {
            c.slots.insert_or_assign(node.out, apply_rope_2d_mlx(in, node, hd, n_h, rbase, freqs));
            return;
        }
        const bool was2d = (in.ndim() == 2);
        const int  L     = in.shape(in.ndim() - 2);
        const int  rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        mx::array x4 = mx::transpose(mx::reshape(in, {1, L, n_h, hd}), {0, 2, 1, 3});
        mx::array y4 = freqs
            ? mx::fast::rope(x4, rope_dims, node.attr.rope_interleaved, std::nullopt, 1.0f, c.n_past, *freqs)
            : mx::fast::rope(x4, rope_dims, node.attr.rope_interleaved, rbase, 1.0f, c.n_past);
        if (was2d) {
            c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(y4, {0, 2, 1, 3}), {L, n_h * hd}));
        } else {
            c.slots.insert_or_assign(node.out, std::move(y4));
        }
    }

    void op_CACHE_APPEND(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, update_cache_append(cache_banks_.at(node.weight), node.layer_idx,
                                                               c.slots.at(node.in0), c.n_tokens, c.n_past));
    }

    void op_CACHE_RING(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, update_cache_ring(cache_banks_.at(node.weight), node.layer_idx,
                                                             c.slots.at(node.in0), c.n_tokens, c.n_past));
    }

    void op_CACHE_SET(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, update_cache_set(cache_banks_.at(node.weight), node.layer_idx,
                                                            c.slots.at(node.in0), c.n_tokens));
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
        mx::array attn = mx::fast::scaled_dot_product_attention(
            c.slots.at(node.in0), c.slots.at(node.in1), c.slots.at(node.in2),
            scale, -1, c.n_tokens > 1 ? "causal" : "");
        c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, c.n_tokens, cfg_.get_int("n_embd", 0)}));
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, compiled_swiglu_({c.slots.at(node.in0), c.slots.at(node.in1)})[0]);
    }

    void op_GEGLU(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, compiled_geglu_({c.slots.at(node.in0), c.slots.at(node.in1)})[0]);
    }

    void op_LAYER_NORM(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        const mx::array* w = node.weight.empty() ? nullptr : try_lookup_dense(node.weight, c);
        const mx::array* b = node.bias.empty() ? nullptr : try_lookup_dense(node.bias, c);
        mx::array out = mx::fast::layer_norm(x, w ? std::optional<mx::array>(*w) : std::nullopt,
                                             b ? std::optional<mx::array>(*b) : std::nullopt, eps);
        c.slots.insert_or_assign(node.out, std::move(out));
    }

    void op_SLICE_QKV(const OpNode& node, ExecCtx& c) {
        auto parts = mx::split(c.slots.at(node.in0), 3, -1);
        c.slots.insert_or_assign(node.out, std::move(parts[0]));
        if (node.extra_outs.size() >= 2) {
            c.slots.insert_or_assign(node.extra_outs[0], std::move(parts[1]));
            c.slots.insert_or_assign(node.extra_outs[1], std::move(parts[2]));
        }
    }

    void op_SPATIAL_MERGE(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const int d = x.shape(-1);
        const int l = x.shape(x.ndim() - 2);
        mx::Shape out_sh = (x.ndim() == 2)
                               ? mx::Shape{std::max(1, l / 4), d * 4}
                               : mx::Shape{1, std::max(1, l / 4), d * 4};
        c.slots.insert_or_assign(node.out, mx::reshape(x, out_sh));
    }

    void op_BIDIR_ATTENTION(const OpNode& node, ExecCtx& c) {
        const mx::array& q = c.slots.at(node.in0);
        const mx::array& k = c.slots.at(node.in1);
        const mx::array& v = c.slots.at(node.in2);
        const int nh = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim : (q.shape(-1) / nh);
        const int lq = q.shape(q.ndim() - 2);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        auto to4 = [&](const mx::array& t) {
            if (t.ndim() == 4) return t;
            const int lt = t.shape(t.ndim() - 2);
            return mx::transpose(mx::reshape(t, {1, lt, nh, hd}), {0, 2, 1, 3});
        };
        mx::array attn = mx::fast::scaled_dot_product_attention(to4(q), to4(k), to4(v), sc, -1, "");
        mx::Shape out_sh = (q.ndim() == 2) ? mx::Shape{lq, nh * hd} : mx::Shape{1, lq, nh * hd};
        c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), out_sh));
    }

    void op_LOGIT_SOFTCAP(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const float cap = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f;
        mx::array ca = mx::array(cap, x.dtype());
        c.slots.insert_or_assign(node.out, mx::multiply(ca, mx::tanh(mx::divide(x, ca))));
    }

    void run_binary_op_mlx(const OpNode& node, ExecCtx& c) {
        const mx::array& a = c.slots.at(node.in0);
        const mx::array* b = !node.in1.empty()
                                 ? &c.slots.at(node.in1)
                                 : (!node.weight.empty() ? try_lookup_dense(node.weight, c) : nullptr);
        if (!b) return;
        c.slots.insert_or_assign(node.out, apply_binary_mlx(a, *b, node.op, node.attr.is_min));
    }

    void op_EW_MUL(const OpNode& node, ExecCtx& c)    { run_binary_op_mlx(node, c); }
    void op_EW_ADD(const OpNode& node, ExecCtx& c)    { run_binary_op_mlx(node, c); }
    void op_EW_SUB(const OpNode& node, ExecCtx& c)    { run_binary_op_mlx(node, c); }
    void op_EW_DIV(const OpNode& node, ExecCtx& c)    { run_binary_op_mlx(node, c); }
    void op_EW_MINMAX(const OpNode& node, ExecCtx& c) { run_binary_op_mlx(node, c); }

    void op_SCALE(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        if (!node.weight.empty()) {
            if (const mx::array* w = try_lookup_dense(node.weight, c)) {
                c.slots.insert_or_assign(node.out, mx::multiply(x, *w));
                return;
            }
        }
        c.slots.insert_or_assign(node.out, mx::multiply(x, mx::array(node.attr.scale, x.dtype())));
    }

    void op_SLICE(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        mx::Shape st(x.ndim(), 0);
        mx::Shape ed = x.shape();
        st.back() = node.attr.slice_offset;
        ed.back() = node.attr.slice_offset + node.attr.slice_len;
        c.slots.insert_or_assign(node.out, mx::slice(x, st, ed));
    }

    void op_RELU(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        c.slots.insert_or_assign(node.out, mx::maximum(x, mx::array(0.0f, x.dtype())));
    }

    void op_GELU(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        mx::array half = mx::array(0.5f, x.dtype());
        mx::array inv_sqrt2 = mx::array(0.70710678f, x.dtype());
        c.slots.insert_or_assign(node.out, mx::multiply(mx::multiply(half, x),
                                                        mx::add(mx::array(1.0f, x.dtype()), mx::erf(mx::multiply(x, inv_sqrt2)))));
    }

    void op_SILU(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        c.slots.insert_or_assign(node.out, mx::multiply(x, mx::sigmoid(x)));
    }

    void op_SIGMOID(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, mx::sigmoid(c.slots.at(node.in0)));
    }

    void op_CONV1D(const OpNode& node, ExecCtx& c) {
        const mx::array& xin = c.slots.at(node.in0);
        const bool was2d = (xin.ndim() == 2);
        mx::array x3 = was2d ? mx::expand_dims(xin, 0) : xin;
        mx::array w  = lookup_dense(node.weight, c);
        if (w.ndim() == 2) w = mx::reshape(w, {w.shape(0), 1, w.shape(1)});
        mx::array y = mx::conv1d(x3, w,
                                 std::max(1, node.attr.stride),
                                 std::max(0, node.attr.padding),
                                 std::max(1, node.attr.dilation),
                                 std::max(1, node.attr.groups));
        if (!node.bias.empty()) {
            if (const mx::array* b = try_lookup_dense(node.bias, c)) y = mx::add(y, *b);
        }
        c.slots.insert_or_assign(node.out, was2d ? mx::squeeze(y, 0) : std::move(y));
    }

    void op_CROSS_ATTENTION(const OpNode& node, ExecCtx& c) {
        const mx::array& q = c.slots.at(node.in0);
        const mx::array& k = c.slots.at(node.in1);
        const mx::array& v = c.slots.at(node.in2);
        const int nh  = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd  = (node.attr.head_dim > 0) ? node.attr.head_dim : std::max(1, q.shape(-1) / nh);
        const int nkv = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, k.shape(-1) / hd);
        const int lq  = q.shape(q.ndim() - 2);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        auto to4 = [&](const mx::array& t, int heads) {
            if (t.ndim() == 4) return t;
            const int lt = t.shape(t.ndim() - 2);
            return mx::transpose(mx::reshape(t, {1, lt, heads, hd}), {0, 2, 1, 3});
        };
        mx::array attn = mx::fast::scaled_dot_product_attention(to4(q, nh), to4(k, nkv), to4(v, nkv), sc, -1, "");
        mx::Shape out_sh = (q.ndim() == 2) ? mx::Shape{lq, nh * hd} : mx::Shape{1, lq, nh * hd};
        c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), out_sh));
    }

    void op_MEAN_POOL(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        c.slots.insert_or_assign(node.out, mx::mean(x, -2, /*keepdims=*/true));
    }

    void op_L2_NORM(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        mx::array inv = mx::rsqrt(mx::add(mx::sum(mx::multiply(x, x), -1, true), mx::array(eps, x.dtype())));
        c.slots.insert_or_assign(node.out, mx::multiply(x, inv));
    }

    void op_TRANSPOSE(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const int nd = x.ndim();
        std::vector<int> perm(static_cast<size_t>(nd));
        for (int i = 0; i < nd; ++i) perm[static_cast<size_t>(i)] = i;
        int a0 = node.attr.axis0 < 0 ? nd + node.attr.axis0 : node.attr.axis0;
        int a1 = node.attr.axis1 < 0 ? nd + node.attr.axis1 : node.attr.axis1;
        if (a0 >= 0 && a0 < nd && a1 >= 0 && a1 < nd) {
            std::swap(perm[static_cast<size_t>(a0)], perm[static_cast<size_t>(a1)]);
        }
        c.slots.insert_or_assign(node.out, mx::transpose(x, perm));
    }

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, mx::add(c.slots.at(node.in0), c.slots.at(node.in1)));
    }

    void op_HC_EXPAND(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, mx::tile(c.slots.at(node.in0), {1, 1, std::max(1, cfg_.get_int("hc_count", 1))}));
    }

    void op_HC_PRE_MIX(const OpNode&, ExecCtx&) {}
    void op_HC_INJECT(const OpNode&, ExecCtx&) {}
    void op_PLE_LAYER(const OpNode&, ExecCtx&) {}
    void op_GATED_DELTANET(const OpNode&, ExecCtx&) {}
    void op_QSA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SPARSE_MOE(const OpNode&, ExecCtx&) {}
    void op_CASCADE_GQA_ATTENTION(const OpNode&, ExecCtx&) {}

    void op_TANH(const OpNode& node, ExecCtx& c)       { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_EXP(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_LOG(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_SQRT(const OpNode& node, ExecCtx& c)       { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_RSQRT(const OpNode& node, ExecCtx& c)      { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_SQR(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_ABS(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_NEG(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_COS(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_SIN(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_CLAMP(const OpNode& node, ExecCtx& c)      { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_SOFTPLUS(const OpNode& node, ExecCtx& c)   { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_ADD_SCALAR(const OpNode& node, ExecCtx& c) { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_REDUCE_MEAN(const OpNode& node, ExecCtx& c){ c.slots.insert_or_assign(node.out, apply_reduce_mlx(c.slots.at(node.in0), node.op, node.attr.axis)); }
    void op_REDUCE_SUM(const OpNode& node, ExecCtx& c) { c.slots.insert_or_assign(node.out, apply_reduce_mlx(c.slots.at(node.in0), node.op, node.attr.axis)); }
    void op_REDUCE_MAX(const OpNode& node, ExecCtx& c) { c.slots.insert_or_assign(node.out, apply_reduce_mlx(c.slots.at(node.in0), node.op, node.attr.axis)); }
    void op_SOFTMAX(const OpNode& node, ExecCtx& c)    { c.slots.insert_or_assign(node.out, apply_softmax_mlx(c.slots.at(node.in0), node.attr.axis)); }
    void op_MATMUL(const OpNode& node, ExecCtx& c)     { c.slots.insert_or_assign(node.out, apply_matmul_mlx(c.slots.at(node.in0), c.slots.at(node.in1), node.attr.transpose_b)); }
    void op_CONCAT(const OpNode& node, ExecCtx& c) {
        std::vector<mx::array> ins;
        ins.push_back(c.slots.at(node.in0));
        if (!node.in1.empty()) ins.push_back(c.slots.at(node.in1));
        if (!node.in2.empty()) ins.push_back(c.slots.at(node.in2));
        c.slots.insert_or_assign(node.out, apply_concat_mlx(ins, node.attr.axis));
    }
    void op_REPEAT(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, apply_repeat_mlx(c.slots.at(node.in0), node));
    }
    void op_WHERE(const OpNode& node, ExecCtx& c) {
        const mx::array* tv = node.in1.empty() ? nullptr : &c.slots.at(node.in1);
        const mx::array* fv = node.in2.empty() ? nullptr : &c.slots.at(node.in2);
        c.slots.insert_or_assign(node.out, apply_where_mlx(c.slots.at(node.in0), tv, fv, node.attr.scalar));
    }
    void op_CONV2D(const OpNode& node, ExecCtx& c) {
        const mx::array* b = node.bias.empty() ? nullptr : try_lookup_dense(node.bias, c);
        c.slots.insert_or_assign(node.out, apply_conv2d_mlx(c.slots.at(node.in0), lookup_dense(node.weight, c), b, node));
    }
    void op_GROUP_NORM(const OpNode& node, ExecCtx& c) {
        const mx::array* w = node.weight.empty() ? nullptr : try_lookup_dense(node.weight, c);
        const mx::array* b = node.bias.empty() ? nullptr : try_lookup_dense(node.bias, c);
        c.slots.insert_or_assign(node.out, apply_group_norm_mlx(c.slots.at(node.in0), w, b, node));
    }
    void op_SPATIAL_2D(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, apply_spatial_2d_mlx(c.slots.at(node.in0), node));
    }

    static std::pair<mx::array, mx::array> apply_topk_mlx(const mx::array& scores, const OpNode& node) {
        const int E = scores.shape(-1);
        const int K = std::clamp(node.attr.top_k, 1, std::max(1, E));
        const int nd = scores.ndim();

        // Negate in F32 + argsort gives descending value order with deterministic smaller-index tie breaking
        mx::array scores_f32 = (scores.dtype() == mx::float32) ? scores : mx::astype(scores, mx::float32);
        mx::array order      = mx::argsort(mx::negative(scores_f32), -1);
        mx::Shape st(static_cast<size_t>(nd), 0);
        mx::Shape ed = order.shape();
        ed.back()    = K;
        mx::array top_idx = mx::slice(order, st, ed);
        mx::array top_val = mx::take_along_axis(scores_f32, top_idx, -1);

        if (node.attr.norm_topk) {
            mx::array sum_v    = mx::sum(top_val, -1, true);
            mx::array valid    = mx::greater(sum_v, mx::array(1e-12f, mx::float32));
            mx::array safe_den = mx::where(valid, sum_v, mx::array(1.0f, mx::float32));
            mx::array unif     = mx::full(top_val.shape(), 1.0f / static_cast<float>(K), mx::float32);
            top_val = mx::where(valid, mx::divide(top_val, safe_den), unif);
        }
        if (node.attr.routed_scale != 1.0f) {
            top_val = mx::multiply(top_val, mx::array(node.attr.routed_scale, mx::float32));
        }
        if (scores.dtype() != mx::float32) {
            top_val = mx::astype(top_val, scores.dtype());
        }
        mx::array idx_f32 = mx::astype(top_idx, mx::float32);
        return {std::move(top_val), std::move(idx_f32)};
    }

    static mx::array apply_router_step_mlx(const mx::array& v, const OpNode& nd, const mx::array* w) {
        if (nd.op == OpType::SOFTMAX) {
            return mx::softmax(v, -1, /*precise=*/true);
        }
        if (nd.op == OpType::LOGIT_SOFTCAP) {
            const float cap = (nd.attr.softcap > 0.0f) ? nd.attr.softcap : 30.0f;
            mx::array ca = mx::array(cap, v.dtype());
            return mx::multiply(ca, mx::tanh(mx::divide(v, ca)));
        }
        return apply_pointwise_mlx(v, nd, w);
    }

    static mx::array normalize_moe_gate_weight_mlx(const mx::array& w, int D, int attr_e, int& out_E, int& out_FF) {
        // MLX 3D shape is reversed from ParamSpec:
        //   GGUF [D, FF, E]      -> MLX [E, FF, D]  (s2 == D, s0 == E)
        //   Leading-E [E, D, FF] -> MLX [FF, D, E]  (s1 == D, s2 == E)
        const int s0 = w.shape(0);
        const int s1 = w.shape(1);
        const int s2 = w.shape(2);
        const bool match_gguf = (s2 == D) && (attr_e <= 0 || s0 == attr_e);
        const bool match_lead = (s1 == D) && (attr_e <= 0 || s2 == attr_e);
        if (match_gguf && (!match_lead || (s0 == attr_e && s1 != D) || (attr_e <= 0 && s1 != D))) {
            out_E  = s0;
            out_FF = s1;
            return w;
        }
        if (match_lead) {
            out_E  = s2;
            out_FF = s0;
            return mx::transpose(w, {2, 0, 1});
        }
        out_E  = s0;
        out_FF = s1;
        return w;
    }

    static mx::array normalize_moe_down_weight_mlx(const mx::array& w, int E, int FF, int D) {
        const int s0 = w.shape(0);
        const int s1 = w.shape(1);
        const int s2 = w.shape(2);
        if (s0 == E && s1 == D && s2 == FF) return w;
        if (s0 == D && s1 == FF && s2 == E) return mx::transpose(w, {2, 0, 1});
        return (s0 == E) ? w : mx::transpose(w, {2, 0, 1});
    }

    static mx::array apply_moe_act_mlx(const mx::array& g, const std::optional<mx::array>& u, int act_mode) {
        switch (act_mode) {
            case 0: { // swiglu
                mx::array silu = mx::multiply(g, mx::sigmoid(g));
                return u.has_value() ? mx::multiply(silu, *u) : silu;
            }
            case 1: { // geglu (tanh approx matching CPU/WGPU)
                mx::array half = mx::array(0.5f, g.dtype());
                mx::array c0   = mx::array(0.7978845608f, g.dtype());
                mx::array c1   = mx::array(0.044715f, g.dtype());
                mx::array g3   = mx::multiply(mx::multiply(g, g), g);
                mx::array gelu = mx::multiply(mx::multiply(half, g),
                                              mx::add(mx::array(1.0f, g.dtype()), mx::tanh(mx::multiply(c0, mx::add(g, mx::multiply(c1, g3))))));
                return u.has_value() ? mx::multiply(gelu, *u) : gelu;
            }
            case 2: { // gelu
                mx::array half = mx::array(0.5f, g.dtype());
                mx::array c0   = mx::array(0.7978845608f, g.dtype());
                mx::array c1   = mx::array(0.044715f, g.dtype());
                mx::array g3   = mx::multiply(mx::multiply(g, g), g);
                return mx::multiply(mx::multiply(half, g),
                                    mx::add(mx::array(1.0f, g.dtype()), mx::tanh(mx::multiply(c0, mx::add(g, mx::multiply(c1, g3))))));
            }
            case 3: // relu
                return mx::maximum(g, mx::array(0.0f, g.dtype()));
            default: {
                mx::array silu = mx::multiply(g, mx::sigmoid(g));
                return u.has_value() ? mx::multiply(silu, *u) : silu;
            }
        }
    }

    mx::array apply_moe_dispatch_mlx(const mx::array& x,
                                     const mx::array& probs,
                                     const mx::array& idx_f,
                                     const OpNode&    node,
                                     const ExecCtx*   ectx = nullptr) {
        const bool was2d = (x.ndim() == 2);
        const int  T     = x.shape(x.ndim() - 2);
        const int  D     = x.shape(-1);
        const int  K     = probs.shape(-1);
        const int  act   = node.attr.moe_act;
        const bool gated = (act == 0 || act == 1);

        auto lookup_w = [&](const std::string& wname) -> const mx::array* {
            if (wname.empty()) return nullptr;
            if (ectx) return try_lookup_dense(wname, *ectx);
            return try_lookup_dense_raw(wname);
        };

        int E = node.attr.n_experts;
        int FF = 0;
        std::optional<mx::array> w_gate, w_up, w_down;

        if (node.cache_refs.size() >= 2) {
            const mx::array* wg = lookup_w(node.weight);
            const mx::array* wu = lookup_w(node.cache_refs[0]);
            const mx::array* wd = lookup_w(node.cache_refs[1]);
            if (wg && wd) {
                w_gate = normalize_moe_gate_weight_mlx(*wg, D, E, E, FF);
                if (wu) {
                    int te = E, tff = FF;
                    w_up = normalize_moe_gate_weight_mlx(*wu, D, E, te, tff);
                }
                w_down = normalize_moe_down_weight_mlx(*wd, E, FF, D);
            }
        } else {
            const std::string& pfx = node.weight;
            auto try_packed3 = [&](const std::string& gk, const std::string& uk, const std::string& dk) -> bool {
                const mx::array* wg = lookup_w(gk);
                const mx::array* wd = lookup_w(dk);
                if (!wg || !wd) return false;
                const mx::array* wu = lookup_w(uk);
                w_gate = normalize_moe_gate_weight_mlx(*wg, D, E, E, FF);
                if (wu) {
                    int te = E, tff = FF;
                    w_up = normalize_moe_gate_weight_mlx(*wu, D, E, te, tff);
                }
                w_down = normalize_moe_down_weight_mlx(*wd, E, FF, D);
                return true;
            };
            if (!try_packed3(pfx + ".gate_proj.weight", pfx + ".up_proj.weight", pfx + ".down_proj.weight") &&
                !try_packed3(pfx + ".switch_mlp.gate_proj.weight", pfx + ".switch_mlp.up_proj.weight", pfx + ".switch_mlp.down_proj.weight")) {
                const mx::array* guw = lookup_w(pfx + ".gate_up_proj.weight");
                const mx::array* dnw = lookup_w(pfx + ".down_proj.weight");
                if (guw && dnw) {
                    int ff2 = 0;
                    mx::array gu = normalize_moe_gate_weight_mlx(*guw, D, E, E, ff2);
                    FF = ff2 / 2;
                    auto parts = mx::split(gu, 2, 1);
                    w_gate = std::move(parts[0]);
                    w_up   = std::move(parts[1]);
                    w_down = normalize_moe_down_weight_mlx(*dnw, E, FF, D);
                } else {
                    std::vector<mx::array> gs, us, ds;
                    const int max_probe = (E > 0) ? E : 1024;
                    for (int e = 0; e < max_probe; ++e) {
                        const std::string es = std::to_string(e);
                        const mx::array* wg = lookup_w(pfx + ".experts." + es + ".gate_proj.weight");
                        const mx::array* wu = lookup_w(pfx + ".experts." + es + ".up_proj.weight");
                        const mx::array* wd = lookup_w(pfx + ".experts." + es + ".down_proj.weight");
                        if (!wg) {
                            wg = lookup_w(pfx + ".ffn_gate." + es + ".weight");
                            wu = lookup_w(pfx + ".ffn_up." + es + ".weight");
                            wd = lookup_w(pfx + ".ffn_down." + es + ".weight");
                        }
                        if (!wg || !wd) break;
                        gs.push_back(*wg);
                        if (wu) us.push_back(*wu);
                        ds.push_back(*wd);
                    }
                    if (!gs.empty()) {
                        E      = static_cast<int>(gs.size());
                        FF     = gs[0].shape(0);
                        w_gate = mx::stack(gs, 0);
                        if (us.size() == gs.size()) w_up = mx::stack(us, 0);
                        w_down = mx::stack(ds, 0);
                    }
                }
            }
        }

        if (!w_gate.has_value() || !w_down.has_value() || E <= 0 || FF <= 0 || T <= 0 || K <= 0) {
            return mx::zeros_like(x);
        }

        mx::array x2d     = mx::reshape(x, {T, D});
        mx::array probs2d = mx::reshape(probs, {T, K});
        if (probs2d.dtype() != x2d.dtype()) probs2d = mx::astype(probs2d, x2d.dtype());
        mx::array inds2d  = mx::clip(mx::astype(mx::round(mx::reshape(idx_f, {T, K})), mx::uint32),
                                     mx::array(0u, mx::uint32), mx::array(static_cast<uint32_t>(E - 1), mx::uint32));

        mx::array wg = (w_gate->dtype() == x2d.dtype()) ? *w_gate : mx::astype(*w_gate, x2d.dtype());
        mx::array wd = (w_down->dtype() == x2d.dtype()) ? *w_down : mx::astype(*w_down, x2d.dtype());
        std::optional<mx::array> wu;
        if (gated && w_up.has_value()) {
            wu = (w_up->dtype() == x2d.dtype()) ? *w_up : mx::astype(*w_up, x2d.dtype());
        }

        mx::array y_tk = mx::array(0.0f);
        if (!node.attr.moe_grouped_gemm) {
            // Unscheduled Reference Path via unsorted gather_mm
            mx::array x_exp = mx::reshape(x2d, {T, 1, 1, D});
            mx::array g = mx::squeeze(mx::gather_mm(x_exp, mx::swapaxes(wg, -1, -2), std::nullopt, inds2d, false), -2);
            std::optional<mx::array> u;
            if (wu.has_value()) {
                u = mx::squeeze(mx::gather_mm(x_exp, mx::swapaxes(*wu, -1, -2), std::nullopt, inds2d, false), -2);
            }
            mx::array h = apply_moe_act_mlx(g, u, act);
            y_tk = mx::squeeze(mx::gather_mm(mx::expand_dims(h, -2), mx::swapaxes(wd, -1, -2), std::nullopt, inds2d, false), -2);
        } else {
            // @optimize(moe) Token-Bucketed Sorted Grouped GEMM + Fused Gate/Up + Weighted Combine
            mx::array flat_inds  = mx::reshape(inds2d, {T * K});
            mx::array order      = mx::argsort(flat_inds);
            mx::array inv_order  = mx::argsort(order);
            mx::array tok_order  = mx::floor_divide(order, mx::array(K, order.dtype()));
            mx::array idx_sorted = mx::take(flat_inds, order, 0);
            mx::array x_sorted   = mx::expand_dims(mx::take(x2d, tok_order, 0), 1); // [T*K, 1, D]

            // Note: on Apple M5 NAX, sorted_indices=true with M=1 & float32 truncates to TF32 (10-bit mantissa);
            // keep full IEEE FP32 precision for float32 while enabling NAX sorted path for F16/BF16 inference.
            const bool use_sorted_rhs = (x2d.dtype() != mx::float32);
            mx::array h_sorted = mx::array(0.0f);
            if (wu.has_value() && node.attr.moe_fuse_gate_up) {
                mx::array w_gu = mx::concatenate({wg, *wu}, 1); // [E, 2*FF, D]
                mx::array gu   = mx::gather_mm(x_sorted, mx::swapaxes(w_gu, -1, -2), std::nullopt, idx_sorted, use_sorted_rhs);
                auto parts     = mx::split(gu, 2, -1);
                h_sorted       = apply_moe_act_mlx(parts[0], parts[1], act);
            } else {
                mx::array g = mx::gather_mm(x_sorted, mx::swapaxes(wg, -1, -2), std::nullopt, idx_sorted, use_sorted_rhs);
                std::optional<mx::array> u;
                if (wu.has_value()) {
                    u = mx::gather_mm(x_sorted, mx::swapaxes(*wu, -1, -2), std::nullopt, idx_sorted, use_sorted_rhs);
                }
                h_sorted = apply_moe_act_mlx(g, u, act);
            }
            mx::array y_sorted = mx::squeeze(mx::gather_mm(h_sorted, mx::swapaxes(wd, -1, -2), std::nullopt, idx_sorted, use_sorted_rhs), 1);
            y_tk = mx::reshape(mx::take(y_sorted, inv_order, 0), {T, K, D});
        }

        mx::array out2d = mx::sum(mx::multiply(y_tk, mx::expand_dims(probs2d, -1)), 1);
        return was2d ? out2d : mx::expand_dims(out2d, 0);
    }

    void op_TOPK(const OpNode& node, ExecCtx& c) {
        auto [probs, inds] = apply_topk_mlx(c.slots.at(node.in0), node);
        c.slots.insert_or_assign(node.out, std::move(probs));
        const std::string idx_out = !node.out2.empty()
                                        ? node.out2
                                        : (!node.extra_outs.empty() ? node.extra_outs[0] : std::string());
        if (!idx_out.empty()) {
            c.slots.insert_or_assign(idx_out, std::move(inds));
        }
    }

    void op_MOE_DISPATCH(const OpNode& node, ExecCtx& c) {
        mx::array out = apply_moe_dispatch_mlx(c.slots.at(node.in0), c.slots.at(node.in1), c.slots.at(node.in2), node, &c);
        c.slots.insert_or_assign(node.out, std::move(out));
    }

private:
    int resolve_head_dim() const noexcept {
        const int hd = cfg_.get_int("head_dim", 0);
        if (hd > 0) return hd;
        const int nh = cfg_.get_int("n_head", 0);
        return (nh > 0) ? (cfg_.get_int("n_embd", 0) / nh) : 64;
    }

    void ensure_compiled_add_rmsnorm(float eps) {
        if (compiled_add_rmsnorm_ && compiled_add_rmsnorm_eps_ == eps) return;
        compiled_add_rmsnorm_eps_ = eps;
        compiled_add_rmsnorm_ = mx::compile(
            [eps](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                mx::array x = mx::add(in[0], in[1]);
                mx::array h = mx::fast::rms_norm(x, in[2], eps);
                return {std::move(x), std::move(h)};
            },
            /*shapeless=*/true);
    }

    void ensure_compiled_model_kernels() {
        ensure_compiled_add_rmsnorm(cached_rms_eps_);
        if (!compiled_rmsnorm_gated_sigmoid_ || compiled_rmsnorm_gated_eps_ != cached_rms_eps_) {
            const float eps = cached_rms_eps_;
            compiled_rmsnorm_gated_eps_ = eps;
            compiled_rmsnorm_gated_sigmoid_ = mx::compile(
                [eps](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array yn = mx::astype(mx::fast::rms_norm(in[0], in[2], eps), mx::float32);
                    mx::array gn = mx::sigmoid(mx::astype(in[1], mx::float32));
                    return {mx::astype(mx::multiply(yn, gn), in[0].dtype())};
                },
                /*shapeless=*/true);
        }
        if (!compiled_hc_activate_ || compiled_hc_count_ != cached_hc_count_ || compiled_hc_n_embd_ != cached_n_embd_) {
            const int hc = std::max(1, cached_hc_count_);
            const int d  = cached_n_embd_;
            compiled_hc_count_  = hc;
            compiled_hc_n_embd_ = d;
            compiled_hc_activate_ = mx::compile(
                [hc](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array s = mx::multiply(in[0], mx::array(1.0f / static_cast<float>(hc), in[0].dtype()));
                    return {mx::multiply(s, mx::sigmoid(s))};
                },
                /*shapeless=*/true);
            compiled_hc_inject_gate_ = mx::compile(
                [hc](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array s = mx::multiply(in[0], mx::array(1.0f / static_cast<float>(hc), in[0].dtype()));
                    return {mx::multiply(mx::array(2.0f, in[0].dtype()), mx::sigmoid(s))};
                },
                /*shapeless=*/true);
            compiled_hc_inject_ = mx::compile(
                [hc, d](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array b4 = mx::expand_dims(in[1], -2); // [1,L,1,D]
                    mx::array w4 = mx::expand_dims(in[2], -1); // [1,L,hc,1]
                    mx::array inj = mx::reshape(mx::multiply(b4, w4), {1, -1, hc * d});
                    return {mx::add(in[0], inj)};
                },
                /*shapeless=*/true);
        }
    }

    void init_compiled_kernels() {
        compiled_swiglu_ = mx::compile(
            [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                const mx::array& g = in[0];
                const mx::array& u = in[1];
                return {mx::multiply(mx::multiply(g, mx::sigmoid(g)), u)};
            },
            /*shapeless=*/true);

        compiled_geglu_ = mx::compile(
            [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                const mx::array& g = in[0];
                const mx::array& u = in[1];
                mx::array c = mx::multiply(mx::array(0.7978845608f, g.dtype()),
                                           mx::add(g, mx::multiply(mx::array(0.044715f, g.dtype()),
                                                                   mx::multiply(mx::multiply(g, g), g))));
                mx::array ge = mx::multiply(
                    mx::multiply(mx::array(0.5f, g.dtype()), g),
                    mx::add(mx::array(1.0f, g.dtype()),
                            mx::tanh(mx::clip(c, mx::array(-15.0f, g.dtype()), mx::array(15.0f, g.dtype())))));
                return {mx::multiply(ge, u)};
            },
            /*shapeless=*/true);

        ensure_compiled_add_rmsnorm(1e-6f);

        compiled_delta_g_beta_ = mx::compile(
            [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                // in[0]=neg_exp_a_log [Hv] f32, in[1]=a [1,L,Hv], in[2]=b [1,L,Hv], in[3]=dt_bias_f32 [Hv]
                mx::array x_sp = mx::add(mx::astype(in[1], mx::float32), in[3]);
                mx::array sp   = mx::logaddexp(x_sp, mx::array(0.0f, mx::float32));
                mx::array g    = mx::exp(mx::multiply(in[0], sp));
                mx::array beta = mx::sigmoid(mx::astype(in[2], mx::float32));
                return {std::move(g), std::move(beta)};
            },
            /*shapeless=*/true);

        ensure_compiled_model_kernels();

        compiled_mul_sigmoid_ = mx::compile(
            [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {mx::multiply(in[0], mx::sigmoid(in[1]))};
            },
            /*shapeless=*/true);

        // ====================================================================
        // 手写 Metal 融合微内核（保持严格 FP32 精度同时消除大量 reduction/launch 开销）
        // ====================================================================
        // 1. 零中心 RMSNorm（支持分组 G=4、未分组 G=1 以及 QSA q_raw 跨步零拷贝读取）
        kernel_qwen4_rmsnorm_ = mx::fast::metal_kernel(
            "llmoo_qwen4_rmsnorm",
            {"x", "w1", "eps"},
            {"out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_READS = D / TG;
                constexpr int N_SG    = TG / 32;
                threadgroup float sg_sums[N_SG];

                const device bfloat16_t* xr = x + size_t(row) * ROW_STRIDE;
                const device float*      wr = w1 + size_t(row % G) * D;
                device bfloat16_t*       yr = out + size_t(row) * D;

                float vals[N_READS];
                float acc = 0.0f;
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * TG + lid;
                    float v = float(xr[c]);
                    vals[i] = v;
                    acc += v * v;
                }
                acc = simd_sum(acc);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                total = simd_sum(total);
                float inv_rms = metal::precise::rsqrt(total / float(D) + eps[0]);
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * TG + lid;
                    yr[c] = bfloat16_t(vals[i] * inv_rms * wr[c]);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 2. 融合 HC_INJECT + 下一步 HC 分组零中心 RMSNorm（79 次/token：消除 237 次核启动与 79 次 DRAM 往返）
        kernel_hc_inject_rmsnorm_ = mx::fast::metal_kernel(
            "llmoo_hc_inject_rmsnorm",
            {"hyper", "branch", "inj_w", "w1", "eps"},
            {"new_hyper", "normed"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint t    = row / G;
                uint g    = row % G;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_READS = D / TG;
                constexpr int N_SG    = TG / 32;
                threadgroup float sg_sums[N_SG];

                const device bfloat16_t* hr = hyper + size_t(row) * D;
                const device bfloat16_t* br = branch + size_t(t) * D;
                const float              iw = float(inj_w[row]);
                const device float*      wr = w1 + size_t(g) * D;
                device bfloat16_t*    out_h = new_hyper + size_t(row) * D;
                device bfloat16_t*    out_n = normed + size_t(row) * D;

                float vals[N_READS];
                float acc = 0.0f;
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * TG + lid;
                    bfloat16_t hv = bfloat16_t(float(hr[c]) + float(br[c]) * iw);
                    out_h[c] = hv;
                    float v = float(hv);
                    vals[i] = v;
                    acc += v * v;
                }
                acc = simd_sum(acc);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                total = simd_sum(total);
                float inv_rms = metal::precise::rsqrt(total / float(D) + eps[0]);
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * TG + lid;
                    out_n[c] = bfloat16_t(vals[i] * inv_rms * wr[c]);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 3. 融合超窄投影 + 门控激活（用于 HC block_inject_weight[4,8192] 与 MoE shared_expert_gate[1,2048]）
        kernel_small_proj_gate_ = mx::fast::metal_kernel(
            "llmoo_small_proj_gate",
            {"x", "w"},
            {"out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint t    = row / N_OUT;
                uint r    = row % N_OUT;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = TG / 32;
                threadgroup float sg_sums[N_SG];

                const device bfloat16_t* xr = x + size_t(t) * K;
                const device bfloat16_t* wr = w + size_t(r) * K;
                float acc = 0.0f;
                for (int c = int(lid); c < K; c += TG) {
                    acc += float(xr[c]) * float(wr[c]);
                }
                acc = simd_sum(acc);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                    total = simd_sum(total);
                    if (lane == 0) {
                        float s = IS_HC ? (total / float(N_OUT)) : total;
                        float g = 1.0f / (1.0f + metal::exp(-s));
                        out[row] = bfloat16_t(IS_HC ? (2.0f * g) : g);
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 4. 融合 DeltaNet Q/K L2 归一化 + Q*(1/sqrt(Dk))（单核同时从 conv_out 输出 Q 和 K，消除 150 核/token）
        kernel_delta_qk_norm_ = mx::fast::metal_kernel(
            "llmoo_delta_qk_norm",
            {"conv_out"},
            {"q_out", "k_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint is_k = threadgroup_position_in_grid.z;
                uint t    = row / HK;
                uint h    = row % HK;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = DK / 32;
                threadgroup float sg_sums[N_SG];

                const device bfloat16_t* src =
                    conv_out + size_t(t) * CONV_DIM + size_t(is_k ? (HK * DK) : 0) + size_t(h) * DK;
                float v = float(src[lid]);
                float acc = simd_sum(v * v);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                total = simd_sum(total);
                float inv = metal::precise::rsqrt(total + 1e-6f);
                if (is_k == 0) {
                    inv *= (1.0f / metal::sqrt(float(DK)));
                    q_out[size_t(row) * DK + lid] = bfloat16_t(v * inv);
                } else {
                    k_out[size_t(row) * DK + lid] = bfloat16_t(v * inv);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 5. 融合 HC 多流 sigmoid 加权平均（1 核替代 sigmoid + mul + mean reduction，零 split）
        kernel_hc_mix_ = mx::fast::metal_kernel(
            "llmoo_hc_mix",
            {"up_out", "normed"},
            {"out"},
            R"METAL(
                uint idx = thread_position_in_grid.x;
                uint t   = idx / D;
                uint c   = idx % D;
                const device bfloat16_t* u = up_out + size_t(t) * (HC * D) + c;
                const device bfloat16_t* n = normed + size_t(t) * (HC * D) + c;
                float acc = 0.0f;
                for (int h = 0; h < HC; ++h) {
                    float uv = float(u[size_t(h) * D]);
                    float g  = 1.0f / (1.0f + metal::exp(-uv));
                    acc += g * float(n[size_t(h) * D]);
                }
                out[idx] = bfloat16_t(acc * (1.0f / float(HC)));
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 6. 融合单步 Decode depthwise conv1d + SiLU（支持 dilation=1/3 跨步直读，零 reduction）
        kernel_decode_conv_silu_ = mx::fast::metal_kernel(
            "llmoo_decode_conv_silu",
            {"conv_in", "conv_w"},
            {"out"},
            R"METAL(
                uint c = thread_position_in_grid.x;
                float acc = 0.0f;
                for (int k = 0; k < KS; ++k) {
                    acc += float(conv_in[size_t(k * STRIDE) * C + c]) * conv_w[size_t(k) * C + c];
                }
                float y = float(bfloat16_t(acc));
                out[c] = bfloat16_t(y / (1.0f + metal::exp(-y)));
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 7. 融合 MoE Top-K 加权求和 + Shared Expert 门控叠加（1 核替代 4 核，零 reduction）
        kernel_moe_combine_ = mx::fast::metal_kernel(
            "llmoo_moe_combine",
            {"moe_out", "scores", "sh_scale", "sh_out"},
            {"out"},
            R"METAL(
                uint idx = thread_position_in_grid.x;
                uint t   = idx / D;
                uint c   = idx % D;
                size_t m_base = size_t(t) * (K * D) + c;
                size_t s_base = size_t(t) * K;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += float(moe_out[m_base + size_t(k) * D]) * float(scores[s_base + k]);
                }
                acc += float(sh_scale[t]) * float(sh_out[idx]);
                out[idx] = bfloat16_t(acc);
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 8. 融合 MoE Router: FP32 Softmax + Top-K 选择 + 归一化（1 核替代 6 核 × 40 层）
        kernel_moe_router_ = mx::fast::metal_kernel(
            "llmoo_moe_router",
            {"logits"},
            {"inds", "scores"},
            R"METAL(
                uint t    = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = E / 32;
                threadgroup float sg_max[N_SG];
                threadgroup float sg_sum[N_SG];
                threadgroup float sg_val[N_SG];
                threadgroup uint  sg_idx[N_SG];
                threadgroup float top_v[K];
                threadgroup uint  top_i[K];
                threadgroup uint  picked_global;

                float x  = float(logits[size_t(t) * E + lid]);
                float mv = simd_max(x);
                if (lane == 0) sg_max[sg] = mv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float max_v = (lane < N_SG) ? sg_max[lane] : -INFINITY;
                max_v = simd_max(max_v);

                float ex = metal::exp(x - max_v);
                float se = simd_sum(ex);
                if (lane == 0) sg_sum[sg] = se;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sum_e = (lane < N_SG) ? sg_sum[lane] : 0.0f;
                sum_e = simd_sum(sum_e);
                float cur_p = ex / sum_e;

                for (int k = 0; k < K; ++k) {
                    float s_max = simd_max(cur_p);
                    uint  cand  = (cur_p == s_max) ? lid : 0xFFFFFFFFu;
                    uint  s_idx = simd_min(cand);
                    if (lane == 0) {
                        sg_val[sg] = s_max;
                        sg_idx[sg] = s_idx;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float g_val   = (lane < N_SG) ? sg_val[lane] : -2.0f;
                        uint  g_idx   = (lane < N_SG) ? sg_idx[lane] : 0xFFFFFFFFu;
                        float g_max   = simd_max(g_val);
                        uint  w_cand  = (g_val == g_max) ? g_idx : 0xFFFFFFFFu;
                        uint  win_idx = simd_min(w_cand);
                        if (lane == 0) {
                            picked_global = win_idx;
                            top_i[k] = win_idx;
                            top_v[k] = g_max;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lid == picked_global) {
                        cur_p = -2.0f;
                    }
                }

                if (lid < K) {
                    float w = top_v[lid];
                    if (NORM_TOPK) {
                        float s = 0.0f;
                        for (int k = 0; k < K; ++k) s += top_v[k];
                        w = w / s;
                    }
                    inds[size_t(t) * K + lid]   = top_i[lid];
                    scores[size_t(t) * K + lid] = bfloat16_t(w);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 9. 融合单步 GDN Decode Prework: conv_state 滚动 + 4-tap conv1d + SiLU + Q/K L2 Norm + g/beta（6 核 -> 1 核）
        kernel_gdn_decode_prework_ = mx::fast::metal_kernel(
            "llmoo_gdn_decode_prework",
            {"mixed_qkv", "conv_state", "conv_w", "a_in", "b_in", "neg_exp_a", "dt_bias"},
            {"q_out", "k_out", "v_out", "new_conv_state", "g_out", "beta_out"},
            R"METAL(
                uint h    = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = DK / 32;
                threadgroup float sg_sums[N_SG];

                if (h < uint(2 * HK + HV)) {
                    uint c = h * DK + lid;
                    bfloat16_t s0 = conv_state[c];
                    bfloat16_t s1 = conv_state[CONV_DIM + c];
                    bfloat16_t s2 = conv_state[2 * CONV_DIM + c];
                    bfloat16_t s3 = mixed_qkv[c];

                    new_conv_state[c]                = s1;
                    new_conv_state[CONV_DIM + c]     = s2;
                    new_conv_state[2 * CONV_DIM + c] = s3;

                    float acc = float(s0) * conv_w[c] +
                                float(s1) * conv_w[CONV_DIM + c] +
                                float(s2) * conv_w[2 * CONV_DIM + c] +
                                float(s3) * conv_w[3 * CONV_DIM + c];
                    float y = float(bfloat16_t(acc));
                    float v = float(bfloat16_t(y / (1.0f + metal::exp(-y))));

                    if (h >= uint(2 * HK)) {
                        v_out[(h - 2 * HK) * DK + lid] = bfloat16_t(v);
                    } else {
                        float ss = simd_sum(v * v);
                        if (lane == 0) sg_sums[sg] = ss;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                        total = simd_sum(total);
                        float inv = metal::precise::rsqrt(total + 1e-6f);
                        if (h < uint(HK)) {
                            q_out[h * DK + lid] = bfloat16_t(v * inv * (1.0f / metal::sqrt(float(DK))));
                        } else {
                            k_out[(h - HK) * DK + lid] = bfloat16_t(v * inv);
                        }
                    }
                } else if (lid < uint(HV)) {
                    float x_sp = float(a_in[lid]) + dt_bias[lid];
                    float sp   = (x_sp > 20.0f) ? x_sp : metal::log(1.0f + metal::exp(x_sp));
                    g_out[lid]    = metal::exp(neg_exp_a[lid] * sp);
                    beta_out[lid] = 1.0f / (1.0f + metal::exp(-float(b_in[lid])));
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 10. 融合 GDN 输出 RMSNormGated(sigmoid)（2 核 -> 1 核）
        kernel_rmsnorm_gated_sigmoid_ = mx::fast::metal_kernel(
            "llmoo_rmsnorm_gated_sigmoid",
            {"y", "z", "w", "eps"},
            {"out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = DV / 32;
                threadgroup float sg_sums[N_SG];

                size_t off = size_t(row) * DV + lid;
                float yv   = float(y[off]);
                float acc  = simd_sum(yv * yv);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                total = simd_sum(total);
                float inv_rms = metal::precise::rsqrt(total / float(DV) + eps[0]);
                float yn = float(bfloat16_t(yv * inv_rms * float(w[lid])));
                float gn = 1.0f / (1.0f + metal::exp(-float(z[off])));
                out[off] = bfloat16_t(yn * gn);
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 11. 融合 HC Decode (Split-K 8-SG/row): 8-bit down_proj + hc_activate + block_inject_weight + inject_gate
        // 260 TG × 8 SG = 2080 SG 满载 40 核 M5 Max（每 SG 仅 4 步替代 32 步）
        kernel_hc_down_act_inj_ = mx::fast::metal_kernel(
            "llmoo_hc_down_act_inj",
            {"x", "dw", "ds", "db", "inj_w"},
            {"mix_out", "inj_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int STEPS_PER_SG = (K / 256) / 8;
                threadgroup float sg_sums[8];
                const device bfloat4* xv4 = (const device bfloat4*)x;

                if (row < uint(N_DOWN)) {
                    const device uchar4*     wr = (const device uchar4*)(dw + size_t(row) * N_PACK);
                    const device bfloat16_t* sr = ds + size_t(row) * N_GRP;
                    const device bfloat16_t* br = db + size_t(row) * N_GRP;
                    float acc = 0.0f;
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        uint g   = (v4i * 4) / GS;
                        float4 a0 = float4(xv4[v4i + 0]);
                        float4 a1 = float4(xv4[v4i + 1]);
                        float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                        float dot  = metal::dot(a0, float4(wr[v4i + 0])) + metal::dot(a1, float4(wr[v4i + 1]));
                        acc += float(sr[g]) * dot + float(br[g]) * xsum;
                    }
                    float p = simd_sum(acc);
                    if (lane == 0) sg_sums[sg] = p;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float total = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
                        if (lane == 0) {
                            float s = float(bfloat16_t(total)) * (1.0f / float(HC));
                            mix_out[row] = bfloat16_t(s / (1.0f + metal::exp(-s)));
                        }
                    }
                } else if (HAS_INJ) {
                    uint r = row - uint(N_DOWN);
                    const device bfloat4* wv4 = (const device bfloat4*)(inj_w + size_t(r) * K);
                    float acc = 0.0f;
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        acc += metal::dot(float4(xv4[v4i + 0]), float4(wv4[v4i + 0])) +
                               metal::dot(float4(xv4[v4i + 1]), float4(wv4[v4i + 1]));
                    }
                    float p = simd_sum(acc);
                    if (lane == 0) sg_sums[sg] = p;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float total = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
                        if (lane == 0) {
                            float s = total * (1.0f / float(HC));
                            inj_out[r] = bfloat16_t(2.0f / (1.0f + metal::exp(-s)));
                        }
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 11b. 零-RMSNorm-核 HC Decode Down (Split-K 8-SG/row + 在线从 part_sq 归约 inv_rms 并寄存器内做 RMSNorm)
        // 彻底消除 79 次 kernel_hc_inject_rmsnorm_ 核启动、79 次串行屏障与 79 次 normed[8192] DRAM 往返！
        kernel_hc_down_act_inj_otf_ = mx::fast::metal_kernel(
            "llmoo_hc_down_act_inj_otf",
            {"new_hyper", "part_sq", "w1", "eps", "dw", "ds", "db", "inj_w"},
            {"mix_out", "inj_out", "inv_rms_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int STEPS_PER_SG = (K / 256) / 8; // 4 steps
                threadgroup float sq_sums[8];
                threadgroup float dot_sums[8];

                // 1. 每 2 个 SG 并行归约一条 HC 流的 512 个 partial sum_sq（仅 2 次 float4 读，零原子操作）
                uint stream   = sg >> 1; // 0..3（与本 SG 后续访问的 K 区间 100% 一一对应！）
                uint sub_half = sg & 1;  // 0..1
                const device float4* psq4 = (const device float4*)(part_sq + size_t(stream) * 512 + size_t(sub_half) * 256);
                float4 q0 = psq4[lane * 2 + 0];
                float4 q1 = psq4[lane * 2 + 1];
                float sp  = simd_sum((q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w));
                if (lane == 0) sq_sums[sg] = sp;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float stream_sum = sq_sums[stream * 2] + sq_sums[stream * 2 + 1];
                float inv_rms    = metal::precise::rsqrt(stream_sum / float(D) + eps[0]);
                if (row == 0 && sub_half == 0 && lane == 0) {
                    inv_rms_out[stream] = inv_rms;
                }

                const device bfloat4* hv4 = (const device bfloat4*)new_hyper;
                const device float4*  w1v = (const device float4*)w1;

                if (row < uint(N_DOWN)) {
                    const device uchar4*     wr = (const device uchar4*)(dw + size_t(row) * N_PACK);
                    const device bfloat16_t* sr = ds + size_t(row) * N_GRP;
                    const device bfloat16_t* br = db + size_t(row) * N_GRP;
                    float acc = 0.0f;
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        uint g   = (v4i * 4) / GS;
                        float4 a0 = float4(bfloat4(float4(hv4[v4i + 0]) * inv_rms * w1v[v4i + 0]));
                        float4 a1 = float4(bfloat4(float4(hv4[v4i + 1]) * inv_rms * w1v[v4i + 1]));
                        float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                        float dot  = metal::dot(a0, float4(wr[v4i + 0])) + metal::dot(a1, float4(wr[v4i + 1]));
                        acc += float(sr[g]) * dot + float(br[g]) * xsum;
                    }
                    float p = simd_sum(acc);
                    if (lane == 0) dot_sums[sg] = p;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float total = simd_sum((lane < 8) ? dot_sums[lane] : 0.0f);
                        if (lane == 0) {
                            float s = float(bfloat16_t(total)) * (1.0f / float(HC));
                            mix_out[row] = bfloat16_t(s / (1.0f + metal::exp(-s)));
                        }
                    }
                } else if (HAS_INJ) {
                    uint r = row - uint(N_DOWN);
                    const device bfloat4* wv4 = (const device bfloat4*)(inj_w + size_t(r) * K);
                    float acc = 0.0f;
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        float4 a0 = float4(bfloat4(float4(hv4[v4i + 0]) * inv_rms * w1v[v4i + 0]));
                        float4 a1 = float4(bfloat4(float4(hv4[v4i + 1]) * inv_rms * w1v[v4i + 1]));
                        acc += metal::dot(a0, float4(wv4[v4i + 0])) + metal::dot(a1, float4(wv4[v4i + 1]));
                    }
                    float p = simd_sum(acc);
                    if (lane == 0) dot_sums[sg] = p;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float total = simd_sum((lane < 8) ? dot_sums[lane] : 0.0f);
                        if (lane == 0) {
                            float s = total * (1.0f / float(HC));
                            inj_out[r] = bfloat16_t(2.0f / (1.0f + metal::exp(-s)));
                        }
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 12. 融合 HC Decode: 8-bit up_proj + sigmoid 多流混合
        kernel_hc_up_mix_ = mx::fast::metal_kernel(
            "llmoo_hc_up_mix",
            {"mix", "normed", "uw", "us", "ub"},
            {"out"},
            R"METAL(
                uint c    = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                uint g    = (lane * 8) / GS;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;

                const device bfloat4* mv4 = (const device bfloat4*)mix;
                float4 a0 = float4(mv4[lane * 2 + 0]);
                float4 a1 = float4(mv4[lane * 2 + 1]);
                float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);

                float mixed_acc = 0.0f;
                for (int h = 0; h < HC; ++h) {
                    size_t row = size_t(h) * D + c;
                    const device uchar4* wr = (const device uchar4*)(uw + row * N_PACK) + lane * 2;
                    float dot  = metal::dot(a0, float4(wr[0])) + metal::dot(a1, float4(wr[1]));
                    size_t soff = row * N_GRP + g;
                    float part = float(us[soff]) * dot + float(ub[soff]) * xsum;
                    float u = simd_sum(part);
                    if (lane == 0) {
                        float gate = 1.0f / (1.0f + metal::exp(-float(bfloat16_t(u))));
                        mixed_acc += gate * float(normed[row]);
                    }
                }
                if (lane == 0) {
                    out[c] = bfloat16_t(mixed_acc * (1.0f / float(HC)));
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 12a. 零-RMSNorm-核 HC Decode Up: 在线 RMSNorm(new_hyper) + 8-bit up_proj + sigmoid 多流混合
        kernel_hc_up_mix_otf_ = mx::fast::metal_kernel(
            "llmoo_hc_up_mix_otf",
            {"mix", "new_hyper", "inv_rms_in", "w1", "uw", "us", "ub"},
            {"out"},
            R"METAL(
                uint c    = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                uint g    = (lane * 8) / GS;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;

                const device bfloat4* mv4 = (const device bfloat4*)mix;
                float4 a0 = float4(mv4[lane * 2 + 0]);
                float4 a1 = float4(mv4[lane * 2 + 1]);
                float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);

                float mixed_acc = 0.0f;
                for (int h = 0; h < HC; ++h) {
                    size_t row = size_t(h) * D + c;
                    const device uchar4* wr = (const device uchar4*)(uw + row * N_PACK) + lane * 2;
                    float dot  = metal::dot(a0, float4(wr[0])) + metal::dot(a1, float4(wr[1]));
                    size_t soff = row * N_GRP + g;
                    float part = float(us[soff]) * dot + float(ub[soff]) * xsum;
                    float u = simd_sum(part);
                    if (lane == 0) {
                        float nv   = float(bfloat16_t(float(new_hyper[row]) * inv_rms_in[h] * w1[row]));
                        float gate = 1.0f / (1.0f + metal::exp(-float(bfloat16_t(u))));
                        mixed_acc += gate * nv;
                    }
                }
                if (lane == 0) {
                    out[c] = bfloat16_t(mixed_acc * (1.0f / float(HC)));
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 15. 融合 GDN out_proj [2048, 4096] + HC_INJECT + partial sum_sq
        kernel_outproj_hc_inject_ = mx::fast::metal_kernel(
            "llmoo_outproj_hc_inject",
            {"x", "w", "s", "b", "hyper", "inj_w"},
            {"new_hyper", "part_sq"},
            R"METAL(
                uint tg_y   = threadgroup_position_in_grid.y; // 0..511
                uint sg     = simdgroup_index_in_threadgroup; // 0..1
                uint lane   = thread_index_in_simdgroup;
                uint r_base = tg_y * 4;
                uint row    = r_base + sg * 2;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int G_STEP = 256 / GS;
                threadgroup float tg_br[4];

                const device bfloat4*    xv4 = (const device bfloat4*)x + lane * 2;
                const device uchar4*     w0  = ((const device uchar4*)w) + size_t(row) * N_PACK + lane * 2;
                const device uchar4*     w1  = w0 + N_PACK;
                const device bfloat16_t* s0  = s + size_t(row) * N_GRP + (lane * 8) / GS;
                const device bfloat16_t* b0  = b + size_t(row) * N_GRP + (lane * 8) / GS;
                const device bfloat16_t* s1  = s0 + N_GRP;
                const device bfloat16_t* b1  = b0 + N_GRP;

                float acc0 = 0.0f, acc1 = 0.0f;
                for (int step = 0; step < K / 256; ++step) {
                    float4 a0 = float4(xv4[0]), a1 = float4(xv4[1]);
                    float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                    float d0 = metal::dot(a0, float4(w0[0])) + metal::dot(a1, float4(w0[1]));
                    float d1 = metal::dot(a0, float4(w1[0])) + metal::dot(a1, float4(w1[1]));
                    acc0 += float(s0[0]) * d0 + float(b0[0]) * xsum;
                    acc1 += float(s1[0]) * d1 + float(b1[0]) * xsum;
                    xv4 += 64; w0 += 64; w1 += 64; s0 += G_STEP; b0 += G_STEP; s1 += G_STEP; b1 += G_STEP;
                }
                float t0 = float(bfloat16_t(simd_sum(acc0)));
                float t1 = float(bfloat16_t(simd_sum(acc1)));
                if (lane == 0) {
                    tg_br[sg * 2 + 0] = t0;
                    tg_br[sg * 2 + 1] = t1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0 && lane < uint(HC)) {
                    float iw = float(inj_w[lane]);
                    size_t base = size_t(lane) * D + r_base;
                    float sq = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        bfloat16_t hv = bfloat16_t(float(hyper[base + j]) + tg_br[j] * iw);
                        new_hyper[base + j] = hv;
                        float vf = float(hv);
                        sq += vf * vf;
                    }
                    part_sq[size_t(lane) * 512 + tg_y] = sq;
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 16. 融合 QSA Decode / Batch Verify (L=1..4): Q/K RMSNorm + Partial NeoX RoPE（4 核 -> 1 核 × 10 层，零转置零拷贝）
        kernel_qsa_qk_norm_rope_ = mx::fast::metal_kernel(
            "llmoo_qsa_qk_norm_rope",
            {"q_raw", "k_raw", "q_w1", "k_w1", "eps", "inv_freq", "pos"},
            {"q_out", "k_out"},
            R"METAL(
                uint h    = threadgroup_position_in_grid.y; // 0..N_HEAD-1 -> Q, N_HEAD..N_HEAD+N_KV-1 -> K
                uint t    = threadgroup_position_in_grid.z; // 0..L_TOK-1
                uint lid  = thread_position_in_threadgroup.x; // 0..HDIM-1 (256)
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = HDIM / 32;
                constexpr int HALF = ROPE_DIM / 2;
                threadgroup float sg_sums[N_SG];
                threadgroup float tg_v[ROPE_DIM];

                const bool is_k = (h >= uint(N_HEAD));
                float v = is_k ? float(k_raw[(size_t(t) * N_KV + (h - N_HEAD)) * HDIM + lid])
                               : float(q_raw[(size_t(t) * N_HEAD + h) * (2 * HDIM) + lid]);
                float acc = simd_sum(v * v);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = simd_sum((lane < N_SG) ? sg_sums[lane] : 0.0f);
                float inv_rms = metal::precise::rsqrt(total / float(HDIM) + eps[0]);
                float wv = is_k ? k_w1[lid] : q_w1[lid];
                float nv = float(bfloat16_t(v * inv_rms * wv));

                if (lid < uint(ROPE_DIM)) tg_v[lid] = nv;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                bfloat16_t out_v;
                if (lid < uint(ROPE_DIM)) {
                    uint  pair  = (lid < uint(HALF)) ? lid : (lid - uint(HALF));
                    float theta = float(pos[0] + int(t)) * inv_freq[pair];
                    float cs    = metal::cos(theta);
                    float sn    = metal::sin(theta);
                    float rot   = (lid < uint(HALF))
                                      ? (tg_v[pair] * cs - tg_v[pair + HALF] * sn)
                                      : (tg_v[pair + HALF] * cs + tg_v[pair] * sn);
                    out_v = bfloat16_t(rot);
                } else {
                    out_v = bfloat16_t(nv);
                }
                if (is_k) {
                    k_out[(size_t(h - N_HEAD) * L_TOK + t) * HDIM + lid] = out_v;
                } else {
                    q_out[(size_t(h) * L_TOK + t) * HDIM + lid] = out_v;
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 17. 融合 QSA Decode: attn * sigmoid(gate) + o_proj [2048, 4096] + HC_INJECT + partial sum_sq
        kernel_qsa_oproj_hc_inject_ = mx::fast::metal_kernel(
            "llmoo_qsa_oproj_hc_inject",
            {"attn", "q_raw", "w", "s", "b", "hyper", "inj_w"},
            {"new_hyper", "part_sq"},
            R"METAL(
                uint tg_y   = threadgroup_position_in_grid.y; // 0..511
                uint sg     = simdgroup_index_in_threadgroup; // 0..1
                uint lane   = thread_index_in_simdgroup;
                uint r_base = tg_y * 4;
                uint row    = r_base + sg * 2;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int G_STEP = 256 / GS;
                threadgroup float tg_br[4];

                const device bfloat4*    av4 = (const device bfloat4*)attn + lane * 2;
                const device bfloat4*    gv4 = (const device bfloat4*)q_raw + 64 + lane * 2;
                const device uchar4*     w0  = ((const device uchar4*)w) + size_t(row) * N_PACK + lane * 2;
                const device uchar4*     w1  = w0 + N_PACK;
                const device bfloat16_t* s0  = s + size_t(row) * N_GRP + (lane * 8) / GS;
                const device bfloat16_t* b0  = b + size_t(row) * N_GRP + (lane * 8) / GS;
                const device bfloat16_t* s1  = s0 + N_GRP;
                const device bfloat16_t* b1  = b0 + N_GRP;

                float acc0 = 0.0f, acc1 = 0.0f;
                for (int step = 0; step < K / 256; ++step) {
                    float4 g0 = float4(bfloat4(1.0f / (1.0f + metal::exp(-float4(gv4[0])))));
                    float4 g1 = float4(bfloat4(1.0f / (1.0f + metal::exp(-float4(gv4[1])))));
                    float4 a0 = float4(bfloat4(float4(av4[0]) * g0));
                    float4 a1 = float4(bfloat4(float4(av4[1]) * g1));
                    float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                    float d0 = metal::dot(a0, float4(w0[0])) + metal::dot(a1, float4(w0[1]));
                    float d1 = metal::dot(a0, float4(w1[0])) + metal::dot(a1, float4(w1[1]));
                    acc0 += float(s0[0]) * d0 + float(b0[0]) * xsum;
                    acc1 += float(s1[0]) * d1 + float(b1[0]) * xsum;
                    av4 += 64; gv4 += 128; w0 += 64; w1 += 64; s0 += G_STEP; b0 += G_STEP; s1 += G_STEP; b1 += G_STEP;
                }
                float t0 = float(bfloat16_t(simd_sum(acc0)));
                float t1 = float(bfloat16_t(simd_sum(acc1)));
                if (lane == 0) {
                    tg_br[sg * 2 + 0] = t0;
                    tg_br[sg * 2 + 1] = t1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0 && lane < uint(HC)) {
                    float iw = float(inj_w[lane]);
                    size_t base = size_t(lane) * D + r_base;
                    float sq = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        bfloat16_t hv = bfloat16_t(float(hyper[base + j]) + tg_br[j] * iw);
                        new_hyper[base + j] = hv;
                        float vf = float(hv);
                        sq += vf * vf;
                    }
                    part_sq[size_t(lane) * 512 + tg_y] = sq;
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 12b. MoE Router 高并行 BF16 GEMV（64 TG × 4 SG = 256 SG 满载 M5 Max）
        kernel_router_gemv_ = mx::fast::metal_kernel(
            "llmoo_router_gemv",
            {"x", "w"},
            {"logits"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                const device bfloat4* xv4 = (const device bfloat4*)x;
                const device bfloat4* wv4 = (const device bfloat4*)(w + size_t(row) * D);
                float acc = 0.0f;
                for (int step = 0; step < D / 256; ++step) {
                    uint v4i = uint(step) * 64 + lane * 2;
                    acc += metal::dot(float4(xv4[v4i + 0]), float4(wv4[v4i + 0])) +
                           metal::dot(float4(xv4[v4i + 1]), float4(wv4[v4i + 1]));
                }
                float total = simd_sum(acc);
                if (lane == 0) {
                    logits[row] = bfloat16_t(total);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 13. 融合 MoE Decode Stage 1: 内联 FP32 Softmax/Top-K + Routed(8) + Shared(1) gate+up+SwiGLU + shared_gate（2行/SG 复用 x）
        kernel_moe_qmv_gu_swiglu_ = mx::fast::metal_kernel(
            "llmoo_moe_qmv_gu_swiglu",
            {"x", "logits", "rw", "rs", "rb", "sw", "ss", "sb", "sh_gate_w"},
            {"act_out", "sh_scale_out", "inds_out", "scores_out"},
            R"METAL(
                uint z    = threadgroup_position_in_grid.z;
                uint tg_y = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint sg   = simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = D / 4;
                constexpr int R_GRP  = D / GS_R;
                constexpr int S_GRP  = D / GS_S;

                const bool is_shared = (z == uint(K_EXP));
                uint selected_e = 0;

                if (!is_shared) {
                    threadgroup float sg_max[4];
                    threadgroup float sg_sum[4];
                    threadgroup float sg_val[4];
                    threadgroup uint  sg_idx[4];
                    threadgroup float top_v[K_EXP];
                    threadgroup uint  top_i[K_EXP];
                    threadgroup uint  picked_global;

                    float l0 = float(logits[lid]);
                    float l1 = float(logits[lid + 128]);
                    if (tg_y == 0 && z == 0) {
                        float mv = simd_max(metal::max(l0, l1));
                        if (lane == 0) sg_max[sg] = mv;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float max_v = (lane < 4) ? sg_max[lane] : -INFINITY;
                        max_v = simd_max(max_v);

                        float e0 = metal::exp(l0 - max_v);
                        float e1 = metal::exp(l1 - max_v);
                        float se = simd_sum(e0 + e1);
                        if (lane == 0) sg_sum[sg] = se;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float sum_e = (lane < 4) ? sg_sum[lane] : 0.0f;
                        sum_e = simd_sum(sum_e);
                        float p0 = e0 / sum_e;
                        float p1 = e1 / sum_e;

                        for (int k = 0; k < K_EXP; ++k) {
                            float lp = (p0 >= p1) ? p0 : p1;
                            uint  li = (p0 >= p1) ? lid : (lid + 128);
                            float s_max = simd_max(lp);
                            uint  cand  = (lp == s_max) ? li : 0xFFFFFFFFu;
                            uint  s_idx = simd_min(cand);
                            if (lane == 0) {
                                sg_val[sg] = s_max;
                                sg_idx[sg] = s_idx;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0) {
                                float g_val   = (lane < 4) ? sg_val[lane] : -2.0f;
                                uint  g_idx   = (lane < 4) ? sg_idx[lane] : 0xFFFFFFFFu;
                                float g_max   = simd_max(g_val);
                                uint  w_cand  = (g_val == g_max) ? g_idx : 0xFFFFFFFFu;
                                uint  win_idx = simd_min(w_cand);
                                if (lane == 0) {
                                    picked_global = win_idx;
                                    top_i[k] = win_idx;
                                    top_v[k] = g_max;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (lid == picked_global) {
                                p0 = -2.0f;
                            } else if ((lid + 128) == picked_global) {
                                p1 = -2.0f;
                            }
                        }
                        selected_e = top_i[0];
                        if (lid < uint(K_EXP)) {
                            float w = top_v[lid];
                            if (NORM_TOPK) {
                                float s = 0.0f;
                                for (int k = 0; k < K_EXP; ++k) s += top_v[k];
                                w = w / s;
                            }
                            inds_out[lid]   = top_i[lid];
                            scores_out[lid] = bfloat16_t(w);
                        }
                    } else {
                        float p0 = l0;
                        float p1 = l1;
                        for (uint k = 0; k <= z; ++k) {
                            float lp = (p0 >= p1) ? p0 : p1;
                            uint  li = (p0 >= p1) ? lid : (lid + 128);
                            float s_max = simd_max(lp);
                            uint  cand  = (lp == s_max) ? li : 0xFFFFFFFFu;
                            uint  s_idx = simd_min(cand);
                            if (lane == 0) {
                                sg_val[sg] = s_max;
                                sg_idx[sg] = s_idx;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0) {
                                float g_val   = (lane < 4) ? sg_val[lane] : -INFINITY;
                                uint  g_idx   = (lane < 4) ? sg_idx[lane] : 0xFFFFFFFFu;
                                float g_max   = simd_max(g_val);
                                uint  w_cand  = (g_val == g_max) ? g_idx : 0xFFFFFFFFu;
                                uint  win_idx = simd_min(w_cand);
                                if (lane == 0) picked_global = win_idx;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (lid == picked_global) {
                                p0 = -INFINITY;
                            } else if ((lid + 128) == picked_global) {
                                p1 = -INFINITY;
                            }
                        }
                        selected_e = picked_global;
                    }
                }

                uint r0 = tg_y * 8 + sg * 2;
                uint r1 = r0 + 1;
                const bool do_sh_gate = (is_shared && r0 == 0);

                size_t rg0, ru0, rg1, ru1;
                const device uchar4*     w_base;
                const device bfloat16_t* s_base;
                const device bfloat16_t* b_base;
                int grp_cnt, gs;
                if (!is_shared) {
                    size_t eb = size_t(selected_e) * (2 * INTER);
                    rg0 = eb + r0; ru0 = rg0 + INTER;
                    rg1 = eb + r1; ru1 = rg1 + INTER;
                    w_base = (const device uchar4*)rw;
                    s_base = rs; b_base = rb;
                    grp_cnt = R_GRP; gs = GS_R;
                } else {
                    rg0 = size_t(r0); ru0 = size_t(INTER + r0);
                    rg1 = size_t(r1); ru1 = size_t(INTER + r1);
                    w_base = (const device uchar4*)sw;
                    s_base = ss; b_base = sb;
                    grp_cnt = S_GRP; gs = GS_S;
                }

                const device bfloat4*    xv4  = (const device bfloat4*)x;
                const device bfloat4*    sgv4 = (const device bfloat4*)sh_gate_w;
                const device uchar4*     wrg0 = w_base + rg0 * N_PACK;
                const device uchar4*     wru0 = w_base + ru0 * N_PACK;
                const device uchar4*     wrg1 = w_base + rg1 * N_PACK;
                const device uchar4*     wru1 = w_base + ru1 * N_PACK;
                const device bfloat16_t* srg0 = s_base + rg0 * grp_cnt;
                const device bfloat16_t* brg0 = b_base + rg0 * grp_cnt;
                const device bfloat16_t* sru0 = s_base + ru0 * grp_cnt;
                const device bfloat16_t* bru0 = b_base + ru0 * grp_cnt;
                const device bfloat16_t* srg1 = s_base + rg1 * grp_cnt;
                const device bfloat16_t* brg1 = b_base + rg1 * grp_cnt;
                const device bfloat16_t* sru1 = s_base + ru1 * grp_cnt;
                const device bfloat16_t* bru1 = b_base + ru1 * grp_cnt;

                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, acc_sg = 0.0f;
                for (int step = 0; step < D / 256; ++step) {
                    uint v4i = uint(step) * 64 + lane * 2;
                    uint g   = (v4i * 4) / uint(gs);
                    float4 a0 = float4(xv4[v4i + 0]);
                    float4 a1 = float4(xv4[v4i + 1]);
                    float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);

                    ag0 += float(srg0[g]) * (metal::dot(a0, float4(wrg0[v4i])) + metal::dot(a1, float4(wrg0[v4i + 1]))) + float(brg0[g]) * xsum;
                    au0 += float(sru0[g]) * (metal::dot(a0, float4(wru0[v4i])) + metal::dot(a1, float4(wru0[v4i + 1]))) + float(bru0[g]) * xsum;
                    ag1 += float(srg1[g]) * (metal::dot(a0, float4(wrg1[v4i])) + metal::dot(a1, float4(wrg1[v4i + 1]))) + float(brg1[g]) * xsum;
                    au1 += float(sru1[g]) * (metal::dot(a0, float4(wru1[v4i])) + metal::dot(a1, float4(wru1[v4i + 1]))) + float(bru1[g]) * xsum;

                    if (do_sh_gate) {
                        acc_sg += metal::dot(a0, float4(sgv4[v4i])) + metal::dot(a1, float4(sgv4[v4i + 1]));
                    }
                }
                float gv0 = float(bfloat16_t(simd_sum(ag0)));
                float uv0 = float(bfloat16_t(simd_sum(au0)));
                float gv1 = float(bfloat16_t(simd_sum(ag1)));
                float uv1 = float(bfloat16_t(simd_sum(au1)));
                if (lane == 0) {
                    act_out[size_t(z) * INTER + r0] = bfloat16_t((gv0 / (1.0f + metal::exp(-gv0))) * uv0);
                    act_out[size_t(z) * INTER + r1] = bfloat16_t((gv1 / (1.0f + metal::exp(-gv1))) * uv1);
                }
                if (do_sh_gate) {
                    float sgv = simd_sum(acc_sg);
                    if (lane == 0) {
                        sh_scale_out[0] = bfloat16_t(1.0f / (1.0f + metal::exp(-sgv)));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 14. 融合 MoE Decode Stage 2: 9 并行 SG/TG 同时计算 8 路由专家 + 1 共享专家 down_proj（4行复用 act）并归约合并
        kernel_moe_qmv_down_combine_ = mx::fast::metal_kernel(
            "llmoo_moe_qmv_down_combine",
            {"act", "inds", "scores", "sh_scale", "rw", "rs", "rb", "sw", "ss", "sb"},
            {"out"},
            R"METAL(
                uint r_base = threadgroup_position_in_grid.y * 4;
                uint sg     = simdgroup_index_in_threadgroup; // 0..K_EXP-1 routed, K_EXP shared
                uint lane   = thread_index_in_simdgroup;
                constexpr int N_EXP  = K_EXP + 1;
                constexpr int N_PACK = INTER / 4;
                constexpr int R_GRP  = INTER / GS_R;
                constexpr int S_GRP  = INTER / GS_S;
                threadgroup float tg_part[4 * N_EXP];

                const bool is_shared = (sg == uint(K_EXP));
                const device bfloat4* akv4 = (const device bfloat4*)(act + size_t(sg) * INTER);
                // INTER=512 -> 仅 2 步 (256/step)，将整段 act 一次性装入寄存器供 4 行复用
                float4 a0 = float4(akv4[lane * 2 + 0]);
                float4 a1 = float4(akv4[lane * 2 + 1]);
                float  xs0 = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                float4 a2 = float4(akv4[64 + lane * 2 + 0]);
                float4 a3 = float4(akv4[64 + lane * 2 + 1]);
                float  xs1 = (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);

                size_t row_base;
                const device uchar4*     w_base;
                const device bfloat16_t* s_base;
                const device bfloat16_t* b_base;
                int grp_cnt;
                uint g0, g1;
                float weight_sg;
                if (!is_shared) {
                    uint e = inds[sg];
                    row_base  = size_t(e) * D + r_base;
                    w_base    = (const device uchar4*)rw;
                    s_base    = rs; b_base = rb;
                    grp_cnt   = R_GRP;
                    g0        = (lane * 8) / GS_R;
                    g1        = (256 + lane * 8) / GS_R;
                    weight_sg = float(scores[sg]);
                } else {
                    row_base  = size_t(r_base);
                    w_base    = (const device uchar4*)sw;
                    s_base    = ss; b_base = sb;
                    grp_cnt   = S_GRP;
                    g0        = (lane * 8) / GS_S;
                    g1        = (256 + lane * 8) / GS_S;
                    weight_sg = float(sh_scale[0]);
                }

                for (int j = 0; j < 4; ++j) {
                    size_t row = row_base + uint(j);
                    const device uchar4*     wr = w_base + row * N_PACK;
                    const device bfloat16_t* sr = s_base + row * grp_cnt;
                    const device bfloat16_t* br = b_base + row * grp_cnt;
                    float dot0 = metal::dot(a0, float4(wr[lane * 2 + 0])) + metal::dot(a1, float4(wr[lane * 2 + 1]));
                    float dot1 = metal::dot(a2, float4(wr[64 + lane * 2 + 0])) + metal::dot(a3, float4(wr[64 + lane * 2 + 1]));
                    float acc  = (float(sr[g0]) * dot0 + float(br[g0]) * xs0) +
                                 (float(sr[g1]) * dot1 + float(br[g1]) * xs1);
                    float yj = float(bfloat16_t(simd_sum(acc)));
                    if (lane == 0) {
                        tg_part[j * N_EXP + sg] = yj * weight_sg;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0 && lane < 4) {
                    float sum = 0.0f;
                    for (int k = 0; k < N_EXP; ++k) {
                        sum += tg_part[lane * N_EXP + k];
                    }
                    out[r_base + lane] = bfloat16_t(sum);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 14b. 融合 MoE Decode Stage 2 + HC_INJECT + partial sum_sq（纯 simd_shuffle 零额外屏障，消除 39 次 HC_INJECT_RMSNORM）
        kernel_moe_qmv_down_combine_hc_ = mx::fast::metal_kernel(
            "llmoo_moe_qmv_down_combine_hc",
            {"act", "inds", "scores", "sh_scale", "rw", "rs", "rb", "sw", "ss", "sb", "hyper", "inj_w"},
            {"new_hyper", "part_sq"},
            R"METAL(
                uint tg_y   = threadgroup_position_in_grid.y; // 0..511
                uint r_base = tg_y * 4;
                uint sg     = simdgroup_index_in_threadgroup; // 0..K_EXP-1 routed, K_EXP shared
                uint lane   = thread_index_in_simdgroup;
                constexpr int N_EXP  = K_EXP + 1;
                constexpr int N_PACK = INTER / 4;
                constexpr int R_GRP  = INTER / GS_R;
                constexpr int S_GRP  = INTER / GS_S;
                threadgroup float tg_part[4 * N_EXP];

                const bool is_shared = (sg == uint(K_EXP));
                const device bfloat4* akv4 = (const device bfloat4*)(act + size_t(sg) * INTER);
                float4 a0 = float4(akv4[lane * 2 + 0]);
                float4 a1 = float4(akv4[lane * 2 + 1]);
                float  xs0 = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                float4 a2 = float4(akv4[64 + lane * 2 + 0]);
                float4 a3 = float4(akv4[64 + lane * 2 + 1]);
                float  xs1 = (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);

                size_t row_base;
                const device uchar4*     w_base;
                const device bfloat16_t* s_base;
                const device bfloat16_t* b_base;
                int grp_cnt;
                uint g0, g1;
                float weight_sg;
                if (!is_shared) {
                    uint e = inds[sg];
                    row_base  = size_t(e) * D + r_base;
                    w_base    = (const device uchar4*)rw;
                    s_base    = rs; b_base = rb;
                    grp_cnt   = R_GRP;
                    g0        = (lane * 8) / GS_R;
                    g1        = (256 + lane * 8) / GS_R;
                    weight_sg = float(scores[sg]);
                } else {
                    row_base  = size_t(r_base);
                    w_base    = (const device uchar4*)sw;
                    s_base    = ss; b_base = sb;
                    grp_cnt   = S_GRP;
                    g0        = (lane * 8) / GS_S;
                    g1        = (256 + lane * 8) / GS_S;
                    weight_sg = float(sh_scale[0]);
                }

                for (int j = 0; j < 4; ++j) {
                    size_t row = row_base + uint(j);
                    const device uchar4*     wr = w_base + row * N_PACK;
                    const device bfloat16_t* sr = s_base + row * grp_cnt;
                    const device bfloat16_t* br = b_base + row * grp_cnt;
                    float dot0 = metal::dot(a0, float4(wr[lane * 2 + 0])) + metal::dot(a1, float4(wr[lane * 2 + 1]));
                    float dot1 = metal::dot(a2, float4(wr[64 + lane * 2 + 0])) + metal::dot(a3, float4(wr[64 + lane * 2 + 1]));
                    float acc  = (float(sr[g0]) * dot0 + float(br[g0]) * xs0) +
                                 (float(sr[g1]) * dot1 + float(br[g1]) * xs1);
                    float yj = float(bfloat16_t(simd_sum(acc)));
                    if (lane == 0) {
                        tg_part[j * N_EXP + sg] = yj * weight_sg;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float my_br = 0.0f;
                    if (lane < 4) {
                        float sum = 0.0f;
                        for (int k = 0; k < N_EXP; ++k) sum += tg_part[lane * N_EXP + k];
                        my_br = float(bfloat16_t(sum));
                    }
                    float br0 = simd_shuffle(my_br, 0);
                    float br1 = simd_shuffle(my_br, 1);
                    float br2 = simd_shuffle(my_br, 2);
                    float br3 = simd_shuffle(my_br, 3);
                    if (lane < uint(HC)) {
                        float iw = float(inj_w[lane]);
                        size_t base = size_t(lane) * D + r_base;
                        bfloat16_t h0 = bfloat16_t(float(hyper[base + 0]) + br0 * iw);
                        bfloat16_t h1 = bfloat16_t(float(hyper[base + 1]) + br1 * iw);
                        bfloat16_t h2 = bfloat16_t(float(hyper[base + 2]) + br2 * iw);
                        bfloat16_t h3 = bfloat16_t(float(hyper[base + 3]) + br3 * iw);
                        new_hyper[base + 0] = h0; new_hyper[base + 1] = h1;
                        new_hyper[base + 2] = h2; new_hyper[base + 3] = h3;
                        float f0 = float(h0), f1 = float(h1), f2 = float(h2), f3 = float(h3);
                        part_sq[size_t(lane) * 512 + tg_y] = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // ====================================================================
        // MTP 批量验证 (L = 2..4) 专用融合微内核（权重单次读取跨 L token 复用 + MoE 专家去重！）
        // ====================================================================
        // 18. Batch HC Down + Activate + Inject Gate (L=2..4, 权重仅读 1 次，80 层 5.10ms -> 2.29ms)
        kernel_hc_down_act_inj_batch_ = mx::fast::metal_kernel(
            "llmoo_hc_down_act_inj_batch",
            {"x", "dw", "ds", "db", "inj_w"},
            {"mix_out", "inj_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int STEPS_PER_SG = (K / 256) / 8;
                threadgroup float sg_sums[8 * 4];

                if (row < uint(N_DOWN)) {
                    const device uchar4*     wr = (const device uchar4*)(dw + size_t(row) * N_PACK);
                    const device bfloat16_t* sr = ds + size_t(row) * N_GRP;
                    const device bfloat16_t* br = db + size_t(row) * N_GRP;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        uint g   = (v4i * 4) / GS;
                        float4 wv0 = float4(wr[v4i + 0]);
                        float4 wv1 = float4(wr[v4i + 1]);
                        float sv = float(sr[g]);
                        float bv = float(br[g]);
                        for (int t = 0; t < L_TOK; ++t) {
                            const device bfloat4* xv4 = (const device bfloat4*)(x + size_t(t) * K);
                            float4 a0 = float4(xv4[v4i + 0]);
                            float4 a1 = float4(xv4[v4i + 1]);
                            float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                            float dot  = metal::dot(a0, wv0) + metal::dot(a1, wv1);
                            acc[t] += sv * dot + bv * xsum;
                        }
                    }
                    for (int t = 0; t < L_TOK; ++t) {
                        float p = simd_sum(acc[t]);
                        if (lane == 0) sg_sums[t * 8 + sg] = p;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        for (int t = 0; t < L_TOK; ++t) {
                            float total = simd_sum((lane < 8) ? sg_sums[t * 8 + lane] : 0.0f);
                            if (lane == 0) {
                                float sv = float(bfloat16_t(total)) * (1.0f / float(HC));
                                mix_out[size_t(t) * N_DOWN + row] = bfloat16_t(sv / (1.0f + metal::exp(-sv)));
                            }
                        }
                    }
                } else if (HAS_INJ) {
                    uint r = row - uint(N_DOWN);
                    const device bfloat4* wv4 = (const device bfloat4*)(inj_w + size_t(r) * K);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        float4 w0 = float4(wv4[v4i + 0]);
                        float4 w1 = float4(wv4[v4i + 1]);
                        for (int t = 0; t < L_TOK; ++t) {
                            const device bfloat4* xv4 = (const device bfloat4*)(x + size_t(t) * K);
                            acc[t] += metal::dot(float4(xv4[v4i + 0]), w0) + metal::dot(float4(xv4[v4i + 1]), w1);
                        }
                    }
                    for (int t = 0; t < L_TOK; ++t) {
                        float p = simd_sum(acc[t]);
                        if (lane == 0) sg_sums[t * 8 + sg] = p;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        for (int t = 0; t < L_TOK; ++t) {
                            float total = simd_sum((lane < 8) ? sg_sums[t * 8 + lane] : 0.0f);
                            if (lane == 0) {
                                float sv = total * (1.0f / float(HC));
                                inj_out[size_t(t) * HC + r] = bfloat16_t(2.0f / (1.0f + metal::exp(-sv)));
                            }
                        }
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 19. Batch HC Up + Sigmoid Mix (L=2..4, 权重单次读取跨 L token 复用)
        kernel_hc_up_mix_batch_ = mx::fast::metal_kernel(
            "llmoo_hc_up_mix_batch",
            {"mix", "normed", "uw", "us", "ub"},
            {"out"},
            R"METAL(
                uint c    = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                uint g    = (lane * 8) / GS;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;

                float4 ma0[4], ma1[4];
                float  mxs[4];
                float  mixed_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int t = 0; t < L_TOK; ++t) {
                    const device bfloat4* mv4 = (const device bfloat4*)(mix + size_t(t) * K);
                    ma0[t] = float4(mv4[lane * 2 + 0]);
                    ma1[t] = float4(mv4[lane * 2 + 1]);
                    mxs[t] = (ma0[t].x + ma0[t].y + ma0[t].z + ma0[t].w) + (ma1[t].x + ma1[t].y + ma1[t].z + ma1[t].w);
                }
                for (int h = 0; h < HC; ++h) {
                    size_t row = size_t(h) * D + c;
                    const device uchar4* wr = (const device uchar4*)(uw + row * N_PACK) + lane * 2;
                    float4 w0 = float4(wr[0]);
                    float4 w1 = float4(wr[1]);
                    size_t soff = row * N_GRP + g;
                    float sv = float(us[soff]);
                    float bv = float(ub[soff]);
                    for (int t = 0; t < L_TOK; ++t) {
                        float dot = metal::dot(ma0[t], w0) + metal::dot(ma1[t], w1);
                        float u   = simd_sum(sv * dot + bv * mxs[t]);
                        if (lane == 0) {
                            float gate = 1.0f / (1.0f + metal::exp(-float(bfloat16_t(u))));
                            mixed_acc[t] += gate * float(normed[size_t(t) * (HC * D) + row]);
                        }
                    }
                }
                if (lane == 0) {
                    for (int t = 0; t < L_TOK; ++t) {
                        out[size_t(t) * D + c] = bfloat16_t(mixed_acc[t] * (1.0f / float(HC)));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 20. Batch GDN Prework (L=2..4): conv_in 拼接 + 4-tap conv1d + SiLU + Q/K L2 Norm + g/beta（7 核 -> 1 核）
        kernel_gdn_batch_prework_ = mx::fast::metal_kernel(
            "llmoo_gdn_batch_prework",
            {"mixed_qkv", "conv_state", "conv_w", "a_in", "b_in", "neg_exp_a", "dt_bias"},
            {"q_out", "k_out", "v_out", "conv_in_out", "g_out", "beta_out"},
            R"METAL(
                uint h    = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = DK / 32;
                threadgroup float sg_sums[4 * N_SG]; // 每 token 独立槽位，零 WAR 竞争

                if (h < uint(2 * HK + HV)) {
                    uint c = h * DK + lid;
                    bfloat16_t buf[7]; // 3 state + up to 4 new tokens
                    for (int i = 0; i < 3; ++i) {
                        buf[i] = conv_state[size_t(i) * CONV_DIM + c];
                        conv_in_out[size_t(i) * CONV_DIM + c] = buf[i];
                    }
                    for (int t = 0; t < L_TOK; ++t) {
                        buf[3 + t] = mixed_qkv[size_t(t) * CONV_DIM + c];
                        conv_in_out[size_t(3 + t) * CONV_DIM + c] = buf[3 + t];
                    }
                    float w0 = conv_w[c];
                    float w1 = conv_w[CONV_DIM + c];
                    float w2 = conv_w[2 * CONV_DIM + c];
                    float w3 = conv_w[3 * CONV_DIM + c];

                    for (int t = 0; t < L_TOK; ++t) {
                        float acc = float(buf[t + 0]) * w0 + float(buf[t + 1]) * w1 +
                                    float(buf[t + 2]) * w2 + float(buf[t + 3]) * w3;
                        float y = float(bfloat16_t(acc));
                        float v = float(bfloat16_t(y / (1.0f + metal::exp(-y))));
                        if (h >= uint(2 * HK)) {
                            v_out[(size_t(t) * HV + (h - 2 * HK)) * DK + lid] = bfloat16_t(v);
                        } else {
                            float ss = simd_sum(v * v);
                            if (lane == 0) sg_sums[t * N_SG + sg] = ss;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            float total = simd_sum((lane < N_SG) ? sg_sums[t * N_SG + lane] : 0.0f);
                            float inv = metal::precise::rsqrt(total + 1e-6f);
                            if (h < uint(HK)) {
                                q_out[(size_t(t) * HK + h) * DK + lid] = bfloat16_t(v * inv * (1.0f / metal::sqrt(float(DK))));
                            } else {
                                k_out[(size_t(t) * HK + (h - HK)) * DK + lid] = bfloat16_t(v * inv);
                            }
                        }
                    }
                } else if (lid < uint(HV)) {
                    float neg_a = neg_exp_a[lid];
                    float dtb   = dt_bias[lid];
                    for (int t = 0; t < L_TOK; ++t) {
                        float x_sp = float(a_in[size_t(t) * HV + lid]) + dtb;
                        float sp   = (x_sp > 20.0f) ? x_sp : metal::log(1.0f + metal::exp(x_sp));
                        g_out[size_t(t) * HV + lid]    = metal::exp(neg_a * sp);
                        beta_out[size_t(t) * HV + lid] = 1.0f / (1.0f + metal::exp(-float(b_in[size_t(t) * HV + lid])));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 21. Batch MoE 专家去重路由器 (L=2..4): FP32 Softmax + Top-K + 跨 token 专家合并去重（将 ~32 次专家读降至 ~16-19 次！）
        kernel_moe_dedup_router_ = mx::fast::metal_kernel(
            "llmoo_moe_dedup_router",
            {"logits"},
            {"u_exp", "u_mask", "u_scores", "n_uniq"},
            R"METAL(
                uint lid  = thread_position_in_threadgroup.x; // 0..255
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = E / 32;
                threadgroup float sg_max[N_SG];
                threadgroup float sg_sum[N_SG];
                threadgroup float sg_val[N_SG];
                threadgroup uint  sg_idx[N_SG];
                threadgroup float top_v[K_EXP];
                threadgroup uint  top_i[K_EXP];
                threadgroup uint  picked_global;
                threadgroup uint  exp_mask[E];
                threadgroup float exp_score[E * 4];

                exp_mask[lid] = 0u;
                for (int t = 0; t < L_TOK; ++t) exp_score[lid * 4 + t] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int t = 0; t < L_TOK; ++t) {
                    float x  = float(logits[size_t(t) * E + lid]);
                    float mv = simd_max(x);
                    if (lane == 0) sg_max[sg] = mv;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float max_v = simd_max((lane < N_SG) ? sg_max[lane] : -INFINITY);
                    float ex = metal::exp(x - max_v);
                    float se = simd_sum(ex);
                    if (lane == 0) sg_sum[sg] = se;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sum_e = simd_sum((lane < N_SG) ? sg_sum[lane] : 0.0f);
                    float cur_p = ex / sum_e;

                    for (int k = 0; k < K_EXP; ++k) {
                        float s_max = simd_max(cur_p);
                        uint  cand  = (cur_p == s_max) ? lid : 0xFFFFFFFFu;
                        uint  s_idx = simd_min(cand);
                        if (lane == 0) { sg_val[sg] = s_max; sg_idx[sg] = s_idx; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0) {
                            float g_val   = (lane < N_SG) ? sg_val[lane] : -2.0f;
                            uint  g_idx   = (lane < N_SG) ? sg_idx[lane] : 0xFFFFFFFFu;
                            float g_max   = simd_max(g_val);
                            uint  w_cand  = (g_val == g_max) ? g_idx : 0xFFFFFFFFu;
                            uint  win_idx = simd_min(w_cand);
                            if (lane == 0) { picked_global = win_idx; top_i[k] = win_idx; top_v[k] = g_max; }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (lid == picked_global) cur_p = -2.0f;
                    }
                    if (lid < uint(K_EXP)) {
                        float w = top_v[lid];
                        if (NORM_TOPK) {
                            float s = 0.0f;
                            for (int k = 0; k < K_EXP; ++k) s += top_v[k];
                            w = w / s;
                        }
                        w = float(bfloat16_t(w));
                        uint e = top_i[lid];
                        exp_mask[e] |= (1u << uint(t));
                        exp_score[e * 4 + t] = w;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (lid == 0) {
                    uint u = 0;
                    for (uint e = 0; e < uint(E); ++e) {
                        uint m = exp_mask[e];
                        if (m != 0u) {
                            u_exp[u]  = e;
                            u_mask[u] = m;
                            for (int t = 0; t < L_TOK; ++t) u_scores[u * 4 + t] = exp_score[e * 4 + t];
                            ++u;
                        }
                    }
                    n_uniq[0] = u;
                    for (; u < uint(MAX_U); ++u) {
                        u_exp[u]  = 0xFFFFFFFFu;
                        u_mask[u] = 0u;
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 22. Batch MoE Stage 1 (L=2..4): 唯一专家 gate+up+SwiGLU + Shared Expert（单次读权重跨 token 复用，1 行/SG 零溢出）
        kernel_moe_batch_gu_swiglu_ = mx::fast::metal_kernel(
            "llmoo_moe_batch_gu_swiglu",
            {"x", "u_exp", "u_mask", "rw", "rs", "rb", "sw", "ss", "sb", "sh_gate_w"},
            {"act_out", "sh_scale_out"},
            R"METAL(
                uint z    = threadgroup_position_in_grid.z;
                uint r    = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = D / 4;
                constexpr int R_GRP  = D / GS_R;
                constexpr int S_GRP  = D / GS_S;

                const bool is_shared = (z == uint(MAX_U));
                uint selected_e = 0;
                uint mask = (1u << uint(L_TOK)) - 1u;
                if (!is_shared) {
                    selected_e = u_exp[z];
                    if (selected_e == 0xFFFFFFFFu) return;
                    mask = u_mask[z];
                }
                const bool do_sh_gate = (is_shared && r == 0);
                size_t rg = is_shared ? size_t(r) : (size_t(selected_e) * (2 * INTER) + r);
                size_t ru = rg + INTER;
                const device uchar4*     w_base = (const device uchar4*)(is_shared ? sw : rw);
                const device bfloat16_t* s_base = is_shared ? ss : rs;
                const device bfloat16_t* b_base = is_shared ? sb : rb;
                int grp_cnt = is_shared ? S_GRP : R_GRP;
                int gs      = is_shared ? GS_S  : GS_R;

                const device uchar4*     wrg = w_base + rg * N_PACK;
                const device uchar4*     wru = w_base + ru * N_PACK;
                const device bfloat16_t *srg = s_base + rg * grp_cnt, *brg = b_base + rg * grp_cnt;
                const device bfloat16_t *sru = s_base + ru * grp_cnt, *bru = b_base + ru * grp_cnt;
                const device bfloat4*    sgv4 = (const device bfloat4*)sh_gate_w;

                float ag0=0.0f, ag1=0.0f, ag2=0.0f, ag3=0.0f;
                float au0=0.0f, au1=0.0f, au2=0.0f, au3=0.0f;
                float sg0=0.0f, sg1=0.0f, sg2=0.0f, sg3=0.0f;
                const device bfloat4* x0 = (const device bfloat4*)(x + 0 * D);
                const device bfloat4* x1 = (const device bfloat4*)(x + 1 * D);
                const device bfloat4* x2 = (const device bfloat4*)(x + 2 * D);
                const device bfloat4* x3 = (const device bfloat4*)(x + 3 * D);

                for (int step = 0; step < D / 256; ++step) {
                    uint v4i = uint(step) * 64 + lane * 2;
                    uint g   = (v4i * 4) / uint(gs);
                    float4 wga = float4(wrg[v4i]), wgb = float4(wrg[v4i + 1]);
                    float4 wua = float4(wru[v4i]), wub = float4(wru[v4i + 1]);
                    float sgs = float(srg[g]), bgs = float(brg[g]);
                    float sus = float(sru[g]), bus = float(bru[g]);
                    float4 sh0, sh1;
                    if (do_sh_gate) { sh0 = float4(sgv4[v4i]); sh1 = float4(sgv4[v4i + 1]); }
                    if (mask & 1u) {
                        float4 a0=float4(x0[v4i]), a1=float4(x0[v4i + 1]);
                        float xs=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        ag0 += sgs*(metal::dot(a0,wga)+metal::dot(a1,wgb))+bgs*xs;
                        au0 += sus*(metal::dot(a0,wua)+metal::dot(a1,wub))+bus*xs;
                        if (do_sh_gate) sg0 += metal::dot(a0,sh0)+metal::dot(a1,sh1);
                    }
                    if ((L_TOK > 1) && (mask & 2u)) {
                        float4 a0=float4(x1[v4i]), a1=float4(x1[v4i + 1]);
                        float xs=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        ag1 += sgs*(metal::dot(a0,wga)+metal::dot(a1,wgb))+bgs*xs;
                        au1 += sus*(metal::dot(a0,wua)+metal::dot(a1,wub))+bus*xs;
                        if (do_sh_gate) sg1 += metal::dot(a0,sh0)+metal::dot(a1,sh1);
                    }
                    if ((L_TOK > 2) && (mask & 4u)) {
                        float4 a0=float4(x2[v4i]), a1=float4(x2[v4i + 1]);
                        float xs=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        ag2 += sgs*(metal::dot(a0,wga)+metal::dot(a1,wgb))+bgs*xs;
                        au2 += sus*(metal::dot(a0,wua)+metal::dot(a1,wub))+bus*xs;
                        if (do_sh_gate) sg2 += metal::dot(a0,sh0)+metal::dot(a1,sh1);
                    }
                    if ((L_TOK > 3) && (mask & 8u)) {
                        float4 a0=float4(x3[v4i]), a1=float4(x3[v4i + 1]);
                        float xs=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        ag3 += sgs*(metal::dot(a0,wga)+metal::dot(a1,wgb))+bgs*xs;
                        au3 += sus*(metal::dot(a0,wua)+metal::dot(a1,wub))+bus*xs;
                        if (do_sh_gate) sg3 += metal::dot(a0,sh0)+metal::dot(a1,sh1);
                    }
                }
                if (mask & 1u) {
                    float gv = float(bfloat16_t(simd_sum(ag0))), uv = float(bfloat16_t(simd_sum(au0)));
                    if (lane == 0) act_out[(size_t(z) * 4 + 0) * INTER + r] = bfloat16_t((gv / (1.0f + metal::exp(-gv))) * uv);
                    if (do_sh_gate) { float sv = simd_sum(sg0); if (lane == 0) sh_scale_out[0] = bfloat16_t(1.0f / (1.0f + metal::exp(-sv))); }
                }
                if ((L_TOK > 1) && (mask & 2u)) {
                    float gv = float(bfloat16_t(simd_sum(ag1))), uv = float(bfloat16_t(simd_sum(au1)));
                    if (lane == 0) act_out[(size_t(z) * 4 + 1) * INTER + r] = bfloat16_t((gv / (1.0f + metal::exp(-gv))) * uv);
                    if (do_sh_gate) { float sv = simd_sum(sg1); if (lane == 0) sh_scale_out[1] = bfloat16_t(1.0f / (1.0f + metal::exp(-sv))); }
                }
                if ((L_TOK > 2) && (mask & 4u)) {
                    float gv = float(bfloat16_t(simd_sum(ag2))), uv = float(bfloat16_t(simd_sum(au2)));
                    if (lane == 0) act_out[(size_t(z) * 4 + 2) * INTER + r] = bfloat16_t((gv / (1.0f + metal::exp(-gv))) * uv);
                    if (do_sh_gate) { float sv = simd_sum(sg2); if (lane == 0) sh_scale_out[2] = bfloat16_t(1.0f / (1.0f + metal::exp(-sv))); }
                }
                if ((L_TOK > 3) && (mask & 8u)) {
                    float gv = float(bfloat16_t(simd_sum(ag3))), uv = float(bfloat16_t(simd_sum(au3)));
                    if (lane == 0) act_out[(size_t(z) * 4 + 3) * INTER + r] = bfloat16_t((gv / (1.0f + metal::exp(-gv))) * uv);
                    if (do_sh_gate) { float sv = simd_sum(sg3); if (lane == 0) sh_scale_out[3] = bfloat16_t(1.0f / (1.0f + metal::exp(-sv))); }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 23. Batch MoE Stage 2 (L=2..4): 8 并行 SG/TG 切分唯一专家 down_proj + Shared Expert 合并输出
        kernel_moe_batch_down_combine_ = mx::fast::metal_kernel(
            "llmoo_moe_batch_down_combine",
            {"act", "u_exp", "u_mask", "u_scores", "n_uniq", "sh_scale", "rw", "rs", "rb", "sw", "ss", "sb"},
            {"out"},
            R"METAL(
                uint r    = threadgroup_position_in_grid.y; // 0..2047
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = INTER / 4;
                constexpr int R_GRP  = INTER / GS_R;
                constexpr int S_GRP  = INTER / GS_S;
                uint g0_r = (lane * 8) / GS_R, g1_r = (256 + lane * 8) / GS_R;
                uint g0_s = (lane * 8) / GS_S, g1_s = (256 + lane * 8) / GS_S;
                threadgroup float tg_acc[4 * 8];

                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                uint nu = n_uniq[0];

                if (sg == (nu & 7u)) {
                    const device uchar4* wr = ((const device uchar4*)sw) + size_t(r) * N_PACK;
                    float4 w0 = float4(wr[lane*2+0]), w1 = float4(wr[lane*2+1]);
                    float4 w2 = float4(wr[64+lane*2+0]), w3 = float4(wr[64+lane*2+1]);
                    const device bfloat16_t* sr = ss + size_t(r) * S_GRP;
                    const device bfloat16_t* br = sb + size_t(r) * S_GRP;
                    float s0 = float(sr[g0_s]), b0 = float(br[g0_s]), s1 = float(sr[g1_s]), b1 = float(br[g1_s]);
                    for (int t = 0; t < L_TOK; ++t) {
                        const device bfloat4* av = (const device bfloat4*)(act + (size_t(MAX_U) * 4 + uint(t)) * INTER);
                        float4 a0=float4(av[lane*2+0]), a1=float4(av[lane*2+1]);
                        float4 a2=float4(av[64+lane*2+0]), a3=float4(av[64+lane*2+1]);
                        float xs0=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        float xs1=(a2.x+a2.y+a2.z+a2.w)+(a3.x+a3.y+a3.z+a3.w);
                        float acc=(s0*(metal::dot(a0,w0)+metal::dot(a1,w1))+b0*xs0)+
                                  (s1*(metal::dot(a2,w2)+metal::dot(a3,w3))+b1*xs1);
                        float yt = float(bfloat16_t(simd_sum(acc)));
                        if (lane == 0) {
                            float v = yt * float(sh_scale[t]);
                            if (t == 0) o0 += v; else if (t == 1) o1 += v; else if (t == 2) o2 += v; else o3 += v;
                        }
                    }
                }

                for (uint u = sg; u < nu; u += 8u) {
                    uint e = u_exp[u];
                    uint m = u_mask[u];
                    size_t row = size_t(e) * D + r;
                    const device uchar4* wr = ((const device uchar4*)rw) + row * N_PACK;
                    float4 w0 = float4(wr[lane*2+0]), w1 = float4(wr[lane*2+1]);
                    float4 w2 = float4(wr[64+lane*2+0]), w3 = float4(wr[64+lane*2+1]);
                    const device bfloat16_t* sr = rs + row * R_GRP;
                    const device bfloat16_t* br = rb + row * R_GRP;
                    float s0 = float(sr[g0_r]), b0 = float(br[g0_r]), s1 = float(sr[g1_r]), b1 = float(br[g1_r]);
                    for (int t = 0; t < L_TOK; ++t) {
                        if (!((m >> uint(t)) & 1u)) continue;
                        const device bfloat4* av = (const device bfloat4*)(act + (size_t(u) * 4 + uint(t)) * INTER);
                        float4 a0=float4(av[lane*2+0]), a1=float4(av[lane*2+1]);
                        float4 a2=float4(av[64+lane*2+0]), a3=float4(av[64+lane*2+1]);
                        float xs0=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        float xs1=(a2.x+a2.y+a2.z+a2.w)+(a3.x+a3.y+a3.z+a3.w);
                        float acc=(s0*(metal::dot(a0,w0)+metal::dot(a1,w1))+b0*xs0)+
                                  (s1*(metal::dot(a2,w2)+metal::dot(a3,w3))+b1*xs1);
                        float yt = float(bfloat16_t(simd_sum(acc)));
                        if (lane == 0) {
                            float v = yt * u_scores[u * 4 + t];
                            if (t == 0) o0 += v; else if (t == 1) o1 += v; else if (t == 2) o2 += v; else o3 += v;
                        }
                    }
                }
                if (lane == 0) {
                    tg_acc[0 * 8 + sg] = o0; tg_acc[1 * 8 + sg] = o1;
                    tg_acc[2 * 8 + sg] = o2; tg_acc[3 * 8 + sg] = o3;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0 && lane < uint(L_TOK)) {
                    float s = 0.0f;
                    for (int k = 0; k < 8; ++k) s += tg_acc[lane * 8 + k];
                    out[size_t(lane) * D + r] = bfloat16_t(s);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // ====================================================================
        // 同头多请求 (Shared-Prefix Multi-Request) Hydragen / Cascade Attention 融合微内核
        // ====================================================================
        // 24. Cascade Stage 1: 8-SG 协作分块加载单份共享 K_prefix/V_prefix [1, HKV, P_LEN, HDIM] 至 TG SRAM，
        //     跨批次 B 与 GQA 头共享单次 DRAM 读取，输出精确 FP32 (O_prefix, LSE_prefix)
        kernel_cascade_prefix_attn_ = mx::fast::metal_kernel(
            "llmoo_cascade_prefix_attn",
            {"q", "k_p", "v_p", "dims"},
            {"o_p", "lse_p"},
            R"METAL(
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;      // 0..31
                uint lid  = thread_position_in_threadgroup.x; // 0..255
                constexpr int GQA   = HQ / HKV;
                constexpr int ELEMS = HDIM / 32;

                const uint B_RT     = uint(dims[0]);
                const uint Q_LEN    = uint(dims[1]);
                const uint P_LEN    = uint(dims[2]);
                const uint N_SPLITS = uint(dims[3]);
                const uint TOTAL_Q  = B_RT * uint(GQA) * Q_LEN;

                uint kv_h = threadgroup_position_in_grid.y / N_SPLITS;
                uint sp   = threadgroup_position_in_grid.y % N_SPLITS;

                uint q_linear = threadgroup_position_in_grid.z * 8u + sg;
                const bool active_q = (q_linear < TOTAL_Q);

                uint qi   = q_linear % Q_LEN;
                uint qtmp = q_linear / Q_LEN;
                uint g    = qtmp % uint(GQA);
                uint b    = qtmp / uint(GQA);
                uint hq   = kv_h * uint(GQA) + g;

                float qr[ELEMS];
                float orv[ELEMS];
                for (int e = 0; e < ELEMS; ++e) { qr[e] = 0.0f; orv[e] = 0.0f; }
                if (active_q) {
                    size_t q_off = ((size_t(b) * uint(HQ) + hq) * Q_LEN + qi) * uint(HDIM) + lane * uint(ELEMS);
                    for (int e = 0; e < ELEMS; ++e) {
                        qr[e] = float(q[q_off + uint(e)]);
                    }
                }

                float m = -INFINITY;
                float l = 0.0f;
                const float scale = metal::rsqrt(float(HDIM));

                const uint chunk = (P_LEN + N_SPLITS - 1u) / N_SPLITS;
                const uint p_beg = sp * chunk;
                const uint p_end = (p_beg + chunk <= P_LEN) ? (p_beg + chunk) : P_LEN;

                threadgroup T tg_k[TILE_P * HDIM];
                threadgroup T tg_v[TILE_P * HDIM];

                for (uint p0 = p_beg; p0 < p_end; p0 += uint(TILE_P)) {
                    uint tlen = (p0 + uint(TILE_P) <= p_end) ? uint(TILE_P) : (p_end - p0);
                    const size_t kv_base = (size_t(kv_h) * P_LEN + p0) * uint(HDIM);
                    const uint total_el  = tlen * uint(HDIM);
                    for (uint idx = lid; idx < total_el; idx += 256u) {
                        tg_k[idx] = k_p[kv_base + idx];
                        tg_v[idx] = v_p[kv_base + idx];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (active_q) {
                        for (uint t = 0; t < tlen; ++t) {
                            uint row_off = t * uint(HDIM) + lane * uint(ELEMS);
                            float dot = 0.0f;
                            for (int e = 0; e < ELEMS; ++e) {
                                dot += qr[e] * float(tg_k[row_off + uint(e)]);
                            }
                            float score = simd_sum(dot) * scale;
                            float m_new = metal::max(m, score);
                            float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
                            float beta  = metal::exp(score - m_new);
                            l = l * alpha + beta;
                            for (int e = 0; e < ELEMS; ++e) {
                                orv[e] = orv[e] * alpha + beta * float(tg_v[row_off + uint(e)]);
                            }
                            m = m_new;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (active_q) {
                    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                    const size_t lse_stride = size_t(B_RT) * uint(HQ) * Q_LEN;
                    const size_t q_flat     = (size_t(b) * uint(HQ) + hq) * Q_LEN + qi;
                    const size_t o_off      = (size_t(sp) * lse_stride + q_flat) * uint(HDIM) + lane * uint(ELEMS);
                    for (int e = 0; e < ELEMS; ++e) {
                        o_p[o_off + uint(e)] = orv[e] * inv_l;
                    }
                    if (lane == 0) {
                        lse_p[size_t(sp) * lse_stride + q_flat] = (l > 0.0f) ? (m + metal::log(l)) : -INFINITY;
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 25. Cascade Stage 2: 融合 Split-P 前缀 LSE 归约 + 私有后缀注意力合并（支持变长后缀精确掩码，直接输出 [B, Q_LEN, HQ*HDIM]）
        kernel_cascade_suffix_merge_ = mx::fast::metal_kernel(
            "llmoo_cascade_suffix_merge",
            {"q", "k_s", "v_s", "o_p", "lse_p", "suf_lens", "dims"},
            {"out"},
            R"METAL(
                uint lane = thread_index_in_simdgroup; // 0..31
                uint hq   = threadgroup_position_in_grid.y;
                uint bq   = threadgroup_position_in_grid.z;
                constexpr int GQA   = HQ / HKV;
                constexpr int ELEMS = HDIM / 32;

                const uint Q_LEN    = uint(dims[0]);
                const uint S_CUR    = uint(dims[1]);
                const int  S_MAX    = dims[2];
                const uint S_STRIDE = uint(dims[3]);
                const uint N_SPLITS = uint(dims[4]);
                const uint B_RT     = uint(dims[5]);

                uint b    = bq / Q_LEN;
                uint qi   = bq % Q_LEN;
                uint kv_h = hq / uint(GQA);

                const size_t lse_stride = size_t(B_RT) * uint(HQ) * Q_LEN;
                const size_t q_flat     = (size_t(b) * uint(HQ) + hq) * Q_LEN + qi;
                const size_t q_off      = q_flat * uint(HDIM) + lane * uint(ELEMS);

                float qr[ELEMS];
                float orv[ELEMS];
                for (int e = 0; e < ELEMS; ++e) {
                    qr[e]  = float(q[q_off + uint(e)]);
                    orv[e] = 0.0f;
                }
                float m = -INFINITY;
                float l = 0.0f;

                // 1. 精确在线 Softmax 合并 Split-P 共享前缀分块
                for (uint sp = 0; sp < N_SPLITS; ++sp) {
                    const size_t sp_idx = size_t(sp) * lse_stride + q_flat;
                    float lse_sp = lse_p[sp_idx];
                    if (lse_sp == -INFINITY) continue;
                    float m_new = metal::max(m, lse_sp);
                    float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
                    float beta  = metal::exp(lse_sp - m_new);
                    l = l * alpha + beta;
                    const size_t o_off = sp_idx * uint(HDIM) + lane * uint(ELEMS);
                    for (int e = 0; e < ELEMS; ++e) {
                        orv[e] = orv[e] * alpha + beta * o_p[o_off + uint(e)];
                    }
                    m = m_new;
                }

                // 2. 延续在线 Softmax 合并私有后缀 KV
                const float scale = metal::rsqrt(float(HDIM));
                const int  sb    = suf_lens[b];
                const uint s_end = IS_DECODE ? S_CUR : (qi + 1u);
                const size_t kv_head_off = (size_t(b) * uint(HKV) + kv_h) * S_STRIDE * uint(HDIM);

                for (uint j = 0; j < s_end; ++j) {
                    if (IS_DECODE && int(j) >= sb && int(j) < S_MAX) continue;
                    size_t row_off = kv_head_off + size_t(j) * uint(HDIM) + lane * uint(ELEMS);
                    float dot = 0.0f;
                    for (int e = 0; e < ELEMS; ++e) {
                        dot += qr[e] * float(k_s[row_off + uint(e)]);
                    }
                    float score = simd_sum(dot) * scale;
                    float m_new = metal::max(m, score);
                    float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
                    float beta  = metal::exp(score - m_new);
                    l = l * alpha + beta;
                    for (int e = 0; e < ELEMS; ++e) {
                        orv[e] = orv[e] * alpha + beta * float(v_s[row_off + uint(e)]);
                    }
                    m = m_new;
                }

                float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                size_t out_off = (size_t(b) * Q_LEN + qi) * uint(HQ * HDIM) + size_t(hq) * uint(HDIM) + lane * uint(ELEMS);
                for (int e = 0; e < ELEMS; ++e) {
                    out[out_off + uint(e)] = T(orv[e] * inv_l);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // ====================================================================
        // Zero-Inflation Native Packed GGUF & Gemma-3/Qwen2 Metal Microkernels
        // (Strictly obeys AGENT.md §6: no `half` var names, zero WAR races,
        //  100% aligned loads, scalar unrolled accumulators, 100% deterministic)
        // ====================================================================

        // 26. Native GGUF Embedding Lookup (ALL 9 formats: Q8_0..IQ4_XS)
        kernel_gguf_embed_ = mx::fast::metal_kernel(
            "llmoo_gguf_embed",
            {"ids", "buf0", "buf1", "buf2"},
            {"out"},
            R"METAL(
                uint tid_x   = thread_position_in_grid.x;
                uint tok_idx = threadgroup_position_in_grid.y;
                if (tid_x >= uint(K / 8)) return;
                uint row = uint(ids[tok_idx]);
                device half* y = out + size_t(tok_idx) * uint(K);

                if (FMT == 0) {
                    uint n_blk = uint(K / 32);
                    uint blk   = tid_x >> 2;
                    uint sub   = tid_x & 3u;
                    const device char4* qs = (const device char4*)buf0 + size_t(row) * uint(K / 4);
                    const device half*  ds = (const device half*)buf1  + size_t(row) * n_blk;
                    float dv = float(ds[blk]);
                    char4 w0 = qs[blk * 8u + sub * 2u];
                    char4 w1 = qs[blk * 8u + sub * 2u + 1u];
                    uint o = blk * 32u + sub * 8u;
                    y[o+0]=half(float(w0.x)*dv); y[o+1]=half(float(w0.y)*dv);
                    y[o+2]=half(float(w0.z)*dv); y[o+3]=half(float(w0.w)*dv);
                    y[o+4]=half(float(w1.x)*dv); y[o+5]=half(float(w1.y)*dv);
                    y[o+6]=half(float(w1.z)*dv); y[o+7]=half(float(w1.w)*dv);
                } else if (FMT == 1) {
                    uint blk   = tid_x >> 2;
                    uint sub   = tid_x & 3u;
                    const device uint32_t* bp = (const device uint32_t*)buf0 + (size_t(row) * uint(K / 64) + (blk >> 1)) * 11u;
                    uint hp      = blk & 1u;
                    uint32_t q4  = bp[hp * 4u + sub];
                    uint32_t qhb = bp[8u + hp];
                    half2 dd     = as_type<half2>(bp[10u]);
                    float dv     = float(hp == 0u ? dd.x : dd.y);
                    float mv     = -16.0f * dv;
                    uint hb_lo   = qhb >> (sub * 4u);
                    uint hb_hi   = qhb >> (16u + sub * 4u);
                    uint ol = blk * 32u + sub * 4u;
                    uint oh = ol + 16u;
                    y[ol+0]=half(float(((q4>> 0u)&0xFu)|((hb_lo&1u)<<4))*dv+mv);
                    y[ol+1]=half(float(((q4>> 8u)&0xFu)|((hb_lo&2u)<<3))*dv+mv);
                    y[ol+2]=half(float(((q4>>16u)&0xFu)|((hb_lo&4u)<<2))*dv+mv);
                    y[ol+3]=half(float(((q4>>24u)&0xFu)|((hb_lo&8u)<<1))*dv+mv);
                    y[oh+0]=half(float(((q4>> 4u)&0xFu)|((hb_hi&1u)<<4))*dv+mv);
                    y[oh+1]=half(float(((q4>>12u)&0xFu)|((hb_hi&2u)<<3))*dv+mv);
                    y[oh+2]=half(float(((q4>>20u)&0xFu)|((hb_hi&4u)<<2))*dv+mv);
                    y[oh+3]=half(float(((q4>>28u)&0xFu)|((hb_hi&8u)<<1))*dv+mv);
                } else if (FMT == 2) {
                    uint n_blk = uint(K / 32);
                    uint blk   = tid_x >> 2;
                    uint sub   = tid_x & 3u;
                    const device uint32_t* qs = (const device uint32_t*)buf0 + size_t(row) * uint(K / 8);
                    const device uint32_t* qh = (const device uint32_t*)buf1 + size_t(row) * n_blk;
                    uint32_t q4  = qs[blk * 4u + sub];
                    uint32_t qhb = qh[blk];
                    uint hb_lo   = qhb >> (sub * 4u);
                    uint hb_hi   = qhb >> (16u + sub * 4u);
                    half2 dm = ((const device half2*)buf2)[size_t(row) * n_blk + blk];
                    float dv = float(dm.x), mv = float(dm.y);
                    uint ol = blk * 32u + sub * 4u;
                    uint oh = ol + 16u;
                    y[ol+0]=half(float(((q4>> 0u)&0xFu)|((hb_lo&1u)<<4))*dv+mv);
                    y[ol+1]=half(float(((q4>> 8u)&0xFu)|((hb_lo&2u)<<3))*dv+mv);
                    y[ol+2]=half(float(((q4>>16u)&0xFu)|((hb_lo&4u)<<2))*dv+mv);
                    y[ol+3]=half(float(((q4>>24u)&0xFu)|((hb_lo&8u)<<1))*dv+mv);
                    y[oh+0]=half(float(((q4>> 4u)&0xFu)|((hb_hi&1u)<<4))*dv+mv);
                    y[oh+1]=half(float(((q4>>12u)&0xFu)|((hb_hi&2u)<<3))*dv+mv);
                    y[oh+2]=half(float(((q4>>20u)&0xFu)|((hb_hi&4u)<<2))*dv+mv);
                    y[oh+3]=half(float(((q4>>28u)&0xFu)|((hb_hi&8u)<<1))*dv+mv);
                } else if (FMT == 3 || FMT == 4) {
                    uint n_blk = uint(K / 32);
                    uint blk   = tid_x >> 2;
                    uint sub   = tid_x & 3u;
                    const device uint32_t* qs = (const device uint32_t*)buf0 + size_t(row) * uint(K / 8);
                    uint32_t q4 = qs[blk * 4u + sub];
                    float dv, mv;
                    if (FMT == 3) {
                        dv = float(((const device half*)buf1)[size_t(row) * n_blk + blk]);
                        mv = -8.0f * dv;
                    } else {
                        half2 dm = ((const device half2*)buf1)[size_t(row) * n_blk + blk];
                        dv = float(dm.x); mv = float(dm.y);
                    }
                    uint ol = blk * 32u + sub * 4u;
                    uint oh = ol + 16u;
                    y[ol+0]=half(float((q4>> 0u)&0xFu)*dv+mv); y[ol+1]=half(float((q4>> 8u)&0xFu)*dv+mv);
                    y[ol+2]=half(float((q4>>16u)&0xFu)*dv+mv); y[ol+3]=half(float((q4>>24u)&0xFu)*dv+mv);
                    y[oh+0]=half(float((q4>> 4u)&0xFu)*dv+mv); y[oh+1]=half(float((q4>>12u)&0xFu)*dv+mv);
                    y[oh+2]=half(float((q4>>20u)&0xFu)*dv+mv); y[oh+3]=half(float((q4>>28u)&0xFu)*dv+mv);
                } else if (FMT == 5) {
                    uint n_sb = uint(K / 256);
                    uint sbi  = tid_x >> 5;
                    uint lane = tid_x & 31u;
                    uint g    = lane >> 3;
                    uint sub  = lane & 7u;
                    const device uint32_t* sb = (const device uint32_t*)buf0 + (size_t(row) * n_sb + sbi) * 36u;
                    half2 dm = as_type<half2>(sb[0]);
                    uint sc0, m0, sc1, m1;
                    gguf_k4_scale_min(2u * g,      sb[1], sb[2], sb[3], sc0, m0);
                    gguf_k4_scale_min(2u * g + 1u, sb[1], sb[2], sb[3], sc1, m1);
                    float d0 = float(dm.x) * float(sc0), mn0 = float(dm.y) * float(m0);
                    float d1 = float(dm.x) * float(sc1), mn1 = float(dm.y) * float(m1);
                    uint32_t q4 = sb[4u + lane];
                    uint ol = sbi * 256u + (2u * g) * 32u + sub * 4u;
                    uint oh = ol + 32u;
                    y[ol+0]=half(d0*float((q4>> 0u)&0xFu)-mn0); y[ol+1]=half(d0*float((q4>> 8u)&0xFu)-mn0);
                    y[ol+2]=half(d0*float((q4>>16u)&0xFu)-mn0); y[ol+3]=half(d0*float((q4>>24u)&0xFu)-mn0);
                    y[oh+0]=half(d1*float((q4>> 4u)&0xFu)-mn1); y[oh+1]=half(d1*float((q4>>12u)&0xFu)-mn1);
                    y[oh+2]=half(d1*float((q4>>20u)&0xFu)-mn1); y[oh+3]=half(d1*float((q4>>28u)&0xFu)-mn1);
                } else if (FMT == 6) {
                    uint n_sb = uint(K / 256);
                    uint sbi  = tid_x >> 5;
                    uint lane = tid_x & 31u;
                    uint g    = lane >> 3;
                    uint sub  = lane & 7u;
                    const device uint32_t* sb = (const device uint32_t*)buf0 + (size_t(row) * n_sb + sbi) * 44u;
                    half2 dm = as_type<half2>(sb[0]);
                    uint sc0, m0, sc1, m1;
                    gguf_k4_scale_min(2u * g,      sb[1], sb[2], sb[3], sc0, m0);
                    gguf_k4_scale_min(2u * g + 1u, sb[1], sb[2], sb[3], sc1, m1);
                    float d0 = float(dm.x) * float(sc0), mn0 = float(dm.y) * float(m0);
                    float d1 = float(dm.x) * float(sc1), mn1 = float(dm.y) * float(m1);
                    uint32_t qh4 = sb[4u + sub];
                    uint32_t q4  = sb[12u + lane];
                    uint sh0 = 2u * g, sh1 = sh0 + 1u;
                    uint ol = sbi * 256u + (2u * g) * 32u + sub * 4u;
                    uint oh = ol + 32u;
                    y[ol+0]=half(d0*float(((q4>> 0u)&0xFu)|(((qh4>>( 0u+sh0))&1u)<<4))-mn0);
                    y[ol+1]=half(d0*float(((q4>> 8u)&0xFu)|(((qh4>>( 8u+sh0))&1u)<<4))-mn0);
                    y[ol+2]=half(d0*float(((q4>>16u)&0xFu)|(((qh4>>(16u+sh0))&1u)<<4))-mn0);
                    y[ol+3]=half(d0*float(((q4>>24u)&0xFu)|(((qh4>>(24u+sh0))&1u)<<4))-mn0);
                    y[oh+0]=half(d1*float(((q4>> 4u)&0xFu)|(((qh4>>( 0u+sh1))&1u)<<4))-mn1);
                    y[oh+1]=half(d1*float(((q4>>12u)&0xFu)|(((qh4>>( 8u+sh1))&1u)<<4))-mn1);
                    y[oh+2]=half(d1*float(((q4>>20u)&0xFu)|(((qh4>>(16u+sh1))&1u)<<4))-mn1);
                    y[oh+3]=half(d1*float(((q4>>28u)&0xFu)|(((qh4>>(24u+sh1))&1u)<<4))-mn1);
                } else if (FMT == 7) {
                    uint n_sb  = uint(K / 256);
                    uint sbi   = tid_x >> 5;
                    uint lane  = tid_x & 31u;
                    uint blk   = lane >> 4;
                    uint qpair = (lane >> 3) & 1u;
                    uint sub   = lane & 7u;
                    uint is    = sub >> 2;
                    uint qh_sh = qpair * 2u;
                    const device uint32_t* sb = (const device uint32_t*)buf0 + (size_t(row) * n_sb + sbi) * 52u;
                    float dv = float(((const device half*)buf1)[size_t(row) * n_sb + sbi]);
                    uint32_t ql4 = sb[lane];
                    uint32_t qh4 = sb[32u + blk * 8u + sub];
                    const device int8_t* sc_ptr = (const device int8_t*)(sb + 48u);
                    float d_lo = dv * float(sc_ptr[blk * 8u + qpair * 2u + is]);
                    float d_hi = dv * float(sc_ptr[blk * 8u + qpair * 2u + 4u + is]);
                    uint32_t qh_lo_b = qh4 >> qh_sh;
                    uint32_t qh_hi_b = qh4 >> (qh_sh + 4u);
                    uint ol = sbi * 256u + blk * 128u + qpair * 32u + sub * 4u;
                    uint oh = ol + 64u;
                    y[ol+0]=half(d_lo*(float(((ql4>> 0u)&0xFu)|(((qh_lo_b>> 0u)&3u)<<4))-32.0f));
                    y[ol+1]=half(d_lo*(float(((ql4>> 8u)&0xFu)|(((qh_lo_b>> 8u)&3u)<<4))-32.0f));
                    y[ol+2]=half(d_lo*(float(((ql4>>16u)&0xFu)|(((qh_lo_b>>16u)&3u)<<4))-32.0f));
                    y[ol+3]=half(d_lo*(float(((ql4>>24u)&0xFu)|(((qh_lo_b>>24u)&3u)<<4))-32.0f));
                    y[oh+0]=half(d_hi*(float(((ql4>> 4u)&0xFu)|(((qh_hi_b>> 0u)&3u)<<4))-32.0f));
                    y[oh+1]=half(d_hi*(float(((ql4>>12u)&0xFu)|(((qh_hi_b>> 8u)&3u)<<4))-32.0f));
                    y[oh+2]=half(d_hi*(float(((ql4>>20u)&0xFu)|(((qh_hi_b>>16u)&3u)<<4))-32.0f));
                    y[oh+3]=half(d_hi*(float(((ql4>>28u)&0xFu)|(((qh_hi_b>>24u)&3u)<<4))-32.0f));
                } else if (FMT == 8) {
                    uint n_sb = uint(K / 256);
                    uint sbi  = tid_x >> 5;
                    uint lane = tid_x & 31u;
                    uint ib   = lane >> 2;
                    uint sub  = lane & 3u;
                    const device uint32_t* sb = (const device uint32_t*)buf0 + (size_t(row) * n_sb + sbi) * 34u;
                    uint32_t hdr0 = sb[0], sl = sb[1];
                    float d_val = float(as_type<half>(ushort(hdr0 & 0xFFFFu)));
                    uint sh = hdr0 >> 16;
                    uint ls = ((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
                    float dl = d_val * float(int(ls) - 32);
                    uint32_t q4 = sb[2u + lane];
                    uint ol = sbi * 256u + ib * 32u + sub * 4u;
                    uint oh = ol + 16u;
                    y[ol+0]=half(dl*float(kvalues_iq4nl[(q4>> 0u)&0xFu]));
                    y[ol+1]=half(dl*float(kvalues_iq4nl[(q4>> 8u)&0xFu]));
                    y[ol+2]=half(dl*float(kvalues_iq4nl[(q4>>16u)&0xFu]));
                    y[ol+3]=half(dl*float(kvalues_iq4nl[(q4>>24u)&0xFu]));
                    y[oh+0]=half(dl*float(kvalues_iq4nl[(q4>> 4u)&0xFu]));
                    y[oh+1]=half(dl*float(kvalues_iq4nl[(q4>>12u)&0xFu]));
                    y[oh+2]=half(dl*float(kvalues_iq4nl[(q4>>20u)&0xFu]));
                    y[oh+3]=half(dl*float(kvalues_iq4nl[(q4>>28u)&0xFu]));
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 27. Native GGUF GPU Dequant-to-F16 (Prefill L > 1 -> NAX/AMX matmul + export_weights_f32)
        kernel_gguf_dequant_f16_ = mx::fast::metal_kernel(
            "llmoo_gguf_dequant_f16",
            {"buf0", "buf1", "buf2"},
            {"out"},
            R"METAL(
                uint tid_x = thread_position_in_grid.x;
                uint r_rel = threadgroup_position_in_grid.y;
                if (tid_x >= uint(K / 8)) return;
                uint row = uint(ROW_OFF) + r_rel;
                device half* y = out + size_t(r_rel) * uint(K);

                if (FMT == 0) {
                    uint n_blk = uint(K / 32);
                    uint blk   = tid_x >> 2;
                    uint sub   = tid_x & 3u;
                    const device char4* qs = (const device char4*)buf0 + size_t(row) * uint(K / 4);
                    const device half*  ds = (const device half*)buf1  + size_t(row) * n_blk;
                    float dv = float(ds[blk]);
                    char4 w0 = qs[blk * 8u + sub * 2u];
                    char4 w1 = qs[blk * 8u + sub * 2u + 1u];
                    uint o = blk * 32u + sub * 8u;
                    y[o+0]=half(float(w0.x)*dv); y[o+1]=half(float(w0.y)*dv);
                    y[o+2]=half(float(w0.z)*dv); y[o+3]=half(float(w0.w)*dv);
                    y[o+4]=half(float(w1.x)*dv); y[o+5]=half(float(w1.y)*dv);
                    y[o+6]=half(float(w1.z)*dv); y[o+7]=half(float(w1.w)*dv);
                } else if (FMT == 1) {
                    uint blk   = tid_x >> 2;
                    uint sub   = tid_x & 3u;
                    const device uint32_t* bp = (const device uint32_t*)buf0 + (size_t(row) * uint(K / 64) + (blk >> 1)) * 11u;
                    uint hp      = blk & 1u;
                    uint32_t q4  = bp[hp * 4u + sub];
                    uint32_t qhb = bp[8u + hp];
                    half2 dd     = as_type<half2>(bp[10u]);
                    float dv     = float(hp == 0u ? dd.x : dd.y);
                    float mv     = -16.0f * dv;
                    uint hb_lo   = qhb >> (sub * 4u);
                    uint hb_hi   = qhb >> (16u + sub * 4u);
                    uint ol = blk * 32u + sub * 4u;
                    uint oh = ol + 16u;
                    y[ol+0]=half(float(((q4>> 0u)&0xFu)|((hb_lo&1u)<<4))*dv+mv);
                    y[ol+1]=half(float(((q4>> 8u)&0xFu)|((hb_lo&2u)<<3))*dv+mv);
                    y[ol+2]=half(float(((q4>>16u)&0xFu)|((hb_lo&4u)<<2))*dv+mv);
                    y[ol+3]=half(float(((q4>>24u)&0xFu)|((hb_lo&8u)<<1))*dv+mv);
                    y[oh+0]=half(float(((q4>> 4u)&0xFu)|((hb_hi&1u)<<4))*dv+mv);
                    y[oh+1]=half(float(((q4>>12u)&0xFu)|((hb_hi&2u)<<3))*dv+mv);
                    y[oh+2]=half(float(((q4>>20u)&0xFu)|((hb_hi&4u)<<2))*dv+mv);
                    y[oh+3]=half(float(((q4>>28u)&0xFu)|((hb_hi&8u)<<1))*dv+mv);
                } else if (FMT == 2) {
                    uint n_blk = uint(K / 32);
                    uint blk   = tid_x >> 2;
                    uint sub   = tid_x & 3u;
                    const device uint32_t* qs = (const device uint32_t*)buf0 + size_t(row) * uint(K / 8);
                    const device uint32_t* qh = (const device uint32_t*)buf1 + size_t(row) * n_blk;
                    uint32_t q4  = qs[blk * 4u + sub];
                    uint32_t qhb = qh[blk];
                    uint hb_lo   = qhb >> (sub * 4u);
                    uint hb_hi   = qhb >> (16u + sub * 4u);
                    half2 dm = ((const device half2*)buf2)[size_t(row) * n_blk + blk];
                    float dv = float(dm.x), mv = float(dm.y);
                    uint ol = blk * 32u + sub * 4u;
                    uint oh = ol + 16u;
                    y[ol+0]=half(float(((q4>> 0u)&0xFu)|((hb_lo&1u)<<4))*dv+mv);
                    y[ol+1]=half(float(((q4>> 8u)&0xFu)|((hb_lo&2u)<<3))*dv+mv);
                    y[ol+2]=half(float(((q4>>16u)&0xFu)|((hb_lo&4u)<<2))*dv+mv);
                    y[ol+3]=half(float(((q4>>24u)&0xFu)|((hb_lo&8u)<<1))*dv+mv);
                    y[oh+0]=half(float(((q4>> 4u)&0xFu)|((hb_hi&1u)<<4))*dv+mv);
                    y[oh+1]=half(float(((q4>>12u)&0xFu)|((hb_hi&2u)<<3))*dv+mv);
                    y[oh+2]=half(float(((q4>>20u)&0xFu)|((hb_hi&4u)<<2))*dv+mv);
                    y[oh+3]=half(float(((q4>>28u)&0xFu)|((hb_hi&8u)<<1))*dv+mv);
                } else if (FMT == 3 || FMT == 4) {
                    uint n_blk = uint(K / 32);
                    uint blk   = tid_x >> 2;
                    uint sub   = tid_x & 3u;
                    const device uint32_t* qs = (const device uint32_t*)buf0 + size_t(row) * uint(K / 8);
                    uint32_t q4 = qs[blk * 4u + sub];
                    float dv, mv;
                    if (FMT == 3) {
                        dv = float(((const device half*)buf1)[size_t(row) * n_blk + blk]);
                        mv = -8.0f * dv;
                    } else {
                        half2 dm = ((const device half2*)buf1)[size_t(row) * n_blk + blk];
                        dv = float(dm.x); mv = float(dm.y);
                    }
                    uint ol = blk * 32u + sub * 4u;
                    uint oh = ol + 16u;
                    y[ol+0]=half(float((q4>> 0u)&0xFu)*dv+mv); y[ol+1]=half(float((q4>> 8u)&0xFu)*dv+mv);
                    y[ol+2]=half(float((q4>>16u)&0xFu)*dv+mv); y[ol+3]=half(float((q4>>24u)&0xFu)*dv+mv);
                    y[oh+0]=half(float((q4>> 4u)&0xFu)*dv+mv); y[oh+1]=half(float((q4>>12u)&0xFu)*dv+mv);
                    y[oh+2]=half(float((q4>>20u)&0xFu)*dv+mv); y[oh+3]=half(float((q4>>28u)&0xFu)*dv+mv);
                } else if (FMT == 5) {
                    uint n_sb = uint(K / 256);
                    uint sbi  = tid_x >> 5;
                    uint lane = tid_x & 31u;
                    uint g    = lane >> 3;
                    uint sub  = lane & 7u;
                    const device uint32_t* sb = (const device uint32_t*)buf0 + (size_t(row) * n_sb + sbi) * 36u;
                    half2 dm = as_type<half2>(sb[0]);
                    uint sc0, m0, sc1, m1;
                    gguf_k4_scale_min(2u * g,      sb[1], sb[2], sb[3], sc0, m0);
                    gguf_k4_scale_min(2u * g + 1u, sb[1], sb[2], sb[3], sc1, m1);
                    float d0 = float(dm.x) * float(sc0), mn0 = float(dm.y) * float(m0);
                    float d1 = float(dm.x) * float(sc1), mn1 = float(dm.y) * float(m1);
                    uint32_t q4 = sb[4u + lane];
                    uint ol = sbi * 256u + (2u * g) * 32u + sub * 4u;
                    uint oh = ol + 32u;
                    y[ol+0]=half(d0*float((q4>> 0u)&0xFu)-mn0); y[ol+1]=half(d0*float((q4>> 8u)&0xFu)-mn0);
                    y[ol+2]=half(d0*float((q4>>16u)&0xFu)-mn0); y[ol+3]=half(d0*float((q4>>24u)&0xFu)-mn0);
                    y[oh+0]=half(d1*float((q4>> 4u)&0xFu)-mn1); y[oh+1]=half(d1*float((q4>>12u)&0xFu)-mn1);
                    y[oh+2]=half(d1*float((q4>>20u)&0xFu)-mn1); y[oh+3]=half(d1*float((q4>>28u)&0xFu)-mn1);
                } else if (FMT == 6) {
                    uint n_sb = uint(K / 256);
                    uint sbi  = tid_x >> 5;
                    uint lane = tid_x & 31u;
                    uint g    = lane >> 3;
                    uint sub  = lane & 7u;
                    const device uint32_t* sb = (const device uint32_t*)buf0 + (size_t(row) * n_sb + sbi) * 44u;
                    half2 dm = as_type<half2>(sb[0]);
                    uint sc0, m0, sc1, m1;
                    gguf_k4_scale_min(2u * g,      sb[1], sb[2], sb[3], sc0, m0);
                    gguf_k4_scale_min(2u * g + 1u, sb[1], sb[2], sb[3], sc1, m1);
                    float d0 = float(dm.x) * float(sc0), mn0 = float(dm.y) * float(m0);
                    float d1 = float(dm.x) * float(sc1), mn1 = float(dm.y) * float(m1);
                    uint32_t qh4 = sb[4u + sub];
                    uint32_t q4  = sb[12u + lane];
                    uint sh0 = 2u * g, sh1 = sh0 + 1u;
                    uint ol = sbi * 256u + (2u * g) * 32u + sub * 4u;
                    uint oh = ol + 32u;
                    y[ol+0]=half(d0*float(((q4>> 0u)&0xFu)|(((qh4>>( 0u+sh0))&1u)<<4))-mn0);
                    y[ol+1]=half(d0*float(((q4>> 8u)&0xFu)|(((qh4>>( 8u+sh0))&1u)<<4))-mn0);
                    y[ol+2]=half(d0*float(((q4>>16u)&0xFu)|(((qh4>>(16u+sh0))&1u)<<4))-mn0);
                    y[ol+3]=half(d0*float(((q4>>24u)&0xFu)|(((qh4>>(24u+sh0))&1u)<<4))-mn0);
                    y[oh+0]=half(d1*float(((q4>> 4u)&0xFu)|(((qh4>>( 0u+sh1))&1u)<<4))-mn1);
                    y[oh+1]=half(d1*float(((q4>>12u)&0xFu)|(((qh4>>( 8u+sh1))&1u)<<4))-mn1);
                    y[oh+2]=half(d1*float(((q4>>20u)&0xFu)|(((qh4>>(16u+sh1))&1u)<<4))-mn1);
                    y[oh+3]=half(d1*float(((q4>>28u)&0xFu)|(((qh4>>(24u+sh1))&1u)<<4))-mn1);
                } else if (FMT == 7) {
                    uint n_sb  = uint(K / 256);
                    uint sbi   = tid_x >> 5;
                    uint lane  = tid_x & 31u;
                    uint blk   = lane >> 4;
                    uint qpair = (lane >> 3) & 1u;
                    uint sub   = lane & 7u;
                    uint is    = sub >> 2;
                    uint qh_sh = qpair * 2u;
                    const device uint32_t* sb = (const device uint32_t*)buf0 + (size_t(row) * n_sb + sbi) * 52u;
                    float dv = float(((const device half*)buf1)[size_t(row) * n_sb + sbi]);
                    uint32_t ql4 = sb[lane];
                    uint32_t qh4 = sb[32u + blk * 8u + sub];
                    const device int8_t* sc_ptr = (const device int8_t*)(sb + 48u);
                    float d_lo = dv * float(sc_ptr[blk * 8u + qpair * 2u + is]);
                    float d_hi = dv * float(sc_ptr[blk * 8u + qpair * 2u + 4u + is]);
                    uint32_t qh_lo_b = qh4 >> qh_sh;
                    uint32_t qh_hi_b = qh4 >> (qh_sh + 4u);
                    uint ol = sbi * 256u + blk * 128u + qpair * 32u + sub * 4u;
                    uint oh = ol + 64u;
                    y[ol+0]=half(d_lo*(float(((ql4>> 0u)&0xFu)|(((qh_lo_b>> 0u)&3u)<<4))-32.0f));
                    y[ol+1]=half(d_lo*(float(((ql4>> 8u)&0xFu)|(((qh_lo_b>> 8u)&3u)<<4))-32.0f));
                    y[ol+2]=half(d_lo*(float(((ql4>>16u)&0xFu)|(((qh_lo_b>>16u)&3u)<<4))-32.0f));
                    y[ol+3]=half(d_lo*(float(((ql4>>24u)&0xFu)|(((qh_lo_b>>24u)&3u)<<4))-32.0f));
                    y[oh+0]=half(d_hi*(float(((ql4>> 4u)&0xFu)|(((qh_hi_b>> 0u)&3u)<<4))-32.0f));
                    y[oh+1]=half(d_hi*(float(((ql4>>12u)&0xFu)|(((qh_hi_b>> 8u)&3u)<<4))-32.0f));
                    y[oh+2]=half(d_hi*(float(((ql4>>20u)&0xFu)|(((qh_hi_b>>16u)&3u)<<4))-32.0f));
                    y[oh+3]=half(d_hi*(float(((ql4>>28u)&0xFu)|(((qh_hi_b>>24u)&3u)<<4))-32.0f));
                } else if (FMT == 8) {
                    uint n_sb = uint(K / 256);
                    uint sbi  = tid_x >> 5;
                    uint lane = tid_x & 31u;
                    uint ib   = lane >> 2;
                    uint sub  = lane & 3u;
                    const device uint32_t* sb = (const device uint32_t*)buf0 + (size_t(row) * n_sb + sbi) * 34u;
                    uint32_t hdr0 = sb[0], sl = sb[1];
                    float d_val = float(as_type<half>(ushort(hdr0 & 0xFFFFu)));
                    uint sh = hdr0 >> 16;
                    uint ls = ((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
                    float dl = d_val * float(int(ls) - 32);
                    uint32_t q4 = sb[2u + lane];
                    uint ol = sbi * 256u + ib * 32u + sub * 4u;
                    uint oh = ol + 16u;
                    y[ol+0]=half(dl*float(kvalues_iq4nl[(q4>> 0u)&0xFu]));
                    y[ol+1]=half(dl*float(kvalues_iq4nl[(q4>> 8u)&0xFu]));
                    y[ol+2]=half(dl*float(kvalues_iq4nl[(q4>>16u)&0xFu]));
                    y[ol+3]=half(dl*float(kvalues_iq4nl[(q4>>24u)&0xFu]));
                    y[oh+0]=half(dl*float(kvalues_iq4nl[(q4>> 4u)&0xFu]));
                    y[oh+1]=half(dl*float(kvalues_iq4nl[(q4>>12u)&0xFu]));
                    y[oh+2]=half(dl*float(kvalues_iq4nl[(q4>>20u)&0xFu]));
                    y[oh+3]=half(dl*float(kvalues_iq4nl[(q4>>28u)&0xFu]));
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 28. Cooperative Multi-Row SIMD-Group GEMV for 32-elem GGUF formats (Q8_0, Q5_0, Q5_1, Q4_0, Q4_1)
        kernel_gguf_gemv_32_ = mx::fast::metal_kernel(
            "llmoo_gguf_gemv_32",
            {"x", "buf0", "buf1", "buf2", "bias"},
            {"y"},
            R"METAL(
                uint sg       = simdgroup_index_in_threadgroup;
                uint lane     = thread_index_in_simdgroup;
                uint out_row  = (threadgroup_position_in_grid.y * uint(N_SG) + sg) * uint(NR0);
                if (out_row >= uint(N)) return;

                uint r0 = out_row;
                uint r1 = metal::min(out_row + 1u, uint(N - 1));
                uint r2 = metal::min(out_row + 2u, uint(N - 1));
                uint r3 = metal::min(out_row + 3u, uint(N - 1));

                constexpr uint N_BLK       = uint(K / 32);
                constexpr uint ALIGNED_BLK = (N_BLK / 8u) * 8u;
                uint blk_in = lane >> 2;
                uint sub    = lane & 3u;

                const device half4* xv4 = (const device half4*)x;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                if (FMT == 0) {
                    const device char4* q0 = (const device char4*)buf0 + size_t(r0) * uint(K / 4);
                    const device char4* q1 = (const device char4*)buf0 + size_t(r1) * uint(K / 4);
                    const device char4* q2 = (const device char4*)buf0 + size_t(r2) * uint(K / 4);
                    const device char4* q3 = (const device char4*)buf0 + size_t(r3) * uint(K / 4);
                    const device half*  d0 = (const device half*)buf1  + size_t(r0) * N_BLK;
                    const device half*  d1 = (const device half*)buf1  + size_t(r1) * N_BLK;
                    const device half*  d2 = (const device half*)buf1  + size_t(r2) * N_BLK;
                    const device half*  d3 = (const device half*)buf1  + size_t(r3) * N_BLK;
                    for (uint b0 = 0u; b0 < ALIGNED_BLK; b0 += 8u) {
                        uint blk = b0 + blk_in;
                        uint xi  = blk * 8u + sub * 2u;
                        float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                        a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                        a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                        if (NR0 == 4) {
                            a2 += gguf_dot_q8_0(q2, d2, x0, x1, blk, sub);
                            a3 += gguf_dot_q8_0(q3, d3, x0, x1, blk, sub);
                        }
                    }
                    if (ALIGNED_BLK + blk_in < N_BLK) {
                        uint blk = ALIGNED_BLK + blk_in;
                        uint xi  = blk * 8u + sub * 2u;
                        float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                        a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                        a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                        if (NR0 == 4) {
                            a2 += gguf_dot_q8_0(q2, d2, x0, x1, blk, sub);
                            a3 += gguf_dot_q8_0(q3, d3, x0, x1, blk, sub);
                        }
                    }
                } else {
                    const device uint32_t* p0 = (const device uint32_t*)buf0 + size_t(r0) * uint(K / 64) * 11u;
                    const device uint32_t* p1 = (const device uint32_t*)buf0 + size_t(r1) * uint(K / 64) * 11u;
                    const device uint32_t* p2 = (const device uint32_t*)buf0 + size_t(r2) * uint(K / 64) * 11u;
                    const device uint32_t* p3 = (const device uint32_t*)buf0 + size_t(r3) * uint(K / 64) * 11u;
                    const device uint32_t* q0 = (const device uint32_t*)buf0 + size_t(r0) * uint(K / 8);
                    const device uint32_t* q1 = (const device uint32_t*)buf0 + size_t(r1) * uint(K / 8);
                    const device uint32_t* q2 = (const device uint32_t*)buf0 + size_t(r2) * uint(K / 8);
                    const device uint32_t* q3 = (const device uint32_t*)buf0 + size_t(r3) * uint(K / 8);
                    const device uint32_t* h0 = (const device uint32_t*)buf1 + size_t(r0) * N_BLK;
                    const device uint32_t* h1 = (const device uint32_t*)buf1 + size_t(r1) * N_BLK;
                    const device uint32_t* h2 = (const device uint32_t*)buf1 + size_t(r2) * N_BLK;
                    const device uint32_t* h3 = (const device uint32_t*)buf1 + size_t(r3) * N_BLK;
                    const device half*  d1_0  = (const device half*)buf1  + size_t(r0) * N_BLK;
                    const device half*  d1_1  = (const device half*)buf1  + size_t(r1) * N_BLK;
                    const device half*  d1_2  = (const device half*)buf1  + size_t(r2) * N_BLK;
                    const device half*  d1_3  = (const device half*)buf1  + size_t(r3) * N_BLK;
                    const device half2* m1_0  = (const device half2*)buf1 + size_t(r0) * N_BLK;
                    const device half2* m1_1  = (const device half2*)buf1 + size_t(r1) * N_BLK;
                    const device half2* m1_2  = (const device half2*)buf1 + size_t(r2) * N_BLK;
                    const device half2* m1_3  = (const device half2*)buf1 + size_t(r3) * N_BLK;
                    const device half2* m2_0  = (const device half2*)buf2 + size_t(r0) * N_BLK;
                    const device half2* m2_1  = (const device half2*)buf2 + size_t(r1) * N_BLK;
                    const device half2* m2_2  = (const device half2*)buf2 + size_t(r2) * N_BLK;
                    const device half2* m2_3  = (const device half2*)buf2 + size_t(r3) * N_BLK;

                    for (uint b0 = 0u; b0 < ALIGNED_BLK; b0 += 8u) {
                        uint blk = b0 + blk_in;
                        float4 xl = float4(xv4[blk * 8u + sub]);
                        float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                        float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                        if (FMT == 1) {
                            a0 += gguf_dot_q5_0(p0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q5_0(p1, xl, xh, xs, blk, sub);
                            if (NR0 == 4) {
                                a2 += gguf_dot_q5_0(p2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q5_0(p3, xl, xh, xs, blk, sub);
                            }
                        } else if (FMT == 2) {
                            a0 += gguf_dot_q5_1(q0, h0, m2_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q5_1(q1, h1, m2_1, xl, xh, xs, blk, sub);
                            if (NR0 == 4) {
                                a2 += gguf_dot_q5_1(q2, h2, m2_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q5_1(q3, h3, m2_3, xl, xh, xs, blk, sub);
                            }
                        } else if (FMT == 3) {
                            a0 += gguf_dot_q4_0(q0, d1_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q4_0(q1, d1_1, xl, xh, xs, blk, sub);
                            if (NR0 == 4) {
                                a2 += gguf_dot_q4_0(q2, d1_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q4_0(q3, d1_3, xl, xh, xs, blk, sub);
                            }
                        } else if (FMT == 4) {
                            a0 += gguf_dot_q4_1(q0, m1_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q4_1(q1, m1_1, xl, xh, xs, blk, sub);
                            if (NR0 == 4) {
                                a2 += gguf_dot_q4_1(q2, m1_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q4_1(q3, m1_3, xl, xh, xs, blk, sub);
                            }
                        }
                    }
                    if (ALIGNED_BLK + blk_in < N_BLK) {
                        uint blk = ALIGNED_BLK + blk_in;
                        float4 xl = float4(xv4[blk * 8u + sub]);
                        float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                        float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                        if (FMT == 1) {
                            a0 += gguf_dot_q5_0(p0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q5_0(p1, xl, xh, xs, blk, sub);
                            if (NR0 == 4) {
                                a2 += gguf_dot_q5_0(p2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q5_0(p3, xl, xh, xs, blk, sub);
                            }
                        } else if (FMT == 2) {
                            a0 += gguf_dot_q5_1(q0, h0, m2_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q5_1(q1, h1, m2_1, xl, xh, xs, blk, sub);
                            if (NR0 == 4) {
                                a2 += gguf_dot_q5_1(q2, h2, m2_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q5_1(q3, h3, m2_3, xl, xh, xs, blk, sub);
                            }
                        } else if (FMT == 3) {
                            a0 += gguf_dot_q4_0(q0, d1_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q4_0(q1, d1_1, xl, xh, xs, blk, sub);
                            if (NR0 == 4) {
                                a2 += gguf_dot_q4_0(q2, d1_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q4_0(q3, d1_3, xl, xh, xs, blk, sub);
                            }
                        } else if (FMT == 4) {
                            a0 += gguf_dot_q4_1(q0, m1_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q4_1(q1, m1_1, xl, xh, xs, blk, sub);
                            if (NR0 == 4) {
                                a2 += gguf_dot_q4_1(q2, m1_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q4_1(q3, m1_3, xl, xh, xs, blk, sub);
                            }
                        }
                    }
                }

                float t0 = simd_sum(a0);
                float t1 = simd_sum(a1);
                float t2 = (NR0 == 4) ? simd_sum(a2) : 0.0f;
                float t3 = (NR0 == 4) ? simd_sum(a3) : 0.0f;
                if (lane == 0u) {
                    y[r0] = half(HAS_BIAS ? (t0 + float(bias[r0])) : t0);
                    if (out_row + 1u < uint(N)) y[out_row + 1u] = half(HAS_BIAS ? (t1 + float(bias[out_row + 1u])) : t1);
                    if (NR0 == 4) {
                        if (out_row + 2u < uint(N)) y[out_row + 2u] = half(HAS_BIAS ? (t2 + float(bias[out_row + 2u])) : t2);
                        if (out_row + 3u < uint(N)) y[out_row + 3u] = half(HAS_BIAS ? (t3 + float(bias[out_row + 3u])) : t3);
                    }
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 29. Cooperative Multi-Row SIMD-Group GEMV for 256-elem GGUF super-block formats (Q4_K, Q5_K, Q6_K, IQ4_XS)
        kernel_gguf_gemv_256_ = mx::fast::metal_kernel(
            "llmoo_gguf_gemv_256",
            {"x", "buf0", "buf1", "bias"},
            {"y"},
            R"METAL(
                uint sg      = simdgroup_index_in_threadgroup;
                uint lane    = thread_index_in_simdgroup;
                uint out_row = (threadgroup_position_in_grid.y * uint(N_SG) + sg) * uint(NR0);
                if (out_row >= uint(N)) return;

                uint r0 = out_row;
                uint r1 = metal::min(out_row + 1u, uint(N - 1));
                uint r2 = metal::min(out_row + 2u, uint(N - 1));
                uint r3 = metal::min(out_row + 3u, uint(N - 1));

                constexpr uint N_SB = uint(K / 256);
                constexpr uint SB_U32 = (FMT == 5) ? 36u : ((FMT == 6) ? 44u : ((FMT == 7) ? 52u : 34u));

                uint x_lo_v4, x_hi_v4;
                if (FMT == 5 || FMT == 6) {
                    uint g = lane >> 3, sub = lane & 7u;
                    x_lo_v4 = (2u * g) * 8u + sub;
                    x_hi_v4 = x_lo_v4 + 8u;
                } else if (FMT == 7) {
                    uint blk = lane >> 4, qpair = (lane >> 3) & 1u, sub = lane & 7u;
                    x_lo_v4 = blk * 32u + qpair * 8u + sub;
                    x_hi_v4 = x_lo_v4 + 16u;
                } else {
                    uint ib = lane >> 2, sub = lane & 3u;
                    x_lo_v4 = ib * 8u + sub;
                    x_hi_v4 = x_lo_v4 + 4u;
                }

                const device half4*    xv4 = (const device half4*)x;
                const device uint32_t* w0  = (const device uint32_t*)buf0 + size_t(r0) * N_SB * SB_U32;
                const device uint32_t* w1  = (const device uint32_t*)buf0 + size_t(r1) * N_SB * SB_U32;
                const device uint32_t* w2  = (const device uint32_t*)buf0 + size_t(r2) * N_SB * SB_U32;
                const device uint32_t* w3  = (const device uint32_t*)buf0 + size_t(r3) * N_SB * SB_U32;
                const device half*     d0  = (const device half*)buf1 + size_t(r0) * N_SB;
                const device half*     d1  = (const device half*)buf1 + size_t(r1) * N_SB;
                const device half*     d2  = (const device half*)buf1 + size_t(r2) * N_SB;
                const device half*     d3  = (const device half*)buf1 + size_t(r3) * N_SB;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint sbi = 0u; sbi < N_SB; ++sbi) {
                    float4 xl = float4(xv4[sbi * 64u + x_lo_v4]);
                    float4 xh = float4(xv4[sbi * 64u + x_hi_v4]);
                    float xl_s = xl.x + xl.y + xl.z + xl.w;
                    float xh_s = xh.x + xh.y + xh.z + xh.w;
                    if (FMT == 5) {
                        a0 += gguf_dot_q4_k(w0 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                        a1 += gguf_dot_q4_k(w1 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                        if (NR0 == 4) {
                            a2 += gguf_dot_q4_k(w2 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                            a3 += gguf_dot_q4_k(w3 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                        }
                    } else if (FMT == 6) {
                        a0 += gguf_dot_q5_k(w0 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                        a1 += gguf_dot_q5_k(w1 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                        if (NR0 == 4) {
                            a2 += gguf_dot_q5_k(w2 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                            a3 += gguf_dot_q5_k(w3 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                        }
                    } else if (FMT == 7) {
                        a0 += gguf_dot_q6_k(w0 + sbi * 52u, d0[sbi], xl, xh, xl_s, xh_s, lane);
                        a1 += gguf_dot_q6_k(w1 + sbi * 52u, d1[sbi], xl, xh, xl_s, xh_s, lane);
                        if (NR0 == 4) {
                            a2 += gguf_dot_q6_k(w2 + sbi * 52u, d2[sbi], xl, xh, xl_s, xh_s, lane);
                            a3 += gguf_dot_q6_k(w3 + sbi * 52u, d3[sbi], xl, xh, xl_s, xh_s, lane);
                        }
                    } else {
                        a0 += gguf_dot_iq4_xs(w0 + sbi * 34u, xl, xh, lane);
                        a1 += gguf_dot_iq4_xs(w1 + sbi * 34u, xl, xh, lane);
                        if (NR0 == 4) {
                            a2 += gguf_dot_iq4_xs(w2 + sbi * 34u, xl, xh, lane);
                            a3 += gguf_dot_iq4_xs(w3 + sbi * 34u, xl, xh, lane);
                        }
                    }
                }

                float t0 = simd_sum(a0);
                float t1 = simd_sum(a1);
                float t2 = (NR0 == 4) ? simd_sum(a2) : 0.0f;
                float t3 = (NR0 == 4) ? simd_sum(a3) : 0.0f;
                if (lane == 0u) {
                    y[r0] = half(HAS_BIAS ? (t0 + float(bias[r0])) : t0);
                    if (out_row + 1u < uint(N)) y[out_row + 1u] = half(HAS_BIAS ? (t1 + float(bias[out_row + 1u])) : t1);
                    if (NR0 == 4) {
                        if (out_row + 2u < uint(N)) y[out_row + 2u] = half(HAS_BIAS ? (t2 + float(bias[out_row + 2u])) : t2);
                        if (out_row + 3u < uint(N)) y[out_row + 3u] = half(HAS_BIAS ? (t3 + float(bias[out_row + 3u])) : t3);
                    }
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 30. Fused Gate + Up + SwiGLU/GeGLU GEMV for 32-elem GGUF formats (1 K-loop sharing x, activation in registers!)
        kernel_gguf_gateup_32_ = mx::fast::metal_kernel(
            "llmoo_gguf_gateup_32",
            {"x", "g0", "g1", "g2", "u0", "u1", "u2"},
            {"y"},
            R"METAL(
                uint sg      = simdgroup_index_in_threadgroup;
                uint lane    = thread_index_in_simdgroup;
                uint out_row = (threadgroup_position_in_grid.y * uint(N_SG) + sg) * 2u;
                if (out_row >= uint(N)) return;

                uint r0 = out_row;
                uint r1 = metal::min(out_row + 1u, uint(N - 1));
                constexpr uint N_BLK       = uint(K / 32);
                constexpr uint ALIGNED_BLK = (N_BLK / 8u) * 8u;
                uint blk_in = lane >> 2;
                uint sub    = lane & 3u;

                const device half4* xv4 = (const device half4*)x;
                float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

                if (FMT == 0) {
                    const device char4* gq0 = (const device char4*)g0 + size_t(r0) * uint(K / 4);
                    const device char4* gq1 = (const device char4*)g0 + size_t(r1) * uint(K / 4);
                    const device half*  gd0 = (const device half*)g1  + size_t(r0) * N_BLK;
                    const device half*  gd1 = (const device half*)g1  + size_t(r1) * N_BLK;
                    const device char4* uq0 = (const device char4*)u0 + size_t(r0) * uint(K / 4);
                    const device char4* uq1 = (const device char4*)u0 + size_t(r1) * uint(K / 4);
                    const device half*  ud0 = (const device half*)u1  + size_t(r0) * N_BLK;
                    const device half*  ud1 = (const device half*)u1  + size_t(r1) * N_BLK;
                    for (uint b0 = 0u; b0 < ALIGNED_BLK; b0 += 8u) {
                        uint blk = b0 + blk_in;
                        uint xi  = blk * 8u + sub * 2u;
                        float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                        ag0 += gguf_dot_q8_0(gq0, gd0, x0, x1, blk, sub);
                        au0 += gguf_dot_q8_0(uq0, ud0, x0, x1, blk, sub);
                        ag1 += gguf_dot_q8_0(gq1, gd1, x0, x1, blk, sub);
                        au1 += gguf_dot_q8_0(uq1, ud1, x0, x1, blk, sub);
                    }
                    if (ALIGNED_BLK + blk_in < N_BLK) {
                        uint blk = ALIGNED_BLK + blk_in;
                        uint xi  = blk * 8u + sub * 2u;
                        float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                        ag0 += gguf_dot_q8_0(gq0, gd0, x0, x1, blk, sub);
                        au0 += gguf_dot_q8_0(uq0, ud0, x0, x1, blk, sub);
                        ag1 += gguf_dot_q8_0(gq1, gd1, x0, x1, blk, sub);
                        au1 += gguf_dot_q8_0(uq1, ud1, x0, x1, blk, sub);
                    }
                } else {
                    const device uint32_t* gp0 = (const device uint32_t*)g0 + size_t(r0) * uint(K / 64) * 11u;
                    const device uint32_t* gp1 = (const device uint32_t*)g0 + size_t(r1) * uint(K / 64) * 11u;
                    const device uint32_t* up0 = (const device uint32_t*)u0 + size_t(r0) * uint(K / 64) * 11u;
                    const device uint32_t* up1 = (const device uint32_t*)u0 + size_t(r1) * uint(K / 64) * 11u;
                    const device uint32_t* gq0 = (const device uint32_t*)g0 + size_t(r0) * uint(K / 8);
                    const device uint32_t* gq1 = (const device uint32_t*)g0 + size_t(r1) * uint(K / 8);
                    const device uint32_t* gh0 = (const device uint32_t*)g1 + size_t(r0) * N_BLK;
                    const device uint32_t* gh1 = (const device uint32_t*)g1 + size_t(r1) * N_BLK;
                    const device half*     gd1_0 = (const device half*)g1   + size_t(r0) * N_BLK;
                    const device half*     gd1_1 = (const device half*)g1   + size_t(r1) * N_BLK;
                    const device half2*    gm1_0 = (const device half2*)g1  + size_t(r0) * N_BLK;
                    const device half2*    gm1_1 = (const device half2*)g1  + size_t(r1) * N_BLK;
                    const device half2*    gm2_0 = (const device half2*)g2  + size_t(r0) * N_BLK;
                    const device half2*    gm2_1 = (const device half2*)g2  + size_t(r1) * N_BLK;

                    const device uint32_t* uq0 = (const device uint32_t*)u0 + size_t(r0) * uint(K / 8);
                    const device uint32_t* uq1 = (const device uint32_t*)u0 + size_t(r1) * uint(K / 8);
                    const device uint32_t* uh0 = (const device uint32_t*)u1 + size_t(r0) * N_BLK;
                    const device uint32_t* uh1 = (const device uint32_t*)u1 + size_t(r1) * N_BLK;
                    const device half*     ud1_0 = (const device half*)u1   + size_t(r0) * N_BLK;
                    const device half*     ud1_1 = (const device half*)u1   + size_t(r1) * N_BLK;
                    const device half2*    um1_0 = (const device half2*)u1  + size_t(r0) * N_BLK;
                    const device half2*    um1_1 = (const device half2*)u1  + size_t(r1) * N_BLK;
                    const device half2*    um2_0 = (const device half2*)u2  + size_t(r0) * N_BLK;
                    const device half2*    um2_1 = (const device half2*)u2  + size_t(r1) * N_BLK;

                    for (uint b0 = 0u; b0 < ALIGNED_BLK; b0 += 8u) {
                        uint blk = b0 + blk_in;
                        float4 xl = float4(xv4[blk * 8u + sub]);
                        float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                        float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                        if (FMT == 1) {
                            ag0 += gguf_dot_q5_0(gp0, xl, xh, xs, blk, sub);
                            au0 += gguf_dot_q5_0(up0, xl, xh, xs, blk, sub);
                            ag1 += gguf_dot_q5_0(gp1, xl, xh, xs, blk, sub);
                            au1 += gguf_dot_q5_0(up1, xl, xh, xs, blk, sub);
                        } else if (FMT == 2) {
                            ag0 += gguf_dot_q5_1(gq0, gh0, gm2_0, xl, xh, xs, blk, sub);
                            au0 += gguf_dot_q5_1(uq0, uh0, um2_0, xl, xh, xs, blk, sub);
                            ag1 += gguf_dot_q5_1(gq1, gh1, gm2_1, xl, xh, xs, blk, sub);
                            au1 += gguf_dot_q5_1(uq1, uh1, um2_1, xl, xh, xs, blk, sub);
                        } else if (FMT == 3) {
                            ag0 += gguf_dot_q4_0(gq0, gd1_0, xl, xh, xs, blk, sub);
                            au0 += gguf_dot_q4_0(uq0, ud1_0, xl, xh, xs, blk, sub);
                            ag1 += gguf_dot_q4_0(gq1, gd1_1, xl, xh, xs, blk, sub);
                            au1 += gguf_dot_q4_0(uq1, ud1_1, xl, xh, xs, blk, sub);
                        } else {
                            ag0 += gguf_dot_q4_1(gq0, gm1_0, xl, xh, xs, blk, sub);
                            au0 += gguf_dot_q4_1(uq0, um1_0, xl, xh, xs, blk, sub);
                            ag1 += gguf_dot_q4_1(gq1, gm1_1, xl, xh, xs, blk, sub);
                            au1 += gguf_dot_q4_1(uq1, um1_1, xl, xh, xs, blk, sub);
                        }
                    }
                    if (ALIGNED_BLK + blk_in < N_BLK) {
                        uint blk = ALIGNED_BLK + blk_in;
                        float4 xl = float4(xv4[blk * 8u + sub]);
                        float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                        float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                        if (FMT == 1) {
                            ag0 += gguf_dot_q5_0(gp0, xl, xh, xs, blk, sub);
                            au0 += gguf_dot_q5_0(up0, xl, xh, xs, blk, sub);
                            ag1 += gguf_dot_q5_0(gp1, xl, xh, xs, blk, sub);
                            au1 += gguf_dot_q5_0(up1, xl, xh, xs, blk, sub);
                        } else if (FMT == 2) {
                            ag0 += gguf_dot_q5_1(gq0, gh0, gm2_0, xl, xh, xs, blk, sub);
                            au0 += gguf_dot_q5_1(uq0, uh0, um2_0, xl, xh, xs, blk, sub);
                            ag1 += gguf_dot_q5_1(gq1, gh1, gm2_1, xl, xh, xs, blk, sub);
                            au1 += gguf_dot_q5_1(uq1, uh1, um2_1, xl, xh, xs, blk, sub);
                        } else if (FMT == 3) {
                            ag0 += gguf_dot_q4_0(gq0, gd1_0, xl, xh, xs, blk, sub);
                            au0 += gguf_dot_q4_0(uq0, ud1_0, xl, xh, xs, blk, sub);
                            ag1 += gguf_dot_q4_0(gq1, gd1_1, xl, xh, xs, blk, sub);
                            au1 += gguf_dot_q4_0(uq1, ud1_1, xl, xh, xs, blk, sub);
                        } else {
                            ag0 += gguf_dot_q4_1(gq0, gm1_0, xl, xh, xs, blk, sub);
                            au0 += gguf_dot_q4_1(uq0, um1_0, xl, xh, xs, blk, sub);
                            ag1 += gguf_dot_q4_1(gq1, gm1_1, xl, xh, xs, blk, sub);
                            au1 += gguf_dot_q4_1(uq1, um1_1, xl, xh, xs, blk, sub);
                        }
                    }
                }

                float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
                float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
                if (lane == 0u) {
                    y[r0] = half((ACT_MODE == 1) ? gguf_geglu(gv0, uv0) : gguf_swiglu(gv0, uv0));
                    if (out_row + 1u < uint(N)) {
                        y[out_row + 1u] = half((ACT_MODE == 1) ? gguf_geglu(gv1, uv1) : gguf_swiglu(gv1, uv1));
                    }
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 31. Fused Gate + Up + SwiGLU/GeGLU GEMV for 256-elem GGUF super-block formats (Q4_K, Q5_K, Q6_K, IQ4_XS)
        kernel_gguf_gateup_256_ = mx::fast::metal_kernel(
            "llmoo_gguf_gateup_256",
            {"x", "g0", "g1", "u0", "u1"},
            {"y"},
            R"METAL(
                uint sg      = simdgroup_index_in_threadgroup;
                uint lane    = thread_index_in_simdgroup;
                uint out_row = (threadgroup_position_in_grid.y * uint(N_SG) + sg) * 2u;
                if (out_row >= uint(N)) return;

                uint r0 = out_row;
                uint r1 = metal::min(out_row + 1u, uint(N - 1));
                constexpr uint N_SB   = uint(K / 256);
                constexpr uint SB_U32 = (FMT == 5) ? 36u : ((FMT == 6) ? 44u : ((FMT == 7) ? 52u : 34u));

                uint x_lo_v4, x_hi_v4;
                if (FMT == 5 || FMT == 6) {
                    uint g = lane >> 3, sub = lane & 7u;
                    x_lo_v4 = (2u * g) * 8u + sub; x_hi_v4 = x_lo_v4 + 8u;
                } else if (FMT == 7) {
                    uint blk = lane >> 4, qpair = (lane >> 3) & 1u, sub = lane & 7u;
                    x_lo_v4 = blk * 32u + qpair * 8u + sub; x_hi_v4 = x_lo_v4 + 16u;
                } else {
                    uint ib = lane >> 2, sub = lane & 3u;
                    x_lo_v4 = ib * 8u + sub; x_hi_v4 = x_lo_v4 + 4u;
                }

                const device half4*    xv4 = (const device half4*)x;
                const device uint32_t* gw0 = (const device uint32_t*)g0 + size_t(r0) * N_SB * SB_U32;
                const device uint32_t* gw1 = (const device uint32_t*)g0 + size_t(r1) * N_SB * SB_U32;
                const device half*     gd0 = (const device half*)g1     + size_t(r0) * N_SB;
                const device half*     gd1 = (const device half*)g1     + size_t(r1) * N_SB;
                const device uint32_t* uw0 = (const device uint32_t*)u0 + size_t(r0) * N_SB * SB_U32;
                const device uint32_t* uw1 = (const device uint32_t*)u0 + size_t(r1) * N_SB * SB_U32;
                const device half*     ud0 = (const device half*)u1     + size_t(r0) * N_SB;
                const device half*     ud1 = (const device half*)u1     + size_t(r1) * N_SB;

                float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
                for (uint sbi = 0u; sbi < N_SB; ++sbi) {
                    float4 xl = float4(xv4[sbi * 64u + x_lo_v4]);
                    float4 xh = float4(xv4[sbi * 64u + x_hi_v4]);
                    float xl_s = xl.x + xl.y + xl.z + xl.w;
                    float xh_s = xh.x + xh.y + xh.z + xh.w;
                    if (FMT == 5) {
                        ag0 += gguf_dot_q4_k(gw0 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                        au0 += gguf_dot_q4_k(uw0 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                        ag1 += gguf_dot_q4_k(gw1 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                        au1 += gguf_dot_q4_k(uw1 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                    } else if (FMT == 6) {
                        ag0 += gguf_dot_q5_k(gw0 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                        au0 += gguf_dot_q5_k(uw0 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                        ag1 += gguf_dot_q5_k(gw1 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                        au1 += gguf_dot_q5_k(uw1 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                    } else if (FMT == 7) {
                        ag0 += gguf_dot_q6_k(gw0 + sbi * 52u, gd0[sbi], xl, xh, xl_s, xh_s, lane);
                        au0 += gguf_dot_q6_k(uw0 + sbi * 52u, ud0[sbi], xl, xh, xl_s, xh_s, lane);
                        ag1 += gguf_dot_q6_k(gw1 + sbi * 52u, gd1[sbi], xl, xh, xl_s, xh_s, lane);
                        au1 += gguf_dot_q6_k(uw1 + sbi * 52u, ud1[sbi], xl, xh, xl_s, xh_s, lane);
                    } else {
                        ag0 += gguf_dot_iq4_xs(gw0 + sbi * 34u, xl, xh, lane);
                        au0 += gguf_dot_iq4_xs(uw0 + sbi * 34u, xl, xh, lane);
                        ag1 += gguf_dot_iq4_xs(gw1 + sbi * 34u, xl, xh, lane);
                        au1 += gguf_dot_iq4_xs(uw1 + sbi * 34u, xl, xh, lane);
                    }
                }
                float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
                float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
                if (lane == 0u) {
                    y[r0] = half((ACT_MODE == 1) ? gguf_geglu(gv0, uv0) : gguf_swiglu(gv0, uv0));
                    if (out_row + 1u < uint(N)) {
                        y[out_row + 1u] = half((ACT_MODE == 1) ? gguf_geglu(gv1, uv1) : gguf_swiglu(gv1, uv1));
                    }
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 32. Fused Homogeneous & Heterogeneous QKV GEMV (supports Q5_0 Q/K + Q8_0 V in ONE dispatch, zero split!)
        kernel_gguf_qkv_32_ = mx::fast::metal_kernel(
            "llmoo_gguf_qkv_32",
            {"x", "qk0", "qk1", "qk2", "v0", "v1", "bias"},
            {"q_out", "k_out", "v_out"},
            R"METAL(
                uint sg      = simdgroup_index_in_threadgroup;
                uint lane    = thread_index_in_simdgroup;
                uint out_row = (threadgroup_position_in_grid.y * uint(N_SG) + sg) * 2u;
                constexpr uint N_QK  = uint(N_Q + N_K);
                constexpr uint N_TOT = uint(N_Q + N_K + N_V);
                if (out_row >= N_TOT) return;

                constexpr uint N_BLK       = uint(K / 32);
                constexpr uint ALIGNED_BLK = (N_BLK / 8u) * 8u;
                uint blk_in = lane >> 2;
                uint sub    = lane & 3u;

                const device half4* xv4 = (const device half4*)x;
                float a0 = 0.0f, a1 = 0.0f;

                const bool use_het_v = (HET_Q50_Q80 && out_row >= N_QK);
                if (use_het_v || (!HET_Q50_Q80 && FMT == 0)) {
                    uint vr0 = use_het_v ? (out_row - N_QK) : out_row;
                    uint vr1 = use_het_v ? metal::min(vr0 + 1u, uint(N_V - 1)) : metal::min(vr0 + 1u, N_TOT - 1u);
                    const device char4* q0 = (use_het_v ? (const device char4*)v0 : (const device char4*)qk0) + size_t(vr0) * uint(K / 4);
                    const device char4* q1 = (use_het_v ? (const device char4*)v0 : (const device char4*)qk0) + size_t(vr1) * uint(K / 4);
                    const device half*  d0 = (use_het_v ? (const device half*)v1  : (const device half*)qk1)  + size_t(vr0) * N_BLK;
                    const device half*  d1 = (use_het_v ? (const device half*)v1  : (const device half*)qk1)  + size_t(vr1) * N_BLK;
                    for (uint b0 = 0u; b0 < ALIGNED_BLK; b0 += 8u) {
                        uint blk = b0 + blk_in;
                        uint xi  = blk * 8u + sub * 2u;
                        float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                        a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                        a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                    }
                    if (ALIGNED_BLK + blk_in < N_BLK) {
                        uint blk = ALIGNED_BLK + blk_in;
                        uint xi  = blk * 8u + sub * 2u;
                        float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                        a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                        a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                    }
                } else {
                    uint max_r = HET_Q50_Q80 ? (N_QK - 1u) : (N_TOT - 1u);
                    uint r0 = out_row;
                    uint r1 = metal::min(out_row + 1u, max_r);
                    const device uint32_t* p0 = (const device uint32_t*)qk0 + size_t(r0) * uint(K / 64) * 11u;
                    const device uint32_t* p1 = (const device uint32_t*)qk0 + size_t(r1) * uint(K / 64) * 11u;
                    const device uint32_t* q0 = (const device uint32_t*)qk0 + size_t(r0) * uint(K / 8);
                    const device uint32_t* q1 = (const device uint32_t*)qk0 + size_t(r1) * uint(K / 8);
                    const device uint32_t* h0 = (const device uint32_t*)qk1 + size_t(r0) * N_BLK;
                    const device uint32_t* h1 = (const device uint32_t*)qk1 + size_t(r1) * N_BLK;
                    const device half*  d1_0  = (const device half*)qk1  + size_t(r0) * N_BLK;
                    const device half*  d1_1  = (const device half*)qk1  + size_t(r1) * N_BLK;
                    const device half2* m1_0  = (const device half2*)qk1 + size_t(r0) * N_BLK;
                    const device half2* m1_1  = (const device half2*)qk1 + size_t(r1) * N_BLK;
                    const device half2* m2_0  = (const device half2*)qk2 + size_t(r0) * N_BLK;
                    const device half2* m2_1  = (const device half2*)qk2 + size_t(r1) * N_BLK;

                    for (uint b0 = 0u; b0 < ALIGNED_BLK; b0 += 8u) {
                        uint blk = b0 + blk_in;
                        float4 xl = float4(xv4[blk * 8u + sub]);
                        float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                        float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                        if (FMT == 1) {
                            a0 += gguf_dot_q5_0(p0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q5_0(p1, xl, xh, xs, blk, sub);
                        } else if (FMT == 2) {
                            a0 += gguf_dot_q5_1(q0, h0, m2_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q5_1(q1, h1, m2_1, xl, xh, xs, blk, sub);
                        } else if (FMT == 3) {
                            a0 += gguf_dot_q4_0(q0, d1_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q4_0(q1, d1_1, xl, xh, xs, blk, sub);
                        } else {
                            a0 += gguf_dot_q4_1(q0, m1_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q4_1(q1, m1_1, xl, xh, xs, blk, sub);
                        }
                    }
                    if (ALIGNED_BLK + blk_in < N_BLK) {
                        uint blk = ALIGNED_BLK + blk_in;
                        float4 xl = float4(xv4[blk * 8u + sub]);
                        float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                        float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                        if (FMT == 1) {
                            a0 += gguf_dot_q5_0(p0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q5_0(p1, xl, xh, xs, blk, sub);
                        } else if (FMT == 2) {
                            a0 += gguf_dot_q5_1(q0, h0, m2_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q5_1(q1, h1, m2_1, xl, xh, xs, blk, sub);
                        } else if (FMT == 3) {
                            a0 += gguf_dot_q4_0(q0, d1_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q4_0(q1, d1_1, xl, xh, xs, blk, sub);
                        } else {
                            a0 += gguf_dot_q4_1(q0, m1_0, xl, xh, xs, blk, sub);
                            a1 += gguf_dot_q4_1(q1, m1_1, xl, xh, xs, blk, sub);
                        }
                    }
                }

                float t0 = simd_sum(a0);
                float t1 = simd_sum(a1);
                if (lane == 0u) {
                    float v_0 = HAS_BIAS ? (t0 + float(bias[out_row])) : t0;
                    if (out_row < uint(N_Q)) q_out[out_row] = half(v_0);
                    else if (out_row < N_QK) k_out[out_row - uint(N_Q)] = half(v_0);
                    else v_out[out_row - N_QK] = half(v_0);

                    uint r_next = out_row + 1u;
                    if (r_next < N_TOT) {
                        float v_1 = HAS_BIAS ? (t1 + float(bias[r_next])) : t1;
                        if (r_next < uint(N_Q)) q_out[r_next] = half(v_1);
                        else if (r_next < N_QK) k_out[r_next - uint(N_Q)] = half(v_1);
                        else v_out[r_next - N_QK] = half(v_1);
                    }
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 33. Fused LMHead + Partial Argmax (Stage 1 for 32-elem GGUF formats, zero 262k logit materialization!)
        kernel_gguf_lmhead_argmax_32_ = mx::fast::metal_kernel(
            "llmoo_gguf_lmhead_argmax_32",
            {"x", "buf0", "buf1", "buf2", "bias"},
            {"part_val", "part_idx"},
            R"METAL(
                uint tg_id = threadgroup_position_in_grid.y;
                uint sg    = simdgroup_index_in_threadgroup; // 0..N_SG-1
                uint lane  = thread_index_in_simdgroup;
                threadgroup float tg_val[N_SG];
                threadgroup uint  tg_idx[N_SG];

                constexpr uint N_BLK       = uint(K / 32);
                constexpr uint ALIGNED_BLK = (N_BLK / 8u) * 8u;
                uint blk_in = lane >> 2;
                uint sub    = lane & 3u;

                const device half4* xv4 = (const device half4*)x;
                float best_v = -INFINITY;
                uint  best_i = 0xFFFFFFFFu;

                uint chunk_start = tg_id * uint(ROWS_PER_TG) + sg * 4u;
                uint chunk_end   = metal::min((tg_id + 1u) * uint(ROWS_PER_TG), uint(N));

                for (uint out_row = chunk_start; out_row < chunk_end; out_row += uint(N_SG) * 4u) {
                    uint r0 = out_row;
                    uint r1 = metal::min(out_row + 1u, uint(N - 1));
                    uint r2 = metal::min(out_row + 2u, uint(N - 1));
                    uint r3 = metal::min(out_row + 3u, uint(N - 1));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                    if (FMT == 0) {
                        const device char4* q0 = (const device char4*)buf0 + size_t(r0) * uint(K / 4);
                        const device char4* q1 = (const device char4*)buf0 + size_t(r1) * uint(K / 4);
                        const device char4* q2 = (const device char4*)buf0 + size_t(r2) * uint(K / 4);
                        const device char4* q3 = (const device char4*)buf0 + size_t(r3) * uint(K / 4);
                        const device half*  d0 = (const device half*)buf1  + size_t(r0) * N_BLK;
                        const device half*  d1 = (const device half*)buf1  + size_t(r1) * N_BLK;
                        const device half*  d2 = (const device half*)buf1  + size_t(r2) * N_BLK;
                        const device half*  d3 = (const device half*)buf1  + size_t(r3) * N_BLK;
                        for (uint b0 = 0u; b0 < ALIGNED_BLK; b0 += 8u) {
                            uint blk = b0 + blk_in;
                            uint xi  = blk * 8u + sub * 2u;
                            float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                            a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                            a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                            a2 += gguf_dot_q8_0(q2, d2, x0, x1, blk, sub);
                            a3 += gguf_dot_q8_0(q3, d3, x0, x1, blk, sub);
                        }
                        if (ALIGNED_BLK + blk_in < N_BLK) {
                            uint blk = ALIGNED_BLK + blk_in;
                            uint xi  = blk * 8u + sub * 2u;
                            float4 x0 = float4(xv4[xi]), x1 = float4(xv4[xi + 1u]);
                            a0 += gguf_dot_q8_0(q0, d0, x0, x1, blk, sub);
                            a1 += gguf_dot_q8_0(q1, d1, x0, x1, blk, sub);
                            a2 += gguf_dot_q8_0(q2, d2, x0, x1, blk, sub);
                            a3 += gguf_dot_q8_0(q3, d3, x0, x1, blk, sub);
                        }
                    } else {
                        const device uint32_t* p0 = (const device uint32_t*)buf0 + size_t(r0) * uint(K / 64) * 11u;
                        const device uint32_t* p1 = (const device uint32_t*)buf0 + size_t(r1) * uint(K / 64) * 11u;
                        const device uint32_t* p2 = (const device uint32_t*)buf0 + size_t(r2) * uint(K / 64) * 11u;
                        const device uint32_t* p3 = (const device uint32_t*)buf0 + size_t(r3) * uint(K / 64) * 11u;
                        const device uint32_t* q0 = (const device uint32_t*)buf0 + size_t(r0) * uint(K / 8);
                        const device uint32_t* q1 = (const device uint32_t*)buf0 + size_t(r1) * uint(K / 8);
                        const device uint32_t* q2 = (const device uint32_t*)buf0 + size_t(r2) * uint(K / 8);
                        const device uint32_t* q3 = (const device uint32_t*)buf0 + size_t(r3) * uint(K / 8);
                        const device uint32_t* h0 = (const device uint32_t*)buf1 + size_t(r0) * N_BLK;
                        const device uint32_t* h1 = (const device uint32_t*)buf1 + size_t(r1) * N_BLK;
                        const device uint32_t* h2 = (const device uint32_t*)buf1 + size_t(r2) * N_BLK;
                        const device uint32_t* h3 = (const device uint32_t*)buf1 + size_t(r3) * N_BLK;
                        const device half*  d1_0  = (const device half*)buf1  + size_t(r0) * N_BLK;
                        const device half*  d1_1  = (const device half*)buf1  + size_t(r1) * N_BLK;
                        const device half*  d1_2  = (const device half*)buf1  + size_t(r2) * N_BLK;
                        const device half*  d1_3  = (const device half*)buf1  + size_t(r3) * N_BLK;
                        const device half2* m1_0  = (const device half2*)buf1 + size_t(r0) * N_BLK;
                        const device half2* m1_1  = (const device half2*)buf1 + size_t(r1) * N_BLK;
                        const device half2* m1_2  = (const device half2*)buf1 + size_t(r2) * N_BLK;
                        const device half2* m1_3  = (const device half2*)buf1 + size_t(r3) * N_BLK;
                        const device half2* m2_0  = (const device half2*)buf2 + size_t(r0) * N_BLK;
                        const device half2* m2_1  = (const device half2*)buf2 + size_t(r1) * N_BLK;
                        const device half2* m2_2  = (const device half2*)buf2 + size_t(r2) * N_BLK;
                        const device half2* m2_3  = (const device half2*)buf2 + size_t(r3) * N_BLK;

                        for (uint b0 = 0u; b0 < ALIGNED_BLK; b0 += 8u) {
                            uint blk = b0 + blk_in;
                            float4 xl = float4(xv4[blk * 8u + sub]);
                            float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                            float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                            if (FMT == 1) {
                                a0 += gguf_dot_q5_0(p0, xl, xh, xs, blk, sub);
                                a1 += gguf_dot_q5_0(p1, xl, xh, xs, blk, sub);
                                a2 += gguf_dot_q5_0(p2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q5_0(p3, xl, xh, xs, blk, sub);
                            } else if (FMT == 2) {
                                a0 += gguf_dot_q5_1(q0, h0, m2_0, xl, xh, xs, blk, sub);
                                a1 += gguf_dot_q5_1(q1, h1, m2_1, xl, xh, xs, blk, sub);
                                a2 += gguf_dot_q5_1(q2, h2, m2_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q5_1(q3, h3, m2_3, xl, xh, xs, blk, sub);
                            } else if (FMT == 3) {
                                a0 += gguf_dot_q4_0(q0, d1_0, xl, xh, xs, blk, sub);
                                a1 += gguf_dot_q4_0(q1, d1_1, xl, xh, xs, blk, sub);
                                a2 += gguf_dot_q4_0(q2, d1_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q4_0(q3, d1_3, xl, xh, xs, blk, sub);
                            } else {
                                a0 += gguf_dot_q4_1(q0, m1_0, xl, xh, xs, blk, sub);
                                a1 += gguf_dot_q4_1(q1, m1_1, xl, xh, xs, blk, sub);
                                a2 += gguf_dot_q4_1(q2, m1_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q4_1(q3, m1_3, xl, xh, xs, blk, sub);
                            }
                        }
                        if (ALIGNED_BLK + blk_in < N_BLK) {
                            uint blk = ALIGNED_BLK + blk_in;
                            float4 xl = float4(xv4[blk * 8u + sub]);
                            float4 xh = float4(xv4[blk * 8u + 4u + sub]);
                            float  xs = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                            if (FMT == 1) {
                                a0 += gguf_dot_q5_0(p0, xl, xh, xs, blk, sub);
                                a1 += gguf_dot_q5_0(p1, xl, xh, xs, blk, sub);
                                a2 += gguf_dot_q5_0(p2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q5_0(p3, xl, xh, xs, blk, sub);
                            } else if (FMT == 2) {
                                a0 += gguf_dot_q5_1(q0, h0, m2_0, xl, xh, xs, blk, sub);
                                a1 += gguf_dot_q5_1(q1, h1, m2_1, xl, xh, xs, blk, sub);
                                a2 += gguf_dot_q5_1(q2, h2, m2_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q5_1(q3, h3, m2_3, xl, xh, xs, blk, sub);
                            } else if (FMT == 3) {
                                a0 += gguf_dot_q4_0(q0, d1_0, xl, xh, xs, blk, sub);
                                a1 += gguf_dot_q4_0(q1, d1_1, xl, xh, xs, blk, sub);
                                a2 += gguf_dot_q4_0(q2, d1_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q4_0(q3, d1_3, xl, xh, xs, blk, sub);
                            } else {
                                a0 += gguf_dot_q4_1(q0, m1_0, xl, xh, xs, blk, sub);
                                a1 += gguf_dot_q4_1(q1, m1_1, xl, xh, xs, blk, sub);
                                a2 += gguf_dot_q4_1(q2, m1_2, xl, xh, xs, blk, sub);
                                a3 += gguf_dot_q4_1(q3, m1_3, xl, xh, xs, blk, sub);
                            }
                        }
                    }

                    float t0 = simd_sum(a0);
                    float t1 = simd_sum(a1);
                    float t2 = simd_sum(a2);
                    float t3 = simd_sum(a3);
                    if (lane == 0u) {
                        float v0 = float(half(HAS_BIAS ? (t0 + float(bias[r0])) : t0));
                        if (v0 > best_v || (v0 == best_v && r0 < best_i)) { best_v = v0; best_i = r0; }
                        if (out_row + 1u < chunk_end) {
                            float v1 = float(half(HAS_BIAS ? (t1 + float(bias[out_row + 1u])) : t1));
                            if (v1 > best_v || (v1 == best_v && (out_row + 1u) < best_i)) { best_v = v1; best_i = out_row + 1u; }
                        }
                        if (out_row + 2u < chunk_end) {
                            float v2 = float(half(HAS_BIAS ? (t2 + float(bias[out_row + 2u])) : t2));
                            if (v2 > best_v || (v2 == best_v && (out_row + 2u) < best_i)) { best_v = v2; best_i = out_row + 2u; }
                        }
                        if (out_row + 3u < chunk_end) {
                            float v3 = float(half(HAS_BIAS ? (t3 + float(bias[out_row + 3u])) : t3));
                            if (v3 > best_v || (v3 == best_v && (out_row + 3u) < best_i)) { best_v = v3; best_i = out_row + 3u; }
                        }
                    }
                }

                if (lane == 0u) {
                    tg_val[sg] = best_v;
                    tg_idx[sg] = best_i;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float gv = (lane < uint(N_SG)) ? tg_val[lane] : -INFINITY;
                    uint  gi = (lane < uint(N_SG)) ? tg_idx[lane] : 0xFFFFFFFFu;
                    float gm = simd_max(gv);
                    uint  wi = simd_min((gv == gm) ? gi : 0xFFFFFFFFu);
                    if (lane == 0u) {
                        part_val[tg_id] = gm;
                        part_idx[tg_id] = wi;
                    }
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 34. Fused LMHead + Partial Argmax (Stage 1 for 256-elem GGUF super-block formats)
        kernel_gguf_lmhead_argmax_256_ = mx::fast::metal_kernel(
            "llmoo_gguf_lmhead_argmax_256",
            {"x", "buf0", "buf1", "bias"},
            {"part_val", "part_idx"},
            R"METAL(
                uint tg_id = threadgroup_position_in_grid.y;
                uint sg    = simdgroup_index_in_threadgroup;
                uint lane  = thread_index_in_simdgroup;
                threadgroup float tg_val[N_SG];
                threadgroup uint  tg_idx[N_SG];

                constexpr uint N_SB   = uint(K / 256);
                constexpr uint SB_U32 = (FMT == 5) ? 36u : ((FMT == 6) ? 44u : ((FMT == 7) ? 52u : 34u));
                uint x_lo_v4, x_hi_v4;
                if (FMT == 5 || FMT == 6) {
                    uint g = lane >> 3, sub = lane & 7u;
                    x_lo_v4 = (2u * g) * 8u + sub; x_hi_v4 = x_lo_v4 + 8u;
                } else if (FMT == 7) {
                    uint blk = lane >> 4, qpair = (lane >> 3) & 1u, sub = lane & 7u;
                    x_lo_v4 = blk * 32u + qpair * 8u + sub; x_hi_v4 = x_lo_v4 + 16u;
                } else {
                    uint ib = lane >> 2, sub = lane & 3u;
                    x_lo_v4 = ib * 8u + sub; x_hi_v4 = x_lo_v4 + 4u;
                }

                const device half4* xv4 = (const device half4*)x;
                float best_v = -INFINITY;
                uint  best_i = 0xFFFFFFFFu;

                uint chunk_start = tg_id * uint(ROWS_PER_TG) + sg * 4u;
                uint chunk_end   = metal::min((tg_id + 1u) * uint(ROWS_PER_TG), uint(N));

                for (uint out_row = chunk_start; out_row < chunk_end; out_row += uint(N_SG) * 4u) {
                    uint r0 = out_row;
                    uint r1 = metal::min(out_row + 1u, uint(N - 1));
                    uint r2 = metal::min(out_row + 2u, uint(N - 1));
                    uint r3 = metal::min(out_row + 3u, uint(N - 1));
                    const device uint32_t* w0 = (const device uint32_t*)buf0 + size_t(r0) * N_SB * SB_U32;
                    const device uint32_t* w1 = (const device uint32_t*)buf0 + size_t(r1) * N_SB * SB_U32;
                    const device uint32_t* w2 = (const device uint32_t*)buf0 + size_t(r2) * N_SB * SB_U32;
                    const device uint32_t* w3 = (const device uint32_t*)buf0 + size_t(r3) * N_SB * SB_U32;
                    const device half*     d0 = (const device half*)buf1     + size_t(r0) * N_SB;
                    const device half*     d1 = (const device half*)buf1     + size_t(r1) * N_SB;
                    const device half*     d2 = (const device half*)buf1     + size_t(r2) * N_SB;
                    const device half*     d3 = (const device half*)buf1     + size_t(r3) * N_SB;

                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (uint sbi = 0u; sbi < N_SB; ++sbi) {
                        float4 xl = float4(xv4[sbi * 64u + x_lo_v4]);
                        float4 xh = float4(xv4[sbi * 64u + x_hi_v4]);
                        float xl_s = xl.x + xl.y + xl.z + xl.w;
                        float xh_s = xh.x + xh.y + xh.z + xh.w;
                        if (FMT == 5) {
                            a0 += gguf_dot_q4_k(w0 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                            a1 += gguf_dot_q4_k(w1 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                            a2 += gguf_dot_q4_k(w2 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                            a3 += gguf_dot_q4_k(w3 + sbi * 36u, xl, xh, xl_s, xh_s, lane);
                        } else if (FMT == 6) {
                            a0 += gguf_dot_q5_k(w0 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                            a1 += gguf_dot_q5_k(w1 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                            a2 += gguf_dot_q5_k(w2 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                            a3 += gguf_dot_q5_k(w3 + sbi * 44u, xl, xh, xl_s, xh_s, lane);
                        } else if (FMT == 7) {
                            a0 += gguf_dot_q6_k(w0 + sbi * 52u, d0[sbi], xl, xh, xl_s, xh_s, lane);
                            a1 += gguf_dot_q6_k(w1 + sbi * 52u, d1[sbi], xl, xh, xl_s, xh_s, lane);
                            a2 += gguf_dot_q6_k(w2 + sbi * 52u, d2[sbi], xl, xh, xl_s, xh_s, lane);
                            a3 += gguf_dot_q6_k(w3 + sbi * 52u, d3[sbi], xl, xh, xl_s, xh_s, lane);
                        } else {
                            a0 += gguf_dot_iq4_xs(w0 + sbi * 34u, xl, xh, lane);
                            a1 += gguf_dot_iq4_xs(w1 + sbi * 34u, xl, xh, lane);
                            a2 += gguf_dot_iq4_xs(w2 + sbi * 34u, xl, xh, lane);
                            a3 += gguf_dot_iq4_xs(w3 + sbi * 34u, xl, xh, lane);
                        }
                    }

                    float t0 = simd_sum(a0), t1 = simd_sum(a1);
                    float t2 = simd_sum(a2), t3 = simd_sum(a3);
                    if (lane == 0u) {
                        float v0 = float(half(HAS_BIAS ? (t0 + float(bias[r0])) : t0));
                        if (v0 > best_v || (v0 == best_v && r0 < best_i)) { best_v = v0; best_i = r0; }
                        if (out_row + 1u < chunk_end) {
                            float v1 = float(half(HAS_BIAS ? (t1 + float(bias[out_row + 1u])) : t1));
                            if (v1 > best_v || (v1 == best_v && (out_row + 1u) < best_i)) { best_v = v1; best_i = out_row + 1u; }
                        }
                        if (out_row + 2u < chunk_end) {
                            float v2 = float(half(HAS_BIAS ? (t2 + float(bias[out_row + 2u])) : t2));
                            if (v2 > best_v || (v2 == best_v && (out_row + 2u) < best_i)) { best_v = v2; best_i = out_row + 2u; }
                        }
                        if (out_row + 3u < chunk_end) {
                            float v3 = float(half(HAS_BIAS ? (t3 + float(bias[out_row + 3u])) : t3));
                            if (v3 > best_v || (v3 == best_v && (out_row + 3u) < best_i)) { best_v = v3; best_i = out_row + 3u; }
                        }
                    }
                }

                if (lane == 0u) {
                    tg_val[sg] = best_v;
                    tg_idx[sg] = best_i;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float gv = (lane < uint(N_SG)) ? tg_val[lane] : -INFINITY;
                    uint  gi = (lane < uint(N_SG)) ? tg_idx[lane] : 0xFFFFFFFFu;
                    float gm = simd_max(gv);
                    uint  wi = simd_min((gv == gm) ? gi : 0xFFFFFFFFu);
                    if (lane == 0u) {
                        part_val[tg_id] = gm;
                        part_idx[tg_id] = wi;
                    }
                }
            )METAL",
            kGgufMetalHeader, /*ensure_row_contiguous=*/true);

        // 35. LMHead Partial Argmax Stage 2 (1 TG reduces N_PART pairs -> [1] int32 winning token ID)
        kernel_argmax_final_ = mx::fast::metal_kernel(
            "llmoo_argmax_final",
            {"part_val", "part_idx"},
            {"out_tok"},
            R"METAL(
                uint lid  = thread_position_in_threadgroup.x; // 0..255
                uint sg   = simdgroup_index_in_threadgroup;   // 0..7
                uint lane = thread_index_in_simdgroup;
                threadgroup float sg_val[8];
                threadgroup uint  sg_idx[8];

                float best_v = -INFINITY;
                uint  best_i = 0xFFFFFFFFu;
                for (uint i = lid; i < uint(N_PART); i += 256u) {
                    float v = part_val[i];
                    uint  idx = part_idx[i];
                    if (v > best_v || (v == best_v && idx < best_i)) {
                        best_v = v;
                        best_i = idx;
                    }
                }
                float sm = simd_max(best_v);
                uint  si = simd_min((best_v == sm) ? best_i : 0xFFFFFFFFu);
                if (lane == 0u) {
                    sg_val[sg] = sm;
                    sg_idx[sg] = si;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float gv = (lane < 8u) ? sg_val[lane] : -INFINITY;
                    uint  gi = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
                    float gm = simd_max(gv);
                    uint  wi = simd_min((gv == gm) ? gi : 0xFFFFFFFFu);
                    if (lane == 0u) {
                        out_tok[0] = int(wi);
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 36. Fused Q/K RMSNorm + NeoX/Interleaved RoPE + V-Pack -> (q_out [1, NH, L, HD], kv_out [2, NKV, L, HD])
        kernel_qk_norm_rope_kv_ = mx::fast::metal_kernel(
            "llmoo_qk_norm_rope_kv",
            {"q_raw", "k_raw", "v_raw", "q_w", "k_w", "eps", "inv_freq", "pos"},
            {"q_out", "kv_out"},
            R"METAL(
                uint h    = threadgroup_position_in_grid.y; // 0..NH-1 -> Q, NH..NH+NKV-1 -> K, NH+NKV..NH+2*NKV-1 -> V
                uint t    = threadgroup_position_in_grid.z; // 0..L_TOK-1
                uint lid  = thread_position_in_threadgroup.x; // 0..HDIM-1
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr uint N_SG   = uint(HDIM / 32);
                constexpr uint HALF_R = uint(ROPE_DIM / 2);
                threadgroup float sg_sums[N_SG];
                threadgroup float tg_v[ROPE_DIM];

                if (h >= uint(N_HEAD + N_KV)) {
                    uint vh = h - uint(N_HEAD + N_KV);
                    float vv = float(v_raw[(size_t(t) * uint(N_KV) + vh) * uint(HDIM) + lid]);
                    size_t dst = ((size_t(N_KV) + vh) * uint(L_TOK) + t) * uint(HDIM) + lid;
                    kv_out[dst] = KV_T(vv);
                    return;
                }

                const bool is_k = (h >= uint(N_HEAD));
                float v = is_k
                    ? float(k_raw[(size_t(t) * uint(N_KV) + (h - uint(N_HEAD))) * uint(HDIM) + lid])
                    : float(q_raw[(size_t(t) * uint(N_HEAD) + h) * uint(HDIM) + lid]);

                float nv = v;
                if (HAS_QK_NORM) {
                    float acc = simd_sum(v * v);
                    if (lane == 0u) sg_sums[sg] = acc;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float total = simd_sum((lane < N_SG) ? sg_sums[lane] : 0.0f);
                    float inv_rms = metal::precise::rsqrt(total / float(HDIM) + eps[0]);
                    float wv = is_k ? float(k_w[lid]) : float(q_w[lid]);
                    nv = float(T(v * inv_rms * wv));
                }

                if (lid < uint(ROPE_DIM)) tg_v[lid] = nv;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float rot_v = nv;
                if (lid < uint(ROPE_DIM)) {
                    if (INTERLEAVED) {
                        uint  pair  = lid >> 1;
                        float theta = float(pos[0] + int(t)) * inv_freq[pair];
                        float cs    = metal::cos(theta);
                        float sn    = metal::sin(theta);
                        float x_a   = tg_v[pair * 2u];
                        float x_b   = tg_v[pair * 2u + 1u];
                        rot_v = ((lid & 1u) == 0u) ? (x_a * cs - x_b * sn) : (x_a * sn + x_b * cs);
                    } else {
                        uint  pair  = (lid < HALF_R) ? lid : (lid - HALF_R);
                        float theta = float(pos[0] + int(t)) * inv_freq[pair];
                        float cs    = metal::cos(theta);
                        float sn    = metal::sin(theta);
                        float x_a   = tg_v[pair];
                        float x_b   = tg_v[pair + HALF_R];
                        rot_v = (lid < HALF_R) ? (x_a * cs - x_b * sn) : (x_b * cs + x_a * sn);
                    }
                }

                if (is_k) {
                    size_t dst = (size_t(h - uint(N_HEAD)) * uint(L_TOK) + t) * uint(HDIM) + lid;
                    kv_out[dst] = KV_T(T(rot_v));
                } else {
                    size_t dst = (size_t(h) * uint(L_TOK) + t) * uint(HDIM) + lid;
                    q_out[dst] = T(rot_v);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 37. Fused Gemma-3 Sandwich Norm: RMS_NORM(branch, w_post) -> ADD(x) -> RMS_NORM(x_new, w_pre)
        //     Uses two SEPARATE threadgroup arrays (sg_sum_post & sg_sum_pre) -> ZERO WAR races!
        kernel_postnorm_res_prenorm_ = mx::fast::metal_kernel(
            "llmoo_postnorm_res_prenorm",
            {"x", "branch", "w_post", "w_pre", "eps"},
            {"x_out", "h_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x; // 0..255
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr uint N_SG    = uint(TG / 32);
                constexpr int  N_READS = (D + TG - 1) / TG;
                threadgroup float sg_sum_post[N_SG];
                threadgroup float sg_sum_pre[N_SG];

                const device T* xr = x      + size_t(row) * uint(D);
                const device T* br = branch + size_t(row) * uint(D);
                device T*       xo = x_out  + size_t(row) * uint(D);
                device T*       ho = h_out  + size_t(row) * uint(D);

                float bvals[N_READS];
                float acc_post = 0.0f;
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * uint(TG) + lid;
                    float bv = (c < uint(D)) ? float(br[c]) : 0.0f;
                    bvals[i] = bv;
                    acc_post += bv * bv;
                }
                acc_post = simd_sum(acc_post);
                if (lane == 0u) sg_sum_post[sg] = acc_post;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot_post = simd_sum((lane < N_SG) ? sg_sum_post[lane] : 0.0f);
                float inv_post = metal::precise::rsqrt(tot_post / float(D) + eps[0]);

                float xvals[N_READS];
                float acc_pre = 0.0f;
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * uint(TG) + lid;
                    if (c < uint(D)) {
                        float post_v = float(T(bvals[i] * inv_post * float(w_post[c])));
                        T x_new = T(float(xr[c]) + post_v);
                        xo[c] = x_new;
                        float xf = float(x_new);
                        xvals[i] = xf;
                        acc_pre += xf * xf;
                    } else {
                        xvals[i] = 0.0f;
                    }
                }
                acc_pre = simd_sum(acc_pre);
                if (lane == 0u) sg_sum_pre[sg] = acc_pre;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot_pre = simd_sum((lane < N_SG) ? sg_sum_pre[lane] : 0.0f);
                float inv_pre = metal::precise::rsqrt(tot_pre / float(D) + eps[0]);

                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * uint(TG) + lid;
                    if (c < uint(D)) {
                        ho[c] = T(xvals[i] * inv_pre * float(w_pre[c]));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 38. Fused Residual Add + RMSNorm: x_new = x + branch; h_out = RMS_NORM(x_new, w_pre)
        kernel_res_rmsnorm_ = mx::fast::metal_kernel(
            "llmoo_res_rmsnorm",
            {"x", "branch", "w_pre", "eps"},
            {"x_out", "h_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x; // 0..255
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr uint N_SG    = uint(TG / 32);
                constexpr int  N_READS = (D + TG - 1) / TG;
                threadgroup float sg_sums[N_SG];

                const device T* xr = x      + size_t(row) * uint(D);
                const device T* br = branch + size_t(row) * uint(D);
                device T*       xo = x_out  + size_t(row) * uint(D);
                device T*       ho = h_out  + size_t(row) * uint(D);

                float xvals[N_READS];
                float acc = 0.0f;
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * uint(TG) + lid;
                    if (c < uint(D)) {
                        T x_new = T(float(xr[c]) + float(br[c]));
                        xo[c] = x_new;
                        float xf = float(x_new);
                        xvals[i] = xf;
                        acc += xf * xf;
                    } else {
                        xvals[i] = 0.0f;
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0u) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = simd_sum((lane < N_SG) ? sg_sums[lane] : 0.0f);
                float inv_rms = metal::precise::rsqrt(total / float(D) + eps[0]);

                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * uint(TG) + lid;
                    if (c < uint(D)) {
                        ho[c] = T(xvals[i] * inv_rms * float(w_pre[c]));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        mx::eval(dummy_f16_);
    }

    // ========================================================================
    // Safetensors 目录加载器（直接兼容 oMLX / MLX-VLM 混合精度量化模型如 Qwen4-35B-A3B-oQ8e-mtp）
    // ========================================================================
    bool load_safetensors_dir(const char*     dir_path,
                              int             max_ctx,
                              ModelConfig&    out_cfg,
                              VocabData&      out_vocab,
                              TensorShapeMap& out_weight_shapes) {
        namespace fs = std::filesystem;
        reset_all();

        fs::path dir(dir_path);
        fs::path cfg_path   = dir / "config.json";
        fs::path index_path = dir / "model.safetensors.index.json";
        if (!fs::exists(cfg_path)) {
            std::fprintf(stderr, "[llmoo/mlx] Missing config.json in '%s'\n", dir_path);
            return false;
        }

        JsonValue root;
        try {
            root = JsonValue::parse_file(cfg_path.string());
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[llmoo/mlx] Failed to parse config.json: %s\n", ex.what());
            return false;
        }

        const JsonValue& tc = root.contains("text_config") ? root["text_config"] : root;
        cfg_ = ModelConfig{};
        cfg_.arch = root["model_type"].as_string();
        if (cfg_.arch.empty()) cfg_.arch = tc["model_type"].as_string();
        if (cfg_.arch == "qwen4_moe_text") cfg_.arch = "qwen4_moe";

        const int n_embd = static_cast<int>(
            tc.contains("hidden_size") ? tc["hidden_size"].as_int(2048)
                                       : (tc.contains("d_model") ? tc["d_model"].as_int(2048) : 2048));
        const int n_head = static_cast<int>(
            tc.contains("num_attention_heads") ? tc["num_attention_heads"].as_int(16)
                                               : (tc.contains("encoder_attention_heads") ? tc["encoder_attention_heads"].as_int(16)
                                                                                         : (tc.contains("num_heads") ? tc["num_heads"].as_int(16) : 16)));
        const int n_layer = static_cast<int>(
            tc.contains("num_hidden_layers") ? tc["num_hidden_layers"].as_int(40)
                                             : (tc.contains("encoder_layers") ? tc["encoder_layers"].as_int(40)
                                                                              : (tc.contains("depth") ? tc["depth"].as_int(40) : 40)));
        cfg_.set("n_embd", n_embd);
        cfg_.set("n_layer", n_layer);
        cfg_.set("n_head", n_head);
        cfg_.set("n_head_kv", static_cast<int>(tc["num_key_value_heads"].as_int(2)));
        cfg_.set("head_dim", static_cast<int>(tc["head_dim"].as_int(n_embd / std::max(1, n_head))));
        cfg_.set("n_vocab", static_cast<int>(tc["vocab_size"].as_int(248320)));
        cfg_.set("rms_eps", static_cast<float>(tc["rms_norm_eps"].as_double(1e-6)));
        cfg_.set("n_ctx", pad_up(std::max(32, max_ctx), 32));

        // Enriched standard HuggingFace keys (dense FFN, SWA/Gemma, softcap, DeepSeek MLA, Whisper, DiT)
        if (tc.contains("intermediate_size")) {
            cfg_.set("n_ff", static_cast<int>(tc["intermediate_size"].as_int()));
        } else if (tc.contains("encoder_ffn_dim")) {
            cfg_.set("n_ff", static_cast<int>(tc["encoder_ffn_dim"].as_int()));
        }
        if (tc.contains("sliding_window") && tc["sliding_window"].is_number()) {
            cfg_.set("sliding_window", static_cast<int>(tc["sliding_window"].as_int()));
        }
        if (tc.contains("rope_local_base_freq") && tc["rope_local_base_freq"].is_number()) {
            const float local_base = static_cast<float>(tc["rope_local_base_freq"].as_double());
            cfg_.set("rope_local_base_freq", local_base);
            cfg_.set("swa_rope_base", local_base);
        }
        if (tc.contains("attn_logit_softcapping") && tc["attn_logit_softcapping"].is_number()) {
            cfg_.set("attn_logit_softcapping", static_cast<float>(tc["attn_logit_softcapping"].as_double()));
        }
        if (tc.contains("final_logit_softcapping") && tc["final_logit_softcapping"].is_number()) {
            cfg_.set("final_logit_softcapping", static_cast<float>(tc["final_logit_softcapping"].as_double()));
        }
        if (tc.contains("q_lora_rank") && tc["q_lora_rank"].is_number()) {
            const int v = static_cast<int>(tc["q_lora_rank"].as_int());
            cfg_.set("q_lora_rank", v);
            cfg_.set("attention.q_lora_rank", v);
        }
        if (tc.contains("kv_lora_rank") && tc["kv_lora_rank"].is_number()) {
            const int v = static_cast<int>(tc["kv_lora_rank"].as_int());
            cfg_.set("kv_lora_rank", v);
            cfg_.set("attention.kv_lora_rank", v);
        }
        if (tc.contains("qk_nope_head_dim") && tc["qk_nope_head_dim"].is_number()) {
            const int v = static_cast<int>(tc["qk_nope_head_dim"].as_int());
            cfg_.set("qk_nope_head_dim", v);
            cfg_.set("attention.key_length_mla", v);
        }
        if (tc.contains("qk_rope_head_dim") && tc["qk_rope_head_dim"].is_number()) {
            const int v = static_cast<int>(tc["qk_rope_head_dim"].as_int());
            cfg_.set("qk_rope_head_dim", v);
            cfg_.set("rope.dimension_count", v);
        }
        if (tc.contains("v_head_dim") && tc["v_head_dim"].is_number()) {
            cfg_.set("v_head_dim", static_cast<int>(tc["v_head_dim"].as_int()));
        }
        if (tc.contains("num_mel_bins") && tc["num_mel_bins"].is_number()) {
            cfg_.set("n_mels", static_cast<int>(tc["num_mel_bins"].as_int()));
        } else if (tc.contains("n_mels") && tc["n_mels"].is_number()) {
            cfg_.set("n_mels", static_cast<int>(tc["n_mels"].as_int()));
        }
        if (tc.contains("input_dim") && tc["input_dim"].is_number()) {
            cfg_.set("input_dim", static_cast<int>(tc["input_dim"].as_int()));
        }
        if (tc.contains("patch_dim") && tc["patch_dim"].is_number()) {
            cfg_.set("patch_dim", static_cast<int>(tc["patch_dim"].as_int()));
        }
        if (tc.contains("patch_size") && tc["patch_size"].is_number()) {
            cfg_.set("patch_size", static_cast<int>(tc["patch_size"].as_int()));
        }
        if (tc.contains("in_channels") && tc["in_channels"].is_number()) {
            cfg_.set("in_channels", static_cast<int>(tc["in_channels"].as_int()));
        }
        if (tc.contains("n_routed_experts") && tc["n_routed_experts"].is_number()) {
            cfg_.set("n_experts", static_cast<int>(tc["n_routed_experts"].as_int()));
        } else if (tc.contains("num_experts") && tc["num_experts"].is_number()) {
            cfg_.set("n_experts", static_cast<int>(tc["num_experts"].as_int()));
        }
        if (tc.contains("num_experts_per_tok") && tc["num_experts_per_tok"].is_number()) {
            cfg_.set("n_experts_used", static_cast<int>(tc["num_experts_per_tok"].as_int()));
        }

        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            const auto& rp = tc["rope_parameters"];
            const float rb = static_cast<float>(rp["rope_theta"].as_double(10000000.0));
            cfg_.set("rope_base", rb);
            cfg_.set("global_rope_base", rb);
            cfg_.set("partial_rotary_factor", static_cast<float>(rp["partial_rotary_factor"].as_double(0.25)));
        } else {
            const float rb = static_cast<float>(tc["rope_theta"].as_double(10000000.0));
            cfg_.set("rope_base", rb);
            cfg_.set("global_rope_base", rb);
            cfg_.set("partial_rotary_factor", static_cast<float>(tc["partial_rotary_factor"].as_double(0.25)));
        }

        const int bos_id = static_cast<int>(tc["bos_token_id"].as_int(248044));
        const int eos_id = static_cast<int>(tc["eos_token_id"].as_int(248044));
        cfg_.set("bos_id", bos_id);
        cfg_.set("eos_id", eos_id);
        std::vector<int> eos_ids;
        if (root.contains("eos_token_id")) {
            if (root["eos_token_id"].is_array()) {
                for (const auto& v : root["eos_token_id"].as_array()) {
                    eos_ids.push_back(static_cast<int>(v.as_int()));
                }
            } else if (root["eos_token_id"].is_number()) {
                eos_ids.push_back(static_cast<int>(root["eos_token_id"].as_int()));
            }
        }
        if (eos_ids.empty()) eos_ids.push_back(eos_id);
        cfg_.set("eos_ids", eos_ids);

        cfg_.set("full_attention_interval", static_cast<int>(tc["full_attention_interval"].as_int(4)));
        if (tc["layer_types"].is_array()) {
            std::vector<std::string> ltypes;
            for (const auto& lt : tc["layer_types"].as_array()) {
                ltypes.push_back(lt.as_string());
            }
            cfg_.set("layer_types", ltypes);
        }
        cfg_.set("linear_conv_kernel_dim", static_cast<int>(tc["linear_conv_kernel_dim"].as_int(4)));
        cfg_.set("linear_num_key_heads", static_cast<int>(tc["linear_num_key_heads"].as_int(16)));
        cfg_.set("linear_key_head_dim", static_cast<int>(tc["linear_key_head_dim"].as_int(128)));
        cfg_.set("linear_num_value_heads", static_cast<int>(tc["linear_num_value_heads"].as_int(32)));
        cfg_.set("linear_value_head_dim", static_cast<int>(tc["linear_value_head_dim"].as_int(128)));

        cfg_.set("indexer_budget", static_cast<int>(tc["indexer_budget"].as_int(2048)));
        cfg_.set("indexer_compress_ratio", static_cast<int>(tc["indexer_compress_ratio"].as_int(4)));
        cfg_.set("indexer_head_dim", static_cast<int>(tc["indexer_head_dim"].as_int(128)));
        cfg_.set("indexer_n_heads", static_cast<int>(tc["indexer_n_heads"].as_int(4)));
        cfg_.set("indexer_kv_heads", static_cast<int>(tc["indexer_kv_heads"].as_int(1)));

        cfg_.set("hc_count", static_cast<int>(tc["hc_count"].as_int(4)));
        cfg_.set("hc_lowrank", static_cast<int>(tc["hc_lowrank"].as_int(256)));

        cfg_.set("num_experts", static_cast<int>(tc["num_experts"].as_int(256)));
        cfg_.set("num_experts_per_tok", static_cast<int>(tc["num_experts_per_tok"].as_int(8)));
        cfg_.set("moe_intermediate_size", static_cast<int>(tc["moe_intermediate_size"].as_int(512)));
        cfg_.set("shared_expert_intermediate_size", static_cast<int>(tc["shared_expert_intermediate_size"].as_int(512)));
        cfg_.set("norm_topk_prob", tc.contains("norm_topk_prob") ? tc["norm_topk_prob"].as_bool(true) : true);
        cfg_.set("tie_word_embeddings", tc.contains("tie_word_embeddings") ? tc["tie_word_embeddings"].as_bool(false) : false);
        cfg_.set("attn_output_gate", tc.contains("attn_output_gate") ? tc["attn_output_gate"].as_bool(true) : false);
        cfg_.set("output_gate_type", tc.contains("output_gate_type") ? tc["output_gate_type"].as_string() : std::string("sigmoid"));

        if (tc["ple_layer_ids"].is_array()) {
            std::vector<int> ple_ids;
            for (const auto& lid : tc["ple_layer_ids"].as_array()) {
                ple_ids.push_back(static_cast<int>(lid.as_int()));
            }
            cfg_.set("ple_layer_ids", ple_ids);
        }
        cfg_.set("ple_embed_dim", static_cast<int>(tc["ple_embed_dim"].as_int(n_embd)));
        cfg_.set("ple_conv_kernel_size", static_cast<int>(tc["ple_conv_kernel_size"].as_int(4)));
        cfg_.set("ngram_size", static_cast<int>(tc["ngram_size"].as_int(3)));
        cfg_.set("heads_per_ngram", static_cast<int>(tc["heads_per_ngram"].as_int(8)));
        cfg_.set("ngram_vocab_size_base", static_cast<int>(tc["ngram_vocab_size_base"].as_int(10000000)));
        cfg_.set("make_ngram_vocab_size_divisible_by", static_cast<int>(tc["make_ngram_vocab_size_divisible_by"].as_int(512)));
        cfg_.set("split_ngram_parts", static_cast<int>(tc["split_ngram_parts"].as_int(128)));
        cfg_.set("ple_seed", static_cast<int>(tc["seed"].as_int(1234)));

        out_cfg   = cfg_;
        out_vocab = VocabData{};
        out_vocab.bos_id = bos_id;
        out_vocab.eos_id = eos_id;

        const JsonValue& quant_cfg = root.contains("quantization")
                                         ? root["quantization"]
                                         : root["quantization_config"];
        const int         def_bits = static_cast<int>(quant_cfg["bits"].as_int(8));
        const int         def_gs   = static_cast<int>(quant_cfg["group_size"].as_int(64));
        const std::string def_mode = quant_cfg["mode"].is_string() ? quant_cfg["mode"].as_string() : "affine";

        // 收集 weight_map：支持 sharded index 与单文件 model.safetensors
        std::unordered_map<std::string, std::string> weight_map;
        std::vector<std::string> shard_order;
        std::unordered_set<std::string> seen_shards;

        if (fs::exists(index_path)) {
            JsonValue idx_json = JsonValue::parse_file(index_path.string());
            const auto& wm = idx_json["weight_map"].as_object();
            for (const auto& [k, v] : wm) {
                std::string sf = v.as_string();
                weight_map.emplace(k, sf);
            }
        } else if (fs::exists(dir / "model.safetensors")) {
            shard_order.push_back("model.safetensors");
        } else {
            std::fprintf(stderr, "[llmoo/mlx] No safetensors files found in '%s'\n", dir_path);
            return false;
        }

        // 初始化 PLE N-gram 查表引擎（默认开启 SSD/PageCache 按需 pread，节省 21.5 GiB GPU 显存）
        bool ple_ssd_offload = true;
        if (const char* env = std::getenv("LLMOO_PLE_SSD_OFFLOAD")) {
            ple_ssd_offload = (std::strcmp(env, "0") != 0);
        }
        const auto ple_layer_ids = cfg_.get_int_vec("ple_layer_ids");
        for (size_t pi = 0; pi < ple_layer_ids.size(); ++pi) {
            const int lidx = ple_layer_ids[pi] - 1;
            const std::string ple_prefix = "language_model.model.layers." + std::to_string(lidx) + ".ple";
            mlx_detail::Qwen4PleTable tbl;
            if (!tbl.init(dir_path, cfg_, ple_prefix, static_cast<int>(pi), weight_map, quant_cfg, ple_ssd_offload)) {
                std::fprintf(stderr, "[llmoo/mlx] Failed to initialize PLE N-gram table for layer %d\n", lidx);
                return false;
            }
            ple_prefix_to_table_[ple_prefix] = ple_tables_.size();
            ple_tables_.push_back(std::move(tbl));
        }

        // 过滤仅包含语言模型主干（以及启用 MTP 时的 mtp.* 草案头）权重的 shard，兼容 language_model.* 与 model.*
        const bool load_mtp = mtp_requested_;
        auto is_backbone_key = [load_mtp](const std::string& k) -> bool {
            if (load_mtp && starts_with(k, "mtp.")) return true;
            if (starts_with(k, "mtp.")) return false;
            if (starts_with(k, "vision_tower.") || starts_with(k, "visual.") ||
                starts_with(k, "multi_modal_projector.") || starts_with(k, "audio_tower.")) {
                return false;
            }
            if (k.find(".ngram_embedding.shards.") != std::string::npos) return false;
            return true;
        };

        if (!weight_map.empty()) {
            for (const auto& [k, sf] : weight_map) {
                if (is_backbone_key(k) && seen_shards.insert(sf).second) {
                    shard_order.push_back(sf);
                }
            }
            std::sort(shard_order.begin(), shard_order.end());
        }

        std::fprintf(stderr, "[llmoo/mlx] Loading %s from %zu/%zu safetensors shards (PLE SSD offload=%s, MTP=%s)...\n",
                    cfg_.arch.c_str(), shard_order.size(),
                    std::max(shard_order.size(), seen_shards.size()),
                    ple_ssd_offload ? "ON" : "OFF",
                    load_mtp ? "ON" : "OFF");

        out_weight_shapes.clear();
        for (const auto& shard_file : shard_order) {
            std::string full_path = (dir / shard_file).string();
            mx::SafetensorsLoad loaded;
            try {
                loaded = mx::load_safetensors(full_path);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[llmoo/mlx] mx::load_safetensors failed on %s: %s\n",
                             full_path.c_str(), ex.what());
                return false;
            }

            auto& tensors = loaded.first;
            std::vector<mx::array> shard_eval;

            for (const auto& [tname, arr] : tensors) {
                if (!is_backbone_key(tname)) continue;
                if (ends_with(tname, ".scales") || ends_with(tname, ".biases")) continue;

                std::string base = strip_weight_suffix(tname);
                auto sit = tensors.find(base + ".scales");
                auto bit = tensors.find(base + ".biases");
                if (sit != tensors.end() && bit != tensors.end()) {
                    int bits = def_bits;
                    int gs   = def_gs;
                    std::string mode = def_mode;
                    if (quant_cfg.contains(base) && quant_cfg[base].is_object()) {
                        const auto& tq = quant_cfg[base];
                        bits = static_cast<int>(tq["bits"].as_int(bits));
                        gs   = static_cast<int>(tq["group_size"].as_int(gs));
                        if (tq["mode"].is_string()) mode = tq["mode"].as_string();
                    }
                    const int nd = arr.ndim();
                    const int out_f = static_cast<int>(arr.shape(nd - 2));
                    const int in_f  = static_cast<int>(sit->second.shape(nd - 1)) * gs;

                    mx::array qw_w = arr;
                    mx::array qw_s = sit->second;
                    mx::array qw_b = bit->second;
                    // Qwen3.5 attn_output_gate: q_proj stores [n_head, 2, head_dim] interleaved per head;
                    // de-interleave axis 0 -> [2, n_head, head_dim] so slice(0, q_dim)=q, slice(q_dim, q_dim)=gate.
                    if (nd == 2 && cfg_.get_bool("attn_output_gate", false) &&
                        ends_with(tname, "self_attn.q_proj.weight")) {
                        const int nh = cfg_.get_int("n_head", 0);
                        const int hd = cfg_.get_int("head_dim", 0);
                        if (nh > 0 && hd > 0 && out_f == 2 * nh * hd) {
                            auto deinterleave = [&](const mx::array& m) {
                                int cols = m.shape(1);
                                return mx::reshape(
                                    mx::transpose(mx::reshape(m, {nh, 2, hd, cols}), {1, 0, 2, 3}),
                                    {out_f, cols});
                            };
                            qw_w = deinterleave(qw_w);
                            qw_s = deinterleave(qw_s);
                            qw_b = deinterleave(qw_b);
                        }
                    }

                    QuantWeight qw{
                        std::move(qw_w),
                        std::move(qw_s),
                        std::move(qw_b),
                        gs,
                        bits,
                        out_f,
                        in_f,
                        mode
                    };
                    shard_eval.push_back(qw.w);
                    shard_eval.push_back(qw.scales);
                    shard_eval.push_back(qw.biases);
                    const DType qdt = (qw.bits <= 4) ? DType::Q4_0 : (qw.bits <= 6 ? DType::Q6_K : DType::Q8_0);
                    const size_t qbytes = qw.w.nbytes() + qw.scales.nbytes() + qw.biases.nbytes();
                    std::vector<int64_t> qdims = (nd == 3)
                        ? std::vector<int64_t>{in_f, out_f, static_cast<int64_t>(arr.shape(0))}
                        : std::vector<int64_t>{in_f, out_f};
                    out_weight_shapes[tname] = TensorShape{std::move(qdims), qdt, qbytes};
                    qweights_.emplace(tname, std::move(qw));
                } else {
                    dense_weights_.emplace(tname, arr);
                    shard_eval.push_back(arr);
                    const DType ddt = (arr.dtype() == mx::bfloat16) ? DType::BF16
                                    : (arr.dtype() == mx::float16 ? DType::F16 : DType::F32);
                    if (arr.ndim() == 2) {
                        out_weight_shapes[tname] = TensorShape{{arr.shape(1), arr.shape(0)}, ddt, arr.nbytes()};
                    } else if (arr.ndim() == 1) {
                        out_weight_shapes[tname] = TensorShape{{arr.shape(0)}, ddt, arr.nbytes()};
                    } else if (arr.ndim() == 3) {
                        out_weight_shapes[tname] = TensorShape{{arr.shape(2), arr.shape(1), arr.shape(0)}, ddt, arr.nbytes()};
                    }
                }
            }
            if (!shard_eval.empty()) mx::eval(shard_eval);
        }

        // 自动检测零中心 RMSNorm 权重（原生 HF Qwen3.5/Gemma 权重均值靠近 0 需 +1；mlx-community 已在 sanitize 中预加 1）
        if (const mx::array* ln0 = try_lookup_dense_raw("language_model.model.layers.0.input_layernorm.weight")) {
            mx::array m = mx::mean(mx::astype(*ln0, mx::float32));
            mx::eval(m);
            cfg_.set("rms_norm_add_one", m.item<float>() < 0.5f);
        } else if (const mx::array* ln0_m = try_lookup_dense_raw("model.layers.0.input_layernorm.weight")) {
            mx::array m = mx::mean(mx::astype(*ln0_m, mx::float32));
            mx::eval(m);
            cfg_.set("rms_norm_add_one", m.item<float>() < 0.5f);
        }
        out_cfg = cfg_;

        is_quantized_llm_ = !qweights_.empty();
        std::fprintf(stderr, "[llmoo/mlx] Loaded %zu quantized + %zu dense backbone tensors.\n",
                    qweights_.size(), dense_weights_.size());
        return true;
    }

    const QuantWeight* lookup_quant(const std::string& name) const {
        auto it = qweights_.find(name);
        if (it != qweights_.end()) return &it->second;
        if (name == "output.weight") {
            auto emb = qweights_.find("token_embd.weight");
            if (emb != qweights_.end()) return &emb->second;
        }
        return nullptr;
    }

    const NativeGgufWeight* lookup_gguf(const std::string& name) const {
        auto it = gguf_weights_.find(name);
        if (it != gguf_weights_.end()) return &it->second;
        if (name == "output.weight") {
            auto emb = gguf_weights_.find("token_embd.weight");
            if (emb != gguf_weights_.end()) return &emb->second;
        }
        return nullptr;
    }

    mx::array apply_gguf_embed(const NativeGgufWeight& gw, const mx::array& ids) const {
        mx::array ids_i32 = (ids.dtype() == mx::int32) ? ids : mx::astype(ids, mx::int32);
        const int n_tok = static_cast<int>(ids_i32.size());
        const int K     = gw.in_features;
        const int tx    = K / 8;
        const int tg_x  = 32;
        const int grid_x = ((tx + tg_x - 1) / tg_x) * tg_x;
        mx::Shape out_sh = ids_i32.shape();
        out_sh.push_back(K);
        mx::array flat = kernel_gguf_embed_(
            {mx::reshape(ids_i32, {n_tok}), gw.buf0, gw.buf1, gw.buf2},
            {{n_tok, K}},
            {mx::float16},
            {grid_x, n_tok, 1},
            {tg_x, 1, 1},
            {{"FMT", gw.fmt}, {"K", K}},
            std::nullopt, false, {})[0];
        return (out_sh.size() == 2) ? flat : mx::reshape(flat, out_sh);
    }

    mx::array dequant_gguf_f16(const NativeGgufWeight& gw, int row_off = 0, int row_cnt = -1) const {
        const int N = (row_cnt > 0) ? row_cnt : (gw.out_features - row_off);
        const int K = gw.in_features;
#if LLMOO_MLX_DIRECT_METAL
        const uint32_t n_g8    = static_cast<uint32_t>(K >> 3);
        const uint32_t k_tiles = (N <= 2048 && n_g8 >= 256u) ? 4u : 1u;
        FdDequantParams dp{
            static_cast<uint32_t>(gw.fmt),
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(K),
            static_cast<uint32_t>(row_off),
            k_tiles,
            0u
        };
        return mx::array::make_arrays(
            {{N, K}},
            {mx::float16},
            std::make_shared<LlmooGgufDequantPrimitive>(mx::default_stream(mx::Device::gpu), dp),
            {gw.buf0, gw.buf1, gw.buf2})[0];
#else
        const int tx = K / 8;
        const int tg_x = 32;
        const int grid_x = ((tx + tg_x - 1) / tg_x) * tg_x;
        return kernel_gguf_dequant_f16_(
            {gw.buf0, gw.buf1, gw.buf2},
            {{N, K}},
            {mx::float16},
            {grid_x, N, 1},
            {tg_x, 1, 1},
            {{"FMT", gw.fmt}, {"K", K}, {"ROW_OFF", row_off}},
            std::nullopt, false, {})[0];
#endif
    }

    mx::array apply_gguf_linear(const NativeGgufWeight& gw,
                                const mx::array&        x,
                                const mx::array*        bias = nullptr) const {
        const int K = gw.in_features;
        const int N = gw.out_features;
        const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
        mx::array x16 = (x.dtype() == mx::float16) ? x : mx::astype(x, mx::float16);

        mx::Shape out_sh = x.shape();
        out_sh.back() = N;

        if (M == 1) {
            const bool has_bias = (bias != nullptr);
            mx::array b_arg = has_bias
                                  ? ((bias->dtype() == mx::float16) ? *bias : mx::astype(*bias, mx::float16))
                                  : dummy_f16_;
            const int nr0  = (N <= 2048) ? 2 : 4;
            const int n_sg = 2;
            const int rows_per_tg = nr0 * n_sg;
            const int n_tg = (N + rows_per_tg - 1) / rows_per_tg;
            mx::array y = gguf_fmt_is_32(gw.fmt)
                ? kernel_gguf_gemv_32_(
                      {x16, gw.buf0, gw.buf1, gw.buf2, b_arg},
                      {out_sh},
                      {mx::float16},
                      {n_sg * 32, n_tg, 1},
                      {n_sg * 32, 1, 1},
                      {{"FMT", gw.fmt}, {"K", K}, {"N", N}, {"NR0", nr0}, {"N_SG", n_sg}, {"HAS_BIAS", has_bias}},
                      std::nullopt, false, {})[0]
                : kernel_gguf_gemv_256_(
                      {x16, gw.buf0, gw.buf1, b_arg},
                      {out_sh},
                      {mx::float16},
                      {n_sg * 32, n_tg, 1},
                      {n_sg * 32, 1, 1},
                      {{"FMT", gw.fmt}, {"K", K}, {"N", N}, {"NR0", nr0}, {"N_SG", n_sg}, {"HAS_BIAS", has_bias}},
                      std::nullopt, false, {})[0];
            return y;
        }

        // Prefill / Batch (M > 1): Native Apple M5 Metal 4.0 NAX quantized matmul or dequant+Steel GEMM
#if LLMOO_MLX_DIRECT_METAL
        if (M > 1 && sched_.prefill_variant != 2 && (K % 64 == 0) && mx::metal::is_nax_available()) {
            if (!x16.flags().row_contiguous) x16 = mx::copy(x16);
            const bool has_bias = (bias != nullptr);
            mx::array b_arg = has_bias
                                  ? ((bias->dtype() == mx::float16) ? *bias : mx::astype(*bias, mx::float16))
                                  : dummy_f16_;
            if (!b_arg.flags().row_contiguous) b_arg = mx::copy(b_arg);
            FdQmmParams qp{
                static_cast<uint32_t>(gw.fmt),
                static_cast<uint32_t>(M),
                static_cast<uint32_t>(N),
                static_cast<uint32_t>(K),
                has_bias ? 1u : 0u,
                sched_.qmm_bm128_override
            };
            return mx::array::make_arrays(
                {out_sh},
                {mx::float16},
                std::make_shared<LlmooGgufQmmPrimitive>(
                    mx::default_stream(mx::Device::gpu), qp, sched_.qmm_splitk_override),
                {x16, gw.buf0, gw.buf1, gw.buf2, b_arg})[0];
        }
#endif
        const size_t f16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * 2u;
        mx::array y = mx::array(0.0f);
        if (f16_bytes <= (128u << 20)) {
            mx::array w16 = dequant_gguf_f16(gw);
            y = mx::matmul(x16, mx::transpose(w16));
        } else {
            const int chunk_rows = std::max(1024, static_cast<int>((64u << 20) / (static_cast<size_t>(K) * 2u)));
            std::vector<mx::array> parts;
            for (int r0 = 0; r0 < N; r0 += chunk_rows) {
                const int rc = std::min(chunk_rows, N - r0);
                mx::array w16 = dequant_gguf_f16(gw, r0, rc);
                parts.push_back(mx::matmul(x16, mx::transpose(w16)));
            }
            y = mx::concatenate(parts, -1);
        }
        if (bias) {
            mx::array b16 = (bias->dtype() == mx::float16) ? *bias : mx::astype(*bias, mx::float16);
            y = mx::add(y, b16);
        }
        return y;
    }

    mx::array apply_gguf_gateup(const FusedGgufGateUp& fg, const mx::array& x) const {
        const int K = fg.gate_w->in_features;
        const int N = fg.gate_w->out_features;
        const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
        mx::array x16 = (x.dtype() == mx::float16) ? x : mx::astype(x, mx::float16);

        if (M == 1 && !fg.gate_b && !fg.up_b) {
            mx::Shape out_sh = x.shape();
            out_sh.back() = N;
            const int n_sg = 2;
            const int rows_per_tg = 2 * n_sg;
            const int n_tg = (N + rows_per_tg - 1) / rows_per_tg;
            if (gguf_fmt_is_32(fg.gate_w->fmt)) {
                return kernel_gguf_gateup_32_(
                    {x16,
                     fg.gate_w->buf0, fg.gate_w->buf1, fg.gate_w->buf2,
                     fg.up_w->buf0,   fg.up_w->buf1,   fg.up_w->buf2},
                    {out_sh},
                    {mx::float16},
                    {n_sg * 32, n_tg, 1},
                    {n_sg * 32, 1, 1},
                    {{"FMT", fg.gate_w->fmt}, {"K", K}, {"N", N}, {"N_SG", n_sg}, {"ACT_MODE", fg.act_mode}},
                    std::nullopt, false, {})[0];
            }
            return kernel_gguf_gateup_256_(
                {x16,
                 fg.gate_w->buf0, fg.gate_w->buf1,
                 fg.up_w->buf0,   fg.up_w->buf1},
                {out_sh},
                {mx::float16},
                {n_sg * 32, n_tg, 1},
                {n_sg * 32, 1, 1},
                {{"FMT", fg.gate_w->fmt}, {"K", K}, {"N", N}, {"N_SG", n_sg}, {"ACT_MODE", fg.act_mode}},
                std::nullopt, false, {})[0];
        }

        // Prefill (M > 1): Fused Gate + Up + GeGLU/SwiGLU Native Apple M5 Metal 4.0 NAX QMM!
        // Loads X once for both Gate & Up, applies activation directly in registers, writes [M, N] FP16 once!
#if LLMOO_MLX_DIRECT_METAL
        if (M > 1 && sched_.prefill_fuse_gate_up && sched_.prefill_variant != 2 &&
            (K % 64 == 0) &&
            fg.gate_w->fmt == fg.up_w->fmt &&
            mx::metal::is_nax_available()) {
            mx::Shape out_sh = x.shape();
            out_sh.back() = N;
            if (!x16.flags().row_contiguous) x16 = mx::copy(x16);
            const bool has_gb = (fg.gate_b != nullptr);
            const bool has_ub = (fg.up_b != nullptr);
            mx::array gb_arg = has_gb
                                   ? ((fg.gate_b->dtype() == mx::float16) ? *fg.gate_b : mx::astype(*fg.gate_b, mx::float16))
                                   : dummy_f16_;
            mx::array ub_arg = has_ub
                                   ? ((fg.up_b->dtype() == mx::float16) ? *fg.up_b : mx::astype(*fg.up_b, mx::float16))
                                   : dummy_f16_;
            if (!gb_arg.flags().row_contiguous) gb_arg = mx::copy(gb_arg);
            if (!ub_arg.flags().row_contiguous) ub_arg = mx::copy(ub_arg);
            FdGateUpQmmParams gup{
                static_cast<uint32_t>(fg.gate_w->fmt),
                static_cast<uint32_t>(M),
                static_cast<uint32_t>(N),
                static_cast<uint32_t>(K),
                static_cast<uint32_t>(fg.act_mode),
                (has_gb ? 1u : 0u) | (has_ub ? 2u : 0u)
            };
            return mx::array::make_arrays(
                {out_sh},
                {mx::float16},
                std::make_shared<LlmooGgufGateUpQmmPrimitive>(
                    mx::default_stream(mx::Device::gpu), gup, sched_.qmm_bm128_override),
                {x16,
                 fg.gate_w->buf0, fg.gate_w->buf1, fg.gate_w->buf2,
                 fg.up_w->buf0,   fg.up_w->buf1,   fg.up_w->buf2,
                 gb_arg, ub_arg})[0];
        }
#endif

        // Fallback Prefill (non-NAX / non-64-aligned K)
        mx::array g = apply_gguf_linear(*fg.gate_w, x16, fg.gate_b);
        mx::array u = apply_gguf_linear(*fg.up_w,   x16, fg.up_b);
        return (fg.act_mode == 1) ? compiled_geglu_({g, u})[0] : compiled_swiglu_({g, u})[0];
    }

    std::vector<mx::array> apply_gguf_qkv(const FusedGgufQKV& fq, const mx::array& x) const {
        const int K = fq.merged_w.in_features;
        const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
        mx::array x16 = (x.dtype() == mx::float16) ? x : mx::astype(x, mx::float16);

        if (M == 1 && (fq.homogeneous || (fq.het_q50_q80 && ((fq.n_q + fq.n_k) % 2 == 0))) && gguf_fmt_is_32(fq.merged_w.fmt)) {
            const int n_tot = fq.n_q + fq.n_k + fq.n_v;
            const int n_sg  = 2;
            const int rows_per_tg = 2 * n_sg;
            const int n_tg  = (n_tot + rows_per_tg - 1) / rows_per_tg;
            const bool has_bias = fq.merged_bias.has_value();
            mx::array b_arg = has_bias ? *fq.merged_bias : dummy_f16_;
            mx::Shape q_sh = x.shape(); q_sh.back() = fq.n_q;
            mx::Shape k_sh = x.shape(); k_sh.back() = fq.n_k;
            mx::Shape v_sh = x.shape(); v_sh.back() = fq.n_v;
            const mx::array& v0 = fq.het_q50_q80 ? fq.v_w->buf0 : fq.merged_w.buf0;
            const mx::array& v1 = fq.het_q50_q80 ? fq.v_w->buf1 : fq.merged_w.buf1;
            return kernel_gguf_qkv_32_(
                {x16, fq.merged_w.buf0, fq.merged_w.buf1, fq.merged_w.buf2, v0, v1, b_arg},
                {q_sh, k_sh, v_sh},
                {mx::float16, mx::float16, mx::float16},
                {n_sg * 32, n_tg, 1},
                {n_sg * 32, 1, 1},
                {{"FMT", fq.merged_w.fmt}, {"HET_Q50_Q80", fq.het_q50_q80},
                 {"K", K}, {"N_Q", fq.n_q}, {"N_K", fq.n_k}, {"N_V", fq.n_v},
                 {"N_SG", n_sg}, {"HAS_BIAS", has_bias}},
                std::nullopt, false, {});
        }

        // Prefill (M > 1): Fused Homogeneous & Heterogeneous (Q5_0 Q/K + Q8_0 V) QKV NAX QMM!
        // Single launch writing Q, K, V directly with zero mx::split!
#if LLMOO_MLX_DIRECT_METAL
        if (M > 1 && sched_.prefill_fuse_qkv && sched_.prefill_variant != 2 &&
            (K % 64 == 0) &&
            (fq.homogeneous || fq.het_q50_q80) &&
            (fq.n_q % 32 == 0) && (fq.n_k % 32 == 0) && (fq.n_v % 32 == 0) &&
            mx::metal::is_nax_available()) {
            if (!x16.flags().row_contiguous) x16 = mx::copy(x16);
            const bool has_bias = fq.merged_bias.has_value();
            mx::array b_arg = has_bias ? *fq.merged_bias : dummy_f16_;
            if (!b_arg.flags().row_contiguous) b_arg = mx::copy(b_arg);
            mx::Shape q_sh = x.shape(); q_sh.back() = fq.n_q;
            mx::Shape k_sh = x.shape(); k_sh.back() = fq.n_k;
            mx::Shape v_sh = x.shape(); v_sh.back() = fq.n_v;
            const mx::array& v0 = fq.het_q50_q80 ? fq.v_w->buf0 : fq.merged_w.buf0;
            const mx::array& v1 = fq.het_q50_q80 ? fq.v_w->buf1 : fq.merged_w.buf1;
            FdQkvQmmParams qp{
                static_cast<uint32_t>(fq.merged_w.fmt),
                static_cast<uint32_t>(M),
                static_cast<uint32_t>(K),
                static_cast<uint32_t>(fq.n_q),
                static_cast<uint32_t>(fq.n_k),
                static_cast<uint32_t>(fq.n_v),
                fq.het_q50_q80 ? 1u : 0u,
                has_bias ? 1u : 0u
            };
            return mx::array::make_arrays(
                {q_sh, k_sh, v_sh},
                {mx::float16, mx::float16, mx::float16},
                std::make_shared<LlmooGgufQkvQmmPrimitive>(
                    mx::default_stream(mx::Device::gpu), qp, sched_.qmm_bm128_override),
                {x16, fq.merged_w.buf0, fq.merged_w.buf1, fq.merged_w.buf2, v0, v1, b_arg});
        }
#endif

        if (fq.homogeneous) {
            mx::array merged = apply_gguf_linear(fq.merged_w, x16, fq.merged_bias ? &(*fq.merged_bias) : nullptr);
            return mx::split(merged, {fq.n_q, fq.n_q + fq.n_k}, -1);
        }
        mx::array qk = apply_gguf_linear(fq.merged_w, x16, nullptr);
        auto parts = mx::split(qk, mx::Shape{fq.n_q}, -1);
        mx::array q = fq.q_b ? mx::add(parts[0], *fq.q_b) : std::move(parts[0]);
        mx::array k = fq.k_b ? mx::add(parts[1], *fq.k_b) : std::move(parts[1]);
        mx::array v = apply_gguf_linear(*fq.v_w, x16, fq.v_b);
        return {std::move(q), std::move(k), std::move(v)};
    }

    mx::array apply_gguf_lmhead_argmax(const NativeGgufWeight& gw,
                                       const mx::array&        x,
                                       const mx::array*        bias = nullptr) const {
        const int K = gw.in_features;
        const int N = gw.out_features;
        mx::array x16 = (x.dtype() == mx::float16) ? x : mx::astype(x, mx::float16);
        const bool has_bias = (bias != nullptr);
        mx::array b_arg = has_bias
                              ? ((bias->dtype() == mx::float16) ? *bias : mx::astype(*bias, mx::float16))
                              : dummy_f16_;
        const int n_sg = 4;
        const int rows_per_tg = (N >= 16384) ? 128 : 16;
        const int n_tg = (N + rows_per_tg - 1) / rows_per_tg;
        auto stage1 = gguf_fmt_is_32(gw.fmt)
            ? kernel_gguf_lmhead_argmax_32_(
                  {x16, gw.buf0, gw.buf1, gw.buf2, b_arg},
                  {{n_tg}, {n_tg}},
                  {mx::float32, mx::uint32},
                  {n_sg * 32, n_tg, 1},
                  {n_sg * 32, 1, 1},
                  {{"FMT", gw.fmt}, {"K", K}, {"N", N}, {"N_SG", n_sg},
                   {"ROWS_PER_TG", rows_per_tg}, {"HAS_BIAS", has_bias}},
                  std::nullopt, false, {})
            : kernel_gguf_lmhead_argmax_256_(
                  {x16, gw.buf0, gw.buf1, b_arg},
                  {{n_tg}, {n_tg}},
                  {mx::float32, mx::uint32},
                  {n_sg * 32, n_tg, 1},
                  {n_sg * 32, 1, 1},
                  {{"FMT", gw.fmt}, {"K", K}, {"N", N}, {"N_SG", n_sg},
                   {"ROWS_PER_TG", rows_per_tg}, {"HAS_BIAS", has_bias}},
                  std::nullopt, false, {});
        return kernel_argmax_final_(
            {stage1[0], stage1[1]},
            {{1}},
            {mx::int32},
            {256, 1, 1},
            {256, 1, 1},
            {{"N_PART", n_tg}},
            std::nullopt, false, {})[0];
    }

    std::vector<mx::array> run_postnorm_res_prenorm(const mx::array& x,
                                                    const mx::array& branch,
                                                    const mx::array& w_post,
                                                    const mx::array& w_pre,
                                                    const mx::array& eps_a,
                                                    float            eps_val = 1e-6f) const {
        const int D = x.shape(-1);
        const int n_rows = static_cast<int>(x.size() / static_cast<size_t>(D));
        mx::array br_c = (branch.dtype() == x.dtype()) ? branch : mx::astype(branch, x.dtype());
        mx::array wp_c = (w_post.dtype() == x.dtype()) ? w_post : mx::astype(w_post, x.dtype());
        mx::array wn_c = (w_pre.dtype()  == x.dtype()) ? w_pre  : mx::astype(w_pre,  x.dtype());
#if LLMOO_MLX_DIRECT_METAL
        if (x.dtype() == mx::float16 && n_rows > 0 && D > 0) {
            mx::array x_c = x.flags().row_contiguous ? x : mx::copy(x);
            if (!br_c.flags().row_contiguous) br_c = mx::copy(br_c);
            if (!wp_c.flags().row_contiguous) wp_c = mx::copy(wp_c);
            if (!wn_c.flags().row_contiguous) wn_c = mx::copy(wn_c);
            FdBatchNormParams np{
                static_cast<uint32_t>(D), static_cast<uint32_t>(n_rows), eps_val, 0u
            };
            return mx::array::make_arrays(
                {x.shape(), x.shape()},
                {mx::float16, mx::float16},
                std::make_shared<LlmooBatchNormPrimitive>(mx::default_stream(mx::Device::gpu), np, true),
                {x_c, br_c, wp_c, wn_c});
        }
#endif
        const int tg = 256;
        return kernel_postnorm_res_prenorm_(
            {x, br_c, wp_c, wn_c, eps_a},
            {x.shape(), x.shape()},
            {x.dtype(), x.dtype()},
            {tg, n_rows, 1},
            {tg, 1, 1},
            {{"T", x.dtype()}, {"D", D}, {"TG", tg}},
            std::nullopt, false, {});
    }

    std::vector<mx::array> run_res_rmsnorm(const mx::array& x,
                                           const mx::array& branch,
                                           const mx::array& w_pre,
                                           const mx::array& eps_a,
                                           float            eps_val = 1e-6f) const {
        const int D = x.shape(-1);
        const int n_rows = static_cast<int>(x.size() / static_cast<size_t>(D));
        mx::array br_c = (branch.dtype() == x.dtype()) ? branch : mx::astype(branch, x.dtype());
        mx::array wn_c = (w_pre.dtype()  == x.dtype()) ? w_pre  : mx::astype(w_pre,  x.dtype());
#if LLMOO_MLX_DIRECT_METAL
        if (x.dtype() == mx::float16 && n_rows > 0 && D > 0) {
            mx::array x_c = x.flags().row_contiguous ? x : mx::copy(x);
            if (!br_c.flags().row_contiguous) br_c = mx::copy(br_c);
            if (!wn_c.flags().row_contiguous) wn_c = mx::copy(wn_c);
            FdBatchNormParams np{
                static_cast<uint32_t>(D), static_cast<uint32_t>(n_rows), eps_val, 0u
            };
            return mx::array::make_arrays(
                {x.shape(), x.shape()},
                {mx::float16, mx::float16},
                std::make_shared<LlmooBatchNormPrimitive>(mx::default_stream(mx::Device::gpu), np, false),
                {x_c, br_c, wn_c});
        }
#endif
        const int tg = 256;
        return kernel_res_rmsnorm_(
            {x, br_c, wn_c, eps_a},
            {x.shape(), x.shape()},
            {x.dtype(), x.dtype()},
            {tg, n_rows, 1},
            {tg, 1, 1},
            {{"T", x.dtype()}, {"D", D}, {"TG", tg}},
            std::nullopt, false, {});
    }

    std::pair<mx::array, mx::array> update_paired_kv(PairedKvBank& pb,
                                                     int           layer_idx,
                                                     mx::array     kv_new, // [2, n_kv, L, hd]
                                                     int           n_tokens,
                                                     int           n_past) {
        const size_t l = static_cast<size_t>(pb.k_bank->spec.per_layer ? layer_idx : 0);
        if (kv_new.dtype() != pb.dtype) kv_new = mx::astype(kv_new, pb.dtype);

        if (pb.is_ring) {
            const int rlen = std::max(1, pb.max_len);
            if (n_tokens == 1) {
                const int pos = n_past % rlen;
                pb.layers[l] = mx::slice_update(pb.layers[l], kv_new,
                                                {0, 0, pos, 0},
                                                {2, pb.n_head_kv, pos + 1, pb.head_dim});
            } else {
                int written = 0;
                while (written < n_tokens) {
                    const int pos   = (n_past + written) % rlen;
                    const int chunk = std::min(n_tokens - written, rlen - pos);
                    mx::array sub   = (written == 0 && chunk == n_tokens)
                                          ? kv_new
                                          : mx::slice(kv_new, {0, 0, written, 0}, {2, pb.n_head_kv, written + chunk, pb.head_dim});
                    pb.layers[l] = mx::slice_update(pb.layers[l], sub,
                                                    {0, 0, pos, 0},
                                                    {2, pb.n_head_kv, pos + chunk, pb.head_dim});
                    written += chunk;
                }
            }
            return {
                mx::slice(pb.layers[l], {0, 0, 0, 0}, {1, pb.n_head_kv, rlen, pb.head_dim}),
                mx::slice(pb.layers[l], {1, 0, 0, 0}, {2, pb.n_head_kv, rlen, pb.head_dim})
            };
        }

        const int new_len = n_past + n_tokens;
        if (n_past == 0) {
            if (pb.max_len > new_len) {
                const int target_cap = std::min(pb.max_len, std::max(pad_up(new_len, 256), 256));
                pb.layers[l] = mx::zeros({2, pb.n_head_kv, target_cap, pb.head_dim}, pb.dtype);
                pb.layer_capacity[l] = target_cap;
                pb.layers[l] = mx::slice_update(pb.layers[l], kv_new,
                                                {0, 0, 0, 0},
                                                {2, pb.n_head_kv, new_len, pb.head_dim});
                return {
                    mx::slice(pb.layers[l], {0, 0, 0, 0}, {1, pb.n_head_kv, new_len, pb.head_dim}),
                    mx::slice(pb.layers[l], {1, 0, 0, 0}, {2, pb.n_head_kv, new_len, pb.head_dim})
                };
            }
            pb.layers[l]         = std::move(kv_new);
            pb.layer_capacity[l] = new_len;
            return {
                mx::slice(pb.layers[l], {0, 0, 0, 0}, {1, pb.n_head_kv, new_len, pb.head_dim}),
                mx::slice(pb.layers[l], {1, 0, 0, 0}, {2, pb.n_head_kv, new_len, pb.head_dim})
            };
        }
        if (new_len > pb.layer_capacity[l]) {
            const int target_cap = std::min(pb.max_len, pad_up(new_len, 256));
            const int grow       = target_cap - pb.layer_capacity[l];
            if (grow > 0) {
                mx::array pad = mx::zeros({2, pb.n_head_kv, grow, pb.head_dim}, pb.dtype);
                pb.layers[l]  = (pb.layer_capacity[l] > 0)
                                    ? mx::concatenate({pb.layers[l], pad}, 2)
                                    : pad;
                pb.layer_capacity[l] = target_cap;
            }
        }
        pb.layers[l] = mx::slice_update(pb.layers[l], kv_new,
                                        {0, 0, n_past, 0},
                                        {2, pb.n_head_kv, new_len, pb.head_dim});
        return {
            mx::slice(pb.layers[l], {0, 0, 0, 0}, {1, pb.n_head_kv, new_len, pb.head_dim}),
            mx::slice(pb.layers[l], {1, 0, 0, 0}, {2, pb.n_head_kv, new_len, pb.head_dim})
        };
    }

    void sync_paired_kv_to_banks() {
        for (auto& pb : paired_kv_banks_) {
            for (size_t l = 0; l < pb.layers.size(); ++l) {
                const int cap = pb.layers[l].shape(2);
                pb.k_bank->layers[l]         = mx::slice(pb.layers[l], {0, 0, 0, 0}, {1, pb.n_head_kv, cap, pb.head_dim});
                pb.v_bank->layers[l]         = mx::slice(pb.layers[l], {1, 0, 0, 0}, {2, pb.n_head_kv, cap, pb.head_dim});
                pb.k_bank->layer_capacity[l] = cap;
                pb.v_bank->layer_capacity[l] = cap;
            }
        }
    }

    void sync_banks_to_paired_kv() {
        std::vector<mx::array> to_eval;
        for (auto& pb : paired_kv_banks_) {
            for (size_t l = 0; l < pb.layers.size(); ++l) {
                pb.layers[l] = mx::concatenate({pb.k_bank->layers[l], pb.v_bank->layers[l]}, 0);
                pb.layer_capacity[l] = pb.layers[l].shape(2);
                to_eval.push_back(pb.layers[l]);
            }
        }
        if (!to_eval.empty()) mx::eval(to_eval);
    }

    const mx::array* try_lookup_dense(const std::string& name, const ExecCtx& c) const {
        if (c.param_override) {
            auto oit = c.param_override->find(name);
            if (oit != c.param_override->end()) return &oit->second;
        }
        return try_lookup_dense_raw(name);
    }

    const mx::array* try_lookup_dense_raw(const std::string& name) const {
        auto it = dense_weights_.find(name);
        if (it != dense_weights_.end()) return &it->second;
        if (name == "output.weight") {
            auto emb = dense_weights_.find("token_embd.weight");
            if (emb != dense_weights_.end()) return &emb->second;
        }
        return nullptr;
    }

    const mx::array& lookup_dense(const std::string& name, const ExecCtx& c) const {
        return *try_lookup_dense(name, c);
    }

    LinearRef make_linear_ref(const std::string& weight_name, const std::string& bias_name = "") const {
        LinearRef ref;
        ref.qw = lookup_quant(weight_name);
        if (!ref.qw) ref.dw = try_lookup_dense_raw(weight_name);
        if (!bias_name.empty()) ref.bias = try_lookup_dense_raw(bias_name);
        return ref;
    }

    // 尝试将多个共享同一输入的投影融合为单次 quantized_matmul（支持整除倍混合 group_size 无损 repeat 对齐，融合后立刻释放原分片避免显存翻倍）
    FusedProj build_fused_proj(const std::vector<std::string>& weight_names,
                               std::vector<mx::array>&         /*to_eval*/) {
        FusedProj fp;
        fp.fallback.reserve(weight_names.size());
        bool can_fuse = (weight_names.size() >= 2);
        const QuantWeight* first = nullptr;
        int min_gs = 0;
        for (const auto& wn : weight_names) {
            LinearRef ref = make_linear_ref(wn);
            fp.fallback.push_back(ref);
            if (!ref.qw || ref.qw->w.ndim() != 2 || ref.qw->group_size <= 0) {
                can_fuse = false;
            } else if (!first) {
                first  = ref.qw;
                min_gs = ref.qw->group_size;
            } else if (ref.qw->bits != first->bits ||
                       ref.qw->mode != first->mode ||
                       ref.qw->in_features != first->in_features) {
                can_fuse = false;
            } else {
                min_gs = std::min(min_gs, ref.qw->group_size);
            }
        }
        if (can_fuse && first) {
            for (const auto& ref : fp.fallback) {
                if (ref.qw->group_size % min_gs != 0) {
                    can_fuse = false;
                    break;
                }
            }
        }
        if (can_fuse && first) {
            std::vector<mx::array> ws, ss, bs;
            int offset = 0;
            for (size_t i = 0; i < fp.fallback.size(); ++i) {
                const QuantWeight* q = fp.fallback[i].qw;
                ws.push_back(q->w);
                if (q->group_size == min_gs) {
                    ss.push_back(q->scales);
                    bs.push_back(q->biases);
                } else {
                    const int rep = q->group_size / min_gs;
                    ss.push_back(mx::repeat(q->scales, rep, -1));
                    bs.push_back(mx::repeat(q->biases, rep, -1));
                }
                offset += q->out_features;
                if (i + 1 < fp.fallback.size()) fp.split_indices.push_back(offset);
            }
            mx::array fw = mx::concatenate(ws, 0);
            mx::array fs = mx::concatenate(ss, 0);
            mx::array fb = mx::concatenate(bs, 0);
            mx::eval({fw, fs, fb});
            const int gs = min_gs;
            const int bits = first->bits;
            const int in_f = first->in_features;
            const std::string mode = first->mode;
            fp.fused_qw.emplace(QuantWeight{
                std::move(fw), std::move(fs), std::move(fb),
                gs, bits, offset, in_f, mode
            });
            fp.fallback.clear();
            fp.fused = true;
            for (const auto& wn : weight_names) {
                qweights_.erase(wn);
            }
        }
        return fp;
    }

    mx::array update_cache_append(CacheBank& bank, int layer_idx, mx::array src, int n_tokens, int n_past) {
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? layer_idx : 0);
        if (src.dtype() != bank.dtype) src = mx::astype(src, bank.dtype);

        const int new_len = n_past + n_tokens;
        if (bank.sdpa_layout) {
            if (src.ndim() == 3) {
                src = mx::transpose(mx::reshape(src, {1, n_tokens, bank.n_head_kv, bank.head_dim}), {0, 2, 1, 3});
            }
            if (n_past == 0) {
                if (bank.spec.length > new_len) {
                    const int target_cap = std::min(bank.spec.length, std::max(pad_up(new_len, 256), 256));
                    bank.layers[l] = mx::zeros({1, bank.n_head_kv, target_cap, bank.head_dim}, bank.dtype);
                    bank.layer_capacity[l] = target_cap;
                    bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                                      {0, 0, 0, 0},
                                                      {1, bank.n_head_kv, new_len, bank.head_dim});
                    return mx::slice(bank.layers[l], {0, 0, 0, 0}, {1, bank.n_head_kv, new_len, bank.head_dim});
                }
                bank.layers[l]         = src;
                bank.layer_capacity[l] = new_len;
                return bank.layers[l];
            }
            if (new_len > bank.layer_capacity[l]) {
                const int target_cap = std::min(bank.spec.length, pad_up(new_len, 256));
                const int grow       = target_cap - bank.layer_capacity[l];
                if (grow > 0) {
                    mx::array pad = mx::zeros({1, bank.n_head_kv, grow, bank.head_dim}, bank.dtype);
                    bank.layers[l] = (bank.layer_capacity[l] > 0)
                                         ? mx::concatenate({bank.layers[l], pad}, 2)
                                         : pad;
                    bank.layer_capacity[l] = target_cap;
                }
            }
            bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                              {0, 0, n_past, 0},
                                              {1, bank.n_head_kv, new_len, bank.head_dim});
            return mx::slice(bank.layers[l], {0, 0, 0, 0}, {1, bank.n_head_kv, new_len, bank.head_dim});
        } else {
            if (src.ndim() == 4) {
                src = mx::reshape(mx::transpose(src, {0, 2, 1, 3}), {1, n_tokens, bank.spec.feature_dim});
            }
            if (n_past == 0) {
                if (bank.spec.length > new_len) {
                    const int target_cap = std::min(bank.spec.length, std::max(pad_up(new_len, 256), 256));
                    bank.layers[l] = mx::zeros({1, target_cap, bank.spec.feature_dim}, bank.dtype);
                    bank.layer_capacity[l] = target_cap;
                    bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                                      {0, 0, 0},
                                                      {1, new_len, bank.spec.feature_dim});
                    return mx::slice(bank.layers[l], {0, 0, 0}, {1, new_len, bank.spec.feature_dim});
                }
                bank.layers[l]         = src;
                bank.layer_capacity[l] = new_len;
                return bank.layers[l];
            }
            if (new_len > bank.layer_capacity[l]) {
                const int target_cap = std::min(bank.spec.length, pad_up(new_len, 256));
                const int grow       = target_cap - bank.layer_capacity[l];
                if (grow > 0) {
                    mx::array pad = mx::zeros({1, grow, bank.spec.feature_dim}, bank.dtype);
                    bank.layers[l] = (bank.layer_capacity[l] > 0)
                                         ? mx::concatenate({bank.layers[l], pad}, 1)
                                         : pad;
                    bank.layer_capacity[l] = target_cap;
                }
            }
            bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                              {0, n_past, 0},
                                              {1, new_len, bank.spec.feature_dim});
            return mx::slice(bank.layers[l], {0, 0, 0}, {1, new_len, bank.spec.feature_dim});
        }
    }

    mx::array update_cache_ring(CacheBank& bank, int layer_idx, mx::array src, int n_tokens, int n_past) {
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? layer_idx : 0);
        if (src.dtype() != bank.dtype) src = mx::astype(src, bank.dtype);
        const int rlen = std::max(1, bank.spec.length);
        if (bank.sdpa_layout) {
            if (src.ndim() == 3) {
                src = (n_tokens == 1)
                          ? mx::reshape(src, {1, bank.n_head_kv, 1, bank.head_dim})
                          : mx::transpose(mx::reshape(src, {1, n_tokens, bank.n_head_kv, bank.head_dim}), {0, 2, 1, 3});
            }
            if (n_tokens == 1) {
                const int pos = n_past % rlen;
                bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                                  {0, 0, pos, 0},
                                                  {1, bank.n_head_kv, pos + 1, bank.head_dim});
                return bank.layers[l];
            }
            int written = 0;
            while (written < n_tokens) {
                const int pos   = (n_past + written) % rlen;
                const int chunk = std::min(n_tokens - written, rlen - pos);
                mx::array sub   = (written == 0 && chunk == n_tokens)
                                      ? src
                                      : mx::slice(src, {0, 0, written, 0}, {1, bank.n_head_kv, written + chunk, bank.head_dim});
                bank.layers[l] = mx::slice_update(bank.layers[l], sub,
                                                  {0, 0, pos, 0},
                                                  {1, bank.n_head_kv, pos + chunk, bank.head_dim});
                written += chunk;
            }
            return bank.layers[l];
        }
        if (src.ndim() == 4) {
            src = mx::reshape(mx::transpose(src, {0, 2, 1, 3}), {1, n_tokens, bank.spec.feature_dim});
        }
        int written = 0;
        while (written < n_tokens) {
            const int pos   = (n_past + written) % rlen;
            const int chunk = std::min(n_tokens - written, rlen - pos);
            mx::array sub = mx::slice(src, {0, written, 0}, {1, written + chunk, bank.spec.feature_dim});
            bank.layers[l] = mx::slice_update(bank.layers[l], sub, {0, pos, 0}, {1, pos + chunk, bank.spec.feature_dim});
            written += chunk;
        }
        return bank.layers[l];
    }

    mx::array update_cache_set(CacheBank& bank, int layer_idx, mx::array src, int n_tokens) {
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? layer_idx : 0);
        mx::array src_c = (src.dtype() == bank.dtype) ? src : mx::astype(src, bank.dtype);
        const int copy_rows = std::min(n_tokens, bank.spec.length);
        const int src_start = std::max(0, n_tokens - copy_rows);
        mx::array sub = mx::slice(src_c, {0, src_start, 0}, {1, src_start + copy_rows, bank.spec.feature_dim});
        bank.layers[l] = mx::slice_update(bank.layers[l], sub, {0, 0, 0},
                                          {1, copy_rows, bank.spec.feature_dim});
        return src;
    }

    // ========================================================================
    // 编译扁平执行计划（预解析指针 + 融合 QKV/Gate+Up/GDN/MoE 权重）
    // ========================================================================
    void build_exec_plan(const CompiledIR& compiled) {
        clear_plans();
        plan_built_            = true;
        plan_built_ops_count_  = compiled.ir.ops.size();

        // Cache scalar config fields once for hot decode paths
        cached_n_vocab_   = cfg_.get_int("n_vocab", 0);
        cached_n_head_    = cfg_.get_int("n_head", 0);
        cached_n_head_kv_ = cfg_.get_int("n_head_kv", 0);
        cached_head_dim_  = resolve_head_dim();
        cached_rms_eps_   = cfg_.get_float("rms_eps", 1e-6f);
        cached_rope_base_ = cfg_.get_float("rope_base", 10000.0f);
        cached_hc_count_  = std::max(1, cfg_.get_int("hc_count", 1));
        cached_n_embd_    = cfg_.get_int("n_embd", 0);
        ensure_compiled_model_kernels();

        // Determine inference compute dtype without mutating dense_weights_ (preserves F32 for training/export)
        if (!gguf_weights_.empty()) {
            plan_compute_dtype_ = mx::float16;
        } else if (!qweights_.empty()) {
            size_t bf16_q = 0, f16_q = 0;
            for (const auto& [k, qw] : qweights_) {
                if (starts_with(k, "mtp.")) continue;
                if (qw.scales.dtype() == mx::bfloat16) ++bf16_q;
                else if (qw.scales.dtype() == mx::float16) ++f16_q;
            }
            if (bf16_q == 0 && f16_q == 0) {
                for (const auto& [_, qw] : qweights_) {
                    if (qw.scales.dtype() == mx::bfloat16) ++bf16_q;
                    else if (qw.scales.dtype() == mx::float16) ++f16_q;
                }
            }
            plan_compute_dtype_ = (bf16_q > 0 && bf16_q >= f16_q) ? mx::bfloat16 : mx::float16;
        } else {
            size_t f16_d = 0, bf16_d = 0, f32_d = 0;
            for (const auto& [_, arr] : dense_weights_) {
                if (arr.ndim() < 2) continue;
                if (arr.dtype() == mx::bfloat16) ++bf16_d;
                else if (arr.dtype() == mx::float16) ++f16_d;
                else if (arr.dtype() == mx::float32) ++f32_d;
            }
            if (f16_d + bf16_d > f32_d) {
                plan_compute_dtype_ = (bf16_d > f16_d) ? mx::bfloat16 : mx::float16;
            } else {
                plan_compute_dtype_ = mx::float32;
            }
        }

        const bool allow_fuse_projections =
            !(compiled.compute_schedule.enabled &&
              compiled.compute_schedule.fuse_projections.has_value() &&
              !*compiled.compute_schedule.fuse_projections);
        const bool allow_fuse_epilogues =
            !(compiled.compute_schedule.enabled &&
              compiled.compute_schedule.fuse_epilogues.has_value() &&
              !*compiled.compute_schedule.fuse_epilogues);

        auto get_slot_id = [&](const std::string& name) -> int {
            if (name.empty()) return -1;
            auto it = slot_ids_.find(name);
            if (it != slot_ids_.end()) return it->second;
            int id = static_cast<int>(slot_ids_.size());
            slot_ids_.emplace(name, id);
            return id;
        };

        tokens_slot_id_  = get_slot_id("tokens");
        logits_slot_id_  = get_slot_id("logits");
        part_sq_slot_id_ = get_slot_id("__llmoo_hc_part_sq");
        for (const auto& s : compiled.slice_live_slots) {
            slice_live_slot_ids_.push_back(get_slot_id(s));
        }

        const auto& ops = compiled.ir.ops;
        std::vector<mx::array> to_eval;
        plan_slice_step_idx_ = -1;
        eps_arr_ = mx::array({cached_rms_eps_}, {1}, mx::float32);
        to_eval.push_back(eps_arr_);

        // Plan-owned pre-cast / pre-shifted array helpers (deque guarantees stable pointers!)
        auto own_plan_array = [&](mx::array arr) -> const mx::array* {
            to_eval.push_back(arr);
            plan_owned_arrays_.push_back(std::move(arr));
            return &plan_owned_arrays_.back();
        };

        std::unordered_map<std::string, const mx::array*> plan_cast_cache;
        auto bind_plan_dense = [&](const std::string& name, bool align_dtype) -> const mx::array* {
            if (name.empty()) return nullptr;
            const mx::array* raw = try_lookup_dense_raw(name);
            if (!raw) return nullptr;
            if (!align_dtype || plan_compute_dtype_ == mx::float32 || raw->dtype() == plan_compute_dtype_) {
                return raw;
            }
            if (raw->dtype() == mx::float32 || raw->dtype() == mx::float16 || raw->dtype() == mx::bfloat16) {
                auto it = plan_cast_cache.find(name);
                if (it != plan_cast_cache.end()) return it->second;
                const mx::array* p = own_plan_array(mx::astype(*raw, plan_compute_dtype_));
                plan_cast_cache.emplace(name, p);
                return p;
            }
            return raw;
        };

        std::unordered_map<std::string, const mx::array*> plan_add_one_cache;
        auto bind_plan_rmsnorm_weight = [&](const std::string& name, bool add_one) -> const mx::array* {
            if (name.empty()) return nullptr;
            if (!add_one) return bind_plan_dense(name, true);
            auto it = plan_add_one_cache.find(name);
            if (it != plan_add_one_cache.end()) return it->second;
            const mx::array* raw = try_lookup_dense_raw(name);
            if (!raw) return nullptr;
            mx::array w1 = mx::add(mx::array(1.0f, mx::float32), mx::astype(*raw, mx::float32));
            if (plan_compute_dtype_ != mx::float32) {
                w1 = mx::astype(w1, plan_compute_dtype_);
            }
            const mx::array* p = own_plan_array(std::move(w1));
            plan_add_one_cache.emplace(name, p);
            return p;
        };

        float plan_add_rmsnorm_eps = -1.0f;

        const int hdim     = cached_head_dim_;
        const int rope_dim = std::max(2, static_cast<int>(std::lround(static_cast<float>(hdim) * cfg_.get_float("partial_rotary_factor", 1.0f))));
        const int half_r   = rope_dim / 2;
        std::vector<float> inv_freq_host(static_cast<size_t>(half_r));
        for (int k = 0; k < half_r; ++k) {
            inv_freq_host[static_cast<size_t>(k)] =
                static_cast<float>(1.0 / std::pow(static_cast<double>(cfg_.get_float("rope_base", 1000000.0f)),
                                                  (2.0 * static_cast<double>(k)) / static_cast<double>(rope_dim)));
        }
        rope_inv_freq_ = mx::array(inv_freq_host.data(), {half_r}, mx::float32);
        to_eval.push_back(rope_inv_freq_);

        auto dequant_small_bf16 = [&](const std::string& key) -> std::optional<mx::array> {
            if (const QuantWeight* qw = lookup_quant(key)) {
                mx::array w = mx::dequantize(qw->w, qw->scales, qw->biases,
                                             qw->group_size, qw->bits, qw->mode);
                if (w.dtype() != mx::bfloat16) w = mx::astype(w, mx::bfloat16);
                mx::eval(w);
                qweights_.erase(key);
                return w;
            }
            if (const mx::array* dw = try_lookup_dense_raw(key)) {
                mx::array w = (dw->dtype() == mx::bfloat16) ? *dw : mx::astype(*dw, mx::bfloat16);
                to_eval.push_back(w);
                return w;
            }
            return std::nullopt;
        };

        auto make_hc_plan = [&](const std::string& p, bool has_inject) -> size_t {
            const int hc = std::max(1, cfg_.get_int("hc_count", 1));
            mx::array nw = *try_lookup_dense_raw(p + ".hc_norm.weight");
            mx::array nw1 = mx::reshape(mx::add(mx::array(1.0f, mx::float32), mx::astype(nw, mx::float32)),
                                        {hc, cfg_.get_int("n_embd", 0)});
            to_eval.push_back(nw1);
            std::optional<mx::array> inj_bf16;
            LinearRef inj_ref{};
            if (has_inject) {
                inj_bf16 = dequant_small_bf16(p + ".block_inject_weight.weight");
                if (!inj_bf16.has_value()) {
                    inj_ref = make_linear_ref(p + ".block_inject_weight.weight");
                }
            }
            HcPreMixPlan hp{
                std::move(nw1),
                make_linear_ref(p + ".input_mix_weight_down.weight"),
                make_linear_ref(p + ".input_mix_weight_up.weight"),
                std::move(inj_bf16),
                inj_ref
            };
            size_t idx = hc_plans_.size();
            hc_plans_.push_back(std::move(hp));
            return idx;
        };

        // Pre-index FusedElemChain & FusedMoeRouterTopK spans from compiled.exec_plan so LLM execution fuses them lazily too
        std::unordered_map<size_t, size_t> elem_chain_end;
        std::unordered_map<size_t, size_t> router_topk_end;
        for (const auto& es : compiled.exec_plan) {
            if (es.kind == FusedStepKind::FusedElemChain && es.op_end - es.op_begin >= 2) {
                elem_chain_end[static_cast<size_t>(es.op_begin)] = static_cast<size_t>(es.op_end);
            } else if (es.kind == FusedStepKind::FusedMoeRouterTopK && es.op_end - es.op_begin >= 2) {
                router_topk_end[static_cast<size_t>(es.op_begin)] = static_cast<size_t>(es.op_end);
            }
        }

        // Helpers for native GGUF & epilogue fusion matchers
        std::unordered_map<uint32_t, const mx::array*> plan_eps_cache;
        auto get_or_make_eps_arr = [&](float eps_v) -> const mx::array* {
            uint32_t bits = 0;
            std::memcpy(&bits, &eps_v, sizeof(bits));
            auto it = plan_eps_cache.find(bits);
            if (it != plan_eps_cache.end()) return it->second;
            const mx::array* p = own_plan_array(mx::array({eps_v}, {1}, mx::float32));
            plan_eps_cache.emplace(bits, p);
            return p;
        };

        std::unordered_map<uint64_t, const mx::array*> plan_rope_inv_cache;
        auto get_or_make_rope_inv_freq = [&](int rdim, float rbase) -> const mx::array* {
            uint32_t bbits = 0;
            std::memcpy(&bbits, &rbase, sizeof(bbits));
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(rdim)) << 32) | bbits;
            auto it = plan_rope_inv_cache.find(key);
            if (it != plan_rope_inv_cache.end()) return it->second;
            const int hr = std::max(1, rdim / 2);
            std::vector<float> inv_h(static_cast<size_t>(hr));
            for (int k = 0; k < hr; ++k) {
                inv_h[static_cast<size_t>(k)] =
                    static_cast<float>(1.0 / std::pow(static_cast<double>(rbase),
                                                      (2.0 * static_cast<double>(k)) / static_cast<double>(rdim)));
            }
            const mx::array* p = own_plan_array(mx::array(inv_h.data(), {hr}, mx::float32));
            plan_rope_inv_cache.emplace(key, p);
            return p;
        };

        auto get_or_make_paired_kv_bank = [&](CacheBank* kb, CacheBank* vb) -> size_t {
            for (size_t idx = 0; idx < paired_kv_banks_.size(); ++idx) {
                if (paired_kv_banks_[idx].k_bank == kb && paired_kv_banks_[idx].v_bank == vb) {
                    return idx;
                }
            }
            PairedKvBank pb;
            pb.k_bank    = kb;
            pb.v_bank    = vb;
            pb.is_ring   = (kb->spec.mode == CacheMode::Ring);
            pb.n_head_kv = kb->n_head_kv;
            pb.head_dim  = kb->head_dim;
            pb.max_len   = kb->spec.length;
            pb.dtype     = kb->dtype;
            const size_t nl = kb->layers.size();
            pb.layers.reserve(nl);
            pb.layer_capacity.assign(nl, 0);
            for (size_t l = 0; l < nl; ++l) {
                if (l < vb->layers.size() && kb->layers[l].shape(2) == vb->layers[l].shape(2)) {
                    mx::array joined = mx::concatenate({kb->layers[l], vb->layers[l]}, 0);
                    to_eval.push_back(joined);
                    pb.layer_capacity[l] = joined.shape(2);
                    pb.layers.push_back(std::move(joined));
                } else {
                    const int init_len = pb.is_ring ? std::max(1, pb.max_len) : 0;
                    mx::array arr = mx::zeros({2, pb.n_head_kv, init_len, pb.head_dim}, pb.dtype);
                    to_eval.push_back(arr);
                    pb.layer_capacity[l] = init_len;
                    pb.layers.push_back(std::move(arr));
                }
            }
            size_t idx = paired_kv_banks_.size();
            paired_kv_banks_.push_back(std::move(pb));
            return idx;
        };

        auto slot_read_after_ir = [&](size_t after_idx, const std::string& slot) -> bool {
            if (slot.empty()) return false;
            if (slot == "logits") return true;
            for (size_t j = after_idx + 1; j < ops.size(); ++j) {
                const auto& op = ops[j];
                if (op.in0 == slot || op.in1 == slot || op.in2 == slot) return true;
                if (op.op != OpType::RESIDUAL_ADD && op.op != OpType::HC_INJECT) {
                    if (op.out == slot || op.out2 == slot) return false;
                    for (const auto& eo : op.extra_outs) {
                        if (eo == slot) return false;
                    }
                }
            }
            return false;
        };

        auto is_res_add_op = [](const OpNode& op) -> bool {
            return op.op == OpType::RESIDUAL_ADD ||
                   (op.op == OpType::EW_ADD && !op.in1.empty() && op.weight.empty());
        };

        for (size_t i = 0; i < ops.size(); ) {
            if (compiled.prefill_last_token_slice_op >= 0 &&
                static_cast<int>(i) == compiled.prefill_last_token_slice_op) {
                plan_slice_step_idx_ = static_cast<int>(plan_.size());
            }

            if (auto rtit = router_topk_end.find(i); rtit != router_topk_end.end()) {
                const size_t end_i = rtit->second;
                const OpNode& topk_nd = ops[end_i - 1];
                const std::string idx_name = !topk_nd.out2.empty()
                                                 ? topk_nd.out2
                                                 : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
                FusedRouterTopKPlan rp;
                rp.op_begin   = static_cast<int>(i);
                rp.op_end     = static_cast<int>(end_i);
                rp.in_slot    = get_slot_id(ops[i].in0);
                rp.probs_slot = get_slot_id(topk_nd.out);
                rp.idx_slot   = get_slot_id(idx_name);
                rp.weights.reserve(end_i - i - 1);
                for (size_t k = i; k + 1 < end_i; ++k) {
                    rp.weights.push_back(ops[k].weight.empty() ? nullptr : try_lookup_dense_raw(ops[k].weight));
                }
                CompiledStep st;
                st.kind        = StepKind::FusedMoeRouterTopK;
                st.orig_op_idx = i;
                st.fused_idx   = router_topk_plans_.size();
                router_topk_plans_.push_back(std::move(rp));
                plan_.push_back(st);
                i = end_i;
                continue;
            }

            if (auto ecit = elem_chain_end.find(i); ecit != elem_chain_end.end()) {
                const size_t end_i = ecit->second;
                FusedElemChainPlan cp;
                cp.op_begin = static_cast<int>(i);
                cp.op_end   = static_cast<int>(end_i);
                cp.in_slot  = get_slot_id(ops[i].in0);
                cp.out_slot = get_slot_id(ops[end_i - 1].out);
                cp.weights.reserve(end_i - i);
                for (size_t k = i; k < end_i; ++k) {
                    cp.weights.push_back(ops[k].weight.empty() ? nullptr : try_lookup_dense_raw(ops[k].weight));
                }
                CompiledStep st;
                st.kind        = StepKind::FusedElemChain;
                st.orig_op_idx = i;
                st.fused_idx   = elem_chain_plans_.size();
                elem_chain_plans_.push_back(std::move(cp));
                plan_.push_back(st);
                i = end_i;
                continue;
            }

            // 0a. Fused Native GGUF Gate + Up + (SwiGLU | GeGLU): 3 ops -> 1 Metal GEMV+Activation dispatch!
            if (allow_fuse_projections && allow_fuse_epilogues &&
                i + 2 < ops.size() &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op &&
                static_cast<int>(i + 2) != compiled.prefill_last_token_slice_op &&
                ops[i].op == OpType::LINEAR &&
                ops[i + 1].op == OpType::LINEAR &&
                (ops[i + 2].op == OpType::SWIGLU || ops[i + 2].op == OpType::GEGLU) &&
                ops[i].in0 == ops[i + 1].in0 &&
                ops[i].out != ops[i].in0 && ops[i + 1].out != ops[i].in0 &&
                ops[i].out != ops[i + 1].out &&
                ops[i].bias.empty() && ops[i + 1].bias.empty()) {
                const NativeGgufWeight* gw0 = lookup_gguf(ops[i].weight);
                const NativeGgufWeight* gw1 = lookup_gguf(ops[i + 1].weight);
                if (gw0 && gw1 &&
                    gw0->dtype == gw1->dtype &&
                    gw0->in_features == gw1->in_features &&
                    gw0->out_features == gw1->out_features) {
                    const NativeGgufWeight* gate_w = nullptr;
                    const NativeGgufWeight* up_w   = nullptr;
                    if (ops[i + 2].in0 == ops[i].out && ops[i + 2].in1 == ops[i + 1].out) {
                        gate_w = gw0; up_w = gw1;
                    } else if (ops[i + 2].in0 == ops[i + 1].out && ops[i + 2].in1 == ops[i].out) {
                        gate_w = gw1; up_w = gw0;
                    }
                    const bool dead0 = (ops[i + 2].out == ops[i].out) || !slot_read_after_ir(i + 2, ops[i].out);
                    const bool dead1 = (ops[i + 2].out == ops[i + 1].out) || !slot_read_after_ir(i + 2, ops[i + 1].out);
                    if (gate_w && up_w && dead0 && dead1) {
                        FusedGgufGateUp fg;
                        fg.in_slot  = get_slot_id(ops[i].in0);
                        fg.out_slot = get_slot_id(ops[i + 2].out);
                        fg.act_mode = (ops[i + 2].op == OpType::GEGLU) ? 1 : 0;
                        fg.gate_w   = gate_w;
                        fg.up_w     = up_w;
                        CompiledStep st;
                        st.kind        = StepKind::FusedGgufGateUp;
                        st.orig_op_idx = i;
                        st.layer_idx   = ops[i].layer_idx;
                        st.fused_idx   = fused_gguf_gateups_.size();
                        fused_gguf_gateups_.push_back(fg);
                        plan_.push_back(st);
                        i += 3;
                        continue;
                    }
                }
            }

            // 0b. Fused Native GGUF Q/K/V (homogeneous OR heterogeneous Q5_0 Q/K + Q8_0 V!): 3 ops -> 1 dispatch, zero split!
            if (allow_fuse_projections &&
                i + 2 < ops.size() &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op &&
                static_cast<int>(i + 2) != compiled.prefill_last_token_slice_op &&
                ops[i].op == OpType::LINEAR &&
                ops[i + 1].op == OpType::LINEAR &&
                ops[i + 2].op == OpType::LINEAR &&
                ops[i].in0 == ops[i + 1].in0 && ops[i].in0 == ops[i + 2].in0 &&
                ops[i].layer_idx == ops[i + 1].layer_idx && ops[i].layer_idx == ops[i + 2].layer_idx &&
                ops[i].out != ops[i].in0 && ops[i + 1].out != ops[i].in0 && ops[i + 2].out != ops[i].in0 &&
                ops[i].out != ops[i + 1].out && ops[i].out != ops[i + 2].out && ops[i + 1].out != ops[i + 2].out) {
                const NativeGgufWeight* gw_q = lookup_gguf(ops[i].weight);
                const NativeGgufWeight* gw_k = lookup_gguf(ops[i + 1].weight);
                const NativeGgufWeight* gw_v = lookup_gguf(ops[i + 2].weight);
                if (gw_q && gw_k && gw_v &&
                    gw_q->in_features == gw_k->in_features &&
                    gw_q->in_features == gw_v->in_features) {
                    const bool is_hom = (gw_q->dtype == gw_k->dtype && gw_k->dtype == gw_v->dtype);
                    const bool is_het = (!is_hom &&
                                         gw_q->dtype == DType::Q5_0 &&
                                         gw_k->dtype == DType::Q5_0 &&
                                         gw_v->dtype == DType::Q8_0);
                    const mx::array* qb = bind_plan_dense(ops[i].bias, true);
                    const mx::array* kb = bind_plan_dense(ops[i + 1].bias, true);
                    const mx::array* vb = bind_plan_dense(ops[i + 2].bias, true);
                    const bool all_b  = (qb != nullptr && kb != nullptr && vb != nullptr);
                    const bool none_b = (ops[i].bias.empty() && ops[i + 1].bias.empty() && ops[i + 2].bias.empty());
                    if ((is_hom || is_het) && (all_b || none_b)) {
                        FusedGgufQKV fq;
                        fq.in_slot     = get_slot_id(ops[i].in0);
                        fq.q_slot      = get_slot_id(ops[i].out);
                        fq.k_slot      = get_slot_id(ops[i + 1].out);
                        fq.v_slot      = get_slot_id(ops[i + 2].out);
                        fq.n_q         = gw_q->out_features;
                        fq.n_k         = gw_k->out_features;
                        fq.n_v         = gw_v->out_features;
                        fq.homogeneous = is_hom;
                        fq.het_q50_q80 = is_het;
                        fq.q_b         = qb;
                        fq.k_b         = kb;
                        fq.v_b         = vb;

                        NativeGgufWeight mw;
                        mw.dtype        = gw_q->dtype;
                        mw.fmt          = gw_q->fmt;
                        mw.in_features  = gw_q->in_features;
                        if (is_hom) {
                            mw.out_features  = gw_q->out_features + gw_k->out_features + gw_v->out_features;
                            mw.storage_bytes = gw_q->storage_bytes + gw_k->storage_bytes + gw_v->storage_bytes;
                            mw.buf0 = mx::concatenate({gw_q->buf0, gw_k->buf0, gw_v->buf0}, 0);
                            to_eval.push_back(mw.buf0);
                            if (gw_q->buf1.ndim() == 2) {
                                mw.buf1 = mx::concatenate({gw_q->buf1, gw_k->buf1, gw_v->buf1}, 0);
                                to_eval.push_back(mw.buf1);
                            }
                            if (gw_q->buf2.ndim() == 2) {
                                mw.buf2 = mx::concatenate({gw_q->buf2, gw_k->buf2, gw_v->buf2}, 0);
                                to_eval.push_back(mw.buf2);
                            }
                        } else {
                            mw.out_features  = gw_q->out_features + gw_k->out_features;
                            mw.storage_bytes = gw_q->storage_bytes + gw_k->storage_bytes;
                            mw.buf0 = mx::concatenate({gw_q->buf0, gw_k->buf0}, 0);
                            to_eval.push_back(mw.buf0);
                            if (gw_q->buf1.ndim() == 2) {
                                mw.buf1 = mx::concatenate({gw_q->buf1, gw_k->buf1}, 0);
                                to_eval.push_back(mw.buf1);
                            }
                            if (gw_q->buf2.ndim() == 2) {
                                mw.buf2 = mx::concatenate({gw_q->buf2, gw_k->buf2}, 0);
                                to_eval.push_back(mw.buf2);
                            }
                            fq.v_w = gw_v;
                        }
                        fq.merged_w = std::move(mw);
                        if (all_b) {
                            mx::array q16 = (qb->dtype() == mx::float16) ? *qb : mx::astype(*qb, mx::float16);
                            mx::array k16 = (kb->dtype() == mx::float16) ? *kb : mx::astype(*kb, mx::float16);
                            mx::array v16 = (vb->dtype() == mx::float16) ? *vb : mx::astype(*vb, mx::float16);
                            mx::array mb  = mx::concatenate({q16, k16, v16}, 0);
                            to_eval.push_back(mb);
                            fq.merged_bias = std::move(mb);
                        }
                        CompiledStep st;
                        st.kind        = StepKind::FusedGgufQKV;
                        st.orig_op_idx = i;
                        st.layer_idx   = ops[i].layer_idx;
                        st.fused_idx   = fused_gguf_qkvs_.size();
                        fused_gguf_qkvs_.push_back(std::move(fq));
                        plan_.push_back(st);
                        i += 3;
                        continue;
                    }
                }
            }

            // 0c. Fused Q/K RMSNorm + RoPE + Paired O(1) KV Cache Update (6 ops for Gemma-3/Qwen3; 4 ops for Qwen2/Llama)
            if (allow_fuse_epilogues) {
                auto try_fuse_qk_rope_kv = [&](bool with_qk_norm) -> bool {
                    const size_t span = with_qk_norm ? 6u : 4u;
                    if (i + span > ops.size()) return false;
                    for (size_t k = 1; k < span; ++k) {
                        if (static_cast<int>(i + k) == compiled.prefill_last_token_slice_op) return false;
                    }
                    const size_t rq_i = with_qk_norm ? (i + 2u) : i;
                    const size_t rk_i = with_qk_norm ? (i + 3u) : (i + 1u);
                    const size_t ck_i = with_qk_norm ? (i + 4u) : (i + 2u);
                    const size_t cv_i = with_qk_norm ? (i + 5u) : (i + 3u);

                    const OpNode& op_rq = ops[rq_i];
                    const OpNode& op_rk = ops[rk_i];
                    const OpNode& op_ck = ops[ck_i];
                    const OpNode& op_cv = ops[cv_i];
                    if (op_rq.op != OpType::ROPE_NEOX || op_rk.op != OpType::ROPE_NEOX) return false;
                    if (op_rq.attr.rope_2d || op_rk.attr.rope_2d) return false;
                    if (!op_rq.weight.empty() || !op_rk.weight.empty()) return false;
                    if (op_rq.attr.rope_interleaved != op_rk.attr.rope_interleaved) return false;
                    if (std::fabs(op_rq.attr.rope_rotary - op_rk.attr.rope_rotary) > 1e-6f) return false;
                    if ((op_ck.op != OpType::CACHE_RING && op_ck.op != OpType::CACHE_APPEND) ||
                        op_cv.op != op_ck.op || op_ck.layer_idx != op_cv.layer_idx) {
                        return false;
                    }
                    if (op_ck.in0 != op_rk.out) return false;
                    if (op_ck.out != op_rk.out && slot_read_after_ir(cv_i, op_rk.out)) return false;

                    const OpShapeInfo& shq = compiled.op_shapes[rq_i];
                    const OpShapeInfo& shk = compiled.op_shapes[rk_i];
                    const int hd_q = (shq.head_dim > 0) ? shq.head_dim : cached_head_dim_;
                    const int hd_k = (shk.head_dim > 0) ? shk.head_dim : cached_head_dim_;
                    if (hd_q != hd_k || (hd_q != 64 && hd_q != 128 && hd_q != 256)) return false;
                    const int nh  = (shq.n_head > 0) ? shq.n_head : cached_n_head_;
                    const int nkv = (shk.n_head > 0) ? shk.n_head : cached_n_head_kv_;
                    if (nh <= 0 || nkv <= 0) return false;
                    const float rb_q = (shq.rope_base > 0.0f) ? shq.rope_base : cached_rope_base_;
                    const float rb_k = (shk.rope_base > 0.0f) ? shk.rope_base : cached_rope_base_;
                    if (std::fabs(rb_q - rb_k) > 1e-3f) return false;

                    auto kit = cache_banks_.find(op_ck.weight);
                    auto vit = cache_banks_.find(op_cv.weight);
                    if (kit == cache_banks_.end() || vit == cache_banks_.end()) return false;
                    CacheBank* kb = &kit->second;
                    CacheBank* vb = &vit->second;
                    if (!kb->sdpa_layout || !vb->sdpa_layout ||
                        kb->n_head_kv != nkv || vb->n_head_kv != nkv ||
                        kb->head_dim != hd_q || vb->head_dim != hd_q ||
                        kb->dtype != vb->dtype ||
                        kb->spec.length != vb->spec.length ||
                        kb->spec.per_layer != vb->spec.per_layer) {
                        return false;
                    }

                    std::string q_in_name = op_rq.in0;
                    std::string k_in_name = op_rk.in0;
                    const mx::array* qw_n = nullptr;
                    const mx::array* kw_n = nullptr;
                    float qk_eps = cached_rms_eps_;
                    if (with_qk_norm) {
                        const OpNode& nq = ops[i];
                        const OpNode& nk = ops[i + 1u];
                        if (nq.op != OpType::RMS_NORM || nk.op != OpType::RMS_NORM) return false;
                        if (nq.weight.empty() || nk.weight.empty()) return false;
                        if (nq.out != op_rq.in0 || nk.out != op_rk.in0) return false;
                        if (nq.out != op_rq.out && slot_read_after_ir(cv_i, nq.out)) return false;
                        if (nk.out != op_ck.out && slot_read_after_ir(cv_i, nk.out)) return false;
                        const float eq = (compiled.op_shapes[i].eps > 0.0f) ? compiled.op_shapes[i].eps : cached_rms_eps_;
                        const float ek = (compiled.op_shapes[i + 1u].eps > 0.0f) ? compiled.op_shapes[i + 1u].eps : cached_rms_eps_;
                        if (std::fabs(eq - ek) > 1e-12f) return false;
                        qw_n = bind_plan_rmsnorm_weight(nq.weight, nq.attr.add_one_weight);
                        kw_n = bind_plan_rmsnorm_weight(nk.weight, nk.attr.add_one_weight);
                        if (!qw_n || !kw_n || qw_n->shape(0) != hd_q || kw_n->shape(0) != hd_q) return false;
                        q_in_name = nq.in0;
                        k_in_name = nk.in0;
                        qk_eps    = eq;
                    }

                    const int rdim = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd_q) * op_rq.attr.rope_rotary)));
                    if (rdim > hd_q || (rdim % 2) != 0) return false;

                    FusedQKNormRopeKV fr;
                    fr.q_in_slot       = get_slot_id(q_in_name);
                    fr.k_in_slot       = get_slot_id(k_in_name);
                    fr.v_in_slot       = get_slot_id(op_cv.in0);
                    fr.q_out_slot      = get_slot_id(op_rq.out);
                    fr.k_out_slot      = get_slot_id(op_ck.out);
                    fr.v_out_slot      = get_slot_id(op_cv.out);
                    fr.layer_idx       = op_ck.layer_idx;
                    fr.n_head          = nh;
                    fr.n_head_kv       = nkv;
                    fr.head_dim        = hd_q;
                    fr.rope_dim        = rdim;
                    fr.has_qk_norm     = with_qk_norm;
                    fr.interleaved     = op_rq.attr.rope_interleaved;
                    fr.rope_base       = rb_q;
                    fr.eps             = qk_eps;
                    fr.q_norm_w        = qw_n;
                    fr.k_norm_w        = kw_n;
                    fr.inv_freq        = get_or_make_rope_inv_freq(rdim, rb_q);
                    fr.eps_arr         = get_or_make_eps_arr(qk_eps);
                    fr.k_bank          = kb;
                    fr.v_bank          = vb;
                    fr.paired_bank_idx = get_or_make_paired_kv_bank(kb, vb);
                    fr.use_paired      = true;

                    CompiledStep st;
                    st.kind        = StepKind::FusedQKNormRopeKV;
                    st.orig_op_idx = i;
                    st.layer_idx   = op_ck.layer_idx;
                    st.fused_idx   = fused_qk_norm_rope_kvs_.size();
                    fused_qk_norm_rope_kvs_.push_back(fr);
                    plan_.push_back(st);
                    i += span;
                    return true;
                };
                if (try_fuse_qk_rope_kv(true) || try_fuse_qk_rope_kv(false)) {
                    continue;
                }
            }

            // 1. 尝试融合共享输入的连续量化或密集 Linear（如 Q/K/V 与 Gate/Up）
            if (allow_fuse_projections && ops[i].op == OpType::LINEAR) {
                if (const QuantWeight* first_qw = lookup_quant(ops[i].weight)) {
                    size_t j = i + 1;
                    const std::string& shared_in = ops[i].in0;
                    const mx::array* first_b = bind_plan_dense(ops[i].bias, true);
                    bool all_bias  = (first_b != nullptr);
                    bool none_bias = ops[i].bias.empty();

                    while (j < ops.size() &&
                           ops[j].op == OpType::LINEAR &&
                           ops[j].in0 == shared_in &&
                           ops[j].out != shared_in &&
                           ops[j - 1].out != shared_in &&
                           static_cast<int>(j) != compiled.prefill_last_token_slice_op) {
                        const QuantWeight* qj = lookup_quant(ops[j].weight);
                        if (!qj || qj->bits != first_qw->bits || qj->group_size != first_qw->group_size ||
                            qj->mode != first_qw->mode || qj->in_features != first_qw->in_features ||
                            qj->scales.dtype() != first_qw->scales.dtype()) {
                            break;
                        }
                        const bool has_b = (bind_plan_dense(ops[j].bias, true) != nullptr);
                        if ((all_bias && !has_b) || (none_bias && has_b)) break;
                        ++j;
                    }

                    if (j - i >= 2) {
                        std::vector<mx::array> ws, ss, bs, biases;
                        std::vector<int> out_ids;
                        mx::Shape split_indices;
                        int offset     = 0;
                        bool all_equal = true;
                        for (size_t k = i; k < j; ++k) {
                            const QuantWeight* qk = lookup_quant(ops[k].weight);
                            if (qk->out_features != first_qw->out_features) all_equal = false;
                            ws.push_back(qk->w);
                            ss.push_back(qk->scales);
                            bs.push_back(qk->biases);
                            if (all_bias) biases.push_back(*bind_plan_dense(ops[k].bias, true));
                            out_ids.push_back(get_slot_id(ops[k].out));
                            offset += qk->out_features;
                            if (k + 1 < j) split_indices.push_back(offset);
                        }

                        mx::array fw = mx::concatenate(ws, 0);
                        mx::array fs = mx::concatenate(ss, 0);
                        mx::array fb = mx::concatenate(bs, 0);
                        to_eval.push_back(fw);
                        to_eval.push_back(fs);
                        to_eval.push_back(fb);

                        std::optional<mx::array> opt_bias;
                        if (all_bias) {
                            mx::array fbias = mx::concatenate(biases, 0);
                            to_eval.push_back(fbias);
                            opt_bias = std::move(fbias);
                        }

                        size_t fidx = fused_linears_.size();
                        fused_linears_.push_back(FusedLinear{
                            get_slot_id(shared_in),
                            std::move(out_ids),
                            std::move(split_indices),
                            all_equal ? static_cast<int>(j - i) : 0,
                            QuantWeight{std::move(fw), std::move(fs), std::move(fb),
                                        first_qw->group_size, first_qw->bits, offset, first_qw->in_features, first_qw->mode},
                            std::move(opt_bias)
                        });

                        CompiledStep st;
                        st.kind        = StepKind::FusedLinear;
                        st.orig_op_idx = i;
                        st.fused_idx   = fidx;
                        plan_.push_back(st);
                        i = j;
                        continue;
                    }
                } else if (const mx::array* first_dw = bind_plan_dense(ops[i].weight, true);
                           first_dw && first_dw->ndim() == 2) {
                    size_t j = i + 1;
                    const std::string& shared_in = ops[i].in0;
                    const mx::array* first_b = bind_plan_dense(ops[i].bias, true);
                    bool all_bias  = (first_b != nullptr);
                    bool none_bias = ops[i].bias.empty();

                    while (j < ops.size() &&
                           ops[j].op == OpType::LINEAR &&
                           ops[j].in0 == shared_in &&
                           ops[j].out != shared_in &&
                           ops[j - 1].out != shared_in &&
                           static_cast<int>(j) != compiled.prefill_last_token_slice_op &&
                           lookup_quant(ops[j].weight) == nullptr) {
                        const mx::array* dj = bind_plan_dense(ops[j].weight, true);
                        if (!dj || dj->ndim() != 2 || dj->dtype() != first_dw->dtype() ||
                            dj->shape(1) != first_dw->shape(1)) {
                            break;
                        }
                        const bool has_b = (bind_plan_dense(ops[j].bias, true) != nullptr);
                        if ((all_bias && !has_b) || (none_bias && has_b)) break;
                        ++j;
                    }

                    if (j - i >= 2) {
                        std::vector<mx::array> ws, biases;
                        std::vector<int> out_ids;
                        mx::Shape split_indices;
                        int offset     = 0;
                        bool all_equal = true;
                        for (size_t k = i; k < j; ++k) {
                            const mx::array* dk = bind_plan_dense(ops[k].weight, true);
                            if (dk->shape(0) != first_dw->shape(0)) all_equal = false;
                            ws.push_back(*dk);
                            if (all_bias) biases.push_back(*bind_plan_dense(ops[k].bias, true));
                            out_ids.push_back(get_slot_id(ops[k].out));
                            offset += dk->shape(0);
                            if (k + 1 < j) split_indices.push_back(offset);
                        }

                        mx::array fw = mx::concatenate(ws, 0);
                        to_eval.push_back(fw);

                        std::optional<mx::array> opt_bias;
                        if (all_bias) {
                            mx::array fbias = mx::concatenate(biases, 0);
                            to_eval.push_back(fbias);
                            opt_bias = std::move(fbias);
                        }

                        size_t fidx = fused_dense_linears_.size();
                        fused_dense_linears_.push_back(FusedDenseLinear{
                            get_slot_id(shared_in),
                            std::move(out_ids),
                            std::move(split_indices),
                            all_equal ? static_cast<int>(j - i) : 0,
                            std::move(fw),
                            std::move(opt_bias)
                        });

                        CompiledStep st;
                        st.kind        = StepKind::FusedDenseLinear;
                        st.orig_op_idx = i;
                        st.fused_idx   = fidx;
                        plan_.push_back(st);
                        i = j;
                        continue;
                    }
                }
            }

            // 2a. Fused Gemma-3 Sandwich Norm: RMS_NORM(branch, w_post) -> ADD(x) -> RMS_NORM(x, w_pre) (3 ops -> 1 Metal kernel!)
            if (allow_fuse_epilogues &&
                i + 2 < ops.size() &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op &&
                static_cast<int>(i + 2) != compiled.prefill_last_token_slice_op &&
                ops[i].op == OpType::RMS_NORM &&
                ops[i].attr.head_dim == 0 && !ops[i].weight.empty() &&
                is_res_add_op(ops[i + 1]) &&
                ops[i + 2].op == OpType::RMS_NORM &&
                ops[i + 2].attr.head_dim == 0 && !ops[i + 2].weight.empty() &&
                ops[i + 2].in0 == ops[i + 1].out) {
                const std::string& post_out = ops[i].out;
                std::string x_in_name;
                if (ops[i + 1].in0 == post_out)      x_in_name = ops[i + 1].in1;
                else if (ops[i + 1].in1 == post_out) x_in_name = ops[i + 1].in0;
                const bool post_dead = (ops[i + 1].out == post_out) || !slot_read_after_ir(i + 1, post_out);
                const float eps0 = (i < compiled.op_shapes.size() && compiled.op_shapes[i].eps > 0.0f)
                                       ? compiled.op_shapes[i].eps
                                       : ((ops[i].attr.eps > 0.0f) ? ops[i].attr.eps : cached_rms_eps_);
                const float eps2 = (i + 2 < compiled.op_shapes.size() && compiled.op_shapes[i + 2].eps > 0.0f)
                                       ? compiled.op_shapes[i + 2].eps
                                       : ((ops[i + 2].attr.eps > 0.0f) ? ops[i + 2].attr.eps : cached_rms_eps_);
                if (!x_in_name.empty() && post_dead && std::fabs(eps0 - eps2) <= 1e-12f) {
                    const mx::array* w_post = bind_plan_rmsnorm_weight(ops[i].weight, ops[i].attr.add_one_weight);
                    const mx::array* w_pre  = bind_plan_rmsnorm_weight(ops[i + 2].weight, ops[i + 2].attr.add_one_weight);
                    if (w_post && w_pre && w_post->ndim() == 1 && w_pre->ndim() == 1 &&
                        w_post->shape(0) == w_pre->shape(0) && w_post->shape(0) <= 8192) {
                        FusedPostNormResPreNorm fp;
                        fp.x_in_slot  = get_slot_id(x_in_name);
                        fp.br_in_slot = get_slot_id(ops[i].in0);
                        fp.x_out_slot = get_slot_id(ops[i + 1].out);
                        fp.h_out_slot = get_slot_id(ops[i + 2].out);
                        fp.eps        = eps0;
                        fp.w_post     = w_post;
                        fp.w_pre      = w_pre;
                        fp.eps_arr    = get_or_make_eps_arr(eps0);
                        CompiledStep st;
                        st.kind        = StepKind::FusedPostNormResPreNorm;
                        st.orig_op_idx = i;
                        st.layer_idx   = ops[i].layer_idx;
                        st.fused_idx   = fused_postnorm_res_prenorms_.size();
                        fused_postnorm_res_prenorms_.push_back(fp);
                        plan_.push_back(st);
                        i += 3;
                        continue;
                    }
                }
            }

            // 2. 尝试融合 (RESIDUAL_ADD | EW_ADD)(x, src) -> x + RMS_NORM(x, w) -> xb（量化与密集模型通用，支持 add_one_weight 预计算 1+w）
            if (allow_fuse_epilogues &&
                is_res_add_op(ops[i]) &&
                i + 1 < ops.size() &&
                ops[i + 1].op == OpType::RMS_NORM &&
                ops[i + 1].attr.head_dim == 0 &&
                !ops[i + 1].weight.empty() &&
                ops[i + 1].in0 == ops[i].out &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op) {
                const float norm_eps = (i + 1 < compiled.op_shapes.size() && compiled.op_shapes[i + 1].eps > 0.0f)
                                           ? compiled.op_shapes[i + 1].eps
                                           : ((ops[i + 1].attr.eps > 0.0f) ? ops[i + 1].attr.eps : cached_rms_eps_);
                if (plan_add_rmsnorm_eps < 0.0f) {
                    plan_add_rmsnorm_eps = norm_eps;
                    ensure_compiled_add_rmsnorm(norm_eps);
                }
                if (std::fabs(norm_eps - plan_add_rmsnorm_eps) <= 1e-12f) {
                    if (const mx::array* nw = bind_plan_rmsnorm_weight(ops[i + 1].weight, ops[i + 1].attr.add_one_weight)) {
                        CompiledStep st;
                        st.kind        = StepKind::FusedResidualRmsNorm;
                        st.orig_op_idx = i;
                        st.in0         = get_slot_id(ops[i].in0);
                        st.in1         = get_slot_id(ops[i].in1);
                        st.out         = get_slot_id(ops[i].out);
                        st.out2        = get_slot_id(ops[i + 1].out);
                        st.dw          = nw;
                        st.dbias       = get_or_make_eps_arr(norm_eps);
                        plan_.push_back(st);
                        i += 2;
                        continue;
                    }
                }
            }

            // 2b. 融合 HC_INJECT(hyper, branch, inj_w) -> hyper + HC_PRE_MIX(hyper) -> (mixed, next_inj_w)
            if (ops[i].op == OpType::HC_INJECT &&
                i + 1 < ops.size() &&
                ops[i + 1].op == OpType::HC_PRE_MIX &&
                ops[i + 1].in0 == ops[i].out &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op &&
                cfg_.get_int("n_embd", 0) >= 256 && (cfg_.get_int("n_embd", 0) % 256 == 0)) {
                const OpNode& inj_node = ops[i];
                const OpNode& pre_node = ops[i + 1];
                CompiledStep st;
                st.kind        = StepKind::FusedHcInjectPreMix;
                st.orig_op_idx = i;
                st.op          = OpType::HC_PRE_MIX;
                st.in0         = get_slot_id(inj_node.in0);
                st.in1         = get_slot_id(inj_node.in1);
                st.in2         = get_slot_id(inj_node.in2);
                st.out3        = get_slot_id(inj_node.out);
                st.out         = get_slot_id(pre_node.out);
                st.out2        = get_slot_id(pre_node.out2);
                st.fused_idx   = make_hc_plan(pre_node.weight, st.out2 >= 0);
                plan_.push_back(st);
                i += 2;
                continue;
            }

            // 3. 单算子与 Qwen4 复合模块计划预绑定
            const OpNode& node = ops[i];
            CompiledStep st;
            st.kind        = StepKind::Op;
            st.orig_op_idx = i;
            st.op          = node.op;
            st.layer_idx   = node.layer_idx;
            st.in0         = get_slot_id(node.in0);
            st.in1         = get_slot_id(node.in1);
            st.in2         = get_slot_id(node.in2);
            st.out         = get_slot_id(node.out);
            st.out2        = get_slot_id(node.out2);
            if (node.op == OpType::SLICE_QKV && node.extra_outs.size() >= 2) {
                st.out2 = get_slot_id(node.extra_outs[0]);
                st.out3 = get_slot_id(node.extra_outs[1]);
            } else if (node.op == OpType::TOPK && st.out2 < 0 && !node.extra_outs.empty()) {
                st.out2 = get_slot_id(node.extra_outs[0]);
            }

            if (node.op == OpType::HC_PRE_MIX) {
                st.fused_idx = make_hc_plan(node.weight, st.out2 >= 0);
            } else if (node.op == OpType::PLE_LAYER) {
                const std::string& p = node.weight;
                const int hc = std::max(1, cfg_.get_int("hc_count", 1));
                auto make_grp_w1 = [&](const std::string& key) {
                    mx::array nw = *try_lookup_dense_raw(key);
                    mx::array w1 = mx::reshape(mx::add(mx::array(1.0f, mx::float32), mx::astype(nw, mx::float32)),
                                               {hc, cfg_.get_int("n_embd", 0)});
                    to_eval.push_back(w1);
                    return w1;
                };
                mx::array cw = *try_lookup_dense_raw(p + ".conv1d.weight");
                mx::array cw_dec = mx::transpose(mx::astype(mx::squeeze(cw, -1), mx::float32)); // [K, C]
                to_eval.push_back(cw_dec);
                const int dilation  = std::max(1, cfg_.get_int("ngram_size", 3));
                const int state_len = std::max(1, (cfg_.get_int("ple_conv_kernel_size", 4) - 1) * dilation);
                mx::array cstate = mx::zeros({1, state_len, cfg_.get_int("n_embd", 0) * hc}, mx::bfloat16);
                to_eval.push_back(cstate);

                PlePlan pp{
                    ple_prefix_to_table_.at(p),
                    build_fused_proj({p + ".key_proj.weight", p + ".value_proj.weight"}, to_eval),
                    make_grp_w1(p + ".norm_key.weight"),
                    make_grp_w1(p + ".norm_query.weight"),
                    make_grp_w1(p + ".norm_conv.weight"),
                    cw,
                    std::move(cw_dec),
                    dilation,
                    state_len,
                    std::move(cstate)
                };
                st.fused_idx = ple_plans_.size();
                ple_plans_.push_back(std::move(pp));
                if (ple_step_idx_ < 0) {
                    ple_step_idx_   = static_cast<int>(plan_.size());
                    ple_input_slot_ = st.in0;
                }
            } else if (node.op == OpType::GATED_DELTANET) {
                const std::string& p = node.weight;
                mx::array cw = *try_lookup_dense_raw(p + ".conv1d.weight");
                mx::array cw_dec = mx::transpose(mx::astype(mx::squeeze(cw, -1), mx::float32)); // [4, conv_dim]
                mx::array a_log = *try_lookup_dense_raw(p + ".A_log");
                mx::array neg_exp_a = mx::negative(mx::exp(mx::astype(a_log, mx::float32)));
                mx::array dt_b = mx::astype(*try_lookup_dense_raw(p + ".dt_bias"), mx::float32);
                mx::array nw   = *try_lookup_dense_raw(p + ".norm.weight");
                const int conv_dim  = cfg_.get_int("linear_num_key_heads", 16) * cfg_.get_int("linear_key_head_dim", 128) * 2 +
                                      cfg_.get_int("linear_num_value_heads", 32) * cfg_.get_int("linear_value_head_dim", 128);
                const int state_len = std::max(1, cfg_.get_int("linear_conv_kernel_dim", 4) - 1);
                mx::array cstate = mx::zeros({1, state_len, conv_dim}, mx::bfloat16);
                mx::array sstate = mx::zeros({1, cfg_.get_int("linear_num_value_heads", 32), cfg_.get_int("linear_value_head_dim", 128), cfg_.get_int("linear_key_head_dim", 128)}, mx::float32);
                to_eval.push_back(cw_dec);
                to_eval.push_back(neg_exp_a);
                to_eval.push_back(dt_b);
                to_eval.push_back(cstate);
                to_eval.push_back(sstate);

                GatedDeltaPlan gp{
                    build_fused_proj({p + ".in_proj_qkv.weight", p + ".in_proj_z.weight",
                                      p + ".in_proj_b.weight",   p + ".in_proj_a.weight"}, to_eval),
                    cw,
                    std::move(cw_dec),
                    std::move(neg_exp_a),
                    std::move(dt_b),
                    nw,
                    make_linear_ref(p + ".out_proj.weight"),
                    conv_dim,
                    state_len,
                    std::move(cstate),
                    std::move(sstate)
                };
                st.fused_idx = gdn_plans_.size();
                gdn_plans_.push_back(std::move(gp));
            } else if (node.op == OpType::QSA_ATTENTION) {
                const std::string& p = node.weight;
                auto make_w1_f32 = [&](const std::string& key) {
                    mx::array w = *try_lookup_dense_raw(key);
                    mx::array w1 = mx::add(mx::array(1.0f, mx::float32), mx::astype(w, mx::float32));
                    to_eval.push_back(w1);
                    return w1;
                };
                QsaAttnPlan qp{
                    build_fused_proj({p + ".q_proj.weight", p + ".k_proj.weight",
                                      p + ".v_proj.weight", p + ".indexer.index_qk_proj.weight"}, to_eval),
                    make_w1_f32(p + ".q_norm.weight"),
                    make_w1_f32(p + ".k_norm.weight"),
                    make_w1_f32(p + ".indexer.q_layernorm.weight"),
                    make_w1_f32(p + ".indexer.k_layernorm.weight"),
                    make_linear_ref(p + ".o_proj.weight"),
                    node.layer_idx,
                    &cache_banks_.at(node.cache_refs[0]),
                    &cache_banks_.at(node.cache_refs[1]),
                    &cache_banks_.at(node.cache_refs[2]),
                    std::nullopt
                };
                st.fused_idx = qsa_plans_.size();
                qsa_plans_.push_back(std::move(qp));
            } else if (node.op == OpType::SPARSE_MOE) {
                const std::string& p = node.weight;
                const std::string sg_key = p + ".switch_mlp.gate_proj.weight";
                const std::string su_key = p + ".switch_mlp.up_proj.weight";
                const QuantWeight* sg = lookup_quant(sg_key);
                const QuantWeight* su = lookup_quant(su_key);
                const QuantWeight* sd = lookup_quant(p + ".switch_mlp.down_proj.weight");

                bool can_fuse_gu = (sg && su && sg->bits == su->bits &&
                                    sg->group_size == su->group_size && sg->mode == su->mode &&
                                    sg->w.ndim() == 3 && su->w.ndim() == 3);
                std::optional<QuantWeight> fused_gu;
                if (can_fuse_gu) {
                    mx::array fw = mx::concatenate({sg->w, su->w}, 1);
                    mx::array fs = mx::concatenate({sg->scales, su->scales}, 1);
                    mx::array fb = mx::concatenate({sg->biases, su->biases}, 1);
                    mx::eval({fw, fs, fb});
                    const int gs   = sg->group_size;
                    const int bits = sg->bits;
                    const int outf = sg->out_features + su->out_features;
                    const int inf  = sg->in_features;
                    const std::string mode = sg->mode;
                    fused_gu.emplace(QuantWeight{
                        std::move(fw), std::move(fs), std::move(fb),
                        gs, bits, outf, inf, mode
                    });
                    // 立即释放原未融合的 256-expert gate/up 权重，避免 40 层 MoE 显存翻倍（节省 ~20 GiB）
                    qweights_.erase(sg_key);
                    qweights_.erase(su_key);
                    sg = nullptr;
                    su = nullptr;
                }

                std::optional<mx::array> sh_gate_bf16 = dequant_small_bf16(p + ".shared_expert_gate.weight");
                LinearRef sh_gate_ref = sh_gate_bf16.has_value()
                                            ? LinearRef{}
                                            : make_linear_ref(p + ".shared_expert_gate.weight");

                SparseMoePlan mp{
                    make_linear_ref(p + ".gate.weight"),
                    can_fuse_gu,
                    std::move(fused_gu),
                    sg,
                    su,
                    sd,
                    // 仅融合 shared gate_proj (512) + up_proj (512) -> N=1024 (严格 64 对齐，完整命中 NAX/qmv_fast!)
                    build_fused_proj({p + ".shared_expert.gate_proj.weight",
                                      p + ".shared_expert.up_proj.weight"}, to_eval),
                    std::move(sh_gate_bf16),
                    sh_gate_ref,
                    make_linear_ref(p + ".shared_expert.down_proj.weight")
                };
                st.fused_idx = moe_plans_.size();
                moe_plans_.push_back(std::move(mp));
            } else {
                if (!node.weight.empty()) {
                    if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING || node.op == OpType::CACHE_SET) {
                        auto cit = cache_banks_.find(node.weight);
                        if (cit != cache_banks_.end()) st.cache = &cit->second;
                    } else if (node.op == OpType::RMS_NORM) {
                        st.dw = bind_plan_rmsnorm_weight(node.weight, node.attr.add_one_weight);
                    } else if (node.op == OpType::ROPE_NEOX) {
                        st.dw = try_lookup_dense_raw(node.weight);
                    } else {
                        st.gw = lookup_gguf(node.weight);
                        if (!st.gw) st.qw = lookup_quant(node.weight);
                        if (!st.gw && !st.qw) st.dw = bind_plan_dense(node.weight, true);
                    }
                }
                if (!node.bias.empty()) {
                    st.dbias = bind_plan_dense(node.bias, true);
                }
            }

            plan_.push_back(st);
            ++i;
        }

        // 后处理 Pass 1: 跨模块尾融合（L=1 Decode 将后继 HC_INJECT + partial sum_sq 融进 GDN/QSA/MoE 尾核，
        // 并将后继 FusedHcInjectPreMix 切换为 OTF-RMSNorm 路径，彻底消除 79 次 HC_INJECT_RMSNORM 核启动与屏障）
        const int hc_cfg = std::max(1, cfg_.get_int("hc_count", 1));
        const bool hc_otf_shape_ok = (hc_cfg == 4 && cfg_.get_int("n_embd", 0) == 2048);
        for (size_t k = 0; k + 1 < plan_.size(); ++k) {
            CompiledStep& cur = plan_[k];
            CompiledStep& nxt = plan_[k + 1];
            if (!hc_otf_shape_ok) break;
            if (cur.kind != StepKind::Op || nxt.kind != StepKind::FusedHcInjectPreMix) continue;
            if (cur.op != OpType::GATED_DELTANET && cur.op != OpType::QSA_ATTENTION && cur.op != OpType::SPARSE_MOE) {
                continue;
            }
            if (cur.out < 0 || nxt.in1 != cur.out) continue;
            const auto& hp = hc_plans_[nxt.fused_idx];
            if (!hp.down.qw || hp.down.qw->bits != 8 || hp.down.qw->mode != "affine" ||
                hp.down.qw->scales.dtype() != mx::bfloat16 ||
                !hp.up.qw || hp.up.qw->bits != 8 || hp.up.qw->mode != "affine" ||
                hp.up.qw->scales.dtype() != mx::bfloat16 ||
                hp.up.qw->in_features != 256 ||
                (nxt.out2 >= 0 && !hp.inject_w_bf16.has_value())) {
                continue;
            }
            cur.hc_inject_next  = true;
            cur.hc_hyper_in     = nxt.in0;
            cur.hc_inj_w_in     = nxt.in2;
            cur.hc_hyper_out    = nxt.out3;
            nxt.hc_from_part_sq = true;
        }

        // 后处理 Pass 2: 判定是否可启用跨步 Layer-0 async_eval 流水线（要求 PLE 前仅含至多 1 个 GDN、无 QSA）
        can_pipe_l0_ = false;
        if (ple_step_idx_ > 0 && ple_input_slot_ >= 0) {
            int gdn_before = 0;
            int qsa_before = 0;
            for (int k = 0; k < ple_step_idx_; ++k) {
                if (plan_[static_cast<size_t>(k)].kind == StepKind::Op) {
                    if (plan_[static_cast<size_t>(k)].op == OpType::GATED_DELTANET) ++gdn_before;
                    if (plan_[static_cast<size_t>(k)].op == OpType::QSA_ATTENTION)  ++qsa_before;
                }
            }
            can_pipe_l0_ = (qsa_before == 0 && gdn_before == 1 && !gdn_plans_.empty());
        }

        // 后处理 Pass 3: 记录 Embed / Final HC / LM Head 索引并构建 Qwen4 MTP 1-Layer 投机草案头
        embed_step_idx_      = -1;
        lm_head_step_idx_    = -1;
        lm_head_has_softcap_ = false;
        final_hc_step_idx_   = -1;
        final_hyper_slot_id_ = -1;
        for (size_t k = 0; k < plan_.size(); ++k) {
            if (embed_step_idx_ < 0 && plan_[k].kind == StepKind::Op && plan_[k].op == OpType::EMBEDDING) {
                embed_step_idx_ = static_cast<int>(k);
            }
            if (plan_[k].kind == StepKind::Op && plan_[k].op == OpType::LINEAR && plan_[k].out == logits_slot_id_) {
                lm_head_step_idx_ = static_cast<int>(k);
            }
        }
        if (lm_head_step_idx_ < 0 && plan_.size() >= 2) {
            const CompiledStep& last = plan_.back();
            const CompiledStep& prev = plan_[plan_.size() - 2];
            if (last.kind == StepKind::Op && last.op == OpType::LOGIT_SOFTCAP && last.out == logits_slot_id_ &&
                prev.kind == StepKind::Op && prev.op == OpType::LINEAR && prev.out == last.in0) {
                lm_head_step_idx_    = static_cast<int>(plan_.size() - 2);
                lm_head_has_softcap_ = true;
            }
        }
        if (lm_head_step_idx_ > 0) {
            final_hc_step_idx_ = lm_head_step_idx_ - 1;
            const CompiledStep& fh = plan_[static_cast<size_t>(final_hc_step_idx_)];
            if (fh.kind == StepKind::FusedHcInjectPreMix) {
                final_hyper_slot_id_ = fh.out3;
            } else if (fh.kind == StepKind::Op && fh.op == OpType::HC_PRE_MIX) {
                final_hyper_slot_id_ = fh.in0;
            }
        }

        mtp_ = MtpPlan{};
        if (mtp_requested_ &&
            embed_step_idx_ >= 0 && lm_head_step_idx_ >= 0 && final_hyper_slot_id_ >= 0 &&
            try_lookup_dense_raw("mtp.pre_fc_norm_embedding.weight") != nullptr &&
            try_lookup_dense_raw("mtp.pre_fc_norm_hidden.weight") != nullptr) {
            auto make_w1_f32_flat = [&](const std::string& key) {
                mx::array w  = *try_lookup_dense_raw(key);
                mx::array w1 = mx::add(mx::array(1.0f, mx::float32), mx::astype(w, mx::float32));
                to_eval.push_back(w1);
                return w1;
            };
            auto build_hc_obj = [&](const std::string& p, bool has_inject) -> HcPreMixPlan {
                const int hc = std::max(1, cfg_.get_int("hc_count", 1));
                mx::array nw = *try_lookup_dense_raw(p + ".hc_norm.weight");
                mx::array nw1 = mx::reshape(mx::add(mx::array(1.0f, mx::float32), mx::astype(nw, mx::float32)),
                                            {hc, cfg_.get_int("n_embd", 0)});
                to_eval.push_back(nw1);
                std::optional<mx::array> inj_bf16;
                LinearRef inj_ref{};
                if (has_inject) {
                    inj_bf16 = dequant_small_bf16(p + ".block_inject_weight.weight");
                    if (!inj_bf16.has_value()) {
                        inj_ref = make_linear_ref(p + ".block_inject_weight.weight");
                    }
                }
                return HcPreMixPlan{
                    std::move(nw1),
                    make_linear_ref(p + ".input_mix_weight_down.weight"),
                    make_linear_ref(p + ".input_mix_weight_up.weight"),
                    std::move(inj_bf16),
                    inj_ref
                };
            };

            mtp_.pre_fc_norm_emb_w1    = make_w1_f32_flat("mtp.pre_fc_norm_embedding.weight");
            mtp_.pre_fc_norm_hidden_w1 = make_w1_f32_flat("mtp.pre_fc_norm_hidden.weight");
            mtp_.fc_embedding          = make_linear_ref("mtp.fc_embedding.weight");
            mtp_.fc_hidden             = make_linear_ref("mtp.fc_hidden.weight");

            mtp_.attn_hc.emplace(build_hc_obj("mtp.layers.0.attn_hyper_connection", true));
            mtp_.mlp_hc.emplace(build_hc_obj("mtp.layers.0.mlp_hyper_connection", true));
            mtp_.final_hc.emplace(build_hc_obj("mtp.hyper_connection_mixer", false));

            // MTP 独立 1 层 QSA KV / Indexer 缓存
            const int n_kv = cfg_.get_int("n_head_kv", 0);
            auto init_mtp_kv_bank = [&](CacheBank& bank, bool sdpa_layout, int feat_dim) {
                bank.spec.mode        = CacheMode::Append;
                bank.spec.per_layer   = false;
                bank.spec.n_layers    = 1;
                bank.spec.feature_dim = feat_dim;
                bank.spec.length      = cfg_.get_int("n_ctx", 0);
                bank.spec.dtype       = DType::BF16;
                bank.dtype            = mx::bfloat16;
                bank.sdpa_layout      = sdpa_layout;
                bank.n_head_kv        = n_kv;
                bank.head_dim         = hdim;
                bank.layers.clear();
                bank.layer_capacity.assign(1, 0);
                if (sdpa_layout) {
                    bank.layers.push_back(mx::zeros({1, n_kv, 0, hdim}, mx::bfloat16));
                } else {
                    bank.layers.push_back(mx::zeros({1, 0, feat_dim}, mx::bfloat16));
                }
            };
            init_mtp_kv_bank(mtp_.k_cache,     true,  n_kv * hdim);
            init_mtp_kv_bank(mtp_.v_cache,     true,  n_kv * hdim);
            init_mtp_kv_bank(mtp_.idx_k_cache, false, cfg_.get_int("indexer_head_dim", 128));

            const std::string ap = "mtp.layers.0.self_attn";
            mtp_.qsa.emplace(QsaAttnPlan{
                build_fused_proj({ap + ".q_proj.weight", ap + ".k_proj.weight",
                                  ap + ".v_proj.weight", ap + ".indexer.index_qk_proj.weight"}, to_eval),
                make_w1_f32_flat(ap + ".q_norm.weight"),
                make_w1_f32_flat(ap + ".k_norm.weight"),
                make_w1_f32_flat(ap + ".indexer.q_layernorm.weight"),
                make_w1_f32_flat(ap + ".indexer.k_layernorm.weight"),
                make_linear_ref(ap + ".o_proj.weight"),
                0,
                &mtp_.k_cache,
                &mtp_.v_cache,
                &mtp_.idx_k_cache,
                std::nullopt
            });

            const std::string mp_pfx = "mtp.layers.0.mlp";
            const std::string sg_key = mp_pfx + ".switch_mlp.gate_proj.weight";
            const std::string su_key = mp_pfx + ".switch_mlp.up_proj.weight";
            const QuantWeight* sg = lookup_quant(sg_key);
            const QuantWeight* su = lookup_quant(su_key);
            const QuantWeight* sd = lookup_quant(mp_pfx + ".switch_mlp.down_proj.weight");
            bool can_fuse_gu = (sg && su && sg->bits == su->bits &&
                                sg->group_size == su->group_size && sg->mode == su->mode &&
                                sg->w.ndim() == 3 && su->w.ndim() == 3);
            std::optional<QuantWeight> fused_gu;
            if (can_fuse_gu) {
                mx::array fw = mx::concatenate({sg->w, su->w}, 1);
                mx::array fs = mx::concatenate({sg->scales, su->scales}, 1);
                mx::array fb = mx::concatenate({sg->biases, su->biases}, 1);
                mx::eval({fw, fs, fb});
                const int gs = sg->group_size, bits = sg->bits;
                const int outf = sg->out_features + su->out_features, inf = sg->in_features;
                const std::string mode = sg->mode;
                fused_gu.emplace(QuantWeight{
                    std::move(fw), std::move(fs), std::move(fb),
                    gs, bits, outf, inf, mode
                });
                qweights_.erase(sg_key);
                qweights_.erase(su_key);
                sg = nullptr;
                su = nullptr;
            }
            std::optional<mx::array> sh_gate_bf16 = dequant_small_bf16(mp_pfx + ".shared_expert_gate.weight");
            LinearRef sh_gate_ref = sh_gate_bf16.has_value()
                                        ? LinearRef{}
                                        : make_linear_ref(mp_pfx + ".shared_expert_gate.weight");
            mtp_.moe.emplace(SparseMoePlan{
                make_linear_ref(mp_pfx + ".gate.weight"),
                can_fuse_gu,
                std::move(fused_gu),
                sg,
                su,
                sd,
                build_fused_proj({mp_pfx + ".shared_expert.gate_proj.weight",
                                  mp_pfx + ".shared_expert.up_proj.weight"}, to_eval),
                std::move(sh_gate_bf16),
                sh_gate_ref,
                make_linear_ref(mp_pfx + ".shared_expert.down_proj.weight")
            });

            mtp_.ready = true;
            if (mtp_n_drafts_ <= 0) {
                std::fprintf(stderr, "[llmoo/mlx] MTP speculative drafter ready (1-layer QSA+MoE, K_draft=auto[1..3]).\n");
            } else {
                std::fprintf(stderr, "[llmoo/mlx] MTP speculative drafter ready (1-layer QSA+MoE, K_draft=%d, block_size=%d).\n",
                            mtp_n_drafts_, mtp_n_drafts_ + 1);
            }
        }

        for (size_t k = 0; k < plan_.size(); ++k) {
            plan_[k].orig_op_end = (k + 1 < plan_.size()) ? plan_[k + 1].orig_op_idx : ops.size();
        }
        num_slots_ = slot_ids_.size();
        if (!to_eval.empty()) mx::eval(to_eval);
#if LLMOO_MLX_DIRECT_METAL
        build_fast_decode_plan(compiled);
#endif
    }

    struct HcInjectFuseTarget {
        const mx::array*          hyper_in       = nullptr;
        const mx::array*          inj_w          = nullptr;
        std::optional<mx::array>* hyper_out_slot = nullptr;
        std::optional<mx::array>* part_sq_slot   = nullptr;
    };

    // ========================================================================
    // Qwen4 复合模块热路径执行
    // ========================================================================
    mx::array run_qwen4_rmsnorm(const mx::array& x,
                                const mx::array& w1_f32,
                                const mx::Shape& out_shape,
                                int              D,
                                int              G,
                                int              row_stride) {
        const int tg = (D >= 256) ? 256 : 128;
        int n_rows = 1;
        for (size_t i = 0; i + 1 < out_shape.size(); ++i) n_rows *= out_shape[i];
        if (G > 1 && out_shape.back() == G * D) {
            n_rows *= G;
        }
        return kernel_qwen4_rmsnorm_(
            {x, w1_f32, eps_arr_},
            {out_shape},
            {x.dtype()},
            {tg, n_rows, 1},
            {tg, 1, 1},
            {{"D", D}, {"G", G}, {"ROW_STRIDE", row_stride}, {"TG", tg}},
            std::nullopt, false, {})[0];
    }

    mx::array run_small_proj_gate(const mx::array& x,
                                  const mx::array& w_bf16,
                                  bool             is_hc) {
        const int L     = x.shape(1);
        const int K     = x.shape(2);
        const int n_out = w_bf16.shape(0);
        const int tg    = 256;
        return kernel_small_proj_gate_(
            {x, w_bf16},
            {{1, L, n_out}},
            {x.dtype()},
            {tg, L * n_out, 1},
            {tg, 1, 1},
            {{"K", K}, {"N_OUT", n_out}, {"TG", tg}, {"IS_HC", is_hc}},
            std::nullopt, false, {})[0];
    }

    mx::array run_ple_layer(PlePlan&                    pp,
                            const mx::array&            hyper,
                            const std::vector<int32_t>& host_tokens,
                            bool                        save_verify = false) {
        const int L  = hyper.shape(1);
        const int hc = std::max(1, cfg_.get_int("hc_count", 1));
        const int d  = cfg_.get_int("n_embd", 0);

        // 1. 零 GPU 同步 N-gram 查表（SSD pread / RAM 切片 -> [1, L, ple_embed_dim] BF16）
        mx::array emb = ple_tables_[pp.table_idx].lookup_and_update(host_tokens);

        // 2. key_proj + value_proj
        auto kv = pp.kv_proj.apply(emb);
        mx::array keys    = mx::reshape(run_qwen4_rmsnorm(kv[0], pp.norm_key_w1, {1, L, hc * d}, d, hc, d), {1, L, hc, d});
        mx::array values  = kv[1]; // [1, L, D]
        mx::array queries = mx::reshape(run_qwen4_rmsnorm(hyper, pp.norm_query_w1, {1, L, hc * d}, d, hc, d), {1, L, hc, d});

        // 3. signed-sqrt sigmoid gate
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
        mx::array gate = mx::multiply(mx::sum(mx::multiply(keys, queries), -1, true), mx::array(inv_sqrt_d, keys.dtype()));
        gate = mx::multiply(mx::sign(gate), mx::sqrt(mx::maximum(mx::abs(gate), mx::array(1e-6f, gate.dtype()))));
        mx::array gated_values = mx::reshape(mx::multiply(mx::sigmoid(gate), mx::expand_dims(values, -2)), {1, L, hc * d});
        mx::array normed       = run_qwen4_rmsnorm(gated_values, pp.norm_conv_w1, {1, L, hc * d}, d, hc, d);

        // 4. dilated causal depthwise conv1d (kernel=4, dilation=3, rolling state_len=9) + silu
        mx::array conv_in = mx::concatenate({pp.conv_state, normed}, 1); // [1, 9 + L, 8192]
        if (save_verify) {
            pp.verify_conv_in = conv_in;
        }
        const int total_t = conv_in.shape(1);
        pp.conv_state = mx::slice(conv_in, {0, total_t - pp.state_len, 0}, {1, total_t, conv_in.shape(2)});

        mx::array conv_out = mx::array(0.0f);
        if (L == 1) {
            const int C = conv_in.shape(2);
            conv_out = kernel_decode_conv_silu_(
                {conv_in, pp.conv_w_decode},
                {{1, 1, C}},
                {conv_in.dtype()},
                {C, 1, 1},
                {256, 1, 1},
                {{"KS", cfg_.get_int("ple_conv_kernel_size", 4)}, {"STRIDE", pp.dilation}, {"C", C}},
                std::nullopt, false, {})[0];
        } else {
            mx::array c = mx::conv1d(conv_in, pp.conv1d_w, /*stride=*/1, /*padding=*/0,
                                     /*dilation=*/pp.dilation, /*groups=*/hc * d);
            conv_out = mx::multiply(c, mx::sigmoid(c));
        }
        return mx::add(hyper, mx::add(gated_values, conv_out));
    }

    mx::array run_gated_deltanet(GatedDeltaPlan&           gp,
                                 const mx::array&          mixed,
                                 const HcInjectFuseTarget* hc_fuse     = nullptr,
                                 bool                      save_verify = false) {
        const int L  = mixed.shape(1);
        const int hk = cfg_.get_int("linear_num_key_heads", 16);
        const int dk = cfg_.get_int("linear_key_head_dim", 128);
        const int hv = cfg_.get_int("linear_num_value_heads", 32);
        const int dv = cfg_.get_int("linear_value_head_dim", 128);
        const int key_dim = hk * dk;

        auto projs = gp.in_proj.apply(mixed);
        const mx::array& mixed_qkv = projs[0]; // [1, L, 8192]
        const mx::array& z_flat    = projs[1]; // [1, L, 4096]
        const mx::array& b         = projs[2]; // [1, L, 32]
        const mx::array& a         = projs[3]; // [1, L, 32]

        mx::array y = mx::array(0.0f);
        if (!save_verify && L == 1 && dk == dv && gp.state_len == 3 && mixed.dtype() == mx::bfloat16) {
            // Decode 极致融合路径：单 Metal 核同时完成 conv_state 滚动 + 4-tap conv1d + SiLU + Q/K L2 Norm + g/beta
            auto pre = kernel_gdn_decode_prework_(
                {mixed_qkv, gp.conv_state, gp.conv_w_decode, a, b, gp.neg_exp_a_log, gp.dt_bias_f32},
                {{1, 1, hk, dk}, {1, 1, hk, dk}, {1, 1, hv, dv},
                 {1, gp.state_len, gp.conv_dim}, {1, 1, hv}, {1, 1, hv}},
                {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::float32, mx::float32},
                {dk, 2 * hk + hv + 1, 1},
                {dk, 1, 1},
                {{"HK", hk}, {"HV", hv}, {"DK", dk}, {"CONV_DIM", gp.conv_dim}},
                std::nullopt, false, {});
            gp.conv_state = std::move(pre[3]);
            auto gdu = mx::fast::gated_delta_update(pre[0], pre[1], pre[2], pre[4], pre[5], gp.ssm_state);
            y = std::move(gdu[0]);
            gp.ssm_state = std::move(gdu[1]);
        } else if (L >= 2 && L <= 4 && dk == dv && gp.state_len == 3 && mixed.dtype() == mx::bfloat16) {
            // MTP Verify (L=2..4) 极速融合路径：单核完成 conv_in 拼接 + 4-tap conv1d + SiLU + Q/K L2 Norm + g/beta
            auto pre = kernel_gdn_batch_prework_(
                {mixed_qkv, gp.conv_state, gp.conv_w_decode, a, b, gp.neg_exp_a_log, gp.dt_bias_f32},
                {{1, L, hk, dk}, {1, L, hk, dk}, {1, L, hv, dv},
                 {1, gp.state_len + L, gp.conv_dim}, {1, L, hv}, {1, L, hv}},
                {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::float32, mx::float32},
                {dk, 2 * hk + hv + 1, 1},
                {dk, 1, 1},
                {{"HK", hk}, {"HV", hv}, {"DK", dk}, {"CONV_DIM", gp.conv_dim}, {"L_TOK", L}},
                std::nullopt, false, {});
            if (save_verify) {
                gp.verify_conv_in = pre[3];
            }
            gp.conv_state = mx::slice(pre[3], {0, L, 0}, {1, gp.state_len + L, gp.conv_dim});
            auto gdu = mx::fast::gated_delta_update(
                pre[0], pre[1], pre[2], pre[4], pre[5], gp.ssm_state,
                /*mask=*/std::nullopt, /*state_at=*/std::nullopt, /*intermediate_states=*/save_verify);
            y = std::move(gdu[0]);
            if (save_verify) {
                gp.verify_ssm_states = std::move(gdu[1]);
                gp.ssm_state = mx::squeeze(
                    mx::slice(*gp.verify_ssm_states, {L - 1, 0, 0, 0, 0}, {L, 1, hv, dv, dk}), 0);
            } else {
                gp.ssm_state = std::move(gdu[1]);
            }
        } else {
            // Prefill 路径：原生 conv1d + 单核 Q/K L2 Norm + Metal 4 NAX 分块 gated_delta_update
            mx::array conv_in = mx::concatenate({gp.conv_state, mixed_qkv}, 1);
            if (save_verify) {
                gp.verify_conv_in = conv_in;
            }
            const int total_t = conv_in.shape(1);
            gp.conv_state = mx::slice(conv_in, {0, total_t - gp.state_len, 0}, {1, total_t, gp.conv_dim});

            mx::array c        = mx::conv1d(conv_in, gp.conv1d_w, 1, 0, 1, gp.conv_dim);
            mx::array conv_out = mx::multiply(c, mx::sigmoid(c));

            auto qk_norm = kernel_delta_qk_norm_(
                {conv_out},
                {{1, L, hk, dk}, {1, L, hk, dk}},
                {conv_out.dtype(), conv_out.dtype()},
                {dk, L * hk, 2},
                {dk, 1, 1},
                {{"HK", hk}, {"DK", dk}, {"CONV_DIM", gp.conv_dim}},
                std::nullopt, false, {});
            mx::array v  = mx::reshape(mx::slice(conv_out, {0, 0, 2 * key_dim}, {1, L, gp.conv_dim}), {1, L, hv, dv});
            auto      gb = compiled_delta_g_beta_({gp.neg_exp_a_log, a, b, gp.dt_bias_f32});
            auto gdu = mx::fast::gated_delta_update(
                qk_norm[0], qk_norm[1], v, gb[0], gb[1], gp.ssm_state,
                /*mask=*/std::nullopt, /*state_at=*/std::nullopt, /*intermediate_states=*/save_verify);
            y = std::move(gdu[0]);
            if (save_verify) {
                gp.verify_ssm_states = std::move(gdu[1]); // [L, 1, Hv, Dv, Dk]
                gp.ssm_state = mx::squeeze(
                    mx::slice(*gp.verify_ssm_states, {L - 1, 0, 0, 0, 0}, {L, 1, hv, dv, dk}), 0);
            } else {
                gp.ssm_state = std::move(gdu[1]);
            }
        }

        // 5. RMSNormGated + out_proj（Qwen3.5 使用 silu(z) 门控，Qwen4 使用 sigmoid(z) 融合核）
        const bool is_qwen3_5_gdn = (cfg_.arch.rfind("qwen3_5", 0) == 0);
        mx::array normed = is_qwen3_5_gdn
            ? [&]() {
                  mx::array yn = mx::astype(mx::fast::rms_norm(y, gp.norm_w, cfg_.get_float("rms_eps", 1e-6f)), mx::float32);
                  mx::array z4 = mx::astype(mx::reshape(z_flat, {1, L, hv, dv}), mx::float32);
                  mx::array g  = mx::multiply(z4, mx::sigmoid(z4));
                  return mx::astype(mx::reshape(mx::multiply(yn, g), {1, L, hv * dv}), y.dtype());
              }()
            : ((dv == 128 && y.dtype() == mx::bfloat16)
                   ? kernel_rmsnorm_gated_sigmoid_(
                         {y, z_flat, gp.norm_w, eps_arr_},
                         {{1, L, hv * dv}},
                         {y.dtype()},
                         {dv, L * hv, 1},
                         {dv, 1, 1},
                         {{"DV", dv}},
                         std::nullopt, false, {})[0]
                   : mx::reshape(compiled_rmsnorm_gated_sigmoid_({y, mx::reshape(z_flat, {1, L, hv, dv}), gp.norm_w})[0],
                                 {1, L, hv * dv}));

        const int hc = std::max(1, cfg_.get_int("hc_count", 1));
        const int d  = cfg_.get_int("n_embd", 0);
        const int k_in = hv * dv;
        if (L == 1 && hc_fuse && normed.dtype() == mx::bfloat16 && hc == 4 && d == 2048 &&
            gp.out_proj.qw && gp.out_proj.qw->bits == 8 && gp.out_proj.qw->mode == "affine" &&
            gp.out_proj.qw->scales.dtype() == mx::bfloat16 &&
            (k_in % 256 == 0) && gp.out_proj.qw->group_size >= 8 && (256 % gp.out_proj.qw->group_size == 0)) {
            auto res = kernel_outproj_hc_inject_(
                {normed, gp.out_proj.qw->w, gp.out_proj.qw->scales, gp.out_proj.qw->biases,
                 *hc_fuse->hyper_in, *hc_fuse->inj_w},
                {{1, 1, hc * d}, {hc, d / 4}},
                {mx::bfloat16, mx::float32},
                {64, d / 4, 1},
                {64, 1, 1},
                {{"K", k_in}, {"GS", gp.out_proj.qw->group_size}, {"D", d}, {"HC", hc}},
                std::nullopt, false, {});
            *hc_fuse->hyper_out_slot = std::move(res[0]);
            *hc_fuse->part_sq_slot   = std::move(res[1]);
            return mx::array(0.0f);
        }
        if (hc_fuse) hc_fuse->part_sq_slot->reset();
        return gp.out_proj.apply(normed);
    }

    mx::array run_qsa_attention(QsaAttnPlan&              qp,
                                const mx::array&          mixed,
                                int                       n_past,
                                const HcInjectFuseTarget* hc_fuse = nullptr) {
        const int L        = mixed.shape(1);
        const int n_head   = cfg_.get_int("n_head", 0);
        const int n_kv     = cfg_.get_int("n_head_kv", 0);
        const int hdim     = resolve_head_dim();
        const int rope_dim = static_cast<int>(std::lround(static_cast<float>(hdim) * cfg_.get_float("partial_rotary_factor", 1.0f)));
        const int idx_nh   = cfg_.get_int("indexer_n_heads", 4);
        const int idx_hd   = cfg_.get_int("indexer_head_dim", 128);
        const int comp_r   = std::max(1, cfg_.get_int("indexer_compress_ratio", 4));
        const int blk_topk = std::max(1, cfg_.get_int("indexer_budget", 2048) / comp_r);

        auto projs = qp.qkv_idx_proj.apply(mixed);
        const mx::array& q_raw   = projs[0]; // [1, L, n_head * hdim * 2]
        const mx::array& k_raw   = projs[1]; // [1, L, n_kv * hdim]
        const mx::array& v_raw   = projs[2]; // [1, L, n_kv * hdim]
        const mx::array& idx_raw = projs[3]; // [1, L, (idx_nh + 1) * idx_hd]

        // 1 & 2. Q/K RMSNorm + Partial NeoX RoPE（Decode / MTP Verify L=1..4 单核 4->1 零转置零拷贝）
        mx::array queries = mx::array(0.0f);
        mx::array keys    = mx::array(0.0f);
        mx::array values  = mx::array(0.0f);
        if (L >= 1 && L <= 4 && q_raw.dtype() == mx::bfloat16 && k_raw.dtype() == mx::bfloat16 &&
            hdim == 256 && rope_dim > 0 && rope_dim <= hdim && (rope_dim % 2 == 0)) {
            mx::array pos_arr(&n_past, {1}, mx::int32);
            auto qk_r = kernel_qsa_qk_norm_rope_(
                {q_raw, k_raw, qp.q_norm_w1, qp.k_norm_w1, eps_arr_, rope_inv_freq_, pos_arr},
                {{1, n_head, L, hdim}, {1, n_kv, L, hdim}},
                {mx::bfloat16, mx::bfloat16},
                {hdim, n_head + n_kv, L},
                {hdim, 1, 1},
                {{"N_HEAD", n_head}, {"N_KV", n_kv}, {"HDIM", hdim}, {"ROPE_DIM", rope_dim}, {"L_TOK", L}},
                std::nullopt, false, {});
            queries = std::move(qk_r[0]);
            keys    = std::move(qk_r[1]);
            values  = (L == 1)
                          ? mx::reshape(v_raw, {1, n_kv, 1, hdim})
                          : mx::transpose(mx::reshape(v_raw, {1, L, n_kv, hdim}), {0, 2, 1, 3});
        } else {
            mx::array q_normed = run_qwen4_rmsnorm(q_raw, qp.q_norm_w1, {1, L, n_head, hdim}, hdim, 1, hdim * 2);
            queries = mx::transpose(q_normed, {0, 2, 1, 3});
            keys    = mx::transpose(run_qwen4_rmsnorm(k_raw, qp.k_norm_w1, {1, L, n_kv, hdim}, hdim, 1, hdim), {0, 2, 1, 3});
            values  = mx::transpose(mx::reshape(v_raw, {1, L, n_kv, hdim}), {0, 2, 1, 3});
            queries = mx::fast::rope(queries, rope_dim, false, cfg_.get_float("rope_base", 1000000.0f), 1.0f, n_past);
            keys    = mx::fast::rope(keys,    rope_dim, false, cfg_.get_float("rope_base", 1000000.0f), 1.0f, n_past);
        }

        // 3. 更新 KV Cache 与 QSA Indexer 原始 Key Cache
        keys   = update_cache_append(*qp.k_cache, qp.layer_idx, std::move(keys),   L, n_past);
        values = update_cache_append(*qp.v_cache, qp.layer_idx, std::move(values), L, n_past);

        mx::array idx_qk = mx::reshape(idx_raw, {1, L, idx_nh + 1, idx_hd});
        mx::array idx_k_new = mx::reshape(mx::slice(idx_qk, {0, 0, idx_nh, 0}, {1, L, idx_nh + 1, idx_hd}), {1, L, idx_hd});
        mx::array idx_k_all = update_cache_append(*qp.idx_k_cache, qp.layer_idx, std::move(idx_k_new), L, n_past);

        const int key_len = n_past + L;
        const int max_complete_blocks = key_len / comp_r;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hdim));

        mx::array attn_out = mx::array(0.0f);
        // 4. QSA 稀疏选择：当完整块数 <= block_topk (key_len <= 2048) 时等价于标准因果 Flash Attention！
        if (max_complete_blocks <= blk_topk) {
            attn_out = mx::fast::scaled_dot_product_attention(
                queries, keys, values, attn_scale, -1, L > 1 ? "causal" : "");
        } else {
            // 超长上下文 (> 2048)：完整 QSA Indexer 块池化 + ReLU 打分 + Top-K 稀疏掩码
            mx::array idx_q = mx::slice(idx_qk, {0, 0, 0, 0}, {1, L, idx_nh, idx_hd});
            idx_q = mx::transpose(run_qwen4_rmsnorm(idx_q, qp.idx_q_norm_w1, {1, L, idx_nh, idx_hd}, idx_hd, 1, idx_hd), {0, 2, 1, 3});
            idx_q = mx::fast::rope(idx_q, rope_dim, false, cfg_.get_float("rope_base", 1000000.0f), 1.0f, n_past);

            const int first_new_blk = qp.cached_block_keys.has_value() ? qp.cached_block_keys->shape(2) : 0;
            mx::array pooled = mx::array(0.0f);
            if (max_complete_blocks > first_new_blk) {
                const int new_blks = max_complete_blocks - first_new_blk;
                mx::array slice_k = mx::slice(idx_k_all, {0, first_new_blk * comp_r, 0},
                                              {1, max_complete_blocks * comp_r, idx_hd});
                mx::array blk_mean = mx::astype(
                    mx::mean(mx::astype(mx::reshape(slice_k, {1, new_blks, comp_r, idx_hd}), mx::float32), 2),
                    idx_k_all.dtype());
                mx::array blk_norm = mx::expand_dims(
                    run_qwen4_rmsnorm(blk_mean, qp.idx_k_norm_w1, {1, new_blks, idx_hd}, idx_hd, 1, idx_hd), 1);
                blk_norm = mx::fast::rope(blk_norm, rope_dim, false, cfg_.get_float("rope_base", 1000000.0f),
                                          static_cast<float>(comp_r), first_new_blk);
                pooled = (qp.cached_block_keys.has_value() && first_new_blk > 0)
                             ? mx::concatenate({*qp.cached_block_keys, blk_norm}, 2)
                             : blk_norm;
                qp.cached_block_keys = pooled;
            } else {
                pooled = *qp.cached_block_keys;
            }

            mx::array scores = mx::matmul(mx::astype(idx_q, mx::float32),
                                          mx::transpose(mx::astype(pooled, mx::float32), {0, 1, 3, 2}));
            scores = mx::multiply(mx::sum(mx::maximum(scores, mx::array(0.0f, mx::float32)), 1),
                                  mx::array(1.0f / std::sqrt(static_cast<float>(idx_hd)), mx::float32));

            mx::array q_ends = mx::add(mx::arange(L, mx::int32), mx::array(n_past + 1, mx::int32)); // [L]
            mx::array comp_counts = mx::floor_divide(q_ends, mx::array(comp_r, mx::int32));         // [L]
            mx::array blk_ids = mx::arange(max_complete_blocks, mx::int32);                         // [B]
            mx::array valid_b = mx::less(mx::reshape(blk_ids, {1, 1, max_complete_blocks}),
                                         mx::reshape(comp_counts, {1, L, 1}));
            scores = mx::where(valid_b, scores, mx::array(-INFINITY, mx::float32));

            mx::array sel_blks = mx::slice(
                mx::argpartition(scores, -blk_topk, -1),
                {0, 0, max_complete_blocks - blk_topk},
                {1, L, max_complete_blocks});
            sel_blks = mx::astype(sel_blks, mx::int32);
            sel_blks = mx::where(mx::less(sel_blks, mx::reshape(comp_counts, {1, L, 1})),
                                 sel_blks, mx::array(max_complete_blocks, mx::int32));

            mx::array offsets = mx::arange(comp_r, mx::int32);
            mx::array tok_idx = mx::reshape(
                mx::add(mx::multiply(mx::expand_dims(sel_blks, -1), mx::array(comp_r, mx::int32)),
                        mx::reshape(offsets, {1, 1, 1, comp_r})),
                {1, L, blk_topk * comp_r});
            mx::array valid_t = mx::less(tok_idx, mx::array(key_len, mx::int32));
            tok_idx = mx::where(valid_t, tok_idx, mx::array(key_len, mx::int32));

            mx::array mask_ext = mx::put_along_axis(
                mx::zeros({1, L, key_len + 1}, mx::bool_), tok_idx, valid_t, -1);
            mx::array sel_mask = mx::slice(mask_ext, {0, 0, 0}, {1, L, key_len});

            mx::array t_all = mx::reshape(mx::arange(key_len, mx::int32), {1, 1, key_len});
            mx::array tail_start = mx::reshape(mx::multiply(comp_counts, mx::array(comp_r, mx::int32)), {1, L, 1});
            mx::array q_end_3d   = mx::reshape(q_ends, {1, L, 1});
            mx::array tail_m     = mx::logical_and(mx::greater_equal(t_all, tail_start), mx::less(t_all, q_end_3d));
            mx::array causal_m   = mx::less(t_all, q_end_3d);
            mx::array use_sparse = mx::greater(mx::reshape(comp_counts, {1, L, 1}), mx::array(blk_topk, mx::int32));
            mx::array final_mask = mx::expand_dims(mx::where(use_sparse, mx::logical_or(sel_mask, tail_m), causal_m), 1);

            attn_out = mx::fast::scaled_dot_product_attention(
                queries, keys, values, attn_scale, -1, "", final_mask);
        }

        const int hc   = std::max(1, cfg_.get_int("hc_count", 1));
        const int d    = cfg_.get_int("n_embd", 0);
        const int k_in = n_head * hdim;
        if (L == 1 && hc_fuse && attn_out.dtype() == mx::bfloat16 && q_raw.dtype() == mx::bfloat16 &&
            hdim == 256 && hc == 4 && d == 2048 && (k_in % 256 == 0) &&
            qp.o_proj.qw && qp.o_proj.qw->bits == 8 && qp.o_proj.qw->mode == "affine" &&
            qp.o_proj.qw->scales.dtype() == mx::bfloat16 &&
            qp.o_proj.qw->group_size >= 8 && (256 % qp.o_proj.qw->group_size == 0)) {
            auto res = kernel_qsa_oproj_hc_inject_(
                {attn_out, q_raw, qp.o_proj.qw->w, qp.o_proj.qw->scales, qp.o_proj.qw->biases,
                 *hc_fuse->hyper_in, *hc_fuse->inj_w},
                {{1, 1, hc * d}, {hc, d / 4}},
                {mx::bfloat16, mx::float32},
                {64, d / 4, 1},
                {64, 1, 1},
                {{"K", k_in}, {"GS", qp.o_proj.qw->group_size}, {"D", d}, {"HC", hc}},
                std::nullopt, false, {});
            *hc_fuse->hyper_out_slot = std::move(res[0]);
            *hc_fuse->part_sq_slot   = std::move(res[1]);
            return mx::array(0.0f);
        }
        if (hc_fuse) hc_fuse->part_sq_slot->reset();

        mx::array gate   = mx::slice(mx::reshape(q_raw, {1, L, n_head, hdim * 2}),
                                     {0, 0, 0, hdim}, {1, L, n_head, hdim * 2});
        mx::array attn_t = mx::transpose(attn_out, {0, 2, 1, 3}); // [1, L, n_head, hdim]
        mx::array gated  = mx::reshape(compiled_mul_sigmoid_({attn_t, gate})[0], {1, L, n_head * hdim});
        return qp.o_proj.apply(gated);
    }

    mx::array run_sparse_moe(const SparseMoePlan&      mp,
                             const mx::array&          x,
                             const HcInjectFuseTarget* hc_fuse = nullptr) {
        const int L = x.shape(1);
        const int D = x.shape(2);
        const int K = cfg_.get_int("num_experts_per_tok", 8);

        // 1. Decode 极致 3-Stage 融合路径（router_gemv -> inline softmax+top-K+gate+up+SwiGLU -> 9-SG parallel down+combine[+HC_INJECT]）
        if (L == 1 && x.dtype() == mx::bfloat16 && cfg_.get_int("num_experts", 256) == 256 &&
            mp.gate.dw && mp.gate.dw->dtype() == mx::bfloat16 &&
            mp.fused_switch_gu && mp.switch_gu_fused.has_value() && mp.switch_down &&
            mp.shared_gu.fused && mp.shared_gu.fused_qw.has_value() &&
            mp.shared_down.qw && mp.shared_gate_bf16.has_value() &&
            mp.switch_gu_fused->bits == 8 && mp.switch_gu_fused->mode == "affine" &&
            mp.switch_gu_fused->scales.dtype() == mx::bfloat16 &&
            mp.switch_down->bits == 8 && mp.switch_down->mode == "affine" &&
            mp.switch_down->scales.dtype() == mx::bfloat16 &&
            mp.shared_gu.fused_qw->bits == 8 && mp.shared_gu.fused_qw->mode == "affine" &&
            mp.shared_gu.fused_qw->scales.dtype() == mx::bfloat16 &&
            mp.shared_down.qw->bits == 8 && mp.shared_down.qw->mode == "affine" &&
            mp.shared_down.qw->scales.dtype() == mx::bfloat16 &&
            (D % 256 == 0)) {
            const auto& qr_gu = *mp.switch_gu_fused;
            const auto& qs_gu = *mp.shared_gu.fused_qw;
            const auto& qr_dn = *mp.switch_down;
            const auto& qs_dn = *mp.shared_down.qw;
            const int inter = qr_gu.out_features / 2;
            if (qs_gu.out_features == 2 * inter && inter == 512) {
                mx::array logits = kernel_router_gemv_(
                    {x, *mp.gate.dw},
                    {{1, 1, cfg_.get_int("num_experts", 256)}},
                    {mx::bfloat16},
                    {128, cfg_.get_int("num_experts", 256) / 4, 1},
                    {128, 1, 1},
                    {{"D", D}},
                    std::nullopt, false, {})[0];
                auto st1 = kernel_moe_qmv_gu_swiglu_(
                    {x, logits, qr_gu.w, qr_gu.scales, qr_gu.biases,
                     qs_gu.w, qs_gu.scales, qs_gu.biases, *mp.shared_gate_bf16},
                    {{K + 1, inter}, {1, 1, 1}, {K}, {K}},
                    {mx::bfloat16, mx::bfloat16, mx::uint32, mx::bfloat16},
                    {128, inter / 8, K + 1},
                    {128, 1, 1},
                    {{"D", D}, {"INTER", inter}, {"K_EXP", K},
                     {"GS_R", qr_gu.group_size}, {"GS_S", qs_gu.group_size},
                     {"NORM_TOPK", cfg_.get_bool("norm_topk_prob", true)}},
                    std::nullopt, false, {});
                const int tg2 = (K + 1) * 32;
                const int hc  = std::max(1, cfg_.get_int("hc_count", 1));
                if (hc_fuse && hc == 4 && D == 2048) {
                    auto res = kernel_moe_qmv_down_combine_hc_(
                        {st1[0], st1[2], st1[3], st1[1],
                         qr_dn.w, qr_dn.scales, qr_dn.biases,
                         qs_dn.w, qs_dn.scales, qs_dn.biases,
                         *hc_fuse->hyper_in, *hc_fuse->inj_w},
                        {{1, 1, hc * D}, {hc, D / 4}},
                        {mx::bfloat16, mx::float32},
                        {tg2, D / 4, 1},
                        {tg2, 1, 1},
                        {{"D", D}, {"INTER", inter}, {"K_EXP", K},
                         {"GS_R", qr_dn.group_size}, {"GS_S", qs_dn.group_size}, {"HC", hc}},
                        std::nullopt, false, {});
                    *hc_fuse->hyper_out_slot = std::move(res[0]);
                    *hc_fuse->part_sq_slot   = std::move(res[1]);
                    return mx::array(0.0f);
                }
                if (hc_fuse) hc_fuse->part_sq_slot->reset();
                return kernel_moe_qmv_down_combine_(
                    {st1[0], st1[2], st1[3], st1[1],
                     qr_dn.w, qr_dn.scales, qr_dn.biases,
                     qs_dn.w, qs_dn.scales, qs_dn.biases},
                    {{1, 1, D}},
                    {mx::bfloat16},
                    {tg2, D / 4, 1},
                    {tg2, 1, 1},
                    {{"D", D}, {"INTER", inter}, {"K_EXP", K},
                     {"GS_R", qr_dn.group_size}, {"GS_S", qs_dn.group_size}},
                    std::nullopt, false, {})[0];
            }
        }
        if (hc_fuse) hc_fuse->part_sq_slot->reset();

        // 1b. MTP Verify (L=2..4) 专家去重融合路径：跨 token 合并重复专家，唯一专家权重仅从 DRAM 读 1 次！
        if (L >= 2 && L <= 4 && x.dtype() == mx::bfloat16 && cfg_.get_int("num_experts", 256) == 256 &&
            mp.gate.dw && mp.gate.dw->dtype() == mx::bfloat16 &&
            mp.fused_switch_gu && mp.switch_gu_fused.has_value() && mp.switch_down &&
            mp.shared_gu.fused && mp.shared_gu.fused_qw.has_value() &&
            mp.shared_down.qw && mp.shared_gate_bf16.has_value() &&
            mp.switch_gu_fused->bits == 8 && mp.switch_gu_fused->mode == "affine" &&
            mp.switch_gu_fused->scales.dtype() == mx::bfloat16 &&
            mp.switch_down->bits == 8 && mp.switch_down->mode == "affine" &&
            mp.switch_down->scales.dtype() == mx::bfloat16 &&
            mp.shared_gu.fused_qw->bits == 8 && mp.shared_gu.fused_qw->mode == "affine" &&
            mp.shared_gu.fused_qw->scales.dtype() == mx::bfloat16 &&
            mp.shared_down.qw->bits == 8 && mp.shared_down.qw->mode == "affine" &&
            mp.shared_down.qw->scales.dtype() == mx::bfloat16 &&
            (D % 256 == 0)) {
            const auto& qr_gu = *mp.switch_gu_fused;
            const auto& qs_gu = *mp.shared_gu.fused_qw;
            const auto& qr_dn = *mp.switch_down;
            const auto& qs_dn = *mp.shared_down.qw;
            const int inter = qr_gu.out_features / 2;
            if (qs_gu.out_features == 2 * inter && inter == 512) {
                const int max_u = L * K;
                mx::array logits = mp.gate.apply(x); // [1, L, 256]
                auto dd = kernel_moe_dedup_router_(
                    {logits},
                    {{max_u}, {max_u}, {max_u * 4}, {1}},
                    {mx::uint32, mx::uint32, mx::float32, mx::uint32},
                    {cfg_.get_int("num_experts", 256), 1, 1},
                    {cfg_.get_int("num_experts", 256), 1, 1},
                    {{"E", cfg_.get_int("num_experts", 256)}, {"K_EXP", K}, {"L_TOK", L},
                     {"MAX_U", max_u}, {"NORM_TOPK", cfg_.get_bool("norm_topk_prob", true)}},
                    std::nullopt, false, {});
                auto st1 = kernel_moe_batch_gu_swiglu_(
                    {x, dd[0], dd[1],
                     qr_gu.w, qr_gu.scales, qr_gu.biases,
                     qs_gu.w, qs_gu.scales, qs_gu.biases, *mp.shared_gate_bf16},
                    {{max_u + 1, 4, inter}, {L}},
                    {mx::bfloat16, mx::bfloat16},
                    {128, inter / 4, max_u + 1},
                    {128, 1, 1},
                    {{"D", D}, {"INTER", inter}, {"GS_R", qr_gu.group_size},
                     {"GS_S", qs_gu.group_size}, {"L_TOK", L}, {"MAX_U", max_u}},
                    std::nullopt, false, {});
                if (hc_fuse) hc_fuse->part_sq_slot->reset();
                return kernel_moe_batch_down_combine_(
                    {st1[0], dd[0], dd[1], dd[2], dd[3], st1[1],
                     qr_dn.w, qr_dn.scales, qr_dn.biases,
                     qs_dn.w, qs_dn.scales, qs_dn.biases},
                    {{1, L, D}},
                    {mx::bfloat16},
                    {256, D, 1},
                    {256, 1, 1},
                    {{"D", D}, {"INTER", inter}, {"GS_R", qr_dn.group_size},
                     {"GS_S", qs_dn.group_size}, {"L_TOK", L}, {"MAX_U", max_u}},
                    std::nullopt, false, {})[0];
            }
        }

        // 2. Prefill / 通用 Router: 单核融合 FP32 softmax + top-K 选择 + 归一化
        mx::array logits = mp.gate.apply(x); // [1, L, E]
        mx::array inds   = mx::array(0);
        mx::array scores = mx::array(0.0f);
        if (cfg_.get_int("num_experts", 256) == 256 && logits.dtype() == mx::bfloat16) {
            auto routed_idx = kernel_moe_router_(
                {logits},
                {{1, L, K}, {1, L, K}},
                {mx::uint32, x.dtype()},
                {cfg_.get_int("num_experts", 256), L, 1},
                {cfg_.get_int("num_experts", 256), 1, 1},
                {{"E", cfg_.get_int("num_experts", 256)}, {"K", K}, {"NORM_TOPK", cfg_.get_bool("norm_topk_prob", true)}},
                std::nullopt, false, {});
            inds   = std::move(routed_idx[0]);
            scores = std::move(routed_idx[1]);
        } else {
            mx::array probs = mx::softmax(logits, -1, /*precise=*/true);
            inds   = mx::slice(mx::argpartition(probs, -K, -1), {0, 0, cfg_.get_int("num_experts", 256) - K}, {1, L, cfg_.get_int("num_experts", 256)});
            scores = mx::take_along_axis(probs, inds, -1);
            if (cfg_.get_bool("norm_topk_prob", true)) {
                scores = mx::divide(scores, mx::sum(scores, -1, true));
            }
        }

        // 3. Prefill / 通用 Routed SwitchGLU via mx::gather_qmm（Prefill >= 64 路由时先排序激活 NAX gather_qmm_rhs）
        mx::array moe_out = mx::array(0.0f);
        const bool do_sort = (L * K >= 64);

        auto run_sw_gu = [&](const mx::array& xin, const mx::array& ridx, bool sorted) -> std::pair<mx::array, mx::array> {
            if (mp.fused_switch_gu && mp.switch_gu_fused.has_value()) {
                const auto& q = *mp.switch_gu_fused;
                mx::array gu = mx::gather_qmm(xin, q.w, q.scales, q.biases,
                                              std::nullopt, ridx, true, q.group_size, q.bits, q.mode,
                                              std::nullopt, sorted);
                auto parts = mx::split(gu, 2, -1);
                return {std::move(parts[0]), std::move(parts[1])};
            }
            const auto& qg = *mp.switch_gate;
            const auto& qu = *mp.switch_up;
            mx::array g = mx::gather_qmm(xin, qg.w, qg.scales, qg.biases,
                                         std::nullopt, ridx, true, qg.group_size, qg.bits, qg.mode,
                                         std::nullopt, sorted);
            mx::array u = mx::gather_qmm(xin, qu.w, qu.scales, qu.biases,
                                         std::nullopt, ridx, true, qu.group_size, qu.bits, qu.mode,
                                         std::nullopt, sorted);
            return {std::move(g), std::move(u)};
        };

        const auto& qd = *mp.switch_down;
        if (do_sort) {
            mx::array flat_inds = mx::reshape(inds, {L * K});
            mx::array order     = mx::argsort(flat_inds);
            mx::array inv_order = mx::argsort(order);
            mx::array tok_order = mx::floor_divide(order, mx::array(K, order.dtype()));
            mx::array x_sorted  = mx::expand_dims(mx::take(mx::reshape(x, {L, D}), tok_order, 0), 1); // [L*K, 1, D]
            mx::array idx_sorted = mx::take(flat_inds, order, 0);

            auto [g, u] = run_sw_gu(x_sorted, idx_sorted, true);
            mx::array act = compiled_swiglu_({g, u})[0];
            mx::array y = mx::gather_qmm(act, qd.w, qd.scales, qd.biases,
                                         std::nullopt, idx_sorted, true, qd.group_size, qd.bits, qd.mode,
                                         std::nullopt, true);
            y = mx::take(y, inv_order, 0);
            moe_out = mx::reshape(y, {1, L, K, D});
        } else {
            mx::array x_exp = mx::reshape(x, {1, L, 1, 1, D});
            auto [g, u] = run_sw_gu(x_exp, inds, false);
            mx::array act = compiled_swiglu_({g, u})[0];
            mx::array y = mx::gather_qmm(act, qd.w, qd.scales, qd.biases,
                                         std::nullopt, inds, true, qd.group_size, qd.bits, qd.mode,
                                         std::nullopt, false);
            moe_out = mx::squeeze(y, -2); // [1, L, K, D]
        }

        // 3. Gated Shared Expert（gate+up 严格 N=1024 64 对齐 + 单核共享门控 + 单核 MoE 融合输出）
        auto sh_gu = mp.shared_gu.apply(x);
        mx::array sh_act   = compiled_swiglu_({sh_gu[0], sh_gu[1]})[0];
        mx::array sh_out   = mp.shared_down.apply(sh_act);
        mx::array sh_scale = mp.shared_gate_bf16.has_value()
                                 ? run_small_proj_gate(x, *mp.shared_gate_bf16, /*is_hc=*/false)
                                 : mx::sigmoid(mp.shared_gate_ref.apply(x));

        mx::array scores_bf16 = (scores.dtype() == x.dtype()) ? scores : mx::astype(scores, x.dtype());
        return kernel_moe_combine_(
            {moe_out, scores_bf16, sh_scale, sh_out},
            {{1, L, D}},
            {x.dtype()},
            {L * D, 1, 1},
            {256, 1, 1},
            {{"K", K}, {"D", D}},
            std::nullopt, false, {})[0];
    }

    void run_hc_pre_mix_body(const HcPreMixPlan& hp,
                             const mx::array&    normed,
                             int                 L,
                             int                 out_slot,
                             int                 out2_slot,
                             std::vector<std::optional<mx::array>>& slots) {
        const int hc = std::max(1, cfg_.get_int("hc_count", 1));
        const int d  = cfg_.get_int("n_embd", 0);
        const int hc_d = hc * d;

        if (L == 1 && normed.dtype() == mx::bfloat16 &&
            hp.down.qw && hp.down.qw->bits == 8 && hp.down.qw->mode == "affine" &&
            hp.down.qw->scales.dtype() == mx::bfloat16 && (hc_d % 2048 == 0) &&
            (hp.down.qw->out_features % 4 == 0) &&
            hp.up.qw && hp.up.qw->bits == 8 && hp.up.qw->mode == "affine" &&
            hp.up.qw->scales.dtype() == mx::bfloat16 &&
            hp.up.qw->in_features == 256 && (d % 4 == 0) &&
            (out2_slot < 0 || hp.inject_w_bf16.has_value())) {
            const bool has_inj = (out2_slot >= 0);
            const int  n_down  = hp.down.qw->out_features;
            const mx::array& inj_arg = has_inj ? *hp.inject_w_bf16 : normed;
            auto d_res = kernel_hc_down_act_inj_(
                {normed, hp.down.qw->w, hp.down.qw->scales, hp.down.qw->biases, inj_arg},
                {{1, 1, n_down}, {1, 1, hc}},
                {mx::bfloat16, mx::bfloat16},
                {256, n_down + (has_inj ? hc : 0), 1},
                {256, 1, 1},
                {{"K", hc_d}, {"N_DOWN", n_down}, {"GS", hp.down.qw->group_size},
                 {"HC", hc}, {"HAS_INJ", has_inj}},
                std::nullopt, false, {});
            if (has_inj) {
                slots[static_cast<size_t>(out2_slot)] = std::move(d_res[1]);
            }
            slots[static_cast<size_t>(out_slot)] = kernel_hc_up_mix_(
                {d_res[0], normed, hp.up.qw->w, hp.up.qw->scales, hp.up.qw->biases},
                {{1, 1, d}},
                {mx::bfloat16},
                {128, d / 4, 1},
                {128, 1, 1},
                {{"K", hp.up.qw->in_features}, {"D", d}, {"HC", hc}, {"GS", hp.up.qw->group_size}},
                std::nullopt, false, {})[0];
            return;
        }

        if (L >= 2 && L <= 4 && normed.dtype() == mx::bfloat16 &&
            hp.down.qw && hp.down.qw->bits == 8 && hp.down.qw->mode == "affine" &&
            hp.down.qw->scales.dtype() == mx::bfloat16 && (hc_d % 2048 == 0) &&
            (hp.down.qw->out_features % 4 == 0) &&
            hp.up.qw && hp.up.qw->bits == 8 && hp.up.qw->mode == "affine" &&
            hp.up.qw->scales.dtype() == mx::bfloat16 &&
            hp.up.qw->in_features == 256 && (d % 4 == 0) &&
            (out2_slot < 0 || hp.inject_w_bf16.has_value())) {
            const bool has_inj = (out2_slot >= 0);
            const int  n_down  = hp.down.qw->out_features;
            const mx::array& inj_arg = has_inj ? *hp.inject_w_bf16 : normed;
            auto d_res = kernel_hc_down_act_inj_batch_(
                {normed, hp.down.qw->w, hp.down.qw->scales, hp.down.qw->biases, inj_arg},
                {{1, L, n_down}, {1, L, hc}},
                {mx::bfloat16, mx::bfloat16},
                {256, n_down + (has_inj ? hc : 0), 1},
                {256, 1, 1},
                {{"K", hc_d}, {"N_DOWN", n_down}, {"GS", hp.down.qw->group_size},
                 {"HC", hc}, {"HAS_INJ", has_inj}, {"L_TOK", L}},
                std::nullopt, false, {});
            if (has_inj) {
                slots[static_cast<size_t>(out2_slot)] = std::move(d_res[1]);
            }
            slots[static_cast<size_t>(out_slot)] = kernel_hc_up_mix_batch_(
                {d_res[0], normed, hp.up.qw->w, hp.up.qw->scales, hp.up.qw->biases},
                {{1, L, d}},
                {mx::bfloat16},
                {128, d / 4, 1},
                {128, 1, 1},
                {{"K", hp.up.qw->in_features}, {"D", d}, {"HC", hc},
                 {"GS", hp.up.qw->group_size}, {"L_TOK", L}},
                std::nullopt, false, {})[0];
            return;
        }

        mx::array mix    = compiled_hc_activate_({hp.down.apply(normed)})[0];
        mx::array up_out = hp.up.apply(mix);
        slots[static_cast<size_t>(out_slot)] = kernel_hc_mix_(
            {up_out, normed},
            {{1, L, d}},
            {normed.dtype()},
            {L * d, 1, 1},
            {256, 1, 1},
            {{"HC", hc}, {"D", d}},
            std::nullopt, false, {})[0];
        if (out2_slot >= 0) {
            if (hp.inject_w_bf16.has_value()) {
                slots[static_cast<size_t>(out2_slot)] = run_small_proj_gate(normed, *hp.inject_w_bf16, /*is_hc=*/true);
            } else if (hp.inject.valid()) {
                slots[static_cast<size_t>(out2_slot)] = compiled_hc_inject_gate_({hp.inject.apply(normed)})[0];
            }
        }
    }

    void run_hc_pre_mix_otf(const HcPreMixPlan& hp,
                            const mx::array&    new_hyper,
                            const mx::array&    part_sq,
                            int                 out_slot,
                            int                 out2_slot,
                            std::vector<std::optional<mx::array>>& slots) {
        const int hc   = std::max(1, cfg_.get_int("hc_count", 1));
        const int d    = cfg_.get_int("n_embd", 0);
        const int hc_d = hc * d;
        const bool has_inj = (out2_slot >= 0);
        const int  n_down  = hp.down.qw->out_features;
        const mx::array& inj_arg = has_inj ? *hp.inject_w_bf16 : new_hyper;

        auto d_res = kernel_hc_down_act_inj_otf_(
            {new_hyper, part_sq, hp.norm_w1, eps_arr_,
             hp.down.qw->w, hp.down.qw->scales, hp.down.qw->biases, inj_arg},
            {{1, 1, n_down}, {1, 1, hc}, {hc}},
            {mx::bfloat16, mx::bfloat16, mx::float32},
            {256, n_down + (has_inj ? hc : 0), 1},
            {256, 1, 1},
            {{"K", hc_d}, {"D", d}, {"N_DOWN", n_down}, {"GS", hp.down.qw->group_size},
             {"HC", hc}, {"HAS_INJ", has_inj}},
            std::nullopt, false, {});
        if (has_inj) {
            slots[static_cast<size_t>(out2_slot)] = std::move(d_res[1]);
        }
        slots[static_cast<size_t>(out_slot)] = kernel_hc_up_mix_otf_(
            {d_res[0], new_hyper, d_res[2], hp.norm_w1,
             hp.up.qw->w, hp.up.qw->scales, hp.up.qw->biases},
            {{1, 1, d}},
            {mx::bfloat16},
            {128, d / 4, 1},
            {128, 1, 1},
            {{"K", hp.up.qw->in_features}, {"D", d}, {"HC", hc}, {"GS", hp.up.qw->group_size}},
            std::nullopt, false, {})[0];
    }

    static const char* step_kind_name(StepKind k, OpType op) noexcept {
        switch (k) {
            case StepKind::FusedLinear:            return "FusedLinear";
            case StepKind::FusedDenseLinear:       return "FusedDenseLinear";
            case StepKind::FusedResidualRmsNorm:   return "FusedResidualRmsNorm";
            case StepKind::FusedPostNormResPreNorm:return "FusedPostNormResPreNorm";
            case StepKind::FusedGgufGateUp:        return "FusedGgufGateUp";
            case StepKind::FusedGgufQKV:           return "FusedGgufQKV";
            case StepKind::FusedQKNormRopeKV:      return "FusedQKNormRopeKV";
            case StepKind::FusedHcInjectPreMix:    return "FusedHcInjectPreMix";
            case StepKind::FusedElemChain:         return "FusedElemChain";
            case StepKind::FusedMoeRouterTopK:     return "FusedMoeRouterTopK";
            case StepKind::Op:                     return op_type_name(op);
        }
        return "UNKNOWN";
    }

    static DType mlx_dtype_to_dtype(mx::Dtype dt) noexcept {
        if (dt == mx::float16)  return DType::F16;
        if (dt == mx::bfloat16) return DType::BF16;
        if (dt == mx::float32)  return DType::F32;
        if (dt == mx::int32)    return DType::I32;
        if (dt == mx::int64)    return DType::I64;
        return DType::UNKNOWN;
    }

    void record_plan_step_telemetry(const CompiledIR&                           compiled,
                                    size_t                                      sidx,
                                    const std::vector<std::optional<mx::array>>& slots,
                                    double                                      latency_us,
                                    std::unordered_map<std::string, std::pair<int, double>>* agg = nullptr) {
        const CompiledStep& st = plan_[sidx];
        const OpNode& orig     = compiled.ir.ops[st.orig_op_idx];

        MlxTelemetryRecord rec;
        rec.step_idx       = static_cast<int>(sidx);
        rec.op_begin       = static_cast<int>(st.orig_op_idx);
        rec.op_end         = static_cast<int>(st.orig_op_end > st.orig_op_idx ? st.orig_op_end : st.orig_op_idx + 1);
        rec.step_kind      = step_kind_name(st.kind, st.op);
        rec.weight_name    = orig.weight;
        rec.latency_us     = latency_us;
        rec.used_fast_path = true;

        if (st.kind == StepKind::FusedGgufGateUp) {
            const auto& fg = fused_gguf_gateups_[st.fused_idx];
            rec.planned_dtype  = fg.gate_w->dtype;
            rec.executed_dtype = fg.gate_w->dtype;
            rec.bytes_read     = fg.gate_w->storage_bytes + fg.up_w->storage_bytes;
        } else if (st.kind == StepKind::FusedGgufQKV) {
            const auto& fq = fused_gguf_qkvs_[st.fused_idx];
            rec.planned_dtype  = fq.merged_w.dtype;
            rec.executed_dtype = fq.merged_w.dtype;
            rec.bytes_read     = fq.merged_w.storage_bytes + (fq.v_w ? fq.v_w->storage_bytes : 0u);
        } else if (st.kind == StepKind::FusedLinear) {
            const auto& fl = fused_linears_[st.fused_idx];
            rec.planned_dtype  = (fl.qw.bits <= 4) ? DType::Q4_0 : DType::Q8_0;
            rec.executed_dtype = rec.planned_dtype;
            rec.bytes_read     = fl.qw.w.nbytes() + fl.qw.scales.nbytes() + fl.qw.biases.nbytes();
        } else if (st.kind == StepKind::FusedDenseLinear) {
            const auto& fl = fused_dense_linears_[st.fused_idx];
            rec.planned_dtype  = mlx_dtype_to_dtype(fl.w.dtype());
            rec.executed_dtype = rec.planned_dtype;
            rec.bytes_read     = fl.w.nbytes();
        } else if (st.gw) {
            rec.planned_dtype  = st.gw->dtype;
            rec.executed_dtype = st.gw->dtype;
            rec.bytes_read     = st.gw->storage_bytes;
        } else if (st.qw) {
            rec.planned_dtype  = (st.qw->bits <= 4) ? DType::Q4_0 : DType::Q8_0;
            rec.executed_dtype = rec.planned_dtype;
            rec.bytes_read     = st.qw->w.nbytes() + st.qw->scales.nbytes() + st.qw->biases.nbytes();
        } else if (st.dw) {
            rec.planned_dtype  = mlx_dtype_to_dtype(st.dw->dtype());
            rec.executed_dtype = rec.planned_dtype;
            rec.bytes_read     = st.dw->nbytes();
        }

        if (agg) {
            std::string key = rec.step_kind;
            if (st.kind == StepKind::Op && st.op == OpType::LINEAR && st.gw) {
                key += "(" + std::string(dtype_name(st.gw->dtype)) + ":" +
                       std::to_string(st.gw->in_features) + "->" + std::to_string(st.gw->out_features) + ")";
            } else if (st.kind == StepKind::FusedGgufQKV) {
                const auto& fq = fused_gguf_qkvs_[st.fused_idx];
                key += fq.het_q50_q80 ? "(het_q50_q80)" : "(hom)";
            } else if (st.kind == StepKind::FusedGgufGateUp) {
                const auto& fg = fused_gguf_gateups_[st.fused_idx];
                key += "(" + std::string(dtype_name(fg.gate_w->dtype)) + ")";
            }
            auto& entry = (*agg)[key];
            entry.first  += 1;
            entry.second += latency_us;
        }
        if (profiling_enabled_) {
            telemetry_records_.push_back(std::move(rec));
        }
        (void)slots;
    }

    void run_llm_plan_range(const CompiledIR&                      compiled,
                            std::vector<std::optional<mx::array>>& slots,
                            size_t                                 start_sidx,
                            size_t                                 end_sidx,
                            const std::vector<int32_t>*            host_tokens,
                            int                                    n_past,
                            int&                                   n_tokens,
                            bool                                   can_slice_tail,
                            bool                                   save_verify = false) {
        const int   head_dim      = cached_head_dim_;
        const float attn_scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int   total_end_all = n_past + n_tokens;
        std::optional<mx::array> pos_arr_gpu;
        const bool  print_prof    = sched_.profile_print_prefill && (n_tokens > 1);
        const bool  do_profile    = profiling_enabled_ || print_prof;
        std::unordered_map<std::string, std::pair<int, double>> prof_agg;

        auto eval_step_outputs = [&](size_t sidx) {
            const CompiledStep& st = plan_[sidx];
            std::vector<mx::array> outs;
            auto add_slot = [&](int sid) {
                if (sid >= 0 && static_cast<size_t>(sid) < slots.size() && slots[static_cast<size_t>(sid)].has_value()) {
                    outs.push_back(*slots[static_cast<size_t>(sid)]);
                }
            };
            switch (st.kind) {
                case StepKind::FusedLinear:
                    for (int sid : fused_linears_[st.fused_idx].out_slots) add_slot(sid);
                    break;
                case StepKind::FusedDenseLinear:
                    for (int sid : fused_dense_linears_[st.fused_idx].out_slots) add_slot(sid);
                    break;
                case StepKind::FusedGgufGateUp:
                    add_slot(fused_gguf_gateups_[st.fused_idx].out_slot);
                    break;
                case StepKind::FusedGgufQKV: {
                    const auto& fq = fused_gguf_qkvs_[st.fused_idx];
                    add_slot(fq.q_slot); add_slot(fq.k_slot); add_slot(fq.v_slot);
                    break;
                }
                case StepKind::FusedQKNormRopeKV: {
                    const auto& fr = fused_qk_norm_rope_kvs_[st.fused_idx];
                    add_slot(fr.q_out_slot); add_slot(fr.k_out_slot); add_slot(fr.v_out_slot);
                    break;
                }
                case StepKind::FusedPostNormResPreNorm: {
                    const auto& fp = fused_postnorm_res_prenorms_[st.fused_idx];
                    add_slot(fp.x_out_slot); add_slot(fp.h_out_slot);
                    break;
                }
                case StepKind::FusedElemChain:
                    add_slot(elem_chain_plans_[st.fused_idx].out_slot);
                    break;
                case StepKind::FusedMoeRouterTopK:
                    add_slot(router_topk_plans_[st.fused_idx].probs_slot);
                    add_slot(router_topk_plans_[st.fused_idx].idx_slot);
                    break;
                default:
                    add_slot(st.out);
                    add_slot(st.out2);
                    break;
            }
            if (!outs.empty()) mx::eval(outs);
        };

        for (size_t sidx = start_sidx; sidx < end_sidx; ++sidx) {
            if (can_slice_tail && static_cast<int>(sidx) == plan_slice_step_idx_) {
                for (int sid : slice_live_slot_ids_) {
                    auto& opt = slots[static_cast<size_t>(sid)];
                    if (!opt.has_value()) continue;
                    if (opt->ndim() == 3 && opt->shape(1) == n_tokens) {
                        opt = mx::slice(*opt, {0, n_tokens - 1, 0}, {1, n_tokens, opt->shape(2)});
                    } else if (opt->ndim() == 4 && opt->shape(2) == n_tokens) {
                        opt = mx::slice(*opt, {0, 0, n_tokens - 1, 0},
                                        {opt->shape(0), opt->shape(1), n_tokens, opt->shape(3)});
                    }
                }
                n_tokens = 1;
            }

            const auto prof_t0 = do_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            [&]() {
            const CompiledStep& st = plan_[sidx];
            if (st.kind == StepKind::FusedLinear) {
                const auto& fl = fused_linears_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fl.in_slot)];
                mx::array merged = mx::quantized_matmul(
                    x, fl.qw.w, fl.qw.scales, fl.qw.biases,
                    true, fl.qw.group_size, fl.qw.bits, fl.qw.mode);
                if (fl.bias.has_value()) {
                    merged = mx::add(merged, *fl.bias);
                }
                auto parts = (fl.uniform_splits > 0)
                                 ? mx::split(merged, fl.uniform_splits, -1)
                                 : mx::split(merged, fl.split_indices, -1);
                for (size_t k = 0; k < fl.out_slots.size(); ++k) {
                    slots[static_cast<size_t>(fl.out_slots[k])] = std::move(parts[k]);
                }
                return;
            }

            if (st.kind == StepKind::FusedDenseLinear) {
                const auto& fl = fused_dense_linears_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fl.in_slot)];
                mx::array merged = mx::matmul(x, mx::transpose(fl.w));
                if (fl.bias.has_value()) {
                    merged = mx::add(merged, *fl.bias);
                }
                auto parts = (fl.uniform_splits > 0)
                                 ? mx::split(merged, fl.uniform_splits, -1)
                                 : mx::split(merged, fl.split_indices, -1);
                for (size_t k = 0; k < fl.out_slots.size(); ++k) {
                    slots[static_cast<size_t>(fl.out_slots[k])] = std::move(parts[k]);
                }
                return;
            }

            if (st.kind == StepKind::FusedGgufGateUp) {
                const auto& fg = fused_gguf_gateups_[st.fused_idx];
                slots[static_cast<size_t>(fg.out_slot)] =
                    apply_gguf_gateup(fg, *slots[static_cast<size_t>(fg.in_slot)]);
                return;
            }

            if (st.kind == StepKind::FusedGgufQKV) {
                const auto& fq = fused_gguf_qkvs_[st.fused_idx];
                auto outs = apply_gguf_qkv(fq, *slots[static_cast<size_t>(fq.in_slot)]);
                slots[static_cast<size_t>(fq.q_slot)] = std::move(outs[0]);
                slots[static_cast<size_t>(fq.k_slot)] = std::move(outs[1]);
                slots[static_cast<size_t>(fq.v_slot)] = std::move(outs[2]);
                return;
            }

            if (st.kind == StepKind::FusedQKNormRopeKV) {
                const auto& fr = fused_qk_norm_rope_kvs_[st.fused_idx];
                if (!pos_arr_gpu.has_value()) {
                    pos_arr_gpu.emplace(mx::array(&n_past, {1}, mx::int32));
                }
                const mx::array& q_raw = *slots[static_cast<size_t>(fr.q_in_slot)];
                const mx::array& k_raw = *slots[static_cast<size_t>(fr.k_in_slot)];
                const mx::array& v_raw = *slots[static_cast<size_t>(fr.v_in_slot)];
                mx::array k_in = (k_raw.dtype() == q_raw.dtype()) ? k_raw : mx::astype(k_raw, q_raw.dtype());
                mx::array v_in = (v_raw.dtype() == q_raw.dtype()) ? v_raw : mx::astype(v_raw, q_raw.dtype());
                auto& pb = paired_kv_banks_[fr.paired_bank_idx];
                const mx::array& qw_arg = fr.has_qk_norm ? *fr.q_norm_w : dummy_f16_;
                const mx::array& kw_arg = fr.has_qk_norm ? *fr.k_norm_w : dummy_f16_;
                auto res = kernel_qk_norm_rope_kv_(
                    {q_raw, k_in, v_in, qw_arg, kw_arg, *fr.eps_arr, *fr.inv_freq, *pos_arr_gpu},
                    {{1, fr.n_head, n_tokens, fr.head_dim}, {2, fr.n_head_kv, n_tokens, fr.head_dim}},
                    {q_raw.dtype(), pb.dtype},
                    {fr.head_dim, fr.n_head + 2 * fr.n_head_kv, n_tokens},
                    {fr.head_dim, 1, 1},
                    {{"T", q_raw.dtype()}, {"KV_T", pb.dtype},
                     {"N_HEAD", fr.n_head}, {"N_KV", fr.n_head_kv},
                     {"HDIM", fr.head_dim}, {"ROPE_DIM", fr.rope_dim},
                     {"L_TOK", n_tokens}, {"HAS_QK_NORM", fr.has_qk_norm},
                     {"INTERLEAVED", fr.interleaved}},
                    std::nullopt, false, {});
                auto [k_all, v_all] = update_paired_kv(pb, fr.layer_idx, std::move(res[1]), n_tokens, n_past);
                slots[static_cast<size_t>(fr.q_out_slot)] = std::move(res[0]);
                slots[static_cast<size_t>(fr.k_out_slot)] = std::move(k_all);
                slots[static_cast<size_t>(fr.v_out_slot)] = std::move(v_all);
                return;
            }

            if (st.kind == StepKind::FusedPostNormResPreNorm) {
                const auto& fp = fused_postnorm_res_prenorms_[st.fused_idx];
                auto res = run_postnorm_res_prenorm(
                    *slots[static_cast<size_t>(fp.x_in_slot)],
                    *slots[static_cast<size_t>(fp.br_in_slot)],
                    *fp.w_post,
                    *fp.w_pre,
                    *fp.eps_arr,
                    fp.eps);
                slots[static_cast<size_t>(fp.x_out_slot)] = std::move(res[0]);
                slots[static_cast<size_t>(fp.h_out_slot)] = std::move(res[1]);
                return;
            }

            if (st.kind == StepKind::FusedResidualRmsNorm) {
                const mx::array& x0 = *slots[static_cast<size_t>(st.in0)];
                const mx::array& x1 = *slots[static_cast<size_t>(st.in1)];
                if (st.dbias && x0.dtype() != mx::float32 && x0.shape(-1) <= 8192) {
                    const size_t rms_idx = st.orig_op_idx + 1;
                    float eps_v = cached_rms_eps_;
                    if (rms_idx < compiled.op_shapes.size() && compiled.op_shapes[rms_idx].eps > 0.0f) {
                        eps_v = compiled.op_shapes[rms_idx].eps;
                    } else if (rms_idx < compiled.ir.ops.size() && compiled.ir.ops[rms_idx].attr.eps > 0.0f) {
                        eps_v = compiled.ir.ops[rms_idx].attr.eps;
                    }
                    auto res = run_res_rmsnorm(x0, x1, *st.dw, *st.dbias, eps_v);
                    slots[static_cast<size_t>(st.out)]  = std::move(res[0]);
                    slots[static_cast<size_t>(st.out2)] = std::move(res[1]);
                } else {
                    auto res = compiled_add_rmsnorm_({x0, x1, *st.dw});
                    slots[static_cast<size_t>(st.out)]  = std::move(res[0]);
                    slots[static_cast<size_t>(st.out2)] = std::move(res[1]);
                }
                return;
            }

            if (st.kind == StepKind::FusedHcInjectPreMix) {
                const auto& hp = hc_plans_[st.fused_idx];
                if (n_tokens == 1 && st.hc_from_part_sq &&
                    part_sq_slot_id_ >= 0 && slots[static_cast<size_t>(part_sq_slot_id_)].has_value()) {
                    run_hc_pre_mix_otf(hp,
                                       *slots[static_cast<size_t>(st.out3)],
                                       *slots[static_cast<size_t>(part_sq_slot_id_)],
                                       st.out, st.out2, slots);
                    slots[static_cast<size_t>(part_sq_slot_id_)].reset();
                    return;
                }
                const mx::array& hyper_in = *slots[static_cast<size_t>(st.in0)];
                const int L  = hyper_in.shape(1);
                const int hc = cached_hc_count_;
                const int d  = cached_n_embd_;
                auto res = kernel_hc_inject_rmsnorm_(
                    {hyper_in,
                     *slots[static_cast<size_t>(st.in1)],
                     *slots[static_cast<size_t>(st.in2)],
                     hp.norm_w1,
                     eps_arr_},
                    {{1, L, hc * d}, {1, L, hc * d}},
                    {hyper_in.dtype(), hyper_in.dtype()},
                    {256, L * hc, 1},
                    {256, 1, 1},
                    {{"D", d}, {"G", hc}, {"TG", 256}},
                    std::nullopt, false, {});
                slots[static_cast<size_t>(st.out3)] = std::move(res[0]);
                run_hc_pre_mix_body(hp, res[1], L, st.out, st.out2, slots);
                return;
            }

            if (st.kind == StepKind::FusedElemChain) {
                const auto& cp = elem_chain_plans_[st.fused_idx];
                mx::array v = *slots[static_cast<size_t>(cp.in_slot)];
                for (int oi = cp.op_begin; oi < cp.op_end; ++oi) {
                    const mx::array* w = cp.weights[static_cast<size_t>(oi - cp.op_begin)];
                    v = apply_pointwise_mlx(v, compiled.ir.ops[static_cast<size_t>(oi)], w);
                }
                slots[static_cast<size_t>(cp.out_slot)] = std::move(v);
                return;
            }

            if (st.kind == StepKind::FusedMoeRouterTopK) {
                const auto& rp = router_topk_plans_[st.fused_idx];
                mx::array v = *slots[static_cast<size_t>(rp.in_slot)];
                for (int oi = rp.op_begin; oi < rp.op_end - 1; ++oi) {
                    const mx::array* w = rp.weights[static_cast<size_t>(oi - rp.op_begin)];
                    v = apply_router_step_mlx(v, compiled.ir.ops[static_cast<size_t>(oi)], w);
                }
                auto [probs, inds] = apply_topk_mlx(v, compiled.ir.ops[static_cast<size_t>(rp.op_end - 1)]);
                slots[static_cast<size_t>(rp.probs_slot)] = std::move(probs);
                if (rp.idx_slot >= 0) slots[static_cast<size_t>(rp.idx_slot)] = std::move(inds);
                return;
            }

            const OpNode&      orig = compiled.ir.ops[st.orig_op_idx];
            const OpShapeInfo& sh   = compiled.op_shapes[st.orig_op_idx];

            switch (st.op) {
                case OpType::EMBEDDING: {
                    const mx::array& ids = *slots[static_cast<size_t>(st.in0)];
                    if (st.gw) {
                        slots[static_cast<size_t>(st.out)] = mx::expand_dims(apply_gguf_embed(*st.gw, ids), 0);
                    } else if (st.qw) {
                        mx::array emb = mx::dequantize(mx::take(st.qw->w, ids, 0),
                                                       mx::take(st.qw->scales, ids, 0),
                                                       mx::take(st.qw->biases, ids, 0),
                                                       st.qw->group_size, st.qw->bits, st.qw->mode);
                        slots[static_cast<size_t>(st.out)] = mx::expand_dims(emb, 0);
                    } else {
                        slots[static_cast<size_t>(st.out)] = mx::expand_dims(mx::take(*st.dw, ids, 0), 0);
                    }
                    break;
                }
                case OpType::RMS_NORM: {
                    const mx::array& in = *slots[static_cast<size_t>(st.in0)];
                    const float eps = (sh.eps > 0.0f) ? sh.eps : cached_rms_eps_;
                    std::optional<mx::array> w_opt = st.dw ? std::optional<mx::array>(*st.dw) : std::nullopt;
                    const int last_d = in.shape(-1);
                    const int ndim_w = w_opt ? w_opt->shape(0)
                                             : ((orig.attr.head_dim > 0) ? orig.attr.head_dim : last_d);
                    if (ndim_w > 0 && last_d > ndim_w && (last_d % ndim_w) == 0 && in.ndim() == 3) {
                        const int ng = last_d / ndim_w;
                        mx::array x4 = mx::reshape(in, {1, in.shape(1), ng, ndim_w});
                        mx::array y4 = mx::fast::rms_norm(x4, w_opt, eps);
                        slots[static_cast<size_t>(st.out)] = mx::reshape(y4, {1, in.shape(1), last_d});
                    } else {
                        slots[static_cast<size_t>(st.out)] = mx::fast::rms_norm(in, w_opt, eps);
                    }
                    break;
                }
                case OpType::LINEAR: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    mx::array out = st.gw
                        ? apply_gguf_linear(*st.gw, x, st.dbias)
                        : (st.qw
                               ? mx::quantized_matmul(x, st.qw->w, st.qw->scales, st.qw->biases,
                                                      true, st.qw->group_size, st.qw->bits, st.qw->mode)
                               : mx::matmul(x, mx::transpose(*st.dw)));
                    if (!st.gw && st.dbias) out = mx::add(out, *st.dbias);
                    slots[static_cast<size_t>(st.out)] = std::move(out);
                    break;
                }
                case OpType::ROPE_NEOX: {
                    const mx::array& in = *slots[static_cast<size_t>(st.in0)];
                    const int hd = (sh.head_dim > 0) ? sh.head_dim : head_dim;
                    const int n_h = (sh.n_head > 0) ? sh.n_head : (in.shape(-1) / std::max(1, hd));
                    const float rbase = (sh.rope_base > 0.0f) ? sh.rope_base : cached_rope_base_;
                    if (orig.attr.rope_2d) {
                        slots[static_cast<size_t>(st.out)] = apply_rope_2d_mlx(in, orig, hd, n_h, rbase, st.dw);
                        break;
                    }
                    const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * orig.attr.rope_rotary)));
                    mx::array x4 = mx::transpose(mx::reshape(in, {1, n_tokens, n_h, hd}), {0, 2, 1, 3});
                    const bool traditional = orig.attr.rope_interleaved;
                    if (st.dw) {
                        slots[static_cast<size_t>(st.out)] =
                            mx::fast::rope(x4, rope_dims, traditional, std::nullopt, 1.0f, n_past, *st.dw);
                    } else {
                        slots[static_cast<size_t>(st.out)] =
                            mx::fast::rope(x4, rope_dims, traditional, rbase, 1.0f, n_past);
                    }
                    break;
                }
                case OpType::CACHE_APPEND: {
                    slots[static_cast<size_t>(st.out)] =
                        update_cache_append(*st.cache, st.layer_idx, *slots[static_cast<size_t>(st.in0)], n_tokens, n_past);
                    break;
                }
                case OpType::CACHE_RING: {
                    slots[static_cast<size_t>(st.out)] =
                        update_cache_ring(*st.cache, st.layer_idx, *slots[static_cast<size_t>(st.in0)], n_tokens, n_past);
                    break;
                }
                case OpType::CACHE_SET: {
                    slots[static_cast<size_t>(st.out)] =
                        update_cache_set(*st.cache, st.layer_idx, *slots[static_cast<size_t>(st.in0)], n_tokens);
                    break;
                }
                case OpType::GQA_ATTENTION: {
                    const int hd   = (sh.head_dim > 0) ? sh.head_dim : head_dim;
                    const int n_h  = (sh.n_head > 0) ? sh.n_head : std::max(1, cached_n_head_);
                    const int n_kv = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, cached_n_head_kv_);
                    const int out_d = (sh.out_dim > 0) ? sh.out_dim : (n_h * hd);
                    const float sc = (sh.scale > 0.0f) ? sh.scale : attn_scale;
                    const int rlen = (orig.attr.ring_len > 0) ? orig.attr.ring_len : sh.ring_len;
                    const float cap = (sh.softcap > 0.0f) ? sh.softcap : orig.attr.softcap;
                    auto ensure4 = [&](const mx::array& t, int heads) {
                        if (t.ndim() == 4) return t;
                        return mx::transpose(mx::reshape(t, {1, t.shape(1), heads, hd}), {0, 2, 1, 3});
                    };
                    mx::array q4 = ensure4(*slots[static_cast<size_t>(st.in0)], n_h);
                    mx::array k4 = ensure4(*slots[static_cast<size_t>(st.in1)], n_kv);
                    mx::array v4 = ensure4(*slots[static_cast<size_t>(st.in2)], n_kv);
#if LLMOO_MLX_DIRECT_METAL
                    const bool allow_direct_gqa =
                        sched_.prefill_direct_gqa &&
                        !(compiled.compute_schedule.enabled &&
                          compiled.compute_schedule.flash_attention.has_value() &&
                          !*compiled.compute_schedule.flash_attention);
                    if (allow_direct_gqa && n_tokens > 1 && n_tokens <= 512 &&
                        q4.dtype() == mx::float16 && k4.dtype() == mx::float16 && v4.dtype() == mx::float16 &&
                        (hd == 64 || hd == 128 || hd == 256) &&
                        (n_h % n_kv == 0) && out_d == n_h * hd &&
                        (rlen > 0 ? (k4.shape(2) >= std::min(total_end_all, rlen)) : (k4.shape(2) >= total_end_all))) {
                        const int eff_n_past = std::max(0, total_end_all - n_tokens);
                        FdPrefillGqaParams gp{
                            static_cast<uint32_t>(n_tokens),
                            static_cast<uint32_t>(n_h),
                            static_cast<uint32_t>(n_kv),
                            static_cast<uint32_t>(std::max(1, n_h / n_kv)),
                            static_cast<uint32_t>(eff_n_past),
                            static_cast<uint32_t>(std::max(0, rlen)),
                            static_cast<uint32_t>(k4.shape(2)),
                            0u, 0u, 0u, 0u, 0u, 0u, 0u,
                            sc,
                            std::max(0.0f, cap)
                        };
                        slots[static_cast<size_t>(st.out)] = mx::array::make_arrays(
                            {{1, n_tokens, out_d}},
                            {mx::float16},
                            std::make_shared<LlmooPrefillGqaPrimitive>(
                                mx::default_stream(mx::Device::gpu), gp, static_cast<uint32_t>(hd)),
                            {q4, k4, v4})[0];
                        break;
                    }
#endif
                    if (rlen > 0 && cap <= 0.0f && n_tokens == 1) {
                        mx::array k_use = k4;
                        mx::array v_use = v4;
                        const int k_dim2    = k4.shape(2);
                        const int total_end = total_end_all;
                        if (k_dim2 > rlen) {
                            const int s0 = k_dim2 - rlen;
                            k_use = mx::slice(k4, {0, 0, s0, 0}, {1, n_kv, k_dim2, hd});
                            v_use = mx::slice(v4, {0, 0, s0, 0}, {1, n_kv, k_dim2, hd});
                        } else if (total_end < k_dim2) {
                            k_use = mx::slice(k4, {0, 0, 0, 0}, {1, n_kv, total_end, hd});
                            v_use = mx::slice(v4, {0, 0, 0, 0}, {1, n_kv, total_end, hd});
                        }
                        mx::array attn = mx::fast::scaled_dot_product_attention(q4, k_use, v_use, sc, -1, "");
                        slots[static_cast<size_t>(st.out)] =
                            mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, 1, out_d});
                    } else if (rlen > 0 && cap <= 0.0f && n_tokens > 1 &&
                               (total_end_all - n_tokens) == 0 && n_tokens <= rlen && k4.shape(2) >= n_tokens) {
                        mx::array k_use = mx::slice(k4, {0, 0, 0, 0}, {1, n_kv, n_tokens, hd});
                        mx::array v_use = mx::slice(v4, {0, 0, 0, 0}, {1, n_kv, n_tokens, hd});
                        mx::array attn  = mx::fast::scaled_dot_product_attention(q4, k_use, v_use, sc, -1, "causal");
                        slots[static_cast<size_t>(st.out)] =
                            mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, n_tokens, out_d});
                    } else if (rlen > 0 || cap > 0.0f) {
                        mx::array k_use = k4;
                        mx::array v_use = v4;
                        const int eff_n_past = total_end_all - n_tokens;
                        int k_start = 0;
                        int k_len   = k4.shape(2);
                        if (rlen > 0) {
                            const int total_end = total_end_all;
                            k_start = std::max(0, eff_n_past + 1 - rlen);
                            k_len   = std::max(1, total_end - k_start);
                            std::vector<int32_t> take_idx(static_cast<size_t>(k_len));
                            for (int ji = 0; ji < k_len; ++ji) {
                                take_idx[static_cast<size_t>(ji)] = (k_start + ji) % rlen;
                            }
                            mx::array tidx(take_idx.data(), {k_len}, mx::int32);
                            k_use = mx::take(k4, tidx, 2);
                            v_use = mx::take(v4, tidx, 2);
                        }
                        if (n_h != n_kv) {
                            const int grp = std::max(1, n_h / std::max(1, n_kv));
                            k_use = mx::repeat(k_use, grp, 1);
                            v_use = mx::repeat(v_use, grp, 1);
                        }
                        mx::array scores = mx::multiply(mx::matmul(mx::astype(q4, mx::float32),
                                                                   mx::swapaxes(mx::astype(k_use, mx::float32), -1, -2)),
                                                        mx::array(sc, mx::float32));
                        if (cap > 0.0f) {
                            mx::array ca = mx::array(cap, mx::float32);
                            scores = mx::multiply(ca, mx::tanh(mx::divide(scores, ca)));
                        }
                        if (n_tokens > 1) {
                            std::vector<float> mask_h(static_cast<size_t>(n_tokens) * static_cast<size_t>(k_len), -1e9f);
                            for (int qi = 0; qi < n_tokens; ++qi) {
                                const int q_pos = eff_n_past + qi;
                                const int lo    = (rlen > 0) ? std::max(0, q_pos + 1 - rlen) : 0;
                                for (int ji = 0; ji < k_len; ++ji) {
                                    const int k_pos = k_start + ji;
                                    if (k_pos >= lo && k_pos <= q_pos) {
                                        mask_h[static_cast<size_t>(qi) * static_cast<size_t>(k_len) + static_cast<size_t>(ji)] = 0.0f;
                                    }
                                }
                            }
                            mx::array m_arr(mask_h.data(), {1, 1, n_tokens, k_len}, mx::float32);
                            scores = mx::add(scores, m_arr);
                        }
                        mx::array probs = mx::softmax(scores, -1, /*precise=*/true);
                        mx::array attn  = mx::astype(mx::matmul(probs, mx::astype(v_use, mx::float32)), q4.dtype());
                        slots[static_cast<size_t>(st.out)] =
                            mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, n_tokens, out_d});
                    } else {
                        mx::array attn = mx::fast::scaled_dot_product_attention(
                            q4, k4, v4, sc, -1, n_tokens > 1 ? "causal" : "");
                        slots[static_cast<size_t>(st.out)] =
                            mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, n_tokens, out_d});
                    }
                    break;
                }
                case OpType::BIDIR_ATTENTION: {
                    const int hd  = (sh.head_dim > 0) ? sh.head_dim : head_dim;
                    const int n_h = (sh.n_head > 0) ? sh.n_head : std::max(1, cached_n_head_);
                    const float sc = (sh.scale > 0.0f) ? sh.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                    auto ensure4 = [&](const mx::array& t) {
                        if (t.ndim() == 4) return t;
                        return mx::transpose(mx::reshape(t, {1, t.shape(1), n_h, hd}), {0, 2, 1, 3});
                    };
                    mx::array q4 = ensure4(*slots[static_cast<size_t>(st.in0)]);
                    mx::array k4 = ensure4(*slots[static_cast<size_t>(st.in1)]);
                    mx::array v4 = ensure4(*slots[static_cast<size_t>(st.in2)]);
                    mx::array attn = mx::fast::scaled_dot_product_attention(q4, k4, v4, sc, -1, "");
                    slots[static_cast<size_t>(st.out)] =
                        mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, q4.shape(2), n_h * hd});
                    break;
                }
                case OpType::SWIGLU: {
                    slots[static_cast<size_t>(st.out)] = compiled_swiglu_({
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)]
                    })[0];
                    break;
                }
                case OpType::GEGLU: {
                    slots[static_cast<size_t>(st.out)] = compiled_geglu_({
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)]
                    })[0];
                    break;
                }
                case OpType::LAYER_NORM: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const float eps = (sh.eps > 0.0f) ? sh.eps : 1e-6f;
                    slots[static_cast<size_t>(st.out)] = mx::fast::layer_norm(
                        x,
                        st.dw ? std::optional<mx::array>(*st.dw) : std::nullopt,
                        st.dbias ? std::optional<mx::array>(*st.dbias) : std::nullopt,
                        eps);
                    break;
                }
                case OpType::SLICE_QKV: {
                    auto parts = mx::split(*slots[static_cast<size_t>(st.in0)], 3, -1);
                    slots[static_cast<size_t>(st.out)] = std::move(parts[0]);
                    if (st.out2 >= 0) slots[static_cast<size_t>(st.out2)] = std::move(parts[1]);
                    if (st.out3 >= 0) slots[static_cast<size_t>(st.out3)] = std::move(parts[2]);
                    break;
                }
                case OpType::SPATIAL_MERGE: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const int d = x.shape(-1);
                    const int l = x.shape(1);
                    slots[static_cast<size_t>(st.out)] = mx::reshape(x, {1, std::max(1, l / 4), d * 4});
                    break;
                }
                case OpType::LOGIT_SOFTCAP: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const float cap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                    mx::array ca = mx::array(cap, x.dtype());
                    slots[static_cast<size_t>(st.out)] = mx::multiply(ca, mx::tanh(mx::divide(x, ca)));
                    break;
                }
                case OpType::EW_MUL:
                case OpType::EW_ADD:
                case OpType::EW_SUB:
                case OpType::EW_DIV:
                case OpType::EW_MINMAX: {
                    const mx::array& a = *slots[static_cast<size_t>(st.in0)];
                    const mx::array* b = (st.in1 >= 0) ? &(*slots[static_cast<size_t>(st.in1)]) : st.dw;
                    if (b) {
                        slots[static_cast<size_t>(st.out)] = apply_binary_mlx(a, *b, st.op, orig.attr.is_min);
                    }
                    break;
                }
                case OpType::TANH:
                case OpType::EXP:
                case OpType::LOG:
                case OpType::SQRT:
                case OpType::RSQRT:
                case OpType::SQR:
                case OpType::ABS:
                case OpType::NEG:
                case OpType::COS:
                case OpType::SIN:
                case OpType::CLAMP:
                case OpType::SOFTPLUS:
                case OpType::ADD_SCALAR: {
                    slots[static_cast<size_t>(st.out)] = apply_pointwise_mlx(*slots[static_cast<size_t>(st.in0)], orig, st.dw);
                    break;
                }
                case OpType::REDUCE_MEAN:
                case OpType::REDUCE_SUM:
                case OpType::REDUCE_MAX: {
                    slots[static_cast<size_t>(st.out)] = apply_reduce_mlx(*slots[static_cast<size_t>(st.in0)], st.op, orig.attr.axis);
                    break;
                }
                case OpType::SOFTMAX: {
                    slots[static_cast<size_t>(st.out)] = apply_softmax_mlx(*slots[static_cast<size_t>(st.in0)], orig.attr.axis);
                    break;
                }
                case OpType::MATMUL: {
                    slots[static_cast<size_t>(st.out)] = apply_matmul_mlx(
                        *slots[static_cast<size_t>(st.in0)], *slots[static_cast<size_t>(st.in1)], orig.attr.transpose_b);
                    break;
                }
                case OpType::CONCAT: {
                    std::vector<mx::array> ins;
                    ins.push_back(*slots[static_cast<size_t>(st.in0)]);
                    if (st.in1 >= 0) ins.push_back(*slots[static_cast<size_t>(st.in1)]);
                    if (st.in2 >= 0) ins.push_back(*slots[static_cast<size_t>(st.in2)]);
                    slots[static_cast<size_t>(st.out)] = apply_concat_mlx(ins, orig.attr.axis);
                    break;
                }
                case OpType::REPEAT: {
                    slots[static_cast<size_t>(st.out)] = apply_repeat_mlx(*slots[static_cast<size_t>(st.in0)], orig);
                    break;
                }
                case OpType::WHERE: {
                    const mx::array* tv = (st.in1 >= 0) ? &(*slots[static_cast<size_t>(st.in1)]) : nullptr;
                    const mx::array* fv = (st.in2 >= 0) ? &(*slots[static_cast<size_t>(st.in2)]) : nullptr;
                    slots[static_cast<size_t>(st.out)] = apply_where_mlx(*slots[static_cast<size_t>(st.in0)], tv, fv, orig.attr.scalar);
                    break;
                }
                case OpType::CONV2D: {
                    slots[static_cast<size_t>(st.out)] = apply_conv2d_mlx(*slots[static_cast<size_t>(st.in0)], *st.dw, st.dbias, orig);
                    break;
                }
                case OpType::GROUP_NORM: {
                    slots[static_cast<size_t>(st.out)] = apply_group_norm_mlx(*slots[static_cast<size_t>(st.in0)], st.dw, st.dbias, orig);
                    break;
                }
                case OpType::SPATIAL_2D: {
                    slots[static_cast<size_t>(st.out)] = apply_spatial_2d_mlx(*slots[static_cast<size_t>(st.in0)], orig);
                    break;
                }
                case OpType::SCALE: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    if (st.dw) {
                        slots[static_cast<size_t>(st.out)] = mx::multiply(x, *st.dw);
                    } else {
                        slots[static_cast<size_t>(st.out)] = mx::multiply(x, mx::array(orig.attr.scale, x.dtype()));
                    }
                    break;
                }
                case OpType::SLICE: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    mx::Shape s0(x.ndim(), 0);
                    mx::Shape s1 = x.shape();
                    s0.back() = orig.attr.slice_offset;
                    s1.back() = orig.attr.slice_offset + orig.attr.slice_len;
                    slots[static_cast<size_t>(st.out)] = mx::slice(x, s0, s1);
                    break;
                }
                case OpType::RELU: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    slots[static_cast<size_t>(st.out)] = mx::maximum(x, mx::array(0.0f, x.dtype()));
                    break;
                }
                case OpType::GELU: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    mx::array half = mx::array(0.5f, x.dtype());
                    mx::array inv_sqrt2 = mx::array(0.70710678f, x.dtype());
                    slots[static_cast<size_t>(st.out)] =
                        mx::multiply(mx::multiply(half, x),
                                     mx::add(mx::array(1.0f, x.dtype()), mx::erf(mx::multiply(x, inv_sqrt2))));
                    break;
                }
                case OpType::SILU: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    slots[static_cast<size_t>(st.out)] = mx::multiply(x, mx::sigmoid(x));
                    break;
                }
                case OpType::SIGMOID: {
                    slots[static_cast<size_t>(st.out)] = mx::sigmoid(*slots[static_cast<size_t>(st.in0)]);
                    break;
                }
                case OpType::CONV1D: {
                    const mx::array& xin = *slots[static_cast<size_t>(st.in0)];
                    mx::array w = *st.dw;
                    if (w.ndim() == 2) w = mx::reshape(w, {w.shape(0), 1, w.shape(1)});
                    mx::array y = mx::conv1d(xin, w,
                                             std::max(1, orig.attr.stride),
                                             std::max(0, orig.attr.padding),
                                             std::max(1, orig.attr.dilation),
                                             std::max(1, orig.attr.groups));
                    if (st.dbias) y = mx::add(y, *st.dbias);
                    slots[static_cast<size_t>(st.out)] = std::move(y);
                    break;
                }
                case OpType::CROSS_ATTENTION: {
                    const mx::array& q = *slots[static_cast<size_t>(st.in0)];
                    const mx::array& k = *slots[static_cast<size_t>(st.in1)];
                    const mx::array& v = *slots[static_cast<size_t>(st.in2)];
                    const int nh  = (sh.n_head > 0) ? sh.n_head : std::max(1, cached_n_head_);
                    const int hd  = (sh.head_dim > 0) ? sh.head_dim : std::max(1, q.shape(-1) / nh);
                    const int nkv = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, k.shape(-1) / hd);
                    const int lq  = q.shape(1);
                    const float sc = (sh.scale > 0.0f) ? sh.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                    auto to4 = [&](const mx::array& t, int heads) {
                        if (t.ndim() == 4) return t;
                        return mx::transpose(mx::reshape(t, {1, t.shape(1), heads, hd}), {0, 2, 1, 3});
                    };
                    mx::array attn = mx::fast::scaled_dot_product_attention(to4(q, nh), to4(k, nkv), to4(v, nkv), sc, -1, "");
                    slots[static_cast<size_t>(st.out)] = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, lq, nh * hd});
                    break;
                }
                case OpType::MEAN_POOL: {
                    slots[static_cast<size_t>(st.out)] = mx::mean(*slots[static_cast<size_t>(st.in0)], -2, /*keepdims=*/true);
                    break;
                }
                case OpType::L2_NORM: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const float eps = (orig.attr.eps > 0.0f) ? orig.attr.eps : 1e-6f;
                    mx::array inv = mx::rsqrt(mx::add(mx::sum(mx::multiply(x, x), -1, true), mx::array(eps, x.dtype())));
                    slots[static_cast<size_t>(st.out)] = mx::multiply(x, inv);
                    break;
                }
                case OpType::TRANSPOSE: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const int nd = x.ndim();
                    std::vector<int> perm(static_cast<size_t>(nd));
                    for (int pi = 0; pi < nd; ++pi) perm[static_cast<size_t>(pi)] = pi;
                    int a0 = orig.attr.axis0 < 0 ? nd + orig.attr.axis0 : orig.attr.axis0;
                    int a1 = orig.attr.axis1 < 0 ? nd + orig.attr.axis1 : orig.attr.axis1;
                    if (a0 >= 0 && a0 < nd && a1 >= 0 && a1 < nd) {
                        std::swap(perm[static_cast<size_t>(a0)], perm[static_cast<size_t>(a1)]);
                    }
                    slots[static_cast<size_t>(st.out)] = mx::transpose(x, perm);
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    slots[static_cast<size_t>(st.out)] =
                        mx::add(*slots[static_cast<size_t>(st.in0)], *slots[static_cast<size_t>(st.in1)]);
                    break;
                }
                case OpType::HC_EXPAND: {
                    slots[static_cast<size_t>(st.out)] =
                        mx::tile(*slots[static_cast<size_t>(st.in0)], {1, 1, cached_hc_count_});
                    break;
                }
                case OpType::HC_PRE_MIX: {
                    const auto& hp = hc_plans_[st.fused_idx];
                    const mx::array& hyper_in = *slots[static_cast<size_t>(st.in0)];
                    const int L  = hyper_in.shape(1);
                    const int hc = cached_hc_count_;
                    const int d  = cached_n_embd_;
                    mx::array normed = run_qwen4_rmsnorm(hyper_in, hp.norm_w1, {1, L, hc * d}, d, hc, d);
                    run_hc_pre_mix_body(hp, normed, L, st.out, st.out2, slots);
                    break;
                }
                case OpType::HC_INJECT: {
                    slots[static_cast<size_t>(st.out)] = compiled_hc_inject_({
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)],
                        *slots[static_cast<size_t>(st.in2)]
                    })[0];
                    break;
                }
                case OpType::PLE_LAYER: {
                    std::vector<int32_t> fallback_toks;
                    const std::vector<int32_t>* tptr = host_tokens;
                    if (!tptr) {
                        mx::array ids = *slots[static_cast<size_t>(st.in1)];
                        mx::eval(ids);
                        fallback_toks.assign(ids.data<int32_t>(), ids.data<int32_t>() + ids.size());
                        tptr = &fallback_toks;
                    }
                    slots[static_cast<size_t>(st.out)] =
                        run_ple_layer(ple_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], *tptr, save_verify);
                    break;
                }
                case OpType::GATED_DELTANET: {
                    HcInjectFuseTarget tgt;
                    const HcInjectFuseTarget* tp = nullptr;
                    if (n_tokens == 1 && st.hc_inject_next) {
                        tgt = {&(*slots[static_cast<size_t>(st.hc_hyper_in)]),
                               &(*slots[static_cast<size_t>(st.hc_inj_w_in)]),
                               &slots[static_cast<size_t>(st.hc_hyper_out)],
                               &slots[static_cast<size_t>(part_sq_slot_id_)]};
                        tp = &tgt;
                    }
                    slots[static_cast<size_t>(st.out)] =
                        run_gated_deltanet(gdn_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], tp, save_verify);
                    break;
                }
                case OpType::QSA_ATTENTION: {
                    HcInjectFuseTarget tgt;
                    const HcInjectFuseTarget* tp = nullptr;
                    if (n_tokens == 1 && st.hc_inject_next) {
                        tgt = {&(*slots[static_cast<size_t>(st.hc_hyper_in)]),
                               &(*slots[static_cast<size_t>(st.hc_inj_w_in)]),
                               &slots[static_cast<size_t>(st.hc_hyper_out)],
                               &slots[static_cast<size_t>(part_sq_slot_id_)]};
                        tp = &tgt;
                    }
                    slots[static_cast<size_t>(st.out)] =
                        run_qsa_attention(qsa_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], n_past, tp);
                    break;
                }
                case OpType::SPARSE_MOE: {
                    HcInjectFuseTarget tgt;
                    const HcInjectFuseTarget* tp = nullptr;
                    if (n_tokens == 1 && st.hc_inject_next) {
                        tgt = {&(*slots[static_cast<size_t>(st.hc_hyper_in)]),
                               &(*slots[static_cast<size_t>(st.hc_inj_w_in)]),
                               &slots[static_cast<size_t>(st.hc_hyper_out)],
                               &slots[static_cast<size_t>(part_sq_slot_id_)]};
                        tp = &tgt;
                    }
                    slots[static_cast<size_t>(st.out)] =
                        run_sparse_moe(moe_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], tp);
                    if (n_tokens <= 4 && !ple_tables_.empty() && st.layer_idx == 4) {
                        // 提前异步提交前 5 层到 GPU，使剩余 35 层的 CPU 构图与 GPU 计算完全重叠（同时覆盖单步与 MTP 批量验证）
                        const bool fused_ok = (n_tokens == 1 && st.hc_inject_next && part_sq_slot_id_ >= 0 &&
                                               slots[static_cast<size_t>(part_sq_slot_id_)].has_value());
                        if (fused_ok) {
                            mx::async_eval({*slots[static_cast<size_t>(st.hc_hyper_out)],
                                            *slots[static_cast<size_t>(part_sq_slot_id_)]});
                        } else {
                            mx::async_eval(*slots[static_cast<size_t>(st.out)]);
                        }
                    }
                    break;
                }
                case OpType::CASCADE_GQA_ATTENTION: {
                    break;
                }
                case OpType::TOPK: {
                    auto [probs, inds] = apply_topk_mlx(*slots[static_cast<size_t>(st.in0)], orig);
                    slots[static_cast<size_t>(st.out)] = std::move(probs);
                    if (st.out2 >= 0) slots[static_cast<size_t>(st.out2)] = std::move(inds);
                    break;
                }
                case OpType::MOE_DISPATCH: {
                    slots[static_cast<size_t>(st.out)] = apply_moe_dispatch_mlx(
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)],
                        *slots[static_cast<size_t>(st.in2)],
                        orig, nullptr);
                    break;
                }
            }
            }();
            if (do_profile) {
                eval_step_outputs(sidx);
                const double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - prof_t0).count();
                record_plan_step_telemetry(compiled, sidx, slots, us, print_prof ? &prof_agg : nullptr);
            }
        }
        if (print_prof && !prof_agg.empty()) {
            std::vector<std::pair<std::string, std::pair<int, double>>> sorted(prof_agg.begin(), prof_agg.end());
            std::sort(sorted.begin(), sorted.end(),
                      [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
            double tot_ms = 0.0;
            for (const auto& kv : sorted) tot_ms += kv.second.second / 1000.0;
            std::fprintf(stderr, "[mlx-profile] prefill step breakdown (sum=%.2f ms, steps=%zu):\n",
                         tot_ms, end_sidx - start_sidx);
            for (const auto& kv : sorted) {
                std::fprintf(stderr, "  %-38s count=%3d  total=%6.2f ms  avg=%6.1f us\n",
                             kv.first.c_str(), kv.second.first,
                             kv.second.second / 1000.0, kv.second.second / std::max(1, kv.second.first));
            }
        }
    }

    // ========================================================================
    // Qwen4 MTP (Multi-Token Prediction) 投机解码引擎
    // ========================================================================
    void reset_mtp_state() {
        if (!mtp_.ready) return;
        const int hdim = resolve_head_dim();
        mtp_.k_cache.layers[0]         = mx::zeros({1, cfg_.get_int("n_head_kv", 0), 0, hdim}, mx::bfloat16);
        mtp_.k_cache.layer_capacity[0] = 0;
        mtp_.v_cache.layers[0]         = mx::zeros({1, cfg_.get_int("n_head_kv", 0), 0, hdim}, mx::bfloat16);
        mtp_.v_cache.layer_capacity[0] = 0;
        mtp_.idx_k_cache.layers[0]         = mx::zeros({1, 0, cfg_.get_int("indexer_head_dim", 128)}, mx::bfloat16);
        mtp_.idx_k_cache.layer_capacity[0] = 0;
        if (mtp_.qsa.has_value()) mtp_.qsa->cached_block_keys.reset();
        mtp_.next_pos       = 0;
        mtp_.round_appended = 0;
        mtp_.seeded         = false;
        mtp_.seed_tok.reset();
        mtp_.seed_hidden.reset();
    }

    void trim_qsa_block_cache(QsaAttnPlan& qp, int valid_len) {
        if (!qp.cached_block_keys.has_value()) return;
        const int comp_r = std::max(1, cfg_.get_int("indexer_compress_ratio", 4));
        const int max_b  = valid_len / comp_r;
        if (max_b <= 0) {
            qp.cached_block_keys.reset();
        } else if (qp.cached_block_keys->shape(2) > max_b) {
            qp.cached_block_keys = mx::slice(*qp.cached_block_keys,
                                             {0, 0, 0, 0},
                                             {1, 1, max_b, qp.cached_block_keys->shape(3)});
        }
    }

    mx::array apply_target_embed(const mx::array& ids_1d) {
        const CompiledStep& st = plan_[static_cast<size_t>(embed_step_idx_)];
        if (st.gw) {
            return mx::expand_dims(apply_gguf_embed(*st.gw, ids_1d), 0);
        }
        if (st.qw) {
            mx::array emb = mx::dequantize(mx::take(st.qw->w, ids_1d, 0),
                                           mx::take(st.qw->scales, ids_1d, 0),
                                           mx::take(st.qw->biases, ids_1d, 0),
                                           st.qw->group_size, st.qw->bits, st.qw->mode);
            return mx::expand_dims(emb, 0);
        }
        return mx::expand_dims(mx::take(*st.dw, ids_1d, 0), 0);
    }

    mx::array apply_target_lm_head(const mx::array& hidden_3d) {
        const CompiledStep& st = plan_[static_cast<size_t>(lm_head_step_idx_)];
        mx::array out = st.gw
            ? apply_gguf_linear(*st.gw, hidden_3d, st.dbias)
            : (st.qw
                   ? mx::quantized_matmul(hidden_3d, st.qw->w, st.qw->scales, st.qw->biases,
                                          true, st.qw->group_size, st.qw->bits, st.qw->mode)
                   : mx::matmul(hidden_3d, mx::transpose(*st.dw)));
        if (!st.gw && st.dbias) out = mx::add(out, *st.dbias);
        return out;
    }

    // 执行 1 层 Qwen4 MTP 草案前向：返回 {logits_hidden [1, L, D], pre_hc_hidden [1, L, hc*D]}
    std::pair<mx::array, mx::array> run_mtp_forward(const mx::array& token_ids_1d,
                                                    const mx::array& hidden_in,
                                                    int&             mtp_pos) {
        const int L    = token_ids_1d.shape(0);
        const int hc   = std::max(1, cfg_.get_int("hc_count", 1));
        const int d    = cfg_.get_int("n_embd", 0);
        const int hc_d = hc * d;

        // 1. fuse_inputs: pre_fc_norm_embedding (D) + global pre_fc_norm_hidden (hc*D) -> fc_embedding + fc_hidden
        mx::array tok_emb  = apply_target_embed(token_ids_1d); // [1, L, D]
        mx::array emb_n    = run_qwen4_rmsnorm(tok_emb, mtp_.pre_fc_norm_emb_w1, {1, L, d}, d, 1, d);
        mx::array proj_emb = mtp_.fc_embedding.apply(emb_n);   // [1, L, D]

        mx::array hid_n    = run_qwen4_rmsnorm(hidden_in, mtp_.pre_fc_norm_hidden_w1, {1, L, hc_d}, hc_d, 1, hc_d);
        mx::array proj_hid = mx::reshape(
            mtp_.fc_hidden.apply(mx::reshape(hid_n, {1, L * hc, d})),
            {1, L, hc, d});
        mx::array hyper = mx::reshape(mx::add(mx::expand_dims(proj_emb, 2), proj_hid), {1, L, hc_d});

        // 2. mtp.layers.0: attn_hc -> QSA -> mlp_hc -> MoE -> final_hc（L==1 自动复用 OTF-RMSNorm 融合核！）
        std::vector<std::optional<mx::array>> mslots(2); // 0=mixed, 1=inj_w
        mx::array normed0 = run_qwen4_rmsnorm(hyper, mtp_.attn_hc->norm_w1, {1, L, hc_d}, d, hc, d);
        run_hc_pre_mix_body(*mtp_.attn_hc, normed0, L, 0, 1, mslots);

        std::optional<mx::array> hyper1_slot, part_sq1;
        HcInjectFuseTarget tgt1{&hyper, &(*mslots[1]), &hyper1_slot, &part_sq1};
        mx::array attn_br = run_qsa_attention(*mtp_.qsa, *mslots[0], mtp_pos, (L == 1) ? &tgt1 : nullptr);

        mx::array hyper1 = mx::array(0.0f);
        if (L == 1 && part_sq1.has_value()) {
            hyper1 = std::move(*hyper1_slot);
            run_hc_pre_mix_otf(*mtp_.mlp_hc, hyper1, *part_sq1, 0, 1, mslots);
        } else {
            auto r1 = kernel_hc_inject_rmsnorm_(
                {hyper, attn_br, *mslots[1], mtp_.mlp_hc->norm_w1, eps_arr_},
                {{1, L, hc_d}, {1, L, hc_d}},
                {hyper.dtype(), hyper.dtype()},
                {256, L * hc, 1},
                {256, 1, 1},
                {{"D", d}, {"G", hc}, {"TG", 256}},
                std::nullopt, false, {});
            hyper1 = std::move(r1[0]);
            run_hc_pre_mix_body(*mtp_.mlp_hc, r1[1], L, 0, 1, mslots);
        }

        std::optional<mx::array> hyper2_slot, part_sq2;
        HcInjectFuseTarget tgt2{&hyper1, &(*mslots[1]), &hyper2_slot, &part_sq2};
        mx::array moe_br = run_sparse_moe(*mtp_.moe, *mslots[0], (L == 1) ? &tgt2 : nullptr);

        mx::array pre_hc_hidden = mx::array(0.0f);
        if (L == 1 && part_sq2.has_value()) {
            pre_hc_hidden = std::move(*hyper2_slot);
            run_hc_pre_mix_otf(*mtp_.final_hc, pre_hc_hidden, *part_sq2, 0, -1, mslots);
        } else {
            auto r2 = kernel_hc_inject_rmsnorm_(
                {hyper1, moe_br, *mslots[1], mtp_.final_hc->norm_w1, eps_arr_},
                {{1, L, hc_d}, {1, L, hc_d}},
                {hyper1.dtype(), hyper1.dtype()},
                {256, L * hc, 1},
                {256, 1, 1},
                {{"D", d}, {"G", hc}, {"TG", 256}},
                std::nullopt, false, {});
            pre_hc_hidden = std::move(r2[0]);
            run_hc_pre_mix_body(*mtp_.final_hc, r2[1], L, 0, -1, mslots);
        }

        mtp_pos += L;
        return {std::move(*mslots[0]), std::move(pre_hc_hidden)};
    }

    void mtp_prefill_from_target(const mx::array& prompt_ids_1d,
                                 const mx::array& target_hyper_final,
                                 const mx::array& bonus_tok_1d) {
        const int P    = prompt_ids_1d.shape(0);
        const int hc_d = std::max(1, cfg_.get_int("hc_count", 1)) * cfg_.get_int("n_embd", 0);
        const int d    = cfg_.get_int("n_embd", 0);
        mx::array shifted = (P > 1)
                                ? mx::concatenate({mx::slice(prompt_ids_1d, {1}, {P}), bonus_tok_1d}, 0)
                                : bonus_tok_1d;
        mtp_.next_pos       = 0;
        mtp_.round_appended = 0;
        auto [lh, ph]       = run_mtp_forward(shifted, target_hyper_final, mtp_.next_pos);
        mx::array lh_last   = (P > 1) ? mx::slice(lh, {0, P - 1, 0}, {1, P, d}) : lh;
        mx::array ph_last   = (P > 1) ? mx::slice(ph, {0, P - 1, 0}, {1, P, hc_d}) : ph;
        mx::array slogits   = apply_target_lm_head(lh_last);
        mtp_.seed_tok       = mx::reshape(
            mx::astype(mx::argmax(mx::reshape(slogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
        mtp_.seed_hidden    = std::move(ph_last);
        mtp_.seeded         = true;
    }

    template <typename StopFn>
    bool decode_greedy_steps_mtp(const CompiledIR&                   compiled,
                                 int32_t                             first_token,
                                 int                                 n_past,
                                 int                                 n_steps,
                                 const StopFn&                       is_stop,
                                 std::vector<int32_t>*               out_tokens,
                                 const std::function<bool(int32_t)>* on_token) {
        const int hc_d = std::max(1, cfg_.get_int("hc_count", 1)) * cfg_.get_int("n_embd", 0);
        const int d    = cfg_.get_int("n_embd", 0);
        const int hv   = cfg_.get_int("linear_num_value_heads", 32);
        const int dv   = cfg_.get_int("linear_value_head_dim", 128);
        const int dk   = cfg_.get_int("linear_key_head_dim", 128);

        int     cur_n_past = n_past;
        int32_t cur_tok_id = first_token;
        int     emitted_n  = 0;

        // 1. 若尚未用目标 Prefill 预填 MTP（例如 bench_llmoo 从 n_past=0 直接 decode），先走 1 步目标前向完成种子初始化
        if (!mtp_.seeded || mtp_.next_pos != cur_n_past) {
            reset_mtp_state();
            mtp_.next_pos = cur_n_past;
            std::vector<int32_t> one_tok{cur_tok_id};
            mx::array ids_gpu(one_tok.data(), {1}, mx::int32);
            int nt = 1;
            std::vector<std::optional<mx::array>> slots(num_slots_);
            slots[static_cast<size_t>(tokens_slot_id_)] = ids_gpu;
            run_llm_plan_range(compiled, slots, 0, plan_.size(), &one_tok, cur_n_past, nt, false, false);

            mx::array hyper_final = *slots[static_cast<size_t>(final_hyper_slot_id_)];
            mx::array logits      = *slots[static_cast<size_t>(logits_slot_id_)];
            mx::array t0_arr      = mx::reshape(
                mx::astype(mx::argmax(mx::reshape(logits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
            auto [lh, ph]         = run_mtp_forward(t0_arr, hyper_final, mtp_.next_pos);
            mx::array slogits     = apply_target_lm_head(lh);
            mtp_.seed_tok         = mx::reshape(
                mx::astype(mx::argmax(mx::reshape(slogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
            mtp_.seed_hidden      = std::move(ph);
            mtp_.seeded           = true;
            mtp_.round_appended   = 0;

            mx::async_eval({*mtp_.seed_tok, *mtp_.seed_hidden});
            mx::eval(t0_arr);
            const int32_t t0 = t0_arr.item<int32_t>();
            if (out_tokens) out_tokens->push_back(t0);
            emitted_n += 1;
            cur_n_past += 1;
            cur_tok_id = t0;
            bool stop_now = (emitted_n >= n_steps || is_stop(t0));
            if (!stop_now && on_token && *on_token && !(*on_token)(t0)) stop_now = true;
            if (stop_now) {
                mx::eval({*mtp_.seed_tok, *mtp_.seed_hidden});
                return true;
            }
        }

        // 2. 投机循环：每轮草案 K_draft 个 token -> 单次目标模型 L=K_draft+1 批量验证 -> O(1) 状态回滚
        //    当 mtp_n_drafts_ == 0 时启用基于稀疏 MoE 带宽拐点的自适应草案深度 [1..3]
        const bool  adaptive_k    = (mtp_n_drafts_ <= 0);
        int         cur_k         = adaptive_k ? 1 : mtp_n_drafts_;
        float       ema_acc1      = 0.65f;
        float       ema_acc2      = 0.48f;
        float       ema_acc3      = 0.45f;
        int         probe_cd      = 0;

        const bool prof_mtp = (std::getenv("LLMOO_PROFILE_MTP") != nullptr);
        double prof_draft_ms = 0.0, prof_verify_ms = 0.0;
        int    prof_rounds   = 0;
        while (emitted_n < n_steps) {
            const int remaining = n_steps - emitted_n;
            const int k_draft   = std::min(cur_k, remaining - 1);
            if (k_draft <= 0) {
                std::vector<int32_t> one_tok{cur_tok_id};
                mx::array ids_gpu(one_tok.data(), {1}, mx::int32);
                mx::array nxt = run_llm_greedy_array(compiled, ids_gpu, &one_tok, cur_n_past);
                mx::eval(nxt);
                const int32_t tid = nxt.item<int32_t>();
                if (out_tokens) out_tokens->push_back(tid);
                emitted_n += 1;
                if (!is_stop(tid) && on_token && *on_token) (*on_token)(tid);
                mtp_.seeded = false;
                break;
            }

            // 2a. 自回归草案 d_1 .. d_{k_draft}（d_1 已由上一轮/Prefill 预计算为 seed_tok！）
            auto tp0 = std::chrono::steady_clock::now();
            std::vector<mx::array> draft_arrs;
            draft_arrs.reserve(static_cast<size_t>(k_draft));
            mx::array tok_d = *mtp_.seed_tok;
            mx::array hid_d = *mtp_.seed_hidden;
            draft_arrs.push_back(tok_d);
            mtp_.round_appended = 0;

            for (int di = 1; di < k_draft; ++di) {
                auto [lh, ph] = run_mtp_forward(tok_d, hid_d, mtp_.next_pos);
                mtp_.round_appended += 1;
                mx::array dlogits = apply_target_lm_head(lh);
                tok_d = mx::reshape(
                    mx::astype(mx::argmax(mx::reshape(dlogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
                hid_d = std::move(ph);
                draft_arrs.push_back(tok_d);
            }

            mx::array draft_vec = (draft_arrs.size() == 1) ? draft_arrs[0] : mx::concatenate(draft_arrs, 0);
            mx::eval(draft_vec);
            auto tp1 = std::chrono::steady_clock::now();
            const int32_t* dptr = draft_vec.data<int32_t>();
            std::vector<int32_t> draft_ids(dptr, dptr + k_draft);

            // 2b. 单次目标模型批量验证 L = k_draft + 1: [cur_tok_id, d_1, ..., d_{k_draft}]
            const int L = k_draft + 1;
            std::vector<int32_t> verify_host;
            verify_host.reserve(static_cast<size_t>(L));
            verify_host.push_back(cur_tok_id);
            verify_host.insert(verify_host.end(), draft_ids.begin(), draft_ids.end());

            std::vector<std::vector<int64_t>> saved_ple_hists;
            saved_ple_hists.reserve(ple_tables_.size());
            for (const auto& tbl : ple_tables_) saved_ple_hists.push_back(tbl.save_history());

            mx::array verify_ids_gpu(verify_host.data(), {L}, mx::int32);
            int nt = L;
            std::vector<std::optional<mx::array>> slots(num_slots_);
            slots[static_cast<size_t>(tokens_slot_id_)] = verify_ids_gpu;
            run_llm_plan_range(compiled, slots, 0, plan_.size(), &verify_host, cur_n_past, nt,
                               /*can_slice_tail=*/false, /*save_verify=*/true);

            mx::array verify_hyper  = *slots[static_cast<size_t>(final_hyper_slot_id_)]; // [1, L, 8192]
            mx::array verify_logits = *slots[static_cast<size_t>(logits_slot_id_)];      // [1, L, V]
            mx::array target_toks   = mx::reshape(
                mx::astype(mx::argmax(verify_logits, -1), mx::int32), {L});
            mx::eval(target_toks);
            auto tp2 = std::chrono::steady_clock::now();
            if (prof_mtp) {
                prof_draft_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                prof_verify_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                prof_rounds    += 1;
            }

            const int32_t* tptr = target_toks.data<int32_t>();
            int accepted = 0;
            while (accepted < k_draft && tptr[accepted] == draft_ids[static_cast<size_t>(accepted)]) {
                ++accepted;
            }
            if (adaptive_k) {
                ema_acc1 = 0.75f * ema_acc1 + 0.25f * (accepted >= 1 ? 1.0f : 0.0f);
                if (k_draft >= 2) {
                    ema_acc2 = 0.72f * ema_acc2 + 0.28f * (accepted >= 2 ? 1.0f : 0.0f);
                }
                if (k_draft >= 3) {
                    ema_acc3 = 0.72f * ema_acc3 + 0.28f * (accepted >= 3 ? 1.0f : 0.0f);
                }
                if (probe_cd > 0) --probe_cd;
                if (cur_k == 1) {
                    if (probe_cd == 0 && ema_acc1 >= 0.78f) {
                        cur_k    = 2;
                        ema_acc2 = 0.50f;
                    }
                } else if (cur_k == 2) {
                    if (ema_acc2 < 0.40f) {
                        cur_k    = 1;
                        probe_cd = 6;
                    } else if (probe_cd == 0 && ema_acc2 >= 0.62f) {
                        cur_k    = 3;
                        ema_acc3 = 0.50f;
                    }
                } else if (cur_k == 3) {
                    if (ema_acc3 < 0.40f) {
                        cur_k    = 2;
                        probe_cd = 5;
                    }
                }
            }
            const int     keep  = accepted + 1;
            const int32_t bonus = tptr[accepted];

            mtp_stats_.total_rounds   += 1;
            mtp_stats_.total_drafts   += k_draft;
            mtp_stats_.total_accepted += accepted;

            bool finished = false;
            for (int i = 0; i < keep; ++i) {
                const int32_t tok = (i < accepted) ? draft_ids[static_cast<size_t>(i)] : bonus;
                if (out_tokens) out_tokens->push_back(tok);
                emitted_n += 1;
                mtp_stats_.total_emitted += 1;
                if (is_stop(tok)) {
                    finished = true;
                    break;
                }
                if (on_token && *on_token && !(*on_token)(tok)) {
                    finished = true;
                    break;
                }
                if (emitted_n >= n_steps) {
                    finished = true;
                    break;
                }
            }

            // 2c. O(1) 精确目标状态回滚至 keep = accepted + 1（零重算！）
            for (size_t pi = 0; pi < ple_tables_.size(); ++pi) {
                ple_tables_[pi].restore_history(saved_ple_hists[pi]);
                ple_tables_[pi].advance_history(verify_host.data(), static_cast<size_t>(keep));
            }
            for (auto& pp : ple_plans_) {
                if (pp.verify_conv_in.has_value()) {
                    pp.conv_state = mx::slice(*pp.verify_conv_in,
                                              {0, keep, 0},
                                              {1, keep + pp.state_len, pp.verify_conv_in->shape(2)});
                    pp.verify_conv_in.reset();
                }
            }
            for (auto& gp : gdn_plans_) {
                if (gp.verify_conv_in.has_value()) {
                    gp.conv_state = mx::slice(*gp.verify_conv_in,
                                              {0, keep, 0},
                                              {1, keep + gp.state_len, gp.conv_dim});
                    gp.verify_conv_in.reset();
                }
                if (gp.verify_ssm_states.has_value()) {
                    gp.ssm_state = mx::squeeze(
                        mx::slice(*gp.verify_ssm_states,
                                  {accepted, 0, 0, 0, 0},
                                  {accepted + 1, 1, hv, dv, dk}),
                        0);
                    gp.verify_ssm_states.reset();
                }
            }
            cur_n_past += keep;
            for (auto& qp : qsa_plans_) {
                trim_qsa_block_cache(qp, cur_n_past);
            }

            if (finished) {
                if (prof_mtp && prof_rounds > 0) {
                    std::fprintf(stderr, "[mtp-prof] rounds=%d avg_draft=%.2fms avg_verify=%.2fms avg_total=%.2fms\n",
                                 prof_rounds, prof_draft_ms / prof_rounds, prof_verify_ms / prof_rounds,
                                 (prof_draft_ms + prof_verify_ms) / prof_rounds);
                }
                mtp_.seeded = false;
                return true;
            }

            // 2d. 同步 MTP KV 缓存并用目标 verify_hyper 播种下一轮 seed_tok（懒构建，与下一轮草案合并成单次 GPU 提交！）
            const int keep_appended = std::min(accepted, mtp_.round_appended);
            const int trim          = mtp_.round_appended - keep_appended;
            mtp_.next_pos -= trim;
            trim_qsa_block_cache(*mtp_.qsa, mtp_.next_pos);

            std::vector<int32_t> feed_toks;
            feed_toks.reserve(static_cast<size_t>((accepted - keep_appended) + 1));
            for (int di = keep_appended; di < accepted; ++di) {
                feed_toks.push_back(draft_ids[static_cast<size_t>(di)]);
            }
            feed_toks.push_back(bonus);
            const int n_feed = static_cast<int>(feed_toks.size());

            mx::array feed_ids(feed_toks.data(), {n_feed}, mx::int32);
            mx::array feed_hid = mx::slice(verify_hyper, {0, keep_appended, 0}, {1, accepted + 1, hc_d});
            auto [lh, ph]      = run_mtp_forward(feed_ids, feed_hid, mtp_.next_pos);
            mx::array lh_last  = (n_feed > 1) ? mx::slice(lh, {0, n_feed - 1, 0}, {1, n_feed, d}) : lh;
            mx::array ph_last  = (n_feed > 1) ? mx::slice(ph, {0, n_feed - 1, 0}, {1, n_feed, hc_d}) : ph;
            mx::array slogits  = apply_target_lm_head(lh_last);
            mtp_.seed_tok      = mx::reshape(
                mx::astype(mx::argmax(mx::reshape(slogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
            mtp_.seed_hidden   = std::move(ph_last);
            mtp_.round_appended = 0;
            mx::async_eval({*mtp_.seed_tok, *mtp_.seed_hidden});
            cur_tok_id         = bonus;
        }
        return true;
    }

    mx::array run_llm_plan(const CompiledIR&           compiled,
                           const mx::array&            token_ids,
                           const std::vector<int32_t>* host_tokens,
                           int                         n_past) {
        if (!plan_built_) build_exec_plan(compiled);

#if LLMOO_MLX_DIRECT_METAL
        if (token_ids.shape(0) == 1 && fd_state_ && sched_.decode_use_fast_decode && !profiling_enabled_) {
            return run_fast_decode(token_ids, n_past, /*greedy=*/false);
        }
#endif

        int n_tokens = token_ids.shape(0);
        std::vector<std::optional<mx::array>> slots(num_slots_);
        slots[static_cast<size_t>(tokens_slot_id_)] = token_ids;

        const bool can_slice_tail = (n_tokens > 1 && plan_slice_step_idx_ >= 0);
        run_llm_plan_range(compiled, slots, 0, plan_.size(), host_tokens, n_past, n_tokens, can_slice_tail);

        mx::array logits = *slots[static_cast<size_t>(logits_slot_id_)];
        if (logits.ndim() == 3 && logits.shape(1) > 1) {
            const int last = logits.shape(1) - 1;
            logits = mx::slice(logits, {0, last, 0}, {1, last + 1, logits.shape(2)});
        }
        return logits;
    }

    mx::array run_llm_greedy_array(const CompiledIR&           compiled,
                                   const mx::array&            token_ids,
                                   const std::vector<int32_t>* host_tokens,
                                   int                         n_past) {
        if (!plan_built_) build_exec_plan(compiled);

#if LLMOO_MLX_DIRECT_METAL
        if (token_ids.shape(0) == 1 && fd_state_ && sched_.decode_use_fast_decode && !profiling_enabled_) {
            return run_fast_decode(token_ids, n_past, /*greedy=*/true);
        }
#endif

        // Fused LMHead + Partial Argmax fast-path: skips materializing 262,144-element logits + extra argmax pass!
        // Note: LOGIT_SOFTCAP (cap * tanh(x / cap)) is strictly monotonically increasing, so argmax is invariant!
        if (lm_head_step_idx_ >= 0) {
            const size_t lm_idx = static_cast<size_t>(lm_head_step_idx_);
            const CompiledStep& lm_st = plan_[lm_idx];
            if (lm_st.kind == StepKind::Op && lm_st.gw != nullptr &&
                (lm_idx + 1 == plan_.size() || (lm_head_has_softcap_ && lm_idx + 2 == plan_.size()))) {
                int n_tokens = token_ids.shape(0);
                std::vector<std::optional<mx::array>> slots(num_slots_);
                slots[static_cast<size_t>(tokens_slot_id_)] = token_ids;
                const bool can_slice_tail = (n_tokens > 1 && plan_slice_step_idx_ >= 0);
                run_llm_plan_range(compiled, slots, 0, lm_idx, host_tokens, n_past, n_tokens, can_slice_tail);
                mx::array h = *slots[static_cast<size_t>(lm_st.in0)];
                if (h.ndim() == 3 && h.shape(1) > 1) {
                    const int last = h.shape(1) - 1;
                    h = mx::slice(h, {0, last, 0}, {1, last + 1, h.shape(2)});
                }
                return apply_gguf_lmhead_argmax(*lm_st.gw, h, lm_st.dbias);
            }
        }

        mx::array logits = run_llm_plan(compiled, token_ids, host_tokens, n_past);
        return mx::reshape(mx::astype(mx::argmax(mx::reshape(logits, {-1}), -1), mx::int32), {1});
    }

    MlxPagedPoolState& ensure_mlx_paged_pool(const PagedKvPool& pool) {
        auto& st = paged_pools_[pool.pool_id()];
        if (st.reset_generation == pool.reset_generation() &&
            st.paged_banks.size() == pool.paged_banks().size() &&
            st.slot_banks.size() == pool.slot_banks().size()) {
            return st;
        }
        st.paged_banks.clear();
        st.slot_banks.clear();
        st.reset_generation = pool.reset_generation();

        std::vector<mx::array> to_eval;
        for (const auto& [name, pb] : pool.paged_banks()) {
            MlxPagedBank mb;
            mb.page_size   = pb.page_size;
            mb.num_pages   = pb.num_pages;
            mb.feature_dim = pb.feature_dim;
            mb.window      = pb.window;
            mb.layers.reserve(static_cast<size_t>(pb.n_layers));
            for (int l = 0; l < pb.n_layers; ++l) {
                mx::array arr = mx::zeros({pb.num_pages * pb.page_size, pb.feature_dim}, mx::float32);
                to_eval.push_back(arr);
                mb.layers.push_back(std::move(arr));
            }
            st.paged_banks.emplace(name, std::move(mb));
        }
        for (const auto& [name, sb] : pool.slot_banks()) {
            MlxSlotBank mb;
            mb.max_concurrent_seqs = sb.max_concurrent_seqs;
            mb.state_len           = sb.state_len;
            mb.feature_dim         = sb.feature_dim;
            mb.layers.reserve(static_cast<size_t>(sb.n_layers));
            for (int l = 0; l < sb.n_layers; ++l) {
                mx::array arr = mx::zeros({sb.max_concurrent_seqs, sb.state_len, sb.feature_dim}, mx::float32);
                to_eval.push_back(arr);
                mb.layers.push_back(std::move(arr));
            }
            st.slot_banks.emplace(name, std::move(mb));
        }
        if (!to_eval.empty()) mx::eval(to_eval);
        return st;
    }

    static mx::array apply_rope_ragged_mlx(const mx::array&            x2d,
                                           const std::vector<int32_t>& pos_ids,
                                           int                         hd,
                                           int                         nh,
                                           int                         rope_dims,
                                           float                       rbase,
                                           bool                        interleaved,
                                           const mx::array*            freqs) {
        const int T      = x2d.shape(0);
        const int half_r = rope_dims / 2;
        std::vector<float> inv_freq(static_cast<size_t>(half_r));
        std::vector<float> freqs_host;
        if (freqs) {
            mx::array ff = mx::astype(*freqs, mx::float32);
            mx::eval(ff);
            freqs_host.assign(ff.data<float>(), ff.data<float>() + ff.size());
        }
        for (int i = 0; i < half_r; ++i) {
            double f = std::pow(static_cast<double>(rbase), -2.0 * i / rope_dims);
            if (static_cast<size_t>(i) < freqs_host.size() && freqs_host[static_cast<size_t>(i)] != 0.0f) {
                f /= static_cast<double>(freqs_host[static_cast<size_t>(i)]);
            }
            inv_freq[static_cast<size_t>(i)] = static_cast<float>(f);
        }
        std::vector<float> cos_h(static_cast<size_t>(T) * static_cast<size_t>(half_r));
        std::vector<float> sin_h(static_cast<size_t>(T) * static_cast<size_t>(half_r));
        for (int t = 0; t < T; ++t) {
            const double p = static_cast<double>(pos_ids[static_cast<size_t>(t)]);
            for (int i = 0; i < half_r; ++i) {
                const double ang = p * static_cast<double>(inv_freq[static_cast<size_t>(i)]);
                cos_h[static_cast<size_t>(t) * static_cast<size_t>(half_r) + static_cast<size_t>(i)] = static_cast<float>(std::cos(ang));
                sin_h[static_cast<size_t>(t) * static_cast<size_t>(half_r) + static_cast<size_t>(i)] = static_cast<float>(std::sin(ang));
            }
        }
        mx::array cs = mx::astype(mx::array(cos_h.data(), {T, 1, half_r}, mx::float32), x2d.dtype());
        mx::array sn = mx::astype(mx::array(sin_h.data(), {T, 1, half_r}, mx::float32), x2d.dtype());
        mx::array x3 = mx::reshape(x2d, {T, nh, hd});
        mx::array rot_in = (rope_dims < hd) ? mx::slice(x3, {0, 0, 0}, {T, nh, rope_dims}) : x3;
        mx::array rot_out = mx::array(0.0f);
        if (interleaved) {
            mx::array pairs = mx::reshape(rot_in, {T, nh, half_r, 2});
            mx::array x0 = mx::squeeze(mx::slice(pairs, {0, 0, 0, 0}, {T, nh, half_r, 1}), -1);
            mx::array x1 = mx::squeeze(mx::slice(pairs, {0, 0, 0, 1}, {T, nh, half_r, 2}), -1);
            mx::array y0 = mx::subtract(mx::multiply(x0, cs), mx::multiply(x1, sn));
            mx::array y1 = mx::add(mx::multiply(x0, sn), mx::multiply(x1, cs));
            rot_out = mx::reshape(mx::stack({y0, y1}, -1), {T, nh, rope_dims});
        } else {
            mx::array x0 = mx::slice(rot_in, {0, 0, 0}, {T, nh, half_r});
            mx::array x1 = mx::slice(rot_in, {0, 0, half_r}, {T, nh, rope_dims});
            mx::array y0 = mx::subtract(mx::multiply(x0, cs), mx::multiply(x1, sn));
            mx::array y1 = mx::add(mx::multiply(x0, sn), mx::multiply(x1, cs));
            rot_out = mx::concatenate({y0, y1}, -1);
        }
        mx::array y3 = (rope_dims < hd)
                           ? mx::concatenate({rot_out, mx::slice(x3, {0, 0, rope_dims}, {T, nh, hd})}, -1)
                           : rot_out;
        return mx::reshape(y3, {T, nh * hd});
    }

    bool execute_ragged_paged(const CompiledIR&          compiled,
                              const RaggedBatchEnvelope& env,
                              PagedKvPool&               pool,
                              std::vector<float>&        out_seq_last_logits) override {
        const int B = static_cast<int>(env.cu_seqlens.size()) - 1;
        const int T = static_cast<int>(env.tokens_flat.size());
        if (B <= 0 || T <= 0) return false;
        if (static_cast<int>(env.pos_ids.size()) != T ||
            static_cast<int>(env.seq_ids.size()) != T ||
            static_cast<int>(env.context_lens.size()) != B ||
            env.cu_seqlens.back() != T) {
            return false;
        }

        auto& pstate = ensure_mlx_paged_pool(pool);
        const int default_hd = resolve_head_dim();

        ExecCtx ectx;
        ectx.n_tokens = T;
        ectx.n_past   = 0;
        ectx.head_dim = default_hd;

        mx::array tok_ids(env.tokens_flat.data(), {T}, mx::int32);
        ectx.slots.emplace("tokens", tok_ids);
        std::unordered_map<std::string, MlxPagedCacheRef> paged_refs;

        // Precompute flat scatter indices per page_size for PagedAppend / PagedRing caches
        auto make_flat_scatter_indices = [&](int ps) -> mx::array {
            std::vector<int32_t> dest(static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) {
                const int b    = env.seq_ids[static_cast<size_t>(t)];
                const int pos  = env.pos_ids[static_cast<size_t>(t)];
                const int phys = env.page_tables[static_cast<size_t>(b)][static_cast<size_t>(pos / ps)];
                dest[static_cast<size_t>(t)] = phys * ps + (pos % ps);
            }
            return mx::array(dest.data(), {T}, mx::int32);
        };

        auto exec_one_op = [&](size_t oi) {
            const OpNode&      node = compiled.ir.ops[oi];
            const OpShapeInfo& sh   = compiled.op_shapes[oi];

            if (node.op == OpType::EMBEDDING) {
                if (const NativeGgufWeight* gw = lookup_gguf(node.weight)) {
                    ectx.slots.insert_or_assign(node.out, apply_gguf_embed(*gw, tok_ids));
                } else if (const QuantWeight* qw = lookup_quant(node.weight)) {
                    mx::array emb = mx::dequantize(mx::take(qw->w, tok_ids, 0),
                                                   mx::take(qw->scales, tok_ids, 0),
                                                   mx::take(qw->biases, tok_ids, 0),
                                                   qw->group_size, qw->bits, qw->mode);
                    ectx.slots.insert_or_assign(node.out, std::move(emb));
                } else {
                    ectx.slots.insert_or_assign(node.out, mx::take(lookup_dense(node.weight, ectx), tok_ids, 0));
                }
                return;
            }
            if (node.op == OpType::ROPE_NEOX && !node.attr.rope_2d) {
                const mx::array& in = ectx.slots.at(node.in0);
                const int hd = (sh.head_dim > 0) ? sh.head_dim
                             : ((node.attr.head_dim > 0) ? node.attr.head_dim : default_hd);
                const int nh = (sh.n_head > 0) ? sh.n_head : (in.shape(-1) / std::max(1, hd));
                const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
                const float rbase   = (sh.rope_base > 0.0f) ? sh.rope_base : cfg_.get_float("rope_base", 10000.0f);
                const mx::array* freqs = node.weight.empty() ? nullptr : try_lookup_dense(node.weight, ectx);
                mx::array x2d = (in.ndim() == 2) ? in : mx::reshape(in, {T, nh * hd});
                ectx.slots.insert_or_assign(
                    node.out,
                    apply_rope_ragged_mlx(x2d, env.pos_ids, hd, nh, rope_dims, rbase, node.attr.rope_interleaved, freqs));
                return;
            }
            if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING) {
                auto bit = pstate.paged_banks.find(node.weight);
                if (bit == pstate.paged_banks.end()) return;
                auto& mb = bit->second;
                const int l = std::clamp(node.layer_idx, 0, static_cast<int>(mb.layers.size()) - 1);
                mx::array src2d = ectx.slots.at(node.in0);
                if (src2d.ndim() != 2) src2d = mx::reshape(src2d, {T, mb.feature_dim});
                if (src2d.dtype() != mb.layers[static_cast<size_t>(l)].dtype()) {
                    src2d = mx::astype(src2d, mb.layers[static_cast<size_t>(l)].dtype());
                }
                mx::array flat_dest = make_flat_scatter_indices(mb.page_size);
                mb.layers[static_cast<size_t>(l)] =
                    mx::scatter(mb.layers[static_cast<size_t>(l)], flat_dest, mx::expand_dims(src2d, 1), 0);
                const int win = (node.op == OpType::CACHE_RING)
                                    ? ((mb.window > 0) ? mb.window : node.attr.ring_len)
                                    : 0;
                paged_refs[node.out] = MlxPagedCacheRef{node.weight, l, win};
                ectx.slots.insert_or_assign(node.out, std::move(src2d));
                return;
            }
            if (node.op == OpType::CACHE_SET) {
                mx::array src = ectx.slots.at(node.in0);
                auto sit = pstate.slot_banks.find(node.weight);
                if (sit != pstate.slot_banks.end()) {
                    auto& sb = sit->second;
                    const int l = std::clamp(node.layer_idx, 0, static_cast<int>(sb.layers.size()) - 1);
                    mx::array src2d = (src.ndim() == 2) ? src : mx::reshape(src, {T, sb.feature_dim});
                    mx::array src_f32 = (src2d.dtype() == mx::float32) ? src2d : mx::astype(src2d, mx::float32);
                    for (int b = 0; b < B; ++b) {
                        const int slot = (b < static_cast<int>(env.state_slots.size()))
                                             ? env.state_slots[static_cast<size_t>(b)] : b;
                        if (slot < 0 || slot >= sb.max_concurrent_seqs) continue;
                        const int t0 = env.cu_seqlens[static_cast<size_t>(b)];
                        const int t1 = env.cu_seqlens[static_cast<size_t>(b + 1)];
                        const int seq_len = t1 - t0;
                        if (seq_len <= 0) continue;
                        const int copy_rows = std::min(seq_len, sb.state_len);
                        const int src_start = t1 - copy_rows;
                        mx::array sub = mx::expand_dims(mx::slice(src_f32, {src_start, 0}, {t1, sb.feature_dim}), 0);
                        sb.layers[static_cast<size_t>(l)] =
                            mx::slice_update(sb.layers[static_cast<size_t>(l)], sub,
                                             {slot, 0, 0}, {slot + 1, copy_rows, sb.feature_dim});
                    }
                }
                ectx.slots.insert_or_assign(node.out, std::move(src));
                return;
            }
            if (node.op == OpType::GQA_ATTENTION &&
                paged_refs.count(node.in1) && paged_refs.count(node.in2)) {
                const auto& kref = paged_refs.at(node.in1);
                const auto& vref = paged_refs.at(node.in2);
                const auto& kb   = pstate.paged_banks.at(kref.cache_name);
                const auto& vb   = pstate.paged_banks.at(vref.cache_name);
                const mx::array& k_flat = kb.layers[static_cast<size_t>(kref.layer_idx)];
                const mx::array& v_flat = vb.layers[static_cast<size_t>(vref.layer_idx)];

                const mx::array& q_all = ectx.slots.at(node.in0);
                const int nh   = (sh.n_head > 0) ? sh.n_head : std::max(1, cfg_.get_int("n_head", 1));
                const int nkv  = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, cfg_.get_int("n_head_kv", 1));
                const int hd   = (sh.head_dim > 0) ? sh.head_dim : (q_all.shape(-1) / nh);
                const float sc = (sh.scale > 0.0f) ? sh.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                const float cap = (sh.softcap > 0.0f) ? sh.softcap : node.attr.softcap;
                const int ps   = kb.page_size;
                const int win  = (kref.window > 0) ? kref.window
                               : ((node.attr.ring_len > 0) ? node.attr.ring_len : sh.ring_len);
                const int grp  = std::max(1, nh / std::max(1, nkv));

                mx::array q2d = (q_all.ndim() == 2) ? q_all : mx::reshape(q_all, {T, nh * hd});
                std::vector<mx::array> seq_outs;
                seq_outs.reserve(static_cast<size_t>(B));

                for (int b = 0; b < B; ++b) {
                    const int t0   = env.cu_seqlens[static_cast<size_t>(b)];
                    const int t1   = env.cu_seqlens[static_cast<size_t>(b + 1)];
                    const int lq   = t1 - t0;
                    if (lq <= 0) continue;
                    const int ctx_len = env.context_lens[static_cast<size_t>(b)];
                    const int min_q_pos = env.pos_ids[static_cast<size_t>(t0)];
                    const int max_q_pos = env.pos_ids[static_cast<size_t>(t1 - 1)];
                    const int k_st  = (win > 0) ? std::max(0, min_q_pos + 1 - win) : 0;
                    const int k_end = std::min(ctx_len, max_q_pos + 1);
                    const int k_cnt = std::max(1, k_end - k_st);

                    std::vector<int32_t> kv_rows(static_cast<size_t>(k_cnt));
                    const auto& pt = env.page_tables[static_cast<size_t>(b)];
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        const int j = k_st + ji;
                        kv_rows[static_cast<size_t>(ji)] = pt[static_cast<size_t>(j / ps)] * ps + (j % ps);
                    }
                    mx::array ridx(kv_rows.data(), {k_cnt}, mx::int32);
                    mx::array kb_s = mx::transpose(mx::reshape(mx::take(k_flat, ridx, 0), {1, k_cnt, nkv, hd}), {0, 2, 1, 3});
                    mx::array vb_s = mx::transpose(mx::reshape(mx::take(v_flat, ridx, 0), {1, k_cnt, nkv, hd}), {0, 2, 1, 3});
                    mx::array qb_s = mx::transpose(mx::reshape(mx::slice(q2d, {t0, 0}, {t1, nh * hd}), {1, lq, nh, hd}), {0, 2, 1, 3});
                    if (grp > 1) {
                        kb_s = mx::repeat(kb_s, grp, 1);
                        vb_s = mx::repeat(vb_s, grp, 1);
                    }
                    mx::array scores = mx::multiply(
                        mx::matmul(mx::astype(qb_s, mx::float32), mx::swapaxes(mx::astype(kb_s, mx::float32), -1, -2)),
                        mx::array(sc, mx::float32));
                    if (cap > 0.0f) {
                        mx::array ca = mx::array(cap, mx::float32);
                        scores = mx::multiply(ca, mx::tanh(mx::divide(scores, ca)));
                    }
                    std::vector<float> mask_h(static_cast<size_t>(lq) * static_cast<size_t>(k_cnt), -1e9f);
                    for (int qi = 0; qi < lq; ++qi) {
                        const int q_pos = env.pos_ids[static_cast<size_t>(t0 + qi)];
                        const int lo    = (win > 0) ? std::max(0, q_pos + 1 - win) : 0;
                        for (int ji = 0; ji < k_cnt; ++ji) {
                            const int k_pos = k_st + ji;
                            if (k_pos >= lo && k_pos <= q_pos) {
                                mask_h[static_cast<size_t>(qi) * static_cast<size_t>(k_cnt) + static_cast<size_t>(ji)] = 0.0f;
                            }
                        }
                    }
                    scores = mx::add(scores, mx::array(mask_h.data(), {1, 1, lq, k_cnt}, mx::float32));
                    mx::array probs = mx::softmax(scores, -1, /*precise=*/true);
                    mx::array attn  = mx::astype(mx::matmul(probs, mx::astype(vb_s, mx::float32)), q2d.dtype());
                    seq_outs.push_back(mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {lq, nh * hd}));
                }
                mx::array merged = (seq_outs.size() == 1u) ? std::move(seq_outs[0]) : mx::concatenate(seq_outs, 0);
                ectx.slots.insert_or_assign(node.out, std::move(merged));
                return;
            }
            // All remaining is_cross_token == false ops execute directly on flattened [T_total, D]!
            dispatch_op(*this, node, ectx);
        };

        if (!compiled.exec_plan.empty()) {
            for (const auto& step : compiled.exec_plan) {
                if (step.kind == FusedStepKind::FusedElemChain) {
                    const auto& first = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                    const auto& last  = compiled.ir.ops[static_cast<size_t>(step.op_end - 1)];
                    mx::array v = ectx.slots.at(first.in0);
                    for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                        const mx::array* w = nd.weight.empty() ? nullptr : try_lookup_dense(nd.weight, ectx);
                        v = apply_pointwise_mlx(v, nd, w);
                    }
                    ectx.slots.insert_or_assign(last.out, std::move(v));
                    continue;
                }
                if (step.kind == FusedStepKind::FusedMoeRouterTopK) {
                    const auto& first   = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                    const auto& topk_nd = compiled.ir.ops[static_cast<size_t>(step.op_end - 1)];
                    mx::array v = ectx.slots.at(first.in0);
                    for (int oi = step.op_begin; oi < step.op_end - 1; ++oi) {
                        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                        const mx::array* w = nd.weight.empty() ? nullptr : try_lookup_dense(nd.weight, ectx);
                        v = apply_router_step_mlx(v, nd, w);
                    }
                    auto [probs, inds] = apply_topk_mlx(v, topk_nd);
                    ectx.slots.insert_or_assign(topk_nd.out, std::move(probs));
                    const std::string idx_out = !topk_nd.out2.empty()
                                                    ? topk_nd.out2
                                                    : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
                    if (!idx_out.empty()) ectx.slots.insert_or_assign(idx_out, std::move(inds));
                    continue;
                }
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    exec_one_op(static_cast<size_t>(oi));
                }
            }
        } else {
            for (size_t oi = 0; oi < compiled.ir.ops.size(); ++oi) {
                exec_one_op(oi);
            }
        }

        auto lit = ectx.slots.find("logits");
        if (lit == ectx.slots.end()) return false;
        mx::array logits_all = mx::astype(lit->second, mx::float32);
        if (logits_all.ndim() == 3) logits_all = mx::squeeze(logits_all, 0);

        std::vector<int32_t> last_indices(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            last_indices[static_cast<size_t>(b)] = env.cu_seqlens[static_cast<size_t>(b + 1)] - 1;
        }
        mx::array last_logits = mx::take(logits_all, mx::array(last_indices.data(), {B}, mx::int32), 0);

        // Evaluate last logits + updated paged/slot banks in ONE Metal batch
        std::vector<mx::array> eval_list;
        eval_list.push_back(last_logits);
        for (auto& [_, mb] : pstate.paged_banks) for (auto& a : mb.layers) eval_list.push_back(a);
        for (auto& [_, sb] : pstate.slot_banks)  for (auto& a : sb.layers) eval_list.push_back(a);
        mx::eval(eval_list);

        // Mirror SlotState buffers into PagedKvPool host view for inspection
        for (const auto& [name, sb] : pstate.slot_banks) {
            if (auto* host_sb = pool.find_slot_bank(name)) {
                for (int l = 0; l < static_cast<int>(sb.layers.size()) && l < host_sb->n_layers; ++l) {
                    const float* p = sb.layers[static_cast<size_t>(l)].data<float>();
                    const size_t n = sb.layers[static_cast<size_t>(l)].size();
                    if (host_sb->layers[static_cast<size_t>(l)].size() == n) {
                        std::copy_n(p, n, host_sb->layers[static_cast<size_t>(l)].data());
                    }
                }
            }
        }

        const int V = last_logits.shape(-1);
        out_seq_last_logits.assign(last_logits.data<float>(), last_logits.data<float>() + static_cast<size_t>(B * V));
        return true;
    }

    mx::array run_dense_forward(const CompiledIR& compiled,
                                const mx::array&  x,
                                const std::unordered_map<std::string, mx::array>* param_override) {
        ExecCtx ectx;
        ectx.n_tokens       = x.shape(0);
        ectx.head_dim       = resolve_head_dim();
        ectx.param_override = param_override;
        ectx.slots.emplace("inputs", x);
        if (!compiled.exec_plan.empty() && !param_override) {
            for (const auto& step : compiled.exec_plan) {
                if (step.kind == FusedStepKind::FusedElemChain) {
                    const auto& first = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                    const auto& last  = compiled.ir.ops[static_cast<size_t>(step.op_end - 1)];
                    mx::array v = ectx.slots.at(first.in0);
                    for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                        const mx::array* w = nd.weight.empty() ? nullptr : try_lookup_dense(nd.weight, ectx);
                        v = apply_pointwise_mlx(v, nd, w);
                    }
                    ectx.slots.insert_or_assign(last.out, std::move(v));
                    continue;
                }
                if (step.kind == FusedStepKind::FusedMoeRouterTopK) {
                    const auto& first   = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                    const auto& topk_nd = compiled.ir.ops[static_cast<size_t>(step.op_end - 1)];
                    mx::array v = ectx.slots.at(first.in0);
                    for (int oi = step.op_begin; oi < step.op_end - 1; ++oi) {
                        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                        const mx::array* w = nd.weight.empty() ? nullptr : try_lookup_dense(nd.weight, ectx);
                        v = apply_router_step_mlx(v, nd, w);
                    }
                    auto [probs, inds] = apply_topk_mlx(v, topk_nd);
                    ectx.slots.insert_or_assign(topk_nd.out, std::move(probs));
                    const std::string idx_out = !topk_nd.out2.empty()
                                                    ? topk_nd.out2
                                                    : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
                    if (!idx_out.empty()) ectx.slots.insert_or_assign(idx_out, std::move(inds));
                    continue;
                }
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    dispatch_op(*this, compiled.ir.ops[static_cast<size_t>(oi)], ectx);
                }
            }
        } else {
            for (const auto& node : compiled.ir.ops) {
                dispatch_op(*this, node, ectx);
            }
        }
        return ectx.slots.at("logits");
    }

    void ensure_paired_kv_capacity(int needed_len) {
        if (paired_kv_banks_.empty()) return;
        std::vector<mx::array> to_eval;
        for (auto& pb : paired_kv_banks_) {
            const size_t nl = pb.layers.size();
            if (pb.is_ring) {
                const int rlen = std::max(1, pb.max_len);
                for (size_t l = 0; l < nl; ++l) {
                    if (pb.layer_capacity[l] < rlen || pb.layers[l].shape(2) < rlen) {
                        pb.layers[l] = mx::zeros({2, pb.n_head_kv, rlen, pb.head_dim}, pb.dtype);
                        pb.layer_capacity[l] = rlen;
                        to_eval.push_back(pb.layers[l]);
                    }
                }
            } else {
                for (size_t l = 0; l < nl; ++l) {
                    if (pb.layer_capacity[l] < needed_len) {
                        const int target_cap = std::max(pad_up(needed_len, 256), 256);
                        const int grow       = target_cap - pb.layer_capacity[l];
                        mx::array pad        = mx::zeros({2, pb.n_head_kv, grow, pb.head_dim}, pb.dtype);
                        pb.layers[l] = (pb.layer_capacity[l] > 0)
                                           ? mx::concatenate({pb.layers[l], pad}, 2)
                                           : std::move(pad);
                        pb.layer_capacity[l] = target_cap;
                        to_eval.push_back(pb.layers[l]);
                    }
                }
            }
        }
        if (!to_eval.empty()) mx::eval(to_eval);
    }

#if LLMOO_MLX_DIRECT_METAL
    void build_fast_decode_plan(const CompiledIR& compiled) {
        fd_state_.reset();
        if (plan_compute_dtype_ != mx::float16 || gguf_weights_.empty() ||
            !ple_tables_.empty() || mtp_.ready ||
            logits_slot_id_ < 0 || lm_head_step_idx_ < 0) {
            return;
        }
        if (std::getenv("LLMOO_DISABLE_FAST_DECODE") != nullptr) return;

        auto state = std::make_shared<FdGraphState>();
        state->dummy_f16      = &dummy_f16_;
        state->logits_slot_id = logits_slot_id_;

        std::vector<int> slot_dims(num_slots_, 0);
        int max_lm_n = 0;
        const int head_dim_def = cached_head_dim_;
        const float attn_scale_def = 1.0f / std::sqrt(static_cast<float>(std::max(1, head_dim_def)));

        size_t sidx = 0;
        while (sidx < plan_.size()) {
            const CompiledStep& st = plan_[sidx];

            // 1. EMBEDDING (+ optional SCALE + optional first RMS_NORM)
            if (st.kind == StepKind::Op && st.op == OpType::EMBEDDING && st.in0 == tokens_slot_id_) {
                FdCompiledOp fop;
                fop.kind  = FdOpKind::EmbedScaleNorm;
                fop.out0  = st.out;
                fop.scale = 1.0f;
                if (st.gw) {
                    fop.fmt = static_cast<uint32_t>(st.gw->fmt);
                    fop.K   = static_cast<uint32_t>(st.gw->in_features);
                    fop.w0  = &st.gw->buf0;
                    fop.w1  = (st.gw->buf1.ndim() > 0) ? &st.gw->buf1 : nullptr;
                    fop.w2  = (st.gw->buf2.ndim() > 0) ? &st.gw->buf2 : nullptr;
                } else if (st.dw && st.dw->dtype() == mx::float16 && st.dw->ndim() == 2) {
                    fop.fmt = 99u;
                    fop.K   = static_cast<uint32_t>(st.dw->shape(1));
                    fop.w0  = st.dw;
                } else {
                    return;
                }
                slot_dims[static_cast<size_t>(fop.out0)] = static_cast<int>(fop.K);
                ++sidx;

                if (sidx < plan_.size() && plan_[sidx].kind == StepKind::Op &&
                    plan_[sidx].op == OpType::SCALE && plan_[sidx].in0 == fop.out0 &&
                    plan_[sidx].dw == nullptr) {
                    const OpNode& sc_nd = compiled.ir.ops[plan_[sidx].orig_op_idx];
                    fop.scale *= sc_nd.attr.scale;
                    fop.out0 = plan_[sidx].out;
                    slot_dims[static_cast<size_t>(fop.out0)] = static_cast<int>(fop.K);
                    ++sidx;
                }
                if (sidx < plan_.size() && plan_[sidx].kind == StepKind::Op &&
                    plan_[sidx].op == OpType::RMS_NORM && plan_[sidx].in0 == fop.out0 &&
                    plan_[sidx].dw != nullptr && plan_[sidx].dw->dtype() == mx::float16 &&
                    compiled.ir.ops[plan_[sidx].orig_op_idx].attr.head_dim == 0) {
                    const OpShapeInfo& sh = compiled.op_shapes[plan_[sidx].orig_op_idx];
                    fop.w3   = plan_[sidx].dw;
                    fop.out1 = plan_[sidx].out;
                    fop.eps  = (sh.eps > 0.0f) ? sh.eps : cached_rms_eps_;
                    slot_dims[static_cast<size_t>(fop.out1)] = static_cast<int>(fop.K);
                    ++sidx;
                }
                state->ops.push_back(fop);
                continue;
            }

            // 2. Standalone RMS_NORM
            if (st.kind == StepKind::Op && st.op == OpType::RMS_NORM &&
                st.dw != nullptr && st.dw->dtype() == mx::float16 &&
                compiled.ir.ops[st.orig_op_idx].attr.head_dim == 0) {
                const OpShapeInfo& sh = compiled.op_shapes[st.orig_op_idx];
                FdCompiledOp fop;
                fop.kind = FdOpKind::RmsNorm;
                fop.in0  = st.in0;
                fop.out0 = st.out;
                fop.w0   = st.dw;
                fop.K    = static_cast<uint32_t>(st.dw->shape(0));
                fop.eps  = (sh.eps > 0.0f) ? sh.eps : cached_rms_eps_;
                slot_dims[static_cast<size_t>(fop.out0)] = static_cast<int>(fop.K);
                state->ops.push_back(fop);
                ++sidx;
                continue;
            }

            // 3. FusedGgufQKV (32-elem homogeneous OR heterogeneous Q5_0 Q/K + Q8_0 V)
            if (st.kind == StepKind::FusedGgufQKV) {
                const auto& fq = fused_gguf_qkvs_[st.fused_idx];
                if (!((fq.homogeneous || (fq.het_q50_q80 && ((fq.n_q + fq.n_k) % 2 == 0))) && gguf_fmt_is_32(fq.merged_w.fmt))) return;
                FdCompiledOp fop;
                fop.kind        = FdOpKind::QKV32;
                fop.in0         = fq.in_slot;
                fop.out0        = fq.q_slot;
                fop.out1        = fq.k_slot;
                fop.out2        = fq.v_slot;
                fop.fmt         = static_cast<uint32_t>(fq.merged_w.fmt);
                fop.K           = static_cast<uint32_t>(fq.merged_w.in_features);
                fop.n_q         = static_cast<uint32_t>(fq.n_q);
                fop.n_k         = static_cast<uint32_t>(fq.n_k);
                fop.n_v         = static_cast<uint32_t>(fq.n_v);
                fop.het_q50_q80 = fq.het_q50_q80 ? 1u : 0u;
                fop.w0          = &fq.merged_w.buf0;
                fop.w1          = (fq.merged_w.buf1.ndim() > 0) ? &fq.merged_w.buf1 : nullptr;
                fop.w2          = (fq.merged_w.buf2.ndim() > 0) ? &fq.merged_w.buf2 : nullptr;
                fop.w3          = fq.het_q50_q80 ? &fq.v_w->buf0 : nullptr;
                fop.w4          = fq.het_q50_q80 ? &fq.v_w->buf1 : nullptr;
                fop.bias        = fq.merged_bias ? &(*fq.merged_bias) : nullptr;
                slot_dims[static_cast<size_t>(fop.out0)] = fq.n_q;
                slot_dims[static_cast<size_t>(fop.out1)] = fq.n_k;
                slot_dims[static_cast<size_t>(fop.out2)] = fq.n_v;
                state->ops.push_back(fop);
                ++sidx;
                continue;
            }

            // 4. Fused QKNorm + RoPE + In-Place KV Write + Online Flash-GQA
            if (st.kind == StepKind::FusedQKNormRopeKV && sidx + 1 < plan_.size()) {
                const CompiledStep& nxt = plan_[sidx + 1];
                const auto& fr = fused_qk_norm_rope_kvs_[st.fused_idx];
                if (nxt.kind != StepKind::Op || nxt.op != OpType::GQA_ATTENTION) return;
                if (nxt.in0 != fr.q_out_slot || nxt.in1 != fr.k_out_slot || nxt.in2 != fr.v_out_slot) return;
                const OpNode&      gqa_op = compiled.ir.ops[nxt.orig_op_idx];
                const OpShapeInfo& gqa_sh = compiled.op_shapes[nxt.orig_op_idx];
                const float cap = (gqa_sh.softcap > 0.0f) ? gqa_sh.softcap : gqa_op.attr.softcap;
                if (cap > 0.0f) return;
                auto& pb = paired_kv_banks_[fr.paired_bank_idx];
                if (pb.dtype != mx::float16) return;
                if (fr.head_dim != 64 && fr.head_dim != 128 && fr.head_dim != 256) return;
                const size_t l = static_cast<size_t>(pb.k_bank->spec.per_layer ? fr.layer_idx : 0);
                if (l >= pb.layers.size()) return;
                if (fr.has_qk_norm && (fr.q_norm_w->dtype() != mx::float16 || fr.k_norm_w->dtype() != mx::float16)) return;

                FdCompiledOp fop;
                fop.kind         = FdOpKind::QKNormRopeKVGQA;
                fop.in0          = fr.q_in_slot;
                fop.in1          = fr.k_in_slot;
                fop.out1         = fr.v_in_slot;
                fop.out0         = nxt.out;
                fop.w0           = fr.has_qk_norm ? fr.q_norm_w : nullptr;
                fop.w1           = fr.has_qk_norm ? fr.k_norm_w : nullptr;
                fop.inv_freq     = fr.inv_freq;
                fop.kv_layer_ptr = &pb.layers[l];
                fop.n_head       = static_cast<uint32_t>(fr.n_head);
                fop.n_kv         = static_cast<uint32_t>(fr.n_head_kv);
                fop.head_dim     = static_cast<uint32_t>(fr.head_dim);
                fop.rope_dim     = static_cast<uint32_t>(fr.rope_dim);
                fop.has_qk_norm  = fr.has_qk_norm ? 1u : 0u;
                fop.interleaved  = fr.interleaved ? 1u : 0u;
                fop.is_ring      = pb.is_ring ? 1u : 0u;
                fop.ring_len     = static_cast<uint32_t>(std::max(1, pb.max_len));
                fop.eps          = fr.eps;
                fop.scale        = (gqa_sh.scale > 0.0f) ? gqa_sh.scale : attn_scale_def;
                slot_dims[static_cast<size_t>(fop.out0)] = fr.n_head * fr.head_dim;
                state->ops.push_back(fop);
                sidx += 2;
                continue;
            }

            // 5. FusedPostNormResPreNorm
            if (st.kind == StepKind::FusedPostNormResPreNorm) {
                const auto& fp = fused_postnorm_res_prenorms_[st.fused_idx];
                if (fp.w_post->dtype() != mx::float16 || fp.w_pre->dtype() != mx::float16) return;
                FdCompiledOp fop;
                fop.kind = FdOpKind::PostNormResPreNorm;
                fop.in0  = fp.x_in_slot;
                fop.in1  = fp.br_in_slot;
                fop.out0 = fp.x_out_slot;
                fop.out1 = fp.h_out_slot;
                fop.w0   = fp.w_post;
                fop.w1   = fp.w_pre;
                fop.K    = static_cast<uint32_t>(fp.w_post->shape(0));
                fop.eps  = fp.eps;
                slot_dims[static_cast<size_t>(fop.out0)] = static_cast<int>(fop.K);
                slot_dims[static_cast<size_t>(fop.out1)] = static_cast<int>(fop.K);
                state->ops.push_back(fop);
                ++sidx;
                continue;
            }

            // 6. FusedResidualRmsNorm
            if (st.kind == StepKind::FusedResidualRmsNorm) {
                if (!st.dw || st.dw->dtype() != mx::float16) return;
                const size_t rms_oi = st.orig_op_idx + 1u;
                const float eps = (rms_oi < compiled.op_shapes.size() && compiled.op_shapes[rms_oi].eps > 0.0f)
                                      ? compiled.op_shapes[rms_oi].eps
                                      : cached_rms_eps_;
                FdCompiledOp fop;
                fop.kind = FdOpKind::ResRmsNorm;
                fop.in0  = st.in0;
                fop.in1  = st.in1;
                fop.out0 = st.out;
                fop.out1 = st.out2;
                fop.w0   = st.dw;
                fop.K    = static_cast<uint32_t>(st.dw->shape(0));
                fop.eps  = eps;
                slot_dims[static_cast<size_t>(fop.out0)] = static_cast<int>(fop.K);
                slot_dims[static_cast<size_t>(fop.out1)] = static_cast<int>(fop.K);
                state->ops.push_back(fop);
                ++sidx;
                continue;
            }

            // 7. FusedGgufGateUp
            if (st.kind == StepKind::FusedGgufGateUp) {
                const auto& fg = fused_gguf_gateups_[st.fused_idx];
                if (fg.gate_b || fg.up_b) return;
                FdCompiledOp fop;
                fop.kind     = FdOpKind::GateUp;
                fop.in0      = fg.in_slot;
                fop.out0     = fg.out_slot;
                fop.fmt      = static_cast<uint32_t>(fg.gate_w->fmt);
                fop.K        = static_cast<uint32_t>(fg.gate_w->in_features);
                fop.N        = static_cast<uint32_t>(fg.gate_w->out_features);
                fop.act_mode = static_cast<uint32_t>(fg.act_mode);
                fop.w0       = &fg.gate_w->buf0;
                fop.w1       = (fg.gate_w->buf1.ndim() > 0) ? &fg.gate_w->buf1 : nullptr;
                fop.w2       = (fg.gate_w->buf2.ndim() > 0) ? &fg.gate_w->buf2 : nullptr;
                fop.w3       = &fg.up_w->buf0;
                fop.w4       = (fg.up_w->buf1.ndim() > 0) ? &fg.up_w->buf1 : nullptr;
                fop.w5       = (fg.up_w->buf2.ndim() > 0) ? &fg.up_w->buf2 : nullptr;
                slot_dims[static_cast<size_t>(fop.out0)] = fg.gate_w->out_features;
                state->ops.push_back(fop);
                ++sidx;
                continue;
            }

            // 8. Native GGUF LINEAR (attn_output, ffn_down, or LMHead)
            if (st.kind == StepKind::Op && st.op == OpType::LINEAR && st.gw != nullptr) {
                if (st.dbias && st.dbias->dtype() != mx::float16) return;
                const bool is_lm = (static_cast<int>(sidx) == lm_head_step_idx_);
                FdCompiledOp fop;
                fop.kind = is_lm ? FdOpKind::LMHeadArgmax : FdOpKind::Linear;
                fop.in0  = st.in0;
                fop.out0 = st.out;
                fop.fmt  = static_cast<uint32_t>(st.gw->fmt);
                fop.K    = static_cast<uint32_t>(st.gw->in_features);
                fop.N    = static_cast<uint32_t>(st.gw->out_features);
                fop.w0   = &st.gw->buf0;
                fop.w1   = (st.gw->buf1.ndim() > 0) ? &st.gw->buf1 : nullptr;
                fop.w2   = (st.gw->buf2.ndim() > 0) ? &st.gw->buf2 : nullptr;
                fop.bias = st.dbias;
                if (is_lm) {
                    max_lm_n = std::max(max_lm_n, st.gw->out_features);
                } else {
                    slot_dims[static_cast<size_t>(fop.out0)] = st.gw->out_features;
                }
                state->ops.push_back(fop);
                ++sidx;
                continue;
            }

            // 9. Optional final LOGIT_SOFTCAP
            if (st.kind == StepKind::Op && st.op == OpType::LOGIT_SOFTCAP &&
                sidx + 1 == plan_.size() && lm_head_has_softcap_) {
                const OpShapeInfo& sh = compiled.op_shapes[st.orig_op_idx];
                FdCompiledOp fop;
                fop.kind    = FdOpKind::LogitSoftcap;
                fop.N       = static_cast<uint32_t>(std::max(1, max_lm_n));
                fop.softcap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                state->ops.push_back(fop);
                ++sidx;
                continue;
            }

            return;
        }

        if (max_lm_n <= 0) return;

        // Pass 2: Prologue Fusion — eliminate PostNormResPreNorm & ResRmsNorm dispatches/barriers!
        // Pattern: [Linear(sk2, N<=2048)] -> [PostNormResPreNorm | ResRmsNorm] -> [GateUp | QKV32]
        auto slot_is_dead_after = [&](const std::vector<FdCompiledOp>& ops, size_t start_idx, int slot) -> bool {
            if (slot < 0) return true;
            for (size_t j = start_idx; j < ops.size(); ++j) {
                const auto& o = ops[j];
                bool reads = false;
                switch (o.kind) {
                    case FdOpKind::EmbedScaleNorm:
                    case FdOpKind::LogitSoftcap:
                        break;
                    case FdOpKind::QKNormRopeKVGQA:
                        reads = (o.in0 == slot || o.in1 == slot || o.out1 == slot);
                        break;
                    case FdOpKind::PostNormResPreNorm:
                    case FdOpKind::ResRmsNorm:
                        reads = (o.in0 == slot || o.in1 == slot);
                        break;
                    default:
                        reads = (o.in0 == slot);
                        break;
                }
                if (reads) return false;
                bool writes = false;
                switch (o.kind) {
                    case FdOpKind::EmbedScaleNorm:
                        writes = (o.out0 == slot || o.out1 == slot);
                        break;
                    case FdOpKind::QKV32:
                        writes = (o.out0 == slot || o.out1 == slot || o.out2 == slot);
                        break;
                    case FdOpKind::PostNormResPreNorm:
                    case FdOpKind::ResRmsNorm:
                        writes = (o.out0 == slot || o.out1 == slot);
                        break;
                    case FdOpKind::LogitSoftcap:
                        break;
                    default:
                        writes = (o.out0 == slot);
                        break;
                }
                if (writes) return true;
            }
            return (slot != logits_slot_id_);
        };

        std::vector<int> cur_buf(num_slots_);
        for (size_t sid = 0; sid < num_slots_; ++sid) cur_buf[sid] = static_cast<int>(sid);
        std::unordered_map<int, int> alt_buf;
        auto map_in = [&](int s) -> int {
            return (s >= 0 && static_cast<size_t>(s) < cur_buf.size()) ? cur_buf[static_cast<size_t>(s)] : s;
        };
        auto get_distinct_out = [&](int s, int conflict_buf, int dim) -> int {
            int& cb = cur_buf[static_cast<size_t>(s)];
            if (cb != conflict_buf) return cb;
            auto it = alt_buf.find(s);
            if (it == alt_buf.end()) {
                const int alt = static_cast<int>(slot_dims.size());
                slot_dims.push_back(dim);
                alt_buf[s] = alt;
                cb = alt;
            } else {
                cb = (cb == s) ? it->second : s;
            }
            return cb;
        };

        std::vector<FdCompiledOp> raw_ops = std::move(state->ops);
        state->ops.clear();
        state->ops.reserve(raw_ops.size());
        uint32_t max_part_sq = 1u;

        auto should_use_sk2 = [&](const FdCompiledOp& op) -> bool {
            const bool is_32 = (op.fmt <= 4u);
            return (op.N <= 2048u && (is_32 ? (op.K >= 256u) : (op.K >= 512u)));
        };

        size_t i = 0;
        while (i < raw_ops.size()) {
            bool fused = false;
            if (i + 2 < raw_ops.size()) {
                const auto& lin = raw_ops[i];
                const auto& nrm = raw_ops[i + 1];
                const auto& nxt = raw_ops[i + 2];
                const bool lin_ok = (lin.kind == FdOpKind::Linear && lin.N <= 2048u);
                const bool nxt_ok = ((nxt.kind == FdOpKind::GateUp || nxt.kind == FdOpKind::QKV32) &&
                                     nxt.K == lin.N && nxt.K <= 2048u && (nxt.K % 4u == 0u));

                if (lin_ok && nxt_ok && nrm.kind == FdOpKind::PostNormResPreNorm &&
                    nrm.in1 == lin.out0 && nrm.in0 != lin.out0 &&
                    nxt.in0 == nrm.out1 &&
                    slot_is_dead_after(raw_ops, i + 3, nrm.out1)) {
                    FdCompiledOp flin = lin;
                    FdCompiledOp fnxt = nxt;
                    const int x_in_b  = map_in(nrm.in0);
                    const int x_out_b = get_distinct_out(nrm.out0, x_in_b, static_cast<int>(nrm.K));
                    flin.in0      = map_in(lin.in0);
                    flin.out0     = map_in(lin.out0);
                    flin.x_res_in = x_in_b;
                    flin.w_post   = nrm.w0;
                    flin.sq_mode  = 2u;
                    flin.use_sk2  = should_use_sk2(flin) ? 1u : 0u;
                    const uint32_t nsq = flin.use_sk2 ? ((lin.N + 7u) / 8u) : ((lin.N + 3u) / 4u);
                    max_part_sq = std::max(max_part_sq, nsq);

                    fnxt.in0           = flin.out0; // br
                    fnxt.out0          = map_in(nxt.out0);
                    if (fnxt.kind == FdOpKind::QKV32) {
                        fnxt.out1 = map_in(nxt.out1);
                        fnxt.out2 = map_in(nxt.out2);
                    }
                    fnxt.prologue_mode = 2u;
                    fnxt.x_res_in      = x_in_b;
                    fnxt.x_res_out     = x_out_b;
                    fnxt.w_post        = nrm.w0;
                    fnxt.w_pre         = nrm.w1;
                    fnxt.n_sq          = nsq;
                    fnxt.eps           = nrm.eps;

                    state->ops.push_back(flin);
                    state->ops.push_back(fnxt);
                    i += 3;
                    fused = true;
                } else if (lin_ok && nxt_ok && nrm.kind == FdOpKind::ResRmsNorm &&
                           ((nrm.in1 == lin.out0 && nrm.in0 != lin.out0) ||
                            (nrm.in0 == lin.out0 && nrm.in1 != lin.out0)) &&
                           nxt.in0 == nrm.out1 &&
                           slot_is_dead_after(raw_ops, i + 2, lin.out0) &&
                           slot_is_dead_after(raw_ops, i + 3, nrm.out1)) {
                    const int x_in_slot = (nrm.in1 == lin.out0) ? nrm.in0 : nrm.in1;
                    FdCompiledOp flin = lin;
                    FdCompiledOp fnxt = nxt;
                    const int x_in_b  = map_in(x_in_slot);
                    const int x_out_b = get_distinct_out(nrm.out0, x_in_b, static_cast<int>(nrm.K));
                    flin.use_sk2 = should_use_sk2(flin) ? 1u : 0u;
                    const uint32_t nsq = flin.use_sk2 ? ((lin.N + 7u) / 8u) : ((lin.N + 3u) / 4u);
                    max_part_sq = std::max(max_part_sq, nsq);

                    flin.in0      = map_in(lin.in0);
                    flin.x_res_in = x_in_b;
                    flin.out0     = x_out_b;
                    flin.sq_mode  = 1u;

                    fnxt.in0           = x_out_b; // x_new
                    fnxt.out0          = map_in(nxt.out0);
                    if (fnxt.kind == FdOpKind::QKV32) {
                        fnxt.out1 = map_in(nxt.out1);
                        fnxt.out2 = map_in(nxt.out2);
                    }
                    fnxt.prologue_mode = 1u;
                    fnxt.w_pre         = nrm.w0;
                    fnxt.n_sq          = nsq;
                    fnxt.eps           = nrm.eps;

                    state->ops.push_back(flin);
                    state->ops.push_back(fnxt);
                    i += 3;
                    fused = true;
                }
            }
            if (!fused) {
                FdCompiledOp op = raw_ops[i];
                switch (op.kind) {
                    case FdOpKind::EmbedScaleNorm:
                        op.out0 = map_in(op.out0);
                        if (op.out1 >= 0) op.out1 = map_in(op.out1);
                        break;
                    case FdOpKind::QKNormRopeKVGQA:
                        op.in0  = map_in(op.in0);
                        op.in1  = map_in(op.in1);
                        op.out1 = map_in(op.out1); // v_in
                        op.out0 = map_in(op.out0);
                        break;
                    case FdOpKind::QKV32:
                        op.in0  = map_in(op.in0);
                        op.out0 = map_in(op.out0);
                        op.out1 = map_in(op.out1);
                        op.out2 = map_in(op.out2);
                        break;
                    case FdOpKind::PostNormResPreNorm:
                    case FdOpKind::ResRmsNorm:
                        op.in0  = map_in(op.in0);
                        op.in1  = map_in(op.in1);
                        op.out0 = map_in(op.out0);
                        op.out1 = map_in(op.out1);
                        break;
                    case FdOpKind::LogitSoftcap:
                        break;
                    default:
                        op.in0  = map_in(op.in0);
                        op.out0 = map_in(op.out0);
                        break;
                }
                state->ops.push_back(op);
                ++i;
            }
        }

        std::vector<mx::array> allocs;
        state->slot_bufs.reserve(slot_dims.size());
        for (size_t sid = 0; sid < slot_dims.size(); ++sid) {
            const int d = std::max(1, slot_dims[sid]);
            mx::array buf = mx::zeros({d}, mx::float16);
            allocs.push_back(buf);
            state->slot_bufs.push_back(std::move(buf));
        }
        const int rows_per_tg = (max_lm_n >= 16384) ? 32 : 16;
        const int n_part      = (max_lm_n + rows_per_tg - 1) / rows_per_tg;
        state->part_val = mx::zeros({n_part}, mx::float32);
        state->part_idx = mx::zeros({n_part}, mx::uint32);
        state->part_sq  = mx::zeros({static_cast<int>(max_part_sq * 4u)}, mx::float32);
        allocs.push_back(state->part_val);
        allocs.push_back(state->part_idx);
        allocs.push_back(state->part_sq);
        mx::eval(allocs);

        const auto gpu_s = mx::default_stream(mx::Device::gpu);
        state->sync_ev = NS::TransferPtr(mx::metal::device(gpu_s.device).mtl_device()->newEvent());
        const auto& pipes = LlmooDirectMetalPipelines::get(gpu_s);
        for (auto& op : state->ops) {
            const uint32_t hb = op.bias ? 1u : 0u;
            switch (op.kind) {
                case FdOpKind::EmbedScaleNorm:
                    op.pso = pipes.embed_scale_norm;
                    break;
                case FdOpKind::RmsNorm:
                    op.pso = pipes.rmsnorm;
                    break;
                case FdOpKind::QKV32:
                    op.pso = pipes.get_qkv_32(gpu_s, op.fmt, op.het_q50_q80, op.prologue_mode);
                    break;
                case FdOpKind::QKNormRopeKVGQA:
                    op.pso = (op.head_dim == 256u)
                                 ? pipes.qk_rope_kv_gqa_256
                                 : ((op.head_dim == 128u) ? pipes.qk_rope_kv_gqa_128 : pipes.qk_rope_kv_gqa_64);
                    break;
                case FdOpKind::Linear: {
                    if (should_use_sk2(op)) {
                        op.use_sk2 = 1u;
                        op.pso     = pipes.get_gemv_sk2(gpu_s, op.fmt, hb, op.sq_mode);
                    } else if (op.N <= 2048u) {
                        op.use_sk2 = 0u;
                        op.pso     = pipes.get_gemv_nr2(gpu_s, op.fmt, hb, op.sq_mode);
                    } else {
                        op.use_sk2 = 0u;
                        op.pso     = pipes.get_gemv_nr4(gpu_s, op.fmt, hb);
                    }
                    break;
                }
                case FdOpKind::PostNormResPreNorm:
                    op.pso = pipes.postnorm_res_prenorm;
                    break;
                case FdOpKind::ResRmsNorm:
                    op.pso = pipes.res_rmsnorm;
                    break;
                case FdOpKind::GateUp:
                    op.pso = pipes.get_gateup(gpu_s, op.fmt, op.act_mode, op.prologue_mode);
                    break;
                case FdOpKind::LMHeadArgmax:
                    op.pso     = pipes.get_lmhead_argmax(gpu_s, op.fmt, hb);
                    op.pso_alt = pipes.get_gemv_nr4(gpu_s, op.fmt, hb);
                    break;
                case FdOpKind::LogitSoftcap:
                    op.pso = pipes.logit_softcap;
                    break;
            }
        }
        fd_state_ = std::move(state);
    }

    mx::array run_fast_decode(const mx::array& token_ids, int n_past, bool greedy) {
        ensure_paired_kv_capacity(n_past + 1);
        mx::array ids_i32 = (token_ids.dtype() == mx::int32) ? token_ids : mx::astype(token_ids, mx::int32);
        if (ids_i32.ndim() != 1 || ids_i32.shape(0) != 1) ids_i32 = mx::reshape(ids_i32, {1});
        mx::Shape out_sh  = greedy ? mx::Shape{1} : mx::Shape{1, 1, cached_n_vocab_};
        mx::Dtype out_dt  = greedy ? mx::int32 : mx::float16;
        return mx::array::make_arrays(
            {out_sh},
            {out_dt},
            std::make_shared<LlmooFastDecodePrimitive>(
                mx::default_stream(mx::Device::gpu),
                fd_state_,
                static_cast<uint32_t>(n_past),
                greedy),
            {ids_i32})[0];
    }
#endif

    void clear_plans() {
#if LLMOO_MLX_DIRECT_METAL
        fd_state_.reset();
#endif
        plan_.clear();
        fused_linears_.clear();
        fused_dense_linears_.clear();
        fused_gguf_gateups_.clear();
        fused_gguf_qkvs_.clear();
        fused_qk_norm_rope_kvs_.clear();
        fused_postnorm_res_prenorms_.clear();
        paired_kv_banks_.clear();
        plan_owned_arrays_.clear();
        elem_chain_plans_.clear();
        router_topk_plans_.clear();
        hc_plans_.clear();
        ple_plans_.clear();
        gdn_plans_.clear();
        qsa_plans_.clear();
        moe_plans_.clear();
        slot_ids_.clear();
        slice_live_slot_ids_.clear();
        ple_step_idx_        = -1;
        ple_input_slot_      = -1;
        part_sq_slot_id_     = -1;
        embed_step_idx_      = -1;
        lm_head_step_idx_    = -1;
        lm_head_has_softcap_ = false;
        final_hc_step_idx_   = -1;
        final_hyper_slot_id_ = -1;
        can_pipe_l0_         = false;
        plan_slice_step_idx_ = -1;
        plan_compute_dtype_  = mx::float32;
        mtp_                 = MtpPlan{};
        plan_built_          = false;
    }

    void reset_all() {
        clear_plans();
        qweights_.clear();
        gguf_weights_.clear();
        dense_weights_.clear();
        param_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        adam_step_ = 0;
        cache_banks_.clear();
        paged_pools_.clear();
        ple_tables_.clear();
        ple_prefix_to_table_.clear();
        is_quantized_llm_ = false;
    }

    std::string                                        device_name_;
    ModelConfig                                        cfg_;
    bool                                               is_quantized_llm_ = false;
    bool                                               plan_built_           = false;
    size_t                                             plan_built_ops_count_ = 0;
    std::unordered_map<std::string, QuantWeight>       qweights_;
    std::unordered_map<std::string, NativeGgufWeight>  gguf_weights_;
    std::unordered_map<std::string, mx::array>         dense_weights_;
    std::vector<std::string>                           param_order_;
    std::unordered_map<std::string, mx::array>         adam_m_;
    std::unordered_map<std::string, mx::array>         adam_v_;
    int                                                adam_step_ = 0;
    std::unordered_map<std::string, CacheBank>         cache_banks_;
    std::unordered_map<uint64_t, MlxPagedPoolState>    paged_pools_;

    // Qwen4 PLE 128-shard N-gram 查表实例
    std::vector<mlx_detail::Qwen4PleTable>             ple_tables_;
    std::unordered_map<std::string, size_t>            ple_prefix_to_table_;

    // 扁平化热路径执行计划
    mx::Dtype                                          plan_compute_dtype_  = mx::float32;
    std::deque<mx::array>                              plan_owned_arrays_;
    std::vector<CompiledStep>                          plan_;
    std::vector<FusedLinear>                           fused_linears_;
    std::vector<FusedDenseLinear>                      fused_dense_linears_;
    std::vector<FusedGgufGateUp>                       fused_gguf_gateups_;
    std::vector<FusedGgufQKV>                          fused_gguf_qkvs_;
    std::vector<FusedQKNormRopeKV>                     fused_qk_norm_rope_kvs_;
    std::vector<FusedPostNormResPreNorm>               fused_postnorm_res_prenorms_;
    std::vector<PairedKvBank>                          paired_kv_banks_;
#if LLMOO_MLX_DIRECT_METAL
    std::shared_ptr<FdGraphState>                      fd_state_;
#endif
    std::vector<FusedElemChainPlan>                    elem_chain_plans_;
    std::vector<FusedRouterTopKPlan>                   router_topk_plans_;
    std::vector<HcPreMixPlan>                          hc_plans_;
    std::vector<PlePlan>                               ple_plans_;
    std::vector<GatedDeltaPlan>                        gdn_plans_;
    std::vector<QsaAttnPlan>                           qsa_plans_;
    std::vector<SparseMoePlan>                         moe_plans_;
    std::unordered_map<std::string, int>               slot_ids_;
    std::vector<int>                                   slice_live_slot_ids_;
    size_t                                             num_slots_           = 0;
    int                                                tokens_slot_id_      = -1;
    int                                                logits_slot_id_      = -1;
    int                                                part_sq_slot_id_     = -1;
    int                                                ple_step_idx_        = -1;
    int                                                ple_input_slot_      = -1;
    int                                                embed_step_idx_      = -1;
    int                                                lm_head_step_idx_    = -1;
    bool                                               lm_head_has_softcap_ = false;
    int                                                final_hc_step_idx_   = -1;
    int                                                final_hyper_slot_id_ = -1;
    bool                                               can_pipe_l0_         = false;
    int                                                plan_slice_step_idx_ = -1;

    // 热路径缓存的标量超参数（在 build_exec_plan 一次性解析，消除逐 token JSON 查找）
    int                                                cached_n_vocab_      = 0;
    int                                                cached_n_head_       = 0;
    int                                                cached_n_head_kv_    = 0;
    int                                                cached_head_dim_     = 64;
    float                                              cached_rms_eps_      = 1e-6f;
    float                                              cached_rope_base_    = 10000.0f;
    int                                                cached_hc_count_     = 1;
    int                                                cached_n_embd_       = 0;
    float                                              compiled_add_rmsnorm_eps_   = -1.0f;
    float                                              compiled_rmsnorm_gated_eps_ = -1.0f;
    int                                                compiled_hc_count_          = -1;
    int                                                compiled_hc_n_embd_         = -1;

    // Qwen4 MTP 投机解码计划与统计
    bool                                               mtp_requested_       = false;
    int                                                mtp_n_drafts_        = 0; // 0 = 自适应 [1..3], 1..8 = 固定草案步数
    MtpPlan                                            mtp_;
    MtpStats                                           mtp_stats_{};
    MlxRuntimeSchedule                                 sched_{};
    bool                                               profiling_enabled_   = false;
    std::vector<MlxTelemetryRecord>                    telemetry_records_;

    // mx::compile 与自定义 Metal 融合微内核
    using CompiledFn = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
    CompiledFn compiled_swiglu_;
    CompiledFn compiled_geglu_;
    CompiledFn compiled_add_rmsnorm_;
    CompiledFn compiled_hc_activate_;
    CompiledFn compiled_hc_inject_gate_;
    CompiledFn compiled_hc_inject_;
    CompiledFn compiled_delta_g_beta_;
    CompiledFn compiled_rmsnorm_gated_sigmoid_;
    CompiledFn compiled_mul_sigmoid_;

    mx::array                       eps_arr_       = mx::array({1e-6f}, {1}, mx::float32);
    mx::array                       rope_inv_freq_ = mx::array({1.0f}, {1}, mx::float32);
    mx::array                       dummy_f16_     = mx::array({mx::float16_t(0.0f)}, {1}, mx::float16);
    mx::fast::CustomKernelFunction  kernel_qwen4_rmsnorm_;
    mx::fast::CustomKernelFunction  kernel_hc_inject_rmsnorm_;
    mx::fast::CustomKernelFunction  kernel_small_proj_gate_;
    mx::fast::CustomKernelFunction  kernel_delta_qk_norm_;
    mx::fast::CustomKernelFunction  kernel_hc_mix_;
    mx::fast::CustomKernelFunction  kernel_decode_conv_silu_;
    mx::fast::CustomKernelFunction  kernel_moe_combine_;
    mx::fast::CustomKernelFunction  kernel_moe_router_;
    mx::fast::CustomKernelFunction  kernel_gdn_decode_prework_;
    mx::fast::CustomKernelFunction  kernel_rmsnorm_gated_sigmoid_;
    mx::fast::CustomKernelFunction  kernel_hc_down_act_inj_;
    mx::fast::CustomKernelFunction  kernel_hc_down_act_inj_otf_;
    mx::fast::CustomKernelFunction  kernel_hc_up_mix_;
    mx::fast::CustomKernelFunction  kernel_hc_up_mix_otf_;
    mx::fast::CustomKernelFunction  kernel_outproj_hc_inject_;
    mx::fast::CustomKernelFunction  kernel_qsa_qk_norm_rope_;
    mx::fast::CustomKernelFunction  kernel_qsa_oproj_hc_inject_;
    mx::fast::CustomKernelFunction  kernel_router_gemv_;
    mx::fast::CustomKernelFunction  kernel_moe_qmv_gu_swiglu_;
    mx::fast::CustomKernelFunction  kernel_moe_qmv_down_combine_;
    mx::fast::CustomKernelFunction  kernel_moe_qmv_down_combine_hc_;
    mx::fast::CustomKernelFunction  kernel_hc_down_act_inj_batch_;
    mx::fast::CustomKernelFunction  kernel_hc_up_mix_batch_;
    mx::fast::CustomKernelFunction  kernel_gdn_batch_prework_;
    mx::fast::CustomKernelFunction  kernel_moe_dedup_router_;
    mx::fast::CustomKernelFunction  kernel_moe_batch_gu_swiglu_;
    mx::fast::CustomKernelFunction  kernel_moe_batch_down_combine_;
    mx::fast::CustomKernelFunction  kernel_cascade_prefix_attn_;
    mx::fast::CustomKernelFunction  kernel_cascade_suffix_merge_;
    mx::fast::CustomKernelFunction  kernel_gguf_embed_;
    mx::fast::CustomKernelFunction  kernel_gguf_dequant_f16_;
    mx::fast::CustomKernelFunction  kernel_gguf_gemv_32_;
    mx::fast::CustomKernelFunction  kernel_gguf_gemv_256_;
    mx::fast::CustomKernelFunction  kernel_gguf_gateup_32_;
    mx::fast::CustomKernelFunction  kernel_gguf_gateup_256_;
    mx::fast::CustomKernelFunction  kernel_gguf_qkv_32_;
    mx::fast::CustomKernelFunction  kernel_gguf_lmhead_argmax_32_;
    mx::fast::CustomKernelFunction  kernel_gguf_lmhead_argmax_256_;
    mx::fast::CustomKernelFunction  kernel_argmax_final_;
    mx::fast::CustomKernelFunction  kernel_qk_norm_rope_kv_;
    mx::fast::CustomKernelFunction  kernel_postnorm_res_prenorm_;
    mx::fast::CustomKernelFunction  kernel_res_rmsnorm_;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<MlxBackend>();
}

} // namespace llmoo
